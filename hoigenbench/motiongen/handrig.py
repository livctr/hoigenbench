"""Hand-only search rig cut from a compiled bench scene: the v3 hand on a 6-dof actuated "forearm" base, the table and
the catalog object, with the bench's per-step physics hooks reproduced in batched form (motiongen.hooks).

    rig = HandRig.from_scene(scene_xml)           # scene_xml: a bench scene (bench.make_env(...).info["scene_xml_path"])
    m = rig.model                                 # mujoco.MjModel (CPU); motiongen.rollout puts it on the GPU
    q0 = rig.qpos_at(wrist_pos, wrist_R)          # the hand's base at a wrist pose, the object at its bench start

What is copied, unchanged, from the scene (MjSpec attach): the `RightHand` (or `LeftHand`) subtree with its wrist
joints, finger joints, tendons, pads, colliders, contact parameters, the 21 hand actuators (2 wrist + 19 finger) and
the hand-internal explicit pairs / excludes; the table body; the object body (free joint, its own builder's colliders
and inertia). The scene's solver options (timestep, CG, elliptic cone, impratio, iterations, noslip, ccd) are copied.
What is NOT the scene: the arm, trunk and the rest of the body are replaced by the base, two massless (gravcomp)
bodies with 3 slides (world axes) and 3 hinges (intrinsic Z-Y-X about the base's rest orientation) driven by position
servos (stiffness / damping CHOSEN: an arm-like 3000 N/m, 60 N m/rad, critically damped for ~0.5 kg; forces capped at
80 N / 12 N m, CHOSEN). This is a planning abstraction of the arm, not the bench body: the bench (CPU, full body,
`hgb grasptest`) verifies every candidate the search proposes.

No glue: the object moves only by contact with the hand and the table and by gravity; nothing in the rig touches the
object's parameters. The base moves the HAND (it stands in for the arm), never the object.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

BASE_KP = (3000.0, 3000.0, 3000.0, 60.0, 60.0, 60.0)      # CHOSEN (see module docstring)
BASE_KV = (80.0, 80.0, 80.0, 1.2, 1.2, 1.2)               # CHOSEN: ~critical for 0.5 kg / ~5e-3 kg m^2
BASE_FMAX = (80.0, 80.0, 80.0, 12.0, 12.0, 12.0)          # CHOSEN
BASE_ARMATURE = (0.3, 0.3, 0.3, 0.004, 0.004, 0.004)      # CHOSEN: numerical inertia for the 2 ms step
OPT_FIELDS = ("timestep", "iterations", "ls_iterations", "tolerance", "ls_tolerance", "noslip_iterations",
              "noslip_tolerance", "impratio", "integrator", "cone", "solver", "jacobian", "ccd_tolerance",
              "ccd_iterations", "gravity", "o_margin", "density", "viscosity", "wind", "disableflags", "enableflags")


def quat_to_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(R) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def euler_zyx(R: np.ndarray) -> np.ndarray:
    """Intrinsic Z-Y-X angles (a, b, c) with R = Rz(a) Ry(b) Rx(c); R may be (..., 3, 3)."""
    R = np.asarray(R, float)
    b = np.arcsin(np.clip(-R[..., 2, 0], -1.0, 1.0))
    a = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    c = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    return np.stack([a, b, c], axis=-1)


def rot_zyx(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, float)
    a, b, c = e[..., 0], e[..., 1], e[..., 2]
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    R = np.empty(e.shape[:-1] + (3, 3))
    R[..., 0, 0] = ca * cb
    R[..., 0, 1] = ca * sb * sc - sa * cc
    R[..., 0, 2] = ca * sb * cc + sa * sc
    R[..., 1, 0] = sa * cb
    R[..., 1, 1] = sa * sb * sc + ca * cc
    R[..., 1, 2] = sa * sb * cc - ca * sc
    R[..., 2, 0] = -sb
    R[..., 2, 1] = cb * sc
    R[..., 2, 2] = cb * cc
    return R


def _subtree_geoms(body):
    out = list(body.geoms)
    for b in body.bodies:
        out += _subtree_geoms(b)
    return out


def _trimmed(spec, body_name: str, custom: bool = False):
    """The spec with every mesh / material / texture deleted that the subtree of `body_name` does not use (MjSpec
    attach copies every asset of the source; three attaches from one scene would clash on names)."""
    geoms = _subtree_geoms(spec.body(body_name))
    meshes = {g.meshname for g in geoms if g.meshname}
    mats = {g.material for g in geoms if g.material}
    for msh in list(spec.meshes):
        if msh.name not in meshes:
            spec.delete(msh)
    for mt in list(spec.materials):
        if mt.name not in mats:
            spec.delete(mt)
    for tx in list(spec.textures):
        spec.delete(tx)
    for k in list(spec.keys):
        spec.delete(k)
    if not custom:                              # the <custom> fields come with the hand's copy only
        for x in list(spec.numerics) + list(spec.texts) + list(spec.tuples):
            spec.delete(x)
    return spec


def _fragment_spec(scene_xml: str, bodies: list[str]):
    """An MjSpec holding only the named world bodies of the scene XML (verbatim) and the meshes they use: attaching
    them from the full scene would copy every asset, tendon and custom field a second time."""
    import xml.etree.ElementTree as ET
    root = ET.parse(scene_xml).getroot()
    wb = root.find("worldbody")
    els = [b for b in wb.findall("body") if b.get("name") in bodies]
    used = {g.get("mesh") for b in els for g in b.iter("geom") if g.get("mesh")}
    meshes = [m for a in root.findall("asset") for m in a.findall("mesh") if m.get("name") in used]
    comp = root.find("compiler")
    xml = ("<mujoco>" + (ET.tostring(comp, encoding="unicode") if comp is not None else "")
           + "<asset>" + "".join(ET.tostring(m, encoding="unicode") for m in meshes) + "</asset><worldbody>"
           + "".join(ET.tostring(b, encoding="unicode") for b in els) + "</worldbody></mujoco>")
    return mujoco.MjSpec.from_string(xml)


@dataclass
class HandRig:
    model: mujoco.MjModel
    side: str
    obj: str
    src_qpos_obj: np.ndarray                 # the object's free-joint qpos at the bench start (7,)
    base_R0: np.ndarray                      # the base's rest orientation (the forearm's at the scene's init)
    wrist_to_hand: np.ndarray                # the hand body's origin in the base frame (0 here: the base is the wrist)
    src_ctrl: dict = field(default_factory=dict)       # hand actuator name -> the scene's init ctrl
    src_model: mujoco.MjModel | None = None

    # ---- construction -------------------------------------------------------------------------------------------
    @classmethod
    def from_scene(cls, scene_xml: str, side: str = "R", obj: str | None = None,
                   keep_noslip: bool = True) -> "HandRig":
        src_m = mujoco.MjModel.from_xml_path(scene_xml)
        src_d = mujoco.MjData(src_m)
        mujoco.mj_resetDataKeyframe(src_m, src_d, src_m.keyframe("init").id)
        mujoco.mj_forward(src_m, src_d)
        hand = "RightHand" if side == "R" else "LeftHand"
        fore = "RightForeArm" if side == "R" else "LeftForeArm"
        if obj is None:                           # the one free body that is not the body's root
            free = [src_m.jnt_bodyid[j] for j in range(src_m.njnt) if src_m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
            names = [mujoco.mj_id2name(src_m, mujoco.mjtObj.mjOBJ_BODY, b) for b in free]
            names = [n for n in names if n != "Hips"]
            assert len(names) == 1, f"expected one free object, got {names}"
            obj = names[0]
        oj = [j for j in range(src_m.njnt) if src_m.jnt_bodyid[j] == src_m.body(obj).id][0]
        qa = src_m.jnt_qposadr[oj]
        src_qpos_obj = src_d.qpos[qa:qa + 7].copy()
        R0 = src_d.xmat[src_m.body(fore).id].reshape(3, 3).copy()
        hand_local = src_m.body_pos[src_m.body(hand).id].copy()     # hand origin in the forearm frame
        src_ctrl = {mujoco.mj_id2name(src_m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): float(src_d.ctrl[i])
                    for i in range(src_m.nu)}

        src = mujoco.MjSpec.from_file(scene_xml)
        dst = mujoco.MjSpec()
        dst.modelname = f"motiongen_handrig_{obj}_{side}"
        # base: slides on world axes (body 1), hinges Z, Y, X about the rest orientation R0 (body 2) at the wrist
        b1 = dst.worldbody.add_body(name="mg_base_xyz", pos=[0, 0, 0], gravcomp=1.0)
        b1.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], contype=0, conaffinity=0, mass=0.05,
                    rgba=[0.5, 0.5, 0.5, 0.0])
        for k, ax in enumerate(("x", "y", "z")):
            axis = [0.0, 0.0, 0.0]
            axis[k] = 1.0
            b1.add_joint(name=f"mg_base_{ax}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis,
                         armature=BASE_ARMATURE[k], damping=0.0)
        b2 = b1.add_body(name="mg_base_rot", pos=[0, 0, 0], quat=mat_to_quat(R0), gravcomp=1.0)
        b2.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], contype=0, conaffinity=0, mass=0.05,
                    rgba=[0.5, 0.5, 0.5, 0.0])
        for k, (ax, axis) in enumerate((("rz", [0, 0, 1]), ("ry", [0, 1, 0]), ("rx", [1, 0, 0]))):
            b2.add_joint(name=f"mg_base_{ax}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis,
                         armature=BASE_ARMATURE[3 + k], damping=0.0)
        fr = b2.add_frame(pos=list(-hand_local))         # the hand's origin (the wrist) at the base origin
        fr.attach_body(_trimmed(src, hand, custom=True).body(hand), "", "")
        for bn in ("table", obj):                   # the table and the object, verbatim from the scene XML
            dst.worldbody.add_frame().attach_body(_fragment_spec(scene_xml, [bn]).body(bn), "", "")
        # base actuators (position servos)
        jn = ["mg_base_x", "mg_base_y", "mg_base_z", "mg_base_rz", "mg_base_ry", "mg_base_rx"]
        for k, j in enumerate(jn):
            a = dst.add_actuator(name=f"mg_act_{j[8:]}", target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
            a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
            g = np.zeros(10)
            g[0] = BASE_KP[k]
            a.gainprm = g
            bp = np.zeros(10)
            bp[1], bp[2] = -BASE_KP[k], -BASE_KV[k]
            a.biasprm = bp
            a.forcelimited = 1
            a.forcerange = [-BASE_FMAX[k], BASE_FMAX[k]]
            a.ctrllimited = 0
        # the scene's options
        for f in OPT_FIELDS:
            try:
                setattr(dst.option, f, getattr(src_m.opt, f))
            except (AttributeError, TypeError):
                pass
        if not keep_noslip:
            dst.option.noslip_iterations = 0
        m = dst.compile()
        for f in OPT_FIELDS:                     # attach may have kept parent defaults: set them on the model too
            try:
                v = getattr(src_m.opt, f)
                if isinstance(v, np.ndarray):
                    getattr(m.opt, f)[:] = v
                else:
                    setattr(m.opt, f, v)
            except (AttributeError, TypeError):
                pass
        if not keep_noslip:
            m.opt.noslip_iterations = 0
        rig = cls(model=m, side=side, obj=obj, src_qpos_obj=src_qpos_obj, base_R0=R0, wrist_to_hand=np.zeros(3),
                  src_ctrl=src_ctrl, src_model=src_m)
        rig.src_hand_pose = (src_d.xpos[src_m.body(hand).id].copy(), src_d.xmat[src_m.body(hand).id].reshape(3, 3).copy())
        return rig

    # ---- indices ------------------------------------------------------------------------------------------------
    def jid(self, name: str) -> int:
        return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)

    @property
    def base_qadr(self) -> np.ndarray:
        return np.array([self.model.jnt_qposadr[self.jid(f"mg_base_{a}")] for a in ("x", "y", "z", "rz", "ry", "rx")])

    @property
    def base_dadr(self) -> np.ndarray:
        return np.array([self.model.jnt_dofadr[self.jid(f"mg_base_{a}")] for a in ("x", "y", "z", "rz", "ry", "rx")])

    @property
    def base_act(self) -> np.ndarray:
        return np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"mg_act_{a}")
                         for a in ("x", "y", "z", "rz", "ry", "rx")])

    def act_names(self) -> list[str]:
        return [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(self.model.nu)]

    @property
    def obj_body(self) -> int:
        return self.model.body(self.obj).id

    @property
    def obj_qadr(self) -> int:
        j = [j for j in range(self.model.njnt) if self.model.jnt_bodyid[j] == self.obj_body][0]
        return int(self.model.jnt_qposadr[j])

    @property
    def hand_body(self) -> int:
        return self.model.body("RightHand" if self.side == "R" else "LeftHand").id

    # ---- poses --------------------------------------------------------------------------------------------------
    def base_targets(self, wrist_pos: np.ndarray, wrist_R: np.ndarray) -> np.ndarray:
        """(..., 6) base joint values putting the base (= the forearm frame at the wrist) at wrist_pos / wrist_R."""
        wrist_pos = np.asarray(wrist_pos, float)
        Rl = np.einsum("ji,...jk->...ik", self.base_R0, np.asarray(wrist_R, float))
        return np.concatenate([wrist_pos, euler_zyx(Rl)], axis=-1)

    def base_pose(self, qbase: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        qbase = np.asarray(qbase, float)
        return qbase[..., :3], np.einsum("ij,...jk->...ik", self.base_R0, rot_zyx(qbase[..., 3:6]))

    @property
    def wrist_joints(self) -> list[str]:
        s = self.side
        return [f"{s}_wrist_flex", f"{s}_wrist_dev"]

    def init_ctrl(self) -> np.ndarray:
        """Finger actuators at the scene's init ctrl (the relaxed seated hand); the wrist at 0 (the base carries the
        hand's orientation: hand link = base x R_loc with the wrist joints at 0); base 0 (set from qpos_at)."""
        c = np.zeros(self.model.nu)
        for i, n in enumerate(self.act_names()):
            if n in self.src_ctrl and n not in self.wrist_joints:
                c[i] = self.src_ctrl[n]
        return c

    def qpos_at(self, wrist_pos, wrist_R, hand_q: dict | None = None, obj_qpos: np.ndarray | None = None) -> np.ndarray:
        """A qpos with the base at the wrist pose, the hand joints at the scene's init (or hand_q {joint: q}), the
        object at its bench start (or obj_qpos)."""
        m = self.model
        q = m.qpos0.copy()
        q[self.base_qadr] = self.base_targets(wrist_pos, wrist_R)
        src = self.src_model
        sd = mujoco.MjData(src)
        mujoco.mj_resetDataKeyframe(src, sd, src.keyframe("init").id)
        for j in range(m.njnt):                 # the hand's joints (and pads) from the scene's init state
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if nm is None or nm.startswith("mg_base") or m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            sj = mujoco.mj_name2id(src, mujoco.mjtObj.mjOBJ_JOINT, nm)
            if sj >= 0:
                q[m.jnt_qposadr[j]] = sd.qpos[src.jnt_qposadr[sj]]
        for nm in self.wrist_joints:
            q[m.jnt_qposadr[self.jid(nm)]] = 0.0
        if hand_q:
            for nm, v in hand_q.items():
                q[m.jnt_qposadr[self.jid(nm)]] = v
        oa = self.obj_qadr
        q[oa:oa + 7] = self.src_qpos_obj if obj_qpos is None else obj_qpos
        return q
