"""The test rig both viewers drive: drink_water's subject on its chair (optionally its table), plus three props that
the scenarios place (a 68 mm / 400 g cylinder, a shelf, a press block), stepped with the benchmark's own physics.

    w = World(body={"preset": "v3"}, subject={"set": "smplx", "version": "v1_1", "id": "neutral"})
                                                   # task.yaml `body:` / `subject:` overrides on drink_water's
    w.start(setup)                                 # a scenarios.Setup: initial state, prop poses, PD plan
    w.tick()                                       # one 60 Hz control tick: the plan's targets/channels, physics_step
    m = w.metrics()                                # self-penetration, joint-limit excess, contacts (see Metrics)

Physics is exactly the env's: hoigenbench.sim.env.physics_step (root gravity compensation cancelled, so the hinge
actuators carry gravcomp; torque caps scaled with angle and speed; limits v3 passive torques) and set_channels for
the stiffness / grip channels. The props are appended at the end of the scene's <worldbody>, so every index of the
Scene (qpos / dof addresses, body and geom ids, actuators) stays valid in the extended model. Parked props sit under
the floor: the mocap ones collide with nothing static there, the cylinder is made non-colliding and weightless.

Self-penetration uses the self-collision audit (hoigenbench.sim.selfcollision.pair_set / metric_mask: every non-adjacent human
geom pair, checked or excluded, selfcol-v3 proxies standing in for the colliders they supersede; mj_geomDistance).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import mujoco
import numpy as np

from ..sim.body import GRIP_CHANNELS, STIFFNESS_GROUPS, actuation
from ..sim.env import physics_step, set_channels

D = np.deg2rad
CONTROL_HZ = 60.0
CYL_R, CYL_HALF_H, CYL_MASS = 0.034, 0.06, 0.40
PARK_CYL = (3.0, 3.0, -1.0)
PARK_MOCAP = (3.0, 0.0, -2.0)
OVERDRIVE_RAD = D(25.0)          # rom: PD targets may go this far past a joint's range (the actuator then pushes
                                 # into the limit at its torque cap)

PROPS_XML = f"""
    <body name="viz_cyl" pos="{PARK_CYL[0]} {PARK_CYL[1]} {PARK_CYL[2]}">
      <freejoint name="viz_cyl_free"/>
      <geom name="viz_cyl" type="cylinder" size="{CYL_R} {CYL_HALF_H}" mass="{CYL_MASS}" rgba="0.36 0.58 0.78 1"
            friction="0.6 0.005 0.0001" condim="4"/>
    </body>
    <body name="viz_shelf" mocap="true" pos="{PARK_MOCAP[0]} {PARK_MOCAP[1]} {PARK_MOCAP[2]}">
      <geom name="viz_shelf" type="box" size="0.06 0.06 0.008" rgba="0.62 0.60 0.56 1" friction="0.8 0.005 0.0001"/>
    </body>
    <body name="viz_block" mocap="true" pos="{PARK_MOCAP[0]} {PARK_MOCAP[1] - 0.5} {PARK_MOCAP[2]}">
      <geom name="viz_block" type="box" size="0.012 0.035 0.03" rgba="0.80 0.62 0.30 1" friction="0.8 0.005 0.0001"/>
    </body>
"""
PROPS = ("cyl", "shelf", "block")


def _default_task():
    from ..tasks import load_task
    return load_task("drink_water")


# =================================================================================================================
# the PD plan: keyframes with minimum-jerk blending
# =================================================================================================================
@dataclass
class Key:
    t: float
    targets: np.ndarray            # (nu,) PD targets (joint angles; tendon lengths for the curl actuators)
    grip: np.ndarray               # (10,) body.GRIP_CHANNELS effort
    stiffness: np.ndarray          # (6,) body.STIFFNESS_GROUPS


def min_jerk(s: np.ndarray | float) -> np.ndarray | float:
    s = np.clip(s, 0.0, 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


class Plan:
    """Piecewise minimum-jerk interpolation between keyframes (zero velocity and acceleration at each key), held
    after the last one. Build with Plan(start_targets) then .to(t, ...) calls."""

    def __init__(self, world: "World", targets: np.ndarray):
        self.w = world
        self.keys = [Key(0.0, np.array(targets, float), np.ones(len(GRIP_CHANNELS)), np.ones(len(STIFFNESS_GROUPS)))]
        self.marks: list[tuple[float, str]] = []     # (t, label): phases shown on the replay timeline
        self.active: list[tuple[float, float, str]] = []   # (t0, t1, joint): rom's joint under test
        self.missing: set[str] = set()                      # actuators this body does not have (skipped)

    @property
    def last(self) -> Key:
        return self.keys[-1]

    @property
    def duration(self) -> float:
        return self.keys[-1].t

    def to(self, t: float, targets: dict | np.ndarray | None = None, grip: dict | None = None,
           stiffness: dict | None = None, label: str | None = None) -> "Plan":
        """A key at time t: the previous key with `targets` ({actuator: value} or a full (nu,) array), `grip`
        ({channel: e}) and `stiffness` ({group: s}) changed."""
        if t < self.last.t:
            raise ValueError(f"keys must be in time order ({t} < {self.last.t})")
        k = Key(float(t), self.last.targets.copy(), self.last.grip.copy(), self.last.stiffness.copy())
        if isinstance(targets, np.ndarray):
            k.targets[:] = targets
        elif targets:
            names = self.w.scene.actuator_names
            for n, v in targets.items():
                if n in names:
                    k.targets[names.index(n)] = v
                else:
                    self.missing.add(n)
        for n, v in (grip or {}).items():
            k.grip[GRIP_CHANNELS.index(n)] = v
        for n, v in (stiffness or {}).items():
            k.stiffness[STIFFNESS_GROUPS.index(n)] = v
        self.keys.append(k)
        if label:
            self.marks.append((self.keys[-2].t, label))
        return self

    def hold(self, dt: float, label: str | None = None) -> "Plan":
        return self.to(self.last.t + dt, label=label)

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ks = self.keys
        if t <= ks[0].t:
            k = ks[0]
            return k.targets, k.grip, k.stiffness
        for a, b in zip(ks[:-1], ks[1:]):
            if t < b.t:
                s = min_jerk((t - a.t) / max(b.t - a.t, 1e-9))
                return (a.targets + s * (b.targets - a.targets), a.grip + s * (b.grip - a.grip),
                        a.stiffness + s * (b.stiffness - a.stiffness))
        k = ks[-1]
        return k.targets, k.grip, k.stiffness

    def active_joint(self, t: float) -> str | None:
        for t0, t1, j in self.active:
            if t0 <= t < t1:
                return j
        return None

    def phase(self, t: float) -> str:
        lab = ""
        for t0, l in self.marks:
            if t >= t0:
                lab = l
        return lab


@dataclass
class Setup:
    """What a scenario hands the World: the initial state, where the props go, the plan, what to trace."""
    plan: Plan
    duration: float
    qpos: np.ndarray | None = None          # initial state (default: the settled seated state)
    qvel: np.ndarray | None = None
    props: dict = field(default_factory=dict)   # {"cyl": (pos, quat), "shelf": (pos, quat), "block": (pos, quat)}
    overdrive: bool = False                 # rom: PD targets allowed OVERDRIVE_RAD past the ranges
    joints: list[str] = field(default_factory=list)      # joints traced against their limits
    extra: Callable[["World"], dict] | None = None        # per-frame scenario metrics (slip, press force, ...)
    extra_reset: Callable[["World"], None] | None = None  # called after the state is set
    camera: dict = field(default_factory=dict)            # {"focus": body, "distance", "azimuth", "elevation"}
    force_scale: float = 0.004                            # contact-force arrows, m per N
    info: dict = field(default_factory=dict)


# =================================================================================================================
# kinematics helper (damped least squares; adapted from hoigenbench.sim.selfcollision._Kin)
# =================================================================================================================
class Kin:
    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)

    def fk(self, q) -> None:
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def bid(self, body: str) -> int:
        return self.m.body(body).id

    def point(self, body: str, local) -> np.ndarray:
        b = self.bid(body)
        return self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ np.asarray(local, float)

    def local(self, body: str, world) -> np.ndarray:
        b = self.bid(body)
        return self.d.xmat[b].reshape(3, 3).T @ (np.asarray(world, float) - self.d.xpos[b])

    def R(self, body: str) -> np.ndarray:
        return self.d.xmat[self.bid(body)].reshape(3, 3).copy()

    def site_local(self, name: str) -> tuple[str, np.ndarray]:
        sid = self.m.site(name).id
        return mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, int(self.m.site_bodyid[sid])), \
            self.m.site_pos[sid].copy()

    def site(self, name: str) -> np.ndarray:
        return self.d.site_xpos[self.m.site(name).id].copy()

    def solve(self, q0, joints: list[str], tasks: list[tuple], iters: int = 200, lam: float = 1e-2) -> np.ndarray:
        """tasks: (body, local point, world target, weight) or ("rot", body, local axis, world axis, weight)."""
        m, d = self.m, self.d
        q = np.array(q0, float)
        jid = [m.joint(j).id for j in joints]
        qa = np.array([m.jnt_qposadr[j] for j in jid])
        da = np.array([m.jnt_dofadr[j] for j in jid])
        lo, hi = m.jnt_range[jid, 0], m.jnt_range[jid, 1]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            self.fk(q)
            E, J = [], []
            for t in tasks:
                if t[0] == "rot":
                    _, body, ax_l, ax_w, w = t
                    b = self.bid(body)
                    a = d.xmat[b].reshape(3, 3) @ np.asarray(ax_l, float)
                    e = np.cross(a, np.asarray(ax_w, float) / np.linalg.norm(ax_w))
                    mujoco.mj_jacBody(m, d, None, jr, b)
                    E.append(w * e)
                    J.append(w * jr[:, da])
                else:
                    body, loc, tgt, w = t
                    p = self.point(body, loc)
                    mujoco.mj_jac(m, d, jp, None, p, self.bid(body))
                    E.append(w * (np.asarray(tgt, float) - p))
                    J.append(w * jp[:, da])
            E, J = np.concatenate(E), np.vstack(J)
            if np.linalg.norm(E) < 1e-5:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(len(E)), E)
            q[qa] = np.clip(q[qa] + np.clip(dq, -0.2, 0.2), lo, hi)
        self.fk(q)
        return q

    def actlen(self, q) -> np.ndarray:
        """The PD targets that hold configuration q (actuator lengths: joint angles, curl tendon lengths). Kinematics,
        tendons and transmission only: no collision detection (IK poses may intersect deeply)."""
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_tendon(self.m, self.d)
        mujoco.mj_transmission(self.m, self.d)
        return self.d.actuator_length.copy()

    def ray(self, p, v, body: str) -> np.ndarray | None:
        """First hit of the ray p + t v on `body`'s own geoms (world point) or None."""
        gid = np.zeros(1, np.int32)
        v = np.asarray(v, float) / np.linalg.norm(v)
        b = self.bid(body)
        p = np.asarray(p, float)
        for _ in range(12):
            t = mujoco.mj_ray(self.m, self.d, p, v, None, 1, -1, gid)
            if t < 0:
                return None
            hit = p + t * v
            if self.m.geom_bodyid[gid[0]] == b:
                return hit
            p = hit + 1e-4 * v
        return None


# =================================================================================================================
# self-penetration pairs (the self-collision audit, or the same definition locally)
# =================================================================================================================
@dataclass
class Pairs:
    g1: np.ndarray
    g2: np.ndarray
    checked: np.ndarray        # MuJoCo generates contacts for the pair
    allow: np.ndarray          # m: the overlap MuJoCo allows the pair (selfcol v3 allowance), 0 otherwise
    names: list[str]           # "BodyA-BodyB" per pair
    source: str                # "selfcollision" (the audit) or "none" (no subject in the model)
    hand: np.ndarray = None    # bool: both bodies are hand bodies (hand-hand: the 1 mm target)


def _human_bodies(model, root: str = "Hips") -> np.ndarray:
    """`root` and every body below it (empty if the model has no such body: a scene without the subject)."""
    r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root)
    if r < 0:
        return np.zeros(0, dtype=np.int64)
    out = []
    for b in range(model.nbody):
        a = b
        while a > 0 and a != r:
            a = model.body_parentid[a]
        if a == r:
            out.append(b)
    return np.array(out, dtype=np.int64)


def human_pairs(model) -> Pairs:
    """The self-penetration pair set (hoigenbench.sim.selfcollision.metric_mask): non-adjacent human geom pairs,
    checked or excluded, colliders superseded by selfcol-v3 proxies judged through their proxies."""
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "Hips") < 0:
        z = np.zeros(0, bool)
        return Pairs(np.zeros(0, np.int64), np.zeros(0, np.int64), z, np.zeros(0), [], "none", z)
    from ..sim import selfcollision as SC
    ps = SC.pair_set(model)
    idx = np.nonzero(SC.metric_mask(ps, pads=True))[0]
    allow = ps.allowance[idx] if hasattr(ps, "allowance") else -np.minimum(ps.margin[idx], 0.0)
    return Pairs(ps.g1[idx].copy(), ps.g2[idx].copy(), ps.checked[idx].copy(), np.asarray(allow, float).copy(),
                 [ps.body_pair(int(k)) for k in idx], "selfcollision", ps.hand_hand[idx].copy())


def signed_distances(model, data, g1: np.ndarray, g2: np.ndarray, dmax: float = 0.02) -> np.ndarray:
    """Signed distance per geom pair (m, < 0 = penetration depth; capped at dmax), bounding spheres first."""
    lb = np.linalg.norm(data.geom_xpos[g1] - data.geom_xpos[g2], axis=1) - model.geom_rbound[g1] - model.geom_rbound[g2]
    out = np.minimum(lb, dmax)
    for k in np.nonzero(lb < dmax)[0]:
        out[k] = mujoco.mj_geomDistance(model, data, int(g1[k]), int(g2[k]), dmax, None)
    return out


# =================================================================================================================
# metrics
# =================================================================================================================
class Metrics:
    """Accuracy numbers of the current state.

    * self-penetration (mm) over non-adjacent human geom pairs: `pen_checked` = deepest among pairs MuJoCo checks
      (beyond a selfcol-v3 allowance), `pen_excl_growth` = deepest growth since the scenario start among pairs it
      does not check (v2 excludes: e.g. the upper arm and the chest overlap at rest), `pen_excl_raw` = their raw depth.
    * joint limits (deg): `limit_excess` = max over the human's limited hinges of how far past the range; coupled
      limits (limited fixed tendons, limits v3) in the tendon's units as `coupled_excess`.
    * contacts: total, human-human (`ncon_self`), human-prop/furniture/floor.
    """

    REC_MIN_M = 0.0003         # penetration beyond allowance / growth recorded per frame (replay) above this
    REST_MIN_M = 0.001         # resting overlaps of excluded pairs recorded above this (the page flags > 1 mm)

    def __init__(self, world):
        """world: anything with .model and .data (a World, or a SimpleNamespace for the replay recorder)."""
        m = world.model
        self.w = world
        self.pairs = human_pairs(m)
        hb = _human_bodies(m)
        self.human_body = np.zeros(m.nbody, bool)
        self.human_body[hb] = True
        bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b)) or ""
        hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
        js = [j for j in range(m.njnt) if self.human_body[m.jnt_bodyid[j]] and int(m.jnt_type[j]) == hinge
              and m.jnt_limited[j] and "_pad" not in bname(m.jnt_bodyid[j])]
        self.jid = np.array(js, np.int64)
        self.jqadr = m.jnt_qposadr[self.jid]
        self.jrange = m.jnt_range[self.jid].copy()
        self.jnames = [m.joint(int(j)).name for j in self.jid]
        tl = [t for t in range(m.ntendon) if m.tendon_limited[t]]
        self.tid = np.array(tl, np.int64)
        self.trange = m.tendon_range[self.tid].copy() if len(tl) else np.zeros((0, 2))
        self.tnames = [m.tendon(int(t)).name for t in self.tid]
        self.baseline = np.zeros(len(self.pairs.g1))

    def reset_baseline(self) -> None:
        d = self.w.data
        mujoco.mj_kinematics(self.w.model, d)
        dist = signed_distances(self.w.model, d, self.pairs.g1, self.pairs.g2)
        self.baseline = np.maximum(0.0, -dist)

    def penetration(self, records: bool = False) -> dict:
        m, d, P = self.w.model, self.w.data, self.pairs
        dist = signed_distances(m, d, P.g1, P.g2)
        depth = np.maximum(0.0, -dist)
        out = {k: 0.0 for k in ("pen_checked", "pen_hand", "pen_body", "pen_excl_growth", "pen_excl_raw")}
        out.update({k + "_pair": None for k in list(out)})
        if len(depth):
            chk = P.checked
            hand = P.hand if P.hand is not None else np.zeros(len(depth), bool)
            beyond = np.where(chk, depth - P.allow, -1.0)
            growth = np.where(~chk, depth - self.baseline, -1.0)
            raw = np.where(~chk, depth, -1.0)
            for key, arr in (("pen_checked", beyond), ("pen_hand", np.where(hand, beyond, -1.0)),
                             ("pen_body", np.where(~hand, beyond, -1.0)), ("pen_excl_growth", growth),
                             ("pen_excl_raw", raw)):
                k = int(np.argmax(arr))
                if arr[k] > 0:
                    out[key], out[key + "_pair"] = float(arr[k]) * 1000, P.names[k]
            if records:
                # only what a viewer flags: beyond-allowance / growth over REC_MIN_M, resting overlaps over 1 mm
                rec = []
                for k in np.nonzero(depth > self.REC_MIN_M)[0]:
                    if chk[k]:
                        exc, kind = depth[k] - P.allow[k], 0
                    else:
                        exc = depth[k] - self.baseline[k]
                        kind = 1 if exc > self.REC_MIN_M else 2
                    if (kind < 2 and exc <= self.REC_MIN_M) or (kind == 2 and depth[k] <= self.REST_MIN_M):
                        continue
                    rec.append((int(P.g1[k]), int(P.g2[k]), float(depth[k]) * 1000, float(max(exc, 0.0)) * 1000, kind))
                out["records"] = rec
        elif records:
            out["records"] = []
        return out

    def limits(self) -> dict:
        d = self.w.data
        q = d.qpos[self.jqadr]
        exc = np.maximum(self.jrange[:, 0] - q, q - self.jrange[:, 1])
        k = int(np.argmax(exc)) if len(exc) else -1
        out = {"limit_excess": float(max(0.0, np.degrees(exc[k]))) if k >= 0 else 0.0,
               "limit_joint": self.jnames[k] if k >= 0 and exc[k] > 0 else None,
               "coupled_excess": 0.0, "coupled_tendon": None}
        if len(self.tid):
            L = d.ten_length[self.tid]
            te = np.maximum(self.trange[:, 0] - L, L - self.trange[:, 1])
            j = int(np.argmax(te))
            if te[j] > 0:
                out["coupled_excess"], out["coupled_tendon"] = float(te[j]), self.tnames[j]
        return out

    def contacts(self) -> dict:
        m, d = self.w.model, self.w.data
        n = int(d.ncon)
        if not n:
            return {"ncon": 0, "ncon_self": 0, "ncon_ext": 0}
        g1 = d.contact.geom1[:n]
        g2 = d.contact.geom2[:n]
        h1, h2 = self.human_body[m.geom_bodyid[g1]], self.human_body[m.geom_bodyid[g2]]
        return {"ncon": n, "ncon_self": int((h1 & h2).sum()), "ncon_ext": int((h1 ^ h2).sum())}

    def __call__(self, records: bool = False) -> dict:
        return {**self.penetration(records), **self.limits(), **self.contacts()}


def hud_line(t: float, name: str, mt: dict, extra: dict | None = None, rtf: float | None = None) -> str:
    s = (f"t={t:6.2f}s {name:14s} pen {mt['pen_checked']:5.2f} mm"
         + (f" ({mt['pen_checked_pair']})" if mt.get("pen_checked_pair") else "")
         + f" | excl +{mt['pen_excl_growth']:.2f} mm"
         + f" | limit {mt['limit_excess']:5.2f} deg" + (f" ({mt['limit_joint']})" if mt.get("limit_joint") else "")
         + (f" coupled {mt['coupled_excess']:.3f} ({mt['coupled_tendon']})" if mt.get("coupled_tendon") else "")
         + f" | contacts {mt['ncon']} (self {mt['ncon_self']}, ext {mt['ncon_ext']})")
    for k, v in (extra or {}).items():
        if isinstance(v, (int, float)) and np.isfinite(v):
            s += f" | {k} {v:.2f}"
    if rtf is not None:
        s += f" | RTF {rtf:.2f}"
    return s


# =================================================================================================================
# the world
# =================================================================================================================
class World:
    def __init__(self, body: dict | None = None, table: bool = False, task=None, subject: dict | None = None):
        """body: task.yaml `body:` overrides; subject: a task.yaml `subject:` override (None = drink_water's own,
        the SMPL-X neutral body since its version 2). An SMPL-X subject whose model files and generated outputs are
        missing raises FileNotFoundError (hgb view then falls back: viz.live)."""
        from ..sim.scene import build_scene
        task = task or _default_task()
        furniture = [dict(it) for it in task.spec.get("scene", {}).get("furniture", [])
                     if table or it.get("type") != "table"]
        self.body_overrides = dict(body or {})
        self.subject_override = dict(subject) if subject else None
        ov = {"scene": {"objects": [], "furniture": furniture}, "body": self.body_overrides}
        if self.subject_override:
            ov["subject"] = self.subject_override
        self.scene = build_scene(task, overrides=ov)
        sc = self.scene
        xml = sc.xml
        i = xml.rindex("</worldbody>")
        self.xml = xml[:i] + PROPS_XML + xml[i:]
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        m = self.model
        # every Scene index must survive the appended props
        assert m.nu == sc.model.nu and m.jnt_qposadr[m.joint("Hips").id] == sc.root_qadr
        assert m.nq == sc.model.nq + 7 and m.nbody == sc.model.nbody + 3
        self.data = mujoco.MjData(m)
        self.hooks = list(sc.hooks)
        for h in self.hooks:
            h.bind(m, self.data)
        self.act_obj = actuation(m)
        self.root_dof = sc.root_dof
        self.ctrlrange0 = m.actuator_ctrlrange.copy()
        self.dt = float(m.opt.timestep)
        self.steps_per_tick = 1.0 / (CONTROL_HZ * self.dt)
        self.b_cyl, self.b_shelf, self.b_block = (m.body(f"viz_{p}").id for p in PROPS)
        self.g_cyl = m.geom("viz_cyl").id
        self.cyl_qadr = int(m.jnt_qposadr[m.joint("viz_cyl_free").id])
        self.cyl_dadr = int(m.jnt_dofadr[m.joint("viz_cyl_free").id])
        self.mocap = {"shelf": int(m.body_mocapid[self.b_shelf]), "block": int(m.body_mocapid[self.b_block])}
        self.prop_body = {"cyl": self.b_cyl, "shelf": self.b_shelf, "block": self.b_block}
        q0, v0, c0 = sc.initial_state()
        self.q_seated = np.concatenate([q0, [*PARK_CYL, 1.0, 0.0, 0.0, 0.0]])
        self.v_seated = np.concatenate([v0, np.zeros(6)])
        self.c_seated = c0.copy()
        self.q_pose = np.concatenate([sc.pose_qpos, [*PARK_CYL, 1.0, 0.0, 0.0, 0.0]])
        self.kin = Kin(m)
        self.metrics = Metrics(self)
        self.setup: Setup | None = None
        self.t0 = 0.0
        self.tick_k = 0
        self.active_props: set[str] = set()
        self._channels = (None, None)
        self.body_options = self._body_options()

    @property
    def subject(self) -> dict:
        """The built subject: set / version / id (+ mass_kg, stature_m) from the scene constants."""
        c = self.scene.constants.get("subject", {})
        return {k: c.get(k) for k in ("set", "version", "id", "mass_kg", "stature_m")}

    def _body_options(self) -> dict:
        b = self.scene.body          # what was built (body.Body records its limits and v3 options)
        return {"hand": b.hand, "pads": b.pads, "limits": b.limits, **b.options}

    # ---------------------------------------------------------------------------------------------------------
    def act(self, name: str) -> int:
        return self.scene.actuator_names.index(name)

    def qadr(self, joint: str) -> int:
        return int(self.model.jnt_qposadr[self.model.joint(joint).id])

    def q_with(self, angles: dict, q: np.ndarray | None = None) -> np.ndarray:
        """q (default the seated pose) with the given joint angles, each clipped 0.5 deg inside its joint's range: the
        scenarios' poses are written in raw joint angles, and a value authored for one hand's coordinates (hand v2's
        SOMA-rest thumb) can lie outside another's range (hand v3 on SMPL-X), which would start the replay past a
        limit."""
        q = np.array(self.q_seated if q is None else q, float)
        m = self.model
        for n, v in angles.items():
            j = m.joint(n).id
            if m.jnt_limited[j] and m.jnt_type[j] == 3:          # hinge with a range
                lo, hi = m.jnt_range[j]
                v = float(np.clip(v, lo + np.radians(0.5), hi - np.radians(0.5)))
            q[self.qadr(n)] = v
        return q

    @property
    def t(self) -> float:
        return float(self.data.time - self.t0)

    def _place_props(self, props: dict) -> None:
        m, d = self.model, self.data
        self.active_props = set(props)
        for name, mid in self.mocap.items():
            if name in props:
                pos, quat = props[name]
                d.mocap_pos[mid] = pos
                d.mocap_quat[mid] = quat
            else:
                d.mocap_pos[mid] = PARK_MOCAP if name == "shelf" else (PARK_MOCAP[0], PARK_MOCAP[1] - 0.5, PARK_MOCAP[2])
                d.mocap_quat[mid] = (1, 0, 0, 0)
        a, v = self.cyl_qadr, self.cyl_dadr
        if "cyl" in props:
            pos, quat = props["cyl"]
            d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = pos, quat
            m.geom_contype[self.g_cyl], m.geom_conaffinity[self.g_cyl] = 1, 1
            m.body_gravcomp[self.b_cyl] = 0.0
        else:
            d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = PARK_CYL, (1, 0, 0, 0)
            m.geom_contype[self.g_cyl], m.geom_conaffinity[self.g_cyl] = 0, 0
            m.body_gravcomp[self.b_cyl] = 1.0          # parked: floats, collides with nothing
        d.qvel[v:v + 6] = 0.0

    def start(self, setup: Setup) -> None:
        """Reset to the setup's initial state (props placed, channels at their start values)."""
        m, d = self.model, self.data
        self.setup = setup
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.q_seated if setup.qpos is None else setup.qpos
        d.qvel[:] = self.v_seated if setup.qvel is None else setup.qvel
        m.actuator_ctrlrange[:] = self.ctrlrange0
        if setup.overdrive:
            jt = m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
            m.actuator_ctrlrange[jt, 0] -= OVERDRIVE_RAD
            m.actuator_ctrlrange[jt, 1] += OVERDRIVE_RAD
        self._place_props(setup.props)
        targets, grip, stiff = setup.plan(0.0)
        d.ctrl[:] = targets
        set_channels(m, stiff, grip)
        self._channels = (stiff.copy(), grip.copy())
        mujoco.mj_forward(m, d)
        for h in self.hooks:
            h.reset(m, d)
        mujoco.mj_forward(m, d)
        self.t0 = float(d.time)
        self.tick_k = 0
        self.metrics.reset_baseline()
        if setup.extra_reset is not None:
            setup.extra_reset(self)

    def tick(self) -> None:
        """One control tick (1/60 s): the plan's targets and channels at the tick's start, then the physics."""
        m, d = self.model, self.data
        targets, grip, stiff = self.setup.plan(self.t)
        d.ctrl[:] = targets
        s0, g0 = self._channels
        if s0 is None or not (np.array_equal(stiff, s0) and np.array_equal(grip, g0)):
            set_channels(m, stiff, grip)
            self._channels = (stiff.copy(), grip.copy())
        k = self.tick_k
        n = int(round((k + 1) * self.steps_per_tick) - round(k * self.steps_per_tick))
        physics_step(m, d, self.root_dof, self.hooks, n, act=self.act_obj)
        self.tick_k += 1
        if not np.isfinite(d.qpos).all():
            raise FloatingPointError(f"simulation unstable at t={self.t:.3f}s")

    def extra(self) -> dict:
        return self.setup.extra(self) if (self.setup is not None and self.setup.extra is not None) else {}

    # ---------------------------------------------------------------------------------------------------------
    def body_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self.model.body(name).id].copy()

    def contact_force(self, bodies_a, bodies_b) -> float:
        """Sum of contact normal forces (N) between two body-id sets."""
        m, d = self.model, self.data
        a, b = np.zeros(m.nbody, bool), np.zeros(m.nbody, bool)
        a[list(bodies_a)] = True
        b[list(bodies_b)] = True
        f6 = np.zeros(6)
        tot = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (a[b1] and b[b2]) or (a[b2] and b[b1]):
                mujoco.mj_contactForce(m, d, i, f6)
                tot += f6[0]
        return float(tot)

    def subtree(self, root: str) -> list[int]:
        r = self.model.body(root).id
        out = []
        for b in range(self.model.nbody):
            a = b
            while a > 0 and a != r:
                a = self.model.body_parentid[a]
            if a == r:
                out.append(b)
        return out


def run_headless(world: World, setup: Setup, seconds: float | None = None, name: str = "",
                 hud: Callable[[str], None] | None = print) -> dict:
    """Step a setup for `seconds` (default its duration) without a viewer; print one HUD line per simulated second.
    Returns the worst values seen (metrics sampled every 0.1 s)."""
    world.start(setup)
    T = setup.duration if seconds is None else float(seconds)
    # fresh trackers for every call (scenario); "where" = the pair / joint and time of each worst value
    worst = {"pen_checked": 0.0, "pen_excl_growth": 0.0, "limit_excess": 0.0, "ncon_max": 0, "where": {}}
    n_ticks = int(round(T * CONTROL_HZ))
    t_wall = time.perf_counter()
    for k in range(n_ticks):
        world.tick()
        if (k + 1) % 6 == 0 or k == n_ticks - 1:
            mt = world.metrics()
            for key, wk in (("pen_checked", "pen_checked_pair"), ("pen_excl_growth", "pen_excl_growth_pair"),
                            ("limit_excess", "limit_joint")):
                if mt[key] > worst[key]:
                    worst[key] = mt[key]
                    worst["where"][key] = f"{mt.get(wk)} @ {world.t:.1f} s"
            worst["ncon_max"] = max(worst["ncon_max"], mt["ncon"])
            if hud is not None and ((k + 1) % int(CONTROL_HZ) == 0 or k == n_ticks - 1):
                wall = time.perf_counter() - t_wall
                hud(hud_line(world.t, name, mt, world.extra(), rtf=world.t / max(wall, 1e-9)))
    worst["extra"] = world.extra()
    worst["t"] = world.t
    worst["wall_s"] = time.perf_counter() - t_wall
    return worst
