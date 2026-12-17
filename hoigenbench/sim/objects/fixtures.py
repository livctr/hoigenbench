"""Handle-family test fixtures: a drawer, a hinged cabinet door, a lever, a rotary knob.

Each fixture is a static MOUNT (a carcass / plate / panel standing on the table, no joint: furniture-like) with one
MOVING part on a real mechanical joint (slide or hinge) inside the mount's own body tree, and the operable HANDLE as a
logged object frame, so a policy sees the handle's pose in obs (obj_pos / obj_quat), the joint displacement in
obs["extra"]["<name>_q"] (m for a slide, rad for a hinge) and everything else in constants (info). Nothing acts on
the body: the mechanism forces are the joint's own friction (frictionloss), damping, linear spring and end stops,
plus, where the real hardware is nonlinear (magnetic catch, detents, soft-close pull-in), a FixtureHook that sets the
joint's spring reference before every physics step so that the passive spring force equals the force-displacement
curve at the joint's current position (the pattern of remote.RemoteHook: an internal force of the object, from its
own position only; it never writes qpos / qvel / qfrc / xfrc). The audit (skills/audit.py) classifies such hooks as
object mechanisms (module hoigenbench.sim.objects) and does not inspect joints; contacts between the mount and its
moving part are removed by MuJoCo's parent-child filter (the closed position is the joint's lower limit).

Builder types (all in this module; scene.py imports it as "fixtures"):
    drawer         slide joint, bar pull (or round knob) on the front, Coulomb friction + damping, end stops,
                   optional soft-close (OFF by default)
    cabinet_door   vertical hinge (left or right edge), vertical bar pull near the free edge, magnetic catch, hinge
                   friction, a stop at 0 and at the hinge's maximum opening; optional self-closing hinge (OFF)
    lever          a door lever on a horizontal spindle with a return spring and a stop (variant "door", default), or
                   a single-handle faucet lever lifted about a horizontal axis and held by friction (variant "faucet")
    knob           a stove control knob on a front panel (axis toward the user) or a cooktop (axis up): friction, an
                   OFF detent (optional periodic detents), stops at 0 and the end of its range

Frames. The mount frame is the builder's pos / quat (task.yaml `on_table: [x, y]` puts it on the table top; `yaw_deg`
turns it): origin on the table top under the middle of the mount's FRONT face (the face toward the subject), x to
the subject's right, y away from the subject (into the cabinet), z up. The logged handle frame: z along the GRASP
axis (a bar's axis from one end, a lever's axis from its root to its free end, a knob's rotation axis pointing out of
the panel toward the user), origin at the axis' start; constants radius / height describe it as a cylinder for the
skills' scene model (skills/scene.py), so keep-outs and wrap shapes see the bar, not the cabinet.

Constants per fixture (constants["objects"][name]):
    kind "fixture", fixture (type), entity, radius, height, mass (the handle), parts [moving, mount] (audit groups),
    handle {type bar|knob|lever, radius, length, projection, clearance, centre_local, axis_local, out_local, ...},
    joint {name, type slide|hinge, axis_world, pivot_world (hinge), range, units m|rad, q_closed, frictionloss, damping,
           stiffness, springref, armature, ...}, handle_pose0 {pos, quat} (the handle frame at q = 0, world),
    mount {entity, pos, quat, front_normal_world, box_world (centre, half sizes, R)}, moving {entity, mass},
    model (the nonlinear force model the hook applies: catch / detent / soft_close / self_close), refs (sources).
    handle_pose_at(const, q) gives the handle frame for any joint displacement (pure geometry, planners may use it).

Sources (every friction / damping / spring / catch / detent number; [V] read on the source page, [A] abstract or
listing only, [E] estimate; geometry and masses below each builder):
    jain2010   Jain A, Nguyen H, Rath M, Okerman J, Kemp CC (2010). The complex structure of simple devices: a survey
               of trajectories and forces that open doors and drawers. Proc. IEEE RAS/EMBS BioRob 2010. Fig. 6-7,
               Sec. IV-B: force to start opening 14 real drawers ~2.5-20 N (median ~5-7.5 N), 15 kitchen cabinet doors
               ~2-10 N (9 of 15 in the lowest ~2.5 N bin, a closing spring peaking near 4 deg); drawer opening speed
               0.14 +- 0.068 m/s; drawer travel 0.20-0.47 m; cabinet doors 0.2-0.5 m wide. [V]
    bhma_a1569 ANSI/BHMA A156.9 (cabinet hardware) drawer-slide test reports, Integrity Testing Laboratories for
               Hardware Resources: 301FU18 ball-bearing slide 17.8 N opening force with a 45 kg load (mu ~0.04),
               303FU22 15.6 N (mu ~0.035); A156.9-2003 4.11.5.1 requires pull forces < 49.8 N (a ceiling). [V]
    mcmaster_sc McMaster-Carr self-closing drawer slides: opening force 27-44 N (out of the self-close). [V]
    gs_l52145  soft-close slide datasheet GS-L52145: soft-close engages 50 mm from closed. [V]
    hafele_catch Hafele UK catalogue p. 23T8-136: magnetic catch "2 kg pull across a 2 mm gap". [V]
    sugatsune_mc Sugatsune MC-K magnetic catches rated 5.2 / 6.1 lbf (23 / 27 N) at contact (an upper bound). [V]
    hettich_sensys Hettich Sensys hinge: automatic closing angle 35 deg. [V]
    en1906     EN 1906:2012 3.28 note 1: spring-assisted levers' operating angle "usually restricted to 40 deg";
               5.7.2 torque to operate spring-assisted levers <= 1.5 N m (grades 1-2) / 2.4 (grades 3-4), unsprung
               return torque <= 0.6 / 1.5 N m (ceilings). [V] (iTeh sample; TUV SUD PSB report 7191273309)
    tuv_lever  TUV SUD PSB test report 7191273309-MEC21/01-MHA (d line U19 lever, EN 1906): measured torque 0.2 N m
               before the durability test (0.1 after). [V]
    hafele_lever Hafele HUKP-0101-05 straight lever (NBS Source): length 130 mm, grip 19 mm, height 68 mm, rose 52 mm. [V]
    ada2010    2010 ADA Standards 309.4 (operable parts <= 22.2 N, no tight grasping or twisting: a ceiling) and
               404.2.7 (door hardware 865-1220 mm above the floor). [V]
    sedal_en35 Sedal EN-35 S ceramic cartridge: operating torque open-close 0.25-0.40 N m, opening angle 23 deg. [V]
    genebre_d35 Genebre 100053 D35 cartridge: opening torque 0.20 N m, opening angle 25 deg. [V]
    sabaf46    Sabaf gas valve model 46 datasheet: closed 0 deg, max flow 90 deg, min 210 deg, push stroke 3-4.5 mm. [V]
    ge_knobs   GE Appliances support: burner knob rotation 90 / 180 / 210 / 270 deg by model. [V]
    robertshaw Robertshaw infinite switch sell sheets 150-2913 / 150-2566: Low at a 45 deg arc from Off. [V]
    ikea_bagganas IKEA BAGGANAS handle: hole spacing 128 mm, projection 31 mm. [V]
    hafele_bar Hafele 155.99.017 bar pull: 128 mm centres, 12 mm bar. [V]
    richelieu_128 Richelieu BP3487128: 128 mm centres, 35 mm projection. [A]
    blum_hinges Blum "number of hinges": 2 hinges for 4-6 kg doors up to 600 mm wide. [V]
    mdf_density MDF 710-780 kg/m3 (EN 323 values in Finsa / Kronospan / Laminex data sheets). [A]
The catalog's fixture-part entries (hoigenbench/grasp/catalog.yaml: drawer_pull_bar, door_lever, stove_knob) give the
same hardware classes; the dimensions below follow them except where a verified listing differs (the lever: Hafele's
19 mm grip instead of the catalog's estimated 16 mm).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, quat_mul, quat_to_mat

# contact: the mount like furniture (static, collides with the body and props), the moving part and the handle like
# the other props (cup / remote: condim 4, the props' solref; contype 16 / conaffinity 17 meet the body, the table,
# furniture and other props)
MOUNT_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PROP_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                'contype="16" conaffinity="17" group="0"')
VISUAL = 'contype="0" conaffinity="0" group="1"'
WOOD_RGBA = "0.80 0.70 0.55 1"
FRONT_RGBA = "0.93 0.92 0.88 1"
METAL_RGBA = "0.62 0.63 0.66 1"
KNOB_RGBA = "0.12 0.12 0.13 1"
STOP_SOLREF = "0.005 1"          # end stops: a stiff limit (chosen; MuJoCo's default 0.02 lets a 3 kg drawer overrun)
STOP_SOLIMP = "0.95 0.99 0.001"

RHO_MDF = 750.0                  # kg/m3, mid of 710-780 (mdf_density) [A]
RHO_PLY = 680.0                  # kg/m3, birch plywood (estimate) [E]
G = 9.81


def _rot(axis, ang) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def _mat_quat(R) -> np.ndarray:
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, float)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _frame(x_axis=None, z_axis=None) -> np.ndarray:
    """Rotation with the given z axis (and x as close as possible to x_axis)."""
    z = np.asarray(z_axis, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(x_axis if x_axis is not None else ([1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0]), float)
    x = x - z * float(x @ z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def _mount(ctx: BuildContext) -> tuple[np.ndarray, np.ndarray]:
    p = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    return p, q / np.linalg.norm(q)


def handle_pose_at(const: dict, q: float) -> tuple[np.ndarray, np.ndarray]:
    """World pose (p, R) of a fixture's handle frame at joint displacement q (m / rad), from its constants alone."""
    j = const["joint"]
    p0 = np.asarray(const["handle_pose0"]["pos"], float)
    R0 = quat_to_mat(const["handle_pose0"]["quat"])
    ax = np.asarray(j["axis_world"], float)
    if j["type"] == "slide":
        return p0 + float(q) * ax, R0
    c = np.asarray(j["pivot_world"], float)
    Rq = _rot(ax, float(q))
    return c + Rq @ (p0 - c), Rq @ R0


def joint_q_from_pose(const: dict, p_handle) -> float:
    """The joint displacement implied by a measured handle position (the inverse of handle_pose_at, projected)."""
    j = const["joint"]
    p0 = np.asarray(const["handle_pose0"]["pos"], float)
    ax = np.asarray(j["axis_world"], float)
    p = np.asarray(p_handle, float)
    if j["type"] == "slide":
        return float((p - p0) @ ax)
    c = np.asarray(j["pivot_world"], float)
    a = p0 - c
    b = p - c
    a = a - ax * float(a @ ax)
    b = b - ax * float(b @ ax)
    return float(math.atan2(float(np.cross(a, b) @ ax), float(a @ b)))


# ---- the mechanism's nonlinear forces ------------------------------------------------------------------------------
def model_force(model: dict, q: float) -> float:
    """Generalised passive force (N or N m, + = increasing q) of the nonlinear terms at displacement q."""
    tau = 0.0
    c = model.get("catch")
    if c:                                    # magnetic catch: F(g) = F_rated exp(-(g - g_rated) / lam) at radius r
        g = c["gap0"] + c["r"] * math.sin(max(q, 0.0))
        F = c["F_rated"] * math.exp(-(g - c["gap_rated"]) / c["lam"])
        tau -= F * c["r"] * math.cos(max(q, 0.0))
    s = model.get("self_close")
    if s:                                    # self-closing hinge: closing torque, peak at q_peak, zero at q_end
        if 0.0 < q < s["q_end"]:
            tau -= s["tau_peak"] * (q / s["q_peak"] if q <= s["q_peak"] else (s["q_end"] - q) / (s["q_end"] - s["q_peak"]))
    d = model.get("detent")
    if d:                                    # OFF detent: pulled into 0 over [0, w/2], snapped out over [w/2, w]
        w = d["width"]
        if 0.0 <= q <= w:
            tau -= d["tau"] * math.sin(2.0 * math.pi * q / w)
        p = d.get("pitch")
        if p and q > w:                      # periodic detents of a rotary switch
            tau -= d.get("tau_periodic", d["tau"]) * math.sin(2.0 * math.pi * (q - w) / p)
    sc = model.get("soft_close")
    if sc and 0.0 < q < sc["engage"]:        # soft-close pull-in over the last `engage` m
        tau -= sc["F"]
    return tau


class FixtureHook(Hook):
    """The fixture's nonlinear forces (model_force) through the joint's spring reference, the soft-close damping, and
    the joint displacement in obs extra (<name>_q). Internal to the object (the moving part vs its own mount)."""

    def __init__(self, name: str, joint: str, model: dict, k_real: float, ref_real: float):
        # k_real / ref_real: the joint's REAL linear spring (a lever's return spring; 0 = none). A joint with
        # nonlinear terms but no real spring carries a nominal stiffness in the XML only so that the hook can set its
        # reference: the hook then cancels that nominal spring (passive = real spring + nonlinear terms exactly)
        self.name, self.joint, self.model = name, joint, dict(model)
        self.k_real, self.ref_real = float(k_real), float(ref_real)

    def bind(self, model, data) -> None:
        import mujoco
        self.jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)
        self.qadr = int(model.jnt_qposadr[self.jid])
        self.dadr = int(model.jnt_dofadr[self.jid])
        self.k = float(model.jnt_stiffness[self.jid])
        self.c0 = float(model.dof_damping[self.dadr])

    def _apply(self, model, data) -> None:
        q = float(data.qpos[self.qadr])
        if self.k > 0 and any(self.model.get(k) for k in ("catch", "detent", "self_close", "soft_close")):
            # passive -k (q - ref) = -k_real (q - ref_real) + nl(q)  <=>  ref = q + (-k_real (q - ref_real) + nl) / k
            want = -self.k_real * (q - self.ref_real) + model_force(self.model, q)
            model.qpos_spring[self.qadr] = q + want / self.k
        sc = self.model.get("soft_close")
        if sc:
            model.dof_damping[self.dadr] = self.c0 + (sc["c"] if q < sc["engage"] else 0.0)

    def reset(self, model, data) -> None:
        self._apply(model, data)

    def before_step(self, model, data) -> None:
        self._apply(model, data)

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_q": float(data.qpos[self.qadr])}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self._apply(model, data)


# ---- shared pieces ---------------------------------------------------------------------------------------------------
def _box(name, c, h, attrs, mass=None, rgba=WOOD_RGBA) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {attrs}{m}/>'


def _panel_mass(h, rho) -> float:
    return 8.0 * float(np.prod(h)) * rho


def _bar_pull(prefix: str, length: float, radius: float, centres: float, off: float, post_r: float,
              mass: float) -> list[str]:
    """A bar pull in its handle frame: the bar from (0, 0, 0) to (0, 0, length) along z, the two posts along +y back to
    the face at y = off (the face is at local +y)."""
    z1, z2 = 0.5 * (length - centres), 0.5 * (length + centres)
    mb = mass * 0.7
    mp = mass * 0.15
    return [f'<geom name="{prefix}_bar" type="cylinder" fromto="0 0 0 0 0 {f(length)}" size="{f(radius)}" '
            f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(mb)}"/>',
            f'<geom name="{prefix}_post0" type="cylinder" fromto="0 0 {f(z1)} 0 {f(off)} {f(z1)}" size="{f(post_r)}" '
            f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(mp)}"/>',
            f'<geom name="{prefix}_post1" type="cylinder" fromto="0 0 {f(z2)} 0 {f(off)} {f(z2)}" size="{f(post_r)}" '
            f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(mp)}"/>']


def _joint_xml(name, jtype, axis, rng, frictionloss, damping, stiffness=0.0, springref=0.0, armature=0.0) -> str:
    return (f'<joint name="{name}" type="{jtype}" axis="{fv(axis)}" range="{fv(rng)}" limited="true" '
            f'frictionloss="{f(frictionloss)}" damping="{f(damping)}" stiffness="{f(stiffness)}" '
            f'springref="{f(springref)}" armature="{f(armature)}" solreflimit="{STOP_SOLREF}" '
            f'solimplimit="{STOP_SOLIMP}"/>')


def _finish(name: str, p0, q0, mount_xml: str, mount_box_local: tuple, moving_name: str, moving_mass: float,
            handle_body: str, handle: dict, joint: dict, model: dict, params: dict, refs: list, k_real: float,
            ref_real: float, kind: str, handle_mass: float) -> ObjectParts:
    """Common bookkeeping: world-frame constants from the local layout, the hook, the ObjectParts."""
    R0 = quat_to_mat(q0)
    # world poses at q = 0 (forward kinematics of the local chain, given in `joint` / `handle`)
    Hp, HR = handle["_pose_mount"]                       # handle frame in the mount frame at q = 0
    hp_w = p0 + R0 @ Hp
    hR_w = R0 @ HR
    ax_w = R0 @ np.asarray(joint["_axis_mount"], float)
    j = {k: v for k, v in joint.items() if not k.startswith("_")}
    j["axis_world"] = [float(x) for x in ax_w]
    if joint["type"] == "hinge":
        j["pivot_world"] = [float(x) for x in (p0 + R0 @ np.asarray(joint["_pivot_mount"], float))]
    h = {k: v for k, v in handle.items() if not k.startswith("_")}
    c_b, h_b = mount_box_local
    const = {
        "entity": name, "kind": "fixture", "fixture": kind, "mass": float(handle_mass),
        "radius": float(handle["radius"]), "height": float(handle["length"]),
        "up_axis": [0, 0, 1],
        "handle": h, "joint": j,
        "handle_pose0": {"pos": [float(x) for x in hp_w], "quat": [float(x) for x in _mat_quat(hR_w)]},
        "mount": {"entity": f"{name}_mount", "pos": [float(x) for x in p0], "quat": [float(x) for x in q0],
                  "front_normal_world": [float(x) for x in (R0 @ np.array([0.0, -1.0, 0.0]))],
                  "box_world": {"centre": [float(x) for x in (p0 + R0 @ np.asarray(c_b))],
                                "half": [float(x) for x in h_b], "quat": [float(x) for x in q0]}},
        "moving": {"entity": moving_name, "mass": float(moving_mass)},
        "parts": [moving_name, f"{name}_mount"],
        "model": model, "params": {k: v for k, v in params.items()}, "refs": refs,
    }
    hook = FixtureHook(name, j["name"], model, k_real, ref_real)
    xml = f'<body name="{name}_mount" pos="{fv(p0)}" quat="{fv(q0)}">\n{mount_xml}\n</body>'
    ents = {f"{name}_mount": [f"{name}_mount"], moving_name: [moving_name], name: [handle_body]}
    if moving_name == handle_body:
        ents = {f"{name}_mount": [f"{name}_mount"], name: [handle_body]}
        const["parts"] = [f"{name}_mount"]
    return ObjectParts(name=name, worldbody=xml, entities=ents, object_frames={name: handle_body},
                       constants={name: const}, hooks=[hook])


# ---- drawer ---------------------------------------------------------------------------------------------------------
DRAWER = {
    # carcass (a desktop drawer unit standing on the table; its front face toward the subject)
    "width": 0.42, "depth": 0.40, "height": 0.16, "panel": 0.015,
    "front_thickness": 0.019, "front_gap": 0.004, "slide_clear": 0.0127,     # 1/2-in side-mount slides (bhma_a1569)
    "travel": 0.30,               # m, full extension (jain2010: 0.20-0.47 m; a 350 mm slide gives ~300 mm)
    "frictionloss": 6.0,          # N: the median force to start opening 14 real drawers, ~5-7.5 N (jain2010) [V]
    "damping": 5.0,               # N s/m: ball-bearing slides have little viscous drag (estimate) [E]
    "contents_kg": 0.0,           # added mass in the box (kg)
    "soft_close": False,          # pull-in + damper over the last 50 mm (gs_l52145 engagement [V]; force [E])
    "soft_close_N": 15.0, "soft_close_engage": 0.05, "soft_close_c": 300.0,
    # bar pull (catalog drawer_pull_bar: 128 mm centres, 10 mm bar, bar axis 28 mm off the face = 33 mm projection;
    # ikea_bagganas 128 / 31 mm, richelieu_128 35 mm, hafele_bar 12 mm bar)
    "pull": "bar", "bar_length": 0.141, "bar_radius": 0.005, "bar_centres": 0.128, "bar_off": 0.028,
    "post_radius": 0.005, "pull_mass": 0.05,     # kg (catalog estimate) [E]
    "knob_radius": 0.0175, "knob_length": 0.035,    # round knob option: ikea ENERYDA 35 x 35 mm [V]
    "pull_height": 0.5,           # fraction of the front's height
    "handle_dz": 0.0,             # m, the pull moved up / down on the front (bench perturbation of the handle height)
}


@register("drawer")
def build_drawer(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DRAWER, **(params or {})}
    p0, q0 = _mount(ctx)
    W, D, H, t = d["width"], d["depth"], d["height"], d["panel"]
    tf, gap, sc = d["front_thickness"], d["front_gap"], d["slide_clear"]
    # 2026-12-11 (take_out_sweater, opt-in): param `top_overhang` (m, not in DRAWER, so the default
    # XML and constants stay identical): the top panel projects this far in front of the CLOSED drawer front's face (a
    # dresser top proud of its drawer fronts); the overlay front then stops `gap` below the top panel (its top edge
    # lowered by `panel`), the pull stays where it was. mount.box_world (the carcass) is unchanged.
    tov = float(d.get("top_overhang") or 0.0)
    ty0 = -(d["front_thickness"] + tov) if tov > 0 else 0.0    # mount-frame y of the top's front edge
    mount = [
        _box(f"{name}_mount_bottom", (0, D / 2, t / 2), (W / 2, D / 2, t / 2), MOUNT_CONTACT),
        _box(f"{name}_mount_top", (0, (D + ty0) / 2, H - t / 2), (W / 2, (D - ty0) / 2, t / 2), MOUNT_CONTACT),
        _box(f"{name}_mount_left", (-W / 2 + t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2 - t), MOUNT_CONTACT),
        _box(f"{name}_mount_right", (W / 2 - t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2 - t), MOUNT_CONTACT),
        _box(f"{name}_mount_back", (0, D - t / 2, H / 2), (W / 2 - t, t / 2, H / 2 - t), MOUNT_CONTACT),
    ]
    # the drawer: an overlay front (covers the carcass less `gap` all round) and an open box behind it, inside the
    # carcass between the slides; the moving body's origin on the carcass face at mid height, slide axis -y (out)
    zc = H / 2
    Hf = H - 2 * gap
    bw = W / 2 - t - sc                                    # box half width (outer)
    bh = (H - 2 * t - 0.01) / 2                            # box half height (5 mm clear top and bottom)
    bd = (D - t - 0.02) / 2                                # box half depth
    pt = 0.012                                             # box side panels 12 mm ply
    pb = 0.006                                             # 6 mm bottom
    front_h = (W / 2 - gap, tf / 2, Hf / 2)
    front_c = (0, -tf / 2, 0)
    if tov > 0:                                            # the front ends `gap` below the overhanging top
        front_h = (W / 2 - gap, tf / 2, (Hf - t) / 2)
        front_c = (0, -tf / 2, -t / 2)
    parts = [("front", front_c, front_h, RHO_MDF, FRONT_RGBA),
             ("bottom", (0, bd, -bh + pb / 2), (bw, bd, pb / 2), RHO_PLY, WOOD_RGBA),
             ("side_l", (-bw + pt / 2, bd, 0), (pt / 2, bd, bh), RHO_PLY, WOOD_RGBA),
             ("side_r", (bw - pt / 2, bd, 0), (pt / 2, bd, bh), RHO_PLY, WOOD_RGBA),
             ("back", (0, 2 * bd - pt / 2, 0), (bw - pt, pt / 2, bh), RHO_PLY, WOOD_RGBA)]
    geoms, m_box = [], 0.0
    for nm, c, h, rho, rgba in parts:
        m = _panel_mass(h, rho)
        m_box += m
        geoms.append(_box(f"{name}_drawer_{nm}", c, h, PROP_CONTACT, mass=m, rgba=rgba))
    if d["contents_kg"] > 0:
        geoms.append(_box(f"{name}_drawer_load", (0, bd, -bh + pb + 0.01), (bw - pt, bd - pt, 0.01), VISUAL,
                          mass=float(d["contents_kg"]), rgba="0.5 0.5 0.5 0.3"))
    # 2026-12-09 (cabinet_knob, opt-in): param `insert` (not in DRAWER, so the default XML and
    # constants stay identical): boxes fixed in the drawer box, e.g. an organizer's raised tool holder; each
    # {"name", "size": [hx, hy, hz] (half sizes), "pos": [x, y, z]} in the moving frame (origin on the carcass face at
    # mid height, +y into the box); plywood density, the box's contact class
    for ins in d.get("insert") or ():
        h = tuple(float(v) for v in ins["size"])
        m = _panel_mass(h, RHO_PLY)
        m_box += m
        geoms.append(_box(f"{name}_drawer_ins_{ins['name']}", tuple(float(v) for v in ins["pos"]), h, PROP_CONTACT,
                          mass=m, rgba=WOOD_RGBA))
    m_moving = m_box + float(d["contents_kg"]) + float(d["pull_mass"])
    zp = (d["pull_height"] - 0.5) * Hf + float(d["handle_dz"])   # pull height on the front (moving frame)
    jname = f"{name}_slide"
    if d["pull"] == "bar":
        L, rb, off = d["bar_length"], d["bar_radius"], d["bar_off"]
        hp_mov = np.array([-L / 2, -tf - off, zp])          # handle frame origin: the bar's left end
        hR = _frame(x_axis=[0, 0, -1.0], z_axis=[1.0, 0, 0])   # z along the bar (+x), x down
        hgeoms = _bar_pull(name, L, rb, d["bar_centres"], off, d["post_radius"], d["pull_mass"])
        handle = {"type": "bar", "radius": rb, "length": L, "projection": off + rb, "clearance": off - rb,
                  "centres": d["bar_centres"], "axis_local": [0, 0, 1], "centre_local": [0, 0, L / 2],
                  "out_local": [float(x) for x in hR.T @ np.array([0, -1.0, 0])]}
    else:                                                  # round knob on the front, axis out of the front
        rk, Lk = d["knob_radius"], d["knob_length"]
        hp_mov = np.array([0.0, -tf, zp])
        hR = _frame(x_axis=[0, 0, 1.0], z_axis=[0, -1.0, 0])
        hgeoms = [f'<geom name="{name}_knob_stem" type="cylinder" fromto="0 0 0 0 0 {f(0.6 * Lk)}" size="{f(0.4 * rk)}" '
                  f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(0.3 * d["pull_mass"])}"/>',
                  f'<geom name="{name}_knob_head" type="cylinder" fromto="0 0 {f(0.6 * Lk)} 0 0 {f(Lk)}" size="{f(rk)}" '
                  f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(0.7 * d["pull_mass"])}"/>']
        handle = {"type": "knob", "radius": rk, "length": Lk, "projection": Lk, "axis_local": [0, 0, 1],
                  "centre_local": [0, 0, 0.8 * Lk], "out_local": [0, 0, 1]}
    hb = f"{name}"
    handle_xml = (f'<body name="{hb}" pos="{fv(hp_mov)}" quat="{fv(_mat_quat(hR))}">' + "".join(hgeoms) + "</body>")
    jx = _joint_xml(jname, "slide", (0, -1, 0), (0.0, d["travel"]), d["frictionloss"], d["damping"],
                    stiffness=1.0 if d["soft_close"] else 0.0, springref=0.0)
    moving = (f'<body name="{name}_drawer" pos="0 0 {f(zc)}">{jx}' + "".join(geoms) + handle_xml + "</body>")
    model = {}
    if d["soft_close"]:
        model["soft_close"] = {"F": float(d["soft_close_N"]), "engage": float(d["soft_close_engage"]),
                               "c": float(d["soft_close_c"])}
    handle["_pose_mount"] = (np.array([0, 0, zc]) + hp_mov, hR)
    joint = {"name": jname, "type": "slide", "units": "m", "range": [0.0, float(d["travel"])], "q_closed": 0.0,
             "frictionloss": float(d["frictionloss"]), "damping": float(d["damping"]), "stiffness": 0.0,
             "direction": "out (toward the user)", "_axis_mount": (0, -1.0, 0)}
    refs = ["jain2010", "bhma_a1569", "gs_l52145", "ikea_bagganas", "hafele_bar", "richelieu_128", "mdf_density"]
    return _finish(name, p0, q0, "\n".join(mount) + "\n" + moving, ((0, D / 2, H / 2), (W / 2, D / 2, H / 2)),
                   f"{name}_drawer", m_moving, hb, handle, joint, model, d, refs, 0.0, 0.0, "drawer",
                   d["pull_mass"])


# ---- hinged cabinet door ------------------------------------------------------------------------------------------------
DOOR = {
    "width": 0.30, "height": 0.36, "thickness": 0.019,     # door (jain2010: cabinet doors 0.2-0.5 m wide); MDF
    "depth": 0.30, "panel": 0.015, "hinge_side": "left",   # carcass; the hinge on the subject's left edge (or right)
    "max_open_deg": 110.0,        # concealed hinges open ~95-110 deg (estimate for the stop) [E]
    "frictionloss": 0.10,         # N m, hinge friction (estimate; jain2010's lowest bin, ~2.5 N at the handle,
                                  # includes the closing spring) [E]
    "damping": 0.05,              # N m s/rad (estimate) [E]
    "catch": True, "catch_N": 19.6, "catch_gap_rated": 0.002,   # 2 kgf across a 2 mm gap (hafele_catch) [V]
    # the catch as a RANGE (2026-11-14): "high" = the Hafele rating above (default); "low" = sized so
    # that the force to start opening at the handle (catch + hinge friction) is catch_low_handle_N = 2.5 N, the upper
    # edge of the lowest bin of Jain et al. 2010 Fig. 7 left (the minimum tangential force to start opening the
    # cabinet doors of their dataset: most of them in that 0-2.5 N bin, the rest up to ~10 N; read off the figure) [V]
    "catch_level": "high", "catch_low_handle_N": 2.5,
    "catch_gap0": 0.002,          # installed gap at the closed position = the rated gap (the catch is set so) [E]
    "catch_lambda": 0.0015,       # m, exponential fall-off of the pull with the gap (estimate, 1-2 mm) [E]
    "catch_inset": 0.02,          # catch 20 mm in from the free edge (its lever arm = width - inset)
    "self_close": False,          # self-closing hinge (hettich_sensys 35 deg; peak near 4 deg, jain2010)
    "self_close_peak_Nm": 1.0, "self_close_peak_deg": 4.0, "self_close_end_deg": 35.0,
    # vertical bar pull near the free edge: the drawer's 128 mm bar pull, turned upright
    "bar_length": 0.141, "bar_radius": 0.005, "bar_centres": 0.128, "bar_off": 0.028, "post_radius": 0.005,
    "pull_mass": 0.05, "pull_inset": 0.035, "pull_height": 0.5,
    "handle_dz": 0.0,             # m, the pull moved up / down on the door (bench perturbation)
    # 2026-12-04 (opt-in): param `open_deg0` (not in this dict, so the default constants stay
    # identical): > 0 = the door stands open this many degrees at the start (hinge init qpos; constant `q_start` in rad)
}


@register("cabinet_door")
def build_cabinet_door(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DOOR, **(params or {})}
    p0, q0 = _mount(ctx)
    Wd, Hd, td, D, t = d["width"], d["height"], d["thickness"], d["depth"], d["panel"]
    W, H = Wd + 0.004, Hd + 0.004                          # carcass 2 mm larger than the overlay door all round
    mount = [
        _box(f"{name}_mount_bottom", (0, D / 2, t / 2), (W / 2, D / 2, t / 2), MOUNT_CONTACT),
        _box(f"{name}_mount_top", (0, D / 2, H - t / 2), (W / 2, D / 2, t / 2), MOUNT_CONTACT),
        _box(f"{name}_mount_left", (-W / 2 + t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2 - t), MOUNT_CONTACT),
        _box(f"{name}_mount_right", (W / 2 - t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2 - t), MOUNT_CONTACT),
        _box(f"{name}_mount_back", (0, D - t / 2, H / 2), (W / 2 - t, t / 2, H / 2 - t), MOUNT_CONTACT),
    ]
    s = -1.0 if d["hinge_side"] == "left" else 1.0         # hinge edge at x = s * W/2; the door extends toward -s
    pivot = np.array([s * Wd / 2, 0.0, 0.002])             # on the carcass face, the door's bottom
    # opening toward the user (-y): the free edge (at -s) moves to -y => rotation about +z * s
    axis = np.array([0.0, 0.0, s])
    m_door = _panel_mass((Wd / 2, td / 2, Hd / 2), RHO_MDF)
    dg = [_box(f"{name}_door_slab", (-s * Wd / 2, -td / 2, Hd / 2), (Wd / 2, td / 2, Hd / 2), PROP_CONTACT,
               mass=m_door, rgba=FRONT_RGBA)]
    rc = Wd - d["catch_inset"]
    # catch: magnet on the carcass, strike plate on the door's back face (visual only; the force is the hook's)
    dg.append(_box(f"{name}_door_strike", (-s * rc, 0.001, Hd - 0.03), (0.012, 0.001, 0.008), VISUAL, mass=0.001,
                   rgba=METAL_RGBA))
    mount.append(_box(f"{name}_mount_magnet", (s * (Wd / 2 - rc), 0.006, 0.002 + Hd - 0.03), (0.012, 0.005, 0.008),
                      VISUAL, rgba="0.2 0.2 0.2 1"))
    L, rb, off = d["bar_length"], d["bar_radius"], d["bar_off"]
    zp = d["pull_height"] * Hd + float(d["handle_dz"])
    hp_door = np.array([-s * (Wd - d["pull_inset"]), -td - off, zp - L / 2])   # bar's bottom end
    hR = np.eye(3)                                         # z up along the bar
    hgeoms = _bar_pull(name, L, rb, d["bar_centres"], off, d["post_radius"], d["pull_mass"])
    hb = f"{name}"
    handle_xml = f'<body name="{hb}" pos="{fv(hp_door)}">' + "".join(hgeoms) + "</body>"
    model, k_nom = {}, 0.0
    if d["catch"]:
        F_c = float(d["catch_N"])
        if d["catch_level"] == "low":
            rh = Wd - d["pull_inset"]
            F_c = max(0.0, float(d["catch_low_handle_N"]) - float(d["frictionloss"]) / rh) * rh / rc
        elif d["catch_level"] != "high":
            raise ValueError(f"cabinet_door {name}: catch_level high | low, not {d['catch_level']!r}")
        model["catch"] = {"F_rated": F_c, "gap_rated": float(d["catch_gap_rated"]), "level": d["catch_level"],
                          "gap0": float(d["catch_gap0"]), "lam": float(d["catch_lambda"]), "r": float(rc)}
    if d["self_close"]:
        model["self_close"] = {"tau_peak": float(d["self_close_peak_Nm"]),
                               "q_peak": math.radians(d["self_close_peak_deg"]),
                               "q_end": math.radians(d["self_close_end_deg"])}
    if model:
        k_nom = 1.0                                        # N m / rad: the spring the hook re-references every step
    jname = f"{name}_hinge"
    jx = _joint_xml(jname, "hinge", axis, (0.0, math.radians(d["max_open_deg"])), d["frictionloss"], d["damping"],
                    stiffness=k_nom, springref=0.0)
    moving = f'<body name="{name}_door" pos="{fv(pivot)}">{jx}' + "".join(dg) + handle_xml + "</body>"
    handle = {"type": "bar", "radius": rb, "length": L, "projection": off + rb, "clearance": off - rb,
              "centres": d["bar_centres"], "axis_local": [0, 0, 1], "centre_local": [0, 0, L / 2],
              "out_local": [0.0, -1.0, 0.0], "hinge_radius": float(Wd - d["pull_inset"]),
              "_pose_mount": (pivot + hp_door, hR)}
    joint = {"name": jname, "type": "hinge", "units": "rad", "range": [0.0, math.radians(d["max_open_deg"])],
             "q_closed": 0.0, "frictionloss": float(d["frictionloss"]), "damping": float(d["damping"]),
             "direction": "open toward the user", "hinge_side": d["hinge_side"],
             "_axis_mount": axis, "_pivot_mount": pivot}
    refs = ["jain2010", "hafele_catch", "sugatsune_mc", "hettich_sensys", "blum_hinges", "mdf_density"]
    parts = _finish(name, p0, q0, "\n".join(mount) + "\n" + moving, ((0, D / 2, H / 2), (W / 2, D / 2, H / 2)),
                    f"{name}_door", m_door + d["pull_mass"], hb, handle, joint, model, d, refs, 0.0, 0.0,
                    "cabinet_door", d["pull_mass"])
    a0 = float(d.get("open_deg0", 0.0) or 0.0)
    if a0:                                                 # opt-in: the door stands open at the start
        if not 0.0 < a0 <= float(d["max_open_deg"]):
            raise ValueError(f"cabinet_door {name}: open_deg0 must be in (0, {d['max_open_deg']}], not {a0}")
        parts.init_qpos[jname] = [math.radians(a0)]
        parts.constants[name]["q_start"] = math.radians(a0)
    return parts


# ---- lever -------------------------------------------------------------------------------------------------------------
LEVER = {
    "variant": "door",            # "door": spindle toward the user, pushed down against a return spring;
                                  # "faucet": lifted about a horizontal axis along x, held by friction
    "plate_width": 0.24, "plate_height": 0.30, "plate_thickness": 0.04,     # a slab of door standing on the table
    "axis_height": 0.95,          # m above the FLOOR (ada2010 404.2.7: 0.865-1.22 m; jain2010 interior doors peak at
                                  # 0.914 m); used when the mount stands on a table (z of the table top known)
    "point": 1,                   # +1: the free end toward +x (the subject's right), -1 toward -x
    "length": 0.130, "grip_radius": 0.0095, "projection": 0.068, "rose_radius": 0.026,   # hafele_lever [V]
    "mass": 0.15,                 # kg (catalog estimate) [E]
    "range_deg": 40.0,            # spring-assisted levers' operating angle (en1906) [V]
    "return_preload_Nm": 0.5,     # N m at rest: > friction 0.2 (tuv_lever) + the lever's weight moment (estimate) [E]
    "return_end_Nm": 1.0,         # N m at the stop (estimate; below en1906's 1.5 N m ceiling for grades 1-2) [E]
    "frictionloss": 0.2,          # N m (tuv_lever, measured 0.2 before the durability test) [V]
    "damping": 0.005,             # N m s/rad (estimate) [E]
    # faucet variant (sedal_en35 / genebre_d35): opening torque 0.20-0.40 N m, opening angle 23-25 deg
    "faucet_frictionloss": 0.30, "faucet_range_deg": 25.0, "faucet_rest_deg": 0.0,
    # 2026-11-15: the faucet as built before is LOCKED: its hub sphere (r 16 mm) sits 4 mm into the post's top (post
    # to za - 12 mm) - a permanent contact through the hinge axis whose friction holds the lever against 5 N m (frictionloss
    # 0.30) - and + q turned the free end DOWN onto the post (axis +x), not up as documented. "faucet_v2": true = the post
    # ends 2 mm under the hub and + q lifts the free end (axis -x). Off by default: task scenes stay XML-identical.
    "faucet_v2": False,
    "handle_dz": 0.0,             # m, the spindle moved up / down (bench perturbation)
}


@register("lever")
def build_lever(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**LEVER, **(params or {})}
    p0, q0 = _mount(ctx)
    Wp, Hp, Tp = d["plate_width"], d["plate_height"], d["plate_thickness"]
    za = float(d["axis_height"]) - (float(ctx.table_top_z) if ctx is not None and ctx.table_top_z is not None else 0.0)
    if params and "axis_z" in params:
        za = float(params["axis_z"])                       # local height above the mount origin
    za += float(d["handle_dz"])
    sgn = 1.0 if float(d["point"]) >= 0 else -1.0
    L, rg, proj = d["length"], d["grip_radius"], d["projection"]
    faucet = d["variant"] == "faucet"
    mount = [_box(f"{name}_mount_plate", (0, Tp / 2, Hp / 2), (Wp / 2, Tp / 2, Hp / 2), MOUNT_CONTACT,
                  rgba=FRONT_RGBA)]
    if not faucet:
        ax_x = -sgn * 0.5 * (Wp / 2)                       # spindle off-centre so the lever lies over the plate
        piv = np.array([ax_x, 0.0, za])
        mount.append(f'<geom name="{name}_mount_rose" type="cylinder" fromto="{fv(piv)} {fv(piv + [0, -0.008, 0])}" '
                     f'size="{f(d["rose_radius"])}" rgba="{METAL_RGBA}" {MOUNT_CONTACT}/>')
        axis = np.array([0.0, sgn, 0.0])                   # + q pushes the free end down
        ya = -(proj - rg)                                  # the grip's axis this far out of the face
        r0 = 0.012                                         # the grip starts 12 mm from the spindle
        hp_lev = np.array([sgn * r0, ya, 0.0])
        hR = _frame(x_axis=[0, 0, -1.0], z_axis=[sgn, 0, 0])
        rng = (0.0, math.radians(d["range_deg"]))
        k = (d["return_end_Nm"] - d["return_preload_Nm"]) / max(rng[1], 1e-6)
        ref = -d["return_preload_Nm"] / k
        fl = d["frictionloss"]
        lev_geoms = [f'<geom name="{name}_lever_shank" type="cylinder" fromto="0 -0.008 0 0 {f(ya)} 0" size="0.009" '
                     f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(0.25 * d["mass"])}"/>']
        model = {"return_spring": {"preload_Nm": d["return_preload_Nm"], "end_Nm": d["return_end_Nm"]}}
    else:                                                  # faucet: a post with the lever on top, pointing at the user
        piv = np.array([0.0, -0.05, za])
        fv2 = bool(d.get("faucet_v2", False))
        post_top = za - (0.018 if fv2 else 0.012)          # v2: 2 mm under the hub sphere (r 16 mm)
        mount.append(f'<geom name="{name}_mount_post" type="cylinder" fromto="0 -0.05 0 0 -0.05 {f(post_top)}" '
                     f'size="0.022" rgba="{METAL_RGBA}" {MOUNT_CONTACT}/>')
        # v2: + q lifts the free end (pointing -y) up; the legacy axis +x turns it down (onto the post)
        axis = np.array([-1.0, 0.0, 0.0]) if fv2 else np.array([1.0, 0.0, 0.0])
        hp_lev = np.array([0.0, -0.012, 0.0])
        hR = _frame(x_axis=[0, 0, 1.0], z_axis=[0, -1.0, 0])
        rng = (0.0, math.radians(d["faucet_range_deg"]))
        k, ref, fl = 0.0, 0.0, d["faucet_frictionloss"]
        lev_geoms = [f'<geom name="{name}_lever_hub" type="sphere" size="0.016" rgba="{METAL_RGBA}" {PROP_CONTACT} '
                     f'mass="{f(0.3 * d["mass"])}"/>']
        model = {}
    glen = L - 0.012 - rg
    hgeoms = [f'<geom name="{name}_grip" type="capsule" fromto="0 0 0 0 0 {f(glen)}" size="{f(rg)}" '
              f'rgba="{METAL_RGBA}" {PROP_CONTACT} mass="{f(0.75 * d["mass"] if not faucet else 0.7 * d["mass"])}"/>']
    jname = f"{name}_hinge"
    jx = _joint_xml(jname, "hinge", axis, rng, fl, d["damping"], stiffness=max(k, 0.0), springref=ref,
                    armature=2e-4)
    hb = f"{name}"
    handle_xml = f'<body name="{hb}" pos="{fv(hp_lev)}" quat="{fv(_mat_quat(hR))}">' + "".join(hgeoms) + "</body>"
    moving = f'<body name="{name}_lever" pos="{fv(piv)}">{jx}' + "".join(lev_geoms) + handle_xml + "</body>"
    handle = {"type": "lever", "radius": rg, "length": glen + rg, "projection": proj, "axis_local": [0, 0, 1],
              "centre_local": [0, 0, 0.6 * glen], "out_local": [float(x) for x in hR.T @ np.array([0, -1.0, 0])],
              "pivot_radius": 0.012, "_pose_mount": (piv + hp_lev, hR)}
    joint = {"name": jname, "type": "hinge", "units": "rad", "range": [float(rng[0]), float(rng[1])], "q_closed": 0.0,
             "frictionloss": float(fl), "damping": float(d["damping"]), "stiffness": float(max(k, 0.0)),
             "springref": float(ref), "armature": 2e-4, "variant": d["variant"],
             "direction": "free end down" if not faucet else "free end up",
             "_axis_mount": axis, "_pivot_mount": piv}
    refs = (["en1906", "tuv_lever", "hafele_lever", "ada2010", "jain2010"] if not faucet
            else ["sedal_en35", "genebre_d35", "ada2010"])
    return _finish(name, p0, q0, "\n".join(mount) + "\n" + moving,
                   ((0, Tp / 2, Hp / 2), (Wp / 2, Tp / 2, Hp / 2)), f"{name}_lever", d["mass"], hb, handle, joint,
                   model if not faucet else {}, d, refs, max(k, 0.0), ref, "lever", 0.75 * d["mass"])


# ---- rotary knob ----------------------------------------------------------------------------------------------------------
KNOB = {
    "panel": "vertical",          # "vertical": a range's front panel, axis toward the user; "horizontal": a cooktop
    "panel_width": 0.30, "panel_height": 0.12, "panel_thickness": 0.05,
    "axis_z": 0.07,               # m, knob axis above the table (vertical panel)
    # catalog stove_knob: skirt 50.8 mm x 25 mm (estimate), fin 40 x 8 x 12 mm (estimate); ~40-50 mm knobs are listed
    "radius": 0.0254, "skirt_height": 0.025, "fin_length": 0.040, "fin_width": 0.008, "fin_height": 0.012,
    "mass": 0.02,                 # kg (catalog estimate) [E]
    "range_deg": 270.0,           # ge_knobs: 90-270 deg by model [V]; sabaf46: min flow at 210 deg [V]
    "frictionloss": 0.15,         # N m, running torque (estimate: no standard / datasheet found; gas valves and
                                  # infinite switches ~0.05-0.3 N m by analogy with faucet cartridges 0.2-0.4) [E]
    "damping": 0.002,             # N m s/rad (estimate) [E]
    "detent_Nm": 0.15,            # N m, the OFF detent's extra torque (estimate: 1-2 x the running torque) [E]
    "detent_width_deg": 20.0,     # the OFF detent spans 0-20 deg (estimate; robertshaw: Low at 45 deg) [E]
    "detent_pitch_deg": None,     # periodic detents of a rotary switch (None: an infinite switch) [E]
    "armature": 1e-4,             # kg m2: numerical (the 20 g knob alone is ~6e-6; this keeps the detent spring
                                  # stable at dt 2 ms; 1e-4 x 25 rad/s2 = 0.0025 N m, < 2 % of the friction) [chosen]
    "handle_dz": 0.0,             # m, the knob moved up / down (bench perturbation)
}


@register("knob")
def build_knob(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**KNOB, **(params or {})}
    p0, q0 = _mount(ctx)
    Wp, Hp, Tp = d["panel_width"], d["panel_height"], d["panel_thickness"]
    rs, hs = d["radius"], d["skirt_height"]
    fl_, fw, fh = d["fin_length"], d["fin_width"], d["fin_height"]
    if d["panel"] == "vertical":
        mount = [_box(f"{name}_mount_panel", (0, Tp / 2, Hp / 2), (Wp / 2, Tp / 2, Hp / 2), MOUNT_CONTACT,
                      rgba=FRONT_RGBA)]
        piv = np.array([0.0, 0.0, float(d["axis_z"]) + float(d["handle_dz"])])
        kR = _frame(x_axis=[1.0, 0, 0], z_axis=[0, -1.0, 0])     # knob z out of the panel; its y = world up
        box = ((0, Tp / 2, Hp / 2), (Wp / 2, Tp / 2, Hp / 2))
    else:
        # on a cooktop the height perturbation thickens / thins the panel (the knob stays seated on it; before, a
        # handle_dz floated the knob above its panel or sank it in). handle_dz 0 (every task scene) is unchanged
        Tp = max(0.005, Tp + float(d["handle_dz"]))
        mount = [_box(f"{name}_mount_panel", (0, Wp / 4, Tp / 2), (Wp / 2, Wp / 4, Tp / 2), MOUNT_CONTACT,
                      rgba=FRONT_RGBA)]
        piv = np.array([0.0, Wp / 4, Tp])
        kR = _frame(x_axis=[1.0, 0, 0], z_axis=[0, 0, 1.0])      # knob z up; its y = away from the user
        box = ((0, Wp / 4, Tp / 2), (Wp / 2, Wp / 4, Tp / 2))
    jname = f"{name}_hinge"
    model = {"detent": {"tau": float(d["detent_Nm"]), "width": math.radians(d["detent_width_deg"])}}
    if d["detent_pitch_deg"]:
        model["detent"]["pitch"] = math.radians(d["detent_pitch_deg"])
    rng = (0.0, math.radians(d["range_deg"]))
    # + q = counter-clockwise seen from the user (gas valves open anticlockwise, sabaf46): the knob's own +z axis
    jx = _joint_xml(jname, "hinge", (0, 0, 1), rng, d["frictionloss"], d["damping"], stiffness=1.0, springref=0.0,
                    armature=d["armature"])
    hb = f"{name}"
    kg = [f'<geom name="{name}_skirt" type="cylinder" fromto="0 0 0 0 0 {f(hs)}" size="{f(rs)}" rgba="{KNOB_RGBA}" '
          f'{PROP_CONTACT} mass="{f(0.8 * d["mass"])}"/>',
          _box(f"{name}_fin", (0, 0, hs + fh / 2), (fw / 2, fl_ / 2, fh / 2), PROP_CONTACT, mass=0.2 * d["mass"],
               rgba=KNOB_RGBA),
          f'<geom name="{name}_pointer" type="box" pos="0 {f(fl_ / 2 - 0.004)} {f(hs + fh + 0.0004)}" '
          f'size="0.0015 0.003 0.0004" rgba="0.95 0.95 0.95 1" {VISUAL}/>']
    moving = (f'<body name="{hb}" pos="{fv(piv)}" quat="{fv(_mat_quat(kR))}">{jx}' + "".join(kg) + "</body>")
    handle = {"type": "knob", "radius": rs, "length": hs + fh, "projection": hs + fh, "axis_local": [0, 0, 1],
              "centre_local": [0, 0, 0.5 * (hs + fh)], "out_local": [0, 0, 1],
              "fin": {"length": fl_, "width": fw, "height": fh, "dir_local": [0, 1, 0]},
              "_pose_mount": (piv, kR)}
    joint = {"name": jname, "type": "hinge", "units": "rad", "range": [float(rng[0]), float(rng[1])], "q_closed": 0.0,
             "frictionloss": float(d["frictionloss"]), "damping": float(d["damping"]), "armature": float(d["armature"]),
             "direction": "counter-clockwise seen from the user", "panel": d["panel"],
             "_axis_mount": kR @ np.array([0, 0, 1.0]), "_pivot_mount": piv}
    refs = ["ge_knobs", "sabaf46", "robertshaw", "sedal_en35"]
    return _finish(name, p0, q0, "\n".join(mount) + "\n" + moving, box, hb, d["mass"], hb, handle, joint, model, d,
                   refs, 0.0, 0.0, "knob", d["mass"])


FIXTURE_TYPES = ("drawer", "cabinet_door", "lever", "knob")
