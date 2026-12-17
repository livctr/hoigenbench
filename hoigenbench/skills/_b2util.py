"""Shared helpers for the pinch / twist / pour skills: smooth tracks, rotation helpers, contact predicates.

Everything here reads only `ctx.obs` / `ctx.info` (API.md) or the private layers the context carries. The tracks
replicate hoigenbench/validation/cup_of_water.PoseTrack (overlapping minimum-jerk submovements summed as
displacements, so a correction added mid-flight blends in without a stop); once
`hoigenbench.skills.motion.PoseTrack` lands with the same interface, `PoseTrack` here becomes an alias.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .context import SkillContext

SIDE_LINK = {"L": "Left", "R": "Right"}
TIP_LINKS = {"thumb": "Thumb3", "index": "Index4", "middle": "Middle4", "ring": "Ring4", "little": "Pinky4"}


# ---- scalar profiles ----------------------------------------------------------------------------------------------
def minjerk(u: float) -> float:
    u = min(max(float(u), 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def rv(R) -> np.ndarray:
    return Rot.from_matrix(np.asarray(R, float)).as_rotvec()


def ex(w) -> np.ndarray:
    return Rot.from_rotvec(np.asarray(w, float)).as_matrix()


def rot_about(axis, ang: float) -> np.ndarray:
    a = np.asarray(axis, float)
    return ex(a / max(np.linalg.norm(a), 1e-12) * float(ang))


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float)
    return Rot.from_quat([x, y, z, w]).as_matrix()


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def clip_norm(v, max_norm: float) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v * (max_norm / n) if n > max_norm else v


def angle_about(R_from, R_to, axis) -> float:
    """Signed rotation (rad) about `axis` taking R_from to R_to (the twist component of the relative rotation)."""
    w = rv(np.asarray(R_to) @ np.asarray(R_from).T)
    return float(w @ unit(axis))


def azimuth_of(v, axis) -> float:
    """Azimuth (deg) of the direction v in the plane normal to `axis`, in grasping.axis_basis' convention
    (0 = world +x projected off the axis)."""
    from hoigenbench import grasping as G
    a, b1, b2 = G.axis_basis(axis)
    v = np.asarray(v, float)
    v = v - (v @ a) * a
    return math.degrees(math.atan2(float(v @ b2), float(v @ b1)))


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


# ---- tracks -------------------------------------------------------------------------------------------------------
class PoseTrack:
    """p(t) = p0 + sum_k s_k(t) dp_k, R(t) = prod_k exp(s_k(t) w_k) R0 with s_k = minjerk((t - t0_k) / T_k).
    Overlapping submovements blend into one smooth movement; once all are done the pose is exactly the last target."""

    def __init__(self, p, R):
        self.p0, self.R0 = np.array(p, float), np.array(R, float)
        self.subs: list[list] = []                      # [t0, T, dp, w, label]
        self.p_end, self.R_end = self.p0.copy(), self.R0.copy()

    def add(self, t0: float, T: float, p=None, R=None, label: str = "") -> float:
        p = self.p_end if p is None else np.asarray(p, float)
        R = self.R_end if R is None else np.asarray(R, float)
        self.subs.append([float(t0), max(float(T), 1e-3), p - self.p_end, rv(R @ self.R_end.T), label])
        self.p_end, self.R_end = p.copy(), R.copy()
        return float(t0) + float(T)

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p, R = self.p0.copy(), self.R0.copy()
        for t0, T, dp, w, _ in self.subs:
            s = minjerk((t - t0) / T)
            if s <= 0.0:
                continue
            p = p + s * dp
            R = ex(s * w) @ R
        return p, R

    def speed(self, t: float, dt: float = 1.0 / 60.0) -> float:
        return float(np.linalg.norm(self.at(t + dt)[0] - self.at(t)[0]) / dt)

    @property
    def t_end(self) -> float:
        return max((t0 + T for t0, T, *_ in self.subs), default=0.0)

    def shift_goal(self, dp, from_t: float, T: float, dR=None) -> None:
        """Blended correction: the remaining path (and the end pose) move by dp (and rotate by dR, rotvec) over T."""
        self.add(from_t, T, p=self.p_end + np.asarray(dp, float), R=(ex(dR) @ self.R_end) if dR is not None else None,
                 label="shift")


class ScalarTrack:
    """The same overlapping minimum-jerk idea for one number (aperture, an angle, a standoff)."""

    def __init__(self, x0: float):
        self.x0 = float(x0)
        self.subs: list[tuple[float, float, float]] = []
        self.x_end = float(x0)

    def add(self, t0: float, T: float, x: float) -> float:
        self.subs.append((float(t0), max(float(T), 1e-3), float(x) - self.x_end))
        self.x_end = float(x)
        return float(t0) + float(T)

    def at(self, t: float) -> float:
        return self.x0 + sum(minjerk((t - t0) / T) * dx for t0, T, dx in self.subs)

    @property
    def t_end(self) -> float:
        return max((t0 + T for t0, T, _ in self.subs), default=0.0)


# ---- observation helpers ------------------------------------------------------------------------------------------
def link_pose(ctx: SkillContext, link: str) -> tuple[np.ndarray, np.ndarray]:
    i = ctx.info["link_names"].index(link)
    return np.asarray(ctx.obs["link_pos"][i], float), quat_to_mat(ctx.obs["link_quat"][i])


def hand_pose(ctx: SkillContext, side: str) -> tuple[np.ndarray, np.ndarray]:
    return link_pose(ctx, f"{SIDE_LINK[side]}Hand")


def object_pose(ctx: SkillContext, obj: str) -> tuple[np.ndarray, np.ndarray]:
    o = ctx.scene.obj(obj)
    return np.asarray(o.pos, float), quat_to_mat(o.quat)


def tip_forces(ctx: SkillContext, side: str, obj: str, fingers=("thumb", "index", "middle")) -> dict[str, float]:
    """Normal force of each finger's distal link (and its pad) on `obj`, by finger name; fingers without contact
    are absent."""
    S = SIDE_LINK[side]
    keys = {f"{S}Hand{TIP_LINKS[f]}": f for f in fingers}
    out: dict[str, float] = {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != obj or not a.startswith(S + "Hand"):
                continue
            base = a.split("_")[0]
            f = keys.get(base)
            if f is not None:
                out[f] = out.get(f, 0.0) + float(c["force"])
    return out


def net_hand_force(ctx: SkillContext, side: str, obj: str) -> np.ndarray:
    """Net normal force (N, world) the side's hand links exert ON obj, from obs["contacts"] (force magnitude x the
    contact normal, which points from entity a to entity b). Friction is not in the observation, so this is the
    normal part of the hand's push only."""
    S = SIDE_LINK[side]
    out = np.zeros(3)
    for c in ctx.obs["contacts"]:
        a, b = c["a"], c["b"]
        n = np.asarray(c.get("normal", (0.0, 0.0, 0.0)), float)
        if b == obj and a.startswith(S + "Hand"):
            out += float(c["force"]) * n
        elif a == obj and b.startswith(S + "Hand"):
            out -= float(c["force"]) * n
    return out


def hand_links_on(ctx: SkillContext, side: str, obj: str, min_N: float = 0.5) -> list[str]:
    return ctx.scene.touching(f"{SIDE_LINK[side]}Hand", obj, min_N)


def tripod_state(ctx: SkillContext, side: str, obj: str, radius: float, touch_N: float = 0.5,
                 fingers=("thumb", "index", "middle")) -> tuple[bool, dict]:
    """The rubric's tripod predicate on the current contacts: thumb, index and middle distal links all touch `obj`
    (>= touch_N), no other link of that hand does, each tip contact lies >= 0.8 radius off the object axis (the side
    wall, not the top face), the three azimuths leave no gap > 180 deg. Returns (ok, info)."""
    S = SIDE_LINK[side]
    tips = {f"{S}Hand{TIP_LINKS[f]}": f for f in fingers}
    p_o, R_o = object_pose(ctx, obj)
    frc = {f: 0.0 for f in fingers}
    pts = {f: [] for f in fingers}
    others: dict[str, float] = {}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != obj or not a.startswith(S + "Hand"):
                continue
            f = tips.get(a.split("_")[0])
            if f is None:
                others[a] = others.get(a, 0.0) + float(c["force"])
            else:
                frc[f] += float(c["force"])
                pts[f].append((float(c["force"]), np.asarray(c["point"], float)))
    missing = [f for f in fingers if frc[f] < touch_N]
    oth = [k for k, v in others.items() if v >= touch_N]
    az, rho = [], []
    for f in fingers:
        if not pts[f]:
            continue
        w = np.array([q for q, _ in pts[f]])
        pm = (np.array([q for _, q in pts[f]]) * w[:, None]).sum(0) / max(w.sum(), 1e-9)
        loc = R_o.T @ (pm - p_o)
        az.append(math.atan2(loc[1], loc[0]))
        rho.append(math.hypot(loc[0], loc[1]))
    gap = 360.0
    if len(az) == 3:
        a = np.sort(np.mod(az, 2 * np.pi))
        gap = math.degrees(max(float(np.max(np.diff(a))), 2 * np.pi - (a[-1] - a[0])))
    edge = all(r >= 0.8 * radius for r in rho) if rho else False
    ok = not missing and not oth and edge and gap <= 180.0
    return ok, {"forces": frc, "missing": missing, "others": oth, "gap_deg": gap, "rho_mm": [1e3 * r for r in rho]}


def grasp_transform(ctx: SkillContext, side: str, obj: str) -> tuple[np.ndarray, np.ndarray]:
    """(p_rel, R_rel): the object frame in the hand link frame, from the current observation."""
    p_h, R_h = hand_pose(ctx, side)
    p_o, R_o = object_pose(ctx, obj)
    return R_h.T @ (p_o - p_h), R_h.T @ R_o


def grasp_transform_cmd(ctx: SkillContext, side: str, obj: str) -> tuple[np.ndarray, np.ndarray]:
    """(p_rel, R_rel): the measured object frame in the COMMANDED hand frame (the private model at the commanded
    targets). Object-frame control built on this transform is continuous with the previous command (no jump by
    the arm's sag at a hand-over); the measured object error is then folded in slowly."""
    ctx.kin.set_commanded(ctx.cmd.targets)
    w = ctx.kin.wrist(side)
    p_o, R_o = object_pose(ctx, obj)
    return w.R.T @ (p_o - w.p), w.R.T @ R_o


def wrist_from_object(p_obj, R_obj, p_rel, R_rel) -> tuple[np.ndarray, np.ndarray]:
    """Hand pose that puts the object (held with the grasp transform p_rel, R_rel) at (p_obj, R_obj)."""
    R_h = np.asarray(R_obj) @ np.asarray(R_rel).T
    return np.asarray(p_obj) - R_h @ np.asarray(p_rel), R_h


def apply_targets(ctx: SkillContext, targets: dict) -> None:
    idx = ctx.cmd.index
    for k, v in targets.items():
        if k in idx:
            ctx.cmd.targets[idx[k]] = float(v)


def set_efforts(ctx: SkillContext, channels, e: float) -> None:
    for ch in channels:
        ctx.cmd.effort(ch, float(e))


def hand_targets_now(ctx: SkillContext, side: str) -> dict:
    """The hand's commanded targets (from the shared buffer), by actuator name."""
    pre = f"{side}_"
    names = ctx.info["actuator_names"]
    return {n: float(ctx.cmd.targets[i]) for i, n in enumerate(names)
            if n.startswith(pre) and n.split("_")[1] in ("thumb", "index", "middle", "ring", "little")}


def blend_targets(a: dict, b: dict, s: float) -> dict:
    s = min(max(float(s), 0.0), 1.0)
    keys = set(a) | set(b)
    return {k: (1 - s) * a.get(k, b.get(k, 0.0)) + s * b.get(k, a.get(k, 0.0)) for k in keys}


def solve_arm(ctx: SkillContext, side: str, p, R, *, trunk: bool = False, margin_deg: float = 6.0, w_rot: float = 0.4,
              warm: bool = True, **kw):
    """IK through the context's kinematics layer from the commanded pose; applies nothing. Returns the IKSolution."""
    from .kin import Pose
    if warm:
        ctx.kin.set_commanded(ctx.cmd.targets)
    try:
        return ctx.kin.solve(side, Pose(np.asarray(p, float), np.asarray(R, float)), trunk=trunk, margin_deg=margin_deg,
                             w_rot=w_rot, **kw)
    except TypeError:                                  # a kinematics layer without the optional keywords
        kw = {k: v for k, v in kw.items() if k in ("q_nom", "keep_out", "iters", "extra_points")}
        return ctx.kin.solve(side, Pose(np.asarray(p, float), np.asarray(R, float)), trunk=trunk, margin_deg=margin_deg,
                             w_rot=w_rot, **kw)


def thread_remaining_deg(ctx: SkillContext, lid: str, direction: int) -> float | None:
    """Degrees of lid rotation left on a thread mechanism that publishes extra/<lid>_thread_{engaged,angle}: direction
    +1 (unscrew) -> phi_eng - angle while engaged, 0 once free; -1 (screw) -> angle while engaged. None if the object
    publishes no thread state."""
    e = ctx.obs.get("extra") or {}
    if f"{lid}_thread_angle" not in e:
        return None
    ang = math.degrees(float(e[f"{lid}_thread_angle"]))
    engaged = bool(e.get(f"{lid}_thread_engaged", 0.0))
    phi_eng = None
    for name, c in (ctx.scene.constants.get("objects") or {}).items():
        if c.get("entity", name) == lid and "phi_eng" in c:
            phi_eng = math.degrees(float(c["phi_eng"]))
    if phi_eng is None:
        phi_eng = 390.0
    if direction > 0:
        return (phi_eng - ang) if engaged else 0.0
    return ang if engaged else phi_eng


class FingerBalance:
    """Slow per-finger balance of a multi-finger pinch on a free object: the stiffer finger (deeper past contact)
    takes most of the load and the others lose contact; people even the forces out through fingertip sensation.
    Each finger's closure depth is scaled by b_f, nudged by log(F_mean / F_f) with a slow gain; b_f in [lo, hi]."""

    def __init__(self, fingers, k: float = 0.8, lo: float = 0.6, hi: float = 1.8, dt: float = 1 / 60):
        self.fingers = tuple(fingers)
        self.b = {f: 1.0 for f in self.fingers}
        self.k, self.lo, self.hi, self.dt = k, lo, hi, dt

    def update(self, tips: dict[str, float]) -> dict[str, float]:
        if len(tips) < 2:
            return self.b
        F_mean = float(np.mean([tips.get(f, 0.0) for f in self.fingers]))
        if F_mean < 0.1:
            return self.b
        for f in self.fingers:
            Ff = max(tips.get(f, 0.0), 0.05)
            self.b[f] = float(np.clip(self.b[f] * math.exp(self.k * self.dt * math.log(F_mean / Ff)), self.lo, self.hi))
        return self.b

    def apply(self, q_contact: dict, q_closed: dict, alpha: float, side: str) -> dict:
        out = {}
        for k, v in q_closed.items():
            f = k.split("_")[1] if k.startswith(side + "_") else None
            a = alpha * self.b.get(f, 1.0)
            out[k] = (q_contact[k] + a * (v - q_contact[k])) if k in q_contact else v
        return extra_flexion(out, {f: (b - 1.0) * EXTRA_FLEX_RAD for f, b in self.b.items()}, side)


# the shape library's preload solve saturates (a 9 mm preload moved the middle pad ~1 mm), so a digit that must
# close further than its shape gets a direct extra flexion on its flexors (rad per unit of extra depth)
EXTRA_FLEX_RAD = 0.25
FLEXORS = {"thumb": (("mcp_flex", 0.6), ("ip_flex", 0.6), ("cmc_flex", 0.3)),
           "index": (("mcp_flex", 0.6), ("curl", 0.8)), "middle": (("mcp_flex", 0.6), ("curl", 0.8)),
           "ring": (("mcp_flex", 0.6), ("curl", 0.8)), "little": (("mcp_flex", 0.6), ("curl", 0.8))}


def extra_flexion(q: dict, extra_rad: dict[str, float], side: str) -> dict:
    """q with each finger's flexors advanced by extra_rad[finger] (weighted per joint; curl is a tendon length)."""
    out = dict(q)
    for f, x in extra_rad.items():
        if abs(x) < 1e-9:
            continue
        for j, w in FLEXORS.get(f, ()):
            k = f"{side}_{f}_{j}"
            if k in out:
                out[k] = out[k] + w * x
    return out


class PostureGrip:
    """Tip-force regulation for a pinch on a small object, where the force is set by the closure posture (the
    flexion PD is not saturated): the regulated knob is `alpha`, the closure depth past the contact posture
    (0.2 .. alpha_max; 1 = the shape's own squeeze), tracked by a multiplicative integral law toward a per-tip
    goal the caller supplies each tick; the grip channels' effort is a cap consistent with the goal (1.5 x goal /
    F_max_tip, never below the channel floor). Sources for the goals: the Coulomb bound with the 1.2-1.5 safety
    ratio people use (Westling & Johansson 1984); a floor of ~0.5-1 N per tip on very light objects (descriptive:
    below it the pads lose the part to any sag)."""

    def __init__(self, info: dict, channels, *, k_track: float = 3.0, F_max_tip: float = 40.0, alpha_max: float = 3.0,
                 alpha0: float = 1.0, headroom: float = 10.0, e_min: float = 0.15):
        self.channels = tuple(channels)
        self.k, self.F_max_tip, self.alpha_max = float(k_track), float(F_max_tip), float(alpha_max)
        self.headroom, self.e_min = float(headroom), float(e_min)
        self.floor = float(info["grip_channels"].get("min_effective", 0.05))
        self.dt = 1.0 / float(info["control_hz"])
        self.alpha, self.e = float(alpha0), max(self.floor, e_min)
        self.F = 0.0

    def update(self, tips: dict[str, float], F_goal: float) -> tuple[float, float]:
        # the effort is a cap on the flexion torque, not the force setter here: keep `headroom` x the goal so the
        # posture loop, not the cap, sets the force (a cap at the goal made the fingers slacken for a tick at every
        # hand-over and a 3 g cap tipped in the pinch)
        self.e = float(np.clip(self.headroom * F_goal / self.F_max_tip, max(self.floor, self.e_min), 1.0))
        if len(tips) < 2:
            return self.e, self.alpha
        self.F = float(np.mean(list(tips.values())))
        step = self.k * self.dt * math.log(max(F_goal, 0.05) / max(self.F, 0.05))
        self.alpha = float(np.clip(self.alpha * math.exp(step), 0.2, self.alpha_max))
        return self.e, self.alpha


def finger_of(actuator: str, side: str) -> str | None:
    """'R_index_mcp_flex' -> 'index' (None for a non-finger actuator or the other side)."""
    if not actuator.startswith(side + "_"):
        return None
    f = actuator.split("_")[1]
    return f if f in ("thumb", "index", "middle", "ring", "little") else None


def _accepts_roll(shape) -> bool:
    import inspect
    try:
        return "roll" in inspect.signature(shape.at).parameters
    except (TypeError, ValueError):
        return False


def rolled_at(shape, a: float, roll: float) -> dict:
    """shape.at(a) with the tripod's in-hand roll s in [-1, 1] (the pads s x 25 deg round the part's axis,
    grasping.shape(14, ..., roll=s)). A shape whose at() takes `roll` (the harness stand-in) is asked directly; a
    HandShape (at(a) only: calling it with roll= raised TypeError in the plan) gets the rolled contact / squeezed
    postures from grasping with the shape's own options, blended like at() (a <= 1: the plain shape), memoised on
    the shape (a roll solve costs 10-20 ms)."""
    if _accepts_roll(shape):
        return shape.at(a, roll=roll)
    o = getattr(shape, "options", {}) or {}
    if a <= 1.0 or o.get("gtype") != 14:
        return shape.at(a)
    from hoigenbench import grasping as G
    cache = shape.__dict__.setdefault("_roll_cache", {})
    r = round(float(np.clip(roll, -1.0, 1.0)), 2)
    if r not in cache:
        pl = tuple(o.get("preload") or (0.004, 0.004))
        sq = float(o.get("squeeze_m", 0.004))
        kw = dict(o.get("frame_kw") or {})
        h = float(o.get("h", 0.011))
        c = G.shape(14, shape.side, shape.radius, close=1.0, h=h, preload=pl, roll=r, **kw)
        s = G.shape(14, shape.side, shape.radius, close=1.0, h=h, preload=(pl[0] + sq, pl[1] + sq), roll=r, **kw)
        keys = list(shape.q_closed)
        cache[r] = ({k: float(c.get(k, shape.q_closed[k])) for k in keys}, {k: float(s.get(k, shape.q_squeezed[k])) for k in keys})
    qc, qs = cache[r]
    w = float(np.clip(a - 1.0, 0.0, 1.0))
    q = {k: (1 - w) * qc[k] + w * qs[k] for k in qc}
    return shape._clip(q) if hasattr(shape, "_clip") else q


def hand_targets_per_finger(shape, af: dict[str, float], a_default: float = 0.0, roll: float | None = None,
                            a_shape_max: float = 1.3) -> dict:
    """Hand targets with each finger at its own closure depth af[finger] (the tripod's contact-gated close ends with
    a different depth per digit); fingers not in af get a_default. Depths past a_shape_max (the shape's own squeeze
    saturates there) become extra flexion of that finger's flexors."""
    out = {}
    depths = {min(a, a_shape_max) for a in af.values()} | {a_default}
    shapes = {a: (rolled_at(shape, a, roll) if (roll is not None and a > 1.0) else shape.at(a)) for a in depths}
    for k in shapes[a_default]:
        f = finger_of(k, shape.side)
        out[k] = shapes[min(af.get(f, a_default), a_shape_max)][k]
    return extra_flexion(out, {f: max(0.0, a - a_shape_max) * EXTRA_FLEX_RAD for f, a in af.items()}, shape.side)


# The IK-free centring below is OFF by default. Measured: from a snapshot, the re-screw tail that seated with the
# arm-solve version did not with this one (188 deg, 178 deg), and a full run from t = 0 with it
# stalled in the cup phase (R_steady never ended; 31.5) although the unscrew worked: the plan's pinches
# were tuned with the arm-solve offsets, whatever they were. Kept for a test with the whole chain re-checked.
CENTER_IK_FREE = False


def tripod_center_offset(ctx: SkillContext, side: str, shape, obj_view, h: float, az: float = -60.0,
                         a: float = 1.0, rho_pad: float = 0.0013, ik_free: bool | None = None) -> np.ndarray:
    """Hand-frame offset (m) that centres a pad pinch on a round part. On the private model, with the arm
    at the shape's contact pose (wrist_for at (h, az)) and the digits at closure a, the fingertip sites of the shape's
    digits should sit just outside the part's radius (radius + rho_pad); the in-plane shift of the hand that makes
    them so in the least-squares sense is returned in the hand frame (it is nearly the same at every azimuth). On the
    SMPL-X v3 hand the tripod frame (grasping type 14) sits 3-5 mm toward the index: the index tip ends 4 mm inside the
    cap's radius, the thumb's 3 mm and the middle's 5 mm outside, so the middle reaches the cap only by curling over
    its top edge (middle pads at z 12-16 mm of a 16 mm skirt). Memoised on the shape per (h, a).
    KNOWN ISSUE: where the arm solve to the contact pose fails (residuals 45-200 mm from a posture that
    cannot reach it) the offset is garbage (up to 70 mm) and the shape's cache keeps the first value for the episode;
    with CENTER_IK_FREE the tip sites are taken in the wrist frame and placed at the contact pose analytically
    ((-1.31, -4.12, 2.13) mm at every pose; see the note above CENTER_IK_FREE for why it is off)."""
    # ik_free (None = the module's CENTER_IK_FREE): the IK-free placement for this call only (the precision
    # family's pinches); cached under its own key so it never mixes with the arm-solve value of the same shape
    use_free = CENTER_IK_FREE if ik_free is None else bool(ik_free)
    cache = shape.__dict__.setdefault("_center_off", {})
    key = (round(float(h), 4), round(float(a), 3)) + (("free",) if (ik_free is not None and use_free) else ())
    if key in cache:
        return cache[key].copy()
    kin = ctx.kin
    out = np.zeros(3)
    try:
        from hoigenbench import grasping as G
        g = shape.wrist_for(obj_view, region=(h, az))
        q_keep = kin.d.qpos.copy()
        if use_free:
            Rg, pg = np.asarray(g.R, float), np.asarray(g.p, float)
            kin.set_commanded(shape.at(a))
            w = kin.wrist(side)
            Rw, pw = np.asarray(w.R, float), np.asarray(w.p, float)
            place = lambda x: pg + Rg @ (Rw.T @ (x - pw))
        else:
            sol = solve_arm(ctx, side, g.p, g.R, iters=200)
            kin.set_commanded(sol.targets)
            kin.set_commanded(shape.at(a))
            place = lambda x: x
        axis = unit(obj_view.axis)
        a_, e1, e2 = G.axis_basis(axis)
        A = np.c_[e1, e2, a_]
        c = np.asarray(obj_view.base, float)
        rows, rhs = [], []
        names = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
        digits = [ch.split("_")[1] for ch in getattr(shape, "channels", ())] or ["thumb", "index", "middle"]
        for f in digits:
            loc = A.T @ (place(kin.site(f"{SIDE_LINK[side]}Hand{names[f]}End")) - c)
            rho = math.hypot(loc[0], loc[1])
            if rho < 1e-6:
                continue
            rows.append([loc[0] / rho, loc[1] / rho])
            rhs.append(float(obj_view.radius_at(h)) + rho_pad - rho)
        if len(rows) >= 2:
            d, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
            out = np.asarray(g.R).T @ (A @ np.array([d[0], d[1], 0.0]))
        kin.d.qpos[:] = q_keep
        kin._fk()
    except Exception:
        out = np.zeros(3)
    cache[key] = out
    return out.copy()


def claim_arm(ctx: SkillContext, side: str, skill) -> None:
    """Take over the side's arm from its ArmDriver (an overlapped Reach / Carry then ends at its next tick). A
    context without the driver (harness stand-ins) is fine."""
    try:
        from .reach import ArmDriver
        ArmDriver.of(ctx, side).claim(skill)
    except Exception:
        pass
