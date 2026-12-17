"""Named initial poses of the subject, solved for the scene's furniture.

    res = solve("seated_hands_under_table", model, body, top_constants)   # -> PoseResult

`model` is the compiled scene (body at any root pose, furniture present). A PoseResult has the root pose (world
frame), every hinge angle, and the link pairs to exclude from collision because their rigid hulls overlap in this
pose (non-adjacent links of one body; e.g. the upper arms lie inside the chest hull when the arms hang).

seated_hands_under_table: pelvis upright on the seat, thighs on the seat sloping as needed for the soles to rest flat
on the floor with vertical shins (hips/knees ~90 deg), trunk and head upright, upper arms down and slightly forward,
elbows bent, palms resting on the thighs (half pronated, fingers forward and relaxed: the v1 V1_FINGER_REST or the v2
hand's relaxed_pose with the ring and little fingers flatter: ON_THIGH_FINGERS_DEG), all below the table top and clear
of its underside. The subject sits on the chair's centre line,
the back of the pelvis `back_gap` in front of the backrest. Joints are body v2's anatomical hinges (body.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.spatial.transform import Rotation

from .body import SIDE_PREFIX, WORLD_FROM_NATIVE, Body

D = np.deg2rad


@dataclass
class PoseResult:
    root_pos: np.ndarray
    root_quat: np.ndarray
    angles: dict[str, float]
    excludes: list[tuple[str, str]] = field(default_factory=list)
    info: dict = field(default_factory=dict)
    allow: dict = field(default_factory=dict)    # selfcol v3: {(geom_a, geom_b): overlap m} checked with an allowance


POSES = {}


def register_pose(name):
    def deco(fn):
        POSES[name] = fn
        return fn
    return deco


def solve(name: str, model, body: Body, top: dict, **kw) -> PoseResult:
    if name not in POSES:
        raise KeyError(f"unknown initial pose {name!r}; known: {sorted(POSES)}")
    return POSES[name](model, body, top, **kw)


# ---- helpers ---------------------------------------------------------------------------------------------------
def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _wxyz(R: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return np.array([w, x, y, z])


class _Kin:
    """Kinematics of the body inside the scene model, by joint name."""

    def __init__(self, model, body: Body):
        self.m = model
        self.d = mujoco.MjData(model)
        self.body = body
        self.qadr = {j.name: int(model.jnt_qposadr[model.joint(j.name).id]) for j in body.joints}
        self.axis = {j.name: np.asarray(j.axis, float) for j in body.joints if j.kind == "body"}
        self.root = int(model.jnt_qposadr[model.joint("Hips").id])
        self.q = model.qpos0.copy()

    def set(self, angles: dict, root_pos=None, root_quat=None):
        for n, v in angles.items():
            self.q[self.qadr[n]] = v
        if root_pos is not None:
            self.q[self.root:self.root + 3] = root_pos
        if root_quat is not None:
            self.q[self.root + 3:self.root + 7] = root_quat
        self.d.qpos[:] = self.q
        mujoco.mj_kinematics(self.m, self.d)

    def bid(self, name):
        return self.m.body(name).id

    def geoms(self, link):
        """The link's colliding geoms (selfcol v3's hidden self-collision stand-ins, contype = conaffinity = 0, are
        not part of the body's surface; body v2 has none, so v2 poses are unchanged)."""
        b = self.bid(link)
        m = self.m
        return [g for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b])
                if m.geom_contype[g] or m.geom_conaffinity[g]]

    def points(self, links) -> np.ndarray:
        """World points sampling the surfaces of the links' geoms (mesh vertices, capsule/sphere extremes)."""
        m, d = self.m, self.d
        out = []
        for link in links:
            for g in self.geoms(link):
                R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
                if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    k = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                    out.append(p + v @ R.T)
                else:
                    r = m.geom_size[g, 0]
                    h = m.geom_size[g, 1] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
                    # (vectorised; the same numbers as the per-sample loop it replaced)
                    axial = np.zeros((7 * 8 + 2, 3))
                    axial[:56, 2] = np.repeat(_TS * h, 8)
                    axial[:56] += r * np.tile(_DIRS, (7, 1))
                    axial[56:, 2] = (h + r, -h - r)
                    out.append(p + axial @ R.T)
                    # the exact lowest / highest points (a tilted capsule's sampled ring misses them by up to
                    # r (1 - cos 22.5 deg); body v3 capsule colliders rest on these; body v2 queries min/max z only
                    # over meshes, so its pose is unchanged)
                    ends = p + np.array([[0, 0, h], [0, 0, -h]]) @ R.T
                    out.append(np.array([ends[np.argmin(ends[:, 2])] - [0, 0, r], ends[np.argmax(ends[:, 2])] + [0, 0, r]]))
        return np.concatenate(out)

    def dist(self, g1: int, g2: int, dmax=0.5) -> float:
        return float(mujoco.mj_geomDistance(self.m, self.d, g1, g2, dmax, None))


_TS = np.linspace(-1, 1, 7)
_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0.7, 0.7, 0], [-0.7, 0.7, 0], [0.7, -0.7, 0],
                  [-0.7, -0.7, 0]], float)


def _side_sign(side: str) -> int:
    return -1 if side == "Left" else 1


# ---- seated_hands_under_table ----------------------------------------------------------------------------------
def _rot(axis, angle) -> np.ndarray:
    return Rotation.from_rotvec(np.asarray(axis, float) * angle).as_matrix()


def _hand_geoms(kin: _Kin, side: str) -> tuple[list[int], list[int]]:
    """(palm geoms, finger geoms) of a hand: the palm = the Hand body, its metacarpals and palm pads; the fingers = the
    phalanx links (Thumb1..3, Index2..4, ...) and their pads."""
    m = kin.m
    hb = kin.bid(f"{side}Hand")
    palm, fingers = [], []
    for b in range(m.nbody):
        a = b
        chain = []
        while a > 0 and a != hb:
            chain.append(a)
            a = m.body_parentid[a]
        if a != hb:
            continue
        g = list(range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]))
        names = [m.body(c).name for c in chain]
        if any(n in kin.body.link_names for n in names):
            fingers += g
        else:
            palm += g
    return palm, fingers


# Resting ring and little fingers (body v2, deg), over the relaxed cascade (hand.RELAXED_DEG / RELAXED_PIP_DEG: ring
# MCP 28 PIP 38 DIP 25, little 32 / 40 / 27). Why (2026-11-09): half pronated, the curled little fingertip is the
# resting hand's lowest point and its only support, so any load on the hand goes through it. Policies that lean the
# trunk with the arm targets held (fable-v2c / v3: Spine1 / Spine2 / Chest +25 / 15 / 8 deg) drive the hand ~25 mm into
# the thigh; 40-90 N on that fingertip bent the little DIP to 90-92 deg (range -10..85), so M7's joint-limit check
# failed from ~2 s on, on both hands, in every such run. Flatter ring and little fingers move the load to the palm
# (<= 30 N on the fingertip): no hand joint goes more than 1.5 deg past its range at that lean, nor at 1.5x it with
# the arms 1.5x stiff. Index and middle keep the relaxed values.
ON_THIGH_FINGERS_DEG = {
    "ring_mcp_flex": 24.0, "ring_pip_flex": 28.0, "ring_dip_flex": 19.0,
    "little_mcp_flex": 20.0, "little_pip_flex": 20.0, "little_dip_flex": 13.0,
}


def _rest_fingers(body: Body, which: str, sides: str = "RL") -> dict:
    """Resting hand angles: body.relaxed_hand ("relaxed"), or with "on_thigh" (body v2) ON_THIGH_FINGERS_DEG over it on
    `sides` ("RL", "R" or "L"; abduction, CMC, thumb, index and middle unchanged)."""
    out = dict(body.relaxed_hand)
    if which == "relaxed" or body.hand == "v1":
        return out
    if which != "on_thigh":
        raise ValueError(f"rest fingers must be relaxed or on_thigh, not {which!r}")
    for p in sides:
        for k, v in ON_THIGH_FINGERS_DEG.items():
            out[f"{p}_{k}"] = float(D(v))
    return out


@register_pose("seated_hands_under_table")
def seated_hands_under_table(model, body: Body, top: dict, back_gap: float = 0.03, foot_gap: float = -0.002,
                             seat_gap: float | None = None, hand_gap: float | None = None, hip_abd_deg: float = 4.0,
                             thigh_frac: float = 0.50, pronation_tilt_deg: float = 35.0,
                             rest_fingers: str = "relaxed", arm_fingers: str = "relaxed",
                             rest_sides: str = "RL", arm_rest: str | None = None) -> PoseResult:
    """rest_fingers: the resting finger angles ("on_thigh" or "relaxed", _rest_fingers) on rest_sides. arm_fingers: the finger
    angles the arms are solved with. "relaxed" (default) keeps the arm posture of the relaxed fingers (the pose
    before 2026-11-09), so the hands sit where they did; settled, the flatter fingertips are 6-7 mm above the thigh
    (the relaxed ones touched it with ~2 N; the palm stays 20-25 mm up) until a load brings the hand down. With
    arm_fingers="on_thigh" the hands sit ~10 mm lower and the elbows ~3 deg straighter, which changed the reference
    controller's bottle grasp (2026-11-09).

    Unknowns: pelvis pitch, hip flexion, root (y, z). The root sits back_gap in front of the backrest and on the
    seat; hip flexion puts the soles on the floor (foot_gap: < 0 presses them in, so the leg PD loads the feet);
    the pelvis pitch makes the buttocks and the thighs touch the seat together (else the pelvis rocks onto them while
    settling and lifts the feet); the spine cancels the pitch so the chest is upright. With a 1-DoF knee the shin is
    made vertical by hip rotation + knee flexion (closed form); the ankle levels the sole.

    hand_gap: the resting palms' target this far above the thighs (< 0: pressed in). None: -4 mm, -8 mm under contact v3
    (its thighs sink further while settling).
    seat_gap: the buttocks' and thighs' lowest points this far above the pan (< 0: in it). None: 0 for rigid seated
    colliders (contact v2), -contact_model.SEAT_SINK_M under contact v3, whose pelvis / thigh tissue is soft
    (contact_model.SEAT_TISSUE_V3): the body starts at its seated equilibrium sink (2026-11-13)."""
    contact = (getattr(body, "options", None) or {}).get("contact")
    if arm_rest is None:     # the resting arms (REST_V3) with body option dynamics v3 (preset v3); v2's otherwise
        arm_rest = "v3" if (getattr(body, "options", None) or {}).get("dynamics") == "v3" else "v2"
    if seat_gap is None:
        from .contact_model import seat_sink
        seat_gap = -seat_sink(contact)
    if hand_gap is None:
        # -4 mm: the relaxed hands rest on the thighs with ~2 N. Contact v3's seated tissue lets the pelvis and thighs
        # sink ~9 mm further while settling (10 -> ~19 mm), and the PD-held hands were left touching at ~0.6 N (on 61 %
        # of frames above 0.5 N, SMPL-X neutral); -8 mm restores 2.7 N per hand on every frame (only the arms' solve
        # moves: pelvis, legs and trunk as with -4 mm)
        hand_gap = -0.004 if (contact or "v2") == "v2" else -0.008
    chair, table = top.get("chair"), top.get("table")
    if chair is None:
        raise ValueError("seated_hands_under_table needs a chair in the scene")
    z_seat = float(chair["z_seat"])
    sp = np.asarray(chair["seat_polygon"], float)
    x_c = float(sp[:, 0].mean())
    seat_back = float(chair.get("back_front_y") or sp[:, 1].min())
    seat_front = float(sp[:, 1].max())
    half_w = float(np.ptp(sp[:, 0]) / 2)
    z_top = float(table["z_top"]) if table else np.inf
    z_under = float(table.get("z_underside", z_top - table.get("thickness", 0.03))) if table else np.inf
    kin = _Kin(model, body)
    P = SIDE_PREFIX

    def pelvis(tilt):
        """tilt > 0: pelvis reclined (posterior tilt; native rotation about -x); Spine1_flex brings it back upright."""
        R = Rotation.from_rotvec([-tilt, 0, 0]).as_matrix()
        return R, _quat_mul(WORLD_FROM_NATIVE, _wxyz(R))

    # the sole level: in body.xml's T-pose the toes sit ~5 mm lower than the heel; find the plantarflexion that puts
    # the heel's and the toes' lowest points at one height (shin vertical)
    plantar = {"Right": 0.0, "Left": 0.0}
    kin.set({}, root_pos=np.array([x_c, 0.0, 1.0]), root_quat=WORLD_FROM_NATIVE)
    for side in ("Right", "Left"):
        jn = f"{P[side]}_ankle_plantar"

        def heel_minus_toe(a, side=side, jn=jn):
            kin.set({jn: a})
            return kin.points([f"{side}Foot"])[:, 2].min() - kin.points([f"{side}ToeBase"])[:, 2].min()
        plantar[side] = float(brentq(heel_minus_toe, D(-15), D(15), xtol=1e-6))
        kin.set({jn: 0.0})

    ax = kin.axis
    # Joint values are anatomical angles; a hinge turns its body by (value - ref) from qpos0 (MuJoCo `ref`: SMPL-X
    # bodies rest with the legs abducted 4 deg, so hip_abd and ankle_inv read +4 there; SOMA's refs are 0 here).
    ref = {j.name: float(j.ref) for j in body.joints}
    # The shank's axis at qpos0 (ankle -> knee, in the shank's frame = the world's at qpos0): vertical for SOMA's
    # T-pose (within 0.01 mrad), tilted 4 deg for SMPL-X. Within 0.1 mrad of vertical it is taken as vertical, which
    # keeps SOMA subjects' seated start bit-identical to the closed form written for it.
    shank_up = {}
    for side in ("Right", "Left"):
        s = -model.body_pos[kin.bid(f"{side}Foot")].astype(float)
        s /= np.linalg.norm(s)
        shank_up[side] = None if s[2] > np.cos(1e-4) else s

    def leg_angles(tilt: float, alpha: dict) -> dict:
        """Hips flexed by alpha[side] relative to the pelvis (abducted hip_abd_deg), shins vertical, feet flat."""
        R_pelvis, _ = pelvis(tilt)
        out = {"Spine1_flex": tilt}
        for side in ("Right", "Left"):
            p = P[side]
            jf, ja, jr, jk = (f"{p}_hip_flex", f"{p}_hip_abd", f"{p}_hip_rot", f"{p}_knee_flex")
            M = R_pelvis @ _rot(ax[jf], alpha[side] - ref[jf]) @ _rot(ax[ja], D(hip_abd_deg) - ref[ja])
            v = M.T @ np.array([0.0, 0.0, 1.0])            # the shank's axis must end up vertical in the world
            a_rot, a_knee = ax[jr], ax[jk]
            assert np.allclose(np.abs(a_rot), [0, 0, 1]) and np.allclose(a_knee, [1, 0, 0])
            s = shank_up[side]
            if s is None:                                  # the shank's axis is its local z
                kappa = float(np.arccos(np.clip(v[2], -1, 1)))        # R_x(k) e_z = (0, -sin k, cos k)
                phi = float(np.arctan2(v[0], -v[1]))                   # R_z(phi) (0, -s, c) = (s sin phi, -s cos phi, c)
            else:                                          # R_z(phi) R_x(k) s = v for a tilted rest shank s
                r, beta = float(np.hypot(s[1], s[2])), float(np.arctan2(s[1], s[2]))
                kappa = beta + float(np.arccos(np.clip(v[2] / r, -1, 1)))   # (R_x(k) s)_z = r cos(k - beta) = v_z
                u = (s[0], s[1] * np.cos(kappa) - s[2] * np.sin(kappa))
                phi = float(np.arctan2(v[1], v[0]) - np.arctan2(u[1], u[0]))
                phi = float(np.arctan2(np.sin(phi), np.cos(phi)))
            out.update({jf: alpha[side], ja: D(hip_abd_deg),
                        jr: phi * float(a_rot[2]) + ref[jr], jk: kappa + ref[jk],
                        f"{p}_ankle_plantar": plantar[side], f"{p}_ankle_inv": 0.0})
        return out

    def over_seat(Pts):
        return Pts[(Pts[:, 1] >= sp[:, 1].min()) & (Pts[:, 1] <= seat_front) & (np.abs(Pts[:, 0] - x_c) <= half_w)]

    def place(tilt, alpha):
        """Root for (tilt, alpha): back_gap in front of the backrest, the lowest seat-supported point on the seat.
        Returns (angles, root_pos, root_quat, {side: foot clearance}, buttocks gap, thigh gap) (gaps above the
        seat)."""
        ang = leg_angles(tilt, alpha)
        _, q = pelvis(tilt)
        y_mid = float(sp[:, 1].mean())
        kin.set(ang, root_pos=np.array([x_c, y_mid, 1.0]), root_quat=q)
        back = kin.points(["Hips", "Spine1", "Spine2", "Chest"])[:, 1].min()
        y = y_mid + seat_back + back_gap - back
        kin.set(ang, root_pos=np.array([x_c, y, 1.0]), root_quat=q)
        zb = over_seat(kin.points(["Hips"]))[:, 2].min()
        zt = over_seat(kin.points(["LeftLeg", "RightLeg"]))[:, 2].min()
        dz = (z_seat + seat_gap) - min(zb, zt)
        foot_clear = {sd: kin.points([f"{sd}Foot", f"{sd}ToeBase"])[:, 2].min() + dz for sd in ("Right", "Left")}
        return ang, np.array([x_c, y, 1.0 + dz]), q, foot_clear, zb + dz - z_seat, zt + dz - z_seat

    def alpha_for(tilt):
        """Per-side hip flexion putting each sole foot_gap above the floor (coupled only through the root height:
        a few alternating passes)."""
        alpha = {"Right": D(80), "Left": D(80)}
        ok = True
        for _ in range(3):
            for sd in ("Right", "Left"):
                f = lambda a, sd=sd: place(tilt, {**alpha, sd: a})[3][sd] - foot_gap
                lo, hi = D(55), D(105)
                if f(lo) * f(hi) < 0:
                    alpha[sd] = brentq(f, lo, hi, xtol=1e-6)
                else:
                    # (2026-11-13) a seat above the body's popliteal height (SMPL-X neutral at 0.44 m: 42.5 cm) has no
                    # root here: the solve stops at 55 deg with the feet short of the floor. Widening the bracket
                    # below 55 deg moved the tilt search to no root (tilt 0, the body slid 34 mm, feet unloaded):
                    # a high-seat posture needs a joint tilt / knee search, not done.
                    alpha[sd] = min((lo, hi), key=lambda a: abs(f(a)))
                    ok = False
        return alpha, ok

    def balance(tilt):
        a, _ = alpha_for(tilt)
        r = place(tilt, a)
        return r[4] - r[5]          # buttocks gap - thigh gap

    lo_t, hi_t = D(-12), D(12)
    try:
        tilt = brentq(balance, lo_t, hi_t, xtol=1e-6) if balance(lo_t) * balance(hi_t) < 0 else None
        if tilt is None:
            # (2026-11-13, drink_water v2) a body whose seated buttocks sit high relative to its thighs needs more
            # posterior tilt: SMPL-X neutral balances at 16.5 deg on a 0.40 m seat (c000: 4.9). Without it the tilt
            # fell back to 0, the buttocks hung 7-42 mm above the pan, and while settling the pelvis rocked back onto
            # them and lifted the feet off the floor. Only tried when +-12 deg has no root (c000 is unchanged).
            # Upright sitting tilts the pelvis back ~15-30 deg from standing, so 30 deg is still a sitting posture.
            hi_w = D(30)
            tilt = brentq(balance, hi_t, hi_w, xtol=1e-6) if balance(hi_t) * balance(hi_w) < 0 else 0.0
    except ValueError:
        tilt = 0.0
    alpha, feet_ok = alpha_for(tilt)
    ang, root_pos, root_quat, foot_clear, butt_gap, thigh_gap = place(tilt, alpha)
    angles = dict(ang)

    # arms: palms on the thighs, the hands relaxed (the arms solved with arm_fingers, then the rest_fingers set)
    for k, v in _rest_fingers(body, arm_fingers, rest_sides).items():
        if k in kin.qadr:
            angles[k] = float(v)
    kin.set(angles, root_pos=root_pos, root_quat=root_quat)
    arm_info = {}
    for side in ("Right", "Left"):
        a_side, info = _solve_arm(kin, angles, side, root_pos, root_quat, thigh_frac, hand_gap, pronation_tilt_deg,
                                  z_top, z_under, finger_gap=0.0005 if body.hand == "v1" else hand_gap,
                                  rest=arm_rest, x_mid=x_c)
        angles.update(a_side)
        arm_info[side] = info
    if rest_fingers != arm_fingers:
        for k, v in _rest_fingers(body, rest_fingers, rest_sides).items():
            if k in kin.qadr:
                angles[k] = float(v)
    kin.set(angles, root_pos=root_pos, root_quat=root_quat)

    # overlapping body pairs in this pose -> excluded (v2); selfcol v3: checked with a bounded allowance instead
    allow = {}
    if getattr(body, "selfcol", None) is not None:
        from .selfcollision import pose_allowances
        excludes, allow = [], pose_allowances(kin.m, kin.d, skip=_hand_thigh)
    else:
        excludes = _overlaps(kin, body)
    # report
    d = kin.d
    knee_front = kin.points(["LeftShin", "RightShin", "LeftLeg", "RightLeg"])
    thigh_top = kin.points(["LeftLeg", "RightLeg"])[:, 2].max()
    info = {
        "hip_flexion_deg": {sd: float(np.rad2deg(a)) for sd, a in alpha.items()},
        "pelvis_tilt_deg": float(np.rad2deg(tilt)),
        "feet_flat_on_floor": feet_ok, "buttocks_gap_m": float(butt_gap), "thigh_gap_m": float(thigh_gap),
        "foot_clearance_m": {sd: float(v) for sd, v in foot_clear.items()}, "root_pos": root_pos.tolist(),
        "knee_front_y": float(knee_front[:, 1].max()), "thigh_top_z": float(thigh_top),
        "table_underside_z": float(z_under), "table_underside_clearance_m": float(z_under - thigh_top),
        "seat_front_y": seat_front,
        "wrist_z": {s: float(d.xpos[kin.bid(f"{s}Hand")][2]) for s in ("Left", "Right")},
        "arms": arm_info, "excludes": excludes,
    }
    if allow:
        info["selfcol_allow_mm"] = {"-".join(k): round(v * 1000, 2) for k, v in allow.items()}
    return PoseResult(root_pos=root_pos, root_quat=root_quat, angles=angles, excludes=excludes, info=info, allow=allow)


ARM_JOINTS = ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex",
              "wrist_dev")


def _geom_min_along(m, d, g: int, u: np.ndarray) -> float:
    """min over geom g's surface of (point . u) (u a unit vector, world frame)."""
    c, R, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    T = mujoco.mjtGeom
    t = m.geom_type[g]
    cu, au = float(c @ u), R.T @ u                      # au: u in the geom frame
    if t == T.mjGEOM_SPHERE:
        return cu - sz[0]
    if t == T.mjGEOM_CAPSULE:
        return cu - abs(au[2]) * sz[1] - sz[0]
    if t == T.mjGEOM_CYLINDER:
        return cu - abs(au[2]) * sz[1] - sz[0] * float(np.sqrt(max(0.0, 1 - au[2] ** 2)))
    if t == T.mjGEOM_BOX:
        return cu - float(np.abs(au) @ sz)
    if t == T.mjGEOM_ELLIPSOID:
        return cu - float(np.sqrt(np.sum((sz * au) ** 2)))
    if t == T.mjGEOM_MESH:
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        return float(np.min((c + v @ R.T) @ u))
    return cu


# Body v3's resting arm (body option dynamics v3: `arm_rest` "v3"; joint dynamics and seated arm pose, 2026-11-13). No source gives
# measured joint angles of a seated person resting the hands on the thighs (references verifier: searched ergonomics /
# Dreyfuss / Hsiao & Keyserling 1991, which use it only as a start posture); the nearest measured posture is seated
# mousing (Onyebeke et al., Appl Ergon 45:564 (2014), n = 16): shoulder abduction 11 (6), flexion 30 (10), wrist
# extension 15 (9) deg. The v2 rest (pronation_tilt 35 deg, fingers 0.15 inward) put the palm on the thigh through
# shoulder internal rotation at 57-70 deg (of 70) with the forearm pronated only 23-28 deg and the wrist extended 53-58
# deg, and the curled fingertips met at the midline (thumb-thumb overlap 15 mm and 104 N, then index tips hooked at
# 590 N). v3: the palm faces down by forearm pronation (palm_tilt_deg 10, nominal pronation 75 deg,
# internal rotation 25), fingers along the thigh, the wrist near the mousing value, every arm joint at least
# margin_deg inside its range, and each hand's colliders at least mid_clear_m from the body's midline plane (hands
# 2 x mid_clear apart, no hand-hand contact whatever the pelvis start).
REST_V3 = {"palm_tilt_deg": 10.0, "finger_inward": 0.0, "lateral_m": 0.01, "margin_deg": 10.0, "mid_clear_m": 0.03,
           # nominal shoulder flex, abd, rot, elbow, pronation, wrist flex, dev (deg) and its weights
           "x0_deg": (20.0, 11.0, 25.0, 75.0, 75.0, -15.0, 0.0), "w_reg": (0.3, 0.03, 0.3, 0.03, 0.3, 1.0, 1.0)}


def _solve_arm(kin: _Kin, angles: dict, side: str, root_pos, root_quat, thigh_frac, hand_gap, tilt_deg,
               z_top, z_under, finger_gap: float = 0.0005, rest: str = "v2", x_mid: float | None = None):
    """Shoulder/elbow/wrist hinge angles that rest the palm on the same-side thigh (world frame targets). The anatomical
    hinges have no gimbal lock in their ranges, so the joint limits are the only bounds (rest "v3": REST_V3, the
    limits narrowed by its margin, and the hand kept clear of the midline plane x = x_mid)."""
    s = _side_sign(side)  # +1 right (world +x), -1 left
    p = SIDE_PREFIX[side]
    names = [f"{p}_{j}" for j in ARM_JOINTS]
    jr = {j.name: j.range for j in kin.body.joints}
    lo = np.array([jr[n][0] for n in names])
    hi = np.array([jr[n][1] for n in names])
    v3 = rest == "v3"
    if v3:
        mg = np.minimum(D(REST_V3["margin_deg"]), 0.45 * (hi - lo))
        lo, hi = lo + mg, hi - mg
    m, d = kin.m, kin.d
    hip = d.xpos[kin.bid(f"{side}Leg")].copy()
    knee = d.xpos[kin.bid(f"{side}Shin")].copy()
    target_xy = (hip + thigh_frac * (knee - hip))[:2]
    if v3:
        target_xy = target_xy + np.array([s * REST_V3["lateral_m"], 0.0])
    hand_b = kin.bid(f"{side}Hand")
    palm_g, finger_g = _hand_geoms(kin, side)
    thigh_g = kin.geoms(f"{side}Leg")
    fore_g = kin.geoms(f"{side}ForeArm")
    trunk_g = [g for l in ("Hips", "Spine1", "Spine2", "Chest") for g in kin.geoms(l)]
    mid2 = kin.bid(f"{side}HandMiddle2")
    t = D(REST_V3["palm_tilt_deg"] if v3 else tilt_deg)
    # palm normal: down, tilted toward the body's midline (half pronated); fingers forward, a little inward
    n_des = np.array([-s * np.sin(t), 0.0, -np.cos(t)])
    thigh_dir = (knee - hip) / np.linalg.norm(knee - hip)
    f_des = thigh_dir + np.array([-s * (REST_V3["finger_inward"] if v3 else 0.15), 0, 0])
    f_des /= np.linalg.norm(f_des)
    # nominal: arm down & a little forward, elbow bent, forearm half pronated
    x0 = D(np.array(REST_V3["x0_deg"] if v3 else [25.0, 8.0, 0.0, 70.0, 50.0, 0.0, 0.0]))
    x0 = np.clip(x0, lo + 1e-3, hi - 1e-3)
    w_reg = np.full(7, 0.03)
    w_reg[6] = 0.1           # wrist deviation near 0
    if v3:
        w_reg = np.array(REST_V3["w_reg"], float)
    hand_all = palm_g + finger_g
    u_mid = np.array([float(s), 0.0, 0.0])               # away from the midline, towards this side

    def mid_clear() -> float:
        """The hand's closest approach to the midline plane (m, > 0: on its own side)."""
        return min(_geom_min_along(m, d, g, u_mid) for g in hand_all) - s * x_mid

    def mind(ga, gb):
        return min(kin.dist(a, b) for a in ga for b in gb)

    def resid(x):
        a = dict(zip(names, x))
        kin.set(a)
        R = d.xmat[hand_b].reshape(3, 3)
        n = R @ np.array([0.0, 0.0, -1.0])
        fdir = d.xpos[mid2] - d.xpos[hand_b]
        fdir /= np.linalg.norm(fdir)
        palm = 0.5 * (d.xpos[hand_b] + d.xpos[mid2])
        r = [30.0 * (palm[:2] - target_xy)]
        pd, fd = mind(palm_g, thigh_g), mind(finger_g, thigh_g)
        if finger_gap >= 0:          # v1: the palm rests on the thigh, the fingers just clear it
            r.append([30.0 * (pd - hand_gap)])
            r.append([30.0 * min(0.0, fd - finger_gap)])
        else:                        # curled relaxed fingers: the hand rests on the fingers and the palm heel
            r.append([30.0 * (min(pd, fd) - hand_gap)])
            r.append([30.0 * min(0.0, fd - finger_gap)])
            r.append([5.0 * (pd - hand_gap)])
        r.append(1.0 * (n - n_des))
        r.append(0.7 * (fdir - f_des))
        r.append([30.0 * min(0.0, mind(fore_g, thigh_g) - 0.01)])
        r.append([10.0 * min(0.0, mind(fore_g + palm_g, trunk_g) - 0.02)])
        r.append([3.0 * max(0.0, d.xpos[hand_b][2] - (z_under - 0.05))])
        if v3 and x_mid is not None:     # the hands apart: each clear of the midline (no hand-hand contact)
            r.append([30.0 * min(0.0, mid_clear() - REST_V3["mid_clear_m"])])
        r.append(w_reg * (x - x0))
        return np.concatenate([np.atleast_1d(v) for v in r])

    sol = least_squares(resid, x0, bounds=(lo, hi), xtol=1e-10, ftol=1e-10, max_nfev=400, diff_step=1e-4)
    a = dict(zip(names, sol.x))
    kin.set(a)
    R = d.xmat[hand_b].reshape(3, 3)
    palm = 0.5 * (d.xpos[hand_b] + d.xpos[mid2])
    info = {
        "palm_xy_err_m": float(np.linalg.norm(palm[:2] - target_xy)),
        "palm_thigh_dist_m": mind(palm_g, thigh_g),
        "finger_thigh_min_dist_m": float(mind(finger_g, thigh_g)),
        "forearm_thigh_dist_m": mind(fore_g, thigh_g),
        "palm_normal": (R @ np.array([0, 0, -1.0])).round(3).tolist(),
        "wrist_z": float(d.xpos[hand_b][2]),
        "angles_deg": {n: round(float(np.rad2deg(v)), 1) for n, v in a.items()},
        "cost": float(sol.cost),
    }
    if v3:
        info["rest"] = "v3"
        if x_mid is not None:
            info["midline_clearance_m"] = float(mid_clear())
    return a, info


def _overlaps(kin: _Kin, body: Body, depth: float = 0.0005) -> list[tuple[str, str]]:
    """Body pairs of the subject (not already excluded, not parent-child) whose geoms interpenetrate by more than
    `depth` in the pose."""
    m, d = kin.m, kin.d
    hips = kin.bid("Hips")
    mine = set()
    for b in range(1, m.nbody):
        a = b
        while a > 0 and a != hips:
            a = m.body_parentid[a]
        if a == hips:
            mine.add(b)
    have = {tuple(sorted(p)) for p in body.excludes}
    mujoco.mj_forward(m, d)
    out = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if b1 in mine and b2 in mine and c.dist < -depth:
            pair = tuple(sorted((m.body(b1).name, m.body(b2).name)))
            if pair not in have and not _hand_thigh(pair):
                out.add(pair)
    return sorted(out)


def _hand_thigh(pair) -> bool:
    """Hand/finger/pad-thigh contact is the resting contact, never excluded."""
    a, b = pair
    return ("Hand" in a and b.endswith("Leg")) or ("Hand" in b and a.endswith("Leg"))
