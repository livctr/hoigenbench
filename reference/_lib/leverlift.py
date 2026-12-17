"""leverlift: push a hinged lever along its arc by hand contact on its trailing face, e.g. lift a single-lever faucet
from BELOW by its free end (2026-11-21). Plan-local and opt-in: nothing in the
core library changes, and no existing plan calls it unless it imports it.

Why: the faucet lever of kettle_fill / pet_water_bowl / bottle_backpack (faucet_emitter's lever, 0-25 deg about
a horizontal axis, free end toward the person) is lifted from below. An earlier press_poses + JointPress attempt (pointing index,
fixed (yaw, tilt, roll) lists) found no clean pose (palm down: the hand sat on the counter; palm up: IK 153 mm short),
and the handle family's tip pinch was wired but never reached.

How (everything from scene constants + the policy's private kinematic copy, no simulator state):
  * Lever(ctx, fixture): the hinge from constants (pivot_world, axis_world, the handle's rest pose -> the bar's
    direction, the bar radius and length), the angle from obs extra[<fixture>_q]. centre(q, s) / tangent(q, s) /
    face(q, s): the bar's axis point s m from the pivot, the direction that point moves for +q (direction=+1) and the
    contact point on the bar's surface on the side the push comes from (for +q on a faucet: its underside).
  * MODES: hand contact modes, each a hand posture plus a contact on the skin with its outward normal (the push
    direction): "side" = the radial side of the index's proximal phalanx in a loose fist, thumb tucked (the lever rests
    on top of a thumb-up fist: the commonest way people nudge a single lever up), "pads" = the index + middle distal
    pads of a slightly flexed open hand (palm up), "point" = the pointing index's pad (button.point_q).
  * plan_push(ctx, side, lever, q_target, ...): the plan-time search. For each mode, every rotation of the hand about
    the push direction (yaw grid) and small pitch / roll tilts of the contact normal: the wrist pose that puts the
    contact `gap` m short of the face at the lever's current angle; IK (kin.solve, the plan's solve_defaults, e.g.
    rhythm), then the end of the stroke (the contact on the face at q_target, same hand orientation) warm-started from
    it. Candidates are ranked (start + end IK clean, no keep-out / self penetration, then a comfort cost: joint
    margins to their range ends, clavicle elevation, wrist deviation) and the best is returned as a PushPlan
    (mode, hand_q, wrist poses, solutions, the ranked table for the log).
  * LeverPush(side, lever, plan, q_target, ...): the guarded stroke in joint space (as press_turn.JointPress: one or
    two damped Jacobian steps of the COMMANDED arm per tick, wrist orientation held, so no ArmDriver re-solve):
    approach -- the commanded contact closes the gap along the push direction (v_free) until the hand's force on the
    lever passes F_touch; lift -- the commanded contact runs along the lever's ARC (the angle advances at w_lift while
    the force is under F_set, holds up to F_max, backs off above it, and never leads the measured lever by more than
    lead_max rad); done when the lever reaches q_target -> hold (hold_s, or until(ctx)) -> release: the hand goes back
    along -push by `drop` and toward its start on a minimum-jerk joint path; DONE once it no longer touches the lever.
    FAILED when the stroke runs past q_target + over without reaching it (blocked) or on timeout.
  * planned_reach(side, lever, q_target, ...) -> (lp, Reach): the search run once at the reach's start (cached) and a
    library Reach to its start pose whose last `standoff` m runs along the push direction (rising under a faucet).

Plans opt in like this (a sketch):
    from _lib import leverlift as LL
    lev = LL.Lever(ctx, "faucet", s=0.115)
    lp, reach = LL.planned_reach("L", lev, math.radians(21))
    Step("L_reach", reach, lane="L")
    Step("L_lift", LL.LeverPush("L", lev, lp, math.radians(21), parts=("faucet", "faucet_lever")), lane="L", ...)
Numbers (F_set etc.) are starting points; each plan documents what it used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from hoigenbench.skills import button as B
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.kin import Pose

_SN = {"R": "RightHand", "L": "LeftHand"}
_D = math.radians

# ---------------------------------------------------------------------------------------------------------- hand modes
# loose fist, the index a little less flexed than the others so its proximal phalanx's radial side is the top of the
# fist when the forearm is near neutral (thumb up); the thumb across the front of the curled fingers (below the radial
# edge, out of the lever's way). Joint values in rad (hand v3 actuator names without the side).
_SIDE_Q = {"index_mcp_flex": 1.05, "index_curl": 1.55, "index_mcp_abd": 0.0,
           "middle_mcp_flex": 1.25, "middle_curl": 1.75, "ring_mcp_flex": 1.3, "ring_curl": 1.8,
           "little_mcp_flex": 1.3, "little_curl": 1.8,
           "thumb_cmc_flex": 0.4, "thumb_cmc_abd": 0.9, "thumb_cmc_opp": 0.9, "thumb_mcp_flex": 0.3,
           "thumb_ip_flex": 0.0}
# (thumb: a plan-time probe, 900 thumb postures on the kin model with the sim's collision filter: every
# thumb meets the index somewhere; this one clears it by 2.5 mm (Thumb1-Index1) and sits 6 mm below the radial contact
# plane; MCP 17 / IP 0 deg are inside hand v3's power window. A first dev run's thumb pressed Index3 / Index4 at 5-10 N.)
# open hand, fingers slightly flexed (pads face up when the palm does), thumb alongside the index
_PADS_Q = {"index_mcp_flex": 0.25, "index_curl": 0.45, "index_mcp_abd": 0.0,
           "middle_mcp_flex": 0.25, "middle_curl": 0.45, "ring_mcp_flex": 0.35, "ring_curl": 0.6,
           "little_mcp_flex": 0.4, "little_curl": 0.7,
           "thumb_cmc_flex": 0.2, "thumb_cmc_abd": 0.15, "thumb_cmc_opp": 0.25, "thumb_mcp_flex": 0.15,
           "thumb_ip_flex": 0.15}
# mode -> (hand posture, contact kind, segment)
MODES = {
    "side": (_SIDE_Q, "radial", "Index2"),
    "pads": (_PADS_Q, "pads", ("Index4", "Middle4")),
    "point": (None, "pads", ("Index4",)),
    # (opt-in): a straddling tip pinch (pinch_q) around a thin lever: "thumb" pushes with the thumb pad toward the
    # index (the lever's inner side of a two-handle faucet: open), "index_opp" with the index pad toward the thumb
    # (close). Their posture comes from pinch_q via plan_push(hand_qs=...) / opp_plan; hand_q() has none for them.
    "thumb": (None, "opp", ("Thumb3", "Index4")),
    "index_opp": (None, "opp", ("Index4", "Thumb3")),
}


def pinch_q(ctx: SkillContext, side: str, half_aperture: float = 0.013, gtype: int = 24) -> dict:
    """The hand model's tip pinch (gtype 24) shaped for a part of radius `half_aperture` (a = 1): thumb and index
    pads ~2 x half_aperture apart, the other fingers curled. Around a 7 mm lever, 13 mm leaves ~6 mm each side."""
    return dict(ctx.hands[side].shape("pinch", float(half_aperture), gtype=int(gtype)).at(1.0))


def hand_q(side: str, mode: str) -> dict:
    q = MODES[mode][0]
    if q is None:
        return B.point_q(side)
    return {f"{side}_{k}": v for k, v in q.items()}


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _rot(axis, ang):
    a = _unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def _geom_of(kin, body: str):
    import mujoco
    b = kin.mj.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_BODY, body)
    for g in range(kin.m.ngeom):
        if kin.m.geom_bodyid[g] == b and kin.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return g
    return None


def contact_frame(ctx: SkillContext, side: str, mode: str, q: dict | None = None):
    """(contact point, outward normal = push direction, finger direction) in the WRIST frame for the mode's posture.
    radial: the radial (thumb-side) surface of the segment's capsule at its middle; pads: the mean of the distal pads,
    the palmar normal made perpendicular to the distal phalanx, plus the distal capsule's radius."""
    S = _SN[side]
    k = ctx.kin
    q = q if q is not None else hand_q(side, mode)
    _, kind, seg = MODES[mode]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    tip = np.asarray(k.site(B.tip_site(side)), float)
    i2 = k.body_pose(f"{S}Index2").p
    p2 = k.body_pose(f"{S}Pinky2").p
    f = _unit(tip - i2)
    across = _unit(p2 - i2)                                  # index -> little finger
    palm_n = _unit(np.cross(f, across) * (1.0 if side == "R" else -1.0))
    if kind == "radial":
        g = _geom_of(k, f"{S}{seg}")
        c = k.d.geom_xpos[g].copy()
        ax = k.d.geom_xmat[g].reshape(3, 3)[:, 2]
        n = -across - float(-across @ ax) * ax
        n = _unit(n)
        c = c + float(k.m.geom_size[g][0]) * n
        fd = _unit(ax if float(ax @ (tip - c)) > 0 else -ax)
    elif kind == "opp":                                       # the first digit's pad, facing the second digit
        g = _geom_of(k, f"{S}{seg[0]}")
        g2 = _geom_of(k, f"{S}{seg[1]}")
        c = k.d.geom_xpos[g].copy()
        ax = k.d.geom_xmat[g].reshape(3, 3)[:, 2]
        n = k.d.geom_xpos[g2] - c
        n = _unit(n - float(n @ ax) * ax)
        c = c + (float(k.m.geom_size[g][0]) + 0.002) * n           # + the pad spheres (2 mm)
        fd = _unit(ax if float(ax @ (tip - c)) > 0 else -ax) if seg[0].startswith("Index") else _unit(
            np.asarray(k.site(f"{S}ThumbEnd"), float) - c)
    else:
        segs = (seg,) if isinstance(seg, str) else tuple(seg)
        pts, ns, rs = [], [], []
        for sname in segs:
            g = _geom_of(k, f"{S}{sname}")
            ctr = k.d.geom_xpos[g].copy()
            ax = k.d.geom_xmat[g].reshape(3, 3)[:, 2]
            nn = palm_n - float(palm_n @ ax) * ax
            pts.append(ctr)
            ns.append(_unit(nn))
            rs.append(float(k.m.geom_size[g][0]) + 0.002)        # + the pad spheres (2 mm)
        n = _unit(np.mean(ns, 0))
        c = np.mean(pts, 0) + float(np.mean(rs)) * n
        fd = f
    fd = _unit(fd - float(fd @ n) * n)
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (c - W.p), W.R.T @ n, W.R.T @ fd


# --------------------------------------------------------------------------------------------------------------- lever
class Lever:
    """A hinged bar from a fixture's published constants. s: the contact's distance from the pivot (default 0.88 x the
    bar's length: near the free end, as the texts ask). direction +1 = push toward +q (a faucet: lift), -1 = toward -q."""

    def __init__(self, ctx: SkillContext, fixture: str, *, s: float | None = None, q_key: str | None = None,
                 direction: int = 1, length: float | None = None, radius: float | None = None, spec: dict | None = None):
        """spec (optional, for fixtures that publish their valves elsewhere, e.g. a23_basin's twin faucet
        constants[faucet]["valves"]["hot"]): {"pivot_world", "axis_world", "tip_world" (the bar's free end at q = 0),
        "range", "q_closed"}; the bar may sit off the pivot along the axis (its axial offset is kept)."""
        C = ctx.info["constants"]["objects"][fixture]
        self.fixture = fixture
        self.axial = 0.0
        if spec is not None:
            j = spec
            self.pivot = np.asarray(j["pivot_world"], float)
            self.axis = _unit(j["axis_world"])
            d = np.asarray(j["tip_world"], float) - self.pivot
            self.axial = float(d @ self.axis)
            d = d - self.axial * self.axis
            h = {}
            length = float(np.linalg.norm(d)) if length is None else length
        else:
            j = C["joint"]
            self.pivot = np.asarray(j["pivot_world"], float)
            self.axis = _unit(j["axis_world"])
            h = C.get("handle", {})
            p0 = np.asarray(C.get("handle_pose0", {}).get("pos", self.pivot), float)
            d = p0 - self.pivot
            d = d - float(d @ self.axis) * self.axis
            if np.linalg.norm(d) < 1e-6:                          # handle centred on the pivot: the mount's front normal
                d = np.asarray(C.get("mount", {}).get("front_normal_world", (0.0, -1.0, 0.0)), float)
                d = d - float(d @ self.axis) * self.axis
        self.q_lo, self.q_hi = (float(v) for v in j.get("range", (-math.pi, math.pi)))
        self.dir0 = _unit(d)
        self.length = float(length if length is not None else C.get("params", {}).get("length", h.get("length", 0.12)))
        self.radius = float(radius if radius is not None else h.get("radius", C.get("radius", 0.01)))
        self.s = float(s if s is not None else 0.88 * self.length)
        self.q_key = q_key or f"{fixture}_q"
        self.direction = 1 if direction >= 0 else -1
        self.q0 = float(j.get("q_closed", 0.0))

    def q(self, ctx: SkillContext) -> float:
        ex = ctx.obs.get("extra")
        if isinstance(ex, dict) and self.q_key in ex:
            return float(ex[self.q_key])
        return self.q0

    def centre(self, q: float, s: float | None = None) -> np.ndarray:
        return self.pivot + self.axial * self.axis + _rot(self.axis, q) @ ((self.s if s is None else s) * self.dir0)

    def bar_dir(self, q: float) -> np.ndarray:
        return _rot(self.axis, q) @ self.dir0

    def tangent(self, q: float) -> np.ndarray:
        """Unit direction the bar point moves for a push (direction x d/dq)."""
        return self.direction * _unit(np.cross(self.axis, self.bar_dir(q)))

    def face(self, q: float, s: float | None = None) -> np.ndarray:
        """The bar's surface point the push comes from (its trailing face)."""
        return self.centre(q, s) - self.radius * self.tangent(q)


# ------------------------------------------------------------------------------------------------------ plan-time search
@dataclass
class PushPlan:
    mode: str
    hand_q: dict
    R: np.ndarray                    # wrist orientation (world) held through the stroke
    c_loc: np.ndarray                # contact point in the wrist frame
    n_loc: np.ndarray                # push direction in the wrist frame
    start: Pose                      # wrist pose: the contact `gap` short of the face at the start angle
    end: Pose                        # wrist pose: the contact on the face at q_target
    sol_start: object = None
    sol_end: object = None
    cost: float = 0.0
    yaw_tilt_roll: tuple = (0.0, 0.0, 0.0)
    table: list = field(default_factory=list)

    def via(self, back: float = 0.0, down: float = 0.0, toward=None) -> Pose:
        """The start pose shifted by `back` m along `toward` (a world direction) and `down` m along -push."""
        n = self.R @ self.n_loc
        p = self.start.p - down * n + (back * _unit(toward) if toward is not None else 0.0)
        return Pose(p, self.R.copy())


_YAWS = tuple(range(0, 360, 20))
_TILTS = ((0.0, 0.0), (20.0, 0.0), (-20.0, 0.0), (0.0, 20.0), (0.0, -20.0))


def _wrist_R(n_loc, f_loc, t, e1, yaw, pitch, roll):
    """Wrist rotation mapping the hand's push normal onto t (tilted by pitch / roll) and its finger direction onto
    the world direction at `yaw` deg about t from e1."""
    e2 = np.cross(t, e1)
    ey = math.cos(_D(yaw)) * e1 + math.sin(_D(yaw)) * e2
    tw = _rot(ey, _D(roll)) @ (_rot(np.cross(t, ey), _D(pitch)) @ t)
    fw = _rot(ey, _D(roll)) @ (_rot(np.cross(t, ey), _D(pitch)) @ ey)
    A = np.stack([n_loc, f_loc, np.cross(n_loc, f_loc)], 1)
    Bm = np.stack([tw, fw, np.cross(tw, fw)], 1)
    U, _, Vt = np.linalg.svd(Bm @ A.T)
    return U @ Vt


def comfort_cost(kin, side: str, targets: dict, margin_deg: float = 20.0) -> float:
    """Sum over the side's arm joints of (1 - margin / margin_deg)^2 for joints closer than margin_deg to a range end,
    + the clavicle's elevation (per 10 deg) + |wrist deviation| (per 30 deg)."""
    from hoigenbench.skills.kin import ARM
    import mujoco
    c = 0.0
    for j in ARM:
        n = f"{side}_{j}"
        if n not in targets:
            continue
        jid = kin.mj.mj_name2id(kin.m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if jid < 0:
            continue
        lo, hi = kin.m.jnt_range[jid]
        v = float(targets[n])
        mg = min(v - lo, hi - v)
        c += max(0.0, 1.0 - mg / _D(margin_deg)) ** 2
    c += max(0.0, float(targets.get(f"{side}_clav_elev", 0.0))) / _D(10.0)
    c += abs(float(targets.get(f"{side}_wrist_dev", 0.0))) / _D(30.0)
    return c


def plan_push(ctx: SkillContext, side: str, lever: Lever, q_target: float, *, modes=("side", "pads", "point"),
              yaws=_YAWS, tilts=_TILTS, gap: float = 0.025, trunk: bool = False, keep_out=None, selfcol: float = 0.005,
              top: int = 6, iters_coarse: int = 60, iters: int = 200, w_center: float = 3e-3, tol_end: float = 0.008,
              yaw_pref=None, verbose: bool = False, hand_qs: dict | None = None, turn_with: float = 0.0,
              assume=None, frame_qs: dict | None = None, sweep: dict | None = None) -> PushPlan | None:
    """The plan-time search (see the module docstring). yaw_pref: optional (yaw deg, weight per 90 deg) to prefer
    hand headings near yaw (0 = the fingers along the bar toward its free end). Returns None if nothing solved.
    Opt-ins (defaults = the original search, unchanged): hand_qs {mode: posture} (needed for "thumb" / "index_opp",
    e.g. pinch_q); turn_with: the stroke end's wrist orientation turned about the lever axis by this fraction of the
    stroke (a hand that turns with the lever, as LeverPush(turn_with)); assume: {actuator: value} or callable(ctx)
    -> dict put on top of the commanded targets for the search (e.g. a trunk lean that is still under way).
    More opt-ins (default None = unchanged): frame_qs {mode: posture} = the posture the contact frame is measured in
    (e.g. the tip pinch, while hand_qs holds the same thumb with the index curled away: "thumb alone"); sweep
    {"joint": the lever's joint name, "n": samples, "margin": m, "allow": hand body-name suffixes allowed to touch
    the lever (the contact digit)} = the stroke is swept on the kin model (lever at q_i, the arm blended from the start
    to the end solution) and any other hand / arm link within `margin` of the lever counts as a fault (row
    sweep_mm; a candidate with one is not ok): the lever's swing must not run into the curled fingers."""
    kin = ctx.kin
    tg = ctx.cmd.targets
    if assume is not None:
        tg = tg.copy()
        for n_, v_ in (assume(ctx) if callable(assume) else assume).items():
            if n_ in ctx.cmd.index:
                tg[ctx.cmd.index[n_]] = float(v_)
    Rturn = _rot(lever.axis, float(turn_with) * (float(q_target) - lever.q(ctx))) if turn_with else None
    ko = keep_out if keep_out is not None else kin.default_keep_outs(ctx.scene, side, cross_body=True, mounted="geom")
    q_now = lever.q(ctx)
    t0, t1 = lever.tangent(q_now), lever.tangent(q_target)
    c0 = lever.face(q_now) - gap * t0
    c1 = lever.face(q_target)
    e1 = lever.bar_dir(q_now)
    e1 = _unit(e1 - float(e1 @ t0) * t0)
    kin.sync(ctx.obs["mj_qpos"])
    kin.mj.mj_kinematics(kin.m, kin.d)
    kin.mj.mj_collision(kin.m, kin.d)
    base = {(int(kin.d.contact[i].geom1), int(kin.d.contact[i].geom2)) for i in range(kin.d.ncon)}
    cand = []
    for mode in modes:
        hq = hand_qs[mode] if hand_qs is not None and mode in hand_qs else hand_q(side, mode)
        c_loc, n_loc, f_loc = contact_frame(ctx, side, mode, frame_qs[mode] if frame_qs and mode in frame_qs else hq)
        for yaw in yaws:
            for pitch, roll in tilts:
                R = _wrist_R(n_loc, f_loc, t0, e1, yaw, pitch, roll)
                P = Pose(c0 - R @ c_loc, R)
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(tg)
                sol = kin.solve(side, P, trunk=trunk, keep_out=ko, hand_q=hq, iters=iters_coarse, restarts=False,
                                w_center=w_center)
                key = sol.pos_err_m + 0.05 * sol.rot_err_rad + 10.0 * sol.penetration_m
                cand.append((key, mode, yaw, pitch, roll, R, c_loc, n_loc, hq))
    cand.sort(key=lambda r: r[0])
    table, best = [], None
    for key, mode, yaw, pitch, roll, R, c_loc, n_loc, hq in cand[:top]:
        P0 = Pose(c0 - R @ c_loc, R)
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(tg)
        s0 = kin.solve(side, P0, trunk=trunk, keep_out=ko, hand_q=hq, iters=iters, restarts=True, w_center=w_center)
        pen, _ = B.self_penetration(kin, side, float(selfcol), baseline=base) if selfcol else (0.0, None)
        # the stroke's end, warm-started from the start solution (the same hand orientation), no keep-outs (the hand
        # is meant to touch the lever there)
        R1 = R if Rturn is None else Rturn @ R
        P1 = Pose(c1 - R1 @ c_loc, R1)
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(tg)
        kin.set_commanded(s0.targets)
        s1 = kin.solve(side, P1, trunk=trunk, keep_out=None, hand_q=hq, iters=iters, restarts=False, w_center=w_center)
        ok0 = bool(s0.ok) and s0.penetration_m <= 0.0 and pen <= 0.0
        ok1 = s1.pos_err_m <= tol_end
        sw = None
        if sweep is not None:
            sw = _sweep_fault(ctx, side, lever, sweep, tg, s0.targets, s1.targets, hq, q_now, q_target)
            ok1 = ok1 and sw[0] <= 0.0
        cc = comfort_cost(kin, side, s0.targets) + comfort_cost(kin, side, s1.targets)
        if yaw_pref is not None:
            dy = abs(((yaw - yaw_pref[0]) + 180.0) % 360.0 - 180.0)
            cc += float(yaw_pref[1]) * dy / 90.0
        rank = (not ok0, not ok1, round(s0.pos_err_m + s1.pos_err_m, 3), cc)
        row = dict(mode=mode, ytr=(yaw, pitch, roll), err0_mm=round(1e3 * s0.pos_err_m, 1),
                   rot0_deg=round(math.degrees(s0.rot_err_rad), 1), pen0_mm=round(1e3 * s0.penetration_m, 1),
                   self_mm=round(1e3 * pen, 1), err1_mm=round(1e3 * s1.pos_err_m, 1), comfort=round(cc, 2), ok=ok0 and ok1)
        if sw is not None:
            row.update(sweep_mm=round(1e3 * sw[0], 1), sweep_at=sw[1])
        table.append(row)
        if verbose:
            print("leverlift cand", row)
        if best is None or rank < best[0]:
            best = (rank, PushPlan(mode, hq, R.copy(), c_loc, n_loc, P0, P1, s0, s1, cc, (yaw, pitch, roll)))
    kin.sync(ctx.obs["mj_qpos"])
    if best is None:
        return None
    best[1].table = table
    return best[1]


def _sweep_fault(ctx, side, lever, sweep, tg, qa, qb, hq, q0, q1):
    """(deepest intrusion m >= 0 of a non-allowed hand / arm link into the lever's `margin` zone over the
    stroke, where). The lever joint is set to q_i on the kin model, the arm to the blend of the start / end solutions."""
    import mujoco
    k = ctx.kin
    jid = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_JOINT, sweep["joint"])
    lb = int(k.m.jnt_bodyid[jid])
    lev_g = {g for g in range(k.m.ngeom) if int(k.m.geom_bodyid[g]) == lb}
    pre = {"L": "Left", "R": "Right"}[side]
    allow = tuple(sweep.get("allow", ()))
    arm_g = set()
    for g in range(k.m.ngeom):
        b = k.m.body(k.m.geom_bodyid[g]).name
        if b.startswith(pre) and not (allow and b.endswith(allow)):
            arm_g.add(g)
    mg = float(sweep.get("margin", 0.004))
    old = k.m.geom_margin.copy()
    worst, where = 0.0, None
    try:
        for g in arm_g:
            k.m.geom_margin[g] = mg
        n = int(sweep.get("n", 5))
        for i in range(n):
            u = i / max(1, n - 1)
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(tg)
            k.set_commanded({nm: (1 - u) * float(qa[nm]) + u * float(qb.get(nm, qa[nm])) for nm in qa})
            k.set_commanded(hq)
            k.d.qpos[k.m.jnt_qposadr[jid]] = q0 + u * (q1 - q0)
            k.mj.mj_kinematics(k.m, k.d)
            k.mj.mj_collision(k.m, k.d)
            for j in range(k.d.ncon):
                c = k.d.contact[j]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in lev_g and g2 in arm_g) or (g2 in lev_g and g1 in arm_g):
                    d = mg - float(c.dist)
                    if d > worst:
                        worst = d
                        a = g2 if g1 in lev_g else g1
                        where = (round(u, 2), k.m.body(k.m.geom_bodyid[a]).name)
    finally:
        k.m.geom_margin[:] = old
        k.sync(ctx.obs["mj_qpos"])
    return worst, where


# ------------------------------------------------------------------------------------------------------------- the push
class LeverPush(Skill):
    """The guarded stroke (module docstring). parts: the lever's log entity names (the hand's force on them is the
    guard). until(ctx): hold until it holds (else hold_s). done_q: the stroke ends when the measured angle passes it
    (default q_target). Events: start, touch, done, hold_end, released / failed."""
    name = "lever_push"

    def __init__(self, side: str, lever: Lever, plan, q_target: float, parts, *, done_q: float | None = None,
                 F_touch: float = 0.4, F_set: float = 6.0, F_max: float = 12.0, v_free: float = 0.04,
                 w_lift: float = 0.45, lead_max: float = 0.05, press_in: float = 0.003, over: float = 0.12,
                 ramp_s: float = 0.25,
                 hold_s: float = 0.3, until=None, hold_max_s: float = 20.0, drop: float = 0.035, back: float = 0.0,
                 back_dir=None, release_T: float = 0.7, stiff_press: float = 1.2, dq_max: float = 0.02,
                 timeout_s: float = 30.0, extra_joints: tuple = (), turn_with: float = 0.0,
                 stall_s: float | None = None, stall_ok: float | None = None, settle_T: float | None = None,
                 settle_q=None, fk: str = "measured", settle_clav: bool = False, home_k: float = 0.0,
                 home_v: float = 0.03, home_max: float = 0.03, fk_tau: float = 0.3):
        """Opt-in: turn_with = the fraction of the lever's turn the wrist orientation follows (about the lever
        axis; 0 = held, the default). A straddling pinch round a lever that turns about a vertical post needs it
        (a held hand would jam the bar diagonally between thumb and index)."""
        self.turn_with = float(turn_with)
        # opt-in: stall_s = the stroke's stall exit: no lever progress (0.5 deg) for stall_s s during the lift ->
        # event 'stall' and the hold (and release) as if done, IF the lever is past stall_ok (rad, in the push
        # direction; None = anywhere), else FAILED (event 'failed', reason 'stall'). Default None = the original stroke.
        self.stall_s = None if stall_s is None else float(stall_s)
        self.stall_ok = None if stall_ok is None else float(stall_ok)
        # opt-in: settle_T = the push starts from a PRE-pose (e.g. 3 cm above and inside the start): the commanded
        # contact first moves to the plan's start contact (lp.start + lp.R c_loc, a world point) along a minimum-jerk
        # straight line in settle_T s (Jacobian steps of the commanded arm on the MEASURED trunk, so a lean that sags
        # a degree or two is absorbed; in a dev run an open-loop reach ended 15 mm short, the thumb on the lever's end cap),
        # then the usual approach. A touch during the settle starts the approach at once (event 'settle_touch').
        self.settle_T = None if settle_T is None else float(settle_T)
        # settle_q (with settle_T): dict or callable(ctx) -> arm posture (e.g. the plan's start solution): the settle is
        # then a minimum-jerk JOINT blend to it instead of the Cartesian line (dev runs: Jacobian steps down 6 cm from a
        # pre-pose near full extension ended 10 mm off; a 3 cm one ended 0.9 mm off)
        self.settle_q = settle_q
        # opt-ins (defaults = unchanged). fk = where the per-tick FK takes the joints the push does not
        # drive (the clavicles; the trunk unless in extra_joints): "measured" (default: obs, so the clavicle's own sway
        # feeds the full-gain Jacobian step), "commanded" (every actuated joint from the command: open loop) or "clav"
        # (only the clavicles from the command; a sagging trunk lean is still absorbed) or "lowpass" (clavicles + trunk
        # measured but low-passed, time constant fk_tau: keeps the static sag compensation); press_turn.fk_sync. With fk !=
        # "measured" the release posture is also solved with the clavicles held (kin.solve clavicle=False), so the
        # release blend lands where its plan put it. settle_clav (with settle_T + settle_q): the joint-blend settle also
        # blends the side's clavicles to settle_q's values (the push writes ARM[2:] only, so the plan's clavicle was
        # dropped: in a dev run protraction -10.2 deg measured vs -3.5 planned, the hand ~7 cm off with every arm joint on
        # its plan); after the settle they stay commanded there.
        from .press_turn import FK_MODES
        if fk not in FK_MODES:
            raise ValueError(f"fk={fk!r}: expected one of {FK_MODES}")
        self.fk, self.settle_clav, self.fk_tau, self._fk_state = fk, bool(settle_clav), float(fk_tau), {}
        # opt-in home_k (1/s; 0 = off, unchanged): before the touch (Cartesian settle and approach) the measured
        # contact's error from the commanded goal, ACROSS the push direction, is integrated into a goal correction (at
        # most home_v m/s, home_max m in all; kept after the touch) - JointPress's axis term for the lever. Meant for
        # fk="commanded" / "clav", which drop the measured-clavicle / trunk compensation: kettle_fill's lid flick with
        # fk="commanded" alone ran 8 mm under the lid tab and failed 'no contact'.
        self.home_k, self.home_v, self.home_max = float(home_k), float(home_v), float(home_max)
        self.side, self.lever, self.plan_ = side, lever, plan
        self.q_target = float(q_target)
        self.done_q = float(done_q) if done_q is not None else float(q_target)
        self.parts = (parts,) if isinstance(parts, str) else tuple(parts)
        self.F_touch, self.F_set, self.F_max = float(F_touch), float(F_set), float(F_max)
        self.v_free, self.w_lift, self.lead_max = float(v_free), float(w_lift), float(lead_max)
        self.press_in, self.over, self.ramp_s = float(press_in), float(over), max(1e-3, float(ramp_s))
        self.hold_s, self.until, self.hold_max_s = float(hold_s), until, float(hold_max_s)
        self.drop, self.back, self.back_dir, self.release_T = float(drop), float(back), back_dir, float(release_T)
        self.stiff_press, self.dq_max = float(stiff_press), float(dq_max)
        self.extra_joints = tuple(extra_joints)
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if any(
            j.split("_")[0] in ("Spine1", "Spine2", "Chest") for j in self.extra_joints) else ())
        self.timeout_s = timeout_s

    def _plan(self, ctx):
        return self.plan_(ctx) if callable(self.plan_) else self.plan_

    def _fk_cmd(self, ctx):
        from .press_turn import fk_sync
        k = ctx.kin
        fk_sync(ctx, self.side, self.fk, self._fk_state, self.fk_tau)
        k.set_commanded({**self.qc, **self.hq})
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return W.p + W.R @ self.c_loc, W.R.copy()

    def _contact_meas(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(self.side)
        return W.p + W.R @ self.c_loc

    def start(self, ctx: SkillContext) -> None:
        from hoigenbench.skills.kin import ARM
        from hoigenbench.skills.reach import commanded
        lp = self._plan(ctx)
        self.c_loc, self.hq = np.asarray(lp.c_loc, float), dict(lp.hand_q)
        self.names = [f"{self.side}_{j}" for j in ARM[2:]] + list(self.extra_joints)
        self.qc = commanded(ctx, self.names)
        self.q_start = dict(self.qc)
        self._fk_state = {}                         # fk="lowpass" filter (restarts with the step)
        self.c_cmd0, self.R0 = self._fk_cmd(ctx)
        L = self.lever
        self.qs = L.q(ctx)
        self.theta = self.qs                        # commanded lever angle (the contact rides the arc at it)
        f0 = L.face(self.qs)
        t = L.tangent(self.qs)
        self.g = float((f0 - self.c_cmd0) @ t)      # the gap still to close along the push direction
        self.off = (self.c_cmd0 - f0) - float((self.c_cmd0 - f0) @ t) * t   # lateral offset kept (re-centred below)
        self.phase, self.t_phase, self.touch, self.peak = "approach", ctx.t, None, 0.0
        self.hcorr = np.zeros(3)                    # home_k correction (stays 0 when off)
        for a in ("q_prog", "t_prog", "q_hold", "q_rel"):        # a retried step starts clean
            if hasattr(self, a):
                delattr(self, a)
        if self.settle_T is not None:
            self.q_set0 = dict(self.qc)
            sq = self.settle_q(ctx) if callable(self.settle_q) else self.settle_q
            self.q_set1 = None if sq is None else {n: float(sq.get(n, v)) for n, v in self.qc.items()}
            self.c_set0_q, self.c_set1_q = None, None
            if self.settle_clav and sq is not None:              # opt-in: the plan's clavicles too
                cn = [n for n in (f"{self.side}_clav_elev", f"{self.side}_clav_prot") if n in sq]
                self.c_set0_q = commanded(ctx, cn)
                self.c_set1_q = {n: float(sq[n]) for n in cn if n in self.c_set0_q}
            self.c_set0 = self.c_cmd0.copy()
            self.c_set1 = np.asarray(lp.start.p, float) + np.asarray(lp.R, float) @ self.c_loc
            self.phase = "settle"
        meas = self._contact_meas(ctx)
        ctx.mark(skill=self.name, side=self.side, event="start", mode=getattr(lp, "mode", "?"),
                 gap_mm=round(1e3 * self.g, 1), lat_mm=round(1e3 * float(np.linalg.norm(self.off)), 1),
                 cmd_vs_meas_mm=np.round((self.c_cmd0 - meas) * 1e3, 1).tolist(), q0_deg=round(math.degrees(self.qs), 2))

    def _goal(self, ctx):
        g = self._goal_nom(ctx)
        return g + self.hcorr if self.home_k > 0.0 else g

    def _home(self, ctx, F) -> None:
        """Opt-in (home_k > 0): one tick of the pre-touch homing of the measured contact (__init__)."""
        if self.home_k <= 0.0 or F > self.F_touch or self.touch is not None:
            return
        if not (self.phase == "approach" or (self.phase == "settle" and getattr(self, "q_set1", None) is None)):
            return
        t = self.lever.tangent(self.theta)
        e = self._goal_nom(ctx) - self._contact_meas(ctx)
        e = e - float(e @ t) * t
        d = self.home_k * ctx.dt * e
        n = float(np.linalg.norm(d))
        if n > self.home_v * ctx.dt:
            d *= self.home_v * ctx.dt / n
        self.hcorr = self.hcorr + d
        m = float(np.linalg.norm(self.hcorr))
        if m > self.home_max:
            self.hcorr *= self.home_max / m

    def _goal_nom(self, ctx):
        L = self.lever
        t = L.tangent(self.theta)
        if self.phase == "settle":
            u = min(1.0, (ctx.t - self.t_phase) / max(self.settle_T, 1e-3))
            u = u * u * u * (10 - 15 * u + 6 * u * u)
            return self.c_set0 + u * (self.c_set1 - self.c_set0)
        if self.phase == "approach":
            return L.face(self.theta) - self.g * t + self.off
        return L.face(self.theta) + (self.press_in if self.phase == "lift" else 0.0) * t + self.off

    def _Rgoal(self):
        if not self.turn_with:
            return self.R0
        return _rot(self.lever.axis, self.turn_with * (self.theta - self.qs)) @ self.R0

    def _drive(self, ctx) -> None:
        from hoigenbench.skills.kin import rotvec
        from hoigenbench.skills.reach import write
        goal = self._goal(ctx)
        for _ in range(2):
            c, R = self._fk_cmd(ctx)
            dp = goal - c
            if float(np.linalg.norm(dp)) < 2e-4:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, rotvec(self._Rgoal() @ R.T), joints=self.names)
            for n, v in dq.items():
                self.qc[n] += float(np.clip(v, -self.dq_max, self.dq_max))
        write(ctx, {**self.qc, **self.hq})

    def step(self, ctx: SkillContext) -> Status:
        dt = ctx.dt
        L = self.lever
        ctx.cmd.stiff(f"{self.side}_hand", 1.3)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_press if self.touch is not None else 1.0)
        F = B.part_force(ctx, self.side, self.parts)
        self.peak = max(self.peak, F)
        q = L.q(ctx)
        sgn = L.direction
        if self.phase == "settle":
            el = ctx.t - self.t_phase
            if self.q_set1 is not None and el < self.settle_T + 0.05 and F <= self.F_touch:
                from hoigenbench.skills.reach import blend, write
                u = min(1.0, el / max(self.settle_T, 1e-3))
                u = u * u * u * (10 - 15 * u + 6 * u * u)
                self.qc = blend(self.q_set0, self.q_set1, u)
                if getattr(self, "c_set1_q", None):
                    write(ctx, blend(self.c_set0_q, self.c_set1_q, u))
                write(ctx, {**self.qc, **self.hq})
                return Status.RUNNING
            if el >= self.settle_T + 0.05 or F > self.F_touch:
                c, _ = self._fk_cmd(ctx)
                if self.home_k > 0.0:
                    c = c - self.hcorr                  # the homing correction is not part of the offset
                self.theta = q
                f0, t = L.face(q), L.tangent(q)
                self.g = float((f0 - c) @ t)
                self.off = (c - f0) - float((c - f0) @ t) * t
                self.phase, self.t_phase = "approach", ctx.t
                ctx.mark(skill=self.name, side=self.side, event="settle_touch" if F > self.F_touch else "settled",
                         gap_mm=round(1e3 * self.g, 1), lat_mm=round(1e3 * float(np.linalg.norm(self.off)), 1),
                         F=round(F, 2), err_mm=round(1e3 * float(np.linalg.norm(c - self.c_set1)), 1))
        if self.phase in ("approach", "lift"):
            # the lateral offset decays to 0 (the contact re-centres under the bar's axis) over the approach
            self.off = self.off * max(0.0, 1.0 - 3.0 * dt)
            if self.phase == "approach":
                if F > self.F_touch:
                    self.touch = ctx.t
                    self.phase = "lift"
                    self.theta = q
                    ctx.mark(skill=self.name, event="touch", gap_mm=round(1e3 * self.g, 1), F=round(F, 2),
                             q_deg=round(math.degrees(q), 2))
                else:
                    self.g -= self.v_free * dt * min(1.0, (ctx.t - self.t_phase) / self.ramp_s)
                    if self.g < -0.02:                 # 2 cm past the face with no force: the lever is not there
                        ctx.mark(skill=self.name, event="failed", reason="no contact")
                        return Status.FAILED
            if self.phase == "lift":
                if sgn * (q - self.done_q) >= 0.0:
                    self.theta = q                      # stop leading: the command back on the lever (a dev run: the
                    self.phase, self.t_phase = "hold", ctx.t   # 0.1 rad lead carried it on to its 25 deg stop)
                    ctx.mark(skill=self.name, event="done", q_deg=round(math.degrees(q), 2), F=round(F, 2),
                             peak=round(self.peak, 1), t_lift=round(ctx.t - self.touch, 2))
                elif F > self.F_max:
                    self.theta -= sgn * self.w_lift * dt
                elif F < self.F_set and sgn * (self.theta - q) < self.lead_max:
                    self.theta += sgn * self.w_lift * dt * min(1.0, (ctx.t - self.touch) / self.ramp_s)
                if self.stall_s is not None and self.phase == "lift":
                    if not hasattr(self, "q_prog") or sgn * (q - self.q_prog) > _D(0.5):
                        self.q_prog, self.t_prog = q, ctx.t
                    elif ctx.t - self.t_prog > self.stall_s:
                        ok = self.stall_ok is None or sgn * (q - self.stall_ok) >= 0.0
                        ctx.mark(skill=self.name, event="stall", q_deg=round(math.degrees(q), 2), F=round(F, 2),
                                 peak=round(self.peak, 1), ok=bool(ok))
                        if not ok:
                            ctx.mark(skill=self.name, event="failed", reason="stall")
                            return Status.FAILED
                        self.theta = q
                        self.phase, self.t_phase = "hold", ctx.t
                lim = self.q_target + sgn * self.over
                if sgn * (self.theta - lim) > 0.0:
                    ctx.mark(skill=self.name, event="failed", reason="blocked", q_deg=round(math.degrees(q), 2),
                             peak=round(self.peak, 1))
                    return Status.FAILED
        elif self.phase == "hold":
            # keep the contact where the lever was at the target, no press (a dev run: re-anchoring on the measured angle
            # with press_in each tick crept the lever on from 21 to its 25 deg stop, 10 N)
            pass
            held = ctx.t - self.t_phase
            fin = (self.until(ctx) if self.until is not None else held >= self.hold_s) or held >= self.hold_max_s
            if fin and held >= min(self.hold_s, 0.1):
                self.phase, self.t_phase = "release", ctx.t
                ctx.mark(skill=self.name, event="hold_end", q_deg=round(math.degrees(q), 2), F=round(F, 2),
                         held_s=round(held, 2))
        if self.phase == "release":
            from hoigenbench.skills.reach import blend, write
            if not hasattr(self, "q_hold"):
                self.q_hold = dict(self.qc)
                self.q_rel = self._release_posture(ctx)
            u = min(1.0, (ctx.t - self.t_phase) / self.release_T)
            u = u * u * u * (10 - 15 * u + 6 * u * u)
            self.qc = blend(self.q_hold, self.q_rel, u)
            write(ctx, {**self.qc, **self.hq})
            if u >= 1.0 and F < 0.05:
                ctx.mark(skill=self.name, event="released", q_deg=round(math.degrees(q), 2), peak=round(self.peak, 1))
                return Status.DONE
            return Status.RUNNING
        self._home(ctx, F)
        self._drive(ctx)
        return Status.RUNNING

    def _release_posture(self, ctx) -> dict:
        """The arm posture with the contact `drop` m back along -push (and `back` m along back_dir), orientation held:
        one arm-only kin.solve warm-started at the hold posture (plan-time FK only; no keep-outs: a 3-4 cm move away
        from the lever). In a dev run an ad hoc Jacobian loop here came back with a posture whose joint-space blend first
        pushed the lever on to its stop (10 N). Event 'release_plan' (the planned contact displacement)."""
        from hoigenbench.skills.kin import rotvec
        L = self.lever
        t = L.tangent(L.q(ctx))
        c, R = self._fk_cmd(ctx)
        k = ctx.kin
        W = k.wrist(self.side)
        dp = -self.drop * t + (self.back * _unit(self.back_dir) if self.back_dir is not None and self.back else 0.0)
        Rg = self._Rgoal()
        kw = {} if self.fk == "measured" else {"clavicle": False}     # the clavicles as commanded (held)
        sol = k.solve(self.side, Pose(W.p + dp, Rg), trunk=False, keep_out=None, iters=100, restarts=False, **kw)
        q_rel = dict(self.qc)
        q_rel.update({n: float(v) for n, v in sol.targets.items() if n in q_rel})
        q_keep, self.qc = self.qc, q_rel
        c1, R1 = self._fk_cmd(ctx)
        self.qc = q_keep
        ctx.mark(skill=self.name, event="release_plan", d_push_mm=round(1e3 * float((c1 - c) @ t), 1),
                 d_mm=np.round((c1 - c) * 1e3, 1).tolist(), err_mm=round(1e3 * sol.pos_err_m, 1),
                 rot_deg=round(math.degrees(float(np.linalg.norm(rotvec(R1 @ R.T)))), 1))
        return q_rel


class _PlanShape:
    """reach.Reach's hand shape for a PushPlan: its posture at every aperture, the final approach along the push."""

    def __init__(self, box):
        self.box, self.approach_dir_local = box, np.array([0.0, 0.0, 1.0])

    def at(self, a):
        return dict(self.box["p"].hand_q)


def planned_reach(side: str, lever: Lever, q_target: float, *, modes=("side", "pads", "point"), label: str = "leverlift",
                  standoff: float = 0.02, lift: float = 0.02, trunk: bool = False, reach_kw: dict | None = None,
                  approach_world=None, **plan_kw):
    """(lp, Reach skill). lp(ctx) runs plan_push once (cached; first called at the reach's start, so the search sees
    the trunk / other arm as they are then) and logs the chosen mode and the ranked table (event 'plan'); the Reach
    (library reach.Reach: over the table edge from the lap, blended submovements, per-tick IK with keep-outs) ends at
    the plan's start pose, its last `standoff` m along the push direction (for a faucet: rising toward the lever).
    Pass lp to LeverPush. Opt-in: approach_world = the final approach's WORLD direction instead of the push
    (e.g. (0, 0, -1): down onto a lever from above, so a straddling pinch's index passes outside the bar)."""
    from hoigenbench.skills.reach import Reach
    box: dict = {}

    def lp(c):
        if "p" not in box:
            p = plan_push(c, side, lever, q_target, modes=modes, trunk=trunk, **plan_kw)
            if p is None:
                raise RuntimeError(f"leverlift: no push pose for {lever.fixture}")
            box["p"] = p
            c.mark(skill=label, side=side, event="plan", mode=p.mode, ytr=p.yaw_tilt_roll, comfort=round(p.cost, 2),
                   table=p.table)
        return box["p"]

    shp = _PlanShape(box)

    def goal(c):
        p = lp(c)
        shp.approach_dir_local = (np.asarray(p.n_loc, float) if approach_world is None
                                  else p.R.T @ _unit(approach_world))
        return p.start

    kw = dict(size=0.03, trunk=trunk, standoff=standoff, lead=0.0, lift=lift)
    kw.update(reach_kw or {})
    return lp, Reach(side, goal=goal, shape=shp, **kw)


def opp_plan(ctx: SkillContext, side: str, mode: str, hq: dict, label: str = "leverlift_opp") -> PushPlan:
    """A PushPlan for the hand AS IT IS (commanded arm, posture hq) with the contact of `mode` (e.g. "index_opp"
    after a "thumb" stroke: the same straddling pinch pushes the lever back with the index). LeverPush only reads
    c_loc / n_loc / hand_q / mode from it; start / end are the current wrist pose. Call it at the push's start
    (LeverPush(plan=lambda c: opp_plan(c, ...)))."""
    from hoigenbench.skills.kin import ARM
    from hoigenbench.skills.reach import commanded
    c_loc, n_loc, _ = contact_frame(ctx, side, mode, hq)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded({**commanded(ctx, [f"{side}_{j}" for j in ARM]), **hq})
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    k.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill=label, side=side, event="plan", mode=mode)
    return PushPlan(mode, dict(hq), W.R.copy(), c_loc, n_loc, Pose(W.p.copy(), W.R.copy()), Pose(W.p.copy(), W.R.copy()))
