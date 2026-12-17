"""knobturn: a horizontal (cooktop) knob turned by a skirt pinch with regrips (2026-11-21).

Plan-local, opt-in (NOT the core library). Reads only info constants, obs and ctx.kin (no simulator state, no hooks,
no welds): the knob is turned by the pads' contact friction alone.

    from _lib import knobturn as KT
    ctx.kin.solve_defaults["rhythm"] = True
    kt = KT.KnobTurn("R", "knob", q_goal_deg=2.0)            # one skill: reach, pinch, turn, regrip ... release
    Plan(Step("knob", kt, lane="R"), Step("home", FH.JointHome("R"), lane="R", after="knob", overlap_s=0.2))

How a person does it, and what the skill does:
  * Grip: the thumb pad against the index (+ middle) pads across the knob's round skirt, from above (pickplace.PinchShape:
    pad-opposed, thumb MCP / IP <= 0.5 rad), the pads `depth` below the skirt's top. A round skirt can be taken at any
    hand heading phi (the pinch axis's azimuth), so after a turn the hand can let go, turn back and take it again
    (a fin pinch cannot: the fin repeats every 180 deg, so the hand would have to flip over to regrip).
  * Turn: the wrist pose is rotated about the knob's axis (the hand rotates with the knob: forearm supination for a
    clockwise turn of the right hand, plus whatever shoulder / wrist motion the IK spreads it over), the pads holding a
    force goal by a loop on the commanded aperture (the torque comes only from the pads' friction on the skirt).
  * Regrip: release (the pads open), the hand rises a little, turns back to the stroke's start heading in the air and
    comes down on the skirt again, closing as it arrives: one blended joint path (overlapped minimum-jerk segments,
    no stop at the knots); repeated until the measured knob angle (obs extra <knob>_q) is at q_goal.
  * Plan time: every wrist pose comes from the scene constants (pivot, skirt radius / height) and IK on ctx.kin
    (warm-started chains along phi, the scapulohumeral rhythm when the plan sets solve_defaults["rhythm"]). The
    stroke's heading range [phi_end, phi_start] is chosen by a scan over phi and the approach tilt beta: the widest
    contiguous run of headings whose IK is clean (position / orientation error, keep-outs, joint margins).

Numbers are chosen (dev runs); each is documented where it is defined.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import TRUNK, Pose
from hoigenbench.skills.reach import ArmDriver, commanded, hand_forces, write

from . import finehand as FH
from . import pickplace as PP

UP = np.array([0.0, 0.0, 1.0])
_FKEY = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}


# ---- geometry ------------------------------------------------------------------------------------------------------
def knob_geo(ctx, name: str) -> dict:
    """The knob's pivot (bottom centre of the skirt, world), axis, skirt radius / top, fin and the q signal name."""
    k = ctx.info["constants"]["objects"][name]
    j, p = k["joint"], k.get("params", {})
    piv = np.asarray(j["pivot_world"], float)
    ax = FH.unit(j["axis_world"])
    hs = float(p.get("skirt_height", 0.025))
    return {"name": name, "pivot": piv, "axis": ax, "r": float(k.get("radius", p.get("radius", 0.0254))),
            "skirt_top": piv + hs * ax, "fin_h": float(p.get("fin_height", 0.012)), "q_key": f"{name}_q",
            "range": tuple(j["range"])}


def knob_q(ctx, name: str) -> float:
    return float(ctx.obs["extra"][f"{name}_q"])


def box_of(ctx, name: str, margin: float = 0.0):
    """World axis-aligned box (centre, half) round an object's published local aabb at its current pose."""
    o = ctx.scene.obj(name)
    lo, hi = (np.asarray(v, float) for v in ctx.info["constants"]["objects"][name]["aabb"])
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    pts = np.array([p + R @ np.array([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return 0.5 * (pts.min(0) + pts.max(0)), 0.5 * (pts.max(0) - pts.min(0)) + margin


def knob_keep_outs(ctx, side, name, panel_margin=0.004, finger_margin=0.004, extra_boxes=(), as_box=()):
    """Table, body, other arm, the scene's objects (the knob itself exempt: it is gripped) and the knob's mount panel
    (a box: the palm / forearm keep panel_margin off it; the fingertips may come down to it, finger_margin: the rubric
    allows the hand on the knob's pad) as IK keep-outs."""
    from hoigenbench.skills.kin import KeepOut
    ko = ctx.kin.default_keep_outs(ctx.scene, side, grasp=name, cross_body=True, exclude=tuple(as_box) or None)
    for nm in as_box:            # a long object lying flat (burner_stir's spoon) as its box, not the default
        c, h = box_of(ctx, nm)   # capsule along +z with its widest radius (which covered the knob 17 cm away)
        ko.append(KeepOut("box", (c, h), ("forearm", "hand", "fingers"), 0.010, nm))
    k = ctx.info["constants"]["objects"][name]
    bw = (k.get("mount") or {}).get("box_world")
    if bw:
        box = (np.asarray(bw["centre"], float), np.asarray(bw["half"], float))
        ko.append(KeepOut("box", box, ("forearm", "hand"), panel_margin, f"{name}_panel"))
        ko.append(KeepOut("box", box, ("fingers",), finger_margin, f"{name}_panel_fingers"))
    for c, h, groups, margin, nm in extra_boxes:
        ko.append(KeepOut("box", (np.asarray(c, float), np.asarray(h, float)), tuple(groups), margin, nm))
    return ko


def pinch_axes(phi: float, beta: float):
    """u = the pinch axis (thumb pad -> finger pads, horizontal at azimuth phi), a = the approach (the way the hand
    points onto the knob: straight down for beta = 0, tilted by beta toward v = up x u)."""
    u = np.array([math.cos(phi), math.sin(phi), 0.0])
    v = np.cross(UP, u)
    a = -math.cos(beta) * UP + math.sin(beta) * v
    return u, a


class SkirtGrip:
    """The pad pinch across the skirt: hand postures per aperture (pickplace.PinchShape, `fingers` long fingers opposing
    the thumb, the others tucked) and the wrist pose for a pinch centre, heading phi and tilt beta."""

    def __init__(self, ctx, side: str, fingers: int = 2):
        self.side, self.fingers = side, int(fingers)
        self.shape = PP.PinchShape.of(ctx, side)

    def q(self, w: float) -> dict:
        return self.shape.q(w, self.fingers)

    def wrist(self, c, phi: float, beta: float, w: float) -> Pose:
        u, a = pinch_axes(phi, beta)
        return PP._wrist_pose(self.shape, w, np.asarray(c, float), u, a)


def _arm_names(ctx, side):
    return FH.arm_names(ctx.info, side)


def _ik(ctx, side, pose, hand_q, ko, seed=None, restarts=False, iters=80, trunk=False, **kw):
    """One plan-time solve; returns (arm + trunk q, sol, bad). The trunk joints are always in q: solved when
    trunk=True, else held at the seed's (or the current command's) values. Joints a trunk_mode-auto solve did not
    move are filled from the private model as it was just before the solve (claw.py's held-joint fix)."""
    names = list(TRUNK) + _arm_names(ctx, side)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    if seed:
        k.set_commanded(seed)
    before = k.get(names)
    sol = FH.solve(ctx, side, pose, hand_q, ko, seed=seed, iters=iters, restarts=restarts, w_center=3e-3, trunk=trunk, **kw)
    q = {n: float(sol.targets[n]) if n in sol.targets else float(before[n]) for n in names}
    if not trunk:
        q.update({n: float(before[n]) for n in TRUNK})
    bad = (sol.pos_err_true_m > 0.006 or math.degrees(sol.rot_err_true_rad) > 6.0
           or sol.keepout_violation_m > 0.002 or sol.penetration_m > 0.0)
    return q, sol, bad


def chain_phi(ctx, side, grip, c, phis, beta, w, ko, seed=None):
    """Warm-started IK along headings phis (rad) at tilt beta: [(arm q, sol, bad)]."""
    out, q = [], seed
    for i, ph in enumerate(phis):
        P = grip.wrist(c, ph, beta, w)
        q, sol, bad = _ik(ctx, side, P, grip.q(w), ko, seed=q, restarts=(q is None), iters=150 if q is None else 60)
        out.append((dict(q), sol, bad))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return out


def scan(ctx, side, grip, c, w, betas_deg, phis_deg, ko, phi_seed_deg=None):
    """IK over a heading x tilt grid: {beta_deg: [(phi_deg, bad, pos_mm, rot_deg, min_margin_deg)]}; each beta's chain
    starts at phi_seed_deg (restarts) and runs both ways."""
    res = {}
    phis_deg = list(phis_deg)
    i0 = int(np.argmin([abs(p - (phi_seed_deg if phi_seed_deg is not None else phis_deg[len(phis_deg) // 2]))
                        for p in phis_deg]))
    for b in betas_deg:
        up = chain_phi(ctx, side, grip, c, [math.radians(p) for p in phis_deg[i0:]], math.radians(b), w, ko)
        dn = chain_phi(ctx, side, grip, c, [math.radians(p) for p in phis_deg[i0::-1]], math.radians(b), w, ko,
                       seed=up[0][0])
        rows = {}
        for ph, (q, sol, bad) in list(zip(phis_deg[i0:], up)) + list(zip(phis_deg[i0::-1], dn)):
            mm = min(sol.margins.values()) if sol.margins else float("nan")
            rows[ph] = (ph, bad, round(sol.pos_err_true_m * 1e3, 1), round(math.degrees(sol.rot_err_true_rad), 1),
                        round(mm, 1), q)
        res[b] = [rows[p] for p in phis_deg]
    return res


def best_run(rows, min_margin_deg=4.0):
    """The longest contiguous run of clean headings in one scan row: (phi_lo_deg, phi_hi_deg, score)."""
    best, cur = None, []
    for r in rows + [None]:
        ok = r is not None and not r[1] and r[4] >= min_margin_deg
        if ok:
            cur.append(r)
            continue
        if cur:
            span = cur[-1][0] - cur[0][0]
            score = span + 0.5 * float(np.mean([x[4] for x in cur]))
            if best is None or score > best[2]:
                best = (cur[0][0], cur[-1][0], score)
        cur = []
    return best


# ---- the turning skill ---------------------------------------------------------------------------------------------
def _spline(names, knots, timing):
    """Overlapped minimum-jerk segments through joint knots (pickplace.PinchPickPlace._spline): timing = [(t0, T)] per
    segment; f(t) -> {joint: rad}; f.T = the end time. No stop at an inner knot when the segments overlap."""
    Y = np.array([[k[n] for n in names] for k in knots])
    D = np.diff(Y, axis=0)

    def f(t):
        y = Y[0].copy()
        for d, (t0, T) in zip(D, timing):
            y = y + d * M.minjerk(float(np.clip((t - t0) / T, 0.0, 1.0)))
        return dict(zip(names, (float(v) for v in y)))
    f.T = max(t0 + T for t0, T in timing)
    return f


def pad_forces(ctx, side, obj):
    """(thumb N, long-finger N, number of long fingers > 0.5 N) of the hand's links on obj this tick."""
    S = FH.SIDE_NAME[side] + "Hand"
    hf = hand_forces(ctx, side, obj)
    th = sum(v for k, v in hf.items() if k.startswith(S + "Thumb"))
    per = [sum(v for k, v in hf.items() if k.startswith(S + _FKEY[f])) for f in ("index", "middle", "ring", "little")]
    return float(th), float(sum(per)), int(sum(p > 0.5 for p in per))


class KnobTurn(Skill):
    """Reach -> [pinch the skirt -> turn with the knob -> release -> turn back in the air] x n -> release -> retreat.

    side, knob      the hand and the knob's scene name (a `knob` fixture on a horizontal panel: axis up).
    q_goal_deg      the knob angle to reach (obs extra <knob>_q); direction = sign(q_goal - q_now): a decreasing q is
                    clockwise seen from above (the knob's +q is counter-clockwise about its up axis).
    stroke_deg      the hand's largest heading change per grip (the scan may make it smaller).
    phi_start_deg / beta_deg   fix the stroke's start heading / the approach tilt (None: from the scan).
    depth           m, the pads' height below the skirt's top.
    F_goal          N, the pad force goal (min of thumb and fingers) while turning: friction torque ~ 2 mu F r
                    (mu ~ 0.8-1 skin on plastic, r 25 mm: 5 N gives ~0.2-0.25 N m against the knob's 0.15 N m running
                    torque; F_goal_end in the OFF detent, which adds 0.15 N m).
    w_extra         m added to the skirt's diameter for the free aperture (the pads are ~6 mm thick: first contact comes
                    at a commanded aperture of about the diameter + 12 mm).
    lift            m the hand rises off the skirt between strokes.
    """
    name = "knob_turn"

    def __init__(self, side: str, knob: str, q_goal_deg: float = 2.0, *, stroke_deg: float = 70.0,
                 phi_start_deg: float | None = None, beta_deg: float | None = None, betas_deg=(30, 45, 60),
                 depth: float = 0.010, fingers: int = 1, finger_margin: float = 0.004, F_goal: float = 6.0, F_goal_end: float = 9.0,
                 F_touch: float = 0.4, w_open_extra: float = 0.030, w_contact_extra: float = 0.012,
                 k_grip: float = 2.5e-3, v_close: float = 0.04, squeeze_max: float = 0.02, lift: float = 0.015,
                 omega_deg_s: float = 80.0, T_reach: float | None = None, T_return: float = 0.75,
                 retreat: float = 0.05, max_strokes: int = 8, stiff_arm: float = 1.4, hold_s: float = 0.15,
                 overshoot_deg: float = 6.0, seeds_deg=(45, 60, 75), max_err: float = 0.008,
                 trunk_limit=None, trace: bool = False, k_centre: float = 4.0, v_centre: float = 0.03,
                 centre_max: float = 0.025, F_cap: float = 15.0, lead_deg: float = 12.0, timeout_s: float = 30.0,
                 k_bal: float = 0.25, close_gate: float = 0.004, stiff_hand: float = 1.5, via_fx: float = 1.0,
                 via_dz: float = 0.03, retreat_back: float = 0.08, ko_as_box=(), trim_deg=(0.0, 0.0),
                 z_centre: bool = True):
        self.side, self.knob, self.q_goal = side, knob, math.radians(q_goal_deg)
        self.stroke = math.radians(stroke_deg)
        self.phi_start_deg, self.beta_deg, self.betas_deg = phi_start_deg, beta_deg, tuple(betas_deg)
        self.finger_margin = finger_margin
        self.depth, self.fingers, self.F_goal, self.F_goal_end, self.F_touch = depth, fingers, F_goal, F_goal_end, F_touch
        self.w_open_extra, self.w_contact_extra = w_open_extra, w_contact_extra
        self.k_grip, self.v_close, self.squeeze_max, self.lift = k_grip, v_close, squeeze_max, lift
        self.omega = math.radians(omega_deg_s)
        self.T_reach, self.T_return, self.retreat = T_reach, T_return, retreat
        self.max_strokes, self.stiff_arm, self.hold_s = max_strokes, stiff_arm, hold_s
        self.overshoot = math.radians(overshoot_deg)
        self.seeds_deg, self.max_err, self.trace = tuple(seeds_deg), float(max_err), trace
        self.k_centre, self.v_centre, self.centre_max, self.F_cap = k_centre, v_centre, centre_max, F_cap
        self.k_bal, self.close_gate, self.stiff_hand = k_bal, close_gate, stiff_hand
        self.via_fx, self.via_dz, self.retreat_back = via_fx, via_dz, retreat_back
        self.ko_as_box, self.trim_deg = tuple(ko_as_box), tuple(trim_deg)
        self.z_centre = z_centre   # vertical centring before the touch only (the measured pad pinch sits
        # 15-30 mm over the planned one: PinchShape's frame averages the index AND middle pads, fingers=1 tucks the middle)
        self.delta = np.zeros(3)
        self.lead = math.radians(lead_deg)
        self.trunk_limit = trunk_limit or {"flex": 15, "rot": 10, "lat": 5}
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.timeout_s = timeout_s
        self.t_expected_end = None

    # -- plan time ------------------------------------------------------------------------------------------------
    def _plan(self, ctx):
        """Lean once, turn with the arm: for each tilt beta and seed heading, one solve WITH the trunk (a forward lean
        within trunk_limit, rhythm per solve_defaults) fixes the trunk; arm-only chains from it along phi (both ways)
        give the clean run of headings (pos <= max_err, no keep-out intrusion, margins >= 3 deg). The longest run wins
        (ties: the smaller lean); the stroke is that run (<= stroke_deg), started at its pronated end for a
        clockwise turn."""
        s = self.side
        self.geo = g = knob_geo(ctx, self.knob)
        self.grip = SkirtGrip(ctx, s, self.fingers)
        self.D = 2.0 * g["r"]
        self.w_grip = self.D + self.w_contact_extra
        self.w_open = self.D + self.w_open_extra
        self.c = g["skirt_top"] - self.depth * g["axis"]
        self.ko = knob_keep_outs(ctx, s, self.knob, finger_margin=self.finger_margin, as_box=self.ko_as_box)
        self.dirn = -1.0 if self.q_goal < knob_q(ctx, self.knob) else 1.0     # -1: clockwise from above
        betas = (self.beta_deg,) if self.beta_deg is not None else self.betas_deg
        tkw = dict(trunk=True, trunk_mode="always", trunk_limit_deg=dict(self.trunk_limit))
        grid = list(range(-40, 191, 10))
        best, table = None, []
        for b in betas:
            br = math.radians(b)
            for ps in self.seeds_deg:
                P = self.grip.wrist(self.c, math.radians(ps), br, self.w_grip)
                q0, sol0, bad0 = _ik(ctx, s, P, self.grip.q(self.w_grip), self.ko, restarts=True, iters=200, **tkw)
                if bad0:
                    table.append((b, ps, None))
                    continue
                i0 = grid.index(min(grid, key=lambda x: abs(x - ps)))
                ok = {}
                for seq in (grid[i0:], grid[i0::-1]):
                    q = dict(q0)
                    for ph in seq:
                        q, so, bd = _ik(ctx, s, self.grip.wrist(self.c, math.radians(ph), br, self.w_grip),
                                        self.grip.q(self.w_grip), self.ko, seed=q, iters=60)
                        good = (so.pos_err_true_m <= self.max_err and so.keepout_violation_m <= 0.002
                                and so.penetration_m <= 0.0 and min(so.margins.values()) >= 2.0)
                        ok[ph] = good
                        if not good:
                            break
                run = [ph for ph in grid if ok.get(ph)]
                lean = sum(abs(math.degrees(q0[k])) for k in TRUNK if k.endswith("flex"))
                span = (max(run) - min(run)) if run else -1
                table.append((b, ps, (min(run), max(run)) if run else None, round(lean, 1)))
                key = (span, -lean)
                if run and (best is None or key > best[0]):
                    best = (key, b, ps, min(run), max(run), q0)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        if best is None:
            raise RuntimeError(f"knobturn: no reachable heading run {table}")
        _, b, ps, lo, hi, q0 = best
        self.beta = math.radians(b)
        lo, hi = math.radians(lo + self.trim_deg[0]), math.radians(hi - self.trim_deg[1])   # trim the run's
        span = min(self.stroke, hi - lo)          # ends (burner_stir: at phi 30 the arm was straight, pads 35 mm high)
        if self.phi_start_deg is not None:
            ph0 = math.radians(self.phi_start_deg)
        else:                                    # clockwise turn (-1): start at the high (pronated) end of the run
            ph0 = hi if self.dirn < 0 else lo
        self.phi0, self.phi1 = ph0, ph0 + self.dirn * span
        self.trunk_q = {k: q0[k] for k in TRUNK}
        ctx.mark(skill=self.name, event="scan", beta=b, seed=ps, run=[round(math.degrees(lo)), round(math.degrees(hi))],
                 phi0=round(math.degrees(self.phi0), 1), phi1=round(math.degrees(self.phi1), 1),
                 lean_deg={k: round(math.degrees(v), 1) for k, v in self.trunk_q.items() if abs(v) > 0.01},
                 table=table)
        # dense arm-only chains along the stroke at the grip (closed) and the lifted (open) pose, from the leaning seed
        n = max(2, int(math.ceil(abs(self.phi1 - self.phi0) / math.radians(5.0)))) + 1
        self.phis = np.linspace(self.phi0, self.phi1, n)
        cg = chain_phi(ctx, s, self.grip, self.c, self.phis, self.beta, self.w_grip, self.ko, seed=q0)
        cl = chain_phi(ctx, s, self.grip, self.c + self.lift * g["axis"], self.phis, self.beta, self.w_open, self.ko,
                       seed=cg[0][0])
        self.Qg = [q for q, _, _ in cg]
        self.Ql = [q for q, _, _ in cl]
        self.names = list(self.Qg[0])
        errs = [round(sol.pos_err_true_m * 1e3, 1) for _, sol, _ in cg]
        ctx.mark(skill=self.name, event="chain", n=n, grip_err_mm=errs, bad=int(sum(b for _, _, b in cg)),
                 lift_bad=int(sum(b for _, _, b in cl)))

    def _q_at(self, Q, phi):
        """Arm posture at heading phi (linear in the dense chain, clipped to the stroke)."""
        x = (phi - self.phi0) / (self.phi1 - self.phi0) * (len(self.phis) - 1)
        x = float(np.clip(x, 0.0, len(self.phis) - 1))
        i = min(int(x), len(self.phis) - 2)
        f = x - i
        return {n: (1 - f) * Q[i][n] + f * Q[i + 1][n] for n in self.names}

    # -- run time -------------------------------------------------------------------------------------------------
    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        self._plan(ctx)
        s = self.side
        q_now = commanded(ctx, self.names)
        self.h_start = commanded(ctx, list(self.grip.q(self.w_open)))
        # the reach: up behind the table's near edge if the hand starts under the table, over the knob, down onto it
        ctx.kin.sync(ctx.obs["mj_qpos"])
        W0 = ctx.kin.wrist(s)
        Wl = self.grip.wrist(self.c + (self.lift + 0.04) * self.geo["axis"], self.phi0, self.beta, self.w_open)
        knots = [q_now]
        dist = float(np.linalg.norm(Wl.p - W0.p))
        tz = float(ctx.scene.table_z)
        if W0.p[2] < tz + 0.03:
            from hoigenbench.skills.motion import _exp, _rotvec
            from hoigenbench.skills.reach import Reach
            edge = float(Reach._edge_y(ctx))
            # via_fx 1.0 (was 0.4) + via_dz: the hand rises in front of the knob, not diagonally across the
            # table (a dev run: the index hit the pan's handle end at 0.87 s, costing the safe-order item M7)
            pv = np.array([W0.p[0] + self.via_fx * (Wl.p[0] - W0.p[0]), min(W0.p[1], edge - 0.10),
                           max(tz + 0.10, Wl.p[2]) + self.via_dz])
            Wv = Pose(pv, _exp(0.5 * _rotvec(Wl.R @ W0.R.T)) @ W0.R)
            qv, solv, badv = _ik(ctx, s, Wv, self.grip.q(self.w_open), self.ko, seed=self.Ql[0], restarts=True,
                                 iters=150)
            knots.append(qv)
        qh, solh, badh = _ik(ctx, s, Wl, self.grip.q(self.w_open), self.ko, seed=self.Ql[0], iters=100)
        knots += [qh, self.Ql[0], self.Qg[0]]
        T = self.T_reach or max(1.3, 0.8 + 1.6 * dist)
        nseg = len(knots) - 1
        Ts = [T * 0.55] * (nseg - 2) + [0.45, 0.40] if nseg >= 2 else [T]
        timing, t0 = [], 0.0
        for i, Ti in enumerate(Ts):
            timing.append((t0, Ti))
            t0 += 0.6 * Ti
        self.spl = _spline(self.names, knots, timing)
        self.phase, self.t0, self.n_stroke = "reach", ctx.t, 0
        self.ap = np.array([self.w_open, self.w_open])
        self.touched, self.t_ok = False, None
        self.touch_d = [False, False]
        self.marks = []
        self.t_expected_end = ctx.t + self.spl.T + 3.0 * (self.T_return + 1.2)
        ctx.mark(skill=self.name, event="plan", T_reach=round(self.spl.T, 2), q0_deg=round(math.degrees(knob_q(ctx, self.knob)), 1),
                 goal_deg=round(math.degrees(self.q_goal), 1), via=len(knots) - 4, reach_bad=int(badh))

    def _arm(self, ctx, q):
        """Arm targets = the planned posture + the centring offset (a world translation of the wrist, by one damped
        Jacobian step at the planned posture: kin.jacobian_step)."""
        q = dict(q)
        if float(np.linalg.norm(self.delta)) > 1e-5:
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(q)
            for n, v in k.jacobian_step(self.side, self.delta).items():
                q[n] = q.get(n, k.get([n])[n]) + v
            k.sync(ctx.obs["mj_qpos"])
        write(ctx, q)
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_arm)

    def pinch_centre(self, ctx):
        """The MEASURED pinch centre: midway between the thumb pad and the mean opposing finger pad (private model
        synced to obs)."""
        k, S = ctx.kin, FH.SIDE_NAME[self.side] + "Hand"
        k.sync(ctx.obs["mj_qpos"])
        fs = ("Index4_pad", "Middle4_pad", "Ring4_pad", "Pinky4_pad")[:max(1, self.fingers)]
        F = np.mean([k.body_pose(S + b).p for b in fs], axis=0)
        return 0.5 * (np.asarray(k.body_pose(S + "Thumb3_pad").p, float) + F)

    def _centre(self, ctx):
        """Closed loop on the measured pinch centre: the offset grows toward the skirt's axis point self.c (gain
        k_centre 1/s, at most v_centre m/s and centre_max m), so arm sag and IK residuals do not push one pad into the
        skirt while the other misses it (a person looks and corrects)."""
        e = self.c - self.pinch_centre(ctx)
        if float(np.linalg.norm(e[:2])) > 0.04:
            return
        if self.touched or not self.z_centre:
            e[2] = 0.0      # never vertically once touched: a pad resting on the skirt edge drove the hand down
        if self.touched:
            # gripped: the pads' midpoint is on the skirt whatever the wrist does, so centre by the closure's balance
            # instead. A thumb that is MORE open than the fingers (ap[0] > ap[1]) touches sooner: the knob sits
            # toward the thumb, i.e. the hand is displaced toward the fingers by (ap0 - ap1) / 4; move it back along
            # -u (thumb -> fingers). An earlier +0.5 had the wrong sign (the hand drifted 19 mm toward the fingers, thumb 20 N).
            k, S = ctx.kin, FH.SIDE_NAME[self.side] + "Hand"
            T = np.asarray(k.body_pose(S + "Thumb3_pad").p, float)
            Fp = np.asarray(k.body_pose(S + "Index4_pad").p, float)
            uw = Fp - T
            uw[2] = 0.0
            uw /= max(float(np.linalg.norm(uw)), 1e-9)
            e[:2] = (-self.k_bal * (self.ap[0] - self.ap[1]) * uw)[:2]
        d = self.k_centre * ctx.dt * e
        n = float(np.linalg.norm(d))
        if n > self.v_centre * ctx.dt:
            d *= self.v_centre * ctx.dt / n
        self.delta = self.delta + d
        m = float(np.linalg.norm(self.delta))
        if m > self.centre_max:
            self.delta *= self.centre_max / m

    def _pads_high(self, ctx) -> bool:
        """True while the thumb pad or the opposing finger pad (measured: private model synced to obs) is above the
        skirt's top minus close_gate (m)."""
        k, S = ctx.kin, FH.SIDE_NAME[self.side] + "Hand"
        k.sync(ctx.obs["mj_qpos"])
        zt = float(self.geo["skirt_top"][2]) - self.close_gate
        return any(float(k.body_pose(S + b).p[2]) > zt for b in ("Thumb3_pad", "Index4_pad"))

    def _hand(self, ctx, w):
        """Hand targets for apertures w = [thumb's, fingers'] (each digit set from the pinch posture at its own
        aperture: the thumb and the opposing fingers close independently)."""
        w = np.broadcast_to(np.asarray(w, float), (2,))
        q = self.grip.q(float(w[1]))
        qt = self.grip.q(float(w[0]))
        q.update({n: v for n, v in qt.items() if "_thumb_" in n})
        write(ctx, q)
        ctx.cmd.stiff(f"{self.side}_hand", self.stiff_hand if self.touched else 1.0)

    def _grip_loop(self, ctx, F_goal):
        """Per-digit force loops: the thumb and the opposing fingers each close at v_close until they touch, then
        their aperture moves at k_grip x (F_goal - own force) (opening above it), so an off-centre hand does not
        drive one pad hard into the skirt while the other still searches (the arm yields, the forces balance)."""
        th, fi, n = pad_forces(ctx, self.side, self.knob)
        F = np.array([th, fi])
        lo, hi = self.D - self.squeeze_max, self.w_open
        for i in (0, 1):
            if not self.touch_d[i]:
                if F[i] > self.F_touch:
                    self.touch_d[i] = True
                else:
                    self.ap[i] = max(lo, self.ap[i] - 0.5 * self.v_close * ctx.dt)
            if self.touch_d[i]:
                if F[i] < self.F_touch:                    # lost it: close at the seek speed again
                    d = 0.5 * self.v_close * ctx.dt
                else:
                    d = float(np.clip(self.k_grip * (F_goal - F[i]), -0.04, 0.04)) * ctx.dt
                self.ap[i] = float(np.clip(self.ap[i] - d, lo, hi))
        if not self.touched and all(self.touch_d):
            self.touched = True
            ctx.mark(skill=self.name, event="touch", stroke=self.n_stroke, ap=np.round(self.ap, 4).tolist(),
                     thumb=round(th, 2), fingers=round(fi, 2))
        self._hand(ctx, self.ap)
        return th, fi, n

    def _start_turn(self, ctx):
        q = knob_q(ctx, self.knob)
        rem = (self.q_goal - q) * self.dirn                 # > 0: still to go
        span = min(abs(self.phi1 - self.phi0), rem + self.overshoot)
        self.phi_end = self.phi0 + self.dirn * span
        self.T_turn = max(0.45, span / self.omega)
        self.final = rem + 1e-9 <= abs(self.phi1 - self.phi0) - self.overshoot or rem <= span
        self.phase, self.t0 = "turn", ctx.t
        self.q_knob0 = q
        ctx.mark(skill=self.name, event="turn", stroke=self.n_stroke, knob_deg=round(math.degrees(q), 1),
                 span_deg=round(math.degrees(span), 1), T=round(self.T_turn, 2))

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        t = ctx.t - self.t0
        q = knob_q(ctx, self.knob)
        if not (self.phase == "release" and self.final):
            self.t_expected_end = ctx.t + 5.0               # the next step's overlap waits for the final release
        if self.phase in ("turn", "hold") or (self.phase in ("reach", "return") and t >= 0.8 * self.spl.T):
            self._centre(ctx)
        reached = (self.q_goal - q) * self.dirn <= 0.0
        if self.phase in ("reach", "return"):
            self._arm(ctx, self.spl(t))
            u = t / self.spl.T
            if not self.touched and (u < 0.80 or (self._pads_high(ctx) and t < self.spl.T + 0.6)):   # open on the way (fully open by ~70 %);
                # and until both pads are below the skirt's top (closing during the descent put the pads on
                # the skirt's top edge, the hand then climbed onto the fin and lost the knob mid-stroke)
                a = M.minjerk(min(1.0, t / (0.7 * self.spl.T))) if self.phase == "reach" else 1.0
                self.ap = np.array([self.w_open, self.w_open])
                if self.phase == "reach":
                    w = {n: self.h_start[n] + a * (v - self.h_start[n]) for n, v in self.grip.q(self.w_open).items()}
                    write(ctx, w)
                else:
                    self._hand(ctx, self.ap)
            else:                                           # close as the hand arrives
                th, fi, n = self._grip_loop(ctx, self.F_goal)
                if self.trace and int(round(t / ctx.dt)) % 6 == 0:
                    ctx.mark(skill=self.name, event="cl", th=round(th, 1), fi=round(fi, 1), ap=np.round(self.ap, 4).tolist(),
                             d_mm=np.round(self.delta * 1e3, 1).tolist(), e_mm=np.round((self.c - self.pinch_centre(ctx)) * 1e3, 1).tolist())
                if t >= self.spl.T and self.touched and min(th, fi) >= 0.6 * self.F_goal:
                    self._start_turn(ctx)
                elif t >= self.spl.T + 1.5:
                    ctx.mark(skill=self.name, event="no_grip", thumb=round(th, 2), fingers=round(fi, 2))
                    return Status.FAILED
        elif self.phase == "turn":
            u = M.minjerk(min(1.0, t / self.T_turn))
            turned = (q - self.q_knob0) * self.dirn                    # > 0: the knob has followed this far
            ext = min(u * abs(self.phi_end - self.phi0), max(turned, 0.0) + self.lead)
            if ext < u * abs(self.phi_end - self.phi0) - 1e-6:          # the knob lags: the hand waits for it
                self.t0 += ctx.dt * 0.7
            phi = self.phi0 + self.dirn * ext
            self._arm(ctx, self._q_at(self.Qg, phi))
            near = abs(q) < math.radians(25.0)
            th, fi, n = self._grip_loop(ctx, self.F_goal_end if near else self.F_goal)
            if self.trace and int(round(t / ctx.dt)) % 6 == 0:
                e = (self.c - self.pinch_centre(ctx)) * 1e3
                k = ctx.kin
                wm = k.wrist(self.side).p.copy()
                k.set_commanded(commanded(ctx, self.names)); wc = k.wrist(self.side).p.copy(); k.sync(ctx.obs["mj_qpos"])
                ctx.mark(skill=self.name, event="tr", u=round(u, 2), knob=round(math.degrees(q), 1),
                         e_mm=np.round(e, 1).tolist(), lag_mm=np.round((wc - wm) * 1e3, 1).tolist(),
                         hand=round(math.degrees(phi - self.phi0), 1), th=round(th, 1), fi=round(fi, 1), ap=np.round(self.ap, 4).tolist())
            if reached or u >= 1.0:
                self.n_stroke += 1
                ctx.mark(skill=self.name, event="stroke_end", stroke=self.n_stroke, knob_deg=round(math.degrees(q), 2),
                         turned_deg=round(math.degrees(q - self.q_knob0), 1), hand_deg=round(math.degrees(phi - self.phi0), 1),
                         thumb=round(th, 2), fingers=round(fi, 2))
                self.phi_stop = phi
                self.phase, self.t0 = "hold", ctx.t
        elif self.phase == "hold":
            th, fi, n = self._grip_loop(ctx, self.F_goal_end)
            if t >= (self.hold_s if reached else 0.0):
                self._release_plan(ctx, final=reached or self.n_stroke >= self.max_strokes)
        elif self.phase == "release":
            self._arm(ctx, self.spl(t))
            ua = M.minjerk(min(1.0, t / 0.30))
            self.ap = self.ap_rel + ua * (self.w_open - self.ap_rel)
            self._hand(ctx, self.ap)
            if t >= self.spl.T:
                if self.final:
                    ctx.mark(skill=self.name, event="done", knob_deg=round(math.degrees(q), 2), strokes=self.n_stroke)
                    return Status.DONE
                self.phase, self.t0 = "return", ctx.t
                self.touched = False
                self.touch_d = [False, False]
                self.spl = self.spl_ret
        return Status.RUNNING

    def _release_plan(self, ctx, final: bool):
        """Open the pads while the hand rises; the next stroke's return (back to phi0 in the air, down onto the skirt)
        follows on from it without a stop."""
        self.final = final
        self.ap_rel = np.array(self.ap, float)
        q_stop = self._q_at(self.Qg, self.phi_stop)
        q_lift = self._q_at(self.Ql, self.phi_stop)
        if final:
            Wr = self.grip.wrist(self.c + (self.lift + self.retreat) * self.geo["axis"], self.phi_stop, self.beta,
                                 self.w_open)
            Wr = Pose(Wr.p + np.array([0.0, -self.retreat_back, 0.0]), Wr.R)   # up AND back toward the body
            # (JointHome from straight above the knob swept the index into the knob pad and turned the knob to 25 deg)
            qr, _, _ = _ik(ctx, self.side, Wr, self.grip.q(self.w_open), self.ko, seed=q_lift, iters=100)
            self.spl = _spline(self.names, [q_stop, q_lift, qr], [(0.15, 0.35), (0.35, 0.7)])
        else:
            phm = 0.5 * (self.phi_stop + self.phi0)
            q_mid = self._q_at(self.Ql, phm)
            for n in self.names:                              # a little higher in the middle of the way back
                q_mid[n] = q_mid[n]
            self.spl = _spline(self.names, [q_stop, q_lift], [(0.12, 0.30)])
            self.spl_ret = _spline(self.names, [q_lift, q_mid, self.Ql[0], self.Qg[0]],
                                   [(0.0, 0.5 * self.T_return), (0.3 * self.T_return, 0.5 * self.T_return),
                                    (0.65 * self.T_return, 0.40)])
            self.spl_ret_T = self.spl_ret.T
            self.spl.T = 0.32                               # hand over to the return when the pads are mostly open
        self.phase, self.t0 = "release", ctx.t
        if final:
            self.t_expected_end = ctx.t + self.spl.T
        ctx.mark(skill=self.name, event="release", final=bool(final), knob_deg=round(math.degrees(knob_q(ctx, self.knob)), 2))
