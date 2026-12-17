"""Turning things about an axis with a pinch: strokes with regrasp, counter-twist by the other hand, thread seating.

    TwistStrokes(side, obj, axis_fn, shape, direction=+1, n_strokes=3, mate="bottle")
        One stroke = come down the axis to the stroke's start azimuth (hand open) -> pinch (TripodPinch, contact
        gated) -> rotate the wrist about the object's axis with the pads rolling in the same sense (grasping's
        tripod roll adds ~20 deg of object turn per stroke) -> unload, open radially, hold still until the tips are
        off -> lift off and turn the open hand back to the start as one blended movement -> re-pinch. Closed loop on
        the measured object rotation (the thread angle the object publishes in `extra`, else its quaternion about
        the axis): the plan asks for the number of strokes it wants and the skill sizes each stroke to finish the
        remaining turn in exactly that many: wrist turn = (remaining / strokes left - roll gain - the other hand's
        counter-twist) / (1 - measured slip of the previous stroke), clipped to the kinematic window (the azimuth arc
        in which the wrist pose is IK-feasible with joint margins: `plan_window`). Tip forces come from a small
        torque-based regulator (`TorqueGrip`): F_tip = ratio x breakaway torque / (3 x r x mu), about 3-4 N on the
        15 mm bottle cap (people grip 10-40 % above the slip limit; Johansson & Westling 1984), tracked by the grip
        channels with the closure depth as the second knob. Arm stiffness up (1.4) during the loaded part.
    CounterTwist(side, obj, axis_fn, deg=30)
        The hand holding the mate turns it the opposite way about its axis during each loaded phase and turns back
        only once the twisting hand has let go (people unscrew so; turning back under a gripped cap undid the
        stroke). Runs in the holding hand's lane, synchronised through blackboard["stroke_phase"], and announces its
        contribution (`counter_twist_deg_<obj>`) so TwistStrokes sizes the wrist share accordingly.
    ThreadSeat(side, obj, target_obj, axis_fn, shape)
        Bring the held threaded part onto its mate and catch the thread the way people do: align the axes, lower
        until it rests on the mate, press lightly (`push_N`, a force loop on the axial wrist offset through the
        measured part-mate contact force) and turn clockwise until the thread catches, then hand the live grip to
        TwistStrokes(direction=-1) (the catch and the first screw stroke are one grip episode). If the catch does not
        come within `catch_turn_deg` (today's bottle: a held cap never catches from >= 3 mm off and 1-2 N of press
        jams it), the LABELLED FALLBACK `drop_in` opens the pinch so the 3 g part drops and
        self-centres, re-pinches and turns with <= 0.3 N; the blackboard records which route worked
        (`seat_mode_<obj>`). The fallback exists only because of the missing lead-in geometry; with the bottle's
        lead-in option it should never be reached.

Every skill writes only its claimed actuators and channels through ctx.cmd and reads only obs / info / the private
kinematics; nothing names a task.
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Callable

import numpy as np

from . import _b2util as U
from .context import GRIPS, STIFF, Skill, SkillContext, Status
from .pinch import TripodPinch, sync_driver


# ---- shared helpers -----------------------------------------------------------------------------------------------
def frame_view(c, axis, radius: float, height: float = 0.016):
    """A minimal object-like view (base, axis, pos, radius_at) for HandShape.wrist_for on a synthetic frame."""
    axis = U.unit(axis)
    return SimpleNamespace(base=np.asarray(c, float), pos=np.asarray(c, float), axis=axis, height=height,
                           radius_at=lambda h: radius, extra={})


# canonical arm postures (rad, without the side prefix) the window scan starts from besides the commanded pose: a
# raised arm with the elbow out, and one with the elbow in front (the local IK's branch depends on its start; the
# reference controller found a 95-105 deg window from a canonical seed vs 65 deg from the rest arm)
SEEDS = (None,
         {"shoulder_flex": 0.3, "shoulder_abd": 0.9, "shoulder_rot": 0.1, "elbow_flex": 2.0, "forearm_pron": 0.9,
          "wrist_flex": -0.3, "wrist_dev": 0.0},
         {"shoulder_flex": 0.6, "shoulder_abd": 0.4, "shoulder_rot": 0.5, "elbow_flex": 1.6, "forearm_pron": 1.0,
          "wrist_flex": 0.2, "wrist_dev": 0.0})


def plan_window(ctx: SkillContext, side: str, shape, c, axis, h: float, standoff: float = 0.0, *,
                step_deg: int = 10, tol_m: float = 0.006, tol_deg: float = 6.0, margin_deg: float = 4.0,
                trunk: bool = False, keep_out=None) -> dict | None:
    """The thumb-azimuth arc (deg, grasping convention) over which the pinch wrist pose on the frame (c, axis) is
    IK-feasible with `margin_deg` inside every joint range: {"lo", "hi", "span", "feasible", "q_at"}; None if nothing
    is. Continuation scan: from each seed posture the azimuths are solved in order, each warm-started from its
    neighbour, both ways round the circle; the longest contiguous feasible arc over all seeds is kept, with the
    joint solutions per azimuth (the approach pulls toward them so the arm lands in that branch)."""
    import inspect
    view = frame_view(c, axis, shape.radius)
    azs = list(range(-180, 180, step_deg))
    arm = [f"{side}_{j}" for j in ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot",
                                  "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")]
    # a kinematics layer with its own restarts (Kin: `restarts`, no `seed`) scans once from the commanded
    # pose; the stand-in without them gets the canonical seeds
    own_restarts = "seed" not in inspect.signature(ctx.kin.solve).parameters
    seeds = (None,) if own_restarts else SEEDS

    def solve(az, seed):
        g = shape.wrist_for(view, region=(h, az), standoff=standoff)
        sol = U.solve_arm(ctx, side, g.p, g.R, margin_deg=margin_deg, warm=seed is None, seed=seed, iters=200,
                          trunk=trunk, keep_out=keep_out)
        ok = bool(sol.pos_err_m <= tol_m and math.degrees(sol.rot_err_rad) <= tol_deg
                  and getattr(sol, "penetration_m", 0.0) <= 0.0)
        return ok, {j: sol.targets[j] for j in arm if j in sol.targets}

    best = None
    for seed in seeds:
        seed_q = None if seed is None else {f"{side}_{k}": v for k, v in seed.items()}
        ok_at, q_at = {}, {}
        for start in (-90, 90):                            # two starting azimuths, continuation both ways
            order = [a for a in azs if a >= start] + [a for a in azs if a < start]
            for sweep in (order, order[::-1]):
                prev = seed_q
                for az in sweep:
                    ok, q = solve(az, prev)
                    if ok:
                        ok_at[az], q_at[az] = True, q
                        prev = q
                    else:
                        ok_at.setdefault(az, False)
                        prev = seed_q
        ok = [ok_at.get(a, False) for a in azs]
        if not any(ok):
            continue
        n = len(azs)
        if all(ok):
            cand = (360.0, -180.0, 180.0)
        else:
            cand = None
            i = 0
            while i < n:
                if ok[i] and not ok[i - 1]:
                    j, L = i, 1
                    while ok[(j + 1) % n] and L < n:
                        j, L = (j + 1) % n, L + 1
                    lo, hi = azs[i], azs[j]
                    hi = hi + 360 if hi < lo else hi
                    if cand is None or (hi - lo) > cand[0]:
                        cand = (float(hi - lo), float(lo), float(hi))
                i += 1
        if best is None or cand[0] > best["span"]:
            best = {"lo": cand[1], "hi": cand[2], "span": cand[0], "feasible": [a for a, f in zip(azs, ok) if f],
                    "q_at": {int(a): q for a, q in q_at.items()}}
    return best


# ---- forearm-driven stroke paths ----------------------------------------------------------------------------------
ARM9 = ("clav_elev", "clav_prot", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron",
        "wrist_flex", "wrist_dev")
# joint cost of the stroke path (weighted least-norm motion): the forearm turns the part (people unscrew with
# pronation / supination, the wrist and the shoulder only keep the hand on the axis); the clavicle stays put
STROKE_W = {"clav_elev": 50.0, "clav_prot": 50.0, "shoulder_flex": 4.0, "shoulder_abd": 4.0, "shoulder_rot": 3.0,
            "elbow_flex": 3.0, "forearm_pron": 0.25, "wrist_flex": 5.0, "wrist_dev": 5.0}


def _weighted_dls(kin, side: str, p_t, R_t, weights: dict, margin_deg: float, iters: int = 4, w_rot: float = 0.3,
                  damping: float = 1e-5, step_max: float = 0.06) -> tuple[float, float, list]:
    """A weighted least-norm DLS on the private model from its current pose toward the hand pose (p_t, R_t): each
    joint moves in inverse proportion to its weight (active set at the margins); returns (pos_err m, rot_err rad,
    joints at a margin). The model is left at the result."""
    names = [f"{side}_{j}" for j in ARM9]
    ids, lo, hi, lo_m, hi_m = kin._limits(names, margin_deg)
    qa, da = kin.qadr[ids], kin.dadr[ids]
    winv = np.array([1.0 / weights.get(j, 3.0) for j in ARM9])
    bw = kin.m.body(f"{SIDE_NAME[side]}Hand").id
    pe = re = float("inf")
    at_lim: list = []
    for _ in range(iters):
        p = kin.d.xpos[bw].copy()
        R = kin.d.xmat[bw].reshape(3, 3)
        e = np.r_[np.asarray(p_t) - p, w_rot * U.rv(np.asarray(R_t) @ R.T)]
        pe, re = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]) / w_rot)
        kin.mj.mj_jac(kin.m, kin.d, kin.jacp, kin.jacr, p, bw)
        J = np.vstack([kin.jacp[:, da], w_rot * kin.jacr[:, da]])
        q = kin.d.qpos[qa].copy()
        wi = winv.copy()
        for _k in range(3):                                   # active set: a joint at its margin pushed outward drops out
            JW = J * wi
            dq = JW.T @ np.linalg.solve(JW @ J.T + damping * np.eye(6), e)
            out = ((q <= lo_m + 1e-9) & (dq < 0)) | ((q >= hi_m - 1e-9) & (dq > 0))
            if not out.any() or not (wi[out] > 0).any():
                break
            wi = np.where(out, 0.0, wi)
        at_lim = [ARM9[k] for k in np.nonzero(wi == 0.0)[0]]
        # a bounded step: near a singularity or an unreachable target the least-norm step blew up and the arm was
        # commanded 30 cm in one tick, ripping the held bottle out of the other hand (r2L_c06r seed 11, t 16.6 s)
        mx = float(np.max(np.abs(dq))) if len(dq) else 0.0
        if mx > step_max:
            dq = dq * (step_max / mx)
        kin.d.qpos[qa] = np.clip(q + dq, lo_m, hi_m)
        kin._fk()
    p = kin.d.xpos[bw]
    R = kin.d.xmat[bw].reshape(3, 3)
    pe = float(np.linalg.norm(np.asarray(p_t) - p))
    re = float(np.linalg.norm(U.rv(np.asarray(R_t) @ R.T)))
    return pe, re, at_lim


SIDE_NAME = {"L": "Left", "R": "Right"}


# comfort band of the stroke (deg from each end of the joint's range): the forearm turns within its functional
# range, not to its stops (Morrey et al. 1981 J Bone Joint Surg 63A:872: 50 deg pronation / 50 deg supination cover
# most ADL; this body's range is -88 .. +79 deg, so 20 deg leaves -68 .. +59, i.e. a 127 deg stroke at most)
STROKE_COMFORT = {"forearm_pron": 20.0}


def turn_path(kin, side: str, q_start, c, axis, d_az_deg: float, *, step_deg: float = 2.0, margin_deg: float = 4.0,
              weights: dict | None = None, tol_mm: float = 2.0, tol_deg: float = 2.5,
              comfort: dict | None = None, guard: list | None = None, budget: dict | None = None) -> list[tuple]:
    """The arm's joint path that turns the hand about (c, axis) by d_az_deg (signed, right-hand rule about the axis)
    from the posture q_start (a full target vector or a dict), by continuation in step_deg steps of the weighted
    least-norm DLS (STROKE_W: the forearm does the turning). Stops at the first step whose pose error exceeds the
    tolerance (a joint margin binds and the rest cannot compensate). Returns [(d_az_deg, {joint: q}, pos_err_mm,
    rot_err_deg, [joints at a margin])], the first entry being q_start's own posture. `comfort` {joint: deg}: the
    path also ends where a joint moving away from its range's middle comes within that many degrees of its end.
    `guard` (kin KeepOuts, e.g. the trunk and the upper-arm-vs-chest guards): the path ends before a step that
    penetrates one (clearance < 0)."""
    w = dict(STROKE_W, **(weights or {}))
    comfort = STROKE_COMFORT if comfort is None else comfort
    cband = {}
    for j, mdeg in comfort.items():
        n_ = f"{side}_{j}"
        if n_ in kin.index:
            _, lo_, hi_, _, _ = kin._limits([n_], 0.0)
            cband[n_] = (float(lo_[0]) + math.radians(mdeg), float(hi_[0]) - math.radians(mdeg))
    kin.set_commanded(q_start)
    names = [f"{side}_{j}" for j in ARM9]
    bw = kin.m.body(f"{SIDE_NAME[side]}Hand").id
    p0, R0 = kin.d.xpos[bw].copy(), kin.d.xmat[bw].reshape(3, 3).copy()
    a = U.unit(axis)
    c = np.asarray(c, float)
    path = [(0.0, kin.get(names), 0.0, 0.0, [])]
    # a guard already penetrated at the start (the arm left there by the reach / pinch) only ends the path if the
    # penetration deepens by > 1 mm
    cl0 = {nm: (min(g.values()) if g else 0.0) for nm, g in kin.clearances(side, guard).items()} if guard else {}
    n = int(abs(d_az_deg) // step_deg)
    sgn = 1.0 if d_az_deg >= 0 else -1.0
    for k in range(1, n + 1):
        th = sgn * k * step_deg
        Rz = U.rot_about(a, math.radians(th))
        q_prev = path[-1][1]
        pe, re, lim = _weighted_dls(kin, side, c + Rz @ (p0 - c), Rz @ R0, w, margin_deg)
        if pe * 1e3 > tol_mm or math.degrees(re) > tol_deg:
            break
        qk = kin.get(names)
        out = [n_.split("_", 1)[1] for n_, (a_, b_) in cband.items()
               if (qk[n_] < a_ and qk[n_] < q_prev[n_]) or (qk[n_] > b_ and qk[n_] > q_prev[n_])]
        if out:
            path[-1] = path[-1][:4] + (sorted(set(path[-1][4]) | {f"{j}(comfort)" for j in out}),)
            break
        if budget:
            over = [j for j, bdeg in budget.items() if f"{side}_{j}" in qk
                    and abs(math.degrees(qk[f"{side}_{j}"] - path[0][1][f"{side}_{j}"])) > bdeg]
            if over:
                path[-1] = path[-1][:4] + (sorted(set(path[-1][4]) | {f"{j}(budget)" for j in over}),)
                break
        if guard:
            cl = kin.clearances(side, guard)
            hit = [nm for nm, g in cl.items() if g and min(g.values()) < min(0.0, cl0.get(nm, 0.0)) - 0.001]
            if hit:
                path[-1] = path[-1][:4] + (sorted(set(path[-1][4]) | {f"{h}(keep-out)" for h in hit}),)
                break
        path.append((th, qk, pe * 1e3, math.degrees(re), lim))
    return path


def path_q(path: list, d_az: float) -> dict:
    """The path's posture at the turn d_az (deg, linear between its steps; clamped at its ends)."""
    th = np.array([p[0] for p in path])
    if len(path) == 1:
        return dict(path[0][1])
    sgn = 1.0 if th[-1] >= 0 else -1.0
    x = float(np.clip(sgn * d_az, 0.0, sgn * th[-1]))
    i = int(min(np.searchsorted(sgn * th, x, side="right") - 1, len(th) - 2))
    s = (x - sgn * th[i]) / max(sgn * (th[i + 1] - th[i]), 1e-9)
    q0, q1 = path[i][1], path[i + 1][1]
    return {k: (1 - s) * q0[k] + s * q1[k] for k in q0}


def body_guard(keep_out) -> list:
    """The trunk keep-outs of a keep-out list (forearm / hand vs the trunk and thighs, upper arm vs the chest): the
    loaded turn's guard (the part and its mate are touched by design there, the table is far below)."""
    return [k for k in (keep_out or []) if getattr(k, "name", "") in ("body", "body_upper")]


def twist_keep_outs(ctx: SkillContext, side: str, obj: str, mate: str | None):
    """The plan's keep-outs for an arm working on obj (+ its mate): reach.keep_outs (upper-arm guard on every solve,
    held riders excluded), else the layer's defaults."""
    try:
        from .reach import keep_outs
        ko = keep_outs(ctx, side, exclude=(obj,) + ((mate,) if mate else ()))
        if ko is not None:
            return _with_other_arm_margin(ctx, _with_upper_margin(ctx, ko))
    except Exception:
        pass
    try:
        return _with_other_arm_margin(ctx, ctx.kin.default_keep_outs(ctx.scene, side, grasp=(obj,) + ((mate,) if mate else ())))
    except Exception:
        return None


def _with_other_arm_margin(ctx: SkillContext, ko):
    """OPT-IN (2026-12-04): the other_arm keep-out with the margin set on the blackboard (`twist_other_arm_margin`, m),
    else as is (kin's 15 mm). A tripod on a jam-jar lid with the other hand wrapping the jar body is 14-15 mm from that
    hand's top finger at every azimuth, so the 15 mm margin leaves NO stroke window (spread_jam:
    `no_window`); Reach has other_arm_clear for the same reason."""
    m = ctx.blackboard.get("twist_other_arm_margin") if ctx.blackboard is not None else None
    if m is None or not ko:
        return ko
    import dataclasses
    return [dataclasses.replace(k, margin=float(m)) if getattr(k, "name", "") == "other_arm" and dataclasses.is_dataclass(k)
            else k for k in ko]


def _with_upper_margin(ctx: SkillContext, ko):
    """The body_upper keep-out (upper arm vs Spine2 / Chest / Neck; kin's margin 0) with the margin the re-screw set on
    the blackboard (`twist_upper_margin`, m; seat_approach_pose / seat_window / TwistStrokes `upper_margin`), else as is.
    The strokes' real arm lags the guarded plan and pressed 8.3 mm into the chest."""
    m = ctx.blackboard.get("twist_upper_margin") if ctx.blackboard is not None else None
    if m is None or not ko:
        return ko
    import dataclasses
    return [dataclasses.replace(k, margin=float(m)) if getattr(k, "name", "") == "body_upper" and dataclasses.is_dataclass(k)
            else k for k in ko]


def stroke_window(ctx: SkillContext, side: str, shape, c, axis, h: float, *, standoff: float = 0.0,
                  margin_deg: float = 4.0, trunk: bool = False, keep_out=None, coarse_deg: int = 20,
                  w_align: float = 1.0, q_seed=None, weights: dict | None = None, pick: str = "cost",
                  ik_kw: dict | None = None) -> dict | None:
    """The stroke window for a forearm-driven turn: the posture at the azimuth where the forearm lines up best with
    the part's axis and the wrist sits nearest its centre (Kin.solve over a coarse azimuth grid), then the forearm path
    both ways from it (turn_path) until a joint margin ends it. Returns the plan_window dict (lo, hi, span, q_at every
    10 deg, feasible) plus the mid posture's alignment and the binding joints at the edges; None if nothing reaches."""
    kin = ctx.kin
    view = frame_view(c, axis, shape.radius)
    axis = U.unit(axis)
    best = None
    # q_seed: the full target vector the coarse solves start from (default: the current command). The
    # window found depends on that start (the IK branch): the same bottle pose planned from the arm raised with the cap
    # gave a branch the seat could not use (rescrew a7 / a10 s0 / s1 / s13), planned from the rest posture it worked
    q_cmd = np.asarray(ctx.cmd.targets if q_seed is None else q_seed, float).copy()
    kin.set_commanded(q_cmd)
    names_w = [f"{side}_wrist_flex", f"{side}_wrist_dev"]
    for az in range(-180, 180, coarse_deg):
        g = shape.wrist_for(view, region=(h, az), standoff=standoff)
        kin.set_commanded(q_cmd)
        sol = U.solve_arm(ctx, side, g.p, g.R, margin_deg=margin_deg, iters=200, trunk=trunk, keep_out=keep_out,
                          warm=q_seed is None, **dict(ik_kw or {}))
        if not (sol.pos_err_m <= 0.006 and math.degrees(sol.rot_err_rad) <= 6.0 and getattr(sol, "penetration_m", 0.0) <= 0.0):
            continue
        kin.set_commanded({**dict(zip(kin.actuator_names, q_cmd)), **sol.targets})
        pe_ = kin.body_pose(f"{SIDE_NAME[side]}ForeArm").p
        ph_ = kin.wrist(side).p
        u = U.unit(ph_ - pe_)
        mis = math.degrees(math.acos(min(1.0, abs(float(u @ axis)))))
        wr = sum(abs(math.degrees(sol.targets.get(n, 0.0))) for n in names_w)
        cost = w_align * mis + wr
        if pick == "span":
            # pick: the start posture whose forearm path is LONGEST both ways (the upright re-screw: the
            # alignment cost picked a start 4 deg from the wrist's deviation limit, a 36 deg window; the longest start
            # gives 46 deg with 10 deg joint margins at the same spot)
            q_try = {**dict(zip(kin.actuator_names, q_cmd)), **dict(sol.targets)}
            g_ = body_guard(keep_out)
            f_ = turn_path(kin, side, q_try, c, axis, +200.0, margin_deg=margin_deg, guard=g_, weights=weights)
            b_ = turn_path(kin, side, q_try, c, axis, -200.0, margin_deg=margin_deg, guard=g_, weights=weights)
            cost = -(f_[-1][0] - b_[-1][0]) + 0.01 * (w_align * mis + wr)
        if best is None or cost < best[0]:
            best = (cost, az, dict(sol.targets), mis, wr)
    if best is None:
        return None
    _, az_mid, q_mid, mis, wr = best
    q0 = {**dict(zip(kin.actuator_names, q_cmd)), **q_mid}
    guard = body_guard(keep_out)
    fwd = turn_path(kin, side, q0, c, axis, +200.0, margin_deg=margin_deg, guard=guard, weights=weights)
    bwd = turn_path(kin, side, q0, c, axis, -200.0, margin_deg=margin_deg, guard=guard, weights=weights)
    hi_off, lo_off = fwd[-1][0], bwd[-1][0]
    q_at = {}
    for path in (fwd, bwd):
        for th, q, *_ in path:
            a_ = int(round(U.wrap_deg(az_mid + th)))
            if a_ % 10 == 0:
                q_at[a_] = q
    lo, hi = az_mid + lo_off, az_mid + hi_off
    return {"lo": float(lo), "hi": float(hi), "span": float(hi - lo), "az_mid": float(az_mid), "q_mid": q_mid,
            "align_deg": round(mis, 1), "wrist_mid_deg": round(wr, 1),
            "edge_lo": bwd[-1][4], "edge_hi": fwd[-1][4], "planner": "forearm",
            "feasible": sorted(q_at), "q_at": q_at}


def stroke_start_az(ctx: SkillContext, side: str, obj: str, shape, *, mate: str | None = None, direction: int = +1,
                    trunk: bool = False, edge_margin_deg: float = 5.0, h: float | None = None, planner: str = "forearm") -> float:
    """The thumb azimuth at which an unscrew stroke starts (the window's lo end + margin for direction +1, hi for -1),
    for the reach that precedes the pinch; the window is planned once and kept on the blackboard
    (twist_window_<obj>), where TwistStrokes finds it."""
    bb = ctx.blackboard
    w = bb.get(f"twist_window_{obj}")
    if w is None:
        lid = ctx.scene.obj(obj)
        if mate is not None:
            m = ctx.scene.obj(mate)
            axis = U.unit(m.axis)
            c = np.asarray(m.base, float) + axis * float((np.asarray(lid.base) - np.asarray(m.base)) @ axis)
        else:
            c, axis = np.asarray(lid.base, float), U.unit(lid.axis)
        hh = float(h if h is not None else shape.options.get("h", 0.011))
        keep_out = twist_keep_outs(ctx, side, obj, mate)
        w = (stroke_window(ctx, side, shape, c, axis, hh, trunk=trunk, keep_out=keep_out) if planner == "forearm"
             else plan_window(ctx, side, shape, c, axis, hh, trunk=trunk, keep_out=keep_out))
        bb[f"twist_window_{obj}"] = w
    if w is None:
        return None
    m = min(edge_margin_deg, max(0.0, (w["span"] - 30.0) / 2))
    return float(U.wrap_deg(w["lo"] + m if direction > 0 else w["hi"] - m))


def _rest_h(ctx: SkillContext, obj: str, mate: str) -> float:
    """Height (m, along the mate's axis from its base) at which the part rests on the thread start (h_free)."""
    for name, c in (ctx.scene.constants.get("objects") or {}).items():
        if c.get("entity", name) == obj and "h_free" in c:
            return float(c["h_free"])
    return float(ctx.scene.obj(mate).height)


def seat_window(ctx: SkillContext, side: str, obj: str, mate: str, shape, *, key: str | None = None,
                trunk: bool = False, h: float | None = None, weights: dict | None = None, pick: str = "cost",
                margin_deg: float = 4.0, ik_kw: dict | None = None, upper_margin: float | None = None) -> dict | None:
    """The stroke window for turning `obj` on `mate` where it sits at the thread start (the re-screw;
    planned once and kept on the blackboard under `key`, default twist_window_<obj>_seat, which TwistStrokes reads
    with window_key=... -- the unscrew's twist_window_<obj> was planned for wherever the mate was then)."""
    bb = ctx.blackboard
    key = key or f"twist_window_{obj}_seat"
    if upper_margin is not None:
        bb["twist_upper_margin"] = float(upper_margin)
    if bb.get(key) is None:
        m = ctx.scene.obj(mate)
        axis = U.unit(m.axis)
        c = np.asarray(m.base, float) + axis * _rest_h(ctx, obj, mate)
        hh = float(h if h is not None else shape.options.get("h", 0.011))
        # planned from the arm's REST posture (the other joints as commanded now): deterministic, whatever the arm is
        # doing when the window is first asked for (see stroke_window's q_seed)
        q_seed = np.asarray(ctx.cmd.targets, float).copy()
        init = np.asarray(ctx.info.get("init_targets", q_seed), float)
        for j in ARM9:
            n_ = f"{side}_{j}"
            if n_ in ctx.cmd.index:
                q_seed[ctx.cmd.index[n_]] = init[ctx.cmd.index[n_]]
        bb[key] = stroke_window(ctx, side, shape, c, axis, hh, trunk=trunk, keep_out=twist_keep_outs(ctx, side, obj, mate),
                                q_seed=q_seed, weights=weights, pick=pick, margin_deg=margin_deg, ik_kw=ik_kw)
        ctx.kin.set_commanded(ctx.cmd.targets)
    return bb[key]


def seat_approach_pose(ctx: SkillContext, side: str, obj: str, mate: str, shape, *, direction: int = -1,
                       up_m: float = 0.04, edge_margin_deg: float = 5.0, key: str | None = None, az: float | None = None,
                       trunk: bool = False, weights: dict | None = None, pick: str = "cost", margin_deg: float = 4.0,
                       ik_kw: dict | None = None, upper_margin: float | None = None):
    """Object goal (kin.Pose) for the carry that brings a pinched part over its mate before ThreadSeat:
    on the mate's axis, the part's base up_m above the thread start, its axis along the mate's, and turned about that
    axis so that the hand holding it (the current grasp, from the commanded wrist) ends at the stroke window's start
    azimuth (hi - margin for screwing, lo + margin for unscrewing; or `az`), so the catch and the first stroke use the
    window's whole length. A carry with this goal must not free the part's yaw (PinchCarry(free_yaw=False))."""
    from .kin import Pose
    m = ctx.scene.obj(mate)
    axis = U.unit(m.axis)
    c = np.asarray(m.base, float) + axis * _rest_h(ctx, obj, mate)
    hh = float(shape.options.get("h", 0.011))
    if az is None:
        w = seat_window(ctx, side, obj, mate, shape, key=key, trunk=trunk, weights=weights, pick=pick, margin_deg=margin_deg,
                        ik_kw=ik_kw, upper_margin=upper_margin)
        if w is not None:
            mg = min(edge_margin_deg, max(0.0, (w["span"] - 30.0) / 2))
            az = U.wrap_deg(w["hi"] - mg) if direction < 0 else U.wrap_deg(w["lo"] + mg)
    R_ref = shape.wrist_for(frame_view(c, axis, shape.radius), region=(hh, 0.0)).R
    R_hand = U.rot_about(axis, math.radians(float(az or 0.0))) @ R_ref
    _, R_rel = U.grasp_transform_cmd(ctx, side, obj)
    R_o = R_hand @ R_rel
    z = R_o[:, 2]
    wv = np.cross(z, axis)
    ang = math.atan2(float(np.linalg.norm(wv)), float(z @ axis))
    if np.linalg.norm(wv) > 1e-9:
        R_o = U.rot_about(wv, ang) @ R_o
    # the window's arm posture at that azimuth (the IK branch the strokes will use), for the carry's and the seat's
    # solves to pull toward (q_nom_key): without it the carry arrived in another branch, 5 deg from the wrist's
    # deviation limit, the seat's warm solve stalled 25 mm short and then jumped branch and slammed the cap onto the
    # neck at 38 N (a perturbed start)
    w = ctx.blackboard.get(key or f"twist_window_{obj}_seat")
    qa = (w or {}).get("q_at") or {}
    if qa and az is not None:
        a = U.wrap_deg(float(az))
        ks = sorted(qa, key=lambda k: abs(U.wrap_deg(k - a)))[:2]
        if len(ks) == 2 and abs(U.wrap_deg(ks[1] - a)) <= 20:
            d0, d1 = abs(U.wrap_deg(ks[0] - a)), abs(U.wrap_deg(ks[1] - a))
            s_ = d0 / max(d0 + d1, 1e-9)
            q = {k: (1 - s_) * qa[ks[0]][k] + s_ * qa[ks[1]].get(k, qa[ks[0]][k]) for k in qa[ks[0]]}
        else:
            q = dict(qa[ks[0]])
        ctx.blackboard[(key or f"twist_window_{obj}_seat") + "_q"] = q
    ctx.mark(event="seat_approach_pose", az=None if az is None else round(float(az), 1), up_mm=1e3 * up_m)
    return Pose(c + axis * up_m, R_o)


def seat_pinch_az(ctx: SkillContext, side: str, obj: str, mate: str, shape, *, direction: int = -1,
                  edge_margin_deg: float = 8.0, key: str | None = None, trunk: bool = False, step_deg: float = 10.0,
                  max_err_mm: float = 6.0) -> float | None:
    """The thumb azimuth at which to pinch a part lying free (e.g. a cap on the table) so that carrying it onto its mate
    needs the least turn of the hand: the hand pose at the seat is the stroke window's start (hi - margin
    for screwing), and among the pinch azimuths whose contact pose the arm reaches (Kin.solve with the plan's keep-outs)
    the one whose hand rotation is closest to it wins. People pick a cap up the way they will put it on. Cached on the
    blackboard (<key>_pinch_az); None if nothing reaches (the caller falls back to the shape's default)."""
    bb = ctx.blackboard
    key = key or f"twist_window_{obj}_seat"
    if key + "_pinch_az" in bb:
        v = bb[key + "_pinch_az"]
        return None if v is None else float(v)
    w = seat_window(ctx, side, obj, mate, shape, key=key, trunk=trunk)
    if w is None:
        bb[key + "_pinch_az"] = None
        return None
    mg = min(edge_margin_deg, max(0.0, (w["span"] - 30.0) / 2))
    az_s = U.wrap_deg(w["hi"] - mg) if direction < 0 else U.wrap_deg(w["lo"] + mg)
    m = ctx.scene.obj(mate)
    axis = U.unit(m.axis)
    c = np.asarray(m.base, float) + axis * _rest_h(ctx, obj, mate)
    hh = float(shape.options.get("h", 0.011))
    R_seat = U.rot_about(axis, math.radians(az_s)) @ shape.wrist_for(frame_view(c, axis, shape.radius), region=(hh, 0.0)).R
    lid = ctx.scene.obj(obj)
    cands = []
    for az in np.arange(-180.0, 180.0, step_deg):
        g = shape.wrist_for(lid, region=(hh, float(az)))
        ang = float(np.linalg.norm(U.rv(R_seat @ np.asarray(g.R, float).T)))
        cands.append((ang, float(az), g))
    cands.sort(key=lambda x: x[0])
    ko = twist_keep_outs(ctx, side, obj, mate)
    q_cmd = np.asarray(ctx.cmd.targets, float).copy()
    pick, tried = None, []
    for ang, az, g in cands[:8]:
        ctx.kin.set_commanded(q_cmd)
        sol = U.solve_arm(ctx, side, g.p, g.R, margin_deg=4.0, iters=200, keep_out=ko)
        tried.append((az, round(sol.pos_err_m * 1e3, 1), round(1e3 * float(getattr(sol, "penetration_m", 0.0)), 1)))
        if sol.pos_err_m * 1e3 <= max_err_mm and math.degrees(sol.rot_err_rad) <= 6.0 and getattr(sol, "penetration_m", 0.0) <= 0.003:
            pick = (az, ang)
            break
    ctx.kin.set_commanded(q_cmd)
    if pick is None:
        bb[key + "_pinch_az"] = None
        ctx.mark(event="seat_pinch_az", az=None, seat_az=az_s, tried=tried)
        return None
    bb[key + "_pinch_az"] = pick[0]
    ctx.mark(event="seat_pinch_az", az=pick[0], turn_deg=round(math.degrees(pick[1]), 1), seat_az=round(az_s, 1))
    return pick[0]


DIGIT_TIP_SITE = {"thumb": "Thumb", "index": "Index", "middle": "Middle"}


def tangential_feedforward(ctx: SkillContext, side: str, c, axis, direction: int, F_t: dict, stiffness_hand: float = 1.0,
                           dq_max: float = 0.15) -> dict:
    """Joint-target offsets that pre-load each digit tangentially: the pad must push the part round its
    axis with F_t[finger] (N) to share the turning torque, and a stiff-enough pad only does so once its finger has been
    deflected by J K^-1 J^T F_t; the softest direction of the tripod is the middle's MCP abduction (kp 2.16 N m/rad,
    ~300-600 N/m at the tip: the cap twist rig), so with targets at the grip posture the middle sticks and yields while
    the thumb and index slide. Offsetting each digit's joint targets by K(s)^-1 J^T f (f = F_t along the turn direction
    at the fingertip site, J the site's Jacobian over that digit's joint actuators on the private model at the commanded
    posture, K(s) the servo gains at the hand's stiffness channel) puts the joints where the load would push them back to
    the grip posture: the pad leads the wrist by exactly the deflection the load needs. Flexion joints of a saturated
    grip are effort-capped and gain nothing from it (harmless). Returns {actuator: dq rad}."""
    kin = ctx.kin
    if not all(hasattr(kin, a) for a in ("m", "d", "qadr", "dadr", "index")):
        return {}
    from hoigenbench.sim.servo import effective_gains
    stiff = np.ones(len(ctx.info["stiffness_groups"]["names"]))
    gi = list(ctx.info["stiffness_groups"]["names"]).index(f"{side}_hand")
    stiff[gi] = stiffness_hand
    kp, _ = effective_gains(ctx.info, stiff)
    kin.set_commanded(ctx.cmd.targets)
    axis = U.unit(axis)
    c = np.asarray(c, float)
    out = {}
    jac = np.zeros((3, kin.m.nv))
    names = ctx.info["actuator_names"]
    for f, F in F_t.items():
        if not F:
            continue
        acts = [i for i, n in enumerate(names) if n.startswith(f"{side}_{f}_") and kin.qadr[i] >= 0]
        if not acts:
            continue
        sid = kin.m.site(f"{SIDE_NAME[side]}Hand{DIGIT_TIP_SITE[f]}End").id
        p = kin.d.site_xpos[sid].copy()
        r = p - c
        r = r - (r @ axis) * axis
        if np.linalg.norm(r) < 1e-6:
            continue
        t_hat = direction * U.unit(np.cross(axis, r))
        kin.mj.mj_jacSite(kin.m, kin.d, jac, None, sid)
        J = jac[:, kin.dadr[acts]]
        tau = J.T @ (float(F) * t_hat)
        for k, i in enumerate(acts):
            out[names[i]] = float(np.clip(tau[k] / max(kp[i], 1e-6), -dq_max, dq_max))
    return out


class TorqueGrip:
    """Tip-force regulation for a friction-driven twist: F_goal per tip = ratio x torque / (n_tips x r x mu) (the
    Coulomb bound at the pad radius, with the safety ratio people use). On a small part the force is set by the
    closure posture (the PD is not saturated), so the regulated knob is `alpha`, the depth of the pinch past the
    contact posture (0 .. alpha_max; 1 = the shape's squeeze), tracked by a multiplicative integral law; the grip
    channels' effort is a cap consistent with the goal (1.5 x F_goal / F_max_tip, never below the floor). mu for
    the pads comes from the body's published contact model (contact_model.mu_load)."""

    def __init__(self, info: dict, channels, torque: float, radius: float, n_tips: int = 3, ratio: float = 1.35,
                 e0: float = 0.3, k_track: float = 3.0, F_max_tip: float = 40.0, alpha_max: float = 3.0):
        from hoigenbench.sim.contact_model import mu_load
        self.mu_load = mu_load
        self.channels, self.torque, self.r, self.n = tuple(channels), float(torque), float(radius), int(n_tips)
        self.ratio, self.k, self.e, self.alpha = float(ratio), float(k_track), float(e0), 1.0
        self.F_max_tip, self.alpha_max = float(F_max_tip), float(alpha_max)
        self.floor = float(info["grip_channels"].get("min_effective", 0.05))
        self.dt = 1.0 / float(info["control_hz"])
        self.F_goal = self.goal(3.0)

    def goal(self, F_tip: float) -> float:
        mu = self.mu_load(max(F_tip, 0.5))
        self.F_goal = self.ratio * self.torque / (self.n * self.r * mu)
        return self.F_goal

    def update(self, tips: dict[str, float]) -> tuple[float, float]:
        """(effort, alpha) from the measured tip forces (dict finger -> N; only tips in contact count)."""
        goal = self.goal(float(np.mean(list(tips.values()))) if tips else 3.0)
        self.e = float(np.clip(6.0 * goal / self.F_max_tip, max(self.floor, 0.15), 1.0))   # a cap with headroom
        if len(tips) < 2:
            return self.e, self.alpha
        F = float(np.mean(list(tips.values())))
        step = self.k * self.dt * math.log(goal / max(F, 0.05))
        self.alpha = float(np.clip(self.alpha * math.exp(step), 0.2, self.alpha_max))
        return self.e, self.alpha


class RegripPinch(TripodPinch):
    """TripodPinch whose contact pose comes from the caller (pose_fn(ctx, standoff) -> Pose; standoff up the part's axis):
    a re-grip lands where the first, successful grip of the same part sat (rotated to the new azimuth), not at the
    shape's nominal pose (the nominal re-grips missed a digit 0-6 times per run at the tilted pose)."""
    name = "tripod_pinch"

    def __init__(self, side, obj, shape, pose_fn, **kw):
        super().__init__(side, obj, shape, **kw)
        self.pose_fn = pose_fn

    def wrist_goal(self, ctx: SkillContext, standoff: float):
        return self.pose_fn(ctx, standoff + self.dz)


# ---- TwistStrokes -------------------------------------------------------------------------------------------------
class TwistStrokes(Skill):
    """See the module docstring. The defaults (2026-11-14):

    * planner "forearm": the window is the forearm path's reach (stroke_window / turn_path: weighted least-norm motion
      in which the forearm turns the part and the wrist / shoulder only keep the hand on the axis); every loaded turn
      follows a joint path planned from the commanded posture at its start (no per-tick IK branch jumps), with the PI
      homing on the measured hand pose solved around it; the return (hand open, lifted along the axis) runs the path
      back, so each stroke is a pronation-supination cycle. planner "scan": the first behaviour (plan_window +
      per-tick Kin solves pulled toward the scan's postures).
    * grip "torque": per-digit tip forces from the expected turning torque (grip.TwistGrip: ratio x the slip-limit
      share per tip, a per-digit floor at the slip limit, a slip reflex on the measured part-vs-hand lag); the torque is
      the part's published nominal (breakaway near the seat, running beyond). grip "legacy": TorqueGrip + the first loop.
    * from_pinch: a grip already on the part (the plan's TripodPinch, ThreadSeat's catch) is turned from when the three
      tips press >= live_N, nothing else of the hand touches, the tips are on the side wall and the azimuth gap is
      <= gap_live_deg (the rubric's tripod); otherwise the reason is logged (`not_live`) and the hand re-grips.
    """
    name = "twist_strokes"

    def __init__(self, side: str, obj: str, axis_fn: Callable[[SkillContext], tuple] | None, shape, *,
                 direction: int = +1, total_deg: float | None = None, n_strokes: int = 3,
                 stroke_deg: float | None = None, min_turn_deg: float = 45.0, grip: float = 0.3, stiff: float = 1.4,
                 stroke_T: float = 0.7, regrasp: bool = True, mate: str | None = None, torque_hint: float = 0.12,
                 ratio: float = 1.35, roll: bool = True, roll_gain_deg: float = 20.0, slip0: float = 0.03,
                 approach: float = 0.03, back: float = 0.03, grasp_dz: float = 0.0, approach_T: float = 0.9,
                 return_T: float = 0.7, close_T: float = 0.3, squeeze: float = 0.15, edge_margin_deg: float = 5.0,
                 overshoot_deg: float = 25.0, remaining_fn: Callable[[SkillContext], float | None] | None = None,
                 done_fn: Callable[[SkillContext], bool] | None = None, window: dict | None = None,
                 pinch_a_max: float = 2.5, pinch_min_tips: int = 3, k_force: float = 6.0, a_lost_rate: float = 1.5,
                 kp_track: float = 0.6, ki_track: float = 4.0, track_clip_m: float = 0.010, stiff_hand: float = 1.0,
                 arm_rate_deg_s: float | None = None, trunk: bool = False, pinch_F_N: float | None = None,
                 load_T: float = 0.6, k_force_load: float = 4.0, regrip_touch_hold: bool = True, timeout_s: float = 60.0,
                 planner: str = "forearm", grip_mode: str = "torque", grip_kw: dict | None = None,
                 turn_rate_deg_s: float = 150.0, path_margin_deg: float = 4.0, gap_live_deg: float = 180.0,
                 live_N: float = 0.5, torque_fn: Callable[[SkillContext], float] | None = None,
                 thread_torque: bool = False,
                 path_weights: dict | None = None, back_rate_deg_s: float = 150.0, regrip_home_ki: float = 0.0,
                 max_strokes: int = 16, release_a: float = 0.0, regrip_hold_s: float = 0.1,
                 regrip_seek_mm_s: float = 25.0, regrip_open_a: float = 0.0, max_failed: int = 3,
                 regrip_feel_lost: bool = False, regrip_branch_ik: bool = False, back_guard: bool = False,
                 lift_off_m: float = 0.012, lift_T: float = 0.35, tang_ff: float = 0.0, tang_ff_w: dict | None = None,
                 regrip_memory: bool = False, regrip_window_s: float | None = None, back_home_ki: float = 0.0,
                 regrip_home_carry: bool = False, comply: bool = False, comply_k: float = 0.004,
                 comply_dead_N: float = 0.5, comply_clip_m: float = 0.02, comply_kp: float = 0.0, stiff_comply: float = 0.8,
                 regrip_seek_through_N: float | None = None, turn_frame: str = "live", lag_max_deg: float | None = None,
                 joint_budget: dict | None = None, release_free_all: bool = False, release_wait_s: float = 0.3,
                 release_unload_T: float = 0.12, release_open_T: float = 0.25, comply_rate_deg_s: float = 240.0,
                 regrip_preclose: float | None = None, center_tripod: bool = False, lift_freeze: bool = False,
                 back_window: bool = False, edge_margin_end_deg: float | None = None, window_key: str | None = None,
                 use_live: bool = True, release_keep_roll: bool = False, roll_amp: float = 1.0,
                 ik_extra: dict | None = None, regrip_arrive_mm: float | None = None,
                 regrip_home_clip: float | None = None, seat_tol_deg: float = 0.5, upper_margin: float | None = None):
        self.side, self.obj, self.axis_fn, self.shape = side, obj, axis_fn, shape
        # regrip_arrive_mm: the re-grip's arrival tolerance along the axis (TripodPinch arrive_mm; None =
        # its 5 mm). In the real chain the arm stopped 3.6-4.6 mm above the contact pose, "arrived" within 5 mm and
        # closed there: the middle pad landed on the cap's top rim (z 15.6-16 of 16 mm) and the cap turned 7-12 deg per
        # 23 deg stroke; the rig's arm sagged less and gripped at 10-14 mm
        self.regrip_arrive_mm = regrip_arrive_mm
        # regrip_home_clip: bound (m) of the re-grip seek's lateral homing integral (TripodPinch home_clip; None = its
        # 15 mm). With regrip_home_ki 6 a re-grip at an unreachable window start wound up 12 mm (u3x_a2k6, 72 s)
        self.regrip_home_clip = regrip_home_clip
        # seat_tol_deg: the strokes end when this little thread angle is left (0.5 = as before). At the seat the
        # breakaway torque stalls the last degree: u3x_c4 spent 5.6 s on two strokes of 0.8 / 0.6 deg after the cap
        # was within 2 deg (0.02 mm) of its seat (people stop when the cap is tight)
        self.seat_tol_deg = float(seat_tol_deg)
        self.upper_margin = upper_margin         # m, body_upper keep-out margin (see _with_upper_margin); None: as set
        # window_key: the blackboard key of the stroke window (default twist_window_<obj>); the re-screw
        # uses seat_window's key, planned at the mate's thread start
        self.window_key = window_key or f"twist_window_{obj}"
        # use_live=False (the re-screw): a grip handed over by ThreadSeat is let go first and the strokes
        # start from the window's start with a fresh grip. Turning on from the catch made the catch, the carry before it
        # and the first stroke one grip episode for the rubric, whose forearm twist then summed the carry's turn and the
        # stroke's (net ~0: M4 failed that stroke)
        self.use_live = use_live
        # release_keep_roll: the in-hand roll is kept while the digits open and faded out only in the second
        # half of the opening; the release jumped from the rolled to the plain shape at the contact depth (rolled_at has
        # no roll at a <= 1), so the pads dragged the part back 6-7 deg per release (re-screw: 15-17 deg CCW inside
        # grips, X9's limit is 15; the unscrew's 1-5 deg CW spring-back is the same step)
        self.release_keep_roll = release_keep_roll
        # roll_amp: the fraction of the tripod's in-hand roll (+-25 deg of pad travel round the part) used per
        # stroke; the roll is finger motion, and the re-screw's drive item wants the palm's turn >= half the part's
        self.roll_amp = float(roll_amp)
        # ik_extra: extra Kin.solve keywords for the skill's own solves (approach / return / re-grip), e.g.
        # {"w_center": 3e-4, "center_joints": [...,"clav_elev"]}: the upright re-screw's re-grips sat with the clavicle
        # elevated 34 deg (6 from its stop) and the hand 7-16 mm from its command (L found the same in the pour)
        self.ik_extra = dict(ik_extra or {})
        self.direction, self.total_deg, self.n_strokes, self.stroke_deg = int(direction), total_deg, n_strokes, stroke_deg
        self.min_turn_deg, self.grip, self.stiff, self.stroke_T, self.regrasp = min_turn_deg, grip, stiff, stroke_T, regrasp
        self.mate, self.torque_hint, self.ratio = mate, torque_hint, ratio
        self.roll, self.roll_gain_deg, self.slip_est = roll, (roll_gain_deg * float(roll_amp) if roll else 0.0), slip0
        self.k_force, self.a_lost_rate = k_force, a_lost_rate
        self.kp_track, self.ki_track, self.track_clip_m, self.stiff_hand = kp_track, ki_track, track_clip_m, stiff_hand
        self.arm_rate_deg_s, self.trunk = arm_rate_deg_s, trunk
        self.pinch_F_N, self.load_T, self.k_force_load = pinch_F_N, load_T, k_force_load
        self.regrip_touch_hold = regrip_touch_hold
        self.approach, self.back, self.grasp_dz = approach, back, grasp_dz
        self.approach_T, self.return_T, self.close_T, self.squeeze = approach_T, return_T, close_T, squeeze
        self.edge_margin_deg, self.overshoot_deg = edge_margin_deg, overshoot_deg
        self.remaining_fn, self.done_fn, self.window0 = remaining_fn, done_fn, window
        self.pinch_a_max, self.pinch_min_tips, self.timeout_s = pinch_a_max, pinch_min_tips, timeout_s
        self.planner, self.grip_mode, self.grip_kw = planner, grip_mode, dict(grip_kw or {})
        self.turn_rate, self.path_margin_deg, self.gap_live_deg, self.live_N = turn_rate_deg_s, path_margin_deg, gap_live_deg, live_N
        self.torque_fn = torque_fn
        self.thread_torque = bool(thread_torque)   # opt-in: also read thread.py's seat_torque / running (see torque())
        self.back_rate = back_rate_deg_s
        self.regrip_home_ki = regrip_home_ki
        self.max_strokes, self.release_a, self.regrip_hold_s = max_strokes, release_a, regrip_hold_s
        self.regrip_seek_mm_s, self.regrip_open_a, self.max_failed = regrip_seek_mm_s, regrip_open_a, max_failed
        # re-grip options added after the official run that first freed the cap;
        # OFF by default so the plan keeps that behaviour: feel down for a digit that lost the wall, keep the re-grip's
        # IK in the stroke branch, open wide (-0.3) on the return, guard the return path against the trunk
        self.regrip_feel_lost, self.regrip_branch_ik, self.back_guard = regrip_feel_lost, regrip_branch_ik, back_guard
        self.lift_off_m, self.lift_T = lift_off_m, lift_T
        # tangential feed-forward (lead the soft middle digit's abduction ahead of the wrist): tang_ff = the
        # fraction of each pad's torque share pre-loaded (0 = off), tang_ff_w per-digit weights
        self.tang_ff, self.tang_ff_w = float(tang_ff), dict(tang_ff_w or {})
        self.regrip_memory, self.regrip_window_s = regrip_memory, regrip_window_s
        self.back_home_ki, self.regrip_home_carry = back_home_ki, regrip_home_carry
        self.comply, self.comply_k, self.comply_dead_N, self.comply_clip_m = comply, comply_k, comply_dead_N, comply_clip_m
        self.comply_kp, self.stiff_comply = comply_kp, stiff_comply
        self.regrip_seek_through_N = regrip_seek_through_N
        self.turn_frame = turn_frame
        self.lag_max_deg = lag_max_deg
        # per-stroke joint excursion budget (deg), e.g. {"shoulder_rot": 25}: a stroke whose forearm has no room left
        # ended in a 40-deg shoulder sweep that dragged the held bottle (r2L_h45_comply stroke 2)
        self.joint_budget = joint_budget
        self.release_free_all, self.release_wait_s = release_free_all, release_wait_s
        self.release_unload_T, self.release_open_T = release_unload_T, release_open_T
        self.comply_rate_deg_s = comply_rate_deg_s
        self.regrip_preclose = regrip_preclose
        self.af_mem = None
        # centre the tripod on the part (U.tripod_center_offset): the library frame sits 3-5 mm toward the index on
        # this hand, so the middle reached the cap only by curling onto its top edge (the C2 failures)
        self.center_tripod = center_tripod
        # lift_freeze: the lift-off starts from the MEASURED arm posture (the compliant arm lags the command by 10-20
        # deg at the stroke's end; lifting from the command kept turning the freed cap 14-20 deg, which the rubric
        # added to the last grip episode and counted as one more productive stroke: r2L_c06i s11 / s12)
        self.lift_freeze = lift_freeze
        # back_window: when the return from the stroke's end posture is cut short by a keep-out (start_moved: the next
        # stroke 10-32 deg shorter, r2L_c06i), return along the stroke window's own posture path instead, the arm's
        # posture blended from where it is to the window's over the first part of the return (the hand is free then)
        self.back_window = back_window
        # edge_margin_end_deg: the margin at the stroke's END of the window (None: edge_margin_deg at both ends). The
        # start's margin stays: re-grips 2 deg from the body keep-out missed 1-3 times per run (r2L_c06k)
        self.edge_margin_end_deg = edge_margin_end_deg
        self.back_blend = None
        self.back_home = np.zeros(3)
        self.mem = None
        self.path_w = dict(STROKE_W, **(path_weights or {}))
        self.claims = (f"{side}_arm", f"{side}_hand")

    # -- frames --------------------------------------------------------------------------------------------------
    def _h(self) -> float:
        return float(self.shape.options.get("h", 0.011))

    def frame(self, ctx: SkillContext):
        """(c, axis): the turn axis through the part's base. With a mate, the mate's axis (the part's base projected
        onto it), so a part cocked in the hand does not steer the wrist."""
        lid = ctx.scene.obj(self.obj)
        if self.mate is not None:
            m = ctx.scene.obj(self.mate)
            axis = U.unit(m.axis)
            c = np.asarray(m.base, float) + axis * float((np.asarray(lid.base) - np.asarray(m.base)) @ axis)
            return c, axis
        if self.axis_fn is not None:
            c, axis = self.axis_fn(ctx)
            return np.asarray(c, float), U.unit(axis)
        return np.asarray(lid.base, float), U.unit(lid.axis)

    def wrist_at(self, ctx: SkillContext, az: float, standoff: float):
        c, axis = self.frame(ctx)
        view = frame_view(c, axis, self.shape.radius)
        g = self.shape.wrist_for(view, region=(self._h(), az), standoff=standoff + self.grasp_dz)
        if self.center_tripod:
            from .kin import Pose
            off = U.tripod_center_offset(ctx, self.side, self.shape, view, self._h(), az=az)
            return Pose(np.asarray(g.p, float) + np.asarray(g.R, float) @ off, g.R)
        return g

    @staticmethod
    def _axis_frame(axis) -> np.ndarray:
        from hoigenbench import grasping as G
        a, b1, b2 = G.axis_basis(axis)
        return np.c_[b1, b2, a]

    def _forearm(self, ctx: SkillContext) -> bool:
        """The forearm planner needs the real kinematics layer (its private model); a stand-in falls back to the scan."""
        return self.planner == "forearm" and all(hasattr(ctx.kin, a) for a in ("m", "d", "_limits", "qadr", "get"))

    def _turn_goal(self, ctx: SkillContext, az: float) -> tuple[np.ndarray, np.ndarray]:
        """Commanded wrist pose at thumb azimuth `az`: the pose the pinch ended in, rotated about the part's axis by
        the azimuth travelled (and raised by the part's measured travel along the thread), plus the PI homing term on
        the measured hand pose in the axis frame (the hand must follow the rotation exactly: the pads stay put)."""
        tf = self.tf
        if self.turn_frame == "start" and "c0" in tf:
            # the turn about the axis where the part was when the stroke began: a held mate the stroke shoves is
            # brought back rather than followed (both hands then agree where it belongs)
            c, axis = tf["c0"], tf["axis0"]
        else:
            c, axis = self.frame(ctx)
        A = self._axis_frame(axis)
        Rz = U.rot_about(np.array([0.0, 0.0, 1.0]), math.radians(az - self.az0))
        lid = ctx.scene.obj(self.obj)
        up = np.array([0.0, 0.0, float((np.asarray(lid.base, float) - c) @ axis) - tf["h0"]])
        rp, rR = tf["rel_cmd"]
        p_goal, R_goal = c + A @ (Rz @ rp + up), A @ Rz @ rR
        mp, mR = tf["rel_m"]
        p_exp, R_exp = c + A @ (Rz @ mp + up), A @ Rz @ mR
        p_m, R_m = U.hand_pose(ctx, self.side)
        e_p, e_w = p_exp - p_m, U.rv(R_exp @ R_m.T)
        if self.comply:
            # compliant turn (the left hand's real hold at the tilted pose was shoved 10-30 mm per stroke and ripped out
            # of the hand): no position homing (an integral on the hand's position insists on a place the held bottle
            # is being pushed away from), only the hand's turn ABOUT the axis is homed; the position follows the live
            # cap frame plus an admittance that walks the hand against the net force it puts on the part
            e_w = float(e_w @ axis) * axis
            F = U.net_hand_force(ctx, self.side, self.obj)
            Fm = float(np.linalg.norm(F))
            if Fm > self.comply_dead_N:
                F = F * (1.0 - self.comply_dead_N / Fm)
                tf["adm"] = U.clip_norm(tf["adm"] - self.comply_k * ctx.dt * F, self.comply_clip_m)
            self.cur["Fnet"] = F.round(2).tolist()
            tf["int_w"] = U.clip_norm(tf["int_w"] + self.ki_track * e_w * ctx.dt, 0.12)
            off_p = tf["adm"] + self.comply_kp * e_p
            off_w = U.clip_norm(self.kp_track * e_w + tf["int_w"], 0.12)
        else:
            tf["int_p"] = U.clip_norm(tf["int_p"] + self.ki_track * e_p * ctx.dt, self.track_clip_m)
            tf["int_w"] = U.clip_norm(tf["int_w"] + self.ki_track * e_w * ctx.dt, 0.12)
            off_p = U.clip_norm(self.kp_track * e_p + tf["int_p"], self.track_clip_m)
            off_w = U.clip_norm(self.kp_track * e_w + tf["int_w"], 0.12)
        self.home_off = off_p.copy()                    # the arm's sag here: the return and the re-grip keep it
        self.cur["off_mm"].append(1e3 * float(np.linalg.norm(off_p)))
        self.cur["track_err_mm"] = 1e3 * float(np.linalg.norm(e_p))
        return p_goal + off_p, U.ex(off_w) @ R_goal

    def az_of_hand(self, ctx: SkillContext, R_h, c, axis) -> float:
        """Thumb azimuth (deg, the shape's wrist_for convention) of a hand with rotation R_h: the twist about the
        axis from the shape's az-0 pose (azimuth_of(-R[:, 1]) assumed a thumb along -y and was 76 deg off on the
        tripod shape)."""
        R_ref = self.shape.wrist_for(frame_view(c, axis, self.shape.radius), region=(self._h(), 0.0)).R
        return U.wrap_deg(math.degrees(U.angle_about(R_ref, R_h, axis)))

    def q_nom_at(self, az: float) -> dict | None:
        """The window scan's joint solution at az (the IK branch to stay in), interpolated between the two nearest
        scanned azimuths (a nearest-key nominal stepped every 10 deg and the per-tick IK jumped up to 4 deg per joint
        with it: t5_E2)."""
        q_at = (self.window or {}).get("q_at") or {}
        if not q_at:
            return None
        a = U.wrap_deg(az)
        keys = sorted(q_at, key=lambda k: abs(U.wrap_deg(k - a)))[:2]
        if abs(U.wrap_deg(keys[0] - a)) > 30:
            return None
        if len(keys) < 2 or abs(U.wrap_deg(keys[1] - a)) > 30:
            return q_at[keys[0]]
        d0, d1 = abs(U.wrap_deg(keys[0] - a)), abs(U.wrap_deg(keys[1] - a))
        s = d0 / max(d0 + d1, 1e-9)
        q0, q1 = q_at[keys[0]], q_at[keys[1]]
        return {k: (1 - s) * q0[k] + s * q1.get(k, q0[k]) for k in q0}

    def _solve(self, ctx: SkillContext, az: float, p, R, free: bool = False):
        # per tick: a short warm continuation from the commanded pose, the window scan's margins; keep-outs only in
        # the free-space phases (the loaded turn is at the part, where the mate is 10 mm from the fingers by design)
        return U.solve_arm(ctx, self.side, p, R, q_nom=self.q_nom_at(az), w_nom=5e-3, margin_deg=4.0, iters=40,
                           trunk=self.trunk, keep_out=self.keep_out if free else None, **self.ik_extra)

    def _path_solve(self, ctx: SkillContext, q_seed: dict, p, R, iters: int = 3):
        """Arm targets for the hand pose (p, R) by the weighted DLS from the path posture q_seed (the forearm turns,
        the rest corrects); a solution-like namespace for sync_driver."""
        kin = ctx.kin
        kin.set_commanded(ctx.cmd.targets)
        kin.set_commanded(q_seed)
        pe, re, lim = _weighted_dls(kin, self.side, p, R, self.path_w, self.path_margin_deg, iters=iters)
        names = [f"{self.side}_{j}" for j in ARM9]
        return SimpleNamespace(targets=kin.get(names), pos_err_m=pe, rot_err_rad=re, ok=True, at_limit=lim,
                               margins={}, note="twist path")

    def _free_solve(self, ctx: SkillContext, q_seed: dict, p, R):
        """Free-space arm solve near the path posture: the plan's Kin from q_seed (warm), pulled toward it, with the
        keep-outs (trunk, upper arm vs chest, table, other arm, objects but the part and its mate)."""
        kin = ctx.kin
        kin.set_commanded(ctx.cmd.targets)
        kin.set_commanded(q_seed)
        try:
            return U.solve_arm(ctx, self.side, p, R, q_nom=q_seed, margin_deg=self.path_margin_deg, iters=30,
                               trunk=False, keep_out=self.keep_out, warm=False, **self.ik_extra)
        except Exception:
            return self._path_solve(ctx, q_seed, p, R)

    def _apply_arm(self, ctx: SkillContext, targets: dict, rate_deg_s: float | None) -> float:
        """Arm targets into the buffer, each joint's change per tick limited to rate_deg_s (None: unlimited); returns
        the largest requested change (deg) this tick."""
        idx = ctx.cmd.index
        lim = None if rate_deg_s is None else math.radians(rate_deg_s) * ctx.dt
        worst = 0.0
        for k, v in targets.items():
            if k not in idx:
                continue
            q0 = float(ctx.cmd.targets[idx[k]])
            d = float(v) - q0
            worst = max(worst, abs(d))
            if lim is not None:
                d = float(np.clip(d, -lim, lim))
            ctx.cmd.targets[idx[k]] = q0 + d
        return math.degrees(worst)

    def remaining(self, ctx: SkillContext) -> float:
        if self.remaining_fn is not None:
            r = self.remaining_fn(ctx)
            if r is not None:
                return float(r)
        r = U.thread_remaining_deg(ctx, self.obj, self.direction)
        if r is not None:
            return r
        _, axis = self.frame(ctx)
        _, R_o = U.object_pose(ctx, self.obj)
        turned = self.direction * math.degrees(U.angle_about(self.R_obj0, R_o, axis))
        return float((self.total_deg or 360.0) - turned)

    def finished(self, ctx: SkillContext) -> bool:
        if self.done_fn is not None:
            return bool(self.done_fn(ctx))
        return self.remaining(ctx) <= self.seat_tol_deg

    def _lid_constants(self, ctx: SkillContext) -> dict:
        for name, c in (ctx.scene.constants.get("objects") or {}).items():
            if c.get("entity", name) == self.obj:
                return c
        return {}

    def torque(self, ctx: SkillContext) -> float:
        """Expected turning torque (N m): the part's published nominal torques, the breakaway within 25 deg of the
        seat and the running torque beyond (the thread's static friction is highest at the seat); torque_hint when the
        part publishes none."""
        if self.torque_fn is not None:
            return float(self.torque_fn(ctx))
        c = self._lid_constants(ctx)
        tb, tr = c.get("breakaway_torque"), c.get("running_torque")
        seat_win = 25.0
        if self.thread_torque:   # opt-in: thread.py parts publish seat_torque / running (top level or under "thread")
            th = c.get("thread") if isinstance(c.get("thread"), dict) else {}
            tb = tb if tb is not None else c.get("seat_torque", th.get("seat_torque"))
            tr = tr if tr is not None else c.get("running", th.get("running"))
            if "phi_eng" not in c and "phi_eng" in th:
                c = {**c, "phi_eng": th["phi_eng"]}
            seat_win = float(c.get("seat_deg", th.get("seat_deg", 25.0)))
        if tb is None:
            return float(self.torque_hint)
        e = ctx.obs.get("extra") or {}
        ang = math.degrees(float(e.get(f"{self.obj}_thread_angle", 0.0)))
        phi = math.degrees(float(c.get("phi_eng", math.radians(390.0))))
        near_seat = ang < seat_win if self.direction > 0 else (phi - ang) < seat_win or ang < seat_win
        return float(tb if near_seat else (tr if tr is not None else tb))

    def _part_angle(self, ctx: SkillContext) -> float:
        """The part's rotation (deg) about the axis, direction-signed, from the thread state (else its pose)."""
        e = ctx.obs.get("extra") or {}
        if f"{self.obj}_thread_angle" in e:
            return self.direction * math.degrees(float(e[f"{self.obj}_thread_angle"]))
        _, axis = self.frame(ctx)
        _, R_o = U.object_pose(ctx, self.obj)
        return self.direction * math.degrees(U.angle_about(self.R_obj0, R_o, axis))

    # -- lifecycle -----------------------------------------------------------------------------------------------
    def start(self, ctx: SkillContext) -> None:
        U.claim_arm(ctx, self.side, self)
        bb = ctx.blackboard
        _, self.R_obj0 = U.object_pose(ctx, self.obj)
        c, axis = self.frame(ctx)
        self.window = self.window0 or bb.get(self.window_key)
        # free-space phases keep clear of the table, the other arm, the trunk (upper arm vs chest too); the loaded
        # turn's path keeps clear of the trunk (before: Chest-RightArm 28-33 mm during the strokes)
        if self.upper_margin is not None:
            ctx.blackboard["twist_upper_margin"] = float(self.upper_margin)
        self.keep_out = twist_keep_outs(ctx, self.side, self.obj, self.mate) if hasattr(ctx.kin, "default_keep_outs") else None
        self.guard = body_guard(self.keep_out)
        if self.window is None:
            if self._forearm(ctx):
                self.window = stroke_window(ctx, self.side, self.shape, c, axis, self._h(), standoff=self.grasp_dz,
                                            trunk=self.trunk, keep_out=self.keep_out)
            else:
                self.window = plan_window(ctx, self.side, self.shape, c, axis, self._h(), standoff=self.grasp_dz,
                                          trunk=self.trunk, keep_out=self.keep_out)
            bb[self.window_key] = self.window
        self.k = 0
        self.mem = None                                 # the remembered first grip (regrip_memory)
        self.af_mem = None                              # its per-digit closure depths (regrip_preclose)
        self.strokes: list[dict] = []
        self.failed_strokes = 0
        self.tg = TorqueGrip(ctx.info, self.shape.channels, self.torque_hint, self.shape.radius, ratio=self.ratio,
                             e0=self.grip)
        self.tgrip = None
        self.pinch = None
        self.track = None
        self.path = None
        self.t_phase = ctx.t
        self.t0 = ctx.t
        self.turn_az0 = None
        self.slip_hist: list = []
        bb.setdefault(f"twist_strokes_{self.obj}", self.strokes)
        if self.window is None:
            self.phase = "failed"
            ctx.mark(skill=self.name, event="no_window")
            return
        ctx.mark(skill=self.name, event="window", **{k: v for k, v in self.window.items() if k not in ("feasible", "q_at", "q_mid")})
        # a grip already on the part (ThreadSeat's catch, the plan's TripodPinch): turn from it instead of re-pinching
        live, why, inf = self._live_grip(ctx)
        if live:
            bb.setdefault(f"pinch_a_{self.obj}", 1.0 + self.squeeze)
            ctx.mark(skill=self.name, event="from_pinch", tips=inf["forces"], gap_deg=inf["gap_deg"])
        else:
            ctx.mark(skill=self.name, event="not_live", why=why, tips=inf["forces"], gap_deg=inf["gap_deg"],
                     others=inf["others"], rho_mm=inf["rho_mm"])
            if bb.get(f"twist_live_{self.obj}"):
                ctx.mark(skill=self.name, event="live_grip_lost", tips=inf["forces"])
            bb[f"twist_live_{self.obj}"] = False
        if live and not self.use_live:
            ctx.mark(skill=self.name, event="live_let_go", tips=inf["forces"])
            bb[f"twist_live_{self.obj}"] = False
            self._begin_let_go(ctx)
            return
        if live:
            p_h, R_h = U.hand_pose(ctx, self.side)
            self.turn_az0 = self.az_of_hand(ctx, R_h, c, axis)
            self._begin_turn(ctx, from_live=True)
        else:
            self._begin_approach(ctx, first=True)

    def _begin_let_go(self, ctx: SkillContext) -> None:
        """Open a handed-over grip in place (efforts to the floor, digits back to the preshape over 0.3 s, the arm held
        where it is), then the first approach."""
        self._set_phase(ctx, "let_go")
        self._freeze_arm(ctx)
        self._hand_from_now(ctx, self.shape.at(self.release_a), 0.3)
        self.t_let_go = ctx.t

    def _live_grip(self, ctx: SkillContext) -> tuple[bool, list, dict]:
        """(live, reasons, tripod info): the three tips press >= live_N, no other link of the hand touches, the tips
        are on the side wall and their azimuth gap is <= gap_live_deg; a grip handed over by ThreadSeat
        (twist_live_<obj>) needs two tips."""
        ok, inf = U.tripod_state(ctx, self.side, self.obj, self.shape.radius, touch_N=self.live_N)
        n_on = sum(1 for v in inf["forces"].values() if v >= self.live_N)
        why = []
        if n_on < 3:
            why.append(f"{n_on} tips >= {self.live_N} N")
        if inf["others"]:
            why.append("other links: " + ",".join(inf["others"]))
        if inf["rho_mm"] and min(inf["rho_mm"]) < 0.8e3 * self.shape.radius:
            why.append(f"a tip on the top face (rho {min(inf['rho_mm']):.1f} mm)")
        if inf["gap_deg"] > self.gap_live_deg:
            why.append(f"gap {inf['gap_deg']:.0f} deg")
        live = not why or (bool(ctx.blackboard.get(f"twist_live_{self.obj}")) and n_on >= 2 and not inf["others"])
        return live, why, inf

    # -- phase transitions ---------------------------------------------------------------------------------------
    def _start_az(self, wrist_deg: float | None = None) -> float:
        """Where the stroke's pinch starts. Forearm planner: the window's start (lo + margin for unscrewing), so each
        stroke gets the forearm's full range. Scan planner: the stroke centred in the window."""
        w = self.window
        m = min(self.edge_margin_deg, max(0.0, (w["span"] - 30.0) / 2))
        if w.get("planner") == "forearm":
            return U.wrap_deg(w["lo"] + m) if self.direction > 0 else U.wrap_deg(w["hi"] - m)
        usable = max(0.0, w["span"] - 2 * m)
        size = usable if wrist_deg is None else min(float(wrist_deg), usable)
        off = m + 0.5 * (usable - size)
        return U.wrap_deg(w["lo"] + off) if self.direction > 0 else U.wrap_deg(w["hi"] - off)

    def _set_phase(self, ctx: SkillContext, phase: str) -> None:
        self.phase, self.t_phase = phase, ctx.t
        ctx.blackboard["stroke_phase"] = {"approach": "approach", "close": "close", "turn": "loaded",
                                          "release": "release", "back": "back", "done": "done"}.get(phase, phase)
        ctx.blackboard["stroke_T"] = self.stroke_T

    def _hand_from_now(self, ctx: SkillContext, q_goal: dict, T: float) -> None:
        """A hand target track from the commanded hand posture to q_goal over T (no step at a phase change: the
        approach after the plan's pinch stepped every digit to the deepest digit's depth, a 12 N spike)."""
        self.hand_from = U.hand_targets_now(ctx, self.side)
        self.hand_t0, self.hand_T = ctx.t, max(T, 1e-3)
        self.hand_goal = q_goal

    def _hand_blend(self, ctx: SkillContext, q: dict) -> dict:
        s = U.minjerk((ctx.t - getattr(self, "hand_t0", -1e9)) / getattr(self, "hand_T", 1e-3))
        if s >= 1.0 or not getattr(self, "hand_from", None):
            return q
        return {k: (1 - s) * self.hand_from.get(k, v) + s * v for k, v in q.items()}

    def _begin_approach(self, ctx: SkillContext, first: bool) -> None:
        """Hand open, wrist to the pre-grasp at the stroke's start azimuth (first time: from wherever it is)."""
        self._set_phase(ctx, "approach")
        self.az0 = self._start_az(self._plan_stroke(ctx))
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        g = self.wrist_at(ctx, self.az0, self.approach)
        d = float(np.linalg.norm(g.p - w.p))
        T = (0.7 + 2.4 * d) if first else self.return_T
        self.track = U.PoseTrack(w.p, w.R)
        if first and w.p[2] < ctx.scene.table_z + 0.03 < g.p[2]:
            via = np.array([0.5 * (w.p[0] + g.p[0]), min(-0.10, g.p[1] - 0.15), ctx.scene.table_z + 0.20])
            self.track.add(ctx.t, 0.55 * T, p=via, R=U.ex(0.5 * U.rv(g.R @ w.R.T)) @ w.R, label="up")
            self.t_track_end = self.track.add(ctx.t + 0.3 * T, 0.7 * T, p=g.p, R=g.R, label="approach")
        else:
            if first:
                # from a grip on the part (a not-live hand-over): open radially and back off along the axis first
                c, axis = self.frame(ctx)
                self.track.add(ctx.t, 0.35, p=w.p + axis * self.back, label="liftoff")
                self.t_track_end = self.track.add(ctx.t + 0.2, max(T, 0.6), p=g.p, R=g.R, label="approach")
            else:
                self.t_track_end = self.track.add(ctx.t, T, p=g.p, R=g.R, label="approach")
        self.a_track = U.ScalarTrack(-0.3)
        self.a_track.add(ctx.t + max(0.0, T - 0.4), 0.4, self.regrip_open_a)
        self._hand_from_now(ctx, self.shape.at(-0.3), 0.3)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)

    def _begin_close(self, ctx: SkillContext) -> None:
        self._set_phase(ctx, "close")
        ctx.blackboard[f"pinch_a_{self.obj}"] = float(self.a_track.at(ctx.t)) if getattr(self, "a_track", None) else 0.0
        import inspect
        # the re-grip closes like the plan's first pinch (touch_hold toward 1 N per tip, the validated close); a saturated
        # turning grip loads the tips itself in the load phase. The depth-mode grip re-grips at its goal (a 1 N re-grip
        # left the thumb at depth 0.58 there: t5_E5)
        sat = self.grip_mode == "torque" and self.grip_kw.get("mode", "sat") == "sat"
        F_tip = self.pinch_F_N if self.pinch_F_N is not None else (1.0 if sat else self._grip_goal_mean(ctx))
        kw = dict(grip=self.tg.e, close_T=self.close_T, squeeze=self.squeeze, az=self.az0, region_h=self._h(),
                  stiff_arm=1.0, seek_mm_s=self.regrip_seek_mm_s, a_max=self.pinch_a_max, dz=self.grasp_dz, min_tips=self.pinch_min_tips,
                  F_tip_N=F_tip, touch_hold=self.regrip_touch_hold, k_force=0.6 if self.regrip_touch_hold else 2.5,
                  window_s=3.0, home_off=self._regrip_home_off(),
                  home_ki=self.regrip_home_ki, hold_s=self.regrip_hold_s, feel_lost=self.regrip_feel_lost,
                  seek_through_N=self.regrip_seek_through_N,
                  a_start=self._regrip_preclose(), center=self.center_tripod,
                  **({"arrive_mm": self.regrip_arrive_mm} if self.regrip_arrive_mm is not None else {}),
                  **({"home_clip": self.regrip_home_clip} if self.regrip_home_clip is not None else {}),
                  ik_kw=self._regrip_ik_kw(ctx) if self.regrip_branch_ik else None)
        if self.regrip_window_s is not None:
            kw["window_s"] = self.regrip_window_s
        params = inspect.signature(TripodPinch.__init__).parameters
        kw = {k: v for k, v in kw.items() if k in params}
        if self.regrip_memory and getattr(self, "mem", None) is not None:
            az_t = self.az0
            self.pinch = RegripPinch(self.side, self.obj, self.shape, lambda c, st: self._contact_pose(c, az_t, st), **kw)
        else:
            self.pinch = TripodPinch(self.side, self.obj, self.shape, **kw)
        self.pinch.start(ctx)

    def _regrip_preclose(self) -> dict | None:
        """Per-digit seek depths for a re-grip: each digit pre-closed to regrip_preclose short of the depth it closed
        at in the remembered grip (people preshape to the part they just held)."""
        if self.regrip_preclose is None or not getattr(self, "af_mem", None):
            return None
        return {f: float(v) - self.regrip_preclose for f, v in self.af_mem.items()}

    def _regrip_home_off(self):
        """The world offset the re-grip's command starts with: the back phase's homing integral (back_home_ki), else
        the turn's PI offset when regrip_home_carry, else none."""
        off = np.zeros(3)
        if self.back_home_ki > 0 and getattr(self, "back_home", None) is not None:
            off = off + self.back_home
        if self.regrip_home_ki > 0 and self.regrip_home_carry and getattr(self, "home_off", None) is not None:
            off = off + self.home_off
        return off if np.any(off) or self.regrip_home_ki > 0 else None

    def _contact_pose(self, ctx: SkillContext, az: float, standoff: float):
        """The hand pose for a grip at thumb azimuth az: with a remembered grip (regrip_memory), the commanded pose of
        the skill's first grip rotated about the mate's axis to az and raised with the part's thread travel, backed off
        `standoff` up the axis; else the shape's nominal pose."""
        from .kin import Pose
        mem = getattr(self, "mem", None)
        if not (self.regrip_memory and mem is not None):
            return self.wrist_at(ctx, az, standoff)
        c, axis = self.frame(ctx)
        A = self._axis_frame(axis)
        Rz = U.rot_about(np.array([0.0, 0.0, 1.0]), math.radians(az - mem["az"]))
        lid = ctx.scene.obj(self.obj)
        up = float((np.asarray(lid.base, float) - c) @ axis) - mem["h0"]
        rp, rR = mem["rel_cmd"]
        p = c + A @ (Rz @ rp) + axis * (up + standoff)
        return Pose(p, A @ Rz @ rR)

    def _regrip_ik_kw(self, ctx: SkillContext) -> dict:
        """The re-grip's per-tick solve stays in the stroke's IK branch: warm continuation (no canonical restarts), the
        window's margins, the posture the return arrived in as the nominal."""
        if not self._forearm(ctx):
            return {}
        ctx.kin.set_commanded(ctx.cmd.targets)
        q_now = ctx.kin.get([f"{self.side}_{j}" for j in ARM9])
        return {"margin_deg": self.path_margin_deg, "iters": 40, "q_nom": q_now, **self.ik_extra}

    def _grip_goal_mean(self, ctx: SkillContext) -> float:
        if self.grip_mode == "torque":
            from .grip import TwistGrip, TwistGripSpec
            g = TwistGrip(TwistGripSpec(radius=self.shape.radius, ratio=self.ratio, **self.grip_kw),
                          {c_.split("_")[1]: 1.0 for c_ in self.shape.channels}, ctx.dt)
            goal, _ = g.goals(self.torque(ctx))
            return float(np.mean(list(goal.values())))
        return self.tg.goal(3.0)

    def _plan_stroke(self, ctx: SkillContext) -> float:
        """Wrist turn (deg) for this stroke so the plan's stroke count comes out."""
        rem = self.remaining(ctx)
        n_left = max(1, self.n_strokes - self.k)
        target = rem / n_left
        if n_left > 1:
            target = max(target, self.min_turn_deg + 10.0)       # every stroke must count (>= 45 deg productive)
        else:
            target = rem + self.overshoot_deg                      # the last one runs the thread out
        counter = float(ctx.blackboard.get(f"counter_twist_deg_{self.obj}", 0.0))
        wrist = (target - self.roll_gain_deg - counter) / max(1.0 - self.slip_est, 0.4)
        m_ = min(self.edge_margin_deg, max(0.0, (self.window["span"] - 30.0) / 2))
        m_end = m_ if self.edge_margin_end_deg is None else min(float(self.edge_margin_end_deg), m_)
        span_max = self.window["span"] - m_ - m_end
        if self.stroke_deg is not None:
            span_max = min(span_max, self.stroke_deg)
        wrist_c = float(np.clip(wrist, 20.0, span_max))
        self.cur = {"k": self.k + 1, "remaining_deg": rem, "target_deg": target, "wrist_plan_deg": wrist,
                    "wrist_deg": wrist_c, "window_limited": wrist > span_max + 1e-6, "slip_est": self.slip_est,
                    "counter_deg": counter}
        return wrist_c

    def _begin_turn(self, ctx: SkillContext, from_live: bool = False) -> None:
        self._set_phase(ctx, "turn")
        wrist_deg = self._plan_stroke(ctx)
        c, axis = self.frame(ctx)
        if from_live:
            self.az0 = self.turn_az0
        else:
            p_h, R_h = U.hand_pose(ctx, self.side)
            self.az0 = self.az_of_hand(ctx, R_h, c, axis)          # where the re-grip actually closed
        ctx.kin.set_commanded(ctx.cmd.targets)
        self.path = None
        if self._forearm(ctx):
            # the arm's path for the whole turn from the commanded posture (the forearm turns the part); its length is
            # the room this stroke has
            self.path = turn_path(ctx.kin, self.side, np.asarray(ctx.cmd.targets, float), c, axis,
                                  self.direction * (wrist_deg + 2.0), margin_deg=self.path_margin_deg, weights=self.path_w,
                                  guard=self.guard, budget=self.joint_budget)
            room = abs(self.path[-1][0])
            if room < wrist_deg:
                self.cur["path_limited"] = True
                self.cur["path_edge"] = self.path[-1][4]
            wrist_deg = float(max(5.0, min(wrist_deg, room - 1.0)))
            ctx.kin.set_commanded(ctx.cmd.targets)
        elif from_live:
            w = self.window
            room = (w["hi"] - (self.az0 if self.az0 >= w["lo"] else self.az0 + 360)) if self.direction > 0 \
                else ((self.az0 if self.az0 <= w["hi"] else self.az0 - 360) - w["lo"])
            wrist_deg = float(np.clip(wrist_deg, 10.0, max(10.0, room - 3.0)))
        self.cur["wrist_deg"] = wrist_deg
        self.az_track = U.ScalarTrack(self.az0)
        if self.path is not None:
            T = max(0.45, wrist_deg / max(self.turn_rate, 1.0))
        else:
            T = self.stroke_T * max(0.6, wrist_deg / 100.0)             # ~140 deg/s wrist, human unscrewing pace
        self.t_load_end = ctx.t + self.load_T
        self.t_turn_end = self.az_track.add(self.t_load_end, T, self.az0 + self.direction * wrist_deg)
        ctx.blackboard["stroke_T"] = T + self.load_T
        p_h, R_h = U.hand_pose(ctx, self.side)
        _, R_o = U.object_pose(ctx, self.obj)
        self.cur.update(t0=ctx.t, rem0=self.remaining(ctx), R_h0=R_h, R_o0=R_o, axis0=axis, F_tips=[], af_hist=[],
                        off_mm=[], a_turn=None, T_turn=T, torque=self.torque(ctx))
        self.a_hold = float(ctx.blackboard.get(f"pinch_a_{self.obj}", 1.0 + self.squeeze))
        self.af = dict(ctx.blackboard.get(f"pinch_af_{self.obj}") or {c_.split("_")[1]: self.a_hold for c_ in self.shape.channels})
        if self.grip_mode == "torque":
            from .grip import TwistGrip, TwistGripSpec
            self.tgrip = TwistGrip(TwistGripSpec(radius=self.shape.radius, ratio=self.ratio, **self.grip_kw),
                                   self.af, ctx.dt)
        self.q_contact = ctx.blackboard.get(f"q_contact_{self.obj}") or ctx.hands[self.side].measured(ctx.obs)
        A = self._axis_frame(axis)
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        lid = ctx.scene.obj(self.obj)
        self.tf = {"rel_cmd": (A.T @ (w.p - c), A.T @ w.R), "rel_m": (A.T @ (p_h - c), A.T @ R_h),
                   "h0": float((np.asarray(lid.base, float) - c) @ axis), "int_p": np.zeros(3), "int_w": np.zeros(3),
                   "adm": np.zeros(3), "c0": np.asarray(c, float).copy(), "axis0": np.asarray(axis, float).copy()}
        if not getattr(self, "af_mem", None):
            af_c = ctx.blackboard.get(f"pinch_af_{self.obj}")
            if af_c:
                self.af_mem = {k_: float(v_) for k_, v_ in af_c.items()}
        if getattr(self, "mem", None) is None:
            ok_, inf_ = U.tripod_state(ctx, self.side, self.obj, self.shape.radius)
            if ok_:                                    # remember a grip that is a real tripod
                self.mem = {"rel_cmd": self.tf["rel_cmd"], "az": float(self.az0), "h0": self.tf["h0"]}
        self.tg.update({})
        self.slip_hist = []
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_comply if self.comply else self.stiff)
        ctx.cmd.stiff(f"{self.side}_hand", self.stiff_hand)
        ctx.mark(skill=self.name, event="turn", **{k: v for k, v in self.cur.items()
                                                   if k in ("k", "remaining_deg", "target_deg", "wrist_deg", "slip_est",
                                                            "counter_deg", "window_limited", "path_limited", "torque")})

    def _slipping(self, ctx: SkillContext, az_cmd: float) -> bool:
        """The part lags the hand: over the last 0.1 s the hand turned about the axis faster than the part by more
        than slip_deg_s (measured hand pose and the part's published thread angle)."""
        c, axis = self.frame(ctx)
        _, R_h = U.hand_pose(ctx, self.side)
        a_h = self.direction * math.degrees(U.angle_about(self.cur["R_h0"], R_h, axis))
        a_p = self._part_angle(ctx)
        t = ctx.t
        self.slip_hist.append((t, a_h, a_p))
        while self.slip_hist and self.slip_hist[0][0] < t - 0.1 - 1e-9:
            self.slip_hist.pop(0)
        if len(self.slip_hist) < 4:
            return False
        t0, h0, p0 = self.slip_hist[0]
        dt = max(t - t0, 1e-3)
        lag = ((a_h - h0) - (a_p - p0)) / dt
        thr = float((self.grip_kw or {}).get("slip_deg_s", 40.0))
        return bool(lag > thr and (a_h - h0) / dt > 10.0)

    def _end_turn(self, ctx: SkillContext) -> None:
        """Measure the stroke: object turn, wrist turn about the axis, slip, tip forces."""
        c = self.cur
        _, R_h = U.hand_pose(ctx, self.side)
        wrist_meas = self.direction * math.degrees(U.angle_about(c["R_h0"], R_h, c["axis0"]))
        cap_meas = c["rem0"] - self.remaining(ctx)
        counter = c["counter_deg"]
        drive = wrist_meas + self.roll_gain_deg + counter
        ratio = cap_meas / drive if drive > 5 else None
        if ratio is not None and cap_meas > 10:
            self.slip_est = float(np.clip(0.5 * self.slip_est + 0.5 * (1.0 - ratio), 0.0, 0.6))
        F = np.array(c["F_tips"]) if c["F_tips"] else np.zeros((0, 3))
        AF = np.array(c["af_hist"]) if c["af_hist"] else np.zeros((0, 3))
        rec = {"k": c["k"], "t0": c["t0"], "t1": ctx.t, "target_deg": c["target_deg"], "wrist_plan_deg": c["wrist_deg"],
               "wrist_meas_deg": wrist_meas, "object_deg": cap_meas, "slip": (1.0 - ratio) if ratio is not None else None,
               "slip_est_next": self.slip_est, "window_limited": c["window_limited"], "counter_deg": counter,
               "path_limited": c.get("path_limited", False), "path_edge": c.get("path_edge"), "torque": c.get("torque"),
               "tip_N_mean": F.mean(0).tolist() if len(F) else None, "tip_N_max": F.max(0).tolist() if len(F) else None,
               "tip_N_min": F.min(0).tolist() if len(F) else None,
               "depth_start": AF[0].tolist() if len(AF) else None, "depth_end": AF[-1].tolist() if len(AF) else None,
               "track_off_mm_max": float(np.max(c["off_mm"])) if c["off_mm"] else None,
               "effort": self.tg.e, "F_goal": (self.tgrip.diag.get("goal") if self.tgrip is not None else self.tg.F_goal),
               "reflexes": (self.tgrip.n_reflex if self.tgrip is not None else None),
               "productive": cap_meas >= self.min_turn_deg}
        ctx.mark(skill=self.name, event="stroke", **{k: v for k, v in rec.items() if k not in ("t0",)})
        rec["ticks"] = c.get("ticks", [])
        self.strokes.append(rec)
        if cap_meas < 10.0:
            self.failed_strokes += 1
            self.tg.e = min(1.0, self.tg.e * 1.5)
        else:
            self.failed_strokes = 0                      # consecutive failures end the skill, not the run's total

    def _begin_release(self, ctx: SkillContext) -> None:
        self._set_phase(ctx, "release")
        self.a_track = U.ScalarTrack(self.a_hold)
        self.a_track.add(ctx.t, self.release_unload_T, 1.0)   # unload the preload in the rolled grip (no drag back)
        # then open to the preshape only: with the fingers along the cap a full opening (-0.3) extends them into the
        # mate's shoulder (RightHandIndex3 on the bottle at 40 N during a release); the lift comes next
        self.a_track.add(ctx.t + 0.8 * self.release_unload_T, self.release_open_T, self.release_a)
        self.roll_hold = self.cur.get("roll_end", 0.0)
        self.af_release = dict(self.af)
        # the turn's per-digit efforts are kept while the depths unload (a saturated grip given 0.3 effort before its
        # targets came back would squeeze 5x harder for a tick)
        self.e_release = {ch: float(ctx.cmd.grip[GRIPS.index(ch)]) for ch in self.shape.channels}
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)

    def _begin_back(self, ctx: SkillContext) -> None:
        self._set_phase(ctx, "back")
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        az_now = self.az_track.x_end
        self.k += 1
        self.az0_prev = az_now
        self.az0 = self._start_az(self._plan_stroke(ctx))
        c, axis = self.frame(ctx)
        self.back_path = None
        if self._forearm(ctx):
            # the return runs the forearm back (the rubric's return twist): a path from the commanded posture to the
            # next start azimuth, the hand lifted `back` along the axis on the way and coming down to the pre-grasp
            d_back = U.wrap_deg(self.az0 - az_now)
            if self.direction > 0 and d_back > 0:
                d_back -= 360.0
            elif self.direction < 0 and d_back < 0:
                d_back += 360.0
            self.back_path = turn_path(ctx.kin, self.side, np.asarray(ctx.cmd.targets, float), c, axis, d_back,
                                       margin_deg=self.path_margin_deg, weights=self.path_w, tol_mm=6.0, tol_deg=6.0,
                                       comfort={}, guard=self.guard if self.back_guard else None)
            ctx.kin.set_commanded(ctx.cmd.targets)
            reach = self.back_path[-1][0]
            self.back_blend = None
            if abs(reach) < abs(d_back) - 2.0 and self.back_window:
                alt = self._back_path_window(ctx, az_now, c, axis, d_back)
                if alt is not None and abs(alt[0][-1][0]) > abs(reach) + 2.0:
                    ctx.mark(skill=self.name, event="back_window", reach_cmd=round(float(reach), 1),
                             reach_win=round(float(alt[0][-1][0]), 1), d_back=round(float(d_back), 1),
                             blend_deg=round(max(abs(math.degrees(v)) for v in alt[1].values()), 1))
                    self.back_path, self.back_blend = alt
                    reach = self.back_path[-1][0]
            if abs(reach) < abs(d_back) - 2.0:
                # the window's start is not on this posture's path (a keep-out / comfort band ends it first: the
                # midline re-grips stalled 15 mm high on the cap top): the next stroke starts where the
                # return can go
                ctx.mark(skill=self.name, event="start_moved", az_from=self.az0, az_to=U.wrap_deg(az_now + reach),
                         edge=self.back_path[-1][4])
                d_back = reach
                self.az0 = U.wrap_deg(az_now + reach)
            self.back_d = d_back
            self.back_t0 = ctx.t
            self.back_home = np.zeros(3) if not getattr(self, "keep_back_home", False) else getattr(self, "back_home", np.zeros(3))
            # the open hand turns back at <= back_rate (a 120 deg return in 0.7 s gave 3 m/s wrist peaks)
            self.back_T = max(self.return_T, abs(d_back) / max(self.back_rate, 1.0))
            g_end = self._contact_pose(ctx, az_now, 0.0)
            self.back_off = (w.p - g_end.p, U.rv(w.R @ g_end.R.T))       # the commanded pose vs the contact pose
            self.t_track_end = ctx.t + self.back_T
            self.az_back0 = az_now
        else:
            g_off = self.wrist_at(ctx, az_now, self.back)
            g_pre = self.wrist_at(ctx, self.az0, self.approach)
            self.track = U.PoseTrack(w.p, w.R)
            self.track.add(ctx.t, 0.3, p=g_off.p, R=g_off.R, label="liftoff")
            self.t_track_end = self.track.add(ctx.t + 0.15, self.return_T, p=g_pre.p, R=g_pre.R, label="back")
        # the hand opens wide once it is lifted (a preshape thumb came down on the cap's top face and stalled the
        # re-grip 15 mm high), and the re-grip's seek starts from that opening
        self.a_track = U.ScalarTrack(self.release_a)
        self.a_track.add(ctx.t + (self.t_track_end - ctx.t) * 0.35, 0.3, self.regrip_open_a)

    def _back_path_window(self, ctx: SkillContext, az_now: float, c, axis, d_back: float):
        """(path, blend): the return path from the stroke window's own posture at az_now (its nearest 10-deg sample,
        turned the few degrees to az_now), and the offset {joint: rad} of the commanded posture from it (faded out
        during the return); None when the window has no postures."""
        qa = (self.window or {}).get("q_at") or {}
        if not qa:
            return None
        names = [f"{self.side}_{j}" for j in ARM9]
        kin = ctx.kin
        kin.set_commanded(ctx.cmd.targets)
        q_c = kin.get(names)
        full = dict(zip(kin.actuator_names, np.asarray(ctx.cmd.targets, float)))
        k_near = min(qa, key=lambda k: abs(U.wrap_deg(k - az_now)))
        q0 = {**full, **qa[k_near]}
        kw = dict(margin_deg=self.path_margin_deg, weights=self.path_w, tol_mm=6.0, tol_deg=6.0, comfort={})
        d_pre = U.wrap_deg(az_now - k_near)
        if abs(d_pre) > 0.5:
            pre = turn_path(kin, self.side, q0, c, axis, d_pre, **kw)
            q0 = {**full, **pre[-1][1]}
        alt = turn_path(kin, self.side, q0, c, axis, d_back, guard=self.guard if self.back_guard else None, **kw)
        kin.set_commanded(ctx.cmd.targets)
        blend = {k: float(q_c[k] - alt[0][1][k]) for k in alt[0][1] if k in q_c}
        return alt, blend

    def _back_pose(self, ctx: SkillContext, t: float):
        """Forearm return: the shape's pose at the azimuth travelled back, lifted along the axis (up `back` and down
        to the approach standoff), with the release pose's offset from the shape's pose faded out over the first 40 %."""
        u = (t - self.back_t0) / max(self.back_T, 1e-3)
        # lift off along the axis first, then turn back (the open fingers sweep round the mate's neck otherwise)
        s_az = U.minjerk((u - 0.25) / 0.75)
        az = self.az_back0 + s_az * self.back_d
        lift = self.back * U.minjerk(u / 0.35) + (self.approach - self.back) * U.minjerk((u - 0.4) / 0.6)
        g = self._contact_pose(ctx, az, lift)
        fade = 1.0 - U.minjerk(u / 0.4)
        dp, dw = self.back_off
        home = getattr(self, "home_off", None) if (self.regrip_home_ki > 0 and self.regrip_home_carry) else None
        home = np.zeros(3) if home is None else home
        if self.back_home_ki > 0:
            # homing on the measured hand while it is free (the Reach's ArmDriver does this before the first pinch;
            # without it the re-grip landed by the arm's sag, 4-10 mm off, and closed on the thumb alone)
            p_m, _ = U.hand_pose(ctx, self.side)
            if u > 0.3 and not U.hand_links_on(ctx, self.side, self.obj, 0.05):
                e = (g.p + fade * dp) - p_m               # where the hand should be minus where it is
                self.back_home = U.clip_norm(self.back_home + self.back_home_ki * ctx.dt * e, 0.015)
            home = home + self.back_home
        return az, g.p + fade * dp + (1.0 - fade) * home, U.ex(fade * np.asarray(dw)) @ g.R, s_az

    # -- the tick --------------------------------------------------------------------------------------------------
    def step(self, ctx: SkillContext) -> Status:
        t = ctx.t
        ph = self.phase
        if ph == "failed":
            return Status.FAILED
        if ph == "let_go":
            U.apply_targets(ctx, self._hand_blend(ctx, self.shape.at(self.release_a)))
            floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
            U.set_efforts(ctx, self.shape.channels, floor)
            U.set_efforts(ctx, self.shape.idle, 0.1)
            if (t - self.t_let_go >= 0.3 and not U.hand_links_on(ctx, self.side, self.obj, 0.05)) or t - self.t_let_go >= 0.8:
                self._begin_approach(ctx, first=True)
            return Status.RUNNING
        if ph in ("approach", "back"):
            if ph == "back" and self.back_path is not None:
                az, p, R, s_az = self._back_pose(ctx, t)
                q_seed = path_q(self.back_path, s_az * self.back_d)
                if self.back_blend is not None:
                    # the arm's posture moves from the stroke's end posture to the window's over the first 60 % of
                    # the return (the lift and the start of the turn back), with the hand free
                    u_ = (t - self.back_t0) / max(self.back_T, 1e-3)
                    fade_ = 1.0 - U.minjerk(u_ / 0.6)
                    q_seed = {k: v + fade_ * self.back_blend.get(k, 0.0) for k, v in q_seed.items()}
                sol = self._free_solve(ctx, q_seed, p, R)
            else:
                p, R = self.track.at(t)
                az = self.az0
                sol = self._solve(ctx, self.az0, p, R, free=True)
            if self.comply:
                self._apply_arm(ctx, sol.targets, self.comply_rate_deg_s)
            else:
                U.apply_targets(ctx, sol.targets)
            sync_driver(ctx, self.side, p, R, sol)
            a = self.a_track.at(t)
            U.apply_targets(ctx, self._hand_blend(ctx, self.shape.at(a)))
            U.set_efforts(ctx, self.shape.channels, 0.3)
            U.set_efforts(ctx, self.shape.idle, 0.1)
            if t >= self.t_track_end - 0.05:
                self._begin_close(ctx)
            return Status.RUNNING
        if ph == "close":
            st = self.pinch.step(ctx)
            if st == Status.DONE:
                self._begin_turn(ctx)
            elif st == Status.FAILED:
                self.failed_strokes += 1
                if self.failed_strokes > self.max_failed:
                    return Status.FAILED
                self._begin_back_after_miss(ctx)
            return Status.RUNNING
        if ph == "turn":
            az = self.az_track.at(t)
            if self.lag_max_deg is not None and t > self.t_load_end:
                # closed-loop progress: the command runs at most lag_max ahead of the hand's measured turn about the
                # axis (a command 20 deg ahead at the stroke's end kept turning the gripping hand during the release
                # and ripped the bottle out of the real left hold)
                _, R_hm = U.hand_pose(ctx, self.side)
                meas = self.direction * math.degrees(U.angle_about(self.cur["R_h0"], R_hm, self.cur["axis0"]))
                ahead = self.direction * (az - self.az0) - meas
                if ahead > self.lag_max_deg:
                    az = self.az0 + self.direction * (meas + self.lag_max_deg)
                self.cur["lag_deg"] = round(float(ahead), 1)
            u = (t - self.t_load_end) / max(self.t_turn_end - self.t_load_end, 1e-3)
            roll = U.minjerk(u) * self.direction * self.roll_amp if self.roll else None
            self.cur["roll_end"] = roll
            p_cmd, R_cmd = self._turn_goal(ctx, az)
            if self.path is not None:
                sol = self._path_solve(ctx, path_q(self.path, az - self.az0), p_cmd, R_cmd, iters=2)
            else:
                sol = self._solve(ctx, az, p_cmd, R_cmd)
            rate = self.arm_rate_deg_s if self.arm_rate_deg_s is not None else (self.comply_rate_deg_s if self.comply else None)
            dq_max = math.radians(self._apply_arm(ctx, sol.targets, rate))
            sync_driver(ctx, self.side, p_cmd, R_cmd, sol)
            tips = U.tip_forces(ctx, self.side, self.obj)
            if self.tgrip is not None:
                slipping = t >= self.t_load_end and self._slipping(ctx, az)
                self.af = self.tgrip.update(t, tips, self.torque(ctx), slipping=slipping)
                goal_max = max(self.tgrip.diag["goal"].values())
                e = float(np.clip(6.0 * goal_max / self.tg.F_max_tip, max(self.tg.floor, 0.3), 1.0))
                F_goal = self.tgrip.diag["goal"]
                ef = self.tgrip.efforts()
            else:
                ef = None
                e, F_goal = self.tg.e, self.tg.F_goal
                k_f = self.k_force_load if t < self.t_load_end else self.k_force
                for f in self.af:
                    F_f = tips.get(f, 0.0)
                    if F_f >= 0.3:
                        step = k_f * ctx.dt * math.log(F_goal / max(F_f, 0.1))
                        self.af[f] = float(np.clip(self.af[f] * math.exp(step), 0.3, self.pinch_a_max))
                    else:
                        self.af[f] = float(min(self.pinch_a_max, self.af[f] + self.a_lost_rate * ctx.dt))
            q_hand = U.hand_targets_per_finger(self.shape, self.af, roll=roll)
            if self.tang_ff > 0:
                # the tangential pre-load leads the turn: ramped in over the last 0.15 s of the load phase (the pads
                # take the cap's load before the wrist moves), held through the turn, gone at the release
                ramp = U.minjerk((t - (self.t_load_end - 0.15)) / 0.15)
                if ramp > 0:
                    c_, axis_ = self.frame(ctx)
                    share = self.tang_ff * self.torque(ctx) / (3.0 * self.shape.radius) * ramp
                    ff = tangential_feedforward(ctx, self.side, c_, axis_, self.direction,
                                                {f: share * self.tang_ff_w.get(f, 1.0) for f in ("thumb", "index", "middle")},
                                                stiffness_hand=self.stiff_hand)
                    for k_, dq_ in ff.items():
                        if k_ in q_hand:
                            q_hand[k_] += dq_
                    self.cur["ff_mid_abd_deg"] = math.degrees(ff.get(f"{self.side}_middle_mcp_abd", 0.0))
            U.apply_targets(ctx, q_hand)
            if ef is not None:
                for ch in self.shape.channels:
                    ctx.cmd.effort(ch, ef.get(ch.split("_")[1], e))
                e = max(ef.values())
            else:
                U.set_efforts(ctx, self.shape.channels, e)
            U.set_efforts(ctx, self.shape.idle, 0.1)
            self.cur["F_tips"].append([tips.get(f, 0.0) for f in ("thumb", "index", "middle")])
            self.cur["af_hist"].append([self.af.get(f, 0.0) for f in ("thumb", "index", "middle")])
            self.cur.setdefault("ticks", []).append({"t": round(t, 3), "F": [round(tips.get(f, 0.0), 2) for f in ("thumb", "index", "middle")],
                                                     "af": [round(self.af.get(f, 0.0), 3) for f in ("thumb", "index", "middle")],
                                                     "off_mm": round(self.cur["off_mm"][-1], 2), "err_mm": round(self.cur.get("track_err_mm", 0.0), 2),
                                                     "e": round(e, 2), "roll": None if roll is None else round(roll, 2),
                                                     "ik_mm": round(1e3 * sol.pos_err_m, 2), "dq_deg": round(math.degrees(dq_max), 2),
                                                     "az": round(az - self.az0, 1), "part": round(self._part_angle(ctx), 1),
                                                     "lim": list(getattr(sol, "at_limit", []) or []),
                                                     "ff": round(self.cur.get("ff_mid_abd_deg", 0.0), 2),
                                                     "Fnet": self.cur.get("Fnet"), "lag": self.cur.get("lag_deg")})
            if self.finished(ctx):
                self._end_turn(ctx)
                self.strokes[-1]["finished"] = True
                if self.direction > 0:
                    # the part is free in the hand: lift it off its mate with the same grip (people lift the loose cap
                    # as they turn it off), then keep the grip for the next skill. The hand-over to a carry right on
                    # the neck dropped the freed cap back onto the thread, which re-caught it (seeds 0 / 11)
                    if self.lift_off_m > 0:
                        if self.lift_freeze:
                            self._freeze_arm(ctx)
                        self._begin_lift(ctx)
                        return Status.RUNNING
                    self._hand_over_live(ctx)
                    self._set_phase(ctx, "done")
                    return Status.DONE
                self._begin_release(ctx)
                self.release_then_done = True
                return Status.RUNNING
            caught_up = self.lag_max_deg is None or self.cur.get("lag_deg", 0.0) <= 3.0 or t >= self.t_turn_end + 1.0
            if t >= self.t_turn_end + 0.05 and caught_up:
                self._end_turn(ctx)
                if not self.regrasp:
                    return Status.DONE
                self.release_then_done = False
                if self.lag_max_deg is not None:
                    self._freeze_arm(ctx)                  # no catch-up motion while the hand lets go
                self._begin_release(ctx)
            return Status.RUNNING
        if ph == "lift":
            p, R = self.track.at(t)
            if self._forearm(ctx):
                ctx.kin.set_commanded(ctx.cmd.targets)
                sol = self._path_solve(ctx, ctx.kin.get([f"{self.side}_{j}" for j in ARM9]), p, R)
            else:
                sol = U.solve_arm(ctx, self.side, p, R)
            U.apply_targets(ctx, sol.targets)
            sync_driver(ctx, self.side, p, R, sol)
            tips = U.tip_forces(ctx, self.side, self.obj)
            if self.tgrip is not None:
                self.af = self.tgrip.update(t, tips, 0.02, slipping=False)   # no turning load: the per-tip floor
                ef = self.tgrip.efforts()
                U.apply_targets(ctx, U.hand_targets_per_finger(self.shape, self.af, roll=self.cur.get("roll_end") if self.roll else None))
                if ef is not None:
                    for ch in self.shape.channels:
                        ctx.cmd.effort(ch, ef.get(ch.split("_")[1], 0.05))
            if t >= self.t_track_end:
                self.phase = "turn"                      # _hand_over_live hands over a grip that is turning / lifting
                self._hand_over_live(ctx)
                self._set_phase(ctx, "done")
                return Status.DONE
            return Status.RUNNING
        if ph == "release":
            a = self.a_track.at(t)
            if a > 1.0:                                   # unload from the held per-finger depths, in the rolled grip
                u = (a - 1.0) / max(self.a_hold - 1.0, 1e-3)
                q = U.hand_targets_per_finger(self.shape, {f: 1.0 + u * (v - 1.0) for f, v in self.af_release.items()},
                                              roll=self.roll_hold if self.roll else None)
            elif self.release_keep_roll and self.roll and self.roll_hold:
                q_c = self.shape.at(1.0)
                q_rc = U.rolled_at(self.shape, 1.0 + 1e-6, self.roll_hold)
                q_o = self.shape.at(a)
                u = (1.0 - a) / max(1.0 - self.release_a, 1e-3)
                fade = U.minjerk((u - 0.5) / 0.5)
                q = {k: q_o[k] + (1.0 - fade) * (q_rc.get(k, q_c[k]) - q_c[k]) for k in q_o}
            else:
                q = self.shape.at(a)
            U.apply_targets(ctx, q)
            if a > 1.0:
                for ch, e_ in getattr(self, "e_release", {}).items():
                    ctx.cmd.effort(ch, min(e_, 0.3))
            else:
                U.set_efforts(ctx, self.shape.channels, 0.3)
            ctx.cmd.stiff(f"{self.side}_hand", 1.0)
            tips = U.tip_forces(ctx, self.side, self.obj)
            # free of the part before the return turns the hand back: any hand link still on it dragged the cap back
            # 12 deg in a release gap (the rubric allows 10: r2L_h45_comply06); wait up to release_wait_s
            on_part = U.hand_links_on(ctx, self.side, self.obj, 0.05) if self.release_free_all else tips
            if t >= self.a_track.t_end and (not on_part or t >= self.a_track.t_end + self.release_wait_s):
                ctx.blackboard[f"twist_live_{self.obj}"] = False
                if getattr(self, "release_then_done", False):
                    self._set_phase(ctx, "done")
                    return Status.DONE
                if self.k + 1 >= max(2 * self.n_strokes + 2, self.max_strokes):
                    ctx.mark(skill=self.name, event="too_many_strokes")
                    return Status.FAILED
                self._begin_back(ctx)
            return Status.RUNNING
        return Status.RUNNING

    def _freeze_arm(self, ctx: SkillContext) -> None:
        """Arm targets = the measured arm posture (the command stops where the hand is)."""
        jn = ctx.info["joint_names"]
        q = np.asarray(ctx.obs["qpos"], float)
        tg = {f"{self.side}_{j}": float(q[jn.index(f"{self.side}_{j}")]) for j in ARM9 if f"{self.side}_{j}" in jn}
        U.apply_targets(ctx, tg)
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        sync_driver(ctx, self.side, w.p, w.R, SimpleNamespace(targets=tg, pos_err_m=0.0, rot_err_rad=0.0, ok=True))

    def _begin_lift(self, ctx: SkillContext) -> None:
        """Lift the freed part lift_off_m along the mate's axis over lift_T with the turning grip held."""
        self.phase, self.t_phase = "lift", ctx.t
        c, axis = self.frame(ctx)
        ctx.kin.set_commanded(ctx.cmd.targets)
        w = ctx.kin.wrist(self.side)
        self.track = U.PoseTrack(w.p, w.R)
        self.t_track_end = self.track.add(ctx.t, self.lift_T, p=w.p + axis * self.lift_off_m, label="lift_off")
        ctx.mark(skill=self.name, event="lift_off", m=self.lift_off_m)

    def _begin_back_after_miss(self, ctx: SkillContext) -> None:
        self.a_track = U.ScalarTrack(0.0)
        self.az_track = U.ScalarTrack(self.az0)
        self._begin_back(ctx)
        self.k -= 1                                      # a missed pinch is not a stroke

    def _hand_over_live(self, ctx: SkillContext) -> bool:
        """Leave a live grip on the part for the next skill (PinchCarry lifting the freed cap): the grasp transform and
        per-digit depths and efforts it continues from (a stale pinch_af, the last re-grip's, let the freed cap drop at
        the first carry tick: R_unscrew ended by the plan's thread_free `until`, PinchCarry 'lost' 0.25 s
        later)."""
        if getattr(self, "phase", None) != "turn" or not getattr(self, "af", None):
            return False
        tips = U.tip_forces(ctx, self.side, self.obj)
        if sum(1 for v in tips.values() if v >= 0.3) < 2:
            return False
        bb = ctx.blackboard
        # the digits' current targets and efforts, so the next grip continues from them without a step (handing over
        # contact depth + 0.3 under the carry's 0.3 effort stepped the thumb's IP 11 deg open and the efforts 6x:
        # the freed cap was squeezed off and re-caught the thread in 2 of 3 runs)
        af = dict(self.af)
        bb[f"pinch_e_{self.obj}"] = {ch.split("_")[1]: float(ctx.cmd.grip[GRIPS.index(ch)]) for ch in self.shape.channels}
        bb[f"pinch_stiff_{self.obj}"] = float(ctx.cmd.stiffness[STIFF.index(f"{self.side}_hand")])   # PinchGrip(stiff_ramp)
        bb[f"twist_live_{self.obj}"] = True
        bb[f"grasp_T_{self.obj}"] = U.grasp_transform(ctx, self.side, self.obj)
        bb[f"grasp_Tc_{self.obj}"] = U.grasp_transform_cmd(ctx, self.side, self.obj)
        bb[f"pinch_af_{self.obj}"] = af
        bb[f"pinch_a_{self.obj}"] = float(max(af.values()))
        bb[f"pinch_shape_{self.obj}"] = self.shape
        bb.pop(f"pinch_grip_{self.obj}", None)               # no stale PinchGrip from an earlier carry
        ctx.mark(skill=self.name, event="live_handover", tips=tips, af=af)
        return True

    def stop(self, ctx: SkillContext) -> None:
        if self.direction > 0 and getattr(self, "phase", None) == "turn":
            try:                                              # ended by the plan's `until` (thread free) mid-turn
                if not U.thread_remaining_deg(ctx, self.obj, self.direction):
                    self._hand_over_live(ctx)
            except Exception:
                pass
        ctx.blackboard["stroke_phase"] = "idle"
        ctx.blackboard[f"twist_summary_{self.obj}"] = {
            "n_strokes": len(self.strokes), "n_productive": sum(1 for s in self.strokes if s["productive"]),
            "slips": [s["slip"] for s in self.strokes], "window": {k: v for k, v in (self.window or {}).items()
                                                                   if k not in ("feasible", "q_at", "q_mid")}}


# ---- CounterTwist ----------------------------------------------------------------------------------------------------
class CounterTwist(Skill):
    """The holding hand turns the mate against the other hand's stroke (people turn the bottle clockwise while the
    other hand turns the cap anticlockwise), following blackboard["stroke_phase"] (TwistStrokes): on "loaded" the
    object is turned by `deg` about its axis against the lid's turn (`direction` = the lid's: +1 unscrew), over the
    stroke's time; it is held there while the other hand is still on ("release") and turned back over `return_T` once
    that hand is off ("back" / "approach" / "idle" / "done"). blackboard[f"counter_twist_deg_{lid}"] announces
    `deg * announce_frac` so TwistStrokes sizes its wrist share (set announce_frac to the measured transfer).

    Two ways to run:
    * ride=True (the real left arm): alongside the Present / Carry that holds the same object, in its own lane;
      it claims nothing and adds the turns to the arm driver's object track (reach.ArmDriver, object mode), so the hold
      keeps its closed loop on the measured object pose, its keep-outs, its bounded joint accelerations and its
      brace (Present's stiff_arm); the hold's Hold (palm seat, grip regulator) is untouched.
    * ride=False (the original): claims the arm and solves it every tick from the grasp transform (unit-tested, used by
      the rig harness)."""
    name = "counter_twist"

    def __init__(self, side: str, obj: str, axis_fn: Callable[[SkillContext], tuple] | None = None, deg: float = 30.0,
                 *, lid: str | None = None, return_T: float = 0.5, gain: float = 0.3, trunk: bool = False,
                 ride: bool = False, direction: int = +1, announce_frac: float = 1.0, turn_frac: float = 1.0,
                 max_turns: int | None = None):
        self.side, self.obj, self.axis_fn, self.deg, self.lid = side, obj, axis_fn, float(deg), lid
        self.return_T, self.gain, self.trunk, self.ride = return_T, gain, trunk, ride
        self.direction, self.announce_frac, self.turn_frac, self.max_turns = int(direction), announce_frac, turn_frac, max_turns
        self.claims = () if ride else (f"{side}_arm",) + (("trunk",) if trunk else ())

    def start(self, ctx: SkillContext) -> None:
        bb = ctx.blackboard
        self.ang = U.ScalarTrack(0.0)
        self.last_phase = None
        self.loaded = False
        self.n_turns = 0
        self.corr = np.zeros(3)
        self.t_corr = ctx.t
        self.applied = 0.0                       # ride: degrees of turn already added to the driver's track
        self.turns: list = []                    # ride: per-stroke log (commanded / measured turn)
        if self.ride:
            from .reach import ArmDriver
            self.drv = ArmDriver.of(ctx, self.side)
            self.p0, self.R0 = U.object_pose(ctx, self.obj)
        else:
            U.claim_arm(ctx, self.side, self)
            self.p_rel, self.R_rel = U.grasp_transform_cmd(ctx, self.side, self.obj)
            self.p0, self.R0 = U.object_pose(ctx, self.obj)                  # the presented pose to keep
        if self.lid is not None:
            bb[f"counter_twist_deg_{self.lid}"] = self.deg * self.announce_frac

    def _axis(self, ctx: SkillContext) -> np.ndarray:
        if self.axis_fn is not None:
            return U.unit(self.axis_fn(ctx)[1])
        return U.unit(ctx.scene.obj(self.obj).axis)

    def _yaw(self, ctx: SkillContext) -> float:
        """The object's measured turn about its axis since start (deg)."""
        _, R_o = U.object_pose(ctx, self.obj)
        dR = R_o @ self.R0.T
        ax = self._axis(ctx)
        w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        return math.degrees(math.atan2(0.5 * float(w @ ax), 0.5 * (float(np.trace(dR)) - 1.0)))

    def _phase(self, ctx: SkillContext) -> None:
        t = ctx.t
        bb = ctx.blackboard
        phase = bb.get("stroke_phase")
        if phase == "loaded" and not self.loaded and (self.max_turns is None or self.n_turns < self.max_turns):
            self.loaded = True
            self.n_turns += 1
            T = float(bb.get("stroke_T", 0.7)) * float(self.turn_frac)
            self.ang.add(t, T, self.ang.x_end - self.direction * self.deg)      # against the lid's turn
            self._ride_segment(ctx, T)
            self.turns.append({"k": self.n_turns, "t": round(t, 3), "yaw0": round(self._yaw(ctx), 2)})
        elif phase in ("back", "approach", "idle", "done", None) and self.loaded:
            self.loaded = False
            self.ang.add(t, self.return_T, 0.0)                         # back, only once the other hand is off
            self._ride_segment(ctx, self.return_T)
            if self.turns:
                self.turns[-1]["yaw_peak"] = round(self._yaw(ctx), 2)
                ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="counter_turn", **self.turns[-1])

    def _ride_segment(self, ctx: SkillContext, T: float) -> None:
        """ride: the change of the wanted angle as one minimum-jerk segment on the held object's track (segments
        superpose with the holder's, so the turn blends into the hold)."""
        if not self.ride:
            return
        drv = self.drv
        if drv.mode != "object" or drv.obj != self.obj or drv.track is None:
            return
        d = self.ang.x_end - self.applied
        if abs(d) > 1e-4:
            drv.track.add_delta(ctx.t, T, dR=self._axis(ctx) * math.radians(d), label="counter")
            self.applied = self.ang.x_end

    def step(self, ctx: SkillContext) -> Status:
        t = ctx.t
        self._phase(ctx)
        if self.ride:
            return Status.RUNNING
        axis = self._axis(ctx)
        R_t = U.rot_about(axis, math.radians(self.ang.at(t))) @ self.R0
        p_o, R_o = U.object_pose(ctx, self.obj)
        if t - self.t_corr >= 0.1 and float(np.linalg.norm(self.p0 - p_o)) < 0.05:
            self.corr += self.gain * (self.p0 - p_o)                    # slow integral on the object's position
            self.t_corr = t
        p_h, R_h = U.wrist_from_object(self.p0 + self.corr, R_t, self.p_rel, self.R_rel)
        sol = U.solve_arm(ctx, self.side, p_h, R_h, trunk=self.trunk)
        U.apply_targets(ctx, sol.targets)
        sync_driver(ctx, self.side, p_h, R_h, sol)
        ctx.cmd.stiff(f"{self.side}_arm", 1.3 if self.loaded else 1.0)
        return Status.RUNNING

    def stop(self, ctx: SkillContext) -> None:
        if self.ride and getattr(self, "drv", None) is not None and abs(self.applied) > 1e-4:
            drv = self.drv
            if drv.mode == "object" and drv.obj == self.obj and drv.track is not None:
                drv.track.add_delta(ctx.t, self.return_T, dR=self._axis(ctx) * math.radians(-self.applied), label="counter_back")
            self.applied = 0.0
        if self.lid is not None:
            ctx.blackboard.pop(f"counter_twist_deg_{self.lid}", None)


# ---- ThreadSeat ---------------------------------------------------------------------------------------------------
class ThreadSeat(Skill):
    name = "thread_seat"

    def __init__(self, side: str, obj: str, target_obj: str, axis_fn: Callable[[SkillContext], tuple] | None, shape, *,
                 push_N: float = 1.0, push_N_max: float = 2.0, lower_mm_s: float = 20.0, turn_rate_deg_s: float = 60.0,
                 catch_turn_deg: float = 45.0, rest_h: float | None = None, drop_in: bool = True, stiff_seat: float = 0.5,
                 align_mm: float = 2.0, align_deg: float = 3.0,
                 engaged_fn: Callable[[SkillContext], bool] | None = None, grip: float = 0.25, squeeze: float = 0.1,
                 timeout_s: float = 12.0, control: str = "legacy", grip_mode: str = "depth", F_floor_N: float = 1.0,
                 grip_kw: dict | None = None, ik_kw: dict | None = None, arm_rate_deg_s: float | None = None,
                 align_up_m: float = 0.015, ki: float = 2.0, off_max: float = 0.02, max_tries: int = 2,
                 tilt_gain: float = 0.6, press_gain: float = 0.004, stiff_align: float = 0.8,
                 q_nom_key: str | None = None, place_regrip: bool = False, regrip_az: float | str | None = None,
                 regrip_kw: dict | None = None, catch_h_mm: float | None = None, dz_max: float = 0.003,
                 dz_backoff: float = 0.0005):
        self.side, self.obj, self.target_obj, self.axis_fn, self.shape = side, obj, target_obj, axis_fn, shape
        # control "track" ("legacy" = the first code, never run in a real chain): the part's goal is an
        # object-frame track like PinchCarry's (grasp transform from the COMMANDED wrist, an integral of the measured
        # part position error, the tilt error folded into the goal), the carry's own per-digit grip continues
        # (PinchGrip from the blackboard: no hand-control step at the hand-over), IK without branch restarts and a
        # bounded joint rate (ik_kw / arm_rate_deg_s: the first per-tick solve jumped the arm 35 mm in one tick at the
        # start of the align and knocked the cap out). Phases: align (axes together,
        # base align_up_m above the thread start), lower to contact, press (a force loop on the measured part-mate
        # contact force, push_N) while turning clockwise at turn_rate until the thread catches; no catch within
        # catch_turn_deg -> lift 3 mm, turn back and try again (max_tries), then FAILED. No drop-in.
        self.control, self.grip_mode, self.F_floor_N = control, grip_mode, F_floor_N
        self.grip_kw, self.ik_kw, self.arm_rate_deg_s = dict(grip_kw or {}), dict(ik_kw or {}), arm_rate_deg_s
        self.align_up_m, self.ki, self.off_max, self.max_tries = align_up_m, ki, off_max, max_tries
        self.tilt_gain, self.press_gain, self.stiff_align = tilt_gain, press_gain, stiff_align
        self.q_nom_key = q_nom_key              # blackboard key of an arm posture the solves pull toward (seat_approach_pose)
        # place_regrip (the upright re-screw): once the part rests on the thread start the hand lets go (the
        # part levels and centres itself on the mouth: in the soft pinch it stayed cocked 5-6 deg, beyond the thread's
        # 6 deg catch window, and the press-turn rocked it out of the fingers: rescrew/z1, zz1, zz2), backs off and
        # pinches it again from where it sits (TripodPinch at regrip_az: a number, "window" = the stroke window's start
        # under q_nom_key's window, or None = where the hand is), then presses and turns as before. People set a cap on
        # the mouth and then turn it.
        self.place_regrip, self.regrip_az, self.regrip_kw = place_regrip, regrip_az, dict(regrip_kw or {})
        self.catch_h_mm = catch_h_mm            # track mode: turn only once the part is within this of the thread start
        # the press loop's lift limit and back-off per tick when the press is too hard (the defaults backed the hand
        # off 3 mm within a few ticks of an axial spike and the turn then pulled the upright cap off the thread start:
        # rescrew/up_h2 s13)
        self.dz_max, self.dz_backoff = dz_max, dz_backoff
        self.push_N, self.push_N_max, self.lower_mm_s = min(push_N, push_N_max), push_N_max, lower_mm_s
        self.turn_rate, self.catch_turn_deg, self.rest_h0, self.drop_in = turn_rate_deg_s, catch_turn_deg, rest_h, drop_in
        self.stiff_seat, self.align_mm, self.align_deg = stiff_seat, align_mm, align_deg
        # push 1-2 N: on the bottle's neck v2 (lead-in) any push 0.3-10 N catches and 1-2 N centres best; on neck v1
        # 1-2 N jams the cap: pass push_N=0.3, push_N_max=0.3 there
        self.engaged_fn, self.grip, self.squeeze, self.timeout_s = engaged_fn, grip, squeeze, timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")

    # -- geometry --------------------------------------------------------------------------------------------------
    def frame(self, ctx: SkillContext):
        """(c, axis): the MATE's base on the thread axis. An axis_fn may supply the axis; its point is ignored (the
        plan's lid_axis returns the part's own base, which made every height here relative to the part itself: the
        align track then lifted the hand 0.2 m off the cap and a free cap caught by accident)."""
        m = ctx.scene.obj(self.target_obj)
        if self.control == "track" or self.axis_fn is None:
            # track mode: always the MATE's own axis (the plan's lid_axis returns the PART's axis: the seat then aligned
            # the cap to itself, tilt 0 by construction, and set it down 10 mm off the neck)
            return np.asarray(m.base, float), U.unit(m.axis)
        axis = U.unit(self.axis_fn(ctx)[1])
        return np.asarray(m.base, float), axis

    def rest_h(self, ctx: SkillContext) -> float:
        """Height (m, along the mate's axis from its base) at which the part rests on the thread start."""
        if self.rest_h0 is not None:
            return float(self.rest_h0)
        for name, c in (ctx.scene.constants.get("objects") or {}).items():
            if c.get("entity", name) == self.obj and "h_free" in c:
                return float(c["h_free"])
        return float(ctx.scene.obj(self.target_obj).height)

    def lid_h(self, ctx: SkillContext) -> tuple[float, float, float]:
        """(height along the axis, lateral offset m, tilt deg) of the part's base relative to the mate's axis."""
        c, axis = self.frame(ctx)
        lid = ctx.scene.obj(self.obj)
        d = np.asarray(lid.base) - c
        h = float(d @ axis)
        off = float(np.linalg.norm(d - h * axis))
        tilt = math.degrees(math.acos(float(np.clip(U.unit(lid.axis) @ axis, -1, 1))))
        return h, off, tilt

    def engaged(self, ctx: SkillContext) -> bool:
        if self.engaged_fn is not None:
            return bool(self.engaged_fn(ctx))
        return bool((ctx.obs.get("extra") or {}).get(f"{self.obj}_thread_engaged", 0.0))

    def contact_N(self, ctx: SkillContext) -> float:
        return ctx.scene.contact_force(self.obj, self.target_obj)

    # -- lifecycle -------------------------------------------------------------------------------------------------
    def start(self, ctx: SkillContext) -> None:
        if self.control == "track":
            return self._start_track(ctx)
        U.claim_arm(ctx, self.side, self)
        bb = ctx.blackboard
        self.p_rel, self.R_rel = U.grasp_transform_cmd(ctx, self.side, self.obj)
        self.q_contact = bb.get(f"q_contact_{self.obj}") or ctx.hands[self.side].measured(ctx.obs)
        self.a = float(bb.get(f"pinch_a_{self.obj}", 1.0 + self.squeeze))
        self.mode = "press"
        self.tries = 0
        self.pinch = None
        c, axis = self.frame(ctx)
        self.h_rest = self.rest_h(ctx)
        p_o, R_o = U.object_pose(ctx, self.obj)
        # align: the part's axis onto the mate's, its base 6 mm above the rest height, lateral offset 0
        self.yaw0 = U.azimuth_of(R_o[:, 0], axis)
        self.R_align = self._R_lid(axis, self.yaw0)
        self.track = U.PoseTrack(p_o, R_o)
        h0, off0, _ = self.lid_h(ctx)
        self.t_align_end = self.track.add(ctx.t, 0.5, p=c + axis * (self.h_rest + 0.008), R=self.R_align)
        self.t_corr_last = ctx.t
        self.phase, self.t_phase = "align", ctx.t
        self.dz = 0.0                                      # axial press offset (m, negative = pressing)
        self.turn = 0.0
        self.F_hist: list[float] = []
        ctx.cmd.stiff(f"{self.side}_arm", 0.8)
        ctx.blackboard["stroke_phase"] = "approach"

    def _R_lid(self, axis, yaw_deg: float) -> np.ndarray:
        from hoigenbench import grasping as G
        a, b1, b2 = G.axis_basis(axis)
        e1 = math.cos(math.radians(yaw_deg)) * b1 + math.sin(math.radians(yaw_deg)) * b2
        return np.c_[e1, np.cross(a, e1), a]

    def _hand_grip(self, ctx: SkillContext, a: float, e: float) -> None:
        q = self.shape.at(a)
        qc = self.q_contact
        U.apply_targets(ctx, q)
        U.set_efforts(ctx, self.shape.channels, e)
        U.set_efforts(ctx, self.shape.idle, 0.1)

    def _drive_object(self, ctx: SkillContext, p_t, R_t, stiff: float) -> None:
        p_h, R_h = U.wrist_from_object(p_t, R_t, self.p_rel, self.R_rel)
        sol = U.solve_arm(ctx, self.side, p_h, R_h)
        U.apply_targets(ctx, sol.targets)
        sync_driver(ctx, self.side, p_h, R_h, sol)
        ctx.cmd.stiff(f"{self.side}_arm", stiff)

    # -- control "track" ----------------------------------------------------------------------------------------
    def _swing_to(self, R_o, axis) -> np.ndarray:
        """R_o with its +z swung onto axis (the part's own turn about its axis kept)."""
        z = R_o[:, 2]
        w = np.cross(z, axis)
        ang = math.atan2(float(np.linalg.norm(w)), float(z @ axis))
        return (U.rot_about(w, ang) @ R_o) if np.linalg.norm(w) > 1e-9 else np.array(R_o, float)

    def _start_track(self, ctx: SkillContext) -> None:
        from .pinch import _pinch_grip
        U.claim_arm(ctx, self.side, self)
        bb = ctx.blackboard
        self.shape = self.shape or bb.get(f"pinch_shape_{self.obj}")
        self.p_rel, self.R_rel = U.grasp_transform_cmd(ctx, self.side, self.obj)
        self.q_contact = bb.get(f"q_contact_{self.obj}") or ctx.hands[self.side].measured(ctx.obs)
        self.reg = _pinch_grip(ctx, self.obj, self.shape, self.grip_mode, F_floor=self.F_floor_N, **self.grip_kw)
        c, axis = self.frame(ctx)
        self.h_rest = self.rest_h(ctx)
        p_o, R_o = U.object_pose(ctx, self.obj)
        self.R_goal = self._swing_to(R_o, axis)
        self.yaw0 = U.azimuth_of(self.R_goal[:, 0], axis)
        p_al = c + axis * (self.h_rest + self.align_up_m)
        d = float(np.linalg.norm(p_al - p_o))
        self.track = U.PoseTrack(p_o, R_o)
        self.t_align_end = self.track.add(ctx.t, max(0.4, 0.4 + 8.0 * d), p=p_al, R=self.R_goal)
        self.off = np.zeros(3)
        self.dR = np.zeros(3)                               # the folded-in tilt correction (rotvec, world)
        self.phase, self.t_phase = "align", ctx.t
        self.t_ok = None
        self.tries, self.turn, self.dz, self.mode = 0, 0.0, 0.0, "press"
        self.F_hist: list[float] = []
        self.h_touch = None
        self.t_contact, self.F_lp = None, 0.0
        self.n_turned_total = 0.0
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff_align)
        bb["stroke_phase"] = "approach"
        ctx.mark(skill=self.name, event="start_track", h_rest_mm=1e3 * self.h_rest, d_align_mm=1e3 * d)

    def _drive_track(self, ctx: SkillContext, p_t, R_t, stiff: float, lateral_only: bool) -> None:
        c, axis = self.frame(ctx)
        p_o, R_o = U.object_pose(ctx, self.obj)
        if self.ki > 0 and (self.phase != "align" or ctx.t >= self.t_align_end - 0.1):
            # the integral only once the goal stands still (during the align's movement it integrated the arm's lag
            # and overshot the axis by 6-9 mm)
            e = p_t - p_o
            if lateral_only:
                e = e - float(e @ axis) * axis
            if float(np.linalg.norm(e)) < 0.03:
                self.off = U.clip_norm(self.off + self.ki * ctx.dt * e, self.off_max)
        if self.tilt_gain > 0:                               # the part's axis onto the mate's (integral on the tilt)
            w = np.cross(U.unit(R_o[:, 2]), axis)
            self.dR = U.clip_norm(self.dR + self.tilt_gain * ctx.dt * w, math.radians(12.0))
        p_h, R_h = U.wrist_from_object(p_t + self.off, U.ex(self.dR) @ R_t, self.p_rel, self.R_rel)
        kw = dict(self.ik_kw)
        if self.q_nom_key and ctx.blackboard.get(self.q_nom_key):
            kw.setdefault("q_nom", ctx.blackboard[self.q_nom_key])
        sol = U.solve_arm(ctx, self.side, p_h, R_h, **kw)
        mins = sorted(((v, k) for k, v in (sol.margins or {}).items()))[:2]
        ctx.blackboard["seat_diag"] = {"phase": self.phase, "ik_mm": round(1e3 * sol.pos_err_m, 1),
                                       "ik_deg": round(math.degrees(sol.rot_err_rad), 1), "off_mm": (1e3 * self.off).round(1).tolist(),
                                       "dR_deg": round(math.degrees(float(np.linalg.norm(self.dR))), 1),
                                       "goal_h_mm": round(1e3 * (float((p_t - c) @ axis) - self.h_rest), 1),
                                       "margins": [(k, round(float(v), 1)) for v, k in mins], "note": sol.note}
        if self.arm_rate_deg_s is not None:
            lim = math.radians(self.arm_rate_deg_s) * ctx.dt
            idx = ctx.cmd.index
            U.apply_targets(ctx, {k: float(ctx.cmd.targets[idx[k]]) + float(np.clip(v - float(ctx.cmd.targets[idx[k]]), -lim, lim))
                                  for k, v in sol.targets.items() if k in idx})
        else:
            U.apply_targets(ctx, sol.targets)
        sync_driver(ctx, self.side, p_h, R_h, sol)
        ctx.cmd.stiff(f"{self.side}_arm", stiff)

    def axial_N(self, ctx: SkillContext, axis) -> float:
        """The part-mate contact force along the mate's axis (N): the press that brings the thread starts together; the
        skirt's side contacts on the neck do not count (the total contact force made the press loop stall the turn at
        2 N of mostly lateral force, catches after 4-6 s)."""
        a = U.unit(axis)
        tot = 0.0
        for c_ in ctx.obs.get("contacts") or ():
            if {c_["a"], c_["b"]} == {self.obj, self.target_obj}:
                n = np.asarray(c_.get("normal", a), float)
                tot += float(c_["force"]) * abs(float(n @ a))
        return tot

    def _grip_track(self, ctx: SkillContext) -> dict:
        tips = U.tip_forces(ctx, self.side, self.obj)
        q, eff, diag = self.reg.update(ctx, self.side, self.obj, tips)
        U.apply_targets(ctx, q)
        if self.reg.stiff_hand is not None:
            ctx.cmd.stiff(f"{self.side}_hand", getattr(self.reg, "stiff_now", None) or self.reg.stiff_hand)
        for ch, e in eff.items():
            ctx.cmd.effort(ch, e)
        U.set_efforts(ctx, self.shape.idle, 0.1)
        return tips

    def _begin_place(self, ctx: SkillContext) -> None:
        """Let go of the part resting on the mouth: digits to the preshape (efforts to the floor), then the hand backs
        off 12 mm along the axis."""
        from .pinch import PinchRelease
        self.phase, self.t_phase = "place_open", ctx.t
        self.placed = True
        # the validated release of a part resting on its support (unload at the contact depth, open, then withdraw): the
        # direct open-and-lift flicked the cap off the mouth 4/4 (rescrew/p1-p4)
        self.rel = PinchRelease(self.side, self.obj, self.shape, soft=True, unpress=True, back_off=0.015,
                                ik_kw=dict(self.ik_kw))
        self.rel.start(ctx)
        ctx.blackboard["stroke_phase"] = "release"

    def _regrip_az(self, ctx: SkillContext):
        if self.regrip_az is None or isinstance(self.regrip_az, (int, float)):
            return self.regrip_az
        key = (self.q_nom_key or "")[:-2] if (self.q_nom_key or "").endswith("_q") else None
        w = ctx.blackboard.get(key) if key else None
        if not w:
            return None
        mg = min(5.0, max(0.0, (w["span"] - 30.0) / 2))
        return float(U.wrap_deg(w["hi"] - mg))                    # screwing: the window's hi end

    def _step_place(self, ctx: SkillContext) -> Status:
        from .pinch import _pinch_grip
        t = ctx.t
        if self.phase == "place_open":
            st_r = self.rel.step(ctx)
            free = not U.hand_links_on(ctx, self.side, self.obj, 0.05)
            if st_r != Status.RUNNING or t - self.t_phase > 3.0:
                h, off, tilt = self.lid_h(ctx)
                ctx.mark(skill=self.name, event="placed", h_mm=1e3 * (h - self.h_rest), off_mm=1e3 * off, tilt=tilt,
                         free=free)
                kw = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0,
                          center=True, az=self._regrip_az(ctx), region_h=self.shape.options.get("h", 0.008),
                          seek_mm_s=40.0)
                kw.update(self.regrip_kw)
                import inspect
                params = inspect.signature(TripodPinch.__init__).parameters
                self.pinch = TripodPinch(self.side, self.obj, self.shape, **{k: v for k, v in kw.items() if k in params})
                self.pinch.start(ctx)
                self.phase, self.t_phase = "regrip", t
                ctx.blackboard["stroke_phase"] = "close"
            return Status.RUNNING
        st = self.pinch.step(ctx)
        if st == Status.FAILED:
            ctx.mark(skill=self.name, event="regrip_failed")
            return Status.FAILED
        if st == Status.DONE:
            c, axis = self.frame(ctx)
            self.p_rel, self.R_rel = U.grasp_transform_cmd(ctx, self.side, self.obj)
            self.q_contact = ctx.blackboard.get(f"q_contact_{self.obj}") or self.q_contact
            self.reg = _pinch_grip(ctx, self.obj, self.shape, self.grip_mode, F_floor=self.F_floor_N, **self.grip_kw)
            p_o, R_o = U.object_pose(ctx, self.obj)
            self.R_goal = self._swing_to(R_o, axis)
            pe = np.asarray(p_o, float) - c
            h = float(pe @ axis)
            self.p_lat = pe - h * axis
            self.off, self.dR = np.zeros(3), np.zeros(3)
            self.h_touch, self.h_cmd = h, h
            ctx.mark(skill=self.name, event="regripped", h_mm=1e3 * (h - self.h_rest))
            self.phase, self.t_phase = "press_turn", t
            self.turn, self.dz = 0.0, 0.0
            self.F_hist = []
            ctx.blackboard["stroke_phase"] = "loaded"
        return Status.RUNNING

    def _step_track(self, ctx: SkillContext) -> Status:
        t = ctx.t
        c, axis = self.frame(ctx)
        if self.phase in ("place_open", "regrip"):
            return self._step_place(ctx)
        tips = self._grip_track(ctx)
        if sum(1 for v in tips.values() if v > 0.05) < 2 and not self.engaged(ctx):
            self.t_lost = getattr(self, "t_lost", None) or t
            if t - self.t_lost > 0.15:
                ctx.mark(skill=self.name, event="lost", phase=self.phase, tips=tips)
                return Status.FAILED
        else:
            self.t_lost = None
        ph = self.phase
        h, off, tilt = self.lid_h(ctx)
        F = self.contact_N(ctx)
        if ph == "align":
            p_t, R_t = self.track.at(t)
            self._drive_track(ctx, p_t, R_t, self.stiff_align, lateral_only=False)
            aligned = off <= self.align_mm * 1e-3 and tilt <= self.align_deg
            if t >= self.t_align_end:
                self.t_ok = (self.t_ok or t) if aligned else None
                if (self.t_ok is not None and t - self.t_ok >= 0.1) or t >= self.t_align_end + 1.5:
                    ctx.mark(skill=self.name, event="aligned", off_mm=1e3 * off, tilt=tilt, ok=aligned, F=F,
                             h_mm=1e3 * (h - self.h_rest))
                    # the descent starts from where the part IS along the axis (a sagging arm left it up to 8 mm above
                    # the command: a run rested at once, 16 mm up, and then pressed down at 12 N)
                    self.h_cmd = min(float((self.track.p_end - c) @ axis), h)
                    pe = self.track.p_end - c
                    self.p_lat = pe - float(pe @ axis) * axis
                    self.phase, self.t_phase = "lower", t
                    self.t_contact, self.F_lp = None, 0.0
            return Status.RUNNING
        if ph == "lower":
            # down the axis; the first contact is usually the skirt's lead-in on the neck's top chamfer (~9-10 mm above
            # the thread start), not the rib on the thread start: from there the descent is force-limited (the lead-in
            # centres the part; seeds 1 / 11 / 13 turned while perched on the chamfer and lost the cap)
            if F > 0.15:
                self.F_lp = 0.7 * getattr(self, "F_lp", F) + 0.3 * F
                if self.F_lp > self.push_N:
                    self.h_cmd += min(0.5 * self.lower_mm_s, 10.0) * 1e-3 * ctx.dt * min((self.F_lp - self.push_N) / self.push_N, 2.0)
                else:
                    self.h_cmd -= 0.5 * self.lower_mm_s * 1e-3 * ctx.dt
                self.t_contact = getattr(self, "t_contact", None) or t
            else:
                self.h_cmd -= self.lower_mm_s * 1e-3 * ctx.dt
            self.h_cmd = max(self.h_cmd, h - 0.004)                    # never more than 4 mm below the part
            stiff = self.stiff_seat if h - self.h_rest < 0.012 else self.stiff_align
            self._drive_track(ctx, c + self.p_lat + axis * self.h_cmd, self.R_goal, stiff, lateral_only=True)
            down = h - self.h_rest < 0.0015                               # the rib on the thread start
            stalled = self.h_cmd < h - 0.003 and h - self.h_rest < 0.003
            if F <= 0.05 and getattr(self, "t_contact", None) is not None and t - self.t_contact > 0.3:
                self.t_contact = None                                   # a graze, not a perch
            perched = getattr(self, "t_contact", None) is not None and t - self.t_contact > 1.2 and not down
            if (down or stalled) and self.place_regrip and not getattr(self, "placed", False):
                ctx.mark(skill=self.name, event="rest", h_mm=1e3 * (h - self.h_rest), off_mm=1e3 * off, tilt=tilt, F=F,
                         t_lower=t - self.t_phase, then="place")
                self._begin_place(ctx)
                return Status.RUNNING
            if down or stalled:
                ctx.mark(skill=self.name, event="rest", h_mm=1e3 * (h - self.h_rest), off_mm=1e3 * off, tilt=tilt, F=F,
                         t_lower=t - self.t_phase)
                self.h_touch = h
                self.phase, self.t_phase = "press_turn", t
                self.turn, self.dz = 0.0, 0.0
                self.F_hist = []
                self.t_contact = None
                ctx.blackboard["stroke_phase"] = "loaded"
            elif perched:
                ctx.mark(skill=self.name, event="perched", h_mm=1e3 * (h - self.h_rest), off_mm=1e3 * off, tilt=tilt, F=F,
                         tries=self.tries)
                self.tries += 1
                self.t_contact = None
                if self.tries >= self.max_tries:
                    return Status.FAILED
                self.track = U.PoseTrack(c + self.p_lat + axis * self.h_cmd, self.R_goal)
                self.t_align_end = self.track.add(t, 0.4, p=c + self.p_lat + axis * (self.h_rest + self.align_up_m),
                                                  R=self.R_goal)
                self.phase, self.t_phase, self.t_ok = "align", t, None
            return Status.RUNNING
        if ph == "press_turn":
            Fa = self.axial_N(ctx, axis)
            self.F_hist.append(Fa)
            # the axial press: a force loop on the measured part-mate contact force ALONG the axis (push_N; above
            # push_N_max the arm backs off and the turn slows); the turn starts once the press has built (0.15 s)
            # (dz < 0 presses: the legacy loop added (push - F), i.e. it LIFTED the part while the press was too light;
            # fixed in both modes)
            self.dz = float(np.clip(self.dz - self.press_gain * (self.push_N - Fa) * ctx.dt * 10.0, -0.004, self.dz_max))
            if Fa > self.push_N_max:
                self.dz = min(self.dz + self.dz_backoff, self.dz_max)
            rate = self.turn_rate * (1.0 if Fa <= self.push_N_max else 0.3)
            if t - self.t_phase < 0.15:
                rate = 0.0
            if self.catch_h_mm is not None and h - self.h_rest > 1e-3 * self.catch_h_mm and t - self.t_phase < 1.0:
                # not on the thread start yet (the thread catches only within 1 mm above it: perched on the chamfer the
                # turn only rubbed the skirt on the neck and rocked the cap out, rescrew/up_h2 s1 / s11 / s13): press
                # down a little harder, no turn yet
                rate = 0.0
                self.dz = float(np.clip(self.dz - self.press_gain * self.push_N * ctx.dt * 10.0, -0.004, 0.003))
            self.turn += rate * ctx.dt
            R_t = U.rot_about(axis, -math.radians(self.turn)) @ self.R_goal     # clockwise about the axis
            ki0, self.ki = self.ki, 0.0          # the skirt is round the neck now: the neck centres it, no lateral integral
            self._drive_track(ctx, c + self.p_lat + axis * (self.h_touch + self.dz), R_t, self.stiff_seat, lateral_only=True)
            self.ki = ki0
            if self.engaged(ctx):
                Fm = float(np.mean(self.F_hist[-30:])) if self.F_hist else 0.0
                ctx.mark(skill=self.name, event="caught", mode="press", turn_deg=self.turn, F_mean=Fm,
                         F_max=float(np.max(self.F_hist)) if self.F_hist else 0.0, tries=self.tries,
                         t_press=t - self.t_phase, tips=tips)
                bb = ctx.blackboard
                bb[f"seat_mode_{self.obj}"] = "press"
                bb[f"seat_press_N_{self.obj}"] = Fm
                bb[f"twist_live_{self.obj}"] = True
                bb[f"grasp_T_{self.obj}"] = U.grasp_transform(ctx, self.side, self.obj)
                bb[f"grasp_Tc_{self.obj}"] = U.grasp_transform_cmd(ctx, self.side, self.obj)
                bb[f"pinch_af_{self.obj}"] = dict(self.reg.af)
                bb[f"pinch_a_{self.obj}"] = float(max(self.reg.af.values()))
                bb[f"q_contact_{self.obj}"] = self.q_contact
                bb[f"pinch_shape_{self.obj}"] = self.shape
                self.n_turned_total += self.turn
                return Status.DONE
            if self.turn >= self.catch_turn_deg:
                ctx.mark(skill=self.name, event="no_catch", h_mm=1e3 * (h - self.h_rest), off_mm=1e3 * off, tilt=tilt,
                         F_mean=float(np.mean(self.F_hist[-60:])) if self.F_hist else 0.0, tries=self.tries)
                self.tries += 1
                self.n_turned_total += self.turn
                if self.tries >= self.max_tries:
                    return Status.FAILED
                # back off to 4 mm above the thread start, re-align and come down again
                self.R_goal = U.rot_about(axis, -math.radians(self.turn)) @ self.R_goal
                self.track = U.PoseTrack(c + self.p_lat + axis * (self.h_touch + self.dz), self.R_goal)
                self.t_align_end = self.track.add(t, 0.4, p=c + self.p_lat + axis * (self.h_rest + 0.004), R=self.R_goal)
                self.phase, self.t_phase, self.t_ok = "align", t, None
                ctx.blackboard["stroke_phase"] = "approach"
            return Status.RUNNING
        return Status.RUNNING

    def step(self, ctx: SkillContext) -> Status:
        if self.control == "track":
            return self._step_track(ctx)
        t = ctx.t
        c, axis = self.frame(ctx)
        ph = self.phase
        if ph == "align":
            p_t, R_t = self.track.at(t)
            h, off, tilt = self.lid_h(ctx)
            if t >= self.t_align_end and t - self.t_corr_last >= 0.1:
                # closed loop on the measured part pose: fold the lateral offset and the tilt into the track
                lid = ctx.scene.obj(self.obj)
                d = np.asarray(lid.base) - c
                lat = d - float(d @ axis) * axis
                dR = np.cross(U.unit(lid.axis), axis)
                self.track.shift_goal(-0.6 * lat, t, 0.25, dR=0.6 * dR)
                self.t_corr_last = t
            self._drive_object(ctx, p_t, R_t, 0.8)
            self._hand_grip(ctx, self.a, self.grip)
            aligned = off <= self.align_mm * 1e-3 and tilt <= self.align_deg
            if (t >= self.t_align_end + 0.2 and aligned) or t >= self.t_align_end + 2.0:
                ctx.mark(skill=self.name, event="aligned", off_mm=1e3 * off, tilt=tilt, ok=aligned)
                self.R_align = self._R_lid(axis, U.azimuth_of(U.object_pose(ctx, self.obj)[1][:, 0], axis))
                self.phase, self.t_phase = "lower", t
                self.h_cmd = h
                ctx.blackboard["stroke_phase"] = "approach"
            return Status.RUNNING
        if ph == "lower":
            self.h_cmd -= self.lower_mm_s * 1e-3 * ctx.dt
            h, off, tilt = self.lid_h(ctx)
            # the last 10 mm with a compliant arm: the lead-in, not the arm, centres the part
            self._drive_object(ctx, c + axis * self.h_cmd, self.R_align, self.stiff_seat if h - self.h_rest < 0.010 else 0.8)
            self._hand_grip(ctx, self.a, self.grip)
            F = self.contact_N(ctx)
            if F > 0.15 or (self.h_cmd < h - 0.003) or self.h_cmd < self.h_rest - 0.004:
                ctx.mark(skill=self.name, event="rest", h_mm=1e3 * (h - self.h_rest), off_mm=1e3 * off, tilt=tilt, F=F)
                self.h_touch = self.h_cmd
                self.phase, self.t_phase = "press_turn", t
                self.yaw = self.yaw0
                self.turn = 0.0
                ctx.blackboard["stroke_phase"] = "loaded"
            return Status.RUNNING
        if ph == "press_turn":
            F = self.contact_N(ctx)
            self.F_hist.append(F)
            # force loop on the axial offset: press at push_N, never above push_N_max
            self.dz -= (0.002 * (self.push_N - F)) * ctx.dt * 10.0
            self.dz = float(np.clip(self.dz, -0.004, 0.003))
            if F > self.push_N_max:
                self.dz += 0.0005
            rate = self.turn_rate if F <= self.push_N_max else 0.0
            self.turn += rate * ctx.dt
            R_t = self._R_lid(axis, self.yaw0 - self.turn)           # clockwise: negative about the axis
            self._drive_object(ctx, c + axis * (self.h_touch + self.dz), R_t, self.stiff_seat)   # yielding sideways
            self._hand_grip(ctx, self.a, self.grip)
            if self.engaged(ctx):
                ctx.mark(skill=self.name, event="caught", mode=self.mode, turn_deg=self.turn,
                         F_mean=float(np.mean(self.F_hist[-30:])))
                bb = ctx.blackboard
                bb[f"seat_mode_{self.obj}"] = self.mode
                bb[f"twist_live_{self.obj}"] = True
                bb[f"grasp_T_{self.obj}"] = U.grasp_transform(ctx, self.side, self.obj)
                bb[f"pinch_a_{self.obj}"] = self.a
                bb[f"q_contact_{self.obj}"] = self.q_contact
                return Status.DONE
            if self.turn >= self.catch_turn_deg:
                h, off, tilt = self.lid_h(ctx)
                ctx.mark(skill=self.name, event="no_catch", mode=self.mode, h_mm=1e3 * (h - self.h_rest),
                         off_mm=1e3 * off, tilt=tilt, F_mean=float(np.mean(self.F_hist[-60:])))
                if self.drop_in and self.tries < 1:
                    self.tries += 1
                    self.mode = "drop_in"                              # LABELLED FALLBACK (no lead-in geometry)
                    self.phase, self.t_phase = "drop", t
                    self.a_track = U.ScalarTrack(self.a)
                    self.a_track.add(t, 0.1, 1.0)
                    self.a_track.add(t + 0.1, 0.25, -0.3)
                    self.lift = U.ScalarTrack(self.dz)
                    self.lift.add(t, 0.3, 0.002)
                    self.lift.add(t + 0.3, 0.4, 0.010)
                    return Status.RUNNING
                return Status.FAILED
            return Status.RUNNING
        if ph == "drop":
            a = self.a_track.at(t)
            U.apply_targets(ctx, self.shape.at(a))
            U.set_efforts(ctx, self.shape.channels, 0.3)
            U.set_efforts(ctx, self.shape.idle, 0.1)
            R_t = self._R_lid(axis, self.yaw0 - self.turn)
            self._drive_object(ctx, c + axis * (self.h_touch + self.lift.at(t)), R_t, 0.8)
            if t >= self.lift.t_end + 0.5:
                h, off, tilt = self.lid_h(ctx)
                on_neck = abs(h - self.h_rest) <= 0.003 and off <= 0.003 and tilt <= 12.0
                ctx.mark(skill=self.name, event="dropped", h_mm=1e3 * (h - self.h_rest), off_mm=1e3 * off, tilt=tilt,
                         on_neck=on_neck)
                if not on_neck:
                    return Status.FAILED
                self.phase, self.t_phase = "repinch", t
                ctx.blackboard[f"pinch_a_{self.obj}"] = -0.3
                p_h, R_h = U.hand_pose(ctx, self.side)
                R_ref = self.shape.wrist_for(frame_view(c, axis, self.shape.radius),
                                             region=(self.shape.options.get("h", 0.011), 0.0)).R
                az = U.wrap_deg(math.degrees(U.angle_about(R_ref, R_h, axis)))     # the shape's az convention
                self.pinch = TripodPinch(self.side, self.obj, self.shape, grip=self.grip, close_T=0.3,
                                         squeeze=self.squeeze, az=az, region_h=self.shape.options.get("h", 0.011),
                                         stiff_arm=0.8, seek_mm_s=20.0)
                self.pinch.start(ctx)
            return Status.RUNNING
        if ph == "repinch":
            st = self.pinch.step(ctx)
            if st == Status.DONE:
                self.p_rel, self.R_rel = ctx.blackboard[f"grasp_Tc_{self.obj}"]
                self.q_contact = ctx.blackboard[f"q_contact_{self.obj}"]
                self.a = float(ctx.blackboard[f"pinch_a_{self.obj}"])
                _, R_o = U.object_pose(ctx, self.obj)
                self.yaw0 = U.azimuth_of(R_o[:, 0], axis)
                h, _, _ = self.lid_h(ctx)
                self.h_touch, self.dz, self.turn = h, 0.0, 0.0
                self.push_N = min(self.push_N, 0.3)
                self.phase, self.t_phase = "press_turn", t
                ctx.blackboard["stroke_phase"] = "loaded"
            elif st == Status.FAILED:
                return Status.FAILED
            return Status.RUNNING
        return Status.RUNNING

    def stop(self, ctx: SkillContext) -> None:
        ctx.blackboard["seat_turn_deg"] = self.turn


# ---- recipes (opt-in: TwistStrokes' defaults above are unchanged) --------------------------------------------------
# The model under test read this file 12-17 times per drink_water session to tune knobs that the v1 surface did not
# document. The recipes are the arguments of the drink_water chain
# (agents/adl/plans/bottle_pour.py; an official 94.1 at task version 2):
#   "unscrew_cap": the unscrew of pose "tilted50" (TWIST_KW_C06N, the unscrew rig's config).
#       It was tuned with the bottle PRESENTED by the other hand 50 deg tilted toward the twisting hand (Present goal
#       about 3 cm left of the chest midline, 0.47 m forward, 6 cm over the table, tilt direction -45 deg from +x), the
#       tripod shape built with axis_tilt_deg=45, and the pinch TripodPinch(F_tip_N=1.0, touch_hold=True, k_force=0.6,
#       window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True) (TRIPOD_PINCH_KW below).
#   "rescrew_cap": the on-table re-screw (the re-screw's screw arguments, without the plan's own seat window key).
# What the knobs do (all are TwistStrokes keyword arguments; the defaults are in __init__):
#   n_strokes / total_deg: the plan's stroke count and the total thread angle (None: 360, or the part's published
#       thread angle). Each stroke's wrist turn = (remaining / strokes left - roll gain - counter-twist) / (1 - slip),
#       but it is CLIPPED to the forearm window (the 'window' event's span, minus edge_margin_deg at each end): when
#       the 'turn' event says window_limited, the stroke count comes out higher than n_strokes. The window depends on
#       where the part is presented (about 60 deg arm-only at "tilted50", about 130 with trunk=True), not on n_strokes.
#   stroke_deg: an upper bound on every stroke's wrist turn (None: the window).
#   min_turn_deg: a stroke turning the part less than this is not 'productive' (counted in the stroke record; the plan
#       sizes non-final strokes to at least min_turn_deg + 10).
#   roll / roll_amp: the tripod's in-hand roll adds about 20 deg x roll_amp of part turn per stroke (finger motion:
#       the drink_water rubric's M3 wants the forearm's turn >= half the part's, so a large roll share costs M3).
#   approach_T / return_T / load_T: durations (s) of the descent to the re-grip, the open-hand return, the load-up.
#   pinch_min_tips: digits a re-grip needs to count (3 = thumb, index and middle; 2 accepts a degraded pinch).
#   center_tripod: centre the tripod on the part (the library frame sits 3-5 mm toward the index on this hand; without
#       it the middle reaches the part only by curling onto its top edge: re-grips failing 'missing: [middle]').
#   regrip_seek_through_N / regrip_feel_lost / regrip_open_a: the re-grip seeks on through light contacts up to this
#       force, feels down for a digit that lost the wall, opens to this preshape on the return (-0.3 = wide).
#   torque_hint: the expected turning torque (N m) used when the part publishes none (grip sizing).
#   thread_torque (opt-in, default False): torque() also reads thread.py's seat_torque / running (top level or
#       under the part's "thread" constants) when breakaway_torque / running_torque are missing; without it thread.py
#       lids, caps and bulbs fall back to torque_hint (0.12 N m) and the grip is undersized.
#   comply / stiff_comply: a compliant arm during the turn (follows the part's axis instead of fighting it).
TRIPOD_PINCH_KW = {"F_tip_N": 1.0, "touch_hold": True, "k_force": 0.6, "window_s": 3.0, "seek_through_N": 2.0,
                   "timeout_s": 5.0, "center": True}
TWIST_RECIPES = {
    "unscrew_cap": {"direction": +1, "n_strokes": 4, "comply": True, "stiff_comply": 0.6, "load_T": 0.35,
                    "approach": 0.015, "return_T": 0.6, "regrip_seek_mm_s": 50, "regrip_feel_lost": True,
                    "regrip_open_a": -0.3, "back_guard": True, "regrip_seek_through_N": 2.0, "center_tripod": True,
                    "lift_freeze": True, "edge_margin_end_deg": 1.0, "lift_off_m": 0.025, "lift_T": 0.5},
    "rescrew_cap": {"direction": -1, "n_strokes": 30, "use_live": True, "load_T": 0.15, "approach": 0.012,
                    "return_T": 0.3, "regrip_seek_mm_s": 80, "regrip_feel_lost": True, "regrip_open_a": -0.3,
                    "back_guard": True, "regrip_seek_through_N": 2.0, "center_tripod": True, "lift_freeze": True,
                    "min_turn_deg": 15.0, "edge_margin_deg": 5.0, "edge_margin_end_deg": 3.0, "path_margin_deg": 10.0,
                    "back_home_ki": 2.0, "regrip_home_ki": 4.0, "comply": False, "pinch_min_tips": 2,
                    "regrip_window_s": 0.6, "roll": False, "max_strokes": 40, "max_failed": 8, "timeout_s": 110,
                    "regrip_branch_ik": True, "regrip_memory": False, "regrip_arrive_mm": 2.0, "seat_tol_deg": 3.0,
                    "release_wait_s": 0.12, "release_open_T": 0.2, "release_unload_T": 0.08,
                    "path_weights": {"wrist_flex": 1.0, "wrist_dev": 1.0},
                    "ik_extra": {"w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}},
}


def _twist_recipe(cls, side: str, obj: str, axis_fn, shape, name: str = "unscrew_cap", **overrides):
    """TwistStrokes with a named recipe's arguments (TWIST_RECIPES); `overrides` replace any of them."""
    import copy
    if name not in TWIST_RECIPES:
        raise ValueError(f"TwistStrokes recipe {name!r}: one of {sorted(TWIST_RECIPES)}")
    kw = copy.deepcopy(TWIST_RECIPES[name])
    kw.update(overrides)
    return cls(side, obj, axis_fn, shape, **kw)


TwistStrokes.recipe = classmethod(_twist_recipe)
