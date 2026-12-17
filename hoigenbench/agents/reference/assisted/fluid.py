"""Fluid motion for the assisted reference controller: overlapping minimum-jerk submovements.

Every phase of the reference controller used to be a chain of `pol.move(goal, T)` calls, each a minimum-jerk
trajectory with zero velocity at both ends, so the hand stopped at every waypoint (stop, go, stop). Human movement
sequences overlap instead: the next submovement starts before the previous one ends, and the velocity profiles add up
(Flash & Hogan 1985; Flash & Henis 1991, "superposition" of minimum-jerk submovements; coarticulation of the hand
shape with arm transport, Jeannerod 1984).

    blend(pol, [Step(goal1, T1), Step(goal2, T2, overlap=0.4), ...])

plays target(t) = q0 + sum_i (g_i - g_{i-1}) * minjerk((t - t_i) / T_i), where t_{i+1} = t_i + (1 - overlap_i) T_i:
each step keeps its own amplitude and duration, the path passes near (not through) the intermediate goals and ends
exactly at the last one, and the speed never drops to zero in between when the overlap is large enough (>= ~0.3 for
similar-sized steps). overlap 0 reproduces the old chain of moves exactly.

Goals may be callables, evaluated in order with pol.tgt temporarily set to the previous step's goal (so IK seeded
from the commanded pose chains through the planned waypoints, as if the earlier moves had already finished).
Stiffness and grip channels blend the same way (each step's change on its own profile).

Flags: every use site is behind a flag (a conductor's `fluid=True` turns them all on).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import math

import numpy as np

from hoigenbench.agents.reference import drink_water_scripted as DW

STIFF = ("trunk", "R_arm", "L_arm", "R_hand", "L_hand", "legs")


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10 - 15 * s + 6 * s * s)


@dataclass
class Step:
    goal: Any                                   # dict (actuator -> value), full target vector, or callable(pol)
    T: float
    overlap: float | None = None                # fraction of THIS step's predecessor still running when it starts
    stiff: dict | None = None                   # {"R_arm": 1.3, ...}
    grip: dict | None = None                    # {"R_thumb": 0.5, ...}
    side: str | None = None                     # goal keys without the side prefix
    until: Callable[[], bool] | None = None     # checked once this step has started; True -> stop where the target is
    label: str = ""
    after: int | None = None                    # start no earlier than the end of step `after` (index) + delay
    delay: float = 0.0
    lazy: bool = False                          # resolve the goal (callable) when the step starts, from the observation
                                                # then (e.g. a press relative to where the hand actually is); the later
                                                # steps are re-resolved from it
    extra: dict = field(default_factory=dict)


def _grips(pol):
    from hoigenbench.agents.reference import drink_water_scripted as DW
    return DW.GRIPS


def resolve(pol, steps: list[Step], start=None) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Absolute target / stiffness / grip vectors after each step (callables evaluated in order, chained), from
    start = (targets, stiffness, grip) (default: the current ones)."""
    tg0, st0, gr0 = pol.tgt.copy(), pol.stiff.copy(), pol.grip.copy()
    if start is not None:
        tg0, st0, gr0 = (np.asarray(x, float).copy() for x in start)
    tg_keep = pol.tgt.copy()
    G = _grips(pol)
    tgs, sts, grs = [], [], []
    cur_t, cur_s, cur_g = tg0.copy(), st0.copy(), gr0.copy()
    try:
        for st in steps:
            pol.tgt = cur_t.copy()
            g = st.goal(pol) if callable(st.goal) else st.goal
            if isinstance(g, dict):
                g = pol.vec(g, st.side)
            g = np.asarray(g, float).copy()
            s = cur_s if st.stiff is None else pol.chan(st.stiff, STIFF, cur_s)
            r = cur_g if st.grip is None else pol.chan(st.grip, G, cur_g)
            tgs.append(g)
            sts.append(np.asarray(s, float).copy())
            grs.append(np.asarray(r, float).copy())
            cur_t, cur_s, cur_g = g, sts[-1], grs[-1]
    finally:
        pol.tgt = tg_keep
    return tgs, sts, grs


def schedule(steps: list[Step], overlap: float) -> list[float]:
    """Start time of each step."""
    t0 = [0.0]
    for i in range(1, len(steps)):
        ov = steps[i].overlap if steps[i].overlap is not None else overlap
        a = t0[-1] + (1.0 - min(max(ov, 0.0), 0.95)) * steps[i - 1].T
        if steps[i].after is not None:
            j = steps[i].after
            a = max(a, t0[j] + steps[j].T + steps[i].delay)
        t0.append(a)
    return t0


def blend(pol, steps: list[Step], overlap: float = 0.35, until: Callable[[], bool] | None = None,
          resolved=None, log: str | None = None):
    """Play the steps as overlapping minimum-jerk submovements (see the module docstring). Returns True if an until()
    fired (the targets then stay where they were commanded)."""
    steps = [s for s in steps if s is not None]
    if not steps:
        return False
    tgs, sts, grs = resolved if resolved is not None else resolve(pol, steps)
    q0, s0, g0 = pol.tgt.copy(), pol.stiff.copy(), pol.grip.copy()
    dq = np.diff(np.vstack([q0] + tgs), axis=0)
    ds = np.diff(np.vstack([s0] + sts), axis=0)
    dg = np.diff(np.vstack([g0] + grs), axis=0)
    t0 = schedule(steps, overlap)
    T_end = max(a + s.T for a, s in zip(t0, steps))
    n = max(1, int(round(T_end * pol.hz)))
    if log:
        pol.log.append((pol.obs["t"], "fluid", log, [round(a, 2) for a in t0], round(T_end, 2)))
    lazy = {i for i, s in enumerate(steps) if s.lazy}
    for k in range(1, n + 1):
        t = k / pol.hz
        for i in sorted(lazy):
            if t >= t0[i]:
                # resolve step i (and re-resolve the later ones) now, from the planned goal of step i - 1
                lazy.discard(i)
                prev = (tgs[i - 1], sts[i - 1], grs[i - 1]) if i > 0 else (q0, s0, g0)
                r = resolve(pol, steps[i:], start=prev)
                tgs[i:], sts[i:], grs[i:] = r[0], r[1], r[2]
                dq = np.diff(np.vstack([q0] + tgs), axis=0)
                ds = np.diff(np.vstack([s0] + sts), axis=0)
                dg = np.diff(np.vstack([g0] + grs), axis=0)
        w = np.array([minjerk((t - a) / max(s.T, 1e-6)) for a, s in zip(t0, steps)])
        pol.tgt = np.clip(q0 + w @ dq, pol.lo, pol.hi)
        pol.stiff = s0 + w @ ds
        pol.grip = g0 + w @ dg
        yield pol.action()
        if until is not None and until():
            return True
        for a, s in zip(t0, steps):
            if s.until is not None and t >= a and s.until():
                return True
    return False


def chain_T(steps: list[Step], overlap: float = 0.35) -> float:
    t0 = schedule(steps, overlap)
    return max(a + s.T for a, s in zip(t0, steps))


# ---- left hand: the reach to the bottle as one movement (transport only) -------------------------------------------
# The grasp itself (closure, settle, lift) is left.py's: this layer only times the transport and then
# hands over to left.close_and_lift(pol, n_w, Rg) (the scripted closure from the contact pose).
# Without that interface the scripted reach runs unchanged (no parallel copy of the closure here).
# Water note: blending the transport seated the palm 0.6-0.8 mm further out on the bottle (85.4-85.7 vs
# 84.8 mm from its axis) and its contact flickered (C1 -2.5 in both seeds), also with a scripted closure:
# the grasp needs more palm margin before this can be on by default.
FL_L = dict(
    fl_ov_above=0.45,     # pre-above (grasp orientation, 7 cm out, 6 cm up) starts while the rise is 45 % from its end
    fl_ov_beside=0.5,     # beside (7 cm out, level): starts halfway through the descent over the bottle
    fl_ov_in=0.3,         # in along the palm normal to the contact pose
    fl_T=(1.3, 1.3, 0.8, 1.0),   # rise / pre-above / beside / in (scripted: 1.4 / 1.4 / 0.8 / 1.2 with stops)
)


def _p(pol, k):
    return pol.P.get(k, FL_L[k])


def grasp_lift_fluid(pol):
    """left.grasp_lift_scripted's transport (the same collision-free waypoints: rise out of the lap, above-beside the
    bottle, beside, in along the palm normal) as overlapping submovements, then bottle's close_and_lift. The scripted
    transport stopped at every waypoint (4 stops; E3 at 9.0 s)."""
    from hoigenbench.agents.reference.assisted import left as LM
    from hoigenbench.agents.reference.drink_water_scripted import CYL_OPEN, fingers, frame_from
    from hoigenbench.agents.reference import grasps as G
    close = getattr(LM, "close_and_lift", None)
    P = pol.P
    if close is None:
        pol.log.append((pol.obs["t"], "fluid", "L grasp: no left.close_and_lift yet, scripted reach"))
        yield from LM.grasp_lift_scripted(pol)
        return
    z_T = pol.C["table"]["z_top"]
    bp, bR = pol.op("bottle")
    az = math.radians(P["grasp_az"])
    n_w = np.array([math.cos(az), math.sin(az), 0.0])
    w_pf, Rg, _ = G.palm_frame(P["grasp_type"], "L", bR[:, 2], bp, P["grasp_r"],
                               region=(P["grasp_z"], P["grasp_az"] + 180.0), cx=P["grasp_cx"],
                               **({} if P.get("grasp_tilt") is None else {"tilt_deg": P["grasp_tilt"]}))
    lean = DW.spine_lean(pol, pol.q_init[pol.idx["Spine1_flex"]] + P["lean1"], P["lean2"])
    if P["no_clav"]:
        lean.update({"L_clav_elev": 0.0, "L_clav_prot": 0.0})
    R_rise = frame_from([1, 0, 0], [0, 0, -1], [0.1, 0.35, 0.93], [1, 0, 0])

    def sol_at(p, R, w, extra=None):
        def f(pol_):
            sol, _ = pol_.solve("L", [("LeftHand", (0, 0, 0), np.asarray(p, float), 1.0), ("rot", "LeftHand", R, w)])
            return {**sol, **(extra or {})}
        return f
    T1, T2, T3, T4 = _p(pol, "fl_T")
    steps = [
        Step(sol_at([-0.21, -0.20, z_T + 0.10], R_rise, 0.2, {**lean, **LM.lfing(fingers(30, 1.2))}), T1, label="rise"),
        Step(sol_at(w_pf - 0.07 * n_w + [0, 0, 0.06], Rg, 0.3, LM.lfing(CYL_OPEN)), T2, overlap=_p(pol, "fl_ov_above"),
             label="above"),
        Step(sol_at(w_pf - 0.07 * n_w, Rg, 0.3), T3, overlap=_p(pol, "fl_ov_beside"), label="beside"),
        Step(sol_at(w_pf + 0.012 * n_w, Rg, 0.3), T4, overlap=_p(pol, "fl_ov_in"), label="in"),
    ]
    pol.phase = "L_reach"
    yield from blend(pol, steps, log="L transport")
    yield from close(pol, n_w, Rg)
