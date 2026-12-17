"""PinchPickPlace whose REACH (start -> pre -> grasp) is planned by _lib/armplan.plan_path (2026-12-02).

Opt-in. Why: the library pinch with trunk=True solves its lap via / pre / grasp knots one by one with a free trunk; the
trunk can swing out and back between knots (toothpaste_brush first reach: Chest vs Hips 69 deg/s, chest into the chair
back 203 N). Here the reach is one armplan path (trunk "fixed" by default: the seated posture), clearance-checked, run on
the same Catmull-Rom / minimum-jerk law as FH.JointPath. The planned grasp knot replaces the library's (the carry starts
from it, no jump); grasp, close, carry, place and release are the library's, unchanged.

    pa = APReachPP("R", "tube", grasp_fn, goal_fn, ..., ap_kw={"trunk": "fixed"}, ap_dwell=0.3)

ap_kw: extra plan_path keywords (trunk, T, v_peak, idle, margin, trunk_limit, ...). ap_T_scale stretches the planned T.
ap_dwell: seconds held at the grasp knot before the close. Logs event "apreach" (ok, T, knots) and prints AP.table.
Measured (toothpaste_brush dev run): trunk 0-9 s 12.7 deg/s (library 69.4), no chest-backrest contact
(library 202.8 N), tube picked and stood within 3-6 mm of the library's spot. Plan time: grasp 5.2 mm short (arm near full
extension) with the trunk fixed; the pinch still closed (5.6 N).
"""
from __future__ import annotations

import numpy as np

from . import armplan as AP
from . import pickplace as PP
from hoigenbench.skills import motion as _M


def joint_path_fn(ctx, side, names, q0, knots, T):
    """f(tau) -> joint vector over `names` (f.T = T): FH.JointPath's law (knots parameterised by wrist travel, Hermite
    with Catmull-Rom tangents, minimum-jerk progress) from q0 through `knots` (dicts; missing names hold q0)."""
    kin = ctx.kin
    Q = [dict(q0)] + [dict(q0, **{n: float(v) for n, v in kq.items() if n in q0}) for kq in knots]
    Qa = np.array([[q[n] for n in names] for q in Q])
    wp = []
    for q in Q:
        kin.sync(ctx.obs["mj_qpos"]); kin.set_commanded(ctx.cmd.targets); kin.set_commanded(q); kin._fk()
        wp.append(kin.wrist(side).p.copy())
    kin.sync(ctx.obs["mj_qpos"])
    seg = np.array([np.linalg.norm(wp[i + 1] - wp[i]) + 0.02 * np.linalg.norm(Qa[i + 1] - Qa[i]) for i in range(len(wp) - 1)])
    Sx = np.concatenate([[0.0], np.cumsum(seg) / max(seg.sum(), 1e-9)])
    Mt = np.zeros_like(Qa)
    for i in range(1, len(Qa) - 1):
        Mt[i] = (Qa[i + 1] - Qa[i - 1]) / max(Sx[i + 1] - Sx[i - 1], 1e-9)

    def f(tau):
        s_ = _M.minjerk(float(np.clip(tau / T, 0.0, 1.0)))
        i = int(np.clip(np.searchsorted(Sx, s_, side="right") - 1, 0, len(Sx) - 2))
        h = Sx[i + 1] - Sx[i]
        t = float(np.clip((s_ - Sx[i]) / max(h, 1e-9), 0.0, 1.0))
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * Qa[i] + h10 * h * Mt[i] + h01 * Qa[i + 1] + h11 * h * Mt[i + 1]
    f.T = float(T)
    return f, Qa[-1]


class APReachPP(PP.PinchPickPlace):
    """See the module docstring."""

    def __init__(self, *a, ap_kw=None, ap_T_scale=1.0, ap_dwell=0.3, **kw):
        super().__init__(*a, **kw)
        self.ap_kw, self.ap_T_scale, self.ap_dwell = dict(ap_kw or {}), float(ap_T_scale), float(ap_dwell)

    def start(self, ctx):
        super().start(ctx)
        hq = {n: float(v) for n, v in self.q_open.items()}
        kw = {"trunk": "fixed", **self.ap_kw}
        res = AP.plan_path(ctx, self.side, [self.poses[0], self.poses[1]], hand_q=hq, allow=(self.obj,), **kw)
        print(AP.table(res.report, tag="APReach "), flush=True)
        ctx.mark(skill=self.name, event="apreach", ok=bool(res.ok), T=round(float(res.T), 2), n=len(res.knots))
        T = float(res.T) * self.ap_T_scale
        f, q_end = joint_path_fn(ctx, self.side, list(self.names), dict(self.q_start), res.knots, T)
        g = lambda tau, f=f: f(tau)
        g.T = T + self.ap_dwell
        self._spl_reach, self.Tr = g, g.T
        self.qs = list(self.qs)
        self.qs[1] = dict(zip(self.names, q_end))
        self.t_expected_end = ctx.t + self.Tr + 0.6 + self.Tc + 1.5
