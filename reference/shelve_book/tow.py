"""Force-regulated fingertip tow (plan-local). Two joint-knot sets along the same planar fingertip path, one with
the tips above the surface (hi) and one below it (lo); each tick the arm command is the blend (1 - w) q_hi(s) + w q_lo(s)
on a minimum-jerk progress s, and w follows the observed hand-object contact force toward f_des (integral law). The
progress waits (gate) until the contact force first reaches f_des / 2. Reads only obs contacts; no hooks."""
import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.reach import ArmDriver, commanded, write


def hand_force(ctx, side, prefix):
    S = ("Right" if side == "R" else "Left") + "Hand"
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(S) and b.startswith(prefix):
                tot += float(c["force"])
    return tot


def _spline(Q):
    Q = np.asarray(Q, float)
    n = len(Q)
    S = np.linspace(0.0, 1.0, n)
    Mt = np.zeros_like(Q)
    for i in range(1, n - 1):
        Mt[i] = (Q[i + 1] - Q[i - 1]) / (S[i + 1] - S[i - 1])

    def f(s_):
        i = int(np.clip(np.searchsorted(S, s_, side="right") - 1, 0, n - 2))
        h = S[i + 1] - S[i]
        t = float(np.clip((s_ - S[i]) / h, 0.0, 1.0))
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * Q[i] + h10 * h * Mt[i] + h01 * Q[i + 1] + h11 * h * Mt[i + 1]
    return f


class TowPath(Skill):
    name = "tow_path"

    def __init__(self, side, knots_hi, knots_lo, T, f_des=6.0, gain=1.5, w0=0.5, obj="book", efforts=None, stiff=None, min_rate=0.15,
                 timeout_s=None, name=None, log=None, until=None):
        self.until = until
        self.side, self.T, self.f_des, self.gain, self.w = side, float(T), float(f_des), float(gain), float(w0)
        self.names = list(knots_hi[0])
        self.hi = _spline([[q[n] for n in self.names] for q in knots_hi])
        self.lo = _spline([[q[n] for n in self.names] for q in knots_lo])
        self.obj, self.efforts, self.stiff = obj, dict(efforts or {}), dict(stiff or {})
        self.min_rate = float(min_rate)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s if timeout_s is not None else self.T + 4.0
        self.log = log if log is not None else []
        if name:
            self.name = name

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.tau, self.engaged, self.t0 = 0.0, False, ctx.t
        self.t_expected_end = ctx.t + self.T + 0.5
        ctx.mark(skill=self.name, event="start")

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        F = hand_force(ctx, self.side, self.obj)
        if not self.engaged and F >= 0.5 * self.f_des:
            self.engaged = True
            ctx.mark(skill=self.name, event="engaged", F=round(F, 2), w=round(self.w, 3))
        self.w = float(np.clip(self.w + ctx.dt * self.gain * (self.f_des - F) / self.f_des, 0.0, 1.0))
        if self.engaged or ctx.t - self.t0 > 1.0:              # progress slows while the press is light
            rate = float(np.clip((F / self.f_des - 0.4) / 0.4, self.min_rate, 1.0))
            self.tau = min(1.0, self.tau + rate * ctx.dt / self.T)
        s_ = M.minjerk(self.tau)
        q = (1 - self.w) * self.hi(s_) + self.w * self.lo(s_)
        write(ctx, dict(zip(self.names, q)))
        for ch, e in self.efforts.items():
            ctx.cmd.effort(ch, e)
        for g, v in self.stiff.items():
            ctx.cmd.stiff(g, v)
        if int(round(ctx.t * 60)) % 6 == 0:
            ctx.mark(skill=self.name, event="f", F=round(F, 2), w=round(self.w, 3), s=round(s_, 3))
        if self.until is not None and self.until(ctx):
            return Status.DONE
        return Status.DONE if self.tau >= 1.0 else Status.RUNNING
