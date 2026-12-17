"""Force-trimmed joint path (2026-11-24): a FH.JointPath whose knots are blended between TWO pre-solved
chains (A = shallow, B = deep along the press direction) by a slow integral loop on a measured contact force.
No IK per tick: q = (1 - b) * pathA(s) + b * pathB(s); db/dt = k * (F_target - F_filtered), b in [b_min, b_max],
integrated only while the path parameter is inside `active` (the contact part)."""
from __future__ import annotations

import numpy as np

from . import finehand as FH


class ForcePath(FH.JointPath):
    name = "force_path"

    def __init__(self, side, knots2, T, force, target=3.0, k=0.12, b0=0.3, b_lim=(-0.2, 1.2), active=(0.0, 1.0),
                 tau_f=0.08, ramp=0.12, **kw):
        """knots2(ctx) -> (knotsA, knotsB), equal length / keys; force(ctx) -> N; active = (first, last) knot index
        (1-based, as returned) between which the loop runs; k in 1/(N s) of blend."""
        self._k2 = knots2
        super().__init__(side, lambda c: self._split(c), T, **kw)
        self.force, self.target, self.k, self.b, self.b_lim = force, float(target), float(k), float(b0), b_lim
        self.active, self.tau_f, self.Ff, self.ramp = active, float(tau_f), 0.0, float(ramp)

    def _split(self, ctx):
        A, B = self._k2(ctx)
        self._B = B
        return A

    def start(self, ctx):
        super().start(ctx)
        q0 = dict(zip(self.names, self.Q[0]))
        QB = np.array([self.Q[0]] + [[dict(q0, **kq)[n] for n in self.names] for kq in self._B])
        self.QA, self.MA = self.Q, self.Mt
        MB = np.zeros_like(QB)
        for i in range(1, len(QB) - 1):
            MB[i] = (QB[i + 1] - QB[i - 1]) / max(self.S[i + 1] - self.S[i - 1], 1e-9)
        self.QB, self.MB = QB, MB
        self._log = []

    def path(self, s_):
        self.Q, self.Mt = self.QA, self.MA
        a = super().path(s_)
        self.Q, self.Mt = self.QB, self.MB
        b = super().path(s_)
        self.Q, self.Mt = self.QA, self.MA
        return (1.0 - self.b) * a + self.b * b

    def progress(self):
        if self.profile != "trap":
            return super().progress()
        r, t = self.ramp, self.tau                           # constant speed with cosine ramps of length r at both ends
        vm = 1.0 / (1.0 - r)
        f = lambda x: 0.5 * vm * (x - r / np.pi * np.sin(np.pi * x / r))
        if t < r:
            return float(f(t))
        if t > 1.0 - r:
            return float(1.0 - f(1.0 - t))
        return float(0.5 * vm * r + vm * (t - r))

    def step(self, ctx):
        F = float(self.force(ctx))
        al = ctx.dt / max(self.tau_f, ctx.dt)
        self.Ff += al * (F - self.Ff)
        s_ = self.progress()
        i0, i1 = self.active() if callable(self.active) else self.active
        if self.S[min(i0, len(self.S) - 1)] <= s_ <= self.S[min(i1, len(self.S) - 1)]:
            self.b = float(np.clip(self.b + self.k * (self.target - self.Ff) * ctx.dt, *self.b_lim))
            if int(ctx.t * 4) != int((ctx.t - ctx.dt) * 4):
                ctx.mark(skill=self.name, event="trim", b=round(self.b, 3), F=round(self.Ff, 2))
        return super().step(ctx)
