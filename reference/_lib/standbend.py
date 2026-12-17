"""Explicit standing bend / squat with a prescribed posture (2026-11-25). Opt-in.

`Bend(spine_deg, knee_deg)` flexes the three spinal joints by spine_deg in all (equal thirds, clipped to their ranges)
and the knees to knee_deg; the hip flexion is SOLVED so that the feet stay planted and the centre of mass stays at the
balance controller's reference (standing.LowPosturePlanner, no hand target, arms untouched). One minimum-jerk sweep.
`Unbend()` plays the stored path back. Use it BEFORE an arm-only reach to a low target: a whole-body reach planner
left to choose the bend itself picked extreme postures (spine-only 70 deg, or hip 94 deg) on unload_glasses.
Measured (unload_glasses, pure bend): commanded vs achieved within 0.5-3 deg on hip / knee /
spine, margin >= 52 mm, for spine 30-60 / knee 20-30 (hip 30-53) in 1.0-4.0 s.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills import standing as SS
from hoigenbench.skills.context import Skill, Status

KEY = "standbend_path"


def plan_bend(ctx, spine_deg: float, knee_deg: float, n: int = 8, spine_split=(1 / 3, 1 / 3, 1 / 3)):
    """Joint-target waypoints (list of dicts, the first = the present posture) and the final planner x."""
    from scipy.optimize import least_squares
    pl = SS.LowPosturePlanner(ctx, "R", None)
    ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
    x0 = pl.x0()
    if ref is None:                # fix: balance v1 scenes have no stance_ref, and the planner's subtree_com is not
        pl.apply(x0)               # computed before the first apply (com_ap() returned -anchor_y: a COM target ~0.5 m
    com = float(ref[0]) if ref is not None else pl.com_ap()   # ahead in sweep_floor -> hip 70 deg, stance lost forward)
    lo, hi = pl.bounds()
    xs = x0.copy()
    xs[4] = math.radians(knee_deg)
    xs[6:9] = x0[6:9] + math.radians(spine_deg) * np.asarray(spine_split, float)
    fz = [4, 6, 7, 8] + list(range(9, len(x0)))[:3]          # knee, spine, arm prescribed / kept; hip + root solved
    xs = np.clip(xs, lo + 1e-6, hi - 1e-6)
    path, x = [pl.targets(x0)], x0.copy()
    for k in range(1, n + 1):
        xk = x.copy()
        xk[fz] = x0[fz] + k / n * (xs[fz] - x0[fz])
        l2, h2 = lo.copy(), hi.copy()
        l2[fz], h2[fz] = xk[fz] - 1e-7, xk[fz] + 1e-7
        x = least_squares(pl.residual, np.clip(xk, l2 + 1e-8, h2 - 1e-8), bounds=(l2, h2), args=(None, com, 0.0),
                          max_nfev=300).x
        path.append(pl.targets(x))
    arm = {f"R_{j}" for j in SS.LOW_ARM}
    path = [{k: v for k, v in q.items() if k not in arm} for q in path]
    return path, x


class Bend(Skill):
    claims, timeout_s = ("legs", "trunk"), None

    def __init__(self, spine_deg=30.0, knee_deg=20.0, T=2.2, settle=0.2, name="bend", key=KEY, **kw):
        self.sp, self.kn, self.T, self.settle, self.name, self.key, self.kw = spine_deg, knee_deg, float(T), settle, name, key, kw

    def start(self, ctx):
        self.path, x = plan_bend(ctx, self.sp, self.kn, **self.kw)
        self.path[0] = {k: float(ctx.cmd.targets[ctx.cmd.index[k]]) for k in self.path[0]}
        ctx.blackboard[self.key] = self.path
        self.t0 = float(ctx.t)
        ctx.mark(skill=self.name, event="bend_plan", hip_deg=round(math.degrees(x[3]), 1), pitch_deg=round(math.degrees(x[2]), 1),
                 dz_mm=round(1e3 * x[1], 1))

    def _set(self, ctx, u):
        n = len(self.path) - 1
        f = min(max(u, 0.0) * n, n - 1e-9)
        i = int(f)
        a = f - i
        for k in self.path[0]:
            ctx.cmd.set(k, (1 - a) * self.path[i][k] + a * self.path[i + 1][k])

    def step(self, ctx):
        te = ctx.t - self.t0
        self._set(ctx, M.minjerk(te / self.T))
        return Status.DONE if te >= self.T + self.settle else Status.RUNNING


class Unbend(Bend):
    """Back along the stored bend path (from the posture commanded now) to its first posture."""

    def __init__(self, T=2.2, settle=0.3, name="unbend", key=KEY):
        super().__init__(0, 0, T, settle, name, key)

    def start(self, ctx):
        p = list(ctx.blackboard[self.key])
        now = {k: float(ctx.cmd.targets[ctx.cmd.index[k]]) for k in p[0]}
        self.path = [now] + p[-2::-1]
        self.t0 = float(ctx.t)
