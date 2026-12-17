"""wbsweep: one-hand whole-body palm sweeps WITH hand orientation (2026-11-25). Plan-local, opt-in.

Built on hoigenbench/skills/_lib/lowreach2.py (unchanged): its one-hand planner (OneHandKO) has no orientation term
(only TwoHandKO has one); `OneHandOri` adds w x (fingers - goal, palm normal - goal). `WB(side, fn, T, name, ...)` is a
LowReach2 sweep whose knots come from `fn(ctx) -> (vias, target, orient or None)` at start (orient = {"fingers": world
dir, "normal": world palm normal}); options: `corr=n` (LowReach2's arm-only end correction, n iterations),
`arm_only=True` (legs / trunk frozen at the measured posture: only the arm solves), `warm=True` (first knot warm-started
from the previous WB's final planner state, blackboard "wb_x"), `bend=` (EXPERIMENTAL: nominal posture offset; had no
visible effect, see below). `HandTo(side, q, T)` sets / holds a hand shape (long fingers by "mcp" / "curl", thumb keys
"thumb_*") until the step's `until`; `flag(key)` / `Done(key)` are blackboard markers.

Measured (unload_glasses, standing, dev runs): a sweep to a palm-down hook pose over the dishwasher bar
(z 0.88) ends 1.4 mm off with corr=3 and the orientation held (fingers / normal within ~5 deg). NOT working: fine moves
after it. The planner keeps the body upright with the arm near full extension; an arm-only 4-7 cm descent then misses by
40-60 mm, a whole-body re-plan jumps posture (hip 94 deg, stance lost) unless warm-started, and the trunk tracks only
~half of a planned flexion (17 of 37 deg) so un-corrected sweeps end 4-6 cm short. Use: big sweeps only, then a
lean set explicitly (trunkramp / leanreach) before arm-only fine moves.
"""
from __future__ import annotations

import math
import os

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills._lib import lowreach2 as LR2

ARM_DOFS = ("shoulder_rot", "forearm_pron", "wrist_flex", "wrist_dev")
F = lambda k, d: float(os.environ.get(k, d))


class Done(Skill):
    claims, timeout_s = (), 1.0

    def __init__(self, key):
        self.key, self.name = key, f"done_{key}"

    def start(self, ctx):
        pass

    def step(self, ctx):
        ctx.blackboard[self.key] = True
        return Status.DONE


W_BEND = F("WB_WBEND", "0.3")


class OneHandOri(LR2.OneHandKO):
    """OneHandKO + hand-orientation residual terms (TwoHandKO's form: w x (axis - goal) for fingers / palm normal)."""

    def __init__(self, *a, orient=None, bend=None, **k):
        super().__init__(*a, **k)
        self.orient = orient
        self.xn = None
        if bend is not None:                     # nominal posture = start + bend on (hip, knee, ankle, spine1/2/chest)
            self.xn = np.array(self.x0(), float)
            self.xn[3:9] += np.asarray(bend, float)

    def residual(self, x, target, com_ap, w_hand=30.0, w_reg=0.05, x_nom=None):
        if x_nom is None and self.xn is not None:
            x_nom, w_reg = self.xn, W_BEND
        r = super().residual(x, target, com_ap, w_hand, w_reg, x_nom)
        o = (self.orient or {}).get(self.side)
        if not o:
            return r
        R = self.d.xmat[self.hand].reshape(3, 3)
        f, nrm = R[:, 0] * (-1.0 if self.side == "R" else 1.0), -R[:, 2]
        ex = []
        if o.get("fingers") is not None:
            ex += list(o["w"] * (f - np.asarray(o["fingers"], float)))
        if o.get("normal") is not None:
            ex += list(o["w"] * (nrm - np.asarray(o["normal"], float)))
        return np.r_[r, ex]


class WB(LR2.LowReach2):
    """One blended whole-body sweep of `side`'s palm through vias to a target (+ hand orientation), planned at start."""

    def __init__(self, side, fn, T, name, n_way=8, orient_w=30.0, scene_geoms=("table_top",),
                 arm_dofs=ARM_DOFS, settle=0.0, arm_only=False, warm=True, corr=0, corr_period=0.4, bend=None):
        super().__init__({side: np.zeros(3)}, T=T, n_way=n_way, settle=settle, correct=corr > 0, arm_dofs=arm_dofs,
                         scene_geoms=scene_geoms, corr_iters=max(corr, 1), corr_period=corr_period, name=name)
        self.fn, self.side1, self.ow, self.arm_only, self.warm = fn, side, float(orient_w), bool(arm_only), warm
        self.bend = bend

    def planner(self, ctx):
        pl = OneHandOri(ctx, self.sides[0], self.mode, self.obst, scene_geoms=self.scene_geoms, orient=self.orient,
                        bend=self.bend, **self.pkw)
        self._pl = pl
        return pl

    def start(self, ctx):
        via, tg, ori = self.fn(ctx)
        s = self.side1
        self.via = [{s: np.asarray(v, float)} for v in via]
        self.targets2 = {s: np.asarray(tg, float)}
        self.target = self.targets2[s]
        self.orient = None if ori is None else {s: {"w": self.ow, **ori}}
        if self.arm_only:
            orig = LR2.solve
            LR2.solve = lambda pl, tg, com, x_init=None, w_hand=30.0, free=None: orig(pl, tg, com, x_init=x_init,
                                                                                    w_hand=w_hand, free=pl.arm_idx())
            try:
                super().start(ctx)
            finally:
                LR2.solve = orig
        else:
            xw = ctx.blackboard.get("wb_x") if self.warm else None
            orig = LR2.solve
            first = [True]

            def _solve(pl, tg, com, x_init=None, w_hand=30.0, free=None):
                if first[0] and xw is not None:
                    x_init = xw
                first[0] = False
                return orig(pl, tg, com, x_init=x_init, w_hand=w_hand, free=free)
            LR2.solve = _solve
            try:
                super().start(ctx)
            finally:
                LR2.solve = orig
        ctx.blackboard["wb_x"] = self._x_final
        print(f"PLAN {self.name} t {ctx.t:.2f} " + " ".join(
            f"{r.get('err' + s + '_mm', -1):.0f}/c{r.get('clear_mm', -1):.0f}" for r in self.info_rows)
              + " | hip/knee/sp1 " + " ".join(f"{math.degrees(q.get('R_hip_flex', 0)):.0f}/{math.degrees(q.get('R_knee_flex', 0)):.0f}/"
                                          f"{math.degrees(q.get('Spine1_flex', 0)):.0f}" for q in self.path[1::2]), flush=True)


class HandTo(Skill):
    """Hand joints to `q` (dict suffix -> rad for the long fingers: mcp / curl; thumb keys as given) over T, then held
    (stiffness / effort written every tick) until the step's `until`."""

    def __init__(self, side, q, T=0.5, effort=1.0, stiff=1.0, name="hand"):
        self.side, self.q, self.T, self.eff, self.stf, self.name = side, q, float(T), effort, stiff, name
        self.claims, self.timeout_s = (f"{side}_hand",), None

    def start(self, ctx):
        s = self.side
        self.goal = {}
        for f in ("index", "middle", "ring", "little"):
            if "mcp" in self.q:
                self.goal[f"{s}_{f}_mcp_flex"] = self.q["mcp"]
            if "curl" in self.q:
                self.goal[f"{s}_{f}_curl"] = self.q["curl"]
            if "abd" in self.q:
                self.goal[f"{s}_{f}_mcp_abd"] = 0.0
        for k, v in self.q.items():
            if k.startswith("thumb"):
                self.goal[f"{s}_{k}"] = v
        lo = {k: ctx.kin.m.actuator(k).ctrlrange[0] for k in self.goal} if hasattr(ctx.kin, "m") else {}
        self.q0 = {k: float(ctx.cmd.targets[ctx.cmd.index[k]]) for k in self.goal}
        self.t0 = float(ctx.t)

    def step(self, ctx):
        u = min(1.0, (ctx.t - self.t0) / max(self.T, 1e-3))
        u = u * u * (3 - 2 * u)
        ctx.cmd.set_many({k: self.q0[k] + u * (v - self.q0[k]) for k, v in self.goal.items()})
        ctx.cmd.stiff(f"{self.side}_hand", self.stf)
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", self.eff)
        return Status.RUNNING


def flag(k):
    return lambda c: bool(c.blackboard.get(k))




# ---- dishwasher (builder hoigenbench/sim/objects/dishwasher.py): drop-down door bar point at door angle q ----
def dw_bar_point(ctx, q_rad, x, door="dw_door", bar_closed=None):
    """World point on the door bar's axis at station x for door angle q (rotation about +x through the hinge pivot).
    bar_closed: the bar axis point (y, z) when closed (default (-0.08, 0.785) for the builder at its defaults)."""
    piv = np.asarray(ctx.info["constants"]["objects"][door]["joint"]["pivot_world"], float)
    y0, z0 = bar_closed or (-0.08, 0.785)
    r = np.array([x, y0, z0]) - piv
    c, s = math.cos(q_rad), math.sin(q_rad)
    return piv + np.array([r[0], c * r[1] - s * r[2], s * r[1] + c * r[2]])
