"""tipservo: closed-loop fingertip / hand-point placement. OPT-IN, plan-local.

Why: an open-loop joint path leaves a pointing fingertip 14-20 mm short of its IK target (measured vs commanded, no
contact); buttons, tabs, lids and thin handles need <= 3 mm. TipServo drives a point fixed in the wrist frame (a finger
pad, a pinch centre) through waypoints by IK + min-jerk joint moves and, after each arrival, feeds the MEASURED point's
error back into the next solve (up to `servo` fixes per waypoint); the accumulated bias is carried to later waypoints.
Waypoint targets may be callables of ctx (e.g. a point on a held / measured object: legitimate sensing).

    from _lib.tipservo import TipServo
    Step("press", TipServo("L", wps, pt_loc, hand_q, ko=FH.keep_outs(ctx, "L"), until=fn), lane="L")
    wps(ctx) -> [{"p": array | fn(ctx) -> world target, "R": wrist R (3x3), "T": s, "servo": n fixes, "Tf": s per fix}]
    pt_loc / hand_q / ko: values or fn(ctx), read at start (after wps). trunk: None = arm only (trunk untouched);
    True = trunk solved with the arm (claims the trunk); fn(ctx) -> {trunk joint: rad} = arm solved on that posture.
Seen in sim (toothpaste_brush): a flip-cap tab pushed open by the index (<= 2.5 mm, 1.7 N) and a
pinch centre brought onto a 13 mm brush handle 0.65 m from the shoulder with trunk=True (<= 4.3 mm).
Limits: the fix assumes the wrist R is reached; a waypoint whose IK is > ~5 mm out is not repaired by the feedback.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.skills.kin import Pose

from . import finehand as FH
from . import pickplace as PP


class TipServo(FH.Skill):
    """A point of the hand (pt_loc, wrist frame: a finger pad) driven through waypoints wps(ctx) -> [{"p": fn(ctx) -> world
    target | array, "R": wrist R, "T": s, "servo": n}] by arm-only IK + min-jerk joint moves; after each arrival the MEASURED
    point is compared with the target and the pose re-commanded by the error up to `servo` times (tol_mm). until(ctx) ends it."""
    name = "tip_servo"

    def __init__(self, side, wps, pt_loc, hand_q, ko=None, until=None, tol_mm=2.5, effort=None, name=None, timeout_s=20.0, trunk=None):
        self.trunk = trunk                    # None: arm only; True: trunk solved with the arm; fn(ctx) -> {trunk joint: rad}: arm solved on that posture
        self.side, self.wps_fn, self.pt_fn, self.hq_fn, self.ko_fn = side, wps, pt_loc, hand_q, ko
        self.until, self.tol, self.effort, self.timeout_s = until, tol_mm * 1e-3, effort, timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand") + (("trunk",) if trunk else ())
        if name:
            self.name = name

    def _meas(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return np.asarray(W.p, float) + np.asarray(W.R, float) @ self.pt

    def _go(self, ctx, pose, T):
        tr = lambda n: n.split("_")[0] in ("Spine1", "Spine2", "Chest")
        tq = dict(self.trunk(ctx)) if callable(self.trunk) else None
        w = self.wps[self.i]                  # wp keys: "restart": False = no IK restarts at the first waypoint; "seed": {joint: rad} = IK seed
        sd = w.get("seed") if self.nfix == 0 else None      # (solve the far end of a chain first and seed back from it: one arm branch for pick + lift)
        sol = FH.solve(ctx, self.side, pose, self.hq, self.ko, seed=({**sd, **(tq or {})} if sd else tq), restarts=self.i == 0 and self.nfix == 0 and w.get("restart", True) and not sd, trunk=self.trunk is True)   # wp key "restart": False = seed from the present posture (a restart can change the arm branch and sweep the hand sideways)
        q = {n: float(v) for n, v in FH.arm_q(sol, self.side, self.hq).items() if not tr(n)}
        if self.trunk is True:
            q.update({n: float(v) for n, v in sol.targets.items() if tr(n)})
        elif tq:
            q.update({n: float(v) for n, v in tq.items()})
        a = PP.commanded(ctx, list(q))
        self.mv = (ctx.t, float(T), a, q)
        self.rot_deg = float(np.degrees(getattr(sol, "rot_err_rad", 0.0)))
        return sol.pos_err_m

    def _next(self, ctx):
        w = self.wps[self.i]
        self.tgt = np.asarray(w["p"](ctx) if callable(w["p"]) else w["p"], float)
        self.R, self.nfix = np.asarray(w["R"], float), 0
        e = self._go(ctx, Pose(self.tgt - self.R @ self.pt + self.bias, self.R), w.get("T", 0.6))
        ctx.mark(skill=self.name, event="wp", i=self.i, ik_mm=round(e * 1e3, 1), rot_deg=round(self.rot_deg, 1), tgt=np.round(self.tgt, 3).tolist())

    def start(self, ctx):
        FH.ArmDriver.of(ctx, self.side).claim(self)
        self.wps = self.wps_fn(ctx)
        self.hq = self.hq_fn(ctx) if callable(self.hq_fn) else dict(self.hq_fn)
        self.pt = np.asarray(self.pt_fn(ctx) if callable(self.pt_fn) else self.pt_fn, float)
        self.ko = self.ko_fn(ctx) if callable(self.ko_fn) else self.ko_fn
        self.i, self.nfix, self.bias = 0, 0, np.zeros(3)      # bias: the measured shortfall so far, carried to the next waypoint
        self.t_expected_end = ctx.t + sum(w.get("T", 0.6) for w in self.wps) + 1.0
        self._next(ctx)

    def step(self, ctx):
        if FH.ArmDriver.of(ctx, self.side).superseded(self):
            return FH.Status.DONE
        t0, T, a, b = self.mv
        u = PP._M.minjerk(float(np.clip((ctx.t - t0) / T, 0.0, 1.0)))
        FH.write(ctx, {n: a[n] + u * (b[n] - a[n]) for n in b})
        if self.effort is not None:
            PP.grip_effort(ctx, self.side, self.effort)
        if self.until is not None and self.until(ctx):
            ctx.mark(skill=self.name, event="until", i=self.i)
            return FH.Status.DONE
        if ctx.t - t0 >= T + 0.05:
            w = self.wps[self.i]
            e = self.tgt - self._meas(ctx)
            if self.nfix < int(w.get("servo", 0)) and np.linalg.norm(e) > self.tol:
                self.nfix += 1
                self.bias = self.bias + e
                self._go(ctx, Pose(self.tgt - self.R @ self.pt + self.bias, self.R), w.get("Tf", 0.3))
                ctx.mark(skill=self.name, event="fix", i=self.i, e_mm=np.round(e * 1e3, 1).tolist())
            else:
                ctx.mark(skill=self.name, event="at", i=self.i, e_mm=np.round(e * 1e3, 1).tolist())
                self.i += 1
                if self.i >= len(self.wps):
                    return FH.Status.DONE
                self._next(ctx)
        return FH.Status.RUNNING

    def stop(self, ctx):
        pass
