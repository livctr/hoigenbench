"""(Copied unchanged from reference/liquid_medicine/door.py, 2026-11-22, the same cabinet.) DoorRide (2026-11-21; plan-local to liquid_medicine): the cabinet door swung open by the hand that
hooks its bar, the wrist riding RIGIDLY with the door (a person pulls the handle and walks the hand round the hinge).

Why: the handle family's hook (tune {"grasp": "hook"}) takes the bar and its actuate opens the door to ~18-22 deg, then
the hook slips (dev runs): its carry does not turn the hand with the door. Here the wrist pose at the start of
the ride is moved about the hinge axis with the door (dd.Leaf.move), IK-solved at plan time every 5 deg (FH.chain, one
warm-started branch: an offline scan found hand azimuths -60..60 clean on this bar), and the commanded joint posture
is interpolated at a commanded door angle that follows a minimum-jerk profile but never leads the MEASURED door angle by
more than `lead` (the hand pulls the door by the hook; it never runs off the bar). Reads obs / constants / ctx.kin
only; the hand lane stays with the family's hold."""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status


def _mj(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (10 - 15 * u + 6 * u * u)


class DoorRide(Skill):
    name = "door_ride"

    def __init__(self, side, leaf, q_target, *, T=2.2, lead_deg=8.0, step_deg=5.0, stiff=1.1, tol_deg=2.0,
                 timeout_s=6.0, extra_turn=0.0):
        self.side, self.leaf_name, self.qT = side, leaf, float(q_target)
        self.T, self.lead, self.qstep = float(T), math.radians(lead_deg), math.radians(step_deg)
        self.stiff, self.tol, self.timeout_s = stiff, math.radians(tol_deg), timeout_s
        self.extra_turn = float(extra_turn)       # rad of extra wrist turn about the hinge axis per rad of door (0 = rigid)
        self.claims = (f"{side}_arm",)

    def start(self, ctx):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from _lib import drawer_door as dd, finehand as FH
        from hoigenbench.skills.kin import Pose
        from hoigenbench.skills.reach import commanded
        self.leaf = dd.Leaf(ctx, self.leaf_name)
        self.arm = FH.arm_names(ctx.info, self.side)
        hn = FH.hand_names(ctx.info, self.side)
        qa = commanded(ctx, self.arm)
        qh = commanded(ctx, hn)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded({**qa, **qh}); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        self.q0 = float(self.leaf.q(ctx))
        n = max(2, int(math.ceil(abs(self.qT - self.q0) / self.qstep)) + 1)
        self.qs = np.linspace(self.q0, self.qT, n)
        poses = []
        for q in self.qs:
            p, R = self.leaf.move(W.p, W.R, self.q0, q)
            if self.extra_turn:
                p2, R2 = self.leaf.move(p, R, 0.0, self.extra_turn * (q - self.q0))
                R = R2
            poses.append(Pose(p, R))
        ko = FH.keep_outs(ctx, self.side)
        out = FH.chain(ctx, self.side, poses, [qh] * n, ko, seed={**qa, **qh})
        self.knots = [{a: float(q[a]) for a in self.arm} for q, _ in out]
        # the first knot is the posture as commanded now (no jump); later knots keep its offset from the IK solution
        off = {a: qa[a] - self.knots[0][a] for a in self.arm}
        self.knots = [{a: kq[a] + off[a] for a in self.arm} for kq in self.knots]
        ctx.mark(skill=self.name, event="plan", q0=round(math.degrees(self.q0), 1), n=n,
                 ik_mm=[round(1e3 * s.pos_err_m, 1) for _, s in out][::3])
        self.t0, self.qc = ctx.t, self.q0

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        qm = float(self.leaf.q(ctx))
        qp = self.q0 + (self.qT - self.q0) * _mj((ctx.t - self.t0) / self.T)
        self.qc = max(self.qc, min(qp, qm + self.lead))
        x = (self.qc - self.q0) / max(1e-9, self.qs[-1] - self.q0) * (len(self.qs) - 1)
        i = min(len(self.qs) - 2, int(x)); u = x - i
        write(ctx, {a: (1 - u) * self.knots[i][a] + u * self.knots[i + 1][a] for a in self.arm})
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        if qm >= self.qT - self.tol or (ctx.t - self.t0 > self.T + 0.6 and qm >= self.qT - 2.5 * self.tol):
            ctx.mark(skill=self.name, event="done", q=round(math.degrees(qm), 1))
            return Status.DONE
        if ctx.t - self.t0 > self.timeout_s:
            ctx.mark(skill=self.name, event="timeout", q=round(math.degrees(qm), 1), qc=round(math.degrees(self.qc), 1))
            return Status.FAILED
        return Status.RUNNING


class DoorClose(DoorRide):
    """refill_soap: DoorRide run the other way: the hand that hooks the bar walks the door shut round the hinge
    (rigid wrist, plan-time IK knots every step_deg), the commanded door angle following a minimum-jerk profile to
    q_target (a little past shut, so the magnetic catch is reached) but never more than `lead` ahead of the MEASURED angle
    (the hand pushes the door by the bar; it never runs off it). DONE when the door is within tol of shut."""
    name = "door_close"

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        qm = float(self.leaf.q(ctx))
        qp = self.q0 + (self.qT - self.q0) * _mj((ctx.t - self.t0) / self.T)
        self.qc = min(self.qc, max(qp, qm - self.lead))
        x = (self.qc - self.q0) / min(-1e-9, self.qs[-1] - self.q0) * (len(self.qs) - 1)
        i = min(len(self.qs) - 2, max(0, int(x))); u = min(1.0, max(0.0, x - i))
        write(ctx, {a: (1 - u) * self.knots[i][a] + u * self.knots[i + 1][a] for a in self.arm})
        ctx.cmd.stiff(f"{self.side}_arm", self.stiff)
        if qm <= self.tol or (ctx.t - self.t0 > self.T + 0.6 and qm <= 2.5 * self.tol):
            ctx.mark(skill=self.name, event="done", q=round(math.degrees(qm), 1))
            return Status.DONE
        if ctx.t - self.t0 > self.timeout_s:
            ctx.mark(skill=self.name, event="timeout", q=round(math.degrees(qm), 1), qc=round(math.degrees(self.qc), 1))
            return Status.FAILED
        return Status.RUNNING
