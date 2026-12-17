"""jointtakeoff: a joint-space take-off from the lap to an elbow-out pre-reach posture (2026-11-24). OPT-IN.

Why: a library Reach that starts at the seated rest pose lifts the wrist straight up for its first 0.2-0.4 s; the per-tick
IK has no posture term, so the elbow goes back and IN (toys_in_lidded_bin: shoulder abduction 13 -> -13 deg in 0.4 s) and
the upper arm grazes the chest (57-248 N between runs), and the arm then stays in that tucked branch for the whole
following stroke (lid_open: abduction -22 deg, Chest-RightArm 110 N).

    from _lib import jointtakeoff as JT
    Step("R_off", JT.JointTakeoff("R", pose=lambda c: pre_wrist_pose, T=0.6, abd=0.4), lane="R"),
    Step("R_reach", Reach("R", ...), lane="R", after="R_off", overlap_s=0.05)

pose=None (the tested form): the posture is the commanded arm + `abd` on the shoulder abduction + `nom` {joint: rad}
offsets (e.g. {"elbow_flex": 0.35, "shoulder_rot": -0.1}); the event logs the wrist's move (wrist_move_mm: it must rise).
With a pose, start() solves `pose(ctx)` (a wrist Pose part-way to the reach goal; only the POSTURE matters, an error of some mm is
fine) from the commanded arm with a nominal posture = the commanded arm with the shoulder abducted by `abd` rad and the
armguard trunk keep-out (`margin` m), then checks the joint-space minimum-jerk blend rest -> that posture by forward
kinematics (`n` samples; exact upper-arm / forearm distance to Hips + Spine + Chest). The blend passes when the arm never
comes closer to the trunk than at the start (minus `tol`) and is `margin` clear from path parameter `u_clear` on;
otherwise the smallest sin^2 bump of `bump_joint` (default shoulder_abd; zero at both ends) from `bumps` that passes is
added (none passes: the best one, event ok=False). step(): writes the blend; no per-tick IK. The driver's stale
targets are dropped at the start and the end (drvsync), so the following Reach starts from this posture.
reverse use (a joint-space way home) is _lib/softhome. Event: skill "joint_takeoff", event "plan".
"""
from __future__ import annotations

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import ARM
from hoigenbench.skills.reach import ArmDriver, commanded, write

from . import armguard as AG
from . import drvsync as DS


def path_gap(ctx, side, q0, q1, bump=None, n=21):
    """[(u, min(upper-arm, forearm) trunk gap in m)] along the minimum-jerk joint blend q0 -> q1 (+ sin^2 bump dict)."""
    kin = ctx.kin
    out = []
    try:
        for i in range(n):
            u = i / (n - 1.0)
            a, b = M.minjerk(u), np.sin(np.pi * u) ** 2
            q = {k: q0[k] + a * (q1[k] - q0[k]) + b * float((bump or {}).get(k, 0.0)) for k in q0}
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded(q)
            kin._fk()
            g = AG.gaps(ctx, side)
            out.append((u, 1e-3 * min(g["up_mm"], g["fa_mm"])))
    finally:
        kin.sync(ctx.obs["mj_qpos"])
    return out


class JointTakeoff(Skill):
    name = "joint_takeoff"

    def __init__(self, side: str, pose=None, T: float = 0.6, abd: float = 0.4, margin: float = 0.012, u_clear: float = 0.8,
                 tol: float = 0.001, bumps=(0.0, 0.08, 0.16, 0.24, 0.32), bump_joint: str = "shoulder_abd",
                 hand_q: dict | None = None, nom: dict | None = None, iters: int = 200, solve_kw: dict | None = None):
        self.side, self.pose, self.T, self.abd = side, pose, float(T), float(abd)
        self.margin, self.u_clear, self.tol = float(margin), float(u_clear), float(tol)
        self.bumps, self.bump_joint, self.hand_q = tuple(bumps), bump_joint, dict(hand_q or {})
        self.nom, self.iters, self.solve_kw = dict(nom or {}), int(iters), dict(solve_kw or {})
        self.claims = (f"{side}_arm",) + ((f"{side}_hand",) if hand_q else ())
        self.timeout_s = self.T + 2.0

    def _ok(self, gaps):
        g0 = gaps[0][1]
        return all(g >= min(g0, self.margin) - self.tol and (u < self.u_clear or g >= self.margin - self.tol) for u, g in gaps)

    def start(self, ctx):
        s, kin = self.side, ctx.kin
        DS.sync(ctx, s, mark=False)
        ArmDriver.of(ctx, s).claim(self)
        names = [f"{s}_{j}" for j in ARM]
        self.q0 = commanded(ctx, names)
        q_nom = dict(self.q0)
        q_nom[f"{s}_shoulder_abd"] += self.abd
        for k, v in self.nom.items():
            q_nom[f"{s}_{k}"] = self.q0[f"{s}_{k}"] + float(v)
        err = 0.0
        if self.pose is None:                                    # the posture itself: rest + abd + nom (no IK)
            rng, idx = ctx.info.get("actuator_ranges"), ctx.cmd.index
            self.q1 = {k: (float(np.clip(v, rng[idx[k]][0], rng[idx[k]][1])) if rng is not None else v) for k, v in q_nom.items()}
        else:
            G = self.pose(ctx)
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            sol = AG.solve(ctx, s, G, margin=self.margin, q_nom=q_nom, iters=self.iters, **self.solve_kw)
            kin.sync(ctx.obs["mj_qpos"])
            self.q1 = {k: float(sol.targets.get(k, self.q0[k])) for k in self.q0}
            err = float(sol.pos_err_m)
        kin.sync(ctx.obs["mj_qpos"]); kin.set_commanded(ctx.cmd.targets); kin._fk()
        w0 = np.array(kin.wrist(s).p, float)
        kin.set_commanded(self.q1); kin._fk()
        dw = np.array(kin.wrist(s).p, float) - w0
        kin.sync(ctx.obs["mj_qpos"])
        best = None
        for b in self.bumps:
            bump = {f"{s}_{self.bump_joint}": float(b)}
            gaps = path_gap(ctx, s, self.q0, self.q1, bump)
            ok, worst = self._ok(gaps), min(g for _, g in gaps)
            if best is None or ok or worst > best[3]:
                best = (bump, gaps, ok, worst, b)
            if ok:
                break
        self.bump, gaps, ok, worst, b = best
        self.h0 = commanded(ctx, list(self.hand_q)) if self.hand_q else {}
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T
        ctx.mark(skill=self.name, side=s, event="plan", ok=bool(ok), bump=b, err_mm=round(1e3 * err, 1), wrist_move_mm=np.round(1e3 * dw).astype(int).tolist(),
                 gap0_mm=round(1e3 * gaps[0][1], 1), gap_min_mm=round(1e3 * worst, 1), gap_end_mm=round(1e3 * gaps[-1][1], 1),
                 q1_deg={k[2:]: round(float(np.degrees(v))) for k, v in self.q1.items()})

    def step(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        if drv.owner is not None and drv.owner is not self:      # an overlapped driver skill has taken the arm
            return Status.DONE
        u = min(1.0, max(0.0, (float(ctx.t) - self.t0) / self.T))
        a, b = M.minjerk(u), np.sin(np.pi * u) ** 2
        write(ctx, {k: self.q0[k] + a * (self.q1[k] - self.q0[k]) + b * self.bump.get(k, 0.0) for k in self.q0})
        if self.hand_q:
            write(ctx, {k: self.h0[k] + a * (self.hand_q[k] - self.h0[k]) for k in self.h0})
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        return Status.DONE if u >= 1.0 else Status.RUNNING

    def stop(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.owner is None or drv.owner is self:
            DS.sync(ctx, self.side, mark=False)
