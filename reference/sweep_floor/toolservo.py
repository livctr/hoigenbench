"""toolservo: a HELD long tool's frame driven along a pose path with continuous feedback. Opt-in.

Why: a one-hand grip on a long handle is a sticky pivot (sweep_floor: the broom turned 3-37 deg in the hand, at any grip
force 22-80 N) and the wrist tracks 3-8 deg / 15 mm off its command: 5-15 cm at a head 0.95 m away. Open-loop joint knots
from the in-hand pose measured once cannot place the head. ToolServo re-solves the wrist every `dt` s from the tool pose
MEASURED relative to the COMMANDED wrist (low-passed), so slip and tracking error are both fed back; joint targets are
interpolated between re-solves and the whole path runs on one minimum-jerk progress (no stops at knots).
`floor=(Fmin, Fmax, names)`: while the path pose says "on the floor" (z flag), the tool is lowered / raised 1 step per
re-solve to keep the measured tool-floor force inside the band.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose


def _rotvec(R):
    c = float(np.clip((np.trace(R) - 1) / 2, -1, 1))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _exp(v):
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def contact_force(ctx, a_names, b_names):
    tot = 0.0
    for c in ctx.obs["contacts"]:
        if (c["a"] in a_names and c["b"] in b_names) or (c["b"] in a_names and c["a"] in b_names):
            tot += float(c["force"])
    return tot


class ToolServo(Skill):
    """poses(ctx) -> [(p, R, on_floor)] tool frames (the present measured pose is prepended); frame(ctx) -> measured (p, R);
    solve(ctx, Pose, seed) -> (err, {joint: rad}) wrist IK (the caller fixes hand posture / keep-outs / trunk)."""
    name = "tool_servo"

    def __init__(self, side, poses, T, frame, solve, dt=0.2, alpha=0.35, floor=None, press_step=0.0015, press_max=0.03,
                 stiff=None, name=None, claims=None, log=None, max_corr=(0.25, 0.6)):
        self.side, self.poses_fn, self.T, self.frame, self.solve = side, poses, float(T), frame, solve
        self.dt, self.alpha, self.floor = float(dt), float(alpha), floor
        self.press_step, self.press_max = press_step, press_max
        self.stiff_ = dict(stiff or {})
        self.claims = tuple(claims) if claims else (f"{side}_arm",)
        self.timeout_s = self.T + 6.0
        self.log, self.max_corr = log, max_corr
        if name:
            self.name = name

    def _wc(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
        W = k.wrist(self.side)
        out = np.array(W.p, float), np.array(W.R, float)
        k.sync(ctx.obs["mj_qpos"])
        return out

    def _rel(self, ctx):
        Wp, WR = self._wc(ctx)
        p, R = self.frame(ctx)
        return WR.T @ (np.asarray(p) - Wp), WR.T @ np.asarray(R)

    def start(self, ctx):
        from _lib.finehand import ArmDriver
        ArmDriver.of(ctx, self.side).claim(self)
        p0, R0 = self.frame(ctx)
        P = [(np.asarray(p0, float), np.asarray(R0, float), False)] + [(np.asarray(p, float), np.asarray(R, float), bool(f)) for p, R, f in self.poses_fn(ctx)]
        self.P = P
        seg = [np.linalg.norm(P[i + 1][0] - P[i][0]) + 0.3 * np.linalg.norm(_rotvec(P[i][1].T @ P[i + 1][1])) for i in range(len(P) - 1)]
        self.S = np.concatenate([[0.0], np.cumsum(seg) / max(sum(seg), 1e-9)])
        self.rp, self.rR = self._rel(ctx)
        self.rp0, self.rR0 = self.rp.copy(), self.rR.copy()
        self.t0, self.tk, self.dz = ctx.t, -1e9, 0.0
        self.qa = self.qb = None
        self.errs, self.terr = [], []
        self.t_expected_end = ctx.t + self.T + 0.3
        ctx.mark(skill=self.name, event="start", knots=len(P) - 1)

    def des(self, s_):
        S, P = self.S, self.P
        i = int(np.clip(np.searchsorted(S, s_, side="right") - 1, 0, len(S) - 2))
        u = float(np.clip((s_ - S[i]) / max(S[i + 1] - S[i], 1e-9), 0, 1))
        p = (1 - u) * P[i][0] + u * P[i + 1][0]
        R = P[i][1] @ _exp(u * _rotvec(P[i][1].T @ P[i + 1][1]))
        fl = P[i + 1][2] and P[i][2]
        return p, R, fl

    def step(self, ctx):
        from _lib.finehand import ArmDriver, commanded, write
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        t = ctx.t - self.t0
        if ctx.t - self.tk >= self.dt - 1e-9:
            # feedback: tool pose relative to the commanded wrist, low-passed
            rp, rR = self._rel(ctx)
            dv = rp - self.rp0
            n = np.linalg.norm(dv)
            if n > self.max_corr[0]:
                rp = self.rp0 + dv * self.max_corr[0] / n
            self.rp = self.rp + self.alpha * (rp - self.rp)
            self.rR = self.rR @ _exp(self.alpha * _rotvec(self.rR.T @ rR))
            w = _rotvec(self.rR0.T @ self.rR)
            if np.linalg.norm(w) > self.max_corr[1]:
                self.rR = self.rR0 @ _exp(w * self.max_corr[1] / np.linalg.norm(w))
            s1 = M.minjerk(min(1.0, (t + self.dt) / self.T))
            p, R, fl = self.des(s1)
            pm, Rm = self.frame(ctx)
            pn, _, fn = self.des(M.minjerk(min(1.0, t / self.T)))
            self.terr.append((round(ctx.t, 2), np.round((np.asarray(pm) - pn) * 1e3).tolist(), fn))
            F = None
            if self.floor is not None:
                F = contact_force(ctx, self.floor[2], self.floor[3])
                if fn:
                    if F < self.floor[0]:
                        self.dz = max(self.dz - self.press_step, -self.press_max)
                    elif F > self.floor[1]:
                        self.dz = min(self.dz + self.press_step, self.press_max)
                    self.terr[-1] += (round(F, 1), round(self.dz * 1e3, 1))
            Rw = R @ self.rR.T
            pw = p + np.array([0, 0, self.dz if fl else 0.0]) - Rw @ self.rp
            seed = self.qb
            e, q = self.solve(ctx, Pose(pw, Rw), seed)
            self.errs.append(round(e, 1))
            self.qa = commanded(ctx, list(q))
            self.qb, self.tk = q, ctx.t
        u = float(np.clip((ctx.t - self.tk + ctx.dt) / self.dt, 0, 1))
        write(ctx, {n: (1 - u) * self.qa[n] + u * self.qb[n] for n in self.qb})
        for g, s in self.stiff_.items():
            ctx.cmd.stiff(g, s)
        if t >= self.T + 0.25:
            ctx.mark(skill=self.name, event="done", ik_err_max=max(self.errs), dz_mm=round(self.dz * 1e3, 1))
            if self.log:
                self.log(self)
            return Status.DONE
        return Status.RUNNING
