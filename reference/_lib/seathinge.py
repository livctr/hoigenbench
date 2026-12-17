"""seathinge: a seated forward lean that hinges at the HIPS (2026-11-21). Plan-local and opt-in: nothing
in the core library changes; only plans that import it use it.

Why: seatlean.SeatedLean flexes the spine only, which moves the shoulders ~4 mm per degree (wash_basin: 8 cm at 20 deg,
the faucet levers stayed at the arm's limit: elbow straight). A seated person reaching across a counter does not
round the back: they tip the whole trunk forward over the hip joints (the pelvis rolls forward on the seat, the thighs
and feet stay where they are), which moves the shoulders ~7.5 mm per degree, and add a little spine flexion.

  * hinge_targets(ctx, hip_deg, spine_deg): {actuator: target}: both hips' flexion + hip_deg, the spine flexion joints
    + spine_deg in total (seatlean's lumbar-dominant split), from `base` (default the commanded values).
  * assumed_qpos(ctx, hip_deg): the measured mj_qpos with the pelvis (root free joint) pitched forward by hip_deg about
    the line through the two hip joint centres and the hip flexion joints increased by the same angle, so the thighs
    stay put: the posture the hinge leads to, for plan-time IK (`with assumed(ctx, hip_deg): ...` swaps it into
    ctx.obs for the duration of the block; the plan functions sync the kin model from ctx.obs).
  * SeatedHinge(hip_deg, spine_deg, T, until, back): the trunk-lane step: minimum-jerk ramp, hold until `until(ctx)`,
    sit back along a minimum-jerk ramp. Marks the measured pelvis pitch when held.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.reach import blend, commanded, write

from . import seatlean as SL

HIPS = ("L_hip_flex", "R_hip_flex")
ROOT, THIGHS, SHINS = "Hips", ("LeftLeg", "RightLeg"), ("LeftShin", "RightShin")


def hinge_targets(ctx: SkillContext, hip_deg: float, spine_deg: float = 0.0, base: dict | None = None) -> dict:
    names = [n for n in HIPS + SL.FLEX if n in ctx.cmd.index]
    b = dict(base) if base is not None else commanded(ctx, names)
    out = SL.lean_targets(ctx, spine_deg, base={n: b[n] for n in SL.FLEX if n in b})
    rng = ctx.info.get("actuator_ranges")
    for n in HIPS:
        if n in ctx.cmd.index:
            v = float(b[n]) + math.radians(float(hip_deg))
            if rng is not None:
                lo, hi = (float(x) for x in rng[ctx.cmd.index[n]])
                v = min(max(v, lo), hi)
            out[n] = v
    return out


def _quat_mul(a, b):
    w0, x0, y0, z0 = a
    w1, x1, y1, z1 = b
    return np.array([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                     w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])


def assumed_qpos(ctx: SkillContext, hip_deg: float, qpos=None) -> np.ndarray:
    """mj_qpos with the pelvis pitched forward by hip_deg about the hip-joint line and the hips flexed by the same
    angle (the knees stay where they are; checked numerically for the sign)."""
    k = ctx.kin
    m, d = k.m, k.d
    q0 = np.array(ctx.obs["mj_qpos"] if qpos is None else qpos, float)
    a = math.radians(float(hip_deg))
    if abs(a) < 1e-9:
        return q0
    keep = d.qpos.copy()
    try:
        d.qpos[:] = q0
        k._fk()
        hl, hr = (d.xpos[m.body(b).id].copy() for b in THIGHS)
        kn0 = np.array([d.xpos[m.body(b).id].copy() for b in SHINS])
        jid = m.body(ROOT).jntadr[0]
        adr = int(m.jnt_qposadr[jid])
        ax = (hl - hr) / np.linalg.norm(hl - hr)
        c = 0.5 * (hl + hr)
        best = None
        for sgn in (1.0, -1.0):
            q = q0.copy()
            for n in HIPS:
                i = k.index.get(n)
                if i is not None and k.qadr[i] >= 0:
                    q[k.qadr[i]] += a
            dq = np.r_[math.cos(sgn * a / 2), math.sin(sgn * a / 2) * ax]
            Rm = np.eye(3) + math.sin(sgn * a) * _skew(ax) + (1 - math.cos(sgn * a)) * _skew(ax) @ _skew(ax)
            q[adr:adr + 3] = c + Rm @ (q0[adr:adr + 3] - c)
            q[adr + 3:adr + 7] = _quat_mul(dq, q0[adr + 3:adr + 7])
            d.qpos[:] = q
            k._fk()
            e = float(np.abs(np.array([d.xpos[m.body(b).id] for b in SHINS]) - kn0).max())
            if best is None or e < best[0]:
                best = (e, q)
        return best[1]
    finally:
        d.qpos[:] = keep
        k._fk()


def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


@contextlib.contextmanager
def assumed(ctx: SkillContext, hip_deg: float):
    """Plan with the hinged pelvis: ctx.obs["mj_qpos"] is the assumed posture inside the block (restored after)."""
    real = ctx.obs["mj_qpos"]
    ctx.obs["mj_qpos"] = assumed_qpos(ctx, hip_deg)
    try:
        yield
    finally:
        ctx.obs["mj_qpos"] = real


def pelvis_pitch_deg(ctx: SkillContext, ref_quat) -> float:
    """Measured forward pitch (deg) of the pelvis relative to ref_quat (w, x, y, z), about the world x axis."""
    q = np.asarray(ctx.obs["mj_qpos"], float)
    m = ctx.kin.m
    adr = int(m.jnt_qposadr[m.body(ROOT).jntadr[0]])
    q1 = q[adr + 3:adr + 7]
    r = np.asarray(ref_quat, float)
    dq = _quat_mul(q1, np.r_[r[0], -r[1:]])
    return math.degrees(2.0 * math.atan2(dq[1], dq[0]))


class SeatedHinge(Skill):
    """Tip the seated trunk forward over the hips (+ optional spine flexion), hold, sit back (module docstring).
    hip_deg / spine_deg: numbers or callables(ctx). Events: start, held (measured pelvis pitch), back, done."""
    name = "seated_hinge"

    def __init__(self, hip_deg, spine_deg=0.0, T: float = 1.2, *, until=None, back: bool = True, T_back: float = 1.4,
                 hold_max_s: float = 120.0, timeout_s: float = 180.0):
        self.hip_deg, self.spine_deg, self.T, self.until = hip_deg, spine_deg, float(T), until
        self.back, self.T_back, self.hold_max_s, self.timeout_s = bool(back), float(T_back), float(hold_max_s), timeout_s
        self.claims = ("trunk",)
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        h = float(self.hip_deg(ctx) if callable(self.hip_deg) else self.hip_deg)
        s = float(self.spine_deg(ctx) if callable(self.spine_deg) else self.spine_deg)
        self.names = [n for n in HIPS + SL.FLEX if n in ctx.cmd.index]
        self.q0 = commanded(ctx, self.names)
        self.q1 = hinge_targets(ctx, h, s, base=self.q0)
        m = ctx.kin.m
        adr = int(m.jnt_qposadr[m.body(ROOT).jntadr[0]])
        self.ref = np.array(ctx.obs["mj_qpos"], float)[adr + 3:adr + 7]
        self.phase, self.t0 = "lean", ctx.t
        self.t_expected_end = ctx.t + self.T
        ctx.mark(skill=self.name, event="start", hip_deg=round(h, 1), spine_deg=round(s, 1))

    def step(self, ctx: SkillContext) -> Status:
        t = ctx.t - self.t0
        if self.phase == "lean":
            u = M.minjerk(t / max(self.T, 1e-3))
            write(ctx, blend(self.q0, self.q1, u))
            if u >= 1.0:
                self.phase, self.t0 = "hold", ctx.t
                ctx.mark(skill=self.name, event="held", pelvis_pitch_deg=round(pelvis_pitch_deg(ctx, self.ref), 1))
            return Status.RUNNING
        if self.phase == "hold":
            fin = (self.until(ctx) if self.until is not None else False) or t >= self.hold_max_s
            if not fin:
                return Status.RUNNING
            if not self.back:
                ctx.mark(skill=self.name, event="done")
                return Status.DONE
            self.phase, self.t0 = "back", ctx.t
            self.qh = commanded(ctx, self.names)
            self.t_expected_end = ctx.t + self.T_back
            ctx.mark(skill=self.name, event="back", pelvis_pitch_deg=round(pelvis_pitch_deg(ctx, self.ref), 1))
            t = 0.0
        u = M.minjerk(t / max(self.T_back, 1e-3))
        write(ctx, blend(self.qh, self.q0, u))
        if u >= 1.0:
            ctx.mark(skill=self.name, event="done", pelvis_pitch_deg=round(pelvis_pitch_deg(ctx, self.ref), 1))
            return Status.DONE
        return Status.RUNNING
