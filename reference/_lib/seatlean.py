"""seatlean: a held seated forward lean on the trunk lane (2026-11-21). Plan-local and opt-in: nothing
in the core library changes; only plans that import it use it.

Why: a seated reach whose targets sit just beyond arm-only IK (wash_basin's twin faucet levers: ~50 mm short in a plan-time
probe) needs the trunk, but per-tick trunk IK in two concurrent arm lanes fights over the shared spine (and the
bimanual trunk guard strips it). People reaching to a sink faucet with both hands lean the trunk forward once and keep
it there while the hands work, then sit back. So the lean is its own step: the trunk lane's SeatedLean claims "trunk",
flexes the spine forward along a minimum-jerk ramp, HOLDS it (nothing written: idle actuators keep their command)
until the plan's predicate says the hands are done, then (optionally) sits back along a minimum-jerk ramp. The arm
lanes run arm-only (trunk=False) on top of it.

  * lean_targets(ctx, deg): the spine flexion joints (Spine1 / Spine2 / Chest _flex) moved forward by `deg` in total,
    split 45 / 35 / 20 % (lumbar-dominant, as a seated forward lean; descriptive choice), from their commanded values,
    clipped 6 deg inside their ranges. The other trunk joints are not touched.
  * SeatedLean(deg, T, until, back): the step. deg may be a number or callable(ctx) -> deg (planned at its start).
  * plan_lean(ctx, ok, degs): the smallest lean in `degs` for which ok(ctx, targets) holds (ok runs the plan's IK
    check with those trunk targets assumed, e.g. leverlift.plan_push(..., assume=targets)); returns (deg, result).
"""
from __future__ import annotations

import math

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.reach import blend, commanded, write

FLEX = ("Spine1_flex", "Spine2_flex", "Chest_flex")
SPLIT = (0.45, 0.35, 0.20)
MARGIN_DEG = 6.0


def lean_targets(ctx: SkillContext, deg: float, split=SPLIT, base: dict | None = None) -> dict:
    """{spine flex actuator: target} for a forward lean of `deg` (total over the three joints) from `base` (default the
    commanded values), each kept MARGIN_DEG inside its actuator range."""
    names = [n for n in FLEX if n in ctx.cmd.index]
    b = dict(base) if base is not None else commanded(ctx, names)
    rng = ctx.info.get("actuator_ranges")
    out = {}
    for n, f in zip(FLEX, split):
        if n not in ctx.cmd.index:
            continue
        v = float(b[n]) + math.radians(float(deg)) * float(f)
        if rng is not None:
            lo, hi = (float(x) for x in rng[ctx.cmd.index[n]])
            m = math.radians(MARGIN_DEG)
            v = min(max(v, lo + m), hi - m)
        out[n] = v
    return out


def plan_lean(ctx: SkillContext, ok, degs=(0, 4, 8, 12, 16, 20)):
    """(deg, result) for the smallest deg in `degs` with ok(ctx, lean_targets(ctx, deg)) truthy (result = what ok
    returned); (last deg, last result) when none holds."""
    res = None
    for d in degs:
        res = ok(ctx, lean_targets(ctx, d))
        if res:
            return float(d), res
    return float(degs[-1]), res


class SeatedLean(Skill):
    """Lean the seated trunk forward, hold, sit back (module docstring). until(ctx): end the hold (also usable as the
    Step's until; then no sit-back runs). back: sit back to the start values over T_back after the hold.
    Events: start (deg, targets), held, back, done."""
    name = "seated_lean"

    def __init__(self, deg, T: float = 1.0, *, until=None, back: bool = True, T_back: float = 1.2,
                 split=SPLIT, stiff: float | None = None, hold_max_s: float = 120.0, timeout_s: float = 180.0):
        self.deg, self.T, self.until, self.back, self.T_back = deg, float(T), until, bool(back), float(T_back)
        self.split, self.stiff, self.hold_max_s, self.timeout_s = tuple(split), stiff, float(hold_max_s), timeout_s
        self.claims = ("trunk",)
        self.t_expected_end = None

    def start(self, ctx: SkillContext) -> None:
        d = float(self.deg(ctx) if callable(self.deg) else self.deg)
        self.names = [n for n in FLEX if n in ctx.cmd.index]
        self.q0 = commanded(ctx, self.names)
        self.q1 = lean_targets(ctx, d, self.split, base=self.q0)
        self.phase, self.t0 = "lean", ctx.t
        self.t_expected_end = ctx.t + self.T
        ctx.mark(skill=self.name, event="start", deg=round(d, 1),
                 delta_deg={n: round(math.degrees(self.q1[n] - self.q0[n]), 1) for n in self.names})

    def step(self, ctx: SkillContext) -> Status:
        if self.stiff is not None:
            ctx.cmd.stiff("trunk", self.stiff)
        t = ctx.t - self.t0
        if self.phase == "lean":
            u = M.minjerk(t / max(self.T, 1e-3))
            write(ctx, blend(self.q0, self.q1, u))
            if u >= 1.0:
                self.phase, self.t0 = "hold", ctx.t
                ctx.mark(skill=self.name, event="held")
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
            ctx.mark(skill=self.name, event="back")
            t = 0.0
        u = M.minjerk(t / max(self.T_back, 1e-3))
        write(ctx, blend(self.qh, self.q0, u))
        if u >= 1.0:
            ctx.mark(skill=self.name, event="done")
            return Status.DONE
        return Status.RUNNING
