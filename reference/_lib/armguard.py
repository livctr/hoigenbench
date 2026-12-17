"""Upper-arm / forearm clearance from the trunk in plan-time IK. OPT-IN; no library default changes.

STATUS (2026-11-24): EXPERIMENTAL. The guard removes the arm-on-chest force in sim, but in all
5 guard-on cut runs the stage then FAILED to do its job (toothpaste_brush: pick missed / hold knots 23 mm short;
replace_tp_roll: 51.02 -> 32.97, forearm on the thigh 248 N). Do NOT install it plan-wide on a working chain. Use it per
solve (AG.solve / with_guard) as a plan-time CHECK of a new pose, and re-run the stage after adding it to any one solve.

Why: arm-on-chest wedges of 100+ N are 20-33 mm of COMMANDED overlap. PinchPickPlace / HoldPP solve
with no upper-arm keep-out; Reach / Home / FH.keep_outs guard the upper arm at 0 mm against Spine2 / Chest / Neck only;
JointPath's pre knot solves with keep_out=None. trunk_guard is one KeepOut: the solving arm's upper arm + forearm stay
`margin` (10 mm) clear of the Hips + Spine1 + Spine2 + Chest collision geoms (exact geom distances, today's KeepOut API).

    from _lib import armguard as AG
    ko = AG.trunk_guard(ctx, "R")                       # [KeepOut]; append to any keep-out list you build yourself
    sol = AG.solve(ctx, "R", pose, keep_out=ko0, ...)   # kin.solve + guard + err="final"
    off = AG.install(ctx)                               # whole plan: every plan-time kin.solve gets the guard; off() undoes
    Step("R_grip", AG.Guarded(skill), lane="R")         # one step only: guard on while that skill's start / step / stop run

How each skill takes it (none of them has an argument for extra KeepOut objects, so the scoped forms are the way in):
  PinchPickPlace, HoldPP    keep_out_kw only reaches kin.default_keep_outs' flags: NO argument for extra keep-outs.
                            Use AG.install(ctx) in build(), or wrap the step in AG.Guarded(...).
  reach.Reach / Home        build their own list (reach.keep_outs): NO argument. AG.install / AG.Guarded. Their per-tick
                            solves (iters < min_iters) are left alone unless tick="relative" (see install).
  FH.solve / FH.chain       positional `ko`: FH.solve(ctx, s, pose, hq, AG.with_guard(ctx, s, FH.keep_outs(ctx, s)), ...).
  FH.JointPath / HandTo     take solved joint knots: solve the knots with the line above (or AG.solve). JointPath's own
                            pre knot (jointpath.py:213, keep_out=None) has NO argument: AG.install / AG.Guarded covers it.
  plan-local IK             ctx.kin.solve(s, pose, keep_out=AG.with_guard(ctx, s, ko), err="final", ...) or AG.solve(...).

Rule: if a goal's error rises above ~2 mm with the guard on, that pose needs the arm inside the trunk: change the
pose family (grasp side, stand spot, trunk lean); do NOT drop the guard. AG.gaps(ctx, side) prints the clearance reached.
Per-tick IK is not guarded by default: the rest posture has only ~7 mm of upper-arm clearance, so an absolute 10 mm
guard would push a resting arm; tick="relative" adds the no-closer-than-at-start form to per-tick solves instead.
"""
from __future__ import annotations

from hoigenbench.skills.kin import KeepOut

NAME = "trunk_guard"
TRUNK_BODIES = ("Hips", "Spine1", "Spine2", "Chest")
LINKS = ("upper", "forearm")


def trunk_geoms(ctx, bodies=TRUNK_BODIES) -> tuple:
    """Names of the collision geoms of the trunk bodies."""
    m = ctx.kin.m
    out = []
    for g in range(m.ngeom):
        if (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) and m.body(int(m.geom_bodyid[g])).name in bodies:
            n = m.geom(g).name
            if n:
                out.append(n)
    return tuple(out)


def trunk_guard(ctx, side: str, margin: float = 0.010, links=LINKS, relative: bool = False, weight: float = 3.0,
                bodies=TRUNK_BODIES) -> list:
    """[KeepOut]: `side`'s upper arm (+ forearm) at least `margin` m from the trunk geoms. The KeepOut probes the SOLVING
    arm, so the same list is valid for either side; `side` is kept for call-site clarity."""
    return [KeepOut("geom", trunk_geoms(ctx, bodies), tuple(links), float(margin), NAME, weight=weight, relative=relative)]


def with_guard(ctx, side: str, ko=None, **kw) -> list:
    """`ko` (a keep-out list or None) + the guard, unless one is already in it."""
    ko = list(ko or [])
    return ko if any(getattr(k, "name", "") == NAME for k in ko) else ko + trunk_guard(ctx, side, **kw)


def solve(ctx, side: str, pose, *, keep_out=None, margin: float = 0.010, links=LINKS, **kw):
    """ctx.kin.solve from the model's current pose with the guard appended and err="final"."""
    kw.setdefault("err", "final")
    return ctx.kin.solve(side, pose, keep_out=with_guard(ctx, side, keep_out, margin=margin, links=links), **kw)


def gaps(ctx, side: str) -> dict:
    """{"up_mm", "fa_mm"}: exact upper-arm / forearm distance to the trunk at the private model's pose (right after a solve)."""
    from . import posescore as PS
    r = PS.score(ctx, side)
    return {"up_mm": float(r["up_mm"]), "fa_mm": float(r["fa_mm"])}


def install(ctx, margin: float = 0.010, sides: str = "RL", links=LINKS, min_iters: int = 50, err: str | None = "final",
            tick: str | None = None, bodies=TRUNK_BODIES):
    """Guard every plan-time ctx.kin.solve (iters >= min_iters) of `sides` for the rest of the plan; returns off().
    err: set on those solves when the caller left it unset (None = leave alone). tick="relative": per-tick solves
    (iters < min_iters) get the relative form (no closer than at the solve's start, capped at margin); None = unguarded.
    Wraps the bound method on this ctx.kin instance only (plan-local; the library is untouched). Idempotent."""
    kin = ctx.kin
    if getattr(kin, "_armguard_off", None):
        kin._armguard_off()
    orig = kin.solve
    g_abs = trunk_guard(ctx, "R", margin, links, bodies=bodies)
    g_rel = trunk_guard(ctx, "R", margin, links, relative=True, bodies=bodies) if tick == "relative" else None
    stats = {"plan": 0, "tick": 0}

    def guarded(side, goal, *a, **kw):
        if side in sides:
            plan = int(kw.get("iters", 200)) >= min_iters
            g = g_abs if plan else g_rel
            ko = kw.get("keep_out")
            if g and not any(getattr(k, "name", "") == NAME for k in (ko or ())):
                kw["keep_out"] = list(ko or []) + g
                stats["plan" if plan else "tick"] += 1
                if plan and err:
                    kw.setdefault("err", err)
        return orig(side, goal, *a, **kw)

    def off():
        if kin.__dict__.get("solve") is guarded:
            del kin.__dict__["solve"]
        kin.__dict__.pop("_armguard_off", None)

    kin.solve = guarded
    kin._armguard_off = off
    off.stats = stats
    return off


class Guarded:
    """Wraps a skill: the guard is installed only while ITS start / step / stop run (other lanes' solves unchanged)."""

    def __init__(self, skill, **kw):
        self.__dict__["_s"], self.__dict__["_kw"] = skill, kw

    def __getattr__(self, k):
        return getattr(self.__dict__["_s"], k)

    def __setattr__(self, k, v):
        setattr(self.__dict__["_s"], k, v)

    def _run(self, fn, ctx):
        had = getattr(ctx.kin, "_armguard_off", None)
        if had:                                   # a plan-wide install is already on: leave it
            return fn(ctx)
        off = install(ctx, **self.__dict__["_kw"])
        try:
            return fn(ctx)
        finally:
            off()

    def start(self, ctx):
        return self._run(self.__dict__["_s"].start, ctx)

    def step(self, ctx):
        return self._run(self.__dict__["_s"].step, ctx)

    def stop(self, ctx):
        return self._run(self.__dict__["_s"].stop, ctx)
