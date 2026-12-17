"""stageplan: a stage-graph plan template: stages that plan from the MEASURED state, check it on entry / exit, and pin
their discrete choices; the same stage list feeds the plan-time gate (_lib/gate.py, tools/gate.py) before any sim.

STATUS (2026-12-03): opt-in, no reference plan imports it. Validated by re-expressing
close_shower_curtain (score 88.78) as stages: same steps, official run reproduces
the score. It works with the existing PlanPolicy / PlanExecutor unchanged:
`plan(stages)` returns an ordinary executor Plan.

    from _lib import stageplan as SP
    def stages(info, ctx):
        return [
          SP.Stage("A", [SP.Move("A_reach", "L", goals=lambda ctx: [pre_pose(ctx)], hand_q=open_q, allow=("mug",), settle=True),
                         SP.Hand("A_close", "L", close_q, 0.35, efforts=gL),
                         SP.Move("A_lift", "L", goals=lift_goals, hand_q=close_q, held="mug", T=1.2, step_kw=dict(efforts=gL))],
                   entry=lambda ctx: mug_upright(ctx) or "mug tipped over",         # measured precondition (fail loudly)
                   exit=lambda ctx: (mug_z(ctx) > 0.80, f"mug z {mug_z(ctx):.3f}"),  # the outcome, read from obs
                   choices={"azimuth": 30}, events=("E2",)),
          ...]
    class Policy(PlanPolicy):
        def build(self, info, ctx):
            return SP.plan(stages(info, ctx))
    # gate before any sim:  .venv/bin/python tools/gate.py <plan.py> --task <slug>

A Stage is a list of items (each its own lane; `after` defaults to the previous item in the same lane, across stages):
  Move  one arm motion planned WHEN ITS STEP STARTS from obs (armplan.path_step): either `plan=fn(ctx) -> armplan Result`
        (full control) or `goals=fn(ctx) -> [Pose]` with the template defaults (MOVE_DEFAULTS: posture="adl",
        trunk="fixed", armplan's exact per-geom keep-outs from the scene's real collision geoms, never kin.default_keep_outs'
        capsules). `settle=True` appends `<name>_settle`: a closed-loop corrective sub-movement onto the last goal
        (armplan.settle_goal: the wrist's static error measured then). allow / ignore / held take body or geom names or
        fnmatch patterns ("can_p*"); a name or pattern that matches nothing raises (the `allow=` wrong-body pitfall).
        Gate-only fields: sweep (the world along the motion, e.g. a door angle per goal), margins (per-geom clearance),
        load (loadhold margin).
  Hand  a hand posture move (finehand.HandTo with a goal computed when the step starts).
  Home  finehand.JointHome.
  Raw   any executor Step (gate: opaque, or `gate=fn(gctx)` to apply its effect on the predicted state).
Stage checks: entry(ctx) runs when the stage's FIRST item starts, exit(ctx) when the item `exit_on` (default: the last)
would end DONE (Step.expect). A check returns True / (True, note) to pass and (False, reason) / a reason string to fail;
False without a reason, None, or an exception FAIL with that said (no silent `error: None`). A failed check marks
`stage_fail` (stage, phase, why) in the log, prints `STAGE <name> FAILED at <phase>: <why>`, and fails the step (on_fail).
Stage boundaries (resume / snapshot points): every entry / exit marks `stage_enter` / `stage_exit` (t, stage, choices) in
ctx.log, sets ctx.blackboard["stage"], and calls each fn(ctx, stage, phase, info) in BOUNDARY_HOOKS (exceptions are
logged, never raised). first_steps(stages) -> {stage: first step name} gives the resume point of each stage
(executor.resume_at); stage_times(plan_log) -> {stage: t_enter} gives checkpoint times for runner ckpt_at.
"""
from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Any, Callable

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Plan, Step

from . import armplan as AP
from . import finehand as FH

AUTO = "<auto>"                     # `after` default: the previous item in the same lane (FIRST: none, starts at once)
FIRST = None
MOVE_DEFAULTS = {"posture": "adl", "trunk": "fixed"}
SETTLE_T, SETTLE_CAP = 0.4, 0.02    # s, m: the corrective sub-move (armplan.settle_goal: ~0.4 s, cap 2 cm)
BOUNDARY_HOOKS: list = []           # fn(ctx, stage, phase, info): stage boundary callbacks (snapshot points)
VERBOSE = True                      # print one line per planned Move (stdout of the run)


class StageError(RuntimeError):
    pass


# ---- checks ------------------------------------------------------------------------------------------------------
def verdict(res, what):
    """Normalise a check result to (ok, reason)."""
    if res is True:
        return True, ""
    if isinstance(res, tuple) and len(res) == 2:
        ok, why = res
        if ok is None:
            return False, f"{what} returned (None, ...): a check must return a bool"
        return bool(ok), str(why or ("" if ok else f"{what} failed without a reason"))
    if isinstance(res, str):
        return (False, res) if res else (False, f"{what} returned an empty reason")
    if res is None:
        return False, f"{what} returned None (return True, a reason string, or (ok, reason))"
    if res is False:
        return False, f"{what} returned False without a reason"
    return bool(res), "" if res else f"{what} failed ({res!r})"


def run_check(fn, ctx, what):
    if fn is None:
        return True, ""
    try:
        return verdict(fn(ctx), what)
    except Exception as e:                                   # a broken check fails loudly (never "held")
        return False, f"{what} raised {e!r}"


def _mark(ctx, **kw):
    try:
        ctx.mark(**kw)
    except Exception:
        pass


def boundary(ctx, stage, phase, **extra):
    info = {"t": float(getattr(ctx, "t", 0.0) or 0.0), "stage": stage.name, "phase": phase, **extra}
    bb = getattr(ctx, "blackboard", None)
    if bb is not None:
        bb["stage"] = info
        bb.setdefault("stage_trace", []).append(info)
        if phase == "enter":
            bb.setdefault("choices", {})[stage.name] = dict(stage.choices)
    _mark(ctx, event=f"stage_{phase}", stage=stage.name, **({"choices": dict(stage.choices)} if phase == "enter" and stage.choices else {}))
    for h in BOUNDARY_HOOKS:
        try:
            h(ctx, stage.name, phase, info)
        except Exception as e:
            _mark(ctx, event="stage_hook_error", stage=stage.name, phase=phase, note=repr(e))


def _fail(ctx, stage, phase, why):
    _mark(ctx, event="stage_fail", stage=stage.name, phase=phase, why=why)
    print(f"STAGE {stage.name} FAILED at {phase} (t {float(getattr(ctx, 't', 0.0) or 0.0):.2f}): {why}", flush=True)


# ---- names -------------------------------------------------------------------------------------------------------
def names(ctx, pats, what="allow", missing=None):
    """Body / geom names matching `pats` (exact names or fnmatch patterns) in the scene model; raises StageError when one
    matches nothing (or, with a list `missing`, appends "<what> <pattern>" to it and goes on)."""
    if pats is None:
        return ()
    pats = (pats,) if isinstance(pats, str) else tuple(pats)
    if not pats:
        return ()
    m = ctx.kin.m
    allb = [m.body(i).name for i in range(m.nbody)]
    allg = [m.geom(i).name for i in range(m.ngeom)]
    out = []
    for p in pats:
        hit = [n for n in allb + allg if n and fnmatch.fnmatchcase(n, p)]
        if not hit:
            if missing is not None:
                missing.append(f"{what} {p!r}")
                continue
            raise StageError(f"{what} name {p!r} matches no body or geom in the scene")
        out += [n for n in hit if n not in out]
    return tuple(out)


def _val(x, ctx):
    return x(ctx) if callable(x) else x


# ---- items -------------------------------------------------------------------------------------------------------
@dataclass
class Move:
    """One arm motion, planned when its step starts from obs (see the module doc)."""
    name: str
    side: str
    plan: Callable | None = None              # plan(ctx) -> armplan Result (full control)
    goals: Callable | None = None             # goals(ctx) -> [Pose] (template plan_path with MOVE_DEFAULTS + plan_kw)
    hand_q: Any = None                        # dict / [dict per goal] / fn(ctx)
    allow: Any = ()
    ignore: Any = ()
    held: Any = None
    plan_kw: dict = field(default_factory=dict)
    settle: bool = False
    settle_T: float = SETTLE_T
    settle_cap: float = SETTLE_CAP
    settle_kw: dict = field(default_factory=dict)   # path_step kwargs of the settle step (hold_s, efforts)
    T: float | None = None                    # path_step T (None: the planned T)
    lane: str | None = None
    after: Any = AUTO
    step_kw: dict = field(default_factory=dict)     # path_step kwargs: hold_s, efforts, ...
    step_opts: dict = field(default_factory=dict)   # Step fields: on_fail, timeout_s, when, until, skip_if, overlap_s
    sweep: Callable | None = None             # gate: sweep(ctx) -> [{joint: value} per goal]: the world along the motion
    margins: dict = field(default_factory=dict)     # gate: per-geom clearance margins {"[group:]pattern": m}
    load: Callable | None = None              # gate: load(ctx) -> loadhold margin (float or capacity() dict)
    need_load: float = 1.5
    reach_tol: tuple | None = None            # gate: (mm, deg) for this Move (an exit / retreat needs no precision)

    def kw(self, ctx, missing=None):
        """The plan_path kwargs (names resolved: raises StageError on a name that matches nothing, or lists it in
        `missing` when that is a list)."""
        out = dict(MOVE_DEFAULTS, **self.plan_kw)
        out.update(hand_q=_val(self.hand_q, ctx), allow=names(ctx, self.allow, "allow", missing),
                   ignore=names(ctx, self.ignore, "ignore", missing),
                   held=(names(ctx, self.held, "held", missing) or None) if self.held else None)
        if out["held"] is not None and len(out["held"]) == 1:
            out["held"] = out["held"][0]
        return out

    def plan_fn(self):
        if self.plan is not None:
            return self.plan
        if self.goals is None:
            raise StageError(f"Move {self.name}: give plan= or goals=")

        def fn(ctx):
            kw = self.kw(ctx)
            goals = list(self.goals(ctx))
            res = AP.plan_path(ctx, self.side, goals, **kw)
            bb = getattr(ctx, "blackboard", None)
            if bb is not None:
                bb.setdefault("stageplan_goal", {})[self.name] = goals[-1]
            log_plan(ctx, self.name, res)
            return res
        return fn

    def settle_fn(self):
        def fn(ctx):
            g0 = ctx.blackboard.get("stageplan_goal", {}).get(self.name)
            if g0 is None:
                raise StageError(f"{self.name}_settle: no goal recorded by {self.name} (settle needs goals=)")
            kw = self.kw(ctx)
            kw.update(trunk="fixed", idle=None, T=self.settle_T)
            hq = kw.get("hand_q")
            if isinstance(hq, (list, tuple)):
                kw["hand_q"] = hq[-1]
            g = AP.settle_goal(ctx, self.side, g0, cap_m=self.settle_cap)
            res = AP.plan_path(ctx, self.side, [g], **kw)
            log_plan(ctx, f"{self.name}_settle", res)
            return res
        return fn

    def steps(self):
        lane = self.lane or self.side
        st = [Step(self.name, AP.path_step(self.side, self.plan_fn(), T=self.T, name=self.name, **self.step_kw), lane=lane,
                   after=self.after, **self.step_opts)]
        if self.settle:
            nm = f"{self.name}_settle"
            st.append(Step(nm, AP.path_step(self.side, self.settle_fn(), T=self.settle_T, name=nm,
                                            **(self.settle_kw or {"hold_s": 0.1})), lane=lane, after=self.name))
        return st


class LazyHand(FH.HandTo):
    """HandTo whose goal hand posture q_fn(ctx) is computed when the step starts (or a fixed dict)."""

    def __init__(self, side, q_fn, T, **kw):
        super().__init__(side, {}, T, **kw)
        self.q1 = q_fn


@dataclass
class Hand:
    name: str
    side: str
    q: Any                                    # {actuator: rad} or fn(ctx) -> dict
    T: float
    lane: str | None = None
    after: Any = AUTO
    kw: dict = field(default_factory=dict)    # HandTo kwargs: efforts, hold_until, timeout_s, ...
    step_opts: dict = field(default_factory=dict)

    def steps(self):
        kw = dict(self.kw)
        kw.setdefault("name", self.name)
        return [Step(self.name, LazyHand(self.side, self.q, self.T, **kw), lane=self.lane or self.side, after=self.after,
                     **self.step_opts)]


@dataclass
class Home:
    name: str
    side: str
    T: float = 1.6
    lane: str | None = None
    after: Any = AUTO
    kw: dict = field(default_factory=dict)
    step_opts: dict = field(default_factory=dict)

    def steps(self):
        return [Step(self.name, FH.JointHome(self.side, T=self.T, **self.kw), lane=self.lane or self.side, after=self.after,
                     **self.step_opts)]


@dataclass
class Raw:
    step: Step                                # any executor Step (its lane / after as given; after=AUTO is resolved)
    gate: Callable | None = None              # gate(gctx): its effect on the predicted state (else opaque)

    @property
    def name(self):
        return self.step.name

    def steps(self):
        return [self.step]


# ---- small skills most plans re-define ----------------------------------------------------------------------------
class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class Flag(Skill):
    """Sets ctx.blackboard[key] = True (a cross-lane signal)."""

    def __init__(self, key):
        self.key, self.claims, self.timeout_s, self.name = key, (), 2.0, f"flag_{key}"

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


class WaitFor(Skill):
    """DONE once cond(ctx) holds (a blackboard flag or a measured condition)."""

    def __init__(self, name, cond, timeout_s=30.0):
        self.cond, self.claims, self.timeout_s, self.name = cond, (), timeout_s, name

    def start(self, ctx):
        pass

    def step(self, ctx):
        return Status.DONE if self.cond(ctx) else Status.RUNNING


# ---- stages ------------------------------------------------------------------------------------------------------
@dataclass
class Stage:
    name: str
    items: list
    entry: Callable | None = None             # entry(ctx) -> check result, when the first item starts
    exit: Callable | None = None              # exit(ctx) -> check result, when `exit_on` (default: last item) ends DONE
    exit_on: str | None = None
    choices: dict = field(default_factory=dict)   # pinned discrete choices (azimuth, spin, candidate index ...)
    events: tuple = ()                        # rubric events this stage should produce (gate table / docs)
    physics: bool = False                     # its goals read physics-driven state (cloth, a pushed object): the gate's
                                              # chain mode cannot predict it and reports its rows as INFO (use --logged)
    note: str = ""


def log_plan(ctx, name, res):
    g = res.report.get("goals", [])
    err = [x["err_mm"] for x in g]
    if VERBOSE:
        print(f"PLAN {name} t {float(getattr(ctx, 't', 0.0) or 0.0):.2f} ok {res.ok} T {res.T} err_mm {err} "
              f"clear {res.report.get('min_clearance_mm')}", flush=True)
    _mark(ctx, skill="plan", stage=name, ok=bool(res.ok), T=res.T, err_mm=err)


def _wrap_entry(step, stage):
    sk = step.skill
    orig = sk.start

    def start(ctx, _orig=orig):
        ok, why = run_check(stage.entry, ctx, f"stage {stage.name} entry")
        if not ok:
            _fail(ctx, stage, "entry", why)
            raise StageError(f"stage {stage.name} entry: {why}")
        boundary(ctx, stage, "enter", first_step=step.name)
        return _orig(ctx)
    sk.start = start


def _wrap_exit(step, stage):
    prev = step.expect

    def expect(ctx):
        if prev is not None:
            try:
                if not prev(ctx):
                    _fail(ctx, stage, "exit", f"step {step.name} expect failed")
                    return False
            except Exception as e:
                _fail(ctx, stage, "exit", f"step {step.name} expect raised {e!r}")
                return False
        ok, why = run_check(stage.exit, ctx, f"stage {stage.name} exit")
        if not ok:
            _fail(ctx, stage, "exit", why)
            return False
        boundary(ctx, stage, "exit", step=step.name)
        return True
    step.expect = expect


def steps(stages):
    """Executor Steps of the stage list (stage order, item order); entry / exit checks attached; `after` resolved."""
    seen = set()
    for st in stages:
        if st.name in seen:
            raise StageError(f"duplicate stage name {st.name!r}")
        seen.add(st.name)
    last, out = {}, []
    for st in stages:
        mine = []
        for it in st.items:
            for s in it.steps():
                if s.after == AUTO:
                    s.after = last.get(s.lane)
                last[s.lane] = s.name
                mine.append(s)
        if not mine:
            raise StageError(f"stage {st.name} has no steps")
        _wrap_entry(mine[0], st)
        tgt = next((s for s in mine if s.name == st.exit_on), None) if st.exit_on else mine[-1]
        if tgt is None:
            raise StageError(f"stage {st.name}: exit_on {st.exit_on!r} is not one of its steps")
        _wrap_exit(tgt, st)
        out += mine
    return out


def plan(stages):
    """An ordinary executor Plan (PlanPolicy.build returns it)."""
    return Plan(*steps(stages))


def first_steps(stages):
    """{stage: name of its first step}: the resume point of each stage (executor.resume_at / devrun plan.start_at)."""
    return {st.name: st.items[0].name for st in stages}


def stage_times(plan_log):
    """{stage: t of its entry} from a run's plan_log.json (path or dict): checkpoint times (runner ckpt_at)."""
    import json
    d = json.load(open(plan_log)) if isinstance(plan_log, str) else plan_log
    out = {}
    for e in d.get("log", []):
        if e.get("event") == "stage_enter" and e.get("stage") not in out:
            out[e["stage"]] = float(e["t"])
    return out
