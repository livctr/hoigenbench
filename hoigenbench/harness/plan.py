"""From a spec's `shapes`, `goals` and `plan` to a skills.executor.Plan, on the policy's own context.

Everything is evaluated when the plan is built (the policy's first tick: `ctx.scene` / `ctx.kin` / `ctx.hands` are
the layers a policy gets) except goals and predicates, which become functions of the context evaluated by the skills
and the executor every tick. The vocabulary (an expression is a one-key dict whose key starts with "$"):

values (evaluated once, at build time)
    "$name"                         the parameter `name`
    {$param: name}                  the same
    {$shape: name} / "@name"        the hand shape `name` of the spec's `shapes:` (in an arg called `shape`, a bare
                                    shape name works too: `shape: wrap`)
    {$radius_at: [obj, h]}          the object's radius at height h above its base (scene radius profile)
    {$diameter_at: [obj, h]}        2 x that
    {$mass: obj}                    the object's mass as the policy's scene model reports it
    {$obj_xy: obj}, {$obj_pos: obj} where it stands now (xy / xyz)
    {$placed_xy: obj}               where the seed's placement put it (before settling)
    {$table_z: null}                the table top height
    {$goal: name}                   the spec's named xy goal
    {$add: [a, b, ...]}, {$mul: [a, b]}, {$neg: a}, {$tuple: [...]}
goals (functions of the context: kin.Pose, or a list of candidate Poses)
    {$wrist_for: {shape, obj, h, az: null, standoff: 0}}      shape.wrist_for(obj, region=(h, az), standoff)
    {$candidates: {shape, obj, h: null, standoff: 0}}         shape.candidates(obj[, h]): Reach picks one by IK
    {$pose: {obj, offset: [dx, dy, dz], xy: [x, y], z: z, z_over_table: dz, R: level_obj|obj|identity, once: false}}
                                    a pose relative to the object's live pose; xy / z / z_over_table replace those
                                    coordinates; R "level_obj" = upright with the object's yaw; once = frozen at the
                                    first evaluation
predicates (functions of the context returning bool)
    {$step: [name, [status, ...]]}  the executor's live state of a step (pending|active|done|failed|skipped)
    {$step_done: name}, {$step_over: name} (done|failed|skipped), {$step_active: name}
    {$bb_step: [name, [status, ...]]}   the same from ctx.blackboard["steps"] (written at the END of each tick: one
                                    tick later than $step; some older harnesses used it)
    {$event: [fn, args...]}         hoigenbench.skills.events.fn(*args), e.g. [grasp_tripod, R, cap]
    {$held_for: [pred, s]}          pred true for s seconds in a row
    {$latched_for: [pred, s]}       s seconds since pred first became true (it may go false meanwhile)
    {$all_of: [...]}, {$any_of: [...]}, {$not: pred}, {$flag: blackboard_key}, {$after_t: t_abs}
escape hatch
    {$call: {fn: "package.module:function", args: [...], kwargs: {...}}}   resolved args; the result is used as is

Steps: {name, skill, lane, args, after, when, until, overlap_s, on_fail, timeout_s, guard_trunk}. `skill` is a name
from SKILLS (or "package.module:Class"); `on_fail`: abort (default) | skip | {retry: step, max: n}.
"""
from __future__ import annotations

import importlib
from typing import Any

import numpy as np

SKILLS = {"Reach": "reach", "Home": "reach", "WrapGrasp": "grasp", "Hold": "grasp", "Release": "grasp",
          "Lift": "transport", "Carry": "transport", "Present": "transport", "Place": "transport",
          "Stabilise": "transport", "TripodPinch": "pinch", "PadPinch": "pinch", "PinchHold": "pinch",
          "PinchCarry": "pinch", "PinchRelease": "pinch", "TwistStrokes": "twist", "CounterTwist": "twist",
          "ThreadSeat": "twist", "Pour": "pour", "Wait": None}
STEP_KEYS = {"name", "skill", "lane", "args", "after", "when", "until", "overlap_s", "on_fail", "timeout_s",
             "guard_trunk"}
OVER = ("done", "failed", "skipped")


def skill_class(name: str):
    if ":" in name:
        mod, attr = name.split(":", 1)
        return getattr(importlib.import_module(mod), attr)
    if name not in SKILLS:
        raise KeyError(f"unknown skill {name!r} (known: {sorted(SKILLS)}; or give 'package.module:Class')")
    if SKILLS[name] is None:
        return globals()[name]
    return getattr(importlib.import_module(f"hoigenbench.skills.{SKILLS[name]}"), name)


def _import(path: str):
    mod, attr = path.split(":", 1)
    return getattr(importlib.import_module(mod), attr)


def Wait(T: float = 1.0):
    """A step that only waits T seconds and claims nothing (settling time at the end of a plan)."""
    from hoigenbench.skills.context import Skill, Status

    class _Wait(Skill):
        name = "wait"

        def __init__(self, T):
            self.T, self.claims = float(T), ()

        def start(self, ctx):
            self.t0 = ctx.t
            self.t_expected_end = ctx.t + self.T

        def step(self, ctx):
            return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING
    return _Wait(T)


class Builder:
    """Evaluates a spec's expressions on the policy's context. `ex` is the PlanExecutor (live step states)."""

    def __init__(self, spec, ctx, params: dict, ex=None, placements: dict | None = None):
        self.spec, self.ctx, self.params, self.ex = spec, ctx, params, ex
        self.placements = placements or {}
        self._shapes: dict[str, Any] = {}
        self.goals: dict[str, np.ndarray] = {}
        self.record: dict[str, Any] = {}          # facts about the build, copied into the run's metrics

    # ---- shapes and goals ---------------------------------------------------------------------------------------
    def shape(self, name: str):
        if name not in self._shapes:
            if name not in self.spec.shapes:
                raise KeyError(f"unknown shape {name!r} (declared: {sorted(self.spec.shapes)})")
            d = dict(self.spec.shapes[name])
            side = d.pop("side")
            kind = d.pop("kind")
            radius = float(self.value(d.pop("radius")))
            obj = d.pop("obj", None)
            opts = {k: (tuple(v) if isinstance(v, list) else v) for k, v in (self.value(d.pop("opts", {})) or {}).items()}
            if d:
                raise ValueError(f"shape {name}: unknown keys {sorted(d)} (side, kind, radius, obj, opts)")
            if obj is not None:
                opts["obj"] = self.ctx.scene.obj(obj)
            self._shapes[name] = self.ctx.hands[side].shape(kind, radius=radius, **opts)
            self.record.setdefault("shapes", {})[name] = {"side": side, "kind": kind, "radius": round(radius, 5)}
        return self._shapes[name]

    def build_goals(self) -> None:
        for k, v in (self.spec.goals or {}).items():
            self.goals[k] = np.asarray(self.value(v), float)
        if self.goals:
            self.record["goals"] = {k: [round(float(x), 4) for x in v] for k, v in self.goals.items()}

    # ---- expressions --------------------------------------------------------------------------------------------
    def value(self, x, key: str | None = None):
        if isinstance(x, str):
            if x.startswith("$") and len(x) > 1:
                return self._param(x[1:])
            if x.startswith("@") and len(x) > 1:
                return self.shape(x[1:])
            if key == "shape" and x in self.spec.shapes:
                return self.shape(x)
            return x
        if isinstance(x, list):
            return [self.value(v) for v in x]
        if isinstance(x, dict):
            if len(x) == 1:
                (k, v), = x.items()
                if isinstance(k, str) and k.startswith("$"):
                    fn = getattr(self, "x_" + k[1:], None)
                    if fn is None:
                        raise KeyError(f"unknown expression {k!r}")
                    return fn(v)
            return {k: self.value(v, key=k) for k, v in x.items()}
        return x

    def _param(self, name: str):
        if name not in self.params:
            raise KeyError(f"unknown parameter ${name} (declared: {sorted(self.params)})")
        return self.params[name]

    def _obj(self, name):
        return self.ctx.scene.obj(self.value(name))

    def pred(self, x):
        p = self.value(x)
        if not callable(p):
            raise TypeError(f"expected a predicate, got {x!r}")
        return p

    # values
    def x_param(self, v):
        return self._param(v)

    def x_shape(self, v):
        return self.shape(v)

    def x_radius_at(self, v):
        o, h = self.value(v)
        return float(self.ctx.scene.obj(o).radius_at(float(h)))

    def x_diameter_at(self, v):
        return 2.0 * self.x_radius_at(v)

    def x_mass(self, v):
        return float(self._obj(v).mass)

    def x_obj_xy(self, v):
        return np.asarray(self._obj(v).pos, float)[:2].copy()

    def x_obj_pos(self, v):
        return np.asarray(self._obj(v).pos, float).copy()

    def x_table_z(self, v):
        return float(self.ctx.scene.table_z)

    def x_placed_xy(self, v):
        """Where the seed's placement put the object (before any settling): the rig's own record."""
        pl = (self.placements or {}).get(self.value(v))
        if pl is None:
            raise KeyError(f"$placed_xy: no placement for {v!r} (placements: {sorted(self.placements or {})})")
        return np.asarray(pl["xy"], float).copy()

    def x_goal(self, v):
        if v not in self.goals:
            raise KeyError(f"unknown goal {v!r} (goals are built in order; declared: {sorted(self.spec.goals)})")
        return self.goals[v].copy()

    def x_add(self, v):
        vals = [np.asarray(a, float) for a in self.value(v)]
        out = vals[0].copy()
        for a in vals[1:]:
            out = out + a
        return out if out.ndim else float(out)

    def x_mul(self, v):
        vals = [np.asarray(a, float) for a in self.value(v)]
        out = vals[0].copy()
        for a in vals[1:]:
            out = out * a
        return out if out.ndim else float(out)

    def x_neg(self, v):
        a = -np.asarray(self.value(v), float)
        return a if a.ndim else float(a)

    def x_tuple(self, v):
        return tuple(self.value(v))

    # goals
    def x_wrist_for(self, v):
        d = self.value(v)
        shape = d["shape"] if not isinstance(d["shape"], str) else self.shape(d["shape"])
        obj, h, az = d["obj"], d.get("h"), d.get("az")
        if "standoff" in d:
            st = float(d["standoff"])
            return lambda c: shape.wrist_for(c.scene.obj(obj), region=(h, az), standoff=st)
        return lambda c: shape.wrist_for(c.scene.obj(obj), region=(h, az))

    def x_candidates(self, v):
        d = self.value(v)
        shape = d["shape"] if not isinstance(d["shape"], str) else self.shape(d["shape"])
        obj = d["obj"]
        kw = {k: d[k] for k in ("h", "standoff", "azs") if d.get(k) is not None}
        return lambda c: shape.candidates(c.scene.obj(obj), **kw)

    def x_pose(self, v):
        from hoigenbench.skills.kin import Pose
        from hoigenbench.skills.reach import level, quat_mat
        d = self.value(v)
        obj = d.get("obj")
        off = None if d.get("offset") is None else np.asarray(d["offset"], float)
        xy = None if d.get("xy") is None else np.asarray(d["xy"], float)
        z = d.get("z")
        if d.get("z_over_table") is not None:
            z = float(self.ctx.scene.table_z) + float(d["z_over_table"])
        mode = d.get("R", "level_obj" if obj else "identity")
        memo: dict = {}

        def goal(c):
            if d.get("once") and "p" in memo:
                return memo["p"]
            o = c.scene.obj(obj) if obj else None
            p = np.asarray(o.pos, float).copy() if o is not None else np.zeros(3)
            if off is not None:
                p = p + off
            if xy is not None:
                p[:2] = xy
            if z is not None:
                p[2] = float(z)
            if mode == "level_obj":
                R = level(quat_mat(o.quat))
            elif mode == "obj":
                R = quat_mat(o.quat)
            else:
                R = np.eye(3)
            memo["p"] = Pose(p, R)
            return memo["p"]
        return goal

    # predicates
    def _state(self, name):
        ex = self.ex
        return lambda: ex.state[name].status

    def x_step(self, v):
        name, sts = self.value(v)
        st, sts = self._state(name), tuple(sts)
        return lambda c: st() in sts

    def x_step_done(self, v):
        return self.x_step([v, ["done"]])

    def x_step_over(self, v):
        return self.x_step([v, list(OVER)])

    def x_step_active(self, v):
        return self.x_step([v, ["active"]])

    def x_bb_step(self, v):
        name, sts = self.value(v)
        sts = tuple(sts)
        return lambda c: c.blackboard.get("steps", {}).get(name) in sts

    def x_event(self, v):
        from hoigenbench.skills import events as E
        fn, *args = self.value(v)
        return getattr(E, fn)(*args)

    def x_held_for(self, v):
        from hoigenbench.skills import events as E
        p, s = v
        return E.held_for(self.pred(p), float(self.value(s)))

    def x_latched_for(self, v):
        p, s = v
        p, s = self.pred(p), float(self.value(s))
        st: dict = {}

        def f(c):
            if "t" not in st and p(c):
                st["t"] = c.t
            return "t" in st and c.t - st["t"] >= s
        return f

    def x_all_of(self, v):
        ps = [self.pred(p) for p in v]
        return lambda c: all(p(c) for p in ps)

    def x_any_of(self, v):
        ps = [self.pred(p) for p in v]
        return lambda c: any(p(c) for p in ps)

    def x_not(self, v):
        p = self.pred(v)
        return lambda c: not p(c)

    def x_flag(self, v):
        k = self.value(v)
        return lambda c: bool(c.blackboard.get(k))

    def x_after_t(self, v):
        t = float(self.value(v))
        return lambda c: c.t >= t

    def x_call(self, v):
        d = dict(v)
        fn = _import(d["fn"])
        return fn(*self.value(d.get("args", [])), **self.value(d.get("kwargs", {})))

    # ---- the plan -----------------------------------------------------------------------------------------------
    def build_plan(self):
        from hoigenbench.skills.executor import Abort, Plan, Retry, Skip, Step
        self.build_goals()
        if "python" in self.spec.plan:
            fn = _import(self.spec.plan["python"])
            plan = fn(self.ctx, self.params, self)
            self.record["plan"] = {"python": self.spec.plan["python"], "steps": [s.name for s in plan.steps]}
            return plan
        steps = []
        for i, sd in enumerate(self.spec.plan["steps"]):
            bad = set(sd) - STEP_KEYS
            if bad:
                raise ValueError(f"plan step {sd.get('name', i)}: unknown keys {sorted(bad)}")
            cls = skill_class(sd["skill"])
            args = self.value(sd.get("args") or {})
            if not isinstance(args, dict):
                raise TypeError(f"step {sd['name']}: args must be a mapping")
            try:
                skill = cls(**args)
            except TypeError as e:
                raise TypeError(f"step {sd['name']}: {sd['skill']}({', '.join(args)}): {e}") from e
            of = sd.get("on_fail", "abort")
            if isinstance(of, dict) and "retry" in of:
                on_fail = Retry(of["retry"], int(of.get("max", 1)))
            elif of == "skip":
                on_fail = Skip()
            elif of in ("abort", None):
                on_fail = Abort()
            else:
                raise ValueError(f"step {sd['name']}: on_fail {of!r} (abort | skip | {{retry: step, max: n}})")
            gt = sd.get("guard_trunk", False)
            steps.append(Step(sd["name"], skill, lane=sd["lane"], after=sd.get("after"),
                              when=None if sd.get("when") is None else self.pred(sd["when"]),
                              until=None if sd.get("until") is None else self.pred(sd["until"]),
                              overlap_s=float(self.value(sd.get("overlap_s", 0.0))), on_fail=on_fail,
                              timeout_s=None if sd.get("timeout_s") is None else float(self.value(sd["timeout_s"])),
                              guard_trunk=self.pred(gt) if isinstance(gt, dict) else bool(gt)))
        self.record["plan"] = {"steps": [s.name for s in steps]}
        return Plan(*steps)
