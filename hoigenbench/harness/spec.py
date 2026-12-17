"""Skill test specs: what to build, which seeds, which plan with which parameters, and what counts as success.

A spec is a YAML (or JSON) file or a dict. Every key is optional except `name` and `plan`:

    name: cap_pinch_carry              # result folder name
    description: free cap on the table -> tripod pinch -> lift 5 cm -> carry 15 cm -> place -> release
    task: drink_water                  # the base scene: the task's furniture, objects, body and physics (default:
                                       # $HGB_TASK, else the only task of the catalog, as in a workspace)
    body: {}                           # merged over the task's body block (new physics options, e.g. {impedance: v4})
    water: false                       # false: no-water mode (particles' mass rides in the bottle, fill_as_mass)
    episode: {duration_s: 21, settle_s: 0.5}
    scene:
      keep: [bottle, cup]              # objects kept from the task's scene (default: all)
      objects: {bottle: {params: {engaged: false}}}    # per-object overrides, merged (params merged key by key)
      placement:                       # per-seed perturbation; rng = numpy default_rng(rng_base + seed)
        cap: {base: [0.17, 0.12], dxy: 0.01, yaw: true, via: free_joint}   # via on_table (default) | free_joint
      rng_base: 1000
      settle_frames: 24                # free_joint placements: steps at the initial targets after placing
    seeds: {tuned: [0, 1, 2], held_out: [10, 11, 12, 13, 14]}
    params:                            # declared parameters: a default and (optionally) a search domain
      h: {default: 0.008, low: 0.006, high: 0.011}
      F_tip_N: {default: 1.0, low: 0.6, high: 2.0}
      chain: {default: depth, choices: [depth, regulator]}
    shapes:                            # hand shapes, referenced as "@name" in plan args
      tri: {side: R, kind: tripod, radius: {$radius_at: [cap, $h]}, opts: {h: $h, preload: [0.004, 0.004]}}
    goals: {cap: {$add: [{$obj_xy: cap}, [-0.14, -0.05]]}}   # named xy goals per object (place error metric)
    focus: [cap]                       # objects the metrics describe (default: every object)
    plan:
      steps:
        - {name: reach, skill: Reach, lane: R, args: {side: R, goal: {$wrist_for: {shape: tri, obj: cap, h: $h}}, ...}}
        - ...
      # or: python: "package.module:function"   -> function(ctx, params, spec) returns a skills.executor.Plan
    success:                           # every item must hold (see predicates.py)
      - {steps: [release], status: done}
      - {metric: objects.cap.end_tilt_deg, lt: 10}
    objective:                         # what a parameter search maximises (see search.py)
      terms: [{success: 100}, {metric: grip.cap.gf_lf_med, w: -1.0, clip: [0, 20]}]
    runner: {kin_sync: build, max_seconds: 16, keyframes: first, keep_log: true}
    provenance: {ported_from: "...", published: "..."}   # free text, copied into the report

Parameter references: "$name" anywhere in shapes / goals / plan args is the parameter's value for this run.
Expressions: a dict with one key that starts with "$" (plan.py lists them). "@name" is the shape `name`.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPEC_KEYS = {"name", "description", "task", "body", "water", "episode", "scene", "seeds", "params", "shapes", "goals",
             "focus", "plan", "success", "objective", "runner", "provenance", "rig_note"}
RUNNER_DEFAULTS = {"kin_sync": "build", "max_seconds": None, "keyframes": "first", "keep_log": True,
                   "keyframe_cams": ["cam_hands"], "audit": True, "video": False}


@dataclass
class Param:
    name: str
    default: Any
    low: float | None = None
    high: float | None = None
    choices: list | None = None
    kind: str = "float"            # float | int | choice | bool | fixed
    log: bool = False              # search in log space (positive domains)

    @property
    def searchable(self) -> bool:
        return self.choices is not None or (self.low is not None and self.high is not None)

    def clip(self, v):
        if self.kind == "choice":
            if v not in self.choices:
                raise ValueError(f"param {self.name}: {v!r} not in {self.choices}")
            return v
        if self.kind == "bool":
            return bool(v)
        if self.kind in ("float", "int") and isinstance(v, (int, float)) and not isinstance(v, bool):
            if self.low is not None:
                v = max(self.low, v)
            if self.high is not None:
                v = min(self.high, v)
            return int(round(v)) if self.kind == "int" else float(v)
        return v

    def describe(self) -> dict:
        d = {"default": self.default, "kind": self.kind}
        if self.choices is not None:
            d["choices"] = self.choices
        if self.low is not None:
            d["low"], d["high"] = self.low, self.high
        if self.log:
            d["log"] = True
        return d


def _param(name: str, v) -> Param:
    if not isinstance(v, dict) or "default" not in v:          # a bare value: a fixed parameter
        return Param(name, v, kind="fixed")
    d = v["default"]
    if "choices" in v:
        return Param(name, d, choices=list(v["choices"]), kind="choice")
    if isinstance(d, bool):
        return Param(name, d, kind="bool")
    kind = v.get("kind") or ("int" if isinstance(d, int) else "float" if isinstance(d, float) else "fixed")
    lo, hi = v.get("low"), v.get("high")
    if (lo is None) != (hi is None):
        raise ValueError(f"param {name}: give both low and high (or neither)")
    if lo is not None and not (float(lo) <= float(d) <= float(hi)):
        raise ValueError(f"param {name}: default {d} outside [{lo}, {hi}]")
    return Param(name, d, None if lo is None else float(lo), None if hi is None else float(hi), kind=kind,
                 log=bool(v.get("log", False)))


@dataclass
class Spec:
    name: str
    raw: dict
    path: Path | None = None
    task: str | None = None
    description: str = ""
    body: dict = field(default_factory=dict)
    water: bool = False
    episode: dict = field(default_factory=dict)
    scene: dict = field(default_factory=dict)
    seeds: dict = field(default_factory=lambda: {"tuned": [0, 1, 2], "held_out": [10, 11, 12]})
    params: dict = field(default_factory=dict)
    shapes: dict = field(default_factory=dict)
    goals: dict = field(default_factory=dict)
    focus: list | None = None
    plan: dict = field(default_factory=dict)
    success: list = field(default_factory=list)
    objective: dict = field(default_factory=dict)
    runner: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    # ---- parameters ----------------------------------------------------------------------------------------------
    def defaults(self) -> dict:
        return {k: copy.deepcopy(p.default) for k, p in self.params.items()}

    def resolve(self, overrides: dict | None = None) -> dict:
        """Parameter values for one run: the defaults, then `overrides` (unknown names are an error), each clipped to
        its declared domain."""
        out = self.defaults()
        for k, v in (overrides or {}).items():
            if k not in self.params:
                raise KeyError(f"spec {self.name}: unknown parameter {k!r} (declared: {sorted(self.params)})")
            out[k] = self.params[k].clip(v)
        return out

    def searchable(self, names: list[str] | None = None) -> list[Param]:
        ps = [p for p in self.params.values() if p.searchable and p.kind != "fixed"]
        if names:
            missing = set(names) - {p.name for p in ps}
            if missing:
                raise KeyError(f"not searchable (no domain declared): {sorted(missing)}")
            ps = [p for p in ps if p.name in names]
        return ps

    def all_seeds(self) -> list[tuple[int, str]]:
        return [(int(s), "tuned") for s in self.seeds.get("tuned", [])] + \
               [(int(s), "held_out") for s in self.seeds.get("held_out", [])]

    def run_opts(self) -> dict:
        return {**RUNNER_DEFAULTS, **(self.runner or {})}

    def summary(self) -> dict:
        return {"name": self.name, "task": self.task, "description": self.description, "water": self.water,
                "body": self.body, "seeds": self.seeds, "params": {k: p.describe() for k, p in self.params.items()},
                "focus": self.focus, "provenance": self.provenance, "path": str(self.path) if self.path else None}


def load_spec(src, overrides: dict | None = None) -> Spec:
    """A Spec from a path (.yaml / .yml / .json), a YAML/JSON string, or a dict. `overrides` deep-merges into the raw
    spec first (e.g. {"seeds": {"tuned": [0]}})."""
    path = None
    if isinstance(src, dict):
        raw = copy.deepcopy(src)
    else:
        p = Path(str(src))
        if p.suffix in (".yaml", ".yml", ".json") and p.exists():
            path = p.resolve()
            text = p.read_text()
        elif isinstance(src, str) and ("\n" in src or src.strip().startswith("{")):
            text = src
        else:
            from . import SPEC_DIR
            cand = SPEC_DIR / f"{src}.yaml"
            if not cand.exists():
                raise FileNotFoundError(f"no spec file {src!r} (and no {cand})")
            path = cand
            text = cand.read_text()
        raw = _parse(text)
    if overrides:
        raw = deep_merge(raw, overrides)
    unknown = set(raw) - SPEC_KEYS
    if unknown:
        raise ValueError(f"unknown spec keys {sorted(unknown)} (allowed: {sorted(SPEC_KEYS)})")
    if "name" not in raw or "plan" not in raw:
        raise ValueError("a spec needs `name` and `plan`")
    plan = raw["plan"]
    if not isinstance(plan, dict) or not (("steps" in plan) ^ ("python" in plan)):
        raise ValueError("plan: give either `steps: [...]` or `python: module:function`")
    params = {k: _param(k, v) for k, v in (raw.get("params") or {}).items()}
    seeds = raw.get("seeds") or {"tuned": [0, 1, 2], "held_out": [10, 11, 12]}
    overlap = set(seeds.get("tuned", [])) & set(seeds.get("held_out", []))
    if overlap:
        raise ValueError(f"seeds {sorted(overlap)} are both tuned and held out")
    runner = raw.get("runner") or {}
    bad = set(runner) - set(RUNNER_DEFAULTS)
    if bad:
        raise ValueError(f"unknown runner keys {sorted(bad)} (allowed: {sorted(RUNNER_DEFAULTS)})")
    if runner.get("kin_sync", "build") not in ("build", "tick", "none"):
        raise ValueError("runner.kin_sync: build | tick | none")
    return Spec(name=str(raw["name"]), raw=raw, path=path, task=raw.get("task") or default_task(),
                description=str(raw.get("description", "")).strip(), body=dict(raw.get("body") or {}),
                water=bool(raw.get("water", False)), episode=dict(raw.get("episode") or {}),
                scene=dict(raw.get("scene") or {}), seeds={k: [int(s) for s in v] for k, v in seeds.items()},
                params=params, shapes=dict(raw.get("shapes") or {}), goals=dict(raw.get("goals") or {}),
                focus=list(raw["focus"]) if raw.get("focus") else None, plan=plan,
                success=list(raw.get("success") or []), objective=dict(raw.get("objective") or {}),
                runner=runner, provenance=dict(raw.get("provenance") or {}))


def default_task() -> str:
    """$HGB_TASK, else the catalog's only task (a model-under-test workspace has exactly one), else drink_water."""
    import os
    if os.environ.get("HGB_TASK"):
        return os.environ["HGB_TASK"]
    try:
        from hoigenbench.tasks import catalog
        sc = catalog().get("scenarios") or catalog().get("tasks") or []
        if len(sc) == 1:
            return sc[0]["id"] if isinstance(sc[0], dict) else str(sc[0])
    except Exception:                                       # noqa: BLE001
        pass
    return "drink_water"


def _parse(text: str) -> dict:
    s = text.strip()
    if s.startswith("{"):
        return json.loads(s)
    import yaml
    out = yaml.safe_load(text)
    if not isinstance(out, dict):
        raise ValueError("a spec must be a mapping")
    return out


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out
