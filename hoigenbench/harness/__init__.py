"""Skill acceptance harness: test a skill or a skill sequence on seeds, in the real physics, before it enters a plan.

    python -m hoigenbench.harness run <spec> [--tag T] [--jobs 2] [--set name=value ...] [--seeds 0,1,10]
    python -m hoigenbench.harness search <spec> [--tag T] [--method cem|random] [--budget 12] [--pop 4] [--params a,b]
    python -m hoigenbench.harness list | show <spec> | report <dir>

    from hoigenbench.harness import load_spec, run_spec, run_seed, search
    spec = load_spec("hoigenbench/harness/specs/cap_pinch_carry.yaml")
    summary = run_spec(spec, tag="base", jobs=2)

A spec (spec.py) declares the scene (the task's, with objects kept / overridden / placed per seed), the tuned and
held-out seeds, the parameters (defaults and search domains), the plan (skills from hoigenbench.skills with
arguments that may reference the parameters, plan.py), and the success predicate (predicates.py). Each run goes
through the official runner (hoigenbench.sim.runner.run_policy) with assist off; the plan is executed by the skills'
PlanExecutor on exactly what a policy sees; the classified no-glue audit is recorded with every run; the standard
metrics (metrics.py) come from the run's own log. `search` tunes declared parameters on the tuned seeds (random or
CEM) and reports the found parameters' held-out performance separately. Docs: docs/PRIMITIVES.md section F.

`PlanPolicy` (policy.py) is the Plan -> Policy adapter a policy.py can subclass.
"""
from __future__ import annotations

from pathlib import Path

SPEC_DIR = Path(__file__).resolve().parent / "specs"
__version__ = "1"


def __getattr__(name):                     # lazy: importing the package must not import mujoco / the skills
    if name in ("load_spec", "Spec"):
        from . import spec as _s
        return getattr(_s, name)
    if name in ("run_spec", "run_seed", "run_many", "results_root"):
        from . import runner as _r
        return getattr(_r, name)
    if name == "search":
        from .search import search
        return search
    if name in ("PlanPolicy", "HarnessPolicy"):
        from . import policy as _p
        return getattr(_p, name)
    raise AttributeError(name)
