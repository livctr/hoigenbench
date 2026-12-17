#!/usr/bin/env python
"""Plan-time gate: check every stage's FULL motion of a stage-template plan before any sim.

    .venv/bin/python tools/gate.py <plan.py> [--task SLUG] [--start h1] [--from-run RUN --t T] [--snapshot NPZ --from-run RUN]
                                   [--logged RUN] [--stages A,B] [--margin fing:*edge*=0.001 ...] [--reach-mm 3]
                                   [--sustain-s 1.0] [--json out.json]

<plan.py> defines stages(info, ctx) -> [stageplan.Stage] (or STAGES); optional TASK = "<slug>", optional
gate_setup(ctx) (e.g. a start posture). Start state: the task's official start (env.reset; --start hN a perturbed
start), a logged state (--from-run RUN --t T: log.npz at t), or a snapshot (--snapshot NPZ with obs_* arrays, scene
from --from-run RUN). --logged RUN: every Move re-planned from RUN's logged state at its step's start (plan_log.json):
the run-time planning, re-checked at plan time (for physics-driven stages: cloth, pushed objects).
Prints one row per Move (reach err, posture, per-geom clearance, load) and per stage check; exit 1 if a stage FAILS.
Checks and rules: reference/_lib/gate.py (module doc), docs/PRIMITIVES.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--task", default=None)
    ap.add_argument("--start", default=None, help="perturbed start id (h1 ..) for the official env start")
    ap.add_argument("--from-run", default=None)
    ap.add_argument("--t", type=float, default=None)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--logged", default=None)
    ap.add_argument("--stages", default=None)
    ap.add_argument("--margin", action="append", default=[], help="[group:]pattern=metres (per-geom clearance margin)")
    ap.add_argument("--reach-mm", type=float, default=None)
    ap.add_argument("--reach-deg", type=float, default=None)
    ap.add_argument("--sustain-s", type=float, default=None)
    ap.add_argument("--names", default="fail", choices=("fail", "warn"), help="allow / ignore / held names that match nothing")
    ap.add_argument("--json", default=None)
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args(argv)
    from _lib import gate as G
    spec = importlib.util.spec_from_file_location("gate_plan", a.plan)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(a.plan).resolve().parent))
    spec.loader.exec_module(mod)
    slug = a.task or getattr(mod, "TASK", None) or Path(a.plan).resolve().parent.name
    if a.logged:
        ctx, where = None, f"logged {a.logged}"
    elif a.snapshot:
        ctx, where = G.logged_ctx(a.from_run, snap=a.snapshot), f"snapshot {a.snapshot}"
    elif a.from_run:
        ctx, where = G.logged_ctx(a.from_run, a.t), f"{a.from_run} @ t {a.t}"
    else:
        ctx, where = G.env_ctx(slug, start=a.start, workdir=a.workdir), f"{slug} {'start ' + a.start if a.start else 'official start'}"
    ref = ctx if ctx is not None else G.logged_ctx(a.logged, 0.0)
    if hasattr(mod, "gate_setup") and ctx is not None:
        mod.gate_setup(ctx)
    stages = mod.stages(ref.info, ref) if hasattr(mod, "stages") else list(mod.STAGES)
    margins = {}
    for m in a.margin:
        k, v = m.rsplit("=", 1)
        margins[k] = float(v)
    kw = {k: v for k, v in (("reach_mm", a.reach_mm), ("reach_deg", a.reach_deg), ("sustain_s", a.sustain_s)) if v is not None}
    only = set(a.stages.split(",")) if a.stages else None
    rows = G.run(stages, ctx, logged=a.logged, only=only, margins=margins, verbose=False, names=a.names, **kw)
    print(G.table(rows, f"{Path(a.plan).name} | {where}"))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, default=str, indent=1))
    return G.exit_code(rows)


if __name__ == "__main__":
    sys.exit(main())
