"""Command line of the skill harness (docs/PRIMITIVES.md section F).

    python -m hoigenbench.harness run <spec> [--tag base] [--jobs 2] [--seeds 0,1,10] [--set h=0.009] [--keyframes all]
    python -m hoigenbench.harness search <spec> [--tag s1] [--method cem] [--budget 12] [--pop 4] [--params h,F_tip_N]
    python -m hoigenbench.harness list                       # the specs in hoigenbench/harness/specs/
    python -m hoigenbench.harness show <spec>                # parameters, seeds, plan steps, success items
    python -m hoigenbench.harness report <run dir>           # rebuild report.md / .html from the seed folders

<spec> is a path to a .yaml / .json file or the name of a file in hoigenbench/harness/specs/. Results go to
results/harness/<spec name>/<tag>/ (inside a model-under-test workspace: skill_runs/<spec name>/<tag>/). Every run is
niced (+10) and single-threaded; --jobs runs seeds in parallel processes, capped at $HGB_HARNESS_MAX_JOBS (default 2).
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def _sets(items: list[str]) -> dict:
    out = {}
    for s in items:
        k, _, v = s.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _seeds(spec, arg: str | None):
    if not arg:
        return None
    tuned = set(spec.seeds.get("tuned", []))
    held = set(spec.seeds.get("held_out", []))
    out = []
    for s in arg.split(","):
        s = int(s)
        out.append((s, "tuned" if s in tuned else "held_out" if s in held else "extra"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hoigenbench.harness", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a spec's seeds")
    r.add_argument("spec")
    r.add_argument("--tag", default="base")
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--seeds", default=None, help="comma list (default: the spec's tuned + held-out seeds)")
    r.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="parameter value (JSON)")
    r.add_argument("--keyframes", default=None, choices=("first", "all", "none"))
    r.add_argument("--root", default=None, help="results root (default results/harness)")
    r.add_argument("--no-nice", action="store_true")
    s = sub.add_parser("search", help="search declared parameters on the tuned seeds, then check held-out seeds")
    s.add_argument("spec")
    s.add_argument("--tag", default="search")
    s.add_argument("--method", default="cem", choices=("cem", "random"))
    s.add_argument("--budget", type=int, default=12, help="candidates in total (incl. the defaults)")
    s.add_argument("--pop", type=int, default=4, help="CEM candidates per generation")
    s.add_argument("--params", default=None, help="comma list of parameters to search (default: all with a domain)")
    s.add_argument("--jobs", type=int, default=1)
    s.add_argument("--seed", type=int, default=0, help="the search's own random seed")
    s.add_argument("--root", default=None)
    s.add_argument("--no-nice", action="store_true")
    sub.add_parser("list", help="the specs shipped in hoigenbench/harness/specs/")
    sh = sub.add_parser("show", help="print a spec's parameters, seeds, steps and success items")
    sh.add_argument("spec")
    rp = sub.add_parser("report", help="rebuild the report of a run directory")
    rp.add_argument("dir")
    a = ap.parse_args(argv)

    from .spec import load_spec
    if a.cmd == "list":
        from . import SPEC_DIR
        for p in sorted(SPEC_DIR.glob("*.yaml")):
            sp = load_spec(p)
            print(f"{p.stem:28s} {sp.description.splitlines()[0][:100] if sp.description else ''}")
        return 0
    if a.cmd == "show":
        sp = load_spec(a.spec)
        print(json.dumps(sp.summary(), indent=1, default=str))
        if "steps" in sp.plan:
            for st in sp.plan["steps"]:
                print(f"  step {st['name']:14s} {st['skill']:14s} lane {st['lane']:7s} after {st.get('after')}")
        print("success:", json.dumps(sp.success))
        return 0
    if a.cmd == "report":
        d = Path(a.dir)
        res = [json.loads((p / "metrics.json").read_text()) for p in sorted(d.glob("seed*")) if (p / "metrics.json").exists()]
        sm = json.loads((d / "summary.json").read_text())
        sp = load_spec(sm["spec_summary"]["path"]) if sm["spec_summary"].get("path") else None
        if sp is None:
            print("summary.json has no spec path; cannot rebuild")
            return 1
        from .report import write_report
        write_report(sp, sm, res, d)
        print(d / "report.md")
        return 0
    if not a.no_nice:
        try:
            os.nice(10)
        except OSError:
            pass
    spec = load_spec(a.spec)
    root = Path(a.root) if a.root else None
    if a.cmd == "run":
        from .runner import run_spec
        sm = run_spec(spec, tag=a.tag, params=_sets(a.set), seeds=_seeds(spec, a.seeds), jobs=a.jobs, root=root,
                      keyframes=a.keyframes)
        print(json.dumps({k: sm[k] for k in ("tuned", "held_out")}, indent=1))
        return 0
    from .search import search
    rep = search(spec, tag=a.tag, method=a.method, budget=a.budget, pop=a.pop,
                 names=a.params.split(",") if a.params else None, jobs=a.jobs, seed=a.seed, root=root)
    print(json.dumps({k: rep[k] for k in ("default", "best")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
