"""Verify rig-search candidates on the CPU bench (full body, the bench's physics, the family planner unchanged).

    python -m hoigenbench.motiongen.verify --object drinking_glass --family power --side R --seeds 101-110 \
        --cand results/gpu_motion/<run>/top.json:final --cand results/gpu_motion/<run>/top.json:best0 \
        --baseline --run <name> [--shard 0/2]
    -> results/gpu_motion/bench/<name>/<label>/<object>/<family>/<side>/seed<k>/trial.json (+ summary.json)

Each candidate is a TUNE override dict (controller.to_tune; the `_rig_only` keys are dropped: the bench has no knob for
them) passed to bench.run_trial exactly as `hgb grasptest --tune` would. `--baseline` adds the family's own TUNE.
Run each shard under the slot helper (one process per slot).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results" / "gpu_motion" / "bench"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


def load_cand(spec: str) -> tuple[str, dict]:
    path, _, key = spec.partition(":")
    d = json.loads(Path(path).read_text())
    if key in ("", "final"):
        t = d["final_tune"]
        label = "final"
    elif key.startswith("best"):
        i = int(key[4:] or 0)
        t = d["best"][i]["tune"]
        label = key
    else:
        t = d[key]
        label = key
    t = {k: v for k, v in t.items() if not k.startswith("_")}
    return f"{Path(path).parent.name}_{label}", t


def main(argv=None):
    from hoigenbench.grasp import bench
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", required=True)
    ap.add_argument("--family", default="power")
    ap.add_argument("--side", default="R")
    ap.add_argument("--seeds", default="101-110")
    ap.add_argument("--cand", action="append", default=[])
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--run", required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(argv)
    seeds = bench.parse_seeds(a.seeds)
    cands = [("baseline", None)] if a.baseline else []
    cands += [load_cand(c) for c in a.cand]
    k, n = (int(x) for x in a.shard.split("/"))
    jobs = [(lab, tune, s) for lab, tune in cands for s in seeds]
    jobs = jobs[k::n]
    out = ROOT / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.json").write_text(json.dumps({lab: t for lab, t in cands}, indent=1))
    recs = []
    for lab, tune, s in jobs:
        r = bench.run_trials([(a.object, a.family, a.side, s, tune)], run=lab, n_jobs=1, root=out)
        recs += [dict(r[0], label=lab)]
    # summary over everything present (all shards)
    summ = {}
    for lab, _ in cands:
        rs = [json.loads(p.read_text()) for p in (out / lab).rglob("trial.json")]
        ks = sum(bool(r.get("success")) for r in rs)
        kh = sum(bool(r.get("held")) for r in rs)
        stages = {}
        for r in rs:
            stages[str(r.get("stage_reached"))] = stages.get(str(r.get("stage_reached")), 0) + 1
        gl = [((r.get("metrics") or {}).get("grip_load") or {}).get("median") for r in rs]
        gl = [g for g in gl if g is not None]
        summ[lab] = {"n": len(rs), "success": ks, "success_ci": wilson(ks, len(rs)), "held": kh,
                     "held_ci": wilson(kh, len(rs)), "stages": stages,
                     "grip_load_median": sorted(gl)[len(gl) // 2] if gl else None}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
