"""CEM directly on the CPU bench (the CPU alternative: the objective IS the verifier, full body, the bench's physics).

    python -m hoigenbench.motiongen.benchcem --object drinking_glass --family power --side R --seeds 1-3 \
        --pop 8 --iters 3 --shards 2 --run glass_benchcem_v1 [--init results/gpu_motion/<run>/top.json]

Every iteration the driver writes the jobs and launches `--shards` worker processes (nice 10, single-threaded BLAS),
each running its share of
bench.run_trial calls sequentially. Search space SPACE: the power family's TUNE keys that move the arm's approach
(az_offset, h offset, standoff, the straight-in lead and speed, thumb_open_deg, approach_up) plus the closure
timing; everything else stays at the family's TUNE (or the GPU candidate given with --init, whose values seed the
mean). Score per trial = the bench's stage index (0 .. 8) minus human-likeness penalties (grip / load outside the
chosen 1.2-3.0 band when held, pushed before the grasp, slip in the hand), mean over the seeds.
Results: results/gpu_motion/bench/<run>/it<k>/c<j>/... trial.json, <run>/benchcem.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "results" / "gpu_motion" / "bench"
# name, lo, hi, prior (the family's TUNE value), how it maps onto the TUNE
SPACE = [("az_offset", -30.0, 40.0, 0.0), ("dh", -0.015, 0.015, 0.0), ("standoff", 0.0, 0.05, 0.02),
         ("lead", 0.04, 0.14, 0.08), ("approach_v_max", 0.06, 0.25, 0.15), ("thumb_open_deg", 0.0, 40.0, 20.0),
         ("approach_up", 0.0, 0.03, 0.0), ("close_T", 0.6, 2.0, 1.2)]
STAGE_W = {"contact": 1, "grasped": 2, "lifted": 3, "held_3s": 4, "shaken": 5, "placed": 6, "released": 7, "home": 8}


def to_tune(x: np.ndarray, h_fam: float, base: dict | None = None) -> dict:
    v = {n: float(np.clip(xi, lo, hi)) for (n, lo, hi, _), xi in zip(SPACE, x)}
    t = dict(base or {})
    t.update({"az_offset": round(v["az_offset"], 2), "h": round(h_fam + v["dh"], 4), "standoff": round(v["standoff"], 4),
              "reach_kw": {"lead": round(v["lead"], 3), "approach_v_max": round(v["approach_v_max"], 3)},
              "thumb_open_deg": round(v["thumb_open_deg"], 2), "approach_up": round(v["approach_up"], 4)})
    gk = dict(t.get("grasp_kw") or {})
    gk["close_T"] = round(v["close_T"], 3)
    t["grasp_kw"] = gk
    return t


def score(rec: dict) -> float:
    m = rec.get("metrics") or {}
    s = float(STAGE_W.get(str(rec.get("stage_reached")), 0)) if rec.get("stage_reached") not in (None, "n/a") else 0.0
    gl = (m.get("grip_load") or {}).get("median")
    pen = 0.0
    if rec.get("held") and gl:
        pen += max(0.0, math.log(gl / 3.0)) + max(0.0, math.log(1.2 / gl))
    pushed = (m.get("pre_grasp") or {}).get("pushed_mm") or 0.0
    slip = (m.get("bench_window") or {}).get("slip_mm_max") or 0.0
    return s - pen - 0.5 * min(pushed / 20.0, 1.0) - 0.5 * min(slip / 20.0, 1.0)


def worker(jobs_path: Path, shard: str):
    from hoigenbench.grasp import bench
    jobs = json.loads(jobs_path.read_text())
    k, n = (int(x) for x in shard.split("/"))
    for j in jobs[k::n]:
        out = Path(j["out"])
        if (out / "trial.json").exists():
            continue
        bench.run_trial(j["object"], j["family"], j["side"], j["seed"], out, tune=j["tune"], log=print)
        sys.stdout.flush()


def h_family(obj: str, family: str) -> float:
    """The family's palm height for the object (power: the h rule from the catalog geometry)."""
    from hoigenbench.grasp import api
    fam = api.load_family(family)
    entry = api.catalog_object(obj)
    T = api.family_tune(fam)
    prof = fam.envelope_profile(entry) if hasattr(fam, "envelope_profile") else None
    height = float(api.dims(entry)["height"])
    if T.get("h") is not None:
        return float(T["h"])
    return float(min(T["h_tall"], 0.6 * height)) if T.get("h_rule") == "legacy" else float(T["h_tall"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--object")
    ap.add_argument("--family", default="power")
    ap.add_argument("--side", default="R")
    ap.add_argument("--seeds", default="1-3")
    ap.add_argument("--pop", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--run")
    ap.add_argument("--h-family", type=float, default=None)
    ap.add_argument("--init", default=None, help="a GPU top.json: its final_tune seeds the mean / fills other keys")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.worker:
        worker(Path(a.worker), a.shard)
        return
    from hoigenbench.grasp import bench
    seeds = bench.parse_seeds(a.seeds)
    hf = a.h_family if a.h_family is not None else h_family(a.object, a.family)
    base = {}
    mu = np.array([p[3] for p in SPACE], float)
    if a.init:
        it = json.loads(Path(a.init).read_text())["final_tune"]
        base = {k: v for k, v in it.items() if not k.startswith("_")}
        rk = base.get("reach_kw") or {}
        mu = np.array([base.get("az_offset", 0.0), base.get("h", hf) - hf, base.get("standoff", 0.02),
                       rk.get("lead", 0.08), rk.get("approach_v_max", 0.15), base.get("thumb_open_deg", 20.0),
                       base.get("approach_up", 0.0), (base.get("grasp_kw") or {}).get("close_T", 1.2)])
    lo = np.array([p[1] for p in SPACE])
    hi = np.array([p[2] for p in SPACE])
    std = 0.25 * (hi - lo)
    rng = np.random.default_rng(a.seed)
    out = ROOT / a.run
    out.mkdir(parents=True, exist_ok=True)
    hist = []
    n_el = max(2, a.pop // 4)
    for itn in range(a.iters):
        X = np.clip(mu + std * rng.standard_normal((a.pop, len(SPACE))), lo, hi)
        X[0] = mu
        jobs = []
        for c, x in enumerate(X):
            t = to_tune(x, hf, base)
            for s in seeds:
                jobs.append({"object": a.object, "family": a.family, "side": a.side, "seed": s, "tune": t,
                             "out": str(out / f"it{itn}" / f"c{c}" / f"seed{s}"), "cand": c})
        jp = out / f"it{itn}" / "jobs.json"
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(jobs, indent=1))
        procs = []
        for k in range(a.shards):
            cmd = ["nice", "-n", "10", sys.executable, "-m", "hoigenbench.motiongen.benchcem",
                   "--worker", str(jp), "--shard", f"{k}/{a.shards}"]
            procs.append(subprocess.Popen(cmd, cwd=str(REPO), stdout=open(jp.parent / f"shard{k}.log", "w"),
                                          stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1",
                                                                         "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                                                                         "MKL_NUM_THREADS": "1"}))
        for p in procs:
            p.wait()
        sc = np.zeros(a.pop)
        stages = [[] for _ in range(a.pop)]
        for j in jobs:
            f = Path(j["out"]) / "trial.json"
            r = json.loads(f.read_text()) if f.exists() else {}
            sc[j["cand"]] += score(r) / len(seeds)
            stages[j["cand"]].append(r.get("stage_reached"))
        order = np.argsort(-sc)
        el = X[order[:n_el]]
        mu = 0.7 * el.mean(0) + 0.3 * mu
        std = np.maximum(0.7 * el.std(0) + 0.3 * std, 0.04 * (hi - lo))
        rec = {"iter": itn, "scores": sc.tolist(), "stages": stages, "X": X.tolist(), "best": int(order[0]),
               "best_tune": to_tune(X[order[0]], hf, base), "mu": mu.tolist(), "mu_tune": to_tune(mu, hf, base)}
        hist.append(rec)
        print(f"iter {itn}: best {sc[order[0]]:.2f} mean {sc.mean():.2f} stages of best {stages[order[0]]}", flush=True)
        (out / "benchcem.json").write_text(json.dumps({"space": SPACE, "seeds": seeds, "h_family": hf, "history": hist},
                                                      indent=1))


if __name__ == "__main__":
    main()
