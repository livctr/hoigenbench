"""Parameter search over a spec's declared parameters, scored on the tuned seeds only, then checked on held-out seeds.

    rep = search(spec, tag="s1", method="cem", budget=12, pop=4, names=["h", "F_tip_N"], jobs=2)

* method "random": `budget` candidates, the first is the defaults, the rest uniform in the declared domains.
* method "cem" (cross-entropy method, elitist): generations of `pop` candidates (the first generation starts with the
  defaults) drawn from a Gaussian over the normalised domain (initial spread 0.35 of the domain; log-scaled where the
  parameter says `log: true`) and a categorical over `choices`; after each generation the best max(2, elite_frac x pop)
  candidates found SO FAR move the mean and set the spread (smoothing 0.7, floor 0.05 of the domain). Total
  candidates = `budget`.
Each candidate runs every tuned seed; its score is the mean of the per-run objective (predicates.score; default:
100 x success). Ties go to the higher success count, then to the earlier candidate. After the search, the defaults and
the best candidate run the held-out seeds; the report gives the tuned and held-out numbers side by side, so a search
result is never presented as validation. Candidate runs keep metrics.json and plan_log.json but not the log.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .runner import _js, results_root, run_many
from .spec import deep_merge, load_spec


def _to_u(p, v) -> float:
    lo, hi = p.low, p.high
    if p.log and lo > 0:
        return (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
    return (float(v) - lo) / (hi - lo) if hi > lo else 0.5


def _from_u(p, u: float):
    u = float(np.clip(u, 0.0, 1.0))
    lo, hi = p.low, p.high
    v = math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo))) if (p.log and lo > 0) else lo + u * (hi - lo)
    return p.clip(v)


def search(spec, tag: str = "search", method: str = "cem", budget: int = 12, pop: int = 4, elite_frac: float = 0.34,
           names: list[str] | None = None, jobs: int = 1, seed: int = 0, root: Path | None = None, nice: int = 0,
           log=print) -> dict:
    from .report import write_search_report
    ps = spec.searchable(names)
    if not ps:
        raise ValueError(f"spec {spec.name}: no searchable parameters (declare low/high or choices)")
    tuned = [int(s) for s in spec.seeds.get("tuned", [])]
    held = [int(s) for s in spec.seeds.get("held_out", [])]
    if not tuned:
        raise ValueError("search needs tuned seeds")
    root = Path(root) if root is not None else results_root()
    base = root / spec.name / tag
    base.mkdir(parents=True, exist_ok=True)
    quiet = load_spec(deep_merge(spec.raw, {"runner": {"keep_log": False, "keyframes": "none"}}))
    quiet.path = spec.path
    rng = np.random.default_rng(seed)
    cont = [p for p in ps if p.kind != "choice" and p.kind != "bool"]
    cat = [p for p in ps if p.kind in ("choice", "bool")]
    mu = np.array([_to_u(p, p.default) for p in cont], float)
    sd = np.full(len(cont), 0.35)
    probs = {p.name: np.full(len(p.choices if p.kind == "choice" else [False, True]),
                             1.0 / len(p.choices if p.kind == "choice" else [0, 1])) for p in cat}
    candidates: list[dict] = []
    t0 = time.perf_counter()
    n_runs = 0

    def sample(first: bool) -> dict:
        if first:
            return {p.name: p.default for p in ps}
        out = {}
        if method == "random":
            for p in cont:
                out[p.name] = _from_u(p, rng.uniform())
        else:
            u = rng.normal(mu, sd)
            for p, ui in zip(cont, u):
                out[p.name] = _from_u(p, ui)
        for p in cat:
            ch = p.choices if p.kind == "choice" else [False, True]
            pr = probs[p.name] if method == "cem" else np.full(len(ch), 1.0 / len(ch))
            out[p.name] = ch[int(rng.choice(len(ch), p=pr))]
        return out

    def evaluate(cands: list[dict], gen: int) -> None:
        nonlocal n_runs
        i0 = len(candidates)
        jl = []
        for j, c in enumerate(cands):
            for s in tuned:
                jl.append((s, "tuned", c, base / f"cand{i0 + j:03d}" / f"seed{s}", False))
        res = run_many(quiet, jl, n_jobs=jobs, nice=nice, log=log)
        n_runs += len(res)
        for j, c in enumerate(cands):
            rr = [r for r in res if Path(r.get("out", "")).parent.name == f"cand{i0 + j:03d}"]
            sc = float(np.mean([r.get("score", 0.0) for r in rr])) if rr else 0.0
            ns = sum(1 for r in rr if r.get("success"))
            candidates.append({"params": c, "score": sc, "n_success": ns, "success": f"{ns} / {len(rr)}", "gen": gen,
                               "per_seed": {r["seed"]: {"success": r.get("success"), "score": round(r.get("score", 0), 2)} for r in rr}})
            log(f"[search] cand {i0 + j} gen {gen} {json.dumps(c, default=_js)}: score {sc:.1f} success {ns}/{len(rr)}")

    if method == "random":
        evaluate([sample(i == 0) for i in range(budget)], 0)
    elif method == "cem":
        n_gen = max(1, math.ceil(budget / pop))
        left = budget
        for g in range(n_gen):
            k = min(pop, left)
            left -= k
            evaluate([sample(g == 0 and i == 0) for i in range(k)], g)
            # elitist: the elites are the best candidates found so far (any generation): with 4-8 candidates per
            # generation, the current generation alone is too few samples to move the mean reliably
            ne = max(2, int(math.ceil(elite_frac * k)))
            el = sorted(candidates, key=lambda c: (-c["score"], -c["n_success"]))[:ne]
            if cont:
                U = np.array([[_to_u(p, c["params"][p.name]) for p in cont] for c in el])
                mu = 0.7 * U.mean(0) + 0.3 * mu
                sd = np.maximum(0.05, 0.7 * (U.std(0) if len(el) > 1 else sd * 0.6) + 0.3 * sd)
            for p in cat:
                ch = p.choices if p.kind == "choice" else [False, True]
                cnt = np.array([sum(1 for c in el if c["params"][p.name] == v) for v in ch], float)
                probs[p.name] = 0.7 * (cnt + 0.1) / (cnt + 0.1).sum() + 0.3 * probs[p.name]
    else:
        raise ValueError("method: cem | random")
    best_i = max(range(len(candidates)), key=lambda i: (candidates[i]["score"], candidates[i]["n_success"], -i))
    best = candidates[best_i]
    default = candidates[0]
    rep = {"spec": spec.name, "tag": tag, "method": method, "budget": budget, "pop": pop, "seed": seed,
           "searched": [{"name": p.name, **p.describe()} for p in ps], "objective": spec.objective or {"terms": [{"success": 100}]},
           "tuned_seeds": tuned, "held_out_seeds": held, "candidates": candidates,
           "default": {"params": default["params"], "tuned_score": default["score"], "tuned_success": default["success"]},
           "best": {"index": best_i, "params": best["params"], "tuned_score": best["score"], "tuned_success": best["success"]}}
    if held:
        for key, c in (("default", default), ("best", best)):
            if key == "best" and best_i == 0:
                rep["best"]["held_out"] = rep["default"]["held_out"]
                continue
            jl = [(s, "held_out", c["params"], base / f"{key}_heldout" / f"seed{s}", s == held[0]) for s in held]
            res = run_many(spec, jl, n_jobs=jobs, nice=nice, log=log)
            n_runs += len(res)
            ns = sum(1 for r in res if r.get("success"))
            rep[key]["held_out"] = {"success": f"{ns} / {len(res)}", "n_success": ns,
                                    "score": float(np.mean([r.get("score", 0.0) for r in res])),
                                    "per_seed": {r["seed"]: {"success": r.get("success"), "score": round(r.get("score", 0), 2),
                                                             "failed": [k for k, v in (r.get("criteria") or {}).items() if not v]}
                                                 for r in res}}
    rep["n_runs"] = n_runs
    rep["wall_s"] = round(time.perf_counter() - t0, 1)
    (base / "search.json").write_text(json.dumps(rep, indent=1, default=_js))
    write_search_report(spec, rep, base)
    log(f"[search] {spec.name}/{tag}: best {json.dumps(best['params'], default=_js)} tuned {best['success']} "
        f"held-out {(rep['best'].get('held_out') or {}).get('success')} (default: tuned {default['success']}, "
        f"held-out {(rep['default'].get('held_out') or {}).get('success')}) -> {base}")
    return rep
