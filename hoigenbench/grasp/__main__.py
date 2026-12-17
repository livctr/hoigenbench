"""Grasp bench CLI (also `hgb grasptest ...`; docs/PRIMITIVES.md section F).

    hgb grasptest --object water_glass --family legacy --side R --seeds 1-8            # = `run`
    hgb grasptest run --object water_glass,mug --family auto --side R,L --seeds 1-4,101-104 --run dev1 --jobs 3
    hgb grasptest matrix --run matrix_v1 [--objects all] [--families all] [--tuned 1-4] [--held-out 101-104] [--resume]
    hgb grasptest report matrix_v1                                                     # rebuild matrix.json / .md
    hgb grasptest followup --source matrix_v1 --run matrix_v2 [--budget 600]           # go/no-go: 10 / 4 held-out seeds
    hgb grasptest replay --run matrix_v1 --object soda_can_12oz --family power --side R --seeds 1   # replay bundle
    hgb grasptest confirm --run matrix_v3 --seeds 121-130    # fresh held-out block for the cells that pass on 101-120
    hgb grasptest smoke --family power                       # fixed 12-trial set on tuning seeds: NOT go/no-go evidence
    hgb grasptest list [--intent pour]                                                 # catalog x applicable() scores
    hgb grasptest check                                                                # catalog + family contract checks

Support friction (object-on-table, the per-table switch) is ON by default since 2026-11-14 ~19:40 (bench.SUPPORT_FRICTION);
`--physics support_friction=0` runs the old mu-1.0 bench. A resumed run refuses to mix the two settings.

Results: results/grasp/bench/<run>/<object>/<family>/<side>/seed<k>/trial.json (+ matrix.json, matrix.md per run).
Seeds 1-8 are for tuning, 101-120 held out. At most 3 processes (--jobs), niced, single-threaded BLAS.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def _sets(items):
    out = {}
    for s in items or []:
        k, _, v = s.partition("=")
        try:
            out[k] = json.loads(v)
        except Exception:                                   # noqa: BLE001
            out[k] = v
    return out


def _objects(spec: str | None, catalog: str | None, benchable_only=True) -> list[dict]:
    from . import api
    objs = api.catalog_objects(catalog, benchable_only=benchable_only)
    if not spec or spec == "all":
        return objs
    names = [s.strip() for s in spec.split(",") if s.strip()]
    by = {o["name"]: o for o in api.catalog_objects(catalog)}
    missing = [n for n in names if n not in by]
    if missing:
        raise SystemExit(f"not in the catalog: {missing}")
    return [by[n] for n in names]


def _families(spec: str | None, obj: dict, intent: str) -> list[str]:
    from . import select
    if spec in (None, "", "all"):
        return [f for f, _ in select.rank(obj, intent)]
    if spec == "auto":
        c = select.choose(obj, intent)
        return [c] if c else []
    return [s.strip() for s in spec.split(",") if s.strip()]


def _renice():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    try:
        os.nice(10)
    except OSError:
        pass


def bench_intent(o: dict) -> str:
    """The intent the bench tests an object with: a fixture part is actuated (before, the matrix asked
    lift-hold-place of fixtures too, so a family that only claims 'actuate', e.g. handle on door_lever, was skipped)."""
    return "actuate" if o.get("kind") == "fixture_part" else "lift-hold-place"


def _requested_sf(physics: dict | None) -> bool:
    from . import bench
    return bench.split_support_friction(physics)[1]


def guard_conditions(root, physics: dict | None, resume: bool) -> None:
    """A resumed run must not mix bench conditions: refuse when existing trials of the run were made with the other
    support-friction setting (trials from before the switch count as off: the bench had mu 1.0 then)."""
    from pathlib import Path
    from .report import support_friction_of
    root = Path(root)
    if not resume or not root.exists():
        return
    want = _requested_sf(physics)
    for p in root.rglob("trial.json"):
        if "replays" in p.relative_to(root).parts:
            continue
        try:
            r = json.loads(p.read_text())
        except Exception:                                   # noqa: BLE001
            continue
        have = bool(support_friction_of(r))
        if have != want:
            raise SystemExit(f"[grasp] {root.name} already holds trials with support friction "
                             f"{'on' if have else 'off (mu 1.0)'} ({p.parent}); this command would add trials with it "
                             f"{'on' if want else 'off'}. Pass --physics support_friction={int(have)} to continue the "
                             "run as it was, or use a new --run.")


def cmd_run(a) -> int:
    from . import bench, report
    _renice()
    objs = _objects(a.object, a.catalog, benchable_only=False)
    seeds = bench.parse_seeds(a.seeds)
    sides = [s.strip() for s in a.side.split(",")]
    tune = _sets(a.tune)
    jobs = []
    for o in objs:
        for f in _families(a.family, o, a.intent):
            for s in sides:
                for k in seeds:
                    jobs.append((o, f, s, k, tune or None))
    run = a.run or time.strftime("dev_%m%d_%H%M%S")
    print(f"[grasp] {len(jobs)} trials -> {bench.RESULTS / run} ({min(a.jobs, bench.MAX_JOBS)} processes)")
    guard_conditions(bench.RESULTS / run, _sets(a.physics) or None, a.resume)
    t0 = time.time()
    jobs = _shard(jobs, a.shard)
    res = bench.run_trials(jobs, run, n_jobs=a.jobs, build=a.build, keyframes=a.keyframes, replay=a.replay,
                           keep_log=a.keep_log, mode="grasp_only" if a.grasp_only else "protocol",
                           skip_done=a.resume, variant=a.variant, physics=_sets(a.physics) or None,
                           posture=a.posture, counter_h=a.counter_h,
                           standing_kw=json.loads(a.standing_kw) if a.standing_kw else None)
    report.write_report(bench.RESULTS / run)
    k = sum(1 for r in res if r.get("success"))
    print(f"[grasp] done: {k}/{len(res)} success, {sum(1 for r in res if r.get('held'))}/{len(res)} held; "
          f"{time.time() - t0:.0f} s -> {bench.RESULTS / run / 'matrix.md'}")
    return 0


def cmd_matrix(a) -> int:
    from . import bench, report, select
    _renice()
    objs = _objects(a.objects, a.catalog)
    seeds = bench.parse_seeds(a.tuned) + bench.parse_seeds(a.held_out)
    sides = [s.strip() for s in a.sides.split(",")]
    fam_filter = None if a.families in (None, "all") else [s.strip() for s in a.families.split(",")]
    served = tasks_served()
    if a.rank_by_tasks:          # the objects that serve the most of the 100 tasks first (the catalog's coverage.json)
        objs = sorted(objs, key=lambda o: (-served.get(o["name"], 0), o["name"]))
    prior = None
    for pr in a.prior or []:            # the first run that measured a cell decides it; a decline in any run counts
        for k, v in prior_cells(bench.RESULTS / pr).items():
            prior = prior if prior is not None else {}
            if k not in prior or (v.get("declined") and "n" not in prior[k]):
                prior[k] = v
    held = bench.parse_seeds(a.held_out)
    tuned_seeds = bench.parse_seeds(a.tuned)
    jobs, plan, var_jobs = [], [], []
    for o in objs:
        it = a.intent or bench_intent(o)
        fams = [f for f, _ in select.rank(o, it, families=fam_filter)]
        plan.append({"object": o["name"], "families": fams, "tasks": served.get(o["name"], 0)})
        for f in fams:
            for s in sides:
                # --prior: a cell the prior run measured on >= lo_n held-out seeds with no success and no hold gets only
                # the first lo_n held-out seeds (a 0/4 must not hide a 20 % method; more seeds would be spent on
                # nothing); every other cell (promising, or new) gets them all
                pc = (prior or {}).get((o["name"], f, s))
                if pc is not None and pc.get("declined"):
                    plan[-1].setdefault("declined_in_prior", []).append(f"{f} {s}")
                    continue                            # the family declined this cell in the prior run
                dead = pc is not None and pc["n"] >= a.lo_n and not pc["success"] and not pc["held"]
                cell_seeds = tuned_seeds + (held[:a.lo_n] if dead else held)
                for k in cell_seeds:
                    jobs.append((o, f, s, k))
                if o.get("kind", "free") == "free" and isinstance(o.get("mass_range"), (list, tuple)) and not dead:
                    for v in [x for x in (a.variants or "").split(",") if x]:
                        for k in bench.parse_seeds(a.variant_seeds):
                            var_jobs.append((o, f, s, k, None, v))
    jobs += var_jobs                 # mass_range ends after every nominal cell (a budget cuts them first)
    run = a.run
    root = bench.RESULTS / run
    cut = []
    if a.budget and len(jobs) > a.budget:
        jobs, cut = jobs[:a.budget], jobs[a.budget:]
    print(f"[grasp] matrix {run}: {len(objs)} objects, {len(jobs)} trials ({min(a.jobs, bench.MAX_JOBS)} processes)"
          + (f"; {len(cut)} cut by the budget {a.budget}" if cut else ""))
    if a.dry_run:
        for p in plan:
            print(f"  {p['object']} (tasks {p['tasks']}): {p['families']}")
        return 0
    guard_conditions(root, _sets(a.physics) or None, a.resume)
    root.mkdir(parents=True, exist_ok=True)
    plan_name = "plan.json" if a.posture == "seated" else f"plan_{a.posture}.json"   # standing rows share the run
    (root / plan_name).write_text(json.dumps({"objects": plan, "seeds": seeds, "sides": sides,
                                                "posture": a.posture, "counter_h": a.counter_h,
                                                "standing_kw": a.standing_kw,
                                                "variants": a.variants, "variant_seeds": a.variant_seeds,
                                                "physics": _sets(a.physics) or None,
                                                "support_friction": _requested_sf(_sets(a.physics) or None),
                                                "n_trials": len(jobs), "n_cut": len(cut),
                                                "cut": [[j[0]["name"], j[1], j[2], j[3]] + ([j[5]] if len(j) > 5 else [])
                                                        for j in cut],
                                                "date": time.strftime("%Y-%m-%d %H:%M"),
                                                "command": " ".join(sys.argv)}, indent=1))
    t0 = time.time()
    jobs = _shard(jobs, a.shard)
    extra = {}
    if a.posture != "seated":
        extra = {"posture": a.posture, "counter_h": a.counter_h,
                 "standing_kw": json.loads(a.standing_kw) if a.standing_kw else None}
    res = bench.run_trials(jobs, run, n_jobs=a.jobs, build=a.build, skip_done=a.resume,
                           physics=_sets(a.physics) or None, **extra)
    report.write_report(root, merge=[bench.RESULTS / m for m in (a.merge or [])])
    print(f"[grasp] matrix {run}: {sum(1 for r in res if r.get('success'))}/{len(res)} success; "
          f"{time.time() - t0:.0f} s -> {root}/matrix.md")
    return 0


def prior_cells(run_dir) -> dict:
    """{(object, family, side): {n, success, held}} over the held-out seeds of a run's matrix.json (nominal objects;
    family labels folded back to the family: a version-split report pools here, for PLANNING only)."""
    M = json.loads((run_dir / "matrix.json").read_text())
    labels = M.get("family_labels") or {}
    out: dict = {}
    for o, f, side, _why in M.get("not_applicable") or []:       # the family declined the cell (e.g. one hand only)
        out[(o, (labels.get(f) or {}).get("family") or str(f).split("@")[0], side)] = {"declined": True}
    for o, d1 in M["cells"].items():
        if "@" in o:
            continue
        for lab, d2 in d1.items():
            f = (labels.get(lab) or {}).get("family") or lab.split("@")[0]
            for side, d3 in d2.items():
                ho = d3.get("held_out") or {}
                c = out.setdefault((o, f, side), {"n": 0, "success": 0, "held": 0})
                c.pop("declined", None)                 # measured in this run: not a declined cell
                for k in ("n", "success", "held"):
                    c[k] = c.get(k, 0) + int(ho.get(k) or 0)
    return out


def cmd_replay(a) -> int:
    """Re-run trials of a run with the primitives-only replay recorder (deterministic for the same library and family
    code: trial.json records both shas; a mismatch is reported). Bundles: results/grasp/bench/<run>/replays/bench/
    (index.json one level up), each checked by check_no_mesh."""
    from . import bench
    _renice()
    root = bench.RESULTS / a.run
    seeds = bench.parse_seeds(a.seeds)
    out_root = root / "replays" / "bench"
    for s in [x.strip() for x in a.side.split(",")]:
        for k in seeds:
            tdir = root / a.object / a.family / s / f"seed{k}"
            old = json.loads((tdir / "trial.json").read_text()) if (tdir / "trial.json").exists() else None
            tmp = root / "replays" / "_runs" / f"{a.object}_{a.family}_{s}_s{k}"
            r = bench.run_trial(old["object"] if old else a.object, a.family, s, k, tmp, replay=True,
                                replay_dir=out_root, tune=(old or {}).get("tune"), variant=(old or {}).get("variant"))
            same = None
            if old:
                same = (old.get("stage_reached") == r.get("stage_reached") and
                        (old.get("library") or {}).get("sha") == (r.get("library") or {}).get("sha") and
                        (old.get("family_version") or {}).get("sha") == (r.get("family_version") or {}).get("sha"))
            print(f"[grasp] replay {a.object} {a.family} {s} s{k}: stage {r.get('stage_reached')} "
                  f"(original {old.get('stage_reached') if old else '-'}, same code+outcome {same}) -> "
                  f"{(r.get('replay') or {}).get('dir')} check_no_mesh ok {(r.get('replay') or {}).get('ok')}")
    return 0


def _shard(jobs: list, shard: str | None) -> list:
    """'k/n' -> every n-th job starting at k (0-based): n single-process commands split one job list without
    overlap."""
    if not shard:
        return jobs
    k, n = (int(x) for x in shard.split("/"))
    return [j for i, j in enumerate(jobs) if i % n == k]


def tasks_served() -> dict:
    """{catalog object: number of the 100 tasks whose grasp objects include it} (results/grasp/catalog/
    coverage.json; {} if absent)."""
    from . import bench
    p = bench.REPO / "results" / "grasp" / "catalog" / "coverage.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    out: dict = {}
    for t in (d.get("tasks") or {}).values():
        for o in t.get("grasp_objects") or []:
            out[o] = out.get(o, 0) + 1
    return out


def followup_jobs(prev: dict, hi_seeds: list, lo_seeds: list, include_legacy: bool = False) -> list[dict]:
    """The go/no-go follow-up of a preview matrix (2026-11-14): every (object[@variant], family, side)
    cell of `prev` (matrix.json) with ANY success or any "held after the shake" gets the `hi_seeds` (>= 10 held-out),
    every other cell the `lo_seeds` (4 held-out: a 0/4 must not hide a 20 % method). Ranked: promising cells first, then
    by the number of tasks the object serves (the catalog's coverage.json)."""
    served = tasks_served()
    rows = []
    for o, d1 in prev["cells"].items():
        name, _, variant = o.partition("@")
        for f, d2 in d1.items():
            if f == "legacy" and not include_legacy:
                continue
            for side, d3 in d2.items():
                any_ok = any((st or {}).get("success") or (st or {}).get("held") for st in d3.values())
                rows.append({"object": name, "variant": variant or None, "family": f, "side": side,
                             "promising": bool(any_ok), "tasks": served.get(name, 0),
                             "seeds": list(hi_seeds if any_ok else lo_seeds)})
    rows.sort(key=lambda r: (not r["promising"], -r["tasks"], r["variant"] is not None, r["object"], r["family"], r["side"]))
    return rows


def cmd_followup(a) -> int:
    from . import api, bench, report
    _renice()
    prev = json.loads((bench.RESULTS / a.source / "matrix.json").read_text())
    rows = followup_jobs(prev, bench.parse_seeds(a.hi_seeds), bench.parse_seeds(a.lo_seeds), a.include_legacy)
    for r in rows:                      # a family label of a version-split report (family@sha...) -> the family
        r["family"] = ((prev.get("family_labels") or {}).get(r["family"]) or {}).get("family") or r["family"].split("@")[0]
    uniq, seen = [], set()
    for r in rows:
        k = (r["object"], r["variant"], r["family"], r["side"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    rows = uniq
    by = {o["name"]: o for o in api.catalog_objects(a.catalog)}
    # cells whose family no longer applies to the object (its current applicable() = 0, e.g. power v1.3's honest
    # applicable) are not run; listed in plan.json as dropped
    mods, dropped = {}, []
    for r in list(rows):
        f = r["family"]
        mods.setdefault(f, api.load_family(f))
        o = by.get(r["object"])
        try:
            ok = o is not None and float(mods[f].applicable(o, bench_intent(o))) > 0
        except Exception:                                   # noqa: BLE001
            ok = True
        if not ok:
            dropped.append(r)
            rows.remove(r)
    total, kept, cut = 0, [], []
    for r in rows:
        n = len(r["seeds"])
        if a.budget and total + n > a.budget:
            cut.append(r)
            continue
        total += n
        kept.append(r)
    root = bench.RESULTS / a.run
    print(f"[grasp] follow-up {a.run} from {a.source}: {len(kept)} cells / {total} trials kept "
          f"({sum(1 for r in kept if r['promising'])} promising x {len(bench.parse_seeds(a.hi_seeds))} seeds), "
          f"{len(cut)} cells cut by the budget {a.budget}")
    plan = {"source": a.source, "hi_seeds": a.hi_seeds, "lo_seeds": a.lo_seeds, "budget": a.budget,
            "kept": kept, "cut": cut, "dropped_not_applicable": dropped, "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv),
            "rule": "cells with any success or held-after-shake in the source get the hi seeds, the rest the lo "
                    "seeds; ranked promising first, then by the number of tasks the object serves (coverage.json)"}
    if a.dry_run:
        for r in kept[:40]:
            print(f"  {r['object']}{'@' + r['variant'] if r['variant'] else ''} {r['family']} {r['side']} "
                  f"tasks {r['tasks']} {'PROMISING' if r['promising'] else ''} seeds {len(r['seeds'])}")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    if a.part == "cut":
        # the cells this budgeted follow-up cuts (the plan recomputed as above), e.g. on processes freed later; no
        # overlap with the kept cells, so it can run next to the first worker
        todo = cut
        (root / "plan_cut.json").write_text(json.dumps({"from_plan": "plan.json", "cells": todo,
                                                        "date": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    else:
        (root / "plan.json").write_text(json.dumps(plan, indent=1))
        todo = kept
    jobs = [(by[r["object"]], r["family"], r["side"], k, None, r["variant"]) for r in todo if r["object"] in by
            for k in r["seeds"]]
    jobs = _shard(jobs, a.shard)
    guard_conditions(root, _sets(a.physics) or None, a.resume)
    res = bench.run_trials(jobs, a.run, n_jobs=a.jobs, skip_done=a.resume, physics=_sets(a.physics) or None)
    report.write_report(root, merge=[bench.RESULTS / m for m in (a.merge or [])], note=a.note)
    print(f"[grasp] follow-up {a.run}: {sum(1 for r in res if r.get('success'))}/{len(res)} success -> {root}/matrix.md")
    return 0


def confirm_cells(M: dict, gate_tuned: float = 0.8, gate_untuned: float = 0.6, min_n: int = 8) -> list[dict]:
    """Cells of a report (nominal objects; CURRENT family code only) that pass on the held-out block: success rate >=
    the GR gate of their group (tuned-on objects 80 %, others 60 %) over >= min_n held-out trials. These get the fresh
    block: a rate selected on seeds 101-110 is optimistic (winner's curse); the fresh seeds re-measure it."""
    out = []
    labels = M.get("family_labels") or {}
    served = tasks_served()
    for o, d1 in M["cells"].items():
        if "@" in o:
            continue
        for lab, d2 in d1.items():
            info = labels.get(lab) or {"family": lab.split("@")[0], "current": True}
            if info.get("current") is False or info["family"] == "legacy":
                continue
            tuned = o in (M.get("tuned_on") or {}).get(lab, [])
            for side, d3 in d2.items():
                ho = d3.get("held_out") or {}
                n, k = int(ho.get("n") or 0), int(ho.get("success") or 0)
                thr = gate_tuned if tuned else gate_untuned
                if n >= min_n and k / n >= thr - 1e-12:
                    out.append({"object": o, "family": info["family"], "label": lab, "side": side, "k": k, "n": n,
                                "tuned_on": tuned, "tasks": served.get(o, 0)})
    out.sort(key=lambda r: (-r["tasks"], r["object"], r["family"], r["side"]))
    return out


def cmd_confirm(a) -> int:
    """Fresh held-out seeds (default 121-130, split 'fresh') for every cell of the run that passes on 101-120."""
    from . import api, bench, report
    _renice()
    root = bench.RESULTS / a.run
    M = report.write_report(root, merge=[bench.RESULTS / m for m in (a.merge or [])])
    cells = confirm_cells(M, min_n=a.min_n)
    seeds = bench.parse_seeds(a.seeds)
    if any(api.split_of(k) not in ("fresh",) for k in seeds):
        raise SystemExit("confirm seeds must come from the fresh block 121-140 (api.FRESH_SEEDS)")
    by = {o["name"]: o for o in api.catalog_objects(a.catalog)}
    jobs = [(by[c["object"]], c["family"], c["side"], k) for c in cells if c["object"] in by for k in seeds]
    print(f"[grasp] confirm {a.run}: {len(cells)} cells pass on the held-out block -> {len(jobs)} fresh trials")
    for c in cells:
        print(f"  {c['object']} {c['label']} {c['side']} {c['k']}/{c['n']} (tasks {c['tasks']}"
              f"{', tuned-on' if c['tuned_on'] else ''})")
    if a.dry_run:
        return 0
    (root / "plan_confirm.json").write_text(json.dumps({"cells": cells, "seeds": seeds, "physics": _sets(a.physics) or None,
                                                        "date": time.strftime("%Y-%m-%d %H:%M"),
                                                        "command": " ".join(sys.argv)}, indent=1))
    guard_conditions(root, _sets(a.physics) or None, True)
    jobs = _shard(jobs, a.shard)
    res = bench.run_trials(jobs, a.run, n_jobs=a.jobs, skip_done=True, physics=_sets(a.physics) or None)
    report.write_report(root, merge=[bench.RESULTS / m for m in (a.merge or [])])
    print(f"[grasp] confirm {a.run}: {sum(1 for r in res if r.get('success'))}/{len(res)} success -> {root}/matrix.md")
    return 0


def cmd_smoke(a) -> int:
    from . import bench, report, smoke
    _renice()
    jobs = smoke.smoke_jobs(a.family, [x.strip() for x in a.objects.split(",")] if a.objects else None)
    run = smoke.smoke_run_name(a.family, custom=bool(a.objects))
    root = bench.RESULTS / run
    print(f"[grasp] SMOKE {a.family}: {len(jobs)} trials on tuning seeds -> {root} (NOT go/no-go evidence)")
    if a.dry_run:
        for j in jobs:
            print("  ", j)
        return 0
    phys = _sets(a.physics) or None
    guard_conditions(root, phys, True)
    res = bench.run_trials(_shard(jobs, a.shard), run, n_jobs=a.jobs, skip_done=not a.rerun, physics=phys,
                           purpose="smoke")
    report.write_report(root)
    print(f"[grasp] SMOKE {a.family}: {sum(1 for r in res if r.get('success'))}/{len(res)} full protocol, "
          f"{sum(1 for r in res if r.get('held'))}/{len(res)} held (tuning seeds; not evidence) -> {root}/matrix.md")
    for line in smoke.diff_previous(root.parent, root):
        print("[grasp] " + line)
    return 0


def cmd_report(a) -> int:
    from . import bench, report
    M = report.write_report(bench.RESULTS / a.run, merge=[bench.RESULTS / m for m in (a.merge or [])], note=a.note)
    print((bench.RESULTS / a.run / "matrix.md").read_text() if a.print else f"{M['n_trials']} trials -> "
          f"{bench.RESULTS / a.run}/matrix.md")
    return 0


def cmd_list(a) -> int:
    from . import api, select
    rows = select.coverage(api.catalog_objects(a.catalog), intent=a.intent)
    for r in rows:
        print(f"{r['object']:28s} {r['kind']:13s} bench={str(r['benchable'])[0]} family={str(r['catalog_family']):9s} "
              f"rank={r['ranking']}")
    print(f"{len(rows)} objects, {sum(1 for r in rows if r['benchable'])} benchable, "
          f"{sum(1 for r in rows if r['ranking'])} with a family that applies")
    return 0


def cmd_check(a) -> int:
    from . import api
    bad = 0
    cat = api.load_catalog(a.catalog)
    for o in cat["objects"]:
        errs = api.validate_entry(o)
        if errs:
            bad += 1
            print(f"catalog {o.get('name')} ({o.get('_source', 'catalog.yaml')}): {errs}")
    for c in cat.get("catalog_d_conflicts") or []:
        bad += 1
        print(f"catalog.d conflict: {c}")
    n_d = sum(1 for o in cat["objects"] if o.get("_source"))
    print(f"catalog: {len(cat['objects'])} entries ({n_d} from catalog.d), {bad} problems")
    for n, m in api.available_families().items():
        if isinstance(m, str):
            print(f"family {n}: import error {m}")
            bad += 1
            continue
        errs = api.check_family(m)
        print(f"family {n}: {api.family_version(m)} {'OK' if not errs else errs}")
        bad += bool(errs)
    return 1 if bad else 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        if argv and argv[0] in ("-h", "--help"):
            pass
        else:
            argv = ["run"] + argv
    p = argparse.ArgumentParser(prog="hgb grasptest", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--catalog", default=None, help="catalog file (default hoigenbench/grasp/catalog.yaml)")
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("run", parents=[common], help="trials: objects x families x sides x seeds")
    s.add_argument("--object", required=True, help="catalog name(s), comma-separated, or 'all'")
    s.add_argument("--family", default="auto", help="family name(s), 'auto' (select.choose) or 'all' (applicable > 0)")
    s.add_argument("--side", default="R", help="R, L or R,L")
    s.add_argument("--seeds", default="1-8", help="'1-8', '101-120', '1,2,101', 'tuned', 'held_out', 'all'")
    s.add_argument("--intent", default="lift-hold-place")
    s.add_argument("--run", default=None, help="the run's folder name under the bench's results folder")
    s.add_argument("--jobs", type=int, default=3)
    s.add_argument("--tune", action="append", default=[], metavar="KEY=JSON", help="family TUNE overrides")
    s.add_argument("--build", default="auto", choices=["auto", "catalog", "native"])
    s.add_argument("--keyframes", action="store_true")
    s.add_argument("--replay", action="store_true", help="primitives-only replay bundle per trial (check_no_mesh)")
    s.add_argument("--keep-log", action="store_true")
    s.add_argument("--grasp-only", action="store_true", help="the family's grasp alone (no lift / protocol)")
    s.add_argument("--resume", action="store_true", help="skip trials whose trial.json exists")
    s.add_argument("--physics", action="append", default=[], metavar="KEY=JSON",
                   help="declared MuJoCo <option> override for the bench scene (e.g. ccd_tolerance=1e-10); recorded; "
                        "OFF by default")
    s.add_argument("--posture", default="seated", choices=["seated", "standing"],
                   help="standing = the standing body at a counter (validation/standing_tasks.py)")
    s.add_argument("--counter-h", type=float, default=None, help="counter height (m) for --posture standing (0.90)")
    s.add_argument("--variant", default=None, choices=["mass_lo", "mass_hi"],
                   help="the catalog's mass_range end (a declared heavier / lighter object of the class; primitives)")
    s.add_argument("--standing-kw", default=None, metavar="JSON",
                   help='skills.standing.adapt_plan keywords for --posture standing, e.g. \'{"reach": {"guard": true}}\'')
    s.add_argument("--shard", default=None, help="k/n: run only every n-th job from k (split across slot-held commands)")
    s.set_defaults(fn=cmd_run)
    s = sp.add_parser("matrix", parents=[common], help="every benchable catalog object x every family with applicable() > 0")
    s.add_argument("--run", required=True)
    s.add_argument("--objects", default="all")
    s.add_argument("--families", default="all")
    s.add_argument("--sides", default="R,L")
    s.add_argument("--tuned", default="1-4")
    s.add_argument("--held-out", default="101-104")
    s.add_argument("--intent", default=None)
    s.add_argument("--jobs", type=int, default=3)
    s.add_argument("--build", default="auto", choices=["auto", "catalog", "native"])
    s.add_argument("--resume", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--merge", action="append", default=[], help="another run whose trials join the report")
    s.add_argument("--variants", default="mass_lo,mass_hi",
                   help="mass_range ends run for free objects with a mass_range (light + heavy); '' = none")
    s.add_argument("--variant-seeds", default="101", help="seeds for the variants (default: held-out 101)")
    s.add_argument("--physics", action="append", default=[], metavar="KEY=JSON", help="declared bench <option> override (OFF)")
    s.add_argument("--shard", default=None, help="k/n: run only every n-th job from k (split across slot-held commands)")
    s.add_argument("--rank-by-tasks", action="store_true",
                   help="order the objects by the number of the 100 tasks they serve (coverage.json), most first")
    s.add_argument("--budget", type=int, default=0, help="max trials (0 = all) after ranking; the rest listed as cut")
    s.add_argument("--prior", action="append", default=[],
                   help="an earlier run (repeatable, first wins): its dead cells (held-out, no success, no hold) get only "
                        "the first --lo-n held-out seeds and no mass variants; cells its family declined are skipped")
    s.add_argument("--lo-n", type=int, default=4)
    s.add_argument("--posture", default="seated", choices=["seated", "standing"],
                   help="standing rows (the counter scene; folders <object>+standing, plan_standing.json) in the same run")
    s.add_argument("--counter-h", type=float, default=None)
    s.add_argument("--standing-kw", default=None, metavar="JSON")
    s.set_defaults(fn=cmd_matrix)
    s = sp.add_parser("replay", parents=[common], help="re-run trials of a run with the primitives-only replay recorder")
    s.add_argument("--run", required=True)
    s.add_argument("--object", required=True)
    s.add_argument("--family", required=True)
    s.add_argument("--side", default="R")
    s.add_argument("--seeds", default="1")
    s.set_defaults(fn=cmd_replay)
    s = sp.add_parser("followup", parents=[common], help="go/no-go follow-up of a preview matrix (more held-out seeds)")
    s.add_argument("--source", required=True, help="the preview run (its matrix.json)")
    s.add_argument("--run", required=True)
    s.add_argument("--hi-seeds", default="101-110", help="seeds for cells with any success / held in the source")
    s.add_argument("--lo-seeds", default="101-104", help="seeds for the other cells")
    s.add_argument("--budget", type=int, default=0, help="max trials (0 = all); cells beyond it are cut (listed)")
    s.add_argument("--include-legacy", action="store_true")
    s.add_argument("--shard", default=None, help="k/n: run only every n-th job from k (split across slot-held commands)")
    s.add_argument("--part", default="kept", choices=["kept", "cut"],
                   help="cut = run the cells an earlier budgeted follow-up of this run cut (from its plan.json)")
    s.add_argument("--merge", action="append", default=[])
    s.add_argument("--note", default=None)
    s.add_argument("--jobs", type=int, default=3)
    s.add_argument("--resume", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--physics", action="append", default=[], metavar="KEY=JSON",
                   help="declared bench override (support_friction=0: the old mu-1.0 bench)")
    s.set_defaults(fn=cmd_followup)
    s = sp.add_parser("confirm", parents=[common], help="fresh held-out seeds (121-140) for the cells that pass on 101-120")
    s.add_argument("--run", required=True)
    s.add_argument("--seeds", default="121-130")
    s.add_argument("--min-n", type=int, default=8, help="held-out trials a cell needs before it can pass")
    s.add_argument("--merge", action="append", default=[])
    s.add_argument("--jobs", type=int, default=3)
    s.add_argument("--shard", default=None)
    s.add_argument("--physics", action="append", default=[], metavar="KEY=JSON")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_confirm)
    s = sp.add_parser("smoke", parents=[common], help="a family's fixed smoke set (tuning seeds; NOT go/no-go evidence)")
    s.add_argument("--family", required=True)
    s.add_argument("--objects", default=None, help="override the set's objects (comma-separated)")
    s.add_argument("--jobs", type=int, default=1, help="processes; or use --shard")
    s.add_argument("--shard", default=None)
    s.add_argument("--rerun", action="store_true", help="re-run trials that exist for this code version")
    s.add_argument("--physics", action="append", default=[], metavar="KEY=JSON")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_smoke)
    s = sp.add_parser("report", parents=[common], help="rebuild matrix.json / matrix.md of a run")
    s.add_argument("run")
    s.add_argument("--print", action="store_true")
    s.add_argument("--merge", action="append", default=[], help="another run whose trials join the report")
    s.add_argument("--note", default=None, help="a bold note at the top of matrix.md (kept in <run>/note.txt)")
    s.set_defaults(fn=cmd_report)
    s = sp.add_parser("list", parents=[common], help="catalog objects with the families' applicable() scores")
    s.add_argument("--intent", default=None)
    s.set_defaults(fn=cmd_list)
    s = sp.add_parser("check", parents=[common], help="validate the catalog entries and the family modules")
    s.set_defaults(fn=cmd_check)
    a = p.parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
