"""The grasp bench's SMOKE test: a fixed, small trial set per family that a family's maintainer runs before
promoting a version, to see that the family still runs end to end on the bench and to diff it against the previous
smoke run of the family.

    hgb grasptest smoke --family power                 # 12 trials (3 objects x R, L x tuning seeds 1-2), one process
    nice -n 10 .venv/bin/hgb grasptest smoke --family power --shard 0/2   # (and 1/2): two processes

It is NOT go/no-go evidence, by construction:
* TUNING seeds only (1-2, or 1-4 for a one-hand family): never the held-out 101-120 or the fresh 121-140 blocks;
* every trial carries `purpose: "smoke"`; report.write_report drops smoke trials from any non-smoke report and refuses
  to merge a smoke run into an evidence run (or the reverse), and a smoke report computes no go / no-go table;
* results go to results/grasp/bench/_smoke/<family>/v<VERSION>_<sha8>/ (one folder per code version), with the smoke
  banner on top of its matrix.md.
The objects are ones the family reached the hold on in matrix_v2 (2026-11-14) plus, where possible, one it did not
tune on, so a broken change shows; a smoke pass says nothing about held-out rates.
"""
from __future__ import annotations

import json
from pathlib import Path

# family -> ([catalog objects], [sides], [tuning seeds]); 12 trials each (a one-hand family gets 4 seeds, the two
# fixtures 3)
SMOKE_SET: dict[str, tuple[list[str], list[str], list[int]]] = {
    "power": (["water_bottle_500ml", "soda_can_12oz", "jam_jar_halfpint"], ["R", "L"], [1, 2]),
    "precision": (["dosing_cup", "screw_cap_28mm", "toy_block"], ["R", "L"], [1, 2]),
    "flat": (["pill_organizer_7day", "pill_cutter", "tv_remote"], ["R"], [1, 2, 3, 4]),
    "handle": (["drawer_pull_bar", "door_lever"], ["R", "L"], [1, 2, 3]),
    "legacy": (["soda_can_12oz", "water_bottle_500ml", "dosing_cup"], ["R", "L"], [1, 2]),
}
SMOKE_DIR = "_smoke"


def smoke_jobs(family: str, objects: list[str] | None = None) -> list[tuple]:
    """(object, family, side, seed) for the family's fixed set (a dotted dev module 'pkg.mod' uses the set of the
    family its FAMILY attribute names). Duplicate (object, side, seed) entries are removed."""
    from . import api
    key = family
    if key not in SMOKE_SET:
        try:
            key = getattr(api.load_family(family), "FAMILY", family)
        except Exception:                                   # noqa: BLE001
            pass
    if key not in SMOKE_SET and not objects:
        raise SystemExit(f"no smoke set for family {family!r} (known: {sorted(SMOKE_SET)}); pass --objects")
    objs, sides, seeds = SMOKE_SET.get(key, ([], ["R", "L"], [1, 2]))
    objs = objects or objs
    out, seen = [], set()
    for o in objs:
        for s in sides:
            for k in seeds:
                if (o, s, k) not in seen:
                    seen.add((o, s, k))
                    out.append((o, family, s, k))
    from .api import TUNED_SEEDS
    assert all(j[3] in TUNED_SEEDS for j in out), "smoke tests use tuning seeds only"
    return out


def smoke_run_name(family: str, custom: bool = False) -> str:
    """_smoke/<family>/v<VERSION>_<sha8> for the family code on disk now (+ '_custom' when --objects overrides the
    fixed set: kept apart from the fixed set's runs, which the diff compares)."""
    from . import api
    fv = api.family_version(api.load_family(family))
    return f"{SMOKE_DIR}/{family}/v{fv.get('version')}_{str(fv.get('sha'))[:8]}" + ("_custom" if custom else "")


def diff_previous(root: Path, run_dir: Path) -> list[str]:
    """Per (object, side, seed): this smoke run's stage vs the most recent OTHER smoke run of the family (by mtime)."""
    others = sorted([d for d in root.iterdir() if d.is_dir() and d != run_dir and (d / "matrix.json").exists()
                     and not d.name.endswith("_custom")],
                    key=lambda d: (d / "matrix.json").stat().st_mtime)
    if not others:
        return ["(no earlier smoke run of this family to compare with)"]
    prev = others[-1]

    def stages(d: Path) -> dict:
        out = {}
        for p in d.rglob("trial.json"):
            try:
                r = json.loads(p.read_text())
            except Exception:                               # noqa: BLE001
                continue
            out[(r.get("object"), r.get("side"), r.get("seed"))] = (r.get("stage_reached"), bool(r.get("success")))
        return out
    a, b = stages(prev), stages(run_dir)
    lines = [f"vs {prev.name}:"]
    for k in sorted(set(a) | set(b), key=str):
        x, y = a.get(k), b.get(k)
        if x != y:
            lines.append(f"  {k[0]} {k[1]} s{k[2]}: {x[0] if x else '-'}{' (success)' if x and x[1] else ''} -> "
                         f"{y[0] if y else '-'}{' (success)' if y and y[1] else ''}")
    if len(lines) == 1:
        lines.append("  same stage on every trial")
    return lines
