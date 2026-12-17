"""Generic perturbed starts: task overrides from tasks/<slug>/source/perturbation.yaml.

    from hoigenbench.taskkit import perturb
    perturb.start_ids("my_task", "scoring")        # ['s1', ..., 's8']
    ov = perturb.overrides("my_task", "s3")       # {"objects": [...]} for Env(task, overrides=ov)

File format (tv_remote's, generalised; fixed numbers drawn once with a named seed, not seeds):

    official: {...}                              # descriptive
    ranges: {dx_m: [-0.03, 0.03], dy_m: [...], dyaw_deg: [-20, 20]}
    scoring:                                     # exactly 8
      - {id: s1, moves: {glass: {dx: +0.014, dy: -0.006, dyaw_deg: 3.1}, plate: {dx: ...}}}
      - {id: s2, dx: +0.01, dy: 0.0, dyaw_deg: 5.0}            # single-object form: moves the `object:` named at the
                                                               # top level, else the first free object (not furniture)
    held_out: [...]                              # 8 (at least)
    object: remote                               # optional, for the single-object form

Accepted aliases (the kit normalises, the files stay as their owners wrote them): `tuning:` for `scoring:` (drink_water's
first draft), and the per-object list form `{id: t1, bottle: [dx, dy], cup: [dx, dy(, dyaw_deg)]}` (drink_water).

A move shifts `on_table` (or `pos` x, y) and adds to `yaw_deg`. A task whose starts change more than that keeps its own
tasks/<slug>/perturb.py with `overrides(start_id)`: overrides() below uses it when it exists.
"""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def task_dir(slug: str) -> Path:
    return REPO / "tasks" / slug


def protocol(slug: str) -> dict:
    return yaml.safe_load((task_dir(slug) / "source" / "perturbation.yaml").read_text())


SCORING_KEYS = ("scoring", "tuning")          # tv_remote / new tasks: scoring; drink_water (first draft): tuning


def starts(p: dict, which: str = "scoring") -> list[dict]:
    """The start list `which` ("scoring" accepts the alias "tuning"; "held_out")."""
    if which in SCORING_KEYS:
        for k in SCORING_KEYS:
            if p.get(k):
                return list(p[k])
        return []
    return list(p.get(which) or [])


def start_ids(slug: str, which: str = "scoring") -> list[str]:
    return [s["id"] for s in starts(protocol(slug), which)]


def _task_module(slug: str):
    p = task_dir(slug) / "perturb.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location(f"hgb_task_{slug}_perturb", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _apply(o: dict, m: dict) -> None:
    dx, dy = float(m.get("dx", 0.0)), float(m.get("dy", 0.0))
    if "on_table" in o:
        x, y = o["on_table"]
        o["on_table"] = [round(x + dx, 4), round(y + dy, 4)]
    elif "pos" in o:
        p = list(o["pos"])
        o["pos"] = [round(p[0] + dx, 4), round(p[1] + dy, 4)] + [p[2] if len(p) > 2 else 0.0]
    else:
        raise ValueError(f"object {o.get('name')!r} has neither on_table nor pos: cannot move it")
    if "dyaw_deg" in m:
        o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + float(m["dyaw_deg"]), 2)


def overrides(slug: str, start_id: str) -> dict:
    """Task overrides for one start ({"objects": [...]}); the task's own perturb.py wins if present."""
    mod = _task_module(slug)
    if mod is not None and hasattr(mod, "overrides"):
        return mod.overrides(start_id)
    p = protocol(slug)
    s = next((x for x in starts(p, "scoring") + starts(p, "held_out") if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids(slug, 'scoring') + start_ids(slug, 'held_out')}")
    task = yaml.safe_load((task_dir(slug) / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"].get("objects") or [])
    pend = copy.deepcopy(task["scene"].get("pending_objects") or [])     # pending_physics: planned, not built
    by = {o["name"]: o for o in objs + pend}
    moves = s.get("moves")
    if moves is None and any(k in by and isinstance(v, (list, tuple)) for k, v in s.items()):
        moves = {k: dict(zip(("dx", "dy", "dyaw_deg"), v)) for k, v in s.items()      # drink_water's list form
                 if k in by and isinstance(v, (list, tuple))}
    if moves is None:
        name = p.get("object") or (objs[0]["name"] if objs else (pend[0]["name"] if pend else None))
        if name is None:
            raise ValueError(f"{slug}: no objects to move")
        moves = {name: {k: s[k] for k in ("dx", "dy", "dyaw_deg") if k in s}}
    for name, m in moves.items():
        if name not in by:
            raise KeyError(f"start {start_id}: object {name!r} not in the scene ({sorted(by)})")
        _apply(by[name], m)
    return {"objects": objs, "scene": {"pending_objects": pend}} if pend else {"objects": objs}


def validate(slug: str) -> list[str]:
    """Problems with the perturbation file (counts, ids, objects, ranges)."""
    out = []
    try:
        p = protocol(slug)
    except FileNotFoundError:
        return ["source/perturbation.yaml missing"]
    ns, nh = len(starts(p, "scoring")), len(starts(p, "held_out"))
    if ns != 8:
        out.append(f"scoring: {ns} starts (needs 8)")
    if nh < 8:
        out.append(f"held_out: {nh} starts (needs 8)")
    ids = [s.get("id") for s in starts(p, "scoring") + starts(p, "held_out")]
    if len(set(ids)) != len(ids):
        out.append("duplicate start ids")
    rng = p.get("ranges") or {}
    if not rng:
        out.append("no `ranges` (argue them in the header comment)")
    for sid in ids:
        try:
            ov = overrides(slug, sid)
            if not ov.get("objects") and not (ov.get("scene") or {}).get("pending_objects"):
                out.append(f"{sid}: empty overrides")
        except Exception as e:                       # noqa: BLE001
            out.append(f"{sid}: {type(e).__name__}: {e}")
    return out
