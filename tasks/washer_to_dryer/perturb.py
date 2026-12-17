"""Perturbed starts of this task (source/perturbation.yaml), the generic form: task overrides that move only
the objects named in each start's `moves` ({name: {dx, dy, dz, dyaw_deg}}; `pos` or `on_table` objects alike).

    ov = overrides("s3")          # -> {"objects": [...]} with the named objects moved, the others unchanged
    Env(load_task("<slug>"), overrides=ov)

The official score is the fixed start (no overrides); the perturbed score is the mean (and minimum) over
start_ids("scoring"); start_ids("held_out") are for whoever tunes on the scoring starts.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def protocol() -> dict:
    return yaml.safe_load((HERE / "source" / "perturbation.yaml").read_text())


def start_ids(which: str = "scoring") -> list[str]:
    return [s["id"] for s in protocol()[which]]


def overrides(start_id: str) -> dict:
    p = protocol()
    s = next((x for x in p["scoring"] + p["held_out"] if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids('scoring') + start_ids('held_out')}")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    moves = dict(s.get("moves") or {})
    if "laundry" in moves:                 # v3: the garments lie in the washer drum, so they move rigidly WITH the
        for o in objs:                     # machines (cl8_heap_cloth shifts its settled heap by pos - ref_pos)
            if o["name"].startswith("garment_"):
                moves.setdefault(o["name"], moves["laundry"])
    for name, mv in moves.items():
        o = next(o for o in objs if o["name"] == name)
        dx, dy, dz = float(mv.get("dx", 0)), float(mv.get("dy", 0)), float(mv.get("dz", 0))
        if "on_table" in o:
            x, y = o["on_table"]
            o["on_table"] = [round(x + dx, 4), round(y + dy, 4)]
        else:
            x, y, z = (list(o.get("pos", [0.0, 0.0, 0.0])) + [0.0])[:3]
            o["pos"] = [round(x + dx, 4), round(y + dy, 4), round(z + dz, 4)]
        if "dyaw_deg" in mv:
            o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + float(mv["dyaw_deg"]), 2)
    return {"objects": objs}
