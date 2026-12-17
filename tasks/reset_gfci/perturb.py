"""reset_gfci perturbed starts (source/perturbation.yaml): task overrides moving the outlet on the wall (dy, dz).

    ov = overrides("s3")          # -> {"objects": [...]}
Starts use the `moves` form ({id, moves: {<object>: {dx, dy, dyaw_deg}}}); objects placed with `pos` are moved in x, y.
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
    for o in objs:
        mv = s["moves"].get(o["name"])
        if not mv:
            continue
        key = "on_table" if "on_table" in o else "pos"
        v = list(o[key])
        v[0] = round(v[0] + float(mv.get("dx", 0.0)), 4)
        v[1] = round(v[1] + float(mv.get("dy", 0.0)), 4)
        if key == "pos" and len(v) > 2:
            v[2] = round(v[2] + float(mv.get("dz", 0.0)), 4)
        o[key] = v
        if "dyaw_deg" in mv:
            o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + float(mv["dyaw_deg"]), 2)
    return {"objects": objs}
