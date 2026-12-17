"""water_plant perturbed starts (source/perturbation.yaml): task overrides that move the can and the pot.

    ov = overrides("s3")          # -> {"objects": [<can moved>, <pot moved>]}
    Env(load_task("water_plant"), overrides=ov)

The official score is the fixed start (no overrides); the perturbed score is the mean over start_ids("scoring").
Starts use the `moves` form ({id, moves: {<object>: {dx, dy, dyaw_deg}}}) that the task kit's generic perturb reads.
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
        x, y = o["on_table"]
        o["on_table"] = [round(x + float(mv.get("dx", 0.0)), 4), round(y + float(mv.get("dy", 0.0)), 4)]
        if "dyaw_deg" in mv:
            o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + float(mv["dyaw_deg"]), 2)
    return {"objects": objs}
