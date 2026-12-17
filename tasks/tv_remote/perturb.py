"""tv_remote perturbed starts (source/perturbation.yaml): task overrides that move only the remote.

    from tasks.tv_remote.perturb import overrides, start_ids     # or load this file by path
    ov = overrides("s3")          # -> {"objects": [<remote moved>, <tv unchanged>]}
    Env(load_task("tv_remote"), overrides=ov)

The official score is the fixed start (no overrides); the perturbed score is the mean over start_ids("scoring").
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
    rem = next(o for o in objs if o["type"] == "remote")
    x, y = rem["on_table"]
    rem["on_table"] = [round(x + float(s["dx"]), 4), round(y + float(s["dy"]), 4)]
    rem["yaw_deg"] = round(float(rem.get("yaw_deg", 0.0)) + float(s["dyaw_deg"]), 2)
    return {"objects": objs}
