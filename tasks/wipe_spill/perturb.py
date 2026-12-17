"""wipe_spill perturbed starts (source/perturbation.yaml): move the spill, the bottle (and its yaw), the dispenser with
its towel, and the can.

    from tasks.wipe_spill.perturb import overrides, start_ids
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


def _add(xy, d):
    return [round(float(xy[0]) + float(d[0]), 4), round(float(xy[1]) + float(d[1]), 4)]


def overrides(start_id: str) -> dict:
    p = protocol()
    s = next((x for x in p["scoring"] + p["held_out"] if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids('scoring') + start_ids('held_out')}")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    by = {o["name"]: o for o in objs}
    by["spill"]["on_table"] = _add(by["spill"]["on_table"], s["spill"])
    by["bottle"]["on_table"] = _add(by["bottle"]["on_table"], s["bottle"])
    by["bottle"]["yaw_deg"] = round(float(by["bottle"].get("yaw_deg", 0.0)) + float(s["bottle_dyaw_deg"]), 2)
    by["dispenser"]["on_table"] = _add(by["dispenser"]["on_table"], s["dispenser"])
    by["towel"]["params"]["in_slot"]["xy"] = list(by["dispenser"]["on_table"])
    c = by["can"]["pos"]
    by["can"]["pos"] = _add(c[:2], s["can"]) + [c[2]]
    return {"objects": objs}
