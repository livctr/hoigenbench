"""sharpen_pencil perturbed starts (source/perturbation.yaml): task overrides that move the pen cup with its pencil
(and the pencil's lean direction) and the sharpener.

    from tasks.sharpen_pencil.perturb import overrides, start_ids
    Env(load_task("sharpen_pencil"), overrides=overrides("s3"))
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
    cup = next(o for o in objs if o["type"] == "pen_cup")
    pen = next(o for o in objs if o["type"] == "hex_pencil")
    sh = next(o for o in objs if o["type"] == "pencil_sharpener_bore")
    x, y = cup["on_table"]
    cup["on_table"] = [round(x + float(s["cup_dx"]), 4), round(y + float(s["cup_dy"]), 4)]
    ic = pen["params"]["in_cup"]
    ic["xy"] = list(cup["on_table"])
    ic["lean_deg_dir"] = round(float(ic.get("lean_deg_dir", -90.0)) + float(s["lean_ddeg"]), 2)
    x, y = sh["on_table"]
    sh["on_table"] = [round(x + float(s["sh_dx"]), 4), round(y + float(s["sh_dy"]), 4)]
    sh["yaw_deg"] = round(float(sh.get("yaw_deg", 0.0)) + float(s["sh_dyaw_deg"]), 2)
    return {"objects": objs}
