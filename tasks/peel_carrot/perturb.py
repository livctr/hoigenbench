"""peel_carrot perturbed starts (source/perturbation.yaml): move the board with its carrot (and the carrot's yaw on it)
and the peeler.

    from tasks.peel_carrot.perturb import overrides, start_ids
    Env(load_task("peel_carrot"), overrides=overrides("s3"))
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
    board = next(o for o in objs if o["name"] == "board")
    car = next(o for o in objs if o["type"] == "carrot_rigid")
    pe = next(o for o in objs if o["type"] == "swivel_peeler")
    dx, dy = float(s["board_dx"]), float(s["board_dy"])
    board["on_table"] = [round(board["on_table"][0] + dx, 4), round(board["on_table"][1] + dy, 4)]
    ob = car["params"]["on_board"]
    ob["xy"] = [round(ob["xy"][0] + dx, 4), round(ob["xy"][1] + dy, 4)]
    ob["yaw_deg"] = round(float(ob.get("yaw_deg", 0.0)) + float(s["carrot_dyaw_deg"]), 2)
    pe["on_table"] = [round(pe["on_table"][0] + float(s["peeler_dx"]), 4),
                      round(pe["on_table"][1] + float(s["peeler_dy"]), 4)]
    pe["yaw_deg"] = round(float(pe.get("yaw_deg", 0.0)) + float(s["peeler_dyaw_deg"]), 2)
    return {"objects": objs}
