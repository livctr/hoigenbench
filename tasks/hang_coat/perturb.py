"""hang_coat perturbed starts (source/perturbation.yaml): the console table and the coat lying on it move together by
(dx, dy) (both in scene.objects; v2: the table replaced v1's chair). dyaw is drawn as 0: a yaw would have
to turn the table and the coat about one common point, which this simple shift does not do. The wall with its hooks,
the body and the floor never move.

    from hoigenbench.taskkit.perturb import overrides
    ov = overrides("hang_coat", "s3")       # uses this module's overrides()
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
MOVES = ("table", "coat")


def protocol() -> dict:
    return yaml.safe_load((HERE / "source" / "perturbation.yaml").read_text())


def start_ids(which: str = "scoring") -> list[str]:
    return [s["id"] for s in protocol()[which]]


def overrides(start_id: str) -> dict:
    p = protocol()
    s = next((x for x in p["scoring"] + p["held_out"] if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids('scoring') + start_ids('held_out')}")
    if abs(float(s.get("dyaw_deg", 0.0))) > 1e-9:
        raise ValueError(f"start {start_id}: the table and coat do not turn (dyaw must be 0)")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    for o in objs:
        if o["name"] in MOVES:
            x, y, z = o["pos"]
            o["pos"] = [round(x + float(s["dx"]), 4), round(y + float(s["dy"]), 4), z]
    return {"objects": objs}
