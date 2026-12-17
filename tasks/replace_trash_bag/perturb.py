"""replace_trash_bag perturbed starts (source/perturbation.yaml): the can and the full bag lining it move together (the
same dx, dy, dyaw about the can's origin, which is also the bag's), so the generic single-object overrides do not
apply; the planned full bag is a scene.pending_objects entry (moved in the overrides' scene.pending_objects).

    from hoigenbench.taskkit.perturb import overrides
    ov = overrides("replace_trash_bag", "s3")       # uses this module's overrides()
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
    pend = copy.deepcopy(task["scene"]["pending_objects"])
    for o in [next(o for o in objs if o["name"] == "trash_can")] + [o for o in pend if o["name"] in ("full_bag",
                                                                                                  "trash_contents")]:
        x, y, z = o["pos"]
        o["pos"] = [round(x + float(s["dx"]), 4), round(y + float(s["dy"]), 4), z]
        o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + float(s["dyaw_deg"]), 2)
    return {"objects": objs, "scene": {"pending_objects": pend}}
