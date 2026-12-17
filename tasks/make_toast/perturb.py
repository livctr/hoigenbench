"""make_toast perturbed starts (source/perturbation.yaml). v2 (2026-12-07): the bread board, the loaf and the two
slices leaning on it move together: the same dx, dy and a yaw dyaw about slice1's spot (quaternions turned with it),
so the generic single-object overrides do not apply. The toaster does not move.

    from hoigenbench.taskkit.perturb import overrides
    ov = overrides("make_toast", "s3")       # uses this module's overrides()
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
GROUP = ("bread_board", "loaf", "slice1", "slice2")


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
    by = {o["name"]: o for o in objs}
    cx, cy = by["slice1"]["pos"][:2]
    a = math.radians(float(s["dyaw_deg"]))
    qz = [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]
    for name in GROUP:
        o = by[name]
        key = "on_table" if "on_table" in o else "pos"
        v = list(o[key])
        x, y = v[0] - cx, v[1] - cy
        v[0] = round(cx + x * math.cos(a) - y * math.sin(a) + float(s["dx"]), 4)
        v[1] = round(cy + x * math.sin(a) + y * math.cos(a) + float(s["dy"]), 4)
        o[key] = v
        if "quat" in o:
            w1, x1, y1, z1 = qz
            w2, x2, y2, z2 = (float(c) for c in o["quat"])
            o["quat"] = [round(w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, 5), round(w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, 5),
                         round(w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, 5), round(w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, 5)]
        else:
            o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + float(s["dyaw_deg"]), 2)
    return {"objects": objs}
