"""cans_in_pantry perturbed starts (source/perturbation.yaml): task overrides that move the tote with its three cans as one group (set_place_setting's code).

    from tasks.cans_in_pantry.perturb import overrides, start_ids      # or load this file by path
    ov = overrides("s3")          # -> {"objects": [...]}: Env(load_task("cans_in_pantry"), overrides={"scene": ov})

Each start translates the group's objects by (dx, dy) and turns them by dyaw about the vertical through the pivot
object's (the plate's) start position; objects given by `pos` keep their z; `on_table` objects stay on the table.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def protocol() -> dict:
    return yaml.safe_load((HERE / "source" / "perturbation.yaml").read_text())


def start_ids(which: str = "scoring") -> list[str]:
    return [s["id"] for s in protocol()[which]]


def _xy(o):
    return list(o["on_table"]) if "on_table" in o else list(o["pos"][:2])


def overrides(start_id: str) -> dict:
    p = protocol()
    s = next((x for x in p["scoring"] + p["held_out"] if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids('scoring') + start_ids('held_out')}")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    by = {o["name"]: o for o in objs}
    for grp, mv in s["moves"].items():
        names = p["group"].get(grp, [grp])
        piv = _xy(by[p.get("pivot", names[0])]) if grp in p["group"] else _xy(by[names[0]])
        a = math.radians(float(mv.get("dyaw_deg", 0.0)))
        c, sn = math.cos(a), math.sin(a)
        for n in names:
            o = by[n]
            x, y = _xy(o)
            rx, ry = x - piv[0], y - piv[1]
            nx = piv[0] + c * rx - sn * ry + float(mv.get("dx", 0.0))
            ny = piv[1] + sn * rx + c * ry + float(mv.get("dy", 0.0))
            if "on_table" in o:
                o["on_table"] = [round(nx, 4), round(ny, 4)]
            else:
                o["pos"] = [round(nx, 4), round(ny, 4), o["pos"][2]]
            o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + math.degrees(a), 2)
    return {"objects": objs}
