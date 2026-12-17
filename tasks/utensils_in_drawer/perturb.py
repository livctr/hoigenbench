"""utensils_in_drawer perturbed starts (source/perturbation.yaml): task overrides that move the utensil cup with its four utensils as one group (set_place_setting's code).

    from tasks.utensils_in_drawer.perturb import overrides, start_ids      # or load this file by path
    ov = overrides("s3")          # -> {"objects": [...]}: Env(load_task("utensils_in_drawer"), overrides={"scene": ov})

Each start translates the group's objects by (dx, dy) and turns them by dyaw about the vertical through the pivot
object's (the plate's) start position; objects given by `pos` keep their z; `on_table` objects stay on the table.
A start listed in perturbation.yaml `settled` then takes those utensils' pre-settled poses (the moved group let to
settle in the simulator once; the leaning forks are marginal and slide up to 29 mm otherwise).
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
            if "quat" in o:                          # a tilted object (quat wins over yaw_deg): turn its quat about z
                w, x, y, z = (float(v) for v in o["quat"])
                cw, sw = math.cos(a / 2), math.sin(a / 2)       # q_yaw (cw, 0, 0, sw) * q
                o["quat"] = [round(cw * w - sw * z, 6), round(cw * x - sw * y, 6), round(cw * y + sw * x, 6),
                             round(cw * z + sw * w, 6)]
            else:
                o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + math.degrees(a), 2)
    # pre-settled utensil poses of this start (perturbation.yaml `settled`; the moved group settled by simulation)
    # replace the moved poses, so the start rests still
    for n, pose in ((p.get("settled") or {}).get(start_id) or {}).items():
        by[n]["pos"] = [float(v) for v in pose["pos"]]
        by[n]["quat"] = [float(v) for v in pose["quat"]]
    return {"objects": objs}
