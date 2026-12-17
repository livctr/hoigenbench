"""Perturbed starts of this task (source/perturbation.yaml), a generic form: task overrides that move only
the objects named in each start's `moves` ({name: {dx, dy, dz, dyaw_deg}}; `pos` or `on_table` objects alike).

    ov = overrides("s3")          # -> {"objects": [...]} with the named objects moved, the others unchanged
    Env(load_task("<slug>"), overrides=ov)

The official score is the fixed start (no overrides); the perturbed score is the mean (and minimum) over
start_ids("scoring"); start_ids("held_out") are for whoever tunes on the scoring starts. CHOICE 7: a start's dyaw turns the object about
perturbation.yaml's `yaw_pivot_local` point (the closed pull handle) when one is given, else about its origin.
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


def overrides(start_id: str) -> dict:
    p = protocol()
    s = next((x for x in p["scoring"] + p["held_out"] if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids('scoring') + start_ids('held_out')}")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    for name, mv in (s.get("moves") or {}).items():
        o = next(o for o in objs if o["name"] == name)
        dx, dy, dz = float(mv.get("dx", 0)), float(mv.get("dy", 0)), float(mv.get("dz", 0))
        if "on_table" in o:
            x, y = o["on_table"]
            o["on_table"] = [round(x + dx, 4), round(y + dy, 4)]
        else:
            x, y, z = (list(o.get("pos", [0.0, 0.0, 0.0])) + [0.0])[:3]
            o["pos"] = [round(x + dx, 4), round(y + dy, 4), round(z + dz, 4)]
        if "dyaw_deg" in mv:
            o["yaw_deg"] = round(float(o.get("yaw_deg", 0.0)) + float(mv["dyaw_deg"]), 2)
            piv = (p.get("yaw_pivot_local") or {}).get(name)
            if piv is not None and "pos" in o:      # CHOICE 7: turn about this object-frame point, not the origin
                a0, a = math.radians(float(o.get("yaw_deg", 0.0)) - float(mv["dyaw_deg"])), math.radians(o["yaw_deg"])
                def rot(t, v):
                    return [math.cos(t) * v[0] - math.sin(t) * v[1], math.sin(t) * v[0] + math.cos(t) * v[1]]
                d0, d1 = rot(a0, piv), rot(a, piv)
                o["pos"] = [round(o["pos"][0] + d0[0] - d1[0], 4), round(o["pos"][1] + d0[1] - d1[1], 4), o["pos"][2]]
    return {"objects": objs}
