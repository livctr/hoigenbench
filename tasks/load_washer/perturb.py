"""load_washer perturbed starts (source/perturbation.yaml): the machines move rigidly; each item starts from its OWN
settled heap for that start (2026-11-21).

    ov = overrides("s3")          # -> {"objects": [...]}

Why not a rigid shift of the official heap: a bunched cloth item lies partly against / over the basket walls, so moving
the official heap by 1-2 cm puts vertices inside a wall or in the air and the item moves at rest (taskcheck 'starts
rest' failed 15 of 16 with the rigid shift). Instead every start's heap is settled offline by the official heap's recipe
(an offline settle per start: the same pinned drop, its pin at the official item position plus the
start's dx, dy; 2.5 s settle; no pin in any episode) and saved as
hoigenbench/sim/objects/data/cl8_load_washer_<id>_<item>.npz with ref_pos = the moved position, so the builder applies
no shift.
Re-settled (2026-11-21: no vertex through the basket walls; same
recipe with an offline-only thick basket, lowered at the basket centre and dragged low to the start's item position). The machines use the plain `moves` form (pos moved in x, y).
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ITEMS = ("towel", "shirt")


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
    for o in objs:
        mv = s["moves"].get(o["name"])
        if not mv:
            continue
        v = list(o["pos"])
        v[0] = round(v[0] + float(mv.get("dx", 0.0)), 4)
        v[1] = round(v[1] + float(mv.get("dy", 0.0)), 4)
        o["pos"] = v
        if o["name"] in ITEMS:
            o["params"] = {**o["params"], "heap": f"cl8_load_washer_{start_id}_{o['name']}.npz"}
    return {"objects": objs}
