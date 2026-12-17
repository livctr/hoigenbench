"""close_curtains perturbed starts (source/perturbation.yaml): each panel's starting leading edge moves by dlead_x
along the rod, independently; the panel's fixed (outer) edge stays at the rod end, so the panel bunches more or less
(open_width = |lead - outer|, pos x = the bunched panel's new centre). The window, rod, wall and body never move.

    from hoigenbench.taskkit.perturb import overrides
    ov = overrides("close_curtains", "s3")       # uses this module's overrides()
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PANELS = ("curtain_l", "curtain_r")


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
        if o["name"] in PANELS:
            d = float(s["moves"][o["name"]]["dlead_x"])
            sgn = 1.0 if o["params"]["side"] == "left" else -1.0
            x, y, z = o["pos"]
            ow = float(o["params"]["open_width"])
            outer = x - sgn * ow / 2
            lead = x + sgn * ow / 2 + d
            o["params"]["open_width"] = round(abs(lead - outer), 4)
            o["pos"] = [round((outer + lead) / 2, 4), y, z]
    return {"objects": objs}
