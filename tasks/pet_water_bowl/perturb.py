"""pet_water_bowl starts: the bowl moves with its old water (source/perturbation.yaml; the generic single-object form
plus the faucet item's params.old_water.xy shifted by the same dx, dy, so the old water still rests in the bowl)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def overrides(start_id: str) -> dict:
    from hoigenbench.taskkit import perturb as PT
    p = yaml.safe_load((HERE / "source" / "perturbation.yaml").read_text())
    s = next((x for x in PT.starts(p, "scoring") + PT.starts(p, "held_out") if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    by = {o["name"]: o for o in objs}
    m = {k: s[k] for k in ("dx", "dy", "dyaw_deg") if k in s}
    PT._apply(by["bowl"], m)
    ow = by["faucet"]["params"]["old_water"]
    ow["xy"] = [round(ow["xy"][0] + float(m.get("dx", 0.0)), 4), round(ow["xy"][1] + float(m.get("dy", 0.0)), 4)]
    return {"objects": objs}
