"""scoop_litter starts: the standard moves of source/perturbation.yaml (hoigenbench.taskkit.perturb), plus the
litter's `clear` points moved with the clumps, so the loose grains never start under a clump and each clump keeps its
grain cushion (hoigenbench/sim/objects/e6_litter.py)."""
from __future__ import annotations

import copy

from hoigenbench.taskkit import perturb as _P

CLUMPS = ("clump1", "clump2", "clump3")


def overrides(start_id: str) -> dict:
    p = _P.protocol("scoop_litter")
    s = next((x for x in _P.starts(p, "scoring") + _P.starts(p, "held_out") if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}")
    import yaml
    task = yaml.safe_load((_P.task_dir("scoop_litter") / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"].get("objects") or [])
    pend = copy.deepcopy(task["scene"].get("pending_objects") or [])
    by = {o["name"]: o for o in objs + pend}
    for name, m in (s.get("moves") or {}).items():
        _P._apply(by[name], m)
    by["litter"].setdefault("params", {})["clear"] = [list(by[c]["pos"][:2]) for c in CLUMPS]
    return {"objects": objs, "scene": {"pending_objects": pend}} if pend else {"objects": objs}
