"""The handle-family fixture rig of the grasp-handle tests: one fixture (drawer / cabinet_door / lever / knob) on the
drink_water table at its default spot for the hand (mirrored for the left) plus a seed's perturbation
(default_rng(20000 + seed) -> dx, dy in +-3 cm, the handle height dz in +-2 cm; seed 0 = nominal). Scene: drink_water
(SMPL-X neutral, body preset v3, seated), no water, no other objects, no assist."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

DEFAULT_SPOT = {"drawer": (0.12, 0.20), "cabinet_door": (0.10, 0.25), "lever": (0.10, 0.30), "knob": (0.10, 0.25)}


def fixture_item(kind: str, side: str, seed: int, params: dict | None = None, name: str = "fx", spot=None) -> dict:
    rng = np.random.default_rng(20000 + int(seed))
    dx, dy, dz = (rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), rng.uniform(-0.02, 0.02)) if seed else (0, 0, 0)
    x, y = DEFAULT_SPOT[kind] if spot is None else spot
    p = dict(params or {})
    if side == "L":
        x = -x
        if kind == "cabinet_door":
            p.setdefault("hinge_side", "right")
        if kind == "lever":
            p.setdefault("point", -1)
    p["handle_dz"] = float(p.get("handle_dz", 0.0)) + float(dz)
    return {"name": name, "type": kind, "on_table": [float(x + dx), float(y + dy)], "params": p,
            "_perturb": {"dx": float(dx), "dy": float(dy), "dz": float(dz)}}


def make_env(kind: str, side: str, seed: int, params: dict | None, workdir: Path, spot=None):
    from hoigenbench.sim.env import Env, no_water_overrides
    from hoigenbench.sim.scene import build_scene
    from hoigenbench.tasks import load_task
    task = load_task("drink_water")
    it = fixture_item(kind, side, seed, params, spot=spot)
    pert = it.pop("_perturb")
    ov = no_water_overrides(task, {"scene": {"objects": [it]}, "assist": False,
                                   "episode": {"duration_s": 30.0, "settle_s": 0.5}})
    ov["assist"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scene = build_scene(task, ov)
    env = Env(task, scene=scene, workdir=Path(workdir))
    return task, env, it, pert
