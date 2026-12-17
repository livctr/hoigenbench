"""dry_pot_towel perturbed starts (source/perturbation.yaml): the drainer and the pot on it move together as one rigid
pair: shifted by (dx, dy) and turned by dyaw about the pot's vertical axis (the handle's direction changes; the pot
keeps its pose on the wires: turning the pot alone on the wires made it slide at some yaws, taskcheck --starts
20:2x). The pot's orientation is a quaternion in task.yaml (upside down = 180 deg about x, then the yaw), so the generic
yaw_deg override does not apply. The towel bar and the planned towel (a fixture and what hangs on it) do not move.

    from hoigenbench.taskkit.perturb import overrides
    ov = overrides("dry_pot_towel", "s3")       # uses this module's overrides()
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
BASE_YAW_DEG = -150.0         # the official start (v3): the handle points to the front-left (was -90: at the person)


def protocol() -> dict:
    return yaml.safe_load((HERE / "source" / "perturbation.yaml").read_text())


def start_ids(which: str = "scoring") -> list[str]:
    return [s["id"] for s in protocol()[which]]


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def pot_quat(yaw_deg: float) -> list[float]:
    a = np.radians(yaw_deg) / 2
    # v2: the pot stands UPRIGHT on the wires (was upside down: 180 deg about x, then the yaw)
    return [round(float(v), 8) for v in [np.cos(a), 0.0, 0.0, np.sin(a)]]


def overrides(start_id: str) -> dict:
    p = protocol()
    s = next((x for x in p["scoring"] + p["held_out"] if x["id"] == start_id), None)
    if s is None:
        raise KeyError(f"unknown start {start_id!r}; known: {start_ids('scoring') + start_ids('held_out')}")
    task = yaml.safe_load((HERE / "task.yaml").read_text())
    objs = copy.deepcopy(task["scene"]["objects"])
    dx, dy, dyaw = float(s["dx"]), float(s["dy"]), float(s["dyaw_deg"])
    by = {o["name"]: o for o in objs}
    pot, rack = by["pot"], by["dish_rack"]
    px, py, pz = pot["pos"]
    rx, ry, rz = rack["pos"]
    a = np.radians(dyaw)
    ox, oy = rx - px, ry - py                    # the drainer turns with the pot about the pot's axis (the pot keeps its
    rack["pos"] = [float(round(px + dx + np.cos(a) * ox - np.sin(a) * oy, 4)),  # pose on the wires: a rigid move of the
                   float(round(py + dy + np.sin(a) * ox + np.cos(a) * oy, 4)), rz]    # pair)
    rack["yaw_deg"] = round(float(rack.get("yaw_deg", 0.0)) + dyaw, 2)
    pot["pos"] = [round(px + dx, 4), round(py + dy, 4), pz]
    pot["quat"] = pot_quat(BASE_YAW_DEG + dyaw)
    return {"objects": objs}
