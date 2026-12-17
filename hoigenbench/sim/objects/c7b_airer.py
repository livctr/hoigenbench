"""`drying_airer_turned`: a3_rack's `drying_airer` (hoigenbench/sim/objects/a3_rack.py, unchanged and not edited) built
with a yaw about the vertical through its pos. 2026-11-21, for hang_wet_shirt's layout (the rungs
running across the person's front instead of away from them: tasks/hang_wet_shirt/source/feasibility.md). a3_rack ignores a scene item's yaw_deg / quat: its frame body carries no orientation and its hinge
constant is world +y.

    - {name: rack, type: drying_airer_turned, pos: [x, y, 0.0], yaw_deg: -90, params: {}}

Same geometry, joint, stops, friction, damping, hook (extra/<name>_q), entities and logged frame as drying_airer; the
frame body gets the item's quaternion, so the wing, its rungs and the logged wing frame turn with it (rungs_local stay
in the wing frame). Constants: drying_airer's, with hinge.axis rotated into the world, plus `yaw_quat` (w, x, y, z)
and `open_dir` (the wing's axis in the world on its open stop: the hinge turns the wing's z about the hinge axis by
q_open). A rubric that assumed axis +y reads `open_dir` instead.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import a3_rack
from ._geom import fv
from .base import BuildContext, ObjectParts, register


def _rot(q, v):
    w, x, y, z = (float(c) for c in q)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float)


@register("drying_airer_turned")
def build_drying_airer_turned(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else np.array([1.0, 0.0, 0.0, 0.0])
    q = q / np.linalg.norm(q)
    if abs(q[1]) > 1e-9 or abs(q[2]) > 1e-9:
        raise ValueError("drying_airer_turned: only a yaw (rotation about z) is supported")
    parts = a3_rack.build_drying_airer(name, params, ctx)
    tag = re.compile(rf'<body name="{re.escape(name)}_frame" pos="([^"]*)">')
    if len(tag.findall(parts.worldbody)) != 1:
        raise RuntimeError("drying_airer_turned: a3_rack's frame body tag changed (update this wrapper)")
    parts.worldbody = tag.sub(lambda m: f'<body name="{name}_frame" pos="{m.group(1)}" quat="{fv(q)}">',
                              parts.worldbody, count=1)
    c = parts.constants[name]
    axis = _rot(q, c["hinge"]["axis"])
    c["hinge"]["axis"] = [round(float(v), 9) for v in axis]
    qo = float(c["q_open"])
    c["open_dir"] = [round(float(v), 9) for v in _rot(q, [math.sin(qo), 0.0, math.cos(qo)])]
    c["yaw_quat"] = [float(v) for v in q]
    c["builder"] = "drying_airer_turned (a3_rack.drying_airer + yaw)"
    return parts
