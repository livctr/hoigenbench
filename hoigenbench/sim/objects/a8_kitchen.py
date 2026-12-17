"""Small static kitchen / household props (rigid kitchen batch). New file;
scene.py discovers it. No existing builder changes.

`a8_spoon_rest` (ADL-054 "Turn down the burner and stir a pot")
    - name: rest
      type: a8_spoon_rest
      pos: [0.20, 0.30, 0.78]           # the centre of the rest's bottom face (here on the cooktop top)
      yaw_deg: 90                       # local +x (the bowl end) pointing away from the person
  A spoon rest: one STATIC body (it stands on the counter / cooktop and is not moved in the task; an assumption) with
  furniture-like contact bits: a raised slab (the dish), `length` x `width`, its top `height` above the support, and a
  low rim (`rim_h` above the top, `rim_t` thick) along the far end and both long sides; the near end is open so that a
  spoon's handle lies across it and overhangs (the handle end is where the spoon is picked up).
  Frame: origin at the centre of the bottom face, +x toward the far (bowl) end, z up.
  Constants: kind "spoon_rest", entity, parts, pos, quat, length, width, height, top_z_world, rim_h, rim_t,
  dish {x_lo, x_hi, y_lo, y_hi} (local, the inside of the rim), near_x (local x of the open end).
  Numbers [E = estimate]: 0.22 x 0.10 m, top 20 mm above its support, rim 8 mm x 4 mm: ceramic spoon rests are ~0.20-0.25
  m long, 0.08-0.12 m wide and 2-3 cm tall (retail listings) [E]; static, so no mass is simulated (a ceramic rest is
  ~0.2-0.3 kg [E]).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv

MOUNT_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
REST_RGBA = "0.93 0.91 0.86 1"
REST: dict[str, Any] = {"length": 0.22, "width": 0.10, "height": 0.020, "rim_h": 0.008, "rim_t": 0.004}


def _pose(ctx):
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    return p0, q0 / np.linalg.norm(q0)


@register("a8_spoon_rest")
def build_spoon_rest(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**REST, **(params or {})}
    L, W, H, rh, rt = (float(d[k]) for k in ("length", "width", "height", "rim_h", "rim_t"))
    p0, q0 = _pose(ctx)
    parts = [("slab", (0.0, 0.0, H / 2), (L / 2, W / 2, H / 2)),
             ("rim_far", (L / 2 - rt / 2, 0.0, H + rh / 2), (rt / 2, W / 2, rh / 2)),
             ("rim_l", (0.0, W / 2 - rt / 2, H + rh / 2), (L / 2, rt / 2, rh / 2)),
             ("rim_r", (0.0, -W / 2 + rt / 2, H + rh / 2), (L / 2, rt / 2, rh / 2))]
    g = [f'<geom name="{name}_{nm}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{REST_RGBA}" {MOUNT_CONTACT}/>'
         for nm, c, h in parts]
    xml = f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  ' + "\n  ".join(g) + "\n</body>"
    const = {"entity": name, "kind": "spoon_rest", "parts": [name], "pos": [float(x) for x in p0],
             "quat": [float(x) for x in q0], "length": L, "width": W, "height": H, "rim_h": rh, "rim_t": rt,
             "top_z_world": float(p0[2] + H),
             "dish": {"x_lo": -L / 2, "x_hi": L / 2 - rt, "y_lo": -W / 2 + rt, "y_hi": W / 2 - rt},
             "near_x": -L / 2, "up_axis": [0, 0, 1], "params": {k: v for k, v in d.items()},
             "refs": ["spoon rests ~0.20-0.25 x 0.08-0.12 m, 2-3 cm tall (retail listings; estimate)"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={},
                       constants={name: const})
