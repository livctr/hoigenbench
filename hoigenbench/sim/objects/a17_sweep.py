"""Hand brush and dustpan (ADL-062 "Sweep crumbs off the table", tasks/sweep_crumbs). New file;
scene.py discovers it. Unique type names (prefix a17_). No existing builder changes. The crumbs are sweep_set's
`debris_patch` and the trash is its `trash_bin` (hoigenbench/sim/objects/sweep_set.py), used as they are; the contact
attribute strings below are imported from that module so that the tools meet the crumbs exactly as sweep_set's broom and pan
do (crumbs: contype 2 / conaffinity 3; the bristles and the pan have conaffinity 19, which includes bit 2).

`a17_hand_brush` (logged object `<name>`, entity `<name>`)
    - {name: brush, type: a17_hand_brush, on_table: [0.30, 0.14], yaw_deg: -90}
  A hand brush with an in-line handle, lying bristles down. Frame: the centre of the bristle block's bottom face, z up,
  x along the brush (the handle at +x).
  * Bristle block 0.16 x 0.04 x 0.03 m, RIGID (the bristles' bending is not modelled: the block's lower edge sweeps, as
    sweep_set's broom), BRISTLE_CONTACT (friction 0.8); a wooden back 0.17 x 0.05 x 0.012 m on top; an in-line handle
    (capsule r 12 mm) from the back's +x end, 0.13 m long, at the back's height.
  * 0.30 m overall, 0.12 kg [E: household hand-brush sets list ~28-32 cm brushes of ~100-150 g].
  * Constants: kind "brush", entity, mass, bristles {centre_local, half} (the block), handle {from, to, radius},
    sweep_edge_local (the block's bottom face), refs.

`a17_dustpan` (logged object `<name>`, entity `<name>`)
    - {name: pan, type: a17_dustpan, on_table: [-0.30, 0.14], yaw_deg: 180}
  A hand dustpan lying flat. Frame: the centre of the pan floor's bottom face, z up; the open front (the lip) toward
  local -y, the back wall at +y, the handle sticking out of the back wall's top toward +y.
  * Floor 0.23 x 0.16 m, 2 mm thick (the lip: crumbs ride over it); back wall 0.045 m tall; side walls tapering (as
    sweep_set's lobby pan: a box of half the back's height); handle (capsule r 11 mm) 0.12 m long, horizontal at the back
    wall's top. PAN_CONTACT (friction 0.6).
  * 0.12 kg [E: plastic hand dustpans ~100-150 g; the floor 23 cm wide, E].
  * Constants: kind "dustpan", entity, mass, interior {lo, hi} (local: the space above the floor between the walls),
    lip_local (the front edge's centre, top of the floor), open_side [0, -1, 0], handle {from, to, radius}, refs.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ._a6kit import STEEL, WOOD, box, f, fv
from .base import BuildContext, ObjectParts, register
from .sweep_set import BRISTLE_CONTACT, PAN_CONTACT, TOOL_CONTACT

BRUSH: dict[str, Any] = {"block": (0.16, 0.04, 0.03), "back": (0.17, 0.05, 0.012), "handle_len": 0.13,
                         "handle_r": 0.012, "mass": 0.12}
DUSTPAN: dict[str, Any] = {"width": 0.23, "depth": 0.16, "floor_t": 0.002, "wall_h": 0.045, "wall_t": 0.003,
                           "handle_len": 0.12, "handle_r": 0.011, "mass": 0.12}
BRISTLE_RGBA = "0.80 0.65 0.35 1"
PAN_RGBA = "0.25 0.55 0.75 1"


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    return pos, quat


@register("a17_hand_brush")
def build_hand_brush(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**BRUSH, **(params or {})}
    pos, quat = _pose(ctx)
    bx, by, bz = (float(v) / 2 for v in d["block"])
    kx, ky, kz = (float(v) / 2 for v in d["back"])
    L, r, m = float(d["handle_len"]), float(d["handle_r"]), float(d["mass"])
    zb = 2 * bz + kz
    h0, h1 = np.array([kx, 0.0, zb]), np.array([kx + L, 0.0, zb])
    g = [box(f"{name}_bristles", (0, 0, bz), (bx, by, bz), BRISTLE_CONTACT, BRISTLE_RGBA, 0.25 * m),
         box(f"{name}_back", (0, 0, zb), (kx, ky, kz), TOOL_CONTACT, WOOD, 0.35 * m),
         f'<geom name="{name}_handle" type="capsule" fromto="{fv(h0)} {fv(h1)}" size="{f(r)}" rgba="{WOOD}" '
         f'{TOOL_CONTACT} mass="{f(0.40 * m)}"/>']
    xml = (f'<body name="{name}" pos="{fv(pos + [0, 0, 0.0005])}" quat="{fv(quat)}"><freejoint name="{name}_free"/>'
           + "".join(g) + "</body>")
    c = {"entity": name, "kind": "brush", "mass": m, "up_axis": [0, 0, 1],
         "bristles": {"centre_local": [0.0, 0.0, bz], "half": [bx, by, bz]},
         "handle": {"from": h0.tolist(), "to": h1.tolist(), "radius": r},
         "aabb": [[-kx, -ky, 0.0], [kx + L + r, ky, zb + kz]],
         "refs": ["0.30 m, 0.12 kg hand brush: estimate (retail hand-brush sets)", "rigid bristle block: stand-in"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})


@register("a17_dustpan")
def build_dustpan(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DUSTPAN, **(params or {})}
    pos, quat = _pose(ctx)
    W, D, ft, wh, wt = (float(d[k]) for k in ("width", "depth", "floor_t", "wall_h", "wall_t"))
    L, r, m = float(d["handle_len"]), float(d["handle_r"]), float(d["mass"])
    h0, h1 = np.array([0.0, D / 2, wh - r]), np.array([0.0, D / 2 + L, wh - r])
    g = [box(f"{name}_floor", (0, 0, ft / 2), (W / 2, D / 2, ft / 2), PAN_CONTACT, PAN_RGBA, 0.35 * m),
         box(f"{name}_back", (0, D / 2 - wt / 2, wh / 2), (W / 2, wt / 2, wh / 2), PAN_CONTACT, PAN_RGBA, 0.15 * m),
         box(f"{name}_side_l", (-W / 2 + wt / 2, 0, wh / 4), (wt / 2, D / 2, wh / 4), PAN_CONTACT, PAN_RGBA, 0.05 * m),
         box(f"{name}_side_r", (W / 2 - wt / 2, 0, wh / 4), (wt / 2, D / 2, wh / 4), PAN_CONTACT, PAN_RGBA, 0.05 * m),
         f'<geom name="{name}_handle" type="capsule" fromto="{fv(h0)} {fv(h1)}" size="{f(r)}" rgba="{PAN_RGBA}" '
         f'{PAN_CONTACT} mass="{f(0.40 * m)}"/>']
    xml = (f'<body name="{name}" pos="{fv(pos + [0, 0, 0.0005])}" quat="{fv(quat)}"><freejoint name="{name}_free"/>'
           + "".join(g) + "</body>")
    c = {"entity": name, "kind": "dustpan", "mass": m, "up_axis": [0, 0, 1], "open_side": [0.0, -1.0, 0.0],
         "interior": {"lo": [-W / 2 + wt, -D / 2, ft], "hi": [W / 2 - wt, D / 2 - wt, wh]},
         "lip_local": [0.0, -D / 2, ft], "handle": {"from": h0.tolist(), "to": h1.tolist(), "radius": r},
         "aabb": [[-W / 2, -D / 2, 0.0], [W / 2, D / 2 + L + r, wh]],
         "refs": ["0.23 x 0.16 m, 0.12 kg hand dustpan: estimate", "contact: PAN_CONTACT (sweep_set.py)"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})
