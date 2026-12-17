"""`a33_backpack` (ADL-089 "Fill a water bottle and pack it in a backpack"): a packed daypack
standing upright, as one rigid free body, with a side pocket for a water bottle. Rigid stand-in (tasks/bottle_backpack
text.md, adaptations): the fabric and the elastic of the pocket are not modelled; the pocket is an open-top rigid
sleeve (a "holster") a little wider than the bottle, so the bottle must be lifted over its rim, lowered in and let go.

    - {name: backpack, type: a33_backpack, on_table: [x, y], yaw_deg: 0}

Frame: base centre on the support, z up. The pack's width (shoulder to shoulder) runs along local y, its depth (front to
back) along local x. The side pocket is on the -y side panel, so with yaw 0 it faces the person (-y in the scene).
The pocket is a child body `<name>_pocket` without a joint (rigidly part of the pack: ordinary MJCF composition, no
equality). Entities: `<name>` (pack + pocket, one entity). Logged object `<name>` (frame = base centre).
Constants (objects.<name>): pocket = {centre_local (axis foot, on the pocket floor's top), axis (local z), r_in, depth,
floor_z_local, rim_z_local}, so a rubric can test "inside the pocket" in the pack's own frame.

Numbers ([U] unverified, [E] estimate, [C] chosen):
* pack 0.28 W x 0.15 D x 0.40 H m, 1.5 kg: a small daypack (~16-18 L; daypacks are sold as 15-25 L, ~40-45 cm tall,
  25-30 cm wide) with a few things in it [E / U, retail listings]. Box body: the fabric's give is dropped (stand-in).
* side pocket: inner radius 38 mm = a 68 mm bottle + 4 mm radial clearance [C: a rigid sleeve must clear the bottle; a
  real elastic pocket grips it], 0.10 m deep from its floor to its rim [E: daypack side pockets 10-18 cm deep], floor
  20 mm above the pack's base [E], wall 3 mm, 16 sides (the bottle builder's ring of boxes).
* friction 1.0 on every pack geom (the scene's support rule, AUTHORING / r5_common 7: object-on-table 1.0 today).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._geom import f, fv, ring_of_boxes
from .base import BuildContext, ObjectParts, register

PACK: dict[str, Any] = {
    "size": (0.15, 0.28, 0.40),        # local x (depth), y (width), z (height) [E]
    "mass": 1.5,                       # kg [E]
    "pocket_r_in": 0.038,              # m [C]
    "pocket_depth": 0.10,              # m, floor top to rim [E]
    "pocket_floor_z": 0.020,           # m above the pack's base [E]
    "pocket_wall": 0.003, "pocket_floor_t": 0.004, "pocket_sides": 16,
    "pocket_x": 0.0,                   # m, along the pack's depth (centred on the side panel)
    "rgba": (0.20, 0.33, 0.52, 1.0), "pocket_rgba": (0.15, 0.25, 0.40, 1.0),
}
PACK_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'


@register("a33_backpack")
def build_backpack(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**PACK, **(params or {})}
    sx, sy, sz = (float(v) for v in p["size"])
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    m = float(p["mass"])
    r_in, depth, wall = float(p["pocket_r_in"]), float(p["pocket_depth"]), float(p["pocket_wall"])
    zf, tf, n = float(p["pocket_floor_z"]), float(p["pocket_floor_t"]), int(p["pocket_sides"])
    # pocket axis: touching the -y panel from outside (its ring's inner surface is r_in from the axis)
    cy = -(sy / 2 + wall + r_in)
    cx = float(p["pocket_x"])
    # inertia of the box (the pocket's few grams of plastic in the stand-in are lumped into the pack's mass)
    I = (m * (sy ** 2 + sz ** 2) / 12, m * (sx ** 2 + sz ** 2) / 12, m * (sx ** 2 + sy ** 2) / 12)
    ring = ring_of_boxes(f"{name}_pocket_wall", (r_in, tf), (r_in, tf + depth), wall, n,
                         f'{PACK_CONTACT} rgba="{fv(p["pocket_rgba"])}"', extend=0.0)
    floor = (f'<geom name="{name}_pocket_floor" type="cylinder" size="{f(r_in + wall)} {f(tf / 2)}" '
             f'pos="0 0 {f(tf / 2)}" {PACK_CONTACT} rgba="{fv(p["pocket_rgba"])}"/>')
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(sz / 2)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
           f'  <geom name="{name}_pack" type="box" size="{fv((sx / 2, sy / 2, sz / 2))}" pos="0 0 {f(sz / 2)}" '
           f'{PACK_CONTACT} rgba="{fv(p["rgba"])}"/>\n'
           f'  <body name="{name}_pocket" pos="{fv((cx, cy, zf))}">\n    ' + floor + "\n    "
           + "\n    ".join(ring) + "\n  </body>\n</body>")
    const = {"entity": name, "kind": "backpack", "builder": "a33_backpack", "size": [sx, sy, sz], "mass": m,
             "half_extents": [sx / 2, sy / 2, sz / 2],
             "pocket": {"centre_local": [cx, cy, zf + tf], "axis_local": [0.0, 0.0, 1.0], "r_in": r_in,
                        "depth": depth, "floor_z_local": zf + tf, "rim_z_local": zf + tf + depth, "wall": wall},
             "refs": ["daypacks 15-25 L, ~40-45 cm tall, 25-30 cm wide (retail listings) [U]",
                      "side pockets 10-18 cm deep (listings) [E]", "pocket clearance 4 mm [C]"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name, f"{name}_pocket"]},
                       object_frames={name: name}, constants={name: const})
