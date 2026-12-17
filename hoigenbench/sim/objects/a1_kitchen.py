"""Small kitchen / household props: `holder_cup` (an open cylindrical holder: a dish rack's
utensil cup, a toothbrush cup, a duster or brush holder) and `cutlery_tray` (a loose cutlery organizer tray with
front-to-back compartments, set inside a drawer). New file; scene.py discovers it. No existing builder changes.

    - name: cup
      type: holder_cup
      on_table: [0.22, 0.18]            # the centre of the cup's base, on the table top
      params: {radius: 0.04, height: 0.12}
    - name: tray
      type: cutlery_tray
      pos: [-0.10, 0.426, 0.7665]       # the centre of the tray's bottom face (inside the drawer box)
      params: {slots: [knife, fork, spoon, teaspoon]}

holder_cup frame: origin at the centre of the base, z up. ONE body: a floor disc (a cylinder `floor` thick) and a wall
of `n_seg` boxes on a ring (inner radius `radius`, thickness `wall`, height `height`). Static by default (`free:
false`: the cup stands in a dish rack / a bathroom caddy and does not move in these tasks; an assumption) with
furniture-like MOUNT contact bits; `free: true` adds a free joint and the props' contact (`mass`). Constants: kind
"holder_cup", entity, parts, pos, quat, radius, height, wall, floor_z_world, rim_z_world, free.
`cross: true` adds a cross divider (2 mm plates, `cross_height` tall from the floor: four compartments, as many
dish-rack cutlery cups have) [C].
Numbers: radius 0.04 m (8 cm inner diameter), height 0.12 m: dish-rack utensil cups and toothbrush cups are ~8-10 cm
across and 11-14 cm tall [E]; wall 2 mm, floor 3 mm (moulded PP) [E] (a task holding thin parts point-down on the
floor sets floor: 0.008: a fork's 1 mm tines tunnelled through 3 mm into the table: thin walls tunnel); 24 segments [C]; mass (free) 0.08 kg [E].

cutlery_tray frame: origin at the centre of the tray's bottom face, x across the compartments (left to right), y front
to back, z up. ONE FREE body (a loose tray rides in a drawer by friction): a floor, four outer walls and the dividers
between `len(slots)` equal compartments running front to back. Props' contact. Constants: kind "cutlery_tray", entity,
parts, size [w, d, h], wall, floor, slots {name: {x_lo, x_hi, y_lo, y_hi} in the tray frame (inner)}, slot_order,
mass, up_axis.
Numbers: 0.33 x 0.34 x 0.05 m: a 4-5 compartment cutlery organizer is ~0.30-0.38 m wide and deep, ~5 cm tall (retail
listings, e.g. 13 x 15 in organizers) [E]; walls 4 mm, dividers 3 mm, floor 3 mm [E]; mass 0.35 kg (PP) [E].
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv

MOUNT_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
PROP_CONTACT = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                'contype="16" conaffinity="17" group="0"')
CUP_RGBA = "0.85 0.85 0.88 1"
TRAY_RGBA = "0.92 0.92 0.90 1"

CUP: dict[str, Any] = {"radius": 0.04, "height": 0.12, "wall": 0.002, "floor": 0.003, "n_seg": 24, "free": False,
                       "mass": 0.08, "cross": False, "cross_height": 0.09}
TRAY: dict[str, Any] = {"width": 0.33, "depth": 0.34, "height": 0.05, "wall": 0.004, "divider": 0.003,
                        "floor": 0.003, "slots": ["knife", "fork", "spoon", "teaspoon"], "mass": 0.35}


def _pose(ctx):
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    return p0, q0 / np.linalg.norm(q0)


@register("holder_cup")
def build_holder_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**CUP, **(params or {})}
    r, H, w, fl, n = float(d["radius"]), float(d["height"]), float(d["wall"]), float(d["floor"]), int(d["n_seg"])
    free = bool(d["free"])
    p0, q0 = _pose(ctx)
    attrs = PROP_CONTACT if free else MOUNT_CONTACT
    m_each = float(d["mass"]) / (n + 1) if free else None
    ms = f' mass="{f(m_each)}"' if free else ""
    g = [f'<geom name="{name}_floor" type="cylinder" pos="0 0 {f(fl / 2)}" size="{f(r + w)} {f(fl / 2)}" '
         f'rgba="{CUP_RGBA}" {attrs}{ms}/>']
    half_t = (r + w / 2) * math.tan(math.pi / n) + 0.0005          # tangential half width (small overlap)
    for k in range(n):
        a = 2 * math.pi * k / n
        c = ((r + w / 2) * math.cos(a), (r + w / 2) * math.sin(a), H / 2)
        q = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
        g.append(f'<geom name="{name}_wall{k:02d}" type="box" pos="{fv(c)}" quat="{fv(q)}" '
                 f'size="{f(w / 2)} {f(half_t)} {f(H / 2)}" rgba="{CUP_RGBA}" {attrs}{ms}/>')
    if d["cross"]:                       # a cross divider: four compartments (dish-rack cutlery cups have them)
        ch = float(d["cross_height"])
        for k, (hx, hy) in enumerate(((r, 0.001), (0.001, r))):
            g.append(f'<geom name="{name}_div{k}" type="box" pos="0 0 {f(fl + ch / 2)}" size="{f(hx)} {f(hy)} {f(ch / 2)}" '
                     f'rgba="{CUP_RGBA}" {attrs}{ms}/>')
    fj = f'<freejoint name="{name}_free"/>' if free else ""
    xml = f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">{fj}\n  ' + "\n  ".join(g) + "\n</body>"
    const = {"entity": name, "kind": "holder_cup", "parts": [name], "pos": [float(x) for x in p0],
             "quat": [float(x) for x in q0], "radius": r, "height": H, "wall": w, "floor": fl,
             "floor_z_world": float(p0[2] + fl), "rim_z_world": float(p0[2] + H), "free": free,
             "mass": float(d["mass"]) if free else None, "up_axis": [0, 0, 1],
             "params": {k: v for k, v in d.items()},
             "refs": ["holder sizes 8-10 cm x 11-14 cm (estimate)", "walls / floor (estimates)"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]},
                       object_frames={name: name} if free else {}, constants={name: const})


@register("cutlery_tray")
def build_cutlery_tray(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**TRAY, **(params or {})}
    W, D, H = float(d["width"]), float(d["depth"]), float(d["height"])
    w, dv, fl = float(d["wall"]), float(d["divider"]), float(d["floor"])
    slots = list(d["slots"])
    n = len(slots)
    p0, q0 = _pose(ctx)
    m = float(d["mass"])
    inner_w = W - 2 * w - (n - 1) * dv
    cw = inner_w / n
    parts = [("floor", (0, 0, fl / 2), (W / 2, D / 2, fl / 2)),
             ("wall_f", (0, -D / 2 + w / 2, H / 2), (W / 2, w / 2, H / 2)),
             ("wall_b", (0, D / 2 - w / 2, H / 2), (W / 2, w / 2, H / 2)),
             ("wall_l", (-W / 2 + w / 2, 0, H / 2), (w / 2, D / 2 - w, H / 2)),
             ("wall_r", (W / 2 - w / 2, 0, H / 2), (w / 2, D / 2 - w, H / 2))]
    slot_c = {}
    x = -W / 2 + w
    for k, s in enumerate(slots):
        slot_c[s] = {"x_lo": x, "x_hi": x + cw, "y_lo": -D / 2 + w, "y_hi": D / 2 - w}
        x += cw
        if k < n - 1:
            parts.append((f"div{k}", (x + dv / 2, 0, H / 2), (dv / 2, D / 2 - w, H / 2)))
            x += dv
    vol = [8 * h[0] * h[1] * h[2] for _, _, h in parts]
    g = [f'<geom name="{name}_{nm}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{TRAY_RGBA}" {PROP_CONTACT} '
         f'mass="{f(m * v / sum(vol))}"/>' for (nm, c, h), v in zip(parts, vol)]
    if d.get("liner", False):
        # opt-in `liner: true` (default off): a 1 mm non-slip liner (massless, last geom) on the floor inside the walls;
        # condim 6 turns on PROP_CONTACT's rolling / torsional friction (1 0.01 0.001), so a round handle laid in the tray stops
        # instead of rolling on (condim 4 has no rolling friction). It touches nothing but what is laid in the tray.
        lt = 0.001
        g.append(f'<geom name="{name}_liner" type="box" pos="{fv((0, 0, fl + lt / 2))}" size="{fv((W / 2 - w, D / 2 - w, lt / 2))}" '
                 f'rgba="0.25 0.25 0.27 1" {PROP_CONTACT.replace(chr(34) + "4" + chr(34), chr(34) + "6" + chr(34), 1)} mass="0"/>')
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}"><freejoint name="{name}_free"/>\n  ' + "\n  ".join(g)
           + "\n</body>")
    const = {"entity": name, "kind": "cutlery_tray", "parts": [name], "size": [W, D, H], "wall": w, "floor": fl,
             "slots": slot_c, "slot_order": slots, "mass": m, "up_axis": [0, 0, 1],
             "params": {k: v for k, v in d.items()},
             "refs": ["cutlery organizer ~0.30-0.38 m x ~5 cm (retail listings; estimate)", "walls / mass (estimates)"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})
