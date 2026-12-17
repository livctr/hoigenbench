"""`cooktop` and `burner_knob`: a cooktop slab on the table and a burner knob that starts ON (ADL-086 "Turn off the
burner and turn the pot handle inward", task tasks/burner_off_pot).

cooktop (static, furniture-like; task.yaml `on_table: [x, y]` = the centre of the slab's bottom on the table)
  A glass-ceramic cooktop slab, 0.46 x 0.40 m, 40 mm thick (estimate: a compact 4-burner cooktop; 24 in units are
  ~0.53-0.61 x 0.51 m), with four burner rings drawn on its top (visual only: the burners are not heated); front burners
  0.10 m from the front edge (estimate). Contact like furniture (contype 1). Constants: kind "cooktop", entity,
  top_z (world), polygon (world xy of the top, counter-clockwise), front_y (world y of the front edge), burners
  {name: [x, y, r] world} (front_left, front_right, back_left, back_right).

burner_knob (fixtures.build_knob, the fixtures' rotary knob, with an initial angle)
  The knob of the front-right burner on a horizontal control panel (fixtures "horizontal" variant: a cooktop's knob,
  axis up), started at `q0_deg` (default 150 deg: between the low position at ~210 deg and high at ~90 deg of a gas
  valve, sabaf46 [V]; i.e. "on"). OFF is q = 0 with the fixture's OFF detent over 0-20 deg. Every number of the knob is the fixture's
  (fixtures.KNOB, sources there); this wrapper only sets the hinge's initial position (ObjectParts.init_qpos, applied
  by the composer before the hooks reset) and records q0 and the off band in the constants (burner {q0, off_deg}).
"""
from __future__ import annotations

import math

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv
from . import fixtures as FX

FURN = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'
VIS = 'contype="0" conaffinity="0" group="1"'
COOKTOP = {"width": 0.46, "depth": 0.40, "thickness": 0.04, "burner_inset": 0.10, "burner_dx": 0.12,
           "burner_r": (0.085, 0.07, 0.07, 0.085), "rgba": (0.08, 0.08, 0.09, 1.0)}


@register("cooktop")
def build_cooktop(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**COOKTOP, **(params or {})}
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    W, D, t = float(p["width"]), float(p["depth"]), float(p["thickness"])
    c = pos + np.array([0.0, 0.0, t / 2])
    g = [f'<geom name="{name}_slab" type="box" size="{f(W / 2)} {f(D / 2)} {f(t / 2)}" {FURN} rgba="{fv(p["rgba"])}"/>']
    ins, dx = float(p["burner_inset"]), float(p["burner_dx"])
    bur = {}
    for k, (bn, sx, y) in enumerate((("front_left", -1, -D / 2 + ins), ("front_right", 1, -D / 2 + ins),
                                     ("back_left", -1, D / 2 - ins), ("back_right", 1, D / 2 - ins))):
        r = float(p["burner_r"][k])
        g.append(f'<geom name="{name}_ring_{bn}" type="cylinder" size="{f(r)} 0.0004" '
                 f'pos="{f(sx * dx)} {f(y)} {f(t / 2 + 0.0004)}" {VIS} rgba="0.55 0.20 0.15 0.6"/>')
        bur[bn] = [round(float(c[0] + sx * dx), 6), round(float(c[1] + y), 6), r]
    xml = f'<body name="{name}" pos="{fv(c)}">\n  ' + "\n  ".join(g) + "\n</body>"
    x0, x1, y0, y1 = c[0] - W / 2, c[0] + W / 2, c[1] - D / 2, c[1] + D / 2
    const = {name: {"entity": name, "kind": "cooktop", "top_z": round(float(pos[2] + t), 6),
                    "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "front_y": round(float(y0), 6),
                    "burners": bur, "width": W, "depth": D}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants=const)


@register("burner_knob")
def build_burner_knob(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    params = dict(params or {})
    q0 = math.radians(float(params.pop("q0_deg", 150.0)))
    params.setdefault("panel", "horizontal")
    parts = FX.build_knob(name, params, ctx)
    parts.init_qpos = {**parts.init_qpos, f"{name}_hinge": [q0]}
    c = parts.constants[name]
    c["burner"] = {"q0": q0, "off_deg": 5.0, "detent_deg": float(FX.KNOB["detent_width_deg"]),
                   "note": "q0 = the starting (on) angle; off = q <= off_deg (inside the fixture's OFF detent)"}
    return parts
