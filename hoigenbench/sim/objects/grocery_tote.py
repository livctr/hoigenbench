"""`grocery_tote`: an open, stiff-walled shopping tote: the rigid stand-in of ADL-020's reusable
grocery bag (the bag's cloth is not the point of the task: taking the carton out of it is).

    - name: tote
      type: grocery_tote
      on_table: [0.15, 0.14]
      params: {}

One free body: a floor and four walls (boxes), visible and colliding, props' contact parameters. Logged object
`<name>` (frame at the floor's centre, z up), entity `<name>`. Constants: kind "tote", inner box (half sizes),
wall height, mass.
Numbers: 0.36 x 0.22 m footprint, 0.20 m walls (a reusable bag is ~0.38 x 0.25 x 0.33 m, its soft sides slump; a
half-gallon carton's top shows above the rim, as in a bag) [E]; 3 mm walls; 0.30 kg [E].
"""
from __future__ import annotations

import numpy as np

from ._a6kit import PROP_CONTACT, box, f, fv
from .base import BuildContext, ObjectParts, register

TOTE = {"length": 0.36, "width": 0.22, "height": 0.20, "wall": 0.003, "mass": 0.30}
RGBA = "0.25 0.45 0.35 1"


@register("grocery_tote")
def build_grocery_tote(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**TOTE, **(params or {})}
    L, Wd, H, t = d["length"], d["width"], d["height"], d["wall"]
    p = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    m = d["mass"]
    area = L * Wd + 2 * (L + Wd) * H
    mf = lambda a: m * a / area                                       # noqa: E731  mass by area
    g = [box(f"{name}_floor", (0, 0, t / 2), (L / 2, Wd / 2, t / 2), PROP_CONTACT, RGBA, mf(L * Wd)),
         box(f"{name}_wall_n", (0, -Wd / 2 + t / 2, H / 2), (L / 2, t / 2, H / 2), PROP_CONTACT, RGBA, mf(L * H)),
         box(f"{name}_wall_f", (0, Wd / 2 - t / 2, H / 2), (L / 2, t / 2, H / 2), PROP_CONTACT, RGBA, mf(L * H)),
         box(f"{name}_wall_l", (-L / 2 + t / 2, 0, H / 2), (t / 2, Wd / 2 - t, H / 2), PROP_CONTACT, RGBA, mf(Wd * H)),
         box(f"{name}_wall_r", (L / 2 - t / 2, 0, H / 2), (t / 2, Wd / 2 - t, H / 2), PROP_CONTACT, RGBA, mf(Wd * H))]
    xml = (f'<body name="{name}" pos="{fv(p)}" quat="{fv(q)}"><freejoint name="{name}_free"/>' + "".join(g)
           + "</body>")
    const = {"entity": name, "kind": "tote", "inner_half": [L / 2 - t, Wd / 2 - t], "floor_z_local": t,
             "wall_height": H, "mass": m, "up_axis": [0, 0, 1]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})
