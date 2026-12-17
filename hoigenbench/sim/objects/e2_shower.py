"""Alcove tub and shower curtain (2026-11-21; task close_shower_curtain ADL-040).

`shower_tub`: a rigid alcove tub. Frame: origin on the floor below the middle of the front wall's OUTER face, +y into
  the tub, +x to the right. The front wall is a box (y 0..wall, z 0..rim - wall/2) under a CYLINDER of radius wall/2 along
  its top (a rounded rim, top at `rim`): a flex meets boxes and capsules only at its vertices, so a cloth draped over a
  thin box or capsule edge drops through between vertices, while a cylinder holds it (A32 F1). The tub floor, the alcove's
  back wall and the two end walls (to `end_walls` m) are boxes (large faces: vertex contact is enough there).
  Params: length 1.52, width 0.76 (outer, front face to the back wall), rim 0.38, wall 0.08, floor 0.06, end_walls 2.0,
  end_t 0.10, cover_top 1.90, cover_y [-0.25, 0.30]; rod_y 0.04, rod_z 1.98, rod_r 0.0125: the shower rod, body `rod`,
  VISUAL only (contype 0: the curtain hangs from its rings, which slide on passive joints along the rod's axis).
  Constants (top-level `tub`): entity, far_wall_x (inner face of the right end wall), inner_x, inner_y (inner face of the
  front wall), back_y, rim_z, cover_polygon_xz (the long side from the rim to cover_top), cover_y (the depth band of
  curtain counted as covering), floor_z.
`e2_shower_curtain`: the `a38_curtain_panel` (hoigenbench/sim/objects/a38_curtain.py: an a32_cloth sheet on passive
  sliding rings, object-internal ring connects, 1.5 cm pinch zone near the top of the leading edge) with one extra
  start-shape option: `kink: [z_kink, deg]` swings the cloth below height z_kink outward (-y) by deg about a horizontal
  line, column by column (lengths along and across the sheet are kept), so a curtain hung over a tub's front wall starts
  with its lower part OUTSIDE the tub instead of through the rim. The task's init_settle_s settles it against the tub.
  Every other parameter and constant is a38_curtain_panel's (centre_x = the lead ring's stop: here the far end bracket).
The a38 module is not edited; this module calls its pure helpers and repeats its builder body with the kinked start.
Fix (2026-11-21): cylinders are oriented by `zaxis="1 0 0"`, not `euler="0 90 0"`: the scene compiler uses
angle="radian", so the euler form turned the rim 90 rad (116.6 deg) in the task env (a slanted bar rising to z 0.68 at
the left end, the cause of taskcheck's "objects rest" failure) while E2's degree-based rigs had it level.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from .a38_curtain import PANEL_DEFAULTS, panel_material, panel_vertices

FURN = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1"'
TUB_DEFAULTS: dict[str, Any] = {"length": 1.52, "width": 0.76, "rim": 0.38, "wall": 0.08, "floor": 0.06,
                                "end_walls": 2.0, "end_t": 0.10, "cover_top": 1.90, "cover_y": [-0.25, 0.30],
                                "rod_y": 0.04, "rod_z": 1.98, "rod_r": 0.0125}


def _f(x: float) -> str:
    return f"{x:.5f}"


@register("shower_tub")
def build_shower_tub(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**TUB_DEFAULTS, **(params or {})}
    Lx, Wy, rim, w, fl = (float(p[k]) for k in ("length", "width", "rim", "wall", "floor"))
    H, et = float(p["end_walls"]), float(p["end_t"])
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    r = w / 2
    hx = Lx / 2

    def box(nm, c, s, rgba="0.93 0.93 0.91 1"):
        return (f'<geom name="{name}_{nm}" type="box" pos="{_f(c[0])} {_f(c[1])} {_f(c[2])}" '
                f'size="{_f(s[0])} {_f(s[1])} {_f(s[2])}" {FURN} rgba="{rgba}"/>')

    g = (box("front", (0, r, (rim - r) / 2), (hx, r, (rim - r) / 2))
         + f'<geom name="{name}_rim" type="cylinder" pos="0 {_f(r)} {_f(rim - r)}" zaxis="1 0 0" size="{_f(r)} {_f(hx)}" '
           f'{FURN} rgba="0.93 0.93 0.91 1"/>'
         + box("floor", (0, (w + Wy) / 2, fl / 2), (hx, (Wy - w) / 2, fl / 2))
         + box("back", (0, Wy + et / 2, H / 2), (hx + et, et / 2, H / 2), "0.85 0.86 0.84 1")
         + box("end_l", (-hx - et / 2, Wy / 2, H / 2), (et / 2, Wy / 2, H / 2), "0.85 0.86 0.84 1")
         + box("end_r", (hx + et / 2, Wy / 2, H / 2), (et / 2, Wy / 2, H / 2), "0.85 0.86 0.84 1"))
    xml = (f'<body name="{name}" pos="{_f(o[0])} {_f(o[1])} {_f(o[2])}">{g}</body>'
           f'<body name="rod" pos="{_f(o[0])} {_f(o[1] + float(p["rod_y"]))} {_f(o[2] + float(p["rod_z"]))}"><geom name="rod_g" '
           f'type="cylinder" zaxis="1 0 0" size="{_f(float(p["rod_r"]))} {_f(hx)}" contype="0" conaffinity="0" '
           'rgba="0.75 0.75 0.78 1"/></body>')
    X = lambda x: float(o[0] + x)
    Y = lambda y: float(o[1] + y)
    const = {"_top": {"tub": {
        "entity": name, "far_wall_x": X(hx), "inner_x": [X(-hx), X(hx)], "inner_y": Y(w), "back_y": Y(Wy),
        "rim_z": float(o[2] + rim), "floor_z": float(o[2] + fl), "front_y": Y(0.0),
        "cover_polygon_xz": [[X(-hx), rim], [X(hx), rim], [X(hx), float(p["cover_top"])], [X(-hx), float(p["cover_top"])]],
        "cover_y": [Y(float(p["cover_y"][0])), Y(float(p["cover_y"][1]))],
        "builder": "shower_tub", "sources": "60 x 30 in alcove tub, 15 in rim (estimate, U); rounded rim = cylinder"}}}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], "rod": ["rod"]}, constants=const)


def kinked(X: np.ndarray, z_kink: float, deg: float) -> np.ndarray:
    """Swing every vertex below z_kink outward (-y) by deg about the horizontal x line through its column's point at
    z_kink: the start shape stays a rigid rotation per column (lengths kept)."""
    X = X.copy()
    a = np.radians(float(deg))
    below = X[:, 2] < z_kink
    dv = z_kink - X[below, 2]
    X[below, 1] -= dv * np.sin(a)
    X[below, 2] = z_kink - dv * np.cos(a)
    return X


@register("e2_shower_curtain")
def build_shower_curtain(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    from .a32_cloth import build_a32_cloth
    params = dict(params or {})
    kink = params.pop("kink", None)
    p = {**PANEL_DEFAULTS, **params}
    W, R = float(p["width"]), int(p["rings"])
    sgn = 1.0 if p["side"] == "left" else -1.0
    if p["side"] not in ("left", "right"):
        raise ValueError("e2_shower_curtain side must be left or right")
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    x_c, y_rod, z_rod = float(pos[0]), float(pos[1]), float(pos[2])
    ow = float(p["open_width"])
    x_outer = x_c - sgn * ow / 2
    hem_z = z_rod - float(p["hem_drop"])
    mat = panel_material(name, p, pos)
    u, v, cprm = mat["u"], mat["v"], mat["cprm"]
    seg = W / (R - 1)
    X = panel_vertices(p, pos, u, v)
    if kink:
        X = kinked(X, float(kink[0]), float(kink[1]))
    fctx = BuildContext(table_top_z=ctx.table_top_z, pos=np.array([x_c, y_rod, 1.0]))
    cprm.update(initial="vertices", vertices=X.tolist())
    parts = build_a32_cloth(name, dict(cprm), fctx)
    top = np.where(np.abs(v) < 1e-6)[0]
    ring_v = [int(top[np.argmin(np.abs(u[top] - r * seg))]) for r in range(R)]
    x_lo = min(x_outer - sgn * float(p["rod_end_margin"]), float(p["centre_x"]))
    x_hi = max(x_outer - sgn * float(p["rod_end_margin"]), float(p["centre_x"]))
    rings, conn, ring_bodies = "", "", []
    wb = parts.worldbody
    for r in range(R):
        x0 = float(X[ring_v[r], 0])
        bn = f"{name}_ring{r}"
        ring_bodies.append(bn)
        rings += (f'<body name="{bn}" pos="{_f(x0)} {_f(X[ring_v[r], 1])} {_f(hem_z)}"><site name="{bn}_s" size="0.002"/>'
                  f'<joint name="{bn}" type="slide" axis="1 0 0" frictionloss="{float(p["ring_frictionloss"]):g}" '
                  f'damping="{float(p["ring_damping"]):g}" range="{_f(x_lo - x0)} {_f(x_hi - x0)}"/>'
                  f'<geom name="{bn}_g" type="cylinder" size="0.018 0.003" zaxis="1 0 0" mass="{float(p["ring_mass"]):g}" '
                  f'contype="0" conaffinity="0" rgba="0.7 0.6 0.4 1"/></body>')
        conn += (f'<connect name="{bn}_clip" site1="{bn}_s" site2="{name}_v{r}" solref="0.004 1" '
                 f'solimp="0.99 0.999 0.001"/>')
        vb = f'{name}_{ring_v[r]}'
        wb, n = re.subn(rf'(<body name="{re.escape(vb)}" pos="[^"]*">)',
                        lambda mo, r=r: mo.group(1) + f'<site name="{name}_v{r}" size="0.002"/>', wb)
        if n != 1:
            raise RuntimeError(f"e2_shower_curtain: vertex body {vb} not found once")
    parts.worldbody = wb + rings
    parts.equality = parts.equality + conn
    parts.entities[f"{name}_rings"] = ring_bodies
    C = parts.constants[name]
    lm = C["landmarks"]
    lm["lead"] = [int(i) for i in lm["hem_x1"]]
    lm["header"] = [int(i) for i in lm["hem_y1"]]
    lm["hem"] = [int(i) for i in lm["hem_y0"]]
    C["ring_entities"] = [f"{name}_rings"]
    C["curtain"] = {"side": p["side"], "sign": sgn, "x_outer": x_outer, "x_lead0": float(X[ring_v[-1], 0]),
                    "centre_x": float(p["centre_x"]), "rod_z": z_rod, "rod_y": y_rod, "hem_z": hem_z,
                    "ring_bodies": ring_bodies, "ring_vertices": ring_v, "rings": R, "open_width": ow,
                    "ring_frictionloss": float(p["ring_frictionloss"]), "ring_damping": float(p["ring_damping"]),
                    "ring_mass": float(p["ring_mass"]), "pinch_drop": float(p["pinch_drop"]),
                    "pinch_inset": float(p["pinch_inset"]), "kink": kink, "builder": "e2_shower_curtain",
                    "sources": "a38_curtain_panel + kinked start; ring drag estimate; "
                               "calibrated on offline rigs"}
    return parts
