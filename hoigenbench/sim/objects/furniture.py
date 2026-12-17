"""Furniture builders: `table` and `chair`, static box primitives (sim-core).

Both are fixed to the world (no joints). World frame (CONTRACT.md section 3): z up, +y away from the subject, the
origin on the floor under the midpoint of the table's near edge.

table: params width, depth, height (= z of the top surface), top_thickness, leg (side of the square legs, 0.05),
       leg_inset (0.04), support_friction (optional, default absent = off: sourced object-on-table friction for the
       objects on this table, contact_model "object-on-support friction"). `pos` (default [0, 0, 0]) is the floor point under the midpoint of the near edge, so the top
       spans x in [x0 - w/2, x0 + w/2], y in [y0, y0 + depth]. No apron: the underside is flat at height - thickness.
chair: params seat_height (z of the seat's top), seat_depth, seat_width, seat_thickness (0.04), back (bool),
       back_height (above the seat, 0.45), back_thickness (0.03), leg (0.04). `pos` is the floor point under the
       seat's centre; the subject sits facing +y, the backrest along the seat's -y edge.
"""
from __future__ import annotations

import numpy as np

from .base import BuildContext, ObjectParts, register

FURNITURE_CONTACT = 'condim="3" friction="1.0 0.005 0.0001"'
TABLE_RGBA = "0.62 0.45 0.30 1"
CHAIR_RGBA = "0.30 0.33 0.40 1"


def _f(*v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _pos(params_pos, ctx: BuildContext) -> np.ndarray:
    if ctx is not None and ctx.pos is not None:
        return np.asarray(ctx.pos, float)
    return np.asarray(params_pos if params_pos is not None else [0.0, 0.0, 0.0], float)


def _box(name: str, center, half, rgba: str) -> str:
    return (f'<geom name="{name}" type="box" pos="{_f(*center)}" size="{_f(*half)}" rgba="{rgba}" '
            f'{FURNITURE_CONTACT}/>')


@register("table")
def build_table(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    w = float(params.get("width", 1.2))
    dep = float(params.get("depth", 0.8))
    h = float(params.get("height", 0.74))
    t = float(params.get("top_thickness", 0.03))
    leg = float(params.get("leg", 0.05))
    inset = float(params.get("leg_inset", 0.04))
    p = _pos(params.get("pos"), ctx)
    geoms = [_box(f"{name}_top", (0, dep / 2, h - t / 2), (w / 2, dep / 2, t / 2), TABLE_RGBA)]
    lh = (h - t) / 2
    for k, (sx, sy) in enumerate([(-1, 0), (1, 0), (1, 1), (-1, 1)]):
        cx = sx * (w / 2 - inset - leg / 2)
        cy = inset + leg / 2 if sy == 0 else dep - inset - leg / 2
        geoms.append(_box(f"{name}_leg{k}", (cx, cy, lh), (leg / 2, leg / 2, lh), TABLE_RGBA))
    body = f'<body name="{name}" pos="{_f(*p)}">' + "".join(geoms) + "</body>"
    x0, y0 = float(p[0]), float(p[1])
    polygon = [[x0 - w / 2, y0], [x0 + w / 2, y0], [x0 + w / 2, y0 + dep], [x0 - w / 2, y0 + dep]]  # CCW
    const = {"entity": name, "z_top": float(p[2]) + h, "polygon": polygon, "thickness": t,
             "z_underside": float(p[2]) + h - t, "legs": leg, "leg_inset": inset}
    if params.get("support_friction") is not None:
        # the per-scene switch of contact_model's object-on-support friction: `support_friction:
        # true` in the table's params gives the objects on THIS table their sourced pair friction (contact_model.
        # SUPPORT_MU; explicit object x table pairs). Absent (the default): nothing is recorded, the scene is unchanged.
        const["support_friction"] = bool(params["support_friction"])
    return ObjectParts(name=name, worldbody=body, entities={name: [name]}, constants={"_top": {"table": const}})


@register("chair")
def build_chair(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    zs = float(params.get("seat_height", 0.46))
    sd = float(params.get("seat_depth", 0.45))
    sw = float(params.get("seat_width", 0.46))
    st = float(params.get("seat_thickness", 0.04))
    back = bool(params.get("back", True))
    bh = float(params.get("back_height", 0.45))
    bt = float(params.get("back_thickness", 0.03))
    leg = float(params.get("leg", 0.04))
    p = _pos(params.get("pos"), ctx)
    geoms = [_box(f"{name}_seat", (0, 0, zs - st / 2), (sw / 2, sd / 2, st / 2), CHAIR_RGBA)]
    lh = (zs - st) / 2
    for k, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        geoms.append(_box(f"{name}_leg{k}", (sx * (sw / 2 - leg / 2), sy * (sd / 2 - leg / 2), lh),
                          (leg / 2, leg / 2, lh), CHAIR_RGBA))
    if back:
        geoms.append(_box(f"{name}_back", (0, -sd / 2 + bt / 2, zs + bh / 2), (sw / 2, bt / 2, bh / 2), CHAIR_RGBA))
    body = f'<body name="{name}" pos="{_f(*p)}">' + "".join(geoms) + "</body>"
    x0, y0 = float(p[0]), float(p[1])
    seat_polygon = [[x0 - sw / 2, y0 - sd / 2], [x0 + sw / 2, y0 - sd / 2], [x0 + sw / 2, y0 + sd / 2],
                    [x0 - sw / 2, y0 + sd / 2]]
    const = {"entity": name, "z_seat": float(p[2]) + zs, "seat_polygon": seat_polygon,
             "seat_front_y": y0 + sd / 2, "back_front_y": (y0 - sd / 2 + bt) if back else None}
    return ObjectParts(name=name, worldbody=body, entities={name: [name]}, constants={"_top": {"chair": const}})
