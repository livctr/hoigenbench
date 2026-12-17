"""Task-kit furniture: `counter`, `sink_counter`, `bed`. Static boxes fixed to the world (no joints),
like furniture.py's table and chair, for hoigenbench.taskkit.scenes' templates. Auto-discovered by scene.py.

World frame (CONTRACT.md section 3): z up, +y away from the subject, origin on the floor. `pos` (task.yaml) is the floor
point under the midpoint of the item's FRONT edge (the edge toward the subject), as for the table; `yaw_deg` is not
supported (keep the front toward -y).

counter       a kitchen base cabinet run with a countertop: params width (1.2), depth (0.61 = the countertop incl. its
              front overhang), height (0.91 = the top surface), top_thickness (0.03), overhang (0.025: the top's front
              edge beyond the cabinet face), toe_kick_height (0.10), toe_kick_depth (0.075).
(counter and sink_counter also take support_friction: true, contact_model's sourced object-on-support friction; the
templates set it for every new task, since 2026-11-14.)
sink_counter  the counter with a rectangular basin cut into its top: params as counter + basin [x0, x1, y0, y1]
              (relative to the item's front-edge midpoint; default a 0.50 x 0.40 m basin starting 0.08 m behind the
              front edge), basin_depth (0.20), wall (0.01), cabinet (true; false = roll-under: open below, 4 legs). The faucet is NOT part of it (add the fixtures' `lever` with
              variant faucet, or a spout object, as separate scene items).
bed           a bed frame box with a mattress box on it: params width (0.99: twin), length (1.91), height (0.55 = the
              mattress top), mattress_thickness (0.25), frame_rgba / mattress_rgba. The mattress is RIGID here (a stand-in:
              say so in text.md "Adaptations"); its long side faces the subject (x = width direction along x? no: the
              bed's length runs along x, its long side is the front edge at y = pos.y).

Sources for the default heights (V = number seen on the page, V-cit = seen in a secondary source, U = unverified):
  counter height 0.914 m (36 in): the usual kitchen work-counter height in the NKBA Kitchen Planning Guidelines, quoted
      by several secondary sources (V-cit; the NKBA PDF at kb.nkba.org was not read to the number); depth 24 in base
      cabinets + a 25 in countertop (V-cit); toe kick 3.5-4 in high, 2-3 in deep (V-cit; sources differ).
  vanity / lavatory 0.864 m (34 in): the 2010 ADA Standards 606.3 maximum rim / counter height, knee clearance 27 in at
      8 in deep (U.S. Access Board guide "Chapter 6: Lavatories and Sinks", V-cit); residential vanities 32-36 in (U).
  bed (mattress top) 0.55 m: inside the 16-25 in (0.41-0.64 m) range retail and furniture-design references give for
      floor-to-mattress-top (V-cit: woodbin.com bed design guidelines 16-24 in; mattress retailers 16-25 in, typical
      24-25 in); 0.55 is CHOSEN inside that range near the seated body's popliteal height + soft tissue (0.425 m for the
      SMPL-X neutral, drink_water v2) plus a mattress's sink, so a seated edge-of-bed start is plausible. Twin size
      39 x 75 in (0.99 x 1.91 m) (U: the common US mattress size).
"""
from __future__ import annotations

import numpy as np

from .base import BuildContext, ObjectParts, register
from .furniture import _box, _f, _pos

COUNTER_RGBA = "0.82 0.80 0.76 1"
CABINET_RGBA = "0.55 0.47 0.38 1"
FRAME_RGBA = "0.45 0.33 0.24 1"
MATTRESS_RGBA = "0.90 0.90 0.94 1"
BASIN_RGBA = "0.92 0.93 0.95 1"


def _surface_const(name: str, p, w: float, dep: float, h: float, t: float, kind: str, params: dict | None = None) -> dict:
    x0, y0 = float(p[0]), float(p[1])
    poly = [[x0 - w / 2, y0], [x0 + w / 2, y0], [x0 + w / 2, y0 + dep], [x0 - w / 2, y0 + dep]]
    c = {"entity": name, "kind": kind, "z_top": float(p[2]) + h, "polygon": poly, "thickness": t,
         "z_underside": float(p[2]) + h - t}
    if (params or {}).get("support_friction") is not None:
        # the per-support switch (contact_model SUPPORT_FRICTION: sourced object-on-support friction), read
        # by its hook from constants["_top"]["table"]; only when given, as furniture.py's table
        c["support_friction"] = bool(params["support_friction"])
    return c


def _cabinet(name, w, dep, h, t, overhang, tk_h, tk_d) -> list[str]:
    cab_y0 = overhang                                  # cabinet face behind the top's front edge
    body_h = h - t - tk_h
    g = [_box(f"{name}_cabinet", (0, cab_y0 + (dep - cab_y0) / 2, tk_h + body_h / 2),
              (w / 2, (dep - cab_y0) / 2, body_h / 2), CABINET_RGBA)]
    ky0 = cab_y0 + tk_d
    g.append(_box(f"{name}_plinth", (0, ky0 + (dep - ky0) / 2, tk_h / 2), (w / 2, (dep - ky0) / 2, tk_h / 2),
                  CABINET_RGBA))
    return g


def _counter_params(params: dict) -> tuple:
    return (float(params.get("width", 1.2)), float(params.get("depth", 0.61)), float(params.get("height", 0.91)),
            float(params.get("top_thickness", 0.03)), float(params.get("overhang", 0.025)),
            float(params.get("toe_kick_height", 0.10)), float(params.get("toe_kick_depth", 0.075)))


@register("counter")
def build_counter(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    w, dep, h, t, ov, tkh, tkd = _counter_params(params)
    p = _pos(params.get("pos"), ctx)
    geoms = [_box(f"{name}_top", (0, dep / 2, h - t / 2), (w / 2, dep / 2, t / 2), COUNTER_RGBA)]
    geoms += _cabinet(name, w, dep, h, t, ov, tkh, tkd)
    body = f'<body name="{name}" pos="{_f(*p)}">' + "".join(geoms) + "</body>"
    c = _surface_const(name, p, w, dep, h, t, "counter", params)
    c.update({"overhang": ov, "toe_kick": [tkh, tkd], "front_y": float(p[1])})
    # the work surface doubles as constants["table"] so on_table placement and the rubrics' table helpers work
    return ObjectParts(name=name, worldbody=body, entities={name: [name]}, constants={"_top": {"table": c, "counter": c}})


@register("sink_counter")
def build_sink_counter(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    w, dep, h, t, ov, tkh, tkd = _counter_params(params)
    p = _pos(params.get("pos"), ctx)
    bx0, bx1, by0, by1 = (float(v) for v in params.get("basin", (-0.25, 0.25, 0.08, 0.48)))
    bd = float(params.get("basin_depth", 0.20))
    wall = float(params.get("wall", 0.01))
    if not (-w / 2 < bx0 < bx1 < w / 2 and 0 < by0 < by1 < dep):
        raise ValueError(f"sink_counter {name!r}: basin {params.get('basin')} must lie inside the top")
    zt = h - t / 2
    hx = lambda a, b: ((a + b) / 2, (b - a) / 2)
    geoms = []
    for nm, (x0, x1, y0, y1) in (("front", (-w / 2, w / 2, 0, by0)), ("back", (-w / 2, w / 2, by1, dep)),
                                 ("left", (-w / 2, bx0, by0, by1)), ("right", (bx1, w / 2, by0, by1))):
        (cx, sx), (cy, sy) = hx(x0, x1), hx(y0, y1)
        geoms.append(_box(f"{name}_top_{nm}", (cx, cy, zt), (sx, sy, t / 2), COUNTER_RGBA))
    zb = h - bd
    (cx, sx), (cy, sy) = hx(bx0, bx1), hx(by0, by1)
    geoms.append(_box(f"{name}_basin_bottom", (cx, cy, zb - wall / 2), (sx, sy, wall / 2), BASIN_RGBA))
    zc, sz = (zb + h - t) / 2, (h - t - zb) / 2
    geoms += [_box(f"{name}_basin_front", (cx, by0 + wall / 2, zc), (sx, wall / 2, sz), BASIN_RGBA),
              _box(f"{name}_basin_back", (cx, by1 - wall / 2, zc), (sx, wall / 2, sz), BASIN_RGBA),
              _box(f"{name}_basin_left", (bx0 + wall / 2, cy, zc), (wall / 2, sy, sz), BASIN_RGBA),
              _box(f"{name}_basin_right", (bx1 - wall / 2, cy, zc), (wall / 2, sy, sz), BASIN_RGBA)]
    # cabinet below (cabinet: true), open where the basin hangs: two side carcasses + a back panel; cabinet: false =
    # a roll-under sink (open below, as a seated relocation needs: knee clearance, ADA 606.2 / 306)
    cab_y0 = ov
    body_h = h - t - tkh
    if bool(params.get("cabinet", True)):
        for nm, (x0, x1) in (("left", (-w / 2, bx0 - 0.02)), ("right", (bx1 + 0.02, w / 2))):
            if x1 - x0 > 0.02:
                (cx2, sx2) = hx(x0, x1)
                geoms.append(_box(f"{name}_cabinet_{nm}", (cx2, cab_y0 + (dep - cab_y0) / 2, tkh + body_h / 2),
                                  (sx2, (dep - cab_y0) / 2, body_h / 2), CABINET_RGBA))
        geoms.append(_box(f"{name}_cabinet_back", (0, dep - 0.01, tkh + body_h / 2), (w / 2, 0.01, body_h / 2),
                          CABINET_RGBA))
        ky0 = cab_y0 + tkd
        if tkh > 0:
            geoms.append(_box(f"{name}_plinth", (0, ky0 + (dep - ky0) / 2, tkh / 2), (w / 2, (dep - ky0) / 2, tkh / 2),
                              CABINET_RGBA))
    else:                                              # legs at the four corners, like the table's
        leg = 0.05
        for k, (sx, sy) in enumerate([(-1, 0), (1, 0), (1, 1), (-1, 1)]):
            cx2 = sx * (w / 2 - 0.04 - leg / 2)
            cy2 = 0.04 + leg / 2 if sy == 0 else dep - 0.04 - leg / 2
            geoms.append(_box(f"{name}_leg{k}", (cx2, cy2, (h - t) / 2), (leg / 2, leg / 2, (h - t) / 2), CABINET_RGBA))
    body = f'<body name="{name}" pos="{_f(*p)}">' + "".join(geoms) + "</body>"
    c = _surface_const(name, p, w, dep, h, t, "sink_counter", params)
    P = np.asarray(p, float)
    lo = [P[0] + bx0 + wall, P[1] + by0 + wall, P[2] + zb]
    hi = [P[0] + bx1 - wall, P[1] + by1 - wall, P[2] + h]
    c.update({"overhang": ov, "toe_kick": [tkh, tkd], "front_y": float(p[1]),
              "basin": {"box_world": [lo, hi], "depth": bd, "wall": wall,
                        "rim_polygon": [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]}})
    return ObjectParts(name=name, worldbody=body, entities={name: [name]},
                       constants={"_top": {"table": c, "sink": c}})


@register("bed")
def build_bed(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    w = float(params.get("width", 0.99))           # along y (head-to-foot runs along x)
    L = float(params.get("length", 1.91))
    h = float(params.get("height", 0.55))
    mt = float(params.get("mattress_thickness", 0.25))
    p = _pos(params.get("pos"), ctx)
    fh = h - mt
    geoms = [_box(f"{name}_frame", (0, w / 2, fh / 2), (L / 2, w / 2, fh / 2), params.get("frame_rgba", FRAME_RGBA)),
             _box(f"{name}_mattress", (0, w / 2, fh + mt / 2), (L / 2 - 0.01, w / 2 - 0.01, mt / 2),
                  params.get("mattress_rgba", MATTRESS_RGBA))]
    body = f'<body name="{name}" pos="{_f(*p)}">' + "".join(geoms) + "</body>"
    c = _surface_const(name, p, L, w, h, mt, "bed")
    c.update({"rigid_mattress": True, "length": L, "width": w})
    return ObjectParts(name=name, worldbody=body, entities={name: [name]}, constants={"_top": {"bed": c}})
