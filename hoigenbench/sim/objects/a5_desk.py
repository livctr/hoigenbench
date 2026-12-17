"""Desk objects for ADL-097 "Sharpen a pencil" (tasks/sharpen_pencil; 2026-11-14).

Three builders (unique type names; scene.py discovers this module automatically):

`hex_pencil`: a wood-cased hexagonal pencil with a DULL conical point, one rigid convex mesh.
  * 6.9 mm across the flats (7.97 mm across the corners), 175 mm long (a used pencil; a new #2 pencil is 7.5 in =
    190 mm long), mass 6.0 g. The catalog's pencil entry (hoigenbench/grasp/catalog.yaml `pencil`: 7.4 mm section,
    6.5 g for 175-200 mm) is scaled to 175 mm. Dimensions are estimates: no product sheet has been opened.
  * The point is a cone of half-angle `cone_half_deg` 7 deg ending in a rounded tip, a sphere of `tip_radius` 1.8 mm (a worn,
    blunt point; a fresh point is a few tenths of a mm, estimate). Only the smooth tip sphere touches the sharpener's
    12 deg cone: a slimmer pencil cone keeps the hexagonal shoulder in the bore's cylindrical guide, so no hexagon
    meets a faceted cone (that interlock locked the pencil solid in rig v1). The sphere touches the cone on a circle of
    radius ~1.76 mm.
  * Frame: the pencil's centre on its axis; +x = towards the point. Constants give `tip_local` (the point) and
    `end_local` (the back end).
  * Contact: friction 0.4 (sliding), torsional 3e-4 m, rolling 3e-5 m. 0.4 sits inside the wood-on-metal and
    wood-on-plastic dry range of 0.2-0.6 (engineering handbooks, e.g. Engineering ToolBox "Friction coefficients"; U).
    The torsional length is derived as about 2/3 x mu x a for a ~1 mm contact patch (Hertzian estimate), instead of
    the props' default 0.01 m, which would make torsional friction dominate a 4 mm-radius pencil 6x. MuJoCo takes the
    larger value per pair, so the pencil-bore pair uses these values. Against skin the contact model's skin law
    applies, as for every prop.
  * `in_cup`: {xy, inner_radius, floor, rim, lean_deg_dir}. The builder then computes a resting pose standing in the
    pen cup at xy, point up: the back end on the cup floor at the far wall, the body leaning on the rim towards
    `lean_deg_dir` (deg, world yaw of the lean). `pos` / `on_table` are then ignored.

`pencil_sharpener_bore`: a hand-held canister sharpener with a shavings cup. No moving parts, as in the product.
  * The housing is 60 x 36 x 30 mm, 2 mm walls, mass 20 g. These are the catalog's estimates
    (`pencil_sharpener_handheld`, "60 x 36 x 30 mm, 20 g").
  * Its bore enters from the +x face at height 15 mm. Along the bore, from the opening:
    - a 2 mm entry chamfer, radius 5.6 -> 4.4 mm;
    - an 8 mm cylindrical guide, radius 4.4 mm (pencils up to ~8 mm across the corners; 0.4 mm radial clearance,
      estimate);
    - a cone of half-angle 12 deg down to a 0.3 mm apex hole.
  * The bore walls are 12-sided rings of 3 mm boxes (thick enough that a fast-moving 6 g pencil cannot tunnel through, rig v3); friction as the pencil (0.4; the blade is steel, the body plastic).
    The blade is drawn on one cone facet (visual only, contype 0).
  * **No cutting.** The pencil turns against real contact friction in the cone. The shaving, the advance of the pencil
    into the cone and the new point are NOT modelled (tasks/sharpen_pencil/source/feasibility.md).
  * Frame: the centre of the bottom face, z up, the bore axis along -x from the opening at x = +30 mm. Constants:
    `bore` {opening_local, axis_local (into the sharpener), guide_end_depth, cone_end_depth, radius, cone_half_deg},
    `cutting_sense` (+1: the blade cuts when the pencil turns clockwise seen from its back end, i.e. right-handed
    about the bore axis pointing into the sharpener; the usual right-hand sharpener, estimate).

`pen_cup`: an open cylindrical desk cup (16-sided wall of boxes, a floor plate and six feet).
  * Inner radius 35 mm, inner height 100 mm, 3 mm walls, mass 0.25 kg (a ceramic desk cup; estimates).
  * Frame: the centre of the base, z up. Constants: `inner_radius`, `floor_z`, `rim_z`, `interior_profile`.

Bitmasks: contype 16 / conaffinity 17 for all three (remote.py's prop class). They meet the body, the table and
furniture (contype 1), and each other.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, ring_of_boxes

BITS = 'contype="16" conaffinity="17"'
WOOD = 'condim="4" friction="0.4 0.0003 0.00003" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
# the pencil's tip sphere and the bore walls: stiffer impedance (as the towel's flex: a 6 g body
# under the props' solimp sinks ~0.5 mm radially into the cone at 5 N push; rig v2 2026-11-14)
WOOD_STIFF = 'condim="4" friction="0.4 0.0003 0.00003" solref="0.004 1" solimp="0.99 0.999 0.001" solmix="10"'
PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'

PENCIL: dict[str, Any] = {"across_flats": 0.0069, "length": 0.175, "mass": 0.006, "cone_half_deg": 7.0,
                          "tip_radius": 0.0018, "rgba": (0.95, 0.75, 0.10, 1.0)}
SHARPENER: dict[str, Any] = {"size": (0.060, 0.036, 0.030), "wall": 0.002, "mass": 0.020, "bore_z": 0.015,
                             "chamfer_r": 0.0056, "chamfer_len": 0.002, "guide_r": 0.0044, "guide_len": 0.008,
                             "cone_half_deg": 12.0, "apex_r": 0.0003, "ring_t": 0.003, "n_sides": 12,
                             "rgba": (0.20, 0.45, 0.85, 1.0)}
PEN_CUP: dict[str, Any] = {"inner_radius": 0.035, "inner_height": 0.100, "wall": 0.003, "floor": 0.005,
                           "mass": 0.25, "n_sides": 16, "rgba": (0.55, 0.30, 0.25, 1.0)}

Q_Y_MINUS_90 = (math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0)       # maps local z to parent -x


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qrot(q, v):
    """Rotate v by the unit quaternion q (w, x, y, z)."""
    w, u = float(q[0]), np.asarray(q[1:], float)
    v = np.asarray(v, float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def pencil_dims(params: dict | None) -> dict:
    p = {**PENCIL, **(params or {})}
    L, af = float(p["length"]), float(p["across_flats"])
    a = math.radians(float(p["cone_half_deg"]))
    rc = af / math.sqrt(3.0)                       # circumradius of the hexagon
    rho = float(p["tip_radius"])
    # the cone runs from the flats' apothem at the shoulder x_c to tangency with the tip sphere (radius rho); the
    # sphere's front is the point (x = L/2)
    s_c = (af / 2 - rho / math.cos(a)) / math.tan(a)           # shoulder -> sphere centre (along the axis)
    cone_len = s_c + rho
    return {"p": p, "L": L, "af": af, "rc": rc, "cone_len": cone_len, "x_c": L / 2 - cone_len, "a": a, "rho": rho,
            "x_s": L / 2 - rho}


def pencil_vertices(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """(hexagonal prism, visual point cone) vertices. The cone's collision is the tip sphere (smooth, so the pencil
    turns in the faceted bore without a polygon-in-polygon interlock; rig 2026-11-14 v1 locked solid)."""
    prism = []
    for x in (-d["L"] / 2, d["x_c"]):
        for k in range(6):
            th = math.pi / 6 + k * math.pi / 3     # corners at 30 + 60 k deg, so two flats are horizontal
            prism.append((x, d["rc"] * math.cos(th), d["rc"] * math.sin(th)))
    cone = []
    r_end = d["rho"] * math.cos(d["a"])            # tangency circle with the sphere
    x_end = d["x_s"] + d["rho"] * math.sin(d["a"])
    for k in range(24):
        th = 2 * math.pi * k / 24
        cone.append((d["x_c"], d["af"] / 2 * math.cos(th), d["af"] / 2 * math.sin(th)))
        cone.append((x_end, r_end * math.cos(th), r_end * math.sin(th)))
    return np.asarray(prism), np.asarray(cone)


def pencil_pose_in_cup(d: dict, cup: dict, z_table: float) -> tuple[np.ndarray, np.ndarray]:
    """Resting pose (pos of the pencil centre, quat) standing point-up in a cup: back end on the floor at the far
    wall, leaning on the near rim edge (solved in the vertical plane of the lean)."""
    R, zf, zr = float(cup["inner_radius"]), float(cup["floor"]), float(cup["rim"])
    r = d["af"] / 2 + 0.0003                       # apothem + 0.3 mm so nothing starts in penetration
    rc = d["rc"]
    th = math.radians(30.0)
    if cup.get("point_down"):                      # opt-in (sharpen_pencil v4): standing point-down, the tip sphere
        return _pencil_down_in_cup(d, cup, z_table, R, zf, zr, r)   # in the far floor corner, leaning on the near rim
    for _ in range(60):                            # fixed point: the line from the back end that clears the rim by r
        Bs, Bz = -(R - rc * math.cos(th)), zf + rc * math.sin(th) + 0.0003
        ws, wz = R - Bs, zr - Bz
        # perpendicular distance from the rim point to the axis line (direction (sin th, cos th)) equals r
        dist = ws * math.cos(th) - wz * math.sin(th)
        th += 0.5 * (dist - r) / math.hypot(ws, wz)
    u = np.array([math.sin(th), math.cos(th)])
    centre_s, centre_z = Bs + u[0] * d["L"] / 2, Bz + u[1] * d["L"] / 2
    yaw = math.radians(float(cup.get("lean_deg_dir", -90.0)))
    dh = np.array([math.cos(yaw), math.sin(yaw)])
    xy = np.asarray(cup["xy"], float) + dh * centre_s
    pos = np.array([xy[0], xy[1], z_table + centre_z])
    # orientation: pencil +x along (dh * sin th, cos th); built as yaw about z, then pitch about the new y
    pitch = -(math.pi / 2 - th)                    # rotate +x up towards +z by (90 - th)
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    qy = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
    return pos, _qmul(qz, qy)


def _pencil_down_in_cup(d, cup, z_table, R, zf, zr, r):
    """Point-down resting pose (pos of the pencil centre, quat): the tip sphere touches the cup floor at the far wall,
    the prism leans on the near rim edge (the same fixed point as the point-up case, solved from the sphere centre)."""
    rho = d["rho"]
    th = math.radians(30.0)
    Bs, Bz = -(R - rho), zf + rho + 0.0003
    for _ in range(80):
        ws, wz = R - Bs, zr - Bz
        dist = ws * math.cos(th) - wz * math.sin(th)
        th += 0.5 * (dist - r) / math.hypot(ws, wz)
    yaw = math.radians(float(cup.get("lean_deg_dir", -90.0)))
    dh = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    u = dh * math.sin(th) + np.array([0.0, 0.0, 1.0]) * math.cos(th)          # bottom (tip) -> top (back end)
    xy = np.asarray(cup["xy"], float)
    B = np.array([xy[0], xy[1], z_table]) + dh * Bs + np.array([0.0, 0.0, Bz])
    pos = B + u * d["x_s"]
    x = -u                                                                     # pencil +x (towards the tip) points down
    y = np.cross([0.0, 0.0, 1.0], dh); y /= np.linalg.norm(y)
    Rm = np.stack([x, y, np.cross(x, y)], 1)
    w = math.sqrt(max(1e-12, 1.0 + Rm[0, 0] + Rm[1, 1] + Rm[2, 2])) / 2
    q = np.array([w, (Rm[2, 1] - Rm[1, 2]) / (4 * w), (Rm[0, 2] - Rm[2, 0]) / (4 * w), (Rm[1, 0] - Rm[0, 1]) / (4 * w)])
    return pos, q / np.linalg.norm(q)


@register("hex_pencil")
def build_hex_pencil(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = pencil_dims(params)
    p = d["p"]
    if p.get("in_cup"):
        pos, quat = pencil_pose_in_cup(d, p["in_cup"], float(ctx.table_top_z or 0.0))
    else:
        pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float) + [0, 0, d["af"] / 2]
        quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    m, L, rc = float(p["mass"]), d["L"], d["rc"]
    I = (m * rc ** 2 / 2, m * (3 * rc ** 2 + L ** 2) / 12, m * (3 * rc ** 2 + L ** 2) / 12)
    prism, cone = pencil_vertices(d)
    assets = (f'<mesh name="{name}_mesh" vertex="{fv(prism.ravel())}"/>'
              f'<mesh name="{name}_cone_mesh" vertex="{fv(cone.ravel())}"/>')
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 0" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
           f'  <geom name="{name}_body" type="mesh" mesh="{name}_mesh" {WOOD} {BITS} rgba="{fv(p["rgba"])}"/>\n'
           f'  <geom name="{name}_cone" type="mesh" mesh="{name}_cone_mesh" contype="0" conaffinity="0" mass="0" '
           f'rgba="0.85 0.70 0.50 1"/>\n'
           f'  <geom name="{name}_tip" type="sphere" size="{f(d["rho"])}" pos="{f(d["x_s"])} 0 0" {WOOD_STIFF} {BITS} '
           f'mass="0" rgba="0.15 0.15 0.15 1"/>\n'
           f'</body>')
    c = {"entity": name, "kind": "pencil", "axis_local": [1.0, 0.0, 0.0], "length": L,
         "across_flats": d["af"], "across_corners": round(2 * rc, 6), "mass": m,
         "cone_half_deg": float(p["cone_half_deg"]), "tip_radius": float(p["tip_radius"]),
         "tip_local": [L / 2, 0.0, 0.0], "end_local": [-L / 2, 0.0, 0.0], "cone_start_x": round(d["x_c"], 6), "tip_sphere_x": round(d["x_s"], 6),
         "friction": 0.4}
    return ObjectParts(name=name, assets=assets, worldbody=xml, entities={name: [name]},
                       object_frames={name: name}, constants={name: c})


def sharpener_dims(params: dict | None) -> dict:
    p = {**SHARPENER, **(params or {})}
    a = math.radians(float(p["cone_half_deg"]))
    guide_end = float(p["chamfer_len"]) + float(p["guide_len"])
    cone_end = guide_end + (float(p["guide_r"]) - float(p["apex_r"])) / math.tan(a)
    return {"p": p, "a": a, "guide_end": guide_end, "cone_end": cone_end}


@register("pencil_sharpener_bore")
def build_pencil_sharpener_bore(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = sharpener_dims(params)
    p = d["p"]
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    lx, ly, lz = (float(v) / 2 for v in p["size"])
    if p.get("stand"):     # opt-in (sharpen_pencil v4): stood on its back end, hole up; pos = the footprint centre
        qs = np.array([math.cos(-math.pi / 4), 0.0, math.sin(-math.pi / 4), 0.0])       # local +x (hole) -> +z
        pos = pos + _qrot(quat, np.array([lz, 0.0, lx + 0.0002]))
        quat = _qmul(quat, qs)
    t, zb = float(p["wall"]), float(p["bore_z"])
    h = float(p["chamfer_r"])                      # half-width of the square opening in the front plate
    g = f'{WOOD} {BITS} rgba="{fv(p["rgba"])}"'
    boxes = [  # (name, centre, half-size): housing plates
        ("bottom", (0, 0, t / 2), (lx, ly, t / 2)), ("top", (0, 0, 2 * lz - t / 2), (lx, ly, t / 2)),
        ("side_l", (0, ly - t / 2, lz), (lx, t / 2, lz - t)), ("side_r", (0, -ly + t / 2, lz), (lx, t / 2, lz - t)),
        ("back", (-lx + t / 2, 0, lz), (t / 2, ly - t, lz - t)),
        ("front_l", (lx - t / 2, (ly - t + h) / 2, lz), (t / 2, (ly - t - h) / 2, lz - t)),
        ("front_r", (lx - t / 2, -(ly - t + h) / 2, lz), (t / 2, (ly - t - h) / 2, lz - t)),
        ("front_b", (lx - t / 2, 0, (t + zb - h) / 2), (t / 2, h, (zb - h - t) / 2)),
        ("front_t", (lx - t / 2, 0, (zb + h + 2 * lz - t) / 2), (t / 2, h, (2 * lz - t - zb - h) / 2)),
    ]
    geoms = [f'<geom name="{name}_{n}" type="box" pos="{fv(c)}" size="{fv(s)}" {g}/>' for n, c, s in boxes]
    rt, n = float(p["ring_t"]), int(p["n_sides"])
    gr = f'{WOOD_STIFF} {BITS} rgba="0.75 0.75 0.78 1"'
    ring = []
    ring += ring_of_boxes(f"{name}_chamfer", (h, 0.0), (float(p["guide_r"]), float(p["chamfer_len"])), rt, n, gr,
                          extend=0.0003)
    ring += ring_of_boxes(f"{name}_guide", (float(p["guide_r"]), float(p["chamfer_len"])),
                          (float(p["guide_r"]), d["guide_end"]), rt, n, gr, extend=0.0003)
    ring += ring_of_boxes(f"{name}_cone", (float(p["guide_r"]), d["guide_end"]), (float(p["apex_r"]), d["cone_end"]),
                          rt, n, gr, extend=0.0003)
    blade_mid = 0.5 * (d["guide_end"] + d["cone_end"])
    r_mid = 0.5 * (float(p["guide_r"]) + float(p["apex_r"]))
    ring.append(f'<geom name="{name}_blade" type="box" size="0.0035 0.0002 {f((d["cone_end"] - d["guide_end"]) / 2)}" '
                f'pos="{f(r_mid + 0.0003)} 0 {f(blade_mid)}" euler="0 {f(-math.radians(float(p["cone_half_deg"])))} 0" '
                f'contype="0" conaffinity="0" mass="0" rgba="0.85 0.85 0.9 1"/>')
    m = float(p["mass"])
    I = (m * (ly ** 2 + lz ** 2) / 3, m * (lx ** 2 + lz ** 2) / 3, m * (lx ** 2 + ly ** 2) / 3)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(lz)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(geoms) + "\n"
           f'  <body name="{name}_bore" pos="{f(lx)} 0 {f(zb)}" quat="{fv(Q_Y_MINUS_90)}">\n    '
           + "\n    ".join(ring) + "\n  </body>\n</body>")
    c = {"entity": name, "kind": "pencil_sharpener", "size": list(p["size"]), "mass": m,
         "bore": {"opening_local": [lx, 0.0, zb], "axis_local": [-1.0, 0.0, 0.0], "radius": float(p["guide_r"]),
                  "chamfer_radius": h, "guide_end_depth": round(d["guide_end"], 6),
                  "cone_end_depth": round(d["cone_end"], 6), "cone_half_deg": float(p["cone_half_deg"])},
         "cutting_sense": 1, "friction": 0.4, "up_axis": [1, 0, 0] if p.get("stand") else [0, 0, 1]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name, f"{name}_bore"]},
                       object_frames={name: name}, constants={name: c})


@register("pen_cup")
def build_pen_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**PEN_CUP, **(params or {})}
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    R, H, t, z0, n = (float(p["inner_radius"]), float(p["inner_height"]), float(p["wall"]), float(p["floor"]),
                      int(p["n_sides"]))
    g = f'{PROP} {BITS} rgba="{fv(p["rgba"])}"'
    geoms = [f'<geom name="{name}_floor" type="cylinder" size="{f(R + t)} {f((z0 - 0.002) / 2)}" '
             f'pos="0 0 {f(0.002 + (z0 - 0.002) / 2)}" {g}/>']
    for i in range(6):
        a = 2 * math.pi * (i + 0.5) / 6
        geoms.append(f'<geom name="{name}_foot_{i}" type="sphere" size="0.001" '
                     f'pos="{fv(((R - 0.004) * math.cos(a), (R - 0.004) * math.sin(a), 0.001))}" {g}/>')
    geoms += ring_of_boxes(f"{name}_wall", (R, 0.002), (R, z0 + H), t, n, g)
    m = float(p["mass"])
    I = (m * (R ** 2 / 2 + (z0 + H) ** 2 / 12), m * (R ** 2 / 2 + (z0 + H) ** 2 / 12), m * R ** 2)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(0.35 * (z0 + H))}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(geoms) + "\n</body>")
    c = {"entity": name, "kind": "pen_cup", "up_axis": [0, 0, 1], "inner_radius": R, "floor_z": z0,
         "rim_z": z0 + H, "outer_radius": R + t, "interior_profile": [[z0, R], [z0 + H, R]], "mass": m}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})
