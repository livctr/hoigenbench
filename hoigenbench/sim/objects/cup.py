"""`cup`: a hollow, open, handle-less, slightly tapered cup (a ~200 ml tumbler). Frame = centre of its base, z up.

Walls are a 20-sided ring of boxes (inner surface tapering from `inner_radius_bottom` to `inner_radius_top`), the
floor is a cylinder plate, and six small spherical feet carry it on the table (6 stable contacts instead of a single
cylinder-box contact that would rock). Bitmasks (table in bottle.py): the 3 mm walls meet hands, the water and the
bottle (contype 8 / conaffinity 1|2|4), the floor plate the water only, the feet hands/table/bottle; a solid cylinder
inscribed in the walls backs them up (8 / 1|4), so no fingertip can be squeezed through a wall. Constants (CONTRACT.md section 4): outer_radius (at the rim), rim_z,
inner_height, interior_profile [[z, r], ...] (z from the inner floor to the rim) and V_cup (interior volume to the rim).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, profile_volume, revolution_vertices, ring_of_boxes

DEFAULTS: dict[str, Any] = {
    "inner_radius_bottom": 0.027, "inner_radius_top": 0.032, "inner_height": 0.075, "wall": 0.003,
    "floor": 0.005,                    # inner floor height above the base (plate + feet)
    "n_sides": 20, "mass": 0.2,                 # a glass tumbler; >= ~0.2 kg also keeps a full-effort grasp converging
    "rgba": (0.86, 0.93, 0.97, 0.35),  # glass, so the fill shows in renders
    # smooth skin collider (off = the original): the hand, the table and the bottle
    # meet one convex mesh of the wall's outer surface (`<name>_hull`, 64 facets, hidden) instead of the 20 wall boxes,
    # whose seams caught fingertip pads (tap peaks: median 74 N, worst 1921 N at dt 2 ms; a smooth cylinder 6.4 N);
    # the wall boxes keep holding the water (they then meet the water only), and the inscribed back cylinder goes.
    "smooth_walls": False,
    # hollow (opt-in; off = unchanged): the hands meet the WALL boxes themselves and nothing fills the
    # inside (no hull, no back cylinder), so a rim grip can put the thumb INSIDE the wall and the fingers outside
    # (a bowl picked up by its rim: with a solid hull that grip has no inner surface to push on). Overrides smooth_walls.
    "hollow": False,
}

PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'


def cup_dims(params: dict) -> dict:
    p = {**DEFAULTS, **(params or {})}
    rb, rt = float(p["inner_radius_bottom"]), float(p["inner_radius_top"])
    H, t, z0 = float(p["inner_height"]), float(p["wall"]), float(p["floor"])
    d = {"p": p, "rb": rb, "rt": rt, "H": H, "t": t, "z0": z0, "rim_z": z0 + H, "n": int(p["n_sides"])}
    # outer radius at the rim: the wall's normal offset projected on the horizontal
    slope = math.atan2(rt - rb, H)
    d["outer_radius"] = rt + t / math.cos(slope)
    d["interior_profile"] = [[round(z0, 6), rb], [round(z0 + H, 6), rt]]
    d["V_cup"] = profile_volume(d["interior_profile"])
    return d


@register("cup")
def build_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = cup_dims(params)
    p = d["p"]
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    gw = f'{PROP_CONTACT} rgba="{fv(p["rgba"])}" group="0" contype="8" conaffinity="7"'
    ga = f'{PROP_CONTACT} rgba="{fv(p["rgba"])}" group="0" contype="0" conaffinity="2"'
    gc = f'{PROP_CONTACT} rgba="{fv(p["rgba"])}" group="0" contype="8" conaffinity="5"'
    rb, rt, t, z0 = d["rb"], d["rt"], d["t"], d["z0"]
    geoms = [f'<geom name="{name}_floor" type="cylinder" size="{f(rb + t)} {f((z0 - 0.0015) / 2)}" '
             f'pos="0 0 {f((z0 + 0.0015) / 2)}" {ga}/>',
             f'<geom name="{name}_back" type="cylinder" size="{f(rb + 0.5 * t)} {f((d["rim_z"] - 0.0015) / 2)}" '
             f'pos="0 0 {f((d["rim_z"] + 0.0015) / 2)}" {PROP_CONTACT} contype="8" conaffinity="5" group="3" '
             f'mass="0" rgba="{fv(p["rgba"][:3])} 0.3"/>']
    r_feet = rb + t - 0.005
    for i in range(6):
        a = 2 * math.pi * (i + 0.5) / 6
        geoms.append(f'<geom name="{name}_foot_{i}" type="sphere" size="0.002" '
                     f'pos="{fv((r_feet * math.cos(a), r_feet * math.sin(a), 0.002))}" {gc}/>')
    assets = ""
    if p.get("hollow"):
        geoms = [g_ for g_ in geoms if f'name="{name}_back"' not in g_]
    elif p.get("smooth_walls"):
        # the wall's outer surface: the inner frustum offset by t along its normal (horizontally t / cos(slope))
        z_a, z_b = 0.0015, d["rim_z"]
        k = t / math.cos(math.atan2(rt - rb, H := d["H"]))
        r_at = lambda z: rb + (rt - rb) * (z - z_a) / (z_b - z_a) + k
        assets = f'<mesh name="{name}_hull_mesh" vertex="{fv(revolution_vertices([(r_at(z_a), z_a), (r_at(z_b), z_b)], 64))}"/>'
        geoms = [g_ for g_ in geoms if f'name="{name}_back"' not in g_]
        geoms.append(f'<geom name="{name}_hull" type="mesh" mesh="{name}_hull_mesh" {PROP_CONTACT} contype="8" '
                     f'conaffinity="5" group="3" mass="0" rgba="{fv(p["rgba"][:3])} 0.3"/>')
        gw = f'{PROP_CONTACT} rgba="{fv(p["rgba"])}" group="0" contype="0" conaffinity="2"'
    geoms += ring_of_boxes(f"{name}_wall", (rb, 0.0015), (rt, d["rim_z"]), t, d["n"], gw, extend=0.0)
    m = float(p["mass"])
    H = d["rim_z"]
    r_avg = 0.5 * (rb + rt) + t / 2
    I = (m * (r_avg ** 2 / 2 + H ** 2 / 12), m * (r_avg ** 2 / 2 + H ** 2 / 12), m * r_avg ** 2)
    xml = (
        f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
        f'  <freejoint name="{name}_free"/>\n'
        f'  <inertial pos="0 0 {f(0.4 * H)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
        + "\n  ".join(geoms) + "\n</body>"
    )
    constants = {name: {"entity": name, "up_axis": [0, 0, 1], "outer_radius": round(d["outer_radius"], 6),
                        "rim_z": round(d["rim_z"], 6), "inner_height": d["H"],
                        "interior_profile": d["interior_profile"], "V_cup": round(float(d["V_cup"]), 12), "mass": m}}
    if p.get("hollow"):
        constants[name]["hollow"] = True
    elif p.get("smooth_walls"):
        constants[name]["smooth_walls"] = True
    return ObjectParts(name=name, worldbody=xml, assets=assets, entities={name: [name]}, object_frames={name: name},
                       constants=constants)
