"""`watering_can` and `plant_pot`: an indoor watering can with a closed spout and particle water, and a potted plant
whose soil catches the water (ADL-028 "Water a houseplant", task tasks/water_plant).

Both follow the container pattern of bottle.py / cup.py (bitmask table in bottle.py): THIN SHELLS hold the water and
meet nothing else (contype 0 / conaffinity 2), SOLID convex colliders meet the hands, the table, furniture and other
props (remote.py's prop bits, contype 16 / conaffinity 17) but never the water. Every collider is visible (group 0 or
the shells' own group 0): no hidden collider; the solid hulls coincide with the shells' outer surfaces.

watering_can (frame: centre of the base, z up, the spout toward +x; `yaw_deg` turns it)
----------------------------------------------------------------------------------------
A 1.7 L class indoor plastic can (catalog ref watering_can_listings: Relaxdays 1.7 L, 175 x 130 x 330 mm, ~170 g;
Eden 2 L 160 g; retail listings, verified by search, not measured by us):
  * body: a 16-sided cylinder of 2 mm shell boxes, inner radius 60 mm, inner height 150 mm above a 4 mm floor
    (interior 1.70 L: derived), closed by a top disc (the fill opening of a real can is closed by its cap: the top is
    one shell, an adaptation that keeps the water from leaving anywhere but the spout); six 2 mm spherical feet (six
    stable support contacts instead of one rocking mesh-plane contact, as cup.py);
  * spout: a straight closed duct (four 2 mm shell boxes) with a 22 x 22 mm bore, leaving the body wall at the floor
    on the +x side, pitched 30 deg up, 170 mm long from the wall (outlet 0.207 m in front of the axis, 0.104 m above
    the base: the listing's ~330 mm length overall). The bore is wider than a real indoor can's ~10-15 mm (estimate):
    drink_water's 7 mm water particles pour reliably through the bottle's 21.8 mm mouth, not through a 12 mm one
    (nearest supported material model; text.md adaptation). The duct's inner bottom meets the can's floor, so the
    water drains into it; at rest the outlet's lower lip is 85 mm above the floor, far above the 22 mm bed: no leak;
  * handle: a top handle (the catalog's watering_can_2l: feix 15 fixed hook / 3 medium wrap on the top handle): a
    22 mm diameter bar (catalog radius 12 mm; 22 mm sits in the 19-38 mm range of handle diameters recommended for a
    power grip, e.g. Pheasant & Haslegrave 2006 Bodyspace 3rd ed. ch. 7, V-cit) on two 14 mm posts 104 mm apart, its
    axis 65 mm above the top (54 mm of clearance under the bar for the fingers; chosen, > the ~45 mm clearance usually
    asked for a bare hand, V-cit);
  * mass of the rigid can 0.20 kg (listings 0.16-0.17 kg; raised to cup.py's 0.2 kg floor at which a full-effort grasp
    of a rigid prop keeps the CG solver converged); the water particles carry their own mass (drink_water's density
    rule, particles.PARTICLE_DEFAULTS), so the loaded can weighs 0.20 + N x 0.28 g (0.45 kg at the default N = 900);
  * fill: N = 900 particles of radius 3.5 mm (drink_water's bottle: same count, same particle model), v_p = 2.8e-7 m^3
    (bottle.V_P_CALIBRATED, measured in the cup), i.e. 252 mL "partly filled" (15 % of the can), settled in the body
    (particles.settled_positions, cached under data/).
Solid colliders: the body hull (32-sided prism, outer radius), the spout's outer box, the handle bar and posts, the
feet. Shells: walls, floor, top disc, the duct (water only).

plant_pot (frame: centre of the base, z up)
-------------------------------------------
A 6-inch (152 mm) plastic nursery pot with potting mix and a small plant: rim outer diameter 152 mm (the nominal pot
size), height 135 mm, inner radius 58 mm at the bottom and 73 mm at the rim, 3 mm wall (estimates for a standard
6-inch pot), six 2 mm feet. The soil is a solid frustum filling the pot to 25 mm below the rim (a usual watering
space, estimate); it meets the water, the hand and the props (contype 18 / conaffinity 19): water landing on it stays
in the 25 mm basin above it (the soil does not absorb: the water collects on its surface; the rubric counts the
particles in the basin as water given to the soil). The plant is a 14 mm stem, 160 mm tall, at the centre (it meets
water and hands); the leaves are not modelled (they are soft and do not change where water lands on the soil when
poured at the base). Mass 1.2 kg (estimate: ~60 g pot + ~1.6 L of moist potting mix at ~0.7 kg/L).

Logged: entities `<can>` and `<pot>`, the particles `<fill>` (default "water"); object frames `<can>`, `<pot>`.
Constants (constants["objects"][name]):
  can: kind "watering_can", interior_profile (the cylinder, can frame), V_interior, spout {origin (the duct's inner
  bottom centre at the inner wall surface), axis (along the duct), normal (the duct's "up"), bore_w, bore_h, length,
  outlet (centre of the outlet), outlet_lip (lowest point of the outlet's bore), inward}, handle {centre, axis,
  radius, length, posts}, mass, material, aabb, parts (audit groups); top-level "particles" (entity, N, radius, v_p,
  start_container, mass_each, total_volume).
  pot: kind "plant_pot", interior_profile (the basin above the soil, pot frame), V_basin, soil {z, radius_top},
  rim_z, outer_radius, inner_radius_top, height, stem {radius, height, base_z}, mass, aabb.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import particles as P
from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, profile_volume, quat_to_mat, revolution_vertices, ring_of_boxes

PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
SOLID_BITS = 'contype="16" conaffinity="17"'         # hands, table, furniture, other props; not the water
SHELL_BITS = 'contype="0" conaffinity="2"'           # the water only
WET_SOLID_BITS = 'contype="18" conaffinity="19"'     # the water AND hands / table / props (soil, stem)
V_P_DEFAULT = 2.8e-7                                 # m^3 per particle at r = 3.5 mm (bottle.V_P_CALIBRATED, in the cup)

CAN_DEFAULTS: dict[str, Any] = {
    "r_in": 0.060, "wall": 0.002, "n_sides": 16, "floor": 0.006, "inner_height": 0.150, "top": 0.002,
    "spout_bore": 0.022, "spout_wall": 0.002, "spout_pitch_deg": 30.0, "spout_length": 0.170, "spout_inward": 0.004,
    "handle_radius": 0.011, "handle_height": 0.065, "post_radius": 0.007, "post_x": 0.052,
    "mass": 0.20, "fill_count": 900, "particle_radius": 0.0035, "v_p": None, "fill_name": "water",
    "rgba": (0.20, 0.55, 0.35, 0.45), "rgba_solid": (0.20, 0.55, 0.35, 0.18),
}
POT_DEFAULTS: dict[str, Any] = {
    "r_bottom": 0.058, "r_top": 0.073, "height": 0.135, "wall": 0.003, "n_sides": 24, "basin_depth": 0.025,
    "stem_radius": 0.007, "stem_height": 0.16, "mass": 1.2,
    "rgba": (0.72, 0.38, 0.22, 1.0), "rgba_soil": (0.25, 0.17, 0.10, 1.0), "rgba_stem": (0.25, 0.55, 0.20, 1.0),
}


def _pose(ctx: BuildContext):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    return pos, quat


# ---- watering can ----------------------------------------------------------------------------------------------------
def can_dims(params: dict | None) -> dict:
    p = {**CAN_DEFAULTS, **(params or {})}
    d: dict[str, Any] = {"p": p}
    for k in ("r_in", "wall", "floor", "inner_height", "top", "spout_bore", "spout_wall", "spout_length",
              "spout_inward", "handle_radius", "handle_height", "post_radius", "post_x", "mass", "particle_radius"):
        d[k] = float(p[k])
    d["n"] = int(p["n_sides"])
    d["N"] = int(p["fill_count"])
    d["alpha"] = math.radians(float(p["spout_pitch_deg"]))
    d["z_f"] = d["floor"]
    d["z_top"] = d["z_f"] + d["inner_height"]
    a, w, t = d["alpha"], d["spout_bore"], d["spout_wall"]
    d["u"] = np.array([math.cos(a), 0.0, math.sin(a)])           # along the duct
    d["v"] = np.array([-math.sin(a), 0.0, math.cos(a)])          # the duct's "up"
    d["o"] = np.array([d["r_in"], 0.0, d["z_f"]])                # inner bottom centre at the inner wall surface
    # the wall opening: the upper ring starts just below the duct's outer top surface at the wall plane (sealed), and
    # above its inner top surface at the wall's outer face (the bore stays clear)
    z_in_top_outer = d["z_f"] + w / math.cos(a) + d["wall"] * math.tan(a)
    z_out_top = d["z_f"] + (w + t) / math.cos(a)
    d["z_open"] = 0.5 * (z_in_top_outer + z_out_top)
    d["interior_profile"] = [[round(d["z_f"], 6), d["r_in"]], [round(d["z_top"], 6), d["r_in"]]]
    d["V_interior"] = profile_volume(d["interior_profile"])
    d["outlet"] = d["o"] + d["spout_length"] * d["u"] + 0.5 * w * d["v"]
    d["outlet_lip"] = d["o"] + d["spout_length"] * d["u"]
    d["v_p"] = float(p["v_p"]) if p.get("v_p") else V_P_DEFAULT
    d["m_p"] = P.PARTICLE_DEFAULTS["density_water"] * d["v_p"]
    d["handle_z"] = d["z_top"] + d["top"] + d["handle_height"]
    return d


def _duct_box(name: str, d: dict, s0: float, s1: float, n0: float, n1: float, y0: float, y1: float, attrs: str) -> str:
    c = d["o"] + 0.5 * (s0 + s1) * d["u"] + 0.5 * (n0 + n1) * d["v"] + np.array([0.0, 0.5 * (y0 + y1), 0.0])
    a = d["alpha"]
    q = (math.cos(a / 2), 0.0, -math.sin(a / 2), 0.0)       # local x -> u, local z -> v
    size = (0.5 * (s1 - s0), 0.5 * (y1 - y0), 0.5 * (n1 - n0))
    return f'<geom name="{name}" type="box" size="{fv(size)}" pos="{fv(c)}" quat="{fv(q)}" {attrs}/>'


def _settle_container_xml(d: dict) -> str:
    ga = PROP_CONTACT
    g = [f'<geom name="s_floor" type="box" size="{f(d["r_in"] + 0.01)} {f(d["r_in"] + 0.01)} 0.005" '
         f'pos="0 0 {f(d["z_f"] - 0.005)}" {ga}/>']
    g += ring_of_boxes("s_tube", (d["r_in"], 0.0), (d["r_in"], 0.6), d["wall"], d["n"], ga)
    return "".join(g)


def settled_can_fill(d: dict) -> np.ndarray:
    pp = dict(P.PARTICLE_DEFAULTS)
    pp["radius"] = d["particle_radius"]
    key = {"r_in": d["r_in"], "t": d["wall"], "n": d["n"], "z_floor": d["z_f"], "N": d["N"], "r_p": d["particle_radius"]}
    pos = P.settled_positions("can_fill", key, container_xml=lambda: _settle_container_xml(d),
                              init_pos=lambda: P.random_in_cylinder(d["N"], d["particle_radius"], d["r_in"], d["z_f"]),
                              mass=d["m_p"], p=pp, seconds=3.0)
    top = float(pos[:, 2].max()) + d["particle_radius"]
    if top > d["z_f"] + 0.08:
        raise ValueError(f"watering_can fill of {d['N']} particles reaches z={top:.3f}: too full for the spout")
    return pos


@register("watering_can")
def build_watering_can(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = can_dims(params)
    p = d["p"]
    pos, quat = _pose(ctx)
    R = quat_to_mat(quat)
    r, t, zf, zt, n = d["r_in"], d["wall"], d["z_f"], d["z_top"], d["n"]
    shell = f'{PROP_CONTACT} {SHELL_BITS} group="0" rgba="{fv(p["rgba"])}"'
    solid = f'{PROP_CONTACT} {SOLID_BITS} group="0" rgba="{fv(p["rgba_solid"])}"'
    handle_a = f'{PROP_CONTACT} {SOLID_BITS} group="0" rgba="0.15 0.42 0.27 1"'
    g = []
    # floor and top discs (shells)
    g.append(f'<geom name="{name}_floor" type="cylinder" size="{f(r + t)} {f((zf - 0.002) / 2)}" '
             f'pos="0 0 {f((zf + 0.002) / 2)}" {shell} mass="0"/>')
    g.append(f'<geom name="{name}_lid" type="cylinder" size="{f(r + t)} {f(d["top"] / 2)}" '
             f'pos="0 0 {f(zt + d["top"] / 2)}" {shell} mass="0"/>')
    # walls: the lower ring without its +x box (the spout opening), then the full upper ring
    lower = ring_of_boxes(f"{name}_wlo", (r, 0.002), (r, d["z_open"]), t, n, shell + ' mass="0"')
    g += [s for s in lower if f'name="{name}_wlo_00"' not in s]
    g += ring_of_boxes(f"{name}_whi", (r, d["z_open"]), (r, zt), t, n, shell + ' mass="0"')
    # the spout duct (shells): bottom, top, two sides
    w, td, L, e = d["spout_bore"], d["spout_wall"], d["spout_length"], d["spout_inward"]
    hw = w / 2 + td
    g.append(_duct_box(f"{name}_duct_bot", d, -e, L, -td, 0.0, -hw, hw, shell + ' mass="0"'))
    g.append(_duct_box(f"{name}_duct_top", d, -e, L, w, w + td, -hw, hw, shell + ' mass="0"'))
    g.append(_duct_box(f"{name}_duct_l", d, -e, L, -td, w + td, w / 2, hw, shell + ' mass="0"'))
    g.append(_duct_box(f"{name}_duct_r", d, -e, L, -td, w + td, -hw, -w / 2, shell + ' mass="0"'))
    # solid colliders: body hull, spout box, feet, handle
    assets = (f'<mesh name="{name}_hull_mesh" '
              f'vertex="{fv(revolution_vertices([(r + t, 0.002), (r + t, zt + d["top"])], 32))}"/>')
    g.append(f'<geom name="{name}_hull" type="mesh" mesh="{name}_hull_mesh" {solid} mass="0"/>')
    g.append(_duct_box(f"{name}_spout", d, 0.0, L, -td, w + td, -hw, hw, solid + ' mass="0"'))
    rf = r - 0.004
    for i in range(6):
        a = 2 * math.pi * (i + 0.5) / 6
        g.append(f'<geom name="{name}_foot_{i}" type="sphere" size="0.002" '
                 f'pos="{fv((rf * math.cos(a), rf * math.sin(a), 0.002))}" {solid} mass="0"/>')
    hz, hr, px, pr = d["handle_z"], d["handle_radius"], d["post_x"], d["post_radius"]
    z0 = zt + d["top"]
    for k, sx in enumerate((-1, 1)):
        g.append(f'<geom name="{name}_post_{k}" type="capsule" fromto="{fv((sx * px, 0, z0))} {fv((sx * px, 0, hz))}" '
                 f'size="{f(pr)}" {handle_a} mass="0"/>')
    g.append(f'<geom name="{name}_handle" type="capsule" fromto="{fv((-px, 0, hz))} {fv((px, 0, hz))}" '
             f'size="{f(hr)}" {handle_a} mass="0"/>')
    # inertia: a thin-walled cylinder of the can's mass (descriptive), centre of mass at mid-height
    m = d["mass"]
    H = zt + d["top"]
    Rm = r + t / 2
    I = (m * (Rm ** 2 / 2 + H ** 2 / 12), m * (Rm ** 2 / 2 + H ** 2 / 12), m * Rm ** 2)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(H / 2)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  ' + "\n  ".join(g) +
           f'\n  <site name="{name}_outlet" pos="{fv(d["outlet"])}" size="0.003" rgba="0.2 0.4 0.9 0" group="5"/>'
           "\n</body>")
    # water
    fill = str(p["fill_name"])
    pnames, water_xml, init = [], "", {}
    if d["N"] > 0:
        local = settled_can_fill(d)
        world = pos + local @ R.T
        pp = dict(P.PARTICLE_DEFAULTS)
        pp["radius"] = d["particle_radius"]
        pnames = P.particle_names(fill, d["N"])
        water_xml = "\n" + P.particle_bodies_xml(pnames, world, d["m_p"], pp)
        init = {nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(pnames, world)}
    x_front = float(d["outlet"][0] + 0.02)
    const = {
        name: {"entity": name, "kind": "watering_can", "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
               "radius": round(r + t, 6), "height": round(H, 6), "inner_radius": r,
               "interior_profile": d["interior_profile"], "V_interior": round(float(d["V_interior"]), 12),
               "spout": {"origin": d["o"].round(6).tolist(), "axis": d["u"].round(6).tolist(),
                         "normal": d["v"].round(6).tolist(), "bore_w": w, "bore_h": w, "length": L,
                         "inward": e, "outlet": d["outlet"].round(6).tolist(),
                         "outlet_lip": d["outlet_lip"].round(6).tolist(), "pitch_deg": float(p["spout_pitch_deg"])},
               "handle": {"centre": [0.0, 0.0, round(hz, 6)], "axis": [1.0, 0.0, 0.0], "radius": hr,
                          "length": round(2 * px, 6), "posts": [[-px, 0.0, round(z0, 6)], [px, 0.0, round(z0, 6)]],
                          "post_radius": pr, "geom": f"{name}_handle"},
               "mass": m, "material": "pp",
               "aabb": [[-(r + t), -(r + t), 0.0], [round(x_front, 6), r + t, round(hz + hr, 6)]],
               "parts": [name],
               "refs": ["watering_can_listings (catalog.yaml refs)", "bottle.V_P_CALIBRATED (v_p)"]},
    }
    if d["N"] > 0:
        const["_top"] = {"particles": {"entity": fill, "N": d["N"], "radius": d["particle_radius"], "v_p": d["v_p"],
                                       "start_container": name, "mass_each": round(d["m_p"], 9),
                                       "total_volume": round(d["N"] * d["v_p"], 12)}}
    return ObjectParts(name=name, assets=assets, worldbody=xml + water_xml,
                       entities={name: [name], **({fill: pnames} if pnames else {})},
                       object_frames={name: name}, particles=pnames, unlogged_self_contacts=pnames,
                       constants=const, init_qpos=init)


# ---- plant pot -------------------------------------------------------------------------------------------------------
def pot_dims(params: dict | None) -> dict:
    p = {**POT_DEFAULTS, **(params or {})}
    d: dict[str, Any] = {"p": p}
    for k in ("r_bottom", "r_top", "height", "wall", "basin_depth", "stem_radius", "stem_height", "mass"):
        d[k] = float(p[k])
    d["n"] = int(p["n_sides"])
    d["soil_z"] = d["height"] - d["basin_depth"]
    rb, rt, H = d["r_bottom"], d["r_top"], d["height"]
    d["r_at"] = lambda z: rb + (rt - rb) * (z - 0.002) / (H - 0.002)
    d["interior_profile"] = [[round(d["soil_z"], 6), round(d["r_at"](d["soil_z"]), 6)], [round(H, 6), rt]]
    d["V_basin"] = profile_volume(d["interior_profile"])
    slope = math.atan2(rt - rb, H)
    d["outer_radius"] = rt + d["wall"] / math.cos(slope)
    return d


@register("plant_pot")
def build_plant_pot(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = pot_dims(params)
    p = d["p"]
    pos, quat = _pose(ctx)
    rb, rt, H, t, n = d["r_bottom"], d["r_top"], d["height"], d["wall"], d["n"]
    shell = f'{PROP_CONTACT} {SHELL_BITS} group="0" rgba="{fv(p["rgba"])}"'
    solid = f'{PROP_CONTACT} {SOLID_BITS} group="0" rgba="{fv(p["rgba"][:3])} 0.25"'
    k = t / math.cos(math.atan2(rt - rb, H))
    r_at = d["r_at"]
    sz = d["soil_z"]
    assets = (f'<mesh name="{name}_hull_mesh" vertex="{fv(revolution_vertices([(rb + k, 0.002), (rt + k, H)], 32))}"/>'
              f'<mesh name="{name}_soil_mesh" '
              f'vertex="{fv(revolution_vertices([(rb - 0.0005, 0.004), (r_at(sz) - 0.0005, sz)], 32))}"/>')
    g = [f'<geom name="{name}_hull" type="mesh" mesh="{name}_hull_mesh" {solid} mass="0"/>',
         f'<geom name="{name}_soil" type="mesh" mesh="{name}_soil_mesh" {PROP_CONTACT} {WET_SOLID_BITS} group="0" '
         f'rgba="{fv(p["rgba_soil"])}" mass="0"/>']
    g += ring_of_boxes(f"{name}_wall", (rb, 0.002), (rt, H), t, n, shell + ' mass="0"')
    rf = rb - 0.004
    for i in range(6):
        a = 2 * math.pi * (i + 0.5) / 6
        g.append(f'<geom name="{name}_foot_{i}" type="sphere" size="0.002" '
                 f'pos="{fv((rf * math.cos(a), rf * math.sin(a), 0.002))}" {solid} mass="0"/>')
    sr, sh = d["stem_radius"], d["stem_height"]
    g.append(f'<geom name="{name}_stem" type="capsule" fromto="0 0 {f(sz)} 0 0 {f(sz + sh)}" size="{f(sr)}" '
             f'{PROP_CONTACT} {WET_SOLID_BITS} group="0" rgba="{fv(p["rgba_stem"])}" mass="0"/>')
    m = d["mass"]
    rm = 0.5 * (rb + rt)
    I = (m * (rm ** 2 / 4 + H ** 2 / 12), m * (rm ** 2 / 4 + H ** 2 / 12), m * rm ** 2 / 2)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(0.45 * H)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  ' + "\n  ".join(g) +
           "\n</body>")
    R_out = d["outer_radius"]
    const = {name: {"entity": name, "kind": "plant_pot", "up_axis": [0, 0, 1], "radius": round(R_out, 6),
                    "height": H, "outer_radius": round(R_out, 6), "inner_radius_top": rt, "rim_z": H,
                    "interior_profile": d["interior_profile"], "V_basin": round(float(d["V_basin"]), 12),
                    "soil": {"z": round(sz, 6), "radius_top": round(r_at(sz), 6), "geom": f"{name}_soil"},
                    "stem": {"radius": sr, "height": sh, "base_z": round(sz, 6), "geom": f"{name}_stem"},
                    "mass": m, "material": "pp",
                    "aabb": [[-R_out, -R_out, 0.0], [R_out, R_out, round(sz + sh + sr, 6)]], "parts": [name]}}
    return ObjectParts(name=name, assets=assets, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants=const)
