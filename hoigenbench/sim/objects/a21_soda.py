"""`a21_soda_can`: a 12 oz aluminium soda can with a stay-on pull tab, a scored panel and particle soda (2026-11-15;
ADL-035 soda_pour).

Frame: origin at the centre of the base, z up; +x points from the rivet to the mouth (the scored panel), the tab's ring
lies on -x. Every number below is sourced, derived or labelled estimate / chosen.

Body (the catalog's soda_can_12oz): outer radius 33 mm and height 122.2 mm (the standard 211 x 413 can: 2 11/16 in
body, 4 13/16 in tall; catalog dims_refs; the 202 neck and the base dome are left out, as in the catalog). Wall shells
1.5 mm (a real can wall is ~0.1 mm: a numerical thickness, chosen) leave an interior of radius 31.5 mm from the 4 mm
floor shell to the lid at 120.7 mm (interior 364 mL: derived; a real can holds 355 mL + headspace). The shells (walls,
floor, lid) collide with the particles only; a smooth convex hull (32-sided prism, outer radius, up to 4 mm under the
lid) and the solid top pieces collide with the hands, the table and other props; six 2 mm feet on the 50 mm standing
ring (estimate) give stable support contacts (cup.py's pattern).

Lid, mouth, finger well (estimate; no drawing of a can end was found in the search):
  * the lid is flush with the rim (the real end sits ~6 mm down in its chime: left out, so no pocket holds soda);
  * mouth: x 6-26 mm, |y| <= 10 mm (4.0 cm^2). A standard 202 end opens ~2.9 cm^2 (estimate); "wide mouth" ends of
    the same class (larger openings) are sold, and drink_water's 7 mm particles need ~20 mm to flow (plant_care.py):
    a real product of the same class, the nearest supported material model (text.md adaptation);
  * finger well: x -30 to -14 mm, |y| <= 9 mm, 5 mm deep, under the tab's ring (real ends press a shallow finger
    recess there; the depth here is chosen so a fingertip capsule fits under the ring, the hand model having no nails).
  The particle lid and the solid top are made of convex pieces (the disc minus the mouth and the well), so the mouth
  is open for particles and fingers alike.

Scored panel (the opening mechanism, M1 breakaway: _a5_breakaway.py, reused as decided on
2026-11-14; the panel is a part of this object, attached by its hinge):
  * a 20 x 19.8 x 1.5 mm plate filling the mouth, hinged on its edge nearest the rivet (x = 6 mm, axis +y); opening
    = rotating down into the can (+q); the closing side is stopped by the joint's range at q = 0 (the panel was whole);
  * law: elastic to tau_peak over x_peak, the yield value falling to tau_res over the softening travel (the score
    pops, then tears), irreversible; tau_peak + frictionloss = the panel's opening torque. Sizing (estimate): a ring
    lift of ~15 N opens a can (the search found no published acceptance values; a Crown Cork & Seal account gives a
    10 lbf = 44 N maximum design target; tester ranges are 0-100 N). The tab's levers
    (ring end 20 mm, tip 11 mm from the rivet, the tip pressing the panel ~5 mm from its hinge) gave tau_peak 0.14 +
    frictionloss 0.02 N m = 15.4 N of fingertip force in the rig (calibrated);
  * frictionloss 0.02 N m (MJCF-native dry friction inside the object, chosen): the bent panel stays where it was
    pushed (aluminium bends plastically; the law's damaged branch is free) and is not pushed back by the soda;
  * mass 0.5 g (aluminium 20 x 20 x 0.3 mm = 0.3 g; estimate) with joint armature from armature_for (numerical).

Pull tab (an ordinary hinge on its rivet, no law):
  * nose: 16 x 12 x 1.2 mm from x = -4 to +12 mm, resting 0.3 mm above the panel; the nose plate collides with the
    hands only, a 1.2 mm capsule along its front edge (the tip) presses the panel (so the tab turns on past the folded
    panel instead of jamming on its hinge edge at ~19 deg: rig); ring: 20 x 18 x 1.2 mm, bent up 30 deg at x = -4 mm
    (the ring flicked up as with a fingernail: chosen, text.md adaptation), its end ~11 mm above the lid and ~16 mm
    above the well floor;
  * hinge axis +y at the rivet (x = 0, 0.9 mm above the lid); +q lifts the ring and lowers the nose; range 0-110 deg
    (the rest stop at 0 is the rivet's bend), frictionloss 0.005 N m (the tab stays where it is bent; chosen), mass 1 g
    (real ~0.4 g; estimate raised for the joint's numerics, jointed part, armature 2e-6 kg m^2: chosen);
  * the tab collides with the hands, the panel and other props, not with the particles (a 0.3 mm real tab would not
    block 7 mm stand-in particles in the mouth; chosen).

Mass: the rigid can 0.13 kg + 900 particles x 0.28 g = 0.38 kg, the catalog's full can (the shell carries the 103 mL of
soda that the 252 mL particle fill leaves out: derived).

Fill: N = 900 particles of radius 3.5 mm (drink_water's bottle and particle model), v_p = 2.8e-7 m^3 (bottle.
V_P_CALIBRATED, measured in drink_water's cup) = 252 mL, settled in the can (particles.settled_positions, cached).

Logged: entities `<can>`, `<can>_tab`, `<can>_panel`, particles `<fill>` (default "soda"); object frames `<can>`,
`<can>_tab`, `<can>_panel`; extra/<can>_panel_{x, xp, broken, tau} (BreakawayHook) and extra/<can>_tab_q (JointLog).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _a5_breakaway as BA
from . import particles as P
from .a5_juice import JointLog
from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, profile_volume, quat_to_mat, revolution_vertices, ring_of_boxes

PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
SOLID_BITS = 'contype="16" conaffinity="17"'         # hands, table, furniture, other props; not the particles
SHELL_BITS = 'contype="0" conaffinity="2"'           # the particles only
WET_SOLID_BITS = 'contype="18" conaffinity="19"'     # the particles AND hands / props / the tab (the panel)
NOSE_BITS = 'contype="0" conaffinity="1"'            # the tab's nose plate: the hands only (its tip presses the panel)
V_P_DEFAULT = 2.8e-7                                 # m^3 per particle at r = 3.5 mm (bottle.V_P_CALIBRATED, in the cup)

CAN_DEFAULTS: dict[str, Any] = {
    "r_out": 0.033, "height": 0.1222, "wall": 0.0015, "n_sides": 24, "floor": 0.004, "top": 0.0015,
    "solid_top": 0.005,
    "mouth": (0.006, 0.026, 0.010),                  # x0, x1, half-width (m)
    "well": (-0.030, -0.014, 0.009),                 # x0, x1, half-width (m)
    "panel_clear": 0.0001,                           # gap to the mouth's sides (m, chosen)
    "panel_mass": 0.0005, "tau_peak": 0.14, "tau_res": 0.02, "x_peak_deg": 3.0, "soften_deg": 20.0,
    "panel_friction": 0.02, "panel_max_deg": 100.0,
    "tab_pivot_h": 0.0009, "tab_th": 0.0012, "nose_x": (-0.004, 0.012), "nose_hw": 0.006,
    "ring_len": 0.020, "ring_hw": 0.009, "ring_bend_deg": 30.0, "tab_mass": 0.001, "tab_armature": 2e-6,
    "tab_friction": 0.005, "tab_damping": 2e-5, "tab_max_deg": 110.0,
    "foot_r": 0.025, "mass": 0.13, "fill_count": 900, "particle_radius": 0.0035, "v_p": None, "fill_name": "soda",
    "rgba": (0.75, 0.10, 0.12, 0.35), "rgba_solid": (0.78, 0.12, 0.14, 0.25), "rgba_metal": (0.78, 0.80, 0.82, 1.0),
}


def _pose(ctx: BuildContext):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    return pos, quat


def can_dims(params: dict | None) -> dict:
    p = {**CAN_DEFAULTS, **(params or {})}
    d: dict[str, Any] = {"p": p}
    for k in ("r_out", "height", "wall", "floor", "top", "solid_top", "mass", "particle_radius", "foot_r"):
        d[k] = float(p[k])
    d["r_in"] = d["r_out"] - d["wall"]
    d["n"] = int(p["n_sides"])
    d["N"] = int(p["fill_count"])
    d["z_f"] = d["floor"]
    d["z_lid"] = d["height"] - d["top"]                    # underside of the lid (interior top)
    d["interior_profile"] = [[round(d["z_f"], 6), d["r_in"]], [round(d["z_lid"], 6), d["r_in"]]]
    d["V_interior"] = profile_volume(d["interior_profile"])
    d["v_p"] = float(p["v_p"]) if p.get("v_p") else V_P_DEFAULT
    d["m_p"] = P.PARTICLE_DEFAULTS["density_water"] * d["v_p"]
    return d


def _disc_minus_rects(R: float, rects: list[tuple[float, float, float]], n_arc: int = 24) -> list[np.ndarray]:
    """Convex pieces (2-D polygons, CCW) of the disc of radius R minus axis-aligned rectangles (x0, x1, half-width y)
    that are centred on y = 0 and do not overlap in x: the strips between them, and the two side pieces of each
    rectangle. Each piece is the disc cut by half-planes, hence convex."""
    def piece(xa, xb, ylo, yhi):
        # the region xa <= x <= xb, ylo <= y <= yhi inside the disc, sampled on its arcs
        xs = np.linspace(xa, xb, n_arc)
        top = np.minimum(np.sqrt(np.maximum(R * R - xs * xs, 0.0)), yhi)
        bot = np.maximum(-np.sqrt(np.maximum(R * R - xs * xs, 0.0)), ylo)
        keep = top > bot + 1e-6
        xs, top, bot = xs[keep], top[keep], bot[keep]
        pts = [(x, y) for x, y in zip(xs, bot)] + [(x, y) for x, y in zip(xs[::-1], top[::-1])]
        return np.asarray(pts)
    out = []
    edges = [-R]
    for x0, x1, _ in sorted(rects):
        edges += [x0, x1]
    edges.append(R)
    # strips between rectangles (full chord)
    for i in range(0, len(edges), 2):
        xa, xb = edges[i], edges[i + 1]
        if xb - xa > 1e-6:
            out.append(piece(xa, xb, -R, R))
    # side pieces of each rectangle
    for x0, x1, hw in sorted(rects):
        out.append(piece(x0, x1, hw, R))
        out.append(piece(x0, x1, -R, -hw))
    return [pc for pc in out if len(pc) >= 3]


def _prism_vertices(poly: np.ndarray, z0: float, z1: float) -> np.ndarray:
    v = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly]
    return np.asarray(v)


def panel_law(name: str, p: dict) -> BA.YieldLaw:
    return BA.breakaway_law(
        f"{name}_panel_hinge", "panel", float(p["tau_peak"]), x_peak=math.radians(float(p["x_peak_deg"])),
        soften=math.radians(float(p["soften_deg"])), residual=float(p["tau_res"]),
        refs=["estimate: ~15 N ring lift opens a can (no published acceptance value found; Crown Cork & Seal 10 lbf = "
              "44 N maximum design target; pop-and-tear testers 0-100 N)",
              "tau = 15 N x (10 / 17 mm levers) x 4 mm - frictionloss (derived from the estimate)"])


def _settle_container_xml(d: dict) -> str:
    ga = PROP_CONTACT
    g = [f'<geom name="s_floor" type="box" size="{f(d["r_in"] + 0.01)} {f(d["r_in"] + 0.01)} 0.005" '
         f'pos="0 0 {f(d["z_f"] - 0.005)}" {ga}/>']
    g += ring_of_boxes("s_tube", (d["r_in"], 0.0), (d["r_in"], 0.6), d["wall"], d["n"], ga)
    return "".join(g)


def settled_soda(d: dict) -> np.ndarray:
    pp = dict(P.PARTICLE_DEFAULTS)
    pp["radius"] = d["particle_radius"]
    key = {"r_in": d["r_in"], "t": d["wall"], "n": d["n"], "z_floor": d["z_f"], "N": d["N"], "r_p": d["particle_radius"]}
    pos = P.settled_positions("soda_can_fill", key, container_xml=lambda: _settle_container_xml(d),
                              init_pos=lambda: P.random_in_cylinder(d["N"], d["particle_radius"], d["r_in"], d["z_f"]),
                              mass=d["m_p"], p=pp, seconds=3.0)
    top = float(pos[:, 2].max()) + d["particle_radius"]
    if top > d["z_lid"] - 0.02:
        raise ValueError(f"a21_soda_can fill of {d['N']} particles reaches z={top:.3f}: no headspace for the panel")
    return pos


@register("a21_soda_can")
def build_soda_can(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = can_dims(params)
    p = d["p"]
    pos, quat = _pose(ctx)
    R = quat_to_mat(quat)
    ro, ri, t, zf, zl, H, n = d["r_out"], d["r_in"], d["wall"], d["z_f"], d["z_lid"], d["height"], d["n"]
    shell = f'{PROP_CONTACT} {SHELL_BITS} group="0" rgba="{fv(p["rgba"])}" mass="0"'
    solid = f'{PROP_CONTACT} {SOLID_BITS} group="0" rgba="{fv(p["rgba_solid"])}" mass="0"'
    metal = f'{PROP_CONTACT} {SOLID_BITS} group="0" rgba="{fv(p["rgba_metal"])}"'
    mx0, mx1, mhw = (float(v) for v in p["mouth"])
    wx0, wx1, whw = (float(v) for v in p["well"])
    assets, g = [], []
    # particle shells: floor, walls, the lid (disc minus the mouth)
    g.append(f'<geom name="{name}_floor" type="cylinder" size="{f(ro)} {f((zf - 0.001) / 2)}" '
             f'pos="0 0 {f((zf + 0.001) / 2)}" {shell}/>')
    g += ring_of_boxes(f"{name}_wall", (ri, 0.001), (ri, H), t, n, shell, extend=0.0005)
    for k, poly in enumerate(_disc_minus_rects(ro, [(mx0, mx1, mhw)])):
        assets.append(f'<mesh name="{name}_lid{k}_mesh" vertex="{fv(_prism_vertices(poly, zl, H).ravel())}"/>')
        g.append(f'<geom name="{name}_lid{k}" type="mesh" mesh="{name}_lid{k}_mesh" {shell}/>')
    # solid colliders: hull to 4 mm under the top, the top (disc minus the mouth and the well), feet
    z_hull = H - d["solid_top"]
    assets.append(f'<mesh name="{name}_hull_mesh" vertex="{fv(revolution_vertices([(ro, 0.002), (ro, z_hull)], 32))}"/>')
    g.append(f'<geom name="{name}_hull" type="mesh" mesh="{name}_hull_mesh" {solid}/>')
    for k, poly in enumerate(_disc_minus_rects(ro - 0.0005, [(wx0, wx1, whw), (mx0, mx1, mhw)])):
        assets.append(f'<mesh name="{name}_top{k}_mesh" vertex="{fv(_prism_vertices(poly, z_hull, H).ravel())}"/>')
        g.append(f'<geom name="{name}_top{k}" type="mesh" mesh="{name}_top{k}_mesh" {solid}/>')
    for i in range(6):
        a = 2 * math.pi * (i + 0.5) / 6
        g.append(f'<geom name="{name}_foot_{i}" type="sphere" size="0.002" '
                 f'pos="{fv((d["foot_r"] * math.cos(a), d["foot_r"] * math.sin(a), 0.002))}" {solid}/>')
    # scored panel (child body, M1 law on its hinge)
    law = panel_law(name, p)
    pm, pth = float(p["panel_mass"]), d["top"]
    plen, phw = mx1 - mx0, mhw - float(p["panel_clear"])
    Ip = pm * (plen ** 2) / 3                                   # plate about its edge (descriptive)
    arm = BA.armature_for(law.k_e, Ip)
    jx = BA.joint_xml(law, "hinge", (0.0, 1.0, 0.0), math.radians(float(p["panel_max_deg"])), armature=arm)
    jx = jx.replace("/>", f' frictionloss="{f(float(p["panel_friction"]))}"/>')
    z_mid = H - pth / 2
    panel_xml = (f'  <body name="{name}_panel" pos="{fv((mx0, 0.0, z_mid))}">\n'
                 f'    {jx}\n'
                 f'    <inertial pos="{f(plen / 2)} 0 0" mass="{f(pm)}" '
                 f'diaginertia="{fv((pm * (2 * phw) ** 2 / 12, pm * plen ** 2 / 12, pm * (plen ** 2 + 4 * phw ** 2) / 12))}"/>\n'
                 f'    <geom name="{name}_panel_g" type="box" size="{fv((plen / 2 - 0.0001, phw, pth / 2))}" '
                 f'pos="{f(plen / 2)} 0 0" {PROP_CONTACT} {WET_SOLID_BITS} rgba="0.70 0.72 0.75 1" mass="0"/>\n'
                 f'  </body>')
    # pull tab (child body, ordinary hinge)
    th, (nx0, nx1), nhw = float(p["tab_th"]), (float(v) for v in p["nose_x"]), float(p["nose_hw"])
    L, rhw, beta = float(p["ring_len"]), float(p["ring_hw"]), math.radians(float(p["ring_bend_deg"]))
    pivot = np.array([0.0, 0.0, H + float(p["tab_pivot_h"])])
    ring_c = np.array([nx0, 0.0, 0.0]) + 0.5 * L * np.array([-math.cos(beta), 0.0, math.sin(beta)])
    ring_q = (math.cos(beta / 2), 0.0, math.sin(beta / 2), 0.0)
    ring_end = np.array([nx0, 0.0, 0.0]) + L * np.array([-math.cos(beta), 0.0, math.sin(beta)])
    tm = float(p["tab_mass"])
    tab_xml = (f'  <body name="{name}_tab" pos="{fv(pivot)}">\n'
               f'    <joint name="{name}_tab_hinge" type="hinge" axis="0 1 0" pos="0 0 0" range="0 '
               f'{f(math.radians(float(p["tab_max_deg"])))}" limited="true" armature="{f(float(p["tab_armature"]))}" '
               f'damping="{f(float(p["tab_damping"]))}" frictionloss="{f(float(p["tab_friction"]))}" '
               f'solreflimit="0.004 1" solimplimit="0.95 0.99 0.001"/>\n'
               f'    <inertial pos="{f(-0.004)} 0 0.001" mass="{f(tm)}" diaginertia="{fv((1e-8, 3e-8, 3e-8))}"/>\n'
               f'    <geom name="{name}_tab_nose" type="box" size="{fv(((nx1 - nx0) / 2, nhw, th / 2))}" '
               f'pos="{f((nx0 + nx1) / 2)} 0 0" {PROP_CONTACT} {NOSE_BITS} rgba="{fv(p["rgba_metal"])}" mass="0"/>\n'
               f'    <geom name="{name}_tab_tip" type="capsule" size="{f(th / 2)}" '
               f'fromto="{f(nx1 - th / 2)} {f(-nhw)} 0 {f(nx1 - th / 2)} {f(nhw)} 0" {metal} mass="0"/>\n'
               f'    <geom name="{name}_tab_ring" type="box" size="{fv((L / 2, rhw, th / 2))}" pos="{fv(ring_c)}" '
               f'quat="{fv(ring_q)}" {metal} mass="0"/>\n'
               f'  </body>')
    # inertia of the rigid can: a thin-walled cylinder of its mass (descriptive)
    m = d["mass"]
    Rm = ro - t / 2
    I = (m * (Rm ** 2 / 2 + H ** 2 / 12), m * (Rm ** 2 / 2 + H ** 2 / 12), m * Rm ** 2)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(H / 2)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  ' + "\n  ".join(g) + "\n"
           + panel_xml + "\n" + tab_xml + "\n</body>")
    fill = str(p["fill_name"])
    pnames, water_xml, init = [], "", {}
    if d["N"] > 0:
        local = settled_soda(d)
        world = pos + local @ R.T
        pp = dict(P.PARTICLE_DEFAULTS)
        pp["radius"] = d["particle_radius"]
        pnames = P.particle_names(fill, d["N"])
        water_xml = "\n" + P.particle_bodies_xml(pnames, world, d["m_p"], pp)
        init = {nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(pnames, world)}
    const = {
        name: {"entity": name, "kind": "a21_soda_can", "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
               "radius": ro, "height": H, "inner_radius": ri,
               "interior_profile": d["interior_profile"], "V_interior": round(float(d["V_interior"]), 12),
               "mouth": {"x0": mx0, "x1": mx1, "half_width": mhw, "z": H,
                         "centre_local": [round((mx0 + mx1) / 2, 6), 0.0, H]},
               "well": {"x0": wx0, "x1": wx1, "half_width": whw, "depth": d["solid_top"]},
               "panel": {"entity": f"{name}_panel", "joint": f"{name}_panel_hinge", "hinge_local": [mx0, 0.0, z_mid],
                         "axis_local": [0.0, 1.0, 0.0], "length": plen, "half_width": phw, "mass": pm,
                         "law": law.as_constants(), "frictionloss": float(p["panel_friction"]), "armature": arm,
                         "open_torque": float(p["tau_peak"]) + float(p["panel_friction"]),
                         "max_deg": float(p["panel_max_deg"])},
               "tab": {"entity": f"{name}_tab", "joint": f"{name}_tab_hinge", "pivot_local": pivot.round(6).tolist(),
                       "axis_local": [0.0, 1.0, 0.0], "nose_x": [nx0, nx1], "ring_len": L, "ring_bend_deg":
                       float(p["ring_bend_deg"]), "ring_end_local": (pivot + ring_end).round(6).tolist(),
                       "lever_ring": round(abs(ring_end[0]), 6), "lever_nose": round(nx1 - 0.002, 6),
                       "max_deg": float(p["tab_max_deg"]), "frictionloss": float(p["tab_friction"]), "mass": tm,
                       "ring_lift_estimate_N": 15.0},
               "mass": m, "mass_full": round(m + d["N"] * d["m_p"], 6), "material": "aluminium",
               "aabb": [[-ro, -ro, 0.0], [ro, ro, round(H + 0.012, 6)]],
               "parts": [name, f"{name}_tab", f"{name}_panel"],
               "refs": ["catalog soda_can_12oz (211 x 413 can)", "bottle.V_P_CALIBRATED (v_p)",
                        "panel law: estimate"]},
    }
    if d["N"] > 0:
        const["_top"] = {"particles": {"entity": fill, "N": d["N"], "radius": d["particle_radius"], "v_p": d["v_p"],
                                       "start_container": name, "mass_each": round(d["m_p"], 9),
                                       "total_volume": round(d["N"] * d["v_p"], 12)}}
    hooks = [BA.BreakawayHook(name, [law]), JointLog(name, f"{name}_tab_hinge", "tab_q")]
    return ObjectParts(name=name, assets="".join(assets), worldbody=xml + water_xml,
                       entities={name: [name], f"{name}_tab": [f"{name}_tab"], f"{name}_panel": [f"{name}_panel"],
                                 **({fill: pnames} if pnames else {})},
                       object_frames={name: name, f"{name}_tab": f"{name}_tab", f"{name}_panel": f"{name}_panel"},
                       particles=pnames, unlogged_self_contacts=pnames, constants=const, init_qpos=init,
                       hooks=hooks)
