"""Kitchen objects for ADL-050 "Peel a carrot" (tasks/peel_carrot; 2026-11-14).

`carrot_rigid`: a rigid carrot, a 24-sided frustum (one convex mesh).
  * 180 mm long, radius 14 mm at the crown (the thick end) tapering to 5 mm at the tip, mass 61 g.
    - USDA FoodData Central lists a medium raw carrot as 61 g, 5.5-7.5 in (14-19 cm) long (V-cit; FDC 170393
      portion table).
    - The radii are estimates. The frustum's volume x a density of ~1.04 g/cm3 gives ~57 g, consistent with 61 g.
  * **Rigid.** The skin is NOT removed by the peeler: no material removal in MuJoCo (tasks/peel_carrot/source/
    feasibility.md). A carrot is stiff, so its shape is not the stand-in; the peeling is.
  * Frame: the centre of the crown face, +x along the axis towards the tip.
  * Constants: `length`, `r_crown`, `r_tip`, `axis_local`, `crown_local`, `tip_local`.
  * `on_board`: {xy, z_surface, yaw_deg}. The builder places the carrot lying on a surface at height z_surface (world),
    resting on its lowest generatrix, with its axis at yaw_deg (crown -> tip). `pos` / `on_table` are then ignored.
  * Contact: friction 0.5 against the board (wet vegetable on wood, estimate; MuJoCo's max rule makes it 1.0 against
    a friction-1 board, as everywhere: r5_common lesson 7), torsional 3e-4 m, rolling 3e-5 m.

`swivel_peeler`: a straight swivel vegetable peeler.
  * Handle: a capsule of radius 11 mm, 108 mm long (the catalog's `peeler_swivel` handle: 22 mm, ~180 mm overall,
    40 g; estimates).
  * A loop frame at the front: two rails 8 mm either side of the axis, joined at the tip. The blade hangs 3 mm below
    the rails, so its edge meets the food first.
  * The blade (`<name>_blade`, its own entity) on a hinge along the handle axis (the swivel):
    - 46 x 10 x 1 mm;
    - range +-35 deg, with a light centring spring of 0.003 N m/rad (estimates: swivel peelers turn freely through
      about +-30-40 deg, a stop at each end);
    - damping 1e-4 N m s/rad, armature 1e-6 kg m2 (chosen for stability of the 3 g blade at dt 2 ms).
  * Total mass 40 g (catalog estimate): handle 34 g, blade 3 g, frame 3 g.
  * Frame: the handle's axis, origin at the handle's back end, +x towards the blade. Lying flat on the table, the
    handle rests on its capsule (z = 11 mm).
  * Constants: `blade` {entity, joint, edge_half_length, axis_local, centre_local}, `handle` {radius, length}.

Bitmasks: contype 16 / conaffinity 17 (props): they meet the body, the furniture and each other.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv

BITS = 'contype="16" conaffinity="17"'
VEG = 'condim="4" friction="0.5 0.0003 0.00003" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
STEEL = 'condim="4" friction="0.4 0.0003 0.00003" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
BLADE_DROP = 0.003   # the blade (and its swivel axis) sits 3 mm below the loop's rails, so its edge leads (as real
                     # swivel peelers: the edge stands proud of the frame; estimate); rig v1 had the rails touch first
PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'

CARROT: dict[str, Any] = {"length": 0.180, "r_crown": 0.014, "r_tip": 0.005, "mass": 0.061, "n_sides": 24,
                          "rgba": (0.93, 0.47, 0.10, 1.0)}
PEELER: dict[str, Any] = {"handle_r": 0.011, "handle_len": 0.108, "rail_dy": 0.008, "rail_r": 0.0015,
                          "blade_len": 0.046, "blade_w": 0.010, "blade_t": 0.001, "swivel_deg": 35.0,
                          "swivel_k": 0.003, "swivel_damp": 1e-4, "swivel_arm": 1e-6, "mass": 0.040,
                          "blade_mass": 0.003, "rgba": (0.15, 0.55, 0.25, 1.0)}


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def carrot_dims(params: dict | None) -> dict:
    p = {**CARROT, **(params or {})}
    L, R, r = float(p["length"]), float(p["r_crown"]), float(p["r_tip"])
    return {"p": p, "L": L, "R": R, "r": r, "taper": math.atan2(R - r, L)}


def carrot_pose_on(d: dict, on: dict) -> tuple[np.ndarray, np.ndarray]:
    """Lying on a flat surface: the lowest generatrix on the surface, so the axis tilts down towards the tip by the
    taper angle."""
    yaw = math.radians(float(on.get("yaw_deg", 0.0)))
    a = d["taper"]
    # in the carrot frame, the lowest generatrix runs from (0, 0, -R) to (L, 0, -r); tilt about local y by +a
    # (tip down: x -> (cos a, 0, -sin a)) so it lies flat; the crown centre then sits R cos(a) above the surface
    qy = np.array([math.cos(a / 2), 0, math.sin(a / 2), 0])
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    q = _qmul(qz, qy)
    xy = np.asarray(on["xy"], float)           # the carrot's middle (along its axis) in world xy
    ax = np.array([math.cos(yaw), math.sin(yaw)]) * math.cos(a)
    crown_xy = xy - ax * d["L"] / 2
    z = float(on["z_surface"]) + d["R"] * math.cos(a) + 0.0003
    return np.array([crown_xy[0], crown_xy[1], z]), q


@register("carrot_rigid")
def build_carrot_rigid(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = carrot_dims(params)
    p = d["p"]
    if p.get("on_board"):
        pos, quat = carrot_pose_on(d, p["on_board"])
    else:
        pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float) + [0, 0, d["R"]]
        quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    n, L, R, r = int(p["n_sides"]), d["L"], d["R"], d["r"]
    v = []
    for k in range(n):
        th = 2 * math.pi * (k + 0.5) / n
        v.append((0.0, R * math.cos(th), R * math.sin(th)))
        v.append((L, r * math.cos(th), r * math.sin(th)))
    m = float(p["mass"])
    xc = L * (R ** 2 + 2 * R * r + 3 * r ** 2) / (4 * (R ** 2 + R * r + r ** 2))     # frustum centroid from the crown
    ra = (R + r) / 2
    I = (m * ra ** 2 / 2, m * (3 * ra ** 2 + L ** 2) / 12, m * (3 * ra ** 2 + L ** 2) / 12)
    assets = f'<mesh name="{name}_mesh" vertex="{fv(np.asarray(v).ravel())}"/>'
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="{f(xc)} 0 0" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
           f'  <geom name="{name}_body" type="mesh" mesh="{name}_mesh" {VEG} {BITS} rgba="{fv(p["rgba"])}"/>\n'
           f'  <geom name="{name}_greens" type="cylinder" size="0.004 0.004" pos="-0.004 0 0" euler="0 1.5708 0" '
           f'contype="0" conaffinity="0" mass="0" rgba="0.25 0.55 0.15 1"/>\n'
           f'</body>')
    c = {"entity": name, "kind": "carrot", "length": L, "r_crown": R, "r_tip": r, "mass": m,
         "axis_local": [1.0, 0.0, 0.0], "crown_local": [0.0, 0.0, 0.0], "tip_local": [L, 0.0, 0.0],
         "refs": ["USDA FoodData Central FDC 170393 (carrots, raw): medium 61 g (V-cit)", "radii: estimate"]}
    return ObjectParts(name=name, assets=assets, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})


@register("swivel_peeler")
def build_swivel_peeler(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**PEELER, **(params or {})}
    hr, hl = float(p["handle_r"]), float(p["handle_len"])
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float) + [0, 0, hr]
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    dy, rr = float(p["rail_dy"]), float(p["rail_r"])
    bl, bw, bt = float(p["blade_len"]), float(p["blade_w"]), float(p["blade_t"])
    x0 = hl                                     # the loop starts at the handle's front end
    x_b = x0 + 0.004 + bl / 2                   # blade centre
    x_tip = x0 + 0.008 + bl
    m, mb = float(p["mass"]), float(p["blade_mass"])
    mh = m - mb
    g = f'{PROP} {BITS} rgba="{fv(p["rgba"])}"'
    gs = f'{STEEL} {BITS} rgba="0.80 0.80 0.84 1"'
    sw = math.radians(float(p["swivel_deg"]))
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="{f(hl * 0.45)} 0 0" mass="{f(mh)}" diaginertia="{fv((mh * hr ** 2 / 2, mh * hl ** 2 / 12, mh * hl ** 2 / 12))}"/>\n'
           f'  <geom name="{name}_handle" type="capsule" fromto="{f(hr)} 0 0 {f(hl - hr * 0.3)} 0 0" size="{f(hr)}" {g}/>\n'
           f'  <geom name="{name}_rail_l" type="capsule" fromto="{f(x0 - 0.004)} {f(dy)} 0 {f(x_tip)} {f(dy)} 0" size="{f(rr)}" {gs} mass="0"/>\n'
           f'  <geom name="{name}_rail_r" type="capsule" fromto="{f(x0 - 0.004)} {f(-dy)} 0 {f(x_tip)} {f(-dy)} 0" size="{f(rr)}" {gs} mass="0"/>\n'
           f'  <geom name="{name}_rail_tip" type="capsule" fromto="{f(x_tip)} {f(-dy)} 0 {f(x_tip)} {f(dy)} 0" size="{f(rr)}" {gs} mass="0"/>\n'
           f'  <body name="{name}_blade" pos="{f(x_b)} 0 {f(-BLADE_DROP)}">\n'
           f'    <joint name="{name}_swivel" type="hinge" axis="1 0 0" range="{f(-sw)} {f(sw)}" limited="true" '
           f'stiffness="{f(float(p["swivel_k"]))}" damping="{f(float(p["swivel_damp"]))}" armature="{f(float(p["swivel_arm"]))}"/>\n'
           f'    <inertial pos="0 0 0" mass="{f(mb)}" diaginertia="{fv((mb * bw ** 2 / 12, mb * bl ** 2 / 12, mb * bl ** 2 / 12))}"/>\n'
           f'    <geom name="{name}_blade_g" type="box" size="{f(bl / 2)} {f(bw / 2)} {f(bt / 2)}" {gs}/>\n'
           f'  </body>\n'
           f'</body>')
    c = {"entity": name, "kind": "swivel_peeler", "mass": m, "parts": [f"{name}_blade"], "blade_drop": BLADE_DROP,
         "handle": {"radius": hr, "length": hl, "axis_local": [1.0, 0.0, 0.0]},
         "blade": {"entity": f"{name}_blade", "joint": f"{name}_swivel", "centre_local": [x_b, 0.0, -BLADE_DROP],
                   "axis_local": [1.0, 0.0, 0.0], "edge_half_length": bl / 2, "width": bw,
                   "swivel_range_deg": float(p["swivel_deg"]), "swivel_k": float(p["swivel_k"])},
         "refs": ["catalog peeler_swivel (estimates: 180 mm, 22 mm handle, 40 g)", "swivel range / spring: estimate"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], f"{name}_blade": [f"{name}_blade"]},
                       object_frames={name: name}, constants={name: c})
