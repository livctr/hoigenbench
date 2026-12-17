"""Pet-care builders: a stainless-steel pet water bowl, a rubber mat, and the faucet emitter with
'old water' resting in the bowl at the start (ADL-090 "Refill the pet's water bowl").

    - {name: bowl, type: a15_pet_bowl, on_table: [0.32, 0.20]}            # stands on the mat (pos z = the mat's top)
    - {name: mat, type: a15_pet_mat, on_table: [0.32, 0.20]}
    - {name: faucet, type: a15_faucet_old_water, on_table: [-0.13, 0.36],
       params: {N: 400, old_water: {xy: [0.32, 0.20], count: 28}}}

`a15_pet_bowl` CALLS cup.build_cup unchanged at pet-bowl dimensions (a 20-sided ring of 3 mm wall boxes holding the water,
a smooth convex hull for the hands, a floor plate, six small feet) and adds the bowl's numbers to its constants:
V_brim (interior volume to the rim), the rim, and a 'full' level. Numbers [E estimate, U unverified, C chosen]:
* inner radius 50 mm at the floor, 66 mm at the rim, 42 mm deep inside, floor 5 mm: a small stainless pet bowl whose
  brim holds ~0.45 L (small dog / cat bowls are sold as 8-16 oz = 0.24-0.47 L, 5.5-7 in = 14-18 cm across over the rim,
  retail listings) [E / U]. The rolled rim lip of a real bowl is left out (the 3 mm wall is pinched directly).
* mass 0.15 kg [E: small 16 oz stainless bowls 0.12-0.18 kg in listings, U].
`a15_pet_mat`: a free silicone feeding mat lying flat, 0.30 x 0.22 x 0.003 m, 0.20 kg [E: placemat-size pet feeding mats
  ~30-48 cm x 20-30 cm, 0.15-0.4 kg, U]; contype 1 / conaffinity 1 like the furniture, so the bowl's feet, the water,
  the hands and the counter all meet it; friction 1.0 (the scene's support rule).
`a15_faucet_old_water`: faucet_emitter.build_faucet_emitter CALLED UNCHANGED (the declared plumbing mechanism) and K
  more water particles of the same model (radius, v_p, mass) placed resting on the bowl's floor at `old_water.xy`
  (hexagonal grid, one layer). They belong to the same entity ("water", logged in log["particles"] AFTER the emitter's
  N) and the same unlogged particle group, but NOT to the emitter hook's list: the hook releases only its own N parked
  particles, in its own order, and never reads or writes the old water. Constants: objects.<name>.old_water
  {first, count, names}. A task that moves the bowl must move old_water.xy with it (tasks/pet_water_bowl/perturb.py).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from . import particles as P
from ._geom import f, fv
from .base import BuildContext, ObjectParts, register
from .cup import build_cup, cup_dims
from .faucet_emitter import build_faucet_emitter

BOWL: dict[str, Any] = {
    "inner_radius_bottom": 0.050, "inner_radius_top": 0.066, "inner_height": 0.042, "wall": 0.003, "floor": 0.005,
    "n_sides": 20, "mass": 0.15, "rgba": (0.80, 0.81, 0.83, 1.0), "smooth_walls": True,
    "on_mat": 0.003,             # m: the bowl stands on the mat (its base raised by the mat's thickness)
}
MAT: dict[str, Any] = {"size": (0.30, 0.22, 0.003), "mass": 0.20, "rgba": (0.30, 0.55, 0.62, 1.0)}
MAT_CONTACT = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1" group="0"'


@register("a15_pet_bowl")
def build_pet_bowl(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**BOWL, **(params or {})}
    cp = {k: p[k] for k in ("inner_radius_bottom", "inner_radius_top", "inner_height", "wall", "floor", "n_sides",
                            "mass", "rgba", "smooth_walls") + (("hollow",) if p.get("hollow") else ())}
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    pos[2] += float(p["on_mat"])
    parts = build_cup(name, cp, dataclasses.replace(ctx, pos=pos))
    d = cup_dims(cp)
    c = parts.constants[name]
    c.update({"kind": "pet_bowl", "builder": "a15_pet_bowl", "V_brim": c["V_cup"], "inner_radius_top": d["rt"],
              "inner_radius_bottom": d["rb"], "floor_z": d["z0"],
              "refs": ["small stainless pet bowls 8-16 oz, 14-18 cm across (retail listings) [U]",
                       "mass 0.12-0.18 kg (listings) [U]"]})
    return parts


@register("a15_pet_mat")
def build_pet_mat(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**MAT, **(params or {})}
    sx, sy, sz = (float(v) for v in p["size"])
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    pos[2] += sz / 2
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    m = float(p["mass"])
    I = (m * (sy ** 2 + sz ** 2) / 12, m * (sx ** 2 + sz ** 2) / 12, m * (sx ** 2 + sy ** 2) / 12)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 0" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
           f'  <geom name="{name}_slab" type="box" size="{fv((sx / 2, sy / 2, sz / 2))}" {MAT_CONTACT} '
           f'rgba="{fv(p["rgba"])}"/>\n</body>')
    const = {"entity": name, "kind": "mat", "builder": "a15_pet_mat", "size": [sx, sy, sz], "mass": m,
             "half_extents": [sx / 2, sy / 2, sz / 2], "top_z_local": sz / 2,
             "refs": ["pet feeding mats ~30-48 x 20-30 cm, 0.15-0.4 kg (listings) [U]"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: const})


def old_water_positions(xy, z: float, r_disk: float, r: float, count: int, gap: float = 0.0006) -> np.ndarray:
    """`count` sphere centres on a hexagonal grid inside a disk (one layer at height z), nearest the centre first."""
    s = 2 * r + gap
    pts = []
    n = int(math.ceil(r_disk / s)) + 1
    for j in range(-n, n + 1):
        for i in range(-n, n + 1):
            x, y = (i + 0.5 * (j % 2)) * s, j * s * math.sqrt(3) / 2
            if x * x + y * y <= r_disk * r_disk:
                pts.append((x, y))
    pts.sort(key=lambda q: (q[0] ** 2 + q[1] ** 2, q[1], q[0]))
    if len(pts) < count:
        raise ValueError(f"old water: only {len(pts)} particles fit in one layer of radius {r_disk:.3f} m")
    out = np.array([(float(xy[0]) + a, float(xy[1]) + b, z) for a, b in pts[:count]], float)
    return out


@register("a15_faucet_old_water")
def build_faucet_old_water(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    params = dict(params or {})
    ow = dict(params.pop("old_water", None) or {})
    parts = build_faucet_emitter(name, params, ctx)
    if not ow or int(ow.get("count", 0)) <= 0:
        return parts
    pt = parts.constants["_top"]["particles"]
    r, v_p = float(pt["radius"]), float(pt["v_p"])
    K = int(ow["count"])
    deck = float(ctx.table_top_z if ctx.table_top_z is not None else 0.0)
    # resting on the bowl's inner floor: deck + mat thickness + bowl floor + r + 0.5 mm [the bowl / mat builders' numbers]
    z = deck + float(ow.get("mat_t", MAT["size"][2])) + float(ow.get("floor", BOWL["floor"])) + r + 0.0005
    r_disk = float(ow.get("r_disk", BOWL["inner_radius_bottom"] - r - 0.001))
    pos = old_water_positions(ow["xy"], z, r_disk, r, K)
    fill = str(pt["entity"])
    names = P.particle_names(f"{fill}_old", K)      # "water_old_p000": the audit groups "water_*" bodies with the water
    pp = dict(P.PARTICLE_DEFAULTS)
    pp["radius"] = r
    m_p = P.PARTICLE_DEFAULTS["density_water"] * v_p
    xml = P.particle_bodies_xml(names, pos, m_p, pp)
    first = len(parts.particles)
    parts.worldbody = parts.worldbody + "\n" + xml
    parts.entities[fill] = list(parts.entities[fill]) + names
    parts.particles = list(parts.particles) + names
    parts.unlogged_self_contacts = list(parts.unlogged_self_contacts) + names
    parts.init_qpos.update({nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(names, pos)})
    c = parts.constants[name]
    c["builder"] = "a15_faucet_old_water"
    c["old_water"] = {"first": first, "count": K, "names": [names[0], names[-1]], "xy": [float(v) for v in ow["xy"]],
                      "z": round(z, 6), "volume_ml": round(K * v_p * 1e6, 3),
                      "note": "not the emitter's: resting in the bowl at the start, never moved by the hook"}
    pt["N_total"] = first + K
    pt["old_water"] = {"first": first, "count": K}
    return parts
