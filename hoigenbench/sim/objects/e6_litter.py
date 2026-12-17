"""ADL-091 scoop_litter: the cat litter in the hooded box as a RIGID packed bed plus a LOOSE top
layer of frictional granular particles (the yogurt `bed_z` idea of e6_yogurt.py, applied to a tray). New file;
scene.py discovers it. No hook, no adhesion: the grains are plant physics (rigid spheres on free joints).

    - {name: litter, type: e6_litter_bed, on_table: [0.0, 0.30], params: {clear: [[x, y], ...]}}

Frame: the litter box's frame (same `on_table` as the a4_hinged box: the centre of its base on the table top, z up).
  * BED `<name>_bed` (static body, one box geom, contype 1 / conaffinity 1 like the box): the packed lower litter,
    from the tray floor (floor_z) to floor_z + bed_h over the tray's inner area. The clumps rest on it.
  * GRAINS `<name>_pNNN` (entity `<name>`, logged in log["particles"] in this order): `count` frictional spheres
    (a22_rice's grain model: condim 3, priority 2, particles.py's stiff contact and bitmask contype 2 / conaffinity 3:
    they meet the body, the box, the bed and every prop with conaffinity bit 2, e.g. grasp_object water_contact: true)
    on the bed, one grain deep, on a jittered hex lattice (no overlap, no settle needed: they start at rest), drawn
    at random from the lattice sites that keep `clear_r` from every point of `clear` (the clumps' world xy: the
    clumps sit in the loose layer, never on a lattice grain) plus a CUSHION under each clear point: the lattice
    grains within `cushion_r` of it (the clump rests on them, one grain (6 mm) above the bed, so a scoop's lip that
    slides on the bed passes under it, as it passes under a clump lying in loose litter). tasks/scoop_litter/perturb.py
    moves the clear points with the clumps.
Scene choice (cost, stated): a 1.5 cm layer of 6 mm grains over the 0.38 x 0.28 m tray is ~8500 particles
(feasibility.md) at ~150-250 ms/step; here the lower 9 mm is rigid (nothing in the task digs that deep: the scoop
slides on the bed under a clump) and only the top grain layer is particles, at `count` (default 1100, ~40 % of a full
monolayer: loose litter scattered over the packed surface).

Numbers ([V] seen at the source, [D] derived, [E] estimate, [C] chosen):
  rolling friction 1 mm (condim 6) [C: litter granules are angular and do not roll; a smooth sphere rolls under any push,
  so a clump on loose spheres slides away from a scoop's lip. mu_r / r = 0.33 ~ the rolling resistance of an angular
  grain] ;
  grain radius 3 mm [C: the task's planned 6 mm grains (text.md adaptation 2); real bentonite 0.35-1.7 mm, US 9,185,878
  [V]]; grain density 1800 kg/m3 [D: litter bulk 0.96-1.2 g/cm3 [V, US 9,185,878] / random packing ~0.6]; friction 0.7
  [E: angle of repose of granular clay litter ~35 deg, tan 0.7]; bed 9 mm + one 6 mm grain layer = the task's 1.5 cm
  litter layer [C].
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import particles as P
from ._geom import f, fv, quat_to_mat
from .base import BuildContext, ObjectParts, register

GRAIN: dict[str, Any] = {"radius": 0.003, "friction": 0.7, "condim": 6, "torsion": 0.005, "rolling": 0.001, "solref": (0.004, 1.0),
                         "solimp": (0.95, 0.99, 0.001), "margin": 0.0, "rgba": (0.78, 0.74, 0.66, 1.0),
                         "density": 1800.0}
DEFAULTS: dict[str, Any] = {"interior": [[-0.192, -0.142], [0.192, 0.142]], "floor_z": 0.008, "bed_h": 0.009,
                            "count": 1100, "seed": 0, "clear": [], "clear_r": 0.022, "cushion_r": 0.015, "gap": 0.0006, "grain": {},
                            "bed_rgba": [0.70, 0.66, 0.58, 1.0]}
BED = 'condim="3" friction="1.0 0.005 0.0001" contype="1" conaffinity="1"'


def lattice(lo, hi, r: float, gap: float, rng) -> np.ndarray:
    """Hex lattice sites (xy) inside [lo + r, hi - r] with spacing 2r + gap, each jittered by < gap / 2."""
    s = 2 * r + gap
    xs, ys = [], []
    y, row = lo[1] + r, 0
    while y <= hi[1] - r + 1e-9:
        x = lo[0] + r + (s / 2 if row % 2 else 0.0)
        while x <= hi[0] - r + 1e-9:
            xs.append(x)
            ys.append(y)
            x += s
        y += s * math.sqrt(3) / 2
        row += 1
    pts = np.c_[xs, ys]
    return pts + rng.uniform(-gap / 2.2, gap / 2.2, pts.shape)


@register("e6_litter_bed")
def build_litter_bed(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**DEFAULTS, **(params or {})}
    gp = {**GRAIN, **(d.get("grain") or {})}
    r = float(gp["radius"])
    (x0, y0), (x1, y1) = d["interior"]
    fz, bh = float(d["floor_z"]), float(d["bed_h"])
    o = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q = np.asarray(ctx.quat, float) if ctx.quat is not None else np.array([1.0, 0, 0, 0])
    R = quat_to_mat(q)
    rng = np.random.default_rng(int(d["seed"]))
    sites = lattice((x0, y0), (x1, y1), r, float(d["gap"]), rng)
    sw = o[:2] + sites @ R[:2, :2].T
    keep = np.ones(len(sites), bool)
    for c in d["clear"] or []:
        keep &= np.linalg.norm(sw - np.asarray(c[:2], float), axis=1) >= float(d["clear_r"]) + r
    idx = np.nonzero(keep)[0]
    n = min(int(d["count"]), len(idx))
    pick = np.sort(rng.choice(idx, n, replace=False))
    cush = []                                             # a cushion of grains under each clump (on the lattice)
    for c in d["clear"] or []:
        lc = (np.asarray(c[:2], float) - o[:2]) @ R[:2, :2]
        cush.append(None)
        hx = lattice(np.array([-0.04, -0.04]), np.array([0.04, 0.04]), r, float(d["gap"]), rng)
        hx = hx - hx.mean(axis=0)
        cush[-1] = lc + hx[np.linalg.norm(hx, axis=1) <= float(d["cushion_r"])]
    xy = np.vstack([sites[pick]] + cush) if cush else sites[pick]
    n_c = len(xy) - n
    n = len(xy)
    loc = np.c_[xy, np.full(n, fz + bh + r + 0.0001)]
    world = o + loc @ R.T
    mass = float(gp["density"]) * 4.0 / 3.0 * math.pi * r ** 3
    names = P.particle_names(name, n)
    bc = np.array([(x0 + x1) / 2, (y0 + y1) / 2, fz + bh / 2])
    bed = (f'<body name="{name}_bed" pos="{fv(o + R @ bc)}" quat="{fv(q)}">'
           f'<geom name="{name}_bed" type="box" size="{f((x1 - x0) / 2)} {f((y1 - y0) / 2)} {f(bh / 2)}" {BED} '
           f'rgba="{fv(d["bed_rgba"])}"/></body>')
    ga = P.particle_geom_attrs({k: gp[k] for k in ("radius", "friction", "condim", "solref", "solimp", "margin",
                                                   "rgba")})
    ga = ga.replace(f'friction="{f(gp["friction"])} 0.005 0.0001"',
                    f'friction="{f(gp["friction"])} {f(gp["torsion"])} {f(gp["rolling"])}"')
    grains = "\n".join(f'<body name="{nm}" pos="{fv(x)}"><freejoint name="{nm}"/><geom name="{nm}" {ga} '
                       f'mass="{f(mass)}"/></body>' for nm, x in zip(names, world))
    top_world = float((o + R @ np.array([0, 0, fz + bh]))[2])
    const = {"entity": name, "kind": "litter", "builder": "e6_litter_bed",
             "bed": {"body": f"{name}_bed", "top_z_world": round(top_world, 5), "h": bh,
                     "note": "the packed lower litter as a rigid static box (scene choice: cost)"},
             "particles": {"entity": name, "N": n, "radius": r, "mass_each": round(mass, 9),
                           "friction": float(gp["friction"]), "condim": int(gp["condim"]),
                           "sites_free": int(len(idx)), "cushion_grains": int(n_c)},
             "clear": [list(map(float, c[:2])) for c in (d["clear"] or [])], "clear_r": float(d["clear_r"])}
    parts = ObjectParts(name=name, worldbody=bed + "\n" + grains, entities={name: names + [f"{name}_bed"]},
                        constants={name: const}, particles=names, unlogged_self_contacts=names)
    parts.init_qpos.update({nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0]
                            for nm, x in zip(names, world)})
    parts.constants["_top"] = {"particles": {"entity": name, "N": n, "radius": r, "mass_each": round(mass, 9),
                                             "source": "e6_litter_bed"}}
    return parts
