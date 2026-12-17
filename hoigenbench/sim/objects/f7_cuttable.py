"""Cuttable objects and blade tools for the cutting tasks (2026-11-21): builders on the shared
stress-driven fracture law (_f7_fracture.py).

    f7_cuttable   a solid of revolution-like food item (an ellipsoid from a catalog entry: the tomato) as a bonded
                  lattice of slab cells along its local x axis. Every slab is a visible convex mesh with a ridged rim
                  (the ridge guides a blade edge into the nearest lattice plane, as tissue yields sideways under a real
                  edge); neighbouring slabs are bonded by a ligament grid (FractureHook). NO slab is free at the start
                  and no bond is ever released except by the blade-pressure criterion.
    f7_blade_tool a catalog tool (the chef's knife) whose blade part is a full-flat-ground wedge (convex mesh: spine
                  thickness = the catalog box's, edge flat EDGE_FLAT) instead of a flat box, with the blade's own
                  friction (priority 1). Same frame, mass and catalog constants as the grasp_object it replaces.

Sources: Li, Li & Liu 2012 (J Food Eng 111:82-91): tomato exocarp tension failure stress 0.421-0.582 MPa, mesocarp
compression failure stress 0.122-0.229 MPa; Potyondy & Cundall 2004 (Int J Rock Mech Min Sci 41:1329-1364): bonded
lattice whose bonds fail at a strength; Atkins 2009 (The Science and Engineering of Cutting): cutting = separation
work + friction; McCarthy, Hussey & Gilchrist 2007 (Eng Fract Mech 74:2205-2224): cutting force scales with the edge
radius of the blade.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from ._f7_fracture import K_REF, OMEGA_MAX, ZETA, Blade, FractureHook, Interface, bond_stiffness
from .base import BuildContext, ObjectParts, register
from .grasp_object import OBJ_BITS, build_grasp_object, resolve_entry

SIGMA_SKIN = 0.50e6     # Pa, sourced: tomato exocarp tension failure stress 0.421-0.582 MPa (Li 2012), mid
SIGMA_FLESH = 0.18e6    # Pa, sourced: tomato mesocarp compression failure stress 0.122-0.229 MPa (Li 2012), mid
EDGE_WIDTH = 1.0e-4     # m, chosen: bearing width of a used household knife edge (sharp edges have 1-10 um radius,
                        # McCarthy 2007; a wider edge needs MORE force, so this is the conservative side)
KAPPA = 5.0e6           # N/m^3, chosen (numerical): bond stiffness per area; E_eff = kappa * pitch ~ 22 kPa, ~35x below
                        # the mesocarp modulus 0.73-0.85 MPa (Li 2012): rigid cells cannot deform locally round a blade
PITCH = 0.0044          # m, chosen: lattice pitch (a 66 mm tomato = 16 cells of 4.1 mm; the rubric's cuts are >= 6 mm apart)
LIG_PITCH = 0.005       # m, chosen: ligament grid pitch = the process zone delta
RIDGE = 0.0015          # m, chosen: the slab rim's ridge height (faces lower than the mid-plane by this)
GAP = 0.0002            # m, chosen: clearance between neighbouring slab meshes (the bond, not contact, holds them)
NPOLY = 20              # rim polygon
MU_CELL = 0.5           # chosen: tomato on board / flesh on flesh sliding friction (wet fruit; no sourced value found)
MU_BLADE = 0.3          # chosen: wet fruit flesh on steel (no sourced value found)
EDGE_FLAT = 1.0e-4      # m: the wedge mesh's edge flat (geometry only; the pressure uses the blade's edge_width)
FIBER_BIT = 32          # collision bit shared by blade geoms (contype) and ligament fibers (conaffinity) only
FIBER_R, FIBER_HL = 0.0008, 0.002      # m, chosen: fiber capsule radius / half length across the interface
CELL_CONTACT = 'condim="4" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'


def _fv(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def vgrind(entry: dict, part: str = "blade") -> dict:
    """The wedge that replaces box part `part` (catalog convention: the edge on the box's local -y face, length along
    x, thickness along z). Returns the mesh vertices (box frame), the edge line and cutting direction (object frame)."""
    p = next(q for q in entry["parts"] if q.get("name") == part)
    if (p.get("primitive") or p.get("type")) != "box":
        raise ValueError(f"f7 vgrind: part {part!r} is not a box")
    if p.get("quat") is not None and not np.allclose(p["quat"], (1, 0, 0, 0)):
        raise ValueError("f7 vgrind: a rotated blade box is not supported")
    sx, sy, sz = (float(v) for v in p["size"][:3])
    c = np.asarray(p.get("pos", (0, 0, 0)), float)
    e = EDGE_FLAT / 2
    verts = [(sgn * sx, -sy, z) for sgn in (-1, 1) for z in (-e, e)] + \
            [(sgn * sx, sy, z) for sgn in (-1, 1) for z in (-sz, sz)]
    return {"verts": verts, "p0": (c + (-sx, -sy, 0)).tolist(), "p1": (c + (sx, -sy, 0)).tolist(),
            "cut_dir": [0.0, -1.0, 0.0], "spine": 2 * sz, "height": 2 * sy,
            "half_angle_deg": math.degrees(math.atan(sz / (2 * sy)))}


@register("f7_blade_tool")
def build_blade_tool(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """params: catalog (or entry), blade_part ('blade'), blade_friction (MU_BLADE). The grasp_object of the catalog
    entry with its blade box replaced by the wedge mesh; constants as grasp_object + constants['blade']."""
    entry = resolve_entry(params)
    part = str(params.get("blade_part", "blade"))
    mu = float(params.get("blade_friction", MU_BLADE))
    out = build_grasp_object(name, params, ctx)
    V = vgrind(entry, part)
    gname = f"{name}_{part}"
    pat = re.compile(rf'<geom name="{re.escape(gname)}" type="box" size="[^"]*"([^>]*)/>')
    mt = pat.search(out.worldbody)
    if mt is None:
        raise ValueError(f"f7_blade_tool {name}: geom {gname} not found")
    rest = mt.group(1)
    rest = re.sub(r'friction="[^"]*"', f'friction="{mu:.4g} 0.01 0.001" priority="1"', rest)
    rest = rest.replace('contype="16"', f'contype="{16 | FIBER_BIT}"')     # the blade also meets cuttables' fibers
    out.worldbody = out.worldbody.replace(mt.group(0), f'<geom name="{gname}" type="mesh" mesh="{gname}_wedge"{rest}/>')
    out.assets += f'<mesh name="{gname}_wedge" vertex="{_fv(np.asarray(V["verts"]).ravel())}"/>'
    out.constants[name]["blade"] = {
        "geoms": [gname], "p0": V["p0"], "p1": V["p1"], "cut_dir": V["cut_dir"], "spine": V["spine"],
        "height": V["height"], "half_angle_deg": V["half_angle_deg"], "friction": mu,
        "friction_label": "chosen: wet fruit flesh on steel (no sourced value found)",
        "note": "full flat grind wedge (convex mesh) in place of the catalog's flat box; builder f7_blade_tool"}
    out.constants[name]["builder"] = "f7_blade_tool"
    return out


def _blade_from_params(b: dict) -> Blade:
    """{object, catalog (or entry), part, edge_width}: the blade of an f7_blade_tool named `object`; or explicit
    {body, geoms, p0, p1, cut_dir, edge_width}."""
    w = float(b.get("edge_width", EDGE_WIDTH))
    if "p0" in b:
        return Blade(body=str(b["body"]), geoms=[str(g) for g in b["geoms"]], p0=b["p0"], p1=b["p1"],
                     cut_dir=b["cut_dir"], edge_width=w)
    part = str(b.get("part", "blade"))
    V = vgrind(resolve_entry(b), part)
    obj = str(b["object"])
    return Blade(body=obj, geoms=[f"{obj}_{part}"], p0=V["p0"], p1=V["p1"], cut_dir=V["cut_dir"], edge_width=w)


def _clip_below(ring: list, zf: float) -> list:
    """Clip a convex (y, z) ring polygon to the half plane z >= zf (Sutherland-Hodgman); the cut edge is the flat."""
    out = []
    n = len(ring)
    for i in range(n):
        p, q = ring[i], ring[(i + 1) % n]
        pin, qin = p[1] >= zf, q[1] >= zf
        if pin:
            out.append(p)
        if pin != qin:
            f = (zf - p[1]) / (q[1] - p[1])
            out.append((p[0] + f * (q[0] - p[0]), zf))
    return out


@register("f7_cuttable")
def build_cuttable(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """params: catalog (an entry with ONE ellipsoid part, origin at its lowest point: tomato_rigid), blades (list, see
    _blade_from_params), and optional pitch, lig_pitch, sigma_skin, sigma_flesh, kappa, mu, ridge, groove ('level' | 'radial'). The lattice axis is the
    object's local x. Constants keep the catalog entry's name, dims and mass (the rubric reads those).
    Opt-in (absent = the old byte-identical scene): flat_d (m) = diameter of a flat resting patch at the
    bottom (every slab ring clipped by one horizontal plane; origin moved up onto the patch)."""
    from hoigenbench.grasp.api import aabb, dims
    entry = resolve_entry(params)
    ell = entry["parts"][0]
    if len(entry["parts"]) != 1 or (ell.get("primitive") or ell.get("type")) != "ellipsoid":
        raise ValueError("f7_cuttable: the catalog entry must be one ellipsoid part")
    a, b, c = (float(v) for v in ell["size"][:3])
    ctr = np.asarray(ell.get("pos", (0, 0, c)), float)
    mass = float(entry["mass"])
    pitch = float(params.get("pitch", PITCH))
    lp = float(params.get("lig_pitch", LIG_PITCH))
    s_skin = float(params.get("sigma_skin", SIGMA_SKIN))
    s_flesh = float(params.get("sigma_flesh", SIGMA_FLESH))
    kappa = float(params.get("kappa", KAPPA))
    mu = float(params.get("mu", MU_CELL))
    ridge = float(params.get("ridge", RIDGE))
    # opt-in resting patch: a ripe tomato is soft and sits on a flattened contact patch, not a point.
    # Sourced: a 120-150 g ripe tomato on a board flattens to a ~15-25 mm patch (Hertz estimate with the whole-fruit
    # compression modulus of ripe tomatoes, ~0.1-0.3 MPa: Li, Li & Liu 2012 J Food Eng 111:82-91 / Desmet et al. 2004
    # Postharvest Biol Technol 33:89-99, R ~33 mm, own weight + a 2-3 N steadying press). Default None = off (old scene).
    flat_d = params.get("flat_d")
    zf = None
    if flat_d is not None:
        hl = min(float(flat_d) / 2, 0.9 * a)
        zf = -c * math.sqrt(1.0 - (hl / a) ** 2)        # clip plane (about the centre): patch half length hl on the x axis
        ctr = ctr - np.array([0.0, 0.0, c + zf])        # origin stays at the lowest point (now the patch)
    N = max(4, 2 * int(round(a / pitch)))               # even: two mid ridges carry it (one ridge alone would rock)
    t = 2 * a / N
    xs = -a + t * np.arange(N + 1)                      # interface planes (lattice x, about the ellipsoid centre)
    sc = lambda x: math.sqrt(max(1.0 - (x / a) ** 2, 0.0))
    ang = (np.arange(NPOLY) + 0.5) * 2 * math.pi / NPOLY       # a facet (not a vertex) at the bottom: rests without rolling
    vol = lambda x: x - x ** 3 / (3 * a * a)
    vtot = vol(a) - vol(-a)
    mid = N // 2
    level = str(params.get("groove", "level")) == "level"

    def groove_r(x: float) -> tuple[float, float]:
        """rim radii (y, z) at interface plane x. 'level' (default): `ridge` below the centre rim of the OUTER neighbour
        cell, so both walls of the groove rise by >= ridge over half a pitch all over the dome (with 'radial', `ridge`
        below the ellipsoid at x, the outer wall is nearly level on the dome and a blade edge that lands on it rests
        there: blade rig)."""
        s = sc(abs(x) + t / 2) if level else sc(x)
        return b * s - ridge, c * s - ridge

    assets, geoms, masses = [], [], []
    for i in range(N):
        xl, xr = xs[i] + GAP / 2, xs[i + 1] - GAP / 2
        xc = 0.5 * (xs[i] + xs[i + 1])
        V = []
        for x, xi in ((xl, xs[i]), (xc, None), (xr, xs[i + 1])):
            ry, rz = (b * sc(x), c * sc(x)) if xi is None else groove_r(xi)
            if ry <= 1e-4 or rz <= 1e-4:
                V.append((x, 0.0, 0.0))
            else:
                ring = [(ry * math.cos(u), rz * math.sin(u)) for u in ang]
                if zf is not None:
                    ring = _clip_below(ring, zf)
                V += [(x, y, z) for y, z in ring]
        V = np.asarray(V) + ctr[None, :]
        assets.append(f'<mesh name="{name}_m{i}" vertex="{_fv(V.ravel())}"/>')
        masses.append(mass * (vol(xs[i + 1]) - vol(xs[i])) / vtot)
        geoms.append(f'<geom name="{name}_c{i}" type="mesh" mesh="{name}_m{i}" mass="{masses[-1]:.6g}" '
                     f'friction="{mu:.4g} 0.01 0.001" {CELL_CONTACT} {OBJ_BITS} group="0" rgba="0.80 0.20 0.15 1"/>')

    # interfaces: k = 0..N-2 between cells k and k+1 at xs[k+1]; the parent is the cell nearer the middle
    ifs: list[Interface] = []
    joints: dict[int, str] = {}
    for k in range(N - 1):
        x = xs[k + 1]
        parent, child = (k, k + 1) if k >= mid else (k + 1, k)
        s = sc(x)
        ry, rz = b * s, c * s
        ny, nz = int(ry // lp) + 1, int(rz // lp) + 1
        pts, skin = [], []
        inside = lambda y, z: (y / ry) ** 2 + (z / rz) ** 2 <= 1.0
        for iy in range(-ny, ny + 1):
            for iz in range(-nz, nz + 1):
                y, z = iy * lp, iz * lp
                if inside(y, z):
                    pts.append((x, y, z))
                    skin.append(not all(inside(y + dy, z + dz) for dy, dz in ((lp, 0), (-lp, 0), (0, lp), (0, -lp))))
        pts = np.asarray(pts) + ctr[None, :]
        area = np.full(len(pts), math.pi * ry * rz / len(pts))
        sigma = np.where(np.asarray(skin), s_skin, s_flesh)
        anchor = (ctr + (x, 0, 0)).tolist()
        K, Kr = bond_stiffness(area, pts, anchor, kappa)
        arm_s, arm_b = K / OMEGA_MAX ** 2, Kr / OMEGA_MAX ** 2
        dmp_s, dmp_b = 2 * ZETA * math.sqrt(K * arm_s), 2 * ZETA * math.sqrt(Kr * arm_b)
        jn = [f"{name}_i{k}_s{ax}" for ax in "xyz"]
        jb = f"{name}_i{k}_b"
        joints[child] = "".join(
            f'<joint name="{j}" type="slide" axis="{axv}" pos="{_fv(anchor)}" stiffness="{K_REF}" '
            f'armature="{arm_s:.6g}" damping="{dmp_s:.6g}"/>' for j, axv in zip(jn, ("1 0 0", "0 1 0", "0 0 1"))) + \
            (f'<joint name="{jb}" type="ball" pos="{_fv(anchor)}" stiffness="{K_REF}" armature="{arm_b:.6g}" '
             f'damping="{dmp_b:.6g}"/>')
        fib = [f"{name}_f{k}_{i}" for i in range(len(pts))]
        # fiber positions: the ligament points, pulled inward where needed so that no fiber shows in the rim's groove
        # (a fiber is material INSIDE the object: only an edge that has entered between the cells can bear on it)
        gy, gz = groove_r(x)
        fpts = []
        for pt in pts:
            y, z = pt[1] - ctr[1], pt[2] - ctr[2]
            ryi, rzi = max(gy - FIBER_R - 0.0005, 1e-4), max(gz - FIBER_R - 0.0005, 1e-4)
            rho = math.hypot(y / ryi, z / rzi)
            if rho > 1.0:
                y, z = y / rho, z / rho
            fpts.append((pt[0], ctr[1] + y, ctr[2] + z))
        # the ligaments' fibers: thin capsules across the interface, fixed to the parent cell, meeting blades only
        geoms[parent] += "".join(
            f'<geom name="{g}" type="capsule" size="{FIBER_R} {FIBER_HL}" pos="{_fv(pt)}" quat="0.70710678 0 0.70710678 0" '
            f'mass="0" contype="0" conaffinity="{FIBER_BIT}" condim="1" priority="2" solref="0.01 1" '
            f'solimp="0.95 0.99 0.001" group="0" rgba="0.85 0.35 0.25 1"/>' for g, pt in zip(fib, fpts))
        ifs.append(Interface(key=f"i{k}", parent=f"{name}_s{parent}" if parent != mid else name,
                             child=f"{name}_s{child}", slides=jn, ball=jb, anchor=anchor, normal_axis=0, pts=pts,
                             area=area, sigma=sigma, fibers=fib))

    def subtree(i: int, step: int) -> str:
        if i < 0 or i >= N:
            return ""
        return f'<body name="{name}_s{i}">{joints[i]}{geoms[i]}{subtree(i + step, step)}</body>'

    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    xml = (f'<body name="{name}" pos="{_fv(pos)}" quat="{_fv(quat)}"><freejoint name="{name}_free"/>{geoms[mid]}'
           f'{subtree(mid + 1, 1)}{subtree(mid - 1, -1)}</body>')
    # neighbours are parent and child (MuJoCo filters their contact): an explicit pair gives the cut faces their contact
    pairs = "".join(f'<pair geom1="{name}_c{k}" geom2="{name}_c{k + 1}" condim="3" friction="{mu:.4g} {mu:.4g} 0.01 '
                    f'0.001 0.001" solref="0.004 1" solimp="0.95 0.99 0.001"/>' for k in range(N - 1))
    blades = [_blade_from_params(bp) for bp in (params.get("blades") or [])]
    hook = FractureHook(name, ifs, blades, kappa=kappa, delta=lp)
    bodies = [name] + [f"{name}_s{i}" for i in range(N) if i != mid]
    lo, hi = aabb(entry)
    const: dict[str, Any] = {
        "entity": name, "kind": "grasp_object", "builder": "f7_cuttable", "catalog": entry.get("name"),
        "mass": mass, "material": entry.get("material"), "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
        "rest_quat": [1.0, 0.0, 0.0, 0.0], "support": dict(entry.get("support") or {}),
        "catalog_parts": [{k: v for k, v in p.items() if k in ("name", "primitive", "type", "size", "pos", "quat",
                                                               "material", "graspable", "role")}
                          for p in entry["parts"]],
        "aabb": [lo.tolist(), hi.tolist()], "dims": {k: v for k, v in dims(entry).items() if k not in ("lo", "hi")},
        "parts": bodies,
        "fracture": {
            "model": "bonded lattice, blade-pressure criterion (hoigenbench/sim/objects/_f7_fracture.py)",
            "lattice_axis": [1, 0, 0], "n_cells": N, "pitch": t, "cell_bodies": [name if i == mid else f"{name}_s{i}"
                                                                                 for i in range(N)],
            "cell_x": [float(0.5 * (xs[i] + xs[i + 1])) for i in range(N)],
            "interface_x": [float(v) for v in xs[1:-1]], "centre": ctr.tolist(),
            "n_ligaments": [int(len(i.area)) for i in ifs], "lig_pitch": lp,
            "sigma_skin_Pa": s_skin, "sigma_flesh_Pa": s_flesh, "kappa_N_m3": kappa,
            "blades": [{"body": bl.body, "geoms": list(bl.geoms), "edge_width": bl.edge_width} for bl in blades],
            "log_keys": [f"{name}_cut_intact", f"{name}_cut_sep", f"{name}_cut_p", f"{name}_cut_F"]
                        + [f"{name}_cut_if{k}" for k in range(N - 1)],
            "labels": {"sigma_skin": "sourced: Li 2012 exocarp tension failure 0.421-0.582 MPa",
                       "sigma_flesh": "sourced: Li 2012 mesocarp compression failure 0.122-0.229 MPa",
                       "edge_width": "chosen: used household edge (McCarthy 2007: force ~ edge radius)",
                       "kappa": "chosen (numerical bond stiffness; not in the criterion)",
                       "pitch": "chosen", "friction": "chosen (no sourced value found)"}},
    }
    return ObjectParts(name=name, assets="".join(assets), worldbody=xml, contact=pairs,
                       entities={name: bodies}, object_frames={name: name}, constants={name: const}, hooks=[hook])
