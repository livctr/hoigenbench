"""Toilet with a HOLLOW bowl, and a toilet brush in a floor holder (ADL-067 scrub_toilet). New
file; scene.py discovers it. Unique type names `a24_toilet` and `a24_brush_set`. No existing builder changes.

`a24_toilet` calls the `a9_toilet` builder (hoigenbench/sim/objects/a9_toilet.py, toilet_flush) unchanged and then:
  * removes its solid bowl block (`<name>_bowl`, a box whose top is the rim) and adds a static child body `<name>_bowl`
    (no joint: rigidly part of the static toilet; its own entity in the contact log) holding a hollow bowl built from
    polygonal frustum rings of boxes (_geom.ring_of_boxes): a flat rim deck the seat rests on, a near-vertical upper
    wall, a funnel, a trap floor, and an outer skirt;
  * starts with the seat and lid DOWN (ADL-067: "lid down"), via init_qpos (a9_toilet's default is up);
  * publishes the bowl's interior surface cells (world) for the rubric's scrub coverage: constants[name]["bowl"].
  The seat, lid and lever, their hinges, dampers and QHook logging (extra/<name>_{seat,lid,lever}_q) are a9_toilet's.

    - {name: toilet, type: a24_toilet, pos: [0.0, 0.62, 0.0], yaw_deg: 0, params: {}}

`a24_brush_set` builds TWO free bodies from one scene item (perturbed starts move them together):
  * `<name>` (the brush; logged frame at the head's centre, z along the handle): a bristle head (sphere), a neck, a
    lid disk fixed on the handle (as many real brush-and-holder sets have: the disk covers the holder and rests on its
    rim, keeping the brush upright), and the handle. The head is a jointless child body `<name>_head` (one rigid
    brush; the head is its own entity so the rubric can tell head-bowl contacts from handle contacts).
  * `<name>_holder` (logged frame on the floor at its axis): an open cylinder (12 boxes) on a base disk.
  The brush starts seated: the lid disk on the holder's rim, the head hanging inside, 56 mm above the base.

    - {name: brush, type: a24_brush_set, pos: [0.32, 0.30, 0.0], yaw_deg: 0, params: {}}

Numbers (labels: [V] read on the source, [V-cit] secondary source / search summary, [E] estimate, [C] chosen):
  bowl (local frame: origin on the floor under the bowl's centre, which sits 0.215 m in front of the seat hinge):
    rim deck top = a9_toilet's rim_z (the task sets 0.43 m: a "comfort height" bowl, seat top 0.452 m = 17.8 in, inside the
    ADA 604.4 17-19 in seat range [V-cit]); round opening r 0.125 m (0.25 m across) [E: round bowls' interior opening
    ~10-11 in]; upper wall to r 0.105 at 8 cm below the rim; funnel to r 0.055 at 18 cm below the rim (the trap floor,
    the water surface's stand-in) [E]; wall plates 15 mm [C]; 12 facets [C]
  scrub cells: 12 facet centres x 4 heights (2.5, 6 cm below the rim on the upper wall; 10.5, 14.5 cm on the funnel) [C]
  brush: overall 0.57 m, a long-handle model [E: standard brushes 35-45 cm; long-handle ones ~50-60 cm, product
    listings, not opened]; head r 0.04 (8 cm across) [E];
    handle r 0.011 [E]; lid disk r 0.06, 8 mm [E]; mass 0.12 kg [E]; the head's contact is softer (solref 0.01) than
    the props' 0.004 [C: a stand-in for the bristles' compliance, not a sourced stiffness]
  holder: inner r 0.05, 0.20 m tall, 8 mm walls, base r 0.064 [E: floor holders 10-15 cm across, 15-20 cm tall];
    0.40 kg [E: weighted plastic / ceramic holders 0.3-0.8 kg]
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .a9_toilet import FIX_CONTACT, CERAMIC_RGBA, _rotz, build_a9_toilet
from ._geom import f, fv, ring_of_boxes
from .base import BuildContext, ObjectParts, register

BOWL_DEFAULTS: dict[str, Any] = {
    "bowl_dy": -0.215, "r_open": 0.125, "r_mid": 0.105, "dz_mid": 0.08, "r_low": 0.055, "dz_low": 0.18,
    "r_deck": 0.20, "wall_t": 0.015, "n_facets": 12, "cell_dz": [0.025, 0.06, 0.105, 0.145],
    "start_down": True,
}

BRUSH_DEFAULTS: dict[str, Any] = {
    "head_r": 0.04, "neck_r": 0.008, "disk_r": 0.06, "disk_t": 0.008, "disk_z": 0.10, "handle_r": 0.011,
    "handle_top": 0.52, "m_head": 0.04, "m_neck": 0.01, "m_disk": 0.02, "m_handle": 0.05,
    "holder_r_in": 0.05, "holder_wall": 0.008, "holder_h": 0.20, "holder_base_t": 0.008, "holder_mass": 0.40,
    "head_solref": "0.01 1",
}

PROP = ('condim="4" friction="1 0.01 0.001" solimp="0.95 0.99 0.001" solmix="10" contype="16" conaffinity="17" '
        'group="0"')
BRUSH_RGBA = "0.92 0.92 0.95 1"
BRISTLE_RGBA = "0.55 0.60 0.68 1"
HOLDER_RGBA = "0.85 0.86 0.88 1"


def _r(z: float, p0, p1) -> float:
    """Radius of the frustum inner surface p0 = (r0, z0) -> p1 = (r1, z1) at height z."""
    (r0, z0), (r1, z1) = p0, p1
    return r0 + (z - z0) / (z1 - z0) * (r1 - r0)


@register("a24_toilet")
def build_a24_toilet(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    params = dict(params or {})
    bp = {k: params.pop(k) for k in list(params) if k in BOWL_DEFAULTS}
    b = {**BOWL_DEFAULTS, **bp}
    parts = build_a9_toilet(name, params, ctx)
    C = parts.constants[name]
    rz = float(C["rim_z"])
    b["z_mid"], b["z_low"] = rz - b["dz_mid"], rz - b["dz_low"]
    b["cell_z"] = [rz - v for v in b["cell_dz"]]
    xml, n = re.subn(rf'<geom name="{name}_bowl" [^>]*/>', "", parts.worldbody, count=1)
    assert n == 1, "a9_toilet's bowl block not found"
    m = re.match(rf'<body name="{name}" [^>]*>', xml)
    assert m is not None
    nf, t = int(b["n_facets"]), float(b["wall_t"])
    ext = 0.006                                          # ring overlap at the corners (the top end stops at the rim)
    up0 = (b["r_mid"], b["z_mid"])
    up1 = (_r(rz - ext, up0, (b["r_open"], rz)), rz - ext)
    lo0, lo1 = (b["r_low"], b["z_low"]), (b["r_mid"], b["z_mid"])
    g = []
    g += ring_of_boxes(f"{name}_bowl_deck", (b["r_open"], rz), (b["r_deck"], rz), 0.02, nf, FIX_CONTACT.replace(
        'group="0"', f'group="0" rgba="{CERAMIC_RGBA}"'))
    g += ring_of_boxes(f"{name}_bowl_wall", up0, up1, t, nf, FIX_CONTACT.replace('group="0"', f'group="0" rgba="{CERAMIC_RGBA}"'),
                       extend=ext)
    g += ring_of_boxes(f"{name}_bowl_funnel", lo0, lo1, t, nf, FIX_CONTACT.replace('group="0"', f'group="0" rgba="{CERAMIC_RGBA}"'),
                       extend=ext)
    g.append(f'<geom name="{name}_bowl_trap" type="cylinder" pos="0 0 {f(b["z_low"] - 0.01)}" size="{f(b["r_low"] + 0.02)} 0.01" '
             f'rgba="0.80 0.86 0.90 1" {FIX_CONTACT}/>')
    g += ring_of_boxes(f"{name}_bowl_skirt", (0.13, 0.0), (b["r_deck"] - 0.012, rz - 0.02), 0.012, nf,
                       FIX_CONTACT.replace('group="0"', f'group="0" rgba="{CERAMIC_RGBA}"'))
    bowl_body = f'<body name="{name}_bowl" pos="0 {f(b["bowl_dy"])} 0">' + "".join(g) + "</body>"
    xml = xml[:m.end()] + bowl_body + xml[m.end():]
    parts.worldbody = xml
    # world frame of the bowl
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    R0 = _rotz(q0 / np.linalg.norm(q0))
    centre = p0 + R0 @ np.array([0.0, b["bowl_dy"], 0.0])
    cells, normals = [], []
    for z in b["cell_z"]:
        seg = (up0, (b["r_open"], rz)) if z >= b["z_mid"] else (lo0, lo1)
        r = _r(z, *seg)
        (r0, z0), (r1, z1) = seg
        slope = math.atan2(r1 - r0, z1 - z0)            # wall tilt from vertical (outward with height)
        for i in range(nf):
            th = 2 * math.pi * i / nf
            er = np.array([math.cos(th), math.sin(th), 0.0])
            cells.append(centre + R0 @ (r * er + np.array([0, 0, z])))
            nin = -math.cos(slope) * er + np.array([0, 0, math.sin(slope)])   # into the bowl (off the wall)
            normals.append(R0 @ nin)
    C["bowl"] = {"entity": f"{name}_bowl", "centre_world": [float(v) for v in centre], "rim_z": rz,
                 "r_open": b["r_open"], "r_mid": b["r_mid"], "z_mid": b["z_mid"], "r_low": b["r_low"],
                 "z_low": b["z_low"], "n_facets": nf, "cell_z": list(b["cell_z"]),
                 "cells_world": [[float(v) for v in c] for c in cells],
                 "cell_normals_world": [[float(v) for v in c] for c in normals],
                 "refs": ["rim 0.38 m (standard 15 in) [V-cit]", "opening, depths, facets: estimates / chosen "
                          "(a24_toilet.py docstring)"]}
    C["kind"] = "a24_toilet"
    C["params"].update({k: v for k, v in b.items() if k not in ("cell_z", "cell_dz")})
    parts.entities[f"{name}_bowl"] = [f"{name}_bowl"]
    if b["start_down"]:
        parts.init_qpos[f"{name}_seat_hinge"] = [0.0]
        parts.init_qpos[f"{name}_lid_hinge"] = [0.0]
    return parts


@register("a24_brush_set")
def build_a24_brush_set(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**BRUSH_DEFAULTS, **(params or {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    hn = f"{name}_holder"
    rin, wt, H, bt = d["holder_r_in"], d["holder_wall"], d["holder_h"], d["holder_base_t"]
    hold_geoms = ring_of_boxes(f"{hn}_wall", (rin, bt), (rin, H), wt, 12,
                               f'rgba="{HOLDER_RGBA}" {PROP} mass="{f(d["holder_mass"] * 0.4 / 12)}"')
    hold_geoms.append(f'<geom name="{hn}_base" type="cylinder" pos="0 0 {f(bt / 2)}" size="{f(rin + wt + 0.006)} '
                      f'{f(bt / 2)}" rgba="{HOLDER_RGBA}" {PROP} mass="{f(d["holder_mass"] * 0.6)}"/>')
    holder_xml = (f'<body name="{hn}" pos="{fv(p0)}" quat="{fv(q0)}"><freejoint name="{hn}_free"/>'
                  + "".join(hold_geoms) + "</body>")
    # the brush: origin at the head's centre; seated with the disk's underside on the holder's rim
    hr, dz, dt = d["head_r"], d["disk_z"], d["disk_t"]
    z_org = H - (dz - dt / 2)
    bpos = p0 + np.array([0.0, 0.0, z_org])
    head_contact = PROP.replace('solimp=', f'solref="{d["head_solref"]}" solimp=')
    brush_xml = (
        f'<body name="{name}" pos="{fv(bpos)}" quat="{fv(q0)}"><freejoint name="{name}_free"/>'
        f'<geom name="{name}_neck" type="capsule" fromto="0 0 {f(hr * 0.7)} 0 0 {f(dz)}" size="{f(d["neck_r"])}" '
        f'rgba="{BRUSH_RGBA}" {PROP} mass="{f(d["m_neck"])}"/>'
        f'<geom name="{name}_disk" type="cylinder" pos="0 0 {f(dz)}" size="{f(d["disk_r"])} {f(dt / 2)}" '
        f'rgba="{BRUSH_RGBA}" {PROP} mass="{f(d["m_disk"])}"/>'
        f'<geom name="{name}_handle" type="capsule" fromto="0 0 {f(dz + dt / 2)} 0 0 {f(d["handle_top"])}" '
        f'size="{f(d["handle_r"])}" rgba="{BRUSH_RGBA}" {PROP} mass="{f(d["m_handle"])}"/>'
        f'<body name="{name}_head" pos="0 0 0">'
        f'<geom name="{name}_head_ball" type="sphere" size="{f(hr)}" rgba="{BRISTLE_RGBA}" {head_contact} '
        f'mass="{f(d["m_head"])}"/></body>'
        "</body>")
    mass = d["m_head"] + d["m_neck"] + d["m_disk"] + d["m_handle"]
    top = d["handle_top"] + d["handle_r"]
    bconst = {
        "kind": "a24_toilet_brush", "entity": name, "parts": [f"{name}_head"], "mass": mass,
        "radius": d["handle_r"], "height": top, "aabb": [[-d["disk_r"], -d["disk_r"], -hr], [d["disk_r"], d["disk_r"], top]],
        "head": {"entity": f"{name}_head", "r": hr, "local": [0.0, 0.0, 0.0]},
        "handle": {"r": d["handle_r"], "z0": dz + dt / 2, "z1": d["handle_top"], "out_local": [0.0, -1.0, 0.0]},
        "disk": {"r": d["disk_r"], "z": dz, "t": dt}, "holder": hn,
        "refs": ["toilet brushes 35-45 cm overall [E, product listings, not opened]", "masses and sizes: estimates "
                 "(a24_toilet.py docstring)"],
    }
    hconst = {"kind": "a24_brush_holder", "entity": hn, "mass": d["holder_mass"], "radius": rin + wt, "height": H,
              "inner_r": rin, "rim_z": H, "base_top": bt, "brush": name,
              "refs": ["floor holders 10-15 cm across, 15-20 cm tall, 0.3-0.8 kg [E]"]}
    return ObjectParts(name=name, worldbody=holder_xml + brush_xml,
                       entities={name: [name], f"{name}_head": [f"{name}_head"], hn: [hn]},
                       object_frames={name: name, hn: hn},
                       constants={name: bconst, hn: hconst})
