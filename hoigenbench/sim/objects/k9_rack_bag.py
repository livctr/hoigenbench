"""`k9_bag_rack` + `k9_rack_bag`: a hands-free bag-holder rack and the lip bag that starts LINING it
(2026-11-22; scoop_litter). NEW builders: k8_bag.py and
a4_flex.py are not edited.

Why (tasks/scoop_litter/source/feasibility.md): one hand cannot hold the 15 um film bag
open in this physics (~45 pour attempts), so the bag stands open on a bag-holder rack (a kitchen gadget for filling
food bags hands-free, e.g. the Jokari hands-free baggy rack), its rim folded over the rack's two arms.

`k9_bag_rack` (static, no joints): base plate + two horizontal capsule arms, in the item frame (pos = the base's centre
line on the table, x along the arms). Sizes are estimates (E) for that product class: base 24 x 20 x 1 cm (earlier rigs: 30 cm; 24 cm keeps 1 cm clear of the litter box wall at x -0.20), arms 6 cm long,
8 mm thick, 8.1 cm apart (centres at y -+ 4.05 cm), arm axes 11.78 cm above the table (tops 11.18 cm above the base).
The arms' posts are not modelled (the arms are static geoms; the bag hangs where the posts would stand). Friction 0.5
(E: polypropylene / coated wire against PE film; MuJoCo uses the max with the film's 0.3).

`k9_rack_bag`: the SAME k8_lip_bag (229 x 330 mm, 4 g, 15 x 23 mesh, flat rest lengths, a4_bag contact / edge / mass
parameters), written with explicit vertex bodies (named slide joints `<name>_<k>_x/y/z`, the flexcomp's equal vertex mass
and box inertia, a raw <flex> + <equality><flex>) so that the start shape can be set by ObjectParts.init_qpos while the
edge rest lengths stay the flat sheet's (the cl8_heap_cloth precedent: load_washer). The start shape is read from
hoigenbench/sim/objects/data/<start>.npz (`verts` (605, 3) world m, `params` json of the mesh keys, `ref_pos`, `ref_quat`
the flat item pose it was made for, `made_by`). The file refuses a task whose mesh params differ (the vertex order is the
mesh's). How the start file is made (offline, NOT part of any episode): a rack-drop
setup places the flat bag as an opened pillow on the rack base, moves the middle mouth vertices
kinematically over the arms and down, RELEASES them (no pin, weld or equality after that) and lets the bag settle under
gravity; the settled vertex positions are saved. During an episode the bag is touched only by contacts.
Constants: k8_lip_bag's (regions, rest_points, ...) plus k9 = {start, start_sha1, made_by}.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .a4_flex import CONTACT, EDGE, VertsHook, _check_version, _f, _pose, _rot, bag_params
from .base import BuildContext, ObjectParts, note_data_file, register
from .k8_bag import lip_bag_points

DATA = Path(__file__).resolve().parent / "data"
MESH_KEYS = ("size", "count", "lip", "radius")
RACK = {"base": [0.12, 0.10, 0.005], "base_off_y": 0.05, "arm_hl": 0.03, "arm_r": 0.004, "arm_y": 0.0405,
        "arm_z": 0.1178, "friction": 0.5}


@register("k9_bag_rack")
def build_k9_bag_rack(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    r = {**RACK, **(params or {})}
    o, q = _pose(ctx, params or {})
    bx, by, bz = r["base"]
    con = f'condim="3" friction="{_f(r["friction"], 0.005, 0.0001)}" contype="1" conaffinity="1"'
    xml = (f'<body name="{name}" pos="{_f(*o)}" quat="{_f(*q)}">'
           f'<geom name="{name}_base" type="box" size="{_f(bx, by, bz)}" pos="0 {r["base_off_y"]:g} {bz:g}" {con} rgba="0.6 0.6 0.65 1"/>')
    for s, tag in ((-1, "F"), (1, "B")):
        y, z, h = s * r["arm_y"], r["arm_z"], r["arm_hl"]
        xml += (f'<geom name="{name}_arm{tag}" type="capsule" size="{r["arm_r"]:g}" fromto="{-h:g} {y:g} {z:g} {h:g} {y:g} {z:g}" '
                f'{con} rgba="0.3 0.3 0.35 1"/>')
    xml += '</body>'
    const = {"entity": name, "kind": params.get("kind", "bag_rack"), "origin": o.tolist(), "quat": list(map(float, q)),
             "rack": {k: r[k] for k in RACK}, "arm_top_z": float(o[2] + r["arm_z"] + r["arm_r"]),
             "note": "sizes (E) for a hands-free bag-holder rack (e.g. Jokari baggy rack); posts not modelled"}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, constants={name: const})


def mesh_params(p: dict) -> dict:
    return json.loads(json.dumps({"size": list(p.get("size", [0.229, 0.33])), "count": list(p.get("count", [15, 23])),
                                  "lip": float(p.get("lip", 0.03)), "radius": float(p.get("radius", 0.001))}))


@register("k9_rack_bag")
def build_k9_rack_bag(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    _check_version("k9_rack_bag")
    pin = dict(params or {})
    start = pin.pop("start", None)
    if not start:
        raise ValueError("k9_rack_bag needs `start` (an npz in hoigenbench/sim/objects/data/)")
    f = DATA / str(start)
    raw = f.read_bytes()
    note_data_file(f)                                      # init cache key
    z = np.load(f, allow_pickle=False)
    saved = json.loads(str(z["params"]))
    want = mesh_params(pin)
    if {k: saved.get(k) for k in MESH_KEYS} != want:
        raise ValueError(f"k9_rack_bag {name!r}: start {start} was made with mesh params {saved}, the task asks {want}")
    p = bag_params({**pin, "style": "envelope"})
    pts, tris, regions, n_lip = lip_bag_points({**p, "lip": pin.get("lip", 0.03)})
    o, q = _pose(ctx, pin)
    flat = o + _rot(q, pts) + np.array([0, 0, float(p["radius"])])
    N = len(flat)
    verts = np.asarray(z["verts"], float).reshape(N, 3) + (o - np.asarray(z["ref_pos"], float))
    nx, ny = p["count"]
    vm = float(p["mass"]) / N                              # flexcomp: equal vertex masses, box inertia of side 0.01
    I = vm * 0.01 * 0.01 / 6.0
    bodies = []
    for k in range(N):
        bodies.append(f'<body name="{name}_{k}" pos="{_f(*flat[k])}"><inertial pos="0 0 0" mass="{vm:.7g}" '
                      f'diaginertia="{I:.7g} {I:.7g} {I:.7g}"/>'
                      f'<joint name="{name}_{k}_x" type="slide" axis="1 0 0"/>'
                      f'<joint name="{name}_{k}_y" type="slide" axis="0 1 0"/>'
                      f'<joint name="{name}_{k}_z" type="slide" axis="0 0 1"/></body>')
    flex = (f'<flex name="{name}" dim="2" radius="{_f(p["radius"])}" rgba="{_f(*p["rgba"])}" '
            f'body="{" ".join(f"{name}_{k}" for k in range(N))}" element="{" ".join(str(int(v)) for v in tris.ravel())}">'
            f'<contact {CONTACT} friction="{_f(p["friction"], 0.005, 0.0001)}" selfcollide="{p["selfcollide"]}"/></flex>')
    es = EDGE.split('equality="true" ')[1]
    equality = f'<flex name="{name}_edges" flex="{name}" {es}/>'
    dq = verts - flat
    init_qpos = {f"{name}_{k}_{ax}": [float(dq[k, a])] for k in range(N) for a, ax in enumerate("xyz")}
    const = {"entity": name, "kind": pin.get("kind", "bag"), "flex": name, "style": "lip_envelope", "builder": "k9_rack_bag",
             "size": p["size"], "count": p["count"], "lip": n_lip * p["size"][1] / (ny - 1), "mass": float(p["mass"]),
             "regions": regions, "rest_points": pts.tolist(), "parts": [],
             "k9": {"start": str(start), "start_sha1": hashlib.sha1(raw).hexdigest(),
                    "made_by": str(z["made_by"]) if "made_by" in z.files else ""}}
    return ObjectParts(name=name, worldbody="".join(bodies), deformable=flex, equality=equality, entities={name: []},
                       constants={name: const}, hooks=[VertsHook(name)], init_qpos=init_qpos,
                       object_frames={name: f"{name}_{(nx // 2) * ny + ny // 2}"})
