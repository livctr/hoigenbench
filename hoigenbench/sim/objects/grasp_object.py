"""`grasp_object`: one rigid free object built from a grasp-catalog entry (hoigenbench/grasp/catalog.yaml, schema in
hoigenbench/grasp/API.md section 1) for the grasp bench.

    - name: glass
      type: grasp_object
      on_table: [0.13, 0.22]
      yaw_deg: 20
      params: {entry: {...catalog entry...}}          # inline (what the bench writes: the trial records the geometry)
      # or params: {catalog: glass}                   # looked up in hoigenbench/grasp/catalog.yaml

Every number of the object comes from its catalog entry, where each dimension and mass is sourced (refs,
dims_refs, mass_refs; estimates are listed there). This builder adds no geometry and chooses nothing that makes a
grasp easier:

* Geometry: one MuJoCo geom per catalog part (box / cylinder / capsule / sphere / ellipsoid with the catalog's MuJoCo
  size, pos, quat), all visible (group 0) and all colliding: no hidden colliders. One free body (`<name>_free`).
* Pose: the entry's rest rotation (support.quat, default identity) under the scene item's rotation (yaw_deg or quat);
  the body is raised so that its lowest point IN THAT FINAL ATTITUDE touches the support surface (the table top for
  `on_table`, the item's pos z for `pos`).
* Mass: the entry's `mass` (kg); a part may state its own `mass`, the rest is spread over the other parts by volume
  (uniform density, overlaps counted twice: descriptive). MuJoCo computes the inertia from the geoms; with `com`
  given, an explicit inertial at the com with the geoms' inertia about it (box approximation of the AABB, descriptive).
* Contact: the props' standard parameters (cup.py / remote.py PROP_CONTACT: condim 4, friction 1 0.01 0.001, solref
  0.004 1, solimp 0.95 0.99 0.001, solmix 10) and remote.py's bitmasks (contype 16 / conaffinity 17: the body, the
  table and furniture, other contype-16 props). Under contact v3 every skin geom has priority 1, so the skin's own
  friction law decides skin-object friction whatever the material (contact_model.py); the material is recorded in the
  constants for contact_model.MATERIAL_FRICTION (OFF) and for the record.

Logged: entity `<name>`, object frame `<name>` (the catalog frame). Constants: kind "grasp_object", catalog (name),
catalog_parts (object frame, as in the catalog; not `parts`, which the audit reads as the object's entity names), mass, material, support, rest_quat, aabb ([lo, hi] object frame), dims
(extents, largest, smallest), up_axis, front_axis, and for an upright round body (the largest graspable cylinder /
capsule part with its axis along z, rest rotation identity) `radius` + `height` so the skills' scene model sees a
cylinder profile.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, ObjectParts, register
from ._geom import f, fv, quat_mul, quat_to_mat

PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
OBJ_BITS = 'contype="16" conaffinity="17"'
NSIZE = {"box": 3, "cylinder": 2, "capsule": 2, "sphere": 1, "ellipsoid": 3}
# display colours by material family (visual only)
RGBA = {"glass": (0.75, 0.88, 0.95, 0.55), "ceramic": (0.93, 0.92, 0.88, 1.0), "metal": (0.70, 0.72, 0.75, 1.0),
        "steel": (0.70, 0.72, 0.75, 1.0), "aluminium": (0.78, 0.79, 0.80, 1.0), "wood": (0.65, 0.48, 0.30, 1.0),
        "paper": (0.90, 0.86, 0.75, 1.0), "cardboard": (0.76, 0.62, 0.42, 1.0), "rubber": (0.15, 0.15, 0.15, 1.0),
        "fabric": (0.45, 0.50, 0.65, 1.0), "food": (0.85, 0.65, 0.20, 1.0), "produce": (0.80, 0.35, 0.20, 1.0)}
DEFAULT_RGBA = (0.35, 0.55, 0.80, 1.0)


def _rgba(material: str | None) -> tuple:
    m = str(material or "").lower()
    for k, v in RGBA.items():
        if k in m:
            return v
    return DEFAULT_RGBA


def _ptype(p: dict) -> str:
    return str(p.get("primitive", p.get("type")))


def _corners(p: dict) -> np.ndarray:
    from hoigenbench.grasp.api import part_corners
    return part_corners({**p, "size": [float(v) for v in p["size"]]})


def _volume(p: dict) -> float:
    from hoigenbench.grasp.api import part_volume
    return part_volume(p)


def resolve_entry(params: dict) -> dict:
    if params.get("entry"):
        return dict(params["entry"])
    if params.get("catalog"):
        from hoigenbench.grasp.api import catalog_object
        return dict(catalog_object(str(params["catalog"]), params.get("catalog_path")))
    raise ValueError("grasp_object needs params.entry (a catalog entry) or params.catalog (a catalog name)")


def part_masses(entry: dict) -> list[float]:
    parts = entry["parts"]
    m = float(entry["mass"])
    given = [p.get("mass") for p in parts]
    rest = m - sum(float(g) for g in given if g is not None)
    if rest < -1e-9:
        raise ValueError(f"{entry.get('name')}: part masses exceed the object's mass")
    vols = [(_volume(p) if g is None else 0.0) for p, g in zip(parts, given)]
    V = sum(vols)
    out = []
    for p, g, v in zip(parts, given, vols):
        if g is not None:
            out.append(float(g))
        else:
            out.append(max(rest, 0.0) * (v / V) if V > 0 else 0.0)
    return out


def round_body(entry: dict) -> dict | None:
    """{radius, height, part} of the largest graspable cylinder / capsule with its axis along the object's z, or None."""
    sup = entry.get("support") or {}
    if any(abs(float(a) - b) > 1e-6 for a, b in zip(sup.get("quat", (1, 0, 0, 0)), (1, 0, 0, 0))):
        return None
    cands = []
    for p in entry["parts"]:
        if _ptype(p) not in ("cylinder", "capsule"):
            continue
        if p.get("graspable") is False:
            continue
        R = quat_to_mat(p.get("quat", (1, 0, 0, 0)))
        if abs(R[2, 2]) < 0.999:
            continue
        c = np.asarray(p.get("pos", (0, 0, 0)), float)
        if math.hypot(c[0], c[1]) > 0.25 * float(p["size"][0]):
            continue
        cands.append((_volume(p), p))
    if not cands:
        return None
    p = max(cands, key=lambda x: x[0])[1]
    from hoigenbench.grasp.api import aabb
    lo, hi = aabb(entry)
    return {"radius": float(p["size"][0]), "height": float(hi[2] - max(lo[2], 0.0)), "part": p.get("name")}


@register("grasp_object")
def build_grasp_object(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    entry = resolve_entry(params)
    from hoigenbench.grasp.api import aabb, dims, validate_entry
    errs = [e for e in validate_entry(entry) if "intent" not in e and "family" not in e and "grasps" not in e]
    if errs:
        raise ValueError(f"grasp_object {name}: catalog entry problems: {errs}")
    parts = entry["parts"]
    sup = dict(entry.get("support") or {})
    q_rest = np.asarray(sup.get("quat", (1.0, 0.0, 0.0, 0.0)), float)
    q_rest = q_rest / np.linalg.norm(q_rest)
    R_rest = quat_to_mat(q_rest)
    q_yaw = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    quat = quat_mul(q_yaw, q_rest)
    # lowest point of the object in its FINAL attitude (the scene item's quat applied to the rest rotation). A turn
    # about the vertical (yaw_deg, or a quat with no x / y part) does not change it: the rest attitude's value is used
    # then (bit-identical to the builder before 2026-11-14 ~20:15). A quat that tilts or flips the object (e.g.
    # upside-down glasses, upright books) used to be applied AFTER this lift, so the object started sunk into its
    # support by its height in the new attitude (fixed).
    P = np.vstack([_corners(p) for p in parts])
    qn = q_yaw / max(float(np.linalg.norm(q_yaw)), 1e-12)
    R_low = R_rest if (abs(qn[1]) < 1e-12 and abs(qn[2]) < 1e-12) else quat_to_mat(quat)
    z_min = float((P @ R_low.T)[:, 2].min())
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float).copy()
    pos[2] += -z_min
    masses = part_masses(entry)
    # opt-in (wash_mug): params.water_contact true adds conaffinity bit 2 so particle water (particles.py,
    # contype 2) meets the object's own visible geoms (a mug filled under a faucet); default unchanged
    bits = OBJ_BITS.replace('conaffinity="17"', 'conaffinity="19"') if params.get("water_contact") else OBJ_BITS
    # opt-in (fridge_note): params.adhesive_substrate true adds contype bit 1024 (ADHESIVE_BIT) so an object's
    # declared adhesive patch (a19_note.py: contype 0 / conaffinity 1024) can meet this object and nothing else does;
    # default unchanged
    if params.get("adhesive_substrate"):
        bits = bits.replace('contype="16"', 'contype="1040"')
    # opt-in (scoop_litter): params.friction [slide, torsion, roll] replaces the props' standard friction and
    # params.priority sets the geom priority, so a sourced surface friction governs the object's contacts (MuJoCo takes
    # the higher-priority geom's friction, else the max): a wet bentonite litter clump on a plastic scoop. Default unchanged.
    pc = PROP_CONTACT
    if params.get("friction") is not None:
        pc = pc.replace('friction="1 0.01 0.001"', f'friction="{fv([float(v) for v in params["friction"]])}"')
    if params.get("priority") is not None:
        pc += f' priority="{int(params["priority"])}"'
    # opt-in (2026-11-25, pack_lunch_bag): params.condim replaces the props' condim 4 (6 turns
    # on the rolling term of the friction triple, so a rounded rigid fruit stops rocking). Default unchanged.
    if params.get("condim") is not None:
        pc = pc.replace('condim="4"', f'condim="{int(params["condim"])}"')
    geoms = []
    for i, (p, m) in enumerate(zip(parts, masses)):
        t = _ptype(p)
        sz = [float(v) for v in p["size"]][:NSIZE[t]]
        pn = str(p.get("name") or f"part{i}")
        rgba = p.get("rgba") or _rgba(p.get("material") or entry.get("material"))
        geoms.append(f'<geom name="{name}_{pn}" type="{t}" size="{fv(sz)}" pos="{fv(p.get("pos", (0, 0, 0)))}" '
                     f'quat="{fv(p.get("quat", (1, 0, 0, 0)))}" mass="{f(max(m, 1e-6))}" {pc} {bits} '
                     f'group="0" rgba="{fv(rgba)}"/>')
    inertial = ""
    if entry.get("com") is not None:
        com = np.asarray(entry["com"], float)
        lo, hi = aabb(entry)
        ext = hi - lo
        mtot = float(entry["mass"])
        I = (mtot * (ext[1] ** 2 + ext[2] ** 2) / 12, mtot * (ext[0] ** 2 + ext[2] ** 2) / 12,
             mtot * (ext[0] ** 2 + ext[1] ** 2) / 12)
        inertial = f'  <inertial pos="{fv(com)}" mass="{f(mtot)}" diaginertia="{fv(I)}"/>\n'
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n{inertial}  ' + "\n  ".join(geoms) + "\n</body>")
    lo, hi = aabb(entry)
    const: dict[str, Any] = {
        "entity": name, "kind": "grasp_object", "builder": "grasp_object", "catalog": entry.get("name"),
        "mass": float(entry["mass"]), "material": entry.get("material"), "support": sup,
        "rest_quat": q_rest.tolist(), "up_axis": [0, 0, 1], "front_axis": [1, 0, 0],
        "catalog_parts": [{k: v for k, v in p.items() if k in ("name", "primitive", "type", "size", "pos", "quat", "material",
                                                       "graspable", "role")} for p in parts],
        "aabb": [lo.tolist(), hi.tolist()], "dims": {k: v for k, v in dims(entry).items() if k not in ("lo", "hi")},
    }
    rb = round_body(entry)
    if rb is None and isinstance(entry.get("round_body"), dict):
        # opt-in: an entry whose round body is a shell (rings of boxes, no solid cylinder, e.g.
        # dinner_plate_shell) states its radius / height, so the skills' scene model sees the same cylinder profile as
        # the solid entry. No entry had the key before: default unchanged.
        e = entry["round_body"]
        rb = {"radius": float(e["radius"]), "height": float(e["height"]), "part": e.get("part")}
    if rb is not None:
        const["radius"], const["height"], const["round_part"] = rb["radius"], rb["height"], rb["part"]
    out = ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                      constants={name: const})
    # opt-in (lamp_bulb v4): params.inertia_floor (true = thread.INERTIA_MIN 1e-5 kg m^2, or a
    # value) floors the body's principal inertia with thread.floor_part_inertia, as threaded_bottle's cap / e6_jam's lid
    # do: a thread part (a T10 bulb, Izz 3.4e-6) must declare it (ThreadSpec.part_inertia_min; a numerical necessity of
    # the weld, not a physical change). Default (key absent) unchanged.
    if params.get("inertia_floor"):
        from .thread import INERTIA_MIN, floor_part_inertia
        fl = INERTIA_MIN if params["inertia_floor"] is True else float(params["inertia_floor"])
        out, rep = floor_part_inertia(out, name, fl)
        const["inertia_floor"] = {k: rep[k] for k in ("floored", "inertia_before", "inertia")}
    return out
