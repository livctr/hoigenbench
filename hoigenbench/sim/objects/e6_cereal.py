"""cereal_milk's particle objects (2026-11-21; ADL-033 "Pour a bowl of cereal with milk").
New file; scene.py discovers it. Three builders, each CALLING an existing builder unchanged where one exists:

`e6_cereal_box`  the `a4_hinged` cereal box (the task's own params, passed as `box:`), called unchanged, plus
  * particle-meeting bits on the box's panels and its flap (the XML's prop bits conaffinity 17 -> 19, as a22's vessels:
    bit 2 = the particles; nothing else changes);
  * the INNER BAG'S TOP (`liner`, entity and logged body `liner`): a rigid stand-in for the liner's rolled / folded top
    (text.md adaptation 1: the 4.0.1 film cannot hold a roll and costs ~3 ms/step; this keeps the motor
    demand "reach into the box, open the bag's top, fold it shut again"): a 1.5 mm plate covering the box's cavity at
    its rim, on a hinge along the BACK wall's top edge (axis -x, + = lifting its front edge up and back, away from the
    person), with the liner film's crease friction (frictionloss 0.002 N m = the flap's, estimate). Revised 2026-11-21 (the old
    free edge, 2.8 mm from a wall and 1.4 mm above the rim, could not be gripped): the plate is
    long enough to fold over the FRONT wall's top edge, its free end 10 mm proud of the wall's outer face, with an 8 mm
    down-turned lip (the rolled top standing proud of the rim, [E]: a liner's rolled / folded top is a ~1-3 cm roll,
    estimate), so a fingertip hooks under the lip from the front (an 8.5 mm slot between the wall and the lip, the lip's
    lower edge free). Its fold line is 3 mm in front of the back wall (clear of the flap's crease when both are open;
    a 3 mm gap passes no 12 mm piece). Range 0-125 deg [C]: an unrolled liner top stands up and leans back rather than
    lying flat (film stiffness, estimate); 125 keeps the mouth clear (>= 90) and its back face reachable to fold it
    shut (it never lies under the opened flap). Closed (q = 0) it holds the cereal in. HingeHook -> extra/liner_q;
  * the CEREAL: `count` frictional spheres (`cereal_pNNN`, entity "cereal", logged in log["particles"] FIRST: the box
    precedes the jug in task.yaml), settled in the box (standalone settle, cached in data/, key = every input).
`e6_milk_jug`   drink_water's `threaded_bottle` (neck v3, its thread and milk particles), called unchanged, at jug
  size, plus a moulded HANDLE on the bottle frame's +x (the catalog jug's side), three capsules (no mass, the bottle's
  contact bits). Emits constants["planned_particles"] (cereal / milk index ranges and bulk volumes) that the rubric reads,
  and the jug's `aabb` (the rubric's CM-Q1 source test).
`e6_bowl`       the catalog bowl (YCB enamel bowl) built from its catalog parts by a22_rice.vessel_body_xml (particle-
  meeting prop bits; grasp_object's props do not meet particles).

Numbers ([V] read on the source, [D] derived, [E] estimate, [C] chosen, [U] unverified):
  cereal: spheres r 6 mm (12 mm) [C: feasibility.md 1; corn flakes are ~15-30 mm flat flakes, E]; bulk volume per
    sphere V_CEREAL = sphere / 0.60 random packing = 1.51 mL [D; the settled bed in the box is reported as
    `settle.v_bulk_box`]; piece density 200 kg/m3 [D: corn flakes 28 g / cup (USDA, V) = 0.118 g/mL bulk / 0.60] ->
    0.18 g a sphere; friction 0.6 [E: flake-cereal angle of repose ~30-35 deg (U)]; condim 6 with rolling friction
    0.003 m [C: flakes are flat and do not roll; a sphere rolls down any slope (rig r1, condim 3: once the box passed
    ~97 deg the whole bed rolled out, 290 of 360 ended in the bowl after a stop at 188); 0.003 m > r sin 30 deg stops
    rolling below ~30 deg, so pieces slide at the friction angle like flakes]; solref 0.010 1 and
    solimp 0.95 0.99 0.001 (a20_kibble's: a hand pushing into the bed does not throw pieces).
  count 360 [C: ~540 mL of cereal, a partly used box (text.md adaptation 3): the 40-60 % band of the 595 mL bowl is
    158-236 pieces].
  milk jug: threaded_bottle body r 42 mm, 170 mm tall [C: a quart-class jug body, the cap neck drink_water's 28 mm v3
    neck (a real half-gallon jug has a 38 mm neck: adaptation, the validated thread)]; handle 22 mm thick (catalog
    capsule r 0.011), on +x; milk 650 particles x 0.28 mL (bottle.V_P_CALIBRATED) = 182 mL [C].
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from . import bottle as _bottle  # noqa: F401  (registers threaded_bottle)
from . import particles as P
from ._geom import f, fv, quat_to_mat
from .a4_props import HingeHook, build_a4_hinged
from .a20_kibble import _particle_xml, random_in_box
from .a22_rice import SETTLE_OPTION, catalog_entry, inner_profile, profile_volume, vessel_body_xml
from .base import BuildContext, ObjectParts, build, register

CEREAL: dict[str, Any] = {
    "radius": 0.006, "friction": 0.6, "friction_spin": 0.005, "friction_roll": 0.003, "condim": 6,
    "solref": (0.010, 1.0), "solimp": (0.95, 0.99, 0.001), "margin": 0.0, "rgba": (0.93, 0.72, 0.30, 1.0),
    "density": 200.0,
}
PACKING = 0.60
V_CEREAL = 4.0 / 3.0 * math.pi * CEREAL["radius"] ** 3 / PACKING          # [D] bulk m3 per sphere
BOX_DEFAULTS: dict[str, Any] = {"count": 360, "seed": 0, "entity": "cereal", "cereal": {},
                                # hinged 3 mm in front of the back wall's inner face (y +0.035, axis -x, the
                                # plate runs -y; 3 mm keeps its fold clear of the flap's crease when both are open),
                                # free end 10 mm past the front wall's outer face (y -0.040), 8 mm down-turned lip
                                "liner": {"name": "liner", "hinge_y": 0.035, "hinge_z": 0.2965, "length": 0.085,
                                          "half_width": 0.0945, "t": 0.0015, "mass": 0.003, "frictionloss": 0.002,
                                          "damping": 0.0002, "armature": 0.00002, "range_deg": [0.0, 125.0],
                                          "axis": [-1.0, 0.0, 0.0], "dir": -1.0, "lip": 0.008, "lip_t": 0.0015}}
PARTICLE_AFF = ('contype="16" conaffinity="17"', 'contype="16" conaffinity="19"')
JUG_DEFAULTS: dict[str, Any] = {"body_radius": 0.042, "body_height": 0.17, "fill_count": 650, "neck_version": 3,
                                "smooth_walls": True, "thread_coast_stop": True, "cap_name": "jug_cap",
                                "fill_name": "milk", "cereal_count": None,
                                "handle": {"r": 0.011, "out": 0.030, "z0": 0.060, "z1": 0.165}}
BOWL_MASS, BOWL_INERTIA = 0.147, (3.0e-4, 3.0e-4, 4.5e-4)   # catalog mass [V]; thin shell r ~0.07, h 0.055 [D approx]
REFS = ["a4_hinged called unchanged for the box", "threaded_bottle (drink_water neck v3) called unchanged",
        "corn flakes 28 g / cup (USDA, V)", "a20_kibble contact parameters", "grasp catalog bowl (YCB)"]


def _settle_cereal(walls: list[dict], lo, hi, n: int, cp: dict, mass: float, seed: int, seconds: float = 2.5) -> dict:
    import mujoco
    r = float(cp["radius"])
    init = random_in_box(n, r, lo, hi, rng=np.random.default_rng(seed))
    names = P.particle_names("s", n)
    geoms = "".join(f'<geom type="box" size="{fv(w["size"])}" pos="{fv(w["pos"])}" friction="0.5"/>' for w in walls)
    xml = (f'<mujoco><option {SETTLE_OPTION}/><size memory="512M"/><worldbody>{geoms}'
           + _particle_xml(names, init, mass, cp) + "</worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    steps = int(seconds / 0.002)
    for k in range(steps):
        mujoco.mj_step(m, d)
        if k > steps * 0.6:
            d.qvel[:] *= 0.98
    pos = d.qpos.reshape(-1, 7)[:, :3].copy()
    return {"pos": pos, "info": {"vmax_end": float(np.abs(d.qvel).max()), "ncon": int(d.ncon)}}


def _cached(key: dict, fn) -> dict:
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = P.DATA_DIR / f"e6_cereal_{h}.npz"
    if path.exists():
        with np.load(path) as z:
            return {"pos": z["pos"].copy(), "info": json.loads(str(z["info"]))}
    res = fn()
    P._atomic_save(path, pos=res["pos"], key=json.dumps(key, sort_keys=True, default=float), info=json.dumps(res["info"]))
    return res


def _liner_xml(lp: dict) -> str:
    """The bag top: a plate from its hinge along `dir` * y (length L), + an optional down-turned lip (`lip` m below the
    plate) at its free end."""
    nm, L, t = lp["name"], float(lp["length"]), float(lp["t"])
    sd, lip, lt = float(lp.get("dir", 1.0)), float(lp.get("lip", 0.0)), float(lp.get("lip_t", lp["t"]))
    rng = " ".join(f"{math.radians(float(v)):.6g}" for v in lp["range_deg"])
    bits = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" contype="16" '
            'conaffinity="19" rgba="0.92 0.92 0.88 0.75"')
    hw, M = float(lp["half_width"]), float(lp["mass"])
    m_top = M * L / (L + lip) if lip > 0 else M
    g = (f'<geom name="{nm}_top" type="box" size="{f(hw)} {f(L / 2)} {f(t / 2)}" pos="0 {f(sd * L / 2)} {f(t / 2)}" '
         f'mass="{f(m_top)}" {bits}/>')
    if lip > 0:
        g += (f'<geom name="{nm}_lip" type="box" size="{f(hw)} {f(lt / 2)} {f((lip + t) / 2)}" '
              f'pos="0 {f(sd * (L - lt / 2))} {f((t - lip) / 2)}" mass="{f(M - m_top)}" {bits}/>')
    return (f'<body name="{nm}" pos="0 {f(lp["hinge_y"])} {f(lp["hinge_z"])}">'
            f'<joint name="{nm}_hinge" type="hinge" axis="{fv(lp.get("axis", (1.0, 0.0, 0.0)))}" range="{rng}" '
            f'limited="true" frictionloss="{f(lp["frictionloss"])}" damping="{f(lp["damping"])}" '
            f'armature="{f(lp["armature"])}"/>{g}</body>')


@register("e6_cereal_box")
def build_cereal_box(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**BOX_DEFAULTS, **(params or {})}
    lp = {**BOX_DEFAULTS["liner"], **(d.get("liner") or {})}
    cp = {**CEREAL, **(d.get("cereal") or {})}
    bp = dict(d["box"])
    parts = build_a4_hinged(name, bp, ctx)
    xml = parts.worldbody.replace(*PARTICLE_AFF)                 # box panels + flap meet the particles (bit 2)
    i = xml.rstrip().rfind("</body>")
    parts.worldbody = xml[:i] + _liner_xml(lp) + "\n" + xml[i:]
    walls = bp["base"]["parts"]
    lo, hi = np.asarray(bp["constants"]["interior_local"], float)
    n, r = int(d["count"]), float(cp["radius"])
    mass = float(cp["density"]) * 4.0 / 3.0 * math.pi * r ** 3
    key = {"v": 1, "walls": walls, "lo": lo.tolist(), "hi": hi.tolist(), "n": n, "cp": {k: v for k, v in cp.items()
           if k != "rgba"}, "mass": mass, "seed": int(d["seed"]), "opt": SETTLE_OPTION}
    res = _cached(key, lambda: _settle_cereal(walls, lo, (hi[0], hi[1], lo[2] + 0.12), n, cp, mass, int(d["seed"])))
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.asarray(parts.constants[name]["quat"], float)
    world = p0 + res["pos"] @ quat_to_mat(q0).T
    ent = str(d["entity"])
    names = P.particle_names(ent, n)
    parts.worldbody += "\n" + _particle_xml(names, world, mass, cp)
    parts.entities[ent] = names
    parts.entities[lp["name"]] = [lp["name"]]
    parts.particles = names
    parts.unlogged_self_contacts = names
    parts.init_qpos.update({nm: [float(x[0]), float(x[1]), float(x[2]), 1.0, 0.0, 0.0, 0.0] for nm, x in zip(names, world)})
    parts.hooks.append(HingeHook(lp["name"], f'{lp["name"]}_hinge'))
    top = float(np.sort(res["pos"][:, 2])[-max(1, n // 20):].mean())
    v_box = float((hi[0] - lo[0]) * (hi[1] - lo[1]) * (top + 0.5 * r - lo[2]) / n)
    c = parts.constants[name]
    c.update({"builder": "e6_cereal_box", "parts": [f"{name}_part", lp["name"]],
              "particles": {"entity": ent, "N": n, "radius": r, "mass_each": round(mass, 9), "v_bulk": V_CEREAL,
                            "friction": float(cp["friction"]), "condim": int(cp["condim"])},
              "settle": {**res["info"], "bed_top_local": top, "v_bulk_box": v_box}, "refs": REFS})
    parts.constants[lp["name"]] = {
        "entity": lp["name"], "kind": "bag_top", "parent": name, "joint": f'{lp["name"]}_hinge', "closed_q": 0.0,
        "range": [math.radians(float(v)) for v in lp["range_deg"]], "hinge_pos_local": [0.0, lp["hinge_y"], lp["hinge_z"]],
        "hinge_axis_local": [float(v) for v in lp.get("axis", (1.0, 0.0, 0.0))], "size": [2 * lp["half_width"], lp["length"]],
        "free_edge_local": [0.0, lp["hinge_y"] + float(lp.get("dir", 1.0)) * lp["length"], lp["hinge_z"]],
        "lip": float(lp.get("lip", 0.0)),
        "note": "rigid stand-in for the liner's rolled top (text.md adaptation 1); extra/liner_q, + = open; "
                "hinged on the back wall, its free end with a down-turned lip folded over the front wall"}
    return parts


def _handle_xml(name: str, R: float, h: dict) -> str:
    r, xo, z0, z1 = float(h["r"]), R + float(h["out"]), float(h["z0"]), float(h["z1"])
    bits = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
            'contype="4" conaffinity="9" group="0" mass="0" rgba="0.95 0.95 0.95 0.9"')
    segs = [("grip", (xo, 0, z0), (xo, 0, z1)), ("lo", (R - 0.004, 0, z0), (xo, 0, z0)),
            ("hi", (R - 0.004, 0, z1), (xo, 0, z1))]
    return "".join(f'<geom name="{name}_handle_{s}" type="capsule" size="{f(r)}" fromto="{fv(a)} {fv(b)}" {bits}/>'
                   for s, a, b in segs)


@register("e6_milk_jug")
def build_milk_jug(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**JUG_DEFAULTS, **(params or {})}
    h = {**JUG_DEFAULTS["handle"], **(d.get("handle") or {})}
    bparams = {k: v for k, v in d.items() if k not in ("cereal_count", "handle")}
    parts = build("threaded_bottle", name, bparams, ctx)
    R = float(d["body_radius"])
    tag = f'<freejoint name="{name}_free"/>'
    assert tag in parts.worldbody
    parts.worldbody = parts.worldbody.replace(tag, tag + _handle_xml(name, R, h), 1)
    c = parts.constants[name]
    c["aabb"] = [[-R, -R, 0.0], [R, R, float(c["mouth_z"])]]
    c["handle"] = {"axis_x": R + float(h["out"]), "z": [float(h["z0"]), float(h["z1"])], "r": float(h["r"]),
                   "side": "+x"}
    c["builder"] = "e6_milk_jug"
    nc = int(d["cereal_count"] if d["cereal_count"] is not None else BOX_DEFAULTS["count"])
    pt = parts.constants["_top"]["particles"]
    parts.constants["_top"]["planned_particles"] = {
        "cereal": [0, nc], "milk": [nc, nc + int(pt["N"])], "v_cereal_m3": V_CEREAL, "v_milk_m3": float(pt["v_p"]),
        "note": "log['particles'] = the cereal box's cereal (first in task.yaml) then the jug's milk"}
    return parts


@register("e6_bowl")
def build_bowl(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    entry = catalog_entry("bowl")
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    q0 = q0 / np.linalg.norm(q0)
    parts = ObjectParts(name=name)
    parts.worldbody = vessel_body_xml(name, entry, BOWL_MASS, BOWL_INERTIA, p0, q0)
    parts.entities[name] = [name]
    parts.object_frames[name] = name
    parts.init_qpos[f"{name}_free"] = [float(v) for v in p0] + [float(v) for v in q0]
    pts = inner_profile(entry)
    parts.constants[name] = {"entity": name, "kind": "bowl", "builder": "e6_bowl", "catalog": "bowl",
                             "mass": BOWL_MASS, "interior_profile": pts, "rim_z": float(pts[-1][0]),
                             "V_rim": profile_volume(pts), "up_axis": [0, 0, 1],
                             "radius": float(entry["round_profile"]["points"][-1][1]), "refs": ["grasp catalog bowl"]}
    return parts
