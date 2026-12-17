"""ADL-010 spread_jam: a hollow half-pint jam jar with a screw lid on the generic screw
thread (thread.py, reused unchanged), the jam as frictional "plant" particles, and a particle-contacting variant of the
grasp-catalog props (knife, bread, plate). New file; scene.py discovers it. No hook moves anything except thread.py's
mechanism; nothing adheres (no adhesion actuator, no weld on the jam).

    - {name: jar, type: e6_jam_jar, on_table: [x, y], params: {count: 60}}
    - {name: knife, type: e6_particle_prop, pos: [...], params: {catalog: table_knife, friction: "0.5 0.005 0.0001"}}

`e6_jam_jar` (frame: the centre of the jar's base, z up). One builder, so a start that moves the jar moves its lid and
its jam with it:
  * JAR `<name>` (free body, entity and object frame `<name>`): a glass base disc, a cylindrical wall (a ring of boxes),
    a rigid JAM BED (the jam below the top layer: a cylinder of jam, part of the jar's mass), and the NECK ring above the
    wall top whose top face is the thread start (thread.py toggles it off while the lid is screwed on).
  * LID `<name>_lid` (free body, entity and object frame `<name>_lid`, frame origin = the lid's underside centre): a
    solid disc on thread.py's `ThreadSpec(base=<name>, parts=[<name>_lid], engaged=<name>_lid)`, starting seated.
    Unscrewed `turns` turns it is free on the neck's top; lifted 2 cm it is off (rubric `lid_off`).
  * JAM `jam_pNNN` (entity "jam", logged in log["particles"] in this order): `count` rigid spheres on free joints resting
    on the bed (a settled configuration computed once by a standalone simulation in the jar, cached in data/).
    Frictional (condim 6: sliding, torsional, ROLLING friction), priority 0, so that every contact with another
    priority-0 geom takes the larger friction of the two (MuJoCo's mixing rule): jam-on-steel = the knife's 0.5, jam-on-
    crumb = the bread's 1.0, jam-on-jam = the jam's own 0.5. Contacts with the body's skin are governed by the skin
    (priority 1). Bitmask contype 2 / conaffinity 3 (particles.py's): they meet the table and furniture, the body, the
    jar, and the props built by `e6_particle_prop` (conaffinity bit 2). No hook, no adhesion: plant physics.
`e6_particle_prop`: grasp_object (built unchanged by its builder) with the prop bitmask contype 16 / conaffinity 19
  (grasp_object's 16 / 17 plus bit 2: the jam particles, as a22_rice's vessels) and an optional `friction` override of
  the catalog props' "1 0.01 0.001" (the knife: stainless steel). Constants are grasp_object's (kind "grasp_object").

Numbers ([V] seen at the source, [S] standard, [D] derived, [E] estimate, [C] chosen):
* jar body 62 mm outer diameter x 88 mm to the wall top (catalog jam_jar_halfpint body), 4 mm glass
  wall, 6 mm base [E]; above the wall top the thread finish (neck ring) flares to 69 mm (a 70 mm lid's glass thread
  [E]); glass mass 0.227 kg [E: listed ~0.5 lb a jar, U]. The 62 mm body keeps the planned plate clearance at every start.
* thread: 6 threads per inch [V-vendor: GPI table, 70 mm neck, thread.py preset GPI-70-400], 1.25 turns from the
  thread start to the seat [E: task text "about one and a quarter turns"; GPI 400 = 1 turn, 410 = 1.5], seat torque
  2.37 N m and running 0.20 N m (thread.py GPI-70 preset: machine application x 0.6 / x 0.05,
  labelled estimates for hand-reclosed jars, 2026-11-14). OPT-IN (2026-12-03): params `seat_torque` / `running`
  (N m) override the preset's (also read by k8_paste's k8_jam_film_jar); None (default) = the preset, XML unchanged.
* lid 70 mm diameter x 14 mm (catalog lid 70 x 14 mm), 0.020 kg [E: two-piece lid + band; task.yaml's
  planned 0.02]; inertia floored to thread.py's 1e-5 kg m^2 (floor_part_inertia: a numerical necessity).
* jam: density 1.35 g/mL [V: the task's sources]; particle radius 4 mm [C: the planned 0.004; 60 particles =
  16 mL = 21.7 g, about one 20 g serving (USDA 1 tbsp)]; count 60 [C]. Bed: the jar's jam below the
  particle layer, a rigid cylinder of jam from the base to 66 mm (137 mL, 0.185 kg) [C: the knife only takes the top
  layer]; the jam's surface (the particles' top, ~84 mm) lies ~4 mm below the lid's underside, a newly opened jar
  [E: home canning leaves 1/4 in (6 mm) of headspace for jams (USDA Complete Guide to Home Canning, U)]. Jar total
  0.454 kg [D: glass 0.227 + bed 0.185 + jam 0.022 + lid 0.020; catalog 0.45 kg].
* jam contact [C, an equivalent of a yield-stress paste with frictional spheres, no adhesion]. Mixing (equal priority
  0): each contact takes the larger sliding / torsional / rolling coefficient of its two geoms, condim the larger (6).
  - jam-on-jam (and on the jam bed): sliding 0.3, rolling 0.0001 m: the pile flows round a plunging blade and levels
    (with rolling 4 mm jam-on-jam the packed layer jammed and the blade could not dip in);
  - jam-on-steel (the knife, friction override "0.5 0.005 0.004"): sliding 0.5 = the jam stays on a blade tilted up to
    ~27 deg and slumps off beyond, rolling 4 mm = the radius (no rolling below 45 deg: a paste does not roll);
  - jam-on-crumb (the bread, override "1 0.01 0.004"): sliding 1.0 (45 deg), rolling 4 mm: the higher-friction top
    holds the jam the steel lets go of, so the bread scrapes it off the blade;
  - the rolling coefficients act only in the jam's condim-6 contacts (every other prop contact is condim 4);
  - torsional 0.005; solref 0.004 1, solimp 0.95 0.99 0.001 (particles.py's).
  Yield-stress check: a jam layer one particle thick (8 mm) presses rho g h = 106 Pa, inside the sourced 7-970 Pa
  (Peinado 2012; Thermo Fisher V-272): real jam this thick holds on a vertical blade where the
  frictional stand-in holds only to ~27 deg (documented gap: the stand-in is LESS sticky than jam, never more).
* OPT-IN cohesion (DEFAULT OFF, the default XML is unchanged):
  params `adhesion: {strength: N per particle, gap: m, refs: [...]}` gives every jam particle a constant-bias adhesion
  actuator (gainprm 0, biastype affine, biasprm "s 0 0": independent of ctrl, not in the policy's action vector) and
  its geom margin 0 / gap `gap` (MuJoCo 4.0.1: a contact pushes only for dist < margin; margin..margin+gap is the
  adhesion band). MuJoCo splits s over the particle's contacts (total pull s, any partner). The jar's constants get
  objects.<jar>.adhesion = one spec per particle (patch = the particle's sphere at the settled reset position). Whether
  the audit accepts it is decided by adhesion_verdict rule 3.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

from . import particles as P
from . import thread as T
from ._geom import f, fv, quat_to_mat, ring_of_boxes
from .base import BuildContext, ObjectParts, register
from .grasp_object import OBJ_BITS, build_grasp_object

PROP_BITS = 'contype="16" conaffinity="19"'
GLASS = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" ' + PROP_BITS)
GLASS_RGBA = "0.75 0.85 0.85 0.35"
JAM_RGBA = "0.55 0.05 0.12 1"
BED_FRICTION = "0.3 0.005 0.0001"                 # the bed is jam: jam-on-jam contact (see JAM)
LID_RGBA = "0.85 0.75 0.30 1"

JAR = {"r_out": 0.031, "wall": 0.004, "base": 0.006, "seat_z": 0.088, "n_seg": 20, "neck_out": 0.0345,
       "bed_top": 0.066, "glass_mass": 0.227, "lid_r": 0.035, "lid_h": 0.014, "lid_mass": 0.020,
       "thread_preset": "GPI-70-400", "turns": 1.25,
       # OPT-IN (2026-12-03): thread torque overrides (N m); None = the preset's (default XML unchanged)
       "seat_torque": None, "running": None}
JAM = {"count": 60, "radius": 0.004, "density": 1350.0, "friction": 0.3, "friction_spin": 0.005,
       "friction_roll": 0.0001, "condim": 6, "solref": (0.004, 1.0), "solimp": (0.95, 0.99, 0.001), "seed": 0}
SETTLE_OPTION = ('timestep="0.002" integrator="implicitfast" solver="CG" iterations="200" cone="elliptic" '
                 'impratio="10" noslip_iterations="10"')


def jam_geom_attrs(kp: dict) -> str:
    return (f'type="sphere" size="{f(kp["radius"])}" condim="{int(kp["condim"])}" '
            f'friction="{f(kp["friction"])} {f(kp["friction_spin"])} {f(kp["friction_roll"])}" '
            f'solref="{fv(kp["solref"])}" solimp="{fv(kp["solimp"])}" priority="0" rgba="{JAM_RGBA}" '
            f'contype="2" conaffinity="3" group="1"')


def jam_bodies_xml(names, pos, mass, kp) -> str:
    ga = jam_geom_attrs(kp)
    return "\n".join(f'<body name="{nm}" pos="{fv(x)}"><freejoint name="{nm}"/><geom name="{nm}" {ga} '
                     f'mass="{f(mass)}"/></body>' for nm, x in zip(names, pos))


def jar_geometry(params: dict | None = None) -> dict:
    g = {**JAR, **{k: v for k, v in (params or {}).items() if k in JAR}}
    g["r_in"] = g["r_out"] - g["wall"]
    pre = T.THREADS[g["thread_preset"]]
    g["pitch"] = pre["pitch"]
    g["h0"] = g["pitch"] * g["turns"]                    # thread start above the seat (the free lid rests there)
    g["top_z"] = g["seat_z"] + g["h0"]                   # the jar's top without its lid (neck top)
    return g


def jar_glass_geoms(name: str, g: dict, with_neck: bool = True) -> list[str]:
    """Glass base + wall (+ neck ring) + jam bed, in the jar frame."""
    r_in, r_out, base, seat = g["r_in"], g["r_out"], g["base"], g["seat_z"]
    a = f'{GLASS} rgba="{GLASS_RGBA}"'
    out = [f'<geom name="{name}_base" type="cylinder" size="{f(r_out)} {f(base / 2)}" pos="0 0 {f(base / 2)}" {a}/>']
    out += ring_of_boxes(f"{name}_wall", (r_in, base), (r_in, seat - 0.0005), r_out - r_in, int(g["n_seg"]), a)
    if with_neck:
        out += ring_of_boxes(f"{name}_neck", (r_in, seat), (r_in, g["top_z"]), g["neck_out"] - r_in, int(g["n_seg"]),
                             a)
    hb = (g["bed_top"] - base) / 2
    out.append(f'<geom name="{name}_jambed" type="cylinder" size="{f(r_in - 0.0005)} {f(hb)}" '
               f'pos="0 0 {f(base + hb)}" {GLASS.replace(chr(34) + "1 0.01 0.001", chr(34) + BED_FRICTION)} '
               f'rgba="{JAM_RGBA}"/>')
    return out


def _settle_jam(g: dict, kp: dict, mass: float) -> dict:
    """Standalone settle in the jar frame: the jar's glass + bed (lid off, a cap disc above the neck) and the jam."""
    import mujoco
    n, r = int(kp["count"]), float(kp["radius"])
    init = P.random_in_cylinder(n, r, g["r_in"], g["bed_top"], packing=0.25,
                                rng=np.random.default_rng(int(kp["seed"])))
    names = P.particle_names("s", n)
    cap = f'<geom type="cylinder" size="{f(g["r_out"])} 0.002" pos="0 0 {f(g["top_z"] + 0.05)}" {GLASS}/>'
    xml = (f'<mujoco><option {SETTLE_OPTION}/><size memory="256M"/><worldbody>'
           + "".join(jar_glass_geoms("j", g)) + cap + jam_bodies_xml(names, init, mass, kp)
           + "</worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    steps = int(3.0 / 0.002)
    for k in range(steps):
        mujoco.mj_step(m, d)
        if k > steps * 0.6:
            d.qvel[:] *= 0.98
    pos = d.qpos.reshape(-1, 7)[:, :3].copy()
    return {"pos": pos, "info": {"vmax_end": float(np.abs(d.qvel).max()), "ncon": int(d.ncon),
                                 "z_max": float(pos[:, 2].max()), "z_min": float(pos[:, 2].min())}}


def settled_jam(g: dict, kp: dict, mass: float) -> dict:
    key = {"g": {k: g[k] for k in sorted(g)}, "kp": {k: kp[k] for k in sorted(kp)}, "mass": mass, "v": 1}
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=float).encode()).hexdigest()[:12]
    path = P.DATA_DIR / f"e6_jam_{h}.npz"
    if path.exists():
        with np.load(path) as z:
            return {"pos": z["pos"].copy(), "info": json.loads(str(z["info"]))}
    res = _settle_jam(g, kp, mass)
    P._atomic_save(path, pos=res["pos"], key=json.dumps(key, sort_keys=True, default=float),
                   info=json.dumps(res["info"]))
    return res


SEL_BITS = {"cohesion": 'contype="256" conaffinity="256"',     # meets only the other particles' cohesion geoms
            "surface": 'contype="512" conaffinity="16"',       # meets only geoms with contype bit 16 (props, glass)
            "crumb": 'contype="2048" conaffinity="1024"'}      # meets only geoms with contype bit 1024 (opt-in bread)


def selective_adhesion(names, local_pos, wpos, mass, kp, adh):
    """Variant B (opt-in): each particle body keeps its collision sphere (no margin / gap, no actuator) and gets two
    jointless child bodies, each holding one frictionless (condim 1), invisible adhesive sphere of radius r - shrink
    (it never pushes while the collision sphere's penetration < shrink) with margin 0 / gap = shrink-adjusted band and a
    constant-bias adhesion actuator; collision bitmasks pick the partners: `cohesion` (N) acts only between particles,
    `surface` (N) only on contype-bit-16 geoms (the steel knife, the bread, the plate, the jar's glass and its jam bed),
    never on the body's skin. MuJoCo splits each actuator's strength over that child's own contacts only."""
    r, sh, band = float(kp["radius"]), float(adh.get("shrink", 0.0005)), float(adh["gap"])
    refs = list(adh.get("refs") or [])
    ga = jam_geom_attrs(kp)
    kinds = {"cohesion": (float(f(adh["cohesion"])), float(f(2 * sh + band))),
             "surface": (float(f(adh["surface"])), float(f(sh + band)))}
    if adh.get("crumb"):                             # extra pull toward contype-bit-1024 geoms only (the bread's crumb)
        kinds["crumb"] = (float(f(adh["crumb"])), float(f(sh + band)))
    xml, act, ctrl, specs = [], "", {}, []
    for nm, x, pl in zip(names, wpos, local_pos):
        kids = ""
        for kind, (sv, gp) in kinds.items():
            cn = f"{nm}_{ {'cohesion': 'c', 'surface': 's', 'crumb': 'b'}[kind]}"
            kids += (f'<body name="{cn}"><geom name="{cn}" type="sphere" size="{f(r - sh)}" mass="1e-9" condim="1" '
                     f'margin="0" gap="{f(gp)}" {SEL_BITS[kind]} group="3" rgba="0 0 0 0"/></body>')
            an = f"{cn}_adh"
            act += (f'<general name="{an}" body="{cn}" gainprm="0" biastype="affine" biasprm="{f(sv)} 0 0" '
                    f'ctrlrange="0 1" ctrllimited="true"/>')
            ctrl[an] = 0.0
            specs.append({"actuator": an, "strength": sv, "margin": 0.0, "gap": gp, "patch_geoms": [cn], "kind": kind,
                          "patch": {"pos": [round(float(v), 9) for v in pl], "size": [r - sh] * 3}, "refs": refs})
        xml.append(f'<body name="{nm}" pos="{fv(x)}"><freejoint name="{nm}"/><geom name="{nm}" {ga} '
                   f'mass="{f(mass)}"/>{kids}</body>')
    return "\n".join(xml), act, ctrl, specs


@register("e6_jam_jar")
def build_jam_jar(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: any JAR key (geometry), any JAM key (count, radius, friction ...), lid_seated (default true)."""
    params = dict(params or {})
    g = jar_geometry(params)
    kp = {**JAM, **{k: params[k] for k in JAM if k in params}}
    seated = bool(params.get("lid_seated", True))
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    R0 = quat_to_mat(q0)
    lid = f"{name}_lid"
    spec = T.ThreadSpec(name=name, base=name, base_entity=name, parts=[lid], seat_pos=(0.0, 0.0, g["seat_z"]),
                        preset=g["thread_preset"], turns=g["turns"], engaged=lid if seated else None,
                        toggle_geoms=[f"{name}_neck_"], seat_torque=g.get("seat_torque"), running=g.get("running"))
    tp = T.build(spec)
    # glass mass spread over base + wall by volume; the bed is the jam's
    r_in, r_out = g["r_in"], g["r_out"]
    v_base = math.pi * r_out ** 2 * g["base"]
    v_wall = math.pi * (r_out ** 2 - r_in ** 2) * (g["seat_z"] - g["base"])
    v_bed = math.pi * (r_in - 0.0005) ** 2 * (g["bed_top"] - g["base"])
    rho_glass = g["glass_mass"] / (v_base + v_wall)
    geoms = jar_glass_geoms(name, g)
    # explicit masses: glass geoms by density, the bed by the jam's density
    geoms = [s.replace("/>", f' density="{f(rho_glass)}"/>') if "_jambed" not in s
             else s.replace("/>", f' density="{f(kp["density"])}"/>') for s in geoms]
    jar_xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  '
               + "\n  ".join(geoms) + "\n  " + tp.follower_xml + "\n</body>")
    lr, lh = g["lid_r"], g["lid_h"]
    lid_pos = p0 + R0 @ np.array([0.0, 0.0, g["seat_z"] if seated else g["top_z"]])
    lid_xml = (f'<body name="{lid}" pos="{fv(lid_pos)}" quat="{fv(q0)}">\n  <freejoint name="{lid}_free"/>\n  '
               f'<geom name="{lid}_disc" type="cylinder" size="{f(lr)} {f(lh / 2)}" pos="0 0 {f(lh / 2)}" '
               f'mass="{f(g["lid_mass"])}" {GLASS} rgba="{LID_RGBA}"/>\n</body>')
    lp, irep = T.floor_part_inertia(ObjectParts(name=lid, worldbody=lid_xml), lid)
    # jam
    r = float(kp["radius"])
    v_p = 4.0 / 3.0 * math.pi * r ** 3
    mass = kp["density"] * v_p
    st = settled_jam(g, kp, mass)
    names = P.particle_names("jam", int(kp["count"]))
    wpos = p0 + st["pos"] @ R0.T
    jam_xml = jam_bodies_xml(names, wpos, mass, kp)
    adh = params.get("adhesion")
    act, act_ctrl, adh_specs = "", {}, None
    if adh and adh.get("mode") == "selective":       # opt-in, variant B: partner-selective adhesive geoms
        jam_xml, act, act_ctrl, adh_specs = selective_adhesion(names, st["pos"], wpos, mass, kp, adh)
    elif adh:                                        # opt-in cohesion; default off = the XML above unchanged
        s_adh, gap = float(f(adh["strength"])), float(f(adh["gap"]))
        refs = list(adh.get("refs") or [])
        tag = f'priority="0" rgba="{JAM_RGBA}"'
        assert jam_xml.count(tag) == len(names)
        jam_xml = jam_xml.replace(tag, f'priority="0" margin="0" gap="{f(gap)}" rgba="{JAM_RGBA}"')
        adh_specs = []
        for nm, pl in zip(names, st["pos"]):
            an = f"{nm}_adh"
            act += (f'<general name="{an}" body="{nm}" gainprm="0" biastype="affine" biasprm="{f(s_adh)} 0 0" '
                    f'ctrlrange="0 1" ctrllimited="true"/>')
            act_ctrl[an] = 0.0
            adh_specs.append({"actuator": an, "strength": s_adh, "margin": 0.0, "gap": gap, "patch_geoms": [nm],
                              "patch": {"pos": [round(float(v), 9) for v in pl], "size": [r, r, r]}, "refs": refs})
    info = dict(tp.info)
    aabb = [[-g["neck_out"], -g["neck_out"], 0.0], [g["neck_out"], g["neck_out"], g["top_z"]]]
    jam_c = {"entity": "jam", "N": int(kp["count"]), "radius": r, "mass_each": round(mass, 9), "v_p": round(v_p, 12),
             "density": kp["density"], "friction": kp["friction"], "friction_roll": kp["friction_roll"],
             "condim": int(kp["condim"]), "owner": name, "bed_top_z_local": g["bed_top"],
             "settle": st["info"]}
    constants = {
        name: {"kind": "jam_jar", "builder": "e6_jam_jar", "entity": name, "radius": r_out, "height": g["seat_z"],
               "aabb": aabb, "lid": lid, "parts": [lid], "mouth_radius": r_in, "rim_z": g["top_z"],
               "seat_z": g["seat_z"], "bed_top_z": g["bed_top"], "glass_mass": g["glass_mass"],
               "bed_mass": round(kp["density"] * v_bed, 6), "thread": info, "particles": jam_c,
               "up_axis": [0.0, 0.0, 1.0]},
        lid: {"kind": "jar_lid", "entity": lid, "radius": lr, "height": lh, "mass": g["lid_mass"],
              "aabb": [[-lr, -lr, 0.0], [lr, lr, lh]], "thread": info, "inertia_floor": irep},
        "_top": {"particles": jam_c},
    }
    if adh_specs is not None:
        constants[name]["adhesion"] = adh_specs
        jam_c["adhesion"] = {k: v for k, v in adh.items() if k != "refs"} | {"refs": adh_specs[0]["refs"]}
    parts = ObjectParts(
        name=name, worldbody=jar_xml + "\n" + lp.worldbody + "\n" + jam_xml, equality=tp.equality_xml,
        entities={name: [name, f"{name}_follower"], lid: [lid], "jam": names},
        object_frames={name: name, lid: lid}, particles=names, unlogged_self_contacts=names,
        constants=constants, hooks=list(tp.hooks), init_qpos=dict(tp.init_qpos))
    if act:
        parts.actuator = act
        parts.actuator_ctrl = act_ctrl
    return parts


@register("e6_particle_prop")
def build_particle_prop(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """grasp_object + the jam's contact bit (conaffinity bit 2); params as grasp_object's, plus `friction` (the props'
    "1 0.01 0.001" replaced, e.g. "0.5 0.005 0.0001" for the steel knife)."""
    params = dict(params or {})
    fr = params.pop("friction", None)
    crumb = bool(params.pop("crumb_bit", False))     # opt-in: contype bit 1024 (the jam's selective crumb adhesion)
    parts = build_grasp_object(name, params, ctx)
    wb = parts.worldbody
    if OBJ_BITS not in wb:
        raise ValueError("e6_particle_prop: grasp_object's bitmask not found")
    wb = wb.replace(OBJ_BITS, PROP_BITS if not crumb else 'contype="1040" conaffinity="19"')
    if fr:
        if 'friction="1 0.01 0.001"' not in wb:
            raise ValueError("e6_particle_prop: grasp_object's friction not found")
        wb = wb.replace('friction="1 0.01 0.001"', f'friction="{fr}"')
    parts.worldbody = wb
    c = parts.constants.get(name)
    if isinstance(c, dict):
        c["particle_contact"] = {"conaffinity_bit2": True, "friction": fr or "1 0.01 0.001", "builder": "e6_particle_prop"}
    return parts
