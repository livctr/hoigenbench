"""ADL-003 toothpaste_brush: a toothpaste tube with the lumped squeeze (the toothpaste extrusion
law, 2026-11-15) and a flip lid with a thumb tab. New file; scene.py
discovers it. Every new element is part of the tube object (child bodies of the tube's free body, joints and joint
equalities named `<name>_...`); the paste is free particles that only touch things.

    - {name: tube, type: e6_paste_tube, on_table: [x, y], yaw_deg: 0, params: {count: 30}}

Tube frame: x along the tube (+x = the cap), z up (the flat faces up / down), origin under the axis on the table plane;
the axis at z = AXIS. Bodies (all children of the free body `<name>`, except the paste):
  * `<name>` (free): a flattened body CORE (box, 25 x 22 mm, x -0.064..0.050), a SHOULDER cylinder, the CAP cylinder
    (r 16 mm, x 0.064..0.086), the CRIMP plate; the paste CHANNEL inside (a hexagonal bore of 6 thin walls, inscribed
    radius BORE, from behind the piston to the nozzle mouth at the cap's end face). Core / shoulder / cap / crimp are
    the props' contact (contype 16 / conaffinity 17: hands, table, other props; never the paste, which runs inside
    them); the channel walls touch only the paste (contype 0 / conaffinity 2, priority 1, friction 0.05: paste on the
    tube's PE liner slips) and are hidden (group 3) inside the core / cap: an object's own internal proxy.
  * `<name>_plate_top`, `<name>_plate_bot`: the WALL PLATES (25 x 96 x 3 mm) forming the two flat faces, each on a
    slide normal to its face (inward +, range 0..PLATE_RANGE). Held by dry friction (frictionloss PLATE_FL each: a
    plastic dent that moves only when the faces are pushed in by more than the yield force, and stays dented) and
    viscous damping (PLATE_D each: the paste's flow resistance). A joint equality `<name>_eq_plates` makes the two
    plates one lumped "squeeze" coordinate (q_bot = q_top): the wall's compression is driven by the SUM of the inward
    normal forces on both faces (a grip, or a press with the table under the other face).
  * `<name>_piston` (slide on the tube axis, inside the channel, touches only the paste): coupled to the plates by the
    joint equality `<name>_eq_piston`: q_piston = RATIO * q_top (volume conservation: 2 A_eff dq = A_bore dx, A_eff the
    dented patch per face). The piston pushes the paste column by contact; the paste leaves the nozzle only as far as
    the piston advances (one particle per 2 R of piston travel: the channel is single file).
  * `<name>_ram` (relief_f > 0, the default): the plates drive the ram through `<name>_eq_piston`; the piston is
    a child of the ram on its own slide (range -stroke..0) held by dry friction relief_f (see the relief number), with a
    light rotor inertia relief_arm 2 g (0.05 kg, the ram's, carried enough momentum at a 30 N press to drive one
    particle through the shut lid: r7g_closed_F30).
  * `<name>_valve` (a flap on a hinge across the bore, VALVE_X from the axis start, touches only the paste): a preloaded
    spring hinge (stiffness VALVE_K, spring reference -1 rad, closed limit 0) that opens at VALVE_F at the particle:
    the paste's yield stress stand-in (paste does not run out of an open nozzle under its own weight; real paste does
    not either). The column's weight nozzle-down (~0.013 N) does not open it; the piston (>= 0.5 N once the plates
    yield) does.
  * `<name>_part` (the LID, hinge at the top of the cap's end face, axis -y: + = flips up and back over the top,
    0..150 deg, dry friction LID_FL holds it at any angle): a 2 mm disc over the end face plus a THUMB TAB on its
    near-low edge standing 5 mm proud of the cap's side (a lift edge a thumb pushes along +x). The lid touches the
    paste (conaffinity 19), so the closed lid seals the mouth.
  * PASTE `paste_pNNN` (entity "paste", logged in log["particles"]): `count` spheres of radius R on free joints, a
    single-file column in the channel from just behind the valve. Frictional, condim 6 (sliding, torsional, ROLLING
    friction): a paste neither rolls nor slides off a level surface. Priority 0: on the bristles / the lid / the table
    / another particle the larger coefficient of the two applies (the paste's own); on the skin the skin's law
    (priority 1); on the channel, piston and valve their low friction (priority 1). Bits contype 2 / conaffinity 3
    (particles.py's): table, body, each other, the channel, and props with conaffinity bit 2 (the brush with
    grasp_object water_contact: true; this lid). No adhesion, no hook moves anything.

Hook: `PasteTubeHook` reads (never writes) extra/<name>_q (lid angle, rad, 0 closed), extra/<name>_piston (m, absolute
travel = ram + relief slip; extra/<name>_relief the slip),
extra/<name>_dent (top plate travel, m), extra/<name>_valve (rad).

Numbers ([V] seen at the source, [S] standard, [D] derived, [E] estimate, [C] chosen):
* outer: ~17 cm with the cap, 28 mm across, 0.117 kg (task.yaml / feasibility.md s.2 [E: retail 75 ml tubes]); the
  body here is 25 mm wide x 27 mm thick at the faces (plates out) [C: a flattened round tube].
* paste: density 1.3 g/mL [E: toothpaste ~1.3-1.4 g/mL]; R 2 mm (task.yaml's planned radius) -> 0.0436 g a particle;
  a pea ~0.25 g ~ 6 particles (rubric.md s.5); count 12 = 0.4 mL (two peas) modelled behind the nozzle (the rest of
  the 75 mL is not modelled) [C: a longer column compresses like a spring under MuJoCo's mass-normalized contacts:
  20 particles lost 2 of 8 to compression, 30 burst out 4 at a time; see the PASTE_IMP note].
* bore inscribed radius 2.1 mm [C: 0.1 mm play keeps the column straight; a buckled column wedges].
* RATIO 24 [C]: A_eff = RATIO * pi BORE^2 / 2 = 166 mm^2 a face (the patch under 2-3 fingertips); a pea (6 particles,
  24 mm of piston) dents each face 1.0 mm, the whole reservoir 2.3 mm (range 5.5 mm).
* yield: PLATE_FL 6 N a plate -> the faces start to move at a summed inward force of 12 N = a 6 N grip on each face
  [E: task.yaml's planned onset 6 N; the tube wall's plastic dent + the paste's yield, no measured value found].
* flow: PLATE_D 2000 N s/m a plate (4000 summed) [E: Bingham-like: dent rate = (summed force - 12 N) / 4000 N s/m;
  a 10 N grip extrudes a pea in ~0.5 s, a 15 N grip in ~0.25 s; people take ~1 s, E].
* valve: opens at valve_f 0.015 N at the particle (3x the 12-particle column's weight), spring reference -0.3 rad so
  the force grows as it opens (meters, no snap) [C: yield-stress stand-in].
* relief: the piston rides on the plate-driven ram on a slide held by dry friction relief_f 0.1 N [C: 7x the valve
  force, so open-lid extrusion never slips it; it caps the shut column's load: 0 out at 15 and
  30 N a face, where the rigid coupling leaked 2-3]. pin_l (a stopper pin on the lid) is off (0):
  the relief alone sealed the shut tube.
* lid: 3 g, hinge friction LID_FL 0.03 N m (1.2 N at the tab; a real lid's snap needs more, so this is easier than
  real) [E]; the closed lid with paste behind it pops only above a ~30 N grip (the rig measures it).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._geom import f, fv
from .a4_props import _origin, _quat
from .base import BuildContext, Hook, ObjectParts, register
from .particles import particle_names

AXIS = 0.016
PROP = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
        'contype="16" conaffinity="17"')
LID_C = PROP.replace('conaffinity="17"', 'conaffinity="19"')       # + the paste
# paste-paste contacts are stiffer than particles.py's (impedance 0.99-0.995): MuJoCo's contact softness is
# mass-normalized, so a 0.044 g particle carrying the column's force overlaps ~18 mm/N at 0.95 (law_t5: a 30-particle
# column took up 17 mm of piston travel like a spring, then burst out 4 at a time); at 0.99 it is ~3.7 mm/N, and the
# 20-particle column at the valve force (0.025 N) takes up ~2 mm. Stiffer still (0.995-0.999, also on the walls) made
# the column rattle and particles tunnel out of the channel when the tube was bumped (law_t6).
PASTE_IMP = "0.97 0.99 0.001"
PASTE_REF = "0.004 1.5"           # overdamped (damping ratio 2): a paste does not bounce; ratio 1 left the column rattling
def _inner(imp: str = PASTE_IMP) -> str:
    return (f'condim="3" friction="0.05 0.001 0.0001" solref="{PASTE_REF}" solimp="{imp}" priority="1" '
            'contype="0" conaffinity="2"')                         # paste-only internals


INNER = _inner()
TUBE_RGBA, LID_RGBA, PASTE_RGBA = "0.92 0.94 0.97 1", "0.20 0.45 0.85 1", "0.95 0.97 1.0 1"
Q_X = "0.707107 0 0.707107 0"                                       # a cylinder's z axis -> x
# Conditioning of the 24:1 coupling. MuJoCo's soft constraints yield in proportion to the constraint's effective mass,
# 1 / (1/m_piston + ratio^2/m_plate), which bare parts (0.2 g piston, 4 g plates) make ~1e-5 kg: the piston then slid
# back under 2 mN, and a near-hard impedance (0.9999) blew the paste out of the tube. Rotor inertia (joint armature,
# never a force: it adds no weight and no pseudo-force) on the piston (PISTON_ARM) and on each plate (ratio^2 x that)
# gives ~0.025 kg; the squeeze coordinate then responds in ~20 ms (inertia / damping), far below a squeeze's 0.3-1 s.
EQ_IMP = "0.99 0.999 0.001"
PISTON_ARM = 0.05
VALVE_REF = -0.3

DEF = {"count": 12, "radius": 0.002, "density": 1300.0, "bore": 0.0021, "ratio": 24.0,
       "plate_fl": 6.0, "plate_d": 2000.0, "plate_range": 0.0055, "plate_mass": 0.004,
       "valve_x": 0.081, "valve_f": 0.015, "lid_fl": 0.03, "lid_range_deg": 150.0, "lid_mass": 0.003,
       "mass": 0.117, "friction": 1.0, "friction_spin": 0.01, "friction_roll": 0.002, "mouth_x": 0.086,
       "eq_solref": (0.004, 1.0), "paste_imp": PASTE_IMP, "pin_l": 0.0, "relief_f": 0.1, "relief_arm": 0.002}


def _hex_channel(name: str, x0: float, x1: float, r: float, t: float = 0.002, inner: str = INNER) -> list[str]:
    """Six boxes along x whose inner faces form a hexagon of inscribed radius r (flats at 30 + 60 k deg, one flat on
    top), from x0 to x1, in the tube frame."""
    out = []
    hw = (r + t) * math.tan(math.pi / 6) * 1.01
    cx, hx = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    for k in range(6):
        a = math.radians(30 + 60 * k)
        c = r + t / 2
        pos = (cx, c * math.cos(a), AXIS + c * math.sin(a))
        th = a - math.pi / 2                       # box local z (thickness) -> radial direction (cos a, sin a)
        # rotate about x by (a - 90 deg): local z (0,0,1) -> (0, -sin th, cos th) = (0, cos a, sin a)
        q = (math.cos(th / 2), math.sin(th / 2), 0.0, 0.0)
        out.append(f'<geom name="{name}_chan_{k}" type="box" size="{f(hx)} {f(hw)} {f(t / 2)}" pos="{fv(pos)}" '
                   f'quat="{fv(q)}" {inner} group="3" rgba="0.8 0.8 0.8 0.3"/>')
    return out


class PasteTubeHook(Hook):
    """Reads the tube's internal joints for the log (never writes state)."""

    def __init__(self, name: str):
        self.name = name

    def bind(self, model, data) -> None:
        import mujoco
        adr = lambda j: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
        n = self.name
        self.a = {"q": adr(f"{n}_hinge"), "piston": adr(f"{n}_piston"), "dent": adr(f"{n}_plate_top"),
                  "valve": adr(f"{n}_valve")}
        has_ram = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_ram") >= 0
        self.ram = adr(f"{n}_ram") if has_ram else None

    def extra(self, model, data) -> dict[str, Any]:
        out = {f"{self.name}_{k}": float(data.qpos[a]) for k, a in self.a.items()}
        if self.ram is not None:                     # piston = absolute travel (ram + relief slip, slip <= 0)
            out[f"{self.name}_relief"] = out[f"{self.name}_piston"]
            out[f"{self.name}_piston"] = float(data.qpos[self.ram]) + out[f"{self.name}_relief"]
        return out


@register("e6_paste_tube")
def build_paste_tube(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: any DEF key. Pose: on_table / yaw_deg (or pos / quat) as a4_hinged."""
    params = dict(params or {})
    k = {**DEF, **{key: params[key] for key in DEF if key in params}}
    o, q = _origin(ctx), _quat(ctx, params)
    R = np.array(_rotm(q))
    n_p, r_p, bore = int(k["count"]), float(k["radius"]), float(k["bore"])
    pimp = str(k["paste_imp"])
    INNER = _inner(pimp)                                     # noqa: N806 (the module default unless paste_imp is given)
    mouth, vx = float(k["mouth_x"]), float(k["valve_x"])
    gap = 1e-5
    # paste column: the lead particle just behind the valve flap (flap half-thickness 0.3 mm)
    x_lead = vx - 0.0003 - r_p - gap
    xs = x_lead - np.arange(n_p) * (2 * r_p + gap)
    x_pist = float(xs[-1] - r_p - gap)                       # the piston's front face
    stroke = mouth + r_p - x_pist                            # enough to push the last particle out
    ratio = float(k["ratio"])
    plate_range = float(k["plate_range"])
    if stroke / ratio > plate_range + 1e-9:
        plate_range = stroke / ratio * 1.02
    v_p = 4.0 / 3.0 * math.pi * r_p ** 3
    m_p = float(k["density"]) * v_p
    # masses: plates / lid / piston / valve as given; the rest of `mass` (less the paste) on the base geoms by volume
    m_pist, m_valve = 0.0002, 0.00001
    m_base = float(k["mass"]) - 2 * float(k["plate_mass"]) - float(k["lid_mass"]) - m_pist - m_valve - n_p * m_p
    core = dict(pos=(-0.007, 0.0, AXIS), size=(0.057, 0.0125, 0.011))
    shoulder = dict(pos=(0.057, 0.0, AXIS), size=(0.0125, 0.007))
    cap = dict(pos=(0.075, 0.0, AXIS), size=(0.016, 0.011))
    crimp = dict(pos=(-0.074, 0.0, AXIS), size=(0.012, 0.022, 0.002))
    vols = [8 * np.prod(core["size"]), 2 * math.pi * shoulder["size"][0] ** 2 * shoulder["size"][1],
            2 * math.pi * cap["size"][0] ** 2 * cap["size"][1], 8 * np.prod(crimp["size"])]
    ms = [m_base * v / sum(vols) for v in vols]
    a = f'{PROP} rgba="{TUBE_RGBA}"'
    base = [f'<geom name="{name}_body" type="box" size="{fv(core["size"])}" pos="{fv(core["pos"])}" mass="{f(ms[0])}" {a}/>',
            f'<geom name="{name}_shoulder" type="cylinder" size="{fv(shoulder["size"])}" pos="{fv(shoulder["pos"])}" '
            f'quat="{Q_X}" mass="{f(ms[1])}" {a}/>',
            f'<geom name="{name}_cap" type="cylinder" size="{fv(cap["size"])}" pos="{fv(cap["pos"])}" quat="{Q_X}" '
            f'mass="{f(ms[2])}" {a}/>',
            f'<geom name="{name}_crimp" type="box" size="{fv(crimp["size"])}" pos="{fv(crimp["pos"])}" mass="{f(ms[3])}" {a}/>']
    # the channel runs 1.9 mm past the end face into the closed lid's disc (a nozzle spout; hidden, paste-only): without
    # it a hard squeeze on the shut tube pressed the lead particle into the lid until it slid out sideways between the
    # lid and the cap's end face (which does not touch the paste): law_closed_F15 leaked 7 with the lid at 0 deg
    base += _hex_channel(name, x_pist - 0.006, mouth + 0.0019, bore, inner=INNER)
    # wall plates (flat faces): 96 x 25 x 3 mm, outer faces at AXIS +- 0.014
    ph = (0.048, 0.0125, 0.0015)
    pxc = -0.010
    pfl, pd = float(k["plate_fl"]), float(k["plate_d"])
    sl = 'solreffriction="0.002 1" solimpfriction="0.99 0.999 0.0001"'

    def plate(tag, z, axis):
        return (f'<body name="{name}_plate_{tag}" pos="{f(pxc)} 0 {f(z)}">\n    '
                f'<joint name="{name}_plate_{tag}" type="slide" axis="{axis}" range="0 {f(plate_range)}" limited="true" '
                f'frictionloss="{f(pfl)}" damping="{f(pd)}" armature="{f(ratio ** 2 * PISTON_ARM)}" {sl}/>\n    '
                f'<geom name="{name}_plate_{tag}" type="box" size="{fv(ph)}" mass="{f(k["plate_mass"])}" {PROP} '
                f'rgba="0.88 0.90 0.95 1"/>\n  </body>')

    plates = plate("top", AXIS + 0.011 + ph[2], "0 0 -1") + "\n  " + plate("bot", AXIS - 0.011 - ph[2], "0 0 1")
    pgeom = (f'<geom name="{name}_piston" type="cylinder" size="{f(bore - 0.0002)} 0.002" pos="-0.002 0 0" '
             f'quat="{Q_X}" mass="{f(m_pist)}" {INNER} rgba="0.6 0.6 0.6 1"/>')
    rf = float(k["relief_f"])
    if rf > 0:
        # RELIEF (paste displaced inside a shut tube): the plates drive a RAM (`<name>_ram`, the old piston coordinate);
        # the piston rides on the ram on a slide (`<name>_piston`, range -stroke..0) held by dry friction relief_f. While
        # the paste can flow (lid open: the valve needs 0.015 N) the relief never slips and extrusion = ram travel; when
        # the outlet is shut the column's load stops at relief_f (the paste goes elsewhere in the tube: the faces dent,
        # nothing leaves) instead of building up to (grip - yield) / RATIO = 2 N in a column of 0.044 g particles,
        # which MuJoCo's mass-normalized contacts cannot carry (closed-tube rigs at 15 / 30 N: the piston tunnelled through the
        # column and 2-3 particles through the 2 mm lid; stiffer paste contacts exploded)
        piston = (f'<body name="{name}_ram" pos="{f(x_pist)} 0 {f(AXIS)}">\n    '
                  f'<joint name="{name}_ram" type="slide" axis="1 0 0" range="0 {f(stroke)}" limited="true" '
                  f'armature="{f(PISTON_ARM)}"/>\n    '
                  f'<geom type="sphere" size="0.0005" mass="{f(m_pist)}" contype="0" conaffinity="0" group="3"/>\n    '
                  f'<body name="{name}_piston">\n      '
                  f'<joint name="{name}_piston" type="slide" axis="1 0 0" range="{f(-stroke)} 0" limited="true" '
                  f'frictionloss="{f(rf)}" armature="{f(k["relief_arm"])}" {sl}/>\n      {pgeom}\n    </body>\n  </body>')
        drv = f"{name}_ram"
    else:
        piston = (f'<body name="{name}_piston" pos="{f(x_pist)} 0 {f(AXIS)}">\n    '
                  f'<joint name="{name}_piston" type="slide" axis="1 0 0" range="0 {f(stroke)}" limited="true" '
                  f'armature="{f(PISTON_ARM)}"/>\n    {pgeom}\n  </body>')
        drv = f"{name}_piston"
    # valve flap: hinge on the bore's top flat, flap hanging across the bore; opens outward (+x) about -y
    # spring reference VALVE_REF below the closed limit: preload torque k |VALVE_REF| = valve_f * bore at the particle;
    # a short reference (a stiff, lightly preloaded spring) makes the force grow as it opens, so it meters, not snaps
    vk = float(k["valve_f"]) * bore / abs(VALVE_REF)
    valve = (f'<body name="{name}_valve" pos="{f(vx)} 0 {f(AXIS + bore)}">\n    '
             f'<joint name="{name}_valve" type="hinge" axis="0 -1 0" range="0 1.75" limited="true" '
             f'stiffness="{f(vk)}" springref="{f(VALVE_REF)}" damping="5e-6" armature="1e-8" solreflimit="0.004 1" '
             f'solimplimit="0.99 0.999 0.0001"/>\n    '
             f'<geom name="{name}_valve" type="box" size="0.0003 0.0022 {f(bore)}" pos="0 0 {f(-bore)}" '
             f'mass="{f(m_valve)}" {INNER} rgba="0.9 0.9 0.9 1"/>\n  </body>')
    # lid: hinge at the top of the cap's end face; disc + thumb tab (near-low edge, 30 deg below horizontal)
    hz = AXIS + 0.015
    hpos = (mouth, 0.0, hz)
    ta = math.radians(210.0)
    tq = (math.cos(ta / 2), math.sin(ta / 2), 0.0, 0.0)
    dc = (0.001, 0.0, AXIS - hz)
    rt = 0.0175
    tc = (0.001, dc[1] + rt * math.cos(ta), dc[2] + rt * math.sin(ta))
    v_disc, v_tab = math.pi * 0.0145 ** 2 * 0.002, 0.002 * 0.008 * 0.010
    ml = float(k["lid_mass"])
    # the lid's stopper pin (flip caps carry a pin that plugs the orifice): a paste-only cylinder (priority 1, the paste
    # impedance) from the lid's outer face pin_l deep into the spout, so a squeeze on the shut tube presses the lead
    # particle on a stiff, thick stop instead of the 2 mm disc (closed-tube rigs: 2-3 particles tunnelled through)
    pin_l = float(k["pin_l"])
    lid = (f'<body name="{name}_part" pos="{fv(hpos)}">\n    '
           f'<joint name="{name}_hinge" type="hinge" axis="0 -1 0" range="0 {f(math.radians(k["lid_range_deg"]))}" '
           f'limited="true" stiffness="0" damping="0.0002" frictionloss="{f(k["lid_fl"])}" armature="0.000005"/>\n    '
           f'<geom name="{name}_part_lid" type="cylinder" size="0.0145 0.001" pos="{fv(dc)}" quat="{Q_X}" '
           f'mass="{f(ml * v_disc / (v_disc + v_tab))}" {LID_C} rgba="{LID_RGBA}"/>\n    '
           f'<geom name="{name}_part_tab" type="box" size="0.001 0.004 0.005" pos="{fv(tc)}" quat="{fv(tq)}" '
           f'mass="{f(ml * v_tab / (v_disc + v_tab))}" {LID_C} rgba="{LID_RGBA}"/>\n    '
           + (f'<geom name="{name}_part_pin" type="cylinder" size="{f(bore - 0.0001)} {f(0.5 * pin_l)}" '
              f'pos="{f(0.002 - 0.5 * pin_l)} 0 {f(AXIS - hz)}" quat="{Q_X}" mass="0.00001" {INNER} group="3" '
              f'rgba="0.2 0.45 0.85 1"/>\n  ' if pin_l > 0 else "") + '</body>')
    xml = (f'<body name="{name}" pos="{fv(o)}" quat="{fv(q)}">\n  <freejoint name="{name}_free"/>\n  '
           + "\n  ".join(base) + "\n  " + plates + "\n  " + piston + "\n  " + valve + "\n  " + lid + "\n</body>")
    # paste
    names = particle_names("paste", n_p)
    ga = (f'type="sphere" size="{f(r_p)}" condim="6" friction="{f(k["friction"])} {f(k["friction_spin"])} '
          f'{f(k["friction_roll"])}" solref="{PASTE_REF}" solimp="{pimp}" priority="0" rgba="{PASTE_RGBA}" '
          f'contype="2" conaffinity="3" group="1"')
    loc = np.stack([xs, np.zeros(n_p), np.full(n_p, AXIS)], 1)
    wpos = o + loc @ R.T
    paste = "\n".join(f'<body name="{nm}" pos="{fv(x)}"><freejoint name="{nm}"/><geom name="{nm}" {ga} '
                      f'mass="{f(m_p)}"/></body>' for nm, x in zip(names, wpos))
    es = " ".join(f(v) for v in k["eq_solref"])
    eq = (f'<joint name="{name}_eq_plates" joint1="{name}_plate_bot" joint2="{name}_plate_top" polycoef="0 1 0 0 0" '
          f'solref="{es}" solimp="{EQ_IMP}"/>\n'
          f'<joint name="{name}_eq_piston" joint1="{drv}" joint2="{name}_plate_top" '
          f'polycoef="0 {f(ratio)} 0 0 0" solref="{es}" solimp="{EQ_IMP}"/>')
    tab_face = (mouth, round(tc[1], 5), round(hz + tc[2], 5))
    paste_c = {"entity": "paste", "N": n_p, "radius": r_p, "mass_each": round(m_p, 9), "v_p": round(v_p, 12),
               "density": k["density"], "friction": [k["friction"], k["friction_spin"], k["friction_roll"]],
               "condim": 6, "owner": name, "adhesion": None}
    law = {"model": "lumped squeeze: plates (frictionloss + damping) -> joint equality -> piston -> paste by contact",
           "plate_frictionloss_N_each": pfl, "onset_summed_N": 2 * pfl, "plate_damping_Ns_m_each": pd,
           "ratio_piston_per_plate": ratio, "bore_inscribed_r": bore, "piston_per_particle_m": 2 * r_p,
           "plate_per_particle_m": 2 * r_p / ratio, "plate_range_m": plate_range, "piston_stroke_m": stroke,
           "A_eff_per_face_m2": ratio * math.pi * bore ** 2 / 2, "valve_open_N": k["valve_f"],
           "valve_x_local": vx, "mouth_x_local": mouth, "lid_frictionloss_Nm": k["lid_fl"]}
    const = {"entity": name, "kind": "toothpaste_tube", "builder": "e6_paste_tube", "origin": o.tolist(),
             "quat": list(map(float, q)), "free": True, "joint": f"{name}_hinge",
             "range": [0.0, math.radians(k["lid_range_deg"])], "closed_q": 0.0, "stiffness": 0.0,
             "hinge_pos_local": list(hpos), "hinge_axis_local": [0, -1, 0], "regions": {},
             "parts": [f"{name}_part"], "mass": float(k["mass"]),
             "aabb": [[-0.086, -0.022, 0.0], [0.088, 0.022, 0.032]],
             "nozzle_local": [mouth + 0.001, 0.0, AXIS], "squeeze_local": [pxc, 0.0, AXIS],
             "lid_lip_local": [round(mouth + 0.001, 5), tab_face[1], tab_face[2]],
             "lid_tab_push_local": [mouth - 0.001, tab_face[1], tab_face[2]],
             "plates": [f"{name}_plate_top", f"{name}_plate_bot"], "squeeze_law": law, "particles": paste_c}
    if "constants" in params:
        const.update(params["constants"])
    bodies = [name, f"{name}_plate_top", f"{name}_plate_bot", f"{name}_piston", f"{name}_valve"]
    if rf > 0:
        bodies.append(f"{name}_ram")
    return ObjectParts(name=name, worldbody=xml + "\n" + paste, equality=eq,
                       entities={name: bodies, f"{name}_part": [f"{name}_part"], "paste": names},
                       object_frames={name: name}, particles=names, unlogged_self_contacts=names,
                       constants={name: const, "_top": {"particles": paste_c}}, hooks=[PasteTubeHook(name)])


def _rotm(q):
    w, x, y, z = (float(v) for v in q)
    nq = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / nq, x / nq, y / nq, z / nq
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
