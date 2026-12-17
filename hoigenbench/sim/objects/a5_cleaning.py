"""Cleaning objects for ADL-015 "Wipe up a spill on the counter" (tasks/wipe_spill; 2026-11-14).

`spray_bottle_trigger`: a 500 mL spray-cleaner bottle with a pump trigger (the trigger is an ordinary product
mechanism).
  * Body: a cylinder of radius 35 mm, 150 mm tall (500 mL fills 130 mm of it), a shoulder (radius 25 mm, 30 mm), a
    neck (radius 14 mm, 25 mm) and a head box (60 x 30 x 40 mm). The nozzle is at the head's front (+x), 2 cm above the
    trigger pivot. The lever and its own bottle do not collide (an object-internal exclude, as the parent filter would
    give a free bottle).
  * Mass 0.55 kg: 500 mL of a water-like cleaner plus about 50 g of bottle and trigger (estimate). The catalog's
    1.02 kg is a full 1 L bottle.
  * Trigger: a lever hanging 50 mm below a hinge (axis y) at the head's front. Pulling it towards the bottle turns it
    by q in [0, 14 deg]: about 10 mm of travel at 40 mm from the pivot (estimate). The lever is 45 mm long.
  * The pump spring is a linear joint spring with a preload (`springref` beyond the rest stop):
    - force at 40 mm from the pivot: 8 N at rest (estimate) -> 20 N at full travel;
    - 20 N is the peak force-to-actuate of a commercial trigger sprayer measured 40 mm from the pivot at 30 strokes
      per minute, 18.1-20.6 N, in US patent 8,322,631 (V-cit: search summary of the patent; the patent claims
      10-30 N). ASTM D6534 is the test method.
    - Damping 0.002 N m s/rad, armature 1e-4 kg m2, stiff end stops (solref 0.004, solimp 0.99-0.999) (chosen: the
      light lever otherwise rests 7 deg past its stop under the preload; rig 2026-11-14).
  * A **stroke** (one spray) is the trigger reaching >= 85 % of its travel. It re-arms below 30 %, so one squeeze is
    one stroke however long it is held. SprayHook counts strokes and logs the trigger angle. It applies no force: the
    spring is plain MJCF.
  * The spray itself is NOT simulated (no droplets). The rubric decides from the logged pose at each stroke whether the
    spray reached the spill: a cone of half-angle `spray_cone_deg` 20 deg about the nozzle axis, reach 0.6 m
    (estimates).
  * Frame: the centre of the base, z up, the nozzle pointing +x.
  * Logged extra: `<name>_trigger_q` (rad), `<name>_strokes`. Constants: nozzle_local, nozzle_axis_local, spray cone,
    trigger {entity, joint, travel, stroke_frac, rearm_frac, F0_N, F1_N, lever_m}.

`popup_towel_dispenser`: a countertop dispenser of folded paper towels (a "pop-up" box). The next towel stands in the
top slot with its upper part out. Only that presented towel is modelled, as `towel_pad`.
  * Box 140 x 120 x 90 mm, mass 0.40 kg (estimates).
  * Slot 112 x 9 mm, 55 mm deep.

`towel_pad`: one folded paper towel, rigid (a folded multifold towel, 100 x 90 mm, about 3 mm thick when folded),
mass 3 g (estimates).
  * A 3 g body needs a stiff contact impedance (solimp 0.99 0.999, as the pencil tip and the towel flex).
  * `in_slot`: {xy, slot_floor_z, yaw_deg} stands it upright in the dispenser's slot.
  * `inertia_scale` (opt-in, default 1 = unchanged; 2026-11-21): multiplies the rotational inertia.
    The rigid 3 mm plate stands in for a flexible folded sheet, which cannot rock on its edges as a rigid plate does.
    MuJoCo sizes each contact's softness from the body's translational invweight (333 /kg) but a contact near the
    plate's edge sees ~4-7x that through the tilt inertia (2-4.5e-6 kg m2), so under a palm press while wiping the
    plate rocks on its edges, digs 2-36 mm into the table and is thrown (press rig).
    10 (mass unchanged) removes that in the rig: 6 hand positions x 2-15 N press + strokes, 0/6 thrown, depth <= 1.9 mm
    (dt 0.002), <= 1.0 mm with sim_dt 0.001; wipe_spill full scene, 10-15 N with the thenar and thumb on the towel:
    table depth 7-21 mm -> <= 1.3 mm, tilt 8-14 -> 0.6 deg. Numerics of a rigid stand-in for a
    flexible sheet, not a material constant (stiffer contacts make the rocking worse).

`trash_can_open`: an open round bin on the floor, inner radius 120 mm, 350 mm tall, 3 mm walls, mass 1.0 kg
(estimates for a small kitchen or bathroom bin).

`spill_zone`: the spill. A visual-only disc (contype 0, conaffinity 0) on the table top. The liquid is not simulated.
  * Constants: centre (world), radius, `kind` "spill_zone".

Bitmasks: props contype 16 / conaffinity 17. The bin's walls are props too.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, ring_of_boxes

BITS = 'contype="16" conaffinity="17"'
PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
PAPER = 'condim="4" friction="0.5 0.003 0.0003" solref="0.004 1" solimp="0.99 0.999 0.001" solmix="10"'

SPRAY: dict[str, Any] = {"r": 0.035, "h": 0.15, "shoulder_r": 0.025, "shoulder_h": 0.03, "neck_r": 0.014,
                         "neck_h": 0.025, "head": (0.060, 0.030, 0.040), "mass": 0.55, "lever": 0.045, "travel_deg": 14.0, "F0": 8.0, "F1": 20.0, "arm": 0.040,
                         "stroke_frac": 0.85, "rearm_frac": 0.30, "cone_deg": 20.0, "reach_m": 0.6,
                         "rgba": (0.30, 0.65, 0.95, 0.9), "head_rgba": (0.95, 0.95, 0.95, 1.0)}
DISP: dict[str, Any] = {"size": (0.140, 0.120, 0.090), "slot": (0.112, 0.009), "slot_depth": 0.055, "wall": 0.004,
                        "mass": 0.40, "rgba": (0.85, 0.85, 0.80, 1.0)}
TOWEL: dict[str, Any] = {"size": (0.100, 0.003, 0.090), "mass": 0.003, "rgba": (0.97, 0.97, 0.97, 1.0)}
CAN: dict[str, Any] = {"inner_radius": 0.12, "height": 0.35, "wall": 0.003, "floor": 0.01, "mass": 1.0,
                       "n_sides": 20, "rgba": (0.35, 0.35, 0.38, 1.0)}


class SprayHook(Hook):
    """Counts trigger strokes (>= stroke_frac of travel, re-armed below rearm_frac) and logs the trigger angle. No
    forces: the pump spring is the joint's own MJCF spring."""

    def __init__(self, name: str, travel: float, stroke_frac: float, rearm_frac: float):
        self.name, self.travel = name, travel
        self.hi, self.lo = stroke_frac * travel, rearm_frac * travel
        self.armed, self.strokes = True, 0

    def bind(self, model, data) -> None:
        import mujoco
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_trigger")
        self.qadr = int(model.jnt_qposadr[jid])

    def reset(self, model, data) -> None:
        self.armed, self.strokes = True, 0

    def after_step(self, model, data) -> None:
        q = float(data.qpos[self.qadr])
        if self.armed and q >= self.hi:
            self.strokes += 1
            self.armed = False
        elif not self.armed and q <= self.lo:
            self.armed = True

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_trigger_q": float(data.qpos[self.qadr]), f"{self.name}_strokes": float(self.strokes)}

    def get_state(self, model, data) -> dict[str, Any]:
        return {"armed": bool(self.armed), "strokes": int(self.strokes)}

    def set_state(self, model, data, state: dict[str, Any]) -> None:
        self.armed = bool(state.get("armed", True))
        self.strokes = int(state.get("strokes", 0))


def _pose(ctx):
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    return pos, quat


@register("spray_bottle_trigger")
def build_spray_bottle_trigger(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**SPRAY, **(params or {})}
    pos, quat = _pose(ctx)
    r, h, nr, nh = (float(p[k]) for k in ("r", "h", "neck_r", "neck_h"))
    sr, sh = float(p["shoulder_r"]), float(p["shoulder_h"])
    hx, hy, hz = (float(v) / 2 for v in p["head"])
    z_neck = h + sh
    z_head = z_neck + nh + hz
    piv = np.array([2 * hx - 0.025, 0.0, z_neck + nh + 0.002])  # trigger pivot: under the head's front, clear of the
    noz = np.array([2 * hx - 0.022, 0.0, piv[2] + 0.020])       # shoulder over the whole travel
    travel = math.radians(float(p["travel_deg"]))
    tau0, tau1 = float(p["F0"]) * float(p["arm"]), float(p["F1"]) * float(p["arm"])
    k = (tau1 - tau0) / travel
    springref = -tau0 / k                                       # torque -k (q - springref) = -(tau0 + k q)
    g = f'{PROP} {BITS} rgba="{fv(p["rgba"])}"'
    gh = f'{PROP} {BITS} rgba="{fv(p["head_rgba"])}"'
    m = float(p["mass"])
    I = (m * (3 * r ** 2 + h ** 2) / 12, m * (3 * r ** 2 + h ** 2) / 12, m * r ** 2 / 2)
    L = float(p["lever"])
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n'
           f'  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(h * 0.4)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
           f'  <geom name="{name}_body" type="cylinder" size="{f(r)} {f(h / 2)}" pos="0 0 {f(h / 2)}" {g}/>\n'
           f'  <geom name="{name}_shoulder" type="cylinder" size="{f(sr)} {f(sh / 2)}" pos="0 0 {f(h + sh / 2)}" {g} mass="0"/>\n'
           f'  <geom name="{name}_neck" type="cylinder" size="{f(nr)} {f(nh / 2)}" pos="0 0 {f(z_neck + nh / 2)}" {gh} mass="0"/>\n'
           f'  <geom name="{name}_head" type="box" size="{f(hx)} {f(hy)} {f(hz)}" pos="{f(hx - 0.01)} 0 {f(z_head)}" {gh} mass="0"/>\n'
           f'  <geom name="{name}_nozzle" type="cylinder" size="0.005 0.004" pos="{fv(noz)}" euler="0 1.5708 0" {gh} mass="0"/>\n'
           f'  <body name="{name}_trig" pos="{fv(piv)}">\n'
           f'    <joint name="{name}_trigger" type="hinge" axis="0 1 0" range="0 {f(travel)}" limited="true" '
           f'stiffness="{f(k)}" springref="{f(springref)}" damping="0.002" armature="1e-4" solreflimit="0.004 1" '
           f'solimplimit="0.99 0.999 0.001"/>\n'
           f'    <inertial pos="0 0 {f(-L / 2)}" mass="0.004" diaginertia="1e-6 1e-6 1e-7"/>\n'
           f'    <geom name="{name}_lever" type="box" size="0.004 0.009 {f(L / 2)}" pos="0.006 0 {f(-L / 2)}" {gh}/>\n'
           f'  </body>\n'
           f'</body>')
    c = {"entity": name, "kind": "spray_bottle", "mass": m, "up_axis": [0, 0, 1], "radius": r, "height": h,
         "parts": [f"{name}_trig"], "nozzle_local": noz.tolist(), "nozzle_axis_local": [1.0, 0.0, 0.0],
         "spray_cone_deg": float(p["cone_deg"]), "spray_reach_m": float(p["reach_m"]),
         "trigger": {"entity": f"{name}_trig", "joint": f"{name}_trigger", "travel": travel,
                     "stroke_frac": float(p["stroke_frac"]), "rearm_frac": float(p["rearm_frac"]),
                     "F0_N": float(p["F0"]), "F1_N": float(p["F1"]), "lever_m": float(p["arm"]),
                     "pivot_local": piv.tolist()},
         "refs": ["US 8,322,631 (trigger pump sprayer): peak force-to-actuate 18.1-20.6 N at 40 mm from the pivot, "
                  "30 strokes/min; claims 10-30 N (V-cit)", "ASTM D6534-18 (test method)", "geometry, mass: estimate"]}
    hook = SprayHook(name, travel, float(p["stroke_frac"]), float(p["rearm_frac"]))
    excl = f'<exclude body1="{name}" body2="{name}_trig"/>'     # object-internal: the lever and its own bottle
    return ObjectParts(name=name, worldbody=xml, contact=excl,
                       entities={name: [name], f"{name}_trig": [f"{name}_trig"]},
                       object_frames={name: name}, constants={name: c}, hooks=[hook])


@register("popup_towel_dispenser")
def build_popup_towel_dispenser(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**DISP, **(params or {})}
    pos, quat = _pose(ctx)
    lx, ly, lz = (float(v) / 2 for v in p["size"])
    sx, sy = (float(v) / 2 for v in p["slot"])
    t, dep = float(p["wall"]), float(p["slot_depth"])
    g = f'{PROP} {BITS} rgba="{fv(p["rgba"])}"'
    z_floor = 2 * lz - dep
    boxes = [  # a solid block below the slot floor, and the top band around the slot
        ("base", (0, 0, z_floor / 2), (lx, ly, z_floor / 2)),
        ("front", (0, -(ly + sy) / 2, z_floor + dep / 2), (lx, (ly - sy) / 2, dep / 2)),
        ("back", (0, (ly + sy) / 2, z_floor + dep / 2), (lx, (ly - sy) / 2, dep / 2)),
        ("left", (-(lx + sx) / 2, 0, z_floor + dep / 2), ((lx - sx) / 2, sy, dep / 2)),
        ("right", ((lx + sx) / 2, 0, z_floor + dep / 2), ((lx - sx) / 2, sy, dep / 2)),
    ]
    geoms = [f'<geom name="{name}_{n}" type="box" pos="{fv(c)}" size="{fv(s)}" {g}/>' for n, c, s in boxes]
    m = float(p["mass"])
    I = (m * (ly ** 2 + lz ** 2) / 3, m * (lx ** 2 + lz ** 2) / 3, m * (lx ** 2 + ly ** 2) / 3)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(lz * 0.8)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(geoms) + "\n</body>")
    c = {"entity": name, "kind": "towel_dispenser", "mass": m, "up_axis": [0, 0, 1], "size": list(p["size"]),
         "slot": list(p["slot"]), "slot_floor_z": z_floor, "refs": ["estimate"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})


@register("towel_pad")
def build_towel_pad(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**TOWEL, **(params or {})}
    lx, ly, lz = (float(v) / 2 for v in p["size"])
    if p.get("in_slot"):
        s = p["in_slot"]
        yaw = math.radians(float(s.get("yaw_deg", 0.0)))
        z = float(ctx.table_top_z or 0.0) + float(s["slot_floor_z"]) + lz + 0.0005
        pos = np.array([float(s["xy"][0]), float(s["xy"][1]), z])
        quat = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    else:
        pos, quat = _pose(ctx)
        pos = pos + [0, 0, ly]
    m = float(p["mass"])
    I = (m * (ly ** 2 + lz ** 2) / 3, m * (lx ** 2 + lz ** 2) / 3, m * (lx ** 2 + ly ** 2) / 3)
    if float(p.get("inertia_scale", 1.0)) != 1.0:      # opt-in press numerics (module docstring); default unchanged
        I = tuple(float(p["inertia_scale"]) * x for x in I)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 0" mass="{f(m)}" diaginertia="{fv(I)}"/>\n'
           f'  <geom name="{name}_g" type="box" size="{f(lx)} {f(ly)} {f(lz)}" {PAPER} {BITS} rgba="{fv(p["rgba"])}"/>\n'
           f'</body>')
    # material (wipe_spill): a paper towel; read by contact_model's SUPPORT_FRICTION pairs only
    # when the scene's table sets `support_friction: true` (towel-table mu = SUPPORT_MU["paper"] instead of the max rule)
    c = {"entity": name, "kind": "towel_pad", "mass": m, "size": list(p["size"]), "up_axis": [0, 0, 1],
         "material": "paper", "refs": ["folded multifold paper towel: estimate"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})


@register("trash_can_open")
def build_trash_can_open(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    p = {**CAN, **(params or {})}
    pos, quat = _pose(ctx)
    R, H, t, z0, n = (float(p["inner_radius"]), float(p["height"]), float(p["wall"]), float(p["floor"]),
                      int(p["n_sides"]))
    g = f'{PROP} {BITS} rgba="{fv(p["rgba"])}"'
    geoms = [f'<geom name="{name}_floor" type="cylinder" size="{f(R + t)} {f(z0 / 2)}" pos="0 0 {f(z0 / 2)}" {g}/>']
    geoms += ring_of_boxes(f"{name}_wall", (R, 0.0), (R, H), t, n, g)
    m = float(p["mass"])
    I = (m * (R ** 2 / 2 + H ** 2 / 12), m * (R ** 2 / 2 + H ** 2 / 12), m * R ** 2)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">\n  <freejoint name="{name}_free"/>\n'
           f'  <inertial pos="0 0 {f(0.3 * H)}" mass="{f(m)}" diaginertia="{fv(I)}"/>\n  '
           + "\n  ".join(geoms) + "\n</body>")
    c = {"entity": name, "kind": "trash_can", "mass": m, "up_axis": [0, 0, 1], "inner_radius": R, "floor_z": z0,
         "rim_z": H, "interior_profile": [[z0, R], [H, R]], "refs": ["estimate"]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name},
                       constants={name: c})


@register("spill_zone")
def build_spill_zone(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """A visual-only disc marking the spill; no collision, no body (world geom)."""
    p = {"radius": 0.06, "rgba": (0.55, 0.75, 0.95, 0.55), **(params or {})}
    pos, _ = _pose(ctx)
    R = float(p["radius"])
    xml = (f'<geom name="{name}_decal" type="cylinder" size="{f(R)} 0.0003" pos="{fv(pos + [0, 0, 0.0003])}" '
           f'contype="0" conaffinity="0" group="1" rgba="{fv(p["rgba"])}"/>')
    c = {"kind": "spill_zone", "centre": [float(pos[0]), float(pos[1]), float(pos[2])], "radius": R,
         "refs": ["chosen: a 12 cm spill"]}
    return ObjectParts(name=name, worldbody=xml, constants={name: c})
