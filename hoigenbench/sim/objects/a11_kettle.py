"""`a11_kettle`: a small glass electric kettle with a flip lid and a latching rocker switch, standing on its power base
(ADL-053 "Fill an electric kettle and turn it on", task tasks/kettle_fill).

    - name: kettle
      type: a11_kettle
      on_table: [0.30, 0.20]         # the BASE's centre on the counter; the kettle starts seated on it, handle toward +x
      yaw_deg: 0

Everything moves only by contact forces and gravity; the hooks are the object's own (fixtures.FixtureHook pattern):
* KETTLE (`<name>`, free): a 0.5 L glass kettle (class: mini / travel electric kettles of 0.5-0.8 L, e.g. Bodum
  Bistro mini 0.5 L; U, retail listings): water held by THIN SHELLS (a 20-sided wall ring, a floor plate, a top
  annulus around the lid opening; contype 0 / conaffinity 2: they meet only the water), the hands / counter / base /
  faucet meet SOLID colliders (contype 16 / conaffinity 17: a translucent glass hull, a C-handle on +x, six feet), the
  water never meets the solids (bitmask table in bottle.py / plant_care.py). Every collider is visible.
  Interior: radius 50 mm, floor 12 mm above the base, 105 mm deep (0.82 L to the rim); MAX LINE 0.5 L = 64 mm above
  the inner floor (constants max_line_z, V_max) [E: class dimensions]. Mass 0.55 kg empty [E: 0.5-0.8 kg listings, U].
* LID (`<name>_lid`): a disc over the 64 mm opening on a hinge at its +x edge (the handle side): 0 = closed (the
  hinge's lower stop; parent-child contacts are off, so the stop, not the rim, holds it), lifted by its -x tab up to
  95 deg, held where it is put by 0.01 N m of hinge friction [E]; shell + solid discs (closed, it keeps water in).
  extra/<name>_lid_q (rad).
* SWITCH (`<name>_switch`): a rocker paddle at the bottom of the handle, pressed DOWN at its tip to turn the kettle on;
  bistable over 0-20 deg (fixtures.model_force's detent law: pulled back to 0 below 10 deg, snapped to 20 deg above
  it), peak detent torque 0.06 N m = ~2.5 N at the 24 mm tip [E: rocker switch operating forces 2-6 N, datasheets U].
  extra/<name>_switch_q (rad; on >= 10 deg).
* BASE (`<name>_base`, static): a 150 mm power base disc, 15 mm high [E], on the counter at the builder's pos.
  extra/<name>_on = 1 while the switch is on AND the kettle stands on its base (its own pose: base centre within
  20 mm, bottom within 3 mm of the base top, upright within 10 deg) [chosen; the rubric re-checks it].

Constants: kind "kettle", interior_profile (kettle frame), V_rim, V_max, max_line_z, opening {centre, radius},
handle {centre, axis, radius, length, geom}, lid {entity, joint, hinge axis / pivot (kettle frame), tab}, switch
{entity, joint, on_q, tip (kettle frame)}, base {entity, pos, radius, top_z}, mass, aabb, parts.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._geom import f, fv, profile_volume, quat_to_mat, ring_of_boxes
from .base import BuildContext, Hook, ObjectParts, register
from .fixtures import FixtureHook

PROP = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
SOLID = 'contype="16" conaffinity="17"'
SHELL = 'contype="0" conaffinity="2" condim="1"'

KETTLE = {
    "r_in": 0.050, "wall": 0.003, "z_floor": 0.012, "depth": 0.105, "r_open": 0.032, "V_max": 0.5e-3,
    "mass": 0.55, "lid_mass": 0.03, "switch_mass": 0.003,
    "lid_frictionloss": 0.01, "lid_range_deg": 95.0,
    "handle_r": 0.013, "handle_out": 0.095, "handle_z": [0.030, 0.110],
    "switch_range_deg": 20.0, "switch_detent_Nm": 0.06, "switch_up_deg": 10.0,
    "base_r": 0.075, "base_h": 0.015,
    "seat_xy": 0.020, "seat_z": 0.003, "seat_tilt_deg": 10.0,
    "rgba_glass": [0.80, 0.90, 0.95, 0.30], "rgba_trim": [0.15, 0.15, 0.16, 1.0], "rgba_base": [0.12, 0.12, 0.13, 1.0],
    "rgba_switch": [0.85, 0.15, 0.10, 1.0],
}


def _quat_mat(q):
    return quat_to_mat(np.asarray(q, float))


class KettlePowerHook(Hook):
    """extra/<name>_on: the switch on and the kettle seated on its base (from this object's own joints only)."""

    def __init__(self, name, free_joint, switch_joint, on_q, base_pos, base_top, d):
        self.name, self.fj, self.sj, self.on_q = name, free_joint, switch_joint, float(on_q)
        self.base_pos, self.base_top = np.asarray(base_pos, float), float(base_top)
        self.xy, self.z, self.tilt = float(d["seat_xy"]), float(d["seat_z"]), math.radians(float(d["seat_tilt_deg"]))

    def bind(self, model, data):
        import mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.qf, self.qs = int(model.jnt_qposadr[jid(self.fj)]), int(model.jnt_qposadr[jid(self.sj)])

    def seated(self, data) -> bool:
        p = data.qpos[self.qf:self.qf + 3]
        w, x, y, z = data.qpos[self.qf + 3:self.qf + 7]
        cz = 1.0 - 2.0 * (x * x + y * y)                       # the kettle's up axis . world z
        return (float(np.hypot(*(p[:2] - self.base_pos[:2]))) <= self.xy and abs(float(p[2]) - self.base_top) <= self.z
                and cz >= math.cos(self.tilt))

    def extra(self, model, data) -> dict[str, Any]:
        on = float(data.qpos[self.qs]) >= self.on_q and self.seated(data)
        return {f"{self.name}_on": float(on), f"{self.name}_seated": float(self.seated(data))}


@register("a11_kettle")
def build_kettle(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**KETTLE, **(params or {})}
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    R0 = _quat_mat(q0)
    r, t, zf, H, ro = d["r_in"], d["wall"], d["z_floor"], d["depth"], d["r_open"]
    zt = zf + H                                           # rim (inner top) height in the kettle frame
    glass = f'rgba="{fv(d["rgba_glass"])}"'
    trim = f'rgba="{fv(d["rgba_trim"])}"'
    # ---- shells (water only)
    g = ring_of_boxes(f"{name}_wall", (r, zf), (r, zt - t), t, 20, f'{SHELL} group="0" {glass} mass="0"', extend=0.001)
    g.append(f'<geom name="{name}_floor" type="cylinder" pos="0 0 {f(zf - t / 2)}" size="{f(r + t)} {f(t / 2)}" '
             f'{SHELL} group="0" {glass} mass="0"/>')
    g += ring_of_boxes(f"{name}_top", (ro, zt), (r + t, zt), t, 20, f'{SHELL} group="0" {glass} mass="0"')
    # ---- solids (hands, counter, base, faucet)
    g.append(f'<geom name="{name}_hull" type="cylinder" pos="0 0 {f((zt + 0.002) / 2)}" size="{f(r + t)} {f((zt - 0.002) / 2)}" '
             f'{PROP} {SOLID} group="0" {glass} mass="0"/>')
    for i in range(6):
        a = 2 * math.pi * (i + 0.5) / 6
        g.append(f'<geom name="{name}_foot_{i}" type="sphere" size="0.002" pos="{fv((0.045 * math.cos(a), 0.045 * math.sin(a), 0.002))}" '
                 f'{PROP} {SOLID} group="0" {trim} mass="0"/>')
    hr, hx, (hz0, hz1) = d["handle_r"], d["handle_out"], d["handle_z"]
    g.append(f'<geom name="{name}_handle" type="capsule" fromto="{fv((hx, 0, hz0))} {fv((hx, 0, hz1))}" size="{f(hr)}" '
             f'{PROP} {SOLID} group="0" {trim} mass="0"/>')
    for k, z in enumerate((hz0, hz1)):
        g.append(f'<geom name="{name}_handle_post{k}" type="capsule" fromto="{fv((r + t, 0, z))} {fv((hx, 0, z))}" '
                 f'size="0.008" {PROP} {SOLID} group="0" {trim} mass="0"/>')
    # ---- lid (hinge at the +x edge of the opening; + q lifts the -x edge)
    rl, tl = ro + 0.006, 0.004
    piv = np.array([rl, 0.0, zt + 0.0005 + tl / 2])
    lid_c = np.array([-rl, 0.0, 0.0])                    # lid centre relative to the pivot
    lid = (f'<body name="{name}_lid" pos="{fv(piv)}">'
           f'<joint name="{name}_lid_hinge" type="hinge" axis="0 1 0" range="0 {f(math.radians(d["lid_range_deg"]))}" '
           f'limited="true" frictionloss="{f(d["lid_frictionloss"])}" damping="0.0005" armature="2e-5" '
           f'solreflimit="0.005 1" solimplimit="0.95 0.99 0.001"/>'
           f'<inertial pos="{fv(lid_c)}" mass="{f(d["lid_mass"])}" diaginertia="{fv((d["lid_mass"] * rl * rl / 4,) * 2 + (d["lid_mass"] * rl * rl / 2,))}"/>'
           f'<geom name="{name}_lid_shell" type="cylinder" pos="{fv(lid_c)}" size="{f(rl)} {f(tl / 2)}" {SHELL} group="0" {trim} mass="0"/>'
           f'<geom name="{name}_lid_solid" type="cylinder" pos="{fv(lid_c)}" size="{f(rl)} {f(tl / 2)}" {PROP} {SOLID} group="0" {trim} mass="0"/>'
           f'<geom name="{name}_lid_tab" type="box" pos="{fv(lid_c + [-rl - 0.006, 0, 0.002])}" size="0.008 0.010 0.003" '
           f'{PROP} {SOLID} group="0" {trim} mass="0"/>'
           f'<geom name="{name}_lid_knuckle" type="capsule" fromto="0 -0.012 0 0 0.012 0" size="0.003" {PROP} {SOLID} group="0" {trim} mass="0"/>'
           "</body>")
    # ---- switch (rocker paddle at the handle's bottom, pivot axis y; + q lowers the +x tip)
    w = math.radians(d["switch_range_deg"])
    up = math.radians(d["switch_up_deg"])
    sp = np.array([hx + hr + 0.002, 0.0, hz0 - 0.010])
    ux = np.array([math.cos(up), 0.0, math.sin(up)])       # paddle direction at q = 0 (tilted up)
    swq = [math.cos(-up / 2), 0.0, math.sin(-up / 2), 0.0]  # rotate about y by -up: +x tilts up
    sw = (f'<body name="{name}_switch" pos="{fv(sp)}" quat="{fv(swq)}">'
          f'<joint name="{name}_switch_hinge" type="hinge" axis="0 1 0" range="0 {f(w)}" limited="true" '
          f'stiffness="0.05" springref="0" frictionloss="0.002" damping="0.0005" armature="1e-4" '
          f'solreflimit="0.005 1" solimplimit="0.95 0.99 0.001"/>'
          f'<geom name="{name}_switch_paddle" type="box" pos="0.012 0 0" size="0.012 0.008 0.003" {PROP} {SOLID} group="0" '
          f'rgba="{fv(d["rgba_switch"])}" mass="{f(d["switch_mass"])}"/>'
          "</body>")
    m = d["mass"]
    Ixx = m * (3 * (r + t) ** 2 + zt ** 2) / 12
    body = (f'<body name="{name}" pos="{fv(p0 + R0 @ np.array([0, 0, d["base_h"]]))}" quat="{fv(q0)}">\n'
            f'  <freejoint name="{name}_free"/>\n'
            f'  <inertial pos="0.008 0 {f(0.45 * zt)}" mass="{f(m)}" diaginertia="{fv((Ixx, Ixx, m * (r + t) ** 2 / 2))}"/>\n  '
            + "\n  ".join(g) + "\n  " + lid + "\n  " + sw + "\n</body>")
    base = (f'<body name="{name}_base" pos="{fv(p0)}" quat="{fv(q0)}">'
            f'<geom name="{name}_base_disc" type="cylinder" pos="0 0 {f(d["base_h"] / 2)}" size="{f(d["base_r"])} {f(d["base_h"] / 2)}" '
            f'{PROP} {SOLID} group="0" rgba="{fv(d["rgba_base"])}"/></body>')
    prof = [[round(zf, 6), r], [round(zt, 6), r]]
    h_max = d["V_max"] / (math.pi * r * r)
    base_top = float((p0 + R0 @ np.array([0, 0, d["base_h"]]))[2])
    const = {name: {
        "entity": name, "kind": "kettle", "up_axis": [0, 0, 1], "radius": round(r + t, 6), "height": round(zt + t, 6),
        "inner_radius": r, "interior_profile": prof, "V_rim": round(profile_volume(prof), 9), "V_max": d["V_max"],
        "max_line_z": round(zf + h_max, 6), "opening": {"centre": [0.0, 0.0, round(zt + t, 6)], "radius": ro},
        "handle": {"centre": [hx, 0.0, round(0.5 * (hz0 + hz1), 6)], "axis": [0.0, 0.0, 1.0], "radius": hr,
                   "length": round(hz1 - hz0, 6), "geom": f"{name}_handle", "side": "+x"},
        "lid": {"entity": f"{name}_lid", "joint": f"{name}_lid_hinge", "pivot": piv.round(6).tolist(), "axis": [0, 1, 0],
                "radius": rl, "tab": (piv + lid_c + [-rl - 0.006, 0, 0.002]).round(6).tolist(),
                "range": [0.0, math.radians(d["lid_range_deg"])], "frictionloss": d["lid_frictionloss"]},
        "switch": {"entity": f"{name}_switch", "joint": f"{name}_switch_hinge", "on_q": w / 2, "range": [0.0, w],
                   "tip": (sp + 0.024 * ux).round(6).tolist(), "detent_Nm": d["switch_detent_Nm"],
                   "press": "down on the tip"},
        "base": {"entity": f"{name}_base", "pos": p0.round(6).tolist(), "radius": d["base_r"], "top_z": round(base_top, 6),
                 "seat_xy": d["seat_xy"], "seat_z": d["seat_z"], "seat_tilt_deg": d["seat_tilt_deg"]},
        "mass": m + d["lid_mass"] + d["switch_mass"], "material": "glass",
        "aabb": [[-(r + t), -(r + t), 0.0], [round(hx + hr + 0.03, 6), r + t, round(zt + t + 0.01, 6)]],
        "parts": [f"{name}_lid", f"{name}_switch"],          # the base is a support (not a part): "lifted" = off it
        "refs": ["mini electric kettles 0.5-0.8 L (e.g. Bodum Bistro mini 0.5 L), retail listings [U]",
                 "rocker switch operating force 2-6 N [U]", "everything else estimate (module docstring)"],
    }}
    hooks = [FixtureHook(f"{name}_lid", f"{name}_lid_hinge", {}, 0.0, 0.0),
             FixtureHook(f"{name}_switch", f"{name}_switch_hinge",
                         {"detent": {"tau": float(d["switch_detent_Nm"]), "width": w}}, 0.0, 0.0),
             KettlePowerHook(name, f"{name}_free", f"{name}_switch_hinge", w / 2, p0, base_top, d)]
    ents = {name: [name], f"{name}_lid": [f"{name}_lid"], f"{name}_switch": [f"{name}_switch"], f"{name}_base": [f"{name}_base"]}
    return ObjectParts(name=name, worldbody=body + "\n" + base, entities=ents, object_frames={name: name},
                       constants=const, hooks=hooks)
