"""ADL-084 "Tighten a loose cabinet knob": a small cabinet whose door knob is held on by a machine
screw driven from inside the door, and a slotted screwdriver. No hook moves anything except the generic
screw thread (thread.py), reused unchanged; the knob's looseness is only its start state on that thread.

    - {name: cab, type: a18_knob_cabinet, on_table: [x, y], params: {open_deg: 0}}
    - {name: driver, type: a18_screwdriver, pos: [x, y, z], quat: [...]}

`a18_knob_cabinet` (frame: the carcass's front face at its bottom centre, +y into the cabinet, z up):
  * carcass (static) and an overlay door on a plain hinge at its LEFT edge (passive: friction, damping, stops; no catch),
    opening toward the subject. The door slab has a 5 mm square hole (a 5 mm clearance hole for an M4 screw) at the
    knob position near its free edge.
  * knob `<name>_knob` (free body: a zinc knob, 30 mm diameter, 25 mm projection, with a 9 mm rose whose back face meets
    the door) and screw `<name>_knob_screw` (free body: an ISO 1580 M4 x 25 slotted pan-head screw) whose shank passes the
    hole from the inside into the knob's tapped hole: thread.py `ThreadSpec(base=<knob>, parts=[<screw>], preset M4)`.
  * The screw starts engaged LOOSE_TURNS (1.5) turns out of its seat, so the knob has ~1 mm of axial play on the door and
    droops / wobbles on the screw (`LooseThreadHook`: thread.py's ThreadHook with only the reset angle changed, an
    initial condition; P's capture / friction / coast logic untouched). The geometry closes the play at
    phi = CLAMP_DEG (the thread's seat_deg = 30 deg, where its preload friction starts to rise): from there to the seat
    the knob is clamped to the door by contact (interference <= p x 30/360 = 0.058 mm). A knob not held turns with the
    screw (thread friction 0.02 N m against nearly nothing), as a real loose knob does.
  Logged frames: `<name>` (carcass), `<name>_door`, `<name>_knob` (z toward the door, origin = rose back-face centre),
  `<name>_knob_screw` (z = the thread axis toward the head, origin = the head's bearing face). Extra: the thread's
  `<name>_knob_thread_{engaged, angle, h, part}` (thread.py), `<name>_door_q` (rad, + = open).
`a18_screwdriver` (frame: origin at the blade tip, z along the shaft from the handle to the tip): slotted 5.5 x 100 mm.

Numbers ([V] seen at the source, [S] standard, [E] estimate, [C] chosen):
* M4 screw: pitch 0.7 mm, pan head d 8 mm, k 2.6 mm, slot 1.2 mm wide x 1.2 mm deep (ISO 1580 [S]); modelled slot
  1.6 mm wide so that a 1.0 mm blade enters with 0.3 mm a side [C numerics]; mass 3.5 g [E]; shank 25 mm [S length].
* 5 mm clearance hole (ISO 273 medium series for M4 is 4.5 mm; cabinet installers drill 3/16-in = 4.8 mm) [E].
* door 18 mm MDF / particle board (cabinet doors 16-19 mm [E]); hinge friction 0.10 N m, damping 0.05 N m s/rad as the fixtures'
  cabinet_door [E]; stop 110 deg [E].
* knob 30 mm diameter, 25 mm projection, rose 18 mm (cabinet knob listings 25-38 mm [E]); zinc alloy 35 g [E].
* screwdriver 5.5 mm x 100 mm slotted: tip 5.5 x 1.0 mm (ISO 2380-1 tip 1.0 x 5.5 [S]), shaft 5 mm, handle 28 mm x
  108 mm [E]; mass 0.075 kg [E].
* thread: P's M4 preset unchanged (seat torque 1.0 N m estimate, running 0.02 N m, 8 turns, seat_deg 30).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import thread as T
from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv
from .fixtures import MOUNT_CONTACT, PROP_CONTACT, WOOD_RGBA, FRONT_RGBA, METAL_RGBA, STOP_SOLREF, STOP_SOLIMP, RHO_MDF

CAB = {"width": 0.28, "height": 0.30, "depth": 0.26, "panel": 0.015, "door_t": 0.018, "door_gap": 0.001,
       "knob_from_edge": 0.04, "knob_z_frac": 0.62, "hinge_frictionloss": 0.10, "hinge_damping": 0.05,
       "max_open_deg": 110.0, "open_deg": 0.0}
HOLE_H = 0.0025                     # [E] half side of the square clearance hole (5 mm)
SHANK_R, SHANK_L = 0.002, 0.025     # [S] M4 x 25
HEAD_R, HEAD_BASE, SLOT_W, SLOT_D = 0.004, 0.0014, 0.0016, 0.0012   # [S] pan head d 8, base + slot depth = k 2.6 mm
M_SCREW = 0.0035                    # [E]
ROSE_R, ROSE_L, BORE_R = 0.009, 0.008, 0.0026    # [E] rose radius / length, bore radius (shank 2 mm + 0.6 mm)
KNOB_R, KNOB_L, M_KNOB = 0.015, 0.017, 0.035     # [E] knob head radius / length, mass
LOOSE_TURNS = 1.5                   # [C] the start: 1.5 turns out of the seat (~1 mm of play: a knob that wobbles)
CLAMP_DEG = 30.0                    # [C] = the M4 preset's seat_deg: the play closes where the preload friction starts
KNOB_RGBA, SCREW_RGBA = "0.55 0.55 0.58 1", "0.75 0.75 0.78 1"
SCREW_CONTACT = ('condim="4" friction="0.5 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
                 'contype="16" conaffinity="17" group="0"')    # [E] steel: mu 0.5 (it takes the max of a pair anyway)
DRIVER = {"tip_w": 0.0055, "tip_t": 0.0010, "tip_l": 0.006, "shaft_r": 0.0025, "shaft_l": 0.100, "handle_r": 0.014,
          "handle_l": 0.108, "m_handle": 0.055, "m_shaft": 0.020}
DRIVER_RGBA = "0.85 0.20 0.15 1"
# 2026-12-08, OPT-IN, defaults unchanged: cabinet param head="combo" = a combination (slot + cross) recess, the
# usual knob-screw head (M4 / 8-32 combo head; ISO 7045 cross-recessed pan head k 3.1 mm = base 1.4 + recess 1.7 [S],
# channels SLOT_W wide both ways [C numerics, as the slot]); driver param tip="cross" = two crossed blades 4.5 x 1.0 mm
# (a PH2-like point without the taper [C]). The cross repeats every 90 deg and confines the tip both ways.
COMBO_D, CROSS_TIP_W = 0.0017, 0.0045


def _ring(prefix, n, r_in, r_out, z0, z1, attrs, rgba, mass):
    out = []
    rm, hr, hz = 0.5 * (r_in + r_out), 0.5 * (r_out - r_in), 0.5 * (z1 - z0)
    ht = r_out * math.tan(math.pi / n) * 1.01
    for k in range(n):
        a = 2 * math.pi * k / n
        q = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
        out.append(f'<geom name="{prefix}{k}" type="box" size="{f(hr)} {f(ht)} {f(hz)}" '
                   f'pos="{fv((rm * math.cos(a), rm * math.sin(a), z0 + hz))}" quat="{fv(q)}" {attrs} rgba="{rgba}" '
                   f'mass="{f(mass / n)}"/>')
    return out


def _box(name, c, h, attrs, rgba, mass=None):
    m = "" if mass is None else f' mass="{f(mass)}"'
    return f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" {attrs} rgba="{rgba}"{m}/>'


class LooseThreadHook(T.ThreadHook):
    """thread.py's ThreadHook, unchanged except the reset: the engaged part starts `phi0` (rad) out of its seat instead
    of on it (an initial condition, applied the way ThreadHook places a seated part). Everything at run time is P's."""

    def __init__(self, base_hook: T.ThreadHook, phi0: float):
        super().__init__(base_hook.spec, base_hook.r, base_hook.catch)
        self.phi0 = float(phi0)

    def reset(self, model, data) -> None:
        super().reset(model, data)
        if self.engaged is None:
            return
        i = self.engaged
        data.qpos[self.qh], data.qpos[self.qs] = self.phi0, self.k * self.phi0
        data.qvel[self.vh] = data.qvel[self.vs] = 0.0
        self.mj.mj_kinematics(model, data)
        qa, va = self.part_q[i], self.part_v[i]
        data.qpos[qa:qa + 3] = data.xpos[self.b_fol]
        data.qpos[qa + 3:qa + 7] = data.xquat[self.b_fol]
        data.qvel[va:va + 6] = 0.0
        self.mj.mj_forward(model, data)
        model.dof_frictionloss[self.vh] = self._friction(self.phi0)


class DoorLogHook(Hook):
    """Logs the door hinge angle (extra/<name>_door_q, rad, + = open). Reads only that joint; acts on nothing."""

    def __init__(self, name: str):
        self.name, self.adr = name, None

    def bind(self, model, data) -> None:
        import mujoco
        self.adr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{self.name}_hinge")])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_door_q": float(data.qpos[self.adr])}


def geometry(params: dict | None = None) -> dict:
    c = {**CAB, **(params or {})}
    Wd, Hd, td, g = c["width"], c["height"], c["door_t"], c["door_gap"]
    xk = Wd - c["knob_from_edge"]                       # knob axis in the door frame (from the hinge edge)
    zk = c["knob_z_frac"] * Hd
    k = T.THREADS["M4"]["pitch"] / (2 * math.pi)
    interf = k * math.radians(CLAMP_DEG)                # length of play closed between CLAMP_DEG and the seat
    seat_z = td - interf                                # bearing face above the knob's back face at the seat
    phi0 = 2 * math.pi * float(c.get("loose_turns", LOOSE_TURNS))   # opt-in param (default 1.5 unchanged)
    gap0 = seat_z + k * phi0 - td                       # the start's axial play
    return {"c": c, "Wd": Wd, "Hd": Hd, "td": td, "g": g, "xk": xk, "zk": zk, "k": k, "seat_z": seat_z,
            "phi0": phi0, "gap0": gap0, "interf": interf}


@register("a18_knob_cabinet")
def build_knob_cabinet(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: any CAB key; knob_pose_rel ([x, y, z, qw, qx, qy, qz]: the knob's start pose in the door frame, e.g. its
    settled droop; default = coaxial with the hole, its play all on the knob's side)."""
    params = dict(params or {})
    rel = params.pop("knob_pose_rel", None)
    head_kind = params.pop("head", "slot")            # "slot" (default) | "combo" (opt-in)
    # 2026-12-08, opt-in numerics for a held knob turned by a hand-held driver (default None = unchanged XML):
    # screw_mass (kg): the screw's declared mass (as thread.py's INERTIA_MIN floor: MuJoCo's constraint / contact rows
    #   scale with the light body's mass; at 3.5 g the driver's wall contact shoves the screw instead of turning it);
    # knob_inertia (kg m^2): declared principal inertia of the 35 g knob (a weld or a grip on it carries torque in
    #   proportion; at ~4e-6 a held knob still turned 19 deg with the screw);
    # screw_torsion (m): torsional friction of the screw's contacts (priority 1, so it overrides the door's 0.01 m):
    #   pan head on wood mu 0.5 x r_eff ~3.3 mm = 0.0017 m (0.01 m x 6 N push = 0.06 N m, 3x the thread's running torque).
    screw_mass = params.pop("screw_mass", None)
    knob_inertia = params.pop("knob_inertia", None)
    screw_torsion = params.pop("screw_torsion", None)
    G = geometry(params)
    c, Wd, Hd, td, g, xk, zk = G["c"], G["Wd"], G["Hd"], G["td"], G["g"], G["xk"], G["zk"]
    W, H, D, t = Wd + 0.004, Hd + 0.004, c["depth"], c["panel"]
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float) / np.linalg.norm(ctx.quat)
    R0 = T.quat_to_mat(q0)
    carcass = [
        _box(f"{name}_bottom", (0, D / 2, t / 2), (W / 2, D / 2, t / 2), MOUNT_CONTACT, WOOD_RGBA),
        _box(f"{name}_top", (0, D / 2, H - t / 2), (W / 2, D / 2, t / 2), MOUNT_CONTACT, WOOD_RGBA),
        _box(f"{name}_left", (-W / 2 + t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2 - t), MOUNT_CONTACT, WOOD_RGBA),
        _box(f"{name}_right", (W / 2 - t / 2, D / 2, H / 2), (t / 2, D / 2, H / 2 - t), MOUNT_CONTACT, WOOD_RGBA),
        _box(f"{name}_back", (0, D - t / 2, H / 2), (W / 2 - t, t / 2, H / 2 - t), MOUNT_CONTACT, WOOD_RGBA),
        _box(f"{name}_shelf", (0, D / 2 + 0.01, H / 2), (W / 2 - t, D / 2 - t - 0.01, 0.008), MOUNT_CONTACT, WOOD_RGBA),
    ]
    # door frame: origin on the hinge line at the door's bottom, x along the closed door toward its free edge, y = the
    # carcass's (+ into the cabinet), so the slab spans y in [-td, 0]; hinge axis -z opens the free edge toward -y
    pivot = np.array([-Wd / 2, -g, 0.002])
    ax = -1.0
    ys = -td / 2
    m_door = RHO_MDF * Wd * Hd * td
    slabs = [("l", (0.0, xk - HOLE_H), (0.0, Hd)), ("r", (xk + HOLE_H, Wd), (0.0, Hd)),
             ("b", (xk - HOLE_H, xk + HOLE_H), (0.0, zk - HOLE_H)), ("t", (xk - HOLE_H, xk + HOLE_H), (zk + HOLE_H, Hd))]
    door = []
    for nm, (xa, xb), (za, zb) in slabs:
        h = ((xb - xa) / 2, td / 2, (zb - za) / 2)
        door.append(_box(f"{name}_door_{nm}", ((xa + xb) / 2, ys, (za + zb) / 2), h, PROP_CONTACT, FRONT_RGBA,
                         mass=m_door * (xb - xa) * (zb - za) / (Wd * Hd)))
    q_open = math.radians(float(c["open_deg"]))
    door_xml = (f'<body name="{name}_door" pos="{fv(pivot)}">\n'
                f'    <joint name="{name}_hinge" type="hinge" axis="0 0 {f(ax)}" limited="true" '
                f'range="0 {f(math.radians(c["max_open_deg"]))}" frictionloss="{f(c["hinge_frictionloss"])}" '
                f'damping="{f(c["hinge_damping"])}" armature="0.002" solreflimit="{STOP_SOLREF}" '
                f'solimplimit="{STOP_SOLIMP}"/>\n    ' + "\n    ".join(door) + "\n  </body>")
    cab_xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  ' + "\n  ".join(carcass) + "\n  " + door_xml
               + "\n</body>")
    # door frame in the world (closed or at open_deg): R_d = R0 Rz(-q)
    cq, sq = math.cos(q_open), math.sin(q_open)
    Rz = np.array([[cq, sq, 0.0], [-sq, cq, 0.0], [0.0, 0.0, 1.0]])
    R_door = R0 @ Rz
    p_door = p0 + R0 @ pivot
    # knob frame in the door frame: origin on the hole axis at the knob's back face, z = +y_door (toward the door)
    q_kd = np.array([math.cos(-math.pi / 4), math.sin(-math.pi / 4), 0.0, 0.0])    # Rx(-90 deg): z -> +y
    if rel is None:
        p_kd = np.array([xk, -td - G["gap0"], zk])
    else:
        p_kd, q_kd = np.asarray(rel[:3], float), np.asarray(rel[3:7], float)
    p_knob = p_door + R_door @ p_kd
    q_knob = T.quat_mul(_mat_quat(R_door), q_kd)
    knob = f"{name}_knob"
    screw = f"{knob}_screw"                    # named under the knob: the audit groups it with the thread base
    kg = _ring(f"{knob}_rose", 12, BORE_R, ROSE_R, -ROSE_L, 0.0, PROP_CONTACT, KNOB_RGBA, M_KNOB * 0.25)
    kg.append(f'<geom name="{knob}_head" type="cylinder" size="{f(KNOB_R)} {f(KNOB_L / 2)}" '
              f'pos="0 0 {f(-ROSE_L - KNOB_L / 2)}" {PROP_CONTACT} rgba="{KNOB_RGBA}" mass="{f(M_KNOB * 0.75)}"/>')
    spec = T.ThreadSpec(name=knob, base=knob, base_entity=knob, parts=[screw], seat_pos=(0.0, 0.0, G["seat_z"]),
                        preset="M4", engaged=screw)
    tp = T.build(spec)
    if knob_inertia is not None:                      # COM of the rose (1/4) + head (3/4) on the axis
        kz = -(0.25 * ROSE_L / 2 + 0.75 * (ROSE_L + KNOB_L / 2))
        kg.insert(0, f'<inertial pos="0 0 {f(kz)}" mass="{f(M_KNOB)}" diaginertia="{f(knob_inertia)} {f(knob_inertia)} {f(knob_inertia)}"/>')
    knob_xml = (f'<body name="{knob}" pos="{fv(p_knob)}" quat="{fv(q_knob)}">\n  <freejoint name="{knob}_free"/>\n  '
                + "\n  ".join(kg) + "\n  " + tp.follower_xml + "\n</body>")
    sg = [f'<geom name="{screw}_shank" type="capsule" fromto="0 0 {f(-SHANK_L + SHANK_R)} 0 0 {f(-0.0005)}" '
          f'size="{f(SHANK_R)}" {SCREW_CONTACT} rgba="{SCREW_RGBA}" mass="{f(M_SCREW * 0.6)}"/>',
          f'<geom name="{screw}_head" type="cylinder" size="{f(HEAD_R)} {f(HEAD_BASE / 2)}" pos="0 0 {f(HEAD_BASE / 2)}" '
          f'{SCREW_CONTACT} rgba="{SCREW_RGBA}" mass="{f(M_SCREW * 0.25)}"/>']
    hw = (2 * HEAD_R * 0.9) / 2                         # slot halves: boxes 7.2 mm long across the head
    hy = (2 * HEAD_R * 0.85 - SLOT_W) / 4
    if head_kind == "combo":                            # four quadrants: channels SLOT_W wide, COMBO_D deep, both ways
        hq = (2 * HEAD_R * 0.85 - SLOT_W) / 4
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            sg.append(f'<geom name="{screw}_slot_q{i}" type="box" size="{f(hq)} {f(hq)} {f(COMBO_D / 2)}" '
                      f'pos="{f(sx * (SLOT_W / 2 + hq))} {f(sy * (SLOT_W / 2 + hq))} {f(HEAD_BASE + COMBO_D / 2)}" '
                      f'{SCREW_CONTACT} rgba="{SCREW_RGBA}" mass="{f(M_SCREW * 0.0375)}"/>')
    for sgn, nm in (((1, "a"), (-1, "b")) if head_kind != "combo" else ()):
        sg.append(f'<geom name="{screw}_slot_{nm}" type="box" size="{f(hw)} {f(hy)} {f(SLOT_D / 2)}" '
                  f'pos="0 {f(sgn * (SLOT_W / 2 + hy))} {f(HEAD_BASE + SLOT_D / 2)}" {SCREW_CONTACT} '
                  f'rgba="{SCREW_RGBA}" mass="{f(M_SCREW * 0.075)}"/>')
    screw_xml = (f'<body name="{screw}" pos="{fv(p_knob)}" quat="{fv(q_knob)}">\n  <freejoint name="{screw}_free"/>\n  '
                 + "\n  ".join(sg) + "\n</body>")
    sp = ObjectParts(name=screw, worldbody=screw_xml)
    sp, irep = T.floor_part_inertia(sp, screw)
    if screw_mass is not None:
        import re
        sp.worldbody, n = re.subn(r'(<body name="%s"[^>]*>\s*<inertial [^>]*?mass=")[^"]*"' % screw, r'\g<1>%s"' % f(screw_mass), sp.worldbody, count=1)
        assert n == 1, "screw inertial not found"
    if screw_torsion is not None:
        sp.worldbody = sp.worldbody.replace('friction="0.5 0.01 0.001"', f'priority="1" friction="0.5 {f(screw_torsion)} 0.0001"')
    base_hook = tp.hooks[0]
    hook = LooseThreadHook(base_hook, G["phi0"])
    hole_c = p_door + R_door @ np.array([xk, -td / 2, zk])
    info = dict(tp.info)
    info.update({"loose_turns": float(G["c"].get("loose_turns", LOOSE_TURNS)), "phi0": G["phi0"], "clamp_deg": CLAMP_DEG, "play0_m": round(G["gap0"], 6),
                 "play_law": "axial play = pitch / (2 pi) x (phi - clamp_deg), 0 for phi <= clamp_deg",
                 "screw_inertia_floor": irep})
    constants = {
        name: {"kind": "knob_cabinet", "builder": "a18_knob_cabinet", "entity": name, "door": f"{name}_door",
               "knob": knob, "screw": screw, "width": W, "height": H, "depth": D, "door_width": Wd,
               "door_height": Hd, "door_thickness": td,
               "hinge": {"joint": f"{name}_hinge", "axis_world": (R0 @ np.array([0, 0, ax])).tolist(),
                         "pivot_world": (p0 + R0 @ pivot).tolist(), "range_deg": [0.0, c["max_open_deg"]],
                         "frictionloss": c["hinge_frictionloss"], "damping": c["hinge_damping"], "q_closed": 0.0},
               "knob_local_door": [xk, -td, zk], "inner_face_y_door": 0.0, "hole_world0": hole_c.tolist(),
               "thread": info},
        f"{name}_door": {"entity": name, "parent": name, "kind": "door"},
        knob: {"entity": knob, "kind": "knob", "parts": [screw], "radius": KNOB_R,
               "aabb": [[-KNOB_R, -KNOB_R, -(ROSE_L + KNOB_L)], [KNOB_R, KNOB_R, 0.0]], "rose_radius": ROSE_R, "projection": ROSE_L + KNOB_L,
               "mass": M_KNOB, "thread": info},
        screw: {"entity": screw, "kind": "screw", "head_radius": HEAD_R, "head_height": HEAD_BASE + SLOT_D,
                "slot": {"axis_local": [1.0, 0.0, 0.0], "width": SLOT_W, "depth": SLOT_D,
                         "top_local": [0.0, 0.0, HEAD_BASE + SLOT_D]}, "mass": M_SCREW, "length": SHANK_L},
    }
    if head_kind == "combo":
        constants[screw].update({"head": "combo", "head_height": HEAD_BASE + COMBO_D,
                                 "slot": {"axis_local": [1.0, 0.0, 0.0], "width": SLOT_W, "depth": COMBO_D, "symmetry_deg": 90.0,
                                          "top_local": [0.0, 0.0, HEAD_BASE + COMBO_D]}})
    return ObjectParts(
        name=name, worldbody=cab_xml + "\n" + knob_xml + "\n" + sp.worldbody, equality=tp.equality_xml,
        entities={name: [name, f"{name}_door"], knob: [knob, f"{knob}_follower"], screw: [screw]},
        object_frames={name: name, f"{name}_door": f"{name}_door", knob: knob, screw: screw},
        constants=constants, hooks=[hook, DoorLogHook(name)],
        init_qpos={f"{name}_hinge": [q_open]} if q_open else {})


def _mat_quat(R) -> np.ndarray:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


@register("a18_screwdriver")
def build_screwdriver(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: any DRIVER key; lying (default True: laid on its side, the tip toward the item's heading -x, so that
    `yaw_deg` turns it about its tip; False: ctx.quat as given). Frame: origin at the blade tip, z from the handle
    toward the tip."""
    params = dict(params or {})
    lying = bool(params.pop("lying", True))
    tip_kind = params.pop("tip", "slot")               # "slot" (default) | "cross" (opt-in)
    if tip_kind == "cross":
        params.setdefault("tip_w", CROSS_TIP_W)
    d = {**DRIVER, **params}
    p0 = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    if lying:                                           # shaft horizontal, the tip toward -x of the heading
        q0 = T.quat_mul(q0, np.array([math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0]))
    tl, sl, hl, hr, sr = d["tip_l"], d["shaft_l"], d["handle_l"], d["handle_r"], d["shaft_r"]
    z_sh0, z_sh1 = -(tl + sl), -(tl + 0.002)
    z_h0, z_h1 = z_sh0 - hl + hr, z_sh0 - 0.004 - hr          # handle capsule (its caps inside the 108 mm)
    g = [f'<geom name="{name}_handle" type="capsule" fromto="0 0 {f(z_h0)} 0 0 {f(z_h1)}" size="{f(hr)}" '
         f'{PROP_CONTACT} rgba="{DRIVER_RGBA}" mass="{f(d["m_handle"])}"/>',
         f'<geom name="{name}_shaft" type="capsule" fromto="0 0 {f(z_sh0)} 0 0 {f(z_sh1)}" size="{f(sr)}" '
         f'{SCREW_CONTACT} rgba="{METAL_RGBA}" mass="{f(d["m_shaft"] * 0.95)}"/>',
         f'<geom name="{name}_tip" type="box" size="{f(d["tip_w"] / 2)} {f(d["tip_t"] / 2)} {f(tl / 2)}" '
         f'pos="0 0 {f(-tl / 2)}" {SCREW_CONTACT} rgba="{METAL_RGBA}" mass="{f(d["m_shaft"] * 0.05)}"/>']
    if tip_kind == "cross":                             # the second blade, at 90 deg (the tip's mass split in two)
        g[2] = g[2].replace(f'mass="{f(d["m_shaft"] * 0.05)}"', f'mass="{f(d["m_shaft"] * 0.025)}"')
        g.append(f'<geom name="{name}_tip2" type="box" size="{f(d["tip_t"] / 2)} {f(d["tip_w"] / 2)} {f(tl / 2)}" '
                 f'pos="0 0 {f(-tl / 2)}" {SCREW_CONTACT} rgba="{METAL_RGBA}" mass="{f(d["m_shaft"] * 0.025)}"/>')
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  '
           + "\n  ".join(g) + "\n</body>")
    parts = ObjectParts(name=name, worldbody=xml, entities={name: [name]}, object_frames={name: name})
    L = tl + sl + hl
    parts.constants = {name: {"entity": name, "kind": "screwdriver", "radius": hr,
                              "aabb": [[-hr, -hr, -L], [hr, hr, 0.0]], "tip": {"width": d["tip_w"], "thickness": d["tip_t"],
                                                                        "length": tl, "axis_local": [1.0, 0.0, 0.0]},
                              "tip_kind": tip_kind, "shaft_axis_local": [0.0, 0.0, 1.0],
                              "handle": {"radius": hr, "z_local": [z_h0 - hr, z_h1 + hr], "out_local": [1.0, 0.0, 0.0]},
                              "length": L, "mass": d["m_handle"] + d["m_shaft"]}}
    return parts
