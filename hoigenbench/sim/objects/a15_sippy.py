"""`a15_sippy_cup` (ADL-092 "Fill a sippy cup and snap on the lid"): a 7 oz sippy cup with an outer
snap bead under its rim, and a free snap-on spout lid with a compliant skirt. The snap fit is pure contact geometry with
spring-loaded skirt fingers (baby_bottle's cap pattern, a3_baby_bottle.py, re-sized; that module is not edited):
no hook moves anything.

    - {name: cup, type: a15_sippy_cup, on_table: [x, y], params: {lid_at: [x, y]}}

Logged objects (frames z up): `<name>` (the cup: cup.build_cup CALLED unchanged at sippy-cup size, frame = base centre;
the bead geoms are added to its body), `<name>_lid` (frame = the centre of the lid's open rim, at the fingers' tips).
Entities: `<name>`, `<name>_lid` (lid + its skirt fingers). extra/<name>_lid_finger_q (rad, + = spread) per logged frame
(LidLogHook: reads only these joints, acts on nothing).

**Snap fit (contact only, compliant skirt).** The lid's skirt is N_FINGERS fingers, each a body on a hinge at its top
(axis tangent to the rim) with a passive joint spring (FINGER_K, rest = straight) and an inward bead at its tip. The cup
has an outer bead (a ring of capsules) BEAD_DZ below its rim. Pressed down, the finger beads ride over the cup bead (the
fingers spread ~1.3 mm), pass it and spring back under it: the lid is retained by contact and sits on the cup's rim on
an inner ledge. Pulled off, the beads must spread the fingers again. The hand meets every part (bit 1).

Numbers ([V] seen at the source, [U] unverified, [E] estimate, [C] chosen):
* cup: 7 oz (207 mL) sippy cups (Munchkin / NUK class listings) [U]; inner radius 29 -> 32 mm, 70 mm deep, floor 5 mm
  (219 mL to the rim) [E]; mass 0.06 kg (PP) [E].
* bead: 1 mm tube on the outer wall, 6.5 mm under the rim [E: as baby_bottle's ring bead, re-sized]; interference with the
  finger beads 1.3 mm (as baby_bottle) [E].
* lid: outer radius rim + 2.7 mm, wall 1.2 mm, 12 fingers, height 22 mm + a soft spout (rigid stand-in) 18 mm tall
  [E: sippy-lid class]; mass 0.015 kg [E].
* FINGER_K 0.054 N m/rad per finger, armature 6e-7, damping 1.8e-4: baby_bottle's values (rig there: ~9 N for 8 fingers);
  this lid's snap force is measured on a snap rig [C: no published sippy-lid snap
  force found].
"""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, revolution_vertices
from .cup import build_cup, cup_dims

CUP: dict[str, Any] = {"inner_radius_bottom": 0.029, "inner_radius_top": 0.032, "inner_height": 0.070, "wall": 0.003,
                       "floor": 0.005, "n_sides": 20, "mass": 0.06, "rgba": (0.55, 0.80, 0.70, 0.45), "smooth_walls": True}
BEAD_R, BEAD_DZ = 0.0015, 0.0065           # [E] cup bead tube radius, depth of its centre under the rim
FBEAD_R = 0.0015                           # [E] finger bead radius
INTERFERENCE = 0.0009                      # [E] finger-bead / cup-bead radial overlap; with these radii the first
                                           # contact's normal is 44 deg from vertical (21 deg with the lid 1 mm off-centre), past the 17 deg friction angle of
                                           # PP on PP (mu 0.3): baby_bottle's 1.3 mm with 0.8 / 1.0 mm beads self-locked here
                                           # (rig v1: no snap at 40 N; snap_rig.json history in feasibility.md)
FINGER_CLEAR = 0.0002                      # [C] the unspread finger beads clear the cup's outer rim by 0.2 mm (rig v1:
                                           # a 0.6 mm overlap with the rim corner held the lid up to 32 N)
CAP_CLEAR, CAP_WALL = 0.0027, 0.0012       # [E] lid wall offset from the cup's outer rim radius, wall thickness
LID_H = 0.022                              # [E] lid height from the finger tips to its top
SPOUT = (0.009, 0.006, 0.018)              # [E] spout half-width, half-depth, height (rigid stand-in for the soft spout)
N_FINGERS = 12                             # [E]
FINGER_K, FINGER_ARM, FINGER_DAMP = 0.108, 1.2e-6, 3.6e-4    # 2x baby_bottle's spring (retention), armature / damping
                                                             # scaled with it (same omega, damping ratio) [C]
LEDGE_T = 0.0035                           # as baby_bottle: thick enough that a snap-through cannot tunnel the rim
M_LID, I_MIN = 0.015, 2.0e-5               # [E]; baby_bottle's inertia floor [C numerics]
PP_MU = 0.3                                # [E] PP on PP (as baby_bottle)
# Lead-in: the cup's contact hull (cup.build_cup's invisible smooth hull,
# the only cup geom the lid and the hand touch) is rebuilt here with a conical top: its outer face chamfered from the
# outer radius at RIM_CHAMFER[1] under the rim to RIM_CHAMFER[0] inside it at the rim, leaving a flat rim top for the
# lid's ledge. A finger bead set down off-centre lands on the chamfer and the press drives the lid to centre (snap fits
# are designed with 30-45 deg lead-ins) [C]. HULL_MU: the hull is PP like the lid; it kept cup.build_cup's default 1.0,
# which under MuJoCo's max rule made every lid-on-rim contact mu 1.0 (friction angle 45 deg: no lead-in can slide). The
# hand (skin 1.2) and the table (1.0) still take their own, higher value under the max rule [E: PP on PP 0.3, as PP_MU].
RIM_CHAMFER = (0.0025, 0.0025)             # [C] radial inset at the rim, height of the chamfer (45 deg)
HULL_MU = PP_MU
PROP = 'solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
BITS_SNAP = 'contype="65" conaffinity="65"'
RGBA_LID = "0.95 0.65 0.35 0.85"


def geometry(cp: dict | None = None) -> dict:
    d = cup_dims({**CUP, **(cp or {})})
    ro = d["outer_radius"]                                  # outer radius at the rim
    slope = (d["rt"] - d["rb"]) / d["H"]
    zb = d["rim_z"] - BEAD_DZ
    fbead_rc = ro + FINGER_CLEAR + FBEAD_R                  # unspread finger beads just clear of the rim
    bead_rc = fbead_rc - FBEAD_R + INTERFERENCE - BEAD_R    # cup bead: its outer extent overlaps the fingers by I
    assert bead_rc - BEAD_R < ro - slope * BEAD_DZ, "cup bead detached from the wall"
    cap_ro = ro + CAP_CLEAR
    dz_contact = math.sqrt(max((BEAD_R + FBEAD_R) ** 2 - (fbead_rc - bead_rc) ** 2, 0.0))
    fbead_z_cup = zb - dz_contact - 0.0002                  # finger bead centre under the cup bead when snapped
    lid_origin_cup = fbead_z_cup - FBEAD_R                  # the lid frame (finger tips) in the cup frame, snapped
    ledge_z = d["rim_z"] - lid_origin_cup                   # lid-frame height of the ledge's underside
    return {"d": d, "outer_radius": ro, "bead_z": zb, "bead_rc": bead_rc, "fbead_rc": fbead_rc, "cap_ro": cap_ro,
            "lid_z_on_cup": lid_origin_cup, "ledge_z": ledge_z, "rim_z": d["rim_z"], "r_in_top": d["rt"]}


def _ring_of(name, n, r_in, r_out, z0, z1, attrs, rgba, mass=None):
    out = []
    rm, hr, hz = 0.5 * (r_in + r_out), 0.5 * (r_out - r_in), 0.5 * (z1 - z0)
    ht = rm * math.tan(math.pi / n) * 1.02
    for k in range(n):
        a = 2 * math.pi * k / n
        q = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
        m = "" if mass is None else f' mass="{f(mass / n)}"'
        out.append(f'<geom name="{name}{k}" type="box" size="{f(hr)} {f(ht)} {f(hz)}" '
                   f'pos="{fv((rm * math.cos(a), rm * math.sin(a), z0 + hz))}" quat="{fv(q)}" {attrs} rgba="{rgba}"{m}/>')
    return out


def _lid_xml(lid: str, pos, quat, g: dict) -> str:
    zl, H, cro = g["ledge_z"], g["ledge_z"] + LID_H - 0.0075, g["cap_ro"]
    fr = f'friction="{f(PP_MU)} 0.005 0.0001"'
    snap = f'condim="4" {fr} {PROP} {BITS_SNAP}'
    m_fixed = M_LID * 0.75
    geo = _ring_of(f"{lid}_wall", 20, cro - CAP_WALL, cro, zl, H - CAP_WALL, snap, RGBA_LID, mass=m_fixed * 0.4)
    geo.append(f'<geom name="{lid}_top" type="cylinder" size="{f(cro)} {f(CAP_WALL / 2)}" pos="0 0 {f(H - CAP_WALL / 2)}" '
               f'{snap} rgba="{RGBA_LID}" mass="{f(m_fixed * 0.3)}"/>')
    sx, sy, sh = SPOUT
    geo.append(f'<geom name="{lid}_spout" type="box" size="{f(sx)} {f(sy)} {f(sh / 2)}" '
               f'pos="0 {f(0.55 * cro)} {f(H + sh / 2)}" {snap} rgba="{RGBA_LID}" mass="{f(m_fixed * 0.1)}"/>')
    geo += _ring_of(f"{lid}_ledge", 20, g["r_in_top"] - 0.002, cro - CAP_WALL + 0.0002, zl, zl + LEDGE_T, snap, RGBA_LID,
                    mass=m_fixed * 0.2)
    I_c = tuple(max(v, I_MIN) for v in (m_fixed * (cro ** 2 / 2 + H ** 2 / 12),) * 2 + (m_fixed * cro ** 2,))
    xml = [f'<body name="{lid}" pos="{fv(pos)}" quat="{fv(quat)}">', f'  <freejoint name="{lid}_free"/>',
           f'  <inertial pos="0 0 {f(0.6 * H)}" mass="{f(m_fixed)}" diaginertia="{fv(I_c)}"/>'] + ["  " + x for x in geo]
    m_f = M_LID * 0.25 / N_FINGERS
    rmid = cro - CAP_WALL / 2
    half_w = rmid * math.tan(math.pi / N_FINGERS) * 0.92
    for k in range(N_FINGERS):
        a = 2 * math.pi * (k + 0.5) / N_FINGERS
        c, sn = math.cos(a), math.sin(a)
        q = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
        fb = f"{lid}_f{k}"
        xml += [f'  <body name="{fb}" pos="{fv((rmid * c, rmid * sn, zl))}" quat="{fv(q)}">',
                f'    <joint name="{fb}_hinge" type="hinge" axis="0 -1 0" stiffness="{f(FINGER_K)}" springref="0" '
                f'armature="{FINGER_ARM:.3g}" damping="{FINGER_DAMP:.3g}" limited="true" range="-0.05 0.45"/>',
                f'    <geom name="{fb}_wall" type="box" size="{f(CAP_WALL / 2)} {f(half_w)} {f(zl / 2)}" pos="0 0 {f(-zl / 2)}" '
                f'{snap} rgba="{RGBA_LID}" mass="{f(m_f * 0.8)}"/>',
                f'    <geom name="{fb}_bead" type="capsule" size="{f(FBEAD_R)} {f(half_w * 0.9)}" '
                f'pos="{f(g["fbead_rc"] - rmid)} 0 {f(-zl + FBEAD_R)}" quat="0.70711 0.70711 0 0" {snap} '
                f'rgba="{RGBA_LID}" mass="{f(m_f * 0.2)}"/>',
                '  </body>']
    xml.append('</body>')
    return "\n".join(xml)


class LidLogHook(Hook):
    """Logs the lid fingers' spread (extra/<lid>_finger_q, rad, + = outward) once per logged frame. Reads only these
    joints; acts on nothing."""

    def __init__(self, lid: str):
        self.lid, self.adr = lid, []

    def bind(self, model, data) -> None:
        import mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.adr = [int(model.jnt_qposadr[jid(f"{self.lid}_f{k}_hinge")]) for k in range(N_FINGERS)]

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.lid}_finger_q": np.array([float(data.qpos[a]) for a in self.adr])}


def _lead_in(name: str, parts: ObjectParts, g: dict) -> None:
    """Replace the cup's smooth contact hull (same name, same frustum below the chamfer) by one with the chamfered top
    (RIM_CHAMFER) and PP friction (HULL_MU). The water-only walls and every constant are unchanged (rim_z, radii)."""
    d = g["d"]
    if not d["p"].get("smooth_walls"):
        return
    import re
    if RIM_CHAMFER is not None:
        rb, rt, t, H = d["rb"], d["rt"], d["t"], d["H"]
        z_a, z_b = 0.0015, d["rim_z"]
        k = t / math.cos(math.atan2(rt - rb, H))
        r_at = lambda z: rb + (rt - rb) * (z - z_a) / (z_b - z_a) + k
        w, h = RIM_CHAMFER
        rings = [(r_at(z_a), z_a), (r_at(z_b - h), z_b - h), (r_at(z_b) - w, z_b)]
        mesh = f'<mesh name="{name}_hull_mesh" vertex="{fv(revolution_vertices(rings, 64))}"/>'
        parts.assets, n = re.subn(rf'<mesh name="{name}_hull_mesh" [^>]*/>', mesh, parts.assets)
        assert n == 1, "cup hull mesh not found"
    gpat = rf'(<geom name="{name}_hull" [^>]*?)friction="[^"]*"'
    parts.worldbody, n = re.subn(gpat, rf'\1friction="{f(HULL_MU)} 0.01 0.001"', parts.worldbody)
    assert n == 1, "cup hull geom not found"


@register("a15_sippy_cup")
def build_sippy_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: lid_at [x, y] (the lid upright on its finger tips on the table), lid_yaw_deg, and any cup.build_cup
    dimension override."""
    params = dict(params or {})
    lid_at = params.pop("lid_at", None)
    lid_yaw = float(params.pop("lid_yaw_deg", 0.0))
    cp = {**CUP, **{k: v for k, v in params.items() if k in CUP}}
    g = geometry(cp)
    parts = build_cup(name, cp, ctx)
    _lead_in(name, parts, g)
    # the snap bead: tangent capsules on the cup's outer wall, inserted into the cup's body
    nb = 32
    snap = f'condim="4" friction="{f(PP_MU)} 0.005 0.0001" {PROP} {BITS_SNAP}'
    bead = []
    for k in range(nb):
        a0, a1 = 2 * math.pi * k / nb, 2 * math.pi * (k + 1) / nb
        p0 = (g["bead_rc"] * math.cos(a0), g["bead_rc"] * math.sin(a0), g["bead_z"])
        p1 = (g["bead_rc"] * math.cos(a1), g["bead_rc"] * math.sin(a1), g["bead_z"])
        bead.append(f'<geom name="{name}_bead{k}" type="capsule" size="{f(BEAD_R)}" fromto="{fv(p0)} {fv(p1)}" {snap} '
                    f'rgba="0.45 0.70 0.60 1" mass="0.00005"/>')
    i = parts.worldbody.rindex("</body>")
    parts.worldbody = parts.worldbody[:i] + "  " + "\n  ".join(bead) + "\n" + parts.worldbody[i:]
    lid = f"{name}_lid"
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    z = pos[2] if ctx.table_top_z is None else float(ctx.table_top_z)
    lp = np.array([float(lid_at[0]), float(lid_at[1]), z + 0.0005]) if lid_at else pos + np.array([0.12, 0.0, 0.0005])
    a = math.radians(lid_yaw)
    parts.worldbody += "\n" + _lid_xml(lid, lp, np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)]), g)
    parts.entities[lid] = [lid] + [f"{lid}_f{k}" for k in range(N_FINGERS)]
    parts.object_frames[lid] = lid
    c = parts.constants[name]
    c.update({"kind": "sippy_cup", "builder": "a15_sippy_cup", "lid": lid,
              "bead": {"rc": round(g["bead_rc"], 6), "r": BEAD_R, "z": round(g["bead_z"], 6)}})
    parts.constants[lid] = {"kind": "snap_lid", "entity": lid, "parent": name, "radius": round(g["cap_ro"], 6),
                            "height": round(g["ledge_z"] + LID_H - 0.0075 + SPOUT[2], 6), "mass": M_LID,
                            "snap": {"lid_z_on_cup": round(g["lid_z_on_cup"], 6), "ledge_z": round(g["ledge_z"], 6),
                                     "fbead_rc": round(g["fbead_rc"], 6), "interference_m": INTERFERENCE,
                                     "n_fingers": N_FINGERS, "finger_k": FINGER_K},
                            "spout_local": [0.0, round(0.55 * g["cap_ro"], 6)],
                            "fingers": [f"{lid}_f{k}" for k in range(N_FINGERS)]}
    parts.hooks = list(parts.hooks) + [LidLogHook(lid)]
    return parts
