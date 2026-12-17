"""`baby_bottle_set` (ADL-027 "Assemble a baby bottle"): a narrow-neck baby bottle with its collar
ring (silicone nipple pre-seated) started on the bottle's thread, and a free snap-on cap. The snap fit is pure contact
geometry with compliant skirt fingers; the thread is an object-internal joint pair (the drink_water bottle's engaged
thread, without its catch). No hook moves anything.

    - {name: bottle, type: baby_bottle_set, on_table: [x, y], params: {cap_at: [x, y], ring_phi0_deg: 360}}

Logged objects (frames z up): `<name>` (the bottle; frame = base centre), `<name>_ring` (frame = the nipple flange's
underside; at the seat it is the bottle's rim plane), `<name>_cap` (frame = the centre of the cap's open rim).
Entities: `<name>`, `<name>_ring` (ring + nipple), `<name>_cap` (cap + its 8 skirt fingers).
extra/<name>_ring_phi (rad: how far the ring is from tight, counter-clockwise seen from above; 0 = seated) and
extra/<name>_cap_finger_q (rad, + = spread) per logged frame (SnapLogHook; reads only these joints).

**Thread (object-internal joints, as bottle.py's engaged thread).** The ring hangs from the bottle on a follower body
with a hinge and a slide about / along the bottle axis, coupled by a joint equality slide = PITCH / (2 pi) * hinge, so
the ring can only move along the helix (right-hand: clockwise seen from above lowers it). The hinge's range [0,
PHI_TOTAL]: 0 is the seat (the nipple flange on the rim, a hard stop: "tight"), PHI_TOTAL is the thread start. Hinge
frictionloss = the running torque; armature 3e-4 kg m^2 (as bottle.py: conditioning of the helix row). The ring meets
no bottle geometry (body pair excluded, as bottle.py's engaged cap), so the hand turns it against the thread's own
friction only. ADAPTATION (tasks/baby_bottle/text.md): the ring starts "finger-loose" on the thread start, because
picking a free ring up and catching the thread needs a thread catch for a 47 mm closure, which the repo does not have
yet (the generic thread mechanism, thread.py, came later; a contact-only lug thread was tried and jammed, see
tasks/baby_bottle/source/feasibility.md). The ring cannot be unscrewed past the thread start.

**Snap fit (contact only, compliant skirt).** The cap's lower skirt is 8 fingers, each a body on a hinge at its top
(axis tangent to the rim) with a joint spring (stiffness FINGER_K, rest = straight) and an inward bead at its tip. The
ring has an outer bead (a ring of capsules) just below its top lip. Pressed down, the finger beads ride over the ring
bead (the fingers spread ~1.3 mm), pass it and spring back under it: the cap is retained by contact (the bead returns
under the ring bead) and sits on the ring's top lip on an inner ledge. Pulled off, the beads must spread the fingers
again. Snap bits: 64 (ring bead / skirt / lip, cap fingers / ledge); the hand meets all of them (bit 1).

Numbers (labelled; feasibility in tasks/baby_bottle/source/feasibility.md):
  bottle body diameter 58 mm, overall height ~0.20 m with ring and nipple: Dr. Brown's Options+ narrow 8 oz, 8 x 2.3 x
    2.3 in (ANB Baby and Shipt product listings; V-cit, retailer data);
  thread: 39 mm crest diameter, pitch 4.2 mm (6 threads per inch, the SPI 400-series closure pitch for 38-48 mm
    finishes: U, from memory), 1 turn from finger-loose to tight: estimate (no published baby-bottle collar drawing
    found); running torque RUN_TORQUE 0.02 N m: estimate (a loose collar spins under fingertip torque; no data);
  collar ring 47 mm outside, 20.5 mm tall; nipple 19 mm base, 11 mm teat, 27 mm above the ring: estimate (class of
    narrow-neck nipples); masses bottle 40 g, ring + nipple 12 g, cap 8 g: estimate;
  thread friction THREAD_MU 0.2: closure-thread static friction 0.17-0.19 on a 28 mm PP closure (Pisuchpen 2000, MSc
    thesis, Michigan State Univ.; V-cit via bottle.py NECK_V3); silicone flange on the PP rim FLANGE_MU 0.6: estimate;
  snap: finger spring FINGER_K chosen (no published baby-bottle cap snap force found); rig (standalone, body solver):
    a straight press snaps the cap at ~9 N (7-14 N with 1 mm offset / 22.5 deg yaw), pull-off ~5.4-7 N
    (tasks/baby_bottle/source/feasibility.md); finger armature FINGER_ARM keeps the
    explicit joint spring stable at dt 2 ms (omega <= ~300 rad/s: chosen numerics, adds inertia to the finger).
Contacts of these light parts are stiff (solref 0.004 1, as bottle.py's props) so fingertips do not sink into them.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, quat_to_mat

# ---- dimensions (m, kg) --------------------------------------------------------------------------------------------
BODY_R, BODY_H = 0.029, 0.125            # V-cit (58 mm diameter); height estimate (8 in overall with ring + nipple)
SHOULDER_H = 0.015                        # estimate: body -> neck taper
NECK_R, NECK_H = 0.0180, 0.018            # estimate: neck root radius, neck height (rim at BODY_H + SHOULDER_H + NECK_H)
RIDGE_RC, RIDGE_R = 0.0186, 0.0008        # estimate: ridge centre radius (crest 19.4 mm = 38.8 mm thread), half-height
PITCH = 0.0042                            # U: 6 threads per inch (SPI 400-series closures 38-48 mm)
THREAD_TURNS = 2.0                        # estimate: turns of ridge drawn on the neck (visual)
RIDGE_Z0 = 0.0050                         # estimate: ridge start (low end) above the neck root
SEG_PER_TURN = 24                         # chosen: capsule chords per turn (visual)
PHI_TOTAL_DEG = 360.0                     # estimate: one turn from finger-loose (thread start) to tight (a 400-series
                                          # finish carries one turn of thread: U)
RUN_TORQUE = 0.02                         # estimate: N m, the thread's running friction (hinge frictionloss)
THREAD_DAMPING = 0.002                    # as bottle.py: N m s/rad
THREAD_ARMATURE = 3.0e-4                  # as bottle.py: kg m^2 (numerical: conditions the helix equality row)
THREAD_SOLREF, HELIX_SOLIMP, LIMIT_SOLIMP = "0.004 1", "0.9999 0.9999 0.001", "0.99 0.999 0.001"   # as bottle.py
RING_RO, RING_RI = 0.0235, 0.0200         # estimate: collar ring skirt outer / inner radius
RING_SKIRT_LO = -0.016                    # estimate: skirt bottom below the flange underside (ring frame)
FLANGE_T, LIP_T = 0.0025, 0.0020          # estimate: nipple flange thickness, ring top lip thickness
HOLE_R = 0.0105                           # estimate: ring top hole / nipple base radius
NIPPLE = (0.0095, 0.0095, 0.0055, 0.0115)  # estimate: base radius, base height, teat radius, teat length (above base)
BEAD_RC, BEAD_R, BEAD_Z = 0.0235, 0.0010, -0.0020   # estimate: ring outer snap bead (capsule ring) centre radius, tube, z
CAP_RO, CAP_H, CAP_WALL = 0.0262, 0.044, 0.0012      # estimate: cap outer radius, height, wall thickness
N_FINGERS = 8                             # estimate: skirt segments of the snap fit
FBEAD_R, FBEAD_RC = 0.0008, 0.0240        # estimate: finger tip bead radius / centre radius (inner extent 23.2 mm)
FINGER_K = 0.054                          # chosen: N m/rad per finger (rig: straight snap ~9 N, pull-off ~5.5 N)
LEDGE_T = 0.0035                          # estimate: the cap's inner ledge (thick enough that a snap-through cannot
                                          # tunnel the 2 mm lip at dt 2 ms)
FINGER_ARM = 6.0e-7                       # chosen numerics: kg m^2 armature (omega = sqrt(k / I) ~ 300 rad/s)
FINGER_DAMP = 1.8e-4                      # chosen: N m s/rad (damping ratio ~0.5)
M_BOTTLE, M_RING, M_CAP = 0.040, 0.012, 0.008       # estimate
I_MIN = 2.0e-5                            # chosen numerics (as bottle.py cap_inertia_min): rotational inertia floor of the
                                          # 8-12 g ring and cap (~4x real) so jammed or clamped contacts converge under CG
THREAD_MU, FLANGE_MU, PP_MU = 0.2, 0.6, 0.3         # V-cit 0.17-0.19 (neck surface) / estimate / estimate (PP on PP)

PROP = 'solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
BITS_BODY = 'contype="1" conaffinity="1"'            # hands, table, other objects
BITS_THREAD = 'contype="32" conaffinity="32"'        # rim / flange (excluded while the ring is on its joints)
BITS_NECK = 'contype="1" conaffinity="1"'            # neck core: hands
BITS_SNAP = 'contype="65" conaffinity="65"'          # ring bead / lip, cap fingers / ledge: hands and snap
BITS_SKIRT = BITS_SNAP
RGBA_BOTTLE, RGBA_RING, RGBA_NIPPLE, RGBA_CAP = "0.86 0.92 1 0.55", "0.35 0.62 0.90 1", "0.93 0.80 0.55 0.9", "0.55 0.80 0.95 0.75"


def rim_z() -> float:
    return BODY_H + SHOULDER_H + NECK_H


def ridge_z(theta: np.ndarray | float) -> np.ndarray | float:
    """Bottle-frame height of the ridge centre line at helix parameter theta (rad, 0 = the ridge's low end)."""
    return BODY_H + SHOULDER_H + RIDGE_Z0 + PITCH * np.asarray(theta) / (2 * math.pi)


def thread_spec() -> dict:
    return {"pitch": PITCH, "phi_total_deg": PHI_TOTAL_DEG, "running_torque": RUN_TORQUE, "rim_z": round(rim_z(), 6),
            "seat_z": round(rim_z(), 6), "start_z": round(rim_z() + PITCH * PHI_TOTAL_DEG / 360.0, 6),
            "hinge": "ring_phi (0 = seated, + = counter-clockwise seen from above)",
            "hand": "right (clockwise seen from above tightens)"}


def _ring_of(name: str, n: int, r_in: float, r_out: float, z0: float, z1: float, attrs: str, rgba: str,
             mass: float | None = None) -> list[str]:
    """n boxes forming a ring (r_in..r_out, z0..z1) in the parent body's frame."""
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


def _bottle_geoms(name: str) -> list[str]:
    zb, zs, zr = BODY_H, BODY_H + SHOULDER_H, rim_z()
    fr = f'friction="{f(PP_MU)} 0.005 0.0001"'
    g = [f'<geom name="{name}_body" type="cylinder" size="{f(BODY_R)} {f(BODY_H / 2)}" pos="0 0 {f(BODY_H / 2)}" '
         f'condim="4" {fr} {PROP} {BITS_BODY} rgba="{RGBA_BOTTLE}" mass="{f(M_BOTTLE * 0.8)}"/>',
         f'<geom name="{name}_shoulder" type="cylinder" size="{f(0.5 * (BODY_R + NECK_R + 0.003))} {f(SHOULDER_H / 2)}" '
         f'pos="0 0 {f(zb + SHOULDER_H / 2)}" condim="4" {fr} {PROP} {BITS_BODY} rgba="{RGBA_BOTTLE}" '
         f'mass="{f(M_BOTTLE * 0.12)}"/>',
         f'<geom name="{name}_neck" type="cylinder" size="{f(NECK_R)} {f(NECK_H / 2 - 0.0005)}" '
         f'pos="0 0 {f(zs + NECK_H / 2 - 0.0005)}" condim="3" friction="{f(THREAD_MU)} 0.005 0.0001" {PROP} '
         f'{BITS_NECK} rgba="{RGBA_BOTTLE}" mass="{f(M_BOTTLE * 0.05)}"/>']
    # the rim: a thin annulus on top of the neck (what the nipple flange seats on)
    g += _ring_of(f"{name}_rim", 16, NECK_R - 0.004, NECK_R + 0.0003, zr - 0.001, zr,
                  f'condim="3" friction="{f(THREAD_MU)} 0.005 0.0001" {PROP} {BITS_THREAD}', RGBA_BOTTLE,
                  mass=M_BOTTLE * 0.01)
    # the helical ridge (visual: the thread itself is the joint pair; the ring meets no bottle geometry)
    n = int(round(THREAD_TURNS * SEG_PER_TURN))
    th = np.linspace(0.0, THREAD_TURNS * 2 * math.pi, n + 1)
    pts = np.stack([RIDGE_RC * np.cos(th), RIDGE_RC * np.sin(th), ridge_z(th)], axis=1)
    for k in range(n):
        g.append(f'<geom name="{name}_ridge{k}" type="capsule" size="{f(RIDGE_R)}" fromto="{fv(pts[k])} {fv(pts[k + 1])}" '
                 f'contype="0" conaffinity="0" rgba="{RGBA_BOTTLE}" mass="0"/>')
    return g


def _ring_geoms(ring: str) -> list[str]:
    fr = f'friction="{f(PP_MU)} 0.005 0.0001"'
    snap = f'condim="4" {fr} {PROP} {BITS_SNAP}'
    g = _ring_of(f"{ring}_skirt", 16, RING_RI, RING_RO, RING_SKIRT_LO, FLANGE_T, f'condim="4" {fr} {PROP} {BITS_SKIRT}',
                 RGBA_RING, mass=M_RING * 0.45)
    g += _ring_of(f"{ring}_lip", 16, HOLE_R, RING_RO, FLANGE_T, FLANGE_T + LIP_T, snap, RGBA_RING, mass=M_RING * 0.2)
    # the nipple's flange (silicone), clamped between the lip and the bottle rim
    g += _ring_of(f"{ring}_flange", 12, HOLE_R - 0.001, RING_RI - 0.0003, 0.0, FLANGE_T,
                  f'condim="3" friction="{f(FLANGE_MU)} 0.005 0.0001" {PROP} {BITS_THREAD}', RGBA_NIPPLE,
                  mass=M_RING * 0.08)
    # the snap bead: a ring of tangent capsules on the skirt's outside
    nb = 24
    for k in range(nb):
        a0, a1 = 2 * math.pi * k / nb, 2 * math.pi * (k + 1) / nb
        p0 = (BEAD_RC * math.cos(a0), BEAD_RC * math.sin(a0), BEAD_Z)
        p1 = (BEAD_RC * math.cos(a1), BEAD_RC * math.sin(a1), BEAD_Z)
        g.append(f'<geom name="{ring}_bead{k}" type="capsule" size="{f(BEAD_R)}" fromto="{fv(p0)} {fv(p1)}" {snap} '
                 f'rgba="{RGBA_RING}" mass="{f(M_RING * 0.05 / nb)}"/>')
    # the nipple (pre-seated, rigid stand-in for the silicone teat)
    zt = FLANGE_T + LIP_T
    rb, hb, rt, lt = NIPPLE
    nip = f'condim="4" friction="{f(FLANGE_MU)} 0.005 0.0001" {PROP} {BITS_SNAP}'
    g += [f'<geom name="{ring}_nipple_base" type="cylinder" size="{f(rb)} {f(hb / 2)}" pos="0 0 {f(zt + hb / 2)}" {nip} '
          f'rgba="{RGBA_NIPPLE}" mass="{f(M_RING * 0.15)}"/>',
          f'<geom name="{ring}_nipple_teat" type="capsule" size="{f(rt)} {f(lt / 2)}" pos="0 0 {f(zt + hb + lt / 2)}" {nip} '
          f'rgba="{RGBA_NIPPLE}" mass="{f(M_RING * 0.05)}"/>']
    return g


def nipple_top() -> float:
    rb, hb, rt, lt = NIPPLE
    return FLANGE_T + LIP_T + hb + lt + rt


def snap_spec() -> dict:
    """Cap geometry relative to the ring when snapped: the ledge sits on the lip top; the finger beads under the bead."""
    lip_top = FLANGE_T + LIP_T
    dz_contact = math.sqrt((BEAD_R + FBEAD_R) ** 2 - (FBEAD_RC - BEAD_RC) ** 2)
    fbead_z_ring = BEAD_Z - dz_contact - 0.0002            # finger bead centre below the ring bead when snapped
    cap_origin_ring = fbead_z_ring - FBEAD_R                # the cap frame (rim) in the ring frame
    ledge_z = lip_top - cap_origin_ring                     # cap-frame height of the ledge's underside
    return {"lip_top": lip_top, "fbead_z": FBEAD_R, "cap_z_in_ring": round(cap_origin_ring, 6),
            "ledge_z": round(ledge_z, 6), "finger_len": round(ledge_z, 6), "interference_m": round(BEAD_RC + BEAD_R - (FBEAD_RC - FBEAD_R), 6),
            "n_fingers": N_FINGERS, "finger_k": FINGER_K}


def _cap_xml(cap: str, pos: np.ndarray, quat: np.ndarray) -> str:
    s = snap_spec()
    zl, H = s["ledge_z"], CAP_H
    assert H - zl > nipple_top() - s["lip_top"] + 0.003, "cap too short for the nipple"
    fr = f'friction="{f(PP_MU)} 0.005 0.0001"'
    snap = f'condim="4" {fr} {PROP} {BITS_SNAP}'
    body = f'condim="4" {fr} {PROP} {BITS_BODY}'
    m_fixed = M_CAP * 0.7
    g = _ring_of(f"{cap}_wall", 16, CAP_RO - CAP_WALL, CAP_RO, zl, H - CAP_WALL, body, RGBA_CAP, mass=m_fixed * 0.55)
    g.append(f'<geom name="{cap}_top" type="cylinder" size="{f(CAP_RO)} {f(CAP_WALL / 2)}" pos="0 0 {f(H - CAP_WALL / 2)}" '
             f'{body} rgba="{RGBA_CAP}" mass="{f(m_fixed * 0.3)}"/>')
    # inner ledge that rests on the ring's top lip
    g += _ring_of(f"{cap}_ledge", 16, RING_RI - 0.001, CAP_RO - CAP_WALL + 0.0002, zl, zl + LEDGE_T, snap, RGBA_CAP,
                  mass=m_fixed * 0.15)
    I_c = tuple(max(v, I_MIN) for v in (M_CAP * 0.7 * (CAP_RO ** 2 / 2 + CAP_H ** 2 / 12),) * 2 + (M_CAP * 0.7 * CAP_RO ** 2,))
    xml = [f'<body name="{cap}" pos="{fv(pos)}" quat="{fv(quat)}">', f'  <freejoint name="{cap}_free"/>',
           f'  <inertial pos="0 0 {f(0.6 * H)}" mass="{f(m_fixed)}" diaginertia="{fv(I_c)}"/>'] + \
          ["  " + x for x in g]
    m_f = M_CAP * 0.3 / N_FINGERS
    rmid = CAP_RO - CAP_WALL / 2
    half_w = rmid * math.tan(math.pi / N_FINGERS) * 0.92
    for k in range(N_FINGERS):
        a = 2 * math.pi * (k + 0.5) / N_FINGERS
        c, sn = math.cos(a), math.sin(a)
        q = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))
        fb = f"{cap}_f{k}"
        # finger frame: at the hinge (top of the finger, on the wall's mid radius), x radial out, y tangent, z up
        xml += [f'  <body name="{fb}" pos="{fv((rmid * c, rmid * sn, zl))}" quat="{fv(q)}">',
                f'    <joint name="{fb}_hinge" type="hinge" axis="0 -1 0" stiffness="{f(FINGER_K)}" springref="0" '
                f'armature="{FINGER_ARM:.3g}" damping="{FINGER_DAMP:.3g}" limited="true" range="-0.05 0.45"/>',
                f'    <geom name="{fb}_wall" type="box" size="{f(CAP_WALL / 2)} {f(half_w)} {f(zl / 2)}" pos="0 0 {f(-zl / 2)}" '
                f'{snap} rgba="{RGBA_CAP}" mass="{f(m_f * 0.8)}"/>',
                f'    <geom name="{fb}_bead" type="capsule" size="{f(FBEAD_R)} {f(half_w * 0.9)}" '
                f'pos="{f(FBEAD_RC - rmid)} 0 {f(-zl + FBEAD_R)}" quat="0.70711 0.70711 0 0" {snap} rgba="{RGBA_CAP}" '
                f'mass="{f(m_f * 0.2)}"/>',
                '  </body>']
    xml.append('</body>')
    return "\n".join(xml)


class SnapLogHook(Hook):
    """Logs the ring's thread angle (extra/<bottle>_ring_phi, rad, 0 = seated) and the cap fingers' spread
    (extra/<cap>_finger_q, rad, + = outward) once per logged frame. Reads only these joints; acts on nothing."""

    def __init__(self, name: str, cap: str):
        self.name, self.cap = name, cap
        self.adr: list[int] = []
        self.hinge = -1

    def bind(self, model, data) -> None:
        import mujoco
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        self.adr = [int(model.jnt_qposadr[jid(f"{self.cap}_f{k}_hinge")]) for k in range(N_FINGERS)]
        self.hinge = int(model.jnt_qposadr[jid(f"{self.name}_ring_hinge")])

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.name}_ring_phi": float(data.qpos[self.hinge]),
                f"{self.cap}_finger_q": np.array([float(data.qpos[a]) for a in self.adr])}


def _local_xy(ctx: BuildContext, pos: np.ndarray, xy) -> np.ndarray:
    z = pos[2] if ctx.table_top_z is None else float(ctx.table_top_z)
    return np.array([float(xy[0]), float(xy[1]), z])


@register("baby_bottle_set")
def build_baby_bottle_set(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    """Params: cap_at [x, y] (cap upright on its rim on the table), cap_yaw_deg, ring_phi0_deg (the ring's start on the
    thread: PHI_TOTAL_DEG = finger-loose at the thread start (default), 0 = tight)."""
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, dtype=float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, dtype=float)
    ring, cap = f"{name}_ring", f"{name}_cap"
    I_b = (M_BOTTLE * (3 * BODY_R ** 2 + 0.16 ** 2) / 12,) * 2 + (M_BOTTLE * BODY_R ** 2 / 2,)
    bottle_xml = "\n".join([f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}">', f'  <freejoint name="{name}_free"/>',
                            f'  <inertial pos="0 0 0.07" mass="{f(M_BOTTLE)}" diaginertia="{fv(I_b)}"/>']
                           + ["  " + x for x in _bottle_geoms(name)] + ['</body>'])
    # the ring on its thread: follower at the seat on hinge + slide (helix equality), the ring body under it
    phi_total = math.radians(PHI_TOTAL_DEG)
    phi0 = math.radians(float(params.get("ring_phi0_deg", PHI_TOTAL_DEG)))
    I_r = tuple(max(v, I_MIN) for v in (M_RING * (RING_RO ** 2 / 2 + 0.03 ** 2 / 12),) * 2 + (M_RING * RING_RO ** 2,))
    fol, hinge, slide = f"{name}_ring_follower", f"{name}_ring_hinge", f"{name}_ring_slide"
    ring_xml = "\n".join(
        [f'  <body name="{fol}" pos="0 0 {f(rim_z())}">',
         '    <inertial pos="0 0 0" mass="0.0001" diaginertia="1e-9 1e-9 1e-9"/>',
         f'    <joint name="{hinge}" type="hinge" axis="0 0 1" limited="true" range="0 {f(phi_total)}" '
         f'armature="{THREAD_ARMATURE:g}" damping="{f(THREAD_DAMPING)}" frictionloss="{f(RUN_TORQUE)}" '
         f'solreflimit="{THREAD_SOLREF}" solimplimit="{LIMIT_SOLIMP}" solreffriction="{THREAD_SOLREF}" '
         f'solimpfriction="0.99 0.999 0.001"/>',
         f'    <joint name="{slide}" type="slide" axis="0 0 1" armature="0.5"/>',
         f'    <body name="{ring}">',
         f'      <inertial pos="0 0 0" mass="{f(M_RING)}" diaginertia="{fv(I_r)}"/>']
        + ["      " + x for x in _ring_geoms(ring)] + ['    </body>', '  </body>'])
    bottle_xml = bottle_xml[:-len('</body>')] + ring_xml + "\n</body>"
    cap_pos = _local_xy(ctx, pos, params.get("cap_at", [pos[0] + 0.10, pos[1]])) + [0, 0, 0.0005]
    a = math.radians(float(params.get("cap_yaw_deg", 0.0)))
    cap_xml = _cap_xml(cap, cap_pos, np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)]))
    s = snap_spec()
    constants = {
        name: {"kind": "baby_bottle", "entity": name, "up_axis": [0, 0, 1],
               "radius": BODY_R, "height": round(rim_z(), 6), "mass": M_BOTTLE, "ring": ring, "cap": cap,
               "thread": thread_spec()},
        ring: {"kind": "collar_ring", "entity": ring, "parent": name, "radius": RING_RO, "skirt_lo": RING_SKIRT_LO,
               "mass": M_RING, "nipple_top": round(nipple_top(), 6), "bead": {"rc": BEAD_RC, "r": BEAD_R, "z": BEAD_Z}},
        cap: {"kind": "snap_cap", "entity": cap, "parent": name, "radius": CAP_RO, "height": CAP_H, "mass": M_CAP,
              "snap": s, "fingers": [f"{cap}_f{k}" for k in range(N_FINGERS)]},
    }
    return ObjectParts(
        name=name, worldbody="\n".join([bottle_xml, cap_xml]),
        contact=f'<exclude body1="{name}" body2="{ring}"/>',
        equality=(f'<joint name="{name}_ring_helix" joint1="{slide}" joint2="{hinge}" '
                  f'polycoef="0 {f(PITCH / (2 * math.pi))} 0 0 0" solref="{THREAD_SOLREF}" solimp="{HELIX_SOLIMP}"/>'),
        init_qpos={hinge: [phi0], slide: [PITCH * phi0 / (2 * math.pi)]},
        entities={name: [name], ring: [ring], cap: [cap] + [f"{cap}_f{k}" for k in range(N_FINGERS)]},
        object_frames={name: name, ring: ring, cap: cap},
        constants=constants, hooks=[SnapLogHook(name, cap)])
