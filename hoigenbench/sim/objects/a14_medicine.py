"""Medicine objects for ADL-059 (liquid medicine) and ADL-014 (pill organizer).

`a14_cr_bottle`: a medicine bottle with a CHILD-RESISTANT PUSH-AND-TURN cap. It is drink_water's `threaded_bottle`
(bottle.py: the hollow bottle, its granular fill and the cap thread, neck v3, smooth walls) with an
OUTER SHELL added to its cap, the way a real push-and-turn closure is made (an inner threaded cap inside a freely
spinning outer cap; lugs under the outer cap's top meet lugs on the inner cap only when the outer cap is pushed down
against a spring). Rule (2026-11-14): MJCF-native passive joint elements inside one object
plus torque passed only by contact between the object's own lugs are ordinary object physics, not a new mechanism.
  * The shell is a child body of the inner cap on a SLIDE joint along the cap axis (a native passive spring: stiffness +
    springref give a preload against the joint's upper limit) and a HINGE about the axis (free spin, a little dry
    friction). Nothing here writes state or applies a force: no hook acts, the only hook LOGS the two joint values.
  * Six lugs stand on the inner cap's top and six hang under the shell's top, 30 deg apart. At rest the shell's lugs
    sit LUG_GAP above the inner lugs, so turning the shell spins it on the inner cap and the cap does not turn (the
    child-resistant function). Pushed down by >= LUG_GAP (spring force at that point: SPRING_PRELOAD + k LUG_GAP) the
    lugs overlap and a turn of the shell drives the inner cap through lug-lug CONTACT (explicit <pair>s: MuJoCo filters
    parent-child contacts, so only these pairs exist between the two).
  * The inner cap rides threaded_bottle's thread unchanged (unscrew, catch, seat; the same principles as P's thread.py,
    which generalised it). thread_coast_stop stays off: that option counts only the cap's own colliders as drivers and
    would stop the cap while the shell's lugs drive it.
  * Closing: a real push-and-turn cap ratchets shut when turned clockwise without the push; this stand-in's square lugs
    engage only when pushed in both directions, so closing also needs the push (written as an adaptation in the tasks).
    Opt-in `cw_ratchet: True` (2026-12-14; pill_organizer v4): a stand-in ratchet (RAT_*
    below) makes a plain CW turn drive the inner cap; default off = the model above, byte-identical scene XML.
  * Collision bits (bottle.py table): the shell's skin collider is contype 0 / conaffinity 1|8 (hands, pads, table,
    furniture, cups), never the bottle (4) or the water (2); the lugs are 0 / 0 and meet only each other through the
    pairs. The shell covers the inner cap and its engaged colliders, so the hand meets only the shell.
  Logged: extra/<cap>_push (m, the shell's depression, + = pushed) and extra/<cap>_shell_spin (rad, the shell's spin on
  the inner cap). The rubric re-derives the push from the hand's contact forces too.
  Constants: objects.<cap>.cr = {lug_gap, travel, preload_N, stiffness_N_per_m, engage_N, ...} + the shell's radius.

`a14_dosing_cup`: drink_water's `cup` builder at dosing-cup size (thin PP, 30 mL class) with a visible dose line (a
visual ring, no collider) at the height that holds `line_ml`; constants objects.<name>.line_ml / line_z.

Sources and labels (every number):
  SHELL_R_OUT 0.0167 m      estimate: 33.4 mm outer diameter, the class of a 28 mm push-and-turn closure (28 mm finish,
                            the inner cap 30.4 mm here; real CR closures for 28 mm necks are ~33-35 mm across, U)
  LUG_GAP 0.0010 m          estimate: free axial play before the lugs meet (real push-and-turn closures move ~2-3 mm, U)
  TRAVEL 0.0025 m           estimate: total push stroke (as above)
  SPRING_PRELOAD 8.0 N      estimate: no measured push force for push-and-turn closures was found; chosen well above
                            the cap's weight and a brushing touch (< 2 N), below a comfortable adult thumb / palm push
                            (index-finger push strength ~50 N, Di Domizio & Keir 2010 via scratchpad torque2015, V-cit)
  SPRING_K 1333 N/m         estimate: 8 N -> 11.3 N over the 2.5 mm stroke (engagement starts at 9.3 N)
  SHELL_MASS 0.003 kg       estimate: a PP outer cap (the inner cap is threaded_bottle's 3 g)
  SHELL_I_MIN 1e-5 kg m^2   numerical aid (= threaded_bottle's cap inertia floor and thread.py INERTIA_MIN)
  SPIN_FRICTION 0.002 N m   estimate: the outer cap's free spin on the inner cap (PP on PP, light; real caps click)
  LUG_MU 0.3                estimate: PP on PP
  DOSING CUP: inner r 17.2 -> 18.5 mm, 28 mm deep (28 mL), 1 mm wall, 6 g: estimates (catalog dosing_cup band 32-38 mm
                            across, 30 mm tall; a 30 mL OTC dosing cup)
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, REGISTRY, register
from ._geom import f, fv, profile_volume

SHELL_R_OUT = 0.0167          # estimate (see the module docstring)
SHELL_WALL_CLEAR = 0.0005     # estimate: radial clearance shell-to-inner cap (visual only: parent-child never collide)
LUG_GAP = 0.0010              # estimate
TRAVEL = 0.0025               # estimate (the lugs then overlap 1.5 mm and stop 0.5 mm above the inner cap)
SPRING_PRELOAD = 8.0          # estimate
SPRING_K = 1333.0             # estimate
SHELL_MASS = 0.003            # estimate
SHELL_I_MIN = 1.0e-5          # numerical aid (= thread.py INERTIA_MIN, threaded_bottle cap_inertia_min)
SPIN_FRICTION = 0.002         # estimate
SPIN_DAMPING = 2.0e-5         # numerical aid (N m s/rad)
SLIDE_DAMPING = 0.5           # numerical aid (N s/m)
SLIDE_ARMATURE = 0.05         # numerical aid (kg): stiffens the stroke limit (a 3 g slide overshot a 4 ms limit by 1.3 mm at 14 N)
SPIN_ARMATURE = 1.0e-4        # numerical aid (kg m^2): keeps the lug contacts stiff (cf. the thread follower 3e-4)
LUG_MU = 0.3                  # estimate
N_LUG = 6
LUG_R_IN, LUG_R_OUT = 0.006, 0.013   # estimate: lugs span this radial band on the 15.2 mm inner cap
LUG_HALF_W = 0.0015           # estimate: tangential half-width (9 deg at the lug's mid radius)
LUG_H = 0.002                 # estimate: lug height (both sets)
SHELL_TOP_T = 0.0015          # estimate: shell top thickness
SHELL_BELOW = 0.0010          # estimate: the shell's skirt ends 1 mm below the inner cap's underside
LIMIT_SOLREF = "0.004 1"      # as threaded_bottle's thread limits
PAIR_ATTR = (f'condim="3" friction="{LUG_MU} {LUG_MU} 0.005 0.0001 0.0001" solref="0.004 1" '
             f'solimp="0.95 0.99 0.001"')
SHELL_BITS = 'contype="0" conaffinity="9"'

# 2026-12-14 (opt-in param `cw_ratchet: True`; default False = the model above, unchanged): a CW RATCHET at rest, as a
# real push-and-turn closure has (it tightens by a plain clockwise turn; it opens only pushed). Flexible pawls stand up from
# the shell's skirt (spring-loaded hinges about the radial axis, the moulded fingers of a real outer cap) and meet stop-faced
# teeth on the inner cap's lower skirt (explicit <pair>s only, like the lugs). Turned CW the tooth pushes the pawl into its
# hinge stop: the shell drives the inner cap. Turned CCW the tooth swings the pawl over (ride-over torque ~ 0.005 N m
# << the thread's running 0.06 / breakaway 0.12 N m): the shell free-spins, the inner cap does not turn (child-resistant).
# Pushed down by > RAT_OVERLAP the pawls drop below the teeth: pushed turns act through the lugs only (both senses), as before.
RAT_N_PAWL = 3                # estimate: three moulded fingers, 120 deg apart
RAT_N_TOOTH = 12              # estimate: 30 deg pitch (real CR caps: 8-24 ratchet ramps, U)
RAT_R = 0.0148                # estimate: radial centre of pawls and teeth (in the skirt, outside the 13.7 mm thread crest)
RAT_HR = 0.0006               # estimate: radial half-size of pawls and teeth
RAT_PAWL_L = 0.0030           # estimate: pawl length above its hinge
RAT_PAWL_HT = 0.0004          # estimate: pawl tangential half-thickness
RAT_HINGE_Z = -0.0005         # estimate: pawl hinge height in the cap frame (inside the shell's skirt bottom, -1 mm)
RAT_OVERLAP = 0.0007          # estimate: pawl tip over the teeth at rest (< LUG_GAP: pushed 0.7 mm the ratchet is out)
RAT_TOOTH_H = 0.0022          # estimate: tooth height
RAT_TOOTH_HW = 0.0008         # estimate: tooth tangential half-width (6 deg)
RAT_SWING = 1.05              # estimate: pawl swing range (rad, 60 deg; ride-over needs ~40 deg)
RAT_K = 2.0e-4                # estimate: pawl spring (N m / rad): a light click, tip force ~0.1 N
RAT_PRE = 0.25                # estimate: spring preload angle (rad) against the hinge stop
RAT_MASS = 1.0e-5             # numerical (a PP finger is ~0.1 g): taken OUT of the shell's mass so the cap weighs the same
                              # as without the ratchet (+0.6 g perturbed the settled start); the armature carries the dynamics
RAT_ARMATURE = 2.0e-7         # numerical aid (kg m^2): pawl natural frequency ~30 rad/s at 2 ms
RAT_DAMPING = 2.0e-6          # numerical aid (N m s/rad)
RAT_MU = 0.2                  # estimate: PP on PP, lubricated moulding
RAT_PAIR = (f'condim="3" friction="{RAT_MU} {RAT_MU} 0.005 0.0001 0.0001" solref="0.004 1" solimp="0.95 0.99 0.001"')


def _ratchet_xml(cap: str) -> tuple[str, str, list[tuple[str, str]], list[str]]:
    """(inner-cap teeth XML, shell pawl bodies XML, teeth (name, geom attrs), pawl geom names)."""
    z_tip = RAT_HINGE_Z + RAT_PAWL_L
    zt0 = z_tip - RAT_OVERLAP
    teeth, pawls_xml, pawl_names = [], "", []
    for k in range(RAT_N_TOOTH):
        a = 2 * math.pi * (k + 0.5) / RAT_N_TOOTH
        teeth.append((f"{cap}_rtooth_{k}", f'type="box" size="{f(RAT_HR)} {f(RAT_TOOTH_HW)} {f(RAT_TOOTH_H / 2)}" '
                                            f'pos="{fv((RAT_R * math.cos(a), RAT_R * math.sin(a), zt0 + RAT_TOOTH_H / 2))}" '
                                            f'euler="0 0 {f(a)}"'))
    I = RAT_MASS * RAT_PAWL_L ** 2 / 3
    for k in range(RAT_N_PAWL):
        a = 2 * math.pi * k / RAT_N_PAWL
        n = f"{cap}_rpawl_{k}"
        pawl_names.append(n)
        # local x = radial (hinge axis), y = CCW tangent, z = up; +theta swings the tip toward -y (CW): ride-over when the
        # shell turns CCW over the teeth; the stop at theta = 0 takes the CW drive; springref < 0 preloads it there
        pawls_xml += (f'<body name="{n}_b" pos="{fv((RAT_R * math.cos(a), RAT_R * math.sin(a), RAT_HINGE_Z))}" euler="0 0 {f(a)}">'
                      f'<inertial pos="0 0 {f(RAT_PAWL_L / 2)}" mass="{f(RAT_MASS)}" diaginertia="{fv((I, I, I / 10))}"/>'
                      f'<joint name="{n}_hinge" type="hinge" axis="1 0 0" limited="true" range="0 {f(RAT_SWING)}" '
                      f'stiffness="{f(RAT_K)}" springref="{f(-RAT_PRE)}" damping="{f(RAT_DAMPING)}" '
                      f'armature="{f(RAT_ARMATURE)}" solreflimit="{LIMIT_SOLREF}" solimplimit="0.99 0.999 0.001"/>'
                      f'<geom name="{n}" type="box" size="{f(RAT_HR)} {f(RAT_PAWL_HT)} {f(RAT_PAWL_L / 2)}" '
                      f'pos="0 0 {f(RAT_PAWL_L / 2)}" contype="0" conaffinity="0" group="1" mass="0" rgba="0.2 0.4 0.85 1"/>'
                      f'</body>')
    teeth_xml = "".join(f'<geom name="{n}" {g} contype="0" conaffinity="0" group="1" mass="0" rgba="0.2 0.4 0.85 1"/>'
                        for n, g in teeth)
    return teeth_xml, pawls_xml, teeth, pawl_names


CR_DEFAULTS: dict[str, Any] = {
    # a 120 mL-class liquid-medicine bottle (body 48 mm across like the catalog's push-down-and-turn vial, 80 mm tall)
    "body_radius": 0.024, "body_height": 0.080, "shoulder_height": 0.020,
    "bottle_mass": 0.03, "real_bottle_mass": 0.015,      # estimates: a ~15 g PET bottle; the shell carries 15 g extra
    "fill_count": 150, "neck_version": 3, "smooth_walls": True, "thread_coast_stop": False,
    "cap_name": "cap", "fill_name": "medicine",
    "rgba_bottle": (0.62, 0.36, 0.12, 0.35),             # amber PET, translucent so the fill shows
    "rgba_cap": (0.95, 0.95, 0.95, 1.0),
}


class CRLogHook(Hook):
    """Logs the outer shell's slide (depression, + = pushed) and spin; applies nothing."""

    def __init__(self, cap: str):
        self.cap = cap

    def bind(self, model, data) -> None:
        import mujoco
        j = lambda n: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
        self.a_slide, self.a_spin = j(f"{self.cap}_shell_slide"), j(f"{self.cap}_shell_spin")

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.cap}_push": float(-data.qpos[self.a_slide]),
                f"{self.cap}_shell_spin": float(data.qpos[self.a_spin])}


def _lug_boxes(prefix: str, z_mid: float, phase: float) -> list[tuple[str, str]]:
    rm, hl = 0.5 * (LUG_R_IN + LUG_R_OUT), 0.5 * (LUG_R_OUT - LUG_R_IN)
    out = []
    for k in range(N_LUG):
        a = phase + 2 * math.pi * k / N_LUG
        out.append((f"{prefix}_{k}", f'type="box" size="{f(hl)} {f(LUG_HALF_W)} {f(LUG_H / 2)}" '
                                     f'pos="{fv((rm * math.cos(a), rm * math.sin(a), z_mid))}" euler="0 0 {f(a)}"'))
    return out


@register("a14_cr_bottle")
def build_cr_bottle(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    from .bottle import bottle_dims
    params = dict(params or {})
    ratchet = bool(params.pop("cw_ratchet", False))      # opt-in (RAT_* above); not in CR_DEFAULTS: off = unchanged
    p = {**CR_DEFAULTS, **params}
    parts = REGISTRY["threaded_bottle"](name, p, ctx)
    d = bottle_dims(p)
    cap = p["cap_name"]
    cap_h, R_cap = float(d["cap_h"]), float(d["R_cap"])
    if SHELL_R_OUT < R_cap + SHELL_WALL_CLEAR + 0.0008:
        raise ValueError("a14_cr_bottle: shell radius too small for the inner cap")
    # inner lugs on the cap's top; the shell's lugs hang LUG_GAP above them at rest, 30 deg out of phase
    z_in = cap_h + LUG_H / 2
    z_sh_lug = cap_h + LUG_H + LUG_GAP + LUG_H / 2
    z_top0 = cap_h + 2 * LUG_H + LUG_GAP                      # underside of the shell's top
    z_top1 = z_top0 + SHELL_TOP_T
    inner = _lug_boxes(f"{cap}_crlug", z_in, 0.0)
    shell_l = _lug_boxes(f"{cap}_shlug", z_sh_lug, math.pi / N_LUG)
    rgba_lug = 'rgba="0.85 0.2 0.2 1"'
    inner_xml = "".join(f'<geom name="{n}" {g} contype="0" conaffinity="0" group="1" mass="0" {rgba_lug}/>'
                        for n, g in inner)
    zb = -SHELL_BELOW
    skin = (f'<geom name="{cap}_shell_skin" type="cylinder" size="{f(SHELL_R_OUT)} {f((z_top1 - zb) / 2)}" '
            f'pos="0 0 {f((z_top1 + zb) / 2)}" condim="4" friction="1 0.01 0.001" solref="0.004 1" '
            f'solimp="0.95 0.99 0.001" solmix="10" {SHELL_BITS} group="0" mass="0" '
            f'rgba="{fv(p["rgba_cap"][:3])} 0.55"/>')
    lugs_xml = "".join(f'<geom name="{n}" {g} contype="0" conaffinity="0" group="1" mass="0" {rgba_lug}/>'
                       for n, g in shell_l)
    rat_teeth, rat_pawls, rat_t, rat_p = _ratchet_xml(cap) if ratchet else ("", "", [], [])
    m_sh = SHELL_MASS - (RAT_N_PAWL * RAT_MASS if ratchet else 0.0)
    I_z = m_sh * SHELL_R_OUT ** 2 / 2
    I_x = m_sh * (SHELL_R_OUT ** 2 / 4 + (z_top1 - zb) ** 2 / 12)
    I = tuple(max(v, SHELL_I_MIN) for v in (I_x, I_x, I_z))
    springref = SPRING_PRELOAD / SPRING_K                      # the spring's rest length lies above the upper limit
    shell = (f'<body name="{cap}_shell" pos="0 0 0">'
             f'<inertial pos="0 0 {f(0.5 * (z_top1 + zb))}" mass="{f(m_sh)}" diaginertia="{fv(I)}"/>'
             f'<joint name="{cap}_shell_slide" type="slide" axis="0 0 1" limited="true" range="{f(-TRAVEL)} 0" '
             f'stiffness="{f(SPRING_K)}" springref="{f(springref)}" damping="{f(SLIDE_DAMPING)}" '
             f'armature="{f(SLIDE_ARMATURE)}" solreflimit="{LIMIT_SOLREF}" solimplimit="0.99 0.999 0.001"/>'
             f'<joint name="{cap}_shell_spin" type="hinge" axis="0 0 1" damping="{f(SPIN_DAMPING)}" '
             f'frictionloss="{f(SPIN_FRICTION)}" armature="{f(SPIN_ARMATURE)}"/>'
             + skin + lugs_xml + rat_pawls + '</body>')
    # insert the inner lugs and the shell into the cap body, right after its <inertial .../>
    wb = parts.worldbody
    m = re.search(rf'<body name="{re.escape(cap)}" [^>]*>\s*<freejoint[^>]*/>\s*<inertial[^>]*/>', wb)
    if m is None:
        raise RuntimeError("a14_cr_bottle: cap body not found in threaded_bottle's XML")
    parts.worldbody = wb[:m.end()] + inner_xml + rat_teeth + shell + wb[m.end():]
    pairs = "".join(f'<pair geom1="{a}" geom2="{b}" {PAIR_ATTR}/>' for a, _ in shell_l for b, _ in inner)
    pairs += "".join(f'<pair geom1="{a}" geom2="{b}" {RAT_PAIR}/>' for a in rat_p for b, _ in rat_t)
    parts.contact = parts.contact + "\n" + pairs
    parts.entities[cap] = list(parts.entities.get(cap, [cap])) + [f"{cap}_shell"]
    engage_N = SPRING_PRELOAD + SPRING_K * LUG_GAP
    parts.constants[cap]["cr"] = {
        "kind": "push_and_turn", "shell_body": f"{cap}_shell", "shell_radius": SHELL_R_OUT,
        "shell_top_z": round(z_top1, 6), "lug_gap": LUG_GAP, "travel": TRAVEL, "preload_N": SPRING_PRELOAD,
        "stiffness_N_per_m": SPRING_K, "engage_N": round(engage_N, 3), "full_N": round(SPRING_PRELOAD + SPRING_K * TRAVEL, 3),
        "n_lugs": N_LUG, "lug_mu": LUG_MU, "spin_friction_Nm": SPIN_FRICTION,
        "closing": "cw ratchet at rest, push to open" if ratchet else "push needed both ways",
        "extra": [f"{cap}_push", f"{cap}_shell_spin"],
        "note": "outer shell on a native spring slide + free spin hinge; torque only through lug contact pairs"}
    if ratchet:
        parts.constants[cap]["cr"]["ratchet"] = {"n_pawl": RAT_N_PAWL, "n_tooth": RAT_N_TOOTH, "overlap": RAT_OVERLAP,
                                                 "pawl_k": RAT_K, "mu": RAT_MU}
    parts.constants[cap]["R_grip"] = SHELL_R_OUT
    parts.constants[cap]["height_with_shell"] = round(z_top1 - zb, 6)
    parts.hooks = list(parts.hooks) + [CRLogHook(cap)]
    return parts


DOSING_DEFAULTS: dict[str, Any] = {"inner_radius_bottom": 0.0172, "inner_radius_top": 0.0185, "inner_height": 0.028,
                                   "wall": 0.0010, "floor": 0.003, "mass": 0.006, "smooth_walls": True,
                                   "rgba": (0.92, 0.95, 1.0, 0.35), "line_ml": 10.0}


@register("a14_dosing_cup")
def build_dosing_cup(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    from .cup import cup_dims
    p = {**DOSING_DEFAULTS, **(params or {})}
    line_ml = float(p.pop("line_ml"))
    parts = REGISTRY["cup"](name, p, ctx)
    d = cup_dims(p)
    prof = d["interior_profile"]
    z0, z1 = prof[0][0], prof[-1][0]
    lo, hi = z0, z1
    for _ in range(60):                                        # the height that holds line_ml
        mid = 0.5 * (lo + hi)
        if profile_volume(prof, z_top=mid) * 1e6 < line_ml:
            lo = mid
        else:
            hi = mid
    z_line = 0.5 * (lo + hi)
    r_line = d["rb"] + (d["rt"] - d["rb"]) * (z_line - z0) / (z1 - z0) + d["t"] + 0.0002
    ring = (f'<geom name="{name}_line" type="cylinder" size="{f(r_line)} 0.0004" pos="0 0 {f(z_line)}" '
            f'contype="0" conaffinity="0" group="1" mass="0" rgba="0.1 0.1 0.1 0.8"/>')
    wb = parts.worldbody
    i = wb.rindex("</body>")
    parts.worldbody = wb[:i] + "  " + ring + "\n" + wb[i:]
    parts.constants[name].update({"kind": "dosing_cup", "line_ml": line_ml, "line_z": round(z_line, 6)})
    return parts


# ---- 7-day pill organizer (ADL-014) -----------------------------------------------------------------------------------
# Catalog pill_organizer_7day: 180 x 40 x 22 mm, 60 g (estimates there). Seven compartments in a row along x, each with
# its own lid on a hinge along the back edge (axis x, at the top of the back wall). A real lid snaps shut on a small
# bead; this stand-in holds any angle by hinge dry friction (a native passive joint element) and counts as
# closed at <= LID_CLOSED_DEG (rubric). A front tab overhangs the lid's front edge by 3 mm for a thumbnail.
ORG_L, ORG_W, ORG_H = 0.180, 0.040, 0.022        # estimates (catalog pill_organizer_7day)
ORG_WALL, ORG_FLOOR, ORG_LID_T = 0.0015, 0.0020, 0.0015   # estimates: PP walls / floor / lid
ORG_MASS, ORG_LID_MASS = 0.050, 0.0015            # estimates: 60 g in all (7 lids ~1.5 g each)
LID_FRICTION = 0.004                              # estimate (N m): holds a lid open against its weight (1.5 g at 2 cm:
                                                  # 3e-4 N m) and needs a fingertip's push to move
LID_RANGE_DEG = 120.0                             # estimate: the lids stop a little past vertical
LID_ARMATURE = 2.0e-5                             # numerical aid (kg m^2): a 1.5 g lid on a stiff hinge limit


@register("a14_pill_organizer")
def build_pill_organizer(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    pos = np.zeros(3) if ctx.pos is None else np.asarray(ctx.pos, float)
    quat = np.array([1.0, 0, 0, 0]) if ctx.quat is None else np.asarray(ctx.quat, float)
    n = int((params or {}).get("n", 7))
    L, W, H, t = ORG_L, ORG_W, ORG_H, ORG_WALL
    cw = (L - (n + 1) * t) / n                     # compartment inner width
    ga = ('condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10" '
          'rgba="0.55 0.75 0.95 1"')
    geoms = [f'<geom name="{name}_floor" type="box" size="{f(L / 2)} {f(W / 2)} {f(ORG_FLOOR / 2)}" '
             f'pos="0 0 {f(ORG_FLOOR / 2)}" {ga}/>']
    for sy, nm in ((-1, "front"), (1, "back")):
        geoms.append(f'<geom name="{name}_{nm}" type="box" size="{f(L / 2)} {f(t / 2)} {f((H - ORG_FLOOR) / 2)}" '
                     f'pos="0 {f(sy * (W / 2 - t / 2))} {f((H + ORG_FLOOR) / 2)}" {ga}/>')
    for k in range(n + 1):
        x = -L / 2 + t / 2 + k * (cw + t)
        geoms.append(f'<geom name="{name}_div_{k}" type="box" size="{f(t / 2)} {f(W / 2 - t)} {f((H - ORG_FLOOR) / 2)}" '
                     f'pos="{f(x)} 0 {f((H + ORG_FLOOR) / 2)}" {ga}/>')
    lids, joints, comps = [], [], []
    for k in range(n):
        xc = -L / 2 + t + cw / 2 + k * (cw + t)
        comps.append({"day": k, "centre_local": [round(xc, 6), 0.0, round(ORG_FLOOR, 6)],
                      "half_local": [round(cw / 2, 6), round(W / 2 - t, 6), round((H - ORG_FLOOR) / 2, 6)]})
        j = f"{name}_lid{k}_hinge"
        joints.append(j)
        lw = W                                     # the lid covers the full depth; hinge at the back top edge
        lids.append(
            f'<body name="{name}_lid{k}" pos="{f(xc)} {f(W / 2)} {f(H)}">'
            f'<inertial pos="0 {f(-lw / 2)} {f(ORG_LID_T / 2)}" mass="{f(ORG_LID_MASS)}" '
            f'diaginertia="{fv((2e-7, 2e-7, 3e-7))}"/>'
            f'<joint name="{j}" type="hinge" axis="-1 0 0" limited="true" range="0 {f(math.radians(LID_RANGE_DEG))}" '
            f'frictionloss="{f(LID_FRICTION)}" damping="1e-4" armature="{f(LID_ARMATURE)}" '
            f'solreflimit="0.004 1" solimplimit="0.99 0.999 0.001"/>'
            f'<geom name="{name}_lid{k}_plate" type="box" size="{f(cw / 2 + t / 2 - 0.0003)} {f(lw / 2)} '
            f'{f(ORG_LID_T / 2)}" pos="0 {f(-lw / 2)} {f(ORG_LID_T / 2)}" {ga.replace("0.55 0.75 0.95 1", "0.95 0.85 0.4 1")}/>'
            f'<geom name="{name}_lid{k}_tab" type="box" size="{f(0.006)} {f(0.0015)} {f(ORG_LID_T / 2)}" '
            f'pos="0 {f(-lw - 0.0015)} {f(ORG_LID_T / 2)}" {ga.replace("0.55 0.75 0.95 1", "0.95 0.85 0.4 1")}/>'
            f'</body>')
    m_base = ORG_MASS
    I = (m_base * (W ** 2 + H ** 2) / 12, m_base * (L ** 2 + H ** 2) / 12, m_base * (L ** 2 + W ** 2) / 12)
    xml = (f'<body name="{name}" pos="{fv(pos)}" quat="{fv(quat)}"><freejoint name="{name}_free"/>'
           f'<inertial pos="0 0 {f(H / 2)}" mass="{f(m_base)}" diaginertia="{fv(I)}"/>'
           + "".join(geoms) + "".join(lids) + '</body>')
    excl = "".join(f'<exclude body1="{name}" body2="{name}_lid{k}"/>' for k in range(n))
    hook = _MultiJointLog(name, {f"lid{k}_q": j for k, j in enumerate(joints)})
    consts = {name: {"entity": name, "kind": "pill_organizer", "up_axis": [0, 0, 1], "size": [L, W, H],
                     "n": n, "compartments": comps, "lid_joints": joints, "lid_closed_q": 0.0,
                     "lid_range_deg": LID_RANGE_DEG, "lid_friction_Nm": LID_FRICTION, "mass": m_base + n * ORG_LID_MASS,
                     "parts": [f"{name}_lid{k}" for k in range(n)],
                     "note": "lids hinge along the back top edge (axis -x: + opens upward); extra/<name>_lid<k>_q"}}
    return ObjectParts(name=name, worldbody=xml, contact=excl,
                       entities={name: [name], **{f"{name}_lid{k}": [f"{name}_lid{k}"] for k in range(n)}},
                       object_frames={name: name}, constants=consts, hooks=[hook])


class _MultiJointLog(Hook):
    """Logs an object's own joint angles as extra/<obj>_<key>; applies nothing."""

    def __init__(self, obj: str, joints: dict[str, str]):
        self.obj, self.joints = obj, dict(joints)

    def bind(self, model, data) -> None:
        import mujoco
        self.adr = {k: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
                    for k, j in self.joints.items()}

    def extra(self, model, data) -> dict[str, Any]:
        return {f"{self.obj}_{k}": float(data.qpos[a]) for k, a in self.adr.items()}
