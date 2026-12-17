"""Desk props (rigid rest-of-home ADLs). New file; scene.py discovers it. Unique type names
(prefix `a7_`). No existing builder changes.

`a7_stapler` (ADL-030 staple_papers): a desktop stapler, a FREE base with a spring-returned top arm on a hinge.

    - name: stapler
      type: a7_stapler
      on_table: [-0.10, 0.33]
      yaw_deg: -90                  # the head points at the subject
      params: {}

Frame: origin on the table under the middle of the base, +x = the head end, z up.

Parts (all visible, all colliding: no hidden colliders):
  * BASE (free body `<name>`): a steel base plate (the anvil lies on its top under the head) and a hinge post at the
    back end. Free: it rests on the table under its own weight and can be pushed, tipped or lifted like the real one.
  * TOP ARM (child body `<name>_top`, hinge at the back post, axis +y so that +q lowers the head): the magazine /
    handle box, and the head block under its front end (the striker; the staple would leave it at the driver point).
    At q = 0 (the open stop) the head's lower face is `head_gap` above the anvil; at q_close its front lower edge
    meets the anvil. MuJoCo's parent-child filter removes arm-base contacts, so an explicit object-internal contact
    pair head-anvil restores that one contact (same parameters as the prop geoms); the joint's own stop lies 2 mm
    past the anvil and never carries the press. Paper in the throat is a separate body: the head presses it onto the
    anvil through real contacts (stapler rig).
  * SPRING: an MJCF-native passive joint spring (stiffness + springref) holds the arm open against its stop. Ordinary
    object physics (precedents: GFCI spring, clip spring). Nothing else acts on the stapler.
  The staple itself is NOT simulated (no staple legs, no clinch, no binding of the sheets): a task rubric reads a
  "drive" from the head-on-paper contact force reaching the stapling force (tasks/staple_papers/source/rubric.md).

Numbers (labels: [V] read on the source, [V-cit] seen in a secondary source / search summary, [D] derived,
[E] estimate, [C] chosen):
  base 187 x 43 mm footprint, arm 176 x 36 mm: the grasp catalog's stapler_desktop (refs swingline_747) [V-cit]
  base height 18 mm (the anvil's height above the desk) [E: full-strip desk staplers 15-20 mm; catalog 20 mm]
  head block 26 x 24 mm, its lower face 12 mm above the anvil at rest (paper capacity ~20-25 sheets ~2.5 mm plus the
    lead-in a person needs to slide paper in) [E]; arm 22 mm high on a 22 mm throat [E]
  hinge 8 mm in front of the back end, 42 mm up [E]
  mass 0.52 kg gross (catalog, Swingline 747 listing) split base 0.32 / arm 0.20 kg [E]
  spring: 0.30 N m at the open stop (1.8x the arm's gravity moment 0.2 kg x 9.81 x 0.085 m = 0.17 N m, so the arm
    rests open) and 4.0 N m/rad (0.59 N m at the closed stop: ~3.7 N at the head before any staple force) [E]
  damping 0.005 N m s/rad [E]; end stops solref 0.005 1 (as fixtures.py) [C]
  stapling force (constants only, the rubric applies it): conventional desk staplers need 15-30 lbf peak (67-133 N)
    by sheet count (US 7,503,472 / 7,748,589 background, Joyce et al. 'Spring energized desktop stapler') [V-cit];
    reduced-effort desk staplers 'half the force' (Swingline Optima 25 listing) [V-cit]
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .base import BuildContext, Hook, ObjectParts, register
from ._geom import f, fv, quat_to_mat

PROP_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" solmix="10"'
OBJ_BITS = 'contype="16" conaffinity="17"'
# the head and the anvil plate: steel faces that squeeze an 11 g paper stack; with the props' solimp the light stack's
# contacts sink ~1 mm under a 35 N press (light parts), so these two geoms take solimp 0.99 0.999 and dominate the
# mix (solmix 100 vs the props' 10) [C, rig: stapler_rig.json]
STIFF_CONTACT = 'condim="4" friction="1 0.01 0.001" solref="0.004 1" solimp="0.99 0.999 0.001" solmix="100"'
STOP_SOLREF = "0.005 1"
STOP_SOLIMP = "0.95 0.99 0.001"
STEEL_RGBA = "0.62 0.64 0.68 1"
ARM_RGBA = "0.20 0.22 0.26 1"
HEAD_RGBA = "0.80 0.20 0.20 1"
G = 9.81

STAPLER_DEFAULTS: dict[str, Any] = {
    "length": 0.187, "base_width": 0.043, "base_height": 0.018,
    "arm_length": 0.176, "arm_width": 0.036, "arm_height": 0.022, "throat": 0.022,
    "head_len": 0.026, "head_width": 0.024, "head_gap": 0.012, "head_front_inset": 0.005,
    "hinge_back": 0.008, "post_len": 0.022, "overtravel": 0.002,
    "mass_base": 0.32, "mass_arm": 0.20,
    "spring_open_Nm": 0.30, "spring_k": 4.0, "damping": 0.005,
    "stapling_force_N": [67.0, 133.0], "reduced_effort_factor": 0.5,
}
STAPLER_REFS = [
    "grasp catalog stapler_desktop (Swingline 747 dims / gross mass) [V-cit]",
    "US 7,503,472 / US 7,748,589 background: conventional staplers 15-30 lbf peak by sheet count [V-cit, search summary]",
    "Swingline Optima 25 Reduced Effort listing: 'half the force of traditional staplers' [V-cit, search summary]",
]


class QHook(Hook):
    """Reports a hinge angle (obs extra `<key>`, rad). Applies no force."""

    def __init__(self, key: str, joint: str):
        self.key, self.joint = key, joint

    def bind(self, model, data) -> None:
        import mujoco
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, self.joint)
        self.qadr = int(model.jnt_qposadr[jid])

    def extra(self, model, data) -> dict[str, Any]:
        return {self.key: float(data.qpos[self.qadr])}


def _box(name, c, h, rgba, mass=None, contact=PROP_CONTACT) -> str:
    m = f' mass="{f(mass)}"' if mass is not None else ""
    return (f'<geom name="{name}" type="box" pos="{fv(c)}" size="{fv(h)}" rgba="{rgba}" {contact} {OBJ_BITS} '
            f'group="0"{m}/>')


def _pose(ctx):
    p0 = np.zeros(3) if ctx is None or ctx.pos is None else np.asarray(ctx.pos, float)
    q0 = np.array([1.0, 0, 0, 0]) if ctx is None or ctx.quat is None else np.asarray(ctx.quat, float)
    return p0, q0 / np.linalg.norm(q0)


@register("a7_stapler")
def build_a7_stapler(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**STAPLER_DEFAULTS, **(params or {})}
    L, Wb, hb = float(d["length"]), float(d["base_width"]), float(d["base_height"])
    La, Wa, ha, thr = float(d["arm_length"]), float(d["arm_width"]), float(d["arm_height"]), float(d["throat"])
    hl, hw, gap, inset = float(d["head_len"]), float(d["head_width"]), float(d["head_gap"]), float(d["head_front_inset"])
    p0, q0 = _pose(ctx)
    R0 = quat_to_mat(q0)
    # base frame numbers
    x_back, x_front = -L / 2, L / 2
    pivot = np.array([x_back + float(d["hinge_back"]), 0.0, hb + thr + ha / 2])   # mid-height of the arm's back
    arm_lo, arm_hi = hb + thr, hb + thr + ha
    arm_x0 = x_back + 0.002
    arm_x1 = arm_x0 + La
    head_x1 = arm_x1 - inset
    head_x0 = head_x1 - hl
    head_lo = hb + gap
    driver = np.array([0.5 * (head_x0 + head_x1), 0.0, hb])            # the staple's point on the anvil
    lever_front = head_x1 - pivot[0]
    q_close = math.atan2(gap, lever_front)                              # the head's front lower edge on the anvil
    q_stop = math.atan2(gap + float(d["overtravel"]), lever_front)      # the joint's stop, past the anvil: the anvil
                                                                        # stops the head through the explicit pair
    k = float(d["spring_k"])
    t_open = float(d["spring_open_Nm"])
    springref = -t_open / k                                             # torque -k (q - ref) = -t_open at q = 0
    plen = float(d["post_len"])
    base_geoms = [
        _box(f"{name}_plate", (0, 0, hb / 2), (L / 2, Wb / 2, hb / 2), STEEL_RGBA, contact=STIFF_CONTACT),
        _box(f"{name}_post", (x_back + plen / 2, 0, (hb + arm_lo) / 2), (plen / 2, Wb / 2 - 0.004, (arm_lo - hb) / 2),
             STEEL_RGBA),
    ]
    # base mass: plate + post by volume -> give the plate the base mass, the post a share
    vp = L * Wb * hb
    vpost = plen * (Wb - 0.008) * (arm_lo - hb)
    mb = float(d["mass_base"])
    base_geoms[0] = base_geoms[0].replace("/>", f' mass="{f(mb * vp / (vp + vpost))}"/>')
    base_geoms[1] = base_geoms[1].replace("/>", f' mass="{f(mb * vpost / (vp + vpost))}"/>')
    ma = float(d["mass_arm"])
    va = La * Wa * ha
    vh = hl * hw * (arm_lo - head_lo)
    arm_c = np.array([(arm_x0 + arm_x1) / 2, 0.0, (arm_lo + arm_hi) / 2]) - pivot
    head_c = np.array([(head_x0 + head_x1) / 2, 0.0, (head_lo + arm_lo) / 2]) - pivot
    arm_geoms = [
        _box(f"{name}_arm", arm_c, (La / 2, Wa / 2, ha / 2), ARM_RGBA, mass=ma * va / (va + vh)),
        _box(f"{name}_head", head_c, (hl / 2, hw / 2, (arm_lo - head_lo) / 2), HEAD_RGBA, mass=ma * vh / (va + vh),
             contact=STIFF_CONTACT),
    ]
    jname = f"{name}_hinge"
    jx = (f'<joint name="{jname}" type="hinge" axis="0 1 0" range="0 {f(q_stop)}" limited="true" '
          f'stiffness="{f(k)}" springref="{f(springref)}" damping="{f(d["damping"])}" '
          f'solreflimit="{STOP_SOLREF}" solimplimit="{STOP_SOLIMP}"/>')
    top = f'<body name="{name}_top" pos="{fv(pivot)}">{jx}' + "".join(arm_geoms) + "</body>"
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  ' +
           "\n  ".join(base_geoms) + "\n  " + top + "\n</body>")
    w = lambda v: [float(x) for x in v]
    const = {
        "kind": "a7_stapler", "entity": name, "top_entity": f"{name}_top", "parts": [name, f"{name}_top"],
        "up_axis": [0, 0, 1], "front_axis": [1, 0, 0], "mass": mb + ma, "material": "stainless_steel",
        "joint": {"name": jname, "type": "hinge", "units": "rad", "range": [0.0, float(q_stop)], "q_open": 0.0,
                  "q_close": float(q_close), "axis_local": [0, 1, 0], "pivot_local": w(pivot),
                  "stiffness": k, "springref": float(springref), "damping": float(d["damping"]),
                  "direction": "+q lowers the head onto the anvil"},
        "anvil_z_local": hb, "driver_local": w(driver),
        "head": {"x_local": [float(head_x0), float(head_x1)], "half_width": hw / 2, "lower_z_rest": float(head_lo)},
        "arm": {"x_local": [float(arm_x0), float(arm_x1)], "half_width": Wa / 2, "top_z_rest": float(arm_hi)},
        "base": {"half": [L / 2, Wb / 2, hb / 2]},
        "aabb": [[-L / 2, -Wb / 2, 0.0], [L / 2, Wb / 2, float(arm_hi)]],
        "driver_world0": w(p0 + R0 @ driver),
        "stapling_force_N": list(d["stapling_force_N"]), "reduced_effort_factor": float(d["reduced_effort_factor"]),
        "params": {k_: v for k_, v in d.items()}, "refs": STAPLER_REFS,
    }
    # the head meets the anvil through a real contact: MuJoCo's parent-child filter drops arm-base contacts, so the
    # pair restores this one (object-internal; the same contact parameters as every prop geom)
    pair = (f'<pair geom1="{name}_head" geom2="{name}_plate" condim="4" friction="1 1 0.01 0.001 0.001" '
            f'solref="0.004 1" solimp="0.99 0.999 0.001"/>')
    return ObjectParts(name=name, worldbody=xml, contact=pair, entities={name: [name], f"{name}_top": [f"{name}_top"]},
                       object_frames={name: name, f"{name}_top": f"{name}_top"}, constants={name: const},
                       hooks=[QHook(f"{name}_q", jname)])


# =====================================================================================================================
# a7_wallet (ADL-081 wallet_card_cash): a bifold wallet, two rigid leaves on a spine hinge, a card slot on the right
# leaf, a bill pocket on the left leaf.
# =====================================================================================================================
"""`a7_wallet`

    - name: wallet
      type: a7_wallet
      on_table: [0.0, 0.22]          # the spine's midpoint on the table
      yaw_deg: 0
      params: {closed: true}

Frame: origin on the table under the middle of the spine, +x across the right leaf (away from the spine), +y along the
spine toward the leaves' far edge (the pockets' closed ends), z up. The wallet lies OPEN-SIDE-UP: the right leaf is the
root (free) body, its pockets open toward the subject (the wallet lies with its top edge toward you); the left leaf is
its child on a hinge along the spine (axis +y at the spine, `axis_z` up): q = 0 lies
open flat to the left (-x), q = pi is folded closed on top of the right leaf.

  * RIGHT LEAF (free body `<name>`): a base slab and, on its inner face, a CARD SLOT: a pocket panel `card_gap`
    above the slab with a back wall and two side walls, open at the near (-y) edge (an ID-1 card, long side along x,
    slides in moving +y and sticks out ~8 mm when home). The leaves meet at the spine with a 1 mm gap (no strip).
  * LEFT LEAF (child `<name>_left`): a base slab and a BILL POCKET: a lining panel `bill_gap` above the slab with side
    walls and a back wall at the far (+y) edge, open at the near (-y) edge (folded bills slide in moving +y).
  * HINGE: frictionloss = 1.3 x the left leaf's largest gravity moment (the leather fold stays where it is left, lidded_box's
    lid rule [D]); range [15 deg, pi]: a leather bifold does not open fully flat, it rests open with the leaves ~165 deg
    apart (`open_stop_deg` 15 [E]), so the open left leaf's free edge stands ~3 cm off the table where a pinch can take
    it; the closed leaf hangs on the stop at pi, clear of the right leaf's pocket (by design).
  The leather fold is a rigid hinge, the slots are rigid with clearance (a real slot grips the card by friction);
  nothing acts on the wallet but contacts and gravity. Hook: `extra/<name>_q` (rad, reported only).

Numbers: closed 114 x 94 mm (grasp catalog wallet_bifold, wallet_listings) [V-cit]; leaf slab 2.5 mm (two leather layers
+ lining) [E]; card slot for an ID-1 card (85.60 x 53.98 x 0.76 mm, ISO/IEC 7810) [V-cit]: pocket 46 mm deep (a card
sticks out ~8 mm, as in top-loading slots) [E], 94 mm wide [E], gap 1.8 mm (0.76 mm card + ~1 mm
clearance: a rigid slot needs it) [C]; bill pocket 100 x 80 mm for bills folded once (156 x 66.3 mm US notes -> 78 x
66.3 mm) [D], gap 2.5 mm [C]; panels 1.0 mm [E]; mass 80 g (catalog) split right 45 / left 35 g [E].
"""

WALLET_DEFAULTS: dict[str, Any] = {
    "leaf_w": 0.114, "leaf_h": 0.094, "slab": 0.0025, "panel": 0.001, "spine_gap": 0.0005,
    "card_x": [0.012, 0.106], "card_y": [-0.040, 0.006], "card_gap": 0.0018,
    "bill_x": [-0.110, -0.008], "bill_y": [-0.040, 0.045], "bill_gap": 0.0025,
    "axis_z": 0.0065, "mass_right": 0.045, "mass_left": 0.035, "hold_factor": 1.3, "damping": 0.001,
    "open_stop_deg": 15.0, "closed": True,
    "start_open_deg": None,   # opt-in (2026-12-08): closed wallet sprung open by this many degrees (stiff leather bifold)
}
LEATHER_RGBA = "0.40 0.24 0.14 1"
LINING_RGBA = "0.55 0.36 0.22 1"


@register("a7_wallet")
def build_a7_wallet(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**WALLET_DEFAULTS, **(params or {})}
    W, H, tb, tp, sg = (float(d[k]) for k in ("leaf_w", "leaf_h", "slab", "panel", "spine_gap"))
    p0, q0 = _pose(ctx)
    R0 = quat_to_mat(q0)
    hz = float(d["axis_z"])
    cx0, cx1 = (float(v) for v in d["card_x"])
    cy0, cy1 = (float(v) for v in d["card_y"])
    cg = float(d["card_gap"])
    bx0, bx1 = (float(v) for v in d["bill_x"])
    by0, by1 = (float(v) for v in d["bill_y"])
    bg = float(d["bill_gap"])
    wall = 0.002
    S_ = STIFF_CONTACT
    # right leaf (root, free): slab, spine strip, card pocket (panel + far stop + side walls)
    rg = [
        _box(f"{name}_rslab", (sg + W / 2, 0, tb / 2), (W / 2, H / 2, tb / 2), LEATHER_RGBA, contact=S_),
        _box(f"{name}_cpanel", ((cx0 + cx1) / 2, (cy0 + cy1) / 2, tb + cg + tp / 2), ((cx1 - cx0) / 2 + wall,
             (cy1 - cy0) / 2, tp / 2), LINING_RGBA, contact=S_),
        _box(f"{name}_cback", ((cx0 + cx1) / 2, cy1 + wall / 2, tb + cg / 2), ((cx1 - cx0) / 2 + wall, wall / 2, cg / 2),
             LINING_RGBA, contact=S_),
        _box(f"{name}_cwall_a", (cx0 - wall / 2, (cy0 + cy1) / 2, tb + cg / 2), (wall / 2, (cy1 - cy0) / 2, cg / 2),
             LINING_RGBA, contact=S_),
        _box(f"{name}_cwall_b", (cx1 + wall / 2, (cy0 + cy1) / 2, tb + cg / 2), (wall / 2, (cy1 - cy0) / 2, cg / 2),
             LINING_RGBA, contact=S_),
    ]
    # left leaf (child) in its OPEN pose, coordinates relative to the hinge axis (0, 0, hz)
    o = np.array([0.0, 0.0, hz])
    lg = [
        _box(f"{name}_lslab", np.array([-sg - W / 2, 0, tb / 2]) - o, (W / 2, H / 2, tb / 2), LEATHER_RGBA, contact=S_),
        _box(f"{name}_bpanel", np.array([(bx0 + bx1) / 2, (by0 + by1) / 2, tb + bg + tp / 2]) - o,
             ((bx1 - bx0) / 2 + wall, (by1 - by0) / 2, tp / 2), LINING_RGBA, contact=S_),
        _box(f"{name}_bback", np.array([(bx0 + bx1) / 2, by1 + wall / 2, tb + bg / 2]) - o,
             ((bx1 - bx0) / 2 + wall, wall / 2, bg / 2), LINING_RGBA, contact=S_),
        _box(f"{name}_bwall_a", np.array([bx0 - wall / 2, (by0 + by1) / 2, tb + bg / 2]) - o,
             (wall / 2, (by1 - by0) / 2, bg / 2), LINING_RGBA, contact=S_),
        _box(f"{name}_bwall_b", np.array([bx1 + wall / 2, (by0 + by1) / 2, tb + bg / 2]) - o,
             (wall / 2, (by1 - by0) / 2, bg / 2), LINING_RGBA, contact=S_),
    ]
    # masses by volume within each leaf
    def massify(geoms, total):
        vols = []
        for g in geoms:
            sz = [float(x) for x in g.split('size="')[1].split('"')[0].split()]
            vols.append(8 * sz[0] * sz[1] * sz[2])
        tot = sum(vols)
        return [g.replace("/>", f' mass="{f(total * v / tot)}"/>') for g, v in zip(geoms, vols)]
    rg, lg = massify(rg, float(d["mass_right"])), massify(lg, float(d["mass_left"]))
    ml = float(d["mass_left"])
    fl = float(d["hold_factor"]) * ml * G * (sg + W / 2)
    jname = f"{name}_fold"
    q_open = math.radians(float(d["open_stop_deg"]))
    jx = (f'<joint name="{jname}" type="hinge" axis="0 1 0" range="{f(q_open)} {f(math.pi)}" limited="true" '
          f'frictionloss="{f(fl)}" damping="{f(d["damping"])}" solreflimit="{STOP_SOLREF}" solimplimit="{STOP_SOLIMP}"/>')
    left = f'<body name="{name}_left" pos="{fv(o)}">{jx}' + "".join(lg) + "</body>"
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  ' +
           "\n  ".join(rg) + "\n  " + left + "\n</body>")
    w = lambda v: [float(x) for x in v]
    const = {
        "kind": "a7_wallet", "entity": name, "left_entity": f"{name}_left", "parts": [name, f"{name}_left"],
        "up_axis": [0, 0, 1], "mass": float(d["mass_right"]) + ml, "material": "leather",
        "joint": {"name": jname, "type": "hinge", "units": "rad", "range": [q_open, math.pi], "q_open": q_open,
                  "q_closed": math.pi, "axis_local": [0, 1, 0], "pivot_local": w(o), "frictionloss": float(fl),
                  "direction": "+q folds the left leaf up and over onto the right leaf"},
        # pocket interiors (the open volume a card / the bills occupy), in the leaves' body frames
        "card_slot": {"frame": name, "lo": [cx0, cy0, tb], "hi": [cx1, cy1, tb + cg], "open_side": "-y",
                      "card_axis": "x"},
        "bill_pocket": {"frame": f"{name}_left", "lo": w(np.array([bx0, by0, tb]) - o),
                        "hi": w(np.array([bx1, by1, tb + bg]) - o), "open_side": "-y", "bill_axis": "y"},
        "leaf": {"w": W, "h": H, "slab": tb}, "closed_thickness": 2 * hz,
        "aabb": [[-W - sg, -H / 2, 0.0], [W + sg, H / 2, float(tb + max(cg, bg) + tp)]],
        "params": {k: v for k, v in d.items()},
        "refs": ["grasp catalog wallet_bifold (wallet_listings) [V-cit]", "ISO/IEC 7810 ID-1 card [V-cit]",
                 "US notes 156 x 66.3 mm, ~1 g (BEP) [V-cit]"],
    }
    init = {jname: [math.pi]} if d["closed"] else {jname: [q_open]}
    if d.get("start_open_deg") is not None:
        init = {jname: [max(q_open, math.pi - math.radians(float(d["start_open_deg"])))]}
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], f"{name}_left": [f"{name}_left"]},
                       object_frames={name: name, f"{name}_left": f"{name}_left"}, constants={name: const},
                       hooks=[QHook(f"{name}_q", jname)], init_qpos=init)


# =====================================================================================================================
# a7_bud_case (ADL-079 earbuds_in_case): an earbud charging case, a base with two wells and a hinged hollow lid.
# =====================================================================================================================
"""`a7_bud_case`

    - name: case
      type: a7_bud_case
      on_table: [0.0, 0.24]
      yaw_deg: 0
      params: {}

Frame: origin on the table under the middle of the case, +x to the subject's right (the right well), +y toward the
hinge (the back), z up. A free body (the base) with the lid as its child.
  * BASE (free body `<name>`): floor, four outer walls, a divider and two side shims form two open-topped rectangular
    WELLS (left x < 0, right x > 0), each a bud deep; an earbud stands in a well stem-down, its head 2-3 mm above the rim.
  * LID (child `<name>_lid`, hinge on the back top edge, axis -x so that +q lifts the front): a hollow shell (top plate
    and four skirt walls) with a 3 mm finger tab at the front; closed (q = 0) it rests on the rim, the heads inside
    its hollow. Hinge frictionloss = 1.3 x the lid's gravity moment (it stays where it is left) [D, lidded_box's lid rule];
    range [0, 110 deg].
  The real case seats the buds and holds the lid with magnets: NOT modelled (no magnets in MuJoCo; the triage notes
  geom adhesion as unvalidated). Here the buds stand in their wells by gravity and the walls, and the lid stays shut
  by its weight. Hook: `extra/<name>_q` (rad, reported only).

Numbers: a generic earbud case 62 x 26 x 30 mm base + 15 mm lid [E: AirPods Pro 2 60.6 x 21.7 x 45.2 mm total (catalog
earbud_case, apple_airpodspro2) [V-cit]; widened to 26 mm deep so a rigid 18 mm head has 2.5 mm clearance per side
without the real case's magnet; Galaxy Buds-class cases are ~28 mm deep [E]]; walls 1.5 mm [E]; wells 25 x 23 mm, 28.5 mm
deep [D: the bud's 21.8 x 18 x 30.9 mm envelope + clearance, C]; mass 50.8 g (catalog) split base 36 / lid 15 g [E].
"""

BUDCASE_DEFAULTS: dict[str, Any] = {
    "width": 0.062, "depth": 0.026, "base_h": 0.030, "lid_h": 0.015, "wall": 0.0015, "divider": 0.003,
    "well_w": 0.025, "tab": 0.003, "mass_base": 0.036, "mass_lid": 0.015, "hold_factor": 1.3, "damping": 0.0005,
    "max_open_deg": 110.0,
}
CASE_RGBA = "0.93 0.93 0.92 1"
WELL_RGBA = {"L": "0.55 0.70 0.95 1", "R": "0.95 0.60 0.55 1"}


@register("a7_bud_case")
def build_a7_bud_case(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**BUDCASE_DEFAULTS, **(params or {})}
    W, D, Hb, Hl, t, dv, ww, tab = (float(d[k]) for k in ("width", "depth", "base_h", "lid_h", "wall", "divider",
                                                           "well_w", "tab"))
    p0, q0 = _pose(ctx)
    R0 = quat_to_mat(q0)
    S_ = STIFF_CONTACT
    shim = (W / 2 - t - dv / 2) - ww                    # x width of each side shim
    bg = [
        _box(f"{name}_floor", (0, 0, t / 2), (W / 2, D / 2, t / 2), CASE_RGBA, contact=S_),
        _box(f"{name}_front", (0, -D / 2 + t / 2, Hb / 2), (W / 2, t / 2, Hb / 2), CASE_RGBA, contact=S_),
        _box(f"{name}_back", (0, D / 2 - t / 2, Hb / 2), (W / 2, t / 2, Hb / 2), CASE_RGBA, contact=S_),
        _box(f"{name}_side_l", (-W / 2 + t / 2, 0, Hb / 2), (t / 2, D / 2 - t, Hb / 2), CASE_RGBA, contact=S_),
        _box(f"{name}_side_r", (W / 2 - t / 2, 0, Hb / 2), (t / 2, D / 2 - t, Hb / 2), CASE_RGBA, contact=S_),
        _box(f"{name}_divider", (0, 0, Hb / 2), (dv / 2, D / 2 - t, Hb / 2), CASE_RGBA, contact=S_),
        _box(f"{name}_shim_l", (-W / 2 + t + shim / 2, 0, Hb / 2), (shim / 2, D / 2 - t, Hb / 2), WELL_RGBA["L"],
             contact=S_),
        _box(f"{name}_shim_r", (W / 2 - t - shim / 2, 0, Hb / 2), (shim / 2, D / 2 - t, Hb / 2), WELL_RGBA["R"],
             contact=S_),
    ]
    vols = [float(np.prod([float(x) for x in g.split('size="')[1].split('"')[0].split()])) for g in bg]
    mb = float(d["mass_base"])
    bg = [g.replace("/>", f' mass="{f(mb * v / sum(vols))}"/>') for g, v in zip(bg, vols)]
    # lid shell in its own frame: origin on the hinge (back top edge), closed pose
    o = np.array([0.0, D / 2, Hb])
    lg = [
        _box(f"{name}_lid_top", np.array([0, 0, Hb + Hl - t / 2]) - o, (W / 2, D / 2, t / 2), CASE_RGBA),
        _box(f"{name}_lid_front", np.array([0, -D / 2 + t / 2, Hb + (Hl - t) / 2]) - o, (W / 2, t / 2, (Hl - t) / 2),
             CASE_RGBA),
        _box(f"{name}_lid_back", np.array([0, D / 2 - t / 2, Hb + (Hl - t) / 2]) - o, (W / 2, t / 2, (Hl - t) / 2),
             CASE_RGBA),
        _box(f"{name}_lid_l", np.array([-W / 2 + t / 2, 0, Hb + (Hl - t) / 2]) - o, (t / 2, D / 2 - t, (Hl - t) / 2),
             CASE_RGBA),
        _box(f"{name}_lid_r", np.array([W / 2 - t / 2, 0, Hb + (Hl - t) / 2]) - o, (t / 2, D / 2 - t, (Hl - t) / 2),
             CASE_RGBA),
        _box(f"{name}_lid_tab", np.array([0, -D / 2 - tab / 2, Hb + Hl - 0.002]) - o, (0.008, tab / 2, 0.002), CASE_RGBA),
    ]
    vols = [float(np.prod([float(x) for x in g.split('size="')[1].split('"')[0].split()])) for g in lg]
    ml = float(d["mass_lid"])
    lg = [g.replace("/>", f' mass="{f(ml * v / sum(vols))}"/>') for g, v in zip(lg, vols)]
    fl = float(d["hold_factor"]) * ml * G * (D / 2)
    jname = f"{name}_hinge"
    rng = (0.0, math.radians(float(d["max_open_deg"])))
    jx = (f'<joint name="{jname}" type="hinge" axis="-1 0 0" range="{fv(rng)}" limited="true" frictionloss="{f(fl)}" '
          f'damping="{f(d["damping"])}" solreflimit="{STOP_SOLREF}" solimplimit="{STOP_SOLIMP}"/>')
    lid = f'<body name="{name}_lid" pos="{fv(o)}">{jx}' + "".join(lg) + "</body>"
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  ' +
           "\n  ".join(bg) + "\n  " + lid + "\n</body>")
    w = lambda v: [float(x) for x in v]
    x_in = dv / 2
    wells = {"L": {"lo": [-x_in - ww, -D / 2 + t, t], "hi": [-x_in, D / 2 - t, Hb]},
             "R": {"lo": [x_in, -D / 2 + t, t], "hi": [x_in + ww, D / 2 - t, Hb]}}
    const = {
        "kind": "a7_bud_case", "entity": name, "lid_entity": f"{name}_lid", "parts": [name, f"{name}_lid"],
        "up_axis": [0, 0, 1], "mass": mb + ml, "material": "abs",
        "joint": {"name": jname, "type": "hinge", "units": "rad", "range": w(rng), "q_closed": 0.0,
                  "axis_local": [-1, 0, 0], "pivot_local": w(o), "frictionloss": float(fl),
                  "direction": "+q lifts the lid's front edge"},
        "wells": wells, "rim_z_local": Hb, "lid_hollow_m": Hl - t,
        "tab_local": w(np.array([0, -D / 2 - tab / 2, Hb + Hl - 0.002])),
        "aabb": [[-W / 2, -D / 2, 0.0], [W / 2, D / 2, Hb + Hl]],
        "params": {k: v for k, v in d.items()},
        "refs": ["grasp catalog earbud_case (apple_airpodspro2) [V-cit]", "estimates in a7_desk.py a7_bud_case"],
    }
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], f"{name}_lid": [f"{name}_lid"]},
                       object_frames={name: name, f"{name}_lid": f"{name}_lid"}, constants={name: const},
                       hooks=[QHook(f"{name}_q", jname)])


# =====================================================================================================================
# a7_tuck_box (ADL-095 deck_from_box): a playing-card tuck box lying flat, open at its near end, with a hinged flap.
# =====================================================================================================================
"""`a7_tuck_box`

    - name: box
      type: a7_tuck_box
      on_table: [0.10, 0.22]
      yaw_deg: 0
      params: {}

Frame: origin on the table under the middle of the box, +y toward its closed end (away from the subject), the open end
at -y, z up. A free body (the box) with the flap as its child.
  * BOX (free body `<name>`): floor, two side walls, a back wall and a top face with a THUMB NOTCH at the open end (the
    die-cut half-moon of a real tuck box, here a 22 x 12 mm rectangle), paperboard walls 1 mm thick as colliders.
  * FLAP (child `<name>_flap`, hinge along the top face's open-end edge, axis -x so that +q swings its free edge out
    and up): closed (q = 0) it hangs over the open end; the tuck tongue is not modelled, its friction is the hinge's
    frictionloss (it keeps the flap where it is left). Range [0, 180 deg] (180 = folded back onto the top).
  Nothing acts on the box but contacts and gravity. Hook: `extra/<name>_q` (rad, reported only).

Numbers: outer 92 x 67 x 20 mm [E: retail poker tuck boxes ~66 x 91 x 17-20 mm (catalog card_tuck_box, playing_cards)
[V-cit]; 1 mm inside clearance around the 88.9 x 63.5 x 17 mm deck so a rigid deck slides]; walls 1 mm (0.4 mm
paperboard as a 1 mm collider) [E]; thumb notch 22 x 12 mm [E]; box 8 g, flap 1 g [E: ~350 gsm board, 0.025 m2];
flap frictionloss 0.002 N m (the tuck tongue's grip: 0.1 N at the flap's edge) [E].
"""

TUCK_DEFAULTS: dict[str, Any] = {
    "width": 0.067, "length": 0.092, "height": 0.020, "wall": 0.001, "notch_w": 0.022, "notch_d": 0.012,
    "mass_box": 0.008, "mass_flap": 0.001, "frictionloss": 0.002, "damping": 0.0002,
}
BOARD_RGBA = "0.75 0.15 0.15 1"


@register("a7_tuck_box")
def build_a7_tuck_box(name: str, params: dict, ctx: BuildContext) -> ObjectParts:
    d = {**TUCK_DEFAULTS, **(params or {})}
    W, L, H, t, nw, nd = (float(d[k]) for k in ("width", "length", "height", "wall", "notch_w", "notch_d"))
    p0, q0 = _pose(ctx)
    S_ = STIFF_CONTACT
    side_w = (W - nw) / 2
    bg = [
        _box(f"{name}_floor", (0, 0, t / 2), (W / 2, L / 2, t / 2), BOARD_RGBA, contact=S_),
        _box(f"{name}_top", (0, nd / 2, H - t / 2), (W / 2, (L - nd) / 2, t / 2), BOARD_RGBA, contact=S_),
        _box(f"{name}_top_l", (-W / 2 + side_w / 2, -L / 2 + nd / 2, H - t / 2), (side_w / 2, nd / 2, t / 2), BOARD_RGBA,
             contact=S_),
        _box(f"{name}_top_r", (W / 2 - side_w / 2, -L / 2 + nd / 2, H - t / 2), (side_w / 2, nd / 2, t / 2), BOARD_RGBA,
             contact=S_),
        _box(f"{name}_side_l", (-W / 2 + t / 2, 0, H / 2), (t / 2, L / 2, H / 2 - t), BOARD_RGBA, contact=S_),
        _box(f"{name}_side_r", (W / 2 - t / 2, 0, H / 2), (t / 2, L / 2, H / 2 - t), BOARD_RGBA, contact=S_),
        _box(f"{name}_back", (0, L / 2 - t / 2, H / 2), (W / 2 - t, t / 2, H / 2 - t), BOARD_RGBA, contact=S_),
    ]
    vols = [float(np.prod([float(x) for x in g.split('size="')[1].split('"')[0].split()])) for g in bg]
    mb = float(d["mass_box"])
    bg = [g.replace("/>", f' mass="{f(mb * v / sum(vols))}"/>') for g, v in zip(bg, vols)]
    o = np.array([0.0, -L / 2, H])                              # the hinge: the top face's open-end edge
    gap = 0.0005
    flap = _box(f"{name}_flap_plate", np.array([0, -L / 2 - gap - t / 2, H / 2 + gap]) - o,
                (W / 2, t / 2, H / 2 - gap), BOARD_RGBA, mass=float(d["mass_flap"]), contact=S_)
    jname = f"{name}_flap_hinge"
    jx = (f'<joint name="{jname}" type="hinge" axis="-1 0 0" range="0 {f(math.pi)}" limited="true" '
          f'frictionloss="{f(d["frictionloss"])}" damping="{f(d["damping"])}" solreflimit="{STOP_SOLREF}" '
          f'solimplimit="{STOP_SOLIMP}"/>')
    fb = f'<body name="{name}_flap" pos="{fv(o)}">{jx}{flap}</body>'
    xml = (f'<body name="{name}" pos="{fv(p0)}" quat="{fv(q0)}">\n  <freejoint name="{name}_free"/>\n  ' +
           "\n  ".join(bg) + "\n  " + fb + "\n</body>")
    w = lambda v: [float(x) for x in v]
    const = {
        "kind": "a7_tuck_box", "entity": name, "flap_entity": f"{name}_flap", "parts": [name, f"{name}_flap"],
        "up_axis": [0, 0, 1], "mass": mb + float(d["mass_flap"]), "material": "paperboard",
        "joint": {"name": jname, "type": "hinge", "units": "rad", "range": [0.0, math.pi], "q_closed": 0.0,
                  "axis_local": [-1, 0, 0], "pivot_local": w(o), "frictionloss": float(d["frictionloss"]),
                  "direction": "+q swings the flap's free edge out and up"},
        "interior": {"lo": [-W / 2 + t, -L / 2, t], "hi": [W / 2 - t, L / 2 - t, H - t]},
        "opening_y_local": -L / 2, "notch": {"w": nw, "d": nd},
        "aabb": [[-W / 2, -L / 2, 0.0], [W / 2, L / 2, H]],
        "params": {k: v for k, v in d.items()},
        "refs": ["grasp catalog card_tuck_box / deck_of_cards (playing_cards) [V-cit]", "estimates: a7_tuck_box doc"],
    }
    return ObjectParts(name=name, worldbody=xml, entities={name: [name], f"{name}_flap": [f"{name}_flap"]},
                       object_frames={name: name, f"{name}_flap": f"{name}_flap"}, constants={name: const},
                       hooks=[QHook(f"{name}_q", jname)])
