"""Flat-object grasps: flat, thin objects lying on a table (TV remote, phone, deck of cards, wallet,
book, plate, card, cutting board, laptop), sized from the object's geometry, closed on measured contacts.

    FAMILY = "flat"; GRASP_TYPES; VERSION; TUNE
    applicable(obj, intent) -> float               0 cannot .. 1 the natural human choice
    grasp_steps(obj, name, side, ctx, tune) -> api.GraspSteps

Modes (chosen from the bounding box of the catalog entry; every threshold is a TUNE entry, labelled chosen):

* "lateral" (implemented): the palm-down antipodal pinch ACROSS the slab's width, from above: the thumb pad on the
  near top edge (the side facing the shoulder), the index / middle / ring tips beside the far side face, closing in
  under its bottom edge; the two forces cross the section through its centre. It needs a width the hand spans
  (W <= span_max) and a side face the fingertips can press (H >= h_min). Feix 16 (lateral) is the closest taxonomy
  entry for a thumb-on-the-edge opposition of a thin object (Feix 2016 lists the phone / card side pinch there); the
  catalog's grasps lists name it for phone, wallet, deck of cards.
  1. Geometry: L x W x H from the scene's constants (the aabb: skills.slab.slab_dims); the thumb sits along the length
     so that the midpoint between the thumb and the fingers' centroid is over the object's centre (no torque about
     the opposition axis from gravity at rest).
  2. Hand shape: skills.slab.SlabShape(mode="diag") solved at construction (least squares over the finger / thumb
     posture and the wrist pose in the slab frame): thumb pad pushed in along the near top edge's normal at
     thumb_angle, fingertips tip_out outside the far side face, tip_z over the table, palm rather down.
  3. Approach: skills.reach.Reach to a standoff above, then SlabPinch's guarded descent: down until the fingertips
     touch the table (a thumb landing first on the near edge yields at thumb_yield_N, a force loop that may only open
     the thumb, never curl it past its preshape: thumb_seek_cap; a thumb still off the slab at the touch closes first:
     thumb_first).
  4. Closure: SlabPinch: the thumb becomes an anvil (posture fixed, thumb_press rad further), each long finger closes
     to F_finger (per-digit force loop, rate-capped), the arm keeps the fingertips light on the table. DONE when the
     thumb touches above thumb_z_frac x H and >= 2 fingers below finger_z_frac x H, each >= 0.3 N, for 0.2 s, after
     the "unload" (the seek depth wound back until the slab rises 3 mm, so the bench's Carry starts from the real hand).
  5. Hold: SlabForceHold keeps each finger's force goal (F_hold) through the bench's lift / shake / place; a grip lost
     with the slab lying on the table after it was carried is a set-down (rest_ok), not a drop. The family's transport
     is the bench's Carry with the trunk free (transport_trunk).
  6. Place: the bench's default (skills.transport.Place, level). Release: SlabRelease opens the hand (thumb off first)
     and withdraws up and back.
  Result (the grasp bench, R hand; results/grasp/flat/README.md): v0.3 tv_remote success 0/8 tuned, 4/20
  held out, held 3/8 and 9/20, grip / load ~8.4 (above the chosen human band 1.2-3: a partial, crushing-level grip);
  never tuned: pill organizer 3/8, pill cutter 4/8, deck of cards 0/8. A load-scaled grip (grip_mode "load") held 0/28.
* "edge" (opt-in via tune strategy="edge"; NOT working, applicable() = 0): slide the slab across the table until its
  near side overhangs the nearest table edge (SlabSlide: works, 184-208 mm in ~3.5 s on the remote, F_edge1-3), then
  take it with the fingers under the overhang and the thumb on top (EdgeGrasp + SlabShape mode "edge"): no reachable
  hand pose found yet for the seated body at the table's near edge (results/grasp/flat/README.md, edge section).

Pickup grasp vs task grasp: the lateral pinch is a PICKUP grasp. A task that needs a different functional grip (the
remote's thumb-on-top power grip, tv_remote rubric C1) runs a regrasp after it: GraspSteps.regrasp (API v1) is where
that goes; this module returns regrasp=None (no in-hand regrasp is implemented yet).

Left hand: SlabShape is designed for the right hand only (NotImplementedError for "L"); grasp_steps raises it (the
bench records it as not applicable).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.grasp import api

FAMILY = "flat"
VERSION = "0.4"            # 0.4: + strategy "edge" (opt-in, NOT working: slide yes, edge grasp no; defaults as 0.3);
                           # 0.3: grip scaled to load, push abort 15 mm; 0.2: span_max 0.065 / h_min 0.010;
                           # 0.1: span_max 0.10 / h_min 0.006 (phone, wallet benched and failed)
# Feix et al. 2016 GRASP taxonomy (hoigenbench.grasping TAXONOMY): 16 Lateral (thumb adducted against the side), the
# closest entry for the palm-down thumb-edge / fingertips-far-edge pinch of a thin object lying flat
GRASP_TYPES = [16, 22]
# the edge grasp (thumb pad on the top face, the finger pads under the overhang): closest Feix entry 22, parallel
# extension (the thumb against the flat fingers' pads across a thin object)
EDGE_FEIX = 22

TUNE = {
    # applicability (chosen): "flat" = thin, lying flat, larger than a precision object
    "h_max": 0.035,            # m, the object's height (smallest dimension) at most this
    "l_min": 0.06,             # m, its largest dimension at least this (smaller: the precision family)
    "w_min": 0.035,            # m, its width at least this and >= 1.5 x its height (narrower: a rod, the precision family)
    "span_max": 0.065,         # m, the width the lateral pinch spans (thumb pad to fingertips across the slab): the
                               # SlabShape design misses its thumb target by 7 mm at 47 / 63.5 mm (remote, deck), 17 at
                               # 71.6 (phone), 34 at 94 (wallet; v0.1 benched them at 0.10: 0/16)
    "h_min": 0.010,            # m, side face the fingertips can press (v0.1: 0.006; the 7.8 mm phone: 0/8, the hand
                               # met the table 75 N at the reach's end: the diag design has no room under a thin slab)
    # shape (skills.slab.SlabShape mode "diag"; the values of the remote's dev runs)
    "shape_kw": {"mode": "diag", "tip_z": 0.003, "hook_deg": 0.0, "w_hook": 0.3, "w_palm_down": 0.2,
                 "wrist_min_y": 0.0, "wrist_min_dz": 0.01, "thumb_angle": 45.0, "tip_out_diag": 0.008},
    "finger_dx": [0.012, 0.030, 0.048],     # m, index / middle / ring tips behind the thumb along the length
    "thumb_dx": None,          # m, thumb along the length from the centre (None: centre the thumb-finger midpoint)
    "finger_yaw_max": 0.0,     # deg: the fingers cross the slab turned up to this much toward the reach direction (0: off;
                               # 30 tried: held 2/16 vs 7/16 at 0)
    # reach
    "reach_up": 0.015, "reach_standoff": 0.04, "reach_lead": 0.02, "reach_arrive_m": 0.004, "reach_trunk": True,
    # closure and hold (N; SlabPinch / SlabForceHold)
    "pinch_kw": {"F_finger": 1.0, "thumb_press": 0.06, "thumb_z_frac": 0.3, "thumb_seek_cap": True, "thumb_first": True,
                 "unload": True, "finger_z_frac": 0.7},   # 0.7: fingers below the top rounded edge (v0.2: 0.5)
    "F_hold": 1.2,             # N per finger in the hold (grip_mode "fixed" only)
    # grip scaled to the load (grip_mode "load", opt-in): the pads' total normal force N = sf x L / mu,
    # L = m (g + a) the weight plus the inertial load of the transport, split half to the thumb (an anvil: it reacts
    # the fingers) and half over the three fingers. People hold a lifted object with a grip a safety margin above the
    # slip limit, 10-40 % of the grip force (Westling & Johansson 1984, Exp Brain Res 53:277; Johansson & Westling 1984,
    # Exp Brain Res 56:550), and scale the grip with the inertial load of arm movements (Flanagan & Wing 1997,
    # J Neurosci 17:1519). Chosen here: margin 40 % (sf = 1 / (1 - 0.4)), a = 3 m/s^2 (the bench's moves peak ~2),
    # mu = 0.8 (a person's estimate; dry skin on plastic or glass 0.5-1.5, hoigenbench/sim/hand.py), never below
    # grip_floor_N per finger (a light touch the force loops can hold and the contact test counts).
    # MEASURED (tv_remote, the grasp bench): "load" holds 0 of 28 (N_total / weight 2.7: the remote slides
    # out of this pinch in the first centimetre of the lift: its contacts sit on the upper half of rounded side faces);
    # with mu 0.4 (ratio ~5.4) 1 of 16; "fixed" (1.0-1.2 N per finger + the thumb anvil, ratio ~8.4) 12 of 28.
    # The default stays "fixed" (a crushing-level, partial grip) until the grip geometry changes.
    "grip_mode": "fixed", "grip_sf": 1.0 / (1.0 - 0.4), "grip_a": 3.0, "grip_mu": 0.8, "grip_floor_N": 0.25,
    "grip_thumb_press": 0.0,   # rad the thumb anvil presses past its touch in load mode (fixed mode: pinch_kw thumb_press)
    # no pushing around (the no-pushing rule): the attempt aborts once the object has moved this far (m) from
    # where it lay before the reach, before the pads close (also across the reach retry)
    "push_max_m": 0.015,
    # strategy: None = by geometry (mode()); "lateral" | "edge" forces one (the edge strategy: slide to the table edge,
    # fingers under the overhang, thumb on top; SlabSlide + EdgeGrasp)
    "strategy": None,
    "edge_overhang": 0.018,    # m the slab's near side is slid past the table edge (< half its width: it stays on)
    "edge_overhang_frac": 0.38,  # ... at most this fraction of its width across the edge
    "edge_shape_kw": {"w_palm_up": 5.0, "edge_thumb": "edge", "thumb_angle": 45.0, "edge_in_f": 0.005},
    "edge_grasp_kw": {},       # EdgeGrasp arguments
    "slide_kw": {},            # SlabSlide arguments
    # cage from below once lifted (SlabForceHold cage_*; None = off): the fingers curl cage_curl rad further when the
    # object is cage_lift_m up, the thumb eases cage_thumb_ease rad
    "cage_lift_m": None, "cage_curl": 0.35, "cage_T": 0.5, "cage_thumb_ease": 0.0,
    "cage_relax": False,       # once caged, the fingers' goal drops to the load-scaled grip (grip_goals)
    # after the grasp (chosen): lift the object off the table by liftoff_dz in liftoff_T s (0 = none) before the bench's
    # lift; transport_T_min: the family's transport takes at least this long for every bench move (None = the bench's T)
    "liftoff_dz": 0.0, "liftoff_T": 0.8,
    "transport_T_min": None,
    "transport_trunk": True,   # the family's transport lets the trunk help (Carry trunk=True)
    # extra Carry arguments for the family's transport (opt-in; {} = unchanged), e.g. {"cmd_slew": 0.1,
    # "soften_keep_out": true}: the arm's one-tick step when the per-tick IK leaves a table keep-out
    # threw the caliper-held remote out of the hand at the start of the bench lift
    "transport_kw": {},
    # closure: None = the one-sided lateral pinch (SlabPinch, the default); "caliper" (opt-in) = the
    # two-sided caliper (SlabShape mode "caliper" + skills.slab.SlabCaliper): the thumb pad beside the near side face,
    # the finger pads beside the far one at one height, approached and closed from both sides with equal and opposite
    # force goals ramped together, the arm compliant across the slab, no-push abort as push_max_m. With it, mode()
    # accepts slabs up to caliper_span_max wide and caliper_h_min high (phone, wallet; chosen: the hand spans 160 mm
    # thumb pad to middle pad).
    "closure": None,
    "caliper_span_max": 0.10, "caliper_h_min": 0.006,
    # the caliper's hand shape: the lateral pinch's "diag" design (its reach is the one that works: the remote reached
    # and held 4/4) opened by caliper_open m on each side: the thumb pad thumb_pad_off off the near top
    # edge, the fingertips tip_out_diag outside the far face, so neither side lands on the slab in the descent.
    # SlabShape mode "caliper" (side faces, one height) is the alternative; its designs put the thumb over the
    # slab or a joint inside it on the remote / deck (a clearance probe), so it is not the default.
    "caliper_finger_dx": None,  # m, finger offsets (None: finger_dx)
    # m added to the design's offsets (an opened thumb TARGET is not reached, the design's thumb error
    # grew by about the opening, 16-18 mm, and the thumb still landed on the edge)
    "caliper_open": 0.004, "caliper_open_thumb": 0.0,
    # deg: the thumb pad's place on the near edge (None: shape_kw's 45; 20 tried, see above)
    "caliper_thumb_angle": None,
    # rad: the thumb held this far back (extended) along its flexion vector (cmc 0.5, mcp 0.6, ip 1.0) in the
    # preshape, the reach and the descent; SlabCaliper's approach then closes it onto the slab with the fingers
    "caliper_thumb_retract": 0.35,
    "caliper_shape_kw": None,   # None: shape_kw opened by caliper_open; or a SlabShape kw dict (e.g. {"mode": "caliper"})
    # grip (chosen): summed pad normal force = caliper_grip_ratio x weight (AUTHORING 7.4's derived human band for
    # K.grip_load is 4.5-6.2), half on the thumb, half over the fingers; each finger at least grip_floor_N
    "caliper_grip_ratio": 4.8,
    "caliper_kw": {},          # SlabCaliper arguments
    # the thumb once the caliper has grasped (opt-in): "force" keeps its force loop through the unload and
    # the hold; "anvil" freezes its command (SlabCaliper thumb_hold, the hold without a thumb goal), the fingers' loops
    # squeeze against it as in the lateral pinch's hold
    "caliper_thumb_hold": "force",
    # extra SlabShape keywords merged over the caliper's shape (opt-in; {} = unchanged), e.g. {"mid_frac": 0.5}:
    # the thumb and finger pads on the side faces at mid height instead of the 45 deg near top edge (SlabShape mid_*)
    "caliper_shape_extra": {},
    # the caliper's own place (opt-in; None = the bench's default place, protocol.place_steps): Place arguments,
    # e.g. {"obj_integrate": false}: the arm plays the captured hand-slab transform instead of chasing a slab that slips
    # in the hand (Carry / Place's option; with the integral on the wrist followed the slipping slab and pulled
    # the pads off it in the place)
    "caliper_place_kw": None,
}


def _box(obj: dict) -> dict:
    d = api.dims(obj)
    ex, ey, ez = d["size"]
    return {"L": max(ex, ey), "W": min(ex, ey), "H": ez, "x_long": ex >= ey, "lo": d["lo"], "hi": d["hi"]}


def mode(obj: dict, tune: dict | None = None) -> str | None:
    """"lateral" | "edge" | None (not a flat object for this family)."""
    T = {**TUNE, **(tune or {})}
    sup = obj.get("support") or {}
    if not obj.get("parts") or sup.get("pose", "upright") != "flat":
        return None
    b = _box(obj)
    if b["H"] > T["h_max"] or b["L"] < T["l_min"] or b["W"] < max(T["w_min"], 1.5 * b["H"]):
        return None
    if b["W"] <= T["span_max"] and b["H"] >= T["h_min"] and b["x_long"]:
        return "lateral"
    if (T.get("closure") == "caliper" and b["W"] <= T["caliper_span_max"] and b["H"] >= T["caliper_h_min"]
            and b["x_long"]):
        return "lateral"                        # the caliper spans wider, lower slabs (opt-in)
    return "edge"


def applicable(obj: dict, intent: str = "lift-hold-place") -> float:
    m = mode(obj)
    if m != "lateral":
        return 0.0                              # "edge" (wide slabs, sheets): not implemented
    it = api.norm_intent(intent)
    feix = api.feix_types(obj)
    base = 0.8 if (16 in feix or 22 in feix) else 0.6
    # a pickup grasp only: a task grip held while pressing / using the object needs a regrasp (not implemented)
    if it in ("press_while_held", "tool_use", "rotate_in_hand", "pour", "insert"):
        base *= 0.5
    return float(base)


def grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict) -> api.GraspSteps:
    T = {**TUNE, **(tune or {})}
    m = T["strategy"] or mode(obj, T)
    if side not in ("R", "L"):
        raise ValueError(f"flat: side {side!r}")
    if m == "lateral" and T.get("closure") == "caliper":
        return _caliper(obj, name, side, ctx, T)
    if m == "lateral":
        return _lateral(obj, name, side, ctx, T)
    if m == "edge":
        return _edge(obj, name, side, ctx, T)
    raise NotImplementedError(f"flat: mode {m!r} for {obj.get('name')!r} is not implemented")


def _finger_yaw(o, shoulder, phi_max: float) -> float:
    """The design's finger_yaw (deg, |.| <= phi_max): the fingers' world direction (design frame: (sin phi, -cos phi, 0),
    near edge +y, flipped toward the shoulder as SlabShape.flip does) closest to the reach direction (shoulder -> object,
    horizontal): a slab lying turned by the start's yaw is pinched with the hand turned less (before: the
    +-25-29 deg yaw starts failed the reach or lost the slab in the shake)."""
    R = np.asarray(o.R, float)
    pos = np.asarray(o.pos, float)
    F = np.eye(3) if float(R[:, 1] @ (shoulder - pos)) >= 0.0 else np.diag([-1.0, -1.0, 1.0])
    d = pos - shoulder
    d[2] = 0.0
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    best, best_c = 0.0, -2.0
    for ph in np.arange(-phi_max, phi_max + 0.5, 1.0):
        a = np.radians(ph)
        f = R @ F @ np.array([np.sin(a), -np.cos(a), 0.0])
        f[2] = 0.0
        c = float(f @ d) / max(float(np.linalg.norm(f)), 1e-9)
        if c > best_c + 1e-9 or (abs(c - best_c) <= 1e-9 and abs(ph) < abs(best)):
            best, best_c = float(ph), c
    return best


def grip_goals(obj: dict, tune: dict | None = None) -> dict:
    """The load-scaled grip (see TUNE grip_*): {L_N, N_total, F_finger (each of 3), F_thumb, ratio (N_total / weight)}."""
    T = {**TUNE, **(tune or {})}
    m = float(obj.get("mass") or 0.1)
    g = 9.81
    L = m * (g + float(T["grip_a"]))
    N = float(T["grip_sf"]) * L / float(T["grip_mu"])
    Ff = max(float(T["grip_floor_N"]), N / 2.0 / 3.0)
    return {"L_N": L, "N_total": N, "F_finger": Ff, "F_thumb": 3.0 * Ff, "ratio": 6.0 * Ff / (m * g)}


def _lateral(obj, name, side, ctx, T):
    from hoigenbench.skills.executor import Retry, Step
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.slab import SlabForceHold, SlabPinch, SlabRelease, SlabShape, slab_dims
    o = ctx.scene.obj(name)
    d = slab_dims(o)
    c = dict(getattr(o, "extra", None) or {})
    cx = 0.0
    if "aabb" in c:                             # the slab's centre along its length (catalog frames are centred)
        cx = 0.5 * (float(c["aabb"][0][0]) + float(c["aabb"][1][0]))
    fdx = [float(v) for v in T["finger_dx"]]
    sh = "RightArm" if side == "R" else "LeftArm"
    shoulder = np.asarray(ctx.obs["link_pos"][ctx.info["link_names"].index(sh)], float)
    skw = dict(T["shape_kw"])
    phi = float(skw.get("finger_yaw", 0.0))
    if T["finger_yaw_max"]:
        phi = _finger_yaw(o, shoulder, float(T["finger_yaw_max"]))
        skw["finger_yaw"] = phi
    thumb_dx = T["thumb_dx"]
    if thumb_dx is None:
        # the thumb-finger midpoint over the centre: the fingers' centroid sits at thumb + W tan(phi) - mean(dx) / cos(phi)
        ph = np.radians(phi)
        thumb_dx = -0.5 * (d["W"] * np.tan(ph) - float(np.mean(fdx)) / max(np.cos(ph), 0.3))
        if side == "L":                         # the mirror: the left hand's fingers lie on the slab's +x side of its thumb
            thumb_dx = -0.5 * (d["W"] * np.tan(ph) + float(np.mean(fdx)) / max(np.cos(ph), 0.3))
    shape = SlabShape(ctx, side, name, thumb_x=cx + float(thumb_dx), finger_dx=tuple(fdx), **skw)
    shape.shoulder = shoulder
    hold = f"{side}_flat_hold"
    pkw = dict(T["pinch_kw"])
    F_hold = float(T["F_hold"])
    gg = None
    if T["grip_mode"] == "load":
        gg = grip_goals(obj, T)
        pkw["F_finger"] = gg["F_finger"]
        pkw["thumb_press"] = float(T["grip_thumb_press"])
        pkw.setdefault("contact_N", min(0.3, 0.8 * gg["F_finger"]))
        F_hold = gg["F_finger"]
    if T["push_max_m"]:
        pkw.setdefault("slide_fail_m", float(T["push_max_m"]))
        pkw.setdefault("slide_xy0", [float(v) for v in np.asarray(o.pos, float)[:2]])
    steps = [
        Step(f"{side}_flat_reach", Reach(side, goal=lambda cc: shape.wrist_for(cc.scene.obj(name), up=T["reach_up"]),
                                         shape=shape, size=d["W"], trunk=bool(T["reach_trunk"]), obj=name,
                                         standoff=T["reach_standoff"], lead=T["reach_lead"],
                                         arrive_m=T["reach_arrive_m"]),
             lane=side, on_fail=Retry(f"{side}_flat_reach", max=1)),
        # no retry after a failed pinch: the re-reach starts from the slab and dragged it 41-48 mm)
        Step(f"{side}_flat_pinch", SlabPinch(side, name, shape, **pkw), lane=side,
             after=f"{side}_flat_reach", overlap_s=0.1),
        Step(hold, SlabForceHold(side, name, shape, F_finger=F_hold, rest_ok=True, cage_lift_m=T["cage_lift_m"],
                                 cage_curl=float(T["cage_curl"]), cage_T=float(T["cage_T"]),
                                 cage_thumb_ease=float(T["cage_thumb_ease"]),
                                 cage_F_after=(grip_goals(obj, T)["F_finger"] if T["cage_relax"] else None)),
             lane=f"{side}_hand",
             after=f"{side}_flat_pinch", until=api.hold_until(name)),
    ]

    if T["liftoff_dz"]:
        from hoigenbench.skills.kin import Pose
        from hoigenbench.skills.transport import Carry
        from hoigenbench.grasp.protocol import TOL_DEG, TOL_M

        def liftoff_goal(cc, _k=f"flat_liftoff_goal_{name}"):
            if _k not in cc.blackboard:
                oo = cc.scene.obj(name)
                cc.blackboard[_k] = Pose(np.asarray(oo.pos, float) + np.array([0.0, 0.0, float(T["liftoff_dz"])]),
                                         np.asarray(oo.R, float).copy())
            return cc.blackboard[_k]
        steps.append(Step(f"{side}_flat_liftoff", Carry(side, name, goal=liftoff_goal, T=float(T["liftoff_T"]), hold_T=0.0,
                                                        tol_m=TOL_M, tol_deg=TOL_DEG),
                          lane=side, after=f"{side}_flat_pinch"))

    transport = None
    if T["transport_T_min"] or T["transport_trunk"]:
        from hoigenbench.grasp.protocol import TOL_DEG, TOL_M
        from hoigenbench.skills.transport import Carry as _Carry

        def transport(n, goal, *, after, T=None, hold_T=0.0, _TU=T):
            Tq = max(float(T), float(_TU["transport_T_min"] or 0.0)) if T else None
            return Step(n, _Carry(side, name, goal=goal, T=Tq, hold_T=hold_T, tol_m=TOL_M, tol_deg=TOL_DEG,
                                  trunk=bool(_TU["transport_trunk"]),
                                  **dict(_TU.get("transport_kw") or {})), lane=side, after=after)

    def release(after):
        return [Step(f"{side}_flat_release", SlabRelease(side, name, shape), lane=side, after=after,
                     when=api.step_over(hold))]

    return api.GraspSteps(steps, hold, release, grasp_type=16, shape=shape, transport=transport,
                          meta={"mode": "lateral", "L": round(d["L"], 4), "W": round(d["W"], 4), "H": round(d["H"], 4),
                                "thumb_x": round(shape.thumb_x, 4), "finger_yaw": round(shape.finger_yaw, 1),
                                "design": shape.report.get("cost"),
                                "thumb_err_mm": shape.report.get("thumb_err_mm"),
                                "grip": ({k: round(v, 3) for k, v in gg.items()} if gg else {"F_finger": F_hold}),
                                "tips_err_mm": shape.report.get("tips_err_mm")})


def caliper_grip(obj: dict, tune: dict | None = None, n_fingers: int = 3) -> dict:
    """The caliper's grip goals (chosen, see TUNE caliper_grip_ratio): {N_total, F_thumb, F_finger, ratio}."""
    T = {**TUNE, **(tune or {})}
    m = float(obj.get("mass") or 0.1)
    N = float(T["caliper_grip_ratio"]) * m * 9.81
    Ff = max(float(T["grip_floor_N"]), 0.5 * N / n_fingers)
    return {"N_total": 2.0 * n_fingers * Ff, "F_thumb": n_fingers * Ff, "F_finger": Ff,
            "ratio": 2.0 * n_fingers * Ff / (m * 9.81)}


def _caliper(obj, name, side, ctx, T):
    """The two-sided caliper (opt-in closure="caliper"): Reach to reach_up over the design pose, SlabCaliper (seek to
    the design height, approach from both sides, equal and opposite force ramps, arm compliant across the slab),
    SlabForceHold with the thumb's force goal too; the family's transport and release as the lateral pinch's."""
    from hoigenbench.skills.executor import Retry, Step
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.slab import SlabCaliper, SlabForceHold, SlabRelease, SlabShape, slab_dims
    o = ctx.scene.obj(name)
    d = slab_dims(o)
    c = dict(getattr(o, "extra", None) or {})
    cx = 0.5 * (float(c["aabb"][0][0]) + float(c["aabb"][1][0])) if "aabb" in c else 0.0
    fdx = [float(v) for v in (T["caliper_finger_dx"] or T["finger_dx"])]
    sh = "RightArm" if side == "R" else "LeftArm"
    shoulder = np.asarray(ctx.obs["link_pos"][ctx.info["link_names"].index(sh)], float)
    thumb_dx = (0.5 if side == "R" else -0.5) * float(np.mean(fdx))     # thumb-finger midpoint over the centre
    if T["caliper_shape_kw"] is None:
        skw = dict(T["shape_kw"])
        g = float(T["caliper_open"])
        skw["thumb_pad_off"] = float(skw.get("thumb_pad_off", 0.006)) + float(T["caliper_open_thumb"])
        skw["tip_out_diag"] = float(skw.get("tip_out_diag", 0.006)) + g
        if T["caliper_thumb_angle"] is not None:
            skw["thumb_angle"] = float(T["caliper_thumb_angle"])
    else:
        skw = dict(T["caliper_shape_kw"])
    skw.update(dict(T.get("caliper_shape_extra") or {}))
    shape = SlabShape(ctx, side, name, thumb_x=cx + thumb_dx, finger_dx=tuple(fdx), **skw)
    shape.shoulder = shoulder
    rt = float(T["caliper_thumb_retract"] or 0.0)
    if rt:                                      # the thumb held back in every hand posture the reach and seek use
        for qd in (shape.q_pre, shape.q_open, shape.q_closed):
            for j, w in (("thumb_cmc_flex", 0.5), ("thumb_mcp_flex", 0.6), ("thumb_ip_flex", 1.0)):
                k = f"{side}_{j}"
                if k in qd:
                    qd[k] -= w * rt
    gg = caliper_grip(obj, T)
    ckw = {"F_finger": gg["F_finger"], "F_thumb": gg["F_thumb"], "seek_depth": float(T["reach_up"]),
           "slide_fail_m": float(T["push_max_m"] or 1.0), "slide_xy0": [float(v) for v in np.asarray(o.pos, float)[:2]],
           "contact_N": min(0.25, 0.8 * gg["F_finger"]), "thumb_hold": str(T["caliper_thumb_hold"]),
           **dict(T["caliper_kw"])}
    F_thumb_hold = None if ckw["thumb_hold"] == "anvil" else gg["F_thumb"]
    hold = f"{side}_flat_hold"
    steps = [
        Step(f"{side}_flat_reach", Reach(side, goal=lambda cc: shape.wrist_for(cc.scene.obj(name), up=T["reach_up"]),
                                         shape=shape, size=d["W"], trunk=bool(T["reach_trunk"]), obj=name,
                                         standoff=T["reach_standoff"], lead=T["reach_lead"],
                                         arrive_m=T["reach_arrive_m"]),
             lane=side, on_fail=Retry(f"{side}_flat_reach", max=1)),
        Step(f"{side}_flat_pinch", SlabCaliper(side, name, shape, **ckw), lane=side,
             after=f"{side}_flat_reach", overlap_s=0.1),
        Step(hold, SlabForceHold(side, name, shape, F_finger=gg["F_finger"], F_thumb=F_thumb_hold, rest_ok=True,
                                 **({} if T["cage_lift_m"] is None else       # the cage keys reach the caliper
                                    {"cage_lift_m": T["cage_lift_m"], "cage_curl": float(T["cage_curl"]),
                                     "cage_T": float(T["cage_T"]), "cage_thumb_ease": float(T["cage_thumb_ease"])})),
             lane=f"{side}_hand", after=f"{side}_flat_pinch", until=api.hold_until(name)),
    ]
    transport = None
    if T["transport_T_min"] or T["transport_trunk"]:
        from hoigenbench.grasp.protocol import TOL_DEG, TOL_M
        from hoigenbench.skills.transport import Carry as _Carry

        def transport(n, goal, *, after, T=None, hold_T=0.0, _TU=T):
            Tq = max(float(T), float(_TU["transport_T_min"] or 0.0)) if T else None
            return Step(n, _Carry(side, name, goal=goal, T=Tq, hold_T=hold_T, tol_m=TOL_M, tol_deg=TOL_DEG,
                                  trunk=bool(_TU["transport_trunk"]),
                                  **dict(_TU.get("transport_kw") or {})), lane=side, after=after)

    def release(after):
        return [Step(f"{side}_flat_release", SlabRelease(side, name, shape), lane=side, after=after,
                     when=api.step_over(hold))]

    place = None
    if T.get("caliper_place_kw") is not None:
        from hoigenbench.skills.transport import Place as _Place

        def place(n, spot_xy, yaw_deg, *, after, _kw=dict(T["caliper_place_kw"])):
            return [Step(n, _Place(side, name, spot_xy=[float(spot_xy[0]), float(spot_xy[1])], trunk=False, **_kw),
                         lane=side, after=after, overlap_s=0.2)]   # as protocol.place_steps, plus the Place keywords

    return api.GraspSteps(steps, hold, release, grasp_type=16, shape=shape, transport=transport, place=place,
                          meta={"mode": "lateral", "closure": "caliper", "L": round(d["L"], 4), "W": round(d["W"], 4),
                                "H": round(d["H"], 4), "thumb_x": round(shape.thumb_x, 4),
                                "design": shape.report.get("cost"), "thumb_err_mm": shape.report.get("thumb_err_mm"),
                                "tips_err_mm": shape.report.get("tips_err_mm"),
                                "grip": {k: round(v, 3) for k, v in gg.items()}})


def _edge(obj, name, side, ctx, T):
    """The edge strategy: the lateral pinch's reach and seek put the fingertips beside the far side face; SlabSlide
    pushes the slab across the table until its near side overhangs the nearest table edge; EdgeGrasp then takes it
    with the fingers under the overhang and the thumb on top (support from below)."""
    from hoigenbench.skills.executor import Retry, Step
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.slab import EdgeGrasp, SlabForceHold, SlabRelease, SlabShape, SlabSlide, slab_dims
    o = ctx.scene.obj(name)
    d = slab_dims(o)
    c = dict(getattr(o, "extra", None) or {})
    cx = 0.5 * (float(c["aabb"][0][0]) + float(c["aabb"][1][0])) if "aabb" in c else 0.0
    sh = "RightArm" if side == "R" else "LeftArm"
    shoulder = np.asarray(ctx.obs["link_pos"][ctx.info["link_names"].index(sh)], float)
    fdx = [float(v) for v in T["finger_dx"]]
    push = dict(T["shape_kw"])
    shape = SlabShape(ctx, side, name, thumb_x=cx + (0.5 if side == "R" else -0.5) * float(np.mean(fdx)),
                      finger_dx=tuple(fdx), **push)
    shape.shoulder = shoulder
    ov = float(min(T["edge_overhang"], T["edge_overhang_frac"] * d["W"]))
    eshape = SlabShape(ctx, side, name, thumb_x=cx, mode="edge", edge_overhang=ov, **dict(T["edge_shape_kw"]))
    eshape.shoulder = shoulder
    xy0 = [float(v) for v in np.asarray(o.pos, float)[:2]]
    pkw = dict(T["pinch_kw"])
    pkw.pop("unload", None)
    skw = {**{k: v for k, v in pkw.items() if k in ("F_finger", "thumb_seek_cap", "thumb_first", "table_N", "seek_mm_s",
                                                         "seek_max", "thumb_yield_N")},
           "slide_xy0": xy0, "slide_fail_m": float(T["push_max_m"]), "overhang": ov, **dict(T["slide_kw"])}
    gg = grip_goals(obj, T)
    F_hold = gg["F_finger"] if T["grip_mode"] == "load" else float(T["F_hold"])
    ekw = {"push_max_m": float(T["push_max_m"]), **dict(T["edge_grasp_kw"])}
    if T["grip_mode"] == "load":
        ekw.setdefault("F_finger", gg["F_finger"])
        ekw.setdefault("contact_N", min(0.3, 0.8 * gg["F_finger"]))
    hold = f"{side}_flat_hold"
    steps = [
        Step(f"{side}_flat_reach", Reach(side, goal=lambda cc: shape.wrist_for(cc.scene.obj(name), up=T["reach_up"]),
                                         shape=shape, size=d["W"], trunk=bool(T["reach_trunk"]), obj=name,
                                         standoff=T["reach_standoff"], lead=T["reach_lead"],
                                         arrive_m=T["reach_arrive_m"]),
             lane=side, on_fail=Retry(f"{side}_flat_reach", max=1)),
        Step(f"{side}_flat_slide", SlabSlide(side, name, shape, **skw), lane=side, after=f"{side}_flat_reach",
             overlap_s=0.1),
        Step(f"{side}_flat_edge", EdgeGrasp(side, name, eshape, **ekw), lane=side, after=f"{side}_flat_slide"),
        Step(hold, SlabForceHold(side, name, eshape, F_finger=F_hold, rest_ok=True), lane=f"{side}_hand",
             after=f"{side}_flat_edge", until=api.hold_until(name)),
    ]
    transport = None
    if T["transport_trunk"] or T["transport_T_min"]:
        from hoigenbench.grasp.protocol import TOL_DEG, TOL_M
        from hoigenbench.skills.transport import Carry as _Carry

        def transport(n, goal, *, after, T=None, hold_T=0.0, _TU=T):
            Tq = max(float(T), float(_TU["transport_T_min"] or 0.0)) if T else None
            return Step(n, _Carry(side, name, goal=goal, T=Tq, hold_T=hold_T, tol_m=TOL_M, tol_deg=TOL_DEG,
                                  trunk=bool(_TU["transport_trunk"]),
                                  **dict(_TU.get("transport_kw") or {})), lane=side, after=after)

    def release(after):
        return [Step(f"{side}_flat_release", SlabRelease(side, name, eshape), lane=side, after=after,
                     when=api.step_over(hold))]

    return api.GraspSteps(steps, hold, release, grasp_type=EDGE_FEIX, shape=eshape, transport=transport,
                          meta={"mode": "edge", "L": round(d["L"], 4), "W": round(d["W"], 4), "H": round(d["H"], 4),
                                "overhang": round(ov, 4), "edge_design": eshape.report.get("cost"),
                                "grip": {k: round(v, 3) for k, v in gg.items()} if T["grip_mode"] == "load" else
                                {"F_finger": F_hold}})
