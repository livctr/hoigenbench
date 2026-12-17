"""cereal_milk rubric (ADL-033): source/rubric.md implemented
on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Reads the scene (e6_cereal_box, e6_milk_jug): the inner bag's top as
a rigid fold-over closure (part `liner` of the box, extra/liner_q, rad, 0 = closed; text.md adaptation
1), the cereal and milk particles (log `particles`, split by constants["planned_particles"]: index ranges and the
volume each particle stands for), the jug cap (object "jug_cap"), the bowl, and the box with its flap
(extra/cereal_box_q). Judgment calls: source/rubric.md section 6.
Chain policy: the end states X3-X6 are the ADL's success criteria; manner items never gate an event.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BOWL, BOX, JUG, CAP, LINER = "bowl", "cereal_box", "jug", "jug_cap", "liner"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
FLAP_OPEN_DEG, FLAP_SHUT_DEG = 90.0, 15.0     # chosen
TOUCH_S = 0.5                  # chosen: a hand on the part within 0.5 s of its change
LINER_OPEN_DEG, LINER_SHUT_DEG = 90.0, 15.0   # chosen (the flap's thresholds): the bag's top folded open / shut
FILL_BAND = (0.20, 0.40, 0.60, 0.90)    # chosen: "about half" the bowl's volume (cereal bulk volume / bowl volume)
MILK_BAND = (30.0, 80.0, 250.0, 400.0)  # estimate: mL in the bowl (a 1/2 cup = 120 mL serving)
POUR_TILT_DEG = 60.0           # chosen: the box tilted > 60 deg (cereal) / the jug > 45 deg (milk) within 3 s before
JUG_TILT_DEG = 45.0            # chosen
POUR_BACK_S = 3.0              # chosen
CAP_OFF_M = 0.02               # chosen: the cap >= 2 cm above its seat or off the neck's footprint
CAP_SEAT_M = 0.005             # chosen: recapped = within 5 mm of its seated place in the jug's frame, no hand 0.5 s
# Task v10 (TIGHTENING): "recapped" = SCREWED ON, not only placed. A cap resting on the thread start
# sits h_free - h_seat = 3.47 mm above its seat, inside CAP_SEAT_M, so a placed cap passed E8 / X6. Now also: the thread
# engaged (extra/jug_cap_thread_engaged) at an unscrew angle within the thread's seat window (extra/jug_cap_thread_angle
# <= SEAT_PHI_DEG: bottle.py breakaway_deg, where the thread friction rises to the seat torque), and the cap's pose agreeing
# (within SEATED_POSE_M of its seated place: rejects a logged angle the pose does not show).
SEAT_PHI_DEG = 20.0            # derived: hoigenbench/sim/objects/bottle.py DEFAULTS breakaway_deg (the seat window); 180 deg = free
SEATED_POSE_M = 0.0015         # chosen: drink_water SEAT_TOL_M (1.5 mm); a cap resting unscrewed on the thread start is 3.47 mm up
SPILL_FULL, SPILL_ZERO = 0.05, 0.20     # chosen: share of the poured particles ending outside the bowl
POUR_W_FULL, POUR_W_ZERO = 200.0, 600.0 # chosen: the box's peak turn rate while pouring (deg/s): a steady pour (tipping it over in ~1 s peaks ~190)
BOWL_MOVE_FULL, BOWL_MOVE_ZERO = 0.02, 0.06   # chosen
GRIP_FRAC = 0.9                # chosen: held on >= 90 % of the pouring frames
JUG_IMPACT_FULL, JUG_IMPACT_ZERO = 40.0, 100.0   # chosen: peak jug-table force when set down (a 2 kg jug)
TIME_FULL, TIME_ZERO = 45.0, 90.0       # estimate (no timed study found) / chosen
HOLD_S = 0.2                   # chosen (kit)
OBJ_TOUCH_N = K.OBJ_TOUCH_N    # chosen (kit)
# Task v3: "a hand on" a light hinged lid is read at a per-part force, not at the kit's 0.5 N body-touch
# default (a 5 g flap on a 0.002 N m crease cannot carry 0.5 N while it turns). Per part: LIGHT_FACTOR x (hinge
# friction / the part's longest lever) = the smallest hand force that can turn it, halved; never below OBJ_TOUCH_N.
LID_FRICTION_NM = 0.002        # derived: task.yaml box hinge frictionloss; the bag top's is the same (e6_cereal.py)
FLAP_LEVER_M = 0.100           # derived: task.yaml flap, 100 mm from its hinge to its tuck edge
LINER_LEVER_M = 0.085          # derived: e6_cereal.py BOX_DEFAULTS liner length (constants liner.size[1])
LIGHT_FACTOR = 0.5             # chosen (no source): half the quasi-static turning force, for the 60 Hz sampling of a soft contact
PART_TOUCH_N = {f"{BOX}_part": max(OBJ_TOUCH_N, LIGHT_FACTOR * LID_FRICTION_NM / FLAP_LEVER_M),      # 0.010 N
                LINER: max(OBJ_TOUCH_N, LIGHT_FACTOR * LID_FRICTION_NM / LINER_LEVER_M)}             # 0.0118 N
BOWL_PROFILE = ((0.006, 0.046), (0.053, 0.0795))   # derived: catalog bowl round_profile (z, r) points (YCB bowl)
HEAP_M = 0.03                  # chosen: a heap up to 3 cm above the rim still counts as in the bowl


# ---- helpers -------------------------------------------------------------------------------------------------------
def hands(sides=("R", "L")):
    return [l for s in sides for l in K.hand(s).links]


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def hand_on(ctx, ents) -> np.ndarray:
    """(T,) a hand link touching one of `ents`: light lids at their own threshold (PART_TOUCH_N, task v3), every
    other entity at the kit's body-touch default. Only hand links count, so nothing else can open a lid 'by a hand'."""
    out = np.zeros(ctx.T, bool)
    for e in ents:
        out |= K.touching(ctx, hands(), [e], threshold=PART_TOUCH_N.get(e))
    return out


def by_hand_start(ctx, cond, ents, after=None):
    touch = recent(hand_on(ctx, ents), B.n_frames(TOUCH_S, ctx.hz))
    s0, _ = B.runs(cond)
    for s in s0:
        if (after is None or s > after) and touch[s]:
            return int(s)
    return None


def pp(ctx) -> dict:
    return ctx.C.get("planned_particles") or {}


def particles(ctx, group: str) -> np.ndarray:
    def build():
        a = ctx.log.arrays.get("particles")
        if a is None or np.size(a) == 0:
            raise KeyError("log has no particles (the planned cereal / milk)")
        P = np.asarray(a, np.float64).reshape(ctx.T, -1, 3)
        lo, hi = pp(ctx)[group]
        return P[:, lo:hi]
    return ctx.memo(("A4.P", group), build)


def in_bowl(ctx, group: str) -> np.ndarray:
    """(T, n) particle inside the bowl's interior (bowl frame, frustum from the catalog profile, + a heap)."""
    def build():
        P = particles(ctx, group)
        pb, qb = K.obj_pose(ctx, BOWL)
        n = P.shape[1]
        L = K.S.qinvrot(np.repeat(qb[:, None], n, 1).reshape(-1, 4), (P - pb[:, None]).reshape(-1, 3)).reshape(P.shape)
        (z0, r0), (z1, r1) = BOWL_PROFILE
        z = L[..., 2]
        rmax = r0 + (np.clip(z, z0, z1) - z0) * (r1 - r0) / (z1 - z0)
        # AUTHORING 14 hole 22: a particle still inside a source (the box, the jug) is never in the bowl
        return (z >= z0 - 0.002) & (z <= z1 + HEAP_M) & (np.hypot(L[..., 0], L[..., 1]) <= rmax) & ~in_source(ctx, group)
    return ctx.memo(("A4.inbowl", group), build)


def in_source(ctx, group: str, grow: float = 0.0) -> np.ndarray:
    """(T, n) particle inside the cereal box's interior (interior_local) or the jug's box (its aabb), each in its own
    frame (the box: its inner cavity; grown by `grow` m; AUTHORING 14 hole 22)."""
    def build():
        P = particles(ctx, group)
        n = P.shape[1]
        out = np.zeros(P.shape[:2], bool)
        for ent, key in ((BOX, "interior_local"), (JUG, "aabb")):
            c = K.obj_const(ctx, ent)
            if key not in c:
                continue
            lo, hi = np.asarray(c[key], float)
            po, qo = K.obj_pose(ctx, ent)
            L = K.S.qinvrot(np.repeat(qo[:, None], n, 1).reshape(-1, 4), (P - po[:, None]).reshape(-1, 3)).reshape(P.shape)
            out |= np.all((L >= lo - grow) & (L <= hi + grow), axis=-1)
        return out
    return ctx.memo(("A4.insrc", group), build)


def bowl_volume() -> float:
    (z0, r0), (z1, r1) = BOWL_PROFILE
    return float(np.pi * (z1 - z0) / 3 * (r0 * r0 + r0 * r1 + r1 * r1))


def fill(ctx) -> np.ndarray:
    return in_bowl(ctx, "cereal").sum(axis=1) * float(pp(ctx)["v_cereal_m3"]) / bowl_volume()


def milk_ml(ctx) -> np.ndarray:
    return in_bowl(ctx, "milk").sum(axis=1) * float(pp(ctx)["v_milk_m3"]) * 1e6


def flap_deg(ctx):
    return ctx.memo("A4.flap", lambda: np.degrees(K.joint_q(ctx, BOX)))


def liner_deg(ctx):
    """The bag's top (rigid fold-over closure, hinged on the box's front wall) in deg, 0 = closed."""
    return ctx.memo("A4.liner", lambda: np.degrees(K.joint_q(ctx, LINER)))


def cap_seat(ctx):
    """The cap's offset from its seated place, in the jug's frame (m)."""
    def build():
        pj, qj = K.obj_pose(ctx, JUG)
        pc, _ = K.obj_pose(ctx, CAP)
        loc = K.S.qinvrot(qj, pc - pj)
        return np.linalg.norm(loc - loc[0], axis=-1)
    return ctx.memo("A4.capseat", build)


def tilt_deg(ctx, obj):
    return ctx.memo(("A4.tilt", obj), lambda: np.degrees(K.tilt(ctx, obj)))


# ---- events --------------------------------------------------------------------------------------------------------
def e2(ctx):
    return by_hand_start(ctx, flap_deg(ctx) >= FLAP_OPEN_DEG, [f"{BOX}_part"])


def e3(ctx):
    """After E2, the bag's top folded open >= 90 deg with a hand on it within 0.5 s."""
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    return by_hand_start(ctx, liner_deg(ctx) >= LINER_OPEN_DEG, [LINER], after=f2)


def e4(ctx):
    """Section 6 reading: the cereal in the bowl reaches 40 % of its volume while the box has been tilted > 60 deg by a hand in
    the last 3 s (a pour, not cereal arriving any other way)."""
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    tilted = (tilt_deg(ctx, BOX) >= POUR_TILT_DEG) & K.touching(ctx, hands(), BOX)
    ok = (fill(ctx) >= FILL_BAND[1]) & recent(tilted, B.n_frames(POUR_BACK_S, ctx.hz))
    return B.first_true(ok, f3 + 1)


def box_closed(ctx):
    bag = liner_deg(ctx) <= LINER_SHUT_DEG                        # (was: the rim gathered or below the top)
    return bag & (flap_deg(ctx) <= FLAP_SHUT_DEG)


def e6(ctx):
    pj, qj = K.obj_pose(ctx, JUG)
    off = cap_seat(ctx) >= CAP_OFF_M
    return by_hand_start(ctx, off & ~K.touching(ctx, CAP, JUG, threshold=OBJ_TOUCH_N), [CAP])


def e7(ctx):
    a, b = ctx.event("E4"), ctx.event("E6")
    if a is None or b is None:
        return None
    tilted = (tilt_deg(ctx, JUG) >= JUG_TILT_DEG) & K.touching(ctx, hands(), JUG)
    ok = (milk_ml(ctx) >= MILK_BAND[1]) & recent(tilted, B.n_frames(POUR_BACK_S, ctx.hz))
    return B.first_true(ok, max(a, b) + 1)


def cap_screwed(ctx):
    """Task v10: the cap screwed onto the neck: thread engaged, unscrew angle within the seat window, pose seated."""
    def build():
        e = K.extra(ctx, f"{CAP}_thread_engaged")
        a = K.extra(ctx, f"{CAP}_thread_angle")
        if e is None or a is None:
            return np.zeros(ctx.T, bool)
        e = np.asarray(e, float).reshape(ctx.T) > 0.5
        a = np.asarray(a, float).reshape(ctx.T)
        return e & (a <= SEAT_PHI_DEG * DEG) & (cap_seat(ctx) <= SEATED_POSE_M)
    return ctx.memo("A4.capscrewed", build)


def recapped(ctx):
    return (cap_seat(ctx) <= CAP_SEAT_M) & cap_screwed(ctx) & ~K.touching(ctx, hands(), CAP)


def e9(ctx):
    a, b = ctx.event("E8"), ctx.event("E5")
    if a is None or b is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), max(a, b) + 1)


EVENTS = [
    Event("E1", "A hand up", K.ev(lambda c: (K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)) |
                                       (K.link_pose(c, K.hand("L").palm)[0][:, 2] > K.table_top(c))),
          "a wrist above the table top"),
    Event("E2", "Box opened", e2, "the flap reaches >= 90 deg with a hand on it within 0.5 s"),
    Event("E3", "Bag opened", e3, "after E2: the bag's top folded open >= 90 deg with a hand on it within 0.5 s"),
    Event("E4", "Cereal poured", e4, "after E3: cereal fills >= 40 % of the bowl, the box tilted > 60 deg by a hand in "
          "the last 3 s"),
    Event("E5", "Box closed", K.ev(box_closed, after="E4", hold_s=0.5),
          "after E4: the bag's top folded shut (<= 15 deg) and the flap <= 15 deg, 0.5 s"),
    Event("E6", "Cap off", e6, "the cap >= 2 cm off its seat, off the jug, a hand on it within 0.5 s"),
    Event("E7", "Milk poured", e7, "after E4 and E6: >= 80 mL of milk in the bowl, the jug tilted > 45 deg by a hand in "
          "the last 3 s"),
    Event("E8", "Jug recapped", K.ev(recapped, after="E7", hold_s=0.5),
          "after E7: the cap screwed on (thread engaged within 20 deg of its seat), no hand on it, 0.5 s"),
    Event("E9", "Hands home", e9, "after E5 and E8: both wrists home"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def pour_frames(ctx, obj, deg):
    return (tilt_deg(ctx, obj) >= deg) & K.touching(ctx, hands(), obj)


def check_m6(ctx):
    fr = np.flatnonzero(pour_frames(ctx, BOX, 30.0))
    if fr.size < 2:
        return ItemResult(0.0, {}, "The box was never tilted to pour.")
    a = tilt_deg(ctx, BOX)
    w = float(np.abs(np.diff(a))[fr[:-1]].max() * ctx.hz)
    return ItemResult(B.ramp(w, POUR_W_FULL, POUR_W_ZERO), {"peak_deg_s": w},
                      f"The box turned at up to {w:.0f} deg/s while pouring (full credit <= {POUR_W_FULL:.0f}, 0 at "
                      f"{POUR_W_ZERO:.0f}: a steady pour).")


def check_m8(ctx):
    pb, _ = K.obj_pose(ctx, BOWL)
    d = float(np.linalg.norm(pb[:, :2] - pb[0, :2], axis=-1).max())
    return ItemResult(B.ramp(d, BOWL_MOVE_FULL, BOWL_MOVE_ZERO), {"bowl_moved_m": d},
                      f"The bowl moved at most {d * 100:.1f} cm (full credit <= 2 cm, 0 at 6 cm).")


def check_c1(ctx):
    fr = pour_frames(ctx, BOX, POUR_TILT_DEG)
    if not fr.any():
        return ItemResult(0.0, {}, "The box was never tipped to pour by a hand.")
    g = K.grasped_by(ctx, "R", BOX).holds | K.grasped_by(ctx, "L", BOX).holds
    f = float(g[fr].mean())
    return ItemResult(B.ramp(-f, -GRIP_FRAC, -0.5), {"grasp_frac": f},
                      f"While pouring the box is held in a grasp on {f:.0%} of frames (full credit >= {GRIP_FRAC:.0%}).")


def check_c2(ctx):
    fr = pour_frames(ctx, JUG, JUG_TILT_DEG)
    if not fr.any():
        return ItemResult(0.0, {}, "The jug was never tipped to pour by a hand.")
    pj, qj = K.obj_pose(ctx, JUG)
    ct = ctx.ct
    idx = ct.records(hands(), [JUG])
    idx = idx[(ct.force_[idx] > 0.5) & fr[ct.frame[idx]]]
    if idx.size == 0:
        return ItemResult(0.0, {}, "No hand contact on the jug while pouring.")
    loc = K.S.qinvrot(qj[ct.frame[idx]], ct.point_[idx] - pj[ct.frame[idx]])
    share = float((loc[:, 0] >= 0.035).mean())                    # the handle is on the jug's +x side (catalog)
    return ItemResult(B.ramp(-share, -0.8, -0.3), {"handle_share": share},
                      f"{share:.0%} of the hand's contacts on the jug while pouring are on its handle (full credit >= 80 %).")


def check_c4(ctx):
    q = flap_deg(ctx)
    ent = [f"{BOX}_part"]
    touch = recent(hand_on(ctx, ent), B.n_frames(TOUCH_S, ctx.hz))
    o = B.first_true(q >= 30.0)
    c = None if o is None else B.first_true(q <= FLAP_SHUT_DEG, o)
    a = o is not None and bool(touch[o])
    b = c is not None and bool(touch[c])
    return ItemResult(0.5 * a + 0.5 * b, {}, f"Flap {'opened' if a else 'not opened'} by a hand, "
                      f"{'closed' if b else 'not closed'} by a hand.")


def check_c5(ctx):
    on = {s: K.touching(ctx, K.hand(s).links, CAP) for s in ("R", "L")}
    jug = {s: K.touching(ctx, K.hand(s).links, JUG) for s in ("R", "L")}
    turn = on["R"] | on["L"]
    if not turn.any():
        return ItemResult(0.0, {}, "No hand ever turned the cap.")
    ok = (on["R"] & jug["L"] & ~on["L"]) | (on["L"] & jug["R"] & ~on["R"])
    f = float(ok[turn].mean())
    return ItemResult(B.ramp(-f, -0.7, -0.3), {"steady_frac": f},
                      f"While the cap was handled the other hand held the jug on {f:.0%} of frames (full credit >= 70 %).")


def check_c6(ctx):
    F = K.force(ctx, JUG, "table")
    fr = np.flatnonzero(K.touching(ctx, hands(), JUG))
    if fr.size == 0:
        return ItemResult(0.0, {}, "The jug was never handled.")
    lo = max(0, fr[0])
    pk = float(F[lo:].max()) if F[lo:].size else 0.0
    return ItemResult(B.ramp(pk, JUG_IMPACT_FULL, JUG_IMPACT_ZERO), {"peak_N": pk},
                      f"Peak jug-table force after it was first handled: {pk:.0f} N (full credit <= "
                      f"{JUG_IMPACT_FULL:.0f} N, 0 at {JUG_IMPACT_ZERO:.0f} N: set down, not dropped).")


def check_x3(ctx):
    if ctx.event("E4") is None:
        return ItemResult(0.0, {}, "No cereal was poured from the box by a hand (E4).")
    f = float(fill(ctx)[-1])
    return ItemResult(K.band(f, *FILL_BAND), {"fill": f},
                      f"At the end cereal fills {f:.0%} of the bowl (full credit 40-60 %, 0 below 20 % or above 90 %).")


def check_x4(ctx):
    ok = bool(box_closed(ctx)[-1])
    return ItemResult(float(ok), {}, "At the end the bag is closed and the flap shut." if ok else
                      "At the end the box is not closed (bag open or flap up).")


def check_x5(ctx):
    if ctx.event("E7") is None:
        return ItemResult(0.0, {}, "No milk was poured from the jug by a hand (E7).")
    v = float(milk_ml(ctx)[-1])
    return ItemResult(K.band(v, *MILK_BAND), {"milk_ml": v},
                      f"At the end the bowl holds {v:.0f} mL of milk (full credit 80-250 mL, 0 below 30 or above 400).")


def check_x6(ctx):
    ok = bool(recapped(ctx)[-1])
    a = K.extra(ctx, f"{CAP}_thread_angle")
    phi = float(np.degrees(np.asarray(a, float).reshape(ctx.T)[-1])) if a is not None else float("nan")
    scr = bool(cap_screwed(ctx)[-1])
    why = ("At the end the jug is capped (screwed on)." if ok else
           "At the end the cap sits on the neck but is not screwed on." if cap_seat(ctx)[-1] <= CAP_SEAT_M and not scr
           else "At the end the jug is not capped.")
    return ItemResult(float(ok), {"cap_offset_m": float(cap_seat(ctx)[-1]), "thread_angle_deg": phi, "screwed": scr}, why)


def check_x7(ctx):
    out = 0
    poured = 0
    for g, src in (("cereal", BOX), ("milk", JUG)):
        P = particles(ctx, g)
        moved = (np.linalg.norm(P[-1] - P[0], axis=-1) > 0.03) & ~in_source(ctx, g)[-1]   # hole 22: not still in a source
        inside = in_bowl(ctx, g)[-1]
        out += int((moved & ~inside & (P[-1][:, 2] <= K.table_top(ctx) + 0.01)).sum())
        poured += int(moved.sum())
    fr = out / max(poured, 1)
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"spilled": out, "poured": poured},
                      f"{out} of {poured} poured particles ended on the table ({fr:.0%}; full credit <= 5 %, 0 at 20 %).")


PARTICLE_ENTS = ("cereal", "milk")    # the two particle aggregates (log meta names only one)
ALLOWED = {**K.ALLOWED_SEATED, "hands": [BOWL, BOX, f"{BOX}_part", JUG, CAP, LINER, "table:top", *PARTICLE_ENTS]}


def check_m4(ctx):
    # the particle aggregates are not furniture (K.support_entities drops only the meta's one)
    furn = [e for e in K.support_entities(ctx) if e not in PARTICLE_ENTS]
    return K.check_plausibility([BOWL, BOX, JUG], reach=("R", ("onset", "E2"), "E2"), furniture=furn)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E4", "<", "E7"),
                        ("E6", "<", "E7"), ("E7", "<", "E8"), ("E5", "<", "E9"), ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E9", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_m4, multiplier="progress"),
    Item("M5", "motion", "R wrist", "The right hand reaches to the box", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Box", "The cereal is poured \"steadily\"", 3, check_m6,
         gate=K.gate_event("E4", "cereal poured"), gate_label="E4"),
    Item("M7", "motion", "Hands", "Both hands \"return to the lap\"", 3,
         K.check_event("E9", "Both hands home at {t}.", "The hands never got home (E9)."),
         gate=K.gate_event("E8", "jug recapped"), gate_label="E8"),
    Item("M8", "motion", "Bowl", "The bowl stays where it is", 2, check_m8,
         gate=K.gate_event("E4", "cereal poured"), gate_label="E4"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The box is held in a grasp while pouring", 6, check_c1),
    Item("C2", "contact", "L hand", "The jug is held by its handle while pouring", 6, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the things on the table, nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hands", "The flap is opened and tucked shut by a hand", 4, check_c4),
    Item("C5", "contact", "Hands", "One hand holds the jug while the other turns the cap", 4, check_c5),
    Item("C6", "contact", "Jug", "The jug is set down, not dropped", 4, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Box", "The box flap is opened", 3,
         K.check_event("E2", "Flap opened at {t}.", "The flap was never opened by a hand (E2).")),
    Item("X2", "manipulation", "Bag", "The inner bag is opened", 4,
         K.check_event("E3", "Bag opened at {t}.", "The inner bag was never opened (E3).")),
    Item("X3", "manipulation", "Bowl", "End state: the bowl is about half full of cereal", 12, check_x3),
    Item("X4", "manipulation", "Box", "End state: the bag and the flap are closed", 6, check_x4,
         gate=K.gate_event("E2", "box opened"), gate_label="E2"),
    Item("X5", "manipulation", "Bowl", "End state: milk over the cereal", 10, check_x5),
    Item("X6", "manipulation", "Jug", "End state: the jug is recapped", 6, check_x6,
         gate=K.gate_event("E6", "cap off"), gate_label="E6"),
    Item("X7", "manipulation", "Table", "Little is spilled", 4, check_x7,
         gate=K.gate_event("E4", "cereal poured"), gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="cereal_milk", title="Pour a bowl of cereal with milk", items=list(ITEMS), events=list(EVENTS))
