"""make_toast rubric v2 (2026-12-07: the bread bag and clip are dropped; the
slices start out of the bag, leaning on the rest of the loaf on a bread board). v1 docstring kept below for history:
the bag / clip events E2, E3, E7 and their items (C1, C2, C6, X1, X2, X6) are gone; E4 = a slice held and lifted >= 3 cm
from its start; E8 follows E6; C8 = the slice taken between thumb and finger; weights rescaled to 100.

v1: make_toast rubric (ADL-008, PENDING_PHYSICS): source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The bread bag is a planned 2D flex (a4_bag envelope, MuJoCo 4.0.1): its
state is read from its logged vertices (extra/bread_bag_verts, (T, V, 3) world) and regions (rim = the open top of both
panels). Built on 3.14: the toaster (a4_toaster: the carriage + knob logged as object `toaster`, the housing entity
`toaster_mount`, extra/toaster_lever_q and extra/toaster_latched), two rigid slices (slice1 under slice2) and the bread
clip (bread_clip, a Kwik Lok type closure instead of the twist tie). The latch is re-checked from the carriage's logged
POSE (a lever that is not latched springs back up when let go), never from the flag alone. Judgment calls: CHOICE,
listed in source/rubric.md section 6. Chain policy: X5 (slice in the toaster, lever down and latched) and X6 (bag closed
again with its clip) are the success criterion; X3 / X4 need the slice out (E4); manner items score whenever their
action happened. Physics gap (text.md adaptation 1): no twist tie (no 1D plasticity), the film cannot be tied.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BAG, TOASTER, MOUNT, CLIP = "bread_bag", "toaster", "toaster_mount", "bread_clip"
SLICES = ("slice1", "slice2")             # v2: slice1 stands in front (the one the text takes); either counts
LOAF, BOARD = "loaf", "bread_board"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
NECK_R = 0.012                # chosen: the clip is on the neck = >= 3 bag vertices within 12 mm of its slot's centre
N_NECK = 3                    # chosen
SLOT_C = (0.0, -0.004, 0.0006)  # derived: the slot's centre in the clip frame (catalog.d/A4.yaml bread_clip_kwiklok)
GATHER_R = 0.03               # chosen: closed = the rim's vertices within 3 cm (mean) of their centroid (a gathered neck)
OPEN_R = 0.05                 # chosen: opened = the rim's mean radius >= 5 cm (the mouth spread for a hand)
HAND_BACK_S = 0.5             # chosen (as open_book CHOICE 3): a hand on it within the last 0.5 s
OUT_MOVED_M = 0.03            # chosen: taken = held and moved >= 3 cm from its start (v2)
STAYS_M = 0.05                # chosen (v2): the other slice stays = within 5 cm of its start at the end
UPRIGHT_DEG = 20.0            # chosen: the slice's thickness axis within 20 deg of the slot's width axis
STILL_HOLD_S = 0.5            # chosen (as the kit's STILL_S)
Q_LATCHED = 0.070             # calibrated (toaster lever rig: latched at rest 77.8 mm; an
                              # unlatched lever let go returns to 0; presses up to 13 N stop at <= 78.9 mm and return)
Q_TAMPER_M = 0.005            # chosen: the logged lever_q and the carriage pose must agree within 5 mm
LOWERED_M = 0.03              # chosen: the slice is down in the slot = its centre >= 3 cm below the slot's top
PRESS_BACK_S = 1.0            # chosen: a hand on the lever within 1 s before it reached the latched depth
LATCH_HOLD_S = 1.0            # chosen: down and latched with no hand on the lever for 1 s
CLOSE_HOLD_S = 1.0            # chosen
CLIP_BACK_S = 2.0             # chosen: C6 looks for the clip pinch in the 2 s before E7
TIME_FULL, TIME_ZERO = 15.0, 35.0      # v2 estimate (take a slice, insert, press ~8-12 s; v1 with the bag 30 / 60: no timed study
                                       # found) / chosen 60 s
LEVER_FULL, LEVER_ZERO = 20.0, 40.0    # chosen: peak hand force on the lever (the rig latches it at 14 N ramped)
GRIP_FULL, GRIP_ZERO = 3.0, 8.0        # chosen: peak summed hand force on the 27 g slice (N): ~0.5-1 N per digit is
                                       # a gentle pinch; bread squashes (the 1.2-3x weight band is below the 0.5 N
                                       # contact threshold for so light an object: CHOICE 4)
CARRY_FULL, CARRY_ZERO = 0.02, 0.20    # chosen: the slice touches furniture on <= 2 % of its carry (kit carry_touch_frac)
OBJ_TOUCH_N = K.OBJ_TOUCH_N   # chosen (kit default, drink_water CHOICE 10)
BAG_HOLD_FRAC = 0.5           # chosen: the other hand on the bag >= 50 % of [E3, E4] = holding it


# ---- scene ---------------------------------------------------------------------------------------------------------
def tc(ctx) -> dict:
    return K.obj_const(ctx, TOASTER)


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx + 1 - n)]) > 0


def since(mask: np.ndarray, start: int) -> np.ndarray:
    out = np.zeros(len(mask), bool)
    out[start:] = np.cumsum(mask[start:]) > 0
    return out


def hand_links() -> list[str]:
    return K.hand("R").links + K.hand("L").links


def hand_on(ctx, ents) -> np.ndarray:
    return K.touching(ctx, hand_links(), ents)


def body_off(ctx, ents) -> np.ndarray:
    return ~K.touching(ctx, K.body_links(ctx), ents)


def slice_centre(ctx, s: str) -> np.ndarray:
    p, q = K.obj_pose(ctx, s)
    return p + S.qrot(q, np.broadcast_to(np.array([0.0, 0.0, 0.00635]), p.shape))


def moved(ctx, s: str) -> np.ndarray:
    c = slice_centre(ctx, s)
    return np.linalg.norm(c - c[0], axis=-1) >= OUT_MOVED_M


def held(ctx, s: str) -> np.ndarray:
    return K.grasped_by(ctx, "R", s, min_fingers=1).holds | K.grasped_by(ctx, "L", s, min_fingers=1).holds


def toaster_local(ctx, P):
    o = np.asarray(tc(ctx)["mount_pos"], float)
    q = np.asarray(tc(ctx)["mount_quat"], float)
    return S.qinvrot(q, P - o)


def in_slot(ctx, s: str) -> np.ndarray:
    """(T,) the slice's centre inside a slot box and upright (its thickness axis within 20 deg of the slot's width)."""
    def build():
        L = toaster_local(ctx, slice_centre(ctx, s))
        ins = np.zeros(ctx.T, bool)
        for sl in tc(ctx)["slots"]:
            lo, hi = (np.asarray(v, float) for v in sl["box_local"])
            ins |= np.all((L >= lo) & (L <= hi), axis=-1)
        _, qs = K.obj_pose(ctx, s)
        zax = S.qrot(qs, np.broadcast_to(np.array([0.0, 0.0, 1.0]), (ctx.T, 3)))
        yax = S.qrot(np.asarray(tc(ctx)["mount_quat"], float), np.array([0.0, 1.0, 0.0]))
        up = np.abs(zax @ yax) >= np.cos(UPRIGHT_DEG * DEG)
        return ins & up
    return ctx.memo(("A4.mt.inslot", s), build)


def lowered(ctx, s: str) -> np.ndarray:
    L = toaster_local(ctx, slice_centre(ctx, s))
    return L[:, 2] <= float(tc(ctx)["size"][2]) - LOWERED_M


def lever_drop(ctx) -> np.ndarray:
    """(T,) the carriage's downward travel from its logged pose (m), independent of extra/toaster_lever_q."""
    p, _ = K.obj_pose(ctx, TOASTER)
    return p[0, 2] - p[:, 2]


def taken(ctx) -> str | None:
    f = ctx.event("E4")
    if f is None:
        return None
    return ctx.memo("A4.mt.taken", lambda: next(s for s in SLICES if moved(ctx, s)[f] and held(ctx, s)[f]))


# ---- events --------------------------------------------------------------------------------------------------------
def e4_mask(ctx):
    m = np.zeros(ctx.T, bool)
    for s in SLICES:
        m |= moved(ctx, s) & held(ctx, s)
    return m


def e5_detect(ctx):
    s = taken(ctx)
    if s is None:
        return None
    m = in_slot(ctx, s) & body_off(ctx, s) & K.still(ctx, s, hold_s=STILL_HOLD_S)     # still: 0.5 s forward-looking
    return B.first_true(m, ctx.event("E4") + 1)


def e6_detect(ctx):
    """CHOICE 2: lever down AND latched, re-checked from the carriage's pose: down >= 70 mm (an unlatched lever springs
    back up when let go) with no hand on it for 1 s, the logged flag set and the logged travel within 5 mm of the pose's,
    a hand on the lever within 1 s before it got there, the slice still upright in the slot and lowered with it."""
    f5 = ctx.event("E5")
    s = taken(ctx)
    if f5 is None or s is None:
        return None
    drop = lever_drop(ctx)
    lat = K.extra(ctx, f"{TOASTER}_latched")
    lq = K.extra(ctx, f"{TOASTER}_lever_q")
    if lat is None or lq is None:
        return None
    pressed = recent(hand_on(ctx, TOASTER), B.n_frames(PRESS_BACK_S, ctx.hz))
    down = drop >= Q_LATCHED
    m = down & (lat > 0.5) & (np.abs(lq - drop) <= Q_TAMPER_M) & body_off(ctx, TOASTER) & in_slot(ctx, s) & lowered(ctx, s)
    starts, ends = B.runs(down)
    ok_run = np.zeros(ctx.T, bool)
    for a, b in zip(starts, ends):
        if a > f5 and pressed[a]:
            ok_run[a:b] = True
    return B.first_held(m & ok_run, ctx.hz, LATCH_HOLD_S, f5 + 1)


def e8_detect(ctx):
    a = ctx.event("E6")
    if a is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), a + 1)


EVENTS = [
    Event("E1", "A hand up", K.ev(lambda c: np.maximum(K.link_pose(c, K.hand("R").palm)[0][:, 2],
                                                       K.link_pose(c, K.hand("L").palm)[0][:, 2]) > K.table_top(c)),
          "R or L wrist z > table top"),
    Event("E4", "Slice taken out", K.ev(e4_mask, after="E1"),
          "after E1: a slice held by a hand (thumb + finger), its centre moved >= 3 cm from its start"),
    Event("E5", "Slice in a slot", e5_detect,
          "after E4: the taken slice's centre in a slot box, upright (<= 20 deg), no hand on it, still for 0.5 s ahead"),
    Event("E6", "Lever down and latched", e6_detect,
          "after E5: carriage pose >= 70 mm down, latched flag, logged travel within 5 mm, no hand on the lever, the "
          "slice in the slot and lowered, for 1 s; a hand on the lever within 1 s before it got down"),
    Event("E8", "Hands home", e8_detect, "after E6: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def pinch_before(ctx, obj: str, ev: str, back_s: float):
    f = ctx.event(ev)
    if f is None:
        return None, None
    lo = max(0, f - B.n_frames(back_s, ctx.hz))
    for s in ("R", "L"):
        if K.grasped_by(ctx, s, obj, min_fingers=1).holds[lo:f + 1].any():
            return f, s
    return f, None


def slice_side(ctx):
    s, f = taken(ctx), ctx.event("E4")
    if s is None:
        return None, None
    for side in ("R", "L"):
        if K.grasped_by(ctx, side, s, min_fingers=1).holds[f]:
            return s, side
    return s, None


def check_c8(ctx):
    """v2: the slice is taken between a thumb and a finger (a grasped_by hold within the 1 s before E4)."""
    s = taken(ctx)
    f, side = pinch_before(ctx, s, "E4", 1.0) if s else (None, None)
    if f is None:
        return ItemResult(0.0, {}, "No slice was taken by a hand (E4 not detected).")
    return ItemResult(float(side is not None), {"side": side}, f"The slice was taken between thumb and finger ({side})."
                      if side else "The slice was taken without a thumb-finger pinch.")


def check_c4(ctx):
    s, side = slice_side(ctx)
    if s is None or side is None:
        return ItemResult(0.0, {}, "No slice was held up by a hand.")
    return K.check_force_cap(K.hand(side).links, s, ("window", "E4", "E5"), GRIP_FULL, GRIP_ZERO,
                             what="grip force on the slice")(ctx)


def check_c5(ctx):
    return K.check_force_cap(hand_links(), TOASTER, ("window", "E5", "E6"), LEVER_FULL, LEVER_ZERO,
                             what="hand force on the lever")(ctx)


def check_c7(ctx):
    s = taken(ctx)
    if s is None or ctx.event("E5") is None:
        return ItemResult(0.0, {}, "The slice never reached a slot (E5 not detected).")
    fr = K.carry_touch_frac(ctx, s, "E4", "E5")
    if fr is None:
        return ItemResult(0.0, {}, "No carry to judge.")
    return ItemResult(B.ramp(fr, CARRY_FULL, CARRY_ZERO), {"touch_frac": fr},
                      f"The slice touched the table on {fr:.0%} of its carry to the toaster (full credit <= "
                      f"{CARRY_FULL:.0%}, 0 at {CARRY_ZERO:.0%}).")


def check_m6(ctx):
    side = slice_side(ctx)[1] or "R"
    return K.check_smoothness(side, ("E4", "E5"), what="the slice transport")(ctx)


def check_m7(ctx):
    r, l = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"Right: {r.note} Left: {l.note}")


def check_m4(ctx):
    return K.check_plausibility([TOASTER, MOUNT, LOAF] + list(SLICES), reach=("R", ("onset", "E4"), "E4"))(ctx)


def end_toast(ctx, f):
    s = taken(ctx)
    return bool(s and in_slot(ctx, s)[f] and lowered(ctx, s)[f] and lever_drop(ctx)[f] >= Q_LATCHED)


def end_other_stays(ctx, f):
    s = taken(ctx)
    rest = [x for x in SLICES if x != s]
    return bool(rest) and all(float(np.linalg.norm(slice_centre(ctx, x)[f] - slice_centre(ctx, x)[0])) < STAYS_M
                              and not held(ctx, x)[f] for x in rest)


def end_hands_off(ctx, f):
    return bool(body_off(ctx, [TOASTER, MOUNT, LOAF] + list(SLICES))[f])


ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [LOAF, BOARD, TOASTER, MOUNT, *SLICES, "table:top"],
           "L_hand": [LOAF, BOARD, TOASTER, MOUNT, *SLICES, "table:top"]}

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"), ("E6", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band(("onset", "R", "E4"), "E6", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_m4, multiplier="progress"),
    Item("M5", "motion", "R wrist", "The right hand reaches to the slice", 2, K.check_path_ratio("R", "E4")),
    Item("M6", "motion", "Hand", "The slice is carried to the toaster in one smooth movement", 3, check_m6),
    Item("M7", "motion", "Both hands", "Both hands \"return to the lap\"", 4, check_m7,
         gate=K.gate_event("E6", "latched"), gate_label="E6"),
    # ---- Contact (30)
    Item("C3", "contact", "All links", "Only the hands touch the bread, board and toaster; nothing else is touched",
         6, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The slice is held gently (person-like grip)", 6, check_c4),
    Item("C5", "contact", "Hand", "The lever is pressed with person-like force", 6, check_c5),
    Item("C7", "contact", "Slice", "The slice is carried, not dragged", 6, check_c7),
    Item("C8", "contact", "Hand", "The slice is taken between thumb and finger", 6, check_c8),
    # ---- Manipulation (45)
    Item("X3", "manipulation", "Slice", "One slice is taken from the board", 8,
         K.check_event("E4", "A slice taken at {t}.", "No slice was taken up by hand (E4).")),
    Item("X4", "manipulation", "Slice", "The slice stands in a toaster slot", 12,
         K.check_event("E5", "In a slot, upright, at {t}.", "The slice never stood upright in a slot (E5).")),
    Item("X5", "manipulation", "Toaster", "The lever is pressed down and latched with the slice in the slot", 18,
         K.check_event("E6", "Down and latched from {t}.", "The lever was never latched down with the slice in (E6).")),
    Item("X7", "manipulation", "Scene", "End state: toast down and latched, the other slice stays, hands off", 7,
         K.check_end_state({"slice down, latched": end_toast, "other slice stays": end_other_stays,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E6", "latched"), gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="make_toast", title="Make toast", items=list(ITEMS), events=list(EVENTS))
