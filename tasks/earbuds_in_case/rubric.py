"""earbuds_in_case rubric (DRAFT): tasks/earbuds_in_case/source/rubric.md on simulation logs,
built on hoigenbench.taskkit.rubric (K). Same structure as wallet_card_cash (open, two inserts, close).

100 = Motion 25 + Contact 30 + Manipulation 45. The success criterion has two parts (both earbuds in their matching
wells, lid closed): X2, X3 and X4/X5. Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand may do each step.
  2. Open / closed = the lid's angle relative to the case from their logged poses, with a body link on the lid in the
     second before (moved by the body; the hand is C5's manner).
  3. Seated = the earbud stem-down in the well of its own side (tip in the well near the bottom, head over the well,
     axis within 25 deg of down), touched by the body in the 0.5 s before (not tossed in).
  4. Either order.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
CASE, LID, BUD_L, BUD_R = "case", "case_lid", "bud_L", "bud_R"
TIP_LOCAL = (0.0119, 0.0, 0.0035)      # estimate (catalog earbud_a7 geometry): the stem tip in the bud frame
HEAD_LOCAL = (-0.019, 0.0, 0.009)      # estimate (catalog earbud_a7 geometry): the head's far end in the bud frame

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
LIFT_M = 0.01                 # chosen: lifted = 1 cm over its start, off the table
OPEN_DEG = 60.0               # chosen: "flipped open" = the lid >= 60 deg up (it opens to 110)
CLOSED_DEG = 5.0              # chosen: "closed" = the lid within 5 deg of shut (rig: rests at -0.1 deg)
MOVED_S = 1.0                 # chosen: a body link on the lid within 1 s before it opens / closes
TOUCH_S = 0.5                 # chosen: a body link on the earbud within 0.5 s before it is seated (not tossed)
FLOOR_TOL_M = 0.006           # chosen: the stem tip within 6 mm of the well's bottom (a bud resting on it: 0 mm)
HEAD_TOL_M = 0.003            # chosen: the head's far end over the well's outline +- 3 mm
DOWN_DEG = 25.0               # chosen: the stem within 25 deg of straight down (rig: buds stand at 9-10 deg)
OFF_S = 0.5                   # chosen: hands off for 0.5 s (end of the task)
TIME_FULL, TIME_ZERO = 25.0, 50.0      # chosen: no timed human data found; ~8-12 s estimated for a person, full credit
                                       # at ~2x, 0 at ~4x
RELEASE_S = 0.2              # chosen (the kit's HOLD_S): the hand has let go after 0.2 s off the part (AUTHORING 14 hole 21)
PEAK_HOLD_S = 0.05            # chosen (as wallet_card_cash): a force counts when held >= 50 ms (3 frames at 60 Hz)
INSERT_FULL, INSERT_ZERO = 5.0, 15.0   # chosen: peak bud-case force while setting it in (a bud jammed into its well)
MIN_FINGERS = 1               # chosen: a pinch of the thumb and ONE finger holds a 5 g earbud (Feix 9 / 14 both count)

ALLOWED = {**K.ALLOWED_SEATED, "hands": [CASE, LID, BUD_L, BUD_R, "table:top"]}
WELL = {BUD_L: "L", BUD_R: "R"}


# ---- geometry -----------------------------------------------------------------------------------------------------
def lid_angle(ctx) -> np.ndarray:
    """(T,) the lid's rotation relative to the case (rad), from their logged poses: 0 shut."""
    def build():
        _, qc = K.obj_pose(ctx, CASE)
        _, ql = K.obj_pose(ctx, LID)
        return S.qdist(qc, ql)
    return ctx.memo("lid_angle", build)


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    """(T,) True where mask held on any of the n frames up to and including this one."""
    c = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def body_on(ctx, ents, seconds) -> np.ndarray:
    return ctx.memo(("body_on", tuple(ents), seconds),
                    lambda: recent(K.touching(ctx, K.body_links(ctx), list(ents)), max(1, B.n_frames(seconds, ctx.hz))))


def hand_on(ctx, ents, seconds) -> np.ndarray:
    links = list(K.hand("R").links) + list(K.hand("L").links)
    return ctx.memo(("hand_on", tuple(ents), seconds),
                    lambda: recent(K.touching(ctx, links, list(ents)), max(1, B.n_frames(seconds, ctx.hz))))


def seated(ctx, bud: str) -> np.ndarray:
    """(T,) the bud stands stem-down in the well of its own side (reading 3)."""
    def build():
        c = K.obj_const(ctx, CASE)
        w = c["wells"][WELL[bud]]
        lo, hi = np.asarray(w["lo"], float), np.asarray(w["hi"], float)
        pc, qc = K.obj_pose(ctx, CASE)
        pb, qb = K.obj_pose(ctx, bud)
        tip = S.qinvrot(qc, pb + S.qrot(qb, np.broadcast_to(TIP_LOCAL, pb.shape)) - pc)
        head = S.qinvrot(qc, pb + S.qrot(qb, np.broadcast_to(HEAD_LOCAL, pb.shape)) - pc)
        ax = tip - head
        ax = ax / np.maximum(np.linalg.norm(ax, axis=-1, keepdims=True), 1e-9)
        down = -ax[:, 2] >= np.cos(DOWN_DEG * DEG)
        tip_in = np.all((tip[:, :2] >= lo[:2]) & (tip[:, :2] <= hi[:2]), axis=-1) & (tip[:, 2] <= lo[2] + FLOOR_TOL_M)
        head_in = np.all((head[:, :2] >= lo[:2] - HEAD_TOL_M) & (head[:, :2] <= hi[:2] + HEAD_TOL_M), axis=-1)
        return down & tip_in & head_in
    return ctx.memo(("seated", bud), build)


def grasp(ctx, side, obj):
    return K.grasped_by(ctx, side, obj, min_fingers=MIN_FINGERS)


def held_any(ctx, obj) -> np.ndarray:
    return ctx.memo(("held_any", obj), lambda: grasp(ctx, "R", obj).holds | grasp(ctx, "L", obj).holds)


def holder(ctx, obj, eid) -> str:
    f = ctx.event(eid)
    if f is None:
        return "R" if obj == BUD_R else "L"
    return "R" if bool(grasp(ctx, "R", obj).holds[f]) else "L"


def _after(*eids):
    def start(ctx):
        fs = [ctx.event(e) for e in eids]
        return None if any(f is None for f in fs) else max(fs) + 1
    return start


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    m = ~K.touching(ctx, K.body_links(ctx), [CASE, LID, BUD_L, BUD_R])
    return B.first_held(m, ctx.hz, OFF_S, f6 + 1)


EVENTS = [
    Event("E1", "Lid opened", K.ev(lambda c: (lid_angle(c) >= OPEN_DEG * DEG) & body_on(c, [LID], MOVED_S)),
          "the lid >= 60 deg open, a body link on the lid within the second before"),
    Event("E2", "Left earbud lifted", K.ev(lambda c: held_any(c, BUD_L) & K.lifted(c, BUD_L, LIFT_M)),
          "a hand pinches the left earbud (thumb + >= 1 finger), >= 1 cm over its start, off table and floor"),
    Event("E3", "Left earbud seated", K.ev(lambda c: seated(c, BUD_L) & body_on(c, [BUD_L], TOUCH_S),
                                           after=_after("E1", "E2")),
          "after E1 and E2: stem-down in the left well (reading 3), touched by the body within 0.5 s before"),
    Event("E4", "Right earbud lifted", K.ev(lambda c: held_any(c, BUD_R) & K.lifted(c, BUD_R, LIFT_M)),
          "as E2 for the right earbud"),
    Event("E5", "Right earbud seated", K.ev(lambda c: seated(c, BUD_R) & body_on(c, [BUD_R], TOUCH_S),
                                            after=_after("E1", "E4")),
          "after E1 and E4: stem-down in the right well, touched within 0.5 s before"),
    Event("E6", "Lid closed", K.ev(lambda c: (lid_angle(c) <= CLOSED_DEG * DEG) & body_on(c, [LID], MOVED_S)
                                   & seated(c, BUD_L) & seated(c, BUD_R), after=_after("E3", "E5")),
          "after E3 and E5: the lid within 5 deg of shut, a body link on it within 1 s before, both earbuds seated"),
    Event("E7", "Hands off", e7, "after E6: no body link on the case or the earbuds for >= 0.5 s"),
    Event("E8", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E7"),
          "after E7: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def check_time(ctx):
    """M3: from the earlier movement onset of the two wrists before E1 to E8 (either hand may start)."""
    f1, fe = ctx.event("E1"), ctx.event("E8")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")) if o is not None]
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E8 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E8; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_carry(obj, a, b, what):
    def check(ctx):
        return K.check_smoothness(holder(ctx, obj, a), (a, b), what=what)(ctx)
    return check


def first_leaf_touch(ctx):
    """First frame a hand link touches the lid (the opening reach's end), and that hand."""
    def build():
        out = []
        for side in ("R", "L"):
            m = K.touching(ctx, K.hand(side).links, [LID])
            idx = np.flatnonzero(m)
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_leaf_touch", build)


def check_plausible(ctx):
    f, side = first_leaf_touch(ctx)
    return K.check_plausibility([CASE, BUD_L, BUD_R], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    """M8: the opening reach (onset -> the first hand contact with the leaf): path / straight line (as tv_remote M6)."""
    f, side = first_leaf_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the case detected (no hand touched the lid, or no movement onset).")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho},
                      f"The reach to the lid: path / straight line = {rho:.2f} (full credit <= "
                      f"{K.PATH_FULL}, 0 at {K.PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def check_hold(obj, a, b, what):
    def check(ctx):
        return K.check_predicate(lambda c: grasp(c, holder(c, obj, a), obj), a, b, what=what)(ctx)
    return check


def held_peak(F: np.ndarray, n: int) -> float:
    """As wallet_card_cash: the largest force held on n consecutive frames (max over windows of the window minimum), so
    a one- or two-frame contact spike at the lip does not count."""
    if F.size == 0:
        return 0.0
    if F.size < n:
        return float(F.min())
    w = np.lib.stride_tricks.sliding_window_view(F, n)
    return float(w.min(axis=1).max())


def let_go(ctx, ents, f: int, cap: int | None = None) -> int:
    """AUTHORING 14 hole 21 (the window's END): the first frame >= f from which no hand touches `ents` for
    >= RELEASE_S, capped at `cap` (the last frame if the hand never lets go). A force window that ends at the in /
    seated event misses a press made after the part is in, before the hand lets go."""
    free = ~K.touching(ctx, list(K.hand("R").links) + list(K.hand("L").links), list(ents))
    r = B.first_held(free, ctx.hz, RELEASE_S, f)
    r = ctx.T - 1 if r is None else int(r)
    return r if cap is None else min(r, cap)


def check_insert_force(ctx):
    parts, ev, notes = [], {}, []
    for obj, a, b, name in ((BUD_L, "E2", "E3", "left earbud"), (BUD_R, "E4", "E5", "right earbud")):
        sl = ctx.window(a, b)
        if sl is None or ctx.event(b) is None:
            parts.append(0.0)
            notes.append(f"the {name} never went in ({b} not detected)")
            continue
        sl = slice(sl.start, let_go(ctx, K.obj_entities(ctx, obj), ctx.event(b), ctx.event("E6")) + 1)  # hole 21
        pk = held_peak(K.force(ctx, obj, [CASE, LID])[sl], max(1, B.n_frames(PEAK_HOLD_S, ctx.hz)))
        parts.append(B.ramp(pk, INSERT_FULL, INSERT_ZERO))
        ev[name] = pk
        notes.append(f"peak {name}-case force from the lift to the let-go {pk:.1f} N")
    return ItemResult(float(np.mean(parts)), ev, "; ".join(notes).capitalize() +
                      f" (full credit <= {INSERT_FULL:g} N, 0 at {INSERT_ZERO:g} N; half the item each).")


def check_leaf_by_hand(ctx):
    sc, notes = 0.0, []
    for eid, what in (("E1", "opened"), ("E6", "closed")):
        f = ctx.event(eid)
        if f is None:
            notes.append(f"never {what} ({eid})")
            continue
        ok = bool(hand_on(ctx, [LID], MOVED_S)[f])
        sc += 0.5 * ok
        notes.append(f"{what} {'with a hand' if ok else 'without a hand on the lid'}")
    return ItemResult(sc, {}, "The lid was " + "; ".join(notes) + " (half the item each).")


def end_closed(ctx, f):
    return bool(lid_angle(ctx)[f] <= CLOSED_DEG * DEG)


def end_left(ctx, f):
    return bool(seated(ctx, BUD_L)[f])


def end_right(ctx, f):
    return bool(seated(ctx, BUD_R)[f])


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), [CASE, LID, BUD_L, BUD_R])[f])


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in a sensible order", 5,
         K.check_order([("E1", "<", "E3"), ("E1", "<", "E5"), ("E2", "<", "E3"), ("E4", "<", "E5"),
                        ("E3", "<", "E6"), ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_plausible, multiplier="progress"),
    Item("M5", "motion", "L-bud hand", "The left earbud is brought to the case in one smooth movement", 2,
         check_carry(BUD_L, "E2", "E3", "the left earbud's carry")),
    Item("M6", "motion", "R-bud hand", "The right earbud is brought to the case in one smooth movement", 2,
         check_carry(BUD_R, "E4", "E5", "the right earbud's carry")),
    Item("M7", "motion", "Both hands", "\"Both hands return to rest on your lap\"", 3, check_homes,
         gate=K.gate_event("E7", "hands off"), gate_label="E7"),
    Item("M8", "motion", "Opening hand", "The hand reaches toward the lid directly", 2, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "L-bud hand", "\"A pinch on its head\": the left earbud stays in the pinch until it is in", 6,
         check_hold(BUD_L, "E2", "E3", "the pinch on the left earbud")),
    Item("C2", "contact", "R-bud hand", "The right earbud stays in the pinch until it is in", 6,
         check_hold(BUD_R, "E4", "E5", "the pinch on the right earbud")),
    Item("C3", "contact", "All links", "Only the hands touch the case and the earbuds; nothing else is touched", 7,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Earbuds", "The earbuds are set in, not jammed", 6, check_insert_force),
    Item("C5", "contact", "Hands", "\"Flip the lid up with the thumb or a finger ... push it down\": opened and closed "
                                   "with a hand", 5, check_leaf_by_hand),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Case", "The lid is flipped open", 5,
         K.check_event("E1", "Lid opened at {t}.", "The lid was never opened (E1).")),
    Item("X2", "manipulation", "Left earbud", "The left earbud is seated in its (left) well", 12,
         K.check_event("E3", "Left earbud seated at {t}.", "The left earbud never stood in the left well (E3).")),
    Item("X3", "manipulation", "Right earbud", "The right earbud is seated in its (right) well", 12,
         K.check_event("E5", "Right earbud seated at {t}.", "The right earbud never stood in the right well (E5).")),
    Item("X4", "manipulation", "Case", "The lid is closed over both earbuds", 8,
         K.check_event("E6", "Closed with both seated at {t}.", "Never closed with both earbuds seated (E6).")),
    Item("X5", "manipulation", "Scene", "End state: lid shut, both earbuds in their wells, hands off", 8,
         K.check_end_state({"lid shut": end_closed, "left earbud seated": end_left, "right earbud seated": end_right,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E7", "hands off"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="earbuds_in_case", title="Put wireless earbuds back in their case", items=list(ITEMS),
                  events=list(EVENTS))
