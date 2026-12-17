"""deck_from_box rubric (DRAFT): tasks/deck_from_box/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. X3 (the deck fully out) and X4 (set face-down beside the box) carry the
success criterion. Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand may open, pull or hold; holding the box is manner (C1).
  2. "Open" = the flap's angle from the logged flap and box poses >= 60 deg, a body link on the flap in the second before.
  3. "Slide out" = the deck's out-fraction past the opening (from the logged poses), >= 30 % then 100 %, a hand on the
     deck within the 0.5 s before.
  4. "Beside the box, face down" = on the table, backs up (<= 20 deg), still, not touching the box, its centre >= 1 cm
     outside the box's outline and <= 30 cm from it.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
BOX, FLAP, DECK = "box", "box_flap", "deck"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
OPEN_DEG = 60.0               # chosen: the flap swung >= 60 deg (it opens to 180)
MOVED_S = 1.0                 # chosen: a body link on the flap within 1 s before it opens
TOUCH_S = 0.5                 # chosen: a hand on the deck within 0.5 s (it is slid, not shaken or tossed out)
OUT_START = 0.3               # chosen: "sliding out" = >= 30 % of the deck's length past the opening
OUT_CLEAR_M = 0.002           # chosen: fully out = the deck's far end 2 mm past the opening
FLAT_DEG = 20.0               # chosen: face down = card backs up within 20 deg
GAP_M = 0.01                  # chosen: "beside": the deck's centre >= 1 cm outside the box's outline ...
NEAR_M = 0.30                 # chosen: ... and <= 30 cm from the box's centre
OFF_S = 0.5                   # chosen: hands off for 0.5 s
HOLD_FRAC = 0.5               # chosen: the box is held on >= 50 % of the pull's frames (C1)
TIME_FULL, TIME_ZERO = 20.0, 40.0      # chosen: no timed human data found; ~6-10 s estimated, full at ~2x, 0 at ~4x
SET_FULL, SET_ZERO = 5.0, 15.0         # chosen: peak deck-table force at the set-down (5x / 15x its 0.9 N weight)
DROP_M = 0.02                 # chosen: laid down, not dropped: the deck's underside <= 2 cm over the table when the
                              # hand's last contact ends

ALLOWED = {**K.ALLOWED_SEATED, "hands": [BOX, FLAP, DECK, "table:top"]}


def hand_links():
    return list(K.hand("R").links) + list(K.hand("L").links)


# ---- geometry -----------------------------------------------------------------------------------------------------
def flap_angle(ctx) -> np.ndarray:
    def build():
        _, qb = K.obj_pose(ctx, BOX)
        _, qf = K.obj_pose(ctx, FLAP)
        return S.qdist(qb, qf)
    return ctx.memo("flap_angle", build)


def deck_in_box(ctx):
    """(T, 3) the deck's frame origin in the box frame, and its half-extents along the box's y and x."""
    def build():
        pb, qb = K.obj_pose(ctx, BOX)
        pd, qd = K.obj_pose(ctx, DECK)
        loc = S.qinvrot(qb, pd - pb)
        lo, hi = (np.asarray(v, float) for v in K.obj_const(ctx, DECK)["aabb"])
        half = 0.5 * (hi - lo)
        ex = S.qinvrot(qb, S.qrot(qd, np.broadcast_to([1.0, 0, 0], pd.shape)))
        ey = S.qinvrot(qb, S.qrot(qd, np.broadcast_to([0, 1.0, 0], pd.shape)))
        h_y = np.abs(ex[:, 1]) * half[0] + np.abs(ey[:, 1]) * half[1]     # the deck's half-extent along the box's y
        h_x = np.abs(ex[:, 0]) * half[0] + np.abs(ey[:, 0]) * half[1]     # ... and along its x
        return loc, h_y, h_x
    return ctx.memo("deck_in_box", build)


def out_frac(ctx) -> np.ndarray:
    """(T,) the fraction of the deck's length past the box's opening (0 inside, 1 fully out)."""
    def build():
        loc, h, _ = deck_in_box(ctx)
        y_open = float(K.obj_const(ctx, BOX)["opening_y_local"])
        return np.clip((y_open - (loc[:, 1] - h)) / (2 * h), 0.0, 1.0)
    return ctx.memo("out_frac", build)


def fully_out(ctx) -> np.ndarray:
    def build():
        loc, h, hx = deck_in_box(ctx)
        c = K.obj_const(ctx, BOX)
        y_open = float(c["opening_y_local"])
        lo, hi = (np.asarray(v, float) for v in c["aabb"])
        past_end = loc[:, 1] + h <= y_open - OUT_CLEAR_M                    # pulled out through the open end
        aside = np.abs(loc[:, 0]) - hx >= hi[0] + OUT_CLEAR_M              # or beside the box, clear of its sides
        above = loc[:, 2] >= hi[2] - OUT_CLEAR_M                             # or on top of it
        return past_end | aside | above
    return ctx.memo("fully_out", build)


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def body_on(ctx, ents, seconds, links=None) -> np.ndarray:
    lk = links if links is not None else K.body_links(ctx)
    return ctx.memo(("on", tuple(ents), seconds, links is None),
                    lambda: recent(K.touching(ctx, lk, list(ents)), max(1, B.n_frames(seconds, ctx.hz))))


def beside(ctx) -> np.ndarray:
    def build():
        pb, qb = K.obj_pose(ctx, BOX)
        pd, _ = K.obj_pose(ctx, DECK)
        lo, hi = (np.asarray(v, float) for v in K.obj_const(ctx, BOX)["aabb"])
        loc = S.qinvrot(qb, pd - pb)
        dx = np.maximum(lo[0] - loc[:, 0], loc[:, 0] - hi[0])
        dy = np.maximum(lo[1] - loc[:, 1], loc[:, 1] - hi[1])
        outside = np.maximum(dx, dy) >= GAP_M
        near = np.linalg.norm((pd - pb)[:, :2], axis=-1) <= NEAR_M
        apart = ~K.touching(ctx, DECK, [BOX, FLAP], threshold=K.OBJ_TOUCH_N)
        return outside & near & apart
    return ctx.memo("beside", build)


def set_down(ctx) -> np.ndarray:
    return ctx.memo("set_down", lambda: K.placed(ctx, DECK, upright_deg=FLAT_DEG, support="table") & beside(ctx)
                    & fully_out(ctx))


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    m = ~K.touching(ctx, K.body_links(ctx), [BOX, FLAP, DECK])
    return B.first_held(m, ctx.hz, OFF_S, f4 + 1)


EVENTS = [
    Event("E1", "Flap opened", K.ev(lambda c: (flap_angle(c) >= OPEN_DEG * DEG) & body_on(c, [FLAP], MOVED_S)),
          "the flap >= 60 deg open, a body link on it within the second before"),
    Event("E2", "Deck sliding out", K.ev(lambda c: (out_frac(c) >= OUT_START) & body_on(c, [DECK], TOUCH_S,
                                                                                         hand_links()), after="E1"),
          "after E1: >= 30 % of the deck past the opening, a hand on the deck within 0.5 s"),
    Event("E3", "Deck out", K.ev(lambda c: fully_out(c) & body_on(c, [DECK], TOUCH_S, hand_links()), after="E2"),
          "after E2: the deck's far end 2 mm past the opening, a hand on it within 0.5 s"),
    Event("E4", "Deck set down beside the box", K.ev(set_down, after="E3"),
          "after E3: face down (<= 20 deg) on the table, still, not touching the box, beside it"),
    Event("E5", "Hands off", e5, "after E4: no body link on the box, flap or deck for >= 0.5 s"),
    Event("E6", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E5"),
          "after E5: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def first_touch(ctx, ent):
    def build():
        out = []
        for side in SIDES:
            H = K.hand(side)
            idx = np.flatnonzero(K.touching(ctx, list(H.links) + [H.forearm], [ent]))   # the hand or its forearm
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo(("first_touch", ent), build)


def deck_side(ctx) -> str:
    f = ctx.event("E3")
    if f is None:
        return "R"
    fr = K.force(ctx, K.hand("R").links, DECK)[max(0, f - 30):f + 1].sum()
    fl = K.force(ctx, K.hand("L").links, DECK)[max(0, f - 30):f + 1].sum()
    return "R" if fr >= fl else "L"


def check_time(ctx):
    f1, fe = ctx.event("E1"), ctx.event("E6")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in SIDES) if o is not None]
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E6 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E6; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_plausible(ctx):
    f, side = first_touch(ctx, FLAP)
    return K.check_plausibility([BOX, DECK], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    f, side = first_touch(ctx, FLAP)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the flap detected (no hand touched it, or no movement onset).")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho},
                      f"The reach to the flap: path / straight line = {rho:.2f} (full credit <= {K.PATH_FULL}, 0 at "
                      f"{K.PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def check_carry_smooth(ctx):
    return K.check_smoothness(deck_side(ctx), ("E3", "E4"), what="the deck's carry to its spot")(ctx)


def check_box_held(ctx):
    sl = ctx.window("E2", "E3", a_open=False, b_open=False)
    f1 = ctx.event("E1")
    if sl is None or f1 is None:
        return ItemResult(0.0, {}, "No pull to judge (E2 / E3 not detected).")
    a = max(f1, sl.start - B.n_frames(1.0, ctx.hz))
    held = K.touching(ctx, hand_links(), [BOX])[a:sl.stop]
    frac = float(held.mean()) if held.size else 0.0
    return ItemResult(float(frac >= HOLD_FRAC), {"held_frac": frac},
                      f"A hand holds the box on {frac:.0%} of the pull's frames (from 1 s before E2 to E3; full credit at "
                      f">= {HOLD_FRAC:.0%}).")


def check_deck_grasp(ctx):
    return K.check_predicate(lambda c: K.grasped_by(c, deck_side(c), DECK), "E3", "E4",
                             what="the grasp on the deck while it is carried to its spot")(ctx)


def check_flap_by_hand(ctx):
    f = ctx.event("E1")
    ok = bool(body_on(ctx, [FLAP], MOVED_S, hand_links())[f])
    return ItemResult(float(ok), {"hand": ok}, "The flap was opened with a hand." if ok else
                      "The flap was opened without a hand on it.")


def check_drop(ctx):
    f4 = ctx.event("E4")
    tch = K.touching(ctx, hand_links(), [DECK])
    idx = np.flatnonzero(K.grasped_by(ctx, "R", DECK).holds[:f4 + 1] | K.grasped_by(ctx, "L", DECK).holds[:f4 + 1])
    if idx.size == 0:
        idx = np.flatnonzero(tch[:f4 + 1])
    if idx.size == 0:
        return ItemResult(0.0, {}, "No hand held the deck before it came to rest.")
    f = int(idx[-1])
    z = float(K.obj_pose(ctx, DECK)[0][f, 2] - K.table_top(ctx))
    return ItemResult(float(z <= DROP_M), {"height_m": z},
                      f"The hand's hold on the deck ended at {ctx.fmt_t(f)} with the deck {z * 1000:.0f} mm over the "
                      f"table (laid down if <= {DROP_M * 1000:.0f} mm).")


def end_box(ctx, f):
    return bool(K.touching(ctx, BOX, "table", threshold=K.OBJ_TOUCH_N)[f]) and \
        not bool(K.touching(ctx, BOX, DECK, threshold=K.OBJ_TOUCH_N)[f])


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), [BOX, FLAP, DECK])[f])


def end_deck_now(ctx, f):
    return bool(K.tilt(ctx, DECK)[f] <= FLAT_DEG * DEG) and bool(beside(ctx)[f]) and \
        bool(K.touching(ctx, DECK, "table", threshold=K.OBJ_TOUCH_N)[f])


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                        ("E5", "<", "E6")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_plausible, multiplier="progress"),
    Item("M5", "motion", "Both hands", "\"Both hands return to rest on your lap\"", 3, check_homes,
         gate=K.gate_event("E5", "hands off"), gate_label="E5"),
    Item("M6", "motion", "Opening hand", "The hand reaches toward the flap directly", 2, check_reach),
    Item("M7", "motion", "Deck hand", "The deck is carried to its spot in one smooth movement", 2, check_carry_smooth),
    Item("M8", "motion", "Deck hand", "The deck is laid down, not dropped", 2, check_drop,
         gate=K.gate_event("E4", "deck set down"), gate_label="E4"),
    # ---- Contact (30)
    Item("C1", "contact", "Holding hand", "\"Hold the box down on the table with one hand\" while the deck is pulled",
         7, check_box_held),
    Item("C2", "contact", "Deck hand", "\"Take it between the thumb and fingers\" and keep it until it is set down", 7,
         check_deck_grasp),
    Item("C3", "contact", "All links", "Only the hands touch the box and the deck; nothing else is touched", 7,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Opening hand", "\"Lift the tuck flap ... with a fingertip\"", 4, check_flap_by_hand,
         gate=K.gate_event("E1", "flap opened"), gate_label="E1"),
    Item("C5", "contact", "Deck", "The deck is set down gently", 5,
         K.check_force_cap(DECK, "table", "E4", SET_FULL, SET_ZERO, what="deck-table force")),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Box", "The tuck flap is opened", 6,
         K.check_event("E1", "Flap opened at {t}.", "The flap was never opened (E1).")),
    Item("X2", "manipulation", "Deck", "The deck is slid toward the opening", 8,
         K.check_event("E2", "Sliding out at {t}.", "The deck never came 30 % out by hand (E2).")),
    Item("X3", "manipulation", "Deck", "The deck is out of the box", 12,
         K.check_event("E3", "Fully out at {t}.", "The deck never came fully out by hand (E3).")),
    Item("X4", "manipulation", "Deck", "The deck is set face down beside the box", 10,
         K.check_event("E4", "Set face down beside the box at {t}.", "Never set face down beside the box (E4).")),
    Item("X5", "manipulation", "Scene", "End state: deck face down beside the box on the table, box on the table, hands "
                                         "off", 9,
         K.check_end_state({"deck face down beside the box": end_deck_now, "box on the table, off the deck": end_box,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E5", "hands off"), gate_label="E5"),
]


def build_rubric() -> Rubric:
    return Rubric(task="deck_from_box", title="Take a deck of cards out of its box", items=list(ITEMS),
                  events=list(EVENTS))
