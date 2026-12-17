"""wallet_card_cash rubric (DRAFT): tasks/wallet_card_cash/source/rubric.md on simulation logs,
built on hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. The success criterion has three parts (card in a slot, bills in the
compartment, wallet closed): X2, X3 and X4/X5. Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand may do each step.
  2. Open / closed = the angle between the two leaves' faces from their logged poses (path-independent), with a body
     link on the left leaf in the second before (moved by the body; the hand is C5's manner).
  3-4. In the slot / pocket = the object's centre inside the pocket outline, >= 60 % of its height along the insertion
     axis inside, its bottom face in the pocket's gap, its long side within 15 deg of the pocket's, touched by the body
     in the 0.5 s before (not tossed in).
  5. Card and notes in either order.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
WALLET, LEFT, CARD, BILLS = "wallet", "wallet_left", "card", "bills"

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
LIFT_M = 0.01                 # chosen: lifted = 1 cm over its start, off the table (the slots are 2.5 mm up)
OPEN_DEG = 30.0               # chosen: "open" = the leaves within 30 deg of flat
CLOSED_DEG = 165.0            # chosen: "closed" = the leaves within 15 deg of folded shut
MOVED_S = 1.0                 # chosen: a body link on the left leaf within 1 s before it opens / closes
TOUCH_S = 0.5                 # chosen: a body link on the card / notes within 0.5 s before it is in (not tossed)
IN_FRAC = 0.6                 # chosen: >= 60 % of the height along the insertion axis inside the pocket
GAP_TOL_M = 0.002             # chosen: the bottom face within the pocket's gap +- 2 mm
GAP_TOL_UP_M = 0.0005         # chosen (v4): above the gap at most 0.5 mm (a card ON the 1 mm panel of the 2.8 mm slot sits 1 mm above it)
AXIS_DEG = 15.0               # chosen: the long side within 15 deg of the pocket's
OFF_S = 0.5                   # chosen: hands off for 0.5 s (end of the task)
TIME_FULL, TIME_ZERO = 30.0, 60.0      # chosen: no timed human data found; ~10-15 s estimated for a person, full credit
                                       # at ~2x, 0 at ~4x
RELEASE_S = 0.2              # chosen (the kit's HOLD_S): the hand has let go after 0.2 s off the part (CHOICE WC-Q1)
PEAK_HOLD_S = 0.05            # chosen (CHOICE 1): a force counts when held >= 50 ms (3 frames at 60 Hz)
INSERT_FULL, INSERT_ZERO = 10.0, 25.0  # chosen: peak object-wallet force while sliding in (a card forced into a slot)

ALLOWED = {**K.ALLOWED_SEATED, "hands": [WALLET, LEFT, CARD, BILLS, "table"]}  # v7: the hands may touch the table anywhere (the 15-22 mm overhang is picked from under its lip)


# ---- geometry -----------------------------------------------------------------------------------------------------
def leaf_angle(ctx) -> np.ndarray:
    """(T,) angle between the leaves' face normals (rad): 0 open flat, pi closed."""
    def build():
        _, qw = K.obj_pose(ctx, WALLET)
        _, ql = K.obj_pose(ctx, LEFT)
        z = np.array([0.0, 0.0, 1.0])
        zw = S.qrot(qw, np.broadcast_to(z, (len(qw), 3)))
        zl = S.qrot(ql, np.broadcast_to(z, (len(ql), 3)))
        return np.arccos(np.clip((zw * zl).sum(-1), -1.0, 1.0))
    return ctx.memo("leaf_angle", build)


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


def inside(ctx, obj: str, key: str) -> np.ndarray:
    """(T,) obj sits in the wallet pocket `key` (card_slot | bill_pocket) by reading 3."""
    def build():
        c = K.obj_const(ctx, WALLET)[key]
        lo, hi = np.asarray(c["lo"], float), np.asarray(c["hi"], float)
        pf, qf = K.obj_pose(ctx, c["frame"])
        po, qo = K.obj_pose(ctx, obj)
        a_lo, a_hi = (np.asarray(v, float) for v in K.obj_const(ctx, obj)["aabb"])
        half = 0.5 * (a_hi - a_lo)
        loc = S.qinvrot(qf, po - pf)                          # the object's bottom-face centre in the pocket frame
        ex = S.qinvrot(qf, S.qrot(qo, np.broadcast_to([1.0, 0, 0], po.shape)))   # its long axis in the pocket frame
        ez = S.qinvrot(qf, S.qrot(qo, np.broadcast_to([0, 0, 1.0], po.shape)))
        ax = np.abs(ex[:, 0]) >= np.cos(AXIS_DEG * DEG)
        flat = np.abs(ez[:, 2]) >= np.cos(AXIS_DEG * DEG)
        cx = (loc[:, 0] >= lo[0]) & (loc[:, 0] <= hi[0])
        y0, y1 = loc[:, 1] - half[1], loc[:, 1] + half[1]
        frac = np.clip(np.minimum(y1, hi[1]) - np.maximum(y0, lo[1]), 0, None) / (2 * half[1])
        z = (loc[:, 2] >= lo[2] - GAP_TOL_M) & (loc[:, 2] <= hi[2] + (GAP_TOL_UP_M if key == "card_slot" else GAP_TOL_M))
        return cx & (frac >= IN_FRAC) & z & ax & flat
    return ctx.memo(("inside", obj, key), build)


def grasp(ctx, side, obj):
    # v4: the card counts as grasped in a KEY pinch (thumb pad on top, the radial side of ONE index
    # beneath, opposed): the everyday card grip. Thumb + opposition are still required (a touch / one-finger push fails).
    return K.grasped_by(ctx, side, obj, min_fingers=1)     # v5: the folded notes too (the same key pinch)


def held_any(ctx, obj) -> np.ndarray:
    return ctx.memo(("held_any", obj), lambda: grasp(ctx, "R", obj).holds | grasp(ctx, "L", obj).holds)


def holder(ctx, obj, eid) -> str:
    f = ctx.event(eid)
    if f is None:
        return "R" if obj == CARD else "L"
    return "R" if bool(grasp(ctx, "R", obj).holds[f]) else "L"


def _after(*eids):
    def start(ctx):
        fs = [ctx.event(e) for e in eids]
        return None if any(f is None for f in fs) else max(fs) + 1
    return start


def in_slot(ctx):
    return inside(ctx, CARD, "card_slot")


def in_pocket(ctx):
    return inside(ctx, BILLS, "bill_pocket")


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    m = ~K.touching(ctx, K.body_links(ctx), [WALLET, LEFT, CARD, BILLS])
    return B.first_held(m, ctx.hz, OFF_S, f6 + 1)


EVENTS = [
    Event("E1", "Wallet opened", K.ev(lambda c: (leaf_angle(c) <= OPEN_DEG * DEG) & body_on(c, [LEFT], MOVED_S)),
          "the leaves within 30 deg of flat, a body link on the left leaf within the second before"),
    Event("E2", "Card lifted", K.ev(lambda c: held_any(c, CARD) & K.lifted(c, CARD, LIFT_M)),
          "a hand grasps the card, >= 1 cm over its start, touching neither table nor floor"),
    Event("E3", "Card in the slot", K.ev(lambda c: in_slot(c) & body_on(c, [CARD], TOUCH_S), after=_after("E1", "E2")),
          "after E1 and E2: the card in the slot by reading 3, touched by the body within 0.5 s before"),
    Event("E4", "Notes lifted", K.ev(lambda c: held_any(c, BILLS) & K.lifted(c, BILLS, LIFT_M)),
          "a hand grasps the notes, >= 1 cm over their start, off the table"),
    Event("E5", "Notes in the pocket", K.ev(lambda c: in_pocket(c) & body_on(c, [BILLS], TOUCH_S),
                                            after=_after("E1", "E4")),
          "after E1 and E4: the notes in the bill pocket by reading 4, touched within 0.5 s before"),
    Event("E6", "Wallet closed", K.ev(lambda c: (leaf_angle(c) >= CLOSED_DEG * DEG) & body_on(c, [LEFT], MOVED_S)
                                      & in_slot(c) & in_pocket(c), after=_after("E3", "E5")),
          "after E3 and E5: the leaves within 15 deg of closed, a body link on the left leaf within 1 s before, card "
          "and notes still in"),
    Event("E7", "Hands off", e7, "after E6: no body link on the wallet, card or notes for >= 0.5 s"),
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
    """First frame a hand link touches the left leaf (the opening reach's end), and that hand."""
    def build():
        out = []
        for side in ("R", "L"):
            m = K.touching(ctx, K.hand(side).links, [LEFT])
            idx = np.flatnonzero(m)
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_leaf_touch", build)


def check_plausible(ctx):
    f, side = first_leaf_touch(ctx)
    return K.check_plausibility([WALLET, CARD, BILLS], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    """M8: the opening reach (onset -> the first hand contact with the leaf): path / straight line (as tv_remote M6)."""
    f, side = first_leaf_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the wallet detected (no hand touched the leaf, or no movement onset).")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho},
                      f"The reach to the wallet's leaf: path / straight line = {rho:.2f} (full credit <= "
                      f"{K.PATH_FULL}, 0 at {K.PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def check_hold(obj, a, b, what):
    def check(ctx):
        return K.check_predicate(lambda c: grasp(c, holder(c, obj, a), obj), a, b, what=what)(ctx)
    return check


def held_peak(F: np.ndarray, n: int) -> float:
    """CHOICE 1: the largest force held on n consecutive frames (max over windows of the window minimum), so
    a one- or two-frame contact spike at the lip does not count."""
    if F.size == 0:
        return 0.0
    if F.size < n:
        return float(F.min())
    w = np.lib.stride_tricks.sliding_window_view(F, n)
    return float(w.min(axis=1).max())


def let_go(ctx, ents, f: int, cap: int | None = None) -> int:
    """CHOICE WC-Q1 (AUTHORING 14 hole 21, the window's END): the first frame >= f from which no hand touches `ents` for
    >= RELEASE_S, capped at `cap` (the last frame if the hand never lets go). A force window that ends at the in /
    seated event misses a press made after the part is in, before the hand lets go."""
    free = ~K.touching(ctx, list(K.hand("R").links) + list(K.hand("L").links), list(ents))
    r = B.first_held(free, ctx.hz, RELEASE_S, f)
    r = ctx.T - 1 if r is None else int(r)
    return r if cap is None else min(r, cap)


def check_insert_force(ctx):
    parts, ev, notes = [], {}, []
    for obj, a, b, name in ((CARD, "E2", "E3", "card"), (BILLS, "E4", "E5", "notes")):
        sl = ctx.window(a, b)
        if sl is None or ctx.event(b) is None:
            parts.append(0.0)
            notes.append(f"the {name} never went in ({b} not detected)")
            continue
        sl = slice(sl.start, let_go(ctx, K.obj_entities(ctx, obj), ctx.event(b), ctx.event("E6")) + 1)  # WC-Q1
        pk = held_peak(K.force(ctx, obj, [WALLET, LEFT])[sl], max(1, B.n_frames(PEAK_HOLD_S, ctx.hz)))
        parts.append(B.ramp(pk, INSERT_FULL, INSERT_ZERO))
        ev[name] = pk
        notes.append(f"peak {name}-wallet force from the lift to the let-go {pk:.1f} N")
    return ItemResult(float(np.mean(parts)), ev, "; ".join(notes).capitalize() +
                      f" (full credit <= {INSERT_FULL:g} N, 0 at {INSERT_ZERO:g} N; half the item each).")


def check_leaf_by_hand(ctx):
    sc, notes = 0.0, []
    for eid, what in (("E1", "opened"), ("E6", "closed")):
        f = ctx.event(eid)
        if f is None:
            notes.append(f"never {what} ({eid})")
            continue
        ok = bool(hand_on(ctx, [LEFT], MOVED_S)[f])
        sc += 0.5 * ok
        notes.append(f"{what} {'with a hand' if ok else 'without a hand on the leaf'}")
    return ItemResult(sc, {}, "The wallet was " + "; ".join(notes) + " (half the item each).")


def end_closed(ctx, f):
    return bool(leaf_angle(ctx)[f] >= CLOSED_DEG * DEG)


def end_card(ctx, f):
    return bool(in_slot(ctx)[f])


def end_bills(ctx, f):
    return bool(in_pocket(ctx)[f])


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), [WALLET, LEFT, CARD, BILLS])[f])


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in a sensible order", 5,
         K.check_order([("E1", "<", "E3"), ("E1", "<", "E5"), ("E2", "<", "E3"), ("E4", "<", "E5"),
                        ("E3", "<", "E6"), ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         check_plausible, multiplier="progress"),
    Item("M5", "motion", "Card hand", "The card is brought to the wallet in one smooth movement", 2,
         check_carry(CARD, "E2", "E3", "the card's carry")),
    Item("M6", "motion", "Notes hand", "The notes are brought to the wallet in one smooth movement", 2,
         check_carry(BILLS, "E4", "E5", "the notes' carry")),
    Item("M7", "motion", "Both hands", "\"Both hands return to rest on your lap\"", 3, check_homes,
         gate=K.gate_event("E7", "hands off"), gate_label="E7"),
    Item("M8", "motion", "Opening hand", "The hand reaches toward the wallet directly", 2, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Card hand", "The card stays in the hand's pinch from lift to the slot", 6,
         check_hold(CARD, "E2", "E3", "the grasp on the card")),
    Item("C2", "contact", "Notes hand", "The notes stay in the hand's pinch from lift to the pocket", 6,
         check_hold(BILLS, "E4", "E5", "the grasp on the notes")),
    Item("C3", "contact", "All links", "Only the hands touch the wallet, card and notes; nothing else is touched", 7,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Card / notes", "The card and the notes are slid in, not forced", 6, check_insert_force),
    Item("C5", "contact", "Hands", "\"Lift the top leaf by its free edge ... lift the left half\": opened and closed "
                                   "with a hand", 5, check_leaf_by_hand),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Wallet", "The wallet is opened flat", 5,
         K.check_event("E1", "Opened at {t}.", "Never opened (E1).")),
    Item("X2", "manipulation", "Card", "The card is in a card slot", 12,
         K.check_event("E3", "Card in the slot at {t}.", "The card never got into the slot (E3).")),
    Item("X3", "manipulation", "Notes", "The notes are in the bill compartment", 12,
         K.check_event("E5", "Notes in the pocket at {t}.", "The notes never got into the pocket (E5).")),
    Item("X4", "manipulation", "Wallet", "The wallet is folded closed over both", 8,
         K.check_event("E6", "Closed with both inside at {t}.", "Never closed with the card and notes inside (E6).")),
    Item("X5", "manipulation", "Scene", "End state: wallet closed, card in its slot, notes in the pocket, hands off", 8,
         K.check_end_state({"wallet closed": end_closed, "card in the slot": end_card, "notes in the pocket": end_bills,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E7", "hands off"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="wallet_card_cash", title="Put a card and cash into a wallet", items=list(ITEMS),
                  events=list(EVENTS))
