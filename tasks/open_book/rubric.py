"""open_book rubric (ADL-029, DRAFT): source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The pages' state is read from the book's logged hinge angles
(extra/book_hinge: e0 front board, e1..eN leaf groups; 0 = closed, pi = turned over to the left) and bend angles
(extra/book_bend), re-checked against the contacts (a hand must be on the bookmark or the turned pages when the book
opens) and the logged poses (the bookmark's position against the open book's outline). Judgment calls are marked
# CHOICE and listed in source/rubric.md section 6. Chain policy: X2 (open flat at the bookmark at the end) is the
success criterion; X3 (bookmark out and beside) stands alone; manner items (grip, force, landing speed, page care,
time, smoothness) score whenever their action happened.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BOOK, BM = "book", "bookmark"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
OPEN_DEG = 30.0               # chosen: "opened" = every element above the bookmark turned >= 30 deg
FLAT_DEG = 165.0              # chosen: "open flat" = the turned half >= 165 deg (it lies on the table at ~180)
CLOSED_DEG = 10.0             # chosen: the half below the bookmark stays <= 10 deg (lying on the table)
SPLIT_DEG = 20.0              # chosen: X5, a split elsewhere = an element >= 20 deg while its neighbour is < 10 deg
RISE_FROM_DEG = 5.0           # chosen: E2's rise window starts where the half above the bookmark was last < 5 deg
RISE_TOUCH_FRAC = 0.5         # chosen: a hand on the bookmark / that half on >= 50 % of the rise's frames (CHOICE 3)
PINCH_OUT_S = 0.3             # chosen (as C2): E4, the bookmark crosses out within 0.3 s of a removal pinch
FLAT_HOLD_S = 0.5             # chosen: E3 open flat held 0.5 s
LEAVE_HOLD_S = 1.0            # chosen: E6 open flat with no hand on the book for 1 s ("leave the book open flat")
STILL_HOLD_S = 0.5            # chosen (as the kit's STILL_S)
BESIDE_M = 0.20               # chosen: "beside" = the bookmark's centre within 20 cm of the open book's outline
OUT_MARGIN_M = 0.025          # chosen: "out" = its centre >= 2.5 cm outside the outline (half the card's width)
TIME_FULL, TIME_ZERO = 12.0, 24.0      # estimate (open ~2-4 s, estimate;
                                       # Jebsen-Taylor page-turning 4.0-4.3 s for 5 cards, V-cit) / chosen 24 s
FORCE_FULL, FORCE_ZERO = 10.0, 30.0    # chosen: peak hand force on the book (pages are turned with a few N)
LAND_FULL, LAND_ZERO = 180.0, 720.0    # chosen: deg/s of the turned half as it reaches 165 deg ("lay down gently")
BEND_FULL, BEND_ZERO = 30.0, 60.0      # chosen: page group bend ("not creased")
MOVE_FULL, MOVE_ZERO = 0.02, 0.06      # chosen: the book's displacement ("without moving the book")
END_MOVE_M = 0.03             # chosen: X6, the book within 3 cm of where it lay at the end
PINCH_BACK_S = 1.0            # chosen: C1 looks for the grip in the 1 s before E2
OBJ_TOUCH_N = K.OBJ_TOUCH_N   # chosen (kit default, drink_water CHOICE 10)


# ---- scene ---------------------------------------------------------------------------------------------------------
def bc(ctx) -> dict:
    return K.obj_const(ctx, BOOK)


def book_ents(ctx) -> list[str]:
    return ctx.memo("A4.book_ents", lambda: [e["entity"] for e in bc(ctx)["elements"]] + [bc(ctx)["entity"]])


def upper_ents(ctx) -> list[str]:
    k = int(bc(ctx)["bookmark_after"])
    return [e["entity"] for e in bc(ctx)["elements"][:k + 1]]


def xarr(ctx, key: str):
    """(T, n) log array extra/<key> (all columns; K.extra keeps only the first)."""
    a = ctx.log.arrays.get(f"extra/{key}")
    return None if a is None else np.asarray(a, np.float64).reshape(ctx.T, -1)


def hinge_deg(ctx) -> np.ndarray:
    def build():
        a = xarr(ctx, f"{BOOK}_hinge")
        if a is None:
            raise KeyError(f"log has no extra/{BOOK}_hinge (the book's hinge angles)")
        return np.degrees(np.asarray(a, float).reshape(ctx.T, -1))
    return ctx.memo("A4.hinge", build)


def bend_deg(ctx) -> np.ndarray:
    def build():
        a = xarr(ctx, f"{BOOK}_bend")
        return np.zeros((ctx.T, 1)) if a is None else np.degrees(np.asarray(a, float).reshape(ctx.T, -1))
    return ctx.memo("A4.bend", build)


def split(ctx):
    h = hinge_deg(ctx)
    k = int(bc(ctx)["bookmark_after"])
    return h[:, :k + 1], h[:, k + 1:]


def open_at(ctx, up_deg: float) -> np.ndarray:
    up, lo = split(ctx)
    return (up.min(axis=1) >= up_deg) & (lo.max(axis=1) <= CLOSED_DEG)


def hand_on(ctx, ents, sides=("R", "L")) -> np.ndarray:
    m = np.zeros(ctx.T, bool)
    for s in sides:
        m |= K.touching(ctx, K.hand(s).links, ents)
    return m


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    """mask true at any of the last n frames (inclusive)."""
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx + 1 - n)]) > 0


def outline_dist(ctx) -> np.ndarray:
    """Signed distance (m) of the bookmark's centre outside the OPEN book's outline (negative = inside), per frame. The
    outline, in the spine body's frame (on the hinge axis): x in [-Wb, Wb] (both halves), y in [-Lb/2, Lb/2]."""
    def build():
        Wb, Lb, _ = bc(ctx)["board"]
        pb, qb = K.obj_pose(ctx, BOOK)
        pm, _ = K.obj_pose(ctx, BM)
        loc = K.S.qinvrot(qb, pm - pb)
        dx = np.abs(loc[:, 0]) - Wb
        dy = np.abs(loc[:, 1]) - Lb / 2
        out = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
        inside = np.minimum(np.maximum(dx, dy), 0)
        return np.where((dx > 0) | (dy > 0), out, inside)
    return ctx.memo("A4.outline", build)


def bm_on_book(ctx) -> np.ndarray:
    return K.touching(ctx, BM, book_ents(ctx), threshold=OBJ_TOUCH_N)


def pinch_bm(ctx, side="R") -> np.ndarray:
    return K.grasped_by(ctx, side, BM, min_fingers=1).holds


# ---- events --------------------------------------------------------------------------------------------------------
def e2_detect(ctx):
    """CHOICE 3 (amended 2026-11-14): the opening must be the hand's. For each run of 'open at the bookmark'
    (30 deg), the rise that led to it (from the last frame the half above the bookmark was below 5 deg) must have a
    hand on the bookmark or on that half on >= 50 % of its frames. A book that opens with no hand on it (a faked or
    broken mechanism), or with a short tap only, does not fire E2."""
    m = open_at(ctx, OPEN_DEG)
    up, _ = split(ctx)
    low = up.min(axis=1) < RISE_FROM_DEG
    touch = hand_on(ctx, [BM] + upper_ents(ctx))
    starts, _ = B.runs(m)
    for s0 in starts:
        prev = np.flatnonzero(low[:s0])
        r0 = int(prev[-1]) if prev.size else 0
        w = touch[r0:s0 + 1]
        if w.size and w.mean() >= RISE_TOUCH_FRAC:
            return int(s0)
    return None


def new_pinch(ctx) -> np.ndarray:
    """Pinch frames (either hand on the bookmark) belonging to pinch episodes that START after E2: the opening pinch,
    however long it is held, is not the removal pinch (CHOICE 4)."""
    def build():
        f2 = ctx.event("E2")
        out = np.zeros(ctx.T, bool)
        if f2 is None:
            return out
        p = pinch_bm(ctx, "R") | pinch_bm(ctx, "L")
        s0, e0 = B.runs(p)
        for a_, b_ in zip(s0, e0):
            if a_ > f2:
                out[a_:b_] = True
        return out
    return ctx.memo("A4.new_pinch", build)


def e4_mask(ctx):
    """CHOICE 4: the bookmark crosses out of the book while held in a pinch that started after the opening (or within
    0.3 s of it ending: it may be laid down as it crosses)."""
    if ctx.event("E2") is None:
        return np.zeros(ctx.T, bool)
    held = recent(new_pinch(ctx), B.n_frames(PINCH_OUT_S, ctx.hz))
    return (outline_dist(ctx) >= OUT_MARGIN_M) & ~bm_on_book(ctx) & held


def e5_mask(ctx):
    on_table = K.touching(ctx, BM, "table", threshold=OBJ_TOUCH_N)
    free = ~K.touching(ctx, K.body_links(ctx), BM)
    d = outline_dist(ctx)
    return on_table & free & (d >= OUT_MARGIN_M) & (d <= BESIDE_M) & ~bm_on_book(ctx) & \
        K.still(ctx, BM, hold_s=STILL_HOLD_S)


def e6_detect(ctx):
    """After E3 (and after E5 when the bookmark was laid beside: CHOICE 4, no cliff for a bookmark left in): open
    flat with no body link on the book for 1 s."""
    a = ctx.event("E3")
    if a is None:
        return None
    b = ctx.event("E5")
    m = open_at(ctx, FLAT_DEG) & ~K.touching(ctx, K.body_links(ctx), book_ents(ctx))
    return B.first_held(m, ctx.hz, LEAVE_HOLD_S, max(a, b if b is not None else a) + 1)


EVENTS = [
    Event("E1", "R hand up", K.ev(lambda c: K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)),
          "R wrist z > table top"),
    Event("E2", "Book opened at the bookmark", e2_detect,
          "cover + groups above the bookmark reach >= 30 deg with the groups below <= 10 deg; a hand on the bookmark / "
          "that half on >= 50 % of the frames of the rise from 5 deg"),
    Event("E3", "Book open flat at the bookmark", K.ev(lambda c: open_at(c, FLAT_DEG), after="E2", hold_s=FLAT_HOLD_S),
          "after E2: the turned half >= 165 deg, the other half <= 10 deg, held 0.5 s"),
    Event("E4", "Bookmark out", K.ev(e4_mask, after="E2"),
          "after E2: in (or within 0.3 s of) a pinch that started after E2; centre >= 2.5 cm outside the outline; off "
          "the book"),
    Event("E5", "Bookmark laid beside the book", K.ev(e5_mask, after="E4"),
          "after E4: on the table, untouched, off the book, centre within 20 cm of its outline, still 0.5 s"),
    Event("E6", "Book left open flat", e6_detect,
          "after E3 (and E5 if it fired): open flat with no hand on the book for 1 s"),
    Event("E7", "R hand home", K.ev(lambda c: K.home_mask(c, "R"), after="E6"),
          "after E6: R wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    """CHOICE 2: the text's grip opens the book by the bookmark's end (thumb + finger); lifting the pages from below
    at the edge also opens it (half credit); a left-hand opening scores 0 here (the outcome items still count)."""
    f2 = ctx.event("E2")
    if f2 is None:
        return ItemResult(0.0, {}, "The book was never opened at the bookmark (E2 not detected).")
    lo = max(0, f2 - B.n_frames(PINCH_BACK_S, ctx.hz))
    if pinch_bm(ctx, "R")[lo:f2 + 1].any():
        return ItemResult(1.0, {"grip": "bookmark pinch"}, f"The right thumb and a finger held the bookmark's end as "
                          f"the book opened at it ({ctx.fmt_t(f2)}).")
    if K.touching(ctx, K.hand("R").links, upper_ents(ctx))[lo:f2 + 1].any():
        return ItemResult(0.5, {"grip": "pages lifted"}, "The right hand opened the book by lifting the cover and pages "
                          "(not by the bookmark's end): half credit.")
    return ItemResult(0.0, {"grip": "other"}, "The right hand did not open the book (another hand or no grip found).")


def check_c2(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "The bookmark was never taken out (E4 not detected).")
    lo = max(0, f4 - B.n_frames(0.3, ctx.hz))
    # v2 (2026-12-06): the page clip turns over with its leaf and ends at the LEFT page's outer
    # edge, so either hand's thumb + finger pinch counts (was: the right hand only).
    okR = bool(pinch_bm(ctx, "R")[lo:f4 + 1].any())
    okL = bool(pinch_bm(ctx, "L")[lo:f4 + 1].any())
    ok = okR or okL
    who = "right" if okR else "left"
    return ItemResult(float(ok), {"right_pinch": okR, "left_pinch": okL},
                      f"The {who} thumb and a finger held the bookmark as it came out of the book." if ok else
                      "The bookmark came out without a pinch (pushed out).")


def check_c5(ctx):
    up, _ = split(ctx)
    m = up.min(axis=1)
    f = B.first_true(m >= FLAT_DEG)
    if f is None or ctx.event("E2") is None:
        return ItemResult(0.0, {}, "The pages were never turned over flat.")
    lo = max(0, f - 3)
    v = float(np.abs(np.diff(m[lo:f + 2])).max() * ctx.hz) if f + 2 - lo >= 2 else 0.0
    return ItemResult(B.ramp(v, LAND_FULL, LAND_ZERO), {"deg_per_s": v},
                      f"The turned half reached {FLAT_DEG:.0f} deg at {v:.0f} deg/s (full credit <= {LAND_FULL:.0f}, "
                      f"0 at {LAND_ZERO:.0f}: laid down, not dropped).")


def check_m8(ctx):
    pb, _ = K.obj_pose(ctx, BOOK)
    d = float(np.linalg.norm(pb[:, :2] - pb[0, :2], axis=-1).max())
    return ItemResult(B.ramp(d, MOVE_FULL, MOVE_ZERO), {"max_disp_m": d},
                      f"The book moved at most {d * 100:.1f} cm on the table (full credit <= {MOVE_FULL * 100:.0f} cm, "
                      f"0 at {MOVE_ZERO * 100:.0f} cm).")


def check_x4(ctx):
    b = float(np.abs(bend_deg(ctx)).max())
    return ItemResult(B.ramp(b, BEND_FULL, BEND_ZERO), {"max_bend_deg": b},
                      f"Largest bend of a page group {b:.0f} deg (full credit <= {BEND_FULL:.0f}, 0 at {BEND_ZERO:.0f}: "
                      f"creased).")


def check_x5(ctx):
    """CHOICE 1: opened directly at the bookmark: before E2 no split opened elsewhere (inside the upper half or below
    the bookmark)."""
    f2 = ctx.event("E2")
    if f2 is None:
        return ItemResult(0.0, {}, "Never opened at the bookmark.")
    h = hinge_deg(ctx)[:f2 + 1]
    k = int(bc(ctx)["bookmark_after"])
    bad = []
    for j in range(h.shape[1] - 1):
        if j == k:
            continue
        m = (h[:, j] >= SPLIT_DEG) & (h[:, j + 1] < CLOSED_DEG)
        if m.any():
            bad.append(j)
    ok = not bad
    return ItemResult(float(ok), {"other_splits": bad},
                      "The book was opened directly at the bookmark." if ok else
                      f"Before opening at the bookmark the book was opened elsewhere (after element(s) {bad}).")


def end_open_flat(ctx, f):
    return bool(open_at(ctx, FLAT_DEG)[f])


def end_in_place(ctx, f):
    pb, _ = K.obj_pose(ctx, BOOK)
    return bool(np.linalg.norm(pb[f, :2] - pb[0, :2]) <= END_MOVE_M)


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), book_ents(ctx) + [BM])[f])


def check_x2(ctx):
    f = ctx.T - 1
    up, lo = split(ctx)
    ok = bool(open_at(ctx, FLAT_DEG)[f])
    return ItemResult(float(ok), {"upper_min_deg": float(up[f].min()), "lower_max_deg": float(lo[f].max())},
                      f"At the end the half above the bookmark is turned {up[f].min():.0f} deg (needs >= {FLAT_DEG:.0f}) "
                      f"and the half below lies at {lo[f].max():.0f} deg (needs <= {CLOSED_DEG:.0f}): "
                      + ("open flat at the bookmarked pages." if ok else "not open flat at the bookmark."))


def check_x3(ctx):
    f = ctx.T - 1
    d = float(outline_dist(ctx)[f])
    out = d >= OUT_MARGIN_M and not bool(bm_on_book(ctx)[f]) and ctx.event("E4") is not None   # taken out (E4)
    beside = out and d <= BESIDE_M and bool(K.touching(ctx, BM, "table", threshold=OBJ_TOUCH_N)[f]) and \
        not bool(K.touching(ctx, K.body_links(ctx), BM)[f])
    return ItemResult(0.5 * out + 0.5 * beside, {"outline_dist_m": d, "out": out, "beside": beside},
                      f"At the end the bookmark's centre is {d * 100:.1f} cm from the open book's outline "
                      f"({'out of the book' if out else 'still in / on the book'}"
                      f"{', resting beside it on the table' if beside else ''}).")


ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [BOOK, BM, "table:top"], "L_hand": [BOOK, BM, "table:top"]}   # v2: L may take the clip off


def allowed(ctx):
    """The book's entities are named per element; expand 'book' to them."""
    a = {}
    for g, ents in ALLOWED.items():
        out = []
        for e in ents:
            out += book_ents(ctx) if e == BOOK else [e]
        a[g] = out
    return a


def check_c3(ctx):
    return K.check_allowed_contacts(allowed(ctx))(ctx)


def check_c4(ctx):
    return K.check_force_cap(K.hand("R").links, book_ents(ctx), ("window", "E1", "E3"),
                             FORCE_FULL, FORCE_ZERO, what="right-hand force on the book while opening and turning")(ctx)


def check_m4(ctx):
    return K.check_plausibility([BOOK, BM], reach=("R", ("onset", "E2"), "E2"))(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E2", "<", "E4"), ("E4", "<", "E5"),
                        ("E3", "<", "E6"), ("E5", "<", "E6"), ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_m4, multiplier="progress"),
    Item("M5", "motion", "R wrist", "The right hand \"reaches to the right edge of the book\"", 2,
         K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "R wrist", "The pages are turned over \"in one continuous movement\"", 2,
         K.check_smoothness("R", ("E2", "E3"), what="the page turn")),
    Item("M7", "motion", "R hand", "The right hand \"returns to the lap\"", 3, K.check_home("R"),
         gate=K.gate_event("E6", "book left open"), gate_label="E6"),
    Item("M8", "motion", "Book", "The book is opened \"without moving the book\"", 3, check_m8,
         gate=K.gate_event("E2", "book opened"), gate_label="E2"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The right thumb and index finger lift the bookmark's end to open the book", 6,
         check_c1),
    Item("C2", "contact", "Hands", "A thumb and index finger take the bookmark out", 6, check_c2),   # v2: either hand
    Item("C3", "contact", "All links", "Only the hands touch the book and the bookmark, and nothing else is touched", 6,
         check_c3, multiplier="progress"),
    Item("C4", "contact", "Hands", "The book is handled with person-like force", 4, check_c4),
    Item("C5", "contact", "Book", "The turned pages are \"laid down gently\"", 4, check_c5),
    Item("C6", "contact", "Hands", "Both hands \"let go of the book\" and it stays open", 4,
         K.check_event("E6", "Left open flat with no hand on it at {t}.", "The book was never left open flat (E6).")),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Book", "The book is opened at the bookmark", 8,
         K.check_event("E2", "Opened at the bookmark at {t}.", "Never opened at the bookmark (E2 not detected).")),
    Item("X2", "manipulation", "Book", "End state: the book lies open flat at the bookmarked pages", 15, check_x2),
    Item("X3", "manipulation", "Bookmark", "End state: the bookmark is out of the book and lies beside it", 10, check_x3),
    Item("X4", "manipulation", "Pages", "The pages are not creased", 5, check_x4,
         gate=K.gate_event("E2", "book opened"), gate_label="E2"),
    Item("X5", "manipulation", "Book", "The book is opened directly at the bookmark", 4, check_x5,
         gate=K.gate_event("E2", "book opened"), gate_label="E2"),
    Item("X6", "manipulation", "Scene", "End state: the book where it lay, open flat, hands off", 3,
         K.check_end_state({"open flat": end_open_flat, "in place": end_in_place, "hands off": end_hands_off}),
         gate=K.gate_item("X1", what="opened at the bookmark"), gate_label="X1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="open_book", title="Open a book to the bookmarked page", items=list(ITEMS), events=list(EVENTS))
