"""dust_bookshelf (ADL-066) rubric: take the duster from its holder, run it along each shelf around the items, put it
back (source/rubric.md; text.md).

100 = Motion 25 + Contact 30 + Manipulation 45. Either hand may hold the duster (AUTHORING 14.1); the other is the idle
hand. "Dusted" = coverage of each shelf's free area by the duster HEAD's contact points while the duster is held (2 cm
cells, a cell counts when a contact point passes within 3 cm), times a ramp on the band between the items (the
text asks for "between and around the items"). The shelves' coverage is scored as a ramp (no cliff);
the return chain hangs on the lift (E3) only. Manner items never gate an event.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
DUSTER, HUTCH, HOLDER = "duster", "hutch", "holder"
ITEMS_ = ["mug", "can", "glass", "can_2"]

# ---- thresholds (source/rubric.md section 5) -----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote)
OPPOSER = "thumb_or_palm"     # v4: a fist round the 20 mm handle is opposed by the palm; the 90 deg opposition rule stays
LIFT_OUT_M = 0.09             # derived: the handle's end clears the 8 cm holder tube (+1 cm) (task.yaml)
CELL_M = 0.02                 # chosen: coverage grid
BRUSH_R = 0.03                # derived: half the head's 70 mm width (catalog.d/A11 hand_duster_short)
ITEM_MARGIN = 0.03            # derived: as BRUSH_R (the head cannot brush closer to an item without touching it)
COVER_FULL, COVER_ZERO = 0.70, 0.30    # chosen: share of a shelf's free area brushed (text reading 2)
BAND_DY = 0.02                # chosen: the between-items band starts 2 cm in front of the items'
                              # centre line and runs to the back panel
BAND_FULL, BAND_ZERO = 0.50, 0.10      # chosen: share of the between-items band brushed
BOARD_DZ = 0.012              # chosen: a contact point within 12 mm of the board's top is on the board
HEAD_Z = 0.18                 # derived: duster-frame z of the handle / head boundary (catalog.d/A11)
HEAD_SHARE = (0.9, 0.5)       # chosen: share of the duster-board contact frames made with the head (full / zero)
HANDLE_SHARE = (0.9, 0.5)     # chosen: share of the hand's contacts on the handle (full / zero)
PRESS_FULL, PRESS_ZERO = 5.0, 20.0     # chosen: 95th percentile duster-shelf force while dusting (N; light brushing)
ITEM_MOVE_M, ITEM_TURN = 0.005, 5 * DEG   # chosen: an item "undisturbed" (text reading 4)
ITEM_TIP = 30 * DEG           # chosen: never tipped more than this
HOLD_XY, HOLD_Z, HOLD_TILT = 0.006, 0.01, 15 * DEG   # derived: tube clearance 1.5 mm + tilt / chosen (reading 6)
TOUCHDOWN_S = 0.1             # chosen (the shared set-down rule; AUTHORING 14 hole 7)
CARRY_FULL, CARRY_ZERO = 0.95, 0.70    # chosen: share of frames lift -> return with the duster grasped
SETDOWN_FULL, SETDOWN_ZERO = 5.0, 20.0   # chosen: peak duster-holder force at the return (~8x / 34x its 0.6 N weight)
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate: ~15-20 s for a person (reach + take 2 s, two shelves 5-7 s each, return
                                       # 2 s) + margin / chosen
HOME_FULL, HOME_ZERO = 0.05, 0.20      # chosen (as drink_water / tv_remote)

ALLOWED = {**K.ALLOWED_SEATED, "hands": [DUSTER, HOLDER, HUTCH, "table:top"], "forearms": ["table:top", HUTCH],
           # AUTHORING 14 hole 18: the upper arm may rest on / brush the bookcase being dusted
           "RightArm": [HUTCH], "LeftArm": [HUTCH]}
SETDOWN_WIN_S = 0.3           # chosen (K.check_force_cap default): margin before the in-holder run (C6)


class Scene:
    def __init__(self, C: dict):
        h = C["objects"][HUTCH]
        self.p0 = np.asarray(h["pos"], float)
        self.q0 = np.asarray(h["quat"], float)
        it = h["interior"]
        self.boards = [float(b["z_top_world"]) for b in h["boards"]][:2]      # the two shelf surfaces inside
        xs = np.arange(it["x_lo"] + CELL_M / 2, it["x_hi"] - CELL_M / 2 + 1e-9, CELL_M)
        ys = np.arange(it["y_lo"] + CELL_M / 2, it["y_hi"] - CELL_M / 2 + 1e-9, CELL_M)
        X, Y = np.meshgrid(xs, ys)
        loc = np.c_[X.ravel(), Y.ravel(), np.zeros(X.size)]
        self.cells_all = self.p0 + S.qrot(np.broadcast_to(self.q0, (len(loc), 4)), loc)
        self.box = (it["x_lo"], it["x_hi"], it["y_lo"], it["y_hi"])
        hc = C["objects"][HOLDER]
        self.holder_xy = np.asarray(hc["pos"], float)[:2]


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hand_links(ctx):
    return list(K.hand("R").links) + list(K.hand("L").links)


def holder_side(ctx) -> str:
    def build():
        fr = {s: B.first_held(K.grasped_by(ctx, s, DUSTER, opposer=OPPOSER).holds, ctx.hz, HOLD_S, 0) for s in ("R", "L")}
        got = {s: f for s, f in fr.items() if f is not None}
        return min(got, key=got.get) if got else "R"
    return ctx.memo("side", build)


def grasp_any(ctx):
    return ctx.memo("g_any", lambda: K.grasped_by(ctx, "R", DUSTER, opposer=OPPOSER).holds | K.grasped_by(ctx, "L", DUSTER, opposer=OPPOSER).holds)


def item_start(ctx):
    def build():
        out = {}
        for n in ITEMS_:
            p, q = K.obj_pose(ctx, n)
            c = K.obj_const(ctx, n)
            out[n] = (p[0], float(c.get("radius", 0.04)))
        return out
    return ctx.memo("items0", build)


def free_cells(ctx, k: int) -> np.ndarray:
    """(n, 2) world xy of shelf k's free-area cells (k 0 = lower shelf, 1 = upper)."""
    def build():
        s = sc(ctx)
        cells = s.cells_all[:, :2]
        keep = np.ones(len(cells), bool)
        zb = s.boards[k]
        for p, r in item_start(ctx).values():
            if abs(p[2] - zb) <= 0.02:
                keep &= np.linalg.norm(cells - p[:2], axis=1) > r + ITEM_MARGIN
        return cells[keep]
    return ctx.memo(("cells", k), build)


def head_contacts(ctx):
    """Per frame: the duster-hutch contact point (force-weighted), whether it is on a shelf (which), made by the head,
    with the duster held."""
    def build():
        s = sc(ctx)
        pt = ctx.ct.point(DUSTER, HUTCH)
        on = K.touching(ctx, [DUSTER], [HUTCH], threshold=K.OBJ_TOUCH_N) & ~np.isnan(pt[:, 0])
        p, q = K.obj_pose(ctx, DUSTER)
        loc = S.qinvrot(q, np.where(np.isnan(pt), p, pt) - p)
        head = loc[:, 2] >= HEAD_Z
        which = np.full(ctx.T, -1)
        hl = S.qinvrot(np.broadcast_to(s.q0, (ctx.T, 4)), np.where(np.isnan(pt), s.p0, pt) - s.p0)
        inside = (hl[:, 0] >= s.box[0]) & (hl[:, 0] <= s.box[1]) & (hl[:, 1] >= s.box[2]) & (hl[:, 1] <= s.box[3])
        for k, zb in enumerate(s.boards):
            which[on & inside & (np.abs(pt[:, 2] - zb) <= BOARD_DZ)] = k
        return {"pt": pt, "on": on, "head": head, "which": which, "held": grasp_any(ctx)}
    return ctx.memo("hc", build)


def first_hit(ctx, k: int) -> np.ndarray:
    """(n,) first frame each free cell of shelf k is brushed by the held duster's head (ctx.T = never)."""
    def build():
        hc = head_contacts(ctx)
        cells = free_cells(ctx, k)
        sel = np.nonzero((hc["which"] == k) & hc["head"] & hc["held"])[0]
        if not len(sel) or not len(cells):
            return np.full(len(cells), ctx.T, int)
        d = np.linalg.norm(hc["pt"][sel, None, :2] - cells[None, :, :], axis=2) <= BRUSH_R
        return np.where(d.any(axis=0), sel[np.argmax(d, axis=0)], ctx.T)
    return ctx.memo(("first", k), build)


def _cum_share(ctx, first) -> np.ndarray:
    hits = np.bincount(np.minimum(first, ctx.T), minlength=ctx.T + 1)[:ctx.T]
    return np.cumsum(hits) / len(first)


def coverage(ctx, k: int):
    """(T,) cumulative share of shelf k's free area brushed by the held duster's head."""
    def build():
        f = first_hit(ctx, k)
        return _cum_share(ctx, f) if len(f) else np.zeros(ctx.T)
    return ctx.memo(("cov", k), build)


def band_cells(ctx, k: int) -> np.ndarray:
    """bool mask over free_cells(ctx, k): the between-items band = free cells whose bookcase-frame x
    lies between the shelf's two items' exclusion discs and whose y is at most BAND_DY in front of the items' centre
    line (to the back panel); from the items' start poses."""
    def build():
        s = sc(ctx)
        cells = free_cells(ctx, k)
        its = [(p, r) for p, r in item_start(ctx).values() if abs(p[2] - s.boards[k]) <= 0.02]
        if len(its) < 2 or not len(cells):
            return np.zeros(len(cells), bool)
        loc = lambda xy: S.qinvrot(np.broadcast_to(s.q0, (len(xy), 4)), np.c_[xy, np.full(len(xy), s.p0[2])] - s.p0)
        cl, il = loc(cells), loc(np.array([p[:2] for p, _ in its]))
        rs = np.array([r for _, r in its])
        a, b = int(np.argmin(il[:, 0])), int(np.argmax(il[:, 0]))
        x_lo, x_hi = il[a, 0] + rs[a] + ITEM_MARGIN, il[b, 0] - rs[b] - ITEM_MARGIN
        y_lo = min(il[a, 1], il[b, 1]) - BAND_DY
        return (cl[:, 0] > x_lo) & (cl[:, 0] < x_hi) & (cl[:, 1] >= y_lo - 1e-6)
    return ctx.memo(("band", k), build)


def band_coverage(ctx, k: int):
    """(T,) cumulative share of shelf k's between-items band brushed (1 if the shelf has no band)."""
    def build():
        f = first_hit(ctx, k)[band_cells(ctx, k)]
        return _cum_share(ctx, f) if len(f) else np.ones(ctx.T)
    return ctx.memo(("bandcov", k), build)


def in_holder(ctx):
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, DUSTER)
        xy = np.linalg.norm(p[:, :2] - s.holder_xy, axis=1) <= HOLD_XY
        z = np.abs(p[:, 2] - p[0, 2]) <= HOLD_Z
        return xy & z & (K.tilt(ctx, DUSTER) <= HOLD_TILT)
    return ctx.memo("in_holder", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = K.table_top(ctx)
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        m |= K.link_pose(ctx, K.hand(s).palm)[0][:, 2] > z
    return B.first_true(m, 0)


def e2(ctx):
    return B.first_held(K.grasped_by(ctx, holder_side(ctx), DUSTER, opposer=OPPOSER).holds, ctx.hz, HOLD_S, 0)


def e3(ctx):
    return B.first_true(K.held_lifted(ctx, holder_side(ctx), DUSTER, LIFT_OUT_M, opposer=OPPOSER).holds, B.after(ctx.event("E2")))


def cover_event(k):
    def detect(ctx):
        st = B.after(ctx.event("E3"))
        return None if st is None else B.first_true((coverage(ctx, k) >= COVER_FULL)
                                                    & (band_coverage(ctx, k) >= BAND_FULL), st)
    return detect


def e6(ctx):
    st = B.after(ctx.event("E3"))
    if st is None:
        return None
    sm = in_holder(ctx)
    ok = sm & K.still(ctx, DUSTER)
    hand_on = K.touching(ctx, hand_links(ctx), [DUSTER])
    w = B.n_frames(TOUCHDOWN_S, ctx.hz)
    f = B.first_true(ok, st)
    while f is not None:
        f0 = f
        while f0 > st and sm[f0 - 1]:
            f0 -= 1
        if hand_on[max(0, f0 - w):f0 + w + 1].any():
            return f
        end = f
        while end < ctx.T and sm[end]:
            end += 1
        f = B.first_true(ok, end) if end < ctx.T else None
    return None


def e7(ctx):
    f = ctx.event("E6")
    if f is None:
        return None
    return B.first_held(~K.touching(ctx, hand_links(ctx), [DUSTER]), ctx.hz, HOLD_S, f + 1)


def e8(ctx):
    f = ctx.event("E7")
    return None if f is None else B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), f + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Duster grasped", e2, "a hand: thumb or palm opposing >= 2 fingers across the duster, held >= 0.2 s"),
    Event("E3", "Duster out of its holder", e3, "after E2: that hand alone holds it >= 9 cm up (the handle's end above "
          "the tube)"),
    Event("E4", "Lower shelf dusted", cover_event(0), "after E3: the held duster's head has brushed >= 70 % of the lower "
          "shelf's free area and >= 50 % of its band between the items"),
    Event("E5", "Upper shelf dusted", cover_event(1), "after E3: >= 70 % of the upper shelf's free area and >= 50 % of "
          "its band between the items"),
    Event("E6", "Duster back in its holder", e6, "after E3: in the holder (<= 6 mm off its axis, at its start height "
          "+-1 cm, upright <= 15 deg), still, a hand on it within 0.1 s of coming to rest"),
    Event("E7", "Duster let go", e7, "after E6: no hand on the duster for >= 0.2 s"),
    Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    f1 = ctx.event("E7")
    if not on or f1 is None:
        return ItemResult(0.0, {}, "The duster was never put back and let go (E7): no time to judge.")
    dt = (f1 - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to letting go of the returned duster: {dt:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_plaus(ctx):
    return K.check_plausibility([DUSTER] + ITEMS_, reach=(holder_side(ctx), ("onset", "E2"), "E2"))(ctx)


def check_path(ctx):
    return K.check_path_ratio(holder_side(ctx), "E2")(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def check_idle(ctx):
    side = K.other(holder_side(ctx))
    r = K.check_idle_hand(side)(ctx)
    return ItemResult(r.score, r.evidence, f"The idle ({side}) hand: " + r.note)


def check_carry(ctx):
    sl = ctx.window("E3", "E6", a_open=True, b_open=True)
    if sl is None:
        return ItemResult(0.0, {}, "Never taken out and put back (E3 / E6).")
    held = B.frac(K.grasped_by(ctx, holder_side(ctx), DUSTER, opposer=OPPOSER).holds[sl])
    return ItemResult(B.ramp(held, CARRY_FULL, CARRY_ZERO) if held < CARRY_FULL else 1.0, {"held_frac": held},
                      f"Between taking it out and putting it back the duster is in the hand's grasp on {held:.0%} of "
                      f"frames (full credit >= {CARRY_FULL:.0%}, 0 at {CARRY_ZERO:.0%}).")


def share_ramp(x, full, zero):
    return float(np.clip((x - zero) / (full - zero), 0.0, 1.0))


def check_handle(ctx):
    side = holder_side(ctx)
    sl = ctx.window("E3", "E6", a_open=True, b_open=True) or ctx.window("E3", None)
    if sl is None:
        return ItemResult(0.0, {}, "The duster was never taken out (E3): no grasp to judge.")
    p, q = K.obj_pose(ctx, DUSTER)
    on, tot = 0.0, 0.0
    for l in K.hand(side).links:
        pt = ctx.ct.point(l, DUSTER)[sl]
        has = ~np.isnan(pt[:, 0])
        if not has.any():
            continue
        loc = S.qinvrot(q[sl][has], pt[has] - p[sl][has])
        tot += has.sum()
        on += (loc[:, 2] < HEAD_Z).sum()
    share = on / max(tot, 1)
    return ItemResult(share_ramp(share, *HANDLE_SHARE), {"handle_share": share},
                      f"{share:.0%} of the hand's contacts on the duster are on its handle (full credit >= "
                      f"{HANDLE_SHARE[0]:.0%}, 0 at {HANDLE_SHARE[1]:.0%}).")


def check_head(ctx):
    hc = head_contacts(ctx)
    sel = (hc["which"] >= 0) & hc["held"]
    if not sel.any():
        return ItemResult(0.0, {}, "The held duster never touched a shelf.")
    share = float(hc["head"][sel].mean())
    return ItemResult(share_ramp(share, *HEAD_SHARE), {"head_share": share},
                      f"{share:.0%} of the duster's shelf contacts are made with its head (full credit >= "
                      f"{HEAD_SHARE[0]:.0%}, 0 at {HEAD_SHARE[1]:.0%}).")


def check_press(ctx):
    hc = head_contacts(ctx)
    sel = (hc["which"] >= 0) & hc["held"]
    if not sel.any():
        return ItemResult(0.0, {}, "The held duster never touched a shelf: no brushing force to judge.")
    F = K.force(ctx, [DUSTER], [HUTCH])[sel]
    p95 = float(np.percentile(F, 95))
    return ItemResult(B.ramp(p95, PRESS_FULL, PRESS_ZERO), {"p95_N": p95},
                      f"The duster brushes the shelves with {p95:.1f} N (95th percentile; full credit <= {PRESS_FULL:.0f} N, "
                      f"0 at {PRESS_ZERO:.0f} N).")


def check_cover(k):
    name = ["lower", "upper"][k]

    def check(ctx):
        c = float(coverage(ctx, k)[-1])
        bc = float(band_coverage(ctx, k)[-1])
        sc_all, sc_band = share_ramp(c, COVER_FULL, COVER_ZERO), share_ramp(bc, BAND_FULL, BAND_ZERO)
        return ItemResult(sc_all * sc_band, {"coverage": c, "cells": int(len(free_cells(ctx, k))), "band_coverage": bc,
                                             "band_cells": int(band_cells(ctx, k).sum())},
                          f"The held duster's head brushed {c:.0%} of the {name} shelf's free area (full credit >= "
                          f"{COVER_FULL:.0%}, 0 at {COVER_ZERO:.0%}) and {bc:.0%} of its band between the items (x "
                          f"{sc_band:.2f}: full >= {BAND_FULL:.0%}, 0 at {BAND_ZERO:.0%}).")
    return check


def check_items(ctx):
    res = {}
    for n in ITEMS_:
        p, q = K.obj_pose(ctx, n)
        d = float(np.linalg.norm(p[-1] - p[0]))
        a = float(S.qdist(q[0][None], q[-1][None])[0])
        tip = float(K.tilt(ctx, n).max())
        res[n] = d <= ITEM_MOVE_M and a <= ITEM_TURN and tip <= ITEM_TIP
    ok = sum(res.values())
    bad = [n for n, v in res.items() if not v]
    return ItemResult(ok / len(ITEMS_), res, f"{ok} of {len(ITEMS_)} items stay where they stood (<= 5 mm, <= 5 deg, never "
                      f"tipped > 30 deg)" + (f"; disturbed: {', '.join(bad)}." if bad else "."))


def check_back(ctx):
    f6, f7 = ctx.event("E6"), ctx.event("E7")
    end_in = bool(in_holder(ctx)[-1])
    end_off = not bool(K.touching(ctx, hand_links(ctx), [DUSTER])[-1])
    parts = {"returned (E6)": f6 is not None, "let go (E7)": f7 is not None, "in the holder at the end": end_in,
             "hands off at the end": end_off}
    ok = all(parts.values())
    return ItemResult(float(ok), parts, "Duster back in its holder, let go, still there at the end." if ok else
                      "Not back in its holder on its own at the end: " + ", ".join(k for k, v in parts.items() if not v)
                      + " failed.")


def check_setdown(ctx):
    """C6 (AUTHORING 14 holes 21 / 24): peak duster-holder force from 0.3 s before the in-holder run
    that ends in E6 (the touchdown) to the hand's let-go E7 (at least E6 + 0.3 s), so a jam or a press after the duster
    comes to rest, the hand still on it, is read."""
    f6 = ctx.event("E6")
    if f6 is None:
        return ItemResult(0.0, {}, "No duster-holder force to judge (E6 not detected).")
    sm, st = in_holder(ctx), B.after(ctx.event("E3")) or 0
    f0 = f6
    while f0 > st and sm[f0 - 1]:
        f0 -= 1
    nw = B.n_frames(SETDOWN_WIN_S, ctx.hz)
    f7 = ctx.event("E7")
    a, b = max(0, f0 - nw), max(f6 + nw + 1, (f7 + 1) if f7 is not None else 0)
    seg = K.force(ctx, [DUSTER], [HOLDER])[a:b]
    pk = float(seg.max()) if seg.size else 0.0
    return ItemResult(B.ramp(pk, SETDOWN_FULL, SETDOWN_ZERO), {"peak_N": pk},
                      f"Peak duster-holder force from the touchdown to the let-go ({ctx.fmt_t(a)}-{ctx.fmt_t(b - 1)}): "
                      f"{pk:.1f} N (full credit <= {SETDOWN_FULL:g} N, 0 at {SETDOWN_ZERO:g} N).")


def gate_dusted(ctx):
    return (coverage(ctx, 0)[-1] >= COVER_ZERO or coverage(ctx, 1)[-1] >= COVER_ZERO), \
        "no shelf dusted (>= 30 % of either shelf)"


G3, G7 = K.gate_event("E3", "duster taken out"), K.gate_event("E7", "duster let go in its holder")

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 4,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E3", "<", "E5"), ("E4", "<", "E6"),
                        ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 3, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Hand", "The hand reaches toward the duster", 2, check_path),
    Item("M6", "motion", "Hands", "The hand \"returns to the lap\"", 4, check_home, gate=G7, gate_label="E7"),
    Item("M7", "motion", "Idle hand", "\"The other hand stays resting on the lap\"", 4, check_idle, gate=G3,
         gate_label="E3"),
    # ---- Contact (30)
    Item("C1", "contact", "Hand", "The duster stays in the hand from taking it out to putting it back", 8, check_carry,
         gate=G3, gate_label="E3"),
    Item("C2", "contact", "Hand", "The duster is held \"by its handle\"", 5, check_handle),
    Item("C3", "contact", "All links", "The hand touches only the duster, holder, bookcase and table; nothing else is "
         "touched", 6, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Duster", "The head brushes the shelf \"lightly\"", 5, check_press),
    Item("C5", "contact", "Duster", "The shelves are brushed with the duster's head", 3, check_head),
    Item("C6", "contact", "Duster", "The duster is lowered gently into its holder", 3, check_setdown),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Duster", "The duster is taken out of its holder", 5,
         K.check_event("E3", "Taken out of the holder at {t}.", "Never lifted out of its holder in a grasp (E3).")),
    Item("X2", "manipulation", "Lower shelf", "The lower shelf is dusted around and between its items", 12, check_cover(0), gate=G3,
         gate_label="E3"),
    Item("X3", "manipulation", "Upper shelf", "The upper shelf is dusted around and between its items", 12, check_cover(1), gate=G3,
         gate_label="E3"),
    Item("X4", "manipulation", "Items", "The items stay undisturbed", 8, check_items, gate=gate_dusted,
         gate_label="a shelf dusted >= 30 %"),
    Item("X5", "manipulation", "Duster", "The duster is back in its holder", 8, check_back, gate=G3, gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="dust_bookshelf", title="Dust a bookshelf", items=list(ITEMS), events=list(EVENTS))
