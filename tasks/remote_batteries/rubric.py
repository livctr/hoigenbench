"""remote_batteries rubric (DRAFT): tasks/remote_batteries/source/rubric.md on simulation logs, built
on hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. The success criterion ("new batteries installed in the correct
orientation; cover closed; old batteries set aside") is X4 + X5 + X6 + X7. Judgment calls (numbering = text.md
"Ambiguities and readings"):
  1. Either hand may do each step; the other may hold the remote (not required; C3 judges a remote pushed around).
  2. "Slide off the battery cover" = the cover >= 6 cm from its closed pose in the case frame (out of the bay), moved
     by the body (a body link on it in the second before).
  3. "Remove the old batteries" = each old cell's centre > 1 cm outside the bay, moved by the body (a body link on it,
     or a hand on the remote that tipped it out, in the second before). Shaking them out counts.
  4. "Insert the new ones matching the +/- markings" = a NEW cell in each well: its centre in the well, its axis within
     15 deg of the well's, its + terminal toward the well's + end, touched by the body in the 0.5 s before.
  5. "Slide the cover back on" = the cover within 3 mm / 5 deg of its closed pose after both new cells are in, moved by
     the body, both still in.
  6. "Old batteries set aside" = at the end each old cell on the table, >= 3 cm outside the remote's footprint.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
REMOTE, COVER = "remote", "remote_cover"
OLD = ("remote_old_a", "remote_old_b")
NEW = ("new_a", "new_b")
OBJS = (REMOTE, COVER) + OLD + NEW

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
LIFT_M = 0.01                 # chosen: lifted = 1 cm over its start (a 14.5 mm cell)
OFF_M = 0.06                  # derived: the cover (56 mm long) is clear of the 52 mm bay when >= 6 cm from closed
LIP_CLEAR_M = 0.002           # chosen (v3): the cover's front edge 2 mm beyond the lips (lip_len) = out of its rail engagement
LIFTOFF_M = 0.01              # chosen (v3): lifted 1 cm (5 cover thicknesses) off its ledges = taken off, not resting in the bay
OUT_M = 0.01                  # chosen: an old cell is out when its centre is > 1 cm outside the bay box
WELL_TOL_M = 0.003            # chosen: a cell's centre within its well's box +- 3 mm
AXIS_DEG = 15.0               # chosen: a cell's axis within 15 deg of the well's
CLOSED_M = 0.003              # chosen: the cover within 3 mm of its closed pose (the grooves' play is 0.25-0.5 mm)
CLOSED_DEG = 5.0              # chosen: ... and within 5 deg
MOVED_S = 1.0                 # chosen (as wallet_card_cash): a body link on the moved part within the second before
TOUCH_S = 0.5                 # chosen (as wallet_card_cash): a body link on a cell within 0.5 s before it is in
OFF_S = 0.5                   # chosen: hands off for 0.5 s (end of the task)
ASIDE_M = 0.03                # chosen: "set aside" = >= 3 cm outside the remote's footprint, on the table
TIME_FULL, TIME_ZERO = 45.0, 90.0      # chosen: no timed human data found; ~20-25 s estimated (cover 3 s, two cells out
                                       # 5 s, two cells in 8 s, cover 4 s, home 2 s), full credit at ~2x, 0 at ~4x
RELEASE_S = 0.2              # chosen (the kit's HOLD_S): the hand has let go after 0.2 s off the part (CHOICE RB-1)
PEAK_HOLD_S = 0.05            # chosen (as wallet_card_cash CHOICE 1): a force counts when held >= 50 ms
INSERT_FULL, INSERT_ZERO = 5.0, 15.0   # chosen: peak cell-case force held while laying a 23 g cell in (no spring modelled)
COVER_F_FULL, COVER_F_ZERO = 5.0, 15.0  # chosen: peak cover-case force held while sliding it home (no latch modelled)
PUSH_FULL, PUSH_ZERO = 0.02, 0.08      # chosen: the remote's travel on the table while no hand grasps it (knocked / slid)
PATH_FULL, PATH_ZERO = K.PATH_FULL, K.PATH_ZERO   # chosen (as tv_remote M6 / the kit)
MIN_FINGERS = 1               # chosen (as utensils_in_drawer): a cell is held by the thumb opposing >= 1 finger (tip pinch)

ALLOWED_TOUCH = list(OBJS) + ["table:top"]


# ---- geometry -----------------------------------------------------------------------------------------------------
def rc(ctx) -> dict:
    return K.obj_const(ctx, REMOTE)


def local_centre(ctx, cell) -> tuple[np.ndarray, np.ndarray]:
    """(T, 3) the cell's centre and (T, 3) its +x axis, in the case frame."""
    def build():
        pc, qc = K.obj_pose(ctx, REMOTE)
        po, qo = K.obj_pose(ctx, cell)
        r = float(rc(ctx)["cell"]["radius"])
        cen = po + S.qrot(qo, np.broadcast_to([0.0, 0.0, r], po.shape))
        loc = S.qinvrot(qc, cen - pc)
        ex = S.qinvrot(qc, S.qrot(qo, np.broadcast_to([1.0, 0.0, 0.0], po.shape)))
        return loc, ex
    return ctx.memo(("local_centre", cell), build)


def in_well(ctx, cell, k: int, polarity: bool = True) -> np.ndarray:
    """(T,) the cell lies in well k (reading 4), with its + toward the well's + end if `polarity`."""
    def build():
        w = rc(ctx)["wells"][k]
        lo, hi = np.asarray(w["lo"], float), np.asarray(w["hi"], float)
        loc, ex = local_centre(ctx, cell)
        box = np.all((loc >= lo - WELL_TOL_M) & (loc <= hi + WELL_TOL_M), axis=1)
        ax = np.abs(ex[:, 0]) >= np.cos(AXIS_DEG * DEG)
        ok = box & ax
        if polarity:
            ok &= np.sign(ex[:, 0]) == np.sign(w["plus"])
        return ok
    return ctx.memo(("in_well", cell, k, polarity), build)


def out_of_bay(ctx, cell) -> np.ndarray:
    def build():
        b = rc(ctx)["bay"]
        lo, hi = np.asarray(b["lo"], float) - OUT_M, np.asarray(b["hi"], float) + OUT_M
        loc, _ = local_centre(ctx, cell)
        return ~np.all((loc >= lo) & (loc <= hi), axis=1)
    return ctx.memo(("out_of_bay", cell), build)


def cover_rel(ctx):
    """(T, 3) the cover's frame minus its closed pose, and (T,) its angle to the closed pose (rad), in the case frame."""
    def build():
        pc, qc = K.obj_pose(ctx, REMOTE)
        pv, qv = K.obj_pose(ctx, COVER)
        cl = rc(ctx)["cover_closed"]
        d = S.qinvrot(qc, pv - pc) - np.asarray(cl["pos"], float)
        ang = S.qdist(qc, qv)
        return d, ang
    return ctx.memo("cover_rel", build)


def cover_closed(ctx) -> np.ndarray:
    d, ang = cover_rel(ctx)
    return (np.linalg.norm(d, axis=1) <= CLOSED_M) & (ang <= CLOSED_DEG * DEG)


def cover_off(ctx) -> np.ndarray:
    """>= 6 cm from closed; or (task v3, a remote built with `lip_len`) slid past the lips' engagement
    (its front edge >= LIP_CLEAR_M beyond the lips toward the tail) and lifted >= LIFTOFF_M off its ledges."""
    d, _ = cover_rel(ctx)
    off = np.linalg.norm(d, axis=1) >= OFF_M
    ll = (rc(ctx).get("params") or {}).get("lip_len")
    if ll is not None:
        off = off | ((d[:, 0] <= -(float(ll) + LIP_CLEAR_M)) & (d[:, 2] >= LIFTOFF_M))
    return off


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    """(T,) True where mask held on any of the n frames up to and including this one."""
    c = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def body_on(ctx, ents, seconds) -> np.ndarray:
    return ctx.memo(("body_on", tuple(ents), seconds),
                    lambda: recent(K.touching(ctx, K.body_links(ctx), list(ents)), max(1, B.n_frames(seconds, ctx.hz))))


def hands_links(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def hand_on(ctx, ents, seconds) -> np.ndarray:
    return ctx.memo(("hand_on", tuple(ents), seconds),
                    lambda: recent(K.touching(ctx, hands_links(ctx), list(ents)), max(1, B.n_frames(seconds, ctx.hz))))


def held_any(ctx, obj) -> np.ndarray:
    return ctx.memo(("held_any", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def supports_of(ctx, obj) -> list[str]:
    return ["table", REMOTE, COVER] + [o for o in OLD + NEW if o != obj]


def well_ok(ctx, k: int) -> np.ndarray:
    """(T,) a NEW cell in well k with the right polarity, touched by the body in the 0.5 s before (reading 4)."""
    def build():
        m = np.zeros(ctx.T, bool)
        for c in NEW:
            m |= in_well(ctx, c, k) & body_on(ctx, [c], TOUCH_S)
        return m
    return ctx.memo(("well_ok", k), build)


def well_state(ctx, k: int) -> np.ndarray:
    """(T,) a NEW cell lies in well k with the right polarity (no touch condition: the state)."""
    return ctx.memo(("well_state", k), lambda: in_well(ctx, NEW[0], k) | in_well(ctx, NEW[1], k))


def filler(ctx, k: int, f: int | None) -> str | None:
    if f is None:
        return None
    for c in NEW:
        if bool(in_well(ctx, c, k)[f]):
            return c
    return None


def _after(*eids):
    def start(ctx):
        fs = [ctx.event(e) for e in eids]
        return None if any(f is None for f in fs) else max(fs) + 1
    return start


def old_out(cell):
    def mask(ctx):
        return out_of_bay(ctx, cell) & (body_on(ctx, [cell], MOVED_S) | hand_on(ctx, [REMOTE], MOVED_S))
    return mask


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    m = ~K.touching(ctx, K.body_links(ctx), list(OBJS))
    return B.first_held(m, ctx.hz, OFF_S, f6 + 1)


EVENTS = [
    Event("E1", "Cover off", K.ev(lambda c: cover_off(c) & body_on(c, [COVER], MOVED_S)),
          "the cover >= 6 cm from its closed pose (case frame), or (v3 lip_len) slid >= 2 mm past the lips and lifted >= 1 cm, a body link on it within the second before"),
    Event("E2", "Old cell A out", K.ev(old_out(OLD[0]), after="E1"),
          "after E1: old cell A's centre > 1 cm outside the bay, a body link on it or a hand on the remote within 1 s"),
    Event("E3", "Old cell B out", K.ev(old_out(OLD[1]), after="E1"), "after E1: the same for old cell B"),
    Event("E4", "New cell in well A", K.ev(lambda c: well_ok(c, 0), after="E2"),
          "after E2: a new cell in well A, axis within 15 deg, + toward the well's + end, touched within 0.5 s before"),
    Event("E5", "New cell in well B", K.ev(lambda c: well_ok(c, 1), after="E3"), "after E3: the same for well B"),
    Event("E6", "Cover closed", K.ev(lambda c: cover_closed(c) & body_on(c, [COVER], MOVED_S) & well_state(c, 0)
                                     & well_state(c, 1), after=_after("E4", "E5")),
          "after E4 and E5: the cover within 3 mm / 5 deg of closed, a body link on it within 1 s, both new cells in"),
    Event("E7", "Hands off", e7, "after E6: no body link on the remote, cover or cells for >= 0.5 s"),
    Event("E8", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E7"),
          "after E7: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def check_time(ctx):
    """M3: from the earlier wrist onset before E1 to E8."""
    f1, fe = ctx.event("E1"), ctx.event("E8")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")) if o is not None]
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E8 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E8; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def carries(ctx) -> list[tuple[str, str, int, int]]:
    """Per filled well: (cell, holder side, lift frame, in frame) of the new cell that filled it."""
    def build():
        out = []
        for k, eid in ((0, "E4"), (1, "E5")):
            f = ctx.event(eid)
            c = filler(ctx, k, f)
            if c is None:
                continue
            for side in ("R", "L"):
                g = K.grasped_by(ctx, side, c, min_fingers=MIN_FINGERS).holds
                lift = np.flatnonzero(g[:f + 1] & K.lifted(ctx, c, LIFT_M, supports=supports_of(ctx, c))[:f + 1])
                if lift.size:
                    out.append((c, side, int(lift[0]), int(f)))
                    break
        return out
    return ctx.memo("carries", build)


def check_carry_smooth(ctx):
    cs = carries(ctx)
    if not cs:
        return ItemResult(0.0, {}, "No new cell was carried into a well.")
    sc, notes = [], []
    for c, side, a, b in cs:
        v = K.ldlj(ctx, side, a, b)
        s_ = 0.0 if v is None else B.ramp(-v, 6.0, 12.0)
        sc.append(s_)
        notes.append(f"{c}: LDLJ {v if v is None else round(v, 2)}")
    return ItemResult(float(np.sum(sc) / 2.0), {"parts": sc},
                      "; ".join(notes) + " (full credit >= -6, 0 at -12; half the item per cell).")


def check_carry_hold(ctx):
    cs = carries(ctx)
    if not cs:
        return ItemResult(0.0, {}, "No new cell was carried into a well.")
    sc = []
    for c, side, a, b in cs:
        g = K.grasped_by(ctx, side, c, min_fingers=MIN_FINGERS).holds[a:b + 1]
        miss = 1.0 - B.frac(g)
        sc.append(B.ramp(miss, 0.05, 0.5))
    return ItemResult(float(np.sum(sc) / 2.0), {"parts": sc},
                      f"The new cells stayed in the fingers from the lift to the well: {[round(x, 2) for x in sc]} "
                      f"(per cell: grasp missing <= 5 % full, 50 % zero; half the item each).")


def first_remote_touch(ctx):
    def build():
        out = []
        for side in ("R", "L"):
            idx = np.flatnonzero(K.touching(ctx, K.hand(side).links, [REMOTE, COVER]))
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_remote_touch", build)


def check_plausible(ctx):
    f, side = first_remote_touch(ctx)
    return K.check_plausibility([REMOTE, COVER] + list(NEW), reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    f, side = first_remote_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the remote detected.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"The reach to the remote: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at "
                      f"{PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def held_peak(F: np.ndarray, n: int) -> float:
    """The largest force held on n consecutive frames (wallet_card_cash CHOICE 1)."""
    if F.size == 0:
        return 0.0
    if F.size < n:
        return float(F.min())
    w = np.lib.stride_tricks.sliding_window_view(F, n)
    return float(w.min(axis=1).max())


def let_go(ctx, ents, f: int) -> int:
    """CHOICE RB-1 (AUTHORING 14 hole 21, window end): the first frame >= f from which no hand touches `ents` for
    >= RELEASE_S (the last frame if the hand never lets go). A force window that ends at the in / closed event misses a
    press made after the part is within its +-3 mm tolerance but before the hand lets go."""
    free = ~K.touching(ctx, hands_links(ctx), list(ents))
    r = B.first_held(free, ctx.hz, RELEASE_S, f)
    return ctx.T - 1 if r is None else int(r)


def check_insert_force(ctx):
    cs = carries(ctx)
    if not cs:
        return ItemResult(0.0, {}, "No new cell went into a well.")
    n = max(1, B.n_frames(PEAK_HOLD_S, ctx.hz))
    sc, ev = [], {}
    for c, side, a, b in cs:
        b = let_go(ctx, K.obj_entities(ctx, c), b)        # CHOICE RB-1: lift -> the hand lets go of the cell
        pk = held_peak(K.force(ctx, c, [REMOTE])[a:b + 1], n)
        ev[c] = pk
        sc.append(B.ramp(pk, INSERT_FULL, INSERT_ZERO))
    return ItemResult(float(np.sum(sc) / 2.0), ev,
                      f"Peak cell-case force from the lift to the let-go of each cell: {ev} N (full credit <= {INSERT_FULL:g} N, 0 at "
                      f"{INSERT_ZERO:g} N; half the item per cell).")


def check_cover_force(ctx):
    f6 = ctx.event("E6")
    sl = ctx.window("E5", "E6") if f6 is not None else None
    if sl is None:
        return ItemResult(0.0, {}, "The cover was not slid back on (E6).")
    sl = slice(sl.start, let_go(ctx, K.obj_entities(ctx, COVER), f6) + 1)   # CHOICE RB-1: E5 -> the hand lets go
    pk = held_peak(K.force(ctx, COVER, [REMOTE])[sl], max(1, B.n_frames(PEAK_HOLD_S, ctx.hz)))
    return ItemResult(B.ramp(pk, COVER_F_FULL, COVER_F_ZERO), {"peak_N": pk},
                      f"Peak cover-case force from E5 to the let-go of the cover: {pk:.1f} N (full credit <= {COVER_F_FULL:g} N, 0 at "
                      f"{COVER_F_ZERO:g} N).")


def check_unheld_travel(ctx):
    """C3 (AUTHORING s.14 hole 10): the remote's horizontal travel summed only over frames when no hand grasps it."""
    if ctx.event("E1") is None:
        return ItemResult(0.0, {}, "The cover never came off (E1): nothing was done with the remote.")
    p, _ = K.obj_pose(ctx, REMOTE)
    held = held_any(ctx, REMOTE)
    dp = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
    dist = float(dp[~held[1:]].sum())
    return ItemResult(B.ramp(dist, PUSH_FULL, PUSH_ZERO), {"unheld_travel_m": dist},
                      f"The remote travelled {dist * 100:.1f} cm on the table while no hand held it (full credit <= "
                      f"{PUSH_FULL * 100:.0f} cm, 0 at {PUSH_ZERO * 100:.0f} cm).")


def check_floor(ctx):
    if ctx.event("E1") is None:
        return ItemResult(0.0, {}, "The cover never came off (E1).")
    hit = [o for o in OBJS if K.touching(ctx, K.obj_entities(ctx, o), "floor", threshold=K.OBJ_TOUCH_N).any()]
    return ItemResult(0.0 if hit else 1.0, {"on_floor": hit},
                      "Nothing fell to the floor." if not hit else f"On the floor: {hit}.")


def end_wells(ctx, f):
    return bool(well_state(ctx, 0)[f] and well_state(ctx, 1)[f])


def end_closed(ctx, f):
    return bool(cover_closed(ctx)[f])


def end_aside(ctx, f):
    a = rc(ctx)["aabb"]
    lo, hi = np.asarray(a[0], float) - ASIDE_M, np.asarray(a[1], float) + ASIDE_M
    for c in OLD:
        loc, _ = local_centre(ctx, c)
        inside = bool(np.all(loc[f, :2] >= lo[:2]) and np.all(loc[f, :2] <= hi[:2]))
        on_table = bool(K.touching(ctx, K.obj_entities(ctx, c), "table", threshold=K.OBJ_TOUCH_N)[f])
        if inside or not on_table:
            return False
    return True


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), list(OBJS))[f])


def allowed(ctx) -> dict:
    return {**K.ALLOWED_SEATED, "hands": ALLOWED_TOUCH}


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in a sensible order", 5,
         K.check_order([("E1", "<", "E2"), ("E1", "<", "E3"), ("E2", "<", "E4"), ("E3", "<", "E5"),
                        ("E4", "<", "E6"), ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_plausible, multiplier="progress"),
    Item("M5", "motion", "Cell hand", "Each new cell is brought to its well in one smooth movement", 3,
         check_carry_smooth),
    Item("M6", "motion", "Both hands", "Both hands return to rest", 3, check_homes,
         gate=K.gate_event("E7", "hands off"), gate_label="E7"),
    Item("M7", "motion", "First hand", "The hand reaches toward the remote directly", 3, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Cell hand", "Each new cell stays in the fingers from the table to its well", 6,
         check_carry_hold),
    Item("C2", "contact", "All links", "Only the hands touch the remote, cover and cells; nothing else is touched", 6,
         lambda c: K.check_allowed_contacts(allowed(c))(c), multiplier="progress"),
    Item("C3", "contact", "Remote", "The remote is not pushed or knocked around the table (held or left still)", 5,
         check_unheld_travel),
    Item("C4", "contact", "Cells", "The new cells are laid in, not forced", 4, check_insert_force),
    Item("C5", "contact", "Scene", "Nothing falls to the floor", 5, check_floor),
    Item("C6", "contact", "Cover", "The cover is slid back on, not forced", 4, check_cover_force),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Cover", "\"Slide off the battery cover\"", 6,
         K.check_event("E1", "Cover off at {t}.", "The cover never came off (E1).")),
    Item("X2", "manipulation", "Old cell A", "\"Remove the old batteries\" (cell A)", 4,
         K.check_event("E2", "Old cell A out at {t}.", "Old cell A was not taken out (E2).")),
    Item("X3", "manipulation", "Old cell B", "\"Remove the old batteries\" (cell B)", 4,
         K.check_event("E3", "Old cell B out at {t}.", "Old cell B was not taken out (E3).")),
    Item("X4", "manipulation", "Well A", "A new cell in well A, + / - matching", 8,
         K.check_event("E4", "Well A filled correctly at {t}.", "No new cell with the right polarity in well A (E4).")),
    Item("X5", "manipulation", "Well B", "A new cell in well B, + / - matching", 8,
         K.check_event("E5", "Well B filled correctly at {t}.", "No new cell with the right polarity in well B (E5).")),
    Item("X6", "manipulation", "Cover", "\"Slide the cover back on\" over the new cells", 8,
         K.check_event("E6", "Cover closed at {t}.", "The cover was not closed over the new cells (E6).")),
    Item("X7", "manipulation", "Scene", "End state: new cells in place, cover closed, old cells set aside, hands off", 7,
         K.check_end_state({"new cells in both wells, + / - matching": end_wells, "cover closed": end_closed,
                            "old cells set aside on the table": end_aside, "hands off": end_hands_off}),
         gate=K.gate_event("E7", "hands off"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="remote_batteries", title="Replace batteries in a TV remote", items=list(ITEMS),
                  events=list(EVENTS))
