"""toilet_flush rubric (DRAFT): tasks/toilet_flush/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K). Standing (balance v2).

100 = Motion 25 + Contact 30 + Manipulation 45. Success ("Seat and lid down; flush lever pressed and released") is X1
+ X2 + X3 + X4 / X5. Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand; one may do everything.
  2. "Lower the seat / lid" = within 3 deg of down (from the logged pose) for 0.2 s, brought down by the body: a body link
     touched it after it left its raised stop (a soft-close seat may be let go once it is past vertical).
  3. "Then press the flush lever down" = after the lid is down, the lever >= 30 deg (of its 45 deg stroke) with a body
     link on it; "released" = back within 5 deg of rest with no body on it for 0.3 s.
  4. Lowering seat and lid together counts (the raised lid rests behind the seat, so pushing the lid brings both).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
TOILET, SEAT, LID, LEVER = "toilet", "toilet_seat", "toilet_lid", "toilet_lever"
PARTS = (SEAT, LID, LEVER)

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
DOWN_DEG = 3.0                # chosen: "down" = within 3 deg of resting on the bowl / the seat
LEFT_UP_DEG = 5.0             # chosen: the part has left its raised stop when 5 deg below it
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a state held for >= 0.2 s
PRESS_DEG = 30.0              # chosen: pressed = 2/3 of the lever's 45 deg stroke (a trip lever lifts the flapper over
                              # most of its stroke)
REST_DEG = 5.0                # chosen: the lever back within 5 deg of its rest stop
RELEASE_S = 0.3               # chosen: no body on the lever for 0.3 s
OFF_S = 0.5                   # chosen: hands off for 0.5 s (end of the task)
TIME_FULL, TIME_ZERO = 20.0, 40.0      # chosen: no timed data found; ~8 s estimated (seat 2 s incl. the soft close, lid
                                       # 2 s, lever 1 s, return 2 s): full at 2.5x, 0 at 5x
LAND_FULL, LAND_ZERO = 120.0, 300.0    # chosen: peak angular speed (deg/s) in the 0.2 s before it lands: the soft-close
                                       # seat lands at ~20-40 deg/s (rig), a seat guided down by hand at ~90-150 deg/s
                                       # (estimate; CHOICE 3, was 60); a seat dropped from vertical without the damper
                                       # would land at ~500 deg/s (derived: free rotation of a uniform bar, sqrt(3 g / L))
PRESS_F_FULL, PRESS_F_ZERO = 15.0, 30.0   # chosen: peak NET hand force on the lever (the rig needs 6.8 N for the full
                                          # stroke; ADA 309.4 caps operable parts at 22.2 N)
PATH_FULL, PATH_ZERO = K.PATH_FULL, K.PATH_ZERO   # chosen (as tv_remote M6 / the kit)


# ---- angles from the logged poses -----------------------------------------------------------------------------------
def tc(ctx) -> dict:
    return K.obj_const(ctx, TOILET)


def hinge_angle(ctx, part) -> np.ndarray:
    """(T,) seat / lid angle (rad, 0 = down): the angle between the part's z axis and the toilet's z axis (world z)."""
    def build():
        _, q = K.obj_pose(ctx, part)
        z = S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], (len(q), 3)))
        return np.arccos(np.clip(z[:, 2], -1.0, 1.0))
    return ctx.memo(("hinge_angle", part), build)


def lever_angle(ctx) -> np.ndarray:
    """(T,) lever angle (rad, + = pressed down): the drop of its handle axis (frame x) below horizontal."""
    def build():
        _, q = K.obj_pose(ctx, LEVER)
        x = S.qrot(q, np.broadcast_to([1.0, 0.0, 0.0], (len(q), 3)))
        return np.arcsin(np.clip(-x[:, 2], -1.0, 1.0))
    return ctx.memo("lever_angle", build)


def body_on(ctx, ents) -> np.ndarray:
    return ctx.memo(("body_on", tuple(ents)), lambda: K.touching(ctx, K.body_links(ctx), list(ents)))


def lid_on_seat(ctx) -> np.ndarray:
    return ctx.memo("lid_on_seat", lambda: K.touching(ctx, [LID], [SEAT]))


def moved_by(ctx, part, links) -> np.ndarray:
    """(T,) `links` on the part; for the SEAT also `links` on the lid while the lid presses on the seat (CHOICE 1: the
    raised lid rests behind the seat, so bringing the lid down brings the seat with it, reading 3)."""
    def build():
        m = K.touching(ctx, list(links), [part])
        if part == SEAT:
            m = m | (K.touching(ctx, list(links), [LID]) & lid_on_seat(ctx))
        return m
    return ctx.memo(("moved_by", part, tuple(links)), build)


def brought_down(ctx, part, f: int) -> bool:
    """A body link moved the part after it last left its raised stop (reading 2; CHOICE 1 for the seat)."""
    up = float(tc(ctx)["seat" if part == SEAT else "lid"]["up_rad"])
    a = hinge_angle(ctx, part)
    hi = np.flatnonzero(a[:f + 1] >= up - LEFT_UP_DEG * DEG)
    start = int(hi[-1]) if hi.size else 0
    return bool(moved_by(ctx, part, K.body_links(ctx))[start:f + 1].any())


def e_down(part, after=None):
    def ev(ctx):
        s0 = 0
        if after is not None:
            fa = ctx.event(after)
            if fa is None:
                return None
            s0 = fa
        a = hinge_angle(ctx, part)
        held = B.held_for(a <= DOWN_DEG * DEG, ctx.hz, HOLD_S)
        for f in np.flatnonzero(held[s0:]) + s0:
            if brought_down(ctx, part, int(f)):
                return int(f)
        return None
    return ev


def e_pressed(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    m = (lever_angle(ctx) >= PRESS_DEG * DEG) & body_on(ctx, [LEVER])
    idx = np.flatnonzero(m[f2:])
    return int(idx[0] + f2) if idx.size else None


def e_released(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    m = (lever_angle(ctx) <= REST_DEG * DEG) & ~body_on(ctx, [LEVER])
    return B.first_held(m, ctx.hz, RELEASE_S, f3 + 1)


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    return B.first_held(~body_on(ctx, list(PARTS)), ctx.hz, OFF_S, f4 + 1)


EVENTS = [
    Event("E1", "Seat down", e_down(SEAT), "the seat within 3 deg of down for 0.2 s, a body link on it (or on the lid "
                                           "pressing on it) since it left its raised stop"),
    Event("E2", "Lid down", e_down(LID, after="E1"), "from E1 on: the same for the lid"),
    Event("E3", "Lever pressed", e_pressed, "after E2: the lever >= 30 deg with a body link on it"),
    Event("E4", "Lever released", e_released, "after E3: the lever within 5 deg of rest, no body on it for 0.3 s"),
    Event("E5", "Hands off", e5, "after E4: no body link on the seat, lid or lever for >= 0.5 s"),
    Event("E6", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E5"),
          "after E5: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def check_time(ctx):
    f1, fe = ctx.event("E1"), ctx.event("E6")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")) if o is not None]
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E6 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E6; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def first_touch(ctx):
    def build():
        out = []
        for side in ("R", "L"):
            idx = np.flatnonzero(K.touching(ctx, K.hand(side).links, list(PARTS)))
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_touch", build)


def check_plausible(ctx):
    f, side = first_touch(ctx)
    return K.check_plausibility([], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    f, side = first_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the seat, lid or lever detected.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"The first reach: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


REBOUND_FAR = 15 * DEG          # CHOICE TF-Q1 (chosen): "far from closed" = 15 deg (5 x the closed band); a part
                                # that rebounds less than this off its stop is still in the same closing


def slam_lo(q, f: int, band: float, far: float, pre_n: int) -> int:
    """CHOICE TF-Q1: the closing-speed window opens `pre_n` frames before the FIRST entry into
    the closed band since the part was last >= `far` from closed, not before the final entry. A slam that rebounds out
    of the band and is then closed gently is still read."""
    k = np.flatnonzero(q[:f + 1] >= far)
    if not k.size:                                # never far from closed: the final entry, as before
        return max(0, f - pre_n)
    s0 = int(k[-1])
    e = np.flatnonzero(q[s0:f + 1] < band)
    return max(0, (s0 + int(e[0]) if e.size else f) - pre_n)


def check_land(part, eid):
    def check(ctx):
        f = ctx.event(eid)
        if f is None:
            return ItemResult(0.0, {}, f"The {part.split('_')[1]} was not brought down ({eid}).")
        a = hinge_angle(ctx, part)
        lo = slam_lo(a, f, DOWN_DEG * DEG, REBOUND_FAR, B.n_frames(HOLD_S + 0.2, ctx.hz))   # CHOICE TF-Q1
        w = np.abs(np.gradient(a) * ctx.hz)[lo:f + 1] / DEG
        vm = float(w.max()) if w.size else 0.0
        return ItemResult(B.ramp(vm, LAND_FULL, LAND_ZERO), {"peak_deg_s": vm},
                          f"The {part.split('_')[1]} landed at up to {vm:.0f} deg/s (full credit <= {LAND_FULL:.0f}, "
                          f"0 at {LAND_ZERO:.0f}).")
    return check


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) net contact NORMAL force on `ents` from `links` (AUTHORING s.14 hole 2), as utensils_in_drawer CHOICE 4."""
    ct = ctx.ct
    idx = ct.records(list(links), list(ents))
    out = np.zeros((ctx.T, 3))
    if len(idx) == 0:
        return out
    lo, hi = ct.per_record_lo_hi()
    E = ct.ids(list(ents))
    sgn = np.where(np.isin(hi[idx], E), 1.0, -1.0)
    w = ct.force_[idx] * sgn
    for k in range(3):
        out[:, k] = np.bincount(ct.frame[idx], weights=w * ct.normal_[idx, k], minlength=ctx.T)[:ctx.T]
    return out


def check_press_force(ctx):
    if ctx.event("E3") is None:
        return ItemResult(0.0, {}, "The lever was not pressed after the lid was down (E3).")
    links = K.body_links(ctx)                       # CHOICE 2: any body link (E3 accepts any; a forearm press counts)
    Fm = float(np.linalg.norm(net_force(ctx, [LEVER], links), axis=1).max())
    return ItemResult(B.ramp(Fm, PRESS_F_FULL, PRESS_F_ZERO), {"peak_net_N": Fm},
                      f"Peak net body force on the lever: {Fm:.1f} N (full credit <= {PRESS_F_FULL:.0f} N, 0 at "
                      f"{PRESS_F_ZERO:.0f} N; the full stroke needs 6.8 N).")


def check_by_hand(ctx):
    """C5: the seat and the lid were moved by a HAND (manner; the events accept any body link)."""
    hands = K.hand("R").links + K.hand("L").links
    sc, notes = 0.0, []
    for part, eid in ((SEAT, "E1"), (LID, "E2")):
        f = ctx.event(eid)
        if f is None:
            notes.append(f"{part.split('_')[1]} not down")
            continue
        ok = bool(moved_by(ctx, part, hands)[:f + 1].any())
        sc += 0.5 * ok
        notes.append(f"{part.split('_')[1]} {'by hand' if ok else 'without a hand'}")
    return ItemResult(sc, {}, "; ".join(notes).capitalize() + " (half the item each).")


def check_presses(ctx):
    """C6: one press, not pumped: press cycles = upward crossings of 30 deg after the lever was below 5 deg."""
    if ctx.event("E3") is None:
        return ItemResult(0.0, {}, "The lever was not pressed (E3).")
    a = lever_angle(ctx) / DEG
    n, armed = 0, True
    for v in a:
        if armed and v >= PRESS_DEG:
            n, armed = n + 1, False
        elif not armed and v <= REST_DEG:
            armed = True
    sc = 1.0 if n == 1 else (0.5 if n == 2 else 0.0)
    return ItemResult(sc, {"presses": n}, f"The lever was pressed {n} time(s) (full credit 1, half 2, 0 for 3+).")


def end_down(part):
    return lambda ctx, f: bool(hinge_angle(ctx, part)[f] <= DOWN_DEG * DEG)


def end_lever(ctx, f):
    return bool(lever_angle(ctx)[f] <= REST_DEG * DEG)


def end_hands_off(ctx, f):
    return not bool(body_on(ctx, list(PARTS))[f])


def allowed(ctx) -> dict:
    return {**K.ALLOWED_STANDING, "hands": [TOILET, SEAT, LID, LEVER]}


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order (seat, lid, then the lever)", 4,
         K.check_order([("E1", "<=", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                        ("E5", "<", "E6")])),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8,
         K.check_stance(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plausible, multiplier="progress"),
    Item("M5", "motion", "Both hands", "The arms hang again at the end", 2, check_homes,
         gate=K.gate_event("E5", "hands off"), gate_label="E5"),
    Item("M6", "motion", "First hand", "The hand reaches toward the toilet directly", 2, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Seat", "The seat is lowered, not dropped or slammed", 5, check_land(SEAT, "E1")),
    Item("C2", "contact", "Lid", "The lid is lowered, not dropped or slammed", 5, check_land(LID, "E2")),
    Item("C3", "contact", "Hand", "The lever is pressed with person-like force", 5, check_press_force),
    Item("C4", "contact", "All links", "Only the hands touch the toilet; the feet stay on the floor", 6,
         lambda c: K.check_allowed_contacts(allowed(c))(c), multiplier="progress"),
    Item("C5", "contact", "Hands", "The seat and the lid are lowered with a hand", 4, check_by_hand),
    Item("C6", "contact", "Hand", "The lever is pressed once (not pumped)", 5, check_presses),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Seat", "\"Lower the seat\"", 10,
         K.check_event("E1", "Seat down at {t}.", "The seat was not brought down (E1).")),
    Item("X2", "manipulation", "Lid", "\"Lower the lid\"", 10,
         K.check_event("E2", "Lid down at {t}.", "The lid was not brought down (E2).")),
    Item("X3", "manipulation", "Lever", "\"Then press the flush lever down\"", 10,
         K.check_event("E3", "Lever pressed at {t}.", "The lever was not pressed after the lid was down (E3).")),
    Item("X4", "manipulation", "Lever", "The lever is released", 5,
         K.check_event("E4", "Lever released at {t}.", "The lever was not released (E4).")),
    Item("X5", "manipulation", "Scene", "End state: seat and lid down, lever at rest, hands off", 10,
         K.check_end_state({"seat down": end_down(SEAT), "lid down": end_down(LID), "lever at rest": end_lever,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E5", "hands off"), gate_label="E5"),
]


def build_rubric() -> Rubric:
    return Rubric(task="toilet_flush", title="Lower the seat and lid and flush", items=list(ITEMS), events=list(EVENTS))
