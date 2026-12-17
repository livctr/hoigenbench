"""close_window rubric (DRAFT): tasks/close_window/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K). Standing (balance v2).

100 = Motion 25 + Contact 30 + Manipulation 45. Success ("Window fully closed; lock engaged") is X1 + X2 + X3.
Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand, or both; one hand may do everything.
  2. "Push the lower sash down until it closes" = the sash within 3 mm of its closed stop for 0.2 s, brought down by the
     body (a body link on it after it left its start height); pushing on the meeting rail, the glass or pulling on the
     sash lifts all count.
  3. "Then rotate the sash lock to latch it" = after the sash is closed, the cam turned to >= 150 deg (blade under the
     keeper's lip) with a body link on it during the turn, held 0.2 s with the sash still closed.
  4. A pause in the push or a hard shove are manner losses, never the outcome.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
WINDOW, SASH, LOCK = "window", "window_sash", "window_lock"
PARTS = (SASH, LOCK)

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
CLOSED_M = 0.003              # derived: the keeper's lip lets the blade under only when the sash is <= 3 mm up (builder)
LEFT_M = 0.005                # chosen: the sash has left its start height when 5 mm lower
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a state held for >= 0.2 s
LOCK_DEG = 150.0              # derived: the blade is under the keeper's lip from ~130 deg of the 180 deg turn (builder)
REARM_DEG = 140.0             # chosen: the turn that latches starts from below 140 deg
STOP_FULL_DEG, STOP_ZERO_DEG = 175.0, 150.0   # chosen: turned home to the 180 deg stop (X4)
OFF_S = 0.5                   # chosen: hands off for 0.5 s (end of the task)
TIME_FULL, TIME_ZERO = 15.0, 30.0      # chosen: no timed data found; ~5.5 s estimated (reach 1 s, push 1 s, reach the
                                       # lock 1 s, turn 1 s, return 1.5 s): full at ~2.7x, 0 at ~5.5x
LAND_ZONE_M = 0.02            # chosen: the closing speed is read over the last 2 cm before the stop
LAND_FULL, LAND_ZERO = 0.30, 1.00      # chosen: peak sash speed (m/s) in the last 2 cm: a 15 N push lands at 0.14 m/s
                                       # (rig); ~32 N is needed to drive it at 1 m/s against friction + damping (builder)
PUSH_F_FULL, PUSH_F_ZERO = 30.0, 60.0  # chosen: peak NET downward body force on the sash (rig: it starts at 13.5 N)
LOCK_F_FULL, LOCK_F_ZERO = 10.0, 25.0  # chosen: peak NET hand force on the cam (rig: it turns at 1.8 N at the knob)
STILL_MS = 0.01               # chosen: the sash is "still" below 1 cm/s (low-passed)
PAUSE_S = 0.3                 # chosen: a stop of >= 0.3 s mid-push is a pause (stop-go)
SMOOTH_N = 5                  # chosen: moving-average window (frames) before differentiating the sash height
PATH_FULL, PATH_ZERO = K.PATH_FULL, K.PATH_ZERO   # chosen (as tv_remote M6 / the kit)


# ---- signals from the logged poses ----------------------------------------------------------------------------------
def wc(ctx) -> dict:
    return K.obj_const(ctx, WINDOW)


def sash_q(ctx) -> np.ndarray:
    """(T,) how far the lower sash is raised (m, 0 = closed): its frame's height above the closed position."""
    def build():
        p, _ = K.obj_pose(ctx, SASH)
        return p[:, 2] - float(wc(ctx)["sash"]["origin_q0_world"][2])
    return ctx.memo("sash_q", build)


def lock_angle(ctx) -> np.ndarray:
    """(T,) cam angle (rad, 0 = open, pi = at the locked stop): the lock frame's x axis in the window's x-y frame."""
    def build():
        _, q = K.obj_pose(ctx, LOCK)
        x = S.qrot(q, np.broadcast_to([1.0, 0.0, 0.0], (len(q), 3)))
        fr = wc(ctx)["frame"]
        a = np.arctan2(x @ np.asarray(fr["y_world"], float), x @ np.asarray(fr["x_world"], float))
        return np.where(a < -np.pi / 2, a + 2 * np.pi, a)        # the turn runs 0 .. pi; keep pi from wrapping
    return ctx.memo("lock_angle", build)


def body_on(ctx, ents) -> np.ndarray:
    return ctx.memo(("body_on", tuple(ents)), lambda: K.touching(ctx, K.body_links(ctx), list(ents)))


def hands_on(ctx, ents) -> np.ndarray:
    return ctx.memo(("hands_on", tuple(ents)),
                    lambda: K.touching(ctx, K.hand("R").links + K.hand("L").links, list(ents)))


def closed_mask(ctx) -> np.ndarray:
    return sash_q(ctx) <= CLOSED_M


def descent_start(ctx, f: int) -> int:
    """Last frame <= f at which the sash was still within LEFT_M of its start height."""
    q = sash_q(ctx)
    hi = np.flatnonzero(q[:f + 1] >= q[0] - LEFT_M)
    return int(hi[-1]) if hi.size else 0


def e_closed(ctx):
    held = B.held_for(closed_mask(ctx), ctx.hz, HOLD_S)
    on = body_on(ctx, [SASH])
    for f in np.flatnonzero(held):
        if on[descent_start(ctx, int(f)):f + 1].any():
            return int(f)
    return None


def turn_start(ctx, f: int) -> int | None:
    """Last frame < f with the cam below REARM_DEG (the start of the latching turn)."""
    lo = np.flatnonzero(lock_angle(ctx)[:f] < REARM_DEG * DEG)
    return int(lo[-1]) if lo.size else None


def e_locked(ctx):
    f1 = ctx.event("E1")
    if f1 is None:
        return None
    on1 = f1                                              # E1's frame = the first frame of its closed hold
    m = (lock_angle(ctx) >= LOCK_DEG * DEG) & closed_mask(ctx)
    held = B.held_for(m, ctx.hz, HOLD_S)
    on = body_on(ctx, [LOCK])
    for f in np.flatnonzero(held[f1:]) + f1:
        s = turn_start(ctx, int(f))
        if s is not None and s >= on1 and on[s:f + 1].any():
            return int(f)
    return None


def e_off(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    return B.first_held(~body_on(ctx, list(PARTS)), ctx.hz, OFF_S, f2 + 1)


EVENTS = [
    Event("E1", "Sash closed", e_closed, "the sash within 3 mm of closed for 0.2 s, a body link on it since it left its "
                                         "start height"),
    Event("E2", "Locked", e_locked, "after E1: the cam >= 150 deg with the sash closed for 0.2 s, turned from below 140 deg "
                                    "after the sash closed, a body link on the cam during the turn"),
    Event("E3", "Hands off", e_off, "after E2: no body link on the sash or the lock for >= 0.5 s"),
    Event("E4", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E3"),
          "after E3: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def first_touch(ctx):
    def build():
        out = []
        for side in ("R", "L"):
            idx = np.flatnonzero(K.touching(ctx, K.hand(side).links, list(PARTS)))
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_touch", build)


def check_time(ctx):
    f1, fe = ctx.event("E1"), ctx.event("E4")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")) if o is not None]
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E4 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E4; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_plausible(ctx):
    f, side = first_touch(ctx)
    return K.check_plausibility([], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    f, side = first_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the sash or the lock detected.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"The first reach: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def smooth_q(ctx) -> np.ndarray:
    def build():
        q = sash_q(ctx)
        k = np.ones(SMOOTH_N) / SMOOTH_N
        pad = np.pad(q, (SMOOTH_N // 2, SMOOTH_N - 1 - SMOOTH_N // 2), mode="edge")
        return np.convolve(pad, k, mode="valid")
    return ctx.memo("smooth_q", build)


def check_landing(ctx):
    f = ctx.event("E1")
    if f is None:
        return ItemResult(0.0, {}, "The sash was not closed (E1).")
    q = sash_q(ctx)
    s = descent_start(ctx, f)
    v = -np.gradient(q) * ctx.hz
    zone = np.flatnonzero(q[s:f + 1] <= LAND_ZONE_M) + s
    vm = float(v[zone].max()) if zone.size else 0.0
    return ItemResult(B.ramp(vm, LAND_FULL, LAND_ZERO), {"peak_ms": vm},
                      f"The sash closed at up to {vm:.2f} m/s over its last {100 * LAND_ZONE_M:.0f} cm (full credit <= "
                      f"{LAND_FULL:.2f}, 0 at {LAND_ZERO:.2f}).")


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) net contact NORMAL force on `ents` from `links` (AUTHORING s.14 hole 2), as toilet_flush / utensils."""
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


def check_push_force(ctx):
    if ctx.event("E1") is None:
        return ItemResult(0.0, {}, "The sash was not closed (E1).")
    Fz = -net_force(ctx, [SASH], K.body_links(ctx))[:, 2]           # downward component (the sash's motion axis)
    Fm = float(max(Fz.max(), 0.0))
    return ItemResult(B.ramp(Fm, PUSH_F_FULL, PUSH_F_ZERO), {"peak_down_N": Fm},
                      f"Peak net downward body force on the sash: {Fm:.1f} N (full credit <= {PUSH_F_FULL:.0f} N, 0 at "
                      f"{PUSH_F_ZERO:.0f} N; it starts to move at 13.5 N).")


def check_lock_by_hand(ctx):
    f = ctx.event("E2")
    if f is None:
        return ItemResult(0.0, {}, "The lock was not turned (E2).")
    s = turn_start(ctx, f) or 0
    ok = bool(hands_on(ctx, [LOCK])[s:f + 1].any())
    return ItemResult(float(ok), {}, "The cam was turned with a hand." if ok else "The cam was turned without a hand.")


def check_lock_force(ctx):
    if ctx.event("E2") is None:
        return ItemResult(0.0, {}, "The lock was not turned (E2).")
    Fm = float(np.linalg.norm(net_force(ctx, [LOCK], K.body_links(ctx)), axis=1).max())
    return ItemResult(B.ramp(Fm, LOCK_F_FULL, LOCK_F_ZERO), {"peak_net_N": Fm},
                      f"Peak net body force on the cam: {Fm:.1f} N (full credit <= {LOCK_F_FULL:.0f} N, 0 at "
                      f"{LOCK_F_ZERO:.0f} N; it turns at 1.8 N at the knob).")


def check_continuous(ctx):
    """C6: one continuous push: pauses (still >= PAUSE_S) between leaving the start height and the closed stop."""
    f = ctx.event("E1")
    if f is None:
        return ItemResult(0.0, {}, "The sash was not closed (E1).")
    q = smooth_q(ctx)
    s = descent_start(ctx, f)
    e = f                                                 # E1's frame = the first frame of the closed hold
    v = np.abs(np.gradient(q)) * ctx.hz
    still = v[s:e + 1] < STILL_MS
    n, run = 0, 0
    need = B.n_frames(PAUSE_S, ctx.hz)
    for x in still:
        run = run + 1 if x else 0
        if run == need:
            n += 1
    sc = 1.0 if n == 0 else (0.5 if n == 1 else 0.0)
    return ItemResult(sc, {"pauses": n}, f"The push paused {n} time(s) on the way down (full credit 0, half 1, 0 for 2+).")


def end_closed(ctx, f):
    return bool(sash_q(ctx)[f] <= CLOSED_M)


def end_locked(ctx, f):
    return bool(lock_angle(ctx)[f] >= LOCK_DEG * DEG)


def end_hands_off(ctx, f):
    return not bool(body_on(ctx, list(PARTS))[f])


def check_home_stop(ctx):
    a = float(lock_angle(ctx)[-1]) / DEG
    sc = B.ramp(-a, -STOP_FULL_DEG, -STOP_ZERO_DEG)
    return ItemResult(sc, {"final_deg": a}, f"The cam ends at {a:.0f} deg (full credit >= {STOP_FULL_DEG:.0f}, 0 at "
                                            f"{STOP_ZERO_DEG:.0f}; the stop is at 180).")


def allowed(ctx) -> dict:
    return {**K.ALLOWED_STANDING, "hands": [WINDOW, SASH, LOCK]}


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order (close, then lock)", 4,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4")])),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8,
         K.check_stance(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plausible, multiplier="progress"),
    Item("M5", "motion", "Both hands", "The arms hang again at the end", 2, check_homes,
         gate=K.gate_event("E3", "hands off"), gate_label="E3"),
    Item("M6", "motion", "First hand", "The hand reaches toward the window directly", 2, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Sash", "The sash is closed, not slammed", 5, check_landing),
    Item("C2", "contact", "Body", "The sash is pushed with person-like force", 6, check_push_force),
    Item("C3", "contact", "Hand", "The lock is turned with a hand", 4, check_lock_by_hand),
    Item("C4", "contact", "All links", "Only the hands touch the window; the feet stay on the floor", 6,
         lambda c: K.check_allowed_contacts(allowed(c))(c), multiplier="progress"),
    Item("C5", "contact", "Hand", "The lock is turned with person-like force", 4, check_lock_force),
    Item("C6", "contact", "Sash", "One continuous push (no stop-go)", 5, check_continuous),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Sash", "\"Push the lower sash down until it closes\"", 15,
         K.check_event("E1", "Sash closed at {t}.", "The sash was not brought down to closed (E1).")),
    Item("X2", "manipulation", "Lock", "\"Then rotate the sash lock to latch it\"", 15,
         K.check_event("E2", "Locked at {t}.", "The lock was not turned to latch after the sash closed (E2).")),
    Item("X3", "manipulation", "Scene", "End state: window closed, lock engaged, hands off", 10,
         K.check_end_state({"closed": end_closed, "locked": end_locked, "hands off": end_hands_off}),
         gate=K.gate_event("E3", "hands off"), gate_label="E3"),
    Item("X4", "manipulation", "Lock", "The lock is turned home to its stop", 5, check_home_stop,
         gate=K.gate_event("E3", "hands off"), gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="close_window", title="Close and lock a window", items=list(ITEMS), events=list(EVENTS))
