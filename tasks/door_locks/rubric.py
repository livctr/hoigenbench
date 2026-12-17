"""door_locks rubric: tasks/door_locks/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. The thumb turn's angle is read from the LOGGED POSE of the turn body
(its twist about the door normal since t = 0); the bolt from extra/door_bolt_q must agree (the cam). The chain knob's
place is read from its logged pose in the track frame (constants["objects"]["door"]["track"]): s along the slot from
the closed end, d in front of the door face, z off the slot's centre line. Judgment calls (numbering = source/rubric.md
section 6):
  1. Locked (E2) = turn >= LOCK_DEG and the bolt >= BOLT_FRAC of its throw, held HOLD_S, moved by the body (a body link
     on the turn on >= half of the frames it turned and in the second before).
  3. Into the track (E4) = the knob's head in the channel behind the lips, in a run of in-channel frames that BEGAN in
     the entry window (the only way in), a body link on the knob or the chain in the second before.
  4. Seated (E5) = in the channel within SEAT_TOL of the closed end, held HOLD_S; it must stay there with no hand (E6).
  7. Either hand for each step (AUTHORING 14.1).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
DOOR, TURN, KNOB = "door", "door_turn", "chain_knob"
TRACK_ENT, CHAIN_ENT = "door_track", "door_chain"

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a state held >= 0.2 s
LOCK_DEG = 80.0               # derived: the lock's quarter turn is 90 deg (a23_door_locks); 80 = 90 - 10 deg for the
                              # 60 Hz log and the soft end stop (the rig settles at 90.6-91.2 deg)
BOLT_FRAC = 0.8               # chosen: the bolt out >= 80 % of its 25.4 mm throw (the cam gives 22.6 mm at 80 deg)
TURN_RATE = 10.0              # chosen (as cabinet_knob / lamp_bulb): the turn "turns" when > 10 deg/s
BODY_FRAC = 0.5               # chosen (as cabinet_knob TOOL_FRAC): a body link on the turn on >= 50 % of turning frames
MOVED_BY_BODY_S = 1.0         # chosen (as cabinet_knob): a body link on the part in the second before the event
CH_TOL = 0.001                # chosen: 1 mm on the channel's depth range (the rig's seated head sits mid-channel, d 4.0)
ENTRY_TOL = 0.003             # chosen: the first in-channel frame within 3 mm of the entry window's s range
SEAT_TOL = 0.003              # chosen: seated = the head's edge within 3 mm of the closed end (rig: 0.0-0.1 mm)
RELEASE_S = 0.5               # chosen (as hole 9's rule): no hand on the knob / chain for >= 0.5 s
PINCH_FULL, PINCH_ZERO = 0.8, 0.4      # chosen: the turn pinched on >= 80 % of its turning frames (0 at 40 %)
ENTRY_FULL, ENTRY_ZERO = 0.5, 0.1      # chosen: the knob / last link pinched on >= 50 % of the 0.5 s before E4
ENTRY_WIN_S = 0.5             # chosen: the window before E4 judged by C2
TURN_TAU = 0.25              # derived (rig): the least test torque that locks (0.20 N m does not)
TURN_R_PAD = 0.012            # estimate: a finger pad centred 12 mm out on the tab's 19 mm half-length
TURN_NEED_N = TURN_TAU / TURN_R_PAD    # derived: 20.8 N, the least SUMMED normal force on the tab's faces that turns it
                                       # (only face-normal forces give torque about the turn's axis), with no squeeze
TURN_F_FULL, TURN_F_ZERO = 40.0, 85.0  # full <= ~2x the need (chosen, inside AUTHORING 7.4's 1.2-3x
                                       # per-digit grip margin), 0 at ~4x (chosen; ~half an adult's summed lateral pinch,
                                       # 2 x ~70-110 N [E, typical published norms, not verified here]). Was 20 / 50 N
                                       # (chosen): its full credit sat at the need itself
KNOB_MOVE_FULL, KNOB_MOVE_ZERO = 0.02, 0.005   # chosen: X2's knob carried >= 2 cm while pinched
KNOB_F_FULL, KNOB_F_ZERO = 10.0, 30.0  # chosen: summed hand normal force on the knob / chain over [E3, E6]; the rig's
                                       # gripper needed <= 3.7 N to insert and slide it (rig)
PATH_FULL, PATH_ZERO = 1.6, 2.5       # chosen (as tv_remote M6): path / straight line of the first reach
UNLOCKED_CREDIT = 0.5          # chosen: locked, then unlocked again by the end = half credit (no cliff on E2)
STAY_FULL, STAY_ZERO = 0.98, 0.5       # chosen: seated on >= 98 % of the frames after E6 (0 at 50 %)
TIME_FULL, TIME_ZERO = 15.0, 30.0      # estimate: a person ~6-8 s (deadbolt 1.5-2 s, chain 3-5 s, return 1 s; no
                                       # timed source found); full = 2x that (chosen), 0 at 30 s (chosen)

ALLOWED = {**K.ALLOWED_STANDING,
           "R_hand": [DOOR, TRACK_ENT, TURN, CHAIN_ENT, KNOB], "L_hand": [DOOR, TRACK_ENT, TURN, CHAIN_ENT, KNOB],
           "forearms": [DOOR, TRACK_ENT, CHAIN_ENT, KNOB],          # hole 18: arms on the door while working the chain
           "R_arm": [CHAIN_ENT], "L_arm": [CHAIN_ENT], "torso": [CHAIN_ENT]}   # hole 11: the hanging chain may drape


# ---- scene ------------------------------------------------------------------------------------------------------------
def dc(ctx) -> dict:
    return K.obj_const(ctx, DOOR)


def tc(ctx) -> dict:
    return dc(ctx)["track"]


def chain_ents(ctx) -> list[str]:
    return [CHAIN_ENT]


def knob_ents(ctx) -> list[str]:
    return K.obj_entities(ctx, KNOB)


def hands(ctx) -> list[str]:
    return K.hand("R").links + K.hand("L").links


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    """mask[f] true for any frame in (f - n, f]."""
    c = np.r_[0, np.cumsum(mask.astype(int))]
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(idx + 1 - n, 0)]) > 0


def turn_q(ctx) -> np.ndarray:
    """Thumb-turn angle (rad, + = locking) from the logged turn pose: its twist about the door normal since t = 0."""
    def build():
        _, q = K.obj_pose(ctx, TURN)
        ax = np.asarray(dc(ctx)["turn"]["axis_world"], float)
        rel = S.qmul(q, np.broadcast_to(S.qconj(q[0]), q.shape))
        return np.unwrap(np.array([S.twist_angle(r, ax) for r in rel]))
    return ctx.memo("turn_q", build)


def bolt_ok(ctx) -> np.ndarray:
    b = K.extra(ctx, f"{DOOR}_bolt_q")
    if b is None:
        return np.zeros(ctx.T, bool)
    return b >= BOLT_FRAC * float(dc(ctx)["bolt"]["throw"])


def locked(ctx) -> np.ndarray:
    return ctx.memo("locked", lambda: (turn_q(ctx) >= LOCK_DEG * DEG) & bolt_ok(ctx))


def turning(ctx) -> np.ndarray:
    def build():
        q = turn_q(ctx)
        k = max(1, B.n_frames(0.1, ctx.hz))
        rate = np.r_[np.zeros(k), (q[k:] - q[:-k]) * ctx.hz / k]
        return rate > TURN_RATE * DEG
    return ctx.memo("turning", build)


def body_on(ctx, ents) -> np.ndarray:
    return K.touching(ctx, K.body_links(ctx), ents)


def knob_track(ctx) -> np.ndarray:
    """(T, 3): the knob head's centre in the track frame (s, d, z), from its logged pose."""
    def build():
        c = tc(ctx)
        p, _ = K.obj_pose(ctx, KNOB)
        v = p - np.asarray(c["origin_world"], float)
        return np.stack([v @ np.asarray(c["s_axis_world"], float), v @ np.asarray(c["depth_axis_world"], float),
                         v @ np.asarray(c["up_axis_world"], float)], axis=1)
    return ctx.memo("knob_track", build)


def in_channel(ctx) -> np.ndarray:
    def build():
        c = tc(ctx)
        k = knob_track(ctx)
        ht = float(c["head_t"])
        d0, d1 = float(c["channel_d"][0]) + ht / 2 - CH_TOL, float(c["channel_d"][1]) - ht / 2 + CH_TOL
        ok = (k[:, 1] >= d0) & (k[:, 1] <= d1) & (np.abs(k[:, 2]) <= float(c["channel_half_z"]))
        ok &= (k[:, 0] >= -SEAT_TOL) & (k[:, 0] <= float(c["window_s"][1]) + ENTRY_TOL)
        return ok
    return ctx.memo("in_channel", build)


def entered(ctx) -> np.ndarray:
    """In-channel frames whose run began inside the entry window (judgment call 3)."""
    def build():
        c = tc(ctx)
        ic = in_channel(ctx)
        s = knob_track(ctx)[:, 0]
        lo, hi = float(c["window_s"][0]) - ENTRY_TOL, float(c["window_s"][1]) + ENTRY_TOL
        out = np.zeros(ctx.T, bool)
        f = 0
        while f < ctx.T:
            if not ic[f]:
                f += 1
                continue
            g = f
            while g < ctx.T and ic[g]:
                g += 1
            if lo <= s[f] <= hi:
                out[f:g] = True
            f = g
        return out
    return ctx.memo("entered", build)


def seated(ctx) -> np.ndarray:
    return ctx.memo("seated", lambda: entered(ctx) & (knob_track(ctx)[:, 0] <= float(tc(ctx)["head_r"]) + SEAT_TOL))


def knob_moved_by_body(ctx) -> np.ndarray:
    n = B.n_frames(MOVED_BY_BODY_S, ctx.hz)
    return ctx.memo("knob_by_body", lambda: recent(body_on(ctx, knob_ents(ctx) + chain_ents(ctx)), n))


def knob_pinched(ctx) -> np.ndarray:
    ents = knob_ents(ctx) + chain_ents(ctx)
    return ctx.memo("knob_pinched", lambda: K.grasped_by(ctx, "R", KNOB, min_fingers=1, ents=ents).holds
                    | K.grasped_by(ctx, "L", KNOB, min_fingers=1, ents=ents).holds)


def hand_on_knob(ctx) -> np.ndarray:
    return ctx.memo("hand_on_knob", lambda: K.touching(ctx, hands(ctx), knob_ents(ctx) + chain_ents(ctx)))


def turn_side(ctx) -> str:
    """The hand on the turn first (R if both / neither): the reach item follows it (either hand, hole 13)."""
    r = B.first_true(K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, TURN)))
    l = B.first_true(K.touching(ctx, K.hand("L").links, K.obj_entities(ctx, TURN)))
    if l is not None and (r is None or l < r):
        return "L"
    return "R"


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(K.touching(ctx, hands(ctx), K.obj_entities(ctx, TURN)))


def e2(ctx):
    f = B.first_held(locked(ctx), ctx.hz, HOLD_S, 0)
    if f is None:
        return None
    q = turn_q(ctx)
    low = np.flatnonzero(q[:f + 1] < 10 * DEG)
    a = int(low[-1]) if low.size else 0
    on = body_on(ctx, K.obj_entities(ctx, TURN))
    tr = turning(ctx)[a:f + 1]
    if not tr.any() or float(on[a:f + 1][tr].mean()) < BODY_FRAC:
        return None
    n = B.n_frames(MOVED_BY_BODY_S, ctx.hz)
    if not on[max(0, f - n):f + 1].any():
        return None
    return f


def e3(ctx):
    return B.first_held(knob_pinched(ctx), ctx.hz, HOLD_S, 0)


def e4(ctx):
    return B.first_true(entered(ctx) & knob_moved_by_body(ctx))


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    st = seated(ctx)
    f = B.first_true(st & knob_moved_by_body(ctx), f4)
    if f is None:
        return None
    n = B.n_frames(HOLD_S, ctx.hz)
    return f if st[f:f + n + 1].all() else None


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    return B.first_held((~hand_on_knob(ctx)) & seated(ctx), ctx.hz, RELEASE_S, f5)


def e7(ctx):
    f2, f6 = ctx.event("E2"), ctx.event("E6")
    if f2 is None or f6 is None:
        return None
    return B.first_held(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), ctx.hz, HOLD_S, max(f2, f6) + 1)


EVENTS = [
    Event("E1", "Thumb turn touched", e1, "the first frame a hand touches the thumb turn"),
    Event("E2", "Deadbolt locked", e2, f"the turn >= {LOCK_DEG:.0f} deg (logged pose) and the bolt >= "
                                       f"{BOLT_FRAC:.0%} of its throw, held {HOLD_S} s, turned by the body"),
    Event("E3", "Chain knob pinched", e3, f"a hand's thumb and a finger hold the knob / chain, >= {HOLD_S} s"),
    Event("E4", "Knob into the track", e4, "the knob's head behind the lips, entered through the window, moved by "
                                           "the body"),
    Event("E5", "Knob at the locked end", e5, f"after E4: in the channel within {SEAT_TOL * 1e3:.0f} mm of the closed "
                                              f"end, held {HOLD_S} s, moved there by the body"),
    Event("E6", "Knob let go, stays seated", e6, f"after E5: no hand on the knob / chain for {RELEASE_S} s, still seated"),
    Event("E7", "Hands home", e7, "after E2 and E6: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def turn_window(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    q = turn_q(ctx)
    low = np.flatnonzero(q[:f2 + 1] < 10 * DEG)
    return (int(low[-1]) if low.size else 0), f2


def check_turn_pinch(ctx):
    w = turn_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "No locking turn to judge (E2 not detected).")
    a, b = w
    tr = turning(ctx)[a:b + 1]
    g = (K.grasped_by(ctx, "R", TURN, min_fingers=1).holds | K.grasped_by(ctx, "L", TURN, min_fingers=1).holds)[a:b + 1]
    v = float(g[tr].mean()) if tr.any() else 0.0
    return ItemResult(B.ramp(1 - v, 1 - PINCH_FULL, 1 - PINCH_ZERO), {"pinch_frac": v},
                      f"The thumb turn was pinched (thumb and a finger on the tab) on {v:.0%} of the frames it turned "
                      f"(full credit >= {PINCH_FULL:.0%}, 0 at {PINCH_ZERO:.0%}).")


def check_entry_pinch(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "The knob never went into the track (E4 not detected).")
    a = max(0, f4 - B.n_frames(ENTRY_WIN_S, ctx.hz))
    v = float(knob_pinched(ctx)[a:f4 + 1].mean())
    return ItemResult(B.ramp(1 - v, 1 - ENTRY_FULL, 1 - ENTRY_ZERO), {"pinch_frac": v},
                      f"The knob or its last link was pinched on {v:.0%} of the {ENTRY_WIN_S} s before it went into "
                      f"the track (full credit >= {ENTRY_FULL:.0%}, 0 at {ENTRY_ZERO:.0%}).")


def check_turn_force(ctx):
    w = turn_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "No locking turn to judge (E2 not detected).")
    a, b = w
    fz = K.force(ctx, hands(ctx), K.obj_entities(ctx, TURN))[a:b + 1]
    pk = float(fz.max()) if fz.size else 0.0
    return ItemResult(B.ramp(pk, TURN_F_FULL, TURN_F_ZERO), {"peak_N": pk},
                      f"Peak summed hand force on the thumb turn while turning it: {pk:.1f} N (full credit <= "
                      f"{TURN_F_FULL:.0f} N, 0 at {TURN_F_ZERO:.0f} N; turning it needs >= {TURN_NEED_N:.0f} N summed "
                      f"on the tab's faces: {TURN_TAU} N m at {TURN_R_PAD * 1e3:.0f} mm).")


def check_knob_force(ctx):
    f3, f4 = ctx.event("E3"), ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "The knob never went into the track (E4 not detected).")
    f6 = ctx.event("E6")
    a = f3 if f3 is not None and f3 < f4 else max(0, f4 - B.n_frames(2.0, ctx.hz))
    b = f6 if f6 is not None else ctx.T - 1
    fz = K.force(ctx, hands(ctx), knob_ents(ctx) + chain_ents(ctx))[a:b + 1]
    pk = float(fz.max()) if fz.size else 0.0
    return ItemResult(B.ramp(pk, KNOB_F_FULL, KNOB_F_ZERO), {"peak_N": pk},
                      f"Peak summed hand force on the knob / chain while putting it on: {pk:.1f} N (full credit <= "
                      f"{KNOB_F_FULL:.0f} N, 0 at {KNOB_F_ZERO:.0f} N; the rig slides it with <= 4 N).")


def check_end(ctx):
    """Holes 8 / 20: each lock's quarters count only after its own event (the deadbolt: E2; the
    chain: E5), so a lock never done pays neither 'locked / seated' nor 'hand off'."""
    f = ctx.T - 1
    d2, d5 = ctx.event("E2") is not None, ctx.event("E5") is not None
    a = d2 and bool(locked(ctx)[f])
    b = d5 and bool(seated(ctx)[f])
    c = d2 and not bool(K.touching(ctx, hands(ctx), K.obj_entities(ctx, TURN))[f])
    d = d5 and not bool(hand_on_knob(ctx)[f])
    checks = {"deadbolt locked": a, "chain seated": b, "hand off the turn": c, "hand off the chain": d}
    fails = [k for k, v in checks.items() if not v]
    return ItemResult(sum(checks.values()) / 4, {"checks": checks},
                      f"{sum(checks.values())}/4 end-state checks pass" + (f"; failing: {', '.join(fails)}" if fails else "")
                      + ".")


def gate_end(ctx):
    return (ctx.event("E2") is not None or ctx.event("E5") is not None), "neither E2 (locked) nor E5 (chain seated)"


def first_lock_touch(ctx):
    """(side, frame) of the first hand contact with either lock (the turn, the knob or the chain): the first reach."""
    best = None
    for side in ("R", "L"):
        f = B.first_true(K.touching(ctx, K.hand(side).links, K.obj_entities(ctx, TURN) + knob_ents(ctx) + chain_ents(ctx)))
        if f is not None and (best is None or f < best[1]):
            best = (side, f)
    return best


def check_reach(ctx):
    """The first reach (to whichever lock is first) is direct: wrist path / straight line from its onset."""
    ft = first_lock_touch(ctx)
    if ft is None:
        return ItemResult(0.0, {}, "No reach to a lock detected (no hand touched the thumb turn or the chain).")
    side, fe = ft
    fs = K.onset(ctx, side, 0, fe)
    if fs is None or fe <= fs:
        return ItemResult(0.0, {}, "No movement onset before the first touch of a lock.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:fe + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho, "side": side},
                      f"The first reach (the {side} hand to a lock): path / straight line = {rho:.2f} (full credit <= "
                      f"{PATH_FULL}, 0 at {PATH_ZERO}).")


def check_locked(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return ItemResult(0.0, {}, "The deadbolt was not locked by turning the thumb turn (E2).")
    end = bool(locked(ctx)[-1])
    return ItemResult(1.0 if end else UNLOCKED_CREDIT, {"locked_at_end": end},
                      f"Deadbolt locked at {ctx.fmt_t(f2)}" + ("; still locked at the end." if end else
                      f"; but unlocked again by the end ({UNLOCKED_CREDIT:.0%} credit)."))


def check_picked_up(ctx):
    """Hole 1: E3, and the knob carried while pinched (its largest displacement from where it hung,
    on the pinched frames): full >= 2 cm, 0 at 0.5 cm; a pinch that leaves the knob where it hangs is not a pick-up."""
    f3 = ctx.event("E3")
    if f3 is None:
        return ItemResult(0.0, {}, "The chain's knob was never held in a pinch (E3).")
    p, _ = K.obj_pose(ctx, KNOB)
    pin = knob_pinched(ctx)
    dmax = float(np.linalg.norm(p[pin] - p[0], axis=1).max()) if pin.any() else 0.0
    return ItemResult(B.ramp(-dmax, -KNOB_MOVE_FULL, -KNOB_MOVE_ZERO), {"moved_m": dmax},
                      f"Knob pinched at {ctx.fmt_t(f3)} and carried up to {dmax * 100:.1f} cm while pinched (full "
                      f"credit >= {KNOB_MOVE_FULL * 100:.0f} cm, 0 at {KNOB_MOVE_ZERO * 100:.1f} cm).")


def check_stays(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return ItemResult(0.0, {}, "The knob was not let go while seated (E6 not detected).")
    v = float(seated(ctx)[f6:].mean())
    return ItemResult(B.ramp(1 - v, 1 - STAY_FULL, 1 - STAY_ZERO), {"seated_frac": v},
                      f"After it was let go at {ctx.fmt_t(f6)} the knob stayed seated on {v:.0%} of the remaining frames "
                      f"(full credit >= {STAY_FULL:.0%}, 0 at {STAY_ZERO:.0%}).")


def check_time(ctx):
    f1 = ctx.event("E1")
    on = {s_: K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")}
    on = {k: v for k, v in on.items() if v is not None}
    side = min(on, key=on.get) if on else turn_side(ctx)
    return K.check_time_band(("onset", side, "E1"), "E7", TIME_FULL, TIME_ZERO)(ctx)


def check_home_both(ctx):
    r, l = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.score, "L": l.score}, f"R: {r.note} L: {l.note}")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Deadbolt first, \"then\" the chain; phases in order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7"), ("E2", "<", "E7")])),
    Item("M2", "motion", "Feet / pelvis", "The person stays standing in place", 3, K.check_standing(),
         multiplier="progress"),
    Item("M3", "motion", "Body", "A stable stance", 2, K.check_stance(), multiplier="progress"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 4, check_time),
    Item("M5", "motion", "Body", "Physically plausible human motion", 5, K.check_plausibility([TURN, KNOB]),
         multiplier="progress"),
    Item("M6", "motion", "Both wrists", "The hands return to their start", 3, check_home_both,
         gate=K.gate_event("E6", "knob let go"), gate_label="E6"),
    Item("M7", "motion", "Hand", "The first reach to a lock is direct", 3, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Hand", "The thumb turn is turned in a pinch", 7, check_turn_pinch,
         gate=K.gate_event("E2", "deadbolt locked"), gate_label="E2"),
    Item("C2", "contact", "Hand", "\"Grasp chain\": the knob is held in a pinch as it goes in", 6, check_entry_pinch,
         gate=K.gate_event("E4", "knob into the track"), gate_label="E4"),
    Item("C3", "contact", "All links", "Only the hands work the locks; nothing else is touched", 7,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The thumb turn is not squeezed hard", 5, check_turn_force,
         gate=K.gate_event("E2", "deadbolt locked"), gate_label="E2"),
    Item("C5", "contact", "Hand", "The chain knob is handled gently", 5, check_knob_force,
         gate=K.gate_event("E4", "knob into the track"), gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Deadbolt", "\"Turn the deadbolt thumb turn to lock it\" (success criterion)", 15,
         check_locked),
    Item("X2", "manipulation", "Chain", "The chain's knob is picked up", 4, check_picked_up),
    Item("X3", "manipulation", "Chain", "\"Slide the chain's knob into the track\"", 8,
         K.check_event("E4", "Knob into the track at {t}.", "The knob never went into the track (E4).")),
    Item("X4", "manipulation", "Chain", "\"Push it to the locked end\" (success criterion)", 10,
         K.check_event("E5", "Knob at the locked end at {t}.", "The knob was not pushed to the locked end (E5).")),
    Item("X5", "manipulation", "Chain", "The chain stays seated on its own after it is let go", 3,
         check_stays),
    Item("X6", "manipulation", "Door", "End state: deadbolt extended, chain seated, hands off", 5, check_end,
         gate=gate_end, gate_label="E2 or E5"),
]


def build_rubric() -> Rubric:
    return Rubric(task="door_locks", title="Lock the front door for the night", items=list(ITEMS), events=list(EVENTS))
