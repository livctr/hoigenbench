"""burner_off_pot rubric (DRAFT): tasks/burner_off_pot/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. The knob's angle is measured from its logged frame (the twist about its axis from the frame at q = 0, constants
     handle_pose0), not from the joint signal alone; "off" = within 5 deg of OFF, held 0.3 s, reached with a right-hand
     link on the knob in the 0.5 s before.
  2. "Handle inward" = the handle's end (from the catalog's handle part) over the cooktop, >= 2 cm inside its edges,
     with the pan on the cooktop, held 0.3 s, after the right hand gripped the handle.
  3. A hand contact on the pan's body (contact point inside the pan's rim radius in the pan frame) counts as touching
     the hot pan.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
KNOB, POT, TOP = "knob", "pot", "cooktop"

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
OFF_DEG = 10.0                # chosen (call 1; source/rubric.md section 9): off = within 10 deg of OFF: half of the knob's 0-20 deg OFF
                              # detent (its 0.15 N m pull equals the knob's friction, so the knob rests anywhere in it)
OFF_HOLD_S = 0.3              # chosen: held 0.3 s
TURN_TOUCH_S = 0.5            # chosen: a right-hand link on the knob within 0.5 s before reaching off
INSIDE_M = 0.02               # chosen (call 2): the handle's end >= 2 cm inside the cooktop's edges
INWARD_HOLD_S = 0.3           # chosen
BACK_FULL, BACK_ZERO = 90.0, 135.0     # chosen: handle direction from "back" (deg): full <= 90 (side or back), 0 at 135
ON_BURNER_M = 0.04            # chosen: the pan's centre within 4 cm of the burner's centre at the end
POT_LIFT_M = 0.02             # chosen: the pan lifted > 2 cm off the cooktop counts as lifted (C4)
HOT_FULL_S, HOT_ZERO_S = 0.1, 1.0      # chosen: hand-on-the-pan's-body time (call 3)
TIME_FULL, TIME_ZERO = 10.0, 20.0      # chosen (estimate: two reach-act-release movements of ~3-4 s each, cf. Alt
                                       # Murphy 2006's 6.84 s glass sequence, V, as tv_remote)
PUSH_FULL, PUSH_ZERO = 0.01, 0.04      # chosen: the pan slides <= 1 cm before the handle grip closes
TURN_YAW_RATE = 5.0           # chosen (source/rubric.md section 9): the pan "turns" on frames whose yaw rate exceeds 5 deg/s ...
TURN_HAND_FRAC = 0.5          # ... and it was turned by the hand when a right-hand link touches it on >= 50 % of them
GRIP_KNOB_FINGERS = 1         # chosen: a knob pinch = the thumb against >= 1 finger
RIM_R = 0.10                  # estimate: the 2 qt pan's rim radius (catalog saucepan_2qt round_profile top 98 mm)
ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [KNOB, f"{KNOB}_mount", POT, "table:top", "cooktop:top"]}


# ---- signals ----------------------------------------------------------------------------------------------------------
def knob_angle(ctx):
    """The knob's twist about its axis from its frame at q = 0 (rad), from the logged knob frame."""
    def build():
        c = K.obj_const(ctx, KNOB)
        q0 = np.asarray(c["handle_pose0"]["quat"], float)
        _, q = K.obj_pose(ctx, KNOB)
        rel = S.qmul(S.qconj(np.broadcast_to(q0, q.shape)), q)
        return np.abs(np.unwrap(S.twist_angle(rel, [0.0, 0.0, 1.0])))
    return ctx.memo("knob_angle", build)


def handle_tip_local(ctx) -> np.ndarray:
    c = K.obj_const(ctx, POT)
    part = next(p for p in c.get("catalog_parts", []) if p.get("name") == "handle")
    pos = np.asarray(part["pos"], float)
    q = np.asarray(part.get("quat", [1, 0, 0, 0]), float)
    return pos + S.qrot(q, np.array([float(part["size"][0]), 0.0, 0.0]))


def handle_tip(ctx):
    def build():
        p, q = K.obj_pose(ctx, POT)
        return p + S.qrot(q, np.broadcast_to(handle_tip_local(ctx), p.shape))
    return ctx.memo("handle_tip", build)


def cooktop(ctx):
    for group in (ctx.C.get("objects") or {}, ctx.C.get("furniture") or {}, ctx.C):
        v = group.get(TOP) if isinstance(group, dict) else None
        if isinstance(v, dict) and v.get("kind") == "cooktop":
            return v
    raise KeyError("no cooktop constants")


def inward(ctx):
    def build():
        c = cooktop(ctx)
        tip = handle_tip(ctx)
        ins = S.inset_inside(tip[:, :2], np.asarray(c["polygon"], float), INSIDE_M)
        on = K.touching(ctx, K.obj_entities(ctx, POT), [TOP], K.OBJ_TOUCH_N)
        return ins & on
    return ctx.memo("inward", build)


def handle_dir_from_back(ctx):
    p, q = K.obj_pose(ctx, POT)
    x = S.qrot(q, np.broadcast_to([1.0, 0, 0], p.shape))[:, :2]
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return np.degrees(np.arccos(np.clip(x[:, 1], -1, 1)))


def hand_on_body(ctx, side="R"):
    """Call 3: frames a hand link touches the pan inside its rim radius (the body, not the handle)."""
    def build():
        r_rim = RIM_R
        p, q = K.obj_pose(ctx, POT)
        ent = K.obj_entities(ctx, POT)[0]
        m = np.zeros(ctx.T, bool)
        for l in K.hand(side).links:
            t = K.touching(ctx, l, ent)
            if not t.any():
                continue
            pw = ctx.ct.point(l, ent)
            ok = ~np.isnan(pw[:, 0])
            loc = np.full((ctx.T, 3), np.nan)
            loc[ok] = S.to_local(pw[ok][:, None, :], p[ok], q[ok])[:, 0, :]
            m |= t & np.nan_to_num(np.hypot(loc[:, 0], loc[:, 1]) < r_rim, nan=False)
        return m
    return ctx.memo(("hand_on_body", side), build)


def hand_on_handle(ctx, side="R"):
    """Frames a hand link touches the pan OUTSIDE its rim radius (the handle)."""
    def build():
        p, q = K.obj_pose(ctx, POT)
        ent = K.obj_entities(ctx, POT)[0]
        m = np.zeros(ctx.T, bool)
        for l in K.hand(side).links:
            t = K.touching(ctx, l, ent)
            if not t.any():
                continue
            pw = ctx.ct.point(l, ent)
            ok = ~np.isnan(pw[:, 0])
            loc = np.full((ctx.T, 3), np.nan)
            loc[ok] = S.to_local(pw[ok][:, None, :], p[ok], q[ok])[:, 0, :]
            m |= t & np.nan_to_num(np.hypot(loc[:, 0], loc[:, 1]) >= RIM_R, nan=False)
        return m
    return ctx.memo(("hand_on_handle", side), build)


def pan_turning(ctx):
    def build():
        _, q = K.obj_pose(ctx, POT)
        yaw = S.relative_yaw(np.broadcast_to(q[0], q.shape), q)
        k = max(1, B.n_frames(0.1, ctx.hz))
        rate = np.r_[np.zeros(k), np.abs(yaw[k:] - yaw[:-k]) * ctx.hz / k]
        return rate > TURN_YAW_RATE * DEG
    return ctx.memo("pan_turning", build)


def handle_grip(ctx):
    return ctx.memo("handle_grip", lambda: K.grasped_by(ctx, "R", POT, min_fingers=2, opposer="thumb_or_palm").holds
                    & ~hand_on_body(ctx))


def knob_grip(ctx):
    return K.grasped_by(ctx, "R", KNOB, min_fingers=GRIP_KNOB_FINGERS).holds


# ---- events -----------------------------------------------------------------------------------------------------------
def e3(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    m = knob_angle(ctx) <= OFF_DEG * DEG
    f = B.first_held(m, ctx.hz, OFF_HOLD_S, f2)
    if f is None:
        return None
    nw = B.n_frames(TURN_TOUCH_S, ctx.hz)
    touch = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, KNOB))
    return f if touch[max(0, f - nw):f + 1].any() else None


def e4(ctx):
    return K.released(ctx, "R", KNOB, ctx.event("E3"))


def e6(ctx):
    """AUTHORING 14 hole 5: the handle inward after the pan turned while a right-hand link touched it
    on >= 50 % of the turning frames; no grasp required (C2 scores the grasp)."""
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    f = B.first_held(inward(ctx), ctx.hz, INWARD_HOLD_S, f5 + 1)
    if f is None:
        return None
    turn = pan_turning(ctx)[f5:f + 1]
    if not turn.any():
        return None
    touch = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, POT))[f5:f + 1]
    return f if float(touch[turn].mean()) >= TURN_HAND_FRAC else None


def e7(ctx):
    return K.released(ctx, "R", POT, ctx.event("E6"))


EVENTS = [
    Event("E1", "R hand up", K.ev(lambda c: K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)),
          "R wrist z > table top"),
    Event("E2", "Knob gripped", K.ev(knob_grip, after="E1", hold_s=0.2), "right thumb against a finger on the knob, 0.2 s"),
    Event("E3", "Burner off", e3, "after E2: the knob within 5 deg of OFF (from its frame) for 0.3 s, turned there by "
                                  "the right hand"),
    Event("E4", "Knob released", e4, "after E3: no right-hand contact with the knob for >= 0.2 s"),
    Event("E5", "Hand on the handle", K.ev(lambda c: hand_on_handle(c), after="E1"),
          "after E1: a right-hand link touches the pan outside its rim radius (the handle)"),
    Event("E6", "Handle inward", e6, "after E5: the handle's end >= 2 cm inside the cooktop, the pan on it, 0.3 s; the "
                                     "pan turned with a right-hand link on it on >= 50 % of its turning frames"),
    Event("E7", "Pan released", e7, "after E6: no right-hand contact with the pan for >= 0.2 s"),
    Event("E8", "R hand home", K.ev(lambda c: K.home_mask(c, "R"), after="E7"),
          "after E7: R wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_safe_order(ctx):
    f3 = ctx.event("E3")
    first = B.first_true(K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, POT)))
    ok = first is not None and f3 is not None and first > f3
    return ItemResult(float(ok), {"first_pan_touch": first, "E3": f3},
                      f"The pan was first touched at {ctx.fmt_t(first)}, the burner was off at {ctx.fmt_t(f3)}: " +
                      ("burner off first." if ok else "not in the safe order."))


def check_hot(ctx):
    m = hand_on_body(ctx, "R") | hand_on_body(ctx, "L")
    Tv = float(B.clean_episodes(m, ctx.hz).sum() / ctx.hz)
    return ItemResult(B.ramp(Tv, HOT_FULL_S, HOT_ZERO_S), {"T_body_s": Tv},
                      f"A hand touched the pan's body (not its handle) for {Tv:.2f} s (full credit <= {HOT_FULL_S} s, "
                      f"0 at {HOT_ZERO_S} s).")


def check_on_cooktop(ctx):
    sl = ctx.window("E5", "E7")
    if sl is None:
        return ItemResult(0.0, {}, "The pan was not turned (E5 / E7 missing).")
    p, _ = K.obj_pose(ctx, POT)
    lift = float(p[sl, 2].max() - p[0, 2])
    on = B.frac(K.touching(ctx, K.obj_entities(ctx, POT), [TOP], K.OBJ_TOUCH_N)[sl])
    ok = lift <= POT_LIFT_M
    return ItemResult(float(ok), {"max_lift_m": lift, "on_cooktop_frac": on},
                      f"While turned, the pan rose at most {lift * 100:.1f} cm (limit {POT_LIFT_M * 100:.0f} cm) and "
                      f"touched the cooktop on {on:.0%} of frames.")


def check_releases(ctx):
    a, b = ctx.event("E4") is not None, ctx.event("E7") is not None
    return ItemResult((a + b) / 2, {"knob": a, "pan": b},
                      f"Let go of the knob: {'yes' if a else 'no'}; of the pan: {'yes' if b else 'no'}.")


def check_knob_grip(ctx):
    sl = ctx.window("E2", "E3")
    if sl is None:
        return ItemResult(0.0, {}, "The knob was not turned off in a grip (E2 / E3 missing).")
    touch = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, KNOB))[sl]
    g = knob_grip(ctx)[sl]
    v = float((g | ~touch).mean())
    return ItemResult(B.ramp(1 - v, 0.05, 0.5), {"share": v},
                      f"While turning the knob, the thumb-against-finger grip holds (or the hand is off it) on {v:.0%} "
                      f"of frames (full credit >= 95 %).")


def check_handle_grip(ctx):
    sl = ctx.window("E5", "E6")
    if sl is None:
        return ItemResult(0.0, {}, "The pan was not turned inward by its handle (E5 / E6 missing).")
    turn = pan_turning(ctx)[sl]
    touch = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, POT))[sl]
    m = turn & touch if (turn & touch).any() else touch
    v = float(handle_grip(ctx)[sl][m].mean()) if m.any() else 0.0
    return ItemResult(B.ramp(1 - v, 0.05, 0.5), {"share": v},
                      f"While the hand turned the pan, it held the handle in a grip (thumb or palm against >= 2 fingers) "
                      f"on {v:.0%} of those frames (full credit >= 95 %; a push with an open hand scores 0).")


def check_no_push(ctx):
    f5 = ctx.event("E5")
    g = B.first_true(handle_grip(ctx), f5)
    f = g if g is not None else (ctx.event("E6") or ctx.T - 1)
    first = B.first_true(K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, POT)))
    p, _ = K.obj_pose(ctx, POT)
    a = first if first is not None and first <= f else f
    d = float(np.linalg.norm(p[a:f + 1, :2] - p[a, :2], axis=-1).max())
    return ItemResult(B.ramp(d, PUSH_FULL, PUSH_ZERO), {"moved_m": d},
                      f"Before the handle grip closed the pan slid {d * 100:.1f} cm (full credit <= "
                      f"{PUSH_FULL * 100:.0f} cm, 0 at {PUSH_ZERO * 100:.0f}).")


def check_stays_off(ctx):
    f3 = ctx.event("E3")
    a = knob_angle(ctx)[f3:]
    ok = bool((a <= OFF_DEG * DEG).all())
    return ItemResult(float(ok), {"max_after_deg": float(np.degrees(a.max()))},
                      "The burner stays off to the end." if ok else
                      f"The knob left OFF again (up to {np.degrees(a.max()):.0f} deg).")


def check_back(ctx):
    f = ctx.event("E6")
    ang = float(handle_dir_from_back(ctx)[ctx.T - 1])
    return ItemResult(B.ramp(ang, BACK_FULL, BACK_ZERO), {"from_back_deg": ang},
                      f"At the end the handle points {ang:.0f} deg away from the back of the cooktop (full credit <= "
                      f"{BACK_FULL:.0f} deg, i.e. to the side or the back; 0 at {BACK_ZERO:.0f}).")


def gate_pan_touched(ctx):
    """AUTHORING 14 hole 8: C3 needs a body contact with the pan (never touching it is not 'only by its handle')."""
    t = K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, POT))
    return bool(t.any()), "the pan was never touched"


def end_off(ctx, f):
    return bool(knob_angle(ctx)[f] <= OFF_DEG * DEG)


def end_inward(ctx, f):
    return bool(inward(ctx)[f])


def end_on_burner(ctx, f):
    if ctx.event("E6") is None:                    # hole 8: the pan's quarters need the pan turned (E6)
        return False
    c = cooktop(ctx)
    p, _ = K.obj_pose(ctx, POT)
    bx = np.array(c["burners"]["front_left"][:2], float)
    p0 = p[0, :2]
    b = bx if np.linalg.norm(p0 - bx) < 0.05 else p0
    return bool(np.linalg.norm(p[f, :2] - b) <= ON_BURNER_M)


def end_hands_off(ctx, f):
    if ctx.event("E6") is None:                    # hole 8
        return False
    return not bool(K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, POT) + K.obj_entities(ctx, KNOB))[f])


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "L hand", "\"The left hand stays resting on the lap\"", 3, K.check_idle_hand("L"),
         gate=K.gate_event("E2", "knob gripped"), gate_label="E2"),
    Item("M4", "motion", "Body", "A person-like time", 3, K.check_time_band(("onset", "R", "E2"), "E8", TIME_FULL,
                                                                            TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The hand \"reaches to the burner's knob\"", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 4,
         K.check_plausibility([KNOB, POT], reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M7", "motion", "R hand", "\"Only then, with the burner off\": the safe order", 4, check_safe_order,
         gate=K.gate_event("E5", "hand on the handle"), gate_label="E5"),
    Item("M8", "motion", "R hand", "The hand \"returns to its original position\"", 2, K.check_home("R"),
         gate=K.gate_event("E7", "pan released"), gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "R fingers", "The knob is gripped \"between the thumb and fingers\"", 6, check_knob_grip),
    Item("C2", "contact", "R hand", "The pan is turned \"by its handle\"", 6, check_handle_grip),
    Item("C3", "contact", "R hand", "\"The hand touches the pan only by its handle\" (the body may be hot)", 6, check_hot,
         gate=gate_pan_touched, gate_label="pan touched"),
    Item("C4", "contact", "All links", "Only the right hand touches the knob and pan; nothing else is touched", 5,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C5", "contact", "R hand", "The pan is grasped, not pushed around before the grip closes", 3, check_no_push,
         gate=K.gate_event("E5", "hand on the handle"), gate_label="E5"),
    Item("C6", "contact", "R hand", "The hand lets go of the knob and of the handle", 4, check_releases),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Knob", "**\"Burner off\"**", 15,
         K.check_event("E3", "Burner turned off at {t}.", "The burner was not turned off by the right hand (E3).")),
    Item("X2", "manipulation", "Knob", "The burner stays off", 5, check_stays_off,
         gate=K.gate_event("E3", "burner off"), gate_label="E3"),
    Item("X3", "manipulation", "Pan", "**\"Pot handle over the stovetop, not past the edge\"**", 14,
         K.check_event("E6", "Handle turned inward over the cooktop at {t}.", "The handle was not turned inward over the "
                       "cooktop by the right hand (E6).")),
    Item("X4", "manipulation", "Pan", "The handle \"points toward the back\" (or the side)", 3, check_back,
         gate=K.gate_event("E6", "handle inward"), gate_label="E6"),
    Item("X5", "manipulation", "Pan", "The pan stays standing on the cooktop while turned", 3, check_on_cooktop,
         gate=K.gate_event("E6", "handle inward"), gate_label="E6"),
    Item("X6", "manipulation", "Scene", "End state: burner off, handle inward, pan on its burner, hands off", 5,
         K.check_end_state({"burner off": end_off, "handle inward": end_inward, "pan on its burner": end_on_burner,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E3", "burner off"), gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="burner_off_pot", title="Turn off the burner and turn the pot handle inward", items=list(ITEMS),
                  events=list(EVENTS))
