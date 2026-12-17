"""reset_gfci rubric (DRAFT): tasks/reset_gfci/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. "Reset" is re-checked, not trusted: the outlet's latch state must rise at a frame where, over the 0.15 s before,
     only right-hand links touch the Reset button (no other body link, no object), and the logged button depression
     reaches the latch depth or the latched rest depth (within 3 frames: the latch decides at 2 ms, the log samples at
     60 Hz; CHOICE 4).
  2. "Stays in" = after the hand lets go, the button's depression stays >= the latched rest depth - 0.3 mm and the
     latch state stays on to the end.
  3. The presser is the right-hand link with the largest summed force on the button in that window; a distal phalanx
     (fingertip or thumb tip) is full credit (C1).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
OUT = "outlet"

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HAND_UP_M = 0.05              # chosen: E1 = the right wrist >= 5 cm above its start (no table in this scene)
PRESS_WIN_S = 0.15            # chosen (as tv_remote): who touches the button in the 0.15 s before the latch
LATCH_FRAMES = 3              # chosen (CHOICE 1): the depth reaches the latch depth within 3 frames of the latch
HELD_TOL_M = 0.0003           # chosen (CHOICE 2): "stays in" = depth >= the latched rest depth - 0.3 mm
FORCE_FULL, FORCE_ZERO = 30.0, 60.0    # chosen: 2x / 4x the 15 N latch force (keystrokes peak at 2.4-4.4x their make
                                       # force: Jindrich et al. 2004 Clin Biomech 19:600-608 Table 2, V, as tv_remote)
TIME_FULL, TIME_ZERO = 6.0, 12.0       # chosen: a reach-press-return; tv_remote's band is 10 s for reach-grasp-lift-
                                       # aim-press-set down-return (Alt Murphy 2006 basis), this task has no grasp
TEST_TOUCH_M = 0.0005                  # chosen: the Test button counts as pressed beyond 0.5 mm of depression
HOLD_S = 0.2                           # chosen (as tv_remote)

ALLOWED = {**{k: v for k, v in K.ALLOWED_SEATED.items() if k != "forearms"},
           "R_hand": [OUT, f"{OUT}_reset", "wall"]}


def oc(ctx):
    return K.obj_const(ctx, OUT)


def depth(ctx, which):
    a = K.extra(ctx, f"{OUT}_{which}_depth")
    return np.zeros(ctx.T) if a is None else a


def latch_rises(ctx) -> list[int]:
    a = K.extra(ctx, f"{OUT}_latched")
    if a is None:
        return []
    b = a > 0.5
    return [int(f) for f in np.flatnonzero(b[1:] & ~b[:-1]) + 1]


def presses(ctx) -> list[dict]:
    """Every latch rise with who was on the Reset button in the window before it and whether the logged depth
    reached the latch depth (CHOICE 1)."""
    def build():
        c = oc(ctx)["reset"]
        ent = c["entity"]
        body = set(HY.body_entities(ctx.log))
        nw = max(1, B.n_frames(PRESS_WIN_S, ctx.hz))
        RH = K.hand("R")
        dp = depth(ctx, "reset")
        out = []
        for f in latch_rises(ctx):
            lo = max(0, f - nw)
            who = {}
            for e in ctx.log.meta["entity_names"]:
                if e == ent:
                    continue
                F = ctx.ct.force(e, ent)[lo:f + 1]
                thr = 0.5 if e in body else K.OBJ_TOUCH_N
                if (F > thr).any():
                    who[e] = float(F.sum())
            r_links = {k: v for k, v in who.items() if k in RH.links}
            others = [k for k in who if k not in RH.links]
            presser = max(r_links, key=r_links.get) if r_links else None
            # CHOICE 4 ('jab'): a 10 ms jab latches between two 60 Hz frames, so the logged depth may never
            # show q_latch; after a real latch the button rests at q_held, which an unlatched button reaches only under
            # ~14 N. Accept either depth within the window.
            win = dp[max(0, f - LATCH_FRAMES):f + LATCH_FRAMES + 1]
            deep = bool((win >= c["q_latch"] - 1e-5).any() or (win >= c["q_held"] - HELD_TOL_M).any())
            valid = bool(presser) and not others and deep
            why = ([] if presser else ["no right-hand link on the button"]) + \
                  ([f"also on the button: {', '.join(others)}"] if others else []) + \
                  ([] if deep else ["the button never reached its latch depth"])
            out.append({"frame": f, "t": float(ctx.t[f]), "presser": presser, "others": others, "valid": valid,
                        "why": why})
        return out
    return ctx.memo("presses", build)


def valid_press(ctx):
    vp = [p for p in presses(ctx) if p["valid"]]
    return vp[0] if vp else None


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    p, _ = K.link_pose(ctx, K.hand("R").palm)
    return B.first_true(p[:, 2] >= p[0, 2] + HAND_UP_M)


def e2(ctx):
    c = oc(ctx)
    m = K.touching(ctx, K.hand("R").links, [OUT, c["reset"]["entity"], c["test"]["entity"]])
    return B.first_true(m, B.after(ctx.event("E1")) or 0)


def e3(ctx):
    p = valid_press(ctx)
    return p["frame"] if p is not None else None


def e4(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    c = oc(ctx)
    ents = [OUT, c["reset"]["entity"], c["test"]["entity"]]
    f = B.first_held(~K.touching(ctx, K.hand("R").links, ents), ctx.hz, HOLD_S, f3 + 1)
    if f is None:
        return None
    return f if depth(ctx, "reset")[f] >= c["reset"]["q_held"] - HELD_TOL_M else None


EVENTS = [
    Event("E1", "R hand up", e1, "R wrist >= 5 cm above its start"),
    Event("E2", "R hand at the outlet", e2, "after E1: a right-hand link touches the outlet or a button"),
    Event("E3", "Reset latched", e3, "the latch rises with only right-hand links on the Reset button in the 0.15 s "
                                     "before and the button at its latch depth (re-checked)"),
    Event("E4", "Hand off, button stays in", e4, "after E3: no right-hand contact with the outlet for >= 0.2 s, the "
                                                 "button still in"),
    Event("E5", "R hand home", K.ev(lambda c: K.home_mask(c, "R"), after="E4"),
          "after E4: R wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_presser(ctx):
    p = valid_press(ctx)
    who = p["presser"]
    RH = K.hand("R")
    distal = {RH.distal(f_) for f_ in ("thumb", "index", "middle", "ring", "little")}
    if who in distal:
        s_, what = 1.0, f"a fingertip ({who})"
    elif any(who in RH.fingers[f_] for f_ in RH.fingers):
        s_, what = 0.75, f"a finger, not its tip ({who})"
    else:
        s_, what = 0.4, f"{who}, not a finger"
    return ItemResult(s_, {"presser": who, "t": p["t"]}, f"The Reset button was pressed in at {p['t']:.2f} s with {what}.")


def check_force(ctx):
    c = oc(ctx)["reset"]
    f = ctx.event("E3")
    nw = B.n_frames(0.3, ctx.hz)
    F = ctx.ct.force(K.hand("R").links, c["entity"])[max(0, f - nw):f + nw + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, FORCE_FULL, FORCE_ZERO), {"peak_N": pk},
                      f"Peak right-hand force on the Reset button around the click: {pk:.1f} N (it latches at "
                      f"{c['F_latch']:.0f} N; full credit <= {FORCE_FULL:.0f} N, 0 at {FORCE_ZERO:.0f} N).")


def check_no_test(ctx):
    dt = depth(ctx, "test")
    tr = K.extra(ctx, f"{OUT}_trips")
    trips = int(round(tr[-1])) if tr is not None else 0
    pressed = bool((dt > TEST_TOUCH_M).any())
    ok = not pressed and trips == 0
    return ItemResult(float(ok), {"test_pressed": pressed, "trips": trips},
                      "The Test button was not pressed." if ok else
                      f"The Test button was pressed (max depth {dt.max() * 1e3:.1f} mm; {trips} trip(s)).")


def check_stays(ctx):
    f3 = ctx.event("E3")
    la = K.extra(ctx, f"{OUT}_latched")
    c = oc(ctx)["reset"]
    dp = depth(ctx, "reset")
    on = bool((la[f3:] > 0.5).all())
    f4 = ctx.event("E4")                       # CHOICE 5: "stays in" is judged only after the hand let go
    held = f4 is not None and bool((dp[f4:] >= c["q_held"] - HELD_TOL_M).all())
    s_ = 0.5 * on + 0.5 * held
    return ItemResult(s_, {"latched_to_end": on, "button_in_to_end": held},
                      ("The outlet stays reset to the end" if on else "The outlet tripped again after the reset") +
                      ("; the button stays in after the hand lets go." if held else
                       ("; the hand never let go of the button (E4), so 'stays in' is not shown." if f4 is None else
                        "; the button came back out.")))


def end_powered(ctx, f):
    la = K.extra(ctx, f"{OUT}_powered")
    return la is not None and bool(la[f] > 0.5)


def end_button_in(ctx, f):
    return bool(depth(ctx, "reset")[f] >= oc(ctx)["reset"]["q_held"] - HELD_TOL_M)


def end_hands_off(ctx, f):
    c = oc(ctx)
    return not bool(K.touching(ctx, K.body_links(ctx), [OUT, c["reset"]["entity"], c["test"]["entity"]])[f])


def end_no_trip(ctx, f):
    tr = K.extra(ctx, f"{OUT}_trips")
    return tr is None or int(round(tr[f])) == 0


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<=", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 3, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "L hand", "\"The left hand stays on the lap\"", 4, K.check_idle_hand("L"),
         gate=K.gate_event("E2", "hand at the outlet"), gate_label="E2"),
    Item("M4", "motion", "Body", "A person-like time", 4, K.check_time_band(("onset", "R", "E2"), "E5", TIME_FULL,
                                                                            TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The hand \"reaches to the outlet\"", 3, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 4,
         K.check_plausibility([OUT], furniture=["chair", "wall"], reach=("R", ("onset", "E2"), "E2")),
         multiplier="progress"),
    Item("M7", "motion", "R hand", "The hand \"returns to its original position on the lap\"", 2, K.check_home("R"),
         gate=K.gate_event("E4", "hand off the button"), gate_label="E4"),
    # ---- Contact (30)
    Item("C1", "contact", "R fingertip", "Pressed \"with the tip of a finger (or the thumb)\"", 8, check_presser,
         gate=K.gate_event("E3", "reset latched"), gate_label="E3"),
    Item("C2", "contact", "R hand", "Pressed \"firmly\", not struck", 7, check_force,
         gate=K.gate_event("E3", "reset latched"), gate_label="E3"),
    Item("C3", "contact", "R hand", "\"They do not press the Test button\"", 6, check_no_test,
         gate=K.gate_event("E2", "hand at the outlet"), gate_label="E2"),
    Item("C4", "contact", "All links", "Only the right hand touches the outlet; nothing else is touched", 5,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C5", "contact", "R hand", "\"The hand comes off the button\" and the button stays in", 4,
         K.check_event("E4", "The hand came off at {t} with the button still in.",
                       "The hand did not come off the button with it staying in (E4 not detected).")),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Outlet", "**The Reset button is pressed in until it clicks** (the success criterion)", 25,
         K.check_event("E3", "Reset at {t} by the right hand alone.", "The outlet was not reset by a right-hand press "
                       "(E3 not detected).")),
    Item("X2", "manipulation", "Outlet", "\"It stays in\": the outlet stays reset", 12, check_stays,
         gate=K.gate_event("E3", "reset latched"), gate_label="E3"),
    Item("X3", "manipulation", "Scene", "End state: powered, the button in, not re-tripped, hands off", 8,
         K.check_end_state({"powered": end_powered, "button in": end_button_in, "not re-tripped": end_no_trip,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E3", "reset latched"), gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="reset_gfci", title="Reset a tripped GFCI outlet", items=list(ITEMS), events=list(EVENTS))
