"""replace_tp_roll rubric v6 (2026-12-06; v1-v5: spring spindle), built on
hoigenbench.taskkit.rubric (K). Seated (triage: relocation). The holder is an UPRIGHT single post (no spindle).

100 = Motion 25 + Contact 30 + Manipulation 45. Success ("New roll mounted; empty tube removed") is X2 + X3 + X4.
Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand, or both.
  2. "Take the empty tube off" = the post no longer passes through the core's hole, held 0.5 s, the body having
     touched the core.
  3. "Put the new roll on" = the post through the roll's hole (axes within 30 deg, the post's axis within the hole's
     inner radius, the roll's bottom below the post's top) and the roll resting on the flange (its bottom within 10 mm),
     old core off, held 0.5 s, the body having touched the roll since E1.
  4. "Leave it mounted" = no body link on the roll or the holder for 0.5 s, still mounted.
  v5's "over the top" item is gone: on an upright post the paper feeds off the roll's side either way.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

HOLDER, CORE, ROLL, TABLE = "holder", "holder_tube", "roll", "table"
MOVABLE = (CORE, ROLL)

# ---- thresholds (source/rubric.md section 5; v6) -------------------------------------------------------------------
ON_DEG = 30.0                 # chosen: the core / roll on the post: axes within 30 deg
ON_SLACK_M = 0.001            # chosen: radial slack on the core's inner radius (60 Hz pose noise)
REST_M = 0.010                # chosen: the roll rests on the flange: its bottom within 10 mm of the flange top
HOLD_S = 0.5                  # chosen: a state held for >= 0.5 s
OFF_S = 0.5                   # chosen: hands off for 0.5 s (end of the task)
TIME_FULL, TIME_ZERO = 40.0, 80.0      # chosen (v1-v5): ~15 s estimated; full at ~2.7x, 0 at ~5.3x
CORE_FULL, CORE_ZERO = 10.0, 30.0      # chosen (v6): peak NET body force on the empty core (a 6 g tube lifts off with < 1 N)
CRUSH_FULL, CRUSH_ZERO = 15.0, 40.0    # chosen: peak SUMMED hand force on the roll (~12.7 x its 1.18 N weight at full)
STRIKE_FULL, STRIKE_ZERO = 10.0, 30.0  # chosen: peak body force on the holder (knocking it)
PATH_FULL, PATH_ZERO = K.PATH_FULL, K.PATH_ZERO   # chosen (as tv_remote M6 / the kit)


# ---- signals --------------------------------------------------------------------------------------------------------
def hc(ctx) -> dict:
    return K.obj_const(ctx, HOLDER)


def _axis_z(ctx, obj):
    _, q = K.obj_pose(ctx, obj)
    return S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], (len(q), 3)))


def on_mask(ctx, obj: str) -> np.ndarray:
    """(T,) the upright post passes through obj's hole (judgment calls 2-3): a point of the post's axis (5 mm over the
    flange, mid, 2 mm under the top) lies inside the hole's cylinder (axially within the length, radially within the
    inner radius + slack). Holds for a tilted core leaning on the post too."""
    def build():
        p, q = K.obj_pose(ctx, obj)
        z = _axis_z(ctx, obj)
        C, oc = hc(ctx), K.obj_const(ctx, obj)
        b = np.asarray(C["post_base_world"], float)
        plen = float(C["post_len"])
        L, ri = float(oc["length"]), float(oc["id"]) / 2
        aligned = np.abs(z[:, 2]) >= np.cos(np.radians(ON_DEG))
        inside = np.zeros(len(p), bool)
        for h in (0.005, plen / 2, plen - 0.002):
            d = b + np.array([0.0, 0.0, h]) - p
            ax = np.sum(d * z, axis=1)
            rad = np.linalg.norm(d - ax[:, None] * z, axis=1)
            inside |= (np.abs(ax) <= L / 2) & (rad <= ri + ON_SLACK_M)
        return inside        # v6: no axis test (a core leaning 30 deg on the 60 mm post is still on it)
    return ctx.memo(("on", obj), build)


def mounted_mask(ctx) -> np.ndarray:
    def build():
        p, _ = K.obj_pose(ctx, ROLL)
        z = _axis_z(ctx, ROLL)
        bot = p[:, 2] - float(K.obj_const(ctx, ROLL)["length"]) / 2 * np.abs(z[:, 2])
        rest = np.abs(bot - float(hc(ctx)["post_base_world"][2])) <= REST_M
        return on_mask(ctx, ROLL) & rest & ~on_mask(ctx, CORE)
    return ctx.memo("mounted", build)


def body_on(ctx, ents) -> np.ndarray:
    return ctx.memo(("body_on", tuple(ents)), lambda: K.touching(ctx, K.body_links(ctx), list(ents)))


def e_core_off(ctx):
    off = ~on_mask(ctx, CORE)
    held = B.held_for(off, ctx.hz, HOLD_S)
    on = body_on(ctx, [CORE])
    for f in np.flatnonzero(held):
        if on[:f + 1].any():
            return int(f)
    return None


def e_roll_on(ctx):
    f1 = ctx.event("E1")
    if f1 is None:
        return None
    held = B.held_for(mounted_mask(ctx), ctx.hz, HOLD_S)
    on = body_on(ctx, [ROLL])
    for f in np.flatnonzero(held[f1:]) + f1:
        if on[f1:f + 1].any():
            return int(f)
    return None


def e_off(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    return B.first_held(~body_on(ctx, [ROLL, HOLDER]) & mounted_mask(ctx), ctx.hz, OFF_S, f2 + 1)


EVENTS = [
    Event("E1", "Old tube off", e_core_off, "the post out of the core's hole for 0.5 s, a body link having touched the core"),
    Event("E2", "New roll on", e_roll_on, "after E1: the post through the new roll's hole, the roll resting on the flange "
                                          "(core off) for 0.5 s, a body link on the roll since E1"),
    Event("E3", "Hands off", e_off, "after E2: no body link on the roll or the holder for 0.5 s, still mounted"),
    Event("E4", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E3"),
          "after E3: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def first_touch(ctx):
    def build():
        out = []
        for side in ("R", "L"):
            idx = np.flatnonzero(K.touching(ctx, K.hand(side).links, list(MOVABLE)))
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_touch", build)


def check_time(ctx):
    f1, fe = ctx.event("E1"), ctx.event("E4")
    ons = [o for o in (K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")) if o is not None]
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E4 was not detected." if fe is None else "no onset."))
    dur = float(ctx.t[fe] - ctx.t[min(ons)])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (first wrist onset to E4; full credit <= {TIME_FULL:.0f} s, 0 "
                      f"at {TIME_ZERO:.0f} s).")


def check_plausible(ctx):
    f, side = first_touch(ctx)
    return K.check_plausibility([], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    f, side = first_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the tube or roll detected.")
    rho = S.straightness(K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1])
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"The first reach: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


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


def check_core_force(ctx):
    if ctx.event("E1") is None:
        return ItemResult(0.0, {}, "The empty tube was not taken off (E1).")
    Fm = float(np.linalg.norm(net_force(ctx, [CORE], K.body_links(ctx)), axis=1).max())
    return ItemResult(B.ramp(Fm, CORE_FULL, CORE_ZERO), {"peak_net_N": Fm},
                      f"Peak net body force on the empty tube: {Fm:.1f} N (full credit <= {CORE_FULL:.0f} N, 0 at "
                      f"{CORE_ZERO:.0f} N).")


def check_crush(ctx):
    if ctx.event("E2") is None:
        return ItemResult(0.0, {}, "The new roll was not put on the post (E2).")
    hands = K.hand("R").links + K.hand("L").links
    Fm = float(K.force(ctx, hands, [ROLL]).max())
    return ItemResult(B.ramp(Fm, CRUSH_FULL, CRUSH_ZERO), {"peak_sum_N": Fm},
                      f"Peak summed hand force on the roll: {Fm:.1f} N (full credit <= {CRUSH_FULL:.0f} N, 0 at "
                      f"{CRUSH_ZERO:.0f} N).")


def check_strike(ctx):
    if ctx.event("E1") is None:
        return ItemResult(0.0, {}, "The empty tube was not taken off (E1).")
    Fm = float(K.force(ctx, K.body_links(ctx), [HOLDER]).max())
    return ItemResult(B.ramp(Fm, STRIKE_FULL, STRIKE_ZERO), {"peak_N": Fm},
                      f"Peak body force on the holder: {Fm:.1f} N (full credit <= {STRIKE_FULL:.0f} N, 0 at "
                      f"{STRIKE_ZERO:.0f} N).")


def check_floor(ctx):
    """C2: nothing on the floor: the roll on the floor = 0; only the empty core on the floor = half."""
    if ctx.event("E1") is None:
        return ItemResult(0.0, {}, "The empty tube was not taken off (E1).")
    fl = lambda o: bool(K.touching(ctx, [o], ["floor"]).any())          # noqa: E731
    big, core = fl(ROLL), fl(CORE)
    sc = 0.0 if big else (0.5 if core else 1.0)
    return ItemResult(sc, {"roll_or_spindle": big, "core": core},
                      "Nothing fell to the floor." if sc == 1 else ("The empty core fell to the floor (half)." if sc
                                                                     else "The roll fell to the floor."))


def end_mounted(ctx, f):
    return bool(mounted_mask(ctx)[f])


def end_core_off(ctx, f):
    return not bool(on_mask(ctx, CORE)[f])


def end_hands_off(ctx, f):
    return not bool(body_on(ctx, [ROLL, HOLDER])[f])


def allowed(ctx) -> dict:
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [HOLDER, CORE, ROLL, TABLE]
    return a


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 3, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 7, check_plausible, multiplier="progress"),
    Item("M5", "motion", "Both hands", "Both hands return to rest", 3, check_homes,
         gate=K.gate_event("E3", "hands off"), gate_label="E3"),
    Item("M6", "motion", "First hand", "The hand reaches toward the holder directly", 3, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "All links", "Only the hands touch the holder, tube and roll", 6,
         lambda c: K.check_allowed_contacts(allowed(c))(c), multiplier="progress"),
    Item("C2", "contact", "Scene", "Nothing falls to the floor (the empty tube: half)", 6, check_floor),
    Item("C3", "contact", "Old tube", "The empty tube is lifted off with person-like force", 6, check_core_force),
    Item("C4", "contact", "Roll", "The new roll is not crushed", 6, check_crush),
    Item("C5", "contact", "Holder", "The holder is not knocked", 6, check_strike),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Old tube", "\"Take the empty tube off the holder\"", 10,
         K.check_event("E1", "Old tube off at {t}.", "The empty tube was not taken off (E1).")),
    Item("X2", "manipulation", "New roll", "\"Put the new roll on\"", 12,
         K.check_event("E2", "New roll on at {t}.", "The new roll was not put on the post (E2).")),
    Item("X3", "manipulation", "New roll", "\"Leave it mounted\" (let go)", 10,
         K.check_event("E3", "Hands off at {t}.", "The hands did not let go of a mounted roll (E3).")),
    Item("X4", "manipulation", "Scene", "End state: new roll mounted, empty tube removed, hands off", 13,
         K.check_end_state({"roll mounted": end_mounted, "tube off": end_core_off, "hands off": end_hands_off}),
         gate=K.gate_event("E3", "hands off"), gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="replace_tp_roll", title="Replace the toilet paper roll", items=list(ITEMS), events=list(EVENTS))
