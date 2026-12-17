"""liquid_medicine rubric: tasks/liquid_medicine/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K) and refill_soap's door / thread / pour signals.

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. Every mechanism state is re-checked from poses: the door angle from the logged handle frame (extra/cabinet_q only
     cross-checks), the cap's turn as its yaw relative to the bottle counted only while it touches the bottle, its height
     along the bottle axis, "seated" as drink_water's E14.
  2. The push of "push and turn": over the cap's turning frames the outer shell is depressed past the lug gap
     (extra/cap_push) AND the hands' NET force on the cap along the bottle axis is >= 80 % of the spring force at
     engagement (re-derived from the contact records: AUTHORING 14 hole 2). A log without both is not a push-and-turn.
  3. The dose = particles (that started in the bottle) inside the dosing cup's interior at the last frame x v_p; full
     credit within +-10 % of the 10 mL line, none beyond +-40 %. The pour is gated on the action: the bottle held by a
     hand and tilted >= 45 deg in the 0.5 s before the first arrivals.
  Either hand for every step (AUTHORING 14.1: the ADL names no hand).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric import strokes as ST
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
CAB, BOT, CAP, CUP = "cabinet", "bottle", "cap", "dosing_cup"
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
DOOR_OPEN = 45 * DEG          # chosen (as refill_soap): wide enough to take the bottle out
DOOR_SHUT = 1.5 * DEG         # derived (as refill_soap: the catch's rated gap 0.4 deg + a chosen margin)
DOOR_XCHECK = 3 * DEG         # chosen (as refill_soap): pose-derived and logged door angles agree within 3 deg
HAND_BEFORE_S = 1.0           # chosen (as refill_soap): a door crossing counts with a body link on the door in the 1 s before
CARRY_IN_S = 0.3              # chosen: a body link on the bottle within 0.3 s before it enters the cabinet (hole 7: a
                              # bottle set into a cabinet is held while it crosses the front; refill_soap's 1 s let a
                              # bottle released 0.8 s before the entry count)
OFF_M = 0.005                 # as drink_water (E6): the cap is off at >= 5 mm above h_free, not touching the bottle
UNSCREW_FRAC = 0.8            # chosen (as refill_soap): >= 80 % of the thread's turn counter-clockwise before it is off
SCREW_FRAC = 0.9              # as drink_water's re-screw rule: >= 90 % of the turn from h_free to the seat, clockwise
SEAT_TOL_M, SEAT_TOL_FRAC = 0.0015, 0.10   # as drink_water's re-screw rule
SEAT_AXIS = 5 * DEG           # as drink_water (E14)
SEAT_LATERAL_M = 0.0015       # as drink_water's coaxial-seat rule
TURN_HAND_FRAC = 0.5          # chosen (as refill_soap): a hand on the cap on >= 50 % of its turning frames
PUSH_FRAC = 0.5               # chosen: the push evidence on >= 50 % of the turning frames
PUSH_DEPTH_FRAC = 0.8         # chosen: shell depressed >= 80 % of the lug gap (logged at 60 Hz: margin for sampling)
PUSH_FORCE_FRAC = 0.8         # chosen: NET axial hand force >= 80 % of the spring force at engagement (contact noise)
POUR_TILT = 45 * DEG          # chosen (as refill_soap): a pour = the bottle tilted >= 45 deg by a hand
POUR_START = 3                # chosen: >= 3 particles (~0.8 mL) in the cup start the pour
POUR_END_S = 1.0              # as drink_water E10: the cup count steady over 1 s ...
POUR_END_N = 1                # ... chosen: changes by < 1 particle
UPRIGHT_DEG = 15.0            # chosen (as refill_soap): "upright" = within 15 deg of vertical
DOSE_FULL, DOSE_ZERO = 0.10, 0.40   # chosen: +-10 % of the line full credit (1 particle = 2.8 % of 10 mL: >= 3 either
                                    # side), 0 at +-40 % (a clearly wrong dose; dosing-cup errors > 20 % are counted as
                                    # dosing errors in parent studies, Yin et al. 2010, U)
SPILL_FULL, SPILL_ZERO = 0.05, 0.25 # chosen (as refill_soap): spilled share of what left the bottle
CARRY_TILT_FULL, CARRY_TILT_ZERO = 20.0, 45.0   # chosen (as refill_soap): the bottle carried upright
TIME_FULL, TIME_ZERO = 60.0, 120.0  # estimate: a person ~35-40 s (no timed source; source/rubric.md M3) / chosen 2x
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)  # derived full band 4.5-6.2 (the grip-load v2, AUTHORING 7.4) / chosen 0-points
SETDOWN_FULL, SETDOWN_ZERO = 10.0, 30.0   # chosen (as refill_soap): peak bottle-support force at its return
SETDOWN_WIN_S = 0.3           # chosen (the kit's check_force_cap window): before the landing / after the let-go (source/rubric.md section 9)
TILT_RATE_FULL, TILT_RATE_ZERO = 120.0, 360.0   # chosen (as refill_soap): a slow tilt into a small cup
PUSH_N_FULL, PUSH_N_ZERO = 30.0, 60.0     # chosen: peak NET axial push on the cap (full <= 2.6x the 11.3 N full-stroke
                                          # spring force; 0 at the ~50-60 N index-finger push maximum, V-cit)
STEADY_FRAC = 0.7             # chosen (as refill_soap): the other hand on the bottle >= 70 % of the turning frames

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [CAB, f"{CAB}_door", f"{CAB}_mount", BOT, CAP, CUP, "medicine", "table:top"],
           "forearms": [CAB, f"{CAB}_door", "table:top"]}


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        self.cab = o[CAB]
        self.mount = self.cab["mount"]["entity"]
        self.door = self.cab["moving"]["entity"]
        bw = self.cab["mount"]["box_world"]
        self.box_c, self.box_h = np.asarray(bw["centre"], float), np.asarray(bw["half"], float)
        self.box_q = np.asarray(bw["quat"], float)
        part = C.get("particles") or {}
        self.v_p = float(part.get("v_p", 2.8e-7))
        c = o[CAP]
        self.h_seat, self.h_free = float(c["h_seat"]), float(c["h_free"])
        self.phi_eng = float(c["phi_eng"])
        self.tol = min(SEAT_TOL_M, SEAT_TOL_FRAC * (self.h_free - self.h_seat))
        cr = c.get("cr", {})
        self.lug_gap = float(cr.get("lug_gap", 0.001))
        self.engage_N = float(cr.get("engage_N", 9.3))
        self.line_ml = float(o[CUP].get("line_ml", 10.0))
        self.line_n = self.line_ml * 1e-6 / self.v_p


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    return [l for s in sides for l in K.hand(s).links]


# ---- door ---------------------------------------------------------------------------------------------------------------
def door_angle(ctx):
    def build():
        _, q = K.obj_pose(ctx, CAB)
        return np.abs(S.relative_yaw(np.broadcast_to(q[0], q.shape), q))
    return ctx.memo("door_angle", build)


def door_xcheck(ctx):
    q = K.extra(ctx, f"{CAB}_q")
    if q is None:
        return np.ones(ctx.T, bool)
    return np.abs(np.abs(q) - door_angle(ctx)) <= DOOR_XCHECK


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


def body_on_door(ctx):
    s = sc(ctx)
    return ctx.memo("body_on_door", lambda: recent(K.touching(ctx, K.body_links(ctx), [CAB, s.door]),
                                                    B.n_frames(HAND_BEFORE_S, ctx.hz)))


def e1(ctx):
    return B.first_true(K.touching(ctx, hands(), [CAB, sc(ctx).door]))


def e2(ctx):
    return B.first_true((door_angle(ctx) >= DOOR_OPEN) & door_xcheck(ctx) & body_on_door(ctx))


# ---- objects in / out of the cabinet ------------------------------------------------------------------------------------
def in_cabinet(ctx, obj):
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, obj)
        loc = S.qinvrot(np.broadcast_to(s.box_q, (len(p), 4)), p - s.box_c)
        return np.all(np.abs(loc) <= s.box_h + 1e-3, axis=-1)
    return ctx.memo(("in_cab", obj), build)


def body_on(ctx, obj):
    return ctx.memo(("body_on", obj), lambda: K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, obj)))


def taken_out(ctx, obj):
    """The first exit from the carcass after E2, if a body link touches the object within 0.2 s (any hand shape:
    AUTHORING 14 hole 5)."""
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    ex = B.first_true(~in_cabinet(ctx, obj), f2)
    if ex is None:
        return None
    n = B.n_frames(HOLD_S, ctx.hz)
    return ex if body_on(ctx, obj)[max(0, ex - n):min(ctx.T, ex + n + 1)].any() else None


def e3(ctx):
    return taken_out(ctx, BOT)


def e4(ctx):
    return taken_out(ctx, CUP)


# ---- the cap ------------------------------------------------------------------------------------------------------------
def cap_on(ctx):
    return ctx.memo("cap_on", lambda: K.touching(ctx, CAP, BOT, threshold=K.OBJ_TOUCH_N))


def cap_rel(ctx):
    def build():
        pb, qb = K.obj_pose(ctx, BOT)
        pc, _ = K.obj_pose(ctx, CAP)
        return S.qinvrot(qb, pc - pb)
    return ctx.memo("cap_rel", build)


def cap_dphi(ctx):
    """Per-frame yaw increments of the cap relative to the bottle while touching it (+ = counter-clockwise from above)."""
    def build():
        _, qb = K.obj_pose(ctx, BOT)
        _, qc = K.obj_pose(ctx, CAP)
        return ST.gated_increments(S.relative_yaw(qb, qc), cap_on(ctx))
    return ctx.memo("cap_dphi", build)


def turning(ctx, sign):
    return sign * cap_dphi(ctx) > 0.05 * DEG


def hand_on_cap(ctx):
    return ctx.memo("hand_on_cap", lambda: K.touching(ctx, hands(), CAP))


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) NET force the links exert on `ents` (sum of force x normal into ents; AUTHORING 14 hole 2)."""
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


def axial_push(ctx):
    """(T,) the hands' NET force on the cap along the bottle's axis, + = pushing the cap down onto the bottle."""
    def build():
        F = net_force(ctx, K.obj_entities(ctx, CAP), hands())
        _, qb = K.obj_pose(ctx, BOT)
        ax = S.qrot(qb, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))
        return -np.sum(F * ax, axis=1)
    return ctx.memo("axial_push", build)


def pushed(ctx):
    """Judgment call 2: the shell depressed past the lug gap (logged) AND the hands' NET axial push >= 80 % of the
    spring force at engagement (re-derived)."""
    def build():
        s = sc(ctx)
        dep = K.extra(ctx, f"{CAP}_push")
        dep_ok = np.zeros(ctx.T, bool) if dep is None else dep >= PUSH_DEPTH_FRAC * s.lug_gap
        return dep_ok & (axial_push(ctx) >= PUSH_FORCE_FRAC * s.engage_N)
    return ctx.memo("pushed", build)


def turn_evidence(ctx, a, b, sign):
    tm = turning(ctx, sign)[a:b + 1]
    if not tm.any():
        return 0.0, 0.0
    return float(hand_on_cap(ctx)[a:b + 1][tm].mean()), float(pushed(ctx)[a:b + 1][tm].mean())


def cap_off_frame(ctx):
    ok = ~cap_on(ctx) & (cap_rel(ctx)[:, 2] >= sc(ctx).h_free + OFF_M)
    return B.first_true(ok, 0)


def unscrewed(ctx):
    def build():
        s = sc(ctx)
        f = cap_off_frame(ctx)
        if f is None:
            return None, {"why": "never off its neck"}
        rot = float(cap_dphi(ctx)[:f + 1].sum())          # NET counter-clockwise turn (AUTHORING 14 hole 3)
        hf, pf = turn_evidence(ctx, 0, f, +1)
        ok = rot >= UNSCREW_FRAC * s.phi_eng and hf >= TURN_HAND_FRAC and pf >= PUSH_FRAC
        return (f if ok else None), {"ccw_deg": rot / DEG, "hand_frac": hf, "push_frac": pf, "off_frame": f}
    return ctx.memo("unscrewed", build)


def seated_mask(ctx):
    def build():
        s = sc(ctx)
        rel = cap_rel(ctx)
        _, qb = K.obj_pose(ctx, BOT)
        _, qc = K.obj_pose(ctx, CAP)
        ang = S.axis_angle_between(qc, qb)
        return ((np.abs(rel[:, 2] - s.h_seat) <= s.tol) & (ang <= SEAT_AXIS)
                & (np.hypot(rel[:, 0], rel[:, 1]) <= SEAT_LATERAL_M) & cap_on(ctx))
    return ctx.memo("seated", build)


def screwed(ctx):
    def build():
        s = sc(ctx)
        f_off = cap_off_frame(ctx)
        if f_off is None:
            return None, {"why": "the cap never came off"}
        start = max([e for e in (f_off, ctx.event("E7")) if e is not None])
        f = B.first_true(seated_mask(ctx), start + 1)
        if f is None:
            return None, {"why": "never seated again"}
        rot = float(-cap_dphi(ctx)[start:f + 1].sum())    # NET clockwise turn (AUTHORING 14 hole 3)
        hf, pf = turn_evidence(ctx, start, f, -1)
        need = SCREW_FRAC * s.phi_eng
        ok = rot >= need and hf >= TURN_HAND_FRAC and pf >= PUSH_FRAC
        return (f if ok else None), {"cw_deg": rot / DEG, "need_deg": need / DEG, "hand_frac": hf, "push_frac": pf,
                                     "seated_frame": f}
    return ctx.memo("screwed", build)


def e5(ctx):
    return unscrewed(ctx)[0]


# ---- pour ---------------------------------------------------------------------------------------------------------------
def counts(ctx):
    def build():
        P = ctx.log.arrays.get("particles")
        if P is None or np.size(P) == 0:
            raise KeyError("no particles in the log")
        P = np.asarray(P, np.float64)
        out = {}
        for k, name in (("bot", BOT), ("cup", CUP)):
            prof = Profile(K.obj_const(ctx, name)["interior_profile"])
            p, q = K.obj_pose(ctx, name)
            out[k] = prof.inside(P, p, q, 0.003)
        start = out["bot"][0]
        out["N0"] = int(start.sum())
        out["in_cup"] = (out["cup"] & ~out["bot"] & start[None]).sum(axis=1)   # AUTHORING 14 hole 22: not while still in the bottle
        out["in_bot"] = (out["bot"] & start[None]).sum(axis=1)
        out["outside"] = out["N0"] - out["in_cup"] - out["in_bot"]
        return out
    return ctx.memo("counts", build)


def held(ctx, obj):
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def e6(ctx):
    """After the cap is off its neck (the physical state; its manner is E5's): >= 3 particles in the cup, with a hand
    holding the bottle tilted >= 45 deg in the 0.5 s before."""
    c = counts(ctx)
    f_off = cap_off_frame(ctx)
    if c["N0"] == 0 or f_off is None:
        return None
    act = recent(held(ctx, BOT) & (K.tilt(ctx, BOT) >= POUR_TILT), B.n_frames(0.5, ctx.hz))
    return B.first_true((c["in_cup"] >= POUR_START) & act, f_off)


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    c = counts(ctx)["in_cup"].astype(float)
    n = B.n_frames(POUR_END_S, ctx.hz)
    if len(c) <= n:
        return None
    w = np.lib.stride_tricks.sliding_window_view(c, n + 1)
    ok = np.zeros(len(c), bool)
    ok[:len(w)] = np.abs(w - w[:, :1]).max(axis=1) < POUR_END_N
    return B.first_true(ok & (K.tilt(ctx, BOT) <= 30 * DEG), f6 + 1)


def dose_ml(ctx, f=-1):
    return float(counts(ctx)["in_cup"][f]) * sc(ctx).v_p * 1e6


# ---- recap, return, close -----------------------------------------------------------------------------------------------
def e8(ctx):
    return screwed(ctx)[0]


def returned(ctx):
    s = sc(ctx)
    return (in_cabinet(ctx, BOT) & (K.tilt(ctx, BOT) <= UPRIGHT_DEG * DEG) & K.still(ctx, BOT)
            & K.touching(ctx, K.obj_entities(ctx, BOT), s.mount, threshold=K.OBJ_TOUCH_N)
            & ~K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, BOT) + K.obj_entities(ctx, CAP)))


def e9(ctx):
    """Back in the cabinet, carried in: a body link on the bottle in the 0.3 s before its last entry (hole 7)."""
    ex = ctx.event("E3")
    if ex is None:
        return None
    starts = [e for e in (ex, ctx.event("E7"), ctx.event("E8")) if e is not None]
    f = B.first_held(returned(ctx), ctx.hz, HOLD_S, max(starts) + 1)
    if f is None:
        return None
    outs = np.flatnonzero(~in_cabinet(ctx, BOT)[:f + 1])
    entry = int(outs[-1]) + 1 if outs.size else 0
    n = B.n_frames(CARRY_IN_S, ctx.hz)
    return f if body_on(ctx, BOT)[max(0, entry - n):entry + 1].any() else None


def e10(ctx):
    start = ctx.event("E9") if ctx.event("E9") is not None else ctx.event("E2")
    if start is None:
        return None
    shut = (door_angle(ctx) <= DOOR_SHUT) & door_xcheck(ctx) & body_on_door(ctx)
    return B.first_true(shut, start + 1)


def e11(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E10")))


EVENTS = [
    Event("E1", "Hand on the cabinet door", e1, "a hand link touches the door or its handle"),
    Event("E2", "Door opened", e2, "door angle (from the handle pose) >= 45 deg, matching the fixture's angle, a body "
                                   "link on the door in the 1 s before"),
    Event("E3", "Bottle taken out", e3, "after E2: the bottle's base leaves the carcass with a body link on it (0.2 s)"),
    Event("E4", "Dosing cup taken out", e4, "after E2: the cup leaves the carcass with a body link on it (0.2 s)"),
    Event("E5", "Cap pushed and turned off", e5, "the cap >= 5 mm above h_free and off the neck, after a NET >= 80 % of "
                                                 "the thread turn CCW, a hand on it and the push (shell depressed + NET "
                                                 "axial hand force) on >= 50 % of the turning frames"),
    Event("E6", "Pour start", e6, "after the cap is off: >= 3 particles in the cup, a hand holding the bottle tilted "
                                  ">= 45 deg in the 0.5 s before"),
    Event("E7", "Pour end", e7, "after E6: the cup count steady (< 1 particle) over 1 s and the bottle within 30 deg of "
                                "upright"),
    Event("E8", "Cap pushed and turned back on", e8, "after the cap came off and E7: seated after >= 90 % of the turn "
                                                     "CW, a hand on it and the push on >= 50 % of the turning frames"),
    Event("E9", "Bottle back in the cabinet", e9, "after E3 (and E7, E8 if they happened): inside the carcass on its "
                                                  "floor, upright, still, no hand, for 0.2 s; carried in (a body link "
                                                  "on it in the 0.3 s before it entered)"),
    Event("E10", "Door closed", e10, "after E9 (else E2): door angle <= 1.5 deg with a body link on the door in the 1 s "
                                     "before"),
    Event("E11", "Hands home", e11, "after E10: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_unscrew(ctx):
    f, info = unscrewed(ctx)
    if f is not None:
        return ItemResult(1.0, info, f"The cap came off at {ctx.fmt_t(f)} after {info['ccw_deg']:.0f} deg of "
                                     f"counter-clockwise turn, pushed down on {info['push_frac']:.0%} and touched by a "
                                     f"hand on {info['hand_frac']:.0%} of the turning frames.")
    if info.get("off_frame") is None:
        return ItemResult(0.0, info, "The cap never came off the bottle.")
    return ItemResult(0.0, info, f"The cap came off but not by a push-and-turn: {info['ccw_deg']:.0f} deg CCW (needs "
                                 f"{UNSCREW_FRAC:.0%} of the thread's turn), push on {info['push_frac']:.0%} and a hand "
                                 f"on {info['hand_frac']:.0%} of the turning frames (needs {PUSH_FRAC:.0%} / "
                                 f"{TURN_HAND_FRAC:.0%}).")


def check_screw(ctx):
    f, info = screwed(ctx)
    if f is not None:
        return ItemResult(1.0, info, f"The cap was pushed and screwed back on, seated at {ctx.fmt_t(f)} after "
                                     f"{info['cw_deg']:.0f} deg clockwise (needs {info['need_deg']:.0f}).")
    if "cw_deg" in info:
        return ItemResult(0.0, info, f"The cap was seated but not screwed on by a push-and-turn: {info['cw_deg']:.0f} "
                                     f"deg clockwise (needs {info['need_deg']:.0f}), push on {info['push_frac']:.0%}, "
                                     f"hand on {info['hand_frac']:.0%} of the turning frames.")
    return ItemResult(0.0, info, f"The cap was not put back on after the pour ({info['why']}).")


def check_dose(ctx):
    s = sc(ctx)
    v = dose_ml(ctx)
    err = abs(v - s.line_ml) / s.line_ml
    ok = ctx.event("E6") is not None
    score = float(B.ramp(err, DOSE_FULL, DOSE_ZERO)) if ok else 0.0
    n = int(counts(ctx)["in_cup"][-1])
    return ItemResult(score, {"dose_ml": v, "particles": n, "error": err},
                      f"At the end the dosing cup holds {v:.1f} mL ({n} particles) against the {s.line_ml:.0f} mL line: "
                      f"{err:.0%} off (full credit within {DOSE_FULL:.0%}, none beyond {DOSE_ZERO:.0%})."
                      + ("" if ok else " No valid pour was detected (E6)."))


def check_spill(ctx):
    c = counts(ctx)
    left = c["N0"] - int(c["in_bot"][-1])
    out = int(c["outside"][-1])
    frac = out / left if left else 0.0
    return ItemResult(float(B.ramp(frac, SPILL_FULL, SPILL_ZERO)), {"spilled": out, "left_bottle": left},
                      f"{out} of the {left} medicine particles that left the bottle ended outside the bottle and the cup "
                      f"({frac:.0%}; full credit <= {SPILL_FULL:.0%}, none at {SPILL_ZERO:.0%}).")


def turning_any(ctx):
    return turning(ctx, +1) | turning(ctx, -1)


def check_steady(ctx):
    m = turning_any(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "The cap was never turned on its thread.")
    on_r = (K.touching(ctx, K.hand("R").links, CAP) & m).sum()
    on_l = (K.touching(ctx, K.hand("L").links, CAP) & m).sum()
    other = "L" if on_r >= on_l else "R"
    v = float((m & K.touching(ctx, K.hand(other).links, K.obj_entities(ctx, BOT))).sum() / m.sum())
    return ItemResult(float(min(1.0, v / STEADY_FRAC)), {"steady_frac": v, "steady_hand": other},
                      f"While the cap turned, the other hand ({other}) held the bottle {v:.0%} of the time (full credit "
                      f">= {STEADY_FRAC:.0%}).")


def check_push_force(ctx):
    m = turning_any(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "The cap was never turned on its thread.")
    pk = float(axial_push(ctx)[m].max())
    return ItemResult(float(B.ramp(pk, PUSH_N_FULL, PUSH_N_ZERO)), {"peak_push_N": pk},
                      f"Peak NET push on the cap while turning it: {pk:.1f} N (full credit <= {PUSH_N_FULL:.0f} N, 0 at "
                      f"{PUSH_N_ZERO:.0f} N; the cap engages at {sc(ctx).engage_N:.1f} N).")


def carry_segments(ctx):
    s = sc(ctx)
    ents = K.obj_entities(ctx, BOT)
    on_tab = K.touching(ctx, ents, "table", threshold=K.OBJ_TOUCH_N)
    on_cab = K.touching(ctx, ents, [s.mount, s.door], threshold=K.OBJ_TOUCH_N)
    segs = []
    f2, f3 = ctx.event("E2"), ctx.event("E3")
    if f3 is not None:
        a = B.first_true(~on_cab, f2 or 0)
        b = B.first_true(on_tab, a) if a is not None else None
        if a is not None:
            segs.append((a, b if b is not None else ctx.T))
    f9 = ctx.event("E9")
    if f9 is not None:
        tab = np.flatnonzero(on_tab[:f9])
        if tab.size:
            a = int(tab[-1]) + 1
            cab = np.flatnonzero(on_cab[a:f9 + 1])
            b = a + int(cab[0]) if cab.size else f9
            if b > a:
                segs.append((a, b))
    return segs


def check_carry_tilt(ctx):
    segs = carry_segments(ctx)
    if not segs:
        return ItemResult(0.0, {}, "No carry of the bottle out of or into the cabinet was found.")
    til = K.tilt(ctx, BOT)
    t = float(np.degrees(max(til[a:b].max() for a, b in segs)))
    return ItemResult(B.ramp(t, CARRY_TILT_FULL, CARRY_TILT_ZERO), {"max_tilt_deg": t, "segments": segs},
                      f"Carried out of / into the cabinet, the bottle tilted at most {t:.0f} deg (full credit <= "
                      f"{CARRY_TILT_FULL:.0f}, 0 at {CARRY_TILT_ZERO:.0f}).")


def check_tilt_rate(ctx):
    f6 = ctx.event("E6")
    lo = max(0, f6 - B.n_frames(3.0, ctx.hz))
    hi = min(ctx.T, f6 + B.n_frames(1.0, ctx.hz) + 1)
    til = K.tilt(ctx, BOT)[lo:hi]
    if len(til) < 3:
        return ItemResult(0.0, {}, "Too short a pour window.")
    k = max(1, B.n_frames(0.1, ctx.hz))
    pk = float(np.degrees((np.abs(til[k:] - til[:-k]) * ctx.hz / k).max()))
    return ItemResult(B.ramp(pk, TILT_RATE_FULL, TILT_RATE_ZERO), {"peak_tilt_rate_deg_s": pk},
                      f"Peak tilt rate of the bottle into the pour {pk:.0f} deg/s (full credit <= {TILT_RATE_FULL:.0f}, "
                      f"0 at {TILT_RATE_ZERO:.0f}: tilted slowly).")


def bottle_mass(ctx):
    c = K.obj_const(ctx, BOT)
    part = ctx.C.get("particles") or {}
    return float(c.get("mass", 0.03)) + float(part.get("mass_each", 0.0)) * int(part.get("N", 0))


def pour_holder(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return "R"
    return "R" if K.grasped_by(ctx, "R", BOT).holds[f6] or not K.grasped_by(ctx, "L", BOT).holds[f6] else "L"


def check_grip(ctx):
    return K.check_grip_band(pour_holder(ctx), BOT, GRIP_BAND, mass=bottle_mass(ctx))(ctx)


def check_setdown(ctx):
    """AUTHORING 14 hole 21: the peak bottle-cabinet force from 0.3 s before the landing (the first
    frame of the bottle-mount contact run that ends at E9, not before the last of E3 / E7 / E8) to 0.3 s after E9. E9
    is the first frame of the 0.2 s hands-off window, so a window around E9 alone misses a slam at the landing followed
    by the usual hold before letting go. A run reaching back to that bound (no landing after it) keeps the old window."""
    f9 = ctx.event("E9")
    lo = max(e for e in (ctx.event("E3"), ctx.event("E7"), ctx.event("E8"), 0) if e is not None)
    on = K.touching(ctx, K.obj_entities(ctx, BOT), f"{CAB}_mount", threshold=K.OBJ_TOUCH_N)
    a = f9
    while a > lo + 1 and on[a - 1]:
        a -= 1
    if a <= lo + 1:
        a = f9
    nw = B.n_frames(SETDOWN_WIN_S, ctx.hz)
    F = K.force(ctx, BOT, f"{CAB}_mount")[max(0, a - nw):f9 + nw + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, SETDOWN_FULL, SETDOWN_ZERO), {"peak_N": pk, "landing_frame": int(a)},
                      f"Peak bottle-cabinet force from the landing ({ctx.fmt_t(a)}) to {SETDOWN_WIN_S:.1f} s after the "
                      f"let-go ({ctx.fmt_t(f9)}): {pk:.1f} N (full credit <= {SETDOWN_FULL:g} N, 0 at "
                      f"{SETDOWN_ZERO:g} N).")


def bottle_grasp(ctx):
    return held(ctx, BOT)


def first_onset(ctx):
    """The earlier wrist movement onset (either hand) before E1 (either hand may start: AUTHORING 14.1)."""
    fs = [K.onset(ctx, sd, 0, ctx.event("E1")) for sd in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def end_door_shut(ctx, f):
    return bool(door_angle(ctx)[f] <= DOOR_SHUT)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E2", "<", "E3"), ("E2", "<", "E4"), ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8"),
                        ("E8", "<", "E9"), ("E9", "<", "E10"), ("E10", "<", "E11")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 4, K.check_time_band(first_onset, "E11", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([BOT, CAP, CUP], furniture=["table", "chair", f"{CAB}_mount"],
                              reach=("R", ("onset", "E1"), "E1")), multiplier="progress"),
    Item("M5", "motion", "Bottle", "The bottle is carried upright (outside the pour)", 3, check_carry_tilt,
         gate=K.gate_event("E3", "bottle taken out"), gate_label="E3"),
    Item("M6", "motion", "Wrist", "The bottle is tilted slowly to pour", 3,
         check_tilt_rate, gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("M7", "motion", "Both hands", "Both hands return to the lap", 3,
         K.check_home("R"), gate=K.gate_event("E10", "door closed"), gate_label="E10"),
    # ---- Contact (30)
    Item("C1", "contact", "Either hand", "A hand holds the bottle in a grasp through the pour", 6,
         K.check_predicate(bottle_grasp, "E6", "E7", at="E6", what="the bottle grasp"),
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("C2", "contact", "Other hand", "The other hand steadies the bottle while the cap turns", 5, check_steady),
    Item("C3", "contact", "Cap hand", "A person-like push on the cap", 4, check_push_force,
         gate=K.gate_event("E5", "cap off"), gate_label="E5"),
    Item("C4", "contact", "All links", "Only the hands (and forearms on the door) touch the cabinet, bottle, cap and cup; "
                                       "nothing else is touched", 6, K.check_allowed_contacts(ALLOWED),
         multiplier="progress"),
    Item("C5", "contact", "Pouring hand", "A person-like grip on the bottle while pouring", 5, check_grip,
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("C6", "contact", "Bottle", "The bottle is put back gently", 4,
         check_setdown, gate=K.gate_event("E9", "bottle returned"), gate_label="E9"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Door", "The cabinet door is opened", 2,
         K.check_event("E2", "Opened at {t}.", "The door was not opened to 45 deg by the body (E2 not detected).")),
    Item("X2", "manipulation", "Bottle", "The bottle is taken out of the cabinet", 3,
         K.check_event("E3", "Taken out at {t}.", "The bottle was not taken out by the body (E3 not detected).")),
    Item("X3", "manipulation", "Dosing cup", "The dosing cup is taken out of the cabinet", 2,
         K.check_event("E4", "Taken out at {t}.", "The dosing cup was not taken out by the body (E4 not detected).")),
    Item("X4", "manipulation", "Cap", "The child-resistant cap is pushed and turned off", 5, check_unscrew),
    Item("X5", "manipulation", "Dosing cup", "**The cup is filled to the marked line** (the success criterion)", 16,
         check_dose),
    Item("X6", "manipulation", "Cap", "The bottle is recapped (pushed and turned on)", 6, check_screw,
         gate=K.gate_event("E5", "cap pushed and turned off"), gate_label="E5"),
    Item("X7", "manipulation", "Bottle", "The bottle is back in the cabinet, upright", 5,
         K.check_event("E9", "Back in the cabinet at {t}.", "The bottle was not put back upright (E9 not detected).")),
    Item("X8", "manipulation", "Door", "The door ends closed", 3,
         K.check_end_state({"door shut": end_door_shut}), gate=K.gate_event("E10", "door closed"), gate_label="E10"),
    Item("X9", "manipulation", "Medicine", "Little medicine is spilled", 3, check_spill,
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="liquid_medicine", title="Pour liquid medicine into a dosing cup", items=list(ITEMS),
                  events=list(EVENTS))
