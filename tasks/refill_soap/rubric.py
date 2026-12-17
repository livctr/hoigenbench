"""refill_soap rubric (DRAFT): tasks/refill_soap/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K) and drink_water's thread signals.

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. Every mechanism state is re-checked from poses: the door angle from the logged handle frame (the fixture's
     extra/cabinet_q only cross-checks), each closure's turn as its yaw relative to its bottle counted only while it
     touches the bottle (drink_water CHOICE 2), its height along the bottle axis, "seated" as drink_water's E14
     (height within min(1.5 mm, 10 % of the thread travel), coaxial within 5 deg, on the axis within 1.5 mm).
  2. "Unscrewed" needs >= 80 % of the thread's turn counter-clockwise with a hand on the closure; "screwed back on"
     needs >= 90 % of the turn from h_free to the seat clockwise (drink_water CHOICE 3), with a hand on the closure.
  3. "Poured" counts particles that started in the refill and are inside the dispenser, while a hand holds the refill
     tilted >= 45 deg (the pour gated on the action, AUTHORING 7.2).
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
CAB, DISP, PUMP, REF, RCAP = "cabinet", "dispenser", "pump", "refill", "refill_cap"

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
DOOR_OPEN = 45 * DEG          # chosen: "opened" = the door at >= 45 deg (wide enough to take the 68 mm refill out)
DOOR_SHUT = 1.5 * DEG         # derived: the catch's 2 mm rated gap at the 0.28 m catch radius is 0.4 deg (fixtures.py
                              # hafele_catch); 1.5 deg = a door the catch has pulled in (chosen margin)
DOOR_XCHECK = 3 * DEG         # chosen: the pose-derived door angle and the fixture's logged angle agree within 3 deg
HAND_BEFORE_S = 1.0           # chosen: a door crossing counts when a hand touched the door in the 1 s before
OFF_M = 0.005                 # as drink_water (E6): a closure is off at >= 5 mm above h_free, not touching the bottle
UNSCREW_FRAC = 0.8            # chosen: >= 80 % of the thread's engaged turn counter-clockwise before the closure is off
SCREW_FRAC = 0.9              # as drink_water CHOICE 3: >= 90 % of the turn from h_free to the seat, clockwise
SEAT_TOL_M, SEAT_TOL_FRAC = 0.0015, 0.10   # as drink_water CHOICE 3
SEAT_AXIS = 5 * DEG           # as drink_water (E14)
SEAT_LATERAL_M = 0.0015       # as drink_water CHOICE 12
TURN_HAND_FRAC = 0.5          # chosen: a hand touches the closure on >= 50 % of the frames it turns
POUR_TILT = 45 * DEG          # chosen: a pour = the refill tilted >= 45 deg (the rig's flow starts past ~95 deg)
POUR_START = 0.01             # chosen: >= 1 % of the refill's particles inside the dispenser
POUR_END_S = 1.0              # as drink_water E10: the dispenser count changes < 0.5 % of N over 1 s ...
POUR_END_FRAC = 0.005         # ... chosen 0.5 % (drink_water 0.1 %: a cup; the narrow mouth drips longer)
UPRIGHT_DEG = 15.0            # chosen: "upright" = within 15 deg of vertical
FULL_FRAC, ZERO_FRAC = 0.75, 0.25   # chosen: "nearly full" = >= 75 % of the dispenser's interior volume (full credit)
SPILL_FULL, SPILL_ZERO = 0.05, 0.25 # chosen: spilled share of the soap that left the refill
CARRY_TILT_FULL, CARRY_TILT_ZERO = 20.0, 45.0   # chosen (as the template's carry tilt band): refill carried upright
TIME_FULL, TIME_ZERO = 60.0, 120.0  # estimate: a person ~45-50 s (source/rubric.md M3; no timed source) / chosen 2x
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)  # derived full band 4.5-6.2 (as the template: grip-load v2) / chosen 0-points;
                                   # the load is the FULL refill's mass (shell + 800 particles)
SETDOWN_FULL, SETDOWN_ZERO = 10.0, 30.0   # chosen: peak refill-support force at its return (4x / 12x its ~2.4 N weight)
SETDOWN_WIN_S = 0.3           # chosen (the kit's check_force_cap window): before the landing / after the let-go (CHOICE RS-2)
TILT_RATE_FULL, TILT_RATE_ZERO = 120.0, 360.0   # chosen: a slow, controlled tilt into a narrow mouth (no source)
CAP_DIGIT_FRAC = 0.8          # chosen: a thumb and a finger on the closure on >= 80 % of its turning frames
STEADY_FRAC = 0.7             # chosen: the other hand on the bottle on >= 70 % of its closure's turning frames

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [CAB, f"{CAB}_door", f"{CAB}_mount", DISP, PUMP, REF, RCAP, "soap", "table:top"]}


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        self.cab = o[CAB]
        self.mount = self.cab["mount"]["entity"]
        self.door = self.cab["moving"]["entity"]
        bw = self.cab["mount"]["box_world"]
        self.box_c, self.box_h = np.asarray(bw["centre"], float), np.asarray(bw["half"], float)
        self.box_R = S.q2mat(np.asarray(bw["quat"], float)) if hasattr(S, "q2mat") else np.eye(3)
        self.v_p = float((C.get("particles") or {}).get("v_p", 2.8e-7))
        self.caps = {}
        for bot, cap in ((DISP, PUMP), (REF, RCAP)):
            c = o[cap]
            h_seat, h_free = float(c["h_seat"]), float(c["h_free"])
            self.caps[cap] = {"bottle": bot, "h_seat": h_seat, "h_free": h_free, "phi_eng": float(c["phi_eng"]),
                              "tol": min(SEAT_TOL_M, SEAT_TOL_FRAC * (h_free - h_seat))}
        self.V_disp = float(o[DISP]["V_interior"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


# ---- door ---------------------------------------------------------------------------------------------------------------
def door_angle(ctx):
    """Door opening angle from the logged handle frame: its yaw about the hinge (vertical) relative to t = 0."""
    def build():
        _, q = K.obj_pose(ctx, CAB)
        return np.abs(S.relative_yaw(np.broadcast_to(q[0], q.shape), q))
    return ctx.memo("door_angle", build)


def door_xcheck(ctx):
    q = K.extra(ctx, f"{CAB}_q")
    if q is None:
        return np.ones(ctx.T, bool)
    return np.abs(np.abs(q) - door_angle(ctx)) <= DOOR_XCHECK


def hand_on_door(ctx):
    s = sc(ctx)
    m = K.touching(ctx, K.body_links(ctx), [CAB, s.door])
    n = B.n_frames(HAND_BEFORE_S, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    idx = np.arange(ctx.T)
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


def e1(ctx):
    s = sc(ctx)
    return B.first_true(K.touching(ctx, K.hand("R").links + K.hand("L").links, [CAB, s.door]))


def e2(ctx):
    ok = (door_angle(ctx) >= DOOR_OPEN) & door_xcheck(ctx) & hand_on_door(ctx)
    return B.first_true(ok)


# ---- refill in / out of the cabinet -------------------------------------------------------------------------------------
def in_cabinet(ctx):
    """The refill's base centre inside the carcass box (world box from the fixture's constants, its own frame)."""
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, REF)
        cq = np.asarray(s.cab["mount"]["box_world"]["quat"], float)
        loc = S.qinvrot(np.broadcast_to(cq, (len(p), 4)), p - s.box_c)
        return np.all(np.abs(loc) <= s.box_h + 1e-3, axis=-1)
    return ctx.memo("in_cabinet", build)


def held(ctx, obj):
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def e3(ctx):
    """The refill's exit from the carcass (first frame outside it after E2) counts only if a body link touches it within
    0.2 s of that frame (AUTHORING 14 hole 5: the outcome needs the body moving it, any hand shape, lifted or slid; the
    grasp is scored by C1 / C5)."""
    s = sc(ctx)
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    ex = B.first_true(~in_cabinet(ctx), f2)
    if ex is None:
        return None
    n = B.n_frames(HOLD_S, ctx.hz)
    win = slice(max(0, ex - n), min(ctx.T, ex + n + 1))
    body = K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, REF))
    return ex if body[win].any() else None


# ---- closures -----------------------------------------------------------------------------------------------------------
def cap_on(ctx, cap):
    return ctx.memo(("cap_on", cap), lambda: K.touching(ctx, cap, sc(ctx).caps[cap]["bottle"], threshold=K.OBJ_TOUCH_N))


def cap_h(ctx, cap):
    def build():
        pb, qb = K.obj_pose(ctx, sc(ctx).caps[cap]["bottle"])
        pc, _ = K.obj_pose(ctx, cap)
        return S.qinvrot(qb, pc - pb)
    return ctx.memo(("cap_rel", cap), build)


def cap_phi_inc(ctx, cap):
    """CHOICE 2 (drink_water): per-frame yaw increments of the closure relative to its bottle while touching it;
    + = counter-clockwise from above (loosening)."""
    def build():
        _, qb = K.obj_pose(ctx, sc(ctx).caps[cap]["bottle"])
        _, qc = K.obj_pose(ctx, cap)
        return ST.gated_increments(S.relative_yaw(qb, qc), cap_on(ctx, cap))
    return ctx.memo(("cap_dphi", cap), build)


def hand_on(ctx, ents, sides=("R", "L")):
    links = [l for sd in sides for l in K.hand(sd).links]
    return K.touching(ctx, links, ents)


def turning(ctx, cap, sign):
    """Frames the closure turns in direction sign (+1 CCW / -1 CW) by >= 0.05 deg per frame (60 Hz: 3 deg/s)."""
    return sign * cap_phi_inc(ctx, cap) > 0.05 * DEG


def cap_off_frame(ctx, cap, after=0):
    c = sc(ctx).caps[cap]
    ok = ~cap_on(ctx, cap) & (cap_h(ctx, cap)[:, 2] >= c["h_free"] + OFF_M)
    return B.first_true(ok, after)


def unscrewed(ctx, cap):
    """The first frame the closure is off, if it was turned CCW >= 80 % of phi_eng with a hand on it (CHOICE 2)."""
    def build():
        c = sc(ctx).caps[cap]
        f = cap_off_frame(ctx, cap)
        if f is None:
            return None, {"why": "never off its neck"}
        d = cap_phi_inc(ctx, cap)[:f + 1]
        tm = turning(ctx, cap, +1)[:f + 1]
        hand = hand_on(ctx, cap)[:f + 1]
        rot = float(d.sum())                   # NET counter-clockwise turn (AUTHORING 14 hole 3: a wiggle nets 0)
        hf = float(hand[tm].mean()) if tm.any() else 0.0
        ok = rot >= UNSCREW_FRAC * c["phi_eng"] and hf >= TURN_HAND_FRAC
        return (f if ok else None), {"ccw_deg": rot / DEG, "hand_frac": hf, "off_frame": f}
    return ctx.memo(("unscrewed", cap), build)


def seated_mask(ctx, cap):
    def build():
        c = sc(ctx).caps[cap]
        rel = cap_h(ctx, cap)
        _, qb = K.obj_pose(ctx, c["bottle"])
        _, qc = K.obj_pose(ctx, cap)
        ang = S.axis_angle_between(qc, qb)
        return ((np.abs(rel[:, 2] - c["h_seat"]) <= c["tol"]) & (ang <= SEAT_AXIS)
                & (np.hypot(rel[:, 0], rel[:, 1]) <= SEAT_LATERAL_M) & cap_on(ctx, cap))
    return ctx.memo(("seated", cap), build)


def screwed(ctx, cap, start):
    """First seated frame after `start` reached by >= 90 % of the thread turn clockwise with a hand on the closure."""
    c = sc(ctx).caps[cap]
    if start is None:
        return None, {"why": "not searched (no start)"}
    f = B.first_true(seated_mask(ctx, cap), start + 1)
    if f is None:
        return None, {"why": "never seated again"}
    d = cap_phi_inc(ctx, cap)[start:f + 1]
    tm = turning(ctx, cap, -1)[start:f + 1]
    hand = hand_on(ctx, cap)[start:f + 1]
    rot = float(-d.sum())                      # NET clockwise turn (AUTHORING 14 hole 3)
    need = SCREW_FRAC * c["phi_eng"] * (c["h_free"] - c["h_seat"] - 0.0) / max(c["h_free"] - c["h_seat"], 1e-9)
    hf = float(hand[tm].mean()) if tm.any() else 0.0
    ok = rot >= need and hf >= TURN_HAND_FRAC
    return (f if ok else None), {"cw_deg": rot / DEG, "need_deg": need / DEG, "hand_frac": hf, "seated_frame": f}


def e4(ctx):
    return unscrewed(ctx, PUMP)[0]


def e5(ctx):
    return unscrewed(ctx, RCAP)[0]


# ---- pour ---------------------------------------------------------------------------------------------------------------
def counts(ctx):
    """Per frame: particles inside the refill / the dispenser (interior profiles), of those in the refill at t = 0."""
    def build():
        P = ctx.log.arrays.get("particles")
        if P is None or np.size(P) == 0:
            raise KeyError("no particles in the log")
        P = np.asarray(P, np.float64)
        out = {}
        for k, name in (("ref", REF), ("disp", DISP)):
            prof = Profile(K.obj_const(ctx, name)["interior_profile"])
            p, q = K.obj_pose(ctx, name)
            out[k] = prof.inside(P, p, q, 0.003)
        start = out["ref"][0]
        out["N0"] = int(start.sum())
        out["in_disp"] = (out["disp"] & ~out["ref"] & start[None]).sum(axis=1)   # CHOICE RS-1: not while still in the refill
        out["in_ref"] = (out["ref"] & start[None]).sum(axis=1)
        out["outside"] = out["N0"] - out["in_disp"] - out["in_ref"]
        return out
    return ctx.memo("counts", build)


def pouring_action(ctx):
    return held(ctx, REF) & (K.tilt(ctx, REF) >= POUR_TILT)


def e6(ctx):
    c = counts(ctx)
    if c["N0"] == 0:
        return None
    start = max([e for e in (ctx.event("E4"), ctx.event("E5")) if e is not None], default=None)
    if start is None or ctx.event("E4") is None or ctx.event("E5") is None:
        return None
    # the first particle arrivals must happen while a hand holds the refill tilted (within 0.5 s before)
    act = pouring_action(ctx)
    n = B.n_frames(0.5, ctx.hz)
    cs = np.concatenate([[0], np.cumsum(act)])
    idx = np.arange(ctx.T)
    act_recent = (cs[idx + 1] - cs[np.maximum(0, idx - n)]) > 0
    return B.first_true((c["in_disp"] >= POUR_START * c["N0"]) & act_recent, start)


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    c = counts(ctx)["in_disp"].astype(float)
    n = B.n_frames(POUR_END_S, ctx.hz)
    if len(c) <= n:
        return None
    w = np.lib.stride_tricks.sliding_window_view(c, n + 1)
    dev = np.abs(w - w[:, :1]).max(axis=1)
    ok = np.zeros(len(c), bool)
    ok[:len(dev)] = dev < POUR_END_FRAC * counts(ctx)["N0"]
    return B.first_true(ok & (K.tilt(ctx, REF) <= 30 * DEG), f6 + 1)


def fill_frac(ctx, f):
    s = sc(ctx)
    return float(counts(ctx)["in_disp"][f]) * s.v_p / s.V_disp


# ---- re-screw, return, close --------------------------------------------------------------------------------------------
def rescrew_start(ctx, cap_event):
    a = [e for e in (ctx.event(cap_event), ctx.event("E7")) if e is not None]
    return max(a) if ctx.event(cap_event) is not None else None


def e8(ctx):
    return screwed(ctx, RCAP, rescrew_start(ctx, "E5"))[0]


def e9(ctx):
    return screwed(ctx, PUMP, rescrew_start(ctx, "E4"))[0]


def returned(ctx):
    s = sc(ctx)
    return (in_cabinet(ctx) & (K.tilt(ctx, REF) <= UPRIGHT_DEG * DEG) & K.still(ctx, REF)
            & K.touching(ctx, K.obj_entities(ctx, REF), s.mount, threshold=K.OBJ_TOUCH_N)
            & ~K.touching(ctx, K.body_links(ctx), [REF, RCAP]))


def exit_frame(ctx):
    f2 = ctx.event("E2")
    return None if f2 is None else B.first_true(~in_cabinet(ctx), f2)


def e10(ctx):
    """AUTHORING 14 hole 7: the refill must be carried in: a body link touches it within the 1 s before its last entry
    into the carcass (a refill tossed or rolled in never counts)."""
    ex = exit_frame(ctx)
    if ex is None:
        return None
    starts = [e for e in (ex, ctx.event("E7"), ctx.event("E8")) if e is not None]
    f = B.first_held(returned(ctx), ctx.hz, HOLD_S, max(starts) + 1)
    if f is None:
        return None
    inc = in_cabinet(ctx)[:f + 1]
    outs = np.flatnonzero(~inc)
    entry = int(outs[-1]) + 1 if outs.size else 0
    n = B.n_frames(1.0, ctx.hz)
    body = K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, REF))[max(0, entry - n):entry + 1]
    return f if body.any() else None


def e11(ctx):
    start = ctx.event("E10") if ctx.event("E10") is not None else ctx.event("E2")
    if start is None:
        return None
    shut = (door_angle(ctx) <= DOOR_SHUT) & door_xcheck(ctx)
    return B.first_held(shut & hand_on_door(ctx), ctx.hz, 0.0, start + 1) if shut.any() else None


def e12(ctx):
    ok = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(ok, B.after(ctx.event("E11")))


EVENTS = [
    Event("E1", "Hand on the cabinet door", e1, "a hand link touches the door or its handle"),
    Event("E2", "Door opened", e2, "door angle (from the handle pose) >= 45 deg, matching the fixture's angle, a hand on "
                                   "the door in the 1 s before"),
    Event("E3", "Refill taken out", e3, "after E2: the refill's base leaves the carcass with a body link on it (within "
                                        "0.2 s)"),
    Event("E4", "Pump head off", e4, "the collar >= 5 mm above h_free, off the neck, after >= 80 % of the thread turn "
                                     "CCW with a hand on it"),
    Event("E5", "Refill cap off", e5, "as E4 for the refill's cap"),
    Event("E6", "Pour start", e6, "after E4 and E5: >= 1 % of the refill's particles inside the dispenser, a hand "
                                  "holding the refill tilted >= 45 deg within the 0.5 s before"),
    Event("E7", "Pour end", e7, "after E6: the dispenser count changes < 0.5 % of N over 1 s and the refill is within "
                                "30 deg of upright"),
    Event("E8", "Refill cap seated", e8, "after E5 and E7: seated (drink_water E14) after >= 90 % of the turn CW with a "
                                         "hand on it"),
    Event("E9", "Pump head seated", e9, "as E8 for the pump head (after E4 and E7)"),
    Event("E10", "Refill back in the cabinet", e10, "after it left the cabinet (and E7, E8 if they happened): inside the "
                                                    "carcass, on its floor, upright, still, no hand on it, for 0.2 s, carried in (a body link on it in the 1 s "
                                                    "before it entered)"),
    Event("E11", "Door closed", e11, "after E10 (else E2): door angle <= 1.5 deg with a hand on the door in the 1 s "
                                     "before"),
    Event("E12", "Hands home", e12, "after E11: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_unscrew(cap, eid, what):
    def check(ctx):
        f, info = unscrewed(ctx, cap)
        if f is not None:
            return ItemResult(1.0, info, f"The {what} came off at {ctx.fmt_t(f)} after {info['ccw_deg']:.0f} deg of "
                                         f"counter-clockwise turn with a hand on it {info['hand_frac']:.0%} of the time.")
        if info.get("off_frame") is None:
            return ItemResult(0.0, info, f"The {what} never came off its neck.")
        return ItemResult(0.0, info, f"The {what} came off but was not unscrewed by hand: {info['ccw_deg']:.0f} deg CCW "
                                     f"(needs {UNSCREW_FRAC:.0%} of the thread's turn) with a hand on it "
                                     f"{info['hand_frac']:.0%} of the turning time (needs {TURN_HAND_FRAC:.0%}).")
    return check


def check_screw(cap, cap_event, what):
    def check(ctx):
        f, info = screwed(ctx, cap, rescrew_start(ctx, cap_event))
        if f is not None:
            return ItemResult(1.0, info, f"The {what} was screwed back on and seated at {ctx.fmt_t(f)} after "
                                         f"{info['cw_deg']:.0f} deg clockwise (needs {info['need_deg']:.0f}).")
        if "cw_deg" in info:
            return ItemResult(0.0, info, f"The {what} was seated but not screwed on: {info['cw_deg']:.0f} deg clockwise "
                                         f"(needs {info['need_deg']:.0f}) with a hand on it {info['hand_frac']:.0%} of "
                                         "the turning time.")
        return ItemResult(0.0, info, f"The {what} was not screwed back on after the pour ({info['why']}).")
    return check


def check_fill(ctx):
    f6 = ctx.event("E6")
    v = fill_frac(ctx, -1)
    s_ = B.ramp(v, ZERO_FRAC, FULL_FRAC) if f6 is not None else 0.0
    s_ = 1.0 - s_ if False else s_
    score = float(np.clip((v - ZERO_FRAC) / (FULL_FRAC - ZERO_FRAC), 0.0, 1.0)) if f6 is not None else 0.0
    return ItemResult(score, {"fill_frac_end": v},
                      f"At the end the dispenser holds soap for {v:.0%} of its interior volume (full credit >= "
                      f"{FULL_FRAC:.0%}, none at {ZERO_FRAC:.0%})." + ("" if f6 is not None else
                                                                       " No valid pour was detected (E6)."))


def check_spill(ctx):
    c = counts(ctx)
    left = c["N0"] - int(c["in_ref"][-1])
    out = int(c["outside"][-1])
    frac = out / left if left else 0.0
    return ItemResult(float(B.ramp(frac, SPILL_FULL, SPILL_ZERO)), {"spilled": out, "left_refill": left},
                      f"{out} of the {left} soap particles that left the refill ended outside both bottles ({frac:.0%}; "
                      f"full credit <= {SPILL_FULL:.0%}, none at {SPILL_ZERO:.0%}).")


def turning_windows(ctx):
    """Frames each closure turns (either direction) while touching its bottle, with the bottle it belongs to."""
    return {cap: turning(ctx, cap, +1) | turning(ctx, cap, -1) for cap in (PUMP, RCAP)}


def check_cap_digits(ctx):
    RH, LH = K.hand("R"), K.hand("L")
    fr, ok = 0, 0
    for cap, m in turning_windows(ctx).items():
        if not m.any():
            continue
        th = K.touching(ctx, RH.fingers["thumb"], cap) | K.touching(ctx, LH.fingers["thumb"], cap)
        fi = np.zeros(ctx.T, bool)
        for f_ in ("index", "middle", "ring", "little"):
            fi |= K.touching(ctx, RH.fingers[f_], cap) | K.touching(ctx, LH.fingers[f_], cap)
        fr += int(m.sum())
        ok += int((m & th & fi).sum())
    if fr == 0:
        return ItemResult(0.0, {}, "No closure was turned on its thread.")
    v = ok / fr
    return ItemResult(float(v >= CAP_DIGIT_FRAC) if v >= CAP_DIGIT_FRAC else v / CAP_DIGIT_FRAC * 0.5,
                      {"thumb_and_finger_frac": v},
                      f"While a closure turned, a thumb and a finger were on it {v:.0%} of the time (full credit >= "
                      f"{CAP_DIGIT_FRAC:.0%}: turned with the fingertips).")


def check_steady(ctx):
    fr, ok = 0, 0
    for cap, m in turning_windows(ctx).items():
        if not m.any():
            continue
        bot = sc(ctx).caps[cap]["bottle"]
        # the hand NOT on the closure most of the time steadies the bottle
        on_r = (K.touching(ctx, K.hand("R").links, cap) & m).sum()
        on_l = (K.touching(ctx, K.hand("L").links, cap) & m).sum()
        other = "L" if on_r >= on_l else "R"
        st = K.touching(ctx, K.hand(other).links, bot)
        fr += int(m.sum())
        ok += int((m & st).sum())
    if fr == 0:
        return ItemResult(0.0, {}, "No closure was turned on its thread.")
    v = ok / fr
    return ItemResult(float(min(1.0, v / STEADY_FRAC)), {"steady_frac": v},
                      f"While a closure turned, the other hand held its bottle {v:.0%} of the time (full credit >= "
                      f"{STEADY_FRAC:.0%}).")


def carry_segments(ctx):
    """The two carries the text names: out of the cabinet (from the refill's lift-off after E2 to its first touchdown
    on the table) and back in (from its last lift-off from the table to its touchdown in the cabinet before E10)."""
    s = sc(ctx)
    ents = K.obj_entities(ctx, REF)
    on_tab = K.touching(ctx, ents, "table", threshold=K.OBJ_TOUCH_N)
    on_cab = K.touching(ctx, ents, [s.mount, s.door], threshold=K.OBJ_TOUCH_N)
    segs = []
    f2, f3 = ctx.event("E2"), ctx.event("E3")
    if f3 is not None:
        a = B.first_true(~on_cab, f2 or 0)
        b = B.first_true(on_tab, a) if a is not None else None
        if a is not None:
            segs.append((a, b if b is not None else ctx.T))
    f10 = ctx.event("E10")
    if f10 is not None:
        tab = np.flatnonzero(on_tab[:f10])
        if tab.size:
            a = int(tab[-1]) + 1
            cab = np.flatnonzero(on_cab[a:f10 + 1])
            b = a + int(cab[0]) if cab.size else f10
            if b > a:
                segs.append((a, b))
    return segs


def check_carry_tilt(ctx):
    segs = carry_segments(ctx)
    if not segs:
        return ItemResult(0.0, {}, "No carry of the refill out of or into the cabinet was found.")
    til = K.tilt(ctx, REF)
    t = float(np.degrees(max(til[a:b].max() for a, b in segs)))
    return ItemResult(B.ramp(t, CARRY_TILT_FULL, CARRY_TILT_ZERO), {"max_tilt_deg": t, "segments": segs},
                      f"Carried out of / into the cabinet, the refill tilted at most {t:.0f} deg (full credit <= "
                      f"{CARRY_TILT_FULL:.0f}, 0 at {CARRY_TILT_ZERO:.0f}).")


def check_tilt_rate(ctx):
    """'Tilts it slowly': the peak rate of the refill's tilt from 3 s before the pour starts to 1 s after."""
    f6 = ctx.event("E6")
    lo = max(0, f6 - B.n_frames(3.0, ctx.hz))
    hi = min(ctx.T, f6 + B.n_frames(1.0, ctx.hz) + 1)
    til = K.tilt(ctx, REF)[lo:hi]
    if len(til) < 3:
        return ItemResult(0.0, {}, "Too short a pour window.")
    k = max(1, B.n_frames(0.1, ctx.hz))
    rate = np.abs(til[k:] - til[:-k]) * ctx.hz / k
    pk = float(np.degrees(rate.max()))
    return ItemResult(B.ramp(pk, TILT_RATE_FULL, TILT_RATE_ZERO), {"peak_tilt_rate_deg_s": pk},
                      f"Peak tilt rate of the refill into the pour {pk:.0f} deg/s (full credit <= {TILT_RATE_FULL:.0f}, "
                      f"0 at {TILT_RATE_ZERO:.0f}: tilted slowly).")


def refill_mass(ctx):
    c = K.obj_const(ctx, REF)
    part = ctx.C.get("particles") or {}
    return float(c.get("mass", 0.2)) + float(part.get("mass_each", 0.0)) * int(part.get("N", 0))


def check_grip(ctx):
    return K.check_grip_band("R", REF, GRIP_BAND, mass=refill_mass(ctx))(ctx)


def check_setdown(ctx):
    """CHOICE RS-2 (AUTHORING 14 hole 21): the peak refill-cabinet force from 0.3 s before the landing (the first
    frame of the refill-mount contact run that ends at E10, not before the last of its exit / E7 / E8) to 0.3 s after
    E10. E10 is the first frame of the 0.2 s hands-off window, so a window around E10 alone misses a slam at the landing
    followed by the usual hold before letting go. A run reaching back to that bound (no landing after it) keeps the old
    window."""
    f10 = ctx.event("E10")
    lo = max(e for e in (exit_frame(ctx), ctx.event("E7"), ctx.event("E8"), 0) if e is not None)
    on = K.touching(ctx, K.obj_entities(ctx, REF), f"{CAB}_mount", threshold=K.OBJ_TOUCH_N)
    a = f10
    while a > lo + 1 and on[a - 1]:
        a -= 1
    if a <= lo + 1:
        a = f10
    nw = B.n_frames(SETDOWN_WIN_S, ctx.hz)
    F = K.force(ctx, REF, f"{CAB}_mount")[max(0, a - nw):f10 + nw + 1]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, SETDOWN_FULL, SETDOWN_ZERO), {"peak_N": pk, "landing_frame": int(a)},
                      f"Peak refill-cabinet force from the landing ({ctx.fmt_t(a)}) to {SETDOWN_WIN_S:.1f} s after the "
                      f"let-go ({ctx.fmt_t(f10)}): {pk:.1f} N (full credit <= {SETDOWN_FULL:g} N, 0 at "
                      f"{SETDOWN_ZERO:g} N).")


def refill_grasp(ctx):
    return K.grasped_by(ctx, "R", REF)


def end_door_shut(ctx, f):
    return bool(door_angle(ctx)[f] <= DOOR_SHUT)


def end_caps_on(ctx, f):
    return bool(seated_mask(ctx, PUMP)[f] and seated_mask(ctx, RCAP)[f])


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E2", "<", "E3"), ("E4", "<", "E6"), ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8"),
                        ("E7", "<", "E9"), ("E8", "<", "E10"), ("E10", "<", "E11"), ("E11", "<", "E12")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 4, K.check_time_band(("onset", "R", "E1"), "E12", TIME_FULL,
                                                                            TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([REF, DISP, RCAP, PUMP], furniture=["table", "chair", f"{CAB}_mount"],
                              reach=("R", ("onset", "E1"), "E1")), multiplier="progress"),
    Item("M5", "motion", "Refill", "The refill is carried upright (outside the pour)", 3, check_carry_tilt,
         gate=K.gate_event("E3", "refill taken out"), gate_label="E3"),
    Item("M6", "motion", "R wrist", "The refill is tilted \"slowly\" to pour", 3,
         check_tilt_rate, gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("M7", "motion", "Both hands", "Both hands \"return to their original positions on the lap\"", 3,
         K.check_home("R"), gate=K.gate_event("E11", "door closed"), gate_label="E11"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The right hand holds the refill in a grasp through the pour", 6,
         K.check_predicate(refill_grasp, "E6", "E7", at="E6", what="the refill grasp"),
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("C2", "contact", "Fingertips", "Closures turned with the fingertips (thumb and a finger on the collar)", 5,
         check_cap_digits),
    Item("C3", "contact", "Other hand", "The other hand steadies the bottle whose closure is turned", 5, check_steady),
    Item("C4", "contact", "All links", "Only the hands touch the bottles, closures and cabinet; nothing else is touched",
         6, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C5", "contact", "R hand", "A person-like grip on the refill", 4, check_grip,
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
    Item("C6", "contact", "Refill", "The refill is put back gently", 4,
         check_setdown, gate=K.gate_event("E10", "refill returned"), gate_label="E10"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Door", "The cabinet door is opened by hand", 2,
         K.check_event("E2", "Opened at {t}.", "The door was not opened to 45 deg by hand (E2 not detected).")),
    Item("X2", "manipulation", "Refill", "The refill is taken out of the cabinet", 3,
         K.check_event("E3", "Taken out at {t}.", "The refill was not taken out by hand (E3 not detected).")),
    Item("X3", "manipulation", "Pump head", "The pump head is unscrewed", 4, check_unscrew(PUMP, "E4", "pump head")),
    Item("X4", "manipulation", "Refill cap", "The refill's cap is unscrewed", 4, check_unscrew(RCAP, "E5", "refill cap")),
    Item("X5", "manipulation", "Dispenser", "**The dispenser ends nearly full** (the success criterion)", 12, check_fill),
    Item("X6", "manipulation", "Pump head", "The pump head is screwed back on", 5,
         check_screw(PUMP, "E4", "pump head"), gate=K.gate_event("E4", "pump head unscrewed"), gate_label="E4"),
    Item("X7", "manipulation", "Refill cap", "The refill's cap is screwed back on", 5,
         check_screw(RCAP, "E5", "refill cap"), gate=K.gate_event("E5", "refill cap unscrewed"), gate_label="E5"),
    Item("X8", "manipulation", "Refill", "The refill is back in the cabinet, upright", 4,
         K.check_event("E10", "Back in the cabinet at {t}.", "The refill was not put back upright (E10 not detected).")),
    Item("X9", "manipulation", "Door", "The door ends closed", 3,
         K.check_end_state({"door shut": end_door_shut}), gate=K.gate_event("E11", "door closed"), gate_label="E11"),
    Item("X10", "manipulation", "Soap", "Little soap is spilled", 3, check_spill,
         gate=K.gate_event("E6", "pour"), gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="refill_soap", title="Refill the hand soap dispenser", items=list(ITEMS), events=list(EVENTS))
