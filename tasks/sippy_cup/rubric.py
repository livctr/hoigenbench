"""sippy_cup (ADL-092) rubric: unscrew the milk bottle's cap, pour milk into the sippy cup to about 3/4, screw the cap back
on, press the lid onto the cup until it snaps (source/rubric.md; text.md).

100 = Motion 25 + Contact 30 + Manipulation 45. Either hand may play every role (AUTHORING 14.1). Thread signals are
refill_soap's (drink_water's CHOICE 2 / 3: the cap's yaw relative to its bottle counted only while it touches it, NET
turn, a hand on the cap on >= 50 % of its turning frames); the milk is counted from the particles; the lid's snap is read
from poses (the lid at its snapped height on the cup, centred, coaxial) plus the logged finger spread (fingers back),
held 0.5 s, pressed on by a hand. Manner items never gate an event.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric import strokes as ST
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
JUG, CAP, CUP, LID = "jug", "jug_cap", "cup", "cup_lid"

# ---- thresholds (source/rubric.md section 5) -----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote)
OFF_M = 0.005                 # as drink_water (E6): the cap is off at >= 5 mm above h_free, not touching the bottle
UNSCREW_FRAC = 0.8            # chosen (refill_soap): >= 80 % of the thread's engaged turn counter-clockwise
SCREW_FRAC = 0.9              # as drink_water CHOICE 3 (task v2): >= 90 % of the turn from h_free to the cap's height at the first seated frame, clockwise
SEAT_TOL_M, SEAT_TOL_FRAC = 0.0015, 0.10   # as drink_water CHOICE 3
SEAT_AXIS = 5 * DEG           # as drink_water (E14)
SEAT_LATERAL_M = 0.0015       # as drink_water CHOICE 12
TURN_HAND_FRAC = 0.5          # chosen (refill_soap): a hand on the cap on >= 50 % of the frames it turns
POUR_TILT = 45 * DEG          # chosen (refill_soap): a pour = the bottle held tilted >= 45 deg
POUR_START = 0.01             # chosen (refill_soap): >= 1 % of the milk inside the cup
POUR_END_S, POUR_END_FRAC = 1.0, 0.005    # chosen (refill_soap E7): the cup count changes < 0.5 % of N over 1 s
FILL_BAND = (0.45, 0.65, 0.85, 1.0)       # chosen: milk in the cup / its volume to the rim ("about 3/4", text reading 3)
SNAP_DZ_M = 0.001             # chosen (baby_bottle): the lid within 1 mm of its snapped height (unsnapped rests >= 4 mm up: rig)
SNAP_XY_M = 0.0015            # chosen (baby_bottle): centred within 1.5 mm
SNAP_TILT = 6 * DEG           # chosen (baby_bottle)
FINGERS_BACK = 5 * DEG        # chosen (baby_bottle): the skirt fingers spread <= 5 deg (rig: <= 1.7 deg when snapped)
SNAP_HOLD_S = 0.5             # chosen (baby_bottle): the snapped pose held 0.5 s
PRESS_BEFORE_S = 1.0          # chosen: a hand on the lid in the 1 s before it snaps (pressed on, hole 7)
DROP_FULL, DROP_ZERO = 0.1, 0.5           # chosen (kettle_fill C1): longest time the bottle is neither held nor resting
TIME_FULL, TIME_ZERO = 45.0, 90.0         # estimate: ~25-30 s for a person (cap off 4, pour 150 mL 6-8, cap on 5, lid 4,
                                          # reaches 6) + margin / chosen 0 at 2x
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)         # derived 4.5-6.2 (H's grip-load v2, AUTHORING 7.4) / chosen 0-points
PRESS_FULL, PRESS_ZERO = 25.0, 50.0       # derived (rig: snaps at 9-12 N near centre, 6-15 N from <= 3 mm off with the lead-in; x ~2.5 key-press overshoot, Armstrong 1994 as
                                          # tv_remote C4) / chosen
CUP_MOVE_FULL, CUP_MOVE_ZERO = 0.01, 0.04 # chosen: the cup's excursion while no hand is on it (knocked / shoved), m
CAP_DIGIT_FRAC = 0.8          # chosen (refill_soap): a thumb and a finger on the cap on >= 80 % of its turning frames
SPILL_FULL, SPILL_ZERO = 0.05, 0.25       # chosen (refill_soap): share of the milk poured out that is not in the cup
HOME_FULL, HOME_ZERO = 0.05, 0.20         # chosen (as drink_water / tv_remote)

ALLOWED = {"pelvis": ["chair", "milk"], "legs": ["chair", "floor", "milk"], "torso": ["chair", "milk"],
           "hands": [JUG, CAP, CUP, LID, "milk", "table:top"], "forearms": ["table:top", "milk"]}


class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        c = o[CAP]
        self.h_seat, self.h_free, self.phi_eng = float(c["h_seat"]), float(c["h_free"]), float(c["phi_eng"])
        self.tol = min(SEAT_TOL_M, SEAT_TOL_FRAC * (self.h_free - self.h_seat))
        self.v_p = float((C.get("particles") or {}).get("v_p", 2.8e-7))
        self.V_cup = float(o[CUP]["V_cup"])
        self.lid_z = float(o[LID]["snap"]["lid_z_on_cup"])
        self.jug_mass = float(o[JUG].get("mass", 0.05))


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hand_links() -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def hand_on(ctx, ents) -> np.ndarray:
    return K.touching(ctx, hand_links(), ents if isinstance(ents, list) else [ents])


# ---- thread (refill_soap's signals) ----------------------------------------------------------------------------------
def cap_on(ctx):
    return ctx.memo("cap_on", lambda: K.touching(ctx, CAP, JUG, threshold=K.OBJ_TOUCH_N))


def cap_rel(ctx):
    def build():
        pb, qb = K.obj_pose(ctx, JUG)
        pc, _ = K.obj_pose(ctx, CAP)
        return S.qinvrot(qb, pc - pb)
    return ctx.memo("cap_rel", build)


def cap_phi_inc(ctx):
    def build():
        _, qb = K.obj_pose(ctx, JUG)
        _, qc = K.obj_pose(ctx, CAP)
        return ST.gated_increments(S.relative_yaw(qb, qc), cap_on(ctx))
    return ctx.memo("cap_dphi", build)


def turning(ctx, sign):
    return sign * cap_phi_inc(ctx) > 0.05 * DEG


def e2(ctx):
    """The cap off its neck after >= 80 % of the engaged turn counter-clockwise (NET) with a hand on it."""
    s = sc(ctx)
    ok = ~cap_on(ctx) & (cap_rel(ctx)[:, 2] >= s.h_free + OFF_M)
    f = B.first_true(ok, 0)
    if f is None:
        return None
    rot = float(cap_phi_inc(ctx)[:f + 1].sum())
    tm = turning(ctx, +1)[:f + 1]
    hf = float(hand_on(ctx, CAP)[:f + 1][tm].mean()) if tm.any() else 0.0
    return f if rot >= UNSCREW_FRAC * s.phi_eng and hf >= TURN_HAND_FRAC else None


def seated_mask(ctx):
    def build():
        s = sc(ctx)
        rel = cap_rel(ctx)
        _, qb = K.obj_pose(ctx, JUG)
        _, qc = K.obj_pose(ctx, CAP)
        ang = S.axis_angle_between(qc, qb)
        return ((np.abs(rel[:, 2] - s.h_seat) <= s.tol) & (ang <= SEAT_AXIS)
                & (np.hypot(rel[:, 0], rel[:, 1]) <= SEAT_LATERAL_M) & cap_on(ctx))
    return ctx.memo("seated", build)


def e5(ctx):
    """After E2 and E4: the cap seated again after >= 90 % of the turn clockwise (NET) with a hand on it."""
    a = [ctx.event("E2"), ctx.event("E4")]
    if any(x is None for x in a):
        return None
    st = max(a)
    f = B.first_true(seated_mask(ctx), st + 1)
    if f is None:
        return None
    s = sc(ctx)
    rot = float(-cap_phi_inc(ctx)[st:f + 1].sum())
    tm = turning(ctx, -1)[st:f + 1]
    hf = float(hand_on(ctx, CAP)[st:f + 1][tm].mean()) if tm.any() else 0.0
    # task v2 (as drink_water CHOICE 3 / bottle_backpack v2): 90 % of the thread's turn from h_free down to
    # the cap's height at the first seated frame (the seat tolerance lets f fire up to 10 % of the travel above h_seat)
    frac = float(np.clip((s.h_free - cap_rel(ctx)[f, 2]) / (s.h_free - s.h_seat), 0.0, 1.0))
    return f if rot >= SCREW_FRAC * s.phi_eng * frac and hf >= TURN_HAND_FRAC else None


# ---- milk ------------------------------------------------------------------------------------------------------------
def counts(ctx) -> dict:
    def build():
        P = ctx.log.arrays.get("particles")
        P = np.zeros((ctx.T, 0, 3)) if P is None else np.asarray(P, np.float64)
        out = {}
        for k, name in (("jug", JUG), ("cup", CUP)):
            prof = Profile(K.obj_const(ctx, name)["interior_profile"])
            p, q = K.obj_pose(ctx, name)
            out[k] = prof.inside(P, p, q, 0.003)
        start = out["jug"][0]
        out["N0"] = int(start.sum())
        out["in_cup"] = (out["cup"] & ~out["jug"] & start[None]).sum(axis=1)   # CHOICE SC-1: not while still in the jug
        out["in_jug"] = (out["jug"] & start[None]).sum(axis=1)
        return out
    return ctx.memo("counts", build)


def jug_held(ctx):
    return ctx.memo("jug_held", lambda: K.grasped_by(ctx, "R", JUG).holds | K.grasped_by(ctx, "L", JUG).holds)


def e3(ctx):
    """After E2: >= 1 % of the milk inside the cup, the bottle held tilted >= 45 deg in the 0.5 s before."""
    c = counts(ctx)
    st = ctx.event("E2")
    if c["N0"] == 0 or st is None:
        return None
    act = jug_held(ctx) & (K.tilt(ctx, JUG) >= POUR_TILT)
    n = B.n_frames(0.5, ctx.hz)
    recent = np.convolve(act.astype(float), np.ones(n + 1))[:ctx.T] > 0
    return B.first_true((c["in_cup"] >= POUR_START * c["N0"]) & recent, st)


def e4(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    c = counts(ctx)["in_cup"].astype(float)
    n = B.n_frames(POUR_END_S, ctx.hz)
    if len(c) <= n:
        return None
    w = np.lib.stride_tricks.sliding_window_view(c, n + 1)
    ok = np.zeros(len(c), bool)
    ok[:len(w)] = np.abs(w - w[:, :1]).max(axis=1) < POUR_END_FRAC * counts(ctx)["N0"]
    return B.first_true(ok & (K.tilt(ctx, JUG) <= 30 * DEG), f3 + 1)


# ---- lid -------------------------------------------------------------------------------------------------------------
def lid_snapped(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        pc, qc = K.obj_pose(ctx, CUP)
        pl, ql = K.obj_pose(ctx, LID)
        rel = S.qinvrot(qc, pl - pc)
        ok = ((np.abs(rel[:, 2] - s.lid_z) <= SNAP_DZ_M) & (np.hypot(rel[:, 0], rel[:, 1]) <= SNAP_XY_M)
              & (S.axis_angle_between(ql, qc) <= SNAP_TILT))
        fq = ctx.log.arrays.get(f"extra/{LID}_finger_q")
        if fq is not None and np.size(fq):
            fq = np.asarray(fq, float).reshape(ctx.T, -1)
            ok &= fq.max(axis=1) <= FINGERS_BACK
        return ok
    return ctx.memo("lid_snapped", build)


def held_for(mask: np.ndarray, n: int) -> np.ndarray:
    """mask[f] and mask true on [f, f + n]."""
    cs = np.concatenate([[0], np.cumsum(~mask)])
    idx = np.arange(len(mask))
    hi = np.minimum(idx + n + 1, len(mask))
    return mask & (cs[hi] - cs[idx] == 0) & (idx + n < len(mask))


def e6(ctx):
    """After E3: the lid snapped on (pose + fingers back) for 0.5 s, a hand on the lid in the 1 s before."""
    st = B.after(ctx.event("E3"))
    if st is None:
        return None
    w = B.n_frames(PRESS_BEFORE_S, ctx.hz)
    recent = np.convolve(hand_on(ctx, LID).astype(float), np.ones(w + 1))[:ctx.T] > 0
    return B.first_true(held_for(lid_snapped(ctx), B.n_frames(SNAP_HOLD_S, ctx.hz)) & recent, st)


def e7(ctx):
    f = ctx.event("E6")
    if f is None:
        return None
    return B.first_held(~hand_on(ctx, LID) & lid_snapped(ctx), ctx.hz, HOLD_S, f)


def e8(ctx):
    a = [ctx.event("E5"), ctx.event("E7")]
    if any(x is None for x in a):
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), max(a) + 1)


def e1(ctx):
    z = K.table_top(ctx)
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        m |= K.link_pose(ctx, K.hand(s).palm)[0][:, 2] > z
    return B.first_true(m, 0)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Milk cap unscrewed", e2, "the cap >= 5 mm above its free height, off the neck, after >= 80 % of the "
          "thread turn counter-clockwise (net) with a hand on it on >= 50 % of its turning frames"),
    Event("E3", "Milk poured", e3, "after E2: >= 1 % of the milk in the cup, the bottle held tilted >= 45 deg in the 0.5 s before"),
    Event("E4", "Pour ended", e4, "after E3: the cup's count steady (< 0.5 % of the milk over 1 s), the bottle within 30 deg of upright"),
    Event("E5", "Milk cap screwed back on", e5, "after E2 and E4: seated (drink_water E14) after >= 90 % of the turn "
          "clockwise (net) with a hand on it"),
    Event("E6", "Lid snapped on", e6, "after E3: the lid at its snapped pose on the cup (1 mm, 1.5 mm, 6 deg), fingers "
          "back (<= 5 deg), held 0.5 s, a hand on the lid in the 1 s before"),
    Event("E7", "Lid let go", e7, "after E6: no hand on the lid for >= 0.2 s, still snapped"),
    Event("E8", "Hands home", e8, "after E5 and E7: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    ends = [f for f in (ctx.event("E5"), ctx.event("E7")) if f is not None]
    if not on or len(ends) < 2:
        return ItemResult(0.0, {}, "The bottle was not recapped and the lid not snapped on and let go: no time to judge.")
    dt = (max(ends) - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to the last step: {dt:.1f} s (full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def first_hand(ctx) -> str:
    def build():
        fr = {s: B.first_true(K.touching(ctx, list(K.hand(s).links), [JUG, CAP]), 0) for s in ("R", "L")}
        got = {s: f for s, f in fr.items() if f is not None}
        return min(got, key=got.get) if got else "R"
    return ctx.memo("first_hand", build)


def check_plaus(ctx):
    return K.check_plausibility([JUG, CUP], reach=(first_hand(ctx), ("onset", "E2"), "E2"))(ctx)


def check_path(ctx):
    return K.check_path_ratio(first_hand(ctx), "E2")(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def check_drop(ctx):
    sl = ctx.window("E3", "E5")
    if sl is None:
        return ItemResult(0.0, {}, "No pour and recap (E3 / E5).")
    rest = K.touching(ctx, K.obj_entities(ctx, JUG), K.support_entities(ctx), threshold=K.OBJ_TOUCH_N)
    free = ~(hand_on(ctx, JUG) | rest)
    longest, run = 0, 0
    for v in free[sl]:
        run = run + 1 if v else 0
        longest = max(longest, run)
    t = longest / ctx.hz
    return ItemResult(B.ramp(t, DROP_FULL, DROP_ZERO), {"longest_free_s": t},
                      f"From the pour to the recap the bottle is in a hand or resting except for at most {t:.2f} s in a "
                      f"row (full credit <= {DROP_FULL} s, 0 at {DROP_ZERO} s).")


def check_grip(ctx):
    s = sc(ctx)
    lifted = K.lifted(ctx, JUG)
    sel = lifted & jug_held(ctx)
    if not sel.any():
        return ItemResult(0.0, {}, "The bottle was never held up: grip / load not measured.")
    p, _ = K.obj_pose(ctx, JUG)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    m = s.jug_mass + counts(ctx)["in_jug"] * s.v_p * 1000.0
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -K.G]), axis=-1)
    F = np.zeros(ctx.T)
    for sd in ("R", "L"):
        g = K.grasped_by(ctx, sd, JUG).holds
        F += np.where(g, K.force(ctx, K.hand(sd).links, K.obj_entities(ctx, JUG)), 0.0)
    r = float(np.median(F[sel] / np.maximum(load[sel], 1e-6)))
    return ItemResult(K.band(r, *GRIP_BAND), {"ratio": r, "n_frames": int(sel.sum())},
                      f"Grip / load {r:.1f} while the bottle is held up (the grasping hands' normal forces / (bottle + milk) "
                      f"x |a - g|, median); full credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 below {GRIP_BAND[0]} or above "
                      f"{GRIP_BAND[3]}.")


def net_force(ctx, ents, links) -> np.ndarray:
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


def check_press(ctx):
    f = ctx.event("E6")
    if f is None:
        return ItemResult(0.0, {}, "The lid never snapped on (E6): no press force to judge.")
    F = net_force(ctx, K.obj_entities(ctx, LID), hand_links())
    w = B.n_frames(PRESS_BEFORE_S, ctx.hz)
    pk = float(np.linalg.norm(F[max(0, f - w):f + 1], axis=1).max())
    return ItemResult(B.ramp(pk, PRESS_FULL, PRESS_ZERO), {"peak_net_N": pk},
                      f"Peak net hand force on the lid in the second before it snaps: {pk:.1f} N (full credit <= "
                      f"{PRESS_FULL:.0f} N, 0 at {PRESS_ZERO:.0f} N; it snaps at ~6-15 N).")


def check_cup_put(ctx):
    p, _ = K.obj_pose(ctx, CUP)
    free = ~hand_on(ctx, CUP)
    d = np.zeros(ctx.T)
    d[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1)
    moved = float(np.sum(d[1:][free[1:] & free[:-1]]))
    return ItemResult(B.ramp(moved, CUP_MOVE_FULL, CUP_MOVE_ZERO), {"unheld_travel_m": moved},
                      f"The cup travels {moved * 100:.1f} cm while no hand is on it (knocked or shoved; full credit <= "
                      f"{CUP_MOVE_FULL * 100:.0f} cm, 0 at {CUP_MOVE_ZERO * 100:.0f} cm).")


def check_cap_digits(ctx):
    tm = turning(ctx, +1) | turning(ctx, -1)
    if not tm.any():
        return ItemResult(0.0, {}, "The cap never turned.")
    ok = np.zeros(ctx.T, bool)
    for sd in ("R", "L"):
        ok |= K.grasped_by(ctx, sd, CAP, min_fingers=1).holds
    fr = float(ok[tm].mean())
    return ItemResult(B.ramp(fr, CAP_DIGIT_FRAC, 0.4), {"frac": fr},
                      f"While the cap turns, a thumb opposes a finger on it on {fr:.0%} of frames (full credit >= "
                      f"{CAP_DIGIT_FRAC:.0%}, 0 at 40 %).")


def check_fill(ctx):
    s = sc(ctx)
    n = float(counts(ctx)["in_cup"][-1])
    r = n * s.v_p / s.V_cup
    return ItemResult(K.band(r, *FILL_BAND), {"count": n, "ratio": r},
                      f"At the end the cup holds {n:.0f} milk particles = {n * s.v_p * 1e6:.0f} mL = {r:.0%} of its volume "
                      f"({s.V_cup * 1e6:.0f} mL); full credit {FILL_BAND[1]:.0%}-{FILL_BAND[2]:.0%}, 0 below "
                      f"{FILL_BAND[0]:.0%} or above {FILL_BAND[3]:.0%}.")


def check_recapped(ctx):
    f = ctx.event("E5")
    ok = f is not None and bool(seated_mask(ctx)[-1])
    return ItemResult(float(ok), {"E5": f}, f"Cap screwed back on at {ctx.fmt_t(f)} and still seated at the end." if ok else
                      f"The cap is not screwed back on and seated at the end (E5 {'missing' if f is None else 'found'}).")


def check_lid(ctx):
    parts = {"snapped on by a hand (E6)": ctx.event("E6") is not None, "let go (E7)": ctx.event("E7") is not None,
             "snapped at the end": bool(lid_snapped(ctx)[-1]), "hands off at the end": not bool(hand_on(ctx, LID)[-1])}
    ok = all(parts.values())
    return ItemResult(float(ok), parts, "Lid snapped on, let go, still snapped at the end." if ok else
                      "Lid not snapped on and left on its own: " + ", ".join(k for k, v in parts.items() if not v) + " failed.")


def check_spill(ctx):
    c = counts(ctx)
    out_of_jug = c["N0"] - float(c["in_jug"][-1])
    if out_of_jug <= 0:
        return ItemResult(0.0, {}, "No milk left the bottle.")
    fr = max(0.0, out_of_jug - float(c["in_cup"][-1])) / out_of_jug
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"spilled_frac": fr},
                      f"{fr:.0%} of the milk poured out is not in the cup at the end (full credit <= {SPILL_FULL:.0%}, 0 at "
                      f"{SPILL_ZERO:.0%}).")


G2, G3, G6, G7 = (K.gate_event("E2", "cap unscrewed"), K.gate_event("E3", "milk poured"),
                  K.gate_event("E6", "lid snapped"), K.gate_event("E7", "lid let go"))

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 7,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E4", "<", "E6"),
                        ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Hand", "The hand reaches toward the bottle", 2, check_path),
    Item("M6", "motion", "Hands", "Both hands return to where they started", 4, check_home, gate=G7, gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "The milk bottle is never dropped while pouring", 7, check_drop, gate=G3,
         gate_label="E3"),
    Item("C2", "contact", "Hand", "The grip force on the bottle is person-like", 4, check_grip),
    Item("C3", "contact", "All links", "Only the hands touch the bottle, cup, lid and table; nothing else is touched", 8,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The lid is pressed on with a person-like force", 4, check_press),
    Item("C5", "contact", "Cup", "The cup is not knocked or shoved", 4, check_cup_put, gate=G3, gate_label="E3"),
    Item("C6", "contact", "Hand", "The cap is turned with the fingertips", 3, check_cap_digits),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Cap", "The milk cap is unscrewed", 6,
         K.check_event("E2", "Unscrewed at {t}.", "The cap was never unscrewed off the bottle by a hand (E2).")),
    Item("X2", "manipulation", "Milk", "Milk is poured into the cup", 5,
         K.check_event("E3", "Poured at {t}.", "No milk was poured into the cup from the held bottle (E3).")),
    Item("X3", "manipulation", "Milk", "The cup is about 3/4 full", 12, check_fill, gate=G3, gate_label="E3"),
    Item("X4", "manipulation", "Cap", "The milk bottle is recapped", 8, check_recapped, gate=G2, gate_label="E2"),
    Item("X5", "manipulation", "Lid", "The lid is snapped on", 10, check_lid, gate=G3, gate_label="E3"),
    Item("X6", "manipulation", "Milk", "Little milk is spilled", 4, check_spill, gate=G3, gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="sippy_cup", title="Fill a sippy cup and snap on the lid", items=list(ITEMS), events=list(EVENTS))
