"""bottle_backpack rubric (DRAFT): tasks/bottle_backpack/source/rubric.md on simulation logs, built
on hoigenbench.taskkit.rubric (K), drink_water's thread signals (refill_soap's closure helpers) and kettle_fill's
faucet signals.

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. The lid's turn is its yaw relative to the bottle counted only while it touches the bottle (as drink_water),
     NET turn (AUTHORING 14 hole 3); "off" = >= 5 mm above h_free, not touching; "seated" = drink_water's E14.
  2. "Full" = the water inside the bottle's interior at the end >= 80 % of its volume to the mouth (a little headspace
     under the shoulder, as people leave); the water is the faucet's particles (the only water in the scene).
  3. "In the side pocket" = the bottle's base on the pocket floor (within 1 cm) inside the sleeve, upright, let go;
     entered while a body link touched it (lowered in, not dropped from above: hole 7); the pocket is read in the
     backpack's own frame (the pack is free; it must end upright on the counter).
  4. Either hand may play each role (AUTHORING 14.1): hold the bottle, turn the lid, work the lever.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric import strokes as ST
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion)
BOT, CAP, PACK, FAUCET = "bottle", "cap", "backpack", "faucet"
LEVER_ENTS = ["faucet", "faucet_lever"]           # the lever's grip and hub (kettle_fill)

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
OFF_M = 0.005                 # as drink_water (E6): the lid is off at >= 5 mm above h_free, not touching the bottle
UNSCREW_FRAC = 0.8            # chosen (as refill_soap): >= 80 % of the thread's engaged turn counter-clockwise before it is off
SCREW_FRAC = 0.9              # as drink_water: >= 90 % of the turn from h_free to the cap's height at the first seated frame, clockwise
SEAT_TOL_M, SEAT_TOL_FRAC = 0.0015, 0.10   # as drink_water
SEAT_AXIS = 5 * DEG           # as drink_water (E14)
SEAT_LATERAL_M = 0.0015       # as drink_water
TURN_HAND_FRAC = 0.5          # chosen (as refill_soap): a hand touches the lid on >= 50 % of the frames it turns
CROSS_S, SWEEP_FRAC = 0.1, 0.5         # chosen (as kettle_fill's crossing rule): a hand on the lever at the crossing
Q_ON = 4 * DEG                # chosen (as kettle_fill): 2 deg over the faucet's 2 deg dead band
Q_OFF = 2 * DEG               # derived: the faucet_emitter dead band (no flow at or below it)
WATER_IN = 0.10               # chosen: E4 = >= 10 % of the full count inside the bottle (water has gone in)
FULL_FRAC, ZERO_FRAC = 0.80, 0.50      # chosen: "full" (text reading 2); the fill rig reaches 0.89 with no spill
SPILL_FULL, SPILL_ZERO = 0.05, 0.25    # chosen: water outside the bottle at the end / the full count (fixed
                                       # denominator: running the faucet longer cannot dilute it, AUTHORING 14 "spill")
UPRIGHT_FULL, UPRIGHT_ZERO = 20.0, 45.0   # chosen (the template's carry-tilt band): the open, filled bottle kept upright
POCKET_XY_TOL = 0.002         # chosen: the base centre within (r_in - bottle radius) + 2 mm of the pocket axis
POCKET_Z = 0.010              # chosen: the base within 1 cm of the pocket floor (seated on it: rig 0.0 mm)
POCKET_TILT = 10 * DEG        # chosen: upright in the sleeve (4 mm clearance lets it lean ~4 deg; a wedge reads 14 deg)
ENTRY_TOUCH_S = 0.3           # chosen (hole 7): a body link on the bottle within 0.3 s after its base passes the rim
RELEASE_S = 0.5               # chosen (hole 9): no hand on the bottle or lid for >= 0.5 s, the bottle still
PACK_UPRIGHT = 10 * DEG       # chosen: the backpack ends standing (not knocked over)
DROP_FULL, DROP_ZERO = 0.1, 0.5        # chosen (as kettle_fill): longest time the bottle is neither held nor resting (s)
TIME_FULL, TIME_ZERO = 70.0, 140.0     # estimate: a person ~35 s (reach 1, unscrew 4, lid down 1, to the spout 1.5,
                                       # lever 1, fill 0.3 L at a throttled ~40-60 mL/s 5-8 s, lever 1, lid 1.5,
                                       # screw 4, carry + insert 3, home 1.5; no timed source) x 2 / chosen x 4
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived 4.5-6.2 (grip-load v2, AUTHORING 7.4) / chosen 0-points
LEVER_FULL, LEVER_ZERO = 15.0, 40.0    # as kettle_fill (rig: ~4.7 N at the grip centre; x ~3) / chosen
POCKET_F_FULL, POCKET_F_ZERO = 15.0, 40.0   # chosen: peak net pack-on-bottle force at the landing (~3x / 8x the
                                            # full bottle's ~5 N weight)
SETDOWN_WIN_S = 0.3           # chosen (the kit's check_force_cap window; hole 21)
CAP_DIGIT_FRAC = 0.8          # chosen (as refill_soap): a thumb and a finger on the lid on >= 80 % of its turning frames
STEADY_FRAC = 0.7             # chosen (as refill_soap): the other hand on the bottle on >= 70 % of the lid's turning frames
HOME_FULL, HOME_ZERO = 0.05, 0.20      # as drink_water / tv_remote M8

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [BOT, CAP, PACK, "faucet", "faucet_lever", "faucet_mount", "faucet_spout", "table:top", "water"],
           "forearms": ["table:top", "water", BOT, CAP, PACK]}     # hole 18: the arm on the pack while inserting


# ---- scene + signals -------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        b, c, pk = o[BOT], o[CAP], o[PACK]["pocket"]
        self.prof = Profile(b["interior_profile"])
        self.V = float(b["V_interior"])
        self.R_bot = float(b.get("radius", b.get("body_radius", 0.034)))
        self.m_bot = float(b.get("mass", 0.2))
        h_seat, h_free = float(c["h_seat"]), float(c["h_free"])
        self.cap = {"h_seat": h_seat, "h_free": h_free, "phi_eng": float(c["phi_eng"]),
                    "tol": min(SEAT_TOL_M, SEAT_TOL_FRAC * (h_free - h_seat))}
        pt = C.get("particles") or o[FAUCET]["particles"]
        self.v_p = float(pt["v_p"])
        self.m_p = float(pt.get("mass_each", 1000.0 * self.v_p))
        self.target = int(math.ceil(FULL_FRAC * self.V / self.v_p))      # the full count
        lo, hi = o[FAUCET]["emitter"]["reservoir"]["box_world"]
        self.res_lo, self.res_hi = np.asarray(lo, float), np.asarray(hi, float)
        self.pk_c = np.asarray(pk["centre_local"], float)
        self.pk_r, self.pk_depth = float(pk["r_in"]), float(pk["depth"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hand_links(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def actors(ctx) -> list[str]:
    return hand_links(ctx) + K.body_group("forearms")


def bottle_ents(ctx) -> list[str]:
    return list(dict.fromkeys(K.obj_entities(ctx, BOT) + K.obj_entities(ctx, CAP)))


def particles(ctx):
    P = ctx.log.arrays.get("particles")
    return None if P is None or np.size(P) == 0 else np.asarray(P, np.float64)


def n_in(ctx) -> np.ndarray:
    """(T,) water particles inside the bottle's interior."""
    def build():
        P = particles(ctx)
        if P is None:
            return np.zeros(ctx.T)
        p, q = K.obj_pose(ctx, BOT)
        return sc(ctx).prof.inside(P, p, q).sum(axis=1).astype(float)
    return ctx.memo("n_in", build)


def n_released(ctx) -> np.ndarray:
    """(T,) water particles outside the emitter's sealed reservoir (released by the faucet)."""
    def build():
        P = particles(ctx)
        if P is None:
            return np.zeros(ctx.T)
        s = sc(ctx)
        inside = np.all((P >= s.res_lo - 1e-3) & (P <= s.res_hi + 1e-3), axis=2)
        return (~inside).sum(axis=1).astype(float)
    return ctx.memo("n_rel", build)


def held(ctx) -> np.ndarray:
    return ctx.memo("held", lambda: K.grasped_by(ctx, "R", BOT).holds | K.grasped_by(ctx, "L", BOT).holds)


def holder(ctx) -> str:
    """The hand that grasps the bottle on more frames (R if neither)."""
    def build():
        n = {s: int(K.grasped_by(ctx, s, BOT).holds.sum()) for s in ("R", "L")}
        return "L" if n["L"] > n["R"] else "R"
    return ctx.memo("holder", build)


def q_of(ctx, key: str) -> np.ndarray:
    return K.joint_q(ctx, key, key=f"{key}_q")


def _after_all(ctx, evs) -> int | None:
    fs = [ctx.event(e) for e in evs]
    return None if any(f is None for f in fs) else max(fs) + 1


def crossings(ctx, q, thr, up, ents, start) -> list[int]:
    """kettle_fill's rule: frames >= start where q crosses thr with a hand / forearm on `ents` within CROSS_S of the
    crossing or on >= SWEEP_FRAC of the sweep."""
    if start is None:
        return []
    touch = K.touching(ctx, actors(ctx), list(ents))
    w = B.n_frames(CROSS_S, ctx.hz)
    side = q >= thr if up else q <= thr
    out = []
    for f in np.nonzero(side[1:] & ~side[:-1])[0] + 1:
        if f < start:
            continue
        s0 = f
        while s0 > 0 and (q[s0 - 1] < q[s0] if up else q[s0 - 1] > q[s0]):
            s0 -= 1
        near = bool(touch[max(0, f - w):f + w + 1].any())
        sweep = B.frac(touch[s0:f + 1]) >= SWEEP_FRAC if f > s0 else False
        if near or sweep:
            out.append(int(f))
    return out


def first_crossing(key, thr, up, ents, after):
    def detect(c):
        st = K._start(c, after) if not isinstance(after, (list, tuple)) else _after_all(c, after)
        cr = crossings(c, q_of(c, key), thr, up, ents, st)
        return cr[0] if cr else None
    return detect


# ---- the lid (refill_soap's closure helpers, one closure) --------------------------------------------------------------
def cap_on(ctx):
    return ctx.memo("cap_on", lambda: K.touching(ctx, CAP, BOT, threshold=K.OBJ_TOUCH_N))


def cap_rel(ctx):
    def build():
        pb, qb = K.obj_pose(ctx, BOT)
        pc, _ = K.obj_pose(ctx, CAP)
        return S.qinvrot(qb, pc - pb)
    return ctx.memo("cap_rel", build)


def cap_phi_inc(ctx):
    """As drink_water: per-frame yaw increments of the lid relative to the bottle while touching it (+ = CCW)."""
    def build():
        _, qb = K.obj_pose(ctx, BOT)
        _, qc = K.obj_pose(ctx, CAP)
        return ST.gated_increments(S.relative_yaw(qb, qc), cap_on(ctx))
    return ctx.memo("cap_dphi", build)


def turning(ctx, sign):
    return sign * cap_phi_inc(ctx) > 0.05 * DEG


def hand_on(ctx, ents):
    return K.touching(ctx, hand_links(ctx), ents)


def unscrewed(ctx):
    def build():
        c = sc(ctx).cap
        ok_off = ~cap_on(ctx) & (cap_rel(ctx)[:, 2] >= c["h_free"] + OFF_M)
        f = B.first_true(ok_off, 0)
        if f is None:
            return None, {"why": "never off its neck"}
        d = cap_phi_inc(ctx)[:f + 1]
        tm = turning(ctx, +1)[:f + 1]
        hand = hand_on(ctx, CAP)[:f + 1]
        rot = float(d.sum())                   # NET counter-clockwise turn (hole 3)
        hf = float(hand[tm].mean()) if tm.any() else 0.0
        ok = rot >= UNSCREW_FRAC * c["phi_eng"] and hf >= TURN_HAND_FRAC
        return (f if ok else None), {"ccw_deg": rot / DEG, "hand_frac": hf, "off_frame": f}
    return ctx.memo("unscrewed", build)


def seated_mask(ctx):
    def build():
        c = sc(ctx).cap
        rel = cap_rel(ctx)
        _, qb = K.obj_pose(ctx, BOT)
        _, qc = K.obj_pose(ctx, CAP)
        ang = S.axis_angle_between(qc, qb)
        return ((np.abs(rel[:, 2] - c["h_seat"]) <= c["tol"]) & (ang <= SEAT_AXIS)
                & (np.hypot(rel[:, 0], rel[:, 1]) <= SEAT_LATERAL_M) & cap_on(ctx))
    return ctx.memo("seated", build)


def screwed(ctx, start):
    c = sc(ctx).cap
    if start is None:
        return None, {"why": "not searched (the lid was not off and the bottle not filled first)"}
    f = B.first_true(seated_mask(ctx), start + 1)
    if f is None:
        return None, {"why": "never seated again"}
    d = cap_phi_inc(ctx)[start:f + 1]
    tm = turning(ctx, -1)[start:f + 1]
    hand = hand_on(ctx, CAP)[start:f + 1]
    rot = float(-d.sum())                      # NET clockwise turn (hole 3)
    # As drink_water (source/rubric.md, changes): 90 % of the thread's turn from h_free down to the cap's height at the
    # first seated frame (the seat tolerance lets f fire up to 10 % of the travel above h_seat)
    frac = float(np.clip((c["h_free"] - cap_rel(ctx)[f, 2]) / (c["h_free"] - c["h_seat"]), 0.0, 1.0))
    need = SCREW_FRAC * c["phi_eng"] * frac
    hf = float(hand[tm].mean()) if tm.any() else 0.0
    ok = rot >= need and hf >= TURN_HAND_FRAC
    return (f if ok else None), {"cw_deg": rot / DEG, "need_deg": need / DEG, "hand_frac": hf, "seated_frame": f}


def rescrew_start(ctx):
    return _after_all(ctx, ["E2", "E4"])


# ---- the pocket ---------------------------------------------------------------------------------------------------------
def pocket_local(ctx) -> np.ndarray:
    """(T, 3) the bottle's base centre in the pocket frame (axis foot on the floor's top, the pack's axes)."""
    def build():
        s = sc(ctx)
        pp, qp = K.obj_pose(ctx, PACK)
        pb, _ = K.obj_pose(ctx, BOT)
        return S.qinvrot(qp, pb - pp) - s.pk_c
    return ctx.memo("pocket_local", build)


def in_sleeve(ctx) -> np.ndarray:
    s = sc(ctx)
    loc = pocket_local(ctx)
    return (np.hypot(loc[:, 0], loc[:, 1]) <= s.pk_r) & (loc[:, 2] <= s.pk_depth) & (loc[:, 2] >= -0.005)


def in_pocket(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        loc = pocket_local(ctx)
        _, qp = K.obj_pose(ctx, PACK)
        _, qb = K.obj_pose(ctx, BOT)
        rel_tilt = S.axis_angle_between(qb, qp)
        return ((np.hypot(loc[:, 0], loc[:, 1]) <= s.pk_r - s.R_bot + POCKET_XY_TOL)
                & (loc[:, 2] <= POCKET_Z) & (loc[:, 2] >= -0.005) & (rel_tilt <= POCKET_TILT))
    return ctx.memo("in_pocket", build)


def pack_upright(ctx) -> np.ndarray:
    return K.tilt(ctx, PACK) <= PACK_UPRIGHT


def hands_off_bottle(ctx) -> np.ndarray:
    return ~K.touching(ctx, K.body_links(ctx), bottle_ents(ctx))


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    fs = [B.first_held(K.grasped_by(ctx, s, BOT).holds, ctx.hz, HOLD_S, 0) for s in ("R", "L")]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def e2(ctx):
    return unscrewed(ctx)[0]


def e4(ctx):
    st = _after_all(ctx, ["E2", "E3"])
    return None if st is None else B.first_true(n_in(ctx) >= WATER_IN * sc(ctx).target, st)


def e6(ctx):
    return screwed(ctx, rescrew_start(ctx))[0]


def e7(ctx):
    """In the pocket, upright, the pack upright, no hand on the bottle or lid and the bottle still for RELEASE_S, after
    the lid went back on (else after the fill, else after the first grasp); the base entered the sleeve while a body link
    touched the bottle (within ENTRY_TOUCH_S after it passed the rim: lowered in, not dropped; hole 7)."""
    st = next((ctx.event(e) for e in ("E6", "E4", "E1") if ctx.event(e) is not None), None)
    if st is None:
        return None
    ok = in_pocket(ctx) & pack_upright(ctx) & hands_off_bottle(ctx) & K.still(ctx, BOT)
    f = B.first_held(ok, ctx.hz, RELEASE_S, st + 1)
    if f is None:
        return None
    sl = in_sleeve(ctx)[:f + 1]
    outs = np.flatnonzero(~sl)
    entry = int(outs[-1]) + 1 if outs.size else 0
    n = B.n_frames(ENTRY_TOUCH_S, ctx.hz)
    body = K.touching(ctx, K.body_links(ctx), bottle_ents(ctx))[entry:min(f, entry + n) + 1]
    return f if body.any() else None


def e8(ctx):
    ok = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(ok, B.after(ctx.event("E7")))


EVENTS = [
    Event("E1", "Bottle grasped", e1, "either hand: thumb or palm opposing >= 2 fingers across the bottle, held >= 0.2 s"),
    Event("E2", "Lid off", e2, "the lid >= 5 mm above h_free, off the neck, after >= 80 % of the thread turn CCW (net) "
                               "with a hand on it"),
    Event("E3", "Faucet turned on by a hand", first_crossing(FAUCET, Q_ON, True, LEVER_ENTS, None),
          "lever >= 4 deg, a hand / forearm on the lever at the crossing or over the sweep"),
    Event("E4", "Water in the bottle", e4, "after E2 and E3: >= 10 % of the full count inside the bottle"),
    Event("E5", "Faucet turned off by a hand", first_crossing(FAUCET, Q_OFF, False, LEVER_ENTS, "E4"),
          "after E4: lever <= 2 deg (no flow), a hand / forearm on the lever at the crossing or over the sweep"),
    Event("E6", "Lid screwed back on", e6, "after E2 and E4: seated (drink_water E14) after >= 90 % of the turn CW (net) "
                                           "with a hand on it"),
    Event("E7", "Bottle in the side pocket", e7, "after E6 (else E4, E1): base on the pocket floor (<= 1 cm), within the "
                                                 "sleeve's clearance, <= 10 deg from the pack's axis, pack upright, no body on "
                                                 "the bottle or lid and the bottle still for 0.5 s; a body link on it within "
                                                 "0.3 s after its base passed the rim"),
    Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    f8 = ctx.event("E7")
    if not on or f8 is None or ctx.event("E6") is None:
        return ItemResult(0.0, {}, "The bottle never ended in the pocket with its lid back on (E6 / E7): the whole task "
                                   "was not done, no time to judge.")
    dt = (f8 - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to the bottle let go in the pocket: {dt:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_plaus(ctx):
    return K.check_plausibility([BOT, CAP, PACK, FAUCET], reach=(holder(ctx), ("onset", "E1"), "E1"))(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def check_upright_open(ctx):
    """The open bottle with water in it is kept upright: the peak tilt from E4 until the lid is back on (E6, else the
    end) on frames it holds >= 10 % of the full count."""
    f4 = ctx.event("E4")
    f6 = ctx.event("E6")
    hi = f6 if f6 is not None else ctx.T
    m = np.zeros(ctx.T, bool)
    m[f4:hi] = True
    m &= n_in(ctx) >= WATER_IN * sc(ctx).target
    if not m.any():
        return ItemResult(1.0, {}, "The open bottle held water on no frame after E4 (nothing to tip).")
    t = float(np.degrees(K.tilt(ctx, BOT)[m].max()))
    return ItemResult(B.ramp(t, UPRIGHT_FULL, UPRIGHT_ZERO), {"max_tilt_deg": t},
                      f"With water in it and the lid off, the bottle tilted at most {t:.0f} deg (full credit <= "
                      f"{UPRIGHT_FULL:.0f}, 0 at {UPRIGHT_ZERO:.0f}).")


def turning_window(ctx):
    return turning(ctx, +1) | turning(ctx, -1)


def check_cap_digits(ctx):
    m = turning_window(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "The lid was never turned on its thread.")
    RH, LH = K.hand("R"), K.hand("L")
    th = K.touching(ctx, RH.fingers["thumb"], CAP) | K.touching(ctx, LH.fingers["thumb"], CAP)
    fi = np.zeros(ctx.T, bool)
    for f_ in ("index", "middle", "ring", "little"):
        fi |= K.touching(ctx, RH.fingers[f_], CAP) | K.touching(ctx, LH.fingers[f_], CAP)
    v = float((m & th & fi).sum() / m.sum())
    return ItemResult(1.0 if v >= CAP_DIGIT_FRAC else 0.5 * v / CAP_DIGIT_FRAC, {"thumb_and_finger_frac": v},
                      f"While the lid turned, a thumb and a finger were on it {v:.0%} of the time (full credit >= "
                      f"{CAP_DIGIT_FRAC:.0%}: turned with the fingertips).")


def check_steady(ctx):
    m = turning_window(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "The lid was never turned on its thread.")
    on_r = (K.touching(ctx, K.hand("R").links, CAP) & m).sum()
    on_l = (K.touching(ctx, K.hand("L").links, CAP) & m).sum()
    other = "L" if on_r >= on_l else "R"
    st = K.touching(ctx, K.hand(other).links, K.obj_entities(ctx, BOT))
    v = float((m & st).sum() / m.sum())
    return ItemResult(float(min(1.0, v / STEADY_FRAC)), {"steady_frac": v, "steadying_hand": other},
                      f"While the lid turned, the other hand ({other}) held the bottle {v:.0%} of the time (full credit >= "
                      f"{STEADY_FRAC:.0%}).")


def grip_ratio(ctx) -> dict:
    s = sc(ctx)
    side = holder(ctx)
    sel = K.held_lifted(ctx, side, BOT, K.LIFT_M).holds
    if not sel.any():
        return {"ratio": None, "n_frames": 0, "side": side}
    p, _ = K.obj_pose(ctx, BOT)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    m = s.m_bot + n_in(ctx) * s.m_p
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -K.G]), axis=-1)
    F = K.force(ctx, K.hand(side).links, K.obj_entities(ctx, BOT))
    r = F[sel] / np.maximum(load[sel], 1e-6)
    return {"ratio": float(np.median(r)), "n_frames": int(sel.sum()), "side": side}


def check_grip(ctx):
    g = grip_ratio(ctx)
    if g["ratio"] is None:
        return ItemResult(0.0, g, "The bottle was never held up by one hand: grip / load not measured.")
    return ItemResult(K.band(g["ratio"], *GRIP_BAND), g,
                      f"Grip / load {g['ratio']:.1f} (sum of the {g['side']} hand's normal forces / (bottle + water) x "
                      f"|a - g|, median over {g['n_frames']} held frames; full credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 "
                      f"below {GRIP_BAND[0]} or above {GRIP_BAND[3]}).")


def check_drop(ctx):
    """Hole 19: the bottle may be parked; a miss is a frame on which it is neither grasped nor resting on a support
    (the counter, the basin, the pack) nor touched by the body. Window: its first lift to its last entry into the
    pocket's sleeve before E7 (the slide down the sleeve after the let-go is guided: text reading 5), else the end."""
    lift = B.first_true(K.lifted(ctx, BOT), 0)
    if lift is None:
        return ItemResult(0.0, {}, "The bottle was never lifted.")
    hi = ctx.T
    f7 = ctx.event("E7")
    if f7 is not None:
        outs = np.flatnonzero(~in_sleeve(ctx)[:f7 + 1])
        hi = int(outs[-1]) + 1 if outs.size else f7
    ents = K.obj_entities(ctx, BOT)
    rest = K.touching(ctx, ents, K.support_entities(ctx) + [PACK], threshold=K.OBJ_TOUCH_N)
    free = ~(held(ctx) | rest | K.touching(ctx, K.body_links(ctx), bottle_ents(ctx)))
    longest, run = 0, 0
    for v in free[lift:hi]:
        run = run + 1 if v else 0
        longest = max(longest, run)
    t = longest / ctx.hz
    return ItemResult(B.ramp(t, DROP_FULL, DROP_ZERO), {"longest_free_s": t},
                      f"From the first lift to the pocket the bottle is held, touched or resting except for at most "
                      f"{t:.2f} s in a row (full credit <= {DROP_FULL} s, 0 at {DROP_ZERO} s).")


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) NET force the links exert on `ents` (sum of force x normal into ents; hole 2; kettle_fill's)."""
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


def check_lever_force(ctx):
    fs = [f for f in (ctx.event("E3"), ctx.event("E5")) if f is not None]
    if not fs:
        return ItemResult(0.0, {}, "The faucet was never worked by a hand (E3 / E5).")
    F = net_force(ctx, LEVER_ENTS, actors(ctx))
    w = B.n_frames(0.3, ctx.hz)
    pk = max(float(np.linalg.norm(F[max(0, f - w):f + w + 1], axis=1).max()) for f in fs)
    return ItemResult(B.ramp(pk, LEVER_FULL, LEVER_ZERO), {"peak_net_N": pk},
                      f"Peak net hand force on the faucet lever around turning it on / off: {pk:.1f} N (full credit <= "
                      f"{LEVER_FULL:.0f} N, 0 at {LEVER_ZERO:.0f} N; it needs ~5 N).")


def check_pocket_force(ctx):
    """Hole 21: the peak net pack-on-bottle force from SETDOWN_WIN_S before the landing (the first frame of the
    bottle-pack contact run that ends at E7) to SETDOWN_WIN_S after E7."""
    f7 = ctx.event("E7")
    on = K.touching(ctx, K.obj_entities(ctx, BOT), PACK, threshold=K.OBJ_TOUCH_N)
    a = f7
    while a > 0 and on[a - 1]:
        a -= 1
    nw = B.n_frames(SETDOWN_WIN_S, ctx.hz)
    F = net_force(ctx, K.obj_entities(ctx, BOT), [PACK])[max(0, a - nw):f7 + nw + 1]
    pk = float(np.linalg.norm(F, axis=1).max()) if len(F) else 0.0
    return ItemResult(B.ramp(pk, POCKET_F_FULL, POCKET_F_ZERO), {"peak_net_N": pk, "landing_frame": int(a)},
                      f"Peak net pack-on-bottle force from the landing ({ctx.fmt_t(a)}) to {SETDOWN_WIN_S:.1f} s after the "
                      f"let-go ({ctx.fmt_t(f7)}): {pk:.1f} N (full credit <= {POCKET_F_FULL:g} N, 0 at {POCKET_F_ZERO:g} N).")


def check_unscrew(ctx):
    f, info = unscrewed(ctx)
    if f is not None:
        return ItemResult(1.0, info, f"The lid came off at {ctx.fmt_t(f)} after {info['ccw_deg']:.0f} deg of "
                                     f"counter-clockwise turn with a hand on it {info['hand_frac']:.0%} of the time.")
    if info.get("off_frame") is None:
        return ItemResult(0.0, info, "The lid never came off the neck.")
    return ItemResult(0.0, info, f"The lid came off but was not unscrewed by hand: {info['ccw_deg']:.0f} deg CCW (needs "
                                 f"{UNSCREW_FRAC:.0%} of the thread's turn) with a hand on it {info['hand_frac']:.0%} of "
                                 f"the turning time (needs {TURN_HAND_FRAC:.0%}).")


def check_screw(ctx):
    f, info = screwed(ctx, rescrew_start(ctx))
    end = bool(seated_mask(ctx)[-1])
    if f is not None and end:
        return ItemResult(1.0, info, f"The lid was screwed back on and seated at {ctx.fmt_t(f)} after {info['cw_deg']:.0f} "
                                     f"deg clockwise (needs {info['need_deg']:.0f}) and is still tight at the end.")
    if f is not None:
        return ItemResult(0.0, info, "The lid was screwed back on but is not seated at the end.")
    if "cw_deg" in info:
        return ItemResult(0.0, info, f"The lid was seated but not screwed on: {info['cw_deg']:.0f} deg clockwise (needs "
                                     f"{info['need_deg']:.0f}) with a hand on it {info['hand_frac']:.0%} of the turning time.")
    return ItemResult(0.0, info, f"The lid was not screwed back on after the fill ({info['why']}).")


def check_fill(ctx):
    s = sc(ctx)
    n = float(n_in(ctx)[-1])
    v = n * s.v_p / s.V
    score = float(np.clip((v - ZERO_FRAC) / (FULL_FRAC - ZERO_FRAC), 0.0, 1.0))
    return ItemResult(score, {"count": n, "fill_frac": v},
                      f"At the end the bottle holds {n:.0f} water particles = {v:.0%} of its volume to the mouth "
                      f"({n * s.v_p * 1e3:.2f} L of {s.V * 1e3:.2f} L); full credit >= {FULL_FRAC:.0%}, 0 at {ZERO_FRAC:.0%}.")


def check_faucet_off(ctx):
    f = ctx.event("E5")
    q = float(q_of(ctx, FAUCET)[-1])
    ok = f is not None and q <= Q_OFF
    return ItemResult(float(ok), {"q_end_deg": q / DEG},
                      f"Faucet turned off by a hand at {ctx.fmt_t(f)} and off at the end ({q / DEG:.1f} deg)." if ok else
                      f"The faucet is not turned off by a hand after the fill and left off (E5 "
                      f"{'missing' if f is None else 'found'}; lever at {q / DEG:.1f} deg at the end).")


def check_in_pocket(ctx):
    f7 = ctx.event("E7")
    parts = {"in the pocket (E7)": f7 is not None, "still in the pocket at the end": bool(in_pocket(ctx)[-1]),
             "no hand on it at the end": bool(hands_off_bottle(ctx)[-1]), "pack upright at the end": bool(pack_upright(ctx)[-1])}
    ok = all(parts.values())
    return ItemResult(float(ok), parts, "The bottle stands in the side pocket on its own at the end." if ok else
                      "Not in the side pocket on its own at the end: " + ", ".join(k for k, v in parts.items() if not v) +
                      " failed.")


def check_spill(ctx):
    s = sc(ctx)
    rel = float(n_released(ctx)[-1])
    out = max(0.0, rel - float(n_in(ctx)[-1]))
    frac = out / s.target
    return ItemResult(B.ramp(frac, SPILL_FULL, SPILL_ZERO), {"outside": out, "released": rel, "full_count": s.target},
                      f"{out:.0f} water particles released by the faucet ended outside the bottle = {frac:.0%} of a full "
                      f"bottle (full credit <= {SPILL_FULL:.0%}, 0 at {SPILL_ZERO:.0%}).")


G2, G3, G4, G7 = (K.gate_event("E2", "lid unscrewed"), K.gate_event("E3", "faucet turned on"),
                  K.gate_event("E4", "water in the bottle"), K.gate_event("E7", "bottle in the pocket"))

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 6,
         K.check_order([("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E4", "<", "E6"), ("E6", "<", "E7"),
                        ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Bottle", "The open bottle with water in it is kept upright", 3, check_upright_open,
         gate=G4, gate_label="E4"),
    Item("M6", "motion", "Hands", "\"Both hands then return to the lap\"", 4, check_home, gate=G7, gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Fingertips", "The lid is turned with the fingertips (a thumb and a finger on it)", 5,
         check_cap_digits),
    Item("C2", "contact", "Other hand", "The other hand holds the bottle while the lid turns", 5, check_steady),
    Item("C3", "contact", "All links", "Only the hands (and forearms on the counter / pack) touch things", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The grip force on the bottle is person-like", 4, check_grip),
    Item("C5", "contact", "Hands", "The bottle is never dropped between its lift and the pocket", 5, check_drop),
    Item("C6", "contact", "Hand", "The faucet lever is worked with a person-like force", 2, check_lever_force),
    Item("C7", "contact", "Bottle", "The bottle is lowered into the pocket gently", 3, check_pocket_force,
         gate=G7, gate_label="E7"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Lid", "The lid is unscrewed", 5, check_unscrew),
    Item("X2", "manipulation", "Faucet", "The faucet is turned on by a hand", 3,
         K.check_event("E3", "Turned on at {t}.", "The faucet was not turned on by a hand (E3 not detected).")),
    Item("X3", "manipulation", "Water", "**The bottle ends full** (the success criterion)", 12, check_fill,
         gate=G4, gate_label="E4"),
    Item("X4", "manipulation", "Faucet", "The faucet is turned off again", 4, check_faucet_off, gate=G3, gate_label="E3"),
    Item("X5", "manipulation", "Lid", "**The lid is screwed back on tight** (the success criterion)", 7, check_screw,
         gate=G2, gate_label="E2"),
    Item("X6", "manipulation", "Bottle", "**The bottle sits in the side pocket** (the success criterion)", 10,
         check_in_pocket),
    Item("X7", "manipulation", "Water", "Little water is spilled", 4, check_spill, gate=G4, gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="bottle_backpack", title="Fill a water bottle and pack it in a backpack", items=list(ITEMS),
                  events=list(EVENTS))
