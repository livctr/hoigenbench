"""kettle_fill (ADL-053) rubric: lift the kettle off its base, open the lid, fill it at the faucet to the MAX line, turn
the water off, close the lid, return it to the base, switch it on (source/rubric.md; text.md).

100 = Motion 25 + Contact 30 + Manipulation 45. Either hand may play every role (AUTHORING 14.1; the ADL names no hand).
Mechanism crossings (lid open / shut, faucet on / off, switch on) need a hand or forearm on the moving part within
0.1 s of the crossing or on >= 50 % of the sweep. The water is re-counted from the particles (never from the
emitter's extras); "on the base" is recomputed from the kettle's logged pose and the base's constants. Chain policy:
E6 (water in the kettle, >= 25 % of the MAX volume) opens the second half; the AMOUNT is scored by X4 alone (no cliff
at the MAX line). Manner items (grip, handle, forces, path, time) never gate an event.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
KET, LID, SW, BASE = "kettle", "kettle_lid", "kettle_switch", "kettle_base"
FAUCET = "faucet"
LEVER_ENTS = ["faucet", "faucet_lever"]           # the lever's grip and hub (not the mount / spout)

# ---- thresholds (source/rubric.md section 5) -----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): lifted 3 cm over its start, off its base
CROSS_S = 0.1                 # chosen (crossing rule): a hand on the moving part within 0.1 s of the crossing
SWEEP_FRAC = 0.5              # chosen (crossing rule): ... or on >= 50 % of the sweep
LID_OPEN = 60 * DEG           # chosen: the lid stands clear of a stream into the opening's centre (text reading 2)
LID_SHUT = 5 * DEG            # chosen: "closed" within 5 deg of the stop (text reading 6)
Q_ON = 4 * DEG                # chosen: 2 deg over the faucet's 2 deg dead band (faucet_emitter q_dead, chosen)
Q_OFF = 2 * DEG               # derived: the faucet_emitter dead band (no flow at or below it)
WATER_IN = 0.25               # chosen: E6 = >= 25 % of the MAX-line count inside (water has gone in)
FILL_BAND = (0.70, 0.92, 1.08, 1.30)   # chosen: fill / MAX-line count (by-eye filling to a line; text reading 4)
SEAT_XY, SEAT_Z, SEAT_TILT = 0.020, 0.003, 10 * DEG   # chosen (a11_kettle seat_* constants; text reading 7)
TOUCHDOWN_S = 0.1             # chosen (AUTHORING 14 hole 7; set-down rule): a hand on the kettle within 0.1 s of its touchdown
HANDLE_X = 0.065              # derived: kettle-frame x beyond the hull (0.053 m) and before the handle's inner face
                              # (0.082 m) = a contact on the handle or its posts (a11_kettle geometry)
HANDLE_FULL, HANDLE_ZERO = 0.8, 0.3    # chosen: share of the holding hand's contacts on the handle
DROP_FULL, DROP_ZERO = 0.1, 0.5        # chosen: longest time the kettle is neither held nor resting (s)
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate: ~15-20 s for a person (reach 1 s, lift + lid 3 s, fill 0.5 L at
                                       # 114 mL/s 4.4 s, lever 2 x 1.5 s, lid 1 s, return 2 s, switch 1 s) + margin / chosen
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived 4.5-6.2 (the grip-load v2, AUTHORING 7.4) / chosen 0-points
SETDOWN_FULL, SETDOWN_ZERO = 25.0, 60.0   # chosen: peak kettle-base force (~2.5x / 6x the full kettle's ~10.5 N)
SWITCH_FULL, SWITCH_ZERO = 10.0, 25.0  # derived (rig: snaps at 2.8 N; x 2.5-3.9 key-press overshoot, Armstrong 1994,
                                       # as tv_remote C4) / chosen 25 N
LEVER_FULL, LEVER_ZERO = 15.0, 40.0    # derived (rig: 0.38 N m breakaway = ~4.7 N at the 80 mm grip centre; x ~3) / chosen
SPILL_FULL, SPILL_ZERO = 0.10, 0.40    # chosen: share of the released water outside the kettle at the end
HOME_FULL, HOME_ZERO = 0.05, 0.20      # chosen (as drink_water / tv_remote M8)

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [KET, LID, SW, BASE, "faucet", "faucet_lever", "faucet_mount", "faucet_spout", "table:top", "water"],
           "forearms": ["table:top", "water", KET, LID]}


# ---- scene + signals -------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        k = C["objects"][KET]
        self.prof = Profile(k["interior_profile"])
        self.V_max = float(k["V_max"])
        self.base_xy = np.asarray(k["base"]["pos"], float)[:2]
        self.base_top = float(k["base"]["top_z"])
        self.on_q = float(k["switch"]["on_q"])
        self.mass = float(k["mass"])
        pt = C.get("particles") or C["objects"][FAUCET]["particles"]
        self.v_p = float(pt["v_p"])
        self.m_p = float(pt.get("mass_each", 1000.0 * self.v_p))
        self.target = int(math.ceil(self.V_max / self.v_p))
        lo, hi = C["objects"][FAUCET]["emitter"]["reservoir"]["box_world"]
        self.res_lo, self.res_hi = np.asarray(lo, float), np.asarray(hi, float)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def actors(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links) + K.body_group("forearms")


def hand_links(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def q_of(ctx, key: str) -> np.ndarray:
    return K.joint_q(ctx, key, key=f"{key}_q")


def particles(ctx):
    P = ctx.log.arrays.get("particles")
    return None if P is None or np.size(P) == 0 else np.asarray(P, np.float64)


def n_in(ctx) -> np.ndarray:
    """(T,) water particles inside the kettle's interior."""
    def build():
        P = particles(ctx)
        if P is None:
            return np.zeros(ctx.T)
        p, q = K.obj_pose(ctx, KET)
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


def seated(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, KET)
        xy = np.linalg.norm(p[:, :2] - s.base_xy, axis=1) <= SEAT_XY
        z = np.abs(p[:, 2] - s.base_top) <= SEAT_Z
        return xy & z & (K.tilt(ctx, KET) <= SEAT_TILT)
    return ctx.memo("seated", build)


def grasp_any(ctx) -> np.ndarray:
    return ctx.memo("grasp_any", lambda: K.grasped_by(ctx, "R", KET).holds | K.grasped_by(ctx, "L", KET).holds)


def holder(ctx) -> str:
    """The hand whose grasp fired E2 (R if none)."""
    def build():
        fr = {s: B.first_held(K.grasped_by(ctx, s, KET).holds, ctx.hz, HOLD_S, 0) for s in ("R", "L")}
        got = {s: f for s, f in fr.items() if f is not None}
        return min(got, key=got.get) if got else "R"
    return ctx.memo("holder", build)


def crossings(ctx, q: np.ndarray, thr: float, up: bool, ents, start: int | None) -> list[int]:
    """Frames >= start where q crosses thr (upward if up) with a hand / forearm on `ents` within CROSS_S of the
    crossing or on >= SWEEP_FRAC of the sweep (from the last frame on the other side of the sweep's start level)."""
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


def _after_all(ctx, evs) -> int | None:
    fs = [ctx.event(e) for e in evs]
    return None if any(f is None for f in fs) else max(fs) + 1


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = K.table_top(ctx)
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        m |= K.link_pose(ctx, K.hand(s).palm)[0][:, 2] > z
    return B.first_true(m, 0)


def e2(ctx):
    return B.first_held(K.grasped_by(ctx, holder(ctx), KET).holds, ctx.hz, HOLD_S, 0)


def e3(ctx):
    return B.first_true(K.held_lifted(ctx, holder(ctx), KET, LIFT_M).holds, B.after(ctx.event("E2")))


def e6(ctx):
    st = _after_all(ctx, ["E4", "E5"])
    return None if st is None else B.first_true(n_in(ctx) >= WATER_IN * sc(ctx).target, st)


def e9(ctx):
    """After E6: the kettle upright and still on its base, and a hand on it within 0.1 s of the touchdown (the first
    frame of that seated run): set down by the hand that carries it, not slid, tossed or moved by nothing (hole 7)."""
    st = B.after(ctx.event("E6"))
    if st is None:
        return None
    sm = seated(ctx)
    ok = sm & K.still(ctx, KET)
    hand_on = K.touching(ctx, hand_links(ctx), [KET, LID])
    w = B.n_frames(TOUCHDOWN_S, ctx.hz)
    f = B.first_true(ok, st)
    while f is not None:
        f0 = f
        while f0 > 0 and sm[f0 - 1]:
            f0 -= 1
        if hand_on[max(0, f0 - w):f0 + w + 1].any():
            return f
        end = f
        while end < ctx.T and sm[end]:
            end += 1
        f = B.first_true(ok, end) if end < ctx.T else None
    return None


def e10(ctx):
    f = ctx.event("E9")
    if f is None:
        return None
    off = ~K.touching(ctx, hand_links(ctx), [KET, LID])
    return B.first_held(off, ctx.hz, HOLD_S, f + 1)


def e11(ctx):
    st = B.after(ctx.event("E6"))
    cr = crossings(ctx, q_of(ctx, SW), sc(ctx).on_q, True, [SW], st)
    ok = [f for f in cr if seated(ctx)[f]]
    return ok[0] if ok else None


def e12(ctx):
    a = [ctx.event("E10"), ctx.event("E11")]
    if any(f is None for f in a):
        return None
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(m, max(a) + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the counter top"),
    Event("E2", "Kettle grasped", e2, "a hand: thumb or palm opposing >= 2 fingers across the kettle, held >= 0.2 s"),
    Event("E3", "Kettle lifted off its base", e3, "after E2: that hand alone holds it >= 3 cm up, off every support"),
    Event("E4", "Lid opened by a hand", first_crossing(LID, LID_OPEN, True, [LID], None),
          "lid >= 60 deg, a hand / forearm on the lid at the crossing (+-0.1 s) or on >= 50 % of the sweep"),
    Event("E5", "Faucet turned on by a hand", first_crossing(FAUCET, Q_ON, True, LEVER_ENTS, None),
          "lever >= 4 deg (over the 2 deg dead band), a hand / forearm on the lever at the crossing or over the sweep"),
    Event("E6", "Water in the kettle", e6, "after E4 and E5: >= 25 % of the MAX-line count inside the kettle"),
    Event("E7", "Faucet turned off by a hand", first_crossing(FAUCET, Q_OFF, False, LEVER_ENTS, "E6"),
          "after E6: lever back to <= 2 deg (no flow), a hand on the lever at the crossing or over the sweep"),
    Event("E8", "Lid closed by a hand", first_crossing(LID, LID_SHUT, False, [LID], "E6"),
          "after E6: lid <= 5 deg, a hand / forearm on the lid at the crossing or over the sweep"),
    Event("E9", "Kettle back on its base", e9, "after E6: upright (<= 10 deg) on the base (centre <= 2 cm, height <= 3 mm), "
          "still, a hand on it within 0.1 s of the touchdown"),
    Event("E10", "Kettle let go", e10, "after E9: no hand on the kettle or its lid for >= 0.2 s (the switch may be touched)"),
    Event("E11", "Switched on by a hand", e11, "after E6: switch >= 10 deg, a hand on the switch at the crossing or over the "
          "sweep, the kettle on its base at that frame"),
    Event("E12", "Hands home", e12, "after E10 and E11: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [K.onset(ctx, s) for s in ("R", "L")]
    on = [f for f in on if f is not None]
    f1 = ctx.event("E11")
    if not on or f1 is None:
        return ItemResult(0.0, {}, "The kettle was never switched on after filling (E11): no time to judge.")
    dt = (f1 - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to switching on: {dt:.1f} s (full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def check_plaus(ctx):
    return K.check_plausibility([KET, FAUCET], reach=(holder(ctx), ("onset", "E2"), "E2"))(ctx)


def check_path(ctx):
    return K.check_path_ratio(holder(ctx), "E2")(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def check_drop(ctx):
    sl = ctx.window("E3", "E9")
    if sl is None:
        return ItemResult(0.0, {}, "The kettle was never lifted and returned (E3 / E9).")
    sup = K.support_entities(ctx) + [BASE]
    rest = K.touching(ctx, K.obj_entities(ctx, KET), sup, threshold=K.OBJ_TOUCH_N)
    free = ~(grasp_any(ctx) | rest)
    seg = free[sl]
    longest, run = 0, 0
    for v in seg:
        run = run + 1 if v else 0
        longest = max(longest, run)
    t = longest / ctx.hz
    return ItemResult(B.ramp(t, DROP_FULL, DROP_ZERO), {"longest_free_s": t},
                      f"Between lift and return the kettle is held or resting on a surface except for at most {t:.2f} s "
                      f"in a row (full credit <= {DROP_FULL} s, 0 at {DROP_ZERO} s).")


def grip_ratio(ctx) -> dict:
    s = sc(ctx)
    side = holder(ctx)
    sel = K.held_lifted(ctx, side, KET, LIFT_M).holds
    if not sel.any():
        return {"ratio": None, "n_frames": 0}
    p, _ = K.obj_pose(ctx, KET)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    m = s.mass + n_in(ctx) * s.m_p
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -K.G]), axis=-1)
    F = K.force(ctx, K.hand(side).links, K.obj_entities(ctx, KET))
    r = F[sel] / np.maximum(load[sel], 1e-6)
    return {"ratio": float(np.median(r)), "n_frames": int(sel.sum()), "side": side}


def check_grip(ctx):
    g = grip_ratio(ctx)
    if g["ratio"] is None:
        return ItemResult(0.0, g, "The kettle was never held up by one hand: grip / load not measured.")
    return ItemResult(K.band(g["ratio"], *GRIP_BAND), g,
                      f"Grip / load {g['ratio']:.1f} (sum of the {g['side']} hand's normal forces / (kettle + water) x "
                      f"|a - g|, median over {g['n_frames']} held frames; full credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 "
                      f"below {GRIP_BAND[0]} or above {GRIP_BAND[3]}).")


def check_handle(ctx):
    side = holder(ctx)
    sel = K.held_lifted(ctx, side, KET, LIFT_M).holds
    if not sel.any():
        return ItemResult(0.0, {}, "The kettle was never held up by one hand: no handle grasp to judge.")
    p, q = K.obj_pose(ctx, KET)
    on, tot = np.zeros(ctx.T), np.zeros(ctx.T)
    for l in K.hand(side).links:
        pt = ctx.ct.point(l, KET)
        has = ~np.isnan(pt[:, 0])
        if not has.any():
            continue
        loc = S.qinvrot(q, np.where(has[:, None], pt, p) - p)
        tot += has
        on += has & (loc[:, 0] >= HANDLE_X)
    share = float(np.sum(on[sel]) / max(np.sum(tot[sel]), 1))
    return ItemResult(B.ramp(share, HANDLE_FULL, HANDLE_ZERO), {"handle_share": share},
                      f"While holding the kettle up, {share:.0%} of the hand's contacts are on the handle (full credit >= "
                      f"{HANDLE_FULL:.0%}, 0 at {HANDLE_ZERO:.0%}).")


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


def peak_near(F, frames, ctx, win_s):
    w = B.n_frames(win_s, ctx.hz)
    vals = [float(np.linalg.norm(F[max(0, f - w):f + w + 1], axis=1).max()) for f in frames if f is not None]
    return max(vals) if vals else None


def check_switch_force(ctx):
    f = ctx.event("E11")
    if f is None:
        return ItemResult(0.0, {}, "No valid switch press (E11): no press force to judge.")
    pk = peak_near(net_force(ctx, [SW], hand_links(ctx)), [f], ctx, 0.15)
    return ItemResult(B.ramp(pk, SWITCH_FULL, SWITCH_ZERO), {"peak_net_N": pk},
                      f"Peak net hand force on the switch around the press: {pk:.1f} N (full credit <= {SWITCH_FULL:.0f} N, "
                      f"0 at {SWITCH_ZERO:.0f} N; it snaps on at ~2.8 N).")


def check_lever_force(ctx):
    fs = [ctx.event("E5"), ctx.event("E7")]
    if all(f is None for f in fs):
        return ItemResult(0.0, {}, "The faucet was never worked by a hand (E5 / E7).")
    pk = peak_near(net_force(ctx, LEVER_ENTS, actors(ctx)), fs, ctx, 0.3)
    return ItemResult(B.ramp(pk, LEVER_FULL, LEVER_ZERO), {"peak_net_N": pk},
                      f"Peak net hand force on the faucet lever around turning it on / off: {pk:.1f} N (full credit <= "
                      f"{LEVER_FULL:.0f} N, 0 at {LEVER_ZERO:.0f} N; it needs ~5 N).")


def check_fill(ctx):
    s = sc(ctx)
    n = float(n_in(ctx)[-1])
    r = n / s.target
    return ItemResult(K.band(r, *FILL_BAND), {"count": n, "target": s.target, "ratio": r},
                      f"At the end the kettle holds {n:.0f} water particles = {r:.0%} of the MAX line ({s.target}; "
                      f"{n * s.v_p * 1e3:.2f} L of {s.V_max * 1e3:.2f} L); full credit {FILL_BAND[1]:.0%}-{FILL_BAND[2]:.0%}, "
                      f"0 below {FILL_BAND[0]:.0%} or above {FILL_BAND[3]:.0%}.")


def check_faucet_off(ctx):
    f = ctx.event("E7")
    q = float(q_of(ctx, FAUCET)[-1])
    ok = f is not None and q <= Q_OFF
    return ItemResult(float(ok), {"q_end_deg": q / DEG},
                      f"Faucet turned off by a hand at {ctx.fmt_t(f)} and off at the end ({q / DEG:.1f} deg)." if ok else
                      f"The faucet is not turned off by a hand after the fill and left off (E7 {'missing' if f is None else 'found'}; "
                      f"lever at {q / DEG:.1f} deg at the end).")


def check_lid_shut(ctx):
    f = ctx.event("E8")
    q = float(q_of(ctx, LID)[-1])
    ok = f is not None and q <= LID_SHUT
    return ItemResult(float(ok), {"q_end_deg": q / DEG},
                      f"Lid closed by a hand at {ctx.fmt_t(f)} and shut at the end ({q / DEG:.1f} deg)." if ok else
                      f"The lid is not closed by a hand after the fill and shut at the end (E8 {'missing' if f is None else 'found'}; "
                      f"lid at {q / DEG:.0f} deg at the end).")


def check_on_base(ctx):
    f9, f10 = ctx.event("E9"), ctx.event("E10")
    end_seat = bool(seated(ctx)[-1])
    end_off = not bool(K.touching(ctx, hand_links(ctx), [KET, LID])[-1])
    parts = {"returned (E9)": f9 is not None, "let go (E10)": f10 is not None, "on the base at the end": end_seat,
             "hands off at the end": end_off}
    sc_ = 1.0 if all(parts.values()) else 0.0
    return ItemResult(sc_, parts, "Kettle back on its base, let go, still there at the end." if sc_ else
                      "Not back on its base on its own at the end: " + ", ".join(k for k, v in parts.items() if not v) + " failed.")


def check_switch_on(ctx):
    f = ctx.event("E11")
    q = float(q_of(ctx, SW)[-1])
    ok = f is not None and q >= sc(ctx).on_q and bool(seated(ctx)[-1])
    return ItemResult(float(ok), {"q_end_deg": q / DEG},
                      f"Switched on by a hand at {ctx.fmt_t(f)}, on its base and still on at the end." if ok else
                      f"Not switched on by a hand on its base after filling, or not on at the end (E11 "
                      f"{'missing' if f is None else 'found'}; switch {q / DEG:.0f} deg; on base {bool(seated(ctx)[-1])}).")


def check_spill(ctx):
    rel = float(n_released(ctx)[-1])
    if rel <= 0:
        return ItemResult(0.0, {}, "No water was released.")
    out = max(0.0, rel - float(n_in(ctx)[-1])) / rel
    return ItemResult(B.ramp(out, SPILL_FULL, SPILL_ZERO), {"spilled_frac": out, "released": rel},
                      f"{out:.0%} of the {rel:.0f} particles of water released ended up outside the kettle (full credit "
                      f"<= {SPILL_FULL:.0%}, 0 at {SPILL_ZERO:.0%}).")


G3, G4, G5, G6, G10 = (K.gate_event("E3", "kettle lifted"), K.gate_event("E4", "lid opened"),
                       K.gate_event("E5", "faucet turned on"), K.gate_event("E6", "water in the kettle"),
                       K.gate_event("E10", "kettle let go on its base"))

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 7,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E4", "<", "E6"), ("E5", "<", "E6"), ("E6", "<", "E7"),
                        ("E6", "<", "E8"), ("E8", "<", "E9"), ("E9", "<", "E11"), ("E10", "<", "E12"),
                        ("E11", "<", "E12")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Hand", "The hand reaches toward the kettle", 2, check_path),
    Item("M6", "motion", "Hands", "\"Both hands then return to the lap\"", 4, check_home, gate=G10, gate_label="E10"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "The kettle is never dropped between lift and return", 8, check_drop, gate=G3,
         gate_label="E3"),
    Item("C2", "contact", "Hand", "The grip force on the kettle is person-like", 4, check_grip),
    Item("C3", "contact", "All links", "Only the hands touch the kettle, faucet and counter; nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The kettle is held \"by its handle\"", 4, check_handle),
    Item("C5", "contact", "Kettle", "The kettle is set down gently on its base", 3,
         K.check_force_cap([KET], [BASE], "E9", SETDOWN_FULL, SETDOWN_ZERO, what="kettle-base force")),
    Item("C6", "contact", "Hand", "The switch is pressed with a person-like force", 3, check_switch_force),
    Item("C7", "contact", "Hand", "The faucet lever is worked with a person-like force", 2, check_lever_force),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Kettle", "The kettle is lifted off its base by a hand", 5,
         K.check_event("E3", "Lifted off the base at {t}.", "Never lifted off its base in a grasp (E3).")),
    Item("X2", "manipulation", "Lid", "The lid is flipped open by a hand", 4,
         K.check_event("E4", "Lid opened by a hand at {t}.", "The lid was never opened by a hand (E4).")),
    Item("X3", "manipulation", "Faucet", "The faucet is turned on by a hand", 4,
         K.check_event("E5", "Faucet turned on by a hand at {t}.", "The faucet was never turned on by a hand (E5).")),
    Item("X4", "manipulation", "Water", "The kettle is filled to the MAX line", 10, check_fill,
         gate=K.gate_all(G3, G4, G5), gate_label="E3 & E4 & E5"),
    Item("X5", "manipulation", "Faucet", "The faucet is turned off again", 4, check_faucet_off, gate=G5, gate_label="E5"),
    Item("X6", "manipulation", "Lid", "The lid is closed", 4, check_lid_shut, gate=G4, gate_label="E4"),
    Item("X7", "manipulation", "Kettle", "The kettle is back on its base", 6, check_on_base, gate=G3, gate_label="E3"),
    Item("X8", "manipulation", "Switch", "The kettle is switched on on its base", 6, check_switch_on),
    Item("X9", "manipulation", "Water", "Little water is spilled", 2, check_spill, gate=G6, gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="kettle_fill", title="Fill an electric kettle and turn it on", items=list(ITEMS),
                  events=list(EVENTS))
