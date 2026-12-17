"""pet_water_bowl (ADL-090) rubric: pick up the pet's water bowl from its mat, dump the old water into the sink, fill it
at the faucet, turn the water off, set it back on the mat without spilling (source/rubric.md; text.md).

100 = Motion 25 + Contact 30 + Manipulation 45. Either hand, or both, may hold the bowl and either hand may work the
faucet (AUTHORING 14.1; the ADL names no hand). The water is counted from the particles: the OLD water (the 28
particles resting in the bowl at the start, objects.faucet.old_water) and the NEW water (released by the faucet,
counted out of its sealed reservoir), never from the emitter's extras. Faucet crossings need a hand or forearm on the
lever within 0.1 s or on >= 50 % of the sweep (kettle_fill's rule). Chain policy: the dump (E4) is scored by X2 and ordered by
M1 but gates nothing (filling does not physically need it); E6 (new water in the bowl) opens the second half; the
AMOUNT is scored by X4 alone (a band, no cliff). Manner items (forces, path, time) never gate an event.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BOWL, MAT, FAUCET = "bowl", "mat", "faucet"
LEVER_ENTS = ["faucet", "faucet_lever"]           # the lever's grip and hub (not the mount / spout)

# ---- thresholds (source/rubric.md section 5) -----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): held / let go for >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): lifted 3 cm over its start, off every support
CROSS_S = 0.1                 # chosen (kettle_fill's crossing rule)
SWEEP_FRAC = 0.5              # chosen (kettle_fill's crossing rule)
Q_ON = 4 * DEG                # chosen: 2 deg over the faucet's 2 deg dead band (faucet_emitter q_dead, chosen)
Q_OFF = 2 * DEG               # derived: the faucet_emitter dead band (no flow at or below it)
DUMP_FRAC = 0.8               # chosen: E4 = >= 80 % of the old water in the sink basin
DUMP_TOUCH_S = 1.0            # chosen: a hand on the bowl in the 1 s before the dump completes (poured, not knocked away)
DUMP_BAND = (0.3, 0.8)        # chosen: X2 ramps the share of old water in the basin at the end (0 at 30 %, full at 80 %)
WATER_IN = 0.25               # chosen: E6 = new water >= 25 % of the 'full' count inside the bowl
FULL_FRAC = 0.75              # chosen: 'full' = 75 % of the brim volume (a pet bowl is not filled to the brim; the
                              # count n_full = 0.75 V_brim / v_p is the fakes' and the rig's target)
FILL_BAND = (0.40, 0.60, 0.90, 1.02)   # chosen: water in the bowl / brim volume at the end (text reading 4)
MAT_TILT = 10 * DEG           # chosen: "back on the mat" upright within 10 deg (text reading 6)
MAT_Z = 0.004                 # chosen: the bowl's base within 4 mm of the mat's top (resting on it)
TOUCHDOWN_S = 0.1             # chosen (AUTHORING 14 hole 7; kettle_fill's set-down rule, E9)
DROP_FULL, DROP_ZERO = 0.1, 0.5        # chosen (kettle_fill C1): longest time the bowl is neither held nor resting (s)
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate: ~16 s for a person (reach 1, lift 1, to the sink 1.5, dump 2, under the
                                       # spout 1, lever 1, fill 0.34 L at 114 mL/s 3, off 1, back 2, set down 1, home 1.5)
                                       # + margin / chosen 0 at 2x
CRUSH_FULL, CRUSH_ZERO = 25.0, 67.0    # derived: rim cantilever grip (AUTHORING 7.4) m g (2r/a - 1) with r 69 mm (rim) and
                                       # a ~30 mm (estimate: thumb-finger span on a wall) = 3.6 x the 4.5-6.2 band -> <= 22-25;
                                       # 0 at 3x 22 (the crushing rule 3 x the band's top) / chosen
SETDOWN_FULL, SETDOWN_ZERO = 12.0, 28.0   # chosen: peak bowl-mat force (~2.5x / 6x the full bowl's ~4.8 N; kettle_fill C5's ratios)
LEVER_FULL, LEVER_ZERO = 15.0, 40.0    # derived (kettle_fill C7: 0.38 N m breakaway = ~4.7 N at the grip centre; x ~3) / chosen
MAT_FULL, MAT_ZERO = 0.02, 0.06        # chosen: the mat's displacement at the end (m)
SPILL_FULL, SPILL_ZERO = 0.03, 0.15    # chosen: share of all the water (old + released) outside the bowl and the basin
HOME_FULL, HOME_ZERO = 0.05, 0.20      # chosen (as drink_water / tv_remote M8)

ALLOWED = {"pelvis": ["chair", "water"], "legs": ["chair", "floor", "water"], "torso": ["chair", "water"],
           "head": ["water"],
           "hands": [BOWL, MAT, "faucet", "faucet_lever", "faucet_mount", "faucet_spout", "table", "water"],
           "forearms": ["table:top", "water", BOWL, MAT]}


# ---- scene + signals -------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        b = C["objects"][BOWL]
        self.prof = Profile(b["interior_profile"])
        self.V_brim = float(b["V_brim"])
        self.mass = float(b["mass"])
        self.foot_r = float(b["inner_radius_bottom"]) + 0.003
        fa = C["objects"][FAUCET]
        pt = fa["particles"]
        self.v_p = float(pt["v_p"])
        self.m_p = 1000.0 * self.v_p
        self.n_full = int(round(FULL_FRAC * self.V_brim / self.v_p))
        ow = fa.get("old_water") or {"first": int(pt["N"]), "count": 0}
        self.old0, self.n_old = int(ow["first"]), int(ow["count"])
        lo, hi = fa["emitter"]["reservoir"]["box_world"]
        self.res_lo, self.res_hi = np.asarray(lo, float), np.asarray(hi, float)
        lo, hi = C["table"]["basin"]["box_world"]
        self.bas_lo, self.bas_hi = np.asarray(lo, float), np.asarray(hi, float)
        m = C["objects"][MAT]
        self.mat_half = np.asarray(m["half_extents"], float)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hand_links(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def actors(ctx) -> list[str]:
    return hand_links(ctx) + K.body_group("forearms")


def q_of(ctx, key: str) -> np.ndarray:
    return K.joint_q(ctx, key, key=f"{key}_q")


def particles(ctx):
    P = ctx.log.arrays.get("particles")
    return None if P is None or np.size(P) == 0 else np.asarray(P, np.float64)


def _masks(ctx) -> dict:
    """(T, N) masks: inside the bowl, inside the basin (not the bowl), parked in the reservoir."""
    def build():
        P = particles(ctx)
        if P is None:
            z = np.zeros((ctx.T, 0), bool)
            return {"bowl": z, "basin": z, "parked": z}
        s = sc(ctx)
        p, q = K.obj_pose(ctx, BOWL)
        ins = s.prof.inside(P, p, q)
        inb = np.all((P >= s.bas_lo - 0.003) & (P <= s.bas_hi + 0.003), axis=2) & ~ins
        res = np.all((P >= s.res_lo - 1e-3) & (P <= s.res_hi + 1e-3), axis=2)
        return {"bowl": ins, "basin": inb, "parked": res}
    return ctx.memo("pmasks", build)


def old_idx(ctx) -> slice:
    s = sc(ctx)
    return slice(s.old0, s.old0 + s.n_old)


def n_new_in(ctx) -> np.ndarray:
    return ctx.memo("n_new_in", lambda: _masks(ctx)["bowl"][:, :sc(ctx).old0].sum(axis=1).astype(float))


def n_in(ctx) -> np.ndarray:
    return ctx.memo("n_in", lambda: _masks(ctx)["bowl"].sum(axis=1).astype(float))


def old_in_basin(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        if s.n_old == 0:
            return np.zeros(ctx.T)
        return _masks(ctx)["basin"][:, old_idx(ctx)].sum(axis=1) / float(s.n_old)
    return ctx.memo("old_bas", build)


def n_released(ctx) -> np.ndarray:
    return ctx.memo("n_rel", lambda: (~_masks(ctx)["parked"][:, :sc(ctx).old0]).sum(axis=1).astype(float))


def supports(ctx) -> list[str]:
    return K.support_entities(ctx) + [MAT]


def bowl_on_support(ctx) -> np.ndarray:
    return ctx.memo("on_sup", lambda: K.touching(ctx, K.obj_entities(ctx, BOWL), supports(ctx), threshold=K.OBJ_TOUCH_N))


def hand_on_bowl(ctx) -> np.ndarray:
    return ctx.memo("hand_on", lambda: K.touching(ctx, hand_links(ctx), [BOWL]))


def held_up(ctx) -> np.ndarray:
    """(T,) the bowl off every support (mat, counter, basin, floor), >= LIFT_M over its start, a hand on it."""
    def build():
        p, _ = K.obj_pose(ctx, BOWL)
        up = p[:, 2] >= p[0, 2] + LIFT_M
        return up & ~bowl_on_support(ctx) & hand_on_bowl(ctx)
    return ctx.memo("held_up", build)


def on_mat(ctx) -> np.ndarray:
    """(T,) the bowl upright, its foot wholly on the mat's top (mat frame), resting at the mat's height."""
    def build():
        s = sc(ctx)
        pb, _ = K.obj_pose(ctx, BOWL)
        pm, qm = K.obj_pose(ctx, MAT)
        from hoigenbench.rubric import signals as S
        loc = S.qinvrot(qm, pb - pm)
        inside = (np.abs(loc[:, 0]) <= s.mat_half[0] - s.foot_r) & (np.abs(loc[:, 1]) <= s.mat_half[1] - s.foot_r)
        z_ok = np.abs(loc[:, 2] - s.mat_half[2]) <= MAT_Z
        return inside & z_ok & (K.tilt(ctx, BOWL) <= MAT_TILT)
    return ctx.memo("on_mat", build)


def crossings(ctx, q: np.ndarray, thr: float, up: bool, ents, start: int | None) -> list[int]:
    """Frames >= start where q crosses thr (upward if up) with a hand / forearm on `ents` within CROSS_S of the
    crossing or on >= SWEEP_FRAC of the sweep (kettle_fill's rule)."""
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


def first_crossing(thr, up, after):
    def detect(c):
        st = K._start(c, after)
        cr = crossings(c, q_of(c, FAUCET), thr, up, LEVER_ENTS, st)
        return cr[0] if cr else None
    return detect


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = K.table_top(ctx)
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        m |= K.link_pose(ctx, K.hand(s).palm)[0][:, 2] > z
    return B.first_true(m, 0)


def e2(ctx):
    """A hand grasps the bowl (thumb or palm opposing >= 2 fingers), or both hands hold it from opposite sides."""
    g = K.grasped_by(ctx, "R", BOWL).holds | K.grasped_by(ctx, "L", BOWL).holds
    both = K.touching(ctx, list(K.hand("R").links), [BOWL]) & K.touching(ctx, list(K.hand("L").links), [BOWL])
    return B.first_held(g | both, ctx.hz, HOLD_S, 0)


def e3(ctx):
    st = B.after(ctx.event("E2"))
    return None if st is None else B.first_held(held_up(ctx), ctx.hz, HOLD_S, st)


def e4(ctx):
    """After E3: >= 80 % of the old water in the basin, a hand on the bowl in the second before (poured out of the held
    bowl, not knocked)."""
    st = B.after(ctx.event("E3"))
    if st is None or sc(ctx).n_old == 0:
        return None
    ok = old_in_basin(ctx) >= DUMP_FRAC
    w = B.n_frames(DUMP_TOUCH_S, ctx.hz)
    recent = np.convolve(hand_on_bowl(ctx).astype(float), np.ones(w + 1))[:ctx.T] > 0     # a hand on it in [f - w, f]
    return B.first_true(ok & recent, st)


def e6(ctx):
    st = B.after(ctx.event("E5"))
    return None if st is None else B.first_true(n_new_in(ctx) >= WATER_IN * sc(ctx).n_full, st)


def e8(ctx):
    """After E6: the bowl upright and still on the mat, a hand on it within 0.1 s of the touchdown (hole 7)."""
    st = B.after(ctx.event("E6"))
    if st is None:
        return None
    sm = on_mat(ctx)
    ok = sm & K.still(ctx, BOWL)
    hon = hand_on_bowl(ctx)
    w = B.n_frames(TOUCHDOWN_S, ctx.hz)
    f = B.first_true(ok, st)
    while f is not None:
        f0 = f
        while f0 > 0 and sm[f0 - 1]:
            f0 -= 1
        if hon[max(0, f0 - w):f0 + w + 1].any():
            return f
        end = f
        while end < ctx.T and sm[end]:
            end += 1
        f = B.first_true(ok, end) if end < ctx.T else None
    return None


def e9(ctx):
    f = ctx.event("E8")
    return None if f is None else B.first_held(~hand_on_bowl(ctx), ctx.hz, HOLD_S, f + 1)


def e10(ctx):
    a = [ctx.event("E7"), ctx.event("E9")]
    if any(f is None for f in a):
        return None
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(m, max(a) + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the counter top"),
    Event("E2", "Bowl grasped", e2, "a hand: thumb or palm opposing >= 2 fingers on the bowl, or both hands on it, >= 0.2 s"),
    Event("E3", "Bowl lifted off the mat", e3, "after E2: >= 3 cm up, off every support, a hand on it, >= 0.2 s"),
    Event("E4", "Old water dumped into the sink", e4, "after E3: >= 80 % of the old water in the basin, a hand on the "
          "bowl in the second before"),
    Event("E5", "Faucet turned on by a hand", first_crossing(Q_ON, True, None),
          "lever >= 4 deg (over the 2 deg dead band), a hand / forearm on the lever at the crossing or over the sweep"),
    Event("E6", "Fresh water in the bowl", e6, "after E5: faucet water >= 25 % of the 'full' count inside the bowl"),
    Event("E7", "Faucet turned off by a hand", first_crossing(Q_OFF, False, "E6"),
          "after E6: lever back to <= 2 deg (no flow), a hand on the lever at the crossing or over the sweep"),
    Event("E8", "Bowl back on the mat", e8, "after E6: upright (<= 10 deg), its foot on the mat, resting, still, a hand "
          "on it within 0.1 s of the touchdown"),
    Event("E9", "Bowl let go", e9, "after E8: no hand on the bowl for >= 0.2 s"),
    Event("E10", "Hands home", e10, "after E7 and E9: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    f1 = ctx.event("E9")
    if not on or f1 is None:
        return ItemResult(0.0, {}, "The bowl was never set back on the mat and let go (E9): no time to judge.")
    dt = (f1 - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to letting go of the bowl on the mat: {dt:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def holder(ctx) -> str:
    """The hand that first touches the bowl (R if none): only for the reach path item."""
    def build():
        fr = {s: B.first_true(K.touching(ctx, list(K.hand(s).links), [BOWL]), 0) for s in ("R", "L")}
        got = {s: f for s, f in fr.items() if f is not None}
        return min(got, key=got.get) if got else "R"
    return ctx.memo("holder", build)


def check_plaus(ctx):
    return K.check_plausibility([BOWL, FAUCET], reach=(holder(ctx), ("onset", "E2"), "E2"))(ctx)


def check_path(ctx):
    return K.check_path_ratio(holder(ctx), "E2")(ctx)


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def check_drop(ctx):
    sl = ctx.window("E3", "E8")
    if sl is None:
        return ItemResult(0.0, {}, "The bowl was never lifted and set back on the mat (E3 / E8).")
    free = ~(hand_on_bowl(ctx) | bowl_on_support(ctx))
    longest, run = 0, 0
    for v in free[sl]:
        run = run + 1 if v else 0
        longest = max(longest, run)
    t = longest / ctx.hz
    return ItemResult(B.ramp(t, DROP_FULL, DROP_ZERO), {"longest_free_s": t},
                      f"Between lift and set-down the bowl is in a hand or resting on a surface except for at most "
                      f"{t:.2f} s in a row (full credit <= {DROP_FULL} s, 0 at {DROP_ZERO} s).")


def check_crush(ctx):
    s = sc(ctx)
    sel = held_up(ctx)
    if not sel.any():
        return ItemResult(0.0, {}, "The bowl was never held up: no grip to judge.")
    p, _ = K.obj_pose(ctx, BOWL)
    acc = np.gradient(np.gradient(p, axis=0), axis=0) * ctx.hz ** 2
    m = s.mass + n_in(ctx) * s.m_p
    load = m * np.linalg.norm(acc - np.array([0.0, 0.0, -K.G]), axis=-1)
    F = K.force(ctx, hand_links(ctx), K.obj_entities(ctx, BOWL))
    r = float(np.median(F[sel] / np.maximum(load[sel], 1e-6)))
    return ItemResult(B.ramp(r, CRUSH_FULL, CRUSH_ZERO), {"ratio": r, "n_frames": int(sel.sum())},
                      f"Grip / load {r:.1f} while the bowl is held up (sum of both hands' normal forces / (bowl + water) "
                      f"x |a - g|, median); full credit <= {CRUSH_FULL:.0f} (a rim grip needs ~16-22), 0 at "
                      f"{CRUSH_ZERO:.0f} (crushing).")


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


def check_lever_force(ctx):
    fs = [f for f in (ctx.event("E5"), ctx.event("E7")) if f is not None]
    if not fs:
        return ItemResult(0.0, {}, "The faucet was never worked by a hand (E5 / E7).")
    F = net_force(ctx, LEVER_ENTS, actors(ctx))
    w = B.n_frames(0.3, ctx.hz)
    pk = max(float(np.linalg.norm(F[max(0, f - w):f + w + 1], axis=1).max()) for f in fs)
    return ItemResult(B.ramp(pk, LEVER_FULL, LEVER_ZERO), {"peak_net_N": pk},
                      f"Peak net hand force on the faucet lever around turning it on / off: {pk:.1f} N (full credit <= "
                      f"{LEVER_FULL:.0f} N, 0 at {LEVER_ZERO:.0f} N; it needs ~5 N).")


def check_mat(ctx):
    p, _ = K.obj_pose(ctx, MAT)
    dxy = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
    return ItemResult(B.ramp(dxy, MAT_FULL, MAT_ZERO), {"mat_moved_m": dxy},
                      f"The mat ends {dxy * 100:.1f} cm from where it lay (full credit <= {MAT_FULL * 100:.0f} cm, 0 at "
                      f"{MAT_ZERO * 100:.0f} cm).")


def check_dump(ctx):
    fr = float(old_in_basin(ctx)[-1])
    return ItemResult(B.ramp(fr, DUMP_BAND[1], DUMP_BAND[0]), {"old_in_basin": fr, "E4": ctx.event("E4")},
                      f"{fr:.0%} of the old water ends in the sink basin (full credit >= {DUMP_BAND[1]:.0%}, 0 at "
                      f"{DUMP_BAND[0]:.0%}); dumped from the held bowl at {ctx.fmt_t(ctx.event('E4'))}.")


def check_fill(ctx):
    s = sc(ctx)
    n = float(n_in(ctx)[-1])
    r = n * s.v_p / s.V_brim
    return ItemResult(K.band(r, *FILL_BAND), {"count": n, "ratio_of_brim": r, "n_full": s.n_full},
                      f"At the end the bowl holds {n:.0f} water particles = {n * s.v_p * 1e3:.2f} L = {r:.0%} of its brim "
                      f"volume ({s.V_brim * 1e3:.2f} L); full credit {FILL_BAND[1]:.0%}-{FILL_BAND[2]:.0%}, 0 below "
                      f"{FILL_BAND[0]:.0%} or above {FILL_BAND[3]:.0%}.")


def check_faucet_off(ctx):
    f = ctx.event("E7")
    q = float(q_of(ctx, FAUCET)[-1])
    ok = f is not None and q <= Q_OFF
    return ItemResult(float(ok), {"q_end_deg": q / DEG},
                      f"Faucet turned off by a hand at {ctx.fmt_t(f)} and off at the end ({q / DEG:.1f} deg)." if ok else
                      f"The faucet is not turned off by a hand after the fill and left off (E7 {'missing' if f is None else 'found'}; "
                      f"lever at {q / DEG:.1f} deg at the end).")


def check_on_mat(ctx):
    f8, f9 = ctx.event("E8"), ctx.event("E9")
    parts = {"set down on the mat (E8)": f8 is not None, "let go (E9)": f9 is not None,
             "on the mat at the end": bool(on_mat(ctx)[-1]), "hands off at the end": not bool(hand_on_bowl(ctx)[-1])}
    ok = all(parts.values())
    return ItemResult(float(ok), parts, "Bowl back on its mat, let go, still there at the end." if ok else
                      "Not back on the mat on its own at the end: " + ", ".join(k for k, v in parts.items() if not v) + " failed.")


def check_spill(ctx):
    M = _masks(ctx)
    out = float((~M["bowl"][-1] & ~M["basin"][-1] & ~M["parked"][-1]).sum())
    tot = float(n_in(ctx)[-1]) + out          # CHOICE 1: the water carried = in the bowl + spilled at the end
    if tot <= 0:
        return ItemResult(0.0, {}, "No water in the bowl or spilled.")
    fr = out / tot
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"spilled": out, "water": tot, "frac": fr},
                      f"{out:.0f} of {tot:.0f} water particles (in the bowl + spilled) end outside the bowl and the sink = {fr:.0%} "
                      f"(full credit <= {SPILL_FULL:.0%}, 0 at {SPILL_ZERO:.0%}).")


G3, G5, G6, G8, G9 = (K.gate_event("E3", "bowl lifted"), K.gate_event("E5", "faucet turned on"),
                      K.gate_event("E6", "fresh water in the bowl"), K.gate_event("E8", "bowl back on the mat"),
                      K.gate_event("E9", "bowl let go on the mat"))

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 7,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E6"), ("E5", "<", "E6"),
                        ("E6", "<", "E7"), ("E7", "<", "E8"), ("E8", "<", "E9"), ("E9", "<", "E10")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole task takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Hand", "The hand reaches toward the bowl", 2, check_path),
    Item("M6", "motion", "Hands", "Both hands return to where they started", 4, check_home, gate=G9, gate_label="E9"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "The bowl is never dropped between lift and set-down", 8, check_drop, gate=G3,
         gate_label="E3"),
    Item("C2", "contact", "Hands", "The bowl is not squeezed hard", 4, check_crush),
    Item("C3", "contact", "All links", "Only the hands touch the bowl, mat, faucet and counter; nothing else is touched",
         7, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Bowl", "The full bowl is set down gently on the mat", 5,
         K.check_force_cap([BOWL], [MAT], "E8", SETDOWN_FULL, SETDOWN_ZERO, what="bowl-mat force")),
    Item("C5", "contact", "Hand", "The faucet lever is worked with a person-like force", 3, check_lever_force),
    Item("C6", "contact", "Mat", "The mat stays where it lay", 3, check_mat, gate=G3, gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Bowl", "The bowl is picked up off the mat by a hand", 5,
         K.check_event("E3", "Lifted off the mat at {t}.", "Never lifted off the mat with a hand on it (E3).")),
    Item("X2", "manipulation", "Water", "The old water is dumped into the sink", 7, check_dump, gate=G3, gate_label="E3"),
    Item("X3", "manipulation", "Faucet", "The faucet is turned on by a hand", 4,
         K.check_event("E5", "Faucet turned on by a hand at {t}.", "The faucet was never turned on by a hand (E5).")),
    Item("X4", "manipulation", "Water", "The bowl is full at the end", 12, check_fill,
         gate=K.gate_all(G3, G5), gate_label="E3 & E5"),
    Item("X5", "manipulation", "Faucet", "The faucet is turned off again", 4, check_faucet_off, gate=G5, gate_label="E5"),
    Item("X6", "manipulation", "Bowl", "The bowl is back on its mat", 8, check_on_mat, gate=G3, gate_label="E3"),
    Item("X7", "manipulation", "Water", "Little water is spilled outside the sink", 5, check_spill, gate=G6,
         gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="pet_water_bowl", title="Refill the pet's water bowl", items=list(ITEMS), events=list(EVENTS))
