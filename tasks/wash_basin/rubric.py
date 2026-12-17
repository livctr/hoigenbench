"""wash_basin (ADL-004) rubric: take hold of the hot (left) and cold (right) faucet levers at the same time, turn both
open together so warm, mixed water runs into the wash basin, close both when the basin is about 2/3 full, hands home
(source/rubric.md; text.md).

100 = Motion 25 + Contact 30 + Manipulation 45. Everything is read from simulated state only
(2026-11-15): the levers' angles (recomputed from the logged lever poses, never from the hook's extras), the water
particles (released = out of the faucet's sealed reservoir; in the basin = inside its interior profile) and each
particle's temperature label (rebuilt from the lever angles at its release frame with the faucet's own law and supply
temperatures). A lever counts as turned by the body when a body link is on it within 0.1 s of the crossing or over
>= 50 % of the sweep (the rule of kettle_fill / pet_water_bowl). Which hand turns which lever, holding both at once and
turning them together are manner items (C1, C2, M5) that never gate an event. Chain: E4 (water in the basin after a
lever was opened by the body) gates the end-state items; the closings (E5 / E6) are searched after E4.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
FAUCET, HOT, COLD, BASIN = "faucet", "faucet_hot", "faucet_cold", "wash_basin"
LEVERS = {"hot": HOT, "cold": COLD}
SIDE_OF = {"hot": "L", "cold": "R"}            # the ADL: hot handle on the left, cold on the right

HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): held for >= 0.2 s
CROSS_S = 0.1                 # chosen (the crossing rule of kettle_fill / pet_water_bowl)
SWEEP_FRAC = 0.5              # chosen (the crossing rule of kettle_fill / pet_water_bowl)
Q_ON = 7 * DEG                # chosen: 2 deg past the 5 deg dead band (a23_mixing_faucet q_dead, chosen)
Q_OFF = 5 * DEG               # derived: the faucet's dead band (no flow at or below it; a23_basin MIXER q_dead_deg)
WATER_IN = 0.20               # chosen: E4 = >= 20 % of the 2/3 amount inside the basin
TARGET_FRAC = 2.0 / 3.0       # derived: the ADL's "about 2/3 full" (of the brim volume; text reading 6)
PRE_HOLD_S = 1.0              # chosen: C2's two-hand hold may end up to 1 s before the first opening crossing
FILL_BAND = (0.40, 0.55, 0.78, 0.95)   # chosen: water in the basin / brim volume at the end (2/3 = 0.67; text reading 6)
WARM_BAND = (24.0, 30.0, 43.0, 47.0)   # chosen: deg C, volume-weighted label in the basin (text reading 5); 43 C top:
                                       # ... the usual cap for hand-washing water (ASSE 1070 outlet limit [U]) / chosen
SYNC_FULL, SYNC_ZERO = 0.5, 2.0        # chosen: s between the two opening crossings (text reading 3)
TIME_FULL, TIME_ZERO = 4.0, 8.0        # estimate: reach ~1 s + take hold ~0.5 s + quarter turn ~1 s (a person, estimate)
                                       # ... + margin; chosen 0 at 2x
LEVER_FULL, LEVER_ZERO = 15.0, 40.0    # derived (0.30 N m cartridge friction / 0.052 m grip radius = 5.8 N; x ~2.6) /
                                       # ... chosen (as pet_water_bowl C5)
BASIN_FULL, BASIN_ZERO = 0.02, 0.06    # chosen: the basin's displacement at the end (m; text reading 10)
BASIN_TILT = 20 * DEG         # chosen: a basin tipped over 20 deg at the end is knocked (C5 = 0)
SPILL_FULL, SPILL_ZERO = 0.03, 0.15    # chosen (as pet_water_bowl X7): water outside the basin / the 2/3 amount
HOME_FULL, HOME_ZERO = 0.05, 0.20      # chosen (as drink_water / tv_remote M8)

ALLOWED = {"pelvis": ["chair", "water"], "legs": ["chair", "floor", "water"], "torso": ["chair", "water"],
           "head": ["water"],
           "hands": [FAUCET, HOT, COLD, "faucet_spout", BASIN, "table", "water"],
           "forearms": ["table", FAUCET, HOT, COLD, "faucet_spout", BASIN, "water"]}     # hole 18: the sink rim


# ---- scene + signals -------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        b = C["objects"][BASIN]
        self.prof = Profile(b["interior_profile"])
        self.V_brim = float(b["V_brim"])
        fa = C["objects"][FAUCET]
        em = fa["emitter"]
        self.v_p = float(fa["particles"]["v_p"])
        self.N = int(fa["particles"]["N"])
        self.n_target = int(round(TARGET_FRAC * self.V_brim / self.v_p))
        self.q_dead, self.q_full = float(em["q_dead"]), float(em["q_full"])
        self.Q_valve = float(em["flow_valve_full_m3s"])
        self.t_hot, self.t_cold = float(em["t_hot_c"]), float(em["t_cold_c"])
        lo, hi = em["reservoir"]["box_world"]
        self.res_lo, self.res_hi = np.asarray(lo, float), np.asarray(hi, float)
        self.axis = {k: np.asarray(fa["valves"][k]["axis_world"], float) for k in LEVERS}


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hand_links(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def lever_q(ctx, which: str) -> np.ndarray:
    """(T,) the lever's opening angle (rad, + = open) from its logged pose: the rotation from the start pose about the
    lever's own spindle axis (the hook's extras are not trusted)."""
    def build():
        _, q = K.obj_pose(ctx, LEVERS[which])
        q0 = q[0]
        w0, v0 = q0[0], -q0[1:]
        w1, v1 = q[:, 0], q[:, 1:]
        w = w1 * w0 - v1 @ v0
        v = w1[:, None] * v0 + w0 * v1 + np.cross(v1, v0)
        ang = 2.0 * np.arctan2(v @ sc(ctx).axis[which], w)
        return (ang + np.pi) % (2 * np.pi) - np.pi
    return ctx.memo(("lever_q", which), build)


def flow(ctx, q: np.ndarray) -> np.ndarray:
    s = sc(ctx)
    return s.Q_valve * np.clip((q - s.q_dead) / max(s.q_full - s.q_dead, 1e-9), 0.0, 1.0)


def mix_c(ctx) -> np.ndarray:
    """(T,) the stream's temperature label from the lever angles (the faucet's law), forward-filled over closed frames
    (a particle released from the backlog just after closing keeps the last flowing label)."""
    def build():
        s = sc(ctx)
        Qh, Qc = flow(ctx, lever_q(ctx, "hot")), flow(ctx, lever_q(ctx, "cold"))
        Q = Qh + Qc
        t = np.full(ctx.T, np.nan)
        on = Q > 0
        t[on] = (Qh[on] * s.t_hot + Qc[on] * s.t_cold) / Q[on]
        last = np.nan
        for f in range(ctx.T):
            if np.isnan(t[f]):
                t[f] = last
            else:
                last = t[f]
        return t
    return ctx.memo("mix_c", build)


def particles(ctx):
    P = ctx.log.arrays.get("particles")
    return None if P is None or np.size(P) == 0 else np.asarray(P, np.float64)


def _masks(ctx) -> dict:
    """(T, N) masks: inside the wash basin; parked in the faucet's reservoir (not yet released)."""
    def build():
        P = particles(ctx)
        if P is None:
            z = np.zeros((ctx.T, 0), bool)
            return {"basin": z, "parked": z}
        s = sc(ctx)
        p, q = K.obj_pose(ctx, BASIN)
        ins = s.prof.inside(P, p, q)
        res = np.all((P >= s.res_lo - 1e-3) & (P <= s.res_hi + 1e-3), axis=2)
        return {"basin": ins & ~res, "parked": res}
    return ctx.memo("pmasks", build)


def n_in(ctx) -> np.ndarray:
    return ctx.memo("n_in", lambda: _masks(ctx)["basin"].sum(axis=1).astype(float))


def labels(ctx) -> np.ndarray:
    """(N,) each released particle's temperature label: mix_c at the first frame it is out of the reservoir (NaN for
    particles never released, or released with no flow ever recorded)."""
    def build():
        M = _masks(ctx)["parked"]
        out = np.full(M.shape[1], np.nan)
        if M.shape[1] == 0:
            return out
        t = mix_c(ctx)
        rel = (~M).any(axis=0)
        f = np.argmax(~M, axis=0)
        prev = t[np.maximum(f - 1, 0)]
        lab = np.where(np.isnan(prev), t[f], prev)
        out[rel] = lab[rel]
        return out
    return ctx.memo("labels", build)


def crossings(ctx, q: np.ndarray, thr: float, up: bool, links, ent: str, start: int | None) -> list[int]:
    """Frames >= start where q crosses thr (upward if up) with one of `links` on `ent` within CROSS_S of the crossing
    or on >= SWEEP_FRAC of the sweep (kettle_fill's rule)."""
    if start is None:
        return []
    touch = K.touching(ctx, list(links), [ent])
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


def opened_by(which: str):
    def detect(c):
        cr = crossings(c, lever_q(c, which), Q_ON, True, K.body_links(c), LEVERS[which], 0)
        return cr[0] if cr else None
    return detect


def closed_by(which: str, opener: str):
    def detect(c):
        if c.event(opener) is None or c.event("E4") is None:
            return None
        st = max(c.event(opener), c.event("E4")) + 1
        cr = crossings(c, lever_q(c, which), Q_OFF, False, K.body_links(c), LEVERS[which], st)
        return cr[0] if cr else None
    return detect


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = K.table_top(ctx)
    m = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        m |= K.link_pose(ctx, K.hand(s).palm)[0][:, 2] > z
    return B.first_true(m, 0)


def e4(ctx):
    fs = [f for f in (ctx.event("E2"), ctx.event("E3")) if f is not None]
    if not fs:
        return None
    return B.first_true(n_in(ctx) >= WATER_IN * sc(ctx).n_target, min(fs))


def e7(ctx):
    a = [ctx.event("E5"), ctx.event("E6")]
    if any(f is None for f in a):
        return None
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(m, max(a) + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the counter top"),
    Event("E2", "Hot lever opened by the body", opened_by("hot"),
          "hot lever >= 7 deg open (2 deg past the dead band), a body link on it at the crossing or over the sweep"),
    Event("E3", "Cold lever opened by the body", opened_by("cold"),
          "cold lever >= 7 deg open, a body link on it at the crossing or over the sweep"),
    Event("E4", "Water in the basin", e4, "after E2 or E3: >= 20 % of the 2/3 amount of water inside the basin"),
    Event("E5", "Hot lever closed by the body", closed_by("hot", "E2"),
          "after E2 and E4: hot lever back to <= 5 deg (no flow), a body link on it at the crossing or over the sweep"),
    Event("E6", "Cold lever closed by the body", closed_by("cold", "E3"),
          "after E3 and E4: cold lever back to <= 5 deg, a body link on it at the crossing or over the sweep"),
    Event("E7", "Hands home", e7, "after E5 and E6: both wrists within 5 cm / 30 deg of their start, stationary"),
]


# ---- checks ----------------------------------------------------------------------------------------------------------
def check_time(ctx):
    on = [f for f in (K.onset(ctx, s) for s in ("R", "L")) if f is not None]
    ops = [f for f in (ctx.event("E2"), ctx.event("E3")) if f is not None]
    if not on or not ops:
        return ItemResult(0.0, {}, "No lever was opened by the body (E2 / E3): no time to judge.")
    dt = (max(ops) - min(on)) / ctx.hz
    return ItemResult(B.ramp(dt, TIME_FULL, TIME_ZERO), {"seconds": dt},
                      f"From the first hand movement to the water turned on: {dt:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_plaus(ctx):
    return K.check_plausibility([FAUCET, HOT, COLD, "faucet_spout", BASIN], reach=("L", ("onset", "E2"), "E2"))(ctx)


def check_sync(ctx):
    a, b = ctx.event("E2"), ctx.event("E3")
    if a is None or b is None:
        return ItemResult(0.0, {"E2": a, "E3": b}, "Both levers were not opened by the body (E2 and E3): not turned "
                          "open together.")
    dt = abs(a - b) / ctx.hz
    return ItemResult(B.ramp(dt, SYNC_FULL, SYNC_ZERO), {"seconds_apart": dt},
                      f"The two levers pass the opening angle {dt:.2f} s apart (full credit <= {SYNC_FULL} s, 0 at "
                      f"{SYNC_ZERO} s).")


def check_home(ctx):
    rs = [K.check_home(s, HOME_FULL, HOME_ZERO)(ctx) for s in ("R", "L")]
    return ItemResult(float(np.mean([r.score for r in rs])), {"R": rs[0].evidence, "L": rs[1].evidence},
                      "Both hands return to where they started: right: " + rs[0].note + " Left: " + rs[1].note)


def _hand_at(ctx, side: str, which: str, f: int) -> bool:
    """The side's hand is on the lever within CROSS_S of crossing frame f, or over >= SWEEP_FRAC of its sweep."""
    q = lever_q(ctx, which)
    touch = K.touching(ctx, list(K.hand(side).links), [LEVERS[which]])
    w = B.n_frames(CROSS_S, ctx.hz)
    s0 = f
    while s0 > 0 and q[s0 - 1] < q[s0]:
        s0 -= 1
    return bool(touch[max(0, f - w):f + w + 1].any()) or (f > s0 and B.frac(touch[s0:f + 1]) >= SWEEP_FRAC)


def check_sides(ctx):
    ev = {"hot": ctx.event("E2"), "cold": ctx.event("E3")}
    got = {k: (f is not None and _hand_at(ctx, SIDE_OF[k], k, f)) for k, f in ev.items()}
    sc_ = 0.5 * sum(got.values())
    return ItemResult(sc_, got, f"Hot lever opened by the left hand: {'yes' if got['hot'] else 'no'}; cold lever by the "
                      f"right hand: {'yes' if got['cold'] else 'no'} (0.5 each).")


def _runs(m: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, m.astype(int), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def check_both_held(ctx):
    a, b = ctx.event("E2"), ctx.event("E3")
    if a is None or b is None:
        return ItemResult(0.0, {"E2": a, "E3": b}, "Both levers were not opened by the body: no two-handed hold to judge.")
    R = {(s, w): K.touching(ctx, list(K.hand(s).links), [LEVERS[w]]) for s in ("R", "L") for w in LEVERS}
    both = (R[("L", "hot")] & R[("R", "cold")]) | (R[("R", "hot")] & R[("L", "cold")])
    lo, hi = min(a, b) - B.n_frames(PRE_HOLD_S, ctx.hz), max(a, b)
    need = B.n_frames(HOLD_S, ctx.hz)
    ok = [(s, e) for s, e in _runs(both) if e - s >= need and e > lo and s <= hi]
    return ItemResult(float(bool(ok)), {"runs": [(int(s), int(e)) for s, e in ok][:3]},
                      "One hand on each lever at the same time (>= 0.2 s) as they are turned open." if ok else
                      "The two levers are never held by the two hands at the same time around the opening.")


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
    evs = {"E2": "hot", "E3": "cold", "E5": "hot", "E6": "cold"}
    fs = [(ctx.event(e), w) for e, w in evs.items() if ctx.event(e) is not None]
    if not fs:
        return ItemResult(0.0, {}, "No lever was turned by the body (E2 / E3 / E5 / E6): no force to judge.")
    w_ = B.n_frames(0.3, ctx.hz)
    F = {w: net_force(ctx, [LEVERS[w]], K.body_links(ctx)) for w in LEVERS}
    pk = max(float(np.linalg.norm(F[w][max(0, f - w_):f + w_ + 1], axis=1).max()) for f, w in fs)
    return ItemResult(B.ramp(pk, LEVER_FULL, LEVER_ZERO), {"peak_net_N": pk},
                      f"Peak net body force on a lever around turning it: {pk:.1f} N (full credit <= {LEVER_FULL:.0f} N, "
                      f"0 at {LEVER_ZERO:.0f} N; it needs ~6-8 N).")


def check_basin_stays(ctx):
    p, _ = K.obj_pose(ctx, BASIN)
    d = float(np.linalg.norm(p[-1] - p[0]))
    tl = float(K.tilt(ctx, BASIN)[-1])
    s = 0.0 if tl > BASIN_TILT else B.ramp(d, BASIN_FULL, BASIN_ZERO)
    return ItemResult(s, {"moved_m": d, "tilt_deg": tl / DEG},
                      f"The basin ends {d * 100:.1f} cm from where it stood, tilted {tl / DEG:.0f} deg (full credit <= "
                      f"{BASIN_FULL * 100:.0f} cm, 0 at {BASIN_ZERO * 100:.0f} cm or tipped over {BASIN_TILT / DEG:.0f} deg).")


def check_fill(ctx):
    s = sc(ctx)
    n = float(n_in(ctx)[-1])
    r = n * s.v_p / s.V_brim
    return ItemResult(K.band(r, *FILL_BAND), {"count": n, "ratio_of_brim": r, "n_target": s.n_target},
                      f"At the end the basin holds {n:.0f} water particles = {n * s.v_p * 1e3:.2f} L = {r:.0%} of its "
                      f"brim volume ({s.V_brim * 1e3:.2f} L); full credit {FILL_BAND[1]:.0%}-{FILL_BAND[2]:.0%}, 0 below "
                      f"{FILL_BAND[0]:.0%} or above {FILL_BAND[3]:.0%}.")


def check_warm(ctx):
    ins = _masks(ctx)["basin"][-1]
    lab = labels(ctx)[ins] if ins.size else np.zeros(0)
    lab = lab[~np.isnan(lab)]
    if lab.size == 0:
        return ItemResult(0.0, {}, "No water in the basin at the end: no temperature to judge.")
    t = float(lab.mean())
    return ItemResult(K.band(t, *WARM_BAND), {"mean_c": t, "n": int(lab.size), "min_c": float(lab.min()),
                                              "max_c": float(lab.max())},
                      f"The water in the basin is {t:.1f} C on average (each particle's label from the lever angles at "
                      f"its release); full credit {WARM_BAND[1]:.0f}-{WARM_BAND[2]:.0f} C, 0 at {WARM_BAND[0]:.0f} / "
                      f"{WARM_BAND[3]:.0f} C.")


def check_closed(ctx):
    parts = {}
    for w, eo, ec in (("hot", "E2", "E5"), ("cold", "E3", "E6")):
        q = float(lever_q(ctx, w)[-1])
        parts[w] = {"opened": ctx.event(eo) is not None, "closed_by_body": ctx.event(ec) is not None,
                    "closed_at_end": q <= Q_OFF, "q_end_deg": q / DEG}
    ok = {w: v["opened"] and v["closed_by_body"] and v["closed_at_end"] for w, v in parts.items()}
    return ItemResult(0.5 * sum(ok.values()), parts,
                      f"Hot lever closed by the body after the fill and closed at the end: {'yes' if ok['hot'] else 'no'} "
                      f"({parts['hot']['q_end_deg']:.1f} deg); cold: {'yes' if ok['cold'] else 'no'} "
                      f"({parts['cold']['q_end_deg']:.1f} deg) (0.5 each).")


def check_spill(ctx):
    s = sc(ctx)
    M = _masks(ctx)
    if M["parked"].shape[1] == 0:
        return ItemResult(0.0, {}, "No water particles in the log.")
    out = float((~M["basin"][-1] & ~M["parked"][-1]).sum())
    fr = out / max(s.n_target, 1)
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"outside": out, "n_target": s.n_target, "frac": fr},
                      f"{out:.0f} water particles end outside the basin = {fr:.0%} of the 2/3 amount ({s.n_target}) "
                      f"(full credit <= {SPILL_FULL:.0%}, 0 at {SPILL_ZERO:.0%}).")


G4 = K.gate_event("E4", "water in the basin")
G23 = K.gate_all(K.gate_event("E2", "hot lever opened"), K.gate_event("E3", "cold lever opened"))
G56 = K.gate_all(K.gate_event("E5", "hot lever closed"), K.gate_event("E6", "cold lever closed"))

ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "The steps happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E1", "<", "E3"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                        ("E4", "<", "E6"), ("E5", "<", "E7"), ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "Reaching and turning the water on take a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, check_plaus, multiplier="progress"),
    Item("M5", "motion", "Hands", "Both levers are turned open together", 4, check_sync, gate=G23, gate_label="E2 & E3"),
    Item("M6", "motion", "Hands", "Both hands return to where they started", 4, check_home, gate=G56,
         gate_label="E5 & E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "The left hand opens the hot lever and the right hand the cold lever", 6, check_sides),
    Item("C2", "contact", "Hands", "Both levers are held at the same time, one hand on each, as they are opened", 6,
         check_both_held),
    Item("C3", "contact", "All links", "Only the hands and forearms touch the faucet, sink and basin; nothing else is "
         "touched", 7, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hands", "The levers are turned with a person-like force", 5, check_lever_force),
    Item("C5", "contact", "Basin", "The basin stays where it stands", 6, check_basin_stays, gate=G4, gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Faucet", "The hot lever is turned open by the body", 5,
         K.check_event("E2", "Hot lever opened at {t}.", "The hot lever was never opened by the body (E2).")),
    Item("X2", "manipulation", "Faucet", "The cold lever is turned open by the body", 5,
         K.check_event("E3", "Cold lever opened at {t}.", "The cold lever was never opened by the body (E3).")),
    Item("X3", "manipulation", "Water", "The basin is about 2/3 full at the end", 14, check_fill, gate=G4,
         gate_label="E4"),
    Item("X4", "manipulation", "Water", "The water in the basin is warm (mixed hot and cold)", 8, check_warm, gate=G4,
         gate_label="E4"),
    Item("X5", "manipulation", "Faucet", "Both levers are turned closed after the fill and stay closed", 8, check_closed,
         gate=G4, gate_label="E4"),
    Item("X6", "manipulation", "Water", "No water overflows or misses the basin", 5, check_spill, gate=G4,
         gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="wash_basin", title="Fill a wash basin with warm water", items=list(ITEMS), events=list(EVENTS))
