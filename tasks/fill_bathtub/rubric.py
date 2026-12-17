"""fill_bathtub rubric (status pending_physics): tasks/fill_bathtub/source/rubric.md.

ADL-041 "Plug the tub and fill it with warm water" (tasks/adl_library.csv): turn the drain stopper to close it, turn
the faucet handle to warm, shut it off when the water is about 15 cm deep. Success: stopper sealed; water about 15 cm
deep and warm; faucet off. 100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (rubric.md s.6):
  1. The WATER is the rubric's own plant model, computed from the logged poses (judgment call 1): flow and temperature from the
     faucet lever's angle (constants flow_model), outflow while the stopper is up (DRAIN_LPM), level = volume / floor
     area, temperature = the volume-weighted mean of what came in. A logged extra/tub_water_level_m (the planned hook)
     is compared, never trusted. Until a computed-level plant model is accepted (feasibility.md), this task
     stays pending_physics.
  2. "Sealed" = the stopper seated (within 1 mm, from the knob's pose) with a body contact when it went down; the turn
     of the lift-and-turn knob is manner (C1) because its bayonet is not modelled yet.
  3. Posture is free (kneeling, sitting on the rim); the body may not fall into the tub (M2).
After review (rubric.md section 9): 5. X3 is scaled by X2's depth band and X4 is gated on E4 (13 cm reached), so turning
the water on and off early earns little; 6. C3 judges the NET hand force on the stopper / faucet (a pinch cancels).
The builder now computes the water (BathWaterHook); the rubric still recomputes it from the two joints' poses.
v2 (rubric.md section 10, 2026-11-22): a standing
person and a trip-lever waste-and-overflow drain (the drain_stopper fixture is the plunger, moved only by the trip
lever through the object's own linkage; the trip lever's body is part of the stopper entity). E1 = the plunger seated
with a HAND on the drain control in the 0.5 s before; C1 = the trip lever flipped through >= 90 % of its travel before
E1 + a hand on it (the knob turn drops out); C4 hands may touch the tub anywhere; M4 / E6 / M5 side-agnostic (the
hand that first touches the drain control; both wrists home).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import rubric as K

# ---- whole-body block: identical in every rubric.py that carries it. Standing-body signals (the static
# stance, logged as extra/stance_*), the
# balance item, allowed contacts, peak support forces, plausibility. Pure log functions (no sim / skills imports).
DEG = np.pi / 180
LH, RH = SOMA.hand("L"), SOMA.hand("R")
HANDS = list(LH.links) + list(RH.links)
FEET = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
OBJ_TOUCH_N = 0.01           # chosen (as drink_water): object-object / object-furniture contacts
MARGIN_FULL, MARGIN_ZERO = 0.020, 0.0  # chosen: full credit while the extrapolated COM stays >= 20 mm inside the
                             # functional base of support (stance.Balance's monitor: King 1994 / Holbein & Redfern 1997,
                             # derived), 0 at its edge (where the stance is declared lost after 0.1 s)
FEET_DRIFT_M = 0.03          # chosen: the feet stay planted (a static stance cannot step; > 3 cm = slid or lifted)
HOME_M, HOME_ANG = 0.10, 45 * DEG      # chosen: standing "arm hangs again" = R wrist within 10 cm / 45 deg of t = 0
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1   # chosen (as drink_water M6)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0   # placeholder (as drink_water)
HOLD_S = 0.2                 # chosen (as drink_water): a predicate "held" for >= 0.2 s


def extra(ctx, key, col=0):
    a = ctx.log.arrays.get(f"extra/{key}")
    if a is None:
        return None
    a = np.asarray(a, np.float64).reshape(ctx.T, -1)
    return a[:, col] if col is not None else a


def lpose(ctx, link):
    return ctx.memo(("lpose", link), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.link_pose(link)))


def pose(ctx, name):
    return ctx.memo(("pose", name), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.obj_pose(name)))


def oc(ctx, a, b):
    return ctx.ct.c(a, b, threshold=OBJ_TOUCH_N)


def stance(ctx) -> dict:
    """Standing-body state per frame: lost (bool), margin (m, NaN where not reported), the feet's drift (m)."""
    def build():
        lost_a = extra(ctx, "stance_lost")
        lost = np.zeros(ctx.T, bool) if lost_a is None else (np.nan_to_num(lost_a) > 0.5)
        m = extra(ctx, "stance_margin")
        margin = np.full(ctx.T, np.nan) if m is None else m
        drift = 0.0
        for l in ("LeftFoot", "RightFoot"):
            p = lpose(ctx, l)[0]
            drift = max(drift, float(np.linalg.norm(p - p[0], axis=-1).max()))
        err = str((ctx.log.meta or {}).get("error") or "")
        ended_lost = "stance" in err.lower() or "StanceLost" in err
        return {"lost": lost, "any_lost": bool(lost.any()) or ended_lost, "margin": margin, "drift": drift,
                "reported": m is not None}
    return ctx.memo("stance", build)


def check_balance(ctx):
    """The person stays standing: the stance is never lost, the feet stay planted, and the extrapolated COM keeps a
    margin inside the functional base of support (min over the episode)."""
    st = stance(ctx)
    if not st["reported"]:
        return ItemResult(0.0, {}, "No standing-body signals in the log (extra/stance_*): not a standing run.")
    mn = float(np.nanmin(st["margin"])) if np.isfinite(st["margin"]).any() else float("nan")
    if st["any_lost"]:
        return ItemResult(0.0, {"lost": True, "margin_min_m": mn},
                          "The stance was lost (the person would have had to step or fell): 0.")
    feet = st["drift"] <= FEET_DRIFT_M
    sc_ = (0.5 + 0.5 * B.ramp(mn, MARGIN_FULL, MARGIN_ZERO)) * (1.0 if feet else 0.5)
    return ItemResult(sc_, {"lost": False, "margin_min_m": mn, "feet_drift_m": st["drift"]},
                      f"Stance kept throughout; the extrapolated centre of mass stayed at least {mn * 1000:.0f} mm "
                      f"inside the functional base of support (full credit >= {MARGIN_FULL * 1000:.0f} mm); the feet "
                      f"moved at most {st['drift'] * 100:.1f} cm (limit {FEET_DRIFT_M * 100:.0f} cm).")


def peak_force(ctx, links, ents, frames=None) -> tuple[float, float]:
    """(peak summed normal force N, its time s) between body links and entities, optionally within a frame slice."""
    F = ctx.ct.force(links, ents)
    if frames is not None:
        F = F[frames]
        off = frames.start or 0
    else:
        off = 0
    if F.size == 0 or not np.any(F > 0):
        return 0.0, float("nan")
    i = int(np.argmax(F))
    return float(F[i]), float(ctx.t[off + i])


NET_SMOOTH_S = 0.1           # chosen: net forces are judged on a 0.1 s running mean (drops single-frame impacts)


def net_force(ctx, ents, links=None) -> np.ndarray:
    """(T, 3) NET contact force (N, world) that the body links (default: every body entity) exert on the entity set
    `ents`: the sum over contact records of force x normal, the normal oriented into the entity (AUTHORING s.14
    hole 2). Opposing fingers squeezing a handle cancel; summed magnitudes (ct.force) do not. Only normal forces are
    logged, so friction is not in it; records are per (link, entity) pair and tick, so a squeeze WITHIN one link's
    contacts on one entity is not cancelled (a limitation of the log, stated in each rubric.md)."""
    ents = [e for e in ([ents] if isinstance(ents, str) else list(ents))]
    links = list(HY.body_entities(ctx.log)) if links is None else list(links)

    def build():
        ct = ctx.ct
        idx = ct.records(links, ents)
        out = np.zeros((ctx.T, 3))
        if len(idx) == 0:
            return out
        lo, hi = ct.per_record_lo_hi()
        E = ct.ids(ents)
        sgn = np.where(np.isin(hi[idx], E), 1.0, -1.0)          # normals point lo -> hi: force on hi is +f n
        w = ct.force_[idx] * sgn
        for k in range(3):
            out[:, k] = np.bincount(ct.frame[idx], weights=w * ct.normal_[idx, k], minlength=ctx.T)[:ctx.T]
        return out
    return ctx.memo(("net_force", tuple(sorted(ents)), tuple(sorted(links))), build)


def peak_net(ctx, ents, frames=None, axis=None, links=None) -> tuple[float, float]:
    """(peak N, its time s) of the 0.1 s running mean of the body's net force on `ents`: its magnitude, or (axis
    given: a (3,) world vector or a (T, 3) per-frame unit vector) the absolute component along it."""
    Fv = net_force(ctx, ents, links)
    if axis is None:
        x = np.linalg.norm(Fv, axis=-1)
    else:
        a = np.asarray(axis, float)
        x = np.abs((Fv * a).sum(-1) if a.ndim == 2 else Fv @ a)
    n = max(1, int(round(NET_SMOOTH_S * ctx.hz)))
    x = np.convolve(x, np.ones(n) / n, mode="same")
    off = 0
    if frames is not None:
        x = x[frames]
        off = frames.start or 0
    if x.size == 0 or not np.any(x > 0):
        return 0.0, float("nan")
    i = int(np.argmax(x))
    return float(x[i]), float(ctx.t[off + i])


def violations(ctx, allowed: dict, floor_links=None) -> dict:
    """Body-link contacts (> 0.5 N) with anything not listed: allowed = {link: set(entities)}; feet always may touch
    the floor. Returns {"mask": (T,) bool, "kinds": {pair: seconds}}."""
    def build():
        ct = ctx.ct
        body = set(HY.body_entities(ctx.log))
        allow = {k: set(v) for k, v in allowed.items()}
        for l in (floor_links or FEET):
            allow.setdefault(l, set()).add("floor")
        viol = np.zeros(ctx.T, bool)
        kinds = {}
        for p in range(len(ct.pair_lo)):
            a, b = ct.pair_names(p)
            if (a in body) == (b in body):
                continue
            link, other = (a, b) if a in body else (b, a)
            if other in allow.get(link, set()):
                continue
            idx = ct.pair_records(p)
            idx = idx[ct.force_[idx] > 0.5]
            if len(idx) == 0:
                continue
            fr = np.unique(ct.frame[idx])
            viol[fr] = True
            kinds[f"{link}-{other}"] = kinds.get(f"{link}-{other}", 0.0) + len(fr) / ctx.hz
        return {"mask": viol, "kinds": kinds}
    return ctx.memo(("viol", tuple(sorted((k, tuple(sorted(v))) for k, v in allowed.items()))), build)


def onset_frame(ctx, before=None, side="R"):
    hand = RH if side == "R" else LH
    pr = lpose(ctx, hand.palm)[0]
    return B.onset(B.lin_speed(pr, ctx.hz), ctx.hz, ONSET_V, 0, before, ONSET_SUSTAIN_S)


def check_plausible(ctx, ents, reach_end=None):
    """Joint limits (+2 deg), penetration <= 5 mm into the scene entities, self-penetration <= 5 mm, wrists <= 2 m/s,
    pelvis <= 0.5 m/s (standing: the pelvis sways only), reach smoothness LDLJ >= -9 (placeholder)."""
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    body = HY.body_entities(log)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    ents = [e for e in ents if e in ct.index]
    pen = HY.max_depth(ct, body, ents) if ents else {"depth": 0.0, "pair": None}
    b = pen["depth"] <= 0.005
    sp = HY.self_penetration(ct, log)
    c = sp["depth"] <= 0.005
    vl, _ = HY.max_speed(lpose(ctx, LH.palm)[0], hz)
    vr, _ = HY.max_speed(lpose(ctx, RH.palm)[0], hz)
    vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
    d = max(vl, vr) <= 2.0 and vp <= 0.5
    on = onset_frame(ctx, reach_end)
    ld = None
    if on is not None and reach_end is not None and reach_end > on + 3:
        v, j = HY.filtered_derivatives(lpose(ctx, RH.palm)[0], hz, LDLJ_CUTOFF_HZ)
        ld = HY.ldlj(v, j, hz, on, reach_end)
    e = ld is not None and np.isfinite(ld) and ld >= LDLJ_MIN
    checks = {"joint limits": a, "penetration": b, "self-penetration": c, "speed caps": d, "smoothness": e}
    fails = [k for k, v in checks.items() if not v]
    detail = {"joint limits": f"{np.degrees(jl['max_excess_rad']):.1f} deg over at {jl['joint']}",
              "penetration": f"{pen['depth'] * 1000:.1f} mm ({pen['pair']})",
              "self-penetration": f"{sp['depth'] * 1000:.1f} mm ({sp['pair']})",
              "speed caps": f"wrist {max(vl, vr):.2f} m/s, pelvis {vp:.2f} m/s",
              "smoothness": f"LDLJ {ld:.1f} (min {LDLJ_MIN})" if ld is not None else "no reach detected"}
    note = f"{sum(checks.values())}/5 plausibility checks pass" + \
           ("; failing: " + "; ".join(f"{k} {detail[k]}" for k in fails) + "." if fails else ".")
    return ItemResult(sum(checks.values()) / 5, {"checks": checks, "ldlj": ld}, note)


def home_frame(ctx, start, side="R"):
    hand = RH if side == "R" else LH
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    ok = (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)
    return B.first_true(ok, start)


def check_end_home(ctx, side="R"):
    hand = RH if side == "R" else LH
    p, q = lpose(ctx, hand.palm)
    dd = float(np.linalg.norm(p[-1] - p[0]))
    ang = float(S.qdist(q[0], q[-1]))
    sc_ = B.ramp(dd, HOME_M, 0.30) * (0.5 if ang > HOME_ANG else 1.0)
    return ItemResult(sc_, {"dist_m": dd, "angle_deg": np.degrees(ang)},
                      f"At the end the {'right' if side == 'R' else 'left'} wrist is {dd * 100:.1f} cm / "
                      f"{np.degrees(ang):.0f} deg from where it hung at the start (full credit <= {HOME_M * 100:.0f} "
                      f"cm, 0 at 30 cm).")


def hinge_angle(q, q0, axis_world):
    """Signed rotation (rad) of orientation q relative to q0 about a world axis (the projection of the relative
    rotation's axis-angle onto it)."""
    rel = S.qmul(q, S.qconj(np.broadcast_to(q0, q.shape)))       # world-frame relative rotation
    w = np.clip(rel[:, 0], -1, 1)
    v = rel[:, 1:]
    s = np.sign(w + (w == 0))
    ang = 2 * np.arctan2(np.linalg.norm(v, axis=-1), np.abs(w))
    ax = v * s[:, None]
    nrm = np.maximum(np.linalg.norm(ax, axis=-1), 1e-12)
    return ang * (ax @ np.asarray(axis_world, float)) / nrm


def ev_order(ctx, cons):
    E = ctx.events
    out, fail = [], []
    for a, op, b in cons:
        ok = B.ev_le(E[a], E[b]) if op == "<=" else B.ev_lt(E[a], E[b])
        out.append({"c": f"{a}{op}{b}", "holds": ok})
        if not ok:
            miss = [x for x in (a, b) if E[x] is None]
            fail.append(f"{a}{op}{b}" + (f" ({'/'.join(miss)} undetected)" if miss else ""))
    n = sum(o["holds"] for o in out)
    note = f"{n}/{len(cons)} precedence constraints hold" + (f"; failing: {', '.join(fail[:4])}" +
                                                            (" ..." if len(fail) > 4 else "") if fail else "") + "."
    return ItemResult(n / len(cons), {"constraints": out}, note)
# ---- end of the whole-body block ---------------------------------------------------------------------------------

# ---- fixture helpers (re-check a fixture's joint from its handle's logged pose; fixtures convention) -----------
def fx_const(ctx, name):
    return ctx.C["objects"][name]


def fx_ents(ctx, name):
    c = fx_const(ctx, name)
    return [c.get("entity", name), c["moving"]["entity"]]


def fx_q(ctx, name):
    """(T,) joint displacement of fixture `name` from its handle's logged pose: slide = displacement along the axis;
    hinge = the handle frame's rotation from handle_pose0 about the hinge axis."""
    def build():
        c = fx_const(ctx, name)
        j = c["joint"]
        p, q = pose(ctx, name)
        ax = np.asarray(j["axis_world"], float)
        if j["type"] == "slide":
            return (p - np.asarray(c["handle_pose0"]["pos"], float)) @ ax
        return hinge_angle_unwrapped(q, np.asarray(c["handle_pose0"]["quat"], float), ax)
    return ctx.memo(("fx_q", name), build)


def hinge_angle_unwrapped(q, q0, axis_world):
    """v2: the signed rotation (rad) of orientation q relative to q0 about a world axis,
    CONTINUOUS over time (unwrapped frame to frame), so a lever turned past 180 deg reads past 180 deg. hinge_angle()
    (an axis-angle projection) folds back above 180 deg; the v2 faucet's 270-deg Posi-Temp arc puts the whole warm band
    (37-41 C) at 185-214 deg, where the folded angle read 146-175 deg (cold)."""
    a = np.asarray(axis_world, float)
    a = a / np.linalg.norm(a)
    e = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    r0 = np.cross(a, e)
    r0 /= np.linalg.norm(r0)
    rel = S.qmul(q, S.qconj(np.broadcast_to(q0, q.shape)))       # world-frame relative rotation
    r = S.qrot(rel, np.broadcast_to(r0, (len(rel), 3)))
    ang = np.arctan2(np.cross(r0, r) @ a, r @ r0)
    return np.unwrap(ang)


def fx_opened(ctx, name, q_open, q_moved, start=0):
    """First frame the fixture reaches q_open, provided a body link touched it when it first moved q_moved."""
    q = fx_q(ctx, name)
    f = B.first_true(q >= q_moved, start)
    if f is None:
        return None
    if not ctx.ct.c(HY.body_entities(ctx.log), fx_ents(ctx, name))[max(0, f - 6):f + 1].any():
        return None
    return B.first_true(q >= q_open, f)


def fx_closed_mask(ctx, name, tol):
    return fx_q(ctx, name) <= tol


def fx_handle_frac(ctx, name, w):
    """Fraction of frames in slice w with a hand on the fixture's handle; and on the fixture at all."""
    ents = fx_ents(ctx, name)
    return float(ctx.ct.c(HANDS, ents[0])[w].mean()), float(ctx.ct.c(HANDS, ents)[w].mean())
# ---- end of the fixture helpers ------------------------------------------------------------------------------

# ---- thresholds ---------------------------------------------------------------------------------------------------
SEAT_M = 0.001                # chosen: seated within 1 mm
TRIP_FRAC = 0.9               # chosen (v2): the trip lever flipped through >= 90 % of its travel (constants
                              # trip_lever.travel_rad, 40 deg [E/U]): up = closed (Watco 501/502-TL submittal)
TRIP_WIN_S = 0.5              # chosen (v2 implementation note): ... by 0.5 s after E1. The plunger bottoms
                              # slightly before the lever's fully closed position (Watco install note), so the seat
                              # frame catches a correct flip part-way (c1 / F2: 29.7 deg at the seat, 36 deg 0.05 s later)
DRAIN_LPM = 30.0              # estimate: a tub drain empties ~30 L/min when open (the builder's constant wins if logged)
LEVEL_LO, LEVEL_HI = 0.13, 0.17          # chosen: "about 15 cm" = 13-17 cm
LEVEL_ZERO_LO, LEVEL_ZERO_HI = 0.08, 0.22   # chosen: X2 to 0 at 8 / 22 cm
WARM_LO, WARM_HI = 37.0, 41.0            # chosen: a warm bath ~37-40 C (common guidance, U)
WARM_ZERO_LO, WARM_ZERO_HI = 32.0, 46.0  # chosen
WARM_S = 2.0                  # chosen: E3 the mix in the warm band for 2 s while running
OFF_S = 1.0                   # chosen: E5 the faucet off for 1 s
TARGET_M = 0.15               # derived: the row's "about 15 cm"
SHUT_FULL, SHUT_ZERO = 5.0, 30.0         # chosen: shut off within 5 s of reaching 15 cm (monitoring), 0 at 30 s
ACTIVE_FULL, ACTIVE_ZERO = 10.0, 20.0    # chosen: onset -> faucet on (plug + turn on), no timed sequence found (U)
F_FULL, F_ZERO = 20.0, 60.0   # derived / chosen: the stem needs ~2 N, the lever ~3 N (0.3 N m at 0.1 m)
RIM_F_FULL, RIM_F_ZERO = 100.0, 300.0    # chosen: a hand or forearm propped on the rim while kneeling
LOG_TOL = 0.02                # chosen: a logged level within 2 cm of the plant model counts as consistent


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.stop = next(k for k, v in obj.items() if v.get("fixture") == "drain_stopper")
        self.fau = next(k for k, v in obj.items() if v.get("fixture") == "faucet_lever")
        fm = obj[self.fau]["flow_model"]
        self.on = float(fm["on_deg"]) * DEG
        self.q_max = float(obj[self.fau]["joint"]["range"][1])
        self.full_lpm = float(fm["flow_lpm_full"])
        self.t_cold, self.t_hot = float(fm["temp_cold_c"]), float(fm["temp_hot_c"])
        bt = C["bathtub"]
        self.tub = bt["entity"]
        self.area = float(bt["floor_area_m2"])
        self.lo = np.asarray(bt["interior_world"]["lo"], float)
        self.hi = np.asarray(bt["interior_world"]["hi"], float)
        self.level_key = bt["water"]["extras"][0]


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def stop_q(ctx):
    return fx_q(ctx, sc(ctx).stop)


def trip_q(ctx):
    """(T,) trip lever angle (rad, 0 = down / open, + = up toward closed): extra/tub_trip_q (the sim's hinge, logged
    by the trip lever's fixture hook); without it, the angle the object's own linkage gives from the plunger's logged
    slide (slide = lift (1 - q / travel))."""
    def build():
        s = sc(ctx)
        tl = fx_const(ctx, s.stop).get("trip_lever") or {}
        a = extra(ctx, f"{tl.get('joint', 'tub_trip_hinge').rsplit('_hinge', 1)[0]}_q")
        if a is not None:
            return np.nan_to_num(a)
        trav = float(tl.get("travel_rad", 40 * DEG))
        lift = float(fx_const(ctx, s.stop)["joint"]["range"][1])
        return trav * (1.0 - np.clip(stop_q(ctx), 0.0, lift) / lift)
    return ctx.memo("trip_q", build)


def water(ctx):
    """The plant model (judgment call 1): per frame flow (L/min), level (m), mean temperature (C)."""
    def build():
        s = sc(ctx)
        q = fx_q(ctx, s.fau)
        on = q >= s.on
        flow = np.where(on, s.full_lpm, 0.0)
        temp_in = s.t_cold + (s.t_hot - s.t_cold) * np.clip((q - s.on) / (s.q_max - s.on), 0, 1)
        sealed = stop_q(ctx) <= SEAT_M
        dt = 1.0 / ctx.hz / 60.0
        drain = float(ctx.C.get("bathtub", {}).get("water", {}).get("drain_lpm", DRAIN_LPM))
        V = np.zeros(ctx.T)
        H = np.zeros(ctx.T)
        v, h = 0.0, 0.0
        for i in range(ctx.T):
            dv = flow[i] * dt
            out = 0.0 if sealed[i] else min(v + dv, drain * dt)
            if v + dv > 1e-9:
                h = (h * v + temp_in[i] * dv) / (v + dv) if dv > 0 else h
            v = max(0.0, v + dv - out)
            V[i], H[i] = v, h
        level = V / 1000.0 / s.area
        return {"flow": flow, "temp_in": temp_in, "level": level, "temp": np.where(V > 0, H, np.nan), "on": on}
    return ctx.memo("water", build)


def body_on(ctx, ents):
    return ctx.ct.c(HY.body_entities(ctx.log), ents)


def e1(ctx):
    s = sc(ctx)
    q = stop_q(ctx)
    f = B.first_true((q <= SEAT_M) & (np.arange(ctx.T) > 0) & (q[0] > SEAT_M))
    if f is None:
        return None
    # v2: a HAND on the drain control (the trip lever) in the 0.5 s before (was: any body contact)
    return f if ctx.ct.c(HANDS, fx_ents(ctx, s.stop))[max(0, f - 30):f + 1].any() else None


def e2(ctx):
    s = sc(ctx)
    w = water(ctx)
    f = B.first_true(w["on"])
    if f is None:
        return None
    return f if ctx.ct.c(HANDS, fx_ents(ctx, s.fau))[max(0, f - 12):f + 1].any() else None


def e3(ctx):
    w = water(ctx)
    ok = w["on"] & (w["temp_in"] >= WARM_LO) & (w["temp_in"] <= WARM_HI)
    return B.first_held(ok, ctx.hz, WARM_S, ctx.event("E2"))


def e4(ctx):
    return B.first_true(water(ctx)["level"] >= LEVEL_LO, ctx.event("E2"))


def e5(ctx):
    s = sc(ctx)
    e4_ = ctx.event("E4")
    if e4_ is None:
        return None
    f = B.first_held(~water(ctx)["on"], ctx.hz, OFF_S, e4_)
    if f is None or not ctx.ct.c(HANDS, fx_ents(ctx, s.fau))[max(0, f - 60):f + 1].any():
        return None
    return f


def home_both(ctx, start):
    """v2: the first frame from `start` with BOTH wrists within 10 cm / 45 deg of their start, still."""
    ok = np.ones(ctx.T, bool)
    for side in ("L", "R"):
        hand = RH if side == "R" else LH
        p, q = lpose(ctx, hand.palm)
        d = np.linalg.norm(p - p[0], axis=-1)
        a = S.qdist(np.broadcast_to(q[0], q.shape), q)
        ok &= (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)
    return B.first_true(ok, start)


def e6(ctx):
    e5_ = ctx.event("E5")
    return None if e5_ is None else home_both(ctx, e5_ + 1)


EVENTS = [
    Event("E1", "Drain closed", e1, "the drain's plunger (from its logged pose) seated within 1 mm, a hand on the drain "
                                   "control (trip lever) in the 0.5 s before"),
    Event("E2", "Faucet on", e2, "the faucet lever (from its pose) past its on angle, a hand on it"),
    Event("E3", "Running warm", e3, "after E2: the inflow 37-41 C (plant model) for 2 s"),
    Event("E4", "Water 13 cm", e4, "after E2: the plant model's level >= 13 cm"),
    Event("E5", "Faucet off", e5, "after E4: the lever below its on angle for 1 s, a hand on it in the 1 s before"),
    Event("E6", "Arms back", e6, "after E5: both wrists within 10 cm / 45 deg of their start, still"),
]


def check_m1(ctx):
    return ev_order(ctx, [("E1", "<=", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                          ("E5", "<", "E6")])


def check_m2(ctx):
    """Balanced and out of the tub: the standing stance never lost (when logged), and no body link but the hands and
    forearms inside the tub's interior."""
    s = sc(ctx)
    st = stance(ctx)
    if st["any_lost"]:
        return ItemResult(0.0, {}, "The stance was lost (a fall).")
    keep = set(HANDS) | {LH.forearm, RH.forearm}
    inside = []
    for l in HY.body_entities(ctx.log):
        if l in keep:
            continue
        p = lpose(ctx, l)[0]
        if np.any(np.all((p >= s.lo + [0.02, 0.02, 0]) & (p <= s.hi - [0.02, 0.02, 0]), axis=-1)):
            inside.append(l)
    sc_ = 1.0 if not inside else 0.0
    return ItemResult(sc_, {"inside": inside}, "The person stays balanced and out of the tub (only hands / forearms "
                      "reach in)." if not inside else f"Body parts inside the tub: {', '.join(inside[:4])}.")


def check_m3(ctx):
    e2_, on = ctx.event("E2"), onset_frame(ctx)
    if e2_ is None or on is None or e2_ <= on:
        return ItemResult(0.0, {}, "Not timed: the faucet was never turned on (E2 not detected).")
    dur = float(ctx.t[e2_] - ctx.t[on])
    return ItemResult(B.ramp(dur, ACTIVE_FULL, ACTIVE_ZERO), {"duration_s": dur},
                      f"From movement onset to the faucet on (plug, then turn on): {dur:.1f} s (full credit <= "
                      f"{ACTIVE_FULL:.0f} s, 0 at {ACTIVE_ZERO:.0f} s).")


def check_m4(ctx):
    """v2: the palm of the hand that first touches the drain control (either side), from its own onset."""
    ents = fx_ents(ctx, sc(ctx).stop)
    first = {sd: B.first_true(ctx.ct.c(list(h.links), ents)) for sd, h in (("L", LH), ("R", RH))}
    first = {k: v for k, v in first.items() if v is not None}
    if not first:
        return ItemResult(0.0, {}, "No reach to the drain control detected.")
    side = min(first, key=first.get)
    hand = RH if side == "R" else LH
    on = onset_frame(ctx, side=side)
    f = B.first_true(ctx.ct.c(list(hand.links), ents), on) if on is not None else None
    if on is None or f is None or f <= on:
        return ItemResult(0.0, {"side": side}, "No reach to the drain control detected.")
    rho = S.straightness(lpose(ctx, hand.palm)[0][on:f + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho, "side": side},
                      f"Reach of the {'right' if side == 'R' else 'left'} hand to the drain control: path / straight "
                      f"line {rho:.2f} (full credit <= 1.6, 0 at 2.5).")


def check_end_home_both(ctx):
    """v2: both arms come back (the lower of the two wrists' scores)."""
    r = {sd: check_end_home(ctx, sd) for sd in ("L", "R")}
    lo = min(r, key=lambda k: r[k].score)
    return ItemResult(r[lo].score, {sd: v.evidence for sd, v in r.items()}, " ".join(v.note for v in r.values()))


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (faucet off) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, fx_ents(ctx, s.stop) + fx_ents(ctx, s.fau) + [s.tub, "floor"], ctx.event("E1"))


def check_c1(ctx):
    """v2: 0.5 x the trip lever flipped through >= TRIP_FRAC of its travel by TRIP_WIN_S after E1 + 0.5 x a hand
    on it in the 0.5 s before E1 (the lift-and-turn knob's 45-deg turn dropped out with the adaptation)."""
    s = sc(ctx)
    e1_ = ctx.event("E1")
    if e1_ is None:
        return ItemResult(0.0, {}, "The drain was never closed by the person (E1 not detected).")
    trav = float((fx_const(ctx, s.stop).get("trip_lever") or {}).get("travel_rad", 40 * DEG))
    flipped = float(trip_q(ctx)[:e1_ + 1 + int(round(TRIP_WIN_S * ctx.hz))].max())
    by_hand = bool(ctx.ct.c(HANDS, fx_ents(ctx, s.stop))[max(0, e1_ - 30):e1_ + 1].any())
    sc_ = 0.5 * (flipped >= TRIP_FRAC * trav) + 0.5 * by_hand
    return ItemResult(sc_, {"flipped_deg": np.degrees(flipped), "travel_deg": np.degrees(trav), "by_hand": by_hand},
                      f"As the drain sealed, the trip lever was flipped up {np.degrees(flipped):.0f} deg (needs >= "
                      f"{TRIP_FRAC * np.degrees(trav):.0f} of its {np.degrees(trav):.0f} deg travel), "
                      f"{'a hand on it' if by_hand else 'no hand on it'}.")


def check_c2(ctx):
    s = sc(ctx)
    e2_, e5_ = ctx.event("E2"), ctx.event("E5")
    a = e2_ is not None
    b = e5_ is not None
    return ItemResult(0.5 * a + 0.5 * b, {}, f"The faucet lever was turned on {'by a hand' if a else '(not by a hand)'} "
                      f"and off {'by a hand' if b else '(not by a hand)'}.")


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (stopper closed) not detected"


def check_c3(ctx):
    """Net force (rubric.md section 9): the larger of the peak NET hand forces on the stopper and on the faucet (0.1 s running mean): a
    pinch of the knob or the lever cancels."""
    s = sc(ctx)
    pk = max(peak_net(ctx, fx_ents(ctx, s.stop), links=HANDS)[0], peak_net(ctx, fx_ents(ctx, s.fau), links=HANDS)[0])
    return ItemResult(B.ramp(pk, F_FULL, F_ZERO), {"peak_N": pk}, f"Peak net hand force on the stopper / faucet {pk:.0f} "
                      f"N (they need ~2-3 N; full credit <= {F_FULL:.0f} N, 0 at {F_ZERO:.0f} N).")


def check_c4(ctx):
    s = sc(ctx)
    # v2: hands may touch the tub anywhere (a palm propped on the 40 mm rim overhangs its edges; the reach to the
    # overflow lever brushes the end wall); forearms / legs / feet / pelvis unchanged
    allowed = {"hands": fx_ents(ctx, s.stop) + fx_ents(ctx, s.fau) + [s.tub],
               "forearms": [f"{s.tub}:top"], "legs": ["floor"], "feet": ["floor"], "pelvis": [f"{s.tub}:top"]}
    return K.check_allowed_contacts(allowed)(ctx)


def check_c5(ctx):
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), sc(ctx).tub)
    return ItemResult(B.ramp(pk, RIM_F_FULL, RIM_F_ZERO), {"peak_N": pk},
                      f"Peak body force on the tub {pk:.0f} N (a hand propped on the rim is normal; full credit <= "
                      f"{RIM_F_FULL:.0f} N, 0 at {RIM_F_ZERO:.0f} N).")


def check_x1(ctx):
    ok = ctx.event("E1") is not None and bool(stop_q(ctx)[-1] <= SEAT_M)
    return ItemResult(float(ok), {"stopper_end_m": float(stop_q(ctx)[-1])},
                      "The drain was closed by the person and is sealed at the end." if ok else
                      f"Drain not sealed by the person at the end (plunger {stop_q(ctx)[-1] * 1000:.1f} mm up).")


def _band(x, z0, lo, hi, z1):
    return K.band(x, z0, lo, hi, z1)


def check_x2(ctx):
    s = sc(ctx)
    lv = float(water(ctx)["level"][-1])
    sc_ = _band(lv, LEVEL_ZERO_LO, LEVEL_LO, LEVEL_HI, LEVEL_ZERO_HI) if ctx.event("E2") is not None else 0.0
    logged = extra(ctx, s.level_key)
    cons = ""
    if logged is not None:
        d = abs(float(logged[-1]) - lv)
        cons = f"; the logged level differs by {d * 100:.1f} cm" + (" (inconsistent: not used)" if d > LOG_TOL else "")
    return ItemResult(sc_, {"level_m": lv}, f"Water {lv * 100:.1f} cm deep at the end (plant model; full credit "
                      f"{LEVEL_LO * 100:.0f}-{LEVEL_HI * 100:.0f} cm, 0 at {LEVEL_ZERO_LO * 100:.0f} / "
                      f"{LEVEL_ZERO_HI * 100:.0f} cm){cons}.")


def check_x3(ctx):
    """Warm needs depth (rubric.md section 9): the temperature band x X2's depth band at the end, so a warm puddle earns little."""
    w = water(ctx)
    tm = float(w["temp"][-1]) if np.isfinite(w["temp"][-1]) else float("nan")
    lv = float(w["level"][-1])
    depth = _band(lv, LEVEL_ZERO_LO, LEVEL_LO, LEVEL_HI, LEVEL_ZERO_HI)
    sc_ = (_band(tm, WARM_ZERO_LO, WARM_LO, WARM_HI, WARM_ZERO_HI) if np.isfinite(tm) else 0.0) * depth
    return ItemResult(sc_, {"temp_c": tm, "depth_factor": depth}, f"The bath is {tm:.1f} C at the end (plant model; full "
                      f"credit {WARM_LO:.0f}-{WARM_HI:.0f} C, 0 at {WARM_ZERO_LO:.0f} / {WARM_ZERO_HI:.0f} C) x the depth "
                      f"factor {depth:.2f} ({lv * 100:.1f} cm deep).")


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (faucet on) not detected"


def check_x4(ctx):
    off = not bool(water(ctx)["on"][-1])
    return ItemResult(float(off), {}, "The faucet is off at the end." if off else "The faucet is still running at the end.")


def gate_e4(ctx):
    return ctx.event("E4") is not None, "E4 (water at 13 cm) not detected"


def check_x5(ctx):
    e5_ = ctx.event("E5")
    if e5_ is None:
        return ItemResult(0.0, {}, "Never shut off after the water reached 13 cm (E5 not detected).")
    f15 = B.first_true(water(ctx)["level"] >= TARGET_M)
    dt = 0.0 if f15 is None or e5_ <= f15 else float(ctx.t[e5_] - ctx.t[f15])
    return ItemResult(B.ramp(dt, SHUT_FULL, SHUT_ZERO), {"delay_s": dt},
                      f"Shut off {dt:.1f} s after the water reached 15 cm (0 if before it; full credit <= "
                      f"{SHUT_FULL:.0f} s, 0 at {SHUT_ZERO:.0f} s: watching the level).")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order (plug first)", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays balanced and out of the tub", 8, check_m2, multiplier="progress"),
    Item("M3", "motion", "Body", "Plugging and turning on take a person-like time", 3, check_m3),
    Item("M4", "motion", "Wrist", "The hand reaches directly to the drain control", 2, check_m4),
    Item("M5", "motion", "Arms", "The arms come back at the end", 2, check_end_home_both, gate=gate_e5, gate_label="E5"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hand", "The drain control (trip lever) operated by hand", 7, check_c1),
    Item("C2", "contact", "Hand", "The faucet handle is turned on and off by hand", 6, check_c2),
    Item("C3", "contact", "Hand", "Person-like forces on the drain control and the faucet", 6, check_c3, gate=gate_e1,
         gate_label="E1"),
    Item("C4", "contact", "All links", "Only allowed contacts (hands on the fixtures and the tub, legs on the floor)", 6,
         check_c4, multiplier="progress"),
    Item("C5", "contact", "Body", "No heavy leaning on the tub", 5, check_c5, gate=gate_e1, gate_label="E1"),
    Item("X1", "manipulation", "Drain", "Drain sealed", 8, check_x1),
    Item("X2", "manipulation", "Water", "Water about 15 cm deep", 10, check_x2),
    Item("X3", "manipulation", "Water", "The water is warm", 10, check_x3, gate=gate_e2, gate_label="E2"),
    Item("X4", "manipulation", "Faucet", "Faucet off at the end", 10, check_x4, gate=gate_e4, gate_label="E4"),
    Item("X5", "manipulation", "Faucet", "Shut off when the water reaches the depth (monitoring)", 7, check_x5,
         gate=gate_e4, gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="fill_bathtub", title="Plug the tub and fill it with warm water", items=list(ITEMS),
                  events=list(EVENTS))
