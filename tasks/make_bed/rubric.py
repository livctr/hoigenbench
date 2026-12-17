"""make_bed rubric (status pending_physics): tasks/make_bed/source/rubric.md.

ADL-031 "Make the bed" (tasks/adl_library.csv): pull the comforter up to the head of the bed, smooth it flat, place the
pillow centred at the head. Success: comforter covers the mattress evenly; pillow centred at the head. 100 = Motion 25 +
Contact 30 + Manipulation 45. Written against the PLANNED comforter (cloth): its centroid frame `comforter` and the
bed's planned extras (constants bed.comforter.extras); the pillow is real (a rigid stand-in). CHOICES (rubric.md s.6):
  1. "Covers the mattress evenly" = cover fraction >= 0.90, the left / right overhangs within 10 cm of each other, the
     head edge within 30 cm of the headboard (room for the pillow), from the planned extras, re-checked against the
     comforter's centroid (it must have moved >= 0.4 m toward the head with a hand on it).
  2. "Smooth it flat" = RMS height over the mattress <= 3 cm (planned extra) after palm strokes on it.
  3. "Pillow centred at the head" = its centre in the bed's pillow zone (constants), lying flat (tilt <= 20 deg), on
     the bed (not on the floor), untouched.
  4. Walking is free (the person may walk around the bed); falling is not (M2).
Changes (rubric.md section 9): 5. "pulled" needs a hand on the comforter on >= 50 % of the frames in which its
centroid moves (was: > 20 % of the frames since the episode start); 6. the head gap 0.60 m (the text's "a little below
where the pillow goes"; was 0.30); 7. smoothing strokes = net sweeps of palm-contact runs >= 10 cm (rubbing in place
counts nothing); 8. E3 / C2 / X2 are searched after the pull, not after E2's evenness; C3's two-hand pick-up held 0.2 s.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import rubric as K

# ---- whole-body block: identical in every rubric.py that carries it.
# Standing-body signals (the static stance, logged as extra/stance_*), the
# balance item, allowed contacts, peak support forces, plausibility. Pure log functions (no sim / skills imports).
DEG = np.pi / 180
LH, RH = SOMA.hand("L"), SOMA.hand("R")
HANDS = list(LH.links) + list(RH.links)
FEET = ["LeftFoot", "LeftToeBase", "RightFoot", "RightToeBase"]
OBJ_TOUCH_N = 0.01           # chosen (drink_water CHOICE 10): object-object / object-furniture contacts
MARGIN_FULL, MARGIN_ZERO = 0.020, 0.0  # chosen: full credit while the extrapolated COM stays >= 20 mm inside the
                             # functional base of support (stance.Balance's monitor: King 1994 / Holbein & Redfern 1997,
                             # derived), 0 at its edge (where the stance is declared lost after 0.1 s)
FEET_DRIFT_M = 0.03          # chosen: the feet stay planted (a static stance cannot step; > 3 cm = slid or lifted)
HOME_M, HOME_ANG = 0.10, 45 * DEG      # chosen: standing "arm hangs again" = R wrist within 10 cm / 45 deg of t = 0
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1   # chosen (as drink_water M6)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0   # placeholder (as drink_water CHOICE 7)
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
# ---- end of the whole-body block ------------------------------------------------------------------------------------

# ---- thresholds ---------------------------------------------------------------------------------------------------
COVER = 0.90                  # chosen: the comforter covers >= 90 % of the mattress top
SYM_M = 0.10                  # chosen: left and right overhangs within 10 cm of each other ("evenly")
HEAD_GAP_M = 0.60             # chosen (CHOICE 6, was 0.30): the comforter's head edge within 60 cm of the headboard: the
                             # text's "a little below where the pillow goes" (pillow depth 0.51 m + ~10 cm)
MOVING_V = 0.02               # chosen (CHOICE 5): the comforter's centroid "moves" above 2 cm/s
PULL_HAND_FRAC = 0.5          # chosen (CHOICE 5): a hand on it on >= 50 % of the frames in which it moves
SWEEP_MIN_M = 0.10            # chosen (CHOICE 7): a smoothing stroke = one palm-contact run with a net sweep >= 10 cm
PULL_M = 0.40                 # chosen: the comforter's centroid moves >= 40 cm toward the head
FLAT_FULL, FLAT_ZERO = 0.03, 0.08        # chosen: RMS height over the mattress (m)
PILLOW_TILT = 20 * DEG        # chosen: lying flat
STROKE_M = 0.20               # chosen: a smoothing stroke = a palm moving >= 20 cm while on the comforter
FLOOR_FRAC = 0.05             # chosen: <= 5 % of the comforter on the floor
BED_F_FULL, BED_F_ZERO = 60.0, 200.0     # chosen: hands pressing while smoothing vs leaning the body on the bed
FALL_Z = 0.60                 # chosen: the pelvis below 0.60 m = a fall (standing ~0.95 m)
TIME_FULL, TIME_ZERO = 60.0, 120.0       # chosen: making a queen bed's comforter + pillow; no timed sequence found (U)


class Scene:
    def __init__(self, C: dict):
        b = C["bed"]
        self.bed, self.mat = b["entity"], b["mattress_entity"]
        self.zone = b["pillow_zone"]
        self.top_z = float(b["mattress_top"]["z"])
        self.head_y = float(b["head_y"])
        self.ex = b["comforter"]["extras"]
        obj = C["objects"]
        self.pillow = next(k for k, v in obj.items() if v.get("kind") == "grasp_object")
        self.comforter = "comforter"


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def has_comforter(ctx):
    return sc(ctx).comforter in (ctx.log.meta.get("object_names") or [])


def cx(ctx, key):
    a = extra(ctx, key)
    return np.full(ctx.T, np.nan) if a is None else a


def even_mask(ctx):
    s = sc(ctx)
    cov = cx(ctx, "comforter_cover_frac")
    ol, orr = cx(ctx, "comforter_overhang_l_m"), cx(ctx, "comforter_overhang_r_m")
    gap = cx(ctx, "comforter_head_gap_m")
    return (np.nan_to_num(cov) >= COVER) & (np.abs(np.nan_to_num(ol - orr, nan=9)) <= SYM_M) & \
        (np.nan_to_num(gap, nan=9) <= HEAD_GAP_M)


def pulled(ctx):
    """The comforter's centroid moved >= PULL_M toward the head with a hand on it during the move."""
    s = sc(ctx)
    if not has_comforter(ctx):
        return None
    p = pose(ctx, s.comforter)[0]
    f = B.first_true(p[:, 1] >= p[0, 1] + PULL_M)
    if f is None:
        return None
    v = B.lin_speed(p, ctx.hz)[:f + 1]
    mv = v > MOVING_V
    on = ctx.ct.c(HANDS, s.comforter)[:f + 1]
    return f if mv.any() and on[mv].mean() >= PULL_HAND_FRAC else None


def e1(ctx):
    s = sc(ctx)
    if not has_comforter(ctx):
        return None
    return B.first_held(ctx.ct.c(HANDS, s.comforter), ctx.hz, HOLD_S)


def e2(ctx):
    f = pulled(ctx)
    return None if f is None else B.first_true(even_mask(ctx), f)


def strokes_after(ctx, f0):
    """CHOICE 7: palm strokes on the comforter after frame f0: the sum of the NET horizontal sweeps of the palm-contact
    runs that sweep >= SWEEP_MIN_M (rubbing in place sums to nothing) (m)."""
    s = sc(ctx)
    tot = 0.0
    for hand in (LH, RH):
        on = ctx.ct.c(hand.palm, s.comforter)[f0:]
        p = lpose(ctx, hand.palm)[0][f0:]
        st, en = B.runs(on)
        for a, b in zip(st, en):
            d = float(np.linalg.norm(p[b - 1, :2] - p[a, :2]))
            tot += d if d >= SWEEP_MIN_M else 0.0
    return tot


def e3(ctx):
    """CHOICE 8: the smoothing is searched after the PULL (pulled()), not after E2's evenness."""
    f = pulled(ctx)
    if f is None or strokes_after(ctx, f) < STROKE_M:
        return None
    return B.first_true(np.nan_to_num(cx(ctx, "comforter_flat_rms_m"), nan=9) <= FLAT_FULL, f)


def pillow_ok(ctx):
    def build():
        s = sc(ctx)
        p, q = pose(ctx, s.pillow)
        z = s.zone
        inside = (p[:, 0] >= z["x"][0]) & (p[:, 0] <= z["x"][1]) & (p[:, 1] >= z["y"][0]) & (p[:, 1] <= z["y"][1])
        flat = S.tilt(q) <= PILLOW_TILT
        on_bed = p[:, 2] >= s.top_z - 0.02
        return inside & flat & on_bed & ~ctx.ct.c(HY.body_entities(ctx.log), s.pillow)
    return ctx.memo("pillow_ok", build)


def e4(ctx):
    s = sc(ctx)
    moved = K.held_lifted(ctx, "R", s.pillow).holds | K.held_lifted(ctx, "L", s.pillow).holds | \
        ctx.ct.c(HANDS, s.pillow)
    f0 = B.first_true(moved)
    return None if f0 is None else B.first_held(pillow_ok(ctx), ctx.hz, 0.5, f0)


def e5(ctx):
    a, b = ctx.event("E3"), ctx.event("E4")
    if a is None or b is None:
        return None
    s = sc(ctx)
    free = ~ctx.ct.c(HY.body_entities(ctx.log), [s.pillow, s.comforter])
    return B.first_held(free, ctx.hz, 1.0, max(a, b))


EVENTS = [
    Event("E1", "Comforter taken", e1, "a hand on the (planned) comforter for >= 0.2 s"),
    Event("E2", "Comforter pulled up", e2, "its centroid 40 cm nearer the head (hands on it), covering >= 90 %, even, "
                                          "its head edge <= 30 cm from the headboard"),
    Event("E3", "Smoothed flat", e3, "after E2 and >= 20 cm of palm strokes on it: RMS height <= 3 cm"),
    Event("E4", "Pillow placed", e4, "after the pillow is first handled: its centre in the pillow zone, flat, on the "
                                    "bed, untouched, 0.5 s"),
    Event("E5", "Hands off", e5, "after E3 and E4: no body contact with the comforter or the pillow for 1 s"),
]


def check_m1(ctx):
    return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<=", "E5")])


def check_m2(ctx):
    st = stance(ctx)
    pz = np.asarray(ctx.log.arrays["root_pos"], np.float64)[:, 2]
    fell = st["any_lost"] and not (ctx.log.meta or {}).get("walking") or float(pz.min()) < FALL_Z
    return ItemResult(0.0 if fell else 1.0, {"pelvis_min_z": float(pz.min())},
                      "The person fell (or lost the stance)." if fell else
                      f"No fall: the pelvis stayed above {FALL_Z:.2f} m (lowest {pz.min():.2f} m).")


def check_m3(ctx):
    e = [ctx.event("E3"), ctx.event("E4")]
    on = onset_frame(ctx)
    if None in e or on is None:
        return ItemResult(0.0, {}, "Not timed: the comforter was not smoothed or the pillow not placed (E3 / E4).")
    dur = float(ctx.t[max(e)] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the bed made: {dur:.0f} s (full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def check_m4(ctx):
    e1_, on = ctx.event("E1"), onset_frame(ctx)
    if e1_ is None or on is None or e1_ <= on:
        return ItemResult(0.0, {}, "No reach to the comforter detected.")
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:e1_ + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"Reach to the comforter: path / straight line {rho:.2f} "
                                                           "(full credit <= 1.6, 0 at 2.5).")


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (hands off) not detected"


def check_m6(ctx):
    s = sc(ctx)
    ents = [s.bed, s.mat, s.pillow, "floor"] + ([s.comforter] if has_comforter(ctx) else [])
    return check_plausible(ctx, ents, ctx.event("E1"))


def check_c1(ctx):
    s = sc(ctx)
    e1_, e2_ = ctx.event("E1"), ctx.event("E2")
    if e1_ is None:
        return ItemResult(0.0, {}, "The comforter was never taken (E1 not detected).")
    end = e2_ if e2_ is not None else ctx.T - 1
    fingers = [l for h in (LH, RH) for l in h.links if l != h.palm]
    fr = float(ctx.ct.c(fingers, s.comforter)[e1_:end + 1].mean())
    return ItemResult(B.ramp(fr, 0.7, 0.3), {"finger_frac": fr},
                      f"While pulling the comforter up, fingers gripped it {fr:.0%} of frames (full credit >= 70 %).")


def check_c2(ctx):
    e2_ = pulled(ctx)
    if e2_ is None:
        return ItemResult(0.0, {}, "The comforter was never pulled up by hand.")
    st = strokes_after(ctx, e2_)
    return ItemResult(B.ramp(st, 2 * STROKE_M, 0.0), {"stroke_m": st},
                      f"Palm strokes on the comforter after pulling it up: {st:.2f} m (full credit >= {2 * STROKE_M:.1f} m).")


def check_c3(ctx):
    s = sc(ctx)
    h = K.held_lifted(ctx, "R", s.pillow).holds | K.held_lifted(ctx, "L", s.pillow).holds
    both = K.grasped_by(ctx, "R", s.pillow, opposer="palm").holds | K.grasped_by(ctx, "L", s.pillow,
                                                                                opposer="palm").holds
    ok = bool(h.any() or B.first_held(ctx.ct.c(LH.links, s.pillow) & ctx.ct.c(RH.links, s.pillow), ctx.hz, HOLD_S)
              is not None)
    return ItemResult(float(ok), {}, "The pillow was picked up (in a grasp or between both hands)." if ok else
                      "The pillow was never picked up (pushed along at most).")


def check_c4(ctx):
    s = sc(ctx)
    ents = [s.pillow, f"{s.mat}:top"] + ([s.comforter] if has_comforter(ctx) else [])
    return K.check_allowed_contacts({"hands": ents, "forearms": ents, "feet": ["floor"]})(ctx)


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (comforter taken) not detected"


def check_c5(ctx):
    s = sc(ctx)
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), [s.bed, s.mat])
    return ItemResult(B.ramp(pk, BED_F_FULL, BED_F_ZERO), {"peak_N": pk},
                      f"Peak body force on the bed {pk:.0f} N (smoothing presses ~10-30 N; full credit <= "
                      f"{BED_F_FULL:.0f} N, 0 at {BED_F_ZERO:.0f} N: leaning or kneeling on it).")


def check_x1(ctx):
    f = ctx.T - 1
    st = stance(ctx)
    cov = float(cx(ctx, "comforter_cover_frac")[f])
    ok = bool(even_mask(ctx)[f]) and pulled(ctx) is not None and not (st["any_lost"] and float(
        np.asarray(ctx.log.arrays["root_pos"])[:, 2].min()) < FALL_Z)
    return ItemResult(float(ok), {"cover": cov}, f"At the end the comforter covers {cov:.0%} of the mattress" +
                      (", evenly, pulled up by the person." if ok else " (needs >= 90 %, even left / right, its head edge "
                       "<= 30 cm from the headboard, pulled up by the person)."))


def check_x2(ctx):
    r = float(cx(ctx, "comforter_flat_rms_m")[-1])
    sc_ = B.ramp(r, FLAT_FULL, FLAT_ZERO) if np.isfinite(r) and pulled(ctx) is not None else 0.0
    return ItemResult(sc_, {"rms_m": r}, f"At the end the comforter's RMS height over the mattress is {r * 100:.1f} cm "
                                         f"(full credit <= {FLAT_FULL * 100:.0f} cm, 0 at {FLAT_ZERO * 100:.0f} cm).")


def check_x3(ctx):
    ok = bool(pillow_ok(ctx)[-1])
    p = pose(ctx, sc(ctx).pillow)[0][-1]
    return ItemResult(float(ok), {"pillow_xy": [float(p[0]), float(p[1])]},
                      "At the end the pillow lies centred at the head, flat, untouched." if ok else
                      f"At the end the pillow is not centred at the head (centre at x {p[0]:.2f}, y {p[1]:.2f} m).")


def check_x4(ctx):
    s = sc(ctx)
    ff = float(np.nan_to_num(cx(ctx, "comforter_floor_frac")[-1]))
    pil = bool(oc(ctx, s.pillow, "floor")[-1])
    ok = ff <= FLOOR_FRAC and not pil
    return ItemResult(float(ok), {"comforter_floor_frac": ff, "pillow_on_floor": pil},
                      f"Nothing on the floor at the end (comforter {ff:.0%} on the floor, limit {FLOOR_FRAC:.0%}; the pillow "
                      f"{'on' if pil else 'off'} the floor).")


def check_x5(ctx):
    f = ctx.event("E5")
    return ItemResult(float(f is not None), {}, "The hands leave the made bed alone." if f is not None else
                      "The hands never leave the comforter and pillow alone after making the bed (E5).")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "No fall", 8, check_m2, multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to the comforter", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e5, gate_label="E5"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hands", "The comforter is gripped with the fingers to pull it", 7, check_c1),
    Item("C2", "contact", "Hands", "\"Smooth it flat\" with palm strokes", 6, check_c2),
    Item("C3", "contact", "Hands", "The pillow is picked up (not pushed)", 6, check_c3),
    Item("C4", "contact", "All links", "Only the hands and forearms touch the bedding", 6, check_c4,
         multiplier="progress"),
    Item("C5", "contact", "Body", "No leaning or kneeling on the bed", 5, check_c5, gate=gate_e1, gate_label="E1"),
    Item("X1", "manipulation", "Comforter", "Comforter covers the mattress evenly", 15, check_x1),
    Item("X2", "manipulation", "Comforter", "The comforter is smooth", 10, check_x2),
    Item("X3", "manipulation", "Pillow", "Pillow centred at the head", 12, check_x3),
    Item("X4", "manipulation", "Bedding", "Nothing on the floor", 4, check_x4, gate=gate_e1, gate_label="E1"),
    Item("X5", "manipulation", "Hands", "The made bed is left alone", 4, check_x5),
]


def build_rubric() -> Rubric:
    return Rubric(task="make_bed", title="Make the bed", items=list(ITEMS), events=list(EVENTS))
