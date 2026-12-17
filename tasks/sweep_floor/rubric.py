"""sweep_floor rubric (DRAFT): tasks/sweep_floor/source/rubric.md on simulation logs.

ADL-065 "Sweep the kitchen floor" (tasks/adl_library.csv): sweep the debris into a pile, hold the dustpan flat to
the floor, sweep the pile in, empty it into the trash, return the broom and dustpan to the corner. Success: floor
clear of debris; tools back in the corner. 100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers from
log.constants (sweep_set.py); thresholds labelled in source/rubric.md section 5. CHOICES (rubric.md s.6):
  1. The debris is judged from the logged particle positions (log["particles"]): "piled" = >= 80 % of the pieces
     within 15 cm of their median point; "in the pan" / "in the bin" = inside the pan's interior box (pan frame) / the
     bin's interior box. Each needs the action: the pile and the pan transfer need broom-debris contacts, the bin
     transfer needs the dustpan held (a hand on it) while the pieces enter the bin.
  2. A body link touching the debris is a violation (C4): the task is to sweep, not to pick crumbs up by hand.
  3. "Back in the corner": the broom leaning on the wall it started on, the dustpan standing on its pan, each within
     25 cm of where it started, untouched and still.
  4. Balance (M2); a lost stance ends the episode and voids the end state (X3, X5).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import rubric as K

# ---- standing whole-body block: identical in every standing-task rubric.py that carries it.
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
# ---- end of the standing whole-body block ------------------------------------------------------------------------------

# ---- thresholds ---------------------------------------------------------------------------------------------------
PILE_R = 0.15                # chosen: a pile = within 15 cm of the pieces' median point (a dustpan is 0.30 m wide)
FRAC = 0.80                  # chosen: "the debris" = >= 80 % of the pieces (a few crumbs escape a real sweep too)
CLEAR_FULL, CLEAR_ZERO = 0.20, 0.50      # chosen: floor clear = <= 20 % of the pieces not in the bin (v10: was 10 %)
PAN_FLAT_DEG = 15.0          # chosen: "flat to the floor": the pan within 15 deg of level, on the floor
HOLD_PAN_S = 0.5             # chosen
PAN_NEAR_M = 0.35            # chosen: the pan within 35 cm of the pieces' median point (in front of the pile)
BACK_M = 0.25                # chosen: tools "back in the corner" = within 25 cm of where they started
STAND_DEG = 10.0             # chosen: the dustpan standing on its pan
TWO_HAND_FULL, TWO_HAND_ZERO = 0.5, 0.1  # chosen: C1 fraction of the sweep with both hands on the broom
HEAD_FULL, HEAD_ZERO = 0.4, 0.1          # chosen: C2 fraction of the sweep with the broom head on the floor
HANDLE_TOP = 0.6             # chosen: C3 "by its handle" = a hand contact in the upper 40 % of the dustpan's height
SUPPORT_F_FULL, SUPPORT_F_ZERO = 30.0, 100.0   # chosen: a hand on the counter vs leaning on it
BROOM_F_FULL, BROOM_F_ZERO = 60.0, 150.0       # chosen: broom head on the floor (sweeping presses ~10-40 N, U)
TIME_FULL, TIME_ZERO = 45.0, 90.0        # chosen: ~6 phases; no timed human sweeping sequence found (U)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.broom = next(k for k, v in obj.items() if v.get("kind") == "broom")
        self.pan = next(k for k, v in obj.items() if v.get("kind") == "dustpan")
        self.pc = obj[self.pan]
        self.p_lo = np.asarray(self.pc["interior"]["lo"], float)
        self.p_hi = np.asarray(self.pc["interior"]["hi"], float)
        self.pan_h = float(self.pc["aabb"][1][2])
        bins = [(k, v) for k, v in C.items() if isinstance(v, dict) and v.get("kind") == "trash_bin"]
        self.bin, bc = bins[0]
        self.b_lo = np.asarray(bc["interior_world"]["lo"], float)
        self.b_hi = np.asarray(bc["interior_world"]["hi"], float)
        walls = [(k, v) for k, v in C.items() if isinstance(v, dict) and v.get("kind") == "walls"]
        self.walls = walls[0][0]
        self.debris = C["debris"]["entity"]
        self.n = int(C["debris"]["n"])
        self.table = C.get("table", {}).get("entity", "table")


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def P(ctx):
    return ctx.memo("P", lambda: np.asarray(ctx.log.arrays["particles"], np.float64).reshape(ctx.T, -1, 3))


def piled_frac(ctx):
    def build():
        p = P(ctx)[:, :, :2]
        med = np.median(p, axis=1, keepdims=True)
        return (np.linalg.norm(p - med, axis=-1) <= PILE_R).mean(axis=1)
    return ctx.memo("piled", build)


def in_pan(ctx):
    def build():
        s = sc(ctx)
        pp, pq = pose(ctx, s.pan)
        loc = S.qinvrot(pq[:, None, :], P(ctx) - pp[:, None, :])
        return np.all((loc >= s.p_lo - [0, 0.01, 0.005]) & (loc <= s.p_hi + [0, 0, 0.02]), axis=-1)
    return ctx.memo("in_pan", build)


def in_bin(ctx):
    # CHOICE SF-2 (hole 22 analogue): pieces still in the dustpan are not in the bin, so a full pan lowered into
    # the bin's mouth and carried back is not "emptied into the trash" (E5 / X4).
    s = sc(ctx)
    return ctx.memo("in_bin", lambda: np.all((P(ctx) >= s.b_lo) & (P(ctx) <= s.b_hi), axis=-1) & ~in_pan(ctx))


def on_floor(ctx):
    return ctx.memo("on_floor", lambda: (P(ctx)[:, :, 2] < 0.02) & ~in_pan(ctx) & ~in_bin(ctx))


def held(ctx, obj):
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def touched(ctx, obj):
    return ctx.ct.c(HY.body_entities(ctx.log), obj)


def broom_on_debris(ctx):
    s = sc(ctx)
    return oc(ctx, s.broom, s.debris)


# ---- events -------------------------------------------------------------------------------------------------------
def e1(ctx):
    s = sc(ctx)
    return B.first_held(held(ctx, s.broom) & ~oc(ctx, s.broom, s.walls), ctx.hz, HOLD_S)


def e2(ctx):
    e1_ = ctx.event("E1")
    if e1_ is None:
        return None
    on_fl = np.median(P(ctx)[:, :, 2], axis=1) < 0.03          # a pile ON THE FLOOR (not in the pan or the bin)
    f = B.first_true((piled_frac(ctx) >= FRAC) & on_fl, e1_)
    if f is None or not broom_on_debris(ctx)[e1_:f + 1].any() or piled_frac(ctx)[0] >= FRAC:
        return None
    return f


def pan_ready(ctx):
    s = sc(ctx)
    return held(ctx, s.pan) & oc(ctx, s.pan, "floor") & (S.tilt(pose(ctx, s.pan)[1]) <= PAN_FLAT_DEG * DEG) & \
        ~oc(ctx, s.pan, s.walls)


def e3(ctx):
    """The dustpan held flat on the floor NEAR THE DEBRIS (its pan within PAN_NEAR_M of the pieces' median point)."""
    s = sc(ctx)
    pp = pose(ctx, s.pan)[0]
    med = np.median(P(ctx), axis=1)
    near = np.linalg.norm(pp[:, :2] - med[:, :2], axis=-1) <= PAN_NEAR_M
    return B.first_held(pan_ready(ctx) & (pp[:, 2] < 0.02) & near, ctx.hz, HOLD_PAN_S)


def e4(ctx):
    e3_ = ctx.event("E3")
    if e3_ is None:
        return None
    f = B.first_true((in_pan(ctx).mean(axis=1) >= FRAC) & held(ctx, sc(ctx).pan), e3_)
    if f is None or not broom_on_debris(ctx)[e3_:f + 1].any():
        return None
    return f


def e5(ctx):
    e4_ = ctx.event("E4")
    if e4_ is None:
        return None
    f = B.first_true(in_bin(ctx).mean(axis=1) >= FRAC, e4_)
    if f is None or not held(ctx, sc(ctx).pan)[max(e4_, f - B.n_frames(1.0, ctx.hz)):f + 1].any():
        return None
    return f


def tools_back(ctx):
    def build():
        s = sc(ctx)
        bp, bq = pose(ctx, s.broom)
        pp, pq = pose(ctx, s.pan)
        b_ok = oc(ctx, s.broom, s.walls) & ~touched(ctx, s.broom) & \
            (np.linalg.norm(bp[:, :2] - bp[0, :2], axis=-1) <= BACK_M) & B.stationary(bp, bq, ctx.hz)
        p_ok = (S.tilt(pq) <= STAND_DEG * DEG) & oc(ctx, s.pan, "floor") & ~touched(ctx, s.pan) & \
            (np.linalg.norm(pp[:, :2] - pp[0, :2], axis=-1) <= BACK_M) & B.stationary(pp, pq, ctx.hz)
        return b_ok, p_ok
    return ctx.memo("tools_back", build)


def e6(ctx):
    b, p = tools_back(ctx)
    return B.first_held(b & p, ctx.hz, HOLD_S, B.after(ctx.event("E5")))


def e7(ctx):
    e6_ = ctx.event("E6")
    return None if e6_ is None else home_frame(ctx, e6_ + 1)


EVENTS = [
    Event("E1", "Broom taken", e1, "a hand grasps the broom >= 0.2 s, off the wall"),
    Event("E2", "Debris piled", e2, "after E1: >= 80 % of the pieces within 15 cm of their median, the broom having "
                                   "touched the debris"),
    Event("E3", "Dustpan held flat", e3, "a hand holds the dustpan, its pan on the floor within 15 deg of level and "
                                        "within 35 cm of the debris, 0.5 s"),
    Event("E4", "Debris in the pan", e4, "after E3: >= 80 % of the pieces inside the pan, held, the broom having "
                                        "touched the debris"),
    Event("E5", "Debris in the trash", e5, "after E4: >= 80 % inside the bin, the dustpan held within the last 1 s"),
    Event("E6", "Tools back", e6, "after E5: broom on its wall and dustpan standing, each within 25 cm of its start, "
                                 "untouched, still"),
    Event("E7", "Arms hang again", e7, "after E6: R wrist within 10 cm / 45 deg of its start, still"),
]


# ---- items --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                          ("E5", "<", "E6"), ("E6", "<", "E7")])


def check_m3(ctx):
    e6_, on = ctx.event("E6"), onset_frame(ctx)
    if e6_ is None or on is None:
        return ItemResult(0.0, {}, "Not timed: the tools were never put back after emptying the pan (E6 not detected).")
    dur = float(ctx.t[e6_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the tools back (E6): {dur:.0f} s (full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def check_m4(ctx):
    e1_, on = ctx.event("E1"), onset_frame(ctx)
    if e1_ is None or on is None or e1_ <= on:
        return ItemResult(0.0, {}, "No reach to the broom detected.")
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:e1_ + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"Reach to the broom: path / straight line {rho:.2f} (full "
                                                           "credit <= 1.6, 0 at 2.5).")


def gate_e6(ctx):
    return ctx.event("E6") is not None, "E6 (tools back) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, [s.broom, s.pan, s.bin, s.walls, s.table, "floor"], ctx.event("E1"))


def sweep_window(ctx):
    e1_ = ctx.event("E1")
    if e1_ is None:
        return None
    end = ctx.event("E2") if ctx.event("E2") is not None else min(ctx.T - 1, e1_ + B.n_frames(20.0, ctx.hz))
    return slice(e1_, end + 1)


def check_c1(ctx):
    s = sc(ctx)
    w = sweep_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "The broom was never taken (E1 not detected).")
    both = ctx.ct.c(RH.links, s.broom) & ctx.ct.c(LH.links, s.broom)
    fr = float(both[w].mean())
    return ItemResult(B.ramp(fr, TWO_HAND_FULL, TWO_HAND_ZERO), {"two_hand_frac": fr},
                      f"While sweeping the pile, both hands held the broom {fr:.0%} of frames (full credit >= "
                      f"{TWO_HAND_FULL:.0%}, 0 at {TWO_HAND_ZERO:.0%}).")


def check_c2(ctx):
    s = sc(ctx)
    w = sweep_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "The broom was never taken (E1 not detected).")
    fr = float(oc(ctx, s.broom, "floor")[w].mean())
    return ItemResult(B.ramp(fr, HEAD_FULL, HEAD_ZERO), {"head_on_floor_frac": fr},
                      f"While sweeping the pile, the broom touched the floor {fr:.0%} of frames (strokes along the floor; "
                      f"full credit >= {HEAD_FULL:.0%}, 0 at {HEAD_ZERO:.0%}).")


def check_c3(ctx):
    s = sc(ctx)
    e3_ = ctx.event("E3")
    if e3_ is None:
        return ItemResult(0.0, {}, "The dustpan was never held flat on the floor (E3 not detected).")
    end = ctx.event("E5") if ctx.event("E5") is not None else ctx.T - 1
    pp, pq = pose(ctx, s.pan)
    top = np.zeros(ctx.T, bool)
    for l in HANDS:
        pt = ctx.ct.point(l, s.pan)
        has = np.isfinite(pt).all(axis=1)
        if has.any():
            z = np.full(ctx.T, -1.0)
            z[has] = S.qinvrot(pq[has], pt[has] - pp[has])[:, 2]
            top |= has & (z >= HANDLE_TOP * s.pan_h)
    fr = float(top[e3_:end + 1].mean())
    return ItemResult(B.ramp(fr, 0.8, 0.4), {"by_handle_frac": fr},
                      f"The dustpan was held by the upper part of its handle {fr:.0%} of [E3, E5] (full credit >= 80 %: "
                      "no crouching to hold the pan).")


def check_c4(ctx):
    s = sc(ctx)
    allowed = {"hands": [s.broom, s.pan, f"{s.table}:top"], "feet": ["floor"]}
    return K.check_allowed_contacts(allowed)(ctx)


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (broom taken) not detected"


def check_c5(ctx):
    s = sc(ctx)
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), [s.table, s.walls, s.bin])
    return ItemResult(B.ramp(pk, SUPPORT_F_FULL, SUPPORT_F_ZERO), {"peak_N": pk},
                      f"Peak body force on the counter, walls and bin {pk:.0f} N (full credit <= {SUPPORT_F_FULL:.0f} N, 0 "
                      f"at {SUPPORT_F_ZERO:.0f} N: leaning on them).")


def check_c6(ctx):
    s = sc(ctx)
    F = ctx.ct.force(s.broom, "floor")
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, BROOM_F_FULL, BROOM_F_ZERO), {"peak_N": pk},
                      f"Peak broom-on-floor force {pk:.0f} N (full credit <= {BROOM_F_FULL:.0f} N, 0 at "
                      f"{BROOM_F_ZERO:.0f} N: scrubbing, not sweeping).")


def check_x1(ctx):
    f = ctx.event("E2")
    mx = float(piled_frac(ctx).max())
    return ItemResult(float(f is not None), {"max_piled": mx}, f"The debris was swept into a pile at {ctx.fmt_t(f)}."
                      if f is not None else f"No pile swept (at most {mx:.0%} of the pieces within {PILE_R * 100:.0f} cm "
                                            f"of their median; needs {FRAC:.0%} with the broom).")


def check_x2(ctx):
    s = sc(ctx)
    e3_ = ctx.event("E3")
    if e3_ is None:
        return ItemResult(0.0, {}, "The dustpan was never held flat on the floor (E3 not detected).")
    frac = in_pan(ctx).mean(axis=1) * held(ctx, s.pan)
    swept = broom_on_debris(ctx)
    k = np.flatnonzero(swept[e3_:])
    if not len(k):
        return ItemResult(0.0, {}, "The broom never touched the debris after the dustpan was set down.")
    mx = float(frac[e3_:].max())
    return ItemResult(B.ramp(mx, FRAC, 0.3), {"max_in_pan": mx},
                      f"At most {mx:.0%} of the pieces were in the held dustpan (full credit >= {FRAC:.0%}, 0 at 30 %).")


def check_x3(ctx):
    """CHOICE (s.14 hole 7): a piece moved onto the counter or kicked anywhere else is not cleared.
    Task v8 (2026-11-30, a scoring false positive): at the end a piece counts as cleared only in
    the bin (in_bin: the bin's interior and out of the pan, SF-2). A piece still in the dustpan is not cleared: the text
    empties the pan into the bin before it is stood back, so a full pan stood back on the floor is debris left there."""
    fl = float((~in_bin(ctx)[-1]).mean())
    fp = float(in_pan(ctx)[-1].mean())
    st = stance(ctx)
    sc_ = 0.0 if st["any_lost"] else B.ramp(fl, CLEAR_FULL, CLEAR_ZERO)
    return ItemResult(sc_, {"left_on_floor": fl, "in_pan": fp}, f"At the end {fl:.0%} of the pieces are not in the bin "
                      f"({fp:.0%} still in the dustpan, which does not count as cleared: task v8) (full credit "
                      f"<= {CLEAR_FULL:.0%}, 0 at {CLEAR_ZERO:.0%})" + (" (the stance was lost: 0)." if st["any_lost"] else "."))


def check_x4(ctx):
    fb = float(in_bin(ctx)[-1].mean())
    ok_action = ctx.event("E4") is not None
    return ItemResult(B.ramp(fb, FRAC, 0.3) if ok_action else 0.0, {"in_bin": fb},
                      f"At the end {fb:.0%} of the pieces are in the trash bin (full credit >= {FRAC:.0%}, 0 at 30 %)" +
                      ("." if ok_action else "; they never went through the dustpan (E4): 0."))


def check_x5(ctx):
    b, p = tools_back(ctx)
    st = stance(ctx)
    f = max(0, ctx.T - 1 - B.n_frames(0.6, ctx.hz))          # stillness is judged forward over 0.5 s
    a, c = bool(b[f]), bool(p[f]) and ctx.event("E3") is not None     # the dustpan half needs its use (E3)
    sc_ = 0.0 if st["any_lost"] else 0.5 * a + 0.5 * c
    return ItemResult(sc_, {"broom_back": a, "dustpan_back": c},
                      f"At the end the broom is {'back on its wall' if a else 'not back on its wall'} and the dustpan "
                      f"{'stands back in its place' if c else 'is not back standing in its place'}.")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to the broom", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e6, gate_label="E6"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hands", "The broom is swept with both hands on it", 6, check_c1),
    Item("C2", "contact", "Broom", "Sweeping strokes along the floor", 5, check_c2),
    Item("C3", "contact", "Hand", "The dustpan is held by its handle", 5, check_c3),
    Item("C4", "contact", "All links", "The body touches only the tools (never the debris)", 5, check_c4,
         multiplier="progress"),
    Item("C5", "contact", "Body", "No leaning on the counter, walls or bin", 5, check_c5, gate=gate_e1, gate_label="E1"),
    Item("C6", "contact", "Broom", "The broom is pressed with a person-like force", 4, check_c6, gate=gate_e1,
         gate_label="E1"),
    Item("X1", "manipulation", "Debris", "The debris is swept into a pile", 8, check_x1),
    Item("X2", "manipulation", "Debris", "The pile is swept into the dustpan", 10, check_x2),
    Item("X3", "manipulation", "Floor", "Floor clear of debris at the end", 12, check_x3),
    Item("X4", "manipulation", "Debris", "The dustpan is emptied into the trash", 7, check_x4),
    Item("X5", "manipulation", "Tools", "Tools back in the corner at the end", 8, check_x5, gate=gate_e1,
         gate_label="E1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="sweep_floor", title="Sweep the kitchen floor", items=list(ITEMS), events=list(EVENTS))
