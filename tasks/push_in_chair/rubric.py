"""push_in_chair rubric (DRAFT): tasks/push_in_chair/source/rubric.md on simulation logs.

ADL-046 "Push in a dining chair" (tasks/adl_library.csv): grasp the chair back, straighten it, slide it in until the
seat front is under the table edge. Success: chair squared to the table with the seat front under the table edge.
100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers from log.constants (dining_chair.py, the table);
thresholds labelled in source/rubric.md section 5. CHOICES (rubric.md s.6):
  1. "Squared" = the chair's front axis within 5 deg of the table's inward normal (+y) in the floor plane; "under the
     table edge" = the seat's front edge (both front corners) >= 3 cm past the table's near edge; both from the chair's
     logged pose.
  2. The chair must be moved by the person: the seat front's first 3 cm toward the table happen with a body link on
     the chair (E2); a chair that slides by itself earns nothing.
  3. How the chair is held (the back, both hands, pressing down) is manner (C1); tipping it is not allowed (X4) and a
     tipped chair is never "squared under the table" (X1 needs it upright).
  4. Balance (M2); a lost stance ends the episode and voids X1.
Review changes (rubric.md section 9): 5. C2 judges the NET hand force (squeeze cancels); 6. X2 ramps from 5 deg to the
start's own yaw (no turn, no credit); 7. C3 needs the pads on the floor (a lifted or carried chair fails); 8. C2 and X4
are gated on E2 (the chair moved by the person), X5 on E4 (pushed in), not on a 0.2 s touch.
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
UNDER_M = 0.03               # chosen: the seat front 3 cm past the table's near edge = "under the table edge"
SQUARE_DEG = 5.0             # chosen: "squared" = front axis within 5 deg of the table's normal
SQUARE_ZERO_DEG = 15.0       # chosen: X2 partial credit to 0 at 15 deg (the start is 10 deg)
UPRIGHT_DEG = 5.0            # chosen: the chair on its four pads (5 deg; a 2 cm pad lift tilts it ~3 deg)
TIPPED_DEG = 20.0            # chosen: X4 tipped = tilted > 20 deg at any time
MOVED_M = 0.03               # chosen: E2 the seat front 3 cm toward the table
BACK_Z = 0.10                # chosen: a hand contact >= 10 cm above the seat counts as "on the chair back"
BACK_FULL, BACK_ZERO = 0.7, 0.3   # chosen: C1 fraction of the push with a hand on the back
HAND_F_FULL, HAND_F_ZERO = 50.0, 120.0   # derived / chosen: the rig slides it at ~20-25 N forward + ~30 N down
                             # (chair rig): a resultant ~37-40 N; full <= 50 N, 0 at 120 N;
                             # judged on the NET hand force (CHOICE 5: a squeeze of the rail cancels)
SLIDE_FLOOR_N = 0.01         # chosen (as OBJ_TOUCH_N): C3 the chair's pads touch the floor while it moves (CHOICE 7)
SUPPORT_F_FULL, SUPPORT_F_ZERO = 30.0, 100.0   # chosen: a hand resting on the table vs leaning on it
DRIFT_FULL, DRIFT_ZERO = 0.10, 0.25      # chosen: X5 the chair goes in where it stood (sideways drift of the seat centre)
TIME_FULL, TIME_ZERO = 6.0, 12.0         # chosen: reach ~1 s, push 0.3 m + turn 10 deg ~2 s; no timed sequence found (U)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.chair = next(k for k, v in obj.items() if v.get("kind") == "dining_chair")
        cc = obj[self.chair]
        self.cc = cc
        self.e_chair = cc.get("entity", self.chair)
        self.corners = np.asarray(cc["seat_corners_front_local"], float)
        self.seat_z = float(cc["seat_height"])
        tab = C["table"]
        self.table = tab.get("entity", "table")
        poly = np.asarray(tab["polygon"], float)
        self.edge_y = float(poly[:, 1].min())
        self.inward = np.array([0.0, 1.0, 0.0])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def front_depth(ctx):
    """(T,) how far the seat's front edge (the nearer of its two front corners) is past the table's near edge (m)."""
    def build():
        s = sc(ctx)
        p, q = pose(ctx, s.chair)
        ys = [(p + S.qrot(q, np.broadcast_to(c, p.shape)))[:, 1] for c in s.corners]
        return np.minimum(*ys) - s.edge_y
    return ctx.memo("front_depth", build)


def yaw_err(ctx):
    """(T,) angle (rad) between the chair's front axis (floor plane) and the table's inward normal."""
    def build():
        s = sc(ctx)
        q = pose(ctx, s.chair)[1]
        f = S.qrot(q, np.broadcast_to([0.0, 1.0, 0.0], (len(q), 3)))
        f[:, 2] = 0.0
        f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-9)
        return np.arccos(np.clip(f @ s.inward, -1, 1))
    return ctx.memo("yaw_err", build)


def tilt(ctx):
    return ctx.memo("tilt", lambda: S.tilt(pose(ctx, sc(ctx).chair)[1]))


def body_on_chair(ctx):
    return ctx.ct.c(HY.body_entities(ctx.log), sc(ctx).e_chair)


def in_place(ctx):
    return (front_depth(ctx) >= UNDER_M) & (yaw_err(ctx) <= SQUARE_DEG * DEG) & (tilt(ctx) <= UPRIGHT_DEG * DEG)


# ---- events -------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_held(ctx.ct.c(HANDS, sc(ctx).e_chair), ctx.hz, HOLD_S)


def e2(ctx):
    d = front_depth(ctx)
    f = B.first_true(d >= d[0] + MOVED_M)
    if f is None:
        return None
    return f if body_on_chair(ctx)[max(0, f - 12):f + 1].any() else None


def e3(ctx):
    return B.first_true((yaw_err(ctx) <= SQUARE_DEG * DEG) & (tilt(ctx) <= UPRIGHT_DEG * DEG), ctx.event("E2"))


def e4(ctx):
    return B.first_true(in_place(ctx), ctx.event("E2"))


def e5(ctx):
    s = sc(ctx)
    p, q = pose(ctx, s.chair)
    ok = ~body_on_chair(ctx) & in_place(ctx) & B.stationary(p, q, ctx.hz)
    return B.first_held(ok, ctx.hz, HOLD_S, B.after(ctx.event("E4")))


def e6(ctx):
    e5_ = ctx.event("E5")
    return None if e5_ is None else home_frame(ctx, e5_ + 1)


EVENTS = [
    Event("E1", "Hand on the chair", e1, "a hand link touches the chair for >= 0.2 s"),
    Event("E2", "Chair moved by the person", e2, "the seat front 3 cm nearer the table than at the start, a body link on "
                                                "the chair in the 0.2 s before"),
    Event("E3", "Chair squared", e3, "after E2: front axis within 5 deg of the table's normal, upright"),
    Event("E4", "Chair pushed in", e4, "after E2: seat front >= 3 cm under the table edge, squared, upright"),
    Event("E5", "Chair let go", e5, "after E4: no body contact for 0.2 s, the chair still and in place"),
    Event("E6", "Arm hangs again", e6, "after E5: R wrist within 10 cm / 45 deg of its start, still"),
]


# ---- items --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E4"), ("E3", "<=", "E4"), ("E4", "<", "E5"),
                          ("E5", "<", "E6")])


def check_m3(ctx):
    e5_, on = ctx.event("E5"), onset_frame(ctx)
    if e5_ is None or on is None:
        return ItemResult(0.0, {}, "Not timed: the chair was never left pushed in (E5 not detected).")
    dur = float(ctx.t[e5_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the chair let go in place (E5): {dur:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    e1_, on = ctx.event("E1"), onset_frame(ctx)
    if e1_ is None or on is None or e1_ <= on:
        return ItemResult(0.0, {}, "No reach to the chair detected.")
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:e1_ + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"Reach to the chair: path / straight line {rho:.2f} (full "
                                                           "credit <= 1.6, 0 at 2.5).")


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (chair let go in place) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, [s.e_chair, s.table, "floor"], ctx.event("E1"))


def push_window(ctx):
    e2_ = ctx.event("E2")
    if e2_ is None:
        return None
    end = ctx.event("E4") if ctx.event("E4") is not None else ctx.T - 1
    return slice(max(0, e2_ - B.n_frames(0.5, ctx.hz)), end + 1)


def check_c1(ctx):
    s = sc(ctx)
    w = push_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "The chair was never moved by the person (E2 not detected).")
    p, q = pose(ctx, s.chair)
    on_back = np.zeros(ctx.T, bool)
    for l in HANDS:
        pt = ctx.ct.point(l, s.e_chair)
        has = np.isfinite(pt).all(axis=1)
        z = np.full(ctx.T, -1.0)
        if has.any():
            loc = S.qinvrot(q[has], pt[has] - p[has])
            z[has] = loc[:, 2]
        on_back |= has & (z >= s.seat_z + BACK_Z)
    fr = float(on_back[w].mean())
    return ItemResult(B.ramp(fr, BACK_FULL, BACK_ZERO), {"back_frac": fr},
                      f"While pushing, a hand held the chair's back (>= {BACK_Z * 100:.0f} cm above the seat) {fr:.0%} of "
                      f"frames (full credit >= {BACK_FULL:.0%}, 0 at {BACK_ZERO:.0%}).")


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (hand on the chair) not detected"


def check_c2(ctx):
    """CHOICE 5: the peak NET force of the hands on the chair (vector sum of the contact forces, 0.1 s running mean):
    the rig's push is a resultant of ~30 N down + 20-24 N forward; a squeeze of the rail cancels."""
    pk, _ = peak_net(ctx, sc(ctx).e_chair, links=HANDS)
    return ItemResult(B.ramp(pk, HAND_F_FULL, HAND_F_ZERO), {"peak_N": pk},
                      f"Peak net hand force on the chair {pk:.0f} N (it slides at ~20-25 N forward with ~30 N down; full "
                      f"credit <= {HAND_F_FULL:.0f} N, 0 at {HAND_F_ZERO:.0f} N; squeezing the rail does not count).")


def check_c3(ctx):
    w = push_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "The chair was never moved by the person (E2 not detected).")
    on_floor = ctx.ct.c(sc(ctx).e_chair, "floor", threshold=SLIDE_FLOOR_N)
    fr = float(((tilt(ctx) <= UPRIGHT_DEG * DEG) & on_floor)[w].mean())
    return ItemResult(B.ramp(fr, 0.95, 0.6), {"upright_on_floor_frac": fr},
                      f"The chair stayed upright (tilt <= {UPRIGHT_DEG:.0f} deg) on its pads on the floor {fr:.0%} of the "
                      "push (full credit >= 95 %: slid, not tipped, lifted or carried).")


def check_c4(ctx):
    s = sc(ctx)
    allowed = {"hands": [s.e_chair, f"{s.table}:top"], "feet": ["floor"]}
    return K.check_allowed_contacts(allowed)(ctx)


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (chair moved by the person) not detected"


def gate_e4(ctx):
    return ctx.event("E4") is not None, "E4 (chair pushed in) not detected"


def check_c5(ctx):
    s = sc(ctx)
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), s.table)
    return ItemResult(B.ramp(pk, SUPPORT_F_FULL, SUPPORT_F_ZERO), {"peak_N": pk},
                      f"Peak body force on the table {pk:.0f} N (full credit <= {SUPPORT_F_FULL:.0f} N, 0 at "
                      f"{SUPPORT_F_ZERO:.0f} N: leaning on it).")


def check_c6(ctx):
    f = ctx.event("E5")
    return ItemResult(float(f is not None), {}, f"The chair was let go in place at {ctx.fmt_t(f)}." if f is not None
                      else "The chair was never let go pushed in and squared (E5 not detected).")


def check_x1(ctx):
    f = ctx.T - 1
    st = stance(ctx)
    d, y, tl = float(front_depth(ctx)[f]), float(np.degrees(yaw_err(ctx)[f])), float(np.degrees(tilt(ctx)[f]))
    ok = ctx.event("E2") is not None and bool(in_place(ctx)[f]) and not st["any_lost"]
    return ItemResult(float(ok), {"depth_m": d, "yaw_deg": y, "tilt_deg": tl},
                      f"At the end the seat front is {d * 100:.0f} cm past the table edge (needs >= {UNDER_M * 100:.0f}), "
                      f"the chair {y:.1f} deg off square (<= {SQUARE_DEG:.0f}) and tilted {tl:.1f} deg" +
                      ("." if ok else ("; the stance was lost." if st["any_lost"] else
                                       "; not moved by the person." if ctx.event("E2") is None else ": not in place.")))


def check_x2(ctx):
    """CHOICE 6: full credit at <= 5 deg off square, 0 at the start's own yaw (no turn = no credit)."""
    y = float(np.degrees(yaw_err(ctx)[-1]))
    y0 = float(np.degrees(yaw_err(ctx)[0]))
    zero = max(y0, SQUARE_DEG + 1.0)
    return ItemResult(B.ramp(y, SQUARE_DEG, zero), {"yaw_deg": y, "start_yaw_deg": y0},
                      f"At the end the chair is {y:.1f} deg off square, from {y0:.1f} deg at the start (full credit <= "
                      f"{SQUARE_DEG:.0f}, 0 at the start's yaw).")


def check_x3(ctx):
    d = float(front_depth(ctx)[-1])
    return ItemResult(B.ramp(d, UNDER_M, -0.10), {"depth_m": d},
                      f"At the end the seat front is {d * 100:.0f} cm past the table edge (full credit >= "
                      f"{UNDER_M * 100:.0f} cm, 0 at 10 cm short of it).")


def check_x4(ctx):
    tm = float(np.degrees(tilt(ctx).max()))
    return ItemResult(float(tm <= TIPPED_DEG), {"max_tilt_deg": tm},
                      f"The chair tilted at most {tm:.0f} deg (tipped over: > {TIPPED_DEG:.0f}).")


def check_x5(ctx):
    p = pose(ctx, sc(ctx).chair)[0]
    dx = float(abs(p[-1, 0] - p[0, 0]))
    return ItemResult(B.ramp(dx, DRIFT_FULL, DRIFT_ZERO), {"drift_m": dx},
                      f"The seat centre ended {dx * 100:.0f} cm sideways of where it stood (full credit <= "
                      f"{DRIFT_FULL * 100:.0f} cm, 0 at {DRIFT_ZERO * 100:.0f}).")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to the chair", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e5, gate_label="E5"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hands", "\"Grasp the chair back\" while pushing", 7, check_c1),
    Item("C2", "contact", "Hands", "The chair is pushed with a person-like force", 5, check_c2, gate=gate_e2,
         gate_label="E2"),
    Item("C3", "contact", "Chair", "The chair slides on its feet (not tipped or carried)", 6, check_c3),
    Item("C4", "contact", "All links", "Only the hands touch the chair; feet stay on the floor", 5, check_c4,
         multiplier="progress"),
    Item("C5", "contact", "Body", "No leaning on the table", 4, check_c5, gate=gate_e2, gate_label="E2"),
    Item("C6", "contact", "Hands", "The chair is let go in place", 3, check_c6),
    Item("X1", "manipulation", "Chair", "Chair squared to the table with the seat front under its edge", 20, check_x1),
    Item("X2", "manipulation", "Chair", "\"Straighten it\": squared at the end", 8, check_x2, gate=gate_e2,
         gate_label="E2"),
    Item("X3", "manipulation", "Chair", "\"Slide it in\": seat front under the table edge at the end", 7, check_x3,
         gate=gate_e2, gate_label="E2"),
    Item("X4", "manipulation", "Chair", "The chair never tips over", 6, check_x4, gate=gate_e2, gate_label="E2"),
    Item("X5", "manipulation", "Chair", "The chair goes in where it stood (no sideways drift)", 4, check_x5,
         gate=gate_e4, gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="push_in_chair", title="Push in a dining chair", items=list(ITEMS), events=list(EVENTS))
