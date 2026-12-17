"""washer_to_dryer rubric (status pending_physics): tasks/washer_to_dryer/source/rubric.md.

ADL-070 "Move wet clothes from the washer to the dryer" (tasks/adl_library.csv): open both doors, move all the clothes
from the washer to the dryer, close the dryer door, leave the washer door ajar. Success: all clothes in the dryer;
dryer door latched; washer empty. 100 = Motion 25 + Contact 30 + Manipulation 45. Reads the BUILT cloth garments
(task v3: cl8_heap_cloth `garment_0..3`, names from constants laundry.garments): each logs its vertices as
extra/garment_<k>_verts; its centroid = the mean of those vertices, its in-drum fraction = the share of them inside the
drum box; its contacts map to the entity `garment_<k>` (the flex's name, sim/contacts.py). Wired
(2026-11-22) from the planned signals (centroid frames `garment_<k>`, extra/garment_<k>_in_<unit>; the built scene's
`garment_<k>` object frame is a corner vertex, not the centroid); no rule or threshold changed. CHOICES (rubric.md s.6):
  1. Doors re-checked from their handles' poses (fixture helpers), each needing a body contact when it starts to
     move. "Latched" = within 1 deg (the latch pulls the last mm).
  2. A garment is "in" a drum when its centroid is inside the drum box AND >= 90 % of its vertices are (v3);
     "moved by the person" = a hand touched it while it left the washer (tossing it the last bit into the dryer is
     allowed: people do).
  3. "Leave the washer door ajar" = not latched (>= 5 deg) at the end: any open angle (it airs the drum).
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
        return hinge_angle(q, np.asarray(c["handle_pose0"]["quat"], float), ax)
    return ctx.memo(("fx_q", name), build)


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
# ---- end of the fixture helpers ---------------------------------------------------------------------------------

# ---- thresholds ---------------------------------------------------------------------------------------------------
DOOR_OPEN, DOOR_MOVED = 55 * DEG, 3 * DEG    # chosen: a front-loader door open wide enough to reach in. Task v2
                                             # (2026-11-22, the mirror of load_washer's door change): was 80 deg, which the
                                             # static stance cannot push to and from which no closing contact is reachable
                                             # (dryer free-edge grip A to 55-57 deg, 58 deg 9.8 mm short; door rig dd2:
                                             # handle hook 35.5 deg + palm 56.1 deg, held, shut + latched by the fingertips)
LATCHED = 1 * DEG             # chosen
AJAR = 5 * DEG                # chosen: "ajar" = not latched
VFRAC = 0.90                  # chosen: >= 90 % of a garment's vertices inside a drum
IN_S = 0.3                    # chosen
F_FULL, F_ZERO = 50.0, 120.0  # derived / chosen: the door latch takes 25 N at the handle (laundry_pair.py)
LEAN_FULL, LEAN_ZERO = 40.0, 150.0       # chosen: a hand on a machine's top while reaching in vs leaning on it
TIME_FULL, TIME_ZERO = 30.0, 60.0        # chosen: 2 doors + 4 garments + 1 door at ~3-5 s each; no timed sequence (U)


class Scene:
    def __init__(self, C: dict):
        L = C["laundry"]
        self.ent = L["entity"]
        self.wd = L["units"]["washer"]["door"]
        self.dd = L["units"]["dryer"]["door"]
        self.w_lo = np.asarray(L["units"]["washer"]["drum_world"]["lo"], float)
        self.w_hi = np.asarray(L["units"]["washer"]["drum_world"]["hi"], float)
        self.d_lo = np.asarray(L["units"]["dryer"]["drum_world"]["lo"], float)
        self.d_hi = np.asarray(L["units"]["dryer"]["drum_world"]["hi"], float)
        self.garments = list(L["garments"]["names"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def body_on(ctx, ents):
    return ctx.ct.c(HY.body_entities(ctx.log), ents)


def gverts(ctx, g) -> np.ndarray:
    """(T, N, 3) world vertices of the built cloth garment g (extra/<g>_verts)."""
    return ctx.memo(("V", g), lambda: np.asarray(ctx.log.arrays[f"extra/{g}_verts"], np.float64).reshape(ctx.T, -1, 3))


def present(ctx):
    """The garments the log carries (a built garment logs extra/<g>_verts)."""
    return [g for g in sc(ctx).garments if f"extra/{g}_verts" in ctx.log.arrays]


def in_drum(ctx, g, unit):
    """CHOICE 2: the garment's centroid (mean of its vertices) inside the drum box AND >= 90 % of its vertices inside."""
    def build():
        s = sc(ctx)
        lo, hi = (s.w_lo, s.w_hi) if unit == "washer" else (s.d_lo, s.d_hi)
        V = gverts(ctx, g)
        ok = np.all((V.mean(1) >= lo) & (V.mean(1) <= hi), axis=-1)
        ok &= ((V >= lo) & (V <= hi)).all(-1).mean(1) >= VFRAC
        return ok
    return ctx.memo(("in", g, unit), build)


def moved_by_hand(ctx, g):
    """CHOICE WD-2: the garment left the washer for the LAST time with a hand on it (in the 0.5 s
    around leaving), or a hand touched it on some frame while it was outside both drums (a garment first dragged out
    by another garment and then carried by hand counts)."""
    w = in_drum(ctx, g, "washer")
    exits = np.flatnonzero(~w & np.r_[False, w[:-1]])
    if exits.size == 0:
        return False
    hand = ctx.ct.c(HANDS, g)
    f = int(exits[-1])
    if hand[max(0, f - 30):f + 30].any():
        return True
    outside = ~w & ~in_drum(ctx, g, "dryer")
    outside[:int(exits[0])] = False
    return bool((hand & outside).any())


def e1(ctx):
    return fx_opened(ctx, sc(ctx).wd, DOOR_OPEN, DOOR_MOVED)


def e2(ctx):
    return fx_opened(ctx, sc(ctx).dd, DOOR_OPEN, DOOR_MOVED)


def g_in_dryer(ctx):
    def build():
        out = {}
        for g in present(ctx):
            ok = in_drum(ctx, g, "dryer") & ~body_on(ctx, g)
            out[g] = B.first_held(ok, ctx.hz, IN_S) if moved_by_hand(ctx, g) else None
        return out
    return ctx.memo("g_in", build)


def e3(ctx):
    fs = [f for f in g_in_dryer(ctx).values() if f is not None]
    return min(fs) if fs else None


def e4(ctx):
    d = g_in_dryer(ctx)
    if not d or any(f is None for f in d.values()):
        return None
    return max(d.values())


def all_in(ctx):
    m = np.ones(ctx.T, bool)
    for g in present(ctx):
        m &= in_drum(ctx, g, "dryer")
    return m


def e5(ctx):
    ok = fx_closed_mask(ctx, sc(ctx).dd, LATCHED) & all_in(ctx)
    return B.first_held(ok, ctx.hz, IN_S, B.after(ctx.event("E4")))


def e6(ctx):
    e5_ = ctx.event("E5")
    return None if e5_ is None else home_frame(ctx, e5_ + 1)


EVENTS = [
    Event("E1", "Washer door open", e1, "washer door (from its handle's pose) >= 55 deg; a body contact when it moved"),
    Event("E2", "Dryer door open", e2, "dryer door >= 55 deg; a body contact when it moved"),
    Event("E3", "First garment in the dryer", e3, "a garment taken out of the washer by hand rests in the dryer drum 0.3 s"),
    Event("E4", "All garments in the dryer", e4, "every garment so moved and resting in the dryer drum"),
    Event("E5", "Dryer door latched", e5, "after E4: the dryer door within 1 deg of closed with every garment inside"),
    Event("E6", "Arms hang again", e6, "after E5: R wrist within 10 cm / 45 deg of its start, still"),
]


def check_m1(ctx):
    return ev_order(ctx, [("E1", "<", "E3"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"),
                          ("E5", "<", "E6")])


def check_m3(ctx):
    e5_, on = ctx.event("E5"), onset_frame(ctx)
    if e5_ is None or on is None:
        return ItemResult(0.0, {}, "Not timed: the dryer door was never latched on the clothes (E5 not detected).")
    dur = float(ctx.t[e5_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the dryer latched (E5): {dur:.0f} s (full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def check_m4(ctx):
    on = onset_frame(ctx)
    ents = fx_ents(ctx, sc(ctx).wd) + fx_ents(ctx, sc(ctx).dd)
    f = B.first_true(ctx.ct.c(RH.links, ents), on) if on is not None else None
    if on is None or f is None or f <= on:
        return ItemResult(0.0, {}, "No reach of the right hand to a door detected.")
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:f + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"First reach: path / straight line {rho:.2f} (full credit "
                                                           "<= 1.6, 0 at 2.5).")


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (dryer latched) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, fx_ents(ctx, s.wd) + fx_ents(ctx, s.dd) + [s.ent, "floor"] + present(ctx),
                           ctx.event("E1"))


def check_c1(ctx):
    gs = present(ctx)
    if not gs:
        return ItemResult(0.0, {}, "No garment in the log (no extra/garment_<k>_verts).")
    ok = {g: moved_by_hand(ctx, g) and bool(np.any([ctx.ct.c(l, g).any() for l in HANDS if l not in (RH.palm, LH.palm)]))
          for g in gs}
    n = sum(ok.values())
    return ItemResult(n / len(gs), {"by_hand": ok}, f"{n}/{len(gs)} garments were taken out of the washer by the hand's "
                      "fingers.")


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (washer open) not detected"


def check_c2(ctx):
    """CHOICE WD-4 (AUTHORING s.14 hole 2): the larger of the two doors' peak NET body force (0.1 s
    running mean, per door): a squeeze on a handle cancels, a pull or a slam does not (was the summed magnitudes on
    both doors)."""
    s = sc(ctx)
    pk = max(peak_net(ctx, fx_ents(ctx, s.wd))[0], peak_net(ctx, fx_ents(ctx, s.dd))[0])
    return ItemResult(B.ramp(pk, F_FULL, F_ZERO), {"peak_N": pk}, f"Peak net body force on a door {pk:.0f} N (the latch "
                      f"takes ~25 N; full credit <= {F_FULL:.0f} N, 0 at {F_ZERO:.0f} N; squeezing a handle does not "
                      f"count).")


def check_c3(ctx):
    s = sc(ctx)
    out = []
    for name, ev in ((s.wd, "E1"), (s.dd, "E2")):
        f0, f1 = B.first_true(fx_q(ctx, name) >= 0.5 * DOOR_MOVED), ctx.event(ev)
        if f0 is None or f1 is None:
            out.append(0.0)
            continue
        h, a = fx_handle_frac(ctx, name, slice(max(0, f0 - 6), f1 + 1))
        out.append(1.0 if h >= 0.5 else (0.5 if a >= 0.5 else 0.0))
    return ItemResult(sum(out) / 2, {"washer": out[0], "dryer": out[1]},
                      f"Doors opened by their handles: washer {out[0]:.1f}, dryer {out[1]:.1f}.")


def check_c4(ctx):
    s = sc(ctx)
    ents = fx_ents(ctx, s.wd) + fx_ents(ctx, s.dd) + present(ctx)
    return K.check_allowed_contacts({"hands": ents + [f"{s.ent}:top"], "forearms": present(ctx) + [f"{s.ent}:top"],
                                     "feet": ["floor"]})(ctx)


def check_c5(ctx):
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), sc(ctx).ent)
    return ItemResult(B.ramp(pk, LEAN_FULL, LEAN_ZERO), {"peak_N": pk},
                      f"Peak body force on the machines {pk:.0f} N (full credit <= {LEAN_FULL:.0f} N, 0 at "
                      f"{LEAN_ZERO:.0f} N: leaning on them).")


def check_x1(ctx):
    gs = present(ctx)
    st = stance(ctx)
    if not gs:
        return ItemResult(0.0, {}, "No garment in the log (no extra/garment_<k>_verts).")
    res = {g: bool(in_drum(ctx, g, "dryer")[-1]) for g in gs}
    n = 0 if st["any_lost"] else sum(res.values())
    return ItemResult(n / len(gs), {"in_dryer": res}, f"At the end {n}/{len(gs)} garments are in the dryer.")


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (dryer open) not detected"


def check_x2(ctx):
    """CHOICE WD-3 (s.14 hole 8): latched at the end, scaled by the fraction of the garments moved
    into the dryer (an empty dryer shut pays nothing); gated on E3."""
    a = float(np.degrees(fx_q(ctx, sc(ctx).dd)[-1]))
    gs = present(ctx)
    fin = g_in_dryer(ctx)
    frac = (sum(fin[g] is not None for g in gs) / len(gs)) if gs else 0.0
    return ItemResult(float(a <= np.degrees(LATCHED)) * frac, {"dryer_deg": a, "frac_in": frac},
                      f"At the end the dryer door is {a:.1f} deg open (latched: <= {np.degrees(LATCHED):.0f}), "
                      f"x {frac:.0%} of the garments moved into the dryer.")


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (a garment into the dryer) not detected"


def check_x3(ctx):
    gs = present(ctx)
    left = [g for g in gs if in_drum(ctx, g, "washer")[-1]]
    return ItemResult(float(not left), {"left": left}, "The washer is empty at the end." if not left else
                      f"Still in the washer: {', '.join(left)}.")


def check_x4(ctx):
    a = float(np.degrees(fx_q(ctx, sc(ctx).wd)[-1]))
    return ItemResult(float(a >= np.degrees(AJAR)), {"washer_deg": a},
                      f"At the end the washer door is {a:.0f} deg open (ajar: >= {np.degrees(AJAR):.0f}).")


def check_x5(ctx):
    dropped = [g for g in present(ctx) if oc(ctx, g, "floor").any()]
    return ItemResult(float(not dropped), {"dropped": dropped}, "No garment fell on the floor." if not dropped else
                      f"Dropped on the floor: {', '.join(dropped)}.")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to a door", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e5, gate_label="E5"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hands", "The garments are taken out with the fingers", 7, check_c1),
    Item("C2", "contact", "Body", "The doors are worked with person-like forces", 5, check_c2, gate=gate_e1,
         gate_label="E1"),
    Item("C3", "contact", "Hands", "The doors are opened by their handles", 6, check_c3),
    Item("C4", "contact", "All links", "Only the hands and forearms touch things", 6, check_c4, multiplier="progress"),
    Item("C5", "contact", "Body", "No leaning on the machines", 6, check_c5, gate=gate_e3, gate_label="E3"),
    Item("X1", "manipulation", "Clothes", "All clothes in the dryer at the end (per garment)", 20, check_x1),
    Item("X2", "manipulation", "Dryer", "Dryer door latched at the end", 10, check_x2,
         gate=K.gate_all(gate_e2, gate_e3), gate_label="E2 + E3"),
    Item("X3", "manipulation", "Washer", "Washer empty at the end", 5, check_x3, gate=gate_e3, gate_label="E3"),
    Item("X4", "manipulation", "Washer", "Washer door left ajar", 5, check_x4, gate=gate_e1, gate_label="E1"),
    Item("X5", "manipulation", "Clothes", "No garment dropped on the floor", 5, check_x5, gate=gate_e3, gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="washer_to_dryer", title="Move wet clothes from the washer to the dryer", items=list(ITEMS),
                  events=list(EVENTS))
