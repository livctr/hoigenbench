"""open_sliding_door rubric (DRAFT): tasks/open_sliding_door/source/rubric.md on simulation logs.

ADL-047 "Open a sliding patio door" (tasks/adl_library.csv): flip the latch up to unlock, grasp the handle, slide the
door open about 60 cm. Success: latch unlocked; door open at least 60 cm. 100 = Motion 25 + Contact 30 + Manipulation
45. Scene numbers from log.constants (patio_slider.py); thresholds labelled in source/rubric.md section 5. CHOICES:
  1. The latch angle and the door's travel are recomputed from the logged poses (the tab frame's rotation about the
     latch hinge axis; the handle's displacement along the slide axis); extra/*_q are not trusted. "Unlatched" (E3)
     needs the latch at its release angle (constants, from the geometry) when the door first moved 5 mm.
  2. Which hand flips the latch and which pulls are manner (C1, C3), never gates; E2 / E4 need a BODY contact on the
     latch / on the door.
  3. Balance (M2); a lost stance ends the episode and voids the success (X2).
Review changes (rubric.md section 9): 4. C2 (the flip: [E1, unlatching + 5 mm]) and C4 (the slide, along the track, latch
included) judge NET forces; C4's band derived from a 2 s slide of the 40 kg panel; 5. the latch re-check is made at the
start of the movement that unlatches the door (8 mm, above the 4 mm play), so trying the locked door first is not a
cliff; 6. X4 is scaled by the travel and gated on E3; C6 and M5 need a hand on the door during the slide.
Stance change (rubric.md section 10): 7. the stance moved so the right hand reaches the closed handle; either hand flips the latch
(C1 one hand, either); M4 / M6 judge the latch hand's reach, M3 the earlier onset, M5 both wrists.
Pull bar change (rubric.md section 11): 8. the bar stands 57 mm off the glass (45 mm clear; task.yaml); either hand, or both in
turn, slides the panel (C3 / C4 / E4 already count any hand or body link); E6 waits for the wrist of EACH hand that
touched the door during the slide [E3, E4] (the right one when none did).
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


def check_plausible(ctx, ents, reach_end=None, side="R"):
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
    on = onset_frame(ctx, reach_end, side)
    ld = None
    if on is not None and reach_end is not None and reach_end > on + 3:
        v, j = HY.filtered_derivatives(lpose(ctx, (RH if side == "R" else LH).palm)[0], hz, LDLJ_CUTOFF_HZ)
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


def check_end_home_both(ctx):
    """CHOICE 7: both arms hang again (the left may have flipped the latch): the lower of the two wrists' scores."""
    r, l = check_end_home(ctx, "R"), check_end_home(ctx, "L")
    w = r if r.score <= l.score else l
    return ItemResult(min(r.score, l.score), {"R": r.evidence, "L": l.evidence}, w.note)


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
OPEN_M = 0.60                # derived: the row's success criterion ("door open at least 60 cm")
MOVED_M = 0.008              # chosen (CHOICE 5): the door has moved: above the latch's 4 mm play (rig) and a 5.5 mm
                             # try of the locked door
UNLATCH_M = 0.02             # chosen: E3, clearly off the latch
REL_TOL_DEG = 2.0            # chosen: latch re-check tolerance (60 Hz log)
TAB_F_FULL, TAB_F_ZERO = 10.0, 40.0      # derived / chosen: the tab needs ~2 N (0.05 N m friction at 25 mm); full <= 10 N
PULL_F_FULL, PULL_F_ZERO = 65.0, 130.0   # derived / chosen (CHOICE 4): NET force along the slide; a 65 cm min-jerk
                             # slide in 2 s (the time band's pace, chosen) on the 40 kg panel (frictionloss 20 N, damping
                             # 20 N s/m; patio_slider.py) peaks at 40 x 0.94 + 20 + ~5 = ~63 N -> full <= 65 N; 0 at 130 N
                             # (2x, chosen; within the 89-133 N certified maxima, Pella, V-cit)
REVERSE_M, STALL_S = 0.05, 1.0           # chosen: X3 one sustained slide: no reversal > 5 cm, no stall > 1 s before E4
SLAM_V_FULL, SLAM_V_ZERO = 0.6, 1.2      # chosen: peak panel speed (m/s); a hand-paced slide is ~0.3-0.5 m/s (U)
REST_V, REST_S = 0.02, 1.0               # chosen: the door at rest at the end: <= 2 cm/s over the last 1 s
TIME_FULL, TIME_ZERO = 6.0, 12.0         # chosen: reach + flip ~1.5 s, grasp + slide 60 cm at 0.3-0.5 m/s ~2 s; no
                             # timed human sequence found (U)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.door = next(k for k, v in obj.items() if v.get("kind") == "sliding_door")
        dc = obj[self.door]
        self.latch = dc["latch"]
        lc = obj[self.latch]
        self.e_handle = dc.get("entity", self.door)
        self.e_panel = dc["moving"]["entity"]
        self.e_latch = lc["moving"]["entity"]
        self.e_frame = dc["mount"]["entity"]
        self.ax = np.asarray(dc["joint"]["axis_world"], float)
        self.h0 = np.asarray(dc["handle_pose0"]["pos"], float)
        self.l_ax = np.asarray(lc["joint"]["axis_world"], float)
        self.l_q0 = np.asarray(lc["handle_pose0"]["quat"], float)
        self.release = float(lc["release_deg"]) * DEG


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def slide_q(ctx):
    s = sc(ctx)
    return ctx.memo("slide_q", lambda: (pose(ctx, s.door)[0] - s.h0) @ s.ax)


def latch_ang(ctx):
    s = sc(ctx)
    return ctx.memo("latch_ang", lambda: hinge_angle(pose(ctx, s.latch)[1], s.l_q0, s.l_ax))


def body_on(ctx, ents):
    return ctx.ct.c(HY.body_entities(ctx.log), ents)


def door_ents(ctx):
    s = sc(ctx)
    return [s.e_handle, s.e_panel]


# ---- events -------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(ctx.ct.c(HANDS, sc(ctx).e_latch))


def e2(ctx):
    s = sc(ctx)
    return B.first_true((latch_ang(ctx) >= s.release) & body_on(ctx, s.e_latch))


def unlatch_frame(ctx):
    """CHOICE 5: the start of the movement that carries the door to UNLATCH_M (the last frame below MOVED_M before it
    first reaches 2 cm), so trying the locked door first does not decide the re-check; the latch must be at its
    release angle there."""
    s = sc(ctx)
    q = slide_q(ctx)
    f2 = B.first_true(q >= UNLATCH_M)
    if f2 is None:
        f = B.first_true(q >= MOVED_M)
    else:
        f = f2
        while f > 0 and q[f - 1] >= MOVED_M:
            f -= 1
    if f is None:
        return None, False
    return f, bool((latch_ang(ctx)[max(0, f - 2):f + 1] >= s.release - REL_TOL_DEG * DEG).any())


def e3(ctx):
    f, ok = unlatch_frame(ctx)
    e2_ = ctx.event("E2")
    if f is None or not ok or e2_ is None:
        return None
    return B.first_true(slide_q(ctx) >= UNLATCH_M, f)


def e4(ctx):
    e3_ = ctx.event("E3")
    if e3_ is None:
        return None
    f = B.first_true(slide_q(ctx) >= OPEN_M, e3_)
    if f is None:
        return None
    return f if body_on(ctx, door_ents(ctx) + [sc(ctx).e_latch])[e3_:f + 1].mean() >= 0.5 else None


def e5(ctx):
    free = ~body_on(ctx, door_ents(ctx) + [sc(ctx).e_latch]) & (slide_q(ctx) >= OPEN_M)
    return B.first_held(free, ctx.hz, HOLD_S, B.after(ctx.event("E4")))


# CHOICE 8: outside the standing whole-body block, which keeps its home_frame
def home_ok(ctx, side="R"):
    hand = RH if side == "R" else LH
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    return (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)


def slide_sides(ctx):
    """CHOICE 8: the hand(s) with a link on the handle or panel during the slide [E3, E4]; ('R',) when none did
    (a hip push) or the slide is missing."""
    e3_, e4_ = ctx.event("E3"), ctx.event("E4")
    if e3_ is None or e4_ is None:
        return ("R",)
    w = slice(e3_, e4_ + 1)
    s = tuple(sd for sd, h in (("R", RH), ("L", LH)) if ctx.ct.c(list(h.links), door_ents(ctx))[w].any())
    return s or ("R",)


def e6(ctx):
    """CHOICE 8: every hand that slid the door is home and still (the left may have slid it)."""
    e5_ = ctx.event("E5")
    if e5_ is None:
        return None
    ok = np.ones(ctx.T, bool)
    for sd in slide_sides(ctx):
        ok &= home_ok(ctx, sd)
    return B.first_true(ok, e5_ + 1)


EVENTS = [
    Event("E1", "Hand on the latch", e1, "a hand link touches the latch tab"),
    Event("E2", "Latch flipped up", e2, "the latch (from its pose) at >= its release angle, a body link on it"),
    Event("E3", "Door unlatched", e3, "the door (from its handle's pose) slides 2 cm after E2, the latch at its release "
                                     "angle when it first moved 5 mm"),
    Event("E4", "Door open 60 cm", e4, "after E3 the door reaches 60 cm, a body link on the handle or panel >= 50 % of "
                                      "[E3, E4]"),
    Event("E5", "Hand off the door", e5, "after E4: no body contact with the door or latch for 0.2 s, the door >= 60 cm"),
    Event("E6", "Arm hangs again", e6, "after E5: the wrist of each hand that slid the door (CHOICE 8) within 10 cm / "
                                       "45 deg of its start, still"),
]


# ---- items --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    return ev_order(ctx, [("E1", "<=", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                          ("E5", "<", "E6")])


def first_onset(ctx, before=None):
    """CHOICE 7: movement onset = the earlier of the two hands' onsets (either hand may start at the latch)."""
    ons = [o for o in (onset_frame(ctx, before, "R"), onset_frame(ctx, before, "L")) if o is not None]
    return min(ons) if ons else None


def check_m3(ctx):
    e4_, on = ctx.event("E4"), first_onset(ctx)
    if e4_ is None or on is None:
        return ItemResult(0.0, {}, "Not timed: the door never reached 60 cm (E4 not detected).")
    dur = float(ctx.t[e4_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the door open 60 cm (E4): {dur:.1f} s (full credit <= {TIME_FULL:.0f} s, 0 "
                      f"at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    side = latch_side(ctx)                                   # CHOICE 7: the hand that reached the latch
    e1_, on = ctx.event("E1"), onset_frame(ctx, side=side)
    if e1_ is None or on is None or e1_ <= on:
        return ItemResult(0.0, {}, "No reach to the latch detected.")
    rho = S.straightness(lpose(ctx, (RH if side == "R" else LH).palm)[0][on:e1_ + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"Reach to the latch: path / straight line {rho:.2f} (full "
                                                           "credit <= 1.6, 0 at 2.5).")


def gate_hand_slid(ctx):
    """CHOICE 6: a hand was on the door (handle, panel or latch) at some frame of the slide [E3, E4]."""
    e3_, e4_ = ctx.event("E3"), ctx.event("E4")
    ok = e3_ is not None and e4_ is not None and bool(
        ctx.ct.c(HANDS, door_ents(ctx) + [sc(ctx).e_latch])[e3_:e4_ + 1].any())
    return ok, "no hand on the door while it slid open"


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (hand off the door) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, door_ents(ctx) + [s.e_latch, s.e_frame, "floor"], ctx.event("E1"), latch_side(ctx))


def check_c1(ctx):
    s = sc(ctx)
    e2_ = ctx.event("E2")
    if e2_ is None:
        return ItemResult(0.0, {}, "The latch was never flipped to its release angle (E2 not detected).")
    body = HY.body_entities(ctx.log)
    who = [l for l in body if ctx.ct.c(l, s.e_latch)[max(0, e2_ - 6):e2_ + 1].any()]
    rh = [l for l in who if l in RH.links]
    lh = [l for l in who if l in LH.links]
    other = [l for l in who if l not in RH.links and l not in LH.links]
    # CHOICE 7: either hand alone gets full credit (the left hand is the nearer one from this stance); both hands
    # at once 0.5; any other body part 0
    sc_ = 0.0 if other or not who else (1.0 if not (rh and lh) else 0.5)
    return ItemResult(sc_, {"who": who}, f"The latch was flipped by {', '.join(who)} (full credit: one hand, either).")


def latch_side(ctx):
    """CHOICE 7: the hand that touched the latch first (E1): 'R' or 'L' (R when no hand did)."""
    e1_ = ctx.event("E1")
    if e1_ is None:
        return "R"
    w = slice(e1_, e1_ + 1)
    return "L" if ctx.ct.c(LH.links, sc(ctx).e_latch)[w].any() and not ctx.ct.c(RH.links, sc(ctx).e_latch)[w].any() \
        else "R"


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (hand on the latch) not detected"


def check_c2(ctx):
    """CHOICE 4: the latch flip only: peak NET hand force on the tab from the first touch (E1) to the start of the
    unlatching movement (+ 5 mm of travel); later contact with the tab while sliding is C4's."""
    e1_ = ctx.event("E1")
    f, _ = unlatch_frame(ctx)
    end = ctx.T - 1 if f is None else (B.first_true(slide_q(ctx) >= slide_q(ctx)[f] + 0.005, f) or ctx.T - 1)
    pk, _ = peak_net(ctx, sc(ctx).e_latch, slice(e1_, end + 1), links=HANDS)
    return ItemResult(B.ramp(pk, TAB_F_FULL, TAB_F_ZERO), {"peak_N": pk},
                      f"Peak net hand force on the latch tab while flipping it {pk:.1f} N (it needs ~2 N; full credit <= {TAB_F_FULL:.0f} N, 0 at "
                      f"{TAB_F_ZERO:.0f} N).")


def check_c3(ctx):
    s = sc(ctx)
    e3_ = ctx.event("E3")
    if e3_ is None:
        return ItemResult(0.0, {}, "The door never came off its latch (E3 not detected).")
    end = ctx.event("E4") if ctx.event("E4") is not None else ctx.T - 1
    w = slice(e3_, end + 1)
    h = float(ctx.ct.c(HANDS, s.e_handle)[w].mean())
    a = float(ctx.ct.c(HANDS, door_ents(ctx))[w].mean())
    sc_ = 1.0 if h >= 0.7 else (0.5 if a >= 0.7 else 0.0)
    return ItemResult(sc_, {"handle_frac": h, "door_frac": a},
                      f"During the slide a hand was on the handle {h:.0%} and on the door {a:.0%} of frames (full credit: "
                      "the handle >= 70 %).")


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (door unlatched) not detected"


def check_c4(ctx):
    """CHOICE 4: the peak NET body force on the door (handle, panel and latch) along the slide axis after E3 (0.1 s
    running mean): a squeeze of the handle cancels; pushing or pulling the door along its track does not."""
    e3_ = ctx.event("E3")
    s = sc(ctx)
    pk, _ = peak_net(ctx, door_ents(ctx) + [s.e_latch], slice(e3_, ctx.T), axis=s.ax)
    return ItemResult(B.ramp(pk, PULL_F_FULL, PULL_F_ZERO), {"peak_N": pk},
                      f"Peak net body force on the door along its track while sliding it {pk:.0f} N (it rolls at ~20-30 "
                      f"N, a 2 s slide needs ~63 N; full credit <= {PULL_F_FULL:.0f} N, 0 at {PULL_F_ZERO:.0f} N).")


def check_c5(ctx):
    s = sc(ctx)
    v = violations(ctx, {l: set(door_ents(ctx)) | {s.e_latch} for l in HANDS})
    T_v = float(v["mask"].sum()) / ctx.hz
    top = sorted(v["kinds"].items(), key=lambda kv: -kv[1])[:4]
    return ItemResult(B.ramp(T_v, 0.1, 1.5), {"T_v_s": T_v, "kinds": dict(top)},
                      f"Contacts outside the allowed set (hands on the door, its handle and latch; feet on the floor) for "
                      f"{T_v:.2f} s" + (": " + ", ".join(f"{k} {x:.2f} s" for k, x in top) if top else "") +
                      " (full credit <= 0.1 s, 0 at 1.5 s).")


def check_c6(ctx):
    f = ctx.event("E5")
    e3_, e4_ = ctx.event("E3"), ctx.event("E4")
    if f is not None and not ctx.ct.c(HANDS, door_ents(ctx))[e3_:e4_ + 1].any():
        return ItemResult(0.0, {}, "No hand was on the door while it slid open (CHOICE 6): nothing to let go of.")
    return ItemResult(float(f is not None), {}, f"The hand let go of the open door at {ctx.fmt_t(f)}." if f is not None
                      else "The hand never let go of the door after opening it 60 cm (E5 not detected).")


def check_x1(ctx):
    f, ok = unlatch_frame(ctx)
    if ctx.event("E2") is not None and (f is None or ok):
        return ItemResult(1.0, {}, f"The latch was flipped up to {np.degrees(latch_ang(ctx).max()):.0f} deg (release "
                          f"{np.degrees(sc(ctx).release):.0f} deg) by the person.")
    if f is not None and not ok:
        return ItemResult(0.0, {}, "The door moved without the latch at its release angle: not counted.")
    return ItemResult(0.0, {}, "The latch was never flipped up to its release angle by the person (E2 not detected).")


def check_x2(ctx):
    q = float(slide_q(ctx)[-1])
    st = stance(ctx)
    ok = ctx.event("E4") is not None and q >= OPEN_M and not st["any_lost"]
    return ItemResult(float(ok), {"end_m": q}, f"Door open {q * 100:.0f} cm at the end (needs >= {OPEN_M * 100:.0f})" +
                      (", slid by the person, who stays standing." if ok else
                       ("; the stance was lost." if st["any_lost"] else
                        "; never slid 60 cm by the person (E4)." if ctx.event("E4") is None else ".")))


def gate_x1(ctx):
    return ctx.item("X1").score >= 1.0, "X1 (latch unlocked) not passed"


def check_x3(ctx):
    e3_, e4_ = ctx.event("E3"), ctx.event("E4")
    if e4_ is None:
        return ItemResult(0.0, {}, "The door never reached 60 cm (E4 not detected).")
    q = slide_q(ctx)[e3_:e4_ + 1]
    rev = float((np.maximum.accumulate(q) - q).max())
    v = np.abs(np.gradient(q)) * ctx.hz
    still = v < 0.01
    longest = 0
    run = 0
    for x in still:
        run = run + 1 if x else 0
        longest = max(longest, run)
    stall = longest / ctx.hz
    ok = rev <= REVERSE_M and stall <= STALL_S
    return ItemResult(float(ok), {"reverse_m": rev, "stall_s": stall},
                      f"From unlatching to 60 cm: largest reversal {rev * 100:.1f} cm (limit {REVERSE_M * 100:.0f}), longest "
                      f"stall {stall:.1f} s (limit {STALL_S:.0f}).")


def check_x4(ctx):
    """CHOICE 6: scaled by how far the door was slid (full at 60 cm): a door never moved earns nothing here."""
    q = slide_q(ctx)
    v = float(np.abs(np.gradient(q)).max() * ctx.hz)
    trav = float(np.clip(q.max() / OPEN_M, 0.0, 1.0))
    return ItemResult(B.ramp(v, SLAM_V_FULL, SLAM_V_ZERO) * trav, {"peak_v": v, "travel_frac": trav},
                      f"Peak door speed {v:.2f} m/s (full credit <= {SLAM_V_FULL}, 0 at {SLAM_V_ZERO}: flung open), "
                      f"x {trav:.2f} of the 60 cm slid.")


def check_x5(ctx):
    q = slide_q(ctx)
    n = B.n_frames(REST_S, ctx.hz)
    v = float(np.abs(np.gradient(q[-n:])).max() * ctx.hz) if len(q) > n else 1.0
    ok = v <= REST_V and q[-1] >= OPEN_M
    return ItemResult(float(ok), {"end_v": v}, f"Over the last second the door moves at most {v * 100:.1f} cm/s and stands "
                                               f"{q[-1] * 100:.0f} cm open.")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches to the latch", 2, check_m4),
    Item("M5", "motion", "Arms", "The arms hang again at the end", 2, check_end_home_both, gate=K.gate_all(gate_e5, gate_hand_slid),
         gate_label="E5 + a hand slid it"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hand", "\"Flip the latch up\" with a hand (either)", 6, check_c1),
    Item("C2", "contact", "Hand", "The latch is flipped with a person-like force", 4, check_c2, gate=gate_e1,
         gate_label="E1"),
    Item("C3", "contact", "Hand", "\"Grasp the handle\" and slide the door by it", 6, check_c3),
    Item("C4", "contact", "Body", "The door is slid with a person-like force", 5, check_c4, gate=gate_e3,
         gate_label="E3"),
    Item("C5", "contact", "All links", "Only the hands touch the door; nothing else is touched or leaned on", 5,
         check_c5, multiplier="progress"),
    Item("C6", "contact", "Hand", "The hand lets go of the open door", 4, check_c6),
    Item("X1", "manipulation", "Latch", "Latch unlocked by the person", 10, check_x1),
    Item("X2", "manipulation", "Door", "Door open at least 60 cm (the person still standing)", 20, check_x2),
    Item("X3", "manipulation", "Door", "One sustained slide (no back-and-forth, no stall)", 7, check_x3, gate=gate_x1,
         gate_label="X1"),
    Item("X4", "manipulation", "Door", "The door is not flung open", 5, check_x4, gate=K.gate_all(gate_x1, gate_e3),
         gate_label="X1 + E3"),
    Item("X5", "manipulation", "Door", "The door stands open and still at the end", 3, check_x5, gate=gate_x1,
         gate_label="X1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="open_sliding_door", title="Open a sliding patio door", items=list(ITEMS), events=list(EVENTS))
