"""open_lever_door rubric (DRAFT): tasks/open_lever_door/source/rubric.md on simulation logs.

ADL-007 "Open a lever-handle door" (tasks/adl_library.csv): push the lever down to retract the latch, push the door
open to about 90 degrees, release the handle. Success: door open >= 80 deg; handle back at rest.
100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers are read from log.constants (room_door.py); every
threshold below is labelled calibrated / derived / chosen / placeholder (source/rubric.md section 5). Judgment calls
(# CHOICE n, the numbering of source/rubric.md section 6):
  1. The door's and the lever's angles are recomputed from the logged poses (the leaf frame's rotation about the
     hinge axis; the lever grip's rotation in the leaf frame about the spindle); extra/door_q and extra/door_lever_q
     are not trusted. "Unlatched" (E3) needs the lever at or past the latch's release angle (constants, from the
     geometry) at the frame the door first moves 1 deg: a door that opened any other way earns no X1 / X2.
  2. Which body part works the lever or pushes the door is MANNER (C1, C3), never a gate: an elbow on the lever or a
     shoulder on the door still opens it (people do both with full hands). E2 / E4 need a BODY contact on the lever /
     on the door, so a door that moves by itself never counts.
  3. "Open to about 90 degrees" without stepping: the static stance cannot follow the handle through 90 deg (the
     lever leaves arm's reach at ~10 deg, source/feasibility.md), so the door is pushed and swings on to its stop.
     Success = the door at >= 80 deg at the end of the episode with the person still standing (X2), as the row's
     criterion; the push must reach 80 deg (E4) by itself, not a later second push from out of reach.
  4. Balance is scored (M2) and a lost stance ends the episode (the body's monitor); X2 also needs the stance kept.
Review changes (rubric.md section 9): 5. C2 judges the press only (the NET hand force on the lever over [E1, E3]); C4 the NET
body force on the leaf and the lever after E3, so a shove through the lever counts as push force.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA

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

# ---- thresholds (source/rubric.md, "Thresholds") ------------------------------------------------------------------
OPEN_DEG = 80.0              # derived: the row's success criterion ("door open at least 80 degrees")
MOVED_DEG = 1.0              # chosen: the door "starts to move" (the latch's play is 0.16 deg, door rig)
UNLATCH_DEG = 5.0            # chosen: E3, the door clearly off its latch
REL_TOL_DEG = 2.0            # chosen: the lever re-check allows 2 deg under the geometric release angle (60 Hz log)
LEVER_REST_DEG = 3.0         # chosen: "handle back in its resting position" = within 3 deg of its stop
LEVER_FREE_DEG = 5.0         # chosen: E5 released = no body contact and the lever within 5 deg of rest
REST_W = 5 * DEG             # chosen: the door "at rest" = |angular speed| <= 5 deg/s ...
REST_S = 0.5                 # ... for 0.5 s
LEVER_F_FULL, LEVER_F_ZERO = 25.0, 60.0   # derived / chosen: the lever needs 0.5-1.0 N m (EN 1906 <= 1.5) at a 65-120
                             # mm grip radius = 4-23 N (room_door.py); full <= 25 N, 0 at 60 N (chosen)
PUSH_F_FULL, PUSH_F_ZERO = 30.0, 100.0    # derived / chosen: the door rig opens it fully with 10 N for 0.3 s at the
                             # latch edge (door rig); full <= 30 N, 0 at 100 N (chosen: a shove)
SLAM_W_FULL, SLAM_W_ZERO = 1.5, 3.0       # chosen: peak door speed (rad/s); a 10-15 N push gives 0.8-1.3 rad/s (rig)
TIME_FULL, TIME_ZERO = 8.0, 16.0          # chosen: onset -> door at rest open (reach ~1 s, press 0.5 s, push 1 s, swing
                             # ~2-3 s at 0.6-1 rad/s); no timed human door-opening sequence found (U)
CONT_BACK_DEG = 10.0         # chosen: X5 "one continuous push": the door never swings back > 10 deg before E4
CONT_GAP_S = 0.3             # chosen: ... and no new push after the body has been off the door for > 0.3 s
CONT_S = 4.0                 # chosen: C3's window when the door never reaches 80 deg (E3 + 4 s)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.door = next(k for k, v in obj.items() if v.get("kind") == "room_door")
        dc = obj[self.door]
        self.lever = dc["lever"]
        lc = obj[self.lever]
        self.e_door, self.e_lever = dc.get("entity", self.door), lc.get("entity", self.lever)
        self.e_frame = dc["mount"]["entity"]
        self.ax_door = np.asarray(dc["joint"]["axis_world"], float)
        self.ax_lever0 = np.asarray(lc["joint"]["axis_world"], float)
        self.release = float(dc["latch"]["release_deg"]) * DEG
        self.stop = float(dc["stop_deg"]) * DEG


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def door_ang(ctx):
    """Opening angle (rad) of the leaf from its logged pose (CHOICE 1)."""
    s = sc(ctx)
    return ctx.memo("door_ang", lambda: hinge_angle(pose(ctx, s.door)[1], pose(ctx, s.door)[1][0], s.ax_door))


def lever_ang(ctx):
    """Lever angle (rad, + = pushed down) from the grip's logged pose in the leaf frame (CHOICE 1)."""
    def build():
        s = sc(ctx)
        ql = pose(ctx, s.door)[1]
        qg = pose(ctx, s.lever)[1]
        rel = S.qmul(S.qconj(ql), qg)
        a_leaf = S.qinvrot(ql[0], s.ax_lever0)
        return hinge_angle(rel, rel[0], a_leaf)
    return ctx.memo("lever_ang", build)


def body_on(ctx, ents):
    return ctx.ct.c(HY.body_entities(ctx.log), ents)


# ---- events -------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_held(ctx.ct.c(HANDS, sc(ctx).e_lever), ctx.hz, HOLD_S)


def e2(ctx):
    s = sc(ctx)
    ok = (lever_ang(ctx) >= s.release - REL_TOL_DEG * DEG) & body_on(ctx, s.e_lever)
    return B.first_true(ok)


def unlatch_frame(ctx):
    """The first frame the door moves MOVED_DEG, and whether the lever was at the release angle then (CHOICE 1)."""
    s = sc(ctx)
    th = door_ang(ctx)
    f = B.first_true(th >= MOVED_DEG * DEG)
    if f is None:
        return None, False
    lo = max(0, f - 2)
    ok = bool((lever_ang(ctx)[lo:f + 1] >= s.release - REL_TOL_DEG * DEG).any())
    return f, ok


def e3(ctx):
    f, ok = unlatch_frame(ctx)
    if f is None or not ok or ctx.event("E2") is None or f < ctx.event("E2") - 2:
        return None
    return B.first_true(door_ang(ctx) >= UNLATCH_DEG * DEG, f)


def e4(ctx):
    s = sc(ctx)
    e3_ = ctx.event("E3")
    if e3_ is None:
        return None
    f = B.first_true(door_ang(ctx) >= OPEN_DEG * DEG, e3_)
    if f is None:
        return None
    f45 = B.first_true(door_ang(ctx) >= 45 * DEG, e3_)
    win = slice(max(0, e3_ - B.n_frames(1.0, ctx.hz)), (f45 if f45 is not None else f) + 1)
    pushed = bool(body_on(ctx, [s.e_door, s.e_lever])[win].any())
    return f if pushed else None


def e5(ctx):
    s = sc(ctx)
    free = ~body_on(ctx, s.e_lever) & (lever_ang(ctx) <= LEVER_FREE_DEG * DEG)
    return B.first_held(free, ctx.hz, HOLD_S, B.after(ctx.event("E3")))


def door_w(ctx):
    return ctx.memo("door_w", lambda: np.gradient(door_ang(ctx)) * ctx.hz)


def e6(ctx):
    ok = (door_ang(ctx) >= OPEN_DEG * DEG) & (np.abs(door_w(ctx)) <= REST_W)
    return B.first_held(ok, ctx.hz, REST_S, B.after(ctx.event("E4")))


def e7(ctx):
    a, b = ctx.event("E5"), ctx.event("E6")
    if a is None or b is None:
        return None
    return home_frame(ctx, max(a, b) + 1)


EVENTS = [
    Event("E1", "Hand on the lever", e1, "a hand link touches the lever for >= 0.2 s"),
    Event("E2", "Lever pressed down", e2, "the lever (from its pose) at >= the latch's release angle - 2 deg, a body "
                                         "link touching it"),
    Event("E3", "Door unlatched", e3, "the door (from its pose) passes 5 deg after E2, the lever at the release angle "
                                     "when it first moved 1 deg"),
    Event("E4", "Door open 80 deg", e4, "after E3 the door reaches 80 deg, pushed by the body (a body contact on the "
                                       "door or lever between E3 - 1 s and 45 deg)"),
    Event("E5", "Lever released", e5, "after E3: no body contact with the lever and the lever within 5 deg of rest, "
                                     "for >= 0.2 s"),
    Event("E6", "Door at rest, open", e6, "after E4: the door >= 80 deg and still (<= 5 deg/s) for 0.5 s"),
    Event("E7", "Arm hangs again", e7, "after E5 and E6: R wrist within 10 cm / 45 deg of its start, still"),
]


# ---- motion -------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E3", "<", "E5"),
                          ("E4", "<", "E6"), ("E5", "<", "E7"), ("E6", "<", "E7")])


def check_m3(ctx):
    e6_ = ctx.event("E6")
    on = onset_frame(ctx, ctx.event("E1"))
    if e6_ is None or on is None:
        return ItemResult(0.0, {"E6": e6_, "onset": on},
                          "Not timed: the door never came to rest open (E6 not detected)." if e6_ is None
                          else "No movement onset of the right hand detected.")
    dur = float(ctx.t[e6_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset ({ctx.t[on]:.2f} s) to the door at rest open (E6) took {dur:.1f} s (full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    e1_ = ctx.event("E1")
    on = onset_frame(ctx, e1_)
    if e1_ is None or on is None or e1_ <= on:
        return ItemResult(0.0, {}, "No reach to the lever (onset or E1 not detected).")
    p = lpose(ctx, RH.palm)[0][on:e1_ + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho},
                      f"Reach to the lever: path / straight line = {rho:.2f} (full credit <= 1.6, 0 at 2.5).")


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (lever released) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, [s.e_door, s.e_lever, s.e_frame, "floor"], ctx.event("E1"))


# ---- contact ------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    s = sc(ctx)
    e2_, e3_ = ctx.event("E2"), ctx.event("E3")
    if e2_ is None:
        return ItemResult(0.0, {}, "The lever was never pressed to its release angle (E2 not detected).")
    ct = ctx.ct
    body = HY.body_entities(ctx.log)
    who = [l for l in body if ct.c(l, s.e_lever)[max(0, e2_ - 3):e2_ + 1].any()]
    rh = [l for l in who if l in RH.links]
    other = [l for l in who if l not in RH.links]
    a = 1.0 if rh and not other else (0.5 if (rh or [l for l in who if l in LH.links]) else 0.0)
    if e3_ is not None:
        hold = float(ct.c(RH.links, s.e_lever)[e2_:e3_ + 1].mean())
    else:
        hold = 0.0
    b = B.ramp(hold, 0.9, 0.5)
    note = (f"At E2 the lever was held down by {', '.join(who) if who else 'nothing logged'}"
            + ("" if a == 1 else " (full credit: the right hand alone)") +
            (f"; the right hand stayed on it {hold:.0%} of [E2, E3]." if e3_ is not None else
             "; the door never unlatched (E3 not detected)."))
    return ItemResult(0.5 * a + 0.5 * b, {"who": who, "hold_frac": hold}, note)


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (hand on the lever) not detected"


def check_c2(ctx):
    """CHOICE 5: the press only: the peak NET hand force on the lever over [E1, E3] (from the first
    touch until the door unlatches; the push that follows is C4's), 0.1 s running mean; a squeeze of the grip cancels."""
    s = sc(ctx)
    e1_ = ctx.event("E1")
    end = ctx.event("E3") if ctx.event("E3") is not None else ctx.T - 1
    pk, t = peak_net(ctx, s.e_lever, slice(e1_, end + 1), links=HANDS)
    return ItemResult(B.ramp(pk, LEVER_F_FULL, LEVER_F_ZERO), {"peak_N": pk, "t": t},
                      f"Peak net hand force on the lever while pressing it (until the door unlatched): {pk:.1f} N (the "
                      f"lever needs ~4-23 N; full credit <= {LEVER_F_FULL:.0f} N, 0 at {LEVER_F_ZERO:.0f} N).")


def check_c3(ctx):
    s = sc(ctx)
    e3_, e4_ = ctx.event("E3"), ctx.event("E4")
    if e3_ is None:
        return ItemResult(0.0, {}, "The door never unlatched (E3 not detected).")
    end = e4_ if e4_ is not None else min(ctx.T - 1, e3_ + B.n_frames(CONT_S, ctx.hz))
    ct = ctx.ct
    body = HY.body_entities(ctx.log)
    win = slice(e3_, end + 1)
    hand = float(ct.force(HANDS, [s.e_door, s.e_lever])[win].sum())
    other_l = [l for l in body if l not in HANDS and ct.c(l, [s.e_door, s.e_lever])[win].any()]
    if hand <= 0:
        return ItemResult(0.0, {"other": other_l}, "No hand pushed the door after it unlatched.")
    sc_ = 1.0 if not other_l else 0.5
    return ItemResult(sc_, {"other": other_l},
                      "The door was pushed open with the hand(s)" + (f"; also pushed by {', '.join(other_l)}." if other_l
                                                                       else " alone."))


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (door unlatched) not detected"


def check_c4(ctx):
    """CHOICE 5: the push: the peak NET body force on the leaf AND the lever after E3 (a shove routed through the
    lever counts here), 0.1 s running mean."""
    s = sc(ctx)
    pk, t = peak_net(ctx, [s.e_door, s.e_lever], slice(ctx.event("E3"), ctx.T))
    return ItemResult(B.ramp(pk, PUSH_F_FULL, PUSH_F_ZERO), {"peak_N": pk, "t": t},
                      f"Peak net body force on the door (leaf and lever) after unlatching: {pk:.1f} N (10 N for 0.3 s "
                      f"swings it open; full credit <= {PUSH_F_FULL:.0f} N, 0 at {PUSH_F_ZERO:.0f} N).")


def allowed(ctx):
    s = sc(ctx)
    return {l: {s.e_door, s.e_lever} for l in HANDS}


def check_c5(ctx):
    v = violations(ctx, allowed(ctx))
    T_v = float(v["mask"].sum()) / ctx.hz
    top = sorted(v["kinds"].items(), key=lambda kv: -kv[1])[:4]
    return ItemResult(B.ramp(T_v, 0.1, 1.5), {"T_v_s": T_v, "kinds": dict(top)},
                      f"Contacts outside the allowed set (hands on the door and lever, feet on the floor) for "
                      f"{T_v:.2f} s" + (": " + ", ".join(f"{k} {x:.2f} s" for k, x in top) if top else "") +
                      " (full credit <= 0.1 s, 0 at 1.5 s).")


def check_c6(ctx):
    s = sc(ctx)
    n = B.n_frames(1.0, ctx.hz)
    off = not bool(body_on(ctx, [s.e_door, s.e_lever])[-n:].any())
    return ItemResult(float(off), {"hands_off_last_1s": off},
                      "Nothing of the body touches the door or the lever in the last second." if off else
                      "The body still touches the door or the lever in the last second.")


# ---- manipulation -------------------------------------------------------------------------------------------------
def check_x1(ctx):
    f, ok = unlatch_frame(ctx)
    e3_ = ctx.event("E3")
    if e3_ is not None:
        return ItemResult(1.0, {"moved_frame": f}, f"The door came off its latch at {ctx.fmt_t(f)} with the lever "
                          f"pressed to {np.degrees(lever_ang(ctx)[f]):.0f} deg (release "
                          f"{np.degrees(sc(ctx).release):.0f} deg).")
    if f is not None and not ok:
        return ItemResult(0.0, {"moved_frame": f}, "The door moved without the lever at its release angle (the latch "
                          "was not drawn in by the lever): not counted.")
    return ItemResult(0.0, {}, "The door never came off its latch (E3 not detected).")


def check_x2(ctx):
    th = door_ang(ctx)
    end = float(np.degrees(th[-1]))
    st = stance(ctx)
    e4_ = ctx.event("E4")
    ok = e4_ is not None and end >= OPEN_DEG and not st["any_lost"]
    why = [] if ok else [w for w, c in (("never pushed to 80 deg (E4 not detected)", e4_ is None),
                                         (f"open only {end:.0f} deg at the end", end < OPEN_DEG),
                                         ("the stance was lost", st["any_lost"])) if c]
    return ItemResult(float(ok), {"end_deg": end, "E4": e4_},
                      f"Door open {end:.0f} deg at the end (needs >= {OPEN_DEG:.0f})" +
                      (", pushed open by the person, who stays standing." if ok else ": " + "; ".join(why) + "."))


def gate_x1(ctx):
    return ctx.event("E3") is not None, "X1 (door unlatched with the lever) not passed"


def check_x3(ctx):
    s = sc(ctx)
    la = float(np.degrees(lever_ang(ctx)[-1]))
    free = not bool(body_on(ctx, s.e_lever)[-B.n_frames(0.5, ctx.hz):].any())
    ok = la <= LEVER_REST_DEG and free
    return ItemResult(float(ok), {"lever_end_deg": la, "free": free},
                      f"At the end the lever is at {la:.1f} deg from its rest stop (needs <= {LEVER_REST_DEG:.0f}) and "
                      + ("untouched." if free else "still touched."))


def check_x4(ctx):
    e6_ = ctx.event("E6")
    e3_ = ctx.event("E3")
    wpk = float(np.abs(door_w(ctx)[e3_:]).max()) if e3_ is not None else float("nan")
    a = 0.5 * (e6_ is not None)
    b = 0.5 * B.ramp(wpk, SLAM_W_FULL, SLAM_W_ZERO)
    return ItemResult(a + b, {"E6": e6_, "peak_w": wpk},
                      ("The door came to rest open (E6)" if e6_ is not None else "The door never came to rest open")
                      + f"; peak door speed {wpk:.2f} rad/s (full credit <= {SLAM_W_FULL}, 0 at {SLAM_W_ZERO}: a slam).")


def check_x5(ctx):
    e3_, e4_ = ctx.event("E3"), ctx.event("E4")
    if e4_ is None:
        return ItemResult(0.0, {}, "The door never reached 80 deg after unlatching (E4 not detected).")
    s = sc(ctx)
    th = door_ang(ctx)[e3_:e4_ + 1]
    back = float(np.degrees((np.maximum.accumulate(th) - th).max()))
    on = body_on(ctx, [s.e_door, s.e_lever])[e3_:e4_ + 1]
    # a re-push: contact resumes after a gap > CONT_GAP_S off the door
    gap, repush = 0, False
    for c in on:
        if c:
            if gap > B.n_frames(CONT_GAP_S, ctx.hz):
                repush = True
                break
            gap = 0
        else:
            gap += 1
    ok = back <= CONT_BACK_DEG and not repush
    return ItemResult(float(ok), {"swing_back_deg": back, "repush": repush},
                      f"From unlatching to 80 deg the door swung back at most {back:.0f} deg (limit "
                      f"{CONT_BACK_DEG:.0f})" + ("; it needed a second push." if repush else ", in one push."))


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches to the lever", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e5, gate_label="E5"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "R hand", "\"Push the lever handle down\" with the right hand, held until the door is off "
                                    "its latch", 6, check_c1),
    Item("C2", "contact", "Hands", "The lever is worked with a person-like force", 5, check_c2, gate=gate_e1,
         gate_label="E1"),
    Item("C3", "contact", "Hands", "The door is pushed open with the hand(s)", 6, check_c3),
    Item("C4", "contact", "Body", "The push uses a person-like force (no shove)", 5, check_c4, gate=gate_e3,
         gate_label="E3"),
    Item("C5", "contact", "All links", "Only the hands touch the door; nothing else is touched or leaned on", 5,
         check_c5, multiplier="progress"),
    Item("C6", "contact", "Hands", "The hands let go of the door and the lever", 3, check_c6, gate=gate_e5,
         gate_label="E5"),
    Item("X1", "manipulation", "Latch", "The latch is released with the lever", 8, check_x1),
    Item("X2", "manipulation", "Door", "Door open at least 80 degrees (the person still standing)", 17, check_x2),
    Item("X3", "manipulation", "Lever", "Handle back in its resting position", 8, check_x3, gate=gate_x1,
         gate_label="X1"),
    Item("X4", "manipulation", "Door", "The door comes to rest open without slamming", 6, check_x4, gate=gate_x1,
         gate_label="X1"),
    Item("X5", "manipulation", "Door", "The door is opened in one continuous push", 6, check_x5, gate=gate_x1,
         gate_label="X1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="open_lever_door", title="Open a lever-handle door", items=list(ITEMS), events=list(EVENTS))
