"""load_plate_dishwasher rubric (status pending_physics): tasks/load_plate_dishwasher/source/
rubric.md.

ADL-013 "Load a plate into the dishwasher" (tasks/adl_library.csv): pull the door down, slide out the lower rack,
set the plate upright between the tines, slide the rack back in, close the door. Success: plate upright in the lower
rack; rack pushed in; door closed. 100 = Motion 25 + Contact 30 + Manipulation 45. Written against the real scene; the
body cannot yet reach the lower rack (task.yaml `pending`). Judgment calls (rubric.md s.6):
  1. Door and rack re-checked from their handles' logged poses (the fixture helpers), each needing a body contact when
     it starts to move.
  2. "Upright between the tines" = the plate's axis tilted >= 60 deg from vertical (standing on its edge), its centre
     inside one tine gap's box (the rack frame, moved with the rack), resting on the rack, untouched.
  3. The grasp and its force are manner items; which hand is free.
  4. Balance (M2); a lost stance voids the end state.
v8 (2026-12-04; source/rubric.md "Changes v8"): the top drawer starts pulled out (constants
`q_start`), so the pull is not scored: events E1 lifted, E2 in the tines, E3 drawer pushed in (a body contact when it
starts to move in), E4 shut, E5 arm hangs; the success items X1-X3 keep their text and points, gated on the body's push.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import rubric as K

# ---- whole-body block: identical in every standing rubric.py that carries it.
# Standing-body signals (the static stance, logged as extra/stance_*), the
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
# ---- end of the fixture helpers ------------------------------------------------------------------------------

# ---- thresholds ---------------------------------------------------------------------------------------------------
DOOR_OPEN, DOOR_MOVED = 80 * DEG, 3 * DEG    # chosen: the door down (the rack rolls out over it)
RACK_OUT, RACK_MOVED, RACK_IN = 0.24, 0.01, 0.01   # derived (source/rubric.md, changes): the front tine bank is clear of the counter
#                                                  at 0.24 m (builder geometry); was 0.30 chosen
CLOSED_TOL = 2 * DEG          # chosen
# v5 drawer style (2026-12-03; scene `drawer: lower`): the top drawer is both the "door" and the
# rack. Opened = pulled >= 10 cm out (chosen: a hand's width, clear of the front's seal), closed = within 3 mm (chosen).
DRAWER_OPEN, DRAWER_MOVED, DRAWER_SHUT = 0.10, 0.01, 0.003   # chosen (see above)
ON_EDGE = 60 * DEG            # chosen: "upright" = the plate's axis >= 60 deg from vertical (a plate in tines leans ~10-20)
IN_S = 0.3                    # chosen
GRIP_BAND = (1.0, 4.5, 9.3, 18.6)        # derived / chosen: the grip-load v2 band (cf. AUTHORING 7.4)
F_FULL, F_ZERO = 40.0, 100.0  # derived / chosen: the door latch takes 20 N, the rack ~3-6 N
SUPPORT_F_FULL, SUPPORT_F_ZERO = 30.0, 100.0   # chosen
DROP_F = 40.0                 # chosen: a plate knocked > 40 N or on the floor is "dropped"
TIME_FULL, TIME_ZERO = 20.0, 40.0        # chosen: 2 openings, 1 transfer, 2 closings at ~3-4 s; no timed sequence (U)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.lower = next(k for k, v in obj.items() if v.get("fixture") == "drawer" and v.get("rack") == "lower")
        door = next((k for k, v in obj.items() if v.get("fixture") == "dishwasher_door"), None)
        self.drawer = door is None                         # drawer style (v5): the drawer is the door
        self.door = self.lower if self.drawer else door
        self.upper = next((k for k, v in obj.items() if v.get("fixture") == "drawer" and v.get("rack") == "upper"), None)
        self.open_q, self.moved_q, self.shut_q = ((DRAWER_OPEN, DRAWER_MOVED, DRAWER_SHUT) if self.drawer
                                                  else (DOOR_OPEN, DOOR_MOVED, CLOSED_TOL))
        lc = obj[self.lower]
        self.q_start = float(lc.get("q_start", 0.0))      # v8: the drawer's travel at the start
        self.r0 = np.asarray(lc["rack_origin_world_q0"], float)
        self.r_ax = np.asarray(lc["joint"]["axis_world"], float)
        self.slots = [(np.asarray(sl["centre"], float), np.asarray(sl["half"], float)) for sl in lc["slots"]]
        self.e_rack = lc["moving"]["entity"]
        self.plate = next(k for k, v in obj.items() if v.get("kind") == "grasp_object")
        self.mass = float(obj[self.plate]["mass"])
        self.dw = obj[self.lower]["mount"]["entity"]
        self.table = C.get("table", {}).get("entity", "table")


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def body_on(ctx, ents):
    return ctx.ct.c(HY.body_entities(ctx.log), ents)


def plate_centre(ctx):
    """The plate's geometric centre (its frame origin is its lowest point at rest; the centre is 12 mm up its axis)."""
    def build():
        s = sc(ctx)
        p, q = pose(ctx, s.plate)
        return p + S.qrot(q, np.broadcast_to([0.0, 0.0, 0.012], p.shape))
    return ctx.memo("plate_c", build)


def in_slot(ctx):
    def build():
        s = sc(ctx)
        q = fx_q(ctx, s.lower)
        rack = s.r0[None, :] + q[:, None] * s.r_ax[None, :]
        loc = plate_centre(ctx) - rack                     # the rack only translates (mount yaw 0 in this scene)
        ok = np.zeros(ctx.T, bool)
        for c, h in s.slots:
            ok |= np.all(np.abs(loc - c - np.array([0, 0, 0.13])) <= h + np.array([0, 0, 0.0]), axis=-1)
        tilt = S.tilt(pose(ctx, s.plate)[1])
        return ok & (tilt >= ON_EDGE) & oc(ctx, s.plate, [s.e_rack, s.lower])
    return ctx.memo("in_slot", build)


def placed(ctx):
    return in_slot(ctx) & ~body_on(ctx, sc(ctx).plate)


def fx_pushed(ctx, name, q_moved, start=0):
    """v8: first frame (>= start) the fixture has moved q_moved IN from its travel at `start`, provided a body link
    touched it then (as fx_opened, for a closing)."""
    q = fx_q(ctx, name)
    f = B.first_true(q <= q[start] - q_moved, start)
    if f is None:
        return None
    if not ctx.ct.c(HY.body_entities(ctx.log), fx_ents(ctx, name))[max(0, f - 6):f + 1].any():
        return None
    return f


def lifted(ctx):
    s = sc(ctx)
    return ctx.memo("lifted", lambda: K.held_lifted(ctx, "R", s.plate).holds | K.held_lifted(ctx, "L", s.plate).holds)


def e1(ctx):
    return B.first_held(lifted(ctx), ctx.hz, HOLD_S)


def e2(ctx):
    return B.first_held(placed(ctx), ctx.hz, IN_S, ctx.event("E1"))


def push_start(ctx):
    """The frame the body starts pushing the loaded drawer in (moved 1 cm in from where it stood at E2, a body contact
    then), or None. (From its travel at E2, not at the start: setting the plate down may nudge the drawer.)"""
    e2_ = ctx.event("E2")
    if e2_ is None:
        return None
    s = sc(ctx)
    return ctx.memo("push_start", lambda: fx_pushed(ctx, s.lower, RACK_MOVED, e2_))


def e3(ctx):
    s = sc(ctx)
    f = push_start(ctx)
    if f is None:
        return None
    return B.first_held(fx_closed_mask(ctx, s.lower, RACK_IN) & in_slot(ctx), ctx.hz, IN_S, f)


def e4(ctx):
    s = sc(ctx)
    ok = fx_closed_mask(ctx, s.door, s.shut_q) & fx_closed_mask(ctx, s.lower, RACK_IN)
    return B.first_held(ok, ctx.hz, IN_S, B.after(ctx.event("E3")))


def e5(ctx):
    e4_ = ctx.event("E4")
    return None if e4_ is None else home_frame(ctx, e4_ + 1)


EVENTS = [
    Event("E1", "Plate lifted", e1, "a hand holds the plate lifted off the counter (thumb opposing >= 2 fingers), 0.2 s"),
    Event("E2", "Plate in the tines", e2, "after E1: the plate on its edge (axis >= 60 deg from vertical), its centre in a "
                                         "tine gap, resting on the rack, released, 0.3 s"),
    Event("E3", "Drawer pushed in", e3, "after E2: the drawer (pulled out at the start) moved 1 cm in from where it stood at "
                                       "E2 with a body contact, then within 1 cm of closed with the plate still in its slot, 0.3 s"),
    Event("E4", "Drawer shut", e4, "after E3: the drawer within 3 mm of closed, 0.3 s"),
    Event("E5", "Arm hangs again", e5, "after E4: R wrist within 10 cm / 45 deg of its start, still"),
]


def check_m1(ctx):
    return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5")])


def check_m3(ctx):
    e4_, on = ctx.event("E4"), onset_frame(ctx)
    if e4_ is None or on is None:
        return ItemResult(0.0, {}, "Not timed: the loaded drawer was never pushed shut (E4 not detected).")
    dur = float(ctx.t[e4_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the drawer shut (E4): {dur:.0f} s (full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def first_plate_touch(ctx, start=0):
    return B.first_true(ctx.ct.c(HANDS, sc(ctx).plate), start)


def check_m4(ctx):
    on = onset_frame(ctx)
    f = first_plate_touch(ctx, on) if on is not None else None
    if on is None or f is None or f <= on:
        return ItemResult(0.0, {}, "No reach to the plate detected.")
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:f + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"Reach to the plate: path / straight line "
                                                           f"{rho:.2f} (full credit <= 1.6, 0 at 2.5).")


def gate_e4(ctx):
    return ctx.event("E4") is not None, "E4 (drawer shut) not detected"


def check_m6(ctx):
    s = sc(ctx)
    ents = fx_ents(ctx, s.door) + fx_ents(ctx, s.lower) + (fx_ents(ctx, s.upper) if s.upper else []) + [s.dw, s.table, "floor", s.plate]
    return check_plausible(ctx, ents, first_plate_touch(ctx))


def check_c1(ctx):
    e1_ = ctx.event("E1")
    sl = ctx.window("E1", "E2")
    if e1_ is None:
        return ItemResult(0.0, {}, "The plate was never lifted in a grasp (E1 not detected).")
    if sl is None:
        return ItemResult(2 / 6, {}, "Lifted in a grasp (E1) but never stood in the tines (E2).")
    s_ = sc(ctx)
    grip = K.grasped_by(ctx, "R", s_.plate).holds | K.grasped_by(ctx, "L", s_.plate).holds
    sl = slice(sl.start, max(sl.start + 1, sl.stop - 1))         # up to the release (E2 starts after it)
    miss = 1.0 - float(grip[sl].mean())
    return ItemResult((2 + 4 * B.ramp(miss, 0.10, 0.50)) / 6, {"miss": miss},
                      f"The plate was held in a grasp from the lift to the tines except {miss:.0%} of frames (full credit "
                      "<= 10 %).")


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (plate lifted) not detected"


def check_c2(ctx):
    s = sc(ctx)
    for side in ("R", "L"):
        g = K.grip_load(ctx, side, s.plate, s.mass)
        if g["ratio"] is not None:
            return ItemResult(K.band(g["ratio"], *GRIP_BAND), g, f"Grip / load {g['ratio']:.1f} (full credit "
                              f"{GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 below {GRIP_BAND[0]} or above {GRIP_BAND[3]}).")
    return ItemResult(0.0, {}, "The plate was never held up by one hand alone: grip / load not measured.")


def check_c3(ctx):
    """v8: the loaded drawer pushed in by hand on the drawer (its bar or its front): the fraction of the push (from it
    first moves in to E3) with a hand on the drawer's parts. People push a drawer shut with the palm on its front or
    on its handle (both full credit)."""
    s = sc(ctx)
    f0, f1 = push_start(ctx), ctx.event("E3")
    if f0 is None or f1 is None:
        return ItemResult(0.0, {"push": 0.0}, "The loaded drawer was never pushed in by the body (E3 not detected).")
    _, a = fx_handle_frac(ctx, s.lower, slice(max(0, f0 - 6), f1 + 1))
    sc_ = 1.0 if a >= 0.5 else (0.5 if a >= 0.2 else 0.0)
    return ItemResult(sc_, {"push": a}, f"A hand on the drawer (bar or front) during {a:.0%} of the push (full credit >= "
                                        "50 %, half >= 20 %).")


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (the loaded drawer pushed in by the body) not detected"


def check_c4(ctx):
    """AUTHORING s.14 hole 2: the largest peak NET body force on the drawer, 0.1 s running mean: a
    finger-thumb squeeze cancels; a push or leaning does not."""
    s = sc(ctx)
    pk = max(peak_net(ctx, fx_ents(ctx, n))[0] for n in {s.door, s.lower})
    return ItemResult(B.ramp(pk, F_FULL, F_ZERO), {"peak_N": pk}, f"Peak net body force on the drawer {pk:.0f} "
                      f"N (full credit <= {F_FULL:.0f} N, 0 at {F_ZERO:.0f} N; squeezing a handle does not count).")


def check_c5(ctx):
    s = sc(ctx)
    ents = fx_ents(ctx, s.door) + fx_ents(ctx, s.lower) + (fx_ents(ctx, s.upper) if s.upper else []) + [s.plate]
    return K.check_allowed_contacts({"hands": ents + [f"{s.table}:top"], "feet": ["floor"]})(ctx)


def check_c6(ctx):
    s = sc(ctx)
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), [s.table, s.dw])
    return ItemResult(B.ramp(pk, SUPPORT_F_FULL, SUPPORT_F_ZERO), {"peak_N": pk},
                      f"Peak body force on the counter and the dishwasher tub {pk:.0f} N (full credit <= "
                      f"{SUPPORT_F_FULL:.0f} N, 0 at {SUPPORT_F_ZERO:.0f} N).")


def check_x1(ctx):
    s = sc(ctx)
    st = stance(ctx)
    ok = bool(placed(ctx)[-1]) and bool(fx_closed_mask(ctx, s.lower, RACK_IN)[-1]) and not st["any_lost"]
    return ItemResult(float(ok), {}, "At the end the plate stands on its edge between the tines of the pushed-in rack, "
                      "untouched." if ok else "At the end the plate is not standing in the pushed-in rack" +
                      (" (the stance was lost)." if st["any_lost"] else "."))


def check_x2(ctx):
    q = float(fx_q(ctx, sc(ctx).lower)[-1])
    return ItemResult(float(q <= RACK_IN), {"rack_m": q}, f"At the end the drawer's rack is {q * 100:.1f} cm out (in: <= "
                                                          f"{RACK_IN * 100:.0f} cm).")


def check_x3(ctx):
    s = sc(ctx)
    if s.drawer:
        mm = 1e3 * float(fx_q(ctx, s.door)[-1])
        return ItemResult(float(mm <= 1e3 * s.shut_q), {"drawer_mm": mm},
                          f"At the end the drawer is {mm:.1f} mm open (shut: <= {1e3 * s.shut_q:.0f}).")
    a = float(np.degrees(fx_q(ctx, s.door)[-1]))
    return ItemResult(float(a <= np.degrees(CLOSED_TOL)), {"door_deg": a},
                      f"At the end the door is {a:.1f} deg open (closed: <= {np.degrees(CLOSED_TOL):.0f}).")


def check_x4(ctx):
    f = ctx.event("E2")
    return ItemResult(float(f is not None), {}, f"The plate was stood in the tines and let go at {ctx.fmt_t(f)}."
                      if f is not None else "The plate was never stood between the tines and let go (E2 not detected).")


def check_x5(ctx):
    s = sc(ctx)
    others = [e for e in ctx.ct.names if e not in set(HY.body_entities(ctx.log)) and e != s.plate]
    bad = oc(ctx, s.plate, "floor").any() or (ctx.ct.force(s.plate, others) > DROP_F).any()
    return ItemResult(float(not bad), {}, "The plate was not dropped or knocked." if not bad else
                      f"The plate fell or was knocked (> {DROP_F:.0f} N or on the floor).")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to the plate", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e4, gate_label="E4"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hand", "The plate is carried in a grasp", 6, check_c1),
    Item("C2", "contact", "Hand", "The plate is held with a person-like grip force", 4, check_c2, gate=gate_e1,
         gate_label="E1"),
    Item("C3", "contact", "Hand", "The drawer is pushed in by hand on its bar or front", 5, check_c3),
    Item("C4", "contact", "Body", "The drawer is worked with person-like forces", 5, check_c4, gate=gate_e3,
         gate_label="E3"),
    Item("C5", "contact", "All links", "Only the hands touch things", 5, check_c5, multiplier="progress"),
    Item("C6", "contact", "Body", "No leaning on the counter or the dishwasher", 5, check_c6, gate=gate_e1,
         gate_label="E1"),
    Item("X1", "manipulation", "Plate", "Plate upright in the lower rack, rack in, at the end", 15, check_x1,
         gate=gate_e3, gate_label="E3"),
    Item("X2", "manipulation", "Rack", "Rack pushed in at the end", 8, check_x2, gate=gate_e3, gate_label="E3"),
    Item("X3", "manipulation", "Door", "Door (drawer) closed at the end", 10, check_x3, gate=gate_e3, gate_label="E3"),
    Item("X4", "manipulation", "Plate", "The plate is set upright between the tines and let go", 6, check_x4),
    Item("X5", "manipulation", "Plate", "The plate is not dropped or knocked", 6, check_x5, gate=gate_e1, gate_label="E1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="load_plate_dishwasher", title="Load a plate into the dishwasher", items=list(ITEMS),
                  events=list(EVENTS))
