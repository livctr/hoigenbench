"""unload_glasses rubric (status pending_physics): tasks/unload_glasses/source/rubric.md.

ADL-056 "Unload clean glasses from the dishwasher" (tasks/adl_library.csv): open the dishwasher and pull out the top
rack, open the cabinet, move each glass to the cabinet shelf upright, then push in the rack and close both doors.
Success: all glasses upright in the cabinet; rack in; both doors closed. 100 = Motion 25 + Contact 30 + Manipulation
45. Written against the real scene; the body cannot yet make the low reach (task.yaml `pending`). CHOICES (rubric.md
s.6):
  1. Every mechanism is re-checked from its handle's logged pose (the fixture helpers) and needs a body contact
     when it starts to move.
  2. "Upright in the cabinet" = the glass's base centre inside the cabinet's carcass box, tilted <= 15 deg from
     upright (base down), resting on the carcass, untouched; per glass, at the end (X1).
  3. The glasses start upside down: turning each over is part of the motion; how (wrist / forearm turn while held,
     or set down and regrasped) is free. Grasp and grip force are manner items.
  4. Balance (M2); a lost stance voids the end state.
v5 (2026-12-04; source/rubric.md "v5"): the drawer starts fully out and the cabinet door starts open
(constants `q_start`): E1 / E2 / E3 are pre-satisfied at frame 0 (opened before the episode); X2 / X3 need the body to push
the drawer 1 cm in, X4 the body to swing the door 3 deg shut; C3 scores the closings (a hand on the part >= 50 %); M4 the
reach to the first glass. Success items X1-X4 keep their text and points.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import rubric as K

# ---- Whole-body block: identical in every rubric.py that shares it.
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


def fx_q_start(ctx, name):
    """v5: the fixture's displacement at the start when the scene starts it open (constant `q_start`), else 0."""
    return float(fx_const(ctx, name).get("q_start", 0.0) or 0.0)


def fx_closing(ctx, name, q_moved, start=0):
    """v5: first frame a fixture that started open has moved q_moved toward closed from its start, with a body
    link on it then (frames f-6..f); None if never (or if it did not start open)."""
    q0 = fx_q_start(ctx, name)
    if q0 <= 0.0:
        return None
    f = B.first_true(fx_q(ctx, name) <= q0 - q_moved, start)
    if f is None:
        return None
    if not ctx.ct.c(HY.body_entities(ctx.log), fx_ents(ctx, name))[max(0, f - 6):f + 1].any():
        return None
    return f


def fx_opened(ctx, name, q_open, q_moved, start=0):
    """First frame the fixture reaches q_open, provided a body link touched it when it first moved q_moved.
    v5: a fixture the scene starts open is handled by e1 / e2 / e3 (pre-opened readings), not here."""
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
DOOR_OPEN = 80 * DEG          # chosen: the dishwasher door down (horizontal = 90 deg; the racks roll out over it)
DOOR_MOVED = 3 * DEG          # chosen
RACK_OUT, RACK_MOVED, RACK_IN = 0.20, 0.01, 0.01   # derived (CHOICE UG-1): the front row clears the tub at 0.195 m
#                                                  (pegs y 0.16 + glass radius 0.035); was 0.25 chosen
CAB_OPEN, CAB_MOVED = 70 * DEG, 3 * DEG            # chosen: the cabinet door out of the way of a glass
CLOSED_TOL = 2 * DEG          # chosen: a door within 2 deg of closed (catches pull it the rest)
# v4 drawer style (2026-12-03; scene `drawer: upper`, as load_plate_dishwasher v5): the
# top drawer is both the dishwasher "door" and the top rack. Opened = pulled >= 10 cm out (chosen: a hand's width, clear
# of the front's seal), closed = within 3 mm (chosen). E2 (rack out >= 20 cm) and X2 (rack in <= 1 cm) read the same drawer.
DRAWER_OPEN, DRAWER_MOVED, DRAWER_SHUT = 0.10, 0.01, 0.003   # chosen (see above)
UPRIGHT = 15 * DEG            # chosen (as tv_remote's set-down): upright, base down; v6: or rim down (>= 165)
IN_S = 0.3                    # chosen
GRIP_BAND = (1.0, 4.5, 9.3, 18.6)        # derived / chosen: the grip-load v2 band (Flanagan & Wing 1997 two-digit GF/LF)
F_FULL, F_ZERO = 40.0, 100.0  # derived / chosen: the door latch takes 20 N, racks ~3-6 N, the cabinet catch ~20 N
SUPPORT_F_FULL, SUPPORT_F_ZERO = 30.0, 100.0   # chosen
DROP_F = 30.0                 # chosen: a glass that hits anything with > 30 N (a knock) or touches the floor is "dropped"
TIME_FULL, TIME_ZERO = 30.0, 60.0        # chosen: 3 openings, 2 transfers, 3 closings at ~3-4 s; no timed sequence (U)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        door = next((k for k, v in obj.items() if v.get("fixture") == "dishwasher_door"), None)
        self.upper = next(k for k, v in obj.items() if v.get("fixture") == "drawer" and v.get("rack") == "upper")
        self.lower = next((k for k, v in obj.items() if v.get("fixture") == "drawer" and v.get("rack") == "lower"), None)
        self.drawer = door is None                         # drawer style (v4): the top drawer is the door
        self.door = self.upper if self.drawer else door
        self.open_q, self.moved_q, self.shut_q = ((DRAWER_OPEN, DRAWER_MOVED, DRAWER_SHUT) if self.drawer
                                                  else (DOOR_OPEN, DOOR_MOVED, CLOSED_TOL))
        self.cab = next(k for k, v in obj.items() if v.get("fixture") == "cabinet_door")
        cc = obj[self.cab]
        b = cc["mount"]["box_world"]
        self.cab_c = np.asarray(b["centre"], float)
        self.cab_h = np.asarray(b["half"], float)
        self.cab_mount = cc["mount"]["entity"]
        self.glasses = [k for k, v in obj.items() if v.get("kind") == "grasp_object"]
        self.mass = {g: float(obj[g]["mass"]) for g in self.glasses}
        self.dw = obj[self.upper]["mount"]["entity"]
        self.table = C.get("table", {}).get("entity", "table")
        # v7: the tall unit under the cabinet (a second `table` furniture named "table_tall") counts as
        # furniture for the lean and knock terms; absent in older scenes
        self.furn = [self.table] + (["table_tall"] if self.dw and C.get("_v7_tall", True) and _has_tall(C) else [])
        # v7 fix: the second table builder overwrites C["table"], so self.table reads "table_tall" and the counter
        # ("table") was missing from the lean / knock terms and from C5's allowed tops; list both
        if "table_tall" in self.furn or self.table == "table_tall":
            self.furn = list(dict.fromkeys(["table", "table_tall"] + self.furn))


def _has_tall(C) -> bool:
    """v7: the scene has the tall unit (its cameras / constants do not list furniture, so read the task's scene)."""
    import os, yaml
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task.yaml")
    try:
        return any(f.get("name") == "table_tall" for f in (yaml.safe_load(open(p))["scene"].get("furniture") or []))
    except Exception:
        return False


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def body_on(ctx, ents):
    return ctx.ct.c(HY.body_entities(ctx.log), ents)


def upright(ctx, g):
    """v6: "stored" = standing on its base (tilt <= 15 deg) OR on its rim (tilt >= 165 deg, rim-down
    storage, as glasses dry and are commonly kept); lying on its side (or leaning) still fails."""
    t = S.tilt(pose(ctx, g)[1])
    return (t <= UPRIGHT) | (t >= np.pi - UPRIGHT)


def in_cab(ctx, g):
    def build():
        s = sc(ctx)
        p = pose(ctx, g)[0]
        lo = s.cab_c - s.cab_h - np.array([0, 0, 0.01])
        hi = s.cab_c + s.cab_h
        return np.all((p >= lo) & (p <= hi), axis=-1) & upright(ctx, g) & oc(ctx, g, s.cab_mount)
    return ctx.memo(("in_cab", g), build)


def placed(ctx, g):
    return in_cab(ctx, g) & ~body_on(ctx, g)


def pre_open(ctx):
    """v5: the scene starts the drawer out (and the cabinet open): the openings are not scored."""
    return fx_q_start(ctx, sc(ctx).door) > 0.0


def e1(ctx):
    s = sc(ctx)
    if pre_open(ctx):                                    # v5: the first hand contact with a glass
        return B.first_true(ctx.ct.c(HANDS, list(s.glasses)))
    return fx_opened(ctx, s.door, s.open_q, s.moved_q)


GLASS_UP = 0.03               # v5, chosen: a glass lifted 3 cm off its peg with a hand on it


def e2(ctx):
    s = sc(ctx)
    if pre_open(ctx):                                    # v5: after E1, a glass lifted 3 cm off its peg with a hand on it
        e1_ = ctx.event("E1")
        if e1_ is None:
            return None
        m = np.zeros(ctx.T, bool)
        for g in s.glasses:
            p, _ = pose(ctx, g)
            m |= (p[:, 2] >= p[0, 2] + GLASS_UP) & ctx.ct.c(HANDS, g)
        return B.first_true(m, e1_)
    return fx_opened(ctx, s.upper, RACK_OUT, RACK_MOVED)


def e3(ctx):
    s = sc(ctx)
    if fx_q_start(ctx, s.cab) > 0.0:                     # v5: the cabinet (started open) swung 3 deg shut by the body
        return fx_closing(ctx, s.cab, CAB_MOVED)
    return fx_opened(ctx, s.cab, CAB_OPEN, CAB_MOVED)


def glass_in(ctx):
    def build():
        e1_ = ctx.event("E1")              # CHOICE UG-1: searched from E1 (the dishwasher open), not E2
        return {g: (None if e1_ is None else B.first_held(placed(ctx, g), ctx.hz, IN_S, e1_)) for g in sc(ctx).glasses}
    return ctx.memo("glass_in", build)


def e4(ctx):
    fs = [f for f in glass_in(ctx).values() if f is not None]
    return min(fs) if fs else None


def e5(ctx):
    fs = list(glass_in(ctx).values())
    return None if any(f is None for f in fs) else max(fs)


def rack_moved(ctx):
    """CHOICE UG-1: the first frame the upper rack has moved 1 cm out with a body link on it (None if never)."""
    # v5: a drawer that started out must be moved 1 cm IN by the body
    if fx_q_start(ctx, sc(ctx).upper) > 0.0:
        return ctx.memo("rack_moved", lambda: fx_closing(ctx, sc(ctx).upper, RACK_MOVED))
    return ctx.memo("rack_moved", lambda: fx_opened(ctx, sc(ctx).upper, RACK_MOVED, RACK_MOVED))


def last_glass_in(ctx):
    """CHOICE UG-2: E5 when every glass is in, else the last glass that went in (None if none did)."""
    fs = [f for f in glass_in(ctx).values() if f is not None]
    return max(fs) if fs else None


def e6(ctx):
    # CHOICE UG-2: searched after the last glass placed (E5, or the last one in when a glass is missing), and only
    # once the body has moved the rack out
    if rack_moved(ctx) is None:
        return None
    return B.first_held(fx_closed_mask(ctx, sc(ctx).upper, RACK_IN), ctx.hz, IN_S, B.after(last_glass_in(ctx)))


def both_closed(ctx):
    s = sc(ctx)
    return fx_closed_mask(ctx, s.door, s.shut_q) & fx_closed_mask(ctx, s.cab, CLOSED_TOL)


def e7(ctx):
    return B.first_held(both_closed(ctx) & fx_closed_mask(ctx, sc(ctx).upper, RACK_IN), ctx.hz, IN_S,
                        B.after(ctx.event("E6")))


def e8(ctx):
    e7_ = ctx.event("E7")
    return None if e7_ is None else home_frame(ctx, e7_ + 1)


EVENTS = [
    Event("E1", "Dishwasher open", e1, "door (from its handle's pose) >= 80 deg (drawer style: the drawer >= 10 cm out; v5, drawer started out: the first hand contact with a glass); "
          "a body contact when it moved 3 deg (1 cm)"),
    Event("E2", "Top rack out", e2, "upper rack >= 20 cm out; a body contact when it moved 1 cm (v5, drawer started out: "
          "after E1, a glass 3 cm off its peg with a hand on it)"),
    Event("E3", "Cabinet open", e3, "cabinet door >= 70 deg; a body contact when it moved 3 deg (v5, cabinet started open: "
          "the door swung 3 deg shut with a body contact)"),
    Event("E4", "First glass in", e4, "after E1: a glass upright on the cabinet shelf, released, 0.3 s"),
    Event("E5", "All glasses in", e5, "after E1: every glass has stood upright on the shelf, released, 0.3 s"),
    Event("E6", "Rack pushed in", e6, "after the last glass in (E5, or the last one placed) and the rack moved out by "
          "the body: the upper rack within 1 cm of closed, 0.3 s"),
    Event("E7", "Doors closed", e7, "after E6: both doors within 2 deg of closed (drawer style: the drawer within 3 mm) "
          "and the rack in, 0.3 s"),
    Event("E8", "Arm hangs again", e8, "after E7: R wrist within 10 cm / 45 deg of its start, still"),
]


def check_m1(ctx):
    if pre_open(ctx):        # v5: E1 glass touched, E2 lifted, E3 cabinet swung shut (after the last glass)
        return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E4"), ("E4", "<=", "E5"), ("E5", "<", "E6"),
                              ("E5", "<", "E3"), ("E3", "<=", "E7"), ("E6", "<", "E7"), ("E7", "<", "E8")])
    return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<=", "E5"),
                          ("E5", "<", "E6"), ("E6", "<", "E7"), ("E7", "<", "E8")])


def check_m3(ctx):
    e7_, on = ctx.event("E7"), onset_frame(ctx)
    if e7_ is None or on is None:
        return ItemResult(0.0, {}, "Not timed: the doors were never closed on the put-away glasses (E7 not detected).")
    dur = float(ctx.t[e7_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to both doors closed (E7): {dur:.0f} s (full credit <= {TIME_FULL:.0f} s, 0 "
                      f"at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    on = onset_frame(ctx)
    tgt = fx_ents(ctx, sc(ctx).door)
    if fx_q_start(ctx, sc(ctx).door) > 0.0:             # v5: the drawer started out: the reach to the first glass
        tgt = list(sc(ctx).glasses)
    f = B.first_true(ctx.ct.c(HANDS, tgt), on) if on is not None else None
    if on is None or f is None or f <= on:
        return ItemResult(0.0, {}, "No reach to the dishwasher door detected.")
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:f + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"Reach to the dishwasher door: path / straight line "
                                                           f"{rho:.2f} (full credit <= 1.6, 0 at 2.5).")


def gate_e7(ctx):
    return ctx.event("E7") is not None, "E7 (doors closed) not detected"


def check_m6(ctx):
    s = sc(ctx)
    ents = fx_ents(ctx, s.door) + fx_ents(ctx, s.upper) + (fx_ents(ctx, s.lower) if s.lower else []) + fx_ents(ctx, s.cab) + \
        [s.dw, s.cab_mount, "floor"] + s.furn + s.glasses
    return check_plausible(ctx, ents, B.first_true(ctx.ct.c(HANDS, fx_ents(ctx, s.door))))


def lifted_in_grasp(ctx):
    def build():
        return {g: bool((K.held_lifted(ctx, "R", g).holds | K.held_lifted(ctx, "L", g).holds).any())
                for g in sc(ctx).glasses}
    return ctx.memo("lifted", build)


def check_c1(ctx):
    tr = lifted_in_grasp(ctx)
    n = sum(tr.values())
    return ItemResult(n / len(tr), {"in_grasp": tr}, f"{n}/{len(tr)} glasses were lifted off the rack in a grasp (thumb "
                      "opposing >= 2 fingers).")


def gate_e4(ctx):
    return ctx.event("E4") is not None, "E4 (a glass on the shelf) not detected"


def check_c2(ctx):
    s = sc(ctx)
    vals = []
    for g in s.glasses:
        for side in ("R", "L"):
            r = K.grip_load(ctx, side, g, s.mass[g])["ratio"]
            if r is not None:
                vals.append(r)
                break
    if not vals:
        return ItemResult(0.0, {}, "No glass was held up by one hand alone: grip / load not measured.")
    r = float(np.median(vals))
    return ItemResult(K.band(r, *GRIP_BAND), {"ratios": vals}, f"Median grip / load {r:.1f} over the held glasses (full "
                      f"credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 below {GRIP_BAND[0]} or above {GRIP_BAND[3]}).")


def check_c3(ctx):
    s = sc(ctx)
    out = []
    for name, ev in ((s.door, "E1"), (s.upper, "E2"), (s.cab, "E3")):
        if fx_q_start(ctx, name) > 0.0:                 # v5: started open: the closing by hand is scored
            tol = RACK_IN if name == s.upper else (s.shut_q if name == s.door else CLOSED_TOL)
            mv = RACK_MOVED if name == s.upper else (s.moved_q if name == s.door else CAB_MOVED)
            f0 = fx_closing(ctx, name, 0.5 * mv)
            f1 = None if f0 is None else B.first_true(fx_closed_mask(ctx, name, tol), f0)
            if f0 is None or f1 is None:
                out.append(0.0)
                continue
            h, a = fx_handle_frac(ctx, name, slice(max(0, f0 - 6), f1 + 1))
            out.append(1.0 if max(h, a) >= 0.5 else 0.0)  # pushed shut by a hand on the handle or the front
            continue
        q = fx_q(ctx, name)
        f0, f1 = B.first_true(q >= 0.5 * (RACK_MOVED if name == s.upper else s.moved_q if name == s.door
                                          else DOOR_MOVED)), ctx.event(ev)
        if f0 is None or f1 is None:
            out.append(0.0)
            continue
        h, a = fx_handle_frac(ctx, name, slice(max(0, f0 - 6), f1 + 1))
        out.append(1.0 if h >= 0.5 else (0.5 if a >= 0.5 else 0.0))
    return ItemResult(sum(out) / 3, {"door": out[0], "rack": out[1], "cabinet": out[2]},
                      f"Opened by their handles: dishwasher door {out[0]:.1f}, rack {out[1]:.1f}, cabinet {out[2]:.1f} "
                      "(1 = a hand on the handle >= 50 % of the opening, 0.5 = elsewhere on the part).")


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (dishwasher open) not detected"


def check_c4(ctx):
    """CHOICE (s.14 hole 2): the largest peak NET body force on any one fixture (door / rack / cabinet
    door), 0.1 s running mean: a finger-thumb squeeze cancels; a pull, a push or leaning does not."""
    s = sc(ctx)
    pk = max(peak_net(ctx, fx_ents(ctx, n))[0] for n in (s.door, s.upper, s.cab))
    return ItemResult(B.ramp(pk, F_FULL, F_ZERO), {"peak_N": pk}, f"Peak net body force on a door or the rack {pk:.0f} "
                      f"N (full credit <= {F_FULL:.0f} N, 0 at {F_ZERO:.0f} N; squeezing a handle does not count).")


def check_c5(ctx):
    s = sc(ctx)
    ents = fx_ents(ctx, s.door) + fx_ents(ctx, s.upper) + (fx_ents(ctx, s.lower) if s.lower else []) + fx_ents(ctx, s.cab) + s.glasses
    return K.check_allowed_contacts({"hands": ents + [f"{e}:top" for e in dict.fromkeys([s.table] + s.furn)], "feet": ["floor"]})(ctx)


def check_c6(ctx):
    s = sc(ctx)
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), s.furn + [s.dw, s.cab_mount])
    return ItemResult(B.ramp(pk, SUPPORT_F_FULL, SUPPORT_F_ZERO), {"peak_N": pk},
                      f"Peak body force on the counter, dishwasher tub and cabinet {pk:.0f} N (full credit <= "
                      f"{SUPPORT_F_FULL:.0f} N, 0 at {SUPPORT_F_ZERO:.0f} N).")


def check_x1(ctx):
    s = sc(ctx)
    st = stance(ctx)
    res = {g: bool(placed(ctx, g)[-1]) for g in s.glasses}
    n = 0 if st["any_lost"] else sum(res.values())
    return ItemResult(n / len(res), {"in": res}, f"At the end {n}/{len(res)} glasses stand upright in the cabinet, "
                      "untouched" + (" (the stance was lost: 0)." if st["any_lost"] else "."))


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (rack out) not detected"


def gate_rack_moved(ctx):
    """CHOICE UG-1: X2 needs the rack moved out by the body (1 cm), not the 20 cm of E2."""
    return rack_moved(ctx) is not None, "the rack was never moved (out; v5: in, when it started out) by the body"


def check_x2(ctx):
    q = float(fx_q(ctx, sc(ctx).upper)[-1])
    return ItemResult(float(q <= RACK_IN), {"rack_m": q}, f"At the end the top rack is {q * 100:.1f} cm out (in: <= "
                                                          f"{RACK_IN * 100:.0f} cm).")


def check_x3(ctx):
    s = sc(ctx)
    if s.drawer:
        mm = 1e3 * float(fx_q(ctx, s.door)[-1])
        return ItemResult(float(mm <= 1e3 * s.shut_q), {"drawer_mm": mm},
                          f"At the end the dishwasher drawer is {mm:.1f} mm open (shut: <= {1e3 * s.shut_q:.0f}).")
    a = float(np.degrees(fx_q(ctx, s.door)[-1]))
    return ItemResult(float(a <= np.degrees(CLOSED_TOL)), {"door_deg": a},
                      f"At the end the dishwasher door is {a:.1f} deg open (closed: <= {np.degrees(CLOSED_TOL):.0f}).")


def gate_e3(ctx):
    if fx_q_start(ctx, sc(ctx).cab) > 0.0:              # v5: started open: the body must swing it 3 deg shut
        return fx_closing(ctx, sc(ctx).cab, CAB_MOVED) is not None, "the cabinet door (started open) was never moved shut by the body"
    return ctx.event("E3") is not None, "E3 (cabinet open) not detected"


def gate_x3(ctx):
    if fx_q_start(ctx, sc(ctx).door) > 0.0:             # v5: started out: the body must push it 1 cm in
        return rack_moved(ctx) is not None, "the drawer (started out) was never pushed in by the body"
    return gate_e1(ctx)


def check_x4(ctx):
    a = float(np.degrees(fx_q(ctx, sc(ctx).cab)[-1]))
    return ItemResult(float(a <= np.degrees(CLOSED_TOL)), {"cab_deg": a},
                      f"At the end the cabinet door is {a:.1f} deg open (closed: <= {np.degrees(CLOSED_TOL):.0f}).")


def gate_g(ctx):
    return any(lifted_in_grasp(ctx).values()), "no glass was lifted in a grasp"


def check_x5(ctx):
    s = sc(ctx)
    others = [e for e in ctx.ct.names if e not in set(HY.body_entities(ctx.log)) and e not in s.glasses]
    bad = []
    for g in s.glasses:
        if oc(ctx, g, "floor").any() or (ctx.ct.force(g, others) > DROP_F).any():
            bad.append(g)
    return ItemResult(float(not bad), {"dropped_or_knocked": bad}, "No glass dropped or knocked." if not bad else
                      f"Dropped or knocked (> {DROP_F:.0f} N or on the floor): {', '.join(bad)}.")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to the dishwasher door", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e7, gate_label="E7"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hands", "Each glass is lifted in a grasp", 6, check_c1),
    Item("C2", "contact", "Hands", "The glasses are held with a person-like grip force", 4, check_c2, gate=gate_e4,
         gate_label="E4"),
    Item("C3", "contact", "Hands", "Doors and rack are worked by their handles", 5, check_c3),
    Item("C4", "contact", "Body", "Doors and rack are worked with person-like forces", 5, check_c4, gate=gate_e1,
         gate_label="E1"),
    Item("C5", "contact", "All links", "Only the hands touch things", 5, check_c5, multiplier="progress"),
    Item("C6", "contact", "Body", "No leaning on the counter, dishwasher or cabinet", 5, check_c6, gate=gate_e1,
         gate_label="E1"),
    Item("X1", "manipulation", "Glasses", "All glasses upright in the cabinet (per glass)", 18, check_x1),
    Item("X2", "manipulation", "Rack", "Rack in at the end", 7, check_x2, gate=gate_rack_moved,
         gate_label="rack moved out by the body"),
    Item("X3", "manipulation", "Door", "Dishwasher door closed at the end", 7, check_x3, gate=gate_x3, gate_label="E1 / pushed in (v5)"),
    Item("X4", "manipulation", "Door", "Cabinet door closed at the end", 7, check_x4, gate=gate_e3, gate_label="E3 / swung shut (v5)"),
    Item("X5", "manipulation", "Glasses", "No glass dropped or knocked", 6, check_x5, gate=gate_g, gate_label="a grasp"),
]


def build_rubric() -> Rubric:
    return Rubric(task="unload_glasses", title="Unload clean glasses from the dishwasher", items=list(ITEMS),
                  events=list(EVENTS))
