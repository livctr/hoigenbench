"""milk_to_fridge rubric (DRAFT): tasks/milk_to_fridge/source/rubric.md on simulation logs.

ADL-020 "Put a milk carton in the fridge" (tasks/adl_library.csv): take the milk out of the bag, open the fridge
door, place the carton upright on a door shelf, close the door. Success: milk upright on a fridge door shelf; door
closed. 100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers from log.constants (refrigerator.py,
grocery_tote.py, the catalog carton); thresholds labelled in source/rubric.md section 5. CHOICES (rubric.md s.6):
  1. The door's angle and the door-bin frame are recomputed from the door handle's logged pose (its rotation from
     handle_pose0 about the hinge axis); extra/fridge_door_q is not trusted. "Opened" (E1) needs a body contact on
     the door when it leaves its gasket.
  2. Which hand does what, and the order "take the milk out" / "open the door", are free (people do both orders);
     M1 only orders what must come first (the door open before the carton goes in, the carton in before the door
     closes). The grasp (C1) and its force (C2) are manner items, never gates.
  3. "On a door shelf" = the carton's frame origin (its base centre) inside one door bin's box (door frame), its
     base on that bin's floor (lowest point <= 5 mm above it; task v5: not perched on the bin's lip), tilted
     <= 15 deg, resting on the door (contact), untouched. Checked at release (E5), when the door is closed (E6) and at
     the end (X3): a carton that falls out when the door swings shut does not count.
  4. Balance is scored (M2); a lost stance ends the episode and voids the end state (X3).
Changes (rubric.md section 9): 5. the carton counts as placed (E5) only if the body touched it without a break from its
entry into the bin to its release, let go <= 8 cm above where it rests (no toss, no untouched carton); X3 needs E5,
X4 needs E5 (no free points for opening and closing the door alone); 6. C4 judges the NET force on the door (squeeze
cancels); 7. "out of the bag" (E3) needs the carton carried by the body alone, not a particular grasp (AUTHORING rule
5; C1 keeps the grasp as manner); C6 / X5 are gated on E3; X6 drops the set-down's own touchdown (K.carry_touch_frac).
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

# ---- thresholds (source/rubric.md, "Thresholds") ------------------------------------------------------------------
OPEN_DEG = 25.0              # chosen: E1 door open enough to put a carton in its lowest bin (reach screen: 25-45 deg)
MOVED_DEG = 2.0              # chosen: the door has left its gasket
CLOSED_DEG = 1.0             # chosen: closed = within 1 deg (the gasket pulls the door in over the last ~1 cm)
CLOSED_S = 0.3               # chosen
UPRIGHT_DEG = 15.0           # chosen (as tv_remote's set-down tilt): "upright"
OUT_CLEAR_M = 0.005          # chosen: out of the bag = the carton's base 5 mm above the tote's rim, not touching it
IN_STILL_S = 0.3             # chosen
BIN_FLOOR_M = 0.005          # chosen (task v5, as OUT_CLEAR_M: the rubric's 5 mm "clear of a surface"): the carton
                             # stands ON the shelf when the lowest point of its base is <= 5 mm above the bin's floor
                             # (contact settling is < 1 mm: a rig's carton rests at 0.9000 on the 0.90 floor; the
                             # bin's lip is 80 mm high, so a carton perched on the lip or an end wall is 70+ mm up)
GRIP_BAND = (1.0, 4.5, 9.3, 18.6)   # derived / chosen: grip-load v2 (summed hand normal force / m|a-g|): human band
                             # 4.5-6.2 (derived from two-digit GF/LF, Flanagan & Wing 1997);
                             # full to 9.3 (1.5x the band top, chosen), 0 at 18.6 (3x: "crushing", team rule) or below
                             # 1.0 (the friction floor 1/mu)
DOOR_F_FULL, DOOR_F_ZERO = 72.0, 144.0  # derived / chosen (CHOICE 6): NET force on the door; the gasket needs ~40 N at the
                             # handle (refrigerator.py: patents 40-70 N), the rig's opening peak 48 N; full <= 1.5 x 48 N,
                             # 0 at 3 x 48 N (chosen)
PLACE_DROP_M = 0.08          # chosen (CHOICE 5, as produce_to_crisper): let go <= 8 cm above where the carton comes to rest
SUPPORT_F_FULL, SUPPORT_F_ZERO = 30.0, 100.0   # chosen: a hand resting on the counter for balance carries ~10-30 N;
                             # leaning the body's weight on furniture is not part of the task
BUMP_FULL, BUMP_ZERO = 0.2, 1.0          # chosen: seconds the carried carton touches anything but the hand
TIME_FULL, TIME_ZERO = 12.0, 24.0        # chosen: ~6 phases x 1.5-2 s; no timed human sequence found (U)
TOTE_TILT = 30.0             # chosen: the tote stays standing (not knocked over)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.door = next(k for k, v in obj.items() if v.get("fixture") == "fridge_door")
        dc = obj[self.door]
        self.dc = dc
        self.fridge = dc["mount"]["entity"]
        self.e_door = obj_ents(C, self.door)
        self.milk = next(k for k, v in obj.items() if v.get("kind") == "grasp_object")
        self.tote = next(k for k, v in obj.items() if v.get("kind") == "tote")
        self.milk_mass = float(obj[self.milk]["mass"])
        self.tote_rim = float(obj[self.tote]["wall_height"])
        self.ax = np.asarray(dc["joint"]["axis_world"], float)
        self.pivot = np.asarray(dc["joint"]["pivot_world"], float)
        self.h0p = np.asarray(dc["handle_pose0"]["pos"], float)
        self.h0q = np.asarray(dc["handle_pose0"]["quat"], float)
        self.mq = np.asarray(dc["mount"]["quat"], float)
        self.bins = [(b["name"], np.asarray(b["centre"], float), np.asarray(b["half"], float)) for b in dc["bins"]]
        # each bin's floor height (door frame); older constants without floor_z: the box starts 10 mm below the floor
        self.bin_floor = np.array([float(b.get("floor_z", b["centre"][2] - b["half"][2] + 0.010)) for b in dc["bins"]])
        ab = np.asarray(obj[self.milk].get("aabb", [[0, 0, 0], [0, 0, 0]]), float)
        self.milk_corners = np.array([[x, y, z] for x in ab[:, 0] for y in ab[:, 1] for z in ab[:, 2]])
        self.table = C.get("table", {}).get("entity", "table")
        self.crispers = [e for k, v in obj.items() if v.get("fixture") == "drawer" for e in obj_ents(C, k)]


def obj_ents(C, name):
    """A fixture's entities: [its handle (the fixture's own entity), its moving part]."""
    v = C["objects"][name]
    return [v.get("entity", name), v["moving"]["entity"]]


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def door_rot(ctx):
    """World rotation of the door from closed (quaternion per frame), from the handle's logged pose (CHOICE 1)."""
    def build():
        s = sc(ctx)
        q = pose(ctx, s.door)[1]
        return S.qmul(q, S.qconj(np.broadcast_to(s.h0q, q.shape)))
    return ctx.memo("door_rot", build)


def door_ang(ctx):
    s = sc(ctx)
    return ctx.memo("door_ang", lambda: hinge_angle(door_rot(ctx), np.array([1.0, 0, 0, 0]), s.ax))


def in_bin(ctx):
    """(T,) the carton's base centre inside a door bin (door body frame), and which bin (index or -1)."""
    def build():
        s = sc(ctx)
        p = pose(ctx, s.milk)[0]
        R = door_rot(ctx)
        loc = S.qinvrot(np.broadcast_to(s.mq, R.shape), S.qinvrot(R, p - s.pivot))
        which = np.full(ctx.T, -1)
        for k, (_, c, h) in enumerate(s.bins):
            ok = np.all(np.abs(loc - c) <= h, axis=-1)
            which = np.where(ok & (which < 0), k, which)
        return which >= 0, which
    return ctx.memo("in_bin", build)


def on_bin_floor(ctx):
    """(T,) Task v5: the carton stands ON the shelf of the bin its base centre is in: the lowest point of its
    box (door frame) is <= BIN_FLOOR_M above that bin's floor. A carton perched on the bin's lip or an end wall (base
    80 mm up, still inside the bin's box) is not on the shelf."""
    def build():
        s = sc(ctx)
        p, q = pose(ctx, s.milk)
        R = door_rot(ctx)
        mq = np.broadcast_to(s.mq, R.shape)
        low = np.full(ctx.T, np.inf)
        for c in s.milk_corners:
            w = p + S.qrot(q, np.broadcast_to(c, p.shape))
            low = np.minimum(low, S.qinvrot(mq, S.qinvrot(R, w - s.pivot))[:, 2])
        ok, which = in_bin(ctx)
        return ok & (low <= s.bin_floor[np.maximum(which, 0)] + BIN_FLOOR_M)
    return ctx.memo("on_bin_floor", build)


def door_touch(ctx):
    s = sc(ctx)
    return ctx.ct.c(HY.body_entities(ctx.log), s.e_door)


def milk_ents(ctx):
    return [sc(ctx).milk]


def held(ctx):
    s = sc(ctx)
    return ctx.memo("held", lambda: K.grasped_by(ctx, "R", s.milk).holds | K.grasped_by(ctx, "L", s.milk).holds)


def upright(ctx):
    return S.tilt(pose(ctx, sc(ctx).milk)[1]) <= UPRIGHT_DEG * DEG


def body_on_milk(ctx):
    return ctx.ct.c(HY.body_entities(ctx.log), milk_ents(ctx))


# ---- events -------------------------------------------------------------------------------------------------------
def e1(ctx):
    th = door_ang(ctx)
    f = B.first_true(th >= MOVED_DEG * DEG)
    if f is None:
        return None
    if not door_touch(ctx)[max(0, f - 6):f + 1].any():
        return None
    return B.first_true(th >= OPEN_DEG * DEG, f)


def e2(ctx):
    return B.first_held(held(ctx), ctx.hz, HOLD_S)


def carried(ctx):
    """(T,) the carton supported by the body alone: a body contact and no contact with anything else (CHOICE 7: the
    carry needs the body, not a particular grasp; the grasp is C1's manner)."""
    def build():
        s = sc(ctx)
        others = [e for e in ctx.ct.names if e not in set(HY.body_entities(ctx.log)) and e != s.milk]
        return body_on_milk(ctx) & ~oc(ctx, milk_ents(ctx), others)
    return ctx.memo("carried", build)


def e3(ctx):
    s = sc(ctx)
    pm, pt = pose(ctx, s.milk)[0], pose(ctx, s.tote)[0]
    ok = (pm[:, 2] >= pt[:, 2] + s.tote_rim + OUT_CLEAR_M) & carried(ctx)
    return B.first_true(ok)


def in_place_mask(ctx):
    s = sc(ctx)
    return on_bin_floor(ctx) & upright(ctx) & oc(ctx, milk_ents(ctx), s.e_door)


def e4(ctx):
    return B.first_held(in_place_mask(ctx), ctx.hz, IN_STILL_S, ctx.event("E3"))


def placed_by_body(ctx, f):
    """CHOICE 5 (as produce_to_crisper): the released rest starting at f counts only if the body touched the carton
    without a break from when its base entered the bin until its last touch before f, and let go <= PLACE_DROP_M above
    where it rests. Returns (ok, why)."""
    s = sc(ctx)
    ib = in_bin(ctx)[0]
    a = f
    while a > 0 and ib[a - 1]:
        a -= 1
    bo = body_on_milk(ctx)
    r = None if not bo[:f].any() else int(np.flatnonzero(bo[:f])[-1])
    if r is None or r < a:
        return False, "the body was not touching the carton when it entered the bin (tossed or untouched)"
    if not bo[a:r + 1].all():
        return False, "the body let go of the carton before it was in the bin"
    z = pose(ctx, s.milk)[0][:, 2]
    if z[r] - z[f] > PLACE_DROP_M:
        return False, f"let go {100 * (z[r] - z[f]):.0f} cm above the bin floor (limit {100 * PLACE_DROP_M:.0f} cm)"
    return True, ""


def e5(ctx):
    m = ~body_on_milk(ctx) & in_place_mask(ctx)
    k = B.after(ctx.event("E4"))
    while k is not None and k < ctx.T:
        f = B.first_held(m, ctx.hz, HOLD_S, k)
        if f is None or placed_by_body(ctx, f)[0]:
            return f
        k = f + 1
        while k < ctx.T and m[k]:
            k += 1
    return None


def e6(ctx):
    ok = (door_ang(ctx) <= CLOSED_DEG * DEG) & on_bin_floor(ctx) & upright(ctx)
    return B.first_held(ok, ctx.hz, CLOSED_S, B.after(ctx.event("E5")))


def e7(ctx):
    e6_ = ctx.event("E6")
    return None if e6_ is None else home_frame(ctx, e6_ + 1)


EVENTS = [
    Event("E1", "Door opened", e1, "the door (from its handle's pose) reaches 25 deg; the body touched the door when it "
                                  "left its gasket (2 deg)"),
    Event("E2", "Carton grasped", e2, "a hand holds the carton (thumb opposing >= 2 long fingers) for >= 0.2 s"),
    Event("E3", "Carton out of the bag", e3, "after E2: the carton's base 5 mm above the tote's rim, not touching it, "
                                            "held"),
    Event("E4", "Carton in a door bin", e4, "after E3: base centre inside a door bin (door frame), the base <= 5 mm "
                                           "above the bin's floor, tilt <= 15 deg, resting on the door, for 0.3 s"),
    Event("E5", "Carton released", e5, "after E4: no body contact with the carton for 0.2 s, still in the bin, upright"),
    Event("E6", "Door closed", e6, "after E5: the door within 1 deg of closed for 0.3 s, the carton still in its bin"),
    Event("E7", "Arm hangs again", e7, "after E6: R wrist within 10 cm / 45 deg of its start, still"),
]


# ---- items --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    return ev_order(ctx, [("E2", "<", "E3"), ("E1", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                          ("E5", "<", "E6"), ("E6", "<", "E7")])


def check_m3(ctx):
    e6_ = ctx.event("E6")
    on = onset_frame(ctx)
    if e6_ is None or on is None:
        return ItemResult(0.0, {"E6": e6_}, "Not timed: the door was never closed on the stored carton (E6 not detected)."
                          if e6_ is None else "No movement onset of the right hand detected.")
    dur = float(ctx.t[e6_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the door closed on the carton (E6): {dur:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    first = [f for f in (ctx.event("E1"), ctx.event("E2")) if f is not None]
    on = onset_frame(ctx)
    if not first or on is None or min(first) <= on:
        return ItemResult(0.0, {}, "No first reach detected (onset, E1 / E2).")
    f1 = min(first)
    f_touch = B.first_true(ctx.ct.c(RH.links, sc(ctx).e_door + milk_ents(ctx)), on)
    end = f_touch if f_touch is not None and f_touch < f1 else f1
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:end + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho},
                      f"First reach (to the door or the carton): path / straight line {rho:.2f} (full credit <= 1.6, "
                      f"0 at 2.5).")


def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (carton released in the bin) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, s.e_door + [s.fridge, s.table, s.milk, s.tote, "floor"] + s.crispers, ctx.event("E2"))


def check_c1(ctx):
    s = sc(ctx)
    a = ctx.event("E2") is not None
    sl = ctx.window("E3", "E4")
    if sl is None:
        return ItemResult(2 * a / 7, {"grip_at_E2": a}, ("Carton grasped (E2) " if a else "No grasp of the carton; ") +
                          "but never carried out of the bag into a bin (E3 / E4 missing).")
    miss = 1.0 - float(held(ctx)[sl].mean())
    b = B.ramp(miss, 0.05, 0.50)
    return ItemResult((2 * a + 5 * b) / 7, {"miss_frac": miss},
                      f"Power grasp (thumb opposing >= 2 fingers) held at E2; it fails on {miss:.0%} of the carry "
                      f"[E3, E4] (full credit <= 5 %, 0 at 50 %).")


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (carton out of the bag) not detected"


def check_c2(ctx):
    s = sc(ctx)
    best = None
    for side in ("R", "L"):
        g = K.grip_load(ctx, side, s.milk, s.milk_mass)
        if g["ratio"] is not None and (best is None or g["n_frames"] > best["n_frames"]):
            best = dict(g, side=side)
    if best is None:
        return ItemResult(0.0, {}, "The carton was never held up by one hand alone: grip / load not measured.")
    sc_ = K.band(best["ratio"], *GRIP_BAND)
    return ItemResult(sc_, best, f"Grip / load {best['ratio']:.1f} ({best['side']} hand; summed hand normal force / "
                                 f"m|a - g|; full credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 below {GRIP_BAND[0]} or above "
                                 f"{GRIP_BAND[3]}: crushing).")


def opening_window(ctx):
    th = door_ang(ctx)
    f1 = B.first_true(th >= 1 * DEG)
    e1_ = ctx.event("E1")
    if f1 is None or e1_ is None:
        return None
    return slice(max(0, f1 - 6), e1_ + 1)


def check_c3(ctx):
    s = sc(ctx)
    w = opening_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "The door was not opened by the person (E1 not detected).")
    hands = HANDS
    on_handle = float(ctx.ct.c(hands, s.e_door[0])[w].mean())
    on_door = float(ctx.ct.c(hands, s.e_door)[w].mean())
    sc_ = 1.0 if on_handle >= 0.5 else (0.5 if on_door >= 0.5 else 0.0)
    return ItemResult(sc_, {"handle_frac": on_handle, "door_frac": on_door},
                      f"While the door opened, a hand was on its handle {on_handle:.0%} and on the door {on_door:.0%} of "
                      f"frames (full credit: pulled by the handle >= 50 %).")


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (door opened) not detected"


def check_c4(ctx):
    """CHOICE 6: the peak NET body force on the door (leaf + handle; 0.1 s running mean): a squeeze of the handle
    cancels, a pull or a push does not."""
    s = sc(ctx)
    pk, t = peak_net(ctx, s.e_door)
    return ItemResult(B.ramp(pk, DOOR_F_FULL, DOOR_F_ZERO), {"peak_N": pk, "t": t},
                      f"Peak net body force on the door: {pk:.0f} N (the gasket needs ~40 N at the handle; full credit "
                      f"<= {DOOR_F_FULL:.0f} N, 0 at {DOOR_F_ZERO:.0f} N; squeezing the handle does not count).")


def check_c5(ctx):
    s = sc(ctx)
    allowed = {l: set(s.e_door) | {s.milk, s.tote} for l in HANDS}
    v = violations(ctx, allowed)
    # hands may rest on the counter TOP (normal up): remove those frames
    T_v = float(v["mask"].sum()) / ctx.hz
    kinds = {k: x for k, x in v["kinds"].items()}
    top_only = [k for k in kinds if k.endswith(f"-{s.table}") and k.split("-")[0] in HANDS]
    if top_only:
        mask = v["mask"].copy()
        ct = ctx.ct
        for k in top_only:
            link = k.split("-")[0]
            idx = ct.records(link, s.table)
            idx = idx[ct.force_[idx] > 0.5]
            n = ct.outward_normal(idx, s.table)
            bad = np.unique(ct.frame[idx[n[:, 2] < np.cos(45 * DEG)]])
            good = np.setdiff1d(np.unique(ct.frame[idx]), bad)
            mask[good] = False
            kinds[k] = len(bad) / ctx.hz
        T_v = float(mask.sum()) / ctx.hz
    top = sorted(((k, x) for k, x in kinds.items() if x > 0), key=lambda kv: -kv[1])[:4]
    return ItemResult(B.ramp(T_v, 0.1, 1.5), {"T_v_s": T_v, "kinds": dict(top)},
                      f"Contacts outside the allowed set (hands on the carton, tote, fridge door and counter top; feet on "
                      f"the floor) for {T_v:.2f} s" + (": " + ", ".join(f"{k} {x:.2f} s" for k, x in top) if top else "")
                      + " (full credit <= 0.1 s, 0 at 1.5 s).")


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (carton grasped) not detected"


def check_c6(ctx):
    s = sc(ctx)
    pk, t = peak_force(ctx, HY.body_entities(ctx.log), [s.table, s.fridge])
    return ItemResult(B.ramp(pk, SUPPORT_F_FULL, SUPPORT_F_ZERO), {"peak_N": pk, "t": t},
                      f"Peak body force on the counter and the refrigerator cabinet: {pk:.0f} N (full credit <= "
                      f"{SUPPORT_F_FULL:.0f} N: a hand resting there; 0 at {SUPPORT_F_ZERO:.0f} N: leaning on it).")


def check_x1(ctx):
    f = ctx.event("E3")
    return ItemResult(float(f is not None), {"E3": f}, f"The carton was taken out of the bag in a grasp at {ctx.fmt_t(f)}."
                      if f is not None else "The carton was never lifted out of the bag in a grasp (E3 not detected).")


def check_x2(ctx):
    f = ctx.event("E5")
    if f is None:
        return ItemResult(0.0, {}, "The carton was never put upright in a door bin and let go (E5 not detected).")
    k = int(in_bin(ctx)[1][f])
    return ItemResult(1.0, {"bin": k}, f"Placed upright in door bin {k} and let go at {ctx.fmt_t(f)}.")


def end_in_bin(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    st = stance(ctx)
    n = max(1, int(round(IN_STILL_S * ctx.hz)))
    checks = {"in a door bin": bool(in_bin(ctx)[0][f]),
              "standing on the bin's floor (last 0.3 s)": bool(on_bin_floor(ctx)[-n:].all()),
              "upright": bool(upright(ctx)[f]),
              "resting on the door": bool(oc(ctx, milk_ents(ctx), s.e_door)[f]),
              "untouched": not bool(body_on_milk(ctx)[f]),
              "stance kept": not st["any_lost"]}
    return checks


def check_x3(ctx):
    if ctx.event("E5") is None:
        return ItemResult(0.0, {}, "The carton was never placed in a door bin by the person and let go (E5 not "
                          "detected): the end state does not count.")
    c = end_in_bin(ctx)
    ok = all(c.values())
    fails = [k for k, v in c.items() if not v]
    return ItemResult(float(ok), {"checks": c}, "At the end the milk stands upright on a door shelf, untouched."
                      if ok else "End state fails: " + ", ".join(fails) + ".")


def check_x4(ctx):
    a = float(np.degrees(door_ang(ctx)[-1]))
    ok = a <= CLOSED_DEG
    return ItemResult(float(ok), {"door_end_deg": a}, f"At the end the door is {a:.1f} deg open (closed: <= "
                                                      f"{CLOSED_DEG:.0f} deg).")


def check_x5(ctx):
    s = sc(ctx)
    floor = bool(oc(ctx, milk_ents(ctx), "floor").any())
    tilt = float(np.degrees(S.tilt(pose(ctx, s.tote)[1]).max()))
    on_counter = bool(oc(ctx, s.tote, s.table)[-1])
    a = 0.5 * (not floor)
    b = 0.5 * (tilt <= TOTE_TILT and on_counter)
    return ItemResult(a + b, {"milk_on_floor": floor, "tote_max_tilt_deg": tilt, "tote_on_counter": on_counter},
                      ("The carton never touched the floor" if not floor else "The carton fell to the floor") +
                      f"; the tote tilted at most {tilt:.0f} deg and " + ("stays on the counter." if on_counter else
                                                                          "is not on the counter at the end."))


def check_x6(ctx):
    s = sc(ctx)
    e3_, e4_ = ctx.event("E3"), ctx.event("E4")
    end = e4_ if e4_ is not None else ctx.T - 1
    others = [e for e in ctx.ct.names if e not in set(HY.body_entities(ctx.log)) and e != s.milk]
    fr = K.carry_touch_frac(ctx, s.milk, e3_, end, supports=others)      # drops the set-down's own touchdown run
    tb = 0.0 if fr is None else float(fr) * max(0, end - e3_ - 1) / ctx.hz
    return ItemResult(B.ramp(tb, BUMP_FULL, BUMP_ZERO), {"bump_s": tb},
                      f"During the carry the carton touched something other than the hand for {tb:.2f} s (full credit "
                      f"<= {BUMP_FULL} s, 0 at {BUMP_ZERO} s).")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in a workable order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to the door handle or the carton", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e5, gate_label="E5"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hand", "The carton is held in a power grasp (thumb opposite the fingers)", 7, check_c1),
    Item("C2", "contact", "Hand", "The carton is held with a person-like grip force", 5, check_c2, gate=gate_e3,
         gate_label="E3"),
    Item("C3", "contact", "Hand", "The door is pulled open by its handle", 5, check_c3),
    Item("C4", "contact", "Body", "The door is worked with a person-like force", 4, check_c4, gate=gate_e1,
         gate_label="E1"),
    Item("C5", "contact", "All links", "Only the hands touch things (carton, bag, door, counter top)", 5, check_c5,
         multiplier="progress"),
    Item("C6", "contact", "Body", "No leaning on the counter or the refrigerator", 4, check_c6, gate=gate_e3,
         gate_label="E3"),
    Item("X1", "manipulation", "Carton", "The milk is taken out of the bag", 6, check_x1),
    Item("X2", "manipulation", "Carton", "The carton is placed upright on a door shelf and let go", 8, check_x2),
    Item("X3", "manipulation", "Carton", "Milk upright on a fridge door shelf at the end", 12, check_x3),
    Item("X4", "manipulation", "Door", "Fridge door closed at the end", 10, check_x4, gate=K.gate_all(gate_e1, gate_e5),
         gate_label="E1 + E5"),
    Item("X5", "manipulation", "Scene", "Nothing dropped or knocked over", 5, check_x5, gate=gate_e3, gate_label="E3"),
    Item("X6", "manipulation", "Carton", "The carton is carried without bumping into things", 4, check_x6,
         gate=gate_e3, gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="milk_to_fridge", title="Put a milk carton in the fridge", items=list(ITEMS), events=list(EVENTS))
