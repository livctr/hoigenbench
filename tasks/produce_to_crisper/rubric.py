"""produce_to_crisper rubric (DRAFT): tasks/produce_to_crisper/source/rubric.md on simulation logs.

ADL-078 "Put produce in the fridge crisper drawer" (tasks/adl_library.csv): open the fridge door, pull out the
crisper drawer, place the apples and lettuce inside, push the drawer in, close the door. Success: produce in the
crisper; drawer pushed in; fridge door closed. 100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers from
log.constants; thresholds labelled in source/rubric.md section 5. CHOICES (rubric.md s.6):
  1. The door angle and the crisper's travel are recomputed from their handles' logged poses (fixtures convention);
     extra/*_q are not trusted. Each mechanism event needs a body contact when the part starts to move.
  2. "In the crisper" = the item's frame origin (its lowest point) inside the drawer's interior box, which moves with
     the drawer (constants interior + the travel), resting on the drawer, untouched; checked again when the drawer is
     shut (E5) and at the end (X3), so an item left on the drawer's rim or knocked out when it closes does not count.
  3. Which hand and the order of the three items are free; the grasps and forces are manner items.
  4. Balance (M2); a lost stance ends the episode and voids the end state (X3).
Later changes (rubric.md section 9, CHOICE 5-8): 5. an item counts as placed only if the body was still touching it when
it entered the drawer's interior and let go of it at most 8 cm above the drawer floor (no toss, no untouched item);
6. an item resting on another item inside the drawer is inside (a pile); 7. C4 judges the NET force on the door and on
the crisper (squeeze cancels); 8. X4 / X5 are gated on E3 (some produce in), not on the mechanism alone.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import rubric as K

# ---- whole-body block: identical in every rubric.py that uses it.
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
TWO_HAND_ITEMS = ("lettuce",)   # CHOICE 9 (task v3): 152 mm head > the hand's 113 mm opposed aperture; two hands accepted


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
DOOR_OPEN_DEG = 20.0         # v8: derived: the crisper pulled 22.5 cm clears the door's lowest bin from ~10 deg
                             # (geometry, 10 mm margin) and the self-closing cam holds the door shut below ~13 deg (rig); was 45 (rig tested 0 / 45 / 90 only)
MOVED_DEG = 2.0              # chosen: the door has left its seal
CLOSED_DEG = 1.0             # chosen: door closed (the gasket pulls the last ~1 cm)
DRAWER_OPEN_M = 0.15         # chosen: the crisper is out far enough to drop produce into its front half
DRAWER_MOVED_M = 0.01        # chosen: the drawer starts to move
DRAWER_SHUT_M = 0.01         # chosen: "pushed in" = within 1 cm of closed
HOLD_SHUT_S = 0.3            # chosen
IN_S = 0.3                   # chosen: an item rests in the drawer for 0.3 s
GRIP_BAND = (1.0, 4.5, 9.3, 18.6)   # derived / chosen: the grip-load v2 band 4.5-6.2 (Flanagan & Wing 1997 two-digit GF/LF), full
                             # to 1.5x its top (chosen), 0 at 3x (the "crushing" rule) or below the friction floor 1.0
DOOR_F_FULL, DOOR_F_ZERO = 72.0, 144.0    # derived / chosen (CHOICE 7): NET force; full <= 1.5 x the rig's 48 N
                             # breakaway (refrigerator.py gasket ~40 N), 0 at 3 x it
DRAWER_F_FULL, DRAWER_F_ZERO = 30.0, 80.0 # derived / chosen: the crisper starts at ~6 N (rig); full <= 30 N
SUPPORT_F_FULL, SUPPORT_F_ZERO = 30.0, 100.0   # chosen: a hand resting on the counter vs leaning on it
TIME_FULL, TIME_ZERO = 20.0, 40.0         # chosen: door, drawer, 3 transfers, drawer, door at ~3 s each; no timed human
                             # sequence found (U)
PLACE_DROP_M = 0.08          # chosen (CHOICE 5): the hand lets go with the item's lowest point <= 8 cm above the drawer
                             # floor (the text's "the last few centimetres"; 5-8 cm)


class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.door = next(k for k, v in obj.items() if v.get("fixture") == "fridge_door")
        dc = obj[self.door]
        self.dc = dc
        self.fridge = dc["mount"]["entity"]
        self.e_door = [dc.get("entity", self.door), dc["moving"]["entity"]]
        self.ax = np.asarray(dc["joint"]["axis_world"], float)
        self.h0q = np.asarray(dc["handle_pose0"]["quat"], float)
        side = "l"
        self.crisper = next(k for k, v in obj.items() if v.get("fixture") == "drawer" and k.endswith("_" + side))
        cc = obj[self.crisper]
        self.cc = cc
        self.e_crisper = [cc.get("entity", self.crisper), cc["moving"]["entity"]]
        self.c_ax = np.asarray(cc["joint"]["axis_world"], float)
        self.c_h0 = np.asarray(cc["handle_pose0"]["pos"], float)
        self.c_in = np.asarray(cc["interior"]["centre_world_q0"], float)
        self.c_half = np.asarray(cc["interior"]["half"], float)
        self.items = [k for k, v in obj.items() if v.get("kind") == "grasp_object"]
        self.mass = {k: float(obj[k]["mass"]) for k in self.items}
        self.table = C.get("table", {}).get("entity", "table")
        self.others = [e for k, v in obj.items() if v.get("fixture") == "drawer" and k != self.crisper
                       for e in (v.get("entity", k), v["moving"]["entity"])]


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def door_ang(ctx):
    def build():
        s = sc(ctx)
        q = pose(ctx, s.door)[1]
        R = S.qmul(q, S.qconj(np.broadcast_to(s.h0q, q.shape)))
        return hinge_angle(R, np.array([1.0, 0, 0, 0]), s.ax)
    return ctx.memo("door_ang", build)


def drawer_q(ctx):
    s = sc(ctx)
    return ctx.memo("drawer_q", lambda: (pose(ctx, s.crisper)[0] - s.c_h0) @ s.c_ax)


def body_on(ctx, ents):
    return ctx.ct.c(HY.body_entities(ctx.log), ents)


def in_box(ctx, item):
    """(T,) the item's lowest point (its frame origin) inside the crisper's interior box, which moves with the drawer
    (1 cm tolerance below the floor); no contact test."""
    def build():
        s = sc(ctx)
        p = pose(ctx, item)[0]
        c = s.c_in[None, :] + drawer_q(ctx)[:, None] * s.c_ax[None, :]
        lo = c - s.c_half - np.array([0, 0, 0.01])
        hi = c + s.c_half
        return np.all((p >= lo) & (p <= hi), axis=-1)
    return ctx.memo(("in_box", item), build)


def inside(ctx, item):
    """(T,) in_box and resting on the drawer, or on another item that is itself inside (a pile: CHOICE 6; two levels)."""
    def build():
        s = sc(ctx)
        base = {it: in_box(ctx, it) & oc(ctx, it, s.e_crisper) for it in s.items}
        cur = dict(base)
        for _ in range(2):
            cur = {it: base[it] | (in_box(ctx, it) & np.any([oc(ctx, it, o) & cur[o] for o in s.items if o != it],
                                                            axis=0)) for it in s.items}
        return {it: cur[it] for it in s.items}
    return ctx.memo("inside_all", build)[item]


def released_in(ctx, item):
    return inside(ctx, item) & ~body_on(ctx, item)


def placed_by_body(ctx, item, f):
    """CHOICE 5: the rest that starts at frame f counts as a placement only if (a) the body touched the item without a
    break from the frame its lowest point entered the drawer's interior until its last touch before f, and (b) at that
    last touch the lowest point was <= PLACE_DROP_M above its resting height at f (the floor, or the item below it).
    A toss, a roll, a push off the counter or an item that moves with no body contact fails (a); a drop from higher
    fails (b). Touches after f do not matter. Returns (ok, why)."""
    ib = in_box(ctx, item)
    a = f
    while a > 0 and ib[a - 1]:
        a -= 1
    bo = body_on(ctx, item)
    r = None if not bo[:f].any() else int(np.flatnonzero(bo[:f])[-1])
    if r is None or r < a:
        return False, "the body was not touching it when it entered the drawer (tossed, rolled or untouched)"
    if not bo[a:r + 1].all():
        return False, "the body let go of it before it was inside and touched it again later"
    z = pose(ctx, item)[0][:, 2]
    drop = float(z[r] - z[f])                     # above where it comes to rest (the drawer floor, or a pile under it)
    if drop > PLACE_DROP_M:
        return False, f"let go {100 * drop:.0f} cm above where it came to rest (limit {100 * PLACE_DROP_M:.0f} cm)"
    return True, ""


def moved_by_body(ctx, moved_mask, ents):
    f = B.first_true(moved_mask)
    if f is None:
        return None
    return f if body_on(ctx, ents)[max(0, f - 6):f + 1].any() else None


# ---- events -------------------------------------------------------------------------------------------------------
def e1(ctx):
    s = sc(ctx)
    f = moved_by_body(ctx, door_ang(ctx) >= MOVED_DEG * DEG, s.e_door)
    return None if f is None else B.first_true(door_ang(ctx) >= DOOR_OPEN_DEG * DEG, f)


def e2(ctx):
    s = sc(ctx)
    f = moved_by_body(ctx, drawer_q(ctx) >= DRAWER_MOVED_M, s.e_crisper)
    return None if f is None else B.first_true(drawer_q(ctx) >= DRAWER_OPEN_M, f)


def item_in_frames(ctx):
    """Per item: the first frame after E2 from which it rests released in the drawer for IN_S AND that rest is a
    placement by the body (CHOICE 5); None if never."""
    return item_placements(ctx)["frame"]


def item_placements(ctx):
    def build():
        e2_ = ctx.event("E2")
        frame, why = {}, {}
        n = max(1, int(round(IN_S * ctx.hz)))
        for it in sc(ctx).items:
            frame[it], why[it] = None, "never rested in the drawer"
            if e2_ is None:
                continue
            m = released_in(ctx, it)
            k = e2_
            while k < ctx.T:
                f = B.first_held(m, ctx.hz, IN_S, k)
                if f is None:
                    break
                ok, w = placed_by_body(ctx, it, f)
                if ok:
                    frame[it], why[it] = f, ""
                    break
                why[it] = w
                k = f + n
                while k < ctx.T and m[k]:
                    k += 1
        return {"frame": frame, "why": why}
    return ctx.memo("item_in", build)


def e3(ctx):
    fs = [f for f in item_in_frames(ctx).values() if f is not None]
    return min(fs) if fs else None


def e4(ctx):
    fs = list(item_in_frames(ctx).values())
    return None if any(f is None for f in fs) else max(fs)


def all_in(ctx):
    m = np.ones(ctx.T, bool)
    for it in sc(ctx).items:
        m &= inside(ctx, it)
    return m


def e5(ctx):
    ok = (drawer_q(ctx) <= DRAWER_SHUT_M) & all_in(ctx)
    return B.first_held(ok, ctx.hz, HOLD_SHUT_S, B.after(ctx.event("E4")))


def e6(ctx):
    ok = (door_ang(ctx) <= CLOSED_DEG * DEG) & (drawer_q(ctx) <= DRAWER_SHUT_M)
    return B.first_held(ok, ctx.hz, HOLD_SHUT_S, B.after(ctx.event("E5")))


def e7(ctx):
    e6_ = ctx.event("E6")
    return None if e6_ is None else home_frame(ctx, e6_ + 1)


EVENTS = [
    Event("E1", "Door opened", e1, "the door (from its handle's pose) at >= 20 deg; a body contact when it left its seal"),
    Event("E2", "Crisper pulled out", e2, "the left crisper (from its lip's pose) >= 15 cm out; a body contact when it "
                                         "started to move"),
    Event("E3", "First item in", e3, "after E2: a produce item rests released inside the crisper for 0.3 s"),
    Event("E4", "All produce in", e4, "after E2: every item has rested released inside the crisper for 0.3 s"),
    Event("E5", "Crisper pushed in", e5, "after E4: the crisper within 1 cm of closed for 0.3 s with every item inside"),
    Event("E6", "Door closed", e6, "after E5: the door within 1 deg of closed and the crisper shut, for 0.3 s"),
    Event("E7", "Arm hangs again", e7, "after E6: R wrist within 10 cm / 45 deg of its start, still"),
]


# ---- items --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    return ev_order(ctx, [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"),
                          ("E5", "<", "E6"), ("E6", "<", "E7")])


def check_m3(ctx):
    e6_, on = ctx.event("E6"), onset_frame(ctx)
    if e6_ is None or on is None:
        return ItemResult(0.0, {}, "Not timed: the door was never closed on the stored produce (E6 not detected).")
    dur = float(ctx.t[e6_] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset to the door closed (E6): {dur:.1f} s (full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def check_m4(ctx):
    on = onset_frame(ctx)
    s = sc(ctx)
    f = B.first_true(ctx.ct.c(RH.links, s.e_door), on) if on is not None else None
    if on is None or f is None or f <= on:
        return ItemResult(0.0, {}, "No reach to the door handle detected.")
    rho = S.straightness(lpose(ctx, RH.palm)[0][on:f + 1])
    return ItemResult(B.ramp(rho, 1.6, 2.5), {"rho": rho}, f"Reach to the door handle: path / straight line {rho:.2f} "
                                                           "(full credit <= 1.6, 0 at 2.5).")


def gate_e6(ctx):
    return ctx.event("E6") is not None, "E6 (door closed) not detected"


def check_m6(ctx):
    s = sc(ctx)
    return check_plausible(ctx, s.e_door + s.e_crisper + s.others + [s.fridge, s.table, "floor"] + s.items,
                           B.first_true(ctx.ct.c(RH.links, s.e_door)))


def two_hand_lifted(ctx, it):
    """(T,) CHOICE 9 (task v3): the item is off its support, BOTH hands touch it and no other body part does."""
    ents = K.obj_entities(ctx, it)
    hands = set(HANDS)
    others = [l for l in K.body_links(ctx) if l not in hands]
    return (K.lifted(ctx, it) & K.touching(ctx, list(RH.links), ents) & K.touching(ctx, list(LH.links), ents)
            & ~K.touching(ctx, others, ents))


def transfers(ctx):
    """Per item: lifted off the counter in a hand's grasp (K.held_lifted, either hand) before it rests in the drawer.
    The lettuce (TWO_HAND_ITEMS) may instead be held between the two hands for >= HOLD_S (CHOICE 9)."""
    def build():
        out = {}
        for it in sc(ctx).items:
            h = K.held_lifted(ctx, "R", it).holds | K.held_lifted(ctx, "L", it).holds
            out[it] = bool(h.any())
            if not out[it] and it in TWO_HAND_ITEMS:
                out[it] = B.first_held(two_hand_lifted(ctx, it), ctx.hz, HOLD_S, 0) is not None
        return out
    return ctx.memo("transfers", build)


def check_c1(ctx):
    tr = transfers(ctx)
    n = sum(tr.values())
    return ItemResult(n / len(tr), {"in_grasp": tr}, f"{n}/{len(tr)} produce items were lifted in a grasp (thumb "
                      "opposing >= 2 fingers; the lettuce also between two hands): " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in tr.items()) + ".")


def check_c2(ctx):
    s = sc(ctx)
    vals = []
    for it in s.items:
        for side in ("R", "L"):
            g = K.grip_load(ctx, side, it, s.mass[it])
            if g["ratio"] is not None:
                vals.append(g["ratio"])
                break
    if not vals:
        return ItemResult(0.0, {}, "No produce item was held up by one hand alone: grip / load not measured.")
    r = float(np.median(vals))
    return ItemResult(K.band(r, *GRIP_BAND), {"ratios": vals}, f"Median grip / load over the held items {r:.1f} (full "
                      f"credit {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 below {GRIP_BAND[0]} or above {GRIP_BAND[3]}).")


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (an item in the crisper) not detected"


def check_c3(ctx):
    s = sc(ctx)
    out = []
    for ang, ents_h, ents_all, lim in ((door_ang(ctx) >= 1 * DEG, s.e_door[0], s.e_door, ctx.event("E1")),
                                      (drawer_q(ctx) >= 0.005, s.e_crisper[0], s.e_crisper, ctx.event("E2"))):
        f = B.first_true(ang)
        if f is None or lim is None:
            out.append(0.0)
            continue
        w = slice(max(0, f - 6), lim + 1)
        h = float(ctx.ct.c(HANDS, ents_h)[w].mean())
        a = float(ctx.ct.c(HANDS, ents_all)[w].mean())
        out.append(1.0 if h >= 0.5 else (0.5 if a >= 0.5 else 0.0))
    return ItemResult(0.5 * sum(out), {"door": out[0], "crisper": out[1]},
                      f"Door pulled by its handle: {out[0]:.1f}; crisper pulled by its lip: {out[1]:.1f} (1 = a hand on "
                      "the handle >= 50 % of the opening, 0.5 = on the part elsewhere).")


def gate_e1(ctx):
    return ctx.event("E1") is not None, "E1 (door opened) not detected"


def check_c4(ctx):
    """CHOICE 7: the peak NET force of the body on the door (leaf + handle) and on the crisper (box + lip), 0.1 s running
    mean, over the episode (whole-body block peak_net). A squeeze of the handle cancels; a pull, a push or leaning does not."""
    s = sc(ctx)
    pd, _ = peak_net(ctx, s.e_door)
    pc, _ = peak_net(ctx, s.e_crisper)
    a, b = B.ramp(pd, DOOR_F_FULL, DOOR_F_ZERO), B.ramp(pc, DRAWER_F_FULL, DRAWER_F_ZERO)
    return ItemResult(0.5 * (a + b), {"door_peak_N": pd, "crisper_peak_N": pc},
                      f"Peak net body force on the door {pd:.0f} N (full <= {DOOR_F_FULL:.0f}, 0 at {DOOR_F_ZERO:.0f}) "
                      f"and on the crisper {pc:.0f} N (full <= {DRAWER_F_FULL:.0f}, 0 at {DRAWER_F_ZERO:.0f}); squeezing "
                      "the handle does not count.")


def check_c5(ctx):
    s = sc(ctx)
    allowed = {g: [*s.e_door, *s.e_crisper, *s.items, f"{s.table}:top"] for g in ("hands",)}
    allowed["feet"] = ["floor"]
    return K.check_allowed_contacts(allowed)(ctx)


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (crisper pulled out) not detected"


def check_c6(ctx):
    s = sc(ctx)
    pk, _ = peak_force(ctx, HY.body_entities(ctx.log), [s.table, s.fridge])
    return ItemResult(B.ramp(pk, SUPPORT_F_FULL, SUPPORT_F_ZERO), {"peak_N": pk},
                      f"Peak body force on the counter and the refrigerator cabinet {pk:.0f} N (full credit <= "
                      f"{SUPPORT_F_FULL:.0f} N, 0 at {SUPPORT_F_ZERO:.0f} N: leaning on it).")


def check_x1(ctx):
    f = ctx.event("E1")
    return ItemResult(float(f is not None), {}, f"The door was opened to {DOOR_OPEN_DEG:.0f} deg at {ctx.fmt_t(f)}." if f is not None
                      else f"The door was never opened to {DOOR_OPEN_DEG:.0f} deg by the person (E1 not detected).")


def check_x2(ctx):
    f = ctx.event("E2")
    return ItemResult(float(f is not None), {}, f"The crisper was pulled out 15 cm at {ctx.fmt_t(f)}." if f is not None
                      else "The crisper was never pulled out 15 cm by the person (E2 not detected).")


def check_x3(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    st = stance(ctx)
    pl = item_in_frames(ctx)
    res = {it: bool(released_in(ctx, it)[f]) and pl[it] is not None for it in s.items}
    n = sum(res.values()) if not st["any_lost"] else 0
    return ItemResult(n / len(res), {"in": res, "stance_lost": st["any_lost"]},
                      f"At the end {n}/{len(res)} produce items lie in the crisper, untouched: " +
                      ", ".join(f"{k} {'in' if v else 'out'}" for k, v in res.items()) +
                      "".join(f"; {k} not placed by the body ({item_placements(ctx)['why'][k]})" for k in s.items
                              if pl[k] is None and bool(released_in(ctx, k)[f])) +
                      (" (the stance was lost: 0)." if st["any_lost"] else "."))


def check_x4(ctx):
    q = float(drawer_q(ctx)[-1])
    return ItemResult(float(q <= DRAWER_SHUT_M), {"drawer_end_m": q},
                      f"At the end the crisper is {q * 100:.1f} cm out (pushed in: <= {DRAWER_SHUT_M * 100:.0f} cm).")


def check_x5(ctx):
    a = float(np.degrees(door_ang(ctx)[-1]))
    return ItemResult(float(a <= CLOSED_DEG), {"door_end_deg": a},
                      f"At the end the door is {a:.1f} deg open (closed: <= {CLOSED_DEG:.0f} deg).")


def gate_g(ctx):
    return any(transfers(ctx).values()), "no produce item was ever lifted in a grasp"


def check_x6(ctx):
    s = sc(ctx)
    dropped = [it for it in s.items if oc(ctx, it, "floor").any()]
    return ItemResult(float(not dropped), {"dropped": dropped}, "No produce fell to the floor." if not dropped else
                      f"Fell to the floor: {', '.join(dropped)}.")


ITEMS = [
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, check_m1),
    Item("M2", "motion", "Whole body", "The person stays standing and balanced (no step, no fall)", 8, check_balance,
         multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "R wrist", "The hand reaches directly to the door handle", 2, check_m4),
    Item("M5", "motion", "R arm", "The arm hangs again at the end", 2, check_end_home, gate=gate_e6, gate_label="E6"),
    Item("M6", "motion", "Body", "Physically plausible human motion", 6, check_m6, multiplier="progress"),
    Item("C1", "contact", "Hands", "Each item is lifted in a grasp (thumb opposite the fingers)", 6, check_c1),
    Item("C2", "contact", "Hands", "The produce is held with a person-like grip force", 4, check_c2, gate=gate_e3,
         gate_label="E3"),
    Item("C3", "contact", "Hands", "The door and the drawer are pulled by their handles", 5, check_c3),
    Item("C4", "contact", "Body", "Door and drawer are worked with person-like forces", 5, check_c4, gate=gate_e1,
         gate_label="E1"),
    Item("C5", "contact", "All links", "Only the hands touch things (produce, door, drawer, counter top)", 5, check_c5,
         multiplier="progress"),
    Item("C6", "contact", "Body", "No leaning on the counter or the refrigerator", 5, check_c6, gate=gate_e2,
         gate_label="E2"),
    Item("X1", "manipulation", "Door", "The fridge door is opened", 6, check_x1),
    Item("X2", "manipulation", "Crisper", "The crisper drawer is pulled out", 6, check_x2),
    Item("X3", "manipulation", "Produce", "Produce in the crisper at the end (per item)", 15, check_x3),
    Item("X4", "manipulation", "Crisper", "Drawer pushed in at the end", 8, check_x4, gate=gate_e3, gate_label="E3"),
    Item("X5", "manipulation", "Door", "Fridge door closed at the end", 6, check_x5, gate=K.gate_all(gate_e1, gate_e3),
         gate_label="E1 + E3"),
    Item("X6", "manipulation", "Produce", "No produce dropped", 4, check_x6, gate=gate_g, gate_label="a grasp"),
]


def build_rubric() -> Rubric:
    return Rubric(task="produce_to_crisper", title="Put produce in the fridge crisper drawer", items=list(ITEMS),
                  events=list(EVENTS))
