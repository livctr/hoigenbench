"""shoes_on_rack rubric (DRAFT): tasks/shoes_on_rack/source/rubric.md implemented on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers (table, the shoes' aabb and toe axis, the rack's board
outline and height) are read from log.constants (hoigenbench/sim/objects/shoe.py); every threshold is labelled
calibrated / derived / chosen in source/rubric.md section 5. The carry analysis is set_place_setting's.
Judgment calls (# CHOICE) match rubric.md:
  1. Either hand may carry either shoe; order free. A shoe is "lifted" when one hand holds it (>= 2 of that hand's links
     touch it) and it touches nothing else for >= 0.2 s; "set down" when, after that, no body link touches it for
     >= 0.2 s while it rests still on a support.
  2. The rigid model has no left / right shoe: which shoe ends on which side is not scored.
  3. A shoe counts as placed only if it was carried: after its last carry it moved <= 3 cm along its support; a shoe let
     go > 3 cm above where it lands (dropped) earns half of its placement item.
  4. Manner items (the pickup grasp, gentle set-down, grip force, blended transport) are scored per shoe carried and
     never gate an outcome.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import LONG_FINGERS, SOMA

DEG = np.pi / 180
LH, RH = SOMA.hand("L"), SOMA.hand("R")
HANDS = (RH, LH)
PIECES = ("A", "B")          # the two shoes (A = the one starting on the right, B = the other)

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
OBJ_TOUCH_N = 0.01           # chosen (drink_water CHOICE 10): object-object / object-furniture contacts
UPRIGHT_TILT = 15 * DEG      # chosen: the sole within 15 deg of level
TOE_TOL = 20 * DEG           # chosen: heel-to-toe axis within 20 deg of straight away ("toes facing the wall")
OVERHANG_M = 0.02            # chosen: the footprint may overhang the board by 2 cm (toe or heel)
SIDE_DY = 0.04               # chosen: "side by side" = centres within 4 cm front-to-back ...
SIDE_DX_MIN, SIDE_DX_MAX = 0.09, 0.20   # chosen: ... and 9-20 cm apart sideways (a 92 mm-wide shoe: touching to a
                             # hand's width apart; shoe.py width at the ball)
SAME_WAY = 15 * DEG          # chosen: the two heel-to-toe axes within 15 deg
PUSH_M = 0.03                # chosen: a shoe moved > 3 cm along its support after its last carry was pushed (CHOICE 3)
DROP_M = 0.03                # chosen: a shoe let go > 3 cm above where it lands was dropped
DROP_FACTOR = 0.5            # chosen: a dropped shoe earns half of its placement item (CHOICE 3)
STOP_V, STOP_S = 0.02, 0.2   # chosen: a stop = the carrying wrist slower than 2 cm/s for >= 0.2 s ...
APPROACH_M = 0.03            # chosen: ... while the shoe is > 3 cm from where it is set down
IMPACT_FULL, IMPACT_ZERO = 0.25, 0.60   # chosen: shoe speed (m/s) at touchdown, full <= 0.25, 0 at 0.6
CRUSH_FULL, CRUSH_ZERO = 15.0, 35.0     # chosen: peak hand force (N) on a 0.32 kg shoe while carried
CARRY_TABLE_FRAC = 0.01      # chosen: a carried shoe touches a support on <= 1 % of its carry frames ...
CARRY_HELD_FRAC = 0.98       # chosen: ... and a hand touches it on >= 98 %
TIME_FULL, TIME_ZERO = 15.0, 30.0       # derived / chosen: two reach-grasp-carry-place cycles at <= 7.5 s each (the
                             # closest timed sequence, reach-grasp-transport-use-return of a glass, 6.84 +- 1.00 s:
                             # Alt Murphy et al. 2006, J NeuroEng Rehabil 3:18, Table 2, V); 0 at twice that (chosen)
HOME_M, HOME_ANG = 0.05, 30 * DEG       # chosen (as drink_water)
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1    # chosen (as drink_water M6)
PATH_FULL, PATH_ZERO = 1.6, 2.5         # chosen (as drink_water / tv_remote M6)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0    # placeholder (as drink_water CHOICE 7)
TABLE_TOP_NZ = np.cos(45 * DEG)         # chosen (as tv_remote): a contact normal within 45 deg of up = the table top


# ---- scene constants -----------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict, log):
        tab = C["table"]
        self.z_T = float(tab["z_top"])
        self.poly = np.asarray(tab["polygon"], dtype=np.float64)
        self.table = tab.get("entity", "table")
        self.chair = C.get("chair", {}).get("entity", "chair")
        self.floor = "floor"
        rk = next((v for k, v in C.items() if isinstance(v, dict) and "back_y" in v and "polygon" in v), None)
        if rk is None:
            raise KeyError("shoes_on_rack: no shoe rack in the constants")
        self.rack, self.rack_poly, self.rack_z = rk["entity"], np.asarray(rk["polygon"], float), float(rk["z_top"])
        shoes = sorted(k for k, v in C["objects"].items() if v.get("kind") in ("shoe", "boot"))
        if len(shoes) != 2:
            raise KeyError(f"shoes_on_rack: expected 2 shoes in the constants, found {shoes}")
        names = list(log.meta["object_names"])
        P = np.asarray(log.arrays["obj_pos"], np.float64)
        x0 = {k: float(P[0, names.index(k), 0]) for k in shoes}
        a, b = sorted(shoes, key=lambda k: -x0[k])            # A starts on the right
        self.name = {"A": a, "B": b}
        self.ent = {r: C["objects"][n].get("entity", n) for r, n in self.name.items()}
        self.lo = {r: np.asarray(C["objects"][n]["aabb"][0], float) for r, n in self.name.items()}
        self.hi = {r: np.asarray(C["objects"][n]["aabb"][1], float) for r, n in self.name.items()}
        self.toe = {r: np.asarray(C["objects"][n].get("toe_axis", [1, 0, 0]), float) for r, n in self.name.items()}
        self.supports = [self.table, self.chair, self.floor, self.rack] + [self.ent[r] for r in PIECES]


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C, ctx.log))


def pose(ctx, role):
    s = sc(ctx)
    return ctx.memo(("pose", role), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.obj_pose(s.name[role])))


def lpose(ctx, link):
    return ctx.memo(("lpose", link), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.link_pose(link)))


def oc(ctx, a, b):
    return ctx.ct.c(a, b, threshold=OBJ_TOUCH_N)


def body(ctx) -> list[str]:
    return ctx.memo("body", lambda: HY.body_entities(ctx.log))


def others(ctx, role) -> list[str]:
    s = sc(ctx)
    return [e for e in s.supports if e != s.ent[role]]


def supported(ctx, role):
    """The shoe touches a non-body entity (table, chair, floor, the rack or the other shoe)."""
    s = sc(ctx)
    return ctx.memo(("supported", role), lambda: oc(ctx, s.ent[role], others(ctx, role)))


def body_touch(ctx, role):
    s = sc(ctx)
    return ctx.memo(("body_touch", role), lambda: ctx.ct.c(body(ctx), s.ent[role]))


def n_links(ctx, hand, role):
    s = sc(ctx)
    return ctx.memo(("nlinks", hand.side, role), lambda: ctx.ct.c_each(hand.links, s.ent[role]).sum(axis=1))


def held_by(ctx, role):
    """(T,) int: 0 none, 1 right hand, 2 left hand (the hand with more links on the piece, >= 2 links)."""
    def build():
        nr, nl = n_links(ctx, RH, role), n_links(ctx, LH, role)
        out = np.zeros(ctx.T, int)
        out[(nr >= 2) & (nr >= nl)] = 1
        out[(nl >= 2) & (nl > nr)] = 2
        return out
    return ctx.memo(("held_by", role), build)


def carried(ctx, role):
    """Held by a hand and touching nothing else (CHOICE 1)."""
    return ctx.memo(("carried", role), lambda: (held_by(ctx, role) > 0) & ~supported(ctx, role))


def tilt(ctx, role):
    return ctx.memo(("tilt", role), lambda: S.tilt(pose(ctx, role)[1]))


# ---- events --------------------------------------------------------------------------------------------------------
def e_hand_up(ctx):
    z = sc(ctx).z_T
    return B.first_true((lpose(ctx, RH.palm)[0][:, 2] > z) | (lpose(ctx, LH.palm)[0][:, 2] > z))


def lift_frame(ctx, role):
    return B.first_held(carried(ctx, role), ctx.hz, HOLD_S)


def set_frame(ctx, role, lift):
    if lift is None:
        return None
    p, q = pose(ctx, role)
    ok = ~body_touch(ctx, role) & supported(ctx, role) & B.stationary(p, q, ctx.hz)
    return B.first_held(ok, ctx.hz, HOLD_S, lift + 1)


EV_LIFT = {"A": "E2", "B": "E4"}
EV_SET = {"A": "E3", "B": "E5"}


def mk_lift(role):
    return lambda ctx: lift_frame(ctx, role)


def mk_set(role):
    return lambda ctx: set_frame(ctx, role, ctx.event(EV_LIFT[role]))


def home_mask(ctx, hand):
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    return (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)


def e_home(ctx):
    sets = [ctx.event(EV_SET[r]) for r in PIECES]
    sets = [f for f in sets if f is not None]
    if not sets:
        return None
    return B.first_true(home_mask(ctx, RH) & home_mask(ctx, LH), max(sets) + 1)


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "First shoe lifted", mk_lift("A"), "the shoe starting on the right: held by one hand (>= 2 links), "
                                                    "touching nothing else, >= 0.2 s"),
    Event("E3", "First shoe set down", mk_set("A"), "after E2: no body contact >= 0.2 s, resting still on a support"),
    Event("E4", "Second shoe lifted", mk_lift("B"), "the shoe starting on the left: held by one hand, touching nothing "
                                                     "else, >= 0.2 s"),
    Event("E5", "Second shoe set down", mk_set("B"), "after E4: no body contact >= 0.2 s, resting still on a support"),
    Event("E6", "Hands home", e_home, "after the last set-down: both wrists within 5 cm and 30 deg of t = 0, still"),
]


# ---- per-piece carry analysis --------------------------------------------------------------------------------------
def carry(ctx, role) -> dict | None:
    """The first carry of the piece (lift -> set-down): the carrying hand, the touchdown frame, stops, impact speed,
    peak grip force, the support and hold fractions. None if the piece was never lifted."""
    def build():
        f0 = ctx.event(EV_LIFT[role])
        if f0 is None:
            return None
        s = sc(ctx)
        hb = held_by(ctx, role)
        # the lift episode starts where `carried` became true before the held 0.2 s
        c = carried(ctx, role)
        st = f0
        while st > 0 and c[st - 1]:
            st -= 1
        hand = RH if hb[f0] == 1 else LH
        f1 = ctx.event(EV_SET[role])
        sup = supported(ctx, role)
        if f1 is not None:                             # the final touchdown: the support run that holds the set-down
            td = f1
            while td > f0 + 1 and sup[td - 1]:
                td -= 1
        else:                                          # never set down: the first support contact after the lift
            td = B.first_true(sup, f0)
        end = td if td is not None else ctx.T - 1
        p, q = pose(ctx, role)
        # impact speed at the touchdown: the piece's speed over the 3 frames before it
        v = B.lin_speed(p, ctx.hz)
        imp = float(v[max(0, td - 3):td + 1].max()) if td is not None else None
        # stops of the carrying wrist while the piece is > APPROACH_M from where it touched down
        ws = B.lin_speed(lpose(ctx, hand.palm)[0], ctx.hz)
        far = np.linalg.norm(p - p[end], axis=-1) > APPROACH_M
        slow = np.zeros(ctx.T, bool)
        a0 = B.first_true(ws > ONSET_V, st, end + 1)      # intermediate stops only: after the carry got moving
        if a0 is not None:
            slow[a0:end + 1] = (ws[a0:end + 1] < STOP_V) & far[a0:end + 1]
        stops = [e for e in B.episodes(slow, ctx.hz) if (e[1] - e[0]) / ctx.hz >= STOP_S - 1e-9]
        # inside (lift, final touchdown): frames on a support (a drop and re-grasp) and frames held
        if end > f0 + 1:
            sup_frac = B.frac(sup[f0 + 1:end])
            held_frac = B.frac(hb[f0 + 1:end] > 0)
        else:
            sup_frac, held_frac = 0.0, 1.0
        F = ctx.ct.force(hand.links, s.ent[role])[st:end + 1]
        # the pickup grasp at the lift: the lifting hand's thumb and >= 1 long finger on the piece
        thumb = bool(ctx.ct.c(hand.fingers["thumb"], s.ent[role])[f0])
        nf = sum(bool(ctx.ct.c(hand.fingers[k], s.ent[role])[f0]) for k in LONG_FINGERS)
        return {"lift": f0, "start": st, "set": f1, "touchdown": td, "hand": hand.side, "impact_mps": imp,
                "stops": len(stops), "stop_t": [round(float(ctx.t[e[0]]), 2) for e in stops], "support_frac": sup_frac,
                "held_frac": held_frac, "peak_N": float(F.max()) if F.size else 0.0, "thumb": thumb, "n_fingers": nf}
    return ctx.memo(("carry", role), build)


def last_touchdown(ctx, role) -> int | None:
    """The first support contact after the piece's LAST carry episode (CHOICE 3)."""
    c = carried(ctx, role)
    if not c.any():
        return None
    last = int(np.flatnonzero(c)[-1])
    return B.first_true(supported(ctx, role), last)


# ---- goals (at the last frame) -------------------------------------------------------------------------------------
def footprint_world(ctx, role, f):
    s = sc(ctx)
    lo, hi = s.lo[role], s.hi[role]
    c = np.array([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]], float)
    p, q = pose(ctx, role)
    return (p[f] + S.qrot(np.broadcast_to(q[f], (4, 4)), c))[:, :2]


def toe_dir(ctx, role, f):
    s = sc(ctx)
    a = S.qrot(pose(ctx, role)[1][f], s.toe[role])[:2]
    n = np.linalg.norm(a)
    return a / n if n > 1e-9 else np.zeros(2)


def shoe_goal(ctx, role, f=None) -> dict:
    def build(f):
        s = sc(ctx)
        fp = footprint_world(ctx, role, f)
        lo, hi = s.rack_poly.min(0) - OVERHANG_M, s.rack_poly.max(0) + OVERHANG_M
        inside = bool(((fp >= lo) & (fp <= hi)).all())
        on_rack = bool(oc(ctx, s.ent[role], s.rack)[f]) and not bool(oc(ctx, s.ent[role], s.table)[f])
        td = toe_dir(ctx, role, f)
        ang = float(np.degrees(np.arccos(np.clip(td[1], -1, 1))))
        tl = float(tilt(ctx, role)[f])
        return {"on_rack": on_rack and inside, "touch_rack": on_rack, "footprint_inside": inside,
                "toes_to_wall": ang <= np.degrees(TOE_TOL), "toe_deg": ang, "upright": tl <= UPRIGHT_TILT,
                "tilt_deg": float(np.degrees(tl)), "centre": fp.mean(0)}
    f = ctx.T - 1 if f is None else f
    return ctx.memo(("shoe_goal", role, f), lambda: build(f))


def pushed(ctx, role) -> tuple[bool, float]:
    td = last_touchdown(ctx, role)
    if td is None:
        return True, float("nan")
    p = pose(ctx, role)[0]
    d = float(np.linalg.norm(p[td:, :2] - p[td, :2], axis=-1).max())
    return d > PUSH_M, d


def dropped(ctx, role) -> tuple[bool, float]:
    td = last_touchdown(ctx, role)
    if td is None:
        return False, 0.0
    bt = body_touch(ctx, role)
    k = np.flatnonzero(bt[:td + 1])
    if k.size and k[-1] >= td - 1:
        return False, 0.0
    p = pose(ctx, role)[0]
    f_rel = int(k[-1]) if k.size else 0
    h = float(p[f_rel, 2] - p[td, 2])
    return h > DROP_M, h


def placement(ctx, role) -> tuple[float, str]:
    psh, d = pushed(ctx, role)
    if psh:
        return 0.0, f"; but it moved {d * 100:.1f} cm along its support after its last carry (pushed into place: 0)"
    drp, h = dropped(ctx, role)
    if drp:
        return DROP_FACTOR, f"; but it was let go {h * 100:.0f} cm above where it landed (dropped: half)"
    return 1.0, ""


def shoe_score(ctx, role) -> tuple[float, str, dict]:
    g = shoe_goal(ctx, role)
    fac, extra = placement(ctx, role)
    base = (0.6 * g["on_rack"] + 0.4 * g["toes_to_wall"]) * g["upright"]
    txt = (f"{'on the rack' if g['on_rack'] else ('touching the rack but overhanging' if g['touch_rack'] else 'not on the rack')}, "
           f"heel-to-toe axis {g['toe_deg']:.0f} deg off 'towards the wall' (tolerance {np.degrees(TOE_TOL):.0f}), "
           f"tilt {g['tilt_deg']:.0f} deg" + extra)
    return float(base) * fac, txt, {k: v for k, v in g.items() if k != "centre"}


def pair(ctx) -> dict:
    f = ctx.T - 1
    ga, gb = shoe_goal(ctx, "A"), shoe_goal(ctx, "B")
    d = ga["centre"] - gb["centre"]
    ta, tb = toe_dir(ctx, "A", f), toe_dir(ctx, "B", f)
    same = float(np.degrees(np.arccos(np.clip(ta @ tb, -1, 1))))
    side = abs(d[1]) <= SIDE_DY and SIDE_DX_MIN <= abs(d[0]) <= SIDE_DX_MAX
    return {"dx_m": float(abs(d[0])), "dy_m": float(abs(d[1])), "side_by_side": bool(side), "same_deg": same,
            "same_way": same <= np.degrees(SAME_WAY), "both_on_rack": ga["on_rack"] and gb["on_rack"]}


# ---- motion --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    E = ctx.events
    cons = [("E1", "<", "E2"), ("E1", "<", "E4"), ("E2", "<", "E3"), ("E4", "<", "E5")]
    out, fail = [], []
    for a, op, b in cons:
        ok = B.ev_lt(E[a], E[b])
        out.append({"c": f"{a}{op}{b}", "holds": ok})
        if not ok:
            fail.append(f"{a}{op}{b}")
    sets = [E["E3"], E["E5"]]
    ok = all(f is not None for f in sets) and B.ev_lt(max(sets), E["E6"])
    out.append({"c": "both set-downs < E6", "holds": ok})
    if not ok:
        fail.append("both set-downs < E6")
    n = sum(o["holds"] for o in out)
    return ItemResult(n / len(out), {"constraints": out},
                      f"{n}/{len(out)} order constraints hold" + (f"; failing: {', '.join(fail)}" if fail else "") + ".")


def check_m2(ctx):
    s = sc(ctx)
    frac_seat = B.frac(ctx.ct.c(SOMA.pelvis, s.chair))
    p = np.asarray(ctx.log.arrays["root_pos"], np.float64)
    disp = float(np.linalg.norm(p - p[0], axis=-1).max())
    a, b = frac_seat >= 0.98, disp <= 0.10
    return ItemResult((a + b) / 2, {"seat_contact_frac": frac_seat, "pelvis_max_disp_m": disp},
                      f"Pelvis on the seat {frac_seat:.0%} of frames (needs 98%); max pelvis displacement "
                      f"{disp * 100:.1f} cm (limit 10 cm).")


def onset_frame(ctx):
    sp = np.maximum(B.lin_speed(lpose(ctx, RH.palm)[0], ctx.hz), B.lin_speed(lpose(ctx, LH.palm)[0], ctx.hz))
    return B.onset(sp, ctx.hz, ONSET_V, 0, None, ONSET_SUSTAIN_S)


def onset_frame(ctx):
    sp = np.maximum(B.lin_speed(lpose(ctx, RH.palm)[0], ctx.hz), B.lin_speed(lpose(ctx, LH.palm)[0], ctx.hz))
    return B.onset(sp, ctx.hz, ONSET_V, 0, None, ONSET_SUSTAIN_S)


def check_m3(ctx):
    e = ctx.event("E6")
    on = onset_frame(ctx)
    if e is None or on is None:
        return ItemResult(0.0, {"E6": e, "onset": on}, "Not timed: the hands never got home after the last set-down "
                                                       "(E6 not detected)." if e is None else "No movement onset.")
    dur = float(ctx.t[e] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset ({ctx.t[on]:.2f} s) to both hands home took {dur:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s for two pick-carry-place cycles; 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    sc_, ev, parts = 0.0, {}, []
    for r in PIECES:
        nm = sc(ctx).name[r]
        c = carry(ctx, r)
        if c is None:
            parts.append(f"{nm} not carried")
            ev[r] = None
            continue
        v = 1.0 if c["stops"] == 0 else (0.5 if c["stops"] == 1 else 0.0)
        sc_ += v / len(PIECES)
        ev[r] = {"stops": c["stops"], "at": c["stop_t"]}
        parts.append(f"{nm} {c['stops']} stop{'s' if c['stops'] != 1 else ''}" +
                     (f" at {', '.join(f'{t:.1f}' for t in c['stop_t'][:3])} s" if c["stops"] else ""))
    return ItemResult(sc_, ev, "Intermediate stops of the carrying hand (slower than 2 cm/s for >= 0.2 s before the "
                               "final 3 cm): " + "; ".join(parts) + " (full credit with none, half with one).")


def check_m5(ctx):
    on = onset_frame(ctx)
    s = sc(ctx)
    ents = [s.ent[r] for r in PIECES]
    tr = B.first_true(ctx.ct.c(RH.links, ents) | ctx.ct.c(LH.links, ents))
    if on is None or tr is None or tr <= on:
        return ItemResult(0.0, {}, "No reach to a shoe (onset or first touch not detected).")
    hand = RH if bool(ctx.ct.c(RH.links, ents)[tr]) else LH
    p = lpose(ctx, hand.palm)[0][on:tr + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho, "hand": hand.side},
                      f"First reach to a shoe ({'right' if hand is RH else 'left'} hand): path / straight line = "
                      f"{rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_m6(ctx):
    s = sc(ctx)
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    bd = body(ctx)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    pen = HY.max_depth(ct, bd, [s.table, s.chair, s.rack] + [s.ent[r] for r in PIECES])
    b = pen["depth"] <= 0.005
    sp = HY.self_penetration(ct, log)
    c = sp["depth"] <= 0.005
    vl, _ = HY.max_speed(lpose(ctx, LH.palm)[0], hz)
    vr, _ = HY.max_speed(lpose(ctx, RH.palm)[0], hz)
    vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
    d = max(vl, vr) <= 2.0 and vp <= 0.3
    on = onset_frame(ctx)
    ents = [s.ent[r] for r in PIECES]
    tr = B.first_true(ctx.ct.c(RH.links, ents) | ctx.ct.c(LH.links, ents))
    ld = None
    if on is not None and tr is not None and tr > on:
        hand = RH if bool(ctx.ct.c(RH.links, ents)[tr]) else LH
        v, j = HY.filtered_derivatives(lpose(ctx, hand.palm)[0], hz, LDLJ_CUTOFF_HZ)
        ld = HY.ldlj(v, j, hz, on, tr)
    e = ld is not None and np.isfinite(ld) and ld >= LDLJ_MIN
    checks = {"joint limits": a, "penetration": b, "self-penetration": c, "speed caps": d, "smoothness": e}
    fails = [k for k, v in checks.items() if not v]
    detail = {"joint limits": f"{np.degrees(jl['max_excess_rad']):.1f} deg over at {jl['joint']}",
              "penetration": f"{pen['depth'] * 1000:.1f} mm ({pen['pair']})",
              "self-penetration": f"{sp['depth'] * 1000:.1f} mm ({sp['pair']})",
              "speed caps": f"wrist {max(vl, vr):.2f} m/s, pelvis {vp:.2f} m/s",
              "smoothness": f"LDLJ {ld:.1f} (min {LDLJ_MIN})" if ld is not None else "no reach detected"}
    return ItemResult(sum(checks.values()) / 5, {"checks": checks, "ldlj": ld},
                      f"{sum(checks.values())}/5 plausibility checks pass" +
                      ("; failing: " + "; ".join(f"{k} {detail[k]}" for k in fails) + "." if fails else "."))


def gate_any_set(ctx):
    return any(ctx.event(EV_SET[r]) is not None for r in PIECES), "no shoe set down (E3 / E5 not detected)"


def check_m7(ctx):
    out, parts = [], []
    for h in HANDS:
        p, q = lpose(ctx, h.palm)
        d = float(np.linalg.norm(p[-1] - p[0]))
        ang = float(S.qdist(q[0], q[-1]))
        v = B.ramp(d, HOME_M, 0.20) * (0.5 if ang > HOME_ANG else 1.0)
        out.append(v)
        parts.append(f"{'right' if h is RH else 'left'} wrist {d * 100:.1f} cm / {np.degrees(ang):.0f} deg")
    return ItemResult(float(np.mean(out)), {"per_hand": out}, "At episode end: " + ", ".join(parts) +
                      " from the start (full credit <= 5 cm, 0 at 20 cm; halved over 30 deg).")


# ---- contact -------------------------------------------------------------------------------------------------------
def per_piece(ctx, fn, what: str):
    tot, ev, parts = 0.0, {}, []
    for r in PIECES:
        c = carry(ctx, r)
        if c is None:
            ev[r] = None
            parts.append(f"{r}: not lifted")
            continue
        v, txt = fn(r, c)
        tot += v / len(PIECES)
        ev[r] = {"score": v, **{k: c[k] for k in ("hand", "lift", "touchdown")}}
        parts.append(f"{r}: {txt}")
    return ItemResult(tot, ev, what + " " + "; ".join(parts) + ".")


def check_c1(ctx):
    def fn(r, c):
        ok = c["support_frac"] <= CARRY_TABLE_FRAC and c["held_frac"] >= CARRY_HELD_FRAC and c["set"] is not None
        return float(ok), (f"held {c['held_frac']:.0%}, on a support {c['support_frac']:.0%} of the carry" +
                           ("" if c["set"] is not None else ", never set down"))
    return per_piece(ctx, fn, "Carried in the hand from lift to set-down (held >= 98 %, touching nothing else <= 1 %):")


def check_c2(ctx):
    def fn(r, c):
        ok = c["thumb"] and c["n_fingers"] >= 1
        return float(ok), ("thumb opposing " + f"{c['n_fingers']} finger{'s' if c['n_fingers'] != 1 else ''}"
                           if ok else f"no thumb-finger opposition at the lift (thumb {'on' if c['thumb'] else 'off'}, "
                                      f"{c['n_fingers']} long fingers)")
    return per_piece(ctx, fn, "Grasped between the thumb and the fingers:")


def check_c3(ctx):
    def fn(r, c):
        if c["impact_mps"] is None:
            return 0.0, "never touched down"
        return B.ramp(c["impact_mps"], IMPACT_FULL, IMPACT_ZERO), f"{c['impact_mps']:.2f} m/s at touchdown"
    return per_piece(ctx, fn, f"Set down gently (full credit <= {IMPACT_FULL} m/s, 0 at {IMPACT_ZERO}):")


def check_c4(ctx):
    def fn(r, c):
        return B.ramp(c["peak_N"], CRUSH_FULL, CRUSH_ZERO), f"peak {c['peak_N']:.1f} N"
    return per_piece(ctx, fn, f"Hand force on each shoe while carrying it (full credit <= {CRUSH_FULL:.0f} N, 0 at "
                              f"{CRUSH_ZERO:.0f} N):")


def c5_violations(ctx):
    def build():
        s = sc(ctx)
        ct = ctx.ct
        bd = set(body(ctx))
        items = {s.ent[r] for r in PIECES} | {s.rack}
        allowed = {}
        for h in HANDS:
            for l in h.links:
                allowed[l] = set(items)
        for l in [SOMA.pelvis] + SOMA.leg_links():
            allowed[l] = {s.chair, s.floor}
        for l in SOMA.torso:
            allowed[l] = {s.chair}
        top_ok = set(RH.links) | set(LH.links) | {LH.forearm, RH.forearm}
        viol = np.zeros(ctx.T, bool)
        per_pair = {}
        for p in range(len(ct.pair_lo)):
            a, b = ct.pair_names(p)
            if (a in bd) == (b in bd):
                continue
            link, other = (a, b) if a in bd else (b, a)
            if other in allowed.get(link, set()):
                continue
            idx = ct.pair_records(p)
            idx = idx[ct.force_[idx] > 0.5]
            if other == s.table and link in top_ok:
                n_out = ct.outward_normal(idx, s.table)
                idx = idx[n_out[:, 2] < TABLE_TOP_NZ]
                kind = f"{link}-table edge/underside"
            else:
                kind = f"{link}-{other}"
            if len(idx) == 0:
                continue
            m = np.zeros(ctx.T, bool)
            m[ct.frame[idx]] = True
            m = B.clean_episodes(m, ctx.hz)
            if m.any():
                per_pair[kind] = per_pair.get(kind, 0) + int(m.sum())
                viol |= m
        return viol, per_pair
    return ctx.memo("c5", build)


def check_c5(ctx):
    viol, per_pair = c5_violations(ctx)
    Tv = float(viol.sum() / ctx.hz)
    top = sorted(per_pair.items(), key=lambda kv: -kv[1])[:4]
    desc = ", ".join(f"{k} {v / ctx.hz:.2f} s" for k, v in top)
    return ItemResult(B.ramp(Tv, 0.1, 1.5), {"T_v_s": Tv, "pairs_s": {k: v / ctx.hz for k, v in per_pair.items()}},
                      f"Disallowed-contact time {Tv:.2f} s (full credit <= 0.1 s, 0 at 1.5 s)" +
                      (f": {desc}." if top else "."))


# ---- manipulation --------------------------------------------------------------------------------------------------
def mk_gate(role):
    def g(ctx):
        return ctx.event(EV_LIFT[role]) is not None, f"{EV_LIFT[role]} ({sc(ctx).name[role]} lifted in a hand) not detected"
    return g


def mk_shoe_check(role):
    def check(ctx):
        v, txt, ev = shoe_score(ctx, role)
        return ItemResult(v, ev, f"At the end, {sc(ctx).name[role]}: {txt}.")
    return check


def gate_both_lifted(ctx):
    miss = [EV_LIFT[r] for r in PIECES if ctx.event(EV_LIFT[r]) is None]
    return not miss, f"not both shoes were lifted ({', '.join(miss)} not detected)"


def check_x3(ctx):
    p = pair(ctx)
    if not p["both_on_rack"]:
        return ItemResult(0.0, p, "The two shoes are not both on the rack at the end, so they are not side by side on it.")
    v = 0.5 * p["side_by_side"] + 0.5 * p["same_way"]
    return ItemResult(v, p, f"At the end the shoes' centres are {p['dx_m'] * 100:.1f} cm apart sideways (9-20 cm) and "
                            f"{p['dy_m'] * 100:.1f} cm front-to-back (<= 4 cm); their heel-to-toe axes differ by "
                            f"{p['same_deg']:.0f} deg (<= {np.degrees(SAME_WAY):.0f}).")


def check_x4(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    sa, sb = shoe_score(ctx, "A")[0], shoe_score(ctx, "B")[0]
    p = pair(ctx)
    hands_off = not bool(ctx.ct.c(body(ctx), [s.ent[r] for r in PIECES])[f])
    floor = [s.name[r] for r in PIECES if bool(oc(ctx, s.ent[r], [s.floor, s.chair])[f])]
    ok = sa >= 1 - 1e-9 and sb >= 1 - 1e-9 and p["side_by_side"] and p["same_way"] and hands_off and not floor
    bad = []
    if sa < 1 - 1e-9 or sb < 1 - 1e-9:
        bad.append("a shoe not fully in place")
    if not (p["side_by_side"] and p["same_way"]):
        bad.append("not side by side facing the same way")
    if not hands_off:
        bad.append("a hand still touches a shoe")
    if floor:
        bad.append(f"on the floor / chair: {', '.join(floor)}")
    return ItemResult(float(ok), {"A": sa, "B": sb, "pair": p, "hands_off": hands_off},
                      "Both shoes on the rack, side by side, toes to the wall, hands off." if ok else
                      "The pair is not finished: " + "; ".join(bad) + ".")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Each shoe is picked up before it is placed; hands return last", 4, check_m1),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, check_m2, multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_m3),
    Item("M4", "motion", "Hands", "Each shoe is carried \"in one smooth movement\" (no stop-go)", 5, check_m4),
    Item("M5", "motion", "Wrist", "The hand reaches to a shoe directly", 2, check_m5),
    Item("M6", "motion", "Body", "Physically plausible human motion", 4, check_m6, multiplier="progress"),
    Item("M7", "motion", "Hands", "\"Both hands return to their original position\"", 4, check_m7, gate=gate_any_set,
         gate_label="a set-down"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "Each shoe is \"lifted, carried and set down\" in the hand", 8, check_c1),
    Item("C2", "contact", "Thumb", "Each shoe is grasped with \"the thumb on one side and the fingers on the other\"", 8,
         check_c2),
    Item("C3", "contact", "Shoes", "Each shoe is set down gently", 4, check_c3),
    Item("C4", "contact", "Hands", "A person-like grip force on each shoe", 4, check_c4),
    Item("C5", "contact", "All links", "Only the hands touch the shoes and the rack, and nothing else is touched", 6,
         check_c5, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Shoe A", "The first shoe stands on the rack, toes towards the wall", 12, mk_shoe_check("A"),
         gate=mk_gate("A"), gate_label="E2"),
    Item("X2", "manipulation", "Shoe B", "The second shoe stands on the rack, toes towards the wall", 12,
         mk_shoe_check("B"), gate=mk_gate("B"), gate_label="E4"),
    Item("X3", "manipulation", "Pair", "\"Side by side, facing the same way\"", 11, check_x3, gate=gate_both_lifted,
         gate_label="E2, E4"),
    Item("X4", "manipulation", "Pair", "Both shoes on the rack, side by side, facing the same way; hands off", 10,
         check_x4, gate=gate_both_lifted, gate_label="E2, E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="shoes_on_rack", title="Put shoes on the shoe rack", items=list(ITEMS), events=list(EVENTS))
