"""toys_in_lidded_bin rubric (DRAFT): tasks/toys_in_lidded_bin/source/rubric.md implemented on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers (the box's interior and rim, the lid's hinge, size and
tab, the toys' aabb) are read from log.constants (hoigenbench/sim/objects/lidded_box.py, the grasp_object builder);
every threshold is labelled in source/rubric.md section 5. The carry analysis is set_place_setting's.
Judgment calls (# CHOICE) match rubric.md:
  1. The lid angle is recomputed from the lid's logged pose (the logged extra <box>_q is compared, not trusted); "open"
     = >= 60 deg, "closed" = < 3 deg; either needs a hand on the lid in the second before (the lid holds its position,
     so it cannot move by itself; a toy or the forearm knocking it does not count as the hand).
  2. A toy is "put in" when, after its lift, it rests inside the box's interior below the rim with no body contact for
     >= 0.2 s. Let go with its base (frame origin) more than 3 cm above the rim = dropped in: half credit.
  3. Either hand may do anything; the toys in any order; the lid must be open before the first toy goes in.
  4. Manner items (pickup grasp, carry, gentle release, lid by its front edge, gentle closing, stop-go) never gate an
     outcome.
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
PIECES = ("plush", "block_a", "block_b")

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
OBJ_TOUCH_N = 0.01           # chosen (drink_water CHOICE 10): object-object / object-furniture contacts
OPEN_MIN = 60 * DEG          # derived: a 10 cm-high toy passes under a 25 cm lid open >= 60 deg (0.25 sin 60 = 0.22 m)
CLOSED_MAX = 3 * DEG         # chosen: "closed" = the lid within 3 deg of the box
HAND_WIN_S = 1.0             # chosen: a hand on the lid within the second before it reaches open / closed (CHOICE 1)
Q_AGREE = 3 * DEG            # chosen: the logged hinge angle and the pose-derived angle agree within 3 deg
FRONT_M = 0.04               # chosen: "by its front lip" = the hand's contact within 4 cm of the lid's front edge
INSIDE_MARGIN = 0.0          # chosen: the toy's centre inside the interior box (no margin)
DROP_M = 0.03                # chosen: (CHOICE 2, superseded by CHOICE 4: kept for the notes) 3 cm above the rim
DROP_FACTOR = 0.5            # chosen (CHOICE 4): a toy thrown in from outside the opening earns half of its item
STOP_V, STOP_S = 0.02, 0.2   # chosen: a stop = the carrying wrist slower than 2 cm/s for >= 0.2 s ...
APPROACH_M = 0.03            # chosen: ... while the toy is > 3 cm from where it touches down
RELEASE_FULL, RELEASE_ZERO = 0.05, 0.20 # chosen (CHOICE 4): the toy let go at most 5 cm above the rim = lowered in;
                                        # 0 at 20 cm above (a toss)
CROSS_WIN_S = 0.1            # chosen (CHOICE 5): an arm link on the lid within 0.1 s of a crossing ...
PUSH_FRAC = 0.5              # chosen (CHOICE 5): ... or on >= 50 % of the sweep before it
SWEEP_STILL = 0.2            # chosen (CHOICE 5): the sweep starts where the lid last moved slower than 0.2 rad/s
LID_W_FULL, LID_W_ZERO = 3.0, 8.0       # chosen: lid angular speed (rad/s) as it closes (q < 5 deg), full <= 3, 0 at 8
CRUSH_FULL, CRUSH_ZERO = 10.0, 25.0     # chosen: peak hand force (N) on a toy while carried (unused cap kept for C1 notes)
CARRY_TABLE_FRAC = 0.01      # chosen: a carried toy touches a support on <= 1 % of its carry frames ...
CARRY_HELD_FRAC = 0.98       # chosen: ... and a hand touches it on >= 98 %
TIME_FULL, TIME_ZERO = 27.5, 55.0       # derived / chosen: three pick-carry-place cycles at <= 7.5 s (Alt Murphy et al.
                             # 2006 drinking sequence 6.84 +- 1.00 s, Table 2, V) + two lid movements at <= 2.5 s
                             # (chosen); 0 at twice that (chosen)
HOME_M, HOME_ANG = 0.05, 30 * DEG       # chosen (as drink_water)
ONSET_V, ONSET_SUSTAIN_S = 0.05, 0.1    # chosen (as drink_water M6)
PATH_FULL, PATH_ZERO = 1.6, 2.5         # chosen (as drink_water / tv_remote M6)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0    # placeholder (as drink_water CHOICE 7)
TABLE_TOP_NZ = np.cos(45 * DEG)         # chosen (as tv_remote): a contact normal within 45 deg of up = the table top


# ---- scene constants -----------------------------------------------------------------------------------------------
CATALOG_ROLE = {"toy_plush_rigid": "plush"}


class Scene:
    def __init__(self, C: dict, log):
        tab = C["table"]
        self.z_T = float(tab["z_top"])
        self.poly = np.asarray(tab["polygon"], dtype=np.float64)
        self.table = tab.get("entity", "table")
        self.chair = C.get("chair", {}).get("entity", "chair")
        self.floor = "floor"
        objs = C["objects"]
        bname = next(k for k, v in objs.items() if v.get("kind") == "lidded_box")
        bc = objs[bname]
        self.lid_name = bname
        self.e_lid, self.e_box = bc.get("entity", bname), bc["box_entity"]
        self.box_pos = np.asarray(bc["box"]["pos"], float)
        self.box_quat = np.asarray(bc["box"]["quat"], float)
        self.D = float(bc["box"]["outer"][1])
        self.rim = float(bc["rim_z_world"])
        self.int_c = np.asarray(bc["interior"]["centre_world"], float)
        self.int_h = np.asarray(bc["interior"]["half"], float)
        self.int_q = np.asarray(bc["interior"]["quat"], float)
        self.lid_tab = np.asarray(bc["lid"]["tab"]["centre_local"], float)
        self.q_key = f"{bname}_q"
        names = list(log.meta["object_names"])
        P = np.asarray(log.arrays["obj_pos"], np.float64)
        toys = [k for k, v in objs.items() if v.get("kind") == "grasp_object"]
        plush = [k for k in toys if CATALOG_ROLE.get(objs[k].get("catalog")) == "plush"]
        blocks = sorted([k for k in toys if objs[k].get("catalog") == "toy_block"],
                        key=lambda k: float(P[0, names.index(k), 0]))       # block_a = the left one at the start
        if len(plush) != 1 or len(blocks) != 2:
            raise KeyError(f"toys_in_lidded_bin: expected 1 plush toy and 2 blocks, found {plush} / {blocks}")
        self.name = {"plush": plush[0], "block_a": blocks[0], "block_b": blocks[1]}
        self.ent = {r: objs[n].get("entity", n) for r, n in self.name.items()}
        self.ctr = {r: (np.asarray(objs[n]["aabb"][0], float) + np.asarray(objs[n]["aabb"][1], float)) / 2
                    for r, n in self.name.items()}
        self.supports = [self.table, self.chair, self.floor, self.e_box, self.e_lid] + [self.ent[r] for r in PIECES]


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
    """The toy touches a non-body entity (table, chair, floor, the box, the lid or another toy)."""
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


# ---- the lid -------------------------------------------------------------------------------------------------------
def lid_q(ctx) -> np.ndarray:
    """Lid angle (rad) from the lid's logged pose: the angle between the lid's and the box's z axes (CHOICE 1)."""
    def build():
        s = sc(ctx)
        q = np.asarray(ctx.log.obj_pose(s.lid_name)[1], np.float64)
        zl = S.qrot(q, np.broadcast_to(np.array([0.0, 0.0, 1.0]), (ctx.T, 3)))
        zb = S.qrot(s.box_quat, np.array([0.0, 0.0, 1.0]))
        return np.arccos(np.clip(zl @ zb, -1, 1))
    return ctx.memo("lid_q", build)


def lid_q_logged(ctx):
    a = ctx.log.arrays.get(f"extra/{sc(ctx).q_key}")
    return None if a is None else np.asarray(a, np.float64).reshape(ctx.T, -1)[:, 0]


def hand_on_lid(ctx):
    """(T,) a hand or forearm link on the lid (CHOICE 5: closing a lid with the forearm is a manner, C6 / C3 judge it)."""
    s = sc(ctx)
    arms = RH.links + LH.links + [RH.forearm, LH.forearm]
    return ctx.memo("hand_on_lid", lambda: ctx.ct.c(arms, s.e_lid))


def hand_before(ctx, f) -> bool:
    """CHOICE 5: an arm link on the lid at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (the frames
    since the lid last stood still, at most 3 s): a 0.1 s tap before the sweep no longer counts; a lid pushed most of
    the way and let go just before it shuts (a slam) still does (C4 judges the slam)."""
    m = hand_on_lid(ctx)
    w = B.n_frames(CROSS_WIN_S, ctx.hz)
    if m[max(0, f - w):f + w + 1].any():
        return True
    q = lid_q(ctx)
    wq = np.abs(np.gradient(q) * ctx.hz)
    lo = max(0, f - B.n_frames(3.0, ctx.hz))
    k = np.flatnonzero(wq[lo:f + 1] < SWEEP_STILL)
    st = lo + int(k[-1]) if k.size else lo
    return B.frac(m[st:f + 1]) >= PUSH_FRAC if f > st else False


def e_lid_open(ctx):
    """The first upward crossing of OPEN_MIN with a hand on the lid in the second before (CHOICE 1)."""
    q = lid_q(ctx)
    up = np.flatnonzero((q[1:] >= OPEN_MIN) & (q[:-1] < OPEN_MIN)) + 1
    for f in up:
        if hand_before(ctx, int(f)):
            return int(f)
    return None


def e_lid_closed(ctx):
    """After E2 and the last put-in: the start of a run of q < CLOSED_MAX held >= 0.2 s that begins with a downward
    crossing, with a hand on the lid in the second before (CHOICE 1)."""
    e2 = ctx.event("E2")
    if e2 is None:
        return None
    puts = [ctx.event(EV_SET[r]) for r in PIECES]
    start = max([e2] + [p for p in puts if p is not None]) + 1
    q = lid_q(ctx)
    ok = B.held_for(q < CLOSED_MAX, ctx.hz, HOLD_S)
    down = np.flatnonzero((q[1:] < CLOSED_MAX) & (q[:-1] >= CLOSED_MAX)) + 1
    for f in down:
        if f >= start and ok[f] and hand_before(ctx, int(f)):
            return int(f)
    return None


# ---- toys ----------------------------------------------------------------------------------------------------------
def inside(ctx, role):
    """The toy's centre (its aabb centre) inside the box's interior (below the rim)."""
    def build():
        s = sc(ctx)
        p, q = pose(ctx, role)
        c = p + S.qrot(q, np.broadcast_to(s.ctr[role], (ctx.T, 3)))
        loc = S.qinvrot(np.broadcast_to(s.int_q, (ctx.T, 4)), c - s.int_c)
        return np.all(np.abs(loc) <= s.int_h - INSIDE_MARGIN, axis=1)
    return ctx.memo(("inside", role), build)


def inside_xy(ctx, role):
    """The toy's centre over the box's opening (inside the interior footprint, any height): CHOICE 4's release test."""
    def build():
        s = sc(ctx)
        p, q = pose(ctx, role)
        c = p + S.qrot(q, np.broadcast_to(s.ctr[role], (ctx.T, 3)))
        loc = S.qinvrot(np.broadcast_to(s.int_q, (ctx.T, 4)), c - s.int_c)
        return np.all(np.abs(loc[:, :2]) <= s.int_h[:2] - INSIDE_MARGIN, axis=1)
    return ctx.memo(("inside_xy", role), build)


def e_hand_up(ctx):
    z = sc(ctx).z_T
    return B.first_true((lpose(ctx, RH.palm)[0][:, 2] > z) | (lpose(ctx, LH.palm)[0][:, 2] > z))


def lift_frame(ctx, role):
    return B.first_held(carried(ctx, role), ctx.hz, HOLD_S)


def set_frame(ctx, role, lift):
    """Put in: after the lift, the toy rests still inside the box with no body contact for >= 0.2 s (CHOICE 2)."""
    if lift is None:
        return None
    p, q = pose(ctx, role)
    ok = ~body_touch(ctx, role) & supported(ctx, role) & B.stationary(p, q, ctx.hz) & inside(ctx, role)
    return B.first_held(ok, ctx.hz, HOLD_S, lift + 1)


EV_LIFT = {"plush": "E3", "block_a": "E5", "block_b": "E7"}
EV_SET = {"plush": "E4", "block_a": "E6", "block_b": "E8"}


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
    evs = [ctx.event(EV_SET[r]) for r in PIECES] + [ctx.event("E2"), ctx.event("E9")]
    evs = [f for f in evs if f is not None]
    if not evs:
        return None
    return B.first_true(home_mask(ctx, RH) & home_mask(ctx, LH), max(evs) + 1)


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "Lid opened", e_lid_open, "lid angle (from its pose) >= 60 deg with a hand on the lid in the second before"),
    Event("E3", "Plush toy lifted", mk_lift("plush"), "held by one hand (>= 2 links), touching nothing else, >= 0.2 s"),
    Event("E4", "Plush toy put in", mk_set("plush"), "after E3: resting inside the box, no body contact >= 0.2 s"),
    Event("E5", "Left block lifted", mk_lift("block_a"), "held by one hand, touching nothing else, >= 0.2 s"),
    Event("E6", "Left block put in", mk_set("block_a"), "after E5: resting inside the box, no body contact >= 0.2 s"),
    Event("E7", "Right block lifted", mk_lift("block_b"), "held by one hand, touching nothing else, >= 0.2 s"),
    Event("E8", "Right block put in", mk_set("block_b"), "after E7: resting inside the box, no body contact >= 0.2 s"),
    Event("E9", "Lid closed", e_lid_closed, "after E2 and the last put-in: lid < 3 deg for >= 0.2 s, a hand on it in "
                                             "the second before"),
    Event("E10", "Hands home", e_home, "after the last of these events: both wrists within 5 cm and 30 deg of t = 0"),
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
        k = np.flatnonzero(hb[f0:end + 1] > 0)                      # CHOICE 4: the carry ends at the release
        rel = f0 + int(k[-1]) if k.size else end
        p, q = pose(ctx, role)
        # impact speed at the touchdown: the piece's speed over the 3 frames before it
        v = B.lin_speed(p, ctx.hz)
        imp = float(v[max(0, td - 3):td + 1].max()) if td is not None else None
        # stops of the carrying wrist while the piece is > APPROACH_M from where it touched down
        ws = B.lin_speed(lpose(ctx, hand.palm)[0], ctx.hz)
        far = np.linalg.norm(p - p[rel], axis=-1) > APPROACH_M
        slow = np.zeros(ctx.T, bool)
        a0 = B.first_true(ws > ONSET_V, st, rel + 1)      # intermediate stops only: after the carry got moving, up to the
        if a0 is not None:                                # release (CHOICE 4)
            slow[a0:rel + 1] = (ws[a0:rel + 1] < STOP_V) & far[a0:rel + 1]
        stops = [e for e in B.episodes(slow, ctx.hz) if (e[1] - e[0]) / ctx.hz >= STOP_S - 1e-9]
        # inside (lift, final touchdown): frames on a support (a drop and re-grasp) and frames held
        if end > f0 + 1:
            sup_frac = B.frac(sup[f0 + 1:end])
            held_frac = B.frac(hb[f0 + 1:rel + 1] > 0) if rel > f0 else 1.0
        else:
            sup_frac, held_frac = 0.0, 1.0
        F = ctx.ct.force(hand.links, s.ent[role])[st:end + 1]
        # the pickup grasp at the lift: the lifting hand's thumb and >= 1 long finger on the piece
        thumb = bool(ctx.ct.c(hand.fingers["thumb"], s.ent[role])[f0])
        nf = sum(bool(ctx.ct.c(hand.fingers[k], s.ent[role])[f0]) for k in LONG_FINGERS)
        return {"lift": f0, "start": st, "set": f1, "touchdown": td, "release": rel, "hand": hand.side, "impact_mps": imp,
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


def release_info(ctx, role) -> dict | None:
    """The toy's release before it rests in the box: the release frame (last body contact before the put-in), the
    toy's centre height above the rim then, its speed at the touchdown, whether it was dropped in (CHOICE 2)."""
    def build():
        f = ctx.event(EV_SET[role])
        if f is None:
            return None
        s = sc(ctx)
        # CHOICE 4: the release = the last frame a hand HELD it (>= 2 links) before its first touchdown after the last
        # carried frame (a fingertip tap after landing no longer moves it)
        c = carried(ctx, role)
        kc = np.flatnonzero(c[:f + 1])
        lc = int(kc[-1]) if kc.size else 0
        sup = supported(ctx, role)
        td = B.first_true(sup, lc + 1)
        td = f if td is None or td > f else td
        kh = np.flatnonzero(held_by(ctx, role)[:td + 1] > 0)
        fr = int(kh[-1]) if kh.size else lc
        p = pose(ctx, role)[0]
        v = B.lin_speed(p, ctx.hz)
        h = float(p[fr, 2] - s.rim)
        over = bool(inside_xy(ctx, role)[fr])
        return {"release": fr, "touchdown": td, "above_rim_m": h, "over_opening": over, "dropped": not over,
                "speed": float(v[max(0, td - 3):td + 1].max())}
    return ctx.memo(("release", role), build)


# ---- motion --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    E = ctx.events
    cons = [("E1", "<", "E2")] + [("E2", "<", EV_SET[r]) for r in PIECES] + \
        [(EV_LIFT[r], "<", EV_SET[r]) for r in PIECES]
    out, fail = [], []
    for a, op, b in cons:
        ok = B.ev_lt(E[a], E[b])
        out.append({"c": f"{a}{op}{b}", "holds": ok})
        if not ok:
            fail.append(f"{a}{op}{b}")
    puts = [E[EV_SET[r]] for r in PIECES]
    ok = all(f is not None for f in puts) and B.ev_lt(max(puts), E["E9"])
    out.append({"c": "every put-in < E9", "holds": ok})
    ok2 = B.ev_lt(E["E9"], E["E10"])
    out.append({"c": "E9<E10", "holds": ok2})
    fail += ([] if ok else ["every put-in < E9"]) + ([] if ok2 else ["E9<E10"])
    n = sum(o["holds"] for o in out)
    return ItemResult(n / len(out), {"constraints": out},
                      f"{n}/{len(out)} order constraints hold" + (f"; failing: {', '.join(fail[:5])}" if fail else "") + ".")


def onset_frame(ctx):
    sp = np.maximum(B.lin_speed(lpose(ctx, RH.palm)[0], ctx.hz), B.lin_speed(lpose(ctx, LH.palm)[0], ctx.hz))
    return B.onset(sp, ctx.hz, ONSET_V, 0, None, ONSET_SUSTAIN_S)


def check_m3(ctx):
    e = ctx.event("E10")
    on = onset_frame(ctx)
    if e is None or on is None or ctx.event("E9") is None:
        return ItemResult(0.0, {"E10": e, "onset": on}, "Not timed: the lid was not closed and the hands not home "
                                                        "(E9 / E10 not detected).")
    dur = float(ctx.t[e] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset ({ctx.t[on]:.2f} s) to both hands home took {dur:.1f} s (full credit <= "
                      f"{TIME_FULL:.1f} s; 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    sc_, ev, parts = 0.0, {}, []
    for r in PIECES:
        c = carry(ctx, r)
        if c is None:
            parts.append(f"{r} not carried")
            ev[r] = None
            continue
        v = 1.0 if c["stops"] == 0 else (0.5 if c["stops"] == 1 else 0.0)
        sc_ += v / len(PIECES)
        ev[r] = {"stops": c["stops"], "at": c["stop_t"]}
        parts.append(f"{r} {c['stops']} stop{'s' if c['stops'] != 1 else ''}" +
                     (f" at {', '.join(f'{t:.1f}' for t in c['stop_t'][:3])} s" if c["stops"] else ""))
    return ItemResult(sc_, ev, "Intermediate stops of the carrying hand (slower than 2 cm/s for >= 0.2 s before the "
                               "final 3 cm): " + "; ".join(parts) + " (full credit with none, half with one).")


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


def check_m5(ctx):
    on = onset_frame(ctx)
    s = sc(ctx)
    ents = [s.ent[r] for r in PIECES] + [s.e_lid]
    tr = B.first_true(ctx.ct.c(RH.links, ents) | ctx.ct.c(LH.links, ents))
    if on is None or tr is None or tr <= on:
        return ItemResult(0.0, {}, "No reach to the lid or a toy (onset or first touch not detected).")
    hand = RH if bool(ctx.ct.c(RH.links, ents)[tr]) else LH
    p = lpose(ctx, hand.palm)[0][on:tr + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho, "hand": hand.side},
                      f"First reach to the lid or a toy ({'right' if hand is RH else 'left'} hand): path / straight line = "
                      f"{rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_m6(ctx):
    s = sc(ctx)
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    bd = body(ctx)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    pen = HY.max_depth(ct, bd, [s.table, s.chair, s.e_box, s.e_lid] + [s.ent[r] for r in PIECES])
    b = pen["depth"] <= 0.005
    sp = HY.self_penetration(ct, log)
    c = sp["depth"] <= 0.005
    vl, _ = HY.max_speed(lpose(ctx, LH.palm)[0], hz)
    vr, _ = HY.max_speed(lpose(ctx, RH.palm)[0], hz)
    vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
    d = max(vl, vr) <= 2.0 and vp <= 0.3
    on = onset_frame(ctx)
    ents = [s.ent[r] for r in PIECES] + [s.e_lid]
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
    return any(ctx.event(EV_SET[r]) is not None for r in PIECES) or ctx.event("E2") is not None, \
        "neither the lid opened nor a toy put in"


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
    return per_piece(ctx, fn, "Carried in the hand from lift to release in the box (held >= 98 %, touching nothing else <= 1 %):")


def check_c2(ctx):
    def fn(r, c):
        ok = c["thumb"] and c["n_fingers"] >= 1
        return float(ok), ("thumb opposing " + f"{c['n_fingers']} finger{'s' if c['n_fingers'] != 1 else ''}"
                           if ok else f"no thumb-finger opposition at the lift (thumb {'on' if c['thumb'] else 'off'}, "
                                      f"{c['n_fingers']} long fingers)")
    return per_piece(ctx, fn, "Picked up between the thumb and the fingers:")


def c5_violations(ctx):
    def build():
        s = sc(ctx)
        ct = ctx.ct
        bd = set(body(ctx))
        items = {s.ent[r] for r in PIECES} | {s.e_lid, s.e_box}
        allowed = {}
        for h in HANDS:
            for l in h.links:
                allowed[l] = set(items)
        for l in [SOMA.pelvis] + SOMA.leg_links():
            allowed[l] = {s.chair, s.floor}
        for l in SOMA.torso:
            allowed[l] = {s.chair}
        top_ok = set(RH.links) | set(LH.links) | {LH.forearm, RH.forearm}
        for l in (LH.forearm, RH.forearm):
            allowed[l] = {s.e_box}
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


def check_c6(ctx):
    viol, per_pair = c5_violations(ctx)
    Tv = float(viol.sum() / ctx.hz)
    top = sorted(per_pair.items(), key=lambda kv: -kv[1])[:4]
    desc = ", ".join(f"{k} {v / ctx.hz:.2f} s" for k, v in top)
    return ItemResult(B.ramp(Tv, 0.1, 1.5), {"T_v_s": Tv, "pairs_s": {k: v / ctx.hz for k, v in per_pair.items()}},
                      f"Disallowed-contact time {Tv:.2f} s (full credit <= 0.1 s, 0 at 1.5 s)" +
                      (f": {desc}." if top else "."))


def check_c3(ctx):
    """The lid lifted "by its front lip": a hand's contact on the lid within 4 cm of its front edge while the lid opens
    from closed to 30 deg (the first time)."""
    s = sc(ctx)
    e2 = ctx.event("E2")
    if e2 is None:
        return ItemResult(0.0, {}, "The lid was never opened by a hand (E2 not detected).")
    q = lid_q(ctx)
    a = B.first_true(q > 2 * DEG)
    b = B.first_true(q >= 30 * DEG, a if a is not None else 0)
    if a is None or b is None:
        return ItemResult(0.0, {}, "No opening phase found.")
    lo = max(0, a - B.n_frames(0.3, ctx.hz))
    pl, ql = (np.asarray(x, np.float64) for x in ctx.log.obj_pose(s.lid_name))
    front = False
    ys = []
    for h in HANDS:
        for l in h.links:
            pts = ctx.ct.point(l, s.e_lid)[lo:b + 1]
            m = ~np.isnan(pts[:, 0])
            if not m.any():
                continue
            fr = np.arange(lo, b + 1)[m]
            loc = S.qinvrot(ql[fr], pts[m] - pl[fr])
            ys += list(loc[:, 1])
            front |= bool((loc[:, 1] <= -s.D + FRONT_M).any())
    note = ("The lid was lifted with a hand at its front edge." if front else
            ("While the lid opened the hand touched it " + (f"{-max(ys) * 100:.0f}-{-min(ys) * 100:.0f} cm behind the "
             "hinge, not within 4 cm of the front edge." if ys else "nowhere (no hand contact point logged).")))
    return ItemResult(float(front), {"front": front}, note)


def check_c4(ctx):
    """Closed gently: the lid's angular speed as it comes down onto the box (q < 5 deg) in the closing before E9."""
    e9 = ctx.event("E9")
    if e9 is None:
        return ItemResult(0.0, {}, "The lid was not closed by a hand after the toys were put in (E9 not detected).")
    q = lid_q(ctx)
    w = np.abs(np.gradient(q) * ctx.hz)
    k = np.flatnonzero(q[:e9 + 1] >= 5 * DEG)
    f5 = int(k[-1]) + 1 if k.size else e9
    pk = float(w[max(0, f5 - 3):f5 + 2].max())
    return ItemResult(B.ramp(pk, LID_W_FULL, LID_W_ZERO), {"omega_rad_s": pk},
                      f"The lid came down onto the box at {pk:.1f} rad/s (full credit <= {LID_W_FULL:.0f}, 0 at "
                      f"{LID_W_ZERO:.0f}).")


def check_c5(ctx):
    tot, ev, parts = 0.0, {}, []
    for r in PIECES:
        ri = release_info(ctx, r)
        if ri is None:
            parts.append(f"{r}: not put in")
            ev[r] = None
            continue
        v = B.ramp(ri["above_rim_m"], RELEASE_FULL, RELEASE_ZERO)
        tot += v / len(PIECES)
        ev[r] = ri
        parts.append(f"{r}: let go {ri['above_rim_m'] * 100:+.0f} cm from the rim")
    return ItemResult(tot, ev, f"Toys lowered into the box, not tossed (CHOICE 4: let go <= {RELEASE_FULL * 100:.0f} cm "
                               f"above the rim, 0 at {RELEASE_ZERO * 100:.0f} cm): " + "; ".join(parts) + ".")


# ---- manipulation --------------------------------------------------------------------------------------------------
def check_x1(ctx):
    f = ctx.event("E2")
    q = lid_q(ctx)
    ql = lid_q_logged(ctx)
    mx = float(np.degrees(q.max()))
    if f is None:
        return ItemResult(0.0, {"max_deg": mx}, f"The lid was not opened to 60 deg by a hand (max {mx:.0f} deg).")
    agree = ql is None or abs(float(ql[f]) - float(q[f])) <= Q_AGREE
    return ItemResult(1.0, {"E2": f, "max_deg": mx, "logged_agrees": agree},
                      f"A hand opened the lid to 60 deg at {ctx.fmt_t(f)} (largest opening {mx:.0f} deg)" +
                      ("" if agree else "; note: the logged hinge angle disagrees with the lid's pose") + ".")


def mk_gate(role):
    def g(ctx):
        return ctx.event(EV_LIFT[role]) is not None, f"{EV_LIFT[role]} ({role} lifted in a hand) not detected"
    return g


def toy_in(ctx, role) -> tuple[float, str]:
    f = ctx.T - 1
    s = sc(ctx)
    ins = bool(inside(ctx, role)[f])
    rest = bool(supported(ctx, role)[f]) and not bool(body_touch(ctx, role)[f])
    ri = release_info(ctx, role)
    if not (ins and rest):
        return 0.0, f"{role} is not resting inside the box at the end" + ("" if ins else " (outside the interior)")
    if ri is None:
        return 0.0, f"{role} is inside the box but was never put in after a lift (E-event not detected)"
    if ri["dropped"]:
        return DROP_FACTOR, f"{role} is inside, but was thrown in from outside the opening (half; CHOICE 4)"
    return 1.0, f"{role} rests inside the box, let go by hand over the opening"


def mk_toy_check(role):
    def check(ctx):
        v, txt = toy_in(ctx, role)
        return ItemResult(v, {"score": v}, f"At the end: {txt}.")
    return check


def gate_e2(ctx):
    return ctx.event("E2") is not None, "E2 (lid opened by a hand) not detected"


def check_x5(ctx):
    q = lid_q(ctx)
    f = ctx.T - 1
    e9 = ctx.event("E9")
    closed = float(q[f]) < CLOSED_MAX
    ql = lid_q_logged(ctx)
    agree = ql is None or abs(float(ql[f]) - float(q[f])) <= Q_AGREE
    ok = closed and e9 is not None and agree
    note = (f"At the end the lid is at {np.degrees(q[f]):.1f} deg (closed < {np.degrees(CLOSED_MAX):.0f})" +
            ("" if e9 is not None else "; it was not closed by a hand after the last toy went in (E9 not detected)") +
            ("" if agree else "; the logged hinge angle disagrees with the lid's pose") + ".")
    return ItemResult(float(ok), {"end_deg": float(np.degrees(q[f])), "E9": e9, "agree": agree}, note)


def gate_all(ctx):
    miss = [EV_LIFT[r] for r in PIECES if ctx.event(EV_LIFT[r]) is None] + ([] if ctx.event("E2") else ["E2"])
    return not miss, f"not every toy lifted / lid opened ({', '.join(miss)} not detected)"


def check_x6(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    vals = {r: toy_in(ctx, r)[0] for r in PIECES}
    lid = check_x5(ctx).score >= 1.0
    hands_off = not bool(ctx.ct.c(body(ctx), [s.ent[r] for r in PIECES] + [s.e_lid])[f])
    ok = all(v > 0.0 for v in vals.values()) and lid and hands_off       # CHOICE 4: in, however it was let go
    bad = [r for r, v in vals.items() if v <= 0.0]
    return ItemResult(float(ok), {"toys": vals, "lid_closed": lid, "hands_off": hands_off},
                      "All toys in the box, lid closed, hands off." if ok else "Not finished: " + "; ".join(
                          ([f"not fully in: {', '.join(bad)}"] if bad else []) + ([] if lid else ["lid not closed"]) +
                          ([] if hands_off else ["a hand still on a toy or the lid"])) + ".")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Lid opened before the toys go in, closed after; each toy picked up before put in", 4,
         check_m1),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, check_m2, multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_m3),
    Item("M4", "motion", "Hands", "Each toy is carried in one smooth movement (no stop-go)", 5, check_m4),
    Item("M5", "motion", "Wrist", "The hand reaches directly", 2, check_m5),
    Item("M6", "motion", "Body", "Physically plausible human motion", 4, check_m6, multiplier="progress"),
    Item("M7", "motion", "Hands", "\"Both hands return to their original position\"", 4, check_m7, gate=gate_any_set,
         gate_label="E2 or a put-in"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "Each toy is carried in the hand to the box", 6, check_c1),
    Item("C2", "contact", "Thumb", "Each toy is grasped with the thumb opposing the fingers", 6, check_c2),
    Item("C3", "contact", "Hand", "The lid is lifted \"by its front lip\"", 4, check_c3),
    Item("C4", "contact", "Lid", "The lid is closed \"gently\"", 4, check_c4),
    Item("C5", "contact", "Toys", "Each toy is \"lowered into\" the box, not thrown", 4, check_c5),
    Item("C6", "contact", "All links", "Only the hands touch the toys and the lid, and nothing else is touched", 6,
         check_c6, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Lid", "\"Lift the bin lid\" (open >= 60 deg, by a hand)", 6, check_x1),
    Item("X2", "manipulation", "Plush", "The plush toy is inside the bin", 8, mk_toy_check("plush"),
         gate=mk_gate("plush"), gate_label="E3"),
    Item("X3", "manipulation", "Block", "The left block is inside the bin", 8, mk_toy_check("block_a"),
         gate=mk_gate("block_a"), gate_label="E5"),
    Item("X4", "manipulation", "Block", "The right block is inside the bin", 8, mk_toy_check("block_b"),
         gate=mk_gate("block_b"), gate_label="E7"),
    Item("X5", "manipulation", "Lid", "\"Close the lid\"", 8, check_x5, gate=gate_e2, gate_label="E2"),
    Item("X6", "manipulation", "Bin", "\"All toys in the bin; lid closed\" (the row's success criterion)", 7, check_x6,
         gate=gate_all, gate_label="E2, E3, E5, E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="toys_in_lidded_bin", title="Put toys into a lidded toy bin", items=list(ITEMS),
                  events=list(EVENTS))
