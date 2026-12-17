"""microwave_leftovers rubric (DRAFT): tasks/microwave_leftovers/source/rubric.md implemented on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Scene numbers (door hinge and size, keys, latch play, turntable,
cavity) are read from log.constants (hoigenbench/sim/objects/microwave.py); every threshold is labelled in
source/rubric.md section 5. The bowl's carry analysis is set_place_setting's; the key-press re-check is
tv_remote's. Judgment calls (# CHOICE) match rubric.md:
  1. The oven's logged state is not trusted alone: "door released" needs the latch to drop at a valid press of the
     door key (a hand link on it, nothing else); the door angle is recomputed from the door's logged pose; "started"
     needs the running state to rise at a valid "1 min" press with the door shut (pose < 2 deg and latched) and the
     bowl inside the cavity.
  2. Either hand may do any step; the bowl may be picked up before the door is opened (held while opening).
  3. A key "press" is a new contact closure (the key's presses counter; fallback: its closed flag). Who pressed: the
     body links and other entities touching the key in the 0.15 s before the closure.
  4. The bowl counts as placed only when it rests on the turntable after a carry; let go > 3 cm above where it lands
     = dropped (half credit on X2).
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
PIECES = ("bowl",)
TIPS = tuple(h.distal(fg) for h in HANDS for fg in ("thumb", "index", "middle", "ring", "little"))

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
OBJ_TOUCH_N = 0.01           # chosen (drink_water CHOICE 10): object-object / object-furniture contacts
PRESS_WIN_S = 0.15           # chosen (as tv_remote): who touches a key in the 0.15 s before its closure
STATE_LAG = 3                # chosen (as tv_remote's E6): the logged state follows a press within 3 frames (60 Hz log)
OPEN_MIN = 70 * DEG          # chosen: the door open wide enough for a 16 cm bowl to pass its free edge comfortably
DOOR_SHUT = 2 * DEG          # chosen: the door "closed" (pose) within 2 deg (the latch play is 1 deg: microwave.py)
HAND_WIN_S = 1.0             # chosen: (CHOICE 1, superseded by CHOICE 5) a hand on the door in the second before
CROSS_WIN_S = 0.1            # chosen (CHOICE 5): an arm link on the door within 0.1 s of the crossing / latch ...
PUSH_FRAC = 0.5              # chosen (CHOICE 5): ... or on >= 50 % of the sweep that led to it
SWEEP_STILL = 0.2            # chosen (CHOICE 5): the sweep starts where the door last moved slower than 0.2 rad/s
CENTRE_FULL, CENTRE_ZERO = 0.045, 0.074   # chosen (v4): full <= 4.5 cm (the 12.2 cm bowl's edge >= 3 cm inside the 13.46 cm-radius plate), 0 at 7.4 cm (its edge at the plate rim)
UPRIGHT = 15 * DEG           # chosen: the bowl upright on the turntable
DROP_M = 0.03                # chosen: let go > 3 cm above where it lands = dropped (CHOICE 4)
DROP_FACTOR = 0.5            # chosen: a dropped bowl earns half of X2
DOOR_W_FULL, DOOR_W_ZERO = 3.0, 8.0     # chosen: door angular speed (rad/s) as it reaches the frame (< 5 deg)
DOOR_KEY_FULL, DOOR_KEY_ZERO = 15.0, 30.0   # derived / chosen: the door key's 5 N actuation x 2.5-3.9 (keystroke peaks,
                             # Armstrong et al. 1994, AIHA J 55:30-35, V as cited by tv_remote) ~ 12.5-19.5 N; 30 N chosen
MIN_KEY_FULL, MIN_KEY_ZERO = 8.0, 20.0      # derived / chosen: the 3 N key x 2.5 (Armstrong 1994) = 7.5 N; 20 N chosen
STOP_V, STOP_S = 0.02, 0.2   # chosen: a stop = the carrying wrist slower than 2 cm/s for >= 0.2 s ...
APPROACH_M = 0.03            # chosen: ... while the bowl is > 3 cm from where it touches down
IMPACT_FULL, IMPACT_ZERO = 0.25, 0.60   # chosen: bowl speed (m/s) at its touchdown, full <= 0.25, 0 at 0.6
CRUSH_FULL, CRUSH_ZERO = 25.0, 50.0     # chosen: peak hand force (N) on the 0.63 kg bowl while carried (unused here)
CARRY_TABLE_FRAC = 0.01      # chosen: the carried bowl touches a support on <= 1 % of its carry frames ...
CARRY_HELD_FRAC = 0.98       # chosen: ... and a hand touches it on >= 98 %
TIME_FULL, TIME_ZERO = 15.0, 30.0       # derived / chosen: one reach-grasp-carry-place cycle at <= 7.5 s (Alt Murphy
                             # et al. 2006 drinking sequence 6.84 +- 1.00 s, Table 2, V) + four reach-and-actuate
                             # movements (two presses, open, close) at <= 2 s each (chosen); 0 at twice that (chosen)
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
        objs = C["objects"]
        mw = next(k for k, v in objs.items() if v.get("kind") == "microwave")
        mc = objs[mw]
        self.mw = mw
        self.e_door, self.e_housing, self.e_tt = mc["entity"], mc["housing_entity"], mc["turntable_entity"]
        self.keys = {k: v["entity"] for k, v in mc["buttons"].items()}
        self.mw_ents = [self.e_door, self.e_housing, self.e_tt] + list(self.keys.values())
        self.housing_quat = np.asarray(mc["housing"]["quat"], float)
        self.tt_c = np.asarray(mc["turntable"]["centre_world"], float)
        self.tt_r = float(mc["turntable"]["radius"])
        self.cav_c = np.asarray(mc["cavity"]["centre_world"], float)
        self.cav_h = np.asarray(mc["cavity"]["half"], float)
        bowl = next(k for k, v in objs.items() if v.get("catalog") in ("bowl_covered_leftovers", "bowl_covered_small"))   # v2: small bowl
        self.name = {"bowl": bowl}
        self.ent = {"bowl": objs[bowl].get("entity", bowl)}
        lo, hi = (np.asarray(a, float) for a in objs[bowl]["aabb"])
        self.bowl_ctr = (lo + hi) / 2
        self.supports = [self.table, self.chair, self.floor] + self.mw_ents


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
    """The bowl touches a non-body entity (table, chair, floor, any part of the microwave)."""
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
        # v3 (2026-12-06): a two-hand hold (both palms on the bowl's sides, >= 1 link each) also
        # holds it; the hand with more links (ties: right) is named
        both = (out == 0) & (nr >= 1) & (nl >= 1)
        out[both & (nr >= nl)] = 1
        out[both & (nl > nr)] = 2
        return out
    return ctx.memo(("held_by", role), build)


def carried(ctx, role):
    """Held by a hand and touching nothing else (CHOICE 1)."""
    return ctx.memo(("carried", role), lambda: (held_by(ctx, role) > 0) & ~supported(ctx, role))


def tilt(ctx, role):
    return ctx.memo(("tilt", role), lambda: S.tilt(pose(ctx, role)[1]))


# ---- oven state ------------------------------------------------------------------------------------------------------
def extra(ctx, key):
    a = ctx.log.arrays.get(f"extra/{sc(ctx).mw}_{key}")
    return None if a is None else np.asarray(a, np.float64).reshape(ctx.T, -1)[:, 0]


def door_q(ctx) -> np.ndarray:
    """Door angle (rad) from the door's logged pose: its yaw relative to the housing, + = open (CHOICE 1)."""
    def build():
        s = sc(ctx)
        q = np.asarray(ctx.log.obj_pose(s.mw)[1], np.float64)
        xd = S.qrot(q, np.broadcast_to(np.array([1.0, 0, 0]), (ctx.T, 3)))
        xh = S.qrot(s.housing_quat, np.array([1.0, 0, 0]))
        yh = S.qrot(s.housing_quat, np.array([0.0, 1.0, 0]))
        return -np.arctan2(xd @ yh, xd @ xh)
    return ctx.memo("door_q", build)


def rises(a) -> list[int]:
    if a is None:
        return []
    b = a > 0.5
    return [int(f) for f in np.flatnonzero(b[1:] & ~b[:-1]) + 1]


def falls(a) -> list[int]:
    if a is None:
        return []
    b = a > 0.5
    return [int(f) for f in np.flatnonzero(~b[1:] & b[:-1]) + 1]


def press_frames(ctx, key) -> list[int]:
    pc = extra(ctx, f"btn_{key}_presses")
    if pc is not None:
        return [int(f) for f in np.flatnonzero(np.diff(pc) > 0.5) + 1]
    return rises(extra(ctx, f"btn_{key}_closed"))


def presses(ctx, key) -> list[dict]:
    """Every closure of the key with who pressed it (CHOICE 3)."""
    def build():
        s = sc(ctx)
        ent = s.keys[key]
        hands = set(RH.links) | set(LH.links)
        bd = set(body(ctx))
        nw = max(1, B.n_frames(PRESS_WIN_S, ctx.hz))
        out = []
        for f in press_frames(ctx, key):
            lo = max(0, f - nw)
            who = {}
            for e in ctx.log.meta["entity_names"]:
                if e == ent:
                    continue
                F = ctx.ct.force(e, ent)[lo:f + 1]
                if (F > (0.5 if e in bd else OBJ_TOUCH_N)).any():
                    who[e] = float(F.sum())
            h = {k: v for k, v in who.items() if k in hands}
            others = [k for k in who if k not in hands]
            presser = max(h, key=h.get) if h else None
            out.append({"frame": f, "t": float(ctx.t[f]), "presser": presser, "others": others,
                        "valid": bool(presser) and not others})
        return out
    return ctx.memo(("presses", key), build)


def hand_on_door(ctx):
    """(T,) a hand or forearm link on the door (CHOICE 5: closing the door with the forearm is common; C6 allows it)."""
    s = sc(ctx)
    arms = RH.links + LH.links + [RH.forearm, LH.forearm]
    return ctx.memo("hand_on_door", lambda: ctx.ct.c(arms, s.e_door))


def hand_before(ctx, f) -> bool:
    """CHOICE 5: an arm link on the door at the crossing / latch (+-0.1 s) or on >= 50 % of the sweep that led to it
    (the frames since the door last moved slower than 0.2 rad/s, at most 3 s): a 0.1 s tap no longer counts."""
    m = hand_on_door(ctx)
    w = B.n_frames(CROSS_WIN_S, ctx.hz)
    if m[max(0, f - w):f + w + 1].any():
        return True
    q = door_q(ctx)
    wq = np.abs(np.gradient(q) * ctx.hz)
    lo = max(0, f - B.n_frames(3.0, ctx.hz))
    k = np.flatnonzero(wq[lo:f + 1] < SWEEP_STILL)
    st = lo + int(k[-1]) if k.size else lo
    return B.frac(m[st:f + 1]) >= PUSH_FRAC if f > st else False


def bowl_inside(ctx):
    def build():
        s = sc(ctx)
        p, q = pose(ctx, "bowl")
        c = p + S.qrot(q, np.broadcast_to(s.bowl_ctr, (ctx.T, 3)))
        loc = S.qinvrot(np.broadcast_to(s.housing_quat, (ctx.T, 4)), c - s.cav_c)
        return np.all(np.abs(loc) <= s.cav_h, axis=1)
    return ctx.memo("bowl_inside", build)


# ---- events --------------------------------------------------------------------------------------------------------
def e_hand_up(ctx):
    z = sc(ctx).z_T
    return B.first_true((lpose(ctx, RH.palm)[0][:, 2] > z) | (lpose(ctx, LH.palm)[0][:, 2] > z))


def e_released(ctx):
    """The latch drops within STATE_LAG frames of a valid door-key press (CHOICE 1)."""
    lat = extra(ctx, "latched")
    fl = falls(lat)
    for p in presses(ctx, "door"):
        if p["valid"]:
            for f in fl:
                if 0 <= f - p["frame"] <= STATE_LAG:
                    return p["frame"]
    return None


def e_opened(ctx):
    e2 = ctx.event("E2")
    if e2 is None:
        return None
    q = door_q(ctx)
    up = np.flatnonzero((q[1:] >= OPEN_MIN) & (q[:-1] < OPEN_MIN)) + 1
    for f in up:
        if f > e2 and hand_before(ctx, int(f)):
            return int(f)
    return None


def lift_frame(ctx, role):
    return B.first_held(carried(ctx, role), ctx.hz, HOLD_S)


def on_turntable(ctx):
    s = sc(ctx)
    return ctx.memo("on_tt", lambda: oc(ctx, s.ent["bowl"], s.e_tt))


def set_frame(ctx, role, lift):
    if lift is None:
        return None
    p, q = pose(ctx, role)
    ok = ~body_touch(ctx, role) & on_turntable(ctx) & B.stationary(p, q, ctx.hz)
    return B.first_held(ok, ctx.hz, HOLD_S, lift + 1)


EV_LIFT = {"bowl": "E4"}
EV_SET = {"bowl": "E5"}


def e_closed(ctx):
    """After the placement (or the opening): the door shut (pose < 2 deg) with the latch rising within STATE_LAG frames,
    a hand on the door in the second before."""
    start = ctx.event("E5") if ctx.event("E5") is not None else ctx.event("E3")
    if start is None:
        return None
    q = door_q(ctx)
    lat = extra(ctx, "latched")
    for f in rises(lat):
        if f <= start:
            continue
        g = max(0, f - STATE_LAG)
        if (q[g:f + STATE_LAG + 1] < DOOR_SHUT).any() and hand_before(ctx, f):
            return f
    return None


def e_started(ctx):
    """A valid "1 min" press after E6 with the door shut and latched and the bowl inside, at which the running state
    rises within STATE_LAG frames (CHOICE 1)."""
    e6 = ctx.event("E6")
    if e6 is None:
        return None
    run, lat, q, ins = extra(ctx, "running"), extra(ctx, "latched"), door_q(ctx), bowl_inside(ctx)
    ru = rises(run)
    for p in presses(ctx, "min"):
        f = p["frame"]
        if not p["valid"] or f <= e6:
            continue
        if lat is None or lat[f] < 0.5 or q[f] >= DOOR_SHUT or not ins[f]:
            continue
        if any(0 <= r - f <= STATE_LAG for r in ru):
            return f
    return None


def home_mask(ctx, hand):
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    return (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz)


def e_home(ctx):
    evs = [ctx.event(e) for e in ("E2", "E3", "E5", "E6", "E7")]
    evs = [f for f in evs if f is not None]
    if not evs:
        return None
    return B.first_true(home_mask(ctx, RH) & home_mask(ctx, LH), max(evs) + 1)


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "Door released", e_released, "the latch drops at a door-key press made by a hand alone (re-checked)"),
    Event("E3", "Door opened", e_opened, "after E2: door angle (pose) >= 70 deg, a hand on the door in the second before"),
    Event("E4", "Bowl lifted", lambda ctx: lift_frame(ctx, "bowl"),
          "held by one hand (>= 2 links), touching nothing else, >= 0.2 s"),
    Event("E5", "Bowl on the turntable", lambda ctx: set_frame(ctx, "bowl", ctx.event("E4")),
          "after E4: resting still on the turntable, no body contact, >= 0.2 s"),
    Event("E6", "Door closed", e_closed, "after E5 (or E3): door < 2 deg and the latch re-engaged, a hand on the door "
                                         "in the second before"),
    Event("E7", "Oven started", e_started, "a '1 min' press by a hand alone, door shut and latched, bowl inside, at "
                                           "which the oven starts running (re-checked)"),
    Event("E8", "Hands home", e_home, "after the last of E2-E7: both wrists within 5 cm and 30 deg of t = 0, still"),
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
    ents = [s.ent[r] for r in PIECES] + s.mw_ents
    tr = B.first_true(ctx.ct.c(RH.links, ents) | ctx.ct.c(LH.links, ents))
    if on is None or tr is None or tr <= on:
        return ItemResult(0.0, {}, "No reach to the oven or the bowl (onset or first touch not detected).")
    hand = RH if bool(ctx.ct.c(RH.links, ents)[tr]) else LH
    p = lpose(ctx, hand.palm)[0][on:tr + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho, "hand": hand.side},
                      f"First reach to the oven or the bowl ({'right' if hand is RH else 'left'} hand): path / straight line = "
                      f"{rho:.2f} (full credit <= {PATH_FULL}, 0 at {PATH_ZERO}).")


def check_m6(ctx):
    s = sc(ctx)
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    bd = body(ctx)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    pen = HY.max_depth(ct, bd, [s.table, s.chair] + s.mw_ents + [s.ent[r] for r in PIECES])
    b = pen["depth"] <= 0.005
    sp = HY.self_penetration(ct, log)
    c = sp["depth"] <= 0.005
    vl, _ = HY.max_speed(lpose(ctx, LH.palm)[0], hz)
    vr, _ = HY.max_speed(lpose(ctx, RH.palm)[0], hz)
    vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
    d = max(vl, vr) <= 2.0 and vp <= 0.3
    on = onset_frame(ctx)
    ents = [s.ent[r] for r in PIECES] + s.mw_ents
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
    return any(ctx.event(e) is not None for e in ("E2", "E3", "E5", "E6", "E7")), "no step of the task detected"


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


def c5_violations(ctx):
    def build():
        s = sc(ctx)
        ct = ctx.ct
        bd = set(body(ctx))
        items = {s.ent[r] for r in PIECES} | set(s.mw_ents)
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
            allowed[l] = {s.e_housing, s.e_door}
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


def release_info(ctx) -> dict | None:
    f = ctx.event("E5")
    if f is None:
        return None
    # CHOICE 6: the release = the last frame a hand HELD the bowl (>= 2 links) before its first touchdown after the
    # last carried frame (a fingertip tap after landing no longer cancels a drop)
    c = carried(ctx, "bowl")
    kc = np.flatnonzero(c[:f + 1])
    lc = int(kc[-1]) if kc.size else 0
    sup = supported(ctx, "bowl")
    td = B.first_true(sup, lc + 1)
    td = f if td is None or td > f else td
    kh = np.flatnonzero(held_by(ctx, "bowl")[:td + 1] > 0)
    fr = int(kh[-1]) if kh.size else lc
    p = pose(ctx, "bowl")[0]
    h = float(p[fr, 2] - p[td, 2])
    held_at_td = fr >= td - 1
    return {"release": fr, "touchdown": td, "drop_m": h, "dropped": (not held_at_td) and h > DROP_M}


# ---- motion --------------------------------------------------------------------------------------------------------
def check_m1(ctx):
    E = ctx.events
    cons = [("E1", "E2"), ("E2", "E3"), ("E3", "E5"), ("E4", "E5"), ("E5", "E6"), ("E6", "E7"), ("E7", "E8")]
    out = [{"c": f"{a}<{b}", "holds": B.ev_lt(E[a], E[b])} for a, b in cons]
    fail = [o["c"] for o in out if not o["holds"]]
    n = sum(o["holds"] for o in out)
    return ItemResult(n / len(out), {"constraints": out},
                      f"{n}/{len(out)} order constraints hold" + (f"; failing: {', '.join(fail[:5])}" if fail else "") + ".")


def onset_frame(ctx):
    sp = np.maximum(B.lin_speed(lpose(ctx, RH.palm)[0], ctx.hz), B.lin_speed(lpose(ctx, LH.palm)[0], ctx.hz))
    return B.onset(sp, ctx.hz, ONSET_V, 0, None, ONSET_SUSTAIN_S)


def check_m3(ctx):
    e = ctx.event("E8")
    on = onset_frame(ctx)
    if e is None or on is None or ctx.event("E7") is None:
        return ItemResult(0.0, {}, "Not timed: the oven was not started and the hands not home (E7 / E8 not detected).")
    dur = float(ctx.t[e] - ctx.t[on])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"From movement onset ({ctx.t[on]:.2f} s) to both hands home took {dur:.1f} s (full credit <= "
                      f"{TIME_FULL:.0f} s; 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    c = carry(ctx, "bowl")
    if c is None:
        return ItemResult(0.0, {}, "The bowl was never carried (E4 not detected).")
    v = 1.0 if c["stops"] == 0 else (0.5 if c["stops"] == 1 else 0.0)
    return ItemResult(v, {"stops": c["stops"], "at": c["stop_t"]},
                      f"The carrying hand made {c['stops']} intermediate stop{'s' if c['stops'] != 1 else ''} (slower than "
                      f"2 cm/s for >= 0.2 s before the final 3 cm)" +
                      (f" at {', '.join(f'{t:.1f}' for t in c['stop_t'][:3])} s" if c["stops"] else "") +
                      " (full credit with none, half with one).")


# ---- contact -------------------------------------------------------------------------------------------------------
def first_valid(ctx, key, ev):
    f = ctx.event(ev)
    if f is None:
        return None
    return next((p for p in presses(ctx, key) if p["frame"] == f), None)


def mk_tip_check(key, ev, what):
    def check(ctx):
        p = first_valid(ctx, key, ev)
        if p is None:
            return ItemResult(0.0, {}, f"No valid press of the {what} key that took effect ({ev} not detected).")
        who = p["presser"]
        v, txt = (1.0, "a fingertip") if who in TIPS else (0.5, f"{who}, not a fingertip")
        return ItemResult(v, {"presser": who}, f"The {what} key was pressed at {p['t']:.2f} s with {txt}.")
    return check


def check_c3(ctx):
    s = sc(ctx)
    out, parts = [], []
    for key, ev, a, b in (("door", "E2", DOOR_KEY_FULL, DOOR_KEY_ZERO), ("min", "E7", MIN_KEY_FULL, MIN_KEY_ZERO)):
        p = first_valid(ctx, key, ev)
        if p is None:
            out.append(0.0)
            parts.append(f"{key} key: no effective press")
            continue
        nw = B.n_frames(0.3, ctx.hz)
        F = ctx.ct.force(list(RH.links) + list(LH.links), s.keys[key])[max(0, p["frame"] - nw):p["frame"] + nw + 1]
        pk = float(F.max()) if F.size else 0.0
        out.append(B.ramp(pk, a, b))
        parts.append(f"{key} key peak {pk:.1f} N (full <= {a:.0f}, 0 at {b:.0f})")
    return ItemResult(float(np.mean(out)), {"scores": out}, "Press forces: " + "; ".join(parts) + ".")


def check_c4(ctx):
    c = carry(ctx, "bowl")
    if c is None:
        return ItemResult(0.0, {}, "The bowl was never lifted in a hand (E4 not detected).")
    a = c["thumb"] and c["n_fingers"] >= 1
    b = c["support_frac"] <= CARRY_TABLE_FRAC and c["held_frac"] >= CARRY_HELD_FRAC and c["set"] is not None
    g = B.ramp(c["impact_mps"], IMPACT_FULL, IMPACT_ZERO) if c["impact_mps"] is not None else 0.0
    return ItemResult((a + b + g) / 3, {"thumb_opposition": a, "carried": b, "impact_mps": c["impact_mps"]},
                      f"Bowl picked up {'with' if a else 'without'} the thumb opposing the fingers; carried in the hand "
                      f"{'to the turntable' if b else 'with support contact or gaps'} (held {c['held_frac']:.0%}); "
                      + (f"{c['impact_mps']:.2f} m/s at touchdown (full <= {IMPACT_FULL}, 0 at {IMPACT_ZERO})."
                         if c["impact_mps"] is not None else "never touched down."))


def check_c5(ctx):
    e6 = ctx.event("E6")
    if e6 is None:
        return ItemResult(0.0, {}, "The door was not closed and latched by a hand (E6 not detected).")
    q = door_q(ctx)
    w = np.abs(np.gradient(q) * ctx.hz)
    k = np.flatnonzero(q[:e6 + 1] >= 5 * DEG)
    f5 = int(k[-1]) + 1 if k.size else e6
    pk = float(w[max(0, f5 - 3):f5 + 2].max())
    return ItemResult(B.ramp(pk, DOOR_W_FULL, DOOR_W_ZERO), {"omega_rad_s": pk},
                      f"The door reached the frame at {pk:.1f} rad/s (full credit <= {DOOR_W_FULL:.0f}, 0 at "
                      f"{DOOR_W_ZERO:.0f}).")


# ---- manipulation --------------------------------------------------------------------------------------------------
def check_x1(ctx):
    f = ctx.event("E3")
    mx = float(np.degrees(door_q(ctx).max()))
    if f is None:
        why = "the door was never released by its key" if ctx.event("E2") is None else \
            f"the door was released but never opened to 70 deg by a hand (max {mx:.0f} deg)"
        return ItemResult(0.0, {"max_deg": mx}, f"Door not opened: {why}.")
    return ItemResult(1.0, {"E3": f, "max_deg": mx}, f"Door released by its key and opened by hand to 70 deg at "
                                                    f"{ctx.fmt_t(f)} (largest opening {mx:.0f} deg).")


def gate_e4(ctx):
    return ctx.event("E4") is not None, "E4 (bowl lifted in a hand) not detected"


def bowl_goal(ctx) -> tuple[float, str, dict]:
    s = sc(ctx)
    f = ctx.T - 1
    p, q = pose(ctx, "bowl")
    c = p[f] + S.qrot(q[f], s.bowl_ctr)
    d = float(np.linalg.norm(c[:2] - s.tt_c[:2]))
    tl = float(S.tilt(q[f]))
    on = bool(on_turntable(ctx)[f])
    base = B.ramp(d, CENTRE_FULL, CENTRE_ZERO) * (on and tl <= UPRIGHT)
    ri = release_info(ctx)
    txt = (f"bowl centre {d * 100:.1f} cm from the turntable's centre (full <= {CENTRE_FULL * 100:.1f}, 0 at "
           f"{CENTRE_ZERO * 100:.1f}), {'on' if on else 'not on'} the turntable, tilt {np.degrees(tl):.0f} deg")
    if ri is None:
        return 0.0, txt + "; never set down on the turntable after a lift (E5 not detected)", {"dist_m": d}
    if ri["dropped"]:
        return base * DROP_FACTOR, txt + f"; let go {ri['drop_m'] * 100:.0f} cm above where it landed (dropped: half)", \
            {"dist_m": d, "dropped": True}
    return float(base), txt, {"dist_m": d, "dropped": False}


def check_x2(ctx):
    v, txt, ev = bowl_goal(ctx)
    return ItemResult(v, ev, f"At the end: {txt}.")


def gate_e3(ctx):
    return ctx.event("E3") is not None, "E3 (door opened by key and hand) not detected"


def gate_e5(ctx):
    """CHOICE 6: "door closed" means something only after the door was opened (E3) AND the bowl set inside (E5): open +
    close with the bowl left out paid 39.6."""
    miss = [e for e in ("E3", "E5") if ctx.event(e) is None]
    return not miss, f"{' and '.join(miss)} not detected (door opened by key and hand / bowl on the turntable)"


def check_x3(ctx):
    f = ctx.T - 1
    q = door_q(ctx)
    lat = extra(ctx, "latched")
    shut = float(q[f]) < DOOR_SHUT and lat is not None and lat[f] > 0.5
    ok = shut and ctx.event("E6") is not None
    return ItemResult(float(ok), {"end_deg": float(np.degrees(q[f])), "latched": bool(lat is not None and lat[f] > 0.5)},
                      f"At the end the door is at {np.degrees(q[f]):.1f} deg and {'latched' if lat is not None and lat[f] > 0.5 else 'not latched'}"
                      + ("" if ctx.event("E6") is not None else "; it was not closed by a hand after the bowl went in "
                                                                 "(E6 not detected)") + ".")


def check_x4(ctx):
    f = ctx.T - 1
    run = extra(ctx, "running")
    e7 = ctx.event("E7")
    on = run is not None and run[f] > 0.5
    ok = e7 is not None and on and float(door_q(ctx)[f]) < DOOR_SHUT and bool(bowl_inside(ctx)[f])
    why = []
    if e7 is None:
        why.append("never started by a valid '1 min' press with the door shut and the bowl inside")
    if not on:
        why.append("not running at the end")
    return ItemResult(float(ok), {"E7": e7, "running_end": on},
                      "The oven was started with the bowl inside and is running at the end." if ok else
                      "The oven is not running as required: " + "; ".join(why or ["door open or bowl outside at the end"]) + ".")


def gate_e7(ctx):
    return ctx.event("E7") is not None, "E7 (oven started) not detected"


def check_x5(ctx):
    n = len(presses(ctx, "min"))
    ns = len(presses(ctx, "stop"))
    v = (1.0 if n == 1 else (0.5 if n == 2 else 0.0)) * (1.0 if ns == 0 else 0.0)
    return ItemResult(v, {"min_presses": n, "stop_presses": ns},
                      f"'1 min' pressed {n} time{'s' if n != 1 else ''} (full credit once, half twice), 'stop' {ns} "
                      f"time{'s' if ns != 1 else ''} (none expected).")


def check_x6(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    b = bowl_goal(ctx)[0] >= 1.0
    d = check_x3(ctx).score >= 1.0
    r = check_x4(ctx).score >= 1.0
    off = not bool(ctx.ct.c(body(ctx), s.mw_ents + [s.ent["bowl"]])[f])
    ok = b and d and r and off
    return ItemResult(float(ok), {"bowl": b, "door": d, "running": r, "hands_off": off},
                      "Bowl centred inside, door latched, oven running, hands off." if ok else "Not finished: " + ", ".join(
                          k for k, v in (("bowl not centred", not b), ("door not latched", not d),
                                         ("not running", not r), ("a hand still on the oven or bowl", not off)) if v) + ".")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Steps in the order the text needs (release, open, place, close, start)", 4, check_m1),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, check_m2, multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_m3),
    Item("M4", "motion", "Hand", "The bowl is carried in one smooth movement (no stop-go)", 5, check_m4),
    Item("M5", "motion", "Wrist", "The hand reaches directly", 2, check_m5),
    Item("M6", "motion", "Body", "Physically plausible human motion", 4, check_m6, multiplier="progress"),
    Item("M7", "motion", "Hands", "\"Both hands return to their original position\"", 4, check_m7, gate=gate_any_set,
         gate_label="a task step"),
    # ---- Contact (30)
    Item("C1", "contact", "Fingertip", "The door-release button is pressed \"with the index finger\"", 5,
         mk_tip_check("door", "E2", "door-release")),
    Item("C2", "contact", "Fingertip", "The \"1 min\" button is pressed \"with the index finger\"", 5,
         mk_tip_check("min", "E7", "'1 min'")),
    Item("C3", "contact", "Fingertip", "Person-like key-press forces", 4, check_c3),
    Item("C4", "contact", "Hand", "The bowl is picked up by its rim, carried in the hand, \"set down gently\"", 6,
         check_c4),
    Item("C5", "contact", "Door", "The door is closed \"without slamming it\"", 4, check_c5),
    Item("C6", "contact", "All links", "Only the hands touch the oven and the bowl, and nothing else is touched", 6,
         check_c6, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Door", "\"Press the door button to open it\" (released, opened >= 70 deg)", 6, check_x1),
    Item("X2", "manipulation", "Bowl", "\"Bowl centered\" on the turntable", 12, check_x2, gate=gate_e4, gate_label="E4"),
    Item("X3", "manipulation", "Door", "\"Door closed\" (latched)", 8, check_x3, gate=gate_e5, gate_label="E3&E5"),
    Item("X4", "manipulation", "Oven", "\"Microwave running\" (started by the 1 min button, bowl inside)", 10, check_x4),
    Item("X5", "manipulation", "Keypad", "The 1-minute button pressed once (no stop)", 4, check_x5, gate=gate_e7,
         gate_label="E7"),
    Item("X6", "manipulation", "Scene", "\"Bowl centered inside; door closed; microwave running\", hands off", 5, check_x6,
         gate=gate_e7, gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="microwave_leftovers", title="Microwave a bowl of leftovers", items=list(ITEMS),
                  events=list(EVENTS))
