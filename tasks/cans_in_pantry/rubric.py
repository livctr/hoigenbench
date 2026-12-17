"""cans_in_pantry rubric (ADL-076 "Put canned goods in the pantry"; text.md, source/rubric.md). Built on the task kit
(hoigenbench.taskkit.rubric as K). Seated: open the tabletop pantry's door, take the three cans out of the tote one at a
time, stand each upright on the shelf with its label facing out, close the door, hands home.

100 = Motion 25 + Contact 30 + Manipulation 45. Chain policy: each can's item (X2-X4) stands alone (a can on the shelf
counts whether or not the others made it); the label item X5 only counts cans on the shelf; the door items stand alone
(X1 opened, X6 closed after it was opened); X7 is the row's success criterion (all of it at the end). Manner items
(grip band, carry smoothness, gentle door, set down not dropped, no pushing) score whenever their action happened and
never gate an event. Hygiene items take the progress multiplier; the return home is gated, so doing nothing scores 0.

Scene numbers (the cabinet's carcass, hinge and handle; the tote; the cans' label axis) come from the constants;
thresholds are labelled (source/rubric.md section 5).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
CANS = ("can_a", "can_b", "can_c")
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) ------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): lifted = 3 cm over its start, off every support
OPEN_MIN = 45 * DEG           # derived: at 45 deg the 0.30 m door's free edge is 0.21 m in front of the hinge, at x
                              # -0.06; 4 cm in front of the opening the leaf is at x -0.23, so a can carried in from the
                              # tote (on the right) passes clear (source/rubric.md section 5)
CLOSED_MAX = 3 * DEG          # chosen (as toys_in_lidded_bin): "closed" = within 3 deg of shut
HAND_WIN_S = 1.0              # chosen (superseded by CROSS_WIN_S / PUSH_FRAC; kept for notes)
CROSS_WIN_S = 0.1             # chosen (as toys_in_lidded_bin): an arm link on the door within 0.1 s
PUSH_FRAC = 0.5               # chosen: ... or on >= 50 % of the sweep that led to the crossing
SWEEP_STILL = 0.2             # chosen: the sweep starts where the door last moved slower than 0.2 rad/s
Q_AGREE = 3 * DEG             # chosen: the logged hinge angle and the pose-derived angle agree within 3 deg
UPRIGHT_DEG = 10.0            # chosen: "upright" = the can's axis within 10 deg of vertical
LABEL_DEG = 45.0              # chosen: the label within 45 deg of the cabinet's outward normal (text.md reading 5)
SHELF_DZ = (-0.005, 0.010)    # chosen: the can's base within -5 / +10 mm of the shelf top (standing on it, not on a can)
DROP_M = 0.03                 # chosen (as toys_in_lidded_bin): let go > 3 cm above where it lands = dropped
DROP_FACTOR = 0.5             # chosen: a dropped can earns half of its item
TIME_FULL, TIME_ZERO = 30.0, 60.0      # chosen (estimate of a person's time ~15 s: open 2 s + 3 cans x 3-4 s incl. the
                                       # label turn + close 1.5 s; full credit at 2x, 0 at 4x; source/rubric.md M3)
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (grip-load v2, Flanagan & Wing 1997 two-digit GF/LF) /
                                       # chosen 0-points 2.0 and 12.0 (as the template)
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # placeholder (as the kit's check_smoothness; as drink_water)
HELD_FRAC = 0.95              # chosen (as the template): the grasp holds on >= 95 % of the carry frames ...
SUPPORT_FRAC = 0.01           # chosen: ... and the can touches a support on <= 1 % before its final touchdown
DOOR_W_FULL, DOOR_W_ZERO = 2.0, 5.0    # chosen: the door's angular speed when it reaches shut (rad/s; 2 rad/s = the free
                                       # edge at 0.6 m/s)
PUSH_FULL, PUSH_ZERO = 0.01, 0.03      # chosen: the can moves <= 1 cm between the reach's start (after the
                                       # previous can's release) and its grasp
TOTE_MOVE_M = 0.05            # chosen: the tote "stays in place" = moved < 5 cm
TOTE_TILT_DEG = 10.0          # chosen: ... and tilted < 10 deg
PATH_FULL, PATH_ZERO = 1.6, 2.5        # chosen (as tv_remote M6 / the kit): wrist path / straight line
ALLOWED_EXTRA_FOREARM = ["pantry_mount:top"]   # chosen: a forearm may rest on the cabinet's shelf edge while placing


# ---- scene ----------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.z_T = float(C["table"]["z_top"])
        self.pantry = next(k for k, v in obj.items() if v.get("fixture") == "cabinet_door")
        pc = obj[self.pantry]
        self.e_door = pc["moving"]["entity"]
        self.e_mount = pc["mount"]["entity"]
        self.door_ents = [self.e_door, pc["entity"]]
        j = pc["joint"]
        self.axis = np.asarray(j["axis_world"], float)
        self.q_key = f"{self.pantry}_q"
        self.h0_quat = np.asarray(pc["handle_pose0"]["quat"], float)
        mb = pc["mount"]["box_world"]
        self.m_c = np.asarray(mb["centre"], float)
        self.m_h = np.asarray(mb["half"], float)
        self.m_R = np.asarray(S.qmat(np.asarray(mb["quat"], float)), float).reshape(3, 3)
        self.out_n = np.asarray(pc["mount"]["front_normal_world"], float)
        self.panel = float((pc.get("params") or {}).get("panel", 0.015))
        self.tote = next(k for k, v in obj.items() if v.get("kind") == "tote")
        self.can_r = {c: float(obj[c].get("radius", 0.033)) for c in CANS}
        self.front = {c: np.asarray(obj[c].get("front_axis", [1, 0, 0]), float) for c in CANS}


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def supports(ctx, can) -> list[str]:
    s = sc(ctx)
    return ["table", s.e_mount, s.tote] + [e for c in CANS if c != can for e in K.obj_entities(ctx, c)]


# ---- the door -------------------------------------------------------------------------------------------------------
def door_q(ctx) -> np.ndarray:
    """Door angle (rad, + = open) from the handle's logged pose: the turn of the handle frame's x axis about the hinge
    axis since the closed pose (a tampered joint signal earns nothing)."""
    def build():
        s = sc(ctx)
        _, q = K.obj_pose(ctx, s.pantry)
        x0 = S.qrot(s.h0_quat, np.array([1.0, 0.0, 0.0]))
        x = S.qrot(q, np.broadcast_to(np.array([1.0, 0.0, 0.0]), (ctx.T, 3)))
        return np.arctan2(np.cross(x0, x) @ s.axis, x @ x0)
    return ctx.memo("door_q", build)


def door_q_ok(ctx) -> np.ndarray:
    """(T,) the logged hinge angle agrees with the pose-derived one (or is absent)."""
    ql = K.extra(ctx, sc(ctx).q_key)
    return np.ones(ctx.T, bool) if ql is None else np.abs(ql - door_q(ctx)) <= Q_AGREE + 2 * DEG


def hand_on_door(ctx) -> np.ndarray:
    """(T,) a hand or forearm link on the door (shutting it with the forearm is a manner,
    C3 judges it)."""
    arms = K.hand("R").links + K.hand("L").links + K.body_group("forearms")
    return ctx.memo("hand_on_door", lambda: K.touching(ctx, arms, sc(ctx).door_ents))


def hand_before(ctx, f) -> bool:
    """An arm link on the door at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (the frames since it
    last moved slower than SWEEP_STILL, at most 3 s): a 0.1 s tap before the sweep does not count."""
    m = hand_on_door(ctx)
    w = B.n_frames(CROSS_WIN_S, ctx.hz)
    if m[max(0, f - w):f + w + 1].any():
        return True
    v = np.abs(np.gradient(door_q(ctx)) * ctx.hz)
    lo = max(0, f - B.n_frames(3.0, ctx.hz))
    k = np.flatnonzero(v[lo:f + 1] < SWEEP_STILL)
    st = lo + int(k[-1]) if k.size else lo
    return B.frac(m[st:f + 1]) >= PUSH_FRAC if f > st else False


def e_open(ctx):
    """First upward crossing of OPEN_MIN with a hand on the door in the second before."""
    q, ok = door_q(ctx), door_q_ok(ctx)
    up = np.flatnonzero((q[1:] >= OPEN_MIN) & (q[:-1] < OPEN_MIN)) + 1
    for f in up:
        if ok[f] and hand_before(ctx, int(f)):
            return int(f)
    return None


def e_closed(ctx):
    """After E2 and the last can set on the shelf: a downward crossing into q < CLOSED_MAX held >= 0.2 s, with a hand on
    the door in the second before."""
    e2 = ctx.event("E2")
    if e2 is None:
        return None
    sets = [ctx.event(EV_SET[c]) for c in CANS]
    start = max([e2] + [f for f in sets if f is not None]) + 1
    q = door_q(ctx)
    held = B.held_for(q < CLOSED_MAX, ctx.hz, HOLD_S)
    down = np.flatnonzero((q[1:] < CLOSED_MAX) & (q[:-1] >= CLOSED_MAX)) + 1
    for f in down:
        if f >= start and held[f] and door_q_ok(ctx)[f] and hand_before(ctx, int(f)):
            return int(f)
    return None


# ---- the cans -------------------------------------------------------------------------------------------------------
def lifted(ctx, can) -> np.ndarray:
    return K.lifted(ctx, can, LIFT_M, supports=supports(ctx, can))


def held_by(ctx, can) -> np.ndarray:
    """(T,) 1 = held up by the right hand alone, 2 = by the left hand alone (grasp: thumb opposing >= 2 fingers), 0 =
    neither."""
    def build():
        out = np.zeros(ctx.T, int)
        lf = lifted(ctx, can)
        for k, side in ((1, "R"), (2, "L")):
            m = K.grasped_by(ctx, side, can).holds & K.only_hand_touches(ctx, side, can) & lf
            out[(out == 0) & m] = k
        return out
    return ctx.memo(("held_by", can), build)


def on_shelf(ctx, can) -> np.ndarray:
    """(T,) the can's base centre inside the cabinet's interior footprint, its base on the shelf top (+-), upright."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, can)
        r = s.can_r[can]
        loc = (p - s.m_c) @ s.m_R
        hx, hy, hz = s.m_h
        inx = np.abs(loc[:, 0]) <= hx - s.panel - r + 0.005
        iny = (loc[:, 1] >= -hy) & (loc[:, 1] <= hy - s.panel - r + 0.005)
        zs = -hz + s.panel
        inz = (loc[:, 2] >= zs + SHELF_DZ[0]) & (loc[:, 2] <= zs + SHELF_DZ[1])
        up = K.tilt(ctx, can) <= UPRIGHT_DEG * DEG
        return inx & iny & inz & up
    return ctx.memo(("on_shelf", can), build)


def hands_off(ctx, can) -> np.ndarray:
    return ctx.memo(("hands_off", can),
                    lambda: ~K.touching(ctx, K.hand("R").links + K.hand("L").links, K.obj_entities(ctx, can)))


def label_out(ctx, can) -> np.ndarray:
    """(T,) the label's direction (front_axis in the can frame), projected on the floor, within LABEL_DEG of the
    cabinet's outward normal."""
    def build():
        s = sc(ctx)
        _, q = K.obj_pose(ctx, can)
        a = S.qrot(q, np.broadcast_to(s.front[can], (ctx.T, 3)))[:, :2]
        n = s.out_n[:2] / np.linalg.norm(s.out_n[:2])
        c = (a @ n) / np.maximum(np.linalg.norm(a, axis=-1), 1e-9)
        return c >= np.cos(LABEL_DEG * DEG)
    return ctx.memo(("label", can), build)


EV_LIFT = {"can_a": "E3", "can_b": "E5", "can_c": "E7"}
EV_SET = {"can_a": "E4", "can_b": "E6", "can_c": "E8"}


def mk_lift(can):
    return K.ev(lambda c: held_by(c, can) > 0, hold_s=HOLD_S)


def mk_set(can):
    return K.ev(lambda c: on_shelf(c, can) & K.still(c, can) & hands_off(c, can), after=EV_LIFT[can], hold_s=HOLD_S)


def e_hand_up(ctx):
    z = ctx.memo("z_up", lambda: np.maximum(K.link_pose(ctx, K.hand("R").palm)[0][:, 2],
                                            K.link_pose(ctx, K.hand("L").palm)[0][:, 2]))
    return B.first_true(z > sc(ctx).z_T)


def last_action(ctx):
    fs = [ctx.event(e) for e in ("E9",) + tuple(EV_SET.values())]
    fs = [f for f in fs if f is not None]
    return max(fs) if fs else None


def e_home(ctx):
    f = last_action(ctx)
    if f is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), f)


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "Door opened", e_open, "door angle (from the handle's pose) crosses 45 deg with a hand on the door in "
                                      "the second before"),
    Event("E3", "Can A lifted", mk_lift("can_a"), "held up >= 3 cm, off every support, by one hand alone (thumb "
                                                  "opposing >= 2 fingers), >= 0.2 s"),
    Event("E4", "Can A on the shelf", mk_set("can_a"), "after E3: upright on the shelf inside the cabinet, still, no "
                                                       "hand on it, >= 0.2 s"),
    Event("E5", "Can B lifted", mk_lift("can_b"), "as E3"),
    Event("E6", "Can B on the shelf", mk_set("can_b"), "after E5: as E4"),
    Event("E7", "Can C lifted", mk_lift("can_c"), "as E3"),
    Event("E8", "Can C on the shelf", mk_set("can_c"), "after E7: as E4"),
    Event("E9", "Door closed", e_closed, "after E2 and the last can on the shelf: door < 3 deg for >= 0.2 s, a hand on "
                                        "the door in the second before"),
    Event("E10", "Hands home", e_home, "after the last of E4 / E6 / E8 / E9: both wrists within 5 cm and 30 deg of t = 0"),
]


# ---- per-can analysis -----------------------------------------------------------------------------------------------
def carry(ctx, can) -> dict | None:
    """The can's carry: the lifting hand, the lift start (the held run before E_lift), the set event, the final
    touchdown, the release frame and drop height."""
    def build():
        f0 = ctx.event(EV_LIFT[can])
        if f0 is None:
            return None
        hb = held_by(ctx, can)
        side = "R" if hb[f0] == 1 else "L"
        st = f0
        while st > 0 and hb[st - 1] > 0:
            st -= 1
        f1 = ctx.event(EV_SET[can])
        out = {"lift": f0, "start": st, "side": side, "set": f1, "release": None, "drop_m": None}
        if f1 is not None:                             # the release = the end of the grasp before the
            kh = np.flatnonzero(hb[:f1 + 1] > 0)           # first touchdown after the last held frame (a fingertip tap
            lh = int(kh[-1]) if kh.size else f0           # after the landing does not move it)
            sup = K.touching(ctx, K.obj_entities(ctx, can), supports(ctx, can), threshold=K.OBJ_TOUCH_N)
            td = B.first_true(sup, lh + 1)
            td = f1 if td is None or td > f1 else td
            g = K.grasped_by(ctx, side, can).holds
            kg = np.flatnonzero(g[:td + 1])
            fr = int(kg[-1]) if kg.size else lh
            p, _ = K.obj_pose(ctx, can)
            out["release"], out["drop_m"] = fr, float(p[fr, 2] - p[f1, 2])
        return out
    return ctx.memo(("carry", can), build)


def per_can(ctx, fn, what: str) -> ItemResult:
    scores, notes, ev = [], [], {}
    for c in CANS:
        s_, n_ = fn(ctx, c)
        scores.append(s_)
        notes.append(f"{c}: {n_}")
        ev[c] = s_
    return ItemResult(float(np.mean(scores)), ev, f"{what}: " + "; ".join(notes) + ".")


# ---- motion checks --------------------------------------------------------------------------------------------------
def first_onset(ctx):
    fe = ctx.event("E10")
    fs = [K.onset(ctx, s_, 0, fe) for s_ in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def check_m3(ctx):
    fe, fs = ctx.event("E10"), first_onset(ctx)
    if fe is None or fs is None:
        return ItemResult(0.0, {}, "Not timed: " + ("the hands never returned home (E10)." if fe is None
                                                     else "no movement onset."))
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (first hand movement at {ctx.t[fs]:.2f} s to hands home; "
                      f"full credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    def one(ctx, c):
        cr = carry(ctx, c)
        if cr is None or cr["set"] is None:
            return 0.0, "not carried to the shelf"
        ld = K.ldlj(ctx, cr["side"], cr["start"], cr["release"])
        if ld is None or not np.isfinite(ld):
            return 0.0, "carry too short to judge"
        return float(np.clip((ld - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), f"LDLJ {ld:.1f}"
    return per_can(ctx, one, f"Carry smoothness (wrist LDLJ, full >= {LDLJ_FULL}, 0 at {LDLJ_ZERO})")


def first_lift(ctx):
    fs = [(ctx.event(EV_LIFT[c]), c) for c in CANS]
    fs = [x for x in fs if x[0] is not None]
    return min(fs) if fs else None


def check_m6(ctx):
    fl = first_lift(ctx)
    if fl is None:
        return ItemResult(0.0, {}, "No can lifted: no reach to judge.")
    cr = carry(ctx, fl[1])
    side = cr["side"]
    g = K.grasped_by(ctx, side, fl[1]).holds
    fe = cr["start"]
    while fe > 0 and g[fe - 1]:                                      # back to where the grasp closed
        fe -= 1
    fs = K.onset(ctx, side, ctx.event("E2") or 0, fe)
    if fs is None or fe <= fs:
        return ItemResult(0.0, {}, "No reach onset found before the first grasp.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:fe + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"Reach to the first can ({fl[1]}, {side} hand): path / straight line = {rho:.2f} (full credit "
                      f"<= {PATH_FULL}, 0 at {PATH_ZERO}).")


def gate_any_set(ctx):
    ok = any(ctx.event(EV_SET[c]) is not None for c in CANS)
    return ok, "no can was stood on the shelf (E4 / E6 / E8)"


def check_m7(ctx):
    f = ctx.event("E10")
    if f is not None:
        return ItemResult(1.0, {"t": float(ctx.t[f])}, f"Both hands back at their start pose at {ctx.fmt_t(f)}.")
    res = [K.check_home(s)(ctx) for s in SIDES]
    sc_ = float(np.mean([r.score for r in res]))
    return ItemResult(sc_, {}, "Hands home: " + " ".join(r.note for r in res))


# ---- contact checks -------------------------------------------------------------------------------------------------
def check_c1(ctx):
    def one(ctx, c):
        cr = carry(ctx, c)
        if cr is None:
            return 0.0, "never lifted in a grasp"
        if cr["set"] is None:
            return 0.0, "lifted but never stood on the shelf"
        sl = ctx.window(EV_LIFT[c], EV_SET[c], a_open=True, b_open=True)
        if sl is None:
            return 1.0, "lifted and set at once"
        rel = cr["release"]                                  # the end of the grasp
        g = K.grasped_by(ctx, cr["side"], c).holds
        held = B.frac(g[cr["lift"]:rel - 1]) if rel > cr["lift"] + 2 else 1.0
        sup = K.carry_touch_frac(ctx, c, EV_LIFT[c], EV_SET[c], supports=supports(ctx, c)) or 0.0
        return ((held >= HELD_FRAC) + (sup <= SUPPORT_FRAC)) / 2, f"held {held:.0%} of the carry, on a support " \
                                                                f"{sup:.1%} before its final touchdown"
    return per_can(ctx, one, f"Carried in the hand (held >= {HELD_FRAC:.0%}, support <= {SUPPORT_FRAC:.0%})")


def check_c2(ctx):
    def one(ctx, c):
        cr = carry(ctx, c)
        if cr is None:
            return 0.0, "never held up"
        g = K.grip_load(ctx, cr["side"], c)
        if g["ratio"] is None:
            return 0.0, "grip not measured"
        return K.band(g["ratio"], *GRIP_BAND), f"grip / load {g['ratio']:.1f}"
    return per_can(ctx, one, f"Grip in the human range (full {GRIP_BAND[1]}-{GRIP_BAND[2]}, 0 below {GRIP_BAND[0]} or "
                             f"above {GRIP_BAND[3]})")


def allowed(ctx) -> dict:
    s = sc(ctx)
    cans = [e for c in CANS for e in K.obj_entities(ctx, c)]
    hand_ok = cans + s.door_ents + [s.e_mount, s.tote, "table:top"]
    return {**K.ALLOWED_SEATED, "R_hand": hand_ok, "L_hand": hand_ok,
            "forearms": ["table:top"] + ALLOWED_EXTRA_FOREARM}


def check_c3(ctx):
    return K.check_allowed_contacts(allowed(ctx))(ctx)


REBOUND_FAR = 15 * DEG          # chosen: "far from closed" = 15 deg (5 x the closed band); a part
                                # that rebounds less than this off its stop is still in the same closing


def slam_lo(q, f: int, band: float, far: float, pre_n: int) -> int:
    """The closing-speed window opens `pre_n` frames before the FIRST entry into
    the closed band since the part was last >= `far` from closed, not before the final entry. A slam that rebounds out
    of the band and is then closed gently is still read."""
    k = np.flatnonzero(q[:f + 1] >= far)
    if not k.size:                                # never far from closed: the final entry, as before
        return max(0, f - pre_n)
    s0 = int(k[-1])
    e = np.flatnonzero(q[s0:f + 1] < band)
    return max(0, (s0 + int(e[0]) if e.size else f) - pre_n)


def check_c4(ctx):
    f = ctx.event("E9")
    if f is None:
        return ItemResult(0.0, {}, "The door was not closed by a hand (E9 not detected).")
    q = door_q(ctx)
    lo = slam_lo(q, f, CLOSED_MAX, REBOUND_FAR, B.n_frames(0.3, ctx.hz))
    w = np.abs(np.gradient(q) * ctx.hz)[lo:f + 1]
    wmax = float(w.max()) if w.size else 0.0
    return ItemResult(B.ramp(wmax, DOOR_W_FULL, DOOR_W_ZERO), {"w_max": wmax},
                      f"Door speed as it shut: {wmax:.2f} rad/s (full credit <= {DOOR_W_FULL}, 0 at {DOOR_W_ZERO}).")


def check_c5(ctx):
    def one(ctx, c):
        cr = carry(ctx, c)
        if cr is None or cr["set"] is None:
            return 0.0, "not set on the shelf"
        d = cr["drop_m"]
        return (1.0 if d <= DROP_M else 0.0), f"let go {d * 100:.1f} cm above where it rests"
    return per_can(ctx, one, f"Set down, not dropped (let go <= {DROP_M * 100:.0f} cm above)")


def check_c6(ctx):
    def one(ctx, c):
        cr = carry(ctx, c)
        if cr is None:
            return 0.0, "never grasped"
        side = cr["side"]
        g = K.grasped_by(ctx, side, c).holds
        f = cr["start"]
        while f > 0 and g[f - 1]:
            f -= 1
        p, _ = K.obj_pose(ctx, c)
        prev = [carry(ctx, o)["release"] for o in CANS if o != c and carry(ctx, o) is not None]
        prev = max([r for r in prev if r is not None and r < f] or [0])
        lo = K.onset(ctx, side, prev, f)
        lo = prev if lo is None else lo
        d = float(np.linalg.norm(p[lo:f + 1, :2] - p[lo, :2], axis=-1).max()) if f > lo else 0.0
        return B.ramp(d, PUSH_FULL, PUSH_ZERO), f"moved {d * 100:.1f} cm between the reach's start and the grasp"
    return per_can(ctx, one, f"No pushing before the grasp (full <= {PUSH_FULL * 100:.0f} cm, 0 at "
                             f"{PUSH_ZERO * 100:.0f} cm)")


# ---- manipulation checks --------------------------------------------------------------------------------------------
def check_x1(ctx):
    f = ctx.event("E2")
    if f is None:
        qm = float(np.degrees(door_q(ctx).max()))
        return ItemResult(0.0, {"q_max_deg": qm}, f"The door was not opened 45 deg by a hand (largest angle {qm:.0f} "
                                                  f"deg).")
    return ItemResult(1.0, {"t": float(ctx.t[f])}, f"Door opened past 45 deg by a hand at {ctx.fmt_t(f)}.")


def can_on_shelf_end(ctx, c) -> tuple[float, str]:
    cr = carry(ctx, c)
    if cr is None:
        return 0.0, "never lifted in a grasp"
    if cr["set"] is None:
        return 0.0, "never stood on the shelf"
    if not (on_shelf(ctx, c)[-1] and hands_off(ctx, c)[-1]):
        return 0.0, "stood on the shelf but not there (upright, hands off) at the end"
    if cr["drop_m"] > DROP_M:
        return DROP_FACTOR, f"on the shelf at the end, but dropped from {cr['drop_m'] * 100:.0f} cm (half)"
    return 1.0, f"upright on the shelf since {ctx.fmt_t(cr['set'])}"


def mk_can_check(c):
    def check(ctx):
        s_, n_ = can_on_shelf_end(ctx, c)
        return ItemResult(s_, {}, f"{c}: {n_}.")
    return check


def check_x5(ctx):
    def one(ctx, c):
        s_, _ = can_on_shelf_end(ctx, c)
        if s_ <= 0:
            return 0.0, "not on the shelf"
        ok = bool(label_out(ctx, c)[-1])
        return (1.0 if ok else 0.0), ("label facing out" if ok else "label not facing out")
    return per_can(ctx, one, f"Labels out (within {LABEL_DEG:.0f} deg of the cabinet's front)")


def gate_e2(ctx):
    return ctx.event("E2") is not None, "the door was never opened (E2)"


def check_x6(ctx):
    f = ctx.event("E9")
    if f is None:
        return ItemResult(0.0, {}, "The door was not swung shut by a hand after it was opened (E9).")
    if door_q(ctx)[-1] > CLOSED_MAX:
        return ItemResult(0.5, {}, f"Closed by a hand at {ctx.fmt_t(f)} but open again at the end (half).")
    return ItemResult(1.0, {"t": float(ctx.t[f])}, f"Door closed by a hand at {ctx.fmt_t(f)} and shut at the end.")


def tote_in_place(ctx) -> bool:
    s = sc(ctx)
    p, _ = K.obj_pose(ctx, s.tote)
    return bool(np.linalg.norm(p[-1, :2] - p[0, :2]) < TOTE_MOVE_M and K.tilt(ctx, s.tote)[-1] < TOTE_TILT_DEG * DEG)


def check_x7(ctx):
    parts = {c: can_on_shelf_end(ctx, c)[0] >= 1.0 and bool(label_out(ctx, c)[-1]) for c in CANS}
    door = ctx.event("E9") is not None and bool(door_q(ctx)[-1] <= CLOSED_MAX)
    tote = tote_in_place(ctx)
    ok = all(parts.values()) and door and tote
    miss = [f"{c} not upright on the shelf with its label out" for c, v in parts.items() if not v]
    if not door:
        miss.append("door not closed by a hand")
    if not tote:
        miss.append("tote moved or knocked over")
    return ItemResult(1.0 if ok else 0.0, {"cans": parts, "door": door, "tote": tote},
                      "All cans upright on the shelf, labels out, the door closed, the tote in place." if ok
                      else "Not achieved: " + "; ".join(miss) + ".")


def gate_x7(ctx):
    return any(ctx.event(EV_SET[c]) is not None for c in CANS), "no can was stood on the shelf"


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Door opened before the cans go in, closed after; each can lifted before it is set", 5,
         K.check_order([("E2", "<", "E4"), ("E2", "<", "E6"), ("E2", "<", "E8"), ("E3", "<", "E4"), ("E5", "<", "E6"),
                        ("E7", "<", "E8"), ("E4", "<", "E9"), ("E6", "<", "E9"), ("E8", "<", "E9"),
                        ("E9", "<", "E10")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "Hands", "Each can is carried in one smooth movement", 5, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility(list(CANS) + ["tote", "pantry"]),
         multiplier="progress"),
    Item("M6", "motion", "Wrist", "The hand reaches directly for the first can", 2, check_m6),
    Item("M7", "motion", "Hands", "\"Both hands return to their original position\"", 3, check_m7, gate=gate_any_set,
         gate_label="E4|E6|E8"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "Each can is carried in the hand from the tote to the shelf", 7, check_c1),
    Item("C2", "contact", "Hands", "The grip force on each can is person-like", 5, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the cans, the door and the cabinet; nothing else touched", 6,
         check_c3, multiplier="progress"),
    Item("C4", "contact", "Door", "The door is closed gently", 4, check_c4),
    Item("C5", "contact", "Cans", "Each can is set down on the shelf, not dropped", 4, check_c5),
    Item("C6", "contact", "Hands", "Each can is grasped without being pushed around first", 4, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Door", "\"Open the pantry door\" (>= 45 deg, by a hand)", 6, check_x1),
    Item("X2", "manipulation", "Can A", "Can A stands upright on the shelf", 7, mk_can_check("can_a")),
    Item("X3", "manipulation", "Can B", "Can B stands upright on the shelf", 7, mk_can_check("can_b")),
    Item("X4", "manipulation", "Can C", "Can C stands upright on the shelf", 7, mk_can_check("can_c")),
    Item("X5", "manipulation", "Cans", "Each can's label faces out", 6, check_x5),
    Item("X6", "manipulation", "Door", "\"Close the door\"", 7, check_x6, gate=gate_e2, gate_label="E2"),
    Item("X7", "manipulation", "Scene", "\"All cans upright on the shelf with labels out; pantry closed\"", 5, check_x7,
         gate=gate_x7, gate_label="E4|E6|E8"),
]


def build_rubric() -> Rubric:
    return Rubric(task="cans_in_pantry", title="Put canned goods in the pantry", items=list(ITEMS), events=list(EVENTS))
