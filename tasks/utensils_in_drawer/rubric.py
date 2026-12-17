"""utensils_in_drawer rubric (ADL-019 "Put clean utensils away"; text.md, source/rubric.md). Built on the task kit
(hoigenbench.taskkit.rubric as K). Seated: pull the desktop drawer open, take the two forks and two spoons out of the
utensil cup one at a time, lay each in its own compartment of the cutlery tray, push the drawer shut, hands home.

100 = Motion 25 + Contact 30 + Manipulation 45. Chain policy: each utensil's item (X2-X5: in ITS compartment at the
end) stands alone; the drawer items stand alone (X1 opened, X6 closed after it was opened); X7 is the row's success
criterion. Manner items (drawer force, gentle close, laid not dropped, carry smoothness) score whenever their action
happened and never gate an event. Hygiene items take the progress multiplier; the return home and the end state are
gated, so doing nothing scores 0.

Scene numbers (the drawer's slide and handle; the tray's compartments; the cup; the utensils' length axis) come from
the constants; thresholds are labelled (source/rubric.md section 5).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
UTENSILS = ("fork_a", "spoon_a", "fork_b", "spoon_b")
SLOT_OF = {"fork_a": "fork", "fork_b": "fork", "spoon_a": "spoon", "spoon_b": "spoon"}
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) ------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a predicate "held" for >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): lifted = 3 cm over its start, off every support
MIN_FINGERS = 1               # chosen: a utensil handle is held by the thumb opposing >= 1 long finger (a tip pinch)
OPEN_MIN = 0.15               # derived: with the drawer out >= 0.15 m more than half of a 0.198 m utensil (catalog
                              # dinner_fork / dinner_spoon) lies in the exposed part of its compartment, so it can be
                              # slid in head first under the carcass top (15 cm clear above the tray); the pull drawn
                              # to 0.20-0.22 m is class D for the seated arm (source/feasibility.md)
CLOSED_MAX = 0.01             # chosen: "shut" = within 1 cm of closed
HAND_WIN_S = 1.0              # chosen (superseded by CHOICE 1; kept for notes)
CROSS_WIN_S = 0.1             # chosen (CHOICE 1, as toys_in_lidded_bin CHOICE 5): an arm link on the drawer within 0.1 s
PUSH_FRAC = 0.5               # chosen (CHOICE 1): ... or on >= 50 % of the sweep that led to the crossing
SWEEP_STILL = 0.02            # chosen (CHOICE 1): the sweep starts where the drawer last moved slower than 2 cm/s
Q_AGREE = 0.005               # chosen: the logged slide position and the pose-derived one agree within 5 mm
SLOT_MARGIN = 0.005           # chosen: both ends of the utensil within its compartment's footprint + 5 mm
LIE_MAX = 0.02                # chosen: the utensil's frame (its underside) at most 2 cm above the tray floor: lying in the
                              # compartment (on the floor or on another utensil), not on a divider or the rim (5 cm)
RIM_MARGIN = 0.005            # chosen: tolerance below the tray floor
HALF_LEN = 0.099              # derived: half the utensil length (catalog parts: handle end -0.099, head end +0.099 m)
DROP_M = 0.03                 # chosen (as toys_in_lidded_bin CHOICE 2): let go with its lowest point > 3 cm above where it rests = dropped (task v3)
DROP_FACTOR = 0.5             # chosen: a dropped utensil earns half of its item
TIME_FULL, TIME_ZERO = 30.0, 60.0      # chosen (estimate of a person's ~15 s: open 2 s + 4 utensils x ~2.5 s + close
                                       # 1.5 s; full at 2x, 0 at 4x; source/rubric.md M3)
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # placeholder (as the kit's check_smoothness; drink_water CHOICE 7 placeholder)
HELD_FRAC = 0.95              # chosen (as the template): the grasp holds on >= 95 % of the carry ...
SUPPORT_FRAC = 0.01           # chosen: ... and the utensil touches a support on <= 1 % before its final touchdown
PULL_FULL, PULL_ZERO = 25.0, 60.0      # chosen: peak NET hand force along the slide, CHOICE 4 (the slide needs 6 N
                                       # to start, Jain et al. 2010; ADA 309.4's 22.2 N operating ceiling is the scale)
CLOSE_V_FULL, CLOSE_V_ZERO = 0.65, 1.2  # CHOICE 5: derived full (Jain et al. 2010 drawer speed 0.14 +- 0.068
                                        # m/s, an AVERAGE over the stroke: mean + 3 SD = 0.344 m/s x 1.875, the peak /
                                        # mean speed of a minimum-jerk stroke = 0.65 m/s PEAK; as file_bill) / chosen 0
                                        # at 1.2 m/s (as file_bill); was 0.35 / 0.8, an average compared with a peak
TRAY_MOVE_M = 0.03            # chosen: the tray "stays in the drawer" = moved < 3 cm relative to the drawer
PATH_FULL, PATH_ZERO = 1.6, 2.5        # chosen (as tv_remote M6 / the kit)


# ---- scene ----------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        obj = C["objects"]
        self.z_T = float(C["table"]["z_top"])
        self.drawer = next(k for k, v in obj.items() if v.get("fixture") == "drawer")
        dc = obj[self.drawer]
        self.e_box = dc["moving"]["entity"]
        self.e_mount = dc["mount"]["entity"]
        self.drawer_ents = [self.e_box, dc["entity"]]
        self.axis = np.asarray(dc["joint"]["axis_world"], float)
        self.h0 = np.asarray(dc["handle_pose0"]["pos"], float)
        self.q_key = f"{self.drawer}_q"
        self.tray = next(k for k, v in obj.items() if v.get("kind") == "cutlery_tray")
        tc = obj[self.tray]
        self.slots = tc["slots"]
        self.tray_h = float(tc["size"][2])
        self.tray_floor = float(tc["floor"])
        self.cup = next(k for k, v in obj.items() if v.get("kind") == "holder_cup")


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(ctx) -> list[str]:
    return K.hand("R").links + K.hand("L").links


def supports(ctx, u) -> list[str]:
    s = sc(ctx)
    return ["table", s.cup, s.tray, s.e_box, s.e_mount] + [e for o in UTENSILS if o != u for e in K.obj_entities(ctx, o)]


# ---- the drawer -----------------------------------------------------------------------------------------------------
def drawer_q(ctx) -> np.ndarray:
    """Slide position (m, + = out) from the handle's logged pose (a tampered joint signal earns nothing)."""
    def build():
        s = sc(ctx)
        p, _ = K.obj_pose(ctx, s.drawer)
        return (p - s.h0) @ s.axis
    return ctx.memo("drawer_q", build)


def q_ok(ctx) -> np.ndarray:
    ql = K.extra(ctx, sc(ctx).q_key)
    return np.ones(ctx.T, bool) if ql is None else np.abs(ql - drawer_q(ctx)) <= Q_AGREE + 0.002


def hand_on_drawer(ctx) -> np.ndarray:
    """(T,) a hand or forearm link on the drawer (CHOICE 1: shutting it with the forearm is a manner,
    C3 judges it)."""
    arms = K.hand("R").links + K.hand("L").links + K.body_group("forearms")
    return ctx.memo("hand_on_drawer", lambda: K.touching(ctx, arms, sc(ctx).drawer_ents))


def hand_before(ctx, f) -> bool:
    """An arm link on the drawer at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (the frames since it
    last moved slower than SWEEP_STILL, at most 3 s): a 0.1 s tap before the sweep does not count."""
    m = hand_on_drawer(ctx)
    w = B.n_frames(CROSS_WIN_S, ctx.hz)
    if m[max(0, f - w):f + w + 1].any():
        return True
    v = np.abs(np.gradient(drawer_q(ctx)) * ctx.hz)
    lo = max(0, f - B.n_frames(3.0, ctx.hz))
    k = np.flatnonzero(v[lo:f + 1] < SWEEP_STILL)
    st = lo + int(k[-1]) if k.size else lo
    return B.frac(m[st:f + 1]) >= PUSH_FRAC if f > st else False


def e_open(ctx):
    q, ok = drawer_q(ctx), q_ok(ctx)
    up = np.flatnonzero((q[1:] >= OPEN_MIN) & (q[:-1] < OPEN_MIN)) + 1
    for f in up:
        if ok[f] and hand_before(ctx, int(f)):
            return int(f)
    return None


def e_closed(ctx):
    e2 = ctx.event("E2")
    if e2 is None:
        return None
    sets = [ctx.event(EV_SET[u]) for u in UTENSILS]
    start = max([e2] + [f for f in sets if f is not None]) + 1
    q = drawer_q(ctx)
    held = B.held_for(q < CLOSED_MAX, ctx.hz, HOLD_S)
    down = np.flatnonzero((q[1:] < CLOSED_MAX) & (q[:-1] >= CLOSED_MAX)) + 1
    for f in down:
        if f >= start and held[f] and q_ok(ctx)[f] and hand_before(ctx, int(f)):
            return int(f)
    return None


# ---- utensils -------------------------------------------------------------------------------------------------------
def lifted(ctx, u) -> np.ndarray:
    return K.lifted(ctx, u, LIFT_M, supports=supports(ctx, u))


def grasp(ctx, side, u):
    return K.grasped_by(ctx, side, u, min_fingers=MIN_FINGERS)


def held_by(ctx, u) -> np.ndarray:
    """(T,) 1 / 2 = held up by the right / left hand alone (thumb opposing >= 1 finger, off every support); 0 = neither."""
    def build():
        out = np.zeros(ctx.T, int)
        lf = lifted(ctx, u)
        for k, side in ((1, "R"), (2, "L")):
            m = grasp(ctx, side, u).holds & K.only_hand_touches(ctx, side, u) & lf
            out[(out == 0) & m] = k
        return out
    return ctx.memo(("held_by", u), build)


def ends_local(ctx, u) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The utensil's two ends and its frame origin in the tray's frame, per frame."""
    def build():
        s = sc(ctx)
        p, q = K.obj_pose(ctx, u)
        tp, tq = K.obj_pose(ctx, s.tray)
        ax = S.qrot(q, np.broadcast_to(np.array([1.0, 0.0, 0.0]), (ctx.T, 3)))
        a = S.qinvrot(tq, p + HALF_LEN * ax - tp)
        b = S.qinvrot(tq, p - HALF_LEN * ax - tp)
        o = S.qinvrot(tq, p - tp)
        return a, b, o
    return ctx.memo(("ends", u), build)


def in_slot(ctx, u, slot) -> np.ndarray:
    s = sc(ctx)
    r = s.slots[slot]
    a, b, o = ends_local(ctx, u)

    def inside(pt):
        return ((pt[:, 0] >= r["x_lo"] - SLOT_MARGIN) & (pt[:, 0] <= r["x_hi"] + SLOT_MARGIN)
                & (pt[:, 1] >= r["y_lo"] - SLOT_MARGIN) & (pt[:, 1] <= r["y_hi"] + SLOT_MARGIN))
    low = (o[:, 2] >= s.tray_floor - RIM_MARGIN) & (o[:, 2] <= s.tray_floor + LIE_MAX)
    return inside(a) & inside(b) & low


def slot_of(ctx, u, f) -> str | None:
    for slot in sc(ctx).slots:
        if in_slot(ctx, u, slot)[f]:
            return slot
    return None


def in_any_slot(ctx, u) -> np.ndarray:
    def build():
        m = np.zeros(ctx.T, bool)
        for slot in sc(ctx).slots:
            m |= in_slot(ctx, u, slot)
        return m
    return ctx.memo(("in_any", u), build)


def hands_off(ctx, u) -> np.ndarray:
    return ctx.memo(("hands_off", u), lambda: ~K.touching(ctx, hands(ctx), K.obj_entities(ctx, u)))


EV_LIFT = {"fork_a": "E3", "spoon_a": "E5", "fork_b": "E7", "spoon_b": "E9"}
EV_SET = {"fork_a": "E4", "spoon_a": "E6", "fork_b": "E8", "spoon_b": "E10"}


def mk_lift(u):
    return K.ev(lambda c: held_by(c, u) > 0, hold_s=HOLD_S)


def mk_set(u):
    return K.ev(lambda c: in_any_slot(c, u) & K.still(c, u) & hands_off(c, u), after=EV_LIFT[u], hold_s=HOLD_S)


def e_hand_up(ctx):
    z = ctx.memo("z_up", lambda: np.maximum(K.link_pose(ctx, K.hand("R").palm)[0][:, 2],
                                            K.link_pose(ctx, K.hand("L").palm)[0][:, 2]))
    return B.first_true(z > sc(ctx).z_T)


def e_home(ctx):
    fs = [ctx.event(e) for e in ("E11",) + tuple(EV_SET.values())]
    fs = [f for f in fs if f is not None]
    if not fs:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), max(fs))


EVENTS = [
    Event("E1", "A hand up", e_hand_up, "a wrist above the table top"),
    Event("E2", "Drawer opened", e_open, "slide position (from the handle's pose) crosses 0.15 m with an arm link "
                                         "on the drawer at the crossing or over most of the sweep"),
    Event("E3", "Fork A lifted", mk_lift("fork_a"), "held up >= 3 cm, off every support, by one hand alone (thumb "
                                                    "opposing >= 1 finger), >= 0.2 s"),
    Event("E4", "Fork A in the tray", mk_set("fork_a"), "after E3: lying in a compartment (both ends inside, below the "
                                                        "rim), still, no hand on it, >= 0.2 s"),
    Event("E5", "Spoon A lifted", mk_lift("spoon_a"), "as E3"),
    Event("E6", "Spoon A in the tray", mk_set("spoon_a"), "after E5: as E4"),
    Event("E7", "Fork B lifted", mk_lift("fork_b"), "as E3"),
    Event("E8", "Fork B in the tray", mk_set("fork_b"), "after E7: as E4"),
    Event("E9", "Spoon B lifted", mk_lift("spoon_b"), "as E3"),
    Event("E10", "Spoon B in the tray", mk_set("spoon_b"), "after E9: as E4"),
    Event("E11", "Drawer closed", e_closed, "after E2 and the last utensil in the tray: within 1 cm of shut for "
                                          ">= 0.2 s, a hand on the drawer in the second before"),
    Event("E12", "Hands home", e_home, "after the last of E4 / E6 / E8 / E10 / E11: both wrists within 5 cm and 30 deg "
                                      "of t = 0"),
]


# ---- per-utensil analysis -------------------------------------------------------------------------------------------
def carry(ctx, u) -> dict | None:
    def build():
        f0 = ctx.event(EV_LIFT[u])
        if f0 is None:
            return None
        hb = held_by(ctx, u)
        side = "R" if hb[f0] == 1 else "L"
        st = f0
        while st > 0 and hb[st - 1] > 0:
            st -= 1
        f1 = ctx.event(EV_SET[u])
        out = {"lift": f0, "start": st, "side": side, "set": f1, "release": None, "drop_m": None}
        if f1 is not None:                             # CHOICE 1: the release = the end of the grasp before the
            kh = np.flatnonzero(hb[:f1 + 1] > 0)           # first touchdown after the last held frame (a fingertip tap
            lh = int(kh[-1]) if kh.size else f0           # after the landing does not move it)
            sup = K.touching(ctx, K.obj_entities(ctx, u), supports(ctx, u), threshold=K.OBJ_TOUCH_N)
            td = B.first_true(sup, lh + 1)
            td = f1 if td is None or td > f1 else td
            g = grasp(ctx, side, u).holds
            kg = np.flatnonzero(g[:td + 1])
            fr = int(kg[-1]) if kg.size else lh
            z = lowest_z(ctx, u)                         # task v3: the utensil's LOWEST point (its base, as
            out["release"], out["drop_m"] = fr, float(z[fr] - z[f1])   # toys_in_lidded_bin CHOICE 2), not its origin
        return out
    return ctx.memo(("carry", u), build)


def lowest_z(ctx, u) -> np.ndarray:
    """World z of the utensil's lowest point per frame, from its catalog parts (box: centre - sum |z_i| s_i; ellipsoid:
    centre - |diag(s) z|; z = the world vertical in the part's frame). Task v3."""
    def build():
        p, q = K.obj_pose(ctx, u)
        parts = K.obj_const(ctx, u).get("catalog_parts") or []
        if not parts:
            return p[:, 2].copy()
        ez = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (ctx.T, 3))
        lows = []
        for prt in parts:
            qp = np.asarray(prt.get("quat") or [1.0, 0.0, 0.0, 0.0], np.float64)
            qw = S.qmul(q, np.broadcast_to(qp, q.shape))
            c = p + S.qrot(q, np.broadcast_to(np.asarray(prt["pos"], np.float64), (ctx.T, 3)))
            sz = np.zeros(3)
            sz[:len(prt["size"])] = prt["size"]
            zl = S.qinvrot(qw, ez) * sz
            off = np.linalg.norm(zl, axis=1) if prt.get("primitive") == "ellipsoid" else np.abs(zl).sum(axis=1)
            lows.append(c[:, 2] - off)
        return np.min(np.stack(lows), axis=0)
    return ctx.memo(("lowest_z", u), build)


def per_u(ctx, fn, what: str) -> ItemResult:
    scores, notes, ev = [], [], {}
    for u in UTENSILS:
        s_, n_ = fn(ctx, u)
        scores.append(s_)
        notes.append(f"{u}: {n_}")
        ev[u] = s_
    return ItemResult(float(np.mean(scores)), ev, f"{what}: " + "; ".join(notes) + ".")


def first_onset(ctx):
    fe = ctx.event("E12")
    fs = [K.onset(ctx, s_, 0, fe) for s_ in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


# ---- motion ---------------------------------------------------------------------------------------------------------
def check_m3(ctx):
    fe, fs = ctx.event("E12"), first_onset(ctx)
    if fe is None or fs is None:
        return ItemResult(0.0, {}, "Not timed: " + ("the hands never returned home (E12)." if fe is None
                                                     else "no movement onset."))
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (first hand movement at {ctx.t[fs]:.2f} s to hands home; "
                      f"full credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_m4(ctx):
    def one(ctx, u):
        cr = carry(ctx, u)
        if cr is None or cr["set"] is None:
            return 0.0, "not carried to the tray"
        ld = K.ldlj(ctx, cr["side"], cr["start"], cr["release"])
        if ld is None or not np.isfinite(ld):
            return 0.0, "carry too short to judge"
        return float(np.clip((ld - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), f"LDLJ {ld:.1f}"
    return per_u(ctx, one, f"Carry smoothness (wrist LDLJ, full >= {LDLJ_FULL}, 0 at {LDLJ_ZERO})")


def check_m6(ctx):
    fs_ = [(ctx.event(EV_LIFT[u]), u) for u in UTENSILS]
    fs_ = [x for x in fs_ if x[0] is not None]
    if not fs_:
        return ItemResult(0.0, {}, "No utensil lifted: no reach to judge.")
    u = min(fs_)[1]
    cr = carry(ctx, u)
    side = cr["side"]
    g = grasp(ctx, side, u).holds
    fe = cr["start"]
    while fe > 0 and g[fe - 1]:
        fe -= 1
    fs = K.onset(ctx, side, ctx.event("E2") or 0, fe)
    if fs is None or fe <= fs:
        return ItemResult(0.0, {}, "No reach onset found before the first grasp.")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:fe + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"Reach to the first utensil ({u}, {side} hand): path / straight line = {rho:.2f} (full credit "
                      f"<= {PATH_FULL}, 0 at {PATH_ZERO}).")


def gate_any_set(ctx):
    return any(ctx.event(EV_SET[u]) is not None for u in UTENSILS), "no utensil was laid in the tray"


def check_m7(ctx):
    f = ctx.event("E12")
    if f is not None:
        return ItemResult(1.0, {}, f"Both hands back at their start pose at {ctx.fmt_t(f)}.")
    res = [K.check_home(s_)(ctx) for s_ in SIDES]
    return ItemResult(float(np.mean([r.score for r in res])), {}, "Hands home: " + " ".join(r.note for r in res))


# ---- contact --------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    def one(ctx, u):
        cr = carry(ctx, u)
        if cr is None:
            return 0.0, "never lifted in a grasp"
        if cr["set"] is None:
            return 0.0, "lifted but never laid in the tray"
        rel = cr["release"]
        g = grasp(ctx, cr["side"], u).holds
        held = B.frac(g[cr["lift"]:rel - 1]) if rel > cr["lift"] + 2 else 1.0
        sup = K.carry_touch_frac(ctx, u, EV_LIFT[u], EV_SET[u], supports=supports(ctx, u)) or 0.0
        return ((held >= HELD_FRAC) + (sup <= SUPPORT_FRAC)) / 2, f"held {held:.0%}, on a support {sup:.1%}"
    return per_u(ctx, one, f"Carried in the hand (held >= {HELD_FRAC:.0%}, support <= {SUPPORT_FRAC:.0%} before the "
                           f"final touchdown)")


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) NET normal force (N, world) the links exert on the entity set `ents`: the sum over contact records of
    force x normal, the normal oriented into `ents` (CHOICE 4; load_plate_dishwasher's helper, AUTHORING s.14 hole 2).
    Opposing fingers squeezing the bar pull cancel; summed magnitudes (K.force) do not."""
    ct = ctx.ct
    idx = ct.records(list(links), list(ents))
    out = np.zeros((ctx.T, 3))
    if len(idx) == 0:
        return out
    lo, hi = ct.per_record_lo_hi()
    E = ct.ids(list(ents))
    sgn = np.where(np.isin(hi[idx], E), 1.0, -1.0)          # normals point lo -> hi: the force on hi is +f n
    w = ct.force_[idx] * sgn
    for k in range(3):
        out[:, k] = np.bincount(ct.frame[idx], weights=w * ct.normal_[idx, k], minlength=ctx.T)[:ctx.T]
    return out


def check_c2(ctx):
    """CHOICE 4 (AUTHORING s.14 hole 2): the peak |net hand force . slide axis|, per frame."""
    if ctx.event("E2") is None and ctx.event("E11") is None:
        return ItemResult(0.0, {}, "The drawer was never worked by a hand (E2 / E11).")
    s = sc(ctx)
    Fa = np.abs(net_force(ctx, s.drawer_ents, hands(ctx)) @ s.axis)
    fm = float(Fa.max()) if Fa.size else 0.0
    return ItemResult(B.ramp(fm, PULL_FULL, PULL_ZERO), {"peak_net_axial_N": fm},
                      f"Peak net hand force along the drawer's slide: {fm:.1f} N (full credit <= {PULL_FULL:.0f} N, 0 "
                      f"at {PULL_ZERO:.0f} N; the slide needs 6 N to start; a grip squeeze on the pull cancels).")


def allowed(ctx) -> dict:
    s = sc(ctx)
    ok = [e for u in UTENSILS for e in K.obj_entities(ctx, u)] + s.drawer_ents + [s.e_mount, s.tray, s.cup,
                                                                                  "table:top"]
    return {**K.ALLOWED_SEATED, "R_hand": ok, "L_hand": ok, "forearms": ["table:top", f"{s.e_mount}:top"]}


def check_c3(ctx):
    return K.check_allowed_contacts(allowed(ctx))(ctx)


REBOUND_FAR = 0.05              # CHOICE UD-Q1 (chosen): "far from closed" = 5 cm (5 x the closed band); a part
                                # that rebounds less than this off its stop is still in the same closing


def slam_lo(q, f: int, band: float, far: float, pre_n: int) -> int:
    """CHOICE UD-Q1 (the rebound note): the closing-speed window opens `pre_n` frames before the FIRST entry into
    the closed band since the part was last >= `far` from closed, not before the final entry. A slam that rebounds out
    of the band and is then closed gently is still read."""
    k = np.flatnonzero(q[:f + 1] >= far)
    if not k.size:                                # never far from closed: the final entry, as before
        return max(0, f - pre_n)
    s0 = int(k[-1])
    e = np.flatnonzero(q[s0:f + 1] < band)
    return max(0, (s0 + int(e[0]) if e.size else f) - pre_n)


def check_c4(ctx):
    f = ctx.event("E11")
    if f is None:
        return ItemResult(0.0, {}, "The drawer was not pushed shut by a hand (E11).")
    q = drawer_q(ctx)
    lo = slam_lo(q, f, CLOSED_MAX, REBOUND_FAR, B.n_frames(0.3, ctx.hz))   # CHOICE UD-Q1
    v = np.abs(np.gradient(q) * ctx.hz)[lo:f + 1]
    vm = float(v.max()) if v.size else 0.0
    return ItemResult(B.ramp(vm, CLOSE_V_FULL, CLOSE_V_ZERO), {"v_max": vm},
                      f"Drawer speed as it shut: {vm:.2f} m/s (full credit <= {CLOSE_V_FULL}, 0 at {CLOSE_V_ZERO}).")


def check_c5(ctx):
    def one(ctx, u):
        cr = carry(ctx, u)
        if cr is None or cr["set"] is None:
            return 0.0, "not laid in the tray"
        d = cr["drop_m"]
        return (1.0 if d <= DROP_M else 0.0), f"let go {d * 100:.1f} cm above where it rests"
    return per_u(ctx, one, f"Laid, not dropped (let go <= {DROP_M * 100:.0f} cm above)")


def check_c6(ctx):
    def one(ctx, u):
        c = carry(ctx, u)
        if c is None:
            return 0.0, "never lifted"
        # CHOICE 3: only from the lift on; at rest the forks' tines touch the table through the cup's floor
        # (contact margin), so the old any-frame test made C6 unpassable for the forks
        on = K.touching(ctx, K.obj_entities(ctx, u), "table", threshold=K.OBJ_TOUCH_N)[c["lift"]:]
        return (0.0, "fell on the table") if on.any() else (1.0, "never on the table")
    return per_u(ctx, one, "No utensil falls on the table")


# ---- manipulation ---------------------------------------------------------------------------------------------------
def check_x1(ctx):
    f = ctx.event("E2")
    if f is None:
        qm = float(drawer_q(ctx).max())
        return ItemResult(0.0, {"q_max": qm}, f"The drawer was not pulled out 0.15 m by the person (largest {qm * 100:.0f} "
                                              f"cm).")
    return ItemResult(1.0, {}, f"Drawer pulled out past 0.15 m by the person at {ctx.fmt_t(f)}.")


def sorted_end(ctx, u) -> tuple[float, str]:
    cr = carry(ctx, u)
    if cr is None:
        return 0.0, "never lifted in a grasp"
    if cr["set"] is None:
        return 0.0, "never laid in the tray"
    if not hands_off(ctx, u)[-1]:
        return 0.0, "still in a hand at the end"
    where = slot_of(ctx, u, -1)
    if where != SLOT_OF[u]:
        return 0.0, f"in the {where} compartment, not the {SLOT_OF[u]} one" if where else "not in a compartment at the end"
    if cr["drop_m"] > DROP_M:
        return DROP_FACTOR, f"in the {where} compartment, but dropped from {cr['drop_m'] * 100:.0f} cm (half)"
    return 1.0, f"in the {where} compartment since {ctx.fmt_t(cr['set'])}"


def mk_u_check(u):
    def check(ctx):
        s_, n_ = sorted_end(ctx, u)
        return ItemResult(s_, {}, f"{u}: {n_}.")
    return check


def gate_e2(ctx):
    return ctx.event("E2") is not None, "the drawer was never opened (E2)"


def check_x6(ctx):
    f = ctx.event("E11")
    if f is None:
        return ItemResult(0.0, {}, "The drawer was not pushed shut by a hand after it was opened (E11).")
    if drawer_q(ctx)[-1] > CLOSED_MAX:
        return ItemResult(0.5, {}, f"Shut by a hand at {ctx.fmt_t(f)} but open again at the end (half).")
    return ItemResult(1.0, {}, f"Drawer shut by a hand at {ctx.fmt_t(f)} and closed at the end.")


def tray_in_drawer(ctx) -> bool:
    s = sc(ctx)
    tp, _ = K.obj_pose(ctx, s.tray)
    hp, _ = K.obj_pose(ctx, s.drawer)
    rel = tp - hp
    return bool(np.linalg.norm(rel[-1] - rel[0]) < TRAY_MOVE_M)


def check_x7(ctx):
    parts = {u: sorted_end(ctx, u)[0] >= 1.0 for u in UTENSILS}
    shut = ctx.event("E11") is not None and bool(drawer_q(ctx)[-1] <= CLOSED_MAX)
    tray = tray_in_drawer(ctx)
    ok = all(parts.values()) and shut and tray
    miss = [f"{u} not in its compartment" for u, v in parts.items() if not v]
    if not shut:
        miss.append("drawer not shut by a hand")
    if not tray:
        miss.append("tray moved in the drawer")
    return ItemResult(1.0 if ok else 0.0, {"utensils": parts, "shut": shut, "tray": tray},
                      "All forks in the fork compartment and spoons in the spoon compartment; drawer closed." if ok
                      else "Not achieved: " + "; ".join(miss) + ".")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Drawer opened before the utensils go in, closed after; each lifted before laid", 5,
         K.check_order([("E2", "<", "E4"), ("E2", "<", "E6"), ("E2", "<", "E8"), ("E2", "<", "E10"),
                        ("E3", "<", "E4"), ("E5", "<", "E6"), ("E7", "<", "E8"), ("E9", "<", "E10"),
                        ("E4", "<", "E11"), ("E6", "<", "E11"), ("E8", "<", "E11"), ("E10", "<", "E11"),
                        ("E11", "<", "E12")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3, check_m3),
    Item("M4", "motion", "Hands", "Each utensil is carried in one smooth movement", 5, check_m4),
    Item("M5", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility(list(UTENSILS) + ["drawer", "tray", "cup"]), multiplier="progress"),
    Item("M6", "motion", "Wrist", "The hand reaches directly for the first utensil", 2, check_m6),
    Item("M7", "motion", "Hands", "\"Both hands return to their original position\"", 3, check_m7, gate=gate_any_set,
         gate_label="E4|E6|E8|E10"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "Each utensil is carried in the hand from the cup to the tray", 7, check_c1),
    Item("C2", "contact", "Hands", "The drawer is pulled and pushed with person-like force", 5, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the utensils, the drawer, the tray and the cup", 6, check_c3,
         multiplier="progress"),
    Item("C4", "contact", "Drawer", "The drawer is closed without slamming", 4, check_c4),
    Item("C5", "contact", "Utensils", "Each utensil is laid in, not dropped", 4, check_c5),
    Item("C6", "contact", "Utensils", "No utensil falls on the table", 4, check_c6),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Drawer", "\"Open the drawer\" (>= 0.15 m, by the person)", 6, check_x1),
    Item("X2", "manipulation", "Fork A", "Fork A in the fork compartment", 6, mk_u_check("fork_a")),
    Item("X3", "manipulation", "Spoon A", "Spoon A in the spoon compartment", 6, mk_u_check("spoon_a")),
    Item("X4", "manipulation", "Fork B", "Fork B in the fork compartment", 6, mk_u_check("fork_b")),
    Item("X5", "manipulation", "Spoon B", "Spoon B in the spoon compartment", 6, mk_u_check("spoon_b")),
    Item("X6", "manipulation", "Drawer", "\"Close the drawer\"", 8, check_x6, gate=gate_e2, gate_label="E2"),
    Item("X7", "manipulation", "Scene", "\"All forks in the fork slot and spoons in the spoon slot; drawer closed\"", 7,
         check_x7, gate=gate_any_set, gate_label="E4|E6|E8|E10"),
]


def build_rubric() -> Rubric:
    return Rubric(task="utensils_in_drawer", title="Put clean utensils away", items=list(ITEMS), events=list(EVENTS))
