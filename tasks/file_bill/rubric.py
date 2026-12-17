"""file_bill rubric (DRAFT): tasks/file_bill/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. The success criterion ("bill inside the correct folder; drawer
closed") is X2 + X3 / X4. Judgment calls (numbering = text.md "Ambiguities and readings"):
  1. Either hand may do each step (AUTHORING 14.1); the other may help.
  2. "Open the file drawer" = the slide position from the bar pull's logged pose >= 0.15 m (the "Bills" folder's mouth
     then lies >= 5 cm in front of the carcass), with a body link on the drawer at the crossing or on half the sweep.
  3. "The labelled folder" = the folder whose label is "Bills" (blue tab, second from the front; constants).
  4. "Slip the bill into it" = the bill's centre inside that folder's pocket (between its sheets, below the mouth),
     >= 60 % of the bill's height below the mouth, touched by the body in the 0.5 s before (not tossed in).
  5. "Close the drawer" = the slide within 1 cm of closed for 0.2 s after the bill is in, moved by the body (any
     body link: the outcome; C2 judges which links touched), the bill still in the folder.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
DRAWER, BOX, BILL = "file_drawer", "file_drawer_drawer", "bill"
TARGET_LABEL = "Bills"                 # chosen: text.md reading 3 (the scene's folder labels are in the constants)

# ---- thresholds (source/rubric.md section 5) ---------------------------------------------------------------------
LIFT_M = 0.01                 # chosen: lifted = 1 cm over its start, off the table (a flat sheet)
OPEN_MIN = 0.15               # derived: at 0.15 m the "Bills" folder's mouth (y_loc 0.087-0.097) is >= 5 cm in front of
                              # the carcass top's edge, room for the bill and the fingers (source/feasibility.md)
CLOSED_MAX = 0.01             # chosen (as utensils_in_drawer): "closed" = within 1 cm of closed
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a state held for >= 0.2 s
CROSS_WIN_S = 0.1             # chosen (as utensils_in_drawer): a body link on the drawer within 0.1 s ...
PUSH_FRAC = 0.5               # chosen (as utensils_in_drawer): ... or on >= 50 % of the sweep to the crossing
SWEEP_STILL = 0.02            # chosen (as utensils_in_drawer): the sweep starts where the drawer last moved
                              # slower than 2 cm/s
Q_AGREE = 0.005               # chosen (as utensils_in_drawer): the logged slide position and the pose-derived one agree
TOUCH_S = 0.5                 # chosen (as wallet_card_cash): a body link on the bill within 0.5 s before it is in
IN_FRAC = 0.6                 # chosen (as wallet_card_cash): >= 60 % of the bill's height below the folder's mouth
POCKET_TOL_M = 0.002          # chosen: the bill's centre within the pocket box +- 2 mm
OFF_S = 0.5                   # chosen (as wallet_card_cash): hands off for 0.5 s (end of the task)
TIME_FULL, TIME_ZERO = 25.0, 50.0      # chosen: no timed human data found; ~10 s estimated for a person (open 1.5 s,
                                       # pick up 2 s, file 2.5 s, close 1.5 s, home 1.5 s), full credit at 2.5x, 0 at 5x
PULL_FULL, PULL_ZERO = 25.0, 60.0      # chosen (as utensils_in_drawer): peak NET hand force along the slide
                                       # (the slide needs 6 N to start, Jain et al. 2010; ADA 309.4's 22.2 N ceiling)
CLOSE_V_FULL, CLOSE_V_ZERO = 0.65, 1.2  # derived full: Jain et al. 2010 drawer opening speed 0.14 +- 0.068 m/s (an
                                        # average over the stroke): mean + 3 SD = 0.344 m/s, x 1.875 (the peak / mean
                                        # speed of a minimum-jerk stroke) = 0.65 m/s PEAK; chosen 0 at 1.2 m/s
RELEASE_S = 0.2              # chosen (the kit's HOLD_S): the hand has let go after 0.2 s off the part (AUTHORING 14 hole 21)
PEAK_HOLD_S = 0.05            # chosen (as wallet_card_cash): a force counts when held >= 50 ms
INSERT_FULL, INSERT_ZERO = 10.0, 25.0  # chosen (as wallet_card_cash C4): peak bill-drawer force while it goes in
DROP_FULL, DROP_ZERO = 0.03, 0.10      # chosen: the bill's lower edge at the release <= 3 cm above the mouth = lowered in;
                                       # 10 cm = dropped from above
PATH_FULL, PATH_ZERO = K.PATH_FULL, K.PATH_ZERO   # chosen (as tv_remote M6 / the kit)

ALLOWED_TOUCH = [BILL, DRAWER, BOX, f"{DRAWER}_mount", "table:top"]


# ---- the drawer ---------------------------------------------------------------------------------------------------
def dconst(ctx) -> dict:
    return K.obj_const(ctx, DRAWER)


def drawer_ents(ctx) -> list[str]:
    return [BOX, DRAWER]


def drawer_q(ctx) -> np.ndarray:
    """Slide position (m, + = out) from the bar pull's logged pose (a tampered joint signal earns nothing)."""
    def build():
        c = dconst(ctx)
        p, _ = K.obj_pose(ctx, DRAWER)
        return (p - np.asarray(c["handle_pose0"]["pos"], float)) @ np.asarray(c["joint"]["axis_world"], float)
    return ctx.memo("drawer_q", build)


def q_ok(ctx) -> np.ndarray:
    ql = K.extra(ctx, f"{DRAWER}_q")
    return np.ones(ctx.T, bool) if ql is None else np.abs(ql - drawer_q(ctx)) <= Q_AGREE + 0.002


def body_on_drawer(ctx) -> np.ndarray:
    return ctx.memo("body_on_drawer", lambda: K.touching(ctx, K.body_links(ctx), drawer_ents(ctx)))


def body_before(ctx, f) -> bool:
    """A body link on the drawer at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (as
    utensils_in_drawer): a tap before a drawer that moves by itself does not count."""
    m = body_on_drawer(ctx)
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
        if ok[f] and body_before(ctx, int(f)):
            return int(f)
    return None


# ---- the bill in the folder ---------------------------------------------------------------------------------------
def target(ctx) -> dict:
    return next(fo for fo in dconst(ctx)["folders"] if fo["label"] == TARGET_LABEL)


def in_folder(ctx, label: str = TARGET_LABEL) -> np.ndarray:
    """(T,) the bill in folder `label` by reading 4: its centre inside the pocket (mount frame, the drawer's slide
    removed), >= 60 % of its height below the mouth."""
    def build():
        c = dconst(ctx)
        fo = next(x for x in c["folders"] if x["label"] == label)
        lo, hi = np.asarray(fo["lo"], float), np.asarray(fo["hi"], float)
        pm = np.asarray(c["mount"]["pos"], float)
        qm = np.asarray(c["mount"]["quat"], float)
        ax = np.asarray(c["joint"]["axis_world"], float)
        pb, qb = K.obj_pose(ctx, BILL)
        a_lo, a_hi = (np.asarray(v, float) for v in K.obj_const(ctx, BILL)["aabb"])
        half = 0.5 * (a_hi - a_lo)
        cen_l = np.array([0.0, 0.0, half[2]])                      # the plate's centre in its frame
        cen = pb + S.qrot(qb, np.broadcast_to(cen_l, pb.shape))
        org = pm + drawer_q(ctx)[:, None] * ax
        loc = S.qinvrot(np.broadcast_to(qm, qb.shape), cen - org)  # the centre in the mount frame at q = 0
        inside = np.all((loc >= lo - POCKET_TOL_M) & (loc <= hi + POCKET_TOL_M), axis=1)
        # the bill's vertical extent: its corners' z in the mount frame
        zs = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                cl = np.array([sx * half[0], sy * half[1], half[2]])
                pc = pb + S.qrot(qb, np.broadcast_to(cl, pb.shape))
                zs.append(S.qinvrot(np.broadcast_to(qm, qb.shape), pc - org)[:, 2])
        zs = np.stack(zs, 1)
        z0, z1 = zs.min(1), zs.max(1)
        frac = np.clip(hi[2] - z0, 0, None) / np.maximum(z1 - z0, 1e-6)
        return inside & (frac >= IN_FRAC)
    return ctx.memo(("in_folder", label), build)


def bill_lower_edge_above_mouth(ctx) -> np.ndarray:
    def build():
        c = dconst(ctx)
        hi = np.asarray(target(ctx)["hi"], float)
        pm = np.asarray(c["mount"]["pos"], float)
        pb, qb = K.obj_pose(ctx, BILL)
        a_lo, a_hi = (np.asarray(v, float) for v in K.obj_const(ctx, BILL)["aabb"])
        half = 0.5 * (a_hi - a_lo)
        zs = [(pb + S.qrot(qb, np.broadcast_to([sx * half[0], sy * half[1], half[2]], pb.shape)))[:, 2]
              for sx in (-1, 1) for sy in (-1, 1)]
        return np.min(np.stack(zs, 1), 1) - (pm[2] + hi[2])
    return ctx.memo("bill_lower_edge", build)


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    """(T,) True where mask held on any of the n frames up to and including this one."""
    c = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def body_on_bill(ctx, seconds) -> np.ndarray:
    return ctx.memo(("body_on_bill", seconds),
                    lambda: recent(K.touching(ctx, K.body_links(ctx), [BILL]), max(1, B.n_frames(seconds, ctx.hz))))


def held_any(ctx) -> np.ndarray:
    return ctx.memo("held_any", lambda: K.grasped_by(ctx, "R", BILL).holds | K.grasped_by(ctx, "L", BILL).holds)


def holder(ctx) -> str:
    f = ctx.event("E2")
    if f is None:
        return "L"
    return "R" if bool(K.grasped_by(ctx, "R", BILL).holds[f]) else "L"


def carrier(ctx) -> tuple[str, int | None]:
    """(side, start) of the grasp that carried the bill in (a handover counts; source/rubric.md section 9): the hand whose
    grasp holds the bill on the last frame <= E3 where any hand holds it, and the first frame of that grasp run."""
    def build():
        f3 = ctx.event("E3")
        if f3 is None:
            return holder(ctx), None
        hR, hL = K.grasped_by(ctx, "R", BILL).holds, K.grasped_by(ctx, "L", BILL).holds
        idx = np.flatnonzero((hR | hL)[:f3 + 1])
        if idx.size == 0:
            return holder(ctx), None
        k = int(idx[-1])
        side = "R" if hR[k] else "L"
        h = hR if side == "R" else hL
        a = k
        while a - 1 >= 0 and h[a - 1]:
            a -= 1
        return side, a
    return ctx.memo("carrier", build)


def _after(*eids):
    def start(ctx):
        fs = [ctx.event(e) for e in eids]
        return None if any(f is None for f in fs) else max(fs) + 1
    return start


def e_closed(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    q = drawer_q(ctx)
    held = B.held_for(q < CLOSED_MAX, ctx.hz, HOLD_S)
    inb = in_folder(ctx)
    down = np.flatnonzero((q[1:] < CLOSED_MAX) & (q[:-1] >= CLOSED_MAX)) + 1
    for f in down:
        if f > f3 and held[f] and q_ok(ctx)[f] and inb[f] and body_before(ctx, int(f)):
            return int(f)
    return None


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    m = ~K.touching(ctx, K.body_links(ctx), [BILL] + drawer_ents(ctx))
    return B.first_held(m, ctx.hz, OFF_S, f4 + 1)


EVENTS = [
    Event("E1", "Drawer opened", e_open,
          "the slide (from the bar's logged pose) >= 0.15 m out, a body link on the drawer at the crossing or on half "
          "the sweep"),
    Event("E2", "Bill lifted", K.ev(lambda c: held_any(c) & K.lifted(c, BILL, LIFT_M)),
          "a hand grasps the bill, >= 1 cm over its start, touching neither table nor floor"),
    Event("E3", "Bill in the Bills folder", K.ev(lambda c: in_folder(c) & body_on_bill(c, TOUCH_S),
                                                 after=_after("E1", "E2")),
          "after E1 and E2: the bill in the 'Bills' folder by reading 4, touched by the body within 0.5 s before"),
    Event("E4", "Drawer closed", e_closed,
          "after E3: the slide within 1 cm of closed for 0.2 s, a body link on the drawer at the crossing or on half "
          "the sweep, the bill still in the folder"),
    Event("E5", "Hands off", e5, "after E4: no body link on the bill or the drawer for >= 0.5 s"),
    Event("E6", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E5"),
          "after E5: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -------------------------------------------------------------------------------------------------------
def check_time(ctx):
    """M3: from the earlier movement onset of the two wrists before E1 / E2 to E6 (either hand may start)."""
    fa = [f for f in (ctx.event("E1"), ctx.event("E2")) if f is not None]
    fe = ctx.event("E6")
    ons = [o for o in (K.onset(ctx, s_, 0, min(fa)) for s_ in ("R", "L")) if o is not None] if fa else []
    if fe is None or not ons:
        return ItemResult(0.0, {"end": fe}, "Not timed: " + ("E6 was not detected." if fe is None else "no onset."))
    fs = min(ons)
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur},
                      f"The whole action took {dur:.1f} s (from the first wrist onset at {ctx.t[fs]:.2f} s to E6; full "
                      f"credit <= {TIME_FULL:.0f} s, 0 at {TIME_ZERO:.0f} s).")


def check_carry(ctx):
    side, a = carrier(ctx)
    start = "E2" if a is None or ctx.event("E2") is None else max(a, ctx.event("E2"))
    return K.check_smoothness(side, (start, "E3"), what="the bill's carry")(ctx)


def first_drawer_touch(ctx):
    """First frame a hand link touches the drawer (the opening reach's end), and that hand."""
    def build():
        out = []
        for side in ("R", "L"):
            idx = np.flatnonzero(K.touching(ctx, K.hand(side).links, drawer_ents(ctx)))
            if idx.size:
                out.append((int(idx[0]), side))
        return min(out) if out else (None, "R")
    return ctx.memo("first_drawer_touch", build)


def check_plausible(ctx):
    f, side = first_drawer_touch(ctx)
    return K.check_plausibility([BILL], reach=(side, ("onset", lambda c: f), lambda c: f))(ctx)


def check_reach(ctx):
    """M7: the opening reach (onset -> the first hand contact with the drawer): path / straight line."""
    f, side = first_drawer_touch(ctx)
    fs = K.onset(ctx, side, 0, f) if f is not None else None
    if f is None or fs is None or f <= fs:
        return ItemResult(0.0, {}, "No reach to the drawer detected (no hand touched it, or no movement onset).")
    p = K.link_pose(ctx, K.hand(side).palm)[0][fs:f + 1]
    rho = S.straightness(p)
    return ItemResult(B.ramp(rho, PATH_FULL, PATH_ZERO), {"rho": rho},
                      f"The reach to the drawer: path / straight line = {rho:.2f} (full credit <= {PATH_FULL}, 0 at "
                      f"{PATH_ZERO}).")


def check_homes(ctx):
    r, l_ = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult((r.score + l_.score) / 2, {"R": r.evidence, "L": l_.evidence}, f"{r.note} {l_.note}")


def check_hold(ctx):
    return K.check_predicate(lambda c: held_any(c), "E2", "E3",                    # either hand (a handover counts)
                             what="the grasp on the bill")(ctx)


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) net contact NORMAL force on the entities `ents` from the links (AUTHORING s.14 hole 2: opposing grip forces
    cancel), as utensils_in_drawer."""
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


def check_pull(ctx):
    """C3: the peak |net hand force . slide axis| per frame (a grip squeeze on the bar cancels)."""
    if ctx.event("E1") is None and ctx.event("E4") is None:
        return ItemResult(0.0, {}, "The drawer was never worked by the body (E1 / E4).")
    ax = np.asarray(dconst(ctx)["joint"]["axis_world"], float)
    links = K.hand("R").links + K.hand("L").links + K.body_group("forearms")
    Fa = np.abs(net_force(ctx, drawer_ents(ctx), links) @ ax)
    fm = float(Fa.max()) if Fa.size else 0.0
    return ItemResult(B.ramp(fm, PULL_FULL, PULL_ZERO), {"peak_net_axial_N": fm},
                      f"Peak net arm force along the drawer's slide: {fm:.1f} N (full credit <= {PULL_FULL:.0f} N, 0 "
                      f"at {PULL_ZERO:.0f} N; the slide needs 6 N to start; a grip squeeze on the bar cancels).")


REBOUND_FAR = 0.05              # chosen: "far from closed" = 5 cm (5 x the closed band); a part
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


def check_slam(ctx):
    f = ctx.event("E4")
    if f is None:
        return ItemResult(0.0, {}, "The drawer was not closed by the body after the bill went in (E4).")
    q = drawer_q(ctx)
    lo = slam_lo(q, f, CLOSED_MAX, REBOUND_FAR, B.n_frames(0.3, ctx.hz))
    v = np.abs(np.gradient(q) * ctx.hz)[lo:f + 1]
    vm = float(v.max()) if v.size else 0.0
    return ItemResult(B.ramp(vm, CLOSE_V_FULL, CLOSE_V_ZERO), {"v_max": vm},
                      f"Drawer speed as it shut: {vm:.2f} m/s (full credit <= {CLOSE_V_FULL}, 0 at {CLOSE_V_ZERO}).")


def held_peak(F: np.ndarray, n: int) -> float:
    """The largest force held on n consecutive frames (as wallet_card_cash)."""
    if F.size == 0:
        return 0.0
    if F.size < n:
        return float(F.min())
    w = np.lib.stride_tricks.sliding_window_view(F, n)
    return float(w.min(axis=1).max())


def let_go(ctx, ents, f: int, cap: int | None = None) -> int:
    """AUTHORING 14 hole 21 (the window's END): the first frame >= f from which no hand touches `ents` for
    >= RELEASE_S, capped at `cap` (the last frame if the hand never lets go). A force window that ends at the in /
    seated event misses a press made after the part is in, before the hand lets go."""
    free = ~K.touching(ctx, list(K.hand("R").links) + list(K.hand("L").links), list(ents))
    r = B.first_held(free, ctx.hz, RELEASE_S, f)
    r = ctx.T - 1 if r is None else int(r)
    return r if cap is None else min(r, cap)


def check_insert_force(ctx):
    sl = ctx.window("E2", "E3")
    if sl is None or ctx.event("E3") is None:
        return ItemResult(0.0, {}, "The bill never went into the folder (E3).")
    sl = slice(sl.start, let_go(ctx, K.obj_entities(ctx, BILL), ctx.event("E3"), ctx.event("E4")) + 1)  # hole 21
    pk = held_peak(K.force(ctx, BILL, drawer_ents(ctx))[sl], max(1, B.n_frames(PEAK_HOLD_S, ctx.hz)))
    return ItemResult(B.ramp(pk, INSERT_FULL, INSERT_ZERO), {"peak_N": pk},
                      f"Peak bill-drawer force from the lift to the let-go: {pk:.1f} N (full credit <= {INSERT_FULL:g} N, 0 at "
                      f"{INSERT_ZERO:g} N).")


def release_frame(ctx) -> int | None:
    """The end of the grasp that carried the bill in (AUTHORING s.14 hole 4): the last frame of the holder's grasp
    run that contains E3 or ends just before it."""
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    h = K.grasped_by(ctx, carrier(ctx)[0], BILL).holds            # the hand that carried it in
    idx = np.flatnonzero(h[:f3 + 1])
    if idx.size == 0:
        return None
    k = int(idx[-1])
    while k + 1 < ctx.T and h[k + 1]:
        k += 1
    return k


def check_lowered(ctx):
    f = release_frame(ctx)
    if f is None:
        return ItemResult(0.0, {}, "The bill was not carried into the folder (E3 / no grasp).")
    dz = float(max(bill_lower_edge_above_mouth(ctx)[f], 0.0))
    return ItemResult(B.ramp(dz, DROP_FULL, DROP_ZERO), {"lower_edge_above_mouth_m": dz},
                      f"At the release the bill's lower edge was {dz * 100:.1f} cm above the folder's mouth (full "
                      f"credit <= {DROP_FULL * 100:.0f} cm, 0 at {DROP_ZERO * 100:.0f} cm).")


def check_x1(ctx):
    f = ctx.event("E1")
    if f is None:
        qm = float(drawer_q(ctx).max())
        return ItemResult(0.0, {"q_max": qm}, f"The drawer was not pulled out {OPEN_MIN * 100:.0f} cm by the person "
                                              f"(largest {qm * 100:.0f} cm).")
    return ItemResult(1.0, {"t": float(ctx.t[f])}, f"Opened at {ctx.t[f]:.2f} s.")


def end_closed(ctx, f):
    return bool(drawer_q(ctx)[f] < CLOSED_MAX)


def end_in(ctx, f):
    return bool(in_folder(ctx)[f])


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), [BILL] + drawer_ents(ctx))[f])


def allowed(ctx) -> dict:
    return {**K.ALLOWED_SEATED, "hands": ALLOWED_TOUCH, "forearms": ["table:top", BOX, DRAWER]}


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in a sensible order", 5,
         K.check_order([("E1", "<", "E3"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"),
                        ("E5", "<", "E6")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4, check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_plausible, multiplier="progress"),
    Item("M5", "motion", "Bill hand", "The bill is brought to the folder in one smooth movement", 3, check_carry),
    Item("M6", "motion", "Both hands", "Both hands return to rest", 3, check_homes,
         gate=K.gate_event("E5", "hands off"), gate_label="E5"),
    Item("M7", "motion", "Opening hand", "The hand reaches toward the drawer directly", 3, check_reach),
    # ---- Contact (30)
    Item("C1", "contact", "Bill hand", "The bill stays in the hand's pinch from the desk to the folder", 7, check_hold),
    Item("C2", "contact", "All links", "Only the hands (and forearms on the drawer front) touch the bill and drawer; "
                                       "nothing else is touched", 6,
         lambda c: K.check_allowed_contacts(allowed(c))(c), multiplier="progress"),
    Item("C3", "contact", "Arms", "The drawer is pulled and pushed with person-like force", 5, check_pull),
    Item("C4", "contact", "Drawer", "The drawer is closed without slamming", 4, check_slam),
    Item("C5", "contact", "Bill", "The bill is slipped in, not forced", 4, check_insert_force),
    Item("C6", "contact", "Bill hand", "The bill is lowered into the folder, not dropped from above", 4, check_lowered),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Drawer", "\"Open the file drawer\" (>= 0.15 m, by the person)", 6, check_x1),
    Item("X2", "manipulation", "Bill", "The bill is in the labelled folder (\"Bills\")", 16,
         K.check_event("E3", "In the Bills folder at {t}.", "The bill never got into the Bills folder (E3).")),
    Item("X3", "manipulation", "Drawer", "\"Close the drawer\" with the bill inside", 12,
         K.check_event("E4", "Closed with the bill filed at {t}.", "Never closed after the bill went in (E4).")),
    Item("X4", "manipulation", "Scene", "End state: the bill in the Bills folder, the drawer closed, hands off", 11,
         K.check_end_state({"drawer closed": end_closed, "bill in the Bills folder": end_in,
                            "hands off": end_hands_off}),
         gate=K.gate_event("E5", "hands off"), gate_label="E5"),
]


def build_rubric() -> Rubric:
    return Rubric(task="file_bill", title="File a bill in the desk drawer", items=list(ITEMS), events=list(EVENTS))
