"""pill_organizer rubric: tasks/pill_organizer/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K). The push-and-turn cap code is liquid_medicine's, unchanged in substance.

100 = Motion 25 + Contact 30 + Manipulation 45. Status pending_physics: the tablets are particle stand-ins today (their
positions are log["particles"], the entity "pills"); the planned rigid tablets are logged the same way (as a20_kibble's
rigid pieces), so nothing here changes when they arrive. Judgment calls (numbering = source/rubric.md section 6):
  1. Every mechanism state is re-checked from poses: each lid's angle from its logged frame relative to the organizer
     (extra/organizer_lid<k>_q only cross-checks, within 3 deg), the cap's turn and height as liquid_medicine.
  2. The push of "push and turn" = liquid_medicine's: the shell depressed past the lug gap (extra/cap_push) AND the
     hands' NET axial force on the cap >= 80 % of the spring force at engagement, on >= 50 % of the turning frames.
  3. "Today" is Wednesday = compartment 3 (text.md). "Exactly one pill" counts the tablets that started in the bottle
     and rest in compartment 3 at the end with no hand on them; 1 = full credit, 2 = 0.3, else 0.
  4. A tablet counts as put in only if it was carried in: in the 0.3 s before it entered the compartment a hand touched
     it, or the bottle was held tilted >= 45 deg with its mouth within 6 cm of the compartment (shaken straight in).
  Either hand for every step (AUTHORING 14.1: the ADL names no hand).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric import strokes as ST
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
ORG, BOT, CAP, PILLS = "organizer", "bottle", "cap", "pills"
TODAY = 3                              # chosen: Wednesday (text.md; Sunday = compartment 0 at the left)
SIDES = ("R", "L")

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
LID_OPEN = 60 * DEG           # chosen: a compartment lid opened >= 60 deg leaves the 24 x 37 mm opening clear
LID_SHUT = 5 * DEG            # chosen: the lid within 5 deg of its seat (no snap is modelled: feasibility.md s.2)
LID_XCHECK = 3 * DEG          # chosen (as refill_soap's door): pose-derived and logged lid angles agree within 3 deg
HAND_BEFORE_S = 1.0           # chosen (as refill_soap): a lid crossing counts with a body link on the lid in the 1 s before
OFF_M = 0.005                 # as drink_water (E6): the cap is off at >= 5 mm above h_free, not touching the bottle
UNSCREW_FRAC = 0.8            # chosen (as liquid_medicine): >= 80 % of the thread's turn counter-clockwise before it is off
SCREW_FRAC = 0.9              # as drink_water CHOICE 3: >= 90 % of the turn from h_free to the seat, clockwise
SEAT_TOL_M, SEAT_TOL_FRAC = 0.0015, 0.10   # as drink_water CHOICE 3
SEAT_HOLD_S = 1.0             # chosen (v3): seated + threaded for >= 1 s after E7 and at the last frame
SEAT_AXIS = 5 * DEG           # as drink_water (E14)
SEAT_LATERAL_M = 0.0015       # as drink_water CHOICE 12
TURN_HAND_FRAC = 0.5          # chosen (as liquid_medicine): a hand on the cap on >= 50 % of its turning frames
PUSH_FRAC = 0.5               # chosen (as liquid_medicine): the push evidence on >= 50 % of the turning frames
PUSH_DEPTH_FRAC = 0.8         # chosen (as liquid_medicine): shell depressed >= 80 % of the lug gap
PUSH_FORCE_FRAC = 0.8         # chosen (as liquid_medicine): NET axial hand force >= 80 % of the spring force at engagement
SHAKE_TILT = 45 * DEG         # chosen (as liquid_medicine's pour): the bottle tilted >= 45 deg by the body
SHAKE_BEFORE_S = 0.5          # chosen (as liquid_medicine) E6: the tilt in the 0.5 s before the first tablet leaves
CARRY_IN_S = 0.3              # chosen (as liquid_medicine E9, hole 7): a hand on the tablet, or the bottle tilted over the
                              # compartment, within 0.3 s before the tablet enters it (a 10 cm drop takes 0.14 s)
MOUTH_NEAR_M = 0.06           # chosen: the bottle's mouth within 6 cm (horizontal) of the compartment centre
PILL_TOUCH_M = 0.008          # derived: tablet radius 4.5 mm + 3.5 mm contact-point tolerance (a hand-tablet contact
                              # record is assigned to the nearest tablet within 8 mm)
PILL_STILL_V = 0.01           # chosen: a tablet at rest moves < 1 cm/s ...
PILL_STILL_S = 0.5            # ... over 0.5 s, with no hand on it (hole 9)
COMP_TOL_M = 0.001            # chosen: 1 mm margin on the compartment's walls (a tablet against a wall is inside)
UPRIGHT_DEG = 15.0            # chosen (as refill_soap): "upright" = within 15 deg of vertical
ONE_PILL = {1: 1.0, 2: 0.3}   # chosen: exactly one full credit, two a partial (a double dose), else 0
SPILL_FULL, SPILL_ZERO = 0, 3                 # chosen: tablets left outside the bottle and every compartment
DROP_V_FULL, DROP_V_ZERO = 1.0, 1.7           # derived from chosen drop heights: v = sqrt(2 g h), 5 cm -> 1.0 m/s full,
                                              # 15 cm -> 1.7 m/s none (a tablet dropped in from close above)
ORG_SLIDE_FULL, ORG_SLIDE_ZERO = 0.01, 0.05   # chosen: the organizer's net slide while no hand grasps it
TIME_FULL, TIME_ZERO = 60.0, 120.0  # estimate: a person ~30-45 s (no timed source; source/rubric.md M3) / chosen 2x
GRIP_BAND = (2.0, 4.5, 12.0, 25.0)  # lower: derived 4.5 (grip-load v2, AUTHORING 7.4) / chosen 2.0; upper: chosen,
                                    # widened from 6.2 for this 24 g bottle: the kit's grasp detector needs the thumb +
                                    # 2 fingers at > 0.5 N each (>= 1.5 N = 6.3 x its weight), so a 6.2 cap is unreachable
                                    # (rubric.md reading 7); 12 = 2.9 N, 25 = 6 N in all (chosen)
PUSH_N_FULL, PUSH_N_ZERO = 30.0, 60.0     # chosen (as liquid_medicine) (full <= 2.6x the 11.3 N full-stroke spring force; 0 at
                                          # the ~50-60 N index-finger push maximum)
STEADY_FRAC = 0.7             # chosen (as liquid_medicine): the other hand on the bottle >= 70 % of the turning frames
LIDS = [f"{ORG}_lid{k}" for k in range(7)]   # derived: the organizer's 7 lid frames (a28_pill.py)

ALLOWED = {**K.ALLOWED_SEATED,
           "hands": [ORG, *LIDS, BOT, CAP, PILLS, "table:top"],
           "forearms": ["table:top"]}


# ---- scene ------------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        o = C["objects"]
        c = o[CAP]
        self.h_seat, self.h_free = float(c["h_seat"]), float(c["h_free"])
        self.phi_eng = float(c["phi_eng"])
        self.tol = min(SEAT_TOL_M, SEAT_TOL_FRAC * (self.h_free - self.h_seat))
        cr = c.get("cr", {})
        if isinstance(cr, str):
            cr = {}
        self.lug_gap = float(cr.get("lug_gap", 0.001))
        self.engage_N = float(cr.get("engage_N", 9.333))
        org = o[ORG]
        self.n = int(org.get("n", 7))
        self.comps = []
        H = float(org.get("size", [0.18, 0.04, 0.022])[2])
        for cp in org["compartments"]:
            cl, hl = np.asarray(cp["centre_local"], float), np.asarray(cp["half_local"], float)
            lo = np.array([cl[0] - hl[0] - COMP_TOL_M, cl[1] - hl[1] - COMP_TOL_M, cl[2] - COMP_TOL_M])
            hi = np.array([cl[0] + hl[0] + COMP_TOL_M, cl[1] + hl[1] + COMP_TOL_M, H + 0.002])
            self.comps.append((lo, hi, np.array([cl[0], cl[1], cl[2]])))
        self.mouth_z = float(o[BOT].get("mouth_z", 0.103))


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def hands(sides=SIDES):
    return [l for s in sides for l in K.hand(s).links]


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask)])
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(0, idx - n)]) > 0


def body_on(ctx, ents):
    ents = [ents] if isinstance(ents, str) else list(ents)
    return ctx.memo(("body_on", tuple(ents)), lambda: K.touching(ctx, K.body_links(ctx), ents))


def bottle_ents(ctx):
    return K.obj_entities(ctx, BOT) + K.obj_entities(ctx, CAP)


# ---- tablets ----------------------------------------------------------------------------------------------------------
def pill_pos(ctx):
    def build():
        P = ctx.log.arrays.get("particles")
        if P is None or np.size(P) == 0:
            raise KeyError("no tablets (particles) in the log")
        return np.asarray(P, np.float64)
    return ctx.memo("pill_pos", build)


def in_bottle(ctx):
    def build():
        prof = Profile(K.obj_const(ctx, BOT)["interior_profile"])
        p, q = K.obj_pose(ctx, BOT)
        return prof.inside(pill_pos(ctx), p, q, 0.003)
    return ctx.memo("in_bottle", build)


def started(ctx):
    return in_bottle(ctx)[0]


def in_comp(ctx, k):
    """(T, N) tablets inside compartment k's box (organizer frame; walls + 1 mm, up to the lid's underside + 2 mm)."""
    def build():
        lo, hi, _ = sc(ctx).comps[k]
        p, q = K.obj_pose(ctx, ORG)
        P = pill_pos(ctx)
        loc = S.qinvrot(np.repeat(q[:, None], P.shape[1], 1), P - p[:, None])
        # CHOICE PO-1 (hole 22): a tablet still inside the bottle (its neck dipped into the open compartment) is
        # not in the compartment
        return np.all((loc >= lo) & (loc <= hi), axis=-1) & started(ctx)[None] & ~in_bottle(ctx)
    return ctx.memo(("in_comp", k), build)


def in_any_comp(ctx):
    return ctx.memo("in_any_comp", lambda: np.any([in_comp(ctx, k) for k in range(sc(ctx).n)], axis=0))


def hand_on_pill(ctx):
    """(T, N) a hand-tablets contact record lies within 8 mm of tablet i's centre (the nearest tablet)."""
    def build():
        P = pill_pos(ctx)
        T, N = P.shape[:2]
        out = np.zeros((T, N), bool)
        ct = ctx.ct
        idx = ct.records(hands(), [PILLS])
        if len(idx) == 0:
            return out
        fr, pt = ct.frame[idx], ct.point_[idx]
        dist = np.linalg.norm(P[fr] - pt[:, None], axis=-1)
        j = np.argmin(dist, axis=1)
        ok = dist[np.arange(len(idx)), j] <= PILL_TOUCH_M
        out[fr[ok], j[ok]] = True
        return out
    return ctx.memo("hand_on_pill", build)


def pill_speed(ctx):
    def build():
        P = pill_pos(ctx)
        v = np.zeros(P.shape[:2])
        v[1:] = np.linalg.norm(np.diff(P, axis=0), axis=-1) * ctx.hz
        return v
    return ctx.memo("pill_speed", build)


def resting(ctx):
    """(T, N) tablet still (< 1 cm/s) and untouched by a hand over the 0.5 s starting at the frame."""
    def build():
        n = B.n_frames(PILL_STILL_S, ctx.hz)
        ok = (pill_speed(ctx) < PILL_STILL_V) & ~hand_on_pill(ctx)
        T = ok.shape[0]
        c = np.concatenate([np.zeros((1, ok.shape[1])), np.cumsum(ok, axis=0)])
        out = np.zeros_like(ok)
        if T > n:
            out[:T - n] = (c[n + 1:] - c[1:T - n + 1]) >= n
        return out
    return ctx.memo("resting", build)


# ---- lids ---------------------------------------------------------------------------------------------------------------
def lid_angle(ctx, k):
    def build():
        _, qo = K.obj_pose(ctx, ORG)
        _, ql = K.obj_pose(ctx, LIDS[k])
        return S.axis_angle_between(ql, qo)
    return ctx.memo(("lid_angle", k), build)


def lid_xcheck(ctx, k):
    q = K.extra(ctx, f"{ORG}_lid{k}_q")
    if q is None:
        return np.ones(ctx.T, bool)
    return np.abs(np.abs(q) - lid_angle(ctx, k)) <= LID_XCHECK


def body_on_lid(ctx, k):
    return ctx.memo(("body_on_lid", k), lambda: recent(body_on(ctx, LIDS[k]), B.n_frames(HAND_BEFORE_S, ctx.hz)))


# ---- the cap (liquid_medicine) -------------------------------------------------------------------------------------------
def cap_on(ctx):
    return ctx.memo("cap_on", lambda: K.touching(ctx, CAP, BOT, threshold=K.OBJ_TOUCH_N))


def cap_rel(ctx):
    def build():
        pb, qb = K.obj_pose(ctx, BOT)
        pc, _ = K.obj_pose(ctx, CAP)
        return S.qinvrot(qb, pc - pb)
    return ctx.memo("cap_rel", build)


def cap_dphi(ctx):
    """Per-frame yaw increments of the cap relative to the bottle while touching it (+ = counter-clockwise from above)."""
    def build():
        _, qb = K.obj_pose(ctx, BOT)
        _, qc = K.obj_pose(ctx, CAP)
        return ST.gated_increments(S.relative_yaw(qb, qc), cap_on(ctx))
    return ctx.memo("cap_dphi", build)


def turning(ctx, sign):
    return sign * cap_dphi(ctx) > 0.05 * DEG


def hand_on_cap(ctx):
    return ctx.memo("hand_on_cap", lambda: K.touching(ctx, hands(), CAP))


def net_force(ctx, ents, links) -> np.ndarray:
    """(T, 3) NET force the links exert on `ents` (sum of force x normal into ents; AUTHORING 14 hole 2)."""
    ct = ctx.ct
    idx = ct.records(list(links), list(ents))
    out = np.zeros((ctx.T, 3))
    if len(idx) == 0:
        return out
    lo, hi = ct.per_record_lo_hi()
    E = ct.ids(list(ents))
    sgn = np.where(np.isin(hi[idx], E), 1.0, -1.0)
    w = ct.force_[idx] * sgn
    for k in range(3):
        out[:, k] = np.bincount(ct.frame[idx], weights=w * ct.normal_[idx, k], minlength=ctx.T)[:ctx.T]
    return out


def axial_push(ctx):
    """(T,) the hands' NET force on the cap along the bottle's axis, + = pushing the cap down onto the bottle."""
    def build():
        F = net_force(ctx, K.obj_entities(ctx, CAP), hands())
        _, qb = K.obj_pose(ctx, BOT)
        ax = S.qrot(qb, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))
        return -np.sum(F * ax, axis=1)
    return ctx.memo("axial_push", build)


def pushed(ctx):
    def build():
        s = sc(ctx)
        dep = K.extra(ctx, f"{CAP}_push")
        dep_ok = np.zeros(ctx.T, bool) if dep is None else dep >= PUSH_DEPTH_FRAC * s.lug_gap
        return dep_ok & (axial_push(ctx) >= PUSH_FORCE_FRAC * s.engage_N)
    return ctx.memo("pushed", build)


def turn_evidence(ctx, a, b, sign):
    tm = turning(ctx, sign)[a:b + 1]
    if not tm.any():
        return 0.0, 0.0
    return float(hand_on_cap(ctx)[a:b + 1][tm].mean()), float(pushed(ctx)[a:b + 1][tm].mean())


def cap_off_frame(ctx):
    ok = ~cap_on(ctx) & (cap_rel(ctx)[:, 2] >= sc(ctx).h_free + OFF_M)
    return B.first_true(ok, 0)


def unscrewed(ctx):
    def build():
        s = sc(ctx)
        f = cap_off_frame(ctx)
        if f is None:
            return None, {"why": "never off its neck"}
        rot = float(cap_dphi(ctx)[:f + 1].sum())          # NET counter-clockwise turn (AUTHORING 14 hole 3)
        hf, pf = turn_evidence(ctx, 0, f, +1)
        ok = rot >= UNSCREW_FRAC * s.phi_eng and hf >= TURN_HAND_FRAC and pf >= PUSH_FRAC
        return (f if ok else None), {"ccw_deg": rot / DEG, "hand_frac": hf, "push_frac": pf, "off_frame": f}
    return ctx.memo("unscrewed", build)


def seated_mask(ctx):
    def build():
        s = sc(ctx)
        rel = cap_rel(ctx)
        _, qb = K.obj_pose(ctx, BOT)
        _, qc = K.obj_pose(ctx, CAP)
        ang = S.axis_angle_between(qc, qb)
        return ((np.abs(rel[:, 2] - s.h_seat) <= s.tol) & (ang <= SEAT_AXIS)
                & (np.hypot(rel[:, 0], rel[:, 1]) <= SEAT_LATERAL_M) & cap_on(ctx))
    return ctx.memo("seated", build)


def threaded(ctx):
    """v3: the cap's thread is engaged and within SEAT_TOL_FRAC of its turn from the
    seat (extra/cap_thread_engaged == 1 and extra/cap_thread_angle <= 0.10 x phi_eng = 39 deg). A missing extra -> False
    (strict): a cap pressed down into its thread's lash (the CR cap's z reads 'seated' 110-140 deg early) is not threaded."""
    def build():
        e = K.extra(ctx, f"{CAP}_thread_engaged")
        a = K.extra(ctx, f"{CAP}_thread_angle")
        if e is None or a is None:
            return np.zeros(ctx.T, bool)
        e = np.asarray(e, float).reshape(ctx.T) > 0.5
        a = np.asarray(a, float).reshape(ctx.T)
        return e & (a <= SEAT_TOL_FRAC * sc(ctx).phi_eng)
    return ctx.memo("threaded", build)


def screwed(ctx):
    """v3 (2026-12-14): E7 = the FIRST frame after max(cap off, E3) at which the cap is seated (pose),
    threaded (engaged, <= 39 deg of its turn left) AND the net clockwise turn since then is >= 90 % of phi_eng; it must
    stay seated and threaded for SEAT_HOLD_S after it and at the last frame. v2 sampled the turn at the first frame the
    pose read 'seated', which a pushed CR cap reaches in its thread's lash with 110-140 deg still to turn."""
    def build():
        s = sc(ctx)
        f_off = cap_off_frame(ctx)
        if f_off is None:
            return None, {"why": "the cap never came off"}
        start = max([e for e in (f_off, ctx.event("E3")) if e is not None])
        seat = seated_mask(ctx)
        if not seat[start + 1:].any():
            return None, {"why": "never seated again"}
        cw = np.full(ctx.T, -np.inf)
        cw[start:] = -np.cumsum(cap_dphi(ctx)[start:])     # NET clockwise turn since start (AUTHORING 14 hole 3)
        need = SCREW_FRAC * s.phi_eng
        ok = seat & threaded(ctx)
        f = B.first_true(ok & (cw >= need), start + 1)
        if f is None:
            fl = int(np.flatnonzero(seat[start + 1:])[-1]) + start + 1
            hf, pf = turn_evidence(ctx, start, fl, -1)
            return None, {"cw_deg": float(cw[fl]) / DEG, "need_deg": need / DEG, "hand_frac": hf, "push_frac": pf,
                          "seated_frame": fl}
        n = B.n_frames(SEAT_HOLD_S, ctx.hz)
        if not (ok[f:min(ctx.T, f + n)].all() and ok[-1]):
            return None, {"why": f"backed off after the seat at {ctx.fmt_t(f)}"}
        hf, pf = turn_evidence(ctx, start, f, -1)
        good = hf >= TURN_HAND_FRAC and pf >= PUSH_FRAC
        return (f if good else None), {"cw_deg": float(cw[f]) / DEG, "need_deg": need / DEG, "hand_frac": hf,
                                       "push_frac": pf, "seated_frame": f}
    return ctx.memo("screwed", build)


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(K.touching(ctx, hands(), bottle_ents(ctx)))


def e2(ctx):
    return unscrewed(ctx)[0]


def shaking(ctx):
    """The body tilts the bottle: a body link on it and its tilt >= 45 deg."""
    return ctx.memo("shaking", lambda: body_on(ctx, bottle_ents(ctx)) & (K.tilt(ctx, BOT) >= SHAKE_TILT))


def e3(ctx):
    """After the cap is off: a tablet that started in the bottle leaves its interior while the body has tilted the
    bottle >= 45 deg in the 0.5 s before."""
    f_off = cap_off_frame(ctx)
    if f_off is None:
        return None
    out = started(ctx)[None] & ~in_bottle(ctx)
    act = recent(shaking(ctx), B.n_frames(SHAKE_BEFORE_S, ctx.hz))
    return B.first_true(out.any(axis=1) & act, f_off)


def e4(ctx):
    ok = (lid_angle(ctx, TODAY) >= LID_OPEN) & lid_xcheck(ctx, TODAY) & body_on_lid(ctx, TODAY)
    return B.first_true(ok)


def mouth_over(ctx, k):
    """(T,) the bottle's mouth within 6 cm (horizontal) of compartment k's centre."""
    def build():
        pb, qb = K.obj_pose(ctx, BOT)
        mouth = pb + S.qrot(qb, np.broadcast_to([0.0, 0.0, sc(ctx).mouth_z], (ctx.T, 3)))
        po, qo = K.obj_pose(ctx, ORG)
        c = po + S.qrot(qo, np.broadcast_to(sc(ctx).comps[k][2], (ctx.T, 3)))
        return np.hypot(*(mouth - c)[:, :2].T) <= MOUTH_NEAR_M
    return ctx.memo(("mouth_over", k), build)


def placements(ctx, k=TODAY):
    """[(rest_frame, tablet, entry_frame)]: tablets that came to rest in compartment k, carried in (hole 7)."""
    def build():
        inside = in_comp(ctx, k)
        rest = resting(ctx) & inside
        n = B.n_frames(CARRY_IN_S, ctx.hz)
        dispense = recent(shaking(ctx) & mouth_over(ctx, k), n)
        out = []
        for i in np.flatnonzero(rest.any(axis=0)):
            f = int(np.flatnonzero(rest[:, i])[0])
            outs = np.flatnonzero(~inside[:f + 1, i])
            entry = int(outs[-1]) + 1 if outs.size else 0
            lo = max(0, entry - n)
            if entry > 0 and (hand_on_pill(ctx)[lo:entry + 1, i].any() or dispense[entry]):
                out.append((f, int(i), entry))
        return sorted(out)
    return ctx.memo(("placements", k), build)


def e5(ctx):
    f3, f4 = ctx.event("E3"), ctx.event("E4")
    if f3 is None or f4 is None:
        return None
    fs = [f for f, _, _ in placements(ctx) if f >= max(f3, f4)]
    return min(fs) if fs else None


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    ok = (lid_angle(ctx, TODAY) <= LID_SHUT) & lid_xcheck(ctx, TODAY) & body_on_lid(ctx, TODAY)
    return B.first_true(ok, f5 + 1)


def e7(ctx):
    return screwed(ctx)[0]


def e8(ctx):
    last = [ctx.event("E6"), ctx.event("E7")]
    if any(e is None for e in last):
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), max(last) + 1)


EVENTS = [
    Event("E1", "Hand on the bottle", e1, "a hand link touches the bottle or its cap"),
    Event("E2", "Cap pushed and turned off", e2, "the cap >= 5 mm above h_free and off the neck, after a NET >= 80 % of "
                                                 "the thread turn CCW, a hand on it and the push (shell depressed + NET "
                                                 "axial hand force) on >= 50 % of the turning frames"),
    Event("E3", "A tablet shaken out", e3, "after the cap is off: a tablet that started in the bottle leaves its "
                                           "interior, the body having tilted the bottle >= 45 deg in the 0.5 s before"),
    Event("E4", "Today's lid opened", e4, "Wednesday's lid (compartment 3) >= 60 deg open from its pose, matching the "
                                          "hinge's angle, a body link on the lid in the 1 s before"),
    Event("E5", "A tablet put in today's compartment", e5,
          "after E3 and E4: a tablet from the bottle at rest in compartment 3 (< 1 cm/s, no hand, 0.5 s), carried in: a "
          "hand on it, or the bottle tilted over the compartment, in the 0.3 s before it entered"),
    Event("E6", "Today's lid closed", e6, "after E5: the lid within 5 deg of its seat, a body link on it in the 1 s "
                                          "before"),
    Event("E7", "Cap pushed and turned back on", e7, "after the cap came off and E3: seated after >= 90 % of the turn "
                                                     "CW, a hand on it and the push on >= 50 % of the turning frames"),
    Event("E8", "Hands home", e8, "after E6 and E7: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_unscrew(ctx):
    f, info = unscrewed(ctx)
    if f is not None:
        return ItemResult(1.0, info, f"The cap came off at {ctx.fmt_t(f)} after {info['ccw_deg']:.0f} deg of "
                                     f"counter-clockwise turn, pushed down on {info['push_frac']:.0%} and touched by a "
                                     f"hand on {info['hand_frac']:.0%} of the turning frames.")
    if info.get("off_frame") is None:
        return ItemResult(0.0, info, "The cap never came off the bottle.")
    return ItemResult(0.0, info, f"The cap came off but not by a push-and-turn: {info['ccw_deg']:.0f} deg CCW (needs "
                                 f"{UNSCREW_FRAC:.0%} of the thread's turn), push on {info['push_frac']:.0%} and a hand "
                                 f"on {info['hand_frac']:.0%} of the turning frames (needs {PUSH_FRAC:.0%} / "
                                 f"{TURN_HAND_FRAC:.0%}).")


def check_screw(ctx):
    f, info = screwed(ctx)
    if f is not None:
        return ItemResult(1.0, info, f"The cap was pushed and screwed back on, seated at {ctx.fmt_t(f)} after "
                                     f"{info['cw_deg']:.0f} deg clockwise (needs {info['need_deg']:.0f}).")
    if "cw_deg" in info:
        return ItemResult(0.0, info, f"The cap was seated but not screwed on by a push-and-turn: {info['cw_deg']:.0f} "
                                     f"deg clockwise (needs {info['need_deg']:.0f}), push on {info['push_frac']:.0%}, "
                                     f"hand on {info['hand_frac']:.0%} of the turning frames.")
    return ItemResult(0.0, info, f"The cap was not put back on after the tablet came out ({info['why']}).")


def end_count(ctx, k):
    """Tablets from the bottle in compartment k at the last frame, untouched by a hand over the last 0.5 s (hole 9)."""
    n = B.n_frames(PILL_STILL_S, ctx.hz)
    touched = hand_on_pill(ctx)[-n:].any(axis=0)
    return int((in_comp(ctx, k)[-1] & ~touched).sum())


def check_one_pill(ctx):
    n = end_count(ctx, TODAY)
    score = ONE_PILL.get(n, 0.0)
    return ItemResult(score, {"n_today": n},
                      f"At the end compartment {TODAY} (Wednesday) holds {n} tablet(s) from the bottle "
                      f"(exactly one = full credit, two = {ONE_PILL[2]}, otherwise 0).")


def lid_shut_end(ctx, k):
    n = B.n_frames(PILL_STILL_S, ctx.hz)
    return bool(lid_angle(ctx, k)[-1] <= LID_SHUT and not body_on(ctx, LIDS[k])[-n:].any())


def check_today_closed(ctx):
    a = float(lid_angle(ctx, TODAY)[-1] / DEG)
    ok = lid_shut_end(ctx, TODAY)
    return ItemResult(1.0 if ok else 0.0, {"lid_deg": a},
                      f"Wednesday's lid ends {a:.1f} deg open (closed = <= {LID_SHUT / DEG:.0f} deg with no hand on it "
                      f"over the last 0.5 s).")


def check_others(ctx):
    s = sc(ctx)
    others = [k for k in range(s.n) if k != TODAY]
    wrong = sum(end_count(ctx, k) for k in others)
    shut = [bool(lid_angle(ctx, k)[-1] <= LID_SHUT) for k in others]
    score = 0.5 * (wrong == 0) + 0.5 * all(shut)
    return ItemResult(score, {"tablets_elsewhere": wrong, "open_lids": [k for k, ok in zip(others, shut) if not ok]},
                      f"The other compartments end with {wrong} tablet(s) in them and "
                      f"{sum(not x for x in shut)} lid(s) open (half credit each: none of either).")


def check_spill(ctx):
    st = started(ctx)
    out = st & ~in_bottle(ctx)[-1] & ~in_any_comp(ctx)[-1]
    n = int(out.sum())
    return ItemResult(float(B.ramp(n, SPILL_FULL, SPILL_ZERO)), {"spilled": n},
                      f"{n} tablet(s) end outside the bottle and the organizer (full credit {SPILL_FULL}, none at "
                      f"{SPILL_ZERO}).")


def turning_any(ctx):
    return turning(ctx, +1) | turning(ctx, -1)


def check_steady(ctx):
    m = turning_any(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "The cap was never turned on its thread.")
    on_r = (K.touching(ctx, K.hand("R").links, CAP) & m).sum()
    on_l = (K.touching(ctx, K.hand("L").links, CAP) & m).sum()
    other = "L" if on_r >= on_l else "R"
    v = float((m & K.touching(ctx, K.hand(other).links, K.obj_entities(ctx, BOT))).sum() / m.sum())
    return ItemResult(float(min(1.0, v / STEADY_FRAC)), {"steady_frac": v, "steady_hand": other},
                      f"While the cap turned, the other hand ({other}) held the bottle {v:.0%} of the time (full credit "
                      f">= {STEADY_FRAC:.0%}).")


def check_push_force(ctx):
    m = turning_any(ctx)
    if not m.any():
        return ItemResult(0.0, {}, "The cap was never turned on its thread.")
    pk = float(axial_push(ctx)[m].max())
    return ItemResult(float(B.ramp(pk, PUSH_N_FULL, PUSH_N_ZERO)), {"peak_push_N": pk},
                      f"Peak NET push on the cap while turning it: {pk:.1f} N (full credit <= {PUSH_N_FULL:.0f} N, 0 at "
                      f"{PUSH_N_ZERO:.0f} N; the cap engages at {sc(ctx).engage_N:.1f} N).")


def held(ctx, obj):
    return ctx.memo(("held", obj), lambda: K.grasped_by(ctx, "R", obj).holds | K.grasped_by(ctx, "L", obj).holds)


def bottle_mass(ctx):
    c = K.obj_const(ctx, BOT)
    part = ctx.C.get("particles") or {}
    return float(c.get("mass", 0.02)) + float(K.obj_const(ctx, CAP).get("mass", 0.0)) \
        + float(part.get("mass_each", 0.0)) * int(part.get("N", 0))


def shake_holder(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return "R"
    lo = max(0, f3 - B.n_frames(SHAKE_BEFORE_S, ctx.hz))
    r = K.grasped_by(ctx, "R", BOT).holds[lo:f3 + 1].sum()
    l_ = K.grasped_by(ctx, "L", BOT).holds[lo:f3 + 1].sum()
    return "R" if r >= l_ else "L"


def check_grip(ctx):
    return K.check_grip_band(shake_holder(ctx), BOT, GRIP_BAND, mass=bottle_mass(ctx))(ctx)


def check_org_steady(ctx):
    """The organizer's NET horizontal slide accumulated over the frames no hand grasps it (hole 10: lifting it in the
    hand is not sliding), the largest excursion over the episode."""
    p, _ = K.obj_pose(ctx, ORG)
    free = ~held(ctx, ORG)
    dp = np.zeros_like(p)
    dp[1:] = np.diff(p, axis=0)
    dp[~free] = 0.0
    run = np.cumsum(dp[:, :2], axis=0)
    pk = float(np.linalg.norm(run, axis=1).max())
    return ItemResult(float(B.ramp(pk, ORG_SLIDE_FULL, ORG_SLIDE_ZERO)), {"slide_m": pk},
                      f"The organizer slid {100 * pk:.1f} cm while no hand held it (full credit <= "
                      f"{100 * ORG_SLIDE_FULL:.0f} cm, 0 at {100 * ORG_SLIDE_ZERO:.0f} cm).")


def check_drop_speed(ctx):
    pl = [x for x in placements(ctx) if x[0] >= (ctx.event("E3") or 0)]
    if not pl:
        return ItemResult(0.0, {}, "No tablet was put in today's compartment.")
    _, i, entry = pl[0]
    lo = max(0, entry - B.n_frames(CARRY_IN_S, ctx.hz))
    v = float(pill_speed(ctx)[lo:entry + 2, i].max())
    return ItemResult(float(B.ramp(v, DROP_V_FULL, DROP_V_ZERO)), {"entry_speed_m_s": v},
                      f"The tablet entered the compartment at up to {v:.2f} m/s (full credit <= {DROP_V_FULL} m/s, a "
                      f"5 cm drop; 0 at {DROP_V_ZERO} m/s, 15 cm).")


def bottle_back(ctx, f):
    n = B.n_frames(PILL_STILL_S, ctx.hz)
    up = K.tilt(ctx, BOT)[f] <= UPRIGHT_DEG * DEG
    on = K.touching(ctx, K.obj_entities(ctx, BOT), "table", threshold=K.OBJ_TOUCH_N)[f]
    free = not body_on(ctx, bottle_ents(ctx))[max(0, f - n):f + 1].any()
    return bool(up and on and free)


def check_home_both(ctx):
    r = K.check_home("R")(ctx)
    l_ = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l_.score), {"R": r.score, "L": l_.score}, f"Right: {r.note} Left: {l_.note}")


def first_onset(ctx):
    """The earlier wrist movement onset (either hand) before E1 (either hand may start: AUTHORING 14.1)."""
    fs = [K.onset(ctx, sd, 0, ctx.event("E1")) for sd in SIDES]
    fs = [f for f in fs if f is not None]
    return min(fs) if fs else None


def gate_both(a, b, what):
    def gate(ctx):
        return (ctx.event(a) is not None and ctx.event(b) is not None), f"{a} and {b} ({what}) not both detected"
    return gate


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in a workable order", 5,
         K.check_order([("E2", "<", "E3"), ("E3", "<", "E5"), ("E4", "<", "E5"), ("E5", "<", "E6"), ("E3", "<", "E7"),
                        ("E6", "<", "E8"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 3, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 5, K.check_time_band(first_onset, "E8", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         K.check_plausibility([BOT, CAP, ORG], furniture=["table", "chair"], reach=("R", ("onset", "E1"), "E1")),
         multiplier="progress"),
    Item("M5", "motion", "Both hands", "Both hands return to the lap", 3, check_home_both,
         gate=gate_both("E6", "E7", "lid closed, bottle recapped"), gate_label="E6+E7"),
    Item("M6", "motion", "Bottle", "The bottle is stood back upright on the table", 3,
         K.check_end_state({"bottle upright on the table, let go": bottle_back}),
         gate=K.gate_event("E7", "bottle recapped"), gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "The other hand steadies the bottle while the cap turns", 5, check_steady),
    Item("C2", "contact", "Cap hand", "A person-like push on the cap", 4, check_push_force,
         gate=K.gate_event("E2", "cap off"), gate_label="E2"),
    Item("C3", "contact", "All links", "Only the hands touch the bottle, cap, organizer and tablets; nothing else is "
                                       "touched", 6, K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Shaking hand", "A person-like grip on the bottle while shaking out", 5, check_grip,
         gate=K.gate_event("E3", "tablet shaken out"), gate_label="E3"),
    Item("C5", "contact", "Organizer", "The organizer is not pushed across the table", 5, check_org_steady,
         gate=K.gate_event("E4", "lid opened"), gate_label="E4"),
    Item("C6", "contact", "Tablet", "The tablet is dropped in from close above", 5, check_drop_speed,
         gate=K.gate_event("E5", "tablet put in"), gate_label="E5"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Cap", "The child-resistant cap is pushed and turned off", 5, check_unscrew),
    Item("X2", "manipulation", "Bottle", "A tablet is shaken out of the bottle", 3,
         K.check_event("E3", "Shaken out at {t}.", "No tablet left the bottle by a tilt of the body's (E3 not detected).")),
    Item("X3", "manipulation", "Lid", "Today's compartment is opened", 3,
         K.check_event("E4", "Opened at {t}.", "Wednesday's lid was not opened to 60 deg by the body (E4 not detected).")),
    Item("X4", "manipulation", "Organizer", "**Exactly one tablet in today's compartment** (the success criterion)", 15,
         check_one_pill, gate=K.gate_event("E5", "tablet put in"), gate_label="E5"),
    Item("X5", "manipulation", "Lid", "Today's compartment ends closed", 5, check_today_closed,
         gate=K.gate_event("E6", "lid closed"), gate_label="E6"),
    Item("X6", "manipulation", "Cap", "The bottle is recapped (pushed and turned on)", 7, check_screw,
         gate=K.gate_event("E2", "cap pushed and turned off"), gate_label="E2"),
    Item("X7", "manipulation", "Organizer", "The other compartments are left empty and closed", 4, check_others,
         gate=K.gate_event("E4", "lid opened"), gate_label="E4"),
    Item("X8", "manipulation", "Tablets", "No tablets are spilled", 3, check_spill,
         gate=K.gate_event("E3", "tablet shaken out"), gate_label="E3"),
]


def build_rubric() -> Rubric:
    return Rubric(task="pill_organizer", title="Fill a weekly pill organizer", items=list(ITEMS), events=list(EVENTS))
