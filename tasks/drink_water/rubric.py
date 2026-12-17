"""drink_water rubric: tasks/drink_water/source/hmg_rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Every scene number (table height and polygon, cap geometry and thread,
container profiles, particle volume) is read from log.constants (CONTRACT §4); the thresholds below are the spec's.

Judgment calls where the spec is ambiguous or needs data we do not have are marked  # CHOICE:  and summarised here:
  1. Held-for-duration events (E3, E5, E8, E12, E13, E15) are stamped at the *start* of the hold; "stationary" is
     forward-looking (still for >= 0.5 s from the frame). "After Ek" means strictly later frames.
  2. phi (cap yaw relative to the bottle) only counts while the cap touches the bottle (thread engagement is logged as
     a cap-bottle contact): stroke rotations, reversal totals and X9's net rotation use these gated increments, so
     carrying a loose cap around cannot fake a turn. X3's gate uses raw phi(E6) - phi(0), as written.
  3. E14 "cap seated": |h - h_seat| <= min(1.5 mm, 10 % of the thread travel h_free - h_seat). With this scene's
     3.2 mm pitch the spec's 1.5 mm would fire ~170 deg before the cap is down, i.e. during the 2nd of 3 strokes,
     which makes X9's "-0.9 phi_eng over [E13, E14]" gate unreachable and n_sc = 2 for a perfect re-screw. X9's gate
     is scaled accordingly: net rotation <= -0.9 x the thread rotation from h_free to the cap's height at E14
     (= -0.9 phi_eng when the cap is exactly at h_seat).
  4. E9 counts particles that left the bottle relative to frame 0 (robust to a few particles outside at t = 0);
     E10 needs a full 1 s look-ahead window inside the log.
  5. X3's gate (cap freed by turning the threads) zeroes the whole item, including its 1-point no-tightening part;
     "Gate: X3" on X4, X9, X10 means that same condition. X9's 1-point no-loosening part is only awarded if some
     screwing credit was earned (otherwise doing nothing would pass it).
  6. C8 counts contacts between body links and non-body entities only (self-contact is M7's business); water
     particles are excluded (spill is X7's business); torso links on the chair (backrest) are allowed in addition to
     the spec's list. "Table top" = contact normal out of the table within 45 deg of +z.
  7. Reach onsets (M6) need the wrist above 5 cm/s for >= 0.1 s (filters jitter). M7's LDLJ part passes if every
     detected reach has LDLJ >= -9.0 (velocity-based, wrist low-passed at 8 Hz). There is no mocap reference set yet:
     -9.0 is a placeholder near the low end of healthy point-to-point reaching (a single minimum-jerk reach is
     -5.3). Recalibrate on human demos.
  8. M2's "touches the seat" = pelvis link (Hips) - chair contact. X4's 3 cm margin is measured from the cap centre.
     X10 "on the table" = touching the table, xy inside the polygon and not below the table top.
  9. C4's "only the three distal links touch the cap" ignores non-body contacts (the table at the end of the carry).
 10. The spec's 0.5 N threshold is for (link, object) contacts. Object-object / object-furniture contacts (cap on
     table, cup on table, cap on bottle, ... on the floor) use 0.01 N: a resting 3 g cap or an empty cup weighs less
     than 0.5 N, so "the cap touches the table" would otherwise never hold.
 11. Re-screw phase (2026-11-14): the text has the bottle set down on the table
     before the right hand "screws the cap, rotating 3x" (assumption 6: the left hand still holds it there), and it
     names no forearm for the re-screw. Upright on the table the cap sits 7-9 cm below the seated shoulder, so the
     forearm cannot line up with the cap axis (a kinematic scan: a 24-38 deg stroke window). So for the screw
     phase only: (a) M4's drive signal is the right palm's rotation about the bottle axis relative to the bottle
     (`psi_hand`, per-frame increments summed), not forearm twist: the forearm, wrist or shoulder may drive the cap;
     finger gaiting (cap turns, palm does not) still fails; (b) a productive screw stroke needs |dphi| >=
     STROKE_MIN_SC = 15 deg (the sim body's measured upright strokes: 15-20 deg of cap per ~25 deg hand turn); (c) C7's count rule gives full credit for >= 3 productive strokes, 2 = half, no upper bound.
     The unscrew items (M3, C3: forearm twist, 3-5 strokes of >= 45 deg) are unchanged.
 12. Re-screw integrity (2026-11-14, found in test runs): (a) E14 "cap seated" also needs the
     cap centred on the bottle axis (lateral offset of the cap origin from the bottle's z axis <= 1.5 mm; the neck's
     play is ~0.5 mm) and cap-bottle contact. Height and tilt alone fired E14 for a cap carried past the bottle at
     the seat's height. (b) C6 (tripod while re-screwing) scores only if the cap turned >= 45 deg CW inside grip
     episodes in its window; a re-pinch held to the end of the episode without any turn earned C6 3 / 3.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import grasp as G
from hoigenbench.rubric import hygiene as HY
from hoigenbench.rubric import signals as S
from hoigenbench.rubric import strokes as ST
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.rubric.containers import Profile

DEG = np.pi / 180
# cyl rule 4 (wrap): the spec says no azimuth gap > 180 deg. Calibrated to 200 deg (2026-11-06): a good scripted
# power grasp on the 68 mm bottle with the body-v2 hand puts thumb and finger contacts 176-180 deg apart, so
# the 180 deg rule flickered (C1 missed 98% of frames). Spec section 4: thresholds a good demo fails are wrong.
CYL_MAX_GAP = 200 * DEG
LH, RH = SOMA.hand("L"), SOMA.hand("R")
HANDS = LH.links + RH.links

# ---- thresholds from hmg_rubric.md ------------------------------------------------------------------------------
HOLD_S = 0.2                # "held >= 0.2 s"
LIFT_M = 0.03               # E4: bottle base >= z_T + 3 cm
CAP_OFF_M = 0.005           # E6: h >= h_free + 5 mm
POUR_START = 0.005          # E9: >= 0.5 % of N outside the bottle
POUR_END = 0.001            # E10: count changes < 0.1 % of N over the next 1 s
SET_TILT = 10 * DEG         # E11
SEAT_TOL_M = 0.0015         # E14 (see CHOICE 3)
SEAT_TOL_FRAC = 0.10        # CHOICE 3: ... and <= 10 % of the thread travel
SEAT_AXIS = 5 * DEG         # E14
SEAT_LATERAL_M = 0.0015     # CHOICE 12: E14 also needs the cap on the bottle axis (lateral offset)
TURN_GATE_SC = 45 * DEG     # CHOICE 12: C6 needs >= 45 deg of CW cap rotation inside grips
HOME_M, HOME_ANG = 0.05, 30 * DEG   # E16 / M8
STROKE_MIN = 45 * DEG
STROKE_MIN_SC = 15 * DEG    # CHOICE 11: productive re-screw stroke (bottle upright on the table); set from the
                            # measured upright strokes (15-20 deg of cap per ~25 deg whole-hand turn), 2026-11-14
RELEASE_S, COUNTER_MAX = 0.050, 10 * DEG
ONSET_V = 0.05              # M6: onset = wrist speed > 5 cm/s
ONSET_SUSTAIN_S = 0.1       # CHOICE 7
LDLJ_MIN = -9.0             # CHOICE 7 (placeholder for "5th percentile of a human mocap reference set")
LDLJ_CUTOFF_HZ = 8.0
TABLE_TOP_NZ = np.cos(45 * DEG)     # CHOICE 6
OBJ_TOUCH_N = 0.01                  # CHOICE 10: object-object / object-furniture contacts


# ---- scene constants --------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        self.C = C
        tab = C["table"]
        self.z_T = float(tab["z_top"])
        self.poly = np.asarray(tab["polygon"], dtype=np.float64)
        self.table = tab.get("entity", "table")
        self.chair = C.get("chair", {}).get("entity", "chair")
        self.floor = "floor"
        obj = C["objects"]
        self.bottle_c, self.cap_c, self.cup_c = obj["bottle"], obj["cap"], obj["cup"]
        self.bottle, self.cap, self.cup = "bottle", "cap", "cup"            # logged object names
        self.e_bottle = self.bottle_c.get("entity", "bottle")
        self.e_cap = self.cap_c.get("entity", "cap")
        self.e_cup = self.cup_c.get("entity", "cup")
        self.shoulder_z = float(self.bottle_c["shoulder_z"])
        self.mouth_z = float(self.bottle_c["mouth_z"])
        self.R_cap = float(self.cap_c["R_cap"])
        self.h_seat = float(self.cap_c["h_seat"])
        self.h_free = float(self.cap_c["h_free"])
        self.phi_eng = float(self.cap_c["phi_eng"])
        self.rim_z = float(self.cup_c["rim_z"])
        self.inner_height = float(self.cup_c["inner_height"])
        self.bottle_prof = Profile(self.bottle_c["interior_profile"])
        self.cup_prof = Profile(self.cup_c["interior_profile"])
        part = C.get("particles", {})
        self.water = part.get("entity", "water")
        self.v_p = float(part["v_p"]) if "v_p" in part else None
        self.N_const = part.get("N")
        self.travel = self.h_free - self.h_seat
        self.seat_tol = min(SEAT_TOL_M, SEAT_TOL_FRAC * self.travel)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


# ---- signals ----------------------------------------------------------------------------------------------------
def pose(ctx, name):
    return ctx.memo(("pose", name), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.obj_pose(name)))


def lpose(ctx, link):
    return ctx.memo(("lpose", link), lambda: tuple(np.asarray(a, np.float64) for a in ctx.log.link_pose(link)))


def phi(ctx):
    """Cap yaw relative to the bottle about the bottle axis, unwrapped; + = CCW from above (loosening)."""
    s = sc(ctx)
    return ctx.memo("phi", lambda: S.relative_yaw(pose(ctx, s.bottle)[1], pose(ctx, s.cap)[1]))


def h(ctx):
    """Cap offset along the bottle axis, relative to the bottle frame."""
    def build():
        s = sc(ctx)
        pb, qb = pose(ctx, s.bottle)
        pc, _ = pose(ctx, s.cap)
        return S.qinvrot(qb, pc - pb)[:, 2]
    return ctx.memo("h", build)


def oc(ctx, a, b):
    """Object-object / object-furniture contact episodes (CHOICE 10)."""
    return ctx.ct.c(a, b, threshold=OBJ_TOUCH_N)


def cap_on(ctx):
    s = sc(ctx)
    return oc(ctx, s.e_cap, s.e_bottle)


def dphi(ctx):
    """CHOICE 2: phi increments only while the cap touches the bottle (threads / neck)."""
    return ctx.memo("dphi", lambda: ST.gated_increments(phi(ctx), cap_on(ctx)))


def psi(ctx):
    """Right forearm twist: twist of the R hand relative to the R upper arm about the forearm axis."""
    def build():
        _, qa = lpose(ctx, RH.upper_arm)
        pe, _ = lpose(ctx, RH.forearm)
        pw, qh = lpose(ctx, RH.palm)
        return S.forearm_twist(qa, qh, pe, pw)
    return ctx.memo("psi", build)


def psi_hand(ctx):
    """CHOICE 11: right palm's rotation about the bottle axis, relative to the bottle (re-screw drive signal).
    Per-frame increments of the palm's orientation in the bottle frame, twist about the bottle's local z, summed:
    exact for rotation about the axis whatever the palm's orientation; swing contributes ~0."""
    def build():
        s = sc(ctx)
        _, qb = pose(ctx, s.bottle)
        _, qh = lpose(ctx, RH.palm)
        q_rel = S.qmul(S.qconj(qb), qh)                                  # palm in the bottle frame
        if len(q_rel) < 2:
            return np.zeros(len(q_rel))
        dq = S.qmul(q_rel[1:], S.qconj(q_rel[:-1]))                      # increment, expressed in the bottle frame
        dq = np.where(dq[:, :1] < 0, -dq, dq)                            # shortest rotation
        inc = S.twist_angle(dq, np.array([0.0, 0.0, 1.0]))
        inc = (inc + np.pi) % (2 * np.pi) - np.pi
        return np.concatenate([[0.0], np.cumsum(inc)])
    return ctx.memo("psi_hand", build)


def cyl_L(ctx):
    s = sc(ctx)
    return G.cyl(ctx, LH, s.e_bottle, below_z=s.shoulder_z, forbid=(s.e_cap,), max_gap=CYL_MAX_GAP)


def cyl_R(ctx):
    return G.cyl(ctx, RH, sc(ctx).e_cup, max_gap=CYL_MAX_GAP)


def tri_R(ctx):
    s = sc(ctx)
    return G.tripod(ctx, RH, s.e_cap, radius=s.R_cap)


def still(ctx, obj):
    return ctx.memo(("still", obj), lambda: B.stationary(*pose(ctx, obj), ctx.hz))


def particles(ctx):
    return ctx.log.arrays.get("particles")


def n_particles(ctx) -> int:
    P = particles(ctx)
    if P is not None and P.ndim == 3:
        return int(P.shape[1])
    return int(sc(ctx).N_const or 0)


def in_bottle(ctx):
    """(T, N) particle centres inside the bottle interior."""
    def build():
        s = sc(ctx)
        P = particles(ctx)
        if P is None or P.size == 0:
            return np.zeros((ctx.T, 0), bool)
        pb, qb = pose(ctx, s.bottle)
        return s.bottle_prof.inside(P, pb, qb)
    return ctx.memo("in_bottle", build)


def in_cup_at(ctx, f: int):
    def build():
        s = sc(ctx)
        P = particles(ctx)
        if P is None or P.size == 0:
            return np.zeros(0, bool)
        pc, qc = pose(ctx, s.cup)
        return s.cup_prof.inside(P[f:f + 1], pc[f:f + 1], qc[f:f + 1])[0]
    return ctx.memo(("in_cup", f), build)


def fill_at(ctx, f: int) -> tuple[float, int]:
    """Fill fraction f = water height / cup inner height at frame f, from the in-cup volume (count * v_p)."""
    s = sc(ctx)
    n = int(in_cup_at(ctx, f).sum())
    V = n * s.v_p
    return float(s.cup_prof.height_for_volume(V) / s.inner_height), n


def hand_on(ctx, hand_links, objs):
    return ctx.ct.c(hand_links, objs)


def world_point(ctx, obj, local):
    p, q = pose(ctx, obj)
    return S.qrot(q, np.broadcast_to(np.asarray(local, np.float64), p.shape)) + p


# ---- events -----------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(lpose(ctx, LH.palm)[0][:, 2] > sc(ctx).z_T)


def e2(ctx):
    return B.first_true(lpose(ctx, RH.palm)[0][:, 2] > sc(ctx).z_T)


def e3(ctx):
    return B.first_held(cyl_L(ctx).holds, ctx.hz, HOLD_S)


def e4(ctx):
    s = sc(ctx)
    base_z = pose(ctx, s.bottle)[0][:, 2]
    ok = ~oc(ctx, s.e_bottle, s.table) & (base_z >= s.z_T + LIFT_M) & cyl_L(ctx).holds
    return B.first_true(ok)


def e5(ctx):
    return B.first_held(tri_R(ctx).holds, ctx.hz, HOLD_S, 0, before=ctx.event("E6"))


def e6(ctx):
    s = sc(ctx)
    return B.first_true(~cap_on(ctx) & (h(ctx) >= s.h_free + CAP_OFF_M))


def e7(ctx):
    s = sc(ctx)
    ok = oc(ctx, s.e_cap, s.table) & ~hand_on(ctx, HANDS, s.e_cap) & still(ctx, s.cap)
    return B.first_true(ok)


def e8(ctx):
    return B.first_held(cyl_R(ctx).holds, ctx.hz, HOLD_S)


def bottle_count(ctx):
    return ctx.memo("bottle_count", lambda: in_bottle(ctx).sum(axis=1))


def e9(ctx):
    N = n_particles(ctx)
    if N == 0:
        return None
    ib = in_bottle(ctx)
    left = (~ib & ib[0]).sum(axis=1)                 # CHOICE 4: particles that were inside at t=0 and are now out
    # only after the cap is off: particles squeezed through the bottle wall by a forceful grasp are not a pour (a
    # replay of an earlier Fable run leaked 15 with the cap on, and the spurious E9-E12 chain raised its progress; 2026-11-08)
    return B.first_true(left >= POUR_START * N, B.after(ctx.event("E6")))


def e10(ctx):
    e9_ = ctx.event("E9")
    if e9_ is None:
        return None
    c = bottle_count(ctx).astype(np.float64)
    n = B.n_frames(1.0, ctx.hz)
    if len(c) <= n:
        return None
    w = np.lib.stride_tricks.sliding_window_view(c, n + 1)        # (T-n, n+1): frames f .. f+n
    dev = np.abs(w - w[:, :1]).max(axis=1)
    ok = np.zeros(len(c), bool)
    ok[: len(dev)] = dev < POUR_END * n_particles(ctx)
    return B.first_true(ok, e9_ + 1)


def e11(ctx):
    s = sc(ctx)
    ok = (oc(ctx, s.e_bottle, s.table) & (S.tilt(pose(ctx, s.bottle)[1]) <= SET_TILT) & still(ctx, s.bottle))
    return B.first_true(ok, B.after(ctx.event("E10")))


def e12(ctx):
    return B.first_held(~hand_on(ctx, RH.links, sc(ctx).e_cup), ctx.hz, HOLD_S, B.after(ctx.event("E10")))


def e13(ctx):
    return B.first_held(tri_R(ctx).holds, ctx.hz, HOLD_S, B.after(ctx.event("E7")))


def lateral(ctx):
    """CHOICE 12: distance of the cap origin from the bottle's axis, in the bottle frame."""
    def build():
        s = sc(ctx)
        pb, qb = pose(ctx, s.bottle)
        pc, _ = pose(ctx, s.cap)
        rel = S.qinvrot(qb, pc - pb)
        return np.hypot(rel[:, 0], rel[:, 1])
    return ctx.memo("lateral", build)


def seated(ctx):
    s = sc(ctx)
    ang = S.axis_angle_between(pose(ctx, s.cap)[1], pose(ctx, s.bottle)[1])
    return ((np.abs(h(ctx) - s.h_seat) <= s.seat_tol) & (ang <= SEAT_AXIS)
            & (lateral(ctx) <= SEAT_LATERAL_M) & np.asarray(cap_on(ctx), bool))       # CHOICE 12


def e14(ctx):
    return B.first_true(seated(ctx), B.after(ctx.event("E13")))


def e15(ctx):
    s = sc(ctx)
    free = ~hand_on(ctx, HANDS, [s.e_bottle, s.e_cap, s.e_cup])
    return B.first_held(free, ctx.hz, HOLD_S, B.after(ctx.event("E14")))


def home_mask(ctx, hand):
    p, q = lpose(ctx, hand.palm)
    d = np.linalg.norm(p - p[0], axis=-1)
    a = S.qdist(np.broadcast_to(q[0], q.shape), q)
    return (d <= HOME_M) & (a <= HOME_ANG) & B.stationary(p, q, ctx.hz), d, a


def e16(ctx):
    ok = home_mask(ctx, LH)[0] & home_mask(ctx, RH)[0]
    return B.first_true(ok, B.after(ctx.event("E15")))


EVENTS = [
    Event("E1", "L hand up", e1, "L wrist z > z_T"),
    Event("E2", "R hand up", e2, "R wrist z > z_T"),
    Event("E3", "L grasps bottle", e3, "cyl(L, bottle) held >= 0.2 s"),
    Event("E4", "Bottle lift-off", e4, "no bottle-table contact and base >= z_T + 3 cm, while cyl(L, bottle)"),
    Event("E5", "R pinches cap", e5, "tripod(R, cap) held >= 0.2 s, before E6"),
    Event("E6", "Cap off", e6, "no cap-bottle contact and h >= h_free + 5 mm"),
    Event("E7", "Cap on table", e7, "cap touches the table, no hand touches it, cap stationary"),
    Event("E8", "R grasps cup", e8, "cyl(R, cup) held >= 0.2 s"),
    Event("E9", "Pour start", e9, "after E6: >= 0.5% of N particles outside the bottle interior"),
    Event("E10", "Pour end", e10, "after E9: in-bottle count changes < 0.1% of N over the next 1 s"),
    Event("E11", "Bottle set down", e11, "after E10: bottle on the table, tilt <= 10 deg, stationary"),
    Event("E12", "R releases cup", e12, "after E10: no R-hand-cup contact for >= 0.2 s"),
    Event("E13", "R re-pinches cap", e13, "after E7: tripod(R, cap) held >= 0.2 s"),
    Event("E14", "Cap seated", e14, "after E13: |h - h_seat| <= tol and cap/bottle axes within 5 deg"),
    Event("E15", "Hands released", e15, "after E14: no hand touches bottle, cap or cup for >= 0.2 s"),
    Event("E16", "Hands home", e16, "after E15: both wrists within 5 cm and 30 deg of t=0, stationary"),
]


# ---- turn strokes -----------------------------------------------------------------------------------------------
def phase(ctx, which: str) -> dict:
    """Strokes of the unscrew ('un', [E5, E6], CCW) or screw ('sc', [E13, E14], CW) phase."""
    def build():
        a, b, direction = ("E5", "E6", +1) if which == "un" else ("E13", "E14", -1)
        sl = ctx.window(a, b)
        s = sc(ctx)
        grips = ST.episodes_in(ST.grip_mask(ctx, RH, s.e_cap), sl)
        d = dphi(ctx)
        allst, prod = ST.turn_strokes(grips, d, direction, STROKE_MIN if which == "un" else STROKE_MIN_SC)
        ps = psi(ctx) if which == "un" else psi_hand(ctx)            # CHOICE 11
        for st in allst:
            st.dpsi = float(ps[st.end] - ps[st.start])
        gaps = ST.release_gaps(prod, hand_on(ctx, RH.links, s.e_cap), d, direction, ctx.hz, RELEASE_S,
                               COUNTER_MAX)
        for g, st0, st1 in zip(gaps, prod[:-1], prod[1:]):
            g.dpsi = float(ps[st1.start] - ps[st0.end])
        return {"window": sl, "grips": grips, "all": allst, "prod": prod, "gaps": gaps, "dir": direction,
                "n": len(prod)}
    return ctx.memo(("phase", which), build)


def forearm_check(ctx, which: str) -> ItemResult:
    ph = phase(ctx, which)
    prod, gaps = ph["prod"], ph["gaps"]
    n = len(prod)
    passes, detail, reasons = 0, [], []
    for k, st in enumerate(prod):
        a = abs(st.dpsi) >= 0.5 * abs(st.dphi)
        if k < n - 1:
            g = gaps[k]
            b = (np.sign(g.dpsi) == -np.sign(st.dpsi) and st.dpsi != 0) and abs(g.dpsi) >= 0.5 * abs(st.dpsi)
        else:
            b = True                                   # the last stroke is exempt from the return stroke
        passes += a and b
        d = st.as_dict(ctx.t)
        d.update(drive=bool(a), ret=bool(b), twist_ratio=abs(st.dpsi) / max(abs(st.dphi), 1e-9))
        if k < n - 1:
            d["return_dpsi_deg"] = float(np.degrees(gaps[k].dpsi))
        detail.append(d)
        sig = "twist" if which == "un" else "hand rotation"
        if not a:
            reasons.append(f"stroke {k + 1} {sig} {abs(st.dpsi) / max(abs(st.dphi), 1e-9):.2f}x cap rotation")
        elif not b:
            reasons.append(f"stroke {k + 1} has no return {sig}")
    denom = max(n, 3)
    name = "unscrew" if which == "un" else "screw"
    drive = ("forearm twist" if which == "un" else "hand rotation about the bottle axis")
    if ph["window"] is None:
        note = f"No {name} phase (E{'5' if which == 'un' else '13'} not detected); 0 strokes."
    else:
        note = f"{passes} of {denom} {name} strokes passed ({drive} >= 0.5x cap rotation, then a return)"
        if n < 3:
            note += f"; only {n} productive stroke{'s' if n != 1 else ''} (score divides by 3)"
        note += (": " + "; ".join(reasons) + ".") if reasons else "."
    return ItemResult(passes / denom, {"n_strokes": n, "strokes": detail}, note)


STROKES_OK = (3, 5)     # "rotating 3x": 3-5 productive strokes get full credit (2026-11-14; was exactly 3)


def count_rule(n: int, which: str = "un") -> float:
    lo, hi = STROKES_OK
    if which == "sc":                                   # CHOICE 11: >= 3 re-screw strokes, no upper bound
        return 1.0 if n >= lo else (0.5 if n == lo - 1 else 0.0)
    return 1.0 if lo <= n <= hi else (0.5 if n in (lo - 1, hi + 1) else 0.0)


def stroke_count_check(ctx, which: str, w_count: float, w_rel: float) -> ItemResult:
    ph = phase(ctx, which)
    n = ph["n"]
    cnt = count_rule(n, which)
    gaps = ph["gaps"]
    rel = (sum(g.valid for g in gaps) / (n - 1)) if n > 1 else 0.0
    score = (w_count * cnt + w_rel * rel) / (w_count + w_rel)
    name = "n_un" if which == "un" else "n_sc"
    bad = [f"gap {i + 1}: " + (f"release {g.release_s * 1000:.0f} ms" if g.release_s < RELEASE_S else
                                f"counter-rotates {np.degrees(g.counter):.0f} deg")
           for i, g in enumerate(gaps) if not g.valid]
    need = "needs 3-5" if which == "un" else "needs >= 3"
    note = f"{name} = {n} productive strokes ({need}); {sum(g.valid for g in gaps)} of {max(n - 1, 0)} gaps are " \
           f"valid releases" + (f" ({'; '.join(bad)})." if bad else ".")
    return ItemResult(score, {name: n, "count_score": cnt, "release_frac": rel,
                              "strokes": [s.as_dict(ctx.t) for s in ph["prod"]],
                              "gaps": [g.as_dict(ctx.t) for g in gaps]}, note)


def tripod_check(ctx, which: str) -> ItemResult:
    ph = phase(ctx, which)
    sl = ph["window"]
    if sl is None:
        return ItemResult(0.0, {}, "Phase not reached (window start undetected).")
    grip = np.zeros(ctx.T, bool)
    for s0, s1 in ph["grips"]:
        grip[s0:s1 + 1] = True
    nf = int(grip.sum())
    if nf == 0:
        return ItemResult(0.0, {"grip_frames": 0}, "No grip-episode frames on the cap in this phase.")
    if which == "sc":                                   # CHOICE 12: no credit for a pinch that never screws
        turned = float(np.clip(-dphi(ctx)[grip], 0.0, None).sum())
        if turned < TURN_GATE_SC:
            return ItemResult(0.0, {"grip_frames": nf, "turned_cw_deg": np.degrees(turned)},
                              f"The cap turned only {np.degrees(turned):.0f} deg CW inside grips in the re-screw "
                              f"window (needs >= {np.degrees(TURN_GATE_SC):.0f}): no re-screwing to score.")
    tp = tri_R(ctx)
    q = float(tp.holds[grip].mean())
    fails = {k: float((~m[grip]).mean()) for k, m in tp.parts.items()}
    worst = max(fails, key=fails.get)
    note = f"Tripod holds on {q:.0%} of {nf} grip-episode frames"
    note += f"; most common failure: {tp.labels[worst]} ({fails[worst]:.0%})." if fails[worst] > 0 else "."
    return ItemResult(B.ramp(1 - q, 0.10, 0.50), {"q": q, "grip_frames": nf, "fail_frac": fails}, note)


# ---- motion -----------------------------------------------------------------------------------------------------
def first_unscrew_stroke(ctx):
    prod = phase(ctx, "un")["prod"]
    return prod[0].start if prod else None


def check_m1(ctx):
    E = ctx.events
    E["S1"] = first_unscrew_stroke(ctx)
    cons = [("E1", "<", "E3"), ("E3", "<", "E4"), ("E1", "<=", "E2"), ("E4", "<", "S1"), ("E5", "<", "E6"),
            ("E6", "<", "E7"), ("E7", "<", "E8"), ("E8", "<", "E9"), ("E10", "<", "E11"), ("E11", "<", "E13"),
            ("E12", "<", "E13"), ("E13", "<", "E14"), ("E14", "<", "E15"), ("E15", "<", "E16")]
    out, fail = [], []
    for a, op, b in cons:
        ok = B.ev_le(E[a], E[b]) if op == "<=" else B.ev_lt(E[a], E[b])
        lab = f"{a}{op}{b}".replace("S1", "first unscrew stroke")
        out.append({"c": lab, "holds": ok})
        if not ok:
            miss = [x for x in (a, b) if E[x] is None]
            fail.append(lab + (f" ({'/'.join(miss).replace('S1', 'stroke')} undetected)" if miss else ""))
    n = sum(o["holds"] for o in out)
    note = f"{n}/14 precedence constraints hold" + (f"; failing: {', '.join(fail[:5])}" +
                                                     (" ..." if len(fail) > 5 else "") if fail else "") + "."
    return ItemResult(n / 14, {"constraints": out}, note)


def check_m2(ctx):
    s = sc(ctx)
    seat = ctx.ct.c(SOMA.pelvis, s.chair)
    frac_seat = B.frac(seat)
    p = np.asarray(ctx.log.arrays["root_pos"], np.float64)
    disp = float(np.linalg.norm(p - p[0], axis=-1).max())
    a, b = frac_seat >= 0.98, disp <= 0.10
    note = f"Pelvis on the seat {frac_seat:.0%} of frames (needs 98%); max pelvis displacement {disp * 100:.1f} cm " \
           f"(limit 10 cm)."
    return ItemResult((a + b) / 2, {"seat_contact_frac": frac_seat, "pelvis_max_disp_m": disp}, note)


def check_m3(ctx):
    return forearm_check(ctx, "un")


def check_m4(ctx):
    return forearm_check(ctx, "sc")


def check_m5(ctx):
    s = sc(ctx)
    f = ctx.event("E9")
    if f is None:
        return ItemResult(0.0, {}, "Pour start (E9) not detected.")
    mouth = world_point(ctx, s.bottle, [0, 0, s.mouth_z])[f, 2]
    rim = world_point(ctx, s.cup, [0, 0, s.rim_z])[f, 2]
    dz = float(mouth - rim)
    return ItemResult(float(dz >= 0.01), {"mouth_above_rim_m": dz},
                      f"At pour start ({ctx.fmt_t(f)}) the bottle mouth is {dz * 100:.1f} cm above the cup rim "
                      f"(needs >= 1 cm).")


def reaches(ctx) -> list[dict]:
    def build():
        hz = ctx.hz
        pl = lpose(ctx, LH.palm)[0]
        pr = lpose(ctx, RH.palm)[0]
        E = ctx.events
        on_l = B.onset(B.lin_speed(pl, hz), hz, ONSET_V, 0, E["E3"], ONSET_SUSTAIN_S)
        on_r = B.onset(B.lin_speed(pr, hz), hz, ONSET_V, 0, E["E5"], ONSET_SUSTAIN_S)
        specs = [("L->bottle", "L", on_l, E["E3"]), ("R->cap", "R", on_r, E["E5"]),
                 ("R->cup", "R", E["E7"], E["E8"]), ("R->cap again", "R", E["E12"], E["E13"])]
        out = []
        for name, side, a, b in specs:
            r = {"name": name, "side": side, "start": a, "end": b, "rho": None}
            if a is not None and b is not None and b > a:
                p = pl if side == "L" else pr
                r["rho"] = S.straightness(p[a:b + 1])
                r["path_m"] = S.path_length(p[a:b + 1])
            out.append(r)
        return out
    return ctx.memo("reaches", build)


def check_m6(ctx):
    rs = reaches(ctx)
    scores = [B.ramp(r["rho"], 1.6, 2.5) if r["rho"] is not None else 0.0 for r in rs]
    parts = [f"{r['name']} {r['rho']:.2f}" if r["rho"] is not None else f"{r['name']} missing" for r in rs]
    return ItemResult(float(np.mean(scores)), {"reaches": rs, "scores": scores},
                      "Path ratios (path / straight line; full credit <= 1.6): " + ", ".join(parts) + ".")


def check_m7(ctx):
    s = sc(ctx)
    log, ct, hz = ctx.log, ctx.ct, ctx.hz
    body = HY.body_entities(log)
    jl = HY.joint_limit_excess(log)
    a = jl["max_excess_rad"] <= 2 * DEG
    pen = HY.max_depth(ct, body, [s.e_bottle, s.e_cap, s.e_cup, s.table, s.chair])
    b = pen["depth"] <= 0.005
    sp = HY.self_penetration(ct, log)
    c = sp["depth"] <= 0.005
    vl, _ = HY.max_speed(lpose(ctx, LH.palm)[0], hz)
    vr, _ = HY.max_speed(lpose(ctx, RH.palm)[0], hz)
    vp, _ = HY.max_speed(np.asarray(log.arrays["root_pos"], np.float64), hz)
    d = max(vl, vr) <= 2.0 and vp <= 0.3
    ld = []
    for r in reaches(ctx):
        if r["rho"] is None:
            continue
        v, j = ctx.memo(("deriv", r["side"]), lambda side=r["side"]: HY.filtered_derivatives(
            lpose(ctx, (LH if side == "L" else RH).palm)[0], hz, LDLJ_CUTOFF_HZ))
        ld.append((r["name"], HY.ldlj(v, j, hz, r["start"], r["end"])))
    vals = [x for _, x in ld if np.isfinite(x)]
    e = bool(vals) and all(x >= LDLJ_MIN for x in vals)
    checks = {"joint limits": a, "penetration": b, "self-penetration": c, "speed caps": d, "smoothness": e}
    fails = [k for k, v in checks.items() if not v]
    note = f"{sum(checks.values())}/5 plausibility checks pass"
    detail = {"joint limits": f"{np.degrees(jl['max_excess_rad']):.1f} deg over at {jl['joint']}",
              "penetration": f"{pen['depth'] * 1000:.1f} mm ({pen['pair']})",
              "self-penetration": f"{sp['depth'] * 1000:.1f} mm ({sp['pair']})",
              "speed caps": f"wrist {max(vl, vr):.2f} m/s, pelvis {vp:.2f} m/s",
              "smoothness": ("LDLJ " + ", ".join(f"{x:.1f}" for x in vals) + f" (min {LDLJ_MIN})") if vals
              else "no reach detected"}
    note += ("; failing: " + "; ".join(f"{k} {detail[k]}" for k in fails) + ".") if fails else "."
    ev = {"checks": checks, "joint_limit": jl, "penetration": pen, "self_penetration": sp,
          "wrist_speed_max": max(vl, vr), "pelvis_speed_max": vp, "ldlj": dict(ld), "ldlj_min": LDLJ_MIN}
    return ItemResult(sum(checks.values()) / 5, ev, note)


def check_m8(ctx):
    scores, parts, ev = [], [], {}
    for hand in (LH, RH):
        p, q = lpose(ctx, hand.palm)
        d = float(np.linalg.norm(p[-1] - p[0]))
        ang = float(S.qdist(q[0], q[-1]))
        sc_ = B.ramp(d, 0.05, 0.20) * (0.5 if ang > HOME_ANG else 1.0)
        scores.append(sc_)
        parts.append(f"{hand.side} wrist {d * 100:.1f} cm / {np.degrees(ang):.0f} deg from start")
        ev[hand.side] = {"dist_m": d, "angle_deg": np.degrees(ang), "score": sc_}
    return ItemResult(float(np.mean(scores)), ev, "At episode end: " + "; ".join(parts) + ".")


# ---- contact ----------------------------------------------------------------------------------------------------
def check_c1(ctx):
    a = ctx.event("E3") is not None
    sl = ctx.window("E4", "E14")
    cy = cyl_L(ctx)
    if sl is None:
        miss, b = None, 0.0
        tail = "E4 not detected, so the hold is not scored"
    else:
        miss = 1.0 - float(cy.holds[sl].mean())
        b = B.ramp(miss, 0.05, 0.50)
        w = cy.worst(sl)
        tail = f"fails on {miss:.0%} of frames in [E4, E14]" + (f" (mostly: {w})" if miss > 0 and w else "")
    note = ("cyl(L, bottle) holds at E3; " if a else "No cylindrical grasp held at E3; ") + tail + "."
    return ItemResult((1.5 * a + 2.5 * b) / 4, {"cyl_at_E3": a, "miss_frac": miss}, note)


def check_c2(ctx):
    return tripod_check(ctx, "un")


def check_c3(ctx):
    return stroke_count_check(ctx, "un", 2.5, 1.5)


def check_c4(ctx):
    s = sc(ctx)
    sl = ctx.window("E6", "E7")
    if sl is None:
        return ItemResult(0.0, {}, "Cap never came off (E6 not detected).")
    tips = [RH.distal(f) for f in ("thumb", "index", "middle")]
    others = [l for l in HY.body_entities(ctx.log) if l not in tips]
    # the tips must carry it: "only the tips" is not vacuously true of a cap nothing touches (the object-level oracle,
    # with no hands, scored this point while the cap fell; 2026-11-08)
    only = ctx.ct.c(tips, s.e_cap)[sl] & ~ctx.ct.c(others, s.e_cap)[sl]
    fr = float(only.mean())
    a = fr >= 0.95
    on_table = B.first_true(oc(ctx, s.e_cap, s.table), sl.start, sl.stop)
    end = on_table if on_table is not None else sl.stop
    held = hand_on(ctx, RH.links, s.e_cap)[sl.start:end]
    drop = bool(held.size) and not held.all()
    if held.size == 0:
        drop = False
    lost = None if not drop else ctx.time(sl.start + int(np.argmin(held)))
    note = f"Only the three R fingertips touch the cap on {fr:.0%} of [E6, E7] frames (needs 95%); " + \
           (f"the hand loses the cap at {lost:.2f} s before it reaches the table." if drop else "no drop.")
    return ItemResult((a + (not drop)) / 2, {"only_tips_frac": fr, "drop": drop, "drop_t": lost}, note)


def check_c5(ctx):
    a = ctx.event("E8") is not None
    sl = ctx.window("E9", "E10")
    cy = cyl_R(ctx)
    if sl is None:
        miss, b, tail = None, 0.0, "no pour (E9 not detected)"
    else:
        miss = 1.0 - float(cy.holds[sl].mean())
        b = B.ramp(miss, 0.02, 0.30)
        w = cy.worst(sl)
        tail = f"fails on {miss:.0%} of pour frames [E9, E10]" + (f" (mostly: {w})" if miss > 0 and w else "")
    note = ("cyl(R, cup) holds at E8; " if a else "No cylindrical grasp on the cup (E8 not detected); ") + tail + "."
    return ItemResult((2 * a + 2 * b) / 4, {"cyl_at_E8": a, "miss_frac": miss}, note)


def check_c6(ctx):
    return tripod_check(ctx, "sc")


def check_c7(ctx):
    return stroke_count_check(ctx, "sc", 1.5, 0.5)


def c8_violations(ctx):
    """Per-frame violation mask and per-pair durations (CHOICE 6)."""
    def build():
        s = sc(ctx)
        ct, log = ctx.ct, ctx.log
        body = set(HY.body_entities(log))
        top_ok = set(LH.links) | set(RH.links) | {LH.forearm, RH.forearm}
        allowed = {}
        for l in LH.links:
            allowed[l] = {s.e_bottle}
        for l in RH.links:
            allowed[l] = {s.e_cap, s.e_cup}
        for l in [SOMA.pelvis] + SOMA.leg_links():
            allowed[l] = {s.chair, s.floor}
        for l in SOMA.torso:
            allowed[l] = {s.chair}
        ignore = {s.water}
        viol = np.zeros(ctx.T, bool)
        per_pair = {}
        lo_rec, _ = ct.per_record_lo_hi()
        for p in range(len(ct.pair_lo)):
            a, b = ct.pair_names(p)
            if (a in body) == (b in body):
                continue                                  # body-body or object-object
            link, other = (a, b) if a in body else (b, a)
            if other in ignore or other in allowed.get(link, set()):
                continue
            idx = ct.pair_records(p)
            idx = idx[ct.force_[idx] > 0.5]
            if other == s.table and link in top_ok:
                n_out = ct.outward_normal(idx, s.table)
                idx = idx[n_out[:, 2] < TABLE_TOP_NZ]     # underside / edge contacts only
                kind = f"{link}-table edge/underside"
            elif other == s.table:
                kind = f"{link}-table"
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
    return ctx.memo("c8", build)


def check_c8(ctx):
    viol, per_pair = c8_violations(ctx)
    Tv = float(viol.sum() / ctx.hz)
    top = sorted(per_pair.items(), key=lambda kv: -kv[1])[:4]
    desc = ", ".join(f"{k} {v / ctx.hz:.2f} s" for k, v in top)
    note = f"Disallowed-contact time {Tv:.2f} s (full credit <= 0.1 s, 0 at 1.5 s)" + (f": {desc}." if top else ".")
    return ItemResult(B.ramp(Tv, 0.1, 1.5), {"T_v_s": Tv, "pairs_s": {k: v / ctx.hz for k, v in per_pair.items()}},
                      note)


def check_c9(ctx):
    f = ctx.event("E15")
    return ItemResult(float(f is not None), {"E15": f},
                      f"Both hands released bottle, cap and cup at {ctx.fmt_t(f)}." if f is not None
                      else "Hands never released all objects after the cap was seated (E15 not detected).")


# ---- manipulation -----------------------------------------------------------------------------------------------
def touch_any(ctx, obj, other):
    """Contact of an object with a body link (0.5 N) or with another object / furniture (CHOICE 10)."""
    if other in set(ctx.log.meta["link_names"]):
        return ctx.ct.c(obj, other)
    return oc(ctx, obj, other)


def body_touching(ctx, entity, f) -> list[str]:
    body = HY.body_entities(ctx.log)
    return [l for l in body if ctx.ct.c(l, entity)[f]]


def check_x1(ctx):
    s = sc(ctx)
    f = ctx.event("E4")
    if f is None:
        return ItemResult(0.0, {}, "The bottle was never lifted >= 3 cm in a cylindrical grasp (E4 not detected).")
    who = body_touching(ctx, s.e_bottle, f)
    bad = [l for l in who if l not in LH.links]
    ok = not bad
    note = f"Lift-off at {ctx.fmt_t(f)}; " + ("only L-hand links touch the bottle." if ok else
                                              f"also touched by {', '.join(bad)}.")
    return ItemResult(float(ok), {"E4": f, "touching": who}, note)


def gate_x1(ctx):
    r = ctx.item("X1")
    return r.score >= 1.0, "X1 (L hand alone lifts the bottle) not passed"


def check_x2(ctx):
    s = sc(ctx)
    e4_, e11_ = ctx.event("E4"), ctx.event("E11")
    sl_open = ctx.window("E4", "E11", a_open=True, b_open=True)
    tf = B.frac(oc(ctx, s.e_bottle, s.table)[sl_open]) if sl_open is not None else 0.0
    a = tf <= 0.01
    sl = ctx.window("E4", "E11")
    if sl is None:
        return ItemResult(0.0, {}, "No lift-off (E4 not detected).")
    pb, qb = pose(ctx, s.bottle)
    pp, qp = lpose(ctx, LH.palm)
    rp, rq = S.relative_pose(pp[sl], qp[sl], pb[sl], qb[sl])
    dp, dq = S.pose_drift(rp, rq, 0)
    b = dp <= 0.015 and dq <= 15 * DEG
    note = f"Bottle touches the table on {tf:.1%} of frames in (E4, E11) (limit 1%); drifts {dp * 100:.1f} cm / " \
           f"{np.degrees(dq):.0f} deg in the L-palm frame (limits 1.5 cm / 15 deg)" + \
           ("" if e11_ is not None else "; E11 not detected, measured to the end") + "."
    return ItemResult((a + b) / 2, {"table_frac": tf, "drift_m": dp, "drift_deg": np.degrees(dq), "E4": e4_,
                                    "E11": e11_}, note)


def x3_gate_info(ctx):
    s = sc(ctx)
    f = ctx.event("E6")
    if f is None:
        return False, None
    ph = phi(ctx)
    return bool(ph[f] - ph[0] >= 0.9 * s.phi_eng), float(ph[f] - ph[0])


def gate_x3(ctx):
    ok, rot = x3_gate_info(ctx)
    s = sc(ctx)
    if rot is None:
        return False, "cap never came off (E6 not detected)"
    return ok, f"cap came off after {np.degrees(rot):.0f} deg of rotation (needs >= {np.degrees(0.9 * s.phi_eng):.0f})"


def grip_frames(ctx, which):
    m = np.zeros(ctx.T, bool)
    for a, b in phase(ctx, which)["grips"]:
        m[a:b + 1] = True
    return m


def check_x3(ctx):
    _, rot = x3_gate_info(ctx)
    cw = ST.reversal_total(dphi(ctx), grip_frames(ctx, "un"), +1)
    b = cw <= 15 * DEG
    note = f"Cap off at {ctx.fmt_t(ctx.event('E6'))} after {np.degrees(rot):.0f} deg CCW thread rotation; " \
           f"{np.degrees(cw):.0f} deg of CW rotation inside grips (limit 15)."
    return ItemResult((5 + b) / 6, {"rotation_at_E6_deg": np.degrees(rot), "cw_in_grips_deg": np.degrees(cw)}, note)


def check_x4(ctx):
    s = sc(ctx)
    f = ctx.event("E7")
    if f is None:
        return ItemResult(0.0, {}, "The cap never came to rest on the table (E7 not detected).")
    ct = ctx.ct
    partners = []
    for p in ct.pairs(s.e_cap):
        a, b = ct.pair_names(p)
        other = b if a == s.e_cap else a
        if other != s.water and touch_any(ctx, s.e_cap, other)[f]:
            partners.append(other)
    idx = ct.records(s.e_cap, s.table)
    idx = idx[ct.frame[idx] == f]
    top = bool(len(idx)) and bool((ct.outward_normal(idx, s.table)[:, 2] >= TABLE_TOP_NZ).all())
    xy = pose(ctx, s.cap)[0][f, :2]
    inside = bool(S.point_in_polygon(xy, s.poly))
    edge = float(S.polygon_edge_distance(xy, s.poly))
    a = partners == [s.table] and top and inside and edge >= 0.03
    sl = ctx.window("E7", "E13")
    pc = pose(ctx, s.cap)[0][sl]
    move = float(np.linalg.norm(pc - pc[0], axis=-1).max())
    b = move <= 0.02
    note = f"At {ctx.fmt_t(f)} the cap touches {', '.join(partners) or 'nothing'}" + \
           (" (top face)" if top else "") + f", {edge * 100:.1f} cm from the table edge" + \
           ("" if inside else " (outside the polygon)") + f"; it moves {move * 100:.1f} cm before E13 (limit 2 cm)."
    return ItemResult((2 * a + b) / 3, {"partners": partners, "top": top, "edge_dist_m": edge,
                                        "inside": inside, "move_m": move}, note)


def check_x5(ctx):
    s = sc(ctx)
    sl = ctx.window("E8", "E10")
    if sl is None:
        return ItemResult(0.0, {}, "The cup was never grasped (E8 not detected).")
    pc, qc = pose(ctx, s.cup)
    on = B.frac(oc(ctx, s.e_cup, s.table)[sl])
    tl = float(S.tilt(qc[sl]).max())
    p = pc[sl]
    drift = float(np.linalg.norm(p[:, :2] - p[0, :2], axis=-1).max())
    lift = float((p[:, 2] - p[0, 2]).max())
    checks = [on >= 0.99, tl <= 5 * DEG, drift <= 0.02, lift <= 0.003]
    note = f"{sum(checks)}/4 over [E8, E10]: on the table {on:.0%} (needs 99%), max tilt {np.degrees(tl):.1f} deg " \
           f"(5), drift {drift * 100:.1f} cm (2), lift {lift * 1000:.1f} mm (3)" + \
           ("" if ctx.event("E10") is not None else "; E10 not detected, measured to the end") + "."
    return ItemResult(sum(checks) / 4, {"table_frac": on, "tilt_deg": np.degrees(tl), "drift_m": drift,
                                        "lift_m": lift}, note)


def fill_value(ctx) -> dict:
    def build():
        e11_ = ctx.event("E11")
        f = ctx.T - 1 if e11_ is None else min(ctx.T - 1, e11_ + int(round(ctx.hz)))
        fv, n = fill_at(ctx, f)
        return {"f": fv, "frame": f, "n_in_cup": n, "at": "E11 + 1 s" if e11_ is not None else "episode end"}
    return ctx.memo("fill", build)


def check_x6(ctx):
    fv = fill_value(ctx)
    f = fv["f"]
    note = f"Fill height {f:.0%} of the cup's inner height at {fv['at']} ({fv['n_in_cup']} particles; full credit " \
           f"65-85%, 0 outside 45-100%)."
    return ItemResult(B.ramp(abs(f - 0.75), 0.10, 0.30), fv, note)


def gate_fill(ctx):
    f = fill_value(ctx)["f"]
    return f >= 0.25, f"fill {f:.0%} < 25%"


def spill(ctx) -> dict:
    def build():
        s = sc(ctx)
        P = particles(ctx)
        N = n_particles(ctx)
        f = ctx.T - 1
        if P is None or N == 0:
            return {"s": 1.0, "n_out": None}
        ib = in_bottle(ctx)[f]
        ic = in_cup_at(ctx, f)
        out = ~(ib | ic)
        z = P[f, :, 2]
        return {"s": float(out.mean()), "n_out": int(out.sum()), "N": N,
                "n_below_table": int((out & (z < s.z_T - 0.01)).sum())}
    return ctx.memo("spill", build)


def check_x7(ctx):
    sp = spill(ctx)
    s_ = sp["s"]
    note = f"{s_:.1%} of particles ({sp['n_out']}) are outside both bottle and cup at the end (full credit <= 0.5%, " \
           f"0 at 5%)" + (f"; {sp['n_below_table']} below the table top" if sp.get("n_below_table") else "") + "."
    return ItemResult(B.ramp(s_, 0.005, 0.05), sp, note)


def check_x8(ctx):
    s = sc(ctx)
    f = ctx.event("E11")
    if f is None:
        return ItemResult(0.0, {}, "The bottle was never set down upright and still (E11 not detected).")
    ct = ctx.ct
    bad = []
    for p in ct.pairs(s.e_bottle):
        a, b = ct.pair_names(p)
        other = b if a == s.e_bottle else a
        if other in (s.water, s.e_cap, s.table) or other in LH.links:
            continue
        if touch_any(ctx, s.e_bottle, other)[f]:
            bad.append(other)
    idx = ct.records(s.e_bottle, s.table)
    idx = idx[ct.frame[idx] == f]
    top = bool(len(idx)) and bool((ct.outward_normal(idx, s.table)[:, 2] >= TABLE_TOP_NZ).all())
    inside = bool(S.point_in_polygon(pose(ctx, s.bottle)[0][f, :2], s.poly))
    ok = top and inside and not bad
    note = f"Set down at {ctx.fmt_t(f)}: " + ("resting on the table top" if top else "not on the table top") + \
           ("" if inside else ", outside the polygon") + \
           (f"; also touching {', '.join(bad)}." if bad else "; only the L hand touches it.")
    return ItemResult(float(ok), {"top": top, "inside": inside, "other_contacts": bad}, note)


def check_x9(ctx):
    s = sc(ctx)
    e13_, e14_ = ctx.event("E13"), ctx.event("E14")
    if e13_ is None:
        return ItemResult(0.0, {}, "The cap was never re-pinched (E13 not detected).")
    d = dphi(ctx)
    cd = np.cumsum(d)
    A, how = 0.0, ""
    ev = {"E13": e13_, "E14": e14_}
    if e14_ is not None:
        net = float(cd[e14_] - cd[e13_])
        need = 0.9 * s.phi_eng * (s.h_free - h(ctx)[e14_]) / s.travel     # CHOICE 3
        ev.update(net_deg=np.degrees(net), need_deg=-np.degrees(need))
        if net <= -need:
            A, how = 1.0, f"seated at {ctx.fmt_t(e14_)} after {np.degrees(-net):.0f} deg CW (needs >= " \
                          f"{np.degrees(need):.0f})"
        else:
            how = f"seated at {ctx.fmt_t(e14_)} but only {np.degrees(-net):.0f} deg CW on the threads (needs >= " \
                  f"{np.degrees(need):.0f}): pushed on, not threaded"
    else:
        net = float(cd[-1] - cd[e13_])
        ev.update(net_deg=np.degrees(net), need_partial_deg=-np.degrees(0.5 * s.phi_eng))
        if net <= -0.5 * s.phi_eng:
            A, how = 0.5, f"not seated, but turned {np.degrees(-net):.0f} deg CW on the threads (partial credit)"
        else:
            how = f"not seated; turned {np.degrees(-net):.0f} deg CW on the threads (partial needs " \
                  f">= {np.degrees(0.5 * s.phi_eng):.0f})"
    ccw = ST.reversal_total(d, grip_frames(ctx, "sc"), -1)
    Bp = (ccw <= 15 * DEG) and A > 0                       # CHOICE 5
    ev["ccw_in_grips_deg"] = np.degrees(ccw)
    note = f"Cap {how}; {np.degrees(ccw):.0f} deg CCW inside grips (limit 15)."
    return ItemResult((5 * A + Bp) / 6, ev, note)


def check_x10(ctx):
    s = sc(ctx)
    f = ctx.T - 1
    tb = float(S.tilt(pose(ctx, s.bottle)[1][f]))
    tc = float(S.tilt(pose(ctx, s.cup)[1][f]))
    a = tb <= 10 * DEG and bool(oc(ctx, s.e_bottle, s.table)[f])
    b = tc <= 5 * DEG and bool(oc(ctx, s.e_cup, s.table)[f])
    f_end, _ = fill_at(ctx, f)
    f0 = fill_value(ctx)["f"]
    c = abs(f_end - f0) <= 0.03
    off = []
    for name, ent in ((s.bottle, s.e_bottle), (s.cap, s.e_cap), (s.cup, s.e_cup)):
        p = pose(ctx, name)[0][f]
        if oc(ctx, ent, s.floor)[f] or not S.point_in_polygon(p[:2], s.poly) or p[2] < s.z_T - 0.02:
            off.append(name)
    d = not off
    checks = {"bottle upright on table": a, "cup upright on table": b, "fill unchanged": c, "nothing off table": d}
    fails = [k for k, v in checks.items() if not v]
    note = f"{sum(checks.values())}/4 end-state checks pass (bottle tilt {np.degrees(tb):.0f} deg, cup tilt " \
           f"{np.degrees(tc):.0f} deg, fill {f0:.0%} -> {f_end:.0%})" + \
           (f"; failing: {', '.join(fails)}" + (f" ({', '.join(off)} off the table)" if off else "") if fails
            else "") + "."
    return ItemResult(sum(checks.values()) / 4, {"checks": checks, "bottle_tilt_deg": np.degrees(tb),
                                                 "cup_tilt_deg": np.degrees(tc), "f_end": f_end, "f": f0,
                                                 "off_table": off}, note)


def gate_e15(ctx):
    return ctx.event("E15") is not None, "E15 (hands released) not detected"


def gate_e8(ctx):
    return ctx.event("E8") is not None, "E8 (R grasps cup) not detected"


def gate_x3_fill(ctx):
    ok, why = gate_x3(ctx)
    if not ok:
        return False, why
    return gate_fill(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 7, check_m1),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, check_m2, multiplier="progress"),
    Item("M3", "motion", "R forearm", "\"Right forearm rotates back and forth\" (unscrewing)", 3, check_m3),
    Item("M4", "motion", "R hand", "Back-and-forth hand rotation drives each re-screw stroke", 3, check_m4),
    Item("M5", "motion", "L hand", "\"Left hand raises the water bottle\" to pour", 2, check_m5),
    Item("M6", "motion", "Wrists", "The hand \"reaches towards\" the bottle, cap, cup and cap again", 1, check_m6),
    Item("M7", "motion", "Body", "Physically plausible human motion", 4, check_m7, multiplier="progress"),
    Item("M8", "motion", "Both hands", "\"Both hands … return to their original position\"", 3, check_m8,
         gate=gate_e15, gate_label="E15"),
    # ---- Contact (30)
    Item("C1", "contact", "L hand", "Left hand holds the bottle in a cylindrical grasp, through re-screwing", 4,
         check_c1),
    Item("C2", "contact", "R thumb/index/middle tips", "Right hand uses a tripod pinch, with the thumb, index and "
         "middle tips around the cap edge (unscrewing)", 5, check_c2),
    Item("C3", "contact", "R fingertips", "\"Rotating 3x … with intermittent contacts\"", 4, check_c3),
    Item("C4", "contact", "R thumb/index/middle tips", "\"Three fingertips move the cap\" to the table", 2,
         check_c4),
    Item("C5", "contact", "R hand", "Right hand holds the cup in a cylindrical grasp", 4, check_c5),
    Item("C6", "contact", "R thumb/index/middle tips", "Right hand uses a tripod pinch (re-screwing)", 3, check_c6),
    Item("C7", "contact", "R fingertips", "\"Rotating 3x to screw\"", 2, check_c7),
    Item("C8", "contact", "All links", "Each hand touches only its own objects, and nothing else is touched", 4,
         check_c8, multiplier="progress"),
    Item("C9", "contact", "Both hands", "\"Both hands release their grasp\" once the cap is screwed", 2, check_c9),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Bottle", "Left hand lifts the bottle", 2, check_x1),
    Item("X2", "manipulation", "Bottle", "Bottle stays up from lift until set-down", 2, check_x2, gate=gate_x1,
         gate_label="X1"),
    Item("X3", "manipulation", "Cap", "Cap is unscrewed counter-clockwise", 6, check_x3, gate=gate_x3,
         gate_label="cap off after >= 0.9 phi_eng"),
    Item("X4", "manipulation", "Cap", "Cap is placed \"at a location on the table\"", 3, check_x4, gate=gate_x3,
         gate_label="X3"),
    Item("X5", "manipulation", "Cup", "Cup is \"stabilized on the table\"", 4, check_x5, gate=gate_e8,
         gate_label="E8"),
    Item("X6", "manipulation", "Water", "Cup is filled three-quarters (by height)", 8, check_x6),
    Item("X7", "manipulation", "Water", "Pouring happens \"without spilling\"", 8, check_x7, gate=gate_fill,
         gate_label="f >= 0.25"),
    Item("X8", "manipulation", "Bottle", "Bottle is \"set down on the table\"", 3, check_x8, gate=gate_x1,
         gate_label="X1"),
    Item("X9", "manipulation", "Cap", "Cap is screwed back on", 6, check_x9, gate=gate_x3, gate_label="X3"),
    Item("X10", "manipulation", "Scene", "End state is intact", 3, check_x10, gate=gate_x3_fill,
         gate_label="X3, f >= 0.25"),
]


def build_rubric() -> Rubric:
    return Rubric(task="drink_water",
                  title="Unscrew a water bottle, pour three-quarters of a cup, re-screw the cap",
                  items=list(ITEMS), events=list(EVENTS))
