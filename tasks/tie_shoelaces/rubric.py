"""tie_shoelaces rubric (ADL-042; 2026-11-15): tasks/tie_shoelaces/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (a lace as a 1D flex cord through eyelet rings, with
cord-cord and cord-finger contact that can hold a knot). The rubric reads what the built scene logs today (the shoe's
frame, contacts) plus the planned lace's vertices (extra/laces_verts, (T, 101 x 3); vertex 0 = the left tip, 100 = the
right tip). The knot is never read from a flag: it is re-derived from the lace's geometry on every frame:
  * the half knot from the TWIST of the two free ends round each other: the Gauss linking integral of the two
    polylines (exact per-segment solid angles, Klenin & Langowski 2000), ~1 for one full wrap (a half knot), ~0.5 or
    less for laces only crossed; a slipped second throw (the bow's loops) adds ~0 (its doubled legs cancel);
  * a loop = a stretch of one free end >= 8 cm long whose two ends meet (<= 1.5 cm) at the knot;
  * the bow = both loops at the knot, the half knot kept, and one free end WOUND round the other's loop neck
    (>= 0.75 turn about the loop's axis): "wrap the other lace around it and pull through";
  * "holds when the shoe is lifted" = the person lifts the shoe by the shoe (no hand on the lace) >= 8 cm for 1.5 s and
    the bow is still there on every frame (under the planned physics a loose or untied bow falls apart).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand for every step; both hands must work the laces (the ADL is bimanual).
  2. Any bow method counts (loop-swoop-pull as the ADL describes it, or two loops crossed): the measure is geometric.
  3. "Tuck one under to make a knot" = the half knot: |twist| >= 0.7, snug (its centre <= 3.5 cm from the top
     eyelets' midpoint).
  4. "Pull through to make a bow" = the bow state above, held 0.3 s.
  5. "Holds when the shoe is lifted": the person lifts the shoe as the last step (the ADL's test made part of the
     task), then sets it down.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

SHOE, LACES = "shoe", "laces"
DEG = np.pi / 180            # chosen (unit conversion)
HOLD_S = 0.3                 # chosen: a knot state must last 0.3 s (not one transient frame)
TOUCH_S = 0.5                # chosen: "a hand on the lace in the 0.5 s before" (the lace was moved by the body)
TAU_MIN = 0.7                # derived: one full wrap of the two ends = 1.0, laces only crossed <= 0.5 (fakes,
                             # source/rubric.md s.5); chosen between them
CORE_EYE = 0.035             # chosen: the knot is snug = its centre <= 3.5 cm from the top eyelets' midpoint (the
                             # eyelets are 4 cm apart; a snug half knot sits 0.5-1.5 cm above the throat)
NECK_MAX = 0.015             # chosen: a loop's two legs meet within 1.5 cm (2 lace diameters + a wrap)
CORE_EYE_BOW = 0.05          # chosen: the bow (its wrap) sits <= 5 cm from the top eyelets' midpoint (on the shoe)
CORE_R = 0.035               # chosen: a loop's neck within 3.5 cm of the knot centre
LOOP_ARC = 0.08              # chosen: a loop is >= 8 cm of lace (a bow loop 3-6 cm long: perimeter 8-15 cm)
LOOP_EXT = 0.03              # chosen: the loop reaches >= 3 cm from its neck (a bow loop is 4-6 cm long; a wrap coil
                             # round the other loop's neck, ~2.2 cm across, is not a loop)
WRAP_MIN = 0.75              # chosen: the other end winds >= 0.75 turn round the loop's neck (one wrap = 1 turn)
WRAP_RHO = (0.003, 0.022)    # chosen: the wrap counted 3-22 mm from the loop's axis (noise near the axis ignored)
WRAP_AX = (-0.012, 0.03)     # chosen: and from 1.2 cm behind the neck to 3 cm toward the loop's tip
KNOT_ARC = 0.06              # chosen: the half knot's centre is sought in the first 6 cm of each end (eyelets 4 cm apart)
LOOP_I0 = 3                  # chosen: a loop's legs start >= 3 cm from the eyelet (the first cm are in the half knot)
EYE_SEARCH = 12              # chosen: the eyelet vertex is searched within +-12 vertices of its rest index
LIFT_DZ = 0.08               # chosen: "lifted" = the shoe >= 8 cm above its rest height
LIFT_HOLD_S = 1.5            # chosen: the lifted shoe held >= 1.5 s (time for a loose bow to fall apart)
LAND_S = 0.1                 # chosen: a hand on the shoe within 0.1 s of touchdown (set down, not dropped: a 12 cm fall
                             # takes 0.16 s)
SET_DZ = 0.005               # chosen: set down = back within 5 mm of its rest height
UPRIGHT = 15 * DEG           # chosen: set down upright (sole down)
BIMAN_FULL = 0.30            # chosen: each hand on the laces on >= 30 % of the tying frames
PINCH_FULL = 0.60            # chosen: the laces pinched (thumb against a finger) on >= 60 % of the hand-lace frames
STAY = (0.02, 0.08)          # chosen: the unheld shoe dragged <= 2 cm full, 0 at 8 cm
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # as the kit's check_smoothness defaults (placeholder, drink_water CHOICE 7)
TIME_FULL, TIME_ZERO = 20.0, 40.0      # estimate / chosen: a person ties a bow in ~8-12 s (no timed data found)
MAJ_S = 0.25                 # chosen: per-frame knot states are majority-filtered over 0.25 s (geometric noise)
STRIDE = 2                   # chosen: the knot state is evaluated every 2nd frame (30 Hz) and held between


# ---- geometry (pure functions) ---------------------------------------------------------------------------------------
def gauss_twist(A: np.ndarray, B_: np.ndarray) -> float:
    """Gauss linking integral of two open polylines A (m, 3), B (n, 3): the sum of the exact signed solid angles of
    every segment pair / 4 pi (Klenin & Langowski 2000). Integer for closed curves; for two open ends it measures how
    many times they wrap round each other."""
    if len(A) < 2 or len(B_) < 2:
        return 0.0
    p1, p2 = A[:-1, None, :], A[1:, None, :]
    p3, p4 = B_[None, :-1, :], B_[None, 1:, :]
    r13, r14, r23, r24 = p3 - p1, p4 - p1, p3 - p2, p4 - p2

    def unit(v):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.maximum(n, 1e-12)
    n1, n2 = unit(np.cross(r13, r14)), unit(np.cross(r14, r24))
    n3, n4 = unit(np.cross(r24, r23)), unit(np.cross(r23, r13))
    d = lambda a, b: np.arcsin(np.clip(np.sum(a * b, -1), -1.0, 1.0))      # noqa: E731
    om = d(n1, n2) + d(n2, n3) + d(n3, n4) + d(n4, n1)
    sgn = np.sign(np.sum(np.cross(p4 - p3, p2 - p1) * r13, -1))
    return float(np.sum(om * sgn) / (4 * np.pi))


def find_loop(P: np.ndarray, core: np.ndarray, spacing: float):
    """The tightest-necked loop of a free end P (from its eyelet to its tip): indices i < j with >= LOOP_ARC of lace between,
    |P_i - P_j| <= NECK_MAX, both within CORE_R of the knot centre, reaching >= LOOP_EXT from the neck.
    Returns (i, j, neck_mid, tip) or None."""
    n = len(P)
    m = int(np.ceil(LOOP_ARC / spacing))
    if n <= m:
        return None
    near = np.linalg.norm(P - core, axis=1) <= CORE_R
    near[:LOOP_I0] = False
    idx = np.flatnonzero(near)
    if idx.size < 2:
        return None
    Q = P[idx]
    D = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    ii, jj = np.nonzero((D <= NECK_MAX) & ((idx[None, :] - idx[:, None]) >= m))
    if ii.size == 0:
        return None
    for k in np.argsort(D[ii, jj])[:40]:                  # the tightest neck that reaches out far enough
        i, j = int(idx[ii[k]]), int(idx[jj[k]])
        mid = 0.5 * (P[i] + P[j])
        r = np.linalg.norm(P[i + 1:j] - mid, axis=1)
        if r.max() >= LOOP_EXT:
            return i, j, mid, P[i + 1 + int(np.argmax(r))]
    return None


def winding(P: np.ndarray, origin: np.ndarray, tip: np.ndarray) -> float:
    """Turns of the polyline P round the axis origin -> tip: the largest net angle of any stretch of P, counted only
    between vertices 3-22 mm from the axis and from 1.2 cm behind the origin to 3 cm toward the tip."""
    a = tip - origin
    a = a / max(np.linalg.norm(a), 1e-12)
    e1 = np.cross(a, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(a, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    w = P - origin
    s = w @ a
    x, y = w @ e1, w @ e2
    rho = np.hypot(x, y)
    ok = (rho >= WRAP_RHO[0]) & (rho <= WRAP_RHO[1]) & (s >= WRAP_AX[0]) & (s <= WRAP_AX[1])
    ph = np.arctan2(y, x)
    dph = (np.diff(ph) + np.pi) % (2 * np.pi) - np.pi
    dph[~(ok[:-1] & ok[1:])] = 0.0
    c = np.concatenate([[0.0], np.cumsum(dph)])
    return float((c.max() - c.min()) / (2 * np.pi))


# ---- signals ---------------------------------------------------------------------------------------------------------
def verts(ctx) -> np.ndarray:
    return ctx.memo("V", lambda: np.asarray(ctx.log.arrays["extra/laces_verts"], np.float64).reshape(ctx.T, -1, 3))


def lc(ctx) -> dict:
    return K.obj_const(ctx, LACES)


def eyelets(ctx) -> np.ndarray:
    """(T, 2, 3): the top eyelet pair (left, right) in the world, from the shoe's pose."""
    def build():
        p, q = K.obj_pose(ctx, SHOE)
        E = np.asarray(lc(ctx)["eyelet_top_local"], float)
        return np.stack([p + S.qrot(q, np.broadcast_to(E[k], (ctx.T, 3))) for k in range(2)], 1)
    return ctx.memo("eye", build)


def knot_state(ctx) -> dict:
    """Per frame (evaluated every STRIDE frames, held between): twist, knot centre distance to the eyelets, loops,
    wrap turns, bow."""
    def build():
        V, E = verts(ctx), eyelets(ctx)
        c = lc(ctx)
        sp, iL0, iR0 = float(c["spacing"]), int(c["i_left"]), int(c["i_right"])
        T, n, _ = V.shape
        out = {k: np.zeros(T) for k in ("tau", "core_d", "wrap")}
        out.update({k: np.zeros(T, bool) for k in ("loopL", "loopR", "bow")})
        last = None
        for f in range(T):
            if f % STRIDE and last is not None:
                for k in out:
                    out[k][f] = last[k]
                continue
            v = V[f]
            a0, a1 = max(1, iL0 - EYE_SEARCH), min(n - 2, iL0 + EYE_SEARCH)
            iL = a0 + int(np.argmin(np.linalg.norm(v[a0:a1 + 1] - E[f, 0], axis=1)))
            b0, b1 = max(1, iR0 - EYE_SEARCH), min(n - 2, iR0 + EYE_SEARCH)
            iR = b0 + int(np.argmin(np.linalg.norm(v[b0:b1 + 1] - E[f, 1], axis=1)))
            Lt, Rt = v[iL::-1], v[iR:]                              # each from its eyelet to its tip
            tau = gauss_twist(Lt, Rt)
            nk = int(round(KNOT_ARC / sp)) + 1
            D = np.linalg.norm(Lt[:nk, None] - Rt[None, :nk], axis=2)
            i, j = np.unravel_index(int(np.argmin(D)), D.shape)
            core = 0.5 * (Lt[i] + Rt[j])
            core_d = float(np.linalg.norm(core - 0.5 * (E[f, 0] + E[f, 1])))
            lL, lR = find_loop(Lt, core, sp), find_loop(Rt, core, sp)
            wr = 0.0
            if lL is not None:
                wr = max(wr, winding(Rt, lL[2], lL[3]))
            if lR is not None:
                wr = max(wr, winding(Lt, lR[2], lR[3]))
            last = {"tau": abs(tau), "core_d": core_d, "wrap": wr, "loopL": lL is not None, "loopR": lR is not None}
            last["bow"] = bool(last["tau"] >= TAU_MIN and core_d <= CORE_EYE_BOW and last["loopL"] and last["loopR"]
                               and wr >= WRAP_MIN)
            for k in out:
                out[k][f] = last[k]
        w = B.n_frames(MAJ_S, ctx.hz)                     # majority over a 0.25 s window: one noisy frame is not a state
        for k in ("loopL", "loopR", "bow"):
            out[k] = majority(out[k], w)
        out["half"] = majority((out["tau"] >= TAU_MIN) & (out["core_d"] <= CORE_EYE), w)
        return out
    return ctx.memo("knot", build)


def majority(m: np.ndarray, w: int) -> np.ndarray:
    """A frame is true when >= 60 % of the centred window of w frames is true."""
    if w <= 1:
        return m.astype(bool)
    c = np.concatenate([[0], np.cumsum(m.astype(float))])
    i = np.arange(len(m))
    lo, hi = np.maximum(0, i - w // 2), np.minimum(len(m), i + w // 2 + 1)
    return (c[hi] - c[lo]) >= 0.6 * (hi - lo)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def recent(m: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(len(m))
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def on_laces(ctx) -> np.ndarray:
    return ctx.memo("onl", lambda: K.touching(ctx, hands(ctx), [LACES]))


def on_shoe(ctx) -> np.ndarray:
    return ctx.memo("ons", lambda: K.touching(ctx, hands(ctx), K.obj_entities(ctx, SHOE)))


def shoe_dz(ctx) -> np.ndarray:
    def build():
        p, _ = K.obj_pose(ctx, SHOE)
        return p[:, 2] - p[0, 2]
    return ctx.memo("dz", build)


def first_side(ctx) -> str:
    def build():
        r = np.flatnonzero(K.touching(ctx, K.hand("R").links, [LACES]))
        l_ = np.flatnonzero(K.touching(ctx, K.hand("L").links, [LACES]))
        if not r.size:
            return "L"
        return "R" if not l_.size or r[0] <= l_[0] else "L"
    return ctx.memo("side", build)


def lifter(ctx) -> str:
    def build():
        f6 = ctx.event("E6")
        if f6 is None:
            return "R"
        a = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, SHOE))[f6]
        return "R" if a else "L"
    return ctx.memo("lifter", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(on_laces(ctx))


def _knot_ev(key_fn, after):
    def ev(ctx):
        n = B.n_frames(TOUCH_S, ctx.hz)
        return K.ev(lambda c: key_fn(c) & recent(on_laces(c), n), after=after, hold_s=HOLD_S)(ctx)
    return ev


def _half(c):
    return knot_state(c)["half"]


def _loop(c):
    s = knot_state(c)
    return _half(c) & (s["loopL"] | s["loopR"])


e2 = _knot_ev(_half, "E1")
e3 = _knot_ev(_loop, "E2")
e4 = _knot_ev(lambda c: knot_state(c)["bow"], "E3")


def e5(ctx):
    return K.ev(lambda c: knot_state(c)["bow"] & ~on_laces(c), after="E4", hold_s=0.5)(ctx)


def e6(ctx):
    return K.ev(lambda c: (shoe_dz(c) >= LIFT_DZ) & on_shoe(c) & ~on_laces(c) & knot_state(c)["bow"],
                after="E5", hold_s=LIFT_HOLD_S)(ctx)


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    down = np.abs(shoe_dz(ctx)) <= SET_DZ
    land = B.first_true(down, f6)
    if land is None or not recent(on_shoe(ctx), B.n_frames(LAND_S, ctx.hz))[land]:
        return None                                       # hole 7: it must arrive in the hand, not dropped
    up = K.tilt(ctx, SHOE) <= UPRIGHT
    return K.ev(lambda c: down & up & ~on_shoe(c), after="E6", hold_s=0.5)(ctx)


EVENTS = [
    Event("E1", "A lace in hand", e1, "a hand link touches the lace"),
    Event("E2", "Half knot", e2, "after E1: the free ends twisted round each other (|twist| >= 0.7), the knot centre <= "
          "3.5 cm from the top eyelets, for 0.3 s, a hand on the lace in the 0.5 s before"),
    Event("E3", "First loop", e3, "after E2: the half knot kept and a loop (>= 8 cm of lace, legs meeting at the knot) on "
          "either end, for 0.3 s, a hand on the lace"),
    Event("E4", "Bow tied", e4, "after E3: both loops at the knot, the half knot kept, one end wound >= 0.75 turn round "
          "the other's loop neck, for 0.3 s, a hand on the lace"),
    Event("E5", "Bow stands", e5, "after E4: no hand on the lace for 0.5 s and the bow still there"),
    Event("E6", "Holds when lifted", e6, "after E5: the shoe >= 8 cm up, a hand on the shoe, none on the lace, the bow "
          "there, for 1.5 s"),
    Event("E7", "Shoe set down", e7, "after E6: back on the table (<= 5 mm), upright, arrived in the hand, no hand on it "
          "for 0.5 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def check_c1(ctx):
    a, b = ctx.event("E1"), ctx.event("E4")
    fr = {s: float(K.touching(ctx, K.hand(s).links, [LACES])[a:b + 1].mean()) for s in ("R", "L")}
    v = min(fr.values())
    return ItemResult(min(1.0, v / BIMAN_FULL), {"frac": fr},
                      f"Hands on the laces while tying: right {fr['R']:.0%}, left {fr['L']:.0%} of the frames (full "
                      f"credit when each >= {BIMAN_FULL:.0%}).")


def check_c2(ctx):
    a, b = ctx.event("E1"), ctx.event("E4")
    tot, pin = 0, 0
    for s in ("R", "L"):
        t = K.touching(ctx, K.hand(s).links, [LACES])[a:b + 1]
        g = K.grasped_by(ctx, s, LACES, min_fingers=1).holds[a:b + 1]
        tot += int(t.sum())
        pin += int((t & g).sum())
    v = pin / tot if tot else 0.0
    return ItemResult(min(1.0, v / PINCH_FULL), {"pinch_frac": v},
                      f"The laces were pinched (thumb against a finger) on {v:.0%} of the hand-lace frames (full credit "
                      f">= {PINCH_FULL:.0%}).")


def check_c3(ctx):
    a, b = ctx.event("E1"), ctx.event("E5") or ctx.event("E4")
    p, _ = K.obj_pose(ctx, SHOE)
    held = np.zeros(ctx.T, bool)
    for s in ("R", "L"):
        held |= K.grasped_by(ctx, s, SHOE).holds
    fr = np.arange(a, b + 1)
    fr = fr[~held[fr]]                                    # hole 10: only the unheld shoe counts
    d = float(np.linalg.norm(p[fr, :2] - p[a, :2], axis=1).max()) if fr.size else 0.0
    return ItemResult(K.band(d, -1.0, -1.0, STAY[0], STAY[1]), {"drag_m": d},
                      f"The shoe moved {d * 100:.1f} cm on the table while the laces were tied (full credit <= "
                      f"{STAY[0] * 100:.0f} cm, 0 at {STAY[1] * 100:.0f} cm).")


def _lift_window(ctx):
    side = lifter(ctx)
    f6 = ctx.event("E6")
    g = np.flatnonzero(K.touching(ctx, K.hand(side).links, K.obj_entities(ctx, SHOE))[:f6 + 1])
    a = int(g[0]) if g.size else f6
    dz = shoe_dz(ctx)
    hi = a + int(np.argmax(dz[a:f6 + 1]))
    return side, a, max(hi, a + 2)


def check_m5(ctx):
    side, a, b = _lift_window(ctx)
    v = K.ldlj(ctx, side, a, b)
    if v is None or not np.isfinite(v):
        return ItemResult(0.0, {}, "No lift to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"The lift's smoothness (LDLJ of the lifting wrist) {v:.1f} (full credit >= {LDLJ_FULL:g}, 0 at "
                      f"{LDLJ_ZERO:g}).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = list(K.obj_entities(ctx, SHOE)) + [LACES, "table:top"]
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):              # hole 11: the lace may touch any link
        a[g] = list(a.get(g, [])) + [LACES]
    return K.check_allowed_contacts(a)(ctx)


def gate(eid, what):
    return K.gate_event(eid, what)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The bow is tied in a person-like time", 4,
         K.check_time_band("E1", "E5", TIME_FULL, TIME_ZERO, what="tying the bow")),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(SHOE,), reach=(first_side(c), ("onset", "E1"), "E1"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Lifting hand", "The shoe is lifted in one smooth movement", 4, check_m5,
         gate=gate("E6", "lifted with the bow holding"), gate_label="E6"),
    Item("M6", "motion", "Hand", "The reach to the laces is one smooth movement", 5,
         lambda c: K.check_smoothness(first_side(c), (("onset", "E1"), "E1"), what="the reach to the laces")(c)),
    # ---- Contact (30)
    Item("C1", "contact", "Both hands", "Both hands work the laces", 7, check_c1, gate=gate("E4", "bow tied"),
         gate_label="E4"),
    Item("C2", "contact", "Hands", "The laces are pinched between thumb and finger", 8, check_c2,
         gate=gate("E4", "bow tied"), gate_label="E4"),
    Item("C3", "contact", "Shoe", "The shoe is not dragged about while the laces are tied", 6, check_c3,
         gate=gate("E4", "bow tied"), gate_label="E4"),
    Item("C4", "contact", "All links", "Nothing else is touched", 9, _allowed, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Laces", "The laces are crossed and tucked into a half knot", 8,
         K.check_event("E2", "A snug half knot at {t}.", "No half knot was made.")),
    Item("X2", "manipulation", "Laces", "A loop is formed", 6,
         K.check_event("E3", "The first loop at {t}.", "No loop was formed on the half knot.")),
    Item("X3", "manipulation", "Laces", "The other lace is wrapped round and pulled through into a bow", 12,
         K.check_event("E4", "The bow was tied at {t}.", "No bow was tied.")),
    Item("X4", "manipulation", "Laces", "The bow stays tied when let go", 4,
         K.check_event("E5", "The bow stood on its own at {t}.", "The bow did not stay tied once the hands let go.")),
    Item("X5", "manipulation", "Shoe", "The bow holds when the shoe is lifted (the success criterion)", 10,
         K.check_event("E6", "The bow held with the shoe lifted at {t}.", "The bow was not shown to hold with the "
                       "shoe lifted.")),
    Item("X6", "manipulation", "Shoe", "The shoe is set back down upright", 5,
         K.check_event("E7", "The shoe was set down at {t}.", "The shoe was not set back down upright by hand.")),
]


def build_rubric() -> Rubric:
    return Rubric(task="tie_shoelaces", title="Tie a sneaker's shoelaces", items=list(ITEMS), events=list(EVENTS))
