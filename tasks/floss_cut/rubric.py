"""floss_cut rubric (ADL-037; 2026-11-15): tasks/floss_cut/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (a floss strand paid out of the dispenser that parts on its
cutter; MuJoCo 4.0.1 runs a limp 1D strand but cannot cut it, and emulated cutting is not allowed). The
rubric reads what the built scene logs today (the dispenser's frame, extra/dispenser_q = the lid angle, contacts) plus
the planned strand's vertices (extra/floss_verts, (T, 81 x 3); vertex 80 = the free end). A cut is never read from a
flag alone: an intact edge is inextensible, so an edge longer than 3x its rest length means the strand has parted there,
and (task v5) the fracture hook must also have separated that edge's interface (extra/floss_cut_if<k> = 0).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand pulls; the other holds the dispenser.
  2. "Flip open the lid" = the lid >= 60 deg open with a hand on it in the 0.5 s before.
  3. "Pull out about 45 cm" = >= 35 cm of strand outside the dispenser with a hand on it; the cut length is scored
     against 35-60 cm (full credit).
  4. "Drag it across the cutter to cut it" = the strand parts with its dispenser-side end within 2 cm of the cutter,
     a hand on the strand.
  5. "Close the lid" = <= 5 deg for 0.2 s after the cut, a hand on the lid in the 0.5 s before (no snap is modelled).
  6. "Held" = a hand touching the cut length on >= 80 % of the frames after the cut and at the end.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
DISP, LID, FLOSS = "dispenser", "dispenser_part", "floss"
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
TOUCH_S = 0.5                # chosen: "a hand on it in the 0.5 s before" (the mechanism was moved by the body)
LID_OPEN = 60 * DEG          # chosen: open = >= 60 deg (the built lid opens to 120 deg)
LID_SHUT = 5 * DEG           # chosen: closed = <= 5 deg (no snap modelled)
BOX_PAD = 0.003              # chosen: "outside the dispenser" = beyond its closed box + 3 mm
DRAWN_M = 0.35               # chosen: "pulled out" = >= 35 cm outside (the ADL's "about 45 cm" less ~20 %)
SEP_X = 3.0                  # chosen: an edge > 3x its rest length has parted (intact edges are inextensible)
CUT_TOL = 0.02               # chosen: the parted end within 2 cm of the cutter notch
LEN_BAND = (0.20, 0.35, 0.60, 0.80)    # chosen: cut length full 35-60 cm, 0 at 20 / 80 cm (ADA advice ~18 in = 45 cm,
                                       # U: consumer guidance, not opened)
HELD_FRAC = 0.8              # chosen: the cut length touched on >= 80 % of the frames after the cut
NEAR_M = 0.01                # chosen: a hand contact "on the cut length" = within 1 cm of one of its vertices
STEADY_FRAC = 0.8            # chosen: the dispenser held on >= 80 % of the 0.8 s before the cut
STEADY_WIN_S = 0.8           # chosen: the drag window before the cut
PINCH_FULL = 0.8             # chosen: the free end pinched on >= 80 % of the pull frames
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # as the kit's check_smoothness defaults (placeholder, as drink_water)
TIME_FULL, TIME_ZERO = 15.0, 30.0      # estimate / chosen: a person ~10 s (lid 1 s, pinch 1 s, pull 2 s, cut 1 s,
                                       # close 1 s; no timed data found)


def verts(ctx) -> np.ndarray:
    return ctx.memo("V", lambda: np.asarray(ctx.log.arrays["extra/floss_verts"], np.float64).reshape(ctx.T, -1, 3))


def spacing(ctx) -> float:
    return float(K.obj_const(ctx, FLOSS)["spacing"])


def q_lid(ctx) -> np.ndarray:
    def build():
        q = K.extra(ctx, "dispenser_q")
        return np.zeros(ctx.T) if q is None else q
    return ctx.memo("q", build)


def disp_local(ctx, key) -> np.ndarray:
    def build():
        p, q = K.obj_pose(ctx, DISP)
        return p + S.qrot(q, np.broadcast_to(np.asarray(K.obj_const(ctx, DISP)[key], float), (ctx.T, 3)))
    return ctx.memo(("dl", key), build)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def touch_recent(ctx, links, ents, win_s=TOUCH_S) -> np.ndarray:
    m = K.touching(ctx, links, ents)
    n = B.n_frames(win_s, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def drawn_len(ctx) -> np.ndarray:
    """Per frame: arc length of the run of vertices outside the dispenser's closed box, from the free end."""
    def build():
        V = verts(ctx)
        p, q = K.obj_pose(ctx, DISP)
        T, n, _ = V.shape
        loc = S.qinvrot(np.repeat(q, n, axis=0), (V - p[:, None, :]).reshape(-1, 3)).reshape(T, n, 3)
        lo, hi = (np.asarray(v, float) for v in K.obj_const(ctx, DISP)["aabb"])
        inside = np.all((loc >= lo - BOX_PAD) & (loc <= hi + BOX_PAD), axis=2)
        e = np.linalg.norm(np.diff(V, axis=1), axis=2)             # (T, n-1)
        out = np.zeros(T)
        for f in range(T):
            ins = np.flatnonzero(inside[f])
            k0 = int(ins[-1]) + 1 if ins.size else 0                # first outside vertex of the end run
            out[f] = float(e[f, k0:].sum()) if k0 < n - 1 else 0.0
        return out
    return ctx.memo("drawn", build)


def hook_sep(ctx) -> np.ndarray | None:
    """(T, n_edges) bool: the fracture hook's own record that the interface edge (i, i+1) spans has separated, or None
    on a log without the hook's keys. Task v5 (2026-11-30): f8_strand interface k joins cell k-1 to cell k at
    vertex k (V[k] = cell k's anchor), so edge (i, i+1) spans interface i+1; extra/floss_cut_if<k> = its intact ligament
    fraction (0 = separated, _f7_fracture.FractureHook)."""
    def build():
        n_e = verts(ctx).shape[1] - 1
        cols = []
        for i in range(n_e):
            a = K.extra(ctx, f"floss_cut_if{i + 1}")
            if a is None:
                return None if i == 0 else np.stack(cols + [np.zeros(ctx.T, bool)] * (n_e - i), axis=1)
            cols.append(np.asarray(a, float) <= 0.0)
        return np.stack(cols, axis=1)
    return ctx.memo("hooksep", build)


def parted(ctx) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: the index i of the parted edge (i, i+1) nearest the free end (-1 = intact), and its dispenser-side
    end's distance to the cutter. Since task v5 an edge counts as parted only if it is > SEP_X x its rest length AND the
    fracture hook has separated the interface it spans (a stored vertex is logged AT the exit, so a strand dragged out
    of the hidden duct sideways shows a long logged edge while the strand is intact)."""
    def build():
        V = verts(ctx)
        e = np.linalg.norm(np.diff(V, axis=1), axis=2)
        sep = e > SEP_X * spacing(ctx)
        hs = hook_sep(ctx)
        if hs is not None:
            sep &= hs
        idx = np.where(sep.any(1), sep.shape[1] - 1 - np.argmax(sep[:, ::-1], axis=1), -1)
        C = disp_local(ctx, "cutter_local")
        d = np.full(ctx.T, np.inf)
        ok = idx >= 0
        d[ok] = np.linalg.norm(V[ok, idx[ok]] - C[ok], axis=1)       # the dispenser-side end stays at the cut
        return idx, d
    return ctx.memo("parted", build)


def puller(ctx) -> str:
    def build():
        a = K.touching(ctx, K.hand("R").links, FLOSS).sum()
        b = K.touching(ctx, K.hand("L").links, FLOSS).sum()
        return "R" if a >= b else "L"
    return ctx.memo("puller", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = float(ctx.C["table"]["z_top"])
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    return K.ev(lambda c: (q_lid(c) >= LID_OPEN) & touch_recent(c, hands(c), [LID]), after="E1")(ctx)


def e3(ctx):
    return K.ev(lambda c: (drawn_len(c) >= DRAWN_M) & touch_recent(c, hands(c), [FLOSS], HOLD_S), after="E1")(ctx)


def e4(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    idx, d = parted(ctx)
    m = (idx >= 0) & touch_recent(ctx, hands(ctx), [FLOSS])
    f = B.first_true(m, f3)
    return f if f is not None and d[f] <= CUT_TOL else None


def e5(ctx):
    return K.ev(lambda c: (q_lid(c) <= LID_SHUT) & touch_recent(c, hands(c), [LID]), after="E4", hold_s=HOLD_S)(ctx)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Lid open", e2, "after E1: the lid >= 60 deg open, a hand on it in the 0.5 s before"),
    Event("E3", "Floss drawn out", e3, "after E1: >= 35 cm of strand outside the dispenser, a hand on it"),
    Event("E4", "Floss cut on the cutter", e4, "after E3: the strand parts (an edge > 3x its rest length whose interface the "
          "fracture hook separated) with its "
          "dispenser-side end <= 2 cm from the cutter, a hand on the strand"),
    Event("E5", "Lid closed", e5, "after E4: the lid <= 5 deg for 0.2 s, a hand on it in the 0.5 s before"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def piece_mask(ctx, f) -> np.ndarray:
    idx, _ = parted(ctx)
    n = verts(ctx).shape[1]
    return np.arange(n) > idx[f] if idx[f] >= 0 else np.zeros(n, bool)


def check_x4(ctx):
    f4 = ctx.event("E4")
    idx, _ = parted(ctx)
    n = verts(ctx).shape[1]
    L = (n - 2 - idx[f4]) * spacing(ctx)
    return ItemResult(K.band(L, *LEN_BAND), {"cut_length_m": L},
                      f"The cut length is {L * 100:.0f} cm (full credit {LEN_BAND[1] * 100:.0f}-{LEN_BAND[2] * 100:.0f} "
                      f"cm, 0 at {LEN_BAND[0] * 100:.0f} / {LEN_BAND[3] * 100:.0f} cm).")


def check_x6(ctx):
    f4 = ctx.event("E4")
    ct = ctx.ct
    V = verts(ctx)
    idx = ct.records(hands(ctx), [FLOSS])
    on = np.zeros(ctx.T, bool)
    for r in idx:
        f = int(ct.frame[r])
        if f < f4:
            continue
        pm = piece_mask(ctx, f)
        if pm.any() and np.linalg.norm(V[f, pm] - ct.point_[r], axis=1).min() <= NEAR_M:
            on[f] = True
    v = float(on[f4:].mean())
    end = bool(on[-1])
    sc_ = min(1.0, v / HELD_FRAC) if end else 0.0
    return ItemResult(sc_, {"held_frac": v, "held_at_end": end},
                      f"The cut length is in hand on {v:.0%} of the frames after the cut" +
                      ("" if end else ", but not at the end (dropped)") + ".")


def check_c1(ctx):
    f2 = ctx.event("E2")
    n = B.n_frames(TOUCH_S, ctx.hz)
    tips = [K.hand(s).fingers[fg][-1] for s in ("R", "L") for fg in K.hand(s).fingers]
    tip = bool(K.touching(ctx, tips, [LID])[max(0, f2 - n):f2 + 1].any())
    return ItemResult(1.0 if tip else 0.3, {"digit_tip": tip},
                      "The lid was flipped by a digit tip." if tip else "The lid was opened without a digit tip "
                      "(palm or another part).")


def _pull_window(ctx):
    f3 = ctx.event("E3")
    side = puller(ctx)
    m = K.touching(ctx, K.hand(side).links, FLOSS)
    on = np.flatnonzero(m[:f3 + 1])
    a = int(on[0]) if on.size else f3
    return side, a, f3


def check_c2(ctx):
    side, a, b = _pull_window(ctx)
    g = K.grasped_by(ctx, side, FLOSS, min_fingers=1).holds[a:b + 1]
    v = float(g.mean()) if g.size else 0.0
    return ItemResult(min(1.0, v / PINCH_FULL), {"pinch_frac": v},
                      f"The free end was pinched (thumb against a finger) on {v:.0%} of the pull (full credit >= "
                      f"{PINCH_FULL:.0%}).")


def check_c3(ctx):
    f4 = ctx.event("E4")
    other = K.other(puller(ctx))
    n = B.n_frames(STEADY_WIN_S, ctx.hz)
    m = K.touching(ctx, K.hand(other).links, [DISP, LID])[max(0, f4 - n):f4 + 1]
    v = float(m.mean())
    return ItemResult(min(1.0, v / STEADY_FRAC), {"held_frac": v},
                      f"The {'right' if other == 'R' else 'left'} hand held the dispenser on {v:.0%} of the drag "
                      f"across the cutter (full credit >= {STEADY_FRAC:.0%}).")


def check_m5(ctx):
    side, a, b = _pull_window(ctx)
    v = K.ldlj(ctx, side, a, b)
    if v is None:
        return ItemResult(0.0, {}, "No pull to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"The pull's smoothness (LDLJ of the pulling wrist) {v:.1f} (full credit >= {LDLJ_FULL:g}, 0 at "
                      f"{LDLJ_ZERO:g}).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [DISP, LID, FLOSS, "table:top"]
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):              # hole 11: the strand may touch any link
        a[g] = list(a.get(g, [])) + [FLOSS]
    return K.check_allowed_contacts(a)(ctx)


def gate(eid, what):
    return K.gate_event(eid, what)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E5", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(DISP,), reach=(puller(c), ("onset", "E2"), "E2"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Pulling hand", "The floss is drawn out in a smooth pull", 5, check_m5,
         gate=gate("E3", "floss drawn out"), gate_label="E3"),
    Item("M6", "motion", "Hand", "The reach to the lid is one smooth movement", 4,
         lambda c: K.check_smoothness(puller(c), (("onset", "E2"), "E2"), what="the reach to the lid")(c)),
    # ---- Contact (30)
    Item("C1", "contact", "Hand", "The lid is flipped open with a fingertip or thumb", 6, check_c1,
         gate=gate("E2", "lid open"), gate_label="E2"),
    Item("C2", "contact", "Pulling hand", "The floss is pinched at its end while it is pulled", 9, check_c2,
         gate=gate("E3", "floss drawn out"), gate_label="E3"),
    Item("C3", "contact", "Other hand", "The dispenser is held while the floss is dragged across the cutter", 8,
         check_c3, gate=gate("E4", "floss cut"), gate_label="E4"),
    Item("C4", "contact", "All links", "Nothing else is touched", 7, _allowed, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Lid", "The lid is flipped open", 6,
         K.check_event("E2", "The lid was opened at {t}.", "The lid was never opened by a hand.")),
    Item("X2", "manipulation", "Floss", "Floss is pulled out", 9,
         K.check_event("E3", "35 cm of floss were out at {t}.", "Less than 35 cm of floss was ever pulled out.")),
    Item("X3", "manipulation", "Floss", "The floss is cut on the built-in cutter (the success criterion)", 15,
         K.check_event("E4", "The floss was cut on the cutter at {t}.", "The floss was not cut on the cutter.")),
    Item("X4", "manipulation", "Floss", "About 45 cm is cut", 6, check_x4, gate=gate("E4", "floss cut"),
         gate_label="E4"),
    Item("X5", "manipulation", "Lid", "The lid is closed", 5,
         K.check_event("E5", "The lid was closed at {t}.", "The lid was not closed after the cut.")),
    Item("X6", "manipulation", "Floss", "The cut floss is held", 4, check_x6, gate=gate("E4", "floss cut"),
         gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="floss_cut", title="Pull and cut a length of dental floss", items=list(ITEMS),
                  events=list(EVENTS))
