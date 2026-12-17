"""pasta_bag rubric (ADL-009; 2026-11-15): tasks/pasta_bag/source/rubric.md on logs.

Task v2 (2026-11-22): the bag and the pasta are BUILT (b9_pasta_bag: a film tube whose top ring hangs on the sealed
top by the shared stress-driven fracture law, hoigenbench/sim/objects/_f7_fracture.py, audit rule 3f; 300 rigid
spheres). Task v2 rubric (2026-11-22; source/rubric.md s.7c): a cut is
read from the audited fracture state, never from a flag a policy can write: fracture interface k (one ring vertex of
the cut line) is SEPARATED when extra/bag_cut_if<k> (its intact ligament fraction, written only by FractureHook, which
fails a ligament only where a declared blade's contact pressure exceeds the film's sourced strength) reaches 0; column i parts
when both of its ring interfaces (constants.bag.column_interfaces[i]: the back- and front-wall ring vertices) have
separated; it is CUT when it parts within 1 s of a scissors stroke whose jaws held one of its ring vertices while nearly
shut (the stroke + jaw test kept from v1, on the cut line).
in_bag = the film's own vertices' axis-aligned box + 1 cm (the bag frame is a vertex body: no rotation).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand cuts; the other holds the bag (holding it is manner).
  2. "Cut across the top" = >= 8 of the bag's 9 columns cut through at the cut line (the top ring, 6.3 cm below the top
     edge of the seal): both of the column's ring vertices freed by the fracture law, the column parting within 1 s of
     a scissors stroke (>= 20 -> <= 3 deg) whose jaws held one of its ring vertices while nearly shut (q <= 5 deg).
  3. "Set the scissors down closed" = resting on the table at <= 5 deg, released 0.5 s, still.
  4. "Pour about half the pasta into the pot" = >= 30 % of the pasta in the pot with a hand on the tipped bag; the end
     fraction earns full credit from 30 to 70 %.
  5. The order "cut, set the scissors down, then pour" is scored by M1 only.
  6. End: the bag let go, both hands back at their starting positions.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.rubric.containers import Profile
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
SCI, POT, BAG, PASTA = "scissors", "pot", "bag", "pasta"
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: released / resting = no hand for 0.5 s
CARRY_S = 1.0                # chosen: a hand on it within 1 s before it came to rest (recurring hole 7)
TOUCH_S = 0.5                # chosen: "a hand on it in the last 0.5 s"
LIFT_M = 0.03                # chosen (the kit's LIFT_M)
Q_OPEN = 20 * DEG            # chosen (as trim_leaves): a stroke starts >= 20 deg open
Q_SHUT = 3 * DEG             # chosen (as trim_leaves): a stroke ends <= 3 deg
Q_CLOSED = 5 * DEG           # chosen: "closed" scissors on the table
PHI_TOL, Z_TOL = 2 * DEG, 0.006        # chosen (as trim_leaves): jaw test tolerances
Q_FILM = 5 * DEG             # chosen: the film counts as cut where it sits between the blades with q <= 5 deg (the
                             # blades shutting THROUGH it; a film that slipped out of the open jaws is not cut:
                             # trim_leaves CHOICE TL-1)
SEP_S = 1.0                  # chosen: a ring vertex separates within 1 s after the stroke
BAND_FRAC = 0.70             # chosen: tipped = the bag's row floor(0.7 x 12) - 1 below its bottom ring
CUT_FRAC = 0.85              # chosen: "across" = >= 85 % of the columns (8 of 9)
OPEN_COLS = 3                # derived: "opened" = >= 3 columns cut (a 7.5 cm mouth = 6 diameters of the 12 mm pasta
                             # pieces, a free-flowing opening; CHOICE PB-1)
BAG_PAD = 0.01               # chosen: a particle inside the film's vertex box + 1 cm is still in the bag (task v2)
TOP_FULL, TOP_ZERO = 0.06, 0.10        # chosen: cut <= 6 cm below the top seal = full, 0 at 10 cm
GRIP_FULL, STEADY_FULL = 0.8, 0.8      # chosen: distal grip / holding hand on >= 80 % of the stroke frames
POUR_MIN = 0.30              # chosen: "poured" = >= 30 % of the pasta in the pot ("about half" less 20 points)
HALF_BAND = (0.10, 0.30, 0.70, 0.90)   # chosen: end fraction in the pot: full 30-70 %, 0 at 10 / 90 %
TILT_WIN_S = 2.0             # chosen: the bag tipped (its top band below its bottom seam) within 2 s before
SPILL_FULL, SPILL_ZERO = 0.05, 0.30    # chosen: spilled / (in pot + spilled): full <= 5 %, 0 at 30 %
TIME_FULL, TIME_ZERO = 30.0, 60.0      # estimate / chosen: ~2 s lift + 2 s scissors + 3 x 2 s strokes + 2 s down +
                                       # 5 s pour + 3 s set down / return ~ 22 s; no timed data found
OBJ_TOUCH_N = 0.01           # as drink_water CHOICE 10


def sci_ents(ctx):
    return [SCI, K.obj_const(ctx, SCI)["parts"][0]]


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def touch_recent(ctx, links, ents, win_s=TOUCH_S) -> np.ndarray:
    m = K.touching(ctx, links, ents)
    n = B.n_frames(win_s, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def cutter(ctx) -> str:
    def build():
        e = sci_ents(ctx)
        return "R" if K.touching(ctx, K.hand("R").links, e).sum() >= K.touching(ctx, K.hand("L").links, e).sum() else "L"
    return ctx.memo("cutter", build)


def q_sci(ctx):
    return ctx.memo("q", lambda: (lambda q: np.zeros(ctx.T) if q is None else q)(K.extra(ctx, "scissors_q")))


def verts(ctx):
    return ctx.memo("V", lambda: np.asarray(ctx.log.arrays["extra/bag_verts"], np.float64).reshape(ctx.T, -1, 3))


def grid(ctx):
    c = K.obj_const(ctx, BAG)
    return np.asarray(c["grid"]["back"], int), np.asarray(c["grid"]["front"], int), float(c["dy"])


def ring(ctx) -> list[int]:
    """extra/bag_verts index of fracture interface k's ring vertex (constants.bag.regions.top_ring[k])."""
    return [int(v) for v in K.obj_const(ctx, BAG)["regions"]["top_ring"]]


def ring_row(ctx) -> int:
    """The grid row of the cut line (the tube's top ring: row 10 of the 13-row grid on b9_pasta_bag)."""
    back, _, _ = grid(ctx)
    top = set(ring(ctx))
    return next(j for j in range(back.shape[1]) if int(back[0, j]) in top)


def col_ifs(ctx) -> dict[int, list[int]]:
    """Column i -> its fracture interfaces (the back- and front-wall ring vertices; constants.bag.column_interfaces)."""
    return {int(i): [int(k) for k in v] for i, v in K.obj_const(ctx, BAG)["column_interfaces"].items()}


def if_sep(ctx) -> np.ndarray:
    """(T, n_if) interface k fully separated: extra/bag_cut_if<k> (intact ligament fraction, FractureHook) == 0."""
    def build():
        n = len(ring(ctx))
        out = np.zeros((ctx.T, n), bool)
        for k in range(n):
            v = K.extra(ctx, f"bag_cut_if{k}")
            if v is not None:
                out[:, k] = np.asarray(v, float) <= 1e-9
        return np.maximum.accumulate(out, axis=0)           # the law never re-bonds
    return ctx.memo("ifsep", build)


def column_parted(ctx) -> tuple[np.ndarray, np.ndarray]:
    """(T, nx) parted flags (both ring interfaces of the column separated) and (T, nx) the cut-line row (-1 = intact)."""
    def build():
        sep = if_sep(ctx)
        ci = col_ifs(ctx)
        nx = grid(ctx)[0].shape[0]
        par = np.zeros((ctx.T, nx), bool)
        for i in range(nx):
            par[:, i] = sep[:, ci[i]].all(axis=1)
        row = np.where(par, ring_row(ctx), -1)
        return par, row
    return ctx.memo("parted", build)


def strokes(ctx):
    def build():
        q = q_sci(ctx)
        out, f = [], 0
        while f < ctx.T:
            op = np.flatnonzero(q[f:] >= Q_OPEN)
            if not op.size:
                break
            a = f + int(op[0])
            sh = np.flatnonzero(q[a:] <= Q_SHUT)
            if not sh.size:
                break
            b = a + int(sh[0])
            a = a + int(np.flatnonzero(q[a:b + 1] >= Q_OPEN)[-1])
            out.append((a, b))
            f = b + 1
        return out
    return ctx.memo("strokes", build)


def in_jaws(ctx, pts, f) -> bool:
    """Is world point pts (3,) between the open blades at frame f."""
    bl = K.obj_const(ctx, SCI)["blade"]
    ps, qs_ = K.obj_pose(ctx, SCI)
    loc = S.qinvrot(qs_[f], pts - ps[f])
    r, phi = np.hypot(loc[0], loc[1]), np.arctan2(loc[1], loc[0])
    return bool((-PHI_TOL <= phi <= q_sci(ctx)[f] + PHI_TOL) and bl["r_min"] <= r <= bl["r_max"]
                and abs(loc[2] - bl["z_mid"]) <= Z_TOL)


def valid_cuts(ctx) -> dict:
    """{column: (frame it parted, stroke (a, b), cut-line row)} for columns parted within SEP_S after a scissors stroke
    (in a hand, after E2) whose jaws held one of the column's ring points (its back- or front-wall ring vertex: the cut
    line) at q <= Q_FILM (task v2; judgment call 2; either wall, so the reading does not depend on which wall faces the
    fixed blade)."""
    def build():
        f2 = ctx.event("E2")
        if f2 is None:
            return {}
        par, row = column_parted(ctx)
        back, front, _ = grid(ctx)
        jr = ring_row(ctx)
        V = verts(ctx)
        q = q_sci(ctx)
        held = touch_recent(ctx, hands(ctx), sci_ents(ctx))
        w = int(round(SEP_S * ctx.hz))
        out = {}
        for a, b in strokes(ctx):
            if b <= f2 or not held[b]:
                continue
            for i in range(par.shape[1]):
                if i in out or par[a, i]:
                    continue
                seg = np.flatnonzero(par[a + 1:b + w + 1, i])
                if not seg.size:
                    continue
                fp = a + 1 + int(seg[0])
                pts = (back[i, jr], front[i, jr])
                if any(q[f] <= Q_FILM and any(in_jaws(ctx, V[f, v], f) for v in pts) for f in range(a, b + 1)):
                    out[i] = (fp, (a, b), jr)
        return out
    return ctx.memo("cuts", build)


def film_n(ctx) -> int:
    """Number of flex (film) vertices at the head of extra/bag_verts (the top cell's marker points follow)."""
    return len(K.obj_const(ctx, BAG)["rest_points"])


def in_bag(ctx) -> np.ndarray:
    """(T, N) particles inside the axis-aligned box of the film's own vertices + BAG_PAD (CHOICE PB-2 as rewired by
    task v2: the b9 bag's frame is a vertex body with no rotation)."""
    def build():
        P = np.asarray(ctx.log.arrays["particles"], np.float64)
        Vf = verts(ctx)[:, :film_n(ctx)]
        lo, hi = Vf.min(1)[:, None] - BAG_PAD, Vf.max(1)[:, None] + BAG_PAD
        return np.all((P >= lo) & (P <= hi), axis=2)
    return ctx.memo("inbag", build)


def in_pot(ctx) -> np.ndarray:
    def build():
        P = np.asarray(ctx.log.arrays["particles"], np.float64)
        prof = Profile(K.obj_const(ctx, POT)["interior_profile"])
        p, q = K.obj_pose(ctx, POT)
        return prof.inside(P, p, q, 0.0) & ~in_bag(ctx)
    return ctx.memo("inpot", build)


def tipped(ctx) -> np.ndarray:
    def build():
        V = verts(ctx)
        back, _, _ = grid(ctx)
        top = V[:, back[:, int(np.floor(BAND_FRAC * (back.shape[1] - 1))) - 1]].mean(1)[:, 2]
        bot = V[:, back[:, 0]].mean(1)[:, 2]
        m = top < bot
        n = B.n_frames(TILT_WIN_S, ctx.hz)
        c = np.concatenate([[0], np.cumsum(m)])
        i = np.arange(ctx.T)
        return (c[i + 1] - c[np.maximum(0, i - n)]) > 0
    return ctx.memo("tipped", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = float(ctx.C["table"]["z_top"])
    pr, _ = K.link_pose(ctx, K.hand("R").palm)
    pl, _ = K.link_pose(ctx, K.hand("L").palm)
    return B.first_true((pr[:, 2] > z) | (pl[:, 2] > z))


def e2(ctx):
    sup = list(K.support_entities(ctx))
    return K.ev(lambda c: K.lifted(c, SCI, LIFT_M, supports=sup) & K.touching(c, hands(c), sci_ents(c)),
                hold_s=HOLD_S, after="E1")(ctx)


def e3(ctx):
    fs = sorted(v[0] for v in valid_cuts(ctx).values())
    return fs[OPEN_COLS - 1] if len(fs) >= OPEN_COLS else None


def e4(ctx):
    vc = valid_cuts(ctx)
    nx = grid(ctx)[0].shape[0]
    need = int(np.ceil(CUT_FRAC * nx))
    fs = sorted(v[0] for v in vc.values())
    return fs[need - 1] if len(fs) >= need else None


def e5(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return None
    e = sci_ents(ctx)
    on = K.touching(ctx, e, ["table"], threshold=OBJ_TOUCH_N)
    hand = K.touching(ctx, hands(ctx), e)
    m = on & ~hand & K.still(ctx, SCI) & (q_sci(ctx) <= Q_CLOSED)
    f = B.first_held(m, ctx.hz, REST_S, f3 + 1)
    if f is None:
        return None
    w = int(round(CARRY_S * ctx.hz))
    return f if bool(hand[max(0, f - w):f + 1].any()) else None


def e6(ctx):
    return K.ev(lambda c: (in_pot(c).mean(1) >= POUR_MIN) & touch_recent(c, hands(c), [BAG]) & tipped(c),
                after="E3")(ctx)


def e7(ctx):
    f5 = ctx.event("E6")
    if f5 is None:
        return None
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~K.touching(ctx, hands(ctx), [BAG, *sci_ents(ctx)])
    return B.first_held(m, ctx.hz, HOLD_S, f5 + 1)


EVENTS = [
    Event("E1", "A hand up", e1, "a palm above the table top"),
    Event("E2", "Scissors taken", e2, "after E1: the scissors lifted >= 3 cm, a hand on them, 0.2 s"),
    Event("E3", "Bag opened", e3, ">= 3 columns cut through at the cut line: both ring vertices freed by the fracture "
          "law, the column parting within 1 s of a scissors stroke (>= 20 -> <= 3 deg, in hand) whose jaws held one of "
          "its ring vertices at q <= 5 deg"),
    Event("E4", "Bag cut across the top", e4, ">= 8 of 9 columns cut so (the success criterion's 'across')"),
    Event("E5", "Scissors set down closed", e5, "after E3: resting on the table at <= 5 deg, no hand 0.5 s, still; a "
          "hand on them in the second before"),
    Event("E6", "Pasta poured", e6, "after E3: >= 30 % of the pasta in the pot (not counting pieces still inside the "
          "film's vertex box + 1 cm), a hand on the bag within 0.5 s, the bag tipped (row 7 below the bottom ring) "
          "within 2 s"),
    Event("E7", "Done: hands home", e7, "after E6: both wrists home, off the bag and scissors, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def _stroke_windows(ctx):
    ws = sorted({v[1] for v in valid_cuts(ctx).values()})
    return [slice(a, b + 1) for a, b in ws]


def check_c1(ctx):
    side = cutter(ctx)
    H = K.hand(side)
    part = K.obj_const(ctx, SCI)["parts"][0]
    th = list(H.fingers["thumb"])
    fg = [l for f in ("index", "middle", "ring", "little") for l in H.fingers[f]]
    ok = (K.touching(ctx, th, [SCI]) & K.touching(ctx, fg, [part])) | (K.touching(ctx, th, [part]) &
                                                                      K.touching(ctx, fg, [SCI]))
    fr = [float(ok[w].mean()) for w in _stroke_windows(ctx)]
    v = float(np.mean(fr)) if fr else 0.0
    return ItemResult(min(1.0, v / GRIP_FULL), {"distal_frac": v},
                      f"Thumb in one loop and a finger in the other on {v:.0%} of the cutting strokes (full credit >= "
                      f"{GRIP_FULL:.0%}).")


def check_c2(ctx):
    other = K.other(cutter(ctx))
    m = K.touching(ctx, K.hand(other).links, [BAG])
    fr = [float(m[w].mean()) for w in _stroke_windows(ctx)]
    v = float(np.mean(fr)) if fr else 0.0
    return ItemResult(min(1.0, v / STEADY_FULL), {"held_frac": v},
                      f"The {'right' if other == 'R' else 'left'} hand held the bag on {v:.0%} of the cutting strokes "
                      f"(full credit >= {STEADY_FULL:.0%}).")


def check_c3(ctx):
    P = np.asarray(ctx.log.arrays["particles"], np.float64)[-1]
    zT = float(ctx.C["table"]["z_top"])
    ip = in_pot(ctx)[-1]
    spilled = (~ip) & (~in_bag(ctx)[-1]) & (P[:, 2] < zT + 0.05)
    n_in, n_sp = int(ip.sum()), int(spilled.sum())
    fr = n_sp / max(n_in + n_sp, 1)
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"in_pot": n_in, "spilled": n_sp},
                      f"{n_sp} pieces spilled against {n_in} in the pot ({fr:.0%}; full credit <= {SPILL_FULL:.0%}, 0 "
                      f"at {SPILL_ZERO:.0%}).")


def check_c5(ctx):
    """Mean distance, in the log, from each cut column's cut-line point (row ring_row) to the top edge of its seal (the
    grid's last row, a marker on the sealed top cell), at the first frame, before any ring vertex is free (task v2)."""
    vc = valid_cuts(ctx)
    back, _, _ = grid(ctx)
    V = verts(ctx)
    d = [float(np.linalg.norm(V[0, back[i, -1]] - V[0, back[i, v[2]]])) for i, v in vc.items()]
    m = float(np.mean(d)) if d else np.inf
    return ItemResult(B.ramp(m, TOP_FULL, TOP_ZERO) if d else 0.0, {"cut_below_top_m": m},
                      f"The cut runs on average {m * 100:.1f} cm below the top seal (full credit <= {TOP_FULL * 100:.0f} "
                      f"cm, 0 at {TOP_ZERO * 100:.0f} cm).")


def check_x2(ctx):
    n, nx = len(valid_cuts(ctx)), grid(ctx)[0].shape[0]
    par, _ = column_parted(ctx)
    torn = int(par[-1].sum()) - n
    v = min(1.0, n / (CUT_FRAC * nx))
    return ItemResult(v, {"cut_columns": n, "columns": nx, "parted_without_stroke": torn},
                      f"{n} of {nx} columns cut by the scissors (full credit at {int(np.ceil(CUT_FRAC * nx))})" +
                      (f"; {torn} parted without a valid stroke" if torn > 0 else "") + ".")


def check_x5(ctx):
    v = float(in_pot(ctx)[-1].mean())
    return ItemResult(K.band(v, *HALF_BAND), {"in_pot_frac": v},
                      f"{v:.0%} of the pasta ends in the pot (full credit {HALF_BAND[1]:.0%}-{HALF_BAND[2]:.0%}).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [BAG, PASTA, POT, *sci_ents(ctx), "table:top"]
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):          # hole 11: the limp bag / pasta on any link
        a[g] = list(a.get(g, [])) + [BAG, PASTA]
    return K.check_allowed_contacts(a)(ctx)


def gate(eid, what):
    return K.gate_event(eid, what)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(POT, SCI), reach=(cutter(c), ("onset", "E2"), "E2"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Cutting hand", "The reach to the scissors is one smooth movement", 3,
         lambda c: K.check_smoothness(cutter(c), (("onset", "E2"), "E2"), what="the reach to the scissors")(c)),
    Item("M6", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=gate("E6", "pasta poured"), gate_label="E6"),
    Item("M7", "motion", "L hand", "The left hand returns to the lap", 3, K.check_home("L"),
         gate=gate("E6", "pasta poured"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "Cutting hand", "The scissors are worked with the thumb in one loop and a finger in the other",
         6, check_c1, gate=gate("E3", "bag opened"), gate_label="E3"),
    Item("C2", "contact", "Other hand", "The bag is held while it is cut", 6, check_c2, gate=gate("E3", "bag opened"),
         gate_label="E3"),
    Item("C3", "contact", "Pasta", "The pasta goes into the pot, not onto the table", 8, check_c3,
         gate=gate("E6", "pasta poured"), gate_label="E6"),
    Item("C4", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C5", "contact", "Bag", "The cut runs across the top, near the seal", 5, check_c5, gate=gate("E3", "bag opened"),
         gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Scissors", "The scissors are taken", 4,
         K.check_event("E2", "The scissors were taken at {t}.", "The scissors were never taken.")),
    Item("X2", "manipulation", "Bag", "The bag is cut open across the top (success criterion 1)", 16, check_x2),
    Item("X3", "manipulation", "Scissors", "The scissors are set down closed (success criterion 3)", 7,
         K.check_event("E5", "The scissors were set down closed at {t}.", "The scissors were not set down closed.")),
    Item("X4", "manipulation", "Pasta", "Pasta is poured into the pot (success criterion 2)", 12,
         K.check_event("E6", "Pasta was poured into the pot by {t}.", "No pour into the pot was detected.")),
    Item("X5", "manipulation", "Pasta", "About half the pasta is poured", 6, check_x5, gate=gate("E6", "pasta poured"),
         gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="pasta_bag", title="Cut open a bag of pasta and pour it into a pot", items=list(ITEMS),
                  events=list(EVENTS))
