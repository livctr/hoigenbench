"""fold_towel rubric (draft; status pending_physics): tasks/fold_towel/source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The towel is a flex: its state is read from extra/towel_verts (T, V, 3)
and constants.objects.towel (grid, rest_size). Cloth measures:
hoigenbench/taskkit/cloth.py.
Every threshold is labelled; judgment calls are listed in source/rubric.md section 6.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K


DEG = np.pi / 180
TOWEL = "towel"

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a hold lasts >= 0.2 s
LIFT_DZ = 0.03               # chosen: a vertex is "up" > 3 cm above the table top
LIFT_FRAC = 0.5              # chosen: lifted = >= 50 % of the towel's vertices up, while a hand holds it
FLAT_AREA = 0.85             # chosen: laid flat = footprint >= 85 % of the flat area ...
FLAT_SINGLE = 0.85           # chosen: ... >= 85 % of it a single layer ...
FLAT_DZ = 0.02               # chosen: ... every vertex within 2 cm of the table (cloth_measures FLAT_DZ_M)
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen: the cloth is still (every vertex < 2 cm/s for 0.5 s)
# v3 (2026-12-08): "laid flat" (E4) reads the towel, not the cloth bunched inside a pinch: vertices
# within HELD_R of a hand link touching the towel (its contact point or its link origin) are left out of the 2 cm height test
# and of the stillness test, and E4's stillness uses the vertex velocity averaged over STILL_AVG_S (the displacement over
# 0.1 s): a held towel lying flat on the table jitters 2-7 cm/s frame to frame (solver noise), 0.6-1.8 cm/s
# averaged. Every threshold (85 % area, 85 % single layer, 2 cm, 2 cm/s for 0.5 s) is unchanged.
HELD_R = 0.03                # chosen (v3): ~3 cm around a fingertip / pad that touches the towel
STILL_AVG_S = 0.1            # chosen (v3): 0.1 s moving average for E4's stillness
HALF_BAND = (0.40, 0.60)     # chosen: footprint / flat area after the half fold (ideal 0.5)
HALF_SIDE_TOL = 0.25         # chosen: the half fold's sides within 25 % of (L, W/2) (lengthwise, not widthwise)
SIXTH_BAND = (0.12, 0.22)    # chosen: "about 1/6" = 0.167 within ~0.7-1.3 x
SIXTH_SIDE_TOL = 0.30        # chosen: the final sides within 30 % of (L/3, W/2)
THICK_FRAC = 0.70            # chosen: >= 70 % of the final footprint is >= 4 layers (ideal 6; edges read fewer)
RECT_MIN = 0.85              # chosen: outline >= 85 % of its minimum bounding rectangle (a crumpled heap reads ~0.65)
EDGE_ALIGN_M = 0.03          # chosen: the two long edges of the lengthwise fold within 3 cm (mean pair distance)
CORNER_NEAR_M = 0.06         # chosen: a hand "holds a corner" when its thumb contact is within 6 cm of that corner
SAMPLE_S = 0.25              # chosen: fold-state measures are evaluated every 0.25 s (and at the ends)
TIME_FULL, TIME_ZERO = 30.0, 60.0      # chosen: a person folds a small towel in ~10-15 s (estimate, no timed data)
PRESS_FULL, PRESS_ZERO = 30.0, 60.0    # chosen: hand force on the table while smoothing (drink_water's 20-35 N palm
                                       # pushes cost nothing; AUTHORING 7.4 asks for a cap)
TABLE_EDGE_M = 0.0           # chosen: the folded towel's footprint inside the table polygon


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        self.z_T = float(C["table"]["z_top"])
        self.poly = np.asarray(C["table"]["polygon"], np.float64)
        self.table = C["table"].get("entity", "table")
        tc = C["objects"][TOWEL]
        self.c = tc
        self.ent = tc.get("entity", TOWEL)
        self.L, self.W = (float(v) for v in tc["rest_size"])
        self.A0 = self.L * self.W
        # v2: a grid cloth (fakes, k = ix * ny + iy) or a meshed cloth (k13d_woven_cloth /
        # cloth_graded: landmarks hem_y0 / hem_y1 + faces); the long hems are paired point by point (hem_pairs).
        self.grid = tc.get("grid")
        if self.grid is not None:
            self.nx, self.ny = (int(v) for v in self.grid)
        self.corners = {k: int(np.atleast_1d(tc["landmarks"][k])[0]) for k in ("c00", "c10", "c01", "c11")}


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def V(ctx):
    return CL.verts(ctx, TOWEL)


def F_(ctx):
    return CL.faces(ctx, TOWEL)


def holds_any(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("holds_any", lambda: CL.holds(ctx, "R", s.ent) | CL.holds(ctx, "L", s.ent))


def held(ctx, side) -> np.ndarray:
    return CL.holds(ctx, side, sc(ctx).ent)


def settled(ctx) -> np.ndarray:
    return CL.settled(ctx, TOWEL, SETTLE_V, SETTLE_S)


def held_excl(ctx, f: int, Vf: np.ndarray) -> np.ndarray:
    """(V,) bool, v3: vertices within HELD_R of a hand phalanx touching the towel at frame f (its contact point
    or its link origin)."""
    def build():
        s = sc(ctx)
        links = [l for side in ("L", "R") for l in K.hand(side).phalanges()]
        P = [ctx.ct.point(l, s.ent) for l in links if l in ctx.ct.index]
        O = [K.link_pose(ctx, l)[0] for l in links if l in ctx.ct.index]
        return (np.stack(P, 0), np.stack(O, 0)) if P else (np.zeros((0, ctx.T, 3)), np.zeros((0, ctx.T, 3)))
    P, O = ctx.memo("held_pts", build)
    act = np.isfinite(P[:, f, 0])
    ex = np.zeros(len(Vf), bool)
    for i in np.where(act)[0]:
        ex |= (np.linalg.norm(Vf - P[i, f], axis=1) < HELD_R) | (np.linalg.norm(Vf - O[i, f], axis=1) < HELD_R)
    return ex


def settled_towel(ctx) -> np.ndarray:
    """(T,) v3 (E4 only): every vertex outside a pinch (held_excl) moves < SETTLE_V averaged over STILL_AVG_S
    (|V(t) - V(t - 0.1 s)| / 0.1 s) at every frame of the last SETTLE_S."""
    def build():
        Vt = V(ctx)
        n = max(1, int(round(STILL_AVG_S * ctx.hz)))
        ok = np.zeros(ctx.T, bool)
        for f in range(n, ctx.T):
            v = np.linalg.norm(Vt[f] - Vt[f - n], axis=1) * ctx.hz / n
            ex = held_excl(ctx, f, Vt[f])
            ok[f] = bool((v[~ex] < SETTLE_V).all()) if (~ex).any() else False
        m = max(1, int(round(SETTLE_S * ctx.hz)))
        return np.convolve(ok.astype(int), np.ones(m, int))[:ctx.T] >= m
    return ctx.memo("settled_towel", build)


HEM_N = 24                   # chosen (v2): points per long hem for the meshed cloth's edge pairing (clothfold.ClothGeom.align)


def hem_pairs(ctx, V0):
    """Two functions V -> (n, 3) giving matching points along the two long hems (y0: c00 -> c10, y1: c01 -> c11).
    Grid cloth: the grid rows iy = 0 and iy = ny - 1 (unchanged v1 rule). Meshed cloth: each hem's landmark vertices
    ordered by their fraction along the hem at the first frame, then sampled at HEM_N equal fractions (linear between
    vertices), as clothfold.ClothGeom.align does."""
    s = sc(ctx)
    if s.grid is not None:
        iy0 = np.arange(s.nx) * s.ny
        iy1 = iy0 + s.ny - 1
        return (lambda V: V[iy0]), (lambda V: V[iy1])
    lm = s.c["landmarks"]
    t = np.linspace(0.0, 1.0, HEM_N)

    def hem(key, a, b):
        idx = np.asarray(lm[key], int)
        d = V0[s.corners[b]] - V0[s.corners[a]]
        f = (V0[idx] - V0[s.corners[a]]) @ d / max(float(d @ d), 1e-12)
        o = np.argsort(f)
        idx, f = idx[o], np.clip(f[o], 0.0, 1.0)
        return lambda V: np.stack([np.interp(t, f, V[idx, k]) for k in range(3)], -1)
    return hem("hem_y0", "c00", "c10"), hem("hem_y1", "c01", "c11")


def state(ctx) -> dict:
    """Per sampled frame: footprint ratio, layer fractions, rectangularity, sides, flatness, long-edge alignment."""
    def build():
        s = sc(ctx)
        Vt, F = V(ctx), F_(ctx)
        fr = CL.sample_frames(ctx, SAMPLE_S)
        hem0, hem1 = hem_pairs(ctx, Vt[0])
        rows = {k: np.full(len(fr), np.nan) for k in ("ratio", "single", "thick", "rect", "long", "short", "zmax",
                                                      "align")}
        for j, f in enumerate(fr):
            fp = CL.footprint(Vt[f], F)
            rows["ratio"][j] = fp["area"] / s.A0
            rows["single"][j] = fp["frac_layers"].get(1, 0.0)
            rows["thick"][j] = float((fp["layers"] >= 4).mean()) if len(fp["layers"]) else 0.0
            mr = CL.min_rect(fp["cells"])
            rows["rect"][j] = fp["area"] / mr["area"] if mr["area"] > 0 else 0.0
            rows["long"][j], rows["short"][j] = mr["sides"]
            rows["zmax"][j] = Vt[f, ~held_excl(ctx, f, Vt[f]), 2].max() - s.z_T     # v3: outside the pinches
            rows["align"][j] = float(np.linalg.norm(hem0(Vt[f])[:, :2] - hem1(Vt[f])[:, :2], axis=-1).mean())
        return fr, rows
    return ctx.memo("state", build)


def _mask_from_samples(ctx, ok: np.ndarray) -> np.ndarray:
    fr, _ = state(ctx)
    m = np.zeros(ctx.T, bool)
    m[fr[ok]] = True
    return m


def flat_mask(ctx) -> np.ndarray:
    def build():
        _, r = state(ctx)
        ok = (r["ratio"] >= FLAT_AREA) & (r["single"] >= FLAT_SINGLE) & (r["zmax"] <= FLAT_DZ)
        return _mask_from_samples(ctx, ok) & settled_towel(ctx)          # v3
    return ctx.memo("flat", build)


def _sides_ok(long_, short, want_long, want_short, tol):
    return (np.abs(long_ / want_long - 1) <= tol) & (np.abs(short / want_short - 1) <= tol)


def half_mask(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        _, r = state(ctx)
        ok = ((r["ratio"] >= HALF_BAND[0]) & (r["ratio"] <= HALF_BAND[1]) & (r["rect"] >= RECT_MIN)
              & _sides_ok(r["long"], r["short"], s.L, s.W / 2, HALF_SIDE_TOL) & (r["align"] <= EDGE_ALIGN_M))
        return _mask_from_samples(ctx, ok) & settled(ctx)
    return ctx.memo("half", build)


def sixth_ok_rows(ctx) -> np.ndarray:
    s = sc(ctx)
    _, r = state(ctx)
    a, b = sorted((s.L / 3, s.W / 2), reverse=True)
    return ((r["ratio"] >= SIXTH_BAND[0]) & (r["ratio"] <= SIXTH_BAND[1]) & (r["thick"] >= THICK_FRAC)
            & (r["rect"] >= RECT_MIN) & _sides_ok(r["long"], r["short"], a, b, SIXTH_SIDE_TOL)
            & (r["align"] <= EDGE_ALIGN_M))


def sixth_mask(ctx) -> np.ndarray:
    return ctx.memo("sixth", lambda: _mask_from_samples(ctx, sixth_ok_rows(ctx)) & settled(ctx))


def handled_between(ctx, a, b) -> bool:
    """A hand held the towel at some frame in (a, b]: every fold event is gated on the hands doing it."""
    if a is None or b is None or b <= a:
        return False
    return bool(holds_any(ctx)[a + 1:b + 1].any())


def _first_after_handled(ctx, mask, prev_eid):
    pf = ctx.event(prev_eid)
    if pf is None:
        return None
    m = mask & (np.cumsum(holds_any(ctx) & (np.arange(ctx.T) > pf)) > 0)   # a hold happened after prev
    return B.first_true(m, pf + 1)


# ---- events --------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    up = (K.link_pose(ctx, K.hand("R").palm)[0][:, 2] > z) | (K.link_pose(ctx, K.hand("L").palm)[0][:, 2] > z)
    return B.first_true(up, 0)


def e2(ctx):
    return B.first_held(holds_any(ctx), ctx.hz, HOLD_S, B.after(ctx.event("E1")))


def e3(ctx):
    s = sc(ctx)
    m = holds_any(ctx) & (CL.lifted_frac(ctx, TOWEL, s.z_T, LIFT_DZ) >= LIFT_FRAC)
    return B.first_true(m, ctx.event("E2"))


def e4(ctx):
    # v2: the towel now starts flat, so "laid flat" counts only after the pick-up (E3), not
    # after the first hold (E2): it must be lifted and laid back flat.
    return _first_after_handled(ctx, flat_mask(ctx), "E3")


def e5(ctx):
    return _first_after_handled(ctx, half_mask(ctx), "E4")


def e6(ctx):
    return _first_after_handled(ctx, sixth_mask(ctx), "E5")


def e7(ctx):
    s = sc(ctx)
    hands = K.hand("R").links + K.hand("L").links
    free = ~ctx.ct.c(hands, s.ent)
    return B.first_held(free, ctx.hz, 0.5, B.after(ctx.event("E6")))


def e8(ctx):
    home = K.home_mask(ctx, "R") & K.home_mask(ctx, "L")
    return B.first_true(home, B.after(ctx.event("E7")))


# ---- items ---------------------------------------------------------------------------------------------------------
def check_bimanual(ctx) -> ItemResult:
    """C1: both hands hold the towel during the spread (E2..E4) and at the lengthwise fold (E4..E5)."""
    out, parts = {}, []
    for a, b, label in (("E2", "E4", "spread"), ("E4", "E5", "lengthwise fold")):
        fa, fb = ctx.event(a), ctx.event(b)
        if fa is None or fb is None:
            out[label] = None
            parts.append(0.0)
            continue
        both = (held(ctx, "R") & held(ctx, "L"))[fa:fb + 1]
        ok = bool(B.first_held(both, ctx.hz, HOLD_S, 0) is not None)
        out[label] = ok
        parts.append(float(ok))
    sc_ = float(np.mean(parts))
    return ItemResult(sc_, out, "Both hands held the towel together during: " +
                      ", ".join(f"{k} {'yes' if v else ('no' if v is not None else 'phase not reached')}"
                                for k, v in out.items()) + ".")


def _thumb_point(ctx, side):
    H = K.hand(side)
    return CL._mean_point(ctx, H.phalanges("thumb"), sc(ctx).ent)


def check_corners(ctx) -> ItemResult:
    """C2: at each fold, the folding hand(s) hold the towel at the corners being moved (grasp corners)."""
    s = sc(ctx)
    Vt = V(ctx)
    res, parts = {}, []
    for a, b, label in (("E4", "E5", "lengthwise"), ("E5", "E6", "thirds")):
        fa, fb = ctx.event(a), ctx.event(b)
        if fa is None or fb is None:
            res[label] = None
            parts.append(0.0)
            continue
        best = np.inf
        for side in ("R", "L"):
            h = held(ctx, side)[fa:fb + 1]
            if not h.any():
                continue
            p = _thumb_point(ctx, side)[fa:fb + 1][h]
            C = np.stack([Vt[fa:fb + 1][h][:, k] for k in s.corners.values()], 1)     # (n, 4, 3)
            d = np.linalg.norm(C - p[:, None, :], axis=-1).min(1)
            best = min(best, float(np.nanmin(d)) if np.isfinite(d).any() else np.inf)
        ok = best <= CORNER_NEAR_M
        res[label] = None if not np.isfinite(best) else round(best, 3)
        parts.append(float(ok))
    return ItemResult(float(np.mean(parts)), res,
                      "Closest hold to a towel corner during each fold: " +
                      ", ".join(f"{k} {'-' if v is None else f'{v * 100:.1f} cm'}" for k, v in res.items()) +
                      f" (a corner grasp is within {CORNER_NEAR_M * 100:.0f} cm).")


def check_press(ctx) -> ItemResult:
    s = sc(ctx)
    hands = K.hand("R").links + K.hand("L").links
    f = ctx.ct.force(hands, [s.table, s.ent])
    pk = float(f.max()) if len(f) else 0.0
    return ItemResult(B.ramp(pk, PRESS_FULL, PRESS_ZERO), {"peak_N": pk},
                      f"Peak hand force on the towel and table: {pk:.1f} N (full credit <= {PRESS_FULL:.0f} N, 0 at "
                      f"{PRESS_ZERO:.0f} N; smoothing a fold takes a few newtons).")


def check_event(eid, done, missing):
    return K.check_event(eid, done, missing)


def check_flat_quality(ctx) -> ItemResult:
    f = ctx.event("E4")
    if f is None:
        return ItemResult(0.0, {}, "The towel was never laid flat (one layer over >= 85 % of its area, within 2 cm of "
                                   "the table, still) after being held.")
    return ItemResult(1.0, {"E4": f}, f"Laid flat at {ctx.fmt_t(f)}.")


def check_half(ctx) -> ItemResult:
    f = ctx.event("E5")
    if f is not None:
        return ItemResult(1.0, {"E5": f}, f"Folded in half lengthwise at {ctx.fmt_t(f)} (half the area, long edges "
                                          f"aligned within {EDGE_ALIGN_M * 100:.0f} cm).")
    s = sc(ctx)
    fr, r = state(ctx)
    j = int(np.nanargmin(np.abs(r["ratio"] - 0.5)))
    return ItemResult(0.0, {"closest": {k: float(v[j]) for k, v in r.items()}},
                      f"No lengthwise half fold after the towel was laid flat (closest: area ratio {r['ratio'][j]:.2f}, "
                      f"sides {r['long'][j] * 100:.0f} x {r['short'][j] * 100:.0f} cm, want about {s.L * 100:.0f} x "
                      f"{s.W * 50:.0f}; long-edge gap {r['align'][j] * 100:.1f} cm).")


def check_sixth(ctx) -> ItemResult:
    f = ctx.event("E6")
    if f is not None:
        return ItemResult(1.0, {"E6": f}, f"Folded into a neat rectangle about 1/6 of its flat size at {ctx.fmt_t(f)}.")
    fr, r = state(ctx)
    j = len(fr) - 1
    return ItemResult(0.0, {"end": {k: float(v[j]) for k, v in r.items()}},
                      f"No thirds fold into a 1/6 rectangle after the half fold (at the end: area ratio "
                      f"{r['ratio'][j]:.2f}, >= 4 layers on {r['thick'][j]:.0%}, outline {r['rect'][j]:.0%} of its "
                      f"bounding rectangle).")


def check_on_table(ctx) -> ItemResult:
    """X5: the towel never touches the floor, and ends on the table top inside its polygon, released."""
    s = sc(ctx)
    fl = bool(ctx.ct.c(s.ent, "floor", threshold=K.OBJ_TOUCH_N).any()) if "floor" in ctx.ct.index else False
    Vend = V(ctx)[-1]
    in_frac = float(CL.points_in_poly(Vend[:, :2], s.poly).mean())
    on = float(Vend[:, 2].max() - s.z_T) <= 0.06 and float(Vend[:, 2].min()) >= s.z_T - 0.01
    hands = K.hand("R").links + K.hand("L").links
    free = not bool(ctx.ct.c(hands, s.ent)[-1])
    ok = (not fl) and in_frac >= 1.0 and on and free
    return ItemResult(float(ok), {"floor": fl, "inside_frac": in_frac, "on_top": on, "released": free},
                      f"Towel touched the floor: {'yes' if fl else 'no'}; at the end {in_frac:.0%} of it over the table "
                      f"top, resting on it: {'yes' if on else 'no'}, released: {'yes' if free else 'no'}.")


def check_neat(ctx) -> ItemResult:
    """X6: end-state neatness, graded: outline rectangularity and long-edge alignment at the last frame."""
    fr, r = state(ctx)
    if ctx.event("E6") is None:
        return ItemResult(0.0, {}, "No final fold to judge.")
    j = len(fr) - 1
    a = B.ramp(1 - r["rect"][j], 1 - 0.95, 1 - RECT_MIN)
    b = B.ramp(r["align"][j], 0.01, EDGE_ALIGN_M)
    return ItemResult(0.5 * a + 0.5 * b, {"rect": r["rect"][j], "align_m": r["align"][j]},
                      f"At the end the outline fills {r['rect'][j]:.0%} of its bounding rectangle (full >= 95 %) and the "
                      f"long edges are {r['align'][j] * 100:.1f} cm apart (full <= 1 cm).")


ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [TOWEL, "table:top"], "L_hand": [TOWEL, "table:top"]}


def build_rubric() -> Rubric:
    g = K.gate_event
    events = [
        Event("E1", "Hands up", e1, "a wrist above the table top"),
        Event("E2", "Towel held", e2, "a pinch or gather by either hand held >= 0.2 s"),
        Event("E3", "Towel picked up", e3, "after E2: >= 50 % of its vertices > 3 cm above the table while held"),
        Event("E4", "Laid flat", e4, "after E3 (picked up) and a hold: one layer over >= 85 % of its area, within 2 cm, still"),
        Event("E5", "Folded in half lengthwise", e5, "after E4 and a hold: area 0.4-0.6, sides ~(L, W/2), edges aligned"),
        Event("E6", "Folded in thirds", e6, "after E5 and a hold: area 0.12-0.22, >= 4 layers, rectangular, aligned"),
        Event("E7", "Released", e7, "after E6: no hand on the towel for 0.5 s"),
        Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm and 30 deg of their start"),
    ]
    order = [("E1", "<", "E2"), ("E2", "<=", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
             ("E6", "<", "E7"), ("E7", "<", "E8")]
    items = [
        Item("M1", "motion", "Body", "Phases happen in the stated order", 5, K.check_order(order)),
        Item("M2", "motion", "Body", "The person stays seated", 3, K.check_seated(), multiplier="progress"),
        Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
             K.check_time_band(("onset", "R", "E2"), "E7", TIME_FULL, TIME_ZERO), gate=g("E7"), gate_label="E7"),
        Item("M4", "motion", "Body", "Physically plausible human motion", 5,
             K.check_plausibility(objects=(TOWEL,)), multiplier="progress"),
        Item("M5", "motion", "R hand", "A smooth reach towards the towel", 3,
             K.check_smoothness("R", (("onset", "E2"), "E2"), what="the reach to the towel"), gate=g("E2"),
             gate_label="E2"),
        Item("M6", "motion", "Hands", "Both hands \"return to their lap\"", 5,
             lambda ctx: _home_both(ctx), gate=g("E7"), gate_label="E7"),
        Item("C1", "contact", "Hands", "Both hands hold the towel to spread it and for the lengthwise fold", 8,
             check_bimanual, gate=g("E2"), gate_label="E2"),
        Item("C2", "contact", "Hands", "The folding hands grasp the corners being moved", 8, check_corners,
             gate=g("E4"), gate_label="E4"),
        Item("C3", "contact", "All links", "Only the hands touch the towel; nothing else is touched", 6,
             K.check_allowed_contacts(ALLOWED), multiplier="progress"),
        Item("C4", "contact", "Hands", "Light pressure only (smoothing, not pushing hard)", 4, check_press,
             gate=g("E2"), gate_label="E2"),
        Item("C5", "contact", "Hands", "The hands let go of the folded towel", 4,
             K.check_event("E7", "Released at {t}.", "The folded towel was not released (or never folded)."),
             gate=g("E6"), gate_label="E6"),
        Item("X1", "manipulation", "Towel", "The towel is picked up", 6,
             K.check_event("E3", "Picked up at {t}.", "The towel was never lifted in a hold.")),
        Item("X2", "manipulation", "Towel", "The towel is laid flat on the table", 8, check_flat_quality),
        Item("X3", "manipulation", "Towel", "It is folded in half lengthwise", 9, check_half),
        Item("X4", "manipulation", "Towel", "It is folded in thirds into a rectangle about 1/6 of its flat size", 14,
             check_sixth),
        Item("X5", "manipulation", "Towel", "The folded towel is left on the table (never on the floor)", 4,
             check_on_table, gate=g("E6"), gate_label="E6"),
        Item("X6", "manipulation", "Towel", "The folded rectangle is neat", 4, check_neat, gate=g("E6"),
             gate_label="E6"),
    ]
    return Rubric(task="fold_towel", title="Fold a towel in half lengthwise and then in thirds", items=items,
                  events=events)


def _home_both(ctx) -> ItemResult:
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"{r.note} {l.note}")
