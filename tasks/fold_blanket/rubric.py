"""fold_blanket rubric (ADL-075, PENDING_PHYSICS): source/rubric.md implemented on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The throw's state is read from its logged vertices (extra/blanket_verts,
the planned a4_cloth hook: (T, 525, 3) world, a 21 x 25 grid, k = ix * 25 + iy), the couch from its a4_static regions,
the hands from links and contacts. "Folded in half twice" is intrinsic: in a throw folded in half twice, every point
lies on (within a few cm of) its three mirror images under the two halvings, whatever the folded stack's pose (lying,
hanging or draped); the rubric tests that for the three ways to halve twice (lengthwise then crosswise, or twice the
same way). Judgment calls are listed in source/rubric.md section 6. Chain policy: the outcomes
(shaken out, folded, footprint, draped, still folded, neat) are scored separately; manner items score whenever their
action happened.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
BLANKET, COUCH = "blanket", "couch"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): an event state held >= 0.2 s
SPREAD_HOLD_S = 0.3           # chosen: shaken out = the spread state held >= 0.3 s
CORNER_TOUCH_M = 0.06         # chosen: a hand "at a corner" = its contact on the throw within 6 cm of a corner vertex
                              # (one 6.35 cm grid cell)
SPREAD_FRAC = 0.55            # changed 2026-11-14 (was 0.70, chosen): shaken out = its area projected on the vertical plane
                              # through the two held corners >= 55 % of its flat area: derived bound, above the 50 % a throw
                              # folded in half can show at most (area conservation; fake half() 48.9 %) and the start
                              # heap's 34.7 %; the text's hold (corners >= 1 m apart, hands >= shoulder 1.385 m) reads
                              # 59-99 % (source/rubric.md section 6)
SPREAD_SUPPORT_MAX = 0.30     # changed 2026-11-14 (was 0.10, chosen): ... with <= 30 % of the vertices resting on the floor or
                              # the couch: the 1.524 m throw held at shoulder height 1.385 m has 12 % (taut edge) to 27.6 %
                              # (sagging edge, 0.9 m span) on the floor; held at waist height (1.05 m) 32 %
SUPPORT_TOL_M = 0.01          # chosen: a vertex within 1 cm of the floor / a couch top rests on it
PICK_COUCH_MAX = 0.05         # chosen: picked up = held and <= 5 % of the vertices still on the couch (a hem may trail)
STACK_R_M = 0.06              # chosen: a vertex's mirror images lie within 6 cm of it (one grid cell + 4 layers of fleece)
STACK_FRAC = 0.75             # chosen: folded in half twice = >= 75 % of the vertices stacked with their 3 images
STACK_ZERO = 0.40             # chosen: X5 0 at <= 40 % stacked at the end
FOLD_HOLD_S = 0.5             # chosen: folded held 0.5 s
FOOT_BAND = (0.15, 0.20, 0.32, 0.40)   # chosen: X3, footprint / flat area: full 20-32 % (a quarter = 25 %, + the fold
                                       # bulges), 0 at <= 15 % / >= 40 %
CORNER_FULL, CORNER_ZERO = 0.03, 0.10  # chosen: X6, corners that should meet within 3 cm full, 0 at 10 cm
PAR_FULL, PAR_ZERO = 10.0, 30.0        # chosen: X6, fold lines vs edges within 10 deg full, 0 at 30 deg
TOP_BAND_M = 0.08             # chosen: "on the arm" = vertices over the arm's top within 8 cm above it (4 layers + loft)
TOP_MIN, SIDE_MIN = 0.04, 0.10         # chosen: draped = >= 4 % of the vertices on the arm's top and >= 10 % hanging
                                       # below its top on each side
SIDE_DROP_M = 0.03            # chosen: "hanging on a side" = >= 3 cm below the arm's top, beyond its side face
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen (taskkit.cloth.settled): resting = every vertex < 2 cm/s for 0.5 s
RELEASE_S = 0.5               # chosen: no hand on the throw for 0.5 s
TIME_FULL, TIME_ZERO = 40.0, 80.0      # estimate (fold a throw 15-30 s, sources.md section 8, estimate; + shake-out and
                                       # drape) / chosen 80 s
HOME_FULL, HOME_ZERO = 0.10, 0.25      # chosen (standing: as push_in_chair's 10 cm "arm hangs again")
SHAKE_FULL, SHAKE_ZERO = 0.10, 0.03    # chosen: M8, the held corners' mid-point rises and falls >= 10 cm between the
                                       # spread and the fold (a shake), 0 at 3 cm
SHAKE_WIN_S = 5.0             # chosen: ... the window after E3 (up to the fold E4; 5 s if never folded)
FOLD_DONE_S = 3.0             # chosen: X3 / X6 judge the fold within 3 s after E4 (X3 at its flattest, X6 where the
                              # layers lie tightest; before the drape)
FLOOR_FULL, FLOOR_ZERO = 0.05, 0.25    # chosen: C3, mean fraction of the vertices on the floor while handled
BIMAN_FULL, BIMAN_ZERO = 0.30, 0.70    # chosen: C4, fraction of [E3, E4] without both hands on the throw
FLING_FULL, FLING_ZERO = 1.0, 3.0      # chosen: C5, peak vertex speed (m/s) in the 0.5 s before it rests on the arm
REL_FULL, REL_ZERO = 1.5, 5.0          # chosen: C6, s from draped to hands off
SAMPLE_S = 0.1                # chosen: the projected-area test runs every 0.1 s on frames with two corner holds
CELL_M = 0.02                 # chosen: raster cell for projected areas (a third of the 6.35 cm grid)


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        bc = objs[BLANKET]
        self.ent = bc.get("entity", BLANKET)
        self.nx, self.ny = (int(v) for v in bc["count"])
        self.W, self.L = (float(v) for v in bc["size"])
        self.area = self.W * self.L
        self.corners = np.array(bc["regions"]["corners"])
        cc = objs[COUCH]
        self.couch = cc.get("entity", COUCH)
        reg = cc["regions"]
        self.arm = np.asarray(reg["arm_near"]["box_world"], float)
        self.tops = [np.asarray(reg[k]["box_world"], float) for k in ("seat_top", "back_top")] + \
            [np.asarray(reg[k]["box_world"], float) for k in ("arm_near", "arm_far")]
        self.F = grid_faces(self.nx, self.ny)
        self.partners = {k: partner_index(self.nx, self.ny, k) for k in ("xy", "xx", "yy")}


def sc(ctx) -> Scene:
    return ctx.memo("A4.scene", lambda: Scene(ctx.C))


def grid_faces(nx: int, ny: int) -> np.ndarray:
    ix, iy = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
    a = (ix * ny + iy).ravel()
    return np.concatenate([np.stack([a, a + ny, a + ny + 1], 1), np.stack([a, a + ny + 1, a + 1], 1)])


def _halve_twice_same(n: int, i: np.ndarray) -> list[np.ndarray]:
    """The three mirror images of grid index i (0..n-1) under halving twice along the same axis (n - 1 divisible by 4):
    the first halving maps i to n-1-i; on the folded coordinate v = min(i, n-1-i) the second maps v to h-v (h = (n-1)/2),
    i.e. the material indices h-v and h+v."""
    h = (n - 1) // 2
    v = np.minimum(i, n - 1 - i)
    return [n - 1 - i, h - v, h + v]


def partner_index(nx: int, ny: int, pattern: str) -> np.ndarray:
    """(V, 3) vertex indices of each vertex's three mirror images under a halving pattern: "xy" = in half across x, then
    in half across y (or the reverse: the same four-fold set); "xx" / "yy" = twice the same way."""
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    ix, iy = ix.ravel(), iy.ravel()
    k = lambda a, b: a * ny + b                                        # noqa: E731
    if pattern == "xy":
        return np.stack([k(nx - 1 - ix, iy), k(ix, ny - 1 - iy), k(nx - 1 - ix, ny - 1 - iy)], 1)
    if pattern == "xx":
        return np.stack([k(a, iy) for a in _halve_twice_same(nx, ix)], 1)
    return np.stack([k(ix, b) for b in _halve_twice_same(ny, iy)], 1)


def verts(ctx) -> np.ndarray:
    return CL.verts(ctx, BLANKET)


def hands(side=None) -> list[str]:
    return K.hand("R").links + K.hand("L").links if side is None else K.hand(side).links


def hand_on(ctx, side=None) -> np.ndarray:
    return K.touching(ctx, hands(side), sc(ctx).ent)


def holds(ctx, side: str) -> np.ndarray:
    return CL.holds(ctx, side, sc(ctx).ent)


def couch_frac(ctx) -> np.ndarray:
    """(T,) fraction of the vertices resting on a couch top (seat, back, arms: within SUPPORT_TOL above it, from the
    vertices)."""
    def build():
        s = sc(ctx)
        V = verts(ctx)
        on = np.zeros(V.shape[:2], bool)
        for lo, hi in s.tops:
            inxy = (V[:, :, 0] >= lo[0]) & (V[:, :, 0] <= hi[0]) & (V[:, :, 1] >= lo[1]) & (V[:, :, 1] <= hi[1])
            on |= inxy & (V[:, :, 2] >= hi[2] - 0.002) & (V[:, :, 2] <= hi[2] + SUPPORT_TOL_M)
        return on.mean(1)
    return ctx.memo("A4.couch", build)


def supported_frac(ctx) -> np.ndarray:
    """(T,) fraction of the vertices resting on the floor or a couch top."""
    return ctx.memo("A4.supp", lambda: np.minimum(1.0, couch_frac(ctx) + floor_frac(ctx)))


def floor_frac(ctx) -> np.ndarray:
    return ctx.memo("A4.floor", lambda: (verts(ctx)[:, :, 2] < SUPPORT_TOL_M).mean(1))


def corner_held(ctx, side: str) -> np.ndarray:
    """(T,) index (0-3) of the corner the hand holds (a pinch or handful with a contact within 6 cm of it), -1 if none."""
    def build():
        s = sc(ctx)
        V = verts(ctx)[:, s.corners]                                  # (T, 4, 3)
        out = np.full(ctx.T, -1)
        h = holds(ctx, side)
        best = np.full(ctx.T, np.inf)
        for l in hands(side):
            if l not in ctx.ct.index:
                continue
            p = ctx.ct.point(l, s.ent)
            ok = np.isfinite(p[:, 0]) & h
            if not ok.any():
                continue
            d = np.linalg.norm(V[ok] - p[ok][:, None, :], axis=-1)    # (n, 4)
            j, dm = d.argmin(1), d.min(1)
            fr = np.flatnonzero(ok)
            better = (dm <= CORNER_TOUCH_M) & (dm < best[fr])
            out[fr[better]], best[fr[better]] = j[better], dm[better]
        return out
    return ctx.memo(("A4.corner", side), build)


def spread_mask(ctx) -> np.ndarray:
    """(T,) Shaken out = two hands each hold a different corner, the throw's area projected on the vertical
    plane through those corners >= SPREAD_FRAC (55 %) of its flat area, and <= SPREAD_SUPPORT_MAX (30 %) of its vertices
    rest on the floor / couch."""
    def build():
        s = sc(ctx)
        cR, cL = corner_held(ctx, "R"), corner_held(ctx, "L")
        cand = (cR >= 0) & (cL >= 0) & (cR != cL) & (supported_frac(ctx) <= SPREAD_SUPPORT_MAX)
        m = np.zeros(ctx.T, bool)
        st = max(1, int(round(SAMPLE_S * ctx.hz)))
        V = verts(ctx)
        fr = np.flatnonzero(cand)
        fr = fr[(fr % st) == 0]
        for f in fr:
            a, b = V[f, s.corners[cR[f]]], V[f, s.corners[cL[f]]]
            u = np.array([b[0] - a[0], b[1] - a[1], 0.0])
            if np.linalg.norm(u) < 0.2:                                   # corners together: not spread
                continue
            u /= np.linalg.norm(u)
            fp = CL.footprint(V[f], s.F, plane=(u, np.array([0, 0, 1.0])), cell=CELL_M)
            if fp["area"] >= SPREAD_FRAC * s.area:
                m[f:f + st] = True
        return m & cand
    return ctx.memo("A4.spread", build)


def stacked(ctx) -> dict:
    """Per pattern: (T,) fraction of vertices whose three mirror images all lie within STACK_R of it."""
    def build():
        s = sc(ctx)
        V = verts(ctx)
        out = {}
        for k, P in s.partners.items():
            d = np.linalg.norm(V[:, P, :] - V[:, :, None, :], axis=-1).max(-1)      # (T, V)
            out[k] = (d <= STACK_R_M).mean(1)
        return out
    return ctx.memo("A4.stacked", build)


def best_stack(ctx) -> tuple[np.ndarray, np.ndarray]:
    st = stacked(ctx)
    keys = list(st)
    A = np.stack([st[k] for k in keys], 1)
    return A.max(1), np.array(keys)[A.argmax(1)]


def arm_state(ctx) -> dict:
    """Per frame: fractions of the vertices on the near arm's top and hanging below it on each side (from vertices)."""
    def build():
        s = sc(ctx)
        lo, hi = s.arm
        V = verts(ctx)
        x, y, z = V[:, :, 0], V[:, :, 1], V[:, :, 2]
        inx = (x >= lo[0]) & (x <= hi[0])
        top = inx & (y >= lo[1]) & (y <= hi[1]) & (z >= hi[2] - 0.002) & (z <= hi[2] + TOP_BAND_M)
        below = z <= hi[2] - SIDE_DROP_M
        out_ = inx & below & (y < lo[1])
        in_ = inx & below & (y > hi[1])
        return {"top": top.mean(1), "out": out_.mean(1), "in": in_.mean(1)}
    return ctx.memo("A4.arm", build)


def draped_mask(ctx) -> np.ndarray:
    a = arm_state(ctx)
    return (a["top"] >= TOP_MIN) & (a["out"] >= SIDE_MIN) & (a["in"] >= SIDE_MIN)


def hands_off(ctx) -> np.ndarray:
    def build():
        free = ~hand_on(ctx)
        n = B.n_frames(RELEASE_S, ctx.hz)
        return np.convolve(free.astype(int), np.ones(n, int))[:ctx.T] >= n
    return ctx.memo("A4.hands_off", build)


# ---- events --------------------------------------------------------------------------------------------------------
def e2_mask(ctx):
    """Picked up: a hand holds the throw and at most PICK_COUCH_MAX of its vertices still rest on the couch."""
    return (holds(ctx, "R") | holds(ctx, "L")) & (couch_frac(ctx) <= PICK_COUCH_MAX)


def e5_mask(ctx):
    return draped_mask(ctx) & hands_off(ctx) & CL.settled(ctx, BLANKET, SETTLE_V, SETTLE_S)


def e6_mask(ctx):
    return K.home_mask(ctx, "R", HOME_FULL, 45 * DEG) & K.home_mask(ctx, "L", HOME_FULL, 45 * DEG)


EVENTS = [
    Event("E1", "A hand reaches the throw", K.ev(lambda c: hand_on(c)), "a hand link touches the throw"),
    Event("E2", "Throw picked up", K.ev(e2_mask, after="E1", hold_s=HOLD_S),
          "after E1: a hand holds it and <= 5 % of its vertices rest on the couch, 0.2 s"),
    Event("E3", "Shaken out", K.ev(spread_mask, after="E1", hold_s=SPREAD_HOLD_S),
          "after E1: the hands hold two different corners, its area projected on their vertical plane >= 55 % of the "
          "flat area, <= 30 % resting on floor / couch, held 0.3 s"),
    Event("E4", "Folded in half twice", K.ev(lambda c: best_stack(c)[0] >= STACK_FRAC, after="E2", hold_s=FOLD_HOLD_S),
          "after E2: >= 75 % of the vertices lie within 6 cm of their three mirror images under one way of halving "
          "twice, 0.5 s"),
    Event("E5", "Draped over the couch arm", K.ev(e5_mask, after="E2"),
          "after E2: vertices on the arm's top and hanging on both sides, no hand for 0.5 s, still for 0.5 s"),
    Event("E6", "Hands home", K.ev(e6_mask, after="E5"),
          "after E5: both wrists within 10 cm and 45 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def grab_frame(ctx):
    f = ctx.event("E2")
    if f is None:
        return None, None
    side = "R" if holds(ctx, "R")[f] else "L"
    h = holds(ctx, side)
    s0 = f
    while s0 > 0 and h[s0 - 1]:
        s0 -= 1
    return s0, side


def check_m6(ctx):
    g, side = grab_frame(ctx)
    if g is None:
        return ItemResult(0.0, {}, "The throw was never picked up (E2): no reach to judge.")
    return K.check_smoothness(side, (("onset", g), g), what="the reach to the throw")(ctx)


def check_m7(ctx):
    r = K.check_home("R", HOME_FULL, HOME_ZERO, 45 * DEG)(ctx)
    l = K.check_home("L", HOME_FULL, HOME_ZERO, 45 * DEG)(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"Right: {r.note} Left: {l.note}")


def check_m8(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return ItemResult(0.0, {}, "Never shaken out (E3).")
    s = sc(ctx)
    f4 = ctx.event("E4")
    lo = f3                                          # after the spread (the lift itself is not a shake), before the fold
    hi = f4 if f4 is not None and f4 > f3 else min(ctx.T, f3 + B.n_frames(SHAKE_WIN_S, ctx.hz))
    cR, cL = corner_held(ctx, "R")[f3], corner_held(ctx, "L")[f3]
    V = verts(ctx)
    mid = 0.5 * (V[lo:hi, s.corners[cR], 2] + V[lo:hi, s.corners[cL], 2])
    held = (corner_held(ctx, "R")[lo:hi] >= 0) & (corner_held(ctx, "L")[lo:hi] >= 0)
    rng = shake_amplitude(mid[held]) if held.sum() > 2 else 0.0
    return ItemResult(B.ramp(-rng, -SHAKE_FULL, -SHAKE_ZERO), {"shake_m": rng},
                      f"After the spread the held corners rose and fell back (or dipped and rose) by {rng * 100:.0f} cm "
                      f"(full credit >= {SHAKE_FULL * 100:.0f} cm, 0 at <= {SHAKE_ZERO * 100:.0f} cm: a shake; a plain "
                      "lift is not one).")


def shake_amplitude(z: np.ndarray) -> float:
    """The largest bump of a height track: max over t of min(z[t] - min(z[:t]), z[t] - min(z[t:])) (a rise AND a fall),
    or the same for a dip; a monotonic lift reads 0."""
    def bump(x):
        lo_before = np.minimum.accumulate(x)
        lo_after = np.minimum.accumulate(x[::-1])[::-1]
        return float(np.max(np.minimum(x - lo_before, x - lo_after)))
    return max(bump(z), bump(-z))


def check_c1(ctx):
    f3 = ctx.event("E3")
    if f3 is None:
        return ItemResult(0.0, {}, "Never shaken out (E3).")
    pins = [bool(CL.pinch(ctx, side, sc(ctx).ent)[f3]) for side in ("R", "L")]
    s = 0.5 + 0.25 * sum(pins)
    return ItemResult(s, {"pinch_R": pins[0], "pinch_L": pins[1]},
                      f"At the shake-out both hands held corners ({sum(pins)} of 2 by a pinch, the rest in a handful; "
                      "full credit for two pinches: \"grasp the corners\").")


def check_c3(ctx):
    sl = ctx.window("E2", "E5")
    if sl is None:
        sl = slice(ctx.event("E2"), ctx.T) if ctx.event("E2") is not None else None
    if sl is None or sl.stop <= sl.start:
        return ItemResult(0.0, {}, "Never picked up (E2).")
    fr = float(floor_frac(ctx)[sl].mean())
    return ItemResult(B.ramp(fr, FLOOR_FULL, FLOOR_ZERO), {"floor_frac": fr},
                      f"While handled, on average {fr:.0%} of the throw lay on the floor (full credit <= "
                      f"{FLOOR_FULL:.0%}, 0 at {FLOOR_ZERO:.0%}).")


def check_c4(ctx):
    sl = ctx.window("E3", "E4")
    if sl is None or sl.stop <= sl.start:
        return ItemResult(0.0, {}, "No folding phase to judge (E3 / E4 not detected).")
    both = (hand_on(ctx, "R") & hand_on(ctx, "L"))[sl]
    miss = 1.0 - float(both.mean())
    return ItemResult(B.ramp(miss, BIMAN_FULL, BIMAN_ZERO), {"one_hand_frac": miss},
                      f"Both hands were on the throw for {1 - miss:.0%} of the folding (full credit >= "
                      f"{1 - BIMAN_FULL:.0%}, 0 at {1 - BIMAN_ZERO:.0%}).")


def _drape_start(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    d = draped_mask(ctx)
    s0 = f5
    while s0 > 0 and d[s0 - 1]:
        s0 -= 1
    return s0


def check_c5(ctx):
    s0 = _drape_start(ctx)
    if s0 is None:
        return ItemResult(0.0, {}, "Never draped (E5).")
    v = CL.speed_max(ctx, BLANKET)[max(0, s0 - B.n_frames(0.5, ctx.hz)):s0 + 1]
    pk = float(v.max()) if v.size else 0.0
    return ItemResult(B.ramp(pk, FLING_FULL, FLING_ZERO), {"peak_vertex_speed": pk},
                      f"As it went over the arm its fastest vertex moved at {pk:.1f} m/s (full credit <= {FLING_FULL}, 0 "
                      f"at {FLING_ZERO}: laid over, not thrown).")


def check_c6(ctx):
    s0, f5 = _drape_start(ctx), ctx.event("E5")
    if s0 is None:
        return ItemResult(0.0, {}, "Never draped (E5).")
    ho = hands_off(ctx)
    f = B.first_true(ho, s0)
    dt = max(0.0, float(ctx.t[max(f - B.n_frames(RELEASE_S, ctx.hz) + 1, s0)] - ctx.t[s0])) if f is not None else 99.0
    return ItemResult(B.ramp(dt, REL_FULL, REL_ZERO), {"release_s": dt, "E5": f5},
                      f"The hands let go {dt:.1f} s after the throw lay over the arm (full credit <= {REL_FULL} s, 0 "
                      f"at {REL_ZERO} s).")


def check_x2(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        b, _ = best_stack(ctx)
        return ItemResult(0.0, {"best_frac": float(b.max())},
                          f"Never folded in half twice (E4): at best {b.max():.0%} of the vertices lay on their mirror "
                          f"images (needs >= {STACK_FRAC:.0%}).")
    b, k = best_stack(ctx)
    return ItemResult(1.0, {"pattern": str(k[f4]), "frac": float(b[f4])},
                      f"Folded in half twice at {ctx.fmt_t(f4)} ({'lengthwise and crosswise' if k[f4] == 'xy' else 'twice the same way'}"
                      f"; {b[f4]:.0%} of the vertices on their mirror images).")


def pca_footprint(V, F) -> float:
    c = V - V.mean(0)
    _, _, Vt = np.linalg.svd(c, full_matrices=False)
    return CL.footprint(V, F, plane=(Vt[0], Vt[1]), cell=CELL_M)["area"]


def stack_dist(ctx) -> np.ndarray:
    """(T,) mean distance of the vertices from their mirror images under the best pattern at each frame (m)."""
    def build():
        s = sc(ctx)
        V = verts(ctx)
        _, keys = best_stack(ctx)
        out = np.zeros(ctx.T)
        for k_, P in s.partners.items():
            sel = keys == k_
            if sel.any():
                out[sel] = np.linalg.norm(V[sel][:, P, :] - V[sel][:, :, None, :], axis=-1).mean((1, 2))
        return out
    return ctx.memo("A4.stackdist", build)


def fold_frame(ctx) -> int:
    """The frame in [E4, E4 + FOLD_DONE_S] (and before the drape starts) where the layers lie tightest on their mirror
    images (the finished fold)."""
    f4 = ctx.event("E4")
    hi = min(ctx.T, f4 + B.n_frames(FOLD_DONE_S, ctx.hz))
    d = np.flatnonzero(draped_mask(ctx)[f4:hi])
    if d.size:
        hi = max(f4 + 1, f4 + int(d[0]))
    return int(f4 + np.argmin(stack_dist(ctx)[f4:hi]))


def check_x3(ctx):
    """The folded stack's footprint (its area projected on its own best-fit plane) is judged at its flattest:
    the best band score over the frames sampled every 0.1 s in [E4, E4 + 3 s] on which it counts as folded (a stack
    bent over the arm or round a hand projects smaller than it is)."""
    f4 = ctx.event("E4")
    s = sc(ctx)
    hi = min(ctx.T, f4 + B.n_frames(FOLD_DONE_S, ctx.hz))
    b, _ = best_stack(ctx)
    st = max(1, int(round(SAMPLE_S * ctx.hz)))
    best, best_a = -1.0, 0.0
    V = verts(ctx)
    for f in range(f4, hi, st):
        if b[f] < STACK_FRAC:
            continue
        a = pca_footprint(V[f], s.F) / s.area
        sc_ = K.band(a, *FOOT_BAND)
        if sc_ > best or (sc_ == best and abs(a - 0.25) < abs(best_a - 0.25)):
            best, best_a = sc_, a
    return ItemResult(max(best, 0.0), {"footprint_frac": best_a},
                      f"Folded, it covers {best_a:.0%} of its flat area (full credit {FOOT_BAND[1]:.0%}-{FOOT_BAND[2]:.0%}: "
                      "about a quarter).")


def _members(nx, ny, pattern, ix, iy):
    P = partner_index(nx, ny, pattern)
    k = ix * ny + iy
    return [k] + list(P[k])


def check_x6(ctx):
    """Neat = the throw's corners meet (the material points that should coincide at the folded stack's corners,
    within 3 cm) and the fold lines run parallel to the edges they lie against (within 10 deg), where the fold is most
    complete (fold_frame)."""
    f4 = fold_frame(ctx)
    s = sc(ctx)
    V = verts(ctx)[f4]
    _, keys = best_stack(ctx)
    pat = str(keys[f4])
    nx, ny = s.nx, s.ny
    spread = 0.0
    for (ix, iy) in ((0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)):
        m = V[_members(nx, ny, pat, ix, iy)]
        spread = max(spread, float(np.linalg.norm(m[:, None] - m[None], axis=-1).max()))
    k = lambda a, b: a * ny + b                                        # noqa: E731
    hx, hy = (nx - 1) // 2, (ny - 1) // 2
    if pat == "xy":
        lines = [([k(0, j) for j in range(hy + 1)], [k(hx, j) for j in range(hy + 1)]),
                 ([k(i, 0) for i in range(hx + 1)], [k(i, hy) for i in range(hx + 1)])]
    elif pat == "xx":
        lines = [([k(0, j) for j in range(ny)], [k(c, j) for j in range(ny)]) for c in (hx // 2, hx)]
    else:
        lines = [([k(i, 0) for i in range(nx)], [k(i, c) for i in range(nx)]) for c in (hy // 2, hy)]
    ang = 0.0
    for a, b in lines:
        da, db = V[a[-1]] - V[a[0]], V[b[-1]] - V[b[0]]
        c = abs(float(da @ db)) / max(np.linalg.norm(da) * np.linalg.norm(db), 1e-9)
        ang = max(ang, float(np.degrees(np.arccos(np.clip(c, -1, 1)))))
    sc_ = 0.5 * B.ramp(spread, CORNER_FULL, CORNER_ZERO) + 0.5 * B.ramp(ang, PAR_FULL, PAR_ZERO)
    return ItemResult(sc_, {"corner_spread_m": spread, "max_angle_deg": ang, "pattern": pat},
                      f"At the fold the corners meet within {spread * 100:.1f} cm (full credit <= {CORNER_FULL * 100:.0f} "
                      f"cm, 0 at {CORNER_ZERO * 100:.0f}) and the fold lines are within {ang:.0f} deg of parallel to the "
                      f"edges (full credit <= {PAR_FULL:.0f}, 0 at {PAR_ZERO:.0f}).")


def check_x4(ctx):
    f = ctx.T - 1
    a = arm_state(ctx)
    d = bool(draped_mask(ctx)[f])
    off = bool(hands_off(ctx)[f])
    still = bool(CL.settled(ctx, BLANKET, SETTLE_V, SETTLE_S)[f])
    ok = d and off and still
    return ItemResult(float(ok), {"top": float(a["top"][f]), "out": float(a["out"][f]), "in": float(a["in"][f]),
                                  "hands_off": off, "still": still},
                      f"At the end {a['top'][f]:.0%} of the throw lies on the arm's top, {a['out'][f]:.0%} hangs outside "
                      f"and {a['in'][f]:.0%} inside (needs >= {TOP_MIN:.0%} / {SIDE_MIN:.0%} / {SIDE_MIN:.0%}); "
                      f"{'no hand on it' if off else 'a hand on it'}, {'resting' if still else 'moving'}: "
                      + ("draped over the arm." if ok else "not draped over the arm on its own."))


def check_x5(ctx):
    """AUTHORING s.14 hole 9: 'still folded at the end' counts only when the throw stays folded on its
    own: no hand on it for RELEASE_S at the last frame (held folded in the hand to the end = 0)."""
    f = ctx.T - 1
    b, k = best_stack(ctx)
    off = bool(hands_off(ctx)[f])
    sc_ = B.ramp(-float(b[f]), -STACK_FRAC, -STACK_ZERO) if off else 0.0
    return ItemResult(sc_, {"frac": float(b[f]), "pattern": str(k[f]), "hands_off": off},
                      f"At the end {b[f]:.0%} of the vertices still lie on their mirror images (full credit >= "
                      f"{STACK_FRAC:.0%}, 0 at <= {STACK_ZERO:.0%}: still folded)" +
                      (", with no hand on it." if off else "; but a hand still holds it (hands-off rule: 0)."))


# Changed 2026-11-14 (was hands -> blanket, couch only): any body link may touch the throw (a 1.27 x 1.52 m throw shaken and
# folded in the air in front of a standing person brushes the forearms, chest and thighs); the couch stays hands-only and
# the floor feet-only.
ALLOWED = {**K.ALLOWED_STANDING, "hands": [BLANKET, COUCH],
           **{g: [BLANKET] for g in ("R_arm", "L_arm", "torso", "head", "pelvis", "legs")}}


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")])),
    Item("M2", "motion", "Feet", "The person stays standing in place", 3, K.check_standing(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E6", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([], reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M5", "motion", "Body", "The person keeps their balance", 3, K.check_stance(), multiplier="progress"),
    Item("M6", "motion", "R wrist", "The reach to the throw is one smooth movement", 2, check_m6),
    Item("M7", "motion", "Hands", "Both hands return to the sides", 3, check_m7,
         gate=K.gate_event("E5", "draped"), gate_label="E5"),
    Item("M8", "motion", "Hands", "The throw is \"shaken out\" (a shake)", 2, check_m8,
         gate=K.gate_event("E3", "spread"), gate_label="E3"),
    # ---- Contact (30)
    Item("C1", "contact", "Hands", "The corners are grasped (a pinch at each corner)", 6, check_c1,
         gate=K.gate_event("E3", "spread"), gate_label="E3"),
    Item("C2", "contact", "All links", "Only the hands touch the couch and only the feet the floor (any body part may "
         "touch the throw)", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C3", "contact", "Throw", "The throw is kept off the floor while handled", 6, check_c3,
         gate=K.gate_event("E2", "picked up"), gate_label="E2"),
    Item("C4", "contact", "Hands", "Both hands fold it", 4, check_c4, gate=K.gate_event("E4", "folded"), gate_label="E4"),
    Item("C5", "contact", "Throw", "It is laid over the arm, not thrown", 4, check_c5,
         gate=K.gate_event("E5", "draped"), gate_label="E5"),
    Item("C6", "contact", "Hands", "The hands let go once it lies over the arm", 4, check_c6,
         gate=K.gate_event("E5", "draped"), gate_label="E5"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Throw", "The throw is shaken out (spread by two corners in the air)", 5,
         K.check_event("E3", "Shaken out at {t}.", "Never spread out by two corners in the air (E3).")),
    Item("X2", "manipulation", "Throw", "It is folded in half twice", 10, check_x2),
    Item("X3", "manipulation", "Throw", "Folded, it covers about a quarter of its area", 5, check_x3,
         gate=K.gate_event("E4", "folded"), gate_label="E4"),
    Item("X4", "manipulation", "Throw", "End state: it is draped over the couch arm, resting on its own", 12, check_x4,
         gate=K.gate_event("E2", "picked up"), gate_label="E2"),
    Item("X5", "manipulation", "Throw", "End state: it is still folded", 8, check_x5,
         gate=K.gate_event("E4", "folded"), gate_label="E4"),
    Item("X6", "manipulation", "Throw", "It is folded neatly (corners meet, folds parallel)", 5, check_x6,
         gate=K.gate_event("E4", "folded"), gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="fold_blanket", title="Fold a throw blanket and drape it on the couch", items=list(ITEMS),
                  events=list(EVENTS))
