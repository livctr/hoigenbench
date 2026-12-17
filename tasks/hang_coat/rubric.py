"""hang_coat rubric (ADL-074; draft since 2026-11-15): source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The coat's state is read from its logged vertices (extra/coat_verts, the
a4_cloth hook via a32_cloth: (T, 231, 3) world: a 13 x 17 grid, k = ix * 17 + iy, then the loop's inner and outer
arches of 13 vertices each, v3), the hooks from the coat_hooks fixture's constants (shank base on the rail, tip, radius),
the hands from links and contacts.
"Hung by its loop" is topological: the closed loop polygon (collar vertex, the 5 loop vertices, collar vertex, back
along the collar edge) winds round a hook's shank axis (|winding| >= 0.75 turn) and the loop sits along the shank, and the partition carries no more than a graze
(v4: a contact-force share, not a vertex count).
Judgment calls are listed in source/rubric.md section 6. Chain policy: X2 (hung by the loop at
the end) is the success criterion; the end-state items X3-X5 hang on it; manner items score whenever their action
happened.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
COAT, HOOKS, SUPPORT = "coat", "coat_hooks", "table"   # task v2: the start support is the entryway console
SUPPORT_TOPS = ("top",)       # its named region(s) the coat starts on (v1: the chair's seat_top / back_top)

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): an event state held >= 0.2 s
COLLAR_BAND_M = 0.10          # chosen: the collar band = the panel's top 10 cm (a coat collar is ~8-10 cm tall)
ON_VERTEX_M = 0.03            # chosen: a hand contact "on" a vertex region = within 3 cm of one of its vertices
                              # (the 5 cm grid: half a cell plus the finger pad)
LOOP_TOUCH_M = 0.02           # chosen: a hand "on the loop" = a contact within 2 cm of a loop vertex
WIND_MIN = 0.75               # chosen: the loop polygon winds >= 0.75 turn round the shank axis (a loop round the
                              # shank reads 1; a loop beside or over the hook ~0-0.5)
AXIAL_MARGIN_M = 0.02         # chosen: the loop's centroid lies between the rail and the hook's tip (+-2 cm)
FLOOR_Z_M = 0.01              # chosen: a vertex below 1 cm rests on the floor
SUPPORT_TOL_M = 0.004         # chosen: a vertex within 4 mm of the start support's top region rests on it (the
                              # 1.5 mm cloth radius + contact slack; v1 CHAIR_TOL_M, same value)
SETTLE_V, SETTLE_S = 0.05, 0.5         # chosen: "still" = every vertex < 5 cm/s for 0.5 s (a limp coat sways after the
                                       # release: 0.08-0.18 m/s 2-4 s after resting on the chair, 4.0.1 standalone)
REST_MG_FRAC = 0.25           # v4: the coat "rests on the support" (E4 / E5 / X5) when the
REST_SHARE = 0.15             # chosen (v4): support carries >= 0.25 m g OR > 15 % of support + hook load (0.2 s mean). Measured:
                              # hung (grazing the partition's far top edge) 0-1.4 N, share < 0.11; resting 12.5-14.8 N,
                              # share 0.77-1.0 (w1_s3: 3-4 vertices carry the whole coat, so NOT a vertex count)
RELEASE_S = 0.5               # chosen: hands off = no hand on the coat for 0.5 s
TIME_FULL, TIME_ZERO = 10.0, 20.0      # estimate (hang a coat 3-6 s, sources.md section 8, estimate; + the return) /
                                       # chosen 20 s
HOME_FULL, HOME_ZERO = 0.10, 0.25      # chosen (standing: as push_in_chair's 10 cm "arm hangs again"): end distance
DRAG_FULL, DRAG_ZERO = 0.02, 0.20      # chosen: C4, fraction of the carry with coat vertices on the floor
REL_FULL, REL_ZERO = 1.5, 5.0          # chosen: C5, s from the loop on the hook to both hands off
HOLD_FULL, HOLD_ZERO = 0.10, 0.50      # chosen: C6, miss fraction of the carry not held at the collar / loop
OPEN_FULL, OPEN_ZERO = 0.75, 0.40      # chosen: X4, the coat's vertical extent / its length (hangs open, not bunched)


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        cc = objs[COAT]
        self.coat = cc.get("entity", COAT)
        self.nx, self.ny = (int(v) for v in cc["count"])
        self.L = float(cc["size"][1])
        self.mass = float(cc.get("mass", 1.05))
        dy = self.L / (self.ny - 1)
        n_band = int(round(COLLAR_BAND_M / dy))
        self.collar_band = np.array([ix * self.ny + iy for ix in range(self.nx) for iy in range(self.ny - 1 - n_band, self.ny)])
        loop = list(cc["regions"]["loop"])
        i0, i1 = self.nx // 2 - 1, self.nx // 2 + 1                   # the loop's ends on the collar edge (a4_flex)
        self.loop = np.array(loop)
        self.loop_poly = np.array([i0 * self.ny + self.ny - 1] + loop + [i1 * self.ny + self.ny - 1])
        self.grid = np.arange(self.nx * self.ny)
        self.hooks = [{k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in h.items()}
                      for h in objs[HOOKS]["hooks"]]
        self.hooks_ent = objs[HOOKS].get("entity", HOOKS)
        ch = objs[SUPPORT]
        self.support = ch.get("entity", SUPPORT)
        self.support_tops = [np.asarray(ch["regions"][k]["box_world"], float) for k in SUPPORT_TOPS]


def sc(ctx) -> Scene:
    return ctx.memo("A4.scene", lambda: Scene(ctx.C))


def verts(ctx) -> np.ndarray:
    return CL.verts(ctx, COAT)


def hands(side=None) -> list[str]:
    return K.hand("R").links + K.hand("L").links if side is None else K.hand(side).links


def hand_on_coat(ctx, side=None) -> np.ndarray:
    return K.touching(ctx, hands(side), sc(ctx).coat)


def holds(ctx, side=None) -> np.ndarray:
    def build():
        e = sc(ctx).coat
        return CL.holds(ctx, "R", e) | CL.holds(ctx, "L", e) if side is None else CL.holds(ctx, side, e)
    return ctx.memo(("A4.holds", side), build)


def contact_near(ctx, side: str, idx: np.ndarray, radius: float) -> np.ndarray:
    """(T,) some link of hand `side` touches the coat with its contact point within `radius` of one of the vertices idx."""
    def build():
        V = verts(ctx)[:, idx]
        m = np.zeros(ctx.T, bool)
        for l in hands(side):
            if l not in ctx.ct.index:
                continue
            p = ctx.ct.point(l, sc(ctx).coat)
            ok = np.isfinite(p[:, 0])
            if not ok.any():
                continue
            d = np.linalg.norm(V[ok] - p[ok][:, None, :], axis=-1).min(1)
            m[np.flatnonzero(ok)[d <= radius]] = True
        return m
    return ctx.memo(("A4.near", side, tuple(idx[:3]), len(idx), radius), build)


def on_support(ctx) -> np.ndarray:
    """(T,) the coat rests on its start support (v2: the console table): a vertex lies in the support's named top
    region(s) +-SUPPORT_TOL: from the vertices, not contacts."""
    def build():
        V = verts(ctx)
        m = np.zeros(ctx.T, bool)
        for lo, hi in sc(ctx).support_tops:
            ins = np.all((V >= lo - SUPPORT_TOL_M) & (V <= hi + SUPPORT_TOL_M), axis=-1)
            m |= ins.any(1)
        return m
    return ctx.memo("A4.on_support", build)


def rests_on_support(ctx) -> np.ndarray:
    """(T,) v4: the support carries the coat (a FORCE share, not a vertex count): coat <-> support contact
    force >= REST_MG_FRAC m g, or > REST_SHARE of coat <-> support + coat <-> hooks force, each a HOLD_S centred mean.
    Used by E4 / E5 / X5 (a hung coat may graze the partition's far top edge); E2 stays geometric (on_support)."""
    def build():
        s = sc(ctx)
        n = max(1, B.n_frames(HOLD_S, ctx.hz))
        k = np.ones(n) / n
        def f(b):
            return np.convolve(ctx.ct.force(s.coat, b), k, mode="same") if s.coat in ctx.ct.index else np.zeros(ctx.T)
        sup, hk = f(s.support), f(s.hooks_ent)
        share = np.divide(sup, sup + hk, out=np.zeros(ctx.T), where=(sup + hk) > 1e-9)
        return (sup >= REST_MG_FRAC * s.mass * 9.81) | ((share > REST_SHARE) & (sup > 0.05))
    return ctx.memo("A4.rests_on_support", build)


def on_floor(ctx) -> np.ndarray:
    def build():
        names = set(ctx.log.meta["entity_names"])
        v = verts(ctx)[:, :, 2].min(1) < FLOOR_Z_M
        return v | (K.touching(ctx, sc(ctx).coat, "floor", threshold=K.OBJ_TOUCH_N) if "floor" in names else False)
    return ctx.memo("A4.on_floor", build)


def winding(ctx) -> dict:
    """Per hook: (T,) winding (turns) of the closed loop polygon round the shank axis, and (T,) whether the polygon's
    centroid lies along the shank (between the rail and the tip, +-AXIAL_MARGIN)."""
    def build():
        s = sc(ctx)
        P = verts(ctx)[:, s.loop_poly]                                  # (T, m, 3)
        Pc = np.concatenate([P, P[:, :1]], 1)
        out = {}
        for h in s.hooks:
            a = h["tip"] - h["base"]
            Lh = float(np.linalg.norm(a))
            a = a / Lh
            e1 = np.cross(a, [0, 0, 1.0])
            e1 = e1 / np.linalg.norm(e1) if np.linalg.norm(e1) > 1e-9 else np.array([1.0, 0, 0])
            e2 = np.cross(a, e1)
            rel = Pc - h["base"]
            ang = np.arctan2(rel @ e2, rel @ e1)
            dang = np.diff(ang, axis=1)
            dang = (dang + np.pi) % (2 * np.pi) - np.pi
            w = dang.sum(1) / (2 * np.pi)
            ax = (P.mean(1) - h["base"]) @ a
            along = (ax >= -AXIAL_MARGIN_M) & (ax <= Lh + AXIAL_MARGIN_M)
            # load on the loop: the loop carries the coat: its arch rises above the shank and both of its ends on the collar
            # edge hang below it (a collar laid over the hook with the loop dangling under it is linked too, but hangs
            # by the collar)
            zc = h["base"][2]
            carry = (P[:, 1:-1, 2].max(1) > zc) & (P[:, 0, 2] < zc) & (P[:, -1, 2] < zc)
            out[h["name"]] = (w, along & carry)
        return out
    return ctx.memo("A4.winding", build)


def hooked(ctx) -> np.ndarray:
    def build():
        m = np.zeros(ctx.T, bool)
        for w, along in winding(ctx).values():
            m |= (np.abs(w) >= WIND_MIN) & along
        return m
    return ctx.memo("A4.hooked", build)


def which_hook(ctx, f: int):
    for name, (w, along) in winding(ctx).items():
        if abs(w[f]) >= WIND_MIN and along[f]:
            return name, float(w[f])
    best = max(winding(ctx).items(), key=lambda kv: abs(kv[1][0][f]))
    return None, float(best[1][0][f])


def hands_off(ctx) -> np.ndarray:
    def build():
        free = ~hand_on_coat(ctx)
        n = B.n_frames(RELEASE_S, ctx.hz)
        c = np.convolve(free.astype(int), np.ones(n, int))[:ctx.T]
        return c >= n
    return ctx.memo("A4.hands_off", build)


# ---- events --------------------------------------------------------------------------------------------------------
def e2_mask(ctx):
    """Picked up: a hand holds the coat (pinch or handful) and the hands carry it: the start support carries less than
    REST_MG_FRAC m g (a HOLD_S centred mean; v5: a coat carried over the partition may drag its hem
    on the top, as E4 / E5's v4 graze; v1-v4: no vertex on the support) and it is off the floor."""
    return holds(ctx) & ~support_carries(ctx) & ~on_floor(ctx)


def support_carries(ctx) -> np.ndarray:
    """(T,) v5: coat <-> start support force (HOLD_S centred mean) >= REST_MG_FRAC m g (no share rule: while the
    hands carry the coat the hooks carry nothing)."""
    def build():
        s = sc(ctx)
        n = max(1, B.n_frames(HOLD_S, ctx.hz))
        sup = np.convolve(ctx.ct.force(s.coat, s.support), np.ones(n) / n, mode="same") if s.coat in ctx.ct.index else np.zeros(ctx.T)
        return sup >= REST_MG_FRAC * s.mass * 9.81
    return ctx.memo("A4.support_carries", build)


def e3_mask(ctx):
    """Loop found: a hand contact near one of the loop's MIDDLE vertices (the arch, not its ends, which sit
    on the collar edge where the pick-up pinch is)."""
    s = sc(ctx)
    mid = s.loop[1:-1] if len(s.loop) > 2 else s.loop
    return contact_near(ctx, "R", mid, LOOP_TOUCH_M) | contact_near(ctx, "L", mid, LOOP_TOUCH_M)


def e4_mask(ctx):
    return hooked(ctx) & ~rests_on_support(ctx) & ~on_floor(ctx)      # v4: force share, not vertices


def e5_mask(ctx):
    return e4_mask(ctx) & hands_off(ctx) & CL.settled(ctx, COAT, SETTLE_V, SETTLE_S)


def e6_mask(ctx):
    return K.home_mask(ctx, "R", HOME_FULL, 45 * DEG) & K.home_mask(ctx, "L", HOME_FULL, 45 * DEG)


EVENTS = [
    Event("E1", "A hand reaches the coat", K.ev(lambda c: hand_on_coat(c)), "a hand link touches the coat (> 0.5 N)"),
    Event("E2", "Coat picked up", K.ev(e2_mask, after="E1", hold_s=HOLD_S),
          "a hand holds the coat (pinch or handful, opposed) and it touches neither its starting support nor the floor, 0.2 s"),
    Event("E3", "Loop found", K.ev(e3_mask, after="E2"),
          "after E2: a hand contact within 2 cm of a loop vertex"),
    Event("E4", "Coat on a hook by its loop", K.ev(e4_mask, after="E2", hold_s=HOLD_S),
          "after E2: the loop polygon winds >= 0.75 turn round a hook's shank axis, its centroid along the shank, its arch "
          "above the shank and its two collar ends below; the partition carries < 25 % of m g and < 15 % of the "
          "partition + hook load (a graze at most); off the floor; 0.2 s"),
    Event("E5", "Coat hangs on its own", K.ev(e5_mask, after="E4"),
          "after E4: still hooked, no hand on the coat for 0.5 s, every vertex < 5 cm/s for 0.5 s"),
    Event("E6", "Hands home", K.ev(e6_mask, after="E5"),
          "after E5: both wrists within 10 cm and 45 deg of t = 0, stationary"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def person_end(ctx) -> int | None:
    """M3's end (source/rubric.md section 8): the first frame from the let-go (the start of the hands-free run that E5 confirms)
    at which E6's home test holds, so the coat's settle after the release (~5 s in the cloth screen's hk1 rig) is not the person's
    time. None when E5 or E6 is missing; never later than E6."""
    f5, f6 = ctx.event("E5"), ctx.event("E6")
    if f5 is None or f6 is None:
        return None
    free = ~hand_on_coat(ctx)
    L = f5
    while L > 0 and free[L - 1]:
        L -= 1
    idx = np.flatnonzero(e6_mask(ctx)[L:f6 + 1])
    return L + int(idx[0]) if len(idx) else f6


def check_time(ctx):
    fe = person_end(ctx)
    fs = K.onset(ctx, "R", 0, ctx.event("E2"))
    if fe is None or fs is None:
        return ItemResult(0.0, {"start": fs, "end": fe},
                          f"Not timed: {'E5 / E6 (hung, hands home) not detected' if fe is None else 'no onset detected'}.")
    dur = float(ctx.t[fe] - ctx.t[fs])
    return ItemResult(B.ramp(dur, TIME_FULL, TIME_ZERO), {"duration_s": dur, "start_t": float(ctx.t[fs])},
                      f"The whole action took {dur:.1f} s (from {ctx.t[fs]:.2f} s to the hands home after the let-go at "
                      f"{ctx.t[fe]:.2f} s; the coat's settle is not counted; full credit <= {TIME_FULL:.0f} s, 0 at "
                      f"{TIME_ZERO:.0f} s).")


def lift_side(ctx) -> str | None:
    f = ctx.event("E2")
    if f is None:
        return None
    return "R" if holds(ctx, "R")[f] else "L"


def reach_end(ctx) -> int | None:
    """The frame the lifting hand first closed on the coat (the start of its holding run leading into E2)."""
    f, side = ctx.event("E2"), lift_side(ctx)
    if f is None:
        return None
    h = holds(ctx, side)
    s0 = f
    while s0 > 0 and h[s0 - 1]:
        s0 -= 1
    return s0


def check_m5(ctx):
    g = reach_end(ctx)
    if g is None:
        return ItemResult(0.0, {}, "The coat was never picked up (E2): no reach to judge.")
    return K.check_smoothness(lift_side(ctx), (("onset", g), g), what="the reach to the collar")(ctx)


def check_m6(ctx):
    g, side = reach_end(ctx), lift_side(ctx)
    if g is None:
        return ItemResult(0.0, {}, "The coat was never picked up (E2): no reach to judge.")
    fs = K.onset(ctx, side, 0, g)
    if fs is None or g <= fs:
        return ItemResult(0.0, {}, "No reach to the coat detected (no movement onset before the grasp).")
    rho = S.straightness(K.link_pose(ctx, K.hand(side).palm)[0][fs:g + 1])
    return ItemResult(B.ramp(rho, K.PATH_FULL, K.PATH_ZERO), {"rho": rho},
                      f"The reach to the collar: path / straight line = {rho:.2f} (full credit <= {K.PATH_FULL}, 0 at "
                      f"{K.PATH_ZERO}).")


def check_m7(ctx):
    r = K.check_home("R", HOME_FULL, HOME_ZERO, 45 * DEG)(ctx)
    l = K.check_home("L", HOME_FULL, HOME_ZERO, 45 * DEG)(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"Right: {r.note} Left: {l.note}")


def check_c1(ctx):
    """Pick-up grip: "pick up the coat by the collar": at the pick-up (the hand's first closure up to E2) the holding hand's
    contacts lie on the collar band; a pinch there = 1, a handful of the collar = 0.5, held elsewhere = 0."""
    f, side, g = ctx.event("E2"), lift_side(ctx), reach_end(ctx)
    if f is None:
        return ItemResult(0.0, {}, "The coat was never picked up (E2).")
    s = sc(ctx)
    sl = slice(g, f + 1)
    on = contact_near(ctx, side, s.collar_band, ON_VERTEX_M)[sl]
    pin = CL.pinch(ctx, side, s.coat)[sl]
    frac_on = float(on.mean())
    if frac_on >= 0.5 and float((pin & on).mean()) >= 0.5:
        return ItemResult(1.0, {"grip": "collar pinch"}, "The coat was picked up with a pinch on its collar band "
                          f"({'right' if side == 'R' else 'left'} thumb and finger).")
    if frac_on >= 0.5:
        return ItemResult(0.5, {"grip": "collar handful"}, "The coat was picked up by a handful of the collar (not a "
                          "pinch): half credit.")
    return ItemResult(0.0, {"grip": "elsewhere", "collar_frac": frac_on},
                      "The coat was picked up by another part of it (not the collar band).")


def check_c4(ctx):
    sl = ctx.window("E2", "E4")
    if sl is None:
        return ItemResult(0.0, {}, "No carry to judge (E2 not detected).")
    fr = float(on_floor(ctx)[sl].mean()) if sl.stop > sl.start else 0.0
    return ItemResult(B.ramp(fr, DRAG_FULL, DRAG_ZERO), {"floor_frac": fr},
                      f"The coat touched the floor on {fr:.0%} of the carry (full credit <= {DRAG_FULL:.0%}, 0 at "
                      f"{DRAG_ZERO:.0%}: carried, not dragged).")


def check_c5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "The loop never went on a hook (E4).")
    ho = hands_off(ctx)
    n = B.n_frames(RELEASE_S, ctx.hz)
    f = B.first_true(ho, f4)
    if f is None:
        return ItemResult(0.0, {}, "The hands never let go of the coat after hooking it.")
    dt = max(0.0, float(ctx.t[max(f - n + 1, f4)] - ctx.t[f4]))
    return ItemResult(B.ramp(dt, REL_FULL, REL_ZERO), {"release_s": dt},
                      f"Both hands let go {dt:.1f} s after the loop went on the hook (full credit <= {REL_FULL} s, 0 at "
                      f"{REL_ZERO} s).")


def check_c6(ctx):
    sl = ctx.window("E2", "E4")
    if sl is None or sl.stop <= sl.start:
        return ItemResult(0.0, {}, "No carry to judge (E2 / E4 not detected).")
    s = sc(ctx)
    idx = np.concatenate([s.collar_band, s.loop])
    m = (contact_near(ctx, "R", idx, ON_VERTEX_M) & holds(ctx, "R")) | \
        (contact_near(ctx, "L", idx, ON_VERTEX_M) & holds(ctx, "L"))
    miss = 1.0 - float(m[sl].mean())
    return ItemResult(B.ramp(miss, HOLD_FULL, HOLD_ZERO), {"miss": miss},
                      f"From the pick-up to the hook the coat was held at its collar or loop on {1 - miss:.0%} of the "
                      f"frames (full credit >= {1 - HOLD_FULL:.0%}, 0 at {1 - HOLD_ZERO:.0%}).")


def check_x2(ctx):
    """Hands off at the end: 'hanging from a hook by its loop' = it hangs on its own: hooked by the loop at the last
    frame AND no hand on the coat there (both hands still pinching the coat over the hook earned X2 / X4 / X5 before)."""
    f = ctx.T - 1
    name, w = which_hook(ctx, f)
    off = bool(hands_off(ctx)[f])
    ok = name is not None and off
    if name is not None and not off:
        return ItemResult(0.0, {"hook": name, "winding": w, "hands_off": False},
                          f"At the end the loop is over {name} but a hand still holds the coat: not hanging on its own.")
    return ItemResult(float(ok), {"hook": name, "winding": w, "hands_off": off},
                      (f"At the end the coat hangs on its own from {name} by its loop (the loop winds {abs(w):.2f} turn "
                       "round the shank)." if ok else
                       f"At the end the coat is not hanging from a hook by its loop (best winding {abs(w):.2f} turn; "
                       f"needs >= {WIND_MIN} with the loop along the shank)."))


def check_x3(ctx):
    f = ctx.T - 1
    off = bool(hands_off(ctx)[f])
    still = bool(CL.settled(ctx, COAT, SETTLE_V, SETTLE_S)[f])
    return ItemResult(0.5 * off + 0.5 * still, {"hands_off": off, "still": still},
                      f"At the end {'no hand is on the coat' if off else 'a hand is still on the coat'} and it "
                      f"{'hangs still' if still else 'is still moving'} (every vertex < {SETTLE_V * 100:.0f} cm/s).")


def check_x4(ctx):
    f = ctx.T - 1
    V = verts(ctx)[f, sc(ctx).grid]
    ext = float(V[:, 2].max() - V[:, 2].min()) / sc(ctx).L
    return ItemResult(B.ramp(-ext, -OPEN_FULL, -OPEN_ZERO), {"vertical_extent_ratio": ext},
                      f"The coat hangs over {ext:.0%} of its length vertically (full credit >= {OPEN_FULL:.0%}, 0 at "
                      f"<= {OPEN_ZERO:.0%}: hanging open, not bunched on the hook).")


def check_x5(ctx):
    f = ctx.T - 1
    ch, fl = bool(rests_on_support(ctx)[f]), bool(on_floor(ctx)[f])     # v4: the same predicate as E4 / E5
    ok = not ch and not fl
    return ItemResult(float(ok), {"on_table": ch, "on_floor": fl, "graze": bool(on_support(ctx)[f])},
                      "At the end the hook holds the coat: at most a graze (< 25 % of its weight, < 15 % of the load) on "
                      "the partition's top, nothing on the floor." if ok
                      else f"At the end the coat still rests on the {'partition' if ch else 'floor'}.")


ALLOWED = {**K.ALLOWED_STANDING, "hands": [COAT, SUPPORT, HOOKS],
           # AUTHORING 14 hole 11: every body link may touch the limp coat (feet stay floor-only)
           "R_arm": [COAT], "L_arm": [COAT], "torso": [COAT], "pelvis": [COAT], "legs": [COAT]}
GATE_X2 = K.gate_all(K.gate_event("E2", "coat picked up"), K.gate_item("X2", what="hung by its loop"))


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")])),
    Item("M2", "motion", "Feet", "The person stays standing in place", 3, K.check_standing(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([], reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M5", "motion", "R wrist", "The reach to the collar is one smooth movement", 2, check_m5),
    Item("M6", "motion", "R wrist", "The hand reaches to the collar directly", 2, check_m6),
    Item("M7", "motion", "Hands", "Both hands return to the sides", 3, check_m7,
         gate=K.gate_event("E5", "coat hanging alone"), gate_label="E5"),
    Item("M8", "motion", "Body", "The person keeps their balance", 3, K.check_stance(), multiplier="progress"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The coat is picked up \"by the collar\" (a pinch on the collar band)", 8, check_c1,
         gate=K.gate_event("E2", "coat picked up"), gate_label="E2"),
    Item("C2", "contact", "Hands", "A hand \"finds the hanging loop\"", 6,
         K.check_event("E3", "A hand took the loop at {t}.", "No hand ever touched the loop (E3).")),
    Item("C3", "contact", "All links", "Only the hands touch the coat, table and hooks; nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Coat", "The coat is carried, not dragged on the floor", 4, check_c4,
         gate=K.gate_event("E2", "coat picked up"), gate_label="E2"),
    Item("C5", "contact", "Hands", "The hands let go once the loop is on the hook", 3, check_c5,
         gate=K.gate_event("E4", "coat hooked"), gate_label="E4"),
    Item("C6", "contact", "Hands", "The coat is held by its collar or loop from the table to the hook", 3, check_c6,
         gate=K.gate_event("E2", "coat picked up"), gate_label="E2"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Coat", "The coat is picked up off the table", 6,
         K.check_event("E2", "Coat picked up at {t}.", "The coat was never picked up off the table (E2).")),
    Item("X2", "manipulation", "Coat", "End state: the coat hangs from a hook by its loop", 20, check_x2,
         gate=K.gate_event("E2", "coat picked up"), gate_label="E2"),
    Item("X3", "manipulation", "Coat", "End state: it hangs on its own (hands off, still)", 8, check_x3,
         gate=GATE_X2, gate_label="E2+X2"),
    Item("X4", "manipulation", "Coat", "End state: it hangs open, not bunched on the hook", 6, check_x4,
         gate=GATE_X2, gate_label="E2+X2"),
    Item("X5", "manipulation", "Coat", "End state: nothing but the hook holds it (off the table and floor)", 5, check_x5,
         gate=GATE_X2, gate_label="E2+X2"),
]


def build_rubric() -> Rubric:
    return Rubric(task="hang_coat", title="Hang a coat on a wall hook", items=list(ITEMS), events=list(EVENTS))
