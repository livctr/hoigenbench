"""hang_wet_shirt rubric (status draft since 2026-11-15): source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Shirt state from extra/shirt_verts (the real flex stand-in sheet); the
airer (a3_rack.py) from constants objects.rack (rungs in the WING frame, q_open) + the logged wing pose + extra/rack_q
(hinge angle, rad), re-checked against each other (source/rubric.md 9b). Cloth measures:
hoigenbench/taskkit/cloth.py.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

SH, RK = "shirt", "rack"
DEG = np.pi / 180
HOLD_S = 0.2                 # chosen (as tv_remote)
OPEN_TOL = 3 * DEG           # chosen: open = within 3 deg of the open stop
POSE_TOL = 5 * DEG           # chosen: the wing's logged pose agrees with the logged hinge angle
OPEN_REST_MAX, OPEN_EXTENT, OPEN_HOLD_S = 0.40, 0.50, 0.5   # chosen (as hang_hand_towel: <= 40 % lying on the
                                                         # counter, extent >= L/2, 0.5 s)
LIFT_DZ = 0.03               # chosen
EVEN_MIN = 0.70              # chosen: "evenly" = the shorter side's drop >= 70 % of the longer
FLAT_MIN = 0.70              # chosen: "flat" = extent along the rung >= 70 % of the flat width
RELEASE_S = 0.5              # chosen
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen
COUNTER_SUPPORT_N = 0.19     # chosen (v5): the counter "supports" the shirt only above ~10 % of its 0.19 kg
                             # weight (1.86 N); a hanging shirt brushing the washer front (measured 0.08 N = 4 %) still hangs
                             # on its own. The floor keeps K.OBJ_TOUCH_N (any touch).
SPAN_MARGIN, SPAN_MIN = 0.05, 0.70   # chosen (v6): "draped over the rung" = >= 70 % of the
                             # shirt's vertices lie along the rung's SPAN minus 5 cm at each end (not past the post / the free
                             # end); "flat" = the extent along the rung CLIPPED to the rung's span (v5 read the infinite line)
FRAME_SUPPORT_N = 0.19       # chosen (v6): the post / hinge bracket (rack_frame) carries the shirt when its force on
                             # the shirt is > 0.19 N (as the counter, ~10 % of the weight) AND larger than the rung's: then the
                             # shirt hangs on the post, not on the rung (measured: post 4.4 N vs rung 2.1 N)
SAMPLE_S = 0.25              # chosen
LIFT_FULL, LIFT_ZERO = 20.0, 40.0      # chosen: NET hand force on the wing while opening (standing check: ~20 N net
                                       # fore-aft without a lean; the wing's weight ~6 N)
TIME_FULL, TIME_ZERO = 25.0, 50.0      # chosen: a person needs ~12-15 s (estimate, no timed data)


class Scene:
    def __init__(self, C):
        r = C["objects"][RK]
        self.rack = r.get("entity", RK)
        self.rungs_l = [(np.asarray(g["a"], float), np.asarray(g["b"], float)) for g in r["rungs_local"]]
        self.r_rung = float(r["rung_radius"])
        self.q_open = float(r["q_open"])
        self.open_dir = np.asarray(r["open_dir"], float) if r.get("open_dir") is not None else None
        self.parts = [self.rack] + [p for p in r.get("parts", []) if isinstance(p, str)]
        s = C["objects"][SH]
        self.ent = s.get("entity", SH)
        size = s.get("rest_size") or s["size"]          # cloth_graded / fakes: rest_size; a4_cloth (the real sheet): size
        self.L = float(max(size))
        self.W = float(min(size))
        self.table = C["table"].get("entity", "table")
        self.z_T = float(C["table"]["z_top"])
        self.poly = np.asarray(C["table"]["polygon"], float)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def V(ctx):
    return CL.verts(ctx, SH)


def holds_any(ctx):
    s = sc(ctx)
    return ctx.memo("holds", lambda: CL.holds(ctx, "R", s.ent) | CL.holds(ctx, "L", s.ent))


def hands():
    return K.hand("R").links + K.hand("L").links


def _qrot(q, v):
    q = np.asarray(q, float)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)
    return R @ np.asarray(v, float)


def rungs_at(ctx, f: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The rungs' end points in the world at frame f, from the wing's logged pose."""
    s = sc(ctx)
    p, qw = K.obj_pose(ctx, RK)
    return [(p[f] + _qrot(qw[f], a), p[f] + _qrot(qw[f], b)) for a, b in s.rungs_l]


def rack_open(ctx) -> np.ndarray:
    """The logged hinge angle within 3 deg of the open stop AND the wing's logged pose horizontal (its axis
    within 5 deg of the open direction, re-check); no latch flag (the wing rests on its stop)."""
    def build():
        s = sc(ctx)
        q = K.extra(ctx, f"{RK}_q")
        if q is None:
            return np.zeros(ctx.T, bool)
        _, qw = K.obj_pose(ctx, RK)
        z_w = _qrot(qw, np.array([0.0, 0.0, 1.0]))                 # the wing's axis in the world
        z_open = np.array([np.sin(s.q_open), 0.0, np.cos(s.q_open)])   # the hinge turns z about +y (a3_rack.py)
        if s.open_dir is not None:                                  # v3: a yawed airer states its open direction
            z_open = s.open_dir
        pose_ok = z_w @ z_open >= np.cos(POSE_TOL)
        return (np.abs(q - s.q_open) <= OPEN_TOL) & pose_ok
    return ctx.memo("rack_open", build)


def drape_rows(ctx):
    """Per sampled frame: the best rung's hang_over_bar() and the extent of the shirt along that rung."""
    def build():
        s = sc(ctx)
        Vt = V(ctx)
        fr = CL.sample_frames(ctx, SAMPLE_S)
        rows = {k: np.zeros(len(fr)) for k in ("draped", "drop_ratio", "flat", "span")}
        for j, f in enumerate(fr):
            best = None
            for a, b in rungs_at(ctx, f):
                h = CL.hang_over_bar(Vt[f], a, b, s.r_rung)
                if best is None or (h["draped"], h["n_on_bar"]) > (best[0]["draped"], best[0]["n_on_bar"]):
                    best = (h, a, b)
            h, a, b = best
            Lr = float(np.linalg.norm(b - a))
            d = (b - a) / Lr
            sa = (Vt[f] - a) @ d
            sc_ = np.clip(sa, 0.0, Lr)                     # v6: extent along the rung clipped to its span
            ext = float(sc_.max() - sc_.min())
            span = float(((sa >= SPAN_MARGIN) & (sa <= Lr - SPAN_MARGIN)).mean())
            rows["span"][j] = span
            rows["draped"][j] = float(h["draped"] and span >= SPAN_MIN)
            rows["drop_ratio"][j] = h["drop_ratio"]
            rows["flat"][j] = ext / s.W
        return fr, rows
    return ctx.memo("drape", build)


def _mask(ctx, ok):
    fr, _ = drape_rows(ctx)
    m = np.zeros(ctx.T, bool)
    m[fr[ok]] = True
    return m


def draped_mask(ctx):
    """Draped over a rung while the rack stands open."""
    return ctx.memo("draped", lambda: _mask(ctx, drape_rows(ctx)[1]["draped"] > 0.5) & rack_open(ctx))


def good_drape_mask(ctx):
    def build():
        _, r = drape_rows(ctx)
        return _mask(ctx, (r["draped"] > 0.5) & (r["drop_ratio"] >= EVEN_MIN) & (r["flat"] >= FLAT_MIN))
    return ctx.memo("good", build)


def other_support(ctx):
    s = sc(ctx)
    def build():
        m = np.zeros(ctx.T, bool)
        for e, thr in ((s.table, COUNTER_SUPPORT_N), ("floor", K.OBJ_TOUCH_N)):
            if e in ctx.ct.index:
                m |= ctx.ct.c(s.ent, [e], threshold=thr)
        return m
    return ctx.memo("other", build)


def frame_support(ctx):
    """v6: the post / hinge bracket carries the shirt (> FRAME_SUPPORT_N and more than the rung)."""
    s = sc(ctx)
    def build():
        fr_ents = [p for p in s.parts if p != s.rack and p in ctx.ct.index]
        if not fr_ents:
            return np.zeros(ctx.T, bool)
        ff = ctx.ct.force(s.ent, fr_ents)
        fr_ = ctx.ct.force(s.ent, [s.rack]) if s.rack in ctx.ct.index else np.zeros(ctx.T)
        return (ff > FRAME_SUPPORT_N) & (ff > fr_)
    return ctx.memo("frame_sup", build)


def opened_mask(ctx):
    def build():
        s = sc(ctx)
        Vt = V(ctx)
        ext = Vt[:, :, 2].max(1) - Vt[:, :, 2].min(1)
        rest = CL.resting_frac(ctx, SH, s.z_T, s.poly, LIFT_DZ)
        return holds_any(ctx) & (rest <= OPEN_REST_MAX) & (ext >= OPEN_EXTENT * s.L)
    return ctx.memo("opened", build)


# ---- events --------------------------------------------------------------------------------------------------------
def e1(ctx):
    c = [x for x in (K.onset(ctx, "R", 0), K.onset(ctx, "L", 0)) if x is not None]
    return min(c) if c else None


def e2(ctx):
    s = sc(ctx)
    return B.first_held(ctx.ct.c(hands(), s.rack), ctx.hz, HOLD_S, 0)


def e3(ctx):
    """Rack open and locked, after a hand held it (the hand opens it)."""
    f2 = ctx.event("E2")
    return None if f2 is None else B.first_true(rack_open(ctx), f2)


def e4(ctx):
    return B.first_held(holds_any(ctx), ctx.hz, HOLD_S, 0)


def e6(ctx):
    """Draped over a rung (after a hold), with a hand still on the shirt or just released."""
    f4 = ctx.event("E4")
    return None if f4 is None else B.first_true(draped_mask(ctx), f4 + 1)


def e5(ctx):
    """Shaken out: held open for 0.5 s, after E4 and before E6."""
    f6 = ctx.event("E6")
    m = opened_mask(ctx) & (np.arange(ctx.T) < (f6 if f6 is not None else ctx.T))
    return B.first_held(m, ctx.hz, OPEN_HOLD_S, ctx.event("E4"))


def e7(ctx):
    """Hangs evenly and flat on its own: after E6, good drape, released 0.5 s, still, off the counter / floor, rack open."""
    s = sc(ctx)
    off = ~ctx.ct.c(hands(), s.ent)
    n = int(round(RELEASE_S * ctx.hz))
    off_h = np.convolve(off.astype(int), np.ones(n, int))[:ctx.T] >= n
    m = good_drape_mask(ctx) & off_h & CL.settled(ctx, SH, SETTLE_V, SETTLE_S) & ~other_support(ctx) & rack_open(ctx) \
        & ~frame_support(ctx)
    return B.first_true(m, B.after(ctx.event("E6")))


def e8(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E7")))


# ---- items ---------------------------------------------------------------------------------------------------------
def check_lift_force(ctx) -> ItemResult:
    """AUTHORING 14 #2: the peak NET hand force on the wing over [E2, E3] (the vector sum of the
    contact records, a squeeze nets ~0), not summed magnitudes over the episode."""
    s = sc(ctx)
    sl = ctx.window("E2", "E3")
    if sl is None:
        return ItemResult(0.0, {}, "No opening phase to judge (E2 or E3 not detected).")
    ct = ctx.ct
    idx = ct.records(hands(), s.rack)
    if len(idx) == 0:
        return ItemResult(1.0, {"peak_N": 0.0}, "No hand force on the wing recorded.")
    n_out = ct.outward_normal(idx, s.rack)
    Fv = np.stack([np.bincount(ct.frame[idx], weights=-ct.force_[idx] * n_out[:, k], minlength=ctx.T)[:ctx.T]
                   for k in range(3)], -1)
    pk = float(np.linalg.norm(Fv[sl], axis=1).max())
    return ItemResult(B.ramp(pk, LIFT_FULL, LIFT_ZERO), {"peak_N": pk},
                      f"Peak net hand force on the wing while opening: {pk:.1f} N (full credit <= {LIFT_FULL:.0f} N, "
                      f"0 at {LIFT_ZERO:.0f}).")


def check_shoulders(ctx) -> ItemResult:
    """C2: both hands hold the shirt while it is shaken out and carried to the rung (E5 .. E6)."""
    s = sc(ctx)
    f5, f6 = ctx.event("E5"), ctx.event("E6")
    a = f5 if f5 is not None else ctx.event("E4")
    if a is None or f6 is None:
        return ItemResult(0.0, {}, "The shirt was not carried to a rung.")
    both = (CL.holds(ctx, "R", s.ent) & CL.holds(ctx, "L", s.ent))[a:f6 + 1]
    ok = B.first_held(both, ctx.hz, HOLD_S, 0) is not None
    return ItemResult(float(ok), {}, "Both hands held the shirt up to drape it: " + ("yes." if ok else "no."))


def check_end(ctx) -> ItemResult:
    fr, r = drape_rows(ctx)
    s = sc(ctx)
    parts = {"draped": bool(r["draped"][-1] > 0.5), "even": bool(r["drop_ratio"][-1] >= EVEN_MIN),
             "flat": bool(r["flat"][-1] >= FLAT_MIN), "released": bool(~ctx.ct.c(hands(), s.ent)[-1]),
             "rack open": bool(rack_open(ctx)[-1]), "on the rung (not the post)": bool(~frame_support(ctx)[-1])}
    return ItemResult(sum(parts.values()) / len(parts), parts,
                      "At the end: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in parts.items()) +
                      f" (drop ratio {r['drop_ratio'][-1]:.2f}, width {r['flat'][-1]:.0%} of flat, "
                      f"{r['span'][-1]:.0%} along the rung's span).")


def _home_both(ctx) -> ItemResult:
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"{r.note} {l.note}")


ALLOWED = {**K.ALLOWED_STANDING, "R_hand": [SH, RK, "table:top"], "L_hand": [SH, RK, "table:top"],
           # AUTHORING 14 hole 11: every body link may touch the limp sheet (feet stay floor-only)
           "R_arm": [SH], "L_arm": [SH], "torso": [SH], "pelvis": [SH], "legs": [SH]}


def build_rubric() -> Rubric:
    g = K.gate_event
    ev = K.check_event
    events = [
        Event("E1", "Movement onset", e1, "a wrist moves > 5 cm/s for 0.1 s"),
        Event("E2", "Rack held", e2, "a hand on the rack >= 0.2 s"),
        Event("E3", "Rack open", e3, "after E2: hinge within 3 deg of its open stop, the wing's pose horizontal"),
        Event("E4", "Shirt held", e4, "a hold (pinch / gather) >= 0.2 s"),
        Event("E5", "Shirt shaken out", e5, "after E4, before E6: held open (<= 40 % on the counter, extent >= L/2) 0.5 s"),
        Event("E6", "Draped over a rung", e6, "after E4: on a rung, >= 20 % each side, nothing above"),
        Event("E7", "Hangs evenly and flat on its own", e7, "after E6: even (>= 0.7), flat (>= 0.7), released, still"),
        Event("E8", "Hands home", e8, "after E7"),
    ]
    order = [("E1", "<=", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<=", "E5"), ("E5", "<", "E6"),
             ("E6", "<", "E7"), ("E7", "<", "E8")]
    items = [
        Item("M1", "motion", "Body", "Phases happen in the stated order", 5, K.check_order(order)),
        Item("M2", "motion", "Body", "The person stays standing in place", 4, K.check_standing(),
             multiplier="progress"),
        Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
             K.check_time_band("E1", "E7", TIME_FULL, TIME_ZERO), gate=g("E7"), gate_label="E7"),
        Item("M4", "motion", "Body", "Physically plausible human motion", 5,
             K.check_plausibility(objects=(SH, RK)), multiplier="progress"),
        Item("M5", "motion", "R hand", "A smooth reach to the rack", 2,
             K.check_smoothness("R", (("onset", "E2"), "E2"), what="the reach to the rack"), gate=g("E2"),
             gate_label="E2"),
        Item("M6", "motion", "Hands", "Both hands are lowered to the sides", 5, _home_both, gate=g("E7"),
             gate_label="E7"),
        Item("C1", "contact", "R hand", "The rack is opened with a moderate force", 5, check_lift_force, gate=g("E2"),
             gate_label="E2"),
        Item("C2", "contact", "Hands", "Both hands hold the shirt up to shake it out and drape it", 9, check_shoulders,
             gate=g("E4"), gate_label="E4"),
        Item("C3", "contact", "All links", "Only the hands touch the shirt and the rack", 6,
             K.check_allowed_contacts(ALLOWED), multiplier="progress"),
        Item("C4", "contact", "Hands", "The hands let go; the shirt hangs on its own", 10,
             ev("E7", "Hanging alone at {t}.", "The shirt never hung evenly and flat on its own."), gate=g("E6"),
             gate_label="E6"),
        Item("X1", "manipulation", "Rack", "\"Unfold the rack and lock\" it (success: rack standing open)", 10,
             ev("E3", "Rack open and locked at {t}.", "The rack was never opened and locked by a hand.")),
        Item("X2", "manipulation", "Shirt", "\"Shake out the shirt\"", 6,
             ev("E5", "Shaken out at {t}.", "The shirt was never held up hanging open before being draped.")),
        Item("X3", "manipulation", "Shirt", "\"Drape it over a rung\"", 12,
             ev("E6", "Draped over a rung at {t}.", "The shirt was never draped over a rung.")),
        Item("X4", "manipulation", "Shirt", "\"So it hangs evenly\" and flat (success)", 10,
             ev("E7", "Even and flat at {t}.", "The shirt never hung evenly and flat over the rung.")),
        Item("X5", "manipulation", "Shirt", "End state: draped, even, flat, released, rack open", 7, check_end,
             gate=g("E6"), gate_label="E6"),
    ]
    return Rubric(task="hang_wet_shirt", title="Hang a wet shirt on a drying rack", items=items, events=events)
