"""hang_hand_towel rubric (draft; status pending_physics): source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. Towel state from extra/towel_verts;
v2 (12-08): the ring became a fixed side-wall swing-arm towel BAR; "over the bar" from the bar's
constants (axis a -> b, radius) instead of the ring frame; the ring swing item C4 is gone (its 5 points moved to X2).
Cloth measures: hoigenbench/taskkit/cloth.py. Judgment calls: source/rubric.md section 6.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
TOWEL, BAR = "towel", "bar"
OVER_DZ = 0.04               # chosen (v2): an "over the bar" crossing lies at most 4 cm above the bar's top

HOLD_S = 0.2                 # chosen (as tv_remote)
OPEN_REST_MAX = 0.40         # chosen: shaken out = at most 40 % of the towel lying on the table (rubric.md section 9: a towel
                             # held by a short end hangs in front of the table edge, below its top, not on it) ...
OPEN_EXTENT = 0.50           # chosen: ... and a vertical extent >= 50 % of the towel's length, while held
LIFT_DZ = 0.03               # chosen
OPEN_HOLD_S = 0.5            # chosen: it hangs open for >= 0.5 s (a moment held up, not a transient while threading)
SIDE_MIN = 0.20              # chosen: threaded = >= 20 % of the towel's MASS on each side of the ring plane (rubric.md
                             # section 10: the built mesh has light refine-zone vertices; uniform meshes score as before)
OUT_MARGIN = 0.02            # chosen: a crossing beyond r + 2 cm is "outside the ring" if it is also at or above the
                             # ring's lowest point (rubric.md section 10: the two hanging halves cross the plane below it)
PULL_MIN_M = 0.02            # chosen: a pull shortens the end difference by >= 2 cm
EVEN_M = 0.10                # chosen: "roughly even" = lowest points of the two ends within 10 cm (13 % of 76 cm)
SETTLE_V, SETTLE_S = 0.02, 0.5         # chosen: still = every vertex < 2 cm/s for 0.5 s
RELEASE_S = 0.5              # chosen: no hand on the towel for 0.5 s
END_HANG_S = 2.0             # chosen: at the end the towel has hung alone >= 2 s
TIME_FULL, TIME_ZERO = 20.0, 40.0      # chosen: a person needs ~10 s (estimate, no timed data)
SAMPLE_S = 0.25              # chosen: threading measures every 0.25 s


class Scene:
    def __init__(self, C):
        self.z_T = float(C["table"]["z_top"])
        self.poly = np.asarray(C["table"]["polygon"], float)
        self.table = C["table"].get("entity", "table")
        t = C["objects"][TOWEL]
        self.ent = t.get("entity", TOWEL)
        self.L = float(max(t.get("rest_size") or t["size"]))      # the built c7b towel: size
        vm = t.get("vertex_mass")                                 # the built mesh (mass fractions); None: uniform
        self.vm = None if vm is None else np.asarray(vm, float) / float(np.sum(vm))
        r = C["objects"][BAR]
        self.bar_ent = r.get("entity", BAR)
        rg = t.get("regions") or {}                               # the two short hems = the towel's "ends"
        self.hems = (np.asarray(rg["edge_y0"], int), np.asarray(rg["edge_y1"], int)) if "edge_y0" in rg else None
        self.a, self.b = np.asarray(r["bar"]["a"], float), np.asarray(r["bar"]["b"], float)
        self.r = float(r["bar"]["radius"])
        self.wall = r.get("wall_entity", "wall")


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def V(ctx):
    return CL.verts(ctx, TOWEL)


def holds_any(ctx):
    s = sc(ctx)
    return ctx.memo("holds_any", lambda: CL.holds(ctx, "R", s.ent) | CL.holds(ctx, "L", s.ent))




def bar_cross(Vf, E, a, b, r, w=None, hems=None) -> dict:
    """Over-the-bar measures of one frame (v2; the old ring_cross with a strip instead of a disc): mesh edges E
    crossing the vertical plane through the bar's axis a -> b; "inside" = on the bar (along its length, between its
    bottom and OVER_DZ above its top); "outside" = at or above the bar's bottom but beyond its ends by > OUT_MARGIN or
    more than OVER_DZ above its top (held over it, not resting on it). Crossings below the bar (the two hanging halves
    against each other) count neither way. Side fractions and drop_diff as ring_cross."""
    L = float(np.linalg.norm(b - a)); u = (b - a) / L
    n = np.cross(u, [0.0, 0.0, 1.0]); n = n / np.linalg.norm(n)
    sd = (Vf - a) @ n
    s0, s1 = sd[E[:, 0]], sd[E[:, 1]]
    cr = (s0 >= 0) != (s1 >= 0)
    t = s0[cr] / (s0[cr] - s1[cr])
    p = Vf[E[cr, 0]] + t[:, None] * (Vf[E[cr, 1]] - Vf[E[cr, 0]])
    al, zr = (p - a) @ u, p[:, 2] - a[2]
    on = (al >= 0) & (al <= L) & (zr >= -r) & (zr <= r + OVER_DZ)
    off = (zr >= -r) & ((al < -OUT_MARGIN) | (al > L + OUT_MARGIN) | (zr > r + OVER_DZ))
    front, back = sd < 0, sd > 0
    w = np.full(len(Vf), 1.0 / len(Vf)) if w is None else w
    z = Vf[:, 2] - a[2]
    if hems is not None:
        df, db = float(-z[hems[0]].min()), float(-z[hems[1]].min())
    else:
        df = float(-z[front].min()) if front.any() else 0.0
        db = float(-z[back].min()) if back.any() else 0.0
    return {"inside": int(on.sum()), "outside": int(off.sum()),
            "front": float(w[front].sum()), "back": float(w[back].sum()), "drop_diff": abs(df - db)}


def ring_cross(Vf, E, c, n, r_in, r_out, w=None, hems=None) -> dict:      # v1 (ring), kept for reference; unused
    """Threading measures of one frame (cloth.through_ring's, with the rubric.md section 10 changes): mesh edges E crossing the
    ring plane (centre c, unit normal n) inside r_in; "outside" = beyond r_in + OUT_MARGIN AND at or above the ring's
    lowest point (a towel hanging through the ring has its two halves against each other below the ring, on both sides
    of the plane: those crossings are not beside or over the ring); side fractions by vertex mass w (None: uniform);
    drop_diff = the height difference of the lowest points of the towel's two ENDS (its short hems; rubric.md section 10:
    the plane's two sides are not the two ends once the halves cross it below the ring; without hem regions: the
    lowest point on each side of the plane, as before)."""
    n = n / np.linalg.norm(n)
    sd = (Vf - c) @ n
    s0, s1 = sd[E[:, 0]], sd[E[:, 1]]
    cr = (s0 >= 0) != (s1 >= 0)
    t = s0[cr] / (s0[cr] - s1[cr])
    p = Vf[E[cr, 0]] + t[:, None] * (Vf[E[cr, 1]] - Vf[E[cr, 0]])
    rad = np.linalg.norm((p - c) - ((p - c) @ n)[:, None] * n, axis=-1)
    z_low = c[2] - r_out * np.sqrt(max(1.0 - n[2] ** 2, 0.0))        # the (swung) ring's lowest point
    front, back = sd > 0, sd < 0
    w = np.full(len(Vf), 1.0 / len(Vf)) if w is None else w
    z = Vf[:, 2] - c[2]
    if hems is not None:
        df, db = float(-z[hems[0]].min()), float(-z[hems[1]].min())
    else:
        df = float(-z[front].min()) if front.any() else 0.0
        db = float(-z[back].min()) if back.any() else 0.0
    return {"inside": int((rad <= r_in).sum()), "outside": int(((rad > r_in + OUT_MARGIN) & (p[:, 2] >= z_low)).sum()),
            "front": float(w[front].sum()), "back": float(w[back].sum()), "drop_diff": abs(df - db)}


def resting_frac(ctx) -> np.ndarray:
    """(T,) MASS fraction of the towel lying on the table (cloth.resting_frac's test per vertex)."""
    def build():
        s = sc(ctx)
        Vt = V(ctx)
        T_, N_ = Vt.shape[:2]
        near = (Vt[:, :, 2] < s.z_T + LIFT_DZ) & (Vt[:, :, 2] > s.z_T - 0.01)
        on = near & CL.points_in_poly(Vt[:, :, :2].reshape(-1, 2), s.poly).reshape(T_, N_)
        return on.mean(1) if s.vm is None else on @ s.vm
    return ctx.memo("resting", build)


def thread_state(ctx):
    """Per sampled frame: bar_cross() of the towel (crossings inside / outside, side mass fractions, drops)."""
    def build():
        s = sc(ctx)
        Vt, F = V(ctx), CL.faces(ctx, TOWEL)
        fr = CL.sample_frames(ctx, SAMPLE_S)
        rows = {k: np.zeros(len(fr)) for k in ("inside", "outside", "front", "back", "drop_diff")}
        E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
        for j, f in enumerate(fr):
            r = bar_cross(Vt[f], E, s.a, s.b, s.r, s.vm, s.hems)
            for k in rows:
                rows[k][j] = r[k]
        return fr, rows
    return ctx.memo("thread", build)


def _mask(ctx, ok):
    fr, _ = thread_state(ctx)
    m = np.zeros(ctx.T, bool)
    m[fr[ok]] = True
    return m


def threaded_mask(ctx):
    def build():
        _, r = thread_state(ctx)
        ok = (r["inside"] > 0) & (r["outside"] == 0) & (r["front"] >= SIDE_MIN) & (r["back"] >= SIDE_MIN)
        return _mask(ctx, ok)
    return ctx.memo("threaded", build)


def even_mask(ctx):
    def build():
        _, r = thread_state(ctx)
        return _mask(ctx, r["drop_diff"] <= EVEN_M)
    return ctx.memo("even", build)


def hands_off(ctx):
    s = sc(ctx)
    return ctx.memo("hands_off", lambda: ~ctx.ct.c(K.hand("R").links + K.hand("L").links, s.ent))


def other_support(ctx):
    """(T,) the towel touches the table or the floor (it should hang from the ring alone)."""
    s = sc(ctx)
    ents = [e for e in (s.table, "floor") if e in ctx.ct.index]
    return ctx.memo("other_support", lambda: ctx.ct.c(s.ent, ents, threshold=K.OBJ_TOUCH_N) if ents
                    else np.zeros(ctx.T, bool))


def opened_mask(ctx):
    def build():
        s = sc(ctx)
        Vt = V(ctx)
        ext = Vt[:, :, 2].max(1) - Vt[:, :, 2].min(1)
        rest = resting_frac(ctx)
        return holds_any(ctx) & (rest <= OPEN_REST_MAX) & (ext >= OPEN_EXTENT * s.L)
    return ctx.memo("opened", build)


# ---- events --------------------------------------------------------------------------------------------------------
def e1(ctx):
    z = sc(ctx).z_T
    up = (K.link_pose(ctx, K.hand("R").palm)[0][:, 2] > z) | (K.link_pose(ctx, K.hand("L").palm)[0][:, 2] > z)
    return B.first_true(up, 0)


def e2(ctx):
    return B.first_held(holds_any(ctx), ctx.hz, HOLD_S, B.after(ctx.event("E1")))


def e3(ctx):
    """Shaken out: held open after E2 and before the towel is threaded (a towel hanging from the ring while held is
    not a shake-out)."""
    f4 = ctx.event("E4")
    m = opened_mask(ctx) & (np.arange(ctx.T) < (f4 if f4 is not None else ctx.T))
    return B.first_held(m, ctx.hz, OPEN_HOLD_S, ctx.event("E2"))


def e4(ctx):
    """Threaded: after E2 (not E3: skipping the shake-out costs X1 and the order, not the chain), through the ring
    while a hand holds it (the hands thread it; source/rubric.md section 6)."""
    return B.first_true(threaded_mask(ctx) & holds_any(ctx), B.after(ctx.event("E2")))


def e5(ctx):
    """Hanging evenly on its own: after E4, threaded, ends within 10 cm, released 0.5 s, still, off the table."""
    m = threaded_mask(ctx) & even_mask(ctx) & CL.settled(ctx, TOWEL, SETTLE_V, SETTLE_S) & ~other_support(ctx)
    n = int(round(RELEASE_S * ctx.hz))
    off = hands_off(ctx)
    off_held = np.convolve(off.astype(int), np.ones(n, int))[:ctx.T] >= n
    return B.first_true(m & off_held, B.after(ctx.event("E4")))


def e6(ctx):
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), B.after(ctx.event("E5")))


# ---- items ---------------------------------------------------------------------------------------------------------
def check_two_hands_shake(ctx) -> ItemResult:
    s = sc(ctx)
    f4 = ctx.event("E4")
    m = CL.holds(ctx, "R", s.ent) & CL.holds(ctx, "L", s.ent) & opened_mask(ctx)
    m &= np.arange(ctx.T) < (f4 if f4 is not None else ctx.T)          # the shake-out comes before the threading
    f = B.first_held(m, ctx.hz, HOLD_S, 0)
    return ItemResult(float(f is not None), {"frame": f},
                      "Both hands held the towel up while it hung open" + (f" (from {ctx.fmt_t(f)})." if f is not None
                                                                           else ": no (one hand, or never opened)."))


def check_pull(ctx) -> ItemResult:
    """C2: after E4, while a hand holds the threaded towel, the end difference decreases by >= 2 cm, and at the hand's
    last hold after E4 the ends are within 10 cm (rubric.md section 9: a change during the threading itself, or a pull that
    leaves it uneven, is not "pull it until both ends hang evenly")."""
    f4 = ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "Never threaded, so nothing to pull.")
    fr, r = thread_state(ctx)
    h = holds_any(ctx)
    sel = (fr > f4) & h[np.minimum(fr, ctx.T - 1)]
    if sel.sum() < 2:
        return ItemResult(0.0, {}, "No hand held the threaded towel after threading it.")
    d = r["drop_diff"][sel]
    run_max = np.maximum.accumulate(d)
    decrease = float((run_max - d).max())
    last = float(d[-1])
    ok = decrease >= PULL_MIN_M and last <= EVEN_M
    return ItemResult(float(ok), {"decrease_m": decrease, "diff_at_last_hold_m": last},
                      f"While held after threading, the end difference fell by {decrease * 100:.0f} cm (needs "
                      f"{PULL_MIN_M * 100:.0f}) and was {last * 100:.0f} cm at the last hold (needs <= {EVEN_M * 100:.0f}).")


def check_hangs_alone(ctx) -> ItemResult:
    f5 = ctx.event("E5")
    n = int(round(END_HANG_S * ctx.hz))
    tail = slice(max(ctx.T - n, 0), ctx.T)
    ok = bool(hands_off(ctx)[tail].all() and threaded_mask(ctx)[CL.sample_frames(ctx, SAMPLE_S)][-1]
              and not other_support(ctx)[tail].any())
    return ItemResult(float(ok and f5 is not None), {"E5": f5},
                      "In the last 2 s the towel hangs through the ring alone (no hand, not on the table or floor): "
                      + ("yes." if ok else "no."))


def check_shaken(ctx):
    return K.check_event("E3", "The towel hung open, shaken out, at {t}.",
                         "The towel was never held up hanging open (shaken out).")(ctx)


def check_threaded(ctx) -> ItemResult:
    f = ctx.event("E4")
    if f is not None:
        return ItemResult(1.0, {"E4": f}, f"Threaded through the ring at {ctx.fmt_t(f)} (towel on both sides, crossing "
                                          f"the ring's plane only inside it).")
    _, r = thread_state(ctx)
    j = int(np.argmax(r["inside"])) if len(r["inside"]) else 0
    return ItemResult(0.0, {}, f"Never threaded: at best {int(r['inside'][j])} crossings inside the ring and "
                               f"{int(r['outside'][j])} outside (draped over it or beside it).")


def check_even(ctx):
    return K.check_event("E5", "Hanging through the ring with ends within 10 cm, on its own, at {t}.",
                         "The towel never hung evenly through the ring on its own (ends within 10 cm, released, still).")(ctx)


def check_end_state(ctx) -> ItemResult:
    fr, r = thread_state(ctx)
    j = len(fr) - 1
    parts = {"threaded": bool(threaded_mask(ctx)[fr[j]]),
             "even": bool(r["drop_diff"][j] <= EVEN_M),
             "released": bool(hands_off(ctx)[-1]),
             "off the table and floor": bool(not other_support(ctx)[-1])}
    return ItemResult(sum(parts.values()) / 4, parts,
                      "At the end: " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in parts.items()) +
                      f" (end difference {r['drop_diff'][j] * 100:.0f} cm).")


def _home_both(ctx) -> ItemResult:
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"{r.note} {l.note}")


ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [TOWEL, BAR, "table:top"], "L_hand": [TOWEL, BAR, "table:top"]}


def build_rubric() -> Rubric:
    g = K.gate_event
    events = [
        Event("E1", "Hands up", e1, "a wrist above the table top"),
        Event("E2", "Towel held", e2, "a pinch or gather held >= 0.2 s"),
        Event("E3", "Shaken out", e3, "after E2, before E4: held, <= 40 % on the table, extent >= half its length, for 0.5 s"),
        Event("E4", "Threaded", e4, "after E2, held: crosses the ring plane only inside the ring, >= 20 % each side"),
        Event("E5", "Hangs evenly on its own", e5, "after E4: threaded, ends within 10 cm, released 0.5 s, still, off the table"),
        Event("E6", "Hands home", e6, "after E5: both wrists within 5 cm and 30 deg of their start"),
    ]
    order = [("E1", "<", "E2"), ("E2", "<=", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")]
    items = [
        Item("M1", "motion", "Body", "Phases happen in the stated order", 5, K.check_order(order)),
        Item("M2", "motion", "Body", "The person stays seated", 3, K.check_seated(), multiplier="progress"),
        Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
             K.check_time_band(("onset", "R", "E2"), "E5", TIME_FULL, TIME_ZERO), gate=g("E5"), gate_label="E5"),
        Item("M4", "motion", "Body", "Physically plausible human motion", 5,
             K.check_plausibility(objects=(TOWEL, BAR)), multiplier="progress"),
        Item("M5", "motion", "R hand", "A smooth reach towards the towel", 3,
             K.check_smoothness("R", (("onset", "E2"), "E2"), what="the reach to the towel"), gate=g("E2"),
             gate_label="E2"),
        Item("M6", "motion", "Hands", "Both hands \"return to their lap\"", 5, _home_both, gate=g("E5"),
             gate_label="E5"),
        Item("C1", "contact", "Hands", "Both hands hold the towel up to shake it out", 6, check_two_hands_shake,
             gate=g("E2"), gate_label="E2"),
        Item("C2", "contact", "Hands", "A hand pulls the threaded towel until the ends are even", 8, check_pull,
             gate=g("E4"), gate_label="E4"),
        Item("C3", "contact", "All links", "Only the hands touch the towel and the ring; nothing else is touched", 6,
             K.check_allowed_contacts(ALLOWED), multiplier="progress"),
        Item("C5", "contact", "Hands", "The hands let go; the towel hangs on its own", 5, check_hangs_alone,
             gate=g("E4"), gate_label="E4"),
        Item("X1", "manipulation", "Towel", "\"Shake the towel out\"", 8, check_shaken),
        Item("X2", "manipulation", "Towel", "\"Hang it over the bar\"", 20, check_threaded),
        Item("X3", "manipulation", "Towel", "Towel hanging over the bar with ends roughly even (success)", 12,
             check_even),
        Item("X4", "manipulation", "Towel", "End state: threaded, even, released, off the table", 10, check_end_state,
             gate=g("E4"), gate_label="E4"),
    ]
    return Rubric(task="hang_hand_towel", title="Hang a hand towel on the towel bar", items=items, events=events)
