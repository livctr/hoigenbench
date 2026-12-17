"""pillowcase rubric (ADL-099; 2026-11-15): tasks/pillowcase/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED physics (a sewn cloth envelope `cloth_pillowcase` and a soft 3D
pillow `soft_pillow`; neither exists on MuJoCo 4.0.1 next to the body). The rubric reads the built scene's log (the
table, chair, contacts, the seated body) and the planned vertices: extra/case_verts (panels front / back; landmarks
closed_corner_L / closed_corner_R, closed_end, open_hem_front / open_hem_back paired by u) and extra/pillow_verts
(landmarks corner_edges: [top, bottom] vertex pairs of the 4 vertical corner edges).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand for every role; pushing the pillow in or pulling the case over it both count.
  2. "Open the pillowcase" = the mouth open: the front and back hem rows >= 8 cm apart on average, a hand on the case.
  3. A pillow vertex is "inside" when it lies between the case's front and back panels (nearest front and back vertex
     within 15 cm, the point between them) and between the closed end and the open hem along the case's axis.
  4. "Covers the whole pillow" = >= 95 % of the pillow's vertices inside. "Corners filled" = each closed corner of the
     case within 3 cm of the pillow's corner edge.
  5. "Smooth it flat" = the case's front panel over the pillow lies within 2.5 cm of the pillow's top (>= 90 % of
     those vertices); the cased pillow rests on the table on its own.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

CASE, PIL = "case", "pillow"
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote)
REST_S = 0.5                 # chosen: a state held 0.5 s
TOUCH_S = 1.0                # chosen: a hand on the case or pillow within 1 s before a state begins
MOUTH_M = 0.08               # chosen: an opening a 10 cm pillow's end can enter (8 cm hem separation, squashed end)
PANEL_M = 0.15               # chosen: the nearest front / back case vertex within 15 cm (the pillow 10 cm thick + 5 cm)
END_FRAC = 0.20              # chosen: "one end inside" = >= 20 % of the pillow's vertices inside
IN_FRAC = 0.95               # chosen (planned design): the whole pillow = >= 95 % of its vertices inside
CORNER_M = 0.03              # chosen (planned design): a closed corner within 3 cm of the pillow's corner edge
SMOOTH_M = 0.025             # chosen: the front panel within 2.5 cm of the pillow's top (no loose bunch)
SMOOTH_FRAC = 0.90           # chosen
V_SETTLED = 0.05             # chosen: resting
FLOOR_DZ = 0.15              # chosen: a vertex 15 cm below the table top = fallen off
HEM_FULL = 0.6               # chosen: >= 60 % of the hand-case contacts during the insertion near the open hem
HEM_M = 0.10                 # chosen: "at an end" = within 10 cm of the open hem's or the closed end's row
BOTH_FULL = 0.5              # chosen: both hands on the case / pillow for >= 50 % of the insertion
SPEED_FULL, SPEED_ZERO = 1.5, 3.0      # chosen: no flinging of the pillow (a brisk hand ~1-1.5 m/s, estimate)
TIME_FULL, TIME_ZERO = 40.0, 60.0      # estimate / chosen: a person ~15-25 s (no timed data found)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def V(ctx, n) -> np.ndarray:
    return ctx.memo(("V", n), lambda: np.asarray(ctx.log.arrays[f"extra/{n}_verts"], np.float64).reshape(ctx.T, -1, 3))


def cidx(ctx, key) -> np.ndarray:
    c = K.obj_const(ctx, CASE)
    return np.asarray(c["panels"][key] if key in c["panels"] else c["landmarks"][key], int)


def inside(ctx) -> np.ndarray:
    """(T, n_pillow) judgment call 3."""
    def build():
        X = V(ctx, CASE)
        P = V(ctx, PIL)
        Fi, Bi = cidx(ctx, "front"), cidx(ctx, "back")
        ce = X[:, cidx(ctx, "closed_end")].mean(1)
        hm = X[:, np.concatenate([cidx(ctx, "open_hem_front"), cidx(ctx, "open_hem_back")])].mean(1)
        ax = hm - ce
        Lh = np.linalg.norm(ax, axis=1)
        ax = ax / np.maximum(Lh, 1e-9)[:, None]
        out = np.zeros(P.shape[:2], bool)
        t = np.arange(ctx.T)
        for k in range(P.shape[1]):
            p = P[:, k]
            df = np.linalg.norm(X[:, Fi] - p[:, None], axis=2)
            db = np.linalg.norm(X[:, Bi] - p[:, None], axis=2)
            f = X[t, Fi[df.argmin(1)]]
            b = X[t, Bi[db.argmin(1)]]
            between = (np.sum((p - f) * (b - f), 1) > 0) & (np.sum((p - b) * (f - b), 1) > 0)
            s = np.sum((p - ce) * ax, 1)
            out[:, k] = (df.min(1) <= PANEL_M) & (db.min(1) <= PANEL_M) & between & (s >= -0.01) & (s <= Lh + 0.005)
        return out
    return ctx.memo("inside", build)


def frac_in(ctx) -> np.ndarray:
    return ctx.memo("fin", lambda: inside(ctx).mean(1))


def mouth(ctx) -> np.ndarray:
    def build():
        X = V(ctx, CASE)
        return np.linalg.norm(X[:, cidx(ctx, "open_hem_front")] - X[:, cidx(ctx, "open_hem_back")], axis=2).mean(1)
    return ctx.memo("mouth", build)


def seg_dist(p, a, b) -> np.ndarray:
    ab = b - a
    s = np.clip(np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + s[..., None] * ab), axis=-1)


def corners_ok(ctx) -> np.ndarray:
    def build():
        X = V(ctx, CASE)
        P = V(ctx, PIL)
        ce = np.asarray(K.obj_const(ctx, PIL)["landmarks"]["corner_edges"], int)
        ok = np.ones(ctx.T, bool)
        for key in ("closed_corner_L", "closed_corner_R"):
            c = X[:, cidx(ctx, key)].mean(1)
            d = np.min(np.stack([seg_dist(c, P[:, i], P[:, j]) for i, j in ce], 1), 1)
            ok &= d <= CORNER_M
        return ok
    return ctx.memo("corners", build)


def smooth(ctx) -> np.ndarray:
    def build():
        X = V(ctx, CASE)
        P = V(ctx, PIL)
        ce = np.asarray(K.obj_const(ctx, PIL)["landmarks"]["corner_edges"], int)
        top = P[:, ce[:, 0]]                                             # (T, 4, 3) the pillow's top corners
        lo, hi = top[..., :2].min(1), top[..., :2].max(1)
        z = top[..., 2].mean(1)
        Fx = X[:, cidx(ctx, "front")]
        over = ((Fx[..., :2] >= lo[:, None]) & (Fx[..., :2] <= hi[:, None])).all(-1)
        good = over & (np.abs(Fx[..., 2] - z[:, None]) <= SMOOTH_M)
        n = over.sum(1)
        return (n > 0) & (good.sum(1) >= SMOOTH_FRAC * np.maximum(n, 1))
    return ctx.memo("smooth", build)


def touch_recent(ctx, links, ents, win_s) -> np.ndarray:
    m = K.touching(ctx, links, ents)
    n = B.n_frames(win_s, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def ev_touched(mask_fn, after, hold_s=REST_S):
    """First frame after `after` where mask holds hold_s, with a hand on the case or pillow within 1 s before the run
    started (hole 7)."""
    def detect(ctx):
        f0 = ctx.event(after) if after else -1
        if f0 is None:
            return None
        m = mask_fn(ctx)
        recent = touch_recent(ctx, hands(ctx), [CASE, PIL], TOUCH_S)
        f = B.first_held(m, ctx.hz, hold_s, f0 + 1)
        while f is not None:
            g = f
            while g > 0 and m[g - 1]:
                g -= 1
            if recent[g]:
                return f
            f = B.first_held(m, ctx.hz, hold_s, f + 1)
        return None
    return detect


def settled(ctx) -> np.ndarray:
    def build():
        m = np.ones(ctx.T, bool)
        for n in (CASE, PIL):
            X = V(ctx, n)
            v = np.zeros(ctx.T)
            v[1:] = np.linalg.norm(np.diff(X, axis=0), axis=-1).max(1) * ctx.hz
            m &= v <= V_SETTLED
        return m
    return ctx.memo("settled", build)


def on_table(ctx) -> np.ndarray:
    def build():
        zT = float(ctx.C["table"]["z_top"])
        P = V(ctx, PIL)
        ins = S.point_in_polygon(P[..., :2].reshape(-1, 2), ctx.C["table"]["polygon"]).reshape(ctx.T, -1)
        return ins.all(1) & (P[..., 2] >= zT - 0.01).all(1)
    return ctx.memo("ontable", build)


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    on = K.touching(ctx, hands(ctx), [CASE, PIL])
    last = int(np.flatnonzero(on)[-1]) if on.any() else -1           # left for good: no hand touches it again
    m = (frac_in(ctx) >= IN_FRAC) & corners_ok(ctx) & ~on & settled(ctx) & on_table(ctx)
    return B.first_held(m, ctx.hz, REST_S, max(f4, last) + 1)


EVENTS = [
    Event("E1", "Case opened", ev_touched(lambda c: mouth(c) >= MOUTH_M, None, HOLD_S),
          "the hem rows >= 8 cm apart for 0.2 s, a hand on the case or pillow within 1 s before"),
    Event("E2", "Pillow end in", ev_touched(lambda c: frac_in(c) >= END_FRAC, "E1", HOLD_S),
          "after E1: >= 20 % of the pillow inside the case for 0.2 s (same hand rule)"),
    Event("E3", "Pillow fully in", ev_touched(lambda c: frac_in(c) >= IN_FRAC, "E2"),
          "after E2: >= 95 % inside for 0.5 s (same hand rule)"),
    Event("E4", "Corners filled", ev_touched(lambda c: (frac_in(c) >= IN_FRAC) & corners_ok(c), "E2"),
          "after E2: fully in and both closed corners within 3 cm of the pillow's corner edges, 0.5 s"),
    Event("E5", "Cased pillow left", e5, "after E4 and after the last hand contact with case or pillow: fully in, "
          "corners filled, settled, on the table, 0.5 s"),
    Event("E6", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E5", hold_s=HOLD_S),
          "after E5: both wrists home, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate(eid, what):
    return K.gate_event(eid, what)


def check_c1(ctx):
    f2, f3 = ctx.event("E2"), ctx.event("E3")
    w = slice(max(0, f2 - B.n_frames(2.0, ctx.hz)), f3 + 1)
    r = K.touching(ctx, K.hand("R").links, [CASE, PIL])[w]
    l = K.touching(ctx, K.hand("L").links, [CASE, PIL])[w]
    v = float((r & l).mean()) if r.size else 0.0
    return ItemResult(min(1.0, v / BOTH_FULL), {"both_frac": v},
                      f"Both hands worked the case and pillow on {v:.0%} of the insertion (full credit >= "
                      f"{BOTH_FULL:.0%}).")


def check_c2(ctx):
    f1, f3 = ctx.event("E1"), ctx.event("E3")
    ct = ctx.ct
    X = V(ctx, CASE)
    hem = np.concatenate([cidx(ctx, "open_hem_front"), cidx(ctx, "open_hem_back")])
    end = cidx(ctx, "closed_end")                    # CHOICE PC-1: the reach-in method holds the closed corners
    good = tot = 0
    for r in ct.records(hands(ctx), [CASE]):
        f = int(ct.frame[r])
        if f < f1 or f > f3:
            continue
        tot += 1
        d = min(np.linalg.norm(X[f, hem] - ct.point_[r], axis=1).min(), np.linalg.norm(X[f, end] - ct.point_[r],
                                                                                         axis=1).min())
        good += int(d <= HEM_M)
    v = good / tot if tot else 0.0
    return ItemResult(min(1.0, v / HEM_FULL), {"end_frac": v},
                      f"{v:.0%} of the hand-case contacts from the opening to the pillow in were at the case's open or "
                      f"closed end (full credit >= {HEM_FULL:.0%}).")


def check_c3(ctx):
    """Only frames with no hand on the case or pillow count (pair_socks CHOICE PS-1: held cloth may hang)."""
    zT = float(ctx.C["table"]["z_top"])
    free = ~K.touching(ctx, hands(ctx), [CASE, PIL])
    low = {n: (float(V(ctx, n)[..., 2].min(1)[free].min()) if free.any() else float("inf")) for n in (CASE, PIL)}
    bad = [n for n, z in low.items() if z < zT - FLOOR_DZ]
    return ItemResult(0.0 if bad else 1.0, {"lowest_m": low},
                      ("Fell off the table: " + ", ".join(bad) + ".") if bad else "Nothing fell off the table.")


def check_c5(ctx):
    """CHOICE PC-2: only frames with no hand on the pillow or case count (a shimmy while held is the
    ADL's skill; flinging = airborne)."""
    c = V(ctx, PIL).mean(1)
    sp = np.zeros(ctx.T)
    if ctx.T > 1:
        sp[1:] = np.linalg.norm(np.diff(c, axis=0), axis=1) * ctx.hz
    free = ~touch_recent(ctx, hands(ctx), [CASE, PIL], 0.1)
    pk = float(sp[free].max()) if free.any() else 0.0
    return ItemResult(B.ramp(pk, SPEED_FULL, SPEED_ZERO), {"peak_speed": pk},
                      f"Peak pillow speed {pk:.2f} m/s (full credit <= {SPEED_FULL} m/s, 0 at {SPEED_ZERO}).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = list(a.get("hands", [])) + [CASE, PIL, "table:top"]
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):        # hole 11: limp cloth and the pillow on any link
        a[g] = list(a.get(g, [])) + [CASE, PIL]
    return K.check_allowed_contacts(a)(ctx)


def check_x5(ctx):
    f5 = ctx.event("E5")
    sm = bool(smooth(ctx)[f5:].any())
    end = bool(frac_in(ctx)[-1] >= IN_FRAC and corners_ok(ctx)[-1] and on_table(ctx)[-1])
    s = 0.5 + 0.25 * sm + 0.25 * end
    return ItemResult(s, {"smooth": sm, "intact_end": end},
                      f"The cased pillow was left on the table at {f5 / ctx.hz:.2f} s" +
                      ("; smoothed flat" if sm else "; not smoothed flat") +
                      ("; still fully cased on the table at the end." if end else "; not cased on the table at the end."))


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<=", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")])),
    Item("M2", "motion", "Body", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         lambda c: K.check_time_band(("onset", first_side(c), "E1"), "E6", TIME_FULL, TIME_ZERO)(c)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6, K.check_plausibility(), multiplier="progress"),
    Item("M5", "motion", "Hands", "The first reach to the case is one smooth movement", 3,
         lambda c: K.check_smoothness(first_side(c), (("onset", None), first_touch(c)), what="the first reach")(c)),
    Item("M6", "motion", "R hand", "The right hand returns", 3, K.check_home("R"),
         gate=gate("E5", "cased pillow left"), gate_label="E5"),
    Item("M7", "motion", "L hand", "The left hand returns", 3, K.check_home("L"),
         gate=gate("E5", "cased pillow left"), gate_label="E5"),
    # ---- Contact (30)
    Item("C1", "contact", "Both hands", "Both hands work the case and pillow during the insertion", 7, check_c1,
         gate=gate("E3", "pillow fully in"), gate_label="E3"),
    Item("C2", "contact", "Case hand", "The case is held by its open (or closed) end", 6, check_c2,
         gate=gate("E3", "pillow fully in"), gate_label="E3"),
    Item("C3", "contact", "Case, pillow", "Nothing falls off the table", 5, check_c3,
         gate=gate("E2", "pillow end in"), gate_label="E2"),
    Item("C4", "contact", "All links", "Nothing else is touched", 6, _allowed, multiplier="progress"),
    Item("C5", "contact", "Pillow", "The pillow is not flung about", 6, check_c5,
         gate=gate("E2", "pillow end in"), gate_label="E2"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Case", "The pillowcase is opened", 6,
         K.check_event("E1", "The case was opened at {t}.", "The case was never opened.")),
    Item("X2", "manipulation", "Pillow", "One end of the pillow goes in", 8,
         K.check_event("E2", "The pillow's end went in at {t}.", "The pillow never went into the case.")),
    Item("X3", "manipulation", "Pillow", "The case covers the whole pillow", 12,
         K.check_event("E3", "Fully cased at {t}.", "The case never covered the whole pillow.")),
    Item("X4", "manipulation", "Pillow", "The corners are filled (the success criterion)", 10,
         K.check_event("E4", "Corners filled at {t}.", "The case's corners were never filled.")),
    Item("X5", "manipulation", "Case", "Smoothed flat and left on the table", 9, check_x5,
         gate=gate("E5", "cased pillow left"), gate_label="E5"),
]


def first_touch(ctx) -> int | None:
    return B.first_true(K.touching(ctx, hands(ctx), [CASE, PIL]))


def first_side(ctx) -> str:
    f = first_touch(ctx)
    if f is None:
        return "R"
    return "R" if K.touching(ctx, K.hand("R").links, [CASE, PIL])[f] else "L"


def build_rubric() -> Rubric:
    return Rubric(task="pillowcase", title="Put a pillowcase on a pillow", items=list(ITEMS), events=list(EVENTS))
