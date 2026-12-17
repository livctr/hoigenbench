"""close_umbrella rubric (ADL-088; 2026-11-15): tasks/close_umbrella/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED umbrella (a19_umbrella: rigid shaft, runner on a slide, 8 ribs and
stretchers; a cloth canopy sewn to the ribs; a cloth strap with a snap). The rubric reads the planned builder's logged
joint values (extra/umbrella_runner = runner travel from the open stop, m; extra/umbrella_ribs = 8 rib angles from the
shaft, rad), its vertices (extra/canopy_verts, extra/strap_verts) and contacts. Nothing is read from a flag:
  * collapsed = runner >= 90 % of its travel and every rib <= 15 deg from the shaft;
  * canopy wrapped = 95 % of the canopy vertices within 6 cm of the shaft axis (X3 full at 5.4 cm: v2; v1 3.5 cm);
  * strap wrapped = the strap winds >= 0.75 turn round the shaft (net angle along it);
  * snapped = the fastener ENGAGED (extra/umbrella_snap, the builder's contact-driven law: v8) AND the halves
    within 4 mm (v8 hook-and-loop tab: within its 10 mm capture) and staying there with no hand on the strap.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand holds the umbrella; the other slides the runner, wraps the canopy and the strap.
  2. "Slide the runner down to collapse" = runner >= 90 % of its travel and every rib folded (<= 15 deg).
  3. "Wrap the canopy around the shaft" = 95 % of the canopy within 6 cm of the shaft axis, full credit at 5.4 cm (v2; a closed compact umbrella
     is ~5 cm across).
  4. "Wrap the strap around it and snap it closed" = >= 0.75 turn, the fastener engaged (v8) with its halves within 4 mm (snap) /
     the capture (hook-and-loop tab, v8), holding with no hand.
  5. The closed umbrella is set down on the table at the end (the episode's end state; not in the ADL text).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

U, RUN, CAN, STRAP = "umbrella", "umbrella_runner", "umbrella_canopy", "umbrella_strap"
DEG = np.pi / 180            # chosen (unit conversion)
HOLD_S = 0.3                 # chosen: a state must last 0.3 s
TOUCH_S = 0.5                # chosen: "a hand on the part in the 0.5 s before" (moved by the body)
PRESS_S = 1.5                # chosen: the snap was pressed by a hand in the 1.5 s before it holds on its own
REL_M = 0.02                 # chosen: the runner is off its top catch once it has travelled 2 cm
COLLAPSE_FRAC = 0.9          # chosen: collapsed = runner >= 90 % of its travel
RIB_FOLD = 15 * DEG          # chosen: every rib within 15 deg of the shaft (open 70 deg, fully closed ~5 deg)
R_WRAP = 0.054               # chosen (v2): X3 full credit when 95 % of the canopy is within 5.4 cm of the shaft
                             # (the rigid gores laid flat reach 5.2 cm; v1: 3.5 cm for wound cloth, a closed compact
                             # umbrella is ~5 cm across: retail 2-2.5 in, U); collapsed but unwrapped panels bulge 6-10 cm
R_WRAP_LOOSE = 0.06          # chosen: E4 fires when 95 % of the canopy is within 6 cm (wound,
                             # still below the 6-10 cm bulge of an unwrapped canopy); X3 ramps full <= 5.4 cm (v2), 0 at 6 cm
WRAP_PCT = 95                # chosen: the percentile (a few stray vertices allowed)
STRAP_TURN = 0.75            # chosen: the strap goes >= 0.75 turn round the bundle (a 20 cm strap round a 5 cm bundle
                             # makes ~1.1 turns)
STRAP_RHO = (0.005, 0.06)    # chosen: strap vertices counted 5-60 mm from the axis
SNAP_D = 0.004               # chosen: snap halves within 4 mm (a 10 mm snap fastener engaged; estimate)
MED_S = 0.25                 # chosen: the snap distance is median-filtered over 0.25 s (single-vertex jitter)
SNAP_HOLD_S = 0.5            # chosen: the snap holds on its own for 0.5 s
FLAT = 20 * DEG              # chosen: set down = the shaft within 20 deg of horizontal
DOWN_DZ = 0.05               # chosen: the shaft's foot within 5 cm of the table top (the bundle is ~5 cm across)
LAND_S = 0.1                 # chosen: a hand on the umbrella within 0.1 s of touchdown (set down, not dropped)
STEADY_FULL = 0.8            # chosen: the handle held on >= 80 % of the slide
BIMAN_FULL = 0.7             # chosen: one hand on the shaft and the other on the canopy on >= 70 % of the wrapping
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # as the kit's check_smoothness defaults (placeholder, as drink_water)
TIME_FULL, TIME_ZERO = 25.0, 50.0      # estimate / chosen: a person closes and straps a compact umbrella in ~10-15 s
                                       # (no timed data found)


def _arr(ctx, key, width):
    return ctx.memo(("arr", key), lambda: np.asarray(ctx.log.arrays[f"extra/{key}"], np.float64).reshape(ctx.T, *width))


def runner(ctx) -> np.ndarray:
    return _arr(ctx, "umbrella_runner", ())


def ribs(ctx) -> np.ndarray:
    return _arr(ctx, "umbrella_ribs", (-1,))


def axis(ctx):
    def build():
        p, q = K.obj_pose(ctx, U)
        return p, S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))
    return ctx.memo("axis", build)


def radial(ctx, V):
    p, a = axis(ctx)
    w = V - p[:, None, :]
    s = np.einsum("tvk,tk->tv", w, a)
    return w - s[..., None] * a[:, None, :], s


def canopy_r(ctx) -> np.ndarray:
    def build():
        V = _arr(ctx, "canopy_verts", (-1, 3))
        w, _ = radial(ctx, V)
        return np.percentile(np.linalg.norm(w, axis=2), WRAP_PCT, axis=1)
    return ctx.memo("canr", build)


def strap_turns(ctx) -> np.ndarray:
    def build():
        V = _arr(ctx, "strap_verts", (-1, 3))
        w, _ = radial(ctx, V)
        p, a = axis(ctx)
        e1 = np.cross(a, [0.0, 0.0, 1.0])
        bad = np.linalg.norm(e1, axis=1) < 1e-6
        e1[bad] = np.cross(a[bad], [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(a, e1)
        x, y = np.einsum("tvk,tk->tv", w, e1), np.einsum("tvk,tk->tv", w, e2)
        rho = np.hypot(x, y)
        ok = (rho >= STRAP_RHO[0]) & (rho <= STRAP_RHO[1])
        d = (np.diff(np.arctan2(y, x), axis=1) + np.pi) % (2 * np.pi) - np.pi
        d[~(ok[:, :-1] & ok[:, 1:])] = 0.0
        return np.abs(d.sum(axis=1)) / (2 * np.pi)
    return ctx.memo("turns", build)


def engaged(ctx) -> np.ndarray:
    """v8: the builder's fastener-engaged flag (extra umbrella_snap, 0 / 1; SnapHook). Strict: a log
    without it fails loudly (no default)."""
    return _arr(ctx, "umbrella_snap", ()) > 0.5


def snap_tol(ctx) -> float:
    """v8: the halves' distance limit = the hook-and-loop tab's capture when the scene uses it, else SNAP_D."""
    s = K.obj_const(ctx, U).get("snap", {})
    return float(s["capture_m"]) if s.get("fastener") == "velcro" else SNAP_D


def snap_d(ctx) -> np.ndarray:
    def build():
        V = _arr(ctx, "strap_verts", (-1, 3))
        c = K.obj_const(ctx, U)
        m = V[:, int(c["male_snap"])]
        lo, hi = (int(x) for x in c.get("patch_verts", [c["female_snap"], c["female_snap"]]))
        if hi <= lo:                                      # one closing position (the fakes' synthetic strap)
            dist = np.linalg.norm(m - V[:, lo], axis=1)
        else:                                             # v3: a receiving zone = the strap polyline lo..hi;
            dist = np.full(len(m), np.inf)                # the male half's distance to the nearest point of it
            for k in range(lo, hi):
                a, b = V[:, k], V[:, k + 1]
                ab = b - a
                t = np.clip(np.einsum("tk,tk->t", m - a, ab) / np.maximum(np.einsum("tk,tk->t", ab, ab), 1e-12), 0, 1)
                dist = np.minimum(dist, np.linalg.norm(m - a - t[:, None] * ab, axis=1))
        return run_median(dist, B.n_frames(MED_S, ctx.hz))
    return ctx.memo("snap", build)


def run_median(x: np.ndarray, w: int) -> np.ndarray:
    """Centred running median over w frames (geometric jitter of single vertices)."""
    if w <= 1:
        return x
    h = w // 2
    xp = np.pad(x, (h, h), mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(xp, 2 * h + 1), axis=1)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def recent(m: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(len(m))
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def on(ctx, ent, side=None) -> np.ndarray:
    links = hands(ctx) if side is None else K.hand(side).links
    return ctx.memo(("on", ent, side), lambda: K.touching(ctx, links, [ent]))


def on_any(ctx) -> np.ndarray:
    return ctx.memo("onany", lambda: K.touching(ctx, hands(ctx), [U, RUN, CAN, STRAP]))


def collapsed(ctx) -> np.ndarray:
    def build():
        tr = float(K.obj_const(ctx, U)["runner_travel"])
        return (runner(ctx) >= COLLAPSE_FRAC * tr) & np.all(ribs(ctx) <= RIB_FOLD, axis=1)
    return ctx.memo("coll", build)


def wrapped(ctx) -> np.ndarray:
    return collapsed(ctx) & (canopy_r(ctx) <= R_WRAP_LOOSE)


def runner_side(ctx) -> str:
    return ctx.memo("rside", lambda: "R" if on(ctx, RUN, "R").sum() >= on(ctx, RUN, "L").sum() else "L")


def first_side(ctx) -> str:
    def build():
        r, l_ = np.flatnonzero(K.touching(ctx, K.hand("R").links, [U, RUN])), \
            np.flatnonzero(K.touching(ctx, K.hand("L").links, [U, RUN]))
        if not r.size:
            return "L"
        return "R" if not l_.size or r[0] <= l_[0] else "L"
    return ctx.memo("fside", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(on(ctx, U))


def e2(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return B.first_true((runner(ctx) >= REL_M) & recent(on(ctx, RUN), n))


def e3(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return K.ev(lambda c: collapsed(c) & recent(on(c, RUN), n), after="E2", hold_s=HOLD_S)(ctx)


def e4(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return K.ev(lambda c: wrapped(c) & recent(on(c, CAN), n), after="E3", hold_s=HOLD_S)(ctx)


def e5(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return K.ev(lambda c: collapsed(c) & (strap_turns(c) >= STRAP_TURN) & recent(on(c, STRAP), n), after="E3",
                hold_s=HOLD_S)(ctx)


def e6(ctx):
    f = K.ev(lambda c: engaged(c) & (snap_d(c) <= snap_tol(c)) & (strap_turns(c) >= STRAP_TURN) & ~on(c, STRAP), after="E5",
             hold_s=SNAP_HOLD_S)(ctx)
    if f is None or not recent(on(ctx, STRAP), B.n_frames(PRESS_S, ctx.hz))[f]:
        return None
    return f


def e7(ctx):
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    p, a = axis(ctx)
    z0 = float(ctx.C["table"]["z_top"])
    low = (p[:, 2] - z0 <= DOWN_DZ) & (np.abs(a[:, 2]) <= np.sin(FLAT))
    ok = low & wrapped(ctx) & engaged(ctx) & (snap_d(ctx) <= snap_tol(ctx)) & ~on_any(ctx)
    f = K.ev(lambda c: ok, after="E6", hold_s=0.5)(ctx)
    if f is None:
        return None
    nl = np.flatnonzero(~low[:f + 1])
    td = int(nl[-1]) + 1 if nl.size else 0                # touchdown: the start of the lying run that holds at f
    if not recent(on_any(ctx), B.n_frames(LAND_S, ctx.hz))[td]:
        return None                                       # hole 7: it arrived in the hand, not dropped
    return f


EVENTS = [
    Event("E1", "Umbrella in hand", e1, "a hand link touches the shaft or handle"),
    Event("E2", "Runner released", e2, "the runner >= 2 cm off its top catch, a hand on the runner in the 0.5 s before"),
    Event("E3", "Collapsed", e3, "after E2: runner >= 90 % of its travel and every rib <= 15 deg from the shaft, for "
          "0.3 s, a hand on the runner"),
    Event("E4", "Canopy wrapped", e4, "after E3: collapsed and 95 % of the canopy within 6 cm of the shaft, for 0.3 s, "
          "a hand on the canopy"),
    Event("E5", "Strap wrapped", e5, "after E3: the strap >= 0.75 turn round the shaft, for 0.3 s, a hand on the strap"),
    Event("E6", "Snapped", e6, "after E5: the fastener engaged and its halves <= 4 mm apart (tab: within its capture), strap still wrapped, no hand on the strap, for 0.5 "
          "s; a hand on the strap in the 1.5 s before"),
    Event("E7", "Set down closed", e7, "after E6: lying on the table (shaft <= 20 deg from horizontal), arrived in the "
          "hand, still collapsed, wrapped and snapped (engaged), no hand on it for 0.5 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def _slide_window(ctx):
    side = runner_side(ctx)
    f3 = ctx.event("E3")
    g = np.flatnonzero(on(ctx, RUN, side)[:f3 + 1])
    return side, (int(g[0]) if g.size else f3), f3


def check_x3(ctx):
    f4 = ctx.event("E4")
    r = float(np.where(collapsed(ctx), canopy_r(ctx), np.inf)[f4:].min())
    return ItemResult(K.band(r, -1.0, -1.0, R_WRAP, R_WRAP_LOOSE), {"canopy_r95_m": r},
                      f"The canopy was wound to {r * 100:.1f} cm round the shaft (95th percentile; full credit <= "
                      f"{R_WRAP * 100:.1f} cm, 0 at {R_WRAP_LOOSE * 100:.0f} cm).")


def check_m5(ctx):
    side, a, b = _slide_window(ctx)
    v = K.ldlj(ctx, side, a, b)
    if v is None or not np.isfinite(v):
        return ItemResult(0.0, {}, "No runner slide to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"The runner slide's smoothness (LDLJ of the sliding wrist) {v:.1f} (full credit >= "
                      f"{LDLJ_FULL:g}, 0 at {LDLJ_ZERO:g}).")


def check_c1(ctx):
    side, a, b = _slide_window(ctx)
    other = K.other(side)
    v = float(on(ctx, U, other)[a:b + 1].mean())
    return ItemResult(min(1.0, v / STEADY_FULL), {"held_frac": v},
                      f"The {'right' if other == 'R' else 'left'} hand held the shaft or handle on {v:.0%} of the "
                      f"runner slide (full credit >= {STEADY_FULL:.0%}).")


def check_c2(ctx):
    """v8: with the hook-and-loop tab the fastener is "pressed onto its patch by a hand (any digit / palm)":
    full credit when a hand was on the strap on >= 50 % of the 1.5 s before the fastening (the engaged flag's last rise before
    E6), else 0.3 (it fastened by itself while the hand was away). The snap (default) keeps v7's thumb-and-finger pinch."""
    f6 = ctx.event("E6")
    n = B.n_frames(PRESS_S, ctx.hz)
    if K.obj_const(ctx, U).get("snap", {}).get("fastener") == "velcro":
        eg = engaged(ctx)[:f6 + 1]
        off = np.flatnonzero(~eg)
        fe = int(off[-1]) + 1 if off.size else 0          # the fastening frame
        w = slice(max(0, fe - n), max(fe, 1))
        v = float(on(ctx, STRAP)[w].mean())
        sc = 1.0 if v >= 0.5 else 0.3
        return ItemResult(sc, {"hand_frac": v},
                          f"A hand was on the strap on {v:.0%} of the 1.5 s before the tab fastened (full credit >= 50 %).")
    best = 0.0
    for s in ("R", "L"):
        H = K.hand(s)
        th = K.touching(ctx, list(H.fingers["thumb"]), [STRAP])
        fg = K.touching(ctx, [l for k, v in H.fingers.items() if k != "thumb" for l in v], [STRAP])
        w = slice(max(0, f6 - n), f6)
        t = on(ctx, STRAP, s)[w]
        if t.sum():
            best = max(best, float((th[w] & fg[w]).sum() / t.sum()))
    sc = 1.0 if best >= 0.5 else 0.3
    return ItemResult(sc, {"pinch_frac": best},
                      "The snap was pressed between thumb and finger." if sc == 1.0 else
                      "The snap was not pinched (pressed with the palm or another part).")


def check_c3(ctx):
    f3, b = ctx.event("E3"), ctx.event("E4")
    g = np.flatnonzero(on(ctx, CAN)[f3:b + 1])
    a = f3 + int(g[0]) if g.size else f3                  # from the first hand on the canopy (the wrapping's start)
    best = 0.0
    for s in ("R", "L"):
        m = on(ctx, U, s) & on(ctx, CAN, K.other(s))
        best = max(best, float(m[a:b + 1].mean()))
    return ItemResult(min(1.0, best / BIMAN_FULL), {"frac": best},
                      f"One hand held the shaft while the other wrapped the canopy on {best:.0%} of the wrapping "
                      f"(full credit >= {BIMAN_FULL:.0%}).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [U, RUN, CAN, STRAP, "table:top"]
    for g in ("forearms", "R_arm", "L_arm", "torso", "legs"):     # hole 11: limp canopy / strap may touch any link
        a[g] = list(a.get(g, [])) + [CAN, STRAP]
    a["legs"] = list(a["legs"]) + [U, RUN]                        # allowed: the shaft resting on a thigh
    return K.check_allowed_contacts(a)(ctx)


def gate(eid, what):
    return K.gate_event(eid, what)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E3"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6"),
         ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The umbrella is closed and strapped in a person-like time", 4,
         K.check_time_band("E1", "E6", TIME_FULL, TIME_ZERO, what="closing and strapping")),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(U,), reach=(first_side(c), ("onset", "E1"), "E1"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Sliding hand", "The runner is slid down in one smooth movement", 4, check_m5,
         gate=gate("E3", "collapsed"), gate_label="E3"),
    Item("M6", "motion", "Hand", "The reach to the umbrella is one smooth movement", 5,
         lambda c: K.check_smoothness(first_side(c), (("onset", "E1"), "E1"), what="the reach to the umbrella")(c)),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "The umbrella is held by its shaft or handle while the runner slides", 8,
         check_c1, gate=gate("E3", "collapsed"), gate_label="E3"),
    Item("C2", "contact", "Hand", "The snap is pressed between thumb and finger (opt-in hook-and-loop tab: by a hand, any digit / palm)", 7, check_c2,
         gate=gate("E6", "snapped"), gate_label="E6"),
    Item("C3", "contact", "Both hands", "One hand holds the shaft while the other wraps the canopy", 6, check_c3,
         gate=gate("E4", "canopy wrapped"), gate_label="E4"),
    Item("C4", "contact", "All links", "Nothing else is touched", 9, _allowed, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Runner", "The runner is released from its top catch", 6,
         K.check_event("E2", "The runner came off its catch at {t}.", "The runner was never moved by a hand.")),
    Item("X2", "manipulation", "Umbrella", "The umbrella is collapsed by sliding the runner down", 12,
         K.check_event("E3", "Collapsed at {t}.", "The umbrella was not collapsed.")),
    Item("X3", "manipulation", "Canopy", "The canopy is wrapped round the shaft", 9, check_x3,
         gate=gate("E4", "canopy wrapped"), gate_label="E4"),
    Item("X4", "manipulation", "Strap", "The strap is wrapped round the canopy", 6,
         K.check_event("E5", "The strap was wrapped at {t}.", "The strap was not wrapped round.")),
    Item("X5", "manipulation", "Strap", "The strap is snapped closed (the success criterion)", 8,
         K.check_event("E6", "Snapped at {t}.", "The strap was not snapped closed so that it holds.")),
    Item("X6", "manipulation", "Umbrella", "The closed umbrella is set down on the table", 4,
         K.check_event("E7", "Set down closed at {t}.", "The closed umbrella was not set down by hand.")),
]


def build_rubric() -> Rubric:
    return Rubric(task="close_umbrella", title="Close an umbrella and fasten its strap", items=list(ITEMS),
                  events=list(EVENTS))
