"""toothpaste_brush rubric (ADL-003; 2026-11-15): tasks/toothpaste_brush/source/rubric.md on logs.

STATUS implemented (task v2: the squeeze is built, e6_paste_tube, 12 particles); was pending_physics: written against the planned lumped squeeze (sprung plates in the tube body ->
passive internal coupling -> piston; paste particles pushed out of the nozzle; contact physics after it), which is not
built yet. The rubric reads what the built scene logs today (the brush's and the tube's frames, extra/tube_q = the
flip lid's angle, contacts, the holder cup's constants) plus the planned paste particles (particles (T, 30, 3),
particle entity `paste`). The paste on the brush is never read from a flag: it is the number of particles resting on
the bristles in the brush's own frame (catalog part `bristles`).

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand holds the brush; the other works the tube.
  2. "Remove the toothbrush from the holder" = its handle end out of the cup, a hand on the brush.
  3. "Flip open the cap" = the lid >= 60 deg open with a hand on it in the 0.5 s before.
  4. "Squeeze a pea-sized amount onto the bristles" = >= 3 particles resting on the bristles for 0.3 s with a hand on
     the tube body in the 1 s before; the amount is scored against 3-15 particles (pea ~ 6).
  5. "Snap the cap closed" = <= 5 deg for 0.2 s after the paste, a hand on the lid (no snap is modelled), or the lid
     pressed shut on the table by the hand holding the tube (task v4); the contact touches the lid
     while it is still open (task v5).
  6. "Toothbrush bristles-up" = the brush held with its bristle normal within 30 deg of up and the paste still on it
     for 1 s; the tube set down on the table.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

BRUSH, TUBE, LID, CUP, PASTE = "brush", "tube", "tube_part", "cup", "paste"
DEG = np.pi / 180            # chosen (unit conversion)
HOLD_S = 0.3                 # chosen (as drink_water)
SHUT_HOLD_S = 0.2            # chosen
TOUCH_S = 0.5                # chosen: "a hand on it in the 0.5 s before" (moved by the body)
SQUEEZE_S = 1.0              # chosen: a hand on the tube body in the 1 s before the paste lands
LID_OPEN = 60 * DEG          # chosen (the built lid opens to 150 deg)
LID_SHUT = 5 * DEG           # chosen (no snap modelled)
BR_END = (-0.095, 0.0, 0.0065)   # derived: the handle's end in the brush frame (catalog toothbrush, handle capsule)
OUT_DZ = 0.01                # chosen: out of the cup = the handle end 1 cm above the rim, or outside its radius
ON_UP = 0.012                # chosen: paste counted up to 12 mm above the bristle tops (a 4 mm bead stacked 3 high)
ON_TOL = (0.003, 0.004)      # chosen: 3 mm along and 4 mm across the bristle field (a bead overhangs the edge)
REST_V = 0.03                # chosen: a particle rests on the brush when it moves < 3 cm/s in the brush frame
N_MIN = 3                    # chosen: "paste on the bristles" = >= 3 particles (0.13 g)
PEA = (1, 3, 15, 30)         # chosen: full 3-15 particles (0.13-0.66 g; a pea-sized 0.25 g ~ 6), 0 at 1 / 30
                             # (pea-size 0.25 g: consumer / dental guidance, U)
UP_TOL = 30 * DEG            # chosen: bristles-up = the bristle normal within 30 deg of up
READY_S = 1.0                # chosen: the ready pose held 1 s
SET_DZ = 0.01                # chosen: the tube back within 1 cm of its rest height (lying on the table)
LAND_S = 0.1                 # chosen: a hand on the tube within 0.1 s of touchdown (set down, not dropped)
GRIP_FULL = 0.8              # chosen: brush gripped on >= 80 % of the frames from E1 to E6; the tube gripped on >= 80 %
                             # of the squeeze second
SQ_N = (30.0, 60.0)          # estimate / chosen: the summed hand force on the tube full <= 30 N, 0 at 60 N (paste flows
                             # from ~6 N, the planned onset; a hard crush overflows)
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # as the kit's check_smoothness defaults (placeholder, drink_water CHOICE 7)
TIME_FULL, TIME_ZERO = 20.0, 40.0      # estimate / chosen: a person ~8-12 s (no timed data found)


def particles(ctx) -> np.ndarray:
    return ctx.memo("P", lambda: np.asarray(ctx.log.arrays["particles"], np.float64).reshape(ctx.T, -1, 3))


def bristles(ctx):
    parts = K.obj_const(ctx, BRUSH).get("catalog_parts") or []
    for p in parts:
        if p.get("name") == "bristles":
            return np.asarray(p["pos"], float), np.asarray(p["size"], float)
    return np.array([0.0815, 0.008, 0.0065]), np.array([0.0125, 0.0055, 0.0055])    # the catalog's numbers


def on_bristles(ctx) -> np.ndarray:
    """(T,) number of particles resting on the bristles (brush frame)."""
    def build():
        P = particles(ctx)
        p, q = K.obj_pose(ctx, BRUSH)
        T, n, _ = P.shape
        loc = S.qinvrot(np.repeat(q, n, 0), (P - p[:, None, :]).reshape(-1, 3)).reshape(T, n, 3)
        c, s = bristles(ctx)
        top = c[1] + s[1]
        inside = ((np.abs(loc[..., 0] - c[0]) <= s[0] + ON_TOL[0]) & (np.abs(loc[..., 2] - c[2]) <= s[2] + ON_TOL[1])
                  & (loc[..., 1] >= top - 0.002) & (loc[..., 1] <= top + ON_UP))
        v = np.zeros((T, n))
        v[1:] = np.linalg.norm(np.diff(loc, axis=0), axis=2) * ctx.hz
        v[0] = v[1] if T > 1 else 0.0
        return (inside & (v < REST_V) & ~in_tube(ctx)).sum(axis=1)
    return ctx.memo("onb", build)


def in_tube(ctx) -> np.ndarray:
    """(T, n) particle still inside the tube (its aabb in the tube frame, nozzle included). CHOICE TB-Q1 (AUTHORING
    14 hole 22): paste still in the nozzle held on the bristles is not on the bristles."""
    def build():
        P = particles(ctx)
        p, q = K.obj_pose(ctx, TUBE)
        T, n, _ = P.shape
        lo, hi = (np.asarray(v, float) for v in K.obj_const(ctx, TUBE)["aabb"])
        loc = S.qinvrot(np.repeat(q, n, 0), (P - p[:, None, :]).reshape(-1, 3)).reshape(T, n, 3)
        return np.all((loc >= lo) & (loc <= hi), axis=-1)
    return ctx.memo("Q15.intube", build)


def q_lid(ctx) -> np.ndarray:
    def build():
        q = K.extra(ctx, "tube_q")
        return np.zeros(ctx.T) if q is None else q
    return ctx.memo("q", build)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def recent(m: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(len(m))
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def on(ctx, ents, side=None) -> np.ndarray:
    links = hands(ctx) if side is None else K.hand(side).links
    ents = [ents] if isinstance(ents, str) else list(ents)
    return ctx.memo(("on", tuple(ents), side), lambda: K.touching(ctx, links, ents))


def side_of(ctx, ents, lo, hi) -> str:
    a = on(ctx, ents, "R")[lo:hi + 1].sum()
    b = on(ctx, ents, "L")[lo:hi + 1].sum()
    return "R" if a >= b else "L"


def bristles_up(ctx) -> np.ndarray:
    def build():
        _, q = K.obj_pose(ctx, BRUSH)
        n = S.qrot(q, np.broadcast_to([0.0, 1.0, 0.0], (ctx.T, 3)))
        return n[:, 2] >= np.cos(UP_TOL)
    return ctx.memo("up", build)


def brush_out(ctx) -> np.ndarray:
    def build():
        p, q = K.obj_pose(ctx, BRUSH)
        e = p + S.qrot(q, np.broadcast_to(np.asarray(BR_END), (ctx.T, 3)))
        c = K.obj_const(ctx, CUP)
        cp = np.asarray(c["pos"], float)
        rad = np.hypot(e[:, 0] - cp[0], e[:, 1] - cp[1])
        return (e[:, 2] > float(c["rim_z_world"]) + OUT_DZ) | (rad > float(c["radius"]) + 0.01)
    return ctx.memo("out", build)


def first_side(ctx) -> str:
    def build():
        r = np.flatnonzero(on(ctx, [BRUSH, TUBE, LID], "R"))
        l_ = np.flatnonzero(on(ctx, [BRUSH, TUBE, LID], "L"))
        if not r.size:
            return "L"
        return "R" if not l_.size or r[0] <= l_[0] else "L"
    return ctx.memo("fside", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return B.first_true(brush_out(ctx) & recent(on(ctx, BRUSH), n))


def e2(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return B.first_true((q_lid(ctx) >= LID_OPEN) & recent(on(ctx, LID), n))


def e3(ctx):
    f1, f2 = ctx.event("E1"), ctx.event("E2")
    if f1 is None or f2 is None:
        return None
    n = B.n_frames(SQUEEZE_S, ctx.hz)
    m = (on_bristles(ctx) >= N_MIN) & recent(on(ctx, TUBE), n)
    return B.first_held(m, ctx.hz, HOLD_S, max(f1, f2) + 1)


def lid_pressed(ctx) -> np.ndarray:
    """(T,) the lid pressed shut on the table by the hand that holds the tube (task v4): a support (furniture)
    touches the lid while a hand touches the tube body."""
    return ctx.memo("lid_pressed", lambda: K.touching(ctx, list(K.support_entities(ctx)), [LID]) & on(ctx, TUBE))


def e4(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    # a hand on the lid, or (task v4) the lid pressed shut on the table with a hand on the tube: either way an
    # external contact closes it (the lid never closes by itself: dry hinge friction); lid_ghost still fails.
    # Task v5: the contact must touch the lid while it is still OPEN (> LID_SHUT). Without this, the stand-up
    # tube's set-down (E5: on its cap, in the hand) put the table on an already-closed lid and credited a lid that closed
    # with nothing on it (fake lid_ghost_close: 100.0 on v4, E4 None on v3).
    closing = (on(ctx, LID) | lid_pressed(ctx)) & (q_lid(ctx) > LID_SHUT)
    return K.ev(lambda c: (q_lid(c) <= LID_SHUT) & recent(closing, n), after="E3", hold_s=SHUT_HOLD_S)(ctx)


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    p, _ = K.obj_pose(ctx, TUBE)
    down = np.abs(p[:, 2] - p[0, 2]) <= SET_DZ
    f = K.ev(lambda c: down & ~on(c, [TUBE, LID]), after="E4", hold_s=0.5)(ctx)
    if f is None:
        return None
    nl = np.flatnonzero(~down[:f + 1])
    td = int(nl[-1]) + 1 if nl.size else 0
    return f if recent(on(ctx, [TUBE, LID]), B.n_frames(LAND_S, ctx.hz))[td] else None   # hole 7: not dropped


def _gripped_brush(ctx) -> np.ndarray:
    def build():
        g = np.zeros(ctx.T, bool)
        for s in ("R", "L"):
            g |= K.grasped_by(ctx, s, BRUSH).holds
        return g
    return ctx.memo("gb", build)


def e6(ctx):
    return K.ev(lambda c: _gripped_brush(c) & bristles_up(c) & (on_bristles(c) >= N_MIN), after="E4",
                hold_s=READY_S)(ctx)


EVENTS = [
    Event("E1", "Brush out of the cup", e1, "the brush's handle end 1 cm above the cup's rim or outside it, a hand on "
          "the brush in the 0.5 s before"),
    Event("E2", "Cap open", e2, "the flip lid >= 60 deg open, a hand on the lid in the 0.5 s before"),
    Event("E3", "Paste on the bristles", e3, "after E1 and E2: >= 3 paste particles resting on the bristles (brush "
          "frame) for 0.3 s, a hand on the tube body in the 1 s before"),
    Event("E4", "Cap closed", e4, "after E3: the lid <= 5 deg for 0.2 s, a hand on the lid (or the lid pressed on the "
          "table with a hand on the tube, task v4) while it was still open, in the 0.5 s before"),
    Event("E5", "Tube set down", e5, "after E4: the tube back on the table (<= 1 cm from its rest height), no hand on it "
          "for 0.5 s, arrived in the hand"),
    Event("E6", "Ready", e6, "after E4: the brush gripped, bristles up (<= 30 deg), >= 3 particles on it, for 1 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def brush_side(ctx) -> str:
    def build():
        f1 = ctx.event("E1")
        return side_of(ctx, BRUSH, max(0, f1 - 30), f1)
    return ctx.memo("bside", build)


def tube_side(ctx) -> str:
    def build():
        f3 = ctx.event("E3")
        n = B.n_frames(SQUEEZE_S, ctx.hz)
        return side_of(ctx, TUBE, max(0, f3 - n), f3)
    return ctx.memo("tside", build)


def check_x4(ctx):
    k = int(on_bristles(ctx)[ctx.event("E3"):].max())         # the most paste resting on the bristles after E3
    return ItemResult(K.band(k, *PEA), {"particles": k},
                      f"{k} paste particles on the bristles ({k * 0.044:.2f} g; full credit {PEA[1]}-{PEA[2]}, 0 at "
                      f"{PEA[0]} / {PEA[3]}; a pea-sized amount ~6).")


def check_c1(ctx):
    a, b = ctx.event("E1"), ctx.event("E6") or (ctx.T - 1)
    g = K.grasped_by(ctx, brush_side(ctx), BRUSH).holds[a:b + 1]
    v = float(g.mean()) if g.size else 0.0
    return ItemResult(min(1.0, v / GRIP_FULL), {"grip_frac": v},
                      f"The brush was gripped on {v:.0%} of the frames from taking it out to the ready pose (full "
                      f"credit >= {GRIP_FULL:.0%}).")


def check_c2(ctx):
    f3 = ctx.event("E3")
    n = B.n_frames(SQUEEZE_S, ctx.hz)
    s = tube_side(ctx)
    w = slice(max(0, f3 - n), f3 + 1)
    g = float(K.grasped_by(ctx, s, TUBE).holds[w].mean())
    # CHOICE TB-Q2 (AUTHORING 14 hole 24): the crush check reads on past E3 while the hand still holds the tube, to
    # the cap closed (E4; the end of the log if never closed)
    f4 = ctx.event("E4")
    wf = slice(max(0, f3 - n), (f4 + 1) if f4 is not None else ctx.T)
    fmax = float(K.force(ctx, K.hand(s).links, [TUBE])[wf].max())       # magnitude sum: a squeeze / crush check
    sc = min(1.0, g / GRIP_FULL) * K.band(fmax, -1.0, -1.0, SQ_N[0], SQ_N[1])
    return ItemResult(sc, {"grip_frac": g, "force_max_N": fmax},
                      f"The tube was squeezed in a grip on {g:.0%} of the second before the paste landed (full credit "
                      f">= {GRIP_FULL:.0%}), hand force up to {fmax:.0f} N until the cap closed (full credit <= {SQ_N[0]:.0f} N, 0 at "
                      f"{SQ_N[1]:.0f} N).")


def check_c3(ctx):
    f2 = ctx.event("E2")
    n = B.n_frames(TOUCH_S, ctx.hz)
    tips = [K.hand(s).fingers[fg][-1] for s in ("R", "L") for fg in K.hand(s).fingers]
    tip = bool(K.touching(ctx, tips, [LID])[max(0, f2 - n):f2 + 1].any())
    return ItemResult(1.0 if tip else 0.3, {"digit_tip": tip},
                      "The cap was flipped by a thumb or finger tip." if tip else "The cap was opened without a digit "
                      "tip (palm or another part).")


def _slide_out(ctx):
    side = brush_side(ctx)
    f1 = ctx.event("E1")
    g = np.flatnonzero(on(ctx, BRUSH, side)[:f1 + 1])
    return side, (int(g[0]) if g.size else f1), f1


def check_m5(ctx):
    side, a, b = _slide_out(ctx)
    v = K.ldlj(ctx, side, a, max(b, a + 2))
    if v is None or not np.isfinite(v):
        return ItemResult(0.0, {}, "No withdrawal to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"Taking the brush out: LDLJ {v:.1f} (full credit >= {LDLJ_FULL:g}, 0 at {LDLJ_ZERO:g}).")


def check_m6(ctx):
    side = first_side(ctx)
    t = np.flatnonzero(on(ctx, [BRUSH, TUBE, LID], side))
    if not t.size:
        return ItemResult(0.0, {}, "No reach to judge.")
    b = int(t[0])
    a = K.onset(ctx, side, 0, before=b)
    v = K.ldlj(ctx, side, a, b) if a is not None and b - a > 2 else None
    if v is None or not np.isfinite(v):
        return ItemResult(0.0, {"ldlj": None}, "No reach to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"The first reach (onset to the first touch): LDLJ {v:.1f} (full credit >= {LDLJ_FULL:g}, 0 at "
                      f"{LDLJ_ZERO:g}).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [BRUSH, TUBE, LID, CUP, "table:top"]                     # paste on the hands is a mess: not allowed
    return K.check_allowed_contacts(a)(ctx)


def gate(eid, what):
    return K.gate_event(eid, what)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E3"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The task takes a person-like time", 4,
         K.check_time_band("E1", "E6", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(BRUSH, TUBE), reach=(first_side(c), ("onset", "E1"), "E1"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Brush hand", "The brush is drawn out of the cup in one smooth movement", 4, check_m5,
         gate=gate("E1", "brush out"), gate_label="E1"),
    Item("M6", "motion", "Hand", "The first reach is one smooth movement", 5, check_m6),
    # ---- Contact (30)
    Item("C1", "contact", "Brush hand", "The brush is held in a grip", 7, check_c1, gate=gate("E1", "brush out"),
         gate_label="E1"),
    Item("C2", "contact", "Tube hand", "The tube is squeezed in a grip, not crushed", 8, check_c2,
         gate=gate("E3", "paste on"), gate_label="E3"),
    Item("C3", "contact", "Hand", "The cap is flipped open with a thumb or fingertip", 6, check_c3,
         gate=gate("E2", "cap open"), gate_label="E2"),
    Item("C4", "contact", "All links", "Nothing else is touched (no paste on the hands)", 9, _allowed,
         multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Brush", "The toothbrush is taken out of the holder", 6,
         K.check_event("E1", "The brush was out of the cup at {t}.", "The brush was never taken out of the cup.")),
    Item("X2", "manipulation", "Cap", "The cap is flipped open", 6,
         K.check_event("E2", "The cap was opened at {t}.", "The cap was never opened by a hand.")),
    Item("X3", "manipulation", "Paste", "Toothpaste is squeezed onto the bristles (the success criterion)", 14,
         K.check_event("E3", "Paste on the bristles at {t}.", "No paste came to rest on the bristles.")),
    Item("X4", "manipulation", "Paste", "A pea-sized amount", 5, check_x4, gate=gate("E3", "paste on"),
         gate_label="E3"),
    Item("X5", "manipulation", "Cap", "The cap is closed after the paste", 7,
         K.check_event("E4", "The cap was closed at {t}.", "The cap was not closed after the paste.")),
    Item("X6", "manipulation", "Tube", "The tube is set back down", 3,
         K.check_event("E5", "The tube was set down at {t}.", "The tube was not set down by hand.")),
    Item("X7", "manipulation", "Brush", "The brush is held bristles-up with the paste on it", 4,
         K.check_event("E6", "Ready, bristles up, at {t}.", "The brush was not held bristles-up with the paste on.")),
]


def build_rubric() -> Rubric:
    return Rubric(task="toothpaste_brush", title="Put toothpaste on a toothbrush", items=list(ITEMS),
                  events=list(EVENTS))
