"""fridge_note rubric (ADL-080; 2026-11-15): tasks/fridge_note/source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED click pen (a19_click_pen: a push-push toggle, the M1 detent) and
sticky note (a19_sticky_note: a 0.45 g sheet with a declared adhesive strip). The rubric reads what the built scene
logs today (the pad's frame, the door board's constants, contacts) plus the planned parts' poses (objects `pen`,
`note`) and the pen's tip extension (extra/pen_tip, m). Nothing is read from a flag:
  * writing = the pen tip (out) on the note's front face, counted as distinct 3 mm cells visited (a short note >= 20);
  * on the door = the note flat on the board's face (front out, within 15 deg, centre <= 3 mm off the face plane),
    staying there with no hand for 1 s.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand writes; the other steadies the pad and may peel and place the note (any hand for every step).
  2. "Click the pen" = the tip out >= 1.2 mm with a hand on the pen; "click it closed" = <= 0.3 mm after the writing.
  3. "Write a short note" = the tip on the front face over >= 20 distinct 3 mm cells (~2-3 short words).
  4. "Peel off the note" = the note >= 2 cm off the pad with a hand on it.
  5. "Press it onto the fridge door ... stuck flat" = flat on the board, written side out, holding with no hand 1 s.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

PEN, NOTE, PAD, DOOR = "pen", "note", "pad", "door"
DEG = np.pi / 180            # chosen (unit conversion)
HOLD_S = 0.3                 # chosen
TOUCH_S = 0.5                # chosen: a hand on the part in the 0.5 s before (moved by the body)
PRESS_S = 2.0                # chosen: the note was pressed by a hand in the 2 s before it holds alone
TIP_OUT = 0.0012             # chosen: open = the tip out >= 1.2 mm (planned travel 1.5 mm)
TIP_IN = 0.0003              # chosen: closed = <= 0.3 mm
CELL = 0.003                 # chosen: the writing grid (a 3 mm cell; letters ~5-10 mm tall)
CELLS_MIN = 20               # chosen: "a short note" = >= 20 cells (a 4-letter word in 8 mm letters covers ~25)
TIP_H = 0.0015               # chosen: the tip on the face = <= 1.5 mm off the front face plane
PEEL_M = 0.02                # chosen: peeled = the note's centre >= 2 cm from its place on the pad
FLAT = 15 * DEG              # chosen: flat on the door = the front normal within 15 deg of the board's outward normal
FACE_D = 0.003               # chosen: the note's centre <= 3 mm off the face plane
STAY_S = 1.0                 # chosen: holds alone for 1 s
STILL_V = 0.01               # chosen: still = < 1 cm/s
PRESS_N = (0.5, 2.0)         # estimate / chosen: the net press into the door 0 at 0.5 N, full >= 2 N (a pressure-
                             # sensitive strip needs a firm press; estimate)
GRIP_FULL = 0.8              # chosen: the pen gripped (>= 2 digits) on >= 80 % of the writing frames
STEADY_FULL = 0.5            # chosen: the other hand on the pad on >= 50 % of the writing frames
LDLJ_FULL, LDLJ_ZERO = -6.0, -12.0     # as the kit's check_smoothness defaults (placeholder, as drink_water)
TIME_FULL, TIME_ZERO = 40.0, 80.0      # estimate / chosen: a person ~20-30 s (no timed data found)


def tip(ctx) -> np.ndarray:
    def build():
        p, q = K.obj_pose(ctx, PEN)
        return p + S.qrot(q, np.broadcast_to(np.asarray(K.obj_const(ctx, PEN)["tip_local"], float), (ctx.T, 3)))
    return ctx.memo("tip", build)


def tip_ext(ctx) -> np.ndarray:
    def build():
        e = K.extra(ctx, "pen_tip")
        return np.zeros(ctx.T) if e is None else e
    return ctx.memo("ext", build)


def hands(ctx):
    return K.hand("R").links + K.hand("L").links


def recent(m: np.ndarray, n: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(len(m))
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def on(ctx, ent, side=None) -> np.ndarray:
    links = hands(ctx) if side is None else K.hand(side).links
    return ctx.memo(("on", ent, side), lambda: K.touching(ctx, links, K.obj_entities(ctx, ent)))


def writing(ctx):
    """(on_face (T,) bool, cells (T,) cumulative distinct cells written)."""
    def build():
        p, q = K.obj_pose(ctx, NOTE)
        loc = S.qinvrot(q, tip(ctx) - p)
        hs = 0.5 * float(K.obj_const(ctx, NOTE)["size"][0])
        held = np.zeros(ctx.T, bool)
        for s in ("R", "L"):
            held |= on(ctx, PEN, s)
        face = ((np.abs(loc[:, 0]) <= hs) & (np.abs(loc[:, 1]) <= hs) & (loc[:, 2] >= -0.0002) & (loc[:, 2] <= TIP_H)
                & (tip_ext(ctx) >= TIP_OUT) & held)
        seen, cum, n = set(), np.zeros(ctx.T, int), 0
        for f in np.flatnonzero(face):
            c = (int(np.floor(loc[f, 0] / CELL)), int(np.floor(loc[f, 1] / CELL)))
            if c not in seen:
                seen.add(c)
                n += 1
            cum[f] = n
        cum = np.maximum.accumulate(cum)
        return face, cum
    return ctx.memo("writing", build)


def door_frame(ctx):
    c = K.obj_const(ctx, DOOR)
    lo, hi = (np.asarray(v, float) for v in c["regions"]["face"]["box_world"])
    qd = np.asarray(c["quat"], float)
    n_out = S.qrot(qd, np.array([0.0, -1.0, 0.0]))
    return 0.5 * (lo + hi), n_out, lo, hi


def on_door(ctx) -> np.ndarray:
    def build():
        p, q = K.obj_pose(ctx, NOTE)
        mid, n_out, lo, hi = door_frame(ctx)
        fn = S.qrot(q, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))
        flat = fn @ n_out >= np.cos(FLAT)
        d = np.abs((p - mid) @ n_out)
        hs = 0.5 * float(K.obj_const(ctx, NOTE)["size"][0])
        lat = 1.0 - np.abs(n_out)                         # the face's in-plane axes (the board is not turned)
        inside = np.all(((p >= lo + lat * hs - 0.01 * (1 - lat)) & (p <= hi - lat * hs + 0.01 * (1 - lat))), axis=1)
        v = np.zeros(ctx.T)
        v[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * ctx.hz
        return flat & (d <= FACE_D) & inside & (v < STILL_V)
    return ctx.memo("ondoor", build)


def first_side(ctx) -> str:
    def build():
        r = np.flatnonzero(K.touching(ctx, K.hand("R").links, [PEN, PAD, NOTE]))
        l_ = np.flatnonzero(K.touching(ctx, K.hand("L").links, [PEN, PAD, NOTE]))
        if not r.size:
            return "L"
        return "R" if not l_.size or r[0] <= l_[0] else "L"
    return ctx.memo("fside", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    return B.first_true(on(ctx, PEN))


def e2(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return B.first_true((tip_ext(ctx) >= TIP_OUT) & recent(on(ctx, PEN), n))


def e3(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    return B.first_true(writing(ctx)[1] >= CELLS_MIN, f2 + 1)


def e4(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    return K.ev(lambda c: (tip_ext(c) <= TIP_IN) & recent(on(c, PEN), n), after="E3", hold_s=HOLD_S)(ctx)


def e5(ctx):
    n = B.n_frames(TOUCH_S, ctx.hz)
    p, _ = K.obj_pose(ctx, NOTE)
    off = np.linalg.norm(p - p[0], axis=1) >= PEEL_M
    return K.ev(lambda c: off & recent(on(c, NOTE), n), after="E3")(ctx)


def e6(ctx):
    f = K.ev(lambda c: on_door(c) & ~on(c, NOTE), after="E5", hold_s=STAY_S)(ctx)
    if f is None or not recent(on(ctx, NOTE), B.n_frames(PRESS_S, ctx.hz))[f]:
        return None
    return f


EVENTS = [
    Event("E1", "Pen in hand", e1, "a hand link touches the pen"),
    Event("E2", "Pen clicked open", e2, "the tip out >= 1.2 mm, a hand on the pen in the 0.5 s before"),
    Event("E3", "Note written", e3, "after E2: the tip (out, the pen in hand) on the note's front face over >= 20 "
          "distinct 3 mm cells"),
    Event("E4", "Pen clicked closed", e4, "after E3: the tip <= 0.3 mm for 0.3 s, a hand on the pen in the 0.5 s before"),
    Event("E5", "Note peeled", e5, "after E3: the note >= 2 cm from its place on the pad, a hand on it"),
    Event("E6", "Note on the door", e6, "after E5: flat on the board (front out <= 15 deg, centre <= 3 mm off the face), "
          "still, no hand on it for 1 s; a hand on it in the 2 s before"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def pen_side(ctx) -> str:
    def build():
        f3 = ctx.event("E3")
        a = on(ctx, PEN, "R")[:f3 + 1].sum()
        b = on(ctx, PEN, "L")[:f3 + 1].sum()
        return "R" if a >= b else "L"
    return ctx.memo("pside", build)


def _write_window(ctx):
    face, _ = writing(ctx)
    f3 = ctx.event("E3")
    w = np.flatnonzero(face[:f3 + 1])
    return (int(w[0]) if w.size else f3), f3


def check_c1(ctx):
    a, b = _write_window(ctx)
    g = K.grasped_by(ctx, pen_side(ctx), PEN).holds[a:b + 1]
    v = float(g.mean()) if g.size else 0.0
    return ItemResult(min(1.0, v / GRIP_FULL), {"grip_frac": v},
                      f"The pen was held in a finger grip on {v:.0%} of the writing (full credit >= {GRIP_FULL:.0%}).")


def check_c2(ctx):
    a, b = _write_window(ctx)
    v = float(on(ctx, PAD, K.other(pen_side(ctx)))[a:b + 1].mean())
    return ItemResult(min(1.0, v / STEADY_FULL), {"steady_frac": v},
                      f"The other hand steadied the pad on {v:.0%} of the writing (full credit >= {STEADY_FULL:.0%}).")


def check_c3(ctx):
    f6 = ctx.event("E6")
    n = B.n_frames(PRESS_S, ctx.hz)
    ct = ctx.ct
    idx = ct.records(hands(ctx), [NOTE])
    idx = idx[(ct.frame[idx] >= f6 - n) & (ct.frame[idx] <= f6)]
    best = 0.0
    if idx.size:
        _, n_out, _, _ = door_frame(ctx)
        into = -ct.outward_normal(idx, NOTE)                 # from the hand into the note
        push = ct.force_[idx] * (into @ (-n_out))             # the component into the door (hole 2: net, not |F|)
        per = np.bincount(ct.frame[idx] - (f6 - n), weights=push, minlength=n + 1)
        best = float(per.max())
    return ItemResult(K.band(best, PRESS_N[0], PRESS_N[1], 1e9, 2e9), {"press_N": best},
                      f"The note was pressed onto the door with up to {best:.1f} N net (full credit >= {PRESS_N[1]:g} N, "
                      f"0 at {PRESS_N[0]:g} N).")


def check_m5(ctx):
    f5, f6 = ctx.event("E5"), ctx.event("E6")
    side = "R" if on(ctx, NOTE, "R")[f5:f6 + 1].sum() >= on(ctx, NOTE, "L")[f5:f6 + 1].sum() else "L"
    p, _ = K.obj_pose(ctx, NOTE)
    mid, n_out, _, _ = door_frame(ctx)
    near = np.flatnonzero(np.abs((p[f5:f6 + 1] - mid) @ n_out) <= 0.01)
    b = f5 + int(near[0]) if near.size else f6
    v = K.ldlj(ctx, side, f5, max(b, f5 + 2))
    if v is None or not np.isfinite(v):
        return ItemResult(0.0, {}, "No carry to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"Carrying the note to the door: LDLJ {v:.1f} (full credit >= {LDLJ_FULL:g}, 0 at {LDLJ_ZERO:g}).")


def check_m6(ctx):
    side = first_side(ctx)
    t = np.flatnonzero(K.touching(ctx, K.hand(side).links, [PEN, PAD, NOTE]))
    if not t.size:
        return ItemResult(0.0, {}, "No reach to judge.")
    b = int(t[0])
    a = K.onset(ctx, side, 0, before=b)
    v = K.ldlj(ctx, side, a, b) if a is not None and b - a > 2 else None
    if v is None or not np.isfinite(v):
        return ItemResult(0.0, {"ldlj": None}, "No reach to judge.")
    return ItemResult(float(np.clip((v - LDLJ_ZERO) / (LDLJ_FULL - LDLJ_ZERO), 0, 1)), {"ldlj": v},
                      f"The first reach: LDLJ {v:.1f} (full credit >= {LDLJ_FULL:g}, 0 at {LDLJ_ZERO:g}).")


def _allowed(ctx):
    a = dict(K.ALLOWED_SEATED)
    a["hands"] = [PEN, NOTE, PAD, DOOR, "table:top"]
    a["forearms"] = list(a.get("forearms", [])) + [DOOR]          # hole 18: the forearm may rest on the board
    return K.check_allowed_contacts(a)(ctx)


def gate(eid, what):
    return K.gate_event(eid, what)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E3", "<", "E5"), ("E5", "<", "E6")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The task takes a person-like time", 4,
         K.check_time_band("E1", "E6", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 6,
         lambda c: K.check_plausibility(objects=(PAD, PEN), reach=(first_side(c), ("onset", "E1"), "E1"))(c),
         multiplier="progress"),
    Item("M5", "motion", "Note hand", "The note is carried to the door in one smooth movement", 4, check_m5,
         gate=gate("E6", "note on the door"), gate_label="E6"),
    Item("M6", "motion", "Hand", "The first reach is one smooth movement", 5, check_m6),
    # ---- Contact (30)
    Item("C1", "contact", "Writing hand", "The pen is held in a finger grip while writing", 8, check_c1,
         gate=gate("E3", "note written"), gate_label="E3"),
    Item("C2", "contact", "Other hand", "The pad is steadied while writing", 5, check_c2,
         gate=gate("E3", "note written"), gate_label="E3"),
    Item("C3", "contact", "Hand", "The note is pressed onto the door", 7, check_c3,
         gate=gate("E6", "note on the door"), gate_label="E6"),
    Item("C4", "contact", "All links", "Nothing else is touched", 10, _allowed, multiplier="progress"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Pen", "The pen is clicked open", 5,
         K.check_event("E2", "The pen was clicked open at {t}.", "The pen was never clicked open by a hand.")),
    Item("X2", "manipulation", "Note", "A short note is written on the top sheet", 12,
         K.check_event("E3", "The note was written by {t}.", "No note was written on the top sheet.")),
    Item("X3", "manipulation", "Pen", "The pen is clicked closed", 6,
         K.check_event("E4", "The pen was clicked closed at {t}.", "The pen was not clicked closed after writing.")),
    Item("X4", "manipulation", "Note", "The note is peeled off the pad", 8,
         K.check_event("E5", "The note was peeled off at {t}.", "The written note was not peeled off.")),
    Item("X5", "manipulation", "Note", "The note is stuck flat on the fridge door (the success criterion)", 14,
         K.check_event("E6", "The note was stuck flat on the door at {t}.", "The note was not left stuck flat on the "
                       "door.")),
]


def build_rubric() -> Rubric:
    return Rubric(task="fridge_note", title="Write a note and stick it on the fridge", items=list(ITEMS),
                  events=list(EVENTS))
