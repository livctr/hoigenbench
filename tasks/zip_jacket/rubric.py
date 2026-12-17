"""zip_jacket rubric (ADL-044 "Zip up a jacket"; 2026-11-15): source/rubric.md on logs.

STATUS pending_physics: written against the PLANNED jacket (a27_zip_jacket: two cloth_graded front panels lying open on
the table, each edge carrying a chain of rigid zipper teeth; the retainer box and the slider on the box tape, the
insertion pin on the pin tape). The rubric reads the planned builder's logged object frames (zip_box, zip_slider,
zip_pin) and tooth chains (extra/zip_box_teeth, extra/zip_pin_teeth: K x 3 link centres each, index 0 at the hem), and
contacts. Nothing is read from a flag:
  * pin seated = the pin's bottom end inside the box's pin cavity (box frame, constants zipper.seat_local / seat_tol);
  * slider travel = the index of the box-tape tooth nearest the slider / (K - 1) (0 at the box, 1 at the top stop);
  * joined = a tooth pair k whose two link centres are within JOIN_D (interlocked teeth), counted below the slider;
  * zipped to the collar = pin seated, travel >= TOP_FRAC and >= TOP_FRAC of the pairs joined.

100 = Motion 25 + Contact 30 + Manipulation 45. Thresholds are labelled in source/rubric.md section 5.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. Either hand inserts the pin, holds the bottom and pulls the slider (the ADL names no hand); the hands may swap.
  2. "Insert the pin into the slider box" = the pin's end seated in the box (E2), put there while a hand held the pin.
  3. "Hold the bottom of the zipper steady" = the other hand on the box, the pin or the tapes within 5 cm of the box
     for most of the first quarter of the pull (C1, a manner item: it never gates the chain).
  4. "Pull the slider up to the collar" = slider travel >= 95 % with >= 95 % of the teeth joined (E4), pulled by a hand
     holding the slider (C2).
  5. The zipped jacket is let go of and the hands come back (E5, E6; the episode's end state, not in the ADL text).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import cloth as CL
from hoigenbench.taskkit import rubric as K

BOX, SLIDER, PIN = "zip_box", "zip_slider", "zip_pin"
TAPE_BOX, TAPE_PIN = "zip_tape_box", "zip_tape_pin"
JACKET = ("jacket_left", "jacket_right")
ZIP_ENTS = [BOX, SLIDER, PIN, TAPE_BOX, TAPE_PIN, *JACKET]
HOLD_S = 0.3                 # chosen: a state must last 0.3 s
TOUCH_S = 0.5                # chosen: "a hand on the part in the 0.5 s before" (moved by the body)
JOIN_D = 0.005               # chosen: an interlocked tooth pair's link centres are <= 5 mm apart (teeth ~5 mm wide on a
                             # #5 zipper, U); an open pair lies >= 2 cm apart
START_FRAC = 0.10            # chosen: zipping has begun once the slider has travelled 10 % (4 cm)
BEHIND_FRAC = 0.80           # chosen: >= 80 % of the pairs below the slider joined while it travels (E3)
TOP_FRAC = 0.95              # chosen: "to the collar" = travel and joined pairs >= 95 % (the top 2 cm may stay open)
HOLD_NEAR = 0.05             # chosen: "the bottom" = the box, the pin, or a tape / panel contact within 5 cm of the box
EARLY_FRAC = 0.25            # chosen: the bottom is held during the first quarter of the pull (where it matters)
STEADY_FULL, STEADY_ZERO = 0.8, 0.3    # chosen: share of that window with the bottom held
PULL_HELD_FULL, PULL_HELD_ZERO = 0.8, 0.3   # chosen: share of the slider's travel made while a hand holds the slider
PULL_FULL, PULL_ZERO = 18.6, 37.2      # derived (CHOICE ZJ-1): the SUMMED hand normal force on the slider of a
                                       # person-like pinch = grip / load band 4.5-6.2 (AUTHORING 7.4) x the slider's
                                       # drag (planned slider_drag_N 3, estimate; re-derive from the rig-measured drag
                                       # law): full <= 6.2 x 3 N; 0 at 2x (chosen, as before)
STALL_V = 0.01               # chosen: the slider "stalls" below 1 cm/s between 10 % and 90 % of its travel
STALL_FULL, STALL_ZERO = 0.10, 0.40    # chosen: share of that stretch spent stalled (stop-go pulling, roadmap s.3)
MOVE_FULL, MOVE_ZERO = 0.05, 0.15      # chosen: the box (hem) and the top stop (collar) drift <= 5 cm (full), 15 cm (0)
RELEASE_S = 0.5              # chosen (AUTHORING 14 hole 9): no hand on the zipper / jacket for 0.5 s
TIME_FULL, TIME_ZERO = 20.0, 45.0      # estimate: a person zips a jacket lying in front of them in ~6-10 s (no timed
                                       # data found); 0 at ~5x


class Scene:
    def __init__(self, C):
        z = C["objects"]["zipper"]
        self.K = int(z["K"])
        self.seat = np.asarray(z["seat_local"], float)
        self.tol = np.asarray(z["seat_tol"], float)
        self.pin_end = np.asarray(z["pin_end_local"], float)


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def _teeth(ctx, key):
    a = ctx.log.arrays.get(f"extra/{key}")
    if a is None:
        raise KeyError(f"no extra/{key} in the log")
    return np.asarray(a, np.float64).reshape(ctx.T, -1, 3)


def hands(ctx) -> list[str]:
    return list(K.hand("R").links) + list(K.hand("L").links)


def pin_seated(ctx) -> np.ndarray:
    def build():
        s = sc(ctx)
        pb, qb = K.obj_pose(ctx, BOX)
        pp, qp = K.obj_pose(ctx, PIN)
        end = pp + S.qrot(qp, np.broadcast_to(s.pin_end, pp.shape))
        L = S.qinvrot(qb, end - pb) - s.seat
        return (np.abs(L[:, 0]) <= s.tol[0]) & (L[:, 1] <= s.tol[1]) & (np.abs(L[:, 2]) <= s.tol[2])
    return ctx.memo("pin_seated", build)


def travel(ctx) -> np.ndarray:
    """(T,) slider travel fraction along the box tape (0 at the box, 1 at the top stop)."""
    def build():
        A = _teeth(ctx, "zip_box_teeth")
        ps, _ = K.obj_pose(ctx, SLIDER)
        k = np.argmin(np.linalg.norm(A - ps[:, None, :], axis=-1), axis=1)
        return k / max(1, A.shape[1] - 1)
    return ctx.memo("travel", build)


def joined(ctx) -> np.ndarray:
    """(T, K) tooth pair k interlocked (link centres within JOIN_D)."""
    def build():
        A, P = _teeth(ctx, "zip_box_teeth"), _teeth(ctx, "zip_pin_teeth")
        return np.linalg.norm(A - P, axis=-1) <= JOIN_D
    return ctx.memo("joined", build)


def joined_frac(ctx) -> np.ndarray:
    return ctx.memo("jfrac", lambda: joined(ctx).mean(axis=1))


def behind_frac(ctx) -> np.ndarray:
    """(T,) share of the pairs below the slider that are joined."""
    def build():
        J = joined(ctx)
        n = np.maximum(1, np.round(travel(ctx) * (J.shape[1] - 1)).astype(int))
        idx = np.arange(J.shape[1])[None, :]
        below = idx < n[:, None]
        return (J & below).sum(1) / below.sum(1)
    return ctx.memo("behind", build)


def zipped(ctx) -> np.ndarray:
    return ctx.memo("zipped", lambda: pin_seated(ctx) & (travel(ctx) >= TOP_FRAC) & (joined_frac(ctx) >= TOP_FRAC))


def touched(ctx, ent) -> np.ndarray:
    return ctx.memo(("touch", ent), lambda: ctx.ct.c(hands(ctx), ent))


def recent(ctx, m: np.ndarray) -> np.ndarray:
    """(T,) m was true within the last TOUCH_S."""
    w = max(1, int(round(TOUCH_S * ctx.hz)))
    c = np.cumsum(np.r_[0, m.astype(int)])
    i = np.arange(len(m))
    return (c[i + 1] - c[np.maximum(0, i + 1 - w)]) > 0


def slider_held(ctx, side: str | None = None) -> np.ndarray:
    sides = ("R", "L") if side is None else (side,)
    return ctx.memo(("sheld", side), lambda: np.logical_or.reduce([CL.holds(ctx, h, SLIDER) for h in sides]))


def slider_hand(ctx) -> str | None:
    tr = travel(ctx)
    best, side = -1.0, None
    for h in ("R", "L"):
        m = slider_held(ctx, h)
        d = float(np.clip(np.diff(tr), 0, None)[m[1:]].sum())
        if d > best:
            best, side = d, h
    return side if best > 0 else None


def hands_off(ctx) -> np.ndarray:
    return ctx.memo("off", lambda: ~ctx.ct.c(hands(ctx), ZIP_ENTS))


# ---- events --------------------------------------------------------------------------------------------------------
def e1(ctx):
    c = [x for x in (K.onset(ctx, "R", 0), K.onset(ctx, "L", 0)) if x is not None]
    return min(c) if c else None


def e2(ctx):
    m = pin_seated(ctx) & recent(ctx, touched(ctx, PIN))
    f = B.first_held(m, ctx.hz, HOLD_S, 0)
    if f is None or pin_seated(ctx)[:f + 1].all():      # seated from the start: never inserted
        return None
    return f


def e3(ctx):
    st = ctx.event("E2")
    if st is None:
        return None
    m = pin_seated(ctx) & (travel(ctx) >= START_FRAC) & (behind_frac(ctx) >= BEHIND_FRAC) & recent(ctx, slider_held(ctx))
    return B.first_true(m, st)


def e4(ctx):
    st = ctx.event("E3")
    return None if st is None else B.first_held(zipped(ctx), ctx.hz, HOLD_S, st)


def e5(ctx):
    st = ctx.event("E4")
    if st is None:
        return None
    return B.first_held(zipped(ctx) & hands_off(ctx), ctx.hz, RELEASE_S, st)


def e6(ctx):
    st = ctx.event("E5")
    if st is None:
        return None
    return B.first_true(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), st)


# ---- items ---------------------------------------------------------------------------------------------------------
def _pull_window(ctx, lo: float, hi: float):
    st = ctx.event("E2")
    if st is None:
        return None
    tr = travel(ctx)
    a = B.first_true(tr > lo, st)
    b = B.first_true(tr >= hi, st if a is None else a)
    if a is None or b is None or b <= a:
        return None
    return a, b


def check_steady(ctx) -> ItemResult:
    w = _pull_window(ctx, 0.0, EARLY_FRAC)
    if w is None:
        return ItemResult(0.0, {}, f"The slider never travelled the first {EARLY_FRAC:.0%} with the pin seated.")
    a, b = w
    sh = slider_hand(ctx)
    other = [h for h in ("R", "L") if h != sh] if sh else ["R", "L"]
    links = [l for h in other for l in K.hand(h).links]
    ct = ctx.ct
    m = ct.c(links, [BOX, PIN])
    pb, _ = K.obj_pose(ctx, BOX)
    for ent in (TAPE_BOX, TAPE_PIN, *JACKET):
        idx = ct.records(links, [ent])
        if len(idx):
            fr = ct.frame[idx]
            near = np.linalg.norm(ct.point_[idx] - pb[fr], axis=1) <= HOLD_NEAR
            mm = np.zeros(ctx.T, bool)
            mm[fr[near]] = True
            m = m | mm
    share = float(m[a:b + 1].mean())
    return ItemResult(B.ramp(share, STEADY_FULL, STEADY_ZERO), {"share": share, "window": [a, b]},
                      f"The other hand held the bottom of the zipper on {share:.0%} of the first {EARLY_FRAC:.0%} of the "
                      f"pull (full credit >= {STEADY_FULL:.0%}, 0 at {STEADY_ZERO:.0%}).")


def check_pull_held(ctx) -> ItemResult:
    st = ctx.event("E2")
    if st is None:
        return ItemResult(0.0, {}, "The pin was never seated: no pull to judge.")
    d = np.clip(np.diff(travel(ctx)), 0, None)
    d[:st] = 0
    tot = float(d.sum())
    if tot <= 0:
        return ItemResult(0.0, {}, "The slider never moved up after the pin was seated.")
    share = float(d[slider_held(ctx)[1:]].sum() / tot)
    return ItemResult(B.ramp(share, PULL_HELD_FULL, PULL_HELD_ZERO), {"share": share},
                      f"{share:.0%} of the slider's travel was made with a hand holding the slider (full credit >= "
                      f"{PULL_HELD_FULL:.0%}, 0 at {PULL_HELD_ZERO:.0%}).")


def check_pull_force(ctx) -> ItemResult:
    # CHOICE ZJ-1: read while the slider is pulled (it moves > STALL_V, +-0.1 s, between E2 and E4 or the end),
    # so a hand holding the box with the slider resting on it while the pin goes in is not judged as the pull
    f = ctx.ct.force(hands(ctx), [SLIDER])
    ps, _ = K.obj_pose(ctx, SLIDER)
    mv = np.zeros(len(f), bool)
    mv[1:] = np.linalg.norm(np.diff(ps, axis=0), axis=1) * ctx.hz > STALL_V
    pad = B.n_frames(0.1, ctx.hz)
    mv = np.convolve(mv.astype(float), np.ones(2 * pad + 1), mode="same") > 0
    st, en = ctx.event("E2"), ctx.event("E4")
    win = np.zeros(len(f), bool)
    if st is not None:
        win[st:(en + 1 if en is not None else len(f))] = True
    sel = win & mv
    if en is not None:       # CHOICE ZJ-Q2 (AUTHORING 14 hole 24): from the collar on, read to the let-go (E5), moving or not
        f5 = ctx.event("E5")
        sel[en:(f5 + 1 if f5 is not None else len(f))] = True
    f = f[sel]
    pk = float(f.max()) if len(f) else 0.0
    return ItemResult(B.ramp(pk, PULL_FULL, PULL_ZERO), {"peak_N": pk},
                      f"Peak hand force on the slider: {pk:.1f} N (full credit <= {PULL_FULL:.0f} N, 0 at "
                      f"{PULL_ZERO:.0f} N).")


def check_stall(ctx) -> ItemResult:
    w = _pull_window(ctx, 0.10, 0.90)
    if w is None:
        return ItemResult(0.0, {}, "The slider never ran from 10 % to 90 % of its travel.")
    a, b = w
    ps, _ = K.obj_pose(ctx, SLIDER)
    v = np.linalg.norm(np.diff(ps, axis=0), axis=1) * ctx.hz
    share = float((v[a:b] < STALL_V).mean())
    return ItemResult(B.ramp(share, STALL_FULL, STALL_ZERO), {"stalled": share},
                      f"The slider stalled (< {STALL_V * 100:.0f} cm/s) on {share:.0%} of its run from 10 % to 90 % "
                      f"(full credit <= {STALL_FULL:.0%}, 0 at {STALL_ZERO:.0%}).")


def check_seated_pin(ctx) -> ItemResult:
    f = ctx.event("E2")
    if f is not None:
        return ItemResult(1.0, {"E2": f}, f"The pin was seated in the box at {ctx.fmt_t(f)}.")
    return ItemResult(0.0, {}, "The pin was never seated in the box by a hand.")


def check_joined(ctx) -> ItemResult:
    st = ctx.event("E2")
    if st is None:
        return ItemResult(0.0, {}, "The pin was never seated: no teeth can join.")
    jf = joined_frac(ctx) * pin_seated(ctx)
    pk = float(jf[st:].max())
    return ItemResult(B.ramp(pk, TOP_FRAC, START_FRAC), {"max_joined": pk},
                      f"Up to {pk:.0%} of the teeth were joined with the pin seated (full credit >= {TOP_FRAC:.0%}, 0 at "
                      f"{START_FRAC:.0%}).")


def _drift(ctx) -> float:
    A = _teeth(ctx, "zip_box_teeth")
    pb, _ = K.obj_pose(ctx, BOX)
    d_box = np.linalg.norm(pb - pb[0], axis=1).max()
    d_top = np.linalg.norm(A[:, -1] - A[0, -1], axis=1).max()
    return float(max(d_box, d_top))


def check_end(ctx) -> ItemResult:
    z = bool(zipped(ctx)[-1])
    off = bool(hands_off(ctx)[-1])
    d = _drift(ctx)
    parts = {"zipped to the collar": float(z), "let go": float(off), "in place": float(d <= MOVE_ZERO)}
    return ItemResult(float(np.mean(list(parts.values()))), parts,
                      f"At the end: zipped to the collar {'yes' if z else 'no'} (travel {travel(ctx)[-1]:.0%}, joined "
                      f"{joined_frac(ctx)[-1]:.0%}), let go {'yes' if off else 'no'}, the jacket moved up to {d * 100:.0f} cm.")


def check_in_place(ctx) -> ItemResult:
    d = _drift(ctx)
    return ItemResult(B.ramp(d, MOVE_FULL, MOVE_ZERO), {"drift_m": d},
                      f"The jacket's hem (the box) and collar (the top stop) moved up to {d * 100:.0f} cm (full credit <= "
                      f"{MOVE_FULL * 100:.0f} cm, 0 at {MOVE_ZERO * 100:.0f} cm).")


def _home_both(ctx) -> ItemResult:
    r = K.check_home("R")(ctx)
    l = K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.evidence, "L": l.evidence}, f"{r.note} {l.note}")


ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [*ZIP_ENTS, "table:top"], "L_hand": [*ZIP_ENTS, "table:top"],
           "forearms": ["table:top", *JACKET]}


def build_rubric() -> Rubric:
    g = K.gate_event
    events = [
        Event("E1", "Movement onset", e1, "a wrist moves > 5 cm/s for 0.1 s"),
        Event("E2", "Pin seated", e2, "the pin's end in the box's cavity for >= 0.3 s, a hand on the pin in the 0.5 s "
              "before (not seated at the start)"),
        Event("E3", "Zipping begun", e3, "after E2: slider travel >= 10 % with the pin seated, >= 80 % of the pairs below "
              "it joined, a hand holding the slider in the 0.5 s before"),
        Event("E4", "Zipped to the collar", e4, "after E3: pin seated, travel >= 95 %, >= 95 % of the pairs joined, "
              ">= 0.3 s"),
        Event("E5", "Let go, zipped", e5, "after E4: still zipped, no hand on the zipper or the jacket for 0.5 s"),
        Event("E6", "Hands home", e6, "after E5: both wrists within 5 cm and 30 deg of their start"),
    ]
    order = [("E1", "<=", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")]
    items = [
        Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(order)),
        Item("M2", "motion", "Body", "The person stays seated", 3, K.check_seated(), multiplier="progress"),
        Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
             K.check_time_band("E1", "E5", TIME_FULL, TIME_ZERO), gate=g("E5"), gate_label="E5"),
        Item("M4", "motion", "Body", "Physically plausible human motion", 5,
             K.check_plausibility(objects=(BOX, SLIDER, PIN), furniture=("table", "chair")), multiplier="progress"),
        Item("M5", "motion", "Hands", "The slider is pulled up in one smooth stroke (no stop-go)", 4, check_stall,
             gate=g("E3"), gate_label="E3"),
        Item("M6", "motion", "Hands", "Both hands return", 5, _home_both, gate=g("E5"), gate_label="E5"),
        Item("C1", "contact", "Hands", "The other hand holds the bottom of the zipper steady", 10, check_steady,
             gate=g("E2"), gate_label="E2"),
        Item("C2", "contact", "Hands", "The slider is pulled by a hand holding it", 6, check_pull_held, gate=g("E2"),
             gate_label="E2"),
        Item("C3", "contact", "All links", "Only the hands touch the zipper and the jacket", 6,
             K.check_allowed_contacts(ALLOWED), multiplier="progress"),
        Item("C4", "contact", "Hands", "A light pull on the slider (no yanking)", 4, check_pull_force, gate=g("E3"),
             gate_label="E3"),
        Item("C5", "contact", "Hands", "The hands let go of the zipped jacket", 4,
             K.check_event("E5", "Let go at {t}.", "The zipped jacket was not let go of (or never zipped)."),
             gate=g("E4"), gate_label="E4"),
        Item("X1", "manipulation", "Zipper", "The pin is inserted into the box", 12, check_seated_pin),
        Item("X2", "manipulation", "Zipper", "The teeth are joined up the zipper", 13, check_joined, gate=g("E2"),
             gate_label="E2"),
        Item("X3", "manipulation", "Zipper", "End state: zipped to the collar and let go (success)", 15, check_end,
             gate=g("E3"), gate_label="E3"),
        Item("X4", "manipulation", "Jacket", "The jacket stays in place on the table", 5, check_in_place,
             multiplier="progress"),
    ]
    return Rubric(task="zip_jacket", title="Zip up a jacket", items=items, events=events)
