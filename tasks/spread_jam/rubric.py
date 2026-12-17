"""spread_jam rubric (ADL-010, PENDING PHYSICS): source/rubric.md implemented on simulation logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The jam is the computed jam film (2026-11-21; task.yaml
jar `k8_jam_film_jar`, hoigenbench/sim/objects/k8_paste.py JamFilmHook): the rubric reads its logged state
extra/jar_jam_* (load_ml on the knife's blade, film cover on the bread, spill_ml, picked_ml; task v2,
2026-11-21; it replaced the planned particle readings). The threaded lid is object / entity "jar_lid"; the drawer
(extra/drawer_q), the knife, the plate and the bread are in the 3.14 scene.
Judgment calls are marked # CHOICE (source/rubric.md section 6). Chain policy: X5 (coverage at the end) and X6 (bread
on the plate at the end) are the ADL's success criteria; manner items never gate an event.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
DRAWER, KNIFE, PLATE, BREAD, JAR, LID, JAM = "drawer", "knife", "plate", "bread", "jar", "jar_lid", "jam"

# ---- thresholds (source/rubric.md section 5) ----------------------------------------------------------------------
DRAWER_OPEN_M = 0.10          # chosen: the drawer pulled out >= 10 cm (the knife lies 16 cm behind its front)
PULL_TOUCH_S = 0.5            # chosen: a hand on the drawer within 0.5 s of the opening
KNIFE_CLEAR_M = 0.02          # chosen: the knife >= 2 cm above the drawer's top, held, off the drawer
LID_OFF_M = 0.02              # chosen: the lid's centre >= 2 cm above the jar's top, or off the jar's footprint
SCOOP_ML = 1.07              # estimate: >= 1.07 mL (~1.4 g) of jam on the blade (task v2: = the old 4 particles x
                              # 0.268 mL, the same jam; extra/jar_jam_load_ml)
FILM_TOL_ML = 0.01            # chosen: ledger round-off allowed in the SJ-Q2 guard (balance_ml is ~1e-9)
COVER_FULL, COVER_ZERO = 0.60, 0.30     # chosen: "most of the top surface" = 60 % of the bread's top area holding
                              # film >= the thin layer (task v2: extra/jar_jam_cover; was 60 % of 5 x 5 cells)
STROKE_MIN_M = 0.02           # chosen: a stroke = the blade-bread contact moving >= 2 cm one way
STROKES_FULL, STROKES_ZERO = 4, 1       # chosen
BREAD_MOVE_FULL, BREAD_MOVE_ZERO = 0.02, 0.06   # chosen: the bread moves <= 2 cm while spread on
SPREAD_BAND = (0.2, 0.5, 5.0, 12.0)     # chosen: median blade-bread force while spreading (N)
BREAD_FORCE_FULL, BREAD_FORCE_ZERO = 10.0, 25.0   # chosen: peak force on the bread (a stand-in for tearing it)
HANDLE_FRAC = 0.9             # chosen: >= 90 % of the knife-hand contacts on the handle half
STEADY_FRAC = 0.7             # chosen: the jar held by the other hand on >= 70 % of the lid-turning frames
SPILL_FULL, SPILL_ZERO = 0.05, 0.25     # chosen: share of the jam lifted from the jar that is spilled (task v2:
                                        # extra/jar_jam_spill_ml / extra/jar_jam_picked_ml; was particles off the plate)
TIME_FULL, TIME_ZERO = 30.0, 60.0       # estimate (no timed spreading study found; drawer + unscrew + scoop + spread
                                        # ~20-30 s) / chosen
HOLD_S = 0.2                  # chosen (kit)
OBJ_TOUCH_N = K.OBJ_TOUCH_N   # chosen (kit)


# ---- helpers -------------------------------------------------------------------------------------------------------
def hands(sides=("R", "L")):
    return [l for s in sides for l in K.hand(s).links]


def recent(mask, n):
    c = np.concatenate([[0], np.cumsum(mask.astype(int))])
    i = np.arange(len(mask))
    return (c[i + 1] - c[np.maximum(0, i + 1 - n)]) > 0


def jam(ctx, key: str) -> np.ndarray:
    """(T,) the computed jam film's logged state extra/jar_jam_<key> (k8_paste.JamFilmHook; task v2)."""
    def build():
        a = K.extra(ctx, f"{JAR}_jam_{key}")
        if a is None:
            raise KeyError(f"log has no extra/{JAR}_jam_{key} (the computed jam film, task.yaml jar k8_jam_film_jar)")
        return a
    return ctx.memo(f"SJ.{key}", build)


def drawer_open(ctx) -> np.ndarray:
    return K.joint_q(ctx, DRAWER) >= DRAWER_OPEN_M


def drawer_top(ctx) -> float:
    c = K.obj_const(ctx, DRAWER)
    return float(c.get("top_z", K.table_top(ctx) + float(c.get("height", 0.20))))


def on_blade(ctx) -> np.ndarray:
    """(T,) mL of jam carried on the knife's blade (both faces; the hook loads it only when the blade's samples leave
    the jar's jam below its surface; task v2)."""
    return jam(ctx, "load_ml")


def coverage(ctx) -> np.ndarray:
    """(T,) share of the bread's top area holding film >= the thin layer (FSANZ 4 g a slice; CHOICE 2 / task v2).
    SJ-Q1 / SJ-Q2 hold in the hook by construction (jam on the blade is never film; film comes only from the blade's
    load, the load only from a dip in the jar). Guard (SJ-Q2 on the ledger): a frame whose film exceeds the jam ever
    lifted on the knife and not still on it or spilled (film > picked - load - spill) counts 0."""
    def build():
        c = jam(ctx, "cover").copy()
        via = jam(ctx, "picked_ml") - jam(ctx, "load_ml") - jam(ctx, "spill_ml")
        bad = jam(ctx, "film_ml") > np.maximum(via, 0.0) + FILM_TOL_ML
        c[bad] = 0.0
        return c
    return ctx.memo("SJ.cover", build)


def knife_held(ctx) -> np.ndarray:
    return K.grasped_by(ctx, "R", KNIFE, min_fingers=1).holds | K.grasped_by(ctx, "L", KNIFE, min_fingers=1).holds


def lid_off(ctx) -> np.ndarray:
    pl, _ = K.obj_pose(ctx, LID)
    pj, _ = K.obj_pose(ctx, JAR)
    top = pj[:, 2] + float(K.obj_const(ctx, JAR)["aabb"][1][2])
    above = pl[:, 2] >= top + LID_OFF_M
    away = np.linalg.norm(pl[:, :2] - pj[:, :2], axis=-1) >= float(K.obj_const(ctx, JAR)["aabb"][1][0]) + 0.01
    return (above | away) & ~K.touching(ctx, LID, JAR, threshold=OBJ_TOUCH_N)


# ---- events --------------------------------------------------------------------------------------------------------
def e2(ctx):
    touch = recent(K.touching(ctx, hands(), K.obj_entities(ctx, DRAWER)), B.n_frames(PULL_TOUCH_S, ctx.hz))
    s0, _ = B.runs(drawer_open(ctx))
    for s in s0:
        if touch[s]:
            return int(s)
    return None


def e3_mask(ctx):
    pk, _ = K.obj_pose(ctx, KNIFE)
    clear = pk[:, 2] >= drawer_top(ctx) + KNIFE_CLEAR_M
    return clear & knife_held(ctx) & ~K.touching(ctx, KNIFE, K.obj_entities(ctx, DRAWER), threshold=OBJ_TOUCH_N)


def e4(ctx):
    """CHOICE 3: the lid off, taken off by a hand (a hand on the lid within 0.5 s of it leaving the jar)."""
    touch = recent(K.touching(ctx, hands(), LID), B.n_frames(0.5, ctx.hz))
    s0, _ = B.runs(lid_off(ctx))
    for s in s0:
        if touch[s]:
            return int(s)
    return None


def e5_mask(ctx):
    pk, _ = K.obj_pose(ctx, KNIFE)
    pj, _ = K.obj_pose(ctx, JAR)
    top = pj[:, 2] + float(K.obj_const(ctx, JAR)["aabb"][1][2])
    return (on_blade(ctx) >= SCOOP_ML) & (pk[:, 2] >= top) & knife_held(ctx)


def e5(ctx):
    a, b = ctx.event("E3"), ctx.event("E4")
    if a is None or b is None:
        return None
    return B.first_true(e5_mask(ctx), max(a, b) + 1)


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    return B.first_true(coverage(ctx) >= COVER_FULL, f5 + 1)


def e7_mask(ctx):
    return K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & ~K.touching(ctx, hands(), KNIFE)


EVENTS = [
    Event("E1", "A hand up", K.ev(lambda c: (K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)) |
                                       (K.link_pose(c, K.hand("L").palm)[0][:, 2] > K.table_top(c))),
          "a wrist above the table top"),
    Event("E2", "Drawer opened", e2, "the drawer reaches >= 10 cm out with a hand on it within 0.5 s"),
    Event("E3", "Knife taken out", K.ev(e3_mask, after="E2"),
          "after E2: the knife held by a hand, >= 2 cm above the drawer's top, off the drawer"),
    Event("E4", "Jar lid off", e4, "the lid >= 2 cm above the jar's top or off its footprint, a hand on it within 0.5 s"),
    Event("E5", "Jam scooped", e5, "after E3 and E4: >= 1.07 mL of jam on the blade, the knife held, above the jar's top"),
    Event("E6", "Jam spread", e6, "after E5: >= 60 % of the bread's top area holds a jam film >= the thin layer"),
    Event("E7", "Hands home, knife down", K.ev(e7_mask, after="E6"),
          "after E6: both wrists home and no hand on the knife"),
]


# ---- checks --------------------------------------------------------------------------------------------------------
def spread_frames(ctx) -> np.ndarray:
    f5 = ctx.event("E5")
    m = K.touching(ctx, KNIFE, BREAD, threshold=OBJ_TOUCH_N)
    if f5 is None:
        return np.zeros(ctx.T, bool)
    m = m.copy()
    m[:f5] = False
    return m


def check_m6(ctx):
    fr = np.flatnonzero(spread_frames(ctx))
    if fr.size < 3:
        return ItemResult(0.0, {}, "No spreading (the blade never on the bread after scooping).")
    pk, _ = K.obj_pose(ctx, KNIFE)
    best = 0
    for x in pk[fr, :2].T:
        n, ext, d = 0, x[0], 0
        for v in x[1:]:
            if d >= 0 and v > ext:
                ext, d = v, 1
            elif d <= 0 and v < ext:
                ext, d = v, -1
            if d == 1 and ext - v >= STROKE_MIN_M:
                n, ext, d = n + 1, v, -1
            elif d == -1 and v - ext >= STROKE_MIN_M:
                n, ext, d = n + 1, v, 1
        best = max(best, n)
    return ItemResult(B.ramp(-best, -STROKES_FULL, -STROKES_ZERO), {"strokes": best},
                      f"{best} spreading stroke(s) of >= 2 cm (full credit >= {STROKES_FULL}, 0 at {STROKES_ZERO}).")


def check_m8(ctx):
    fr = np.flatnonzero(spread_frames(ctx))
    if fr.size == 0:
        return ItemResult(0.0, {}, "No spreading.")
    pb, _ = K.obj_pose(ctx, BREAD)
    d = float(np.linalg.norm(pb[fr, :2] - pb[fr[0], :2], axis=-1).max())
    return ItemResult(B.ramp(d, BREAD_MOVE_FULL, BREAD_MOVE_ZERO), {"bread_moved_m": d},
                      f"While being spread the bread moved {d * 100:.1f} cm (full credit <= "
                      f"{BREAD_MOVE_FULL * 100:.0f} cm, 0 at {BREAD_MOVE_ZERO * 100:.0f} cm).")


def check_c1(ctx):
    """The knife held by its handle (index along the top): the hand's contacts on the knife on its handle half."""
    held = knife_held(ctx)
    if not held.any():
        return ItemResult(0.0, {}, "The knife was never held.")
    pk, qk = K.obj_pose(ctx, KNIFE)
    ct = ctx.ct
    idx = ct.records(hands(), [KNIFE])
    idx = idx[ct.force_[idx] > 0.5]
    if idx.size == 0:
        return ItemResult(0.0, {}, "No hand contact on the knife.")
    f = ct.frame[idx]
    loc = K.S.qinvrot(qk[f], ct.point_[idx] - pk[f])
    on_handle = float((loc[:, 0] < 0.0).mean())
    return ItemResult(B.ramp(-on_handle, -HANDLE_FRAC, -0.5), {"handle_frac": on_handle},
                      f"{on_handle:.0%} of the hand's contacts on the knife are on its handle half (full credit >= "
                      f"{HANDLE_FRAC:.0%}).")


def check_c2(ctx):
    """The jar steadied by the other hand while the lid is turned (frames with a hand on the lid before E4)."""
    f4 = ctx.event("E4")
    if f4 is None:
        return ItemResult(0.0, {}, "The lid never came off.")
    on_lid = {s: K.touching(ctx, K.hand(s).links, LID) for s in ("R", "L")}
    on_jar = {s: K.touching(ctx, K.hand(s).links, JAR) for s in ("R", "L")}
    turn = (on_lid["R"] | on_lid["L"]).copy()
    turn[f4 + 1:] = False
    fr = np.flatnonzero(turn)
    if fr.size == 0:
        return ItemResult(0.0, {}, "No lid-turning frames found.")
    ok = (on_lid["R"] & on_jar["L"] & ~on_lid["L"]) | (on_lid["L"] & on_jar["R"] & ~on_lid["R"])
    fr_ok = float(ok[fr].mean())
    return ItemResult(B.ramp(-fr_ok, -STEADY_FRAC, -0.3), {"steady_frac": fr_ok},
                      f"While the lid was turned the other hand held the jar on {fr_ok:.0%} of frames (full credit >= "
                      f"{STEADY_FRAC:.0%}).")


def check_c4(ctx):
    f = ctx.event("E2")
    if f is None:
        return ItemResult(0.0, {}, "The drawer was never opened by a hand.")
    lo = max(0, f - B.n_frames(PULL_TOUCH_S, ctx.hz))
    pull = [e for e in K.obj_entities(ctx, DRAWER) if e == DRAWER]           # the bar pull's entity = the fixture name
    ok = bool(K.touching(ctx, hands(), pull)[lo:f + 1].any()) if pull else False
    return ItemResult(float(ok), {}, "The drawer was pulled open by its bar handle." if ok else
                      "The drawer was opened without holding its bar handle (pushed by its front or box).")


def check_c5(ctx):
    fr = spread_frames(ctx)
    if not fr.any():
        return ItemResult(0.0, {}, "No spreading.")
    F = float(np.median(K.force(ctx, KNIFE, BREAD)[fr]))
    return ItemResult(K.band(F, *SPREAD_BAND), {"median_N": F},
                      f"Median blade-on-bread force while spreading {F:.1f} N (full credit {SPREAD_BAND[1]:g}-"
                      f"{SPREAD_BAND[2]:g} N).")


def check_c6(ctx):
    F = K.force(ctx, hands() + [KNIFE], BREAD)
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, BREAD_FORCE_FULL, BREAD_FORCE_ZERO), {"peak_N": pk},
                      f"Peak force on the bread {pk:.1f} N (full credit <= {BREAD_FORCE_FULL:g} N, 0 at "
                      f"{BREAD_FORCE_ZERO:g} N: a real slice tears).")


def gate_spread(ctx):
    return bool(spread_frames(ctx).any()), "no spreading"


def check_x5(ctx):
    c = float(coverage(ctx)[-1]) if ctx.event("E5") is not None else 0.0
    return ItemResult(B.ramp(-c, -COVER_FULL, -COVER_ZERO), {"coverage": c},
                      f"At the end jam covers {c:.0%} of the bread's top area (full credit >= {COVER_FULL:.0%}, 0 at "
                      f"{COVER_ZERO:.0%}; counts only jam scooped from the jar with the knife, E5)." )


def check_x6(ctx):
    f = ctx.T - 1
    pb, _ = K.obj_pose(ctx, BREAD)
    pp, _ = K.obj_pose(ctx, PLATE)
    r = float(np.linalg.norm(pb[f, :2] - pp[f, :2]))
    on = bool(K.touching(ctx, BREAD, PLATE, threshold=OBJ_TOUCH_N)[f])
    ok = on and r <= 0.105
    return ItemResult(float(ok), {"centre_off_m": r, "on_plate": on},
                      f"At the end the bread {'rests on the plate' if on else 'is off the plate'}, its centre "
                      f"{r * 100:.1f} cm from the plate's centre (the well is 10.5 cm in radius).")


def check_x7(ctx):
    sp, pk = float(jam(ctx, "spill_ml")[-1]), float(jam(ctx, "picked_ml")[-1])
    fr = sp / max(pk, 1e-9)
    return ItemResult(B.ramp(fr, SPILL_FULL, SPILL_ZERO), {"spilled_frac": fr, "spill_ml": sp, "picked_ml": pk},
                      f"{fr:.0%} of the jam lifted from the jar is spilled ({sp:.2f} of {pk:.2f} mL; full credit <= "
                      f"{SPILL_FULL:.0%}, 0 at {SPILL_ZERO:.0%}).")


ALLOWED = {**K.ALLOWED_SEATED, "hands": [DRAWER, "drawer_drawer", "drawer_mount", KNIFE, PLATE, BREAD, JAR, LID, JAM,
                                          "table:top"]}


def check_m4(ctx):
    return K.check_plausibility([DRAWER, KNIFE, PLATE, BREAD, JAR], reach=("R", ("onset", "E2"), "E2"))(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E5"), ("E4", "<", "E5"), ("E5", "<", "E6"),
                        ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E7", TIME_FULL, TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5, check_m4, multiplier="progress"),
    Item("M5", "motion", "R wrist", "The right hand \"reaches to the drawer\"", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "R hand", "The jam is spread \"with several back-and-forth strokes\"", 3, check_m6,
         gate=gate_spread, gate_label="spreading"),
    Item("M7", "motion", "Hands", "Both hands \"return to the lap\", the knife put down", 3,
         K.check_event("E7", "Both hands home, knife down, at {t}.", "The hands never got home after spreading (E7)."),
         gate=K.gate_event("E6", "jam spread"), gate_label="E6"),
    Item("M8", "motion", "Bread", "The bread is held still while spread", 2, check_m8,
         gate=gate_spread, gate_label="spreading"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The knife is held by its handle", 6, check_c1),
    Item("C2", "contact", "L hand", "The other hand holds the jar steady while the lid is turned", 5, check_c2),
    Item("C3", "contact", "All links", "Only the hands touch the things on the table, nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "R hand", "The drawer is pulled open by its handle", 4, check_c4),
    Item("C5", "contact", "Knife", "The jam is spread with a person-like pressure", 4, check_c5, gate=gate_spread,
         gate_label="spreading"),
    Item("C6", "contact", "Bread", "The bread is not crushed (force cap)", 5, check_c6, gate=gate_spread,
         gate_label="spreading"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Drawer", "The drawer is opened", 4,
         K.check_event("E2", "Drawer opened at {t}.", "The drawer was never opened by a hand (E2).")),
    Item("X2", "manipulation", "Knife", "The butter knife is taken out", 5,
         K.check_event("E3", "Knife taken out at {t}.", "The knife was never taken out of the drawer (E3).")),
    Item("X3", "manipulation", "Jar", "The jam lid is unscrewed and taken off", 6,
         K.check_event("E4", "Lid off at {t}.", "The lid never came off by a hand (E4).")),
    Item("X4", "manipulation", "Knife", "Jam is scooped with the knife", 6,
         K.check_event("E5", "Jam scooped onto the blade at {t}.", "No jam was scooped onto the blade (E5).")),
    Item("X5", "manipulation", "Bread", "End state: jam covers most of the bread's top surface", 16, check_x5),
    Item("X6", "manipulation", "Bread", "End state: the bread is on the plate", 6, check_x6,
         gate=K.gate_event("E5", "jam scooped"), gate_label="E5"),
    Item("X7", "manipulation", "Jam", "The jam is not spilled", 2, check_x7,
         gate=K.gate_event("E5", "jam scooped"), gate_label="E5"),
]


def build_rubric() -> Rubric:
    return Rubric(task="spread_jam", title="Spread jam on bread", items=list(ITEMS), events=list(EVENTS))
