"""split_pill rubric (ADL-061; 2026-11-14; PENDING_PHYSICS): tasks/split_pill/source/rubric.md on logs.

100 = Motion 25 + Contact 30 + Manipulation 45. The scene numbers (the cutter's slot, blade line, lid joint, the
tablet's score axis and dividing strength) are read from log.constants (hoigenbench/sim/objects/a5_pill.py). The
thresholds are labelled in source/rubric.md section 5. Mechanism kind M1: the tablet's halves sit on one breakaway
hinge at the score (extra/<pill>_score_*), re-checked here from contacts: the split counts only if, around the frame
the hinge gives way, the cutter's lid (its blade) presses the tablet with >= half the dividing strength, a hand is on
the lid, no body link touches the tablet, and the tablet lies in the V-slot under the blade.

Judgment calls (numbering as source/rubric.md section 6 / text.md "Ambiguities and readings"):
  1. The right hand opens, places and presses; the left may steady the cutter's base.
  2. "Open" = the lid >= 60 deg, a hand on the lid while it opens.
  3. The pill grasp = thumb opposing >= 1 fingertip.
  4. "In the V-slot" = flat on the cutter's base, score up (<= 30 deg), score within 20 deg / 1 mm of the blade line,
     inside the slot box, released.
  5. "Close firmly to split" = the re-checked split (above); press force full <= 25 N on the lid.
  6. End state: the halves in the cutter.
  7. "Original position" = each wrist's t = 0 pose.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180              # chosen (unit conversion)
HOLD_S = 0.2                 # chosen (as drink_water / tv_remote): a grasp or state "held" >= 0.2 s
OPEN_Q = 60 * DEG            # chosen: "open" = the lid >= 60 deg (clears the V-slot for a fingertip and the pill)
SHUT_Q = 15 * DEG            # chosen: "closed onto the pill" = the lid <= 15 deg (the blade meets the tablet at ~8 deg)
LIFT_M = 0.01                # chosen: the 3 mm tablet lifted >= 1 cm off the table
UP_TILT = 30 * DEG           # chosen: "score up" = the tablet's z within 30 deg of the cutter's z
ALIGN = 20 * DEG             # chosen: the score within 20 deg of the blade's line
LINE_TOL = 0.001             # chosen: the score line within 1 mm of the blade's plane (the blade must meet the score)
SPLIT_FRAC = 0.5             # chosen: the blade force near the split >= 0.5 x the dividing strength (60 Hz sampling of a
                             # ~ms event; the law decides at 2 ms)
SPLIT_WIN_S = 0.1            # chosen: the re-check window around the split frame
PRESS_FULL, PRESS_ZERO = 40.0, 80.0     # chosen (task v3): peak hand force on the lid; the v3
                                        # tablet (Naftopidil OD 75 mg, 10.1 x 4.1 mm, inferred 46.2 N) needs 22-33 N
                                        # on the lid (press rig, lever 1.71); full ~1.5 x the nominal 27 N as v1 (25 N
                                        # for 16 N); hand pill splitters split 100-220 N unscored tablets (Woerdenbag 2022)
TIME_FULL, TIME_ZERO = 20.0, 40.0       # estimate / chosen (M4): ~2 s open + 4 s pick + 4 s place + 2 s press + 2 s return
PUSH_FULL, PUSH_ZERO = 0.01, 0.03       # chosen: the tablet moves <= 1 cm before the pinch closes (no pushing it around)
STEADY_FULL, STEADY_ZERO = 0.01, 0.03   # chosen: the cutter slides <= 1 cm during place-and-press (M3)
STEADY_TILT = 10 * DEG       # chosen: ... and tilts <= 10 deg
MIN_FINGERS = 1              # chosen: thumb opposing >= 1 fingertip (tip pinch)
TOUCH_FULL_S, TOUCH_ZERO_S = 0.05, 0.3  # chosen: finger contact on the placed pill before the split (C6)
PILL_TOUCH_N = 0.0005        # chosen: tablet-support contact threshold, ~1/4 of the 0.2 g tablet's 2 mN weight (the kit's
                             # 0.01 N object threshold is 5x its weight)


# ---- scene ---------------------------------------------------------------------------------------------------------
class Scene:
    def __init__(self, C: dict):
        objs = C["objects"]
        self.pill = next(k for k, v in objs.items() if v.get("kind") == "scored_tablet")
        self.cut = next(k for k, v in objs.items() if v.get("kind") == "pill_cutter")
        P, Cu = objs[self.pill], objs[self.cut]
        self.score_axis = np.asarray(P["score_axis_local"], float)
        self.apex = np.asarray(P["score"]["apex_local"], float)
        self.F_div = float(P["score"]["F_divide_N"])
        self.break_x = float(P["score"]["law"]["break_x"])
        self.lid = Cu["lid"]["entity"]
        self.slot_c = np.asarray(Cu["slot"]["centre_local"], float)
        self.slot_axis = np.asarray(Cu["slot"]["axis_local"], float)
        self.slot_hx, self.slot_hy = float(Cu["slot"]["half_x"]), float(Cu["slot"]["half_y"])
        self.blade_x = float(Cu["blade"]["x_local"])
        self.z_T = float(C["table"]["z_top"])


def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))


def ents(ctx, name):
    return K.obj_entities(ctx, name)


def lid_q(ctx) -> np.ndarray:
    s = sc(ctx)
    v = K.extra(ctx, f"{s.cut}_lid_q")
    return np.zeros(ctx.T) if v is None else np.asarray(v, float)


def score_broken(ctx) -> np.ndarray:
    s = sc(ctx)
    v = K.extra(ctx, f"{s.pill}_score_broken")
    return np.zeros(ctx.T, bool) if v is None else np.asarray(v, float) > 0.5


def pill_in_cutter_frame(ctx) -> dict:
    """Per frame, in the cutter's frame: the tablet origin, its up axis, its score axis and the score apex point."""
    def build():
        s = sc(ctx)
        pp, qp = K.obj_pose(ctx, s.pill)
        pc, qc = K.obj_pose(ctx, s.cut)
        o = S.qinvrot(qc, pp - pc)
        up = S.qinvrot(qc, S.qrot(qp, np.broadcast_to([0.0, 0.0, 1.0], pp.shape)))
        ax = S.qinvrot(qc, S.qrot(qp, np.broadcast_to(s.score_axis, pp.shape)))
        apex = S.qinvrot(qc, pp + S.qrot(qp, np.broadcast_to(s.apex, pp.shape)) - pc)
        return {"o": o, "up": up, "ax": ax, "apex": apex}
    return ctx.memo("pill_cf", build)


def in_slot_geom(ctx) -> np.ndarray:
    """The tablet lies flat in the V-slot under the blade, score up and lined up with the blade (no contact terms)."""
    def build():
        s, g = sc(ctx), pill_in_cutter_frame(ctx)
        d = g["o"] - s.slot_c
        inside = (np.abs(d[:, 0]) <= s.slot_hx) & (np.abs(d[:, 1]) <= s.slot_hy) & (np.abs(d[:, 2]) <= 0.003)
        up = g["up"][:, 2] >= np.cos(UP_TILT)
        axn = g["ax"] / np.maximum(np.linalg.norm(g["ax"], axis=1, keepdims=True), 1e-9)
        aligned = np.abs(axn @ s.slot_axis) >= np.cos(ALIGN)
        on_line = np.abs(g["apex"][:, 0] - s.blade_x) <= LINE_TOL
        return inside & up & aligned & on_line
    return ctx.memo("in_slot_geom", build)


def pill_on_cutter(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("pill_on_cut", lambda: K.touching(ctx, ents(ctx, s.pill), [s.cut], threshold=PILL_TOUCH_N)
                    & ~K.touching(ctx, ents(ctx, s.pill), K.support_entities(ctx), threshold=PILL_TOUCH_N))


def hands_off(ctx, obj) -> np.ndarray:
    return ctx.memo(("off", obj), lambda: ~K.touching(ctx, K.body_links(ctx), ents(ctx, obj)))


def pinch(ctx):
    return K.grasped_by(ctx, "R", sc(ctx).pill, min_fingers=MIN_FINGERS)


def hand_on_lid(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("hand_lid", lambda: K.touching(ctx, K.hand("R").links + K.hand("L").links, [s.lid]))


def blade_force(ctx) -> np.ndarray:
    s = sc(ctx)
    return ctx.memo("blade_F", lambda: K.force(ctx, [s.lid], ents(ctx, s.pill)))


def press_force(ctx) -> np.ndarray:
    """CHOICE SPL-1 (AUTHORING s.14 hole 2): the NET force of the hands on the lid along the
    cutter's up axis (records' outward normals out of the lid, towards the hand), so an opposing pinch on the lid adds
    nothing; a press from above reads its full force."""
    def build():
        s, ct = sc(ctx), ctx.ct
        idx = ct.records(K.hand("R").links + K.hand("L").links, [s.lid])
        out = np.zeros(ctx.T)
        if len(idx) == 0:
            return out
        _, qc = K.obj_pose(ctx, s.cut)
        zc = S.qrot(qc, np.broadcast_to([0.0, 0.0, 1.0], (ctx.T, 3)))
        n = ct.outward_normal(idx, s.lid)
        f, F = ct.frame[idx], ct.force_[idx]
        out = np.bincount(f, weights=F * np.sum(n * zc[f], axis=1), minlength=ctx.T)[:ctx.T]
        return np.maximum(out, 0.0)
    return ctx.memo("press_F", build)


# ---- events ----------------------------------------------------------------------------------------------------------
def e1(ctx):
    p, _ = K.link_pose(ctx, K.hand("R").palm)
    return B.first_true(p[:, 2] > sc(ctx).z_T)


def e2(ctx):
    """The lid opened >= OPEN_Q with a hand on the lid at some frame of the opening (from its last closed frame)."""
    q = lid_q(ctx)
    f = B.first_true(q >= OPEN_Q)
    if f is None:
        return None
    closed = np.flatnonzero(q[:f] <= SHUT_Q)
    f0 = int(closed[-1]) if closed.size else 0
    return f if hand_on_lid(ctx)[f0:f + 1].any() else None


def e4(ctx):
    return K.ev(lambda c: K.held_lifted(c, "R", sc(c).pill, LIFT_M, min_fingers=MIN_FINGERS).holds, after="E3")(ctx)


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    s = sc(ctx)
    m = in_slot_geom(ctx) & pill_on_cutter(ctx) & hands_off(ctx, s.pill) & K.still(ctx, s.pill)
    return B.first_held(m, ctx.hz, HOLD_S, f4 + 1)


def e6(ctx):
    f5 = ctx.event("E5")
    if f5 is None:
        return None
    return B.first_true((lid_q(ctx) <= SHUT_Q) & hand_on_lid(ctx), f5 + 1)


def split_check(ctx) -> dict:
    """The first frame the score joint reads broken after E5, and whether the rubric's re-check accepts it."""
    def build():
        s = sc(ctx)
        f5 = ctx.event("E5")
        br = score_broken(ctx)
        if f5 is None:
            f = B.first_true(br)
            return {"frame": f, "ok": False, "why": "the tablet was never placed in the V-slot (E5)"}
        f = B.first_true(br, f5)
        if f is None:
            return {"frame": None, "ok": False, "why": "the tablet's score joint never gave way"}
        w = max(1, int(round(SPLIT_WIN_S * ctx.hz)))
        a, b = max(0, f - w), min(ctx.T, f + w + 1)
        fb = float(blade_force(ctx)[a:b].max())
        lid_ok = bool(hand_on_lid(ctx)[a:b].any())
        clear = bool(hands_off(ctx, s.pill)[a:b].all())
        placed = bool(in_slot_geom(ctx)[a:f + 1].any())
        ok = fb >= SPLIT_FRAC * s.F_div and lid_ok and clear and placed
        why = []
        if fb < SPLIT_FRAC * s.F_div:
            why.append(f"blade force {fb:.1f} N < {SPLIT_FRAC * s.F_div:.1f} N")
        if not lid_ok:
            why.append("no hand on the lid")
        if not clear:
            why.append("a body link touched the tablet")
        if not placed:
            why.append("not in the V-slot under the blade")
        return {"frame": f, "ok": ok, "blade_N": fb, "why": "; ".join(why)}
    return ctx.memo("split", build)


def e7(ctx):
    r = split_check(ctx)
    return r["frame"] if r["ok"] else None


def e8(ctx):
    f7 = ctx.event("E7")
    if f7 is None:
        return None
    s = sc(ctx)
    m = K.home_mask(ctx, "R") & K.home_mask(ctx, "L") & hands_off(ctx, s.cut) & hands_off(ctx, s.pill)
    return B.first_held(m, ctx.hz, HOLD_S, f7 + 1)


EVENTS = [
    Event("E1", "R hand up", e1, "R wrist above the table top"),
    Event("E2", "Lid opened", e2, "the lid >= 60 deg, a hand on the lid during the opening"),
    Event("E3", "R pinches pill", K.ev(lambda c: pinch(c).holds, hold_s=HOLD_S),
          "right thumb opposing >= 1 fingertip on the tablet, held 0.2 s"),
    Event("E4", "Pill lifted", e4, "after E3: the right hand alone holds it >= 1 cm up, off the table"),
    Event("E5", "Pill in the V-slot", e5, "after E4: flat on the cutter's base in the slot, score up and on the blade "
          "line, released, still, 0.2 s"),
    Event("E6", "Lid closed onto the pill", e6, "after E5: the lid <= 15 deg with a hand on it"),
    Event("E7", "Pill split", e7, "after E5: the score joint gives way with the blade pressing >= half the dividing "
          "strength, a hand on the lid, nothing touching the tablet, the tablet in the slot"),
    Event("E8", "Hands home", e8, "after E7: both wrists within 5 cm / 30 deg of their start, hands off, 0.2 s"),
]


# ---- items -----------------------------------------------------------------------------------------------------------
def gate_e5(ctx):
    return ctx.event("E5") is not None, "E5 (pill in the V-slot) not detected"


def check_m3(ctx):
    s = sc(ctx)
    a, b = ctx.event("E5"), ctx.event("E7") or ctx.event("E6")
    if a is None:
        return ItemResult(0.0, {}, "The pill was never placed in the cutter.")
    b = ctx.T - 1 if b is None else b
    p, _ = K.obj_pose(ctx, s.cut)
    d = float(np.linalg.norm(p[a:b + 1, :2] - p[a, :2], axis=1).max())
    tl = float(K.tilt(ctx, s.cut)[a:b + 1].max())
    sc_ = B.ramp(d, STEADY_FULL, STEADY_ZERO) * (1.0 if tl <= STEADY_TILT else 0.5)
    return ItemResult(sc_, {"slide_m": d, "tilt_deg": tl / DEG},
                      f"While the pill was placed and pressed the cutter slid {d * 100:.1f} cm and tilted "
                      f"{tl / DEG:.0f} deg (full credit <= {STEADY_FULL * 100:.0f} cm, 0 at {STEADY_ZERO * 100:.0f} cm; "
                      f"halved past {STEADY_TILT / DEG:.0f} deg).")


def check_c2(ctx):
    f = split_check(ctx)["frame"] if ctx.event("E7") is not None else ctx.event("E6")
    if f is None:
        return ItemResult(0.0, {}, "The lid was never pressed onto the pill.")
    w = int(round(0.5 * ctx.hz))
    # CHOICE SPL-Q1 (AUTHORING 14 hole 24): read on to the let-go (the first frame after the split from which no hand
    # touches the lid for 0.2 s), at least split + 0.5 s, at most E8
    off = B.first_held(~hand_on_lid(ctx), ctx.hz, 0.2, f + 1)
    b = max(f + w + 1, (off + 1) if off is not None else ctx.T)
    f8 = ctx.event("E8")
    if f8 is not None:
        b = min(b, max(f8 + 1, f + w + 1))
    pk = float(press_force(ctx)[max(0, f - w):b].max())
    return ItemResult(B.ramp(pk, PRESS_FULL, PRESS_ZERO), {"peak_N": pk},
                      f"Peak hand force on the lid from the press to the let-go: {pk:.1f} N (full credit <= {PRESS_FULL:g} N, the "
                      f"v3 tablet needs ~22-33 N on the lid; 0 at {PRESS_ZERO:g} N).")


def check_c3(ctx):
    s = sc(ctx)
    f = ctx.event("E3")
    if f is None:
        return ItemResult(0.0, {}, "No pinch on the pill (E3 not detected).")
    p, _ = K.obj_pose(ctx, s.pill)
    d = float(np.linalg.norm(p[:f + 1, :2] - p[0, :2], axis=1).max())
    return ItemResult(B.ramp(d, PUSH_FULL, PUSH_ZERO), {"moved_m": d},
                      f"The pill moved {d * 100:.1f} cm on the table before the pinch closed (full credit <= "
                      f"{PUSH_FULL * 100:.0f} cm, 0 at {PUSH_ZERO * 100:.0f} cm).")


def check_c4(ctx):
    s = sc(ctx)
    a, b = ctx.event("E3"), ctx.event("E5")
    if a is None:
        return ItemResult(0.0, {}, "The pill was never pinched.")
    b = ctx.T - 1 if b is None else b
    bad = float((~K.only_hand_touches(ctx, "R", s.pill)[a:b + 1]).mean())
    return ItemResult(B.ramp(bad, 0.02, 0.20), {"bad_frac": bad},
                      f"Another body part touched the pill on {bad:.0%} of frames between the pinch and the placement "
                      "(full credit <= 2 %, 0 at 20 %).")


def check_c6(ctx):
    s = sc(ctx)
    a = ctx.event("E5")
    if a is None:
        return ItemResult(0.0, {}, "The pill was never placed in the cutter.")
    b = ctx.event("E7")
    b = ctx.T - 1 if b is None else b
    tt = float((~hands_off(ctx, s.pill)[a:b + 1]).sum()) / ctx.hz
    return ItemResult(B.ramp(tt, TOUCH_FULL_S, TOUCH_ZERO_S), {"touch_s": tt},
                      f"Fingers touched the placed pill for {tt:.2f} s until the split (full credit <= "
                      f"{TOUCH_FULL_S:g} s, 0 at {TOUCH_ZERO_S:g} s): only the blade should split it.")


def _ev_item(eid, done, missing):
    return K.check_event(eid, done, missing)


def check_x4(ctx):
    r = split_check(ctx)
    if r["ok"]:
        return ItemResult(1.0, {"frame": r["frame"], "blade_N": r["blade_N"]},
                          f"The pill split under the blade at {ctx.fmt_t(r['frame'])} (blade force {r['blade_N']:.1f} N; "
                          f"dividing strength {sc(ctx).F_div:.1f} N).")
    if r["frame"] is not None:
        return ItemResult(0.0, r, f"The score joint gave way at {ctx.fmt_t(r['frame'])} but the split is not accepted: "
                          f"{r['why']}.")
    return ItemResult(0.0, r, f"The pill was not split: {r['why']}.")


def check_x5(ctx):
    s = sc(ctx)
    g = pill_in_cutter_frame(ctx)
    d = g["o"][-1] - s.slot_c
    inside = bool((abs(d[0]) <= 0.012) & (abs(d[1]) <= 0.012) & (d[2] <= 0.006) & (d[2] >= -0.004))
    on = bool(pill_on_cutter(ctx)[-1])
    off = bool(hands_off(ctx, s.pill)[-1])
    score = 0.5 * (inside and on) + 0.5 * (inside and on and off and bool(score_broken(ctx)[-1]))
    return ItemResult(score, {"inside": inside, "on_cutter": on, "untouched": off},
                      f"At the end the halves are {'inside' if inside and on else 'not inside'} the cutter, "
                      f"{'untouched' if off else 'still touched'}.")


def _allowed(ctx):
    s = sc(ctx)
    a = dict(K.ALLOWED_SEATED)
    a["R_hand"] = ents(ctx, s.pill) + ents(ctx, s.cut) + ["table:top"]
    a["L_hand"] = ents(ctx, s.cut) + ["table:top"]
    return K.check_allowed_contacts(a)(ctx)


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4, K.check_order(
        [("E1", "<", "E2"), ("E1", "<", "E3"), ("E2", "<", "E5"), ("E3", "<", "E4"), ("E4", "<", "E5"),
         ("E5", "<", "E6"), ("E5", "<", "E7"), ("E7", "<", "E8")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Cutter", "The cutter stays put while the pill is placed and pressed", 4, check_m3,
         gate=gate_e5, gate_label="E5"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E8", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The right hand reaches for the cutter", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility(objects=("pill", "cutter"), reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M7", "motion", "R hand", "The right hand returns to the lap", 3, K.check_home("R"),
         gate=K.gate_event("E7", "pill split"), gate_label="E7"),
    Item("M8", "motion", "L hand", "The left hand returns to (or stays on) the lap", 2, K.check_home("L"),
         gate=K.gate_event("E7", "pill split"), gate_label="E7"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "A tip pinch on the pill from pickup to placement", 6,
         K.check_predicate(pinch, "E4", "E5", at="E3", what="the pinch")),
    Item("C2", "contact", "Hands", "The lid is pressed with a person-like force", 5, check_c2,
         gate=K.gate_event("E6", "lid closed onto the pill"), gate_label="E6"),
    Item("C3", "contact", "R hand", "The pill is not pushed around before the pinch", 4, check_c3,
         gate=K.gate_event("E3", "pill pinched"), gate_label="E3"),
    Item("C4", "contact", "R hand", "Only the right hand handles the pill", 4, check_c4,
         gate=K.gate_event("E3", "pill pinched"), gate_label="E3"),
    Item("C5", "contact", "All links", "Nothing else is touched", 5, _allowed, multiplier="progress"),
    Item("C6", "contact", "Hands", "Fingers stay off the placed pill until it splits", 6, check_c6, gate=gate_e5,
         gate_label="E5"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Cutter", "The cutter is opened", 5,
         _ev_item("E2", "The lid was opened by hand at {t}.", "The lid was not opened by hand to >= 60 deg.")),
    Item("X2", "manipulation", "Pill", "The pill is picked up", 6,
         _ev_item("E4", "The right hand lifted the pill at {t}.", "The pill was not picked up by the right hand.")),
    Item("X3", "manipulation", "Pill", "The pill lies in the V-slot, score up, lined up with the blade", 10,
         _ev_item("E5", "The pill was set in the V-slot under the blade at {t}.",
                  "The pill never lay in the V-slot, score up and lined up with the blade.")),
    Item("X4", "manipulation", "Pill", "The pill is split by closing the cutter (the success criterion)", 18, check_x4),
    Item("X5", "manipulation", "Pill", "End state: both halves inside the cutter, released", 6, check_x5,
         gate=K.gate_event("E7", "pill split"), gate_label="E7"),
]


def build_rubric() -> Rubric:
    return Rubric(task="split_pill", title="Split a pill with a pill cutter", items=list(ITEMS), events=list(EVENTS))
