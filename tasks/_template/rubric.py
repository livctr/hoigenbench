"""TEMPLATE rubric (docs/AUTHORING.md section 8): a complete rubric built on hoigenbench.taskkit.rubric (K). Copy and
adapt; every threshold carries its label (calibrated / derived / chosen / placeholder / estimate) and appears in
source/rubric.md's threshold table. The task: seated, the right hand moves a drinking glass onto the placemat area to
its left (text.md).

100 = Motion 25 + Contact 30 + Manipulation 45. Chain policy: X2 (on the placemat, the success criterion) is the
biggest item; X3-X5 are gated on X1 (lifted by the right hand alone); manner items (grip band, path, time, smoothness,
set-down force) score whenever their action happened and never gate an event. Hygiene items take the progress
multiplier; the idle hand and the return are gated, so doing nothing scores 0.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180
GLASS = "glass"

# ---- thresholds (source/rubric.md "Thresholds") --------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
LIFT_M = 0.03                 # chosen (as drink_water E4): lifted = 3 cm over its start, off the table
UPRIGHT_DEG = 15.0            # chosen: "upright" = the glass axis within 15 deg of vertical
PLACEMAT = [[-0.13, 0.17], [0.01, 0.17], [0.01, 0.31], [-0.13, 0.31]]   # estimate: a 14 x 14 cm area 18 cm left of the
                                                                        # glass (text.md: "the placemat on the left")
PLACE_Z = (0.73, 0.76)        # chosen: the glass base within 1 cm of the table top (0.74 m) while on the placemat
TIME_FULL, TIME_ZERO = 10.0, 20.0      # derived (Alt Murphy 2006 reach-grasp-transport-release-return of a glass 6.84 +-
                                       # 1.00 s: mean + 3 SD ~ 10 s) / chosen 20 s
GRIP_BAND = (2.0, 4.5, 6.2, 12.0)      # derived full band 4.5-6.2 (H's grip-load v2: sum of hand normal forces / weight;
                                       # Flanagan & Wing 1997) / chosen 0-points 2.0 and 12.0
SETDOWN_FULL, SETDOWN_ZERO = 10.0, 30.0   # chosen: peak glass-table force at the set-down (5x / 15x its ~2 N weight)
PUSH_FULL, PUSH_ZERO = 0.01, 0.05      # chosen: the glass moves <= 1 cm before the grasp closes (no pushing it around)
TILT_FULL, TILT_ZERO = 20.0, 45.0      # chosen: max tilt while carried (a full glass spills past ~45 deg)

REGION = K.Region(kind="polygon", polygon=PLACEMAT, z=PLACE_Z, name="placemat")
ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [GLASS, "table:top"]}


# ---- predicates ----------------------------------------------------------------------------------------------------
def grasp(ctx):
    return K.grasped_by(ctx, "R", GLASS)


def held_up(ctx):
    return K.held_lifted(ctx, "R", GLASS, LIFT_M).holds


def on_mat(ctx):
    return K.placed(ctx, GLASS, REGION, upright_deg=UPRIGHT_DEG, support="table")


# ---- events --------------------------------------------------------------------------------------------------------
def e5(ctx):
    return K.released(ctx, "R", GLASS, ctx.event("E4"), HOLD_S)


EVENTS = [
    Event("E1", "R hand up", K.ev(lambda c: K.link_pose(c, K.hand("R").palm)[0][:, 2] > K.table_top(c)),
          "R wrist z > table top"),
    Event("E2", "R grasps glass", K.ev(lambda c: grasp(c).holds, hold_s=HOLD_S),
          "thumb (or palm) opposing >= 2 long fingers across the glass, held >= 0.2 s"),
    Event("E3", "Glass lifted", K.ev(held_up, after="E2"), "after E2: the right hand alone holds it >= 3 cm up, off the table"),
    Event("E4", "Glass on the placemat", K.ev(on_mat, after="E3"),
          "after E3: on the table inside the placemat, upright (<= 15 deg), still"),
    Event("E5", "Glass released", e5, "after E4: no right-hand contact for >= 0.2 s"),
    Event("E6", "R hand home", K.ev(lambda c: K.home_mask(c, "R"), after="E5"),
          "after E5: R wrist within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- task-specific checks ------------------------------------------------------------------------------------------
def check_no_push(ctx):
    """Human-likeness (r5 lesson 6): the glass is not pushed around before the hand closes on it."""
    f = ctx.event("E2")
    if f is None:
        return ItemResult(0.0, {}, "No grasp (E2 not detected).")
    p, _ = K.obj_pose(ctx, GLASS)
    d = float(np.linalg.norm(p[:f + 1, :2] - p[0, :2], axis=-1).max())
    return ItemResult(B.ramp(d, PUSH_FULL, PUSH_ZERO), {"moved_m": d},
                      f"Before the grasp closed the glass moved {d * 100:.1f} cm (full credit <= {PUSH_FULL * 100:.0f} cm, "
                      f"0 at {PUSH_ZERO * 100:.0f} cm).")


def check_tilt(ctx):
    sl = ctx.window("E3", "E4")
    if sl is None:
        return ItemResult(0.0, {}, "Never carried (E3 not detected).")
    t = float(np.degrees(K.tilt(ctx, GLASS)[sl].max()))
    return ItemResult(B.ramp(t, TILT_FULL, TILT_ZERO), {"max_tilt_deg": t},
                      f"Largest tilt while carried {t:.0f} deg (full credit <= {TILT_FULL:.0f}, 0 at {TILT_ZERO:.0f}).")


def check_carry(ctx):
    sl = ctx.window("E3", "E4", a_open=True, b_open=True)
    if sl is None:
        return ItemResult(1.0, {}, "Lifted and placed at once (no frames between E3 and E4).")
    held = B.frac(K.grasped_by(ctx, "R", GLASS).holds[sl])
    table = K.carry_touch_frac(ctx, GLASS, "E3", "E4")   # the set-down's own touchdown (settling until E4) excluded
    a, b = held >= 0.95, table <= 0.01
    return ItemResult((a + b) / 2, {"held_frac": held, "support_frac": table},
                      f"Between lift and placement the grasp holds on {held:.0%} of frames (needs 95 %) and the glass "
                      f"touches the table on {table:.1%} before its final touchdown (limit 1 %).")


def end_on_mat(ctx, f):
    return bool(K.in_region(ctx, GLASS, REGION)[f]) and bool(K.tilt(ctx, GLASS)[f] <= UPRIGHT_DEG * DEG)


def end_hands_off(ctx, f):
    return not bool(K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, GLASS))[f])


def end_on_table(ctx, f):
    return bool(K.touching(ctx, K.obj_entities(ctx, GLASS), "table")[f])


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 6,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E5", "<", "E6")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "L hand", "\"The left hand stays resting on the lap\"", 3, K.check_idle_hand("L"),
         gate=K.gate_event("E3", "glass lifted"), gate_label="E3"),
    Item("M4", "motion", "Body", "The whole action takes a person-like time", 3,
         K.check_time_band(("onset", "R", "E2"), "E6", TIME_FULL, TIME_ZERO)),
    Item("M5", "motion", "R wrist", "The hand \"reaches towards the glass\"", 2, K.check_path_ratio("R", "E2")),
    Item("M6", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([GLASS], reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M7", "motion", "R wrist", "The glass is carried in one smooth movement", 2,
         K.check_smoothness("R", ("E3", "E4"), what="the carry")),
    Item("M8", "motion", "R hand", "The right hand \"returns to the lap\"", 2, K.check_home("R"),
         gate=K.gate_event("E5", "glass released"), gate_label="E5"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The glass is grasped and kept in the grasp until it is set down", 8,
         K.check_predicate(grasp, "E3", "E4", at="E2", what="the grasp")),
    Item("C2", "contact", "R hand", "The grip force is person-like", 5, K.check_grip_band("R", GLASS, GRIP_BAND)),
    Item("C3", "contact", "All links", "Only the right hand touches the glass, and nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "R hand", "The right hand \"lets go\" of the glass on the placemat", 4,
         K.check_event("E5", "Released on the placemat at {t}.", "Never released after placing it (E5 not detected).")),
    Item("C5", "contact", "Glass", "The glass is set down gently", 4,
         K.check_force_cap(GLASS, "table", "E4", SETDOWN_FULL, SETDOWN_ZERO, what="glass-table force")),
    Item("C6", "contact", "R hand", "The hand closes on the glass without pushing it around first", 3, check_no_push),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Glass", "The right hand alone picks the glass up", 8,
         K.check_event("E3", "Lifted by the right hand alone at {t}.", "Never lifted by the right hand alone (E3).")),
    Item("X2", "manipulation", "Glass", "The glass ends up upright on the placemat", 15,
         K.check_event("E4", "On the placemat, upright and still, at {t}.", "Never placed upright on the placemat (E4).")),
    Item("X3", "manipulation", "Glass", "The glass stays in the hand from lift to placement", 7, check_carry,
         gate=K.gate_item("X1", what="lifted by the right hand alone"), gate_label="X1"),
    Item("X4", "manipulation", "Scene", "End state: the glass upright on the placemat, on the table, hands off", 10,
         K.check_end_state({"upright on the placemat": end_on_mat, "on the table": end_on_table,
                            "hands off": end_hands_off}),
         gate=K.gate_item("X1", what="lifted by the right hand alone"), gate_label="X1"),
    Item("X5", "manipulation", "Glass", "The glass is carried upright (no tipping)", 5, check_tilt,
         gate=K.gate_item("X1", what="lifted by the right hand alone"), gate_label="X1"),
]


def build_rubric() -> Rubric:
    return Rubric(task="_template", title="Template: move a glass onto the placemat", items=list(ITEMS),
                  events=list(EVENTS))
