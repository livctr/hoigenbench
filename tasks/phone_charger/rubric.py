"""phone_charger rubric (PENDING_PHYSICS): tasks/phone_charger/source/rubric.md on simulation logs,
built on hoigenbench.taskkit.rubric (K). The plug is the PLANNED cord's end (logged object `plug`, constants from
hoigenbench/sim/objects/a2b_devices.plug_const); until the cord exists the rubric runs on fake logs that graft it.

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. "Seated" is computed from poses only: the plug's tip in the port's frame (depth along the port axis, lateral
     offset, axis angle) from the logged phone and plug frames and the phone's port constants. A planned detent
     signal, when the port hook exists, may only cross-check it.
  2. The insertion counts only after the right hand picked the plug up (E3, a grasp: the ADL names it) and lined it up
     (E4), and with a right-hand link on it as it seats (any hand shape; the pinch is C1). A plug pushed across the table
     or a phone shoved onto a resting plug never counts.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
HOST, PLUG = "phone", "plug"

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp or a release held >= 0.2 s
LIFT_M = 0.01                 # chosen: "picked up" = >= 1 cm over its start, off the table
SEAT_FRAC = 0.9               # chosen: seated = the tip >= 90 % of the 6.65 mm insertion depth inside (USB-C spec)
SEAT_LAT_M = 0.001            # chosen: ... within 1 mm of the port axis (the cavity allows 0.6 mm per side)
SEAT_AXIS = 5 * DEG           # chosen: ... and within 5 deg of its direction (the cavity's 0.6 mm play over 6.65 mm
                              # allows ~5 deg)
ALIGN_DEPTH = (-0.010, 0.001)  # chosen: "at the mouth" = the tip from 10 mm in front of the mouth to 1 mm inside
ALIGN_LAT_M = 0.002           # chosen: the tip within 2 mm of the axis there (the 1 mm lead-in + the play)
ALIGN_AXIS = 10 * DEG         # chosen: "orient it": axis within 10 deg ...
ALIGN_WIDTH = 15 * DEG        # chosen: ... and the plug's width along the port's width within 15 deg (either sign)
APPROACH_FULL, APPROACH_ZERO = 10.0, 30.0   # chosen: max axis error over the last 1 cm before the tip enters
FORCE_FULL, FORCE_ZERO = 20.0, 40.0   # derived (USB-C insertion force 5-20 N, USB Type-C spec, U) / chosen 2x
PHONE_MOVE_FULL, PHONE_MOVE_ZERO = 0.01, 0.05   # chosen: the steadied phone moves <= 1 cm (full), 0 at 5 cm
STEADY_FRAC = 0.8             # chosen: the left hand on the phone on >= 80 % of the frames from E4 to E5
TIME_FULL, TIME_ZERO = 12.0, 24.0     # estimate: a person ~5-8 s (no timed source) / chosen 2x

ALLOWED = {**K.ALLOWED_SEATED, "hands": [HOST, PLUG, "cable", "table:top"]}


# ---- port geometry ----------------------------------------------------------------------------------------------------
def port(ctx):
    """Per frame: the port mouth (world), axis (into the host), width axis; the plug tip, axis, width axis; derived
    depth / lateral / angles."""
    def build():
        c = K.obj_const(ctx, HOST)["port"]
        ph, qh = K.obj_pose(ctx, HOST)
        n = len(ph)
        mouth = ph + S.qrot(qh, np.broadcast_to(np.asarray(c["centre_local"], float), (n, 3)))
        ax = S.qrot(qh, np.broadcast_to(np.asarray(c["axis_local"], float), (n, 3)))
        wd = S.qrot(qh, np.broadcast_to(np.asarray(c["width_axis_local"], float), (n, 3)))
        pc = K.obj_const(ctx, PLUG)
        pp, qp = K.obj_pose(ctx, PLUG)
        tip = pp + S.qrot(qp, np.broadcast_to(np.asarray(pc.get("tip_local", [0, 0, 0]), float), (n, 3)))
        pax = S.qrot(qp, np.broadcast_to(np.asarray(pc.get("axis_local", [0, 0, 1]), float), (n, 3)))
        pwd = S.qrot(qp, np.broadcast_to(np.asarray(pc.get("width_axis_local", [1, 0, 0]), float), (n, 3)))
        rel = tip - mouth
        depth = np.sum(rel * ax, axis=1)
        lat = np.linalg.norm(rel - depth[:, None] * ax, axis=1)
        ang = np.arccos(np.clip(np.sum(pax * ax, axis=1), -1, 1))
        wang = np.arccos(np.clip(np.abs(np.sum(pwd * wd, axis=1)), 0, 1))
        full = float(c.get("plug_depth_full", 0.00665))
        return {"depth": depth, "lat": lat, "ang": ang, "wang": wang, "full": full}
    return ctx.memo("port", build)


def r_grasp(ctx):
    return K.grasped_by(ctx, "R", PLUG, min_fingers=1)


def seated(ctx):
    p = port(ctx)
    return (p["depth"] >= SEAT_FRAC * p["full"]) & (p["lat"] <= SEAT_LAT_M) & (p["ang"] <= SEAT_AXIS)


def aligned(ctx):
    p = port(ctx)
    return ((p["depth"] >= ALIGN_DEPTH[0]) & (p["depth"] <= ALIGN_DEPTH[1]) & (p["lat"] <= ALIGN_LAT_M)
            & (p["ang"] <= ALIGN_AXIS) & (p["wang"] <= ALIGN_WIDTH))


def held_up(ctx):
    """Task v3 (2026-11-21): "picked up" tests the PLUG BODY: the plug's own entity (parts=False) is grasped
    and lifted >= LIFT_M off every support. The built cord (a declared part of the plug since task v2) lies on the table
    to its brick on every frame, so K.lifted over obj_entities (plug + cable) could never be true. The only-hand test
    keeps both entities (no other body link on the plug or its cord)."""
    def build():
        sup = [*K.support_entities(ctx)]
        body = K.obj_entities(ctx, PLUG, parts=False)
        g = K.grasped_by(ctx, "R", PLUG, min_fingers=1, ents=body).holds
        p, _ = K.obj_pose(ctx, PLUG)
        on = K.touching(ctx, body, sup, threshold=K.OBJ_TOUCH_N)
        return g & ~on & (p[:, 2] >= p[0, 2] + LIFT_M) & K.only_hand_touches(ctx, "R", PLUG)
    return ctx.memo("held_up_pc_r7_2", build)


# ---- events -----------------------------------------------------------------------------------------------------------
def r_touch_recent(ctx):
    m = K.touching(ctx, K.hand("R").links, PLUG)
    n = B.n_frames(HOLD_S, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def e5(ctx):
    """Seated with a right-hand link on the plug within the last 0.2 s (CHOICE 2; AUTHORING 14 hole 5: any hand shape,
    the pinch is C1), after the plug was picked up and aligned at the mouth (E4)."""
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    return B.first_true(seated(ctx) & r_touch_recent(ctx), f4)


EVENTS = [
    Event("E1", "Hand on the plug", K.ev(lambda c: K.touching(c, K.hand("R").links + K.hand("L").links, PLUG)),
          "a hand link touches the plug (the steadying hand is a manner item, C2, not an event)"),
    Event("E2", "R grasps the plug", K.ev(lambda c: r_grasp(c).holds, hold_s=HOLD_S),
          "the right thumb opposing >= 1 long finger across the plug, held >= 0.2 s"),
    Event("E3", "Plug picked up", K.ev(held_up, after="E2"), "after E2: >= 1 cm up, off the table, the right hand alone"),
    Event("E4", "Plug aligned at the port", K.ev(lambda c: aligned(c) & r_grasp(c).holds, after="E3"),
          "after E3: tip 10 mm before to 1 mm inside the mouth, <= 2 mm off axis, axis <= 10 deg, width <= 15 deg, "
          "held by the right hand"),
    Event("E5", "Plug seated", e5, "after E4: tip >= 90 % of 6.65 mm inside, <= 1 mm off axis, <= 5 deg, a right-hand "
                                   "link on the plug within 0.2 s"),
    Event("E6", "Plug released, seated", lambda c: _e6(c), "after E5: no right-hand contact with the plug for 0.2 s, "
                                                           "still seated"),
    Event("E7", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E6"),
          "after E6: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


def _e6(ctx):
    f = K.released(ctx, "R", PLUG, ctx.event("E5"), HOLD_S)
    return f if f is not None and bool(seated(ctx)[f]) else None


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_approach(ctx):
    """'Orient it': the plug's axis error over the last 1 cm before its tip enters the port (depth -10 mm .. 0)."""
    p = port(ctx)
    f5 = ctx.event("E5")
    enter = np.flatnonzero((p["depth"][:f5 + 1] >= 0.0))
    f_in = int(enter[0]) if enter.size else f5
    win = np.flatnonzero((p["depth"][:f_in + 1] >= -0.010) & (p["depth"][:f_in + 1] < 0.0))
    if win.size == 0:
        return ItemResult(0.0, {}, "No approach within 1 cm of the port's mouth was found before the tip entered.")
    a = float(np.degrees(p["ang"][win].max()))
    return ItemResult(B.ramp(a, APPROACH_FULL, APPROACH_ZERO), {"max_axis_err_deg": a},
                      f"Over the last 1 cm before entering, the plug's axis was at most {a:.0f} deg off the port's "
                      f"direction (full credit <= {APPROACH_FULL:.0f}, 0 at {APPROACH_ZERO:.0f}).")


def check_steady(ctx):
    f4, f5 = ctx.event("E4"), ctx.event("E5")
    m = K.touching(ctx, K.hand("L").links, HOST)[f4:f5 + 1]
    v = float(m.mean()) if m.size else 0.0
    return ItemResult(float(min(1.0, v / STEADY_FRAC)), {"left_on_phone_frac": v},
                      f"The left hand touched the phone on {v:.0%} of the frames while the plug went in (full credit >= "
                      f"{STEADY_FRAC:.0%}).")


def check_force(ctx):
    f5 = ctx.event("E5")
    n = B.n_frames(0.5, ctx.hz)
    f6 = ctx.event("E6")         # CHOICE PC-Q1 (AUTHORING 14 hole 24): read on to the let-go (E6), at least +0.5 s
    b = max(f5 + n + 1, (f6 + 1) if f6 is not None else ctx.T)
    F = K.force(ctx, PLUG, HOST)[max(0, f5 - n):b]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, FORCE_FULL, FORCE_ZERO), {"peak_N": pk},
                      f"Peak plug-phone force around the insertion {pk:.1f} N (full credit <= {FORCE_FULL:.0f} N: USB-C "
                      f"plugs insert at 5-20 N; 0 at {FORCE_ZERO:.0f} N).")


def check_phone_still(ctx):
    p, _ = K.obj_pose(ctx, HOST)
    d = float(np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max())
    return ItemResult(B.ramp(d, PHONE_MOVE_FULL, PHONE_MOVE_ZERO), {"phone_moved_m": d},
                      f"The phone moved at most {d * 100:.1f} cm across the table (full credit <= "
                      f"{PHONE_MOVE_FULL * 100:.0f} cm, 0 at {PHONE_MOVE_ZERO * 100:.0f} cm).")


def check_stays(ctx):
    f6 = ctx.event("E6")
    m = seated(ctx)[f6:]
    v = float(m.mean())
    return ItemResult(float(m.all()), {"seated_frac_after_release": v},
                      "The plug stays seated to the end." if m.all() else
                      f"The plug came out after the release (seated {v:.0%} of the remaining frames).")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4,
         K.check_order([("E2", "<", "E3"), ("E3", "<", "E4"), ("E4", "<=", "E5"), ("E5", "<", "E6"), ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 4, K.check_time_band(("onset", "R", "E2"), "E7", TIME_FULL,
                                                                            TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([HOST], reach=("R", ("onset", "E2"), "E2")), multiplier="progress"),
    Item("M5", "motion", "R hand", "\"Orient it\": the plug is brought in along the port's direction", 4,
         check_approach, gate=K.gate_event("E5", "plug seated"), gate_label="E5"),
    Item("M6", "motion", "R wrist", "The reach to the plug is one smooth movement", 3,
         K.check_smoothness("R", (("onset", "E2"), "E2"), what="the reach to the plug")),
    Item("M7", "motion", "Both hands", "Both hands \"return to their original positions\"", 3, K.check_home("R"),
         gate=K.gate_event("E6", "plug released"), gate_label="E6"),
    # ---- Contact (30)
    Item("C1", "contact", "R hand", "The plug is held \"with the fingertips\" from pick-up to seating", 8,
         K.check_predicate(r_grasp, "E3", "E5", at="E2", what="the plug pinch"),
         gate=K.gate_event("E3", "plug picked up"), gate_label="E3"),
    Item("C2", "contact", "L hand", "\"While steadying the phone\": the left hand on the phone during the insertion", 6,
         check_steady, gate=K.gate_event("E5", "plug seated"), gate_label="E5"),
    Item("C3", "contact", "All links", "Only the hands touch the phone, plug and cable; nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "R hand", "Pushed in, not forced", 5, check_force,
         gate=K.gate_event("E5", "plug seated"), gate_label="E5"),
    Item("C5", "contact", "Phone", "The phone is not pushed across the table", 5, check_phone_still,
         gate=K.gate_event("E5", "plug seated"), gate_label="E5"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Plug", "The right hand picks up the plug", 6,
         K.check_event("E3", "Picked up at {t}.", "The plug was not picked up by the right hand (E3 not detected).")),
    Item("X2", "manipulation", "Plug", "The plug is lined up with the port", 5,
         K.check_event("E4", "Lined up at the port at {t}.", "The plug was never lined up at the port (E4 not detected).")),
    Item("X3", "manipulation", "Plug", "**The plug is fully seated in the phone's port** (the success criterion)", 24,
         K.check_event("E5", "Seated at {t} by the right hand.", "The plug was not seated by the right hand (E5 not "
                       "detected).")),
    Item("X4", "manipulation", "Plug", "The plug stays seated after it is let go", 10, check_stays,
         gate=K.gate_event("E6", "plug released seated"), gate_label="E6"),
]


def build_rubric() -> Rubric:
    return Rubric(task="phone_charger", title="Plug a phone into its charger", items=list(ITEMS), events=list(EVENTS))
