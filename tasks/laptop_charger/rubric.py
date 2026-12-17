"""laptop_charger rubric (PENDING_PHYSICS): tasks/laptop_charger/source/rubric.md on simulation
logs, built on hoigenbench.taskkit.rubric (K). The lid is real physics now (laptop_hinged: a friction hinge); the plug
is the PLANNED cord's end (logged object `plug`, constants from hoigenbench/sim/objects/a2b_devices.plug_const); until
the cord exists the plug items run on fake logs that graft it.

100 = Motion 25 + Contact 30 + Manipulation 45. Judgment calls (numbering = source/rubric.md section 6):
  1. "Seated" is computed from poses only: the plug's tip in the port's frame (depth along the port axis, lateral
     offset, axis angle) from the logged laptop and plug frames and the laptop's port constants.
  2. The insertion counts only after the LEFT hand picked the plug up (E5, a grasp) and lined it up (E6), with a
     left-hand link on it as it seats (any hand shape; the pinch is C1).
  3. The lid angle is the lid frame's rotation about the hinge axis relative to the base frame (logged poses); the
     hinge's extra/laptop_lid_q only cross-checks it (3 deg).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
HOST, PLUG, LID = "laptop", "plug", "laptop_lid"
PS = "L"                      # the plug hand (the port is on the left side)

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
LID_FULL = (100 * DEG, 120 * DEG)     # chosen: "about 110 degrees" = 100-120 deg full credit ...
LID_ZERO = (80 * DEG, 135 * DEG)      # chosen: ... ramping to none at 80 deg and at the hinge's 135 deg stop
LID_OPEN_MIN = 30 * DEG       # chosen: E2 "lid lifted" = >= 30 deg with a hand on the lid in the 1 s before
LID_XCHECK = 3 * DEG          # chosen: pose-derived lid angle vs the hinge's logged angle
LID_EDGE_M = 0.04             # chosen: "lifted by its front edge" = the first moving contact within 4 cm of the edge
LID_SPEED_FULL, LID_SPEED_ZERO = 180.0, 540.0   # chosen: peak lid speed in the 0.3 s before it stops (no slamming)
BASE_LIFT_M, BASE_SLIDE_M = 0.005, 0.01   # chosen: the base stays flat (lifts < 5 mm) and in place (< 1 cm)
TIME_FULL, TIME_ZERO = 15.0, 30.0     # estimate: a person ~8-12 s (no timed source) / chosen 2x

ALLOWED = {**K.ALLOWED_SEATED, "hands": [HOST, LID, PLUG, "cable", "table:top"]}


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
    return K.grasped_by(ctx, PS, PLUG, min_fingers=1)


# ---- lid ----------------------------------------------------------------------------------------------------------------
def lid_angle(ctx):
    def build():
        c = K.obj_const(ctx, HOST)["lid"]
        _, qb = K.obj_pose(ctx, HOST)
        _, ql = K.obj_pose(ctx, LID)
        q_rel = S.qmul(S.qconj(qb), ql)
        return S.twist_angle(q_rel, np.asarray(c["axis_local"], float))
    return ctx.memo("lid_angle", build)


def lid_ok_xcheck(ctx):
    q = K.extra(ctx, f"{HOST}_lid_q")
    return np.ones(ctx.T, bool) if q is None else np.abs(q - lid_angle(ctx)) <= LID_XCHECK


def hand_on_lid_recent(ctx):
    m = K.touching(ctx, K.hand("R").links + K.hand("L").links, LID)
    n = B.n_frames(1.0, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    return (c[i + 1] - c[np.maximum(0, i - n)]) > 0


def lid_score(a):
    if LID_FULL[0] <= a <= LID_FULL[1]:
        return 1.0
    if a < LID_FULL[0]:
        return float(np.clip((a - LID_ZERO[0]) / (LID_FULL[0] - LID_ZERO[0]), 0, 1))
    return float(np.clip((LID_ZERO[1] - a) / (LID_ZERO[1] - LID_FULL[1]), 0, 1))


def seated(ctx):
    p = port(ctx)
    return (p["depth"] >= SEAT_FRAC * p["full"]) & (p["lat"] <= SEAT_LAT_M) & (p["ang"] <= SEAT_AXIS)


def aligned(ctx):
    p = port(ctx)
    return ((p["depth"] >= ALIGN_DEPTH[0]) & (p["depth"] <= ALIGN_DEPTH[1]) & (p["lat"] <= ALIGN_LAT_M)
            & (p["ang"] <= ALIGN_AXIS) & (p["wang"] <= ALIGN_WIDTH))


def held_up(ctx):
    """2026-11-21: "picked up" tests the PLUG BODY: the plug's own entity (parts=False) is grasped
    and lifted >= LIFT_M off every support. The built cord (a declared part of the plug since 2026-11-21) lies on the table
    to its brick on every frame, so K.lifted over obj_entities (plug + cable) could never be true. The only-hand test
    keeps both entities (no other body link on the plug or its cord)."""
    def build():
        sup = [*K.support_entities(ctx)]
        body = K.obj_entities(ctx, PLUG, parts=False)
        g = K.grasped_by(ctx, PS, PLUG, min_fingers=1, ents=body).holds
        p, _ = K.obj_pose(ctx, PLUG)
        on = K.touching(ctx, body, sup, threshold=K.OBJ_TOUCH_N)
        return g & ~on & (p[:, 2] >= p[0, 2] + LIFT_M) & K.only_hand_touches(ctx, PS, PLUG)
    return ctx.memo("held_up_pc_r7_2", build)


# ---- events -----------------------------------------------------------------------------------------------------------
def e2(ctx):
    return B.first_true((lid_angle(ctx) >= LID_OPEN_MIN) & lid_ok_xcheck(ctx) & hand_on_lid_recent(ctx))


def e3(ctx):
    """The lid at rest open (>= 80 deg), no hand on it, for 0.5 s, after E2."""
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    a = lid_angle(ctx)
    k = max(1, B.n_frames(0.1, ctx.hz))
    sp = np.r_[np.zeros(k), np.abs(a[k:] - a[:-k]) * ctx.hz / k]
    free = ~K.touching(ctx, K.body_links(ctx), LID)
    ok = (a >= LID_ZERO[0]) & (sp <= 2 * DEG) & free & lid_ok_xcheck(ctx)
    return B.first_held(ok, ctx.hz, 0.5, f2)


EVENTS = [
    Event("E1", "Hand on the lid", K.ev(lambda c: K.touching(c, K.hand("R").links + K.hand("L").links, LID)),
          "a hand link touches the lid"),
    Event("E2", "Lid lifted", e2, ">= 30 deg (from the poses, matching the hinge), a hand on the lid in the 1 s before"),
    Event("E3", "Lid open and let go", e3, "after E2: >= 80 deg, still (< 2 deg/s), no body contact, for 0.5 s"),
    Event("E4", "L grasps the plug", K.ev(lambda c: r_grasp(c).holds, hold_s=HOLD_S),
          "the left thumb opposing >= 1 long finger across the plug, held >= 0.2 s"),
    Event("E5", "Plug picked up", K.ev(lambda c: held_up(c), after="E4"),
          "after E4: >= 1 cm up, off the table, the left hand alone"),
    Event("E6", "Plug aligned at the port", K.ev(lambda c: aligned(c) & r_grasp(c).holds, after="E5"),
          "after E5: tip 10 mm before to 1 mm inside the mouth, <= 2 mm off axis, axis <= 10 deg, width <= 15 deg, "
          "held by the left hand"),
    Event("E7", "Plug seated", lambda c: _seat(c), "after E6: tip >= 90 % of 6.65 mm inside, <= 1 mm off axis, "
                                                   "<= 5 deg, a left-hand link on the plug within 0.2 s"),
    Event("E8", "Plug released, seated", lambda c: _e8(c), "after E7: no left-hand contact with the plug for 0.2 s, "
                                                           "still seated"),
    Event("E9", "Hands home", K.ev(lambda c: K.home_mask(c, "R") & K.home_mask(c, "L"), after="E8"),
          "after E8: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


def _seat(ctx):
    """Seated with a left-hand link on the plug within the last 0.2 s (AUTHORING 14 hole 5; the pinch is C1)."""
    f6 = ctx.event("E6")
    if f6 is None:
        return None
    m = K.touching(ctx, K.hand(PS).links, PLUG)
    n = B.n_frames(HOLD_S, ctx.hz)
    c = np.concatenate([[0], np.cumsum(m)])
    i = np.arange(ctx.T)
    recent = (c[i + 1] - c[np.maximum(0, i - n)]) > 0
    return B.first_true(seated(ctx) & recent, f6)


def _e8(ctx):
    f = K.released(ctx, PS, PLUG, ctx.event("E7"), HOLD_S)
    return f if f is not None and bool(seated(ctx)[f]) else None


# ---- checks -----------------------------------------------------------------------------------------------------------
def check_approach(ctx):
    """'Orient it': the plug's axis error over the last 1 cm before its tip enters the port (depth -10 mm .. 0)."""
    p = port(ctx)
    f5 = ctx.event("E7")
    enter = np.flatnonzero((p["depth"][:f5 + 1] >= 0.0))
    f_in = int(enter[0]) if enter.size else f5
    win = np.flatnonzero((p["depth"][:f_in + 1] >= -0.010) & (p["depth"][:f_in + 1] < 0.0))
    if win.size == 0:
        return ItemResult(0.0, {}, "No approach within 1 cm of the port's mouth was found before the tip entered.")
    a = float(np.degrees(p["ang"][win].max()))
    return ItemResult(B.ramp(a, APPROACH_FULL, APPROACH_ZERO), {"max_axis_err_deg": a},
                      f"Over the last 1 cm before entering, the plug's axis was at most {a:.0f} deg off the port's "
                      f"direction (full credit <= {APPROACH_FULL:.0f}, 0 at {APPROACH_ZERO:.0f}).")


def check_lid_end(ctx):
    a = float(lid_angle(ctx)[-1])
    return ItemResult(lid_score(a), {"lid_deg_end": a / DEG},
                      f"At the end the lid stands at {a / DEG:.0f} deg (full credit 100-120 deg: 'about 110'; none at "
                      f"80 or at the 135 deg stop).")


def check_lid_edge(ctx):
    """The hand contact(s) on the lid in the 0.3 s before the lid starts to move: within 4 cm of its front edge."""
    a = lid_angle(ctx)
    f0 = B.first_true(a >= 2 * DEG)
    if f0 is None:
        return ItemResult(0.0, {}, "The lid never moved.")
    c = K.obj_const(ctx, HOST)["lid"]
    pl, ql = K.obj_pose(ctx, LID)
    edge_y = float(c["front_edge_local"][1]) - float(c["hinge_local"][1])
    lo = max(0, f0 - B.n_frames(0.3, ctx.hz))
    best = None
    for l in K.hand("R").links + K.hand("L").links:
        pt = ctx.ct.point(l, LID)[lo:f0 + 1]
        ok = ~np.isnan(pt[:, 0])
        if not ok.any():
            continue
        loc = S.qinvrot(ql[lo:f0 + 1][ok], pt[ok] - pl[lo:f0 + 1][ok])
        d = float(np.min(np.abs(loc[:, 1] - edge_y)))
        best = d if best is None else min(best, d)
    if best is None:
        return ItemResult(0.0, {}, "No hand touched the lid as it started to move.")
    return ItemResult(float(best <= LID_EDGE_M), {"edge_dist_m": best},
                      f"The lid was lifted with a hand {best * 100:.1f} cm from its front edge (full credit within "
                      f"{LID_EDGE_M * 100:.0f} cm).")


def check_base(ctx):
    p, _ = K.obj_pose(ctx, HOST)
    lift = float((p[:, 2] - p[0, 2]).max())
    slide = float(np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max())
    ok_l, ok_s = lift <= BASE_LIFT_M, slide <= BASE_SLIDE_M
    return ItemResult(0.5 * ok_l + 0.5 * ok_s, {"base_lift_m": lift, "base_slide_m": slide},
                      f"The laptop's base lifted at most {lift * 1000:.1f} mm (limit {BASE_LIFT_M * 1000:.0f}) and slid "
                      f"{slide * 100:.1f} cm (limit {BASE_SLIDE_M * 100:.0f}).")


def check_lid_speed(ctx):
    f3 = ctx.event("E3")
    a = lid_angle(ctx)
    lo = max(0, f3 - B.n_frames(0.3, ctx.hz))
    k = max(1, B.n_frames(0.05, ctx.hz))
    seg = a[lo:f3 + 1]
    if len(seg) <= k:
        return ItemResult(1.0, {}, "No swing before the lid came to rest.")
    sp = float(np.degrees(np.abs(seg[k:] - seg[:-k]).max() * ctx.hz / k))
    return ItemResult(B.ramp(sp, LID_SPEED_FULL, LID_SPEED_ZERO), {"peak_deg_s": sp},
                      f"In the 0.3 s before the lid came to rest it swung at up to {sp:.0f} deg/s (full credit <= "
                      f"{LID_SPEED_FULL:.0f}, 0 at {LID_SPEED_ZERO:.0f}: not thrown open).")


def check_force(ctx):
    f5 = ctx.event("E7")
    n = B.n_frames(0.5, ctx.hz)
    f6 = ctx.event("E8")         # AUTHORING 14 hole 24: read on to the let-go (E8), at least +0.5 s
    b = max(f5 + n + 1, (f6 + 1) if f6 is not None else ctx.T)
    F = K.force(ctx, PLUG, HOST)[max(0, f5 - n):b]
    pk = float(F.max()) if F.size else 0.0
    return ItemResult(B.ramp(pk, FORCE_FULL, FORCE_ZERO), {"peak_N": pk},
                      f"Peak plug-laptop force around the insertion {pk:.1f} N (full credit <= {FORCE_FULL:.0f} N: USB-C "
                      f"plugs insert at 5-20 N; 0 at {FORCE_ZERO:.0f} N).")


def check_stays(ctx):
    f6 = ctx.event("E8")
    m = seated(ctx)[f6:]
    v = float(m.mean())
    return ItemResult(float(m.all()), {"seated_frac_after_release": v},
                      "The plug stays seated to the end." if m.all() else
                      f"The plug came out after the release (seated {v:.0%} of the remaining frames).")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 4,
         K.check_order([("E2", "<", "E3"), ("E4", "<", "E5"), ("E5", "<", "E6"), ("E6", "<=", "E7"), ("E7", "<", "E8"),
                        ("E8", "<", "E9")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "A person-like time", 4, K.check_time_band(("onset", "R", "E1"), "E9", TIME_FULL,
                                                                            TIME_ZERO)),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([HOST], reach=("R", ("onset", "E1"), "E1")), multiplier="progress"),
    Item("M5", "motion", "L hand", "\"Turns it so that its tip lines up\": brought in along the port's direction", 4,
         check_approach, gate=K.gate_event("E7", "plug seated"), gate_label="E7"),
    Item("M6", "motion", "R wrist", "The reach to the lid is one smooth movement", 3,
         K.check_smoothness("R", (("onset", "E1"), "E1"), what="the reach to the lid")),
    Item("M7", "motion", "Both hands", "Both hands \"return to their original positions\"", 3, K.check_home("R"),
         gate=K.gate_event("E8", "plug released"), gate_label="E8"),
    # ---- Contact (30)
    Item("C1", "contact", "L hand", "The plug is held \"with the fingertips\" from pick-up to seating", 7,
         K.check_predicate(r_grasp, "E5", "E7", at="E4", what="the plug pinch"),
         gate=K.gate_event("E5", "plug picked up"), gate_label="E5"),
    Item("C2", "contact", "Hand", "The lid is lifted by its front edge", 4, check_lid_edge,
         gate=K.gate_event("E2", "lid lifted"), gate_label="E2"),
    Item("C3", "contact", "Laptop", "The laptop's base stays flat on the desk", 5, check_base,
         gate=K.gate_event("E2", "lid lifted"), gate_label="E2"),
    Item("C4", "contact", "All links", "Only the hands touch the laptop, plug and cable; nothing else is touched", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C5", "contact", "L hand", "Pushed in, not forced", 4, check_force,
         gate=K.gate_event("E7", "plug seated"), gate_label="E7"),
    Item("C6", "contact", "Lid", "The lid is not thrown open", 4, check_lid_speed,
         gate=K.gate_event("E3", "lid open"), gate_label="E3"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Lid", "**The lid ends open at about 110 deg** (success, part 1)", 10, check_lid_end,
         gate=K.gate_event("E2", "lid lifted by hand"), gate_label="E2"),
    Item("X2", "manipulation", "Plug", "The left hand picks up the plug", 5,
         K.check_event("E5", "Picked up at {t}.", "The plug was not picked up by the left hand (E5 not detected).")),
    Item("X3", "manipulation", "Plug", "The plug is lined up with the port", 4,
         K.check_event("E6", "Lined up at the port at {t}.", "The plug was never lined up at the port (E6 not detected).")),
    Item("X4", "manipulation", "Plug", "**The plug is fully seated in the laptop's port** (success, part 2)", 18,
         K.check_event("E7", "Seated at {t} by the left hand.", "The plug was not seated by the left hand (E7 not "
                       "detected).")),
    Item("X5", "manipulation", "Plug", "The plug stays seated after it is let go", 8, check_stays,
         gate=K.gate_event("E8", "plug released seated"), gate_label="E8"),
]


def build_rubric() -> Rubric:
    return Rubric(task="laptop_charger", title="Open a laptop and plug in its charger", items=list(ITEMS),
                  events=list(EVENTS))
