"""cabinet_knob rubric: tasks/cabinet_knob/source/rubric.md on simulation logs, built on
hoigenbench.taskkit.rubric (K).

100 = Motion 25 + Contact 30 + Manipulation 45. The knob is held on the door by an M4 screw on the generic thread
(thread.py, reused unchanged; a18_knob.py starts it 1.5 turns loose). The thread angle phi (rad out of the seat) is read
from the LOGGED POSES (the screw's twist about the knob's axis, unwrapped, anchored at the start's phi0; its axial
offset must agree with the helix), the engaged flag from extra/cab_knob_thread_engaged. Judgment calls (numbering =
source/rubric.md section 6):
  1. "Tight" (E4) = phi <= TIGHT_DEG (the play closes at the builder's clamp angle, 30 deg; the knob rig stalls there at
     26-27 deg), the screw engaged, reached by the screwdriver: on >= 50 % of the frames where the screw turns tighter
     the screwdriver touches the screw and a hand grasps the screwdriver, and both hold in the second before E4.
  2. Either hand for each role (AUTHORING 14.1); "hold the knob from the front" = the hand that does not hold the
     screwdriver touches the knob while the screw turns (C1, manner, never gates).
  3. The door / drawer count as opened or closed by any body contact (on the door, the knob, the screw; on the drawer).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import Event, Item, ItemResult, Rubric
from hoigenbench.rubric import basics as B
from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import rubric as K

DEG = np.pi / 180                      # derived (unit conversion, rad per degree)
CAB, DOOR, KNOB, SCREW, DRIVER, DRAWER = "cab", "cab_door", "cab_knob", "cab_knob_screw", "driver", "drawer"
TRAY = "tray"                 # v7
SIDE = "side"                 # v11: the desk-side table with the fixed, lined tool tray (the put-down spot)

# ---- thresholds (source/rubric.md section 5) -------------------------------------------------------------------------
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a state held >= 0.2 s
DRAWER_OPEN_M = 0.12          # derived: the screwdriver lies 8-14 cm behind the drawer front; out 12 cm it is in front of
                              # the carcass (the box's front 12 cm), reachable from above (source/feasibility.md)
DRAWER_CLOSED_M = 0.01        # chosen (as utensils_in_drawer): closed = within 1 cm of shut
DOOR_OPEN_DEG = 45.0          # chosen: open far enough to reach the inside of the door with the screwdriver
DOOR_CLOSED_DEG = 2.0         # chosen: within 2 deg of shut (1 cm at the free edge of the 0.28 m door)
MOVED_BY_BODY_S = 1.0         # chosen: a body link on the part in the second before it opened / closed
LIFT_M = 0.03                 # chosen: the screwdriver >= 3 cm above where it lay, off the drawer
TIGHT_DEG = 35.0              # derived: the builder's clamp angle 30 deg (play = p (phi - 30 deg) / 360 deg) + 5 deg for
                              # the 60 Hz log; the knob rig stalls at 26-27 deg (source/feasibility.md section 2)
H_AGREE_M = 0.0004            # chosen: the screw's logged axial offset agrees with the helix within 0.4 mm
TURN_RATE = 10.0              # chosen (as lamp_bulb): the screw "turns tighter" when phi falls > 10 deg/s
TOOL_FRAC = 0.5               # chosen (as lamp_bulb TURN_HAND_FRAC): >= 50 % of the turning frames by the tool
HOLD_FULL, HOLD_ZERO = 0.8, 0.4        # chosen: knob held on >= 80 % of the turning frames (0 at 40 %)
POWER_FULL, POWER_ZERO = 0.9, 0.5      # chosen: screwdriver grasped by its handle on >= 90 % of the turning frames
TIP_FULL, TIP_ZERO = 0.9, 0.5          # chosen: tip on the screw on >= 90 % of the turning frames (0 at 50 %)
PUSH_FULL, PUSH_ZERO = 0.01, 0.04      # chosen (as lamp_bulb): an object moves <= 1 cm before its grasp closes
TIME_FULL, TIME_ZERO = 45.0, 90.0      # estimate: a person ~25-35 s (drawer 2 s, tool 3 s, door 2 s, aligning the blade
                                       # 3-4 s, 1.5 turns in 3-5 wrist strokes of ~1.5 s, door 2 s, tool down + drawer 4
                                       # s); full ~ that + margin (chosen), 0 at 2x (chosen)
STILL_END_S, STILL_END_M = 0.5, 0.002  # chosen: at rest = moved <= 2 mm over the last 0.5 s
HANDLE_ZMIN = -0.215          # derived (a18_screwdriver): handle contacts lie at z_local in [-0.215, -0.10]
HANDLE_ZMAX = -0.10           # derived (as HANDLE_ZMIN)

ARMS = {"R_forearm": [CAB, KNOB, DRAWER], "L_forearm": [CAB, KNOB, DRAWER], "R_arm": [CAB, DRAWER],
        "L_arm": [CAB, DRAWER]}                                      # hole 18: arms on the work openings
ALLOWED = {**K.ALLOWED_SEATED, **ARMS,
           "R_hand": [CAB, KNOB, SCREW, DRIVER, DRAWER, "table:top", TRAY, SIDE],   # v11: + the tool trays / side table the driver is put down on
           "L_hand": [CAB, KNOB, SCREW, DRIVER, DRAWER, "table:top", TRAY, SIDE]}


# ---- scene ------------------------------------------------------------------------------------------------------------
def cc(ctx):
    return K.obj_const(ctx, CAB)


def th(ctx) -> dict:
    return cc(ctx)["thread"]


def hands(ctx) -> list[str]:
    return K.hand("R").links + K.hand("L").links


def door_q(ctx) -> np.ndarray:
    """Door angle (rad, + = open) from the logged door frame: its twist about the hinge axis since t = 0 (closed)."""
    def build():
        _, q = K.obj_pose(ctx, DOOR)
        ax = np.asarray(cc(ctx)["hinge"]["axis_world"], float)
        rel = S.qmul(q, np.broadcast_to(S.qconj(q[0]), q.shape))      # world-frame rotation since t = 0
        tw = np.array([S.twist_angle(r, ax) for r in rel])
        return np.unwrap(tw)
    return ctx.memo("door_q", build)


def drawer_q(ctx) -> np.ndarray:
    """Drawer slide (m, + = out) from its handle's logged pose (utensils_in_drawer's reading)."""
    def build():
        c = K.obj_const(ctx, DRAWER)
        p, _ = K.obj_pose(ctx, DRAWER)
        return (p - np.asarray(c["handle_pose0"]["pos"], float)) @ np.asarray(c["joint"]["axis_world"], float)
    return ctx.memo("drawer_q", build)


def thread_state(ctx) -> dict:
    """Per frame: phi (rad out of the seat, from the poses), the axial-offset agreement, engaged (extra)."""
    def build():
        t = th(ctx)
        pk, qk = K.obj_pose(ctx, KNOB)
        ps, qs = K.obj_pose(ctx, SCREW)
        rel = S.qmul(S.qconj(qk), qs)
        tw = np.unwrap(np.array([S.twist_angle(r, [0.0, 0.0, 1.0]) for r in rel]))
        phi = float(t["phi0"]) + (tw - tw[0])                       # + = unscrewing (thread.py: hinge about +z)
        loc = S.qinvrot(qk, ps - pk)
        k = float(t["pitch"]) / (2 * np.pi)
        h = loc[:, 2] - float(t["seat_pos"][2])
        agree = np.abs(h - k * phi) <= H_AGREE_M
        e = K.extra(ctx, f"{KNOB}_thread_engaged")
        eng = np.ones(ctx.T, bool) if e is None else e > 0.5
        return {"phi": phi, "agree": agree, "engaged": eng & agree}
    return ctx.memo("thread_state", build)


def driver_held(ctx) -> np.ndarray:
    return K.grasped_by(ctx, "R", DRIVER, min_fingers=1, opposer="thumb_or_palm").holds | K.grasped_by(ctx, "L", DRIVER, min_fingers=1, opposer="thumb_or_palm").holds


def driver_holder(ctx) -> np.ndarray:
    """Per frame: 0 = no hand, 1 = R, 2 = L grasps the screwdriver (R first)."""
    r = K.grasped_by(ctx, "R", DRIVER, min_fingers=1, opposer="thumb_or_palm").holds
    l = K.grasped_by(ctx, "L", DRIVER, min_fingers=1, opposer="thumb_or_palm").holds
    return np.where(r, 1, np.where(l, 2, 0))


def tip_on_screw(ctx) -> np.ndarray:
    return K.touching(ctx, K.obj_entities(ctx, DRIVER), K.obj_entities(ctx, SCREW))


def turning(ctx) -> np.ndarray:
    """Frames where the screw turns tighter faster than TURN_RATE (phi falling; 0.1 s difference)."""
    def build():
        phi = thread_state(ctx)["phi"]
        k = max(1, B.n_frames(0.1, ctx.hz))
        rate = np.r_[np.zeros(k), (phi[k:] - phi[:-k]) * ctx.hz / k]
        return rate < -TURN_RATE * DEG
    return ctx.memo("turning", build)


def body_on(ctx, ents) -> np.ndarray:
    return K.touching(ctx, K.body_links(ctx), ents)


def recent(mask: np.ndarray, n: int) -> np.ndarray:
    """mask[f] true for any frame in (f - n, f]."""
    c = np.r_[0, np.cumsum(mask.astype(int))]
    idx = np.arange(len(mask))
    return (c[idx + 1] - c[np.maximum(idx + 1 - n, 0)]) > 0


# ---- events -----------------------------------------------------------------------------------------------------------
def e1(ctx):
    n = B.n_frames(MOVED_BY_BODY_S, ctx.hz)
    ok = (drawer_q(ctx) >= DRAWER_OPEN_M) & recent(body_on(ctx, K.obj_entities(ctx, DRAWER)), n)
    return B.first_true(ok)


def e2(ctx):
    p, _ = K.obj_pose(ctx, DRIVER)
    up = p[:, 2] - p[0, 2] >= LIFT_M
    off = ~K.touching(ctx, K.obj_entities(ctx, DRIVER), K.obj_entities(ctx, DRAWER), 0.01)
    return B.first_held(driver_held(ctx) & up & off, ctx.hz, HOLD_S, B.after(ctx.event("E1")) or 0)


def e3(ctx):
    n = B.n_frames(MOVED_BY_BODY_S, ctx.hz)
    ents = K.obj_entities(ctx, CAB) + K.obj_entities(ctx, KNOB) + K.obj_entities(ctx, SCREW)
    ok = (door_q(ctx) >= DOOR_OPEN_DEG * DEG) & recent(body_on(ctx, ents), n)
    return B.first_true(ok)


def tool_turned(ctx, a: int, b: int) -> bool:
    """Judgment call 1: over [a, b] the turning frames are by the held screwdriver on >= TOOL_FRAC of them."""
    tr = turning(ctx)[a:b + 1]
    if not tr.any():
        return False
    by_tool = (tip_on_screw(ctx) & driver_held(ctx))[a:b + 1]
    return float(by_tool[tr].mean()) >= TOOL_FRAC


def e4(ctx):
    f2, f3 = ctx.event("E2"), ctx.event("E3")
    if f2 is None or f3 is None:
        return None
    st = thread_state(ctx)
    tight = st["engaged"] & (st["phi"] <= TIGHT_DEG * DEG)
    f = B.first_true(tight, max(f2, f3))
    if f is None:
        return None
    w = B.n_frames(1.0, ctx.hz)
    near = (tip_on_screw(ctx) & driver_held(ctx))[max(0, f - w):f + 1]
    if not near.any() or not tool_turned(ctx, max(f2, f3), f):
        return None
    return f


def e5(ctx):
    f4 = ctx.event("E4")
    if f4 is None:
        return None
    n = B.n_frames(MOVED_BY_BODY_S, ctx.hz)
    ents = K.obj_entities(ctx, CAB) + K.obj_entities(ctx, KNOB) + K.obj_entities(ctx, SCREW)
    ok = (door_q(ctx) <= DOOR_CLOSED_DEG * DEG) & recent(body_on(ctx, ents), n)
    return B.first_true(ok, f4 + 1)


def e6(ctx):
    f2 = ctx.event("E2")
    if f2 is None:
        return None
    n = B.n_frames(MOVED_BY_BODY_S, ctx.hz)
    ok = (drawer_q(ctx) <= DRAWER_CLOSED_M) & recent(body_on(ctx, K.obj_entities(ctx, DRAWER)), n)
    return B.first_true(ok, f2 + 1)


def e7(ctx):
    f5, f6 = ctx.event("E5"), ctx.event("E6")
    if f5 is None or f6 is None:
        return None
    return B.first_held(K.home_mask(ctx, "R") & K.home_mask(ctx, "L"), ctx.hz, HOLD_S, max(f5, f6) + 1)


EVENTS = [
    Event("E1", "Drawer opened", e1, f"the drawer out >= {DRAWER_OPEN_M * 100:.0f} cm, a body link on it in the second before"),
    Event("E2", "Screwdriver taken", e2, "after E1: a hand grasps the screwdriver, >= 3 cm up, off the drawer, >= 0.2 s"),
    Event("E3", "Door opened", e3, f"the door open >= {DOOR_OPEN_DEG:.0f} deg, a body link on the door / knob in the second before"),
    Event("E4", "Knob screw tightened", e4, f"after E2 and E3: the screw turned in to <= {TIGHT_DEG:.0f} deg of its seat "
                                            "(the play gone), by the held screwdriver"),
    Event("E5", "Door closed", e5, f"after E4: the door within {DOOR_CLOSED_DEG:.0f} deg of shut, moved by the body"),
    Event("E6", "Drawer closed", e6, f"after E2: the drawer within {DRAWER_CLOSED_M * 100:.0f} cm of shut, moved by the body"),
    Event("E7", "Hands home", e7, "after E5 and E6: both wrists within 5 cm and 30 deg of t = 0, stationary"),
]


# ---- checks -----------------------------------------------------------------------------------------------------------
def turn_window(ctx):
    """[a, b] = [max(E2, E3), E4] (the turning window), or None."""
    f2, f3, f4 = ctx.event("E2"), ctx.event("E3"), ctx.event("E4")
    if None in (f2, f3, f4):
        return None
    return max(f2, f3), f4


def check_knob_held(ctx):
    w = turn_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "No tightening to judge (E4 not detected).")
    a, b = w
    tr = turning(ctx)[a:b + 1]
    hold = driver_holder(ctx)[a:b + 1]
    onk_r = K.touching(ctx, K.hand("R").links, K.obj_entities(ctx, KNOB))[a:b + 1]
    onk_l = K.touching(ctx, K.hand("L").links, K.obj_entities(ctx, KNOB))[a:b + 1]
    other_on = np.where(hold == 1, onk_l, np.where(hold == 2, onk_r, onk_r | onk_l))
    v = float(other_on[tr].mean()) if tr.any() else 0.0
    return ItemResult(B.ramp(1 - v, 1 - HOLD_FULL, 1 - HOLD_ZERO), {"held_frac": v},
                      f"The other hand held the knob on {v:.0%} of the frames the screw turned (full credit >= "
                      f"{HOLD_FULL:.0%}, 0 at {HOLD_ZERO:.0%}).")


def check_power_grip(ctx):
    w = turn_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "No tightening to judge (E4 not detected).")
    a, b = w
    tr = turning(ctx)[a:b + 1]
    p, q = K.obj_pose(ctx, DRIVER)
    ents = K.obj_entities(ctx, DRIVER)
    ok = np.zeros(ctx.T, bool)
    for side in ("R", "L"):
        g = K.grasped_by(ctx, side, DRIVER, min_fingers=2, opposer="thumb_or_palm").holds
        H = K.hand(side)
        on_h = np.zeros(ctx.T, bool)
        for l in list(H.fingers["thumb"]) + [H.palm]:
            tm = K.touching(ctx, l, ents)
            if not tm.any():
                continue
            pw = ctx.ct.point(l, ents[0])
            okp = ~np.isnan(pw[:, 0])
            z = np.full(ctx.T, 1.0)
            if okp.any():
                z[okp] = S.to_local(pw[okp][:, None, :], p[okp], q[okp])[:, 0, 2]
            on_h |= tm & (z >= HANDLE_ZMIN) & (z <= HANDLE_ZMAX)
        ok |= g & on_h
    v = float(ok[a:b + 1][tr].mean()) if tr.any() else 0.0
    return ItemResult(B.ramp(1 - v, 1 - POWER_FULL, 1 - POWER_ZERO), {"grip_frac": v},
                      f"The screwdriver was grasped by its handle (thumb or palm and two fingers) on {v:.0%} of the "
                      f"turning frames (full credit >= {POWER_FULL:.0%}).")


def check_tip_in(ctx):
    w = turn_window(ctx)
    if w is None:
        return ItemResult(0.0, {}, "No tightening to judge (E4 not detected).")
    a, b = w
    tr = turning(ctx)[a:b + 1]
    v = float(tip_on_screw(ctx)[a:b + 1][tr].mean()) if tr.any() else 0.0
    return ItemResult(B.ramp(1 - v, 1 - TIP_FULL, 1 - TIP_ZERO), {"tip_frac": v},
                      f"The blade stayed on the screw on {v:.0%} of the turning frames (full credit >= {TIP_FULL:.0%}, "
                      f"0 at {TIP_ZERO:.0%}).")


def check_no_push(ctx):
    f = ctx.event("E2")
    if f is None:
        return ItemResult(0.0, {}, "No pickup to judge (E2 not detected).")
    first = B.first_true(K.touching(ctx, hands(ctx), K.obj_entities(ctx, DRIVER)))
    held = B.first_true(driver_held(ctx))
    p, _ = K.obj_pose(ctx, DRIVER)
    dq = drawer_q(ctx)
    ax = np.asarray(K.obj_const(ctx, DRAWER)["joint"]["axis_world"], float)
    rel = p - dq[:, None] * ax[None, :]                              # in the drawer box's frame (it slides)
    a = first if first is not None else f
    b = held if held is not None and held >= a else f
    d = float(np.linalg.norm(rel[a:b + 1, :2] - rel[a, :2], axis=-1).max()) if b >= a else 0.0
    return ItemResult(B.ramp(d, PUSH_FULL, PUSH_ZERO), {"moved_m": d},
                      f"The screwdriver slid {d * 100:.1f} cm in the drawer before the grasp closed (full credit <= "
                      f"{PUSH_FULL * 100:.0f} cm, 0 at {PUSH_ZERO * 100:.0f} cm).")


PUTDOWN_WIN_S = 2.0           # chosen (v8): the set-down is judged over 2 s after the last hand contact
PUTDOWN_DROP_M = 0.015        # chosen (v8): after the last hand contact the driver's centre of mass falls <= 1.5 cm
PUTDOWN_TRAVEL_M = 0.02       # chosen (v8): ... and moves <= 2 cm (a toss / tumble / slide across the tray fails)
PUTDOWN_STILL_S, PUTDOWN_STILL_M = 0.2, 0.003   # chosen (v8): at rest = the COM moves <= 3 mm over 0.2 s; the set-down is judged until then
DRIVER_COM_LOCAL = np.array([0.0, 0.0, -0.14046])   # derived: the driver body's inertial pos in the scene (a18_screwdriver, 0.1 kg)


def _quat_mat(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def put_down_gently(ctx) -> tuple[bool, dict]:
    """v8: no free flight. After the LAST hand contact (>= 0.5 N, K.touching) the driver's centre of
    mass falls <= PUTDOWN_DROP_M and moves <= PUTDOWN_TRAVEL_M before it first rests (within PUTDOWN_WIN_S): it was set on its support, not
    released in the air, thrown or knocked across the tray. A driver never touched by a hand fails."""
    ents = K.obj_entities(ctx, DRIVER)
    tch = np.asarray(K.touching(ctx, hands(ctx), ents), bool)
    if not tch.any():
        return False, {"last_hand_contact_s": None}
    fl = int(np.flatnonzero(tch)[-1])
    w = min(ctx.T - 1, fl + B.n_frames(PUTDOWN_WIN_S, ctx.hz))
    p, q = K.obj_pose(ctx, DRIVER)
    c = p[fl:w + 1] + np.einsum("tij,j->ti", _quat_mat(np.asarray(q[fl:w + 1], float)), DRIVER_COM_LOCAL)
    n = B.n_frames(PUTDOWN_STILL_S, ctx.hz)   # judged until it first comes to rest (later moves: e.g. riding in a drawer pushed shut)
    for k in range(len(c)):
        if np.linalg.norm(c[min(len(c) - 1, k + n)] - c[k]) <= PUTDOWN_STILL_M:
            c = c[:k + 1]
            break
    drop = float(c[0, 2] - c[:, 2].min())
    trav = float(np.linalg.norm(c - c[0], axis=1).max())
    ok = drop <= PUTDOWN_DROP_M and trav <= PUTDOWN_TRAVEL_M
    return ok, {"last_hand_contact_s": round(fl / ctx.hz, 2), "com_drop_m": round(drop, 4), "com_travel_m": round(trav, 4)}


def check_tool_down(ctx):
    """The screwdriver ends at rest on the table, in the drawer or in the tool tray (v7) (not the floor), no hand on it;
    v8: and it was put down, not dropped / tossed (put_down_gently)."""
    f = ctx.T - 1
    ents = K.obj_entities(ctx, DRIVER)
    try:   # v7: the desk tool tray on the drawer unit counts as a support
        tray = K.obj_entities(ctx, TRAY)
    except Exception:
        tray = []
    try:   # v11: the side table's lined tool tray counts as a support
        side = K.obj_entities(ctx, SIDE)
    except Exception:
        side = []
    sup = bool(K.touching(ctx, ents, ["table"] + K.obj_entities(ctx, DRAWER) + K.obj_entities(ctx, CAB) + tray + side, 0.01)[f])
    free = not bool(K.touching(ctx, hands(ctx), ents)[f])
    p, _ = K.obj_pose(ctx, DRIVER)
    w = B.n_frames(STILL_END_S, ctx.hz)
    still = bool(np.linalg.norm(p[f] - p[max(0, f - w)]) <= STILL_END_M)
    gentle, gev = put_down_gently(ctx)
    n = sum([sup, free, still, gentle])
    return ItemResult(n / 4, {"on_support": sup, "no_hand": free, "still": still, "set_down_gently": gentle, **gev},
                      f"The screwdriver at the end: on the table / drawer {sup}, let go {free}, still {still}; set down without free"
                      f" flight {gentle} (COM drop {gev.get('com_drop_m')} m, travel {gev.get('com_travel_m')} m after the last hand contact).")


def check_end(ctx):
    f = ctx.T - 1
    st = thread_state(ctx)
    a = bool(st["engaged"][f] and st["phi"][f] <= TIGHT_DEG * DEG)
    b = bool(door_q(ctx)[f] <= DOOR_CLOSED_DEG * DEG)
    c = bool(drawer_q(ctx)[f] <= DRAWER_CLOSED_M)
    d = not bool(K.touching(ctx, K.body_links(ctx), K.obj_entities(ctx, CAB) + K.obj_entities(ctx, KNOB) +
                            K.obj_entities(ctx, SCREW) + K.obj_entities(ctx, DRAWER))[f])
    checks = {"knob tight": a, "door closed": b, "drawer closed": c, "hands off": d}
    fails = [k for k, v in checks.items() if not v]
    return ItemResult(sum(checks.values()) / 4, {"checks": checks},
                      f"{sum(checks.values())}/4 end-state checks pass" + (f"; failing: {', '.join(fails)}" if fails else "")
                      + ".")


def drawer_hand(ctx) -> str:
    """The hand on the drawer at E1 (R if both or neither): the reach item follows it (either hand, hole 13)."""
    f = ctx.event("E1")
    if f is None:
        return "R"
    a, b = max(0, f - B.n_frames(MOVED_BY_BODY_S, ctx.hz)), f + 1
    ents = K.obj_entities(ctx, DRAWER)
    r = K.touching(ctx, K.hand("R").links, ents)[a:b].any()
    l = K.touching(ctx, K.hand("L").links, ents)[a:b].any()
    return "L" if (l and not r) else "R"


def check_reach(ctx):
    return K.check_path_ratio(drawer_hand(ctx), "E1")(ctx)


def check_time(ctx):
    """Time from the first wrist's movement onset (either hand) before E1 to E7."""
    f1 = ctx.event("E1")
    on = [K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")]
    on = [x for x in on if x is not None]
    side = "R"
    if on:
        side = ("R", "L")[[K.onset(ctx, s_, 0, f1) for s_ in ("R", "L")].index(min(on))]
    return K.check_time_band(("onset", side, "E1"), "E7", TIME_FULL, TIME_ZERO)(ctx)


def ev_check(eid, done, missing):
    return K.check_event(eid, done, missing)


def check_home_both(ctx):
    r, l = K.check_home("R")(ctx), K.check_home("L")(ctx)
    return ItemResult(0.5 * (r.score + l.score), {"R": r.score, "L": l.score}, f"R: {r.note} L: {l.note}")


ITEMS = [
    # ---- Motion (25)
    Item("M1", "motion", "Body", "Phases happen in the stated order", 5,
         K.check_order([("E1", "<", "E2"), ("E2", "<", "E4"), ("E3", "<", "E4"), ("E4", "<", "E5"), ("E2", "<", "E6"),
                        ("E5", "<", "E7"), ("E6", "<", "E7")])),
    Item("M2", "motion", "Pelvis", "The person stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "Body", "The whole action takes a person-like time", 4,
         check_time),
    Item("M4", "motion", "Body", "Physically plausible human motion", 5,
         K.check_plausibility([DRIVER, CAB, KNOB, SCREW, DRAWER]), multiplier="progress"),
    Item("M5", "motion", "Both wrists", "The hands return to their start", 3, check_home_both,
         gate=K.gate_event("E5", "door closed"), gate_label="E5"),
    Item("M6", "motion", "Hand", "The reach to the drawer is direct", 3, check_reach),
    Item("M7", "motion", "Screwdriver", "The screwdriver is put down, not dropped", 3, check_tool_down,
         gate=K.gate_event("E4", "knob tightened"), gate_label="E4"),
    # ---- Contact (30)
    Item("C1", "contact", "Other hand", "\"Hold the knob from the front\" while the screw is turned", 8, check_knob_held,
         gate=K.gate_event("E4", "knob tightened"), gate_label="E4"),
    Item("C2", "contact", "Tool hand", "The screwdriver is turned by its handle in a grip", 6, check_power_grip,
         gate=K.gate_event("E4", "knob tightened"), gate_label="E4"),
    Item("C3", "contact", "All links", "Only the hands handle the parts; arms rest only on the cabinet / drawer / table", 6,
         K.check_allowed_contacts(ALLOWED), multiplier="progress"),
    Item("C4", "contact", "Hand", "The screwdriver is grasped, not pushed around first", 4, check_no_push,
         gate=K.gate_event("E2", "screwdriver taken"), gate_label="E2"),
    Item("C5", "contact", "Screwdriver", "The blade stays in the screw's slot while turning", 6, check_tip_in,
         gate=K.gate_event("E4", "knob tightened"), gate_label="E4"),
    # ---- Manipulation (45)
    Item("X1", "manipulation", "Drawer", "\"Take the screwdriver from the drawer\": the drawer opened", 5,
         ev_check("E1", "Drawer opened at {t}.", "The drawer was not opened (E1).")),
    Item("X2", "manipulation", "Screwdriver", "The screwdriver taken out", 6,
         ev_check("E2", "Screwdriver taken at {t}.", "The screwdriver was not taken out of the drawer (E2).")),
    Item("X3", "manipulation", "Door", "\"Open the cabinet\"", 5,
         ev_check("E3", "Door opened at {t}.", "The cabinet door was not opened (E3).")),
    Item("X4", "manipulation", "Knob", "\"Turn the screw until tight\": the knob no longer wobbles (success criterion)", 17,
         ev_check("E4", "Knob screw tightened at {t}.", "The knob's screw was not tightened with the screwdriver (E4).")),
    Item("X5", "manipulation", "Door", "\"Close the cabinet\"", 5,
         ev_check("E5", "Door closed at {t}.", "The cabinet door was not closed after tightening (E5).")),
    Item("X6", "manipulation", "Drawer", "The drawer closed (success criterion)", 4,
         ev_check("E6", "Drawer closed at {t}.", "The drawer was not closed after taking the screwdriver (E6).")),
    Item("X7", "manipulation", "Scene", "End state: knob tight, door and drawer closed, hands off", 3,
         check_end, gate=K.gate_event("E4", "knob tightened"), gate_label="E4"),
]


def build_rubric() -> Rubric:
    return Rubric(task="cabinet_knob", title="Tighten a loose cabinet knob", items=list(ITEMS), events=list(EVENTS))
