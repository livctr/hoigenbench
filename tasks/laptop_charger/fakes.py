"""laptop_charger fake logs. The real rest frame (source/rest_log, written by `hgb taskcheck
laptop_charger`: table, chair, laptop with its lid and port, the BUILT plug and cable; since 2026-11-21: until then
the rest log was grafted with the PLANNED plug, F.graft, constants a2b_devices.plug_const, from scene.pending_objects). success_log() is the scripted ideal: the right fingertip lifts the lid by its front edge to 110 deg and lets go,
the left hand pinches the plug, lifts it, turns it to the port's axis 2 cm in front of the mouth, pushes it in to full
depth (6.65 mm), lets go, both hands go home. The lid is scripted as the lid object's pose (the hinge geometry from the
constants) and extra/laptop_lid_q. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.sim.objects import a2b_devices as AD
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
HOST, PLUG, LID = "laptop", "plug", "laptop_lid"


def _yawq(deg):
    a = np.radians(float(deg)) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def plug_rest_pose(spec_pos, yaw_deg):
    """The plug lying flat: its axis (local z) horizontal along yaw, its width (local x) horizontal, thin (local y)
    vertical."""
    # base orientation: local z -> world +x, local x -> world +y, local y -> world +z; then yaw about world z
    R0 = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]])        # columns = local x, y, z in world
    q0 = S.mat2q(R0)
    return np.asarray(spec_pos, float), S.qmul(_yawq(yaw_deg), q0)


@lru_cache(maxsize=1)
def rest():
    """The real rest log as is (source/rubric.md section 9): the plug and its cable are BUILT now (task.yaml scene.objects `plug`,
    builder usb_c_cable), so source/rest_log already carries the logged plug and the cable's entity; grafting the
    planned plug again would add a second object named `plug`."""
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def port_world(fl, t=0.0):
    c = fl.obj_const(HOST)["port"]
    ph, qh = fl.obj_pose(HOST, t)
    return (ph + S.qrot(qh, np.asarray(c["centre_local"], float)), S.qrot(qh, np.asarray(c["axis_local"], float)),
            S.qrot(qh, np.asarray(c["width_axis_local"], float)))


def plug_quat_for(axis, width):
    z = axis / np.linalg.norm(axis)
    x = width - z * (width @ z)
    x = x / np.linalg.norm(x)
    return S.mat2q(np.stack([x, np.cross(z, x), z], axis=1))


def set_lid(fl, keys, toucher=None):
    """Lid angle keyframes [(t, deg)] (min-jerk): extra/laptop_lid_q and the lid object's pose about the hinge."""
    c = fl.obj_const(HOST)["lid"]
    q = fl.extra.get(f"{HOST}_lid_q", np.zeros(fl.T)).copy()
    for (t0, a0), (t1, a1) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        q[fr] = np.radians(a0) + F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9)) * np.radians(a1 - a0)
        q[fl.fr(t1)] = np.radians(a1)
    fl.extra[f"{HOST}_lid_q"] = q
    pb, qb = fl.obj_pose(HOST)
    hinge = np.asarray(c["hinge_local"], float)
    ax = np.asarray(c["axis_local"], float)
    i = fl.oi(LID)
    for k in range(fl.T):
        qr = np.r_[np.cos(q[k] / 2), np.sin(q[k] / 2) * ax]
        fl.obj_quat[k, i] = S.qmul(qb[k], qr)
        fl.obj_pos[k, i] = pb[k] + S.qrot(qb[k], hinge)


def lid_edge_world(fl, t):
    c = fl.obj_const(HOST)["lid"]
    pl, ql = fl.obj_pose(LID, t)
    loc = np.asarray(c["front_edge_local"], float) - np.asarray(c["hinge_local"], float)
    return pl + S.qrot(ql, loc)


def success_log(*, lid_deg: float = 110.0, lid_hand: str = "R", edge: bool = True, throw: bool = False,
                tip_base: bool = False, depth_frac: float = 1.0, side: str = "L", teleport: bool = False,
                yank: bool = False, skew_deg: float = 0.0, slow: float = 1.0, home: bool = True, jam: float = 0.0,
                duration_s: float = 40.0):
    """lid_deg (where the lid ends); edge off (lifted from the lid's middle, 10 cm in); throw (flung open: 600 deg/s);
    tip_base (the base's front lifts 2 cm as the lid opens); depth_frac (0.4 = jammed); side ("R": the right hand
    inserts); teleport; yank; skew_deg; slow; home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 14.0 * k + 3.0))
    T = lambda x: x * k
    # ---- lid
    c = fl.obj_const(HOST)["lid"]
    t_open, t_up = T(1.5), (T(1.7) if throw else T(3.5))
    e0 = lid_edge_world(fl, 0.0)
    touch_off = np.array([0.0, 0.0, 0.0]) if edge else np.array([0.0, 0.10, 0.0])
    fl.hand_track(lid_hand, [(T(0.4), None, None), (t_open, e0 + touch_off + [0, -0.03, -0.01], fl.hand_pose(lid_hand, 0)[1])],
                  arc=0.05)
    set_lid(fl, [(t_open, 0.0), (t_up, lid_deg)])
    for kk in fl.fr(t_open, t_up):
        pass
    # the touching fingertip rides on the lid edge while it opens
    tip = F.SOMA.hand(lid_hand).distal("index") if hasattr(F, "SOMA") else None
    from hoigenbench.rubric.anatomy import SOMA as _S
    tip = _S.hand(lid_hand).distal("index")
    loc_touch = (np.asarray(c["front_edge_local"], float) - np.asarray(c["hinge_local"], float)) + \
        np.array([0.0, touch_off[1], -float(c["thickness"])])
    fl.touch(tip, LID, t_open - T(0.2), t_up, loc_touch, normal=[0, 0, 1.0], force=5.0)
    if tip_base:
        pb0, qb0 = fl.obj_pose(HOST, 0.0)
        fl.move(HOST, [(t_open, pb0, qb0), (t_open + T(0.8), pb0 + [0, 0, 0.02], qb0), (t_up, pb0, qb0)],
                support_after="table")
        set_lid(fl, [(t_open, 0.0), (t_up, lid_deg)])
    fl.home(lid_hand, t_up + T(0.2), t_up + T(1.6))
    # ---- plug
    mouth, ax, wd = port_world(fl)
    q_in = plug_quat_for(ax, wd)
    full = float(fl.obj_const(HOST)["port"]["plug_depth_full"])
    p0, q0 = fl.obj_pose(PLUG, 0.0)
    pre = mouth - 0.02 * ax
    seat = mouth + depth_frac * full * ax
    t0 = T(5.0)
    if teleport:
        fl.move(PLUG, [(t0 + T(3.0), p0, q0), (t0 + T(3.1), seat, q_in)], support_after=None)
    else:
        lay = fl.reach(side, PLUG, t0, t0 + T(1.2), style="pinch")
        t_rel = t0 + T(4.2)
        fl.grasp(side, PLUG, t0 + T(1.2), t_rel, lay, force=1.5)
        rot = S.qmul(np.array([np.cos(np.radians(skew_deg) / 2), 0, 0, np.sin(np.radians(skew_deg) / 2)]), q_in)
        near = mouth - 0.012 * ax
        fl.move(PLUG, [(t0 + T(1.3), p0, q0), (t0 + T(1.8), p0 + [0, 0, 0.03], q0), (t0 + T(2.5), pre, rot),
                       (t0 + T(2.8), near, rot), (t0 + T(3.1), mouth - 0.005 * ax, q_in), (t0 + T(3.6), seat, q_in)],
                support_after=None)
        fr = fl.fr(t0 + T(3.3), t0 + T(3.7))
        fl.contact(PLUG, HOST, fr, np.broadcast_to(mouth, (len(fr), 3)), np.broadcast_to(ax, (len(fr), 3)), 8.0)
    t_end_seat = t0 + T(8.0) if yank else fl.T / fl.hz
    fr = fl.fr(t0 + T(3.6), t_end_seat)
    fl.contact(PLUG, HOST, fr, np.broadcast_to(mouth, (len(fr), 3)), np.broadcast_to(ax, (len(fr), 3)), 1.0)
    if jam:                        # hole 24: pressed on 0.45-0.55 s after the seat, the hand still on
        fr = fl.fr(t0 + T(3.6) + 0.45, t0 + T(3.6) + 0.55)
        fl.contact(PLUG, HOST, fr, np.broadcast_to(mouth, (len(fr), 3)), np.broadcast_to(ax, (len(fr), 3)), jam)
    if yank:
        lay2 = fl.reach(side, PLUG, t0 + T(6.0), t0 + T(7.0), style="pinch")
        fl.grasp(side, PLUG, t0 + T(7.0), t0 + T(9.0), lay2, force=1.5)
        fl.move(PLUG, [(t0 + T(7.5), seat, q_in), (t0 + T(8.5), pre + [0, 0, 0.02], q_in)], support_after=None)
    if home and not teleport:
        fl.home(side, t0 + (T(9.0) if yank else T(4.2)), t0 + (T(10.5) if yank else T(5.8)))
    return fl.build()


from hoigenbench.rubric.anatomy import SOMA  # noqa: E402
K_PALM = {"R": SOMA.hand("R").palm, "L": SOMA.hand("L").palm}

EXPLOITS = {
    "lid_left_shut": {"kw": {"lid_deg": 0.0}, "no_events": ["E2", "E3"], "zero": ["X1"], "gated": ["C2", "C6"],
                      "why": "the lid is never opened (the plug half still scores)"},
    "lid_half_open": {"kw": {"lid_deg": 70.0}, "zero": ["X1"], "no_events": ["E3"],
                      "why": "the lid is left at 70 deg"},
    "lid_to_stop": {"kw": {"lid_deg": 135.0}, "zero": ["X1"], "why": "the lid pushed back to the 135 deg stop"},
    "lid_thrown": {"kw": {"throw": True}, "lost_only": ["C6"],
                   "why": "the lid flung open (110 deg in 0.2 s)"},
    "lid_from_middle": {"kw": {"edge": False}, "lost_only": ["C2"], "why": "lifted from the lid's middle, 10 cm in"},
    "base_tipped": {"kw": {"tip_base": True}, "lost_only": ["C3"], "why": "the base's front lifts 2 cm while opening"},
    "other_hand_plug": {"kw": {"side": "R"}, "no_events": ["E4", "E5", "E7"], "zero": ["X2", "X4"], "gated": ["X5", "C5"],
                        "why": "the right hand inserts the plug"},
    "teleported": {"kw": {"teleport": True}, "no_events": ["E7"], "zero": ["X4"],
                   "why": "the plug appears seated with no hand on it (a tampered log)"},
    "jammed_at_mouth": {"kw": {"depth_frac": 0.4}, "no_events": ["E7", "E8"], "zero": ["X4"], "gated": ["X5"],
                        "why": "pushed only 2.7 mm into the port"},
    "pressed_after_seated": {"kw": {"jam": 35.0}, "lost_only": ["C5"], "why": "hole 24: 35 N plug-port force 0.45-0.55 s after the seat, the hand still on (C5 full before)"},
    "yanked_out": {"kw": {"yank": True}, "zero": ["X5"], "why": "pulled back out after the release"},
    "skewed_approach": {"kw": {"skew_deg": 30.0}, "lost_only": ["M5"],
                        "why": "comes in tilted 30 deg, straightened only in the last 7 mm before the mouth"},
    "slow": {"kw": {"slow": 2.0}, "lost_only": ["M3"], "why": "2x slower"},
}


def tap_only_log():
    """AUTHORING 14 holes 1 / 8: the plug touched for 0.3 s and left on the table; nothing else happens."""
    fl = F.FakeLog(rest(), 30.0)
    lay = fl.reach("L", PLUG, 1.0, 2.0, style="pinch")
    fl.grasp("L", PLUG, 2.0, 2.3, lay, force=1.5)
    fl.home("L", 2.4, 3.8)
    return fl.build()


EXPLOITS["plug_tapped_only"] = {"log": tap_only_log, "max_total": 6,
                                "why": "the plug grasped for 0.3 s and left; the laptop untouched (holes 1 / 8)"}
