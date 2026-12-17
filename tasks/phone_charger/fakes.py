"""phone_charger fake logs. The real rest frame (source/rest_log, written by `hgb taskcheck
phone_charger`: table, chair, phone with its port, the BUILT plug and cable; task v2: until then the rest
log was grafted with the PLANNED plug, F.graft, constants a2b_devices.plug_const, pose from scene.pending_objects).
success_log() is the scripted ideal: the left hand rests on the phone, the right pinches the plug, lifts it, turns it
to the port's axis 2 cm in front of the mouth, pushes it in to full depth (6.65 mm), lets go, both hands go home.
Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.sim.objects import a2b_devices as AD
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
HOST, PLUG = "phone", "plug"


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
    """The real rest log as is (task v2): the plug and its cable are BUILT now (task.yaml scene.objects `plug`,
    builder usb_c_cable), so source/rest_log already carries the logged plug (frame = the shell tip, constants =
    a2b_devices.plug_const() + the cable's) and the cable's entity; grafting the planned plug again would add a second
    object named `plug`."""
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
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


def success_log(*, depth_frac: float = 1.0, side: str = "R", steady: bool = True, slide: bool = False,
                teleport: bool = False, yank: bool = False, skew_deg: float = 0.0, slow: float = 1.0,
                home: bool = True, jam: float = 0.0, duration_s: float = 30.0):
    """depth_frac (how far in: 0.4 = jammed at the mouth); side ("L": the left hand inserts); steady off; slide (the
    plug pushed along the table into the port by the palm, never pinched); teleport (the plug appears seated with no
    hand); yank (pulled back out 2 s after the release); skew_deg (the plug arrives tilted, then straightens inside)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 10.0 * k + 3.0))
    T = lambda x: x * k
    mouth, ax, wd = port_world(fl)
    q_in = plug_quat_for(ax, wd)
    full = float(fl.obj_const(HOST)["port"]["plug_depth_full"])
    p0, q0 = fl.obj_pose(PLUG, 0.0)
    pre = mouth - 0.02 * ax
    seat = mouth + depth_frac * full * ax
    if steady:
        lay_l = fl.reach("L", HOST, T(0.6), T(1.8), style="slab")
        fl.grasp("L", HOST, T(1.8), T(6.5), lay_l, force=1.5)
    if teleport:
        fl.move(PLUG, [(T(4.0), p0, q0), (T(4.1), seat, q_in)], support_after=None)
    elif slide:
        fl.reach(side, PLUG, T(1.0), T(2.2))
        fl.move(PLUG, [(T(2.3), p0, q0), (T(3.5), pre + [0, 0, -(pre[2] - p0[2])], q_in),
                       (T(4.6), seat, q_in)], slide=True, support_after=None)
        fl.touch(K_PALM[side], PLUG, T(2.3), T(4.6), [0, 0, -0.02], normal=[0, 0, 1.0], force=3.0)
    else:
        lay = fl.reach(side, PLUG, T(1.0), T(2.2), style="pinch")
        t_rel = T(5.2)
        fl.grasp(side, PLUG, T(2.2), t_rel, lay, force=1.5)
        rot = S.qmul(np.array([np.cos(np.radians(skew_deg) / 2), 0, 0, np.sin(np.radians(skew_deg) / 2)]), q_in)
        near = mouth - 0.012 * ax
        fl.move(PLUG, [(T(2.3), p0, q0), (T(2.8), p0 + [0, 0, 0.03], q0), (T(3.5), pre, rot), (T(3.8), near, rot),
                       (T(4.1), mouth - 0.005 * ax, q_in), (T(4.6), seat, q_in)], support_after=None)
        fr = fl.fr(T(4.3), T(4.7))
        fl.contact(PLUG, HOST, fr, np.broadcast_to(mouth, (len(fr), 3)), np.broadcast_to(ax, (len(fr), 3)), 8.0)
    # the seated plug rests in the port (contact with the phone), until a yank
    t_end_seat = T(9.0) if yank else fl.T / fl.hz
    fr = fl.fr(T(4.6), t_end_seat)
    fl.contact(PLUG, HOST, fr, np.broadcast_to(mouth, (len(fr), 3)), np.broadcast_to(ax, (len(fr), 3)), 1.0)
    if jam:                        # CHOICE PC-Q1: pressed on 0.45-0.55 s after the seat, the hand still on
        fr = fl.fr(T(4.6) + 0.45, T(4.6) + 0.55)
        fl.contact(PLUG, HOST, fr, np.broadcast_to(mouth, (len(fr), 3)), np.broadcast_to(ax, (len(fr), 3)), jam)
    if yank:
        lay2 = fl.reach(side, PLUG, T(7.0), T(8.0), style="pinch")
        fl.grasp(side, PLUG, T(8.0), T(10.0), lay2, force=1.5)
        fl.move(PLUG, [(T(8.5), seat, q_in), (T(9.5), pre + [0, 0, 0.02], q_in)], support_after=None)
    if home:
        fl.home(side, T(5.2) if not yank else T(10.0), (T(6.8) if not yank else T(11.5)))
        fl.home("L", T(6.6), T(8.0))
    return fl.build()


from hoigenbench.rubric.anatomy import SOMA  # noqa: E402
K_PALM = {"R": SOMA.hand("R").palm, "L": SOMA.hand("L").palm}

EXPLOITS = {
    "other_hand": {"kw": {"side": "L", "steady": False}, "no_events": ["E2", "E3", "E5"], "zero": ["X1", "X3"],
                   "gated": ["X4", "C2", "C4"], "max_total": 25, "why": "the left hand inserts the plug"},
    "slid_in": {"kw": {"slide": True}, "no_events": ["E2", "E5"], "zero": ["X1", "X3"], "max_total": 25,
                "why": "the plug is pushed along the table into the port by the palm, never pinched"},
    "teleported": {"kw": {"teleport": True, "steady": False, "home": False}, "no_events": ["E5"], "zero": ["X3"],
                   "max_total": 5, "why": "the plug appears seated with no hand on it (a tampered log)"},
    "jammed_at_mouth": {"kw": {"depth_frac": 0.4}, "no_events": ["E5", "E6"], "zero": ["X3"], "gated": ["X4"],
                        "why": "pushed only 2.7 mm into the port"},
    "pressed_after_seated": {"kw": {"jam": 35.0}, "lost_only": ["C4"], "why": "CHOICE PC-Q1 (hole 24): 35 N plug-port force 0.45-0.55 s after the seat, the hand still on (C4 full before)"},
    "yanked_out": {"kw": {"yank": True}, "zero": ["X4"], "why": "pulled back out after the release"},
    "no_steady": {"kw": {"steady": False}, "lost_only": ["C2"], "why": "the left hand never touches the phone"},
    "skewed_approach": {"kw": {"skew_deg": 30.0}, "lost_only": ["M5"],
                        "why": "comes in tilted 30 deg, straightened only in the last 7 mm before the mouth"},
    "slow": {"kw": {"slow": 2.4}, "lost_only": ["M3"], "why": "2.4x slower"},
}


def tap_only_log():
    """AUTHORING 14 holes 1 / 8: the plug touched for 0.3 s and left on the table; nothing else happens."""
    fl = F.FakeLog(rest(), 30.0)
    lay = fl.reach("R", PLUG, 1.0, 2.0, style="pinch")
    fl.grasp("R", PLUG, 2.0, 2.3, lay, force=1.5)
    fl.home("R", 2.4, 3.8)
    return fl.build()


EXPLOITS["plug_tapped_only"] = {"log": tap_only_log, "max_total": 8,
                                "why": "the plug grasped for 0.3 s and left; the phone untouched (holes 1 / 8)"}
