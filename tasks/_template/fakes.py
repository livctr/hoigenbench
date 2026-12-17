"""TEMPLATE fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's real rest frame
(source/rest_log, written by `hgb taskcheck _template --write-rest`). success_log() is the scripted ideal; its keyword
switches make the exploit and failure fakes; EXPLOITS says what each must (not) earn. taskcheck and
tests/test_taskkit_template.py both run them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
PLACE_XY = (-0.06, 0.24)          # the placemat's centre (rubric.py PLACEMAT)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def success_log(*, side: str = "R", push: bool = False, no_lift: bool = False, carried_past: bool = False,
                knock: bool = False, flick: bool = False, slow: float = 1.0, return_home: bool = True,
                grip_ratio: float = 5.0, left_moves: float = 0.0, tilt_deg: float = 0.0, slam: bool = False,
                duration_s: float = 12.0):
    """The scripted ideal (right hand: reach, wrap grasp, lift, carry, set down on the placemat, release, home) and its
    variants: side "L" (the other hand does it), push (slid along the table by the palm, no grasp), no_lift (grasped
    and slid on the table, never lifted), carried_past (placed beyond the placemat), knock (placed, then knocked over),
    flick (knocked into the air), slow (time scale), return_home, grip_ratio (sum of hand normal forces / weight),
    left_moves (m the left wrist rises), tilt_deg (tilt while carried), slam (set down with a 40 N impact)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 12.0 * k + 2.0))
    p0, q0 = fl.obj_pose("glass", 0)
    z0 = p0[2]
    mass = float(fl.obj_const("glass").get("mass", 0.2))
    place = np.array([PLACE_XY[0] - (0.20 if carried_past else 0.0), PLACE_XY[1], z0])
    t_reach, t_close, t_lift, t_over, t_down, t_open, t_home = (v * k for v in (1.0, 2.0, 2.4, 3.6, 4.4, 4.8, 6.4))
    if push:
        fl.slide(side, "glass", t_close, t_down, place[:2] - p0[:2])
        if return_home:
            fl.home(side, t_open, t_home)
    elif flick:
        fl.flick(side, "glass", t_close)
        if return_home:
            fl.home(side, t_close + 0.6, t_home)
    else:
        lay = fl.reach(side, "glass", t_reach, t_close, style="wrap")
        force = grip_ratio * mass * G / len(lay["contacts"])
        fl.grasp(side, "glass", t_close, t_open, lay, force=force)
        if no_lift:
            fl.move("glass", [(t_lift, p0, q0), (t_down, place, q0)], slide=True)
        else:
            fl.move("glass", [(t_lift, p0, q0), (t_down, place, q0)], support_after="table", arc=0.12)   # one arc
            if tilt_deg:                             # tilted on the way (a smooth sin profile over the carry)
                i, fr = fl.oi("glass"), fl.fr(t_lift, t_down)
                u = (fl.t[fr] - t_lift) / (t_down - t_lift)
                tilt = F.S.qaxis([1.0, 0, 0], np.radians(tilt_deg) * np.sin(np.pi * u))
                fl.obj_quat[fr, i] = F.S.qmul(tilt, fl.obj_quat[fr, i])
        if return_home:
            fl.home(side, t_open + 0.1, t_home)
        if slam:
            f = fl.fr(t_down, t_down + 0.05)
            fl.contact("glass", "table", f, np.broadcast_to(place, (len(f), 3)), [0, 0, -1.0], 40.0)
    if knock:
        fl.knock_over("glass", t_home + 0.5, t_home + 0.9)
    if left_moves > 0:
        lp, lq = fl.hand_pose("L", 0)
        fl.hand_track("L", [(t_lift, None, None), (t_over, lp + [0, 0, left_moves], None), (t_home, lp, lq)])
    return fl.build()


EXPLOITS = {
    # fakes: the event named after the imitated action must not fire; its items must be lost
    "push_instead_of_grasp": {"kw": {"push": True}, "why": "slid onto the placemat by the palm, never grasped",
                              "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "C1"], "max_total": 10},
    "other_hand": {"kw": {"side": "L"}, "why": "the left hand does the right hand's job",
                   "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "M3"], "max_total": 10},
    "never_lifted": {"kw": {"no_lift": True}, "why": "grasped, then slid on the table onto the placemat",
                     "events": ["E2"], "no_events": ["E3", "E4"], "zero": ["X1", "X2"], "max_total": 30},
    "carried_past": {"kw": {"carried_past": True}, "why": "carried over the placemat and set down beyond it",
                     "events": ["E3"], "no_events": ["E4"], "zero": ["X2"]},
    "knocked_over": {"kw": {"knock": True}, "why": "placed, then knocked over before the end",
                     "events": ["E4"], "lost_only": {"X4": 10 / 3}},
    "flicked": {"kw": {"flick": True}, "why": "knocked into the air by the palm, not carried",
                "no_events": ["E2", "E3"], "zero": ["X1", "X2"], "max_total": 5},
    # targeted manner failures: exactly their own item is lost
    "slow": {"kw": {"slow": 3.0, "duration_s": 40.0}, "why": "the same performance 3x slower", "lost_only": ["M4"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hand stays where it let go",
                  "no_events": ["E6"], "zero": ["M4"]},
    "crushing_grip": {"kw": {"grip_ratio": 14.0}, "why": "grip 14x the weight", "lost_only": {"C2": 5.0}},
    "left_wanders": {"kw": {"left_moves": 0.10}, "why": "the left wrist rises 10 cm", "lost_only": ["M3"]},
    "tipped_carry": {"kw": {"tilt_deg": 50.0}, "why": "carried tilted 50 deg (the wrist turns with it, so the carry's "
                     "smoothness M7 changes too)", "lost_only": ["X5", "M7"]},
    "slammed_down": {"kw": {"slam": True}, "why": "set down with a 40 N impact", "lost_only": {"C5": 4.0}},
}
