"""cans_in_pantry fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log()
is the scripted ideal (left hand opens the door, right hand moves the three cans, labels turned out in the hand, left
hand closes the door, hands home); its keyword switches make the exploit and failure fakes; EXPLOITS says what each
must (not) earn. taskcheck and tests/test_rubric_cans_in_pantry.py both run them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
CANS = ("can_a", "can_b", "can_c")
SPOTS = {"can_a": (-0.20, 0.25), "can_b": (-0.12, 0.25), "can_c": (-0.04, 0.25)}   # on the shelf (z 0.755)
SHELF_Z = 0.755
Q_OUT = np.array([np.cos(-np.pi / 4), 0.0, 0.0, np.sin(-np.pi / 4)])               # yaw -90: label (+x) toward -y
OPEN_Q = np.radians(75.0)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 45.0):
    return F.null_log(rest(), duration_s)


def yaw_q(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def success_log(*, side: str = "R", door_side: str = "L", label_out: bool = True, n_cans: int = 3,
                door_by_hand: bool = True, close: bool = True, close_s: float = 1.5, slow: float = 1.0,
                return_home: bool = True, grip_ratio: float = 5.0, drop: str | None = None,
                past: str | None = None, stack: bool = False, knock: str | None = None, slide: str | None = None,
                flick: str | None = None, tip: str | None = None, push_first: str | None = None,
                tote_shift: float = 0.0, forearm_close: bool = False, tap: bool = False, duration_s: float = 45.0):
    """The scripted ideal and its variants: side (hand moving the cans), door_side (hand on the door), label_out (turn
    the label out while carried), n_cans, door_by_hand (False: the door swings with no hand on it), close, close_s
    (closing duration), slow, return_home, grip_ratio, drop (can let go 6 cm above the shelf), past (can set on the
    table outside the cabinet), stack (can_c set on top of can_b), knock (can knocked over after placing), slide (can
    slid out of the tote and onto the shelf without a lift), flick (can flicked), tip (can tipped over in the tote),
    push_first (can pushed 3 cm before its grasp), tote_shift (m the tote is shoved at the end), forearm_close (the door
    swung shut by the left forearm, no hand), tap (a 0.1 s fingertip tap on the dropped can after it lands)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 40.0 * k + 3.0))
    T = lambda v: v * k                                         # noqa: E731
    # ---- open the door (door_side hand on the bar)
    if door_by_hand:
        lay = fl.reach(door_side, "pantry", T(0.5), T(1.5), style="handle")
        fl.grasp(door_side, "pantry", T(1.5), T(3.2), lay, force=6.0)
    fl.actuate("pantry", [(T(1.6), 0.0), (T(3.0), OPEN_Q)])
    if door_by_hand:
        fl.home(door_side, T(3.3), T(4.5))
    t = T(3.5)
    for i, c in enumerate(CANS[:n_cans]):
        p0, q0 = fl.obj_pose(c, 0)
        if tip == c:
            fl.knock_over(c, t, t + T(0.4))
            t += T(1.0)
            continue
        if flick == c:
            fl.reach(side, c, t, t + T(1.0), style="wrap")
            fl.flick(side, c, t + T(1.0))
            t += T(2.0)
            continue
        if push_first == c:
            fl.slide(side, c, t, t + T(0.8), (0.0, -0.03))
            t += T(0.8)
            p0, q0 = fl.obj_pose(c, t)
        lay = fl.reach(side, c, t, t + T(1.2), style="wrap")
        mass = float(fl.obj_const(c).get("mass", 0.35))
        t_close, t_up, t_down = t + T(1.2), t + T(1.5), t + T(3.6)
        tgt = np.array([SPOTS[c][0], SPOTS[c][1], SHELF_Z])
        if past == c:
            tgt = np.array([0.02, 0.06, 0.74])                     # on the table, in front of the cabinet
        if stack and c == "can_c":
            tgt = np.array([SPOTS["can_b"][0], SPOTS["can_b"][1], SHELF_Z + 0.101])
        q1 = Q_OUT if label_out else q0
        z_rel = tgt[2] + (0.06 if drop == c else 0.0)
        t_open = t_down + T(0.4)
        fl.grasp(side, c, t_close, t_open, lay, force=grip_ratio * mass * G / len(lay["contacts"]))
        if slide == c:
            fl.move(c, [(t_up, p0, q0), (t_down, tgt, q1)], slide=True)
        else:
            fl.move(c, [(t_up, p0, q0), (t_down, np.array([tgt[0], tgt[1], z_rel]), q1)],
                    support_after=None if drop == c else ("table" if past == c else
                                                          ("can_b" if (stack and c == "can_c") else "pantry_mount")),
                    arc=0.30)                              # one smooth arc over the tote's rim
            if drop == c:                                           # let go high, falls onto the shelf
                fl.move(c, [(t_open + T(0.05), np.array([tgt[0], tgt[1], z_rel]), q1),
                            (t_open + T(0.35), tgt, q1)], support_after="pantry_mount")
                if tap:
                    fl.touch(F.SOMA.hand(side).distal("index"), c, t_open + T(0.4), t_open + T(0.5), [0.0, -0.03, 0.09],
                             force=1.0)
        t = t_open + T(0.3)
        if knock == c:
            fl.knock_over(c, T(36.0), T(36.4))
    if return_home:
        fl.home(side, t, t + T(1.6))
    # ---- close the door
    tc = t + T(0.5)
    if close and forearm_close:                                 # the left forearm pushes the door's face shut
        fl.actuate("pantry", [(tc + T(1.25), OPEN_Q), (tc + T(1.25) + T(close_s), 0.0)])
        fr_ = fl.fr(tc + T(1.2), tc + T(1.3) + T(close_s))
        pd = fl.obj_pos[fr_, fl.oi("pantry")]
        fl.contact(F.SOMA.hand("L").forearm, "pantry_door", fr_, pd, [0.7, 0.7, 0.0], 5.0)
    elif close:
        lay = fl.reach(door_side, "pantry", tc, tc + T(1.2), style="handle")
        fl.grasp(door_side, "pantry", tc + T(1.2), tc + T(1.3) + T(close_s), lay, force=6.0)
        fl.actuate("pantry", [(tc + T(1.25), OPEN_Q), (tc + T(1.25) + T(close_s), 0.0)])
        if return_home:
            fl.home(door_side, tc + T(1.5) + T(close_s), tc + T(3.0) + T(close_s))
    if tote_shift:
        p, q = fl.obj_pose("tote", 0)
        fl.move("tote", [(T(38.0), p, q), (T(38.5), p + [tote_shift, 0, 0], q)], slide=True)
    return fl.build()


THIRD = 1.0 / 3.0
EXPLOITS = {
    # fakes: the event named after the imitated action must not fire; its items are lost
    "door_without_hand": {"kw": {"door_by_hand": False, "close": False},
                          "why": "the door swings open with no hand on it (mechanism faked) and is never closed",
                          "no_events": ["E2", "E9"], "zero": ["X1", "X6", "X7"]},
    "never_closed": {"kw": {"close": False}, "why": "the door is left open", "no_events": ["E9"],
                     "zero": ["X6", "X7", "C4"]},
    "tipped_in_tote": {"kw": {"tip": "can_a"}, "why": "can A tipped over in the tote, never lifted",
                       "no_events": ["E3", "E4"], "zero": ["X2", "X7"]},
    "slid_not_lifted": {"kw": {"slide": "can_a"}, "why": "can A grasped but slid (never off a support) onto the shelf",
                        "no_events": ["E3", "E4"], "zero": ["X2", "X7"]},
    "flicked": {"kw": {"flick": "can_a"}, "why": "can A flicked out by the palm", "no_events": ["E3", "E4"],
                "zero": ["X2"]},
    "carried_past": {"kw": {"past": "can_a"}, "why": "can A set on the table in front of the cabinet",
                     "events": ["E3"], "no_events": ["E4"], "zero": ["X2", "X7"]},
    "stacked": {"kw": {"stack": True}, "why": "can C stood on top of can B, not on the shelf", "events": ["E7"],
                "no_events": ["E8"], "zero": ["X4", "X7"]},
    "knocked_over": {"kw": {"knock": "can_a"}, "why": "can A knocked over after it was placed", "events": ["E4"],
                     "zero": ["X2", "X7"]},
    "labels_not_out": {"kw": {"label_out": False}, "why": "every can stood with its label away / sideways",
                       "lost_only": {"X5": 6.0, "X7": 5.0}},
    "one_can_only": {"kw": {"n_cans": 1}, "why": "only can A put away", "no_events": ["E5", "E6", "E7", "E8"],
                     "zero": ["X3", "X4", "X7"], "max_total": 65},
    # targeted manner failures: exactly their own items are lost
    "slow": {"kw": {"slow": 3.0, "duration_s": 125.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E10"],
                  "zero": ["M3", "M7"]},
    "crushing_grip": {"kw": {"grip_ratio": 14.0}, "why": "grip 14x the weight", "lost_only": {"C2": 5.0}},
    "slammed_door": {"kw": {"close_s": 0.4}, "why": "the door swung shut in 0.4 s", "lost_only": {"C4": 4.0}},
    "dropped_can": {"kw": {"drop": "can_a"}, "why": "can A let go 6 cm above the shelf",
                    "lost_only": {"C5": 4 * THIRD, "X2": 3.5, "X7": 5.0}},
    "pushed_first": {"kw": {"push_first": "can_a"}, "why": "can A pushed 3 cm along the tote before it is grasped",
                     "lost_only": {"C6": 4 * THIRD}},
    "tote_shoved": {"kw": {"tote_shift": 0.10}, "why": "the tote is shoved 10 cm at the end", "lost_only": {"X7": 5.0}},
    "left_hand_cans": {"kw": {"side": "L", "door_side": "R"}, "why": "the hands swapped (allowed: either hand)",
                       "min_total": 90},
    # review probes: an arm link shuts the door; the release = the end of the grasp
    "forearm_close": {"kw": {"forearm_close": True}, "why": "the door swung shut by the left forearm (a manner: C3 only)",
                      "events": ["E9"], "min_total": 93},
    "dropped_then_tapped": {"kw": {"drop": "can_a", "tap": True}, "why": "can A dropped 6 cm, then a fingertip tap after "
                            "it lands (must still count as dropped)", "lost_only": {"C5": 4 * THIRD, "X2": 3.5, "X7": 5.0}},
}
