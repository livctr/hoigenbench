"""replace_tp_roll fake logs v6 (2026-12-06; v1-v5: spring spindle; docs/AUTHORING.md section 9), built
with hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log; seated body). success_log(): the right hand
lifts the empty core straight up off the upright post and sets it on the table; it takes the new roll from the table,
carries it over the post and lowers it until it rests on the flange; it lets go and both hands return.
Keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
HOLDER, CORE, ROLL = "holder", "holder_tube", "roll"
S = F.S
UP = np.array([0.0, 0.0, 1.0])


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def success_log(*, side: str = "R", core_off: bool = True, roll_on: bool = True, core_to: str = "table",
                roll_floor: bool = False, core_untouched: bool = False, roll_untouched: bool = False,
                hold_end: bool = False, roll_force: float = 3.0, core_force: float = 1.0, strike: float = 0.0,
                roll_link: str | None = None, slow: float = 1.0, return_home: bool = True, duration_s: float = 60.0):
    """The scripted ideal and its variants: side (the working hand); core_off / roll_on (each step done); core_to
    ('table' | 'floor'); roll_floor (the roll dropped on the floor and picked up again); core_untouched /
    roll_untouched (moves with nobody on it: tampered); hold_end (the hand never lets go of the roll); roll_force /
    core_force (N per contact); strike (N of a forearm hit on the holder); roll_link (the link on the roll instead of
    the index); slow; return_home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 16.0 * k + 3.0))
    T = lambda v: v * k                                          # noqa: E731
    C = fl.obj_const(HOLDER)
    H = SOMA.hand(side)
    base = np.asarray(C["post_base_world"], float)
    plen = float(C["post_len"])
    t = T(1.0)
    if strike > 0:
        fl.contact(f"{'Right' if side == 'R' else 'Left'}ForeArm", HOLDER, fl.fr(t + T(0.6), t + T(0.8)),
                   base + np.array([0.0, 0.0, 0.03]), np.array([1.0, 0.0, 0.0]), strike)
    if core_off:
        p_c, q_c = fl.obj_pose(CORE, t)
        fl.hand_track(side, [(t, None, None), (t + T(1.0), p_c + 0.06 * UP, None)], arc=0.05)
        t += T(1.0)
        ro = float(fl.obj_const(CORE)["od"]) / 2
        lay = {"contacts": {H.distal("thumb"): ((ro, 0, 0), (-1.0, 0, 0)), H.distal("index"): ((-ro, 0, 0), (1.0, 0, 0))}}
        if not core_untouched:
            fl.grasp(side, CORE, t, t + T(2.0), lay=lay, force=core_force)
        p_end, sup = ((np.array([0.25, -0.05, 0.0225]), "floor") if core_to == "floor"
                      else (np.array([0.02, 0.24, 0.74 + 0.0505]), "table"))
        fl.move(CORE, [(t, p_c, q_c), (t + T(0.8), p_c + (plen + 0.03) * UP, q_c), (t + T(2.0), p_end, q_c)],
                support_after=sup)
        t += T(2.0)
    if roll_on:
        p_r, q_r = fl.obj_pose(ROLL, t)
        fl.hand_track(side, [(t, None, None), (t + T(1.0), p_r + 0.10 * UP, None)], arc=0.05)
        t += T(1.0)
        rr = float(fl.obj_const(ROLL)["od"]) / 2
        ln = roll_link or H.distal("index")
        lay = {"contacts": {H.distal("thumb"): ((rr, 0, 0), (-1.0, 0, 0)), ln: ((-rr, 0, 0), (1.0, 0, 0))}}
        if not roll_untouched:
            fl.grasp(side, ROLL, t, (fl.T / fl.hz if hold_end else t + T(2.7)), lay=lay, force=roll_force)
        p_on = base + np.array([0.0, 0.0, float(fl.obj_const(ROLL)["length"]) / 2 + 0.0005])
        rk = [(t, p_r, q_r)]
        if roll_floor:
            rk += [(t + T(0.5), np.array([0.20, 0.0, rr]), q_r), (t + T(1.0), p_r + 0.05 * UP, q_r)]
        rk += [(t + T(1.6), p_on + (plen + 0.03) * UP, q_r), (t + T(2.5), p_on, q_r)]
        fl.move(ROLL, rk, support_after=HOLDER)
        if roll_floor:
            fl.support[ROLL][fl.fr(t + T(0.5), t + T(0.6))] = "floor"
        t += T(2.7)
    if return_home and not hold_end:
        fl.home(side, t, t + T(1.5))
    return fl.build()


EXPLOITS = {
    "nothing_done": {"kw": {"core_off": False, "roll_on": False}, "why": "nothing is changed",
                     "no_events": ["E1"], "zero": ["X1", "X2", "X3", "X4"]},
    "core_moves_by_itself": {"kw": {"core_untouched": True}, "why": "the core leaves the post with nobody on it (tampered)",
                             "no_events": ["E1"], "zero": ["X1", "X2", "X3", "X4"]},
    "core_left_on": {"kw": {"core_off": False}, "why": "the new roll is put on top of the empty core",
                     "no_events": ["E1", "E2"], "zero": ["X1", "X2", "X3", "X4"]},
    "no_new_roll": {"kw": {"roll_on": False}, "why": "the core taken off, no roll put on",
                    "events": ["E1"], "no_events": ["E2", "E3"], "zero": ["X2", "X3", "X4"]},
    "roll_moves_by_itself": {"kw": {"roll_untouched": True}, "why": "the roll arrives on the post untouched",
                             "events": ["E1"], "no_events": ["E2"], "zero": ["X2", "X3", "X4"]},
    "hand_stays_on": {"kw": {"hold_end": True}, "why": "the hand never lets go of the roll", "events": ["E2"],
                      "no_events": ["E3"], "zero": ["X3", "X4"]},
    # manner losses stay in their items
    "core_to_floor": {"kw": {"core_to": "floor"}, "why": "the empty core dropped on the floor", "events": ["E1", "E3"],
                      "lost_only": {"C2": 3.0}},
    "roll_dropped": {"kw": {"roll_floor": True}, "why": "the new roll dropped on the floor and picked up again",
                     "events": ["E2", "E3"], "lost_includes": ["C2"]},
    "core_yanked": {"kw": {"core_force": 40.0}, "why": "the core pinched with 40 N by thumb and index (an opposing pair: "
                    "no net force)", "min_total": 98},
    "roll_crushed": {"kw": {"roll_force": 25.0}, "why": "the roll squeezed with 25 N per contact (50 N summed)",
                     "lost_only": {"C4": 6.0}},
    "holder_struck": {"kw": {"strike": 40.0}, "why": "a forearm knocks the holder with 40 N", "lost_includes": ["C5"]},
    "forearm_on_roll": {"kw": {"roll_link": "RightForeArm"}, "why": "the forearm pins the roll (C1 loses)",
                        "events": ["E2", "E3"], "lost_includes": ["C1"], "min_total": 85},
    "left_hand": {"kw": {"side": "L"}, "why": "the left hand does it all", "events": ["E1", "E2", "E3", "E4"],
                  "min_total": 90},
    "slow": {"kw": {"slow": 6.0, "duration_s": 90.0}, "why": "the same performance 6x slower", "lost_includes": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E4"],
                  "zero": ["M3"]},
}
