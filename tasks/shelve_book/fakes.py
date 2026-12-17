"""shelve_book fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log() is
the scripted ideal (right hand: reach, slab grasp of the flat book, lift, turn upright spine out on the way, slide into
the gap, let go, home); its keyword switches make the exploit and failure fakes; EXPLOITS says what each must (not)
earn. taskcheck and tests/test_rubric_shelve_book.py both run them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
Q_UP = np.array([0.70710678, 0.0, -0.70710678, 0.0])      # head (+x) up, spine (-y) toward the person
GAP_ORIGIN = np.array([-0.0430, 0.24, 0.876])               # the book's frame origin when shelved in the gap (centre x -0.057)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def qz(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


def success_log(*, side: str = "R", push: bool = False, flick: bool = False, no_lift: bool = False,
                pose: str = "up", out_m: float = 0.0, past: bool = False, topple: bool = False, slow: float = 1.0,
                return_home: bool = True, grip_ratio: float = 5.0, insert_force: float = 1.0, slide_first: float = 0.0,
                drag: bool = False, nudge: float = 0.0, duration_s: float = 30.0):
    """The scripted ideal and its variants: side; push (slid onto... toward the bookcase by the palm, no grasp); flick;
    no_lift (grasped, slid on the table); pose "up" | "flat" (laid flat on the board) | "spine_in" (upright, spine to
    the back); out_m (left sticking out of the row by this much); past (set down on the table instead); topple (a
    neighbour knocked over at the end); slow; return_home; grip_ratio; insert_force (book-neighbour contact force while it
    slides in, N); slide_first (m the book is slid on the table before the grasp); drag (the book touches the table
    mid-carry); nudge (m a neighbour is pushed during the insertion)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 12.0 * k + 3.0))
    T = lambda v: v * k                                         # noqa: E731
    p0, q0 = fl.obj_pose("book", 0)
    mass = float(fl.obj_const("book").get("mass", 0.65))
    t_reach, t_close, t_lift, t_row, t_in, t_open, t_home = (T(v) for v in (0.8, 2.0, 2.3, 4.6, 5.6, 6.0, 7.6))
    if push:
        fl.slide(side, "book", t_close, t_in, (-0.15, 0.0))
        if return_home:
            fl.home(side, t_open, t_home)
        return fl.build()
    if flick:
        fl.reach(side, "book", t_reach, t_close, style="slab")
        fl.flick(side, "book", t_close)
        if return_home:
            fl.home(side, t_close + T(0.6), t_home)
        return fl.build()
    if slide_first:
        fl.slide(side, "book", T(0.4), T(1.0), (0.0, slide_first))
        p0, q0 = fl.obj_pose("book", T(1.0))
    lay = fl.reach(side, "book", t_reach, t_close, style="slab")
    fl.grasp(side, "book", t_close, t_open, lay, force=grip_ratio * mass * G / len(lay["contacts"]))
    if no_lift:
        fl.move("book", [(t_lift, p0, q0), (t_in, p0 + [-0.12, 0.0, 0.0], q0)], slide=True)
        if return_home:
            fl.home(side, t_open + T(0.1), t_home)
        return fl.build()
    q_end = {"up": Q_UP, "flat": q0, "spine_in": F.S.qmul(qz(180.0), Q_UP)}[pose]
    tgt = GAP_ORIGIN + np.array([0.0, -out_m, 0.0])
    if pose == "flat":
        tgt = np.array([-0.057, 0.20, 0.758])                  # lying flat on the board in front of the gap
    if pose == "spine_in":
        tgt = GAP_ORIGIN + np.array([-0.028, 0.0, 0.0])        # turned 180 deg about z: the frame origin moves to -x
    if past:
        tgt, q_end = np.array([0.05, 0.08, 0.74]), q0
    above = tgt + np.array([0.0, -0.03, 0.04])                  # lined up in front of / above the gap
    fl.move("book", [(t_lift, p0, q0), (t_row, above, q_end)], support_after=None, arc=0.12)
    if drag:                                                    # dips onto the table mid-carry
        f = fl.fr(t_lift + T(1.4), t_lift + T(1.6))
        fl.contact("book", "table", f, fl.obj_pos[f, fl.oi("book")], [0, 0, -1.0], 2.0)
    fl.move("book", [(t_row, above, q_end), (t_in, tgt, q_end)],
            support_after="table" if past else ("hutch" if pose == "flat" else "hutch"))
    if not past:                                               # sliding along the neighbours while going in
        f = fl.fr(t_row + T(0.1), t_in)
        fl.contact("book", "nb_l3", f, fl.obj_pos[f, fl.oi("book")], [-1.0, 0, 0], insert_force)
    if nudge:
        pn, qn = fl.obj_pose("nb_r1", 0)
        fl.move("nb_r1", [(t_row + T(0.2), pn, qn), (t_in, pn + [nudge, 0, 0], qn)], slide=True)
    if return_home:
        fl.home(side, t_open + T(0.1), t_home)
    if topple:
        fl.knock_over("nb_r3", T(9.0), T(9.4), axis=(0.0, 1.0, 0.0))
    return fl.build()


EXPLOITS = {
    # fakes: the event named after the imitated action must not fire; its items are lost
    "push_instead_of_grasp": {"kw": {"push": True}, "why": "slid across the table by the palm, never grasped",
                              "no_events": ["E2", "E3", "E5"], "zero": ["X1", "X2", "X6"], "max_total": 6},
    "flicked": {"kw": {"flick": True}, "why": "flicked by the palm", "no_events": ["E3", "E5"],
                "zero": ["X1", "X2"], "max_total": 10},
    "never_lifted": {"kw": {"no_lift": True}, "why": "grasped, then slid on the table", "events": ["E2"],
                     "no_events": ["E3", "E5"], "zero": ["X1", "X2"], "max_total": 25},
    "laid_flat": {"kw": {"pose": "flat"}, "why": "laid flat on the shelf in front of the gap", "events": ["E3"],
                  "no_events": ["E5"], "zero": ["X2", "X3", "X6"]},
    "spine_in": {"kw": {"pose": "spine_in"}, "why": "shelved upright with the spine to the back (so not in line either)",
                 "events": ["E5"], "lost_only": {"X3": 6.0, "X6": 5.0}},
    "sticking_out": {"kw": {"out_m": 0.05}, "why": "left sticking 5 cm out of the row", "events": ["E5"],
                     "lost_only": {"X3": 3.0, "X6": 5.0}},
    "carried_past": {"kw": {"past": True}, "why": "set down on the table instead of the shelf", "events": ["E3"],
                     "no_events": ["E5"], "zero": ["X2", "X6"]},
    "toppled_neighbour": {"kw": {"topple": True}, "why": "a neighbour knocked over after the book went in",
                          "events": ["E5"], "zero": ["X4", "X6"]},
    # targeted manner failures: exactly their own items are lost
    "slow": {"kw": {"slow": 3.0, "duration_s": 40.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hand stays where it let go", "no_events": ["E6"],
                  "zero": ["M3"]},
    "crushing_grip": {"kw": {"grip_ratio": 14.0}, "why": "grip 14x the weight", "lost_only": {"C2": 5.0}},
    "forced_in": {"kw": {"insert_force": 60.0}, "why": "rammed in with 60 N", "lost_only": {"C4": 4.0}},
    "slid_first": {"kw": {"slide_first": 0.06}, "why": "slid 6 cm across the table before the grasp",
                   "lost_only": {"C6": 4.0}},
    "dragged": {"kw": {"drag": True}, "why": "the book dips onto the table mid-carry",
                "lost_only": {"X5": 5.0, "C1": 3.5}},
    "shoved_neighbour": {"kw": {"nudge": 0.06}, "why": "a neighbour shoved 6 cm along the row (still upright)",
                         "lost_only": {"C5": 4.0, "X4": 7.0, "X6": 5.0}},
    "left_hand": {"kw": {"side": "L"}, "why": "the left hand shelves it (allowed)", "min_total": 90},
}
