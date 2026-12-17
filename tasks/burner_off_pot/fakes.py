"""burner_off_pot fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log). success_log(): the right hand turns the knob from 150 deg to OFF (the knob's frame and extra/knob_q
via FakeLog.actuate), lets go, then grips the pan's handle and turns the pan 90 deg on its burner (handle from front-
right to back-right), lets go, returns home. Keyword switches make the fakes; EXPLOITS lists them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return S.qaxis([0.0, 0.0, 1.0], a)


def handle_layout(side="R"):
    """A grip of the stick handle (pan frame: the handle along +x, its centre (0.174, 0, 0.087)): palm on top, thumb on
    the side, three fingers under it."""
    h = SOMA.hand(side)
    c = np.array([0.174, 0.0, 0.087])
    up, side_v = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
    under = np.array([0.0, 0.3, 1.0]) / np.linalg.norm([0.0, 0.3, 1.0])
    contacts = {h.palm: (c + [0.0, 0.0, 0.007], -up), h.distal("thumb"): (c + [-0.02, 0.012, 0.0], -side_v)}
    for k, l in enumerate([h.fingers["index"][1], h.fingers["middle"][1], h.fingers["ring"][1]]):
        contacts[l] = (c + [-0.02 + 0.02 * k, -0.004, -0.007], under)
    return {"style": "handle", "palm": (c + [0.0, 0.0, 0.04], F.frame_from([0, 0, 1.0], [-1.0, 0, 0])),
            "contacts": contacts}


def success_log(*, knob_side: str = "R", knob_off: bool = True, fake_knob: bool = False, pot_first: bool = False,
                turn_deg: float = 90.0, push_body: bool = False, lift: float = 0.0, slow: float = 1.0,
                return_home: bool = True, nudge: bool = False, knob_end_deg: float = 0.0, pan: bool = True,
                duration_s: float = 30.0):
    """The ideal and its variants: knob_side "L" (the left hand turns the knob); knob_off=False (the knob is never
    touched); fake_knob (extra/knob_q drops to 0 with the knob's frame unchanged: a tampered log); pot_first (the pan is
    turned before the knob); turn_deg (how far the pan is turned; 10 = the handle still past the edge); push_body (the
    pan is turned by pushing its body with the palm, not by the handle); lift (m the pan is lifted while turned); nudge
    (the handle pushed inward by an open hand: palm and finger pads on one side, no grip: a review probe); knob_end_deg (the
    knob let go short of OFF, inside the detent); pan=False (the pan is never touched)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 12.0 * k + 3.0))
    c_knob = fl.obj_const("knob")
    q_on = float(c_knob["burner"]["q0"])
    pp0, pq0 = fl.obj_pose("pot", 0)
    ts = lambda v: v * k
    # knob phase and pan phase times (swapped when pot_first)
    tk = [ts(v) for v in (0.8, 1.8, 2.0, 3.0, 3.3)]       # reach, grip, turn start, turn end, release
    tp = [ts(v) for v in (3.6, 4.6, 4.8, 6.6, 6.9)]
    if pot_first:
        tk, tp = [v + ts(2.8) for v in tk], [v - ts(2.8) for v in tp]
    t_home0 = max(tk[4], tp[4]) + ts(0.2)
    # ---- knob ----
    if knob_off and not fake_knob:
        lay = fl.reach(knob_side, "knob", tk[0], tk[1])
        fl.grasp(knob_side, "knob", tk[1], tk[4], lay, force=2.0)
        fl.actuate("knob", [(0.0, q_on), (tk[2], q_on), (tk[3], np.radians(knob_end_deg))])
        if knob_side == "L" and return_home:
            fl.home("L", tk[4], tk[4] + ts(1.2))
    else:
        fl.actuate("knob", [(0.0, q_on), (1.0, q_on)])
    if fake_knob:
        q = np.full(fl.T, q_on)
        q[fl.fr(ts(3.0))] = 0.0
        fl.set_extra("knob_q", q)
    # ---- pan ----
    if not pan:
        pass
    elif push_body:
        # the open palm on the pan's (hot) body, inside the rim radius, turning it: no handle contact
        lay = handle_layout("R")
        p1, q1 = fl.grip_pose("R", "pot", tp[1], lay)
        fl.hand_track("R", [(tp[0], None, None), (tp[1], p1 + [-0.17, 0.0, 0.0], q1)], arc=0.06)
        keys = [(tp[2] + i * (tp[3] - tp[2]) / 4, pp0, S.qmul(qz(np.radians(turn_deg) * i / 4), pq0)) for i in range(5)]
        fl.move("pot", keys, slide=True)
        fl.touch(SOMA.hand("R").palm, "pot", tp[1], tp[3] + ts(0.1), [-0.06, -0.06, 0.06], normal=[0.7, 0.7, 0.0],
                 force=3.0)
        fl.grasp("R", "pot", tp[1], tp[4], {"style": "handle", "palm": lay["palm"], "contacts": {}}, force=0.0)
    elif nudge:
        lay = handle_layout("R")
        p1, q1 = fl.grip_pose("R", "pot", tp[1], lay)
        fl.hand_track("R", [(tp[0], None, None), (tp[1], p1, q1)], arc=0.06)
        keys = [(tp[2] + s * (tp[3] - tp[2]), pp0, S.qmul(qz(np.radians(turn_deg) * s), pq0)) for s in np.linspace(0, 1, 7)]
        fl.move("pot", keys, slide=True, support_after="cooktop")
        h = SOMA.hand("R")
        c = np.array([0.174, 0.0, 0.087])
        for j, l in enumerate([h.palm, h.fingers["index"][1], h.fingers["middle"][1], h.fingers["ring"][1]]):
            fl.touch(l, "pot", tp[1], tp[3] + ts(0.1), c + [-0.03 + 0.02 * j, -0.012, 0.0], normal=[0, 1.0, 0], force=2.0)
        # the hand rides with the handle while pushing
        fl.grasp("R", "pot", tp[1], tp[4], {"style": "handle", "palm": lay["palm"], "contacts": {}}, force=0.0)
    else:
        lay = handle_layout("R")
        p1, q1 = fl.grip_pose("R", "pot", tp[1], lay)
        fl.hand_track("R", [(tp[0], None, None), (tp[1], p1, q1)], arc=0.06)
        fl.grasp("R", "pot", tp[1], tp[4], lay, force=3.0)
        n = 6
        keys = []
        for i in range(n + 1):
            s = i / n
            z = lift * np.sin(np.pi * s)
            keys.append((tp[2] + s * (tp[3] - tp[2]), pp0 + [0, 0, z], S.qmul(qz(np.radians(turn_deg) * s), pq0)))
        fl.move("pot", keys, slide=lift == 0.0, support_after="cooktop")
    if return_home:
        fl.home("R", t_home0, t_home0 + ts(1.4))
    return fl.build()


EXPLOITS = {
    "knob_left_on": {"kw": {"knob_off": False}, "no_events": ["E2", "E3"], "zero": ["X1"], "gated": ["X2", "X6"],
                     "why": "the pan is turned but the burner is never turned off"},
    "knob_signal_faked": {"kw": {"knob_off": False, "fake_knob": True}, "no_events": ["E3"], "zero": ["X1"],
                          "why": "the knob's joint signal drops to OFF with its frame unchanged (a tampered log)"},
    "other_hand_knob": {"kw": {"knob_side": "L"}, "no_events": ["E2", "E3"], "zero": ["X1"],
                        "why": "the left hand turns the knob off"},
    "pan_first": {"kw": {"pot_first": True}, "zero": ["M7"], "why": "the pan is turned before the burner is off"},
    "handle_still_past_edge": {"kw": {"turn_deg": 10.0}, "no_events": ["E6"], "zero": ["X3"],
                               "why": "the pan turned only 10 deg: the handle still sticks out"},
    "pushed_by_its_body": {"kw": {"push_body": True}, "no_events": ["E5", "E6"], "zero": ["X3", "C2", "C3"],
                           "why": "the pan turned by pushing its (hot) body with the palm"},
    "pan_lifted_high": {"kw": {"lift": 0.10}, "lost_only": {"X5": 3.0}, "why": "the pan is lifted 10 cm while turned"},
    "handle_nudged": {"kw": {"nudge": True}, "lost_only": ["C2"],
                      "why": "the handle pushed inward with an open hand (no grip): the outcome counts, the manner "
                             "item C2 does not (AUTHORING 14 hole 5)"},
    "knob_rests_in_detent": {"kw": {"knob_end_deg": 8.0}, "lost_only": [],
                             "why": "the knob let go at 8 deg, inside the OFF detent (off <= 10 deg)"},
    "knob_only": {"kw": {"pan": False}, "zero": ["X3", "C3"], "no_events": ["E5", "E6"],
                  "why": "the burner off and the pan never turned: the pan's end-state quarters and C3 do not pay "
                         "(AUTHORING 14 hole 8)"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": {"M4": 3.0}, "why": "3x slower"},
}
