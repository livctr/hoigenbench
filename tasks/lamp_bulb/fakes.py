"""lamp_bulb fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck lamp_bulb`). success_log() is the scripted ideal against the PLANNED thread
(extra/<bulb>_thread_{engaged, angle, h} written as the bottle's thread logs them: engaged 1 while the thread holds,
angle 0 at the seat and phi_eng at the free end, h = pitch x angle / 2 pi); keyword switches make the fakes; EXPLOITS
says what each must (not) earn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S
from hoigenbench.sim.objects.thread import THREADS as _THREADS   # noqa: E402
TURNS = float(_THREADS["E26"]["turns"])   # the E26 preset: 2.75 turns from the thread start to the seat
PHI = TURNS * 2 * np.pi
PITCH = float(_THREADS["E26"]["pitch"])   # E26: 1/7 in
ASIDE_OLD = np.array([0.0, -0.10])      # v2: the planned set-aside spot; v3: no shade


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return S.qaxis([0.0, 0.0, 1.0], a)


def turn_keys(t0, t1, p0, q0, dphi, dh, n=10):
    """Object keyframes for a turn of dphi about the vertical with a rise dh, in n segments (slerp-safe)."""
    keys = []
    for k in range(n + 1):
        s = k / n
        keys.append((t0 + s * (t1 - t0), p0 + np.array([0, 0, s * dh]), S.qmul(qz(s * dphi), q0)))
    return keys


def success_log(*, side: str = "R", thread: bool = True, pull_out: bool = False, tamper: bool = False,
                rescrew_old: bool = False,
                grip_force: float = 3.0, slow: float = 1.0, return_home: bool = True, left_turns: bool = False,
                duration_s: float = 45.0):
    """The scripted ideal and its variants: side "L" (the other hand does the bulbs); thread=False (no thread signals:
    today's physics); pull_out (the old bulb is pulled straight out, the thread signal stays engaged); tamper (the thread
    signal drops to free without any turn, and the bulb is lifted); rescrew_old (the old bulb goes back into the socket
    instead of the new one); grip_force
    (N per contact on the bulbs); slow; return_home; left_turns (a review probe: the LEFT hand turns the old bulb out while the
    right hand only joins it for the last 0.3 s before the thread lets go)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 40.0 * k + 3.0))
    T = fl.T
    po0, qo0 = fl.obj_pose("old_bulb", 0)
    pn0, qn0 = fl.obj_pose("new_bulb", 0)
    ts = lambda v: v * k * 0.85             # the script's times compressed to a ~27 s performance
    # ---- 2. the old bulb out ------------------------------------------------------------------------------------------
    eng_o = np.ones(T)
    ang_o = np.zeros(T)
    t_g, t_t1 = ts(6.0), ts(12.0)
    hand = side
    if left_turns:
        lay_l = fl.reach("L", "old_bulb", ts(5.0), t_g, style="pinch")
        fl.grasp("L", "old_bulb", t_g, t_t1 - ts(0.3), lay_l, force=grip_force)
        lay_o = fl.reach(hand, "old_bulb", ts(5.0), t_t1 - ts(0.35), style="pinch")
        fl.grasp(hand, "old_bulb", t_t1 - ts(0.3), ts(14.6), lay_o, force=grip_force)
        fl.home("L", t_t1, t_t1 + ts(1.0))
    else:
        lay_o = fl.reach(hand, "old_bulb", ts(5.0), t_g, style="pinch")
        fl.grasp(hand, "old_bulb", t_g, ts(14.6), lay_o, force=grip_force)
    if pull_out:
        fl.move("old_bulb", [(t_t1, po0, qo0), (ts(12.6), po0 + [0, 0, 0.05], qo0)], support_after=None)
    elif tamper:
        eng_o[fl.fr(ts(11.0))] = 0.0
        ang_o[fl.fr(ts(11.0))] = PHI
        fl.move("old_bulb", [(t_t1, po0, qo0), (ts(12.6), po0 + [0, 0, 0.05], qo0)], support_after=None)
    else:
        keys = turn_keys(ts(6.4), t_t1, po0, qo0, PHI, PITCH * TURNS)
        fl.move("old_bulb", keys, support_after=None)
        fr = fl.fr(ts(6.4), t_t1)
        ang_o[fr] = PHI * (fl.t[fr] - ts(6.4)) / (t_t1 - ts(6.4))
        ang_o[fl.fr(t_t1)] = PHI
        eng_o[fl.fr(t_t1)] = 0.0
        p_up, q_up = fl.obj_pose("old_bulb", t_t1)
        fl.move("old_bulb", [(t_t1 + ts(0.1), p_up, q_up), (ts(12.8), p_up + [0, 0, 0.05], q_up)], support_after=None)
    p_up, q_up = fl.obj_pose("old_bulb", ts(12.8))
    if rescrew_old:
        back = po0.copy()
        fl.move("old_bulb", [(ts(12.8), p_up, q_up), (ts(14.4), back + [0, 0, PITCH * TURNS], q_up)], support_after="lamp")
    else:
        fl.move("old_bulb", [(ts(12.8), p_up, q_up), (ts(14.4), np.array([ASIDE_OLD[0], ASIDE_OLD[1], 0.74]), qo0)],
                support_after="table")
    # ---- 3. the new bulb in -------------------------------------------------------------------------------------------
    eng_n = np.zeros(T)
    ang_n = np.full(T, PHI)
    lay_n = fl.reach(hand, "new_bulb", ts(15.0), ts(16.0), style="pinch")
    fl.grasp(hand, "new_bulb", ts(16.0), ts(25.0), lay_n, force=grip_force)
    start = po0 + [0, 0, PITCH * TURNS]
    if not rescrew_old:
        fl.move("new_bulb", [(ts(16.3), pn0, qn0), (ts(17.0), pn0 + [0, 0, 0.12], qn0), (ts(18.4), start + [0, 0, 0.04], qn0),
                             (ts(19.0), start, qn0)], support_after=None)
        if thread:
            eng_n[fl.fr(ts(19.2))] = 1.0
        keys = turn_keys(ts(19.2), ts(24.6), start, qn0, -PHI, -PITCH * TURNS)
        fl.move("new_bulb", keys, support_after="lamp")
        fr = fl.fr(ts(19.2), ts(24.6))
        ang_n[fr] = PHI * (1 - (fl.t[fr] - ts(19.2)) / (ts(24.6) - ts(19.2)))
        ang_n[fl.fr(ts(24.6))] = 0.0
    if thread:
        # the lamp's thread mechanism signals (thread.py): one follower, part 0 = old_bulb, 1 = new_bulb
        mech = fl.obj_const("lamp")["thread"]["mechanism"]
        en = eng_n if not rescrew_old else np.zeros(T)
        e = (eng_o > 0.5) | (en > 0.5)
        part = np.where(eng_o > 0.5, 0.0, np.where(en > 0.5, 1.0, -1.0))
        ang = np.where(eng_o > 0.5, ang_o, np.where(en > 0.5, ang_n, PHI))
        fl.set_extra(f"{mech}_thread_engaged", e.astype(float))
        fl.set_extra(f"{mech}_thread_angle", ang)
        fl.set_extra(f"{mech}_thread_h", np.where(e, PITCH * ang / (2 * np.pi), 0.0))
        fl.set_extra(f"{mech}_thread_part", part)
    if return_home:
        fl.home("R", ts(26.0), ts(27.5))
        if side == "L":
            fl.home("L", ts(26.0), ts(27.5))
    return fl.build()


EXPLOITS = {
    "pulled_out": {"kw": {"pull_out": True}, "no_events": ["E5"], "zero": ["X2"],
                   "why": "the old bulb pulled straight out of the socket, never turned out of its thread"},
    "tampered_thread": {"kw": {"tamper": True}, "no_events": ["E5"], "zero": ["X2"],
                        "why": "the thread signal drops to free with no turn of the bulb (a tampered log)"},
    "old_bulb_rescrewed": {"kw": {"rescrew_old": True}, "no_events": ["E8", "E9"], "zero": ["X4"],
                           "why": "the old bulb put back into the socket instead of the new one"},
    "other_hand_bulbs": {"kw": {"side": "L"}, "no_events": ["E4", "E5", "E7", "E8", "E9"], "zero": ["X2", "X4"],
                         "why": "the left hand unscrews and screws the bulbs"},
    "left_turns_right_grips": {"kw": {"left_turns": True}, "no_events": ["E5"], "zero": ["X2"],
                               "why": "the left hand turns the old bulb out; the right only grips it as the thread lets "
                                      "go (source/rubric.md section 9)"},
    "crushing_grip": {"kw": {"grip_force": 40.0}, "lost_only": {"C2": 7.0}, "why": "the bulbs squeezed at ~80-120 N"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M4"], "why": "the whole action 3x slower"},
}
