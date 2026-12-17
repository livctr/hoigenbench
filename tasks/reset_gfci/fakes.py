"""reset_gfci fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck reset_gfci`). success_log() is the scripted ideal: the right index tip
presses the Reset button with a force ramp to ~18 N, the button latches at 15 N (the builder's curve: depth =
(F - 3 N) / 4.14 kN/m, latch at 2.9 mm), stays in at 2.72 mm after release, the hand returns. The mechanism signals
follow a2_wall.gfci_outlet's rules; `fake_latch` makes the latch rise with nothing on the button.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S
K_BTN, F0, Q_LATCH, Q_HELD = 4138.0, 3.0, 0.0029, 0.0027


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 20.0):
    return F.null_log(rest(), duration_s)


def success_log(*, presser: str = "RightHandIndex4", peak_N: float = 18.0, test_after: bool = False,
                fake_latch: bool = False, slow: float = 1.0, return_home: bool = True, jab: bool = False,
                hold_on: bool = False, duration_s: float = 20.0):
    """The ideal and its variants: presser (the link on the button: e.g. "RightHand" = the palm, "LeftHandIndex4" =
    the other hand, None = nothing presses); peak_N (the press force's peak; < 15 N never latches); test_after (the
    Test button pressed 1 s after the reset: the outlet trips again); fake_latch (the latch signal rises with nothing
    on the button: a tampered log); slow; return_home; jab (a 30 N, 10 ms jab: the 60 Hz log never shows the 2.9 mm
    latch depth, only the 2.72 mm latched rest; CHOICE 4); hold_on (the finger stays on the button to the end)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 6.0 * k + 3.0))
    T = fl.T
    t = fl.t
    c = fl.obj_const("outlet")
    rc, tc = c["reset"], c["test"]
    bpt = np.asarray(rc["centre_world"], float)
    tpt = np.asarray(tc["centre_world"], float)
    n_out = np.asarray(c["normal"], float)
    side = "L" if presser and presser.startswith("Left") else "R"
    t_reach, t_on, t_peak, t_off, t_home = (v * k for v in (0.8, 1.8, 2.2, 2.5, 3.9))
    if presser:
        palm_q = fl.hand_pose(side, 0)[1]
        palm_at = bpt + 0.10 * n_out + np.array([0.0, -0.01 if side == "R" else 0.02, 0.01])
        fl.hand_track(side, [(t_reach, None, None), (t_on, palm_at, palm_q)], arc=0.06)
        if test_after:
            t_test = t_off + 1.0 * k
            fl.hand_track(side, [(t_off, palm_at, palm_q), (t_test, palm_at + [0, 0, 0.02], palm_q),
                                 (t_test + 0.5 * k, palm_at + [0, 0, 0.02], palm_q)])
            t_home_ = t_test + 1.0 * k
        else:
            t_home_ = t_home
        if return_home:
            fl.home(side, (t_test + 0.5 * k) if test_after else t_off, t_home_ + 1.0 * k)
    # force ramp on the Reset button and the mechanism's response
    Fp = np.zeros(T)
    m_up = (t >= t_on) & (t < t_peak)
    Fp[m_up] = peak_N * (t[m_up] - t_on) / (t_peak - t_on)
    m_hold = (t >= t_peak) & (t < t_off)
    Fp[m_hold] = peak_N
    depth = np.clip((Fp - F0) / K_BTN, 0.0, 0.0035)
    latched = np.zeros(T)
    lf = np.flatnonzero(depth >= Q_LATCH)
    if lf.size:
        latched[lf[0]:] = 1.0
        after = np.arange(T) >= lf[0]
        depth = np.where(after & (depth < Q_HELD), Q_HELD, depth)
    if jab:
        fj = fl.f(t_peak)
        depth = np.zeros(T)
        latched = np.zeros(T)
        latched[fj:] = 1.0
        depth[fj:] = Q_HELD + 0.00002
        Fp = np.zeros(T)
        Fp[fj - 3:fj + 3] = [5.0, 15.0, 30.0, 30.0, 10.0, 5.0]   # a ~100 ms tap peaking at 30 N
    if hold_on:
        Fp[fl.fr(t_off, T / fl.hz)] = 5.0
    if fake_latch:
        latched[fl.f(2.0 * k):] = 1.0
        depth[fl.f(2.0 * k):] = Q_HELD
    tdepth = np.zeros(T)
    trips = np.zeros(T)
    if test_after and presser:
        t_test = t_off + 1.0 * k
        mt = (t >= t_test) & (t < t_test + 0.3 * k)
        tdepth[mt] = 0.0014
        ft = fl.f(t_test + 0.1 * k)
        latched[ft:] = 0.0
        depth[ft:] = 0.0
        trips[ft:] = 1.0
        fr = fl.fr(t_test, t_test + 0.3 * k)
        fl.contact(presser, tc["entity"], fr, np.broadcast_to(tpt, (len(fr), 3)), -n_out, 10.0)
    if presser:
        fr = np.flatnonzero(Fp > 0.5)
        fl.contact(presser, rc["entity"], fr, np.broadcast_to(bpt, (len(fr), 3)), -n_out, Fp[fr])
    fl.set_extra("outlet_reset_depth", depth)
    fl.set_extra("outlet_test_depth", tdepth)
    fl.set_extra("outlet_latched", latched)
    fl.set_extra("outlet_powered", latched)
    fl.set_extra("outlet_resets", np.cumsum(np.r_[0, np.diff(latched) > 0.5]).astype(float))
    fl.set_extra("outlet_trips", trips)
    return fl.build()


EXPLOITS = {
    "other_hand": {"kw": {"presser": "LeftHandIndex4"}, "no_events": ["E3"], "zero": ["X1"], "gated": ["X2", "X3"],
                   "max_total": 10, "why": "the left index resets the outlet"},
    "light_touch": {"kw": {"peak_N": 8.0}, "no_events": ["E3"], "zero": ["X1"], "max_total": 30,
                    "why": "the button is touched with 8 N: it never clicks"},
    "fake_latch": {"kw": {"presser": None, "fake_latch": True}, "no_events": ["E3"], "zero": ["X1"], "max_total": 5,
                   "why": "the latch signal rises with nothing on the button (a tampered log)"},
    "palm_press": {"kw": {"presser": "RightHand"}, "lost_only": {"C1": 4.8}, "why": "the palm, not a fingertip"},
    "struck_hard": {"kw": {"peak_N": 80.0}, "lost_only": {"C2": 7.0}, "why": "an 80 N blow"},
    "test_pressed_after": {"kw": {"test_after": True}, "zero": ["C3"], "why": "the Test button pressed after the reset",
                           "max_total": 80},
    "slow": {"kw": {"slow": 4.0}, "lost_only": {"M4": 4.0}, "why": "4x slower"},
    "jab": {"kw": {"jab": True}, "events": ["E3"], "lost_only": [],
            "why": "a 10 ms 30 N jab resets the outlet; the log shows only the latched rest depth (CHOICE 4)"},
    "finger_stays_on": {"kw": {"hold_on": True, "return_home": False}, "no_events": ["E4"],
                        "note": {"X2": "never let go"},
                        "why": "the finger keeps pressing to the end: 'stays in' is not shown (CHOICE 5)"},
}
