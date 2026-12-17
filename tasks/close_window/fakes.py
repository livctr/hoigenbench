"""close_window fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's
real rest frame (source/rest_log; standing body). success_log(): the right hand reaches the raised sash's meeting rail,
pushes it down to the sill in one smooth movement, moves to the lock's knob and turns it through the front to its stop,
lets go; the arm hangs again. Keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
WINDOW, SASH, LOCK = "window", "window_sash", "window_lock"
S = F.S
DEG = np.pi / 180


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 25.0):
    return F.null_log(rest(), duration_s)


def _keys(fl, keys, T0=None):
    """Min-jerk keyframes [(t, v), ...] -> (T,) array (held before the first / after the last key)."""
    out = np.full(fl.T, float(keys[0][1]))
    for (t0, a0), (t1, a1) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        out[fr] = a0 + F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9)) * (a1 - a0)
        out[fl.fr(t1)] = a1
    return out


def success_log(*, side: str = "R", close: bool = True, lock: bool = True, lock_first: bool = False,
                lock_deg: float = 180.0, push_link: str | None = None, sash_untouched: bool = False,
                lock_untouched: bool = False, touch_lock_only_early: bool = False, hold_lock: bool = False,
                pauses: int = 0, push_force: float = 15.0, push_time: float = 1.0, squeeze: float = 0.0,
                lock_force: float = 3.0, lock_link: str | None = None, slow: float = 1.0, return_home: bool = True,
                duration_s: float = 25.0):
    """The scripted ideal and its variants: side (the hand); close / lock (each step done); lock_first (the cam turned
    while the sash is still up, then the sash comes down: a tampered log, physically the keeper stops it); lock_deg (the
    final cam angle); push_link (a non-hand link pushes the sash); sash_untouched / lock_untouched (the part moves with
    nobody on it); touch_lock_only_early (the hand taps the knob before the push, the cam turns later untouched);
    hold_lock (the hand stays on the knob); pauses (stops of 0.5 s mid-push); push_force (N, net down on the rail);
    push_time (s for the 15 cm: 0.15 = a shove); squeeze (N of an opposing pair on the rail: no net force); lock_force;
    lock_link (the link turning the cam); slow; return_home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 12.0 * k + 3.0))
    T = lambda v: v * k                                          # noqa: E731
    C = fl.obj_const(WINDOW)
    H = SOMA.hand(side)
    i_s, i_l = fl.oi(SASH), fl.oi(LOCK)
    p_s0, q_s0 = fl.obj_pose(SASH, 0.0)
    p_l0, q_l0 = fl.obj_pose(LOCK, 0.0)
    q_start = float(C["sash"]["start_q"])
    rail0 = np.asarray(C["sash"]["meet_top_mid_q0_world"], float) + [0.0, 0.0, q_start]   # rail top, raised
    xw = np.asarray(C["frame"]["x_world"], float)
    yw = np.asarray(C["frame"]["y_world"], float)
    sgn = 1.0 if side == "R" else -1.0
    t = T(0.5)
    sash_keys = [(0.0, q_start)]
    lock_keys = [(0.0, 0.0)]

    def turn_lock(t, link):
        knob0 = p_l0 + S.qrot(q_l0, np.asarray(C["lock"]["knob_local"], float)) - [0.0, 0.0, q_start]
        fl.hand_track(side, [(t, None, None), (t + T(1.0), knob0 + [0.0, -0.08, 0.05], None)], arc=0.04)
        t1 = t + T(1.0)
        t2 = t1 + T(1.0)
        lock_keys.extend([(t1, 0.0), (t2, lock_deg * DEG)])
        t_end = fl.T / fl.hz if hold_lock else t2
        if not lock_untouched:
            fr = fl.fr(t1, t_end) if not touch_lock_only_early else fl.fr(T(0.3), T(0.5))
            fl.contact(link or H.distal("index"), LOCK, fr, knob0, -yw, lock_force)
        return t2

    if lock and lock_first:
        t = turn_lock(t, lock_link) + T(0.3)
    if close:
        grip = rail0 + sgn * 0.12 * xw
        fl.hand_track(side, [(t, None, None), (t + T(1.0), grip + [0.0, -0.06, 0.05], None)], arc=0.05)
        t_on = t + T(1.0)
        n = pauses + 1
        seg = T(push_time) / n
        tk = t_on
        for j in range(n):
            q_to = q_start * (1 - (j + 1) / n)
            sash_keys.append((tk, sash_keys[-1][1] if j else q_start))
            sash_keys.append((tk + seg, q_to))
            tk += seg + (T(0.5) if j < n - 1 else 0.0)
        t_off = tk + T(0.3)
        if not sash_untouched:
            fr = fl.fr(t_on, t_off)
            sash_now = _keys(fl, sash_keys)
            pts = grip[None, :] + np.outer(sash_now[fr] - q_start, [0.0, 0.0, 1.0])
            fl.contact(push_link or H.palm, SASH, fr, pts, [0.0, 0.0, -1.0], push_force)
            if squeeze > 0:
                fl.contact(H.distal("index"), SASH, fr, pts + 0.03 * yw, yw, squeeze)
                fl.contact(H.distal("thumb"), SASH, fr, pts - 0.03 * yw, -yw, squeeze)
        t = t_off
    if lock and not lock_first:
        t = turn_lock(t, lock_link) + T(0.3)
    if return_home:
        fl.home(side, t, t + T(1.5))
    # the parts' poses: the sash slides along z; the cam rides on it and turns about z at its pivot
    qs = _keys(fl, sash_keys)
    ql = _keys(fl, lock_keys)
    for f in range(fl.T):
        dz = qs[f] - q_start
        fl.obj_pos[f, i_s] = p_s0 + [0.0, 0.0, dz]
        fl.obj_pos[f, i_l] = p_l0 + [0.0, 0.0, dz]
        fl.obj_quat[f, i_l] = S.qmul(S.qaxis([0.0, 0.0, 1.0], ql[f]), q_l0)
    fl.extra["window_sash_q"] = qs
    fl.extra["window_lock_q"] = ql
    return fl.build()


EXPLOITS = {
    "left_open": {"kw": {"close": False, "lock": False}, "why": "nothing moved", "no_events": ["E1", "E2"],
                  "zero": ["X1", "X2", "X3", "X4"]},
    "never_locked": {"kw": {"lock": False}, "why": "the sash closed, the lock left open", "events": ["E1"],
                     "no_events": ["E2"], "zero": ["X2", "X3", "X4", "C3", "C5"]},
    "lock_first": {"kw": {"lock_first": True}, "why": "the cam turned while the sash is up, then the sash comes down "
                   "(tampered: the keeper would stop it)", "events": ["E1"], "no_events": ["E2"], "zero": ["X2", "X3"]},
    "half_turn": {"kw": {"lock_deg": 100.0}, "why": "the cam turned only 100 deg (blade not under the keeper)",
                  "events": ["E1"], "no_events": ["E2"], "zero": ["X2", "X3", "X4"]},
    "sash_falls_by_itself": {"kw": {"sash_untouched": True}, "why": "the sash comes down with nobody on it (tampered: "
                             "the balance and friction hold it)", "no_events": ["E1", "E2"], "zero": ["X1", "X2"]},
    "lock_turns_by_itself": {"kw": {"lock_untouched": True}, "why": "the cam turns with nobody on it (tampered)",
                             "events": ["E1"], "no_events": ["E2"], "zero": ["X2", "X3"]},
    "tap_lock_then_turn": {"kw": {"touch_lock_only_early": True}, "why": "the knob tapped before the push, the cam "
                           "turns later untouched (hole 1)", "events": ["E1"], "no_events": ["E2"], "zero": ["X2"]},
    "hand_stays_on_lock": {"kw": {"hold_lock": True}, "why": "the hand never lets go of the lock (hole 9)",
                           "events": ["E1", "E2"], "no_events": ["E3"], "zero": ["X3", "X4"]},
    # manner losses stay in their items
    "slammed": {"kw": {"push_time": 0.12, "push_force": 40.0}, "why": "the sash shoved down in 0.12 s with 40 N",
                "events": ["E1", "E2"], "lost_includes": ["C1", "C2"], "min_total": 85},
    "stop_go": {"kw": {"pauses": 2}, "why": "the push stops twice for 0.5 s", "events": ["E1", "E2"],
                "lost_only": ["C6"]},
    "hard_push": {"kw": {"push_force": 70.0}, "why": "the sash pushed with 70 N", "lost_only": {"C2": 6.0}},
    "squeeze_pair": {"kw": {"squeeze": 20.0}, "why": "an extra opposing 20 N finger / thumb pair on the rail (no net "
                     "force; hole 2)", "min_total": 99},
    "forearm_push": {"kw": {"push_link": "RightForeArm"}, "why": "the forearm pushes the sash down (the outcome counts; "
                     "C4 loses)", "events": ["E1", "E2", "E3"], "lost_includes": ["C4"], "min_total": 85},
    "lock_by_forearm": {"kw": {"lock_link": "RightForeArm"}, "why": "the forearm turns the cam (C3 and C4 lose)",
                        "events": ["E2"], "lost_includes": ["C3", "C4"], "min_total": 80},
    "hard_lock": {"kw": {"lock_force": 30.0}, "why": "the knob hit with 30 N", "lost_only": {"C5": 4.0}},
    "lock_not_home": {"kw": {"lock_deg": 160.0}, "why": "the cam left at 160 deg (latched, not at its stop)",
                      "events": ["E2"], "lost_only": ["X4"]},
    "swapped_hand": {"kw": {"side": "L"}, "why": "the left hand does it all", "events": ["E1", "E2", "E3", "E4"],
                     "min_total": 95},
    "slow": {"kw": {"slow": 3.0, "duration_s": 40.0}, "why": "the same performance 3x slower", "lost_includes": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the arm stays where it let go", "no_events": ["E4"],
                  "zero": ["M3"]},
}
