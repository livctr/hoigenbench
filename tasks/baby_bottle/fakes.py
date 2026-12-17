"""Fake logs for baby_bottle (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's real rest
frame (source/rest_log). success_log() is the scripted ideal: the left hand holds the bottle, the right hand turns the
ring home in six 60 deg fingertip strokes, picks the cap up, presses it on (a 12 N thumb press, the fingers spread and
close back), lets go; both hands return. Its switches make the exploit and manner fakes in EXPLOITS.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
BOTTLE, RING, CAP = "bottle", "bottle_ring", "bottle_cap"
DEG = np.pi / 180


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def _qz(a):
    return np.stack([np.cos(np.asarray(a) / 2), 0 * np.asarray(a), 0 * np.asarray(a), np.sin(np.asarray(a) / 2)], axis=-1)


def _ring_pose(fl, phi):
    """Ring pose (pos, quat) for thread angles phi (rad), the bottle at its rest pose (the builder: follower at the rim,
    the hinge turns the ring by +phi about z and the slide lifts it pitch * phi / 2 pi)."""
    th = fl.obj_const(BOTTLE)["thread"]
    pb, qb = fl.obj_pose(BOTTLE, 0.0)
    phi = np.atleast_1d(np.asarray(phi, float))
    loc = np.stack([0 * phi, 0 * phi, th["rim_z"] + th["pitch"] * phi / (2 * np.pi)], axis=1)
    pos = pb + F.S.qrot(np.broadcast_to(qb, (len(phi), 4)), loc)
    quat = F.S.qmul(np.broadcast_to(qb, (len(phi), 4)), _qz(phi))
    return pos, quat


def success_log(*, swap_hands: bool = False, turn: bool = True, tamper: bool = False, hands_on_ring: bool = True,
                cap_rest_high: bool = False, cap_teleport: bool = False, press_n: float = 12.0, backturn_deg: float = 0.0,
                press_after_snap: float = 0.0,
                slow: float = 1.0, return_home: bool = True, squeeze_n: float = 0.0, cap_no_grasp: bool = False,
                carry_bottle: bool = False, palm_slide_m: float = 0.0, duration_s: float = 60.0):
    """swap_hands: the right hand holds the bottle and the left hand turns the ring and fits the cap; turn False: the ring
    is gripped but never turned; tamper: the logged thread angle goes to 0 while the ring does not move; hands_on_ring
    False: the ring turns with no hand on it; cap_rest_high: the cap ends resting on the ring bead 2 mm high with its
    fingers spread (not snapped); cap_teleport: the cap appears at its snapped pose with no hand near it; press_n: the
    thumb's press on the cap; backturn_deg: one regrip turns the ring back this much; slow: time scale; return_home;
    carry_bottle: the holding hand lifts the bottle 6 cm and holds it 8 cm nearer the body while the ring is turned, then
    sets it back; palm_slide_m: before the grasp, an open palm (no grasp) slides the bottle
    this far across the table and back."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 20.0 * k + 2.0))
    hold, act = ("R", "L") if swap_hands else ("L", "R")
    T = fl.T
    th = fl.obj_const(BOTTLE)["thread"]
    phi0 = float(fl.extra[f"{BOTTLE}_ring_phi"][0].reshape(-1)[0]) if f"{BOTTLE}_ring_phi" in fl.extra else th["phi_total_deg"] * DEG
    i_ring = fl.oi(RING)
    # left hand (hold) on the bottle
    lay_b = fl.reach(hold, BOTTLE, 0.5 * k, 1.5 * k, style="wrap")
    t_free = 15.0 * k
    fl.grasp(hold, BOTTLE, 1.5 * k, t_free, lay_b, force=2.0)
    # the ring: six strokes of 60 deg, each grip 0.8 s, regrip 0.4 s (the thread angle and the ring's pose are written
    # first, so the hand rides the turning ring and releases where the ring left it)
    phi = np.full(T, phi0)
    n = 6
    strokes = [((2.0 + 1.2 * s) * k, (2.8 + 1.2 * s) * k) for s in range(n)]
    for s, (t0, t1) in enumerate(strokes):
        if not turn:
            break
        fr = fl.fr(t0, t1)
        u = F.minjerk((fl.t[fr] - t0) / (t1 - t0))
        a, b = phi0 - phi0 * s / n, phi0 - phi0 * (s + 1) / n
        phi[fr] = a + (b - a) * u
        phi[fl.fr(t1)] = b
        if backturn_deg and s == 2:                # the regrip turns the ring back, then the next stroke recovers it
            fb = fl.fr(t1, t1 + 0.4 * k)
            ub = F.minjerk((fl.t[fb] - t1) / (0.4 * k))
            phi[fb] = b + backturn_deg * DEG * np.sin(np.pi * ub)
    if not tamper:
        p, q = _ring_pose(fl, phi)
        fl.obj_pos[:, i_ring] = p
        fl.obj_quat[:, i_ring] = q
    fl.set_extra(f"{BOTTLE}_ring_phi", phi)
    if carry_bottle:                               # held in the hand (the hold starts at 1.5 s): not 'pushed'
        _shift(fl, (BOTTLE, RING), 1.6 * k, 2.0 * k, 9.4 * k, 9.9 * k, [0.0, -0.08, 0.06])
    t_prev = 1.0 * k
    for s, (t0, t1) in enumerate(strokes):
        lay = fl.reach(act, RING, t_prev, t0, style="pinch", arc=0.03 if s else 0.10)
        if hands_on_ring:
            fl.grasp(act, RING, t0, t1, lay, force=2.5)
        t_prev = t1
    t_ring_done = t_prev
    # the cap: reach, pick up, carry over the bottle, lower, press, snap
    sn = fl.obj_const(CAP)["snap"]
    t_r0, t_c, t_lift, t_on, t_open = (v * k for v in (t_ring_done / k + 0.2, 10.5, 10.8, 12.8, 13.6))
    pr_end, qr_end = _ring_pose(fl, phi[-1:])
    snapped = pr_end[0] + F.S.qrot(qr_end[0], np.array([0, 0, sn["cap_z_in_ring"] + (0.002 if cap_rest_high else 0.0)]))
    pc0, qc0 = fl.obj_pose(CAP, 0.0)
    fq = np.zeros((T, 8))
    if cap_teleport:
        f_on = fl.fr(t_on)
        fl.obj_pos[f_on, fl.oi(CAP)] = snapped
        fl.obj_quat[f_on, fl.oi(CAP)] = qr_end[0]
        if return_home:
            fl.home(act, t_ring_done + 0.1 * k, t_ring_done + 1.5 * k)
    else:
        lay_c = fl.reach(act, CAP, t_r0, t_c, style="pinch", arc=0.08)
        H = F.SOMA.hand(act)
        fl.grasp(act, CAP, t_c, t_on if cap_no_grasp else t_open, lay_c, force=1.0,
                 links=[H.distal("index"), H.distal("middle")] if cap_no_grasp else None)
        fl.move(CAP, [(t_lift, pc0, qc0), (t_on, snapped, qr_end[0])], support_after=None, arc=0.10)
        thumb = F.SOMA.hand(act).distal("thumb")
        top = np.array([0.0, 0.0, float(fl.obj_const(CAP)["height"])])
        t_p0 = t_on if cap_no_grasp else t_on - 0.5 * k        # no-grasp carry: the thumb comes on after the fingers
        fl.touch(thumb, CAP, t_p0, t_on + 0.2 * k + (0.3 * k if cap_no_grasp else 0.0), top, normal=[0, 0, -1.0],
                 force=press_n)
        if press_after_snap:        # the push overshoots after the snap, the thumb still on the cap
            fl.touch(thumb, CAP, t_on + 0.02 * k, t_on + 0.18 * k, top, normal=[0, 0, -1.0], force=press_after_snap)
        if squeeze_n:
            r = float(fl.obj_const(CAP)["radius"])
            for l, sgn in ((F.SOMA.hand(act).distal("ring"), 1.0), (F.SOMA.hand(act).distal("little"), -1.0)):
                fl.touch(l, CAP, t_on - 0.5 * k, t_on + 0.2 * k, np.array([sgn * r, 0, 0.02]),
                         normal=[-sgn, 0, 0.0], force=squeeze_n)
        # the fingers spread over the bead and close back under it (or stay spread on a cap that is not snapped)
        fs = fl.fr(t_on - 0.3 * k, t_on)
        u = (fl.t[fs] - (t_on - 0.3 * k)) / (0.3 * k)
        fq[fs] = (9.0 * DEG * np.sin(np.pi * u))[:, None]
        fq[fl.fr(t_on)] = 6.0 * DEG if cap_rest_high else 2.0 * DEG
        if return_home:
            fl.home(act, t_open + 0.1 * k, t_open + 1.6 * k)
    fl.set_extra(f"{CAP}_finger_q", fq)
    if return_home:
        fl.home(hold, t_free + 0.1 * k, t_free + 1.6 * k)
    if palm_slide_m:                               # no grasp yet: an open palm slides it out and back
        _shift(fl, (BOTTLE, RING), 0.5 * k, 0.9 * k, 0.9 * k, 1.3 * k, [0.0, palm_slide_m, 0.0])
        r = float(fl.obj_const(BOTTLE).get("radius", 0.029))
        fl.touch(F.SOMA.hand(hold).palm, BOTTLE, 0.45 * k, 1.35 * k, np.array([0.0, -r, 0.05]), normal=[0, 1.0, 0],
                 force=3.0)
    return fl.build()


def _shift(fl, objs, t0, t1, t2, t3, d):
    """Move objs by d: min-jerk out over [t0, t1], held, min-jerk back over [t2, t3] (after the ring pose is written)."""
    u = np.zeros(fl.T)
    a = (fl.t >= t0) & (fl.t < t1)
    u[a] = F.minjerk((fl.t[a] - t0) / (t1 - t0))
    u[fl.t >= t1] = 1.0
    b = (fl.t >= t2) & (fl.t < t3)
    u[b] = 1.0 - F.minjerk((fl.t[b] - t2) / (t3 - t2))
    u[fl.t >= t3] = 0.0
    for o in objs:
        fl.obj_pos[:, fl.oi(o)] += u[:, None] * np.asarray(d, float)[None, :]


EXPLOITS = {
    # fakes: the event named after the imitated action must not fire; its items must be lost
    "ring_not_turned": {"kw": {"turn": False}, "why": "the ring is gripped in six strokes but never turns",
                        "no_events": ["E3", "E4"], "zero": ["X1", "X2"]},
    "thread_angle_tampered": {"kw": {"tamper": True}, "why": "the logged thread angle goes to 0, the ring's pose never moves",
                              "no_events": ["E3", "E4"], "zero": ["X1", "X2"]},
    "turned_without_hand": {"kw": {"hands_on_ring": False}, "why": "the ring turns home with no hand touching it",
                            "no_events": ["E3", "E4"], "zero": ["X1", "X2"]},
    "cap_resting_not_snapped": {"kw": {"cap_rest_high": True}, "why": "the cap ends 2 mm high on the ring's bead, "
                                "its fingers spread (set on, never pressed home)",
                                "events": ["E4", "E5"], "no_events": ["E6"], "zero": ["X4"], "gated": ["X5"]},
    "cap_teleported": {"kw": {"cap_teleport": True}, "why": "the cap appears at its snapped pose with no hand near it",
                       "no_events": ["E5", "E6"], "zero": ["X3", "X4"]},
    # either hand may do either job (the ADL names no hand): the chain fires, the text's hands are manner
    "hands_swapped": {"kw": {"swap_hands": True}, "why": "the right hand holds the bottle, the left turns and caps",
                      "events": ["E2", "E3", "E4", "E5", "E6"], "zero": ["C1", "C2"], "min_total": 70},
    # targeted manner failures: exactly their own items are lost
    "slow": {"kw": {"slow": 3.0, "duration_s": 75.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go",
                  "no_events": ["E8"], "zero": ["M3", "M6", "M7"]},
    "hard_press": {"kw": {"press_n": 45.0}, "why": "the cap is rammed on with a 45 N thumb press", "lost_only": ["C4"]},
    "press_overshoot_after_snap": {"kw": {"press_after_snap": 50.0}, "why": "AUTHORING 14 hole 21 (window end): the cap "
                                   "snaps at the usual 12 N, then the thumb rams on at 50 N for 0.16 s", "lost_only": ["C4"]},
    # AUTHORING 14 #2: a side squeeze during the press adds no net push
    "press_with_squeeze": {"kw": {"squeeze_n": 20.0}, "why": "an extra opposing 20 N pair on the cap's sides during the "
                           "press (net force unchanged)", "lost_only": []},
    # AUTHORING 14 #5: the outcome never hangs on the carry's grasp
    "cap_carried_without_grasp": {"kw": {"cap_no_grasp": True}, "why": "the cap carried between two fingers without "
                                  "the thumb, then pressed on", "events": ["E6"], "no_events": ["E5"],
                                  "lost_only": ["X3", "C5", "M1", "M5", "M2", "M4", "C3"]},   # M2 M4 C3: progress 7/8
    "regrip_backturn": {"kw": {"backturn_deg": 40.0}, "why": "a regrip unscrews the ring 40 deg before the next stroke",
                        "lost_only": ["M8"]},
    # AUTHORING 14 #10: carrying the bottle in the holding hand is not pushing it; sliding it is
    "bottle_carried_in_hand": {"kw": {"carry_bottle": True}, "why": "the holding hand lifts the bottle 6 cm and holds it "
                               "8 cm nearer while the ring is turned, then sets it back (the old rule's C6 was 0)",
                               "lost_only": []},
    "bottle_slid_by_palm": {"kw": {"palm_slide_m": 0.07}, "why": "before the grasp an open palm slides the bottle 7 cm "
                            "across the table and back (no grasp)", "events": ["E3", "E4", "E5", "E6", "E7"],
                            "zero": ["C6"]},
}
