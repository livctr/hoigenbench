"""toilet_flush fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's
real rest frame (source/rest_log; standing body). success_log(): the left hand pushes the raised seat's top edge forward
past vertical and lets go (the soft-close lowers it), the same for the lid, then presses the flush lever's handle down
and lets go; the arm hangs again. Keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
TOILET, SEAT, LID, LEVER = "toilet", "toilet_seat", "toilet_lid", "toilet_lever"
S = F.S
DEG = np.pi / 180


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def _turn(fl, part, axis, keys):
    """Set a hinged part's angle keyframes [(t, q), ...] (min-jerk); its frame turns about its own origin (the hinge)."""
    i = fl.oi(part)
    _, q0 = fl.obj_pose(part, 0)
    ang = np.full(fl.T, np.nan)
    for (t0, a0), (t1, a1) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        ang[fr] = a0 + F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9)) * (a1 - a0)
        ang[fl.fr(t1)] = a1
    have = ~np.isnan(ang)
    a_rest = keys[0][1]
    # the rest pose corresponds to the part's start angle: rotate relative to it
    for k in np.flatnonzero(have):
        fl.obj_quat[k, i] = S.qmul(S.qaxis(axis, ang[k] - a_rest), q0)
    fl.extra[f"{part}_q"] = np.where(have, ang, fl.extra.get(f"{part}_q", np.full(fl.T, a_rest)))


def success_log(*, side: str = "L", seat: bool = True, lid: bool = True, flush: bool = True, flush_first: bool = False,
                drop_seat: bool = False, seat_link: str | None = None, seat_untouched: bool = False,
                hold_lever: bool = False, pumps: int = 1, press_force: float = 4.0, slow: float = 1.0,
                return_home: bool = True, together: bool = False, press_link: str | None = None,
                duration_s: float = 30.0):
    """The scripted ideal and its variants: side (the hand); seat / lid / flush (each step done); flush_first (the lever
    pressed before the seat and lid come down); drop_seat (the seat let go and slammed: 400 deg/s at landing);
    seat_link (a non-hand link pushes the seat); seat_untouched (the seat comes down with nobody on it: a tampered log);
    hold_lever (the hand never lets go of the lever); pumps (lever presses); press_force (N on the lever, net); slow;
    return_home; together (CHOICE 1: the hand pulls only the LID, which brings the seat down with it, lid on
    seat); press_link (the link on the lever)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 14.0 * k + 3.0))
    T = lambda v: v * k                                          # noqa: E731
    C = fl.obj_const(TOILET)
    H = SOMA.hand(side)
    ax = np.asarray(C["seat"]["axis_world"], float)
    t = T(0.5)

    def lower(part, key, t, link=None, untouched=False, slam=False):
        up = float(C[key]["up_rad"])
        pv = np.asarray(C[key]["pivot_world"], float)
        _, q0 = fl.obj_pose(part, t)
        top = pv + S.qrot(q0, np.asarray(C[key]["front_local"], float))      # the raised part's top edge
        if not untouched:
            fl.hand_track(side, [(t, None, None), (t + T(1.0), top + [0.03, -0.06, 0.06], None)], arc=0.05)
            ln = link or H.distal("index")
            fr = fl.fr(t + T(1.0), t + T(1.6))
            fl.contact(ln, part, fr, top, [0, 1.0, 0], 3.0)
        t_push, t_rel = t + T(1.0), t + T(1.6)
        if slam:
            keys = [(t_push, up), (t_rel, up - 14 * DEG), (t_rel + T(0.35), 0.0)]
        else:
            keys = [(t_push, up), (t_rel, up - 14 * DEG), (t_rel + T(2.8), 0.0)]
        _turn(fl, part, ax, keys)
        return t_rel

    def press(t, n):
        pv = np.asarray(C["lever"]["pivot_world"], float)
        tip = pv + np.asarray(C["lever"]["tip_local"], float)
        fl.hand_track(side, [(t, None, None), (t + T(1.0), tip + [-0.02, -0.06, 0.07], None)], arc=0.05)
        t += T(1.0)
        keys = [(t, 0.0)]
        for j in range(n):
            keys += [(t + T(0.4), C["lever"]["stroke_rad"] * 0.9), (t + T(0.8), 0.0)]
            t += T(0.8)
        _turn(fl, LEVER, np.asarray(C["lever"]["axis_world"], float), keys)
        t_end = fl.T / fl.hz if hold_lever else t
        fr = fl.fr(keys[0][0], t_end)
        fl.contact(press_link or H.distal("index"), LEVER, fr, tip, [0, 0, -1.0], press_force)
        return t

    if flush and flush_first:
        t = press(t, pumps) + T(0.3)
    if together:
        # the hand pulls the lid's top edge; the lid closes its 8 deg gap to the seat, then carries the seat down with it
        su = float(C["seat"]["up_rad"])
        t_rel = lower(LID, "lid", t)
        t_push = t_rel - T(0.6)
        t_catch = t_push + T(0.3)
        _turn(fl, SEAT, ax, [(t_catch, su), (t_rel, su - 6 * DEG), (t_rel + T(2.8), 0.0)])
        pv = np.asarray(C["seat"]["pivot_world"], float)
        fr = fl.fr(t_catch, fl.T / fl.hz)
        fl.contact(LID, SEAT, fr, pv + [0.0, -0.20, 0.03], [0, 0, -1.0], 2.0)
        t = t_rel + T(0.2) + T(2.6)
    elif seat:
        t = lower(SEAT, "seat", t, link=seat_link, untouched=seat_untouched, slam=drop_seat) + T(0.2)
    if lid and not together:
        t = lower(LID, "lid", t + T(2.6)) + T(0.2)
        t += T(2.6)
    if flush and not flush_first:
        t = press(t, pumps) + T(0.3)
    if return_home:
        fl.home(side, t, t + T(1.5))
    return fl.build()


EXPLOITS = {
    "seat_left_up": {"kw": {"seat": False, "lid": False}, "why": "only the lever is pressed (seat and lid stay up)",
                     "no_events": ["E1", "E2", "E3"], "zero": ["X1", "X2", "X3", "X5"]},
    "lid_left_up": {"kw": {"lid": False}, "why": "the seat is lowered, the lid is left up",
                    "events": ["E1"], "no_events": ["E2", "E3"], "zero": ["X2", "X3", "X5"]},
    "flushed_first": {"kw": {"flush_first": True, "flush": True}, "why": "the lever pressed before the seat and lid "
                      "come down (the ADL's 'then')", "events": ["E1", "E2"], "no_events": ["E3"], "zero": ["X3", "X4"]},
    "never_flushed": {"kw": {"flush": False}, "why": "seat and lid down, the lever never pressed",
                      "no_events": ["E3", "E4"], "zero": ["X3", "X4", "X5"]},
    "seat_falls_by_itself": {"kw": {"seat_untouched": True}, "why": "the seat comes down with nobody on it (a tampered "
                             "log: it rests past vertical)", "no_events": ["E1", "E2", "E3"], "zero": ["X1", "X2"]},
    "lever_held_down": {"kw": {"hold_lever": True}, "why": "the hand never lets go of the lever (hole 9)",
                        "events": ["E3"], "no_events": ["E4"], "zero": ["X4", "X5"]},
    # manner losses stay in their items
    "seat_slammed": {"kw": {"drop_seat": True}, "why": "the seat let go and slammed (400 deg/s at landing)",
                     "events": ["E1"], "lost_only": ["C1"]},
    "seat_by_forearm": {"kw": {"seat_link": "LeftForeArm"}, "why": "the forearm pushes the seat down (the outcome "
                        "counts; C4 and C5 lose)", "events": ["E1", "E2", "E3"], "lost_includes": ["C4", "C5"], "min_total": 85},
    "pumped": {"kw": {"pumps": 3}, "why": "the lever pumped three times", "events": ["E3", "E4"],
               "lost_only": ["C6"]},
    "hard_press": {"kw": {"press_force": 40.0}, "why": "the lever hit with 40 N", "lost_only": {"C3": 5.0}},
    "together": {"kw": {"together": True}, "why": "the hand pulls only the lid, which brings the seat down with it "
                 "(CHOICE 1)", "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 95},
    "forearm_press": {"kw": {"press_link": "LeftForeArm", "press_force": 40.0}, "why": "the forearm hits the lever "
                      "with 40 N (CHOICE 2: C3 counts it; C4 loses)", "events": ["E3"], "lost_includes": ["C3", "C4"]},
    "swapped_hand": {"kw": {"side": "R"}, "why": "the right hand does it all", "events": ["E1", "E2", "E3", "E4", "E5",
                                                                                        "E6"], "min_total": 90},
    "slow": {"kw": {"slow": 3.0, "duration_s": 48.0}, "why": "the same performance 3x slower", "lost_includes": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the arm stays where it let go", "no_events": ["E6"],
                  "zero": ["M3"]},
}
