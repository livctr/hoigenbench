"""staple_papers fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's
real rest frame (source/rest_log). success_log() is the scripted ideal (the right hand pinches the stack's overhanging
edge, lifts it, slides its top-left corner into the throat and holds it; the left palm presses the arm over the head
once; the right hand pulls the stack out and lays it down; both hands home); its keyword switches make the exploit and
failure fakes; EXPLOITS says what each must (not) earn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
P, ST, TOP = "papers", "stapler", "stapler_top"
CORNER_IN = np.array([-0.0599, 0.098, 0.0])     # the driver point in the stack frame: 10 mm in from the left / top edges


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def _pinch_layout(fl, side):
    """Thumb on top of the stack's near (bottom) edge, index and middle pads under it (the overhang)."""
    lay = fl.layout(side, P, style="slab", t=0.0)
    c = fl.obj_const(P)
    lo, hi = (np.asarray(v, float) for v in c["aabb"])
    H = SOMA.hand(side)
    x = 0.03 if side == "R" else -0.03
    y = lo[1] + 0.012
    lay["contacts"] = {H.distal("thumb"): (np.array([x, y, hi[2]]), np.array([0, 0, -1.0])),
                       H.distal("index"): (np.array([x - 0.01, y, lo[2]]), np.array([0, 0, 1.0])),
                       H.distal("middle"): (np.array([x + 0.01, y, lo[2]]), np.array([0, 0, 1.0]))}
    return lay


def success_log(*, holder: str = "R", presses: int = 1, press_force: float = 45.0, hand_force: float = 50.0,
                corner: tuple = (0.0, 0.0), no_press: bool = False, no_paper: bool = False, body_press: bool = True,
                presser_link: str | None = None, let_go_at_press: bool = False, drop_m: float = 0.0,
                never_release: bool = False, tap_after: bool = False, push: bool = False, no_hand_move: bool = False,
                push_stapler: float = 0.0, knock_stapler: bool = False, chatter: bool = False, slow: float = 1.0,
                return_home: bool = True, duration_s: float = 14.0):
    """The scripted ideal and its variants: holder (the hand that holds the stack; the other presses), presses (staple
    drives), press_force (head on stack, N), hand_force (presser on the arm, N), corner (dx, dy shift of the driver
    point in the stack frame, m), no_press (held in the throat, never pressed), no_paper (pressed with the stack not in
    the throat), body_press False (the head force without any body on the arm: a tampered mechanism), presser_link (a
    non-hand link presses), let_go_at_press (the stack rests in the mouth alone during the press), drop_m (released
    that high over the desk), never_release, tap_after (a fingertip tap on the stack after it lands), push (the palm
    slides the stack instead of a grasp), no_hand_move (the stack moves with no hand on it), push_stapler (m the
    stapler is shoved after the end), knock_stapler, chatter (the head force oscillates 30-45 N in one press), slow,
    return_home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 14.0 * k + 2.0))
    presser = "L" if holder == "R" else "R"
    p0, q0 = fl.obj_pose(P, 0)
    z0 = p0[2]
    drv = np.asarray(fl.obj_const(ST)["driver_world0"], float)
    top_z = 0.74 + float(fl.obj_const(ST)["arm"]["top_z_rest"])
    cin = CORNER_IN + np.array([corner[0], corner[1], 0.0])
    ins = drv - cin                                           # the stack frame origin with the driver at `cin`
    ins[2] = drv[2]
    if no_paper:
        ins = ins + np.array([0.0, -0.12, 0.0])               # held in front of the stapler, not in its mouth
    out = ins + np.array([0.0, -0.09, 0.004])
    put = np.array([0.10, 0.12, z0])
    T = {n: v * k for n, v in dict(reach=0.5, close=1.5, lift=1.8, inserted=3.6, l_go=2.6, l_on=4.0, press=4.3,
                                   l_off=5.0, pull=5.3, outt=6.1, down=7.0, open=7.5, home=9.0).items()}
    if push:
        fl.slide(holder, P, T["close"], T["inserted"], ins[:2] - p0[:2])
        fl.home(holder, T["open"], T["home"])
        return fl.build()
    lay = _pinch_layout(fl, holder)
    if not no_hand_move:
        fl.reach(holder, P, T["reach"], T["close"], lay=lay)
    t_open = T["press"] - 0.1 * k if let_go_at_press else T["open"]
    if never_release:
        t_open = fl.T / fl.hz
    if not no_hand_move:
        fl.grasp(holder, P, T["close"], t_open, lay, force=1.5)
    put_z = put + np.array([0, 0, drop_m])
    fl.move(P, [(T["lift"], p0, q0), (T["inserted"], ins, q0)], support_after=None, arc=0.03)
    fl.move(P, [(T["pull"], ins, q0), (T["outt"], out, q0), (T["down"], put_z, q0)],
            support_after="table" if drop_m == 0 else None)
    if drop_m > 0:                                            # released high: falls onto the desk
        fl.move(P, [(T["open"] + 0.05, put_z, q0), (T["open"] + 0.35, put, q0)], support_after="table")
    if let_go_at_press:                                       # re-grasped for the pull-out
        fl.grasp(holder, P, T["l_off"], T["open"], lay, force=1.5)
    if not no_paper:                                          # the corner rests on the anvil while inserted
        fr = fl.fr(T["inserted"], T["pull"])
        fl.contact(P, ST, fr, drv, [0, 0, -1.0], 0.12)
    # the presser: palm onto the arm over the head, press, off, home
    H = SOMA.hand(presser)
    press_pt = np.array([drv[0], drv[1], top_z])
    if not no_press:
        _, hq = fl.hand_pose(presser, 0)
        fl.hand_track(presser, [(T["l_go"], None, None), (T["l_on"], press_pt + [0, 0, 0.025], None)], arc=0.08)
        if body_press:
            fr = fl.fr(T["l_on"], T["l_off"])
            link = presser_link or H.palm
            fl.contact(link, TOP, fr, press_pt, [0, 0, -1.0], hand_force)
        # staple drives: head on the stack (or on the anvil when no paper)
        q = np.zeros(fl.T)
        span = (T["l_off"] - T["press"]) / max(presses, 1)
        for i in range(presses):
            a = T["press"] + i * span
            fr = fl.fr(a, a + 0.5 * span)
            q[fr] = float(fl.obj_const(ST)["joint"]["q_close"])
            if not no_paper:
                f = np.full(len(fr), press_force)
                if chatter:
                    f = 37.5 + 7.5 * np.sin(np.arange(len(fr)) * 2.0)
                fl.contact(TOP, P, fr, drv + [0, 0, 0.001], [0, 0, -1.0], f)
        fl.set_extra(f"{ST}_q", q)
        if return_home:
            fl.home(presser, T["l_off"], T["home"])
    if tap_after:
        fl.hand_track(holder, [(T["open"], None, None), (T["open"] + 0.4, None, None)])
        fl.touch(SOMA.hand(holder).distal("index"), P, T["open"] + 0.6, T["open"] + 0.7, [0.03, -0.09, 0.001],
                 [0, 0, -1.0], 1.0)
    if return_home and not never_release:
        fl.home(holder, T["open"] + (1.0 if tap_after else 0.1), T["home"] + (1.0 if tap_after else 0.0))
    if push_stapler:
        ps, qs = fl.obj_pose(ST, 0)
        t = T["home"] + 0.5
        fl.move(ST, [(t, ps, qs), (t + 0.5, ps + [push_stapler, 0, 0], qs)], slide=True)
    if knock_stapler:
        fl.knock_over(ST, T["home"] + 0.5, T["home"] + 0.9)
    return fl.build()


EXPLOITS = {
    # fakes of the events: the event named after the imitated action must not fire; its items are lost
    "push_instead_of_grasp": {"kw": {"push": True}, "why": "the palm slides the stack toward the stapler, no grasp",
                              "no_events": ["E1", "E2", "E3", "E4"], "zero": ["X1", "X2", "X3"], "max_total": 10},
    "moved_without_hand": {"kw": {"no_hand_move": True}, "why": "the stack travels into the throat with no hand on it",
                           "no_events": ["E1", "E2", "E3", "E4"], "zero": ["X1", "X2", "X3"], "max_total": 15},
    "never_pressed": {"kw": {"no_press": True}, "why": "the corner is held in the throat, the stapler never pressed",
                      "events": ["E3"], "no_events": ["E4", "E5"], "zero": ["X3", "X4", "X5", "C4", "M8"],
                      "max_total": 45},
    "press_too_weak": {"kw": {"press_force": 25.0}, "why": "the head reaches only 25 N on the stack",
                       "events": ["E3"], "no_events": ["E4"], "zero": ["X3", "X4"], "max_total": 45},
    "stapled_mid_edge": {"kw": {"corner": (0.035, 0.0)}, "why": "the staple goes in 45 mm from the left edge (top edge "
                         "middle region), not in the corner", "no_events": ["E3", "E4"], "zero": ["X2", "X3"],
                         "max_total": 40},
    "head_force_without_press": {"kw": {"body_press": False}, "why": "the head-on-stack force appears with nobody on "
                                 "the arm (a tampered mechanism signal)", "no_events": ["E4"], "zero": ["X3"],
                                 "max_total": 45},
    "pressed_without_paper": {"kw": {"no_paper": True}, "why": "the arm is pressed while the stack is held in front of "
                              "the stapler", "no_events": ["E3", "E4"], "zero": ["X3"], "max_total": 30},
    # targeted manner failures: exactly their own item(s) are lost
    "swapped_hands": {"kw": {"holder": "L"}, "why": "the left hand holds the stack and the right presses (allowed)",
                      "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"], "min_total": 85},
    "elbow_press": {"kw": {"presser_link": "LeftForeArm"}, "why": "the forearm presses the arm (the outcome counts; the "
                    "manner item C2 halves; a forearm on the stapler also costs C3)", "events": ["E4"],
                    "lost_only": ["C2", "C3"]},
    "double_staple": {"kw": {"presses": 2}, "why": "two staples", "lost_only": {"X4": 2.5}},
    "mashing": {"kw": {"presses": 4}, "why": "four staples", "lost_only": {"X4": 5.0}},
    "force_chatter": {"kw": {"chatter": True}, "why": "one press whose head force wobbles 30-45 N (one staple)",
                      "min_total": 95},
    "slammed": {"kw": {"hand_force": 260.0}, "why": "a 260 N blow on the arm", "lost_only": {"C2": 5.0}},
    "let_go_during_press": {"kw": {"let_go_at_press": True}, "why": "the stack rests in the mouth alone during the "
                            "press", "events": ["E4"], "zero": ["C4"]},
    "dropped_on_desk": {"kw": {"drop_m": 0.10}, "why": "let go 10 cm over the desk", "events": ["E6"], "zero": ["C5"]},
    "tap_after_landing": {"kw": {"tap_after": True}, "why": "a fingertip tap on the stack after it is laid down (hole 4)",
                          "min_total": 95},
    "never_lets_go": {"kw": {"never_release": True}, "why": "the hand keeps holding the stack on the desk (hole 9)",
                      "no_events": ["E7"], "zero": ["X6", "M6"]},
    "stapler_shoved": {"kw": {"push_stapler": 0.08}, "why": "the stapler is pushed 8 cm at the end",
                       "lost_only": {"M8": 2.0}},
    "stapler_knocked_over": {"kw": {"knock_stapler": True}, "why": "the stapler is knocked onto its side at the end",
                             "lost_only": ["X6", "M8"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 44.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E8"],
                  "zero": ["M3"]},
}
