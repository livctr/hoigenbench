"""earbuds_in_case fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the
task's real rest frame (source/rest_log). success_log(): the right hand flips the lid open by its tab; the left hand
pinches the left earbud, turns it stem-down and sets it into the left well; the right hand does the right earbud; the
right hand pushes the lid shut; both hands home. Its keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
CASE, LID, BL, BR = "case", "case_lid", "bud_L", "bud_R"
S = F.S
OPEN = np.radians(100.0)
Q_DOWN = S.qmul(S.qaxis([0, 0, 1.0], np.pi / 2), S.qaxis([0, 1.0, 0], np.pi / 2))   # bud stem -> -z, head face -> +y
HOME_Y, HOME_Z = -0.0035, 0.0134          # the bud origin when its stem tip rests on a well's floor (case frame)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def _lid(fl, t0, t1, a0, a1, side, touch=True, link=None, hand_follow=True, at="tab"):
    """Turn the lid from angle a0 to a1 about its hinge (axis -x at the back top edge); the hand `side` touches the
    tab (opening) or the lid's top (closing) and follows it."""
    c = fl.obj_const(CASE)
    il = fl.oi(LID)
    pc, qc = fl.obj_pose(CASE, t0)
    pl, _ = fl.obj_pose(LID, t0)
    fr = fl.fr(t0, t1)
    u = F.minjerk((fl.t[fr] - t0) / (t1 - t0))
    ang = a0 + (a1 - a0) * u
    qs = np.array([S.qmul(qc, S.qaxis([-1.0, 0, 0], a)) for a in ang])
    fl.obj_quat[fr, il] = qs
    qa = S.qmul(qc, S.qaxis([-1.0, 0, 0], a1))
    fl.obj_quat[fl.fr(t1), il] = qa
    piv = np.asarray(c["joint"]["pivot_local"], float)
    loc = (np.asarray(c["tab_local"], float) - piv) if at == "tab" else np.array([0.0, -0.013, 0.015])
    pts = pl + S.qrot(qs, np.broadcast_to(loc, (len(fr), 3)))
    if hand_follow:
        _, hq = fl.hand_pose(side, t0)
        fl.set_hand(side, pts + [0, -0.02, 0.03], hq, fr, scripted=True)
        fl.set_hand(side, pts[-1] + [0, -0.02, 0.03], hq, fl.fr(t1, t1 + 0.3))
    if touch:
        H = SOMA.hand(side)
        for lk in ([link] if link else [H.distal("thumb"), H.distal("index")]):
            fl.contact(lk, LID, fr, pts, np.broadcast_to([0, 0, 1.0 if at == "tab" else -1.0], (len(fr), 3)), 0.8)
    return pts


def _home_pose(fl, well, t, lying=False, lift=0.0):
    c = fl.obj_const(CASE)
    w = c["wells"][well]
    xc = 0.5 * (w["lo"][0] + w["hi"][0])
    pc, qc = fl.obj_pose(CASE, t)
    if lying:      # lying across the well's mouth on its side (not stem-down)
        return pc + S.qrot(qc, [xc, 0.0, c["rim_z_local"]]), qc
    return pc + S.qrot(qc, [xc, HOME_Y, HOME_Z + lift]), S.qmul(qc, Q_DOWN)


def _bud(fl, side, bud, well, t0, push=False, toss=False, lying=False, high=0.0, force=0.3, press_after=0.0):
    """Reach (pinch), lift, turn stem-down over the well, lower in, let go: t0 .. t0 + 3.4 s."""
    p0, q0 = fl.obj_pose(bud, 0)
    tgt, qt = _home_pose(fl, well, t0, lying=lying, lift=high)
    if push:
        fl.slide(side, bud, t0 + 1.0, t0 + 3.2, tgt[:2] - p0[:2])
        return
    if not toss:
        lay = fl.reach(side, bud, t0, t0 + 1.0, style="pinch")
        fl.grasp(side, bud, t0 + 1.0, t0 + 3.4, lay, force=1.0)
    fl.move(bud, [(t0 + 1.3, p0, q0), (t0 + 3.2, tgt, qt)], support_after=None, arc=0.08)   # one smooth movement
    fl.contact(bud, CASE, fl.fr(t0 + 2.3, t0 + 3.2), tgt, [0, 0, -1.0], force)
    fl.contact(bud, CASE, fl.fr(t0 + 3.2, fl.T / fl.hz), tgt, [0, 0, -1.0], 0.05)
    if press_after and not toss:        # hole 21: jammed at press_after N after it is seated, the pinch still on
        fl.contact(bud, CASE, fl.fr(t0 + 3.23, t0 + 3.38), tgt, [0, 0, -1.0], press_after)


def success_log(*, swap_hands: bool = False, right_first: bool = False, push_left: bool = False,
                toss_left: bool = False, left_lying: bool = False, left_high: float = 0.0, swap_wells: bool = False,
                no_right: bool = False, never_close: bool = False, close_touch: bool = True, close_link: str | None = None,
                keep_holding: bool = False, jam_force: float = 0.3, slow: float = 1.0, return_home: bool = True,
                duration_s: float = 15.0, press_after_in: float = 0.0):
    """The scripted ideal and its variants: swap_hands (the right hand does the left earbud and vice versa),
    right_first, push_left (slid, no grasp), toss_left (moved in with no hand), left_lying (laid across the well, not
    stem-down), left_high (m above the floor), swap_wells (each earbud in the other well), no_right, never_close,
    close_touch False (the lid shuts with nobody on it), close_link (a non-hand link shuts it), keep_holding (the hand
    stays on the shut lid), jam_force (N bud-case while setting in), slow, return_home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 14.0 * k + 2.0))
    T = lambda v: v * k
    hl, hr = ("R", "L") if swap_hands else ("L", "R")
    # open: the right hand to the tab, the lid flipped up
    c = fl.obj_const(CASE)
    pc, qc = fl.obj_pose(CASE, 0)
    tab = pc + S.qrot(qc, c["tab_local"])
    fl.hand_track("R", [(T(0.5), None, None), (T(1.5), tab + [0, -0.02, 0.03], None)], arc=0.06)
    _lid(fl, T(1.6), T(2.4), 0.0, OPEN, "R")
    tL, tR = (T(2.6), T(4.2)) if not right_first else (T(4.2), T(2.6))
    wl, wr = ("R", "L") if swap_wells else ("L", "R")
    _bud(fl, hl, BL, wl, tL, push=push_left, toss=toss_left, lying=left_lying, high=left_high, force=jam_force,
         press_after=press_after_in)
    if not no_right:
        _bud(fl, hr, BR, wr, tR)
    if return_home:
        fl.home(hl, tL + T(3.5), tL + T(5.0))
    tc = max(tL, tR) + T(3.6)
    if not never_close:
        pl, _ = fl.obj_pose(LID, tc)
        fl.hand_track(hr, [(tc, None, None), (tc + T(0.8), pl + S.qrot(fl.obj_pose(LID, tc)[1], [0, -0.013, 0.015])
                                                + [0, -0.02, 0.03], None)], arc=0.04)
        _lid(fl, tc + T(0.9), tc + T(1.6), OPEN, 0.0, hr, touch=close_touch, link=close_link,
             hand_follow=close_touch, at="top")
        if keep_holding:
            pl, ql = fl.obj_pose(LID, tc + T(1.7))
            fl.contact(SOMA.hand(hr).distal("index"), LID, fl.fr(tc + T(1.6), fl.T / fl.hz),
                       pl + S.qrot(ql, [0, -0.013, 0.015]), [0, 0, -1.0], 1.0)
        elif return_home:
            fl.home(hr, tc + T(1.8), tc + T(3.3))
    elif return_home:
        fl.home(hr, tR + T(3.5), tR + T(5.0))
    return fl.build()


EXPLOITS = {
    "left_pushed_not_grasped": {"kw": {"push_left": True}, "why": "the palm slides the left earbud toward the case",
                                "no_events": ["E2", "E3", "E6"], "zero": ["X2", "X4", "X5"]},
    "left_tossed_in": {"kw": {"toss_left": True}, "why": "the left earbud moves into its well with no hand on it",
                       "no_events": ["E2", "E3"], "zero": ["X2", "X4"]},
    "left_laid_across": {"kw": {"left_lying": True}, "why": "the left earbud is laid on its side across the well's "
                         "mouth, not stem-down", "no_events": ["E3"], "zero": ["X2", "X4"]},
    "left_not_down": {"kw": {"left_high": 0.012}, "why": "the left earbud is let go 12 mm above the well's floor "
                      "(held there in the fake: not resting in the well)", "no_events": ["E3"], "zero": ["X2"]},
    "wells_swapped": {"kw": {"swap_wells": True}, "why": "each earbud in the other's well", "no_events": ["E3", "E5",
                      "E6"], "zero": ["X2", "X3", "X4", "X5"]},
    "right_missing": {"kw": {"no_right": True}, "why": "the right earbud is never put in",
                      "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4", "X5"]},
    "never_closed": {"kw": {"never_close": True}, "why": "the lid is left open", "no_events": ["E6", "E7"],
                     "zero": ["X4", "X5", "M7"]},
    "lid_shuts_by_itself": {"kw": {"close_touch": False}, "why": "the lid shuts with nobody on it (a tampered log)",
                            "no_events": ["E6"], "zero": ["X4", "X5"]},
    "hand_stays_on_lid": {"kw": {"keep_holding": True}, "why": "the hand keeps pressing the shut lid (hole 9)",
                          "events": ["E6"], "no_events": ["E7"], "zero": ["X5", "M7"]},
    "swapped_hands": {"kw": {"swap_hands": True}, "why": "the right hand does the left earbud and the left the right one",
                      "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"], "min_total": 85},
    "right_first": {"kw": {"right_first": True}, "why": "the right earbud goes in first (allowed)",
                    "events": ["E3", "E5", "E6"], "min_total": 95},
    "lid_shut_by_forearm": {"kw": {"close_link": "RightForeArm"}, "why": "the forearm pushes the lid shut (the outcome "
                            "counts; C5 and C3 lose)", "events": ["E6"], "lost_only": ["C5", "C3"]},
    "earbud_jammed": {"kw": {"jam_force": 20.0}, "why": "the left earbud is jammed in at 20 N",
                      "lost_only": {"C4": 3.0}},
    "earbud_pressed_after_seated": {"kw": {"press_after_in": 20.0}, "why": "hole 21, window end: the left "
                                    "earbud jammed at 20 N after E3 (seated), before the pinch lets go",
                                    "lost_only": {"C4": 3.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 46.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E8"],
                  "zero": ["M3"]},
}
