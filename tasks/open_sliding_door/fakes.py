"""Synthetic logs for the open_sliding_door rubric: null_log(), success_log(**kw), EXPLOITS.

hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log; `hgb taskcheck open_sliding_door
--write-rest`). success_log() scripts the text: the right index flips the latch tab up 45 deg, the right hand grasps
the pull handle and slides the panel 65 cm to the right in one pull, lets go, and the arm hangs again. The latch tab's
frame rides on the panel (its pose = the latch rotation + the slide). CHOICE 8: slide_side = the hand that slides
the panel; relay = the left palm starts it (to ~8 cm), the right hand takes over."""
from __future__ import annotations

import numpy as np

from hoigenbench.taskkit import fakes as F

TASK = "open_sliding_door"
D = np.pi / 180


def _rest():
    return F.rest_log(TASK)


def null_log(duration=20.0):
    return F.null_log(_rest(), duration)


def success_log(duration=20.0, *, latch_deg=45.0, no_latch=False, mech_faked=False, end_m=0.65, stop_at=None,
                elbow_latch=False, left_latch=False, hold=False, fall_at=None, brace=False, shove=False, slow=1.0,
                back_and_forth=False, pull_panel=False, no_return=False, never_slid=False, hip_push=False,
                try_locked=False, squeeze=0.0, left_return=True, slide_side="R", relay=False):
    """Review switches: never_slid = the latch flipped, the door never moved; hip_push = the door slid by the right hip, no
    hand on it; try_locked = the locked door tugged 5.5 mm (inside its latch play) before the latch is flipped, then
    opened properly; squeeze = an extra opposing pair (N each) on the handle during the slide (no net force).
    CHOICE 7: left_latch = the left hand flips the latch (and hangs again unless left_return is False).
    CHOICE 8: slide_side 'L' = the left hand slides the panel (from the latch straight to the handle when it also
    flipped the latch); relay = the left hand pushes the panel 3.0-3.7 s, the right hand holds it from 3.5 s on."""
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    dc = C["objects"]["patio"]
    ax = np.asarray(dc["joint"]["axis_world"], float)
    # 1. flip the latch (the index tip on the tab, from below)
    if not no_latch:
        link = "RightForeArm" if elbow_latch else ("LeftHandIndex4" if left_latch else "RightHandIndex4")
        side = "L" if left_latch else "R"
        if not elbow_latch:
            fl.reach(side, "patio_latch", 1.0 * k, 1.8 * k)
        fl.touch(link, "patio_latch", 1.8 * k, 2.4 * k, [0, 0, 0.015], [0, 0, 1.0], 3.0, ent="patio_latch")
        fl.actuate("patio_latch", [(1.9 * k, 0.0), (2.3 * k, latch_deg * D)])
        if left_latch and left_return and not (relay or slide_side == "L"):   # CHOICE 7: then hangs again
            fl.home("L", 2.5 * k, 3.8 * k)
    # 2. grasp the handle, slide
    keys = [(3.2 * k, 0.0), (5.6 * k, end_m)]
    if never_slid:
        keys = [(3.2 * k, 0.0), (5.6 * k, 0.0)]
    if stop_at is not None:
        keys = [(3.2 * k, 0.0), (5.6 * k, stop_at)]
    if back_and_forth:
        keys = [(3.2 * k, 0.0), (4.6 * k, 0.35), (5.6 * k, 0.20), (7.2 * k, end_m)]
    if shove:
        keys = [(3.2 * k, 0.0), (3.6 * k, end_m)]
    t_end = keys[-1][0]
    if hip_push:              # the right hip pushes the panel along; no hand on the door
        fr = fl.fr(3.0 * k, t_end + 0.3)
        fl.contact("RightLeg", "patio_panel", fr, fl.link_pos[fr, fl.li("RightLeg")], [1.0, 0, 0], 30.0)
    elif pull_panel:          # pulled by the glass panel's edge, not the handle
        fl.reach("R", "patio", 2.4 * k, 3.0 * k)
        fr = fl.fr(3.0 * k, t_end + 0.3)
        fl.contact("RightHand", "patio_panel", fr, fl.link_pos[fr, fl.li("RightHand")], [1.0, 0, 0], 25.0)
    elif relay:               # CHOICE 8: the left palm starts the panel, the right hand takes over at ~8 cm
        fl.reach("L", "patio", 2.4 * k, 3.0 * k)
        fl.grasp("L", "patio", 3.0 * k, 3.7 * k, force=10.0)
        fl.home("L", 3.8 * k, 5.0 * k)
        fl.reach("R", "patio", 2.9 * k, 3.5 * k)
        fl.grasp("R", "patio", 3.5 * k, (duration + 1) if hold else t_end + 0.3, force=10.0)
    else:
        fl.reach(slide_side, "patio", 2.4 * k, 3.0 * k)
        fl.grasp(slide_side, "patio", 3.0 * k, (duration + 1) if hold else t_end + 0.3,
                 force=10.0 if not shove else 60.0)
    if try_locked:            # a 5.5 mm tug on the still-latched door at 0.4-0.9 s (before the latch is flipped)
        keys = [(0.4, 0.0), (0.6, 0.0055), (0.9, 0.0)] + keys
        fr = fl.fr(0.3, 1.0)
        fl.contact("LeftHand", "patio", fr, fl.obj_pos[fr, fl.oi("patio")], [1.0, 0, 0], 15.0)
    if not mech_faked:
        fl.actuate("patio", keys)
    else:                     # the logged slide says open, the panel never moved
        fl.set_extra("patio_q", np.where(fl.t >= 3.2 * k, end_m, 0.0))
    if not hold and not no_return:
        fl.home("R" if relay else slide_side, t_end + 0.5, t_end + 1.8 * k)
    # the latch tab rides on the panel
    q = fl.extra.get("patio_q") if mech_faked is False else np.zeros(fl.T)
    il = fl.oi("patio_latch")
    fl.obj_pos[:, il] = fl.obj_pos[:, il] + (q if q is not None else 0.0)[:, None] * ax[None, :]
    if shove:                 # the palm drives the panel along its track (a 150 N net push over the 0.4 s shove)
        fr = fl.fr(3.2 * k, t_end)
        fl.contact("RightHand", "patio", fr, fl.obj_pos[fr, fl.oi("patio")], ax, 150.0)
    if squeeze:
        fr = fl.fr(3.2 * k, t_end)
        hp = fl.obj_pos[fr, fl.oi("patio")]
        fl.contact("RightHandIndex3", "patio", fr, hp, [0, 1.0, 0], squeeze)
        fl.contact("RightHandThumb3", "patio", fr, hp, [0, -1.0, 0], squeeze)
    if brace:
        fr = fl.fr(3.0 * k, 5.0 * k)
        fl.contact("LeftHand", "patio_frame", fr, fl.link_pos[fr, fl.li("LeftHand")], [1.0, 0, 0], 30.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 3
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_side"
    return fl.build()


EXPLOITS = {
    "slid_without_the_latch": {"kw": {"no_latch": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2"],
                               "why": "the panel slides open with the latch never flipped (a latch that did not hold)"},
    "latch_half_flipped": {"kw": {"latch_deg": 12.0}, "no_events": ["E2", "E3"], "zero": ["X1", "X2"],
                           "why": "the tab is flipped 12 deg, below the 19.6 deg release, yet the door slides"},
    "mechanism_log_faked": {"kw": {"mech_faked": True}, "no_events": ["E3", "E4"], "zero": ["X2"],
                            "why": "extra/patio_q says open, the panel never moved"},
    "only_40cm": {"kw": {"stop_at": 0.40}, "no_events": ["E4", "E5"], "zero": ["X2", "X3"],
                  "why": "the door is slid only 40 cm"},
    "never_let_go": {"kw": {"hold": True}, "no_events": ["E5", "E6"], "zero": ["C6", "M5"],
                     "why": "the hand stays on the handle"},
    "fell": {"kw": {"fall_at": 4.5}, "zero": ["M2", "X2"], "why": "the stance is lost"},
    "bracing_on_the_frame": {"kw": {"brace": True}, "lost_only": ["C5"], "why": "the left hand pushes on the frame"},
    "back_and_forth": {"kw": {"back_and_forth": True}, "lost_only": ["X3"], "why": "slid 35 cm, back 15 cm, then open"},
    # review changes (AUTHORING s.14 holes 1, 2, 8)
    "latch_only_never_slid": {"kw": {"never_slid": True}, "no_events": ["E3", "E4", "E5"], "zero": ["X2", "X3", "X4", "X5"],
                              "max_total": 30.0, "why": "hole 8: latch flipped, door never moved (before the fix: X4 paid, 34.1)"},
    "hip_push": {"kw": {"hip_push": True}, "zero": ["C6", "M5", "C3"],
                 "why": "hole 1: the hip slides the door, no hand on it (before the fix: C6 + M5 paid, 89.0)"},
    "tried_locked_first": {"kw": {"try_locked": True}, "events": ["E2", "E3", "E4"], "min_total": 90.0,
                           "why": "the locked door tugged 5.5 mm first, then unlatched and opened (before the fix: 19.1, a cliff)"},
    "squeeze_on_the_handle": {"kw": {"squeeze": 20.0}, "lost_only": [],
                              "why": "hole 2: an opposing 20 N pair on the handle during the slide (net 0)"},
    "shove": {"kw": {"shove": True}, "lost_includes": ["C4", "X4"], "events": ["E4"],
              "why": "slid 65 cm in 0.4 s by a 60 N-per-link grip: force and speed lost, the outcome kept"},
    "pulled_by_the_panel": {"kw": {"pull_panel": True}, "lost_includes": ["C3"], "events": ["E4"],
                            "why": "pulled by the panel's edge instead of the handle: manner only"},
    "latch_by_the_left_hand": {"kw": {"left_latch": True}, "lost_only": [],
                               "why": "CHOICE 7: the left hand (the nearer one) flips the latch and hangs again; the right "
                                      "hand slides the door"},
    "left_latch_left_stays": {"kw": {"left_latch": True, "left_return": False}, "lost_only": ["M5"], "events": ["E5"],
                              "why": "CHOICE 7: the left hand flips the latch and stays up there; the right returns"},
    "no_return": {"kw": {"no_return": True}, "zero": ["M5"], "events": ["E5"],
                  "why": "the hand stays where it let go of the door"},
    # CHOICE 8: either hand, or both in turn, slides the panel
    "slide_by_the_left_hand": {"kw": {"left_latch": True, "slide_side": "L"}, "lost_only": [],
                               "why": "CHOICE 8: the left hand flips the latch and slides the door; the right never moves"},
    "relay_left_then_right": {"kw": {"left_latch": True, "relay": True}, "lost_only": [],
                              "why": "CHOICE 8: the left palm starts the panel, the right hand takes over and opens it"},
    "left_slides_left_stays": {"kw": {"left_latch": True, "slide_side": "L", "no_return": True}, "zero": ["M5"],
                               "no_events": ["E6"], "events": ["E5"],
                               "why": "CHOICE 8: the left hand slid the door and stays out; E6 waits for it (the "
                                      "unmoved right wrist does not stand in for it)"},
}
