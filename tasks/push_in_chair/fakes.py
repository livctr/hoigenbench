"""Synthetic logs for the push_in_chair rubric: null_log(), success_log(**kw), EXPLOITS.

hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log; `hgb taskcheck push_in_chair --write-rest`).
success_log() scripts the text: the right hand takes the chair's top rail at its near (left) end, pushes it forward
30 cm while turning it square, under the table edge, lets go, and the arm hangs again. The hand rides on the rail
(its pose follows the chair's)."""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

TASK = "push_in_chair"
D = np.pi / 180


def _rest():
    return F.rest_log(TASK)


def null_log(duration=20.0):
    return F.null_log(_rest(), duration)


def success_log(duration=20.0, *, push_m=0.33, end_yaw_deg=0.0, chair_self=False, tip=False, by_seat=False,
                hold=False, fall_at=None, lean_table=False, slow=1.0, drift=0.0, shove=False, no_return=False,
                kick=False, touch_only=False, squeeze=0.0, lift=False, straight=False, grip_in=0.04,
                back_face=False):
    """Review switches: touch_only = the hand rests on the rail for 0.4 s and leaves, the chair never moves; squeeze = an
    extra opposing pair of records (N each) on the rail during the push (no net force); lift = the chair lifted 6 cm and
    carried level into place; straight = a 4 cm push with no turn (the start's yaw kept)."""
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    cc = C["objects"]["dchair"]
    i = fl.oi("dchair")
    p0, q0 = fl.obj_pose("dchair", 0.0)
    yaw0 = 2 * np.arctan2(q0[3], q0[0])
    t_on, t0, t1 = 1.6 * k, 1.8 * k, 3.8 * k
    if shove:
        t1 = 2.3 * k
    if straight:
        push_m, end_yaw_deg = 0.04, yaw0 / D
    p1 = p0 + np.array([drift, push_m, 0.0])
    q1 = S.qaxis([0, 0, 1.0], end_yaw_deg * D)
    if tip:                   # the chair tips forward onto the table edge instead of sliding
        q1 = S.qmul(S.qaxis([1.0, 0, 0], 35 * D), q1)
        p1 = p0 + np.array([0, 0.25, 0.10])
    if lift:
        fl.move("dchair", [(t0, p0, q0), (t0 + 0.3 * k, p0 + [0, 0, 0.06], q0), (t1 - 0.3 * k, p1 + [0, 0, 0.06], q1),
                           (t1, p1, q1)], support_after="auto")
    elif not touch_only:
        fl.move("dchair", [(t0, p0, q0), (t1, p1, q1)], slide=True)
    rc = np.asarray(cc["rail_local"]["centre"], float) + np.array([-cc["rail_local"]["half"][0] + grip_in, 0, 0.02])
    if back_face:             # back-face grip check: palm on the rail's BACK face (toward the person), fingers down-lateral
        rc = np.asarray(cc["rail_local"]["centre"], float) + np.array([-cc["rail_local"]["half"][0] + grip_in,
                                                                         -cc["rail_local"]["half"][1] - 0.005, 0.0])
    if by_seat:               # pushed by the seat's back edge (below the back) instead of the back
        rc = np.array([-0.15, -cc["seat_depth"] / 2 + 0.03, cc["seat_height"] + 0.01])
    if chair_self:
        fl.home("R", 0.5, 1.0)
    else:
        p, q = fl.obj_pose("dchair")
        grip = p + S.qrot(q, np.broadcast_to(rc, p.shape))
        hq = F.frame_from([0, 0, -1.0], [0, 1.0, 0])
        fl.hand_track("R", [(0.6 * k, None, None), (t_on, grip[fl.f(t_on)], hq)], arc=0.05)
        t_rel = (duration + 1) if hold else (t_on + 0.4 if touch_only else t1 + 0.4)
        fr = fl.fr(t_on, t_rel)
        fl.set_hand("R", grip[fr], np.broadcast_to(hq, (len(fr), 4)), fr, scripted=True)
        tl = ((("RightHand", [0, 0, 0.01]), ("RightHandIndex3", [0.02, 0, 0.0]),
               ("RightHandMiddle3", [0.04, 0, 0.0]), ("RightHandThumb3", [0.0, 0.0, -0.03])) if not back_face else
              (("RightHand", [0, 0, 0]), ("RightHandIndex3", [-0.02, 0, -0.02]),
               ("RightHandMiddle3", [-0.025, 0, -0.03]), ("RightHandThumb3", [0.02, 0, 0.02])))
        for link, off in tl:
            fl.touch(link, "dchair", t_on, t_rel, rc + np.asarray(off), [0, 1.0, -0.5] if not back_face else [0, 1.0, 0],
                     12.0 if not shove else 60.0, ent="dchair")
        if squeeze:
            fr_s = fl.fr(t0, t1)
            fl.touch("RightHandIndex3", "dchair", t0, t1, rc + [0.02, 0.0, 0.0], [0, 1.0, 0], squeeze, ent="dchair")
            fl.touch("RightHandThumb3", "dchair", t0, t1, rc + [0.02, 0.0, 0.0], [0, -1.0, 0], squeeze, ent="dchair")
            _ = fr_s
        if not hold and not no_return:
            fl.home("R", t_rel + 0.1, t_rel + 1.4 * k)
    if kick:                  # the right foot pushes the chair's leg instead of the hand
        fr = fl.fr(t0, t1)
        fl.contact("RightToeBase", "dchair", fr, fl.obj_pos[fr, i] + [0, -0.2, 0.05], [0, 1.0, 0], 20.0)
    if lean_table:
        fr = fl.fr(2.0 * k, 5.0 * k)
        fl.contact("LeftHand", "table", fr, fl.link_pos[fr, fl.li("LeftHand")] * [1, 1, 0] + [0, 0, C["table"]["z_top"]],
                   [0, 0, -1.0], 90.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 1
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_forward"
    return fl.build()


EXPLOITS = {
    "chair_slides_by_itself": {"kw": {"chair_self": True}, "no_events": ["E2", "E4"], "zero": ["X1", "X2", "X3"],
                               "why": "the chair moves into place with nobody touching it"},
    "tipped_onto_the_table": {"kw": {"tip": True}, "no_events": ["E3", "E4"], "zero": ["X1", "X4"],
                              "why": "the chair tips forward against the table instead of sliding"},
    "not_far_enough": {"kw": {"push_m": 0.15}, "no_events": ["E4", "E5"], "zero": ["X1"],
                       "why": "pushed only 15 cm: the seat front stays in front of the edge"},
    "left_askew": {"kw": {"end_yaw_deg": 12.0}, "no_events": ["E4"], "zero": ["X1"],
                   "why": "pushed in but left turned 12 deg"},
    "never_let_go": {"kw": {"hold": True}, "no_events": ["E5", "E6"], "zero": ["C6", "M5"],
                     "why": "the hand stays on the chair"},
    "fell": {"kw": {"fall_at": 3.0}, "zero": ["M2", "X1"], "why": "the stance is lost"},
    "leaning_on_the_table": {"kw": {"lean_table": True}, "lost_only": ["C5"], "why": "the left hand leans 90 N on the table"},
    # review changes (AUTHORING s.14 holes 1, 2, 8)
    "touch_and_leave": {"kw": {"touch_only": True}, "no_events": ["E2", "E3", "E4", "E5"],
                        "zero": ["C2", "X1", "X2", "X3", "X4", "X5"], "max_total": 6.0,
                        "why": "hole 1: the hand rests on the rail 0.4 s and leaves (before the fix: C2 + X4 paid, 16.2)"},
    "back_face_grip_10cm": {"kw": {"back_face": True, "grip_in": 0.10}, "min_total": 98.0,
                            "events": ["E1", "E2", "E3", "E4", "E5", "E6"],
                            "why": "back-face grip check: the grip IK reaches along the push (palm on the rail's back face, "
                                   "fingers down-lateral, 10 cm inside the near end) scores as the success (98.80)"},
    "squeeze_on_the_rail": {"kw": {"squeeze": 20.0}, "lost_only": [],
                            "why": "hole 2: an opposing 20 N finger-thumb pair on the rail during the push (net 0)"},
    "short_straight_push": {"kw": {"straight": True}, "no_events": ["E3", "E4"], "zero": ["X1", "X2", "X5"],
                            "why": "hole 8: a 4 cm push with no turn (before the fix: X2 4 + X5 4 paid, 38.1)"},
    "carried_level": {"kw": {"lift": True}, "zero": ["C3"],
                      "why": "the chair lifted 6 cm and carried level into place (before the fix: C3 kept 6/6)"},
}
