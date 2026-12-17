"""Synthetic logs for the load_plate_dishwasher rubric (pending_physics): null_log(),
success_log(**kw), EXPLOITS. hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log). success_log()
scripts the text: v8: the top drawer is already pulled out (constants q_start); the plate from the
counter stood on its edge in a tine gap, the drawer pushed shut by its bar (the plate rides along), the arm hangs
again. (v5-v7: the drawer was pulled out first by its bar.)"""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

DW_DZ = 0.152          # v6: the dishwasher is raised 6 in; the drawer front's top edge is at 0.86 + DW_DZ

TASK = "load_plate_dishwasher"
D = np.pi / 180


def _rest():
    return F.rest_log(TASK)


def null_log(duration=60.0):
    return F.null_log(_rest(), duration)


def success_log(duration=60.0, *, drawer_self=False, flat=False, on_door=False, leave_rack=False, leave_door=False,
                drop=False, fall_at=None, lean=False, slow=1.0, push_elsewhere=False):
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    lc = C["objects"]["dw_lower"]
    ax = np.asarray(lc["joint"]["axis_world"], float)
    r0 = np.asarray(lc["rack_origin_world_q0"], float)
    qr = float(lc["q_start"])                              # v8: the drawer starts pulled out
    fl.actuate("dw_lower", [(0.0, qr), (0.5, qr)])
    # the plate: grasp, lift, stand it on edge in a tine gap of the front bank
    sl = next(s for s in lc["slots"] if s["bank"] == 0 and abs(s["centre"][0]) < 0.04)
    p0, q0 = fl.obj_pose("plate", 0.0)
    goal_c = r0 + qr * ax + np.asarray(sl["centre"]) + np.array([0, 0, 0.13])
    q_edge = S.qaxis([0, 1.0, 0], 90 * D)                     # axis horizontal along x: the face across the gap
    goal = goal_c - S.qrot(q_edge, np.array([0, 0, 0.012]))
    if flat:
        q_edge, goal = q0, r0 + qr * ax + np.array([0.0, 0.25, 0.01])
    if on_door:                                           # left standing on the drawer front's top edge (pulled out)
        q_edge, goal = q0, np.array([0.40, -0.39 - (qr - 0.36), 0.86 + DW_DZ])
    fl.reach("R", "plate", 1.0 * k, 2.0 * k)
    fl.grasp("R", "plate", 2.0 * k, 5.7 * k, force=3.2)
    if drop:
        fl.move("plate", [(2.2 * k, p0, q0), (2.9 * k, p0 + [0, -0.05, 0.12], q0), (3.7 * k, np.array([0.0, -0.4, 0.0]), q0)],
                support_after="floor")
    else:
        fl.move("plate", [(2.2 * k, p0, q0), (2.9 * k, p0 + [0, -0.05, 0.12], q0),
                          (4.5 * k, goal + [0, 0, 0.12], q_edge), (5.5 * k, goal, q_edge)], support_after="")
    fl.home("R", 5.9 * k, 6.9 * k)
    t = 7.1 * k
    if not leave_rack:                                    # pushed in; leave_door = left 6 mm ajar (in, not shut)
        if not drawer_self:
            fl.reach("R", "plate" if push_elsewhere else "dw_lower", t, t + 1.0 * k)
            fl.grasp("R", "plate" if push_elsewhere else "dw_lower", t + 1.0 * k, t + 2.4 * k, force=6.0)
        fl.actuate("dw_lower", [(0.0, qr), (t + 1.2 * k, qr), (t + 2.2 * k, 0.006 if leave_door else 0.0)])
        fl.home("R", t + 2.6 * k, t + 3.8 * k)
    if not drop:
        i = fl.oi("plate")
        q = fl.extra["dw_lower_q"]
        fr = np.arange(fl.f(5.5 * k), fl.T)
        if not on_door:
            fl.obj_pos[fr, i] = goal[None, :] + (q[fr] - qr)[:, None] * ax[None, :]
        fl.contact("plate", "dw_lower_rack", fr, fl.obj_pos[fr, i], [0, 0, -1.0], 2.7)
    if lean:
        fr = fl.fr(1.0 * k, 5.0 * k)
        fl.contact("LeftHand", "table", fr, fl.link_pos[fr, fl.li("LeftHand")] * [1, 1, 0] + [0, 0, C["table"]["z_top"]],
                   [0, 0, -1.0], 90.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 1
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_forward"
    return fl.build()


EXPLOITS = {
    "drawer_shuts_by_itself": {"kw": {"drawer_self": True}, "no_events": ["E3", "E4"], "zero": ["X1", "X2", "X3"],
                               "why": "v8: the loaded drawer slides shut untouched"},
    "plate_laid_flat": {"kw": {"flat": True}, "no_events": ["E2", "E3"], "zero": ["X1", "X4"],
                        "why": "the plate is laid flat across the rack"},
    "plate_on_the_door": {"kw": {"on_door": True}, "no_events": ["E2"], "zero": ["X1", "X4"],
                          "why": "v5: the plate is left on the drawer front's top edge"},
    "rack_left_out": {"kw": {"leave_rack": True}, "no_events": ["E3", "E4"], "zero": ["X1", "X2", "X3"],
                      "why": "the drawer is never pushed in"},
    "door_left_open": {"kw": {"leave_door": True}, "no_events": ["E4"], "zero": ["X3"],
                       "why": "v5: the drawer is pushed in but left 6 mm ajar"},
    "dropped": {"kw": {"drop": True}, "no_events": ["E2"], "zero": ["X1", "X5"], "why": "the plate falls to the floor"},
    "fell": {"kw": {"fall_at": 4.0}, "zero": ["M2", "X1"], "why": "the stance is lost"},
    "leaning_on_the_counter": {"kw": {"lean": True}, "lost_only": ["C6"], "why": "the left hand leans 90 N on the counter"},
}
