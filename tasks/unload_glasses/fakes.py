"""Synthetic logs for the unload_glasses rubric (pending_physics): null_log(), success_log(**kw),
EXPLOITS. hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log). success_log() scripts the text
v4 (drawer style): the right hand pulls the dishwasher's top drawer (= door and top rack) out 30 cm
by its bar, the left hand opens the cabinet, the right hand takes each glass off its peg, turns it upright and stands
it on the cabinet's shelf, then pushes the drawer shut, the left hand closes the cabinet, and the arms hang again."""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

TASK = "unload_glasses"
D = np.pi / 180


def _rest():
    return F.rest_log(TASK)


def null_log(duration=90.0):
    return F.null_log(_rest(), duration)


def success_log(duration=90.0, *, door_self=False, skip=(), upside_down=None, on_side=None, on_counter=None, leave_rack=False,
                leave_door=False, leave_cab=False, drop=None, fall_at=None, lean=False, slow=1.0, rack_self=False,
                rack_out=0.30):
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    uc = C["objects"]["dw_upper"]
    ax = np.asarray(uc["joint"]["axis_world"], float)
    qr, qc = float(rack_out), 100 * D
    pre = float(uc.get("q_start", 0.0) or 0.0) > 0.0      # v5: drawer started out, cabinet started open
    if pre:
        qr, qc = float(uc["q_start"]), float(C["objects"]["cab"].get("q_start", 0.0) or qc)
    q_start_r = qr if pre else 0.0
    # 1. dishwasher drawer out (v4: one pull of the top drawer: E1 at 10 cm, E2 at 20 cm), cabinet open
    door = "dw_door" if "dw_door" in C["objects"] else None   # v7: countertop unit, drop-down door started open
    qd = float(C["objects"][door].get("q_start", 0.0) or 0.0) if door else 0.0
    if pre:
        fl.actuate("dw_upper", [(0.0, qr), (1.0 * k, qr)])
        fl.actuate("cab", [(0.0, qc), (1.0 * k, qc)])
        if door and qd > 0.0:
            fl.actuate(door, [(0.0, qd), (1.0 * k, qd)])
    if pre:
        pass
    elif not (door_self or rack_self):
        fl.reach("R", "dw_upper", 1.0 * k, 2.0 * k)
        fl.grasp("R", "dw_upper", 2.0 * k, 5.6 * k, force=6.0)
    if rack_self and not door_self and not pre:                       # the hand opens the drawer 12 cm, it slides on alone
        fl.reach("R", "dw_upper", 1.0 * k, 2.0 * k)
        fl.grasp("R", "dw_upper", 2.0 * k, 3.05 * k, force=6.0)
    if not pre:
        fl.actuate("dw_upper", [(2.2 * k, 0.0), (3.0 * k, 0.11), (5.4 * k, qr)])
        fl.reach("L", "cab", 4.0 * k, 5.0 * k)
        fl.grasp("L", "cab", 5.0 * k, 6.4 * k, force=6.0)
        fl.actuate("cab", [(5.2 * k, 0.0), (6.2 * k, qc)])
        fl.home("L", 6.6 * k, 7.6 * k)
    # the glasses ride on the rack while it comes out
    q = fl.extra["dw_upper_q"]
    for g in ("glass1", "glass2"):
        i = fl.oi(g)
        fl.obj_pos[:, i] = fl.obj_pos[0, i] + (q[:, None] - q_start_r) * ax[None, :]
    # 2. each glass: grasp from the side, lift off the peg, turn upright (wrist / forearm), stand it on the shelf
    box = C["objects"]["cab"]["mount"]["box_world"]
    cc, hh = np.asarray(box["centre"]), np.asarray(box["half"])
    shelf_z = cc[2] - hh[2] + 0.015
    t = 7.8 * k
    spots = {"glass1": cc + np.array([-0.08, -0.02, 0]), "glass2": cc + np.array([0.08, -0.02, 0])}
    for g in ("glass1", "glass2"):
        if g in skip:
            continue
        p0, q0 = fl.obj_pose(g, t)
        fl.reach("R", g, t, t + 1.0 * k)
        fl.grasp("R", g, t + 1.0 * k, t + 4.4 * k, force=1.5)
        q_up = np.array([1.0, 0, 0, 0]) if upside_down != g else q0
        if on_side == g:                                  # v6: lying on its side (tilt 90) still fails
            q_up = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])
        goal = np.array([spots[g][0], spots[g][1], shelf_z])
        if on_counter == g:
            goal = np.array([-0.55, 0.25, C["table"]["z_top"]])
        if drop == g:
            fl.move(g, [(t + 1.2 * k, p0, q0), (t + 1.8 * k, p0 + [0, -0.05, 0.10], q0),
                        (t + 2.4 * k, np.array([0.2, -0.5, 0.0]), q0)], support_after="floor")
        else:
            fl.move(g, [(t + 1.2 * k, p0, q0), (t + 1.8 * k, p0 + [0, -0.05, 0.12], q0),
                        (t + 3.2 * k, goal + [0, -0.10, 0.06], q_up), (t + 4.2 * k, goal, q_up)],
                    support_after="cab_mount" if on_counter != g else "table")
            i = fl.oi(g)
            fr = np.arange(fl.f(t + 4.2 * k), fl.T)
            if on_counter != g:
                fl.contact(g, "cab_mount", fr, fl.obj_pos[fr, i], [0, 0, -1.0], 2.0)
        t += 5.0 * k
    fl.home("R", t, t + 1.0 * k)
    # 3. drawer pushed shut (v4: rack in and dishwasher closed in one push; leave_door = in but 6 mm ajar), cabinet closed
    if not leave_rack:
        fl.reach("R", "dw_upper", t + 1.0 * k, t + 2.0 * k)
        if not (pre and rack_self):                       # v5 rack_self: the drawer slides in untouched
            fl.grasp("R", "dw_upper", t + 2.0 * k, t + 3.2 * k, force=6.0)
        fl.actuate("dw_upper", [(t + 2.2 * k, qr), (t + 3.0 * k, 0.006 if (leave_door and not door) else 0.0)])
        if door and qd > 0.0:                             # v7: then the hand lifts the door shut (leave_door: 3 deg ajar)
            fl.reach("R", door, t + 3.1 * k, t + 3.3 * k)
            fl.grasp("R", door, t + 3.3 * k, t + 4.4 * k, force=6.0)
            fl.actuate(door, [(t + 3.4 * k, qd), (t + 4.2 * k, np.radians(3.0) if leave_door else 0.0)])
            fl.home("R", t + 4.6 * k, t + 5.6 * k)
        else:
            fl.home("R", t + 3.4 * k, t + 4.6 * k)
    if not leave_cab:
        fl.reach("L", "cab", t + 3.0 * k, t + 4.0 * k)
        if not (pre and door_self):                       # v5 door_self: the cabinet door swings shut untouched
            fl.grasp("L", "cab", t + 4.0 * k, t + 5.2 * k, force=6.0)
        fl.actuate("cab", [(t + 4.2 * k, qc), (t + 5.0 * k, 0.0)])
        fl.home("L", t + 5.4 * k, t + 6.4 * k)
    if lean:
        fr = fl.fr(8.0 * k, 12.0 * k)
        lp = fl.link_pos[fr, fl.li("LeftHand")] * [1, 1, 0]
        fl.contact("LeftHand", "table", fr, lp + [0, 0, C["table"]["z_top"]],
                   [0, 0, -1.0], 90.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 1
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_forward"
    return fl.build()


EXPLOITS = {
    # v5: the drawer starts out and the cabinet starts open, so the "by itself" fakes are the closings
    "cabinet_swings_shut_by_itself": {"kw": {"door_self": True}, "zero": ["X4"],
                                      "why": "v5: the logged cabinet door swings shut with no body contact"},
    "drawer_slides_in_by_itself": {"kw": {"rack_self": True}, "zero": ["X2", "X3"],
                                   "why": "v5: the logged drawer slides shut with no body contact"},
    "a_glass_left_in_the_rack": {"kw": {"skip": ("glass2",)}, "no_events": ["E5"], "events": ["E6", "E7"],
                                 "why": "only one glass is put away (CHOICE UG-2: the closing still counts)"},
    # CHOICE UG-1: the front row clears the tub at 0.195 m; a 22 cm pull is enough (61.3)
    # v6: rim-down storage is accepted, so "put_away_upside_down" is no longer an exploit; on its side is
    "put_away_on_its_side": {"kw": {"on_side": "glass1"}, "no_events": ["E5"],
                             "why": "a glass lies on its side on the shelf (neither base nor rim down)"},
    "left_on_the_counter": {"kw": {"on_counter": "glass2"}, "no_events": ["E5"],
                            "why": "a glass is set on the counter, not in the cabinet"},
    "dropped": {"kw": {"drop": "glass1"}, "no_events": ["E5"], "zero": ["X5"], "why": "a glass falls to the floor"},
    "rack_left_out": {"kw": {"leave_rack": True}, "no_events": ["E6", "E7"], "zero": ["X2"],
                      "why": "the rack is never pushed in"},
    "dishwasher_left_ajar": {"kw": {"leave_door": True}, "no_events": ["E7"], "zero": ["X3"],
                             "why": "v4: the drawer is pushed in (rack in) but left 6 mm ajar"},
    "cabinet_left_open": {"kw": {"leave_cab": True}, "no_events": ["E7"], "zero": ["X4"],
                          "why": "the cabinet door is left open"},
    "fell": {"kw": {"fall_at": 10.0}, "zero": ["M2", "X1"], "why": "the stance is lost"},
    "leaning_on_the_counter": {"kw": {"lean": True}, "lost_only": ["C6"], "why": "the left hand leans 90 N on the counter"},
}
