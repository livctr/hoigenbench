"""Synthetic logs for the produce_to_crisper rubric: null_log(), success_log(**kw), EXPLOITS.

hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log; `hgb taskcheck produce_to_crisper
--write-rest`). success_log() scripts the text: the right hand opens the door to 60 deg, pulls the left crisper out
25 cm, puts the lettuce and the two apples into its front half one by one, pushes it in (the produce rides along),
closes the door, and the arm hangs again."""
from __future__ import annotations

import numpy as np

from hoigenbench.taskkit import fakes as F

TASK = "produce_to_crisper"
D = np.pi / 180
ITEMS = ("lettuce", "apple1", "apple2")


def _rest():
    return F.rest_log(TASK)


def null_log(duration=72.0):   # task v4: episode 72 s
    return F.null_log(_rest(), duration)


def success_log(duration=60.0, *, door_self=False, drawer_self=False, skip=(), on_rim=None, leave_drawer=False,
                leave_door=False, knocked_out=None, hold_last=False, fall_at=None, lean=False, slow=1.0,
                drop=None, push_items=None, toss=None, contactless=False, pile=False, squeeze=0.0, high_drop=None,
                tap_after_toss=False, lettuce_hands=None):
    """Switches (later additions): toss = an item released 10 cm above the counter that flies into the drawer;
    contactless = the items move into the drawer with no body contact at all; pile = apple2 rests on the lettuce inside
    the drawer; squeeze = an extra opposing pair of records (N each) on the door handle while it is pulled (no net
    force); high_drop = an item let go 15 cm above the drawer floor; tap_after_toss = the tossed item is tapped by a
    fingertip after it lands in the drawer."""
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    cc = C["objects"]["fridge_crisper_l"]
    ax = np.asarray(cc["joint"]["axis_world"], float)
    cin = np.asarray(cc["interior"]["centre_world_q0"], float)
    floor_z = float(cc["interior"]["floor_z"])
    qo, dq = 60 * D, 0.25
    # 1. door
    if not door_self:
        fl.reach("R", "fridge_door", 1.0 * k, 2.0 * k)
        fl.grasp("R", "fridge_door", 2.0 * k, 3.6 * k, force=8.0)
    fl.actuate("fridge_door", [(2.2 * k, 0.0), (3.4 * k, qo)])
    # 2. crisper out
    if not drawer_self:
        fl.reach("R", "fridge_crisper_l", 3.7 * k, 4.7 * k)
        fl.grasp("R", "fridge_crisper_l", 4.7 * k, 6.2 * k, force=4.0)
    fl.actuate("fridge_crisper_l", [(4.9 * k, 0.0), (6.0 * k, dq)])
    # 3. the produce, one by one, into the front half of the drawer (its interior shifted out by dq)
    # release spots inside the IK-reachable left-front part of the drawer (feasibility.md 1)
    slots = {"lettuce": (-0.119, -0.055), "apple1": (-0.009, -0.155), "apple2": (-0.009, -0.075)}
    if pile:                      # apple2 on top of the lettuce (lettuce height 0.09 m, task v5 lettuce_small_light)
        slots["apple2"] = slots["lettuce"]
    t = 6.4 * k
    placed = {}
    for it in ITEMS:
        if it in skip:
            continue
        p0, q0 = fl.obj_pose(it, 0.0)
        sx, sy = slots[it]
        goal = np.array([cin[0] + sx, cin[1] + sy, floor_z]) + dq * ax
        if on_rim == it:          # left balanced on the drawer's front wall top, not inside
            goal = goal + np.array([0, -0.12, 0.20])
        if pile and it == "apple2":
            goal = goal + np.array([0, 0, 0.09])
        if contactless:           # the item moves into the drawer by itself (no reach, no grasp)
            fl.move(it, [(t + 1.1 * k, p0, q0), (t + 1.8 * k, p0 + [0, 0, 0.15], q0),
                         (t + 2.8 * k, goal + [0, 0, 0.08], q0), (t + 3.3 * k, goal, q0)], support_after="")
            placed[it] = (goal, q0, t + 3.3 * k)
            t += 3.6 * k
            continue
        if toss == it:            # lifted 10 cm, released over the counter, flies 0.5 m into the drawer
            fl.reach("R", it, t, t + 0.9 * k)
            fl.grasp("R", it, t + 0.9 * k, t + 1.8 * k, force=2.0)
            fl.move(it, [(t + 1.1 * k, p0, q0), (t + 1.8 * k, p0 + [0, 0, 0.10], q0),
                         (t + 2.3 * k, goal + [0, 0, 0.05], q0), (t + 2.4 * k, goal, q0)], support_after="")
            placed[it] = (goal, q0, t + 2.4 * k)
            if tap_after_toss:
                fl.hand_track("R", [(t + 2.0 * k, None, None), (t + 2.6 * k, goal + [0, 0, 0.12], None)], arc=0.05)
                fl.touch(fl.hand_links("R")[0], it, t + 2.7 * k, t + 2.85 * k, [0, 0, 0.06], [0, 0, -1.0], 1.0)
            t += 3.6 * k
            continue
        if push_items == it:      # pushed along the counter toward the fridge with the palm (no grasp)
            fl.slide("R", it, t, t + 1.0, (0.10, 0.0))
            t += 1.6 * k
            continue
        fl.reach("R", it, t, t + 0.9 * k)
        t_open = t + 3.4 * k
        hold_to = duration + 1 if (hold_last and it == ITEMS[-1]) else t_open
        if it == "lettuce" and lettuce_hands:   # CHOICE 9: "two" = held between the two palms; "one" = one palm only
            for sd, sx_ in (("R", 0.0525), ("L", -0.0525))[:2 if lettuce_hands == "two" else 1]:   # v4 head 105 x 90 mm
                fl.touch(fl.hand_links(sd)[0], it, t + 0.9 * k, hold_to, [sx_, 0, 0.045], [-np.sign(sx_), 0, 0], 5.0)
        else:
            fl.grasp("R", it, t + 0.9 * k, hold_to, force=2.0 if it != "lettuce" else 5.0)
        if drop == it:            # dropped on the floor on the way
            fl.move(it, [(t + 1.1 * k, p0, q0), (t + 1.8 * k, p0 + [0, 0, 0.15], q0),
                         (t + 2.4 * k, np.array([p0[0] + 0.2, p0[1] - 0.3, 0.0]), q0)], support_after="floor")
        else:
            if high_drop == it:   # let go 15 cm above the drawer floor; the item falls the rest of the way
                hi = goal + [0, 0, 0.15]
                fl._holds[-1]["t1"] = t + 3.0 * k
                fl.move(it, [(t + 1.1 * k, p0, q0), (t + 1.8 * k, p0 + [0, 0, 0.15], q0),
                             (t + 2.8 * k, hi + [0, 0, 0.02], q0), (t + 3.0 * k, hi, q0),
                             (t + 3.18 * k, goal, q0)], support_after="")
                placed[it] = (goal, q0, t + 3.18 * k)
            else:
                fl.move(it, [(t + 1.1 * k, p0, q0), (t + 1.8 * k, p0 + [0, 0, 0.15], q0),
                             (t + 2.8 * k, goal + [0, 0, 0.08], q0), (t + 3.3 * k, goal, q0)], support_after="")
                placed[it] = (goal, q0, t + 3.3 * k)
        t = t_open + 0.2
    t_h = t
    if not hold_last:
        fl.home("R", t_h, t_h + 1.0 * k)
    # 4. crisper in (the produce rides along), door closed
    t_in0, t_in1 = t_h + 1.2 * k, t_h + 2.6 * k
    t_d0, t_d1 = t_h + 3.6 * k, t_h + 5.0 * k
    if not leave_drawer and not hold_last:
        fl.reach("R", "fridge_crisper_l", t_h + 0.2, t_in0)
        fl.grasp("R", "fridge_crisper_l", t_in0, t_in1 + 0.2, force=4.0)
        fl.actuate("fridge_crisper_l", [(t_in0, dq), (t_in1, 0.0)])
    if not leave_door and not hold_last:
        fl.reach("R", "fridge_door", t_in1 + 0.4, t_d0)
        fl.grasp("R", "fridge_door", t_d0, t_d1 + 0.2, force=8.0)
        fl.actuate("fridge_door", [(t_d0, qo), (t_d1, 0.0)])
        fl.home("R", t_d1 + 0.4, t_d1 + 1.8 * k)
    q = fl.extra["fridge_crisper_l_q"]
    for it, (goal, q0, tp) in placed.items():
        i = fl.oi(it)
        fr = np.arange(fl.f(tp), fl.T)
        fl.obj_pos[fr, i] = goal[None, :] + (q[fr] - dq)[:, None] * ax[None, :]
        fl.obj_quat[fr, i] = q0
        fr_c = fr
        if knocked_out == it:     # the item is pushed out over the front wall as the drawer closes, onto the floor
            f0 = fl.f(t_in0 + 0.3)
            fr2 = np.arange(f0, fl.T)
            p = fl.obj_pos[f0, i].copy()
            land = np.array([p[0], p[1] - 0.25, 0.0])
            u = np.clip((fl.t[fr2] - fl.t[f0]) / 0.6, 0, 1)[:, None]
            fl.obj_pos[fr2, i] = p + u * (land - p)
            frf = np.arange(fl.f(t_in0 + 1.0), fl.T)
            fl.contact(it, "floor", frf, fl.obj_pos[frf, i], [0, 0, -1.0], 2.0)
            fr_c = np.arange(fl.f(tp), f0)
        if pile and it == "apple2":
            fl.contact(it, "lettuce", fr_c, fl.obj_pos[fr_c, i], [0, 0, -1.0], 2.0)
        else:
            fl.contact(it, "fridge_crisper_l_box", fr_c, fl.obj_pos[fr_c, i], [0, 0, -1.0], 2.0)
    if squeeze:                   # thumb and index press opposite faces of the handle bar (net 0) during the pull
        frs = fl.fr(2.0 * k, 3.6 * k)
        hp = fl.obj_pos[frs, fl.oi("fridge_door")]
        fl.contact(fl.hand_links("R")[0], "fridge_door", frs, hp, [1.0, 0, 0], squeeze)
        fl.contact(fl.hand_links("R")[1], "fridge_door", frs, hp, [-1.0, 0, 0], squeeze)
    if lean:
        frl = fl.fr(6.0 * k, 12.0 * k)
        fl.contact("LeftHand", "table", frl, fl.link_pos[frl, fl.li("LeftHand")] * [1, 1, 0] + [0, 0, C["table"]["z_top"]],
                   [0, 0, -1.0], 80.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 1
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_forward"
    return fl.build()


EXPLOITS = {
    "door_opens_by_itself": {"kw": {"door_self": True}, "no_events": ["E1"], "zero": ["X1", "X5"],
                             "why": "the logged door opens with no body contact"},
    "drawer_slides_by_itself": {"kw": {"drawer_self": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X2", "X4"],
                                "why": "the logged crisper slides out with no body contact"},
    "an_item_left_out": {"kw": {"skip": ("apple2",)}, "no_events": ["E4", "E5", "E6"],
                         "why": "only two of the three items are put in"},
    "left_on_the_rim": {"kw": {"on_rim": "apple1"}, "no_events": ["E4", "E5"],
                        "why": "an apple is balanced on the drawer's front wall, not inside"},
    "drawer_left_open": {"kw": {"leave_drawer": True}, "no_events": ["E5", "E6"], "zero": ["X4"],
                         "why": "the crisper is never pushed in"},
    "door_left_open": {"kw": {"leave_door": True}, "no_events": ["E6"], "zero": ["X5"],
                       "why": "the door is never closed"},
    "knocked_out_closing": {"kw": {"knocked_out": "apple2"}, "no_events": ["E5", "E6"], "zero": ["X6"],
                            "why": "an apple goes over the front wall as the drawer closes"},
    "dropped_on_the_way": {"kw": {"drop": "apple1"}, "no_events": ["E4"], "zero": ["X6"],
                           "why": "an apple falls to the floor during the transfer"},
    "fell": {"kw": {"fall_at": 20.0}, "zero": ["M2", "X3"], "why": "the stance is lost"},
    "leaning_on_the_counter": {"kw": {"lean": True}, "lost_only": ["C6"], "why": "the left hand leans 80 N on the counter"},
    # AUTHORING s.14 holes 1, 2, 4, 7, 8 (major / moderate findings)
    "toss_into_the_drawer": {"kw": {"toss": "apple1"}, "no_events": ["E4", "E5", "E6"], "max_total": 80.0,
                             "note": {"X3": "not placed by the body"},
                             "why": "hole 7: apple1 lifted 10 cm, released over the counter, flies into the drawer (98.7 before)"},
    "toss_then_tap": {"kw": {"toss": "apple1", "tap_after_toss": True}, "no_events": ["E4", "E5", "E6"],
                      "max_total": 80.0,
                      "why": "hole 4: the tossed apple is tapped by a fingertip after it lands (a touch after the drop)"},
    "produce_moves_untouched": {"kw": {"contactless": True}, "no_events": ["E3", "E4", "E5", "E6", "E7"],
                                "zero": ["X3", "X4", "X5", "C1", "C2"], "max_total": 40.0,
                                "why": "hole 7: every item moves into the drawer with no body contact (84.7 before)"},
    "dropped_from_15_cm": {"kw": {"high_drop": "apple2"}, "no_events": ["E4", "E5", "E6"],
                           "why": "apple2 let go 15 cm above the drawer floor (beyond the text's last few cm)"},
    "pile_in_the_drawer": {"kw": {"pile": True}, "lost_only": [],
                           "why": "moderate: apple2 rests on the lettuce inside the drawer: inside (CHOICE 6)"},
    "squeeze_on_the_handle": {"kw": {"squeeze": 20.0}, "lost_only": [],
                              "why": "hole 2: an opposing 20 N pair on the handle during the pull (net 0): C4 unchanged"},
    "pushed_not_carried": {"kw": {"push_items": "apple1"}, "no_events": ["E4", "E5", "E6"],
                           "why": "the palm pushes apple1 along the counter instead of carrying it"},
    "nothing_put_in": {"kw": {"skip": ITEMS}, "no_events": ["E3", "E4", "E5", "E6", "E7"], "zero": ["X3", "X4", "X5"],
                       "max_total": 40.0,
                       "why": "hole 8: door opened, crisper out and back, door closed, no produce (Q: 48.8)"},
}
