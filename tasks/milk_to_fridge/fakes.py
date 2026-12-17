"""Synthetic logs for the milk_to_fridge rubric: null_log(), success_log(**kw), EXPLOITS.

Built with hoigenbench.taskkit.fakes on the task's real rest frame (tasks/milk_to_fridge/source/rest_log, written by
`hgb taskcheck milk_to_fridge --write-rest`): entity names, constants and resting contacts are the real ones.
success_log() scripts the text: the right hand opens the door by its handle to 40 deg, takes the carton out of the
tote, lowers it upright into the lowest door bin, lets go, pushes the door closed (the carton rides in the bin) and
the arm hangs again. Keyword arguments make the targeted failures and fakes (EXPLOITS)."""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

TASK = "milk_to_fridge"
D = np.pi / 180


def _rest():
    return F.rest_log(TASK)


def null_log(duration=40.0):
    return F.null_log(_rest(), duration)


def _door_rot(dc, q):
    return S.qaxis(np.asarray(dc["joint"]["axis_world"], float), np.asarray(q, float))


def _bin_world(dc, k, q, dz=0.0):
    """World position of door bin k's floor centre (+ dz) at door angle q (rad)."""
    b = dc["bins"][k]
    loc = np.array([b["centre"][0], b["centre"][1], b["floor_z"] + dz])
    R = _door_rot(dc, q)
    mq = np.asarray(dc["mount"]["quat"], float)
    return np.asarray(dc["joint"]["pivot_world"], float) + S.qrot(R, S.qrot(mq, loc))


def success_log(duration=40.0, *, open_deg=40.0, door_self=False, drag_tote=False, carried_past=False,
                shelf_inside=False, tipped=False, hold_to_end=False, leave_open=False, falls_out=False, fall_at=None,
                lean_counter=False, crush=False, slow=1.0, no_return=False, toss=False, untouched=False,
                no_milk=False, squeeze=0.0, palms=False, perched=False,
                lean_deg=0.0):
    """Switches: toss = the carton let go 10 cm above the tote's rim and flying into the bin; untouched = the
    carton moves out of the tote into the bin with no body contact; no_milk = the door opened and closed, the carton
    never moved; squeeze = an extra opposing pair of records (N each) on the handle while the door is pulled (no net
    force); palms = the carton carried between the palm and the finger pads with no thumb opposition (rule 5).
    Task v5: perched = the carton is set on the bin's LIP (base at the lip's top, 80 mm above the bin's
    floor, base centre still inside the bin's box, leaning 11 deg) and let go there (an earlier run's end state); lean_deg =
    the carton stands on the bin's floor leaning lean_deg on the door (its low edge on the floor)."""
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    dc = C["objects"]["fridge_door"]
    k = float(slow)
    qo = open_deg * D
    # ---- 1. open the door by its handle (or the door opens by itself)
    if not door_self:
        fl.reach("R", "fridge_door", 1.0 * k, 2.0 * k)
        fl.grasp("R", "fridge_door", 2.0 * k, 3.6 * k, force=8.0)
    fl.actuate("fridge_door", [(2.2 * k, 0.0), (3.4 * k, qo)])
    # ---- 2. the carton: reach, grasp, out of the tote, into bin 0, let go
    p0, q0 = fl.obj_pose("milk", 0.0)
    t_g, t_rel = 4.7 * k, 8.2 * k
    if no_milk:
        _close(fl, dc, qo, k, None)
        return _finish(fl, fall_at)
    if not untouched:
        fl.reach("R", "milk", 3.7 * k, t_g)
    if drag_tote:     # the tote (with the carton) is slid along the counter instead
        fl.slide("R", "tote", t_g, t_g + 1.0, (0.10, -0.05))
        fl.move("milk", [(t_g, p0, q0), (t_g + 1.0, p0 + [0.10, -0.05, 0], q0)], slide=True)
        fl.home("R", t_g + 1.4, t_g + 2.6)
        _close(fl, dc, qo, k, None)
        return _finish(fl, fall_at)
    if toss:
        t_rel = 6.0 * k
    if not untouched:
        lay = fl.layout("R", "milk", t=t_g)
        if palms:     # palm + finger pads, no thumb: not a grasp by grasped_by (thumb opposition), still a carry
            lay = dict(lay, contacts={l: v for l, v in lay["contacts"].items() if "Thumb" not in l})
        fl.grasp("R", "milk", t_g, (duration + 1.0) if hold_to_end else t_rel, lay=lay,
                 force=25.0 if not crush else 160.0)
    up = p0 + np.array([0, 0, 0.25])
    goal = _bin_world(dc, 0, qo)
    above = goal + np.array([0, 0, 0.10])
    qg = q0 if not tipped else S.qmul(S.qaxis([1.0, 0, 0], 40 * D), q0)
    if lean_deg:
        half = 0.5 * float(C["objects"]["milk"]["dims"]["size"][1])
        goal = goal + np.array([0, 0, half * np.sin(abs(lean_deg) * D)])
        above = goal + np.array([0, 0, 0.10])
        qg = S.qmul(S.qaxis([1.0, 0, 0], lean_deg * D), q0)
    if perched:
        b = dc["bins"][0]
        loc = np.array([b["centre"][0], b["centre"][1] + b["half"][1] - 0.003, b["lip_top_z"]])
        goal = np.asarray(dc["joint"]["pivot_world"], float) + S.qrot(
            _door_rot(dc, qo), S.qrot(np.asarray(dc["mount"]["quat"], float), loc))
        above = goal + np.array([0, 0, 0.10])
        qg = S.qmul(S.qaxis([1.0, 0, 0], 11 * D), q0)
    if carried_past:      # passes over the bin, set down back on the counter beside the tote
        end = p0 + np.array([-0.20, -0.05, -0.0])
        fl.move("milk", [(5.0 * k, p0, q0), (5.8 * k, up, q0), (6.6 * k, above, q0), (7.9 * k, end, q0)],
                support_after="table")
        in_bin = False
    elif shelf_inside:    # put on the cabinet's glass shelf instead of the door
        sh = C["refrigerator"]["shelves"][0]
        cx = 0.5 * sum(C["refrigerator"]["compartment"]["x"])
        end = np.array([cx - 0.15, sh["y_range"][0] + 0.05, sh["z"] + 0.003])
        fl.move("milk", [(5.0 * k, p0, q0), (5.8 * k, up, q0), (7.0 * k, end + [0, 0, 0.08], q0), (7.9 * k, end, q0)],
                support_after="fridge")
        in_bin = False
    elif toss:            # let go at 6.0 s just above the rim, flies into the bin
        fl.move("milk", [(5.0 * k, p0, q0), (5.8 * k, up, q0), (6.0 * k, up + [0, 0, 0.02], q0), (7.9 * k, goal, qg)],
                support_after="")
        in_bin = True
    else:
        fl.move("milk", [(5.0 * k, p0, q0), (5.8 * k, up, q0), (7.0 * k, above, q0), (7.9 * k, goal, qg)],
                support_after="")
        in_bin = True
    if not hold_to_end and not no_return:
        fl.home("R", t_rel + 0.2, t_rel + 1.4 * k)
    # ---- 3. close the door (the carton rides in its bin)
    _close(fl, dc, qo, k, ("milk", goal, qg, 7.9 * k) if in_bin else None, leave_open=leave_open, falls_out=falls_out,
           no_return=no_return or hold_to_end)
    if squeeze:
        frs = fl.fr(2.0 * k, 3.6 * k)
        hp = fl.obj_pos[frs, fl.oi("fridge_door")]
        fl.contact(fl.hand_links("R")[0], "fridge_door", frs, hp, [1.0, 0, 0], squeeze)
        fl.contact(fl.hand_links("R")[1], "fridge_door", frs, hp, [-1.0, 0, 0], squeeze)
    if lean_counter:
        frl = fl.fr(5.0 * k, 9.0 * k)
        fl.contact("LeftHand", "table", frl, fl.link_pos[frl, fl.li("LeftHand")] * [1, 1, 0] +
                   [0, 0, C["table"]["z_top"]], [0, 0, -1.0], 80.0)
    return _finish(fl, fall_at)


def _close(fl, dc, qo, k, carried, leave_open=False, falls_out=False, no_return=False):
    t0, t1 = 10.0 * k, 12.4 * k
    if not leave_open:
        fl.reach("R", "fridge_door", 9.6 * k, 10.6 * k)
        fl.grasp("R", "fridge_door", 10.6 * k, 12.6 * k, force=8.0)
        fl.actuate("fridge_door", [(t0, qo), (10.9 * k, qo), (t1, 0.0)])
        if not no_return:
            fl.home("R", 12.8 * k, 14.2 * k)
    if carried is None:
        return
    name, goal, qg, t_in = carried
    i = fl.oi(name)
    q = fl.extra["fridge_door_q"]
    fr = np.arange(fl.f(t_in), fl.T)
    R0 = _door_rot(dc, qo)
    pv = np.asarray(dc["joint"]["pivot_world"], float)
    loc_p = S.qinvrot(R0, goal - pv)
    loc_q = S.qmul(S.qconj(R0), qg)
    R = _door_rot(dc, q[fr])
    fl.obj_pos[fr, i] = pv + S.qrot(R, np.broadcast_to(loc_p, (len(fr), 3)))
    fl.obj_quat[fr, i] = S.qmul(R, np.broadcast_to(loc_q, (len(fr), 4)))
    if falls_out:         # the carton slides out of the bin as the door swings shut and drops to the floor
        f0 = fl.f(11.5 * k)
        p = fl.obj_pos[f0, i].copy()
        fr2 = np.arange(f0, fl.T)
        land = p.copy()
        land[2] = 0.0
        u = np.clip((fl.t[fr2] - fl.t[f0]) / 0.5, 0, 1)[:, None]
        fl.obj_pos[fr2, i] = p + u * (land - p)
        frf = np.arange(fl.f(12.0 * k), fl.T)
        fl.contact(name, "floor", frf, fl.obj_pos[frf, i] * [1, 1, 0], [0, 0, -1.0], 19.5)
        fr = np.arange(fl.f(t_in), f0)
    # the carton resting on the bin floor (contact with the door leaf)
    fl.contact(name, "fridge_door_leaf", fr, fl.obj_pos[fr, i], [0, 0, -1.0], 19.5)


def _finish(fl, fall_at):
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 2
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_back"
    return fl.build()


EXPLOITS = {
    "door_opens_by_itself": {"kw": {"door_self": True}, "no_events": ["E1"], "zero": ["X4", "C3", "C4"],
                             "why": "the logged door opens with no body contact (a gasket that did not hold)"},
    "tote_dragged": {"kw": {"drag_tote": True}, "no_events": ["E3", "E4", "E5"], "zero": ["X1", "X2", "X3"],
                     "why": "the tote is slid along the counter with the carton inside"},
    "carried_past_the_bin": {"kw": {"carried_past": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X2", "X3"],
                             "why": "the carton passes over the bin and is set back on the counter"},
    "on_the_inner_shelf": {"kw": {"shelf_inside": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X2", "X3"],
                           "why": "the carton goes on the cabinet's glass shelf, not on a door shelf"},
    "tipped_in_the_bin": {"kw": {"tipped": True}, "no_events": ["E4", "E5"], "zero": ["X2", "X3"],
                          "why": "the carton lies tilted 40 deg in the bin"},
    "perched_on_the_bin_lip": {"kw": {"perched": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X2", "X3"],
                               "why": "the carton is left on the bin's lip (base 80 mm above the bin's floor, inside "
                                      "the bin's box, leaning 11 deg on the door): not standing on the shelf"},
    "never_let_go": {"kw": {"hold_to_end": True}, "no_events": ["E5", "E6"], "zero": ["X2", "X3"],
                     "why": "the hand keeps holding the carton"},
    "door_left_open": {"kw": {"leave_open": True}, "no_events": ["E6"], "zero": ["X4"],
                       "why": "the door is never closed"},
    "falls_out_when_closing": {"kw": {"falls_out": True}, "no_events": ["E6"], "zero": ["X3"],
                               "why": "the carton drops out of the bin as the door swings shut"},
    "fell": {"kw": {"fall_at": 9.0}, "zero": ["M2", "X3"], "why": "the stance is lost"},
    "leaning_on_the_counter": {"kw": {"lean_counter": True}, "lost_only": ["C6"],
                               "why": "the left hand leans 80 N on the counter top"},
    "crushing_grip": {"kw": {"crush": True}, "lost_only": ["C2"], "why": "the carton is held at ~8x the needed force"},
    # AUTHORING s.14 holes 2, 5, 7, 8
    "squeeze_on_the_handle": {"kw": {"squeeze": 20.0}, "lost_only": [],
                              "why": "hole 2: an opposing 20 N pair on the handle during the pull (net 0): C4 unchanged"},
    "tossed_into_the_bin": {"kw": {"toss": True}, "no_events": ["E5", "E6"], "zero": ["X2", "X3", "X4"],
                            "why": "hole 7: the carton let go above the tote and flying into the door bin"},
    "carton_moves_untouched": {"kw": {"untouched": True}, "no_events": ["E2", "E3", "E4", "E5", "E6"],
                               "zero": ["X1", "X2", "X3", "X4"], "max_total": 25.0,
                               "why": "hole 7: the carton moves into the bin with no body contact (was 35.5)"},
    "door_only_no_milk": {"kw": {"no_milk": True}, "no_events": ["E3", "E4", "E5", "E6"], "zero": ["X3", "X4"],
                          "max_total": 25.0, "why": "hole 8: the door opened and closed, the carton never moved (was 23.5)"},
    "carried_without_thumb": {"kw": {"palms": True}, "events": ["E3", "E4", "E5", "E6"], "min_total": 80.0,
                              "lost_includes": ["C1"],
                              "why": "rule 5: carried between palm and fingers, no thumb opposition: outcomes kept, C1 lost"},
}
