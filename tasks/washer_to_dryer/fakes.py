"""Synthetic logs for the washer_to_dryer rubric (rewired to task v3, 2026-11-22):
null_log(), success_log(**kw), EXPLOITS. Task v3 BUILDS the four garments (cl8_heap_cloth `garment_0..3`), so
the real rest frame (source/rest_log) already carries them: offline-settled heaps in the washer drum, each logging its
vertices (extra/garment_<k>_verts), a corner frame `garment_<k>` (+ `garment_<k>_c00..c11`) and its resting contact with
`laundry`. Nothing is grafted. The script moves each garment's frame (taskkit.fakes.FakeLog.move); its vertices (and
corner frames) follow that frame rigidly (a bunch carried as one: geometry only, no cloth dynamics). success_log()
scripts the text: the left hand opens the washer, the right hand the dryer; the right hand takes the garments one at a
time out of the washer and puts them into the dryer (each heap lands where it lay in the washer, shifted by the
drum-to-drum offset); it pushes the dryer door shut until it latches; the washer door stays open."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from hoigenbench.taskkit import fakes as F

TASK = "washer_to_dryer"
D = np.pi / 180


@lru_cache(maxsize=1)
def _rest():
    return F.rest_log(TASK)


def _carry_verts(fl, names):
    """Each garment's vertices and corner frames follow its scripted frame `garment_<k>` rigidly."""
    for g in names:
        i = fl.oi(g)
        d = fl.obj_pos[:, i] - fl.obj_pos[0, i]
        V0 = np.asarray(fl.extra[f"{g}_verts"][0], float).reshape(-1, 3)
        fl.set_extra(f"{g}_verts", V0[None] + d[:, None])
        for o in fl.objects:
            if o.startswith(f"{g}_c"):
                j = fl.oi(o)
                fl.obj_pos[:, j] = fl.obj_pos[0, j] + d


def null_log(duration=90.0):
    return F.null_log(_rest(), duration)


def success_log(duration=90.0, *, door_self=False, skip=(), on_floor=None, push=None, leave_dryer=False,
                close_washer=False, fall_at=None, lean=False, slow=1.0, q_open_deg=58.0, hang_out=None):
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    L = C["laundry"]
    dlo = np.asarray(L["units"]["dryer"]["drum_world"]["lo"])
    dhi = np.asarray(L["units"]["dryer"]["drum_world"]["hi"])
    wlo = np.asarray(L["units"]["washer"]["drum_world"]["lo"])
    whi = np.asarray(L["units"]["washer"]["drum_world"]["hi"])
    shift = 0.5 * (dlo + dhi) - 0.5 * (wlo + whi)          # washer drum -> dryer drum (the heap keeps its place)
    # 1. doors open
    fl.reach("L", "laundry_washer_door", 1.0 * k, 2.0 * k)
    fl.grasp("L", "laundry_washer_door", 2.0 * k, 3.4 * k, force=4.0)
    # doors to 58 deg (task v2: the reachable rig, door rig dd2 / load_washer's d2; was 100)
    fl.actuate("laundry_washer_door", [(2.2 * k, 0.0), (3.2 * k, q_open_deg * D)])
    fl.home("L", 3.6 * k, 4.6 * k)
    if not door_self:
        fl.reach("R", "laundry_dryer_door", 2.0 * k, 3.0 * k)
        fl.grasp("R", "laundry_dryer_door", 3.0 * k, 4.4 * k, force=4.0)
    fl.actuate("laundry_dryer_door", [(3.2 * k, 0.0), (4.2 * k, q_open_deg * D)])
    # 2. garments, one by one
    t = 5.0 * k
    landed = {}
    for g in L["garments"]["names"]:
        if g in skip:
            continue
        p0, q0 = fl.obj_pose(g, t)
        goal = p0 + shift
        if on_floor == g:
            goal = np.array([0.0, -0.30, 0.03])
        if push == g:            # the forearm sweeps it out of the drum, no fingers (it falls into the dryer anyway)
            fl.touch("RightForeArm", g, t, t + 1.0, [0, 0, 0], [0, 1.0, 0], 4.0)
        else:
            fl.reach("R", g, t, t + 1.0 * k)
            fl.grasp("R", g, t + 1.0 * k, t + 3.0 * k, force=3.0)
        fl.move(g, [(t + 1.2 * k, p0, q0), (t + 2.0 * k, p0 + [0, -0.35, 0.10], q0), (t + 2.9 * k, goal, q0)],
                support_after="floor" if on_floor == g else "laundry")
        landed[g] = fl.f(t + 2.9 * k)
        t += 3.4 * k
    fl.home("R", t, t + 1.0 * k)
    # 3. dryer door shut
    if not leave_dryer:
        fl.reach("R", "laundry_dryer_door", t + 1.0 * k, t + 2.0 * k)
        fl.grasp("R", "laundry_dryer_door", t + 2.0 * k, t + 3.2 * k, force=4.0)
        fl.actuate("laundry_dryer_door", [(t + 2.2 * k, q_open_deg * D), (t + 3.0 * k, 0.0)])
        fl.home("R", t + 3.4 * k, t + 4.6 * k)
    if close_washer:
        fl.reach("L", "laundry_washer_door", t + 1.0 * k, t + 2.0 * k)
        fl.grasp("L", "laundry_washer_door", t + 2.0 * k, t + 3.2 * k, force=4.0)
        fl.actuate("laundry_washer_door", [(t + 2.2 * k, q_open_deg * D), (t + 3.0 * k, 0.0)])
        fl.home("L", t + 3.4 * k, t + 4.6 * k)
    if lean:
        fr = fl.fr(6.0 * k, 12.0 * k)
        fl.contact("LeftHand", "laundry", fr, fl.link_pos[fr, fl.li("LeftHand")], [0, 0, -1.0], 120.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 1
        fl.extra["stance_margin"][f:] = -0.02
    _carry_verts(fl, L["garments"]["names"])
    if hang_out is not None:     # the front 20 % of that garment's vertices left hanging over the dryer's door lip
        V = fl.extra[f"{hang_out}_verts"]
        f0 = landed[hang_out]
        front = np.argsort(V[f0, :, 1])[:int(np.ceil(0.2 * V.shape[1]))]
        V[f0:, front, 1] = dlo[1] - 0.06
    return fl.build()


EXPLOITS = {
    "dryer_door_opens_by_itself": {"kw": {"door_self": True}, "no_events": ["E2"], "zero": ["X2"],
                                   "why": "the logged dryer door opens untouched"},
    "a_garment_left_in_the_washer": {"kw": {"skip": ("garment_3",)}, "no_events": ["E4", "E5"], "zero": ["X3"],
                                     "why": "one garment stays in the washer"},
    "dropped_on_the_floor": {"kw": {"on_floor": "garment_1"}, "no_events": ["E4"], "zero": ["X5"],
                             "why": "a garment ends on the floor"},
    "swept_by_the_forearm": {"kw": {"push": "garment_0"}, "no_events": ["E4"],
                             "why": "a garment is pushed out of the washer by the forearm, never taken by the hand"},
    "dryer_left_open": {"kw": {"leave_dryer": True}, "no_events": ["E5"], "zero": ["X2"],
                        "why": "the dryer door is never closed"},
    # CHOICE WD-3 (s.14 hole 8): both doors worked, nothing moved: X2 and C5 need E3 (was 40.7)
    "doors_only_nothing_moved": {"kw": {"skip": ("garment_0", "garment_1", "garment_2", "garment_3")},
                                 "no_events": ["E3", "E4", "E5"], "zero": ["X2", "C5", "X3"],
                                 "why": "both doors opened and the dryer shut, no garment moved"},
    "doors_half_open": {"kw": {"q_open_deg": 45.0}, "no_events": ["E1", "E2"], "zero": ["X2"],
                        "why": "task v2: both doors opened to 45 deg only (< 55), the garments moved past them"},
    "hanging_out_of_the_dryer": {"kw": {"hang_out": "garment_2"}, "no_events": ["E4", "E5"],
                                 "why": "v3 wiring: 20 % of a garment's vertices left over the dryer's door lip "
                                        "(CHOICE 2: >= 90 % inside), its centroid inside"},
    "washer_closed": {"kw": {"close_washer": True}, "lost_only": ["X4"], "why": "the washer door is latched, not left ajar"},
    "fell": {"kw": {"fall_at": 10.0}, "zero": ["M2", "X1"], "why": "the stance is lost"},
    "leaning_on_the_machine": {"kw": {"lean": True}, "lost_only": ["C5"],
                               "why": "the left hand leans 120 N on the washer's top"},
}
