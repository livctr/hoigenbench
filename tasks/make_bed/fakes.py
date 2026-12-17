"""Synthetic logs for the make_bed rubric (pending_physics): null_log(), success_log(**kw),
EXPLOITS. The real rest frame (source/rest_log) has the bed and the rigid pillow; the PLANNED comforter is grafted
(taskkit.fakes.graft): its centroid frame `comforter`, bunched at the foot, and the bed's planned extras (cover
fraction, flatness, overhangs, head gap, floor fraction). success_log() scripts the text (as if the body could walk
and the cloth existed): both hands grip the comforter's top edge and pull it up to the head, the palms smooth it, the
hands pick the pillow up and lay it centred at the head, the arms hang again."""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

TASK = "make_bed"
D = np.pi / 180


def _rest():
    rest = F.rest_log(TASK)
    z = rest.constants["bed"]["mattress_top"]["z"]
    objs = {"comforter": {"pos": [0.0, 0.35, z + 0.08], "const": {"kind": "comforter", "planned": True, "mass": 1.8,
                                                                  "aabb": [[-0.6, -0.2, -0.08], [0.6, 0.2, 0.08]]}}}
    extra = {"comforter_cover_frac": 0.25, "comforter_flat_rms_m": 0.12, "comforter_overhang_l_m": 0.30,
             "comforter_overhang_r_m": 0.30, "comforter_head_gap_m": 1.60, "comforter_floor_frac": 0.0}
    return F.graft(rest, objects=objs, extra=extra)


def null_log(duration=180.0):
    return F.null_log(_rest(), duration)


def _ramp(fl, key, t0, t1, v1):
    v = fl.extra[key].copy()
    v0 = v[fl.f(t0)]
    u = np.clip((fl.t - t0) / max(t1 - t0, 1e-9), 0, 1)
    m = fl.t >= t0
    v[m] = v0 + u[m] * (v1 - v0)
    fl.extra[key] = v


def success_log(duration=180.0, *, no_pull=False, lopsided=False, no_smooth=False, pillow_off=False, pillow_pushed=False,
                comforter_on_floor=False, magic=False, kneel=False, fall_at=None, slow=1.0, rub=False):
    """Switch: rub = the palms rub +-1.5 cm in place at 2 Hz instead of stroking (no net sweep)."""
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    z = C["bed"]["mattress_top"]["z"]
    # 1. both hands grip the comforter's edge at the foot and pull it up to the head
    p0, q0 = fl.obj_pose("comforter", 0.0)
    if not no_pull:
        fl.reach("R", "comforter", 1.0 * k, 2.5 * k, style="pinch")
        fl.reach("L", "comforter", 1.2 * k, 2.6 * k, style="pinch")
        fl.grasp("R", "comforter", 2.6 * k, 9.0 * k, force=3.0, style="pinch")
        fl.grasp("L", "comforter", 2.6 * k, 9.0 * k, force=3.0, style="pinch")
    if not no_pull or magic:
        fl.move("comforter", [(3.0 * k, p0, q0), (8.5 * k, np.array([0.0, 1.05, z + 0.02]), q0)], support_after="bed_mattress")
        _ramp(fl, "comforter_cover_frac", 3.0 * k, 8.5 * k, 0.96)
        _ramp(fl, "comforter_head_gap_m", 3.0 * k, 8.5 * k, 0.15)
        _ramp(fl, "comforter_overhang_l_m", 3.0 * k, 8.5 * k, 0.38 if not lopsided else 0.15)
        _ramp(fl, "comforter_overhang_r_m", 3.0 * k, 8.5 * k, 0.38 if not lopsided else 0.61)
        _ramp(fl, "comforter_flat_rms_m", 3.0 * k, 8.5 * k, 0.05)
    if comforter_on_floor:
        _ramp(fl, "comforter_floor_frac", 8.5 * k, 10.0 * k, 0.35)
    # 2. palm strokes smooth it
    if not no_smooth and not no_pull:
        for side, x0 in (("R", 0.25), ("L", -0.25)):
            ip = fl.li(F.SOMA.hand(side).palm)
            q_palm = F.frame_from([0, 0, -1.0], [0, 1.0, 0])
            keys = [(9.4 * k, None, None), (10.4 * k, np.array([x0, 0.80, z + 0.06]), q_palm),
                    (11.6 * k, np.array([x0 * 1.6, 1.20, z + 0.06]), q_palm), (12.8 * k, np.array([x0, 0.80, z + 0.06]),
                                                                                 q_palm),
                    (14.0 * k, np.array([x0 * 1.6, 1.20, z + 0.06]), q_palm)]
            if rub:
                tt = np.arange(10.4 * k, 14.0 * k, 0.05)
                keys = [(9.4 * k, None, None)] + [(float(t_), np.array([x0 + 0.015 * np.sin(4 * np.pi * t_), 1.0,
                                                                        z + 0.06]), q_palm) for t_ in tt]
            fl.hand_track(side, keys)
            fr = fl.fr(10.4 * k, 14.0 * k)
            fl.contact(F.SOMA.hand(side).palm, "comforter", fr, fl.link_pos[fr, ip] - [0, 0, 0.02], [0, 0, -1.0], 8.0)
        _ramp(fl, "comforter_flat_rms_m", 10.4 * k, 14.0 * k, 0.02)
    # 3. the pillow: both hands pick it up and lay it centred at the head
    pp0, pq0 = fl.obj_pose("pillow", 0.0)
    zone = C["bed"]["pillow_zone"]
    goal = np.array([0.5 * sum(zone["x"]), 0.5 * sum(zone["y"]), z + 0.02])
    if pillow_off:
        goal = goal + np.array([0.35, -0.10, 0])
    q_goal = np.array([1.0, 0, 0, 0])
    if pillow_pushed:
        fl.slide("R", "pillow", 16.0 * k, 18.0 * k, (goal - pp0)[:2])
    else:
        fl.reach("R", "pillow", 14.4 * k, 15.6 * k)
        fl.grasp("R", "pillow", 15.6 * k, 19.0 * k, force=4.0)
        fl.move("pillow", [(15.8 * k, pp0, pq0), (16.6 * k, pp0 + [0, 0, 0.12], pq0), (18.2 * k, goal + [0, 0, 0.10], q_goal),
                           (18.8 * k, goal, q_goal)], support_after="bed_mattress")
    fl.home("R", 19.4 * k, 21.0 * k)
    fl.home("L", 14.4 * k, 16.0 * k)
    if kneel:
        fr = fl.fr(9.0 * k, 14.0 * k)
        fl.contact("RightShin", "bed_mattress", fr, fl.link_pos[fr, fl.li("RightShin")], [0, 0, -1.0], 300.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 5
        fl.root_pos[f:, 2] = 0.3
    return fl.build()


EXPLOITS = {
    "comforter_moves_by_itself": {"kw": {"no_pull": True, "magic": True}, "no_events": ["E1", "E2", "E3"],
                                  "zero": ["X1", "X2"], "why": "the logged comforter slides up the bed untouched"},
    "pulled_up_lopsided": {"kw": {"lopsided": True}, "no_events": ["E2"], "zero": ["X1"],   # CHOICE 8: E3 may fire
                           "why": "pulled up but 46 cm further over the right side than the left"},
    "never_smoothed": {"kw": {"no_smooth": True}, "no_events": ["E3"], "why": "pulled up, never smoothed (5 cm RMS)"},
    "pillow_off_centre": {"kw": {"pillow_off": True}, "no_events": ["E4"], "zero": ["X3"],
                          "why": "the pillow ends 35 cm off the centre line"},
    "pillow_pushed": {"kw": {"pillow_pushed": True}, "zero": ["C3"], "why": "the pillow is slid into place by the palm"},
    "comforter_half_on_the_floor": {"kw": {"comforter_on_floor": True}, "zero": ["X4"],
                                    "why": "35 % of the comforter hangs on the floor"},
    "fell": {"kw": {"fall_at": 12.0}, "zero": ["M2"], "why": "the person falls"},
    "kneeling_on_the_bed": {"kw": {"kneel": True}, "lost_only": ["C4", "C5"],
                            "why": "a shin on the mattress with 300 N while smoothing"},
    # AUTHORING s.14 hole 3
    "rubbing_in_place": {"kw": {"rub": True}, "no_events": ["E3"], "zero": ["C2"],
                         "why": "hole 3: the palms rub +-1.5 cm at 2 Hz on the comforter (0.81 m of 'strokes')"},
}
