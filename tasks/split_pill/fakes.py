"""Synthetic split_pill logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py): SOMA
link names, min-jerk keyframe tracks, injected contact records, and the scene constants from the real builders
(hoigenbench/sim/objects/a5_pill.py).

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # open the lid, pinch the pill, set it in the V-slot, close and press, split, home
    log = success_log(offset_x=0.006)  # exploits / targeted failures: see the keyword arguments and EXPLOITS
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S
from hoigenbench.sim.objects import a5_pill as A
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

CUT_XY = (-0.03, 0.22)
PILL_XY = (0.10, 0.20)
OBJECTS = ["cutter", "pill"]
ENTS = ["cutter_lid", "pill_b"]
OPEN_Q = math.radians(100.0)
TOUCH_Q = math.radians(8.0)


def constants() -> dict:
    C = seated_constants("split_pill")
    ctx = BuildContext(table_top_z=Z_T)
    C["objects"].update(A.build_pill_cutter_hinged("cutter", {}, ctx).constants)
    C["objects"].update(A.build_scored_tablet("pill", {}, ctx).constants)
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)
        self.ENT = self.ENT + ENTS


def _qz(a):
    return np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])


def _static(sy):
    sy.set_obj("cutter", [CUT_XY[0], CUT_XY[1], Z_T], I4)
    sy.set_obj("pill", [PILL_XY[0], PILL_XY[1], Z_T], I4)


def _extras(sy, lid, x, broken):
    sy.extra["cutter_lid_q"] = lid
    sy.extra["pill_score_x"] = x
    sy.extra["pill_score_xp"] = np.where(broken, x, 0.0)
    sy.extra["pill_score_broken"] = broken.astype(float)
    sy.extra["pill_score_tau"] = np.zeros(sy.T)


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    _static(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    sy.on_table("cutter", allf, sy.obj("cutter")[0], 0.25)
    sy.on_table("pill", allf, sy.obj("pill")[0], 0.002)
    _extras(sy, np.zeros(sy.T), np.zeros(sy.T), np.zeros(sy.T, bool))
    return sy.build()


def success_log(*, side: str = "R", slow: float = 1.0, push: bool = False, offset_x: float = 0.0, pill_yaw_deg=0.0,
                flip: bool = False, close_lid: bool = True, split: bool = True, finger_crush: bool = False,
                press_N: float = 28.0, hand_opens: bool = True, no_return: bool = False, lid_pinch_N: float = 0.0,
                duration_s: float | None = None, press_after: float = 0.0) -> Log:
    """side: the hand that pinches the pill ("L": the left does it). push: the palm slides the pill instead of a
    pinch. offset_x: the pill set down this far from the blade line (along the cutter's x). pill_yaw_deg: the score
    turned from the blade's line. flip: score down. close_lid False: the lid is never closed, the score flag rises
    anyway (a faked mechanism). split False: closed and pressed, never splits. finger_crush: the thumb presses the
    tablet as it splits. press_N: hand force on the lid. hand_opens False: the lid opens with no hand on it."""
    k = slow
    sy = Synth(max(18.0 * k + 3.0, duration_s or 0.0), constants())
    _static(sy)
    C, t = sy.C, sy.t
    Cu, P = C["objects"]["cutter"], C["objects"]["pill"]
    cpos = np.array([CUT_XY[0], CUT_XY[1], Z_T])
    slot_w = cpos + np.asarray(Cu["slot"]["centre_local"]) + [offset_x, 0.0, 0.0]
    p0 = np.array([PILL_XY[0], PILL_XY[1], Z_T])
    q_end = _qz(math.radians(pill_yaw_deg))
    if flip:
        q_end = S.qmul(q_end, np.array([0.0, 1.0, 0.0, 0.0]))
        slot_w = slot_w + [0, 0, float(P["height"])]
    up = p0 + [0.0, 0.0, 0.04]
    above = slot_w + [0.0, 0.0, 0.03]
    if push:
        keys = [(5.0 * k, p0, I4), (8.0 * k, np.array([0.03, 0.21, Z_T]), I4)]
    else:
        keys = [(5.2 * k, p0, I4), (6.0 * k, up, I4), (8.0 * k, above, q_end), (8.8 * k, slot_w, q_end)]
    pp, pq = track(t, keys)
    sy.set_obj("pill", pp, pq)
    # ---- lid angle and the score joint
    lid = np.zeros(sy.T)
    o0, o1 = 2.5 * k, 3.5 * k
    lid = np.where((t >= o0) & (t < o1), OPEN_Q * (t - o0) / (o1 - o0), lid)
    lid = np.where(t >= o1, OPEN_Q, lid)
    c0, c1, s1 = 10.5 * k, 11.5 * k, 12.3 * k
    if close_lid:
        lid = np.where((t >= c0) & (t < c1), OPEN_Q + (TOUCH_Q - OPEN_Q) * (t - c0) / (c1 - c0), lid)
        lid = np.where((t >= c1) & (t < s1), TOUCH_Q, lid)
        lid = np.where(t >= s1, np.where(split, TOUCH_Q * np.clip(1 - (t - s1) / (0.3 * k), 0, 1), TOUCH_Q), lid)
    broken = (t >= s1) & (split or not close_lid)
    x = np.where(broken, 0.6 * np.clip((t - s1) / (0.3 * k), 0, 1), 0.0)
    _extras(sy, lid, x, broken)
    # ---- hands
    hs = side
    Sd = "Right" if hs == "R" else "Left"
    rq = frame_q([0, 1, 0], [-1, 0, 0])
    rest = sy.HAND_REST[hs]
    press_w = cpos + np.asarray(Cu["lid"]["press_local_closed"]) + [0, 0, 0.01]
    lid_open_w = cpos + np.array([Cu["lid"]["hinge_local"][0], 0, 0.09])
    pill_grip = lambda f: pp[f] + [0.0, -0.02, 0.03]                          # noqa: E731
    hk = [(1.0 * k, rest, rq), (2.5 * k, press_w, rq), (3.5 * k, lid_open_w, rq), (5.0 * k, pill_grip(int(5.0 * k * sy.hz)), rq)]
    hp, _ = track(t, hk)
    carry = (t >= 5.0 * k) & (t < 9.0 * k)
    hp = np.where(carry[:, None], pp + [0.0, -0.02, 0.03], hp)
    after, _ = track(t, [(9.0 * k, pp[int(9.0 * k * sy.hz) - 1] + [0, -0.02, 0.03], rq), (10.5 * k, lid_open_w, rq),
                         (11.5 * k, press_w + [0, 0, 0.02], rq), (12.6 * k, press_w, rq), (12.8 * k, press_w, rq),
                         (14.5 * k, rest if not no_return else press_w, rq)])
    hp = np.where((t >= 9.0 * k)[:, None], after, hp)
    hp = np.where((t < 1.0 * k)[:, None], rest, hp)
    if no_return:
        hp = np.where((t >= 12.8 * k)[:, None], press_w, hp)
    sy.set_hand(hs, hp, np.tile(rq, (sy.T, 1)))
    rest_m = {"R": np.ones(sy.T, bool), "L": np.ones(sy.T, bool)}
    rest_m[hs] = (t < 1.0 * k) | ((t >= 14.5 * k) & (not no_return))
    sy.body_rest_contacts(rest_m)
    allf = np.arange(sy.T)
    fr = lambda a, b: sy.fr(a * k, b * k)                                     # noqa: E731
    sy.on_table("cutter", allf, sy.obj("cutter")[0], 0.25)
    # pill support: the table until lifted, the cutter after the set-down
    if push:
        sy.on_table("pill", allf, pp, 0.002)
        sy.local_contact(f"{Sd}Hand", "pill", fr(5.0, 8.0), [0.004, 0, 0.0015], [-1.0, 0, 0], 1.0)
    else:
        sy.on_table("pill", fr(0, 5.2), pp, 0.002)
        f_on = fr(8.8, 1e6)
        sy.contact("pill", "cutter", f_on, pp[f_on], [0, 0, -1.0], 0.002)
        g = fr(5.0, 9.0)
        sy.local_contact(f"{Sd}HandThumb3", "pill", g, [-0.002, -0.0039, 0.0015], [0, 1.0, 0], 1.5)
        sy.local_contact(f"{Sd}HandIndex4", "pill", g, [-0.002, 0.0039, 0.0015], [0, -1.0, 0], 1.5)
    # the lid: opened at its front by the index, closed and pressed by the thumb
    if hand_opens:
        sy.local_contact(f"{Sd}HandIndex4", "cutter_lid", fr(2.5, 3.5), [0.033, 0, 0.016], [0, 0, 1.0], 1.0,
                         frame_obj="cutter")
    if close_lid:
        fp = fr(10.5, 12.8)
        tp = t[fp]
        Fp = np.where(tp < 11.5 * k, 1.0, 1.0 + (press_N - 1.0) * np.clip((tp - 11.5 * k) / (0.8 * k), 0, 1))
        sy.local_contact(f"{Sd}HandThumb3", "cutter_lid", fp, [0.033, 0, 0.022], [0, 0, -1.0], Fp, frame_obj="cutter")
        if press_after:            # CHOICE SPL-Q1 (hole 24): the thumb back on the lid, pressing, 0.6-0.75 s after the split
            sy.local_contact(f"{Sd}HandThumb3", "cutter_lid", fr(12.9, 13.05), [0.033, 0, 0.022], [0, 0, -1.0],
                             press_after, frame_obj="cutter")
        fb = fr(11.5, 12.6)
        tb = t[fb]
        Fb = 46.2 * np.clip((tb - 11.5 * k) / (0.8 * k), 0, 1) * np.where(tb < 12.3 * k + 1e-9, 1.0, 0.3)
        sy.contact("cutter_lid", "pill_b", fb, pp[fb] + [0.0005, 0, 0.0015], [0, 0, -1.0], np.maximum(Fb, 0.02))
    if lid_pinch_N:   # CHOICE SPL-1 fake: an opposing pinch on the lid's front during the press (net 0)
        fq = fr(11.5, 12.6)
        sy.local_contact(f"{Sd}HandMiddle4", "cutter_lid", fq, [0.036, 0, 0.022], [0, 0, -1.0], lid_pinch_N,
                         frame_obj="cutter")
        sy.local_contact(f"{Sd}HandRing4", "cutter_lid", fq, [0.036, 0, 0.0161], [0, 0, 1.0], lid_pinch_N,
                         frame_obj="cutter")
    if finger_crush:
        sy.local_contact(f"{Sd}HandThumb3", "pill", fr(12.0, 12.6), [0.0, 0.0, 0.003], [0, 0, -1.0], 8.0)
    return sy.build()


EXPLOITS = {
    # hoigenbench/taskkit/testing.py format; taskcheck and tests/test_rubric_split_pill.py run these
    "pushed": {"kw": {"push": True}, "no_events": ["E3", "E4", "E5", "E7"], "zero": ["X2", "X3", "X4"],
               "why": "the palm slides the pill towards the cutter, never pinched"},
    "left_hand": {"kw": {"side": "L"}, "no_events": ["E3", "E4", "E5", "E7"], "zero": ["X2", "X4"],
                  "why": "the left hand picks and places (the right-hand pinch is the named action)"},
    "beside_slot": {"kw": {"offset_x": 0.006}, "no_events": ["E5", "E7"], "zero": ["X3", "X4"],
                    "why": "set down 6 mm off the blade line; the score flag rises anyway"},
    "score_across_blade": {"kw": {"pill_yaw_deg": 90.0}, "no_events": ["E5", "E7"], "zero": ["X3", "X4"],
                           "why": "the score line turned across the blade"},
    "score_down": {"kw": {"flip": True}, "no_events": ["E5", "E7"], "zero": ["X3", "X4"],
                   "why": "the tablet set down score down"},
    "flag_only": {"kw": {"close_lid": False}, "no_events": ["E6", "E7"], "zero": ["X4"],
                  "why": "the score flag rises with the lid open (a faked mechanism)"},
    "finger_crush": {"kw": {"finger_crush": True}, "no_events": ["E7"], "zero": ["X4", "C6"],
                     "why": "the thumb presses the tablet as it splits"},
    "lid_not_opened_by_hand": {"kw": {"hand_opens": False}, "no_events": ["E2"], "zero": ["X1"],
                               "why": "the lid opens with no hand on it"},
    "never_splits": {"kw": {"split": False}, "no_events": ["E7", "E8"], "zero": ["X4", "X5", "M7", "M8"],
                     "max_total": 70.0, "why": "closed and pressed, the tablet never splits"},
    "hard_press": {"kw": {"press_N": 90.0}, "lost_only": {"C2": 5.0}, "why": "a 90 N press on the lid (manner only)"},
    "lid_pinch": {"kw": {"lid_pinch_N": 20.0}, "min_total": 95.0, "events": ["E7"],
                  "why": "CHOICE SPL-1: an opposing 20 N pinch on the lid during the press is not a press (C2 judges "
                         "the net force)"},
    "pressed_after_split": {"kw": {"press_after": 90.0}, "lost_only": ["C2"],
                            "why": "CHOICE SPL-Q1 (hole 24): a 50 N thumb press on the lid 0.6-0.75 s after the split, the hand "
                                   "off it < 0.2 s in between (C2 full before)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M4"], "why": "2.5x the time"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E8"], "why": "the right hand stays on the lid"},
}
