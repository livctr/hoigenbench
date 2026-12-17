"""Synthetic juice_straw logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py): SOMA
link names, min-jerk keyframe tracks, injected contact records, and the scene constants from the real builder
(hoigenbench/sim/objects/a5_juice.py).

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # draw the straw out, extend it, regrasp by the lower tube, hold the box lightly,
                                     # aim, pierce the foil, push in, release, hands home
    log = success_log(squeeze_N=20)  # exploits / targeted failures: see the keyword arguments and EXPLOITS
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.sim.objects import a5_juice as A
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

BOX_XY = (0.02, 0.22)
BOX, STRAW = "box", "box_straw"
OBJECTS = [BOX, STRAW]
ENTS = ["box_foil", "box_straw_inner"]


def constants() -> dict:
    C = seated_constants("juice_straw")
    C["objects"].update(A.build_juice_box_foil(BOX, {}, BuildContext(pos=np.array([BOX_XY[0], BOX_XY[1], Z_T]),
                                                                     table_top_z=Z_T)).constants)
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)
        self.ENT = self.ENT + ENTS


def _qy(a):
    return np.array([math.cos(a / 2), 0, math.sin(a / 2), 0])


def _extras(sy, ext, broken_t=None, n_first=2):
    S = sy.C["objects"][STRAW]["ext_max"]
    sy.extra[f"{STRAW}_ext"] = np.clip(ext, 0.0, S)
    for k in range(4):
        b = np.zeros(sy.T, bool) if broken_t is None else sy.t >= broken_t + (0.0 if k < n_first else 0.1)
        sy.extra[f"{BOX}_p{k}_broken"] = b.astype(float)
        sy.extra[f"{BOX}_p{k}_x"] = np.where(b, 0.6, 0.0)
        sy.extra[f"{BOX}_p{k}_xp"] = np.where(b, 0.5, 0.0)
        sy.extra[f"{BOX}_p{k}_tau"] = np.zeros(sy.T)


def _static(sy):
    bp = np.array([BOX_XY[0], BOX_XY[1], Z_T])
    sy.set_obj(BOX, bp, I4)
    B = sy.C["objects"][BOX]
    sl = np.asarray(B["sleeve"]["bottom_local"])
    tip0 = bp + np.array([sl[0] - A.STRAW["r_out"], sl[1], sl[2] + 0.0002])
    sy.set_obj(STRAW, tip0, I4)
    return bp, tip0


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    bp, tip0 = _static(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    sy.on_table(BOX, allf, sy.obj(BOX)[0], 2.06)
    sy.contact(STRAW, BOX, allf, sy.obj(STRAW)[0], [0, 0, -1.0], 0.005)
    _extras(sy, np.zeros(sy.T))
    return sy.build()


def _pinch(sy, side, ent, frames, pts, F):
    """Thumb on the -y side, index on the +y side of a vertical tube at world points pts (per frame)."""
    Sd = "Right" if side == "R" else "Left"
    r = A.STRAW["r_out"]
    sy.contact(f"{Sd}HandThumb3", ent, frames, pts - [0, r, 0], [0, 1.0, 0], F)
    sy.contact(f"{Sd}HandIndex4", ent, frames, pts + [0, r, 0], [0, -1.0, 0], F)


def success_log(*, slow: float = 1.0, swap: bool = False, extend: bool = True, squeeze_N: float = 2.0,
                foil_N: float = 8.83, flag_only: bool = False, beside: float = 0.0, poke: bool = False,
                drop_in: bool = False, push_in: bool = True, insert: bool = True, tip_over_deg: float = 0.0,
                knock_end: bool = False, no_return: bool = False, tap_after: bool = False, tilt_deg: float = 0.0,
                duration_s: float | None = None, jam: float = 0.0) -> Log:
    """swap: the left hand does the straw, the right holds the box. extend False: pushed in collapsed. squeeze_N: each
    side of the box-holding grip. foil_N: peak straw force on the foil. flag_only: the petals' flags rise with the
    straw held beside the box (a faked mechanism). beside: the point lands this far (m, +x) from the hole's centre (the
    flags rise anyway). poke: a fingertip breaks the foil, the straw never reaches it. drop_in: the straw is let go
    above the hole and the flags rise with no hand on it. push_in False: aimed, never pushed. insert False: pierced,
    pulled back before 2 cm. tip_over_deg: the box tilted this far after the puncture, then set back. knock_end: the box
    knocked over after the hands are home. no_return: hands stay. tap_after: a 0.1 s fingertip tap on the straw after
    the release. tilt_deg: the straw leans this far while pushed in."""
    k = slow
    sy = Synth(max(12.5 * k + 3.0, duration_s or 0.0), constants())
    bp, tip0 = _static(sy)
    C, t = sy.C, sy.t
    B, St = C["objects"][BOX], C["objects"][STRAW]
    ro, S = St["r_out"], St["ext_max"]
    H = bp[2] + B["top_z"]
    hole = bp + np.asarray(B["hole"]["centre_local"])
    fr = lambda a, b: sy.fr(a * k, b * k)                                     # noqa: E731
    sd, so = ("L", "R") if swap else ("R", "L")                               # the straw hand, the box hand
    SD, SO = ("Right" if sd == "R" else "Left"), ("Right" if so == "R" else "Left")
    # ---- straw (the frame is its point)
    work = np.array([0.0, 0.10, 0.90])
    aim_tip = np.array([hole[0] - ro + beside, hole[1], H + 0.010])
    q_t = _qy(math.radians(tilt_deg))
    keys = [(2.5 * k, tip0, I4), (3.5 * k, tip0 + [0, 0, 0.13], I4), (4.5 * k, work, I4), (6.6 * k, work, I4),
            (8.5 * k, aim_tip, q_t)]
    if poke or flag_only:
        keys += [(9.0 * k, aim_tip + [0, -0.06, 0.04], I4)]
    elif not push_in:
        keys += [(9.0 * k, aim_tip, q_t)]
    elif drop_in:
        keys += [(8.6 * k, aim_tip, q_t), (8.9 * k, aim_tip + [0, 0, -0.0095], q_t),
                 (9.6 * k, aim_tip + [0, 0, -0.010 - (B["top_z"] - 0.0015)], q_t)]
    else:
        down = H + 0.0005
        keys += [(9.0 * k, aim_tip * [1, 1, 0] + [0, 0, down], q_t), (9.25 * k, aim_tip * [1, 1, 0] + [0, 0, down - 0.001], q_t)]
        deep = H - (0.035 if insert else 0.008)
        keys += [(10.0 * k, aim_tip * [1, 1, 0] + [0, 0, deep], q_t)]
        if not insert:
            keys += [(10.6 * k, aim_tip * [1, 1, 0] + [0, 0, H - 0.004], q_t)]
        else:
            keys += [(10.3 * k, aim_tip * [1, 1, 0] + [0, 0, deep], q_t),
                     (10.6 * k, aim_tip * [1, 1, 0] + [0, 0, bp[2] + 0.0015], q_t)]
    sp, sq = track(t, keys)
    sy.set_obj(STRAW, sp, sq)
    # ---- box pose (tipped after the puncture / knocked at the end)
    bpos, bq = np.tile(bp, (sy.T, 1)), np.tile(I4, (sy.T, 1))
    if tip_over_deg:
        a = np.radians(tip_over_deg) * np.clip(np.minimum((t - 10.8 * k) / (0.4 * k), (11.8 * k - t) / (0.4 * k)), 0, 1)
        bq = np.array([_qy(x) for x in a])
    if knock_end:
        m = t >= 13.0 * k
        bq[m] = _qy(math.pi / 2)
        bpos[m] = bp + [0.05, 0, 0.02]
    sy.set_obj(BOX, bpos, bq)
    ext = np.clip((t - 4.5 * k) / (1.0 * k), 0, 1) * S if extend else np.zeros(sy.T)
    t_break = None
    if push_in or flag_only or poke or drop_in:
        t_break = 9.25 * k
    if not push_in and not (flag_only or poke or drop_in):
        t_break = None
    _extras(sy, ext, t_break)
    # ---- hands
    rq = frame_q([0, 1, 0], [-1, 0, 0])
    lq = frame_q([0, 1, 0], [1, 0, 0])
    qd, qo = (rq, lq) if sd == "R" else (lq, rq)
    off_d = np.array([0.0, -0.05, 0.02])
    inner_top = sp + np.array([ro, 0, St["inner"]["z0_local"] + St["inner"]["len"] - 0.006])[None] + ext[:, None] * [0, 0, 1]
    outer_lo = sp + np.array([ro, 0, 0.030])
    outer_tip = sp + np.array([ro, 0, 0.025])
    rest_d, rest_o = sy.HAND_REST[sd], sy.HAND_REST[so]
    hd, _ = track(t, [(1.0 * k, rest_d, qd), (2.5 * k, inner_top[int(2.5 * k * sy.hz)] + off_d, qd)])
    m = (t >= 2.5 * k) & (t < 5.6 * k)
    hd[m] = inner_top[m] + off_d
    mv, _ = track(t, [(5.6 * k, inner_top[int(5.6 * k * sy.hz)] + off_d, qd), (6.5 * k, outer_tip[int(6.5 * k * sy.hz)] + off_d, qd)])
    m = (t >= 5.6 * k) & (t < 6.5 * k)
    hd[m] = mv[m]
    t_rel = (8.5 if drop_in else 10.2) * k
    m = (t >= 6.5 * k) & (t < t_rel)
    hd[m] = outer_tip[m] + off_d
    end_d = hd[int(t_rel * sy.hz) - 1]
    back, _ = track(t, [(t_rel, end_d, qd), (12.5 * k, rest_d if not no_return else end_d, qd)])
    hd[t >= t_rel] = back[t >= t_rel]
    if poke:   # the fingertip goes down into the foil at 9.0-9.3
        pk, _ = track(t, [(8.5 * k, hd[int(8.5 * k * sy.hz)], qd), (9.0 * k, hole + [0, -0.07, 0.03], qd)])
        hd[(t >= 8.5 * k) & (t < 9.4 * k)] = pk[(t >= 8.5 * k) & (t < 9.4 * k)]
    sy.set_hand(sd, hd, np.tile(qd, (sy.T, 1)))
    off_o = np.array([0.0, -0.05, 0.0])
    ho, _ = track(t, [(3.5 * k, rest_o, qo), (4.5 * k, outer_lo[int(4.5 * k * sy.hz)] + off_o, qo)])
    m = (t >= 4.5 * k) & (t < 6.6 * k)
    ho[m] = outer_lo[m] + off_o
    box_side = bp + np.array([-0.05 if so == "L" else 0.05, -0.03, 0.06])
    mv, _ = track(t, [(6.6 * k, outer_lo[int(6.6 * k * sy.hz)] + off_o, qo), (7.0 * k, box_side, qo),
                      (10.5 * k, box_side, qo), (12.5 * k, rest_o if not no_return else box_side, qo)])
    ho[t >= 6.6 * k] = mv[t >= 6.6 * k]
    sy.set_hand(so, ho, np.tile(qo, (sy.T, 1)))
    rest_m = {sd: (t < 1.0 * k) | ((t >= 12.5 * k) & (not no_return)),
              so: (t < 3.5 * k) | ((t >= 12.5 * k) & (not no_return))}
    sy.body_rest_contacts(rest_m)
    # ---- contacts
    allf = np.arange(sy.T)
    sy.on_table(BOX, allf if not knock_end else fr(0, 13.0), bpos, 2.06)
    if knock_end:
        sy.on_table(BOX, fr(13.0, 1e6), bpos, 2.06)
    f_sl = fr(0, 2.6)
    sy.contact(STRAW, BOX, f_sl, sp[f_sl], [0, 0, -1.0], 0.005)
    f = fr(2.5, 5.6)
    _pinch(sy, sd, "box_straw_inner", f, inner_top[f], 1.5)
    f = fr(4.5, 6.6)
    _pinch(sy, so, STRAW, f, outer_lo[f], 1.5)
    f = fr(6.5, t_rel / k)
    _pinch(sy, sd, STRAW, f, outer_tip[f], 3.0)
    # the box-holding hand on the box's narrow sides
    f = fr(7.0, 10.5)
    W = B["size"][0]
    pl = bpos[f] + [-W / 2, 0, 0.06]
    pr = bpos[f] + [W / 2, 0, 0.06]
    thumb_pt, fing_pt = (pl, pr) if so == "L" else (pr, pl)
    nt = np.array([1.0, 0, 0]) if so == "L" else np.array([-1.0, 0, 0])
    sy.contact(f"{SO}HandThumb3", BOX, f, thumb_pt, nt, squeeze_N)
    sy.contact(f"{SO}HandIndex4", BOX, f, fing_pt + [0, 0, 0.01], -nt, squeeze_N / 2)
    sy.contact(f"{SO}HandMiddle4", BOX, f, fing_pt - [0, 0, 0.01], -nt, squeeze_N / 2)
    # the straw on the foil and in the hole
    if push_in and not (flag_only or poke or drop_in):
        f = fr(9.0, 9.25 + 1.0 / 60 / k)
        Fs = 0.5 + (foil_N - 0.5) * np.clip((t[f] - 9.0 * k) / (0.25 * k), 0, 1)
        sy.contact(STRAW, "box_foil", f, sp[f], [0, 0, -1.0], Fs)
        f = fr(9.3, 10.0)
        sy.contact(STRAW, "box_foil", f, sp[f] + [ro, 0, 0.004], [1.0, 0, 0], 0.4)
        if insert:
            f = fr(10.6, 1e6)
            sy.contact(STRAW, BOX, f, sp[f], [0, 0, -1.0], 0.004)
            sy.contact(STRAW, BOX, f, hole + [-B["hole"]["half"], 0, 0], [-1.0, 0, 0], 0.003)
    if drop_in:
        f = fr(8.9, 9.6)
        sy.contact(STRAW, "box_foil", f, sp[f], [0, 0, -1.0], 0.003)
        f = fr(9.6, 1e6)
        sy.contact(STRAW, BOX, f, sp[f], [0, 0, -1.0], 0.004)
    if poke:
        f = fr(9.0, 9.4)
        sy.contact(f"{SD}HandIndex4", "box_foil", f, np.tile(hole, (len(f), 1)), [0, 0, -1.0], 9.0)
    if flag_only:
        pass
    if jam:                        # hole 24: the straw rammed into the box 0.6-0.75 s after the puncture, the hand still on
        f = fr(9.85, 10.0)
        sy.contact(STRAW, BOX, f, sp[f], [0, 0, -1.0], jam)
    if tap_after:
        f = fr(12.0, 12.1)
        sy.contact(f"{SD}HandIndex4", STRAW, f, sp[f] + [0, -ro, 0.10], [0, 1.0, 0], 0.8)
    return sy.build()


EXPLOITS = {
    # hoigenbench/taskkit/testing.py format; taskcheck and tests/test_rubric_juice_straw.py run these
    "poke_foil": {"kw": {"poke": True}, "no_events": ["E6", "E7"], "zero": ["X3"],
                  "why": "a fingertip breaks the foil; the straw never reaches it"},
    "flag_only": {"kw": {"flag_only": True}, "no_events": ["E6", "E7"], "zero": ["X3"],
                  "why": "the foil's flags rise with the straw held away from the box (a faked mechanism)"},
    "beside_hole": {"kw": {"beside": 0.012}, "no_events": ["E6", "E7"], "zero": ["X3"],
                    "why": "the point pushed 12 mm beside the hole; the flags rise anyway"},
    "dropped_in": {"kw": {"drop_in": True}, "no_events": ["E6", "E7"], "zero": ["X3"],
                   "why": "the straw let go above the hole; the foil gives with no hand on the straw (recurring "
                          "hole 7: a goal reached by an object nobody holds)"},
    "light_push": {"kw": {"foil_N": 3.0}, "no_events": ["E6"], "zero": ["X3"],
                   "why": "the flags rise while the straw presses the foil with 3 N (< half the 8.83 N puncture force)"},
    "held_no_push": {"kw": {"push_in": False}, "no_events": ["E6", "E7", "E8"],
                     "zero": ["X3", "X4", "X5", "X6", "C2", "C3", "C4", "M3"], "max_total": 50.0,
                     "why": "drawn out, extended and aimed, never pushed (recurring holes 1 / 8: box items gated on "
                            "the puncture)"},
    "not_inserted": {"kw": {"insert": False}, "events": ["E6"], "no_events": ["E7"],
                     "why": "the foil pierced, the straw pulled back before 2 cm (X3 half credit)"},
    "not_extended": {"kw": {"extend": False}, "events": ["E6", "E7"], "no_events": ["E4"], "zero": ["X2"],
                     "why": "pushed in collapsed: the puncture counts, the extension does not (reading 8)"},
    "squeezed": {"kw": {"squeeze_N": 20.0}, "lost_only": {"C2": 7.0},
                 "why": "the box held with a 20 N squeeze per side (manner + the 'without squeezing' item only)"},
    "tipped_after": {"kw": {"tip_over_deg": 65.0}, "zero": ["X5"], "events": ["E6", "E7", "E8"],
                     "lost_only": {"X4": 3.0, "X5": 5.0},
                     "why": "the box tilted 65 deg after the puncture, then set back (spill proxy, upright)"},
    "knocked_over_end": {"kw": {"knock_end": True}, "events": ["E9"],
                         "why": "the box knocked over after the hands are home (end state; X4 half, X6 part)"},
    "leaning_push": {"kw": {"tilt_deg": 25.0}, "events": ["E6", "E7"],
                     "why": "the straw pushed in leaning 25 deg (M3 manner only)"},
    "tap_after_release": {"kw": {"tap_after": True}, "events": ["E8", "E9"], "min_total": 95.0,
                          "why": "recurring hole 4: a fingertip tap on the straw after the release does not undo it"},
    "left_hand_straw": {"kw": {"swap": True}, "events": ["E3", "E4", "E6", "E7", "E8", "E9"], "min_total": 90.0,
                        "why": "the left hand does the straw, the right holds the box (reading 1: either hand)"},
    "rammed_after_pierce": {"kw": {"jam": 35.0}, "lost_only": ["C3"],
                            "why": "hole 24: a 35 N straw-box push 0.6-0.75 s after the puncture, the hand still on (C3 full before)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M4"], "why": "2.5x the time"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E9"], "why": "the hands stay at the box"},
}
