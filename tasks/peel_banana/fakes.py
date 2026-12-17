"""Synthetic peel_banana logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py):
SOMA link names, min-jerk keyframe tracks, injected contact records, the scene constants from the real builders
(hoigenbench/sim/objects/a10_banana.py; grasp_object dinner_plate).

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # take the banana (left), hold it upright, snap the stem and pull the three strips
                                     # down (right), lift the flesh out onto the plate, peel beside it, hands home
    log = success_log(shake=True)    # exploits / targeted failures: see the keyword arguments and EXPLOITS
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S
from hoigenbench.sim.objects import a10_banana as A
from hoigenbench.sim.objects import grasp_object as GO
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

BAN_XY = (-0.16, 0.12)   # v5
PLATE_XY = (0.12, 0.30)
PLATE_R = 0.129               # the catalog dinner plate radius (as the rubric's default)
BAN, FLESH, PLATE = "banana", "banana_flesh", "plate"
OBJECTS = [BAN, FLESH, PLATE]
KS = ("a", "b", "c")
ENTS = [f"{BAN}_{k}{s}" for k in KS for s in ("L", "U")]


def constants() -> dict:
    C = seated_constants("peel_banana")
    C["objects"].update(A.build_peelable_banana(BAN, {}, BuildContext(pos=np.array([BAN_XY[0], BAN_XY[1], Z_T]),
                                                                       table_top_z=Z_T)).constants)
    C["objects"].update(GO.build_grasp_object(PLATE, {"catalog": "dinner_plate"}, BuildContext(
        pos=np.array([PLATE_XY[0], PLATE_XY[1], Z_T]), table_top_z=Z_T)).constants)
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)
        self.ENT = self.ENT + ENTS


Q_UP = S.qaxis([0.0, 1.0, 0.0], -math.pi / 2)          # the banana's +x (stem) pointing up


def _flesh_local(C):
    Bn = C["objects"][BAN]
    Lf = C["objects"][FLESH]["length"]
    return np.array([Bn["x_floor"] + 0.0005 + Lf / 2, 0.0, Bn["axis_z_local"]])


def _extras(sy, opens: dict, split_t=None):
    """opens: flap -> (t0, t1) of its lower hinge going 0 -> 110 deg (None: stays shut). split_t: flap a's damage
    jump time (default: its opening start)."""
    for k in KS:
        for s_ in ("L", "U"):
            sy.extra[f"{BAN}_{k}{s_}_x"] = np.zeros(sy.T)
            sy.extra[f"{BAN}_{k}{s_}_xp"] = np.zeros(sy.T)
            sy.extra[f"{BAN}_{k}{s_}_broken"] = np.zeros(sy.T)
            sy.extra[f"{BAN}_{k}{s_}_tau"] = np.zeros(sy.T)
        if opens.get(k) is None:
            continue
        t0, t1 = opens[k]
        x = np.radians(110.0) * np.clip((sy.t - t0) / (t1 - t0), 0, 1)
        sy.extra[f"{BAN}_{k}L_x"] = x
        sy.extra[f"{BAN}_{k}L_xp"] = np.maximum(x - 0.02, 0.0)
        sy.extra[f"{BAN}_{k}L_broken"] = (x >= 1.75).astype(float)
        sy.extra[f"{BAN}_{k}U_x"] = 0.5 * x
        sy.extra[f"{BAN}_{k}U_xp"] = np.maximum(0.5 * x - 0.02, 0.0)
    if split_t is not None:
        sy.extra[f"{BAN}_aU_xp"] = np.where(sy.t >= split_t, np.maximum(sy.extra[f"{BAN}_aU_xp"], 0.08), 0.0)


def _rest(sy):
    bp = np.array([BAN_XY[0], BAN_XY[1], Z_T])
    sy.set_obj(BAN, bp, I4)
    fl = bp + _flesh_local(sy.C) - [0, 0, 0.001]
    sy.set_obj(FLESH, fl, I4)
    sy.set_obj(PLATE, np.array([PLATE_XY[0], PLATE_XY[1], Z_T]), I4)
    return bp, fl


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    bp, fl = _rest(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    sy.on_table(f"{BAN}_cL", allf, sy.obj(BAN)[0], 0.4)
    sy.on_table(f"{BAN}_cU", allf, sy.obj(BAN)[0] + [0.07, 0, 0], 0.4)
    sy.on_table(BAN, allf, sy.obj(BAN)[0] - [0.08, 0, 0], 0.4)
    sy.on_table(PLATE, allf, sy.obj(PLATE)[0], 2.7)
    sy.contact(FLESH, f"{BAN}_cL", allf, fl - [0, 0, 0.015], [0, 0, -1.0], 1.16)
    _extras(sy, {})
    return sy.build()


def _pinch(sy, side, ent, frames, pts, F, n=(0, 1.0, 0)):
    Sd = "Right" if side == "R" else "Left"
    n = np.asarray(n, float)
    sy.contact(f"{Sd}HandThumb3", ent, frames, pts - 0.004 * n, n, F)
    sy.contact(f"{Sd}HandIndex4", ent, frames, pts + 0.004 * n, -n, F)


def success_log(*, slow: float = 1.0, swap: bool = False, shake: bool = False, palm_pull: bool = False,
                n_strips: int = 3, no_snap_hand: bool = False, flesh_left: bool = False, toss: bool = False,
                squeeze_N: float = 3.0, on_table: bool = False, peel_on_flesh: bool = False, peel_far: bool = False,
                drop_flesh: bool = False, hold_end: bool = False, tap_after: bool = False, no_return: bool = False,
                flags_only: bool = False, duration_s: float | None = None, strips_to_plate: bool = False,
                strips_on_forearm: bool = False) -> Log:
    """swap: the right hand holds, the left peels and places. shake: the strips open with no hand on their ends (the
    holding hand shakes them open). palm_pull: the strips pulled with an open palm (one-sided contact, no pinch).
    n_strips: strips pulled down (3 = all). no_snap_hand: flap a gives way with no hand on it. flesh_left: the flesh
    never leaves the peel; the whole banana is set on the plate. toss: the flesh let go 15 cm above the plate.
    squeeze_N: the hand force on the flesh while carried. on_table: peeled lying on the table (not in the hand).
    peel_on_flesh: the peel dropped onto the flesh on the plate. peel_far: the peel left 40 cm from the plate.
    drop_flesh: the flesh dropped on the table for 2 s, then put on the plate. hold_end: the flesh never let go.
    tap_after: a 0.1 s tap on the flesh after it rests. no_return: the hands stay. flags_only: the hinge flags rise,
    the strips are never touched by a hand. strips_to_plate (CHOICE 1): the peel set down with its strips toward
    the plate, the cup 0.17 m outside the rim, a strip resting 0.15 m from the cup. strips_on_forearm (CHOICE 2):
    the pulled-down strips hang on the holding forearm from 6 s to 12 s."""
    k = slow
    sy = Synth(max(17.0 * k + 3.0, duration_s or 0.0), constants())
    bp, fl0 = _rest(sy)
    C, t = sy.C, sy.t
    fr = lambda a, b: sy.fr(a * k, b * k)                                    # noqa: E731
    sh, sp = ("R", "L") if swap else ("L", "R")       # the holding hand, the peeling hand
    SH, SPd = ("Right" if sh == "R" else "Left"), ("Right" if sp == "R" else "Left")
    fl_loc = _flesh_local(C)
    plate = np.array([PLATE_XY[0], PLATE_XY[1], Z_T])
    # ---- the banana (peel) pose: lying -> held upright -> set down beside the plate
    H = np.array([-0.08 if sh == "L" else 0.08, 0.16, 0.90])
    set_xy = np.array([-0.06, 0.30, Z_T]) if not peel_far else np.array([-0.45, 0.10, Z_T])
    to_plate = np.zeros(3)
    if strips_to_plate:                     # the cup 0.17 m outside the rim, on the line from the plate to set_xy
        u = (set_xy - plate)[:2] / np.linalg.norm((set_xy - plate)[:2])
        set_xy = np.array([plate[0] + u[0] * (PLATE_R + 0.17), plate[1] + u[1] * (PLATE_R + 0.17), Z_T])
        to_plate = np.array([-u[0], -u[1], 0.0]) * 0.15
    if peel_on_flesh:
        set_xy = plate + [0.0, 0.0, 0.04]
    if on_table:
        keys = [(0, bp, I4), (17.0 * k, bp, I4)]
    elif flesh_left:
        keys = [(2.5 * k, bp, I4), (3.8 * k, H, Q_UP), (10.5 * k, H, Q_UP), (12.5 * k, plate + [0, 0, 0.024], I4)]
    else:
        keys = [(2.5 * k, bp, I4), (3.8 * k, H, Q_UP), (13.0 * k, H, Q_UP), (14.5 * k, set_xy, I4)]
    bpos, bq = track(t, keys)
    sy.set_obj(BAN, bpos, bq)
    # ---- the flesh: in the peel, then pulled out along the peel's axis, carried, laid on the plate
    in_p = bpos + S.qrot(bq, np.broadcast_to(fl_loc, bpos.shape))
    fpos, fq = in_p.copy(), bq.copy()
    if not flesh_left and not on_table:
        out_top = H + S.qrot(Q_UP, fl_loc) + [0, 0, 0.17]
        land = plate + [0, 0, 0.018 + C["objects"][FLESH]["radius"]]
        kk = [(10.5 * k, H + S.qrot(Q_UP, fl_loc), Q_UP), (11.5 * k, out_top, Q_UP)]
        if drop_flesh:
            tbl = np.array([0.0, 0.12, Z_T + C["objects"][FLESH]["radius"]])
            kk += [(12.0 * k, tbl, I4), (14.0 * k, tbl, I4), (15.0 * k, land, I4)]
        elif toss:
            kk += [(12.8 * k, land + [0, 0, 0.15], I4)]
        else:
            kk += [(13.0 * k, land, I4)]
        p2, q2 = track(t, kk)
        m = t >= 10.5 * k
        fpos[m], fq[m] = p2[m], q2[m]
        if toss:                                     # let go 15 cm up at 12.8: free fall onto the plate
            tf = t - 12.8 * k
            z = land[2] + 0.15 - 0.5 * 9.81 * tf ** 2
            m = (tf >= 0) & (z > land[2])
            fpos[m] = np.c_[np.tile(land[:2], (m.sum(), 1)), z[m]]
            fpos[(tf >= 0) & (z <= land[2])] = land
    elif on_table:
        kk = [(10.5 * k, fl0, I4), (11.5 * k, fl0 + [0, 0, 0.08], I4), (13.0 * k, plate + [0, 0, 0.034], I4)]
        p2, q2 = track(t, kk)
        m = t >= 10.5 * k
        fpos[m], fq[m] = p2[m], q2[m]
    sy.set_obj(FLESH, fpos, fq)
    opens = {kf: (5.3 * k + 2.0 * i * k, 6.5 * k + 2.0 * i * k) for i, kf in enumerate(KS[:n_strips])}
    _extras(sy, opens)
    # ---- hands
    qsh = frame_q([0, 1, 0], [1, 0, 0]) if sh == "L" else frame_q([0, -1, 0], [-1, 0, 0])
    qsp = frame_q([0, 1, 0], [1, 0, 0]) if sp == "L" else frame_q([0, -1, 0], [-1, 0, 0])
    rest_h, rest_p = sy.HAND_REST[sh], sy.HAND_REST[sp]
    grab = bp + [0.0, -0.05, 0.03]
    hold = bpos + S.qrot(bq, np.broadcast_to([-0.06, 0, 0.02], bpos.shape)) + [0, -0.04, 0]
    t_hrel = (12.5 if flesh_left else 14.5) * k
    hh, _ = track(t, [(1.0 * k, rest_h, qsh), (2.5 * k, grab, qsh)])
    m = (t >= 2.5 * k) & (t < t_hrel)
    hh[m] = hold[m]
    back, _ = track(t, [(t_hrel, hold[min(sy.T - 1, int(t_hrel * sy.hz))], qsh),
                        (16.5 * k, rest_h if not no_return else hold[min(sy.T - 1, int(t_hrel * sy.hz))], qsh)])
    hh[t >= t_hrel] = back[t >= t_hrel]
    sy.set_hand(sh, hh, np.tile(qsh, (sy.T, 1)))
    stem = bpos + S.qrot(bq, np.broadcast_to(C["objects"][BAN]["stem_local"], bpos.shape))
    t_prel = (13.0 if not hold_end else 1e6) * k
    hp, _ = track(t, [(4.0 * k, rest_p, qsp), (4.8 * k, stem[int(4.8 * k * sy.hz)] + [0, -0.05, 0], qsp),
                      (10.5 * k, H + [0, -0.05, 0.18], qsp), (11.5 * k, H + [0, -0.05, 0.30], qsp),
                      (13.0 * k, plate + [0, -0.05, 0.05], qsp), (14.5 * k, plate + [0, -0.05, 0.10], qsp),
                      (16.5 * k, rest_p if not (no_return or hold_end) else plate + [0, -0.05, 0.10], qsp)])
    sy.set_hand(sp, hp, np.tile(qsp, (sy.T, 1)))
    rest_m = {sh: (t < 1.0 * k) | ((t >= 16.5 * k) & (not no_return)),
              sp: (t < 4.0 * k) | ((t >= 16.5 * k) & (not (no_return or hold_end)))}
    sy.body_rest_contacts(rest_m)
    # ---- contacts: supports
    f_ly = fr(0, 2.5) if not on_table else fr(0, 1e6)
    sy.on_table(f"{BAN}_cL", f_ly, bpos, 0.4)
    sy.on_table(BAN, f_ly, bpos - [0.08, 0, 0], 0.4)
    sy.on_table(PLATE, np.arange(sy.T), sy.obj(PLATE)[0], 2.7)
    if on_table:
        f = fr(0, 10.8)
        sy.contact(FLESH, f"{BAN}_cL", f, fpos[f], [0, 0, -1.0], 1.2)
    else:
        f = fr(0, 3.8)
        sy.contact(FLESH, f"{BAN}_cL", f, fpos[f], [0, 0, -1.0], 1.2)
        f = fr(3.8, 1e6) if flesh_left else fr(3.8, 10.8)
        sy.contact(FLESH, BAN, f, fpos[f], [0, 0, -1.0], 1.2)
    if flesh_left:
        sy.contact(f"{BAN}_cL", PLATE, fr(12.5, 1e6), bpos[fr(12.5, 1e6)], [0, 0, -1.0], 1.8)
    else:
        t_land = 15.0 * k if drop_flesh else (12.8 * k + math.sqrt(2 * 0.15 / 9.81) if toss else 13.0 * k)
        f = sy.fr(t_land, 1e6)
        sy.contact(FLESH, PLATE, f, fpos[f], [0, 0, -1.0], 1.16)
        if drop_flesh:
            f = fr(12.0, 14.0)
            sy.on_table(FLESH, f, fpos, 1.16)
        f = fr(14.5, 1e6)
        if peel_on_flesh:
            sy.contact(f"{BAN}_bL", FLESH, f, fpos[f] + [0, 0, 0.015], [0, 0, -1.0], 0.5)
        elif not on_table:
            sy.on_table(f"{BAN}_bL", f, bpos, 0.3)
            if strips_to_plate:
                sy.on_table(f"{BAN}_aU", f, bpos + to_plate, 0.3)
            else:
                sy.on_table(BAN, f, bpos - [0.08, 0, 0], 0.3)
    if strips_on_forearm:
        f = fr(6.0, 12.0)
        for kf in ("a", "b", "c"):
            sy.contact(f"{SH}ForeArm", f"{BAN}_{kf}U", f, bpos[f] - [0, 0, 0.12], [0, 0, 1.0], 0.2)
    # ---- contacts: the holding hand on the peel's lower half (thumb on c, fingers on b)
    f = fr(2.5, t_hrel / k)
    if on_table:
        f = fr(2.5, 10.5)
    lowp = bpos[f] + S.qrot(bq[f], np.broadcast_to([-0.05, 0, 0.0195], (len(f), 3)))
    sy.contact(f"{SH}HandThumb3", f"{BAN}_cL", f, lowp, [0, 1.0, 0], 2.0)
    sy.contact(f"{SH}HandIndex4", f"{BAN}_bL", f, lowp, [0, -1.0, 0], 1.0)
    sy.contact(f"{SH}HandMiddle4", f"{BAN}_bL", f, lowp, [0, -1.0, 0], 1.0)
    sy.contact(f"{SH}Hand", BAN, f, lowp, [0, -1.0, 0], 1.0)
    # ---- contacts: the peeling hand on each strip's end while it opens
    for i, kf in enumerate(KS[:n_strips]):
        t0, t1 = opens[kf]
        f = sy.fr(t0 - 0.5 * k, t1 + 0.2 * k)
        if shake or flags_only or (no_snap_hand and kf == "a"):
            continue
        ent = f"{BAN}_{kf}U"
        pts = stem[f] if kf == "a" else bpos[f] + [0, 0, 0.15]
        F = 5.0 if kf == "a" else 1.5
        if palm_pull:
            sy.contact(f"{SPd}Hand", ent, f, pts, [0, 1.0, 0], F)
        else:
            _pinch(sy, sp, ent, f, pts, F)
    if shake:                                        # the holding hand on the strips' ends only at the start
        f = fr(2.5, 4.0)
        for kf in KS:
            sy.contact(f"{SH}HandIndex4", f"{BAN}_{kf}U", f, bpos[f], [0, -1.0, 0], 0.6)
    # ---- contacts: the flesh in the peeling hand (pull out, carry, set down)
    if not flesh_left:
        t_off = (12.8 if toss else (12.0 if drop_flesh else 13.0)) * k
        f = sy.fr(10.2 * k, t_off)
        tp = fpos[f] + [0, 0, C["objects"][FLESH]["length"] / 2 - 0.02]
        _pinch(sy, sp, FLESH, f, tp, squeeze_N / 2, n=(1.0, 0, 0))
        if drop_flesh:
            f = fr(14.0, 15.0)
            _pinch(sy, sp, FLESH, f, fpos[f], 1.5, n=(1.0, 0, 0))
        if hold_end:
            f = sy.fr(t_off, 1e6)
            _pinch(sy, sp, FLESH, f, fpos[f], 1.5, n=(1.0, 0, 0))
        if tap_after:
            f = fr(15.0, 15.1)
            sy.contact(f"{SPd}HandIndex4", FLESH, f, fpos[f] + [0, 0, 0.015], [0, 0, -1.0], 0.8)
    else:
        f = fr(10.5, 12.5)
        sy.contact(f"{SPd}HandIndex4", BAN, f, bpos[f], [0, 1.0, 0], 1.0)
    return sy.build()


EXPLOITS = {
    "shaken_open": {"kw": {"shake": True}, "no_events": ["E3", "E4", "E5"], "zero": ["X2", "X3"],
                    "why": "the strips open with no hand on their ends (the holding hand shakes them; recurring hole 1)"},
    "flags_only": {"kw": {"flags_only": True}, "no_events": ["E3", "E4", "E5", "E6", "E7"], "max_total": 35.0,
                   "why": "the hinge flags and angles rise with no hand on the strips (a faked mechanism)"},
    "no_hand_on_stem": {"kw": {"no_snap_hand": True}, "no_events": ["E3", "E5"], "zero": ["X2"],
                        "why": "flap a gives way with no hand on its stem or end"},
    "two_strips": {"kw": {"n_strips": 2}, "events": ["E3", "E4"], "no_events": ["E5", "E6", "E7"],
                   "why": "only two strips pulled down: not fully peeled (X3 2/3, nothing after)"},
    "palm_pull": {"kw": {"palm_pull": True}, "events": ["E3", "E5", "E7", "E8"], "lost_only": {"C1": 7.0},
                  "why": "the strips pulled with an open palm: the outcome counts, only the pinch manner is lost "
                         "(recurring hole 5)"},
    "flesh_left_in_peel": {"kw": {"flesh_left": True}, "no_events": ["E6", "E7", "E8"],
                           "zero": ["X4", "X5", "X6", "C2", "C5"],
                           "why": "the peeled banana set on the plate with the flesh still in the peel (recurring "
                                  "hole 8: flesh items gated on the flesh being taken out)"},
    "tossed": {"kw": {"toss": True}, "no_events": ["E7"], "zero": ["X6"],
               "why": "the flesh let go 15 cm above the plate (recurring hole 7)"},
    "squeezed": {"kw": {"squeeze_N": 40.0}, "events": ["E7"], "lost_includes": ["C2"], "max_total": 95.0,
                 "why": "the flesh carried with a 40 N squeeze (intact: C2 0, X6 quarter lost)"},
    "peeled_on_table": {"kw": {"on_table": True}, "lost_includes": ["C3"],
                        "why": "the banana peeled lying on the table (manner; the chain is not gated on it)"},
    "peel_on_flesh": {"kw": {"peel_on_flesh": True}, "no_events": ["E8", "E9"], "zero": ["X5"],
                      "why": "the peel dropped onto the flesh on the plate: not 'beside' it"},
    "strips_toward_plate": {"kw": {"strips_to_plate": True}, "events": ["E8", "E9"], "lost_only": [],
                            "why": "CHOICE 1: the peel set down with its strips toward the plate (cup 0.17 m outside "
                                   "the rim): beside the plate, nothing lost"},
    "strips_on_forearm": {"kw": {"strips_on_forearm": True}, "lost_only": [],
                          "why": "CHOICE 2: the pulled-down strips hang on the holding forearm for 6 s: nothing lost"},
    "peel_far": {"kw": {"peel_far": True}, "no_events": ["E8"], "zero": ["X5"],
                 "why": "the peel left 40 cm from the plate"},
    "dropped_flesh": {"kw": {"drop_flesh": True}, "events": ["E7"], "lost_includes": ["C5"],
                      "why": "the flesh dropped on the table for 2 s, then put on the plate"},
    "never_released": {"kw": {"hold_end": True}, "no_events": ["E7", "E9"], "zero": ["X6", "M6", "M7"],
                       "why": "recurring hole 9: the flesh held on the plate to the end"},
    "tap_after_rest": {"kw": {"tap_after": True}, "events": ["E7", "E9"], "min_total": 95.0,
                       "why": "recurring hole 4: a tap on the flesh after it rests does not undo the set-down"},
    "left_hand_peels": {"kw": {"swap": True}, "events": ["E2", "E3", "E5", "E6", "E7", "E8", "E9"], "min_total": 95.0,
                        "why": "mirrored: the right hand holds, the left peels and places (either hand, s.14.1)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x the time"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E9"], "why": "the hands stay at the plate"},
}
