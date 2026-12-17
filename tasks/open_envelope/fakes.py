"""Synthetic open_envelope logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py).
The success log imitates the PLANNED physics (the blade goes under the flap and separates the top fold; the paper
letter comes out and unfolds; the task is pending_physics); `rigid_closed_today` is what MuJoCo 4.0.1 gives (the
stand-in plate is closed, the blade rides on top of its edge). Scene constants come from the real builders
(grasp_object: envelope_sealed_rigid (catalog.d/A31.yaml), letter_opener). The planned letter is the object `letter`
(its frame = the landmarks' centroid) plus 12 landmarks extra/letter_verts (3 x 4 grid, index 3 v + u).

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # right hand: opener, slit right-to-left under the flap, opener down, letter out;
                                     # left hand steadies; both unfold the letter flat; hands home
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.rubric import signals as S
from hoigenbench.sim.objects import grasp_object as GO
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

ENV_XY, OPEN_XY = (-0.06, 0.24), (0.24, 0.12)
BUILT = ["envelope", "opener"]
OBJECTS = BUILT + ["letter"]
CAT = {"envelope": "envelope_sealed_rigid", "opener": "letter_opener"}
XY = {"envelope": ENV_XY, "opener": OPEN_XY}
YAW = {"envelope": 0.0, "opener": 180.0}
HX, HY, TH = 0.1206, 0.0524, 0.002            # envelope_sealed_rigid half length / half width / thickness
TIP = np.array([0.115, 0.0, 0.001])           # letter_opener blade tip (local)
HANDLE = np.array([-0.065, 0.0, 0.007])       # letter_opener handle centre (local)
LW, LL = 0.2159, 0.2794                       # US letter (ANSI/ASME Y14.1)
FLAT_C = (0.04, 0.30)                          # where the letter is unfolded


def _qz(deg):
    a = np.radians(deg)
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


def _rz(deg, v):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    v = np.asarray(v, float)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def constants() -> dict:
    C = seated_constants("open_envelope")
    for n in BUILT:
        C["objects"].update(GO.build_grasp_object(n, {"catalog": CAT[n]}, BuildContext(
            pos=np.array([XY[n][0], XY[n][1], Z_T]), quat=_qz(YAW[n]), table_top_z=Z_T)).constants)
    C["objects"]["letter"] = {"entity": "letter", "kind": "planned_flex", "mass": 0.0045,
                              "dims": {"size": [LW, LL, 0.0001]}}
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)


def _folded(dy=0.0, dz=0.0) -> np.ndarray:
    """(12, 3) landmarks of the tri-folded letter inside the envelope (world; the envelope at yaw 0), shifted."""
    u = np.array([-LW / 2, 0.0, LW / 2])
    ys = np.array([-1, 1, -1, 1]) * 0.0465
    P = np.array([[ENV_XY[0] + uu, ENV_XY[1] + y + dy, Z_T + TH / 2 + dz] for y in ys for uu in u])
    return P


def _flat() -> np.ndarray:
    u = np.array([-LW / 2, 0.0, LW / 2])
    return np.array([[FLAT_C[0] + uu, FLAT_C[1] - LL / 2 + k * LL / 3, Z_T + 0.001] for k in range(4) for uu in u])


def _rest(sy):
    for n in BUILT:
        sy.set_obj(n, np.array([XY[n][0], XY[n][1], Z_T]), _qz(YAW[n]))


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    _rest(sy)
    V = np.broadcast_to(_folded(), (sy.T, 12, 3)).copy()
    sy.extra["letter_verts"] = V
    sy.set_obj("letter", V.mean(1), np.tile(I4, (sy.T, 1)))
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    for n, F in (("envelope", 0.093), ("opener", 0.39)):
        sy.on_table(n, allf, sy.obj(n)[0], F)
    return sy.build()


def _grip(sy, side, ent, frames, pts, forces=(0.9, 0.6, 0.6), n=(0, 0, 1.0)):
    Sd = "Right" if side == "R" else "Left"
    n = np.asarray(n, float)
    sy.contact(f"{Sd}HandThumb3", ent, frames, pts - 0.008 * n, n, forces[0])
    for fg, F in zip(("Index4", "Middle4"), forces[1:]):
        sy.contact(f"{Sd}Hand{fg}", ent, frames, pts + 0.008 * n, -n, F)


def success_log(*, slow: float = 1.0, swap: bool = False, on_top: bool = False, slit_frac: float = 1.0,
                wiggle: bool = False, no_slit: bool = False, no_steady: bool = False, blade_grip: bool = False,
                push_N: float = 2.0, folded: bool = False, hold_letter: bool = False, contactless: bool = False,
                tap_after: bool = False, no_return: bool = False, squeeze: float = 1.0,
                duration_s: float | None = None, jab_late: float = 0.0, cut: float | None = None) -> Log:
    """swap: the left hand slits (left to right), the right steadies. on_top: the blade rides on top of the closed
    edge (today's rigid stand-in). slit_frac: the share of the edge passed. wiggle: the blade saws +-2 cm in the corner
    for 5 s instead of passing along. no_slit: no blade under the flap, the letter comes out anyway (torn by hand).
    no_steady: the other hand never touches the envelope. blade_grip: the opener held by the blade. push_N: the
    opener force on the envelope. folded: the letter left folded on the desk. hold_letter: never let go. contactless:
    the letter comes out and unfolds with no hand on it. tap_after: a tap on the letter after it rests. squeeze: grip
    force scale."""
    k = slow
    sy = Synth(max(21.0 * k + 2.0, duration_s or 0.0), constants())
    _rest(sy)
    t = sy.t
    fr = lambda a, b: sy.fr(a * k, b * k)                                    # noqa: E731
    so, ss = ("L", "R") if swap else ("R", "L")        # opener hand, steadying hand
    SO, SS = ("Right" if so == "R" else "Left"), ("Right" if ss == "R" else "Left")
    sgn = 1.0 if so == "R" else -1.0                   # +1: slit from the right corner toward -x
    yaw_s = 180.0 if so == "R" else 0.0                # the blade points along the slitting direction
    o0 = np.array([OPEN_XY[0], OPEN_XY[1], Z_T])
    ex, ey = ENV_XY

    def o_for_tip(tip, yaw):
        return tip - _rz(yaw, TIP)

    zt = Z_T + TH / 2 + (TH / 2 + 0.001 if on_top else 0.0)
    y_t = ey + HY - 0.007
    x_in = ex + sgn * (HX + 0.01)
    x_a = ex + sgn * (HX - 0.004)
    x_b = ex + sgn * (HX - 0.004 - slit_frac * (2 * HX - 0.014))
    keys = [(2.5 * k, o0, _qz(YAW["opener"])), (3.2 * k, o0 + [0, 0, 0.06], _qz(YAW["opener"])),
            (5.0 * k, o_for_tip(np.array([x_in, y_t, zt + 0.02]), yaw_s), _qz(yaw_s)),
            (5.3 * k, o_for_tip(np.array([x_in, y_t, zt]), yaw_s), _qz(yaw_s))]
    if no_slit:
        keys += [(10.0 * k, o_for_tip(np.array([x_in + sgn * 0.02, y_t, zt + 0.03]), yaw_s), _qz(yaw_s))]
    elif wiggle:
        keys += [(5.6 * k, o_for_tip(np.array([x_a, y_t, zt]), yaw_s), _qz(yaw_s))]
        for i in range(10):
            x = x_a - sgn * (0.02 if i % 2 == 0 else 0.0)
            keys += [((5.6 + 0.44 * (i + 1)) * k, o_for_tip(np.array([x, y_t, zt]), yaw_s), _qz(yaw_s))]
    else:
        keys += [(5.6 * k, o_for_tip(np.array([x_a, y_t, zt]), yaw_s), _qz(yaw_s)),
                 (10.0 * k, o_for_tip(np.array([x_b, y_t, zt]), yaw_s), _qz(yaw_s))]
    keys += [(10.5 * k, keys[-1][1] + [0, 0, 0.05], _qz(yaw_s)), (11.5 * k, o0, _qz(YAW["opener"]))]
    op, oq = track(t, keys)
    sy.set_obj("opener", op, oq)
    if cut is not None:            # v3: the fold's fracture readout, cut share ramps to `cut` over the pass
        sy.extra["envelope_cut_intact"] = 1.0 - cut * np.clip((t / k - 5.6) / 4.4, 0.0, 1.0)
    # ---- the letter (planned flex landmarks)
    V = np.zeros((sy.T, 12, 3))
    A0, A1, A2 = _folded(), _folded(0.16, 0.04), _flat()
    if folded:
        A2 = _folded(0.0, 0.0) - [0, ENV_XY[1] - FLAT_C[1], TH / 2 - 0.001]
    for f in range(sy.T):
        tt = t[f] / k
        if tt < 12.0:
            V[f] = A0
        elif tt < 14.0:
            V[f] = A0 + (A1 - A0) * (tt - 12.0) / 2.0
        elif tt < 17.0:
            V[f] = A1 + (A2 - A1) * (tt - 14.0) / 3.0
        else:
            V[f] = A2
    sy.extra["letter_verts"] = V
    sy.set_obj("letter", V.mean(1), np.tile(I4, (sy.T, 1)))
    # ---- hands
    qL, qR = frame_q([0, 1, 0], [1, 0, 0]), frame_q([0, -1, 0], [-1, 0, 0])
    qo, qs = (qR, qL) if so == "R" else (qL, qR)
    gl = HANDLE if not blade_grip else np.array([0.05, 0.0, 0.001])
    grip = op + S.qrot(oq, np.broadcast_to(gl, (sy.T, 3)))
    t_rel = 11.6 * k
    ho = np.array(sy.HAND_REST[so], float)[None].repeat(sy.T, 0)
    a, _ = track(t, [(1.0 * k, sy.HAND_REST[so], qo), (2.5 * k, grip[int(2.5 * k * sy.hz)] + [0, 0, 0.04], qo)])
    ho[:] = a
    m = (t >= 2.5 * k) & (t < t_rel)
    ho[m] = grip[m] + [0, 0, 0.04]
    lp = V[:, 10]                                                  # the letter's far-end centre landmark row v3
    b, _ = track(t, [(t_rel, ho[int(t_rel * sy.hz) - 1], qo), (12.0 * k, A0[10] + [0, 0, 0.03], qo)])
    m = (t >= t_rel) & (t < 12.0 * k)
    ho[m] = b[m]
    m = (t >= 12.0 * k) & (t < 17.0 * k if not hold_letter else t < 1e6)
    ho[m] = lp[m] + [0, 0, 0.03]
    if not hold_letter:
        c, _ = track(t, [(17.0 * k, lp[int(17.0 * k * sy.hz)] + [0, 0, 0.03], qo),
                         (20.0 * k, sy.HAND_REST[so] if not no_return else lp[-1] + [0, 0, 0.03], qo)])
        m = t >= 17.0 * k
        ho[m] = c[m]
    sy.set_hand(so, ho, np.tile(qo, (sy.T, 1)))
    st_pt = np.array([ex - sgn * 0.07, ey, Z_T + TH])
    lq = V[:, 1]                                                   # the letter's near-end centre landmark row v0
    hs, _ = track(t, [(3.0 * k, sy.HAND_REST[ss], qs), (4.5 * k, st_pt + [0, 0, 0.03], qs), (10.3 * k, st_pt + [0, 0, 0.03], qs),
                      (14.0 * k, A1[1] + [0, 0, 0.03], qs)])
    m = (t >= 14.0 * k) & (t < 17.0 * k)
    hs[m] = lq[m] + [0, 0, 0.03]
    c, _ = track(t, [(17.0 * k, lq[int(17.0 * k * sy.hz)] + [0, 0, 0.03], qs),
                     (20.0 * k, sy.HAND_REST[ss] if not no_return else lq[-1] + [0, 0, 0.03], qs)])
    m = t >= 17.0 * k
    hs[m] = c[m]
    sy.set_hand(ss, hs, np.tile(qs, (sy.T, 1)))
    end = 20.0 * k
    sy.body_rest_contacts({ss: (t < 3.0 * k) | ((t >= end) & (not no_return)),
                           so: (t < 1.0 * k) | ((t >= end) & (not no_return) & (not hold_letter))})
    # ---- contacts
    allf = np.arange(sy.T)
    sy.on_table("envelope", allf, sy.obj("envelope")[0], 0.093)
    sy.on_table("opener", fr(0, 2.5), op, 0.39)
    sy.on_table("opener", fr(11.5, 1e6), op, 0.39)
    f = fr(2.5, 11.6)
    _grip(sy, so, "opener", f, grip[f], tuple(squeeze * np.array([0.9, 0.6, 0.6])))
    if not no_slit:
        f = fr(5.3, 10.0 if not wiggle else 10.0)
        tipw = op[f] + S.qrot(oq[f], np.broadcast_to(TIP, (len(f), 3)))
        sy.contact("opener", "envelope", f, tipw, [0, 0, -1.0] if on_top else [0, 1.0, 0], push_N)
        if jab_late:               # CHOICE OE-Q1 (hole 24): a forced push in the last part of the slit, after E4 (85 %)
            fj = fr(9.3, 9.45)
            tj = op[fj] + S.qrot(oq[fj], np.broadcast_to(TIP, (len(fj), 3)))
            sy.contact("opener", "envelope", fj, tj, [0, 0, -1.0] if on_top else [0, 1.0, 0], jab_late)
    if not no_steady:
        f = fr(4.5, 10.3)
        for fg in ("Index4", "Middle4"):
            sy.contact(f"{SS}Hand{fg}", "envelope", f, st_pt, [0, 0, -1.0], 1.0)
    if not contactless:
        f = fr(12.0, 17.0) if not hold_letter else sy.fr(12.0 * k, 1e6)
        sy.contact(f"{SO}HandThumb3", "letter", f, lp[f] + [0, 0, 0.002], [0, 0, -1.0], 0.8)
        sy.contact(f"{SO}HandIndex4", "letter", f, lp[f] - [0, 0, 0.002], [0, 0, 1.0], 0.8)
        f = fr(14.0, 17.0)
        sy.contact(f"{SS}HandThumb3", "letter", f, lq[f] + [0, 0, 0.002], [0, 0, -1.0], 0.8)
        sy.contact(f"{SS}HandIndex4", "letter", f, lq[f] - [0, 0, 0.002], [0, 0, 1.0], 0.8)
    f = fr(17.0, 1e6)
    sy.contact("letter", "table", f, V[f].mean(1), [0, 0, -1.0], 0.044)
    if tap_after:
        f = fr(19.0, 19.1)
        sy.contact(f"{SO}HandIndex4", "letter", f, V[f].mean(1), [0, 0, -1.0], 0.8)
    return sy.build()


EXPLOITS = {
    "rigid_closed_today": {"kw": {"on_top": True}, "no_events": ["E3", "E4", "E5"], "zero": ["X2", "X3", "X4"],
                           "why": "what MuJoCo 4.0.1 gives: the stand-in is one closed plate, the blade rides on top of "
                                  "its edge (why the task is pending_physics)"},
    "torn_by_hand": {"kw": {"no_slit": True}, "no_events": ["E3", "E4", "E5", "E6"], "zero": ["X2", "X3", "X4", "X5"],
                     "why": "no blade under the flap; the letter comes out anyway (the ADL names the opener)"},
    "uncut_pass": {"kw": {"cut": 0.0}, "events": ["E3"], "no_events": ["E4", "E5"],
                   "why": "v3: the blade passes the whole edge in the band but the fold's ligaments are not cut"},
    "cut_pass": {"kw": {"cut": 1.0}, "events": ["E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                 "why": "v3: with the fracture readout, a full in-band pass that cuts the fold = the success log"},
    "half_slit": {"kw": {"slit_frac": 0.5}, "events": ["E3"], "no_events": ["E4", "E5"],
                  "why": "the blade passes only half the edge: X3 partial, the letter chain stops"},
    "corner_wiggle": {"kw": {"wiggle": True}, "events": ["E3"], "no_events": ["E4"],
                      "why": "recurring hole 3: sawing +-2 cm in the corner for 5 s is not a slit along the edge"},
    "no_steady": {"kw": {"no_steady": True}, "events": ["E4", "E6", "E7"], "lost_only": ["C1"],
                  "why": "the other hand never steadies the envelope (manner only)"},
    "blade_grip": {"kw": {"blade_grip": True}, "events": ["E4"], "lost_includes": ["C2"],
                   "why": "the opener held by its blade (manner only)"},
    "forced": {"kw": {"push_N": 40.0}, "events": ["E4", "E6"], "lost_only": {"C3": 5.0},
               "why": "recurring hole 2: a 40 N net push on the envelope (manner only)"},
    "squeeze": {"kw": {"squeeze": 4.0}, "events": ["E4", "E6"], "lost_only": ["C5"],
                "why": "4x the grip on the opener (grip / load ~21; manner only)"},
    "letter_folded": {"kw": {"folded": True}, "events": ["E5"], "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                      "why": "the letter taken out but left folded"},
    "letter_kept": {"kw": {"hold_letter": True}, "events": ["E5"], "no_events": ["E6", "E7"], "zero": ["X5", "X6"],
                    "why": "recurring hole 9: the hand never lets go of the flat letter"},
    "letter_contactless": {"kw": {"contactless": True}, "events": ["E4"], "no_events": ["E5", "E6"],
                           "zero": ["X4", "X5"],
                           "why": "recurring hole 7: the letter comes out and unfolds with no hand on it"},
    "tap_after": {"kw": {"tap_after": True}, "events": ["E6", "E7"], "min_total": 95.0,
                  "why": "recurring hole 4: a tap on the letter after it rests"},
    "left_hand_slits": {"kw": {"swap": True}, "events": ["E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                        "why": "mirrored: the left hand slits left to right, the right steadies (either hand, s.14.1)"},
    "forced_end_of_slit": {"kw": {"jab_late": 25.0}, "lost_only": ["C3"],
                           "why": "CHOICE OE-Q1 (hole 24): a 25 N push 0.5-0.65 s after E4 (85 % slit), still slitting (C3 full before)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x the time"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E7"], "why": "the hands stay"},
}
