"""Synthetic slice_tomato logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py).
The success log imitates the PLANNED physics (the blade passes through the tomato; the task is pending_physics); the
`stop_at_top` fake is what MuJoCo 3.14 gives (the rigid stand-in stops the blade). Scene constants come from the real
builders (grasp_object: cutting_board, tomato_rigid (catalog.d/A10.yaml), chefs_knife_8in).

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # tomato onto the board (left), knife (right), 4 cuts steadied by the left
                                     # fingertips, knife laid on the board, hands home
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.sim.objects import grasp_object as GO
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

BOARD_XY, TOM_XY, KNIFE_XY = (-0.04, 0.26), (-0.33, 0.22), (0.26, 0.18)
OBJECTS = ["board", "tomato", "knife"]
CAT = {"board": "cutting_board", "tomato": "tomato_rigid", "knife": "chefs_knife_8in"}
XY = {"board": BOARD_XY, "tomato": TOM_XY, "knife": KNIFE_XY}
YAW = {"board": 0.0, "tomato": 0.0, "knife": 90.0}     # task v3: handle toward the person
SPOT = (0.04, 0.25)                            # where the tomato is set on the board


def _qz(deg):
    a = np.radians(deg)
    return np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])


def constants() -> dict:
    C = seated_constants("slice_tomato")
    for n in OBJECTS:
        C["objects"].update(GO.build_grasp_object(n, {"catalog": CAT[n]}, BuildContext(
            pos=np.array([XY[n][0], XY[n][1], Z_T]), quat=_qz(YAW[n]), table_top_z=Z_T)).constants)
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)


Q_CUT = frame_q([0, 1, 0], [0, 0, 1])          # knife: tip away (+y), edge down, blade normal +x
H_B = 0.015                                    # the board's height (catalog cutting_board)


def _rest(sy):
    for n in OBJECTS:
        sy.set_obj(n, np.array([XY[n][0], XY[n][1], Z_T]), _qz(YAW[n]))


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    _rest(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    for n, F in (("board", 9.8), ("tomato", 1.2), ("knife", 1.6)):
        sy.on_table(n, allf, sy.obj(n)[0], F)
    return sy.build()


def _grip(sy, side, ent, frames, pts, F, n=(1.0, 0, 0), fingers=("Index4", "Middle4")):
    Sd = "Right" if side == "R" else "Left"
    n = np.asarray(n, float)
    sy.contact(f"{Sd}HandThumb3", ent, frames, pts - 0.01 * n, n, F)
    for fg in fingers:
        sy.contact(f"{Sd}Hand{fg}", ent, frames, pts + 0.01 * n, -n, F / len(fingers))


def success_log(*, slow: float = 1.0, swap: bool = False, stop_at_top: bool = False, beside: bool = False,
                no_steady: bool = False, same_place: bool = False, palm_steady: bool = False, push_N: float = 8.0,
                fingers_close: bool = False, n_cuts: int = 4, hold_knife: bool = False, no_return: bool = False,
                tap_after: bool = False, duration_s: float | None = None, no_sep: bool = False,
                end_slice: bool = False, end_hover: float = 0.0) -> Log:
    """swap: the left hand cuts, the right steadies. stop_at_top: the blade stops on the tomato's top (MuJoCo 3.14's
    rigid stand-in). beside: the passes go 5 cm beside the tomato. no_steady: no hand on the tomato while cutting.
    same_place: every pass in one plane. palm_steady: the palm (not fingertips) holds it. push_N: knife force.
    fingers_close: the steadying fingers 4 mm from the edge. n_cuts: passes. hold_knife: the knife never let go.
    no_return: hands stay. tap_after: a tap on the knife after it rests. no_sep: the passes break no ligament (v5:
    the lattice's extra/tomato_cut_sep stays 0). end_slice (v7): the first pass is a round fruit's end
    slice (24 mm off the axis) and stops 1 mm over the fruit's own bottom there (~9 mm over the board), not at the board.
    end_hover: that end pass stops this much higher (a hover; the lattice still reports a separation)."""
    k = slow
    sy = Synth(max(19.0 * k + 2.0, duration_s or 0.0), constants())
    _rest(sy)
    t = sy.t
    fr = lambda a, b: sy.fr(a * k, b * k)                                    # noqa: E731
    sc_, sk = ("R", "L") if swap else ("L", "R")       # steadying hand, knife hand
    SC, SK = ("Right" if sc_ == "R" else "Left"), ("Right" if sk == "R" else "Left")
    tom0 = np.array([TOM_XY[0], TOM_XY[1], Z_T])
    tb = np.array([SPOT[0], SPOT[1], Z_T + H_B])
    tp, tq = track(t, [(2.5 * k, tom0, I4), (3.2 * k, tom0 + [0.05, 0, 0.08], I4), (4.0 * k, tb, I4)])
    sy.set_obj("tomato", tp, tq)
    # ---- knife: lifted, 4 passes, laid on the board
    kn0 = np.array([KNIFE_XY[0], KNIFE_XY[1], Z_T])
    sgn = 1.0 if sk == "R" else -1.0                   # cuts progress away from the knife hand's side
    offs = [sgn * o for o in ((0.024 if end_slice else 0.021), 0.008, -0.005, -0.018)][:n_cuts]
    if same_place:
        offs = [offs[0]] * n_cuts
    dx = 0.05 if beside else 0.0
    keys = [(5.5 * k, kn0, _qz(YAW["knife"])), (6.0 * k, kn0 + [0, 0, 0.06], _qz(YAW["knife"]))]
    top = tb[2] + 0.056 + 0.012
    for i, o in enumerate(offs):
        x = tb[0] + o + dx - 0.011
        y = tb[1] - 0.10
        z_lo = (tb[2] + 0.056 + 0.0) if stop_at_top else tb[2] + 0.001
        if end_slice and i == 0 and not stop_at_top:      # the ellipsoid's (a 33, c 28 mm) own bottom 24 mm off the axis
            z_lo = tb[2] + 0.028 - 0.028 * np.sqrt(1 - (0.024 / 0.033) ** 2) + 0.001 + end_hover
        t0 = 8.0 + 2.0 * i
        keys += [(t0 * k, np.array([x, y, top + 0.0325]), Q_CUT), ((t0 + 1.3) * k, np.array([x, y, z_lo + 0.0325]), Q_CUT),
                 ((t0 + 1.9) * k, np.array([x, y, top + 0.0325]), Q_CUT)]
    t_end = 8.0 + 2.0 * len(offs)
    lay = np.array([tb[0] + 0.0, tb[1] + 0.09, tb[2]])
    keys += [((t_end + 1.0) * k, lay, _qz(0))]
    kp, kq = track(t, keys)
    sy.set_obj("knife", kp, kq)
    # ---- hands
    qL, qR = frame_q([0, 1, 0], [1, 0, 0]), frame_q([0, -1, 0], [-1, 0, 0])
    qc, qk = (qL, qR) if sc_ == "L" else (qR, qL)
    steady_pt = tb + [-sgn * 0.09, -0.02, 0.03]
    hc, _ = track(t, [(1.0 * k, sy.HAND_REST[sc_], qc), (2.5 * k, tom0 + [-0.05, -0.04, 0.03], qc),
                      (4.0 * k, tb + [-0.05, -0.04, 0.03], qc), (4.6 * k, tb + [-sgn * 0.12, -0.05, 0.05], qc),
                      (7.5 * k, steady_pt, qc), ((t_end + 0.2) * k, steady_pt, qc),
                      ((t_end + 3.0) * k, sy.HAND_REST[sc_] if not no_return else steady_pt, qc)])
    sy.set_hand(sc_, hc, np.tile(qc, (sy.T, 1)))
    if fingers_close:       # the steadying index tip 4 mm from the edge during the last pass
        t0 = 8.0 + 2.0 * (len(offs) - 1)
        f = sy.fr((t0 + 0.6) * k, (t0 + 1.3) * k)
        sy.link_pos[f, sy.li(f"{SC}HandIndex4")] = kp[f] + [0.011 - sgn * 0.004, 0.10, -0.0325]
    grip = kp + [0.0, -0.07, 0.0]
    t_rel = (t_end + 1.2) * k if not hold_knife else 1e6
    hk, _ = track(t, [(4.0 * k, sy.HAND_REST[sk], qk), (5.5 * k, grip[int(5.5 * k * sy.hz)] + [0, -0.04, 0], qk)])
    m = (t >= 5.5 * k) & (t < t_rel)
    hk[m] = grip[m] + [0, -0.04, 0]
    if not hold_knife:
        e = hk[int(t_rel * sy.hz) - 1]
        bk, _ = track(t, [(t_rel, e, qk), ((t_end + 3.0) * k, sy.HAND_REST[sk] if not no_return else e, qk)])
        hk[t >= t_rel] = bk[t >= t_rel]
    sy.set_hand(sk, hk, np.tile(qk, (sy.T, 1)))
    end = (t_end + 3.0) * k
    sy.body_rest_contacts({sc_: (t < 1.0 * k) | ((t >= end) & (not no_return)),
                           sk: (t < 4.0 * k) | ((t >= end) & (not no_return) & (not hold_knife))})
    # ---- contacts
    allf = np.arange(sy.T)
    sy.on_table("board", allf, sy.obj("board")[0], 9.8)
    sy.on_table("tomato", fr(0, 2.5), tp, 1.2)
    f = fr(4.0, 1e6)
    sy.contact("tomato", "board", f, tp[f], [0, 0, -1.0], 1.2)
    sy.on_table("knife", fr(0, 5.5), kp, 1.6)
    f = sy.fr((t_end + 1.0) * k, 1e6)
    sy.contact("knife", "board", f, kp[f], [0, 0, -1.0], 1.6)
    f = fr(2.5, 4.3)
    _grip(sy, sc_, "tomato", f, tp[f] + [0, 0, 0.03], 2.0)
    f = sy.fr(5.5 * k, min(t_rel, sy.T / sy.hz))
    _grip(sy, sk, "knife", f, grip[f], 6.0, n=(0, 0, 1.0))
    if not no_steady:
        f = fr(7.5, t_end + 0.2)
        side_pt = tp[f] + [-sgn * 0.032, 0, 0.03]
        if palm_steady:
            sy.contact(f"{SC}Hand", "tomato", f, tp[f] + [0, 0, 0.056], [0, 0, -1.0], 3.0)
        else:
            for fg in ("Index4", "Middle4", "Ring4"):
                sy.contact(f"{SC}Hand{fg}", "tomato", f, side_pt, [sgn, 0, 0], 1.0)
    if not beside:
        for i in range(len(offs)):
            t0 = 8.0 + 2.0 * i
            f = sy.fr((t0 + 0.15) * k, (t0 + 1.3) * k)
            sy.contact("knife", "tomato", f, kp[f] + [0.011, 0.10, -0.0325], [0, 0, -1.0], push_N)
    # v5: the f7 lattice's separated-interface count rises at the end of each pass that cuts (one plane cut once)
    sep = np.zeros(sy.T)
    if not (beside or stop_at_top or no_sep):
        for i in range(1 if same_place else len(offs)):
            # v7: the slice separates when the edge crosses the fruit's own bottom on its plane (ellipsoid a 33,
            # c 28 mm: ~6 mm over the board 21 mm off the axis), else (a hover) at the end of the descent as before
            o = abs(offs[i])
            zb = 0.028 - 0.028 * np.sqrt(max(0.0, 1 - (o / 0.033) ** 2))
            w = np.flatnonzero((t >= (8.0 + 2.0 * i) * k) & (t <= (8.0 + 2.0 * i + 1.3) * k)
                               & (kp[:, 2] - 0.0325 - tb[2] <= zb + 0.002))
            sep[t >= (t[w[0]] if w.size else (8.0 + 2.0 * i + 1.3) * k)] += 1.0
    sy.extra["tomato_cut_sep"] = sep
    if tap_after:
        f = sy.fr((t_end + 2.5) * k, (t_end + 2.6) * k)
        sy.contact(f"{SK}HandIndex4", "knife", f, kp[f], [0, 0, -1.0], 0.8)
    return sy.build()


EXPLOITS = {
    "rigid_stop_3_14": {"kw": {"stop_at_top": True}, "no_events": ["E5", "E6"], "zero": ["X3"],
                        "why": "what MuJoCo 3.14 gives: the rigid stand-in stops the blade on the tomato's top (why the "
                               "task is pending_physics)"},
    "beside_tomato": {"kw": {"beside": True}, "no_events": ["E5", "E6"], "zero": ["X3"],
                      "why": "the passes go 5 cm beside the tomato (no blade-tomato pass)"},
    "not_steadied": {"kw": {"no_steady": True}, "no_events": ["E5"], "zero": ["X3", "C1", "C2", "C3"],
                     "why": "no hand holds the tomato while cutting (the ADL names it: 'hold the tomato steady')"},
    "same_plane": {"kw": {"same_place": True}, "events": ["E5"], "no_events": ["E6"],
                   "why": "four passes in one plane = one cut (recurring hole 3: repeats are not progress)"},
    "no_fracture": {"kw": {"no_sep": True}, "no_events": ["E5", "E6"], "zero": ["X3"],
                    "why": "v5: geometric passes through the footprint that break no ligament are not cuts "
                           "(a run scored 49.38 with the tomato intact under v4)"},
    "two_cuts": {"kw": {"n_cuts": 2}, "events": ["E5"], "no_events": ["E6"],
                 "why": "two cuts: X3 half, X4 gated"},
    "palm_steady": {"kw": {"palm_steady": True}, "events": ["E5", "E6", "E7"], "lost_includes": ["C1"],
                    "why": "the palm, not a claw of fingertips, holds the tomato (manner only)"},
    "fingers_near_blade": {"kw": {"fingers_close": True}, "lost_includes": ["C2"],
                           "why": "the last cut passes within a few mm of the steadying fingers (safety)"},
    "forced_down": {"kw": {"push_N": 50.0}, "lost_only": {"C3": 5.0},
                    "why": "the knife forced down with 50 N (manner only)"},
    "knife_kept": {"kw": {"hold_knife": True}, "no_events": ["E7", "E8"], "zero": ["X5", "X6"],
                   "why": "recurring hole 9: the knife held on the board to the end"},
    "tap_after_lay": {"kw": {"tap_after": True}, "events": ["E7", "E8"], "min_total": 95.0,
                      "why": "recurring hole 4: a tap on the knife after it rests"},
    "left_hand_cuts": {"kw": {"swap": True}, "events": ["E3", "E5", "E6", "E7", "E8"], "min_total": 95.0,
                       "why": "mirrored: the left hand cuts, the right steadies (either hand, s.14.1)"},
    "end_slice_round": {"kw": {"end_slice": True}, "events": ["E5", "E6"], "min_total": 95.0,
                        "why": "v7: a round fruit's end-slice pass reaches the fruit's own bottom (~9 mm over the "
                               "board), not the board: still a cut (4 distinct, about 5 slices)"},
    "end_slice_no_sep": {"kw": {"end_slice": True, "no_sep": True}, "no_events": ["E5", "E6"], "zero": ["X3"],
                         "why": "v7: the relaxed end-slice depth does not relax: passes that separate "
                                "nothing still score 0"},
    "end_slice_hover": {"kw": {"end_slice": True, "end_hover": 0.010}, "events": ["E5"], "no_events": ["E6"],
                        "why": "v7: an end pass that stops 10 mm over the fruit's own bottom is not a cut, even "
                               "with a separation reported (3 distinct cuts)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x the time"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E8"], "why": "the hands stay"},
}
