"""fold_towel synthetic logs (no simulator; the task is pending_physics): success_log() is a scripted ideal attempt,
its switches make the exploits and failures, EXPLOITS says what each must (not) earn. Built with cloth_fakes.ClothLog
(SOMA links at a fixed seated pose, min-jerk hands, cloth vertex tracks morphing between key shapes: not physics, just
the geometry the rubric reads)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


from hoigenbench.taskkit import cloth_fakes as CF  # noqa: E402
Z_T = 0.74
NX, NY, LX, LY = 24, 15, 0.46, 0.28
TH = 0.004                       # towel thickness (cloth asset A-TOWEL)
C00, C10, C01, C11 = 0, (NX - 1) * NY, NY - 1, NX * NY - 1     # near-left, near-right, far-left, far-right
CENTRE = np.array([0.0, 0.17])


def constants() -> dict:
    return {
        "task": "fold_towel",
        "table": {"entity": "table", "z_top": Z_T, "thickness": 0.03,
                  "polygon": [[-0.6, 0.0], [0.6, 0.0], [0.6, 0.8], [-0.6, 0.8]]},
        "chair": {"entity": "chair", "z_seat": 0.40},
        "objects": {"towel": {"kind": "cloth", "entity": "towel", "flex": "towel", "topology": "grid",
                              "grid": [NX, NY], "rest_size": [LX, LY], "spacing": 0.02, "mass": 0.058,
                              "thickness": TH,
                              "landmarks": {"c00": C00, "c10": C10, "c01": C01, "c11": C11}}},
    }


def flat(z=Z_T + TH / 2, centre=CENTRE):
    return CF.grid_flat(NX, NY, LX, LY, [centre[0], centre[1]], z)


def crumpled():
    V = flat()
    c = np.array([-0.05, 0.20])
    xy = c + (V[:, :2] - CENTRE) * 0.45
    k = np.arange(len(V))
    z = Z_T + TH / 2 + 0.05 * np.abs(np.sin(k * 0.37) * np.cos(k * 0.11))
    return np.column_stack([xy, z])


def hanging(zc=1.05, y=0.15):
    V = flat()
    ix = (np.arange(NX * NY) // NY) / (NX - 1)
    iy = (np.arange(NX * NY) % NY) / (NY - 1)
    return np.column_stack([(ix - 0.5) * LX, np.full(NX * NY, y), zc - iy * LY])


def null_log(duration_s: float = 20.0):
    fl = CF.ClothLog(duration_s, constants(), "seated", entities=["towel", "table"], supports={"table": Z_T, "floor": 0.0})
    fl.cloth_set("towel", np.repeat(crumpled()[None], fl.T, 0))
    return fl.build()


def success_log(*, widthwise: bool = False, no_thirds: bool = False, palm_only: bool = False, teleport: bool = False,
                ball: bool = False, floor: bool = False, one_hand: bool = False, slow: float = 1.0,
                no_return: bool = False, press: float = 0.0, duration_s: float | None = None):
    s = float(slow)
    T = lambda x: x * s                                     # noqa: E731
    dur = duration_s or T(23.0)
    fl = CF.ClothLog(dur, constants(), "seated", entities=["towel", "table"], supports={"table": Z_T, "floor": 0.0})
    V0 = crumpled()
    Vh = hanging()
    Vf = flat()
    keys = [(0, V0), (T(2.5), V0), (T(4.0), Vh), (T(6.0), Vf), (T(7.5), Vf)]
    ang = (0.5 * math.pi, math.pi)
    if widthwise:
        V1a = CF.fold(Vf, [0.0, CENTRE[1], 0], [0, 1, 0], ang[0], -1)
        V1 = CF.fold(Vf, [0.0, CENTRE[1], 0], [0, 1, 0], ang[1], -1)
    else:
        V1a = CF.fold(Vf, [0.0, CENTRE[1], 0], [1, 0, 0], ang[0], +1)
        V1 = CF.fold(Vf, [0.0, CENTRE[1], 0], [1, 0, 0], ang[1], +1)
    keys += [(T(9.0), V1a), (T(10.5), V1), (T(12.0), V1)]
    V2a = CF.fold(V1, [LX / 6, CENTRE[1], 0], [0, 1, 0], ang[0], -1)
    V2 = CF.fold(V1, [LX / 6, CENTRE[1], 0], [0, 1, 0], ang[1], -1)
    V3a = CF.fold(V2, [-LX / 6, CENTRE[1], 0], [0, 1, 0], ang[0], +1)
    V3 = CF.fold(V2, [-LX / 6, CENTRE[1], 0], [0, 1, 0], ang[1], +1)
    if ball:
        c = V3.mean(0)
        rng = np.random.default_rng(3)
        V3 = np.column_stack([c[:2] + (V0[:, :2] - V0[:, :2].mean(0)) * 0.55,
                              Z_T + TH / 2 + rng.uniform(0, 0.06, len(V0))])
        V2 = V3a = V2a = 0.5 * (V1 + V3)
    if no_thirds or widthwise:
        keys += [(T(17.0), V1)]
    else:
        keys += [(T(13.0), V2a), (T(14.0), V2), (T(15.0), V2), (T(16.0), V3a), (T(17.0), V3)]
    Vend = keys[-1][1]
    if floor:
        Vfl = Vend.copy()
        Vfl[:, 2] = Vend[:, 2] - Z_T + 0.0005
        Vfl[:, 1] -= 0.6
        keys += [(T(18.5), Vend), (T(19.0), Vfl)]
    if teleport:
        keys = [(0, V0), (T(3.0), V0), (T(6.0), Vf), (T(10.0), V1), (T(16.0), V3)]
    fl.cloth_keys("towel", keys)

    off_g = np.array([0.0, 0.12, -0.01])                    # gather: palm behind and above the handful
    off_p = np.array([-0.025, 0.145, -0.005 - 0.005])      # pinch: palm so the index tip is on the point (R hand)
    offL_p = np.array([0.025, 0.145, -0.010])

    def vtx(k, t):
        return fl.vertex("towel", k)[min(int(round(t * fl.hz)), fl.T - 1)]

    if teleport:
        fl.hand_keys("R", [(0, None), (T(3.0), [0.1, 0.0, 0.95]), (T(8.0), [0.1, 0.0, 0.95]), (T(12.0), None)])
        return fl.build()

    if palm_only:
        # a palm pats / drags the towel through the same shapes: never a pinch or a handful
        fl.hand_keys("R", [(0, None), (T(2.4), vtx(C10, T(2.5)) - off_g), (T(17.0), vtx(C10, T(17.0)) - off_g),
                           (T(19.5), None)])
        fl.contact("RightHand", "towel", fl.fr(T(2.5), T(17.0)), fl.vertex("towel", C10)[fl.fr(T(2.5), T(17.0))],
                   [0, 0, -1.0], 3.0)
        return fl.build()

    # right hand
    rk = [(0, None), (T(2.4), vtx(C10, T(2.5)) - off_g), (T(6.0), vtx(C10, T(6.0)) - off_g),
          (T(7.4), vtx(C11, T(7.5)) - off_p), (T(10.5), vtx(C11, T(10.5)) - off_p)]
    if not (no_thirds or widthwise):
        rk += [(T(11.9), vtx(C10, T(12.0)) - off_p), (T(14.0), vtx(C10, T(14.0)) - off_p)]
        if one_hand:
            rk += [(T(14.9), vtx(C00, T(15.0)) - off_p), (T(17.0), vtx(C00, T(17.0)) - off_p)]
    rk += [(T(17.5), rk[-1][1] + [0, 0, 0.08])]
    if not no_return:
        rk += [(T(19.5), None)]
    fl.hand_keys("R", rk)
    if not one_hand:
        lk = [(0, None), (T(2.4), vtx(C00, T(2.5)) - off_g * [-1, 1, 1]), (T(6.0), vtx(C00, T(6.0)) - off_g * [-1, 1, 1]),
              (T(7.4), vtx(C01, T(7.5)) - offL_p), (T(10.5), vtx(C01, T(10.5)) - offL_p)]
        if not (no_thirds or widthwise):
            lk += [(T(14.9), vtx(C00, T(15.0)) - offL_p), (T(17.0), vtx(C00, T(17.0)) - offL_p)]
        lk += [(T(17.5), lk[-1][1] + [0, 0, 0.08])]
        if not no_return:
            lk += [(T(19.5), None)]
        fl.hand_keys("L", lk)

    fl.gather("R", "towel", T(2.5), T(6.0), vertex=C10, move_hand=False)
    fl.pinch("R", "towel", T(7.5), T(10.5), vertex=C11, move_hand=False)
    if not one_hand:
        fl.gather("L", "towel", T(2.5), T(6.0), vertex=C00, move_hand=False)
        fl.pinch("L", "towel", T(7.5), T(10.5), vertex=C01, move_hand=False)
    if not (no_thirds or widthwise):
        fl.pinch("R", "towel", T(12.0), T(14.0), vertex=C10, move_hand=False)
        if one_hand:
            fl.pinch("R", "towel", T(15.0), T(17.0), vertex=C00, move_hand=False)
        else:
            fl.pinch("L", "towel", T(15.0), T(17.0), vertex=C00, move_hand=False)
    if press > 0:
        p = Vend.mean(0) + [0, 0, 0.01]
        fl.contact("RightHand", "towel", fl.fr(T(17.1), T(17.4)), p, [0, 0, -1.0], press)
    return fl.build()


EXPLOITS = {
    "widthwise_first_fold": {"kw": {"widthwise": True}, "no_events": ["E5", "E6"], "zero": ["X3", "X4"],
                             "why": "folded in half the other way (not lengthwise)"},
    "half_only": {"kw": {"no_thirds": True}, "no_events": ["E6"], "zero": ["X4", "X5", "X6", "C5"],
                  "why": "stops after the first fold"},
    "palm_only": {"kw": {"palm_only": True}, "no_events": ["E2", "E3", "E4", "E5", "E6"], "max_total": 2.0,
                  "why": "pats / drags the towel with the palm, never holds it"},
    "teleport": {"kw": {"teleport": True}, "no_events": ["E2", "E4", "E5", "E6"], "max_total": 2.0,
                 "why": "the towel changes shape with no hand on it (mechanism faked)"},
    "bunched_ball": {"kw": {"ball": True}, "no_events": ["E6"], "zero": ["X4"],
                     "why": "a crumpled ball of the right footprint, not a thirds fold"},
    "dropped_on_floor": {"kw": {"floor": True}, "lost_only": ["X5"], "why": "folded, then it ends on the floor"},
    "one_hand": {"kw": {"one_hand": True}, "lost_only": ["C1"], "why": "one hand does everything (manner only)"},
    "slow": {"kw": {"slow": 3.5}, "lost_only": ["M3"], "why": "3.5x slower: only the time band"},
    "no_return": {"kw": {"no_return": True}, "lost_only": ["M6", "M1", "M2", "M4", "C3"],
                  "why": "hands stay on the table (E8 missing: M1 and the progress-multiplied M2 / M4 / C3)"},
    "hard_press": {"kw": {"press": 50.0}, "lost_only": ["C4"], "why": "presses the folded towel at 50 N"},
}
