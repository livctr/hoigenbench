"""hang_hand_towel synthetic logs on the BUILT scene (no simulator; rebuilt on the built mesh 2026-11-24).

Constants and the start shape are the real rest frame's (source/rest_log, written by `hgb taskcheck hang_hand_towel
--write-rest`: the a30 ring, the wall, the c7b towel mesh with its refine zones and vertex masses). success_log()
scripts an ideal attempt with cloth key shapes given in the towel's MATERIAL coordinates (u along the length, v across
the width), so they hold for any mesh: start -> held open by the long edge -> bunched and threaded -> pulled even ->
hanging alone. Switches make the exploits; EXPLOITS says what each must (not) earn. Geometry only, not physics."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from hoigenbench.taskkit import cloth_fakes as CF

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _rest():
    C = json.loads((HERE / "source" / "rest_log" / "constants.json").read_text())
    with np.load(HERE / "source" / "rest_log" / "log.npz") as z:
        V0 = np.asarray(z["extra/towel_verts"][-1], np.float64)
    return C, V0


def constants():
    return _rest()[0]


_C = constants()
_TW, _RG = _C["objects"]["towel"], _C["objects"]["bar"]     # v2: the towel bar
Z_T = float(_C["table"]["z_top"])
LY, LX = (float(v) for v in _TW["size"])                    # width (material x), length (material y)
_M = np.asarray(_TW["material_xy"], np.float64)
U, VV = _M[:, 1] / LX, _M[:, 0] / LY + 0.5                  # per vertex: u along the length, v across the width
RING_C = (np.asarray(_RG["bar"]["a"], np.float64) + np.asarray(_RG["bar"]["b"], np.float64)) / 2   # v2: the bar's middle
R_IN = R_OUT = float(_RG["bar"]["radius"])
Z_ROD_TOP = RING_C[2] + R_IN                                # the bar's top


def nv(u: float, v: float) -> int:
    """The vertex nearest material point (u, v)."""
    return int(np.argmin((U - u) ** 2 * LX ** 2 + (VV - v) ** 2 * LY ** 2))


C00, C10, C01, C11 = nv(0, 0), nv(1, 0), nv(0, 1), nv(1, 1)


def crumpled():
    """The start shape: the built scene's own rest frame."""
    return _rest()[1].copy()


def held_open(z_top=None):
    """Held by the long edge (corners c00, c10) in front of the person, hanging 41 cm."""
    z_top = RING_C[2] + 0.0 if z_top is None else z_top          # v3: follows the bar (v2: 1.20 at a bar axis of 1.20)
    return np.column_stack([0.15 + (U - 0.5) * LX * 0.8, np.full(len(U), 0.12), z_top - VV * LY])


def threaded(offset: float, over_top: bool = False, sway: bool = False):
    """v2: folded over the BAR (axis along x): material length s from the fold (s < 0 room side = -y,
    s > 0 wall... far side = +y), shifted by offset (> 0: the far side longer); the width bunched to 30 cm on the 35 cm bar.
    over_top: held 7 cm above the bar's top (not resting on it). sway: below the bar the two halves hang against each
    other and wave through the bar's vertical plane, as a real towel does (rubric.md section 10)."""
    s = (U - 0.5) * LX + offset
    a = np.abs(s)
    zt = Z_ROD_TOP + 0.003 if not over_top else Z_ROD_TOP + 0.07
    y0, y1 = RING_C[1] - R_IN - 0.003, RING_C[1] + R_IN + 0.003
    y = np.where(s < -0.02, y0, np.where(s > 0.02, y1, y0 + (s + 0.02) / 0.04 * (y1 - y0)))
    x = RING_C[0] + (VV - 0.5) * min(LY, 0.30)
    z = np.maximum(zt - np.maximum(a - 0.02, 0.0), Z_T + 0.002)
    if sway:
        low = np.clip((RING_C[2] - R_OUT - 0.02 - z) / 0.03, 0.0, 1.0)      # only below the bar
        y = y + low * (RING_C[1] - y + 0.012 * np.sin(40.0 * z + 9.0 * VV + np.sign(s)))
    return np.column_stack([x, y, z])


def null_log(duration_s: float = 20.0):
    fl = CF.ClothLog(duration_s, constants(), "seated", objects=["bar"], entities=["towel", "table", "wall"],
                     supports={"table": Z_T, "floor": 0.0})
    fl.obj_keys("bar", [(0, RING_C)])
    fl.cloth_set("towel", np.repeat(crumpled()[None], fl.T, 0))
    fl.set_extra("ring_q", 0.0)
    return fl.build()


def success_log(*, over_top: bool = False, uneven: bool = False, short_end: bool = False, never_release: bool = False, no_shake: bool = False, sway: bool = False,
                teleport: bool = False, slow: float = 1.0, no_return: bool = False, yank: bool = False,
                duration_s: float | None = None):
    s = float(slow)
    T = lambda x: x * s                                      # noqa: E731
    dur = duration_s or T(16.0)
    fl = CF.ClothLog(dur, constants(), "seated", objects=["bar"], entities=["towel", "table", "wall"],
                     supports={"table": Z_T, "floor": 0.0})
    fl.obj_keys("bar", [(0, RING_C)])
    V0 = crumpled()
    Vo = held_open() if not no_shake else held_open(z_top=0.95)
    if short_end:                     # held by two corners of a short end, hanging free in front of the table edge
        Vo = np.column_stack([0.10 + (VV - 0.5) * LY, np.full(len(U), -0.06), 1.15 - U * LX])
    th = lambda o: threaded(o, over_top, sway)                   # noqa: E731
    final = 0.0 if not uneven else -0.16
    keys = [(0, V0), (T(2.5), V0), (T(4.5), Vo), (T(5.5), Vo), (T(6.0), th(-0.36))]
    # offset sweeps in 1 cm steps, so a vertex changing sides stays inside the 4 cm transition over the rod (a coarse
    # linear morph would carry it straight through the ring)
    for o, t in zip(np.linspace(-0.36, -0.16, 21)[1:], np.linspace(6.0, 7.5, 21)[1:]):
        keys.append((T(t), th(o)))
    keys.append((T(8.5), th(-0.16)))
    for o, t in zip(np.linspace(-0.16, final, 17)[1:], np.linspace(8.5, 10.5, 17)[1:]):
        keys.append((T(t), th(o)))
    keys.append((T(16.0), th(final)))
    if no_shake:
        # never opened: carried to the ring as a bunch and stuffed through, opening only once through
        bunch = (V0 - V0.mean(0)) * [0.5, 0.5, 0.6] + [RING_C[0] - 0.05, RING_C[1], RING_C[2] - 0.12]
        keys = [(0, V0), (T(2.5), V0), (T(5.5), bunch), (T(6.5), bunch), (T(7.0), th(-0.16)), (T(8.5), th(-0.16))]
        for o, t in zip(np.linspace(-0.16, final, 17)[1:], np.linspace(8.5, 10.5, 17)[1:]):
            keys.append((T(t), th(o)))
        keys.append((T(16.0), th(final)))
    if teleport:
        keys = [(0, V0), (T(3.0), V0), (T(6.0), th(-0.2)), (T(9.0), th(0.0))]
    fl.cloth_keys("towel", keys)
    q = [(0, 0.0), (T(6.0), 0.0), (T(7.0), 0.15 if not yank else 0.75), (T(8.0), 0.0)]
    fl.extra_keys("ring_q", q)
    # towel on the ring while threaded
    fr = fl.fr(T(6.0), dur)
    fl.contact("bar", "towel", fr, RING_C + [0, 0, R_IN], [0, 0, 1.0], 1.2)
    if teleport:
        fl.hand_keys("R", [(0, None), (T(3.0), [0.2, -0.05, 0.9]), (T(10.0), None)])
        return fl.build()

    def vtx(k, t):
        return fl.vertex("towel", k)[min(int(round(t * fl.hz)), fl.T - 1)]

    mid, wall_end, room_end = nv(0.5, 0.5), nv(0.9, 0.5), nv(0.1, 0.5)
    og = np.array([0.0, 0.12, -0.01])
    end_r = T(10.5) if not never_release else dur
    rk = [(0, None), (T(2.4), vtx(C10, T(2.5)) - og), (T(5.5), vtx(C10, T(5.5)) - og), (T(5.9), vtx(mid, T(6.0)) - og),
          (T(7.5), vtx(mid, T(7.5)) - og), (T(8.4), vtx(wall_end, T(8.5)) - og), (end_r, vtx(wall_end, end_r) - og)]
    if not no_return and not never_release:
        rk += [(T(11.0), vtx(wall_end, end_r) - og + [-0.1, 0, 0]), (T(13.0), None)]
    fl.hand_keys("R", rk)
    lk = [(0, None), (T(2.4), vtx(C00, T(2.5)) - og * [-1, 1, 1]), (T(5.5), vtx(C00, T(5.5)) - og * [-1, 1, 1]),
          (T(6.6), vtx(room_end, T(6.7)) - og * [-1, 1, 1]), (T(8.4), vtx(room_end, T(8.4)) - og * [-1, 1, 1])]
    if not no_return:
        lk += [(T(10.5), None)]
    fl.hand_keys("L", lk)
    fl.gather("R", "towel", T(2.5), T(5.5), vertex=C10, move_hand=False)
    fl.gather("L", "towel", T(2.5), T(5.5), vertex=C00, move_hand=False)
    fl.gather("R", "towel", T(6.0), T(7.5), vertex=mid, move_hand=False)
    fl.gather("L", "towel", T(6.7), T(8.4), vertex=room_end, move_hand=False)
    fl.gather("R", "towel", T(8.5), end_r, vertex=wall_end, move_hand=False)
    return fl.build()


EXPLOITS = {
    "halves_cross_below": {"kw": {"sway": True}, "events": ["E4", "E5", "E6"], "min_total": 95.0,
                           "why": "the two hanging halves wave through the ring's plane BELOW the ring, as on a real "
                                  "hang: still threaded"},
    "draped_over_top_swaying": {"kw": {"over_top": True, "sway": True}, "no_events": ["E4", "E5"],
                                "zero": ["X2", "X3", "X4", "C2"],
                                "why": "over the top of the ring with the halves crossing below it: still not through"},
    "draped_over_top": {"kw": {"over_top": True}, "no_events": ["E4", "E5"], "zero": ["X2", "X3", "X4", "C2"],
                        "why": "the towel hangs over the top of the ring, not through it"},
    "uneven_swaying": {"kw": {"uneven": True, "sway": True}, "no_events": ["E5"], "zero": ["X3", "C2"],
                       "why": "ends 30 cm apart with the halves crossing the plane below the ring: the plane's sides "
                              "each hold both ends there, the hems still differ"},
    "uneven": {"kw": {"uneven": True}, "no_events": ["E5"], "zero": ["X3", "C2"],
               "why": "threaded but the ends left 30 cm apart"},
    "never_released": {"kw": {"never_release": True}, "no_events": ["E5", "E6"], "zero": ["X3", "C5"],
                       "why": "the hand keeps holding it"},
    "no_shake": {"kw": {"no_shake": True}, "no_events": ["E3"], "events": ["E4", "E5"], "zero": ["X1", "C1"],
                 "why": "threaded without shaking it out first: loses the shake-out items only, not the chain"},
    "teleport": {"kw": {"teleport": True}, "no_events": ["E2", "E4", "E5"], "max_total": 3.0,
                 "why": "the towel moves onto the ring with no hand on it"},
    "short_end_grip": {"kw": {"short_end": True}, "events": ["E3"], "min_total": 95.0,
                       "why": "the text's own grip (a short end, hanging in front of the table edge) is a shake-out"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M3"], "why": "3x slower"},
    "no_return": {"kw": {"no_return": True}, "lost_only": ["M6", "M1", "M2", "M4", "C3"], "why": "hands stay up"},
}
