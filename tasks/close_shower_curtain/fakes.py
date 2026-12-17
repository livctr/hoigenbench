"""close_shower_curtain synthetic logs (no simulator): the curtain as vertex key shapes. v3 (2026-12-03):
the liner hangs INSIDE the tub (rod at y 0.11, the pleats below the rim against the front wall's inner face):
bunched at the left end -> drawn to the far wall, the hem kept inside. Geometry only (ClothLog)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


from hoigenbench.taskkit import cloth_fakes as CF  # noqa: E402
NX, NY, W, L = 31, 31, 1.83, 1.83
X_END = 0.76
ROD_Y, ROD_Z = 0.11, 1.98
RIM, INNER_Y = 0.38, 0.08
LEAD = [(NX - 1) * NY + iy for iy in range(NY)]
HEM = [ix * NY for ix in range(NX)]
IY_GRIP = 19                                    # z ~ 1.25


def constants():
    return {"task": "close_shower_curtain",
            "tub": {"entity": "tub", "far_wall_x": X_END, "inner_x": [-X_END, X_END], "inner_y": INNER_Y, "back_y": 0.70,
                    "rim_z": RIM, "cover_polygon_xz": [[-0.72, RIM], [0.72, RIM], [0.72, 1.90], [-0.72, 1.90]],
                    "cover_y": [-0.15, 0.30]},
            "objects": {"curtain": {"kind": "cloth", "entity": "curtain", "flex": "curtain", "topology": "grid",
                                    "grid": [NX, NY], "rest_size": [W, L], "spacing": 0.06, "mass": 0.34,
                                    "thickness": 0.001, "landmarks": {"lead": LEAD, "hem": HEM}, "ring_entities": []}}}


def curtain(x_lead: float, out: float = 0.0) -> np.ndarray:
    ix = np.arange(NX * NY) // NY
    iy = np.arange(NX * NY) % NY
    span = x_lead + X_END
    x = -X_END + ix / (NX - 1) * span
    a = 0.05 * (1 - span / W) + 0.01
    z = ROD_Z - 0.02 - (1 - iy / (NY - 1)) * L
    y = ROD_Y + a * np.where(ix % 2 == 0, 1.0, -1.0)
    low = z < RIM + 0.05
    y = np.where(low, np.maximum(y, INNER_Y + 0.01), y)          # the pleats below the rim rest on the inner face
    # out: the part below the rim pulled out over the rim (outside the front wall), as when the drawn edge is held outside
    y = np.where(low, y + out * (-0.10 - y), y)
    return np.column_stack([x, y, z])


def _log(dur):
    return CF.ClothLog(dur, constants(), "standing", entities=["curtain", "tub", "rod"], supports={"floor": 0.0})


def null_log(duration_s: float = 15.0):
    fl = _log(duration_s)
    fl.cloth_set("curtain", np.repeat(curtain(-0.55)[None], fl.T, 0))
    return fl.build()


def success_log(*, hem_out: bool = False, pulled_out: bool = False, short: bool = False, teleport: bool = False,
                push: bool = False, pull: float = 2.0, slow: float = 1.0, no_return: bool = False,
                never_release: bool = False, duration_s: float | None = None):
    s = float(slow)
    T = lambda x: x * s                                       # noqa: E731
    dur = duration_s or T(17.0)
    fl = _log(dur)
    xe = X_END - 0.30 if short else X_END - 0.02
    o1 = 1.0 if hem_out else 0.0
    keys = [(0, curtain(-0.55)), (T(2.5), curtain(-0.55)), (T(4.5), curtain(0.0, 0.5 * o1)), (T(5.5), curtain(0.0, o1)),
            (T(7.5), curtain(xe, o1)), (T(8.5), curtain(xe, o1))]
    if pulled_out:
        keys += [(T(9.5), curtain(xe)), (T(11.0), curtain(xe, 1.0)), (dur, curtain(xe, 1.0))]
    else:
        keys += [(dur, curtain(xe, o1))]
    if teleport:
        keys = [(0, curtain(-0.55)), (T(3.0), curtain(-0.55)), (T(8.0), curtain(xe)), (dur, curtain(xe))]
    fl.cloth_keys("curtain", keys)
    if teleport:
        fl.hand_keys("R", [(0, None), (T(2.0), [0.3, -0.1, 1.1]), (T(6.0), None)])
        return fl.build()

    def vtx(k, t):
        return fl.vertex("curtain", k)[min(int(round(t * fl.hz)), fl.T - 1)]

    g = LEAD[IY_GRIP]
    og = np.array([0.0, -0.12, 0.01])
    lk = [(0, None), (T(2.4), vtx(g, T(2.5)) + og), (T(5.5), vtx(g, T(5.5)) + og)]
    if not no_return:
        lk += [(T(7.0), None)]
    fl.hand_keys("L", lk)
    end_hold = dur if never_release else T(7.5)
    rk = [(0, None), (T(5.4), vtx(g, T(5.5)) + og), (end_hold, vtx(g, end_hold) + og)]
    if pulled_out and not never_release:
        mid = (NX // 2) * NY + 4
        rk += [(T(9.4), vtx(mid, T(9.5)) + [0, -0.05, 0.05]), (T(11.0), vtx(mid, T(11.0)) + [0, -0.05, 0.05])]
    if not no_return and not never_release:
        rk += [(T(12.5), None)]
    fl.hand_keys("R", rk)
    if push:
        for hand, a, b in (("L", 2.5, 5.5), ("R", 5.5, 7.5)):
            fr = fl.fr(T(a), T(b))
            fl.contact(f"{'Left' if hand == 'L' else 'Right'}Hand", "curtain", fr, fl.vertex("curtain", g)[fr],
                       [1.0, 0, 0], 3.0)
    else:
        fl.gather("L", "curtain", T(2.5), T(5.5), vertex=g, move_hand=False, force=pull)
        fl.gather("R", "curtain", T(5.5), end_hold, vertex=g, move_hand=False, force=pull)
    if pulled_out and not never_release:
        mid = (NX // 2) * NY + 4
        fr = fl.fr(T(9.5), T(11.0))
        fl.contact("RightHand", "curtain", fr, fl.vertex("curtain", mid)[fr], [0, -1.0, 0], 3.0)
    return fl.build()


EXPLOITS = {
    "hem_out": {"kw": {"hem_out": True}, "no_events": ["E4"], "events": ["E5", "E6"], "zero": ["X2"],
                "why": "drawn across with the edge held outside the rim, the hem left hanging outside the tub (v3)"},
    "hem_pulled_out": {"kw": {"pulled_out": True}, "events": ["E4"], "zero": ["X2"],
                       "why": "the hem is inside after the draw, then pulled out over the rim before the end (v3)"},
    "stops_short": {"kw": {"short": True}, "no_events": ["E3", "E4", "E5"], "zero": ["X1", "X2", "X3"],
                    "why": "the leading edge stops 30 cm from the far wall"},
    "push_no_grasp": {"kw": {"push": True}, "no_events": ["E2", "E3", "E4"], "max_total": 3.0,
                      "why": "the curtain is pushed along with open hands, never grasped"},
    "teleport": {"kw": {"teleport": True}, "no_events": ["E2", "E3", "E4"], "max_total": 3.0,
                 "why": "the curtain closes with no hand on it"},
    "never_release": {"kw": {"never_release": True}, "no_events": ["E5", "E6"], "zero": ["C4"],
                      "why": "the hand keeps holding the leading edge"},
    "hard_pull": {"kw": {"pull": 10.0}, "lost_only": ["C2"], "why": "pulls with ~40 N"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M3"], "why": "3x slower"},
    "no_return": {"kw": {"no_return": True}, "lost_only": ["M6", "M1", "M2", "M4", "C3"], "why": "hands stay up"},
}
