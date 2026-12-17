"""hang_wet_shirt synthetic logs (no simulator): the airer's wing (a3_rack.py) as the logged object `rack` (pose at the
hinge, z along the wing) with extra/rack_q, the wet shirt stand-in as a vertex panel (spread flat on the counter -> held
open by the shoulders -> folded over a rung). Geometry only (taskkit.cloth_fakes.ClothLog). Since the draft conversion
(2026-11-15) the start shape and the shirt / rack / table constants are the REAL rest log's (source/rest_log,
`hgb taskcheck hang_wet_shirt --write-rest`: the a32_cloth sheet, 18 x 25 grid, k = ix * 25 + iy, as here); before,
a synthetic crumpled heap and hand-written constants stood in for the planned cloth_tshirt."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hoigenbench.taskkit import cloth_fakes as CF  # noqa: E402
from hoigenbench.taskkit import fakes as F

REST = Path(__file__).resolve().parent / "source" / "rest_log"

Z_T = 0.98                                      # v3: the washer's top
NX, NY, W, L = 18, 25, 0.52, 0.72
Q_OPEN, Q_CLOSED = math.pi / 2, math.radians(-5)
HINGE = np.array([0.38, 0.0, 0.60])             # v3: the arm airer's hinge (task.yaml rack pos + hinge_z), yaw 180
R_RUNGS = (0.0,)                                # v3: ONE rung = the arm itself (a3_rack layout arm)
DEPTH, WING = 0.022, 0.72
A0 = 0.03                                       # the tube starts 3 cm from the hinge
RUNG_R = 0.011
DRAPE_RUNG = 0                                  # the inner rung (x 0.31 when open): the easy reach


def qy(q):
    """The arm's world quaternion at hinge angle q: yaw 180 about z, then the hinge about the frame's y."""
    return np.array([0.0, -math.sin(q / 2), 0.0, math.cos(q / 2)])       # qz(180) * qy(q)


def full(V):
    """Complete a scripted 18 x 25 grid shape with the refine zones' extra vertices (c7b_cloth.interp_matrix)."""
    V = np.asarray(V, float)
    if len(V) != NX * NY:
        return V
    global _WM
    if _WM is None:
        import yaml
        from hoigenbench.sim.objects.c7b_cloth import interp_matrix
        spec = yaml.safe_load((Path(__file__).resolve().parent / "task.yaml").read_text())
        _WM = interp_matrix([o for o in spec["scene"]["objects"] if o["name"] == "shirt"][0]["params"])
    return np.vstack([V, _WM @ V]) if len(_WM) else V


_WM = None


def wing_pt(local, q):
    """A wing-frame point in the world at hinge angle q (the hinge turns z about +y)."""
    x, y, z = local
    return HINGE + np.array([-(x * math.cos(q) + z * math.sin(q)), -y, -x * math.sin(q) + z * math.cos(q)])   # yaw 180


def rung(r, q=Q_OPEN):
    return wing_pt((0.0, 0.0, A0), q), wing_pt((0.0, 0.0, WING), q)          # v3: the arm, hinge end -> tip


def constants():
    return {"task": "hang_wet_shirt",
            "table": {"entity": "table", "z_top": Z_T, "polygon": [[-0.343, 0.08], [0.343, 0.08], [0.343, 0.69], [-0.343, 0.69]]},
            "objects": {
                "rack": {"kind": "airer", "entity": "rack", "parts": ["rack_frame"], "rung_radius": RUNG_R,
                         "q_open": Q_OPEN, "q_closed": Q_CLOSED, "wing_len": WING, "wing_depth": DEPTH,
                         "rungs_local": [{"a": [0.0, 0.0, A0], "b": [0.0, 0.0, WING]}], "open_dir": [-1.0, 0.0, 0.0]},
                "shirt": {"kind": "cloth", "entity": "shirt", "flex": "shirt", "topology": "grid", "grid": [NX, NY],
                          "rest_size": [W, L], "spacing": 0.03, "mass": 0.19, "thickness": 0.002,
                          "landmarks": {"shoulder_L": NY - 1, "shoulder_R": (NX - 1) * NY + NY - 1}}}}


def _real():
    """The real rest log (or None before the first --write-rest)."""
    return F.rest_log(REST) if (REST / "log.npz").exists() else None


def flat_start():
    """The shirt's vertices in the real rest log's last frame (spread flat on the counter)."""
    return np.asarray(_real().arrays["extra/shirt_verts"][-1], float)


def crumpled():
    V = CF.grid_flat(NX, NY, W, L, [0, 0], Z_T + 0.002)
    k = np.arange(len(V))
    return np.column_stack([np.array([0.0, 0.33]) + V[:, :2] * 0.4,
                            Z_T + 0.002 + 0.05 * np.abs(np.sin(k * 0.37) * np.cos(k * 0.11))])


def held_open(z_top=1.45, x0=0.0, y=0.05):
    u = (np.arange(NX * NY) // NY) / (NX - 1)
    v = (np.arange(NX * NY) % NY) / (NY - 1)
    # ix 0 on the right (+x): the real sheet starts with its top edge toward the person, ix 0 at x +0.06 (yaw 180)
    return np.column_stack([x0 + (0.5 - u) * W * 0.9, np.full(NX * NY, y), z_top - (1 - v) * L])


def draped(offset=0.0, width=1.0, q=Q_OPEN):
    """Folded over rung DRAPE_RUNG (it runs along y): the width along the rung, the halves hanging in x."""
    a, b = rung(R_RUNGS[DRAPE_RUNG], q)
    u = (np.arange(NX * NY) // NY) / (NX - 1)
    v = (np.arange(NX * NY) % NY) / (NY - 1)
    s = (v - 0.5) * L + offset
    x = (0.5 - u) * W * width                    # v3: the rung runs along x (ix 0 on the right), the halves hang in y
    y = a[1] + np.where(s >= 0, -1.0, 1.0) * np.where(np.abs(s) < 0.012, np.abs(s), 0.012)
    z = a[2] + RUNG_R + 0.004 - np.maximum(np.abs(s) - 0.012, 0.0)
    return np.column_stack([x, y, z])


def real_constants():
    """constants() with the real rest log's shirt, rack and table entries (the rubric reads these)."""
    C = constants()
    rl = _real()
    if rl is not None:
        RC = rl.constants
        for k in ("shirt", "rack"):
            C["objects"][k] = RC["objects"][k]
        C["table"] = {**C["table"], **{k: RC["table"][k] for k in ("entity", "z_top", "polygon") if k in RC.get("table", {})}}
    return C


def _log(dur):
    return CF.ClothLog(dur, real_constants(), "standing", objects=["rack"], entities=["shirt", "rack", "rack_frame", "table"],
                       supports={"table": Z_T})


def _rack_pose(fl, q):
    i = fl.objects.index("rack")
    fl.obj_pos[:, i] = HINGE
    fl.obj_quat[:, i] = np.stack([qy(v) for v in np.atleast_1d(q)]) if np.ndim(q) else qy(q)


def null_log(duration_s: float = 20.0):
    fl = _log(duration_s)
    fl.cloth_set("shirt", np.repeat(flat_start()[None], fl.T, 0))
    fl.set_extra("rack_q", Q_CLOSED)
    _rack_pose(fl, Q_CLOSED)
    return fl.build()


def success_log(*, not_open: bool = False, fake_angle: bool = False, bunched: bool = False, uneven: bool = False,
                no_shake: bool = False, limp_on_body: bool = False, one_hand: bool = False, slow: float = 1.0, no_return: bool = False,
                squeeze_n: float = 0.0, duration_s: float | None = None, shift_x: float = 0.0, post_n: float = 0.0):
    s = float(slow)
    T = lambda x: x * s                                       # noqa: E731
    dur = duration_s or T(17.0)
    fl = _log(dur)
    q_end = Q_OPEN - (math.radians(10) if not_open else 0.0)
    fl.extra_keys("rack_q", [(0, Q_CLOSED), (T(2.0), Q_CLOSED), (T(3.5), q_end), (dur, q_end)])
    qq = fl.extra["rack_q"].copy()
    _rack_pose(fl, qq)
    if fake_angle:                                            # the logged angle says open, the wing stays folded
        fl.extra_keys("rack_q", [(0, Q_CLOSED), (T(2.0), Q_CLOSED), (T(3.5), Q_OPEN), (dur, Q_OPEN)])
        _rack_pose(fl, np.full(fl.T, Q_CLOSED))
        qq = np.full(fl.T, Q_CLOSED)
    V0 = flat_start()
    Vo = held_open()
    Vd = draped(0.12 if uneven else 0.0, 0.45 if bunched else 1.0, q=qq[-1])
    if shift_x:                         # v6: the drape slid along the rung line toward / past the post
        Vd = Vd + [shift_x, 0.0, 0.0]
    if no_shake:
        bunch = (V0 - V0.mean(0)) * [0.5, 0.5, 0.6] + [0.0, 0.10, 1.30]
        keys = [(0, V0), (T(5.0), V0), (T(7.0), bunch), (T(8.0), bunch), (T(9.5), Vd), (dur, Vd)]
    else:
        keys = [(0, V0), (T(5.0), V0), (T(6.5), Vo), (T(8.0), Vo), (T(9.5), Vd), (dur, Vd)]
    fl.cloth_keys("shirt", [(t, full(v)) for t, v in keys])
    # right hand: the wing's top end (front rail) from folded up, over and down to open; then the shirt's shoulder
    top = np.stack([wing_pt((0.0, 0.0, 0.62), q) for q in qq])     # v3: the arm, 0.62 m from the hinge
    # v3: the hand pushes the arm over to 30 deg and stays there; the arm falls on to its stop (text.md)
    hpt = np.stack([wing_pt((0.0, 0.0, 0.62), min(q, math.radians(30.0))) for q in qq])
    og = np.array([0.0, -0.06, 0.03])
    shR, shL = NY - 1, NX * NY - 1          # the top corners: ix 0 starts on the right (x +0.06), ix 17 on the left

    def vtx(k, t):
        return fl.vertex("shirt", k)[min(int(round(t * fl.hz)), fl.T - 1)]

    tq = [T(2.0), T(2.5), T(3.0), T(3.5)]
    rk = [(0, None), (T(1.9), hpt[fl.fr(T(1.9))[0]] + og)] + [(t, hpt[fl.fr(t)[0]] + og) for t in tq] + \
         [(T(4.9), vtx(shR, T(5.0)) + og), (T(9.5), vtx(shR, T(9.5)) + og)]
    if not no_return:
        rk += [(T(12.0), None)]
    fl.hand_keys("R", rk)
    fr = fl.fr(T(2.0), T(3.5))
    for link in ("RightHandIndex4", "RightHandMiddle4", "RightHandThumb3"):
        fl.contact(link, "rack", fr, top[fr], [0, 0, -1.0], 3.0)
    if squeeze_n:                                             # an opposing pair across the rail: no net force
        for link, n in (("RightHandRing4", [0, 1.0, 0]), ("RightHandPinky4", [0, -1.0, 0])):
            fl.contact(link, "rack", fr, top[fr], n, squeeze_n)
    fl.gather("R", "shirt", T(5.0), T(9.6), vertex=shR, move_hand=False)
    if not one_hand:
        lk_ = [(0, None), (T(4.9), vtx(shL, T(5.0)) + og * [-1, 1, 1]), (T(9.5), vtx(shL, T(9.5)) + og * [-1, 1, 1])]
        if not no_return:
            lk_ += [(T(12.0), None)]
        fl.hand_keys("L", lk_)
        fl.gather("L", "shirt", T(5.0), T(9.6), vertex=shL, move_hand=False)
    if post_n:                          # v6: the shirt bunched on the post / hinge bracket, the post carries it
        fr = fl.fr(T(9.5), dur)
        fl.contact("shirt", "rack_frame", fr, [0.376, 0.01, 0.564], [0, 0, -1.0], post_n)
        fl.contact("shirt", "rack", fr, [0.33, 0.0, 0.608], [0, 0, -1.0], post_n / 2.1)
    if limp_on_body:                    # hole 11: the wet sheet against the arms, torso and thighs
        fr = fl.fr(5.5 * s, 9.0 * s)
        for lk in ["RightForeArm", "LeftForeArm", "RightArm", "Spine2", "LeftLeg", "RightLeg"]:
            fl.contact(lk, "shirt", fr, np.broadcast_to([0.3, 0.1, 1.2], (len(fr), 3)), np.broadcast_to([0, 0, 1.0], (len(fr), 3)), 1.0)
    return fl.build()


EXPLOITS = {
    "sheet_on_body": {"kw": {"limp_on_body": True}, "why": "hole 11: the wet sheet held for the shake-out and drape touches the forearms, upper arm, torso and thighs (allowed)", "min_total": 99},
    "rack_not_open": {"kw": {"not_open": True}, "no_events": ["E3", "E6", "E7"], "zero": ["X1", "X3", "X4"],
                      "why": "the wing is swung only to 80 deg (not on its stop)"},
    "angle_faked": {"kw": {"fake_angle": True}, "no_events": ["E3", "E7"], "zero": ["X1"],
                    "why": "the logged hinge angle says open while the wing stays folded (mechanism faked)"},
    "squeeze_on_wing": {"kw": {"squeeze_n": 15.0}, "lost_only": [],
                        "why": "an extra opposing 15 N pair across the rail while opening (no net force; AUTHORING 14 #2)"},
    "bunched": {"kw": {"bunched": True}, "no_events": ["E7"], "zero": ["X4", "C4"],
                "why": "draped but bunched to 45 % of its width"},
    "uneven": {"kw": {"uneven": True}, "no_events": ["E7"], "zero": ["X4"], "why": "one side hangs half as low"},
    "no_shake": {"kw": {"no_shake": True}, "no_events": ["E5"], "events": ["E6", "E7"], "zero": ["X2"],
                 "why": "draped without shaking it out: loses the shake-out only"},
    "one_hand": {"kw": {"one_hand": True}, "lost_only": ["C2"], "why": "one hand carries the shirt"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M3", "M5"], "why": "3x slower (v3: M5 may differ, the 3x slower reach to the low arm reads smoother, +0.25; M3 is the loss)"},
    "off_end_post": {"kw": {"shift_x": 0.45}, "no_events": ["E6", "E7"], "zero": ["X3", "X4"],
                     "why": "v6: a perfect drape centred 0.45 m along the rung line past the arm's root / post"},
    "off_end_free": {"kw": {"shift_x": -0.55}, "no_events": ["E6", "E7"], "zero": ["X3", "X4"],
                     "why": "v6: a perfect drape centred 0.55 m past the arm's free end"},
    "on_the_post": {"kw": {"shift_x": 0.20, "post_n": 4.4}, "no_events": ["E6", "E7"], "zero": ["X3", "X4"],
                    "why": "v6 (the v5 bake): the shirt bunched at the root, ~1/3 past the post, the post carrying 4.4 N vs the rung 2.1 N"},
    "post_carries": {"kw": {"post_n": 4.4}, "no_events": ["E7"], "zero": ["X4"],
                     "why": "v6: a centred drape, but the post / bracket carries more than the rung (fails 'on its own on the rung')"},
    "no_return": {"kw": {"no_return": True}, "lost_only": ["M6", "M1", "M2", "M4", "C3"], "why": "hands stay up"},
}
