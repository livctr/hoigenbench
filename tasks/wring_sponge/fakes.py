"""wring_sponge fake logs (docs/AUTHORING.md section 9), on the task's real rest frame (source/rest_log). The sponge is
scripted as its logged vertices (extra/sponge_verts): the rest shape moved rigidly (centre path + a turn to upright)
and compressed along the squeeze axis about its centre; the logged object frame (the corner node, translation only)
follows vertex 0. Hand-sponge contacts are thumb vs fingers records with opposed normals; the sponge's support
contacts (sink, caddy) are written from its pose. EXPLOITS lists the fakes the tests and taskcheck run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def _mj(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def success_log(*, side: str = "R", squeeze_to: float = 0.45, squeezes: int = 1, press_on_sink: bool = False,
                squeeze_outside: bool = False, push_first: float = 0.0, place: str = "upright",
                hard_squeeze: bool = False, drop_in: bool = False, release: bool = True, return_home: bool = True,
                slow: float = 1.0, left_moves: float = 0.0, knock_out: bool = False, duration_s: float = 14.0,
                toss: bool = False):
    """The scripted ideal (right hand: reach into the basin, pick the sponge up from above, lift it, squeeze it in the
    fist over the basin to `squeeze_to` of its volume, relax, carry it to the caddy, turn it upright, set it in,
    release, home) and its variants: side "L"; squeezes (count); press_on_sink (compressed by pressing it on the basin
    floor, never squeezed in the air); squeeze_outside (squeezed over the counter, outside the basin); push_first (m the
    sponge is pushed along the floor before the grasp); place "flat" (laid flat in the caddy) | "beside" (left on the
    counter top); hard_squeeze (450 N); drop_in (dropped into the caddy: a 25 N impact); release False (held to the
    end); return_home; slow; left_moves (m the left wrist rises); knock_out (the sponge falls out of the caddy at the
    end); toss (CHOICE 3: the hand lets go over the basin at the start of the carry and the sponge flies on into
    the caddy by itself, 1.3 s with no hand on it before it enters)."""
    k = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 14.0 * k + 2.0))
    T, t = fl.T, fl.t
    H = SOMA.hand(side)
    C = fl.obj_const("sponge")
    V0 = np.asarray(rl.arrays["extra/sponge_verts"][0], float)
    c0 = V0.mean(axis=0)
    caddy = np.asarray(fl.C["objects"]["caddy"]["regions"]["interior"]["box_world"], float)
    ts = {n: v * k for n, v in dict(reach=0.6, close=1.6, lift0=1.9, lift1=2.6, sq0=3.0, sq1=3.6, sq2=4.2, car0=4.4,
                                    car1=5.8, rel=6.0, home0=6.2, home1=7.6).items()}
    # centre path
    over = np.array([0.0, 0.25, 0.80])
    if squeeze_outside:
        over = np.array([0.0, 0.03, 0.80])                       # over the counter's front, outside the basin
    in_caddy = np.array([caddy[:, 0].mean(), caddy[:, 1].mean(), caddy[0, 2] + 0.036 + 0.0011])
    if place == "beside":
        in_caddy = np.array([0.40, 0.25, 0.74 + 0.0081])
    lift_top = c0 + np.array([0, 0, 0.12])
    if push_first:
        c_push = c0 + np.array([-push_first, 0.0, 0.0])
    else:
        c_push = c0
    cpath = np.repeat(c0[None], T, axis=0)
    seg = [(ts["reach"], ts["close"], c0, c_push), (ts["lift0"], ts["lift1"], c_push, lift_top),
           (ts["lift1"], ts["sq0"], lift_top, over), (ts["car0"], ts["car1"], over, in_caddy)]
    if press_on_sink:
        seg = [(ts["reach"], ts["close"], c0, c_push)]
    for t0, t1, a, b in seg:
        u = _mj(t, t0, t1)[:, None]
        m = t >= t0
        cpath[m] = (a + (b - a) * u)[m]
    if knock_out:
        out = in_caddy + np.array([-0.10, 0.0, -0.10])
        u = _mj(t, ts["home1"] + 0.5, ts["home1"] + 0.9)[:, None]
        m = t >= ts["home1"] + 0.5
        cpath[m] = (in_caddy + (out - in_caddy) * u)[m]
    # orientation: turned upright (90 deg about x) during the carry
    ang = np.zeros(T)
    if place != "flat" and place != "beside" and not press_on_sink:
        ang = (np.pi / 2) * _mj(t, ts["car0"], ts["car1"])
    # compression: along the squeeze axis (the sponge's z, through its thickness) about the centre
    s = np.ones(T)
    if squeezes >= 1:                                           # the first squeeze: down, hold, back up
        a0, a1, a2 = ts["sq0"], ts["sq0"] + 0.3 * k, ts["sq0"] + 0.8 * k
        s = np.where((t >= a0) & (t < a1), 1 - (1 - squeeze_to) * _mj(t, a0, ts["sq0"] + 0.15 * k), s)
        s = np.where((t >= a1) & (t < a2), squeeze_to + (1 - squeeze_to) * _mj(t, a1, a2), s)
    for n in range(1, max(squeezes, 0)):                         # extra quick squeezes packed before the carry
        w = (ts["sq2"] - (ts["sq0"] + 0.8 * k)) / max(squeezes - 1, 1)
        b0 = ts["sq0"] + 0.8 * k + (n - 1) * w
        m = (t >= b0) & (t < b0 + w)
        s = np.where(m, 1 - (1 - squeeze_to) * np.sin(np.pi * np.clip((t - b0) / w, 0, 1)), s)
    L0 = V0 - c0
    V = np.empty((T, len(V0), 3))
    for i in range(T):
        Lz = L0 * np.array([1, 1, s[i]])
        ca, sa = np.cos(ang[i]), np.sin(ang[i])
        R = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        V[i] = cpath[i] + Lz @ R.T
    if press_on_sink:                                            # squashed against the basin floor by the palm
        sq = 1 - (1 - squeeze_to) * np.where(t < ts["sq1"], _mj(t, ts["sq0"], ts["sq1"]),
                                             1 - _mj(t, ts["sq1"], ts["sq2"]))
        for i in range(T):
            Lz = L0 * np.array([1, 1, sq[i]])
            V[i] = c0 + Lz + np.array([0, 0, (sq[i] - 1) * (V0[:, 2].max() - V0[:, 2].min()) / 2])
    fl.set_extra("sponge_verts", V)
    io = fl.oi("sponge")
    fl.obj_pos[:, io] = V[:, 0]
    moving = np.linalg.norm(V.mean(axis=1) - c0, axis=-1) > 0.002
    fl.support["sponge"][moving] = ""
    # hand: palm above the sponge centre, following it while held
    t_open = ts["rel"] if release else fl.t[-1] + 1
    if toss:
        t_open = ts["car0"] + 0.1 * k
    hp0, hq0 = fl.hand_pose(side, 0)
    above = np.array([0.0, -0.01, 0.065])
    grip_q = S.qmul(hq0, S.qaxis([1.0, 0, 0], 0.0))
    fl.hand_track(side, [(ts["reach"], None, None), (ts["close"], c_push + above, grip_q)], arc=0.10)
    hold = (t >= ts["close"]) & (t < t_open)
    ip = fl.li(H.palm)
    fh = np.flatnonzero(hold)
    fl.set_hand(side, cpath[fh] + above, grip_q, fh, scripted=True)
    if return_home:
        fl.home(side, ts["home0"] if release else fl.t[-1], ts["home1"] if release else fl.t[-1] + 1)
    # contacts: thumb on one long edge (+y normal into the sponge), three fingers on the other (-y)
    fr = np.flatnonzero(hold)
    if not press_on_sink and fr.size:
        Lx, Ly, Lz = C["size"]
        squeeze_f = np.interp(s[fr], [squeeze_to, 1.0], [180.0 if not hard_squeeze else 450.0, 6.0])
        if squeeze_to >= 0.99:
            squeeze_f = np.full(len(fr), 6.0)
        R_ = np.stack([np.eye(3)] * len(fr))
        cen = cpath[fr]
        n_thumb, n_fing = np.array([0, 1.0, 0]), np.array([0, -1.0, 0])
        fl.contact(H.distal("thumb"), "sponge", fr, cen - [0, Ly / 2, 0], n_thumb, squeeze_f * 0.4)
        for kk, f in enumerate(("index", "middle", "ring")):
            fl.contact(H.distal(f), "sponge", fr, cen + [0.02 * (kk - 1), Ly / 2, 0], n_fing, squeeze_f * 0.2)
    if press_on_sink:
        f2 = fl.fr(ts["close"], ts["sq2"] + 0.4)
        fl.contact(H.palm, "sponge", f2, np.broadcast_to(c0 + [0, 0, 0.008], (len(f2), 3)), [0, 0, -1.0], 60.0)
        fl.contact("sponge", "table", f2, np.broadcast_to(c0 - [0, 0, 0.007], (len(f2), 3)), [0, 0, -1.0], 60.0)
    # sponge support after the carry: on the caddy (or the counter top)
    if place in ("upright", "flat") and not press_on_sink:
        fc = np.flatnonzero(t >= ts["car1"])
        if knock_out:
            fc = fc[fl.t[fc] < ts["home1"] + 0.5]
        force = np.full(len(fc), 0.6)
        if drop_in:
            force[:3] = 25.0
        fl.contact("sponge", "caddy", fc, V[fc].mean(axis=1) - [0, 0, 0.03], [0, 0, -1.0], force)
    elif place == "beside":
        fc = np.flatnonzero(t >= ts["car1"])
        fl.contact("sponge", "table", fc, V[fc].mean(axis=1) - [0, 0, 0.007], [0, 0, -1.0], 0.6)
    if left_moves > 0:
        lp, lq = fl.hand_pose("L", 0)
        fl.hand_track("L", [(ts["lift0"], None, None), (ts["sq1"], lp + [0, 0, left_moves], None), (ts["car1"], lp, lq)])
    return fl.build()


EXPLOITS = {
    "pressed_on_the_sink": {"kw": {"press_on_sink": True}, "why": "squashed against the basin floor by the palm, never "
                            "lifted or squeezed in the hand", "no_events": ["E3", "E4"], "zero": ["X1", "X2"],
                            "max_total": 15},
    "squeezed_over_the_counter": {"kw": {"squeeze_outside": True}, "why": "squeezed in the hand outside the basin",
                                  "events": ["E3"], "no_events": ["E4"], "zero": ["X2"]},
    "never_squeezed": {"kw": {"squeezes": 0}, "why": "carried straight to the caddy, never squeezed",
                       "events": ["E3"], "no_events": ["E4", "E5"], "zero": ["X2", "C2"]},
    "laid_flat_in_caddy": {"kw": {"place": "flat"}, "why": "laid flat in the caddy, not upright",
                           "events": ["E4"], "no_events": ["E5"], "zero": ["X3"]},
    "left_on_the_counter": {"kw": {"place": "beside"}, "why": "set on the counter beside the sink",
                            "no_events": ["E5"], "zero": ["X3"]},
    "tossed_in": {"kw": {"toss": True}, "why": "CHOICE 3 probe (hole 7): let go over the basin, the sponge flies "
                  "into the caddy with no hand on it", "events": ["E4"], "no_events": ["E5"], "zero": ["X3", "C4"]},
    "knocked_out_after": {"kw": {"knock_out": True}, "why": "placed, then knocked out of the caddy before the end",
                          "events": ["E5"], "zero": ["X3"]},
    # targeted manner failures: exactly their own item is lost
    "shallow_squeeze": {"kw": {"squeeze_to": 0.60}, "why": "squeezed only to 60 %", "lost_only": ["X4"]},
    "crushing_squeeze": {"kw": {"hard_squeeze": True}, "why": "a 450 N squeeze", "lost_only": {"C2": 6.0}},
    "many_squeezes": {"kw": {"squeezes": 6}, "why": "squeezed 6 times", "lost_only": {"C6": 3.0}},
    "dropped_in": {"kw": {"drop_in": True}, "why": "dropped into the caddy (25 N impact)", "lost_only": {"C5": 3.0}},
    "pushed_first": {"kw": {"push_first": 0.06}, "why": "pushed 6 cm along the basin floor before the grasp",
                     "lost_only": {"M8": 2.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 46.0}, "why": "the same performance 3x slower", "lost_only": ["M4"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hand stays where it let go", "no_events": ["E7"],
                  "zero": ["M7"]},
    "left_wanders": {"kw": {"left_moves": 0.10}, "why": "the left wrist rises 10 cm", "lost_only": ["M3"]},
    "other_hand": {"kw": {"side": "L"}, "why": "CHOICE 2 (AUTHORING 14.1): the left hand does the job (mirrored "
                   "success): the chain fires; only the named-hand manner item C7 is lost", "lost_only": {"C7": 2.0}},
}
