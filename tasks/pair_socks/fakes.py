"""pair_socks fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck pair_socks` from the buildable scene: the table, the chair, the emptied basket, the seated body) is
grafted with the PLANNED socks (extra/<sock>_verts: a coarse flattened tube per sock, 4 columns x 11 rows x 2 layers,
standing in for the planned a16_sock mesh: geometry only). success_log() is the scripted ideal under the planned
physics: the right hand lays sock a2 on its mate a1, the left hand holds the pair at the toes while the right turns
a1's cuff back over both; the same for b2 onto b1; the hands let go and go home. Keyword switches make the exploit
fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
SOCKS = ("sock_a1", "sock_b1", "sock_a2", "sock_b2")
L, W = 0.40, 0.09
US = np.array([-0.045, -0.015, 0.015, 0.045])
VS = np.round(np.arange(0.0, L + 1e-9, 0.04), 3)
BAND_V, FOLD_V = 0.34, 0.32


def model():
    u, v, lay = [], [], []
    for ly in (1, -1):
        for vv in VS:
            for uu in US:
                u.append(uu)
                v.append(vv)
                lay.append(ly)
    u, v, lay = np.array(u), np.array(v), np.array(lay)
    pick = lambda m: [int(i) for i in np.flatnonzero(m)]                    # noqa: E731
    return u, v, lay, {"toe": pick(v <= 0.04 + 1e-9), "band": pick(v >= BAND_V), "fold_row": pick(np.abs(v - FOLD_V) < 1e-9)}


def frame(c, yaw_deg):
    a = np.radians(yaw_deg)
    d = np.array([np.cos(a), np.sin(a), 0.0])                # cuff -> toe direction
    n = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.array([c[0], c[1], 0.0]), d, n


def flat(c, yaw, z0, dz=0.0):
    u, v, lay, _ = model()
    o, d, n = frame(c, yaw)
    return o + np.outer(L / 2 - v, d) + np.outer(u, n) + np.outer(z0 + 0.004 + dz + 0.003 * (lay > 0), [0, 0, 1])


def bundle(c, yaw, z0, wrap="both"):
    """The base sock (bottom) with its cuff band turned back over the stack (wrap 'both'), around itself only
    ('self'), or laid flat over the top sock without turning ('over'). Returns (base, top) vertex arrays."""
    u, v, lay, _ = model()
    base = flat(c, yaw, z0, 0.004)
    top = flat(c, yaw, z0, 0.010)
    o, d, n = frame(c, yaw)
    b = v >= BAND_V
    s = (v[b] - BAND_V) / (L - BAND_V)
    if wrap == "over":
        base[b, 2] = z0 + 0.004 + 0.016 + 0.003 * (lay[b] > 0)
        return base, top
    vv = BAND_V - 0.08 * s
    zt = z0 + 0.004 + (0.021 if wrap == "both" else 0.013)
    z = np.where(lay[b] > 0, zt, z0 + 0.004)
    base[b] = o + np.outer(L / 2 - vv, d) + np.outer(1.08 * u[b], n) + np.outer(z, [0, 0, 1])
    if wrap == "self":
        top = top + [0, 0, 0.012]
    return base, top


@lru_cache(maxsize=1)
def spec():
    s = yaml.safe_load((HERE / "task.yaml").read_text())
    return {o["name"]: o for o in s["scene"]["pending_objects"]}


@lru_cache(maxsize=1)
def rest():
    base = F.rest_log(HERE / "source" / "rest_log")
    zT = float(base.constants["table"]["z_top"])
    u, v, lay, ix = model()
    objs, extra = {}, {}
    for n in SOCKS:
        o = spec()[n]
        X = flat(o["on_table"], o["yaw_deg"], zT)
        const = {"kind": "cloth", "entity": n, "flex": n, "topology": "tube", "pair": o["params"]["pair"],
                 "colour": o["params"]["colour"], "length": L, "width": W, "mass": 0.020,
                 "u": u.tolist(), "v": v.tolist(), "layer": lay.tolist(), **ix,
                 "aabb": [[-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]}
        objs[n] = {"pos": X.mean(0).tolist(), "const": const}
        extra[f"{n}_verts"] = X.reshape(-1)
    return F.graft(base, objects=objs, extra=extra)


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def success_log(*, swap: bool = False, mismatch: bool = False, no_bundle: bool = False, wrap: str = "both",
                one_pair: bool = False, keep_holding: bool = False, drop: bool = False, fling: bool = False,
                teleport: bool = False, one_hand: bool = False, hang: bool = False, slow: float = 1.0,
                no_return: bool = False,
                duration_s: float = 60.0):
    """swap: the left hand carries and turns the cuffs, the right holds. mismatch: a2 onto b1 and b2 onto a1 (bundled
    across pairs). no_bundle: the pairs only lined up. wrap: 'over' (cuff laid over, not turned) | 'self' (turned around
    its own sock only). one_pair: pair b untouched. keep_holding: the holding hand stays on the last bundle. drop: b2
    falls off the table. fling: a2 carried in 0.12 s. teleport: no hand on any sock. one_hand: no hand holds the pair
    while the cuff is turned."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    A, Hd = ("L", "R") if swap else ("R", "L")                              # A carries / turns; Hd holds
    NA, NH = ("Left" if A == "L" else "Right"), ("Left" if Hd == "L" else "Right")
    fl = F.FakeLog(rest(), max(duration_s, T(20.0)))
    zT = float(fl.C["table"]["z_top"])
    u, v, lay, ix = model()
    Vs = {n: np.repeat(np.asarray(fl.extra[f"{n}_verts"][0], float).reshape(-1, 3)[None], fl.T, 0) for n in SOCKS}
    tipA, tipH = f"{NA}HandIndex4", f"{NH}HandIndex4"
    offA = fl.link_pos[0, fl.li(tipA)] - fl.hand_pose(A, 0.0)[0]
    offH = fl.link_pos[0, fl.li(tipH)] - fl.hand_pose(Hd, 0.0)[0]
    jobs = [("sock_a2", "sock_a1"), ("sock_b2", "sock_b1")]
    if mismatch:
        jobs = [("sock_a2", "sock_b1"), ("sock_b2", "sock_a1")]
    if one_pair:
        jobs = jobs[:1]
    cuff_i = int(np.flatnonzero((v == VS[-1]) & (lay > 0) & (u > 0))[0])
    t0 = T(0.5)
    tlast = t0
    for mover, base in jobs:
        om, ob = spec()[mover], spec()[base]
        ts = dict(reach=t0, pick=t0 + T(1.5), lay=t0 + T(3.5), rel=t0 + T(3.7), h0=t0 + T(4.5), c0=t0 + T(5.1),
                  c1=t0 + T(7.5), off=t0 + T(7.8))
        if fling:
            ts["lay"] = ts["pick"] + 0.12
        X0 = Vs[mover][0].copy()
        if drop and mover == "sock_b2":
            X1 = flat([0.30, -0.10], 30.0, -zT + 0.0) + [0, 0, 0.0]       # on the floor in front of the table
        else:
            X1 = flat(ob["on_table"], ob["yaw_deg"], zT, 0.006)
        # carry: the mover's cuff pinched, laid on its mate (an arc)
        fr = fl.fr(ts["pick"], ts["lay"])
        s = F.minjerk((fl.t[fr] - ts["pick"]) / max(ts["lay"] - ts["pick"], 1e-9))
        path = (1 - s)[:, None, None] * X0 + s[:, None, None] * X1 + (0.08 * np.sin(np.pi * s))[:, None, None] * [0, 0, 1]
        Vs[mover][fr] = path
        Vs[mover][fl.fr(ts["lay"])] = X1
        if not teleport:
            fl.hand_track(A, [(ts["reach"], None, None), (ts["pick"], X0[cuff_i] + [0, 0, 0.01] - offA, None)], arc=0.08)
            _, qa = fl.hand_pose(A, ts["pick"])
            fl.set_hand(A, path[:, cuff_i] + [0, 0, 0.01] - offA, qa, fr, scripted=True)
            fl.set_hand(A, X1[cuff_i] + [0, 0, 0.01] - offA, qa, fl.fr(ts["lay"]))
            fr2 = fl.fr(ts["pick"], ts["rel"])
            gp = Vs[mover][fr2, cuff_i]
            fl.contact(f"{NA}HandThumb3", mover, fr2, gp - [0, 0, 0.004], np.broadcast_to([0, 0, 1.0], (len(fr2), 3)), 1.0)
            fl.contact(f"{NA}HandIndex4", mover, fr2, gp + [0, 0, 0.004], np.broadcast_to([0, 0, -1.0], (len(fr2), 3)), 1.0)
        tlast = ts["rel"]
        if no_bundle or (drop and mover == "sock_b2"):
            t0 = ts["rel"] + T(0.3)
            continue
        # bundle: the holding hand on the toes, the turning hand takes the base sock's cuff and turns it back
        Xb0, Xt0 = flat(ob["on_table"], ob["yaw_deg"], zT, 0.0), X1
        Xb1, Xt1 = bundle(ob["on_table"], ob["yaw_deg"], zT, wrap)
        fr = fl.fr(ts["c0"], ts["c1"])
        s = F.minjerk((fl.t[fr] - ts["c0"]) / (ts["c1"] - ts["c0"]))[:, None, None]
        lift = 0.04 * np.sin(np.pi * s) * np.array([0, 0, 1.0])
        Vs[base][fr] = (1 - s) * Xb0 + s * Xb1 + lift * (v >= BAND_V)[None, :, None]
        Vs[mover][fr] = (1 - s) * Xt0 + s * Xt1
        Vs[base][fl.fr(ts["c1"])] = Xb1
        Vs[mover][fl.fr(ts["c1"])] = Xt1
        if hang and base == "sock_a1":                    # the pair bundled in the air, the toes hanging
            fh = fl.fr(ts["c0"] + T(0.5), ts["c0"] + T(1.5))
            Vs[base][fh[:, None], np.flatnonzero(v <= 0.08)[None, :], 2] = zT - 0.18
        if not teleport:
            toe = Xt0[ix["toe"]].mean(0) + [0, 0, 0.008]
            if not one_hand:
                fl.hand_track(Hd, [(ts["rel"] - T(0.4), None, None), (ts["h0"], toe - offH, None)], arc=0.06)
                fh = fl.fr(ts["h0"], ts["off"] + T(0.2) if not (keep_holding and (mover, base) == jobs[-1]) else 1e6)
                fl.contact(f"{NH}HandIndex3" if f"{NH}HandIndex3" in fl.links else tipH, mover, fh, toe,
                           np.broadcast_to([0, 0, -1.0], (len(fh), 3)), 2.0)
                fl.contact(f"{NH}HandMiddle3" if f"{NH}HandMiddle3" in fl.links else tipH, base, fh, toe - [0, 0, 0.006],
                           np.broadcast_to([0, 0, -1.0], (len(fh), 3)), 1.5)
            bi = int(np.flatnonzero((v == VS[-1]) & (lay > 0) & (u > 0))[0])
            fl.hand_track(A, [(ts["rel"], None, None), (ts["c0"], Xb0[bi] + [0, 0, 0.01] - offA, None)], arc=0.04)
            _, qa = fl.hand_pose(A, ts["c0"])
            gp = Vs[base][fr, bi]
            fl.set_hand(A, gp + [0, 0, 0.01] - offA, qa, fr, scripted=True)
            fl.set_hand(A, gp[-1] + [0, 0, 0.01] - offA, qa, fl.fr(ts["c1"]))
            fr3 = fl.fr(ts["c0"], ts["off"])
            gp3 = Vs[base][fr3, bi]
            fl.contact(f"{NA}HandThumb3", base, fr3, gp3 - [0, 0, 0.004], np.broadcast_to([0, 0, 1.0], (len(fr3), 3)), 1.0)
            fl.contact(f"{NA}HandIndex4", base, fr3, gp3 + [0, 0, 0.004], np.broadcast_to([0, 0, -1.0], (len(fr3), 3)), 1.0)
        tlast = ts["off"]
        t0 = ts["off"] + T(0.3)
    for n in SOCKS:
        fl.set_extra(f"{n}_verts", Vs[n].reshape(fl.T, -1))
    if not teleport and not no_return:
        fl.home(A, tlast + T(0.3), tlast + T(1.9))
        if not keep_holding:
            fl.home(Hd, tlast + T(0.6), tlast + T(2.2))
    return fl.build()


EXPLOITS = {
    "mismatched": {"kw": {"mismatch": True}, "no_events": ["E2", "E3", "E4", "E5", "E6"], "max_total": 25,
                   "why": "a white sock bundled with a grey one, twice (wrong pairs)"},
    "lined_up_only": {"kw": {"no_bundle": True}, "events": ["E2", "E4"], "no_events": ["E3", "E5", "E6"],
                      "zero": ["X2", "X4", "X5"], "why": "the pairs lined up, no cuff folded"},
    "cuff_laid_over": {"kw": {"wrap": "over"}, "events": ["E2", "E4"], "no_events": ["E3", "E5"],
                       "why": "the cuff laid flat over the other sock, not turned back around it"},
    "cuff_on_itself": {"kw": {"wrap": "self"}, "events": ["E2"], "no_events": ["E3", "E5"],
                       "why": "the cuff turned back around its own sock only, the mate outside it"},
    "one_pair": {"kw": {"one_pair": True}, "events": ["E2", "E3"], "no_events": ["E4", "E5", "E6"],
                 "zero": ["X3", "X4", "X5"], "why": "the second pair is left loose"},
    "never_let_go": {"kw": {"keep_holding": True}, "events": ["E5"], "no_events": ["E6"], "zero": ["X5"],
                     "why": "hole 9: the holding hand stays on the last bundle"},
    "dropped_sock": {"kw": {"drop": True}, "no_events": ["E4", "E5"], "zero": ["C3"],
                     "why": "a sock falls off the table and stays on the floor"},
    "flung": {"kw": {"fling": True}, "events": ["E5"], "lost_includes": ["C5"],
              "why": "a sock flung onto its mate in 0.12 s"},
    "teleported": {"kw": {"teleport": True}, "no_events": ["E1", "E2", "E3"], "max_total": 10,
                   "why": "the socks pair and bundle with no hand on them"},
    "no_holding_hand": {"kw": {"one_hand": True}, "events": ["E5"], "lost_includes": ["C1"],
                        "why": "the cuff turned with no hand holding the pair (manner)"},
    "bundled_in_air": {"kw": {"hang": True}, "events": ["E3", "E5", "E6"], "min_total": 95.0,
                       "why": "the toes hang 18 cm below the table top for 1 s while the pair is held"},
    "mirrored": {"kw": {"swap": True}, "events": ["E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                 "why": "the left hand carries and turns, the right holds (s.14.1)"},
    "slow": {"kw": {"slow": 2.6}, "lost_only": ["M3"], "why": "2.6x slower"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E7"], "why": "the hands stay"},
}
