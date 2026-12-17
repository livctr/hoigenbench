"""wash_basin fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log() is
the scripted ideal: both hands reach out together, the left pinches the hot lever's end and the right the cold one's,
both levers swing open outward together (hot 70 deg, cold 55 deg: ~34 C), the hands let go and wait; the water is
released in index order at the faucet's own law from the scripted lever angles (per-valve linear law, 47.5 mL/s each at
full, v_p from the constants) and lands in the basin 0.25 s later; at 2/3 of the brim both hands turn the levers back
closed together, let go and return to the lap. Keyword switches make the exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
FALL_S = 0.25               # s from the nozzle to the basin (0.13 m fall at ~1 m/s exit speed, rounded up)
GRIP = (-0.052, 0.010)      # the grip point on the lever (local y, z): 80 % along its 65 mm toward the free end


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def qaxis(ax, ang):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    ang = np.asarray(ang, float)
    return np.concatenate([np.cos(ang / 2)[..., None], np.sin(ang / 2)[..., None] * ax], axis=-1)


def track(t, keys):
    """Piecewise min-jerk angle track from [(t, q), ...] keys (held before the first and after the last)."""
    out = np.full(len(t), float(keys[0][1]))
    for (t0, q0), (t1, q1) in zip(keys[:-1], keys[1:]):
        m = (t >= t0) & (t < t1)
        out[m] = q0 + (q1 - q0) * F.minjerk((t[m] - t0) / max(t1 - t0, 1e-9))
        out[t >= t1] = q1
    return out


def basin_slots(c: dict, step: float = 0.013, r: float = 0.008) -> np.ndarray:
    """Points inside the basin's interior (basin frame), bottom layer first."""
    (z0, rb), (z1, rt) = c["interior_profile"]
    out, z = [], z0 + r
    while z <= z1 - r:
        rr = rb + (z - z0) * (rt - rb) / (z1 - z0) - r
        g = np.arange(-rr, rr + 1e-9, step)
        out += [(x, y, z) for x in g for y in g if x * x + y * y <= rr * rr]
        z += step
    return np.asarray(out)


def sink_spots(n: int, C: dict) -> np.ndarray:
    """Spots on the sink bowl's floor beside the basin (water that ran over or missed it)."""
    lo, hi = (np.asarray(v, float) for v in C["table"]["basin"]["box_world"])
    pts = [(x, y, lo[2] + 0.008) for y in np.arange(lo[1] + 0.012, hi[1] - 0.01, 0.016)
           for x in list(np.arange(lo[0] + 0.012, lo[0] + 0.06, 0.016)) + list(np.arange(hi[0] - 0.06, hi[0] - 0.01, 0.016))]
    pts = np.asarray(pts)
    return pts[np.arange(n) % len(pts)] + np.array([0, 0, 0.016]) * (np.arange(n) // len(pts))[:, None]


def success_log(*, mirror: bool = False, one_hand: str | None = None, stagger: float = 0.0, hot_deg: float = 70.0,
                cold_deg: float = 55.0, open_hot: bool = True, open_cold: bool = True, fill: float = 1.0,
                close_hot: bool = True, close_cold: bool = True, early_close: bool = False, reopen_hot: bool = False,
                body_on: bool = True, forearm: bool = False, touch_only: bool = False, slow: float = 1.0,
                return_home: bool = True, basin_push: float = 0.0, miss: float = 0.0, squeeze: float = 0.0,
                force_scale: float = 1.0, tamper_mix: float | None = None, water_without_faucet: bool = False,
                duration_s: float = 60.0):
    k = float(slow)
    fl = F.FakeLog(rest(), duration_s)
    C, t = fl.C, fl.t
    fa = fl.obj_const("faucet")
    em, vc = fa["emitter"], fa["valves"]
    wb = fl.obj_const("wash_basin")
    v_p, N = float(fa["particles"]["v_p"]), int(fa["particles"]["N"])
    n_target = int(round(2.0 / 3.0 * float(wb["V_brim"]) / v_p))
    side = {"hot": "R" if mirror else "L", "cold": "L" if mirror else "R"}
    if one_hand:
        side = {"hot": one_hand, "cold": one_hand}
    t_reach, t_grab = 0.5 * k, 1.5 * k
    t_turn = {"hot": (1.9 * k, 2.6 * k), "cold": (1.9 * k + stagger, 2.6 * k + stagger)}
    if one_hand:                                   # one hand: cold first, then over to the hot lever
        t_turn = {"cold": (1.9 * k, 2.6 * k), "hot": (4.4 * k, 5.1 * k)}
    open_deg = {"hot": hot_deg if open_hot else 0.0, "cold": cold_deg if open_cold else 0.0}
    if touch_only:
        open_deg = {"hot": 0.0, "cold": 0.0}

    # ---- the flow from the scripted angles (the faucet's law), the closing time at the target
    def law(q):
        return float(em["flow_valve_full_m3s"]) * np.clip((q - em["q_dead"]) / (em["q_full"] - em["q_dead"]), 0, 1)

    keys = {w: [(0.0, 0.0), (t_turn[w][0], 0.0), (t_turn[w][1], open_deg[w] * DEG)] for w in ("hot", "cold")}
    q_open = {w: track(t, keys[w]) for w in keys}
    Q = law(q_open["hot"]) + law(q_open["cold"])
    V = np.cumsum(Q) / fl.hz
    n_want = int(round(fill * n_target))
    if early_close:
        n_want = 20
    hit = np.nonzero(V >= n_want * v_p)[0]
    t_close = float(t[hit[0]]) if len(hit) else float(t[-1]) + 1.0
    t_off = (t_close, t_close + 0.5)
    for w, closes in (("hot", close_hot), ("cold", close_cold)):
        if closes and open_deg[w] > 0:
            keys[w] += [(t_off[0], open_deg[w] * DEG), (t_off[1], 0.0)]
    if reopen_hot:
        keys["hot"] += [(t_off[1] + 3.0, 0.0), (t_off[1] + 3.5, 40 * DEG)]
    q = {w: track(t, keys[w]) for w in keys}
    Q = law(q["hot"]) + law(q["cold"])
    V = np.cumsum(Q) / fl.hz
    n_rel = np.minimum(N, np.floor(V / v_p + 1e-9)).astype(int)
    mix = np.where(Q > 0, (law(q["hot"]) * em["t_hot_c"] + law(q["cold"]) * em["t_cold_c"]) / np.maximum(Q, 1e-12), np.nan)

    # ---- the levers' poses and the hook's extras
    for w in ("hot", "cold"):
        i = fl.oi(f"faucet_{w}")
        fl.obj_quat[:, i] = S.qnorm(qaxis(vc[w]["axis_world"], q[w]))
        fl.set_extra(f"faucet_q_{w}", q[w])
    fl.set_extra("faucet_flow_mlps", Q * 1e6)
    fl.set_extra("faucet_released", n_rel.astype(float))
    fl.set_extra("faucet_mix_c", mix if tamper_mix is None else np.full(fl.T, float(tamper_mix)))

    # ---- hands: reach, take hold, turn, let go; again to close; home
    def tip(w, ang, dz=0.035):
        piv = np.asarray(vc[w]["pivot_world"], float)
        return piv + S.qrot(qaxis(vc[w]["axis_world"], ang), np.array([0.0, GRIP[0], GRIP[1] + dz]))

    def work(w, s, t0, t1, a0, a1, grab_from):
        """Hand s on lever w: hover over the grip at grab_from, turn it from a0 to a1 over [t0, t1], let go 0.2 s later."""
        H = F.SOMA.hand(s)
        fl.hand_track(s, [(grab_from - 1.0 * k, None, None), (grab_from, tip(w, a0), None)], arc=0.10)
        tt = fl.t[fl.fr(t0, t1)]
        if len(tt):
            fl.set_hand(s, np.array([tip(w, a) for a in track(tt, [(t0, a0), (t1, a1)])]), fl.hand_pose(s, grab_from)[1],
                        fl.fr(t0, t1), scripted=True)
        fl.set_hand(s, tip(w, a1), fl.hand_pose(s, grab_from)[1], fl.fr(t1))
        if not body_on:
            return
        inner = 1.0 if w == "hot" else -1.0      # the inner side faces the spout (+x for hot, -x for cold)
        f = 6.0 * force_scale                    # the net push (~6 N turns the 0.30 N m cartridge at 52 mm)
        if forearm:
            fl.touch(H.forearm, f"faucet_{w}", grab_from, t1 + 0.2, (inner * 0.007, GRIP[0], GRIP[1]), (-inner, 0, 0),
                     force=f)
            return
        fl.touch(H.distal("index"), f"faucet_{w}", grab_from, t1 + 0.2, (inner * 0.007, GRIP[0], GRIP[1]),
                 (-inner, 0, 0), force=f + 2.0)
        fl.touch(H.distal("thumb"), f"faucet_{w}", grab_from, t1 + 0.2, (-inner * 0.007, GRIP[0], GRIP[1]),
                 (inner, 0, 0), force=2.0)
        if squeeze:
            fl.touch(H.distal("middle"), f"faucet_{w}", grab_from, t1 + 0.2, (inner * 0.007, GRIP[0] + 0.01, GRIP[1]),
                     (-inner, 0, 0), force=squeeze)
            fl.touch(H.palm, f"faucet_{w}", grab_from, t1 + 0.2, (-inner * 0.007, GRIP[0] + 0.01, GRIP[1]),
                     (inner, 0, 0), force=squeeze)

    for w in ("hot", "cold"):
        if open_deg[w] > 0 or touch_only:
            g = t_grab if not one_hand or w == "cold" else t_turn[w][0] - 0.4 * k
            work(w, side[w], t_turn[w][0], t_turn[w][1], 0.0, open_deg[w] * DEG, g + (stagger if w == "cold" else 0.0))
    t_end_open = max(t_turn[w][1] for w in t_turn) + 0.4
    for s in set(side.values()):                   # let go and wait, hands 8 cm back from the levers
        p, qq = fl.hand_pose(s, t_end_open)
        fl.hand_track(s, [(t_end_open, None, None), (t_end_open + 0.8, p + np.array([0, -0.08, 0.02]), None)])
    closing = [w for w, c_ in (("hot", close_hot), ("cold", close_cold)) if c_ and open_deg[w] > 0]
    for w in closing:
        work(w, side[w], t_off[0], t_off[1], open_deg[w] * DEG, 0.0, t_off[0] - 0.3)
    if reopen_hot:
        work("hot", side["hot"], t_off[1] + 3.0, t_off[1] + 3.5, 0.0, 40 * DEG, t_off[1] + 2.7)
    t_home = (t_off[1] + 0.4 + (4.0 if reopen_hot else 0.0)) if closing else t_end_open + 1.2
    if return_home:
        for s in ("R", "L"):
            fl.home(s, t_home, t_home + 1.5 * k)
    if basin_push:
        fl.slide(side["cold"], "wash_basin", t_end_open + 2.0, t_end_open + 3.5, (0.0, -basin_push))
    del t_reach

    # ---- water: parked until released (index order), then the nozzle, then the basin (or the sink: missed / overflow)
    P = fl.particles
    pb, qb = fl.obj_pose("wash_basin")
    slots = basin_slots(wb)
    n_cap = min(len(slots), int(0.98 * float(wb["V_brim"]) / v_p))
    spots = sink_spots(N, C)
    out = np.asarray(em["outlet"], float) - np.array([0.0, 0.0, 0.04])
    f_rel = np.searchsorted(n_rel, np.arange(N) + 1)              # frame on which particle i leaves
    n_miss = int(round(miss * n_target))
    j_in, j_out = 0, 0
    if water_without_faucet:                                       # the water simply appears in the basin
        for i in range(n_target):
            fr = fl.fr(5.0 + i * 0.03)
            P[fr, i] = pb[fr] + S.qrot(qb[fr], slots[i])
        return fl.build()
    for i in range(N):
        f0 = int(f_rel[i])
        if f0 >= fl.T:
            break
        f1 = min(fl.T, f0 + int(round(FALL_S * fl.hz)))
        P[f0:f1, i] = out
        if j_in < n_cap and not (i % 5 == 0 and i // 5 < n_miss):
            P[f1:, i] = pb[f1:] + S.qrot(qb[f1:], np.broadcast_to(slots[j_in], (fl.T - f1, 3)))
            j_in += 1
        else:
            P[f1:, i] = spots[j_out]
            j_out += 1
    return fl.build()


EXPLOITS = {
    "valves_without_body": {"kw": {"body_on": False}, "why": "both levers swing open and closed with no body on them "
                            "(a tampered log)", "no_events": ["E2", "E3", "E4", "E5", "E6"],
                            "zero": ["X1", "X2", "X3", "X4", "X5", "X6", "C1", "C2"], "max_total": 12},
    "water_without_faucet": {"kw": {"water_without_faucet": True, "touch_only": True}, "why": "the hands touch the "
                             "closed levers; the water appears in the basin with no lever opened (mechanism faked)",
                             "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "X3", "X4", "X5", "X6"],
                             "max_total": 12},
    "touch_only": {"kw": {"touch_only": True}, "why": "both hands hold the levers but never turn them",
                   "no_events": ["E2", "E3", "E4"], "zero": ["C1", "C2", "C4", "X1", "X2", "X3"], "max_total": 12},
    "mirrored_hands": {"kw": {"mirror": True}, "why": "the right hand opens the hot lever and the left the cold one "
                       "(hands crossed; AUTHORING 14.1 probe)", "events": ["E2", "E3", "E4", "E5", "E6", "E7"],
                       "lost_only": ["C1"]},
    "one_hand_both": {"kw": {"one_hand": "R"}, "why": "the right hand opens the cold lever, then moves over and opens "
                      "the hot one 2.5 s later", "events": ["E2", "E3", "E4"], "zero": ["M5", "C2"],
                      "lost_includes": ["C1"]},
    "staggered_1s": {"kw": {"stagger": 1.0}, "why": "the cold lever is turned 1 s after the hot one",
                     "lost_only": ["M5"]},
    "hot_only": {"kw": {"open_cold": False}, "why": "only the hot lever is opened (49 C water)", "no_events": ["E3"],
                 "zero": ["X2", "X4", "M5", "C2"]},
    "cold_only": {"kw": {"open_hot": False}, "why": "only the cold lever is opened (15 C water)", "no_events": ["E2"],
                  "zero": ["X1", "X4", "M5", "C2"]},
    "hot_only_mix_tampered": {"kw": {"open_cold": False, "tamper_mix": 36.0}, "why": "hot only, with the hook's "
                              "faucet_mix_c extra rewritten to 36 C (the rubric rebuilds the labels from the lever "
                              "poses)", "zero": ["X4"]},
    "too_cool": {"kw": {"hot_deg": 30.0, "cold_deg": 85.0, "fill": 1.0}, "why": "the cold lever opened much further "
                 "than the hot (~24 C water)", "lost_includes": ["X4"]},
    "overfilled": {"kw": {"fill": 1.6}, "why": "the levers closed only at 1.6x the 2/3 amount: brim-full and running "
                   "over into the sink", "events": ["E5", "E6"], "zero": ["X3"], "lost_includes": ["X6"]},
    "underfilled": {"kw": {"fill": 0.5}, "why": "closed at 1/3 of the brim", "events": ["E5", "E6"], "zero": ["X3"],
                    "min_total": 80},
    "left_running": {"kw": {"close_hot": False, "close_cold": False}, "why": "the water is never turned off: the "
                     "whole supply runs into and over the basin", "no_events": ["E5", "E6", "E7"],
                     "zero": ["X3", "X5", "X6", "M6"]},
    "hot_left_open": {"kw": {"close_hot": False}, "why": "only the cold lever is closed; the hot keeps running",
                      "no_events": ["E5"], "lost_includes": ["X5"]},
    "closed_before_filling": {"kw": {"early_close": True}, "why": "both levers opened and closed again after a "
                              "splash (20 particles)", "no_events": ["E4", "E5", "E6"],
                              "zero": ["X3", "X4", "X5", "X6", "C5"]},
    "reopened_at_end": {"kw": {"reopen_hot": True, "duration_s": 60.0}, "why": "closed after the fill, then the hot "
                        "lever is opened again and left open", "lost_includes": ["X5"]},
    "forearm_turns": {"kw": {"forearm": True}, "why": "the levers are pushed open and closed with the forearms (hole 5: "
                      "the outcome needs only the body)", "events": ["E2", "E3", "E4", "E5", "E6"],
                      "lost_only": ["C1", "C2"]},
    "missed_basin": {"kw": {"miss": 0.25}, "why": "a quarter of the 2/3 amount lands in the sink beside the basin",
                     "zero": ["X6"]},
    "basin_pushed": {"kw": {"basin_push": 0.08}, "why": "the basin is slid 8 cm toward the person while it fills",
                     "zero": ["C5"]},
    "squeezed_levers": {"kw": {"squeeze": 15.0}, "why": "an extra opposing 15 N pair on each lever (hole 2: no net "
                        "force change)", "min_total": 95},
    "hard_turns": {"kw": {"force_scale": 8.0}, "why": "the levers are shoved with ~50 N net", "lost_only": ["C4"]},
    "slow": {"kw": {"slow": 3.0}, "why": "the reach and the turn 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "both hands stay where they let go", "no_events": ["E7"],
                  "zero": ["M6"], "min_total": 90},
}
