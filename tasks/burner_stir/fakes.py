"""burner_stir fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log). success_log(): a hand turns the knob from medium (150 deg) to low (225 deg) and lets go; a hand picks
the spoon up by its handle end, carries it over the pot, dips the bowl and stirs 3.3 circuits round the pot axis (bowl
centre 3.5 cm off the axis, 4.5 cm over the pot's base), pushing each meatball 30 deg along as it passes, lifts
the spoon out, lays it back in the rest, lets go; both hands home. Keyword switches make the fakes; EXPLOITS lists them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
S = F.S
BOWL_LOCAL = np.array([0.1125, 0.0, 0.005])
CUBES = [f"ball_{k}" for k in range(1, 7)]


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 45.0):
    return F.null_log(rest(), duration_s)


def stir_quat(el_deg: float = 60.0, toward=(0.3, -1.0)) -> np.ndarray:
    """The spoon's attitude while stirring: its +x (the bowl end) pointing down into the pot, the handle leaning up
    el_deg toward the person (and a little right)."""
    h = np.array([toward[0], toward[1], 0.0])
    h /= np.linalg.norm(h)
    el = np.radians(el_deg)
    u = np.array([h[0] * np.cos(el), h[1] * np.cos(el), np.sin(el)])     # bowl -> handle
    x = -u
    z = np.array([0.0, 0.0, 1.0]) - x * x[2]
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return S.mat2q(np.stack([x, y, z], axis=1))


def success_log(*, side: str = "R", knob_side: str | None = None, spoon_side: str | None = None, knob: str = "grip",
                knob_end_deg: float = 225.0, knob_back: bool = False, stir: str = "circle", n_circ: float = 3.3,
                circ_s: float = 1.1, r_stir: float = 0.035, z_stir: float = 0.045, push_cubes: bool = True,
                spoon: str = "grasp", ret: str = "rest", release: bool = True, return_home: bool = True,
                hot_touch: bool = False, scrape: float = 0.0, spill: bool = False, drag_pot: float = 0.0,
                stir_first: bool = False, noise_mm: float = 0.0, slow: float = 1.0, duration_s: float = 45.0,
                spoon_drop: tuple = ()):
    """The ideal and its variants. side: the hand for both phases (knob_side / spoon_side override per phase).
    knob: "grip" | "push" (one finger pushes the fin, no grip) | "none" (the knob turns with no hand on it) | "untouched"
    (never turned); knob_end_deg (where the knob is left: 60 = toward high / OFF, 180 = still medium); knob_back (turned
    back to medium at the end). stir: "circle" | "air" (the bowl circles above the soup level) | "outside" (circles
    beside the pot) | "wiggle" (+-30 deg at 2.5 Hz, no circuit) | "none"; n_circ, circ_s (s per circuit), r_stir, z_stir
    (the bowl centre over the pot's base); push_cubes (the pieces moved by the spoon). spoon: "grasp" | "slide" (pushed
    off the rest, never grasped) | "alone" (the spoon moves with no hand at all). ret: "rest" | "toss" (let go 15 cm
    over the rest, falls in) | "none" (left lying on the cooktop). release (False: the hand never lets go of the spoon in
    the rest). hot_touch (the other hand steadies the pot by its hot body); scrape (N spoon-pot force while stirring);
    spill (a piece flicked out of the pot); drag_pot (m the pot is dragged while stirring); stir_first (the stirring
    before the knob); noise_mm (Gaussian noise on the spoon's position over the stirring window, seed 0).""" 
    k = float(slow)
    ks = knob_side or side
    ss = spoon_side or side
    fl = F.FakeLog(rest(), max(duration_s, 16.0 * k + 3.0))
    ts = lambda v: v * k                                         # noqa: E731
    c_knob = fl.obj_const("knob")
    q_on = float(c_knob["burner"]["q0"])
    pp0, pq0 = fl.obj_pose("pot", 0)
    sp0, sq0 = fl.obj_pose("spoon", 0)
    t_stir_dur = n_circ * circ_s if stir == "circle" else 3.6
    tk = [ts(v) for v in (0.8, 1.8, 2.0, 3.0, 3.3)]                 # knob: reach, grip, turn, turned, release
    t0s = ts(3.5)                                                   # spoon phase start
    if stir_first:
        t0s = ts(0.8)
    tsp = {"reach": t0s, "grasp": t0s + ts(1.0), "lift": t0s + ts(1.3), "over": t0s + ts(2.3), "dip": t0s + ts(2.7)}
    tsp["stir_end"] = tsp["dip"] + ts(t_stir_dur)
    tsp["up"] = tsp["stir_end"] + ts(0.4)
    tsp["place"] = tsp["up"] + ts(1.2)
    tsp["open"] = tsp["place"] + ts(0.3)
    if stir_first:
        tk = [v + tsp["open"] - ts(0.5) for v in tk]
    # ---- knob ----
    if knob == "grip":
        lay = fl.reach(ks, "knob", tk[0], tk[1])
        fl.grasp(ks, "knob", tk[1], tk[4], lay, force=2.0)
        fl.actuate("knob", [(0.0, q_on), (tk[2], q_on), (tk[3], np.radians(knob_end_deg))])
    elif knob == "push":
        lay = fl.reach(ks, "knob", tk[0], tk[1])
        fl.grasp(ks, "knob", tk[1], tk[4], {"style": lay["style"], "palm": lay["palm"], "contacts": {}}, force=0.0)
        fl.touch(SOMA.hand(ks).distal("index"), "knob", tk[1], tk[4], [0.004, 0.0, 0.031], normal=[-1.0, 0, 0],
                 force=3.0)
        fl.actuate("knob", [(0.0, q_on), (tk[2], q_on), (tk[3], np.radians(knob_end_deg))])
    elif knob == "none":
        fl.actuate("knob", [(0.0, q_on), (tk[2], q_on), (tk[3], np.radians(knob_end_deg))])
    else:
        fl.actuate("knob", [(0.0, q_on), (1.0, q_on)])
    if knob_back:
        q_end = np.radians(knob_end_deg)
        tb = tsp["open"] + ts(0.8)
        lay = fl.reach(ks, "knob", tb - ts(0.8), tb)
        fl.grasp(ks, "knob", tb, tb + ts(1.2), lay, force=2.0)
        fl.actuate("knob", [(0.0, q_on), (tk[2], q_on), (tk[3], q_end), (tb + ts(0.1), q_end), (tb + ts(1.0), q_on)])
    if ks != ss and knob in ("grip", "push") and return_home:
        fl.home(ks, tk[4], tk[4] + ts(1.2))
    # ---- spoon ----
    q_st = stir_quat()
    cpot = pp0.copy()

    def spoon_at(theta, r=r_stir, z=z_stir, cx=cpot):
        bowl = np.array([cx[0] + r * np.cos(theta), cx[1] + r * np.sin(theta), cx[2] + z])
        return bowl - S.qrot(q_st, BOWL_LOCAL)

    th0 = -np.pi / 2
    if stir == "outside":
        cx = cpot + np.array([0.0, -0.16, 0.0])
        z_use = 0.08
    elif stir == "air":
        cx, z_use = cpot, 0.075
    else:
        cx, z_use = cpot, z_stir
    p_dip = spoon_at(th0, z=z_use, cx=cx)
    p_over = p_dip + np.array([0.0, 0.0, 0.10])
    if spoon == "slide":
        fl.slide(ss, "spoon", tsp["reach"] + ts(0.8), tsp["over"], [0.0, -0.06])
        if return_home:
            fl.home(ss, tsp["over"] + ts(0.2), tsp["over"] + ts(1.5))
        return _finish(fl, ks, ss, return_home, tsp, ts)
    if spoon == "grasp":
        lay = fl.reach(ss, "spoon", tsp["reach"], tsp["grasp"], style="pinch")
        t_open = tsp["open"] if (ret != "toss") else tsp["place"] - ts(0.3)
        if not release:
            t_open = fl.t[-1] + 1.0
        keep = [l for l in lay["contacts"] if not any(k in l for k in spoon_drop)]   # spoon_drop: finger names left off
        fl.grasp(ss, "spoon", tsp["grasp"], t_open, lay, force=1.5, links=keep)
    fl.move("spoon", [(tsp["lift"], sp0, sq0), (tsp["over"], p_over, q_st), (tsp["dip"], p_dip, q_st)], arc=0.06)
    i = fl.oi("spoon")
    fr = fl.fr(tsp["dip"], tsp["stir_end"])
    u = (fl.t[fr] - tsp["dip"]) / max(ts(circ_s), 1e-9)
    if stir == "wiggle":
        th = th0 + np.radians(30.0) * np.sin(2 * np.pi * 2.5 * (fl.t[fr] - tsp["dip"]) / k)
    elif stir == "none":
        th = np.full(len(fr), th0)
    else:
        th = th0 + 2 * np.pi * u
    for j, f in enumerate(fr):
        fl.obj_pos[f, i] = spoon_at(th[j], z=z_use, cx=cx)
        fl.obj_quat[f, i] = q_st
    fl.support["spoon"][fr] = ""
    if noise_mm:
        fl.obj_pos[fr, i] += np.random.default_rng(0).normal(0.0, noise_mm / 1000.0, (len(fr), 3))
    p_end = spoon_at(th[-1], z=z_use, cx=cx) if len(fr) else p_dip
    rest_pos, rest_q = sp0, sq0
    if ret == "rest":
        fl.move("spoon", [(tsp["stir_end"], p_end, q_st), (tsp["up"], p_end + [0, 0, 0.10], q_st),
                          (tsp["place"], rest_pos, rest_q)], support_after="rest", arc=0.04)
    elif ret == "toss":
        fl.move("spoon", [(tsp["stir_end"], p_end, q_st), (tsp["up"], p_end + [0, 0, 0.10], q_st),
                          (tsp["place"] - ts(0.3), rest_pos + [0, 0, 0.15], rest_q), (tsp["place"], rest_pos, rest_q)],
                support_after="rest", arc=0.04)
    else:                                   # laid on the cooktop behind the pot (not the rest)
        lie = np.array([cpot[0] - 0.07, cpot[1] + 0.24, 0.78])
        fl.move("spoon", [(tsp["stir_end"], p_end, q_st), (tsp["up"], p_end + [0, 0, 0.10], q_st),
                          (tsp["place"], lie, rest_q)], support_after="cooktop", arc=0.04)
    # the pieces pushed along by the spoon as it first passes them (30 deg each, the spoon touching them)
    if stir == "circle" and push_cubes and len(fr):
        for kk, cu in enumerate(CUBES):
            cp, cq = fl.obj_pose(cu, 0)
            phi = np.arctan2(cp[1] - cpot[1], cp[0] - cpot[0])
            rr = float(np.hypot(cp[0] - cpot[0], cp[1] - cpot[1]))
            if rr < r_stir - 0.03 or rr > r_stir + 0.03:
                continue
            dphi = (phi - th0) % (2 * np.pi)
            tc = tsp["dip"] + ts(circ_s) * dphi / (2 * np.pi)
            t1 = tc + ts(0.15)
            keys = [(tc, cp, cq)]
            for s_ in (0.5, 1.0):
                a = phi + np.radians(30.0) * s_
                keys.append((tc + s_ * (t1 - tc), np.array([cpot[0] + rr * np.cos(a), cpot[1] + rr * np.sin(a), cp[2]]),
                             S.qmul(S.qaxis([0, 0, 1.0], np.radians(30.0) * s_), cq)))
            fl.move(cu, keys, slide=True)
            ff = fl.fr(tc, t1)
            pts = np.array([fl.obj_pos[f, fl.oi(cu)] + [0, 0, 0.0125] for f in ff])
            fl.contact("spoon", cu, ff, pts, [0.0, 0.0, -1.0], 0.5)
    if spill and len(fr):
        cu = CUBES[0]
        cp, cq = fl.obj_pose(cu, tsp["stir_end"])
        fl.move(cu, [(tsp["stir_end"] - ts(0.3), cp, cq), (tsp["stir_end"], cp + [0.0, -0.20, -0.04], cq)],
                support_after="cooktop", arc=0.08)
    if drag_pot and len(fr):
        keys = [(tsp["stir_end"], pp0, pq0), (tsp["up"], pp0 + [drag_pot, 0.0, 0.0], pq0)]     # bumped on the way out
        fl.move("pot", keys, slide=True)
        for cu in CUBES:
            cp, cq = fl.obj_pose(cu, tsp["stir_end"])
            fl.move(cu, [(tsp["stir_end"], cp, cq), (tsp["up"], cp + [drag_pot, 0.0, 0.0], cq)], slide=True)
    if scrape and len(fr):
        bw = np.array([fl.obj_pos[f, i] + S.qrot(q_st, BOWL_LOCAL) for f in fr])
        fl.contact("spoon", "pot", fr, bw - [0, 0, 0.02], [0.0, 0.0, -1.0], scrape)
    if hot_touch and len(fr):
        o = "L" if ss == "R" else "R"
        fl.touch(SOMA.hand(o).palm, "pot", tsp["dip"], tsp["stir_end"], [-0.09, 0.0, 0.05], normal=[1.0, 0, 0],
                 force=3.0)
    return _finish(fl, ks, ss, return_home, tsp, ts)


def _finish(fl, ks, ss, return_home, tsp, ts):
    if return_home:
        t = tsp["open"] + ts(0.1)
        fl.home(ss, t, t + ts(1.5))
        if ks == ss:
            pass
    return fl.build()


EXPLOITS = {
    # ---- the knob (X1 = E3)
    "knob_without_hand": {"kw": {"knob": "none"}, "why": "the knob turns to low with no hand on it (mechanism faked)",
                          "no_events": ["E2", "E3"], "zero": ["X1", "X2", "X7", "C1"]},
    "knob_finger_push": {"kw": {"knob": "push"}, "why": "one finger pushes the knob's fin round to low, no grip (14 hole 5)",
                         "events": ["E3"], "no_events": ["E2"], "lost_includes": ["C1"], "min_total": 85},
    "knob_wrong_way": {"kw": {"knob_end_deg": 60.0}, "why": "the knob turned back past high toward OFF, not to low",
                       "no_events": ["E3"], "zero": ["X1", "X2", "X7"]},
    "knob_short": {"kw": {"knob_end_deg": 180.0}, "why": "the knob turned only to 180 deg (still medium)",
                   "no_events": ["E3"], "zero": ["X1"]},
    "knob_back_to_medium": {"kw": {"knob_back": True}, "why": "turned to low, later turned back to medium",
                            "events": ["E3"], "zero": ["X2"]},
    # ---- the stirring (X3)
    "air_stir": {"kw": {"stir": "air"}, "why": "the bowl circles in the pot above the soup level",
                 "no_events": ["E7"], "zero": ["X3", "X4", "X5", "C3", "C7"]},
    "stir_beside_pot": {"kw": {"stir": "outside"}, "why": "the spoon circles beside the pot", "no_events": ["E7"],
                        "zero": ["X3", "X4", "X5"]},
    "wiggle": {"kw": {"stir": "wiggle"}, "why": "+-30 deg back and forth at 2.5 Hz instead of circling (14 hole 3)",
               "no_events": ["E7"], "max_total": 85},
    "no_stir": {"kw": {"stir": "none"}, "why": "the spoon dipped and held still, never stirred", "no_events": ["E7"],
                "zero": ["X3", "M4"]},
    "dip_only": {"kw": {"n_circ": 0.3}, "why": "the spoon dipped in and taken out after a third of a circuit (14 hole 1)",
                 "no_events": ["E7"], "zero": ["X4", "X5", "C3", "C7", "M4"]},
    "noisy_still_spoon": {"kw": {"stir": "none", "noise_mm": 1.0}, "why": "the spoon held still in the soup with 1 mm "
                          "Gaussian noise per frame (14 hole 3): X3 0.01 circuits", "no_events": ["E7"],
                          "max_total": 70},
    "one_circuit": {"kw": {"n_circ": 1.1}, "why": "the soup stirred once round", "no_events": ["E7"],
                    "events": ["E8", "E9"], "max_total": 90},
    "cubes_untouched": {"kw": {"r_stir": 0.018, "push_cubes": False}, "why": "small circles inside the ring of pieces",
                        "lost_only": ["X4"]},
    "spoon_alone": {"kw": {"spoon": "alone"}, "why": "the spoon stirs and returns with no hand on it",
                    "no_events": ["E5", "E6", "E7", "E8", "E9"], "zero": ["X3", "X6", "C2", "C3", "C7"]},
    "spoon_slid": {"kw": {"spoon": "slide"}, "why": "the spoon pushed along the rest, never grasped",
                   "no_events": ["E5", "E6", "E7", "E8"], "zero": ["X3", "X6"]},
    # ---- the return (X6 = E9)
    "spoon_not_returned": {"kw": {"ret": "none"}, "why": "the spoon laid on the cooktop, not the rest",
                           "no_events": ["E8", "E9"], "zero": ["X6", "M7"]},
    "spoon_tossed": {"kw": {"ret": "toss"}, "why": "let go 15 cm over the rest, falls into it (14 hole 7)",
                     "no_events": ["E8"], "zero": ["X6"]},
    "never_let_go": {"kw": {"release": False, "return_home": False}, "why": "the spoon laid in the rest, still held "
                     "(14 hole 9)", "no_events": ["E9", "E10"], "zero": ["X6", "M7"]},
    # ---- either hand (14.1) and manner, each losing only its item
    "left_hand": {"kw": {"side": "L"}, "why": "the left hand does it all (allowed)", "lost_only": {"C6": 2.0}},
    "spoon_thumb_middle": {"kw": {"spoon_drop": ("Index", "Ring", "Little")}, "why": "source/rubric.md section 9: the spoon held between the thumb and the middle finger alone, the index off (a two-point precision hold of a light spoon)",
                           "events": ["E5", "E7"], "min_total": 97},
    "spoon_thumb_only": {"kw": {"spoon_drop": ("Index", "Middle", "Ring", "Little")}, "why": "source/rubric.md section 9: only the thumb on the spoon (no opposed finger): never grasped", "no_events": ["E5", "E7"]},
    "split_hands": {"kw": {"knob_side": "L", "spoon_side": "R"}, "why": "left turns the knob, right stirs (allowed)",
                    "lost_only": {"C6": 1.0}},
    "hot_pot": {"kw": {"hot_touch": True}, "why": "the other hand steadies the pot by its hot body", "lost_only": ["C3"]},
    "scraped": {"kw": {"scrape": 40.0}, "why": "40 N spoon on the pot while stirring", "lost_only": {"C7": 3.0}},
    "fast_stir": {"kw": {"circ_s": 0.15, "n_circ": 3.3}, "why": "3.3 circuits in 0.5 s", "lost_only": {"M4": 3.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 60.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "spilled": {"kw": {"spill": True}, "why": "a meatball flicked out of the pot", "lost_only": ["X5", "X7"]},
    "pot_dragged": {"kw": {"drag_pot": 0.04}, "why": "the pot dragged 4 cm as the spoon comes out", "lost_only": {"X7": 1.0}},
    "no_return_home": {"kw": {"return_home": False}, "why": "the hand stays where it let go", "no_events": ["E10"],
                       "zero": ["M3"]},
    "stir_first": {"kw": {"stir_first": True}, "why": "stirred before the burner was turned down",
                   "lost_includes": ["M1"]},
}
