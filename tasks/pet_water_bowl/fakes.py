"""pet_water_bowl fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log()
is the scripted ideal: one hand grips the bowl's rim and lifts it off the mat, tips the old water into the basin, holds
the bowl under the spout; the other hand lifts the faucet lever, waits for 'full', pushes it down; the bowl is carried
back level and set down on the mat, both hands go home. Water: the old water rides in the bowl until the tip and then
lies in the basin; the fresh water is released in index order at 76 particles/s (114 mL/s / 1.37 mL... the emitter's
law at full flow) and rides in the bowl after it lands. Keyword switches make the exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
DEG = np.pi / 180
RATE = 80.0                 # particles / s at full flow (114 mL/s / 1.37 mL = 83; rig 245 in 3.05 s incl. the ramp)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def rim_layout(fl, side, both=False):
    """A rim grip on the bowl's near-right (R) / near-left (L) side: thumb on the inner wall under the rim, index /
    middle / ring on the outer wall, palm outside. both: a two-handed hold from the sides (palms on the outer wall)."""
    c = fl.obj_const("bowl")
    H = F.SOMA.hand(side)
    rt, z = c["inner_radius_top"], c["rim_z"] - 0.012
    sx = 1.0 if side == "R" else -1.0
    u = np.array([sx * 0.8, -0.6, 0.0])                 # toward the hand (outward at the grip point)
    ro = c["outer_radius"]
    if both:
        u = np.array([sx, 0.0, 0.0])
        contacts = {H.palm: (u * ro + [0, 0, z - 0.01], -u)}
        for k, f in enumerate(("index", "middle", "ring")):
            contacts[H.fingers[f][1]] = (u * ro + [0, 0.02 * (k - 1), z], -u)
        pq = F.frame_from(-u, [0, 0, 1.0])
        return {"style": "both", "palm": (u * (ro + 0.03) + [0, 0, z], S.qnorm(pq)), "contacts": contacts}
    contacts = {H.distal("thumb"): (u * (rt - 0.001) + [0, 0, z], u)}
    t = np.cross([0, 0, 1.0], u)
    for k, f in enumerate(("index", "middle", "ring")):
        contacts[H.fingers[f][1]] = (u * ro + t * 0.018 * (k - 1) + [0, 0, z - 0.008], -u)
    pq = F.frame_from(-u, [0, 0, -1.0] if side == "R" else [0, 0, 1.0])
    return {"style": "rim", "palm": (u * (ro + 0.035) + [0, 0, z - 0.01], S.qnorm(pq)), "contacts": contacts}


def touch_on(fl, side, obj, ent, t0, t1, local, normal, force=4.0, link=None, move=True):
    H = F.SOMA.hand(side)
    if move:
        p, q = fl.obj_pose(obj, t0)
        tgt = p + S.qrot(q, np.asarray(local, float)) + np.array([0.0, 0.0, 0.03])
        fl.hand_track(side, [(max(0.0, t0 - 0.6), None, None), (t0, tgt, None)], arc=0.03)
    fl.touch(link or H.distal("index"), obj, t0, t1, local, normal, force=force, ent=ent)


def qaxis(ax, ang):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    return np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]


def success_log(*, side: str = "R", both: bool = False, push: bool = False, dump: str = "basin", fill: float = 1.0,
                faucet_hand: bool = True, turn_off: bool = True, in_basin: bool = False, return_bowl: bool = True,
                toss: bool = False, teleport: bool = False, release: bool = True, spill: float = 0.0,
                knock: bool = False, crush: float = 1.0, slow: float = 1.0, return_home: bool = True,
                mat_shift: float = 0.0, tap_after: bool = False, duration_s: float = 24.0):
    k = float(slow)
    o = "L" if side == "R" else "R"
    fl = F.FakeLog(rest(), max(duration_s, 20.0 * k + 3.0))
    T = lambda v: v * k
    C = fl.C
    bc = fl.obj_const("bowl")
    fa = fl.obj_const("faucet")
    em = fa["emitter"]
    ow = fa["old_water"]
    v_p = float(fa["particles"]["v_p"])
    n_full = int(round(0.75 * bc["V_brim"] / v_p))
    p0, q0 = fl.obj_pose("bowl", 0)
    outlet = np.asarray(em["outlet"], float)
    bas = np.asarray(C["table"]["basin"]["box_world"], float)
    under = outlet - np.array([0.0, 0.0, bc["rim_z"] + 0.06])
    if in_basin:                                        # stood on the basin floor under the spout
        under = np.array([outlet[0], outlet[1], bas[0][2]])
    over = np.array([0.5 * (bas[0][0] + bas[1][0]) + 0.05, 0.5 * (bas[0][1] + bas[1][1]) - 0.02, bas[1][2] + 0.10])
    if dump == "counter":                               # tipped out over the counter beside the basin
        over = np.array([0.30, 0.42, 0.86])
    m_p = 1000.0 * v_p
    # ---- holder: reach, grip, lift
    lay = rim_layout(fl, side, both)
    fl.reach(side, "bowl", T(0.6), T(1.6), lay=lay)
    if both:
        fl.reach(o, "bowl", T(0.6), T(1.6), lay=rim_layout(fl, o, True))
    if push:
        fl.slide(side, "bowl", T(1.6), T(4.0), under[:2] - p0[:2])
        fl.home(side, T(4.2), T(6.0))
        return fl.build()
    m_avg = float(bc["mass"]) + 0.5 * n_full * m_p
    t_rel = T(17.0)
    frc = crush * 12.0 * m_avg * G / len(lay["contacts"])          # rim grip: ~12-20 x the load (rubric C2 <= 25)
    fl.grasp(side, "bowl", T(1.6), t_rel if release else fl.t[-1] + 1, lay, force=frc)
    if both:
        fl.grasp(o, "bowl", T(1.6), T(5.2), rim_layout(fl, o, True), force=3.0 * m_avg * G / 4)
    up = p0 + np.array([0.0, 0.0, 0.10])
    qt = qaxis([0, -1.0, 0], 110 * DEG)
    keys = [(T(2.0), p0, q0), (T(2.6), up, q0), (T(3.6), over, q0)]
    t_tip = T(4.4)
    if dump != "none":
        keys += [(t_tip, over, qt), (T(5.0), over, qt), (T(5.6), over, q0)]
    keys += [(T(6.4), under, q0)]
    fl.move("bowl", keys, support_after="table" if in_basin else "")
    if both:
        fl.home(o, T(5.4), T(6.2))
    # ---- old water: rides in the bowl, then out into the basin at the tip (or onto the counter, or stays)
    P = fl.particles
    pk, qk = fl.obj_pose("bowl")
    i0, nO = int(ow["first"]), int(ow["count"])
    loc_old = S.qinvrot(q0, P[0, i0:i0 + nO] - p0)
    t_out = t_tip + 0.3
    for j in range(nO):
        i = i0 + j
        stay = dump == "none"
        fr = fl.fr(T(2.0), None if stay else t_out)
        P[fr, i] = pk[fr] + S.qrot(qk[fr], loc_old[j])
        if not stay:
            if dump == "counter":
                tgt = [0.25 + 0.013 * (j % 8), 0.40 + 0.013 * (j // 8), 0.746]
            else:
                tgt = [bas[0][0] + 0.03 + 0.013 * (j % 10), bas[1][1] - 0.04 - 0.013 * (j // 10), bas[0][2] + 0.006]
            P[fl.fr(t_out), i] = tgt
    # ---- the other hand: faucet on, fill, off
    if faucet_hand:
        touch_on(fl, o, "faucet", "faucet", T(6.6), T(7.6), [0, 0, 0.08], [0, 0, 1.0])
    fl.actuate("faucet", [(T(6.9), 0.0), (T(7.4), 25 * DEG)])
    n_fill = int(round(fill * n_full))
    t_on = T(7.4)
    t_fill_end = t_on + n_fill / RATE
    if turn_off:
        if faucet_hand:
            touch_on(fl, o, "faucet", "faucet", t_fill_end - 0.2, t_fill_end + 0.8, [0, 0, 0.08], [0, 0, -1.0])
        fl.actuate("faucet", [(t_fill_end, 25 * DEG), (t_fill_end + 0.5, 0.0)])
    t2 = t_fill_end + 0.8
    if return_home:
        fl.home(o, t2 + 0.2, t2 + 1.6)
    # ---- back to the mat
    t3 = t2 + 0.4
    pm0, _ = fl.obj_pose("mat", 0)
    goal = p0 + np.array([mat_shift, 0.0, 0.0])
    if return_bowl:
        if teleport:
            fl._holds[0]["t1"] = t3 - 0.3
            fl.move("bowl", [(t3, None, None), (t3 + 2.2, goal, q0)], support_after="auto", arc=0.05)
        elif toss:
            fl.move("bowl", [(t3, None, None), (t3 + 1.8, goal + [0, 0, 0.10], q0)], arc=0.05)
            fl._holds[0]["t1"] = t3 + 1.8
            fl.move("bowl", [(t3 + 1.8, None, None), (t3 + 1.95, goal, q0)], support_after="auto")
        else:
            fl.move("bowl", [(t3, None, None), (t3 + 2.2, goal, q0)], support_after="auto", arc=0.05)
            fl._holds[0]["t1"] = (t3 + 2.6) if release else fl.t[-1] + 1
    else:
        fl.move("bowl", [(t3, None, None), (t3 + 2.2, p0 + [0.0, 0.16, 0.0], q0)], support_after="table", arc=0.05)
        fl._holds[0]["t1"] = t3 + 2.6
    if mat_shift:
        fl.move("mat", [(t3 + 0.5, None, None), (t3 + 2.2, pm0 + [mat_shift, 0, 0], None)], slide=True)
    # ---- fresh water: released in index order, lands in the bowl 0.15 s later (or in the basin: spill / miss)
    pk, qk = fl.obj_pose("bowl")
    rb, z0 = bc["inner_radius_bottom"] - 0.007, bc["interior_profile"][0][0] + 0.007
    loc = []
    zz = z0
    while len(loc) < n_fill + nO:
        rr = rb + (zz - z0) * (bc["inner_radius_top"] - bc["inner_radius_bottom"]) / bc["inner_height"]
        for x in np.arange(-rr, rr + 1e-9, 0.009):
            for y in np.arange(-rr, rr + 1e-9, 0.009):
                if x * x + y * y <= rr * rr:
                    loc.append((x, y, zz))
        zz += 0.009
    loc = np.asarray(loc)
    n_sp = int(round(spill * n_fill))
    n_cap = int(0.95 * bc["V_brim"] / v_p) - (nO if dump == "none" else 0)    # brim-full; the rest overflows into the basin
    t_back = t3 + 2.2
    for i in range(n_fill):
        ti = t_on + i / RATE
        fr = fl.fr(ti + 0.15)
        P[fr, i] = pk[fr] + S.qrot(qk[fr], loc[i])
        if i >= n_cap:
            P[fr, i] = [bas[0][0] + 0.02 + 0.013 * (i % 12), bas[0][1] + 0.02 + 0.013 * (i // 12 % 12), bas[0][2] + 0.019]
        if i < n_sp:                                    # slopped over during the carry back: on the counter
            P[fl.fr(t3 + 1.0), i] = [0.10 + 0.013 * (i % 10), 0.04 + 0.013 * (i // 10 % 10), 0.746]
    if dump == "none":                                  # the old water stays in the bowl, under the fresh water
        for j in range(nO):
            fr = fl.fr(T(2.0))
            P[fr, i0 + j] = pk[fr] + S.qrot(qk[fr], loc[n_fill + j])
    if tap_after and return_bowl:
        H = F.SOMA.hand(side)
        fl.touch(H.distal("index"), "bowl", t_back + 1.2, t_back + 1.3, [0.0, -bc["outer_radius"], 0.03], [0, 1.0, 0])
    if return_home:
        fl.home(side, t_back + 0.8, t_back + 2.4)
    if knock:
        fl.knock_over("bowl", t_back + 2.8, t_back + 3.3)
    return fl.build()


EXPLOITS = {
    "push_instead_of_lift": {"kw": {"push": True}, "why": "the bowl slid toward the sink by the palm, never lifted",
                             "no_events": ["E3", "E4", "E6"], "zero": ["X1", "X2", "X4", "X6"], "max_total": 15},
    "other_hand_holds": {"kw": {"side": "L"}, "why": "the left hand holds the bowl, the right works the faucet (either "
                         "hand per role, AUTHORING 14.1)", "events": ["E3", "E4", "E6", "E8"], "min_total": 95},
    "two_hand_carry": {"kw": {"both": True}, "why": "both hands lift the bowl from its sides, one lets go to work the "
                       "faucet (a common manner)", "events": ["E2", "E3", "E4", "E8"], "min_total": 95},
    "filled_in_basin": {"kw": {"in_basin": True}, "why": "the bowl stood in the basin under the spout while filling "
                        "(allowed)", "events": ["E6", "E8"], "min_total": 95},
    "faucet_without_hand": {"kw": {"faucet_hand": False}, "why": "the lever rises and falls with no hand on it",
                            "no_events": ["E5", "E6", "E7"], "zero": ["X3", "X4", "X5", "X6"]},
    "no_dump": {"kw": {"dump": "none"}, "why": "the old water is never poured out; the bowl is topped up on top of it",
                "no_events": ["E4"], "zero": ["X2"], "events": ["E6", "E8"]},
    "dumped_on_counter": {"kw": {"dump": "counter"}, "why": "the old water tipped out onto the counter, not the sink",
                          "no_events": ["E4"], "zero": ["X2"], "lost_includes": ["X7"]},
    "overfilled": {"kw": {"fill": 1.45}, "why": "the faucet left on well past full: the bowl brim-full, the rest "
                   "overflows into the basin (only the amount loses: brim-full is above the 'full' band)",
                   "events": ["E6", "E8"], "lost_includes": ["X4"]},
    "underfilled": {"kw": {"fill": 0.45}, "why": "turned off at 34 % of the brim: only the amount is lost",
                    "events": ["E6", "E8"], "zero": ["X4"], "min_total": 80},
    "faucet_left_on": {"kw": {"turn_off": False}, "why": "the water is never turned off",
                       "no_events": ["E7"], "zero": ["X5"]},
    "not_returned": {"kw": {"return_bowl": False}, "why": "set down on the counter 16 cm behind the mat",
                     "no_events": ["E8"], "zero": ["X6"]},
    "carried_by_nobody": {"kw": {"teleport": True}, "why": "let go, then the bowl moves back onto the mat alone (hole 7)",
                          "no_events": ["E8"], "zero": ["X6"]},
    "tossed_onto_mat": {"kw": {"toss": True}, "why": "let go 10 cm above the mat, lands alone (hole 7)",
                        "no_events": ["E8"], "zero": ["X6"]},
    "never_let_go": {"kw": {"release": False}, "why": "the hand still holds the bowl on the mat at the end (hole 9)",
                     "no_events": ["E9"], "zero": ["X6", "M6"]},
    "tap_after_landing": {"kw": {"tap_after": True}, "why": "a 0.1 s fingertip tap on the bowl after it is let go "
                          "(hole 4: the release is the end of the hold, not the last touch)", "events": ["E8", "E9"],
                          "min_total": 95},
    "knocked_over": {"kw": {"knock": True}, "why": "knocked over after it was set down", "zero": ["X6"]},
    "slopped": {"kw": {"spill": 0.20}, "why": "a fifth of the fresh water slops onto the counter on the way back",
                "zero": ["X7"]},
    "mat_dragged": {"kw": {"mat_shift": 0.07}, "why": "the mat is dragged 7 cm along with the bowl", "zero": ["C6"]},
    "slow": {"kw": {"slow": 4.0, "duration_s": 75.0}, "why": "the same performance 4x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "both hands stay where they stopped", "no_events": ["E10"],
                  "zero": ["M6"], "min_total": 88},
    "crushing_grip": {"kw": {"crush": 6.0}, "why": "the rim squeezed at ~70-100x the load", "lost_only": ["C2"]},
}
