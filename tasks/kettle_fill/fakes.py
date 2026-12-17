"""kettle_fill fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log() is
the scripted ideal: one hand lifts the kettle by its handle and holds it under the spout, the other flips the lid open,
lifts the faucet lever, waits for the MAX line, pushes the lever down and shuts the lid; the kettle goes back on its
base, a finger presses the switch, both hands go home. The water is scripted as the emitter would release it (index
order, 76 particles/s at full flow, each riding in the kettle after it lands). Keyword switches make the exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
DEG = np.pi / 180
RATE = 76.0                 # particles / s at full flow (faucet_emitter: 114 mL/s / 1.48 mL; rig 79.5 / s at 1.4 mL)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def handle_layout(fl, side, body_grasp=False):
    """A power grasp of the kettle's vertical handle (palm on its outer face, fingers around its inner face, thumb over
    them); body_grasp: a wrap around the glass body instead (the handle not used)."""
    c = fl.obj_const("kettle")
    H = F.SOMA.hand(side)
    h = c["handle"]
    if body_grasp:                                 # around the glass body from the front, clear of the handle
        R = c["radius"]
        contacts = {H.palm: (np.array([0.0, -R, 0.06]), np.array([0.0, 1.0, 0.0])),
                    H.distal("thumb"): (np.array([-0.85 * R, -0.5 * R, 0.08]), np.array([0.85, 0.5, 0.0]))}
        for k, f in enumerate(("index", "middle", "ring", "little")):
            contacts[H.fingers[f][1]] = (np.array([0.5 * R, 0.85 * R, 0.09 - 0.02 * k]), np.array([-0.5, -0.85, 0.0]))
        pq = F.frame_from(np.array([0.0, 1.0, 0.0]), [0, 0, -1.0] if side == "R" else [0, 0, 1.0])
        return {"style": "wrap", "palm": (np.array([0.0, -R - 0.03, 0.06]), S.qnorm(pq)), "contacts": contacts}
    hx, r, zc = h["centre"][0], h["radius"], h["centre"][2]
    contacts = {H.palm: (np.array([hx + r, 0.0, zc]), np.array([-1.0, 0.0, 0.0])),
                H.distal("thumb"): (np.array([hx + 0.7 * r, -0.7 * r, zc + 0.03]), np.array([-0.7, 0.7, 0.0]))}
    for k, f in enumerate(("index", "middle", "ring", "little")):
        contacts[H.fingers[f][1]] = (np.array([hx - r, 0.0, zc + 0.03 - 0.02 * k]), np.array([1.0, 0.0, 0.0]))
    pq = F.frame_from(np.array([-1.0, 0.0, 0.0]), [0, 0, -1.0] if side == "R" else [0, 0, 1.0])
    return {"style": "handle", "palm": (np.array([hx + r + 0.03, 0.0, zc]), S.qnorm(pq)), "contacts": contacts}


def set_q(fl, name, keys):
    """extra/<name>_q keyframes [(t, q), ...] (min-jerk) for a joint that is not a logged object (lid, switch)."""
    q = fl.extra.get(f"{name}_q", np.zeros(fl.T)).copy()
    for (t0, q0), (t1, q1) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        q[fr] = q0 + F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9)) * (q1 - q0)
        q[fl.fr(t1)] = q1
    fl.extra[f"{name}_q"] = q


def touch_on(fl, side, ent_obj, ent, t0, t1, local, normal, force=3.0, link=None, move=True):
    H = F.SOMA.hand(side)
    if move:                                       # the palm goes there (3 cm over the touched point) and stays
        p, q = fl.obj_pose(ent_obj, t0)
        tgt = p + S.qrot(q, np.asarray(local, float)) + np.array([0.0, 0.0, 0.03])
        fl.hand_track(side, [(max(0.0, t0 - 0.6), None, None), (t0, tgt, None)], arc=0.03)
    fl.touch(link or H.distal("index"), ent_obj, t0, t1, local, normal, force=force, ent=ent)


def success_log(*, side: str = "R", push: bool = False, fill: float = 1.02, spill: float = 0.02,
                faucet_hand: bool = True, lid_hand: bool = True, open_lid: bool = True, turn_off: bool = True,
                close_lid: bool = True, return_kettle: bool = True, toss: bool = False, teleport: bool = False,
                release: bool = True, switch: str = "on_base", switch_hand: bool = True, knock: bool = False,
                body_grasp: bool = False, grip_ratio: float = 5.0, slow: float = 1.0, return_home: bool = True,
                duration_s: float = 24.0):
    k = float(slow)
    o = "L" if side == "R" else "R"                     # the other hand: lid, faucet, (switch: the holder)
    fl = F.FakeLog(rest(), max(duration_s, 21.0 * k + 2.0))
    T = lambda v: v * k
    C = fl.C
    kc = fl.obj_const("kettle")
    em = fl.obj_const("faucet")["emitter"]
    p0, q0 = fl.obj_pose("kettle", 0)
    outlet = np.asarray(em["outlet"], float)
    under = outlet - np.array([0.0, 0.0, kc["opening"]["centre"][2] + 0.06])
    target = int(np.ceil(kc["V_max"] / float((C.get("particles") or {})["v_p"])))
    m_p = float((C.get("particles") or {}).get("mass_each", 1.48e-3))
    # ---- holder: reach, grasp, lift, carry under the spout
    lay = handle_layout(fl, side, body_grasp)
    fl.reach(side, "kettle", T(0.6), T(1.6), lay=lay)
    m_avg = float(kc["mass"]) + 0.4 * target * m_p
    t_rel = T(16.4)
    if push:
        fl.slide(side, "kettle", T(1.6), T(4.0), under[:2] - p0[:2])
        fl.home(side, T(4.2), T(6.0))
        return fl.build()
    fl.grasp(side, "kettle", T(1.6), t_rel if release else fl.t[-1] + 1, lay,
             force=grip_ratio * m_avg * G / len(lay["contacts"]))
    fl.move("kettle", [(T(2.0), p0, q0), (T(4.0), under, q0)], arc=0.06)
    # ---- the other hand: lid open
    lidc = kc["lid"]
    tab = np.asarray(lidc["tab"], float)
    if open_lid:
        if lid_hand:
            touch_on(fl, o, "kettle", "kettle_lid", T(4.6), T(5.5), tab, [0, 0, 1.0])
        set_q(fl, "kettle_lid", [(T(4.8), 0.0), (T(5.4), 90 * DEG)])
    # ---- faucet on, fill, off
    lev = fl.obj_const("faucet")
    if faucet_hand:
        touch_on(fl, o, "faucet", "faucet", T(6.5), T(7.5), [0, 0, 0.08], [0, 0, 1.0], force=4.0)
    fl.actuate("faucet", [(T(6.8), 0.0), (T(7.3), 25 * DEG)])
    n_fill = int(round(fill * target))
    t_on = T(7.3)
    t_fill_end = t_on + n_fill / RATE
    if turn_off:
        if faucet_hand:
            touch_on(fl, o, "faucet", "faucet", t_fill_end - 0.2, t_fill_end + 0.8, [0, 0, 0.08], [0, 0, -1.0], force=4.0)
        fl.actuate("faucet", [(t_fill_end, 25 * DEG), (t_fill_end + 0.5, 0.0)])
    t2 = t_fill_end + 0.8                                 # the rest of the script shifts with the fill length
    # ---- lid shut
    if close_lid and open_lid:
        if lid_hand:
            touch_on(fl, o, "kettle", "kettle_lid", t2 + 0.2, t2 + 1.0, tab, [0, 0, -1.0])
        set_q(fl, "kettle_lid", [(t2 + 0.4, 90 * DEG), (t2 + 0.9, 0.0)])
    if return_home:
        fl.home(o, t2 + 1.0, t2 + 2.4)
    # ---- back on the base
    t3 = t2 + 1.2
    if return_kettle:
        if teleport:                                       # carried by nobody: released, then the kettle moves alone
            fl._holds[-1]["t1"] = t3 - 0.3
            fl.move("kettle", [(t3, None, None), (t3 + 2.0, p0, q0)], support_after="auto", arc=0.05)
        elif toss:                                         # let go 10 cm above the base, lands alone
            fl.move("kettle", [(t3, None, None), (t3 + 1.6, p0 + [0, 0, 0.10], q0)], arc=0.05)
            fl._holds[-1]["t1"] = t3 + 1.6
            fl.move("kettle", [(t3 + 1.6, None, None), (t3 + 1.75, p0, q0)], support_after="auto")
        else:
            fl.move("kettle", [(t3, None, None), (t3 + 2.0, p0, q0)], support_after="auto", arc=0.05)
            fl._holds[-1]["t1"] = (t3 + 2.4) if release else fl.t[-1] + 1
    else:
        fl.move("kettle", [(t3, None, None), (t3 + 2.0, p0 + [0.0, 0.10, 0.0], q0)], support_after="table", arc=0.05)
        fl._holds[-1]["t1"] = t3 + 2.4
    # ---- water: particles leave the reservoir in index order and land in the kettle (or the basin: spill)
    P = fl.particles
    n_sp = int(round(spill * n_fill))
    loc = []
    r_in, z0 = kc["inner_radius"] - 0.007, kc["interior_profile"][0][0] + 0.007
    zz = z0
    while len(loc) < n_fill:
        for x in np.arange(-r_in, r_in + 1e-9, 0.0095):
            for y in np.arange(-r_in, r_in + 1e-9, 0.0095):
                if x * x + y * y <= r_in * r_in and len(loc) < n_fill:
                    loc.append((x, y, zz))
        zz += 0.0095
    loc = np.asarray(loc)
    bas = C["table"]["basin"]["box_world"]
    pk, qk = fl.obj_pose("kettle")
    for i in range(n_fill + n_sp):
        ti = t_on + i / RATE
        fr = fl.fr(ti + 0.15)
        if i < n_fill:
            P[fr, i] = pk[fr] + S.qrot(qk[fr], loc[i])
        else:
            P[fr, i] = [bas[0][0] + 0.03 + 0.013 * (i % 10), bas[0][1] + 0.03 + 0.013 * (i // 10 % 10), bas[0][2] + 0.006]
    # ---- switch
    swc = kc["switch"]
    t4 = t3 + 2.6
    if switch != "none":
        ts = (t2 + 0.2) if switch == "off_base" else t4
        if switch_hand:
            touch_on(fl, side, "kettle", "kettle_switch", ts, ts + 0.6, swc["tip"], [0, 0, -1.0], force=4.0,
                     move=False)
        set_q(fl, "kettle_switch", [(ts + 0.2, 0.0), (ts + 0.35, swc["range"][1])])
    if return_home:
        fl.home(side, t4 + 0.8, t4 + 2.4)
    if knock:
        fl.knock_over("kettle", t4 + 2.8, t4 + 3.3)
    return fl.build()


EXPLOITS = {
    "push_instead_of_lift": {"kw": {"push": True}, "why": "the kettle slid toward the sink by the palm, never lifted",
                             "no_events": ["E3", "E6"], "zero": ["X1", "X4", "X7", "X8"], "max_total": 15},
    "other_hand_holds": {"kw": {"side": "L"}, "why": "the left hand holds the kettle, the right works lid / faucet "
                         "(either hand per role, AUTHORING 14.1)", "events": ["E3", "E6", "E9", "E11"], "min_total": 90},
    "faucet_without_hand": {"kw": {"faucet_hand": False}, "why": "the lever rises and falls with no hand on it",
                            "no_events": ["E5", "E6", "E7"], "zero": ["X3", "X4", "X5", "X8"]},
    "lid_without_hand": {"kw": {"lid_hand": False}, "why": "the lid opens and shuts with no hand on it",
                         "no_events": ["E4", "E6", "E8"], "zero": ["X2", "X4", "X6", "X8"]},
    "lid_never_opened": {"kw": {"open_lid": False}, "why": "water appears in the kettle with the lid shut",
                         "no_events": ["E4", "E6"], "zero": ["X2", "X4", "X8"]},
    "overfilled": {"kw": {"fill": 1.45}, "why": "the faucet left on well past the MAX line (145 %)",
                   "events": ["E6", "E11"], "zero": ["X4"]},
    "underfilled": {"kw": {"fill": 0.6}, "why": "turned off at 60 % of the MAX line: only the amount is lost",
                    "events": ["E6", "E11"], "zero": ["X4"], "min_total": 80},
    "faucet_left_on": {"kw": {"turn_off": False}, "why": "the water is never turned off",
                       "no_events": ["E7"], "zero": ["X5"]},
    "lid_left_open": {"kw": {"close_lid": False}, "why": "the lid is left standing open",
                      "no_events": ["E8"], "zero": ["X6"]},
    "not_returned": {"kw": {"return_kettle": False}, "why": "set down on the counter 10 cm from its base",
                     "no_events": ["E9", "E11"], "zero": ["X7", "X8"]},
    "carried_by_nobody": {"kw": {"teleport": True}, "why": "let go, then the kettle moves back onto its base alone "
                          "(hole 7)", "no_events": ["E9"], "zero": ["X7"]},
    "tossed_onto_base": {"kw": {"toss": True}, "why": "let go 10 cm above the base, lands alone (hole 7)",
                         "no_events": ["E9"], "zero": ["X7"]},
    "switched_off_base": {"kw": {"switch": "off_base"}, "why": "switch pressed while the kettle is still in the hand at "
                          "the sink", "no_events": ["E11"], "zero": ["X8"]},
    "switch_without_hand": {"kw": {"switch_hand": False}, "why": "the switch goes on with no finger on it",
                            "no_events": ["E11"], "zero": ["X8"]},
    "never_switched": {"kw": {"switch": "none"}, "why": "the switch is never pressed", "no_events": ["E11"],
                       "zero": ["X8", "M3"]},
    "never_let_go": {"kw": {"release": False}, "why": "the hand still holds the kettle on its base at the end (hole 9)",
                     "no_events": ["E10"], "zero": ["X7", "M6"]},
    "knocked_over": {"kw": {"knock": True}, "why": "knocked over after switching on", "zero": ["X7", "X8"]},
    "spilled": {"kw": {"spill": 0.30}, "why": "a third as much water again lands in the basin",
                "lost_only": ["X9"]},
    "slow": {"kw": {"slow": 4.0, "duration_s": 90.0}, "why": "the same performance 3x slower (the fake's constant grip "
             "force meets other load phases, so C2 may move a little)", "lost_only": ["M3", "C2"]},
    "no_return": {"kw": {"return_home": False}, "why": "both hands stay where they stopped", "no_events": ["E12"],
                  "zero": ["M6"], "min_total": 88},
    "crushing_grip": {"kw": {"grip_ratio": 16.0}, "why": "grip 16x the load", "lost_only": ["C2"]},
    "body_grasp": {"kw": {"body_grasp": True}, "why": "held around the glass body instead of the handle",
                   "lost_only": ["C4"]},
}
