"""bottle_backpack fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log).
success_log() is the scripted ideal: the right hand grasps the bottle on the counter and holds it while the left
unscrews the lid (counter-clockwise through the thread's 390 deg, rising one pitch per turn) and sets it on the counter;
the right hand holds the open bottle under the spout, the left lifts the faucet lever, the bottle fills to ~88 % of its
volume, the left pushes the lever down; the bottle goes back on the counter, the left screws the lid back on (clockwise,
lowering to the seat) while the right holds the bottle; the right carries it over the backpack's side pocket, lowers it
in until its base is 3 cm in the sleeve, lets go, it slides onto the pocket floor; both hands go home. The water is
scripted as the emitter would release it (index order, RATE particles/s, each riding in the bottle after it lands).
Lid-bottle contacts are written while the lid is on its neck (as refill_soap). Keyword switches make the exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
DEG = np.pi / 180
BOT, CAP, PACK = "bottle", "cap", "backpack"
RATE = 160.0                 # particles / s into the bottle (fill rig: 162 / s at full lever, 7 mm outlet)
CAP_SPOT = np.array([0.18, 0.05, 0.74])


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def turn_keys(fl, t0, t1, sign, h0, h1, total=None):
    """Lid keyframes turning about the bottle's axis by sign * total (CCW +) from height h0 to h1 (bottle frame) over
    [t0, t1] in 60 deg steps (refill_soap's)."""
    c = fl.obj_const(CAP)
    total = float(c["phi_eng"]) if total is None else total
    pb, qb = fl.obj_pose(BOT, t0)
    _, q0 = fl.obj_pose(CAP, t0)
    n = int(np.ceil(total / (60 * DEG)))
    return [(t0 + (t1 - t0) * k / n, pb + S.qrot(qb, np.array([0, 0, h0 + (h1 - h0) * k / n])),
             S.qmul(qz(sign * total * k / n), q0)) for k in range(n + 1)]


def ride(fl, obj, base, t0, t1=None):
    """obj rides on base over [t0, t1) at its base-relative pose of frame f(t0) (objects do not carry each other)."""
    i, j = fl.oi(obj), fl.oi(base)
    f0 = fl.f(t0)
    fr = fl.fr(t0, t1)
    rp = S.qinvrot(fl.obj_quat[f0, j], fl.obj_pos[f0, i] - fl.obj_pos[f0, j])
    rq = S.qmul(S.qconj(fl.obj_quat[f0, j]), fl.obj_quat[f0, i])
    fl.obj_pos[fr, i] = fl.obj_pos[fr, j] + S.qrot(fl.obj_quat[fr, j], np.broadcast_to(rp, (len(fr), 3)))
    fl.obj_quat[fr, i] = S.qmul(fl.obj_quat[fr, j], np.broadcast_to(rq, (len(fr), 4)))


def cap_contact(fl, fr):
    fr = np.asarray(fr, np.int64)
    if fr.size:
        p, _ = fl.obj_pose(CAP)
        fl.contact(CAP, BOT, fr, p[fr], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)


def touch_on(fl, side, ent_obj, ent, t0, t1, local, normal, force=3.0, link=None, move=True):
    H = F.SOMA.hand(side)
    if move:
        p, q = fl.obj_pose(ent_obj, t0)
        tgt = p + S.qrot(q, np.asarray(local, float)) + np.array([0.0, 0.0, 0.03])
        fl.hand_track(side, [(max(0.0, t0 - 0.6), None, None), (t0, tgt, None)], arc=0.03)
    fl.touch(link or H.distal("index"), ent_obj, t0, t1, local, normal, force=force, ent=ent)


def pocket_foot(fl, t=0.0):
    pk = fl.obj_const(PACK)["pocket"]
    pp, qp = fl.obj_pose(PACK, t)
    return pp + S.qrot(qp, np.asarray(pk["centre_local"], float)), float(pk["depth"])


def success_log(*, side: str = "R", fill: float = 1.10, spill: float = 0.01, unscrew: str = "turn",
                cap_hand: bool = True, rescrew: str = "turn", faucet_hand: bool = True, turn_on: bool = True,
                turn_off: bool = True, steady: bool = True, cap_digits: bool = True, insert: str = "lower",
                release: bool = True, return_home: bool = True, knock_pack: bool = False, slam_N: float = 0.0,
                squeeze_lever_N: float = 0.0, tap_after: bool = False, tilt_open_deg: float = 0.0,
                grip_ratio: float = 5.0, slow: float = 1.0, duration_s: float = 34.0):
    """unscrew: turn | pull (lifted straight off) | wiggle (+-60 deg, no net turn, then off); rescrew: turn | push
    (pushed down onto the seat, no turn) | half (half the turn, then pushed down) | none; insert: lower | toss (let go 3 cm over the rim) | nobody (let go on the
    counter, then it moves into the pocket alone) | wedge (let go tilted 14 deg, stuck 8.5 cm up: the rig's wedge) |
    none (left on the counter)."""
    k = float(slow)
    o = "L" if side == "R" else "R"
    fl = F.FakeLog(rest(), max(duration_s, 30.0 * k + 4.0))
    T = lambda v: v * k
    C = fl.C
    cc = fl.obj_const(CAP)
    h_seat, h_free = float(cc["h_seat"]), float(cc["h_free"])
    bc = fl.obj_const(BOT)
    em = fl.obj_const("faucet")["emitter"]
    v_p = float((C.get("particles") or {})["v_p"])
    m_p = float((C.get("particles") or {}).get("mass_each", 1000.0 * v_p))
    target = int(np.ceil(0.80 * float(bc["V_interior"]) / v_p))
    n_fill = int(round(fill * target)) if turn_on else 0
    p0, q0 = fl.obj_pose(BOT, 0)
    outlet = np.asarray(em["outlet"], float)
    mouth = float(bc["interior_profile"][-1][0])
    under = outlet - np.array([0.0, 0.0, mouth + 0.05])
    # ---- holder: reach and grasp the bottle on the counter
    lay_b = fl.reach(side, BOT, T(0.5), T(1.5), style="wrap")
    m_avg = float(bc.get("mass", 0.2)) + 0.5 * n_fill * m_p
    t_open_b = None                                   # set by the insert below
    # ---- the other hand unscrews the lid (bottle on the counter, held)
    lay_c = fl.reach(o, CAP, T(1.5), T(2.5), style="pinch", height=0.008)
    if not cap_digits:                                # turned under the flat palm: no thumb or finger contacts
        H = F.SOMA.hand(o)
        lay_c = {**lay_c, "contacts": {H.palm: (np.array([0, 0, float(cc.get("height", 0.016))]), np.array([0, 0, -1.0]))}}
    if cap_hand:
        fl.grasp(o, CAP, T(2.5), T(6.4), lay_c, force=4.0)
    ride(fl, CAP, BOT, 0.0, T(2.6))
    if unscrew == "turn":
        fl.move(CAP, turn_keys(fl, T(2.6), T(5.2), +1, h_seat, h_free))
    elif unscrew == "wiggle":
        _, qc = fl.obj_pose(CAP, T(2.6))
        fl.move(CAP, [(T(2.6 + 0.2 * i), None, S.qmul(qz((60 if i % 2 else -60) * DEG * (i < 12)), qc)) for i in range(13)])
    pb, qb = fl.obj_pose(BOT, T(5.2))
    fl.move(CAP, [(T(5.2), None, None), (T(5.5), pb + S.qrot(qb, [0, 0, h_free + 0.012]), None)])
    cap_contact(fl, fl.fr(0.0, T(5.2)))
    fl.move(CAP, [(T(5.5), None, None), (T(6.3), CAP_SPOT, None)], support_after="table", arc=0.03)
    # ---- the holder brings the open bottle under the spout
    til = qz(0.0)
    if tilt_open_deg:
        til = np.array([np.cos(tilt_open_deg * DEG / 2), np.sin(tilt_open_deg * DEG / 2), 0.0, 0.0])
    fl.move(BOT, [(T(6.0), p0, q0), (T(8.0), under, q0)], arc=0.05)
    # ---- the other hand: faucet on, fill, off
    t_on = T(8.8)
    if faucet_hand:
        touch_on(fl, o, "faucet", "faucet", T(8.0), T(9.0), [0, 0, 0.08], [0, 0, 1.0], force=4.0)
    if turn_on:
        fl.actuate("faucet", [(T(8.3), 0.0), (t_on, 25 * DEG)])
    t_end = t_on + n_fill / RATE
    if turn_off and turn_on:
        if faucet_hand:
            touch_on(fl, o, "faucet", "faucet", t_end - T(0.2), t_end + T(0.8), [0, 0, 0.08], [0, 0, -1.0], force=4.0)
        fl.actuate("faucet", [(t_end, 25 * DEG), (t_end + T(0.5), 0.0)])
    if squeeze_lever_N:                               # hole 2: an opposing pair on the lever (no net force)
        H = F.SOMA.hand(o)
        for lk, nz in ((H.distal("thumb"), 1.0), (H.distal("middle"), -1.0)):
            fl.touch(lk, "faucet", T(8.0), T(9.0), [0, 0, 0.08], [0, 0, nz], force=squeeze_lever_N, ent="faucet")
    t2 = t_end + T(0.8)
    if tilt_open_deg:                                 # the open, filled bottle tipped and righted again
        fl.move(BOT, [(t2, None, None), (t2 + T(0.4), None, S.qmul(til, q0)), (t2 + T(0.8), None, q0)])
        t2 += T(0.8)
    if return_home:
        fl.home(o, t2, t2 + T(1.0))
    # ---- back on the counter; the lid goes back on
    fl.move(BOT, [(t2, None, None), (t2 + T(1.6), p0, q0)], support_after="table", arc=0.04)
    tc = t2 + T(1.8)
    if rescrew != "none":
        lay_c2 = fl.reach(o, CAP, tc - T(0.8), tc + T(0.2), style="pinch", height=0.008)
        if not cap_digits:
            lay_c2 = lay_c
        if cap_hand:
            fl.grasp(o, CAP, tc + T(0.2), tc + T(4.2), lay_c2, force=4.0)
        pb, qb = fl.obj_pose(BOT, tc + T(1.0))
        _, qcap = fl.obj_pose(CAP, tc + T(0.2))
        fl.move(CAP, [(tc + T(0.3), None, None), (tc + T(1.0), pb + S.qrot(qb, [0, 0, h_free]), qcap)], arc=0.04)
        if rescrew == "turn":
            fl.move(CAP, turn_keys(fl, tc + T(1.1), tc + T(3.8), -1, h_free, h_seat))
        elif rescrew == "half":                       # half the thread's turn, then pressed down past it
            h_mid = h_free - 0.5 * (h_free - h_seat)
            fl.move(CAP, turn_keys(fl, tc + T(1.1), tc + T(2.4), -1, h_free, h_mid, total=0.5 * float(cc["phi_eng"])))
            fl.move(CAP, [(tc + T(2.5), None, None), (tc + T(3.8), pb + S.qrot(qb, [0, 0, h_seat]), None)])
        else:
            fl.move(CAP, [(tc + T(1.1), None, None), (tc + T(3.8), pb + S.qrot(qb, [0, 0, h_seat]), None)])
        t_seat = tc + T(3.9)
        if return_home:
            fl.home(o, tc + T(4.4), tc + T(5.8))
    # ---- the steadying hand during each turn (the holder keeps its grasp; steady=False lets go while turning)
    t3 = tc + T(4.4)
    if not steady:
        fl.grasp(side, BOT, T(1.5), T(2.4), lay_b, force=grip_ratio * m_avg * G / len(lay_b["contacts"]))
        fl.grasp(side, BOT, T(5.4), t2 + T(1.7), lay_b, force=grip_ratio * m_avg * G / len(lay_b["contacts"]))
        fl.grasp(side, BOT, tc + T(4.0), fl.t[-1] + 1 if not release else t3 + T(2.5), lay_b,
                 force=grip_ratio * m_avg * G / len(lay_b["contacts"]))
    # ---- into the pocket
    foot, depth = pocket_foot(fl)
    _, qp = fl.obj_pose(PACK, 0)
    t_rel = t3 + T(2.5)
    if insert == "lower":
        fl.move(BOT, [(t3, None, None), (t3 + T(1.6), foot + [0, 0, depth + 0.03], q0), (t3 + T(2.4), foot + [0, 0, 0.03], q0)],
                arc=0.05)
        fl.move(BOT, [(t_rel, None, None), (t_rel + T(0.15), foot, q0)], support_after=PACK)
    elif insert == "toss":
        t_rel = t3 + T(1.6)
        fl.move(BOT, [(t3, None, None), (t3 + T(1.6), foot + [0, 0, depth + 0.03], q0)], arc=0.05)
        fl.move(BOT, [(t_rel, None, None), (t_rel + T(0.2), foot, q0)], support_after=PACK)
    elif insert == "nobody":
        t_rel = t3 + T(0.3)
        fl.move(BOT, [(t3 + T(0.5), None, None), (t3 + T(2.0), foot + [0, 0, depth + 0.03], q0), (t3 + T(2.6), foot, q0)],
                support_after=PACK, arc=0.05)
    elif insert == "wedge":
        qw = S.qmul(np.array([np.cos(7 * DEG), np.sin(7 * DEG), 0.0, 0.0]), q0)
        fl.move(BOT, [(t3, None, None), (t3 + T(1.6), foot + [0, 0, depth + 0.03], q0), (t3 + T(2.4), foot + [0, 0, 0.085], qw)],
                arc=0.05)
        fl.move(BOT, [(t_rel, None, None), (t_rel + T(0.1), None, None)], support_after=PACK)
    if insert != "none":
        if slam_N:                                    # hole 21: a spike at the landing, let go 0.4 s later
            fr = fl.fr(t_rel + T(0.15), t_rel + T(0.2))
            fl.contact(BOT, PACK, fr, fl.obj_pose(BOT)[0][fr], [0.0, 0.0, -1.0], force=slam_N)
    if steady:
        fl.grasp(side, BOT, T(1.5), t_rel if (release and insert != "none") else fl.t[-1] + 1, lay_b,
                 force=grip_ratio * m_avg * G / len(lay_b["contacts"]))
    if tap_after and insert != "none":                # hole 4: a fingertip tap after it rests in the pocket
        H = F.SOMA.hand(side)
        fl.touch(H.distal("index"), BOT, t_rel + T(1.0), t_rel + T(1.1), [0, 0, 0.12], [0, 0, -1.0], force=1.0)
    if return_home:
        fl.home(side, t_rel + T(0.3), t_rel + T(1.9))
    if knock_pack:
        fl.knock_over(PACK, t_rel + T(2.2), t_rel + T(2.7))
    if rescrew != "none":                             # the seated lid rides on the bottle (after all bottle moves)
        ride(fl, CAP, BOT, t_seat)
        cap_contact(fl, fl.fr(tc + T(1.0), fl.T / fl.hz))
    # ---- water: particles leave the reservoir in index order and ride in the bottle (or land in the basin: spill)
    P = fl.particles
    n_sp = int(round(spill * n_fill))
    loc = []
    r_in = float(bc["interior_profile"][0][1]) - 0.004
    zz = float(bc["interior_profile"][0][0]) + 0.004
    while len(loc) < n_fill:
        for x in np.arange(-r_in, r_in + 1e-9, 0.0055):
            for y in np.arange(-r_in, r_in + 1e-9, 0.0055):
                if x * x + y * y <= r_in * r_in and len(loc) < n_fill:
                    loc.append((x, y, zz))
        zz += 0.0055
    loc = np.asarray(loc).reshape(-1, 3)
    bas = C["table"]["basin"]["box_world"]
    pb, qb = fl.obj_pose(BOT)
    for i in range(n_fill + n_sp):
        fr = fl.fr(t_on + i / RATE + 0.15)
        if i < n_fill:
            P[fr, i] = pb[fr] + S.qrot(qb[fr], np.broadcast_to(loc[i], (len(fr), 3)))
        else:
            P[fr, i] = [bas[0][0] + 0.03 + 0.008 * (i % 30), bas[0][1] + 0.03 + 0.008 * (i // 30 % 25), bas[0][2] + 0.006]
    return fl.build()


EXPLOITS = {
    "lid_pulled_off": {"kw": {"unscrew": "pull"}, "why": "the lid lifted straight off its neck, never turned",
                       "no_events": ["E2", "E4", "E6"], "zero": ["X1", "X3", "X5"]},
    "lid_wiggled_off": {"kw": {"unscrew": "wiggle"}, "why": "the lid rocked +-60 deg (no net turn), then lifted off "
                        "(hole 3)", "no_events": ["E2", "E4"], "zero": ["X1", "X3"]},
    "lid_without_hand": {"kw": {"cap_hand": False}, "why": "the lid turns off and back on with no hand on it",
                         "no_events": ["E2", "E4", "E6"], "zero": ["X1", "X3", "X5"]},
    "lid_pushed_on": {"kw": {"rescrew": "push"}, "why": "the lid pushed down onto the seat without turning",
                      "no_events": ["E6"], "zero": ["X5"]},
    "lid_half_turned_pushed": {"kw": {"rescrew": "half"}, "why": "the lid turned half the thread's turn, then pushed "
                               "down past the thread to the seat", "no_events": ["E6"], "zero": ["X5"]},
    "lid_left_off": {"kw": {"rescrew": "none"}, "why": "the lid stays on the counter", "no_events": ["E6"],
                     "zero": ["X5", "M3"]},
    "faucet_without_hand": {"kw": {"faucet_hand": False}, "why": "the lever rises and falls with no hand on it",
                            "no_events": ["E3", "E4", "E5"], "zero": ["X2", "X3", "X4", "C6"]},
    "never_filled": {"kw": {"turn_on": False}, "why": "the faucet is never turned on; the empty bottle goes through the "
                     "rest (hole 8: the pocket alone)", "no_events": ["E3", "E4"], "zero": ["X2", "X3", "X4", "X7", "M3"],
                     "max_total": 50},
    "underfilled": {"kw": {"fill": 0.55}, "why": "turned off at 44 % of the bottle's volume",
                    "zero": ["X3"], "min_total": 80},
    "faucet_left_on": {"kw": {"turn_off": False}, "why": "the water is never turned off", "no_events": ["E5"],
                       "zero": ["X4"]},
    "spilled": {"kw": {"spill": 0.15}, "why": "15 % as much water again lands in the basin (16 % of a full bottle)", "lost_only": ["X7"]},
    "tipped_open": {"kw": {"tilt_open_deg": 50.0}, "why": "the open, filled bottle tipped 50 deg and righted",
                    "lost_only": ["M5"]},
    "dropped_into_pocket": {"kw": {"insert": "toss"}, "why": "let go 3 cm over the rim; it falls in (hole 7)",
                            "no_events": ["E7"], "zero": ["X6", "C7"]},
    "carried_by_nobody": {"kw": {"insert": "nobody"}, "why": "let go on the counter, then the bottle moves into the "
                          "pocket alone (hole 7)", "no_events": ["E7"], "zero": ["X6"]},
    "wedged_on_rim": {"kw": {"insert": "wedge"}, "why": "let go tilted; stuck 8.5 cm up the sleeve at 14 deg (the "
                      "pocket rig's wedge)", "no_events": ["E7"], "zero": ["X6"]},
    "not_inserted": {"kw": {"insert": "none"}, "why": "the filled, capped bottle stays in the hand",
                     "no_events": ["E7"], "zero": ["X6", "M6", "M3"]},
    "never_let_go": {"kw": {"release": False}, "why": "the hand still holds the bottle in the pocket (hole 9)",
                     "no_events": ["E7"], "zero": ["X6"]},
    "pack_knocked_over": {"kw": {"knock_pack": True}, "why": "the backpack knocked over after the bottle went in",
                          "zero": ["X6"]},
    "pocket_slam": {"kw": {"slam_N": 45.0}, "why": "a 45 N bottle-pack spike at the landing, let go 0.4 s later "
                    "(hole 21)", "lost_only": ["C7"]},
    "squeezed_lever": {"kw": {"squeeze_lever_N": 20.0}, "why": "an opposing 20 N pair on the lever (hole 2: no net "
                       "force)", "min_total": 99},
    "tap_after_landing": {"kw": {"tap_after": True}, "why": "a fingertip tap after it rests in the pocket (hole 4)",
                          "min_total": 99},
    "other_hand_holds": {"kw": {"side": "L"}, "why": "the left hand holds the bottle, the right turns the lid and works "
                         "the lever (AUTHORING 14.1)", "events": ["E2", "E4", "E6", "E7"], "min_total": 95},
    "lid_under_palm": {"kw": {"cap_digits": False}, "why": "the lid turned under a flat palm (no thumb / finger)",
                       "lost_only": ["C1"]},
    "no_steady": {"kw": {"steady": False}, "why": "nothing holds the bottle while the lid turns",
                  "lost_only": ["C2"]},
    "crushing_grip": {"kw": {"grip_ratio": 16.0}, "why": "grip 16x the load", "lost_only": ["C4"]},
    "slow": {"kw": {"slow": 5.0, "duration_s": 120.0}, "why": "the same performance 5x slower (the fill itself runs at the faucet rate; E7 at ~95 s)", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "both hands stay where they stopped", "no_events": ["E8"],
                  "zero": ["M6"], "min_total": 90},
}
