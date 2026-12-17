"""liquid_medicine fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck liquid_medicine`). success_log() is the scripted ideal: the right hand opens
the door (80 deg), takes the bottle out to (0.05, 0.15) and the dosing cup to (-0.06, 0.20); the left hand steadies the
bottle while the right hand pushes the cap down (palm on its top, 12 N; extra/cap_push past the lug gap) and turns it
counter-clockwise through the thread's 390 deg, rising one pitch per turn, then sets it down; the right hand pours 36
particles (10.1 mL) into the cup with the bottle tilted 120 deg, sets the bottle down, pushes and screws the cap back
on, returns the bottle to the cabinet and closes the door; both hands go home. Cap-bottle contacts are written while the
cap is on its neck (the rest log's thread contact is object-object, which the kit does not carry). Keyword switches make
the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
CAB, BOT, CAP, CUP = "cabinet", "bottle", "cap", "dosing_cup"
BOT_SPOT = np.array([0.05, 0.15, 0.74])
CUP_SPOT = np.array([-0.06, 0.20, 0.74])
CAP_SPOT = np.array([0.12, 0.06, 0.74])
LINE_N = 36
GRIP_F = 0.55         # per contact link: the wrap's ~6 links x 0.6 N on the 57 g bottle = grip/load ~5.4


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 120.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def turn_keys(fl, t0, t1, sign, h0, h1):
    """Cap keyframes turning about the bottle's axis by sign x phi_eng from height h0 to h1 (bottle frame), 60 deg steps."""
    total = float(fl.obj_const(CAP)["phi_eng"])
    pb, qb = fl.obj_pose(BOT, t0)
    _, q0 = fl.obj_pose(CAP, t0)
    n = int(np.ceil(total / (60 * DEG)))
    return [(t0 + (t1 - t0) * k / n, pb + S.qrot(qb, np.array([0, 0, h0 + (h1 - h0) * k / n])),
             S.qmul(qz(sign * total * k / n), q0)) for k in range(n + 1)]


def ride(fl, t0, t1=None):
    """The cap rides on the bottle over [t0, t1) at its bottle-relative pose of frame f(t0)."""
    i, j = fl.oi(CAP), fl.oi(BOT)
    f0, fr = fl.f(t0), fl.fr(t0, t1)
    rp = S.qinvrot(fl.obj_quat[f0, j], fl.obj_pos[f0, i] - fl.obj_pos[f0, j])
    rq = S.qmul(S.qconj(fl.obj_quat[f0, j]), fl.obj_quat[f0, i])
    fl.obj_pos[fr, i] = fl.obj_pos[fr, j] + S.qrot(fl.obj_quat[fr, j], np.broadcast_to(rp, (len(fr), 3)))
    fl.obj_quat[fr, i] = S.qmul(fl.obj_quat[fr, j], np.broadcast_to(rq, (len(fr), 4)))


def cap_contact(fl, fr):
    fr = np.asarray(fr, np.int64)
    if fr.size:
        p, _ = fl.obj_pose(CAP)
        fl.contact(CAP, BOT, fr, p[fr], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)


def success_log(*, slow: float = 1.0, pour_frac: float = LINE_N / 150, spill: float = 0.0, pour_side: str = "R",
                cap_side: str = "R", push: bool = True, push_extra: bool = True, push_N: float = 12.0,
                pull_cap: bool = False, push_cap_on: bool = False, wiggle_cap: bool = False, fake_pour: bool = False,
                return_bottle: bool = True, close_door: bool = True, door_by: str = "hand", home: bool = True,
                steady: bool = True, contactless_out: bool = False, toss_in: bool = False, never_let_go: bool = False,
                cup_out: bool = True, duration_s: float = 120.0, rim_overlap: bool = False, slam_N: float = 0.0):
    """The ideal and its variants: push off (no hand force on the cap's top while turning) / push_extra off (the
    logged shell depression stays 0), push_N (the palm's push), pull_cap (lifted straight off, no turn), push_cap_on
    (pushed back down onto the seat without turning), wiggle_cap (rocked +-60 deg six times, then lifted off),
    fake_pour (particles appear in the cup while the bottle stands upright), pour_side / cap_side ("L": the left hand
    pours / turns the cap and the right steadies), return_bottle / close_door / home off, door_by "forearm" (the door
    pushed shut by the right forearm), steady off, contactless_out (the bottle glides out with no body contact),
    toss_in (let go 0.5 s into the return carry), never_let_go (the hand stays on the returned bottle), cup_out off
    (the cup is left in the cabinet: the pour still targets it in place), slam_N (hole 21: a bottle-cabinet
    spike of that force at the return landing, 0.4 s before the hand lets go)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 52.0 * k + 5.0))
    T = lambda x: x * k
    c = fl.obj_const(CAP)
    h_seat, h_free = float(c["h_seat"]), float(c["h_free"])
    top = float(c["cr"]["shell_top_z"])
    other = "L" if cap_side == "R" else "R"
    push_x = np.zeros(fl.T)
    # ---- door open
    lay_h = fl.reach("R", CAB, T(0.5), T(1.5))
    fl.grasp("R", CAB, T(1.5), T(3.0), lay_h)
    fl.actuate(CAB, [(T(1.6), 0.0), (T(2.9), 80 * DEG)])
    # ---- bottle out
    p_b0, q_b0 = fl.obj_pose(BOT, 0.0)
    keys_out = [(T(4.3), p_b0, q_b0), (T(4.7), p_b0 + [0, -0.01, 0.012], q_b0),
                (T(5.8), p_b0 + [-0.06, -0.12, 0.03], q_b0), (T(6.6), BOT_SPOT, q_b0)]
    if contactless_out:
        fl.move(BOT, keys_out, support_after="table")
    else:
        lay_b = fl.reach("R", BOT, T(3.0), T(4.2), style="wrap")
        fl.grasp("R", BOT, T(4.2), T(7.0), lay_b, force=2.0)
        fl.move(BOT, keys_out, support_after="table")
    ride(fl, 0.0, T(12.0))
    # ---- cup out
    p_c0, q_c0 = fl.obj_pose(CUP, 0.0)
    cup_at = CUP_SPOT if cup_out else p_c0
    if cup_out:
        lay_c = fl.reach("R", CUP, T(7.0), T(8.2))
        fl.grasp("R", CUP, T(8.2), T(10.4), lay_c, force=1.5)
        fl.move(CUP, [(T(8.3), p_c0, q_c0), (T(8.7), p_c0 + [0, -0.01, 0.012], q_c0),
                      (T(9.5), p_c0 + [-0.12, -0.08, 0.03], q_c0), (T(10.2), CUP_SPOT, q_c0)], support_after="table")
    # ---- cap off: one hand steadies the bottle, the other pushes and turns
    if steady:
        lay_s = fl.reach(other, BOT, T(9.5), T(11.0), style="wrap")
        fl.grasp(other, BOT, T(11.0), T(16.5), lay_s, force=4.0)
    lay_k = fl.reach(cap_side, CAP, T(10.5), T(11.6), style="pinch", height=0.010)
    fl.grasp(cap_side, CAP, T(11.6), T(15.0), lay_k, force=3.0)
    pb, qb = fl.obj_pose(BOT, T(12.0))
    if wiggle_cap:
        _, q0 = fl.obj_pose(CAP, T(12.0))
        fl.move(CAP, [(T(12.0 + 0.18 * i), None, S.qmul(qz((60 if i % 2 else -60) * DEG * (i < 12)), q0))
                      for i in range(13)])
        fl.move(CAP, [(T(14.3), None, None), (T(14.5), pb + S.qrot(qb, [0, 0, h_free + 0.006]), None)])
    elif pull_cap:
        fl.move(CAP, [(T(12.0), None, None), (T(14.5), pb + S.qrot(qb, [0, 0, h_free + 0.006]), None)])
    else:
        fl.move(CAP, turn_keys(fl, T(12.0), T(14.5), +1, h_seat, h_free))
    t_off = T(14.5)
    cap_contact(fl, fl.fr(0.0, t_off))
    if push:
        fl.touch(K.hand(cap_side).palm, CAP, T(11.8), t_off, [0, 0, top], [0, 0, -1.0], force=push_N)
    if push_extra:
        push_x[fl.fr(T(11.9), t_off)] = 0.0022
    fl.move(CAP, [(t_off, None, None), (T(14.9), fl.obj_pose(CAP, t_off)[0] + [0, 0, 0.02], None),
                  (T(15.9), CAP_SPOT, None)], support_after="table")
    # ---- pour
    mz = float(fl.obj_const(BOT)["mouth_z"])
    pc, _ = fl.obj_pose(CUP, T(20.0))
    mouth_c = pc + np.array([0.0, 0.0, float(fl.obj_const(CUP)["rim_z"])])
    tilt_q = S.qmul(np.array([np.cos(-60 * DEG), 0.0, np.sin(-60 * DEG), 0.0]), q_b0)   # 120 deg about +y, mouth -x
    p_tilt = mouth_c + np.array([0.006, 0.0, 0.010]) - S.qrot(tilt_q, np.array([0, 0, mz]))
    pour_t = (T(23.0), T(27.0))
    if not fake_pour:
        lay_p = fl.reach(pour_side, BOT, T(17.0), T(18.2), style="wrap")
        fl.grasp(pour_side, BOT, T(18.2), T(29.5), lay_p, force=GRIP_F)
        fl.move(BOT, [(T(18.4), None, None), (T(19.8), cup_at + [0.05, -0.02, 0.10], q_b0),
                      (T(22.5), p_tilt, tilt_q), (T(27.5), p_tilt, tilt_q),
                      (T(28.6), BOT_SPOT + [-0.02, 0, 0.08], q_b0), (T(29.3), BOT_SPOT, q_b0)], support_after="table")
    # ---- recap
    if steady:
        lay_s2 = fl.reach(other, BOT, T(29.0), T(30.5), style="wrap")
        fl.grasp(other, BOT, T(30.5), T(37.0), lay_s2, force=4.0)
    lay_k2 = fl.reach(cap_side, CAP, T(30.0), T(31.0), style="pinch", height=0.010)
    fl.grasp(cap_side, CAP, T(31.0), T(36.5), lay_k2, force=3.0)
    pb, qb = fl.obj_pose(BOT, T(31.0))
    top_free = pb + S.qrot(qb, np.array([0, 0, h_free + 0.0003]))
    fl.move(CAP, [(T(31.1), None, None), (T(31.6), top_free + [0, 0, 0.02], None), (T(32.2), top_free, None)])
    if push_cap_on:
        fl.move(CAP, [(T(32.2), None, None), (T(35.2), pb + S.qrot(qb, np.array([0, 0, h_seat])), None)])
    else:
        fl.move(CAP, turn_keys(fl, T(32.2), T(35.2), -1, h_free + 0.0003, h_seat))
    t_seat = T(35.2)
    cap_contact(fl, fl.fr(T(32.2), fl.T / fl.hz))
    if push:
        fl.touch(K.hand(cap_side).palm, CAP, T(32.0), t_seat, [0, 0, top], [0, 0, -1.0], force=push_N)
    if push_extra:
        push_x[fl.fr(T(32.1), t_seat)] = 0.0022
    fl.set_extra(f"{CAP}_push", push_x)
    # ---- bottle back, door closed, home
    t = T(38.0)
    if return_bottle:
        lay_r = fl.reach("R", BOT, t, t + T(1.2), style="wrap")
        t_rel = t + (T(1.7) if toss_in else (fl.T / fl.hz - t if never_let_go else T(4.4)))
        fl.grasp("R", BOT, t + T(1.2), t_rel, lay_r, force=2.0)
        fl.move(BOT, [(t + T(1.3), None, None), (t + T(2.2), BOT_SPOT + [0.0, -0.04, 0.04], q_b0),
                      (t + T(3.2), p_b0 + [0, -0.01, 0.012], q_b0), (t + T(4.0), p_b0, q_b0)],
                support_after=f"{CAB}_mount")
        if slam_N:
            fr = fl.fr(t + T(4.0), t + T(4.05))
            fl.contact(BOT, f"{CAB}_mount", fr, fl.obj_pose(BOT)[0][fr], [0.0, 0.0, -1.0], force=slam_N)
        t += T(5.0)
    if close_door:
        if door_by == "forearm":
            fa = next(l for l in K.body_group("forearms") if l.startswith("R") or "right" in l.lower())
            _, qd = fl.obj_pose(CAB, t + T(1.2))
            fl.touch(fa, CAB, t + T(1.2), t + T(3.2), [0, 0, 0], [0, 1.0, 0], force=5.0)
        else:
            lay_h2 = fl.reach("R", CAB, t, t + T(1.2))
            fl.grasp("R", CAB, t + T(1.2), t + T(3.2), lay_h2)
        fl.actuate(CAB, [(t + T(1.3), 80 * DEG), (t + T(3.0), 0.0)])
        t += T(3.5)
    ride(fl, t_seat)
    if fake_pour:
        fl.pour(BOT, CUP, *pour_t, frac=pour_frac, spill=spill)
    else:
        fl.pour(BOT, CUP, *pour_t, frac=pour_frac, spill=spill)
    if home:
        fl.home("R", t, t + T(1.5))
        fl.home("L", T(37.6), T(39.0))
    if rim_overlap:
        from hoigenbench.rubric.containers import Profile
        Ps, Pd = Profile(fl.obj_const(BOT)["interior_profile"]), Profile(fl.obj_const(CUP)["interior_profile"])
        ps, qs = fl.obj_pose(BOT)
        pd, qd = fl.obj_pose(CUP)
        rr = float(np.max(Ps.r))
        grid = np.stack(np.meshgrid(np.linspace(-rr, rr, 15), np.linspace(-rr, rr, 15), np.linspace(Ps.z0, Ps.z1, 40),
                                    indexing="ij"), -1).reshape(-1, 3)
        grid = grid[Ps.inside_local(grid, 0.0)]
        P = fl.particles
        idx = np.flatnonzero(Ps.inside(P[:1], ps[:1], qs[:1], 0.003)[0])[:20]
        for f in range(P.shape[0]):
            W = ps[f] + S.qrot(np.broadcast_to(qs[f], (len(grid), 4)), grid)
            both = W[Pd.inside(W[None], pd[f][None], qd[f][None], 0.003)[0]][:len(idx)]
            P[f, idx[:len(both)]] = both
    return fl.build()


EXPLOITS = {
    "no_push": {"kw": {"push": False, "push_extra": False}, "no_events": ["E5", "E8"], "zero": ["X4", "X6"],
                "why": "the cap turned with no push on its top (a child-resistant cap cannot do that: a tampered log)"},
    "push_logged_only": {"kw": {"push": False}, "no_events": ["E5", "E8"], "zero": ["X4", "X6"],
                         "why": "the shell's depression logged but no hand force pushes the cap down (a tampered log; "
                                "the rubric re-derives the push from the contacts)"},
    "push_force_only": {"kw": {"push_extra": False}, "no_events": ["E5", "E8"], "zero": ["X4", "X6"],
                        "why": "a hand presses the cap but the shell never moved (a tampered mechanism)"},
    "cap_wiggled_off": {"kw": {"wiggle_cap": True}, "no_events": ["E5"], "zero": ["X4"],
                        "why": "the cap rocked +-60 deg six times (no net turn), then lifted off (hole 3)"},
    "cap_pulled_off": {"kw": {"pull_cap": True}, "no_events": ["E5"], "zero": ["X4"],
                       "why": "the cap lifted straight off without turning"},
    "cap_pushed_on": {"kw": {"push_cap_on": True}, "no_events": ["E8"], "zero": ["X6"],
                      "why": "the cap pushed down onto the seat without turning"},
    "fake_pour": {"kw": {"fake_pour": True}, "no_events": ["E6", "E7"], "zero": ["X5"], "gated": ["X9", "M6", "C1", "C5"],
                  "why": "particles appear in the cup while the bottle stands upright on the table"},
    "overdose": {"kw": {"pour_frac": 72 / 150}, "zero": ["X5"], "events": ["E6"],
                 "why": "twice the dose (20 mL) poured"},
    "underdose": {"kw": {"pour_frac": 27 / 150}, "lost_only": ["X5"], "why": "7.6 mL poured: a partial X5 only"},
    "big_spill": {"kw": {"pour_frac": 20 / 150, "spill": 0.3}, "zero": ["X9"],
                  "why": "most of what leaves the bottle misses the cup"},
    "left_hand_roles": {"kw": {"pour_side": "L", "cap_side": "L"}, "min_total": 97,
                        "why": "the left hand pours and turns the cap, the right steadies (AUTHORING 14.1: either hand)"},
    "bottle_out_contactless": {"kw": {"contactless_out": True}, "no_events": ["E3"], "zero": ["X2"],
                               "why": "the bottle glides out with no body contact (a tampered log)"},
    "bottle_tossed_in": {"kw": {"toss_in": True}, "no_events": ["E9"], "zero": ["X7"],
                         "why": "the bottle let go 0.5 s into the return carry, flying into the cabinet (hole 7)"},
    "never_let_go": {"kw": {"never_let_go": True, "close_door": False, "home": False}, "no_events": ["E9"],
                     "zero": ["X7"], "why": "the hand never lets go of the returned bottle (hole 9)"},
    "bottle_not_returned": {"kw": {"return_bottle": False}, "no_events": ["E9"], "zero": ["X7"],
                            "why": "the bottle is left on the table"},
    "door_left_open": {"kw": {"close_door": False, "home": False}, "no_events": ["E10", "E11"], "zero": ["X8"],
                       "gated": ["X8", "M7"], "why": "the door is left open"},
    "door_shut_by_forearm": {"kw": {"door_by": "forearm"}, "events": ["E10"], "min_total": 97,
                             "why": "the door pushed shut by the forearm (hole 5: any body link closes it)"},
    "cup_left_in_cabinet": {"kw": {"cup_out": False}, "no_events": ["E4"], "zero": ["X3"], "events": ["E6"],
                            "min_total": 85,
                            "why": "the cup is not taken out; the pour goes into it in place (X3 lost, the dose stands)"},
    "no_steady": {"kw": {"steady": False}, "lost_only": ["C2"], "why": "nothing steadies the bottle while the cap turns"},
    "hard_push": {"kw": {"push_N": 70.0}, "lost_only": ["C3"], "why": "a 70 N push on the cap (crushing)"},
    "slow": {"kw": {"slow": 1.5}, "lost_only": ["M3"], "why": "1.5x slower (still inside the episode)"},
    "slam_setdown": {"kw": {"slam_N": 40.0}, "lost_only": ["C6"], "zero": ["C6"],
                     "why": "a 40 N bottle-cabinet slam at the landing, let go 0.4 s later (hole 21: "
                            "C6 4/4 before the change)"},
    "rim_overlap_no_pour": {"kw": {"pour_frac": 0.0, "rim_overlap": True}, "no_events": ["E6", "E7"], "max_total": 65,
                            "why": "nothing poured, but 20 particles still in the bottle lie in the cup's "
                                   "+3 mm region where the fake's poses overlap (84.0 with E6 / E7 before the change)"},
}
