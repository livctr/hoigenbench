"""refill_soap fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck refill_soap`). success_log() is the scripted ideal: the right hand opens
the door (80 deg), takes the refill out to (0.10, 0.16), unscrews the pump head and the refill cap (each turned
counter-clockwise through the thread's 390 deg while rising one pitch per turn, the left hand on the bottle), pours
75 % of the soap into the dispenser with the refill tilted 120 deg, screws both closures back on (clockwise, lowering to
the seat), puts the refill back in the cabinet, closes the door, and both hands go home. Closure-bottle contacts are
written explicitly while a closure is on its neck (the rest log's constraint contacts are object-object, which the kit
does not carry). Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
CAB, DISP, PUMP, REF, RCAP = "cabinet", "dispenser", "pump", "refill", "refill_cap"
REF_SPOT = np.array([0.04, 0.15, 0.74])
PUMP_SPOT = np.array([-0.17, 0.10, 0.74])
RCAP_SPOT = np.array([0.12, 0.06, 0.74])


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 150.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def turn_keys(fl, cap, t0, t1, bottle, sign, h0, h1, total=None):
    """Closure keyframes turning about its bottle's axis by `sign` * total (CCW +) from height h0 to h1 (bottle frame)
    over [t0, t1], in 60 deg steps (the slerp takes the short way)."""
    c = fl.obj_const(cap)
    total = float(c["phi_eng"]) if total is None else total
    pb, qb = fl.obj_pose(bottle, t0)
    _, q0 = fl.obj_pose(cap, t0)
    n = int(np.ceil(total / (60 * DEG)))
    keys = []
    for k in range(n + 1):
        u = k / n
        a = sign * total * u
        h = h0 + (h1 - h0) * u
        keys.append((t0 + (t1 - t0) * u, pb + S.qrot(qb, np.array([0, 0, h])), S.qmul(qz(a), q0)))
    return keys


def ride(fl, cap, bottle, t0, t1=None):
    """The closure rides on its bottle over [t0, t1) at its bottle-relative pose of frame f(t0) (objects do not carry
    each other in the kit)."""
    i, j = fl.oi(cap), fl.oi(bottle)
    f0 = fl.f(t0)
    fr = fl.fr(t0, t1)
    rp = S.qinvrot(fl.obj_quat[f0, j], fl.obj_pos[f0, i] - fl.obj_pos[f0, j])
    rq = S.qmul(S.qconj(fl.obj_quat[f0, j]), fl.obj_quat[f0, i])
    fl.obj_pos[fr, i] = fl.obj_pos[fr, j] + S.qrot(fl.obj_quat[fr, j], np.broadcast_to(rp, (len(fr), 3)))
    fl.obj_quat[fr, i] = S.qmul(fl.obj_quat[fr, j], np.broadcast_to(rq, (len(fr), 4)))


def cap_contact(fl, cap, bottle, fr):
    fr = np.asarray(fr, np.int64)
    if fr.size == 0:
        return
    p, _ = fl.obj_pose(cap)
    fl.contact(cap, bottle, fr, p[fr], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)


def success_log(*, slow: float = 1.0, pour_frac: float = 0.75, spill: float = 0.01, pour_side: str = "R",
                push_out: bool = False, pull_caps: bool = False, push_caps_on: bool = False, fake_pour: bool = False,
                return_refill: bool = True, close_door: bool = True, home: bool = True, steady: bool = True,
                contactless_out: bool = False, toss_in: bool = False, wiggle_caps: bool = False,
                duration_s: float = 150.0, rim_overlap: bool = False, slam_N: float = 0.0):
    """The ideal and its variants: push_out (the refill slid out by the palm, never grasped), pull_caps (both
    closures lifted straight off, no turning), push_caps_on (closures pushed back down onto the seat without turning),
    fake_pour (particles appear in the dispenser while the refill stays upright on the table), pour_side ("L": the left
    hand pours), return_refill / close_door / home off, steady off (no hand on the bottle while its closure turns),
    contactless_out (the refill glides out of the cabinet with no body contact: a tampered log), toss_in (the refill let
    go 0.5 s into the return carry and flying into the cabinet), wiggle_caps (both closures rocked +-60 deg six times,
    no net turn, then lifted off: a tampered log), slam_N (CHOICE RS-2: a refill-cabinet spike of that force at
    the return landing, 0.4 s before the hand lets go)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 95.0 * k + 5.0))
    T = lambda x: x * k
    c_p, c_r = fl.obj_const(PUMP), fl.obj_const(RCAP)
    # ---- door open
    lay_h = fl.reach("R", CAB, T(0.5), T(1.5))
    fl.grasp("R", CAB, T(1.5), T(3.0), lay_h)
    fl.actuate(CAB, [(T(1.6), 0.0), (T(2.9), 80 * DEG)])
    # ---- refill out
    p_ref0, q_ref0 = fl.obj_pose(REF, 0.0)
    if push_out:
        fl.reach("R", REF, T(3.0), T(4.2))
        fl.slide("R", REF, T(4.2), T(6.5), REF_SPOT[:2] - p_ref0[:2])
    elif contactless_out:
        fl.move(REF, [(T(4.3), p_ref0, q_ref0), (T(4.7), p_ref0 + [0, -0.01, 0.012], q_ref0),
                      (T(5.8), p_ref0 + [-0.05, -0.12, 0.03], q_ref0), (T(6.6), REF_SPOT, q_ref0)],
                support_after="table")
    else:
        lay_r = fl.reach("R", REF, T(3.0), T(4.2), style="wrap")
        fl.grasp("R", REF, T(4.2), T(7.0), lay_r, force=2.0)
        fl.move(REF, [(T(4.3), p_ref0, q_ref0), (T(4.7), p_ref0 + [0, -0.01, 0.012], q_ref0),
                      (T(5.8), p_ref0 + [-0.05, -0.12, 0.03], q_ref0), (T(6.6), REF_SPOT, q_ref0)],
                support_after="table")
    ride(fl, RCAP, REF, 0.0, T(14.3))
    # ---- pump head off: L steadies the dispenser, R turns the collar
    h_seat_p, h_free_p = float(c_p["h_seat"]), float(c_p["h_free"])
    h_seat_r, h_free_r = float(c_r["h_seat"]), float(c_r["h_free"])
    if steady:
        lay_dl = fl.reach("L", DISP, T(5.5), T(7.0), style="wrap")
        fl.grasp("L", DISP, T(7.0), T(12.5), lay_dl, force=4.0)
    lay_p = fl.reach("R", PUMP, T(7.0), T(8.0), style="pinch", height=0.008)
    fl.grasp("R", PUMP, T(8.0), T(12.0), lay_p, force=4.0)
    if wiggle_caps:
        pb, qb = fl.obj_pose(DISP, T(8.2))
        _, q0p = fl.obj_pose(PUMP, T(8.2))
        keys = [(T(8.2 + 0.18 * i), None, S.qmul(qz((60 if i % 2 else -60) * DEG * (i < 12)), q0p)) for i in range(13)]
        fl.move(PUMP, keys)
        fl.move(PUMP, [(T(10.4), None, None), (T(10.5), pb + S.qrot(qb, [0, 0, h_free_p + 0.004]), None)])
        t_off_p = T(10.5)
    elif pull_caps:
        pb, qb = fl.obj_pose(DISP, T(8.2))
        fl.move(PUMP, [(T(8.2), None, None), (T(10.5), pb + S.qrot(qb, [0, 0, h_free_p + 0.004]), None)])
        t_off_p = T(10.5)
    else:
        fl.move(PUMP, turn_keys(fl, PUMP, T(8.2), T(10.5), DISP, +1, h_seat_p, h_free_p))
        t_off_p = T(10.5)
    cap_contact(fl, PUMP, DISP, fl.fr(0.0, t_off_p))
    fl.move(PUMP, [(t_off_p, None, None), (T(10.9), fl.obj_pose(PUMP, t_off_p)[0] + [0, 0, 0.02], None),
                   (T(11.9), PUMP_SPOT, None)], support_after="table")
    # ---- refill cap off: L steadies the refill
    if steady:
        lay_rl = fl.reach("L", REF, T(12.5), T(13.5), style="wrap")
        fl.grasp("L", REF, T(13.5), T(19.0), lay_rl, force=4.0)
    lay_c = fl.reach("R", RCAP, T(12.5), T(14.0), style="pinch", height=0.008)
    fl.grasp("R", RCAP, T(14.0), T(18.0), lay_c, force=4.0)
    if wiggle_caps:
        pb, qb = fl.obj_pose(REF, T(14.2))
        _, q0c = fl.obj_pose(RCAP, T(14.2))
        keys = [(T(14.2 + 0.18 * i), None, S.qmul(qz((60 if i % 2 else -60) * DEG * (i < 12)), q0c)) for i in range(13)]
        fl.move(RCAP, keys)
        fl.move(RCAP, [(T(16.4), None, None), (T(16.5), pb + S.qrot(qb, [0, 0, h_free_r + 0.004]), None)])
    elif pull_caps:
        pb, qb = fl.obj_pose(REF, T(14.2))
        fl.move(RCAP, [(T(14.2), None, None), (T(16.5), pb + S.qrot(qb, [0, 0, h_free_r + 0.004]), None)])
    else:
        fl.move(RCAP, turn_keys(fl, RCAP, T(14.2), T(16.5), REF, +1, h_seat_r, h_free_r))
    t_off_r = T(16.5)
    cap_contact(fl, RCAP, REF, fl.fr(0.0, t_off_r))
    fl.move(RCAP, [(t_off_r, None, None), (T(16.9), fl.obj_pose(RCAP, t_off_r)[0] + [0, 0, 0.02], None),
                   (T(17.9), RCAP_SPOT, None)], support_after="table")
    # ---- pour
    mz = float(fl.obj_const(REF)["mouth_z"])
    pd, _ = fl.obj_pose(DISP, T(20.0))
    mouth_d = pd + np.array([0.0, 0.0, float(fl.obj_const(DISP)["mouth_z"])])
    tilt_q = S.qmul(np.array([np.cos(-60 * DEG), 0.0, np.sin(-60 * DEG), 0.0]), q_ref0)   # 120 deg about +y, mouth -x
    p_tilt = mouth_d + np.array([0.008, 0.0, 0.006]) - S.qrot(tilt_q, np.array([0, 0, mz]))
    up_q = q_ref0
    pour_args = (T(24.0), T(30.0)) if fake_pour else (T(24.0), T(31.0))
    if not fake_pour:
        side = pour_side
        lay_pr = fl.reach(side, REF, T(19.0), T(20.0), style="wrap")
        fl.grasp(side, REF, T(20.0), T(35.0), lay_pr, force=2.0)
        fl.move(REF, [(T(20.2), None, None), (T(21.5), REF_SPOT + [-0.02, 0.0, 0.10], up_q),
                      (T(24.0), p_tilt, tilt_q), (T(31.5), p_tilt, tilt_q), (T(33.0), REF_SPOT + [-0.02, 0, 0.10], up_q),
                      (T(34.0), REF_SPOT, up_q)], support_after="table")
        if steady:
            lay_dl2 = fl.reach("L", DISP, T(19.0), T(20.5), style="wrap")
            fl.grasp("L", DISP, T(20.5), T(33.0), lay_dl2, force=4.0)
    # ---- refill cap back on (L steadies the refill)
    def screw_on(cap, bottle, t0, h_seat, h_free, lay_side_t, steady_t):
        if steady:
            lay_b = fl.reach("L", bottle, steady_t[0], steady_t[1], style="wrap")
            fl.grasp("L", bottle, steady_t[1], steady_t[2], lay_b, force=4.0)
        lay = fl.reach("R", cap, t0, t0 + T(1.0), style="pinch", height=0.008)
        fl.grasp("R", cap, t0 + T(1.0), t0 + T(6.0), lay, force=4.0)
        pb, qb = fl.obj_pose(bottle, t0 + T(1.0))
        top = pb + S.qrot(qb, np.array([0, 0, h_free + 0.0003]))
        fl.move(cap, [(t0 + T(1.1), None, None), (t0 + T(1.6), top + [0, 0, 0.02], None), (t0 + T(2.2), top, None)])
        if push_caps_on:
            fl.move(cap, [(t0 + T(2.2), None, None), (t0 + T(4.8), pb + S.qrot(qb, np.array([0, 0, h_seat])), None)])
        else:
            fl.move(cap, turn_keys(fl, cap, t0 + T(2.2), t0 + T(4.8), bottle, -1, h_free + 0.0003, h_seat))
        cap_contact(fl, cap, bottle, fl.fr(t0 + T(2.2), fl.T / fl.hz))
        return t0 + T(4.8)
    t_seat_r = screw_on(RCAP, REF, T(36.0), h_seat_r, h_free_r, None, (T(35.0), T(36.5), T(42.5)))
    screw_on(PUMP, DISP, T(43.0), h_seat_p, h_free_p, None, (T(42.5), T(43.5), T(49.5)))
    # ---- refill back, door closed, home
    t = T(50.0)
    if return_refill:
        lay_b = fl.reach("R", REF, t, t + T(1.2), style="wrap")
        fl.grasp("R", REF, t + T(1.2), t + (T(1.7) if toss_in else T(4.4)), lay_b, force=2.0)
        fl.move(REF, [(t + T(1.3), None, None), (t + T(2.2), REF_SPOT + [-0.05, -0.04, 0.04], q_ref0),
                      (t + T(3.2), p_ref0 + [0, -0.01, 0.012], q_ref0), (t + T(4.0), p_ref0, q_ref0)],
                support_after=f"{CAB}_mount")
        if slam_N:
            fr = fl.fr(t + T(4.0), t + T(4.05))
            fl.contact(REF, f"{CAB}_mount", fr, fl.obj_pose(REF)[0][fr], [0.0, 0.0, -1.0], force=slam_N)
        t += T(5.0)
    if close_door:
        lay_h2 = fl.reach("R", CAB, t, t + T(1.2))
        fl.grasp("R", CAB, t + T(1.2), t + T(3.2), lay_h2)
        fl.actuate(CAB, [(t + T(1.3), 80 * DEG), (t + T(3.0), 0.0)])
        t += T(3.5)
    ride(fl, RCAP, REF, t_seat_r)
    fl.pour(REF, DISP, *pour_args, frac=pour_frac, spill=spill)
    if home:
        fl.home("R", t, t + T(1.5))
        fl.home("L", T(49.6), T(51.0))
    if rim_overlap:
        from hoigenbench.rubric.containers import Profile
        Ps, Pd = Profile(fl.obj_const(REF)["interior_profile"]), Profile(fl.obj_const(DISP)["interior_profile"])
        ps, qs = fl.obj_pose(REF)
        pd, qd = fl.obj_pose(DISP)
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
    "push_refill_out": {"kw": {"push_out": True}, "events": ["E3"], "lost_only": ["M5"],
                        "why": "the refill slid out of the cabinet by the palm: taken out (AUTHORING 14 hole 5: any hand "
                               "shape); only the manner items move"},
    "refill_out_contactless": {"kw": {"contactless_out": True}, "no_events": ["E3"], "zero": ["X2"],
                               "why": "the refill glides out with no body contact (a tampered log)"},
    "refill_tossed_in": {"kw": {"toss_in": True}, "no_events": ["E10"], "zero": ["X8"],
                         "why": "the refill let go 0.5 s into the return carry, flying into the cabinet (hole 7)"},
    "caps_wiggled_off": {"kw": {"wiggle_caps": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4", "X5"],
                         "why": "both closures rocked +-60 deg six times (no net turn), then lifted off (hole 3)"},
    "caps_pulled_off": {"kw": {"pull_caps": True}, "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4", "X5"],
                        "why": "both closures lifted straight off without turning (a tampered thread)"},
    "caps_pushed_on": {"kw": {"push_caps_on": True}, "no_events": ["E8", "E9"], "zero": ["X6", "X7"],
                       "why": "both closures pushed down onto the seat without turning"},
    "fake_pour": {"kw": {"fake_pour": True}, "no_events": ["E6", "E7"], "zero": ["X5"], "gated": ["X10", "M6", "C1", "C5"],
                  "why": "particles appear in the dispenser while the refill stands upright on the table"},
    "big_spill": {"kw": {"pour_frac": 0.2, "spill": 0.5}, "zero": ["X5", "X10"],
                  "why": "most of the soap misses the dispenser"},
    "left_pours": {"kw": {"pour_side": "L", "steady": False}, "zero": ["C3", "C5"], "min_total": 80,
                   "why": "the left hand pours and nothing steadies the bottles: manner only, the outcomes stand"},
    "refill_not_returned": {"kw": {"return_refill": False}, "no_events": ["E10"], "zero": ["X8"],
                            "why": "the refill is left on the table"},
    "door_left_open": {"kw": {"close_door": False, "home": False}, "no_events": ["E11", "E12"], "zero": ["X9"],
                       "gated": ["X9", "M7"], "why": "the door is left open"},
    "no_steady": {"kw": {"steady": False}, "lost_only": ["C3"], "why": "nothing steadies a bottle while its closure turns"},
    "slow": {"kw": {"slow": 1.55}, "lost_only": ["M3"], "why": "1.55x slower (still inside the episode)"},
    "slam_setdown": {"kw": {"slam_N": 40.0}, "lost_only": ["C6"], "zero": ["C6"],
                     "why": "CHOICE RS-2: a 40 N refill-cabinet slam at the landing, let go 0.4 s later (hole 21: "
                            "C6 4/4 before the choice)"},
    "rim_overlap_no_pour": {"kw": {"pour_frac": 0.0, "rim_overlap": True}, "no_events": ["E6", "E7"], "max_total": 70,
                            "why": "CHOICE RS-1: nothing poured, but 20 particles still in the refill lie in the "
                                   "dispenser's +3 mm region where the fake's poses overlap (85.0 with E6 / E7 before)"},
}
