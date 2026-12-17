"""sippy_cup fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log() is the
scripted ideal: the left hand steadies the milk bottle while the right unscrews its cap (one engaged turn) and sets it
down; the right hand pours to 3/4 of the cup; the cap is screwed back on; the left hand steadies the cup while the right
presses the lid on until it snaps; both hands go home. refill_soap's cap helpers. Keyword switches make the exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
JUG, CAP, CUP, LID = "jug", "jug_cap", "cup", "cup_lid"
CAP_SPOT = np.array([-0.30, 0.16, 0.74])


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def turn_keys(fl, t0, t1, sign, h0, h1, total):
    """refill_soap's: the cap turning about the bottle axis by sign * total from height h0 to h1 (60 deg steps)."""
    pb, qb = fl.obj_pose(JUG, t0)
    _, q0 = fl.obj_pose(CAP, t0)
    n = int(np.ceil(total / (60 * DEG)))
    return [(t0 + (t1 - t0) * k / n, pb + S.qrot(qb, np.array([0, 0, h0 + (h1 - h0) * k / n])),
             S.qmul(qz(sign * total * k / n), q0)) for k in range(n + 1)]


def ride(fl, obj, base, t0, t1=None):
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
        fl.contact(CAP, JUG, fr, p[fr], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)


def success_log(*, side: str = "R", fill: float = 0.75, spill: float = 0.01, pull_cap: bool = False,
                push_cap_on: bool = False, half_turn_cap: bool = False, recap: bool = True, fake_pour: bool = False, lid: str = "snap",
                lid_hand: bool = True, release_lid: bool = True, shove_cup: float = 0.0, press_force: float = 4.0,
                slow: float = 1.0, home: bool = True, wiggle_cap: bool = False, duration_s: float = 60.0,
                rim_dip: bool = False):
    """rim_dip (CHOICE SC-1, hole 22): the jug's mouth 0.5 cm over the cup's rim instead of 2 cm, and 20 particles
    still inside the jug lie where its interior overlaps the cup's +3 mm region on the pour frames."""
    k = float(slow)
    o = "L" if side == "R" else "R"
    fl = F.FakeLog(rest(), max(duration_s, 40.0 * k + 4.0))
    T = lambda v: v * k
    cc, lc = fl.obj_const(CAP), fl.obj_const(LID)
    h_seat, h_free, phi = float(cc["h_seat"]), float(cc["h_free"]), float(cc["phi_eng"])
    pj0, qj0 = fl.obj_pose(JUG, 0)
    pc0, qc0 = fl.obj_pose(CUP, 0)
    pl0, ql0 = fl.obj_pose(LID, 0)
    v_p = float((fl.C.get("particles") or {}).get("v_p", 2.8e-7))
    # ---- cap off: the other hand steadies the bottle, `side` turns the cap
    lay_b = fl.reach(o, JUG, T(0.5), T(1.5), style="wrap")
    fl.grasp(o, JUG, T(1.5), T(6.5), lay_b, force=4.0)
    lay_c = fl.reach(side, CAP, T(0.5), T(2.0), style="pinch", height=0.008)
    fl.grasp(side, CAP, T(2.0), T(6.0), lay_c, force=4.0)
    if wiggle_cap:
        _, q0 = fl.obj_pose(CAP, T(2.2))
        fl.move(CAP, [(T(2.2 + 0.18 * i), None, S.qmul(qz((60 if i % 2 else -60) * DEG * (i < 12)), q0)) for i in range(13)])
        fl.move(CAP, [(T(4.4), None, None), (T(4.5), pj0 + S.qrot(qj0, [0, 0, h_free + 0.006]), None)])
    elif pull_cap:
        fl.move(CAP, [(T(2.2), None, None), (T(4.5), pj0 + S.qrot(qj0, [0, 0, h_free + 0.006]), None)])
    else:
        fl.move(CAP, turn_keys(fl, T(2.2), T(4.5), +1, h_seat, h_free, phi))
    cap_contact(fl, fl.fr(0.0, T(4.5)))
    fl.move(CAP, [(T(4.5), None, None), (T(4.9), fl.obj_pose(CAP, T(4.5))[0] + [0, 0, 0.02], None),
                  (T(5.9), CAP_SPOT, None)], support_after="table")
    # ---- pour: `side` lifts the bottle and tips its mouth over the cup
    mz = float(fl.obj_const(JUG)["mouth_z"])
    mouth_c = pc0 + np.array([0.0, 0.0, float(fl.obj_const(CUP)["rim_z"]) + (0.005 if rim_dip else 0.02)])
    tilt_q = S.qmul(np.array([np.cos(60 * DEG), 0.0, np.sin(60 * DEG), 0.0]), qj0)       # 120 deg about +y: mouth to +x
    p_tilt = mouth_c + np.array([-0.012, 0.0, 0.0]) - S.qrot(tilt_q, np.array([0, 0, mz]))
    n_pour = int(round(fill * float(fl.obj_const(CUP)["V_cup"]) / v_p))
    t_p0, t_p1 = T(9.5), T(9.5) + max(2.0, n_pour / 120.0)
    if not fake_pour:
        lay_j = fl.reach(side, JUG, T(6.0), T(7.0), style="wrap")
        fl.grasp(side, JUG, T(7.0), t_p1 + T(2.6), lay_j, force=7.0 * 0.26 * 9.81 / max(len(lay_j["contacts"]), 1))
        fl.move(JUG, [(T(7.2), None, None), (T(8.2), pj0 + [0.05, 0.02, 0.10], qj0), (t_p0, p_tilt, tilt_q),
                      (t_p1, p_tilt, tilt_q), (t_p1 + T(1.2), pj0 + [0.05, 0.02, 0.10], qj0), (t_p1 + T(2.2), pj0, qj0)],
                support_after="table")
    # ---- milk: rides in the bottle; the poured share lands in the cup (or beside it: spill)
    P = fl.particles
    pj, qj = fl.obj_pose(JUG)
    pc, qc = fl.obj_pose(CUP)
    N = P.shape[1]
    loc_j = S.qinvrot(qj0, P[0] - pj0)
    for i in range(N):
        P[:, i] = pj + S.qrot(qj, loc_j[i])
    prof = fl.obj_const(CUP)["interior_profile"]
    z0, r0 = prof[0][0] + 0.004, prof[0][1] - 0.004
    loc = []
    zz = z0
    while len(loc) < N:
        for x in np.arange(-r0, r0 + 1e-9, 0.0045):
            for y in np.arange(-r0, r0 + 1e-9, 0.0045):
                if x * x + y * y <= r0 * r0:
                    loc.append((x, y, zz))
        zz += 0.0045
    loc = np.asarray(loc)
    n_sp = min(int(round(spill * n_pour)), N - n_pour)
    for m in range(n_pour + n_sp):
        ti = t_p0 + (t_p1 - t_p0) * m / max(n_pour + n_sp, 1)
        fr = fl.fr(ti + 0.1)
        if m < n_pour:
            P[fr, m] = pc[fr] + S.qrot(qc[fr], loc[m])
        else:
            P[fr, m] = [0.22 + 0.008 * (m % 10), 0.12 + 0.008 * (m // 10 % 10), 0.744]
    if rim_dip:
        from hoigenbench.rubric.containers import Profile
        Pj, Pc = Profile(fl.obj_const(JUG)["interior_profile"]), Profile(fl.obj_const(CUP)["interior_profile"])
        rr = float(np.max(Pj.r))
        grid = np.stack(np.meshgrid(np.linspace(-rr, rr, 15), np.linspace(-rr, rr, 15), np.linspace(Pj.z0, Pj.z1, 60),
                                    indexing="ij"), -1).reshape(-1, 3)
        grid = grid[Pj.inside_local(grid, 0.0)]
        idx = np.flatnonzero(Pj.inside(P[:1], pj[:1], qj[:1], 0.003)[0])[n_pour:n_pour + 20]
        for f in fl.fr(t_p0, t_p1):
            W = pj[f] + S.qrot(np.broadcast_to(qj[f], (len(grid), 4)), grid)
            both = W[Pc.inside(W[None], pc[f][None], qc[f][None], 0.003)[0]][:len(idx)]
            P[f, idx[:len(both)]] = both
    # ---- cap back on
    t_r = t_p1 + T(3.0)
    if recap:
        lay_b2 = fl.reach(o, JUG, t_r - T(1.0), t_r, style="wrap")
        fl.grasp(o, JUG, t_r, t_r + T(5.0), lay_b2, force=4.0)
        lay_c2 = fl.reach(side, CAP, t_r - T(1.0), t_r, style="pinch", height=0.008)
        fl.grasp(side, CAP, t_r, t_r + T(4.8), lay_c2, force=4.0)
        top = pj0 + S.qrot(qj0, np.array([0, 0, h_free + 0.0003]))
        fl.move(CAP, [(t_r + T(0.1), None, None), (t_r + T(0.6), top + [0, 0, 0.02], qj0), (t_r + T(1.2), top, qj0)])
        if push_cap_on:
            fl.move(CAP, [(t_r + T(1.2), None, None), (t_r + T(3.8), pj0 + S.qrot(qj0, [0, 0, h_seat]), None)])
        elif half_turn_cap:                           # task v2: half the thread's turn, then pressed down past it
            h_mid = h_free + 0.0003 - 0.5 * (h_free + 0.0003 - h_seat)
            fl.move(CAP, turn_keys(fl, t_r + T(1.2), t_r + T(2.5), -1, h_free + 0.0003, h_mid, 0.5 * phi))
            fl.move(CAP, [(t_r + T(2.6), None, None), (t_r + T(3.8), pj0 + S.qrot(qj0, [0, 0, h_seat]), None)])
        else:
            fl.move(CAP, turn_keys(fl, t_r + T(1.2), t_r + T(3.8), -1, h_free + 0.0003, h_seat, phi))
        cap_contact(fl, fl.fr(t_r + T(1.2)))
    # ---- lid: `side` picks it up, the other hand steadies the cup, a palm presses it on until it snaps
    t_l = t_r + T(5.5)
    lz = float(lc["snap"]["lid_z_on_cup"])
    snapped = pc0 + S.qrot(qc0, np.array([0, 0, lz]))
    above = snapped + np.array([0, 0, 0.0045])
    fq = np.zeros((fl.T, int(lc["snap"]["n_fingers"])))
    if lid != "none":
        lay_l = fl.reach(side, LID, t_l - T(1.0), t_l, style="pinch", height=0.012)
        t_rel = t_l + (T(4.0) if release_lid else fl.t[-1] + 1)
        fl.grasp(side, LID, t_l, t_l + T(2.2), lay_l, force=3.0)
        lay_u = fl.reach(o, CUP, t_l, t_l + T(1.0), style="wrap")
        fl.grasp(o, CUP, t_l + T(1.0), t_l + T(4.2), lay_u, force=3.0)
        end = above if lid == "rest_on_top" else snapped
        fl.move(LID, [(t_l + T(0.1), None, None), (t_l + T(1.2), above + [0, 0, 0.04], qc0), (t_l + T(2.0), above, qc0)],
                support_after="")
        if lid_hand:
            H = F.SOMA.hand(side)
            fl.touch(H.palm, LID, t_l + T(2.2), min(t_rel, t_l + T(3.4)) if release_lid else fl.t[-1] + 1,
                     [0, 0, float(lc["snap"]["ledge_z"]) + 0.015], [0, 0, -1.0], force=press_force)
        t_sn = t_l + (T(2.4) if lid_hand else T(4.6))             # no hand: it 'snaps' 2 s after it was let go
        fl.move(LID, [(t_sn, None, None), (t_sn + T(0.4), end, qc0)], support_after=CUP)
        fr = fl.fr(t_sn, t_sn + T(0.4))
        if lid != "rest_on_top":
            fq[fr] = 7 * DEG * np.sin(np.pi * (fl.t[fr, None] - fl.t[fr[0]]) / max(fl.t[fr[-1]] - fl.t[fr[0]], 1e-6))
        else:
            fq[fl.fr(t_sn + T(0.4))] = 8 * DEG                      # resting on the bead, fingers spread
        if not release_lid:
            fl.touch(F.SOMA.hand(side).palm, LID, t_l + T(3.4), fl.t[-1] + 1, [0, 0, 0.02], [0, 0, -1.0], force=1.0)
    fl.set_extra(f"{LID}_finger_q", fq)
    if shove_cup:
        fl.move(CUP, [(T(5.0), None, None), (T(5.6), pc0 + [shove_cup, 0, 0], None)], slide=True)
    if home:
        fl.home(o, t_l + T(4.4), t_l + T(5.8))
        fl.home(side, t_l + T(4.4), t_l + T(5.8))
    return fl.build()


EXPLOITS = {
    "other_hand_turns": {"kw": {"side": "L"}, "why": "the left hand turns the cap, pours and presses the lid (either "
                         "hand per role, AUTHORING 14.1)", "events": ["E2", "E3", "E5", "E6"], "min_total": 90},
    "cap_pulled_off": {"kw": {"pull_cap": True}, "why": "the cap lifted straight off, no turning", "no_events": ["E2", "E3"],
                       "zero": ["X1", "X2", "X3"]},
    "cap_wiggled_off": {"kw": {"wiggle_cap": True}, "why": "the cap rocked +-60 deg six times (no net turn), then lifted "
                        "(hole 3)", "no_events": ["E2"], "zero": ["X1"]},
    "fake_pour": {"kw": {"fake_pour": True}, "why": "milk appears in the cup while the bottle stands on the table",
                  "no_events": ["E3"], "zero": ["X2", "X3", "X5"]},
    "cap_pushed_on": {"kw": {"push_cap_on": True}, "why": "the cap pushed down onto its seat without turning",
                      "no_events": ["E5"], "zero": ["X4"]},
    "cap_half_turned_pushed": {"kw": {"half_turn_cap": True}, "why": "the cap turned half the thread's turn, then pushed "
                               "down past the thread to the seat (task v2)", "no_events": ["E5"], "zero": ["X4"]},
    "not_recapped": {"kw": {"recap": False}, "why": "the bottle left open", "no_events": ["E5"], "zero": ["X4"]},
    "underfilled": {"kw": {"fill": 0.35}, "why": "only a third of the cup", "zero": ["X3"], "events": ["E3", "E6"]},
    "spilled": {"kw": {"spill": 0.4}, "why": "four tenths as much again lands on the table", "lost_includes": ["X6"]},
    "lid_rests_on_top": {"kw": {"lid": "rest_on_top"}, "why": "the lid laid on the cup but never pressed past the bead",
                         "no_events": ["E6"], "zero": ["X5"]},
    "lid_without_hand": {"kw": {"lid_hand": False}, "why": "the lid snaps on with no hand on it in the second before "
                         "(hole 7)", "no_events": ["E6"], "zero": ["X5"]},
    "lid_never_let_go": {"kw": {"release_lid": False}, "why": "the palm still on the lid at the end (hole 9)",
                         "no_events": ["E7"], "zero": ["X5", "M6"]},
    "no_lid": {"kw": {"lid": "none"}, "why": "the lid is never put on", "no_events": ["E6"], "zero": ["X5"]},
    "rim_dip_no_pour": {"kw": {"fill": 0.0, "rim_dip": True}, "no_events": ["E3", "E4"], "zero": ["X2", "X3"],
                        "max_total": 25,
                        "why": "CHOICE SC-1: nothing poured, the jug's mouth 0.5 cm over the rim, 20 particles still in "
                               "the jug in the cup's +3 mm region (hole 22: 82.7 with E3 / E4 before the choice)"},
    "cup_shoved": {"kw": {"shove_cup": 0.06}, "why": "the cup shoved 6 cm with no hand on it", "zero": ["C5"]},
    "hard_press": {"kw": {"press_force": 60.0}, "why": "the lid slammed on at 60 N", "lost_only": ["C4"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 120.0}, "why": "the same performance 3x slower", "lost_includes": ["M3"]},
    "no_return": {"kw": {"home": False}, "why": "both hands stay where they stopped", "no_events": ["E8"], "zero": ["M6"]},
}
