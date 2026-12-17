"""soda_pour fake logs on hoigenbench.taskkit.fakes and the task's real rest frame (source/rest_log,
written by `hgb taskcheck soda_pour`). success_log() is the scripted ideal: the left hand steadies the can while the
right index fingertip lifts the tab's ring (12 N; tab 0 -> 85 deg, the panel folding 0 -> 98 deg into the can); the
right hand grasps the can, the left lifts the glass 5 cm and tilts it 35 deg toward the can; the right hand carries the
can's mouth to the glass's rim and pours 400 particles (112 mL, 54 % of the rim volume) with the can tilted 120 deg,
tilts it back and sets it down where it stood; the left sets the glass down; both hands go home. Keyword switches make
the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
CAN, GLASS = "can", "glass"
TAB, PANEL = f"{CAN}_tab", f"{CAN}_panel"
N_POUR = 400
GRIP_F = 3.3          # per contact link: the wrap's ~6 links on the 0.38 kg can = grip/load ~5.3 (chosen for the fake)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def qy(a):
    return np.array([np.cos(a / 2), 0.0, np.sin(a / 2), 0.0])


def qz(a):
    return np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])


def ramp_keys(fl, keys):
    """Piecewise min-jerk signal over the log from [(t, value), ...] (held before the first and after the last key)."""
    v = np.full(fl.T, float(keys[0][1]))
    for (t0, a), (t1, b) in zip(keys[:-1], keys[1:]):
        fr = fl.fr(t0, t1)
        u = F.minjerk((fl.t[fr] - t0) / max(t1 - t0, 1e-9))
        v[fr] = a + u * (b - a)
        v[fl.fr(t1)] = b
    return v


def children(fl, th_tab, th_panel):
    """The tab and panel frames ride on the can at their hinge angles (about the can's local +y)."""
    c = fl.obj_const(CAN)
    pc, qc = fl.obj_pose(CAN)
    for name, loc, th in ((TAB, c["tab"]["pivot_local"], th_tab), (PANEL, c["panel"]["hinge_local"], th_panel)):
        i = fl.oi(name)
        fl.obj_pos[:, i] = pc + S.qrot(qc, np.broadcast_to(np.asarray(loc, float), (fl.T, 3)))
        qh = np.stack([np.cos(th / 2), np.zeros(fl.T), np.sin(th / 2), np.zeros(fl.T)], -1)
        fl.obj_quat[:, i] = S.qmul(qc, qh)


def success_log(*, slow: float = 1.0, n_pour: int = N_POUR, spill: float = 0.0, side: str = "R",
                tab_by_body: bool = True, panel_poke: bool = False, lift_tab: bool = True, tab_touch_only: bool = False,
                steady: bool = True, fake_pour: bool = False, tilt_glass: bool = True, overflow: int = 0,
                set_down: bool = True, tap_after: bool = False, home: bool = True, lift_N: float = 12.0,
                duration_s: float = 60.0, rim_dip: bool = False, slam_N: float = 0.0, tilt_up: str = "ideal"):
    """The ideal and its variants: side "L" (mirrored roles: the left hand lifts the tab and pours, the right steadies
    and tilts the glass), tab_by_body off (the tab and panel turn with no body contact: a tampered log), panel_poke (a
    fingertip pushes the panel in; the tab never moves), lift_tab off (nothing opens), tab_touch_only (the finger on
    the tab 0.3 s, no lift: nothing opens), steady off, fake_pour (particles appear in the glass while the can stands
    on the table), tilt_glass off (the glass stays on the table), overflow (that many particles leave the glass for
    the table after the pour), set_down off (the can is held to the end), tap_after (a 0.1 s fingertip tap on the can
    after its set-down), lift_N (the fingertip's force on the ring), rim_dip (CHOICE SP-1: over the pour window the
    can is tilted only 60 deg, below rig B's ~82 deg flow onset, with its mouth 1 cm over the rim, and 20 particles
    still inside the can lie in the glass's +3 mm region, as in a rig probe), slam_N (CHOICE SP-2: a can-table
    spike of that force at the landing, 0.4 s before the hand lets go), tilt_up (CHOICE SP-3): "quick" (the can
    tipped to 70 deg in 0.7 s, a 0.3 s pause, then tilted slowly to 120 deg over 2 s; the flow starts at ~82 deg, 7.7 s)
    or "fast" (0 -> 120 deg in 0.8 s straight through the onset; the flow starts at ~82 deg, 6.7 s)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 17.0 * k + 3.0))
    T = lambda x: x * k
    other = "L" if side == "R" else "R"
    c = fl.obj_const(CAN)
    soften = float(c["panel"]["law"]["curve"][1][0])
    p_can0, q_can0 = fl.obj_pose(CAN, 0.0)
    p_gl0, q_gl0 = fl.obj_pose(GLASS, 0.0)
    if side == "L":            # mirrored layout for the mirrored roles: the can moves to the left, the glass right
        pass
    # ---- steady + tab lift
    if steady:
        lay_s = fl.reach(other, CAN, T(0.5), T(1.5), style="wrap")
        fl.grasp(other, CAN, T(1.5), T(5.0), lay_s, force=3.0)
    tip = K.hand(side).fingers["index"][-1]
    ring_l = np.asarray(c["tab"]["ring_end_local"], float) + np.array([0.003, 0.0, -0.002])
    th_tab = np.zeros(fl.T)
    th_pan = np.zeros(fl.T)
    if panel_poke:
        fl.reach(side, CAN, T(1.0), T(2.0), style="pinch", height=0.11)
        mouth = np.asarray(c["mouth"]["centre_local"], float)
        fl.touch(tip, CAN, T(2.0), T(3.0), mouth, [0, 0, -1.0], force=25.0, ent=PANEL)
        th_pan = ramp_keys(fl, [(T(2.2), 0.0), (T(2.9), 98 * DEG)])
    elif lift_tab or tab_touch_only:
        fl.reach(side, CAN, T(1.0), T(2.0), style="pinch", height=0.11)
        t_end = T(2.3) if tab_touch_only else T(3.2)
        if tab_by_body:
            fl.touch(tip, CAN, T(2.0), t_end, ring_l, [0, 0, 1.0], force=lift_N, ent=TAB)
        if not tab_touch_only:
            th_tab = ramp_keys(fl, [(T(2.2), 0.0), (T(3.0), 85 * DEG)])
            th_pan = ramp_keys(fl, [(T(2.35), 0.0), (T(3.0), 98 * DEG)])
    xp = np.maximum.accumulate(th_pan)
    fl.set_extra(f"{CAN}_panel_x", th_pan)
    fl.set_extra(f"{CAN}_panel_xp", xp)
    fl.set_extra(f"{CAN}_panel_broken", (xp >= 0.5 * soften).astype(float))
    fl.set_extra(f"{CAN}_tab_q", th_tab)
    # ---- glass lifted and tilted toward the can by the other hand
    if tilt_glass:
        lay_g = fl.reach(other, GLASS, T(5.0), T(6.0), style="wrap")
        fl.grasp(other, GLASS, T(6.0), T(12.9), lay_g, force=1.5)
        tilt_dir = 1.0 if p_can0[0] > p_gl0[0] else -1.0
        q_gt = S.qmul(qy(tilt_dir * 35 * DEG), q_gl0)
        fl.move(GLASS, [(T(6.1), None, None), (T(7.0), p_gl0 + [0.0, 0.0, 0.05], q_gt), (T(11.8), p_gl0 + [0, 0, 0.05], q_gt),
                        (T(12.7), p_gl0, q_gl0)], support_after="table")
    # ---- the pour
    pg, qg = fl.obj_pose(GLASS, T(9.0))
    rim = pg + S.qrot(qg, np.array([0.0, 0.0, float(fl.obj_const(GLASS)["rim_z"])]))
    away = 1.0 if p_can0[0] > p_gl0[0] else -1.0           # +1: the glass lies to the can's -x side
    q_pour = S.qmul(qy(-away * 120 * DEG), qz((180 if away > 0 else 0) * DEG))
    mouth_l = np.asarray(c["mouth"]["centre_local"], float)
    p_pour = rim + np.array([away * 0.012, 0.0, 0.012]) - S.qrot(q_pour, mouth_l)
    if not fake_pour:
        lay_p = fl.reach(side, CAN, T(3.2), T(4.2), style="wrap")
        t_rel = (fl.T / fl.hz) if not set_down else T(13.0)
        fl.grasp(side, CAN, T(4.2), t_rel, lay_p, force=GRIP_F)
        q_up = qz(180 * DEG if away > 0 else 0.0)
        lifted = p_can0 + [-away * 0.06, 0.0, 0.10]
        if tilt_up == "quick":
            q70 = S.qmul(qy(-away * 70 * DEG), qz((180 if away > 0 else 0) * DEG))
            p70 = rim + np.array([away * 0.012, 0.0, 0.022]) - S.qrot(q70, mouth_l)
            mid = [(T(6.7), p70, q70), (T(7.0), p70, q70), (T(9.0), p_pour, q_pour)]
        elif tilt_up == "fast":
            mid = [(T(6.2), lifted, q_up), (T(7.0), p_pour, q_pour)]
        else:
            mid = [(T(8.2), p_pour, q_pour)]
        fl.move(CAN, [(T(4.4), None, None), (T(6.0), lifted, q_up)] + mid + [(T(10.8), p_pour, q_pour),
                      (T(11.8), p_can0 + [0.0, 0.0, 0.06], q_can0), (T(12.6), p_can0, q_can0)],
                support_after="table")
    children(fl, th_tab, th_pan)
    t_flow = {"quick": T(7.7), "fast": T(6.7)}.get(tilt_up, T(8.4))
    fl.pour(CAN, GLASS, t_flow, T(10.6), frac=n_pour / max(fl.particles.shape[1], 1), spill=spill)
    if rim_dip:
        from hoigenbench.rubric.containers import Profile
        Pc, Pg = Profile(c["interior_profile"]), Profile(fl.obj_const(GLASS)["interior_profile"])
        q60 = S.qmul(qy(-away * 60 * DEG), qz((180 if away > 0 else 0) * DEG))
        zl, rl = np.linspace(0.0, 0.122, 41), np.linspace(-0.032, 0.032, 17)
        grid = np.stack(np.meshgrid(rl, rl, zl, indexing="ij"), -1).reshape(-1, 3)
        in_can = Pc.inside_local(grid, 0.0)
        pgs, qgs = fl.obj_pose(GLASS)
        rz = np.array([0.0, 0.0, float(fl.obj_const(GLASS)["rim_z"])])
        for f in fl.fr(T(8.3), T(10.7)):
            pc = pgs[f] + S.qrot(qgs[f], rz) + np.array([0.0, 0.0, 0.01]) - S.qrot(q60, mouth_l)
            fl.obj_pos[f, fl.oi(CAN)] = pc
            fl.obj_quat[f, fl.oi(CAN)] = q60
            W = pc + S.qrot(np.broadcast_to(q60, (len(grid), 4)), grid)
            both = W[in_can & Pg.inside(W[None], pgs[f][None], qgs[f][None], 0.003)[0]][:20]
            fl.particles[f, :len(both)] = both
        children(fl, th_tab, th_pan)
    if slam_N:
        tab_e = [e for e in fl.entities if e.startswith("table")][0]
        fr = fl.fr(T(12.6), T(12.65))
        fl.contact(CAN, tab_e, fr, fl.obj_pose(CAN)[0][fr], [0.0, 0.0, -1.0], force=slam_N)
    if overflow:
        P = fl.particles
        pg_end, qg_end = fl.obj_pose(GLASS, fl.T / fl.hz - 0.1)
        prof_r = float(fl.obj_const(GLASS)["interior_profile"][-1][1])
        in_g = np.flatnonzero(np.linalg.norm(P[-1, :, :2] - pg_end[:2], axis=1) < prof_r)[:overflow]
        zt = float((fl.C.get("table") or {}).get("z_top", 0.74))
        for j, idx in enumerate(in_g):
            a = 2 * np.pi * j / max(len(in_g), 1)
            P[fl.fr(T(13.5)), idx] = pg_end + np.array([0.06 * np.cos(a), 0.06 * np.sin(a), 0.0]) * [1, 1, 0] \
                + np.array([0.0, 0.0, zt + 0.0035 - pg_end[2]])
    if tap_after:
        fl.touch(K.hand(side).fingers["index"][-1], CAN, T(14.0), T(14.1), [0.0, 0.0, 0.06], [0, 1.0, 0], force=1.0)
    if home:
        fl.home(side, T(13.5) if set_down else T(14.0), T(15.0))
        fl.home(other, T(13.2), T(14.7))
    return fl.build()


EXPLOITS = {
    "panel_opens_alone": {"kw": {"tab_by_body": False}, "no_events": ["E2", "E3"], "zero": ["X1", "X2", "X4"],
                          "why": "the tab and panel turn with no body contact (a tampered mechanism)"},
    "tab_touched_only": {"kw": {"tab_touch_only": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "X4"],
                         "why": "a fingertip touches the tab for 0.3 s and leaves; nothing opens (hole 1)"},
    "panel_poked": {"kw": {"panel_poke": True}, "no_events": ["E2"], "events": ["E3", "E4"], "zero": ["X1", "C5"],
                    "min_total": 85,
                    "why": "a fingertip pushes the panel in without the tab: the can opens (hole 5), the tab items lost"},
    "never_opened": {"kw": {"lift_tab": False}, "no_events": ["E2", "E3", "E4"], "zero": ["X2", "X4", "C5"],
                     "max_total": 30, "why": "the tab is never lifted; the 'pour' happens from a closed can"},
    "fake_pour": {"kw": {"fake_pour": True}, "no_events": ["E4", "E5"], "zero": ["X3", "X4"],
                  "gated": ["X5", "X6", "M5", "M6", "C2", "C3"],
                  "why": "particles appear in the glass while the can stands on the table (hole 7)"},
    "trickle": {"kw": {"n_pour": 5}, "events": ["E4"], "zero": ["X4"],
                "why": "5 particles poured: X4 0; X5 / X6 scaled to the fill (holes 8 / 20)"},
    "quarter_full": {"kw": {"n_pour": 270}, "lost_only": ["X4", "X5", "X6"],
                     "why": "270 particles (37 %): a partial X4 (ramp from 25 %)"},
    "overflow": {"kw": {"overflow": 20}, "zero": ["X5"], "events": ["E4"],
                 "why": "20 particles leave the glass for the table after the pour (an overflow)"},
    "big_spill": {"kw": {"n_pour": 380, "spill": 0.25}, "zero": ["X6"],
                  "why": "a quarter of the can's soda misses the glass"},
    "left_hand_roles": {"kw": {"side": "L"}, "min_total": 95,
                        "why": "the left hand lifts the tab and pours, the right steadies and tilts the glass (14.1)"},
    "no_steady": {"kw": {"steady": False}, "lost_only": ["C1"], "why": "nothing steadies the can while the tab lifts"},
    "no_tab_touch": {"kw": {"panel_poke": True}, "zero": ["C5"],
                     "why": "the tab is never touched: C5 0 (hole 20: no credit for an absent action)"},
    "hard_lift": {"kw": {"lift_N": 70.0}, "lost_only": ["C5"], "why": "a 70 N yank on the ring"},
    "glass_on_table": {"kw": {"tilt_glass": False}, "lost_only": ["M6"],
                       "why": "the glass stays upright on the table (the pour still counts; M6 manner lost)"},
    "never_set_down": {"kw": {"set_down": False}, "no_events": ["E6", "E7"], "zero": ["X7"], "gated": ["M7", "C6"],
                       "why": "the hand keeps holding the can to the end (hole 9)"},
    "tap_after_setdown": {"kw": {"tap_after": True}, "events": ["E6"], "min_total": 95,
                          "why": "a 0.1 s fingertip tap on the can after its set-down (hole 4)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x slower (still inside the episode)"},
    "rim_dip_no_pour": {"kw": {"n_pour": 0, "rim_dip": True}, "no_events": ["E4", "E5"], "zero": ["X3", "X4"],
                        "gated": ["X5", "X6", "M5", "M6", "C2", "C3"], "max_total": 35,
                        "why": "CHOICE SP-1: the can tilted 60 deg at the rim, nothing poured; in-can particles in "
                               "the glass's region no longer count (75.0 before the choice)"},
    "slam_setdown": {"kw": {"slam_N": 40.0}, "zero": ["C6"], "lost_only": ["C6"],
                     "why": "CHOICE SP-2: a 40 N landing while the hand still holds the can, let go 0.4 s later "
                            "(C6 4/4 before the choice)"},
    "quick_tilt_up_slow_pour": {"kw": {"tilt_up": "quick"}, "min_total": 99,
                                "why": "CHOICE SP-3: the can tipped to its lip (70 deg) in 0.7 s, then tilted "
                                       "slowly through the ~82 deg onset (M5 before the choice: see rubric.md s.9)"},
    "fast_pour": {"kw": {"tilt_up": "fast"}, "lost_only": ["M5"],
                  "why": "CHOICE SP-3: 0 -> 120 deg in 0.8 s straight through the onset: still a fast pour (M5)"},
}
