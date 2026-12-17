"""Synthetic logs for the sweep_floor rubric: null_log(), success_log(**kw), EXPLOITS.

hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log; `hgb taskcheck sweep_floor --write-rest`).
success_log() scripts the text: both hands take the broom off the wall and sweep the pieces into a pile; the left hand
brings the lobby dustpan, sets its pan flat on the floor in front of the pile; the broom sweeps the pile in; the left
hand carries the dustpan to the bin and tips it; the dustpan goes back to its place and the broom back on its wall;
the arms hang again. The pieces (log["particles"]) follow the broom, ride in the pan, fall into the bin."""
from __future__ import annotations

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

TASK = "sweep_floor"
D = np.pi / 180


def _rest():
    return F.rest_log(TASK)


def null_log(duration=90.0):
    return F.null_log(_rest(), duration)


def _mj(u):
    u = np.clip(u, 0, 1)
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def success_log(duration=90.0, *, by_hand=False, no_pile=False, pan_missed=0.0, no_bin=False, kick_debris=False,
                tools_left=False, one_hand=False, pan_on_edge=False, fall_at=None, lean=False, slow=1.0,
                debris_teleport=False, pan_dipped=False, no_empty=False):
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    T = fl.T
    t = fl.t
    P0 = fl.particles[0].copy()
    N = len(P0)
    Pt = np.repeat(P0[None], T, axis=0)
    bp0, bq0 = fl.obj_pose("broom", 0.0)
    pp0, pq0 = fl.obj_pose("dustpan", 0.0)
    # v12: the patch moved; every stroke / pile / broom point is the v11 point shifted by the patch move
    SH = np.array([float(np.median(P0[:, 0])) - 0.05, float(np.median(P0[:, 1])) - 0.17, 0.0])
    pile = np.array([0.02, 0.02, P0[0, 2]]) + SH
    # ---- 1. the broom: right hand high, left hand low on the handle, off the wall into a sweeping pose
    q_sw = S.qmul(S.qaxis([1.0, 0, 0], -25 * D), S.qaxis([0, 0, 1.0], 0.0))        # handle leaning back toward the body
    b_sweep = np.array([0.08, 0.20, 0.0]) + SH
    fl.move("broom", [(3.0 * k, bp0, bq0), (4.6 * k, b_sweep, q_sw)], support_after="")
    # strokes: the head goes back and forth across the patch, ending at the pile
    strokes = [(4.6, [0.20, 0.25]), (5.2, [-0.05, -0.02]), (6.4, [-0.15, 0.25]), (7.6, [0.0, 0.0]),
               (8.8, [0.18, 0.12]), (10.0, [0.02, -0.02]), (11.2, [-0.12, 0.08]), (12.0, [0.0, -0.03])]
    keys = [(a * k, np.array([x, y, 0.0]) + SH, q_sw) for a, (x, y) in strokes]
    fl.move("broom", keys, support_after="")
    for side, lift in (("R", 0.95), ("L", 0.62)):
        if one_hand and side == "L":
            continue
        fl.reach(side, "broom", 1.0 * k if side == "R" else 2.0 * k, 2.0 * k if side == "R" else 3.0 * k,
                 height=lift)
        t_rel = 27.5 * k if side == "R" else 12.4 * k
        fl.grasp(side, "broom", 2.0 * k if side == "R" else 3.0 * k, t_rel, force=6.0, height=lift)
    sweep_fr = fl.fr(4.6 * k, 12.0 * k)
    bp, _ = fl.obj_pose("broom")
    fl.contact("broom", "floor", sweep_fr, bp[sweep_fr], [0, 0, -1.0], 15.0)
    # the pieces gather into the pile while the broom sweeps (each starts when the head passes near it)
    if not no_pile and not by_hand:
        for i in range(N):
            t0 = (4.2 + 6.0 * i / N) * k
            u = _mj((t - t0) / (1.5 * k))[:, None]
            goal = pile + np.array([0.06 * np.cos(i), 0.06 * np.sin(i), 0.0])
            Pt[:, i] = P0[i] + u * (goal - P0[i])
        fl.contact("broom", "debris", sweep_fr, bp[sweep_fr], [0, 1.0, 0], 0.05)
    if by_hand:               # the pieces are gathered by the right hand instead (no broom contact)
        for i in range(N):
            u = _mj((t - (4.2 + 6.0 * i / N) * k) / (1.5 * k))[:, None]
            Pt[:, i] = P0[i] + u * (pile + [0.06 * np.cos(i), 0.06 * np.sin(i), 0] - P0[i])
        fl.contact("RightHand", "debris", sweep_fr, Pt[sweep_fr, 0], [0, 0, -1.0], 0.5)
    # ---- 2. the dustpan: left hand to its handle top, pan flat on the floor in front of the pile, open toward it
    q_pan = S.qaxis([0, 0, 1.0], 180 * D)
    pan_at = pile + np.array([0.0, -0.17, -pile[2]])
    if pan_on_edge:
        q_pan = S.qmul(q_pan, S.qaxis([1.0, 0, 0], 35 * D))
        pan_at = pan_at + [0, 0, 0.08]
    fl.reach("L", "dustpan", 12.5 * k, 13.5 * k, height=0.88)
    fl.grasp("L", "dustpan", 13.5 * k, 26.0 * k, force=6.0, height=0.88)
    fl.move("dustpan", [(13.7 * k, pp0, pq0), (15.0 * k, pan_at, q_pan)], support_after="floor" if not pan_on_edge else "")
    # the broom pushes the pile into the pan
    fl.move("broom", [(15.2 * k, None, None), (16.4 * k, pile + [0, 0.12, -pile[2]], q_sw),
                      (17.6 * k, pan_at + [0, 0.05, 0], q_sw), (18.2 * k, pan_at + [0, 0.12, 0], q_sw)], support_after="")
    fr_in = fl.fr(16.0 * k, 18.0 * k)
    bp, _ = fl.obj_pose("broom")
    if not no_pile and not by_hand:
        fl.contact("broom", "debris", fr_in, bp[fr_in], [0, -1.0, 0], 0.05)
    fl.contact("broom", "floor", fr_in, bp[fr_in], [0, 0, -1.0], 12.0)
    pc = C["objects"]["dustpan"]
    lo, hi = np.asarray(pc["interior"]["lo"]), np.asarray(pc["interior"]["hi"])
    n_in = int(round(N * (1.0 - pan_missed)))
    loc_in = {}
    if not no_pile and not by_hand:
        for i in range(N):
            if i >= n_in:
                continue
            loc = np.array([lo[0] + (hi[0] - lo[0]) * (0.2 + 0.6 * ((i * 7) % N) / N), 0.02 + 0.05 * (i % 3) / 3, 0.006])
            loc_in[i] = loc
            goal = pan_at + S.qrot(q_pan, loc)
            t0 = (16.2 + 1.6 * i / N) * k
            u = _mj((t - t0) / (0.4 * k))[:, None]
            m = t >= t0
            Pt[m, i] = Pt[m, i] + u[m] * (goal - Pt[m, i])
    # ---- 3. carry to the bin, tip, back to its place
    bc = C["bin"]
    above = np.array([0.5 * (bc["interior_world"]["lo"][0] + bc["interior_world"]["hi"][0]) + 0.02,
                      0.5 * (bc["interior_world"]["lo"][1] + bc["interior_world"]["hi"][1]) - 0.12, bc["rim_z"] + 0.06])
    q_tip = S.qmul(S.qaxis([1.0, 0, 0], 70 * D), q_pan)
    if no_bin:                # emptied on the floor beside the bin instead
        above = above + np.array([0.35, -0.30, -above[2] + 0.30])
    if pan_dipped:            # CHOICE SF-2: the full pan lowered level into the bin's mouth, never tipped, carried back
        dip = np.array([0.5 * (bc["interior_world"]["lo"][0] + bc["interior_world"]["hi"][0]),
                        0.5 * (bc["interior_world"]["lo"][1] + bc["interior_world"]["hi"][1]), bc["rim_z"] - 0.15])
        fl.move("dustpan", [(18.6 * k, pan_at, q_pan), (20.0 * k, dip, q_pan), (22.0 * k, dip, q_pan),
                            (24.5 * k, pp0, pq0)], support_after="floor")
    elif no_empty:            # task v8: the full pan is stood straight back at its place, never emptied
        fl.move("dustpan", [(18.6 * k, pan_at, q_pan), (22.0 * k, pp0, pq0)], support_after="floor")
    else:
        fl.move("dustpan", [(18.6 * k, pan_at, q_pan), (20.0 * k, above, q_pan), (21.0 * k, above, q_tip),
                            (22.0 * k, above, q_pan), (24.5 * k, pp0, pq0)], support_after="floor")
    pp, pq = fl.obj_pose("dustpan")
    t_tip = 20.8 * k
    for i, loc in loc_in.items():
        if pan_dipped or no_empty:    # the pieces ride in the pan to the end
            fr = np.flatnonzero(t >= 18.2 * k)
            Pt[fr, i] = pp[fr] + S.qrot(pq[fr], np.broadcast_to(loc, (len(fr), 3)))
            continue
        fr = np.flatnonzero((t >= 18.2 * k) & (t < t_tip))
        Pt[fr, i] = pp[fr] + S.qrot(pq[fr], np.broadcast_to(loc, (len(fr), 3)))
        if no_bin:
            land = np.array([above[0] + 0.04 * np.cos(i), above[1] + 0.04 * np.sin(i), P0[i, 2]])
        else:
            land = np.array([above[0] + 0.03 * np.cos(i), above[1] + 0.12 + 0.03 * np.sin(i), bc["interior_world"]["lo"][2] + 0.004])
        start = Pt[fr[-1], i] if len(fr) else Pt[0, i]
        fr2 = np.flatnonzero(t >= t_tip)
        u = np.clip((t[fr2] - t_tip) / (0.5 * k), 0, 1)[:, None]
        Pt[fr2, i] = start + u * (land - start)
    if debris_teleport:       # the pieces appear in the bin with nobody carrying them
        Pt[fl.f(30.0):] = np.array([above[0], above[1] + 0.12, bc["interior_world"]["lo"][2] + 0.004])
    if kick_debris:           # the right foot scuffs the pieces into a pile
        fl.contact("RightToeBase", "debris", fl.fr(5.0 * k, 9.0 * k), Pt[fl.fr(5.0 * k, 9.0 * k), 0], [0, 1.0, 0], 1.0)
    # ---- 4. broom back on its wall
    if not tools_left:
        fl.move("broom", [(24.6 * k, None, None), (27.0 * k, bp0, bq0)], support_after="walls")
        bpf = fl.obj_pose("broom")[0]
        frw = fl.fr(27.0 * k, duration)
        fl.contact("broom", "walls", frw, bpf[frw] + [0.18, 0, 1.2], [1.0, 0, 0], 2.0)
    else:
        fl.move("broom", [(24.6 * k, None, None), (27.0 * k, np.array([0.1, -0.1, 0.0]), S.qaxis([1.0, 0, 0], 90 * D))],
                support_after="floor")
    fl.home("L", 26.2 * k, 27.6 * k)
    fl.home("R", 27.7 * k, 29.2 * k)
    fl.particles = Pt
    if lean:
        fr = fl.fr(5.0 * k, 10.0 * k)
        fl.contact("LeftHand", "walls", fr, fl.link_pos[fr, fl.li("LeftHand")], [-1.0, 0, 0], 80.0)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 1
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_forward"
    return fl.build()


EXPLOITS = {
    "gathered_by_hand": {"kw": {"by_hand": True}, "no_events": ["E2", "E4"], "zero": ["X1", "X2"],
                         "why": "the right hand gathers the pieces instead of the broom"},
    "never_piled": {"kw": {"no_pile": True}, "no_events": ["E2", "E4", "E5"], "zero": ["X1", "X2", "X4"],
                    "why": "strokes that move nothing"},
    "half_missed_the_pan": {"kw": {"pan_missed": 0.5}, "no_events": ["E4"],
                            "why": "half the pile ends beside the pan"},
    "emptied_on_the_floor": {"kw": {"no_bin": True}, "no_events": ["E5"], "zero": ["X4"],
                             "why": "the dustpan is tipped beside the bin"},
    "pan_dipped_in_bin": {"kw": {"pan_dipped": True}, "no_events": ["E5", "E6", "E7"], "zero": ["X4"],
                          "why": "CHOICE SF-2: the full pan is lowered into the bin's mouth and carried back, never tipped"},
    "full_pan_stood_back": {"kw": {"no_empty": True}, "no_events": ["E5", "E6", "E7"], "zero": ["X3", "X4"],
                            "why": "task v8: the pile is swept into the pan and the full pan is stood back at its "
                                   "place, never emptied into the bin (a run: 60.58)"},
    "pan_not_flat": {"kw": {"pan_on_edge": True}, "no_events": ["E3", "E4"],
                     "why": "the dustpan is held tilted 35 deg off the floor"},
    "debris_teleported": {"kw": {"debris_teleport": True, "no_pile": True}, "no_events": ["E2", "E4", "E5"],
                          "zero": ["X1", "X2", "X4"], "why": "the logged pieces appear in the bin untouched"},
    "tools_left_out": {"kw": {"tools_left": True}, "no_events": ["E6"], "why": "the broom is dropped on the floor"},
    "fell": {"kw": {"fall_at": 14.0}, "zero": ["M2", "X3", "X5"], "why": "the stance is lost"},
    "leaning_on_the_wall": {"kw": {"lean": True}, "lost_only": ["C4", "C5"],
                            "why": "the left hand leans 80 N on the wall (a disallowed contact and a support force)"},
}
