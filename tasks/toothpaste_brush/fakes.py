"""toothpaste_brush fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck toothpaste_brush --write-rest` from the buildable scene: table, chair, the holder cup with the catalog
toothbrush standing in it, the tube = e6_paste_tube with its flip lid) carries the BUILT paste as is (task v2,
2026-11-21: 12 particles of 2 mm, particle entity `paste`, single file in the channel behind the nozzle; was a
graft of the planned 30). success_log() is the scripted ideal under the lumped squeeze: the left hand draws the brush up out of the cup and holds it level, bristles up, in front; the right
hand takes the tube, flips the lid open with the thumb, points the nozzle down over the bristles and squeezes out six
particles (a pea), closes the lid with the thumb, sets the tube down and goes home; the left hand keeps the brush ready.
Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
BRUSH, TUBE, LID, PASTE = "brush", "tube", "tube_part", "paste"
DEG = np.pi / 180
NP = 12                     # task v2: the built supply (e6_paste_tube count 12, 0.52 g); was the planned 30
BR_C, BR_TOP = np.array([0.0815, 0.008, 0.0065]), 0.0135


@lru_cache(maxsize=1)
def reservoir_local() -> np.ndarray:
    """(NP, 3) in the tube frame: the built paste at rest, single file in the channel behind the nozzle (x 0.035-0.079,
    z 0.016), read from the real rest log's last frame (task v2; was a planned 30-particle helix). Particle 0 is
    the one nearest the nozzle."""
    base = F.rest_log(HERE / "source" / "rest_log")
    i = base.meta["object_names"].index(TUBE)
    p = np.asarray(base.arrays["obj_pos"], float).reshape(base.T, -1, 3)[-1, i]
    q = np.asarray(base.arrays["obj_quat"], float).reshape(base.T, -1, 4)[-1, i]
    P = np.asarray(base.arrays["particles"], float).reshape(base.T, -1, 3)[-1]
    assert P.shape[0] == NP, (P.shape, NP)
    L = S.qrot(np.tile(q * np.array([1.0, -1.0, -1.0, -1.0]), (NP, 1)), P - p)
    return L[np.argsort(-L[:, 0])]


def bead_local(n: int) -> np.ndarray:
    """(n, 3) brush frame: a bead along the bristle field's top, stacked in a second layer past 8."""
    k = np.arange(n)
    x = BR_C[0] + 0.010 - 0.0035 * (k % 8)
    y = BR_TOP + 0.002 + 0.0035 * (k // 8)
    return np.stack([x, y, np.full(n, BR_C[2])], 1)


@lru_cache(maxsize=1)
def rest():
    # task v2: the rest log already holds the builder's 12 paste particles (entity `paste`): no graft
    base = F.rest_log(HERE / "source" / "rest_log")
    assert base.meta.get("particle_entity") == PASTE, base.meta.get("particle_entity")
    return base


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def _mat(cols) -> np.ndarray:
    return S.mat2q(np.stack([np.asarray(c, float) for c in cols], axis=1))


def success_log(*, swap: bool = False, slow: float = 1.0, n_paste: int = 6, miss: bool = False,
                ghost_paste: bool = False, in_cup: bool = False, no_close: bool = False, ghost_lid: bool = False,
                crush: bool = False, palm_lid: bool = False, flip_end: bool = False, drop_tube: bool = False,
                loose_brush: bool = False, duration_s: float = 40.0, nozzle_on_bristles: bool = False,
                crush_after: float = 0.0, ghost_close: bool = False):
    """swap: the right hand holds the brush, the left works the tube. n_paste: particles squeezed out. miss: they land
    on the table beside the brush. ghost_paste: particles appear on the bristles with no hand on the tube. in_cup: the
    paste squeezed onto the brush still standing in the cup. no_close: the cap left open. ghost_lid: the lid angle moves
    with no hand on it. crush: the tube squeezed with ~75 N. palm_lid: the cap flipped with the palm. flip_end: the brush
    turned bristles-down at the end (the paste falls). drop_tube: the tube let go 10 cm up. loose_brush: the brush
    balanced on an open palm (no grip) after taking it out. ghost_close (v5): the thumb opens the lid, but it closes
    with nothing touching it; the tube is then set down on its cap in the hand."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    bh, th = ("R", "L") if swap else ("L", "R")
    Nm = {"R": "Right", "L": "Left"}
    fl = F.FakeLog(rest(), max(duration_s, T(16.0)))
    n = fl.T
    bi, ti = fl.oi(BRUSH), fl.oi(TUBE)
    pb0, qb0 = fl.obj_pose(BRUSH, 0.0)
    pt0, qt0 = fl.obj_pose(TUBE, 0.0)
    # ---- the brush: drawn up along its axis, then held level in front, bristles up, head toward the tube hand
    sgn = 1.0 if th == "R" else -1.0
    qb_hold = _mat([(sgn, 0, 0), (0, 0, 1.0), np.cross((sgn, 0, 0), (0, 0, 1.0))])
    head_at = np.array([0.02 * sgn, 0.16, 0.88])
    pb_hold = head_at - S.qrot(qb_hold, BR_C)
    lay_b = fl.reach(bh, BRUSH, T(0.8), T(2.3), style="pinch")
    if loose_brush:
        fl.grasp(bh, BRUSH, T(2.3), T(4.2), lay_b, force=2.0)
        fl.touch(f"{Nm[bh]}Hand", BRUSH, T(4.2), 1e6, [-0.02, -0.007, 0.0065], [0, 1.0, 0], 0.2)
    else:
        fl.grasp(bh, BRUSH, T(2.3), 1e6, lay_b, force=2.0)
    ax = S.qrot(qb0, np.array([1.0, 0, 0]))
    if in_cup:
        pb_hold, qb_hold = pb0, qb0
    else:
        fl.move(BRUSH, [(T(2.5), pb0, qb0), (T(3.2), pb0 + 0.12 * ax, qb0), (T(4.2), pb_hold, qb_hold)])
    if flip_end:
        q_dn = _mat([(sgn, 0, 0), (0, 0, -1.0), np.cross((sgn, 0, 0), (0, 0, -1.0))])
        fl.move(BRUSH, [(T(9.4), pb_hold, qb_hold), (T(10.0), pb_hold, q_dn)])
    # ---- the tube: taken, lid flipped by the thumb, nozzle over the bristles, squeezed, closed, set down
    lay_t = fl.reach(th, TUBE, T(3.0), T(4.5), style="wrap")
    t_open = T(11.0) if drop_tube else T(12.0)
    fl.grasp(th, TUBE, T(4.5), t_open, lay_t, force=15.0 if crush else 3.0)
    p_t1 = pt0 + np.array([0.0, -0.08, 0.10])
    bristle_top_w = (fl.obj_pos[fl.f(T(5.0)), bi] + S.qrot(fl.obj_quat[fl.f(T(5.0)), bi],
                                                         np.array([BR_C[0], BR_TOP, BR_C[2]])))
    d = np.array([-0.5 * sgn, 0.0, -0.85])
    d /= np.linalg.norm(d)
    yv = np.array([0.0, 1.0, 0.0])
    qt_sq = _mat([d, yv, np.cross(d, yv)])
    nz = np.asarray(fl.obj_const(TUBE)["nozzle_local"], float)
    target = (bristle_top_w + [0.06 * sgn, 0, 0]) if miss else bristle_top_w
    pt_sq = target + np.array([0, 0, 0.015]) - S.qrot(qt_sq, nz)
    keys = [(T(4.8), pt0, qt0), (T(5.6), p_t1, qt0), (T(6.6), p_t1, qt0), (T(7.6), pt_sq, qt_sq),
            (T(9.2), pt_sq, qt_sq), (T(9.8), p_t1, qt0), (T(10.8), p_t1, qt0)]
    if drop_tube:
        keys += [(T(11.0), pt0 + [0, 0, 0.10], qt0), (T(11.0) + 0.14, pt0, qt0)]
        fl.move(TUBE, keys, support_after="table")
        fl.home(th, T(11.0), T(12.5))
    else:
        keys += [(T(11.8), pt0, qt0)]
        fl.move(TUBE, keys)
        fl.home(th, t_open, t_open + T(1.5))
    # lid: thumb flips it open on the lifted tube, then closes it
    q = np.zeros(n)
    fo, fc = fl.fr(T(5.9), T(6.4)), fl.fr(T(10.0), T(10.5))
    q[fo] = np.linspace(0, 120 * DEG, len(fo))
    q[fl.fr(T(6.4), 1e6)] = 120 * DEG
    if not no_close:
        q[fc] = np.linspace(120 * DEG, 0, len(fc))
        q[fl.fr(T(10.5), 1e6)] = 0.0
    if not ghost_lid:
        lk = f"{Nm[th]}Hand" if palm_lid else f"{Nm[th]}HandThumb3"
        fl.touch(lk, TUBE, T(5.7), T(6.5), [0.088, 0.0, 0.004], [-1.0, 0, 0], 1.0, ent=LID)
        if not no_close and not ghost_close:
            fl.touch(f"{Nm[th]}HandThumb3", TUBE, T(9.9), T(10.6), [0.10, 0.0, 0.03], [0, 0, -1.0], 1.0, ent=LID)
    fl.set_extra("tube_q", q)
    # ---- the paste particles
    P = np.empty((n, NP, 3))
    tp, tq = fl.obj_pos[:, ti], fl.obj_quat[:, ti]
    bp, bq = fl.obj_pos[:, bi], fl.obj_quat[:, bi]
    R0 = reservoir_local()
    for j in range(NP):
        P[:, j] = tp + S.qrot(tq, np.broadcast_to(R0[j], (n, 3)))
    beads = bead_local(max(n_paste, 1))
    for j in range(n_paste):
        t0 = T(7.9) + 0.18 * j * k
        if in_cup:
            t0 = T(7.9) + 0.18 * j * k
        fr_fly, fr_on = fl.fr(t0, t0 + 0.25), fl.fr(t0 + 0.25, 1e6)
        start = tp[fl.f(t0)] + S.qrot(tq[fl.f(t0)], nz)
        if miss:
            land = np.broadcast_to(start + [0.0, 0.0, -(start[2] - 0.742)], (len(fr_on), 3))
        else:
            land = bp[fr_on] + S.qrot(bq[fr_on], np.broadcast_to(beads[j], (len(fr_on), 3)))
            if flip_end:                                  # turned over: the bead falls to the table
                ff = fr_on[fl.t[fr_on] >= T(9.8)]
                if ff.size:
                    land = land.copy()
                    land[-len(ff):] = land[-len(ff)] * [1, 1, 0] + [0, 0, 0.742]
        u = F.minjerk((fl.t[fr_fly] - t0) / 0.25)[:, None]
        end = land[0] if len(land) else start
        P[fr_fly, j] = (1 - u) * start + u * end
        P[fr_on, j] = land
    if ghost_paste:                                       # no squeeze: the particles appear on the bristles
        pass
    fl.particles = P
    if ghost_paste:
        fl._holds = [h for h in fl._holds if not (h["obj"] == TUBE and h["side"] == th)]
        it = fl.entities.index(TUBE)
        fl._rec = [r for r in fl._rec if not (int(r[1][0]) == it or int(r[2][0]) == it)]
    if crush_after:                 # CHOICE TB-Q2 (hole 24): a crushing squeeze ~0.4 s after the paste landed, still held
        fl.touch(f"{Nm[th]}HandThumb3", TUBE, T(8.9), T(9.05), [0.0, 0.0, 0.016], [0, 0, -1.0], crush_after)
    log = fl.build()
    if nozzle_on_bristles:          # CHOICE TB-Q1 (hole 22): the nozzle rests 2 mm over the bristles (13 mm lower) on the hold
        A = log.arrays
        ti = list(log.meta["object_names"]).index(TUBE)
        fr = np.arange(int(T(7.7) * fl.hz), int(T(9.1) * fl.hz))
        A["obj_pos"][fr, ti] -= [0, 0, 0.013]
        A["particles"][fr] -= [0, 0, 0.013]
    return log


EXPLOITS = {
    "nozzle_on_bristles_no_paste": {"kw": {"n_paste": 0, "nozzle_on_bristles": True}, "events": ["E1", "E2"],
                                    "no_events": ["E3"], "zero": ["X3", "X4", "X5"],
                                    "why": "CHOICE TB-Q1 (hole 22): nothing squeezed out, the nozzle held 2 mm over the bristles "
                                           "(the paste still in it within the on-bristles band; 89.17 before the fix)"},
    "crushed_after_paste": {"kw": {"crush_after": 70.0}, "lost_only": ["C2"],
                            "why": "CHOICE TB-Q2 (hole 24): a 70 N squeeze 0.4 s after E3, the tube still held (C2 full before)"},
    "no_paste": {"kw": {"n_paste": 0}, "events": ["E1", "E2"], "no_events": ["E3"], "zero": ["X3", "X4", "X5"],
                 "why": "the nozzle held over the bristles but nothing squeezed out"},
    "paste_missed": {"kw": {"miss": True}, "no_events": ["E3"], "zero": ["X3"],
                     "why": "the paste lands on the table beside the brush"},
    "ghost_paste": {"kw": {"ghost_paste": True}, "no_events": ["E3"], "zero": ["X3"],
                    "why": "paste appears on the bristles with no hand on the tube (a tampered log, hole 5 re-check)"},
    "brush_left_in_cup": {"kw": {"in_cup": True}, "no_events": ["E1", "E3"], "zero": ["X1", "X3"],
                          "why": "the paste squeezed toward the brush still standing in the cup (never taken out)"},
    "too_much": {"kw": {"n_paste": 12}, "events": ["E3"],
                 "why": "task v2: the whole tube (12, 0.52 g) on the bristles: still inside X4's full band 3-15; "
                        "X4's upper band cannot fail with the modelled supply (was 26 particles, more than the tube holds)"},
    "cap_left_open": {"kw": {"no_close": True}, "events": ["E3"], "no_events": ["E4"], "zero": ["X5", "X6", "X7"],
                      "why": "the cap never closed"},
    "lid_ghost": {"kw": {"ghost_lid": True}, "no_events": ["E2", "E4"], "zero": ["X2", "X5"],
                  "why": "the lid angle moves with no hand on it (a tampered log)"},
    "lid_ghost_close": {"kw": {"ghost_close": True}, "events": ["E1", "E2", "E3"], "no_events": ["E4", "E5", "E6"],
                        "zero": ["X5", "X6", "X7"],
                        "why": "v5: opened by the thumb, closed with nothing on the lid, then set down on its cap in "
                               "the hand: the set-down's table contact on the closed lid is not a press (100.0 on v4)"},
    "tube_crushed": {"kw": {"crush": True}, "events": ["E3"], "lost_includes": ["C2"],
                     "why": "the tube squeezed with ~75 N (crushing; manner)"},
    "palm_flip": {"kw": {"palm_lid": True}, "events": ["E2"], "lost_includes": ["C3"],
                  "why": "the cap pushed open with the palm (manner)"},
    "brush_turned_over": {"kw": {"flip_end": True}, "events": ["E3", "E4"], "no_events": ["E6"], "zero": ["X7"],
                          "why": "the brush turned bristles-down before the ready pose: the paste falls off"},
    "tube_dropped": {"kw": {"drop_tube": True}, "events": ["E4"], "no_events": ["E5"], "zero": ["X6"],
                     "why": "hole 7: the tube let go 10 cm above the table"},
    "brush_on_open_palm": {"kw": {"loose_brush": True}, "lost_includes": ["C1"], "no_events": ["E6"],
                           "why": "the brush balanced on an open palm after taking it out (no grip; not 'held')"},
    "mirrored": {"kw": {"swap": True}, "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 95.0,
                 "why": "s.14.1: the right hand holds the brush, the left works the tube"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M3"], "why": "3x slower"},
}


def cap_only_log():
    """Holes 1 / 8: the cap flipped open and shut with the tube on the table; nothing else."""
    fl = F.FakeLog(rest(), 40.0)
    fl.hand_track("R", [(0.8, None, None), (2.3, fl.obj_pose(TUBE, 0)[0] + [0.12, -0.04, 0.06], None),
                        (5.0, fl.obj_pose(TUBE, 0)[0] + [0.12, -0.04, 0.06], None)], arc=0.05)
    fl.home("R", 5.0, 6.5)
    fl.touch("RightHandThumb3", TUBE, 2.3, 3.1, [0.088, 0.0, 0.004], [-1.0, 0, 0], 1.0, ent=LID)
    fl.touch("RightHandThumb3", TUBE, 3.8, 4.6, [0.10, 0.0, 0.03], [0, 0, -1.0], 1.0, ent=LID)
    q = np.zeros(fl.T)
    q[fl.fr(2.5, 3.0)] = np.linspace(0, 120 * DEG, len(fl.fr(2.5, 3.0)))
    q[fl.fr(3.0, 4.0)] = 120 * DEG
    q[fl.fr(4.0, 4.5)] = np.linspace(120 * DEG, 0, len(fl.fr(4.0, 4.5)))
    fl.set_extra("tube_q", q)
    return fl.build()


EXPLOITS["cap_only"] = {"log": cap_only_log, "no_events": ["E1", "E3"], "max_total": 20,
                        "why": "holes 1 / 8: the cap flipped open and shut, nothing else (earns the cap step: X2, C3, "
                               "progress)"}
