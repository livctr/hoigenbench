"""remote_batteries fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the
task's real rest frame (source/rest_log). success_log(): the right hand rests on the remote's block end while the left
thumb slides the cover off toward the tail and sets it on the table; the left hand pinches each old cell out and sets it
aside on the table; the right hand pinches each new cell, turns it to match the well (well A + toward the IR end, well B
+ toward the tail) and lays it in; the left hand picks the cover up, starts it in the grooves and slides it home; both
hands home. Keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
REMOTE, COVER = "remote", "remote_cover"
OLD = ("remote_old_a", "remote_old_b")
NEW = ("new_a", "new_b")
S = F.S
R_CELL = 0.00725


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def _yaw(a):
    return S.qaxis([0, 0, 1.0], a)


def _case(fl, local, t=0.0):
    p, q = fl.obj_pose(REMOTE, t)
    return p + S.qrot(q, np.asarray(local, float))


def _cell_pinch(fl, side, obj):
    """Thumb and index on the cell's upper half from above, either side of its axis."""
    lay = fl.layout(side, obj, style="pinch", t=0.0)
    H = SOMA.hand(side)
    r = R_CELL
    lay["contacts"] = {H.distal("thumb"): (np.array([0.0, -0.0065, r + 0.003]), np.array([0, 0.94, -0.34])),
                       H.distal("index"): (np.array([0.0, 0.0065, r + 0.003]), np.array([0, -0.94, -0.34]))}
    return lay


def success_log(*, cover_side: str = "L", cell_side: str = "R", hold_remote: bool = True, wrong_polarity: bool = False,
                old_back_in: bool = False, toss_new: bool = False, no_cover_off: bool = False, close: bool = True,
                cover_force: float = 0.3, keep_holding: bool = False, aside_near: bool = False, old_on_floor: bool = False,
                shake_out: bool = False, cover_touch: bool = True, slow: float = 1.0, return_home: bool = True,
                duration_s: float = 60.0, press_after_in: float = 0.0, press_after_closed: float = 0.0):
    """The scripted ideal and its variants: cover_side (the hand that works the cover and the old cells), cell_side (the
    hand that holds the remote and does the new cells); hold_remote; wrong_polarity (new cell B laid in reversed);
    old_back_in (old cell A put back into well A instead of a new one); toss_new (new cell A moves into its well with no
    hand); no_cover_off (the cells change with the cover never moved: a tampered log); close; cover_force (N between
    cover and case while it slides home); keep_holding (the closing thumb stays on the cover); aside_near (the old cells
    set down touching the remote); old_on_floor (old cell B put on the floor); shake_out (the old cells leave the bay
    while a hand holds the remote, nobody touching them); cover_touch False (the cover slides home with nobody on it);
    slow; return_home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 22.0 * k + 3.0))
    T = lambda v: v * k                                          # noqa: E731
    cs, ns = cover_side, cell_side
    C = fl.obj_const(REMOTE)
    pr, qr = fl.obj_pose(REMOTE, 0)
    cl = C["cover_closed"]
    chx = float(cl["half"][0])
    Hc, Hn = SOMA.hand(cs), SOMA.hand(ns)
    ridge = np.array([-chx + 0.008, 0.0, 0.0028])             # the thumb ridge on the cover (cover frame)
    # ---- the cell hand rests on the block end (holds the remote down)
    if hold_remote:
        blk = _case(fl, [0.03, 0.0, 0.022])
        fl.hand_track(ns, [(T(0.4), None, None), (T(1.4), blk + [0, -0.02, 0.03], None)], arc=0.06)
        fl.touch(Hn.palm, REMOTE, T(1.4), T(4.2), [0.03, 0.0, 0.022], [0, 0, -1.0], force=3.0)
        fl.touch(Hn.distal("index"), REMOTE, T(1.4), T(4.2), [0.045, 0.012, 0.022], [0, 0, -1.0], force=1.0)
    # ---- cover off: the cover hand's thumb on the ridge slides it 6.5 cm toward the tail, then lifts it to the table
    pc0, qc0 = fl.obj_pose(COVER, 0)
    tab = np.array([pr[0] - 0.05, pr[1] - 0.12, 0.74])        # where the cover is set down
    if not no_cover_off:
        lay = fl.layout(cs, COVER, style="slab", t=T(2.0))
        lay["contacts"] = {Hc.distal("thumb"): (ridge, np.array([0, 0, -1.0]))}
        fl.reach(cs, COVER, T(1.0), T(2.0), lay=lay)
        fl.grasp(cs, COVER, T(2.0), T(3.0), lay, force=1.0)
        out = pc0 + S.qrot(qr, [-0.065, 0, 0])
        fl.move(COVER, [(T(2.0), pc0, qc0), (T(2.9), out, qc0)], slide=True)
        lay2 = fl.layout(cs, COVER, style="slab", t=T(3.0))
        fl.grasp(cs, COVER, T(3.0), T(3.9), lay2, force=0.5)
        fl.move(COVER, [(T(3.0), out, qc0), (T(3.8), tab, qc0)], support_after="table", arc=0.03)
    # ---- old cells out, set aside on the table (cover hand)
    aside = [np.array([pr[0] - 0.16, pr[1] - 0.06, 0.74]), np.array([pr[0] - 0.16, pr[1] - 0.11, 0.74])]
    if aside_near:
        aside = [_case(fl, [-0.105, 0.02, -0.0]) + [-0.0005, 0, 0], _case(fl, [-0.105, -0.02, 0.0]) + [-0.0005, 0, 0]]
    if old_on_floor:
        aside[1] = np.array([pr[0] - 0.16, -0.25, 0.0])
    t = T(4.2)
    if shake_out:
        lay = fl.layout(ns, REMOTE, style="slab", t=t)
        fl.grasp(ns, REMOTE, t, t + T(1.5), lay, force=2.0)
        for j, o in enumerate(OLD):
            po, qo = fl.obj_pose(o, t)
            fl.move(o, [(t + T(0.3), po, qo), (t + T(1.0), aside[j], qo)], support_after="table")
        t += T(1.8)
    else:
        for j, o in enumerate(OLD):
            po, qo = fl.obj_pose(o, t)
            lay = _cell_pinch(fl, cs, o)
            fl.reach(cs, o, t, t + T(0.9), lay=lay)
            fl.grasp(cs, o, t + T(0.9), t + T(2.3), lay, force=1.0)
            fl.move(o, [(t + T(1.1), po, qo), (t + T(2.2), aside[j], qo)],
                    support_after="floor" if (old_on_floor and j == 1) else "table",
                    arc=0.05)
            t += T(2.5)
    if return_home:
        fl.home(cs, t, t + T(1.5))
    # ---- new cells in (cell hand)
    t_c = T(4.4) if shake_out else t - T(2.4)
    if return_home and hold_remote and not shake_out:
        fl.hand_track(ns, [(T(4.3), None, None), (T(5.5), _case(fl, [0.12, -0.08, 0.06]), None)], arc=0.04)
    t_c = max(t_c, T(6.8))
    cells = [(NEW[0], 0), (NEW[1], 1)]
    if old_back_in:
        cells = [(OLD[0], 0), (NEW[1], 1)]
    for c, kk in cells:
        w = C["wells"][kk]
        po, qo = fl.obj_pose(c, t_c)
        plus = float(w["plus"])
        if wrong_polarity and kk == 1:
            plus = -plus
        tgt = _case(fl, np.asarray(w["centre"], float) - [0, 0, R_CELL])
        qt = S.qmul(qr, _yaw(0.0 if plus > 0 else np.pi))
        if not (toss_new and kk == 0):
            lay = _cell_pinch(fl, ns, c)
            fl.reach(ns, c, t_c, t_c + T(1.0), lay=lay)
            fl.grasp(ns, c, t_c + T(1.0), t_c + T(3.0), lay, force=1.0)
        fl.move(c, [(t_c + T(1.2), po, qo), (t_c + T(2.8), tgt, qt)], support_after="remote", arc=0.06)
        if press_after_in and kk == 0:      # CHOICE RB-1: the cell pressed home in its well before the hand lets go
            fl.contact(c, REMOTE, fl.fr(t_c + T(2.82), t_c + T(2.98)), tgt, [0, 0, -1.0], press_after_in)
        t_c += T(3.2)
    if return_home:
        fl.home(ns, t_c, t_c + T(1.5))
    # ---- cover back on (cover hand): pick it up, start it 3 cm out in the grooves, slide it home
    t = max(t + T(1.6), t_c - T(1.5))
    if close and not no_cover_off:
        pt, qt = fl.obj_pose(COVER, t)
        start = _case(fl, np.asarray(cl["pos"], float) + [-0.03, 0, 0])
        home = _case(fl, np.asarray(cl["pos"], float))
        lay = fl.layout(cs, COVER, style="slab", t=t + T(1.0))
        fl.reach(cs, COVER, t, t + T(1.0), lay=lay)
        fl.grasp(cs, COVER, t + T(1.0), t + T(2.4), lay, force=0.5)
        fl.move(COVER, [(t + T(1.2), pt, qt), (t + T(2.3), start, qr)], support_after="remote", arc=0.04)
        t += T(2.4)
        if cover_touch:
            lay2 = fl.layout(cs, COVER, style="slab", t=t)
            lay2["contacts"] = {Hc.distal("thumb"): (ridge, np.array([0, 0, -1.0]))}
            fl.hand_track(cs, [(t, None, None), (t + T(0.3), None, None)])
            fl.grasp(cs, COVER, t + T(0.3), t + T(1.4), lay2, force=1.0)
        fl.move(COVER, [(t + T(0.4), start, qr), (t + T(1.3), home, qr)], slide=True)
        fl.contact(COVER, REMOTE, fl.fr(t + T(0.4), t + T(1.3)), home, [0, 0, -1.0], cover_force)
        if press_after_closed and cover_touch:  # CHOICE RB-1: the cover jammed its last mm before the thumb lets go
            fl.contact(COVER, REMOTE, fl.fr(t + T(1.31), t + T(1.39)), home, [0, 0, -1.0], press_after_closed)
        t += T(1.4)
        if keep_holding:
            fl.touch(Hc.distal("thumb"), COVER, t, fl.T / fl.hz, ridge, [0, 0, -1.0], force=1.0)
        elif return_home:
            fl.home(cs, t + T(0.1), t + T(1.6))
    elif no_cover_off and close:
        pass
    return fl.build()


EXPLOITS = {
    # fakes of the events
    "cover_never_off": {"kw": {"no_cover_off": True}, "why": "the cells change with the cover never slid off "
                        "(a tampered log)", "no_events": ["E1", "E2", "E3", "E4", "E5", "E6"],
                        "zero": ["X1", "X2", "X3", "X4", "X5", "X6", "X7"]},
    "wrong_polarity": {"kw": {"wrong_polarity": True}, "why": "new cell B laid in reversed (+ / - not matching)",
                       "no_events": ["E5", "E6"], "zero": ["X5", "X6", "X7"]},
    "old_cell_back_in": {"kw": {"old_back_in": True}, "why": "old cell A put back into well A instead of a new one",
                         "no_events": ["E4", "E6"], "zero": ["X4", "X6", "X7"]},
    "new_cell_tossed_in": {"kw": {"toss_new": True}, "why": "new cell A moves into its well with no hand on it "
                           "(hole 7)", "no_events": ["E4", "E6"], "zero": ["X4", "X6"]},
    "cover_left_off": {"kw": {"close": False}, "why": "the cover is never slid back on", "no_events": ["E6", "E7"],
                       "zero": ["X6", "X7", "M6"]},
    "cover_slides_by_itself": {"kw": {"cover_touch": False}, "why": "the cover slides home with nobody on it",
                               "no_events": ["E6"], "zero": ["X6", "X7"]},
    "hand_stays_on_cover": {"kw": {"keep_holding": True}, "why": "the closing thumb never lets go (hole 9)",
                            "events": ["E6"], "no_events": ["E7"], "zero": ["X7", "M6"]},
    "old_cells_not_aside": {"kw": {"aside_near": True}, "why": "the old cells set down against the remote's tail",
                            "events": ["E2", "E3", "E7"], "lost_only": {"X7": 1.75}},
    "old_cell_on_floor": {"kw": {"old_on_floor": True}, "why": "old cell B put on the floor",
                          "events": ["E3", "E7"], "lost_only": {"C5": 5.0, "X7": 1.75}},
    # other ways that count
    "shaken_out": {"kw": {"shake_out": True}, "why": "the old cells tipped out while a hand holds the remote (counts)",
                   "events": ["E2", "E3", "E4", "E5", "E6", "E7", "E8"], "min_total": 90},
    "swapped_hands": {"kw": {"cover_side": "R", "cell_side": "L"}, "why": "the right hand works the cover and the old "
                      "cells, the left the new cells", "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"],
                      "min_total": 85},
    "no_hold": {"kw": {"hold_remote": False}, "why": "nobody holds the remote (it stays put: allowed)",
                "events": ["E1", "E6", "E8"], "min_total": 95},
    # manner losses stay in their items
    "cover_forced": {"kw": {"cover_force": 30.0}, "why": "the cover jammed home at 30 N", "lost_only": {"C6": 4.0}},
    "cell_pressed_after_in": {"kw": {"press_after_in": 25.0}, "why": "CHOICE RB-1 (hole 21, window end): new cell A pressed "
                              "into its well at 25 N after it is within the well's +-3 mm, before the hand lets go",
                              "lost_only": {"C4": 2.0}},
    "cover_jammed_after_closed": {"kw": {"press_after_closed": 30.0}, "why": "CHOICE RB-1: the cover jammed at 30 N in "
                                  "its last 3 mm, after E6, before the thumb lets go", "lost_only": {"C6": 4.0}},
    "slow": {"kw": {"slow": 4.5, "duration_s": 110.0}, "why": "the same performance 4.5x slower", "lost_includes": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E8"],
                  "zero": ["M3"]},
}
