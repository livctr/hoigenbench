"""file_bill fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's real
rest frame (source/rest_log). success_log(): the right hand pulls the file drawer out 0.22 m by its bar; the left hand
pinches the bill's overhanging near edge, lifts it so it hangs edge-down, carries it over the drawer and lowers it 6 cm
into the 'Bills' folder, lets go (the bill drops to the folder's bottom); the right hand pushes the drawer shut (the bill
rides in its folder); both hands home. Keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DRAWER, BOX, BILL = "file_drawer", "file_drawer_drawer", "bill"
S = F.S
OPEN_Q = 0.22
HALF_H = 0.04655                       # half the bill's height (93.1 mm)
Q_UP = S.qaxis([1.0, 0, 0], -np.pi / 2)   # upright, the near (pinched) edge on top, the face toward +y


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def _edge_pinch(fl, side, obj):
    """Thumb on top of the bill's near (-y) edge, index and middle pads under it."""
    lay = fl.layout(side, obj, style="slab", t=0.0)
    lo, hi = (np.asarray(v, float) for v in fl.obj_const(obj)["aabb"])
    H = SOMA.hand(side)
    y = lo[1] + 0.008
    lay["contacts"] = {H.distal("thumb"): (np.array([0.0, y, hi[2]]), np.array([0, 0, -1.0])),
                       H.distal("index"): (np.array([-0.01, y, lo[2]]), np.array([0, 0, 1.0])),
                       H.distal("middle"): (np.array([0.01, y, lo[2]]), np.array([0, 0, 1.0]))}
    return lay


def _folder(fl, label):
    c = fl.obj_const(DRAWER)
    return next(fo for fo in c["folders"] if fo["label"] == label), c


def _pocket_world(fl, label, q, x_off=0.0):
    """(centre of the pocket's mouth line in world at slide q, the pocket's floor z, the mouth z)."""
    fo, c = _folder(fl, label)
    pm = np.asarray(c["mount"]["pos"], float)
    ax = np.asarray(c["joint"]["axis_world"], float)
    lo, hi = np.asarray(fo["lo"]), np.asarray(fo["hi"])
    cen = pm + np.array([x_off, 0.5 * (lo[1] + hi[1]), 0.0]) + q * ax
    return cen, pm[2] + lo[2], pm[2] + hi[2]


def success_log(*, bill_side: str = "L", drawer_side: str = "R", label: str = "Bills", depth: float = 0.06,
                drop_from: float | None = None, toss: bool = False, push_bill: bool = False, open_q: float = OPEN_Q,
                by_body: bool = True, open_link: str | None = None, close: bool = True, close_s: float = 1.0,
                close_link: str | None = None, bill_falls_out: bool = False, keep_holding: bool = False,
                lay_on_top: bool = False, net_pull: float = 8.0, squeeze: float = 0.0, slow: float = 1.0,
                return_home: bool = True, handover: bool = False, duration_s: float = 40.0,
                press_after_in: float = 0.0):
    """The scripted ideal and its variants: bill_side / drawer_side (hands); label (the folder the bill goes into);
    depth (how far below the mouth the bill's lower edge is when let go); drop_from (let go with the lower edge this far
    ABOVE the mouth: it falls in); toss (the bill moves into the folder with no hand on it); push_bill (slid along the
    desk, never grasped); open_q (how far the drawer is opened); by_body False (the drawer moves with nobody on it);
    open_link / close_link (a non-hand link works the drawer); close; close_s (closing time); bill_falls_out (the bill
    leaves the folder as the drawer closes); keep_holding (the closing hand stays on the bar); lay_on_top (the bill
    left lying across the folder tops); net_pull (N along the slide on every hand-drawer frame); squeeze (an opposing
    pair of N each on every hand-drawer frame: no net force); slow; return_home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 16.0 * k + 3.0))
    T = lambda v: v * k                                          # noqa: E731
    ds, bs = drawer_side, bill_side
    riders: list[str] = []

    def drawer_track(t0, t1, q0, q1):
        fl.actuate(DRAWER, [(t0, q0), (t1, q1)])
        p, q = fl.obj_pose(BOX, t0)
        ax = np.asarray(fl.obj_const(DRAWER)["joint"]["axis_world"], float)
        fl.move(BOX, [(t0, p, q), (t1, p + (q1 - q0) * ax, q)], slide=True)
        for o in riders:
            po, qo = fl.obj_pose(o, t0)
            fl.move(o, [(t0, po, qo), (t1, po + (q1 - q0) * ax, qo)], slide=True)

    def work_drawer(t0, q0, q1, dur, link):
        if not by_body:
            drawer_track(t0 + T(1.0), t0 + T(1.0) + dur, q0, q1)
            return
        if link is None:
            lay = fl.reach(ds, DRAWER, t0, t0 + T(1.0), style="handle")
            fl.grasp(ds, DRAWER, t0 + T(1.0), t0 + T(1.1) + dur, lay, force=3.0)
        else:
            p, _ = fl.obj_pose(DRAWER, t0)
            fl.contact(link, BOX, fl.fr(t0 + T(1.0), t0 + T(1.1) + dur), p, [0, 1.0, 0], 3.0)
        drawer_track(t0 + T(1.05), t0 + T(1.05) + dur, q0, q1)

    # ---- open the drawer (drawer hand)
    work_drawer(T(0.5), 0.0, open_q, T(1.2), open_link)
    t = T(2.8)
    if return_home and by_body and open_link is None:
        fl.home(ds, t, t + T(1.5))
    # ---- the bill (bill hand)
    p0, q0 = fl.obj_pose(BILL, 0)
    cen, floor_z, mouth_z = _pocket_world(fl, label, open_q, x_off=-0.03 if bs == "L" else 0.03)
    hold_z = mouth_z - depth + HALF_H if drop_from is None else mouth_z + drop_from + HALF_H
    rest_z = floor_z + HALF_H
    tgt_hold = np.array([cen[0], cen[1] - 0.0005, hold_z])
    t_reach, t_close, t_lift, t_over, t_in, t_open = t, t + T(1.0), t + T(1.2), t + T(3.0), t + T(3.8), t + T(3.9)
    if push_bill:
        fl.slide(bs, BILL, t_close, t_in, (tgt_hold - p0)[:2])
    else:
        ob = "R" if bs == "L" else "L"
        t_h = t_lift + T(0.9)                                    # handover: mid-carry
        if not toss:
            lay = _edge_pinch(fl, bs, BILL)
            fl.reach(bs, BILL, t_reach, t_close, lay=lay)
            fl.grasp(bs, BILL, t_close, (t_h + T(0.2)) if handover else t_open, lay, force=0.6)
        if lay_on_top:
            top = np.array([cen[0], cen[1] - 0.02, mouth_z + 0.03])
            fl.move(BILL, [(t_lift, p0, q0), (t_in, top, q0)], support_after=BOX, arc=0.10)
        else:
            over = tgt_hold + np.array([0, 0, 0.08 + depth])
            fl.move(BILL, [(t_lift, p0, q0), (t_over, over, Q_UP)], support_after=None, arc=0.08)
            fl.move(BILL, [(t_over, over, Q_UP), (t_in, tgt_hold, Q_UP)], support_after=None)
            # the bill drops to the folder's bottom after the release
            fl.move(BILL, [(t_open + T(0.02), tgt_hold, Q_UP),
                           (t_open + T(0.25), np.array([tgt_hold[0], tgt_hold[1], rest_z]), Q_UP)],
                    support_after=BOX)
            fr = fl.fr(t_over + T(0.3), t_open)
            fl.contact(BILL, BOX, fr, tgt_hold, [0, 1.0, 0], 0.2)
            if press_after_in:      # hole 21: pushed down at press_after_in N once in (E3), before the hand lets go
                fl.contact(BILL, BOX, fl.fr(t_in, t_open), tgt_hold, [0, 1.0, 0], press_after_in)
        if handover and not toss and not lay_on_top:
            lay2 = _edge_pinch(fl, ob, BILL)
            fl.reach(ob, BILL, t_h - T(0.6), t_h, lay=lay2)
            fl.grasp(ob, BILL, t_h, t_open, lay2, force=0.6)
            if return_home:
                fl.home(bs, t_h + T(0.2), t_h + T(1.5))
        riders.append(BILL)
    t = t_open + T(0.4)
    if return_home and not toss and not push_bill:
        fl.home(ob if handover else bs, t, t + T(1.5))
    # ---- close the drawer (drawer hand)
    if close:
        if bill_falls_out:
            pb, qb = fl.obj_pose(BILL, t + T(1.0))
            riders.remove(BILL)
            fl.move(BILL, [(t + T(1.1), pb, qb), (t + T(1.6), pb + np.array([0, -0.06, 0.12]), qb)], support_after=None)
        work_drawer(t, open_q, 0.0, T(close_s), close_link)
        t_end = t + T(1.2) + T(close_s)
        if keep_holding and close_link is None:
            ip = fl.oi(DRAWER)
            fr = fl.fr(t_end, fl.T / fl.hz)
            fl.contact(SOMA.hand(ds).distal("index"), DRAWER, fr, fl.obj_pos[fr, ip], [0, 1.0, 0], 1.0)
        elif return_home:
            fl.home(ds, t_end + T(0.1), t_end + T(1.6))
    log = fl.build()
    ents = [DRAWER, BOX]
    if net_pull:
        _add_pull(log, ents, net_pull)
    if squeeze:
        _add_squeeze(log, ents, squeeze)
    return log


# ---- force records (utensils_in_drawer's helpers: the net pull / a squeeze with no net force) ---------------------
def _hand_records(log, ents):
    A = log.arrays
    names = list(log.meta["entity_names"])
    idx = {n: i for i, n in enumerate(names)}
    E = [idx[e] for e in ents if e in idx]
    L = [i for n, i in idx.items() if "Hand" in n]
    a, b = A["contact_a"].astype(int), A["contact_b"].astype(int)
    m = (np.isin(a, L) & np.isin(b, E)) | (np.isin(b, L) & np.isin(a, E))
    sel = np.flatnonzero(m)
    _, first = np.unique(A["contact_frame"][sel], return_index=True)
    return sel[first]


def _append(log, sel, normals, force):
    A = log.arrays
    new = {k: np.concatenate([A[k], A[k][sel]])
           for k in ("contact_frame", "contact_a", "contact_b", "contact_point", "contact_depth")}
    new["contact_normal"] = np.concatenate([A["contact_normal"], normals])
    new["contact_force"] = np.concatenate([A["contact_force"], np.full(len(sel), float(force))])
    for k, v in new.items():
        A[k] = v.astype(A[k].dtype)


def _add_pull(log, ents, force):
    dc = log.constants["objects"][DRAWER]
    ax = np.asarray(dc["joint"]["axis_world"], float)
    sel = _hand_records(log, ents)
    _append(log, sel, np.tile(ax, (len(sel), 1)), force)


def _add_squeeze(log, ents, force):
    sel = _hand_records(log, ents)
    n = log.arrays["contact_normal"][sel].copy()
    _append(log, sel, n, force)
    _append(log, sel, -n, force)


EXPLOITS = {
    "handover": {"kw": {"handover": True}, "why": "the left hand picks the bill up, the right takes it mid-carry and "
                 "files it (reading 1: either hand may do each step)",
                 "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 95},
    # fakes of the events
    "bill_pushed_not_grasped": {"kw": {"push_bill": True}, "why": "the palm slides the bill along the desk, no grasp",
                                "no_events": ["E2", "E3", "E4"], "zero": ["X2", "X3", "X4"]},
    "bill_tossed_in": {"kw": {"toss": True}, "why": "the bill moves into the folder with no hand on it (hole 7)",
                       "no_events": ["E2", "E3"], "zero": ["X2", "X3"]},
    "wrong_folder": {"kw": {"label": "Taxes"}, "why": "the bill filed in the 'Taxes' folder (not the labelled one)",
                     "no_events": ["E3", "E4"], "zero": ["X2", "X3", "X4"]},
    "neighbour_folder_front": {"kw": {"label": "Insurance"}, "why": "the bill filed one folder nearer",
                               "no_events": ["E3"], "zero": ["X2"]},
    "left_on_top": {"kw": {"lay_on_top": True}, "why": "the bill left lying across the folder tops",
                    "no_events": ["E3"], "zero": ["X2", "X3"]},
    "drawer_barely_opened": {"kw": {"open_q": 0.08}, "why": "the drawer pulled out only 8 cm (the folder still under "
                             "the carcass; the bill then 'filed' through it)", "no_events": ["E1", "E3"],
                             "zero": ["X1", "X2"]},
    "drawer_moves_by_itself": {"kw": {"by_body": False}, "why": "the drawer slides out and back with nobody on it",
                               "no_events": ["E1", "E4"], "zero": ["X1", "X3", "X4"]},
    "never_closed": {"kw": {"close": False}, "why": "the drawer is left open", "no_events": ["E4", "E5"],
                     "zero": ["X3", "X4", "M6"]},
    "bill_falls_out_on_close": {"kw": {"bill_falls_out": True}, "why": "the bill leaves the folder as the drawer closes",
                                "no_events": ["E4"], "zero": ["X3"]},
    "hand_stays_on_drawer": {"kw": {"keep_holding": True}, "why": "the closing hand never lets go (hole 9)",
                             "events": ["E4"], "no_events": ["E5"], "zero": ["X4", "M6"]},
    "bill_pressed_after_in": {"kw": {"press_after_in": 25.0}, "why": "hole 21, window end: the bill "
                              "pushed into the folder at 25 N after E3 (60 % in), before the hand lets go",
                              "lost_only": {"C5": 4.0}},
    "squeeze_on_bar": {"kw": {"squeeze": 30.0}, "why": "a 30 N opposing grip pair on the bar (no net force; hole 2)",
                       "lost_only": []},
    # either hand; manner losses stay in their items
    "swapped_hands": {"kw": {"bill_side": "R", "drawer_side": "L"}, "why": "the left hand works the drawer, the right "
                      "files the bill", "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 85},
    "one_hand_does_all": {"kw": {"bill_side": "R", "drawer_side": "R"}, "why": "the right hand does everything",
                          "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 90},
    "closed_with_forearm": {"kw": {"close_link": "RightForeArm"}, "why": "the forearm pushes the drawer shut (the "
                            "outcome counts)", "events": ["E4"], "min_total": 90},
    "dropped_from_above": {"kw": {"drop_from": 0.12}, "why": "let go 12 cm above the mouth: it falls in (counts; C6 "
                           "loses)", "events": ["E3"], "lost_only": ["C6", "C1", "M5"]},
    "slammed": {"kw": {"close_s": 0.25}, "why": "the drawer shoved shut in 0.25 s", "lost_only": {"C4": 4.0}},
    "hard_pull": {"kw": {"net_pull": 70.0}, "why": "a 70 N net pull / push on the drawer", "lost_only": {"C3": 5.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 55.0}, "why": "the same performance 3x slower",
             "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E6"],
                  "zero": ["M3"]},
}
