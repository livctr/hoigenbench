"""pack_lunch_bag fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log).
success_log() is the scripted ideal: the right hand pinches the slider's pull tab and slides it from the closed to the
open end while the left palm steadies the bag on its lid; the left hand lifts the lid by its front edge and folds it
back to 105 deg; the right hand carries the container into the bag and sets it flat on the floor; the left hand puts
the juice box (standing) and the apple on top of it; the right hand folds the lid shut and slides the slider back to
the closed end while the left palm steadies the lid; both hands go home. The bag's joints are written as the read-only
QHook logs them (extra/bag_slider_q, extra/bag_lid_q). Keyword switches make the exploits; side="L" mirrors the roles."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
DEG = np.pi / 180
BAG, CONT, JUICE, APPLE = "bag", "container", "juice", "apple"
LID, SLIDER = "bag_lid", "bag_slider"


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def minjerk(u):
    u = np.clip(u, 0.0, 1.0)
    return u ** 3 * (10 - 15 * u + 6 * u ** 2)


class Bag:
    def __init__(self, fl):
        c = fl.obj_const(BAG)
        self.W, self.D, self.H = (float(v) for v in c["inner"])
        self.t = float(c["wall"])
        self.oy = self.D + 2 * self.t
        self.zt = self.t + self.H
        self.travel = float(c["joints"]["slider"]["travel"])
        self.x_closed = float(c["tab_x_local"])
        self.x_open = self.x_closed - self.travel
        self.sq = np.full(fl.T, self.travel)
        self.lq = np.zeros(fl.T)
        self.fl = fl

    def ramp(self, arr, t0, t1, q1):
        fl = self.fl
        f0, f1 = fl.f(t0), fl.f(t1)
        q0 = float(arr[f0])
        n = max(f1 - f0, 1)
        arr[f0:f1] = q0 + (q1 - q0) * minjerk(np.arange(f1 - f0) / n)
        arr[f1:] = q1

    def world(self, local, frames):
        pb, qb = self.fl.obj_pose(BAG)
        return pb[frames] + S.qrot(qb[frames], np.asarray(local, float))

    def pull_local(self, q):
        """The slider's pull tab centre (bag frame) at slider position q (array)."""
        q = np.atleast_1d(q)
        return np.stack([self.x_open + q, np.full_like(q, -self.oy / 2 - 0.010), np.full_like(q, self.zt - 0.030)], -1)

    def lid_edge_local(self, q, x=0.0):
        """A point on the lid's front edge (bag frame) at lid angle q (array; hinge on the back top edge, axis -x)."""
        q = np.atleast_1d(q)
        h = self.t / 2
        y = -self.oy * np.cos(q) + h * np.sin(q)
        z = self.oy * np.sin(q) + h * np.cos(q)
        return np.stack([np.full_like(q, x), self.oy / 2 + y, self.zt + z], -1)

    def lid_normal_local(self, q):
        q = np.atleast_1d(q)
        return np.stack([np.zeros_like(q), np.sin(q), -np.cos(q)], -1)       # into the lid from its outer face


def follow(fl, side, pts_world, t0, t1, off=(0.0, -0.02, 0.0), n: int = 1):
    """The palm rides along world points over [t0, t1) in n min-jerk segments (n = 1 for a straight min-jerk part
    motion such as the slider: the hand then moves exactly with it, without stop-go)."""
    keys = [(t0, None, None)]
    for t in np.linspace(t0, t1, n + 1)[1:]:
        keys.append((float(t), pts_world[min(fl.f(t), fl.T - 1)] + np.asarray(off), None))
    fl.hand_track(side, keys)


def pinch_records(fl, side, ent, frames, pts, nrm, force=2.0, palm=False, tip=False):
    H = F.SOMA.hand(side)
    links = [H.palm] if palm else [H.distal("index")] if tip else [H.distal("thumb"), H.distal("index")]
    for k, lk in enumerate(links):
        sgn = 1.0 if (k == 0 or palm) else -1.0
        fl.contact(lk, ent, frames, pts, sgn * nrm, force)


def success_log(*, side: str = "R", slider_hand: bool = True, open_frac: float = 1.0, wiggle: bool = False,
                lid_hand: bool = True, lid_tip_N: float = 0.0, lid_touch_s: float = 0.0, lid_open_deg: float = 105.0, cont: str = "place", juice: str = "place",
                apple: str = "place", lid_close: bool = True, lid_close_hand: bool = True, zip_to: float = 1.0,
                zip_hand: bool = True, steady: bool = True, pull_digits: bool = True, grip_ratio: float = 5.0,
                carry_tilt_deg: float = 0.0, slam_N: float = 0.0, tap_after: bool = False, knock_bag: bool = False,
                handover: bool = False, park_juice: bool = False, forearm_rim_N: float = 0.0, items: bool = True,
                return_home: bool = True, slow: float = 1.0, duration_s: float = 26.0):
    """cont: place | drop (let go 8 cm over the floor) | nobody (moves in with no body contact) | tilted (rests 30 deg
    up a wall) | beside (set on the table beside the bag); juice / apple: place | drop (10 cm) | below (in the bag,
    lowest point 3 cm under the container's top: not on top) | hold (never let go) | none. lid_tip_N > 0: the lid is
    lifted by one index fingertip under its edge at that force (no pinch; task v3); lid_touch_s > 0: the hand is
    on the lid only for that long from the start of the lift (a flick)."""
    k = float(slow)
    T = lambda v: v * k
    o = "L" if side == "R" else "R"
    fl = F.FakeLog(rest(), max(duration_s, 22.0 * k + 4.0))
    b = Bag(fl)
    pb0, qb0 = fl.obj_pose(BAG, 0)
    sgn_x = 1.0
    # ---- unzip: the main hand pinches the pull at the closed end and slides it to the open end; the other steadies
    q_open = b.travel * (1.0 - open_frac)
    fa = fl.fr(T(1.5), T(3.0))
    p_pull = b.world(b.pull_local(np.full(fl.T, b.travel)), np.arange(fl.T))
    fl.hand_track(side, [(T(0.5), None, None), (T(1.5), p_pull[fl.f(T(1.5))] + [0, -0.02, 0], None)], arc=0.05)
    if wiggle:                                       # hole 3: +-40 mm at ~2.5 Hz near the closed end, no net travel
        f0, f1 = fl.f(T(1.5)), fl.f(T(3.0))
        tt = (np.arange(f1 - f0)) / fl.hz
        b.sq[f0:f1] = b.travel - 0.04 * (0.5 - 0.5 * np.cos(2 * np.pi * 2.5 * tt))
        b.sq[f1:] = b.travel
    else:
        b.ramp(b.sq, T(1.5), T(3.0), q_open)
    pts = b.world(b.pull_local(b.sq), np.arange(fl.T))
    follow(fl, side, pts, T(1.5), T(3.0))
    nrm = S.qrot(qb0, np.array([0.0, 1.0, 0.0]))
    if slider_hand:
        pinch_records(fl, side, SLIDER, fa, pts[fa], np.broadcast_to(nrm, (len(fa), 3)), palm=not pull_digits)
    if steady:
        pst = b.world([-0.05 * (1 if side == "R" else -1), 0.0, b.zt + b.t], np.arange(fl.T))
        fl.hand_track(o, [(T(0.5), None, None), (T(1.4), pst[fl.f(T(1.4))] + [0, 0, 0.02], None)], arc=0.05)
        fs = fl.fr(T(1.4), T(3.1))
        fl.contact(F.SOMA.hand(o).palm, LID, fs, pst[fs], np.broadcast_to(S.qrot(qb0, np.array([0, 0, -1.0])), (len(fs), 3)),
                   3.0)
    # ---- the other hand lifts the lid by its front edge and folds it back
    t_l0, t_l1 = T(3.7), T(4.7)
    b.ramp(b.lq, t_l0, t_l1, lid_open_deg * DEG)
    le = b.world(b.lid_edge_local(b.lq, x=-0.03 * (1 if side == "R" else -1)), np.arange(fl.T))
    fl.hand_track(o, [(T(3.1), None, None), (t_l0, le[fl.f(t_l0)] + [0, -0.02, 0], None)], arc=0.03)
    follow(fl, o, le, t_l0, t_l1, n=3)
    fr_l = fl.fr(t_l0 - T(0.1), t_l1 + T(0.1))
    if lid_touch_s > 0:
        fr_l = fl.fr(t_l0 - T(0.1), t_l0 + lid_touch_s)
    if lid_hand:
        ln = S.qrot(np.broadcast_to(qb0, (len(fr_l), 4)), b.lid_normal_local(b.lq[fr_l]))
        if lid_tip_N > 0:
            pinch_records(fl, o, LID, fr_l, le[fr_l], ln, force=lid_tip_N, tip=True)
        else:
            pinch_records(fl, o, LID, fr_l, le[fr_l], ln)
    if return_home:
        fl.home(o, T(4.9), T(6.0))
    # ---- the main hand: container into the bag, flat on the floor
    pc0, qc0 = fl.obj_pose(CONT, 0)
    floor = S.qrot(qb0, np.array([0.0, 0.0, b.t])) + pb0
    m_c = float(fl.obj_const(CONT).get("mass", 0.25))
    if items and cont != "none":
        lay = fl.reach(side, CONT, T(3.4), T(4.8), style="wrap")
        tilt_q = np.array([np.cos(carry_tilt_deg * DEG / 2), np.sin(carry_tilt_deg * DEG / 2), 0, 0])
        above = floor + [0, 0, 0.16]
        t_rel = T(7.2)
        if cont == "place":
            keys = [(T(5.0), pc0, qc0), (T(6.0), above, S.qmul(tilt_q, qb0)), (T(6.4), above, qb0), (T(7.0), floor, qb0)]
            fl.move(CONT, keys, support_after=BAG, arc=0.03)
        elif cont == "drop":
            keys = [(T(5.0), pc0, qc0), (T(6.2), floor + [0, 0, 0.08], qb0)]
            fl.move(CONT, keys, support_after=None, arc=0.06)
            t_rel = T(6.3)
            fl.move(CONT, [(T(6.3), None, None), (T(6.43), floor, qb0)], support_after=BAG)
        elif cont == "nobody":
            t_rel = T(4.9)
            fl.move(CONT, [(T(5.5), pc0, qc0), (T(6.5), above, qb0), (T(7.0), floor, qb0)], support_after=BAG, arc=0.03)
        elif cont == "tilted":
            qt = S.qmul(qb0, np.array([np.cos(15 * DEG), np.sin(15 * DEG), 0, 0]))
            keys = [(T(5.0), pc0, qc0), (T(6.2), above, qb0), (T(7.0), floor + [0, 0, 0.03], qt)]
            fl.move(CONT, keys, support_after=BAG, arc=0.03)
        elif cont == "beside":
            keys = [(T(5.0), pc0, qc0), (T(7.0), pc0 + [0.0, 0.10, 0.0], qc0)]
            fl.move(CONT, keys, support_after="table", arc=0.05)
        if cont != "nobody":
            n = len(lay["contacts"])
            if handover:                             # hole 13: the other hand takes it over mid-carry
                fl.grasp(side, CONT, T(4.8), T(5.9), lay, force=grip_ratio * m_c * G / n)
                lay2 = fl.reach(o, CONT, T(5.3), T(5.8), style="wrap")
                fl.grasp(o, CONT, T(5.8), t_rel, lay2, force=grip_ratio * m_c * G / len(lay2["contacts"]))
            else:
                fl.grasp(side, CONT, T(4.8), t_rel, lay, force=grip_ratio * m_c * G / n)
        if slam_N and cont == "place":               # hole 21: a spike at the landing, let go 0.4 s later
            fr = fl.fr(T(7.0), T(7.05))
            fl.contact(CONT, BAG, fr, fl.obj_pose(CONT)[0][fr], S.qrot(qb0, np.array([0, 0, -1.0])), force=slam_N)
        if tap_after:                                # hole 4: a fingertip tap after it rests
            H = F.SOMA.hand(side)
            fl.touch(H.distal("index"), CONT, T(8.0), T(8.1), [0, 0, 0.06], [0, 0, -1.0], force=1.0)
        if forearm_rim_N:                            # hole 18: the forearm resting on the bag's front rim
            fa_ = fl.fr(T(6.4), T(7.2))
            arm = "RightForeArm" if side == "R" else "LeftForeArm"
            fl.contact(arm, BAG, fa_, b.world([0.0, -b.oy / 2, b.zt], fa_), S.qrot(qb0, np.array([0, 0, -1.0])),
                       forearm_rim_N)
    if return_home:
        fl.hand_track(side, [(T(7.3), None, None), (T(7.9), fl.hand_pose(side, T(7.3))[0] + [0, -0.05, 0.12], None)])
    # ---- the other hand: the juice box (standing) and the apple onto the container
    top = floor + S.qrot(qb0, np.array([0.0, 0.0, 0.06]))
    sx = -1.0 if side == "R" else 1.0
    dp = 3.0 if park_juice else 0.0
    for obj, mode, ts, x_loc in ((JUICE, juice, T(7.0), -0.05), (APPLE, apple, T(10.4 + dp), 0.045)):
        if not items or mode == "none":
            continue
        p0, q0 = fl.obj_pose(obj, 0)
        m_o = float(fl.obj_const(obj).get("mass", 0.2))
        tgt = top + S.qrot(qb0, np.array([x_loc, 0.0, 0.0]))
        lay = fl.reach(o, obj, ts, ts + T(1.0), style="wrap")
        t_rel = ts + T(3.2)
        if mode == "place":
            keys = [(ts + T(1.2), p0, q0), (ts + T(2.4), tgt + [0, 0, 0.12], qb0), (ts + T(3.0), tgt, qb0)]
            if park_juice and obj == JUICE:          # hole 19: set down on the table for 2 s, picked up again
                park = p0 + [0.0, 0.04, 0.0]
                fl.move(obj, [(ts + T(1.2), p0, q0), (ts + T(1.8), park, q0)], support_after="table", arc=0.03)
                fl.grasp(o, obj, ts + T(1.0), ts + T(1.9), lay, force=grip_ratio * m_o * G / len(lay["contacts"]))
                ts2 = ts + T(4.0)
                lay = fl.reach(o, obj, ts + T(3.0), ts2, style="wrap")
                fl.move(obj, [(ts2 + T(0.2), park, q0), (ts2 + T(1.4), tgt + [0, 0, 0.12], qb0), (ts2 + T(2.0), tgt, qb0)],
                        support_after=CONT, arc=0.03)
                fl.grasp(o, obj, ts2, ts2 + T(2.2), lay, force=grip_ratio * m_o * G / len(lay["contacts"]))
                continue
            fl.move(obj, keys, support_after=CONT, arc=0.03)
        elif mode == "drop":
            keys = [(ts + T(1.2), p0, q0), (ts + T(2.4), tgt + [0, 0, 0.10], qb0)]
            fl.move(obj, keys, support_after=None, arc=0.03)
            t_rel = ts + T(2.5)
            fl.move(obj, [(ts + T(2.5), None, None), (ts + T(2.65), tgt, qb0)], support_after=CONT)
        elif mode == "below":
            low = tgt + S.qrot(qb0, np.array([0.0, 0.0, -0.03]))
            keys = [(ts + T(1.2), p0, q0), (ts + T(2.4), tgt + [0, 0, 0.12], qb0), (ts + T(3.0), low, qb0)]
            fl.move(obj, keys, support_after=BAG, arc=0.03)
        elif mode == "hold":
            keys = [(ts + T(1.2), p0, q0), (ts + T(2.4), tgt + [0, 0, 0.12], qb0), (ts + T(3.0), tgt, qb0)]
            fl.move(obj, keys, support_after=CONT, arc=0.03)
            t_rel = fl.t[-1] + 1.0
        fl.grasp(o, obj, ts + T(1.0), t_rel, lay, force=grip_ratio * m_o * G / len(lay["contacts"]))
        if mode != "hold":
            fl.hand_track(o, [(t_rel + T(0.1), None, None), (t_rel + T(0.6), fl.hand_pose(o, t_rel)[0] + [0, -0.05, 0.12], None)])
    t_back = T(14.0 + dp)
    if return_home:
        fl.home(o, t_back, t_back + T(1.0))
    # ---- the main hand folds the lid shut by its top edge
    tc0 = t_back + T(0.4)
    tc1 = tc0 + T(1.0)
    if lid_close:
        b.ramp(b.lq, tc0, tc1, 0.0)
    le = b.world(b.lid_edge_local(b.lq, x=0.03 * (1 if side == "R" else -1)), np.arange(fl.T))
    fl.hand_track(side, [(tc0 - T(0.8), None, None), (tc0, le[fl.f(tc0)] + [0, 0, 0.02], None)], arc=0.03)
    follow(fl, side, le, tc0, tc1, off=(0.0, 0.0, 0.02), n=3)
    fr_c = fl.fr(tc0 - T(0.1), tc1 + T(0.1))
    if lid_close and lid_close_hand:
        ln = S.qrot(np.broadcast_to(qb0, (len(fr_c), 4)), b.lid_normal_local(b.lq[fr_c]))
        pinch_records(fl, side, LID, fr_c, le[fr_c], ln)
    # ---- zip: the main hand slides the pull back to the closed end; the other steadies the lid
    tz0, tz1 = tc1 + T(1.0), tc1 + T(2.5)
    pts0 = b.world(b.pull_local(b.sq), np.arange(fl.T))
    fl.hand_track(side, [(tc1 + T(0.2), None, None), (tz0, pts0[fl.f(tz0)] + [0, -0.02, 0], None)], arc=0.04)
    b.ramp(b.sq, tz0, tz1, b.travel * zip_to + b.sq[fl.f(tz0)] * (1 - zip_to) if zip_to < 1 else b.travel)
    pts = b.world(b.pull_local(b.sq), np.arange(fl.T))
    follow(fl, side, pts, tz0, tz1)
    fz = fl.fr(tz0, tz1 + T(0.05))
    if zip_hand:
        pinch_records(fl, side, SLIDER, fz, pts[fz], np.broadcast_to(nrm, (len(fz), 3)), palm=not pull_digits)
    if steady:
        pst = b.world([-0.05 * (1 if side == "R" else -1), 0.0, b.zt + b.t], np.arange(fl.T))
        fl.hand_track(o, [(tz0 - T(0.9), None, None), (tz0 - T(0.1), pst[fl.f(tz0)] + [0, 0, 0.02], None)], arc=0.05)
        fs = fl.fr(tz0 - T(0.1), tz1 + T(0.1))
        fl.contact(F.SOMA.hand(o).palm, LID, fs, pst[fs], np.broadcast_to(S.qrot(qb0, np.array([0, 0, -1.0])), (len(fs), 3)),
                   3.0)
    if return_home:
        fl.home(side, tz1 + T(0.3), tz1 + T(1.5))
        if steady:
            fl.home(o, tz1 + T(0.3), tz1 + T(1.5))
    if knock_bag:
        fl.knock_over(BAG, tz1 + T(2.0), tz1 + T(2.5))
    fl.set_extra("bag_slider_q", b.sq)
    fl.set_extra("bag_lid_q", b.lq)
    return fl.build()


EXPLOITS = {
    "slider_without_hand": {"kw": {"slider_hand": False}, "why": "the slider runs to the open end with no hand on it",
                            "no_events": ["E1"], "zero": ["X1"]},
    "slider_half_open": {"kw": {"open_frac": 0.5}, "why": "the slider pulled only halfway (90 of 180 mm; the stand-in's "
                         "lid is free after 21 mm): the rest still counts", "no_events": ["E1"], "events": ["E2", "E7"],
                         "zero": ["X1"], "max_total": 92},
    "slider_wiggle": {"kw": {"wiggle": True}, "why": "the slider rocked +-40 mm at 2.5 Hz near the closed end (hole 3)",
                      "no_events": ["E1"], "zero": ["X1"]},
    "lid_without_hand": {"kw": {"lid_hand": False}, "why": "the lid swings open with no hand on it",
                         "no_events": ["E2", "E3"], "zero": ["X2", "X3"]},
    "lid_fingertip_lift": {"kw": {"lid_tip_N": 0.3}, "why": "task v3: the lid lifted by one index fingertip under "
                           "its front edge at 0.3 N (the 50 g lid's own edge load): a normal lift, nothing lost",
                           "events": ["E2", "E3", "E6", "E7"], "min_total": 97},
    "lid_brushed": {"kw": {"lid_tip_N": 0.05}, "why": "task v3: the lid swings open with a fingertip grazing it at "
                    "0.05 N (under the 0.1 N lid touch)", "no_events": ["E2", "E3"], "zero": ["X2", "X3"]},
    "lid_flicked": {"kw": {"lid_touch_s": 0.1}, "why": "task v3: the lid knocked at 2 N for the first 0.1 s, then it "
                    "swings to 105 deg with no hand on it", "no_events": ["E2", "E3"], "zero": ["X2", "X3"]},
    "container_dropped": {"kw": {"cont": "drop"}, "why": "the container let go 8 cm over the bag's floor (hole 7); it "
                          "lands flat, the rest is done (no cliff)", "no_events": ["E3"], "events": ["E4", "E5", "E7"],
                          "zero": ["X3", "C6"], "max_total": 90},
    "container_by_nobody": {"kw": {"cont": "nobody"}, "why": "the container moves into the bag with no body contact "
                            "(hole 7)", "no_events": ["E3"], "zero": ["X3", "C6"], "max_total": 90},
    "container_tilted": {"kw": {"cont": "tilted"}, "why": "the container left leaning 30 deg up a wall", "no_events": ["E3"],
                         "zero": ["X3"]},
    "container_beside": {"kw": {"cont": "beside"}, "why": "the container set on the table beside the bag (hole 8: the "
                         "rest still done)", "no_events": ["E3"], "zero": ["X3", "X4", "X5"], "max_total": 55},
    "juice_dropped": {"kw": {"juice": "drop"}, "why": "the juice box let go 10 cm over the container (hole 7); the lid "
                      "and the zip still count (no cliff)", "no_events": ["E4"], "events": ["E6", "E7"],
                      "zero": ["X4"], "min_total": 85},
    "apple_dropped": {"kw": {"apple": "drop"}, "why": "the apple let go 10 cm over the container (hole 7)",
                      "no_events": ["E5"], "events": ["E6", "E7"], "zero": ["X5"], "min_total": 85},
    "juice_not_on_top": {"kw": {"juice": "below"}, "why": "the juice box ends in the bag 3 cm lower than the container's "
                         "top (not on it)", "events": ["E4"], "lost_only": {"X4": 2.0}},
    "apple_held": {"kw": {"apple": "hold"}, "why": "the hand never lets go of the apple in the bag (hole 9)",
                   "no_events": ["E5"], "zero": ["X5"]},
    "lid_left_open": {"kw": {"lid_close": False}, "why": "the lid is never closed", "no_events": ["E6", "E7"],
                      "zero": ["X6", "X7", "M6"]},
    "lid_closes_alone": {"kw": {"lid_close_hand": False}, "why": "the lid falls shut with no hand on it",
                         "no_events": ["E6", "E7"], "zero": ["X6", "X7"]},
    "zip_short": {"kw": {"zip_to": 0.85}, "why": "the slider stops 27 mm short of its closed end (the tooth off the tab)",
                  "no_events": ["E7"], "zero": ["X7", "M6", "M3"]},
    "zip_without_hand": {"kw": {"zip_hand": False}, "why": "the slider runs back to the closed end with no hand on it",
                         "no_events": ["E7"], "zero": ["X7"]},
    "tap_after_landing": {"kw": {"tap_after": True}, "why": "a fingertip tap on the container after it rests (hole 4)",
                          "min_total": 99},
    "dropped_then_tapped": {"kw": {"cont": "drop", "tap_after": True}, "why": "CHOICE PL-Q1 (hole 4): the container "
                            "let go 8 cm over the floor, then a fingertip tap after it rests", "no_events": ["E3"],
                            "zero": ["X3", "C6"], "max_total": 90},
    "container_slam": {"kw": {"slam_N": 45.0}, "why": "a 45 N container-bag spike at the landing, let go 0.2 s later "
                       "(hole 21)", "lost_only": ["C6"]},
    "bag_knocked_over": {"kw": {"knock_bag": True}, "why": "the zipped bag knocked over at the end",
                         "zero": ["X8", "X7"]},
    "items_untouched": {"kw": {"items": False}, "why": "only the zipper and the lid are worked; no item packed (hole 8)",
                        "no_events": ["E3", "E4", "E5", "E6", "E7"], "max_total": 35},
    "other_hand_roles": {"kw": {"side": "L"}, "why": "the roles mirrored: the left hand works the slider and the "
                         "container, the right the lid and the small items (AUTHORING 14.1)",
                         "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95},
    "handover": {"kw": {"handover": True}, "why": "the container picked up by one hand, taken by the other mid-carry "
                 "(hole 13)", "min_total": 99},
    "juice_parked": {"kw": {"park_juice": True}, "why": "the juice box set down on the table for 2 s mid-way and picked "
                     "up again (hole 19)", "min_total": 99},
    "forearm_on_rim": {"kw": {"forearm_rim_N": 5.0}, "why": "the forearm rests 5 N on the bag's rim while placing "
                       "(hole 18)", "min_total": 99},
    "no_steady": {"kw": {"steady": False}, "why": "nothing steadies the bag while the slider moves",
                  "lost_only": ["C1"]},
    "palm_on_slider": {"kw": {"pull_digits": False}, "why": "the slider pushed with the flat palm (no thumb / finger)",
                       "lost_only": ["C2"]},
    "crushing_grip": {"kw": {"grip_ratio": 16.0}, "why": "grip 16x the load on every item", "lost_only": ["C4"]},
    "tilted_carry": {"kw": {"carry_tilt_deg": 60.0}, "why": "the container carried tipped 60 deg", "lost_only": ["M5"]},
    "slow": {"kw": {"slow": 5.0, "duration_s": 120.0}, "why": "the same performance 5x slower (E7 at ~95 s)",
             "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "both hands stay where they stopped", "no_events": ["E8"],
                  "zero": ["M6"], "min_total": 90},
}
