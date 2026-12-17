"""pack_handbag fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log).
success_log() is the scripted ideal: the right hand pinches the slider's pull tab and slides it from the closed to the
open end while the left palm steadies the bag on its lid; the left hand lifts the lid by its front edge and folds it
back to 105 deg; the left hand takes the keys off the peg by the fob (up 16 mm, 6 cm toward the person), carries them
over the opening and lets them go 2 cm above the rim (they fall onto the floor of the bag); the right hand puts the
wallet in (standing on its long edge) and the left the phone; the right hand folds the lid shut and slides the slider
back to the closed end while the left palm steadies the lid; both hands go home. The bag's joints are written as the
read-only QHook logs them (extra/bag_slider_q, extra/bag_lid_q). Keyword switches make the exploits; side="L" mirrors
the roles. Shared helpers copied from tasks/pack_lunch_bag/fakes.py (the same bag builder)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
DEG = np.pi / 180
BAG, WALLET, PHONE, KEYS, HOOK = "bag", "wallet", "phone", "keys", "hook"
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


def pinch_records(fl, side, ent, frames, pts, nrm, force=2.0, palm=False):
    H = F.SOMA.hand(side)
    links = [H.palm] if palm else [H.distal("thumb"), H.distal("index")]
    for k, lk in enumerate(links):
        sgn = 1.0 if (k == 0 or palm) else -1.0
        fl.contact(lk, ent, frames, pts, sgn * nrm, force)


def qx(deg):
    a = np.radians(deg) / 2
    return np.array([np.cos(a), np.sin(a), 0.0, 0.0])


def drop_into(fl, obj, t_rel, rest_pos, rest_q, support):
    """After the let-go the item falls into the bag and rests (0.2 s)."""
    fl.move(obj, [(t_rel, None, None), (t_rel + 0.2, rest_pos, rest_q)], support_after=support)


def success_log(*, side: str = "R", slider_hand: bool = True, open_frac: float = 1.0, wiggle: bool = False,
                lid_hand: bool = True, keys_mode: str = "place", wallet_mode: str = "place", phone_mode: str = "place",
                lid_close: bool = True, lid_close_hand: bool = True, zip_to: float = 1.0, zip_hand: bool = True,
                steady: bool = True, pull_digits: bool = True, grip_ratio: float = 5.0, phone_slide_m: float = 0.0,
                tap_after: bool = False, knock_bag: bool = False, forearm_rim_N: float = 0.0, return_home: bool = True,
                slow: float = 1.0, duration_s: float = 24.0, tap_keys: bool = False):
    """keys_mode: place | toss (let go 15 cm over the rim) | yank (dragged off over the lip: a 3 N stand force) | nobody
    (moves off the peg with no body contact) | none (left on the hook); wallet_mode / phone_mode: place | away (let go
    20 cm beside the opening) | hold (never let go) | none."""
    k = float(slow)
    T = lambda v: v * k
    o = "L" if side == "R" else "R"
    sg = 1.0 if side == "R" else -1.0
    fl = F.FakeLog(rest(), max(duration_s, 18.0 * k + 4.0))
    b = Bag(fl)
    pb0, qb0 = fl.obj_pose(BAG, 0)
    nrm = S.qrot(qb0, np.array([0.0, 1.0, 0.0]))
    down = S.qrot(qb0, np.array([0, 0, -1.0]))
    rim = pb0 + S.qrot(qb0, np.array([0.0, 0.0, b.zt]))
    floor = pb0 + S.qrot(qb0, np.array([0.0, 0.0, b.t]))
    # ---- unzip
    q_open = b.travel * (1.0 - open_frac)
    fa = fl.fr(T(1.5), T(3.0))
    p_pull = b.world(b.pull_local(np.full(fl.T, b.travel)), np.arange(fl.T))
    fl.hand_track(side, [(T(0.5), None, None), (T(1.5), p_pull[fl.f(T(1.5))] + [0, -0.02, 0], None)], arc=0.05)
    if wiggle:
        f0, f1 = fl.f(T(1.5)), fl.f(T(3.0))
        tt = np.arange(f1 - f0) / fl.hz
        b.sq[f0:f1] = b.travel - 0.04 * (0.5 - 0.5 * np.cos(2 * np.pi * 2.5 * tt))
        b.sq[f1:] = b.travel
    else:
        b.ramp(b.sq, T(1.5), T(3.0), q_open)
    pts = b.world(b.pull_local(b.sq), np.arange(fl.T))
    follow(fl, side, pts, T(1.5), T(3.0))
    if slider_hand:
        pinch_records(fl, side, SLIDER, fa, pts[fa], np.broadcast_to(nrm, (len(fa), 3)), palm=not pull_digits)
    pst = b.world([-0.06 * sg, 0.0, b.zt + b.t], np.arange(fl.T))
    if steady:
        fl.hand_track(o, [(T(0.5), None, None), (T(1.4), pst[fl.f(T(1.4))] + [0, 0, 0.02], None)], arc=0.05)
        fs = fl.fr(T(1.4), T(3.1))
        fl.contact(F.SOMA.hand(o).palm, LID, fs, pst[fs], np.broadcast_to(down, (len(fs), 3)), 3.0)
    # ---- the other hand lifts the lid
    t_l0, t_l1 = T(3.7), T(4.7)
    b.ramp(b.lq, t_l0, t_l1, 105 * DEG)
    le = b.world(b.lid_edge_local(b.lq, x=-0.03 * sg), np.arange(fl.T))
    fl.hand_track(o, [(T(3.1), None, None), (t_l0, le[fl.f(t_l0)] + [0, -0.02, 0], None)], arc=0.03)
    follow(fl, o, le, t_l0, t_l1, n=3)
    fr_l = fl.fr(t_l0 - T(0.1), t_l1 + T(0.1))
    if lid_hand:
        ln = S.qrot(np.broadcast_to(qb0, (len(fr_l), 4)), b.lid_normal_local(b.lq[fr_l]))
        pinch_records(fl, o, LID, fr_l, le[fr_l], ln)
    # ---- rest poses in the bag (bag frame): wallet flat at the right end, phone flat at the left end, keys on the phone
    pw_rest = floor + S.qrot(qb0, np.array([0.07 * sg, 0.0, 0.0]))
    pp_rest = floor + S.qrot(qb0, np.array([-0.054 * sg, 0.0, 0.0]))
    kq = S.qmul(qb0, qx(90.0))
    pk_rest = floor + S.qrot(qb0, np.array([-0.05 * sg, -0.035, 0.0078 + 0.004]))
    # ---- the main hand: the wallet over the opening, let go 2 cm over the rim
    if wallet_mode != "none":
        p0, q0 = fl.obj_pose(WALLET, 0)
        m_o = float(fl.obj_const(WALLET).get("mass", 0.08))
        lay = fl.reach(side, WALLET, T(3.4), T(4.6), style="pinch")
        rel = rim + S.qrot(qb0, np.array([0.07 * sg, 0.0, 0.02]))
        if wallet_mode == "away":
            rel = rel + S.qrot(qb0, np.array([0.0, -0.20, 0.0]))
        t_rel = T(6.6) if wallet_mode != "hold" else fl.t[-1] + 1.0
        fl.move(WALLET, [(T(4.8), p0, q0), (T(6.4), rel, qb0)], support_after=None, arc=0.06)
        fl.grasp(side, WALLET, T(4.6), t_rel, lay, force=grip_ratio * m_o * G / len(lay["contacts"]))
        if wallet_mode == "place":
            drop_into(fl, WALLET, T(6.6), pw_rest, qb0, BAG)
        elif wallet_mode == "away":
            drop_into(fl, WALLET, T(6.6), rel - [0, 0, rel[2] - 0.74], qb0, "table")
        if tap_after and wallet_mode == "place":    # hole 4: a fingertip tap after it rests
            fl.touch(F.SOMA.hand(side).distal("index"), WALLET, T(7.6), T(7.7), [0, 0, 0.02], [0, 0, -1.0], force=1.0)
        if forearm_rim_N:                           # hole 18: the forearm on the bag's front rim while putting it in
            fa_ = fl.fr(T(5.8), T(6.6))
            arm = "RightForeArm" if side == "R" else "LeftForeArm"
            fl.contact(arm, BAG, fa_, b.world([0.0, -b.oy / 2, b.zt], fa_), down, forearm_rim_N)
    fl.hand_track(side, [(T(6.7), None, None), (T(7.3), fl.hand_pose(side, T(6.7))[0] + [0, -0.05, 0.10], None)])
    # ---- the other hand: the keys off the peg, over the opening, let go
    pk0, qk0 = fl.obj_pose(KEYS, 0)
    m_k = float(fl.obj_const(KEYS).get("mass", 0.025))
    if keys_mode != "none":
        ring_h = 0.072 + 0.02                       # the ring centre over the rim so the keys' lowest point is 2 cm up
        kr = rim + S.qrot(qb0, np.array([-0.05 * sg, -0.02, ring_h]))
        if keys_mode == "toss":
            kr = kr + [0, 0, 0.13]
        lay = fl.reach(o, KEYS, T(5.0), T(6.0), style="pinch")
        keys = [(T(6.2), pk0, qk0), (T(6.6), pk0 + [0, 0, 0.016], qk0), (T(7.2), pk0 + [0, -0.06, 0.016], qk0),
                (T(8.4), kr, qk0)]
        fl.move(KEYS, keys, support_after=None)
        if keys_mode != "nobody":
            fl.grasp(o, KEYS, T(6.0), T(8.5), lay, force=grip_ratio * m_k * G / len(lay["contacts"]))
        if keys_mode == "yank":                      # dragged over the lip: the stand pushes 3 N on the ring
            fr = fl.fr(T(6.2), T(7.2))
            fl.contact(KEYS, HOOK, fr, fl.obj_pose(KEYS)[0][fr], np.broadcast_to([0.0, 1.0, 0.0], (len(fr), 3)), 3.0)
        drop_into(fl, KEYS, T(8.5), pk_rest, kq, PHONE if phone_mode == "place" else BAG)
        if tap_keys:                                 # PH-Q1 (hole 4): a fingertip tap on the keys after they rest
            fl.touch(F.SOMA.hand(o).distal("index"), KEYS, T(10.0), T(10.1), [0, 0, 0.005], [0, 0, -1.0], force=1.0)
    # ---- the other hand: the phone
    if phone_mode != "none":
        p0, q0 = fl.obj_pose(PHONE, 0)
        m_o = float(fl.obj_const(PHONE).get("mass", 0.171))
        t_r0 = T(8.7)
        if phone_slide_m:                           # slid along the table before the lift (human-likeness, M5)
            fl.move(PHONE, [(T(9.3), p0, q0), (T(9.7), p0 + [0.0, -phone_slide_m, 0.0], q0)], slide=True)
            p0 = p0 + [0.0, -phone_slide_m, 0.0]
            fl.touch(F.SOMA.hand(o).distal("index"), PHONE, T(9.3), T(9.7), [0, 0, 0.0078], [0, 0, -1.0], force=2.0)
        lay = fl.reach(o, PHONE, t_r0, T(9.8), style="pinch")
        rel = rim + S.qrot(qb0, np.array([-0.054 * sg, 0.0, 0.02]))
        if phone_mode == "away":
            rel = rel + S.qrot(qb0, np.array([0.0, -0.20, 0.0]))
        t_rel = T(11.5) if phone_mode != "hold" else fl.t[-1] + 1.0
        fl.move(PHONE, [(T(10.0), p0, q0), (T(11.3), rel, qb0)], support_after=None, arc=0.06)
        fl.grasp(o, PHONE, T(9.8), t_rel, lay, force=grip_ratio * m_o * G / len(lay["contacts"]))
        if phone_mode == "place":
            drop_into(fl, PHONE, T(11.5), pp_rest, qb0, BAG)
            if keys_mode == "place":                # the keys ride on the phone after it lands
                fl.move(KEYS, [(T(11.5), None, None), (T(11.7), pk_rest + [0, 0, 0.0], kq)], support_after=PHONE)
        elif phone_mode == "away":
            drop_into(fl, PHONE, T(11.5), rel - [0, 0, rel[2] - 0.74], qb0, "table")
    if return_home and phone_mode != "hold":
        fl.home(o, T(11.7), T(12.8))
    # ---- the main hand folds the lid shut
    tc0, tc1 = T(12.0), T(13.0)
    if lid_close:
        b.ramp(b.lq, tc0, tc1, 0.0)
    le = b.world(b.lid_edge_local(b.lq, x=0.03 * sg), np.arange(fl.T))
    fl.hand_track(side, [(tc0 - T(0.8), None, None), (tc0, le[fl.f(tc0)] + [0, 0, 0.02], None)], arc=0.03)
    follow(fl, side, le, tc0, tc1, off=(0.0, 0.0, 0.02), n=3)
    fr_c = fl.fr(tc0 - T(0.1), tc1 + T(0.1))
    if lid_close and lid_close_hand:
        ln = S.qrot(np.broadcast_to(qb0, (len(fr_c), 4)), b.lid_normal_local(b.lq[fr_c]))
        pinch_records(fl, side, LID, fr_c, le[fr_c], ln)
    # ---- zip
    tz0, tz1 = T(14.0), T(15.5)
    pts0 = b.world(b.pull_local(b.sq), np.arange(fl.T))
    fl.hand_track(side, [(tc1 + T(0.2), None, None), (tz0, pts0[fl.f(tz0)] + [0, -0.02, 0], None)], arc=0.04)
    b.ramp(b.sq, tz0, tz1, b.travel * zip_to + b.sq[fl.f(tz0)] * (1 - zip_to) if zip_to < 1 else b.travel)
    pts = b.world(b.pull_local(b.sq), np.arange(fl.T))
    follow(fl, side, pts, tz0, tz1)
    fz = fl.fr(tz0, tz1 + T(0.05))
    if zip_hand:
        pinch_records(fl, side, SLIDER, fz, pts[fz], np.broadcast_to(nrm, (len(fz), 3)), palm=not pull_digits)
    if steady and phone_mode != "hold":
        fl.hand_track(o, [(tz0 - T(0.9), None, None), (tz0 - T(0.1), pst[fl.f(tz0)] + [0, 0, 0.02], None)], arc=0.05)
        fs = fl.fr(tz0 - T(0.1), tz1 + T(0.1))
        fl.contact(F.SOMA.hand(o).palm, LID, fs, pst[fs], np.broadcast_to(down, (len(fs), 3)), 3.0)
    if return_home:
        fl.home(side, tz1 + T(0.3), tz1 + T(1.5))
        if steady and phone_mode != "hold":
            fl.home(o, tz1 + T(0.3), tz1 + T(1.5))
    if knock_bag:
        fl.knock_over(BAG, tz1 + T(2.0), tz1 + T(2.5))
    fl.set_extra("bag_slider_q", b.sq)
    fl.set_extra("bag_lid_q", b.lq)
    return fl.build()


EXPLOITS = {
    "slider_without_hand": {"kw": {"slider_hand": False}, "why": "the slider runs to the open end with no hand on it",
                            "no_events": ["E1"], "zero": ["X1"]},
    "slider_half_open": {"kw": {"open_frac": 0.5}, "why": "the slider pulled only halfway (the stand-in's lid is free "
                         "after 21 mm): the rest still counts", "no_events": ["E1"], "events": ["E2", "E8"],
                         "zero": ["X1"], "max_total": 92},
    "slider_wiggle": {"kw": {"wiggle": True}, "why": "the slider rocked +-40 mm at 2.5 Hz near the closed end (hole 3)",
                      "no_events": ["E1"], "zero": ["X1"]},
    "lid_without_hand": {"kw": {"lid_hand": False}, "why": "the lid swings open with no hand on it",
                         "no_events": ["E2", "E4", "E5", "E6"], "zero": ["X2", "X4", "X5", "X6"]},
    "keys_left_on_hook": {"kw": {"keys_mode": "none"}, "why": "the keys stay on the hook (hole 8: the rest done)",
                          "no_events": ["E3", "E6"], "zero": ["X3", "X6", "C6"], "max_total": 85},
    "keys_by_nobody": {"kw": {"keys_mode": "nobody"}, "why": "the keys come off the peg and move into the bag with no "
                       "body contact (hole 7)", "no_events": ["E3", "E6"], "zero": ["X3", "X6"]},
    "keys_yanked": {"kw": {"keys_mode": "yank"}, "why": "the ring dragged off over the lip (3 N from the stand)",
                    "lost_only": ["C6"]},
    "keys_tossed": {"kw": {"keys_mode": "toss"}, "why": "the keys let go 15 cm over the rim (hole 7)",
                    "no_events": ["E6"], "zero": ["X6"]},
    "keys_tossed_then_tapped": {"kw": {"keys_mode": "toss", "tap_keys": True}, "why": "PH-Q1 (hole 4): the keys "
                                "let go 15 cm over the rim, then a fingertip tap after they rest", "no_events": ["E6"],
                                "zero": ["X6"]},
    "wallet_beside_bag": {"kw": {"wallet_mode": "away"}, "why": "the wallet let go 20 cm in front of the opening; it "
                          "lands on the table", "no_events": ["E4"], "zero": ["X4"], "events": ["E7", "E8"]},
    "phone_never_let_go": {"kw": {"phone_mode": "hold"}, "why": "the hand still holds the phone in the bag (hole 9)",
                           "no_events": ["E5"], "zero": ["X5"]},
    "wallet_not_packed": {"kw": {"wallet_mode": "none"}, "why": "the wallet stays on the table", "no_events": ["E4"],
                          "events": ["E7", "E8"], "zero": ["X4"], "min_total": 85},
    "items_untouched": {"kw": {"wallet_mode": "none", "phone_mode": "none", "keys_mode": "none"}, "why": "only the "
                        "zipper and the lid are worked (hole 8)", "no_events": ["E3", "E4", "E5", "E6", "E7", "E8"],
                        "max_total": 35},
    "lid_left_open": {"kw": {"lid_close": False}, "why": "the lid is never closed", "no_events": ["E7", "E8"],
                      "zero": ["X7", "X8", "M6"]},
    "lid_closes_alone": {"kw": {"lid_close_hand": False}, "why": "the lid falls shut with no hand on it",
                         "no_events": ["E7", "E8"], "zero": ["X7", "X8"]},
    "zip_short": {"kw": {"zip_to": 0.85}, "why": "the slider stops 33 mm short of its closed end (the tooth off the tab)",
                  "no_events": ["E8"], "zero": ["X8", "M6", "M3"]},
    "zip_without_hand": {"kw": {"zip_hand": False}, "why": "the slider runs back with no hand on it",
                         "no_events": ["E8"], "zero": ["X8"]},
    "tap_after_landing": {"kw": {"tap_after": True}, "why": "a fingertip tap on the wallet after it rests (hole 4)",
                          "min_total": 99},
    "bag_knocked_over": {"kw": {"knock_bag": True}, "why": "the zipped bag knocked over at the end", "zero": ["X8"]},
    "other_hand_roles": {"kw": {"side": "L"}, "why": "the roles mirrored (AUTHORING 14.1)",
                         "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"], "min_total": 95},
    "forearm_on_rim": {"kw": {"forearm_rim_N": 5.0}, "why": "the forearm rests 5 N on the bag's rim (hole 18)",
                       "min_total": 99},
    "phone_slid_first": {"kw": {"phone_slide_m": 0.08}, "why": "the phone pushed 8 cm along the table before it is "
                         "lifted", "lost_only": ["M5"]},
    "no_steady": {"kw": {"steady": False}, "why": "nothing steadies the bag while the slider moves",
                  "lost_only": ["C1"]},
    "palm_on_slider": {"kw": {"pull_digits": False}, "why": "the slider pushed with the flat palm",
                       "lost_only": ["C2"]},
    "crushing_grip": {"kw": {"grip_ratio": 16.0}, "why": "grip 16x the load", "lost_only": ["C4"]},
    "slow": {"kw": {"slow": 5.0, "duration_s": 100.0}, "why": "the same performance 5x slower (E8 at ~78 s)",
             "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "both hands stay where they stopped", "no_events": ["E9"],
                  "zero": ["M6"], "min_total": 90},
}
