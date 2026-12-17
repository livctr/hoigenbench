"""wallet_card_cash fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the
task's real rest frame (source/rest_log). success_log(): the right hand opens the wallet (the top leaf flipped over the
spine), pinches the card's overhanging edge and slides it into the slot; the left hand slides the folded notes into the
bill pocket and folds the wallet closed; both hands home. Its keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
W, LEFT, CARD, BILLS = "wallet", "wallet_left", "card", "bills"
S = F.S


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 45.0):
    return F.null_log(rest(), duration_s)


def _edge_pinch(fl, side, obj):
    """Thumb on top of the object's near (-y) edge, index and middle pads under it."""
    lay = fl.layout(side, obj, style="slab", t=0.0)
    lo, hi = (np.asarray(v, float) for v in fl.obj_const(obj)["aabb"])
    H = SOMA.hand(side)
    y = lo[1] + 0.008
    lay["contacts"] = {H.distal("thumb"): (np.array([0.0, y, hi[2]]), np.array([0, 0, -1.0])),
                       H.distal("index"): (np.array([-0.01, y, lo[2]]), np.array([0, 0, 1.0])),
                       H.distal("middle"): (np.array([0.01, y, lo[2]]), np.array([0, 0, 1.0]))}
    if obj == CARD and CARD_GRIP[0] != "edge":     # v4: the key pinch and its non-grasp look-alikes
        g = CARD_GRIP[0]
        th = (H.distal("thumb"), (np.array([0.0, y, hi[2]]), np.array([0, 0, -1.0])))
        ix_under = (H.distal("index"), (np.array([-0.01, y, lo[2]]), np.array([0, 0, 1.0])))
        ix_top = (H.distal("index"), (np.array([-0.01, y, hi[2]]), np.array([0, 0, -1.0])))
        lay["contacts"] = dict({"key": [th, ix_under], "index_only": [ix_under], "same_side": [th, ix_top]}[g])
    return lay


CARD_GRIP = ["key"]    # v4: the ideal takes the card in a key pinch (thumb on top, one index under it)


def _wpt(fl, local, t=0.0):
    p, q = fl.obj_pose(W, t)
    return p + S.qrot(q, np.asarray(local, float))


def _leaf(fl, t0, t1, a0, a1, riders=(), side="R", link_hand=True, link=None, touch=True):
    """Turn the left leaf from fold angle a0 to a1 over [t0, t1] (rotation about the spine; position fixed); objects in
    `riders` turn with it; the hand `side` holds the free edge (its distal thumb / index touch the leaf) and follows."""
    il = fl.oi(LEFT)
    pw, qw = fl.obj_pose(W, t0)
    pl, ql0 = fl.obj_pose(LEFT, t0)
    fr = fl.fr(t0, t1)
    u = F.minjerk((fl.t[fr] - t0) / (t1 - t0))
    ang = a0 + (a1 - a0) * u
    qs = np.array([S.qmul(qw, S.qaxis([0, 1.0, 0], a)) for a in ang])
    rel = {}
    for o in riders:
        po, qo = fl.obj_pose(o, t0)
        rel[o] = (S.qinvrot(ql0, po - pl), S.qmul(S.qconj(ql0), qo))
    fl.obj_quat[fr, il] = qs
    after = fl.fr(t1)
    qa = S.qmul(qw, S.qaxis([0, 1.0, 0], a1))
    fl.obj_quat[after, il] = qa
    for o, (rp, rq) in rel.items():
        io = fl.oi(o)
        fl.obj_pos[fr, io] = pl + S.qrot(qs, np.broadcast_to(rp, (len(fr), 3)))
        fl.obj_quat[fr, io] = S.qmul(qs, np.broadcast_to(rq, (len(fr), 4)))
        fl.obj_pos[after, io] = pl + S.qrot(qa, rp)
        fl.obj_quat[after, io] = S.qmul(qa, rq)
        fl.support[o][fr] = ""
        fl.support[o][after] = ""
    # the free edge (leaf frame: x = -w at fold angle 0) and the hand following it
    edge_l = np.array([-0.1145, 0.0, -0.004])
    edges = pl + S.qrot(qs, np.broadcast_to(edge_l, (len(fr), 3)))
    if link_hand:
        _, hq = fl.hand_pose(side, t0)
        fl.set_hand(side, edges + [0, 0, 0.03], hq, fr, scripted=True)
        fl.set_hand(side, edges[-1] + [0, 0, 0.03], hq, fl.fr(t1, t1 + 0.4))
    if touch:
        H = SOMA.hand(side)
        for lk in ([link] if link else [H.distal("thumb"), H.distal("index")]):
            fl.contact(lk, LEFT, fr, edges, np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)


def _insert(fl, side, obj, t_reach, t_close, t_lift, t_pre, t_in, t_open, home_pose, toss=False, depth=1.0, press_after=0.0,
            on_top=False, crooked=0.0, force=0.5, push=False):
    p0, q0 = fl.obj_pose(obj, 0)
    frame = W if obj == CARD else LEFT                     # the notes' pocket is on the (tilted) left leaf
    pf, qw = fl.obj_pose(frame, t_pre)
    tgt = pf + S.qrot(qw, np.asarray(home_pose, float))
    if on_top:
        tgt = tgt + np.array([0, 0, 0.004])
    tgt = tgt + S.qrot(qw, [0, -(1 - depth) * 0.05, 0])
    qt = S.qmul(qw, S.qaxis([0, 0, 1.0], np.radians(crooked)))
    pre = tgt + S.qrot(qw, [0, -0.05, 0.004])
    if push:
        fl.slide(side, obj, t_close, t_in, tgt[:2] - p0[:2])
        return
    if not toss:
        lay = _edge_pinch(fl, side, obj)
        fl.reach(side, obj, t_reach, t_close, lay=lay)
        fl.grasp(side, obj, t_close, t_open, lay, force=0.6)
    fl.move(obj, [(t_lift, p0, q0), (t_pre, pre, qt)], support_after=None, arc=0.03)
    fl.move(obj, [(t_pre, pre, qt), (t_in, tgt, qt)], support_after=None)
    fr = fl.fr(t_pre + 0.2, t_in)
    fl.contact(obj, W if obj == CARD else LEFT, fr, tgt, [0, 0, -1.0], force)
    fl.contact(obj, W if obj == CARD else LEFT, fl.fr(t_in, fl.T / fl.hz), tgt, [0, 0, -1.0], 0.03)
    if press_after and not toss:        # WC-Q1: pressed in at press_after N after it is in, the hand still on it
        fl.contact(obj, W if obj == CARD else LEFT, fl.fr(t_in + 0.03, t_in + 0.18), tgt, [0, 0, -1.0], press_after)


Q_OPEN = np.radians(15.0)                 # the leaf's open stop (a7_wallet open_stop_deg)
CARD_HOME = [0.059, -0.022, 0.0027]       # the card's bottom-face centre fully home in the slot (wallet frame)
BILLS_HOME = [-0.059, 0.0108, -0.0038]    # the notes' bottom-face centre home in the pocket (left-leaf frame)


def success_log(*, card_side: str = "R", bills_first: bool = False, card_push: bool = False, card_toss: bool = False,
                card_depth: float = 1.0, card_on_top: bool = False, card_crooked: float = 0.0, card_force: float = 0.5,
                no_bills: bool = False, never_close: bool = False, close_touch: bool = True, close_link: str | None = None,
                card_falls_out: bool = False, keep_holding: bool = False, slow: float = 1.0, return_home: bool = True,
                duration_s: float = 20.0, press_after_in: float = 0.0, card_grip: str = "key"):
    """The scripted ideal and its variants: card_side (the hand that opens and does the card; the other does the notes
    and closes), bills_first, card_push (slid on the table, no grasp), card_toss (moved in with no hand), card_depth
    (fraction of the full insertion), card_on_top (lying on the slot's panel), card_crooked (deg), card_force (N while
    sliding in), no_bills, never_close, close_touch False (the leaf turns with nobody on it), close_link (a non-hand link
    closes it), card_falls_out (the card leaves the slot as the wallet closes), keep_holding (the closing hand stays on
    the leaf), slow, return_home."""
    CARD_GRIP[0] = card_grip
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 18.0 * k + 3.0))
    cs = card_side
    bs = "L" if cs == "R" else "R"
    T = lambda v: v * k
    # open: the card hand lifts the top leaf's free edge and turns it over the spine
    pe = _wpt(fl, [0.1145, 0.0, 0.0405])          # 3 cm over the closed top leaf's free edge
    fl.hand_track(cs, [(T(0.5), None, None), (T(1.5), pe, None)], arc=0.06)
    _leaf(fl, T(1.6), T(2.8), np.pi, Q_OPEN, side=cs)
    t_card, t_bill = (T(3.0), T(6.6)) if not bills_first else (T(6.6), T(3.0))
    a, b = t_card, t_bill
    _insert(fl, cs, CARD, a, a + T(1.0), a + T(1.3), a + T(2.4), a + T(3.2), a + T(3.4), CARD_HOME, toss=card_toss, press_after=press_after_in,
            depth=card_depth, on_top=card_on_top, crooked=card_crooked, force=card_force, push=card_push)
    if not no_bills:
        _insert(fl, bs, BILLS, b, b + T(1.0), b + T(1.3), b + T(2.4), b + T(3.2), b + T(3.4), BILLS_HOME)
    if return_home:
        fl.home(cs, a + T(3.5), a + T(5.0))
    t_c = b + T(5.0) if not bills_first else a + T(5.0)
    if not never_close:
        pl_, ql_ = fl.obj_pose(LEFT, t_c)
        pe2 = pl_ + S.qrot(ql_, [-0.1145, 0.0, -0.004]) + [0, 0, 0.03]   # 3 cm over the open leaf's free edge
        fl.hand_track(bs, [(max(a, b) + T(3.5), None, None), (t_c, pe2, None)], arc=0.06)
        riders = (BILLS,) if not no_bills else ()
        _leaf(fl, t_c + T(0.2), t_c + T(1.4), Q_OPEN, np.pi, riders=riders, side=bs, touch=close_touch, link=close_link,
              link_hand=close_touch)
        if keep_holding:
            fr = fl.fr(t_c + T(1.4), fl.T / fl.hz)
            pl, ql = fl.obj_pose(LEFT, t_c + T(1.5))
            edge = pl + S.qrot(ql, [-0.1145, 0.0, -0.004])
            fl.contact(SOMA.hand(bs).distal("thumb"), LEFT, fr, edge, [0, 0, -1.0], 1.0)
        elif return_home:
            fl.home(bs, t_c + T(1.6), t_c + T(3.2))
    if card_falls_out:
        pc, qc = fl.obj_pose(CARD, t_c)
        fl.move(CARD, [(t_c + T(0.4), pc, qc), (t_c + T(1.2), pc + S.qrot(qc, [0, -0.06, 0]), qc)], support_after=None)
    return fl.build()


EXPLOITS = {
    # fakes of the events
    "card_pushed_not_grasped": {"kw": {"card_push": True}, "why": "the palm slides the card along the table toward the "
                                "slot, no grasp", "no_events": ["E2", "E3", "E6"], "zero": ["X2", "X4", "X5"]},
    "card_index_only": {"kw": {"card_grip": "index_only"}, "why": "v4: one index under the card lifts it, no "
                        "opposed thumb (a one-finger push / touch, not a key pinch)", "no_events": ["E2", "E3", "E6"],
                        "zero": ["X2", "X4"]},
    "card_thumb_index_same_side": {"kw": {"card_grip": "same_side"}, "why": "v4: thumb and index both on top (no "
                                   "opposition)", "no_events": ["E2", "E3", "E6"], "zero": ["X2", "X4"]},
    "card_tossed_in": {"kw": {"card_toss": True}, "why": "the card moves into the slot with no hand on it (hole 7)",
                       "no_events": ["E2", "E3"], "zero": ["X2", "X4"]},
    "card_half_in": {"kw": {"card_depth": 0.1}, "why": "the card stops with < 60 % inside", "no_events": ["E3", "E6"],
                     "zero": ["X2", "X4"]},
    "card_on_top_of_slot": {"kw": {"card_on_top": True}, "why": "the card lies on the slot's panel, not in it",
                            "no_events": ["E3"], "zero": ["X2"]},
    "card_crooked": {"kw": {"card_crooked": 35.0}, "why": "the card turned 35 deg (not in a slot)",
                     "no_events": ["E3"], "zero": ["X2"]},
    "no_bills": {"kw": {"no_bills": True}, "why": "the notes are never put in", "no_events": ["E4", "E5", "E6"],
                 "zero": ["X3", "X4", "X5"]},
    "never_closed": {"kw": {"never_close": True}, "why": "the wallet is left open", "no_events": ["E6", "E7"],
                     "zero": ["X4", "X5", "M7"]},
    "leaf_turns_by_itself": {"kw": {"close_touch": False}, "why": "the leaf closes with nobody on it (a tampered log)",
                             "no_events": ["E6"], "zero": ["X4", "X5"]},
    "card_falls_out_on_close": {"kw": {"card_falls_out": True}, "why": "the card leaves the slot as the wallet closes",
                                "no_events": ["E6"], "zero": ["X4"]},
    "hand_stays_on_wallet": {"kw": {"keep_holding": True}, "why": "the closing hand never lets go (hole 9)",
                             "events": ["E6"], "no_events": ["E7"], "zero": ["X5", "M7"]},
    # either hand, either order; manner losses stay in their items
    "swapped_hands": {"kw": {"card_side": "L"}, "why": "the left hand opens and does the card, the right does the notes",
                      "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"], "min_total": 85},
    "bills_first": {"kw": {"bills_first": True}, "why": "the notes go in before the card (allowed)",
                    "events": ["E3", "E5", "E6"], "min_total": 95},
    "closed_with_forearm": {"kw": {"close_link": "LeftForeArm"}, "why": "the forearm folds the leaf over (the outcome "
                            "counts; C5 and C3 lose)", "events": ["E6"], "lost_only": ["C5", "C3"]},
    "card_forced": {"kw": {"card_force": 30.0}, "why": "the card is jammed in at 30 N", "lost_only": {"C4": 3.0}},
    "card_pressed_after_in": {"kw": {"press_after_in": 30.0}, "why": "WC-Q1 (hole 21, window end): the card pressed "
                              "at 30 N after E3, before the hand lets go", "lost_only": {"C4": 3.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 58.0}, "why": "the same performance 3x slower (the scripted 3x-slow "
             "opening reach also fails M4's LDLJ floor)", "lost_only": ["M3", "M4"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E8"],
                  "zero": ["M3"]},
}
