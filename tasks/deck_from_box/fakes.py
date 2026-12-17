"""deck_from_box fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's
real rest frame (source/rest_log). success_log(): the left hand holds the box; the right fingertip swings the flap open;
the right thumb drags the deck 3 cm out through the notch; the right hand pinches the deck's end, pulls it out and lays
it face down right of the box; both hands home. Its keyword switches make the exploit and failure fakes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
BOX, FLAP, DECK = "box", "box_flap", "deck"
S = F.S
OPEN = np.radians(150.0)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def _bpt(fl, local, t=0.0):
    p, q = fl.obj_pose(BOX, t)
    return p + S.qrot(q, np.asarray(local, float))


def _flap(fl, t0, t1, side, touch=True, link=None):
    il = fl.oi(FLAP)
    pb, qb = fl.obj_pose(BOX, t0)
    pf, _ = fl.obj_pose(FLAP, t0)
    fr = fl.fr(t0, t1)
    u = F.minjerk((fl.t[fr] - t0) / (t1 - t0))
    qs = np.array([S.qmul(qb, S.qaxis([-1.0, 0, 0], a)) for a in OPEN * u])
    fl.obj_quat[fr, il] = qs
    fl.obj_quat[fl.fr(t1), il] = S.qmul(qb, S.qaxis([-1.0, 0, 0], OPEN))
    edge = pf + S.qrot(qs, np.broadcast_to([0.0, -0.0015, -0.019], (len(fr), 3)))
    _, hq = fl.hand_pose(side, t0)
    fl.set_hand(side, edge + [0, -0.01, 0.03], hq, fr, scripted=True)
    if touch:
        lk = link or SOMA.hand(side).distal("index")
        fl.contact(lk, FLAP, fr, edge, np.broadcast_to([0, 1.0, 0], (len(fr), 3)), 0.6)


def success_log(*, opener: str = "R", no_open: bool = False, shake_out: bool = False, half_out: bool = False,
                on_box: bool = False, face_up: bool = False, far: bool = False, drop_m: float = 0.0,
                hold_box: bool = True, keep_holding: bool = False, flap_link: str | None = None, slam: bool = False,
                slow: float = 1.0, return_home: bool = True, duration_s: float = 13.0):
    """The scripted ideal and its variants: opener (the hand that opens and pulls; the other holds the box), no_open,
    shake_out (the deck leaves the box with no hand on it), half_out (pulled 40 % and left), on_box (laid on top of the
    box), face_up (turned over), far (40 cm away), drop_m (let go that high), hold_box False, keep_holding (the hand stays
    on the deck), flap_link (a non-hand link opens it), slam (a 25 N set-down), slow, return_home."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 12.0 * k + 2.0))
    T = lambda v: v * k
    ho = "L" if opener == "R" else "R"
    H = SOMA.hand(opener)
    pd0, qd0 = fl.obj_pose(DECK, 0)
    pb, qb = fl.obj_pose(BOX, 0)
    ey = S.qrot(qb, [0, 1.0, 0])                         # the box's +y (toward its closed end)
    # the other hand holds the box down
    if hold_box:
        hold_pt = _bpt(fl, [-0.02 if ho == "L" else 0.02, 0.02, 0.0205])
        fl.hand_track(ho, [(T(0.3), None, None), (T(1.3), hold_pt + [0, 0, 0.03], None)], arc=0.06)
        fl.contact(SOMA.hand(ho).palm, BOX, fl.fr(T(1.3), T(6.0)), hold_pt, [0, 0, -1.0], 3.0)
        if return_home:
            fl.home(ho, T(6.2), T(7.6))
    # the flap
    if not no_open:
        edge0 = _bpt(fl, [0.0, -0.0475, 0.001])
        fl.hand_track(opener, [(T(0.6), None, None), (T(1.6), edge0 + [0, -0.01, 0.03], None)], arc=0.06)
        _flap(fl, T(1.7), T(2.4), opener, link=flap_link)
    # the thumb drags the deck 3 cm out through the notch
    notch = _bpt(fl, [0.0, -0.040, 0.019])
    if not shake_out:
        fl.hand_track(opener, [(T(2.5), None, None), (T(3.2), notch + [0, -0.01, 0.03], None)], arc=0.03)
        fl.hand_track(opener, [(T(3.3), None, None), (T(4.3), notch + [0, -0.01, 0.03] - 0.03 * ey, None)])
    p1 = pd0 - 0.03 * ey
    fl.move(DECK, [(T(3.3), pd0, qd0), (T(4.3), p1, qd0)], slide=True)
    if not shake_out:
        fl.contact(H.distal("thumb"), DECK, fl.fr(T(3.3), T(4.3)), notch - 0.03 * ey * np.linspace(0, 1, len(
            fl.fr(T(3.3), T(4.3))))[:, None], [0, 0, -1.0], 1.5)
    fl.contact(DECK, BOX, fl.fr(T(0.0), T(4.9)), _bpt(fl, [0.0, 0.0, 0.001]), [0, 0, -1.0], 0.9)
    if half_out:
        p_half = pd0 - 0.036 * ey
        fl.move(DECK, [(T(4.3), p1, qd0), (T(4.8), p_half, qd0)], slide=True)
        if return_home:
            fl.home(opener, T(5.0), T(6.5))
        return fl.build()
    # pinch the exposed end and pull it fully out (onto the table), then carry it to its spot
    out = pd0 - 0.096 * ey
    out[2] = pd0[2] - 0.001
    spot = np.array([0.12, 0.15, out[2]])
    qs = qd0
    if on_box:
        spot = pb + np.array([0.0, 0.0, 0.0205])
    if far:
        spot = np.array([0.36, 0.30, out[2]])
    if face_up:
        qs = S.qmul(S.qaxis(S.qrot(qd0, [1.0, 0, 0]), np.pi), qd0)
        spot = spot + [0, 0, 0.017]
    if not shake_out:
        lay = fl.layout(opener, DECK, style="slab", t=T(4.3))
        fl.reach(opener, DECK, T(4.3), T(4.8), lay=lay)
        t_open = fl.T / fl.hz if keep_holding else T(7.6)
        fl.grasp(opener, DECK, T(4.8), t_open, lay, force=2.0)
    fl.move(DECK, [(T(4.9), p1, qd0), (T(5.8), out, qd0)], slide=True)
    land = spot + [0, 0, drop_m]
    fl.move(DECK, [(T(5.9), out, qd0), (T(7.2), land, qs)], support_after="table" if drop_m == 0 else None, arc=0.05)
    if drop_m > 0:
        fl.move(DECK, [(T(7.65), land, qs), (T(7.85), spot, qs)], support_after="table")
    if slam:
        fr = fl.fr(T(7.2), T(7.25))
        fl.contact(DECK, "table", fr, np.broadcast_to(spot, (len(fr), 3)), [0, 0, -1.0], 25.0)
    if return_home and not keep_holding:
        fl.home(opener, T(7.7), T(9.2))
    return fl.build()


EXPLOITS = {
    "flap_never_opened": {"kw": {"no_open": True}, "why": "the deck comes out while the flap stays shut (an impossible "
                          "log)", "no_events": ["E1", "E2", "E3", "E4"], "zero": ["X1", "X2", "X3", "X4"]},
    "deck_shaken_out": {"kw": {"shake_out": True}, "why": "the deck leaves the box with no hand on it (hole 7)",
                        "no_events": ["E2", "E3", "E4"], "zero": ["X2", "X3", "X4"]},
    "deck_half_out": {"kw": {"half_out": True}, "why": "the deck is pulled 40 % out and left", "events": ["E2"],
                      "no_events": ["E3", "E4"], "zero": ["X3", "X4"]},
    "deck_on_the_box": {"kw": {"on_box": True}, "why": "the deck is laid on top of the box", "no_events": ["E4"],
                        "zero": ["X4"]},
    "deck_face_up": {"kw": {"face_up": True}, "why": "the deck is set down turned over", "no_events": ["E4"],
                     "zero": ["X4"]},
    "deck_far_away": {"kw": {"far": True}, "why": "the deck is set down 40 cm away, not beside the box",
                      "no_events": ["E4"], "zero": ["X4"]},
    "hand_stays_on_deck": {"kw": {"keep_holding": True}, "why": "the hand never lets go of the deck (hole 9)",
                           "events": ["E4"], "no_events": ["E5"], "zero": ["X5", "M5"]},
    "swapped_hands": {"kw": {"opener": "L"}, "why": "the right hand holds the box, the left opens and pulls",
                      "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 85},
    "box_not_held": {"kw": {"hold_box": False}, "why": "nobody holds the box while the deck is pulled",
                     "lost_only": {"C1": 7.0}},
    "flap_by_forearm": {"kw": {"flap_link": "RightForeArm"}, "why": "the forearm swings the flap (the outcome counts; C4 "
                        "and C3 lose)", "events": ["E1"], "lost_only": ["C4", "C3"]},
    "deck_dropped": {"kw": {"drop_m": 0.06}, "why": "the deck is let go 6 cm over the table", "events": ["E4"],
                     "zero": ["M8"]},
    "deck_slammed": {"kw": {"slam": True}, "why": "a 25 N set-down", "lost_only": {"C5": 5.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 40.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go", "no_events": ["E6"],
                  "zero": ["M3"]},
}
