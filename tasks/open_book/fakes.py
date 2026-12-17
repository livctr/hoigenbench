"""open_book fake logs (docs/AUTHORING.md section 9), built with hoigenbench.taskkit.fakes on the task's real rest frame
(source/rest_log, written by `hgb taskcheck open_book --write-rest`). The book's state is scripted as its logged
hinge / bend angles (extra/book_hinge, extra/book_bend), the hands as kit tracks, the contacts as records on the book's
element entities. success_log() is the scripted ideal; its keyword switches make the exploits and failures that
EXPLOITS lists (tests/test_rubric_open_book.py and taskcheck run them).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def _ramp(t, t0, t1, a0, a1):
    u = np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1)
    return a0 + (a1 - a0) * F.minjerk(u)


def success_log(*, side: str = "R", open_at: int | None = None, no_touch: bool = False, never_flat: bool = False,
                remove_bm: bool = True, push_bm: bool = False, land_fast: bool = False, crease_deg: float = 8.0,
                book_moves: float = 0.0, hold_at_end: bool = False, slow: float = 1.0, return_home: bool = True,
                push_book: bool = False, open_elsewhere_first: bool = False, fling_bm: bool = False,
                tap_only: bool = False, duration_s: float = 14.0):
    """The scripted ideal (right hand: reach to the bookmark's end, pinch, lift, turn the half over to the left, lay it
    flat, pinch the bookmark on the right page, lay it beside the book on the right, home) and its variants:
    side "L" (the left hand does it all), open_at (the split index the book opens at; default the bookmark's),
    no_touch (the hinge state changes with no hand on the book: a faked mechanism), never_flat (turned only to 90 deg),
    remove_bm False (the bookmark stays in), push_bm (the bookmark shoved off the page by the palm, no pinch),
    land_fast (the turned half dropped: reaches flat at ~1500 deg/s), crease_deg (peak page bend), book_moves (m the
    book slides during the turn), hold_at_end (a hand stays on the book), slow (time scale), return_home,
    push_book (the closed book pushed across the table, never opened), open_elsewhere_first (opened at split 2 first,
    closed again, then opened at the bookmark), fling_bm (the opening pinch is held past the opening, then the
    bookmark leaves the book with no new pinch: flung off / swept), tap_only (the pages rise with no hand on them but a
    0.15 s index tap on the bookmark as they start)."""
    k_ = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 14.0 * k_ + 2.0))
    T, t = fl.T, fl.t
    C = fl.obj_const("book")
    N = int(C["n_groups"])
    kb = int(C["bookmark_after"])
    k_open = kb if open_at is None else int(open_at)
    hinge = np.zeros((T, N + 1))
    bend = np.zeros((T, N))
    H = SOMA.hand(side)
    ts = {k: v * k_ for k, v in dict(reach=0.6, close=1.6, lift=2.4, turn0=2.5, flat=3.9, rel=4.1, reach2=4.3,
                                      close2=5.0, place=6.0, open2=6.2, home=7.8).items()}
    pb, qb = fl.obj_pose("book", 0)
    axis_w = pb.copy()                                        # the spine body's frame is ON the hinge axis

    if push_book:
        fl.slide(side, "book", ts["close"], ts["flat"], [0.10, 0.0])
        if return_home:
            fl.home(side, ts["flat"] + 0.2, ts["flat"] + 1.6)
        fl.set_extra("book_hinge", hinge)
        fl.set_extra("book_bend", bend)
        return fl.build()

    if open_elsewhere_first:                                   # a first opening at split 2, put back, before the real one
        tA, tB = 0.9 * k_, 1.5 * k_
        for j in range(0, 3):
            hinge[:, j] = np.maximum(hinge[:, j], np.where(t < (tA + tB) / 2, _ramp(t, tA, (tA + tB) / 2, 0, 40 * DEG),
                                                           _ramp(t, (tA + tB) / 2, tB, 40 * DEG, 0)))
        fl.touch(H.distal("index"), "book", tA, tB, [0.10, 0.0, 0.0], ent=f"book_g2")

    # 1) reach to the bookmark's protruding end and pinch it
    lay = fl.reach(side, "bookmark", ts["reach"], ts["close"], style="slab")
    if tap_only:
        no_touch = True
        fl.touch(H.distal("index"), "bookmark", ts["close"], ts["close"] + 0.15, [0.06, 0.0, 0.0002], [0, 0, -1.0], 1.0)
    if not no_touch:
        fl.grasp(side, "bookmark", ts["close"], ts["lift"] + (0.5 * k_ if fling_bm else 0.0), lay, force=1.5)
    # 2) lift: the half above the split rises to 25 deg; the bookmark's end rises with it
    top = 90 * DEG if never_flat else 180 * DEG
    land = ts["flat"]
    up = _ramp(t, ts["close"], ts["lift"], 0, 25 * DEG)
    up = np.where(t >= ts["turn0"], _ramp(t, ts["turn0"], land, 25 * DEG, top), up)
    if land_fast:                                            # dropped: held at 150 deg, then flat within 2 frames at the
        t165 = t[np.argmax(up >= 165 * DEG)]                 # moment the ideal reaches 165 (the same E3 frame)
        up = np.where((up > 150 * DEG) & (t < t165), 150 * DEG, up)
        up = np.where(t >= t165, top, up)
    for j in range(k_open + 1):
        hinge[:, j] = np.maximum(hinge[:, j], up)
    pm, qm = fl.obj_pose("bookmark", 0)
    lift_dz = 0.03
    fl.move("bookmark", [(ts["close"], pm, qm), (ts["lift"], pm + [0, 0, lift_dz], qm)], support_after=None)
    fl.move("bookmark", [(ts["lift"], pm + [0, 0, lift_dz], qm), (ts["turn0"], pm, qm)], support_after="auto")
    # 3) the fingers under the lifted half turn it over to the left (palm along an arc about the spine)
    if not no_touch:
        r = 0.10
        a_end = (175 if not never_flat else 90) * DEG
        p_end = axis_w + np.array([r * np.cos(a_end), 0.0, r * np.sin(a_end) + 0.02])
        fl.hand_track(side, [(ts["lift"], None, None), (land, p_end, None)], arc=0.10)   # one smooth arc over the spine
        fr = fl.fr(ts["lift"], land)
        under = f"book_g{k_open}" if k_open >= 1 else "book_front"
        for link in (H.distal("index"), H.distal("middle")):
            pl = fl.link_pos[fr, fl.li(link)]
            fl.contact(link, under, fr, pl + [0, 0, 0.005], [0, 0, 1.0], 1.2)
    if crease_deg:
        bend[:, k_open] = np.where((t > ts["turn0"]) & (t < land), crease_deg * DEG * np.sin(
            np.pi * np.clip((t - ts["turn0"]) / max(land - ts["turn0"], 1e-9), 0, 1)), 0)
    if book_moves:
        fl.move("book", [(ts["turn0"], pb, qb), (ts["flat"], pb + [book_moves, 0, 0], qb)], support_after="table")
    # 4) the bookmark: pinched on the right page, laid on the table to the right of the book
    t_rel2 = ts["place"]
    if fling_bm:                                             # the bookmark leaves the book with no removal pinch
        dest = np.array([pb[0] + 0.21, pm[1] - 0.02, fl.obj_pose("bookmark", 0)[0][2] - 0.0112])
        fl.move("bookmark", [(ts["lift"] + 0.5 * k_, None, None), (ts["lift"] + 0.9 * k_, dest, None)],
                support_after="table")
    elif push_bm:
        fl.hand_track(side, [(ts["rel"], None, None), (ts["reach2"] + 0.3, pm + [-0.02, 0, 0.03], None)])
        fl.slide(side, "bookmark", ts["close2"], ts["place"], [0.17, -0.02])
    elif remove_bm:
        lay2 = fl.reach(side, "bookmark", ts["rel"], ts["close2"], style="slab")
        fl.grasp(side, "bookmark", ts["close2"], t_rel2, lay2, force=1.0)
        dest = np.array([pb[0] + 0.21, pm[1] - 0.02, fl.obj_pose("bookmark", 0)[0][2] - 0.0112])
        fl.place_at("bookmark", ts["close2"], ts["place"], dest, support_after="table", lift=0.03)
    if hold_at_end:
        L2 = SOMA.hand("L")
        fl.touch(L2.palm, "book", ts["place"], fl.t[-1] + 1, [-0.10, 0.0, 0.0], [0, 0, -1.0], 2.0, ent="book_front")
    # 5) home
    if return_home:
        fl.home(side, ts["open2"], ts["home"])
    fl.set_extra("book_hinge", hinge)
    fl.set_extra("book_bend", bend)
    return fl.build()


EXPLOITS = {
    # fakes: the event named after the imitated action must not fire; its items must be lost
    "book_pushed_not_opened": {"kw": {"push_book": True}, "why": "the closed book is pushed across the table",
                               "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "C1"], "max_total": 6},
    "pages_open_by_themselves": {"kw": {"no_touch": True}, "why": "the logged hinges open with no hand on the pages "
                                 "(a faked mechanism)", "no_events": ["E2"], "zero": ["X1", "C1"]},
    "opened_at_the_wrong_page": {"kw": {"open_at": 2}, "why": "opened and laid flat at split 2, not at the bookmark",
                                 "no_events": ["E2", "E3"], "zero": ["X1", "X2"]},
    "bookmark_left_in": {"kw": {"remove_bm": False}, "why": "the book is opened flat but the bookmark stays in",
                         "events": ["E3", "E6"], "no_events": ["E4", "E5"], "zero": ["X3", "C2"]},
    "bookmark_shoved_out": {"kw": {"push_bm": True}, "why": "the bookmark is pushed off the page by the palm, no pinch",
                            "no_events": ["E4"], "zero": ["C2"]},
    "turned_only_upright": {"kw": {"never_flat": True}, "why": "the pages are lifted to 90 deg, never laid flat",
                            "events": ["E2"], "no_events": ["E3", "E6"], "zero": ["X2"]},
    "other_hand": {"kw": {"side": "L"}, "why": "the left hand opens the book and takes the bookmark out (v2: C2 accepts either hand)",
                   "events": ["E2"], "zero": ["C1"]},
    # targeted manner failures: exactly their own item is lost
    "pages_dropped": {"kw": {"land_fast": True}, "why": "the turned half is dropped flat", "lost_only": ["C5"]},
    "pages_creased": {"kw": {"crease_deg": 70.0}, "why": "a page group bent 70 deg while turned",
                      "lost_only": {"X4": 5.0}},
    "opened_elsewhere_first": {"kw": {"open_elsewhere_first": True}, "why": "first opened at split 2, then at the "
                               "bookmark", "lost_only": {"X5": 4.0}},
    "slow": {"kw": {"slow": 3.0, "duration_s": 46.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the right hand stays where it let go",
                  "no_events": ["E7"], "zero": ["M7"]},
    "book_shoved_while_turning": {"kw": {"book_moves": 0.08}, "why": "the book slides 8 cm during the turn",
                                  "zero": ["M8"]},
    "opening_pinch_held_then_flung": {"kw": {"fling_bm": True}, "why": "the opening pinch is held past the opening, then "
                                      "the bookmark leaves the book with no new pinch (CHOICE 4)",
                                      "no_events": ["E4", "E5"], "zero": ["C2", "X3"]},
    "tap_then_pages_rise": {"kw": {"tap_only": True}, "why": "a 0.15 s tap on the bookmark, then the pages rise with no "
                            "hand on them (CHOICE 3)", "no_events": ["E2"], "zero": ["X1", "C1"]},
    "hand_left_on_book": {"kw": {"hold_at_end": True}, "why": "the left palm stays on the book to the end",
                          "no_events": ["E6", "E7"], "zero": ["C6", "M7"]},
}
