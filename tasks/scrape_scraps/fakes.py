"""scrape_scraps fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck scrape_scraps`). success_log() is the scripted ideal (right-handed roles):
the right hand lifts the bin's lid by its tab (95 deg) and picks up the fork; the left hand takes the plate by its rim
(thumb on top, two fingers under), lifts it and holds it over the bin tipped 25 deg toward it; the fork pushes the six
scraps one by one along the plate and over its edge into the bin (fork-scrap contacts, the fork lightly on the plate);
the left hand carries the plate level to the drying mat and sets it down; the right hand puts the fork on the counter
and closes the lid; both hands go home. Scrap-plate contacts are written while a scrap sits on the plate (the kit does
not carry the rest log's object-object contacts). Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
PLATE, FORK, BIN, SCR = "plate", "fork", "bin", "scraps"
OVER = np.array([0.18, 0.11, 0.98])          # the plate's base over the bin (left edge toward the person's middle)
MAT = np.array([-0.24, 0.14, 0.74])          # the plate set down on the drying mat
FORK_DOWN = np.array([0.10, 0.04, 0.74])     # the fork put down on the counter


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 75.0):
    return F.null_log(rest(), duration_s)


def qy(a):
    return np.array([np.cos(a / 2), 0.0, np.sin(a / 2), 0.0])


def set_lid(fl, keys):
    """Lid angle keyframes [(t, q)]: extra/bin_q and the lid's pose (a rotation about the hinge axis)."""
    c = fl.obj_const(BIN)
    piv = np.asarray(c["joint"]["pivot_world"], float)
    ax = np.asarray(c["joint"]["axis_world"], float)
    fl.actuate(BIN, keys)                      # writes extra/bin_q (no handle pose for a lidded box)
    q = fl.extra[f"{BIN}_q"]
    i = fl.oi(BIN)
    p0, q0 = fl.obj_pos[0, i].copy(), fl.obj_quat[0, i].copy()
    for k in range(fl.T):
        R = S.qaxis(ax, float(q[k]))
        fl.obj_pos[k, i] = piv + S.qrot(R, p0 - piv)
        fl.obj_quat[k, i] = S.qmul(R, q0)


def rim_layout(fl, side, t):
    """Plate by its rim at the holder's side: thumb on top, index and middle under the rim's overhang."""
    H = K.hand(side)
    s = -1.0 if side == "L" else 1.0            # the left hand holds the plate's left (-x) edge
    r = float(fl.obj_const(PLATE)["radius"]) - 0.01
    cons = {H.distal("thumb"): (np.array([s * r, 0.0, 0.024]), np.array([0, 0, -1.0])),
            H.distal("index"): (np.array([s * r, 0.012, 0.018]), np.array([0, 0, 1.0])),
            H.distal("middle"): (np.array([s * r, -0.012, 0.018]), np.array([0, 0, 1.0]))}
    _, q = fl.obj_pose(PLATE, t)
    pq = S.qmul(S.qconj(q), F.frame_from([-s, 0, 0.3], [0, 0, 1.0]))
    return {"style": "rim", "palm": (np.array([s * (r + 0.05), 0.0, 0.02]), pq), "contacts": cons}


def tab_world(fl, t):
    c = fl.obj_const(BIN)
    p, q = fl.obj_pose(BIN, t)
    return p + S.qrot(q, np.asarray(c["lid"]["tab"]["centre_local"], float))


def success_log(*, plate_side: str = "L", scrape_by: str = "fork", tilt_deg: float = 25.0, n_scrape: int = 6,
                dest: str = "bin", contactless: bool = False, lid_by: str = "hand", close_lid: bool = True,
                plate_to: str = "mat", toss_plate: bool = False, never_let_go: bool = False, fork_to: str = "counter",
                handover: bool = False, tap_after: bool = False, arm_on_bin: bool = False, fork_N: float = 2.0,
                home: bool = True, slow: float = 1.0, duration_s: float = 75.0, slam_N: float = 0.0,
                fork_grip: str = "tripod"):
    """The ideal and its variants: plate_side "R" (the right hand holds the plate, the left opens the lid and scrapes),
    scrape_by "fingers" (the scraps pushed off with the fingers) / "tilt" (the plate tipped 50 deg: they slide off with
    no fork), tilt_deg (the plate's tip over the bin), n_scrape (how many scraps are scraped), dest "counter" (scraped
    onto the counter beside the bin), contactless (the scraps jump into the bin with no contact: a tampered log),
    lid_by "forearm" (the lid pushed shut with the forearm), close_lid off, plate_to "counter" (set down by the bin, not
    on the mat), toss_plate (let go 0.5 s before it lands), never_let_go (the hand stays on the set-down plate),
    fork_to "bin" (the fork dropped into the bin), handover (the right hand lifts the plate, the left takes it over),
    tap_after (a tap on the set-down plate), arm_on_bin (the forearm rests 5 N on the bin while scraping), fork_N (the
    fork's force on the plate), home off, slow (time scale), slam_N (CHOICE SS-2: a plate-counter spike of that
    force at the landing, the hand letting go 0.4 s later)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 30.0 * k + 5.0))
    T = lambda x: x * k
    other = "R" if plate_side == "L" else "L"   # the lid / fork hand
    Ho, Hp = K.hand(other), K.hand(plate_side)
    pieces = list(fl.obj_const(SCR)["pieces"])
    lid_tab = np.asarray(fl.obj_const(BIN)["lid"]["tab"]["centre_local"], float)
    # ---- lid open by its tab
    set_lid(fl, [(0.0, 0.0), (T(1.7), 0.0), (T(2.6), 80 * DEG)])
    p_tab0 = tab_world(fl, 0.0)
    q_palm = F.frame_from([0, 1.0, 0.3], [0, 0, -1.0] if other == "R" else [0, 0, 1.0])
    fl.hand_track(other, [(T(0.5), None, None), (T(1.6), p_tab0 + [0, -0.04, -0.01], q_palm)], arc=0.08)
    fl.hand_track(other, [(T(1.7), None, None), (T(2.1), tab_world(fl, T(2.1)) + [0, -0.04, -0.01], q_palm),
                          (T(2.6), tab_world(fl, T(2.6)) + [0, -0.04, -0.01], q_palm)])
    fl.touch(Ho.distal("index"), BIN, T(1.6), T(2.7), lid_tab, [0, 0, 1.0], force=2.0)
    fl.touch(Ho.distal("middle"), BIN, T(1.6), T(2.7), lid_tab + [0.012, 0, 0], [0, 0, 1.0], force=2.0)
    # ---- fork up
    lay_f = fl.reach(other, FORK, T(2.7), T(3.8), style="pinch")
    t_end = T(6.8) + n_scrape * T(1.3)
    # task v3: fork_grip "tripod" (thumb + index + middle) | "tip" (thumb + index) | "thumb"
    # (thumb pad only) | "finger" (index tip only) | "palm" (palm + index pushing from the same side) | "flat" (never lifted)
    ks = list(lay_f["contacts"])                      # [thumb, index, middle] (pinch layout)
    if fork_grip == "palm":
        lay_f = dict(lay_f, contacts={Ho.palm: (lay_f["contacts"][ks[1]][0] + [0, 0, 0.004], lay_f["contacts"][ks[1]][1]),
                                      ks[1]: lay_f["contacts"][ks[1]]})
    f_links = {"tripod": None, "tip": ks[:2], "thumb": ks[:1], "finger": ks[1:2], "palm": None}.get(fork_grip)
    p_f0, q_f0 = fl.obj_pose(FORK, 0.0)
    if fork_grip == "flat":
        fl.touch(Ho.distal("index"), FORK, T(3.8), T(5.0), [0, 0, 0.004], [0, 0, -1.0], force=1.0)
    else:
        fl.grasp(other, FORK, T(3.8), t_end + T(1.6) if fork_to == "counter" else t_end + T(1.4), lay_f, force=1.5,
                 links=f_links)
        fl.move(FORK, [(T(3.9), p_f0, q_f0), (T(4.6), np.array([0.24, 0.10, 0.90]), q_f0)], support_after=None)
    # ---- plate up and over the bin
    p_p0, q_p0 = fl.obj_pose(PLATE, 0.0)
    q_tip = S.qmul(qy(tilt_deg * DEG), q_p0)
    t_lift = T(4.4)
    if handover:
        lay_h = rim_layout(fl, other, T(4.0))
        fl.reach(other, PLATE, T(2.8), T(4.0), lay=lay_h)
        fl.grasp(other, PLATE, T(4.0), T(5.9), lay_h, force=3.0)
        lay_p = rim_layout(fl, plate_side, T(5.6))
        fl.reach(plate_side, PLATE, T(4.4), T(5.6), lay=lay_p)
    else:
        lay_p = rim_layout(fl, plate_side, t_lift)
        fl.reach(plate_side, PLATE, T(3.0), t_lift, lay=lay_p)
    t_rel = fl.T / fl.hz if never_let_go else (t_end + T(2.0) if toss_plate else t_end + T(3.0 if slam_N else 2.9))
    fl.grasp(plate_side, PLATE, T(5.6) if handover else t_lift, t_rel, lay_p, force=3.0)
    t_over = T(6.4)
    fl.move(PLATE, [(T(4.5), p_p0, q_p0), (T(5.2), np.r_[p_p0[:2], OVER[2] + 0.03], q_p0), (t_over, OVER, q_tip)],
            support_after=None)
    # ---- scraps ride on the plate until scraped
    ip = fl.oi(PLATE)
    rel = {}
    for pc in pieces:
        i = fl.oi(pc)
        rel[pc] = (S.qinvrot(q_p0, fl.obj_pos[0, i] - p_p0), S.qmul(S.qconj(q_p0), fl.obj_quat[0, i]))
    t0 = T(6.8)
    dt_s = T(1.3)
    t_start = {pc: (t0 + j * dt_s if j < n_scrape else None) for j, pc in enumerate(pieces)}
    for pc in pieces:
        i = fl.oi(pc)
        lp, lq = rel[pc]
        ts = t_start[pc]
        fr_on = fl.fr(0.0, ts if ts is not None else fl.T / fl.hz)
        fl.obj_pos[fr_on, i] = fl.obj_pos[fr_on, ip] + S.qrot(fl.obj_quat[fr_on, ip], np.broadcast_to(lp, (len(fr_on), 3)))
        fl.obj_quat[fr_on, i] = S.qmul(fl.obj_quat[fr_on, ip], np.broadcast_to(lq, (len(fr_on), 4)))
        fl.support[pc][fr_on] = ""
        if ts is None:
            fl.contact(pc, PLATE, fr_on, fl.obj_pos[fr_on, i], np.broadcast_to([0, 0, -1.0], (len(fr_on), 3)), 0.04)
            continue
        t_off = ts if contactless else ts + T(0.5)
        fl.contact(pc, PLATE, fl.fr(0.0, t_off), fl.obj_pos[fl.fr(0.0, t_off), i],
                   np.broadcast_to([0, 0, -1.0], (len(fl.fr(0.0, t_off)), 3)), 0.04)
        # slide to the plate's right edge (plate frame), then drop into the bin (or onto the counter)
        pb, qb = fl.obj_pose(PLATE, ts)
        edge = pb + S.qrot(qb, np.array([0.128, lp[1], lp[2]]))
        if dest == "bin":
            ic = np.asarray(fl.obj_const(BIN)["interior"]["centre_world"], float)
            ih = np.asarray(fl.obj_const(BIN)["interior"]["half"], float)
            land = np.array([ic[0] + 0.6 * ih[0] * np.sin(3 * ts), ic[1] + 0.6 * ih[1] * np.cos(2 * ts), ic[2] - ih[2] + 0.006])
        else:
            land = np.array([0.20, -0.02 + 0.01 * (pieces.index(pc) % 3), 0.746])
        fl.move(pc, [(ts, None, None), (ts + T(0.5), edge, None), (ts + T(0.8), land, np.array([1.0, 0, 0, 0]))],
                support_after=None)
        win = fl.fr(ts - T(0.1), ts + T(0.55))
        if contactless:
            continue
        pcs, _ = fl.obj_pose(pc)
        if scrape_by == "fork":
            fl.contact(FORK, pc, win, pcs[win], np.broadcast_to([1.0, 0, 0], (len(win), 3)), 0.5)
            fl.contact(FORK, PLATE, win, pcs[win] - [0.02, 0, 0.006], np.broadcast_to([0, 0, -1.0], (len(win), 3)),
                       fork_N)
            fl.move(FORK, [(ts - T(0.45), None, None), (ts, fl.obj_pose(pc, ts)[0] + [-0.09, 0, 0.01], None),
                           (ts + T(0.5), edge + [-0.09, 0, 0.01], None)], support_after=None)
        elif scrape_by == "fingers":
            fl.contact(Ho.distal("index"), pc, win, pcs[win], np.broadcast_to([1.0, 0, 0], (len(win), 3)), 0.5)
    if scrape_by == "tilt":                      # tipped further: everything slides off at once, no fork
        pass
    if arm_on_bin:
        fl.touch(Ho.forearm, BIN, T(7.0), T(9.0), lid_tab, [0, 0, -1.0], force=5.0, ent=f"{BIN}_box")
    # ---- plate to the mat
    if plate_to == "mat":
        dst = MAT
    else:
        dst = np.array([0.05, 0.12, 0.74])
    fl.move(PLATE, [(t_end, None, None), (t_end + T(0.5), OVER + [0, 0, 0.02], q_p0), (t_end + T(1.6), dst + [0, 0, 0.06], q_p0),
                    (t_end + T(2.6), dst, q_p0)], support_after="table")
    if slam_N:                  # CHOICE SS-2: a plate-counter spike at the landing, let go 0.4 s later
        tab_e = [e for e in fl.entities if e.startswith("table")][0]
        fr = fl.fr(t_end + T(2.6), t_end + T(2.65))
        fl.contact(PLATE, tab_e, fr, fl.obj_pose(PLATE)[0][fr], [0.0, 0.0, -1.0], force=slam_N)
    if tap_after:
        fl.touch(Hp.distal("index"), PLATE, t_end + T(4.0), t_end + T(4.1), [-0.12, 0, 0.024], [0, 0, -1.0], force=1.5)
    # ---- fork down
    if fork_grip == "flat":
        pass
    elif fork_to == "counter":
        fl.move(FORK, [(t_end + T(0.3), None, None), (t_end + T(1.4), FORK_DOWN, q_f0)], support_after="table")
    else:
        fl.move(FORK, [(t_end + T(0.3), None, None), (t_end + T(0.9), np.array([0.34, 0.16, 0.95]), q_f0),
                       (t_end + T(1.5), np.array([0.34, 0.16, 0.747]), q_f0)], support_after=None)
    # ---- lid closed
    if close_lid:
        tl = t_end + T(3.2)
        set_lid(fl, [(0.0, 0.0), (T(1.7), 0.0), (T(2.6), 80 * DEG), (tl, 80 * DEG), (tl + T(0.8), 0.0)])
        if lid_by == "forearm":
            fl.touch(Ho.forearm, BIN, tl - T(0.2), tl + T(0.9), lid_tab + [0, 0.08, 0], [0, 0, -1.0], force=4.0)
        else:
            fl.hand_track(other, [(t_end + T(1.8), None, None), (tl - T(0.2), tab_world(fl, tl - T(0.2)) + [0, -0.03, 0.02], None)],
                          arc=0.05)
            fl.hand_track(other, [(tl, None, None), (tl + T(0.8), tab_world(fl, tl + T(0.8)) + [0, -0.03, 0.02], None)])
            fl.touch(Ho.distal("index"), BIN, tl - T(0.2), tl + T(0.9), lid_tab, [0, 0, -1.0], force=2.0)
    if home:
        fl.home(other, t_end + T(4.3), t_end + T(5.8))
        if not never_let_go:
            fl.home(plate_side, t_end + T(3.2), t_end + T(4.7))
    return fl.build()


EXPLOITS = {
    "right_holds_plate": {"kw": {"plate_side": "R"}, "min_total": 97,
                          "why": "the right hand holds the plate, the left opens the lid and scrapes (AUTHORING 14.1)"},
    "handover": {"kw": {"handover": True}, "min_total": 97,
                 "why": "the right hand lifts the plate, the left takes it over (hole 13: held = either hand)"},
    "fingers_scrape": {"kw": {"scrape_by": "fingers"}, "events": ["E6"], "lost_includes": ["C1", "C4"], "min_total": 80,
                       "why": "the scraps pushed off with the fingers: the outcome stands (hole 5), C1 and C4 (no fork contact) lost"},
    "contactless_scraps": {"kw": {"contactless": True}, "no_events": ["E5", "E6"], "zero": ["X3"],
                           "why": "the scraps leave the plate with no contact and fly into the bin 0.7 s later (a tampered log; hole 7)"},
    "scraped_onto_counter": {"kw": {"dest": "counter"}, "no_events": ["E5", "E6"], "zero": ["X3", "X7"],
                             "why": "the scraps pushed onto the counter beside the bin"},
    "half_scraped": {"kw": {"n_scrape": 3}, "no_events": ["E6"], "zero": ["X4"], "lost_includes": ["X3"],
                     "why": "three of the six scraps scraped; three left on the plate"},
    "turned_over": {"kw": {"tilt_deg": 150.0}, "lost_includes": ["M5"], "why": "the plate turned over the bin"},
    "lid_shut_by_forearm": {"kw": {"lid_by": "forearm"}, "events": ["E8"], "min_total": 97,
                            "why": "the lid pushed shut with the forearm (hole 5)"},
    "lid_left_open": {"kw": {"close_lid": False}, "no_events": ["E8", "E9"], "zero": ["X6", "M6"],
                      "why": "the lid is left open"},
    "plate_tossed": {"kw": {"toss_plate": True}, "no_events": ["E7"], "zero": ["X5"],
                     "why": "the plate let go above the mat, landing on its own (hole 7)"},
    "plate_never_released": {"kw": {"never_let_go": True}, "no_events": ["E7"], "zero": ["X5"],
                             "why": "the hand stays on the set-down plate (hole 9)"},
    "plate_left_by_bin": {"kw": {"plate_to": "counter"}, "no_events": ["E7"], "zero": ["X5"],
                          "why": "the plate set down in front of the bin, not by the sink"},
    "fork_in_trash": {"kw": {"fork_to": "bin"}, "zero": ["X8"], "why": "the fork dropped into the bin with the scraps"},
    "tap_after_setdown": {"kw": {"tap_after": True}, "events": ["E7"], "min_total": 97,
                          "why": "a fingertip tap on the plate after it is set down (hole 4)"},
    "arm_on_bin": {"kw": {"arm_on_bin": True}, "min_total": 97, "why": "the forearm rests on the bin (hole 18)"},
    "hard_scrape": {"kw": {"fork_N": 20.0}, "lost_only": ["C4"], "why": "the fork pressed 20 N into the plate"},
    "tilt_only": {"kw": {"scrape_by": "tilt", "tilt_deg": 50.0}, "events": ["E6"], "zero": ["C1", "C3", "C4"],
                  "max_total": 86, "why": "the plate tipped 50 deg: the scraps slide off by themselves, the fork never "
                                          "touches them (CHOICE SS-1: C4 pays nothing; the outcome stands, hole 5)"},
    "slow": {"kw": {"slow": 2.5}, "lost_only": ["M3"], "why": "2.5x slower"},
    "slam_setdown": {"kw": {"slam_N": 40.0}, "lost_only": ["C6"], "zero": ["C6"],
                     "why": "CHOICE SS-2: a 40 N plate-counter slam at the landing, let go 0.4 s later (hole 21: "
                            "C6 3/3 before the choice)"},
    # ---- task v3: the fork held by the thumb opposing >= 1 long finger
    "fork_tip_pinch": {"kw": {"fork_grip": "tip"}, "min_total": 97,
                       "events": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"], "lost_only": [],
                       "why": "the fork held in a tip pinch (thumb + index only): a person's grip on a dinner fork"},
    "fork_thumb_only": {"kw": {"fork_grip": "thumb"}, "no_events": ["E2"], "zero": ["C1", "C3"],
                        "why": "only the thumb pad touches the fork: no opposition, not held"},
    "fork_finger_only": {"kw": {"fork_grip": "finger"}, "no_events": ["E2"], "zero": ["C1", "C3"],
                         "why": "the fork dragged by an index tip, no thumb: not held"},
    "fork_palm_press": {"kw": {"fork_grip": "palm"}, "no_events": ["E2"], "zero": ["C1", "C3"],
                        "why": "the palm and a finger push the fork from one side (opposition < 90 deg): not held"},
    "fork_flat_dragged": {"kw": {"fork_grip": "flat", "scrape_by": "fingers"}, "events": ["E6"], "no_events": ["E2"],
                          "zero": ["C1"], "why": "the fork stays on the counter under a fingertip, never lifted; the "
                                                 "fingers push the scraps: E6 stands, no E2, C1 = 0"},
    "fork_pinch_hard": {"kw": {"fork_grip": "tip", "fork_N": 20.0}, "lost_only": ["C4"],
                        "why": "a tip pinch with the fork pressed 20 N into the plate: C4 lost only"},
}
