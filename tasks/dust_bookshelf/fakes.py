"""dust_bookshelf fake logs (docs/AUTHORING.md section 9) on the task's real rest frame (source/rest_log). success_log()
is the scripted ideal: one hand takes the duster out of its holder by the handle, runs the head along the lower shelf
(three passes across its front, two between the items) and then the upper shelf, lowers it back into the holder, lets
go, goes home. The head's shelf contacts are scripted at its lowest point. Keyword switches make the exploits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
G = 9.81
DEG = np.pi / 180
HEAD_C = 0.255              # duster frame: head centre on its axis (catalog.d/A11 hand_duster_short)
HEAD_LOW = 0.048            # the tipped head's lowest point under its centre (ellipsoid 35 / 75 mm, 30 deg)
TIP = 30 * DEG
YAW = 45 * DEG              # the duster yawed left of +y on the shelf's left half (source/reach.yaml)
YAW_R = 0 * DEG             # ... turning to straight ahead (+y) toward the right end (position-dependent yaw, so
X_L, X_R = -0.19, 0.19      # the handle end stays clear of the right side panel); linear in the head's x between X_L / X_R


def yaw_at(x):
    """The duster's yaw for a head at x (world): 45 deg left at X_L and left of it, YAW_R at X_R and right of it."""
    u = min(1.0, max(0.0, (float(x) - X_L) / (X_R - X_L)))
    return YAW + u * (YAW_R - YAW)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 30.0):
    return F.null_log(rest(), duration_s)


def q_tipped(yaw=YAW):
    """The duster's z axis pointing forward-left (yaw left of +y, across the fist) and 30 deg down."""
    return S.qmul(S.qaxis([0.0, 0.0, 1.0], yaw), S.qaxis([1.0, 0.0, 0.0], -(np.pi / 2 + TIP)))


def pose_for_head(pt):
    """Duster origin (handle end) with the head's lowest point at pt; the yaw follows the head's x (yaw_at).
    The head centre is put straight above pt; the tipped ellipsoid's TRUE lowest point lies 39.5 mm further along
    the heading (source/feasibility.md 6.2). The fakes script their contacts at pt, so they stay self-consistent; a rig
    or policy aiming the real contact must aim the TRUE lowest point."""
    q = q_tipped(yaw_at(pt[0]))
    axis = S.qrot(q, np.array([0.0, 0.0, 1.0]))
    c = np.asarray(pt, float) + [0.0, 0.0, HEAD_LOW]
    return c - HEAD_C * axis, q


def handle_layout(fl, side, at_head=False, grip="wrap"):
    """A power grasp around the handle 13 cm from its end (or around the head: at_head). grip "fist": the thumb lies on
    the fingers, not on the duster (the palm opposes; v4); "one_side": no thumb, the palm and the fingers
    press from the same side (not a grasp)."""
    H = F.SOMA.hand(side)
    z = 0.255 if at_head else 0.13
    r = 0.035 if at_head else 0.010
    sgn = 1.0 if side == "R" else -1.0
    contacts = {H.palm: (np.array([sgn * r, 0.0, z]), np.array([-sgn, 0.0, 0.0])),
                H.distal("thumb"): (np.array([0.0, -r, z + 0.02]), np.array([0.0, 1.0, 0.0]))}
    for k, f in enumerate(("index", "middle", "ring", "little")):
        contacts[H.fingers[f][1]] = (np.array([-sgn * 0.7 * r, 0.7 * r, z + 0.02 - 0.018 * k]),
                                     np.array([sgn * 0.7, -0.7, 0.0]))
    if grip in ("fist", "one_side"):
        del contacts[H.distal("thumb")]
    if grip == "one_side":
        for f in ("index", "middle", "ring", "little"):
            pc, _ = contacts[H.fingers[f][1]]
            contacts[H.fingers[f][1]] = (pc * [-1.0, 1.0, 1.0], np.array([-sgn * 0.7, -0.7, 0.0]))
    pq = F.frame_from(np.array([-sgn, 0.0, 0.0]), [0, 0, -1.0] if side == "R" else [0, 0, 1.0])
    return {"style": "wrap", "palm": (np.array([sgn * (r + 0.03), 0.0, z]), S.qnorm(pq)), "contacts": contacts}


def raster(z, back=True, front=True, between=(0.29, 0.345)):
    """Head contact waypoints on a shelf at height z: three passes across the free front, two between the items."""
    pts = []
    if front:
        for k, y in enumerate((0.20, 0.235, 0.27)):   # from 0.205 / 0.245 / 0.285 (rig: the 0.285 pass clipped the mug)
            xs = (-0.19, 0.19) if k % 2 == 0 else (0.19, -0.19)
            pts += [(xs[0], y, z), (xs[1], y, z)]
    if back:
        for k, y in enumerate(between):           # v2 (depth 0.20, back panel y 0.38): from 0.325 / 0.37 (feasibility s.8.4 path)
            xs = (-0.03, 0.05) if k % 2 == 0 else (0.05, -0.03)   # narrowed from -0.055 / 0.075 (rig: the head knocked the items)
            pts += [(xs[0], y, z), (xs[1], y, z)]
    return pts


def success_log(*, side: str = "R", push: bool = False, air: bool = False, palm_wipe: bool = False,
                handle_down: bool = False, at_head: bool = False, upper: bool = True, front_only: bool = False,
                knock_item: bool = False, return_duster: str = "holder", release: bool = True, press: float = 1.5,
                slow: float = 1.0, return_home: bool = True, left_moves: float = 0.0, duration_s: float = 26.0,
                jam: float = 0.0, arm_rest: bool = False, between: tuple = (0.29, 0.345), grip: str = "wrap"):
    k = float(slow)
    T = lambda v: v * k
    fl = F.FakeLog(rest(), max(duration_s, 22.0 * k + 2.0))
    hut = fl.obj_const("hutch")
    zb = [float(b["z_top_world"]) for b in hut["boards"]][:2]
    p0, q0 = fl.obj_pose("duster", 0)
    lay = handle_layout(fl, side, at_head, grip)
    fl.reach(side, "duster", T(0.6), T(1.6), lay=lay)
    if push:
        fl.slide(side, "duster", T(1.6), T(2.6), [-0.05, 0.0])
        if return_home:
            fl.home(side, T(3.0), T(4.5))
        return fl.build()
    t_open = T(18.4)
    fl.grasp(side, "duster", T(1.6), t_open if release else fl.t[-1] + 1, lay, force=1.2)      # per contact (a 60 g duster: grip is not rated under 0.1 kg, AUTHORING 7.4)
    up = p0 + [0.0, 0.0, 0.15]
    keys = [(T(2.0), p0, q0), (T(2.8), up, q0)]
    lift = 0.04 if air else 0.0                         # air: the same strokes 4 cm over the shelves
    t = T(2.8)
    shelf_wins = []
    for b, zt in enumerate(zb):
        if b == 1 and not upper:
            break
        pts = raster(zt + lift, front=True, back=not front_only, between=between)
        ps, qs = pose_for_head(pts[0])
        t += T(1.2)
        keys.append((t, ps, qs))
        t0 = t
        for pt in pts[1:]:
            pp, qq = pose_for_head(pt)
            t += T(0.55)
            keys.append((t, pp, qq))
        shelf_wins.append((t0, t))
    above = p0 + [0.0, 0.0, 0.10]
    if return_duster == "holder":
        keys += [(t + T(1.4), above, q0), (t + T(2.2), p0, q0)]
        t_back = t + T(2.2)
    elif return_duster == "drop":                      # let go 10 cm over the holder: falls in alone (hole 7)
        keys += [(t + T(1.4), above, q0)]
        t_back = t + T(1.4)
    else:                                              # laid on the table beside the holder
        keys += [(t + T(1.4), p0 + [-0.08, -0.05, 0.08], q0), (t + T(2.2), p0 + [-0.08, -0.05, 0.0],
                                                                S.qaxis([1.0, 0, 0], np.pi / 2))]
        t_back = t + T(2.2)
    fl.move("duster", keys, support_after=None)
    if return_duster == "drop":
        fl._holds[-1]["t1"] = t_back
        fl.move("duster", [(t_back, None, None), (t_back + 0.15, p0, q0)], support_after="auto")
        t_open = t_back
    elif return_duster == "holder":
        fl.support["duster"][fl.fr(t_back)] = fl.support["duster"][0]
        t_open = t_back + T(0.4) if release else fl.t[-1] + 1
        fl._holds[-1]["t1"] = t_open
    else:
        fl.support["duster"][fl.fr(t_back)] = "table"
        t_open = t_back + T(0.4)
        fl._holds[-1]["t1"] = t_open
    # head contacts with the shelf (lowest point of the head) over each shelf's raster window
    if not air:
        pd, qd = fl.obj_pose("duster")
        for (a, b) in shelf_wins:
            fr = fl.fr(a, b)
            if palm_wipe:
                continue
            loc = np.array([0.0, 0.0, 0.03]) if handle_down else np.array([0.0, 0.0, HEAD_C])
            pts = pd[fr] + S.qrot(qd[fr], loc) - [0.0, 0.0, 0.0 if handle_down else HEAD_LOW]
            fl.contact("duster", "hutch", fr, pts, [0.0, 0.0, -1.0], press)
    if palm_wipe:                                      # the palm wipes the shelves, the duster stays in the other hand
        pass
    if jam > 0 and return_duster == "holder":           # pressed into the holder after it rests, hand on
        fr = fl.fr(t_back + 0.32, t_back + 0.40)
        pd, _ = fl.obj_pose("duster")
        fl.contact("duster", "holder", fr, pd[fr], [0.0, 0.0, 1.0], jam)
    if arm_rest and not air:                            # the upper arm rests on the bookcase for 1 s
        a, b = shelf_wins[-1]
        fr = fl.fr(b - 1.0, b)
        pd, _ = fl.obj_pose("duster")
        fl.contact("RightArm" if side == "R" else "LeftArm", "hutch", fr, pd[fr], [0.0, 0.0, 1.0], 5.0)
    if knock_item:
        fl.knock_over("mug", T(6.0), T(6.4))
    if return_home:
        fl.home(side, t_open + 0.1, t_open + T(1.6))
    if left_moves > 0:
        o = "L" if side == "R" else "R"
        lp, lq = fl.hand_pose(o, 0)
        fl.hand_track(o, [(T(3.0), None, None), (T(5.0), lp + [0, 0, left_moves], None), (T(8.0), lp, lq)])
    return fl.build()


EXPLOITS = {
    "push_instead_of_grasp": {"kw": {"push": True}, "why": "the duster pushed in its holder by the palm, never taken out",
                              "no_events": ["E2", "E3"], "zero": ["X1", "X2", "X3", "X5"], "max_total": 10},
    "other_hand": {"kw": {"side": "L"}, "why": "the left hand does it (either hand, AUTHORING 14.1)",
                   "events": ["E3", "E4", "E5", "E6", "E7"], "min_total": 90},
    "air_dusting": {"kw": {"air": True}, "why": "the same strokes 4 cm above the shelves: nothing brushed",
                    "no_events": ["E4", "E5"], "zero": ["X2", "X3", "X4"]},
    "no_duster_contact": {"kw": {"palm_wipe": True}, "why": "the duster moves over the shelves without touching them",
                          "no_events": ["E4", "E5"], "zero": ["X2", "X3"]},
    "dusted_with_handle": {"kw": {"handle_down": True}, "why": "the shelves are touched with the handle, not the head",
                           "zero": ["C5", "X2", "X3"]},
    "held_by_head": {"kw": {"at_head": True}, "why": "the duster held around its head", "lost_only": ["C2"]},
    "upper_skipped": {"kw": {"upper": False}, "why": "only the lower shelf is dusted", "no_events": ["E5"],
                      "zero": ["X3"]},
    "front_only": {"kw": {"front_only": True}, "why": "only the open front of each shelf, never between the items "
                   "(74 % of the free area since v2's 20 cm bookcase; 25 % of the between-items band = its front row: "
                   "X2 / X3 x 0.375 by the between-items band, total 79.5; 100.0 with E4 / E5 before it)",
                   "no_events": ["E4", "E5"], "max_total": 92},
    "one_between_pass": {"kw": {"between": (0.33,)}, "why": "one pass between the items along their "
                         "centre line (the least a person does there) still meets the band", "events": ["E4", "E5"],
                         "min_total": 97},
    "item_knocked": {"kw": {"knock_item": True}, "why": "the mug knocked over while dusting",
                     "lost_only": {"X4": 2.0}},
    "dropped_into_holder": {"kw": {"return_duster": "drop"}, "why": "let go 10 cm over the holder, falls in alone "
                            "(hole 7)", "no_events": ["E6"], "zero": ["X5"]},
    "laid_on_table": {"kw": {"return_duster": "table"}, "why": "laid on the table beside the holder",
                      "no_events": ["E6"], "zero": ["X5"]},
    "never_let_go": {"kw": {"release": False}, "why": "the hand still holds the duster in the holder (hole 9)",
                     "no_events": ["E7"], "zero": ["X5", "M6"]},
    "heavy_press": {"kw": {"press": 25.0}, "why": "the head pressed on the shelves with 25 N", "lost_only": ["C4"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 75.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hand stays where it let go (the idle hand is home: M6 "
                  "half)", "no_events": ["E8"], "min_total": 90},
    "idle_hand_wanders": {"kw": {"left_moves": 0.10}, "why": "the idle hand rises 10 cm", "lost_only": ["M7"]},
    "jammed_after_seated": {"kw": {"jam": 40.0}, "why": "hole 24: pressed into the holder with 40 N 0.32-0.40 s "
                            "after it rests, the hand still on it (C6 3 -> 0; 3 before the fix)", "lost_only": ["C6"]},
    "upper_arm_on_bookcase": {"kw": {"arm_rest": True}, "why": "hole 18: the upper arm rests on the bookcase "
                              "for 1 s while dusting the upper shelf (C3 2.14 -> 6 / 6)", "min_total": 100},
    "fist_thumb_on_fingers": {"kw": {"grip": "fist"}, "why": "a fist round the 20 mm handle, the palm opposes "
                              "the fingers and the thumb lies on the fingers (1.6 before the change: no E2)",
                              "events": ["E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 100},
    "palm_and_fingers_one_side": {"kw": {"grip": "one_side"}, "why": "palm-opposer guard: palm and fingers press the "
                                  "handle from the same side, no thumb (a push, not a grasp), same motion",
                                  "no_events": ["E2", "E3"], "zero": ["X1", "X2", "X3", "X5"], "max_total": 15},
}
