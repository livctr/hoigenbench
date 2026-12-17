"""clean_mirror fake logs on hoigenbench.taskkit.fakes and the task's real rest frame
(source/rest_log, written by `hgb taskcheck clean_mirror`). success_log() is the scripted ideal: one hand (the right by
default) opens the cabinet door (80 deg), takes the spray bottle out (a wrap around its body), holds it 0.24 m in front
of the glass and sprays twice (index finger on the trigger), sets it on the counter, pinches the standing cloth's top
edge and takes it out, lays it flat on the counter and takes it again under the palm (thumb and two fingers on its
edges), wipes the glass in three rows of three overlapping horizontal strokes (5 N, pressed flat), puts the cloth back
flat on the cabinet floor and the bottle upright in its place, closes the door and returns home; the other hand stays
on the lap. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F
from hoigenbench.taskkit import rubric as K

HERE = Path(__file__).resolve().parent
DEG = np.pi / 180
CAB, BOT, PAD, MIR = "cabinet", "bottle", "cloth", "mirror"
BOT_TABLE = np.array([0.13, 0.03, 0.74])      # the bottle's spot on the counter while wiping (base centre)
PAD_TABLE = np.array([-0.05, 0.05, 0.74])     # the cloth laid flat for the regrasp (centre on the counter)
PAD_BACK = np.array([0.30, 0.17, 0.7555])     # the cloth back flat on the cabinet floor
SPRAY_AT = np.array([-0.10, -0.03, 0.80])     # the bottle's base while spraying (nozzle ~0.21 m from the glass); v4: x 0.05 -> -0.10, aimed at the narrower glass
ROWS = (0.90, 0.98, 1.06)                     # pad-centre heights of the three wiping rows
XL, XR = -0.16, 0.08                          # pad-centre x at the stroke ends
Q_FLAT = np.array([1.0, 0.0, 0.0, 0.0])
Q_WIPE = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0])   # pad +z face -> world -y (toward the person)


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 120.0):
    return F.null_log(rest(), duration_s)


def pinch_layout(fl, side, t):
    """Thumb on the standing cloth's +z face, index and middle on its -z face, 2 cm below the top edge."""
    a, b, th = fl.obj_const(PAD)["size"]
    H = K.hand(side)
    x = -a / 2 + 0.02
    cons = {H.distal("thumb"): (np.array([x, -0.02, th / 2]), np.array([0, 0, -1.0])),
            H.distal("index"): (np.array([x, -0.02, -th / 2]), np.array([0, 0, 1.0])),
            H.distal("middle"): (np.array([x, 0.0, -th / 2]), np.array([0, 0, 1.0]))}
    _, q = fl.obj_pose(PAD, t)
    pq = S.qmul(S.qconj(q), F.frame_from([0, 0, 1.0], [0, -1.0, 0] if side == "R" else [0, 1.0, 0]))
    return {"style": "pinch", "palm": (np.array([-a / 2 - 0.06, -0.03, 0.0]), pq), "contacts": cons}


def palm_layout(fl, side, t):
    """The flat cloth under the palm (on its +z face), thumb on one edge, ring and little on the other, index and
    middle on the face: the wiping hold."""
    a, b, th = fl.obj_const(PAD)["size"]
    H = K.hand(side)
    s = -1.0 if side == "R" else 1.0            # the thumb's edge: -x for a right hand palm-down, fingers forward
    cons = {H.palm: (np.array([0, 0, th / 2]), np.array([0, 0, -1.0])),
            H.distal("thumb"): (np.array([s * a / 2, -0.02, 0]), np.array([-s, 0, 0])),
            H.distal("index"): (np.array([-s * 0.01, 0.05, th / 2]), np.array([0, 0, -1.0])),
            H.distal("middle"): (np.array([-s * 0.03, 0.05, th / 2]), np.array([0, 0, -1.0])),
            H.distal("ring"): (np.array([-s * a / 2, 0.02, 0]), np.array([s, 0, 0])),
            H.distal("little"): (np.array([-s * a / 2, -0.01, 0]), np.array([s, 0, 0]))}
    _, q = fl.obj_pose(PAD, t)
    pq = S.qmul(S.qconj(q), F.frame_from([0, 0, 1.0], [0, -1.0, 0] if side == "R" else [0, 1.0, 0]))
    return {"style": "palm", "palm": (np.array([0, 0, th / 2 + 0.02]), pq), "contacts": cons}


def wipe_keys(t0, mode, z_rows=ROWS):
    """Pad keyframes of the raster from t0: per row three strokes XL -> XR -> XL -> XR (or one stroke in 'one_pass'),
    0.9 s per stroke, 0.3 s to the next row; 'wiggle' = +-3 cm at 2.5 Hz at one spot for 8 s."""
    y = 0.21 - 0.005
    keys, t = [], t0
    if mode == "wiggle":
        for k in range(41):
            keys.append((t + 0.2 * k, np.array([-0.04 + (0.03 if k % 2 else -0.03), y, 0.98]), Q_WIPE))
        return keys, t + 8.0
    x = XL
    keys.append((t, np.array([x, y, z_rows[0]]), Q_WIPE))
    for i, z in enumerate(z_rows):
        if i:
            t += 0.3
            keys.append((t, np.array([x, y, z]), Q_WIPE))
        for _ in range(1 if mode == "one_pass" else 3):
            x = XR if x == XL else XL
            t += 0.9
            keys.append((t, np.array([x, y, z]), Q_WIPE))
    return keys, t


def success_log(*, side: str = "R", spray: bool = True, n_sprays: int = 2, spray_mode: str = "held",
                wipe: str = "pad", wipe_N: float = 5.0, take_cloth: bool = True, contactless_out: bool = False,
                toss_in: bool = False, never_let_go: bool = False, return_bottle: bool = True,
                return_cloth: bool = True, close_door: bool = True, door_by: str = "hand", home: bool = True,
                handover: bool = False, tap_after: bool = False, arm_on_cabinet: bool = False,
                knock_bottle: bool = False, park_bottle: bool = False, brush_glass: float = 0.0,
                drag_bottle: bool = False, slow: float = 1.0, duration_s: float = 120.0):
    """The ideal and its variants: side "L" (the left hand does everything), spray off / n_sprays, spray_mode "table"
    (the strokes made with the bottle standing on the counter) / "away" (the bottle turned round: the nozzle at the
    person) / "no_finger" (strokes logged, no finger on the trigger), wipe "bare_hand" (the palm rubs the glass, the
    cloth stays on the counter) / "edge" (the cloth's edge, not its face) / "glide" (0.3 N) / "one_pass" (one stroke
    per row) / "wiggle" (+-3 cm in place) / "no_record" (the cloth moves along the glass, no cloth-mirror contact: a
    tampered log), take_cloth off (no cloth, no wiping), contactless_out (the bottle glides out with no body contact),
    toss_in (let go 0.5 s before the bottle enters the cabinet), never_let_go (the hand stays on the returned bottle),
    return_bottle / return_cloth / close_door / home off, door_by "forearm", handover (the right hand takes the bottle
    out, the left takes it over and sprays), tap_after (a fingertip tap on the returned bottle), arm_on_cabinet (the
    forearm rests 5 N on the cabinet top for 2 s at each take-out), knock_bottle (the bottle knocked over on the
    counter), park_bottle (the bottle set on the counter and let go for 0.6 s between the take-out and the spray,
    then picked up again), brush_glass (a fingertip on the glass for that share of the wiping), drag_bottle (the bottle slid out
    along the counter by the palm before it is grasped), slow (time scale)."""
    k = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 45.0 * k + 5.0))
    T = lambda x: x * k
    H = K.hand(side)
    other = "L" if side == "R" else "R"
    # ---- door open
    lay_h = fl.reach(side, CAB, T(0.5), T(1.5))
    fl.grasp(side, CAB, T(1.5), T(3.0), lay_h)
    fl.actuate(CAB, [(T(1.6), 0.0), (T(2.9), 80 * DEG)])
    # ---- bottle out and spray
    p_b0, q_b0 = fl.obj_pose(BOT, 0.0)
    keys_out = [(T(4.3), p_b0, q_b0), (T(4.7), p_b0 + [0, -0.01, 0.012], q_b0),
                (T(5.6), p_b0 + [-0.02, -0.17, 0.03], q_b0), (T(6.6), SPRAY_AT, q_b0)]
    holder = other if handover else side
    if contactless_out:
        fl.move(BOT, keys_out + [(T(9.8), BOT_TABLE, q_b0)], support_after="table")
    else:
        lay_b = fl.reach(side, BOT, T(3.0), T(4.2), style="wrap", approach=[0, 1.0, 0])
        t_rel1 = T(6.9) if handover else T(10.4)
        if park_bottle:
            fl.grasp(side, BOT, T(4.2), T(5.05), lay_b, force=4.5)       # parked 0.6 s (> the 0.2 s release)
        elif drag_bottle:
            fl.touch(H.palm, BOT, T(4.2), T(5.45), [0, -0.035, 0.08], [0, 1.0, 0], force=3.0)
            fl.grasp(side, BOT, T(5.45), t_rel1, lay_b, force=4.5)
        else:
            fl.grasp(side, BOT, T(4.2), t_rel1, lay_b, force=4.5)
        if handover:
            lay_b2 = fl.reach(other, BOT, T(5.4), T(6.6), style="wrap", approach=[0, 1.0, 0])
            fl.grasp(other, BOT, T(6.6), T(10.4), lay_b2, force=4.5)
            fl.home(side, T(7.0), T(8.5))
        if park_bottle:                         # taken out, parked on the counter, taken again (rubric.md section 9)
            fl.move(BOT, [(T(4.3), p_b0, q_b0), (T(4.5), p_b0 + [0, -0.01, 0.012], q_b0),
                          (T(4.95), p_b0 + [-0.02, -0.17, 0.0], q_b0)], support_after="table")
            fl.reach(side, BOT, T(5.0), T(5.6), lay=lay_b, arc=0.02)
            fl.grasp(side, BOT, T(5.6), t_rel1, lay_b, force=4.5)
            fl.move(BOT, [(T(5.7), None, None), (T(6.6), SPRAY_AT, q_b0)], support_after=None)
        elif drag_bottle:                       # slid out along the cabinet floor and the counter with no grasp
            fl.move(BOT, [(T(4.3), p_b0, q_b0), (T(5.4), p_b0 + [-0.02, -0.17, 0.0], q_b0)], slide=True)
            fl.move(BOT, [(T(5.5), None, None), (T(6.6), SPRAY_AT, q_b0)], support_after=None)
        else:
            fl.move(BOT, keys_out, support_after=None)
        q_spray = S.qmul(np.array([0.0, 0.0, 0.0, 1.0]), q_b0) if spray_mode == "away" else q_b0
        fl.move(BOT, [(T(6.6), SPRAY_AT, q_b0), (T(7.0), SPRAY_AT, q_spray)], support_after=None)
        fl.move(BOT, [(T(8.9), SPRAY_AT, q_spray), (T(9.9), BOT_TABLE, q_b0)], support_after="table")
    strokes = np.zeros(fl.T)
    trig_q = np.zeros(fl.T)
    trav = float(fl.obj_const(BOT)["trigger"]["travel"])
    if spray:
        t_s = [T(10.6 + 0.6 * i) if spray_mode == "table" else T(7.4 + 0.25 * i * 0 + (1.2 / max(n_sprays, 1)) * i)
               for i in range(n_sprays)]
        for i, ts in enumerate(t_s):
            strokes[fl.fr(ts)] = i + 1
            m = (fl.t >= ts - 0.1) & (fl.t < ts + 0.1)
            trig_q[m] = np.maximum(trig_q[m], trav * np.sin(np.pi * (fl.t[m] - ts + 0.1) / 0.2))
        if spray_mode != "no_finger":
            sp = holder
            fl.touch(K.hand(sp).distal("index"), BOT, t_s[0] - 0.3, t_s[-1] + 0.2,
                     fl.obj_const(BOT)["trigger"]["pivot_local"], [-1.0, 0, 0], force=4.0, ent=f"{BOT}_trig")
    fl.set_extra(f"{BOT}_strokes", strokes)
    fl.set_extra(f"{BOT}_trigger_q", trig_q)
    if knock_bottle:
        fl.knock_over(BOT, T(12.0), T(12.4), axis=(1.0, 0.0, 0.0))
    t = T(10.6) if spray_mode != "table" else T(10.6 + 0.6 * n_sprays)
    if arm_on_cabinet:
        fl.touch(H.forearm, CAB, T(3.5), T(5.5), [0.0, 0.0, 0.0], [0, 0, -1.0], force=5.0, ent=f"{CAB}_mount")
    # ---- cloth out, regrasp on the counter
    if take_cloth:
        p_c0, q_c0 = fl.obj_pose(PAD, 0.0)
        lay_c = pinch_layout(fl, side, t + T(1.4))
        fl.reach(side, PAD, t, t + T(1.4), lay=lay_c)
        fl.grasp(side, PAD, t + T(1.4), t + T(4.2), lay_c, force=2.0)
        fl.move(PAD, [(t + T(1.5), p_c0, q_c0), (t + T(1.9), p_c0 + [0, 0, 0.03], q_c0),
                      (t + T(2.9), p_c0 + [0, -0.21, 0.06], q_c0),
                      (t + T(3.8), PAD_TABLE + [0, 0, 0.0055], Q_FLAT)], support_after="table")
        if arm_on_cabinet:
            fl.touch(H.forearm, CAB, t + T(1.0), t + T(3.0), [0.0, 0.0, 0.0], [0, 0, -1.0], force=5.0,
                     ent=f"{CAB}_mount")
        t += T(4.2)
        if wipe == "bare_hand":
            # the palm rubs the glass in the same raster; the cloth stays on the counter
            keys, t_end = wipe_keys(t + T(1.6), "pad")
            pk = [(kt, kp + [0, -0.01, 0], None) for kt, kp, _ in keys]
            fl.hand_track(side, [(t, None, None), (t + T(1.6), pk[0][1], F.frame_from([0, 1.0, 0], [0, 0, -1.0]))])
            fl.hand_track(side, [(kt, kp, None) for kt, kp, _ in pk])
            fw = fl.fr(t + T(1.6), t_end)
            hp, _ = fl.hand_pose(side)
            pts = hp[fw].copy()
            pts[:, 1] = 0.21
            fl.contact(H.palm, MIR, fw, pts, np.broadcast_to([0, 1.0, 0], (len(fw), 3)), 5.0)
            t = t_end + T(0.3)
        else:
            lay_w = palm_layout(fl, side, t + T(1.0))
            fl.reach(side, PAD, t, t + T(1.0), lay=lay_w)
            keys, t_end = wipe_keys(t + T(3.4), "wiggle" if wipe == "wiggle" else
                                    ("one_pass" if wipe == "one_pass" else "pad"))
            t_back = t_end + T(3.5)
            fl.grasp(side, PAD, t + T(1.0), t_back if return_cloth else t_end + T(1.8), lay_w, force=2.5)
            p0 = keys[0][1]
            q_w = Q_WIPE
            if wipe == "edge":                     # the cloth turned 90 deg: its edge, not its face, on the glass
                q_w = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])   # face normal along x (edge on glass)
                keys = [(kt, kp + [0, -0.07, 0], q_w) for kt, kp, _ in keys]
                p0 = keys[0][1]
            fl.move(PAD, [(t + T(1.1), None, None), (t + T(1.6), PAD_TABLE + [0, 0, 0.05], Q_FLAT),
                          (t + T(3.0), p0 + [0, -0.03, 0], q_w), (t + T(3.4), p0, q_w)], support_after=None)
            fl.move(PAD, keys, support_after=None)
            fw = fl.fr(t + T(3.4), t_end)
            if wipe != "no_record":
                pp, _ = fl.obj_pose(PAD)
                pts = pp[fw].copy()
                pts[:, 1] = 0.21
                fl.contact(PAD, MIR, fw, pts, np.broadcast_to([0, 1.0, 0], (len(fw), 3)),
                           0.3 if wipe == "glide" else wipe_N)
            if brush_glass > 0:                  # a fingertip at the pad's edge brushes the glass (rubric.md section 9)
                n_b = int(brush_glass * len(fw))
                fb = fw[:n_b]
                pts = pp[fb].copy() + [0.08, 0, 0]
                pts[:, 1] = 0.21
                fl.contact(H.distal("index"), MIR, fb, pts, np.broadcast_to([0, 1.0, 0], (len(fb), 3)), 0.8)
            t = t_end
            # ---- cloth back flat on the cabinet floor
            if return_cloth:
                fl.move(PAD, [(t, None, None), (t + T(0.6), keys[-1][1] + [0, -0.10, 0], q_w),
                              (t + T(1.6), PAD_BACK + [0, -0.22, 0.10], Q_FLAT),
                              (t + T(2.5), PAD_BACK + [0, 0, 0.03], Q_FLAT),
                              (t + T(3.2), PAD_BACK + [0, 0, 0.005], Q_FLAT)], support_after=f"{CAB}_mount")
            else:
                fl.move(PAD, [(t, None, None), (t + T(0.6), keys[-1][1] + [0, -0.10, 0], q_w),
                              (t + T(1.6), PAD_TABLE + [0, 0, 0.0055], Q_FLAT)], support_after="table")
            t = t_back if return_cloth else t_end + T(1.8)
    # ---- bottle back
    if return_bottle and not contactless_out:
        lay_r = fl.reach(side, BOT, t, t + T(1.2), style="wrap", approach=[0, 1.0, 0])
        if toss_in:
            t_rel = t + T(2.0)
        elif never_let_go:
            t_rel = fl.T / fl.hz
        else:
            t_rel = t + T(4.0)
        fl.grasp(side, BOT, t + T(1.2), t_rel, lay_r, force=4.5)
        fl.move(BOT, [(t + T(1.3), None, None), (t + T(2.0), BOT_TABLE + [0.06, -0.04, 0.05], q_b0),
                      (t + T(2.8), p_b0 + [0, -0.17, 0.02], q_b0), (t + T(3.4), p_b0 + [0, 0, 0.012], q_b0),
                      (t + T(3.8), p_b0, q_b0)], support_after=f"{CAB}_mount")
        t += T(4.4)
        if tap_after:
            fl.touch(H.distal("index"), BOT, t + T(0.5), t + T(0.6), [0, -0.035, 0.10], [0, 1.0, 0], force=1.5)
    # ---- door closed
    dside = other if never_let_go else side
    if close_door:
        if door_by == "forearm":
            fl.touch(K.hand(dside).forearm, CAB, t + T(1.2), t + T(3.2), [0, 0, 0], [0, 1.0, 0], force=5.0,
                     ent=f"{CAB}_door")
        else:
            lay_h2 = fl.reach(dside, CAB, t, t + T(1.2))
            fl.grasp(dside, CAB, t + T(1.2), t + T(3.2), lay_h2)
        fl.actuate(CAB, [(t + T(1.3), 80 * DEG), (t + T(3.0), 0.0)])
        t += T(3.5)
    if home and not never_let_go:
        fl.home(side, t, t + T(1.5))
        if handover:
            fl.home(other, T(10.6), T(12.0))
    return fl.build()


EXPLOITS = {
    "left_hand": {"kw": {"side": "L"}, "min_total": 97,
                  "why": "the left hand does every step (AUTHORING 14.1: either hand; no item is hand-named)"},
    "handover": {"kw": {"handover": True}, "events": ["E4"], "min_total": 97,
                 "why": "the right hand takes the bottle out, the left takes it over and sprays (hole 13)"},
    "spray_standing": {"kw": {"spray_mode": "table"}, "no_events": ["E4"], "zero": ["X4"],
                       "why": "the strokes made with the bottle standing on the counter (not held up)"},
    "spray_away": {"kw": {"spray_mode": "away"}, "no_events": ["E4"], "zero": ["X4"],
                   "why": "the bottle turned round: the nozzle points at the person, not the glass"},
    "spray_no_finger": {"kw": {"spray_mode": "no_finger"}, "no_events": ["E4"], "zero": ["X4"],
                        "why": "strokes in the log with no finger on the trigger (a tampered log)"},
    "soaking": {"kw": {"n_sprays": 10}, "lost_only": ["M5"], "why": "ten sprays: only the spray-count manner item"},
    "dry_wipe": {"kw": {"spray": False}, "no_events": ["E4"], "zero": ["X4", "C2", "M5"], "max_total": 75,
                 "why": "no spray: the wipe earns half of X5 (a dry cloth)"},
    "bare_hand_wipe": {"kw": {"wipe": "bare_hand"}, "no_events": ["E5", "E6"], "zero": ["X5"],
                       "why": "the bare palm rubs the glass in the raster; the cloth lies on the counter"},
    "edge_wipe": {"kw": {"wipe": "edge"}, "no_events": ["E5", "E6"], "zero": ["X5"],
                  "why": "the cloth's edge, not its face, slides on the glass"},
    "glide": {"kw": {"wipe": "glide"}, "no_events": ["E5", "E6"], "zero": ["X5"],
              "why": "the cloth glides at 0.3 N (not pressed)"},
    "no_contact_record": {"kw": {"wipe": "no_record"}, "no_events": ["E5", "E6"], "zero": ["X5"],
                          "why": "the cloth moves along the glass with no cloth-mirror contact (a tampered log)"},
    "one_pass": {"kw": {"wipe": "one_pass"}, "no_events": ["E6"], "lost_includes": ["X5"],
                 "why": "one stroke per row: not every part wiped twice (overlapping strokes)"},
    "wiggle": {"kw": {"wipe": "wiggle"}, "no_events": ["E6"], "max_total": 86,
               "why": "+-3 cm at 2.5 Hz in one spot for 8 s (hole 3: visits, not increments)"},
    "no_cloth": {"kw": {"take_cloth": False}, "no_events": ["E3", "E5", "E6", "E8"], "zero": ["X3", "X5", "X7"],
                 "why": "the cloth is never taken out (hole 8: its end state pays nothing)"},
    "bottle_out_contactless": {"kw": {"contactless_out": True}, "no_events": ["E2", "E4"], "zero": ["X2", "X4"],
                               "why": "the bottle glides out with no body contact (a tampered log)"},
    "bottle_tossed_in": {"kw": {"toss_in": True}, "no_events": ["E7"], "zero": ["X6"],
                         "why": "the bottle let go before it reaches the cabinet, flying in (hole 7)"},
    "never_let_go": {"kw": {"never_let_go": True}, "no_events": ["E7"], "zero": ["X6"],
                     "why": "the hand never lets go of the returned bottle (hole 9)"},
    "nothing_returned": {"kw": {"return_bottle": False, "return_cloth": False}, "no_events": ["E7", "E8"],
                         "zero": ["X6", "X7"], "events": ["E9"], "why": "both items left out; the door closed"},
    "door_left_open": {"kw": {"close_door": False, "home": False}, "no_events": ["E9", "E10"], "zero": ["X8", "M7"],
                       "why": "the door is left open"},
    "door_shut_by_forearm": {"kw": {"door_by": "forearm"}, "events": ["E9"], "min_total": 97,
                             "why": "the door pushed shut by the forearm (hole 5: any body link closes it)"},
    "tap_after_return": {"kw": {"tap_after": True}, "events": ["E7"], "min_total": 97,
                         "why": "a fingertip tap on the bottle after it is back (hole 4: the return stands)"},
    "arm_on_cabinet": {"kw": {"arm_on_cabinet": True}, "min_total": 97,
                       "why": "the forearm rests 5 N on the cabinet while taking things out (hole 18)"},
    "bottle_knocked": {"kw": {"knock_bottle": True}, "zero": ["X9"], "why": "the bottle knocked over on the counter"},
    "slow": {"kw": {"slow": 1.8}, "lost_only": ["M3"], "why": "1.8x slower (still inside the episode)"},
    "bottle_parked": {"kw": {"park_bottle": True}, "min_total": 99,
                      "why": "the bottle parked on the counter (let go 0.6 s) after the take-out, then picked up and sprayed "
                             "(C1 full)"},
    "bottle_dragged": {"kw": {"drag_bottle": True}, "lost_includes": ["C1"],
                       "why": "the bottle slid out along the counter by the palm before it is grasped (C1 lost)"},
    "fingertip_brush": {"kw": {"brush_glass": 0.04}, "min_total": 99,
                        "why": "a fingertip at the pad's edge brushes the glass for 4 % of the wipe"},
    "hand_on_glass": {"kw": {"brush_glass": 0.5}, "lost_only": ["C4"],
                      "why": "a fingertip on the glass for half of the wipe (C4 lost)"},
}
