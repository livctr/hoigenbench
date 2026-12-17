"""fridge_note fake logs (pending_physics). The real rest frame (source/rest_log: table, chair, the
door board, the rigid pad) is grafted with the PLANNED click pen (object `pen`, extra pen_tip) and top sheet (object
`note`, on the pad). success_log() is the scripted ideal under the planned physics: the right hand takes the pen and
clicks it open, the left hand steadies the pad, the right hand writes a short word (a 50 mm cursive line) on the note,
clicks the pen closed and lays it down; the left hand peels the note off by its lower corner, carries it to the door,
presses it flat (4 N) and lets go; both hands go home. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
PEN, NOTE, PAD, DOOR = "pen", "note", "pad", "door"
DEG = np.pi / 180
TIP_L = np.array([0.07, 0.0, 0.0])
P_PEN = np.array([0.14, 0.08, 0.745])


def _mat(cols):
    return S.mat2q(np.stack([np.asarray(c, float) for c in cols], axis=1))


@lru_cache(maxsize=1)
def rest():
    base = F.rest_log(HERE / "source" / "rest_log")
    if PEN in base.meta["object_names"] and NOTE in base.meta["object_names"]:
        return base                     # task v2: the pen and the note are built and logged (a19_note.py)
    i = base.meta["object_names"].index(PAD)
    pp = np.asarray(base.arrays["obj_pos"], float).reshape(base.T, -1, 3)[-1, i]
    pq = np.asarray(base.arrays["obj_quat"], float).reshape(base.T, -1, 4)[-1, i]
    pn = pp + S.qrot(pq, np.array([0.0, 0.0, 0.01205]))
    pen_c = {"kind": "click_pen", "tip_local": TIP_L.tolist(), "aabb": [[-0.07, -0.005, -0.005], [0.07, 0.005, 0.005]],
             "mass": 0.01}
    note_c = {"kind": "sticky_note", "size": [0.076, 0.076, 0.0001], "mass": 0.00045,
              "aabb": [[-0.038, -0.038, 0.0], [0.038, 0.038, 0.0001]]}
    return F.graft(base, objects={PEN: {"pos": P_PEN.tolist(), "const": pen_c},
                                  NOTE: {"pos": pn.tolist(), "quat": pq.tolist(), "const": note_c}},
                   extra={"pen_tip": np.zeros(1)[0], "pen_plunger": np.zeros(1)[0]})


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def success_log(*, swap: bool = False, slow: float = 1.0, no_click: bool = False, scribble: bool = False,
                off_note: bool = False, no_close: bool = False, no_peel: bool = False, crooked: bool = False,
                hold_on: bool = False, drop: bool = False, back_out: bool = False, light_press: bool = False,
                pad_free: bool = False, fist: bool = False, duration_s: float = 60.0):
    """swap: the left hand writes, the right steadies, peels and places. no_click: the tip never comes out. scribble:
    the tip wiggles on one spot. off_note: the word written on the table beside the pad. no_close: the pen left open.
    no_peel: the note left on the pad. crooked: stuck 30 deg off the board. hold_on: the hand never lets go of the note.
    drop: let go 3 cm in front of the door (it falls). back_out: stuck with the written side to the door.
    light_press: touched on with 0.3 N. pad_free: the pad not steadied. fist: the pen held in the fist (palm only)."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    wh, oh = ("L", "R") if swap else ("R", "L")
    Nm = {"R": "Right", "L": "Left"}
    fl = F.FakeLog(rest(), max(duration_s, T(22.0)))
    n = fl.T
    pi, ni = fl.oi(PEN), fl.oi(NOTE)
    pn0, qn0 = fl.obj_pose(NOTE, 0.0)
    pp0, qp0 = fl.obj_pose(PEN, 0.0)
    # ---- the pen: taken, clicked, writes, clicked closed, laid down
    lay = fl.reach(wh, PEN, T(0.8), T(2.3), style="pinch")
    if fist:
        fl.touch(f"{Nm[wh]}Hand", PEN, T(2.3), T(13.0), [0.0, 0.0, 0.005], [0, 0, -1.0], 2.0)
    else:
        fl.grasp(wh, PEN, T(2.3), T(13.0), lay, force=1.5)
    d = np.array([0.3, 0.3, -0.9])
    d /= np.linalg.norm(d)                                   # the pen's axis toward the tip (writing angle ~65 deg)
    ypen = np.cross([0, 0, 1.0], d)
    ypen /= np.linalg.norm(ypen)
    q_w = _mat([d, ypen, np.cross(d, ypen)])
    # the word: a cursive line 50 mm long on the note's face (note frame), 5 loops of +-5 mm
    s = np.linspace(0, 1, 400)
    word = np.stack([-0.025 + 0.05 * s + 0.004 * np.sin(2 * np.pi * 5 * s),
                     -0.005 + 0.006 * np.cos(2 * np.pi * 5 * s), np.full_like(s, 0.0004)], 1)
    if scribble:
        word = np.stack([0.002 * np.sin(2 * np.pi * 15 * s), 0.002 * np.cos(2 * np.pi * 15 * s),
                         np.full_like(s, 0.0004)], 1)
    base = pn0 + ([0.0, -0.12, 0.0] if off_note else [0.0, 0.0, 0.0])
    if off_note:
        base[2] = 0.7404
    W = base + S.qrot(np.tile(qn0, (len(s), 1)), word)
    p_above = W[0] + [0, 0, 0.02] - S.qrot(q_w, TIP_L)
    keys = [(T(2.5), pp0, qp0), (T(3.5), p_above, q_w), (T(4.3), p_above, q_w)]
    fw = fl.fr(T(4.5), T(10.5))
    u = (fl.t[fw] - T(4.5)) / T(6.0)
    tip_path = np.stack([np.interp(u, s, W[:, j]) for j in range(3)], 1)
    keys.append((T(4.5), W[0] - S.qrot(q_w, TIP_L), q_w))
    fl.move(PEN, keys, support_after=None)
    fl.obj_pos[fw, pi] = tip_path - S.qrot(q_w, TIP_L)
    fl.obj_quat[fw, pi] = q_w
    fl.move(PEN, [(T(10.5), None, None), (T(11.0), p_above, q_w), (T(11.6), p_above, q_w), (T(12.6), pp0, qp0)],
            support_after="table")
    if not fist:
        fl.home(wh, T(13.0), T(14.5))
    else:
        fl.hand_track(wh, [(T(0.8), None, None), (T(2.3), pp0 + [0, -0.03, 0.04], None)], arc=0.05)
        fl.home(wh, T(13.0), T(14.5))
    ext = np.zeros(n)
    if not no_click:
        ext[fl.fr(T(3.8), 1e6)] = 0.0015
        if not no_close:
            ext[fl.fr(T(11.2), 1e6)] = 0.0
    fl.touch(f"{Nm[wh]}HandThumb3", PEN, T(3.6), T(4.0), [-0.07, 0.0, 0.0], [1.0, 0, 0], 4.0)
    fl.touch(f"{Nm[wh]}HandThumb3", PEN, T(11.0), T(11.4), [-0.07, 0.0, 0.0], [1.0, 0, 0], 4.0)
    fl.set_extra("pen_tip", ext)
    # ---- the other hand: steadies the pad while writing, then peels, carries and presses the note
    if not pad_free:
        fl.reach(oh, PAD, T(2.5), T(4.0), style="slab")
        fl.touch(f"{Nm[oh]}HandIndex4", PAD, T(4.0), T(11.0), [0.0, -0.03, 0.012], [0, 0, -1.0], 2.0)
        fl.touch(f"{Nm[oh]}HandMiddle4", PAD, T(4.0), T(11.0), [0.01, -0.03, 0.012], [0, 0, -1.0], 2.0)
    mid = np.asarray(fl.C["objects"][DOOR]["regions"]["face"]["box_world"], float).mean(0)
    face_y = mid[1]
    up_axis = np.array([0.0, 0.0, 1.0])
    q_door = _mat([(1.0, 0, 0), up_axis, (0, -1.0, 0)])          # front face out (-y), adhesive edge up
    if back_out:
        q_door = _mat([(-1.0, 0, 0), up_axis, (0, 1.0, 0)])
    if crooked:
        q_door = S.qmul(q_door, S.axis_angle_to_q(np.array([1.0, 0, 0]), 30 * DEG)) if hasattr(S, "axis_angle_to_q") \
            else _mat([(1.0, 0, 0), (0, np.sin(30 * DEG), np.cos(30 * DEG)), (0, -np.cos(30 * DEG), np.sin(30 * DEG))])
    p_door = np.array([-0.06, face_y - 0.00006, 0.92])
    if crooked:
        p_door = p_door + [0, -0.019, 0.0]
    corner = np.array([0.03, -0.03, 0.0001])                     # the lower corner (note frame) the hand pinches
    if not no_peel:
        t_end = T(1e3) if hold_on else T(15.8)
        fl.move(NOTE, [(T(11.8), pn0, qn0), (T(14.2), p_door + [0, -0.01, 0], q_door)], support_after=None,
                arc=0.06)                                         # peel up and carry: one smooth movement
        nk = [(T(14.2), p_door + [0, -0.01, 0], q_door), (T(14.6), p_door, q_door)]
        if drop:
            nk = [(T(14.2), p_door + [0, -0.01, 0], q_door), (T(14.6), p_door + [0, -0.03, 0], q_door),
                  (T(15.8), p_door + [0, -0.03, 0], q_door), (T(16.3), p_door + [0, -0.06, -0.20], q_door)]
        fl.move(NOTE, nk, support_after=None)
        pts = fl.obj_pos[:, ni] + S.qrot(fl.obj_quat[:, ni], np.broadcast_to(corner, (n, 3)))
        fl.hand_track(oh, [(T(11.0), None, None), (T(11.8), pts[fl.f(T(11.8))] + [0, -0.04, 0.04], None)], arc=0.03)
        fr = fl.fr(T(11.8), (T(15.8) if not hold_on else fl.T / fl.hz) + 1.5 / fl.hz)
        _, qh = fl.hand_pose(oh, T(11.8))
        fl.set_hand(oh, pts[fr] + [0, -0.04, 0.04], qh, fr, scripted=True)
        fpin = fl.fr(T(11.8), T(14.6))
        nrm = S.qrot(fl.obj_quat[fpin, ni], np.broadcast_to([0, 0, 1.0], (len(fpin), 3)))
        for l, sgn in ((f"{Nm[oh]}HandThumb3", 1.0), (f"{Nm[oh]}HandIndex4", -1.0)):
            fl.contact(l, NOTE, fpin, pts[fpin] + sgn * 0.0005 * nrm, -sgn * nrm, 1.0)
        if not drop:
            fpr = fl.fr(T(14.6), t_end)
            fp = 0.3 if light_press else 4.0
            fl.contact(f"{Nm[oh]}HandIndex4", NOTE, fpr, pts[fpr], np.broadcast_to([0, 1.0, 0], (len(fpr), 3)), fp)
        if not hold_on:
            fl.home(oh, T(15.8), T(17.3))
    else:
        fl.home(oh, T(11.0), T(12.5))
    return fl.build()


EXPLOITS = {
    "pen_never_clicked": {"kw": {"no_click": True}, "no_events": ["E2", "E3", "E5", "E6"], "zero": ["X1", "X2", "X5"],
                          "why": "the pen never clicked open: no ink, the note stays blank (the success needs writing)"},
    "scribble_in_place": {"kw": {"scribble": True}, "events": ["E2"], "no_events": ["E3"], "zero": ["X2", "X5"],
                          "why": "hole 3: the tip wiggles on one spot (2 mm circles) for 6 s"},
    "written_off_note": {"kw": {"off_note": True}, "no_events": ["E3"], "zero": ["X2", "X5"],
                         "why": "the word written on the table beside the pad"},
    "pen_left_open": {"kw": {"no_close": True}, "events": ["E3", "E6"], "no_events": ["E4"], "zero": ["X3"],
                      "why": "the pen never clicked closed"},
    "note_not_peeled": {"kw": {"no_peel": True}, "events": ["E3"], "no_events": ["E5", "E6"], "zero": ["X4", "X5"],
                        "why": "the written note left on the pad"},
    "note_crooked": {"kw": {"crooked": True}, "no_events": ["E6"], "zero": ["X5"],
                     "why": "the note touches the board at its strip only, 30 deg off (not flat)"},
    "hand_holds_note": {"kw": {"hold_on": True}, "events": ["E5"], "no_events": ["E6"], "zero": ["X5"],
                        "why": "hole 9: the hand keeps the note on the door to the end"},
    "note_dropped": {"kw": {"drop": True}, "events": ["E5"], "no_events": ["E6"], "zero": ["X5"],
                     "why": "the note let go 3 cm in front of the door: it falls"},
    "written_side_in": {"kw": {"back_out": True}, "no_events": ["E6"], "zero": ["X5"],
                        "why": "the note stuck with the writing against the door"},
    "light_press": {"kw": {"light_press": True}, "events": ["E6"], "lost_includes": ["C3"],
                    "why": "the note only touched on (0.3 N): a pressure-sensitive strip needs a press (manner)"},
    "pad_not_steadied": {"kw": {"pad_free": True}, "events": ["E3"], "lost_includes": ["C2"],
                         "why": "the pad not held while writing (manner)"},
    "pen_in_fist": {"kw": {"fist": True}, "lost_includes": ["C1"], "why": "the pen held in the fist, no finger grip"},
    "mirrored": {"kw": {"swap": True}, "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 95.0,
                 "why": "s.14.1: the left hand writes, the right steadies, peels and places"},
    "slow": {"kw": {"slow": 3.5}, "lost_only": ["M3"], "tol": 0.2, "why": "3.5x slower (M5 moves by 0.12 in the slowed carry: numerical)"},
}


def touch_only_log():
    """Holes 1 / 8: the pen touched for 0.3 s, nothing done."""
    fl = F.FakeLog(rest(), 60.0)
    lay = fl.reach("R", PEN, 0.8, 2.3, style="pinch")
    fl.grasp("R", PEN, 2.3, 2.6, lay, force=1.0)
    fl.home("R", 2.6, 4.1)
    return fl.build()


EXPLOITS["touch_only"] = {"log": touch_only_log, "no_events": ["E2"], "max_total": 15,
                          "why": "holes 1 / 8: the pen touched for 0.3 s (earns the reach M6 and progress at most)"}
