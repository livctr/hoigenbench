"""chip_bag_clip fake logs (docs/AUTHORING.md section 9). The real rest frame (source/rest_log, written by `hgb taskcheck
chip_bag_clip --write-rest` from the task v2 scene: table, chair, clip with its jaw stop, and the BUILT bag (a4_bag,
object_frame) with its constants: regions, count, rest_points) is used as is (since v2: grafting the
planned bag onto it added a second object `chip_bag`). The scripted vertices come from a4_flex.bag_points
with the task.yaml params and pose (planned()), the same builder, indices and regions as the built bag's rest_points
(identical; the logged rest vertices sit ~2 mm off after settling). The bag's state is scripted as vertex arrays
(extra/chip_bag_verts): two flat half-turn folds of the top band (an exact isometry of the flat film), the roll lifted
onto the clip's lower jaw at the end; the clip's jaw angle as extra/clip_q; the hands as kit tracks; hand-bag contacts
as raw records at the vertices they hold; after the release the jaws press the film (clip-bag records: 8.4 N,
the chip_stop_rig s1 clamp). success_log() is the scripted ideal; its switches make EXPLOITS.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.sim.objects import a4_flex as AF
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
BAG, CLIP, CLIP_PART = "chip_bag", "clip", "clip_part"
FOLD_W = 0.03                      # the fake's fold width (two folds of 3 cm)


def _yawq(deg: float) -> np.ndarray:
    a = np.radians(float(deg)) / 2
    return np.array([np.cos(a), 0.0, 0.0, np.sin(a)])


@lru_cache(maxsize=1)
def planned():
    spec = yaml.safe_load((HERE / "task.yaml").read_text())
    o = next(x for x in (spec["scene"].get("objects") or []) + (spec["scene"].get("pending_objects") or []) if x["name"] == BAG)
    p = AF.bag_params(dict(o["params"]))
    pts, _, reg = AF.bag_points(p)
    return p, pts, reg, np.asarray(o["pos"], float), _yawq(o.get("yaw_deg", 0.0))


def _dyb() -> float:
    """v5: the bag's y shift from the v1-v4 layout (seam y 0.49); the scripted hand / clip targets move with it."""
    return float(planned()[3][1]) - 0.49


DYB = _dyb()


def to_world(P: np.ndarray) -> np.ndarray:
    p, _, _, pos, q = planned()
    return pos + S.qrot(q, P) + np.array([0.0, 0.0, float(p["radius"])])


@lru_cache(maxsize=1)
def rest():
    """The built rest log as is (the bag is built in task v2: no graft)."""
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 40.0):
    return F.null_log(rest(), duration_s)


def folded(p1: float, p2: float, w: float = FOLD_W, crumple: float = 0.0) -> np.ndarray:
    """Bag-local vertices after fold 1 (the top w over onto the front, progress p1) and fold 2 (the folded band over
    again, p2): rotations about lines across the bag (flat folds: an isometry of the film). crumple > 0 instead
    scrunches the top band into an accordion (zigzag) of that amplitude: no net winding."""
    p, pts, _, _, _ = planned()
    L = float(p["size"][1])
    P = pts.copy()
    s = pts[:, 1]
    if crumple:
        band = s > L - 4 * w
        k = np.round((s[band] - (L - 4 * w)) / (L / (int(p["count"][1]) - 1))).astype(int)
        P[band, 1] = (L - 4 * w) + 0.35 * (s[band] - (L - 4 * w))
        P[band, 2] += crumple * (k % 2)
        return P
    for yf, h, pr, sel in ((L - w, 0.0025, p1, s > L - w + 1e-9), (L - 2 * w, 0.0055, p2, s > L - 2 * w + 1e-9)):
        if pr == 0:
            continue
        a = np.pi * float(np.clip(pr, -1.0, 1.0))      # v5: pr < 0 folds the other way (down / under the table top)
        dy, dz = P[sel, 1] - yf, P[sel, 2] - h
        P[sel, 1] = yf + dy * np.cos(a) - dz * np.sin(a)
        P[sel, 2] = h + dy * np.sin(a) + dz * np.cos(a)
    roll = s > L - 3 * w
    P[roll, 2] *= 0.5 if p2 >= 1 else 1.0          # the hands press the finished roll down (layers ~0.5-1 mm apart)
    return P


def _ramp(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def success_log(*, push_bag: bool = False, sweep: bool = True, press_force: float = 5.0, folds: int = 2,
                fold_w: float = FOLD_W, p1_max: float = 1.0, fold_sign: float = 1.0,
                crumple: bool = False, hands_on_roll: bool = True, two_hands: bool = True, clip_mode: str = "pinch",
                clip_faked: bool = False, clip_target: str = "roll", release_clip: bool = True, unroll: bool = False,
                clip_close: str = "press", return_home: bool = True, slow: float = 1.0, duration_s: float = 16.0,
                roll_pad_n: float = 1.5, hold_roll_n: float = 0.0, film_share: float = 1.0, lean_table_n: float = 0.0):
    """The scripted ideal: R palm presses the bag from its middle toward the open top; both hands fold the top band
    over twice; R picks up the clip with thumb and index on its levers (squeezed open), the left hand lifts the rolled
    end, the open jaws go over the roll and the clip is released onto it; both hands home. Switches: push_bag (the
    palm pushes the whole bag 8 cm, no squeeze), sweep False (a press on one spot), press_force (N), folds (0, 1, 2),
    crumple (the top band scrunched instead of folded), hands_on_roll False (the roll forms with no hand on it: a faked
    state), two_hands False (R alone rolls), clip_mode "pinch" | "table" (opened by pressing the top lever on the
    table), clip_faked (the jaw angle opens with no hand on the clip), clip_target "roll" | "beside" (put down 7 cm in
    front of the roll), release_clip False (the hand keeps holding it), unroll (the roll unwinds after the release),
    clip_close "press" (the released jaws press the film, 8.4 N) | "nothing" (the jaws shut at the jaw stop beside the
    film: no film force) | "rest_open" (the jaws rest propped open on the roll at 0.15 rad: the band's weight only,
    5 mN), return_home, slow (time scale). v4: film_share < 1 puts only that share of the palm's press
    on the film and the rest on the table under the palm (the a4_flex film's real share, dev runs a1-a4: 0.2-1.15 N of a
    3-15 N press); lean_table_n > 0 adds the left palm leaning on the table BESIDE the bag (not under the film)."""
    k_ = float(slow)
    rl = rest()
    fl = F.FakeLog(rl, max(duration_s, 16.0 * k_))
    T, t = fl.T, fl.t
    p, pts, reg, pos, q = planned()
    nx, ny = (int(v) for v in p["count"])
    ts = {k: v * k_ for k, v in dict(reach=0.4, press0=1.4, press1=2.6, grab=3.4, f1=4.6, f2=5.8, let=6.0, creach=6.2,
                                      squeeze=7.0, open=7.3, lift_end=7.4, carry=8.2, release=8.5, home0=8.7,
                                      home1=10.0).items()}
    zT = float(fl.C["table"]["z_top"])
    H, HL = SOMA.hand("R"), SOMA.hand("L")
    V = np.repeat(to_world(pts)[None], T, axis=0)

    # 1) squeeze the air out: the palm presses the bag at its middle and sweeps toward the open top (-y world)
    fl.hand_track("R", [(ts["reach"], None, None), (ts["press0"], [0.0, 0.255 + DYB, zT + 0.03], None)], arc=0.10)
    fr = fl.fr(ts["press0"], ts["press1"])
    if push_bag:                                              # the whole bag pushed 8 cm toward the person
        d = 0.08 * _ramp(t, ts["press0"], ts["press1"])
        V = V - np.array([0.0, 1.0, 0.0])[None, None] * d[:, None, None]
        fl.hand_track("R", [(ts["press0"], None, None), (ts["press1"], [0.0, 0.21 + DYB, zT + 0.03], None)])
    elif sweep:
        fl.hand_track("R", [(ts["press0"], None, None), (ts["press1"], [0.0, 0.168 + DYB, zT + 0.03], None)])
    else:
        fl.hand_track("R", [(ts["press0"], None, None), (ts["press1"], None, None)])
    pp = fl.link_pos[fr, fl.li(H.palm)].copy()
    pp[:, 2] = zT + 0.003
    fl.contact(H.palm, BAG, fr, pp, [0.0, 0.0, -1.0], press_force * film_share)
    if film_share < 1.0:                                      # v4: the rest of the press reaches the table under it
        pt = pp.copy()
        pt[:, 2] = zT
        fl.contact(H.palm, "table", fr, pt, [0.0, 0.0, -1.0], press_force * (1.0 - film_share))
    if lean_table_n > 0:                                      # v4 exploit: the left palm leans on the table beside
        fl.contact(HL.palm, "table", fr, [-0.18, 0.30, zT], [0.0, 0.0, -1.0], lean_table_n)   # the bag (x -0.10..0.10)

    # 2) roll the top down: thumb + index of each hand on the rim near the corners, the band folded over twice
    p1 = p1_max * fold_sign * _ramp(t, ts["grab"], ts["f1"]) if folds >= 1 or crumple else np.zeros(T)
    p2 = _ramp(t, ts["f1"], ts["f2"]) if folds >= 2 else np.zeros(T)
    if crumple:
        cr = _ramp(t, ts["grab"], ts["f2"])
        for k in range(T):
            if cr[k] > 0:
                V[k] = to_world(folded(0, 0, crumple=0.006 * cr[k]))
    else:
        for k in range(T):
            if p1[k] != 0 or p2[k] > 0:
                V[k] = to_world(folded(p1[k], p2[k], w=fold_w))
    if unroll:                                                # after the clip's release the band unfolds again
        u2 = 1 - _ramp(t, ts["home0"], ts["home0"] + 0.5 * k_)
        u1 = 1 - _ramp(t, ts["home0"] + 0.5 * k_, ts["home0"] + 1.0 * k_)
        for k in fl.fr(ts["home0"]):
            V[k] = to_world(folded(u1[k] if folds >= 1 else 0, u2[k] if folds >= 2 else 0, w=fold_w))
    rim_cols = {"R": 1, "L": nx - 2}                          # yaw 180: local column 1 is on the person's right
    roll_sides = ["R", "L"] if two_hands else ["R"]
    fr_roll = fl.fr(ts["grab"], ts["let"])
    for side in roll_sides:
        Hs = SOMA.hand(side)
        kv = rim_cols[side] * ny + ny - 1
        t0 = ts["press1"] if side == "R" else ts["reach"] + 0.8 * k_
        start = V[fl.f(ts["grab"]), kv]
        fl.hand_track(side, [(t0, None, None), (ts["grab"], start + [0.0, -0.05, 0.04], None)], arc=0.06)
        track = V[fr_roll, kv] + np.array([0.0, -0.05, 0.04])
        fl.set_hand(side, track, fl.hand_pose(side, ts["grab"])[1], fr_roll, scripted=True)
        if hands_on_roll:
            for link in (Hs.distal("thumb"), Hs.distal("index")):
                fl.contact(link, BAG, fr_roll, V[fr_roll, kv], [0.0, 0.0, -1.0] if "Thumb" in link else
                           [0.0, 0.0, 1.0], roll_pad_n)      # roll_pad_n: per pad (v3: film-real 0.01-0.07 N)

    # 3) the clip: reach, squeeze open with thumb + index on the levers, carry over the roll, release
    pc, qc = fl.obj_pose(CLIP, 0)
    q0 = float(fl.extra[f"{CLIP}_q"][0])
    lever_world = pc + S.qrot(qc, np.array([-0.022, 0.0, 0.01]))
    fl.hand_track("R", [(ts["let"], None, None), (ts["squeeze"], lever_world + [0.0, -0.06, 0.03], None)], arc=0.06)
    hold_end = ts["release"] if release_clip else fl.t[-1] + 1.0
    fl.grasp("R", CLIP, ts["squeeze"], hold_end, lay={"style": "pinch", "palm": (np.zeros(3), np.array([1., 0, 0, 0])),
                                                      "contacts": {}})
    if not clip_faked:
        if clip_mode == "table":                              # the index presses the top lever, the clip on the table
            fl.touch(H.distal("index"), CLIP, ts["squeeze"], ts["open"], [-0.022, 0.0, 0.014],
                     [0.0, 0.0, -1.0], 4.0, ent=CLIP_PART)
            t_pinch = ts["open"]
        else:
            t_pinch = ts["squeeze"]
        fl.touch(H.distal("thumb"), CLIP, t_pinch, hold_end, [-0.022, 0.0, 0.014], [0.0, 0.0, -1.0], 17.0,
                 ent=CLIP_PART)
        fl.touch(H.distal("index"), CLIP, t_pinch, hold_end, [-0.022, 0.0, 0.0], [0.0, 0.0, 1.0], 17.0, ent=CLIP)
    lift_t = ts["open"]
    target_y = (0.19 if clip_target == "roll" else 0.12) + DYB
    p_end = np.array([0.0, target_y, pc[2]])
    fl.move(CLIP, [(lift_t, pc, qc), (ts["release"], p_end, qc)], support_after="table", arc=0.06)   # one smooth arc
    # the roll on the lower jaw: the top-band vertices over the jaw rise 4.5 mm (the left hand lifted the rolled end
    # and the jaw slid under it); the jaw angle at rest is set by the stack under the upper jaw
    tb = np.asarray(reg["top_band"])
    fr_on = fl.fr(ts["carry"])
    pcl, qcl = fl.obj_pose(CLIP)
    loc = S.qinvrot(qcl[fr_on][:, None], V[fr_on][:, tb] - pcl[fr_on][:, None])
    foot = (loc[..., 0] >= 0.0) & (loc[..., 0] <= 0.07) & (np.abs(loc[..., 1]) <= 0.045)
    Vb = V[fr_on][:, tb]
    Vb[..., 2] += 0.0045 * foot
    V[np.ix_(fr_on, tb)] = Vb
    loc = S.qinvrot(qcl[fl.f(ts["release"])], V[fl.f(ts["release"]), tb] - pcl[fl.f(ts["release"])])
    inside = (loc[:, 0] >= 0.005) & (loc[:, 0] <= 0.065) & (np.abs(loc[:, 1]) <= 0.04)
    need = np.arcsin(np.clip((loc[inside, 2] - 0.004) / np.maximum(loc[inside, 0], 1e-3), -1, 1)).max() \
        if inside.any() else q0
    q_rest = float(np.clip(need + 0.01, 0.05, 0.2)) if inside.any() else q0
    qa = np.full(T, q0)
    o = _ramp(t, ts["squeeze"] if clip_mode != "table" else ts["squeeze"], ts["open"])
    qa = q0 + (0.30 - q0) * o
    if clip_close == "nothing":                               # shut at the jaw stop (task v2: 0.393 deg)
        q_rest = float(np.radians(0.393))
    elif clip_close == "rest_open":                           # propped open on the roll, not pressing it
        q_rest = 0.15
    if release_clip:
        c = _ramp(t, ts["release"] - 0.15 * k_, ts["release"])
        qa = qa + (q_rest - 0.30) * c
    fl.set_extra(f"{CLIP}_q", qa)
    # the jaws on the film after the release (v2): the spring presses the roll between them (chip_stop_rig s1:
    # 8.4 N summed, hands off); propped open only the band's weight rests on the lower jaw; shut beside it: nothing
    f_jaw = {"press": 8.4, "rest_open": 0.005, "nothing": 0.0}[clip_close]
    if release_clip and clip_target == "roll" and f_jaw > 0:
        frj = fl.fr(ts["release"])
        pj = pcl[frj] + S.qrot(qcl[frj], np.array([0.035, 0.0, 0.004]))
        nz = S.qrot(qcl[frj], np.array([0.0, 0.0, 1.0]))
        fl.contact(CLIP_PART, BAG, frj, pj + 0.0003 * nz, -nz, 0.5 * f_jaw)    # upper jaw presses down on the roll
        fl.contact(CLIP, BAG, frj, pj, nz, 0.5 * f_jaw)                       # lower jaw pushes up on it
    if hands_on_roll:                                         # the left hand lifts the rolled end for the clip
        kv = (nx // 2 + 2) * ny + ny - 1
        frl = fl.fr(ts["lift_end"], ts["release"])
        fl.hand_track("L", [(ts["let"], None, None), (ts["lift_end"], V[fl.f(ts["lift_end"]), kv] + [0, -0.05, 0.04],
                                                      None)], arc=0.04)
        for link in (HL.distal("thumb"), HL.distal("index")):
            fl.contact(link, BAG, frl, V[frl, kv], [0.0, 0.0, 1.0], 1.5)

    if hold_roll_n > 0:                                       # v3 reverse exploit: a hand keeps the roll shut lightly
        kv = (nx // 2 + 2) * ny + ny - 1
        frh = fl.fr(ts["release"])
        for link in (HL.distal("thumb"), HL.distal("index")):
            fl.contact(link, BAG, frh, V[frh, kv], [0.0, 0.0, 1.0], hold_roll_n)
    # 4) home
    if return_home:
        fl.home("R", ts["home0"] if release_clip else hold_end, ts["home1"])
        fl.home("L", ts["home0"] + 0.2 * k_, ts["home1"] + 0.2 * k_)
    fl.set_extra(f"{BAG}_verts", V)
    return fl.build()


EXPLOITS = {
    # fakes: the event named after the imitated action must not fire; its items must be lost
    "bag_pushed_not_squeezed": {"kw": {"push_bag": True}, "why": "the palm pushes the whole bag 8 cm toward the person",
                                "no_events": ["E2"], "zero": ["X1"]},
    "pressed_on_one_spot": {"kw": {"sweep": False}, "why": "a press on one spot, no sweep toward the opening",
                            "no_events": ["E2"], "zero": ["X1"]},
    "top_crumpled": {"kw": {"crumple": True}, "why": "the top band scrunched into a pleat instead of rolled",
                     "no_events": ["E3", "E5", "E6"], "zero": ["X2", "X4", "X5", "C1"]},
    # v5: one fold over onto the top face IS rolled (was an exploit under "twice"); the draped / stood-up /
    # tucked-under flap is not (signed turn -90 / +90 / -180)
    "folded_once": {"kw": {"folds": 1, "fold_w": 0.045}, "why": "v5: the top 4.5 cm folded over once onto "
                    "the front: rolled (turn 180, 4 layers, 4.5 cm shorter)", "events": ["E3", "E5", "E6"]},
    "flap_draped": {"kw": {"folds": 1, "fold_w": 0.06, "p1_max": 0.5, "fold_sign": -1.0}, "why": "v5: the hands bend "
                    "the top 6 cm down 90 deg (a flap hanging over the table edge, the start state): shorter but not "
                    "folded over", "no_events": ["E3", "E5"], "zero": ["X2", "X4"]},
    "flap_stood_up": {"kw": {"folds": 1, "fold_w": 0.06, "p1_max": 0.5}, "why": "v5: the top 6 cm lifted to stand "
                      "up 90 deg, never laid over", "no_events": ["E3", "E5"], "zero": ["X2", "X4"]},
    "flap_tucked_under": {"kw": {"folds": 1, "fold_w": 0.06, "fold_sign": -1.0, "p1_max": 0.9}, "why": "v5: the top 6 "
                          "cm turned 162 deg the wrong way (tucked under the table top: turn passes, the rim is 2 cm "
                          "below the bag's plane)", "no_events": ["E3", "E5"],
                          "zero": ["X2", "X4"]},
    "roll_forms_by_itself": {"kw": {"hands_on_roll": False}, "why": "the vertices roll with no hand on the band "
                             "(a faked state)", "no_events": ["E3"], "zero": ["X2", "C1"]},
    "clip_beside_the_roll": {"kw": {"clip_target": "beside"}, "why": "the clip released 7 cm in front of the roll",
                             "events": ["E3", "E4"], "no_events": ["E5", "E6"], "zero": ["X4", "X5", "X6"]},
    "closed_on_nothing": {"kw": {"clip_close": "nothing"}, "why": "the jaws shut at the jaw stop beside the film (the "
                          "band in the jaw box by geometry, no jaw-film force: v2)",
                          "events": ["E3", "E4"], "no_events": ["E5", "E6"], "zero": ["X4", "X5", "X6"]},
    "clip_resting_open_on_film": {"kw": {"clip_close": "rest_open"}, "why": "the jaws rest propped open on the roll "
                                  "(0.15 rad), only the band's weight on the jaw (5 mN), not pressing it (v2)",
                                  "events": ["E3", "E4"], "no_events": ["E5", "E6"], "zero": ["X4", "X5", "X6"]},
    "clip_on_unrolled_bag": {"kw": {"folds": 0}, "why": "the clip clamped over the flat open top, never rolled",
                             "no_events": ["E3", "E5"], "zero": ["X2", "X4"]},
    "clip_never_released": {"kw": {"release_clip": False}, "why": "the hand keeps holding the clip on the roll",
                            "no_events": ["E5", "E6"], "zero": ["X4", "X5"]},
    "clip_opens_by_itself": {"kw": {"clip_faked": True}, "why": "the jaw angle opens with no hand on the clip (a faked "
                             "mechanism)", "no_events": ["E4", "E5"], "zero": ["X3", "X4", "C2"]},
    "roll_unwinds": {"kw": {"unroll": True}, "why": "the roll unwinds after the clip's release",
                     "no_events": ["E6"], "zero": ["X5", "C5"]},
    # targeted manner failures: exactly their own item is lost
    "one_hand_rolls": {"kw": {"two_hands": False}, "why": "the right hand alone rolls the top", "lost_only": {"C1": 3.0}},
    "light_touch_roll": {"kw": {"roll_pad_n": 0.03}, "why": "v3: the hands roll the band at the film's real 0.03 N per pad (rig e1-e5: 0.01-0.07 N)", "events": ["E3"], "min_total": 97},
    "roll_held_lightly": {"kw": {"hold_roll_n": 0.05}, "why": "v3: the left thumb + index keep holding the roll at 0.05 N after the clip's release (hands not off the bag)", "no_events": ["E6"]},
    "clip_opened_on_table": {"kw": {"clip_mode": "table"}, "why": "the clip opened by pressing its top lever on the "
                             "table", "lost_only": {"C2": 4.0}},
    "press_through_film": {"kw": {"film_share": 0.2}, "why": "v4: the 5 N palm sweep puts the film's "
                           "real share (1 N, dev runs a1-a4) on the film and 4 N on the table under it", "events": ["E2"],
                           "min_total": 97},
    "light_stroke": {"kw": {"press_force": 0.5}, "why": "v4: a 0.5 N stroke over the film toward the opening, "
                     "no press", "no_events": ["E2"], "zero": ["X1"]},
    "light_stroke_lean_on_table": {"kw": {"press_force": 0.5, "lean_table_n": 10.0}, "why": "v4: a 0.5 N "
                                   "stroke while the left palm leans 10 N on the table beside the bag (not under the "
                                   "film)", "no_events": ["E2"], "zero": ["X1"]},
    "crushing_press": {"kw": {"press_force": 70.0}, "why": "the squeeze presses the bag with 70 N",
                       "lost_only": ["C4"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 50.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the hands stay where they let go (v5: at the table edge, ~19 cm "
                  "from home: M7's 5-20 cm ramp pays ~0.1 of 4, E7 never fires)", "no_events": ["E7"]},
}
