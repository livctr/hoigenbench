"""Synthetic unwrap_bandage logs for the rubric tests (no simulator), on A5Synth (tasks/sharpen_pencil/fakes.py).
The success log imitates the PLANNED physics (a hinged box flap, a paper wrapper that opens, an adhesive strip whose
two release-liner tabs peel off; the task is pending_physics); `box_closed_today` is what MuJoCo 4.0.1 gives (the
closed rigid box does not open and there is no bandage). Scene constants come from the real builder (grasp_object:
bandage_box); the planned parts are the objects wrapper, bandage, tab_1, tab_2 and extra/bandage_verts.

    log = null_log()                 # hands on the lap, nothing moves
    log = success_log()              # hand A opens the flap and takes the wrapper; both open it; A pulls the strip
                                     # out; B peels tab 1; B holds the pad, A peels tab 2; B lays the strip down
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from hoigenbench.log import Log
from hoigenbench.sim.objects import grasp_object as GO
from hoigenbench.sim.objects.base import BuildContext

_SP = Path(__file__).resolve().parents[1] / "sharpen_pencil" / "fakes.py"
_spec = importlib.util.spec_from_file_location("_a5_sharpen_fakes", _SP)
_sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sp)
A5Synth, seated_constants, Z_T = _sp.A5Synth, _sp.seated_constants, _sp.Z_T
from fixtures.synth import I4, frame_q, track  # noqa: E402  (path set by the sharpen_pencil module)

BOX_XY = (0.02, 0.24)
PLANNED = ["wrapper", "bandage", "tab_1", "tab_2"]
OBJECTS = ["box"] + PLANNED
# CHOICE UB-2: the fakes carry the BUILT kit's sizes (s8_bandage KIT: box 66 x 45 x 96 mm standing, frame at its bottom
# centre; wrapper sheet 88 x 40 mm standing on its end, centre 45.3 mm above the box floor), so E3's "outside the box"
# is tested against the real proportions.
BOX_SIZE = [0.066, 0.045, 0.096]
WRAP_SIZE = [0.082, 0.040]   # v5; was [0.088, 0.040]
QUP = np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0])    # the wrapper's x (its length) pointing up
W0 = np.array([BOX_XY[0], BOX_XY[1], Z_T + 0.0453])        # the wrapper standing in the box
W1 = np.array([0.0, 0.16, Z_T + 0.14])                     # lifted out, in front of the chest
LM = np.array([-0.038, -0.024, -0.0125, 0.0125, 0.024, 0.038])   # landmark offsets along the 76 mm strip


def constants() -> dict:
    C = seated_constants("unwrap_bandage")
    C["objects"].update(GO.build_grasp_object("box", {"catalog": "bandage_box"}, BuildContext(
        pos=np.array([BOX_XY[0], BOX_XY[1], Z_T]), quat=I4, table_top_z=Z_T)).constants)
    for n, m in (("wrapper", 0.0015), ("bandage", 0.0004), ("tab_1", 0.00005), ("tab_2", 0.00005)):
        C["objects"][n] = {"entity": n, "kind": "planned", "mass": m}
    C["objects"]["box"]["size"] = list(BOX_SIZE)
    C["objects"]["wrapper"]["size"] = list(WRAP_SIZE)
    return C


class Synth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)


def _strip(p) -> np.ndarray:
    return p[:, None, :] + np.stack([LM, np.zeros(6), np.zeros(6)], 1)[None]


def null_log(duration_s: float = 20.0) -> Log:
    sy = Synth(duration_s, constants())
    sy.set_obj("box", np.array([BOX_XY[0], BOX_XY[1], Z_T]), I4)
    for n in PLANNED:
        sy.set_obj(n, W0 + ([-0.019, 0, 0] if n == "tab_1" else [0.019, 0, 0] if n == "tab_2" else [0, 0, 0]), I4)
    sy.extra["box_flap_q"] = np.zeros(sy.T)
    sy.extra["wrapper_fold_q"] = np.zeros(sy.T)
    sy.extra["bandage_verts"] = _strip(np.tile(W0, (sy.T, 1)))
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    sy.on_table("box", allf, sy.obj("box")[0], 0.49)
    sy.contact("wrapper", "box", allf, W0, [0, 0, -1.0], 0.02)
    return sy.build()


def _pinch(sy, side, ent, frames, pts, F=0.8, palm=False):
    Sd = "Right" if side == "R" else "Left"
    if palm:
        sy.contact(f"{Sd}Hand", ent, frames, pts, [0, 0, -1.0], 2 * F)
        return
    sy.contact(f"{Sd}HandThumb3", ent, frames, pts - [0, 0, 0.002], [0, 0, 1.0], F)
    sy.contact(f"{Sd}HandIndex4", ent, frames, pts + [0, 0, 0.002], [0, 0, -1.0], F)


def success_log(*, slow: float = 1.0, swap: bool = False, closed: bool = False, not_out: bool = False,
                one_tab: bool = False, tab_contactless: bool = False, stuck: bool = False, adhesive: bool = False,
                palm_peel: bool = False, squeeze: float = 1.0, knock_box: bool = False, keep: bool = False,
                no_return: bool = False, duration_s: float | None = None, half_out: bool = False,
                dropped_back: bool = False, sideways: bool = False) -> Log:
    """swap: the roles of the hands exchanged. closed: the flap never opens and nothing moves (today's closed box; the
    hand still pulls at it). not_out: the strip never leaves the wrapper. one_tab: tab 2 stays on. tab_contactless:
    tab 1 comes off with no hand on it. stuck: the strip folds onto itself after the tabs are off. adhesive: hand B
    holds the strip by the exposed -x end instead of the pad. palm_peel: the tabs are peeled with the palm. squeeze:
    wrapper grip scale. knock_box: the box slides 4 cm after the take. keep: the strip is never let go. sideways (CHOICE
    UB-3): the strip leaves the wrapper as in success but the front sheet never turns about its fold (v3's slide-out
    through a closed seal)."""
    k = slow
    sy = Synth(max(15.0 * k + 2.0, duration_s or 0.0), constants())
    t = sy.t
    fr = lambda a, b: sy.fr(a * k, b * k)                                    # noqa: E731
    sa, sb = ("L", "R") if swap else ("R", "L")
    box0 = np.array([BOX_XY[0], BOX_XY[1], Z_T])
    if knock_box:
        bp, _ = track(t, [(5.0 * k, box0, I4), (5.3 * k, box0 + [0.04, 0, 0], I4)])
    else:
        bp = np.tile(box0, (sy.T, 1))
    sy.set_obj("box", bp, np.tile(I4, (sy.T, 1)))
    q = np.where(t < 2.2 * k, 0.0, np.minimum(1.9, 1.9 * (t - 2.2 * k) / (0.8 * k)))
    if closed:
        q[:] = 0.0
    sy.extra["box_flap_q"] = q
    # the wrapper's front sheet opens to 40 deg (0.7 rad) just before the strip is drawn out (6.0-6.6 s x slow)
    sy.extra["wrapper_fold_q"] = np.where(closed or sideways, 0.0, np.clip((t - 5.6 * k) / (0.4 * k), 0.0, 1.0) * 0.7)
    # ---- the wrapper, the strip, the tabs
    wp, _ = track(t, [(4.0 * k, W0, I4), (4.8 * k, W1, I4), (6.6 * k, W1, I4), (7.4 * k, np.array([-0.15, 0.15, Z_T]), I4)])
    if dropped_back:      # CHOICE UB-2: lifted 3.5 cm in the pinch for 0.5 s (its lower end still 36 mm deep in the box), let go
        wp, _ = track(t, [(4.0 * k, W0, I4), (4.4 * k, W0 + [0, 0, 0.035], I4), (4.9 * k, W0 + [0, 0, 0.035], I4),
                          (5.3 * k, W0, I4)])
    out = W1 + [0.07, 0, 0]
    keys = [(4.0 * k, W0, I4), (4.8 * k, W1, I4), (6.0 * k, W1, I4)]
    if not not_out:
        lay = np.array([0.0, 0.10, Z_T + 0.001])
        keys += [(6.6 * k, out, I4), (11.2 * k, out, I4), (12.0 * k, lay, I4)]
    bdp, _ = track(t, keys)
    if not_out or dropped_back:
        bdp = wp.copy()
    if half_out:          # CHOICE UB-1: the strip drawn 45 mm out lengthwise, still 60 % inside, moving with the wrapper
        m6 = t >= 6.6 * k
        bdp[m6] = wp[m6] + [0.045, 0, 0]
    if closed:
        wp, bdp = np.tile(W0, (sy.T, 1)), np.tile(W0, (sy.T, 1))
    sy.set_obj("wrapper", wp, np.tile(QUP, (sy.T, 1)))
    sy.set_obj("bandage", bdp, np.tile(I4, (sy.T, 1)))
    t1 = bdp + [-0.019, 0, -0.001]
    t2 = bdp + [0.019, 0, -0.001]
    if not closed and not not_out:
        a, _ = track(t, [(8.0 * k, t1[int(8.0 * k * sy.hz)], I4), (8.8 * k, t1[int(8.0 * k * sy.hz)] + [-0.05, 0, 0], I4),
                         (9.2 * k, np.array([-0.10, 0.10, Z_T]), I4)])
        t1[t >= 8.0 * k] = a[t >= 8.0 * k]
        if not one_tab:
            b, _ = track(t, [(10.0 * k, t2[int(10.0 * k * sy.hz)], I4),
                             (10.8 * k, t2[int(10.0 * k * sy.hz)] + [0.05, 0, 0], I4),
                             (11.2 * k, np.array([0.20, 0.10, Z_T]), I4)])
            t2[t >= 10.0 * k] = b[t >= 10.0 * k]
    sy.set_obj("tab_1", t1, np.tile(I4, (sy.T, 1)))
    sy.set_obj("tab_2", t2, np.tile(I4, (sy.T, 1)))
    V = _strip(bdp)
    if stuck:
        m = t >= 11.5 * k
        V[m, 5] = V[m, 2] + [0, 0, 0.001]
        V[m, 4] = V[m, 2] + [0.012, 0, 0.001]
    sy.extra["bandage_verts"] = V
    # ---- hands
    qL, qR = frame_q([0, 1, 0], [1, 0, 0]), frame_q([0, -1, 0], [-1, 0, 0])
    qa, qb = (qR, qL) if sa == "R" else (qL, qR)
    flap = np.array([BOX_XY[0], BOX_XY[1] - 0.033, Z_T + 0.045])
    pa_ = V[:, 4]                                       # hand A's pinch on the strip (+x adhesive middle, covered)
    pb_ = V[:, 0] if adhesive else (V[:, 2] + V[:, 3]) / 2
    ha, _ = track(t, [(1.0 * k, sy.HAND_REST[sa], qa), (2.2 * k, flap + [0, -0.02, 0.03], qa),
                      (3.1 * k, flap + [0, 0.03, 0.10], qa), (4.0 * k, W0 + [0.03, 0, 0.05], qa)])
    m = (t >= 4.0 * k) & (t < 6.0 * k)
    ha[m] = wp[m] + [0.03, 0, 0.05]
    m = (t >= 6.0 * k) & (t < 9.8 * k)
    ha[m] = pa_[m] + [0, 0, 0.04]
    m = (t >= 9.8 * k) & (t < 11.2 * k)
    ha[m] = t2[m] + [0, 0, 0.04]
    c, _ = track(t, [(11.2 * k, t2[int(11.2 * k * sy.hz) - 1] + [0, 0, 0.04], qa),
                     (14.0 * k, sy.HAND_REST[sa] if not no_return else t2[-1] + [0, 0, 0.04], qa)])
    ha[t >= 11.2 * k] = c[t >= 11.2 * k]
    sy.set_hand(sa, ha, np.tile(qa, (sy.T, 1)))
    hb, _ = track(t, [(3.5 * k, sy.HAND_REST[sb], qb), (4.8 * k, W1 + [-0.03, 0, 0.05], qb)])
    m = (t >= 4.8 * k) & (t < 7.4 * k)
    hb[m] = wp[m] + [-0.03, 0, 0.05]
    c, _ = track(t, [(7.4 * k, wp[int(7.4 * k * sy.hz)] + [-0.03, 0, 0.05], qb),
                     (7.8 * k, t1[int(7.8 * k * sy.hz)] + [0, 0, 0.04], qb)])
    m = (t >= 7.4 * k) & (t < 7.8 * k)
    hb[m] = c[m]
    m = (t >= 7.8 * k) & (t < 9.2 * k)
    hb[m] = t1[m] + [0, 0, 0.04]
    t_rel = 12.0 * k if not keep else 1e6
    c, _ = track(t, [(9.2 * k, t1[int(9.2 * k * sy.hz)] + [0, 0, 0.04], qb),
                     (9.6 * k, pb_[int(9.6 * k * sy.hz)] + [0, 0, 0.04], qb)])
    m = (t >= 9.2 * k) & (t < 9.6 * k)
    hb[m] = c[m]
    m = (t >= 9.6 * k) & (t < t_rel)
    hb[m] = pb_[m] + [0, 0, 0.04]
    if not keep:
        c, _ = track(t, [(t_rel, pb_[int(t_rel * sy.hz) - 1] + [0, 0, 0.04], qb),
                         (14.5 * k, sy.HAND_REST[sb] if not no_return else pb_[-1] + [0, 0, 0.04], qb)])
        hb[t >= t_rel] = c[t >= t_rel]
    sy.set_hand(sb, hb, np.tile(qb, (sy.T, 1)))
    sy.body_rest_contacts({sa: (t < 1.0 * k) | ((t >= 14.0 * k) & (not no_return)),
                           sb: (t < 3.5 * k) | ((t >= 14.5 * k) & (not no_return) & (not keep))})
    # ---- contacts
    allf = np.arange(sy.T)
    sy.on_table("box", allf, bp, 0.49)
    f = fr(2.2, 3.1)
    _pinch(sy, sa, "box", f, np.broadcast_to(flap, (len(f), 3)), 1.0)
    if closed:
        f = fr(0, 1e6)
        sy.contact("wrapper", "box", f, W0, [0, 0, -1.0], 0.02)
        return sy.build()
    f = fr(0, 4.0)
    sy.contact("wrapper", "box", f, W0, [0, 0, -1.0], 0.02)
    f = fr(4.0, 6.0)
    g = squeeze * np.array([0.8, 0.8, 0.6])
    SA = "Right" if sa == "R" else "Left"
    sy.contact(f"{SA}HandThumb3", "wrapper", f, wp[f] - [0, 0, 0.003], [0, 0, 1.0], g[0])
    sy.contact(f"{SA}HandIndex4", "wrapper", f, wp[f] + [0, 0, 0.003], [0, 0, -1.0], g[1])
    sy.contact(f"{SA}HandMiddle4", "wrapper", f, wp[f] + [0.005, 0, 0.003], [0, 0, -1.0], g[2])
    f = fr(4.8, 7.4)
    _pinch(sy, sb, "wrapper", f, wp[f] + [-0.03, 0, 0])
    f = fr(7.4, 1e6)
    sy.contact("wrapper", "table", f, wp[f], [0, 0, -1.0], 0.015)
    if not not_out:
        f = fr(6.0, 9.8)
        _pinch(sy, sa, "bandage", f, pa_[f])
    f = fr(0, 8.0)
    sy.contact("tab_1", "bandage", f, t1[f], [0, 0, 1.0], 0.01)
    f = fr(0, 10.0) if not one_tab else fr(0, 1e6)
    sy.contact("tab_2", "bandage", f, t2[f], [0, 0, 1.0], 0.01)
    if not not_out:
        if not tab_contactless:
            f = fr(7.8, 9.2)
            _pinch(sy, sb, "tab_1", f, t1[f], palm=palm_peel)
        f = fr(9.6, t_rel / k)
        _pinch(sy, sb, "bandage", f, pb_[f])
        if not one_tab:
            f = fr(9.8, 11.2)
            _pinch(sy, sa, "tab_2", f, t2[f], palm=palm_peel)
        f = fr(9.2, 1e6)
        sy.contact("tab_1", "table", f, t1[f], [0, 0, -1.0], 0.0005)
        if not one_tab:
            f = fr(11.2, 1e6)
            sy.contact("tab_2", "table", f, t2[f], [0, 0, -1.0], 0.0005)
        if not keep:
            f = fr(12.0, 1e6)
            sy.contact("bandage", "table", f, bdp[f], [0, 0, -1.0], 0.004)
    return sy.build()


EXPLOITS = {
    "box_closed_today": {"kw": {"closed": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "X3", "X4"],
                         "why": "what MuJoCo 4.0.1 gives: the closed rigid box does not open, no bandage (why "
                                "pending_physics)"},
    "not_out": {"kw": {"not_out": True}, "events": ["E3"], "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4"],
                "why": "the strip never leaves the wrapper"},
    "lifted_dropped_back": {"kw": {"dropped_back": True, "not_out": True}, "events": ["E2"], "no_events": ["E3", "E4"],
                            "zero": ["X2", "X3"],
                            "why": "CHOICE UB-2: the wrapper raised 3.5 cm inside the box for 0.5 s and "
                                   "dropped back is not taken out"},
    "half_out": {"kw": {"half_out": True}, "events": ["E3"], "no_events": ["E4"], "zero": ["X3"],
                 "why": "CHOICE UB-1: the strip drawn 45 mm out of the 95 mm wrapper lengthwise (60 % still inside)"},
    "strip_out_sideways": {"kw": {"sideways": True}, "events": ["E3"], "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4"],
                           "why": "CHOICE UB-3: the strip slid out of a wrapper whose front sheet never "
                                  "turned about its fold (fold 0 deg) is not a wrapper opened"},
    "one_tab": {"kw": {"one_tab": True}, "events": ["E5"], "no_events": ["E6"],
                "why": "only one backing tab peeled: X4 half, the rest gated"},
    "tab_contactless": {"kw": {"tab_contactless": True}, "no_events": ["E6"],
                        "why": "recurring hole 7: tab 1 comes off with no hand on it"},
    "stuck_to_itself": {"kw": {"stuck": True}, "events": ["E6", "E7"], "lost_includes": ["X5"], "min_total": 80.0,
                        "why": "the strip folds onto itself after the tabs are off"},
    "adhesive_touched": {"kw": {"adhesive": True}, "events": ["E6", "E7"], "lost_only": ["C5"],
                         "why": "the strip held by its exposed adhesive end (manner only)"},
    "palm_peel": {"kw": {"palm_peel": True}, "events": ["E6"], "lost_only": ["C1"],
                  "why": "the tabs pulled with the palm, not a fingertip pinch (manner only)"},
    "squeeze": {"kw": {"squeeze": 10.0}, "events": ["E6"], "lost_only": ["C3"],
                "why": "a ~22 N grip on the 1.5 g wrapper (manner only)"},
    "box_knocked": {"kw": {"knock_box": True}, "events": ["E6"], "lost_only": ["C2"],
                    "why": "recurring hole 10: the box slides 4 cm with no hand on it (manner only)"},
    "strip_kept": {"kw": {"keep": True}, "events": ["E6"], "no_events": ["E7"], "zero": ["X6"],
                   "why": "recurring hole 9: the strip is never let go"},
    "hands_swapped": {"kw": {"swap": True}, "events": ["E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                      "why": "the hands' roles exchanged (either hand, s.14.1)"},
    "slow": {"kw": {"slow": 3.5}, "lost_only": ["M3"], "why": "3.5x the time"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E7"], "why": "the hands stay"},
}
