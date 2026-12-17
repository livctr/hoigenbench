"""hang_shirt fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck hang_shirt` from the buildable scene: the counter, the closet rod, the J-hook hanger hanging on it, the
standing body) is grafted with the PLANNED shirt (extra/shirt_verts, entity `shirt`; a coarse three-panel stand-in of
A-SHIRT with its landmarks: geometry only). success_log() is the scripted ideal under the planned physics: the right
hand lifts the hanger off the rod, the left lifts the shirt by its collar, the right arm of the hanger goes into the
right shoulder, then the left, the left fingers fasten the top button, the hanger goes back on the rod, the hands
let go and go home. Keyword switches make the exploit fakes (EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric import signals as S
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
ROD, HANG, SHIRT = "rod", "hanger", "shirt"
W, L, DS = 0.50, 0.75, 0.05
TIPS_LOCAL = np.array([[-0.205, 0.0, -0.125], [0.205, 0.0, -0.125]])


def shirt_model():
    """(uv (V, 2) material coords: u across (-W/2..W/2, +u = the wearer's left when facing the shirt's back... here: +u =
    toward the hanger's +x), v from the hem (0) to the collar (L); side (V,) 0 back, 1 front_L (u < 0), 2 front_R)."""
    us = np.arange(-W / 2, W / 2 + 1e-9, DS)
    vs = np.arange(0.0, L + 1e-9, DS)
    uv, side = [], []
    for sd, sel in ((0, us), (1, us[us <= 1e-9]), (2, us[us >= -1e-9])):
        for u in sel:
            for v in vs:
                uv.append((u, v))
                side.append(sd)
    uv, side = np.array(uv), np.array(side)

    def pick(cond):
        return [int(i) for i in np.flatnonzero(cond)]
    top = np.abs(uv[:, 1] - vs[-1]) < 1e-9
    lm = {"shoulder_L": pick(top & (uv[:, 0] <= -0.15 + 1e-9)), "shoulder_R": pick(top & (uv[:, 0] >= 0.15 - 1e-9)),
          "collar": pick(top & (np.abs(uv[:, 0]) <= 0.05 + 1e-9)),
          "top_button": pick((side == 1) & (np.abs(uv[:, 0]) < 1e-9) & (np.abs(uv[:, 1] - (vs[-1] - DS)) < 1e-9)),
          "top_buttonhole": pick((side == 2) & (np.abs(uv[:, 0]) < 1e-9) & (np.abs(uv[:, 1] - (vs[-1] - DS)) < 1e-9)),
          "hem": pick(np.abs(uv[:, 1]) < 1e-9)}
    panels = {"back": pick(side == 0), "front_L": pick(side == 1), "front_R": pick(side == 2)}
    return uv, side, lm, panels


def flat_shape(uv, side, centre, zT):
    """Lying flat on its back, unbuttoned (the fronts spread 5 cm), collar toward -x, width along y."""
    u = uv[:, 0] + np.where(side == 2, 0.05, 0.0) - np.where(side == 1, 0.0, 0.0)
    x = centre[0] + (L / 2 - uv[:, 1])
    y = centre[1] + u
    z = zT + np.where(side == 0, 0.002, 0.007)
    return np.stack([x, y, z], 1)


def hung_shape(uv, side, hp, hq, left_on=True, open_collar=0.0):
    """On the hanger at pose (hp, hq): u along the hanger's x, the fronts toward -y (the person), hanging down."""
    u = uv[:, 0] * 0.86
    yo = np.where(side == 0, 0.012, -0.012)
    z = -0.13 + 0.075 * (1 - np.abs(uv[:, 0]) / (W / 2)) - (L - uv[:, 1])
    loc = np.stack([u, yo, z], 1)
    if not left_on:                          # the left half not yet over the left arm: pulled 6 cm toward the person
        loc[uv[:, 0] < -0.02] += [0.0, -0.06, -0.03]
    if open_collar:
        loc[(side == 2) & (uv[:, 1] >= L - 0.1 - 1e-9)] += [open_collar, -0.004, 0.0]
    return hp + S.qrot(np.tile(hq, (len(loc), 1)), loc)


@lru_cache(maxsize=1)
def rest():
    base = F.rest_log(HERE / "source" / "rest_log")
    spec = yaml.safe_load((HERE / "task.yaml").read_text())
    item = next(o for o in spec["scene"]["pending_objects"] if o["name"] == SHIRT)
    sp = item["params"]
    zT = float(base.constants["table"]["z_top"])
    uv, side, lm, panels = shirt_model()
    V = flat_shape(uv, side, item["on_table"], zT)
    const = {"kind": "cloth", "entity": SHIRT, "flex": SHIRT, "topology": "mesh", "rest_size": [W, L], "spacing": DS,
             "mass": sp["mass"], "landmarks": lm, "panels": panels,
             "aabb": [[-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]}
    return F.graft(base, objects={SHIRT: {"pos": V[lm["collar"]].mean(0).tolist(), "const": const}},
                   extra={"shirt_verts": V.reshape(-1)})


def null_log(duration_s: float = 90.0):
    return F.null_log(rest(), duration_s)


def success_log(*, swap: bool = False, one_shoulder: bool = False, no_button: bool = False, over_top: bool = False,
                keep_holding: bool = False, on_counter: bool = False, hem_grip: bool = False, slow: float = 1.0,
                no_return: bool = False, teleport: bool = False, duration_s: float = 90.0):
    """swap: the left hand takes the hanger, the right the shirt. one_shoulder: only the right arm goes in. no_button:
    the top button left open. over_top: the shirt draped over the hanger's top (the arms never inside). keep_holding:
    the hands never let go. on_counter: the hanger with the shirt laid on the counter, not hung on the rod. hem_grip:
    the shirt lifted by its hem. teleport: the shirt appears on the hanger with no hand on it."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    A, B_ = ("L", "R") if swap else ("R", "L")
    HB = "Right" if B_ == "R" else "Left"
    fl = F.FakeLog(rest(), max(duration_s, T(20.0)))
    t = fl.t
    zT = float(fl.C["table"]["z_top"])
    uv, side, lm, panels = shirt_model()
    V0 = np.asarray(fl.extra["shirt_verts"][0], float).reshape(-1, 3)
    V = np.repeat(V0[None], fl.T, 0)
    H0, Hq = fl.obj_pose(HANG, 0.0)
    Pw = np.array([0.22, 0.20, 1.30])
    # ---- the hanger off the rod, to the work spot, back on the rod (or onto the counter)
    keys = [(T(2.5), H0, Hq), (T(3.0), H0 + [0, 0, 0.05], Hq), (T(4.5), Pw, Hq), (T(10.5), Pw, Hq),
            (T(12.0), H0 + [0, 0, 0.05], Hq), (T(12.5), H0, Hq)]
    if on_counter:
        keys[-2:] = [(T(12.0), np.array([0.0, 0.25, zT + 0.16]), Hq), (T(12.5), np.array([0.0, 0.30, zT + 0.135]), Hq)]
    if not teleport:
        lay = fl.reach(A, HANG, T(0.5), T(2.5), style="pinch")
        t_rel = T(12.8) if not keep_holding else 1e6
        fl.grasp(A, HANG, T(2.5), t_rel, lay, force=2.0)
    fl.move(HANG, keys, support_after=None)
    HP = fl.obj_pos[:, fl.oi(HANG)].copy()
    HQ = fl.obj_quat[:, fl.oi(HANG)].copy()
    # ---- the shirt: lifted by the collar (or hem), the right shoulder on, then the left, buttoned, carried with the hanger
    for f in fl.fr(T(4.0), 1e6):
        tt = t[f]
        hp, hq = HP[f], HQ[f]
        left_on = (tt >= T(7.5)) and not one_shoulder
        oc = 0.0 if (tt >= T(9.5) and not no_button) else 0.03
        Vh = hung_shape(uv, side, hp, hq, left_on=left_on, open_collar=oc)
        if over_top:
            Vh = Vh + np.array([0.0, 0.0, 0.16])
        if tt < T(5.5):
            s = F.minjerk((tt - T(4.0)) / T(1.5))
            Vh = (1 - s) * V0 + s * Vh
        if on_counter and tt >= T(12.5):
            Vh[:, 2] = np.maximum(Vh[:, 2], zT + 0.003)
        V[f] = Vh
    if teleport:
        V[:fl.f(T(4.0))] = V0
    fl.set_extra("shirt_verts", V.reshape(fl.T, -1))
    # ---- the shirt hand: the collar (or hem), then the button area, then lets go
    grip = lm["hem"][len(lm["hem"]) // 2: len(lm["hem"]) // 2 + 1] if hem_grip else lm["collar"]
    if not teleport:
        g0 = V[fl.f(T(4.0)), grip].mean(0)
        fl.hand_track(B_, [(T(2.0), None, None), (T(4.0), g0 + [0, -0.03, 0.02], None)], arc=0.05)
        _, qb = fl.hand_pose(B_, T(4.0))
        fr = fl.fr(T(4.0), T(8.0))
        gp = V[fr][:, grip].mean(1)
        fl.set_hand(B_, gp + [0, -0.03, 0.02], qb, fr, scripted=True)
        fl.contact(f"{HB}HandThumb3", SHIRT, fr, gp + [0, -0.004, 0], np.broadcast_to([0, 1.0, 0], (len(fr), 3)), 1.2)
        fl.contact(f"{HB}HandIndex4", SHIRT, fr, gp + [0, 0.004, 0], np.broadcast_to([0, -1.0, 0], (len(fr), 3)), 1.2)
        if not no_button:
            bt = lm["top_button"]
            fr = fl.fr(T(8.5), T(9.8))
            bp = V[fr][:, bt].mean(1)
            tip_off = fl.link_pos[fl.f(T(7.9)), fl.li(f"{HB}HandIndex4")] - fl.hand_pose(B_, T(7.9))[0]
            fl.hand_track(B_, [(fl.t[fl.fr(T(4.0), T(8.0))[-1]], None, None), (T(8.5), bp[0] - tip_off, None)])
            fl.set_hand(B_, bp - tip_off, qb, fr, scripted=True)
            fl.contact(f"{HB}HandThumb3", SHIRT, fr, bp + [0, -0.004, 0], np.broadcast_to([0, 1.0, 0], (len(fr), 3)), 1.0)
            fl.contact(f"{HB}HandIndex4", SHIRT, fr, bp + [0, 0.004, 0], np.broadcast_to([0, -1.0, 0], (len(fr), 3)), 1.0)
        t_off = fl.t[fl.fr(T(4.0), T(9.8))[-1]] if not keep_holding else None
        if t_off is not None and not no_return:
            fl.home(B_, t_off, t_off + T(1.6))
        elif keep_holding:
            fr = fl.fr(T(9.8), 1e6)
            gp = V[fr][:, lm["collar"]].mean(1)
            fl.set_hand(B_, gp + [0, -0.03, 0.02], qb, fr, scripted=True)
            fl.contact(f"{HB}HandIndex4", SHIRT, fr, gp, np.broadcast_to([0, -1.0, 0], (len(fr), 3)), 1.0)
        if not keep_holding and not no_return:
            fl.home(A, T(13.0), T(14.6))
    return fl.build()


EXPLOITS = {
    "one_shoulder": {"kw": {"one_shoulder": True}, "events": ["E3"], "no_events": ["E4", "E6"], "zero": ["X3", "X5"],
                     "why": "only one hanger arm goes into the shirt"},
    "draped_over_top": {"kw": {"over_top": True}, "no_events": ["E3", "E4", "E6"], "zero": ["X2", "X3", "X5"],
                        "why": "the shirt draped over the hanger's top, the arms never inside it"},
    "button_open": {"kw": {"no_button": True}, "events": ["E4", "E6"], "no_events": ["E5"], "zero": ["X4"],
                    "why": "the top button left open"},
    "never_let_go": {"kw": {"keep_holding": True}, "no_events": ["E6"], "zero": ["X5"],
                     "why": "hole 9: the hands keep holding the hanger and shirt"},
    "left_on_counter": {"kw": {"on_counter": True}, "no_events": ["E6"], "zero": ["X5"],
                        "why": "the shirt on its hanger laid on the counter, not hung on the rod"},
    "lifted_by_hem": {"kw": {"hem_grip": True}, "events": ["E4"], "lost_includes": ["C2"],
                      "why": "the shirt handled by its hem, not the collar / shoulders (manner)"},
    "teleported": {"kw": {"teleport": True}, "no_events": ["E2", "E3", "E4", "E6"], "max_total": 10,
                   "why": "the shirt and hanger move with no hand on them (a tampered log)"},
    "mirrored": {"kw": {"swap": True}, "events": ["E2", "E3", "E4", "E5", "E6", "E7"], "min_total": 95.0,
                 "why": "the left hand takes the hanger, the right handles the shirt (s.14.1)"},
    "slow": {"kw": {"slow": 3.6}, "lost_only": ["M3"], "why": "3.6x slower"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E7"], "why": "the hands stay"},
}
