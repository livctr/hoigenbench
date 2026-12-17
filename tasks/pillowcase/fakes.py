"""pillowcase fake logs (pending_physics). The real rest frame (source/rest_log, written by
`hgb taskcheck pillowcase` from the buildable scene: the table, the chair, the seated body) is grafted with the PLANNED
case (extra/case_verts: two 7 x 9 panels, closed on three sides) and pillow (extra/pillow_verts: a 5 x 4 x 2 box
grid), geometry only. success_log() is the scripted ideal under the planned physics: both hands unfold the case and
open its mouth, the left holds it open while the right feeds the pillow in, the pillow is worked to the closed end
(corners filled), the right palm smooths the top, the hands let go and go home. Keyword switches make the exploit fakes
(EXPLOITS)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
CASE, PIL = "case", "pillow"
CW, CL = 0.355, 0.51
PL, PWd, PH = 0.406, 0.305, 0.10
CU = np.linspace(-CW / 2, CW / 2, 7)
CV = np.linspace(0.0, CL, 9)


def case_model():
    u, v, side = [], [], []
    for sd in (1, 0):                                     # 1 front (top), 0 back
        for vv in CV:
            for uu in CU:
                u.append(uu)
                v.append(vv)
                side.append(sd)
    u, v, side = np.array(u), np.array(v), np.array(side)
    pick = lambda m: [int(i) for i in np.flatnonzero(m)]                    # noqa: E731
    hemf = sorted(pick((side == 1) & (v == CL)), key=lambda i: u[i])
    hemb = sorted(pick((side == 0) & (v == CL)), key=lambda i: u[i])
    lm = {"closed_corner_L": pick((v == 0) & (u == CU[0])), "closed_corner_R": pick((v == 0) & (u == CU[-1])),
          "closed_end": pick(v == 0), "open_hem_front": hemf, "open_hem_back": hemb}
    return u, v, side, {"front": pick(side == 1), "back": pick(side == 0)}, lm


def pillow_model():
    xs, ys = np.linspace(-PL / 2, PL / 2, 5), np.linspace(-PWd / 2, PWd / 2, 4)
    P, top = [], []
    for zz, t in ((PH, 1), (0.0, 0)):
        for x in xs:
            for y in ys:
                P.append((x, y, zz))
                top.append(t)
    P = np.array(P)
    edges = []
    for x in (xs[0], xs[-1]):
        for y in (ys[0], ys[-1]):
            ti = int(np.flatnonzero((P[:, 0] == x) & (P[:, 1] == y) & (P[:, 2] == PH))[0])
            bi = int(np.flatnonzero((P[:, 0] == x) & (P[:, 1] == y) & (P[:, 2] == 0.0))[0])
            edges.append([ti, bi])
    return P, edges


def case_shape(c, zT, state, x_pil=None, bunch=0.0):
    """state: folded | flat | open | wrapped (around the pillow whose -x end is at x_pil)."""
    u, v, side, _, _ = case_model()
    x0 = c[0] - CL / 2
    x = x0 + v
    y = c[1] + u
    z = zT + 0.001 + 0.003 * side
    if state == "folded":                                  # lengthwise: the +u half over the -u half
        y = c[1] - np.abs(u)
        z = z + 0.006 * (u > 1e-9)
    elif state == "open":
        z = np.where(side == 1, zT + 0.001 + 0.114 * np.minimum(1.0, v / 0.06) + 0.02 * (v / CL) ** 4, z)
    elif state == "wrapped":
        y = c[1] + u * (PWd / CW)
        on = v <= (x_pil - x0) + PL + 0.01
        top = zT + 0.004 + PH + 0.003
        z = np.where(side == 1, np.where(on, top, zT + 0.005), zT + 0.001)
        z = z + bunch * (side == 1) * on * (np.sin(9 * v) * np.cos(13 * u) > 0.3)
    return np.stack([x, y, z], 1)


def pillow_shape(c, zT, dx=0.0):
    P, _ = pillow_model()
    return P + [c[0] + dx, c[1], zT + 0.004]


@lru_cache(maxsize=1)
def spec():
    s = yaml.safe_load((HERE / "task.yaml").read_text())
    return {o["name"]: o for o in s["scene"]["pending_objects"]}


@lru_cache(maxsize=1)
def rest():
    base = F.rest_log(HERE / "source" / "rest_log")
    zT = float(base.constants["table"]["z_top"])
    u, v, side, panels, lm = case_model()
    _, edges = pillow_model()
    Xc = case_shape(spec()[CASE]["on_table"], zT, "folded")
    Xp = pillow_shape(spec()[PIL]["on_table"], zT)
    box = [[-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]]
    objs = {CASE: {"pos": Xc.mean(0).tolist(), "const": {"kind": "cloth", "entity": CASE, "topology": "envelope",
                                                            "rest_size": [CW, CL], "mass": 0.06, "panels": panels,
                                                            "landmarks": lm, "u": u.tolist(), "v": v.tolist(),
                                                            "aabb": box}},
            PIL: {"pos": Xp.mean(0).tolist(), "const": {"kind": "soft", "entity": PIL, "size": [PL, PWd, PH],
                                                        "mass": 0.30, "landmarks": {"corner_edges": edges},
                                                        "aabb": box}}}
    return F.graft(base, objects=objs, extra={"case_verts": Xc.reshape(-1), "pillow_verts": Xp.reshape(-1)})


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def success_log(*, swap: bool = False, partial: float = 1.0, corners: bool = True, on_top: bool = False,
                keep_holding: bool = False, no_smooth: bool = False, one_hand: bool = False, push_off: bool = False,
                teleport: bool = False, reach_in: bool = False, shimmy: bool = False, slow: float = 1.0,
                no_return: bool = False, duration_s: float = 60.0):
    """swap: the right hand holds the case open, the left feeds the pillow. partial: the share of the slide done (0.4 =
    one end in only). corners: False = fully in but not worked to the closed end. on_top: the pillow slid over the
    flattened case, not into it. keep_holding: the hands stay on it. no_smooth: the case left bunched. one_hand: the
    holding hand lets go of the hem before the pillow goes in. push_off: the cased pillow pushed off the table at the
    end. teleport: no hand on case or pillow."""
    k = float(slow)
    T = lambda x: x * k                                                     # noqa: E731
    Hc, Hp = ("R", "L") if swap else ("L", "R")                            # Hc holds the case, Hp feeds the pillow
    fl = F.FakeLog(rest(), max(duration_s, T(20.0)))
    zT = float(fl.C["table"]["z_top"])
    cc, pc = spec()[CASE]["on_table"], spec()[PIL]["on_table"]
    u, v, side, panels, lm = case_model()
    x0 = cc[0] - CL / 2
    Xc = np.repeat(case_shape(cc, zT, "folded")[None], fl.T, 0)
    Xp = np.repeat(pillow_shape(pc, zT)[None], fl.T, 0)
    t = fl.t

    def morph(X, t0, t1, A, Bs):
        fr = fl.fr(t0, t1)
        s = F.minjerk((t[fr] - t0) / max(t1 - t0, 1e-9))[:, None, None]
        X[fr] = (1 - s) * A + s * Bs
        X[fl.fr(t1)] = Bs

    flat_, open_ = case_shape(cc, zT, "flat"), case_shape(cc, zT, "open")
    morph(Xc, T(2.0), T(3.0), Xc[0], flat_)
    morph(Xc, T(3.0), T(4.0), flat_, open_)
    # the pillow slide (-x) into the open case; then worked to the closed end
    x_end_slide = x0 + 0.06
    dx1 = (x_end_slide + PL / 2 - pc[0]) * partial
    dx2 = (x0 + 0.005 + PL / 2 - pc[0]) if corners else dx1
    P0 = Xp[0].copy()
    P1 = pillow_shape(pc, zT, dx1)
    if on_top:
        P1 = P1 + [0, 0, 0.006]
    lift = np.array([0, 0, 0.02])
    fr = fl.fr(T(5.5), T(9.0))
    s = F.minjerk((t[fr] - T(5.5)) / T(3.5))[:, None, None]
    Xp[fr] = (1 - s) * P0 + s * P1 + np.sin(np.pi * s) * lift
    Xp[fl.fr(T(9.0))] = P1
    if on_top:
        Xc[fl.fr(T(4.0))] = flat_
    if partial >= 1.0 and not on_top:
        P2 = pillow_shape(pc, zT, dx2)
        morph(Xp, T(9.5), T(11.0), P1, P2)
        xp = x0 + 0.005 if corners else x_end_slide
        loose = case_shape(cc, zT, "wrapped", xp, bunch=0.04)
        tight = case_shape(cc, zT, "wrapped", xp, bunch=0.0)
        morph(Xc, T(9.5), T(11.0), open_, loose)
        if not no_smooth:
            morph(Xc, T(11.5), T(13.0), loose, tight)
        if push_off:
            fo = fl.fr(T(14.0))
            Xp[fo] = Xp[fo] + [0, -0.9, -0.74]
            Xc[fo] = Xc[fo] + [0, -0.9, -0.74]
    if shimmy:                                             # CHOICE PC-2: a 3 Hz, 10 cm shake while held
        fs = fl.fr(T(9.5), T(10.5))
        off = 0.05 * np.sin(2 * np.pi * 3.0 * (t[fs] - T(9.5)))[:, None, None] * np.array([1.0, 0, 0])
        Xp[fs] = Xp[fs] + off
        Xc[fs] = Xc[fs] + off
    if teleport:
        Xc[:] = Xc[-1]
        Xp[:] = Xp[-1]
        Xc[:fl.f(T(1.0))] = case_shape(cc, zT, "folded")
        Xp[:fl.f(T(1.0))] = pillow_shape(pc, zT)
    fl.set_extra("case_verts", Xc.reshape(fl.T, -1))
    fl.set_extra("pillow_verts", Xp.reshape(fl.T, -1))
    if teleport:
        return fl.build()
    # ---- hands
    tipC, tipP = SOMA.hand(Hc).fingers["index"][-1], SOMA.hand(Hp).fingers["index"][-1]
    offC = fl.link_pos[0, fl.li(tipC)] - fl.hand_pose(Hc, 0.0)[0]
    offP = fl.link_pos[0, fl.li(tipP)] - fl.hand_pose(Hp, 0.0)[0]
    hf = lm["open_hem_front"]
    kc = hf[1] if Hc == "L" else hf[-2]                   # the holding hand's hem point (its own side)
    kp = hf[-2] if Hc == "L" else hf[1]
    if reach_in:                                           # CHOICE PC-1: hands at the case's closed corners
        kc, kp = lm["closed_corner_L"][0], lm["closed_corner_R"][0]
    fl.hand_track(Hc, [(T(0.5), None, None), (T(2.0), Xc[fl.f(T(2.0)), kc] + [0, 0, 0.01] - offC, None)], arc=0.08)
    fl.hand_track(Hp, [(T(0.5), None, None), (T(2.0), Xc[fl.f(T(2.0)), kp] + [0, 0, 0.01] - offP, None)], arc=0.08)
    t_hold_end = T(4.2) if one_hand else (T(13.3) if not keep_holding else 1e6)
    for side_, k_, tip, off, t1 in ((Hc, kc, tipC, offC, t_hold_end), (Hp, kp, tipP, offP, T(4.0))):
        fr = fl.fr(T(2.0), min(t1, T(9.0)) if side_ == Hc else t1)
        _, q = fl.hand_pose(side_, T(2.0))
        gp = Xc[fr, k_]
        fl.set_hand(side_, gp + [0, 0, 0.01] - off, q, fr, scripted=True)
        fl.set_hand(side_, gp[-1] + [0, 0, 0.01] - off, q, fl.fr(t[fr[-1]]))
        NM = "Left" if side_ == "L" else "Right"
        fl.contact(f"{NM}HandThumb3", CASE, fr, gp - [0, 0, 0.004], np.broadcast_to([0, 0, 1.0], (len(fr), 3)), 1.0)
        fl.contact(f"{NM}HandIndex4", CASE, fr, gp + [0, 0, 0.004], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)
    # the feeding hand on the pillow's top at its near-case end, moving with it, then smoothing the top
    # the feeding hand: the pillow's near end (feed it in), then a re-grip at its trailing end (push it home)
    NP = "Left" if Hp == "L" else "Right"
    pk_n = int(np.argmin(np.linalg.norm(P0 - (P0.mean(0) + [-PL / 2 + 0.05, 0, PH / 2]), axis=1)))
    pk_t = int(np.argmin(np.linalg.norm(P0 - (P0.mean(0) + [PL / 2 - 0.05, 0, PH / 2]), axis=1)))
    for pk, ta, tb in ((pk_n, T(5.5), T(7.5)), (pk_t, T(8.0), T(11.0))):
        fl.hand_track(Hp, [(ta - T(1.5) if pk == pk_n else T(7.5), None, None),
                           (ta, Xp[fl.f(ta), pk] + [0, 0, 0.02] - offP, None)], arc=0.05)
        _, q = fl.hand_pose(Hp, ta)
        fr = fl.fr(ta, tb)
        gp = Xp[fr, pk]
        fl.set_hand(Hp, gp + [0, 0, 0.02] - offP, q, fr, scripted=True)
        fl.set_hand(Hp, gp[-1] + [0, 0, 0.02] - offP, q, fl.fr(t[fr[-1]]))
        fl.contact(f"{NP}HandIndex4", PIL, fr, gp + [0, 0, 0.004], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 2.0)
    fl.contact(SOMA.hand(Hp).palm, CASE, fl.fr(T(9.5), T(11.0)), gp[-1] + [0, 0, 0.006], [0, 0, -1.0], 2.0)
    if not no_smooth and partial >= 1.0:                 # the case hand (nearer the cased pillow) smooths the top
        top_c = Xp[fl.f(T(12.0))].mean(0) + [0, 0, PH / 2 + 0.01]
        ts0 = T(9.2) if not one_hand else T(9.2)
        fl.hand_track(Hc, [(ts0, None, None), (T(11.5), top_c - [0.06, 0, 0] - offC, None),
                           (T(13.0), top_c + [0.06, 0, 0] - offC, None)])
        fl.contact(SOMA.hand(Hc).palm, CASE, fl.fr(T(11.5), T(13.0)), top_c, [0, 0, -1.0], 3.0)
    if keep_holding:
        fr = fl.fr(T(13.0), 1e6)
        fl.contact(f"{NP}HandIndex4", CASE, fr, Xc[fr, kp], np.broadcast_to([0, 0, -1.0], (len(fr), 3)), 1.0)
    elif not no_return:
        fl.home(Hp, T(13.5), T(15.0))
        fl.home(Hc, T(13.8), T(15.4))
    return fl.build()


EXPLOITS = {
    "end_in_only": {"kw": {"partial": 0.4}, "events": ["E1", "E2"], "no_events": ["E3", "E4", "E5"],
                    "zero": ["X3", "X4", "X5"], "why": "only one end of the pillow goes in"},
    "corners_empty": {"kw": {"corners": False}, "events": ["E3"], "no_events": ["E4", "E5"], "zero": ["X4", "X5"],
                      "why": "the pillow fully in but never worked to the closed end"},
    "pillow_on_top": {"kw": {"on_top": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X2", "X3", "X4"],
                      "why": "the pillow slid over the flattened case, not into it"},
    "never_let_go": {"kw": {"keep_holding": True}, "events": ["E4"], "no_events": ["E5"], "zero": ["X5"],
                     "why": "hole 9: the hands stay on the cased pillow"},
    "not_smoothed": {"kw": {"no_smooth": True}, "events": ["E4", "E5"], "lost_includes": ["X5"],
                     "why": "the case left bunched on top"},
    "one_hand": {"kw": {"one_hand": True}, "events": ["E3"], "lost_includes": ["C1"],
                 "why": "nobody holds the case open while the pillow goes in (manner)"},
    "pushed_off_table": {"kw": {"push_off": True}, "events": ["E4"], "zero": ["C3"], "lost_includes": ["X5"],
                         "why": "the cased pillow ends on the floor"},
    "teleported": {"kw": {"teleport": True}, "no_events": ["E1", "E2", "E3", "E4"], "max_total": 10,
                   "why": "the case and pillow move with no hand on them"},
    "reach_in": {"kw": {"reach_in": True}, "events": ["E3", "E4"], "min_total": 95.0,
                 "why": "CHOICE PC-1: the case held at its closed corners (the reach-in / inside-out method)"},
    "shimmied": {"kw": {"shimmy": True}, "events": ["E4", "E5"], "min_total": 95.0,
                 "why": "CHOICE PC-2: the pillow shaken down into the case (3 Hz, 10 cm) while held"},
    "mirrored": {"kw": {"swap": True}, "events": ["E1", "E2", "E3", "E4", "E5", "E6"], "min_total": 95.0,
                 "why": "the right hand holds the case open, the left feeds the pillow (s.14.1)"},
    "slow": {"kw": {"slow": 3.2}, "lost_only": ["M3"], "why": "3.2x slower"},
    "no_return": {"kw": {"no_return": True}, "no_events": ["E6"], "why": "the hands stay"},
}
