"""take_out_sweater synthetic logs (no simulator; pending_physics): the drawer's extension as extra/drawer_q, the folded
sweater as a vertex stack (a 0.60 x 0.63 m panel folded twice) riding in the drawer, lifted out and laid on top.
Geometry only (taskkit.cloth_fakes.ClothLog)."""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.taskkit import cloth_fakes as CF  # noqa: E402

NX, NY = 21, 22
TOP_Z = 0.90
OPEN_Q = 0.28
HANDLE0 = np.array([0.12, 0.167, 0.82])
IN_POS = np.array([0.12, 0.3765, 0.766])     # centred in the box interior (y 0.20-0.553, floor 0.766: the measured box interior)
TOP_POS = np.array([0.12, 0.37, TOP_Z + 0.003])


def constants():
    return {"task": "take_out_sweater",
            "table": {"entity": "table", "z_top": 0.74, "polygon": [[-0.6, 0], [0.6, 0], [0.6, 0.8], [-0.6, 0.8]]},
            "objects": {
                "drawer": {"entity": "drawer", "kind": "fixture", "fixture": "drawer",
                           "moving": {"entity": "drawer_drawer"},
                           "mount": {"entity": "drawer_mount",
                                     "box_world": {"centre": [0.12, 0.40, 0.82], "half": [0.21, 0.20, 0.08]}},
                           "parts": ["drawer_drawer", "drawer_mount"], "joint": {"name": "drawer_slide"}},
                "sweater": {"kind": "cloth", "entity": "sweater", "flex": "sweater", "topology": "grid",
                            "grid": [NX, NY], "rest_size": [0.60, 0.63], "spacing": 0.03, "mass": 0.35,
                            "thickness": 0.003, "landmarks": {"c00": 0}}}}


def _stack(flap_open_deg: float = 0.0) -> np.ndarray:
    V = CF.grid_flat(NX, NY, 0.60, 0.63, [0, 0], 0.0015)
    V = CF.fold(V, [0, 0, 0], [1, 0, 0], math.pi, +1, lift=0.003)
    return CF.fold(V, [0, 0, 0], [0, 1, 0], math.pi + math.radians(flap_open_deg), -1, lift=0.003)   # + = stops short, above the stack


def folded(pos, flap_open_deg: float = 0.0) -> np.ndarray:
    """flap_open_deg: the second fold left open by that angle (CHOICE 6 fake: the fold starting to open)."""
    V0 = _stack()
    V = _stack(flap_open_deg) if flap_open_deg else V0
    c = V0.mean(0)
    V = V - [c[0], c[1], V0[:, 2].min()]
    return V + pos


def _log(dur):
    return CF.ClothLog(dur, constants(), "standing", entities=["sweater", "drawer", "drawer_drawer", "drawer_mount", "table"],
                       supports={})


def null_log(duration_s: float = 15.0):
    fl = _log(duration_s)
    fl.cloth_set("sweater", np.repeat(folded(IN_POS)[None], fl.T, 0))
    fl.set_extra("drawer_q", 0.0)
    return fl.build()


def success_log(*, crumple: float = 0.0, flap_open_deg: float = 0.0, gather: float = 0.0, no_close: bool = False, one_hand: bool = False, slam: bool = False,
                by_box: bool = False, slow: float = 1.0, no_return: bool = False, knock_off: bool = False,
                overhang: float = 0.0, forearm_close: bool = False, left_brief: bool = False, handle_tap: bool = False,
                duration_s: float | None = None, close_first: bool = False, close_inside: bool = False):
    s = float(slow)
    T = lambda x: x * s                                       # noqa: E731
    dur = duration_s or T(14.5)
    fl = _log(dur)
    Vin = folded(IN_POS)
    Vout = Vin - [0, OPEN_Q, 0]
    Vup = Vout + [0, 0, 0.22]
    Vtop = folded(TOP_POS + [overhang + 0.065 if overhang else 0.0, 0, 0])   # overhang: its +x edge past the top
    if flap_open_deg:
        Vtop = folded(TOP_POS, flap_open_deg)
    if gather:                                               # sides gathered inward by that share, ridges 5.5 cm up
        xc = Vtop[:, 0].mean()
        u = (Vtop[:, 0] - xc) / 0.15
        Vtop = Vtop + np.c_[-gather * (Vtop[:, 0] - xc), 0 * u, 0.055 * u ** 2]
    if crumple:                                              # True = 3 cm vertex noise (the scrambled heap); a float = that sigma
        rng = np.random.default_rng(5)
        Vtop = Vtop + rng.normal(0, 0.03 if crumple is True else float(crumple), Vtop.shape) * [1, 1, 0.2]
        Vtop[:, 2] = np.maximum(Vtop[:, 2], TOP_Z + 0.002)
        Vtop[:, :2] = np.clip(Vtop[:, :2], [-0.08, 0.21], [0.32, 0.59])
    keys = [(0, Vin), (T(2.0), Vin), (T(3.5), Vout), (T(5.0), Vout), (T(6.5), Vup),
            (T(7.5), Vtop + [0, 0, 0.02]), (T(8.0), Vtop)]
    if close_first:                                          # v7: R closes the drawer while L holds it up, then the lay
        keys = keys[:5] + [(T(9.0), Vup), (T(10.0), Vtop + [0, 0, 0.02]), (T(10.5), Vtop)]
    if close_inside:                                         # held in the drawer but never lifted; the drawer is pushed shut on it
        keys = [(0, Vin), (T(2.0), Vin), (T(3.5), Vout), (T(8.9), Vout), (T(10.4), Vin)]
    if knock_off:                                            # laid on top, later knocked onto the table beside the chest
        Vtab = folded(np.array([-0.30, 0.30, 0.741]))
        keys += [(T(11.0), Vtop), (T(11.6), Vtab), (dur, Vtab)]
    else:
        keys += [(dur, Vtop)]
    fl.cloth_keys("sweater", keys)
    t_close = T(9.2)
    qk = [(0, 0.0), (T(2.0), 0.0), (T(3.5), OPEN_Q), (T(8.9), OPEN_Q)]
    if close_first:
        qk, t_close = [(0, 0.0), (T(2.0), 0.0), (T(3.5), OPEN_Q), (T(7.2), OPEN_Q), (T(8.7), 0.0)], None
    elif not no_close:
        qk += [(t_close, 0.0) if slam else (T(10.4), 0.0)]
    fl.extra_keys("drawer_q", qk)
    q = fl.extra["drawer_q"]
    handle = HANDLE0 - np.outer(q, [0, 1, 0])
    og = np.array([0.0, 0.10, -0.02])
    sideR, sideL = np.array([0.16, 0.0, 0.03]), np.array([-0.16, 0.0, 0.03])
    ctr = lambda t: fl.vertex("sweater", np.arange(NX * NY))[min(int(round(t * fl.hz)), fl.T - 1)]  # noqa: E731
    rk = [(0, None), (T(1.9), handle[fl.fr(T(1.9))[0]] - og), (T(3.5), handle[fl.fr(T(3.5))[0]] - og),
          (T(4.4), ctr(T(5.0)) + sideR), (T(5.0), ctr(T(5.0)) + sideR), (T(6.5), ctr(T(6.5)) + sideR),
          (T(8.0), ctr(T(8.0)) + sideR + [0, 0, 0.03])]
    if close_first:
        rk = rk[:-1] + [(T(7.2), handle[fl.fr(T(7.2))[0]] - og), (T(8.7), handle[fl.fr(T(8.7))[0]] - og),
                        (T(9.5), ctr(T(9.5)) + sideR), (T(10.5), ctr(T(10.5)) + sideR + [0, 0, 0.03])]
    elif not no_close:
        rk += [(T(8.9), handle[fl.fr(T(8.9))[0]] - og), (T(10.4), handle[fl.fr(T(10.4))[0]] - og)]
    if not no_return:
        rk += [(T(12.4), None)]
    fl.hand_keys("R", rk)
    if not one_hand:
        lk = [(0, None), (T(4.4), ctr(T(5.0)) + sideL), (T(5.0), ctr(T(5.0)) + sideL), (T(6.5), ctr(T(6.5)) + sideL),
              (T(8.0), ctr(T(8.0)) + sideL + [0, 0, 0.03])]
        if close_first:
            lk = lk[:-1] + [(T(9.0), ctr(T(9.0)) + sideL), (T(10.5), ctr(T(10.5)) + sideL + [0, 0, 0.03])]
        if not no_return:
            lk += [(T(12.0) if close_first else T(10.0), None)]
        fl.hand_keys("L", lk)
    # contacts: handle pull, sweater holds (thumb + fingers on the stack's sides), push closed
    fr = fl.fr(T(2.0), T(3.5))
    ent_pull = "drawer_drawer" if (by_box or handle_tap) else "drawer"
    for link in ("RightHandIndex4", "RightHandMiddle4", "RightHandRing4"):
        if handle_tap:                                       # a 0.1 s tap on the handle, then pulled by the box
            ft = fl.fr(T(1.9), T(2.0))
            fl.contact(link, "drawer", ft, handle[ft], [0, -1.0, 0], 3.0)
        fl.contact(link, ent_pull, fr, handle[fr], [0, -1.0, 0], 3.0)
    side_k = (NX - 1) * NY + NY // 2
    gR = T(6.0) if close_inside else T(6.6) if close_first else T(7.6)
    fl.gather("R", "sweater", T(5.0), gR, vertex=side_k, move_hand=False)
    if close_first:
        fl.gather("R", "sweater", T(9.5), T(10.1), vertex=side_k, move_hand=False)
    if not one_hand:
        gL = T(6.0) if close_inside else T(10.1) if close_first else T(5.06) if left_brief else T(7.6)
        fl.gather("L", "sweater", T(5.0), gL, vertex=NY // 2, move_hand=False)
    if close_first:
        fr = fl.fr(T(7.2), T(8.7))
        fl.contact("RightHand", "drawer_drawer", fr, handle[fr] + [0, 0.02, 0], [0, 1.0, 0], 8.0)
    elif not no_close:
        fr = fl.fr(T(8.9), t_close if slam else T(10.4))
        fl.contact("RightForeArm" if forearm_close else "RightHand", "drawer_drawer", fr, handle[fr] + [0, 0.02, 0],
                   [0, 1.0, 0], 8.0)
    return fl.build()


EXPLOITS = {
    "crumpled_on_top": {"kw": {"crumple": True}, "zero": ["X4"], "events": ["E5"],
                        "why": "laid on top but no longer folded (shape scrambled)"},
    # CHOICE 6 (2026-11-24): KEEP_RMSD_M 2.5 -> 3.5 cm. `gathered_but_folded` must now keep X4; `crumpled_on_top` (RMS 4.1 cm)
    # must still lose it. (A fold standing open 30 deg, success_log(flap_open_deg=30): RMS 4.7 cm, and too high for E5.)
    "gathered_but_folded": {"kw": {"gather": 0.15}, "events": ["E5"], "lost_only": [],
                            "why": "laid on top folded, sides gathered 15 % with 5.5 cm ridges (RMS ~3 cm: lost X4 at 2.5 cm)"},
    "drawer_left_open": {"kw": {"no_close": True}, "no_events": ["E6", "E7"], "zero": ["X5", "C4"],
                         "why": "the drawer is not closed"},
    "one_hand": {"kw": {"one_hand": True}, "lost_only": ["C2"], "why": "one hand lifts the sweater"},
    "slam": {"kw": {"slam": True}, "lost_only": ["C4"], "why": "the drawer is slammed shut (~1.7 m/s)"},
    "pulled_by_box": {"kw": {"by_box": True}, "lost_only": ["C1"], "why": "opened by gripping the drawer box, not the handle"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M3"], "why": "3x slower"},
    # CHOICE 1-5 (source/rubric.md section 9)
    "knocked_off_after": {"kw": {"knock_off": True}, "events": ["E5"], "zero": ["X4"],
                          "lost_only": {"X3": 7.0, "X4": 12.0}, "why": "laid on top, then knocked onto the table"},
    "overhang_half_cm": {"kw": {"overhang": 0.005}, "events": ["E5"], "lost_only": [],
                         "why": "laid on top with a 0.5 cm overhang past the top's edge"},
    "forearm_close": {"kw": {"forearm_close": True}, "events": ["E6"], "lost_only": ["C3"],
                      "why": "the drawer pushed shut with the forearm (outcome kept, C3 charges it)"},
    "left_hand_brief": {"kw": {"left_brief": True}, "lost_only": ["C2"],
                        "why": "the left hand touches the stack for 0.06 s only (a one-hand lift)"},
    "handle_tap_then_box": {"kw": {"handle_tap": True}, "lost_only": ["C1"],
                            "why": "a 0.1 s tap on the handle, then pulled open by the box"},
    "close_first": {"kw": {"close_first": True}, "events": ["E5", "E6", "E7"], "lost_only": [],
                    "why": "v7: R closes the drawer while L holds the lifted sweater, then both lay it"},
    "closed_with_sweater_inside": {"kw": {"close_inside": True}, "no_events": ["E4", "E5", "E6", "E7"], "zero": ["X5"],
                                   "why": "held but never lifted out; the drawer pushed shut on it"},
    "no_return": {"kw": {"no_return": True}, "lost_only": ["M6", "M1", "M2", "M4", "C3"], "why": "hands stay up"},
}
