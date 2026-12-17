"""zip_jacket synthetic logs (no simulator; pending_physics): the planned zipper as object frames (zip_box, zip_slider,
zip_pin) and tooth chains (extra/zip_box_teeth, extra/zip_pin_teeth), the hands as ClothLog keyframes with pinch
contacts. The ideal: the right hand steadies the box while the left brings the pin over and seats it; the left hand
then holds the bottom while the right pinches the slider's pull tab and pulls it to the collar in one stroke; both let
go and return. Geometry only (taskkit cloth_fakes.ClothLog)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.taskkit import cloth_fakes as CF

HERE = Path(__file__).resolve().parent
K_TEETH, PITCH = 41, 0.01            # a 0.40 m separating zipper, 1 cm per tooth pair (planned builder's chain)
# the zipper runs across the table, hem (box end) on the person's left, collar on the right (layout v2; feasibility s.1)
O_BOX = np.array([-0.20, 0.215, 0.745])      # box-tape tooth 0 (at the hem), on the jacket lying on the table
U = np.array([1.0, 0.0, 0.0])                # up the zipper (hem -> collar)
V = np.array([0.0, 1.0, 0.0])                # from the box tape toward the pin tape
OPEN, JOIN = 0.07, 0.004                     # pin-tape offset when open / when joined (4 mm from its partner)
Q_ZIP = np.array([np.cos(-np.pi / 4), 0.0, 0.0, np.sin(-np.pi / 4)])   # part frames: local +y = U, local -x = V
SEAT = np.array([-0.0035, -0.002, 0.0])      # the pin cavity in the box frame (the pin's end seated here)
PIN_END = np.array([0.0, -0.0075, 0.0])      # the pin's bottom end in the pin frame (a 15 mm pin)


def at_zip(a, b, dz=0.0):
    return O_BOX + a * U + b * V + [0, 0, dz]


def loc2world(L):                            # the part frame's local vector in world (local y -> U, local x -> -V)
    return L[1] * U - L[0] * V + [0, 0, L[2]]


BOX0 = at_zip(-0.008, 0.0, 0.001)
PIN0 = at_zip(-0.0025, OPEN, 0.001)
PIN_SEATED = BOX0 + loc2world(SEAT - PIN_END)
SL0 = at_zip(0.006, 0.002, 0.003)
SL_TOP = at_zip(PITCH * (K_TEETH - 1) + 0.004, 0.002, 0.003)
OBJ = ["zip_box", "zip_slider", "zip_pin"]
ENTS = ["zip_tape_box", "zip_tape_pin", "jacket_left", "jacket_right", "table"]


def constants():
    return {"task": "zip_jacket", "table": {"top_z": 0.74},
            "objects": {"zipper": {"K": K_TEETH, "pitch": PITCH, "seat_local": SEAT.tolist(), "seat_tol": [0.002, 0.002, 0.003],
                                   "pin_end_local": PIN_END.tolist(), "length": PITCH * (K_TEETH - 1)},
                        "zip_box": {"entity": "zip_box"}, "zip_slider": {"entity": "zip_slider"},
                        "zip_pin": {"entity": "zip_pin"}}}


def _log(dur):
    return CF.ClothLog(dur, constants(), "seated", objects=OBJ, entities=ENTS, supports={"table": 0.74})


def _teeth_box(T, shift=None):
    A = np.repeat(np.stack([at_zip(PITCH * k, 0.0) for k in range(K_TEETH)])[None], T, 0)
    if shift is not None:
        A += shift[:, None, :]
    return A


def null_log(duration_s: float = 20.0):
    fl = _log(duration_s)
    for nm, p0 in (("zip_box", BOX0), ("zip_slider", SL0), ("zip_pin", PIN0)):
        fl.obj_keys(nm, [(0, p0)], [(0, Q_ZIP)])
    A = _teeth_box(fl.T)
    P = A + OPEN * V
    fl.set_extra("zip_box_teeth", A.reshape(fl.T, -1))
    fl.set_extra("zip_pin_teeth", P.reshape(fl.T, -1))
    return fl.build()


def success_log(*, pull_side: str = "R", pin_short: bool = False, no_pin: bool = False, teleport: bool = False,
                stop_at: float = 1.0, hold_bottom: bool = True, force: float = 2.0, release: bool = True,
                drag: float = 0.0, stop_go: bool = False, slow: float = 1.0, home: bool = True,
                duration_s: float | None = None, insert_squeeze: float = 0.0, yank_top: float = 0.0):
    s = float(slow)
    T = lambda x: x * s                                       # noqa: E731
    dur = duration_s or T(12.0) + (2.0 if stop_go else 0.0)
    fl = _log(dur)
    pin_side = "L" if pull_side == "R" else "R"
    g = 2.0 if stop_go else 0.0                               # the extra time the pauses take
    t_pull0, t_pull1 = T(4.4), T(8.0) + g
    # the pin: brought from its tape's open place to the box's cavity (or 6 mm short of it)
    seat = PIN_SEATED + (0.006 * U if pin_short else 0.0)
    pin_keys = [(0, PIN0), (T(2.3), PIN0), (T(3.5), seat)] if not no_pin else [(0, PIN0)]
    fl.obj_keys("zip_pin", pin_keys, [(0, Q_ZIP)])
    fl.obj_keys("zip_box", [(0, BOX0)], [(0, Q_ZIP)])
    # the slider: parked on the box, pulled to the top stop (or stopping short; optional pauses)
    top = SL0 + stop_at * (SL_TOP - SL0)
    if stop_go:
        sk = [(0, SL0), (t_pull0, SL0)]
        n = 4
        seg = (t_pull1 - t_pull0) / n
        for i in range(n):
            a = SL0 + (i / n) * (top - SL0)
            b = SL0 + ((i + 1) / n) * (top - SL0)
            sk += [(t_pull0 + i * seg + 0.5 * seg, b)] if i == 0 else [(t_pull0 + i * seg, a), (t_pull0 + i * seg + 0.5 * seg, b)]
        sk += [(t_pull1, top)]
    else:
        sk = [(0, SL0), (t_pull0, SL0), (t_pull1, top)]
    fl.obj_keys("zip_slider", sk, [(0, Q_ZIP)])
    shift = None
    if drag:                                                  # the whole jacket slides away during the pull
        sh = CF.keys_track(fl.t, [(0, np.zeros(3)), (t_pull0, np.zeros(3)), (t_pull1, drag * U)],
                           np.zeros(3), (3,))
        shift = sh
        for nm in OBJ:
            i = fl.objects.index(nm)
            fl.obj_pos[:, i] += sh
    A = _teeth_box(fl.T, shift)
    # pin-tape teeth: open, then joined behind the slider (only with the pin seated)
    P = A + OPEN * V
    ps = fl.obj_pos[:, fl.objects.index("zip_slider")]
    pp = fl.obj_pos[:, fl.objects.index("zip_pin")]
    seated_now = np.linalg.norm(pp - (PIN_SEATED + (0 if shift is None else shift)), axis=1) < 0.0015
    k_sl = np.argmin(np.linalg.norm(A - ps[:, None, :], axis=-1), axis=1)
    for f in range(fl.T):
        if seated_now[f] and not no_pin:
            P[f, :k_sl[f]] = A[f, :k_sl[f]] + JOIN * V
    fl.set_extra("zip_box_teeth", A.reshape(fl.T, -1))
    fl.set_extra("zip_pin_teeth", P.reshape(fl.T, -1))
    if teleport:                                             # the zipper closes by itself, hands never on it
        fl.hand_keys("R", [(0, None), (T(2.0), [0.15, 0.10, 0.85]), (T(5.0), None)])
        return fl.build()
    # hands: the pin hand fetches the pin and seats it, then holds the bottom; the pull hand steadies the box, then pulls
    pin_trk = fl.obj_pos[:, fl.objects.index("zip_pin")].copy()
    box_trk = fl.obj_pos[:, fl.objects.index("zip_box")].copy()
    tab = ps - 0.012 * U + [0, 0, 0.004]                      # the slider's pull tab, just hem-side of the slider

    def palm(side, P):                                        # the palm for a thumb-index pinch at P (as ClothLog.pinch)
        sx = 1.0 if side == "R" else -1.0
        o = CF._R_OFF["Index4"]
        return np.asarray(P, float) - np.array([o[0] * sx, o[1], o[2]]) - [0, 0, 0.005]

    def at(trk, t):
        return trk[min(int(round(t * fl.hz)), fl.T - 1)]

    hold_end = T(6.2) + g
    pk = [(0, None), (T(2.0), palm(pin_side, at(pin_trk, T(2.0)))), (T(2.3), palm(pin_side, at(pin_trk, T(2.3)))),
          (T(3.5), palm(pin_side, at(pin_trk, T(3.5)))), (T(3.7), palm(pin_side, at(pin_trk, T(3.7))))]
    t_free = T(3.7)
    if hold_bottom:
        pk += [(T(3.9), palm(pin_side, at(box_trk, T(3.9)))), (hold_end, palm(pin_side, at(box_trk, hold_end)))]
        t_free = hold_end
    if home:
        pk += [(t_free + T(1.8), None)]
    fl.hand_keys(pin_side, pk)
    fl.pinch(pin_side, "zip_pin", T(2.0), T(3.7), point=pin_trk, force=2.0, move_hand=False)
    if hold_bottom:
        fl.pinch(pin_side, "zip_box", T(3.9), hold_end, point=box_trk, force=2.0, move_hand=False)
    rel = min(t_pull1 + T(0.3), dur) if release else dur
    qk = [(0, None), (T(2.1), palm(pull_side, at(box_trk, T(2.1)))), (T(3.8), palm(pull_side, at(box_trk, T(3.8)))),
          (T(4.2), palm(pull_side, at(tab, T(4.2))))]
    qk += [(t, palm(pull_side, at(tab, t))) for t, _ in sk if t >= t_pull0]
    qk += [(rel, palm(pull_side, at(tab, rel)))]
    if release and home:
        qk += [(rel + T(1.8), None)]
    fl.hand_keys(pull_side, qk)
    fl.pinch(pull_side, "zip_box", T(2.2), T(3.8), point=box_trk, force=2.0, move_hand=False)
    if insert_squeeze:        # CHOICE ZJ-1: the box hand's thumb also squeezes the slider resting on the box at insertion
        fl.pinch(pull_side, "zip_slider", T(2.2), T(3.8), point=tab, force=insert_squeeze, move_hand=False)
    fl.pinch(pull_side, "zip_slider", T(4.2), rel if release else dur + 1.0, point=tab, force=force, move_hand=False)
    if yank_top:              # CHOICE ZJ-Q2 (hole 24): a yank on the tab at the top stop, ~0.4 s after zipped, still pinched
        fr = fl.fr(T(7.7), T(7.85))
        Sd = "Right" if pull_side == "R" else "Left"
        fl.contact(f"{Sd}HandIndex4", "zip_slider", fr, tab[fr], [0, 0, 1.0], yank_top)
    return fl.build()


EXPLOITS = {
    "pin_short": {"kw": {"pin_short": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "X3"],
                  "why": "the pin stops 6 mm short of the box's cavity; the slider then zips nothing"},
    "slider_without_pin": {"kw": {"no_pin": True}, "no_events": ["E2", "E3", "E4"], "zero": ["X1", "X2", "X3"],
                           "why": "the slider is pulled to the collar with the pin never inserted (no tooth joins)"},
    "teleport": {"kw": {"teleport": True}, "no_events": ["E2", "E3", "E4"], "max_total": 6.0,
                 "why": "the pin seats and the zipper closes with no hand on it"},
    "stops_at_60": {"kw": {"stop_at": 0.6}, "no_events": ["E4", "E5", "E6"], "events": ["E2", "E3"],
                    "why": "the slider stops 16 cm below the collar"},
    "bottom_not_held": {"kw": {"hold_bottom": False}, "lost_only": ["C1"],
                        "why": "the other hand lets go of the bottom as the pull starts (ADL: hold the bottom steady)"},
    "yanked": {"kw": {"force": 16.0}, "lost_only": ["C4"], "why": "the slider pulled with ~32 N"},
    "firm_tab_pinch": {"kw": {"force": 9.0}, "lost_only": [],
                       "why": "CHOICE ZJ-1: a person-like 9 N-per-digit pinch on the tab (18 N summed) costs nothing"},
    "squeeze_at_insertion": {"kw": {"insert_squeeze": 12.0}, "lost_only": [],
                             "why": "CHOICE ZJ-1: the box hand squeezes the slider at 24 N while the pin goes in"},
    "never_released": {"kw": {"release": False}, "no_events": ["E5", "E6"], "zero": ["C5"],
                       "why": "the hand keeps holding the slider at the collar"},
    "jacket_dragged": {"kw": {"drag": 0.20}, "zero": ["X4"],
                       "why": "the jacket slides 20 cm away with the slider (zipped, but not held in place)"},
    "stop_go": {"kw": {"stop_go": True}, "lost_only": ["M5"], "why": "the slider pulled in four jerks with pauses"},
    "yank_at_top": {"kw": {"yank_top": 40.0}, "lost_only": ["C4"],
                    "why": "CHOICE ZJ-Q2 (hole 24): a 40 N yank on the tab 0.37-0.52 s after zipped (E4), still pinched (C4 full before)"},
    "slow": {"kw": {"slow": 3.0}, "lost_only": ["M3"], "why": "the same zipping 3x slower"},
    "no_return": {"kw": {"home": False}, "no_events": ["E6"], "why": "the hands stay at the zipper's end positions"},
    "mirrored_hands": {"kw": {"pull_side": "L"}, "min_total": 95.0,
                       "why": "the left hand pulls the slider, the right holds the bottom (either hand)"},
}
