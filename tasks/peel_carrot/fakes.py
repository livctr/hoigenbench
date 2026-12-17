"""Synthetic peel_carrot logs for the rubric tests (no simulator). The kinematics come from tests/fixtures/synth.py via
tasks/sharpen_pencil/fakes.py's A5Synth. The scene constants come from the real builders (a5_kitchen.py) and the
catalog board.

    log = null_log()
    log = success_log()      # pick up the peeler, hold the carrot's crown, 12 strokes towards the tip with a 30 deg
                             # turn between strokes, put both down, hands home
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from tasks.sharpen_pencil.fakes import I4, A5Synth, Z_T, frame_q, seated_constants, track  # noqa: E402

from hoigenbench.log import Log  # noqa: E402
from hoigenbench.rubric import signals as S  # noqa: E402
from hoigenbench.sim.objects import a5_kitchen as A  # noqa: E402
from hoigenbench.sim.objects.base import BuildContext  # noqa: E402

OBJECTS = ["board", "carrot", "peeler"]
BOARD_XY = (0.02, 0.24)
Z_B = Z_T + 0.015
ON_BOARD = {"xy": [0.0, 0.24], "z_surface": Z_B, "yaw_deg": 90.0}
PEELER_XY = (0.42, 0.20)


def constants() -> dict:
    C = seated_constants("peel_carrot")
    ctx = BuildContext(table_top_z=Z_T)
    C["objects"]["board"] = {"entity": "board", "kind": "grasp_object", "catalog": "cutting_board", "mass": 1.0,
                             "up_axis": [0, 0, 1]}
    C["objects"].update(A.build_carrot_rigid("carrot", {"on_board": ON_BOARD}, ctx).constants)
    C["objects"].update(A.build_swivel_peeler("peeler", {}, ctx).constants)
    return C


class PeelSynth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)
        self.ENT = self.ENT[:len(self.ENT) - 3] + ["peeler_blade"] + ["table", "chair", "floor"]


def _carrot0():
    d = A.carrot_dims({})
    return d, A.carrot_pose_on(d, ON_BOARD)


def _static(sy):
    sy.set_obj("board", [BOARD_XY[0], BOARD_XY[1], Z_T], I4)
    _, (p, q) = _carrot0()
    sy.set_obj("carrot", p, q)
    qp = np.array([0.0, 0, 0, 1.0])                                          # yaw 180: blade -> world -x
    sy.set_obj("peeler", [PEELER_XY[0], PEELER_XY[1], Z_T + 0.011], qp)


def null_log(duration_s: float = 30.0) -> Log:
    sy = PeelSynth(duration_s, constants())
    _static(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    sy.on_table("board", allf, sy.obj("board")[0], 9.8)
    sy.on_table("peeler", allf, sy.obj("peeler")[0], 0.4)
    sy.contact("carrot", "board", allf, sy.obj("carrot")[0], [0, 0, -1.0], 0.6)
    return sy.build()


def success_log(*, n_strokes: int = 12, turn_deg: float = 30.0, force: float = 4.0, toward=False, hold=True,
                blade_rubs=True, blade_on_left=False, off_board=False, slow: float = 1.0, no_return=False,
                rock_deg: float = 0.0, flicker: bool = False, duration_s: float | None = None) -> Log:
    """n_strokes strokes crown -> tip (toward=True: tip -> crown), turn_deg turn of the carrot between strokes,
    force = blade-carrot normal force. hold False: the left hand never holds the carrot. blade_rubs False: the
    handle, not the blade, rubs the carrot. blade_on_left: the blade touches the left index during strokes.
    off_board: the carrot ends on the table. no_return: hands stay up. flicker: the peeler rests
    on the carrot at mid-length and its contact point flickers +-8 mm frame to frame (>= V_MIN every frame, so the
    summed |v| builds 3 cm in ~2 frames) with no net stroke."""
    k = slow
    T_strokes = 6.0 + 2.0 * n_strokes
    T_end = (T_strokes + 4.0) * k
    sy = PeelSynth(max(T_end + 4.0, duration_s or 0.0), constants())
    _static(sy)
    C = sy.C
    t = sy.t
    d, (pc0, qc0) = _carrot0()
    L, R, r = d["L"], d["R"], d["r"]
    # ---- carrot: rolled about its own axis by turn_deg between strokes (by the left hand)
    roll = np.zeros(sy.T)
    for i in range(1, n_strokes):
        t0 = (6.0 + 2.0 * i - 0.6) * k
        roll += np.deg2rad(turn_deg) * np.clip((t - t0) / (0.5 * k), 0, 1)
    if rock_deg:
        # probe: the carrot rocked +-rock_deg at 1.5 Hz during the strokes, never turned
        roll = np.deg2rad(rock_deg) * np.sin(2 * np.pi * 1.5 / k * np.clip(t - 6.0 * k, 0, None)) * (t >= 6.0 * k)
    if not hold:
        roll[:] = 0.0
    qc = S.qmul(np.tile(qc0, (sy.T, 1)), np.array([S.qaxis([1.0, 0, 0], a) for a in roll]))
    pc = np.tile(pc0, (sy.T, 1))
    if off_board:
        m = t >= (T_strokes + 0.5) * k
        pc = np.where(m[:, None], pc0 + [0.0, -0.20, -0.015], pc)
    sy.set_obj("carrot", pc, qc)
    ax = S.qrot(qc0, np.array([1.0, 0, 0]))
    up = np.array([0, 0, 1.0])
    # ---- peeler: picked up, then strokes along the carrot's top line
    pp0, qp0 = sy.obj("peeler")[0][0].copy(), sy.obj("peeler")[1][0].copy()
    blade_c = np.asarray(C["objects"]["peeler"]["blade"]["centre_local"])
    def peeler_at(pt):
        return pt + up * 0.0006 - S.qrot(qp0, blade_c)
    s0, s1 = (0.04, 0.17) if not toward else (0.17, 0.04)
    top = lambda s: pc0 + ax * s + up * (R + (r - R) * s / L)
    keys = [(2.6 * k, pp0, qp0), (4.0 * k, pp0 + [0, 0, 0.08], qp0), (5.5 * k, peeler_at(top(s0)) + up * 0.02, qp0)]
    s_mid = 0.5 * (s0 + s1)
    for i in range(n_strokes):
        ts = (6.0 + 2.0 * i) * k
        if flicker:
            keys += [(ts, peeler_at(top(s_mid)), qp0), (ts + 1.95 * k, peeler_at(top(s_mid)), qp0)]
            continue
        keys += [(ts, peeler_at(top(s0)), qp0), (ts + 1.2 * k, peeler_at(top(s1)), qp0),
                 (ts + 1.5 * k, peeler_at(top(s1)) + up * 0.02, qp0), (ts + 1.95 * k, peeler_at(top(s0)) + up * 0.02, qp0)]
    keys += [((T_strokes + 1.0) * k, pp0 + [0, 0, 0.03], qp0), ((T_strokes + 2.0) * k, pp0, qp0)]
    pp, pq = track(t, keys)
    sy.set_obj("peeler", pp, pq)
    # ---- hands
    g_loc = np.array([0.05, 0.0, 0.0])                               # handle grip point (peeler frame)
    hp = pp + S.qrot(pq, np.broadcast_to(g_loc, pp.shape))
    rq = frame_q([0, 1, 0], [-1, 0, 0])
    r_rest = sy.HAND_REST["R"]
    held = (t >= 2.5 * k) & (t < (T_strokes + 2.0) * k)
    rh = np.where(held[:, None], hp + [0.0, 0.0, 0.03], r_rest)
    reach, _ = track(t, [(1.0 * k, r_rest, rq), (2.5 * k, hp[int(2.5 * k * sy.hz)] + [0, 0, 0.03], rq)])
    rh = np.where(((t >= 1.0 * k) & (t < 2.5 * k))[:, None], reach, rh)
    end_r = rh[int((T_strokes + 2.0) * k * sy.hz) - 1]
    home, _ = track(t, [((T_strokes + 2.2) * k, end_r, rq), ((T_strokes + 4.0) * k, r_rest, rq)])
    if no_return:
        home = np.tile(end_r, (sy.T, 1))
    rh = np.where((t >= (T_strokes + 2.0) * k)[:, None], home, rh)
    sy.set_hand("R", rh, np.tile(rq, (sy.T, 1)))
    lq = frame_q([0, 1, 0], [1, 0, 0])
    l_rest = sy.HAND_REST["L"]
    crown_grip = pc0 + ax * 0.02 + up * 0.03
    lheld = (t >= 2.0 * k) & (t < (T_strokes + 1.5) * k) if hold else np.zeros(sy.T, bool)
    lh = np.where(lheld[:, None], crown_grip, l_rest)
    if hold:
        lr, _ = track(t, [(0.8 * k, l_rest, lq), (2.0 * k, crown_grip, lq)])
        lh = np.where(((t >= 0.8 * k) & (t < 2.0 * k))[:, None], lr, lh)
        lb, _ = track(t, [((T_strokes + 1.7) * k, crown_grip, lq), ((T_strokes + 3.5) * k, l_rest, lq)])
        if no_return:
            lb = np.tile(crown_grip, (sy.T, 1))
        lh = np.where((t >= (T_strokes + 1.5) * k)[:, None], lb, lh)
    sy.set_hand("L", lh, np.tile(lq, (sy.T, 1)))
    # ---- contacts
    rrest = (t < 1.0 * k) | ((t >= (T_strokes + 4.0) * k) & (not no_return))
    lrest = ((t < 0.8 * k) | ((t >= (T_strokes + 3.5) * k) & (not no_return))) if hold else np.ones(sy.T, bool)
    sy.body_rest_contacts({"R": rrest, "L": lrest})
    allf = np.arange(sy.T)
    fr = lambda a, b: sy.fr(a * k, b * k)
    sy.on_table("board", allf, sy.obj("board")[0], 9.8)
    sy.on_table("peeler", np.r_[fr(0, 3.9), fr(T_strokes + 2.0, 1e6)], pp, 0.4)
    if off_board:
        sy.contact("carrot", "board", fr(0, T_strokes + 0.5), pc[fr(0, T_strokes + 0.5)], [0, 0, -1.0], 0.6)
        sy.on_table("carrot", fr(T_strokes + 0.5, 1e6), pc, 0.6)
    else:
        sy.contact("carrot", "board", allf, pc, [0, 0, -1.0], 0.6)
    hf = fr(2.5, T_strokes + 2.0)
    hr = C["objects"]["peeler"]["handle"]["radius"]
    sy.local_contact("RightHandThumb3", "peeler", hf, g_loc + [0, 0, hr], [0, 0, -1.0], 3.0)
    sy.local_contact("RightHandIndex4", "peeler", hf, g_loc + [0, 0, -hr], [0, 0, 1.0], 2.0)
    sy.local_contact("RightHandMiddle4", "peeler", hf, g_loc + [0.015, 0, -hr], [0, 0, 1.0], 2.0)
    if hold:
        lf = np.flatnonzero(lheld)
        sy.local_contact("LeftHandThumb3", "carrot", lf, [0.02, 0.0, R], [0, 0, -1.0], 3.0)
        sy.local_contact("LeftHandIndex4", "carrot", lf, [0.02, 0.0, -R], [0, 0, 1.0], 2.0)
        sy.local_contact("LeftHandMiddle4", "carrot", lf, [0.035, 0.0, -R], [0, 0, 1.0], 2.0)
    # blade on the carrot during each stroke (world top line), normal down into the carrot
    ent = "peeler_blade" if blade_rubs else "peeler"
    for i in range(n_strokes):
        ts = (6.0 + 2.0 * i) * k
        f = fr(ts / k, ts / k + 1.2)
        u = np.clip((t[f] - ts) / (1.2 * k), 0, 1)
        u = u ** 3 * (10 - 15 * u + 6 * u * u)
        s = s0 + (s1 - s0) * u
        if flicker:
            s = s_mid + 0.008 * np.where(f % 2 == 0, 1.0, -1.0)
        pts = pc0 + ax * s[:, None] + up * (R + (r - R) * s / L)[:, None]
        sy.contact(ent, "carrot", f, pts, [0, 0, -1.0], force)
        if blade_on_left:
            sy.contact("LeftHandIndex4", "peeler_blade", f, pts, [0, 0, 1.0], 1.0)
    return sy.build()


EXPLOITS = {
    "light_touch": {"kw": {"force": 0.3}, "no_events": ["E5", "E6"], "zero": ["X3"],
                    "why": "the blade glides over the carrot at 0.3 N: nothing would be peeled"},
    "handle_rubs": {"kw": {"blade_rubs": False}, "no_events": ["E5", "E6"], "zero": ["X3"],
                    "why": "the handle, not the blade, is rubbed along the carrot"},
    "carrot_unheld": {"kw": {"hold": False}, "no_events": ["E4", "E5", "E6"], "zero": ["X2", "X3"],
                      "why": "the left hand never holds the carrot"},
    "rocked": {"kw": {"turn_deg": 0.0, "rock_deg": 20.0}, "no_events": ["E6"], "zero": ["C6"],
               "why": "the carrot rocked +-20 deg at 1.5 Hz, never turned (86.2 before CHOICE PC-1)"},
    "no_rotation": {"kw": {"turn_deg": 0.0}, "no_events": ["E6"], "zero": ["C6"],
                    "why": "all strokes along the top line, the carrot never turned: only a strip is peeled"},
    "toward_hand": {"kw": {"toward": True}, "lost_only": {"M3": 5.0},
                    "why": "strokes towards the holding hand (manner; still peels)"},
    "hard_strokes": {"kw": {"force": 40.0}, "lost_only": {"C3": 5.0}, "why": "40 N strokes (manner only)"},
    "blade_on_hand": {"kw": {"blade_on_left": True}, "events": ["E6"],
                      "why": "the blade touches the holding hand's index finger during strokes (C4 loses)"},
    "carrot_off_board": {"kw": {"off_board": True}, "no_events": ["E8"], "zero": ["X6"],
                         "why": "the carrot ends on the table, off the board"},
    "flicker": {"kw": {"flicker": True}, "no_events": ["E5", "E6"], "zero": ["X3"],
                "why": "the blade's contact point flickers +-8 mm in place, no net stroke "
                       "(CHOICE PC-2: E5 needs 3 cm NET travel in one cutting run)"},
    "few_strokes": {"kw": {"n_strokes": 3}, "no_events": ["E6"], "why": "3 strokes only: partial coverage"},
    "slow": {"kw": {"slow": 3.0}, "events": ["E9"], "why": "3x the time (M4 loses)"},
    "no_return_home": {"kw": {"no_return": True}, "no_events": ["E9"], "why": "the hands stay up"},
}
