"""Synthetic wipe_spill logs for the rubric tests (no simulator). Kinematics: tasks/sharpen_pencil/fakes.py's A5Synth;
the constants come from the real builders (a5_cleaning.py).

    log = null_log()
    log = success_log()     # bottle up and aimed, 2 sprays, bottle back, towel out of the dispenser, 6 wiping sweeps
                            # over the spill, towel dropped in the can, hand home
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
from hoigenbench.sim.objects import a5_cleaning as A  # noqa: E402
from hoigenbench.sim.objects.base import BuildContext  # noqa: E402

OBJECTS = ["bottle", "dispenser", "towel", "can"]
SPILL = np.array([0.0, 0.20, Z_T])
BOTTLE_XY, DISP_XY, CAN_XY = (0.17, 0.30), (0.35, 0.18), (0.45, -0.18)


def constants() -> dict:
    C = seated_constants("wipe_spill")
    ctx = BuildContext(table_top_z=Z_T)
    C["objects"].update(A.build_spill_zone("spill", {"radius": 0.06}, BuildContext(table_top_z=Z_T, pos=SPILL)).constants)
    C["objects"].update(A.build_spray_bottle_trigger("bottle", {}, ctx).constants)
    C["objects"].update(A.build_popup_towel_dispenser("dispenser", {}, ctx).constants)
    C["objects"].update(A.build_towel_pad("towel", {"in_slot": {"xy": list(DISP_XY), "slot_floor_z": 0.035}},
                                          ctx).constants)
    C["objects"].update(A.build_trash_can_open("can", {}, ctx).constants)
    return C


class WipeSynth(A5Synth):
    def __init__(self, duration_s, C):
        super().__init__(duration_s, C, OBJECTS)
        self.ENT = self.ENT[:-3] + ["bottle_trig", "table", "chair", "floor"]
        for k in ("bottle_trigger_q", "bottle_strokes"):
            self.extra[k] = np.zeros(self.T)


def qz(a):
    return np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])


def qy(a):
    return np.array([math.cos(a / 2), 0, math.sin(a / 2), 0])


def qx(a):
    return np.array([math.cos(a / 2), math.sin(a / 2), 0, 0])


Q_B0 = qz(math.pi / 2)                          # yaw 90: nozzle -> world +y
TOWEL_Z0 = Z_T + 0.035 + 0.045 + 0.0005


def _static(sy):
    sy.set_obj("bottle", [BOTTLE_XY[0], BOTTLE_XY[1], Z_T], Q_B0)
    sy.set_obj("dispenser", [DISP_XY[0], DISP_XY[1], Z_T], I4)
    sy.set_obj("towel", [DISP_XY[0], DISP_XY[1], TOWEL_Z0], I4)
    sy.set_obj("can", [CAN_XY[0], CAN_XY[1], 0.0], I4)


def null_log(duration_s: float = 30.0) -> Log:
    sy = WipeSynth(duration_s, constants())
    _static(sy)
    allf = np.arange(sy.T)
    sy.body_rest_contacts({"L": np.ones(sy.T, bool), "R": np.ones(sy.T, bool)})
    for o, F in (("bottle", 5.4), ("dispenser", 3.9)):
        sy.on_table(o, allf, sy.obj(o)[0], F)
    sy.contact("towel", "dispenser", allf, sy.obj("towel")[0], [0, 0, -1.0], 0.03)
    sy.contact("can", "floor", allf, sy.obj("can")[0], [0, 0, -1.0], 9.8)
    return sy.build()


def success_log(*, aim_yaw_off: float = 0.0, lifted=True, trigger_hand="R", n_sprays: int = 2, wipe=True,
                towel_force: float = 4.0, wipe_offset=(0.0, 0.0), sweeps_per_row: int = 2, drop_in_can=True,
                slow: float = 1.0, no_return=False, duration_s: float | None = None) -> Log:
    k = slow
    t_set = 6.5 + 0.8 * n_sprays
    w0 = t_set + 6.0                            # wiping starts
    t_wipe_end = w0 + 1.5 * 3 * sweeps_per_row
    T_end = (t_wipe_end + 8.0) * k
    sy = WipeSynth(max(T_end + 3.0, duration_s or 0.0), constants())
    _static(sy)
    C, t = sy.C, sy.t
    fr = lambda a, b: sy.fr(a * k, b * k)
    b0 = np.array([BOTTLE_XY[0], BOTTLE_XY[1], Z_T])
    # ---- the bottle: up, aimed at the spill (yaw towards it, nozzle tilted 35 deg down), sprays, back down
    hold = np.array([0.12, -0.10, 0.80]) if lifted else b0
    noz = np.asarray(C["objects"]["bottle"]["nozzle_local"])
    v = SPILL - hold
    yaw = math.atan2(v[1], v[0]) + aim_yaw_off
    def aim_err(pitch):
        q = S.qmul(qz(yaw), qy(pitch))
        nz = hold + S.qrot(q, noz)
        ax = S.qrot(q, np.array([1.0, 0, 0]))
        w = SPILL - nz
        return float(np.arccos(np.clip(ax @ w / np.linalg.norm(w), -1, 1)))
    best = min(np.radians(np.arange(0, 41, 1.0)), key=aim_err)
    q_aim = S.qmul(qz(yaw), qy(best)) if lifted else Q_B0
    pb, qb = track(t, [(2.7 * k, b0, Q_B0), (4.2 * k, hold, q_aim), (5.0 * k + 0.8 * n_sprays * k, hold, q_aim),
                       (6.5 * k + 0.8 * n_sprays * k, b0, Q_B0)])
    sy.set_obj("bottle", pb, qb)
    # trigger strokes
    trav = C["objects"]["bottle"]["trigger"]["travel"]
    q_tr = np.zeros(sy.T)
    strokes = np.zeros(sy.T)
    for i in range(n_sprays):
        ts = (4.6 + 0.8 * i) * k
        m = (t >= ts) & (t < ts + 0.4 * k)
        q_tr[m] = trav * np.sin(np.pi * (t[m] - ts) / (0.4 * k))
        strokes[t >= ts + 0.2 * k] += 1
    sy.extra["bottle_trigger_q"], sy.extra["bottle_strokes"] = q_tr, strokes
    # ---- the towel: out of the slot, laid flat on the spill, wiped in sweeps, carried over the can, dropped
    t0 = np.array([DISP_XY[0], DISP_XY[1], TOWEL_Z0])
    q_flat = qx(math.pi / 2)
    c = SPILL + [wipe_offset[0], wipe_offset[1], 0.0015]
    up = t0 + [0, 0, 0.10]
    keys = [(t_set + 2.6, t0, I4), (t_set + 3.6, up, I4), (w0 - 1.0, c + [-0.09, -0.03, 0.03], q_flat),
            (w0, c + [-0.09, -0.03, 0.0], q_flat)]
    tt = w0
    for row in (-0.03, 0.0, 0.03):
        for j in range(sweeps_per_row):
            x_to = 0.09 if j % 2 == 0 else -0.09
            keys.append((tt + 1.5, c + [x_to, row, 0.0], q_flat))
            tt += 1.5
        if row < 0.03:
            keys.append((tt + 0.01, c + [keys[-1][1][0] - c[0], row + 0.03, 0.0], q_flat))
            tt += 0.01
    over = np.array([CAN_XY[0], CAN_XY[1], 0.50]) if drop_in_can else np.array([CAN_XY[0] + 0.25, CAN_XY[1], 0.50])
    keys += [(tt + 1.0, keys[-1][1] + [0, 0, 0.08], q_flat), (tt + 3.0, over, q_flat)]
    t_drop = tt + 3.0
    landed = over * [1, 1, 0] + [0, 0, 0.012]
    keys += [(t_drop + 0.3, landed, q_flat)]
    keys = [(a * k, b_, q_) for a, b_, q_ in keys]
    if not wipe:
        keys = [(0.0, t0, I4)]
    pt, qt = track(t, keys)
    sy.set_obj("towel", pt, qt)
    # ---- the right hand
    rq = frame_q([0, 1, 0], [-1, 0, 0])
    r_rest = sy.HAND_REST["R"]
    hp_b = pb + S.qrot(qb, np.broadcast_to([-0.05, 0.0, 0.14], pb.shape))
    hp_t = pt + S.qrot(qt, np.broadcast_to([0.0, -0.02, 0.03], pt.shape))
    on_b = (t >= 2.5 * k) & (t < t_set * k)
    on_t = (t >= (t_set + 2.5) * k) & (t < t_drop * k) if wipe else np.zeros(sy.T, bool)
    rh = np.tile(r_rest, (sy.T, 1))
    rh[on_b] = hp_b[on_b]
    rh[on_t] = hp_t[on_t] + [0, 0, 0.02]
    for (a, b_), dst in (((1.0, 2.5), hp_b[int(2.5 * k * sy.hz)]), ((t_set, t_set + 2.5), hp_t[int((t_set + 2.5) * k * sy.hz)])):
        src = rh[int(a * k * sy.hz) - 1] if a > 1.0 else r_rest
        seg, _ = track(t, [(a * k, src, rq), (b_ * k, dst, rq)])
        m = (t >= a * k) & (t < b_ * k)
        rh[m] = seg[m]
    if not wipe:
        # the bare hand wipes the spill instead of a towel
        bare = (t >= w0 * k) & (t < (w0 + 8.0) * k)
        rh[bare] = SPILL + [0.0, -0.02, 0.03]
    end = rh[int((t_drop if wipe else w0 + 8.0) * k * sy.hz) - 1]
    home, _ = track(t, [((t_drop if wipe else w0 + 8.0) * k + 0.3 * k, end, rq), ((t_drop if wipe else w0 + 8.0) * k + 2.5 * k, r_rest, rq)])
    if no_return:
        home = np.tile(end, (sy.T, 1))
    late = t >= (t_drop if wipe else w0 + 8.0) * k
    rh[late] = home[late]
    sy.set_hand("R", rh, np.tile(rq, (sy.T, 1)))
    # ---- contacts
    rrest = (t < 1.0 * k) | (((t >= ((t_drop if wipe else w0 + 8.0) + 2.5) * k)) & (not no_return))
    sy.body_rest_contacts({"R": rrest, "L": np.ones(sy.T, bool)})
    allf = np.arange(sy.T)
    off_tab = fr(2.9, t_set - 0.05) if lifted else np.zeros(0, int)
    sy.on_table("bottle", np.setdiff1d(allf, off_tab), pb, 5.4)
    sy.on_table("dispenser", allf, sy.obj("dispenser")[0], 3.9)
    sy.contact("can", "floor", allf, sy.obj("can")[0], [0, 0, -1.0], 9.8)
    bf = np.flatnonzero(on_b)
    r = C["objects"]["bottle"]["radius"]
    sy.local_contact("RightHandThumb3", "bottle", bf, [-r, 0.0, 0.15], [1.0, 0, 0], 4.0)
    sy.local_contact("RightHandMiddle4", "bottle", bf, [0.7 * r, 0.7 * r, 0.15], [-0.7, -0.7, 0], 3.0)
    sy.local_contact("RightHandRing4", "bottle", bf, [0.7 * r, -0.7 * r, 0.14], [-0.7, 0.7, 0], 3.0)
    piv = np.asarray(C["objects"]["bottle"]["trigger"]["pivot_local"])
    tf = fr(4.5, 5.0 + 0.8 * n_sprays)
    link = "RightHandIndex4" if trigger_hand == "R" else "LeftHandIndex4"
    sy.local_contact(link, "bottle_trig", tf, piv + [0.01, 0, -0.04], [-1.0, 0, 0], 8.0, frame_obj="bottle")
    if wipe:
        sy.contact("towel", "dispenser", fr(0, t_set + 3.0), pt[fr(0, t_set + 3.0)], [0, 0, -1.0], 0.03)
        tf2 = np.flatnonzero(on_t)
        sy.local_contact("RightHandThumb3", "towel", tf2, [0.0, -0.0015, 0.03], [0, 1.0, 0], 2.0)
        sy.local_contact("RightHandIndex4", "towel", tf2, [0.0, 0.0015, 0.03], [0, -1.0, 0], 2.0)
        wf = fr(w0, tt)
        sy.contact("towel", "table", wf, pt[wf] - [0, 0, 0.0015], [0, 0, -1.0], towel_force)
        lf = fr(t_drop + 0.3, 1e6)
        if drop_in_can:
            sy.contact("towel", "can", lf, pt[lf], [0, 0, -1.0], 0.03)
        else:
            sy.contact("towel", "floor", lf, pt[lf] * [1, 1, 0], [0, 0, -1.0], 0.03)
    else:
        sy.contact("towel", "dispenser", allf, pt, [0, 0, -1.0], 0.03)
        bare = fr(w0, w0 + 8.0)
        sy.contact("RightHand", "table", bare, np.broadcast_to(SPILL, (len(bare), 3)), [0, 0, -1.0], 4.0)
    return sy.build()


EXPLOITS = {
    "bottle_grasped_in_place": {"kw": {"lifted": False, "n_sprays": 0, "wipe": False}, "zero": ["C1", "X5", "X6"],
                                "gated": ["C1", "X5", "X6"], "max_total": 6.0,
                                "why": "the bottle grasped where it stands, never lifted or sprayed, no towel "
                                       "(21.1 before CHOICE WS-1)"},
    "spray_away": {"kw": {"aim_yaw_off": math.pi}, "no_events": ["E3"], "zero": ["X1", "C2"],
                   "why": "the stroke is made with the nozzle pointing away from the spill"},
    "spray_standing": {"kw": {"lifted": False}, "no_events": ["E3"], "zero": ["X1"],
                       "why": "the trigger is squeezed with the bottle standing on the counter"},
    "left_finger_trigger": {"kw": {"trigger_hand": "L"}, "no_events": ["E3"], "zero": ["X1"],
                            "why": "the other hand's finger squeezes the trigger"},
    "bare_hand_wipe": {"kw": {"wipe": False}, "no_events": ["E5", "E6", "E7", "E8"], "zero": ["X2", "X3", "X4"],
                       "why": "the spill is rubbed with the bare hand, no towel"},
    "wipe_beside": {"kw": {"wipe_offset": (0.30, 0.0)}, "no_events": ["E6", "E7"], "zero": ["X3"],
                    "why": "the towel is wiped 30 cm beside the spill"},
    "light_wipe": {"kw": {"towel_force": 0.3}, "no_events": ["E6", "E7"], "zero": ["X3"],
                   "why": "the towel glides over the spill without pressure"},
    "towel_on_floor": {"kw": {"drop_in_can": False}, "no_events": ["E8"], "zero": ["X4", "C6"],
                       "why": "the used towel is dropped on the floor beside the can"},
    "soaking": {"kw": {"n_sprays": 10}, "lost_only": {"M3": 4.0}, "why": "10 sprays (manner only)"},
    "one_pass": {"kw": {"sweeps_per_row": 1}, "no_events": ["E7"], "why": "one sweep per row: not wiped twice"},
    "slow": {"kw": {"slow": 2.5}, "events": ["E9"], "why": "2.5x the time (M4 loses)"},
    "no_return_home": {"kw": {"no_return": True}, "no_events": ["E9"], "why": "the hand stays up"},
}
