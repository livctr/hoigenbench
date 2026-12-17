"""make_toast fake logs v2 (2026-12-07: no bread bag / clip; the slices lean on the rest of
the loaf on a bread board). The real rest frame is source/rest_log (taskcheck --write-rest). The toaster's lever is
scripted as extra/toaster_lever_q + extra/toaster_latched AND the carriage's logged pose (the rubric re-checks one
against the other); hands as kit tracks. success_log() is the scripted ideal; its switches make EXPLOITS.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hoigenbench.rubric import signals as S
from hoigenbench.rubric.anatomy import SOMA
from hoigenbench.taskkit import fakes as F

HERE = Path(__file__).resolve().parent
TOASTER = "toaster"


def rest():
    return F.rest_log(HERE / "source" / "rest_log")


def null_log(duration_s: float = 60.0):
    return F.null_log(rest(), duration_s)


def _u(t, t0, t1):
    return F.minjerk(np.clip((t - t0) / max(t1 - t0, 1e-9), 0, 1))


def follow(fl, side, frames, pos, quat) -> None:
    if len(frames) == 0:
        return
    fl.set_hand(side, pos, quat, frames, scripted=True)
    fl.set_hand(side, np.asarray(pos)[-1], quat, np.arange(frames[-1] + 1, fl.T))


def success_log(*, slice_mode: str = "lift", slot_mode: str = "upright", release_slice: bool = True, lever: str = "latch",
                lever_force: float = 14.0, grip: float = 0.7, return_home: bool = True, slow: float = 1.0,
                duration_s: float = 12.0):
    """The scripted ideal: R pinches slice1 near its free end, carries it in one arc to the near slot and stands it in,
    upright; R presses the lever down until it latches; home. Switches: slice_mode "lift" | "push" (slid along the board
    by the palm, no grip), slot_mode "upright" | "flat" (laid flat across the slots), release_slice False (held in the
    slot), lever "latch" | "flag" | "hold" | "early", lever_force (N), grip (N per digit), slow."""
    k_ = float(slow)
    fl = F.FakeLog(rest(), max(duration_s, 12.0 * k_))
    T, t = fl.T, fl.t
    ts = {k: v * k_ for k, v in dict(r0=0.4, cp=1.4, s0=2.4, sin=4.8, kr=6.0, kp=6.8, h0=8.4, h1=9.8).items()}
    HR = SOMA.hand("R")
    tc = fl.obj_const(TOASTER)
    s = "slice1"
    ps, qs = fl.obj_pose(s, 0)
    sl = sorted(tc["slots"], key=lambda q: q["box_world"][0][1])[0]
    lo, hi = (np.asarray(v, float) for v in sl["box_world"])
    centre = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.74 + float(tc["rack_z_local"]) + 0.054])
    q_up = F.frame_from([0.0, -1.0, 0.0], [1.0, 0.0, 0.0])
    if slot_mode == "flat":
        q_end, p_end = F.frame_from([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]), np.array([centre[0], 0.5 * (lo[1] + hi[1]) + 0.035, 0.74 + 0.19 + 0.001])
    else:
        q_end, p_end = q_up, centre - S.qrot(q_up, np.array([0.0, 0.0, 0.00635]))
    if slice_mode == "push":
        fl.slide("R", s, ts["s0"], ts["sin"], [0.0, -0.10])
    else:
        lay = fl.reach("R", s, ts["r0"], ts["s0"], style="pinch")
        t_rel = ts["sin"] if release_slice else fl.t[-1] + 1.0
        fl.grasp("R", s, ts["s0"], t_rel, lay, force=grip)
        fl.move(s, [(ts["s0"], ps, qs), (ts["sin"], p_end, q_end)], support_after=TOASTER, arc=0.15)

    # 4) the lever: R index presses the knob down past the catch; the carriage (logged pose) and the slice go down
    qlev = np.zeros(T)
    knob_local = np.asarray(tc["knob"]["centre_local"], float) + [0, 0, float(tc["knob"]["half"][2])]
    knob0 = np.asarray(tc["mount_pos"], float) + S.qrot(np.asarray(tc["mount_quat"], float), knob_local)
    t_lp0, t_lp1 = (ts["kr"], ts["kp"]) if lever != "early" else (ts["s0"] - 0.6 * k_, ts["s0"])
    if lever != "flag":
        fl.hand_track("R", [(t_lp0 - 0.8 * k_ if lever != "early" else ts["r0"], None, None),
                            (t_lp0, knob0 + [0, 0, 0.03], None)], arc=0.05)
        fp = fl.fr(t_lp0, t_lp1)
        qlev[fp] = 0.090 * _u(t[fp], t_lp0, t_lp1)
        hold_end = t_lp1 if lever != "hold" else t_lp1 + 2.0 * k_
        qlev[fl.fr(t_lp1, hold_end)] = 0.090
        if lever == "hold":                                  # not latched: it springs back when the hand lets go
            fu = fl.fr(hold_end, hold_end + 0.3 * k_)
            qlev[fu] = 0.090 * (1 - _u(t[fu], hold_end, hold_end + 0.3 * k_))
        else:
            fs_ = fl.fr(t_lp1, t_lp1 + 0.2 * k_)
            qlev[fs_] = 0.090 - 0.0122 * _u(t[fs_], t_lp1, t_lp1 + 0.2 * k_)
            qlev[fl.fr(t_lp1 + 0.2 * k_)] = 0.0778
        fpress = fl.fr(t_lp0, hold_end)
        kp = knob0[None] - np.c_[np.zeros(len(fpress)), np.zeros(len(fpress)), qlev[fpress]]
        follow(fl, "R", fpress, kp + [0, 0, 0.03], fl.hand_pose("R", t_lp0)[1])
        fl.contact(HR.distal("index"), TOASTER, fpress, kp, [0.0, 0.0, -1.0], lever_force)
    latched = np.maximum.accumulate((qlev >= 0.084).astype(float)) if lever in ("latch", "early") else np.zeros(T)
    if lever == "flag":
        latched[fl.fr(ts["kp"])] = 1.0
    i = fl.oi(TOASTER)
    fl.obj_pos[:, i, 2] = fl.obj_pos[0, i, 2] - qlev
    fl.set_extra(f"{TOASTER}_lever_q", qlev)
    fl.set_extra(f"{TOASTER}_latched", latched)
    if slice_mode == "lift" and slot_mode == "upright":     # the slice rides down with the carriage
        ks = fl.fr(ts["sin"])
        ps_, qs_ = fl.obj_pose(s)
        dz = qlev[ks] - qlev[ks[0]]
        fl.obj_pos[ks, fl.oi(s), 2] = ps_[ks[0], 2] - dz

    if return_home:
        fl.home("R", ts["h0"], ts["h1"])
    return fl.build()


EXPLOITS = {
    "slice_pushed_along": {"kw": {"slice_mode": "push"}, "why": "the slice slid along the board by the palm, no grip",
                           "no_events": ["E4", "E5", "E6"], "zero": ["X3", "X4", "X5"]},
    "slice_laid_flat_on_toaster": {"kw": {"slot_mode": "flat"}, "why": "the slice laid flat across the slots",
                                   "no_events": ["E5", "E6"], "zero": ["X4", "X5"]},
    "slice_held_in_slot": {"kw": {"release_slice": False}, "why": "the hand never lets go of the slice in the slot",
                           "no_events": ["E5", "E6"], "zero": ["X4", "X5"]},
    "latch_flag_faked": {"kw": {"lever": "flag"}, "why": "the latched flag set while the lever never moves",
                         "no_events": ["E6"], "zero": ["X5"]},
    "lever_held_down": {"kw": {"lever": "hold"}, "why": "the lever held down by the hand, not latched, then let up",
                        "no_events": ["E6"], "zero": ["X5"]},
    "lever_latched_before_slice": {"kw": {"lever": "early"}, "why": "the lever latched before the slice is in",
                                   "no_events": ["E6"], "zero": ["X5"]},
    "crushing_grip": {"kw": {"grip": 3.0}, "why": "the slice pinched with 3 N per digit (9 N)", "lost_only": ["C4"]},
    "lever_hammered": {"kw": {"lever_force": 45.0}, "why": "the lever pressed with 45 N", "lost_only": ["C5"]},
    "slow": {"kw": {"slow": 3.0, "duration_s": 40.0}, "why": "the same performance 3x slower", "lost_only": ["M3"]},
    "no_return": {"kw": {"return_home": False}, "why": "the right hand stays where it let go", "no_events": ["E8"],
                  "lost_includes": ["M7"]},
}
