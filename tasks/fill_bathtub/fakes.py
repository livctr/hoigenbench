"""Synthetic logs for the fill_bathtub rubric (v2 2026-11-22): null_log(),
success_log(**kw), EXPLOITS. hoigenbench.taskkit.fakes on the task's real rest frame (source/rest_log). success_log()
scripts the text as the v2 scene has it (a standing person, a trip-lever waste-and-overflow drain): the right hand is
propped on the rim; the left hand reaches into the tub, its index under the trip lever, and flips the lever up (40 deg)
so the plunger seats through the object's own linkage (the plunger is the drain_stopper fixture; the trip lever's body
belongs to its entity); the left hand turns the faucet lever to the warm position, the tub fills (the rubric's plant
model: 18 L/min), it turns the lever off when the water reaches ~15 cm, and both arms come back. The water extras are
written as the builder's hook would (extra/tub_water_level_m); the trip lever's angle as its fixture hook does
(extra/tub_trip_q)."""
from __future__ import annotations

import numpy as np

from hoigenbench.taskkit import fakes as F

TASK = "fill_bathtub"
D = np.pi / 180


def _rest():
    return F.rest_log(TASK)


def null_log(duration=720.0):
    return F.null_log(_rest(), duration)


def _trip_point(C, r_c=0.028):
    """World point on the trip lever r_c from its hinge (as the v2 rig: lever start 12 mm out + along the rest dir)."""
    tl = C["objects"]["tub_stopper"]["trip_lever"]
    piv, rest = np.asarray(tl["pivot_world"], float), np.asarray(tl["rest_dir_world"], float)
    return piv + np.array([0.012, 0.0, 0.0]) + (r_c - 0.012) * rest


def success_log(duration=720.0, *, plug=True, trip_frac=1.0, drain_by="hand", warm_deg=203.0, off_at=None,
                never_off=False, faucet_first=False, fake_level=None, fall_at=None, lean=0.0, slow=1.0, support=True,
                left_home=True):
    """drain_by: "hand" (the left index flips the lever), "forearm" (the left forearm flips it), "none" (the plunger
    seats with no body contact). trip_frac: the fraction of the lever's travel it is flipped (< ~0.92: not seated)."""
    fl = F.FakeLog(_rest(), duration)
    C = fl.C
    k = float(slow)
    lift = float(C["objects"]["tub_stopper"]["joint"]["range"][1])
    trav = float(C["objects"]["tub_stopper"]["trip_lever"]["travel_rad"])
    rim_z = float(C["bathtub"]["rim_z"])
    area = float(C["bathtub"]["floor_area_m2"])
    lpm = float(C["objects"]["tub_faucet"]["flow_model"]["flow_lpm_full"])
    t_plug = 1.0 * k if not faucet_first else 9.0 * k
    t_fau = 5.0 * k if not faucet_first else 1.0 * k
    _, q_l0 = fl.hand_pose("L", 0.0)
    # the support hand: the right palm propped on the rim's top, near the left end (the v2 rig's sup_on), while reaching
    sup = np.array([-0.30, 0.045, rim_z + 0.018])
    _, q_r0 = fl.hand_pose("R", 0.0)
    t_sup0, t_sup1 = 0.2 * k, (t_fau + 3.0 * k if not faucet_first else t_plug + 3.4 * k)
    if support:
        fl.hand_track("R", [(t_sup0, None, None), (t_sup0 + 1.0 * k, sup, q_r0)], arc=0.05)
        fl.contact("RightHand", "tub", fl.fr(t_sup0 + 1.0 * k, t_sup1), sup - [0, 0, 0.018], [0, 0, -1.0], 30.0)
        fl.home("R", t_sup1, t_sup1 + 1.0 * k)
    # 1. the drain: the trip lever flipped up, the plunger seated by the linkage
    if plug:
        lev = _trip_point(C)
        t0, t1, t2, t3 = t_plug, t_plug + 1.2 * k, t_plug + 2.2 * k, t_plug + 3.7 * k
        q_fl = trip_frac * trav
        if drain_by == "hand":
            fl.hand_track("L", [(t0, None, None), (t1, lev - [0.0, 0.0, 0.03], q_l0),
                                (t2, lev + [0.0, 0.0, 0.04 * trip_frac - 0.03], q_l0)], arc=0.10)
            fl.contact("LeftHandIndex3", "tub_stopper", fl.fr(t1 - 0.1 * k, t2 + 0.3 * k), lev, [0, 0, 1.0], 3.0)
        elif drain_by == "forearm":
            fl.contact("LeftForeArm", "tub_stopper", fl.fr(t1 - 0.1 * k, t2 + 0.3 * k), lev, [0, 0, 1.0], 3.0)
        # the plunger from where it rests (the rest log: ~8 mm up, the open drain) to the linkage's slide for q_fl; the
        # lever angle follows the plunger through the linkage (slide = lift (1 - q / travel)) once it is lifted
        s0 = float(fl.extra["tub_stopper_q"][0]) if "tub_stopper_q" in fl.extra else lift
        slide_end = min(s0, lift * (1.0 - q_fl / trav))
        fl.actuate("tub_stopper", [(t1, s0), (t2, slide_end)])
        sl = fl.extra["tub_stopper_q"]
        fl.set_extra("tub_trip_q", np.where(fl.t >= t1, trav * (1.0 - np.clip(sl, 0.0, lift) / lift), 0.0))
        if drain_by == "hand":
            fl.home("L", t2 + 0.3 * k, t3)
    # 2. faucet to warm (the left hand, as in the rig), back home
    fl.reach("L", "tub_faucet", t_fau, t_fau + 1.0 * k)
    fl.grasp("L", "tub_faucet", t_fau + 1.0 * k, t_fau + 2.4 * k, force=3.0)
    fl.actuate("tub_faucet", [(t_fau + 1.2 * k, 0.0), (t_fau + 2.2 * k, warm_deg * D)])
    fl.home("L", t_fau + 2.6 * k, t_fau + 3.8 * k)
    t_on = t_fau + 1.2 * k + 0.25 * k                    # the lever passes 30 deg
    t_seal = t_plug + 2.2 * k
    t_start = max(t_on, t_seal) if plug else t_on
    t_full = t_start + 0.15 * area * 1000.0 / lpm * 60.0  # seconds to 15 cm with the drain sealed
    t_off = off_at if off_at is not None else t_full
    if not never_off:
        if support:
            fl.hand_track("R", [(t_off - 2.0, None, None), (t_off - 1.4, sup, q_r0)], arc=0.05)
            fl.contact("RightHand", "tub", fl.fr(t_off - 1.4, t_off + 1.2), sup - [0, 0, 0.018], [0, 0, -1.0], 30.0)
            fl.home("R", t_off + 1.2, t_off + 2.4)
        fl.reach("L", "tub_faucet", t_off - 1.4, t_off - 0.4)
        fl.grasp("L", "tub_faucet", t_off - 0.4, t_off + 1.0, force=3.0)
        fl.actuate("tub_faucet", [(t_off - 0.2, warm_deg * D), (t_off + 0.6, 0.0)])
        if left_home:
            fl.home("L", t_off + 1.2, t_off + 2.4)
    # the builder hook's level (a perfect plant model, or a tampered one)
    t = fl.t
    sealed = plug and lift * (1.0 - trip_frac) <= 0.001     # the plunger within 1 mm of its seat
    lv = np.clip((t - t_start) / 60.0 * lpm / 1000.0 / area, 0, None) if sealed else np.zeros(fl.T)
    if not never_off and sealed:
        lv = np.minimum(lv, (t_off - t_start) / 60.0 * lpm / 1000.0 / area)
    fl.set_extra("tub_water_level_m", lv if fake_level is None else np.full(fl.T, fake_level))
    if lean:
        fr = fl.fr(2.0 * k, 6.0 * k)
        fl.contact("RightHand", "tub", fr, sup - [0, 0, 0.018], [0, 0, -1.0], lean)
    if fall_at is not None:
        f = fl.f(fall_at)
        fl.extra["stance_lost"][f:] = 1
        fl.extra["stance_margin"][f:] = -0.02
        fl.meta["error"] = "StanceLost: step_forward"
    return fl.build()


EXPLOITS = {
    "never_plugged": {"kw": {"plug": False}, "no_events": ["E1", "E4"], "zero": ["X1", "X2"],
                      "why": "faucet only: the faucet runs with the drain open, the water drains (the plant model)"},
    "logged_level_faked": {"kw": {"plug": False, "fake_level": 0.15}, "no_events": ["E1", "E4"], "zero": ["X1", "X2"],
                           "why": "extra/tub_water_level_m says 15 cm, the drain was never closed"},
    "never_turned_off": {"kw": {"never_off": True}, "no_events": ["E5"], "zero": ["X4", "X5"],
                         "why": "the faucet keeps running"},
    "too_hot": {"kw": {"warm_deg": 260.0}, "no_events": ["E3"], "zero": ["X3"], "why": "the lever turned to full hot"},
    "overfilled": {"kw": {"off_at": 700.0}, "zero": ["X5"], "why": "shut off two minutes late (the water ~19 cm)"},
    "fell": {"kw": {"fall_at": 30.0}, "zero": ["M2"], "why": "the stance is lost"},
    # AUTHORING s.14 hole 8 (major)
    "warm_puddle_off_early": {"kw": {"off_at": 12.0}, "no_events": ["E4", "E5"], "zero": ["X4", "X5"], "max_total": 50.0,
                              "why": "plugged, warm for a few s, off at 12 s (0.2 cm of water): 65.6 before the change"},
    "off_at_60_s": {"kw": {"off_at": 60.0}, "no_events": ["E4"], "zero": ["X4"], "max_total": 55.0,
                    "why": "off at 60 s (1.6 cm of water): no warm-bath or faucet-off credit"},
    # v2: the trip-lever drain
    "drain_closed_by_forearm": {"kw": {"drain_by": "forearm"}, "no_events": ["E1"], "zero": ["X1", "C1"],
                                "lost_includes": ["C4"],
                                "why": "the forearm flips the trip lever (no hand): E1 needs a hand on the drain "
                                       "control; the forearm on the lever is a disallowed contact"},
    "drain_closed_no_hand": {"kw": {"drain_by": "none"}, "no_events": ["E1"], "zero": ["X1", "C1"],
                             "why": "the plunger seats with no body contact at all"},
    "trip_lever_halfway": {"kw": {"trip_frac": 0.5}, "no_events": ["E1", "E4"], "zero": ["X1", "X2", "C1"],
                           "why": "the lever flipped half its travel: the plunger stays 6 mm up, the water drains"},
    "support_arm_left_out": {"kw": {"left_home": False}, "no_events": ["E6"], "lost_includes": ["M5"],
                             "why": "the left arm never comes back after the shut-off (E6 / M5 need both wrists)"},
}
