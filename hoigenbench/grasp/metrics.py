"""Bench metrics of one grasp trial (API.md section 4), from the run's own log and the executor's step record.

The bench is the evaluator: it reads the log (object and link poses, the contact list with forces and depths), never
the policy. The standard skill-harness metrics (hoigenbench/harness/metrics.py: contacts per segment, grip / load,
slip in the hand frame over the held window, LDLJ per step, self-penetration, joint-range margins, hand-table force)
are computed first and kept under `harness`; this module adds the bench's stage chain and the bench-window numbers.

Stages (in order; `stage_reached` = the last one of an unbroken chain):
  contact   a link of the hand presses the object >= 0.5 N at some frame (the log's contact threshold)
  grasped   the family's grasped step finished DONE
  lifted    the object >= LIFTED_MM above its start with no support contact (> 0.05 N), by the end of bench_lift + 1 s
  held_3s   at the end of bench_hold (over: done, or skipped when the arm fell short of the pose): >= HELD_MM above
            its start, the hand on it (>= 0.5 N), no support (`bench_steps_short` lists the skipped bench steps)
  shaken    the same at the end of bench_unturn
  placed    the place step(s) DONE and at their end: on the table (support > 0.05 N, or within 3 mm of its start
            height), its z axis within PLACED_TILT_DEG of the start's (a turn about the vertical is free), within
            PLACED_MM of the start xy
  released  the release step(s) DONE; at the end of the run: no hand contact (< 0.05 N), attitude within
            PLACED_TILT_DEG of the start, on the table, speed < 0.02 m/s
  home      bench_home DONE
`success` = the CHAIN passed up to and including `released` (bench.outcome; a dropped object that lands at its start
is not a success) with the audit OK and no runner error; `held` = the chain passed up to `shaken`.

Thresholds are chosen for the bench (labelled `chosen` in the report), not validated: LIFTED_MM 80 (of the 100 mm
lift: an arm sag of up to 2 cm is not a failure), HELD_MM 50, PLACED_MM 50, PLACED_TILT_DEG 10.

Grip / load: definition v2 below (HUMAN_GRIP_LOAD comment).
"""
from __future__ import annotations

import math

import numpy as np

ON_N = 0.5
SUPPORT_N = 0.05
LIFTED_MM = 80.0
HELD_MM = 50.0
PLACED_MM = 50.0
PLACED_TILT_DEG = 10.0
STILL_MPS = 0.02
STAGES = ("contact", "grasped", "lifted", "held_3s", "shaken", "placed", "released", "home")
# GRIP / LOAD (definition v2, 2026-11-14). Numerator: the SUM of the normal
# forces of every contact between the holding hand's links (palm, thumb, fingers) and the object, per frame (the log's
# contact normal forces). Primary ratio `hold_static`: that sum / (m g), median over the bench_hold step (the object held
# still in the air, off its support): the static condition of the human hold measurements. Also `dyn_*`: the sum /
# (m |a - g|) with a = the object's measured acceleration, over the whole lifted bench window (lift .. unturn).
# Human band FOR THIS DEFINITION (DERIVED): instrumented two-digit precision lifts give GF / LF = 2.25-3.07 (Flanagan &
# Wing 1997 J Neurosci 17:1519 Table 1 medians, loads 7-14 N) and 2.6-3.1 (Ebner-Karestinos et al. 2016 PLoS ONE
# 11:e0165549, 290 g, static hold), where GF = the normal force of ONE digit; the summed normal force of a two-digit pinch
# is 2 GF, so the human sum / load = 4.5-6.2 (derived). A tripod's thumb opposes
# two fingers (sum ~ 2 x the thumb's force); for whole-hand wraps the summed normal force at the slip limit is also
# load / mu, so the same scale applies (an extrapolation: no instrumented whole-hand hold found; labelled). Not rated
# under GRIP_LOAD_MIN_KG (people's ratio rises for light objects, Hiramatsu et al. 2015; a minimum grip dominates).
# The friction floor (slip limit) on this scale is 1 / mu: ~1.0-1.25 with the simulator's skin law (mu ~0.8-1.0).
# Adopted 2026-11-14 (power and precision families). "crushing" (a grip 3-5 x human is a partial result) =
# hold_static > CRUSH_X x the band's top (18.6; chosen from the rule's lower end).
CRUSH_X = 3.0
HUMAN_GRIP_LOAD = (4.5, 6.2)          # derived (above)
FRICTION_FLOOR = (1.0, 1.25)          # 1 / mu at the simulator's skin friction (derived, contact_model.py)
GRIP_LOAD_MIN_KG = 0.1
SIDE_NAME = {"L": "Left", "R": "Right"}

# ---- human-likeness timing (2026-11-14) --------------------------------------------------------------------------
# Events from the log (60 Hz): movement onset = the first frame the holding hand's wrist (hand link) speed (5-sample
# moving average) reaches ONSET_MPS (the 5 cm/s convention of the reach-to-grasp literature, e.g. Holt et al. 2013 PLoS
# ONE 8:e69040); first contact = the first frame a hand link presses the object >= ON_N; lift-off = the first frame after
# it with the object >= LIFTOFF_MM above its start, no support contact and the hand on it (DeJong et al. 2012 use a 3 mm
# rise; the hand condition, from 21:05, keeps a knocked-over object's hop out).
# Sub-movements: reach = onset .. first contact; grasp = first contact .. lift-off; lift = lift-off .. the end of
# bench_lift. LDLJ (velocity-peak form, T^3 / v_peak^2, harness/metrics.ldlj; minimum jerk = -5.32 analytically) per
# sub-movement.
# Human reference bands (healthy adults):
#   contact_to_lift_s 0.2-0.8 s DERIVED: precision pinch preload + load 0.106 + 0.128 s (Guillery et al. 2017 Front
#     Behav Neurosci 11:220, Table 1, n 37, 280 g); natural reach-grasp-lift "pre-lift delay" (grip > 5 g to a 3 mm rise)
#     at preferred speed 0.588 s palmar / 0.562 s 3-finger, fast 0.237 / 0.309 s (DeJong, Schaefer & Lang 2012
#     Neurorehabil Neural Repair 26:362, Table 2, 420 g cylinder, n 11 controls). Next to it, aggregate numbers derived
#     from datasets (aggregates only): DexYCB subject 01 median 0.27 s (p10-p90
#     0.13-0.40, n 69 grasps, ONE subject; CC BY-NC 4.0) and TACO median 0.23 s (0.13-0.41, n 69; CC BY 4.0 README),
#     measured on the datasets' released hand poses.
#   wrist_speed_contact_mps 0.05-0.38 m/s DERIVED from the same datasets' p10-p90 (DexYCB s01 median 0.11, p10-p90
#     0.05-0.22, n 70; TACO median 0.20, 0.09-0.38, n 69); no published paper reports it directly: in "stop" grasps the
#     wrist is below 5 cm/s before the fingers touch, in "fly-through" grasps it is still moving (Holt et al. 2013), so a
#     value under the band is a stop grasp, not by itself non-human.
#   approach_s (onset .. first contact) 0.7-1.2 s DERIVED: preferred-speed reach-to-grasp movement time 0.90-1.12 s
#     (Furmanek et al. 2019 J NeuroEng Rehabil 16:78, 24-36 cm), 1.01 / 1.19 s younger / older (Nakatake et al. 2023
#     PeerJ 11:e16571, drinking task), 0.79 s from the lap (DeJong et al. 2012).
#   approach_peak_mps 0.55-0.9 m/s and time to peak 26-46 % of the reach DERIVED (Furmanek 2019, Nakatake 2023, Alt
#     Murphy et al. 2018 J Vis Exp 57228).
#   ldlj.reach >= -7.5 DERIVED for point-to-point reaching (Bayle et al. 2023 Sensors 23:1158 Table 3, healthy
#     means -7.29 to -5.56; minimum jerk -5.32 over a whole movement); used as an ESTIMATE for reach-to-grasp and the
#     lift (no verified healthy per-sub-movement value found). Effectively one-sided: the band's top -4.5 is a
#     minimum-jerk movement cut by THIS segmentation (onset at 5 cm/s, end at contact / lift-off at 3 mm; 60 Hz
#     numerical derivatives: -5.06 for a 0.4 m / 1 s reach, -4.71 for a 0.1 m / 0.8 s lift; computed, tests), i.e.
#     "smoother than minimum jerk" is a segmentation effect, not a fault. DexYCB s01's annotated (late) reach part:
#     median -5.08 (p10-p90 -6.08 to -4.10, n 70; derived, one subject).
#   speed peaks per sub-movement 1-3 (ESTIMATE).
ONSET_MPS = 0.05
LIFTOFF_MM = 3.0
HUMAN_TIMING = {
    "contact_to_lift_s": {"band": [0.2, 0.8], "label": "derived", "datasets": {
        "DexYCB_s01": {"median": 0.27, "p10_p90": [0.13, 0.40], "n": 69}, "TACO": {"median": 0.23, "p10_p90": [0.13, 0.41], "n": 69}}},
    "wrist_speed_contact_mps": {"band": [0.05, 0.38], "label": "derived (datasets)", "datasets": {
        "DexYCB_s01": {"median": 0.11, "p10_p90": [0.05, 0.22], "n": 70}, "TACO": {"median": 0.20, "p10_p90": [0.09, 0.38], "n": 69}}},
    "approach_s": {"band": [0.7, 1.2], "label": "derived"},
    "approach_peak_mps": {"band": [0.55, 0.9], "label": "derived"},
    "approach_t_peak_frac": {"band": [0.26, 0.46], "label": "derived"},
    "ldlj_reach": {"band": [-7.5, -4.5], "label": "derived (pointing); estimate for reach-to-grasp; one-sided"},
    "ldlj_grasp": {"band": None, "label": "no human value (wrist nearly still while the digits close)"},
    "ldlj_lift": {"band": [-7.5, -4.5], "label": "estimate (pointing band); one-sided"},
    "peaks_per_submovement": {"band": [1, 3], "label": "estimate"},
}


def _r(x, n=2):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def _quat_mats(q):
    from hoigenbench.harness.metrics import quat_mats
    return quat_mats(q)


def _frame(t, tt):
    if tt is None:
        return None
    return int(np.clip(np.searchsorted(t, float(tt) - 1e-9), 0, len(t) - 1))


def _angle_between(R0, R):
    """deg between two rotations (trace formula), vectorised over R."""
    dR = np.einsum("ji,tjk->tik", R0, R)
    return np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))


def _depth_max(log, a, b) -> tuple[float, float | None]:
    """(deepest logged penetration in mm between entity sets a and b, time) (log contact_depth, >= 0)."""
    A = log.arrays
    if "contact_depth" not in A or len(A["contact_depth"]) == 0:
        return 0.0, None
    idx = log.contact_records(a, b)
    if len(idx) == 0:
        return 0.0, None
    dep = A["contact_depth"][idx].astype(float)
    k = int(np.argmax(dep))
    fr = int(A["contact_frame"][idx[k]])
    return float(1e3 * dep[k]), float(log.t[min(fr, log.T - 1)])


def compute(log, steps: dict, events: list, name: str, side: str, grasped_step: str,
            place_steps: list[str], release_steps: list[str], harness: dict | None = None,
            mass_kg: float | None = None, rod_axis=None) -> dict:
    """rod_axis: (axis, part centre) in the body frame (api.lying_rod_axis) for an object whose main part is a LYING
    cylinder / capsule: placed / released then judge the long axis's elevation change (yaw and the roll about the axis
    free: a symmetry) and the part centre's height (a rod rolled 180 deg about its axis has its origin one diameter up),
    with the same thresholds (2026-11-14; rule 'lying_rod_axis')."""
    t = np.asarray(log.t, float)
    T = len(t)
    links = list(log.meta["link_names"])
    names = log.meta["entity_names"]
    hand_links = [l for l in links if l.startswith(SIDE_NAME[side] + "Hand")]
    other_hand = [l for l in links if l.startswith(SIDE_NAME["L" if side == "R" else "R"] + "Hand")]
    furniture = [n for n in names if n in ("table", "chair", "floor")]
    p, q = log.obj_pose(name)
    p = np.asarray(p, float)
    R = _quat_mats(q)
    F_hand = log.force(hand_links, name)
    F_sup = log.force(name, furniture) if furniture else np.zeros(T)
    dz = 1e3 * (p[:, 2] - p[0, 2])
    # attitude change vs the start = the angle between the object's z axes (deg): a turn about the support normal
    # (yaw) does not count; the full rotation is `rot` (reported, not judged)
    att = np.degrees(np.arccos(np.clip(np.einsum("i,ti->t", R[0][:, 2], R[:, :, 2]), -1, 1)))
    rot = _angle_between(R[0], R)
    # the attitude / height used by placed and released (the default: the object's z axis, its origin's height)
    att_pl, dz_pl = att, p[:, 2] - p[0, 2]
    placed_rule = "z_axis"
    if rod_axis is not None:
        ax, pc = (np.asarray(v, float) for v in rod_axis)
        a_w = np.einsum("tij,j->ti", R, ax)
        elev = np.degrees(np.arcsin(np.clip(np.abs(a_w[:, 2]), 0, 1)))
        att_pl = np.abs(elev - elev[0])
        c_w = p + np.einsum("tij,j->ti", R, pc)
        dz_pl = c_w[:, 2] - c_w[0, 2]
        placed_rule = "lying_rod_axis"
    st = lambda n: (steps.get(n) or {}).get("status")
    tend = lambda n: (steps.get(n) or {}).get("t_end")
    tstart = lambda n: (steps.get(n) or {}).get("t_start")
    out: dict = {"thresholds_chosen": {"lifted_mm": LIFTED_MM, "held_mm": HELD_MM, "placed_mm": PLACED_MM,
                                       "placed_tilt_deg": PLACED_TILT_DEG, "contact_N": ON_N, "support_N": SUPPORT_N,
                                       "human_grip_load_band_derived": list(HUMAN_GRIP_LOAD)}}
    stages = {}
    stages["contact"] = bool((F_hand > ON_N).any())
    stages["grasped"] = st(grasped_step) == "done"
    # lifted: within bench_lift .. its end + 1 s (or the run's end)
    a = _frame(t, tstart("bench_lift"))
    b = _frame(t, (tend("bench_lift") or t[-1]) + 1.0) if a is not None else None
    lifted_mask = (dz >= LIFTED_MM) & (F_sup <= SUPPORT_N)
    stages["lifted"] = bool(a is not None and lifted_mask[a:b + 1].any())

    def in_hand_up(fr, mm):
        if fr is None:
            return False
        lo = max(0, fr - 3)
        return bool(np.median(dz[lo:fr + 1]) >= mm and np.median(F_hand[lo:fr + 1]) >= ON_N
                    and np.median(F_sup[lo:fr + 1]) <= SUPPORT_N)

    over = ("done", "skipped", "failed")
    stages["held_3s"] = st("bench_hold") in over and in_hand_up(_frame(t, tend("bench_hold")), HELD_MM)
    stages["shaken"] = st("bench_unturn") in over and in_hand_up(_frame(t, tend("bench_unturn")), HELD_MM)
    out["bench_steps_short"] = [n for n in ("bench_hold", "bench_shake", "bench_turn", "bench_unturn")
                                if st(n) in ("skipped", "failed")]
    xy0 = p[0, :2]
    pl_done = bool(place_steps) and all(st(s) == "done" for s in place_steps)
    fp = _frame(t, max((tend(s) or 0.0) for s in place_steps)) if pl_done else None
    if fp is not None:
        on_table = F_sup[fp] > SUPPORT_N or abs(dz_pl[fp]) < 0.003
        stages["placed"] = bool(on_table and att_pl[fp] < PLACED_TILT_DEG and
                                1e3 * np.linalg.norm(p[fp, :2] - xy0) < PLACED_MM)
    else:
        stages["placed"] = False
    v_end = float(np.linalg.norm(p[-1] - p[max(0, T - 7)]) / max(t[-1] - t[max(0, T - 7)], 1e-6)) if T > 7 else 0.0
    rel_done = bool(release_steps) and all(st(s) == "done" for s in release_steps)
    stages["released"] = bool(rel_done and F_hand[-1] < SUPPORT_N and att_pl[-1] < PLACED_TILT_DEG and
                              (F_sup[-1] > SUPPORT_N or abs(dz_pl[-1]) < 0.003) and v_end < STILL_MPS)
    stages["home"] = st("bench_home") == "done"
    reached = None
    for s in STAGES:
        if not stages[s]:
            break
        reached = s
    out["stages"] = stages
    out["placed_rule"] = placed_rule
    out["stage_reached"] = reached
    out["stage_index"] = (STAGES.index(reached) + 1) if reached else 0
    # drop: lifted, then before the place began the object came back to the support or fell with no hand on it
    dropped, t_drop = False, None
    if stages["lifted"]:
        f0 = int(np.argmax(lifted_mask[a:b + 1])) + a
        f1 = _frame(t, tstart("bench_place") if tstart("bench_place") is not None else
                    min([tstart(s) for s in place_steps if tstart(s) is not None] or [t[-1]]))
        f1 = T - 1 if f1 is None else f1
        lost = (F_hand[f0:f1 + 1] < ON_N) & ((F_sup[f0:f1 + 1] > SUPPORT_N) | (dz[f0:f1 + 1] < 10.0))
        if lost.any():
            k = int(np.argmax(lost))
            dropped, t_drop = True, float(t[f0 + k])
    out["dropped"] = dropped
    out["t_drop"] = _r(t_drop, 3)
    # the bench window (lift start .. unturn end): slip and attitude change of the object in the hand frame
    hp, hq = log.link_pose(SIDE_NAME[side] + "Hand")
    hp = np.asarray(hp, float)
    hR = _quat_mats(hq)
    w0 = _frame(t, tend(grasped_step))
    w1 = _frame(t, tend("bench_unturn") or (tend("bench_shake") or tend("bench_hold") or tend("bench_lift")))
    if w0 is not None and w1 is not None and w1 > w0 + 3:
        held = F_hand[w0:w1 + 1] >= ON_N
        rel_p = np.einsum("tji,tj->ti", hR[w0:w1 + 1], p[w0:w1 + 1] - hp[w0:w1 + 1])
        rel_R = np.einsum("tji,tjk->tik", hR[w0:w1 + 1], R[w0:w1 + 1])
        ang = _angle_between(rel_R[0], rel_R)
        dp = 1e3 * np.linalg.norm(rel_p - rel_p[0], axis=1)
        out["bench_window"] = {"t0": _r(t[w0], 3), "t1": _r(t[w1], 3), "held_frac": _r(held.mean(), 3),
                               "slip_mm_max": _r(dp[held].max() if held.any() else None, 1),
                               "slip_mm_end": _r(dp[-1], 1), "slip_deg_max": _r(ang[held].max() if held.any() else None, 1),
                               "tilt_change_deg_max": _r(att[w0:w1 + 1].max(), 1)}
        m = float(mass_kg) if mass_kg else None
        up = held & (F_sup[w0:w1 + 1] <= SUPPORT_N) & (dz[w0:w1 + 1] > 2.0)
        if m and up.sum() >= 3:
            g_vec = np.array([0.0, 0.0, -9.81])
            acc = np.gradient(np.gradient(p, t, axis=0), t, axis=0)
            k = 5
            if len(acc) > k:                                                   # 5-frame moving average (60 Hz log)
                acc = np.stack([np.convolve(acc[:, i], np.ones(k) / k, mode="same") for i in range(3)], axis=1)
            lf_dyn = m * np.linalg.norm(acc[w0:w1 + 1] - g_vec, axis=1)
            Fw = F_hand[w0:w1 + 1]
            ratio = Fw[up] / (m * 9.81)
            rdyn = Fw[up] / np.maximum(lf_dyn[up], 1e-6)
            h0, h1 = _frame(t, tstart("bench_hold")), _frame(t, tend("bench_hold"))
            hs = None
            if h0 is not None and h1 is not None and h1 > h0:
                hm = (F_hand[h0:h1 + 1] >= ON_N) & (F_sup[h0:h1 + 1] <= SUPPORT_N) & (dz[h0:h1 + 1] > 2.0)
                if hm.sum() >= 3:
                    hs = float(np.median(F_hand[h0:h1 + 1][hm] / (m * 9.81)))
            he = None                                            # at the end of the hold
            if h1 is not None:
                lo = max(0, h1 - 5)
                if np.median(F_hand[lo:h1 + 1]) >= ON_N and np.median(F_sup[lo:h1 + 1]) <= SUPPORT_N:
                    he = float(np.median(F_hand[lo:h1 + 1]) / (m * 9.81))
            s0 = _frame(t, tstart("bench_shake"))
            s1 = _frame(t, tend("bench_unturn") or tend("bench_turn") or tend("bench_shake"))
            smin = None
            if s0 is not None and s1 is not None and s1 > s0:
                sm = (F_hand[s0:s1 + 1] >= ON_N) & (F_sup[s0:s1 + 1] <= SUPPORT_N) & (dz[s0:s1 + 1] > 2.0)
                if sm.sum() >= 3:                                  # 5-frame running median, then its minimum
                    v = F_hand[s0:s1 + 1][sm] / (m * 9.81)
                    v = np.array([np.median(v[max(0, i - 2):i + 3]) for i in range(len(v))])
                    smin = float(v.min())
            rated = m >= GRIP_LOAD_MIN_KG
            out["grip_load"] = {
                "hold_end": _r(he, 2), "shake_min": _r(smin, 2),
                "definition": "sum of the hand-object contact normal forces / load (v2)",
                "hold_static": _r(hs, 2), "pair_equiv_gf_lf": _r(hs / 2.0, 2) if hs is not None else None,
                "dyn_median": _r(np.median(rdyn), 2), "dyn_p95": _r(np.percentile(rdyn, 95), 2),
                "median": _r(np.median(ratio), 2), "p95": _r(np.percentile(ratio, 95), 2), "max": _r(ratio.max(), 2),
                "normal_sum_med_N": _r(np.median(Fw[up]), 2), "rated": bool(rated),
                "human_band_derived": list(HUMAN_GRIP_LOAD), "friction_floor_derived": list(FRICTION_FLOOR),
                "in_human_band": (bool(HUMAN_GRIP_LOAD[0] <= hs <= HUMAN_GRIP_LOAD[1]) if (rated and hs is not None)
                                  else None),
                "x_human_top": _r(hs / HUMAN_GRIP_LOAD[1], 2) if (rated and hs is not None) else None,
                "crushing": bool(hs > CRUSH_X * HUMAN_GRIP_LOAD[1]) if (rated and hs is not None) else None}
    # contacts and penetrations
    out["hand_table"] = {"max_N": _r(log.force(hand_links, "table").max(), 2) if "table" in names else 0.0}
    d, tt = _depth_max(log, hand_links, "table") if "table" in names else (0.0, None)
    out["hand_table"].update({"depth_mm_max": _r(d, 1), "t": _r(tt, 3)})
    d, tt = _depth_max(log, hand_links, name)
    out["hand_object_depth_mm_max"] = _r(d, 1)
    out["hand_object_depth_t"] = _r(tt, 3)
    out["other_hand_object_max_N"] = _r(log.force(other_hand, name).max(), 2)
    out["body_object_max_N"] = _r(log.force([l for l in links if l not in hand_links], name).max(), 2)
    # timing
    t0 = min([v.get("t_start") for v in steps.values() if v.get("t_start") is not None] or [None]) \
        if any(v.get("t_start") is not None for v in steps.values()) else None
    out["time_to_grasp_s"] = _r(tend(grasped_step) - t0, 2) if stages["grasped"] and t0 is not None else None
    out["start_attitude_tilt_deg"] = _r(math.degrees(math.acos(max(-1.0, min(1.0, R[0, 2, 2])))), 1)
    out["end"] = {"xy_err_mm": _r(1e3 * np.linalg.norm(p[-1, :2] - xy0), 1), "dz_mm": _r(dz[-1], 1),
                  "placed_rule_attitude_deg": _r(att_pl[-1], 1), "placed_rule_dz_mm": _r(1e3 * dz_pl[-1], 1),
                  "attitude_change_deg": _r(att[-1], 1), "rotation_deg": _r(rot[-1], 1), "hand_N": _r(F_hand[-1], 2), "speed_mps": _r(v_end, 3)}
    out["lift_max_mm"] = _r(dz.max(), 1)
    # human-likeness before the lift: the object pushed / tipped by the approach and closure (a person does not
    # shove the object before closing), from the start to the end of the grasped step
    fg = _frame(t, tend(grasped_step)) if tend(grasped_step) is not None else None
    if fg is not None:
        out["pre_grasp"] = {"pushed_mm": _r(1e3 * np.linalg.norm(p[:fg + 1, :2] - xy0, axis=1).max(), 1),
                            "tilt_deg_max": _r(att[:fg + 1].max(), 1), "lifted_mm": _r(dz[:fg + 1].max(), 1)}
    # human-likeness, from the harness metrics
    h = harness or {}
    seg = ((h.get("contacts") or {}).get(name) or {}).get("segments") or {}
    out["digits_on"] = {k: (v or {}).get("on_frac") for k, v in seg.items()}
    out["n_digits_on"] = int(sum(1 for k, v in seg.items() if k != "palm" and ((v or {}).get("on_frac") or 0) >= 0.5))
    out["palm_on"] = bool(((seg.get("palm") or {}).get("on_frac") or 0) >= 0.5)
    out["self_penetration_mm"] = (h.get("self_penetration") or {}).get("depth_mm")
    sm = h.get("smoothness") or {}
    out["ldlj"] = {k: (v or {}).get("ldlj") for k, v in sm.items()}
    out["speed_peaks"] = {k: (v or {}).get("n_peaks") for k, v in sm.items()}
    fam_steps = [k for k in sm if not k.startswith("bench_") and (steps.get(k) or {}).get("t_end") is not None
                 and tend(grasped_step) is not None and float(steps[k]["t_end"]) <= float(tend(grasped_step)) + 1e-6]
    out["approach_stops"] = int(sum(len((sm.get(k) or {}).get("stops") or []) for k in fam_steps))   # stop-go count
    jm = (h.get("joint_margins") or {}).get(f"{side}_thumb") or {}
    out["thumb_margin_deg"] = jm.get("min_margin_deg")
    try:
        out["timing"] = timing(t, hp, F_hand, F_sup, dz, steps, grasped_step)
    except Exception as e:                                  # noqa: BLE001
        out["timing"] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _in(v, band):
    return None if v is None or band is None else bool(band[0] <= v <= band[1])


def timing(t, hp, F_hand, F_sup, dz, steps: dict, grasped_step: str) -> dict:
    """Human-likeness timing of the grasp (module comment above HUMAN_TIMING): movement onset, first contact, lift-off;
    approach duration, wrist speed at first contact, contact -> lift-off, peak approach speed and its timing, and
    LDLJ / speed peaks per sub-movement (reach, grasp, lift). Each value with `in_band` against the human band."""
    from hoigenbench.harness.metrics import ldlj, n_peaks, speed_profile
    t = np.asarray(t, float)
    hp = np.asarray(hp, float)
    s = speed_profile(t, hp)
    T = len(t)
    on = np.nonzero(F_hand > ON_N)[0]
    fc = int(on[0]) if len(on) else None
    fo = None
    if fc is not None:
        mv = np.nonzero(s[:fc + 1] >= ONSET_MPS)[0]
        fo = int(mv[0]) if len(mv) else None
    fl = None
    if fc is not None:
        # lift-off WHILE HELD: a knocked-over object that hops off the table is not a lift (the hand on it >= ON_N)
        up = np.nonzero((dz[fc:] >= LIFTOFF_MM) & (F_sup[fc:] <= SUPPORT_N) & (F_hand[fc:] >= ON_N))[0]
        fl = int(up[0]) + fc if len(up) else None
    tend = lambda n: (steps.get(n) or {}).get("t_end")
    tstart = lambda n: (steps.get(n) or {}).get("t_start")
    ev = {"t_onset": _r(t[fo], 3) if fo is not None else None, "t_first_contact": _r(t[fc], 3) if fc is not None else None,
          "t_liftoff": _r(t[fl], 3) if fl is not None else None}
    out: dict = {"events": ev, "thresholds": {"onset_mps": ONSET_MPS, "contact_N": ON_N, "liftoff_mm": LIFTOFF_MM,
                                              "support_N": SUPPORT_N}}
    out["approach_s"] = _r(t[fc] - t[fo], 3) if (fc is not None and fo is not None) else None
    out["wrist_speed_contact_mps"] = _r(s[fc], 3) if fc is not None else None
    out["contact_to_lift_s"] = _r(t[fl] - t[fc], 3) if (fl is not None and fc is not None) else None
    gs0 = tstart(grasped_step)
    out["grasp_step_to_lift_s"] = _r(t[fl] - float(gs0), 3) if (fl is not None and gs0 is not None) else None
    if fc is not None and fo is not None and fc > fo + 2:
        k = int(np.argmax(s[fo:fc + 1])) + fo
        out["approach_peak_mps"] = _r(s[k], 3)
        out["approach_t_peak_frac"] = _r((t[k] - t[fo]) / max(t[fc] - t[fo], 1e-6), 3)
        out["wrist_speed_contact_frac_peak"] = _r(s[fc] / max(s[k], 1e-6), 3)
    else:
        out["approach_peak_mps"] = out["approach_t_peak_frac"] = out["wrist_speed_contact_frac_peak"] = None
    lift_end = tend("bench_lift")
    fle = _frame(t, lift_end) if lift_end is not None else None
    segs = {"reach": (fo, fc), "grasp": (fc, fl), "lift": (fl, fle if (fle is not None and fl is not None and fle > fl)
                                                           else None)}
    sub = {}
    for k, (a, b) in segs.items():
        if a is None or b is None or b - a < 10:                # < 10 frames (1/6 s): no LDLJ
            sub[k] = {"T_s": _r(t[b] - t[a], 3) if (a is not None and b is not None) else None, "ldlj": None,
                      "n_peaks": None, "path_mm": None}
            continue
        seg_s = s[a:b + 1]
        sub[k] = {"T_s": _r(t[b] - t[a], 3), "ldlj": _r(ldlj(t[a:b + 1], hp[a:b + 1]), 2), "n_peaks": int(n_peaks(seg_s)),
                  "path_mm": _r(1e3 * float(np.sum(np.linalg.norm(np.diff(hp[a:b + 1], axis=0), axis=1))), 1),
                  "peak_mps": _r(seg_s.max(), 3)}
    out["submovements"] = sub
    H = HUMAN_TIMING
    out["in_band"] = {
        "contact_to_lift_s": _in(out["contact_to_lift_s"], H["contact_to_lift_s"]["band"]),
        "wrist_speed_contact_mps": _in(out["wrist_speed_contact_mps"], H["wrist_speed_contact_mps"]["band"]),
        "approach_s": _in(out["approach_s"], H["approach_s"]["band"]),
        "approach_peak_mps": _in(out["approach_peak_mps"], H["approach_peak_mps"]["band"]),
        "ldlj_reach": _in(sub["reach"]["ldlj"], H["ldlj_reach"]["band"]),
        "ldlj_lift": _in(sub["lift"]["ldlj"], H["ldlj_lift"]["band"])}
    if out["contact_to_lift_s"] is not None:
        out["contact_to_lift_x_human_top"] = _r(out["contact_to_lift_s"] / H["contact_to_lift_s"]["band"][1], 2)
    return out


ACTUATE_TOL_FRAC = 0.2    # chosen: within 20 % of the commanded travel of the target at the end of each actuate
ACTUATE_STAGES = ("contact", "grasped", "opened", "closed", "released", "home")


def compute_actuate(log, steps: dict, name: str, side: str, grasped_step: str, release_steps: list[str],
                    q_open: float, q_closed: float, open_steps: list[str], close_steps: list[str],
                    harness: dict | None = None) -> dict:
    """Stages of the fixture protocol from the log: the joint's q (extra/<name>_q, the fixture's own state)."""
    t = np.asarray(log.t, float)
    links = list(log.meta["link_names"])
    hand_links = [l for l in links if l.startswith(SIDE_NAME[side] + "Hand")]
    F_hand = log.force(hand_links, name)
    key = f"extra/{name}_q"
    q = np.asarray(log.arrays[key], float).reshape(len(t), -1)[:, 0] if key in log.arrays else None
    st = lambda n: (steps.get(n) or {}).get("status")
    tend = lambda n: (steps.get(n) or {}).get("t_end")
    tstart = lambda n: (steps.get(n) or {}).get("t_start")
    travel = abs(float(q_open) - float(q_closed))
    tol = ACTUATE_TOL_FRAC * travel
    out: dict = {"thresholds_chosen": {"tol_frac_of_travel": ACTUATE_TOL_FRAC}, "q_open": _r(q_open, 4),
                 "q_closed": _r(q_closed, 4), "tol": _r(tol, 4)}
    stages = {"contact": bool((F_hand > ON_N).any()), "grasped": st(grasped_step) == "done"}

    def at_end(names, target):
        ends = [tend(n) for n in names if tend(n) is not None]
        if q is None or not ends:
            return None, None, None
        fr = _frame(t, max(ends))
        t0 = min([tstart(n) for n in names if tstart(n) is not None] or [None]) if names else None
        return float(abs(q[fr] - target)), (float(max(ends) - t0) if t0 is not None else None), fr

    if q is None:
        out["error"] = f"no {key} in the log (the fixture must publish its joint q)"
        stages.update({"opened": False, "closed": False})
    else:
        eo, to, fo = at_end(open_steps, q_open)
        ec, tc, fc = at_end(close_steps, q_closed)
        stages["opened"] = bool(eo is not None and eo <= tol and stages["grasped"])
        stages["closed"] = bool(stages["opened"] and ec is not None and ec <= tol)
        out.update({"open_err": _r(eo, 4), "open_s": _r(to, 2), "close_err": _r(ec, 4), "close_s": _r(tc, 2),
                    "q_start": _r(q[0], 4), "q_end": _r(q[-1], 4),
                    "q_reached_max_frac": _r((np.max((q - q_closed) * np.sign(q_open - q_closed))) / travel, 3)
                    if travel > 0 else None})
        if fo is not None:
            a = _frame(t, min([tstart(n) for n in open_steps if tstart(n) is not None]))
            seg = F_hand[a:fo + 1]
            out["open_hand_N"] = {"median": _r(np.median(seg), 2), "max": _r(seg.max(), 2)} if len(seg) else None
    stages["released"] = bool(release_steps) and all(st(s) == "done" for s in release_steps) and F_hand[-1] < SUPPORT_N
    stages["home"] = st("bench_home") == "done"
    reached = None
    for s in ACTUATE_STAGES:
        if not stages[s]:
            break
        reached = s
    out["stages"], out["stage_reached"] = stages, reached
    out["stage_index"] = (ACTUATE_STAGES.index(reached) + 1) if reached else 0
    out["hand_force_max_N"] = _r(F_hand.max(), 2)
    h = harness or {}
    seg = ((h.get("contacts") or {}).get(name) or {}).get("segments") or {}
    out["digits_on"] = {k: (v or {}).get("on_frac") for k, v in seg.items()}
    out["self_penetration_mm"] = (h.get("self_penetration") or {}).get("depth_mm")
    out["ldlj"] = {k: (v or {}).get("ldlj") for k, v in (h.get("smoothness") or {}).items()}
    return out
