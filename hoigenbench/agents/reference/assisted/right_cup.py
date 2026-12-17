"""Assisted reference controller, RIGHT hand / CUP phase: reach, cylindrical grasp that stabilises the cup on the table
through the pour, release, retreat. Plus the shared reach primitive (`plan_reach` / `run_path`) and dev scaffolds.
A validation tool, never shown to a model under test.

Phase generators take the policy instance P (a drink_water_scripted.Policy subclass) and yield actions:
    cup_reach(P)    straight Cartesian min-jerk reach (IK waypoints) from wherever the right hand is to the "touch"
                    pose: palm on the cup's right side (azimuth cfg az, palm normal horizontal), thumb up, open hand
    cup_close(P)    close_mode "thumbpath" (default): palm on; one closed-loop wrist correction; the thumb follows a
                    planned collision-free path round the OUTSIDE of the cup's near side to a pose below the rim
                    (THUMB_PATH, planned on a hand-only scene); fingers wrap; wrist servo
                    (palm pressed 4 mm). Index left straight (3 long fingers). Grip effort 0.3.
    cup_hold(P, until)  keep the grasp until until() (pour finished) or a timeout
    cup_release(P)  open the hand at low arm stiffness, retreat along the palm normal and up, park

The trunk lean ramps in WITH the cup reach (reach(..., trunk_goal=lean_targets(P)); integration: the lean starts after
E7). Shared trunk posture: TRUNK_LEAN (Spine1_flex +0.25 rad on its init value, Spine2_flex 0.15 rad). The cup is out of
reach of the right arm with the DWS lean (0.15, 0.08); the integrated controller should set this lean once at the start
and keep it (the trunk moves the bottle held by the left hand).

Scaffolds (Hooks for devtools.run):
    CapLater(spot, t_drop)  the cap off the bottle, hovering 1 cm above `spot` (no table contact), set down at t_drop:
                            gives a real E7 (cap on table) at a chosen time, so the rubric's R->cup reach [E7, E8] is
                            measured like in the full task
    ScaffoldPour(...)       an object-level pour (mocap-held bottle) with the assist's bottle holder,
                            from the bottle's rest pose, coming from the bottle's (-x) side, then set down and let go

Demo (from t = 0, scaffolds as above, water on by default):
    .venv/bin/python -m hoigenbench.agents.reference.assisted.right_cup results/assist_dev/right_cup/demo [--no-water]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from hoigenbench.agents.reference import drink_water_scripted as DWS
from hoigenbench.agents.reference import grasps as GL
from hoigenbench.agents.reference.assisted.devtools import CapOff
from hoigenbench.sim.objects._geom import inside_profile, profile_volume, quat_mul, quat_to_mat
from hoigenbench.sim.objects.base import Hook

D = math.radians
minjerk = DWS.minjerk

TRUNK_LEAN = {"Spine1_flex": 0.25, "Spine2_flex": 0.15}      # Spine1 relative to its init target, Spine2 absolute

Q_GRASP_LEANEARLY = (55.4, 4.4, 12.7, 53.5, -9.0, -28.3, -12.1)   # arm at the touch in final_water_leanearly

CFG = dict(
    az=-20.0,            # deg, azimuth of the palm around the cup axis (0 = +x side, -90 = near side)
    tilt=-12.0,          # deg, cylinder-axis tilt across the palm (POWER test: -15); >0 = fingers lower, forearm higher
                         # (> -10 puts the thumb metacarpal on the rim: it then props the palm off the cup)
    grasp_z=0.046,       # m, grasp centre height above the cup base (wrist >= 3.1 cm above the table: forearm capsule)
    ff=(-0.004, 0.0015, -0.007),   # m, feedforward on the reach goal: the wrist ends ~(+4, -1.5, +7) mm off its target
                                   # (trunk under the lean + arm tracking); measured on this reach, corrected at close
    touch_in=-0.008,     # m, reach target: palm this far past the cup surface (< 0: stand-off; the close closes it)
    close_in=0.002,      # m, palm target during the close (corrected with the measured wrist error)
    elbow_z=0.83,        # m, soft IK target for the elbow (keeps the forearm off the table edge)
    elbow_w=0.3,
    reach_T=1.3,         # s, reach duration (straight line, min-jerk)
    grip_close=0.3,      # grip effort while closing / holding (cup 0.2 kg, stays on the table)
    grip_hold=0.3,
    press=0.0,           # m, extra palm push along the palm normal while the fingers close
    cx=-0.088,           # m, cup axis along the hand's finger axis (hand frame x; POWER test -0.072); less negative =
                         # cup nearer the thumb: fingers wrap further round, thumb nearer the cup's near side
    arm_stiff=1.5,       # R_arm stiffness during the close / hold (low: the arm cannot shove the cup)
    index=(20.0, 0.3),   # index MCP flex (deg) and curl in the close: nearly straight (its knuckle is at the rim; curled
                         # (75, 2.3) it hooks over the rim into the opening and sits in the stream)
    thumb_shape=(-30.0, -30.0, 0.0, 0.0, 0.0),    # thumb while palm + fingers close (folded back); 4step: CYL_SHAPE
    thumb_close=(40.0, 30.0, -5.0, 6.0, 70.0),   # thumb cmc_flex, cmc_abd, cmc_opp, mcp, ip (deg) closed; 4step: CYL_CLOSE
                                                  # (-5, 35, 30, 20, 40), whose tip stands over the rim and hit the bottle
    grip_thumb=0.3,
    close_T=(0.5, 0.4),  # s, (palm + fingers, thumb)
    corr_min=0.004,      # m, wrist errors below this are not corrected at the close
    path_T=0.12,         # s per thumb waypoint (thumbpath)
    press_end=0.004,     # m, palm pushed further in after the wrap (thumbpath)
    servo_n=4,           # closed-loop wrist corrections after the wrap (thumbpath; 2 left the palm off with the lean at E7)
    q_grasp=Q_GRASP_LEANEARLY,   # deg (shoulder_flex, abd, rot, elbow, pron, wrist_flex, wrist_dev): canonical arm posture at the
                         # touch; Q_GRASP_LEANEARLY = the validated run's; None = IK from the current posture
    palm_t=0.024,        # m, palm surface below the hand frame (POWER geometry 0.024; the pads make it ~0.031)
    approach_dz=0.0,     # m, reach and palm step this much above the grasp height; the first servo step then lowers the
                         # hand (the forearm lands on the table instead of sliding on it: its friction stalls the servo)
    close_mode="thumbpath",  # "2step" (default): palm+fingers / thumb: the cup stays within 2.8 deg through a full pour, no
                         # spill, no bottle contact, but the thumb stays on the palm side (wrap gap > 200 deg): NO E8.
                         # "4step" (+ set index=[75,2.3] arm_stiff=1 press=0.004 thumb_shape=[-30,22,24,-10,0]
                         # thumb_close=[-5,35,30,20,40]): cyl holds (E8, C5) but the cup tilts ~9 deg and the thumb tip
                         # hits the pouring bottle (C8 2 s, spill 25 %).
    pregrasp=0.0,        # m, pre-grasp stand-off: the reach ends this far further out along the palm normal (hand
                         # already in the touch orientation, thumb folded), then a straight approach_T move along the
                         # palm normal to the touch pose. 0 = the old single reach. Opt-in: 0.05
                         # stops the 34-36 deg tip (cup <= 5 deg) but the palm then never reaches the
                         # cup (wrist 15-30 mm out, 13-15 mm high: forearm / hand edge on the table; thumb2 props the
                         # palm off), so no E8: worse for the score until the palm contact is solved
    approach_T=0.7,      # s, the straight approach from the pre-grasp pose (stops early once the palm touches)
    q_goal_refine=False,  # refine the goal IK after the canonical-posture pass (the q_grasp pull alone left 21-29 mm of
                         # goal error in integration); the conductor's P.q_goal_refine=True also turns it on. Alone it
                         # made the tip worse (62 deg, grasps/D/refine_nw): the wrist lag, not the IK error, dominates
    palm_seek=0.0,       # m, after the palm step: step the wrist in along the palm normal until the palm touches, at most
                         # this far (0 = off)
    servo_follow=0.0,    # m, the wrist servo follows the cup's horizontal displacement up to this far (0 = fixed goal)
    hold_max=40.0,       # s, cup_hold timeout
    release_T=0.5,
    retreat=(0.07, 0.05),    # m, retreat along -palm normal, then up
    retreat_T=0.9,
)

# ---- library grasp (grasps.py): Large Diameter (type 1) placed by GL.palm_frame on the cup body ----------------------
LIB = dict(   # fast profile (E8 3.3 s, E12 3-5 s earlier; 92.7 / 94.3, C5/X5 4/4)
    grasp="lib",         # "lib" (default): the grasp-library path below (GL.VARIANTS["cup"]: shape + placement);
                         # "legacy": the calibrated thumb-path grasp (CFG), e.g. HGB_CUP_LIB='{"grasp":"legacy"}'
                         # Validated: integrated no-water and water runs
    gtype=1,             # Feix type (1 Large Diameter)
    az=-20.0,            # deg, contact azimuth (outward normal) around the cup axis, from world +x
    h=0.052,             # m, contact height above the cup base (REGIONS cup.body 0.046; integrated: at 0.046 the
                         # forearm on the table holds the wrist ~10 mm high and the palm comes on late (E8 +2-4 s))
    radius=None,         # m, None: the cup's outer radius at h (cup_radius_at)
    tilt=8.0,            # deg, knuckle line vs the axis (thumb end distal; library default 15). The wrist sits
                         # h - cx sin(tilt) above the table: the forearm capsule (r 29 mm, ends 5 mm short of the wrist)
                         # lands on the table below ~32 mm (the root cause of the legacy grasp's failures)
    standoff=0.04,       # m, pre-grasp: the palm this far out along the outward normal
    via_up=0.05,         # m, the reach passes this high above the standoff pose (over and down)
    reach_T=1.2,         # s, reach to the standoff pose
    settle_max=0.3,      # s, at the standoff: wait for the wrist to converge, then correct the measured offset
    corr_max=0.05,       # m, clip of that correction (0.03 left 13-24 mm at the standoff in some runs: grasps/D/J*)
    approach_T=0.5,      # s, straight approach along the palm normal
    extra_in=0.010,      # m, approach goal past the planned palm pose (G.approach press; VARIANTS["cup"] 0.010)
    stop_on_palm=False,  # stop the approach at the first palm contact (test_grasps: on a free object that leaves it on
                         # the hypothenar edge, 6 mm off the palm centre; go on to the pressed pose instead)
    close_T=(0.4, 0.4, 0.3),   # s, close 0 -> 0.6 (fingers), -> 1 (thumb), squeeze
    squeeze=0.0,         # rad past contact (PD preload; the cup recipe's palm-pull fingers need none)
    thumb_squeeze=None,
    thumb_close=1.0,     # the thumb's close stops here (< 1: less metacarpal push on the free cup)
    thumb_final=None,    # (cmc flex, abd, opp, mcp, ip) deg: replaces the library's closed thumb
    thumb_path=None,     # list of thumb waypoints (deg) run after the close (e.g. THUMB_PATH + [thumb_close])
    thumb_env=False,     # True / "clip": keep the thumb inside the natural envelope (THUMB_ENV)
    variant="cup",       # GL.VARIANTS name ("cup"): shape AND placement from the library recipe
    standoff_iters=2,    # extra closed-loop corrections at the standoff (until the wrist is within 4 mm)
    hold_step=0.003,     # m, palm servo during the hold: step in when the palm is off (2 mm steps left
                         # the palm off 3 s of the pour, C5 2/4; the hand sat ~1 mm further out than before)
    hold_step_max=0.012,  # m, cap on the accumulated inward steps
    pos_servo_n=2,       # closed-loop wrist corrections (measured wrist -> planned pose, following the cup up to
                         # follow_max) after the descent, after the thumb path and (servo_n) after the squeeze
    follow_max=0.01,
    servo_in=None,       # m, the position servo's goal this far past the contact pose (None: extra_in)
    final_dz=0.025,      # m, standoff + approach this far above the grasp pose, then a vertical final descent
    final_dz_T=0.3,
    fingers_final=None,  # (MCP flex deg, curl) for middle / ring / little at close 1 (None: the library's wrap)
    thumb_pre=None,      # (deg) thumb held here until the close / path (legacy OPEN_HAND: (-30, -30, 0, 0, 0))
    thumb_first=False,   # run thumb_path before the fingers wrap (legacy order)
    cx=None,             # m, cup axis distal of the wrist (None: the library's cyl_cx; the legacy calibration 0.088)
    index=None,          # (MCP flex deg, curl) for the index at close 1 (None: the library's wrap)
    q_refine=True,       # refine the standoff IK after the canonical-posture pass (J4: standoff 10 mm vs 24 mm off)
    q_nom=Q_GRASP_LEANEARLY,   # canonical arm posture (deg, ARM_IK order) for the standoff IK (None: IK from the
                         # current posture; at tilt 12 that left ~10 deg of wrist rotation error)
    taper=0.0,           # x the cup's side slope: lean the hand pose so the palm lies on the slanted side (1 = match)
    grip_thumb=0.3,      # thumb grip effort
    press=0.003,         # m, wrist pushed in along the palm normal with the squeeze (keeps the palm on)
    grip=0.3,            # grip effort while closing / holding (the 0.2 kg cup stays on the table)
    arm_stiff=2.0,       # R_arm stiffness during approach / close / hold
    elbow_z=0.88,        # m, soft IK target for the elbow (forearm sloping up to the wrist)
    elbow_w=0.0,         # (> 0 fought the canonical posture: 10 deg of wrist rotation error at tilt 12)
    servo_n=2,           # closed-loop wrist corrections after the squeeze (palm pressed `press`)
    grip_boost=None,     # dict(step, max): on palm-off hold ticks raise the middle/ring/little grip by step (to max)
    servo_reset=True,    # reset the hold servo's inward-step budget whenever the palm is on again (default:
                         # with palm_seat / palm_band / little_grip, C5 4/4 + X5 4/4 in 2 water seeds,
                         # cyl 100 % in 5 no-water seeds)
    place_over=None,     # dict: overrides of the variant's placement kwargs (e.g. {"press": 0.002}: the approach
                         # pushed the free cup 10 mm past contact; a palm touching high on the cup tipped it 13-17 deg
                         # at ~2 N before the fingers closed, nw_pg_az25 / nw_dz_az25)
    approach_clear=None,  # m: raised approach stops this far outside the contact pose, then down, then in (None: off)
    press_T=0.4,
    track_n=None,        # with approach_clear: closed-loop path tracking (wrist_track) in this many segments per move
    app_off_z=None,      # m: clip of the standoff offset's z part carried into the approach goal (None: no clip)
    descent_stop=None,   # N: stop the final vertical descent once the hand pushes the cup this hard (None: off)
    little_grip=0.15,    # R_little grip effort while closing / holding (None: grip)
    pos_gain=1.6,        # lead on the position servo (the fast profile, default)
    pos_servo_tol=None,  # m: after the descent, correct the wrist until within this of the planned pose (max
    pos_servo_max=6,     #   pos_servo_max corrections), before the close
    cmc_arch=None,       # (ring, little) deg: CMC flexion targets once the fingers wrap (little CMC at -7, limit -5)
    press_steps=0,       # with approach_clear: press in at the grasp height in this many steps (stop on palm contact)
    press_step_T=0.15,
    press_palm_N=2.0,
    press_dz=0.0,        # m: do the press-in this far above the grasp height, then descend (forearm off the table)
    press_extra=0.0,     # m: after the press steps, keep stepping in 3 mm at a time until the palm touches (bounded)
    precheck_replan=False,   # re-plan right before the close if the cup moved > replan_tol since planning
    replan_standoff=False,   # re-plan the grasp at the standoff if the cup moved > replan_tol since planning
    regrasp=0,           # retries: no palm after the close + seating -> open, back off, re-plan, grasp again
    release_quiet=True,  # True / dict(quiet_s, drop_frac, tol, max_tilt): release on PourQuiet (pour over, bottle
                         # clear) or the conductor's pour_done, whichever first
    lean_first=False,     # ramp the trunk lean (lean_in, ~1.4 s) before the reach; False: only as the reach's trunk goal
    path_T=0.08,         # s per thumb-path step of the close / release (None: CFG path_T 0.12)
    synergy=None,        # dict: one coarticulated reach + close (motion.plan_reach_to_grasp) instead of
                         # standoff / approach / close. Keys: T, close_T, close_tau, close_dist, lift, a_peak, stiff,
                         # home, contact, seat_N, lean, servo_n (palm robustness stays on top)
    palm_band=(2.0, 60.0),   # (lo, hi) N: the hold servo steps in below lo, out (1 mm) above hi (None: (0.5, 25); a
                         # seated palm sits at 30-40 N, so hi 25 walked it off the cup 1 mm per tick: nw_abd_az24.5)
    palm_seat=dict(palm_min=2.0, t1_min=3.0, step=3.0, max=9.0, joints="abd", seat_n=6),
                         # dict: thumb-metacarpal relief when the palm is off the cup. The cup sits between the
                         # far-side fingers and the thumb METACARPAL (Thumb1, 20-35 N); 1 mm of hand placement decides
                         # whether the palm or Thumb1 takes the near side (once: palm off 67 % of the pour). Keys:
                         # palm_min (N), t1_min (N), step (deg per servo tick), max (deg), joints ("abd" / "flex" /
                         # "both"), seat_n (seat ticks after the close, before "closed")
    release_T=0.5,
    retreat=(0.07, 0.05),
    retreat_T=0.9,
    thumb_smooth=True,   # the thumb path of the close / release as ONE continuous trajectory (play_path) instead of
                         # per-waypoint 0.08 s moves (a 12 Hz stutter). Default from 2026-11-09 20:45: water seeds
                         # cupw/tsw2_az24.5 / 25 94.56 / 95.27 vs batch7 94.55 / 93.75, all events (fluid off, soft
                         # limits); the first version (thumb path + finger wrap merged, no wrist correction between)
                         # lost E8 in 3 of 3 seeds (tsw_*)
    retreat_external=False,  # cup_phase ends after the release without the retreat; the caller blends cup_retreat_step(P)
                         # into its next reach (fluid.blend), e.g. through a clearance via-point to the table cap
    preset=None,         # a PRESETS name: a set of LIB keys applied on top of LIB (then HGB_CUP_LIB / cfg["lib"] on top)
    shape_over=None,     # dict: overrides of the variant's shape kwargs (GL.VARIANTS[variant]["shape"])
)

# canonical arm posture (deg, ARM_IK order) at the cup_clear grasp: IK on the scene at azimuth +20, tilt -5, h ~45 mm with
# the cup lean (forearm ~20 mm above the table, every joint >= 19 deg from its limits)
Q_GRASP_CLEAR = (65.6, 14.6, 16.6, 48.7, -22.4, 17.6, 5.7)
PRESETS = {
    # forearm-clear cup grasp with an in-line thumb (in development): GL.VARIANTS["cup_clear"], palm on the
    # far-right side; stepwise reach / close (validation of the grasp itself)
    "clear_step": dict(variant="cup_clear", az=20.0, h=0.043, q_nom=Q_GRASP_CLEAR, extra_in=0.006, thumb_smooth=True),
    # the same grasp reached in ONE coarticulated movement (motion.plan_reach_to_grasp): transport, wrist rotation, trunk
    # lean and hand preshape together, the closure triggered by the time to contact during the deceleration, the cup
    # kept out of the hand's path (keep_out capsule), the forearm kept off the table (arm_zmin); a blended release
    "clear": dict(variant="cup_clear", az=20.0, h=0.043, q_nom=Q_GRASP_CLEAR, extra_in=0.006, settle_closed=0.15,
                  release_blend=True,
                  # arrival (oc3_25, no water): within 1-3 mm of the planned grasp pose (wc_*: 8-13 mm high) with a
                  # clearance via-point 7 cm out / 1.5 cm up instead of the keep-out's 17 cm arc, the homing on the
                  # measured wrist-goal error from 75 % of the movement once slower than 12 cm/s, the arm stiffened
                  # over the deceleration, the closure started within 2 cm (time to contact 0.25 s), 4 mm low
                  synergy=dict(T=1.4, close_T=0.7, close_tau=0.25, close_dist=0.02, lift=0.03, approach_len=0.05,
                               tpv=0.38, q_nom=True, w_q_nom=3e-4, stiff=1.4, home=True, home_tau=0.12, lean=True,
                               servo_n=2, keep_r=0.005, clear_to=0.6, via=dict(out=0.07, up=0.015), dz=-0.004,
                               u_home=0.75, v_still=0.12, stiff_end=2.0)),
}
_LIB_ENV = {}


def lib_cfg(cfg=None) -> dict:
    """LIB (+ its preset) with the overrides in cfg["lib"] (a dict; the legacy CFG keys of the same names do not apply
    here). Order: LIB, PRESETS[preset], HGB_CUP_LIB, cfg["lib"]."""
    over = dict((cfg or {}).get("lib") or {})
    preset = over.get("preset", _LIB_ENV.get("preset", LIB.get("preset")))
    return {**LIB, **(PRESETS[preset] if preset else {}), **_LIB_ENV, **over}


if os.environ.get("HGB_CUP_LIB"):          # dev only: JSON overrides of LIB for A/B runs through the conductor
    _LIB_ENV = json.loads(os.environ["HGB_CUP_LIB"])
    LIB.update(_LIB_ENV)

if os.environ.get("HGB_CUP_CFG"):          # dev only: JSON overrides of CFG for A/B runs through the conductor
    CFG.update(json.loads(os.environ["HGB_CUP_CFG"]))

# IK joints: the arm without the clavicle. With clav_elev / clav_prot free, IK raised and protracted the clavicle into
# Neck1 (self-contact up to 400 N) and the wrist ended 37 mm above its target; the clavicles stay at 0.
ARM_IK = tuple(j for j in DWS.ARM if not j.startswith("clav"))
CLAV0 = {"clav_elev": 0.0, "clav_prot": 0.0}

R_CYL_C_XY = np.array([-0.072, 0.0])          # cylinder centre in the RIGHT hand frame (fingers -x, palm -z, thumb -y)
PALM_T = 0.024                                # palm surface below the hand frame origin (POWER test geometry)


# ---- small helpers -------------------------------------------------------------------------------------------------
def solve(P, side, tasks, w_nom=1e-3):
    """P.solve without the clavicle joints."""
    k = sync_cmd(P)
    joints = [f"{side}_{j}" for j in ARM_IK]
    err = k.ik(tasks, joints, q_nom=k.get(joints), w_nom=w_nom, iters=300)
    return dict(zip(joints, k.get(joints))), err


def cmd_dict(P) -> dict:
    return {n: P.tgt[P.idx[n]] for n in P.names if P.kin.qadr[P.idx[n]] >= 0}


LIMB = ("clav", "shoulder", "elbow", "forearm", "wrist", "thumb", "index", "middle", "ring", "little")


def sync_cmd(P, sides=("R", "L")):
    """Private model at the live state (root, trunk, objects), with the arms and hands of `sides` at their commanded
    targets. The trunk stays at its MEASURED pose: under the forward lean it sits ~1.6 deg per spine joint short of its
    targets, which put the wrist 37 mm above an IK goal planned on the commanded trunk."""
    k = P.kin
    k.sync(P.obs["mj_qpos"])
    k.set_joints({n: v for n, v in cmd_dict(P).items() if n[:2] in tuple(f"{s}_" for s in sides)
                  and n[2:].startswith(LIMB)})
    return k


def hand_pose(P, side="R"):
    hand = "RightHand" if side == "R" else "LeftHand"
    i = P.links.index(hand)
    return P.obs["link_pos"][i].copy(), DWS.quat_wxyz_to_R(P.obs["link_quat"][i])


def cup_radius_at(C, z):
    """Outer radius of the (tapered) cup at height z above its base (inner profile + wall)."""
    cup = C["objects"]["cup"]
    prof = np.asarray(cup["interior_profile"], float)
    r_in = float(np.interp(z, prof[:, 0], prof[:, 1]))
    wall = float(cup["outer_radius"]) - float(prof[-1, 1])
    return r_in + wall


def tilt_of(R) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))


# ---- the reach primitive (shared) ----------------------------------------------------------------------------------
# steady-state shortfall of the trunk under the forward lean (measured: actual = target - this), rad
TRUNK_SAG = {"Spine1_flex": math.radians(1.9), "Spine2_flex": math.radians(1.6), "Chest_flex": math.radians(1.3)}


def plan_reach(P, side, p_goal, R_goal, extra_goal_tasks=(), via=None, n_wp=10, w_rot=0.3, w_nom_path=3e-3,
               trunk_goal=None, q_goal_nom=None, refine=None):
    """IK waypoints for a straight (or via-point quadratic Bezier) wrist path from the commanded pose to (p_goal,
    R_goal), orientation slerped. The goal is solved first (with extra_goal_tasks, e.g. an elbow-height task); each
    waypoint is solved with a nominal posture that blends start and goal joints, so the arm configuration moves
    monotonically while the wrist follows the line. Returns (joints, s_grid, Q (n_wp+1, nj), goal_err_m)."""
    hand = "RightHand" if side == "R" else "LeftHand"
    k = sync_cmd(P)
    joints = [f"{side}_{j}" for j in ARM_IK]
    q0 = k.get(joints)
    p0, R0 = k.body(hand)
    # trunk_goal (targets, e.g. the lean ramping in with the reach): plan on the trunk it will actually reach (target -
    # TRUNK_SAG), interpolated along the path like the targets are
    tr_names = list(trunk_goal) + [j for j in TRUNK_SAG if trunk_goal and j not in trunk_goal] if trunk_goal else []
    tr0 = k.get(tr_names) if tr_names else np.zeros(0)
    tr1 = np.array([(trunk_goal.get(j, P.tgt[P.idx[j]])) - TRUNK_SAG.get(j, 0.0) for j in tr_names]) if tr_names \
        else np.zeros(0)

    def set_trunk(s_):
        if tr_names:
            k.set_joints(dict(zip(tr_names, tr0 + s_ * (tr1 - tr0))))
    set_trunk(1.0)
    goal_tasks = [(hand, (0, 0, 0), p_goal, 1.0), ("rot", hand, R_goal, w_rot)]
    if q_goal_nom is not None:    # a canonical goal posture (deg, ARM_IK order): the same arm configuration whatever the start
        qn = np.radians(np.asarray(q_goal_nom, float))
        k.set_joints(dict(zip(joints, qn)))
        k.ik(goal_tasks, joints, q_nom=qn, w_nom=1e-2, iters=400)
        if P.__dict__.get("q_goal_refine", False) if refine is None else refine:
            # (integration) the canonical posture picks the branch; a weakly regularised pass then reaches the goal
            # (in the integrated run the strong pull toward q_grasp left 21-29 mm of goal error: the reach ended
            # 57-65 mm off and the thumb tipped the cup 34 deg)
            if extra_goal_tasks:      # soft tasks (elbow height: keeps the forearm off the table) shape it first
                k.ik(goal_tasks + list(extra_goal_tasks), joints, q_nom=k.get(joints), w_nom=1e-4, iters=300)
            k.ik(goal_tasks, joints, q_nom=k.get(joints), w_nom=1e-4, iters=300)
    elif extra_goal_tasks:          # soft tasks (elbow height) shape the posture, then a pass without them hits the goal
        k.ik(goal_tasks + list(extra_goal_tasks), joints, q_nom=q0, w_nom=1e-3, iters=400)
        k.ik(goal_tasks, joints, q_nom=k.get(joints), w_nom=1e-3, iters=200)
    else:
        k.ik(goal_tasks, joints, q_nom=q0, w_nom=1e-3, iters=400)
    qg = k.get(joints)
    pg_real, _ = k.body(hand)
    goal_err = float(np.linalg.norm(pg_real - p_goal))
    sl = Slerp([0.0, 1.0], Rot.from_matrix(np.stack([R0, R_goal])))
    k.set_joints(dict(zip(joints, q0)))
    Q = [q0]
    s_grid = np.linspace(0.0, 1.0, n_wp + 1)
    for s in s_grid[1:-1]:
        set_trunk(s)
        if via is None:
            p = p0 + s * (p_goal - p0)
        else:
            v = np.asarray(via, float)
            p = (1 - s) ** 2 * p0 + 2 * s * (1 - s) * v + s ** 2 * p_goal
        k.ik([(hand, (0, 0, 0), p, 1.0), ("rot", hand, sl(s).as_matrix(), w_rot)], joints,
             q_nom=q0 + s * (qg - q0), w_nom=w_nom_path, iters=150)
        Q.append(k.get(joints))
    Q.append(qg)
    P.log.append((P.obs["t"], "plan_reach", side, round(goal_err, 4)))
    return joints, s_grid, np.array(Q), goal_err


def run_path(P, joints, s_grid, Q, T, shape=None, shape_side=None, stiff=None, grip=None, until=None):
    """Follow planned waypoints with one min-jerk time scaling over T s (cubic spline through the waypoints in s);
    finger / other targets in `shape` (dict, optionally side-prefixed) and the channels blend with the same s."""
    spl = CubicSpline(s_grid, Q, axis=0, bc_type="natural")
    ids = np.array([P.idx[j] for j in joints])
    start = P.tgt.copy()
    goal = P.vec(shape, shape_side) if shape else start.copy()
    s0, g0 = P.stiff.copy(), P.grip.copy()
    s1 = s0 if stiff is None else P.chan(stiff, DWS.STIFF, s0)
    g1 = g0 if grip is None else P.chan(grip, DWS.GRIPS, g0)
    n = max(1, int(round(T * P.hz)))
    for i in range(1, n + 1):
        s = minjerk(i / n)
        tgt = start + s * (goal - start)
        tgt[ids] = np.clip(spl(s), P.lo[ids], P.hi[ids])
        P.tgt = tgt
        P.stiff = s0 + s * (s1 - s0)
        P.grip = g0 + s * (g1 - g0)
        yield P.action()
        if until is not None and until():
            return True
    return False


def play_path(P, goals, Ts, stiff=None, grip=None, side=None):
    """ONE continuous trajectory through the target dicts `goals` (from the current targets), segment i lasting Ts[i]
    s: a clamped cubic spline through the waypoints on cumulative-time knots, timed by one min-jerk profile over
    sum(Ts), so the hand passes through the waypoints without stopping at each (a chain of per-waypoint min-jerk moves
    stops every waypoint: the thumb path's 0.08 s steps were a visible 12 Hz stutter)."""
    goals = [{(f"{side}_{k}" if side else k): v for k, v in g.items()} for g in goals]
    keys = sorted(set().union(*[set(g) for g in goals]))
    ids = np.array([P.idx[k] for k in keys])
    Q = [P.tgt[ids].copy()]
    for g in goals:
        Q.append(np.array([g.get(k, Q[-1][j]) for j, k in enumerate(keys)], float))
    Ts = [float(x) for x in (Ts if hasattr(Ts, "__len__") else [Ts] * len(goals))]
    knots = np.concatenate([[0.0], np.cumsum(Ts)]) / max(sum(Ts), 1e-9)
    spl = CubicSpline(knots, np.array(Q), axis=0, bc_type="clamped")
    s0, g0 = P.stiff.copy(), P.grip.copy()
    s1 = s0 if stiff is None else P.chan(stiff, DWS.STIFF, s0)
    g1 = g0 if grip is None else P.chan(grip, DWS.GRIPS, g0)
    n = max(1, int(round(sum(Ts) * P.hz)))
    for i in range(1, n + 1):
        u = minjerk(i / n)
        tgt = P.tgt.copy()
        tgt[ids] = np.clip(spl(u), P.lo[ids], P.hi[ids])
        P.tgt = tgt
        P.stiff = s0 + u * (s1 - s0)
        P.grip = g0 + u * (g1 - g0)
        yield P.action()


def reach(P, side, p_goal, R_goal, T, shape=None, extra_goal_tasks=(), via=None, stiff=None, grip=None, until=None,
          trunk_goal=None, q_goal_nom=None, refine=None):
    """plan_reach + run_path: the recommended reach (straight wrist line, min-jerk, one submovement). trunk_goal:
    trunk targets that ramp in with the same profile (planned on the trunk they will actually reach)."""
    joints, sg, Q, err = plan_reach(P, side, p_goal, R_goal, extra_goal_tasks, via=via, trunk_goal=trunk_goal,
                                    q_goal_nom=q_goal_nom, refine=refine)
    if trunk_goal:
        shape = {**(shape or {}), **trunk_goal}
    return (yield from run_path(P, joints, sg, Q, T, shape=shape, stiff=stiff, grip=grip, until=until))


# ---- the cup grasp geometry ----------------------------------------------------------------------------------------
def cup_grasp(P, cfg=None):
    """Grasp frame: (c_w grasp centre on the cup axis, Rg hand rotation, n_w palm normal (horizontal, into the cup),
    wrist_at(offset) -> hand-frame origin target)."""
    cfg = {**CFG, **(cfg or {})}
    cp, _ = P.op("cup")
    a = D(cfg["az"])
    n_w = -np.array([math.cos(a), math.sin(a), 0.0])
    ax_h = -Rot.from_rotvec([0, 0, D(cfg["tilt"])]).apply([0, 1, 0])
    Rg = DWS.frame_from(ax_h, [0, 0, -1], [0, 0, 1], n_w)
    r = cup_radius_at(P.C, cfg["grasp_z"])
    c_h = np.array([cfg["cx"], R_CYL_C_XY[1], -(cfg["palm_t"] + r)])
    c_w = cp + np.array([0, 0, cfg["grasp_z"]])

    def wrist_at(off_n=0.0, off=(0, 0, 0)):
        return c_w + off_n * n_w + np.asarray(off, float) - Rg @ c_h
    return c_w, Rg, n_w, wrist_at


def elbow_task(P, wrist, cfg):
    """Soft elbow target (RightForeArm origin): out to the right, back, raised to elbow_z."""
    return ("RightForeArm", (0, 0, 0), np.array([wrist[0] + 0.12, wrist[1] - 0.18, cfg["elbow_z"]]), cfg["elbow_w"])


def palm_on(P, obj="cup", thr=0.3):
    return P.hand_forces("R", obj).get("RightHand", 0.0) > thr


def r_hand(d: dict) -> dict:
    return {f"R_{k}": v for k, v in d.items()}


# open hand for the reach: fingers straight, thumb metacarpal folded BEHIND the palm plane (cmc_abd -30): with
# CYL_OPEN's -10 it met the rim before the palm met the cup and tipped the cup
OPEN_HAND = {**DWS.thumb(-30, -30, 0, 0, 0), **DWS.fingers(0, 0.0, 0)}
# thumb waypoints (cmc_flex, cmc_abd, cmc_opp, mcp, ip; deg) from the folded-open thumb to the near side of the cup,
# planned collision-free on FK + geom distances in a hand-only scene
THUMB_PATH = [(-28, -15, 2, 11, -18), (-20, 1, -5, 18, -15), (-26, 16, -8, 18, 3), (-16, 33, -9, 36, 8),
              (-3, 40, -1, 41, 19), (7, 40, -1, 37, 26), (27, 39, -14, 15, 9), (40, 37, -14, 11, 24),
              (40, 38, -9, 27, 57)]       # for tilt -12, grasp_z 0.044, cx -0.088 (wrist ~26 mm above the table)
CUP_FCLOSE = {**DWS.fingers(90, 2.9), "index_mcp_flex": D(75), "index_curl": 2.3}   # index stays under the rim


def cup_reach(P, cfg=None):
    """Reach from the current right-hand pose to the touch pose in one straight min-jerk movement, opening the hand
    on the way; stops early once the palm touches the cup."""
    cfg = {**CFG, **(cfg or {})}
    P.phase = "R_cup_reach"
    c_w, Rg, n_w, wrist_at = cup_grasp(P, cfg)
    goal = wrist_at(cfg["touch_in"])
    P.cup_frame = (c_w, Rg, n_w)
    P.cup_goal = goal
    P.cup_pos0 = P.op("cup")[0].copy()
    goal = goal + np.asarray(cfg["ff"], float) + np.array([0, 0, cfg["approach_dz"]])
    refine = bool(cfg["q_goal_refine"] or P.__dict__.get("q_goal_refine", False))
    if cfg["pregrasp"] > 0:
        # pre-grasp: the reach ends pregrasp further out along the palm normal, already in the touch orientation;
        # then a straight move in along the palm normal (the fingers and thumb never sweep across the cup)
        pre = goal - cfg["pregrasp"] * n_w
        yield from reach(P, "R", pre, Rg, cfg["reach_T"], shape=r_hand(OPEN_HAND),
                         extra_goal_tasks=[elbow_task(P, pre, cfg)], stiff={"R_arm": 1.0},
                         grip={k: 1.0 for k in DWS.GRIPS[:5]}, trunk_goal=lean_targets(P), q_goal_nom=cfg["q_grasp"],
                         refine=refine)
        debug_pose(P, "pregrasp", P.cup_goal - cfg["pregrasp"] * n_w, Rg)
        yield from reach(P, "R", goal, Rg, cfg["approach_T"], extra_goal_tasks=[elbow_task(P, goal, cfg)],
                         q_goal_nom=cfg["q_grasp"], refine=refine, until=lambda: palm_on(P))
    else:
        yield from reach(P, "R", goal, Rg, cfg["reach_T"], shape=r_hand(OPEN_HAND),
                         extra_goal_tasks=[elbow_task(P, goal, cfg)], stiff={"R_arm": 1.0},
                         grip={k: 1.0 for k in DWS.GRIPS[:5]}, trunk_goal=lean_targets(P), q_goal_nom=cfg["q_grasp"],
                         refine=refine)
    debug_pose(P, "touch", P.cup_goal, Rg)


def lean_targets(P) -> dict:
    """The trunk lean the cup grasp needs, as targets (a no-op if it is already in)."""
    i0 = np.asarray(P.info["init_targets"], float)
    return DWS.spine_lean(P, float(i0[P.idx["Spine1_flex"]]) + TRUNK_LEAN["Spine1_flex"], TRUNK_LEAN["Spine2_flex"])


def debug_pose(P, label, goal, Rg):
    """Log goal vs commanded (FK of the targets) vs actual wrist pose."""
    k = sync_cmd(P)
    pc, Rc = k.body("RightHand")
    pa, Ra = hand_pose(P)
    ang = lambda A, B: round(math.degrees(Rot.from_matrix(A @ B.T).magnitude()), 1)
    P.log.append((round(P.obs["t"], 3), label, {"goal": np.round(goal, 4).tolist(), "cmd_err_mm": round(1000 * float(np.linalg.norm(pc - goal)), 1),
                  "act_err_mm": round(1000 * float(np.linalg.norm(pa - goal)), 1), "act_minus_goal_mm": np.round(1000 * (pa - goal), 1).tolist(),
                  "cmd_rot_err_deg": ang(Rc, Rg), "act_rot_err_deg": ang(Ra, Rg),
                  "knuckle_h_above_cup_base_mm": {n: round(1000 * float(P.lp(f"RightHand{n}2")[2] - P.op("cup")[0][2]), 1)
                                                  for n in ("Index", "Middle", "Ring", "Pinky")},
                  "joints_cmd_minus_act_deg": {j: round(math.degrees(P.tgt[P.idx[f"R_{j}"]] - P.obs["qpos"][P.info["joint_names"].index(f"R_{j}")]), 1) for j in DWS.ARM},
                  "trunk_cmd_minus_act_deg": {j: round(math.degrees(P.tgt[P.idx[j]] - P.obs["qpos"][P.info["joint_names"].index(j)]), 1) for j in ("Spine1_flex", "Spine2_flex", "Chest_flex")}}))


def cup_close(P, cfg=None):
    """Close the power grasp on the standing cup, short (the rubric's R->cup reach runs until the grasp has held, so
    the close is part of that reach's smoothness): (1) palm onto the surface (a residual wrist error > corr_min is
    corrected in the same move) while the long fingers wrap, thumb still folded back; (2) thumb closes; low effort."""
    cfg = {**CFG, **(cfg or {})}
    P.phase = "R_cup_close"
    gc = {k: cfg["grip_close"] for k in DWS.GRIPS[:5]}
    c_w, Rg, n_w = P.cup_frame
    k = sync_cmd(P)
    p_cmd, _ = k.body("RightHand")
    p_act, _ = hand_pose(P)
    corr = np.clip(P.cup_goal + np.array([0, 0, cfg["approach_dz"]]) - p_act, -0.015, 0.015)
    if np.linalg.norm(corr) < cfg["corr_min"]:
        corr = np.zeros(3)
    tgt = p_cmd + corr + (cfg["close_in"] - cfg["touch_in"] + cfg["press"]) * n_w
    sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), tgt, 1.0), ("rot", "RightHand", Rg, 0.3)])
    P.log.append((round(P.obs["t"], 3), "close_corr_mm", np.round(1000 * corr, 1).tolist()))
    if cfg["close_mode"] == "thumbpath":
        # hand-only calibration: palm on, thumb along a collision-free path round the OUTSIDE of the
        # cup's near side (it starts folded back above the rim and ends below it), thumb closes, fingers wrap, palm
        # pressed press_end further in
        yield from P.move({**sol, **r_hand(OPEN_HAND)}, cfg["close_T"][0], grip=gc, stiff={"R_arm": cfg["arm_stiff"]})
        yield from wrist_servo(P, cfg, 0.0, 0.25)
        if cfg.get("palm_seek", 0.0) > 0:
            # closed loop on the palm contact, not on the wrist position: step the wrist in along the palm normal
            # until the palm touches (integration: the wrist ends 15-30 mm out and 13-15 mm high, palm off the cup)
            step, moved = 0.002, 0.0
            while not palm_on(P) and moved < cfg["palm_seek"]:
                moved += step
                k = sync_cmd(P)
                p_cmd, _ = k.body("RightHand")
                sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd + step * n_w, 1.0), ("rot", "RightHand", Rg, 0.3)])
                yield from P.move(sol, 0.08)
            P.cup_goal = P.cup_goal + moved * n_w      # the servo keeps the found depth
            P.log.append((round(P.obs["t"], 3), "palm_seek_mm", round(1000 * moved, 1), bool(palm_on(P))))
        if cfg.get("thumb_smooth"):
            yield from play_path(P, [DWS.thumb(*wp) for wp in THUMB_PATH] + [DWS.thumb(*cfg["thumb_close"])],
                                 [cfg["path_T"]] * len(THUMB_PATH) + [0.4], side="R",
                                 grip={**gc, "R_thumb": cfg["grip_thumb"]})
        else:
            for wp in THUMB_PATH:
                yield from P.move(DWS.thumb(*wp), cfg["path_T"], side="R")
            yield from P.move(DWS.thumb(*cfg["thumb_close"]), 0.4, side="R", grip={**gc, "R_thumb": cfg["grip_thumb"]})
        yield from wrist_servo(P, cfg, 0.0, 0.25)
        yield from P.move({**CUP_FCLOSE, "index_mcp_flex": D(cfg["index"][0]), "index_curl": cfg["index"][1]}, 0.45,
                          side="R")
        P.grip = P.chan({**{k_: cfg["grip_hold"] for k_ in DWS.GRIPS[:5]}, "R_thumb": cfg["grip_thumb"]}, DWS.GRIPS,
                        P.grip)
        for _ in range(cfg["servo_n"]):
            yield from wrist_servo(P, cfg, cfg["press_end"], 0.25)
        return
    if cfg["close_mode"] == "4step":
        yield from P.move({**sol, **r_hand(DWS.CYL_MID)}, 0.45, grip=gc, stiff={"R_arm": cfg["arm_stiff"]})
        yield from P.move(DWS.thumb(*cfg["thumb_shape"]), 0.3, side="R")
        yield from P.move({**CUP_FCLOSE, "index_mcp_flex": D(cfg["index"][0]), "index_curl": cfg["index"][1]}, 0.45,
                          side="R")
        yield from P.move(DWS.thumb(*cfg["thumb_close"]), 0.45, side="R", grip={**gc, "R_thumb": cfg["grip_thumb"]})
        yield from P.move({}, 0.2, grip={**{k: cfg["grip_hold"] for k in DWS.GRIPS[:5]}, "R_thumb": cfg["grip_thumb"]})
        return
    fingers = {**CUP_FCLOSE, "index_mcp_flex": D(cfg["index"][0]), "index_curl": cfg["index"][1],
               **DWS.thumb(*cfg["thumb_shape"])}
    yield from P.move({**sol, **r_hand(fingers)}, cfg["close_T"][0], grip=gc, stiff={"R_arm": cfg["arm_stiff"]})
    yield from P.move(DWS.thumb(*cfg["thumb_close"]), cfg["close_T"][1], side="R",
                      grip={**gc, "R_thumb": cfg["grip_thumb"]})
    yield from P.move({}, 0.15, grip={**{k: cfg["grip_hold"] for k in DWS.GRIPS[:5]}, "R_thumb": cfg["grip_thumb"]})


def wrist_servo(P, cfg, press, T):
    """One closed-loop step on the wrist: command the arm so the MEASURED wrist goes to the planned cup-relative grasp
    pose (+ press along the palm normal), following the cup if it moved. The closing fingers push the compliant arm
    off the cup (13 mm in the first port of the hand-only grasp), which loses the palm contact."""
    c_w, Rg, n_w = P.cup_frame
    goal = P.cup_goal + press * n_w           # fixed: following the cup turned a push into a runaway
    if cfg.get("servo_follow", 0.0) > 0:      # ... follow it horizontally, but at most servo_follow (no runaway): the
        # thumb nudges the cup ~7 mm off the palm in integration and a fixed goal never brings the palm back
        d = (P.op("cup")[0] - P.cup_pos0) * np.array([1.0, 1.0, 0.0])
        n = float(np.linalg.norm(d))
        goal = goal + (d if n <= cfg["servo_follow"] else d * cfg["servo_follow"] / n)
    k = sync_cmd(P)
    p_cmd, _ = k.body("RightHand")
    p_act, _ = hand_pose(P)
    err = np.clip(goal - p_act, -0.015, 0.015)
    sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd + err, 1.0), ("rot", "RightHand", Rg, 0.3)])
    P.log.append((round(P.obs["t"], 3), "servo_err_mm", np.round(1000 * err, 1).tolist()))
    yield from P.move(sol, T)


def cup_hold(P, until=None, cfg=None):
    cfg = {**CFG, **(cfg or {})}
    P.phase = "R_cup_hold"
    yield from P.hold(cfg["hold_max"], until=until)


def cup_release(P, cfg=None):
    """Open the hand at low arm stiffness (fingers extend away from the far side, thumb lifts off), then retreat
    along -palm normal and up in one straight move, then a little further up and out."""
    cfg = {**CFG, **(cfg or {})}
    P.phase = "R_cup_release"
    c_w, Rg, n_w = P.cup_frame
    if cfg["close_mode"] == "thumbpath":
        # fingers open first, then the thumb leaves along its path reversed (straight to OPEN_HAND it swept over the
        # rim and tipped the cup)
        yield from P.move(r_hand(DWS.fingers(0, 0.0, 0)), cfg["release_T"], stiff={"R_arm": 0.7},
                          grip={k: 1.0 for k in DWS.GRIPS[:5]})
        if cfg.get("thumb_smooth"):
            yield from play_path(P, [DWS.thumb(*wp) for wp in THUMB_PATH[::-1]], cfg["path_T"], side="R")
        else:
            for wp in THUMB_PATH[::-1]:
                yield from P.move(DWS.thumb(*wp), cfg["path_T"], side="R")
    yield from P.move(r_hand(OPEN_HAND), cfg["release_T"], stiff={"R_arm": 0.7}, grip={k: 1.0 for k in DWS.GRIPS[:5]})
    p, R = hand_pose(P)
    goal = p - cfg["retreat"][0] * n_w + np.array([0, 0, cfg["retreat"][1]])
    P.phase = "R_cup_retreat"
    yield from reach(P, "R", goal, R, cfg["retreat_T"], stiff={"R_arm": 1.0})


# ---- the library grasp ---------------------------------------------------------------------------------------------
def lib_plan(P, lc):
    """Palm frame of the library grasp on the cup as it stands now: (pos, R, n_out, radius)."""
    cp, cR = P.op("cup")
    axis = cR[:, 2]
    r = lc["radius"] or cup_radius_at(P.C, lc["h"])
    if lc.get("variant"):
        ap = GL.approach(lc["gtype"], "R", axis, cp, r, region=(lc["h"], lc["az"]),
                         **{**GL.VARIANTS[lc["variant"]]["place"], **(lc.get("place_over") or {})})
    else:
        ap = GL.approach(lc["gtype"], "R", axis, cp, r, region=(lc["h"], lc["az"]), standoff=lc["standoff"],
                         press=lc["extra_in"], lift=lc["via_up"], tilt_deg=lc["tilt"], cx=lc.get("cx"))
    if lc.get("taper"):
        # the cup widens upward (side slope ~3.8 deg): a palm parallel to the axis touches only the rim, the lower
        # fingers then wrap less. Lean the whole hand pose about the horizontal tangent through the contact point so
        # the palm lies on the slanted side (palm normal tilted up by the slope)
        slope = math.atan2(cup_radius_at(P.C, 0.07) - cup_radius_at(P.C, 0.01), 0.06) * lc["taper"]
        n_out = -ap.direction
        t = np.cross(axis, n_out)
        t /= np.linalg.norm(t)
        Rt = Rot.from_rotvec(slope * t).as_matrix()
        if (Rt @ ap.direction)[2] < ap.direction[2]:
            Rt = Rt.T
        pc = ap.info["p_contact"]
        rot = lambda p: pc + Rt @ (np.asarray(p) - pc)
        ap.pre_pos, ap.pos, ap.contact_pos = rot(ap.pre_pos), rot(ap.pos), rot(ap.contact_pos)
        ap.above = None if ap.above is None else rot(ap.above)
        ap.R = Rt @ ap.R
        ap.direction = Rt @ ap.direction
    return ap, r


# natural thumb envelope: IP -5..35, MCP 0..45, CMC opposition <= 45, every joint >= 6 deg from its limit
THUMB_ENV = {"R_thumb_cmc_flex": (-24.0, 39.0), "R_thumb_cmc_abd": (-24.0, 34.0), "R_thumb_cmc_opp": (-9.0, 45.0),
             "R_thumb_mcp_flex": (0.0, 45.0), "R_thumb_ip_flex": (-5.0, 35.0)}


def thumb_env(q, mode=True):
    """Thumb targets clipped into THUMB_ENV; IP flexion beyond 35 deg is moved to the MCP (k_mcp = 0.7 per deg) so the
    tip still curls round the cup (mode "clip": plain clipping)."""
    q = dict(q)
    if mode == "margin":
        # keep every thumb joint >= 8 deg from its hard limits (tuck -22 / -22 instead of -30 / -30, closed CMC flex
        # 37 / abd 31 instead of 40 / 30-38), but leave the IP curl (70 deg: the tip round the cup below the rim; at the
        # envelope's 35 the palm never touched, CT1 / CT2)
        for k, (lo, hi) in {"R_thumb_cmc_flex": (-22.0, 37.0), "R_thumb_cmc_abd": (-22.0, 31.0)}.items():
            q[k] = float(np.clip(q[k], D(lo), D(hi)))
        return q
    ip, mcp = math.degrees(q["R_thumb_ip_flex"]), math.degrees(q["R_thumb_mcp_flex"])
    if mode != "clip" and ip > THUMB_ENV["R_thumb_ip_flex"][1]:
        mcp += 0.7 * (ip - THUMB_ENV["R_thumb_ip_flex"][1])
    q["R_thumb_mcp_flex"] = D(mcp)
    for k, (lo, hi) in THUMB_ENV.items():
        q[k] = float(np.clip(q[k], D(lo), D(hi)))
    return q


def variant_shape(lc) -> dict:
    """The shape kwargs of lc's library variant, with lc["shape_over"] on top."""
    return {**GL.VARIANTS[lc["variant"]]["shape"], **(lc.get("shape_over") or {})}


def lib_shape(lc, r, close, squeeze=0.0):
    """GL.shape; the thumb stops at close thumb_close (its metacarpal otherwise drives the free cup off the palm)."""
    if lc.get("variant"):          # a named library recipe (GL.VARIANTS[...]["shape"])
        q = GL.shape(lc["gtype"], "R", r, close=close, **variant_shape(lc))
        if lc.get("cmc_arch"):
            # palm arch: ring / little metacarpals flexed (deg) once the fingers wrap, so the cup pushing on the
            # hypothenar does not hyperextend the little CMC past its -5 deg limit (M7; it sat at -7 in the hold)
            f = min(1.0, max(0.0, (close - 0.4) / 0.6))
            for k_, v in zip(("R_ring_cmc_flex", "R_little_cmc_flex"), lc["cmc_arch"]):
                q[k_] = f * D(v)
        return thumb_env(q, lc["thumb_env"]) if lc.get("thumb_env") else q
    q = GL.shape(lc["gtype"], "R", r, close=close, squeeze=squeeze, tilt_deg=lc["tilt"],
                 thumb_squeeze=lc["thumb_squeeze"])
    tc = lc.get("thumb_close", 1.0)
    if close > tc:
        qt = GL.shape(lc["gtype"], "R", r, close=tc, tilt_deg=lc["tilt"])
        q.update({k: v for k, v in qt.items() if k.startswith("R_thumb")})
    if lc.get("index") and close > 0:
        # index MCP flex (deg) / curl at close 1: nearly straight keeps its tip out of the cup opening (its knuckle is
        # at the rim on this short cup)
        f = min(1.0, close / 0.6)
        q0 = GL.shape(lc["gtype"], "R", r, close=0.0, tilt_deg=lc["tilt"])
        q["R_index_mcp_flex"] = q0["R_index_mcp_flex"] + f * (D(lc["index"][0]) - q0["R_index_mcp_flex"])
        q["R_index_curl"] = q0["R_index_curl"] + f * (lc["index"][1] - q0["R_index_curl"])
    if lc.get("fingers_final") and close > 0:
        # middle / ring / little closed to (MCP flex deg, curl) instead of the chord shape (legacy CUP_FCLOSE: (90, 2.9),
        # flexed past contact so the low-effort fingers pull the free cup onto the palm)
        f = min(1.0, close / 0.6)
        q0 = GL.shape(lc["gtype"], "R", r, close=0.0, tilt_deg=lc["tilt"])
        for d in ("middle", "ring", "little"):
            for k, v in ((f"R_{d}_mcp_flex", D(lc["fingers_final"][0])), (f"R_{d}_curl", lc["fingers_final"][1])):
                q[k] = q0[k] + f * (v - q0[k])
    names5 = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
    if lc.get("thumb_pre") and close <= lc.get("thumb_close", 1.0) + 1e-9:
        # thumb held at thumb_pre (deg; e.g. folded behind the palm plane) until the thumb path takes over
        q.update({f"R_{n}": D(v) for n, v in zip(names5, lc["thumb_pre"])})
    if lc.get("thumb_final"):
        # the thumb closes to thumb_final (cmc flex, abd, opp, mcp, ip; deg) instead: flexed, not opposed, so the
        # metacarpal stays in the palm plane (opposed, it props the free cup off the palm centre)
        names = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
        q0 = GL.shape(lc["gtype"], "R", r, close=0.0, tilt_deg=lc["tilt"])
        ct = max(0.0, (min(close, 1.0) - 0.4) / 0.6)
        for n, v in zip(names, lc["thumb_final"]):
            k = f"R_{n}"
            q[k] = q0[k] + ct * (D(v) - q0[k])
    return q


def wrist_to(P, p_goal, Rg, T, until=None, stiff=None, lc=None):
    """One straight IK move of the right wrist (from the commanded pose) to p_goal; elbow task kept."""
    tasks = [("RightHand", (0, 0, 0), p_goal, 1.0), ("rot", "RightHand", Rg, 0.3)]
    if lc is not None and lc["elbow_w"] > 0:
        tasks.append(("RightForeArm", (0, 0, 0), np.array([p_goal[0] + 0.12, p_goal[1] - 0.18, lc["elbow_z"]]),
                      lc["elbow_w"] * 0.1))
    sol, _ = solve(P, "R", tasks)
    return (yield from P.move(sol, T, until=until, stiff=stiff))


def wrist_track(P, p_goal, Rg, T, bias, n=5, k=0.7, lc=None, until=None):
    """Closed-loop straight wrist move: n segments along the line from the MEASURED wrist to p_goal; each segment
    commands waypoint + bias, then bias += k * (waypoint - measured wrist) (integral path tracking, |bias| <= 30 mm per
    axis). Open-loop moves sagged / lagged 10-20 mm off their line near the cup (nw_ac_az25: the hand dipped below the
    grasp height on the raised approach and tipped the free cup). Returns (bias, stopped)."""
    p0, _ = hand_pose(P)
    for i in range(1, n + 1):
        wp = p0 + (i / n) * (np.asarray(p_goal) - p0)
        stopped = yield from wrist_to(P, wp + bias, Rg, T / n, lc=lc, until=until)
        e = wp - hand_pose(P)[0]
        bias = np.clip(bias + k * e, -0.03, 0.03)
        if stopped:
            return bias, True
    return bias, False


def cup_lib_reach(P, cfg=None):
    """Reach for the library grasp: over and down to a standoff pose (palm `standoff` out along the outward normal,
    already in the grasp orientation, preshaped hand, elbow raised), settle and correct the measured wrist offset there,
    then a straight approach along the palm normal to the planned palm pose (+ extra_in), stopping at the palm."""
    lc = lib_cfg(cfg)
    P.phase = "R_cup_reach"
    ap, r = lib_plan(P, lc)
    pos, Rg, n_out = ap.contact_pos, ap.R, -ap.direction
    P.cup_frame = (pos, Rg, -n_out)
    P.cup_goal = pos
    P.cup_pos0 = P.op("cup")[0].copy()
    P.lib = dict(lc=lc, r=r, n_out=n_out, off=np.zeros(3), ap=ap)
    dz = np.array([0.0, 0.0, lc.get("final_dz", 0.0)])
    pre = ap.pre_pos + dz
    via = None if ap.above is None else ap.above + dz
    elbow = ("RightForeArm", (0, 0, 0), np.array([pre[0] + 0.12, pre[1] - 0.18, lc["elbow_z"]]), lc["elbow_w"])
    yield from reach(P, "R", pre, Rg, lc["reach_T"], shape=lib_shape(lc, r, 0.0), extra_goal_tasks=[elbow], via=via,
                     stiff={"R_arm": 1.0}, grip={k: 1.0 for k in DWS.GRIPS[:5]}, trunk_goal=lean_targets(P),
                     q_goal_nom=lc.get("q_nom"), refine=lc.get("q_refine", False) if lc.get("q_nom") else None)
    debug_pose(P, "standoff", pre, Rg)
    # settle, then correct the steady-state offset (trunk sag, gravity) here, where nothing is touched
    t_end = P.obs["t"] + lc["settle_max"]
    while P.obs["t"] < t_end and np.linalg.norm(hand_pose(P)[0] - pre) > 0.006:
        yield P.action()
    off = np.clip(pre - hand_pose(P)[0], -lc["corr_max"], lc["corr_max"])
    k = sync_cmd(P)
    p_cmd, _ = k.body("RightHand")
    off = off + (p_cmd - pre)            # commanded-vs-goal error too: the command that puts the wrist on `pre`
    off = np.clip(off, -lc["corr_max"], lc["corr_max"])
    P.lib["off"] = off
    yield from wrist_to(P, pre + off, Rg, 0.35, stiff={"R_arm": lc["arm_stiff"]}, lc=lc)
    # more corrections at the standoff (nothing touched here) until the measured wrist is within 4 mm: with the trunk /
    # left arm state of a given run the first correction left 13-15 mm (grasps/D/H5-H8: no palm on the cup)
    for _ in range(lc.get("standoff_iters", 0)):
        e = pre - hand_pose(P)[0]
        if np.linalg.norm(e) < 0.004:
            break
        off = np.clip(off + e, -lc["corr_max"], lc["corr_max"])
        P.lib["off"] = off
        yield from wrist_to(P, pre + off, Rg, 0.3, stiff={"R_arm": lc["arm_stiff"]}, lc=lc)
        yield from P.hold(0.15)
    debug_pose(P, "standoff_corr", pre, Rg)
    if lc.get("replan_standoff"):
        # the cup may have been bumped on the way in (fingertips swinging past it: jl3/w_az24.5, 7 mm): re-plan the
        # grasp on the cup as it stands now; the measured offset carries over
        cp_now = P.op("cup")[0]
        moved = cp_now - P.cup_pos0
        if np.linalg.norm(moved[:2]) > lc.get("replan_tol", 0.002):
            ap, r = lib_plan(P, lc)
            pos, Rg, n_out = ap.contact_pos, ap.R, -ap.direction
            P.cup_frame = (pos, Rg, -n_out)
            P.cup_goal = pos
            P.cup_pos0 = cp_now.copy()
            P.lib.update(r=r, n_out=n_out, ap=ap)
            P.log.append((round(P.obs["t"], 3), "lib_replan", np.round(1000 * moved, 1).tolist()))
    goal = ap.pos
    off_app = P.lib["off"].copy()
    if lc.get("app_off_z") is not None:
        # the standoff's sag correction carried into the approach: its z part (up to -18 mm) drove the descending hand
        # low into the cup and tipped it 17 deg (nw_pg_az25); clip it, the position servo corrects the rest
        off_app[2] = float(np.clip(off_app[2], -lc["app_off_z"], lc["app_off_z"]))
    clear = lc.get("approach_clear")
    if clear and dz[2] > 0:
        # in at the raised height only to `clear` outside the contact pose, straight down there, then in horizontally at
        # the grasp height to the pressed pose: pressing in at the raised height put the palm on the rim (z 46-75 mm)
        # and tipped the free cup away from the hand (nw_dz_az25, nw_pg_az25)
        p_out = ap.contact_pos + clear * n_out
        stop = None
        if lc.get("descent_stop"):
            stop = lambda: sum(P.hand_forces("R", "cup").values()) > lc["descent_stop"]
        if lc.get("track_n"):
            nt = lc["track_n"]
            b = off_app.copy()
            b, _ = yield from wrist_track(P, p_out + dz, Rg, lc["approach_T"], b, n=nt, lc=lc)
            b, _ = yield from wrist_track(P, p_out, Rg, lc.get("final_dz_T", 0.4) * 1.5, b, n=nt, lc=lc, until=stop)
            b, _ = yield from wrist_track(P, goal, Rg, lc.get("press_T", 0.4) * 1.5, b, n=max(2, nt // 2), lc=lc)
            P.lib["off"] = b
            off_app = b
            touched = False
        else:
            touched = yield from wrist_to(P, p_out + dz + off_app, Rg, lc["approach_T"], lc=lc)
            # press_dz: press in this far above the grasp height (the forearm rests on the table at the grasp height,
            # 70-75 N, and its friction stalled the press-in: w_ap2_az25.5), then descend the last press_dz
            hz = np.array([0.0, 0.0, lc.get("press_dz", 0.0)])
            yield from wrist_to(P, p_out + off_app + hz, Rg, lc.get("final_dz_T", 0.4), lc=lc, until=stop)
            p_out = p_out + hz
            goal = goal + hz
            if lc.get("press_steps"):
                # press in at the grasp height in small steps, stopping once the palm takes the cup (a single
                # press_T move pushed the free cup 13-16 mm, or tipped it 31 deg on the descent: w_clr_az24.5)
                n_st = int(lc["press_steps"])
                p0 = p_out + off_app
                for i_ in range(1, n_st + 1):
                    if palm_on(P, thr=lc.get("press_palm_N", 2.0)):
                        break
                    yield from wrist_to(P, p0 + (i_ / n_st) * (goal - p_out), Rg, lc.get("press_step_T", 0.15), lc=lc)
                    yield from P.hold(0.05)
                # the compliant arm lags the steps (w_ap_az25.5 ended 10-14 mm short, the closing thumb then pushed the
                # cup 22 mm): keep stepping in from the commanded pose until the palm takes the cup, bounded
                extra = 0.0
                while (not palm_on(P, thr=lc.get("press_palm_N", 2.0))
                       and extra < lc.get("press_extra", 0.0) - 1e-9):
                    k_ = sync_cmd(P)
                    p_cmd_, _ = k_.body("RightHand")
                    sol_, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd_ - 0.003 * n_out, 1.0),
                                             ("rot", "RightHand", Rg, 0.3)])
                    yield from P.move(sol_, 0.12)
                    yield from P.hold(0.08)
                    extra += 0.003
                P.log.append((round(P.obs["t"], 3), "press_in", {"palm": bool(palm_on(P, thr=lc.get("press_palm_N", 2.0))),
                                                                 "extra_mm": round(1000 * extra, 1)}))
                if hz[2] > 0:
                    k_ = sync_cmd(P)
                    p_cmd_, _ = k_.body("RightHand")
                    sol_, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd_ - hz, 1.0), ("rot", "RightHand", Rg, 0.3)])
                    yield from P.move(sol_, lc.get("final_dz_T", 0.4))
                goal = goal - hz
            else:
                yield from wrist_to(P, goal + off_app, Rg, lc.get("press_T", 0.4), lc=lc)
        dz = np.zeros(3)
    else:
        touched = yield from wrist_to(P, goal + dz + off_app, Rg, lc["approach_T"], lc=lc,
                                      until=(lambda: palm_on(P, thr=0.5)) if lc["stop_on_palm"] else None)
    if dz[2] > 0:
        # the approach runs final_dz above the grasp height (the forearm clear of the table: sliding on it, its
        # friction stalled the wrist 45-60 mm short in integration); then straight down onto the table / grasp pose
        stop = None
        if lc.get("descent_stop"):
            stop = lambda: sum(P.hand_forces("R", "cup").values()) > lc["descent_stop"]
        yield from wrist_to(P, goal + off_app, Rg, lc.get("final_dz_T", 0.4), lc=lc, until=stop)
    for _ in range(lc.get("pos_servo_n", 0)):
        yield from lib_pos_servo(P, lc, 0.25)
    if lc.get("pos_servo_tol"):
        # keep correcting (measured wrist -> planned pose) until within tol, before the close: a 10-15 mm leftover
        # puts the thumb metacarpal on the cup instead of the palm (nw_gb_az25, nw_h46_az25.5)
        for _ in range(lc.get("pos_servo_max", 6)):
            yield from P.hold(0.15)
            yield from lib_pos_servo(P, lc, 0.3)
            if P.lib.get("pos_err", 1.0) < lc["pos_servo_tol"]:
                break
    if lc.get("precheck_replan"):
        # just before the close: if the cup was pushed since planning, re-plan on its current pose and correct toward it
        cp_now = P.op("cup")[0]
        moved = cp_now - P.cup_pos0
        if np.linalg.norm(moved[:2]) > lc.get("replan_tol", 0.002):
            ap2, r2 = lib_plan(P, lc)
            P.cup_frame = (ap2.contact_pos, ap2.R, ap2.direction)
            P.cup_goal = ap2.contact_pos
            P.cup_pos0 = cp_now.copy()
            P.lib.update(r=r2, n_out=-ap2.direction, ap=ap2)
            P.log.append((round(P.obs["t"], 3), "lib_replan_close", np.round(1000 * moved, 1).tolist()))
            for _ in range(2):
                yield from lib_pos_servo(P, lc, 0.25)
    seek = lc.get("palm_seek", 0.0 if getattr(P, "c000", True) else 0.015)
    if seek and not palm_on(P, thr=lc.get("press_palm_N", 2.0)):
        # (2026-11-13) palm first, then close: one slow straight move of the wrist in along the palm normal (up to
        # `seek`, from the commanded pose) that stops when the palm takes the cup. On SMPL-X neutral the pressed pose
        # left the palm 17-25 mm off the cup and the closing fingers then held it there (no E8, dev/f1_nw); c000: off
        k_ = sync_cmd(P)
        p_cmd_, _ = k_.body("RightHand")
        sol_, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd_ - seek * n_out, 1.0), ("rot", "RightHand", Rg, 0.3)])
        p_start = hand_pose(P)[0]
        # (stopping as soon as any finger touched the cup left the palm off in 3 of 3 previews, dev/m*, o25)
        yield from P.move(sol_, 0.2 + seek / 0.04, until=lambda: palm_on(P, thr=lc.get("press_palm_N", 2.0)))
        yield from P.hold(0.05)
        P.log.append((round(P.obs["t"], 3), "palm_seek", {"palm": bool(palm_on(P, thr=lc.get("press_palm_N", 2.0))),
                                                          "moved_mm": round(1000 * float(np.linalg.norm(hand_pose(P)[0] - p_start)), 1)}))
    P.log.append((round(P.obs["t"], 3), "lib_approach", {"palm_touch": bool(touched), "off_mm": np.round(1000 * off, 1).tolist()}))
    debug_pose(P, "touch", pos, Rg)


def cup_syn_reach(P, cfg=None):
    """Reach and close as ONE coarticulated movement (motion.py, Jeannerod-style): the wrist follows one
    asymmetric bell-shaped transport straight from the current hand pose to the library grasp pose (arriving along the
    palm normal, no standoff stop), the trunk lean runs under the reach, the hand stays in the recipe's preshape
    (thumb tucked) during transport and closes (thumb path first, then the wrap) as the hand arrives. Afterwards the
    usual palm seating (palm_seat) and wrist corrections keep the grasp robust. Sets P.lib / P.cup_frame like
    cup_lib_reach + cup_lib_close."""
    from hoigenbench.agents.reference import motion as MO     # lazy: a motion.py edit cannot break default runs
    lc = lib_cfg(cfg)
    sy = lc["synergy"]
    P.phase = "R_cup_reach"
    cp, cR = P.op("cup")
    r = lc["radius"] or cup_radius_at(P.C, lc["h"])
    V = GL.VARIANTS[lc["variant"]]
    place = {k_: v for k_, v in {**V["place"], **(lc.get("place_over") or {})}.items() if k_ != "lift"}
    ap = GL.approach(lc["gtype"], "R", cR[:, 2], cp, r, region=(lc["h"], lc["az"]), **place)
    n_out = -ap.direction
    P.cup_frame = (ap.contact_pos, ap.R, ap.direction)
    P.cup_goal = ap.contact_pos
    P.cup_pos0 = cp.copy()
    P.lib = dict(lc=lc, r=r, n_out=n_out, off=np.zeros(3), ap=ap)
    syn = MO.HandSynergy.from_grasp(lc["gtype"], "R", r, **variant_shape(lc))
    gr = {**{k_: lc["grip"] for k_ in DWS.GRIPS[:5]}, "R_thumb": lc.get("grip_thumb", lc["grip"])}
    if lc.get("little_grip") is not None:
        gr["R_little"] = lc["little_grip"]
    tr = bool(sy.get("transport_only"))
    a0 = sy.get("a_peak", 0.0)
    plan = MO.plan_reach_to_grasp(P, "R", ap, syn, a_peak=a0, T=sy.get("T"),
                                  # transport_only: preshape during the transport, no closure inside the plan (every
                                  # coarticulated closure snapped the cup over); the stepwise close follows
                                  a_pre=a0 if tr else None, a_close=a0 if tr else 1.0,
                                  close_T=0.05 if tr else sy.get("close_T", 0.9),
                                  close_tau=None if tr else sy.get("close_tau"),
                                  close_dist=sy.get("close_dist"), lift=sy.get("lift", 0.06),
                                  approach_len=sy.get("approach_len", 0.06), tpv=sy.get("tpv", 0.38),
                                  # the goal IK pulled toward the stepwise path's canonical arm posture (without it the
                                  # transport ended shoulder abd -17 / pron 34 deg vs +6 / -7, and after the release
                                  # the forearm sat in the re-presented bottle's path: w_tr2_*)
                                  **({"q_nom": {f"R_{j}": math.radians(v) for j, v in
                                                zip(ARM_IK, lc.get("q_nom") or Q_GRASP_LEANEARLY)},
                                      "w_q_nom": sy.get("w_q_nom", 3e-4)} if sy.get("q_nom") else {}),
                                  # keep_r (m): the wrist, fingertips and thumb links stay this far outside the cup (a
                                  # capsule base -> 2 cm over the rim) on the way (a transport over the cup knocked it
                                  # with the thumb tip, 23 deg); the last approach_len is
                                  # the straight approach along the palm normal
                                  **({"keep_out": [(cp + 0.005 * cR[:, 2], cp + (P.C["objects"]["cup"].get("rim_z", 0.08)
                                                    + 0.02) * cR[:, 2], cup_radius_at(P.C, 0.079) + sy["keep_r"])],
                                      "clear_links": ("RightHandThumb2", "RightHandThumb3"),
                                      "clear_to": sy.get("clear_to", 0.85)} if sy.get("keep_r") else {}),
                                  **({"arm_zmin": P.C["table"]["z_top"] + sy["arm_zmin"]} if sy.get("arm_zmin") else {}),
                                  extra=lean_targets(P) if sy.get("lean", True) else None,
                                  extra_win=(0.0, 0.8), grip=gr,
                                  # close high and a little out, as the validated stepwise grasp does (it closes ~5 mm
                                  # above / outside the final pose, then the position servo pulls the hand in and down;
                                  # closing at the final pose tipped the cup 5-12 deg: nw_syn*)
                                  # via (dict out / up, m): a clearance via-point beside the cup (out along the palm
                                  # normal, a little up), so the hand comes down early and arrives sideways at the grasp
                                  # height (the keep-out alone raised a 17 cm arc and the lagging hand then arrived
                                  # 10 mm high, thenar on the rim: wc_24.5)
                                  **({"vias": [ap.pos + sy["via"]["out"] * n_out
                                               + np.array([0.0, 0.0, sy["via"].get("up", 0.0)])]} if sy.get("via") else {}),
                                  goal_offset=np.array([0.0, 0.0, sy.get("dz", 0.0)]) + sy.get("dout", 0.0) * n_out)
    P.log.append((round(P.obs["t"], 3), "syn_plan", {k_: v for k_, v in plan.info.items()
                                                      if isinstance(v, (int, float, str))}, {"T": plan.T}))
    seat = lambda: P.hand_forces("R", "cup").get("RightHand", 0.0) > sy.get("seat_N", 5.0)
    # online correction in the deceleration (still one movement): the remaining path follows the cup if it moves
    # (track_cup), the measured lag behind the plan is integrated into the command from lag_from on (lag_gain), and the
    # homing on the measured wrist-goal error engages from u_home once the hand is slower than v_still
    pk = {k_: sy[k_] for k_ in ("lag_gain", "lag_from", "lead", "u_home", "v_still", "home_until", "home_max_T",
                                "corr_max", "home_gain", "end_frac") if k_ in sy}
    if sy.get("stiff_end"):
        pk["stiff_end"] = {"R_arm": sy["stiff_end"]}
    if sy.get("track_cup"):
        c0 = cp.copy()
        g0 = plan.goal_pos.copy()
        pk["goal_fn"] = lambda: g0 + (P.op("cup")[0] - c0) * np.array([1.0, 1.0, 0.0])
    yield from MO.play(P, plan, stiff={"R_arm": sy.get("stiff", 1.4)}, home=sy.get("home", True),
                       contact=seat if sy.get("contact", False) else None, home_tau=sy.get("home_tau", 0.15), **pk)
    e_arr = hand_pose(P)[0] - plan.goal_pos
    P.log.append((round(P.obs["t"], 3), "syn_done", {k_: plan.info.get(k_) for k_ in ("t_arrive", "d_arrive_mm",
                                                                                     "t_contact", "d_at_T_mm")},
                  {"err_end_mm": np.round(1000 * e_arr, 1).tolist()}))
    if tr:
        # at the light-touch pose: converge (closed loop), then the validated stepwise close (thumb path, wrap,
        # press, squeeze, wrist corrections, palm seating)
        for _ in range(sy.get("pos_servo_n", lc.get("pos_servo_n", 2))):
            yield from lib_pos_servo(P, lc, 0.25)
        yield from cup_lib_close(P, cfg)
        return
    # robustness on top (after the movement): palm press + seating (palm_seat) + closed-loop corrections
    P.phase = "R_cup_close"
    k = sync_cmd(P)
    p_cmd, _ = k.body("RightHand")
    sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd - lc["press"] * n_out, 1.0),
                            ("rot", "RightHand", P.cup_frame[1], 0.3)])
    yield from P.move(sol, lc["close_T"][2], stiff={"R_arm": lc["arm_stiff"]}, grip=gr)
    for _ in range(sy.get("servo_n", 2)):
        yield from lib_pos_servo(P, lc, 0.25, press=lc["press"])
    ps = lc.get("palm_seat")
    if ps:
        ok = 0
        for _ in range(ps.get("seat_n", 6)):
            if P.hand_forces("R", "cup").get("RightHand", 0.0) >= ps.get("palm_min", 2.0):
                ok += 1
                if ok >= 2:
                    break
                yield from P.hold(0.15)
                continue
            ok = 0
            yield from lib_servo(P, lc, 0.25)
            yield from P.hold(0.1)
    P.log.append((round(P.obs["t"], 3), "lib_closed", {k_: round(v, 2) for k_, v in P.hand_forces("R", "cup").items()}))


def cup_regrasp(P, cfg=None):
    """Open the hand, back off along the outward normal and up, then the library reach (re-planned on the cup's
    current pose) and close again."""
    lc = P.lib["lc"]
    r, n_out = P.lib["r"], P.lib["n_out"]
    P.phase = "R_cup_regrasp"
    yield from P.move(lib_shape(lc, r, 0.4), 0.4, grip={k_: 1.0 for k_ in DWS.GRIPS[:5]}, stiff={"R_arm": 0.8})
    n = 6
    if lc.get("thumb_smooth"):
        yield from play_path(P, [lib_shape(lc, r, 0.4 * i / n) for i in range(n - 1, -1, -1)],
                             lc.get("path_T") or CFG["path_T"])
    else:
        for i in range(n - 1, -1, -1):
            yield from P.move(lib_shape(lc, r, 0.4 * i / n), lc.get("path_T") or CFG["path_T"])
    p, R = hand_pose(P)
    yield from wrist_to(P, p + 0.04 * n_out + np.array([0.0, 0.0, 0.03]), R, 0.6, lc=lc)
    P.lib["servo_acc"], P.lib["relief_acc"] = 0.0, 0.0
    yield from cup_lib_reach(P, cfg)
    yield from cup_lib_close(P, cfg)


def cup_lib_close(P, cfg=None):
    """Close the library grasp: fingers (close 0.6), thumb (close 1), squeeze with a small palm press; then a couple
    of closed-loop wrist corrections that keep the palm pressed."""
    lc = P.lib["lc"]
    r, n_out = P.lib["r"], P.lib["n_out"]
    P.phase = "R_cup_close"
    gr = {**{k: lc["grip"] for k in DWS.GRIPS[:5]}, "R_thumb": lc.get("grip_thumb", lc["grip"])}
    if lc.get("little_grip") is not None:
        # the palm-pull little finger's reaction hyperextends its weak CMC (-7 to -9 deg vs the -5 limit: M7)
        gr["R_little"] = lc["little_grip"]
    T1, T2, T3 = lc["close_T"]
    if lc.get("variant"):
        # library recipe: close 0 -> 0.4 runs the thumb (tucked -> round the outside below the rim) in small steps (the
        # recipe interpolates along a path, a single min-jerk move would cut the corner), then the fingers 0.4 -> 1
        n = 10
        pT = lc.get("path_T") or CFG["path_T"]
        if lc.get("thumb_smooth"):
            # the thumb path as ONE continuous trajectory (no stop at each of its 10 waypoints); the wrist correction
            # between the thumb path and the finger wrap is kept: merging the wrap into the same trajectory without it
            # left the palm off the cup in all 3 water seeds (no E8: cupw/tsw_*, 84.1 / 84.6 / 82.8)
            yield from P.move({}, 0.2, grip=gr, stiff={"R_arm": lc["arm_stiff"]})
            yield from play_path(P, [lib_shape(lc, r, 0.4 * i / n) for i in range(1, n + 1)], pT)
            for _ in range(min(1, lc.get("pos_servo_n", 0))):
                yield from lib_pos_servo(P, lc, 0.25)
            yield from P.move(lib_shape(lc, r, 0.7), T1)
            yield from P.move(lib_shape(lc, r, 1.0), T2)
        else:
            yield from P.move({}, 0.2, grip=gr, stiff={"R_arm": lc["arm_stiff"]})
            for i in range(1, n + 1):
                yield from P.move(lib_shape(lc, r, 0.4 * i / n), pT)
            for _ in range(min(1, lc.get("pos_servo_n", 0))):
                yield from lib_pos_servo(P, lc, 0.25)
            yield from P.move(lib_shape(lc, r, 0.7), T1)
            yield from P.move(lib_shape(lc, r, 1.0), T2)
    elif lc.get("thumb_first") and lc.get("thumb_path"):
        # legacy order: palm on, the thumb round the outside first, then the fingers wrap
        yield from P.move({}, 0.2, grip=gr, stiff={"R_arm": lc["arm_stiff"]})
        for wp in lc["thumb_path"]:
            yield from P.move(DWS.thumb(*wp), CFG["path_T"], side="R")
        for _ in range(min(1, lc.get("pos_servo_n", 0))):
            yield from lib_pos_servo(P, lc, 0.25)
        q_t = {k: P.tgt[P.idx[k]] for k in P.idx if k.startswith("R_thumb")}
        yield from P.move({**lib_shape(lc, r, 0.6), **q_t}, T1)
        yield from P.move({**lib_shape(lc, r, 1.0), **q_t}, T2)
    else:
        yield from P.move(lib_shape(lc, r, 0.6), T1, grip=gr, stiff={"R_arm": lc["arm_stiff"]})
        yield from P.move(lib_shape(lc, r, 1.0), T2)
    if lc.get("thumb_path") and not lc.get("thumb_first"):
        # the thumb then goes round the OUTSIDE of the cup's near side to below the rim along the legacy
        # collision-free path, lightly: it closes the azimuth gap without propping the palm off
        for wp in lc["thumb_path"]:
            yield from P.move(DWS.thumb(*wp), CFG["path_T"], side="R")
    k = sync_cmd(P)
    p_cmd, _ = k.body("RightHand")
    sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd - lc["press"] * n_out, 1.0),
                            ("rot", "RightHand", P.cup_frame[1], 0.3)])
    q_sq = lib_shape(lc, r, 1.0, lc["squeeze"])
    if lc.get("thumb_path") and not lc.get("variant"):                      # the thumb stays where its path left it
        q_sq = {k: v for k, v in q_sq.items() if not k.startswith("R_thumb")}
    yield from P.move({**sol, **q_sq}, T3)
    for _ in range(lc["servo_n"]):
        if lc.get("pos_servo_n", 0):
            yield from lib_pos_servo(P, lc, 0.25, press=lc["press"])
        else:
            yield from lib_servo(P, lc, 0.25)
    ps = lc.get("palm_seat")
    if ps:
        # seat the palm before the pour starts: palm-servo ticks (with thumb relief) until the palm holds >= palm_min
        ok = 0
        for _ in range(ps.get("seat_n", 6)):
            if P.hand_forces("R", "cup").get("RightHand", 0.0) >= ps.get("palm_min", 2.0):
                ok += 1
                if ok >= 2:
                    break
                yield from P.hold(0.15)
                continue
            ok = 0
            yield from lib_servo(P, lc, 0.25)
            yield from P.hold(0.1)
    P.log.append((round(P.obs["t"], 3), "lib_closed", {k_: round(v, 2) for k_, v in P.hand_forces("R", "cup").items()}))


def lib_pos_servo(P, lc, T, press=0.0):
    """Closed loop on the MEASURED wrist: command it toward the planned grasp pose (+ press along the palm normal),
    shifted with the cup's horizontal displacement since planning (capped at follow_max, no runaway)."""
    ap, n_out = P.lib["ap"], P.lib["n_out"]
    d = (P.op("cup")[0] - P.cup_pos0) * np.array([1.0, 1.0, 0.0])
    nd = float(np.linalg.norm(d))
    fm = lc.get("follow_max", 0.01)
    if nd > fm:
        d = d * fm / nd
    sin = lc["extra_in"] if lc.get("servo_in") is None else lc["servo_in"]
    goal = ap.contact_pos - (sin + press) * n_out + d
    p_act, _ = hand_pose(P)
    err = np.clip(goal - p_act, -0.015, 0.015)
    e_full = goal - p_act
    e_n = float(e_full @ n_out)                 # along the outward palm normal (negative: the wrist is outside)
    e_t = float(np.linalg.norm(e_full - e_n * n_out))
    # converged = tangential error small, and along the normal either small or the palm already on the cup (the goal
    # is extra_in past contact, so a touching palm never reaches it)
    P.lib["pos_err"] = max(e_t, 0.0 if palm_on(P, thr=0.5) else abs(e_n))
    k = sync_cmd(P)
    p_cmd, _ = k.body("RightHand")
    g = lc.get("pos_gain", 1.0)                 # > 1: lead for the compliant arm's lag (it covers ~25-50 % per step)
    sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd + np.clip(g * err, -0.02, 0.02), 1.0),
                            ("rot", "RightHand", P.cup_frame[1], 0.3)])
    P.log.append((round(P.obs["t"], 3), "lib_pos_servo", np.round(1000 * err, 1).tolist()))
    yield from P.move(sol, T)


def thumb_relief(P, lc, forces):
    """palm_seat: palm off the cup and the thumb metacarpal loaded -> back the thumb CMC off by `step` deg (bounded by
    `max` in total), so the cup can come onto the palm. Returns the joint goal dict (empty: no relief this tick)."""
    ps = lc.get("palm_seat")
    if not ps:
        return {}
    f_palm = forces.get("RightHand", 0.0)
    f_t1 = max(forces.get(l, 0.0) for l in ps.get("links", ("RightHandThumb1",)))
    acc = P.lib.get("relief_acc", 0.0)
    wedge = ps.get("t1_hi") is not None and f_t1 > ps["t1_hi"] and f_t1 > f_palm
    # (t1_hi: also relieve a wedge that forms while the palm is still on: as the pour fills the cup, Thumb1 rose
    # 15 -> 33 N and the palm dropped out on 11 % of the pour frames, batch4_az24.5)
    if ((f_palm >= ps.get("palm_min", 2.0) and not wedge) or f_t1 < ps.get("t1_min", 3.0)
            or acc >= ps.get("max", 9.0) - 1e-9):
        return {}
    st = min(ps.get("step", 3.0), ps.get("max", 9.0) - acc)
    P.lib["relief_acc"] = acc + st
    js = {"abd": ["R_thumb_cmc_abd"], "flex": ["R_thumb_cmc_flex"],
          "both": ["R_thumb_cmc_abd", "R_thumb_cmc_flex"]}[ps.get("joints", "abd")]
    P.log.append((round(P.obs["t"], 3), "thumb_relief", round(f_palm, 1), round(f_t1, 1), round(acc + st, 1)))
    return {j: P.tgt[P.idx[j]] - D(st) for j in js}


def lib_servo(P, lc, T):
    """Palm-contact servo: palm off -> step in 2 mm along the palm normal; palm pressed hard (> 25 N) -> step out 1 mm.
    With palm_seat, a palm-off tick also backs the thumb metacarpal off (thumb_relief)."""
    n_out = P.lib["n_out"]
    forces = P.hand_forces("R", "cup")
    f = forces.get("RightHand", 0.0)
    rel = thumb_relief(P, lc, forces)
    lo, hi = lc.get("palm_band") or (0.5, 25.0)     # palm force band (N): below -> step in; above -> step out 1 mm
    step = -lc.get("hold_step", 0.002) if f < lo else (0.001 if f > hi else 0.0)
    gb = lc.get("grip_boost")
    grip = None
    if gb and f < lo:
        # palm off: the far-side fingers (palm-pull wrap) pull the cup onto the palm harder, bounded
        g = min(gb.get("max", 0.6), P.lib.get("grip_now", lc["grip"]) + gb.get("step", 0.1))
        if g > P.lib.get("grip_now", lc["grip"]) + 1e-9:
            P.lib["grip_now"] = g
            grip = {k_: g for k_ in ("R_middle", "R_ring", "R_little")}
            P.log.append((round(P.obs["t"], 3), "grip_boost", round(g, 2)))
    if lc.get("servo_reset") and f >= lo:
        P.lib["servo_acc"] = 0.0        # the palm is on again: the inward-step budget starts over
    acc = P.lib.get("servo_acc", 0.0)
    if step < 0 and acc >= lc.get("hold_step_max", 1.0):       # bounded: no runaway once the arm breaks free
        step = 0.0
    if step == 0.0:
        if rel or grip:
            yield from P.move(rel, T, grip=grip)
        else:
            yield from P.hold(T)
        return
    P.lib["servo_acc"] = acc - step if step < 0 else max(0.0, acc - step)
    k = sync_cmd(P)
    p_cmd, _ = k.body("RightHand")
    sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd + step * n_out, 1.0), ("rot", "RightHand", P.cup_frame[1], 0.3)])
    P.log.append((round(P.obs["t"], 3), "lib_servo", round(f, 1), step))
    yield from P.move({**sol, **rel}, T, grip=grip)


def cup_lib_hold(P, until=None, cfg=None):
    """Hold until until(); every 0.5 s the palm servo keeps the palm on the cup."""
    lc = P.lib["lc"]
    P.phase = "R_cup_hold"
    t_end = P.obs["t"] + CFG["hold_max"]
    while P.obs["t"] < t_end:
        if until is not None and until():
            return
        yield from lib_servo(P, lc, 0.25)
        for _ in range(int(0.25 * P.hz)):
            yield P.action()
            if until is not None and until():
                return


def cup_release_blend(P, cfg=None, T_open=0.45, lag=0.15):
    """Release as one blended movement: the hand opens to the recipe's preshape (min-jerk over T_open) while the arm,
    starting `lag` s later, retreats along the outward palm normal and up (min-jerk over retreat_T), so the release flows
    into the retreat with no stop between them."""
    lc = P.lib["lc"]
    r, n_out = P.lib["r"], P.lib["n_out"]
    P.phase = "R_cup_release"
    p, R = hand_pose(P)
    goal = p + lc["retreat"][0] * n_out + np.array([0, 0, lc["retreat"][1]])
    if lc.get("retreat_external"):
        goal = p                # hand opens in place; the caller blends cup_retreat_step(P) into its next reach
    joints, sg, Q, _ = plan_reach(P, "R", goal, R)
    spl = CubicSpline(sg, Q, axis=0, bc_type="natural")
    ids = np.array([P.idx[j] for j in joints])
    start = P.tgt.copy()
    h_goal = P.vec(lib_shape(lc, r, 0.0))
    hid = np.array([i for i in range(len(start)) if h_goal[i] != start[i] and i not in set(ids.tolist())])
    g0, s0 = P.grip.copy(), P.stiff.copy()
    g1 = P.chan({k_: 1.0 for k_ in DWS.GRIPS[:5]}, DWS.GRIPS, g0)
    if lc.get("little_grip") is not None:
        g1 = P.chan({"R_little": lc["little_grip"]}, DWS.GRIPS, g1)
    s1 = P.chan({"R_arm": 1.0}, DWS.STIFF, s0)
    Tr = lc["retreat_T"]
    n = int(round((lag + Tr) * P.hz))
    for i in range(1, n + 1):
        t = i / P.hz
        wh = minjerk(min(1.0, t / T_open))
        wa = minjerk(min(1.0, max(0.0, t - lag) / Tr))
        tgt = P.tgt.copy()
        if len(hid):
            tgt[hid] = start[hid] + wh * (h_goal[hid] - start[hid])
        tgt[ids] = np.clip(spl(wa), P.lo[ids], P.hi[ids])
        P.tgt = tgt
        P.grip = g0 + wh * (g1 - g0)
        P.stiff = s0 + wa * (s1 - s0)
        if wa > 0:
            P.phase = "R_cup_retreat"
        yield P.action()


def cup_lib_release(P, cfg=None):
    """Open (the library thumb trails on closing, so close 1 -> 0 opens it first), back off along the outward normal
    and up."""
    lc = P.lib["lc"]
    r, n_out = P.lib["r"], P.lib["n_out"]
    P.phase = "R_cup_release"
    if lc.get("variant"):
        # reverse of the close: ease the palm press, fingers open (close 1 -> 0.4) at low arm stiffness, then the thumb
        # back along its path round the outside (0.4 -> 0, small steps: a straight joint move swept it over the rim and
        # knocked the cup over, 134 deg, in integration), then the retreat
        k = sync_cmd(P)
        p_cmd, _ = k.body("RightHand")
        sol, _ = solve(P, "R", [("RightHand", (0, 0, 0), p_cmd + 0.006 * n_out, 1.0),
                                ("rot", "RightHand", P.cup_frame[1], 0.3)])
        yield from P.move(sol, 0.3, stiff={"R_arm": 0.7})
        g_rel = {k_: 1.0 for k_ in DWS.GRIPS[:5]}
        if lc.get("little_grip") is not None:
            # full effort on the little finger while it opens against the cup hyperextended its CMC to -7.3 (limit -5)
            g_rel["R_little"] = lc["little_grip"]
        n = 10
        pT = lc.get("path_T") or CFG["path_T"]
        if lc.get("thumb_smooth"):
            # fingers open and the thumb backs out along its path as ONE continuous movement
            yield from play_path(P, [lib_shape(lc, r, 0.4)] + [lib_shape(lc, r, 0.4 * i / n) for i in range(n - 1, -1, -1)],
                                 [lc["release_T"]] + [pT] * n, grip=g_rel)
        else:
            yield from P.move(lib_shape(lc, r, 0.4), lc["release_T"], grip=g_rel)
            for i in range(n - 1, -1, -1):
                yield from P.move(lib_shape(lc, r, 0.4 * i / n), pT)
    else:
        yield from P.move(lib_shape(lc, r, 0.5), lc["release_T"], stiff={"R_arm": 0.7},
                          grip={k: 1.0 for k in DWS.GRIPS[:5]})
        yield from P.move(lib_shape(lc, r, 0.0), lc["release_T"])
    if lc.get("retreat_external"):
        return                  # the caller blends cup_retreat_step(P) into its next reach
    p, R = hand_pose(P)
    goal = p + lc["retreat"][0] * n_out + np.array([0, 0, lc["retreat"][1]])
    P.phase = "R_cup_retreat"
    yield from reach(P, "R", goal, R, lc["retreat_T"], stiff={"R_arm": 1.0})


def cup_retreat_step(P, T=None, overlap=None):
    """The cup retreat (retreat[0] out along the palm normal, retreat[1] up, hand orientation kept) as a fluid.Step whose
    goal is solved from the commanded pose when the step is resolved, for a caller that blends it into its next reach
    with fluid.blend (LIB retreat_external), e.g. [cup_retreat_step(P), via over the cup, reach to the table cap]."""
    from hoigenbench.agents.reference.assisted import fluid as FL     # lazy import of fluid.py
    lc = P.lib["lc"]
    n_out = P.lib["n_out"]

    def goal(pol):
        k = sync_cmd(pol)
        p, R = k.body("RightHand")
        g = p + lc["retreat"][0] * n_out + np.array([0.0, 0.0, lc["retreat"][1]])
        sol, _ = solve(pol, "R", [("RightHand", (0, 0, 0), g, 1.0), ("rot", "RightHand", R, 0.3)])
        return sol
    return FL.Step(goal, lc["retreat_T"] if T is None else T, overlap=overlap, stiff={"R_arm": 1.0},
                   label="R_cup_retreat")


# ---- pour bookkeeping from obs -------------------------------------------------------------------------------------
class PourWatch:
    """Counts particles inside the bottle from obs; done() = the bottle tilted past 60 deg, is back below 45 deg, and
    no particle left the bottle for `quiet_s` (i.e. after the rubric's E10, which is the start of a 1 s quiet window)."""

    def __init__(self, P, quiet_s=0.4):
        self.P, self.quiet_s = P, quiet_s
        self.prof = P.C["objects"]["bottle"]["interior_profile"]
        self.tilted = False
        self.last_n, self.t_change = None, None

    def update(self):
        P = self.P
        parts = P.obs.get("particles")
        bp, bR = P.op("bottle")
        tl = tilt_of(bR)
        if tl > 60:
            self.tilted = True
        if parts is None or len(parts) == 0:
            n = -1
        else:
            n = int(inside_profile((np.asarray(parts) - bp) @ bR, self.prof).sum())
        if n != self.last_n:
            self.last_n, self.t_change = n, P.obs["t"]
        return tl

    def done(self):
        tl = self.update()
        return self.tilted and tl < 45 and self.P.obs["t"] - self.t_change >= self.quiet_s


class PourQuiet:
    """Release signal right after the pour: done() once the bottle has lost >= drop_frac of its initial
    particles (a pour happened), its in-bottle count has not changed by more than `tol` for quiet_s (the rubric's E10
    is a 1 s window of < 0.1 % N change), and the bottle is tilted back below max_tilt deg (clear of the cup).
    Never fires without water (no drop), so a conductor's own signal still applies there."""

    def __init__(self, P, quiet_s=0.5, drop_frac=0.2, tol=1, max_tilt=80.0):
        self.P, self.quiet_s, self.drop_frac, self.tol, self.max_tilt = P, quiet_s, drop_frac, tol, max_tilt
        self.prof = P.C["objects"]["bottle"]["interior_profile"]
        self.n0, self.ref, self.t_ref = None, None, None

    def done(self):
        P = self.P
        parts = P.obs.get("particles")
        if parts is None or len(parts) == 0:
            return False
        bp, bR = P.op("bottle")
        n = int(inside_profile((np.asarray(parts) - bp) @ bR, self.prof).sum())
        if self.n0 is None:
            self.n0 = max(n, 1)
        if self.ref is None or abs(n - self.ref) > self.tol:
            self.ref, self.t_ref = n, P.obs["t"]
        poured = (self.n0 - n) >= self.drop_frac * self.n0
        return bool(poured and P.obs["t"] - self.t_ref >= self.quiet_s and tilt_of(bR) < self.max_tilt)


# ---- the whole phase, for a conductor ----------------------------------------------------------------------------------
def lean_in(P, T=1.0, settle=0.4):
    """Ramp the trunk to the cup lean (min-jerk, T s; skipped if already there), then let it settle."""
    tg = lean_targets(P)
    if max(abs(P.tgt[P.idx[j]] - v) for j, v in tg.items()) > 1e-3:
        # the right arm counter-moves so the wrist stays put while the trunk bends (a fixed arm drove the hand ~5 cm
        # down into the table next to the cap); planned on the trunk it will actually reach (target - TRUNK_SAG)
        p_w, R_w = hand_pose(P)
        k = sync_cmd(P)
        k.set_joints({j: tg.get(j, P.tgt[P.idx[j]]) - TRUNK_SAG.get(j, 0.0) for j in TRUNK_SAG})
        joints = [f"R_{j}" for j in ARM_IK]
        k.ik([("RightHand", (0, 0, 0), p_w, 1.0), ("rot", "RightHand", R_w, 0.3)], joints, q_nom=k.get(joints),
             w_nom=1e-3, iters=300)
        yield from P.move({**tg, **dict(zip(joints, k.get(joints)))}, T)
    yield from P.hold(settle)


def cup_closed(P) -> bool:
    """The condition the pour waits on: the grasp is closed and settled, and the hand holds the cup."""
    return getattr(P, "cup_state", None) == "closed"


def cup_phase(P, cfg=None, pour_done=None, on_closed=None, lean_T=1.0, lean_settle=0.4, settle_closed=0.4,
              release_when=None):
    """The right-hand cup phase as one generator, to be started at E7 (cap on the table, hand released from it),
    from wherever the right hand is (validated from 6 cm above the cap at (0.27, 0.10), tripod-open):

        lean in (lean_T) + settle (lean_settle) -> reach (CFG reach_T) -> close (palm, thumb path, wrap, wrist servo)
        -> settle_closed -> P.cup_state = "closed" (cup_closed(P) True; on_closed() is called once: start the pour)
        -> hold until pour_done() (default PourWatch(P).done: bottle back below 45 deg and no particle out for 0.4 s,
           i.e. after the rubric's E10) -> release (fingers, thumb path reversed) -> retreat (7 cm out, 5 cm up)
        -> P.cup_state = "done" (the lean is left in: ramp it out after E12).

    The reach ends in a canonical arm posture (CFG q_grasp = Q_GRASP_LEANEARLY, the validated run's): without it the
    grasp IK started from the post-lean posture, the arm ended ~2 deg different, and the palm lost the cup (no E8).
    Validated (scaffold pour, water).

    P.cup_state goes "lean", "reach", "close", "closed", "release", "done". P.mark(label), if P has one, is called at
    the transitions ("reach start", "touch", "closed", "pour over", "released")."""
    cfg = {**CFG, **(cfg or {})}
    mark = getattr(P, "mark", lambda label: None)
    lib = lib_cfg(cfg)["grasp"] == "lib"        # cfg["lib"]: LIB overrides
    syn = lib and bool(lib_cfg(cfg).get("synergy"))
    P.cup_state = "lean"
    if (not syn and lib_cfg(cfg).get("lean_first", True)) or (syn and not lib_cfg(cfg)["synergy"].get("lean", True)):
        # (the synergy reach, and the lib reach with lean_first False, run the lean under the transport: cup_lib_reach
        # passes the lean as the reach's trunk goal anyway)
        yield from lean_in(P, lean_T, lean_settle)
    P.cup_state = "reach"
    mark("reach start")
    if syn:
        yield from cup_syn_reach(P, cfg)
        mark("touch")
        P.cup_state = "close"
    else:
        yield from (cup_lib_reach(P, cfg) if lib else cup_reach(P, cfg))
        mark("touch")
        P.cup_state = "close"
        yield from (cup_lib_close(P, cfg) if lib else cup_close(P, cfg))
        for _ in range(int(lib_cfg(cfg).get("regrasp", 0)) if lib else 0):
            # no palm on the cup after the close and seating (a bumped cup, a wedged thumb): open, back off, re-plan on
            # the cup as it stands now and grasp again (costs ~4 s, only when it happens)
            ps_ = lib_cfg(cfg).get("palm_seat") or {}
            if palm_on(P, thr=ps_.get("palm_min", 2.0) if ps_ else 0.5):
                break
            mark("regrasp")
            yield from cup_regrasp(P, cfg)
    yield from P.hold(lib_cfg(cfg).get("settle_closed", settle_closed) if lib else settle_closed)
    P.cup_state = "closed"
    mark("closed")
    if on_closed is not None:
        on_closed()
    if pour_done is None:
        watch = PourWatch(P)
        pour_done = watch.done
    if lib_cfg(cfg).get("release_quiet"):
        # release as soon as the pour is over and the bottle is clear (PourQuiet), or on the conductor's signal,
        # whichever comes first
        pq = PourQuiet(P, **(lib_cfg(cfg)["release_quiet"] if isinstance(lib_cfg(cfg)["release_quiet"], dict) else {}))
        _pd = pour_done
        pour_done = lambda: pq.done() or _pd()
    yield from (cup_lib_hold(P, until=pour_done, cfg=cfg) if lib else cup_hold(P, until=pour_done, cfg=cfg))
    mark("pour over")
    if release_when is not None:
        # keep holding (palm servo on) until the conductor signals, e.g. right before the reach back to the cap, so
        # that reach starts at the release instead of after an idle wait (M6 / M7 reach windows start at E12)
        P.cup_state = "hold_release"
        yield from (cup_lib_hold(P, until=release_when, cfg=cfg) if lib else cup_hold(P, until=release_when, cfg=cfg))
    P.cup_state = "release"
    if lib and lib_cfg(cfg).get("release_blend"):
        yield from cup_release_blend(P, cfg)
    else:
        yield from P.hold(0.1)
        yield from (cup_lib_release(P, cfg) if lib else cup_release(P, cfg))
    mark("released")
    P.cup_state = "done"


# ---- the demo policy -------------------------------------------------------------------------------------------------
class Policy(DWS.Policy):
    """Demo from t = 0: right hand up from the lap to a hand-off pose above the cap spot (where the cap phase ends:
    tripod-open hand, 6 cm above the cap), wait for the cap on the table (scaffold CapLater: E7), reach and grasp the
    cup, ask the scaffold pour to start, hold until the pour is over, release and retreat. Needs scaffolds
    [CapLater(...), ScaffoldPour(...)] (see main()). dev_args override CFG keys."""

    def __init__(self, info: dict):
        super().__init__(info)
        dev = dict(info.get("dev_args") or {})
        self.cfg = {**CFG, **{k: v for k, v in dev.items() if k in CFG}}
        self.cap_spot = np.asarray(dev.get("cap_spot", DEMO["cap_spot"]), float)
        self.pour = None                  # ScaffoldPour, linked by main() (else it starts at its own t_start)
        self.marks = []
        self.watch = None
        self.script = self.run()

    def mark(self, label):
        self.marks.append((round(float(self.obs["t"]), 3), label))

    def act(self, obs):
        self.obs = obs
        if self.watch is None:
            self.watch = PourWatch(self)
        try:
            return next(self.script)
        except StopIteration:
            return None

    def handoff_pose(self):
        """Wrist pose at the end of the cap phase (tripod-open hand above the cap spot, lifted 6 cm)."""
        z_T = self.C["table"]["z_top"]
        c = np.r_[self.cap_spot, z_T + 0.009]
        Rh = Rot.from_rotvec([0, 0, D(DEMO["handoff_az"])]).as_matrix() @ Rot.from_rotvec([0, D(30), 0]).as_matrix()
        return c - Rh @ DWS.R_CAP_IN_HAND + np.array([0, 0, 0.06]), Rh

    def run(self):
        z_T = self.C["table"]["z_top"]
        # 1. (stand-in for the cap phase) rise: wrist up and back, fingers up; trunk lean
        self.phase = "R_rise"
        self.mark("rise")
        self.tgt = self.vec(CLAV0, "R")
        sol, _ = solve(self, "R", [("RightHand", (0, 0, 0), np.array([0.21, -0.20, z_T + 0.12]), 1.0),
                                   ("rot", "RightHand", DWS.frame_from([-1, 0, 0], [0, 0, -1], [-0.1, 0.35, 0.93],
                                                                       [-1, 0, 0]), 0.2)])
        self.tgt = self.obs["targets"].copy()
        lean = lean_targets(self) if DEMO["lean_early"] else {}     # default: cup_phase leans in at E7
        yield from self.move({**sol, **lean, **r_hand(CLAV0), **r_hand(DWS.fingers(30, 1.2))}, 1.4)
        # 2. to the hand-off pose (tripod-open, above the cap spot)
        self.phase = "R_handoff"
        p, R = self.handoff_pose()
        yield from reach(self, "R", p, R, 1.4, shape=r_hand(DWS.TRIPOD_OPEN))
        self.mark("at handoff")
        # 3. wait for the cap on the table (CapLater) and still: the rubric's E7
        self.phase = "R_wait_E7"
        z_hover = self.op("cap")[0][2]       # (obs contacts only list pairs > 0.05 N: a resting cap is 0.03 N)
        cap_still = lambda: (self.op("cap")[0][2] < z_hover - 0.008
                             and np.linalg.norm(self.obs["obj_vel"][self.objs.index("cap")][:3]) < 0.005)
        yield from self.hold(3.0, until=cap_still)
        yield from self.hold(DEMO["e7_lag"])
        # 4. the phase under test, as a conductor drives it (lean in at E7 + 0.4 s settle unless already in)
        def start_pour():
            if self.pour is not None:
                self.pour.go = True
                self.mark("pour requested")
        yield from cup_phase(self, self.cfg, on_closed=start_pour, lean_settle=DEMO["lean_settle"])
        self.phase = "R_park"
        yield from self.hold(1.5)


DEMO = dict(cap_spot=(0.27, 0.10), handoff_az=-90.0, e7_lag=0.0, cap_drop_t=3.2, lean_early=False, lean_settle=0.4)


# ---- scaffolds -------------------------------------------------------------------------------------------------------
class CapLater(CapOff):
    """The cap off the bottle (bottle open), hovering `hover` above `spot` on the assist cap holder until t_drop, then
    lowered onto the table and let go (a real E7 at ~t_drop + 0.3 s)."""

    def __init__(self, spot=(0.27, 0.10), t_drop: float = 3.2, hover: float = 0.01):
        super().__init__(spot)
        self.t_drop, self.hover = t_drop, hover

    def bind(self, m, d):
        super().bind(m, d)
        self.mid = m.body("assist_cap").mocapid[0]
        self.eq = m.equality("assist_cap_weld").id
        self.b = m.body("cap").id

    def reset(self, m, d):
        import mujoco
        super().reset(m, d)
        j = m.joint("cap_free").id
        a = m.jnt_qposadr[j]
        d.qpos[a + 2] += self.hover
        mujoco.mj_forward(m, d)
        d.mocap_pos[self.mid], d.mocap_quat[self.mid] = d.xpos[self.b], d.xquat[self.b]
        m.eq_data[self.eq, 3:6] = 0.0
        m.eq_data[self.eq, 6:10] = [1, 0, 0, 0]
        d.eq_active[self.eq] = 1
        self.state = {"phase": "hover", "z0": float(d.mocap_pos[self.mid][2])}

    def before_step(self, m, d):
        st = self.state
        if st["phase"] == "done" or d.time < self.t_drop:
            return
        s = min(1.0, (d.time - self.t_drop) / 0.2)
        d.mocap_pos[self.mid][2] = st["z0"] - (self.hover + 0.0005) * DWS.minjerk(s)
        if s >= 1.0:
            d.eq_active[self.eq] = 0
            st["phase"] = "done"

    def get_state(self, m, d):
        return dict(self.state)

    def set_state(self, m, d, state):
        self.state = dict(state)


def _axis_quat(axis, ang):
    return np.r_[math.cos(ang / 2), math.sin(ang / 2) * np.asarray(axis, float)]


def _smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def _slerp(q0, q1, s):
    from hoigenbench.agents.reference.assisted.devtools import _slerp as sl
    return sl(q0, q1, s)


class ScaffoldPour(Hook):
    """An object-level pour + set-down with the assist's bottle holder: grab the bottle at rest, lift,
    bring the mouth 4 cm above the cup rim (1 cm towards the bottle's side), tilt to 70 deg, then +15 deg/s up to 130
    deg until the cup holds the target (minus a lead for the stream in flight), tilt back, set down where it stood,
    let go. Starts when `go` is set (by the demo policy) or at t_start."""

    def __init__(self, t_start: float | None = None, target_fill: float = 0.75, lead: int = 40,
                 mouth_dz: float = 0.04, mouth_dx: float = 0.010):
        self.t_start, self.target_fill, self.lead = t_start, target_fill, lead
        self.mouth_dz, self.mouth_dx = mouth_dz, mouth_dx

    def bind(self, m, d):
        from hoigenbench.sim.assist import Assist
        self.m, self.d = m, d
        sc = next(h for h in self.hooks if isinstance(h, Assist)).scene
        self.C = sc.constants
        self.pb = np.asarray(sc.particle_body)
        self.mid = m.body("assist_bottle").mocapid[0]
        self.eq = m.equality("assist_bottle_weld").id
        self.b_bottle, self.b_cup = m.body("bottle").id, m.body("cup").id
        self.dt = float(m.opt.timestep)

    def reset(self, m, d):
        self.go = False
        self.gen = None
        self.done = False
        self.info = {}

    def before_step(self, m, d):
        if self.done:
            return
        if self.gen is None:
            if self.go or (self.t_start is not None and d.time >= self.t_start):
                self.gen = self.script()
                self.info["t_go"] = round(float(d.time), 3)
            else:
                return
        try:
            next(self.gen)
        except StopIteration:
            self.done = True

    def pose(self, b):
        return self.d.xpos[b].copy(), self.d.xquat[b].copy()

    def counts(self):
        if not len(self.pb):
            return 0, 0, 0
        P = self.d.xpos[self.pb]
        o = self.C["objects"]
        out = []
        for b, prof in ((self.b_bottle, o["bottle"]["interior_profile"]), (self.b_cup, o["cup"]["interior_profile"])):
            p, q = self.pose(b)
            out.append(int(inside_profile((P - p) @ quat_to_mat(q), prof).sum()))
        return out[0], out[1], len(self.pb) - out[0] - out[1]

    def move(self, p1, q1=None, T=1.0):
        d = self.d
        p0, q0 = d.mocap_pos[self.mid].copy(), d.mocap_quat[self.mid].copy()
        q1 = q0 if q1 is None else q1
        n = max(1, int(round(T / self.dt)))
        for k in range(n):
            s = _smooth((k + 1) / n)
            d.mocap_pos[self.mid] = p0 + (np.asarray(p1) - p0) * s
            d.mocap_quat[self.mid] = _slerp(q0, q1, s)
            yield

    def script(self):
        d, m, C = self.d, self.m, self.C
        bc, cupc, pc = C["objects"]["bottle"], C["objects"]["cup"], C["particles"]
        p_rest, q_rest = self.pose(self.b_bottle)
        d.mocap_pos[self.mid], d.mocap_quat[self.mid] = p_rest, q_rest
        m.eq_data[self.eq, 3:6] = 0.0
        m.eq_data[self.eq, 6:10] = [1, 0, 0, 0]
        d.eq_active[self.eq] = 1
        yield from self.move(p_rest + [0, 0, 0.03], T=0.5)
        cup_p, _ = self.pose(self.b_cup)
        away = cup_p - p_rest
        away[2] = 0.0
        ux = away / np.linalg.norm(away)
        tilt_axis = np.cross([0.0, 0.0, 1.0], ux)
        mouth_b = np.array([0.0, 0.0, bc["mouth_z"]])
        T_mouth = cup_p + np.array([0.0, 0.0, cupc["rim_z"] + self.mouth_dz]) - self.mouth_dx * ux
        T_up = p_rest + 0.05 * ux + np.array([0.0, 0.0, 0.10 + bc["mouth_z"]])

        def tilt_pose(theta_deg):
            q = _axis_quat(tilt_axis, D(theta_deg))
            Tm = T_up + (T_mouth - T_up) * _smooth(theta_deg / 80.0)
            return Tm - quat_to_mat(q) @ mouth_b, quat_mul(q, q_rest)

        def go(theta):
            d.mocap_pos[self.mid], d.mocap_quat[self.mid] = tilt_pose(theta)

        prof, H = cupc["interior_profile"], cupc["inner_height"]
        v_p = pc["v_p"] if pc else 1.0
        N = len(self.pb)
        n_target = profile_volume(prof, prof[0][0] + self.target_fill * H) / v_p
        p0, q0 = tilt_pose(0.0)
        yield from self.move(p0, q0, T=0.8)
        nt = int(1.2 / self.dt)
        for k in range(nt):
            go(70.0 * _smooth((k + 1) / (1.1 / self.dt)))
            yield
        theta, k = 70.0, 0
        t_tilt = float(d.time)
        self.info["t_tilt70"] = round(t_tilt, 3)
        while d.time - t_tilt < 15.0:
            theta = min(130.0, theta + 15.0 * self.dt)
            go(theta)
            yield
            k += 1
            if k % 15 == 0:
                nb, nc, no = self.counts()
                if N == 0 or nc + no >= n_target - self.lead or (theta >= 130.0 and nb < 5):
                    break
        th0 = theta
        self.info.update(t_stop=round(float(d.time), 3), theta_stop=round(th0, 1))
        nb_ = int(1.0 / self.dt)
        for k in range(nb_):
            go(th0 + (40.0 - th0) * _smooth((k + 1) / (0.85 * nb_)))
            yield
        for k in range(int(0.8 / self.dt)):
            go(40.0 * (1 - _smooth((k + 1) / (0.7 / self.dt))))
            yield
        self.info["counts_after"] = self.counts()
        yield from self.move(p_rest + [0, 0, 0.03], q_rest, T=1.0)
        yield from self.move(p_rest + [0, 0, -0.001], q_rest, T=0.5)
        d.eq_active[self.eq] = 0
        self.info["t_set_down"] = round(float(d.time), 3)

    def get_state(self, m, d):
        return {"go": self.go, "done": self.done}

    def set_state(self, m, d, state):
        self.go, self.done = state["go"], state["done"]


# ---- analysis ----------------------------------------------------------------------------------------------------------
def reach_metrics(log, a: int, b: int, link="RightHand", hz=60.0):
    """The rubric's M6 path ratio and M7 LDLJ (8 Hz low-pass, velocity-based) of the wrist over frames [a, b]."""
    from hoigenbench.rubric import hygiene as HY
    from hoigenbench.rubric import signals as S
    p = np.asarray(log.link_pose(link)[0], np.float64)
    v, j = HY.filtered_derivatives(p, hz, 8.0)
    return {"frames": [int(a), int(b)], "dur_s": round((b - a) / hz, 3), "rho": round(S.straightness(p[a:b + 1]), 3),
            "path_m": round(S.path_length(p[a:b + 1]), 3), "ldlj": round(HY.ldlj(v, j, hz, a, b), 2),
            "v_peak": round(float(np.linalg.norm(v[a:b + 1], axis=-1).max()), 3)}


def main(argv=None):
    from hoigenbench.agents.reference.assisted.devtools import run
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="results/assist_dev/right_cup/demo")
    ap.add_argument("--no-water", action="store_true")
    ap.add_argument("--seconds", type=float, default=26.0)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--keyframes", default="")
    ap.add_argument("--set", action="append", default=[], help="key=value (CFG / DEMO keys, JSON values)")
    a = ap.parse_args(argv)
    dev = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            dev[k] = json.loads(v)
        except json.JSONDecodeError:
            dev[k] = v
    for k in DEMO:
        if k in dev:
            DEMO[k] = dev[k]
    cap = CapLater(spot=tuple(dev.get("cap_spot", DEMO["cap_spot"])), t_drop=float(DEMO["cap_drop_t"]))
    pour = ScaffoldPour()
    holder = {}

    def factory(info):
        info = dict(info)
        info["dev_args"] = {**(info.get("dev_args") or {}), **dev}
        p = Policy(info)
        p.pour = pour
        holder["p"] = p
        return p
    kf = [float(x) for x in a.keyframes.split(",") if x]
    res = run(factory, a.out, a.seconds, no_water=a.no_water, scaffolds=[cap, pour], video=a.video,
              keyframes=kf or None, keyframe_cams=["cam_hands", "cam_front", "hand_right"] if kf else None)
    p = holder["p"]
    sc = res["score"]
    hz = 60.0
    ev = {e["id"]: e for e in sc["events"]}
    E = {k: (None if v["t"] is None else int(round(v["t"] * hz))) for k, v in ev.items()}
    out = {"total": res["total"], "events": {k: v["t"] for k, v in ev.items() if v["t"] is not None},
           "items": res["items"], "marks": p.marks, "pour": pour.info, "error": res.get("error"),
           "cfg": p.cfg, "demo": DEMO, "plog": p.log}
    notes = {r["id"]: r.get("note") for r in sc["items"]}
    out["notes"] = {k: notes.get(k) for k in ("M1", "M2", "M6", "M7", "C5", "C8", "X5", "X6", "X7")}
    marks = dict((lab, t) for t, lab in p.marks)
    log = res["log"]
    if E.get("E7") is not None and E.get("E8") is not None:
        out["reach_R_cup_rubric"] = reach_metrics(log, E["E7"], E["E8"])
    if "reach start" in marks and "touch" in marks:
        out["reach_motion_only"] = reach_metrics(log, int(round(marks["reach start"] * hz)),
                                                 int(round(marks["touch"] * hz)))
    Path(a.out, "right_cup.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    main()
