"""Plan: unscrew a threaded container, pour into a second container, re-screw (tasks/drink_water, ADL-001).

This is the task-specific layer: ~80 lines of skill calls whose numbers come from the scene (object radii,
heights, masses, positions from info / obs). The target for the whole file is 50-150 lines; everything else lives in
hoigenbench.skills. The plan reads the task's own text (info["text"]) only through its author: the sides, the
3-stroke count and the 3/4 fill are stated here because the task says so.

The lanes: L (bottle hand), L_hand (its hold), R (cap / cup hand), R_hand, trunk is claimed by skills as needed.
Sketch (the implementer fills the goal lambdas from ctx.scene and the hand shapes from ctx.hands):
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import events as E
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.executor import Abort, Plan, Retry, Skip, Step
from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
from hoigenbench.skills.pinch import PinchCarry, PinchHold, TripodPinch
try:
    from hoigenbench.skills.pinch import PinchRelease
except ImportError:                                 # without PinchRelease, fall back to the generic Release
    PinchRelease = None
from hoigenbench.skills.pour import Pour
from hoigenbench.skills.reach import ArmTo, Home, Reach, TrunkTo
from hoigenbench.skills.transport import Carry, Lift, Place, Present, Stabilise
try:
    from hoigenbench.skills.transport import HoldOnSupport
except ImportError:                                  # optional transport skill
    HoldOnSupport = None
from hoigenbench.skills.twist import CounterTwist, ThreadSeat, TwistStrokes

SRC, LID, DST = "bottle", "cap", "cup"        # entity names from info["object_names"] (checked in build_plan)
N_STROKES = 3                                 # the task text: "rotating 3x"
FILL = 0.75                                   # "three-quarters"
# grasp sides and the pour geometry from reachability scans on this body: the bottle from
# palm az -140 at 55 mm, the cup from az 0; the pour from the cup's left with the mouth 10 mm inside and 40 mm above
# the rim, tipping toward +x at 110 deg (pronation and ulnar deviation reach their 6-deg walls: a known tight pose)
SRC_GRASP_H, SRC_GRASP_AZ = 0.055, -140.0
DST_GRASP_AZ = 0.0
POUR_TILT_DEG, POUR_MOUTH_OFFSET, POUR_RATE = 115.0, (0.01, 0.03), 15.0   # the pour rig: 25 deg/s at 4 cm spilled 6-8 %,
                                           # 15 deg/s at 3 cm 0.1-0.3 %
PRESENT_DX, PRESENT_TILT_DEG = 0.10, 5.0      # presented bottle: 10 cm right of the chest midline (under the right shoulder, so the
                                           # lid hand needs no cross-body pose: more central was IK-infeasible with the chest guard), 5 deg toward the lid hand (at
                                           # +3 cm / 15 deg the right hand stalled 77 mm from the cap; at +8 cm / upright the
                                           # palm-less hold dropped the bottle in the carry; settle once the palm seats)
TWIST_TRUNK = False                         # the stroke window at the presentation: 60 deg arm-only, 130 deg with the trunk (a
                                           # scan with this Kin); exactly 3 strokes need 82-100 deg per stroke, BUT a trunk motion
                                           # while the other hand holds the open bottle dropped it 6 cm and disturbed the pinch
                                           # (the pour harness: 37 deg of Spine1 in 1.3 s spilled 2.7 % before any pour)
BRACE_STIFF = 1.3                           # the holding arm braced while the other hand pinches / twists the lid (API 4.5:
                                           # 1.3-1.5 when holding against a torque); without it the hanging bottle swung with each tip push
TIP_FORCE_N = 1.0                           # force-driven tripod close: 3/3 seeds end in a rubric tripod at ~1 N per tip
PINCH_KW = dict(F_tip_N=TIP_FORCE_N, touch_hold=True, k_force=0.6, window_s=3.0)   # each digit stops at its first-
                                           # contact depth and trims slowly toward 1 N; 2/3 tuned + 5/5 held-out seeds carry-place
PINCH_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5})   # compliant pinch hold while carrying the lid
THUMB_OPEN_DEG = 20.0                      # thumb CMC opened on the approach: the preshape thumb grazed the bottle at < 1 N and
                                           # tilted it 8-10 deg before the fingers closed; 7-10 mm of path clearance
HELD_STILL_V, HELD_STILL_W = 0.03, 0.3        # m/s, rad/s: a hand-held bottle jitters at 5-14 mm/s, still enough to reach for
TRIPOD_H = 0.008                            # pad height on the 16 mm cap: the pinch harness balanced the three tips at 8 mm (at 11 the
                                           # middle pad sat on the top edge and the carry degenerated to a two-finger pinch)
POUR_IK = {"w_center": 3e-4}               # range centering: pronation / ulnar-deviation margins 6 / 5 -> 18 / 15 deg at no
                                           # trunk cost
# plan parameters a dev run may override with `--set plan.<key>=<json>` (info["dev_args"], {} in the official run)
# with wrist clearance on: the presentation at the chest midline, base 14 cm past the table edge, 8 cm over the
# table (Present arrives 3.5 mm, the right reach 7.6 mm, pinch -> strokes). The first pose (10 cm right of
# the midline, 8 cm past the edge, 6 cm up) is a cross-body reach for the LEFT arm: IK 18-49 mm short on the left
# forearm vs trunk keep-out, upper arm on the chest (kinematic scan + the left-hand harness)
# Presentation presets (`--set plan.pose="midline" | "tilted" | "tilted50"`; the official run uses TUNE["pose"]).
# DEFAULT "tilted50" since 2026-11-14 (the compliant turn verified on the real left-hand hold; whole-plan water
# rehearsal: 29.7, E1-E7, 6 productive strokes, M3 1.0; the midline pose: 29.4, C3 / M3 0).
# "midline" (the first E6 / E7 pose): chest midline, 14 cm past the edge, 8 cm up, 5 deg toward +x: E6 / E7 reached;
#   the wrist does the turning (forearm 0.41x the cap turn), strokes 16-41 deg of cap (C3 / M3 0).
# "tilted" (the pose before the compliant turn): the bottle's axis 45 deg toward world az -45 (cap toward
#   the right forearm), base 3 cm left of the midline, y 0.07, 6 cm up (validated with water: cyl 100 %, spill
#   margin 71 mm at 45 deg), tripod frame axis_tilt 60, the twist skill's stroke opt-ins, the lid reach at the stroke
#   window's start azimuth. Blocker: the loaded turns push the cap at 20-28 N and rip the bottle from the left hand in the
#   first stroke; in full-plan runs the pinch misses the middle digit 4-5 times in a row.
TWIST_KW = {"load_T": 0.35, "approach": 0.015, "return_T": 0.5, "regrip_seek_mm_s": 50, "stroke_deg": 45,
            "regrip_feel_lost": True, "regrip_open_a": -0.3, "back_guard": True}      # the twist harness's settings
L_HOLD_KW = {"thumb_alpha": 0.3, "pull_in": {"mcp": -0.2, "curl": 0.35, "cmc": 0.3}}      # the left-hand hold's settings
# the held-out config on the real left-hand hold (E6 39-51 s, 4-5 productive strokes, C3 0.91-1.0, M3 1.0 on seeds
# 0 / 11 / 12; C2 0 still): the P50 pose, tripod axis_tilt 45, a compliant turn (comply, stiff_comply 0.6,
# lag_max_deg 8) and a pinch that seeks through 2 N
# NO lag_max_deg (with it C2 drops to ~0; without it C2 ~0.5 and C3 0.69-1.0)
TWIST_KW_C06B = {"n_strokes": 4, "comply": True, "stiff_comply": 0.6, "load_T": 0.35, "approach": 0.015,
                 "return_T": 0.6, "regrip_seek_mm_s": 50, "regrip_feel_lost": True, "regrip_open_a": -0.3,
                 "back_guard": True, "regrip_seek_through_N": 2.0}
PINCH_KW_C06B = dict(PINCH_KW, seek_through_N=2.0, timeout_s=5.0)
# the next twist settings: the tripod frame re-centred on the
# SMPL-X hand (the middle needed 22 deg of abduction, range +-15), the lift with the turning grip frozen in rotation,
# strokes to 1 deg of the window's end, a 25 mm lift that clears the neck: C2 0.94-1.0, C3 1.0 on 5 of 6 seeds
TWIST_KW_C06N = dict(TWIST_KW_C06B, center_tripod=True, lift_freeze=True, edge_margin_end_deg=1.0, lift_off_m=0.025,
                     lift_T=0.5)
PINCH_KW_C06N = dict(PINCH_KW_C06B, center=True)
# the lid carries: no hand-stiffness step at the hand-over, joint rate bounded, no IK restarts (branch flips flung
# the cap); the place ends 4 cm up and comes down at 4 cm/s to a 3 mm press; a soft, unpressing release
LID_GRIP_C06N = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5, "stiff_ramp": True},
                     arm_rate_deg_s=150, ik_kw={"restarts": False})
LID_PLACE_C06N = dict(touch_h=0.04, touch_v=0.04, touch_press_m=0.003)
# DEFAULT: + PinchCarry's guards (a touchdown > 4 cm from the spot is not a place: back up and
# carry again; an IK residual > 30 mm for 0.2 s is re-solved with restarts). They never fire on the official start
# (bit-identical to 36 s); on one perturbed start the lid ends on the table instead of the floor
LID_PLACE_R4 = dict(LID_PLACE_C06N, place_tol_m=0.04, ik_rescue_mm=30)
LID_RELEASE_C06N = dict(soft=True, unpress=True, ik_kw={"restarts": False})
POSES = {
    "midline": dict(present_dx=0.0, present_y=0.52, present_z=0.08, present_tilt=PRESENT_TILT_DEG, present_tilt_dir=None,
                    tripod_axis_tilt=None, twist_kw={}, lid_reach_az=None, pinch_kw=PINCH_KW, lid_away_m=0.13, lid_spot=(0.12, 0.10),
                    lid_grip=PINCH_GRIP, lid_place_kw={}, lid_release_kw={}, lid_away_mode="side"),
    "tilted50": dict(present_dx=-0.03, present_y=0.472, present_z=0.06, present_tilt=50.0, present_tilt_dir=-45.0,
                     tripod_axis_tilt=45.0, twist_kw=TWIST_KW_C06N, lid_reach_az=None, pinch_kw=PINCH_KW_C06N,
                     l_thumb_open=30.0, lid_away_m=0.07, lid_spot=(0.20, 0.14), lid_grip=LID_GRIP_C06N,
                     lid_place_kw=LID_PLACE_R4, lid_release_kw=LID_RELEASE_C06N, lid_away_mode="side"),
    "tilted": dict(present_dx=-0.03, present_y=0.452, present_z=0.06, present_tilt=45.0, present_tilt_dir=-45.0,
                   tripod_axis_tilt=60.0, twist_kw=TWIST_KW, lid_reach_az="window", pinch_kw=PINCH_KW, lid_away_m=0.07, lid_spot=(0.20, 0.10),
                   lid_grip=PINCH_GRIP, lid_place_kw={}, lid_release_kw={}, lid_away_mode="side"),
}
TUNE = dict(pose="tilted50", lift_dz=0.06, lift_frac=0.7, lift_T=0.8, lift_stiff=1.1, grasp_grip=0.5, brace=BRACE_STIFF,
            l_reach_trunk=True, present_free_yaw=True, lid_retries=6, unscrew_retries=20,
            twist_trunk=TWIST_TRUNK, trunk_guard=True, l_hold_kw=L_HOLD_KW,
            present_overlap=0.4,         # Present overlaps the lift (removes the palm drop at the lift's stop)
            l_thumb_open=20.0,           # 20 in the plan (with the 15 mm higher approach): the full-length water rehearsal
                                         # = 29.4 / 100, E1-E7, C1 1.0, X2 1.0; with 30 (fixed 3 of 3 approach
                                         # topples in the left-hand harness) the hold was lost to two knocks in strokes 5-6
            unscrew_until_s=1.5, lid_settle_s=1.2,         # the strokes end themselves at thread-free and lift the lid; backstop only
            # cup phase (the skill arguments come from the cup presets; the plan passes them through)
            dst_h=0.06, dst_az=-40.0, dst_standoff=0.0,
            cup_phase="r3f",             # the cup / pour preset (CUP_PHASE below)
            # re-screw on the table (2026-11-14; the tail's skill arguments: TAIL_ARGS)
            work_spot=(-0.03, 0.12),     # the set-down spot for the re-screw: (x from the chest midline, y) m
            rescrew_tail=True,           # True = the whole re-screw tail, "pinch" = re-pinch + hold only, False = none
            lid_up={"dz": 0.06, "above_src": 0.03, "T": 1.2},
            pour_fallback_s=None,        # s of steadying without Stabilise's flag after which the pour starts anyway (cup upright, still);
                                         # OFF: on a perturbed start it poured into a cup the right hand had pushed 2 cm
                                         # and the bottle left the left hand (30.2 vs ~36 without the pour)
            lid2_pinch_until_s=None,
            # DEFAULTS (dev runs: E15 0.7-1.5 s after E14 instead of ~6 s, E16 4.5 s earlier)
            screw_until_seated_s=0.3,    # s the cap must stay seated (E14's tolerance) before the screw step ends (None: the skill's own end)
            l_hold_until_step="R_screw",     # the step whose DONE ends the left hold (and starts L_release); was "R_release"
            l_reach_kw={},               # extra Reach args for the left bottle reach (e.g. {"tip_guard_N": 1.5})
            present_y_live=None,         # m: present at (live shoulder midpoint y + this); None = from the t = 0 shoulders
            lid_spot_from_cup=None,      # [dx, dy] m: lid spot = the cup's start position + this; None = lid_spot (body frame)
            lid_spot_follow_cup=(0.13, 0.22),  # [x, y]: the cup position lid_spot was laid out around; the spot moves with the
                                         # cup (exactly lid_spot within 1 mm of it). DEFAULT; None = off
            cup_fail_skip=True,          # a failed / toppled cup skips the pour instead of ending the episode (no-op otherwise)
            trunk_recenter={"joints": ["_rot"], "T": 1.2, "max_dev_deg": 6.0, "to_dev_deg": 5.0},
                                         # dict for reach.TrunkTo; DEFAULT: idle unless the summed trunk rotation
                                         # exceeds 6 deg (official start 4.8: idle); None = off
            lid_reach_kw={},             # extra Reach args for the first cap reach (e.g. {"retry_branch": true})
            steady_stall_s=8.0,          # s: R_steady ends (and the pour is skipped) if Stabilise's flag never came within
                                         # this long of its start (DEFAULT; official flag at 3.0 s); None = off
                                         # (a perturbed start steadied 81 s without the flag)
            lid_via_spot=None,           # dict {"up_from_table": m, "T": s}: after R_lid_away carry the lid over its table
                                         # spot at that height first (R_lid_over), so R_lid_place only goes down; None = off
            lid_place_yaw=None,          # dict {"step_deg": 30, "ok_mm": 15, "touch_h": 0.04}: the lid's turn about its own
                                         # (vertical) axis at the spot chosen for the arm when the kept-yaw goal is out of
                                         # reach (warm IK residual > ok_mm); None = off (PinchCarry keeps the yaw)
            lid_arm_reset=None,          # dict {"T": s, "skip_below_mm": mm, "dz": m}: before R_lid_place, reach.ArmTo moves
                                         # the right arm in joint space to an IK solution for the lid dz above its spot when
                                         # the warm local solve cannot get there (idle otherwise); None = off
            l_wide=None,                 # dict (C2): the wide approach preshape + straight-in angle chosen per start
                                         # (power.choose_wide_shape; keys degs, thumb, s_range, fingers_open) for L_reach
                                         # (thumb_open 0) and L_grasp; None = off
            kw_extra={},                 # {tune key: {k: v}} merged INTO that dict-valued key after the presets (e.g.
                                         # {"pour_kw": {"pour_az_auto": {}}}); {} = nothing (dev args replace whole keys)
            hold_table_kw={}, lid2_reach_kw={}, lid2_pinch_kw=None, lid2_carry_kw=None, seat_kw={}, screw_kw={},
            lid2_release_kw={}, seat_goal="neck", seat_goal_kw={}, lid2_seatcarry_kw={},
            l_approach_up=0.015, **POSES["midline"])   # the left approach starts 15 mm higher: the palm no longer hits the table at the end of the transport (18-28 N at 0.9-1.0 s in every run before)
# unscrew_retries: each failed TwistStrokes (a lost re-grip) goes back to the reach + pinch and continues from the
# remaining angle; the 120 s episode bounds it (an earlier max 2 ended the policy at 41-48 s with the cap still on)
# present_tilt_dir: deg from world +x of the horizontal direction the bottle's axis tilts toward (None: from the left
# toward the right shoulder, ~ +x); present_free_yaw: Present picks the bottle's turn about its own axis for the arm's
# comfort (a transport option: the az -140 wrap no longer caps the tilt)


# Cup + pour presets (`--set plan.cup_phase="r3a" | "r3b"`; single keys can still be overridden):
# "r3a" = the first official cup phase (38.1): Stabilise (wrap), the earlier pour, the pour may lean the trunk.
# "r3b" (2026-11-14) = Stabilise(mode "steady") with the passenger index lifted and the let-go
#   on the "poured" flag (rubric cyl 100 % of the hold, tilt <= 1.5 deg, drift <= 2.2 mm),
#   the thumb opened 45 deg on the cup approach, the trunk guarded while the right hand holds the cup (arm-only pour),
#   and Pour(v3) from the cup's LEFT (fill 0.755, 0 of 900 out on resume); the full
#   dev rehearsal from t = 0 poured f_pred 0.745 with 9 particles out.
CUP_PHASE = {
    "r3a": dict(dst_reach_kw={"forearm_clear": 0.006, "approach_up": 0.02, "thumb_open_deg": 20.0}, dst_steady_kw={},
                steady_guard=False,
                pour_kw={"tilt_max_deg": POUR_TILT_DEG, "mouth_offset": POUR_MOUTH_OFFSET, "rate_deg_s": POUR_RATE,
                         "ik_kw": POUR_IK}),
    "r3b": dict(dst_reach_kw={"forearm_clear": 0.006, "approach_up": 0.02, "thumb_open_deg": 45.0},
                dst_steady_kw={"mode": "steady", "passenger": {"mcp_flex": -0.5}, "release_flag": "poured"},
                steady_guard=True,
                pour_kw={"v3": True, "trunk": False, "pour_az_deg": 0, "heading_deg": "auto", "back_retreat_m": 0.1,
                         "near_deg": -3, "flow_rate": 70, "mouth_offset": [0.02, 0.025], "rate_deg_s": 15,
                         "rate_hold_deg_s": 5, "tilt_max_deg": 115, "timeout_s": 40, "clear_rim_m": 0.01,
                         "foot_margin_m": 0.008,
                         "ik_kw": {"w_center": 3e-4, "center_joints": ["forearm_pron", "wrist_flex", "wrist_dev", "shoulder_rot"]}},
                place_kw={}),
}
# "r3c" = r3b + the pour args (tilt-back retreat toward the shoulder, approach 8 cm up,
#   spill guard in 4 mm steps, max 8 mm) + Place(free_yaw): full dev rehearsal = 73.6 (E11 56.2,
#   fill 0.748, 5 of 900 out, X8 / X10 full, E13 58.07)
CUP_PHASE["r3c"] = dict(CUP_PHASE["r3b"], pour_kw=dict(CUP_PHASE["r3b"]["pour_kw"], back_dir="shoulder", approach_up=0.08,
                                                       spill_step=0.004, spill_max=0.008),
                        place_kw={"free_yaw": True})
CUP_PHASE["r3a"]["place_kw"] = {}
for _k in ("r3a", "r3b", "r3c"):
    CUP_PHASE[_k].update(dst_release_kw={}, hold_on_support=False)
# "r3d" = r3c + the cup args (reach lead 0.08: the ring tip no longer clips the cup in the transport; the cup
#   release goes 8 cm up / 4 cm back: the default put the little finger into the cap) + HoldOnSupport after the
#   set-down (the placed bottle stays loaded on the table: E11 / X8 / X10)
CUP_PHASE["r3d"] = dict(CUP_PHASE["r3c"], dst_reach_kw=dict(CUP_PHASE["r3c"]["dst_reach_kw"], lead=0.08),
                        dst_release_kw={"up": 0.08, "back_off": 0.04}, hold_on_support=True)
# "r3e" = r3d + the final pour arguments (the clavicle centred too, timeout 45 s; validated on 4 full dev
#   runs from t = 0: nominal + cup +-1 cm seeds 1 / 11 / 12: fill 0.750-0.759, 1-5 of 900 out, X5 / X6 / X8 1.0 on all)
#   + Hold(brace_alpha 0.6): the left squeeze floored while the other hand's pinch / loaded turn is on
CUP_PHASE["r3e"] = dict(CUP_PHASE["r3d"],
                        pour_kw=dict(CUP_PHASE["r3d"]["pour_kw"], timeout_s=45,
                                     ik_kw={"w_center": 3e-4, "center_joints": ["forearm_pron", "wrist_flex", "wrist_dev",
                                                                                "shoulder_rot", "clav_elev"]}),
                        l_hold_kw={**L_HOLD_KW, "brace_alpha": 0.6})
for _k in ("r3a", "r3b", "r3c", "r3d"):
    CUP_PHASE[_k]["l_hold_kw"] = L_HOLD_KW
# "r3f" = r3e with a faster pour (tilt 15 -> 22 deg/s, outflow target 70 -> 90 particles/s): ~2.5 s earlier at the
#   set-down, which brings the release and the return home inside the episode (full dev rehearsal = 93.3,
#   all 16 events: E14 102.0, E15 107.8, E16 110.9; X6 / X7 still full)
CUP_PHASE["r3f"] = dict(CUP_PHASE["r3e"], pour_kw=dict(CUP_PHASE["r3e"]["pour_kw"], rate_deg_s=22, flow_rate=90))
TUNE.update(CUP_PHASE[TUNE["cup_phase"]])
# the on-table re-screw tail arguments (rig: pinned upright bottle at (0.03, 0.05): seed 0 n_sc 7, seed 1 n_sc 9,
# seeds 11 / 13 4 / 0; never seated in 80 s): `--set plan.tail_args="u3c8"`
_WC = {"wrist_flex": 1.0, "wrist_dev": 1.0}
_IKC = {"w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}
TAIL_ARGS = {
    "round2": dict(work_spot=(-0.03, 0.12), seat_goal="neck", seat_goal_kw={}, lid2_pinch_kw=None, lid2_carry_kw=None,
                   lid2_seatcarry_kw={}, seat_kw={}, screw_kw={}, lid2_release_kw={}),
    "u3c8": dict(
        work_spot=(0.03, 0.05), seat_goal="window",
        seat_goal_kw={"up_m": 0.04, "key": "twist_window_cap_seat", "edge_margin_deg": 6.0, "weights": _WC, "pick": "span",
                      "margin_deg": 10.0},
        lid2_pinch_kw={"F_tip_N": 1.0, "touch_hold": True, "k_force": 0.6, "window_s": 3.0, "seek_through_N": 2.0,
                       "timeout_s": 5.0, "center": True},
        lid2_carry_kw={"grip_mode": "depth", "F_floor_N": 1.0, "grip_kw": {"stiff_hand": 0.5, "stiff_ramp": True},
                       "arm_rate_deg_s": 150, "ik_kw": {"restarts": False, **_IKC}},
        lid2_seatcarry_kw={"free_yaw": False, "q_nom_key": "twist_window_cap_seat_q",
                           "ik_kw": {"restarts": False, "margin_deg": 4.0, **_IKC}},
        seat_kw={"control": "track", "drop_in": False, "grip_mode": "depth", "F_floor_N": 1.0,
                 "grip_kw": {"stiff_hand": 1.0, "stiff_ramp": True}, "ik_kw": {"restarts": False, "margin_deg": 4.0, **_IKC},
                 "arm_rate_deg_s": 150, "q_nom_key": "twist_window_cap_seat_q", "press_gain": 0.004, "tilt_gain": 2.0,
                 "max_tries": 3, "dz_max": 0.0005, "dz_backoff": 0.00003},
        screw_kw={"n_strokes": 30, "window_key": "twist_window_cap_seat", "use_live": True, "load_T": 0.35, "approach": 0.015,
                  "return_T": 0.6, "regrip_seek_mm_s": 50, "regrip_feel_lost": True, "regrip_open_a": -0.3,
                  "back_guard": True, "regrip_seek_through_N": 2.0, "center_tripod": True, "lift_freeze": True,
                  "min_turn_deg": 15.0, "edge_margin_deg": 5.0, "edge_margin_end_deg": 3.0, "path_margin_deg": 10.0,
                  "back_home_ki": 2.0, "regrip_home_ki": 2.0, "comply": False, "pinch_min_tips": 2, "regrip_window_s": 1.5,
                  "roll": False, "max_strokes": 40, "max_failed": 8, "timeout_s": 110, "regrip_branch_ik": True,
                  "regrip_memory": False, "path_weights": _WC},
        lid2_release_kw={"soft": True, "unpress": True, "ik_kw": {"restarts": False}}),
}
# "u3c9" = u3c8 + newer screw arguments (re-grip lands within 2 mm of the contact pose, homing gain 6, faster
#   timing, stop 3 deg before the seat; first seated re-screw in the real chain: E14 88.6 s from the E7
#   snapshot) + the re-pinch reach's upper arm kept 10 mm off the trunk (Spine2-RightArm 11.8 mm there without it;
#   gone with it)
TAIL_ARGS["u3c9"] = dict(TAIL_ARGS["u3c8"], lid2_reach_kw={"upper_margin": 0.01},
                         screw_kw=dict(TAIL_ARGS["u3c8"]["screw_kw"], load_T=0.25, return_T=0.45, regrip_home_ki=6.0,
                                       regrip_window_s=0.8, regrip_arrive_mm=2.0, seat_tol_deg=3.0))
TAIL_ARGS["u3c8"]["lid2_reach_kw"] = {}
TAIL_ARGS["round2"]["lid2_reach_kw"] = {}
# "u3c10" = u3c9 with faster screw arguments (re-grip window 0.6 s, return 0.3 s, load 0.15 s,
#   homing gain 4, faster seek; full dev runs from t = 0 seated at 114.6-118.3 s, 87.97-88.06; thin margin)
TAIL_ARGS["u3c10"] = dict(TAIL_ARGS["u3c9"],
                          screw_kw=dict(TAIL_ARGS["u3c9"]["screw_kw"], load_T=0.15, return_T=0.3, regrip_home_ki=4.0,
                                        regrip_window_s=0.6, regrip_seek_mm_s=80, approach=0.012, release_wait_s=0.12,
                                        release_open_T=0.2, release_unload_T=0.08))
TUNE["tail_args"] = "u3c10"         # DEFAULT: full dev rehearsal (r3d + full tail with these) = 80.7
TUNE.update(TAIL_ARGS[TUNE["tail_args"]])        # the keys are TUNE keys (dev overrides pass `tune`'s filter)
# The MuJoCo 4.0.1 flip. Both keys
# are closed-loop on measured state; they are on with the engine flip (patch B: TUNE.update(R5B_TUNE)).
# - lid_place_yaw: after the unscrew the lid's kept-yaw place pose can be out of the arm's reach (4.0.1, official start:
#   warm IK residual 130 mm, lid placed 67-90 mm off its spot, then the cup reach toppled the cup); the option
#   (idle while the kept-yaw goal is reachable within ok_mm) turns the symmetric cap about its own axis for the arm.
# - lid2_carry_kw F_floor_N 1.0 -> 2.0: the re-pinched cap (3 g) was lost 0.3 s into R_lid_up on 4.0.1 (resumed runs:
#   lost in 3 of 4 runs at 1.0 N (one full, three resumed from a 62 s snapshot), 0 of 2 at 2.0 N: small n). 2 N per
#   tip is within the fingertip force people use on small light objects (a grip offset of roughly 0.5-2 N at near-zero
#   load; Westling & Johansson 1984, Exp Brain Res 53:277-284, unverified here).
R5B_TUNE = dict(lid_place_yaw={"step_deg": 30, "ok_mm": 15, "touch_h": 0.04},
                lid2_carry_kw=dict(TUNE["lid2_carry_kw"], F_floor_N=2.0))
TUNE.update(R5B_TUNE)            # FLIP (patch B)
# Body v4 (2026-11-21): the clavicle pivots at the sternoclavicular joint, so clavicle elevation now lifts
# the GH centre ~1.5x more per degree and the per-tick IK reaches for it: the left hand's rise from the lap drove the
# upper arm 12-17 mm into the chest keep-out (body_upper), the IK escaped by leaning the trunk 40 deg / elbow 143 deg and
# the hand arrived swinging (the bottle toppled at 46 deg). The left reach keeps the upper arm 10 mm off the
# trunk (the margin lid2_reach_kw already uses), so the clavicle stays low and the shoulder / elbow lift the hand.
# The right reach to the cap keeps the same 10 mm (without it the arm arrived with the clavicle high and the stroke path
# hit the forearm's comfort band after 33-37 deg: 11 unproductive strokes, 28-41 deg of cap each). The
# stroke window on v4 runs 18 deg further back (lo -118 vs -100 on v3, ended by the upper-arm-vs-chest guard); re-grips
# that close there missed the cap (thumb 9 mm short, 3-4 failed re-grips of ~4 s each), so each
# stroke starts 20 deg inside the window's start (edge_margin_deg 20: 56 deg strokes, no failed re-grip).
# With water (the official run) the left hand still clipped the bottle in the approach (tilt 8-15 deg at 1.4-1.6 s, the
# close 27 mm late, grasp at 5.0 s); the presented bottle then sat at another yaw and the cap reach stalled 46 mm short
# in a high-elbow branch (6 retries, plan over at 18 s: 11.6). The final approach is slowed to <= 0.15 m/s
# (Reach approach_v_max: people slow the last part of a reach to grasp, Jeannerod 1984; grasp at 3.65 s,
# tilt <= 6 deg) and a failed cap reach retries from a plan-time posture (retry_branch).
V4_TUNE = dict(l_reach_kw={"upper_margin": 0.01, "approach_v_max": 0.15},
               lid_reach_kw={"upper_margin": 0.01, "retry_branch": True},
               kw_extra={"twist_kw": {"edge_margin_deg": 20.0}})
TUNE.update(V4_TUNE)
# per-step IK clavicle cost (kin.solve joint_cost, an opt-in): {step name: {joint suffix: multiplier}}.
# The wrapped step's IK calls see ctx.kin.solve_defaults["joint_cost"] only while that step runs; {} = off.
TUNE["step_joint_cost"] = {}
# per-step kin solve_defaults ({step name: {solve_defaults key: value}}), e.g. the carry's range centering on the
# re-pinch reach so it arrives in the posture R_lid_up's IK (lid2_carry_kw _IKC) wants; {} = off. Merged with
# step_joint_cost (that one sets "joint_cost").
TUNE["step_solve_defaults"] = {}
# the end of the episode. None = both hands home at once (as before). {"order": "L_first", "trunk_home": {...}}:
# the left hand lets go and goes home first while the right hand stays over the capped bottle, the trunk then sits back
# up to its start posture (reach.TrunkTo kwargs; the reaches leave Spine1/Spine2 ~10 deg further forward for the rest of
# the episode), then the right hand goes home. With both homes at once the two hands met over the bottle (L thumb vs R
# middle finger 35-54 N, the bottle knocked over) and the leaned trunk put the rest posture into the
# thighs (thumb-leg 195 N) with the wrists 6-7 cm off their start (E16 missed). "r_home_kw": Home kwargs of the right
# hand's return (e.g. T: from over the capped bottle the 2.45 s default return dropped 0.5 m at 2.3 m/s into the hips).
TUNE["end_seq"] = None
# body v4 candidate (V4B_TUNE):
# - pour_az_deg -20: the bottle comes in from the cup's front-left instead of straight from its left; from the left the
#   left thumb met the right (steadying) thumb on the rim (26 N, 41-43 s), the cup was pushed 3.5 cm, the bottle slid
#   24 mm / 14 deg in the left hand and 24 % spilled; at -20: 0.8 % out.
# - the table re-pinch: the final approach slowed to <= 0.15 m/s (as the left reach) and the pinch 2 mm lower
#   (TripodPinch dz): without them the hand rose ~5 mm during the close, the index passed over the 16 mm cap and missed (no
#   tripod, cap knocked off); with both the re-pinch held.
# - the clavicle cost on the right arm's cap phase (a kin opt-in; people elevate the SC joint ~5-11 deg, Ludewig
#   2009): wider stroke window (100 vs 84 deg), 74-92 deg strokes (5 instead of 6), cap off 7.8 s earlier.
# - ThreadSeat push 1.5 N (was the 1 N default), 4 tries: the cap perched 3x on the neck's chamfer lead-in at ~1 N.
_JC = {"clav_elev": 20.0, "clav_prot": 20.0}
# the clavicle cost is NOT in the default (dev: --set plan.step_joint_cost=<V4B_JC as JSON>): with it C2 / C3 / C5 go full
# but the changed cup state made the pour spill or the re-pinch hand fling the cup (79.3, 83.4);
# without it: 86.31, all 16 events
V4B_JC = {k: _JC for k in ("R_reach_lid", "R_pinch_lid", "R_unscrew", "R_lid_off", "R_lid_away", "R_lid_place",
                           "R_lid_settle", "R_lid_release")}
V4B_TUNE = dict(
    # (kw_extra: merged into these dict keys after the presets; TAIL_ARGS would override the keys set directly)
    kw_extra={**TUNE["kw_extra"], "pour_kw": {"pour_az_deg": -20}, "lid2_reach_kw": {"approach_v_max": 0.15},
              "lid2_pinch_kw": {"dz": -0.002}, "seat_kw": {"push_N": 1.5, "max_tries": 4},
              # the released hand backs 9 cm up off the seated cap (was 5): on the way home the right middle finger
              # knocked the re-capped bottle over at 102.3 s (X10)
              "lid2_release_kw": {"back_off": 0.09}})
TUNE.update(V4B_TUNE)
# V4C (DEFAULT): 90.97 (E1-E16, audit ok; 86.31 without the clavicle cost)
# - the clavicle cost on the right arm's cap phase (V4B_JC above): C2 / C3 / C5 go full;
# - the re-pinch reach and pinch with the re-screw carry's range centering (_IKC: wrists + clavicle to mid-range):
#   without it R_lid_up's first solves re-centred the arm in 0.1-0.4 s (clav_elev 34 -> 16, shoulder_rot 9 -> 64 deg) and
#   flung hand + cap 6-9 cm toward the cup (it knocked the cup over once); now the lift is smooth and the shrug
#   at the re-pinch drops from 34 to 16 deg (the re-centring now happens at the reach's start, with the hand free: the
#   upper arm touches the chest 8 mm there, the one self-penetration left);
# - end_seq: left hand home first, the trunk back to its start posture, then the right hand in 3.5 s (see end_seq).
_CEN = {"w_center": _IKC["w_center"], "center_joints": list(_IKC["center_joints"])}
TUNE["step_joint_cost"] = V4B_JC
TUNE["step_solve_defaults"] = {"R_reach_lid2": _CEN, "R_pinch_lid2": _CEN}
TUNE["end_seq"] = {"order": "L_first", "trunk_home": {"joints": ["_flex", "_lat", "_rot"], "T": 1.5},
                   "r_home_kw": {"T": 3.5, "fresh_start": True, "nom_blend": True}}   # Home opt-ins (removes the end jolt)
# the lid grip of the re-screw carries: depth-regulated pinch, stiffness ramp, bounded joint rate
LID2_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, arm_rate_deg_s=150,
                 ik_kw={"restarts": False})


def _kw_if_accepted(cls, **kw) -> dict:
    """Only the keyword arguments `cls.__init__` accepts (optional skill parameters may land after the plan)."""
    import inspect
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kw
    return {k: val for k, val in kw.items() if k in params}


def _steady_until(base, stall_s):
    """R_steady's `until`: `base` (or None), and with stall_s also true once the step has run stall_s without
    Stabilise's flag ever being set (a stalled steady grip: the pour is then skipped and the chain goes on). Returns
    `base` itself when stall_s is None, so the official plan is unchanged."""
    if stall_s is None:
        return base
    mem = {"t0": None, "seen": False}

    def until(c):
        if base is not None and base(c):
            return True
        if mem["t0"] is None:
            mem["t0"] = float(c.t)
        if c.blackboard.get(f"stabilised_{DST}"):
            mem["seen"] = True
        stalled = (not mem["seen"]) and float(c.t) - mem["t0"] >= float(stall_s)
        if stalled:
            c.mark(step="R_steady", event="steady_stalled", after_s=round(float(c.t) - mem["t0"], 2))
        return stalled
    return until


def near_pose(obj: str, key: str, tol_m: float, tol_tilt_deg: float):
    """The object's base within tol_m of the blackboard pose `key` and its axis within tol_tilt_deg of that pose's +z."""
    def pred(c):
        g = c.blackboard.get(key)
        if g is None:
            return False
        o = c.scene.obj(obj)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(o.axis @ g.R[:, 2])))))
        return float(np.linalg.norm(o.base - g.p)) <= tol_m and ang <= tol_tilt_deg
    return pred


def lid_spot_pose(c, spot_xy):
    """The lid's goal on the table at spot_xy, upright (PinchCarry keeps the lid's own yaw; lower_to_contact finds the top)."""
    sc = c.scene
    lid = sc.obj(LID)
    return Pose(np.array([spot_xy[0], spot_xy[1], sc.table_z + 0.002]), _up_frame())


def lid_place_goal_yaw(c, spot_xy, cfg: dict):
    """lid_place_yaw: the lid's place goal with its turn about its own axis chosen for the arm. First the goal
    PinchCarry(free_yaw) would use (the swing that brings the lid's measured axis upright, its yaw kept); if a warm IK
    from the commanded posture puts the hand for it within ok_mm (at the touch height above the spot), that goal exactly;
    else the yaw (about the vertical) with the least residual on a step_deg grid. Evidence: after a shifted chain the
    kept-yaw goal was 134-193 mm out of reach even with IK restarts (the cap gripped 50-56 deg
    tilted from the unscrew); a cap is round, so any turn about its axis is the same place."""
    from hoigenbench.skills import _b2util as U
    g = lid_spot_pose(c, spot_xy)
    p_o, R_o = U.object_pose(c, LID)
    z_c, z_g = R_o[:, 2], np.asarray(g.R, float)[:, 2]
    w = np.cross(z_c, z_g)
    ang = math.atan2(float(np.linalg.norm(w)), float(z_c @ z_g))
    R_sw = (U.rot_about(w, ang) @ R_o) if np.linalg.norm(w) > 1e-9 else R_o.copy()
    p_rel, R_rel = U.grasp_transform_cmd(c, "R", LID)
    p_t = np.asarray(g.p, float) + np.array([0.0, 0.0, float(cfg.get("touch_h", 0.04))])

    def resid(R):
        p_h, R_h = U.wrist_from_object(p_t, R, p_rel, R_rel)
        c.kin.set_commanded(c.cmd.targets)
        return float(c.kin.reachable("R", Pose(p_h, R_h), iters=60, restarts=False).pos_err_m)

    r0 = resid(R_sw)
    rows, best = [(0.0, round(1e3 * r0, 1))], (r0, 0.0, R_sw)
    if r0 * 1e3 > float(cfg.get("ok_mm", 15.0)):
        step = float(cfg.get("step_deg", 30.0))
        for yaw in np.arange(step, 360.0 - 1e-6, step):
            R = U.rot_about(np.array([0.0, 0.0, 1.0]), math.radians(float(yaw))) @ R_sw
            r = resid(R)
            rows.append((float(yaw), round(1e3 * r, 1)))
            if r < best[0]:
                best = (r, float(yaw), R)
    c.kin.set_commanded(c.cmd.targets)
    c.mark(event="lid_place_yaw", chosen_deg=best[1], resid_mm=round(1e3 * best[0], 1), rows=rows)
    return Pose(np.asarray(g.p, float), best[2])


def step_is(name: str, status: str):
    return lambda c: c.blackboard.get("steps", {}).get(name) == status


def _link(ctx, name):
    return np.asarray(ctx.obs["link_pos"][ctx.info["link_names"].index(name)], float)


def _up_frame(axis_tilt_deg: float = 0.0, toward=(1.0, 0.0, 0.0)):
    """Rotation whose +z is the object's up axis, tilted axis_tilt_deg toward `toward` (world)."""
    from scipy.spatial.transform import Rotation as Rot
    t = np.asarray(toward, float)
    t = t - np.array([0, 0, 1.0]) * t[2]
    t /= max(np.linalg.norm(t), 1e-9)
    rotvec = np.cross([0, 0, 1.0], t) * math.radians(axis_tilt_deg)
    return Rot.from_rotvec(rotvec).as_matrix()


def tune(info) -> dict:
    """TUNE, the chosen pose preset, then the dev run's `plan.<key>` overrides (none in the official run)."""
    dv = {k[5:]: v for k, v in ((info or {}).get("dev_args") or {}).items() if k.startswith("plan.") and k[5:] in TUNE}
    pose = dv.get("pose", TUNE["pose"])
    cup = dv.get("cup_phase", TUNE["cup_phase"])
    tail = dv.get("tail_args", TUNE["tail_args"])
    out = {**TUNE, **POSES[pose], **CUP_PHASE[cup], **TAIL_ARGS[tail], **dv}
    for k, extra in (out.get("kw_extra") or {}).items():         # merge into dict-valued keys (none by default)
        out[k] = {**(out.get(k) or {}), **extra}
    return out


def _axis_frame(axis) -> np.ndarray:
    """Rotation whose +z is `axis` (unit), with the least turn from upright."""
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-9)
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(a[2])))))
    return _up_frame(tilt, toward=(a[0], a[1], 0.0)) if tilt > 1e-3 else np.eye(3)


def lid_clear_live(c, up: float = 0.05) -> Pose:
    """The freed lid lifted `up` m along the source's CURRENT axis from its current neck top (the bottle is held in the
    presentation pose by then, not where the scene started: an earlier static pose sent the lid to the table spot)."""
    src = c.scene.obj(SRC)
    axis = np.asarray(src.axis, float)
    neck_top = np.asarray(src.base, float) + axis * src.height
    return Pose(neck_top + axis * up, _axis_frame(axis))


def lid_away_live(c, side_m: float = 0.13, up: float = 0.06) -> Pose:
    """The freed lid moved off the neck toward the lid hand's side at the lifted height, upright, so the descent to the
    table spot does not pass the held bottle (the straight carry from over the neck to the table brought the
    right index onto the bottle at 8-17 N and knocked it out of the left hand, 1 s after E6)."""
    src = c.scene.obj(SRC)
    axis = np.asarray(src.axis, float)
    top = np.asarray(src.base, float) + axis * (src.height + up)
    # a lid lifted off a TILTED bottle keeps the bottle's axis here (turning it upright on the spot swung the hand into
    # the neck: index 530 N, lid lost, r2t50_W2); lid_place turns it upright on the way down
    R = _axis_frame(axis) if float(src.tilt_deg) > 15.0 else np.eye(3)
    return Pose(top + np.array([side_m, -0.03, 0.0]), R)


def lid_over_spot(c, spot_xy, up_from_table: float = 0.12) -> Pose:
    """The freed lid carried over its table spot, upright, at the height it has (at least `up_from_table` over the
    table), so the place only goes down (lid_away_mode "over_spot"). An alternative to the 'aside' pose for the tilted
    presentation (35.8 vs 36.8 with "side" on the official initial state, C4 91 vs 98 %;
    "side" stays the default, this is the option for the seeds where the aside pose failed): 7 cm right of the
    tilted neck left the arm near its limits on some seeds (shoulder abduction 78, wrist flexion -62 deg) and the place
    from there set the cap off the table edge or released it in the air (U: c06l s0, c06m s14, c06n s15). The turn to
    upright is spread over the carry (min-jerk), so it happens away from the neck (uprighting ON the neck jammed the
    index at 530 N, r2t50_W2)."""
    lid = c.scene.obj(LID)
    z = max(float(lid.base[2]), c.scene.table_z + up_from_table)
    return Pose(np.array([spot_xy[0], spot_xy[1], z]), np.eye(3))


def lid_over_neck_live(c, up: float = 0.02) -> Pose:
    """The lid held `up` m above its seated height on the source's CURRENT neck, its axis along the source's axis (the
    source may stand a few degrees off vertical in the left hand), for ThreadSeat to set down."""
    src, lid = c.scene.obj(SRC), c.scene.obj(LID)
    axis = np.asarray(src.axis, float)
    neck_top = np.asarray(src.base, float) + axis * src.height
    return Pose(neck_top + axis * up - axis * lid.height, _axis_frame(axis) if float(src.tilt_deg) > 5.0 else _up_frame())


def _lid_spot(sc, chest, T) -> tuple:
    """The lid's table spot: lid_spot (body frame: x from the chest midline, y), moved with the cup when
    lid_spot_follow_cup = the cup position [x, y] that spot was laid out around and the cup stands more than 1 mm from
    it (within 1 mm the spot is exactly the body-frame one); lid_spot_from_cup [dx, dy] (cup + offset) is the
    earlier form of the same idea."""
    base = (float(chest[0] + T["lid_spot"][0]), float(T["lid_spot"][1]))
    cup = np.asarray(sc.obj(DST).base, float)[:2]
    if T.get("lid_spot_follow_cup"):
        d = cup - np.asarray(T["lid_spot_follow_cup"], float)
        if float(np.linalg.norm(d)) > 1e-3:
            return (base[0] + float(d[0]), base[1] + float(d[1]))
        return base
    if T.get("lid_spot_from_cup"):
        return (float(cup[0] + T["lid_spot_from_cup"][0]), float(cup[1] + T["lid_spot_from_cup"][1]))
    return base


def scene_poses(ctx, T: dict | None = None) -> dict:
    """The working poses the plan needs, all from the scene: where the source is presented for the other hand
    (in front of the chest, nearer the working shoulder, mouth at chest height, axis a few degrees toward the
    working hand), where a freed lid is lifted clear, and where a lid is brought above the neck to be seated.
    Object goals are poses of the OBJECT frame (base centre, up axis); Carry / Present / PinchCarry map them to
    the wrist through the grasp transform."""
    T = T or tune(ctx.info)
    sc = ctx.scene
    src, lid = sc.obj(SRC), sc.obj(LID)
    shL, shR = _link(ctx, "LeftArm"), _link(ctx, "RightArm")
    chest = 0.5 * (shL + shR)
    # the source presented over the table, 12 cm past its near edge (y = 0 in the world frame), a little toward the
    # lid hand, base 10 cm above the top: the shoulders sit ~0.38 m behind the edge, so a chest-relative y put the
    # bottle over the lap
    # low and close, as people hold a bottle to unscrew it: base 3 cm over the table, 8 cm past the edge, a little
    # toward the lid hand, axis tilted 15 deg toward that hand (at table + 10 cm the cap sat at 1.04 m and
    # the right hand's reach was IK-infeasible by 97 mm)
    present_p = np.array([chest[0] + T["present_dx"], max(-0.05, chest[1] + T["present_y"]), sc.table_z + T["present_z"]])   # base of the source
    tdir = shR - shL if T.get("present_tilt_dir") is None else np.array(
        [math.cos(math.radians(T["present_tilt_dir"])), math.sin(math.radians(T["present_tilt_dir"])), 0.0])
    present_R = _up_frame(T["present_tilt"], toward=tdir)                              # leaning toward the lid hand
    axis = src.axis
    neck_top = src.base + axis * src.height
    return {"present_pose": Pose(present_p, present_R),
            "lid_clear_pose": Pose(neck_top + axis * 0.05, _up_frame()),
            "lid_over_neck_pose": Pose(neck_top + axis * 0.02 - axis * lid.height, _up_frame()),
            # after the pour the source is set down (still held) at a work spot near the midline, 12 cm past the
            # edge, where the lid hand can re-screw it (the rubric's set-down may be anywhere on the table top; the
            # original spot is 24 cm out of the right hand's reach for a pinch coming down the cap axis); the lid
            # is parked beside that spot
            "work_spot_xy": (float(chest[0] + T["work_spot"][0]), float(T["work_spot"][1])),
            # lid_spot_from_cup: the lid spot keeps a fixed offset from the cup as it stands at the start, so
            # the cup reach / wrap and the re-pinch meet the lid exactly as on the official start (with the spot fixed in
            # the body frame a cup moved 1-1.5 cm toward it blocked the re-pinch reach or had the lid
            # flipped by the wrapping hand; moving the spot 12 cm further right broke the official tail)
            "lid_spot_xy": _lid_spot(sc, chest, T)}


class _JointCost:
    """Wraps a skill: while ITS start / step / stop run, ctx.kin.solve_defaults holds the given keys (the opt-in IK
    clavicle cost "joint_cost", or the range centering "w_center" / "center_joints"), restored afterwards, so other
    lanes' solves in the same tick are unchanged. `cost`: a joint_cost dict, or {"solve_defaults": {key: value}}."""

    def __init__(self, skill, cost: dict):
        sd = dict(cost["solve_defaults"]) if "solve_defaults" in cost else {"joint_cost": dict(cost)}
        self.__dict__["_s"], self.__dict__["_c"] = skill, sd

    def __getattr__(self, k):
        return getattr(self.__dict__["_s"], k)

    def __setattr__(self, k, v):
        setattr(self.__dict__["_s"], k, v)

    def _run(self, fn, ctx):
        d = ctx.kin.solve_defaults
        saved = {k: (k in d, d.get(k)) for k in self.__dict__["_c"]}
        d.update(self.__dict__["_c"])
        try:
            return fn(ctx)
        finally:
            for k, (had, old) in saved.items():
                if had:
                    d[k] = old
                else:
                    d.pop(k, None)

    def start(self, ctx):
        return self._run(self.__dict__["_s"].start, ctx)

    def step(self, ctx):
        return self._run(self.__dict__["_s"].step, ctx)

    def stop(self, ctx):
        return self._run(self.__dict__["_s"].stop, ctx)


def _with_joint_cost(plan: Plan, costs: dict) -> Plan:
    for s in plan.steps:
        if costs and s.name in costs and costs[s.name]:
            s.skill = _JointCost(s.skill, costs[s.name])
    return plan


def build_plan(info: dict, ctx) -> Plan:
    T = tune(info)
    sd = {k: {"solve_defaults": {**({"joint_cost": dict(v)} if v else {})}} for k, v in (T.get("step_joint_cost") or {}).items()}
    for k, v in (T.get("step_solve_defaults") or {}).items():
        sd.setdefault(k, {"solve_defaults": {}})["solve_defaults"].update(v)
    return _with_joint_cost(_build_plan(info, ctx), {k: v for k, v in sd.items() if v["solve_defaults"]})


def _build_plan(info: dict, ctx) -> Plan:
    assert set((SRC, LID, DST)) <= set(info["object_names"]), info["object_names"]
    sc = ctx.scene
    src, lid, dst = sc.obj(SRC), sc.obj(LID), sc.obj(DST)
    hL, hR = ctx.hands["L"], ctx.hands["R"]
    T = tune(info)
    if T != TUNE:
        ctx.mark(event="plan_tune", **{k: v for k, v in T.items() if TUNE[k] != v})
    ctx.blackboard.update(scene_poses(ctx, T))          # static poses from the initial scene; skills refresh the live ones
    # hand shapes from the objects' own geometry (the planner picks palm height / knuckle tilt from obj; the cup is
    # 80 mm tall: a 3-finger wrap with the index out of the opening, tilt 15 / palm 60 mm reaches clear of the table)
    wrap_src = hL.shape("wrap", radius=src.radius_at(0.05), obj=src, thumb="body")
    # C2 (off by default): the wide approach preshape, its straight-in angle chosen from the bottle's MEASURED
    # pose by the digits' swept clearance (power.choose_wide_shape); used by the reach and the grasp, the hold keeps wrap_src
    wrap_app, l_thumb_open = wrap_src, T["l_thumb_open"]
    if T["l_wide"]:
        from hoigenbench.grasp.families.power import choose_wide_shape
        kw_w = {k: v for k, v in dict(T["l_wide"]).items() if k in ("thumb", "s_range", "fingers_open")}
        wrap_app, _rep = choose_wide_shape(ctx, "L", wrap_src,
                                           lambda c: wrap_src.wrist_for(c.scene.obj(SRC), region=(SRC_GRASP_H, SRC_GRASP_AZ)),
                                           SRC, approach_degs=tuple(T["l_wide"].get("degs", (15.0, 30.0, 40.0))),
                                           approach_up=T["l_approach_up"], **kw_w)
        l_thumb_open = 0.0
    tri_kw = {} if T["tripod_axis_tilt"] is None else {"axis_tilt_deg": float(T["tripod_axis_tilt"])}
    tripod = hR.shape("tripod", radius=lid.radius_at(0.008), h=TRIPOD_H, **tri_kw)
    wrap_dst = hR.shape("wrap", radius=dst.radius_at(0.06), obj=dst, thumb="body", fingers=("middle", "ring", "little"))
    lid_axis = lambda c: (c.scene.obj(LID).base, c.scene.obj(LID).axis)

    def lid_away_goal(c):
        if T["lid_away_mode"] == "over_spot":
            return lid_over_spot(c, spot)
        return lid_away_live(c, side_m=float(T["lid_away_m"]))

    def lid_az(c):
        """The lid reach's thumb azimuth: the shape's default, or (tilted preset) where the first stroke starts in the
        stroke window (twist.stroke_start_az, cached on the blackboard for TwistStrokes)."""
        if T["lid_reach_az"] == "window":
            from hoigenbench.skills.twist import stroke_start_az
            return stroke_start_az(c, "R", LID, tripod, mate=SRC, trunk=bool(T["twist_trunk"]))
        return T["lid_reach_az"]
    spot = ctx.blackboard["lid_spot_xy"]                       # a lid spot nearer the working shoulder, on the table

    def present_goal(c):
        """The presentation pose. present_y_live: its y is taken from the shoulders measured when the
        presentation starts (the left reach leans the trunk 6-10 cm forward and it stays leaned: from a farther bottle the
        presented cap ended 3.6 cm closer to the right shoulder than in the official run and the cap reach was IK-short
        44-51 mm); None = the pose computed from the shoulders at t = 0."""
        if T["present_y_live"] is None:
            return c.blackboard["present_pose"]
        g = c.blackboard.get("present_pose_live")
        if g is None:
            base = c.blackboard["present_pose"]
            shL, shR = _link(c, "LeftArm"), _link(c, "RightArm")
            y = 0.5 * float(shL[1] + shR[1]) + float(T["present_y_live"])
            g = c.blackboard["present_pose_live"] = Pose(np.array([base.p[0], y, base.p[2]]), base.R)
            c.mark(event="present_pose_live", y=round(y, 4), y_t0=round(float(base.p[1]), 4))
        return g

    def lid_up_goal(c):
        """The pinched lid straight up from where it is: dz m, and at least above_src m over the source's top."""
        lb = np.asarray(c.scene.obj(LID).base, float)
        top = float(np.asarray(c.scene.obj(SRC).top, float)[2])
        z = max(lb[2] + float(T["lid_up"]["dz"]), top + float(T["lid_up"]["above_src"]))
        # keep_R (off by default): lift with the cap's measured orientation (a pure translation; the turn to
        # upright then happens in R_lid_carry, away from the cup); the re-pinched cap sits 3.5-7.7 deg tilted
        R = np.asarray(c.scene.obj(LID).R, float) if T["lid_up"].get("keep_R") else np.eye(3)
        return Pose(np.array([lb[0], lb[1], z]), R)

    def lid_seat_goal(c):
        """The carry goal for the re-screw: the cap 40 mm above the thread start on the bottle's live axis, turned so the
        hand lands at the re-screw window's start (twist.seat_approach_pose; plans the window from the live bottle)."""
        from hoigenbench.skills.twist import seat_approach_pose
        return seat_approach_pose(c, "R", LID, SRC, tripod, direction=-1, **T["seat_goal_kw"])

    return Plan(
        # left hand: grasp the source and present it in front of the body, slightly toward the right hand
        # left palm azimuth -140 (the pour scan: the only grasp side from which the pour over the cup reaches, and
        # inside the reachable -120..-180 band); the cup from az 0 (the clean IK solution; -42 puts the forearm at its margin)
        Step("L_reach", Reach("L", goal=lambda c: wrap_src.wrist_for(c.scene.obj(SRC), region=(SRC_GRASP_H, SRC_GRASP_AZ)),
                              shape=wrap_app, size=2 * src.radius_at(0.05), trunk=bool(T["l_reach_trunk"]),
                              **_kw_if_accepted(Reach, obj=SRC, thumb_open_deg=l_thumb_open, approach_up=T["l_approach_up"],
                                                **T["l_reach_kw"])), lane="L",
             on_fail=Retry("L_reach", max=1)),
        Step("L_grasp", WrapGrasp("L", SRC, wrap_app, grip=T["grasp_grip"]), lane="L", after="L_reach", overlap_s=0.15,
             on_fail=Retry("L_reach", max=1)),
        # bimanual rule (executor guard_trunk): while the left hand holds the bottle (for the unscrew, then open), the
        # right side's skills do not move the trunk (a trunk motion dropped the held bottle 6 cm)
        Step("L_hold", Hold("L", SRC, wrap_src, mass_kg=src.mass, **_kw_if_accepted(Hold, **(T["l_hold_kw"] or {}))),
             lane="L_hand", after="L_grasp",
             # until the bottle is back on the table after the re-screw (an earlier until=held_for(cap_seated) was always
             # False through an events bug; fixed, it would be TRUE at the start: the cap begins seated)
             # the left hand lets go once the cap is seated (R_screw done), in parallel with the right hand's release
             until=step_is(T["l_hold_until_step"], "done"), guard_trunk=bool(T["trunk_guard"])),
        Step("L_lift", Lift("L", SRC, dz=T["lift_dz"], T=T["lift_T"], **_kw_if_accepted(Lift, lifted_frac=T["lift_frac"], stiff_arm=T["lift_stiff"])),
             lane="L", after="L_grasp"),
        Step("L_present", Present("L", SRC, goal=present_goal, hold_T=None,
                                  **_kw_if_accepted(Present, stiff_arm=T["brace"], free_yaw=bool(T["present_free_yaw"]))), lane="L", after="L_lift",
             overlap_s=float(T["present_overlap"]),
             until=lambda c: c.blackboard.get("lid_off", False) or step_is("R_lid_off", "done")(c),
             guard_trunk=bool(T["trunk_guard"])),
        # trunk_recenter: once the bottle is lifted, the trunk's rotation / side bend return to their start
        # values while the left arm carries the bottle to the presentation (object-mode IK compensates); a farther bottle
        # had left the chest rotated 5 deg further left and the right reach to the cap stuck on the chest guard
        *((Step("L_trunk", TrunkTo(**T["trunk_recenter"]), lane="L_trunk", after="L_lift"),) if T["trunk_recenter"] else ()),
        # right hand: pinch the lid, unscrew in exactly N strokes (the left hand counter-twists), carry the lid to the table
        # (no overlap into the pinch until the pinch continues the reach track through the ArmDriver: with it the close was 32 mm short)
        Step("R_reach_lid", Reach("R", goal=lambda c: tripod.wrist_for(c.scene.obj(LID), region=(TRIPOD_H, lid_az(c))), shape=tripod,
                                  size=2 * lid.radius_at(0.008), **_kw_if_accepted(Reach, obj=LID, other_arm_clear=0.005, stiff_arrive=1.0,
                                                                     tilt_fail_deg=80.0, **T["lid_reach_kw"])), lane="R",
             on_fail=Retry("R_reach_lid", max=T["lid_retries"]),
             when=E.all_of(step_is("L_present", "active"),
                           # Present parks the bottle 4-6 cm above its goal (the forearm's table clearance);
                           # the cue is "near the plan and still", the reach goes to the cap wherever it is
                           E.any_of(lambda c: bool(c.blackboard.get(f"presented_{SRC}")), near_pose(SRC, "present_pose", 0.12, 20.0)),
                           E.held_for(E.stationary(SRC, v=HELD_STILL_V, w=HELD_STILL_W), 0.5))),
        Step("R_pinch_lid", TripodPinch("R", LID, tripod, **_kw_if_accepted(TripodPinch, **(T["pinch_kw"] or PINCH_KW))), lane="R", after="R_reach_lid",
             on_fail=Retry("R_reach_lid", max=T["lid_retries"])),
        # the strokes end themselves when the thread frees and lift the loose lid 12 mm with the turning grip; the
        # `until` is only a backstop, held 1.5 s so the skill's own lift-off runs first
        Step("R_unscrew", TwistStrokes("R", LID, lid_axis, tripod, direction=+1,
                                       **_kw_if_accepted(TwistStrokes, **{"n_strokes": N_STROKES, "mate": SRC,
                                                                          "trunk": bool(T["twist_trunk"]), **(T["twist_kw"] or {})})),
             lane="R", after="R_pinch_lid", until=E.held_for(E.thread_free(), float(T["unscrew_until_s"])),
             on_fail=Retry("R_reach_lid", max=T["unscrew_retries"])),
        # (the L_counter step is gone. It came after L_present, which runs until the lid is off, so it never
        # started, and L_pour waited for it: the pour could never start)
        # the freed lid straight up the bottle's axis from where it is; a lost lid falls back onto the neck (neck v2
        # catches it), so a failure goes back to the reach + pinch (the unscrew step then ends at once
        # if the thread is still free, or turns the last degrees)
        Step("R_lid_off", PinchCarry("R", LID, goal=lid_clear_live, T=0.6,
                                     **_kw_if_accepted(PinchCarry, **T["lid_grip"])), lane="R", after="R_unscrew",
             on_fail=Retry("R_reach_lid", max=T["lid_retries"])),
        # a lid lost on its way to the table lands on the table (or the lap): the plan goes on (Skip) instead of
        # aborting, so a lid that comes to rest on the table still counts (E7 / X4)
        # (tilted presets: lid_away_m 0, the neck already points away from the bottle's body toward the lid hand, and
        # 13 cm further right was out of reach: IK 44-100 mm short, the lid lost, r2t50_W)
        Step("R_lid_away", PinchCarry("R", LID, goal=lid_away_goal, T=0.8 if T["lid_away_mode"] == "side" else 1.0,
                                      **_kw_if_accepted(PinchCarry, **T["lid_grip"])),
             lane="R", after="R_lid_off", on_fail=Skip()),
        # lid_via_spot (off by default): on a perturbed start the place's per-tick IK lost the spot from the aside pose
        # over the lap (residual 29 -> 250 mm) and the cap touched the table edge 107 mm off and rolled to
        # the floor; with this the lid is first carried over its spot (above the table), then only lowered
        *((Step("R_lid_over", PinchCarry("R", LID, goal=lambda c: lid_over_spot(c, spot, float(T["lid_via_spot"].get("up_from_table", 0.12))),
                                         T=T["lid_via_spot"].get("T"), **_kw_if_accepted(PinchCarry, **T["lid_grip"])),
                lane="R", after="R_lid_away", on_fail=Skip()),) if T["lid_via_spot"] else ()),
        # lid_arm_reset (off by default): the arm re-posed in joint space when the warm IK cannot reach the spot
        *((Step("R_lid_arm", ArmTo("R", LID, goal=lambda c: Pose(np.asarray(lid_spot_pose(c, spot).p, float)
                                                                + np.array([0.0, 0.0, float(T["lid_arm_reset"].get("dz", 0.05))]), np.eye(3)),
                                   T=float(T["lid_arm_reset"].get("T", 1.2)),
                                   skip_below_mm=float(T["lid_arm_reset"].get("skip_below_mm", 15.0))),
                lane="R", after="R_lid_away", on_fail=Skip()),) if T["lid_arm_reset"] else ()),
        Step("R_lid_place", PinchCarry("R", LID, goal=((lambda c: lid_place_goal_yaw(c, spot, T["lid_place_yaw"])) if T["lid_place_yaw"]
                                                        else (lambda c: lid_spot_pose(c, spot))), T=1.2,
                                       **_kw_if_accepted(PinchCarry, lower_to_contact=True,
                                                         **{**T["lid_grip"], **T["lid_place_kw"],
                                                            **({"free_yaw": False} if T["lid_place_yaw"] else {})})), lane="R",
             after=("R_lid_over" if T["lid_via_spot"] else ("R_lid_arm" if T["lid_arm_reset"] else "R_lid_away")),
             on_fail=Skip()),
        # hold the set-down lid still before letting go: the rubric's E7 needs the lid still for 0.5 s, and C4 counts
        # every [E6, E7] frame without the three tips; the lid slid 1-2 cm/s for ~0.5 s after the release (without
        # it: tips-only 72 %, E7 0.9 s after the hand left)
        Step("R_lid_settle", PinchHold("R", LID, tripod, grip_mode="depth"),
             lane="R", after="R_lid_place", until=E.held_for(E.stationary(LID, v=0.004, w=0.05), 0.25),
             timeout_s=float(T["lid_settle_s"]), on_fail=Skip()),
        Step("R_lid_release", (PinchRelease("R", LID, tripod, **_kw_if_accepted(PinchRelease, **T["lid_release_kw"])) if PinchRelease
                               else Release("R", LID, tripod)), lane="R", after="R_lid_settle",
             on_fail=Skip()),
        # right hand steadies the target while the left pours. ARM ONLY (the left hand holds the open bottle; a
        # trunk-assisted reach swung Spine1 13 -> -4.5 -> +37 deg and dropped it) at the azimuth the arm reaches
        # alone (plan-time IK from the E7 snapshot: az -40 5.9 mm, -20 8.3, 0 23 mm); Reach departs upward first when
        # it starts beside the cup (otherwise the fingers dragged over the rim from the lid spot and toppled it)
        Step("R_reach_dst", Reach("R", goal=lambda c: wrap_dst.wrist_for(c.scene.obj(DST), region=(T["dst_h"], T["dst_az"]),
                                                                       standoff=float(T["dst_standoff"])), shape=wrap_dst,
                                  size=2 * dst.radius_at(T["dst_h"]), trunk=False,
                                  **_kw_if_accepted(Reach, obj=DST, **T["dst_reach_kw"])), lane="R", after="R_lid_release",
             on_fail=Retry("R_reach_dst", max=1)),
        # steady_guard: while the right hand holds the cup on the table the left side's skills (the pour) may not lean
        # the trunk (the pour's lean pressed the chest into the right upper arm at 251 N / 13 mm and dragged
        # the cup 31 mm)
        Step("R_steady", Stabilise("R", DST, wrap_dst, **_kw_if_accepted(Stabilise, **T["dst_steady_kw"])), lane="R", after="R_reach_dst",
             # with a release_flag (e.g. "poured") Stabilise lets go by itself and ends DONE once the hand is free, so
             # the plan's `until` must not end it first
             overlap_s=0.2, until=_steady_until(None if (T["dst_steady_kw"] or {}).get("release_flag") else (lambda c: c.blackboard.get("poured", False)),
                                                T["steady_stall_s"]),
             guard_trunk=bool(T["steady_guard"]),
             # cup_fail_skip: a failed steady grip (cup toppled during the seek) skips the pour and
             # the chain goes on to the set-down and the re-screw instead of ending the episode
             on_fail=Skip() if T["cup_fail_skip"] else Abort()),
        Step("R_release_dst", Release("R", DST, wrap_dst, **_kw_if_accepted(Release, **T["dst_release_kw"])), lane="R",
             after="R_steady", on_fail=Skip()),
        Step("L_pour", Pour("L", SRC, DST, fill=FILL, **_kw_if_accepted(Pour, **T["pour_kw"])), lane="L", after="L_present",
             skip_if=((lambda c: c.blackboard.get("steps", {}).get("R_steady") == "skipped"
                       or float(c.scene.obj(DST).tilt_deg) > 30.0
                       or (T["steady_stall_s"] is not None and c.blackboard.get("steps", {}).get("R_steady") == "done"))
                      if T["cup_fail_skip"] else None),
             # the cue: Stabilise's flag (the rubric's cyl on the cup, cup upright and still); grasp_cyl counted 2 fingers.
             # Fallback (plan.pour_fallback_s): after that long of steadying without the flag, pour anyway if the cup stands
             # upright and still (people pour into a cup they hold loosely): on perturbed starts the steady grip missed
             # the thumb or the palm and the flag never came, so the pour never started (r3i_pert1 / 4)
             when=(E.any_of(E.held_for(lambda c: bool(c.blackboard.get(f"stabilised_{DST}")), 0.2),
                            E.all_of(E.held_for(step_is("R_steady", "active"), float(T["pour_fallback_s"])),
                                     lambda c: float(c.scene.obj(DST).tilt_deg) < 3.0,
                                     E.held_for(E.stationary(DST, v=0.01, w=0.1), 0.5)))
                   if T["pour_fallback_s"] else E.held_for(lambda c: bool(c.blackboard.get(f"stabilised_{DST}")), 0.2))),
        # a set-down that times out is skipped, not an abort: the hold on the table and the re-screw
        # go on from wherever the bottle stands (an abort ended a run at 60 s on a Place timeout)
        Step("L_place", Place("L", SRC, spot_xy=ctx.blackboard["work_spot_xy"], **_kw_if_accepted(Place, **T["place_kw"])), lane="L", after="L_pour",
             on_fail=Skip()),
        # re-cap with the bottle on the table, held by the left hand (the task text and the rubric's reading 5.6;
        # 2026-11-14): pinch the lid on the table, carry it over the neck, seat it (catch the thread),
        # screw (TwistStrokes(-1) ends itself at the seat), release, home
        # rescrew_tail False: the tail is left out (a failing tail can
        # knock the cup or the bottle after the pour: X7 and X10 are judged at the episode's end); the right hand goes
        # home after the cup release and the left keeps holding the bottle on the table (C1 runs to E14 / the end)
        *((Step("R_reach_lid2", Reach("R", goal=lambda c: tripod.wrist_for(c.scene.obj(LID), region=(TRIPOD_H, None)), shape=tripod,
                                   size=2 * lid.radius_at(0.008), **_kw_if_accepted(Reach, **{"obj": LID, "other_arm_clear": 0.005, "stiff_arrive": 1.0,
                                                                                            **T["lid2_reach_kw"]})), lane="R", after="R_release_dst",
             when=E.all_of(lambda c: c.blackboard.get("steps", {}).get("L_place") in ("done", "skipped"),
                           E.held_for(E.stationary(SRC, v=HELD_STILL_V, w=HELD_STILL_W), 0.3)),
             on_fail=Retry("R_reach_lid2", max=2)),
           # lid2_pinch_until_s: end the re-pinch once a tripod (the rubric's predicate) has held that long instead of
           # waiting out the force trim (once: tripod at 58.37 s, the pinch step ended "degraded" 3.3 s later; the
           # re-screw then ran out of episode ~45 deg before the seat)
           Step("R_pinch_lid2", TripodPinch("R", LID, tripod, **_kw_if_accepted(TripodPinch, **(T["lid2_pinch_kw"] or PINCH_KW))), lane="R", after="R_reach_lid2",
             until=(E.held_for(E.grasp_tripod("R", LID), float(T["lid2_pinch_until_s"])) if T["lid2_pinch_until_s"] else None),
             on_fail=Retry("R_reach_lid2", max=2)),
        ) if T["rescrew_tail"] else (Step("R_home", Home("R"), lane="R", after="R_release_dst", overlap_s=0.2),)),
        # rescrew_tail "pinch": the re-pinch only (E13), then the pinch is held on the table to the end: the carry / seat /
        # screw with the "round2" arguments knocked the bottle out of the left hand and the cup off the table
        *((Step("R_lid_hold2", PinchHold("R", LID, tripod, grip_mode="depth"), lane="R", after="R_pinch_lid2"),)
          if T["rescrew_tail"] == "pinch" else ()),
        *((
           # lift the pinched cap straight up, above the bottle's top, before the carry to the neck (the direct carry
           # from the table lost the cap; a cap carried past the neck at seat height also fired the earlier E14)
           Step("R_lid_up", PinchCarry("R", LID, goal=lid_up_goal, T=float(T["lid_up"]["T"]),
                                       **_kw_if_accepted(PinchCarry, **(T["lid2_carry_kw"] or PINCH_GRIP))),
                lane="R", after="R_pinch_lid2", on_fail=Retry("R_reach_lid2", max=2)),
           Step("R_lid_carry", PinchCarry("R", LID, goal=(lid_seat_goal if T["seat_goal"] == "window" else lid_over_neck_live),
                                       **_kw_if_accepted(PinchCarry, **{**(T["lid2_carry_kw"] or PINCH_GRIP), **T["lid2_seatcarry_kw"]})),
             lane="R", after="R_lid_up", on_fail=Retry("R_reach_lid2", max=2)),
           Step("R_seat", ThreadSeat("R", LID, SRC, lid_axis, tripod, **_kw_if_accepted(ThreadSeat, **T["seat_kw"])), lane="R", after="R_lid_carry",
             on_fail=Retry("R_reach_lid2", max=2)),
           Step("R_screw", TwistStrokes("R", LID, lid_axis, tripod, direction=-1,
                                     **_kw_if_accepted(TwistStrokes, **{"n_strokes": N_STROKES, "mate": SRC, "trunk": TWIST_TRUNK, **T["screw_kw"]})),
             # TwistStrokes(-1) ends itself at its own seat criterion (seat_tol_deg); screw_until_seated_s ends it as
             # soon as the cap is seated by the rubric's E14 tolerance (events.cap_seated) for that long:
             # without it E14 came at 114.6 s and the strokes went on to the episode's end (or 10.7 s after E14)
             lane="R", after="R_seat",
             until=(E.held_for(E.cap_seated(), float(T["screw_until_seated_s"])) if T["screw_until_seated_s"] else None)),
           Step("R_release", (PinchRelease("R", LID, tripod, **_kw_if_accepted(PinchRelease, **T["lid2_release_kw"])) if PinchRelease
                           else Release("R", LID, tripod)), lane="R", after="R_screw"),
        ) if T["rescrew_tail"] not in (False, "pinch") else ()),
        # HoldOnSupport keeps the set-down bottle still on the table against the re-screw (plan.hold_on_support)
        # (without the tail it holds to the end: without it the unclaimed arm let the placed bottle rise off
        # the table and E11 never fired)
        *((Step("L_hold_table", HoldOnSupport("L", SRC, **T["hold_table_kw"]), lane="L", after="L_place",
                until=step_is(T["l_hold_until_step"], "done") if T["rescrew_tail"] not in (False, "pinch") else None),) if T["hold_on_support"] else ()),
        Step("L_release", Release("L", SRC, wrap_src), lane="L",
             after="L_hold_table" if T["hold_on_support"] else "L_place", when=step_is("L_hold", "done")),
        *((Step("R_home", Home("R", **((T["end_seq"] or {}).get("r_home_kw") or {})), lane="R", after="R_release", overlap_s=0.2,
                **({"when": E.all_of(step_is("L_home", "done"), step_is("trunk_home", "done"))}
                   if (T["end_seq"] or {}).get("order") == "L_first" else {})),)
          if T["rescrew_tail"] not in (False, "pinch") else ()),
        Step("L_home", Home("L"), lane="L", after="L_release", overlap_s=0.2),
        *((Step("trunk_home", TrunkTo(**T["end_seq"]["trunk_home"]), lane="T_home", after="L_release"),)
          if (T["end_seq"] or {}).get("trunk_home") else ()),
    )
