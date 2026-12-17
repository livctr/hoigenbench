"""Handle family: grasps of handles and operable fixture parts, and their actuation.

    FAMILY, GRASP_TYPES, VERSION, TUNE, TUNED_ON
    applicable(obj, intent) -> float
    grasp_steps(obj, name, side, ctx, tune) -> api.GraspSteps        (+ gs.actuate / gs.meta["actuate"])
    actuate(name, side, q_target, *, after, tune) -> [Step]           the fixture protocol's motion step

Grasps (Feix numbers, hoigenbench.grasping.TAXONOMY):
* 15 Fixed Hook on a BAR (a drawer / cabinet bar pull, a lever's grip, a stick handle seen as a bar): the four long
  fingers curled round the bar, the thumb not opposing. Geometry from the subject's own hand, not per object: the hook
  posture (MCP / PIP flexion, DIP by the curl tendon's free split) is put on the private kinematic model (ctx.kin), the
  bar's centre is solved in the hand frame as the point at bar radius + phalanx radius from both the proximal and the
  middle phalanx of the middle finger (the bar sits in the crook of the PIP), and the hand pose follows from the bar's
  measured pose: the middle phalanges run parallel to the mount's face, inside the clearance behind the bar (a bar
  pull's 23 mm: the middle phalanx is ~17-19 mm thick). The final approach is along the middle phalanges' own axis (the
  curled finger column threads into the clearance), the side of the bar the palm takes (above / below, left / right)
  and the station along the bar are chosen on the private model (reachable, the forearm and wrist nearest mid-range).
* Actuation (intent "actuate"): the held handle is moved along its joint's own path (a slide: straight; a hinge: an arc
  about the pivot, as overlapping sub-segments re-timed as ONE minimum-jerk movement) by the shared arm driver in
  object mode (skills.reach.ArmDriver: the handle frame is the "object"; its measured pose error is integrated, as for
  a carried object), at people's drawer-opening speed (jain2010: mean 0.14 m/s); DONE on the joint displacement the
  policy sees (obs extra <name>_q). The grip is held by HandleHold (a contact posture plus a squeeze at a fixed effort).

The same hook presses a door lever down from above (the lever's grip is a bar on a hinge). Not done yet (applicable()
returns 0 for them until they are): the knob grasps (12 Precision Disk / 16 Lateral on the fin), the mug handle (fingers
through the ring), the lever's wrap (3), stick handles of free vessels. Rigs write to results/grasp/handle/.
The knob's lateral (key) pinch on its fin, opt-in TUNE knob="lateral" (plan_knob_lateral / KnobLateral*):
grasps reliably, but the turn loses the fin (rig fresh held-out 101-110: full protocol 2/10), so applicable(knob) stays 0.

Everything reads info / obs only (the constants the fixture publishes, the handle's pose, obs extra, contacts) and the
private kinematic model built from the scene XML copy; nothing from the simulator.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.grasp import api
from hoigenbench.skills import motion as M
from hoigenbench.skills.context import GRIPS, Skill, SkillContext, Status
from hoigenbench.skills.executor import Step
from hoigenbench.skills.hand import HandShape
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.transport import Carry
from hoigenbench.skills.reach import (ArmDriver, Reach, angle_deg, blend, commanded, ex, grasp_links, hand_actuators,
                                      hand_link, keep_outs, link_pose, obj_pose, rv, write)

FAMILY = "handle"
GRASP_TYPES = [15, 2]                     # 15 fixed hook (grasp="hook"); 2 small-diameter wrap (the bar wrap, default)
VERSION = "2.8"                           # v2: the bar wrap is the default on drawers, cabinet doors and levers;
                                          # 2.1: the reach tracking set on the family's reaches, scoped to the grasp (reach_kw)
                                          # 2.2 (2026-11-15): actuate_fresh_capture on by default for
                                          # the drawer class only (actuate_fresh_capture_fixtures); doors / levers as 2.1
                                          # 2.3 (2026-11-16): bw_lever_stations="auto" = (0.012, 0.024)
                                          # on door levers (fixture class "lever", joint variant not "faucet") when
                                          # actuate_rot_frac is set (bw_lever_stations_when)
                                          # 2.4: bar_frame takes the mount's front normal when the
                                          # fixture publishes no out_local and the local -y default points into the face
                                          # 2.6: custom fixtures adapted (window sash / cam lock, toilet flush
                                          # lever, twin faucet; CUSTOM_FIXTURES): ordinary fixtures unchanged
                                          # 2.7: edge grips on two hinged panels without handle geometry
                                          # (microwave door ajar, raised toilet lid), adapted like 2.6's lid tab
                                          # 2.8: a handle-family-schema fixture published under kind
                                          # "sliding_door" (the patio slider) is read as fixture class
                                          # "sliding_door" (bar wrap, slide actuate); ordinary fixtures unchanged
TUNED_ON = ["drawer_pull_bar", "door_lever"]   # drawer rig seeds 0-8; lever: held-out 101-110 were used to diagnose
                                               # (fresh 111-120 reported apart); the cabinet door has no catalog entry

# 2.5 (2026-11-16): lever_grasp="auto" (default) = handle_tip.FAUCET_TIP_RECIPE on faucet levers
# (fixture class "lever", joint variant "faucet"; the default bar wrap was 51-90 mm short in 3 tasks), the bar wrap
# on every other lever; "wrap" restores 2.4 everywhere, "tip" forces the tip grasp with the caller's own lt_* keys.
TUNE = dict(
    grasp="auto",              # "hook" | "wrap" (the bar wrap) | "wrap_w" (power-based wrap, fails) | "auto" (grasp_by_fixture)
    # v2 (2026-11-14): the wrap beat the hook on the same held-out seeds (the rig): drawer 121-140 20/20 vs 11/20,
    # 101-120 18/20 vs 12/20; lever 111-120 10/10 (grip/need 2.0) vs 7/10 (4.7, thumb 65 N); door 5/10 vs 0/10
    grasp_by_fixture={"drawer": "wrap", "cabinet_door": "wrap", "lever": "wrap", "sliding_door": "wrap"},
    # ---- the bar wrap (plan_barwrap / BarWrapGrasp / BarWrapRelease); every number chosen unless cited ----
    bw_mcp_deg=0.0,            # closed posture MCP: 0 = palm parallel to the proximal phalanges (palm normal = threading)
    bw_pip_deg=90.0,           # closed posture PIP (the bar in the PIP crook)
    bw_other_bar_tol=0.0015,   # m: ring / little / proximal phalanges / palm may touch the bar this deep (they rest on it)
    bw_seat_bar_tol=0.002,     # m: during the seat (wrist rolled onto the grip pose) the threading digits may touch the bar this deep
    bw_seat_us=(0.35, 0.7, 1.0),   # the seat's checked fractions
    bw_clear_slope=0.0,        # m of extra clearance required per m back along the descent (0 = plain max-min; v2 test 0.05)
    # palm side = the more comfortable arm (at the grasp + along the joint's path) among the sides whose planned
    # approach clears by >= bw_side_min_clear_mm; "clearance" = the v2 rule (the larger clearance wins). Chosen.
    bw_side_rule="posture", bw_side_min_clear_mm=0.0, bw_arc_q=None, bw_arc_fracs=(0.5, 1.0),
    bw_bounds={"dc_index": (0.0, 50.0), "dc_middle": (0.0, 50.0), "dc_ring": (0.0, 60.0), "dm": (-10.0, 20.0),
               "beta": (-30.0, 30.0), "delta": (-0.004, 0.008), "psi": (-20.0, 20.0), "gam": (-20.0, 20.0),
               "eps": (-0.008, 0.008)},   # deg / m: preshape openings, MCP change, pitch, offset, yaw, tilt, depth
    bw_de_iter=30, bw_de_pop=10, bw_de_seed=0,
    bw_ik_err_ok=0.010,        # m: a palm side whose grip pose the IK reaches within this is a candidate
    bw_thumb_dir=(0.0, 45.0),  # deg round the bar of the thumb pulp: 0 = the bar's side toward the user, 90 = under it
    bw_thumb_samples=6000,
    bw_effort_thumb=0.15,      # the thumb closes at the validated wrap value (hand.WRAP_EFFORTS thumb 0.15): at 0.06 its
                               # CMC opposition stopped 15-20 deg short of the plan (passive stiffness)
    wrap_thumb_hold_min=0.10,  # WrapHandleHold's thumb effort floor (bar wrap: the thumb is the only digit in front of the bar)
    bw_b0=0.035,               # m: the reach ends this far back along the planned descent; BarWrapGrasp descends it
    bw_reach_standoff=0.04, bw_seek_mm_s=25.0, bw_seek_extra=0.0, bw_seek_timeout_s=3.0, bw_close_T=0.6,
    bw_retries=2, bw_shift=0.002, bw_seat_T=0.45,
    bw_touch_N=2.0, bw_touch_frac=0.6, bw_moved_m=0.003, bw_moved_deg=2.0,   # the descent ends on touch (not the thumb) / a moved fixture
    bw_preload_frac=0.8, bw_preload_s=1.2, bw_preload_k=0.02,   # squeeze to 0.8 x the hold's goal before pulling (chosen)
    # ---- the knob tripod (plan_knob / KnobGrasp / KnobHold / KnobRelease; opt-in knob="tripod"); chosen unless cited ----
    knob="off",
    kn_h_frac=0.5, kn_spread_deg=30.0, kn_gap=0.0015, kn_phis=(-135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0, 180.0),
    kn_pitches=(35.0, 60.0), kn_turn_check=1.5708, kn_open=0.010, kn_squeeze_m=0.003, kn_effort=0.10,
    kn_effort_thumb=0.15, kn_effort_thumb_min=0.10, kn_b0=0.04, kn_seek_mm_s=25.0, kn_close_T=0.5, kn_close_squeeze=0.5,
    kn_hold_squeeze=0.4, kn_mu=0.8, kn_T_per_rad=1.0,
    # ---- the knob's lateral (key) pinch on its fin (plan_knob_lateral / KnobLateral*); chosen unless cited
    kl_sigs=(1, -1), kl_alphas=(-40.0, -20.0, 0.0, 20.0, 40.0), kl_betas=(-20.0, 0.0, 20.0), kl_rot_bound_deg=20.0,
    kl_nfev=500, kl_ik_top=10, kl_arc_q=None, kl_arc_step_deg=10.0, kl_clear_m=0.002,
    kl_fist_mcp_deg=70.0, kl_fist_curl=0.75, kl_index_mcp_deg=45.0, kl_index_curl=0.6,   # the solve's start / the fist
    kl_thumb_open_m=0.014,     # m: the preshape's thumb pad off the fin's face (the fin enters between it and the index)
    kl_squeeze_m=0.02,         # m: the squeezed thumb target inside the face (a = 2; deep: the effort caps the force; at
                               # 4-8 mm the thumb stopped at the surface with 0.1 N)
    kl_b0=0.04, kl_seek_mm_s=25.0, kl_touch_N=1.5,
    kl_press_m=0.004,          # m: the descent's extra depth past the plan / past the first touch (a light axial press)
    kl_side_gap=0.003,         # m: the approach keeps the index's side this far off its face; the seat closes it
    kl_seat_mm_s=10.0, kl_seat_N=0.5, kl_seat_extra=0.012,   # the seat moves until the index side touches (<= gap + 12 mm)
    kl_close_T=0.5, kl_close_squeeze=1.0, kl_hold_squeeze=1.0,
    kl_effort_thumb=0.3, kl_effort_thumb_min=0.10, kl_effort_thumb_max=0.40, kl_effort_index=0.08, kl_effort_fist=0.06,
    kl_grip_floor_N=3.0, kl_T_per_rad=1.0,
    kl_lever_min_m=0.010,      # m: the index contact (and the thumb opposite it) at least this far along the fin from the axis
    kl_lose_s=0.8,             # s: the hold's loss window (the fin crosses the pinch's play when the turn reverses)
    kl_lost_any=True,          # lost = no digit on the fin (not: the thumb or the index side off it)
    # the knob turned by the joint servo (closed loop on the measured angle; its handle radius is 0.03 m for a knob, so
    # 0.003 m of lead = 0.1 rad): None = the open-loop path + corrections (overshot to 97-110 deg and oscillated)
    # OFF: a lead of 3-8 mm (0.1-0.27 rad) never took up the pinch's play, the knob stayed at 3 deg on 8/8; a lead of
    # 12-20 mm opened 5/8 but closed none. Opt-in, e.g. {"servo_lead_m": 0.012, "servo_lead_max_m": 0.02, ...}
    kl_servo=None,
    kl_tol_deg=5.0,            # deg: the knob turn's arrival tolerance (3 deg + corrections overshot to 97 deg)
    bw_actuate_unload=False,   # unload_push at a joint stop / at the release start: OFF (removing the commanded-
    bw_release_unload=False,   # minus-measured offset reversed the force, the fingers behind the bar pulled it 8-25 mm open)
    bw_actuate_reanchor=False, actuate_reanchor_mm=6.0, actuate_reanchor_deg=4.0,   # Actuate._reanchor (door arc; chosen)
    bw_release_unseat=False, bw_unseat_T=0.4,
    bw_drag_retries=2, bw_drag_tol_m=0.003, bw_drag_tol_deg=2.0,   # release drag guard (fixture moved during the withdrawal)   # unseat to the planned descent end before backing out: OFF (30-37 mm
                                                # wrist moves with the index on the bar dragged it 37-40 mm)
    # the wrap (power's plan_wrap shape, read-only): candidate palm azimuths round the bar (deg) x both axis senses x
    # stations along it; the approach starts wrap_standoff back along the shape's approach direction
    wrap_azs=(-150.0, -120.0, -90.0, -60.0, 0.0, 90.0, 180.0), wrap_stations=(-0.015, 0.0, 0.015),
    wrap_clear_tol=-0.002, wrap_standoff=0.03, wrap_seek_mm_s=20.0, wrap_seek_extra=0.02, wrap_thumb_open_deg=20.0,
    wrap_hold_squeeze=0.3, wrap_back=0.05,
    # grip scaled to need: total hand normal force -> grip_margin x the mechanism's force at the grip (chosen margin)
    grip_margin=2.0, grip_floor_N=3.0, grip_k=0.004, wrap_effort0=0.06, wrap_effort_min=0.05, wrap_effort_max=0.30,
    # hook posture (deg): MCP flexed, the PIP at a right angle so the middle phalanges hang behind the bar; the DIP
    # follows the curl tendon's free split (2/3 PIP). Feix's fixed hook: fingers flexed at every joint (chosen values)
    hook_mcp_deg=25.0, hook_pip_deg=90.0,
    bar_line="middle",         # "middle": the middle finger's crook / joint axis is the bar line (index and middle hook
                               # behind the bar, ring / little rest on its near side); "fit": a line through every
                               # finger's crook (all four over the bar: their columns then land on it, dev6)
    crook="pip",               # "pip": the bar in the crook of the PIP (proximal phalanges on it, middle phalanges
                               # behind it, the distal curled under); "dip": the fingertips hooked behind the bar
    thumb="oppose",            # "dorsal": the thumb on the back of the index finger (a fixed hook, Feix 15);
                               # "oppose": its pulp on the bar's near side (fit_thumb; it met the bar during the
                               # descent at 24-40 N in dev runs t1 / t2); else "relaxed"
    thumb_fit_max=0.012, thumb_pre_gap=0.030, thumb_oppose_gap=0.015,
    thumb_role="oppose",       # "guide": the thumb solved 4 mm off the bar's near side; during the seek the wrist is moved
                               # toward the user while it presses > thumb_guide_N (it locates the hand on the bar, lightly);
                               # "clear": solved 30 mm off and kept there (the columns then landed on the bar: r2dev);
                               # "oppose": the v1 thumb (15 mm off in the approach, closing onto the bar: 20-40 N)
    thumb_guide_gap=0.004, thumb_guide_N=2.0, thumb_guide_k=0.002, thumb_guide_max=0.015,
    homing_no_face=False,      # (r2k: no clear gain; v1 approach kept)
    min_long=2, block_N=3.0, seek_extra=0.004, seek_timeout_s=3.0, face_N=1.0, thumb_stop_N=1e9,
    hook_fingers_behind=("index", "middle"),
    seek_retries=0, seek_shift=0.003,   # felt corrections of the seek (column on the bar / on the face)
    thumb_dir_up=0.5,          # the thumb pulp's target direction from the bar: near side + this x the palm's side
    pre_pip_deg=65.0,          # preshape during the reach: the middle phalanges pointing down past the bar's far
                               # side (the closure then swings them onto it and curls the distal under)
    squeeze_pip_deg=20.0,      # the closure's target past contact (the effort sets the force)
    gap_bar=0.0015,            # m, planned clearance between the bar and the phalanges at the hook pose
    stations=(-0.024, -0.012, 0.0, 0.012, 0.024),   # m along the bar from its middle (candidate hand positions)
    w_clear=0.3, clear_tol=-0.0015,  # cost per mm of hand-fixture penetration deeper than 1.5 mm at the approach start
    clear_tol_end=-0.004,      # ... and deeper than 4 mm with the preshape at the hook pose (the closure's start)
    w_palm_up=2.0,
    reach_up=0.020,            # m: the reach ends this far back along the threading direction; HookGrasp seeks in
    reach_standoff=0.035, reach_lead=0.02, reach_arrive_m=0.008,
    seek_mm_s=15.0, seek_max=0.040,
    close_T=0.5,
    effort_close=0.08, effort_hold=0.06, effort_thumb=0.05,
    close_squeeze=0.3,         # the closure's end: the contact posture + 0.3 of the squeeze (PIP +6 deg)
    hold_squeeze=0.3, thumb_hold_open_deg=5.0,
    release_back=0.065,        # m the wrist backs out along the middle phalanges (the column ~45 mm + margin)
    release_mode="backout",   # "backout": the v1 release (12/20 held-out clean); "gated": HandleRelease (contact-gated:
                               # no joint motion during the release on 9/11, but it completes 2/20 and Home dragged: v2rel)
    release_free_N=0.3, release_open_N=1.0, release_a=1.0, release_a_wide=0.85, release_a_lift=0.2,   # the lift starts once the hand presses the handle < 1 N in total
    actuate_v=0.14,            # m/s mean handle speed (jain2010: drawers opened at 0.14 +- 0.068 m/s)
    actuate_min_T=0.7, actuate_segs=8,
    actuate_hinge_T_per_rad=2.92,   # s/rad: doors opened at a mean 19.6 deg/s (SD 8.2) (jain2010 Sec. IV-B)
    actuate_hinge_T_per_rad_v1=1.6,
    tol_slide=0.006, tol_hinge_deg=3.0, dwell_s=1.0,
    stiff_arm=1.0,
    # ---- the joint servo in Actuate (closed loop on obs extra <name>_q; see Actuate._servo_*) and the
    # hold's effort carried over from the preload. Per fixture class ("auto"): the cabinet door only; the drawer and the
    # lever keep v2's validated open-loop path (bit-identical). Every number chosen.
    actuate_servo="auto", actuate_servo_fixtures=("cabinet_door",),
    servo_lead_m=0.03,         # m at the handle: the running lead of the command over the measured handle (at 12 mm:
                               # the grip slack of 13-17 mm + the seat's 7 mm press ate it, the door crept and timed out)
    servo_lead_max_m=0.06,     # m: the most the command may lead (a catch that does not let go: the pull stops growing)
    servo_ramp_mps=0.05,       # m/s: how fast the lead (the pull) builds up while the handle is held (the catch)
    servo_relax_s=0.3,         # s: the lead's return to servo_lead_m once the handle moves
    servo_breakaway_m=0.01,    # m at the handle: moved this far from the start = broken away (no more ramping)
    servo_brake_m=0.0,         # m: a handle running ahead of the profile is trailed by this much (held back); 0 = off
                               # (at 0.01: the close followed the profile (1.4 s) but the hand then ended where the
                               # release dragged on 2 / 8 tuning seeds, and a catch that let go early lost the grip: off)
    servo_move_mps=0.01,       # m/s at the handle: "moving"
    servo_ki=2.0,              # 1/s: the end bias' integral of the remaining joint error
    servo_extra_s=3.0,         # s after the profile's nominal end before FAILED
    servo_unload=0.0,          # fraction of the arm's push / pull along the joint direction removed at a fresh start (off)
    servo_vmax_mps=0.35,       # m/s at the handle: the command's speed limit (~2 x the min-jerk peak of a 30 deg opening
                               # at Jain's door speed; a door the catch released and that runs faster is held back)
    hold_eff_carry="auto", hold_eff_carry_fixtures=("cabinet_door",),   # WrapHandleHold starts at the preload's effort
    # BarWrapRelease touch guard: a long finger pressing the handle >= bw_touch_guard_N for 0.1 s during the withdrawal
    # -> stop, open wider, withdraw again (at most bw_touch_guard_retries). "auto": the cabinet door only (chosen)
    bw_touch_guard="auto", bw_touch_guard_fixtures=("cabinet_door", "free"), bw_touch_guard_N=3.0, bw_touch_guard_retries=2,
    bw_touch_guard_lag_m=0.02,  # m the hand must lag its commanded withdrawal for the guard to fire (held back, not sliding)
    bw_release_away_by_fixture={"cabinet_door": 0.12, "free": 0.08},   # m the release ends away from the face (else 0.04)
    # thumb light while pulling (contact posture, effort floor): OFF (tuning 6/8 vs 8/8 without, and the dev
    # seeds it was meant for still stalled); opt-in hold_thumb_pull=True or a fixture class in the tuple
    hold_thumb_pull="auto", hold_thumb_pull_fixtures=(), hold_thumb_pull_effort=0.05,
    hold_thumb_pull_a=None,    # opt-in: the thumb's aperture while pulling (None = 1.0, the contact posture)
    # ---- free vessels by their C handle (a mug): the bar wrap round the grip (free_handle_spec); chosen unless cited
    bw_free_min_clear=0.016,   # m between the grip and the wall: the middle phalanges (13-17 mm) must fit behind it
    bw_free_lift_m=0.10,       # m: the bench's lift, for the palm side's posture check
    bw_free_acc=3.0,           # m/s2: the planned inertial load on top of g (the flat family's load rule, chosen)
    bw_free_approach_v=0.15,   # m/s: the final approach's peak speed (approach_v_max, the power family's v1.2 default)
    bw_free_target_keepout=False,  # opt-in: the vessel's body a keep-out for the reach (Reach target_keepout), the grip
                               # exempt. OFF: tuning 1-4 0/4 as without; the mug is pushed in BarWrapGrasp's descent / closure
                               # (after the reach), which the reach keep-out does not cover (seed 1 pushed 852 vs 558 mm)
    bw_free_tk_excl_m=0.015,   # m added to the grip's half-length: the exempt sphere round the grip's centre (chosen)
    bw_free_tk_kw=None,        # extra TARGET_KEEPOUT keys (margins, links)
    bw_free_reach_check=False,     # opt-in: each DE approach reach-checked (grip end + start); retried with the pose
    bw_free_reach_scales=(1.0, 0.5, 0.25, 0.0),   # bounds shrunk by these scales until one is reachable (chosen)
    bw_free_tune={"bw_curl_fingers": ("ring", "little"),
                  "bw_free_stations": tuple(round(-0.02 + 0.002 * i, 3) for i in range(22))},   # overrides for free objects only: a mug's loop takes two
                               # fingers (inner height ~44 mm, catalog estimate), the ring / little fold into the palm
    # ---- opt-ins
    faucet_out="up",           # a grip pointing along its own out (faucet lever): "up" (face = below; hook from the side) or
                               # "side" (horizontal out: the palm under / over the grip; + for R, - for L), "side+" / "side-"
    actuate_rot_frac=None,     # opt-in: a hinge's Actuate turns the hand by this fraction of the handle's rotation (None = 1)
    actuate_fresh_capture="auto",  # every Actuate and the bench's hold on the handle anchor the hand-handle
                                   # relation afresh (ArmDriver.capture otherwise keeps the open's anchor; FreshCarry).
                                   # "auto" (2.2) = on for the fixture classes below only; True / False
                                   # force it. Held-out 101-120 R+L: drawer 38/40 both, peak grip about halved
                                   # (close 43 -> 23 N); cabinet door full protocol 35/40 -> 25/40 with it (kept off)
    actuate_fresh_capture_fixtures=("drawer",),
    bw_lever_stations="auto",  # the bar wrap's candidate stations on a lever fixture (m from the bar's middle,
                               # + toward the free end). None / () = `stations`. The left hand chose -0.024 (the root:
                               # thumb 15-17 mm from the pivot, the push through the hub). "auto" (2026-11-16,
                               # VERSION 2.3) = bw_lever_stations_auto on door levers (fixture "lever",
                               # joint variant not "faucet"); faucet levers, drawers, cabinet doors, knobs, free vessels
                               # keep `stations`. Held-out 101-120 (rot_frac 0.5 + fresh capture): L 0/20 -> 16/20.
                               # bw_lever_stations_when "rot_frac" (default): "auto" acts only when actuate_rot_frac is set:
                               # at the 2.2 default (rot_frac None) the root station holds L 20/20 and the outer one gave
                               # L 17/20 (paired 39 -> 36/40, 3 L hook misses, little finger
                               # first); "always" = every door lever
    bw_lever_stations_auto=(0.012, 0.024),
    bw_lever_stations_when="rot_frac",
    actuate_corr_clip=False,   # opt-in: Actuate's corrections stop at the joint's range (one correction at most)
    # extra Reach(...) keywords for the family's reaches: "R2s_g" (2.1 default) = the reach tracking set R2S_REACH_KW with every
    # option scoped to the grasp (restored when Actuate captures the handle); "R2s" = its own scoping (homing_aw only);
    # None = v2. Held-out 101-110 / 101-120, MuJoCo 4.0.1: drawer + door lever 36/40 -> 39/40, cabinet door full
    # protocol 12/20 -> 18/20 (R2s: 36/40 and 11/20: ik_cont / cont_trunk persisting into Actuate cost the door's arc)
    reach_kw="R2s_g",
    lever_grasp="auto",        # 2.5: "auto" = FAUCET_TIP_RECIPE on faucet levers, "wrap" elsewhere; opt-in: "tip" = the lever-tip lateral pinch (catalog Feix 16; handle_tip.py, lt_* keys)
)

# The recommended per-family tracking set (each family opts in with held-out confirmation): homing_aw scoped to the
# grasp (restored when Actuate / Carry captures the handle), IK + trunk continuity on
R2S_REACH_KW = {"feasible": "project", "track": {"homing_aw": True, "ik_cont": 0.003, "cont_trunk": True, "cont_trunk_gain": 10},
                "track_scope": {"homing_aw": "grasp"}}
# The same options all scoped to the grasp (restored when Actuate captures the handle: the arc runs on v2's driver;
# with ik_cont / cont_trunk persisting into Actuate the cabinet door opened 13 / 20 vs 17 / 20)
R2S_GRASP_REACH_KW = dict(R2S_REACH_KW, track_scope="grasp")


# ---- the handle as the policy knows it ------------------------------------------------------------------------------------
SLIDING_KINDS = ("sliding_door",)   # 2.8: handle-family-schema constants whose kind was overwritten by the builder


def fixture_const(ctx, name: str) -> dict | None:
    c = ((ctx.info.get("constants") or {}).get("objects") or {}).get(name) or {}
    if c.get("kind") == "fixture":
        return c
    if CUSTOM_FIXTURES and c.get("kind") in SLIDING_KINDS and c.get("handle") and c.get("joint") and c.get("handle_pose0"):
        # 2.8: the a6kit builder builds handle-family-schema constants (fixture_part) and then sets kind "sliding_door"
        # (patio_slider.py), so the family declined the patio bar ("no C-handle grip"). The schema is the family's own;
        # only the kind is restored (the fixture class stays "sliding_door"). q_open: the builder's open_success_m.
        out = dict(c, kind="fixture", fixture=str(c.get("fixture") or c["kind"]))
        if "q_open" not in out and c.get("open_success_m") is not None:
            out["q_open"] = float(c["open_success_m"])
        return out
    sp = _adapt_spec(ctx, name)                         # a custom fixture (window / toilet lever / twin faucet)
    return _adapted_const(ctx, name, sp) if sp is not None else None


def joint_q(ctx, name: str) -> float:
    """The joint displacement the policy sees: obs extra <name>_q, else from the handle's measured pose (an adapted
    custom fixture: its joint's entry of obs mj_qpos)."""
    sp = _adapt_spec(ctx, name)
    if sp is not None:
        return float(np.asarray(ctx.obs["mj_qpos"], float)[sp["j"]["qadr"]])
    ex_ = ctx.obs.get("extra") or {}
    k = f"{name}_q"
    if k in ex_:
        return float(np.asarray(ex_[k]).ravel()[0])
    from hoigenbench.sim.objects.fixtures import joint_q_from_pose
    return joint_q_from_pose(fixture_const(ctx, name), ctx.scene.obj(name).pos)


# ---- custom fixtures (builders that publish their own schema) --------------------------------------------------------------
# The window (sash + cam lock), the toilet's flush lever and the twin-handle faucet (a12_window, a9_toilet, a23_basin)
# publish their own constants (kind "fixture_part" / "faucet_handle" under a parent of kind a12_window / a9_toilet /
# mixing_faucet), so fixture_const was None and the family declined ("no C-handle grip"). The adapter builds the
# fixture schema the family plans with from the POLICY-VISIBLE scene model: the handle's collision geom and its body's
# joint in the private MjModel (kin.m: geom pos / quat / size in the body frame, joint type / axis / anchor / range),
# the measured body pose (scene model), the joint's displacement from obs mj_qpos, and the parent constants only for
# the mount face. Frames: handle_pose0 is the BODY frame at q = 0 (so handle_pose_at, obj_pose and ArmDriver's object
# captures, which all use the body frame, agree); the handle frame (z along the grip from its root, origin at the
# root, as fixtures.py) is the body frame composed with adapted["body_T_handle"]; _hobj() gives it to bar_frame and
# the geometric planners. Default ON only for these names (the old path simply failed); TUNE custom_fixtures=False
# restores it. Every number below is read from the model or the builder's constants except where marked chosen.
CUSTOM_FIXTURES = True
SASH_HOOK_CLEAR_M = 0.03        # chosen: free space above a sash lift for the hooked fingers (no face above it)


def _model_geom(m, gname: str):
    """(pos, R, size, type) of a geom in its body's frame (MjModel geom_pos / geom_quat / geom_size)."""
    g = m.geom(gname)
    return np.asarray(g.pos, float).copy(), _quat_R(g.quat), np.asarray(g.size, float).copy(), int(g.type[0])


def _model_joint(m, bname: str) -> dict:
    """The body's (single) joint from the model: type, axis / anchor (body frame), range, qpos / dof address."""
    b = m.body(bname)
    ja = int(m.body_jntadr[b.id])
    jt = int(m.jnt_type[ja])                                  # 2 slide, 3 hinge (mjtJoint)
    da = int(m.jnt_dofadr[ja])
    return {"name": m.joint(ja).name, "type": {2: "slide", 3: "hinge"}[jt], "axis_b": np.asarray(m.jnt_axis[ja], float).copy(),
            "pos_b": np.asarray(m.jnt_pos[ja], float).copy(), "range": [float(v) for v in m.jnt_range[ja]],
            "qadr": int(m.jnt_qposadr[ja]), "frictionloss": float(m.dof_frictionloss[da]), "damping": float(m.dof_damping[da]),
            "stiffness": float(m.jnt_stiffness[ja]), "springref": float(m.qpos_spring[int(m.jnt_qposadr[ja])]),
            "units": "m" if jt == 2 else "rad", "mass": float(m.body_subtreemass[b.id])}


def _static_box_world(m, gname: str) -> dict | None:
    """A static parent's box geom in world (its body a child of the world with no joint)."""
    try:
        g = m.geom(gname)
        b = int(g.bodyid[0])
        if int(m.body_parentid[b]) != 0 or int(m.body_jntnum[b]) != 0:
            return None
        Rb, pb = _quat_R(m.body_quat[b]), np.asarray(m.body_pos[b], float)
        pg, Rg, sz, _ = _model_geom(m, gname)
        from hoigenbench.sim.objects.fixtures import _mat_quat
        return {"centre": [float(x) for x in pb + Rb @ pg], "half": [float(x) for x in sz[:3]],
                "quat": [float(x) for x in _mat_quat(Rb @ Rg)]}
    except Exception:                                         # noqa: BLE001
        return None


def _grip_from_geom(pg, Rg, sz, gtype, j: dict, knob=None) -> dict:
    """Handle frame in the body (p_bh, R_bh: z from the grip's root end to its free end; the root = the end nearer the
    joint's axis for a hinge, the -long-axis end for a slide), length, radius, of a capsule / box grip geom (+ an
    optional knob sphere at its free end: (pos, r) in the body frame)."""
    if gtype == 3:                                            # capsule: local z, half-length size[1], radius size[0]
        e, hl, r = Rg[:, 2], float(sz[1]), float(sz[0])
        cap = r
    else:                                                     # box: the longest half-size's axis; radius = the larger other
        k = int(np.argmax(sz[:3]))
        e, hl = Rg[:, k], float(sz[k])
        r = float(max(sz[i] for i in range(3) if i != k))
        cap = 0.0
    a, b = pg - e * hl, pg + e * hl
    if j["type"] == "hinge":
        ax, c = j["axis_b"] / max(float(np.linalg.norm(j["axis_b"])), 1e-12), j["pos_b"]
        dist = lambda p: float(np.linalg.norm((p - c) - ax * float((p - c) @ ax)))   # noqa: E731
        if dist(a) > dist(b):
            a, b = b, a
    z = (b - a) / max(float(np.linalg.norm(b - a)), 1e-12)
    L = float(np.linalg.norm(b - a)) + cap
    if knob is not None:                                      # the grip ends at the knob's far side
        kp, kr = knob
        L = max(L, float((np.asarray(kp, float) - a) @ z) + float(kr))
        r = max(r, float(kr))
    return {"p_bh": a, "z_b": z, "length": L, "radius": r}


def _frame_b(z, out) -> np.ndarray:
    """R_bh (columns x, y, z in the body frame) with z the grip axis and out_local = R_bh.T @ out."""
    x = np.asarray(out, float) - z * float(np.asarray(out, float) @ z)
    if float(np.linalg.norm(x)) < 1e-6:                       # out along the grip (a lever pointing at the user)
        x = np.array([0.0, 0.0, 1.0]) - z * float(z[2])
        if float(np.linalg.norm(x)) < 1e-6:
            x = np.array([1.0, 0.0, 0.0])
    x /= float(np.linalg.norm(x))
    return np.c_[x, np.cross(z, x), z]


def _adapt_window(ctx, name: str, sub: str, pk: str, pc: dict) -> dict | None:
    m = ctx.kin.m
    if sub == "sash":
        side = ctx.blackboard.get(f"handle_adapt_side_{name}", "R")
        j = _model_joint(m, name)
        pg, Rg, sz, gt = _model_geom(m, f"{name}_lift_{'r' if side == 'R' else 'l'}")
        g = _grip_from_geom(pg, Rg, sz, gt, j)
        Rb0 = _quat_R(m.body(name).quat)                       # the sash body is unrotated in the window frame
        out_b = np.array([0.0, 0.0, -1.0])                     # the fingers hook over the lift's top and pull it down
        rb = float(sz[1])                                      # half its depth (22 mm lift: 11 mm)
        return dict(g, cls="sash", variant="sash_lift", out_b=out_b, j=j, radius=rb, clearance=SASH_HOOK_CLEAR_M,
                    projection=SASH_HOOK_CLEAR_M + 2 * rb, q_open=float(j["range"][1]), auto_grasp="hook",
                    centre_b=pg, mount=pk, front_b=Rb0.T @ np.array([0.0, -1.0, 0.0]), box=None, pivot_radius=0.0,
                    key=f"lift_{side}")
    if sub == "lock":
        j = _model_joint(m, name)
        pg, Rg, sz, gt = _model_geom(m, f"{name}_handle")
        kn = None
        try:
            kp_, _, ks, _ = _model_geom(m, f"{name}_knob")
            kn = (kp_, float(ks[0]))
        except Exception:                                      # noqa: BLE001
            pass
        g = _grip_from_geom(pg, Rg, sz, gt, j, knob=kn)
        out_b = j["axis_b"] / float(np.linalg.norm(j["axis_b"]))   # the lever lies flat on the rail top: out = up
        return dict(g, cls="lever", variant="cam_lock", out_b=out_b, j=j, clearance=None,
                    projection=float(g["p_bh"] @ out_b) + g["radius"], q_open=float(j["range"][1]), auto_grasp="tip",
                    centre_b=(kn[0] if kn else g["p_bh"] + g["z_b"] * 0.6 * g["length"]), mount=pk,
                    front_b=None, box=None, pivot_radius=float(np.linalg.norm(g["p_bh"] - j["pos_b"])), key="lock",
                    tip_up="motion")
    return None


def _adapt_toilet(ctx, name: str, sub: str, pk: str, pc: dict) -> dict | None:
    m = ctx.kin.m
    if sub == "lid":                                           # 2.7: the raised lid by its top edge
        return _adapt_toilet_lid(ctx, name)
    if sub != "lever":
        return None
    j = _model_joint(m, name)
    pg, Rg, sz, gt = _model_geom(m, f"{name}_arm")
    g = _grip_from_geom(pg, Rg, sz, gt, j)
    v = pg - j["pos_b"]
    out_b = v - g["z_b"] * float(v @ g["z_b"]) - j["axis_b"] * 0.0
    out_b /= max(float(np.linalg.norm(out_b)), 1e-12)          # from the hub to the arm, normal to it: off the tank face
    box = _static_box_world(m, f"{pk}_tank")
    # the tank's front face (published tank y0, the lever hub 4 mm proud of it: a9_toilet) in the body frame
    face_off = 0.0
    if box is not None:
        Rbw = _quat_R(m.body(pk).quat)
        pb_w = np.asarray(m.body(pk).pos, float) + Rbw @ np.asarray(m.body(name).pos, float)
        nf = Rbw @ (_quat_R(m.body(name).quat) @ out_b)
        face_c = np.asarray(box["centre"], float) + nf * float(box["half"][1])
        face_off = float((pb_w - face_c) @ nf)                 # the hub origin this far in front of the face
    proj = float(pg @ out_b) + face_off + float(sz[1])
    rb_out = float(sz[1])                                      # the arm's half-thickness off the face
    return dict(g, cls="lever", variant="flush_trip", out_b=out_b, j=j, clearance=proj - 2 * rb_out, projection=proj,
                q_open=float(j["range"][1]), auto_grasp="wrap", centre_b=pg, mount=pk, front_b=out_b, box=box,
                pivot_radius=float(np.linalg.norm(g["p_bh"] - j["pos_b"])), key="lever")


def _adapt_mixer(ctx, name: str, sub: str, pk: str, pc: dict) -> dict | None:
    m = ctx.kin.m
    if sub not in ("hot", "cold"):
        return None
    j = _model_joint(m, name)
    pg, Rg, sz, gt = _model_geom(m, f"{name}_lever")
    g = _grip_from_geom(pg, Rg, sz, gt, j)
    return dict(g, cls="lever", variant="faucet", out_b=g["z_b"].copy(), j=j, clearance=None,
                projection=g["length"], q_open=float(j["range"][1]), auto_grasp="tip", centre_b=pg, mount=pk,
                front_b=None, box=_static_box_world(m, f"{pk}_plate"),
                pivot_radius=float(np.linalg.norm(g["p_bh"] - j["pos_b"])) + float(g["radius"]), key=sub,
                tip_up="motion")


def _adapt_lid(ctx, name: str, c: dict) -> dict | None:
    """The lidded_box lid (also the kibble bin and the rice canister, which call it unchanged): the lid as a lever
    from its hinge to the front edge of its finger tab, lifted by the lever-tip pinch at the tab (the index under the
    tab, the thumb on top)."""
    m = ctx.kin.m
    j = _model_joint(m, name)
    pg, Rg, sz, gt = _model_geom(m, f"{name}_lid_tab")
    ax = j["axis_b"] / float(np.linalg.norm(j["axis_b"]))
    root = j["pos_b"] + np.array([0.0, 0.0, float(pg[2] - j["pos_b"][2])])      # the hinge line at the tab's mid-plane
    v = pg - root
    v = v - ax * float(v @ ax)
    z = v / max(float(np.linalg.norm(v)), 1e-12)
    k = int(np.argmax(np.abs(Rg.T @ z)))                                          # the tab's half-size along the lid
    L = float(np.linalg.norm(v)) + float(sz[k])
    rb = float(sz[int(np.argmax(np.abs(Rg.T @ np.array([0.0, 0.0, 1.0]))))])     # half its thickness
    tdp = 2.0 * float(sz[k])
    st = tuple(round(-max(rb + 0.001, f * tdp - rb), 4) for f in (0.6, 0.35))   # chosen: the index pad under the tab
    open_q = math.radians(float(c["open_ref_deg"])) if c.get("open_ref_deg") is not None else float(j["range"][1])
    return {"p_bh": root, "z_b": z, "length": L, "radius": rb, "cls": "lever", "variant": "lid_tab",
            "out_b": np.array([0.0, 0.0, 1.0]), "j": j, "clearance": None, "projection": 2.0 * rb,
            "q_open": float(min(open_q, j["range"][1])), "auto_grasp": "tip", "centre_b": pg,
            "mount": str(c.get("box_entity") or name), "front_b": None, "box": None, "pivot_radius": 0.0,
            "key": "lid_tab", "tune": {"lt_stations": st}}


# ---- 2.7: edge grips on hinged panels that have no handle geometry ---------------------------------------------------------
# The microwave door (after its release button pops it ajar) and the raised toilet lid: the panel is a lever from its
# hinge side to its free edge, taken by the lever-tip pinch of the lid tab / cam lock (auto_grasp "tip"): the index on the
# face the edge must move away from, the thumb on the other face. The door is opened (+q: the index behind the free edge,
# the thumb on its front face); the lid is LOWERED (tip_up "close": the index behind its top edge on the tank side, the
# thumb on the front face). Geometry and joint from the policy-visible model (the slab geom and its body's joint), as 2.6.
# Default ON only for these two objects (the family declined them before); CUSTOM_FIXTURES = False restores 2.5.
MW_EDGE_OPEN_DEG = 90.0         # chosen: the door opened to 90 deg (range 100) to put a bowl in
MW_EDGE_MIN_DEG = 5.0           # chosen: the edge grip needs the door ajar (free edge >= 29 mm out at 5 deg for the
                                # index behind it; closed, it stands 2 mm from the control panel): press the release first
LID_EDGE_ARC_DEG = 80.0         # chosen: the plan's reach arc ends 12 deg past vertical (lid up stop 102 deg)
LID_EDGE_MIN_DEG = 45.0         # chosen: the top-edge grip is for a raised lid only (a lid lying down has no top edge)
LID_EDGE_STATIONS = (-0.010, -0.006)   # chosen: the index pad 6-10 mm from the top edge (the raised lid stands ~20 mm
                                       # above the tank top, a9_toilet's geometry)


def _slab_lever(m, gname: str, j: dict, motion_sign: float) -> dict:
    """A panel slab as a lever: z = the slab axis from the hinge side to the free edge, root = the slab's hinge-side end
    centre, length = the slab's extent along z, radius = half its thickness along the free edge's motion (motion_sign
    -1: the panel is driven toward -q), out = that face's normal (the thumb's side)."""
    pg, Rg, sz, _ = _model_geom(m, gname)
    ax = j["axis_b"] / float(np.linalg.norm(j["axis_b"]))
    v = pg - j["pos_b"]
    v = v - ax * float(v @ ax)
    k = int(np.argmax(np.abs(Rg.T @ v)))
    z = Rg[:, k] * (1.0 if float(Rg[:, k] @ v) > 0 else -1.0)
    root = pg - z * float(sz[k])
    L = 2.0 * float(sz[k])
    tip = root + z * L
    mot = np.cross(ax, tip - j["pos_b"])
    mot = motion_sign * mot / max(float(np.linalg.norm(mot)), 1e-12)
    kt = int(np.argmax(np.abs(Rg.T @ mot)))
    rb = float(sz[kt])
    rp = root - j["pos_b"]
    rp = rp - ax * float(rp @ ax)
    return {"p_bh": root, "z_b": z, "length": L, "radius": rb,
            "out_b": Rg[:, kt] * (1.0 if float(Rg[:, kt] @ mot) > 0 else -1.0), "centre_b": tip - z * rb,
            "pivot_radius": float(np.linalg.norm(rp)), "j": j}


def _adapt_microwave(ctx, name: str, c: dict) -> dict | None:
    """The microwave door by its free edge (the door has no handle: a push-button release pops it ajar)."""
    m = ctx.kin.m
    j = _model_joint(m, name)
    g = _slab_lever(m, f"{name}_door_slab", j, +1.0)
    qo = min(math.radians(MW_EDGE_OPEN_DEG), float(j["range"][1]))
    return dict(g, cls="lever", variant="door_edge", clearance=None, projection=2.0 * g["radius"], q_open=qo,
                auto_grasp="tip", mount=str(c.get("housing_entity") or name), front_b=None,
                box=_static_box_world(m, f"{name}_panel"), key="door_edge", tip_up="motion", tune={"lt_arc_q": qo},
                min_q=math.radians(MW_EDGE_MIN_DEG))


def _adapt_toilet_lid(ctx, name: str) -> dict | None:
    """The raised toilet lid by its top edge, to lower it (pulled past vertical; its soft-close damper lowers it)."""
    m = ctx.kin.m
    j = _model_joint(m, name)
    g = _slab_lever(m, f"{name}_plate", j, -1.0)
    return dict(g, cls="lever", variant="lid_edge", clearance=None, projection=2.0 * g["radius"], q_open=0.0,
                auto_grasp="tip", mount=name.rsplit("_", 1)[0], front_b=None,
                box=_static_box_world(m, f"{name.rsplit('_', 1)[0]}_tank"), key="lid_edge", tip_up="close",
                tune={"lt_arc_q": math.radians(LID_EDGE_ARC_DEG), "lt_stations": LID_EDGE_STATIONS},
                min_q=math.radians(LID_EDGE_MIN_DEG))


LID_KINDS = ("lidded_box", "kibble_bin", "rice_canister")
_ADAPTERS = {"a12_window": _adapt_window, "a9_toilet": _adapt_toilet, "mixing_faucet": _adapt_mixer}


def _adapt_spec(ctx, name: str) -> dict | None:
    """The static part of a custom fixture's adapted schema (cached on the private model), or None."""
    if not CUSTOM_FIXTURES or getattr(ctx, "kin", None) is None:
        return None
    objs = (ctx.info.get("constants") or {}).get("objects") or {}
    c = objs.get(name) or {}
    if c.get("kind") not in ("fixture_part", "faucet_handle", "microwave") + LID_KINDS:
        return None
    cache = ctx.kin.__dict__.setdefault("_handle_adapt", {})
    side = ctx.blackboard.get(f"handle_adapt_side_{name}", "R")
    ck = (name, side)
    if ck not in cache:
        spec = None
        if c.get("kind") == "microwave":                       # 2.7: the door by its free edge
            try:
                spec = _adapt_microwave(ctx, name, c)
            except Exception:                                  # noqa: BLE001
                spec = None
        elif c.get("kind") in LID_KINDS:
            try:
                spec = _adapt_lid(ctx, name, c)
            except Exception:                                  # noqa: BLE001
                spec = None
        for pk, pc in ([] if spec is not None else objs.items()):
            if name.startswith(str(pk) + "_") and (pc or {}).get("kind") in _ADAPTERS:
                try:
                    spec = _ADAPTERS[pc["kind"]](ctx, name, name[len(pk) + 1:], pk, pc)
                except Exception:                              # noqa: BLE001  (a model without the expected geoms)
                    spec = None
                break
        if spec is not None:
            spec["R_bh"] = _frame_b(spec["z_b"], spec["out_b"])
        cache[ck] = spec
    return cache[ck]


def _adapted_const(ctx, name: str, sp: dict) -> dict:
    """The fixture schema of an adapted handle at the measured state (pure geometry; cheap)."""
    from hoigenbench.sim.objects.fixtures import _mat_quat, _rot
    j = sp["j"]
    p_b, R_b = obj_pose(ctx, name)
    q = float(np.asarray(ctx.obs["mj_qpos"], float)[j["qadr"]])
    a_w = R_b @ j["axis_b"]
    a_w = a_w / max(float(np.linalg.norm(a_w)), 1e-12)
    piv = p_b + R_b @ j["pos_b"]
    if j["type"] == "hinge":
        Rm = _rot(a_w, -q)
        p0, R0 = piv + Rm @ (p_b - piv), Rm @ R_b
    else:
        p0, R0 = p_b - q * a_w, R_b
    R_bh = sp["R_bh"]
    h = {"type": "bar" if sp["cls"] == "sash" else "lever", "radius": float(sp["radius"]), "length": float(sp["length"]),
         "projection": float(sp["projection"]), "axis_local": [0.0, 0.0, 1.0],
         "centre_local": [float(x) for x in R_bh.T @ (np.asarray(sp["centre_b"], float) - sp["p_bh"])],
         "out_local": [float(x) for x in R_bh.T @ sp["out_b"]], "pivot_radius": float(sp["pivot_radius"])}
    if sp.get("clearance") is not None:
        h["clearance"] = float(sp["clearance"])
    jw = {"name": j["name"], "type": j["type"], "units": j["units"], "range": list(j["range"]), "q_closed": 0.0,
          "axis_world": [float(x) for x in a_w], "frictionloss": j["frictionloss"], "damping": j["damping"],
          "stiffness": j["stiffness"], "springref": j["springref"], "variant": sp["variant"]}
    if j["type"] == "hinge":
        jw["pivot_world"] = [float(x) for x in piv]
    mt = {"entity": sp["mount"]}
    if sp.get("front_b") is not None:
        mt["front_normal_world"] = [float(x) for x in R_b @ sp["front_b"]]
        mt["quat"] = [float(x) for x in _mat_quat(R_b)]
    if sp.get("box"):
        mt["box_world"] = sp["box"]
    tip_up = None
    if sp.get("tip_up") == "motion" and j["type"] == "hinge":   # the free end's direction of motion at +q (now)
        tip = p_b + R_b @ (sp["p_bh"] + sp["z_b"] * sp["length"])
        v = np.cross(a_w, tip - piv)
        tip_up = [float(x) for x in v / max(float(np.linalg.norm(v)), 1e-12)]
    elif sp.get("tip_up") == "close" and j["type"] == "hinge":   # driven toward -q (the raised lid lowered)
        tip = p_b + R_b @ (sp["p_bh"] + sp["z_b"] * sp["length"])
        v = -np.cross(a_w, tip - piv)
        tip_up = [float(x) for x in v / max(float(np.linalg.norm(v)), 1e-12)]
    return {"entity": name, "kind": "fixture", "fixture": sp["cls"], "mass": j["mass"], "radius": float(sp["radius"]),
            "height": float(sp["length"]), "up_axis": [0, 0, 1], "handle": h, "joint": jw,
            "handle_pose0": {"pos": [float(x) for x in p0], "quat": [float(x) for x in _mat_quat(R0)]},
            "mount": mt, "moving": {"entity": name, "mass": j["mass"]}, "parts": [name], "model": {},
            "params": {}, "refs": ["adapter: geometry and joint from the policy-visible model"],
            "q_open": float(sp["q_open"]), "auto_grasp": sp.get("auto_grasp"), "adapted_tune": dict(sp.get("tune") or {}),
            "adapted": {"from": sp["key"], "q": q, "body_T_handle": ([float(x) for x in sp["p_bh"]],
                                                                   [[float(x) for x in r] for r in R_bh]),
                        "tip_up_world": tip_up}}


def _hobj(ctx, name: str):
    """The scene model's view of `name` in its HANDLE frame: the object itself for ordinary fixtures; for an adapted
    custom fixture a copy with pos / quat = the body pose composed with body_T_handle."""
    o = ctx.scene.obj(name)
    sp = _adapt_spec(ctx, name)
    if sp is None:
        return o
    import dataclasses
    from hoigenbench.sim.objects.fixtures import _mat_quat
    R = o.R
    return dataclasses.replace(o, pos=np.asarray(o.pos, float) + R @ sp["p_bh"], quat=np.asarray(_mat_quat(R @ sp["R_bh"]), float))


def _quat_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _part_segment(p: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """(end a, end b, radius) of a catalog capsule / cylinder part in the object frame (its local z axis); a box's
    longest axis with its smaller half-size as the radius."""
    R = _quat_R(p.get("quat", [1.0, 0.0, 0.0, 0.0]))
    c = np.asarray(p.get("pos", [0.0, 0.0, 0.0]), float)
    sz = [float(v) for v in p["size"]]
    if p["primitive"] in ("capsule", "cylinder"):
        return c - R[:, 2] * sz[1], c + R[:, 2] * sz[1], sz[0]
    if p["primitive"] == "box":
        i = int(np.argmax(sz))
        rest = [sz[k] for k in range(3) if k != i]
        return c - R[:, i] * sz[i], c + R[:, i] * sz[i], min(rest)
    return c, c, float(sz[0])


def free_handle_spec(obj: dict) -> dict | None:
    """The grip bar of a free vessel's C handle (a mug) from its catalog entry, in the object frame (z up): the
    handle part most nearly parallel to the body's axis (the grip: its axis is the bar, oriented upward), the other
    handle parts as the posts that join it to the body, the body's wall (round_profile radius at the grip's height) as
    the "face" behind the bar, out = the horizontal direction from the body's axis to the grip. None when the entry has
    no such grip (a pot's stick handle, no handle)."""
    parts = obj.get("parts") or []
    hs = [p for p in parts if p.get("role") == "handle" and p.get("primitive") in ("capsule", "cylinder", "box")]
    if not hs:
        return None
    up = np.array([0.0, 0.0, 1.0])
    best = None
    for p in hs:
        a, b, r = _part_segment(p)
        ax = b - a
        L = float(np.linalg.norm(ax))
        if L < 1e-6:
            continue
        par = abs(float(ax @ up)) / L
        if best is None or par * L > best[0]:
            best = (par * L, p, a, b, r)
    if best is None or best[0] / max(float(np.linalg.norm(best[3] - best[2])), 1e-9) < 0.8:
        return None
    _, gp, a, b, rb = best
    if float((b - a) @ up) < 0:
        a, b = b, a
    mid = 0.5 * (a + b)
    rad = np.array([mid[0], mid[1], 0.0])
    d_axis = float(np.linalg.norm(rad))
    if d_axis < 1e-6:
        return None
    out = rad / d_axis
    prof = ((obj.get("round_profile") or {}).get("points")) or []
    if prof:
        P = np.asarray(prof, float)
        r_wall = float(np.interp(float(mid[2]), P[:, 0], P[:, 1]))
        z_lo, z_hi = float(P[0, 0]), float(P[-1, 0])
    else:
        bodies = [p for p in parts if p.get("role") == "body"]
        r_wall = max((float(np.linalg.norm(np.asarray(p.get("pos", [0, 0, 0]), float)[:2])) + float(p["size"][0])
                      for p in bodies), default=d_axis - 0.03)
        z_lo, z_hi = 0.0, float(mid[2]) * 2.0
    posts = [(_part_segment(p)[0], _part_segment(p)[1], _part_segment(p)[2]) for p in hs if p is not gp]
    return {"part": gp["name"], "p0": a, "axis": (b - a) / float(np.linalg.norm(b - a)), "L": float(np.linalg.norm(b - a)),
            "rb": float(rb), "out": out, "axis_to_face": d_axis - r_wall, "clearance": d_axis - r_wall - float(rb),
            "posts": posts, "r_wall": r_wall, "wall_z": (z_lo, z_hi), "mass": float(obj.get("mass", 0.3))}


def _free_handle(ctx, name: str) -> dict | None:
    return ctx.blackboard.get(f"handle_free_{name}") if fixture_const(ctx, name) is None else None


def _out_along_bar(h: dict) -> bool:
    """The handle constants put 'out' along the grip's own axis (the faucet lever: it points at the user)."""
    a = np.asarray(h.get("axis_local", [0.0, 0.0, 1.0]), float)
    o = np.asarray(h.get("out_local", [0.0, -1.0, 0.0]), float)
    return float(np.linalg.norm(np.cross(a, o))) < 1e-6 * max(float(np.linalg.norm(a) * np.linalg.norm(o)), 1e-12)


def _degenerate_out(z, c: dict, mode: str = "up") -> np.ndarray:
    """'out' for a grip along its own out direction: world up made normal to the grip (its mount is the deck / post
    below it); a vertical grip: the mount's front normal (toward the user). mode "side+" / "side-" (TUNE faucet_out):
    horizontal, +- (up x z) (the palm then takes the grip's top or underside: a lift is pushed by the palm from below)."""
    up = np.array([0.0, 0.0, 1.0])
    if mode in ("side+", "side-") and float(np.linalg.norm(np.cross(up, z))) > 0.2:
        v = np.cross(up, z) * (1.0 if mode == "side+" else -1.0)
        return v / float(np.linalg.norm(v))
    v = up - z * float(up @ z)
    if float(np.linalg.norm(v)) < 0.2:
        v = np.asarray(((c.get("mount") or {}).get("front_normal_world") or [0.0, -1.0, 0.0]), float)
        v = v - z * float(v @ z)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _front_normal(ctx, c: dict):
    """The fixture's mount front normal (constants mount.front_normal_world, published at the mount's quat) turned
    by the mount entity's rotation since then (scene model); None when not published."""
    mt = (c or {}).get("mount") or {}
    n0 = mt.get("front_normal_world")
    if n0 is None:
        return None
    n = np.asarray(n0, float)
    try:
        R_now = np.asarray(ctx.scene.obj(mt.get("entity")).R, float)
        w, x, yq, zq = (float(v) for v in (mt.get("quat") or [1.0, 0.0, 0.0, 0.0]))
        R0 = np.array([[1 - 2 * (yq * yq + zq * zq), 2 * (x * yq - zq * w), 2 * (x * zq + yq * w)],
                       [2 * (x * yq + zq * w), 1 - 2 * (x * x + zq * zq), 2 * (yq * zq - x * w)],
                       [2 * (x * zq - yq * w), 2 * (yq * zq + x * w), 1 - 2 * (x * x + yq * yq)]])
        n = R_now @ R0.T @ n
    except Exception:                                                # noqa: BLE001  (mount not in the scene model)
        pass
    return n / max(float(np.linalg.norm(n)), 1e-9)


def bar_frame(ctx, name: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(origin, R_B, length, radius) of a bar handle from its measured pose: z_B along the bar, y_B from the bar toward
    the mount's face (= -out), x_B = y_B x z_B. The origin is the bar's start (the handle frame's origin). A free
    vessel's grip (free_handle_spec, set by grasp_steps) from the object's measured pose."""
    fh = _free_handle(ctx, name)
    if fh is not None:
        o = ctx.scene.obj(name)
        R = o.R
        z = R @ fh["axis"]
        out = R @ fh["out"]
        y = -(out - z * float(out @ z))
        y /= max(float(np.linalg.norm(y)), 1e-9)
        return np.asarray(o.pos, float) + R @ fh["p0"], np.c_[np.cross(y, z), y, z], fh["L"], fh["rb"]
    o = _hobj(ctx, name)                                 # the handle frame (= the object for ordinary fixtures)
    c = fixture_const(ctx, name) or {}
    h = c.get("handle") or {}
    R = o.R
    z = R[:, 2]
    out = R @ np.asarray(h.get("out_local", [0.0, -1.0, 0.0]), float)
    if "out_local" not in h:
        # 2.4: a fixture that publishes no out_local (the room_door lever: z_B = world -x) got the
        # local -y default, which there points INTO the leaf (y_B from the bar toward the user): hook_pose then put the
        # wrist 12 cm on the door side of the grip. When the fixture publishes its mount's front normal and the default
        # points against it, use that normal (turned with the mount since publication). Other fixtures: unchanged.
        nf = _front_normal(ctx, c)
        if nf is not None and float(out @ nf) < 0.0:
            out = nf
    y = -(out - z * float(out @ z))
    if float(np.linalg.norm(y)) < 1e-6:
        # a grip that points along its own 'out' (the faucet lever points at the user: out_local = its axis) has no
        # face behind it; its mount is the deck / post BELOW it, so 'out' is world up (_degenerate_out). Before, y was
        # the zero vector and plan_barwrap crashed (matrix_v3: 20 / 20 faucet trials, non-finite residuals)
        out = _degenerate_out(z, c, ctx.blackboard.get(f"handle_degenerate_out_{name}", "up"))
        y = -(out - z * float(out @ z))
    y /= max(float(np.linalg.norm(y)), 1e-9)
    x = np.cross(y, z)
    return np.asarray(o.pos, float).copy(), np.c_[x, y, z], float(h.get("length", o.height)), float(h.get("radius", o.radius))


# ---- the hook shape on the subject's own hand -------------------------------------------------------------------------------
SEG = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
FREE_DIP = 2.0 / 3.0


def _curl_for_pip(ctx, side: str, finger: str, pip: float) -> float:
    """The curl tendon target giving PIP = pip in free motion (kin's split: pip = curl / (1 + c 2/3))."""
    kin = ctx.kin
    n = f"{side}_{finger}_curl"
    c = kin.curl.get(n, (None, None, 0.4))[2]
    return float(pip * (1.0 + c * FREE_DIP))


def _capsules_hand_frame(ctx, side: str, q: dict) -> dict:
    """{body name: [(a, b, r), ...]} of the hand's collision capsules in the hand-link frame for hand targets q."""
    kin = ctx.kin
    m, d = kin.m, kin.d
    saved = d.qpos.copy()
    try:
        kin.set_commanded(q)
        S = "Right" if side == "R" else "Left"
        hb = m.body(f"{S}Hand").id
        ph, Rh = d.xpos[hb].copy(), d.xmat[hb].reshape(3, 3).copy()
        out: dict = {}
        import mujoco
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            bn = m.body(b).name
            if not bn.startswith(f"{S}Hand") or not (m.geom_contype[g] | m.geom_conaffinity[g]):
                continue
            c, Rg = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
            t = int(m.geom_type[g])
            if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                hl = float(m.geom_size[g, 1])
                a, bb, r = c - hl * Rg[:, 2], c + hl * Rg[:, 2], float(m.geom_size[g, 0])
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                a = bb = c
                r = float(m.geom_size[g, 0])
            else:
                continue
            out.setdefault(bn, []).append((Rh.T @ (a - ph), Rh.T @ (bb - ph), r))
        return out
    finally:
        d.qpos[:] = saved
        kin._fk()


def _seg_axis(caps) -> tuple[np.ndarray, np.ndarray, float]:
    """One phalanx's capsules as one segment (the longest capsule)."""
    a, b, r = max(caps, key=lambda c: float(np.linalg.norm(c[1] - c[0])))
    return a, b, r


def hook_posture(ctx, side: str, mcp_deg: float, pip_deg: float, base: dict | None = None) -> dict:
    """Hand targets of a hook: every long finger MCP / PIP flexed, abduction 0, the thumb and the palm arch as in
    `base` (the relaxed hand by default: the thumb resting, not opposing)."""
    hm = ctx.hands[side]
    q = dict(base if base is not None else hm.relaxed())
    for f in SEG:
        q[f"{side}_{f}_mcp_flex"] = math.radians(mcp_deg)
        q[f"{side}_{f}_mcp_abd"] = 0.0
        q[f"{side}_{f}_curl"] = _curl_for_pip(ctx, side, f, math.radians(pip_deg))
    return {k: v for k, v in q.items() if k in hm.lo}


def finger_segments(caps: dict, side: str, finger: str) -> dict:
    """{prox, mid, dist, pad}: (a, b, r) segments in the hand frame, oriented distally; `pad` = the fingertip pulp's
    contact spheres (body <F>4_pad) as a segment along the distal phalanx through their centres."""
    S = "Right" if side == "R" else "Left"
    F = SEG.get(finger, "Thumb")
    if F == "Thumb":
        P, Mm, Dd = (_seg_axis(caps[f"{S}HandThumb{k}"]) for k in (1, 2, 3))
        pad = caps.get(f"{S}HandThumb3_pad")
    else:
        P, Mm, Dd = (_seg_axis(caps[f"{S}Hand{F}{k}"]) for k in (2, 3, 4))
        pad = caps.get(f"{S}Hand{F}4_pad")

    def orient(seg, ref):
        a, b, r = seg
        return (a, b, r) if np.linalg.norm(a - ref) <= np.linalg.norm(b - ref) else (b, a, r)
    P = orient(P, np.zeros(3))
    Mm = orient(Mm, P[1])
    Dd = orient(Dd, Mm[1])
    out = {"prox": P, "mid": Mm, "dist": Dd}
    if pad:
        cs = np.array([a for a, _, _ in pad])
        u = (Dd[1] - Dd[0]) / max(float(np.linalg.norm(Dd[1] - Dd[0])), 1e-9)
        t = (cs - Dd[0]) @ u
        ctr = cs.mean(axis=0)
        out["pad"] = (ctr + (t.min() - t.mean()) * u, ctr + (t.max() - t.mean()) * u, float(pad[0][2]))
    return out


def _line_seg_dist(c, n, a, b) -> float:
    """Distance between the infinite line c + l n and the segment a-b."""
    n = n / np.linalg.norm(n)
    P = lambda x: (x - c) - n * float((x - c) @ n)
    a2, b2 = P(a), P(b)
    ab = b2 - a2
    t = float(np.clip(-(a2 @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(a2 + t * ab))


CROOK = {"pip": ("prox", "mid"), "dip": ("mid", "pad")}


def crook_geometry(segs: dict, r_bar: float, gap: float, crook: str) -> dict:
    """The bar's centre c in the crook of one finger (between segments A and B of CROOK[crook]) in the hand frame: at
    r_bar + r + gap from both segments' axes, in the finger's flexion plane; uA, uB the segments' directions (uB = the
    threading direction), pip_axis = uA x uB (the joint axis, = the bar's direction), nB the normal of B toward A (the
    bar's near side), need_clear = how far behind the bar's axis the finger reaches."""
    A, B = segs[CROOK[crook][0]], segs[CROOK[crook][1]]
    uA = (A[1] - A[0]) / np.linalg.norm(A[1] - A[0])
    uB = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0])
    nrm = np.cross(uA, uB)
    nrm /= np.linalg.norm(nrm)
    nA = np.cross(nrm, uA)
    if float(nA @ uB) < 0:
        nA = -nA
    nB = np.cross(nrm, uB)
    if float(nB @ uA) > 0:
        nB = -nB
    M_ = np.vstack([nA, nB, nrm])
    rhs = np.array([A[0] @ nA + r_bar + A[2] + gap, B[0] @ nB + r_bar + B[2] + gap, A[1] @ nrm])
    c = np.linalg.solve(M_, rhs)
    far = []
    for k in ("mid", "dist", "pad"):
        if k in segs and (crook == "dip" or k != "pad"):
            a, b, r = segs[k]
            far.append(max(float((c - a) @ nB), float((c - b) @ nB)) + r)
    need = max(far) if far else float((c - B[0]) @ nB) + B[2]
    return {"c": c, "uA": uA, "uB": uB, "u2": uB, "u1": uA, "nB": nB, "n2": nB, "pip_axis": nrm,
            "need_clear": need, "crook": crook}


def fit_finger(ctx, side: str, finger: str, q_base: dict, c, nrm, r_bar: float, gap: float, crook: str,
               w_prior: float = 0.02) -> tuple[dict, float]:
    """(targets, residual m): the finger's MCP flexion and curl that put the bar line (c + l nrm, hand frame) in its
    crook (r_bar + r + gap from both crook segments), nearest its posture in q_base."""
    from scipy.optimize import least_squares
    kmcp, kcurl = f"{side}_{finger}_mcp_flex", f"{side}_{finger}_curl"
    hm = ctx.hands[side]
    x0 = np.array([q_base[kmcp], q_base[kcurl]])
    lo = np.array([hm.lo[kmcp] + math.radians(6), hm.lo[kcurl]])
    hi = np.array([hm.hi[kmcp] - math.radians(6), hm.hi[kcurl]])
    a_, b_ = CROOK[crook]

    def res(x):
        q = dict(q_base)
        q[kmcp], q[kcurl] = float(x[0]), float(x[1])
        segs = finger_segments(_capsules_hand_frame(ctx, side, q), side, finger)
        A, B = segs[a_], segs[b_]
        return np.array([_line_seg_dist(c, nrm, A[0], A[1]) - (r_bar + A[2] + gap),
                         _line_seg_dist(c, nrm, B[0], B[1]) - (r_bar + B[2] + gap),
                         w_prior * (x[0] - x0[0]), w_prior * (x[1] - x0[1])])
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
    r = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=60)
    q = dict(q_base)
    q[kmcp], q[kcurl] = float(r.x[0]), float(r.x[1])
    return q, float(np.max(np.abs(r.fun[:2])))


THUMB_J = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def thumb_pad_point(caps: dict, side: str) -> tuple[np.ndarray, float]:
    """The thumb pulp's centre (mean of its pad spheres) and their radius, hand frame."""
    S = "Right" if side == "R" else "Left"
    pad = caps.get(f"{S}HandThumb3_pad") or []
    if pad:
        return np.mean([a for a, _, _ in pad], axis=0), float(pad[0][2])
    a, b, r = _seg_axis(caps[f"{S}HandThumb3"])
    return b, r


def fit_thumb(ctx, side: str, q_base: dict, c, nrm, n_near, r_bar: float, gap: float, w_prior: float = 0.03,
              w_dir: float = 0.01) -> tuple[dict, float]:
    """(targets, residual m): the thumb's five joints that put its pulp on the bar's near side (at r_bar + pad radius
    + gap from the bar line, in the direction n_near), every joint >= 6 deg inside its range, nearest the posture in
    q_base (an opposing thumb: the bar is held between the fingers behind it and the thumb in front)."""
    from scipy.optimize import least_squares
    hm = ctx.hands[side]
    keys = [f"{side}_{j}" for j in THUMB_J]
    m6 = math.radians(6.0)
    lo = np.array([hm.lo[k] + m6 for k in keys])
    hi = np.array([hm.hi[k] - m6 for k in keys])
    x0 = np.clip(np.array([q_base[k] for k in keys]), lo + 1e-6, hi - 1e-6)
    n_near = n_near / np.linalg.norm(n_near)

    S = "Right" if side == "R" else "Left"

    def res(x):
        q = dict(q_base)
        q.update({k: float(v) for k, v in zip(keys, x)})
        caps = _capsules_hand_frame(ctx, side, q)
        p, rp = thumb_pad_point(caps, side)
        v = (p - c) - nrm * float((p - c) @ nrm)
        d = float(np.linalg.norm(v))
        # no thumb segment through the bar (the pulp rests on it)
        pen = [max(0.0, r_bar + r + gap - _line_seg_dist(c, nrm, a, b))
               for k in (f"{S}HandThumb2", f"{S}HandThumb3") for (a, b, r) in caps.get(k, [])]
        return np.r_[d - (r_bar + rp + gap), w_dir * 50.0 * (1.0 - float(v @ n_near) / max(d, 1e-9)),
                     3.0 * np.asarray(pen), w_prior * (x - x0)]
    r = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=80)
    q = dict(q_base)
    q.update({k: float(v) for k, v in zip(keys, r.x)})
    npen = 2 + len(r.fun) - 2 - len(x0)
    return q, float(abs(r.fun[0])) + float(np.max(np.abs(r.fun[2:npen]))) / 3.0 if npen > 2 else float(abs(r.fun[0]))


def fit_thumb_point(ctx, side: str, q_base: dict, p_target, w_prior: float = 0.03) -> tuple[dict, float]:
    """(targets, residual m): the thumb's joints putting its pulp at p_target (hand frame), every joint >= 6 deg inside
    its range, nearest q_base."""
    from scipy.optimize import least_squares
    hm = ctx.hands[side]
    keys = [f"{side}_{j}" for j in THUMB_J]
    m6 = math.radians(6.0)
    lo = np.array([hm.lo[k] + m6 for k in keys])
    hi = np.array([hm.hi[k] - m6 for k in keys])
    x0 = np.clip(np.array([q_base[k] for k in keys]), lo + 1e-6, hi - 1e-6)

    def res(x):
        q = dict(q_base)
        q.update({k: float(v) for k, v in zip(keys, x)})
        p, _ = thumb_pad_point(_capsules_hand_frame(ctx, side, q), side)
        return np.r_[p - np.asarray(p_target, float), w_prior * (x - x0)]
    r = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=80)
    q = dict(q_base)
    q.update({k: float(v) for k, v in zip(keys, r.x)})
    return q, float(np.linalg.norm(r.fun[:3]))


def hook_geometry(ctx, side: str, q: dict, r_bar: float, gap: float = 0.0, finger: str = "middle",
                  crook: str = "dip") -> dict:
    """crook_geometry of the reference finger at posture q."""
    segs = finger_segments(_capsules_hand_frame(ctx, side, q), side, finger)
    return crook_geometry(segs, r_bar, gap, crook)


def hook_shape(ctx, side: str, r_bar: float, T: dict, axis_to_face: float | None = None) -> tuple[HandShape, dict]:
    """The hook as a HandShape (kind "hook": at(a) -1 open .. 0 preshape .. 1 contact .. 2 squeezed) and its bar
    geometry in the hand frame. The reference (middle) finger's posture sets the bar line; the other long fingers are
    fitted to it (fit_finger), so the bar lies in every finger's crook. T["crook"]: "dip" = the fingertips hooked
    behind the bar with the pulp on it, "pip" = the bar in the crook of the PIP; the face margin (axis_to_face minus
    the clearance the finger needs) is reported in the geometry."""
    hm = ctx.hands[side]
    crook = T.get("crook", "dip")
    q_ref = hook_posture(ctx, side, T["hook_mcp_deg"], T["hook_pip_deg"])
    caps = _capsules_hand_frame(ctx, side, q_ref)
    geo = crook_geometry(finger_segments(caps, side, "middle"), r_bar, T["gap_bar"], crook)
    # the bar line through every hooking finger's crook (the knuckle line is oblique and the fingers differ in length:
    # the middle finger's joint axis alone left the little finger 9 mm short of the bar); fingers fitted to it after
    fingers = tuple(T.get("hook_fingers", ("index", "middle", "ring", "little")))
    cs = np.array([crook_geometry(finger_segments(caps, side, f), r_bar, T["gap_bar"], crook)["c"] for f in fingers])
    ctr = cs.mean(axis=0)
    if T.get("bar_line", "middle") == "middle":       # the middle finger's crook and joint axis set the bar line
        cs = cs[[fingers.index("middle")]] if "middle" in fingers else cs[:1]
        ctr = cs[0]
    if len(cs) >= 2:
        _, _, Vt = np.linalg.svd(cs - ctr)
        n_line = Vt[0] if float(Vt[0] @ geo["pip_axis"]) >= 0 else -Vt[0]
    else:
        n_line = geo["pip_axis"]
    u2 = geo["u2"] - n_line * float(geo["u2"] @ n_line)
    u2 /= np.linalg.norm(u2)
    c_mid = ctr + n_line * float((geo["c"] - ctr) @ n_line)        # the line's point in the middle finger's plane
    geo.update(c=c_mid, pip_axis=n_line, u2=u2, nB=np.cross(n_line, u2) * (1.0 if float(np.cross(n_line, u2) @ geo["nB"]) >= 0 else -1.0))
    q_closed, fits = dict(q_ref), {}
    for f in fingers:
        q_closed, res = fit_finger(ctx, side, f, q_closed, geo["c"], geo["pip_axis"], r_bar, T["gap_bar"], crook)
        fits[f] = round(res * 1e3, 2)
    thumb = "relaxed"
    if T.get("thumb") == "dorsal":
        # the thumb resting on the back of the index finger's proximal phalanx (out of the bar's and the face's way:
        # a fixed hook's thumb does not oppose; Feix 15)
        a, b, r = finger_segments(caps, side, "index")["prox"]
        segs_i = finger_segments(_capsules_hand_frame(ctx, side, q_closed), side, "index")
        a, b, r = segs_i["prox"]
        mid = 0.5 * (a + b)
        up = np.array([0.0, 0.0, 1.0]) - geo["pip_axis"] * float(geo["pip_axis"][2])
        p_t = mid + (r + 0.006) * up / max(float(np.linalg.norm(up)), 1e-9)
        q_t, res_t = fit_thumb_point(ctx, side, q_closed, p_t)
        fits["thumb"] = round(res_t * 1e3, 2)
        if res_t <= T.get("thumb_fit_max", 0.012):
            q_closed, thumb = q_t, "dorsal"
    if T.get("thumb") == "oppose":
        n_t = geo["nB"] - float(T["thumb_dir_up"]) * geo["uB"]     # the near side, tilted toward the palm's side
        q_t, res_t = fit_thumb(ctx, side, q_closed, geo["c"], geo["pip_axis"], n_t, r_bar, T["gap_bar"])
        fits["thumb"] = round(res_t * 1e3, 2)
        if res_t <= T.get("thumb_fit_max", 0.006):
            q_closed, thumb = q_t, "oppose"
    geo["thumb"] = thumb
    d_open = math.radians(T["hook_pip_deg"] - T["pre_pip_deg"])
    q_pre, q_open, q_sq = dict(q_closed), dict(q_closed), dict(q_closed)
    for f in SEG:
        k = f"{side}_{f}_curl"
        q_pre[k] = q_closed[k] - _curl_for_pip(ctx, side, f, d_open)
        q_open[k] = q_closed[k] - _curl_for_pip(ctx, side, f, d_open + math.radians(15.0))
        q_sq[k] = q_closed[k] + _curl_for_pip(ctx, side, f, math.radians(T["squeeze_pip_deg"]))
        q_sq[f"{side}_{f}_mcp_flex"] = q_closed[f"{side}_{f}_mcp_flex"] + math.radians(5.0)
    if thumb == "oppose":
        # the approach thumb: the same opposition solved T["thumb_pre_gap"] farther off the bar (it closes last)
        n_t = geo["nB"] - float(T["thumb_dir_up"]) * geo["uB"]
        role = T.get("thumb_role", "guide")
        pre_gap = {"clear": T["thumb_pre_gap"], "guide": T["thumb_guide_gap"]}.get(role, T["thumb_oppose_gap"])
        q_tp, _ = fit_thumb(ctx, side, q_closed, geo["c"], geo["pip_axis"], n_t, r_bar, T["gap_bar"] + pre_gap)
        q_tc, _ = fit_thumb(ctx, side, q_closed, geo["c"], geo["pip_axis"], n_t, r_bar, T["gap_bar"] + 0.030)
        geo["thumb_clear"] = {k: float(q_tc[k]) for k in (f"{side}_{j}" for j in THUMB_J)}
        for k in (f"{side}_{j}" for j in THUMB_J):
            q_pre[k] = q_open[k] = q_tp[k]
            if T.get("thumb_role", "clear") == "clear":
                # the thumb stays clear of the bar through the hook and the hold (people pull a drawer with a hook
                # and often no thumb; an opposing thumb took 20-40 N during the seek, run v1): it only meets the bar
                # if the bar is pushed into it (pushing the drawer shut)
                q_closed[k] = q_sq[k] = q_tp[k]
    # the threading direction: the reference finger's middle phalanx at the PREshape (the column moves along its axis)
    segs_pre = finger_segments(_capsules_hand_frame(ctx, side, q_pre), side, "middle")
    a_, b_ = CROOK[crook]
    B = segs_pre[b_]
    geo["u_thread"] = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0])
    geo["fit_mm"] = fits
    geo["axis_to_face"] = axis_to_face
    geo["face_margin"] = None if axis_to_face is None else float(axis_to_face - geo["need_clear"])
    chans = tuple(f"{side}_{f}" for f in SEG)
    eff = {f"{side}_{f}": T["effort_close"] for f in SEG}
    eff[f"{side}_thumb"] = T["effort_thumb"]
    hs = HandShape("hook", side, r_bar, {"geo": geo, "tune": dict(T)}, chans, (f"{side}_thumb",),
                   np.asarray(geo["u_thread"], float), q_open=q_open, q_pre=q_pre, q_closed=q_closed, q_squeezed=q_sq,
                   efforts=eff, lo=dict(hm.lo), hi=dict(hm.hi))
    return hs, geo


def hook_pose(ctx, side: str, name: str, geo: dict, s: int, station: float, back: float = 0.0) -> Pose:
    """The hand-link pose of the hook on bar `name`: the palm on the s x_B side of the bar, the middle finger's plane
    at `station` m from the bar's middle, the middle phalanges parallel to the face (pointing -s x_B), `back` m back
    along the threading direction (for the approach)."""
    p0, RB, L, rb = bar_frame(ctx, name)
    xB, yB, zB = RB[:, 0], RB[:, 1], RB[:, 2]
    u2, c, nrm = geo["u2"], geo["c"], geo["pip_axis"]
    ut = geo.get("u_thread", u2)
    # world targets: u2 -> -s xB; the PIP axis (u1 x u2) -> the bar axis with the sign that keeps the proximal
    # phalanges running toward the face (u1 -> ~ +yB)
    d2 = -s * xB
    # hand frame orthonormal pair (u2, w) with w = pip axis; world pair (d2, +/- zB): pick the sign so u1 -> +yB
    best = None
    for sg in (1.0, -1.0):
        A = np.c_[u2, nrm, np.cross(u2, nrm)]
        B = np.c_[d2, sg * zB, np.cross(d2, sg * zB)]
        R = B @ A.T
        score = float((R @ geo["u1"]) @ yB)
        if best is None or score > best[0]:
            best = (score, R)
    R = best[1]
    cw = p0 + zB * (0.5 * L + station)
    p = cw - R @ c - back * (R @ ut)
    return Pose(p, R, {"kind": "hook", "side": side, "s": int(s), "station": float(station), "obj": name})


def hand_fixture_clearance(ctx, side: str, name: str, sol_qpos, q_hand: dict) -> tuple[float, str]:
    """(min distance m, pair) between the hand's colliders and the fixture's (handle, moving part, mount) on the private
    model, the arm at an IK solution (sol_qpos) and the hand at q_hand: < 0 = penetration."""
    import mujoco
    kin = ctx.kin
    m, d = kin.m, kin.d
    key = ("_fxgeoms", side, name)
    cache = kin.__dict__.setdefault("_handle_cache", {})
    if key not in cache:
        S = "Right" if side == "R" else "Left"
        hg = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith(f"{S}Hand")
              and (m.geom_contype[g] | m.geom_conaffinity[g])]
        fg = [g for g in range(m.ngeom) if (m.body(int(m.geom_bodyid[g])).name == name
                                             or m.body(int(m.geom_bodyid[g])).name.startswith(name + "_"))
              and (m.geom_contype[g] | m.geom_conaffinity[g])]
        cache[key] = (hg, fg)
    hg, fg = cache[key]
    saved = d.qpos.copy()
    try:
        d.qpos[:] = sol_qpos
        kin._fk()
        kin.set_commanded(q_hand)
        mujoco.mj_kinematics(m, d)
        best, pair = 1.0, ""
        ft = np.zeros(6)
        for g1 in hg:
            for g2 in fg:
                dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.05, ft)
                if dist < best:
                    best, pair = dist, f"{m.geom(g1).name}|{m.geom(g2).name}"
        return float(best), pair
    finally:
        d.qpos[:] = saved
        kin._fk()


def choose_hook(ctx, side: str, name: str, geo: dict, T: dict, shape=None) -> tuple[int, float, list]:
    """(s, station, rows): the palm side and the station along the bar the arm reaches with the forearm and wrist
    nearest mid-range (kin.reachable with the reach's keep-outs; unreachable candidates lose)."""
    kin = ctx.kin
    J = list(ctx.info["joint_names"])
    rng = np.asarray(ctx.info["joint_ranges"], float)
    ko = keep_outs(ctx, side, exclude=(name,))
    rows, best = [], None
    for s in (1, -1):
        for st in T["stations"]:
            P = hook_pose(ctx, side, name, geo, s, st)
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            try:
                sol = kin.reachable(side, P, trunk=True, keep_out=ko, w_center=3e-4, margin_deg=4.0, iters=100)
            except Exception as e:                      # noqa: BLE001
                rows.append({"s": s, "station": st, "error": repr(e)[:120]})
                continue
            cost = 0.0
            for k, v in sol.targets.items():
                if k not in J or not k.startswith(side + "_"):
                    continue
                lo, hi = rng[J.index(k)]
                if any(k.endswith(j) for j in ("forearm_pron", "wrist_flex", "wrist_dev")):
                    cost += ((v - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
                if any(k.endswith(j) for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex",
                                               "forearm_pron", "wrist_flex", "wrist_dev")):
                    mg = math.degrees(min(v - lo, hi - v))
                    cost += max(0.0, 10.0 - mg) / 10.0
            cost += sum(abs(x) for x in (sol.lean_deg or {}).values()) / 10.0 + 2.0 * abs(st)
            # palm facing up (a supinated hook from below the bar) costs T["w_palm_up"] per unit of the palm normal's
            # upward component: below the shoulder people pull a bar overhand (chosen preference, not a measured one)
            cost += T["w_palm_up"] * max(0.0, float(-P.R[:, 2] @ np.array([0.0, 0.0, 1.0])))
            # the hand against the fixture at the approach start (preshape) and at the hook (contact posture)
            pen = 0.0
            cl = {}
            if shape is not None and sol.qpos is not None:
                # (the contact posture's fingers may overlap the bar: their targets lie past contact, the effort stops
                # them on it; only the approach must be clear)
                for lab, back, a in (("pre", T["reach_up"], 0.0), ("pre_end", 0.0, 0.0)):
                    if back:
                        Pb = hook_pose(ctx, side, name, geo, s, st, back=back)
                        kin.sync(ctx.obs["mj_qpos"])
                        kin.set_commanded(ctx.cmd.targets)
                        sb = kin.reachable(side, Pb, trunk=True, keep_out=ko, w_center=3e-4, margin_deg=4.0, iters=60)
                        qp = sb.qpos
                    else:
                        qp = sol.qpos
                    dist, pair = hand_fixture_clearance(ctx, side, name, qp, shape.at(a))
                    cl[lab] = (round(dist * 1e3, 1), pair)
                    pen += max(0.0, (T["clear_tol"] if lab == "pre" else T["clear_tol_end"]) - dist)
            cost += T["w_clear"] * pen * 1e3
            key = (0 if sol.ok else 1, round(sol.keepout_violation_m * 1e3), cost)
            rows.append({"s": s, "station": st, "ok": bool(sol.ok), "err_mm": round(sol.pos_err_m * 1e3, 1),
                         "viol_mm": round(sol.keepout_violation_m * 1e3, 1), "cost": round(cost, 3), "clear": cl})
            if best is None or key < best[0]:
                best = (key, s, st)
    if best is None:
        return -1, 0.0, rows
    return best[1], best[2], rows


# ---- skills ----------------------------------------------------------------------------------------------------------------
def hand_forces_any(ctx, side, entity) -> dict:
    from hoigenbench.skills.reach import hand_forces
    return hand_forces(ctx, side, entity)


def _hand_seg_forces(ctx, side, obj, min_N=0.05) -> dict:
    return grasp_links(ctx, side, obj, min_N=min_N)


def _hand_contact_centroid(ctx, side, obj, min_total_N=0.2) -> np.ndarray:
    """The hand's contact points on obj, weighted by their normal force (world); the hand link's position when the
    hand presses less than min_total_N in all."""
    pre = hand_link(side)
    num, den = np.zeros(3), 0.0
    for c_ in ctx.obs.get("contacts") or []:
        for a_, b_ in ((c_["a"], c_["b"]), (c_["b"], c_["a"])):
            if b_ == obj and str(a_).startswith(pre):
                num += float(c_["force"]) * np.asarray(c_["point"], float)
                den += float(c_["force"])
    return num / den if den > min_total_N else np.asarray(link_pose(ctx, pre)[0], float)


class HookGrasp(Skill):
    """Continue the reach's wrist track (which ends `reach_up` m short of the hook pose, back along the threading
    direction), then seek that distance in along the threading direction (the preshaped middle phalanges' axis: the
    curled finger column slides down behind the bar) with the measured wrist error integrated (no sag), and close:
    the long fingers from the preshape to the contact posture and on into the squeeze over close_T at the closing
    effort, the thumb trailing (it closes over the second half). The seek ends early only when the column fingers
    (index / middle) are blocked (>= `block_N` on the handle: they landed on the bar instead of passing it). DONE when
    >= `min_long` long fingers press the handle (>= 0.3 N) for 0.15 s once the closure is done; FAILED when that has
    not happened 1 s after the closure ended."""
    name = "hook_grasp"

    def __init__(self, side: str, obj: str, shape: HandShape, T: dict, timeout_s: float = 6.0):
        self.side, self.obj, self.shape, self.T, self.timeout_s = side, obj, shape, dict(T), timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        drv.seek_dir = tr.R_end @ np.asarray(self.shape.approach_dir_local, float)
        drv.seek_dir /= max(float(np.linalg.norm(drv.seek_dir)), 1e-9)
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.t0 = ctx.t
        self.phase = "seek"
        self.t_close = None
        self.held_since = None
        self.seek_target = float(self.T["reach_up"]) + float(self.T.get("seek_extra", 0.004))
        self.t_expected_end = max(tr.t_end, ctx.t) + self.seek_target / (self.T["seek_mm_s"] * 1e-3) + self.T["close_T"]
        self.thumb = [k for k in self.names if "_thumb_" in k]
        self.retry, self.n_retry = None, 0
        c = fixture_const(ctx, self.obj) or {}
        self.yB = (-np.asarray((c.get("mount") or {}).get("front_normal_world", [0.0, -1.0, 0.0]), float)
                   if c else None)
        self.guide, self.guide_applied = 0.0, 0.0
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.shape.efforts.get(c, 0.05))

    def _begin_close(self, ctx, why: str, g: dict) -> None:
        self.phase, self.t_close = "close", ctx.t
        drv = ArmDriver.of(ctx, self.side)
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="close", why=why,
                 seek_mm=round(drv.seek * 1e3, 1), segs={k: round(v, 2) for k, v in g.items()})

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        track_done = t >= drv.track.t_end - 0.05
        drv.homing = self.phase == "seek"
        drv.homing_mask = None
        if self.T.get("homing_no_face", True) and self.yB is not None and self.phase == "seek":
            # integrate the wrist error only within the face plane: a hand held off by the bar / the thumb along the
            # face normal is not driven onto it by a growing integral (v1: the thumb took 20-40 N during the seek)
            m_ = np.abs(np.cross(self.yB, np.cross(self.yB, np.eye(3))).diagonal())       # 1 - yB_i^2 per axis
            drv.homing_mask = np.clip(1.0 - self.yB ** 2, 0.0, 1.0)
        if self.phase == "seek" and self.retry is not None:
            # a felt correction in progress: back up along the seek, step toward the face / the user, then seek again
            r = self.retry
            u = min(1.0, (t - r["t0"]) / 0.3)
            drv.seek = r["seek0"] - M.minjerk(u) * r["up"]
            drv.press = r["press0"] + M.minjerk(u) * r["shift"]
            if u >= 1.0:
                self.retry = None
        elif self.phase == "seek":
            col = g.get("index", 0.0) + g.get("middle", 0.0)
            c = fixture_const(ctx, self.obj) or {}
            mount = [e for e in (c.get("moving", {}).get("entity"), (c.get("mount") or {}).get("entity")) if e and e != self.obj]
            face = sum(sum(hand_forces_any(ctx, s, e).values()) for e in mount)
            yB = None
            if c:
                yB = -np.asarray((c.get("mount") or {}).get("front_normal_world", [0.0, -1.0, 0.0]), float)
            n_retry = int(self.T.get("seek_retries", 3))
            if (col >= self.T.get("block_N", 3.0) and drv.seek < 0.8 * self.seek_target and yB is not None
                    and self.n_retry < n_retry):
                # the finger columns landed on the bar's top instead of passing behind it (people feel this and
                # shift): back up 8 mm, step `seek_shift` toward the face, seek again
                self.n_retry += 1
                self.retry = {"t0": t, "seek0": drv.seek, "up": min(drv.seek, 0.008), "press0": drv.press.copy(),
                              "shift": float(self.T.get("seek_shift", 0.003)) * yB}
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="seek_retry", why="column_on_bar", n=self.n_retry,
                         seek_mm=round(drv.seek * 1e3, 1), segs={k: round(v, 2) for k, v in g.items()})
            elif (face >= self.T.get("face_N", 1.0) and drv.seek < 0.8 * self.seek_target and yB is not None
                  and self.n_retry < n_retry):
                self.n_retry += 1                           # the columns met the face: step back toward the user
                self.retry = {"t0": t, "seek0": drv.seek, "up": min(drv.seek, 0.004), "press0": drv.press.copy(),
                              "shift": -float(self.T.get("seek_shift", 0.003)) * yB}
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="seek_retry", why="face", n=self.n_retry,
                         seek_mm=round(drv.seek * 1e3, 1), face=round(face, 2))
            elif col >= self.T.get("block_N", 3.0) and drv.seek > 0.002:
                self._begin_close(ctx, "column_blocked", g)
            elif drv.seek > 0.5 * self.seek_target and (face >= self.T.get("face_N", 1.0)
                                                        or g.get("thumb", 0.0) >= self.T.get("thumb_stop_N", 3.0)):
                self._begin_close(ctx, "face" if face >= self.T.get("face_N", 1.0) else "thumb", {**g, "face": face})
            elif track_done:
                if drv.seek < self.seek_target:
                    drv.seek = min(self.seek_target, drv.seek + self.T["seek_mm_s"] * 1e-3 * ctx.dt)
                else:
                    self._begin_close(ctx, "seated", g)
            if self.phase == "seek" and t - self.t0 > self.T.get("seek_timeout_s", 3.0):
                self._begin_close(ctx, "seek_timeout", g)
        if self.phase in ("seek", "close") and self.T.get("thumb_role", "guide") == "guide" and self.yB is not None:
            # the thumb as a light locator: while it presses the bar's near side above thumb_guide_N, the commanded wrist
            # gives way toward the user (and back when it is light), so the arm does not drive the hand onto the thumb
            Ft = g.get("thumb", 0.0)
            dv = self.T["thumb_guide_k"] * (Ft - self.T["thumb_guide_N"]) * ctx.dt
            self.guide = float(np.clip(self.guide + dv, 0.0, self.T["thumb_guide_max"]))
            drv.press = drv.press + (self.guide - self.guide_applied) * (-self.yB)
            self.guide_applied = self.guide
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.T["stiff_arm"])
        if self.phase == "seek":
            write(ctx, blend(self.q_from, self.shape.at(0.0), M.minjerk((t - self.t0) / 0.25)))
            return Status.RUNNING
        u = (t - self.t_close) / self.T["close_T"]
        a_end = 1.0 + float(self.T["close_squeeze"])
        q = self.shape.at(a_end * min(1.0, u))
        wt = M.minjerk((u - 0.5) / 0.5)
        q0, q1 = self.shape.at(0.0), self.shape.at(1.0)
        for k in self.thumb:
            if k in q0 and k in q1:
                q[k] = q0[k] + wt * (q1[k] - q0[k])
        write(ctx, q)
        g3 = _hand_seg_forces(ctx, s, self.obj, 0.3)
        n3 = sum(f in g3 for f in SEG)
        if n3 >= int(self.T.get("min_long", 2)) and u >= 1.0:
            self.held_since = t if self.held_since is None else self.held_since
        else:
            self.held_since = None
        if self.held_since is not None and t - self.held_since >= 0.15:
            ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
            p_h, R_h = link_pose(ctx, hand_link(s))
            p_o, R_o = obj_pose(ctx, self.obj)
            ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped",
                     contacts={k: round(v, 2) for k, v in g.items()})
            return Status.DONE
        if u > 1.0 and t - self.t_close > self.T["close_T"] + 1.0:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp",
                     contacts={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class HandleHold(Skill):
    """Keep the hook / wrap on a handle: the squeezed posture at the holding effort (the effort caps the force: the
    fingers stop on the handle); logs the hand's normal force on the handle 10 x per second. FAILED when fewer than
    two long fingers touch the handle for `lose_s`. Never DONE by itself (the plan's `until`)."""
    name = "handle_hold"

    def __init__(self, side: str, obj: str, shape: HandShape, T: dict, lose_s: float = 0.25):
        self.side, self.obj, self.shape, self.T, self.lose_s = side, obj, shape, dict(T), lose_s
        self.claims = (f"{side}_hand",)

    def start(self, ctx):
        self.names = hand_actuators(ctx, self.side)
        self.q_from = commanded(ctx, self.names)
        self.t0, self.lost, self.n = ctx.t, None, 0

    def step(self, ctx):
        s, t = self.side, ctx.t
        q1 = self.shape.at(1.0 + float(self.T["hold_squeeze"]))
        k = f"{s}_thumb_cmc_abd"
        if k in q1:                                      # the thumb rests on the bar, it does not squeeze it
            q1[k] = self.shape.at(1.0)[k] - math.radians(float(self.T["thumb_hold_open_deg"]))
            for j in ("thumb_cmc_flex", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex"):
                if f"{s}_{j}" in q1:
                    q1[f"{s}_{j}"] = self.shape.at(1.0)[f"{s}_{j}"]
        write(ctx, blend(self.q_from, q1, M.minjerk((t - self.t0) / 0.3)))
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.T["effort_hold"] if c.split("_")[1] in SEG else self.T["effort_thumb"])
        g = _hand_seg_forces(ctx, s, self.obj, 0.2)
        nf = sum(f in g for f in SEG)
        self.lost = (t if self.lost is None else self.lost) if nf < 2 else None
        self.n += 1
        if self.n % 6 == 1:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F=round(sum(g.values()), 2),
                     segs={k: round(v, 2) for k, v in g.items()},
                     q=round(joint_q(ctx, self.obj), 4) if fixture_const(ctx, self.obj) else None)
        if self.lost is not None and t - self.lost >= self.lose_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost", segs={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class Actuate(Skill):
    """Move a held fixture handle along its joint to q_target (m / rad) and keep it there `hold_T` s: the handle frame
    is the arm driver's object (reach.ArmDriver object mode: the commanded wrist at the start anchors the hand-handle
    transform, the handle's track maps to the wrist, its measured error is integrated). The path follows the joint
    (fixtures.handle_pose_at: straight for a slide, the arc about the pivot for a hinge, as `segs` overlapping
    sub-segments re-timed as one minimum-jerk movement). DONE when |q - q_target| <= tol for 0.1 s after the movement
    (and hold_T); FAILED 2 s after the movement's end if not there."""
    name = "actuate"

    def __init__(self, side: str, obj: str, q_target, T: dict, hold_T: float = 0.0, trunk: bool = True,
                 timeout_s: float = 10.0):
        self.side, self.obj, self.q_target, self.T, self.hold_T = side, obj, q_target, dict(T), hold_T
        self.trunk, self.timeout_s = trunk, timeout_s
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.t_expected_end = None

    def start(self, ctx):
        from hoigenbench.sim.objects.fixtures import handle_pose_at
        from hoigenbench.skills.transport import _arm_setup
        c = fixture_const(ctx, self.obj)
        j = c["joint"]
        self.c, self.j = c, j
        qt = self.q_target(ctx) if callable(self.q_target) else float(self.q_target)
        lo, hi = j["range"]
        self.qt = float(np.clip(qt, lo, hi))
        if _fresh_on(self.T, self.c):                # anchor the hand-handle relation afresh (see TUNE),
            # after the first Actuate on this handle only: the open continues the grasp's capture (its seat / press
            # offsets, which the open needs)
            if ctx.blackboard.get(f"hx3_actuated_{self.obj}"):
                ArmDriver.of(ctx, self.side).obj = None
            ctx.blackboard[f"hx3_actuated_{self.obj}"] = True
        drv, tr = _arm_setup(ctx, self.side, self.obj, self.trunk, self)
        # the handle can only move along its joint: an integral of its full pose error winds up in the constrained
        # directions (dev runs t1 seeds 2 / 4: the hand rose 5 cm off the bar while pulling). The error is corrected in
        # joint space instead (step: correction segments along the joint path)
        drv.integrate = False
        q0 = joint_q(ctx, self.obj)
        self.q0 = q0
        p_m, R_m = obj_pose(ctx, self.obj)
        p_n, R_n = handle_pose_at(c, q0)           # the nominal pose at the measured q: the path is relative to it
        T = self.T
        hinge = j["type"] == "hinge"
        # opt-in (actuate_rot_point: callable ctx -> a world point held by the hand; with actuate_rot_frac): that
        # point, not the handle frame's origin, follows the hinge's arc while the hand turns by the fraction (the capture
        # anchor maps the handle frame's rotation to the wrist, so a partial rotation of the frame otherwise moves a
        # grip 10 cm from the origin off the arc by ~(1 - frac) x angle x 10 cm)
        self._rot_pt = None
        rp = T.get("actuate_rot_point")
        if rp is None and T.get("actuate_rot_frac") is not None:
            # after a paired held-out check (door_lever 101-120 R+L at rot_frac 0.5: 10/40 alone, 9/40 paired; the door
            # rig ignores rot_frac): a fraction pairs with the grip centre; "origin" = the handle frame's origin
            rp = "contacts"
        if hinge and T.get("actuate_rot_frac") is not None and rp not in (None, "origin"):
            # opt-in: "contacts" = the hand's contact points on the handle, force-weighted (the hand link without
            # contacts): the grip centre for any grasp
            pt = _hand_contact_centroid(ctx, self.side, self.obj) if rp == "contacts" else rp(ctx)
            self._rot_pt = (np.asarray(pt, float), np.asarray(drv.cap[0], float), np.asarray(drv.cap[1], float))
        if hinge:
            r = float(np.linalg.norm(np.cross(np.asarray(p_n) - np.asarray(j["pivot_world"]), np.asarray(j["axis_world"]))))
            dist = abs(self.qt - q0) * max(r, 0.03)
            # mean angular speed of doors (jain2010), not the drawers' linear speed (v1 used 0.14 m/s at the handle:
            # 1.1 s for 30 deg; the door then lost the hook at 10-21 deg)
            if c.get("fixture") == "cabinet_door":
                Tm = max(T["actuate_min_T"], abs(self.qt - q0) * T["actuate_hinge_T_per_rad"])
            else:                                           # levers / knobs: no source; v1's rule
                Tm = max(T["actuate_min_T"], dist / T["actuate_v"], abs(self.qt - q0) * T["actuate_hinge_T_per_rad_v1"])
            n = max(2, int(T["actuate_segs"]))
        else:
            dist = abs(self.qt - q0)
            Tm = max(T["actuate_min_T"], dist / T["actuate_v"])
            n = 1
        t0 = ctx.t
        self.tol = T["tol_slide"] if not hinge else math.radians(T["tol_hinge_deg"])
        self.servo = self._servo_on()
        if self.servo:                                  # closed loop on the measured joint displacement
            self._servo_start(ctx, drv, q0, Tm, p_m, R_m, p_n, R_n)
            return
        for i in range(1, n + 1):
            qi = q0 + (self.qt - q0) * i / n
            p_i, R_i = handle_pose_at(c, qi)
            # the measured pose carried along the nominal path's increments (a hand-handle offset stays as it is)
            dR = R_i @ R_n.T
            p_goal = p_m + (p_i - p_n) + (dR - np.eye(3)) @ (p_m - p_n) if hinge else p_m + (p_i - p_n)
            R_goal = dR @ R_m
            if hinge and self.T.get("actuate_rot_frac") is not None:
                # opt-in: the hand follows only this fraction of the handle's rotation (the grip rolls on the bar;
                # people lift a faucet lever without pitching the wrist 25 deg); the handle frame's origin keeps the arc
                R_goal = _slerp_R(R_m, R_goal, float(self.T["actuate_rot_frac"]))
                if self._rot_pt is not None:
                    c0, p_o0, R_o0 = self._rot_pt
                    piv = np.asarray(j["pivot_world"], float)
                    p_goal = piv + dR @ (c0 - piv) - (R_goal @ R_o0.T) @ (c0 - p_o0)
            tr.add(t0 + (i - 1) * Tm / n, 2.0 * Tm / n if n > 1 else Tm, p=p_goal, R=R_goal, label=f"actuate{i}")
        if n > 1:
            tr.retime(t0, tr.t_end, profile="minjerk")
        self.t_end = tr.t_end
        self.t_expected_end = self.t_end + self.hold_T
        self.n_corr, self.t_corr = 0, None
        self.tol = T["tol_slide"] if not hinge else math.radians(T["tol_hinge_deg"])
        self.t_ok = None
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="plan", q0=round(q0, 4), q_target=round(self.qt, 4),
                 T=round(self.t_end - t0, 3), segs=n)

    # ---- the joint servo (opt-in per fixture class: TUNE actuate_servo / actuate_servo_fixtures) ----------------
    # The handle's commanded pose is recomputed every tick from the MEASURED joint displacement q (obs extra <name>_q):
    # q_cmd = q + the lead toward a reference profile q_ref(tau) (min-jerk from q0 to the target over Tm, Jain's door
    # speed), the lead capped at L m at the handle. The profile's own clock tau stops while the handle lags the profile
    # by more than the cap (the door held by its catch: the hand waits for it instead of running ahead; v2's open-loop
    # path ran 0.5 rad ahead), and jumps to the handle when the handle is ahead (a door the catch released coasts: the
    # hand goes with it, it is never dragged back to the old timing). While the cap binds and the handle does not move,
    # L ramps (servo_ramp_mps: the pull builds up until the catch lets go, up to servo_lead_max_m); once the handle
    # moves it relaxes to servo_lead_m. After the profile the command is the target + a bias b that integrates the
    # remaining joint error (clipped to the cap): no stacked corrections. At the start the arm's push / pull along the
    # joint's direction at the handle (commanded minus measured wrist, e.g. the seat's press into the face) is removed,
    # so the lead is the only pull. The hand-handle relation is the capture's (no drift feedback: the re-anchoring was
    # positive feedback). All numbers chosen (no source for a person's lead or force-build-up rate on a catch).
    def _servo_on(self) -> bool:
        v = self.T.get("actuate_servo", "auto")
        if v == "auto":
            return self.c.get("fixture") in tuple(self.T.get("actuate_servo_fixtures") or ())
        return bool(v)

    def _servo_pose(self, q: float):
        from hoigenbench.sim.objects.fixtures import handle_pose_at
        p_m, R_m, p_n, R_n = self.sv_ref
        p_i, R_i = handle_pose_at(self.c, q)
        dR = R_i @ R_n.T
        if self.j["type"] == "hinge":
            return p_i + dR @ (p_m - p_n), dR @ R_m
        return p_m + (p_i - p_n), R_m

    def _servo_dir(self, ctx) -> np.ndarray:
        """Unit direction of the handle's motion along the joint (increasing q) at its measured pose."""
        ax = np.asarray(self.j["axis_world"], float)
        if self.j["type"] == "slide":
            a = ax
        else:
            v = np.asarray(_hobj(ctx, self.obj).pos if _adapt_spec(ctx, self.obj) is not None
                           else obj_pose(ctx, self.obj)[0], float) - np.asarray(self.j["pivot_world"], float)
            a = np.cross(ax, v)
        return a / max(float(np.linalg.norm(a)), 1e-9)

    def _servo_start(self, ctx, drv, q0, Tm, p_m, R_m, p_n, R_n) -> None:
        T = self.T
        j = self.j
        self.sv_ref = (np.asarray(p_m, float), np.asarray(R_m, float), np.asarray(p_n, float), np.asarray(R_n, float))
        self.sv_sgn = 1.0 if self.qt >= q0 else -1.0
        if j["type"] == "hinge":
            v = np.asarray(p_n, float) - np.asarray(j["pivot_world"], float)
            ax = np.asarray(j["axis_world"], float)
            self.sv_r = max(float(np.linalg.norm(v - ax * float(v @ ax))), 0.03)
        else:
            self.sv_r = 1.0
        self.sv_T = float(Tm)
        self.sv_u = np.linspace(0.0, 1.0, 401)
        self.sv_prog = abs(self.qt - q0) * np.array([M.minjerk(float(u)) for u in self.sv_u])   # progress along the profile
        self.sv_tau, self.sv_L, self.sv_b = 0.0, float(T["servo_lead_m"]), 0.0
        self.sv_q_prev, self.sv_v, self.sv_t0 = q0, 0.0, ctx.t
        self.sv_n_ramp, self.sv_Lmax_seen = 0, self.sv_L
        # the commanded displacement q_c is continuous across Actuate steps on the same capture (the close starts where
        # the open's command left off: restarting it at the measured q dropped the arm's pull at once (seed 3: the
        # door slammed shut at 0.85 m/s)); a fresh capture starts it at the measured q (the grasp's command, unchanged)
        prev = ctx.blackboard.get(f"servo_qc_{self.obj}")
        fresh = getattr(drv, "_k3_cap_id", None) != id(drv.cap)
        self.sv_qc = float(prev[1]) if (prev is not None and not fresh and ctx.t - float(prev[0]) < 0.5) else float(q0)
        drv._k3_cap_id = id(drv.cap)
        # the handle frame the servo commands: relative to the capture's pose (p_m, R_m above are this step's measured
        # pose; on a kept capture the command must continue from the capture's own reference)
        if not fresh and getattr(drv, "_k3_ref", None) is not None:
            self.sv_ref = drv._k3_ref
        drv._k3_ref = self.sv_ref
        unl = None
        if float(T.get("servo_unload", 0.0)) > 0 and drv.wrist_cmd is not None and drv.cap is not None and fresh:
            a = self._servo_dir(ctx)
            pc = drv.wrist_cmd[0]
            pm = link_pose(ctx, hand_link(self.side))[0]
            dpar = float((pc - pm) @ a) * float(T.get("servo_unload", 1.0))
            p_o0, R_o0, p_w0, R_w0 = drv.cap
            drv.cap = (p_o0, R_o0, p_w0 - dpar * a, R_w0)
            drv._k3_cap_id = id(drv.cap)
            unl = round(dpar * 1e3, 1)
        p, R = self._servo_pose(self.sv_qc)
        drv.track = M.PoseTrack(p, R)
        self.t_end = ctx.t + self.sv_T
        self.t_expected_end = self.t_end + self.hold_T
        self.n_corr, self.t_corr, self.t_ok = 0, None, None
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="plan", q0=round(q0, 4), q_target=round(self.qt, 4),
                 T=round(self.sv_T, 3), servo=True, r=round(self.sv_r, 4), unload_mm=unl, qc0=round(self.sv_qc, 4),
                 fresh=bool(fresh))

    def _servo_step(self, ctx, drv, q: float) -> Status:
        T, dt, sg, r = self.T, ctx.dt, self.sv_sgn, self.sv_r
        v_raw = (q - self.sv_q_prev) / max(dt, 1e-6)
        self.sv_v += (v_raw - self.sv_v) * min(1.0, dt / 0.05)
        self.sv_q_prev = q
        moving = sg * self.sv_v * r > float(T["servo_move_mps"])
        prog = sg * (q - self.q0)
        done_prof = self.sv_tau >= self.sv_T
        if not done_prof:                               # the handle ahead of the profile: its clock jumps to it
            # (to servo_brake_m behind it: the command then trails a handle that runs ahead, so the hand holds it back,
            # as people do with a door the catch released or that swings shut; before, the close ran at 0.3 m/s when the
            # clock jumped right to the door and the command chased it)
            k = int(np.searchsorted(self.sv_prog, prog - float(T["servo_brake_m"]) / r))
            self.sv_tau = max(self.sv_tau, float(self.sv_u[min(k, len(self.sv_u) - 1)]) * self.sv_T)
            done_prof = self.sv_tau >= self.sv_T
        if done_prof:
            q_goal = self.qt + sg * self.sv_b
        else:
            q_goal = self.q0 + sg * float(np.interp(self.sv_tau / self.sv_T, self.sv_u, self.sv_prog))
        L_ang = self.sv_L / r
        gap = sg * (q_goal - q)
        capped = gap > L_ang
        if not done_prof and not capped:
            self.sv_tau = min(self.sv_T, self.sv_tau + dt)
        # the pull builds up only to break the handle away (a catch, static friction: the handle has not yet moved
        # servo_breakaway_m from where it started); once it has, the lead stays at servo_lead_m (seed 135: a lead
        # ramped to 44 mm at the end of the arc made the grip slip and the door slammed back)
        broke = abs(q - self.q0) * r > float(T["servo_breakaway_m"])
        self.sv_broke = getattr(self, "sv_broke", False) or broke
        if capped and not moving and not self.sv_broke:
            self.sv_L = min(float(T["servo_lead_max_m"]), self.sv_L + float(T["servo_ramp_mps"]) * dt)
            self.sv_n_ramp += 1
        else:
            self.sv_L += (float(T["servo_lead_m"]) - self.sv_L) * min(1.0, dt / float(T["servo_relax_s"]))
        self.sv_Lmax_seen = max(self.sv_Lmax_seen, self.sv_L)
        if done_prof:                                   # the remaining error integrated into the end bias (bounded)
            e = sg * (self.qt - q)
            if abs(e) > 0.5 * self.tol:
                self.sv_b = float(np.clip(self.sv_b + float(T["servo_ki"]) * e * dt, -L_ang, float(T["servo_lead_max_m"]) / r))
        q_des = q + sg * float(np.clip(gap, -L_ang, L_ang))
        vmax = float(T["servo_vmax_mps"]) / r
        self.sv_qc += float(np.clip(q_des - self.sv_qc, -vmax * dt, vmax * dt))
        lo, hi = self.j["range"]
        self.sv_qc = float(np.clip(self.sv_qc, lo, hi))
        ctx.blackboard[f"servo_qc_{self.obj}"] = (ctx.t, self.sv_qc)
        if not hasattr(self, "sv_pull"):                # pulling the bar out from its face (a door opening) or pushing it
            out = -bar_frame(ctx, self.obj)[1][:, 1]
            self.sv_pull = float(sg * self._servo_dir(ctx) @ out) > 0.3
        ctx.blackboard[f"handle_pull_{self.obj}"] = self.sv_pull
        p, R = self._servo_pose(self.sv_qc)
        drv.track = M.PoseTrack(p, R)
        if ctx.t - getattr(self, "_t_sv", -1.0) >= 0.1 - 1e-9:
            self._t_sv = ctx.t
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="servo", q=round(q, 4), q_cmd=round(self.sv_qc, 4),
                     tau=round(self.sv_tau, 3), L_mm=round(self.sv_L * 1e3, 1), b=round(self.sv_b, 4), capped=bool(capped),
                     v_mps=round(self.sv_v * r, 3))
        if not done_prof:
            return Status.RUNNING
        ok = abs(q - self.qt) <= self.tol
        self.t_ok = (ctx.t if self.t_ok is None else self.t_ok) if ok else None
        if self.t_ok is not None and ctx.t - self.t_ok >= max(0.1, self.hold_T):
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="arrived", q=round(q, 4),
                     err=round(q - self.qt, 4), servo=True, L_max_mm=round(self.sv_Lmax_seen * 1e3, 1),
                     ramp_s=round(self.sv_n_ramp * dt, 2), T_s=round(ctx.t - self.sv_t0, 2))
            return Status.DONE
        if ctx.t - self.sv_t0 > self.sv_T + float(T["servo_extra_s"]) + self.hold_T:
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="not_arrived", q=round(q, 4),
                     err=round(q - self.qt, 4), servo=True, L_mm=round(self.sv_L * 1e3, 1), b=round(self.sv_b, 4))
            return Status.FAILED
        return Status.RUNNING

    def _trace(self, ctx, drv, q: float) -> None:
        """Diagnostics (every 0.1 s, event "act_trace"): the handle frame's commanded pose (the driver's object
        track) vs the measured one (position mm, angle deg), the joint displacement the track implies vs the measured
        one, the commanded wrist vs the measured wrist (the arm's tracking), and the hand's drift relative to the handle
        since the start (mm, deg: the grip slipping / rolling on the handle)."""
        if ctx.t - getattr(self, "_t_tr", -1.0) < 0.1 - 1e-9:
            return
        self._t_tr = ctx.t
        try:
            from hoigenbench.sim.objects.fixtures import joint_q_from_pose
            pc, Rc = drv.track.at(ctx.t)
            pm, Rm = obj_pose(ctx, self.obj)
            ph, Rh = link_pose(ctx, hand_link(self.side))
            rel = (Rm.T @ (ph - pm), Rm.T @ Rh)
            if not hasattr(self, "_rel0"):
                self._rel0 = rel
            q_cmd = joint_q_from_pose(self.c, pc) if self.j["type"] == "slide" else None
            if self.j["type"] == "hinge":
                piv, ax = np.asarray(self.j["pivot_world"], float), np.asarray(self.j["axis_world"], float)
                p0n = np.asarray(self.c["handle_pose0"]["pos"], float)
                a_, b_ = p0n - piv, pc - piv
                a_, b_ = a_ - ax * float(a_ @ ax), b_ - ax * float(b_ @ ax)
                q_cmd = math.atan2(float(np.cross(a_, b_) @ ax), float(a_ @ b_))
            wc = drv.wrist_cmd[0] if drv.wrist_cmd is not None else ph
            ext = {}
            if getattr(self, "servo", False):           # the wrist error along the motion / vertical, the arm's lag
                a = self._servo_dir(ctx)
                ew = wc - ph
                ext["ew_mot_mm"] = round(float(ew @ a) * 1e3, 1)
                ext["ew_z_mm"] = round(float(ew[2]) * 1e3, 1)
                J = list(ctx.info["joint_names"])
                qp = np.asarray(ctx.obs["qpos"], float)
                lag = {}
                for k, i in ctx.cmd.index.items():
                    if k.startswith(self.side + "_") and k in J and not any(f in k for f in ("thumb", "index", "middle",
                                                                                              "ring", "little", "pinky")):
                        lag[k[2:]] = round(math.degrees(float(ctx.cmd.targets[i]) - float(qp[J.index(k)])), 1)
                ext["lag_deg"] = dict(sorted(lag.items(), key=lambda kv: -abs(kv[1]))[:3])
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="act_trace", **ext,
                     e_obj_mm=round(float(np.linalg.norm(pc - pm)) * 1e3, 1), e_obj_deg=round(angle_deg(Rc, Rm), 1),
                     q=round(q, 4), q_cmd=round(float(q_cmd), 4), e_wrist_mm=round(float(np.linalg.norm(wc - ph)) * 1e3, 1),
                     drift_mm=round(float(np.linalg.norm(rel[0] - self._rel0[0])) * 1e3, 1),
                     drift_deg=round(angle_deg(rel[1], self._rel0[1]), 1),
                     ik_mm=round(float(drv.ik.pos_err_m) * 1e3, 1) if drv.ik is not None else None)
        except Exception as e:                           # noqa: BLE001  (diagnostics never break the skill)
            ctx.mark(skill=self.name, event="act_trace_error", err=repr(e)[:120])

    def _reanchor(self, ctx, drv) -> None:
        """Opt-in `actuate_reanchor` (only a hinge whose axis is parallel to the bar, e.g. a cabinet door's vertical
        bar: the wrap may turn round it): when the measured hand has turned / slid on the handle by more than
        `actuate_reanchor_mm` / `_deg` since the last anchor, the commanded wrist-handle relation (ArmDriver's capture)
        takes the same change, so the command follows the grip the hand actually has instead of running ahead of it
        (the hand lagged and turned 5-10 deg on the bar, the end corrections then commanded the door up to
        0.5 rad ahead and the per-tick IK lost the arm). The arm's lag offset at the capture is kept."""
        if drv.mode != "object" or drv.cap is None or self.j["type"] != "hinge":
            return
        zb = obj_pose(ctx, self.obj)[1][:, 2]
        if abs(float(zb @ np.asarray(self.j["axis_world"], float))) < 0.9:
            return
        pm, Rm = obj_pose(ctx, self.obj)
        ph, Rh = link_pose(ctx, hand_link(self.side))
        rel_p, rel_R = Rm.T @ (ph - pm), Rm.T @ Rh
        if not hasattr(self, "_ra0"):
            self._ra0, self.n_reanchor = (rel_p, rel_R), 0
            return
        dp = float(np.linalg.norm(rel_p - self._ra0[0]))
        dR = angle_deg(rel_R, self._ra0[1])
        if dp < float(self.T["actuate_reanchor_mm"]) * 1e-3 and dR < float(self.T["actuate_reanchor_deg"]):
            return
        p_o0, R_o0, p_w0, R_w0 = drv.cap
        cp, cR = R_o0.T @ (p_w0 - p_o0), R_o0.T @ R_w0
        cp = cp + (rel_p - self._ra0[0])
        cR = (rel_R @ self._ra0[1].T) @ cR
        drv.cap = (p_o0, R_o0, p_o0 + R_o0 @ cp, R_o0 @ cR)
        self._ra0 = (rel_p, rel_R)
        self.n_reanchor += 1
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="reanchor", n=self.n_reanchor,
                 dp_mm=round(dp * 1e3, 1), dR_deg=round(dR, 1), q=round(joint_q(ctx, self.obj), 4))

    def _at_stop(self) -> bool:
        lo, hi = self.j["range"]
        return min(abs(self.qt - lo), abs(self.qt - hi)) <= 1e-6

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        if getattr(self, "servo", False):              # the joint servo sets the handle command, then the arm moves
            q = joint_q(ctx, self.obj)
            st = self._servo_step(ctx, drv, q)
            drv.update(ctx)
            ctx.cmd.stiff(f"{self.side}_arm", self.T["stiff_arm"])
            self._trace(ctx, drv, q)
            return st
        drv.update(ctx)
        ctx.cmd.stiff(f"{self.side}_arm", self.T["stiff_arm"])
        q = joint_q(ctx, self.obj)
        self._trace(ctx, drv, q)
        if self.T.get("actuate_reanchor"):
            self._reanchor(ctx, drv)
        if ctx.t < self.t_end:
            return Status.RUNNING
        ok = abs(q - self.qt) <= self.tol
        if not ok and self.n_corr < 4 and (self.t_corr is None or ctx.t - self.t_corr > 0.35):
            # the arm lagged (friction, sag): move the commanded path on by the remaining joint error, blended
            from hoigenbench.sim.objects.fixtures import handle_pose_at
            e = self.qt - q
            pa, Ra = handle_pose_at(self.c, q)
            pb, Rb = handle_pose_at(self.c, q + e)
            dR = Rb @ Ra.T
            p_end, R_end = drv.track.p_end, drv.track.R_end
            c = np.asarray(self.j.get("pivot_world", pa), float)
            if self.j["type"] == "hinge":
                p_new = c + dR @ (p_end - c)
            else:
                p_new = p_end + (pb - pa)
            if self.T.get("actuate_corr_clip") and self.j["type"] == "hinge" and self._at_stop():
                # opt-in: the path already ends at the joint's stop, so a correction (relative to the track's end)
                # would command past the range (faucet: four stacked corrections commanded 2.2 rad on a 0.44 rad
                # lever while the grip slid): wait for the handle or time out instead
                self.n_corr, self.t_corr = 4, ctx.t
                return Status.RUNNING
            R_new = dR @ R_end
            if self.j["type"] == "hinge" and self.T.get("actuate_rot_frac") is not None:
                R_new = _slerp_R(R_end, R_new, float(self.T["actuate_rot_frac"]))
                if getattr(self, "_rot_pt", None) is not None:         # opt-in: the held point keeps the arc
                    c0, p_o0, R_o0 = self._rot_pt
                    G_end = p_end + (R_end @ R_o0.T) @ (c0 - p_o0)
                    p_new = c + dR @ (G_end - c) - (R_new @ R_o0.T) @ (c0 - p_o0)
            drv.track.add(ctx.t, 0.35, p=p_new, R=R_new, label="actuate_corr")
            self.n_corr += 1
            self.t_corr = ctx.t
            self.t_end = max(self.t_end, ctx.t + 0.35)
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="correct", err=round(e, 4), n=self.n_corr)
            return Status.RUNNING
        self.t_ok = (ctx.t if self.t_ok is None else self.t_ok) if ok else None
        if self.t_ok is not None and ctx.t - self.t_ok >= max(0.1, self.hold_T):
            unl = None
            if self.T.get("actuate_unload") and self._at_stop():
                unl = unload_push(ctx, self.side, self.obj)    # opt-in: stop pressing the handle into its stop
            ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="arrived", q=round(q, 4),
                     err=round(q - self.qt, 4), unload_mm=unl)
            return Status.DONE
        if ctx.t > self.t_end + 2.0 + self.hold_T:
            return self._not_arrived(ctx, drv, q)
        return Status.RUNNING

    def _not_arrived(self, ctx, drv, q: float) -> Status:
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="not_arrived", q=round(q, 4),
                 err=round(q - self.qt, 4), integral_mm=[round(float(x) * 1e3, 1) for x in drv.off_p])
        return Status.FAILED


def unload_push(ctx, side: str, obj: str) -> float | None:
    """Opt-in: the arm stops pushing / pulling the handle along its joint: the commanded wrist is moved to the
    measured one along the joint's direction at the handle (a slide's axis; a hinge's tangent), the rest of the command
    (the gravity sag it compensates) kept, and the arm holds that pose in wrist mode. A handle driven into its end stop
    otherwise keeps the arm's spring loaded on it (the push back into the drawer's stop: thumb 25-38 N). Returns
    the removed offset (mm) or None."""
    c = fixture_const(ctx, obj)
    drv = ArmDriver.of(ctx, side)
    if c is None or drv.wrist_cmd is None:
        return None
    j = c["joint"]
    ax = np.asarray(j["axis_world"], float)
    if j["type"] == "slide":
        a = ax
    else:
        o = _hobj(ctx, obj)
        v = np.asarray(o.pos, float) - np.asarray(j["pivot_world"], float)
        a = np.cross(ax, v)
    a = a / max(float(np.linalg.norm(a)), 1e-9)
    pc, Rc = drv.wrist_cmd
    pm = link_pose(ctx, hand_link(side))[0]
    dpar = float((pc - pm) @ a)
    drv.wrist_cmd = (pc - dpar * a, Rc)
    drv.to_wrist(ctx, rebase=True)
    return round(dpar * 1e3, 1)


class HandleRelease(Skill):
    """Let go of a handle, contact-gated: (1) OPEN with the arm held still (no new wrist motion): the hooking fingers
    uncurl to the open shape, the others curl in (their tips leave the bar's underside), the thumb goes to its clear
    posture, at the effort floor; the hand waits until its normal force on the handle is ~0 (< release_free_N summed
    over its segments for 0.1 s), opening further (every curl to its open end) if it is not after open_T + 0.6 s;
    (2) LIFT straight out of the clearance along the face plane, toward the palm's side of the bar (from the bar's axis
    to the measured wrist, its components along the bar and along the face normal removed), `back` m; (3) AWAY from
    the face. DONE when the hand has been off the handle 0.2 s after the withdrawal. The fixture joint's motion during
    the release is logged (event "release_joint")."""
    name = "handle_release"

    def __init__(self, side: str, obj: str, shape: HandShape, T: dict, open_T: float = 0.4, back: float | None = None,
                 away: float = 0.03, back_T: float = 1.0, timeout_s: float = 5.0):
        self.side, self.obj, self.shape, self.T = side, obj, shape, dict(T)
        self.open_T, self.away, self.back_T, self.timeout_s = open_T, away, back_T, timeout_s
        self.back = float(T.get("release_back", 0.065)) if back is None else float(back)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def _open_posture(self, ctx, wide: bool) -> dict:
        """The hooking fingers back to their contact posture (no squeeze; `wide`: the preshape). Uncurling them further
        swings their middle phalanges into the mount's face (r2a: 30-108 N on the drawer front), so they leave the
        clearance by the lift, not by opening. The others curl in, the thumb goes to its approach posture."""
        s = self.side
        q = dict(self.shape.at(self.T.get("release_a_wide", 0.3) if wide else self.T.get("release_a", 0.6)))
        pre = self.shape.at(0.0)
        # (every long finger the same way: curling the ring / little in swung their middle phalanges down onto the
        # bar's top, where they stayed through the lift: r2f)
        # the thumb out of the way: adducted onto the palm's plane and straightened (MCP / IP extended), so its tip
        # leaves the bar's near side and underside before the lift (in the lift it caught the bar at 9-18 N: r2b / r2c)
        m6 = math.radians(6.0)
        for j, how in (("thumb_cmc_abd", "lo"), ("thumb_cmc_flex", "lo"), ("thumb_mcp_flex", "zero"),
                       ("thumb_ip_flex", "zero")):
            k = f"{s}_{j}"
            if k in q:
                lo, hi = self.shape.lo.get(k, -1.0), self.shape.hi.get(k, 1.0)
                q[k] = lo + m6 if how == "lo" else float(np.clip(0.0, lo + m6, hi - m6))
        return q

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        self.tr = drv.to_wrist(ctx, rebase=True)            # a track with no segments: the arm holds its pose
        drv.trunk = False
        drv.homing = False
        self.names = hand_actuators(ctx, s)
        self.q0 = commanded(ctx, self.names)
        self.q_from = dict(self.q0)
        self.q_to = self._open_posture(ctx, wide=False)
        self.t0 = self.t_blend = ctx.t
        self.phase, self.wide = "open", False
        self.free_since = None
        self.t_back = None
        self.q_joint0 = joint_q(ctx, self.obj) if fixture_const(ctx, self.obj) else None
        self.q_joint_max = 0.0
        floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, floor)

    def _lift(self, ctx) -> None:
        s = self.side
        tr = self.tr
        c = fixture_const(ctx, self.obj)
        out = np.asarray((c or {}).get("mount", {}).get("front_normal_world", [0.0, -1.0, 0.0]), float)
        pw = link_pose(ctx, hand_link(s))[0]
        d = None
        geo = (self.shape.options or {}).get("geo") or {}
        if c is not None and (c.get("handle") or {}).get("type") in ("bar", "lever") and "u2" in geo:
            # against the way the middle phalanges hang (measured hand orientation), within the face plane and
            # perpendicular to the bar: the finger columns slide straight out of the clearance
            p0, RB, _, _ = bar_frame(ctx, self.obj)
            zB = RB[:, 2]
            Rh = link_pose(ctx, hand_link(s))[1]
            v = -(Rh @ np.asarray(geo["u2"], float))
            v = v - zB * float(v @ zB)
            v = v - out * float(v @ out)
            if float(np.linalg.norm(v)) > 1e-6:
                d = v / float(np.linalg.norm(v))
        if d is None:                                       # back out against the approach
            d = -tr.R_end @ np.asarray(self.shape.approach_dir_local, float)
            d /= max(float(np.linalg.norm(d)), 1e-9)
        p1 = tr.p_end + self.back * d
        self.d_lift = d
        self.t_lift0 = ctx.t
        self.t_lift = tr.add(ctx.t, self.back_T, p=p1, label="release_lift")
        # the fingers uncurl WHILE the hand rises: the distal phalanges, curled under the bar, swing out from under it
        # as the columns slide up the clearance (lifting with them curled stalled 28 mm up, the distal pads under the
        # bar: r2h; uncurling first pushed the columns into the face: r2f)
        self.q_from, self.t_blend = commanded(ctx, self.names), ctx.t
        self.q_to = dict(self.shape.at(float(self.T.get("release_a_lift", -0.3))))
        for k, v in self._open_posture(ctx, False).items():
            if "_thumb_" in k:
                self.q_to[k] = v
        self.out = out
        self.t_back = None                                  # the move away from the face waits until the hand is free
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="lift", dir=[round(float(x), 3) for x in d],
                 t_open=round(ctx.t - self.t0, 3), wide=self.wide)

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        T_b = self.open_T if self.phase == "open" else 0.7 * self.back_T
        write(ctx, blend(self.q_from, self.q_to, M.minjerk((t - self.t_blend) / T_b)))
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 0.9)
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        if self.q_joint0 is not None:
            self.q_joint_max = max(self.q_joint_max, abs(joint_q(ctx, self.obj) - self.q_joint0))
        thr = float(self.T.get("release_free_N", 0.3))
        free = F < (thr if self.phase != "open" else float(self.T.get("release_open_N", 1.0)))
        self.free_since = None if not free else (t if self.free_since is None else self.free_since)
        if self.phase == "open":
            settled = t - self.t_blend >= self.open_T
            if settled and self.free_since is not None and t - self.free_since >= 0.1:
                self.phase = "lift"
                self._lift(ctx)
            elif settled and not self.wide and t - self.t_blend >= self.open_T + 0.6:
                self.wide = True                            # still touching: open every curl to its end
                self.q_from, self.q_to, self.t_blend = commanded(ctx, self.names), self._open_posture(ctx, True), t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="open_wide", F=round(F, 2),
                         segs={k: round(v, 2) for k, v in g.items()})
            elif self.wide and settled and t - self.t_blend >= self.open_T + 0.6:
                self.phase = "lift"                         # give up waiting: lift anyway (logged)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="lift_in_contact", F=round(F, 2),
                         segs={k: round(v, 2) for k, v in g.items()})
                self._lift(ctx)
            return Status.RUNNING
        if self.t_back is None and t >= self.t_lift:
            if (self.free_since is not None and t - self.free_since >= 0.1) or t >= self.t_lift + 1.0:
                if self.free_since is None:
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="away_in_contact", F=round(F, 2),
                             segs={k: round(v, 2) for k, v in g.items()})
                tr = self.tr
                # on up (along the lift), not toward the user: anything still under the bar (a thumb tip) would drag
                # the drawer open (r2a-r2i: 15-23 mm); Home then goes up and back itself
                self.t_back = tr.add(t, 0.5 * self.back_T, p=tr.p_end + self.away * self.d_lift, label="release_up")
            return Status.RUNNING
        if self.t_back is not None and t >= self.t_back and self.free_since is not None:
            self.t_expected_end = self.free_since + 0.2
        if self.t_back is not None and t >= self.t_back and self.free_since is not None and t - self.free_since >= 0.2:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="released",
                     joint_motion=None if self.q_joint0 is None else round(self.q_joint_max, 4))
            return Status.DONE
        return Status.RUNNING


class HandleReleaseBackout(Skill):
    """The v1 release (results/grasp/handle/v1: 12 / 20 held-out drawer starts released clean): the fingers ease back to
    the preshape at the effort floor while the wrist backs out along the middle phalanges' axis (measured hand
    orientation) and, over the last 10 % of that, away from the face; DONE when the hand has been off the handle 0.2 s
    after the withdrawal. Not contact-gated: on ~1/3 of starts the still-curled fingers drag the drawer open."""
    name = "handle_release"

    def __init__(self, side: str, obj: str, shape: HandShape, T: dict, open_T: float = 0.3, back: float | None = None,
                 away: float = 0.03, back_T: float = 0.7, timeout_s: float = 4.0):
        self.side, self.obj, self.shape, self.T = side, obj, shape, dict(T)
        self.open_T, self.away, self.back_T, self.timeout_s = open_T, away, back_T, timeout_s
        self.back = float(T.get("release_back", 0.065)) if back is None else float(back)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk = False
        self.names = hand_actuators(ctx, s)
        self.q0 = commanded(ctx, self.names)
        self.t0 = ctx.t
        self.q_rel = dict(self.shape.at(0.0))
        behind = tuple(self.T.get("hook_fingers_behind", ("index", "middle")))
        for f in SEG:
            if f not in behind:
                k = f"{s}_{f}_curl"
                if k in self.q_rel:
                    self.q_rel[k] = min(self.shape.hi.get(k, 3.0), self.shape.at(2.0)[k] + 0.4)
        R0 = tr.R_end
        geo = (self.shape.options or {}).get("geo") or {}
        d_in = R0 @ np.asarray(geo.get("u2", self.shape.approach_dir_local), float)
        c = fixture_const(ctx, self.obj)
        out = np.asarray((c or {}).get("mount", {}).get("front_normal_world", [0.0, -1.0, 0.0]), float)
        p1 = tr.p_end - self.back * d_in
        t1 = tr.add(ctx.t + 0.6 * self.open_T, self.back_T, p=p1, label="release_back")
        self.t_back = tr.add(t1 - 0.1 * self.back_T, 0.6 * self.back_T, p=p1 + self.away * out, label="release_away")
        self.free_since = None
        self.q_joint0 = joint_q(ctx, self.obj) if c else None
        self.q_joint_max = 0.0
        floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, floor)

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, blend(self.q0, self.q_rel, M.minjerk((t - self.t0) / self.open_T)))
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 0.9)
        if self.q_joint0 is not None:
            self.q_joint_max = max(self.q_joint_max, abs(joint_q(ctx, self.obj) - self.q_joint0))
        g = _hand_seg_forces(ctx, s, self.obj, self.T.get("release_free_N", 0.3))
        self.free_since = None if g else (t if self.free_since is None else self.free_since)
        if t >= self.t_back and self.free_since is not None:
            self.t_expected_end = self.free_since + 0.2
        if t >= self.t_back and self.free_since is not None and t - self.free_since >= 0.2:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="released",
                     joint_motion=None if self.q_joint0 is None else round(self.q_joint_max, 4))
            return Status.DONE
        return Status.RUNNING


# ---- the wrap (thumb round the bar) on fixture bars and levers: the power family's wrap machinery, read-only ---------
def fixture_need_N(ctx, name: str) -> float:
    """The force the mechanism needs at the hand's grip now (static: friction, spring, catch at the measured q), N."""
    from hoigenbench.sim.objects.fixtures import model_force
    c = fixture_const(ctx, name)
    j = c["joint"]
    q = joint_q(ctx, name)
    tau = float(j.get("frictionloss", 0.0)) + abs(float(j.get("stiffness", 0.0)) * (q - float(j.get("springref", 0.0))))
    tau += abs(model_force(c.get("model") or {}, q))
    if j["type"] == "slide":
        return tau
    o = _hobj(ctx, name)
    p = o.pos + o.R @ np.asarray((c.get("handle") or {}).get("centre_local", [0, 0, 0]), float)
    ax, piv = np.asarray(j["axis_world"], float), np.asarray(j["pivot_world"], float)
    v = p - piv
    r = float(np.linalg.norm(v - ax * float(v @ ax)))
    return tau / max(r, 0.01)


def _need_N(ctx, name: str, T: dict) -> float:
    """The force the grip must carry now: a fixture's mechanism force at the grip (fixture_need_N); a free object's
    weight plus its planned inertial load, m (g + bw_free_acc), carried by the hand (the hook / wrap round its grip)."""
    if fixture_const(ctx, name) is not None:
        return fixture_need_N(ctx, name)
    fh = ctx.blackboard.get(f"handle_free_{name}") or {}
    m = float(fh.get("mass", ctx.scene.obj(name).mass or 0.3))
    return m * (9.81 + float(T.get("bw_free_acc", 3.0)))


class _BarView:
    """An ObjectView-like stand-in for HandShape.wrist_for: the bar with its axis optionally reversed (the wrap's
    fingers go one way round the axis; reversing it mirrors which side they wrap toward)."""

    def __init__(self, o, flip: bool, L: float):
        self.name = o.name
        self.axis = -np.asarray(o.axis, float) if flip else np.asarray(o.axis, float)
        self.base = (np.asarray(o.pos, float) + np.asarray(o.axis, float) * L) if flip else np.asarray(o.pos, float)


def wrap_shape(ctx, side: str, r: float, L: float):
    """The natural wrap (HandModel.shape("wrap"), validation/grasp_wrap.plan_wrap) solved for a bar of radius r, the
    finger / thumb azimuth targets scaled to the radius (power.wrap_azimuths: a thin bar is wrapped further round,
    Feix 2 small diameter), no table clearance (the bar is not on a table)."""
    from hoigenbench.grasp.families import power as P
    az = P.wrap_azimuths(r)
    return ctx.hands[side].shape("wrap", radius=r, profile=[[0.0, r], [L, r]], height=L, h=L / 2, thumb="body",
                                 thumb_az=round(az["thumb_az"], 2),
                                 plan_kw={"finger_az": tuple(round(x, 2) for x in az["finger_az"]),
                                          "thumb_window": {"thumb_mcp_flex": (-9.0, 35.0), "thumb_ip_flex": (-5.0, 45.0)},
                                          "cmc_margin_deg": 8.0, "table_clear": 0.0})


def choose_wrap(ctx, side: str, name: str, shape, L: float, T: dict) -> tuple[bool, float, float, list]:
    """(flip, az, station, rows): the wrap's side round the bar (palm-contact azimuth) and the axis sense, chosen on
    the private model: reachable, the forearm / wrist nearest mid-range, the open hand at the approach start clear of
    the fixture, a palm facing up penalised (as for the hook)."""
    kin = ctx.kin
    J = list(ctx.info["joint_names"])
    rng = np.asarray(ctx.info["joint_ranges"], float)
    ko = keep_outs(ctx, side, exclude=(name,))
    o = _hobj(ctx, name)
    rows, best = [], None
    from hoigenbench.skills.hand import _frame_from_axis
    c = fixture_const(ctx, name) or {}
    yB = -np.asarray((c.get("mount") or {}).get("front_normal_world", [0.0, -1.0, 0.0]), float)
    for flip in (False, True):
        v = _BarView(o, flip, L)
        Fr = _frame_from_axis(v.axis)
        for az in T["wrap_azs"]:
            # the palm cannot sit between the bar and the mount's face
            d_palm = Fr @ np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0.0])
            if float(d_palm @ yB) > 0.3:
                continue
            for st in T["wrap_stations"]:
                P_ = shape.wrist_for(v, region=(L / 2 + st, az))
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                try:
                    sol = kin.reachable(side, P_, trunk=True, keep_out=ko, w_center=3e-4, margin_deg=4.0, iters=80)
                except Exception as e:                     # noqa: BLE001
                    rows.append({"flip": flip, "az": az, "station": st, "error": repr(e)[:80]})
                    continue
                cost = 0.0
                for k, val in sol.targets.items():
                    if k not in J or not k.startswith(side + "_"):
                        continue
                    lo, hi = rng[J.index(k)]
                    if any(k.endswith(j) for j in ("forearm_pron", "wrist_flex", "wrist_dev")):
                        cost += ((val - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
                    if any(k.endswith(j) for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex",
                                                   "forearm_pron", "wrist_flex", "wrist_dev")):
                        mg = math.degrees(min(val - lo, hi - val))
                        cost += max(0.0, 10.0 - mg) / 10.0
                cost += sum(abs(x) for x in (sol.lean_deg or {}).values()) / 10.0 + 2.0 * abs(st)
                cost += T["w_palm_up"] * max(0.0, float(-P_.R[:, 2] @ np.array([0.0, 0.0, 1.0])))
                cl = None
                if sol.ok and sol.qpos is not None:
                    # the preshaped hand at the approach start (wrap_standoff back along the approach direction)
                    Pb = Pose(P_.p - float(T["wrap_standoff"]) * shape.approach_dir(P_.R), P_.R)
                    kin.sync(ctx.obs["mj_qpos"])
                    kin.set_commanded(ctx.cmd.targets)
                    sb = kin.reachable(side, Pb, trunk=True, keep_out=ko, w_center=3e-4, margin_deg=4.0, iters=60)
                    dist, pair = hand_fixture_clearance(ctx, side, name, sb.qpos, shape.at(0.0))
                    cl = (round(dist * 1e3, 1), pair)
                    cost += T["w_clear"] * max(0.0, T["wrap_clear_tol"] - dist) * 1e3
                key = (0 if sol.ok else 1, round(sol.keepout_violation_m * 1e3), cost)
                rows.append({"flip": flip, "az": az, "station": st, "ok": bool(sol.ok), "err_mm": round(sol.pos_err_m * 1e3, 1),
                             "cost": round(cost, 3), "open_clear": cl})
                if best is None or key < best[0]:
                    best = (key, flip, az, st)
    return best[1], best[2], best[3], rows


class WrapHandleHold(HandleHold):
    """Hold a wrap on a fixture handle with the grip scaled to the need: the long fingers' effort is regulated so the
    hand's total normal force on the handle tracks margin x the force the mechanism needs at the grip
    (fixture_need_N: friction + spring + catch at the measured q; the margin is chosen, `grip_margin`, cf. the 1.25-2
    safety margins people keep on held objects, Westling & Johansson 1984), never under a floor that keeps the wrap
    closed; the posture is the wrap's contact posture + hold_squeeze. FAILED when fewer than two digits touch."""
    name = "wrap_handle_hold"

    def start(self, ctx):
        super().start(ctx)
        self.eff = float(self.T["wrap_effort0"])
        # the effort the closure / preload left on the long fingers is kept (v2 reset it to wrap_effort0: on door
        # seeds 2 / 7 the preload had reached 0.23-0.29, the reset to 0.06 let the catch pull the bar out of the grip)
        hc = self.T.get("hold_eff_carry", "auto")
        if hc == "auto":
            hc = (fixture_const(ctx, self.obj) or {}).get("fixture") in tuple(self.T.get("hold_eff_carry_fixtures") or ())
        if hc:
            e_now = float(ctx.cmd.grip[GRIPS.index(f"{self.side}_index")])
            self.eff = float(np.clip(max(self.eff, e_now), self.T["wrap_effort_min"], self.T["wrap_effort_max"]))

    def _thumb_pull(self, ctx) -> bool:
        """While the arm pulls the bar out from its face (the servo's flag; a cabinet door opening), the thumb in
        front of the bar only encloses it: contact posture, effort floor. Squeezed (v2: >= 0.10) it pressed the bar back
        toward the face at 20-46 N against the fingers' pull (seeds 148 / 150 / 158: the door was pushed back
        and stalled at 17-23 deg)."""
        v = self.T.get("hold_thumb_pull", "auto")
        if v == "auto":
            v = (fixture_const(ctx, self.obj) or {}).get("fixture") in tuple(self.T.get("hold_thumb_pull_fixtures") or ())
        return bool(v) and bool(ctx.blackboard.get(f"handle_pull_{self.obj}", False))

    def step(self, ctx):
        s, t = self.side, ctx.t
        q_h = self.shape.at(1.0 + float(self.T["wrap_hold_squeeze"]))
        pull = self._thumb_pull(ctx)
        if pull:
            # opt-in hold_thumb_pull_a (None = the contact posture a = 1): the thumb backed toward the preshape (a < 1)
            # so it encloses the bar without pressing it back while the arm pulls
            q1 = self.shape.at(float(self.T["hold_thumb_pull_a"]) if self.T.get("hold_thumb_pull_a") is not None else 1.0)
            for k in list(q_h):
                if "_thumb_" in k and k in q1:
                    q_h[k] = q1[k]
            if not getattr(self, "_pull_on", False):    # blend the thumb over 0.3 s when the mode changes
                self._pull_on, self.q_from, self.t0 = True, commanded(ctx, self.names), t
        elif getattr(self, "_pull_on", False):
            self._pull_on, self.q_from, self.t0 = False, commanded(ctx, self.names), t
        write(ctx, blend(self.q_from, q_h, M.minjerk((t - self.t0) / 0.3)))
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        need = _need_N(ctx, self.obj, self.T)
        goal = max(float(self.T["grip_floor_N"]), float(self.T["grip_margin"]) * need)
        self.eff = float(np.clip(self.eff + self.T["grip_k"] * (goal - F) * ctx.dt, self.T["wrap_effort_min"],
                                 self.T["wrap_effort_max"]))
        for c in GRIPS:
            if c.startswith(s + "_"):
                ctx.cmd.effort(c, self.eff if c.split("_")[1] in SEG else
                               (float(self.T["hold_thumb_pull_effort"]) if pull else
                                max(float(self.T.get("wrap_thumb_hold_min", self.T["wrap_effort_min"])), 0.6 * self.eff)))
        nd = sum(1 for f in ("thumb",) + tuple(SEG) if g.get(f, 0.0) >= 0.2)
        self.lost = (t if self.lost is None else self.lost) if nd < 2 else None
        self.n += 1
        if self.n % 6 == 1:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F=round(F, 2), need=round(need, 2),
                     goal=round(goal, 2), eff=round(self.eff, 3), segs={k: round(v, 2) for k, v in g.items()},
                     q=round(joint_q(ctx, self.obj), 4) if fixture_const(ctx, self.obj) else None)
        if self.lost is not None and t - self.lost >= self.lose_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost", segs={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class WrapRelease(Skill):
    """Let go of a wrapped handle: OPEN (arm held still) to the wrap's open shape at the effort floor until the hand's
    force on the handle is < release_open_N (or 0.8 s), then back out along the bar's normal toward the back of the
    hand (the measured hand's dorsal direction, its component along the bar removed) `wrap_back` m, then away from the
    mount's face; DONE when the hand has been off the handle 0.2 s after the withdrawal. The joint's motion during the
    release is logged."""
    name = "wrap_release"

    def __init__(self, side: str, obj: str, shape, T: dict, open_T: float = 0.35, back_T: float = 0.6,
                 timeout_s: float = 4.0):
        self.side, self.obj, self.shape, self.T = side, obj, shape, dict(T)
        self.open_T, self.back_T, self.timeout_s = open_T, back_T, timeout_s
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        self.tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk, drv.homing = False, False
        self.names = hand_actuators(ctx, s)
        self.q0 = commanded(ctx, self.names)
        self.q1 = dict(self.shape.at(-1.0))
        k = f"{s}_thumb_cmc_flex"
        if k in self.q1:                                    # the thumb swung out of the wrap too (grasp.Release's rule)
            self.q1[k] = self.q1[k] - math.radians(25.0)
        self.t0 = ctx.t
        self.phase, self.t_back, self.free_since = "open", None, None
        self.q_joint0 = joint_q(ctx, self.obj)
        self.q_joint_max = 0.0
        floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, floor)

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, blend(self.q0, self.q1, M.minjerk((t - self.t0) / self.open_T)))
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 0.9)
        self.q_joint_max = max(self.q_joint_max, abs(joint_q(ctx, self.obj) - self.q_joint0))
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        if self.phase == "open":
            if (t - self.t0 >= self.open_T and F < float(self.T.get("release_open_N", 1.0))) or t - self.t0 >= self.open_T + 0.8:
                if F >= float(self.T.get("release_open_N", 1.0)):
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="back_in_contact", F=round(F, 2),
                             segs={k: round(v, 2) for k, v in g.items()})
                self.phase = "back"
                c = fixture_const(ctx, self.obj) or {}
                out = np.asarray((c.get("mount") or {}).get("front_normal_world", [0.0, -1.0, 0.0]), float)
                Rh = link_pose(ctx, hand_link(s))[1]
                p0, RB, _, _ = bar_frame(ctx, self.obj)
                zB = RB[:, 2]
                d = Rh[:, 2] - zB * float(Rh[:, 2] @ zB)      # the back of the hand, perpendicular to the bar
                d = d / max(float(np.linalg.norm(d)), 1e-9)
                tr = self.tr
                p1 = tr.p_end + float(self.T["wrap_back"]) * d
                t1 = tr.add(t, self.back_T, p=p1, label="wrap_release_back")
                self.t_back = tr.add(t1 - 0.2 * self.back_T, 0.5 * self.back_T, p=p1 + 0.03 * out, label="wrap_release_away")
            return Status.RUNNING
        thr = float(self.T.get("release_free_N", 0.3))
        self.free_since = None if F >= thr else (t if self.free_since is None else self.free_since)
        if t >= self.t_back and self.free_since is not None:
            self.t_expected_end = self.free_since + 0.2
        if t >= self.t_back and self.free_since is not None and t - self.free_since >= 0.2:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="released", joint_motion=round(self.q_joint_max, 4))
            return Status.DONE
        return Status.RUNNING


def wrap_steps(obj: dict, name: str, side: str, ctx, T: dict) -> api.GraspSteps:
    """Reach -> WrapGrasp (power's skills, read-only) -> WrapHandleHold; release = WrapRelease; actuate as for the hook."""
    from hoigenbench.skills.grasp import WrapGrasp
    c = fixture_const(ctx, name)
    _, _, L, rb = bar_frame(ctx, name)
    shape = wrap_shape(ctx, side, rb, L)
    flip, az, st, rows = choose_wrap(ctx, side, name, shape, L, T)
    ctx.mark(event="handle_plan", obj=name, side=side, grasp="wrap", flip=flip, az=az, station=st, rows=rows,
             thumb_ok=shape.thumb_ok(shape.q_closed)[0])
    h = L / 2 + st
    stand = float(T["wrap_standoff"])

    def goal(cx):
        P0 = shape.wrist_for(_BarView(_hobj(cx, name), flip, L), region=(h, az))
        return Pose(P0.p - stand * shape.approach_dir(P0.R), P0.R, dict(P0.meta or {}, standoff=stand))
    S = side
    steps = [
        Step(f"{S}_reach", Reach(S, goal=goal, shape=shape, size=2.0 * rb, trunk=True, obj=name, tilt_fail_deg=1e9,
                                 thumb_open_deg=float(T["wrap_thumb_open_deg"]), forearm_clear=0.006,
                                 **dict(T.get("wrap_reach_kw") or {})), lane=S),
        Step(f"{S}_hook", WrapGrasp(S, name, shape, seek_mm_s=float(T["wrap_seek_mm_s"]),
                                    seek_max=stand + float(T["wrap_seek_extra"]), tilt_fail_deg=1e9,
                                    **dict(T.get("wrap_grasp_kw") or {})), lane=S, after=f"{S}_reach", overlap_s=0.15),
        Step(f"{S}_hold", WrapHandleHold(S, name, shape, T), lane=f"{S}_hand", after=f"{S}_hook",
             until=api.hold_until(name)),
    ]

    def release(after: str) -> list:
        return [Step(f"{S}_release", WrapRelease(S, name, shape, T), lane=S, after=after,
                     when=api.step_over(f"{S}_hold"))]
    T_all = T

    def act(n: str, q_target, *, after: str, T=None, hold_T: float = 0.0) -> list:
        return actuate(name, side, q_target, after=after, tune=T_all, hold_T=hold_T, step_name=n)
    gtype = 2 if 2.0 * rb < 0.035 else 3
    gs = api.GraspSteps(steps, f"{S}_hold", release, grasped_step=f"{S}_hook", grasp_type=gtype, shape=shape,
                        meta={"grasp": "wrap", "flip": flip, "az": az, "station": st, "actuate": act})
    gs.actuate = act
    return gs


# ---- the bar wrap: an enclosing grip of a bar, its approach planned by swept clearance ------------
# The power-wrap-based wrap (grasp="wrap_w" above) failed because the power planner solves an upright cylinder
# approached from the side with the thumb on the body: on a fixture bar its open fingers reach into the mounting face. A
# bar pull leaves a narrow clearance behind the bar (the 128 mm pulls: 23 mm; a lever: 49 mm); the hand's proximal
# phalanges are 15-19 mm thick, the middle phalanges 13-17 mm (the subject's capsules), so only the middle phalanges fit
# behind a 23 mm pull: the bar sits in the crook of the PIP (proximal phalanges over it, middle phalanges behind it, the
# distal curled under) and the thumb closes round its front and underside, so the bar is enclosed (a small-diameter
# wrap, Feix 2, held by the fingers, not the palm). The closed posture is the hook's geometry (the middle finger's crook
# sets the bar line, the other fingers fitted to it) with the MCP at `bw_mcp_deg` (0: the palm parallel to the proximal
# phalanges, so its normal points along the middle phalanges = the threading direction, i.e. the approach is along the
# palm normal from the bar's open side). What the hook lacked is the APPROACH: planned on the posture alone, its
# threading fingers met the bar (-6 mm, the middle fingertip) and the face (-4 mm, the index middle phalanx). Here the
# preshape (each finger's opening, the MCP), the hand's pitch about the bar and yaw about the descent, its offset in the
# clearance, the descent's tilt and depth are chosen by maximising the minimum clearance of the threading digits (index
# + middle distal two phalanges, the thumb) to the bar, its posts and the face, and of every hand collider to the face
# and the posts, over the whole straight descent (the subject's own colliders on the private model; ring and little may
# rest on the bar's top, a soft constraint). The closure is then fitted at the planned end pose (the bar line as it will
# be in the hand's frame), the thumb's wrap posture on the bar's front-underside. Grip: WrapHandleHold (load x margin
# 2.0, chosen). Release: thumb out, fingers back to the preshape with the arm still until the hand's force on the handle
# is < 1 N, then back out along the planned approach reversed, then away.
def _hand_geoms(ctx, side: str) -> tuple:
    """(geom ids, body names) of the hand's collision capsules / spheres on the private model (cached)."""
    import mujoco
    kin = ctx.kin
    cache = kin.__dict__.setdefault("_handle_cache", {})
    key = ("_hand_geoms", side)
    if key not in cache:
        m = kin.m
        S = "Right" if side == "R" else "Left"
        ids, names, kinds = [], [], []
        for g in range(m.ngeom):
            bn = m.body(int(m.geom_bodyid[g])).name
            if not bn.startswith(f"{S}Hand") or not (m.geom_contype[g] | m.geom_conaffinity[g]):
                continue
            t = int(m.geom_type[g])
            if t not in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_SPHERE)):
                continue
            ids.append(g)
            names.append(bn)
            kinds.append(t == int(mujoco.mjtGeom.mjGEOM_CAPSULE))
        cache[key] = (np.asarray(ids, int), names, np.asarray(kinds, bool), m.body(f"{S}Hand").id)
    return cache[key]


def hand_caps(ctx, side: str, q: dict) -> tuple:
    """(A, B, r, names): the hand's collision capsules (spheres: A = B) in the hand-link frame for hand targets q."""
    kin = ctx.kin
    m, d = kin.m, kin.d
    ids, names, is_cap, hb = _hand_geoms(ctx, side)
    saved = d.qpos.copy()
    try:
        kin.set_commanded(q)
        ph, Rh = d.xpos[hb].copy(), d.xmat[hb].reshape(3, 3).copy()
        c = d.geom_xpos[ids]
        Rg = d.geom_xmat[ids].reshape(-1, 3, 3)
        hl = np.where(is_cap, m.geom_size[ids, 1], 0.0)
        z = Rg[:, :, 2]
        A = (c - hl[:, None] * z - ph) @ Rh
        B = (c + hl[:, None] * z - ph) @ Rh
        return A, B, m.geom_size[ids, 0].copy(), names
    finally:
        d.qpos[:] = saved
        kin._fk()


def _seg_seg_many(A, B, P, Q) -> np.ndarray:
    """Distances between n segments A[i]-B[i] and one segment P-Q (clamped closest points; points allowed)."""
    d1, d2, r = B - A, np.asarray(Q, float) - P, A - P
    a = np.einsum("ij,ij->i", d1, d1)
    e = float(d2 @ d2)
    f = r @ d2
    cc = np.einsum("ij,ij->i", d1, r)
    b = d1 @ d2
    den = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(den > 1e-14, np.clip((b * f - cc * e) / np.where(den > 1e-14, den, 1.0), 0.0, 1.0), 0.0)
        t = (b * s + f) / max(e, 1e-14)
        sa = np.where(a > 1e-14, np.clip(-cc / np.where(a > 1e-14, a, 1.0), 0.0, 1.0), 0.0)
        sb = np.where(a > 1e-14, np.clip((b - cc) / np.where(a > 1e-14, a, 1.0), 0.0, 1.0), 0.0)
    s = np.where(t < 0.0, sa, np.where(t > 1.0, sb, s))
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm(A + s[:, None] * d1 - (P + t[:, None] * d2), axis=1)


def _axis_to_face(h: dict, rb: float) -> float:
    """Distance from the bar's (grip's) axis to the mounting face, from the handle constants."""
    if h.get("clearance") is not None:
        return float(h["clearance"]) + rb
    return float(h.get("projection", 3.0 * rb)) - rb


def bar_obstacles(ctx, name: str) -> dict:
    """The handle's neighbourhood as the planner sees it (pure geometry from the measured handle frame and the
    constants): the bar (segment + radius), its posts / the lever's shank (segments from the bar to the face), the
    mounting face (a plane: a point and its outward normal, toward the user)."""
    fh = _free_handle(ctx, name)
    if fh is not None:                                   # a free vessel's grip, its posts and the body's wall
        p0, RB, L, rb = bar_frame(ctx, name)
        o = ctx.scene.obj(name)
        Ro, po = o.R, np.asarray(o.pos, float)
        yB, zB = RB[:, 1], RB[:, 2]
        a2f = float(fh["axis_to_face"])
        posts = [(po + Ro @ a, po + Ro @ b, float(r)) for a, b, r in fh["posts"]]
        # the wall as its tangent plane behind the grip, bounded laterally where the cylinder has curved 30 % of its
        # radius away from the plane (chosen; beyond, the plane would claim a wall that is not there) and by its height
        zl, zh = fh["wall_z"]
        fp = p0 + yB * a2f
        ctr = po + Ro @ np.array([0.0, 0.0, 0.5 * (zl + zh)]) + (fp - po) - zB * float((fp - po) @ zB)
        hu = float(fh["r_wall"]) * math.sqrt(1.0 - 0.7 ** 2)
        rect = (ctr, RB[:, 0], hu, zB, 0.5 * (zh - zl))
        planes = [(fp, -yB, rect)]
        tz = getattr(ctx.scene, "table_z", None)
        if tz is not None:
            planes.append((np.array([0.0, 0.0, float(tz)]), np.array([0.0, 0.0, 1.0]), None))
        return {"bar": (p0, p0 + L * zB, rb), "posts": posts, "face": (fp, -yB), "planes": planes, "p0": p0,
                "RB": RB, "L": L, "rb": rb, "axis_to_face": a2f}
    c = fixture_const(ctx, name) or {}
    h = c.get("handle") or {}
    p0, RB, L, rb = bar_frame(ctx, name)
    yB, zB = RB[:, 1], RB[:, 2]
    a2f = _axis_to_face(h, rb)
    posts = []
    if h.get("centres"):
        for zz in (0.5 * (L - float(h["centres"])), 0.5 * (L + float(h["centres"]))):
            a = p0 + zB * zz
            posts.append((a, a + yB * a2f, rb))
    elif h.get("type") == "lever" and _out_along_bar(h):
        # a faucet lever (points at the user from a post): the hub at the pivot and the post below it down to the
        # table (fixtures.py: hub sphere r 16 mm, post r 22 mm); its 'face' is a plane a2f below the grip (yB = down)
        piv = p0 - zB * float(h.get("pivot_radius", 0.012))
        tz_ = getattr(ctx.scene, "table_z", None)
        bot = np.array([piv[0], piv[1], float(tz_) if tz_ is not None else float(piv[2]) - 0.25])
        posts += [(piv, piv + 1e-6 * yB, 0.016), (piv - np.array([0.0, 0.0, 0.012]), bot, 0.022)]
    elif h.get("type") == "lever":                       # the shank from the rose to the grip's root
        posts.append((p0 - zB * float(h.get("pivot_radius", 0.012)), p0 - zB * float(h.get("pivot_radius", 0.012))
                      + yB * a2f, 0.009))
    # the mounting face (outward normal toward the user), bounded by the mount's front rectangle (a cabinet door ends
    # 35 mm past its bar: beyond its edge there is no face); the moving front of a drawer lies within its carcass front
    fp = p0 + yB * a2f
    rect = None
    bw_ = (c.get("mount") or {}).get("box_world")
    plate = None
    if bw_:
        from hoigenbench.sim.objects._geom import quat_to_mat
        Rm = quat_to_mat(bw_["quat"])
        ctr, half = np.asarray(bw_["centre"], float), np.asarray(bw_["half"], float)
        rect = (ctr, Rm[:, 0], float(half[0]) + 0.004, Rm[:, 2], float(half[2]) + 0.004)
        if h.get("type") == "lever" and _out_along_bar(h):
            # the faucet's mount plate stands behind the post: its front is a plane of its own (the grip's 'face'
            # below it is unbounded)
            nf_ = Rm[:, 1] * -1.0
            plate = (ctr + nf_ * float(half[1]), nf_, rect)
            rect = None
    planes = [(fp, -yB, rect)] + ([plate] if plate is not None else [])
    tz = getattr(ctx.scene, "table_z", None)
    if tz is not None:                                   # the table top the fixture stands on (nothing goes below it)
        planes.append((np.array([0.0, 0.0, float(tz)]), np.array([0.0, 0.0, 1.0]), None))
    return {"bar": (p0, p0 + L * zB, rb), "posts": posts, "face": (p0 + yB * a2f, -yB), "planes": planes, "p0": p0,
            "RB": RB, "L": L, "rb": rb, "axis_to_face": a2f}


def _clearances(A, B, r, ob) -> tuple:
    """(to the bar, to the posts, to the face) per capsule (world A, B), m; < 0 = penetration."""
    P, Q, rb = ob["bar"]
    dbar = _seg_seg_many(A, B, P, Q) - r - rb
    dpost = np.full(len(r), 1.0)
    for P1, Q1, rp in ob["posts"]:
        dpost = np.minimum(dpost, _seg_seg_many(A, B, P1, Q1) - r - rp)
    dface = np.full(len(r), 1.0)
    for pl in ob.get("planes") or [ob["face"] + (None,)]:
        fp, out, rect = pl
        da, db = (A - fp) @ out - r, (B - fp) @ out - r
        if rect is not None:                             # an endpoint outside the face's rectangle is not against it
            ctr, u, hu, v, hv = rect
            ina = (np.abs((A - ctr) @ u) <= hu + r) & (np.abs((A - ctr) @ v) <= hv + r)
            inb = (np.abs((B - ctr) @ u) <= hu + r) & (np.abs((B - ctr) @ v) <= hv + r)
            da, db = np.where(ina, da, 1.0), np.where(inb, db, 1.0)
        dface = np.minimum(dface, np.minimum(da, db))
    return dbar, dpost, dface


def _rotv(axis, ang: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


BW_BACKS = (0.10, 0.07, 0.05, 0.035, 0.025, 0.015, 0.008, 0.0)


def fit_thumb_wrap(ctx, side: str, q_base: dict, c, nrm, n_front, u_down, rb: float, gap: float, T: dict,
                   shape: HandShape | None = None) -> tuple[dict, dict]:
    """(targets, report): the thumb round a bar (line c + l nrm, hand frame): its pulp on the bar (pulp centre at
    rb + pad radius + gap from the line) at an angle round the bar between `bw_thumb_dir` (deg; 0 = n_front, the bar's
    side toward the user; +90 = u_down, its underside), no other thumb segment into the bar or into the long fingers
    (q_base's posture), every thumb joint >= 6 deg inside its range and inside the power-grasp comfort window (hand v3,
    HandShape.thumb_ok). Sampling (a gradient fit stalled 7-12 mm short from the clear thumb) then a local refine;
    the most comfortable candidate (nearest mid-range) at the preferred angle wins."""
    from scipy.optimize import least_squares
    S = side
    hm = ctx.hands[S]
    keys = [f"{S}_{j}" for j in THUMB_J]
    m6 = math.radians(6.0)
    lo = np.array([hm.lo[k] + m6 for k in keys])
    hi = np.array([hm.hi[k] - m6 for k in keys])
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    nrm = np.asarray(nrm, float) / np.linalg.norm(nrm)
    nf = np.asarray(n_front, float) - nrm * float(np.asarray(n_front, float) @ nrm)
    nf /= np.linalg.norm(nf)
    ud = np.asarray(u_down, float) - nrm * float(np.asarray(u_down, float) @ nrm) - nf * float(np.asarray(u_down, float) @ nf)
    ud /= np.linalg.norm(ud)
    a_lo, a_hi = (float(v) for v in T["bw_thumb_dir"])
    a_pref = 0.5 * (a_lo + a_hi)
    _, _, _, names = hand_caps(ctx, S, q_base)
    Sx = "Right" if S == "R" else "Left"
    i_pad = np.array([n.endswith("Thumb3_pad") for n in names])
    # the thumb's two distal segments (its metacarpal sits against the index's by anatomy) against the index / middle
    # phalanges (not the metacarpal capsules that form the palm)
    i_th = np.array([(n.startswith(f"{Sx}HandThumb2") or n.startswith(f"{Sx}HandThumb3")) and not n.endswith("_pad")
                     for n in names])
    i_fing = np.array([any(n.startswith(f"{Sx}Hand{F}{k}") for F in ("Index", "Middle") for k in "234") for n in names])
    P_, Q_ = c - 0.2 * nrm, c + 0.2 * nrm
    win = THUMB_WINDOWS_POWER = {"thumb_mcp_flex": (-9.0, 35.0), "thumb_ip_flex": (-5.0, 45.0)}   # hand.THUMB_WINDOWS power

    def measure(x):
        q = dict(q_base)
        q.update(dict(zip(keys, (float(v) for v in x))))
        A, B, r, _ = hand_caps(ctx, S, q)
        p = A[i_pad].mean(axis=0)
        rp = float(r[i_pad][0])
        v = (p - c) - nrm * float((p - c) @ nrm)
        d = float(np.linalg.norm(v)) - rb - rp
        ang = math.degrees(math.atan2(float(v @ ud), float(v @ nf)))
        pen_bar = float(np.min(_seg_seg_many(A[i_th], B[i_th], P_, Q_) - r[i_th] - rb))
        pen_f = 1.0
        for a, b, rr in zip(A[i_fing], B[i_fing], r[i_fing]):
            pen_f = min(pen_f, float(np.min(_seg_seg_many(A[i_th], B[i_th], a, b) - r[i_th] - rr)))
        return q, d, ang, pen_bar, pen_f

    def win_ok(x):
        for k, (wl, wh) in win.items():
            j = keys.index(f"{S}_{k}")
            if not (math.radians(wl) <= x[j] <= math.radians(wh)):
                return False
        return True
    rng = np.random.default_rng(int(T.get("bw_de_seed", 0)) + 17)
    cands = []
    for _ in range(int(T["bw_thumb_samples"])):
        x = lo + rng.random(5) * (hi - lo)
        if not win_ok(x):
            continue
        q, d, ang, pb, pf = measure(x)
        if abs(d - gap) <= 0.004 and a_lo - 15.0 <= ang <= a_hi + 15.0 and pb >= -0.003 and pf >= -0.002:
            cost = float(np.sum(((x - mid) / half) ** 2)) + abs(ang - a_pref) / 30.0 + abs(d - gap) * 200.0
            cands.append((cost, x))
    rep = {"n_cand": len(cands)}
    if not cands:
        q, res = fit_thumb(ctx, S, q_base, c, nrm, nf + math.tan(math.radians(a_pref)) * ud, rb, gap)
        rep.update(fallback=True, res_mm=round(res * 1e3, 2))
        return q, rep
    cands.sort(key=lambda t: t[0])
    x0 = cands[0][1]

    def res_fn(x):
        _, d, ang, pb, pf = measure(x)
        return np.r_[(d - gap) * 1e3 / 1.0, (max(a_lo, min(a_hi, ang)) - ang) / 10.0, max(0.0, -pb) * 1e3,
                     max(0.0, -pf) * 1e3, 0.3 * (x - x0) / math.radians(10.0)]
    r = least_squares(res_fn, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=60)
    x = r.x if win_ok(r.x) else x0
    q, d, ang, pb, pf = measure(x)
    rep.update(fallback=False, gap_err_mm=round((d - gap) * 1e3, 2), ang_deg=round(ang, 1), thumb_bar_mm=round(pb * 1e3, 2),
               thumb_finger_mm=round(pf * 1e3, 2), deg={k.split("_", 1)[1]: round(math.degrees(v), 1)
                                                         for k, v in zip(keys, x)})
    return q, rep


def _arm_posture_cost(ctx, side: str, sol) -> float:
    """choose_hook's arm-posture terms for an IK solution: the forearm / wrist away from mid-range (quadratic) + the
    7 arm joints inside 10 deg of a limit + the trunk lean (deg / 10)."""
    J = list(ctx.info["joint_names"])
    rng = np.asarray(ctx.info["joint_ranges"], float)
    cost = 0.0
    for k, v in sol.targets.items():
        if k not in J or not k.startswith(side + "_"):
            continue
        lo, hi = rng[J.index(k)]
        if any(k.endswith(j) for j in ("forearm_pron", "wrist_flex", "wrist_dev")):
            cost += ((v - 0.5 * (lo + hi)) / (0.5 * (hi - lo))) ** 2
        if any(k.endswith(j) for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex",
                                       "forearm_pron", "wrist_flex", "wrist_dev")):
            mg = math.degrees(min(v - lo, hi - v))
            cost += max(0.0, 10.0 - mg) / 10.0
    return cost + sum(abs(x) for x in (sol.lean_deg or {}).values()) / 10.0


def _arc_posture_cost(ctx, side: str, name: str, P_grip: Pose, T: dict) -> float:
    """The worst arm-posture cost (_arm_posture_cost; an unreachable pose adds 10 + its error in cm) with the grip
    pose carried rigidly along the fixture's joint path to the planning opening (`bw_arc_q`, None = the protocol's
    q_open_for), at `bw_arc_fracs` of the way; 0 for a joint that does not move the handle much (< 1 cm)."""
    from hoigenbench.sim.objects.fixtures import handle_pose_at
    c = fixture_const(ctx, name)
    if c is None:                                       # a free object: the grip carried up by the lift (bw_free_lift_m)
        ko = keep_outs(ctx, side, exclude=(name,))
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        P = Pose(P_grip.p + np.array([0.0, 0.0, float(T.get("bw_free_lift_m", 0.10))]), P_grip.R)
        try:
            sol = kin.reachable(side, P, trunk=True, keep_out=ko, w_center=3e-4, margin_deg=4.0, iters=100)
        except Exception:                               # noqa: BLE001
            return 20.0
        return _arm_posture_cost(ctx, side, sol) + (0.0 if sol.ok else 10.0 + 100.0 * float(sol.pos_err_m))
    j = c["joint"]
    q0 = joint_q(ctx, name)
    qa = T.get("bw_arc_q")
    qa = q_open_for(c) if qa is None else float(qa)
    lo, hi = j["range"]
    qa = float(np.clip(qa, lo, hi))
    p_n, R_n = handle_pose_at(c, q0)
    ko = keep_outs(ctx, side, exclude=(name,))
    kin = ctx.kin
    worst = 0.0
    for u in tuple(T.get("bw_arc_fracs", (0.5, 1.0))):
        p_i, R_i = handle_pose_at(c, q0 + u * (qa - q0))
        dR = R_i @ R_n.T
        if float(np.linalg.norm(p_i - p_n)) < 0.01:
            continue
        P = Pose(p_i + dR @ (P_grip.p - p_n), dR @ P_grip.R)
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        try:
            sol = kin.reachable(side, P, trunk=True, keep_out=ko, w_center=3e-4, margin_deg=4.0, iters=100)
        except Exception:                               # noqa: BLE001
            worst = max(worst, 20.0)
            continue
        cst = _arm_posture_cost(ctx, side, sol) + (0.0 if sol.ok else 10.0 + 100.0 * float(sol.pos_err_m))
        worst = max(worst, cst)
    return worst


def _slerp_R(Ra, Rb, u: float) -> np.ndarray:
    """Rotation u of the way from Ra to Rb (axis-angle of Rb Ra^T)."""
    return ex(u * rv(Rb @ Ra.T)) @ Ra


def plan_barwrap(ctx, side: str, name: str, T: dict) -> dict:
    """The bar wrap's plan on the private model (see the section comment). The GRIP pose is the hook pose (the fitted
    contact posture puts the bar in every finger's PIP crook; palm side and station by choose_hook: reachable, the
    forearm / wrist nearest mid-range); the thumb's wrap posture is fitted there (pulp on the bar's front-underside).
    The APPROACH is planned separately: the preshape (each finger's PIP opening, the MCP) and the end pose of a straight
    descent (pitch about the bar, yaw about the descent, offset in the clearance, the descent's tilt and depth) that
    maximise the minimum clearance of the threading digits to the bar, of every collider to the face and the posts,
    over the descent AND over the seat (the wrist rolled from the descent's end onto the grip pose while the fingers
    close: face / posts for every collider, the bar for the threading digits within bw_seat_bar_tol). Returns
    {shape, geo, s, station, P_end_bar, P_seat_bar (poses in the bar frame), d_app_bar, b0, clear_mm, x, ...}."""
    from scipy.optimize import differential_evolution
    S = side
    c = fixture_const(ctx, name)
    ob = bar_obstacles(ctx, name)
    p0, RB, L, rb = ob["p0"], ob["RB"], ob["L"], ob["rb"]
    xB, yB, zB = RB[:, 0], RB[:, 1], RB[:, 2]
    Tk = dict(T, hook_mcp_deg=float(T["bw_mcp_deg"]), hook_pip_deg=float(T["bw_pip_deg"]), crook="pip",
              thumb="oppose", thumb_role="clear", bar_line="middle")
    shape_k, geo = hook_shape(ctx, S, rb, Tk, axis_to_face=ob["axis_to_face"])
    st_lever = lever_stations(c, T)
    if st_lever:
        Tk["stations"] = st_lever                                           # see TUNE bw_lever_stations
    s_best, st_best, rows = choose_hook(ctx, S, name, geo, Tk, shape_k)
    if not rows:
        raise NotImplementedError("bar wrap: no palm side reachable")
    q_c = shape_k.at(1.0)                                   # the hook's fitted contact posture
    hm_ = ctx.hands[S]
    curl_f = tuple(T.get("bw_curl_fingers") or ())

    def _curl(q: dict) -> dict:
        """Free vessels: fingers that stay out of the handle, curled into the palm (a mug's loop takes the index
        and middle; the ring and little fold under them), MCP and curl near their flexed ends (6 / 2 deg inside)."""
        for f in curl_f:
            for j, mg in (("mcp_flex", 6.0), ("curl", 2.0)):
                k = f"{S}_{f}_{j}"
                if k in hm_.hi:
                    q[k] = hm_.hi[k] - math.radians(mg)
        return q
    q_c = _curl(dict(q_c))
    q_tc = dict(geo.get("thumb_clear") or {})
    hm = ctx.hands[S]
    out = -yB
    _, _, _, names = hand_caps(ctx, S, q_c)
    nm = np.asarray(names)
    Sx = "Right" if S == "R" else "Left"
    tag = lambda ks: np.array([any(n == f"{Sx}Hand{k}" or n.startswith(f"{Sx}Hand{k}_") for k in ks) for n in nm])
    col = tag(("Index3", "Index4", "Middle3", "Middle4", "Thumb1", "Thumb2", "Thumb3"))
    other = ~col
    flex = ("index", "middle", "ring", "little")
    tol_other = float(T["bw_other_bar_tol"])
    tol_seat = float(T["bw_seat_bar_tol"])
    seat_us = tuple(T["bw_seat_us"])
    slope = float(T.get("bw_clear_slope", 0.0))

    def posture(x) -> dict:
        dci, dcm, dcr, dm = x[:4]
        q = dict(q_c)
        for f, dc in zip(flex, (dci, dcm, dcr, dcr)):
            q[f"{S}_{f}_curl"] = q_c[f"{S}_{f}_curl"] - _curl_for_pip(ctx, S, f, math.radians(dc))
            q[f"{S}_{f}_mcp_flex"] = q_c[f"{S}_{f}_mcp_flex"] + math.radians(dm)
        q.update(q_tc)
        return _curl(q)

    def optimise(s: int, st: float, scale: float = 1.0) -> dict:
        """The approach for palm side s at station st: DE over the preshape and the descent (see the docstring);
        `scale` < 1 (the reach-checked retry) shrinks the descent's pose bounds (beta, delta, psi, gam, eps) toward
        the hook pose."""
        P_h = hook_pose(ctx, S, name, geo, s, st)
        c_w = P_h.p + P_h.R @ geo["c"]                      # the crook point (on the bar's axis) at the grip pose
        d0 = -s * xB                                        # the threading direction of the hook (from the palm side)

        def poses(x):
            beta, delta, psi, gam, eps = x[4:]
            Rb = _rotv(zB, math.radians(beta))
            Rp = _rotv(d0, math.radians(psi))
            R = Rp @ Rb @ P_h.R
            d_app = _rotv(zB, math.radians(gam)) @ d0
            pe = c_w + Rp @ Rb @ (P_h.p - c_w) + delta * yB + eps * d_app
            return pe, R, d_app

        def evaluate(x, detail: bool = False):
            qp = posture(x)
            A, B, r, _ = hand_caps(ctx, S, qp)
            pe, R, d_app = poses(x)
            worst, pen, why = 1.0, 0.0, ""
            for back in BW_BACKS:
                p = pe - back * d_app
                Aw, Bw = p + A @ R.T, p + B @ R.T
                dbar, dpost, dface = _clearances(Aw, Bw, r, ob)
                # farther back the hand moves faster and tracks worse: it must clear by bw_clear_slope x back more
                main = np.minimum(np.minimum(dpost, dface), np.where(col, dbar, 1.0)) - slope * back
                i = int(np.argmin(main))
                if main[i] < worst:
                    worst = float(main[i])
                    why = f"{'bar' if main[i] == dbar[i] else ('plane' if main[i] == dface[i] else 'post')}:{nm[i]}@{back}"
                pen += float(np.sum(np.maximum(0.0, -tol_other - dbar[other])))
            for u in seat_us:                               # the seat: the wrist onto the grip pose, the fingers closing
                p = pe + u * (P_h.p - pe)
                Ru = _slerp_R(R, P_h.R, u)
                Au, Bu, ru, _ = hand_caps(ctx, S, blend(qp, q_c, u))
                Aw, Bw = p + Au @ Ru.T, p + Bu @ Ru.T
                dbar, dpost, dface = _clearances(Aw, Bw, ru, ob)
                main = np.minimum(dpost, dface)
                i = int(np.argmin(main))
                if main[i] < worst:
                    worst = float(main[i])
                    why = f"{'plane' if main[i] == dface[i] else 'post'}:{nm[i]}@seat{u}"
                if u < 1.0:
                    pen += float(np.sum(np.maximum(0.0, -tol_seat - dbar[col])))
            reg = 5e-6 * (abs(x[4]) + abs(x[6]) + abs(x[7])) + 2e-6 * abs(x[3])
            val = -worst + 3.0 * pen + reg
            return (val, worst, why, pen) if detail else val

        B_ = T["bw_bounds"]
        bounds = [tuple(B_[k]) if (scale == 1.0 or k in ("dc_index", "dc_middle", "dc_ring", "dm"))
                  else tuple(float(b) * scale for b in B_[k])
                  for k in ("dc_index", "dc_middle", "dc_ring", "dm", "beta", "delta", "psi", "gam", "eps")]
        if scale != 1.0:                                # a zero-width bound (scale 0): DE needs lo < hi
            bounds = [b if b[1] - b[0] > 1e-9 else (b[0] - 1e-6, b[0] + 1e-6) for b in bounds]
        res = differential_evolution(evaluate, bounds, maxiter=int(T["bw_de_iter"]), popsize=int(T["bw_de_pop"]),
                                     seed=int(T["bw_de_seed"]), tol=1e-7, polish=False)
        x = np.asarray(res.x, float)
        val, worst, why, pen = evaluate(x, True)
        return {"s": s, "st": st, "x": x, "val": val, "worst": worst, "why": why, "pen": pen, "P_h": P_h, "d0": d0,
                "poses": poses}

    # every palm side the arm reaches (its best station by choose_hook's cost), optimised; the larger swept clearance
    # wins (a bar near the table top has no room below it: the table is one of the planes)
    sides = {}
    for r_ in rows:                                     # a few mm of IK residual the wrist homing removes in the descent
        near = (r_.get("ok") or (r_.get("err_mm", 99.0) <= 1e3 * float(T["bw_ik_err_ok"]) and r_.get("viol_mm", 99.0) <= 1.0))
        if near and "cost" in r_ and (r_["s"] not in sides or r_["cost"] < sides[r_["s"]]["cost"]):
            sides[r_["s"]] = r_
    # a joint that moves the grip across the bar (a lever pushed down) must be pushed by the palm side: only the side
    # opposite the motion is a candidate (a drawer / door pull moves along the face normal: either side)
    if c is not None:
        j = c["joint"]
        pg = p0 + zB * (0.5 * L)
        d_mot = (np.asarray(j["axis_world"], float) if j["type"] == "slide"
                 else np.cross(np.asarray(j["axis_world"], float), pg - np.asarray(j["pivot_world"], float)))
        d_mot = d_mot / max(float(np.linalg.norm(d_mot)), 1e-9)
    else:                                               # a free vessel lifted by its grip (the lift is along the bar)
        d_mot = zB.copy()
    if abs(float(xB @ d_mot)) > 0.5:
        s_push = -int(np.sign(float(xB @ d_mot)))
        sides = {k: v for k, v in sides.items() if k == s_push} or {s_push: {"s": s_push, "station": 0.0, "cost": 0.0}}
    if not sides:
        sides = {s_best: {"s": s_best, "station": st_best, "cost": 0.0}}
    if c is None and T.get("bw_free_stations"):
        # free vessels: a mug's grip is short (52 mm between its posts) and low (26 mm over the table): the station
        # is chosen for the grip pose's clearance (posts, wall, table; the contact posture), not for the arm alone
        def grip_clear(s_: int, st_: float) -> float:
            P_h = hook_pose(ctx, S, name, geo, s_, st_)
            A, B, r, _ = hand_caps(ctx, S, q_c)
            dbar, dpost, dface = _clearances(P_h.p + A @ P_h.R.T, P_h.p + B @ P_h.R.T, r, ob)
            return float(np.min(np.minimum(np.minimum(dpost, dface), np.where(col, dbar + tol_seat, 1.0))))
        for s_, r_ in list(sides.items()):
            sc = [(grip_clear(int(s_), float(st_)), float(st_)) for st_ in T["bw_free_stations"]]
            best_c, best_st = max(sc)
            sides[s_] = dict(r_, station=best_st, grip_clear_mm=round(best_c * 1e3, 2))
    opts = [optimise(int(r_["s"]), float(r_["station"])) for r_ in sides.values()]
    reach_rows = None
    if c is None and T.get("bw_free_reach_check"):
        # opt-in (free vessels): the DE re-poses the approach for clearance only, and the Reach then missed that pose
        # by 73-262 mm on 3 of 4 mug seeds. Each DE result's approach is checked on the
        # private model at its grip end and at its start (the farthest back); when none is within bw_ik_err_ok (+ 1 mm
        # of keep-out), the DE is re-run with its pose bounds shrunk toward the hook pose (which was reach-checked),
        # scale by scale (bw_free_reach_scales); the reachable results go on to the usual ranking.
        ko_r = keep_outs(ctx, S, exclude=(name,))
        kin = ctx.kin

        def reach_mm(oo) -> float:
            pe, R, d_app = oo["poses"](oo["x"])
            e = 0.0
            for back in (0.0, max(BW_BACKS)):
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                try:
                    sol = kin.reachable(S, Pose(pe - back * d_app, R), trunk=True, keep_out=ko_r, w_center=3e-4,
                                        margin_deg=4.0, iters=100)
                except Exception:                       # noqa: BLE001
                    return 1e3
                e = max(e, 1e3 * float(sol.pos_err_m) + max(0.0, 1e3 * float(sol.keepout_violation_m) - 1.0))
            return e
        reach_rows = []
        for sc in tuple(T.get("bw_free_reach_scales") or (1.0,)):
            cand = opts if sc == 1.0 else [optimise(int(r_["s"]), float(r_["station"]), float(sc)) for r_ in sides.values()]
            for oo in cand:
                oo["reach_mm"] = round(reach_mm(oo), 1)
                reach_rows.append({"scale": sc, "s": oo["s"], "reach_mm": oo["reach_mm"],
                                   "clear_mm": round(float(oo["worst"]) * 1e3, 2), "pen": round(float(oo["pen"]), 4)})
            ok_ = [oo for oo in cand if oo["reach_mm"] <= 1e3 * float(T["bw_ik_err_ok"])]
            if ok_:
                opts = ok_
                break
    opts.sort(key=lambda o: (o["val"], sides[o["s"]]["cost"]))
    o = opts[0]
    # bw_side_rule "posture" (default): when MORE than one palm side has a clear planned approach (swept clearance
    # >= bw_side_min_clear_mm), the one with the more comfortable arm wins, at the grasp AND along the joint's path (a
    # hinge: the grip carried rigidly to the planning opening): v2 took the larger clearance (1.65 vs 1.09 mm on
    # the cabinet door), which put the forearm pronation and the shoulder rotation at the IK's limit margin for the whole
    # arc (offline probe, door seed 114) - the arm then lagged 30-46 mm and the grip slid. A drawer's other side never
    # clears (-18..-57 mm) and a lever has one candidate side, so neither changes.
    rule = str(T.get("bw_side_rule", "posture"))
    clear_ok = [oo for oo in opts if oo["worst"] * 1e3 >= float(T.get("bw_side_min_clear_mm", 0.0))
                and oo["pen"] <= opts[0]["pen"] + 1e-6]
    side_post = None
    if rule == "posture" and len(clear_ok) >= 2:
        side_post = {}
        for oo in clear_ok:
            side_post[oo["s"]] = round(float(sides[oo["s"]]["cost"]) + _arc_posture_cost(ctx, S, name, oo["P_h"], T), 3)
        o = min(clear_ok, key=lambda oo: (side_post[oo["s"]], oo["val"]))
    s, st, x, worst, why, pen, P_h, d0, poses = (o[k] for k in ("s", "st", "x", "worst", "why", "pen", "P_h", "d0", "poses"))
    alt = [{"s": oo["s"], "station": oo["st"], "clear_mm": round(oo["worst"] * 1e3, 2), "pen_mm": round(oo["pen"] * 1e3, 3),
            "why": oo["why"], **({"posture": side_post.get(oo["s"])} if side_post else {})} for oo in opts]
    # the thumb round the bar's front and underside at the grip pose (pulp on the bar)
    q_t, rep_t = fit_thumb_wrap(ctx, S, q_c, geo["c"], geo["pip_axis"], P_h.R.T @ out, P_h.R.T @ d0, rb,
                                float(T["gap_bar"]), T)
    q_cl = dict(q_c)
    q_cl.update({k: v for k, v in q_t.items() if "_thumb_" in k})
    pe, R_end, d_app = poses(x)
    q_pre = posture(x)
    q_sq = _curl(dict(shape_k.at(2.0)))
    q_sq.update({k: v for k, v in q_cl.items() if "_thumb_" in k})
    for j, dd in (("thumb_ip_flex", 10.0), ("thumb_mcp_flex", 5.0), ("thumb_cmc_flex", 5.0)):
        k = f"{S}_{j}"
        if k in q_sq:
            q_sq[k] = min(q_cl[k] + math.radians(dd), hm.hi[k] - math.radians(6.0))
    eff = {f"{S}_{f}": T["effort_close"] for f in SEG}
    eff[f"{S}_thumb"] = T["bw_effort_thumb"]
    keep = lambda q: {k: v for k, v in q.items() if k in hm.lo}
    q_pre, q_cl, q_sq = keep(q_pre), keep(q_cl), keep(q_sq)
    fits = dict(geo.get("fit_mm") or {}, thumb_wrap=rep_t)
    geo2 = dict(geo, bw={"x": [round(float(v), 4) for v in x], "clear_mm": round(worst * 1e3, 2), "why": why,
                         "pen": round(pen * 1e3, 3), "fits_mm": fits, "s": s, "station": st, "sides": alt})
    shape = HandShape("hook", S, rb, {"geo": geo2, "tune": dict(T), "barwrap": True}, tuple(f"{S}_{f}" for f in SEG),
                      (f"{S}_thumb",), R_end.T @ d_app, q_open=dict(q_pre), q_pre=dict(q_pre), q_closed=q_cl,
                      q_squeezed=q_sq, efforts=eff, lo=dict(hm.lo), hi=dict(hm.hi))
    tok = shape.thumb_ok(q_cl)
    return {"reach_rows": reach_rows,
            "shape": shape, "geo": geo2, "s": s, "station": st, "rows": rows, "sides": alt, "x": x, "clear_mm": worst * 1e3,
            "why": why, "pen_mm": pen * 1e3, "fits_mm": fits, "thumb_ok": tok[0], "thumb_viol": tok[1],
            "P_end_bar": (RB.T @ (pe - p0), RB.T @ R_end), "P_seat_bar": (RB.T @ (P_h.p - p0), RB.T @ P_h.R),
            "d_app_bar": RB.T @ d_app, "out_bar": RB.T @ out, "b0": float(T["bw_b0"]),
            "q_thumb_clear": keep(q_tc), "q_pre": q_pre, "q_closed": q_cl}


def _bar_to_world(ctx, name: str, p_rel, R_rel=None):
    p0, RB, _, _ = bar_frame(ctx, name)
    return (p0 + RB @ np.asarray(p_rel, float), None if R_rel is None else RB @ np.asarray(R_rel, float))


class BarWrapGrasp(Skill):
    """Continue the reach's track (it ends `b0` m back along the planned descent), descend along it to the planned end
    pose (the measured wrist error integrated: no sag), the preshape held, then close: the long fingers from the
    preshape to the fitted contact posture and on into the squeeze over close_T at the closing effort, the thumb from
    its clear posture round the bar's front and underside over the second half. Felt corrections during the descent
    (people feel a finger land on the bar's top and shift): index / middle pressing >= block_N on the handle before 70 %
    of the descent -> back up 6 mm, step `bw_shift` m toward the face, descend again (at most `bw_retries`); the hand
    pressing the face -> the same toward the user. DONE when >= 2 long fingers press the handle (>= 0.3 N) for 0.15 s
    after the closure; FAILED 1 s after the closure ended without it."""
    name = "barwrap_grasp"

    def __init__(self, side: str, obj: str, plan: dict, T: dict, timeout_s: float = 7.0):
        self.side, self.obj, self.plan, self.T, self.timeout_s = side, obj, plan, dict(T), timeout_s
        self.shape = plan["shape"]
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        d = bar_frame(ctx, self.obj)[1] @ np.asarray(self.plan["d_app_bar"], float)
        drv.seek_dir = d / max(float(np.linalg.norm(d)), 1e-9)
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.t0 = ctx.t
        self.phase = "seek"
        self.t_close = self.held_since = None
        self.target = float(self.plan["b0"]) + float(self.T["bw_seek_extra"])
        self.t_expected_end = max(tr.t_end, ctx.t) + self.target / (self.T["bw_seek_mm_s"] * 1e-3) + self.T["bw_close_T"]
        self.retry, self.n_retry = None, 0
        RB = bar_frame(ctx, self.obj)[1]
        self.yB = RB[:, 1]
        c = fixture_const(ctx, self.obj) or {}
        self.mount = [e for e in ((c.get("moving") or {}).get("entity"), (c.get("mount") or {}).get("entity"))
                      if e and e != self.obj]
        self.thumb = [k for k in self.names if "_thumb_" in k]
        self.q0 = joint_q(ctx, self.obj) if c else None
        # a free object must not be pushed before the hand closes (the no-pushing rule): its start position
        self.p_free0 = np.asarray(ctx.scene.obj(self.obj).pos, float).copy() if not c else None
        jt = (c.get("joint") or {}).get("type", "slide")
        self.q_tol = float(self.T["bw_moved_m"]) if jt == "slide" else math.radians(float(self.T["bw_moved_deg"]))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, self.shape.efforts.get(ch, 0.05))

    def _close(self, ctx, why: str, g: dict) -> None:
        self.phase, self.t_close = "close", ctx.t
        self.q_close_from = commanded(ctx, self.names)
        self.t_expected_end = ctx.t + self.T["bw_close_T"]
        # the seat: the wrist rolled from the descent's end onto the grip pose (measured bar) while the fingers close
        drv = ArmDriver.of(ctx, self.side)
        p_s, R_s = _bar_to_world(ctx, self.obj, *self.plan["P_seat_bar"])
        drv.track.add(ctx.t, float(self.T["bw_seat_T"]), p=p_s - drv.seek * drv.seek_dir - drv.press, R=R_s,
                      label="barwrap_seat")
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="close", why=why,
                 seek_mm=round(ArmDriver.of(ctx, self.side).seek * 1e3, 1), segs={k: round(v, 2) for k, v in g.items()})

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        track_done = t >= drv.track.t_end - 0.05
        drv.homing = self.phase == "seek"
        drv.homing_mask = None
        if self.phase == "seek":
            col = g.get("index", 0.0) + g.get("middle", 0.0)
            face = sum(sum(hand_forces_any(ctx, s, e).values()) for e in self.mount)
            if self.retry is not None:
                r = self.retry
                u = min(1.0, (t - r["t0"]) / 0.3)
                drv.seek = r["seek0"] - M.minjerk(u) * r["up"]
                drv.press = r["press0"] + M.minjerk(u) * r["shift"]
                if u >= 1.0:
                    self.retry = None
            elif col >= self.T["block_N"] and drv.seek < 0.7 * self.target and self.n_retry < int(self.T["bw_retries"]):
                self.n_retry += 1
                self.retry = {"t0": t, "seek0": drv.seek, "up": min(drv.seek, 0.006), "press0": drv.press.copy(),
                              "shift": float(self.T["bw_shift"]) * self.yB}
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="seek_retry", why="column_on_bar",
                         n=self.n_retry, seek_mm=round(drv.seek * 1e3, 1), segs={k: round(v, 2) for k, v in g.items()})
            elif face >= self.T["face_N"] and drv.seek < 0.7 * self.target and self.n_retry < int(self.T["bw_retries"]):
                self.n_retry += 1
                self.retry = {"t0": t, "seek0": drv.seek, "up": min(drv.seek, 0.004), "press0": drv.press.copy(),
                              "shift": -float(self.T["bw_shift"]) * self.yB}
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="seek_retry", why="face", n=self.n_retry,
                         seek_mm=round(drv.seek * 1e3, 1), face=round(face, 2))
            elif track_done:
                if drv.seek < self.target:
                    drv.seek = min(self.target, drv.seek + self.T["bw_seek_mm_s"] * 1e-3 * ctx.dt)
                else:
                    self._close(ctx, "depth", {**g, "face": face})
            if self.phase == "seek" and col >= self.T["block_N"] and drv.seek >= 0.7 * self.target:
                self._close(ctx, "column_blocked_late", {**g, "face": face})
            if self.phase == "seek" and self.q0 is not None and abs(joint_q(ctx, self.obj) - self.q0) > self.q_tol:
                self._close(ctx, "fixture_moved", {**g, "face": face})     # pressing a yielding handle (a lever)
            if (self.phase == "seek" and self.p_free0 is not None and float(np.linalg.norm(
                    np.asarray(ctx.scene.obj(self.obj).pos, float) - self.p_free0)) > float(self.T["bw_moved_m"])):
                self._close(ctx, "object_moved", {**g, "face": face})      # a free object nudged: close now
            if (self.phase == "seek" and drv.seek >= float(self.T["bw_touch_frac"]) * self.target
                    and sum(v for k, v in g.items() if k != "thumb") >= float(self.T["bw_touch_N"])):
                self._close(ctx, "touch", {**g, "face": face})              # seated on the bar's top
            if self.phase == "seek" and t - self.t0 > self.T["bw_seek_timeout_s"]:
                self._close(ctx, "seek_timeout", {**g, "face": face})
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", self.T["stiff_arm"])
        if self.phase == "seek":
            write(ctx, blend(self.q_from, self.shape.at(0.0), M.minjerk((t - self.t0) / 0.25)))
            return Status.RUNNING
        u = (t - self.t_close) / self.T["bw_close_T"]
        q = self.shape.at((1.0 + float(self.T["close_squeeze"])) * min(1.0, u))
        q = blend(self.q_close_from, q, M.minjerk(u / 0.3)) if u < 0.3 else q
        wt = M.minjerk((u - 0.45) / 0.55)                   # the thumb closes over the second half
        q0, q1 = self.shape.at(0.0), self.shape.at(1.0 + 0.5 * float(self.T["close_squeeze"]))
        for k in self.thumb:
            if k in q0 and k in q1:
                q[k] = q0[k] + wt * (q1[k] - q0[k])
        write(ctx, q)
        g3 = _hand_seg_forces(ctx, s, self.obj, 0.3)
        n3 = sum(f in g3 for f in SEG)
        self.held_since = (t if self.held_since is None else self.held_since) if (n3 >= 2 and u >= 1.0) else None
        if self.held_since is not None and t - self.held_since >= 0.15 and self._preload(ctx, t, g3):
            ctx.blackboard[f"grasp_shape_{self.obj}"] = self.shape
            p_h, R_h = link_pose(ctx, hand_link(s))
            p_o, R_o = obj_pose(ctx, self.obj)
            ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
            from hoigenbench.skills.grasp import thumb_check
            ok, viol = thumb_check(ctx, self.shape, s)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", thumb_ok=ok, thumb_viol=viol,
                     contacts={k: round(v, 2) for k, v in g.items()})
            return Status.DONE
        # (the preload against a catch may take up to bw_preload_s: the timeout waits for it; before, 3 grips with
        # 20-30 N were failed at 1.6 s mid-preload)
        t_fail = self.T["bw_close_T"] + 1.0 + (float(self.T["bw_preload_s"]) if getattr(self, "_pl_t0", None) is not None else 0.0)
        if u > 1.0 and t - self.t_close > t_fail:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", contacts={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


def _bw_preload(self, ctx, t: float, g: dict) -> bool:
    """BarWrapGrasp: before the hand pulls, the grip is squeezed up to `bw_preload_frac` of WrapHandleHold's goal
    (margin x the force the mechanism needs now: a cabinet door's magnetic catch ~21 N at the handle) at the
    regulator's rate, for at most `bw_preload_s` (people tighten their grip before they pull against a catch). True
    when done (or nothing to preload)."""
    need = _need_N(ctx, self.obj, self.T)
    goal = max(float(self.T["grip_floor_N"]), float(self.T["grip_margin"]) * need)
    F = float(sum(g.values()))
    if getattr(self, "_pl_t0", None) is None:
        self._pl_t0, self._pl_eff = t, float(self.T["effort_close"])
        if F >= float(self.T["bw_preload_frac"]) * goal:
            return True
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="preload", F=round(F, 2), goal=round(goal, 2))
    if F >= float(self.T["bw_preload_frac"]) * goal or t - self._pl_t0 >= float(self.T["bw_preload_s"]):
        ctx.mark(skill=self.name, side=self.side, obj=self.obj, event="preloaded", F=round(F, 2), goal=round(goal, 2),
                 eff=round(self._pl_eff, 3), s=round(t - self._pl_t0, 2))
        return True
    self._pl_eff = float(np.clip(self._pl_eff + float(self.T["bw_preload_k"]) * (goal - F) * ctx.dt,
                                 self.T["wrap_effort_min"], self.T["wrap_effort_max"]))
    for ch in GRIPS:
        if ch.startswith(self.side + "_") and ch.split("_")[1] in SEG:
            ctx.cmd.effort(ch, self._pl_eff)
    return False


BarWrapGrasp._preload = _bw_preload


class BarWrapRelease(Skill):
    """Let go of a bar wrap, contact-gated, by the planned approach reversed: (1) the thumb back to its clear posture
    with the arm held still (0.3 s); (2) the long fingers back to the preshape (arm still) at the effort floor, until the
    hand's normal force on the handle is < release_open_N (1 N) for 0.1 s (if not after 0.8 s: every finger opened a
    further 20 deg of PIP; after 0.6 s more: on anyway, logged); (3) back out along the planned descent reversed
    (measured hand orientation x the shape's approach direction) by b0 + 30 mm; (4) away from the face 40 mm. DONE when
    the hand has been off the handle 0.2 s after the withdrawal; the fixture joint's motion during the release is
    logged (event "released", joint_motion)."""
    name = "barwrap_release"

    def __init__(self, side: str, obj: str, plan: dict, T: dict, back_T: float = 0.7, timeout_s: float = 5.0):
        self.side, self.obj, self.plan, self.T, self.back_T, self.timeout_s = side, obj, plan, dict(T), back_T, timeout_s
        self.shape = plan["shape"]
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        self.unload_mm = unload_push(ctx, s, self.obj) if self.T.get("bw_release_unload", True) else None
        self.tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk, drv.homing = False, False
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.q_to = dict(self.q_from)
        self.q_to.update({k: v for k, v in self.plan["q_thumb_clear"].items() if k in self.q_to})
        self.t_blend, self.T_blend = ctx.t, 0.3
        self.phase, self.t0 = "thumb", ctx.t
        self.free_since, self.t_back, self.wide = None, None, False
        self.q_joint0 = joint_q(ctx, self.obj) if fixture_const(ctx, self.obj) else None
        self.q_joint_max = 0.0
        self.q_joint_start, self.n_drag = None, 0
        self.jtype = ((fixture_const(ctx, self.obj) or {}).get("joint") or {}).get("type", "slide")
        floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, floor)

    def _to(self, ctx, q: dict, T: float) -> None:
        self.q_from, self.q_to, self.t_blend, self.T_blend = commanded(ctx, self.names), dict(q), ctx.t, T

    def _open_q(self, extra_deg: float = 0.0) -> dict:
        q = dict(self.shape.at(0.0))
        q.update(self.plan["q_thumb_clear"])
        if extra_deg:
            for f in ("index", "middle", "ring", "little"):
                k = f"{self.side}_{f}_curl"
                if k in q:
                    q[k] = max(self.shape.lo.get(k, -1.0), q[k] - math.radians(extra_deg) * 1.4)
        return q

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, blend(self.q_from, self.q_to, M.minjerk((t - self.t_blend) / self.T_blend)))
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 0.9)
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        # the gate counts the digits that reach round the bar (thumb in front, index / middle behind it); ring and little
        # rest on the bar's top by plan and lift off it with the back-out (seed 2: ring 1 N kept the gate shut)
        Fg = float(sum(v for k, v in g.items() if k in ("thumb", "index", "middle")))
        if self.q_joint0 is not None:
            self.q_joint_max = max(self.q_joint_max, abs(joint_q(ctx, self.obj) - self.q_joint0))
        if self.phase == "thumb":
            if t - self.t_blend >= self.T_blend:
                self.phase = "open"
                self._to(ctx, self._open_q(), 0.35)
            return Status.RUNNING
        if self.phase == "open":
            free = Fg < float(self.T["release_open_N"])
            self.free_since = (t if self.free_since is None else self.free_since) if free else None
            settled = t - self.t_blend >= self.T_blend
            if settled and self.free_since is not None and t - self.free_since >= 0.1:
                self._back(ctx, F, g, in_contact=False)
            elif settled and not self.wide and t - self.t_blend >= self.T_blend + 0.8:
                # still on the bar: every finger opened a further 20 deg of PIP (the middle phalanges swing off the bar's
                # back toward the face; 3 / 3 released with no joint motion)
                self.wide = True
                self._to(ctx, self._open_q(20.0), 0.3)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="open_wide", F=round(F, 2),
                         segs={k: round(v, 2) for k, v in g.items()})
            elif self.wide and settled and t - self.t_blend >= self.T_blend + 0.6:
                self._back(ctx, F, g, in_contact=True)
            return Status.RUNNING
        if self.phase == "regrip":                          # a drag was felt: arm held, fingers opened wide, then on
            if t - self.t_blend >= 0.4:
                self._back(ctx, F, g, in_contact=Fg >= float(self.T["release_open_N"]))
            return Status.RUNNING
        if self.phase == "back" and self._touch_guard_on(ctx):
            # a long finger still hooked behind the bar during the withdrawal (door seeds 124 / 131: the middle
            # finger caught the bar's back at 10-18 N, the closed door could not move, so the drag guard never fired and
            # the hand stalled; seed 134: the "away" move then pulled the door open). Felt, not seen: stop where the arm
            # is, open every finger further, withdraw again (the drag guard's response, triggered by touch)
            # only when the withdrawal is held back (the hand lags its commanded path by > bw_touch_guard_lag_m): a finger
            # that presses the bar while it opens and slides along it (tuning seeds 3 / 5 / 6, index 25-44 N) is
            # not hooked, and stopping for it broke three clean releases
            Fl = max((v for k, v in g.items() if k in SEG), default=0.0)
            lag = 0.0
            if getattr(self, "p_back0", None) is not None:
                dc = self.tr.at(t)[0] - self.p_back0[1]
                dm = link_pose(ctx, hand_link(s))[0] - self.p_back0[0]
                n_dc = float(np.linalg.norm(dc))
                lag = n_dc - float(dm @ dc) / n_dc if n_dc > 0.005 else 0.0
            self.touch_since = (t if getattr(self, "touch_since", None) is None else self.touch_since) \
                if (Fl >= float(self.T["bw_touch_guard_N"]) and lag > float(self.T["bw_touch_guard_lag_m"])) else None
            if (self.touch_since is not None and t - self.touch_since >= 0.1
                    and getattr(self, "n_touch", 0) < int(self.T["bw_touch_guard_retries"])):
                self.n_touch = getattr(self, "n_touch", 0) + 1
                self.touch_since = None
                drv.to_wrist(ctx, rebase=True)
                self.tr = drv.track
                self.phase = "regrip"
                self._to(ctx, self._open_q(20.0 * self.n_touch + (0.0 if self.wide else 20.0)), 0.3)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="touch_guard", n=self.n_touch,
                         segs={k: round(v, 2) for k, v in g.items()})
                return Status.RUNNING
        if (self.q_joint0 is not None and self.n_drag < int(self.T["bw_drag_retries"]) and self.q_joint_start is not None
                and abs(joint_q(ctx, self.obj) - self.q_joint_start) > self._drag_tol()):
            # the withdrawal is moving the fixture (a finger still behind the bar): stop where the arm is, open every
            # finger a further 20 deg and the thumb clear, then withdraw again (people feel the drawer come and let go)
            self.n_drag += 1
            drv.to_wrist(ctx, rebase=True)
            self.tr = drv.track
            self.phase = "regrip"
            self._to(ctx, self._open_q(20.0 * self.n_drag + (0.0 if self.wide else 20.0)), 0.3)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="drag", n=self.n_drag,
                     dq=round(joint_q(ctx, self.obj) - self.q_joint_start, 4), segs={k: round(v, 2) for k, v in g.items()})
            return Status.RUNNING
        thr = float(self.T["release_free_N"])
        self.free_since = None if F >= thr else (t if self.free_since is None else self.free_since)
        if t >= self.t_back and self.free_since is not None:
            self.t_expected_end = self.free_since + 0.2
            if t - self.free_since >= 0.2:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="released", unload_mm=self.unload_mm, n_drag=self.n_drag,
                         joint_motion=None if self.q_joint0 is None else round(self.q_joint_max, 4))
                return Status.DONE
        return Status.RUNNING

    def _drag_tol(self) -> float:
        return float(self.T["bw_drag_tol_m"]) if self.jtype == "slide" else math.radians(self.T["bw_drag_tol_deg"])

    def _touch_guard_on(self, ctx) -> bool:
        v = self.T.get("bw_touch_guard", "auto")
        if v == "auto":
            c = fixture_const(ctx, self.obj) or {}
            return c.get("fixture", "free") in tuple(self.T.get("bw_touch_guard_fixtures") or ())
        return bool(v)

    def _back(self, ctx, F: float, g: dict, in_contact: bool) -> None:
        """Unseat (the wrist from where the hand is onto the planned descent's end pose, relative to the measured bar:
        where the preshape's swept clearance was planned), then back out along the planned descent reversed, then
        away from the face; one blended path (overlapping segments)."""
        s = self.side
        self.phase = "back"
        if self.q_joint0 is not None:
            self.q_joint_start = joint_q(ctx, self.obj)
        if in_contact:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="back_in_contact", F=round(F, 2),
                     segs={k: round(v, 2) for k, v in g.items()})
        RB = bar_frame(ctx, self.obj)[1]
        p_e, R_e = _bar_to_world(ctx, self.obj, *self.plan["P_end_bar"])
        d = -(RB @ np.asarray(self.plan["d_app_bar"], float))
        d /= max(float(np.linalg.norm(d)), 1e-9)
        out = RB @ np.asarray(self.plan["out_bar"], float)
        tr = self.tr
        pm = link_pose(ctx, hand_link(s))[0]
        self.p_back0 = (pm.copy(), tr.at(ctx.t)[0].copy())   # touch guard: progress of the withdrawal from here
        if self.T.get("bw_release_unseat"):
            off = tr.p_end - pm                              # the commanded-minus-measured offset (sag / load) kept
            T_u = float(self.T["bw_unseat_T"])
            t1 = tr.add(ctx.t, T_u, p=p_e + off, R=R_e, label="barwrap_release_unseat")
            p1 = p_e + off + (float(self.plan["b0"]) + 0.03) * d
            t2 = tr.add(t1 - 0.25 * T_u, self.back_T, p=p1, label="barwrap_release_back")
        else:                                                # back out from where the hand is
            p1 = tr.p_end + (float(self.plan["b0"]) + 0.03) * d
            t2 = tr.add(ctx.t, self.back_T, p=p1, label="barwrap_release_back")
        # away from the face: 40 mm on the drawer / lever; farther on a cabinet door / a free vessel, so that the
        # fingertips end in front of the bar (door seed 134: after a clean release Home swept the fingers
        # through the bar 40 mm out and flung the door open to 95 deg)
        c_ = fixture_const(ctx, self.obj) or {}
        away = float((self.T.get("bw_release_away_by_fixture") or {}).get(c_.get("fixture", "free"), 0.04))
        self.t_back = tr.add(t2 - 0.15 * self.back_T, 0.5 * self.back_T * max(1.0, away / 0.04) ** 0.5,
                             p=p1 + away * out, label="barwrap_release_away")
        ctx.mark(skill=self.name, side=s, obj=self.obj, event="back", F=round(F, 2), t_open=round(ctx.t - self.t0, 3),
                 unseat_mm=round(float(np.linalg.norm(p_e - pm)) * 1e3, 1), dir=[round(float(v), 3) for v in d])


def barwrap_steps(obj: dict, name: str, side: str, ctx, T: dict) -> api.GraspSteps:
    """Reach (to b0 back along the planned descent) -> BarWrapGrasp -> WrapHandleHold (grip scaled to need); release
    BarWrapRelease; actuate as for the hook (Actuate: the handle frame along the joint path)."""
    import time as _time
    t0 = _time.perf_counter()
    plan = plan_barwrap(ctx, side, name, T)
    shape = plan["shape"]
    p_rel, R_rel = plan["P_end_bar"]
    b0 = float(plan["b0"])
    ctx.mark(event="handle_plan", obj=name, side=side, grasp="wrap", s=plan["s"], station=plan["station"],
             clear_mm=round(plan["clear_mm"], 2), why=plan["why"], pen_mm=round(plan["pen_mm"], 3), sides=plan["sides"],
             x=[round(float(v), 4) for v in plan["x"]], fits_mm=plan["fits_mm"], thumb_ok=plan["thumb_ok"],
             thumb_viol=plan["thumb_viol"], plan_s=round(_time.perf_counter() - t0, 2),
             **({"reach_rows": plan["reach_rows"]} if plan.get("reach_rows") is not None else {}),
             c_hand_mm=[round(float(v) * 1e3, 2) for v in plan["geo"]["c"]],
             P_end_bar=[[round(float(v), 5) for v in plan["P_end_bar"][0]], np.round(plan["P_end_bar"][1], 5).tolist()],
             P_seat_bar=[[round(float(v), 5) for v in plan["P_seat_bar"][0]], np.round(plan["P_seat_bar"][1], 5).tolist()],
             d_app_bar=[round(float(v), 4) for v in plan["d_app_bar"]])

    def goal(cx):
        p, R = _bar_to_world(cx, name, p_rel, R_rel)
        d = bar_frame(cx, name)[1] @ plan["d_app_bar"]
        return Pose(p - b0 * d, R, {"kind": "barwrap", "obj": name})
    S = side
    free = fixture_const(ctx, name) is None
    # a free vessel can topple (Reach's tilt check stays on) and is approached slowly at the end (the power family's
    # v1.2 default for free objects, approach_v_max 0.15 m/s); a fixture keeps v2's reach
    rkw = ({"approach_v_max": float(T["bw_free_approach_v"])} if free else {"tilt_fail_deg": 1e9})
    fh = ctx.blackboard.get(f"handle_free_{name}") if free else None
    if free and fh is not None and T.get("bw_free_target_keepout"):
        # the opt-in Reach(target_keepout) (skills/reach.py TARGET_KEEPOUT): the vessel's body (a capsule of the
        # wall's radius up the axis) is a keep-out for the hand during the reach, the grip's neighbourhood exempt (before:
        # the reach excluded the target from its keep-outs and knocked the mug 27-558 mm on 2 / 4 starts)
        z_lo, z_hi = fh["wall_z"]
        c_g = np.asarray(fh["p0"], float) + 0.5 * float(fh["L"]) * np.asarray(fh["axis"], float)
        tk = {"shapes": [{"kind": "capsule", "a": (0.0, 0.0, z_lo + fh["r_wall"]), "b": (0.0, 0.0, max(z_lo + fh["r_wall"], z_hi - fh["r_wall"])),
                          "r": float(fh["r_wall"])}],
              "exclude": [{"c": tuple(float(v) for v in c_g), "r": 0.5 * float(fh["L"]) + float(T["bw_free_tk_excl_m"])}]}
        tk.update(T.get("bw_free_tk_kw") or {})
        rkw["target_keepout"] = tk
    rkw.update(_reach_kw(T))                            # opt-in (R2s)
    steps = [
        Step(f"{S}_reach", Reach(S, goal=goal, shape=shape, size=None, trunk=True, obj=name,
                                 standoff=float(T["bw_reach_standoff"]), lead=float(T["reach_lead"]),
                                 arrive_m=float(T["reach_arrive_m"]), **rkw), lane=S),
        Step(f"{S}_hook", BarWrapGrasp(S, name, plan, T), lane=S, after=f"{S}_reach", overlap_s=0.15),
        Step(f"{S}_hold", WrapHandleHold(S, name, shape, T), lane=f"{S}_hand", after=f"{S}_hook",
             until=api.hold_until(name)),
    ]

    def release(after: str) -> list:
        return [Step(f"{S}_release", BarWrapRelease(S, name, plan, T), lane=S, after=after,
                     when=api.step_over(f"{S}_hold"))]
    T_all = T

    def act(n: str, q_target, *, after: str, T=None, hold_T: float = 0.0) -> list:
        return actuate(name, side, q_target, after=after, tune=dict(T_all, actuate_unload=bool(T_all["bw_actuate_unload"]),
                                                                   actuate_reanchor=bool(T_all["bw_actuate_reanchor"])),
                       hold_T=hold_T, step_name=n)
    gs = api.GraspSteps(steps, f"{S}_hold", release, grasped_step=f"{S}_hook", grasp_type=2, shape=shape,
                        meta={"grasp": "wrap", "s": plan["s"], "station": plan["station"],
                              "clear_mm": round(plan["clear_mm"], 2), "fits_mm": plan["fits_mm"],
                              "x": [round(float(v), 4) for v in plan["x"]], "thumb_ok": plan["thumb_ok"], "actuate": act})
    gs.actuate = act
    return gs


# ---- the knob: a tripod on the skirt (Feix 14; catalog stove_knob: Bullock et al. 2013 "small
# knobs"), turned with the forearm. STATUS: NOT WORKING, opt-in only (TUNE knob="off"; applicable() stays 0 for
# knobs): the plan's pad fit leaves 8-18 mm residuals on every candidate azimuth / pitch and the arm does not reach the
# turn for most of them (knob rig seed 0, 2026-11-14); never run in physics. Kept as the starting point ------------------------------------------------------------------------------------------
# The thumb, index and middle pads on the skirt's rim at mid height (thumb opposite the two fingers), the hand in front
# of the knob, palm toward the panel. The plan solves, on the private model, the hand pose (its position and a small tilt;
# its roll about the knob axis = the thumb's azimuth, a candidate) and the three digits' joints so that the pads sit on
# the rim, for every candidate azimuth; the azimuth kept is the one the arm reaches at the start, half-way and at the end
# of the turn (the hand carried rigidly with the knob) with the forearm and wrist nearest mid-range. Approach along the
# knob axis with the pads backed off the rim; closure to the rim + a squeeze at the closing effort; the grip is regulated
# to the need (the running torque + the detent at the measured angle / rim radius / skin friction, x margin 2.0:
# chosen); the turn is Actuate (the handle frame on its hinge arc, the hand following); release: pads open with the arm
# still until < 1 N, then out along the axis.
KNOB_DIGITS = ("thumb", "index", "middle")
KNOB_FINGER_J = ("mcp_flex", "mcp_abd", "curl")


def knob_frame(ctx, name: str):
    """(origin on the panel, R (z = the knob axis toward the user, y = the fin's direction now), skirt radius, skirt
    height, constants) from the measured handle pose and the constants."""
    c = fixture_const(ctx, name)
    h = c["handle"]
    o = _hobj(ctx, name)
    return (np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy(), float(h["radius"]),
            float(c.get("params", {}).get("skirt_height", h.get("length", 0.037) - (h.get("fin") or {}).get("height", 0.012))), c)


def _pads(ctx, side: str, q: dict) -> dict:
    """{digit: (pulp centre in the hand frame, pad sphere radius)} for the thumb / index / middle."""
    A, B, r, names = hand_caps(ctx, side, q)
    Sx = "Right" if side == "R" else "Left"
    out = {}
    for d, F in (("thumb", "Thumb3"), ("index", "Index4"), ("middle", "Middle4")):
        i = [k for k, n in enumerate(names) if n == f"{Sx}Hand{F}_pad"]
        if i:
            out[d] = (A[i].mean(axis=0), float(r[i[0]]))
    return out


def _knob_keys(side: str) -> list:
    return ([f"{side}_{j}" for j in THUMB_J] + [f"{side}_{f}_{j}" for f in ("index", "middle") for j in KNOB_FINGER_J])


def _knob_hand_R(RK, phi_deg: float, side: str, pitch_deg: float = 45.0, tilt=(0.0, 0.0)) -> np.ndarray:
    """Hand-link rotation for the knob tripod: from a base where the palm faces the panel (dorsal +z_hand along +z_K)
    and the fingers point across the knob toward azimuth phi + 180 deg (the thumb at phi), pitched by `pitch_deg` about
    the hand's own y axis so the wrist (and forearm) come away from the panel toward the user; small tilts about K's x/y."""
    a = math.radians(phi_deg + 180.0)
    f_K = np.array([math.cos(a), math.sin(a), 0.0])
    xh = -f_K if side == "R" else f_K                     # the right hand's fingers point along -x_hand, the left's +x
    zh = np.array([0.0, 0.0, 1.0])
    yh = np.cross(zh, xh)
    R0 = np.c_[xh, yh, zh]
    Rt = _rotv([1.0, 0, 0], math.radians(tilt[0])) @ _rotv([0, 1.0, 0], math.radians(tilt[1]))
    sgn = 1.0 if side == "R" else -1.0
    return RK @ Rt @ R0 @ _rotv([0, 1.0, 0], -sgn * math.radians(pitch_deg))


def plan_knob(ctx, side: str, name: str, T: dict) -> dict:
    from scipy.optimize import least_squares
    from hoigenbench.skills.reach import keep_outs
    S = side
    hm = ctx.hands[S]
    p0, RK, rs, hs, c = knob_frame(ctx, name)
    keys = _knob_keys(S)
    m6 = math.radians(6.0)
    lo = np.array([hm.lo[k] + m6 for k in keys])
    hi = np.array([hm.hi[k] - m6 for k in keys])
    q_base = dict(hm.relaxed())
    z_t = float(T["kn_h_frac"]) * hs
    pad_r = 0.002
    J = list(ctx.info["joint_names"])
    rng = np.asarray(ctx.info["joint_ranges"], float)
    ko = keep_outs(ctx, S, exclude=(name,))

    def targets(phi, rr):
        out = {}
        for d, da in (("thumb", 0.0), ("index", 180.0 - T["kn_spread_deg"]), ("middle", 180.0 + T["kn_spread_deg"])):
            a = math.radians(phi + da)
            out[d] = np.array([rr * math.cos(a), rr * math.sin(a), z_t])
        return out

    def solve(phi, rr, x0=None, fix_pose=None, pitch=45.0):
        """least squares: x = [px, py, pz (hand origin in K), tilt x, tilt y, 11 digit joints]."""
        tg = targets(phi, rr)
        xd0 = np.clip(np.array([q_base.get(k, 0.5 * (l + h)) for k, l, h in zip(keys, lo, hi)]), lo + 1e-6, hi - 1e-6)
        if x0 is None:                                     # the hand placed so its pads' centroid sits on the targets'
            R0 = RK.T @ _knob_hand_R(RK, phi, S, pitch)
            pads0 = _pads(ctx, S, dict(q_base))
            c_h = np.mean([pads0[d][0] for d in KNOB_DIGITS], axis=0)
            c_t = np.mean([tg[d] for d in KNOB_DIGITS], axis=0)
            x0 = np.r_[c_t - R0 @ c_h, 0.0, 0.0, xd0]

        def res(x):
            pose = fix_pose if fix_pose is not None else x[:5]
            q = dict(q_base)
            q.update(dict(zip(keys, (float(v) for v in x[5:]))))
            R = RK.T @ _knob_hand_R(RK, phi, S, pitch, tilt=pose[3:5])
            pads = _pads(ctx, S, q)
            e = []
            for d in KNOB_DIGITS:
                pk = np.asarray(pose[:3]) + R @ pads[d][0]
                e.append((pk - tg[d]) * 1e3)
            return np.r_[np.concatenate(e), 0.3 * (x[5:] - xd0) / math.radians(20.0), 0.2 * np.asarray(x[3:5]) / 10.0]
        blo = np.r_[-0.15, -0.15, -0.02, -25.0, -25.0, lo]
        bhi = np.r_[0.15, 0.15, 0.25, 25.0, 25.0, hi]
        x0 = np.clip(x0, blo + 1e-9, bhi - 1e-9)
        r = least_squares(res, x0, bounds=(blo, bhi), diff_step=1e-3, max_nfev=int(T.get("kn_nfev", 600)))
        err = float(np.max(np.abs(r.fun[:9])))
        return r.x, err

    rows, best = [], None
    rr = rs + pad_r + float(T["kn_gap"])
    for phi, pitch in ((a, b) for a in T["kn_phis"] for b in T["kn_pitches"]):
        x, err = solve(phi, rr, pitch=pitch)
        q = dict(q_base)
        q.update(dict(zip(keys, (float(v) for v in x[5:]))))
        R_h = _knob_hand_R(RK, phi, S, pitch, tilt=x[3:5])
        p_h = p0 + RK @ x[:3]
        cost, ok_all, sols = 0.0, True, []
        for frac in (0.0, 0.5, 1.0):                      # the hand carried rigidly with the knob through the turn
            dq = frac * float(T["kn_turn_check"])
            Rq = _rotv(RK[:, 2], dq)
            P = Pose(p0 + Rq @ (p_h - p0), Rq @ R_h)
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            sol = kin.reachable(S, P, trunk=True, keep_out=ko, margin_deg=4.0, iters=120, hand_q=q)
            ok_all = ok_all and bool(sol.ok)
            for k, v in sol.targets.items():
                if k in J and k.startswith(S + "_") and any(k.endswith(jn) for jn in ("forearm_pron", "wrist_flex", "wrist_dev")):
                    l_, h_ = rng[J.index(k)]
                    cost += ((v - 0.5 * (l_ + h_)) / (0.5 * (h_ - l_))) ** 2
            sols.append(round(sol.pos_err_m * 1e3, 1))
        key = (0 if ok_all else 1, 0 if err < 3.0 else 1, cost + err / 3.0)
        rows.append({"phi": phi, "pitch": pitch, "fit_mm": round(err, 2), "ik_mm": sols, "ok": ok_all, "cost": round(cost, 3)})
        if best is None or key < best[0]:
            best = (key, (phi, pitch), x, err, q)
    _, (phi, pitch), x, err, q_cl = best
    # the preshape: the same hand pose, the pads backed off the rim by kn_open
    x_pre, err_pre = solve(phi, rr + float(T["kn_open"]), x0=x, fix_pose=x[:5], pitch=pitch)
    q_pre = dict(q_base)
    q_pre.update(dict(zip(keys, (float(v) for v in x_pre[5:]))))
    q_sq = dict(q_cl)
    x_sq, _ = solve(phi, rs + pad_r - float(T["kn_squeeze_m"]), x0=x, fix_pose=x[:5], pitch=pitch)
    q_sq.update(dict(zip(keys, (float(v) for v in x_sq[5:]))))
    R_h = _knob_hand_R(RK, phi, S, pitch, tilt=x[3:5])
    p_h = p0 + RK @ x[:3]
    keep = lambda qq: {k: float(v) for k, v in qq.items() if k in hm.lo}
    eff = {f"{S}_{f}": 0.04 for f in SEG}
    eff.update({f"{S}_index": T["kn_effort"], f"{S}_middle": T["kn_effort"], f"{S}_thumb": T["kn_effort_thumb"]})
    shape = HandShape("pinch", S, rs, {"knob": True, "phi": phi, "pitch": pitch, "gtype": 14}, (f"{S}_thumb", f"{S}_index", f"{S}_middle"),
                      (f"{S}_ring", f"{S}_little"), R_h.T @ (-RK[:, 2]), q_open=keep(q_pre), q_pre=keep(q_pre),
                      q_closed=keep(q_cl), q_squeezed=keep(q_sq), efforts=eff, lo=dict(hm.lo), hi=dict(hm.hi))
    return {"shape": shape, "phi": phi, "pitch": pitch, "fit_mm": err, "fit_pre_mm": err_pre, "rows": rows,
            "P_bar": (RK.T @ (p_h - p0), RK.T @ R_h), "rr": rr, "b0": float(T["kn_b0"])}


def knob_need_N(ctx, name: str, rr: float, mu: float) -> float:
    """Total pad normal force a friction grip on the rim needs now: (running torque + detent torque at the measured
    angle) / rim radius / skin friction (the knob turns by friction at the pads)."""
    from hoigenbench.sim.objects.fixtures import model_force
    c = fixture_const(ctx, name)
    j = c["joint"]
    q = joint_q(ctx, name)
    tau = float(j.get("frictionloss", 0.0)) + abs(model_force(c.get("model") or {}, q))
    det = (c.get("model") or {}).get("detent") or {}
    tau = max(tau, float(j.get("frictionloss", 0.0)) + float(det.get("tau", 0.0)))   # the detent's peak ahead
    return tau / max(rr, 1e-3) / max(mu, 1e-3)


class KnobGrasp(Skill):
    """Continue the reach (it ends b0 back along the knob axis), go in along the axis to the planned pose (wrist error
    integrated), then close the three pads from the preshape to the rim and on into the squeeze over close_T. DONE when
    the thumb and >= 1 finger press the knob (>= 0.3 N) for 0.15 s after the closure; FAILED 1 s later without."""
    name = "knob_grasp"

    def __init__(self, side: str, obj: str, plan: dict, T: dict, timeout_s: float = 6.0):
        self.side, self.obj, self.plan, self.T, self.timeout_s = side, obj, plan, dict(T), timeout_s
        self.shape = plan["shape"]
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        _, RK, _, _, _ = knob_frame(ctx, self.obj)
        drv.seek_dir = -RK[:, 2]
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.t0, self.phase, self.t_close, self.held_since = ctx.t, "seek", None, None
        self.target = float(self.plan["b0"])
        self.t_expected_end = max(tr.t_end, ctx.t) + self.target / (self.T["kn_seek_mm_s"] * 1e-3) + self.T["kn_close_T"]
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, self.shape.efforts.get(ch, 0.04))

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        drv.homing = self.phase == "seek"
        drv.homing_mask = None
        if self.phase == "seek":
            if t >= drv.track.t_end - 0.05:
                if drv.seek < self.target:
                    drv.seek = min(self.target, drv.seek + self.T["kn_seek_mm_s"] * 1e-3 * ctx.dt)
                else:
                    self.phase, self.t_close, self.q_c0 = "close", t, commanded(ctx, self.names)
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="close", why="depth",
                             segs={k: round(v, 2) for k, v in g.items()})
            if self.phase == "seek" and sum(g.values()) >= 2.0 and drv.seek > 0.5 * self.target:
                self.phase, self.t_close, self.q_c0 = "close", t, commanded(ctx, self.names)
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="close", why="touch",
                         segs={k: round(v, 2) for k, v in g.items()})
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        if self.phase == "seek":
            write(ctx, blend(self.q_from, self.shape.at(0.0), M.minjerk((t - self.t0) / 0.25)))
            return Status.RUNNING
        u = (t - self.t_close) / self.T["kn_close_T"]
        write(ctx, self.shape.at((1.0 + float(self.T["kn_close_squeeze"])) * min(1.0, M.minjerk(u))))
        g3 = _hand_seg_forces(ctx, s, self.obj, 0.3)
        ok = "thumb" in g3 and ("index" in g3 or "middle" in g3)
        self.held_since = (t if self.held_since is None else self.held_since) if (ok and u >= 1.0) else None
        if self.held_since is not None and t - self.held_since >= 0.15:
            p_h, R_h = link_pose(ctx, hand_link(s))
            p_o, R_o = obj_pose(ctx, self.obj)
            ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
            from hoigenbench.skills.grasp import thumb_check
            okt, viol = thumb_check(ctx, self.shape, s)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", thumb_ok=okt, thumb_viol=viol,
                     contacts={k: round(v, 2) for k, v in g.items()})
            return Status.DONE
        if u > 1.0 and t - self.t_close > self.T["kn_close_T"] + 1.0:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", contacts={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class KnobHold(HandleHold):
    """The tripod kept on the rim with the pads' total normal force regulated to margin x knob_need_N (chosen margin
    grip_margin 2.0); FAILED when the thumb or both fingers leave the knob for lose_s."""
    name = "knob_hold"

    def __init__(self, side, obj, shape, T, rr: float, lose_s: float = 0.25):
        super().__init__(side, obj, shape, T, lose_s)
        self.rr = rr

    def start(self, ctx):
        super().start(ctx)
        self.eff = float(self.T["kn_effort"])

    def step(self, ctx):
        s, t = self.side, ctx.t
        write(ctx, blend(self.q_from, self.shape.at(1.0 + float(self.T["kn_hold_squeeze"])), M.minjerk((t - self.t0) / 0.3)))
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        need = knob_need_N(ctx, self.obj, self.rr, float(self.T["kn_mu"]))
        goal = max(float(self.T["grip_floor_N"]), float(self.T["grip_margin"]) * need)
        self.eff = float(np.clip(self.eff + self.T["grip_k"] * (goal - F) * ctx.dt, self.T["wrap_effort_min"],
                                 self.T["wrap_effort_max"]))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                d = ch.split("_")[1]
                ctx.cmd.effort(ch, self.eff if d in ("index", "middle") else
                               (max(float(self.T["kn_effort_thumb_min"]), self.eff) if d == "thumb" else 0.04))
        ok = "thumb" in g and ("index" in g or "middle" in g)
        self.lost = (t if self.lost is None else self.lost) if not ok else None
        self.n += 1
        if self.n % 6 == 1:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F=round(F, 2), need=round(need, 2),
                     goal=round(goal, 2), eff=round(self.eff, 3), segs={k: round(v, 2) for k, v in g.items()},
                     q=round(joint_q(ctx, self.obj), 4) if fixture_const(ctx, self.obj) else None)
        if self.lost is not None and t - self.lost >= self.lose_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost", segs={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class KnobRelease(Skill):
    """Open the pads to the preshape with the arm still (effort floor) until the hand presses the knob < 1 N for 0.1 s
    (or 0.8 s), then out along the knob axis by b0 + 20 mm; DONE when off the knob 0.2 s after."""
    name = "knob_release"

    def __init__(self, side: str, obj: str, plan: dict, T: dict, timeout_s: float = 4.0):
        self.side, self.obj, self.plan, self.T, self.timeout_s = side, obj, plan, dict(T), timeout_s
        self.shape = plan["shape"]
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        self.tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk, drv.homing = False, False
        self.names = hand_actuators(ctx, s)
        self.q0 = commanded(ctx, self.names)
        self.t0, self.phase, self.t_back, self.free_since = ctx.t, "open", None, None
        self.q_joint0 = joint_q(ctx, self.obj)
        self.q_joint_max = 0.0
        floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, floor)

    def step(self, ctx):
        s, t = self.side, ctx.t
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, blend(self.q0, self.shape.at(-0.0), M.minjerk((t - self.t0) / 0.35)))
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 0.9)
        self.q_joint_max = max(self.q_joint_max, abs(joint_q(ctx, self.obj) - self.q_joint0))
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        if self.phase == "open":
            if (t - self.t0 >= 0.35 and F < float(self.T["release_open_N"])) or t - self.t0 >= 1.15:
                self.phase = "back"
                _, RK, _, _, _ = knob_frame(ctx, self.obj)
                tr = self.tr
                p1 = tr.p_end + (float(self.plan["b0"]) + 0.02) * RK[:, 2]
                self.t_back = tr.add(t, 0.6, p=p1, label="knob_release_back")
                if F >= float(self.T["release_open_N"]):
                    ctx.mark(skill=self.name, side=s, obj=self.obj, event="back_in_contact", F=round(F, 2))
            return Status.RUNNING
        self.free_since = None if F >= float(self.T["release_free_N"]) else (t if self.free_since is None else self.free_since)
        if t >= self.t_back and self.free_since is not None:
            self.t_expected_end = self.free_since + 0.2
            if t - self.free_since >= 0.2:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="released", joint_motion=round(self.q_joint_max, 4))
                return Status.DONE
        return Status.RUNNING


def knob_steps(obj: dict, name: str, side: str, ctx, T: dict) -> api.GraspSteps:
    import time as _time
    t0 = _time.perf_counter()
    plan = plan_knob(ctx, side, name, T)
    shape = plan["shape"]
    p_rel, R_rel = plan["P_bar"]
    b0 = float(plan["b0"])
    ctx.mark(event="handle_plan", obj=name, side=side, grasp="knob_tripod", phi=plan["phi"], pitch=plan["pitch"], fit_mm=round(plan["fit_mm"], 2),
             fit_pre_mm=round(plan["fit_pre_mm"], 2), rows=plan["rows"], plan_s=round(_time.perf_counter() - t0, 2))

    def goal(cx):
        p0, RK, _, _, _ = knob_frame(cx, name)
        return Pose(p0 + RK @ p_rel + b0 * RK[:, 2], RK @ R_rel, {"kind": "knob", "obj": name})
    S = side
    steps = [
        Step(f"{S}_reach", Reach(S, goal=goal, shape=shape, size=None, trunk=True, obj=name, standoff=0.04,
                                 lead=float(T["reach_lead"]), arrive_m=float(T["reach_arrive_m"]), tilt_fail_deg=1e9, **_reach_kw(T)), lane=S),
        Step(f"{S}_hook", KnobGrasp(S, name, plan, T), lane=S, after=f"{S}_reach", overlap_s=0.15),
        Step(f"{S}_hold", KnobHold(S, name, shape, T, plan["rr"]), lane=f"{S}_hand", after=f"{S}_hook",
             until=api.hold_until(name)),
    ]

    def release(after: str) -> list:
        return [Step(f"{S}_release", KnobRelease(S, name, plan, T), lane=S, after=after, when=api.step_over(f"{S}_hold"))]
    T_all = T

    def act(n: str, q_target, *, after: str, T=None, hold_T: float = 0.0) -> list:
        return actuate(name, side, q_target, after=after, tune=dict(T_all, actuate_hinge_T_per_rad_v1=T_all["kn_T_per_rad"]),
                       hold_T=hold_T, step_name=n)
    gs = api.GraspSteps(steps, f"{S}_hold", release, grasped_step=f"{S}_hook", grasp_type=14, shape=shape,
                        meta={"grasp": "knob_tripod", "phi": plan["phi"], "fit_mm": round(plan["fit_mm"], 2), "actuate": act})
    gs.actuate = act
    return gs


# ---- the knob by its fin, lateral (key) pinch (Feix 16) ---------------------------------------------------------------
# The fin between the thumb pad and the radial side of the curled index (a key grip: the middle / ring / little curled
# beside it), the hand's distal direction into the panel along the knob axis, so the turn is the forearm's roll (people
# turn a key or a fin knob so; Bullock et al. 2013 list the lateral pinch for small knobs, the catalog's stove_knob
# grasps). Why not the tripod on the 51 mm skirt: its pad fit does not converge on this hand (8-18 mm); the hand's
# natural opposition is the thumb pad against the index's radial side (the model's tripod pads face 90 deg apart), and
# a fin gives form closure in the turning direction where a skirt needs friction.
# Planner (private model, knob frame K: z = the axis out of the panel, y = the fin's direction now): least squares on the
# hand pose (bounded +-20 deg round a grid start) + thumb (5) + index (3) joints: the index's most radial capsule point
# on the fin's +sig face, its phalanx along the fin and centred on the axis (a line contact that resists both turning
# senses), the thumb pad on the -sig face facing it, every other collider >= 2 mm off the skirt / fin / panel, the wrist
# out of the panel and the forearm toward the shoulder (a reach proxy), the thumb's MCP / IP in the hand-v3 pad window.
# Grid: sig (which face the index takes) x alpha (the wrist tilted in the fin's plane) x beta (roll about the wrist
# axis); the IK of the grip pose carried rigidly along the planned turn (10 deg steps, warm-started) picks the winner
# (reachable all along first, then the worst arm-posture cost + fit / 3). Every number chosen unless cited.
KL_IJ = ("mcp_flex", "mcp_abd", "curl")


def _sdf_box(P, h):
    q = np.abs(P) - h
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0)


def _sdf_cyl(P, R, z0, z1):
    rho = np.linalg.norm(P[..., :2], axis=-1)
    q = np.stack([rho - R, np.abs(P[..., 2] - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0)], -1)
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0)


def _pad_point(A, B, r, names, Sx: str, F: str):
    """(pad ring centre, outward normal, sphere radius) of digit body F's pad in the hand frame."""
    ip = [k for k, n in enumerate(names) if n == f"{Sx}Hand{F}_pad"]
    ic = [k for k, n in enumerate(names) if n == f"{Sx}Hand{F}"]
    c = A[ip].mean(axis=0)
    a, b = A[ic[0]], B[ic[0]]
    u = b - a
    s = float(np.clip((c - a) @ u / max(float(u @ u), 1e-12), 0, 1))
    n = c - (a + s * u)
    return c, n / max(float(np.linalg.norm(n)), 1e-9), float(r[ip[0]])


class KnobLateralPlanner:
    def __init__(self, ctx, side: str, name: str, T: dict):
        self.ctx, self.S, self.name, self.T = ctx, side, name, T
        p0, RK, rs, hs, c = knob_frame(ctx, name)
        fin = c["handle"]["fin"]
        self.p0, self.RK, self.rs, self.hs, self.c = p0, RK, rs, hs, c
        self.fl, self.fw, self.fh = float(fin["length"]), float(fin["width"]), float(fin["height"])
        hm = ctx.hands[side]
        self.hm, S = hm, side
        self.keys = [f"{S}_{j}" for j in THUMB_J] + [f"{S}_index_{j}" for j in KL_IJ]
        m6 = math.radians(6.0)
        self.lo = np.array([hm.lo[k] + m6 for k in self.keys])
        self.hi = np.array([hm.hi[k] - m6 for k in self.keys])
        qb = dict(hm.relaxed())
        for f in ("middle", "ring", "little"):          # curled beside the index (key grip)
            qb[f"{S}_{f}_mcp_flex"] = math.radians(T["kl_fist_mcp_deg"])
            k = f"{S}_{f}_curl"
            qb[k] = hm.lo[k] + T["kl_fist_curl"] * (hm.hi[k] - hm.lo[k])
        qb[f"{S}_index_mcp_flex"] = math.radians(T["kl_index_mcp_deg"])
        k = f"{S}_index_curl"
        qb[k] = hm.lo[k] + T["kl_index_curl"] * (hm.hi[k] - hm.lo[k])
        self.q_base = qb
        A, B, r, names = hand_caps(ctx, side, qb)
        self.names = names
        Sx = "Right" if side == "R" else "Left"
        self.Sx = Sx
        self.i_idx = [k for k, n in enumerate(names) if n in (f"{Sx}HandIndex2", f"{Sx}HandIndex3", f"{Sx}HandIndex4")]
        # the index's distal segments may touch the fin; its knuckle segment (Index1, r 13-16 mm) is held clear like the
        # rest of the hand (before: the plan let it graze the fin, it touched first and the phalanx never did)
        self.i_idx_all = [k for k, n in enumerate(names) if n.startswith(f"{Sx}HandIndex") and not n.startswith(f"{Sx}HandIndex1")]
        self.i_thumb = [k for k, n in enumerate(names) if n.startswith(f"{Sx}HandThumb3")]
        self.i_other = [k for k in range(len(names)) if k not in self.i_idx_all and k not in self.i_thumb]
        ci = _pad_point(A, B, r, names, Sx, "Index4")[0]
        iL = [k for k, n in enumerate(names) if n == f"{Sx}HandPinky4_pad"]
        self.radial_h = np.array([0.0, 1.0, 0.0]) * float(np.sign(ci[1] - A[iL].mean(axis=0)[1]))
        self.wrist_h = np.array([1.0, 0, 0]) if side == "R" else np.array([-1.0, 0, 0])
        ctx.kin.sync(ctx.obs["mj_qpos"])
        self.sh_K = RK.T @ (np.asarray(ctx.kin.shoulder(side), float) - p0)

    def q_of(self, xd) -> dict:
        q = dict(self.q_base)
        q.update(dict(zip(self.keys, (float(v) for v in xd))))
        return q

    def geom(self, x, R0, q=None):
        p = x[:3]
        R = ex(x[3:6]) @ R0
        q = self.q_of(x[6:]) if q is None else q
        A, B, r, names = hand_caps(self.ctx, self.S, q)
        s = np.linspace(0, 1, 7)
        Pk = p + (A[:, None, :] + s[None, :, None] * (B - A)[:, None, :]) @ R.T
        c, n, rt = _pad_point(A, B, r, names, self.Sx, "Thumb3")
        return Pk, r, (p + R @ c, R @ n, rt), R, q, p + A @ R.T, p + B @ R.T

    def index_contact(self, Pk, r, sig):
        best = None
        for k in self.i_idx:
            v = sig * Pk[k, :, 0] - r[k]
            j = int(np.argmin(v))
            if best is None or v[j] < best[0]:
                pt = Pk[k, j].copy()
                pt[0] -= sig * r[k]
                best = (float(v[j]), pt, k)
        return best

    def clear(self, Pk, r):
        fw2 = 0.5 * self.fw
        h_fin = np.array([fw2, 0.5 * self.fl, 0.5 * self.fh])
        c_fin = np.array([0.0, 0.0, self.hs + 0.5 * self.fh])
        return (_sdf_cyl(Pk, self.rs, -0.05, self.hs) - r[:, None], Pk[..., 2] - r[:, None],
                _sdf_box(Pk - c_fin, h_fin) - r[:, None])

    def residuals(self, x, R0, sig, thumb_open=0.0, x_fixed=None):
        T = self.T
        if x_fixed is not None:                         # the thumb alone (preshape / squeeze): pose + index fixed
            x = np.r_[x_fixed[:6], x, x_fixed[11:]]
        Pk, r, (ct, nt, rt), R, q, AK, BK = self.geom(x, R0)
        fw2 = 0.5 * self.fw
        e = []
        if x_fixed is None:
            sI, pI, kI = self.index_contact(Pk, r, sig)
            e.append((sI - fw2) * 1e3)
            zlo, zhi = self.hs + 0.0015, self.hs + self.fh - 0.0015
            e.append(2e3 * (max(0.0, zlo - pI[2]) + max(0.0, pI[2] - zhi)))
            e.append(2e3 * max(0.0, abs(pI[1]) - (0.5 * self.fl - 0.003)))
            uI = BK[kI] - AK[kI]
            uI = uI / max(float(np.linalg.norm(uI)), 1e-9)
            e.append(10.0 * (1.0 - abs(uI[1])))
            for k in self.i_idx[:2]:
                u = BK[k] - AK[k]
                e.append(10.0 * u[0] / max(float(np.linalg.norm(u)), 1e-9))
            # the index contact off the axis along the fin (a lever: the index pushes one turning sense, the thumb
            # opposite it the other; a thumb planned on the axis had no lever for the turn back and lost it)
            e.append(2e3 * max(0.0, float(T["kl_lever_min_m"]) - abs(pI[1])))
            self._yI = float(pI[1])
        e.append((-sig * ct[0] - (fw2 + rt + thumb_open)) * 1e3)
        ang = math.degrees(math.acos(float(np.clip(nt @ np.array([sig, 0.0, 0.0]), -1, 1))))
        e.append(1.5 * max(0.0, ang - 25.0))
        e.append(1e3 * (max(0.0, self.hs + 0.004 - ct[2]) + max(0.0, ct[2] - (self.hs + self.fh - 0.0015))))
        e.append(0.5e3 * (ct[1] - getattr(self, "_yI", 0.0)))      # the thumb opposite the index contact
        e.append(2e3 * max(0.0, abs(ct[1]) - (0.5 * self.fl - 0.004)))
        d_sk, d_pn, d_fin = self.clear(Pk, r)
        cl = float(T["kl_clear_m"])
        o, ii, it = self.i_other, self.i_idx_all, self.i_thumb
        fin_t = -0.0015 if thumb_open <= 0 else cl
        pen = np.r_[np.maximum(0, cl - d_sk[o].min(1)), np.maximum(0, cl - d_pn[o].min(1)), np.maximum(0, cl - d_fin[o].min(1)),
                    np.maximum(0, 0.0005 - d_sk[ii].min(1)), np.maximum(0, -0.001 - d_fin[ii].min(1)),
                    np.maximum(0, 0.001 - d_sk[it].min(1)), np.maximum(0, fin_t - d_fin[it].min(1))]
        e.extend(3e3 * pen)
        if x_fixed is None:
            w = R @ self.wrist_h
            e.append(20.0 * max(0.0, math.cos(math.radians(70.0)) - w[2]))
            u_sh = self.sh_K - x[:3]
            u_sh = u_sh / max(float(np.linalg.norm(u_sh)), 1e-9)
            e.append(20.0 * max(0.0, math.cos(math.radians(55.0)) - float(w @ u_sh)))
        for j, (wl, wh) in (("thumb_mcp_flex", (-9.0, 30.0)), ("thumb_ip_flex", (-15.0, 45.0))):
            v = math.degrees(q[f"{self.S}_{j}"])
            e.append(0.5 * (max(0.0, wl + 3 - v) + max(0.0, v - wh + 3)))
        xd0 = np.array([self.q_base.get(k, 0.0) for k in self.keys])
        xd = x[6:]
        e.extend(0.1 * (xd - xd0) / math.radians(20.0))
        return np.asarray(e, float)

    def init(self, sig, alpha_deg, beta_deg=0.0):
        a = math.radians(alpha_deg)
        w_k = np.array([0.0, -math.sin(a), math.cos(a)])
        rad_k = np.array([-sig, 0.0, 0.0])
        Rb = np.c_[self.wrist_h, self.radial_h, np.cross(self.wrist_h, self.radial_h)]
        Rk = np.c_[w_k, rad_k, np.cross(w_k, rad_k)]
        R0 = Rk @ Rb.T
        if beta_deg:
            R0 = _rotv(w_k, math.radians(beta_deg)) @ R0
        A, B, r, names = hand_caps(self.ctx, self.S, self.q_base)
        k3 = [k for k, n in enumerate(names) if n == f"{self.Sx}HandIndex3"][0]
        c3 = 0.5 * (A[k3] + B[k3])
        tgt = np.array([sig * (0.5 * self.fw + r[k3]), 0.0, self.hs + r[k3] + 0.002])
        return R0, tgt - R0 @ c3

    def solve(self, sig, alpha_deg, beta_deg=0.0):
        from scipy.optimize import least_squares
        R0, p = self.init(sig, alpha_deg, beta_deg)
        xd0 = np.clip(np.array([self.q_base.get(k, 0.0) for k in self.keys]), self.lo + 1e-6, self.hi - 1e-6)
        x0 = np.r_[p, 0, 0, 0, xd0]
        rb = math.radians(float(self.T["kl_rot_bound_deg"]))
        blo = np.r_[-0.3, -0.3, -0.05, -rb, -rb, -rb, self.lo]
        bhi = np.r_[0.3, 0.3, 0.4, rb, rb, rb, self.hi]
        res = least_squares(self.residuals, x0, args=(R0, sig), bounds=(blo, bhi), diff_step=1e-3,
                            max_nfev=int(self.T["kl_nfev"]),
                            x_scale=np.r_[0.01, 0.01, 0.01, 0.1, 0.1, 0.1, np.full(len(self.keys), 0.2)])
        e = self.residuals(res.x, R0, sig)
        return dict(x=res.x, R0=R0, sig=sig, alpha=alpha_deg, beta=beta_deg, fit=float(np.max(np.abs(e))))

    def thumb_solve(self, s: dict, thumb_open: float) -> dict:
        """The thumb alone re-solved with its pad thumb_open m off the face (> 0: the preshape; < 0: the squeeze)."""
        from scipy.optimize import least_squares
        x = s["x"]
        Pk, r, _, _, _, _, _ = self.geom(x, s["R0"])
        self._yI = float(self.index_contact(Pk, r, s["sig"])[1][1])
        lo, hi = self.lo[:5], self.hi[:5]
        r = least_squares(self.residuals, np.clip(x[6:11], lo + 1e-6, hi - 1e-6), args=(s["R0"], s["sig"], thumb_open, x),
                          bounds=(lo, hi), diff_step=1e-3, max_nfev=200)
        return self.q_of(np.r_[r.x, x[11:]])

    def world_pose(self, s: dict) -> Pose:
        R = ex(s["x"][3:6]) @ s["R0"]
        return Pose(self.p0 + self.RK @ s["x"][:3], self.RK @ R)


def plan_knob_lateral(ctx, side: str, name: str, T: dict) -> dict:
    from hoigenbench.sim.objects.fixtures import handle_pose_at  # noqa: F401  (the turn is about the knob's own axis)
    pl = KnobLateralPlanner(ctx, side, name, T)
    c = pl.c
    q_now = joint_q(ctx, name)
    lo, hi = c["joint"]["range"]
    qa = T.get("kl_arc_q")
    if qa is None:                                      # the protocol's other end: open from closed, close from open
        qa = q_open_for(c) if abs(q_now - float(c["joint"]["q_closed"])) < math.radians(10.0) else float(c["joint"]["q_closed"])
    qa = float(np.clip(float(qa), lo, hi))
    n_st = max(1, int(math.ceil(abs(qa - q_now) / math.radians(float(T["kl_arc_step_deg"])))))
    dqs = [i * (qa - q_now) / n_st for i in range(n_st + 1)]
    sols = [pl.solve(sig, a, b) for sig in T["kl_sigs"] for a in T["kl_alphas"] for b in T["kl_betas"]]
    sols.sort(key=lambda s: s["fit"])
    ko = keep_outs(ctx, side, exclude=(name,))
    rows, best = [], None
    kin = ctx.kin
    for s in sols[:int(T["kl_ik_top"])]:
        P = pl.world_pose(s)
        q = pl.q_of(s["x"][6:])
        prev, worst, ok_all, errs = None, 0.0, True, []
        for dq in dqs:
            Rq = _rotv(pl.RK[:, 2], dq)
            Pq = Pose(pl.p0 + Rq @ (P.p - pl.p0), Rq @ P.R)
            if prev is None:
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
            else:
                kin.d.qpos[:] = prev.qpos
                kin._fk()
            try:
                sol = kin.reachable(side, Pq, trunk=True, keep_out=ko, margin_deg=4.0, iters=120, hand_q=q)
            except Exception:                           # noqa: BLE001
                ok_all, worst = False, max(worst, 50.0)
                break
            prev = sol
            cst = _arm_posture_cost(ctx, side, sol) + (0.0 if sol.ok else 10.0 + 100.0 * float(sol.pos_err_m))
            worst, ok_all = max(worst, cst), ok_all and bool(sol.ok)
            errs.append(round(sol.pos_err_m * 1e3, 1))
        kin.sync(ctx.obs["mj_qpos"])
        key = (0 if ok_all else 1, worst + s["fit"] / 3.0)
        rows.append({"sig": s["sig"], "alpha": s["alpha"], "beta": s["beta"], "fit_mm": round(s["fit"], 2), "ok": ok_all,
                     "worst": round(worst, 2), "ik_mm": errs[::3]})
        if best is None or key < best[0]:
            best = (key, s)
    s = best[1]
    q_cl = pl.q_of(s["x"][6:])
    q_pre = pl.thumb_solve(s, float(T["kl_thumb_open_m"]))
    q_sq = pl.thumb_solve(s, -float(T["kl_squeeze_m"]))
    P = pl.world_pose(s)
    hm = ctx.hands[side]
    keep = lambda qq: {k: float(v) for k, v in qq.items() if k in hm.lo}
    S = side
    eff = {f"{S}_{f}": float(T["kl_effort_fist"]) for f in ("middle", "ring", "little")}
    eff.update({f"{S}_index": float(T["kl_effort_index"]), f"{S}_thumb": float(T["kl_effort_thumb"])})
    shape = HandShape("pinch", S, pl.rs, {"knob": True, "lateral": True, "gtype": 16}, (f"{S}_thumb", f"{S}_index"),
                      (f"{S}_middle", f"{S}_ring", f"{S}_little"), P.R.T @ (-pl.RK[:, 2]), q_open=keep(q_pre),
                      q_pre=keep(q_pre), q_closed=keep(q_cl), q_squeezed=keep(q_sq), efforts=eff, lo=dict(hm.lo),
                      hi=dict(hm.hi))
    Pk, r, th, R, q, AK, BK = pl.geom(s["x"], s["R0"], q_cl)
    sI, pI, kI = pl.index_contact(Pk, r, s["sig"])
    return {"shape": shape, "sig": int(s["sig"]), "alpha": s["alpha"], "beta": s["beta"], "fit_mm": s["fit"],
            "P_rel": (pl.RK.T @ (P.p - pl.p0), pl.RK.T @ P.R), "rows": rows, "q_arc": qa,
            "index_contact_K_mm": [round(float(v) * 1e3, 1) for v in pI], "index_link": pl.names[kI],
            "lever_m": max(0.008, 0.5 * float(np.linalg.norm(BK[kI] - AK[kI])))}


class KnobLateralGrasp(Skill):
    """The reach ends b0 out along the knob axis and side_gap off the index's face; descend along the axis to the planned
    depth (stopped by a touch after half of it), seat sideways until the index's radial side presses the fin (or the gap
    plus 3 mm is used up), then close the thumb onto the fin's other face and into the squeeze. DONE when the thumb and
    the index both press the knob (>= 0.3 N) for 0.15 s; FAILED 1.2 s after the closure without."""
    name = "knob_lateral_grasp"

    def __init__(self, side: str, obj: str, plan: dict, T: dict, timeout_s: float = 7.0):
        self.side, self.obj, self.plan, self.T, self.timeout_s = side, obj, plan, dict(T), timeout_s
        self.shape = plan["shape"]
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        tr = drv.to_wrist(ctx)
        drv.seek_dir, self.x_side = self._dirs(ctx)
        self.names = hand_actuators(ctx, s)
        self.q_from = commanded(ctx, self.names)
        self.t0, self.phase, self.t_close, self.held_since, self.seat, self.t_touch = ctx.t, "seek", None, None, 0.0, None
        # the descent goes kl_press_m past the planned depth: the index comes to rest on the skirt's top and the hand
        # keeps a light axial press through the turn (push-and-turn; the planned contact is ~2 mm under the fin's top
        # edge and the hand slid off it when the arm drifted out, "lost" with no contact)
        self.target = float(self.T["kl_b0"]) + float(self.T["kl_press_m"])
        self.t_expected_end = (max(tr.t_end, ctx.t) + self.target / (self.T["kl_seek_mm_s"] * 1e-3)
                               + self.T["kl_side_gap"] / (self.T["kl_seat_mm_s"] * 1e-3) + self.T["kl_close_T"])
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, self.shape.efforts.get(ch, 0.04))

    def _dirs(self, ctx):
        """(the descent's direction, the index face side x_side: the seat moves the hand along -x_side), world."""
        _, RK, _, _, _ = knob_frame(ctx, self.obj)
        return -RK[:, 2], float(self.plan["sig"]) * RK[:, 0]

    def step(self, ctx):
        s, t, T = self.side, ctx.t, self.T
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        drv.homing = self.phase == "seek"
        drv.homing_mask = None
        if self.phase == "seek" and self.t_touch is None and sum(g.values()) >= T["kl_touch_N"] and drv.seek > 0.5 * self.target:
            self.t_touch = t
        if self.phase == "seek" and t >= drv.track.t_end - 0.05:
            if drv.seek < self.target:
                drv.seek = min(self.target, drv.seek + T["kl_seek_mm_s"] * 1e-3 * ctx.dt)
            if drv.seek >= self.target or (sum(g.values()) >= T["kl_touch_N"] and drv.seek > 0.5 * self.target
                                           and (T["kl_press_m"] <= 0 or self.t_touch is not None and t - self.t_touch > T["kl_press_m"] / (T["kl_seek_mm_s"] * 1e-3))):
                self.phase, self.t_seat = "seat", t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="depth", seek_mm=round(drv.seek * 1e3, 1),
                         segs={k: round(v, 2) for k, v in g.items()})
        if self.phase == "seat":
            lim = float(T["kl_side_gap"]) + float(T["kl_seat_extra"])
            if g.get("index", 0.0) + g.get("palm", 0.0) >= T["kl_seat_N"] or self.seat >= lim or t - self.t_seat > 1.5:
                self.phase, self.t_close = "close", t
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="seated", seat_mm=round(self.seat * 1e3, 1),
                         segs={k: round(v, 2) for k, v in g.items()})
            else:
                d = T["kl_seat_mm_s"] * 1e-3 * ctx.dt
                self.seat += d
                drv.press = drv.press - d * self.x_side
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 1.0)
        if self.phase in ("seek", "seat"):
            write(ctx, blend(self.q_from, self.shape.at(0.0), M.minjerk((t - self.t0) / 0.25)))
            return Status.RUNNING
        u = (t - self.t_close) / T["kl_close_T"]
        write(ctx, self.shape.at((1.0 + float(T["kl_close_squeeze"])) * min(1.0, M.minjerk(u))))
        g3 = _hand_seg_forces(ctx, s, self.obj, 0.3)
        ok = "thumb" in g3 and ("index" in g3 or "palm" in g3)
        self.held_since = (t if self.held_since is None else self.held_since) if (ok and u >= 1.0) else None
        if self.held_since is not None and t - self.held_since >= 0.15:
            p_h, R_h = link_pose(ctx, hand_link(s))
            p_o, R_o = obj_pose(ctx, self.obj)
            ctx.blackboard[f"grasp_T_{self.obj}"] = (R_o.T @ (p_h - p_o), R_o.T @ R_h)
            from hoigenbench.skills.grasp import thumb_check
            okt, viol = thumb_check(ctx, self.shape, s)
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grasped", thumb_ok=okt, thumb_viol=viol,
                     contacts={k: round(v, 2) for k, v in g.items()}, q=round(joint_q(ctx, self.obj), 4))
            return Status.DONE
        if u > 1.0 and t - self.t_close > T["kl_close_T"] + 1.2:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="no_grasp", contacts={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class KnobLateralHold(HandleHold):
    """The key grip kept: the contact posture + squeeze, the thumb's effort regulated so the hand's total normal force on
    the knob tracks grip_margin x the turning force at the line contact (torque now / lever, the detent's peak ahead
    counted; chosen margin), floor kl_grip_floor_N; FAILED when the thumb or the index leaves the knob for lose_s."""
    name = "knob_lateral_hold"

    def __init__(self, side, obj, shape, T, lever: float, lose_s: float = 0.3):
        super().__init__(side, obj, shape, T, lose_s)
        self.lever = lever

    def start(self, ctx):
        super().start(ctx)
        self.eff = float(self.T["kl_effort_thumb"])

    def need(self, ctx) -> float:
        from hoigenbench.sim.objects.fixtures import model_force
        c = fixture_const(ctx, self.obj)
        j = c["joint"]
        q = joint_q(ctx, self.obj)
        det = (c.get("model") or {}).get("detent") or {}
        tau = float(j.get("frictionloss", 0.0)) + abs(model_force(c.get("model") or {}, q))
        if q <= float(det.get("width", 0.0)) * 1.5:
            tau = max(tau, float(j.get("frictionloss", 0.0)) + float(det.get("tau", 0.0)))
        return tau / max(self.lever, 1e-3)

    def step(self, ctx):
        s, t, T = self.side, ctx.t, self.T
        write(ctx, blend(self.q_from, self.shape.at(1.0 + float(T["kl_hold_squeeze"])), M.minjerk((t - self.t0) / 0.3)))
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        need = self.need(ctx)
        goal = max(float(T["kl_grip_floor_N"]), float(T["grip_margin"]) * need)
        self.eff = float(np.clip(self.eff + T["grip_k"] * (goal - F) * ctx.dt, T["kl_effort_thumb_min"], T["kl_effort_thumb_max"]))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                d = ch.split("_")[1]
                ctx.cmd.effort(ch, self.eff if d == "thumb" else self.shape.efforts.get(ch, 0.05))
        # the fin is caged between the thumb and the index: while it turns one side pushes and the other may lift off
        # (before: "lost" with the thumb driving it at 9 N); lost = the hand off the fin altogether for lose_s
        ok = ("thumb" in g or "index" in g or "palm" in g) if T.get("kl_lost_any", True) else ("thumb" in g and ("index" in g or "palm" in g))
        self.lost = (t if self.lost is None else self.lost) if not ok else None
        self.n += 1
        if self.n % 6 == 1:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F=round(F, 2), need=round(need, 2),
                     goal=round(goal, 2), eff=round(self.eff, 3), segs={k: round(v, 2) for k, v in g.items()},
                     q=round(joint_q(ctx, self.obj), 4))
        if self.lost is not None and t - self.lost >= self.lose_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost", segs={k: round(v, 2) for k, v in g.items()})
            return Status.FAILED
        return Status.RUNNING


class KnobLateralRelease(Skill):
    """The thumb back to the preshape with the arm still (effort floor) until it presses < release_open_N (or 0.6 s),
    then the hand slides kl_side_gap + 3 mm away from the index's face, then out along the knob axis by b0 + 30 mm;
    DONE when nothing of the hand has touched the knob for 0.2 s after that."""
    name = "knob_lateral_release"

    def __init__(self, side: str, obj: str, plan: dict, T: dict, timeout_s: float = 4.0):
        self.side, self.obj, self.plan, self.T, self.timeout_s = side, obj, plan, dict(T), timeout_s
        self.shape = plan["shape"]
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.t_expected_end = None

    def start(self, ctx):
        s = self.side
        drv = ArmDriver.of(ctx, s)
        drv.claim(self)
        self.tr = drv.to_wrist(ctx, rebase=True)
        drv.trunk, drv.homing = False, False
        self.names = hand_actuators(ctx, s)
        self.q0 = commanded(ctx, self.names)
        self.t0, self.phase, self.t_back, self.free_since = ctx.t, "open", None, None
        self.q_joint0 = joint_q(ctx, self.obj)
        self.q_joint_max = 0.0
        floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        for ch in GRIPS:
            if ch.startswith(s + "_"):
                ctx.cmd.effort(ch, floor)

    def _dirs(self, ctx):
        """(the slide away from the index's face, the withdrawal's direction), world."""
        _, RK, _, _, _ = knob_frame(ctx, self.obj)
        return float(self.plan["sig"]) * RK[:, 0], RK[:, 2]

    def step(self, ctx):
        s, t, T = self.side, ctx.t, self.T
        drv = ArmDriver.of(ctx, s)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, blend(self.q0, self.shape.at(0.0), M.minjerk((t - self.t0) / 0.3)))
        drv.homing = False
        drv.update(ctx)
        ctx.cmd.stiff(f"{s}_arm", 0.9)
        self.q_joint_max = max(self.q_joint_max, abs(joint_q(ctx, self.obj) - self.q_joint0))
        g = _hand_seg_forces(ctx, s, self.obj, 0.05)
        F = float(sum(g.values()))
        if self.phase == "open":
            if (t - self.t0 >= 0.3 and g.get("thumb", 0.0) < float(T["release_open_N"])) or t - self.t0 >= 0.9:
                self.phase = "side"
                side_dir, self.back_dir = self._dirs(ctx)
                self.t_side = self.tr.add(t, 0.3, p=self.tr.p_end + (float(T["kl_side_gap"]) + 0.003) * side_dir,
                                          label="knob_release_side")
            return Status.RUNNING
        if self.phase == "side":
            if t >= self.t_side:
                self.phase = "back"
                self.t_back = self.tr.add(t, 0.6, p=self.tr.p_end + (float(T["kl_b0"]) + 0.03) * self.back_dir,
                                          label="knob_release_back")
            return Status.RUNNING
        self.free_since = None if F >= float(T["release_free_N"]) else (t if self.free_since is None else self.free_since)
        if t >= self.t_back and self.free_since is not None:
            self.t_expected_end = self.free_since + 0.2
            if t - self.free_since >= 0.2:
                ctx.mark(skill=self.name, side=s, obj=self.obj, event="released", joint_motion=round(self.q_joint_max, 4))
                return Status.DONE
        return Status.RUNNING


def knob_lateral_steps(obj: dict, name: str, side: str, ctx, T: dict) -> api.GraspSteps:
    import time as _time
    t0 = _time.perf_counter()
    plan = plan_knob_lateral(ctx, side, name, T)
    shape = plan["shape"]
    p_rel, R_rel = plan["P_rel"]
    b0, gap, sig = float(T["kl_b0"]), float(T["kl_side_gap"]), float(plan["sig"])
    ctx.mark(event="handle_plan", obj=name, side=side, grasp="knob_lateral", sig=plan["sig"], alpha=plan["alpha"],
             beta=plan["beta"], fit_mm=round(plan["fit_mm"], 2), q_arc=round(plan["q_arc"], 3), rows=plan["rows"],
             index_contact_K_mm=plan["index_contact_K_mm"], index_link=plan["index_link"], lever_m=round(plan["lever_m"], 4),
             plan_s=round(_time.perf_counter() - t0, 2))

    def goal(cx):
        p0, RK, _, _, _ = knob_frame(cx, name)
        return Pose(p0 + RK @ p_rel + b0 * RK[:, 2] + gap * sig * RK[:, 0], RK @ R_rel, {"kind": "knob", "obj": name})
    S = side
    steps = [
        Step(f"{S}_reach", Reach(S, goal=goal, shape=shape, size=None, trunk=True, obj=name, standoff=0.04,
                                 lead=float(T["reach_lead"]), arrive_m=float(T["reach_arrive_m"]), tilt_fail_deg=1e9, **_reach_kw(T)), lane=S),
        Step(f"{S}_hook", KnobLateralGrasp(S, name, plan, T), lane=S, after=f"{S}_reach", overlap_s=0.15),
        Step(f"{S}_hold", KnobLateralHold(S, name, shape, T, plan["lever_m"], lose_s=float(T["kl_lose_s"])),
             lane=f"{S}_hand", after=f"{S}_hook",
             until=api.hold_until(name)),
    ]

    def release(after: str) -> list:
        return [Step(f"{S}_release", KnobLateralRelease(S, name, plan, T), lane=S, after=after, when=api.step_over(f"{S}_hold"))]
    T_all = T

    def act(n: str, q_target, *, after: str, T=None, hold_T: float = 0.0) -> list:
        tk = dict(T_all, actuate_hinge_T_per_rad_v1=T_all["kl_T_per_rad"], tol_hinge_deg=T_all["kl_tol_deg"])
        if T_all.get("kl_servo"):                       # the joint servo, its lengths scaled to the knob (r = 0.03 m there)
            tk.update(T_all["kl_servo"])
            tk["actuate_servo"] = True
        return actuate(name, side, q_target, after=after, tune=tk, hold_T=hold_T, step_name=n)
    gs = api.GraspSteps(steps, f"{S}_hold", release, grasped_step=f"{S}_hook", grasp_type=16, shape=shape,
                        meta={"grasp": "knob_lateral", "sig": plan["sig"], "fit_mm": round(plan["fit_mm"], 2), "actuate": act})
    gs.actuate = act
    return gs


# ---- the family interface ---------------------------------------------------------------------------------------------------
def _handle_kind(obj: dict) -> str | None:
    """'bar' | 'lever' | 'knob' | 'ring' (a mug's handle) | 'stick' | None, from a catalog entry."""
    name = str(obj.get("name", ""))
    fx = obj.get("fixture") or {}
    roles = [str(p.get("role", "")) for p in (obj.get("parts") or [])]
    cls = str(obj.get("geometry_class", ""))
    if obj.get("kind") == "fixture_part" or fx:
        if "knob" in cls or "knob" in name:
            return "knob"
        if "lever" in cls or "lever" in name:
            return "lever"
        if "bar" in cls or "pull" in name or "handle" in roles:
            return "bar"
        return None
    if "handle" in roles:
        return "ring" if ("mug" in name or "cup" in name) else "stick"
    return None


FREE_HANDLE_APPLICABLE = False


def applicable(obj: dict, intent: str) -> float:
    """1 = the natural human choice. Implemented: the bar wrap (the hook on request) on bar handles (drawer / cabinet
    bar pulls) and levers (pressed down from above), for the actuate intent. Knobs (the tripod is opt-in and does not
    work yet) and free handled vessels: 0 until implemented."""
    k = _handle_kind(obj)
    intent = api.norm_intent(intent) if intent else "actuate"
    if k == "bar":
        return 1.0 if intent in ("actuate", None) else 0.3
    if k == "lever":
        return 0.9 if intent in ("actuate", None) else 0.0
    # free vessels by their C handle are planned (grasp_steps) but NOT working yet (0 / 4 on the bench), so
    # applicable() stays 0 for them (the selector must not prefer this family over the power wrap); flip
    # FREE_HANDLE_APPLICABLE when a held-out run passes
    fh = free_handle_spec(obj) if (k in ("ring", "stick") and FREE_HANDLE_APPLICABLE) else None
    if k == "stick" and fh is not None and fh["clearance"] >= TUNE["bw_free_min_clear"]:
        return 0.7 if intent in ("lift-hold-place", "carry", "pour", "lift", "hold", None) else 0.3   # a kettle's C handle
    if k == "ring" and fh is not None:
        # a mug's C handle, fingers through it round the grip (people carry / drink from a mug by its handle; the
        # power family wraps its body). 0.8: the bench's lift-hold-place; pour / carry the same grip
        return 0.8 if intent in ("lift-hold-place", "carry", "pour", "lift", "hold", None) else 0.3
    return 0.0


def _tune(tune: dict | None) -> dict:
    return {**TUNE, **(tune or {})}


def _reach_kw(T: dict) -> dict:
    """T["reach_kw"] (None = nothing; "R2s" = R2S_REACH_KW; or a dict of Reach keywords)."""
    v = T.get("reach_kw")
    if not v:
        return {}
    if v in ("R2s", "R2s_g"):
        src = R2S_REACH_KW if v == "R2s" else R2S_GRASP_REACH_KW
        return {k: (dict(x) if isinstance(x, dict) else x) for k, x in src.items()}
    return dict(v)


def actuate(name: str, side: str, q_target, *, after: str, tune: dict | None = None, hold_T: float = 0.0,
            step_name: str | None = None) -> list:
    """The fixture protocol's motion: [Step(Actuate)] in lane `side` after `after`."""
    T = _tune(tune)
    return [Step(step_name or f"{side}_actuate", Actuate(side, name, q_target, T, hold_T=hold_T), lane=side,
                 after=after)]


def grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict | None = None) -> api.GraspSteps:
    gs = _grasp_steps(obj, name, side, ctx, tune)
    if _fresh_on(_tune(tune), fixture_const(ctx, name)) and getattr(gs, "transport", None) is None:
        gs.transport = _fresh_transport(side, name)    # the bench's hold on the handle anchors afresh
    return gs


def lever_stations(c, T) -> tuple | None:
    """The bar wrap's candidate stations on this fixture from TUNE bw_lever_stations, or None (= `stations`).
    A list / tuple applies to every "lever" fixture (opt-in); "auto" (the 2.3 default, 2026-11-16)
    applies bw_lever_stations_auto to door levers only: fixture class "lever" whose joint variant is not "faucet"
    (fixtures.build_lever variant "door", room_door's lever), and with bw_lever_stations_when "rot_frac" (default)
    only when actuate_rot_frac is set. Every other case returns None (2.2's path)."""
    if c is None or c.get("fixture") != "lever":
        return None
    v = T.get("bw_lever_stations")
    if isinstance(v, str):
        if v != "auto":
            raise ValueError(f"bw_lever_stations: {v!r} (a list of stations, None or 'auto')")
        if ((c.get("joint") or {}).get("variant") or "door") == "faucet":
            return None
        if T.get("bw_lever_stations_when", "rot_frac") == "rot_frac" and T.get("actuate_rot_frac") is None:
            return None
        v = T.get("bw_lever_stations_auto")
    return tuple(float(x) for x in v) if v else None


def _fresh_on(T: dict, c: dict | None) -> bool:
    """Is actuate_fresh_capture on for this handle? "auto" = the fixture's class is in
    actuate_fresh_capture_fixtures (default ("drawer",), 2026-11-15); a free vessel (no fixture
    constants) is off; True / False force it."""
    v = T.get("actuate_fresh_capture", False)
    if v == "auto":
        return c is not None and c.get("fixture") in tuple(T.get("actuate_fresh_capture_fixtures") or ())
    return bool(v)


class FreshCarry(Carry):
    """Opt-in actuate_fresh_capture: skills.transport.Carry with a fresh capture. ArmDriver.capture keeps an
    existing capture of the same object, so the open's anchor (the hand-handle relation at the open's start) carried
    into the bench's hold and the close; when the hand does not turn rigidly with the handle (actuate_rot_frac < 1, or a
    grip that rolled) the hold then turns the hand back to that old relation, off the handle (hx2 tip3: 8 / 8 lost)."""

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).obj = None
        super().start(ctx)


def _fresh_transport(side: str, name: str):
    def transport(n, goal, *, after, T=None, hold_T=0.0):
        from hoigenbench.grasp import protocol as PR
        return Step(n, FreshCarry(side, name, goal=goal, T=T, hold_T=hold_T, tol_m=PR.TOL_M, tol_deg=PR.TOL_DEG),
                    lane=side, after=after)
    return transport


def _grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict | None = None) -> api.GraspSteps:
    T = _tune(tune)
    if (((ctx.info.get("constants") or {}).get("objects") or {}).get(name) or {}).get("kind") in (
            ("fixture_part", "faucet_handle") + LID_KINDS):
        ctx.blackboard[f"handle_adapt_side_{name}"] = side   # an adapted fixture's grip may depend on the hand
    c = fixture_const(ctx, name)
    sp_ = _adapt_spec(ctx, name) if c is not None and c.get("adapted") else None
    if sp_ is not None and sp_.get("min_q") is not None and float(c["adapted"]["q"]) < float(sp_["min_q"]):
        # 2.7: an edge grip that needs the panel ajar / raised (the microwave door before its release button
        # popped it; a toilet lid lying down)
        raise NotImplementedError(f"handle family: {name}'s {sp_['variant']} grip needs q >= "
                                  f"{math.degrees(float(sp_['min_q'])):.0f} deg (now {math.degrees(float(c['adapted']['q'])):.1f})")
    if c is not None and _out_along_bar(c.get("handle") or {}):   # the faucet lever's frame mode (bar_frame reads it)
        fo = str(T.get("faucet_out", "up"))
        if fo == "side":
            fo = "side+" if side == "R" else "side-"
        ctx.blackboard[f"handle_degenerate_out_{name}"] = fo
    if c is None:                                       # a free vessel by its C handle (the bar wrap round its grip)
        fh = free_handle_spec(obj or {})
        if fh is None:
            raise NotImplementedError(f"handle family: {name} has no C-handle grip (free objects: mug-type handles only)")
        if float(fh["clearance"]) < float(T["bw_free_min_clear"]):
            raise NotImplementedError(f"handle family: {name}'s handle leaves {fh['clearance'] * 1e3:.0f} mm for the "
                                      f"fingers (< {T['bw_free_min_clear'] * 1e3:.0f} mm)")
        ctx.blackboard[f"handle_free_{name}"] = fh
        gs = barwrap_steps(obj, name, side, ctx, dict(T, **(T.get("bw_free_tune") or {})))
        gs.meta["handle_part"] = fh["part"]
        return gs
    if c is not None and (c.get("handle") or {}).get("type") == "knob" and T.get("knob", "off") == "tripod":
        return knob_steps(obj, name, side, ctx, T)
    if c is not None and (c.get("handle") or {}).get("type") == "knob" and T.get("knob", "off") == "lateral":
        return knob_lateral_steps(obj, name, side, ctx, T)
    if c is not None and (c.get("handle") or {}).get("type") == "lever" and T.get("lever_grasp", "wrap") == "auto":
        # 2.5: the faucet's tip recipe is the default on faucet levers (the bar wrap simply fails there:
        # 51-90 mm short at plan time in bottle_backpack / kettle_fill / pet_water_bowl); door levers keep the wrap
        if c.get("fixture") == "lever" and (((c.get("joint") or {}).get("variant") or "door") == "faucet"
                                            or c.get("auto_grasp") == "tip"):   # adapted cam lock / twin faucet
            from hoigenbench.grasp.families.handle_tip import FAUCET_TIP_RECIPE
            T = dict(T, **FAUCET_TIP_RECIPE)
        else:
            T = dict(T, lever_grasp="wrap")
    if c is not None and c.get("adapted_tune"):
        T = dict(T, **c["adapted_tune"])                # an adapted fixture's own grip keys (the lid tab's stations)
    if c is not None and (c.get("handle") or {}).get("type") == "lever" and T.get("lever_grasp", "wrap") == "tip":
        from hoigenbench.grasp.families.handle_tip import lever_tip_steps   # opt-in (default: the bar wrap)
        return lever_tip_steps(obj, name, side, ctx, T)
    if c is None or (c.get("handle") or {}).get("type") not in ("bar", "lever"):
        raise NotImplementedError(f"handle family: only bar / lever / knob fixture handles are implemented ({name})")
    mode = T.get("grasp", "auto")
    if mode == "auto":                                  # per fixture class (see TUNE grasp_by_fixture)
        mode = T["grasp_by_fixture"].get(c.get("fixture"), "hook")
    if mode == "wrap":                                  # the bar wrap (planned approach, thumb round the bar)
        return barwrap_steps(obj, name, side, ctx, T)
    if mode == "wrap_w":                                # the first wrap on power's cylinder planner (fails; kept)
        return wrap_steps(obj, name, side, ctx, T)
    _, _, L, rb = bar_frame(ctx, name)
    clear = float((c.get("handle") or {}).get("clearance", 1.0))
    shape, geo = hook_shape(ctx, side, rb, T, axis_to_face=clear + rb)
    s, st, rows = choose_hook(ctx, side, name, geo, T, shape)
    ctx.mark(event="handle_plan", obj=name, side=side, grasp="hook", s=s, station=st, rows=rows,
             need_clear_mm=round(geo["need_clear"] * 1e3, 1), axis_to_face_mm=round((clear + rb) * 1e3, 1),
             crook=geo["crook"], fit_mm=geo["fit_mm"], c_mm=[round(float(x) * 1e3, 1) for x in geo["c"]])
    goal = lambda cx: hook_pose(cx, side, name, geo, s, st, back=T["reach_up"])
    steps = [
        Step(f"{side}_reach", Reach(side, goal=goal, shape=shape, size=None, trunk=True, obj=name,
                                    standoff=T["reach_standoff"], lead=T["reach_lead"], arrive_m=T["reach_arrive_m"],
                                    tilt_fail_deg=1e9, **_reach_kw(T)),  # a fixture's handle does not topple (axis may lie flat)
             lane=side),
        Step(f"{side}_hook", HookGrasp(side, name, shape, T), lane=side, after=f"{side}_reach", overlap_s=0.15),
        Step(f"{side}_hold", HandleHold(side, name, shape, T), lane=f"{side}_hand", after=f"{side}_hook",
             until=api.hold_until(name)),
    ]

    def release(after: str) -> list:
        cls = HandleRelease if T.get("release_mode", "backout") == "gated" else HandleReleaseBackout
        return [Step(f"{side}_release", cls(side, name, shape, T), lane=side, after=after,
                     when=api.step_over(f"{side}_hold"))]

    def act(n: str, q_target, *, after: str, T=None, hold_T: float = 0.0) -> list:
        """API 3b: actuate(step_name, q_target, *, after, T=None) on this GraspSteps' object; n = the step name (T:
        unused, the speed follows the handle's path length). (The first parameter is not called `step_name`: the
        bench reads a `step_name` keyword as the older (object, q, step_name=) form.)"""
        return actuate(name, side, q_target, after=after, tune=T_all, hold_T=hold_T, step_name=n)
    T_all = T
    gs = api.GraspSteps(steps, f"{side}_hold", release, grasped_step=f"{side}_hook", grasp_type=15, shape=shape,
                        meta={"grasp": "hook", "s": s, "station": st, "need_clear_mm": round(geo["need_clear"] * 1e3, 1),
                              "clearance_mm": round(clear * 1e3, 1), "actuate": act})
    try:
        gs.actuate = act
    except Exception:                                   # noqa: BLE001
        pass
    return gs


# ---- fixture protocol defaults (what "actuate" means per fixture type; the bench may use these) ----------------------------
ACTUATE_TARGET = {"drawer": 0.10, "cabinet_door": math.radians(30.0), "lever": "stop", "knob": math.radians(90.0)}


def q_open_for(const: dict) -> float:
    if "q_open" in const:                               # an adapted custom fixture states its own
        return float(const["q_open"])
    t = ACTUATE_TARGET[const["fixture"]]
    return float(const["joint"]["range"][1]) if t == "stop" else float(t)
