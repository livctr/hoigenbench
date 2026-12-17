"""Reference plan for cans_in_pantry (ADL-076, seated), 2026-11-22, body v4.
Earlier attempts: a bar wrap on the old body (opened 54 deg) and one on v4 (stalls at
8-12 deg; a right-hand hook 135 mm out of reach). The can moves (top-rim pinches) are the latter's, IK-solved offline.

DOOR: a LEFT-hand HOOK on the vertical bar pull from its hinge side (text: "a hand takes the bar pull, pulls
the door toward them against the catch and swings it open to the left"). The earlier right-hand hook put the distal
phalanges pointing toward the free edge from the bar's LEFT: a back-hand pose, hence the 135 mm. Plan-time IK probes
on v4 with the clavicle cost: the left hand, thumb up, fingers II-IV hooked
(MCP 0.25, curl 1.0) with the distal pads on the bar's back (the door side) and the distal phalanges pointing toward
the free edge, reaches the bar at its centre at door angles 0-55 deg with < 1 mm residual, no joint at a range end
except the wrist's ulnar deviation (25 of 30 deg: a hook on a vertical bar with the forearm rising to it), the fingers
3-8 mm clear of the door face. The pads' pull toward the person pushes the bar into the hook's crook (the tangent
leans 10 deg toward the hinge), so no thumb is needed in front of the bar (the earlier wrap's thumb in front pushed the
door shut). The hand rolls about the bar as the door turns (pad-normal yaw BETA and finger-stack tilt TILT, knots in
door angle from the probes: wrist flexion kept inside -45..+15 deg).
  1. L reach (JointPathReach): the hooked hand to PRE_SLIDE m on the hinge side of the bar, pads PRE_GAP behind its
     back (in the 23 mm gap between bar and door).
  2. BarHookOpen: the hand slides toward the free edge until the pads are behind the bar (T_IN), then pulls: the
     commanded door angle follows a minimum-jerk profile to Q_OPEN over T_OPEN but never more than LEAD ahead of the
     measured one, the pads pressed PULL_D into the bar plus a force regulator (F_PULL on the hand's net force along
     the pad normal). At Q_OPEN the pads back off (toward the door) and the hand slides out toward the hinge.
  3. L home (JointPathReach).
CANS: right hand, top-rim pinches (CarryPP: straight lift, OVER and FRONT vias, hover, guarded set-down), one carry per
can (2026-11-22). Every can-move IK now has the carcass walls and the door as keep-outs for the whole arm
(`_KoScope`; the "pantry" object model is the door only); the layout and headings come from a plan-time map of the
swept paths: at the door's 58 deg the place headings that solve are ~100-130 (lower ones
put the elbow on the door, higher ones the forearm on the right wall's front edge). A reach after a shelf move first
leaves the cabinet straight toward the person (EXIT via). Labels: can_b and can_a are turned +60 in the carry
(pick heading 70 -> place 130); can_c's -90 does not fit these windows (open item).
LABEL STROKES (opt-in S8A_STROKES, default off): CarryPP can turn the standing can by re-grasp strokes
between its touch-down and its release (see ST_* below); not yet enough for X7.
CLOSE: BarWrapClose, the left hook with the thumb closed in front of the bar; its reach (DoorPreReach) approaches
along the door's normal at the door's current angle.

A scripted policy on the public skill library (ArmDriver per-tick IK, kin.solve) plus plan-local skills; reads only
info / obs / ctx.kin: the hinge pivot / axis, handle_pose0 and the bar from info constants, the door angle from obs
extra pantry_q, contact forces from obs. No simulator state, hooks, welds or assist.

Options (environment, development only): HM6R_STAGE full|door|cans, HM6R_MOVES (indices), HM6R_CLOSE 0|1.

    python reference/run_ref.py cans_in_pantry reference/cans_in_pantry/plan.py <out> [--start h1]
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import claw  # noqa: E402
from _lib import drawer_door as dd  # noqa: E402
from _lib import drvsync as DS  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import button as BT  # noqa: E402
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Skip, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, Home, commanded, write  # noqa: E402

ENV = os.environ.get
STAGE = ENV("HM6R_STAGE", "full")
CLOSE = ENV("HM6R_CLOSE", "1") == "1"
TUNE = json.loads(ENV("HM6R_TUNE", "{}"))


def T_(k, v):
    return type(v)(TUNE.get(k, v))


DOOR = "pantry"
# ---- the hook (left hand; probes p4-p7) ----
HOOK_MCP, HOOK_CURL = T_("mcp", 0.25), T_("curl", 1.0)
HOOK_L = {f"L_{f}_{j}": v for f in ("index", "middle", "ring", "little")
          for j, v in (("mcp_flex", HOOK_MCP), ("curl", HOOK_CURL))}
HOOK_L.update({f"L_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 0.9), ("curl", 1.4))})
# a TWO-finger hook: ring / little flexed out of the way (dev d2 / d3: a hooked ring finger, shorter, wrapped round
# the bar's front and pushed the door 9-11 deg shut as the hand let go; probe p8: I+M frame, ring / little at 0.9 / 1.4
# touch neither the bar nor the door at 0 / 30 / 55 deg)
HOOK_L.update({"L_index_mcp_abd": 0.0, "L_thumb_cmc_flex": 0.0, "L_thumb_cmc_abd": -0.3, "L_thumb_cmc_opp": 0.0,
               "L_thumb_mcp_flex": 0.1, "L_thumb_ip_flex": 0.1})     # thumb along the index (close_window's HOOK)
HOOK_FINGERS = ("Index", "Middle")
# (door angle deg, pad-normal yaw BETA deg about the bar from the door's outward normal, finger-stack TILT deg about
# the pad normal from vertical): probes p7 (wrist flexion -34 / -13 / +11 deg at 0 / 30 / 55 deg, no door contact)
KNOTS = [(0.0, 0.0, 30.0), (30.0, -5.0, 0.0), (55.0, 10.0, -20.0), (70.0, 15.0, -25.0)]
BAR_DZ = 0.0           # m: the pads at the bar's centre (bar 141 mm, posts 128 mm apart)
PRE_SLIDE = T_("pre_slide", 0.045)   # m: the reach ends this far toward the hinge (fingertips ~30 mm clear of the bar)
C_PRE_SLIDE = T_("c_pre_slide", 0.045)   # m: the same for the close's reach (dev knob)
PRE_GAP = T_("pre_gap", 0.0)         # m: pads this far behind the bar's back while sliding in (gap bar-door 23 mm;
                                     # dev d1 at 6 mm: the middle phalanges slid along the door face, 7-10 N)
T_IN = T_("t_in", 0.6)               # s: the slide in
PULL_D = T_("pull_d", 0.006)         # m: pads commanded this far into the bar (toward the person) while pulling
F_PULL = T_("f_pull", 2.5)           # N: net pull goal (catch 2.5 N at the pull, Jain 2010 low end; hinge 0.1 N m)
K_PULL = T_("k_pull", 0.002)         # m / (N s): depth regulator gain
D_MAX = T_("d_max", 0.008)            # m: regulator depth cap
Q_OPEN = math.radians(T_("q_open", 57.0))   # rubric 45 deg (the carry passes right of the free edge); the earlier plan's IK at 55
LEAD = math.radians(T_("lead", 5.0))        # the commanded door angle runs at most this far ahead of the measured
T_OPEN = T_("t_open", 1.6)           # s: a person swings a cabinet door open in ~1-2 s
T_OUT = T_("t_out", 1.0)             # s: back off and slide out
OUT_SLIDE = T_("out_slide", 0.05)    # m: toward the hinge after backing off
OUT_GAP = T_("out_gap", 0.004)       # m: pads this far behind the bar's back when sliding out
OUT_BACK = T_("out_back", 0.07)      # m: then the hand backs off this far along the door's outward normal
HOOK_REL = {k: (0.35 * v if (k.endswith("_mcp_flex") or k.endswith("_curl")) and ("index" in k or "middle" in k) else v)
            for k, v in HOOK_L.items()}   # the hook relaxed while letting go (the tips swing off the bar's front)
T_REACH = T_("t_reach", 1.5)
HOME_VIAS_L = ((-0.02, -0.18, -0.06), (0.0, -0.20, -0.04), (-0.05, -0.18, -0.08))   # m: back toward the person first
HOME_PRE_L = (0.0, -0.07, 0.06)
HOME_VIAS_R = ((0.04, -0.16, 0.02), (0.08, -0.14, 0.0), (0.02, -0.18, 0.04))   # m: out of the cabinet toward the person
HOME_PRE_R = (0.0, -0.07, 0.06)                                               # (dev c6: Home ran the hand into the door)   # m: the last part comes down from behind-above (dev d3: from in front, the fingers
                                  # passed under the open door's lower corner, which hangs 8-10 cm past the table edge)
# ---- close: flat pads on the door's outer face ----
FLAT_Q = {"L_index_mcp_flex": 0.15, "L_index_curl": 0.15, "L_middle_mcp_flex": 0.15, "L_middle_curl": 0.15,
          "L_ring_mcp_flex": 0.15, "L_ring_curl": 0.15, "L_little_mcp_flex": 0.15, "L_little_curl": 0.15,
          "L_thumb_cmc_flex": 0.1, "L_thumb_cmc_abd": 0.6, "L_thumb_cmc_opp": 0.4, "L_thumb_mcp_flex": 0.15,
          "L_thumb_ip_flex": 0.15}
SHUT_AL = T_("shut_al", 0.09)   # m: the pads on the door's outer face this far toward the hinge from the bar (the bar
                                # stands 28 mm proud 35 mm from the free edge: no room for the pads beyond it)
SHUT_T = 1.6             # s: the closing swing (closed gently, < 2 rad/s at the catch)
# ---- cans: (can, pick heading deg, turn deg, spot offset (dx, dy) from the cabinet's box centre) ----
DEPTH = T_("depth", 0.035)   # m: pads this far under the can top (at 12 mm: the 349 g can swung about the pinch axis on the
                              # lateral carry and fell; its COM is 50 mm down)
KO = {"containers": "exact", "trunk": {"idle": "hold", "chair": True, "upper": True}}   # trunk keep-outs
# a can move that starts while the left hand still works the door (R_START) must not command the left arm: the
# idle "hold" relax writes the idle arm's joints (the hook lost the bar, the door never opened)
KO_EARLY = {"containers": "exact", "trunk": {"idle": True, "chair": True, "upper": True}}
SEEK = {"trunk": {"n": 2}, **json.loads(ENV("HM6R_SEEK", '{"stop": 0.06, "v": 0.10}'))}   # seek stop (baked-in default)   # close the reach end on the measured trunk
                                    # (open loop: the thumb came down on the can's lid, 10 N, and tipped it)
OPEN_MARGIN = T_("open_margin", 0.045)
# + the front via (dx from the spot, y, base z) for carries out of the tote (None: a re-grasp on the shelf)
MOVES_HM6T = [("can_c", 90.0, 0.0, (-0.01, -0.03), (0.06, 0.07, 0.83)),
              ("can_c", 150.0, -65.0, (-0.01, -0.03), None),
              ("can_a", 85.0, 85.0, (-0.075, -0.10), (0.06, 0.06, 0.81)),
              ("can_a", 100.0, 70.0, (-0.075, -0.10), None),
              ("can_b", 90.0, 55.0, (0.06, -0.10), (0.03, 0.06, 0.81))]
# layout (plan-time map, door at 58 deg, carcass + door keep-outs; IK knot errors front via | hover / down / retreat):
# place headings < 90 put the elbow on the open door (70: 40-150 mm at the left / middle spots), > 140 run the forearm
# into the right wall's front edge (155: 24-123 mm); 130 solves at the back-left (~1 mm) and the front-middle (<= 5 mm),
# 100 at the middle / right spots (1-3 mm). Order back -> front: can_c back-left (90 -> 130), can_a back-right
# (90 -> 100), can_b front-middle (70 -> 130: +60, its label out). The front via knots are 17-33 mm off (a via, not a
# stop: the carry spline passes near it).
# Front via (dx 0.02, y 0.03, base z 0.81) with the hand 80 % turned (FRONT_ROT): one run placed can_c at the back-left
# (yaw +48 for +40 commanded); with (0.04, 0.06, 0.82) and 40 % turned the can met the right wall's front edge.
# Labels: the label is the can's +x; "out" = yaw in [-135, -45] for every can. Starts: can_a 90, can_b 180, can_c 0, so
# can_a needs a +180 turn, can_b +90, can_c -90 (each +-45). Every carry drifted +8..+11 deg.
# This layout: 78.82, E1-E10, audit OK; can_b's label out (yaw -124 = 70 -> 130 + drift), can_a 112, can_c 48.
# Tried: can_b back-left / can_a front-middle, both 70 -> 130: can_a stands at 153-154 (+63: not enough for its
# +180), can_b at -124 / -128; two runs lost can_c / can_b to a knock / a missed pinch (49.6 / 60.4). With the heading
# windows above (tote picks ~60-110, shelf places ~100-130 left / middle, ~70-100 right) one carry turns a can by at
# most ~+70 and by about -30 at best, so can_a (+180) and can_c (-90) need 2-3 carries each: open item.
# 2026-11-24 (task v2 = 60 s episode): X7 layout. can_c back-left (90 -> 130, then "+" strokes the long way round:
# 50 -> -117 in 7), can_b back-right (70 -> 110 + 1 stroke: -123), can_a front-middle 2 cm deeper (70 -> 130 + 3 strokes:
# 161 -> -123; at dy -0.10 the strokes left it at y 0.168 and the closing door pushed it in with 45-100 N).
# The 2026-11-22 layout (78.88, labels of can_a / can_c not out): can_c as here without strokes, can_a (90, 10, (0.06, -0.02)),
# can_b (70, 60, (0.0, -0.10)), HM6R_SEEK='{}', S8A_STROKES='{}', t_rest 1.0, r_pre 0, exit_dx 0.10, st_to 0.25 / st_tb0 0.30 / st_tt0 0.35.
MOVES = [("can_c", 90.0, 40.0, (-0.08, -0.02), (0.02, 0.03, 0.81)),
         ("can_b", 70.0, 40.0, (0.06, -0.02), (0.02, 0.03, 0.81)),
         ("can_a", 70.0, 60.0, (0.0, -0.08), (0.02, 0.03, 0.81))]
# An earlier layout (heading 170 at the deep-left spot put the index on the left wall, the forearm on the right
# wall's front edge (362 N) and the head on the open door; a heading-170 hand has its wrist ~8 cm right of the can, its
# fingers ~5 cm left): can_c (final heading 85, fingers behind) in the middle row first, can_a (170) front-left, can_b
# (145) front-right; probes (A <= 8.5 mm, A' <= 8 mm, C' 9 mm, B 13 mm). Order back -> front, left -> right.
# Earlier (plan-time IK probes, door at 58 deg): labels need can_a +180, can_b +90, can_c -90
# (45 deg band). A single carry reaches pick headings ~85-90 in the tote (can_a 70: OVER 25 mm; can_c 135-170:
# 50-145 mm) and place headings up to ~170 at these spots (180: 15-17 mm). So can_a = 85 -> 170 (all knots <= 8.5 mm)
# + a shelf re-grasp 100 -> 170 (<= 8 mm): 155 deg, 25 off; can_b 90 -> 170 (<= 7 mm): 80, 10 off; can_c 90 -> 90
# + a re-grasp 150 -> 85 with its neighbours on the shelf (<= 10 mm): -65, 25 off.
T_REACH_C = T_("t_reach_c", 1.5)     # s: the reach into the tote (auto: 2.3 s)
T_REACH_RG = T_("t_reach_rg", 1.0)   # s: the short reach of a shelf re-grasp
OVER = (T_("over_x", 0.14), T_("over_y", 0.03), T_("over_z", 0.93))   # probe: (0.10, -0.01, 0.90) solved
                              # 120-144 mm for can_c (the arm on the chest, the carry lost the can); 0.14 / 0.03 / 0.93: 4-10 mm   # m: the can's base passes here, outside the tote's near-left corner (x 0.06, y 0.07, walls
                              # to z 0.86), still high; then it drops to the front via (a front via at base z 0.885
                              # put the palm into the cabinet's top front edge, 300 N: the opening ends at z 1.087)
LIFT = T_("lift", 0.18)      # m: straight up out of the tote first (12 cm walls, can tops 2 cm under the rim;
                             # the default diagonal carry knocked the can against its neighbour and lost it)
T_CARRY = T_("t_carry", 3.0)
FRONT_ROT = T_("front_rot", 0.8)     # the hand's turn (fraction of grasp -> hover) at the front via
OVER_ROT = T_("over_rot", 0.2)       # ... and at the OVER via
R_START = T_("r_start", "")          # the first can move starts after this step ("" = after the door's release)
EXIT = (T_("exit_dx", 0.0), T_("exit_y", 0.02), T_("exit_z", 1.0)) if T_("exit", 1) else None
RETREAT = T_("retreat", 0.07)        # m: the wrist rises this far off the released can (an earlier layout: 0.09 + exit z 1.03 fixed a knock;
                                     # the exit toward the person dragged the fingertips, still behind the can's rim,
                                     # across its top and pulled can_c off the shelf)
EXIT_XMAX = T_("exit_xmax", -0.04)   # m: the exit via stays left of the right wall (inner face x 0.017)   # wrist via
                                     # (spot x + dx, y, z) after a shelf move, before a carry from the tote
# ---- label turn of the STANDING can by re-grasp strokes (text: "turning the standing can on the shelf
# with the fingers before letting go"). After the touch-down the pinch opens ST_OPEN, the hand turns back about the
# can's axis (arm-only IK knots every 10 deg, warm-started), closes again and turns the can on the shelf to the place
# heading; repeated, closed loop on the can's measured yaw (obs), until the label is within ST_TOL of straight out
# (rubric band 45 deg) or the per-can stroke budget is used. Probe (door 62 deg, carcass +
# door keep-outs): the in-place heading window is ~30-40 deg (middle / left spots 100-130, right spots 80-110).
YAW_OUT = -90.0                      # deg: the label (+x of the can) straight out of the cabinet (front normal -y)
ST_TOL = T_("st_tol", 25.0)          # deg
ST_OPEN = T_("st_open", 0.025)       # m: pinch aperture over the can's width while the hand turns back (pads ~6 mm)
ST_DMAX = T_("st_dmax", 30.0)        # deg per stroke (the probe's window)
ST_IK = T_("st_ik", 0.015)           # m: a stroke knot further off than this ends the back-turn there
ST_N = json.loads(ENV("S8A_STROKES", '{"can_c": 7, "can_b": 1, "can_a": 3}'))   # stroke budget per can. DEFAULT OFF (= the 78.88 plan): development
# opt-in, e.g. S8A_STROKES='{"can_a": 3, "can_b": 1, "can_c": 3}'. State (dev, official start): "+" strokes
# turn the can +23..+39 deg per 30 deg stroke in 1.6-1.9 s (can_a back-right 129 -> 168 -> 197; can_b front-middle
# -122 -> -99); "-" strokes (can_c back-left, knots 0.4-2.7 mm) turn it only 0..-10 deg (the re-grasp close runs into
# its 1.2 s limit: open item); with strokes the chain no longer fits the 45 s episode.
ST_DIR = json.loads(ENV("S9DL_STDIR", '{"can_c": 1}'))   # {"can": +1 | -1} forces the stroke direction (default: the short way)
ST_T = (T_("st_to", 0.20), T_("st_tb0", 0.22), T_("st_tb1", 0.008), T_("st_tt0", 0.28), T_("st_tt1", 0.010))   # 1.5 s per stroke
# s: open; back-turn T = tb0 + tb1 * deg; turn T = tt0 + tt1 * deg (30 deg: 0.54 s back, 0.65 s turn, peak ~85 deg/s)
# PRE-TURN strokes in the tote (opt-in, default off): after the first close and BEFORE the lift the pinch turns the
# standing can on the tote's floor toward a pre-carry yaw (closed loop on the measured yaw), re-grasping (open, hand
# back, close) when the heading window [lo, hi] runs out; the last re-grasp is at the carry's pick heading, so the
# carry itself is unchanged. The tote has an open top, so the window is ~50 deg (probe).
# HM8D_PRE = {"can": {"lo": deg, "hi": deg, "yaw": the can's yaw (deg) wanted before the carry, "n": max re-grasps}}
PRE = json.loads(ENV("HM8D_PRE", "{}"))
PRE_TOL = T_("pre_tol", 12.0)        # deg
PRE_OPEN = T_("pre_open", 0.025)     # m over the can's width while the hand turns back
PRE_IK = T_("pre_ik", 0.015)         # m: heading knots further off than this end the window there
PRE_T = (T_("pre_to", 0.2), T_("pre_tb0", 0.25), T_("pre_tb1", 0.006), T_("pre_tt0", 0.30), T_("pre_tt1", 0.008))
# the heading knots with the trunk (pre_trunk: can_c stands at the arm's reach limit, arm-only knots 19-48 mm off
# shoved it); pre_gain = the can's turn per hand turn (measured ~0.75): a stroke asks err / gain; reach_k scales the
# reach spline's times; rclear = the door's close may start this long after the right hand's way home began
PRE_TRUNK, PRE_GAIN, REACH_K = T_("pre_trunk", 0), T_("pre_gain", 1.0), T_("reach_k", 1.0)
VIA_TR = json.loads(ENV("S9DN_VIA_TR", '{"can_a": [1]}'))   # {can: [reach via knot numbers, 1 = the first]} re-solved arm-only on a ramped trunk
VIA_TR_ERR = T_("via_tr_err", 0.03)             # m: a re-solved via knot further off than this keeps the old knot
SV_TR = json.loads(ENV("S9DN_SV_TR", '{"can_a": {"Spine1_flex": 15.3}}'))   # {can: {trunk joint: max deg}} for the set-down servo's knots (arm-only on that trunk)
SV_TR_ERR = T_("sv_tr_err", 0.013)            # m: beyond this the free-trunk servo solve is used as before
T_RHOME, RCLEAR = T_("t_rhome", 1.8), T_("rclear", 0.0)
# candidate pre knots of the right hand's landing (m from the rest pose; [] = the old single pre knot;
# default: thumb-thigh 98-110 N, 0.2-0.3 s over 50 N -> 48 N in one frame). The two knobs above are
# defaults too ("{}" / sv_tr_err 0.008 = the old 87.30 plan with Chest-RightArm 88 N at 36.6 s)
LAND_PRES = json.loads(ENV("S9DO_LAND", "[[0, -0.07, 0.06, 0, 0, 0.035, 0.92]]"))
# pre_pull [dx, dy, ramp_deg] = the heading knots' centre shifts by (dx, dy) m, ramped over ramp_deg from the pick
# heading: every closed turn ends that much nearer the body, so the re-grasp at the pick heading stays in reach
PRE_PULL = TUNE.get("pre_pull")
PRE_CTR = T_("pre_ctr", 0)   # 1 = while the pinch opens the hand centres on the can where it stands (no drag on the way back)
# (opt-in, defaults = unchanged): pp_kw = extra CarryPP keywords of every can move (e.g. {"v_close": 0.12,
# "squeeze_rate": 0.05, "v_down": 0.09}); r_pre 1 = the right hand pre-reaches to r_pre_d m off the first can's grasp
# pose (step R_pre, after L_reach, T t_rpre s) while the left hand opens the door
PP_KW, R_PRE, T_RPRE = dict(TUNE.get("pp_kw", {})), T_("r_pre", 1), T_("t_rpre", 1.6)
R_PRE_D = tuple(TUNE.get("r_pre_d", (0.0, -0.05, 0.17)))
if ENV("HM8D_MOVES"):
    MOVES = [(m[0], float(m[1]), float(m[2]), tuple(m[3]), (tuple(m[4]) if m[4] else None))
             for m in json.loads(ENV("HM8D_MOVES"))]
GRIP = T_("grip", 5.0)       # x the can's weight (rubric C2 full band 4.5-6.2)
REACH_VIA = {"can_a": (0.20, -0.08, 1.02), "can_b": (0.24, -0.08, 1.02)}   # m: the wrist passes here, behind the table
                                    # edge (a1: a via over the edge ran the hand into its front face); dev f1:
                                    # the direct reach to can_a ran the hand into the cabinet's right wall, 386 N)
for _k, _v in json.loads(ENV("HM6R_MOVE_OVERRIDE", "{}")).items():
    _mv = (_v[0], float(_v[1]), float(_v[2]), _v[3] if _v[3] == "tote" else tuple(_v[3]),
           None if _v[4] is None else tuple(_v[4]))
    if int(_k) < len(MOVES):
        MOVES[int(_k)] = _mv
    else:
        MOVES.append(_mv)
SEL = [int(i) for i in ENV("HM6R_MOVES", ",".join(map(str, range(len(MOVES))))).split(",") if i != ""]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_about(k, a):
    k = unit(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def door_q(ctx):
    return float(ctx.obs["extra"].get(f"{DOOR}_q", 0.0))


def frame_pose(loc, c, pairs) -> Pose:
    """Wrist pose putting the wrist-local point loc at world c, local directions onto world directions (SVD fit)."""
    A = np.stack([a for a, _ in pairs], 1)
    Bm = np.stack([unit(b) for _, b in pairs], 1)
    U, _, Vt = np.linalg.svd(Bm @ A.T)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return Pose(np.asarray(c, float) - R @ loc, R)


class Bar:
    """The bar pull from the constants: centre, door outward normal n, along (hinge -> free edge) at door angle q."""

    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"][DOOR]
        j = c["joint"]
        self.piv = np.asarray(j["pivot_world"], float)
        self.axis = unit(j["axis_world"])
        h = c["handle"]
        P0 = c["handle_pose0"]
        R0 = dd_quat(P0["quat"])
        self.c0 = np.asarray(P0["pos"], float) + R0 @ np.asarray(h["centre_local"], float)
        self.n0 = unit(R0 @ np.asarray(h["out_local"], float))
        self.up = unit(R0 @ np.asarray(h["axis_local"], float))
        d = self.c0 - self.piv
        d = d - self.up * float(d @ self.up) - self.n0 * float(d @ self.n0)
        self.al0 = unit(d)                      # along the door, hinge -> free edge
        self.r = float(h["radius"])

    def at(self, q):
        Rd = rot_about(self.axis, q)
        return self.piv + Rd @ (self.c0 - self.piv), Rd @ self.n0, Rd @ self.al0


def dd_quat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def hook_frame(ctx, hand_q, fingers=HOOK_FINGERS, side="L"):
    """Wrist-local distal-pad point, pad normal and finger-stack axis (index -> little) of the hand in hand_q."""
    k, pre = ctx.kin, ("RightHand" if side == "R" else "LeftHand")
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    ix, pk = k.body_pose(f"{pre}Index1").p, k.body_pose(f"{pre}Pinky1").p
    kn = k.body_pose(f"{pre}Middle1").p
    f = unit(kn - W.p)
    a = unit(pk - ix)
    a = unit(a - f * (a @ f))
    seg = [(k.body_pose(f"{pre}{g}4").p, np.asarray(k.site(f"{pre}{g}End"), float)) for g in fingers]
    d = unit(np.mean([unit(b - a_) for a_, b in seg], 0))
    d = unit(d - a * (a @ d))
    pn = unit(np.cross(d, a)) * (1.0 if side == "R" else -1.0)
    p = np.mean([0.5 * (a_ + b) for a_, b in seg], 0) + 0.0065 * pn
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (p - W.p), W.R.T @ pn, W.R.T @ a


def knots(qdeg):
    qs = [k[0] for k in KNOTS]
    return (math.radians(float(np.interp(qdeg, qs, [k[1] for k in KNOTS]))),
            math.radians(float(np.interp(qdeg, qs, [k[2] for k in KNOTS]))))


def hook_pose(ctx, q, slide=0.0, gap=0.0, back=0.0):
    """Wrist pose of the left hook at door angle q: distal pads `gap` m behind the bar's back (negative = pressed in),
    slid `slide` m toward the hinge, the hand rolled about the bar by the knots."""
    bar, (loc, pn_l, a_l) = ctx.blackboard["hm6r_bar"], ctx.blackboard["hm6r_hookf"]
    p, n, al = bar.at(q)
    beta, tilt = knots(math.degrees(q))
    pn = _Rz(beta) @ n
    a_w = rot_about(pn, tilt) @ (-bar.up)
    c = p + BAR_DZ * bar.up - (bar.r + gap) * pn - slide * al + back * n
    return frame_pose(loc, c, [(pn_l, pn), (a_l, a_w)])


def trunk_home_q(ctx):
    init = ctx.info["init_targets"]
    return {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]])
            for n in ctx.info["actuator_names"] if n.split("_")[0] in ("Spine1", "Spine2", "Chest")}


def ik_target(goal_fn, hand_q, side="L", parts=(DOOR,), home_trunk=False):
    """JointPathReach target: plan-time IK (restarts, keep-outs with the door's parts excluded) of goal_fn(ctx).
    home_trunk: solved on the trunk's START posture (the trunk is on its way home while the reach runs)."""
    def f(ctx):
        k = ctx.kin
        G = goal_fn(ctx)
        ko = k.default_keep_outs(ctx.scene, side, grasp=parts, cross_body=True, mounted="geom", containers="exact")
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        if home_trunk:
            k.set_commanded(trunk_home_q(ctx))
        sol = k.solve(side, G, keep_out=ko, hand_q=hand_q, iters=200, restarts=True, err="final")
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ik_target", side=side, pos_mm=round(1e3 * sol.pos_err_true_m, 1),
                 rot_deg=round(math.degrees(sol.rot_err_true_rad), 1), pen_mm=round(1e3 * sol.penetration_m, 1))
        return {n: v for n, v in sol.targets.items() if n.startswith(side + "_")}, G, hand_q
    return f


def home_target_of(side):
    def f(ctx):
        init = ctx.info["init_targets"]
        names = [n for n in ctx.info["actuator_names"] if n.startswith(side + "_")
                 and not any(j in n for j in ("hip", "knee", "ankle", "toe"))]
        q = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(q)
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        P = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
        k.sync(ctx.obs["mj_qpos"])
        hand = {n: v for n, v in q.items() if any(g in n for g in ("thumb", "index", "middle", "ring", "little"))}
        return {n: v for n, v in q.items() if n not in hand}, P, hand
    return f


def hand_force(ctx, parts, pre):
    """Net force of one hand ON the parts (world, N)."""
    f = np.zeros(3)
    for c in ctx.obs["contacts"]:
        if c["a"].startswith(pre) and c["b"] in parts:
            f += c["force"] * np.asarray(c["normal"], float)
        elif c["b"].startswith(pre) and c["a"] in parts:
            f -= c["force"] * np.asarray(c["normal"], float)
    return f


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class BarHookOpen(Skill):
    """Slide the hooked fingers in behind the bar, pull the door open riding the measured angle, back off, slide out."""
    name = "bar_hook_open"

    def __init__(self, side="L", timeout_s=9.0):
        self.side, self.claims, self.timeout_s = side, (f"{side}_arm", f"{side}_hand"), timeout_s
        self.t_expected_end = None

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        self._ctx = ctx
        self.q0 = door_q(ctx)
        self.qc = self.q0
        W = drv.commanded_wrist(ctx)
        self.e0 = np.asarray(W[0], float) - np.asarray(hook_pose(ctx, self.q0, PRE_SLIDE, PRE_GAP).p, float)
        self.t0, self.t1, self.t2 = ctx.t, None, None
        self.slide, self.gap, self.depth, self.peak, self.back = PRE_SLIDE, PRE_GAP, 0.0, 0.0, 0.0
        self.phase = "in"
        drv.track = _FnTrack(self.wrist_goal)
        self.t_expected_end = ctx.t + T_IN + T_OPEN + T_OUT + 0.5
        ctx.mark(skill=self.name, event="start", e0_mm=np.round(self.e0 * 1e3, 1).tolist(),
                 q0=round(math.degrees(self.q0), 1))

    def wrist_goal(self, t):
        G = hook_pose(self._ctx, self.qc, self.slide, self.gap, self.back)
        fade = 1.0 - M.minjerk((t - self.t0) / T_IN)
        return np.asarray(G.p, float) + fade * self.e0, np.asarray(G.R, float)

    def step(self, ctx):
        self._ctx = ctx
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, HOOK_L)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        q = door_q(ctx)
        bar = ctx.blackboard["hm6r_bar"]
        _, n, _ = bar.at(q)
        beta, _ = knots(math.degrees(q))
        pn = _Rz(beta) @ n
        F = hand_force(ctx, (DOOR, "pantry_door"), "LeftHand" if self.side == "L" else "RightHand")
        Fp = float(F @ pn)
        self.peak = max(self.peak, Fp)
        t = ctx.t
        if self.phase == "in":
            u = M.minjerk((t - self.t0) / T_IN)
            self.slide = PRE_SLIDE * (1.0 - u)
            if u >= 1.0:
                self.phase, self.t1 = "pull", t
                ctx.mark(skill=self.name, event="hooked", F=round(Fp, 2), q=round(math.degrees(q), 1))
        elif self.phase == "pull":
            s = t - self.t1
            lag = q < self.qc - math.radians(2.0)     # the door lags the command: the catch, or the pads slipping
            if lag or Fp > F_PULL:
                self.depth = float(np.clip(self.depth + K_PULL * (F_PULL - Fp) * ctx.dt, 0.0, D_MAX))
            self.gap = PRE_GAP - (PRE_GAP + PULL_D) * M.minjerk(s / 0.3) - self.depth
            prof = self.q0 + (Q_OPEN - self.q0) * M.minjerk(s / T_OPEN)
            self.qc = min(prof, q + LEAD)
            if s >= T_OPEN and (q >= Q_OPEN - math.radians(3.0) or s > T_OPEN + 0.8):
                self.phase, self.t2, self.gap2, self.qc = "out", t, self.gap, q
                ctx.mark(skill=self.name, event="opened", q=round(math.degrees(q), 1), peak=round(self.peak, 1),
                         s=round(s, 2))
        elif self.phase == "out":
            # let go: unload the bar (pads OUT_GAP behind it), slide the fingers out toward the hinge, then back the hand
            # off along the door's normal before any move toward the free edge (dev d2-d4: relaxing the hook swung a tip
            # into the door face, 4 deg shut; a home path heading straight back runs mostly along the door toward its
            # free edge at 55 deg and re-hooked the bar: 34 N, the door flung to 88 deg)
            u = (t - self.t2) / T_OUT
            self.gap = self.gap2 + (OUT_GAP - self.gap2) * M.minjerk(u / 0.3)
            self.slide = OUT_SLIDE * M.minjerk((u - 0.15) / 0.5)
            self.back = OUT_BACK * M.minjerk((u - 0.45) / 0.55)
            if t - self.t2 >= T_OUT:
                ctx.mark(skill=self.name, event="done", q=round(math.degrees(q), 1))
                drv.update(ctx)
                return Status.DONE
        if int(round(t / ctx.dt)) % 15 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(math.degrees(q), 1),
                     qc=round(math.degrees(self.qc), 1), Fp=round(Fp, 2), F=np.round(F, 1).tolist(),
                     depth_mm=round(1e3 * self.depth, 1), gap_mm=round(1e3 * self.gap, 1),
                     ik_mm=round(1e3 * drv.ik.pos_err_m, 1) if drv.ik is not None else None)
        drv.update(ctx)
        return Status.RUNNING


# ---- close: the same hook from the hinge side, the thumb closed in front of the bar (a full wrap), the door
# pushed shut by the thumb riding the measured angle (BarHookOpen run backwards) ----
WRAP_TH = {"L_thumb_cmc_flex": T_("w_cf", 0.65), "L_thumb_cmc_abd": T_("w_ca", 0.5), "L_thumb_cmc_opp": T_("w_co", 1.2),
           "L_thumb_mcp_flex": T_("w_mf", 0.1), "L_thumb_ip_flex": T_("w_if", 0.1)}
# probe (grid over the 5 thumb joints, hook fingers fixed): the thumb's distal pad at
# 24 mm out from the finger pads along the pad normal (the 10 mm bar between them, ~6 mm slack), centred on the bar
# (0.1 mm), 32 mm above the pads along it (posts 64 mm from the centre); no thumb joint near a range end
WRAP_L = {**HOOK_L, **WRAP_TH}
T_WRAP = T_("t_wrap", 0.4)           # s: the thumb closes round the bar
Q_SHUT = math.radians(T_("q_shut", -2.0))   # the profile ends 2 deg past shut (the carcass stops it; the catch holds)
T_CLOSE = T_("t_close", 1.5)         # s: a person swings a cabinet door shut in ~1-1.5 s
LEAD_C = math.radians(T_("lead_c", 4.0))    # the commanded angle runs at most this far ahead (shut-ward) of the door
C_GAP = T_("c_gap", 0.005)           # m: the finger pads this far behind the bar's back while the thumb pushes
                                     # (k1 at 2 mm: the closing thumb pressed the bar front, 9.5 N)
Q_DONE = math.radians(1.5)           # shut: under this for C_HOLD s
C_HOLD = 0.3
C_BACK = T_("c_back", 0.05)          # m, the close's reach ends this far off the hook's pre pose along the door's outward
                                     # normal (run f1: ending 8 mm off the face, the index tip touched the door, 7 N)
C_T_OUT = T_("c_t_out", 0.7)         # s, the close's own let-go / slide-out time (T_OUT is the open's: changing that
                                     # shifts every later step, run f2)
C_TRH = T_("c_trh", 1.8)             # s, the trunk's way home assumed by the close's reach (0 = the old check)
C_SYNC = T_("c_sync", 1)             # 1 = BarWrapClose starts from the commanded pose (drvsync)
C_FOLLOW = T_("c_follow", 0.15)      # s, low-pass of the frame's door angle during the slide-in (0 = frozen, the old law)


class BarWrapClose(Skill):
    """From the hook's pre pose: slide in behind the bar, close the thumb in front of it, wait for `gate`, push the
    door shut riding the measured angle, open the thumb, slide out toward the hinge, back off."""
    name = "bar_wrap_close"

    def __init__(self, side="L", gate=None, timeout_s=12.0):
        self.side, self.claims, self.timeout_s = side, (f"{side}_arm", f"{side}_hand"), timeout_s
        self.gate = gate
        self.t_expected_end = None

    def start(self, ctx):
        if C_SYNC:     # drop the driver's stale joint targets (else a lunge at 52.9 s, wrist 73 mm in 0.08 s)
            DS.sync(ctx, self.side)
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        self._ctx = ctx
        self.q0 = door_q(ctx)
        self.qc = self.q0
        W = drv.commanded_wrist(ctx)
        self.e0 = np.asarray(W[0], float) - np.asarray(hook_pose(ctx, self.q0, C_PRE_SLIDE, PRE_GAP, C_BACK).p, float)
        self.t0, self.t1, self.t2, self.t_ok = ctx.t, None, None, None
        self.slide, self.gap, self.back = C_PRE_SLIDE, PRE_GAP, C_BACK
        self.phase = "in"
        drv.track = _FnTrack(self.wrist_goal)
        self.t_expected_end = ctx.t + T_IN + T_WRAP + T_CLOSE + C_HOLD + C_T_OUT + 0.3
        ctx.mark(skill=self.name, event="start", e0_mm=np.round(self.e0 * 1e3, 1).tolist(),
                 q0=round(math.degrees(self.q0), 1))

    def wrist_goal(self, t):
        G = hook_pose(self._ctx, self.qc, self.slide, self.gap, self.back)
        # with the standoff the reach's end error is taken out first, still off the door (the reach, solved
        # on the home trunk, ended 33 mm nearer the door than asked: the seated pelvis shifts with the lean)
        fade = 1.0 - M.minjerk((t - self.t0) / ((0.45 if C_BACK > 0 else 1.0) * T_IN))
        return np.asarray(G.p, float) + fade * self.e0, np.asarray(G.R, float)

    def step(self, ctx):
        self._ctx = ctx
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        q, t = door_q(ctx), ctx.t
        F = hand_force(ctx, (DOOR, "pantry_door"), "LeftHand" if self.side == "L" else "RightHand")
        hq = HOOK_L
        if self.phase == "in":
            u = M.minjerk((t - self.t0) / T_IN)
            if C_BACK > 0:      # first in from the standoff along the door's normal, then the slide behind the bar
                self.back = C_BACK * (1.0 - M.minjerk((t - self.t0 - 0.25 * T_IN) / (0.45 * T_IN)))
                u = M.minjerk((t - self.t0 - 0.4 * T_IN) / (0.6 * T_IN))
            self.slide = C_PRE_SLIDE * (1.0 - u)
            self.gap = PRE_GAP + (C_GAP - PRE_GAP) * u
            if C_FOLLOW:   # the frame follows the measured door while sliding in (low-pass): a light touch no
                self.qc += (q - self.qc) * min(1.0, ctx.dt / C_FOLLOW)   # longer leaves the hand at a stale angle
            if u >= 1.0:
                self.phase, self.t1 = "wrap", t
        elif self.phase == "wrap":
            u = M.minjerk((t - self.t1) / T_WRAP)
            hq = {n: HOOK_L[n] + u * (WRAP_L[n] - HOOK_L[n]) for n in HOOK_L}
            # the frame stays at the door's angle at the start (k1: following the measured angle here let the closing
            # thumb push the door 11 deg shut before the push; with the gate waiting that could swing it into the arm)
            if u >= 1.0 and (self.gate is None or self.gate(ctx)):
                self.phase, self.t1, self.q0 = "push", t, (self.qc if C_FOLLOW else q)   # no frame step
                ctx.mark(skill=self.name, event="wrapped", q=round(math.degrees(q), 1), F=np.round(F, 1).tolist())
        elif self.phase == "push":
            hq = WRAP_L
            s = t - self.t1
            prof = self.q0 + (Q_SHUT - self.q0) * M.minjerk(s / T_CLOSE)
            self.qc = max(prof, q - LEAD_C)
            self.t_ok = (self.t_ok or t) if q < Q_DONE else None
            if (self.t_ok is not None and t - self.t_ok >= C_HOLD) or s > T_CLOSE + 1.5:
                self.phase, self.t2, self.qc = "out", t, max(q, 0.0)
                ctx.mark(skill=self.name, event="shut", q=round(math.degrees(q), 2), s=round(s, 2))
        elif self.phase == "out":
            u = (t - self.t2) / C_T_OUT
            w = M.minjerk(u / 0.3)
            hq = {n: WRAP_L[n] + w * (HOOK_L[n] - WRAP_L[n]) for n in HOOK_L}
            self.gap = C_GAP + (OUT_GAP - C_GAP) * w
            self.slide = OUT_SLIDE * M.minjerk((u - 0.25) / 0.45)
            self.back = OUT_BACK * M.minjerk((u - 0.5) / 0.5)
            if t - self.t2 >= C_T_OUT:
                ctx.mark(skill=self.name, event="done", q=round(math.degrees(q), 2))
                write(ctx, hq)
                drv.update(ctx)
                return Status.DONE
        write(ctx, hq)
        if int(round(t / ctx.dt)) % 15 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(math.degrees(q), 1),
                     qc=round(math.degrees(self.qc), 1), F=np.round(F, 1).tolist(),
                     ik_mm=round(1e3 * drv.ik.pos_err_m, 1) if drv.ik is not None else None)
        drv.update(ctx)
        return Status.RUNNING


class DoorPreReach(JP.JointPathReach):
    """JointPathReach whose approach offset (`pre`) follows the door's outward normal at its CURRENT angle (dev f3: the
    right hand had pushed the door 58 -> 64.6 deg; an approach along the 57-deg normal ran the left fingers into the bar
    and swung the door to 30 deg before the close)."""

    def __init__(self, *a, pre_d=0.06, pre_dz=0.01, **k):
        super().__init__(*a, **k)
        self.pre_d, self.pre_dz = pre_d, pre_dz

    def start(self, ctx):
        n = ctx.blackboard["hm6r_bar"].at(door_q(ctx))[1]
        self.pre = self.pre_d * np.asarray(n, float) + np.array([0.0, 0.0, self.pre_dz])
        if C_TRH > 0:
            # the trunk goes home (TrunkHome, C_TRH s, started with this reach) while the arm reaches: the target
            # posture is solved on the home trunk and the path is checked against the door with the trunk where it
            # will be at each sample (the old path, checked on the leaned trunk, clipped the open door)
            q0, q1 = commanded(ctx, list(trunk_home_q(ctx))), trunk_home_q(ctx)
            self.assume = q1
            self.assume_at = lambda c, tr: {n_: q0[n_] + (q1[n_] - q0[n_]) * M.minjerk(tr / C_TRH) for n_ in q1}
        return super().start(ctx)


class SetFlag(Skill):
    name = "set_flag"

    def __init__(self, key):
        self.key, self.claims, self.timeout_s = key, (), 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


# ---- close ----
def door_geo(ctx, q=None):
    bar = ctx.blackboard["hm6r_bar"]
    p, n, al = bar.at(door_q(ctx) if q is None else q)
    return p, n, al


def shut_goals(ctx, pf):
    """Left pads flat on the open door's outer face near its free edge (push direction = into the face)."""
    p, n, al = door_geo(ctx)
    off = float(ctx.info["constants"]["objects"][DOOR]["params"]["bar_off"])
    c = p - off * n - SHUT_AL * al
    out = []
    for yaw in (0.0, 25.0, -25.0):
        f = dd.rot_about(-n, math.radians(yaw)) @ np.array([0.0, 0.0, 1.0])
        out.append(dd.pad_pose(pf, c, -n, f, 0.02))
    return out


# ---- cans ----
class TrunkPinchPP(PP.PinchPickPlace):
    """PinchPickPlace with trunk=True: every chain's missing joints are filled with their commanded value."""

    def _chain(self, ctx, poses, hand_qs):
        out, bad, err = super()._chain(ctx, poses, hand_qs)
        keys = set().union(*map(set, out)) | getattr(self, "_keys", set())
        self._keys = keys
        if any(set(q) != keys for q in out):
            cur = commanded(ctx, sorted(keys))
            out = [{**cur, **q} for q in out]
        return out, bad, err


# the carcass walls and the door as keep-outs of every can-move IK (plan-time knots and seek retargets), for the
# whole arm. The task's "pantry" object model covers the door body only; the mount (a separate body) was missing, so
# the planned knots ran the right forearm 25-44 mm into the right wall's front edge and the top panel's front edge
# (plan-time probe), and the re-grasp's retreat put the upper arm on the open door's free edge
# (dev f2: the door pushed 58 -> 110 deg, the right hand lost). GROUP_MARGIN per link group (10 / 10 / 5 / 3 mm).
CAB_GEOMS = ("pantry_mount_bottom", "pantry_mount_top", "pantry_mount_left", "pantry_mount_right", "pantry_mount_back")
DOOR_GEOMS = ("pantry_door_slab", "pantry_bar", "pantry_post0", "pantry_post1")
CAB_KO = T_("cab_ko", 1)


def _extra_kos():
    from hoigenbench.skills.kin import KeepOut
    g = ("upper", "forearm", "hand", "fingers")
    return [KeepOut("geom", CAB_GEOMS, g, None, "carcass"), KeepOut("geom", DOOR_GEOMS, g, T_("door_m", 0.02), "door")]


class _KoScope:
    """Shadow kin.default_keep_outs with the scene's defaults + _extra_kos() while one solve runs."""

    def __init__(self, kin):
        self.kin = kin

    def __enter__(self):
        if CAB_KO:
            base = type(self.kin).default_keep_outs
            self.kin.default_keep_outs = lambda *a, **k: base(self.kin, *a, **k) + _extra_kos()
        return self

    def __exit__(self, *a):
        self.kin.__dict__.pop("default_keep_outs", None)


def _slerp_R(Ra, Rb, u):
    from hoigenbench.skills.motion import _exp, _rotvec
    return _exp(u * _rotvec(Rb @ Ra.T)) @ Ra


class CarryPP(TrunkPinchPP):
    """TrunkPinchPP whose carry goes straight up out of the tote (LIFT), then to a via in front of the cabinet (`front`:
    ctx -> the object's base centre there), then to the hover over the spot: two more plan-time IK knots in the same
    warm-started chain, one carry spline of three overlapped minimum-jerk segments (no stop at the knots)."""

    def __init__(self, *a, lift=0.14, front=None, over=None, strokes=None, pre_turn=None, **k):
        super().__init__(*a, **k)
        self.pturn, self._pt = pre_turn, None
        self.lift, self.front, self.over = float(lift), front, over
        self.strokes, self._st = strokes, None      # {"n": budget, "th": the hand's heading at the set-down (deg)}
        self._q_lift = self._q_front = self._q_over = None
        self._inx = False

    def _ik(self, ctx, pose, hand_q, restart):
        with _KoScope(ctx.kin):
            return super()._ik(ctx, pose, hand_q, restart)

    def _arm_solve(self, ctx, *a, **k):
        with _KoScope(ctx.kin):
            return super()._arm_solve(ctx, *a, **k)

    def _chain(self, ctx, poses, hand_qs):
        if len(poses) == 2 and self.obj in SV_TR and getattr(self, "phase", None) == "carry" and getattr(self, "names", None):
            # the set-down servo's two knots (hover, down) solved from the commanded trunk with its flexion bounded
            # (the free-trunk re-solve left Spine1 at 14-15 deg in some chains and 18-20 in others; at 18-20 the strokes'
            # back-turn laid the upper arm on the chest, 76-93 N, or lost its knots)
            base = commanded(ctx, self.names)
            base.update({n: min(base[n], math.radians(v)) for n, v in SV_TR[self.obj].items() if n in base})
            out, e, prev = [], 0.0, base
            sd = ctx.kin.solve_defaults
            old = sd.get("trunk_bounds")
            sd["trunk_bounds"] = {**(old or {}), **{n: (-math.pi, math.radians(v)) for n, v in SV_TR[self.obj].items()}}
            try:
                for P, hq in zip(poses, hand_qs):
                    sol, prev = self._trunk_solve(ctx, P, hq, prev)   # arm-only first, then with the bounded trunk
                    e = max(e, float(sol.pos_err_m))
                    out.append(prev)
            finally:
                if old is None:
                    sd.pop("trunk_bounds", None)
                else:
                    sd["trunk_bounds"] = old
            ctx.mark(skill="carry_pp", event="servo_trunk", obj=self.obj, err_mm=round(e * 1e3, 1), ok=e < SV_TR_ERR)
            if e < SV_TR_ERR:
                return out, 0, e
        if self.front is None or len(poses) != 6 or self._inx:
            return super()._chain(ctx, poses, hand_qs)
        Wpre, Wg, Wmid, Whov, Wdown, Wret = poses
        up = np.array([0.0, 0.0, 1.0])
        p_obj = np.asarray(ctx.scene.obj(self.obj).pos, float)
        Wlift = Pose(np.asarray(Wg.p, float) + self.lift * up, Wg.R)
        Rf = _slerp_R(np.asarray(Wg.R, float), np.asarray(Whov.R, float), FRONT_ROT)
        dRf = Rf @ np.asarray(Wg.R, float).T
        Wfront = Pose(np.asarray(self.front(ctx), float) + dRf @ (np.asarray(Wg.p, float) - p_obj), Rf)
        Ro = _slerp_R(np.asarray(Wg.R, float), np.asarray(Whov.R, float), OVER_ROT)
        Wover = Pose(np.asarray(self.over, float) + (Ro @ np.asarray(Wg.R, float).T) @ (np.asarray(Wg.p, float) - p_obj), Ro)
        self._inx = True
        try:
            out, bad, err = super()._chain(ctx, [Wpre, Wg, Wlift, Wover, Wfront, Whov, Wdown, Wret],
                                           [hand_qs[0], hand_qs[1]] + [hand_qs[2]] * 3 + list(hand_qs[3:]))
        finally:
            self._inx = False
        self._q_lift, self._q_over, self._q_front = out[2], out[3], out[4]
        ctx.mark(skill="carry_pp", event="vias", errs=getattr(self, "_errs", None),
                 arm=[[round(math.degrees(o_.get(f"{self.side}_{n_}", 0.0))) for n_ in ("shoulder_flex", "shoulder_abd",
                                                                                      "shoulder_rot", "elbow_flex")]
                      for o_ in out],     # (log only) the knots' arm branch + trunk
                 trunk=[[round(math.degrees(o_.get(n_, 0.0))) for n_ in ("Spine1_flex", "Spine2_flex", "Chest_flex",
                                                                         "Spine1_rot", "Spine2_rot", "Chest_rot")]
                        for o_ in out],
                 wp=[[round(float(v_), 3) for v_ in W_.p] for W_ in (Wpre, Wg, Wlift, Wover, Wfront, Whov, Wdown, Wret)],
                 clav=[[round(math.degrees(o_.get(f"{self.side}_{n_}", 0.0))) for n_ in ("clav_elev", "clav_prot",
                       "forearm_pron", "wrist_flex", "wrist_dev")] for o_ in out])
        return [out[0], out[1], out[2], out[5], out[6], out[7]], bad, err

    def start(self, ctx):
        self._rk = REACH_K
        self._ctx = ctx
        try:
            return super().start(ctx)
        finally:
            self._rk = 1.0

    def _trunk_solve(self, ctx, pose, hand_q, base):
        """A knot WITH the trunk, warm-started at `base`; over self.names."""
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        kin.set_commanded(base)
        sol, q = self._ik(ctx, pose, hand_q, False)
        kin.sync(ctx.obs["mj_qpos"])
        return sol, {n: float(q.get(n, base[n])) for n in self.names}

    def _via_trunk(self, knots, timing):
        """The reach's via knots re-solved ARM-ONLY on a trunk ramped from the start posture to the pre knot's
        posture. The free-trunk via knots straightened the trunk (Spine1 flex 20 -> 8 deg in 0.6 s, 45 deg/s)
        and reached back across the chest with a straight arm (shoulder_abd -27 deg: Chest|RightArm 88 N)."""
        ctx, k, nv = self._ctx, self._ctx.kin, len(knots) - 3
        tr = [n for n in self.names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        t_pre = timing[nv][0] + timing[nv][1]
        out, errs = list(knots), []
        for i in [j for j in VIA_TR[self.obj] if 1 <= j <= nv]:
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets)
            k.set_commanded(knots[i])
            k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist(self.side)
            P = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
            u = min(1.0, (timing[i - 1][0] + timing[i - 1][1]) / max(t_pre, 1e-6))
            base = {**knots[i], **{n: knots[0][n] + u * (knots[nv + 1][n] - knots[0][n]) for n in tr}}
            sol, q = self._arm_solve(ctx, P, self.q_open, self.names, base=base)
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets)
            k.set_commanded(q)
            k.mj.mj_kinematics(k.m, k.d)
            e = float(np.linalg.norm(np.asarray(k.wrist(self.side).p, float) - P.p))
            errs.append((int(sol.ok), round(e * 1e3, 1), round(math.degrees(q.get("Spine1_flex", 0.0)), 1),
                         [round(math.degrees(q.get(f"{self.side}_{n_}", 0.0))) for n_ in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex")]))
            if e < VIA_TR_ERR:
                out[i] = q
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="carry_pp", event="via_trunk", obj=self.obj, knots=errs)
        return out

    def _spline(self, knots, timing):
        if (self.obj in VIA_TR and self.via is not None and len(knots) >= 4 and knots[0] is getattr(self, "q_start", None)
                and getattr(self, "_ctx", None) is not None):
            knots = self._via_trunk(knots, timing)
        ql = self._q_lift
        if getattr(self, "_rk", 1.0) != 1.0:
            timing = [(a * self._rk, T * self._rk) for a, T in timing]
        if (len(knots) == 3 and ql is not None and set(knots[1]) == set(ql)
                and max(abs(knots[1][n] - ql[n]) for n in ql) < 1e-9):
            Tc = self.Tc
            knots = [knots[0], ql, self._q_over, self._q_front, knots[2]]
            timing = [(0.0, 0.26 * Tc), (0.22 * Tc, 0.26 * Tc), (0.44 * Tc, 0.24 * Tc), (0.64 * Tc, 0.36 * Tc)]
        return super()._spline(knots, timing)


    # ---- turn strokes on the standing can (between the touch-down and the release) ----
    def _yaw_err(self, ctx):
        R = np.asarray(ctx.scene.obj(self.obj).R, float)
        return (YAW_OUT - math.degrees(math.atan2(R[1, 0], R[0, 0])) + 180.0) % 360.0 - 180.0

    def _st_next(self, ctx):
        st = self._st
        err = self._yaw_err(ctx)
        knots = [st["y0"]]
        if abs(err) > ST_TOL and st["n"] < int(self.strokes["n"]):
            sgn = 1.0 if err > 0 else -1.0
            rem = abs(err)
            if self.strokes.get("dir"):  # forced turn direction (the long way round where only one works)
                sgn = float(self.strokes["dir"])
                rem = (sgn * err) % 360.0
            K = int(min(ST_DMAX, 10.0 * math.ceil(rem / 10.0)) // 10)
            hq = self.shape.q(self.w + ST_OPEN, self.nf)
            for k in range(1, K + 1):
                g = top_rim_pinch(ctx, self.obj, self.strokes["th"] - sgn * 10.0 * k)
                sol, q = self._arm_solve(ctx, PP._wrist_pose(self.shape, self.w, g["c"], g["u"], g["a"]), hq,
                                         self.names, base=knots[-1])
                st["ik"] = round(float(sol.pos_err_m) * 1e3, 1)
                if sol.pos_err_m > ST_IK:
                    break
                knots.append(q)
        ctx.mark(skill=self.name, event="stroke", n=st["n"], yaw_err=round(err, 1), knots=len(knots) - 1, ik_mm=st.get("ik"))
        if len(knots) < 2:
            # done: the base class's release holds the arm at y0 (f_end 0) and retreats from there
            self.q_hov2 = self.q_down = st["y0"]
            self.f_end = 0.0
            self.h_rel = commanded(ctx, list(self.q_open))
            self.phase, self.t0, st["ph"] = "open", ctx.t, None
            return
        d = 10.0 * (len(knots) - 1)
        st.update(knots=knots, ph="open", t0=ctx.t, ap0=float(self.ap), Tb=ST_T[1] + ST_T[2] * d, Tt=ST_T[3] + ST_T[4] * d)

    def _st_arm(self, ctx, s):
        kn = self._st["knots"]
        s = float(np.clip(s, 0.0, len(kn) - 1))
        i = min(int(s), len(kn) - 2)
        self._arm(ctx, [kn[i][n] + (s - i) * (kn[i + 1][n] - kn[i][n]) for n in self.names])

    def _st_step(self, ctx):
        st, t = self._st, ctx.t
        K = len(st["knots"]) - 1
        if st["ph"] == "open":           # the pinch lets go (the can stands on the shelf)
            u = M.minjerk(min(1.0, (t - st["t0"]) / ST_T[0]))
            self._st_arm(ctx, 0.0)
            self.ap = st["ap0"] + u * (self.w + ST_OPEN - st["ap0"])
            write(ctx, self.shape.q(self.ap, self.nf))
            if u >= 1.0:
                st["ph"], st["t0"] = "back", t
        elif st["ph"] == "back":         # the open hand turns back about the can's axis
            u = M.minjerk(min(1.0, (t - st["t0"]) / st["Tb"]))
            self._st_arm(ctx, u * K)
            write(ctx, self.shape.q(self.ap, self.nf))
            if u >= 1.0:
                st["ph"], st["t0"], st["ok"] = "close", t, None
        elif st["ph"] == "close":        # re-grasp: close until the thumb and a finger carry, then the force loop
            self._st_arm(ctx, float(K))
            hf = PP.hand_forces(ctx, self.side, self.obj)
            th = sum(v for k, v in hf.items() if "Thumb" in k)
            both = th >= 0.3 and sum(hf.values()) - th >= 0.3
            if not both and self.ap > self.w - self.squeeze_max and st["ok"] is None:
                self.ap -= self.v_close * ctx.dt
                write(ctx, self.shape.q(self.ap, self.nf))
            else:
                self._grip(ctx)
                st["ok"] = (st["ok"] or t) if both else st["ok"]
                if (st["ok"] is not None and t - st["ok"] >= 0.12) or t - st["t0"] > 1.2:
                    st["ph"], st["t0"] = "turn", t
        elif st["ph"] == "turn":         # the pinch turns the can on the shelf back to the place heading
            u = M.minjerk(min(1.0, (t - st["t0"]) / st["Tt"]))
            self._st_arm(ctx, (1.0 - u) * K)
            self._grip(ctx)
            if u >= 1.0:
                st["n"] += 1
                self._st_next(ctx)
        return Status.RUNNING

    def step(self, ctx):
        if self.strokes and self.phase == "open" and self._st is None:
            self._st = {"n": 0, "ph": None,
                        "y0": {n: float(self.q_hov2[n] + self.f_end * (self.q_down[n] - self.q_hov2[n])) for n in self.names}}
            self._st_next(ctx)
        if self._st is not None and self._st["ph"] is not None:
            return self._st_step(ctx)
        if self._pt is not None and self._pt["ph"] is not None:
            return self._pre_step(ctx)
        ph0 = self.phase
        r = super().step(ctx)
        if self.pturn and self._pt is None and ph0 == "close" and self.phase == "carry":
            self._pre_tab(ctx)
            self._pre_next(ctx)
        return r

    # ---- pre-turn strokes at the pick site (the can stands on the tote's floor; before the lift) ----
    def _yaw(self, ctx):
        R = np.asarray(ctx.scene.obj(self.obj).R, float)
        return math.degrees(math.atan2(R[1, 0], R[0, 0]))

    def _pre_g(self, ctx, h):
        g = top_rim_pinch(ctx, self.obj, h)
        if PRE_PULL:
            k = min(1.0, abs(h - float(self.pturn["th"])) / float(PRE_PULL[2]))
            g["c"] = g["c"] + k * np.array([float(PRE_PULL[0]), float(PRE_PULL[1]), 0.0])
        return g

    def _pre_tab(self, ctx):
        th = float(self.pturn["th"])
        hq = self.shape.q(self.w, self.nf)
        tab = {th: {n: float(self.qs[1][n]) for n in self.names}}
        errs = []
        lean = None
        if PRE_TRUNK == 2:
            # ONE trunk posture for every heading knot = the trunk of the far window end's trunk-including knot
            # (per-heading trunk knots, pre_trunk 1, swung the trunk 14 deg per stroke and tilted the can: dev c1)
            far = float(self.pturn["lo"] if abs(self.pturn["lo"] - th) > abs(self.pturn["hi"] - th) else self.pturn["hi"])
            Wp = lambda h: (lambda g: PP._wrist_pose(self.shape, self.w, g["c"], g["u"], g["a"]))(self._pre_g(ctx, h))
            qf, hh = tab[th], th         # chained in 10 deg steps (one 50 deg step stayed 48 mm off, trunk unmoved: c3)
            while abs(far - hh) > 1e-6:
                hh += math.copysign(min(10.0, abs(far - hh)), far - hh)
                sf, qf = self._trunk_solve(ctx, Wp(hh), hq, qf)
            tn = [n for n in self.names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
            s0, q0 = self._arm_solve(ctx, Wp(th), hq, self.names, base={**tab[th], **{n: qf[n] for n in tn}})
            errs.append(("lean", round(float(sf.pos_err_m) * 1e3, 1), round(float(s0.pos_err_m) * 1e3, 1),
                         [round(math.degrees(qf[n] - tab[th][n]), 1) for n in tn]))
            lean = (dict(tab[th]), {n: float(q0[n]) for n in self.names})
            tab[th] = lean[1]
        for sgn, lim in ((-1.0, float(self.pturn["lo"])), (1.0, float(self.pturn["hi"]))):
            h, base = th, tab[th]
            while (lim - h) * sgn > 1e-6:
                h += sgn * 10.0
                g = self._pre_g(ctx, h)
                W = PP._wrist_pose(self.shape, self.w, g["c"], g["u"], g["a"])
                sol, q = (self._trunk_solve(ctx, W, hq, base) if PRE_TRUNK == 1 else
                          self._arm_solve(ctx, W, hq, self.names, base=base))
                errs.append((h, round(float(sol.pos_err_m) * 1e3, 1)))
                if sol.pos_err_m > PRE_IK:
                    break
                tab[h] = {n: float(q[n]) for n in self.names}
                base = tab[h]
        ctx.mark(skill=self.name, event="pre_tab", errs=errs)
        self._pt = {"tab": tab, "lo": min(tab), "hi": max(tab), "h": th, "n": 0, "ph": None, "lean": lean}

    def _pre_arm(self, ctx, h, k=0.0, k0=0.0):
        pt = self._pt
        ks = sorted(pt["tab"])
        h = float(np.clip(h, ks[0], ks[-1]))
        i = max(0, min(len(ks) - 2, int(np.searchsorted(ks, h, side="right")) - 1))
        a, b = pt["tab"][ks[i]], pt["tab"][ks[i + 1]]
        u = (h - ks[i]) / (ks[i + 1] - ks[i])
        off, off0 = pt.get("off") or {}, pt.get("off0") or {}
        self._arm(ctx, [a[n] + u * (b[n] - a[n]) + k * off.get(n, 0.0) + k0 * off0.get(n, 0.0) for n in self.names])

    def _pre_knot(self, ctx, h):
        """The grasp knot at heading h on the can where it stands NOW, as an offset from the table (the table is
        anchored where the can stood at the first close; each turn ends on the table, so the can comes back there)."""
        pt = self._pt
        ks = sorted(pt["tab"])
        base = pt["tab"][min(ks, key=lambda x: abs(x - h))]
        g = top_rim_pinch(ctx, self.obj, h)
        sol, q = self._arm_solve(ctx, PP._wrist_pose(self.shape, self.w, g["c"], g["u"], g["a"]),
                                 self.shape.q(self.w, self.nf), self.names, base=base)
        i = max(0, min(len(ks) - 2, int(np.searchsorted(ks, h, side="right")) - 1))
        a, b = pt["tab"][ks[i]], pt["tab"][ks[i + 1]]
        u = (h - ks[i]) / (ks[i + 1] - ks[i])
        pt["off"] = {n: float(q[n]) - (a[n] + u * (b[n] - a[n])) for n in self.names}
        pt["ik"] = round(float(sol.pos_err_m) * 1e3, 1)

    def _pre_next(self, ctx):
        pt, th = self._pt, float(self.pturn["th"])
        if pt.get("lean"):               # the trunk leans to the strokes' posture first (grip closed, 0.5 s)
            pt.update(ph="lean", t0=ctx.t)
            return
        err = (float(self.pturn["yaw"]) - self._yaw(ctx) + 180.0) % 360.0 - 180.0
        h, mode, h1 = pt["h"], "carry", th
        if len(pt["tab"]) > 1 and abs(err) > PRE_TOL and pt["n"] < int(self.pturn.get("n", 4)):
            hb = float(np.clip(h + err / PRE_GAIN, pt["lo"], pt["hi"]))
            hc = float(np.clip(th - err / PRE_GAIN, pt["lo"], pt["hi"]))
            if abs(hb - h) >= 8.0:
                mode, h1 = "turn", hb
            elif abs(hc - h) >= 8.0:
                mode, h1 = "open", hc
        if mode == "carry" and abs(h - th) > 1.0:
            mode = "open"
        elif mode == "carry" and PRE_TRUNK != 2 and max([abs(v) for v in (pt.get("off") or {}).values()] or [0.0]) > 0.005:
            mode = "turn"                # back onto the carry's own grasp knot (the can was re-grasped a few mm off)
        ctx.mark(skill=self.name, event="pre_turn", n=pt["n"], yaw_err=round(err, 1), h=round(h, 1), to=round(h1, 1), do=mode,
                 win=[pt["lo"], pt["hi"]])
        if mode == "carry":
            pt["ph"] = None
            self.phase, self.t0 = "carry", ctx.t
            if PRE_TRUNK == 2:           # the carry starts where the hand holds the can now (no way back to the old knot)
                self.qs[1] = commanded(ctx, self.names)
                self._spl_carry = self._spline([self.qs[1], self.qs[2], self.qs[3]],
                                               [(0.0, 0.62 * self.Tc), (0.38 * self.Tc, 0.62 * self.Tc)])
            return
        d = abs(h1 - h)
        if mode == "open":
            pt["n"] += 1
            pt["off0"] = None
            if PRE_CTR:                  # the knot at this heading on the can where it stands now
                self._pre_knot(ctx, h)
                pt["off0"], pt["off"] = pt["off"], None
        pt.update(ph=mode, t0=ctx.t, h0=h, h1=h1, ap0=float(self.ap), Tb=PRE_T[1] + PRE_T[2] * d, Tt=PRE_T[3] + PRE_T[4] * d)

    def _pre_step(self, ctx):
        pt, t = self._pt, ctx.t
        if pt["ph"] == "lean":
            u = M.minjerk(min(1.0, (t - pt["t0"]) / T_("pre_tlean", 0.5)))
            a, b = pt["lean"]
            self._arm(ctx, [a[n] + u * (b[n] - a[n]) for n in self.names])
            self._grip(ctx)
            if u >= 1.0:
                pt["lean"] = None
                self._pre_next(ctx)
        elif pt["ph"] == "turn":           # the closed pinch turns the can about its axis on the floor
            u = M.minjerk(min(1.0, (t - pt["t0"]) / pt["Tt"]))
            self._pre_arm(ctx, pt["h0"] + u * (pt["h1"] - pt["h0"]), 1.0 - u)
            self._grip(ctx)
            if u >= 1.0:
                pt["h"], pt["off"] = pt["h1"], None
                self._pre_next(ctx)
        elif pt["ph"] == "open":         # the pinch lets go
            u = M.minjerk(min(1.0, (t - pt["t0"]) / PRE_T[0]))
            self._pre_arm(ctx, pt["h0"], 0.0, u)
            self.ap = pt["ap0"] + u * (self.w + PRE_OPEN - pt["ap0"])
            write(ctx, self.shape.q(self.ap, self.nf))
            if u >= 1.0:
                pt["ph"], pt["t0"] = "back", t
                self._pre_knot(ctx, pt["h1"])
        elif pt["ph"] == "back":         # the open hand turns about the can's axis to the next grasp heading
            u = M.minjerk(min(1.0, (t - pt["t0"]) / pt["Tb"]))
            self._pre_arm(ctx, pt["h0"] + u * (pt["h1"] - pt["h0"]), u, 1.0 - u)
            write(ctx, self.shape.q(self.ap, self.nf))
            if u >= 1.0:
                pt["ph"], pt["t0"], pt["ok"], pt["h"] = "close", t, None, pt["h1"]
        elif pt["ph"] == "close":        # re-grasp: close until the thumb and a finger carry, then the force loop
            self._pre_arm(ctx, pt["h"], 1.0)
            hf = PP.hand_forces(ctx, self.side, self.obj)
            thf = sum(v for k, v in hf.items() if "Thumb" in k)
            both = thf >= 0.3 and sum(hf.values()) - thf >= 0.3
            if not both and self.ap > self.w - self.squeeze_max and pt["ok"] is None:
                self.ap -= self.v_close * ctx.dt
                write(ctx, self.shape.q(self.ap, self.nf))
            else:
                self._grip(ctx)
                pt["ok"] = (pt["ok"] or t) if both else pt["ok"]
                F = sum(hf.values())
                full = F >= 0.8 * self.grip_load * self.mass * 9.81
                if (pt["ok"] is not None and t - pt["ok"] >= 0.12 and full) or t - pt["t0"] > 1.2:
                    ctx.mark(skill=self.name, event="pre_closed", F=round(F, 1), thumb=round(thf, 1),
                             dt=round(t - pt["t0"], 2), ik_mm=pt.get("ik"))
                    self._pre_next(ctx)
        return Status.RUNNING


def shelf(info):
    p = info["constants"]["objects"][DOOR]
    bw = p["mount"]["box_world"]
    c, h = bw["centre"], bw["half"]
    return float(c[0]), float(c[1]), float(c[2] - h[2] + p["params"]["panel"])


def top_rim_pinch(ctx, can, th_deg):
    o = ctx.scene.obj(can)
    hi = np.asarray(ctx.info["constants"]["objects"][can]["aabb"][1], float)
    lo = np.asarray(ctx.info["constants"]["objects"][can]["aabb"][0], float)
    t = math.radians(th_deg)
    c = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, 0.0, hi[2] - DEPTH])
    return {"c": c, "u": np.array([math.cos(t), math.sin(t), 0.0]), "a": np.array([0.0, 0.0, -1.0]),
            "w": float(2 * min(-lo[0], hi[0], -lo[1], hi[1])), "fingers": 3}


# opt-in (HM6R_TUNE "claw": 1; default 0 = the top-rim pinch, unchanged): the cans are taken by a whole-hand top
# claw (claw.CylClawShape: the palm over the lid, the thumb and four fingers spread round the upper side wall): >= 3
# contacts off one line hold the can's tilt and yaw in the carry (the 2-point rim pinch let it pendulum 39-44 deg).
# claw_dz = the pads' height over the can's centre (m), claw_pg = the palm's gap over the lid, claw_kw = CylClawShape kw
CLAW = T_("claw", 0)
CLAW_DZ, CLAW_PG = T_("claw_dz", 0.015), T_("claw_pg", 0.006)
CLAW_KW = {"dz_hi": 0.9, "open_fingers": ((35.0,) * 4, (25.0,) * 4), "tilt": 25.0, "palm_max": 0.05,
           "psi_lim": (-8.0, 8.0), **TUNE.get("claw_kw", {})}
for _k in ("open_fingers", "psi_lim"):      # (json lists -> tuples: the shape cache key is hashed)
    if CLAW_KW.get(_k) is not None:
        CLAW_KW[_k] = tuple(tuple(v) if isinstance(v, list) else v for v in CLAW_KW[_k])
CLAW_PP = {"grip_load": T_("claw_grip", 5.0), **TUNE.get("claw_pp", {})}
# claw_cap = ClawPickPlace's cap dict; here only for its per-digit close (CarryPP's 8-knot chain carries no cap knot, so
# the guarded creep stands still): every digit closes until IT touches, then a balanced squeeze (one common aperture
# stopped on the thumb + little finger with the index / middle in the air: dev c2, the can fell out of the lift)
CLAW_CAP = TUNE.get("claw_cap", {"depth": 0.001, "hold_s": 0.0, "per_digit": True, "distal": True, "balance": True})


def top_cyl_claw(ctx, can, th_deg):
    o = ctx.scene.obj(can)
    hi = np.asarray(ctx.info["constants"]["objects"][can]["aabb"][1], float)
    lo = np.asarray(ctx.info["constants"]["objects"][can]["aabb"][0], float)
    t = math.radians(th_deg)
    r, hz = float(min(-lo[0], hi[0], -lo[1], hi[1])), 0.5 * float(hi[2] - lo[2])
    r = round(min(r, 0.033), 4)            # (the label patch protrudes 0.2 mm in +x: the wall's radius is the cylinder's)
    c = np.asarray(o.pos, float) + np.asarray(o.R, float) @ np.array([0.0, 0.0, 0.5 * float(hi[2] + lo[2])])
    return {"c": c, "u": np.array([math.cos(t), math.sin(t), 0.0]), "a": np.array([0.0, 0.0, -1.0]),
            "axes": (r, r, round(hz, 4)), "dz": CLAW_DZ, "fingers": 4}


def can_goal(ctx, can, turn_deg, xy, z):
    R0 = np.asarray(ctx.scene.obj(can).R, float)
    return Pose(np.array([xy[0], xy[1], z]), _Rz(math.radians(turn_deg)) @ R0)


def can_goal_at(ctx, can, turn_deg, xy, z):
    """can_goal at the shelf spot xy (shelf top z), or, xy None, turned in place where the can stands now (the tote)."""
    if xy is None:
        o = ctx.scene.obj(can)
        return can_goal(ctx, can, turn_deg, (float(o.pos[0]), float(o.pos[1])), float(o.pos[2]))
    return can_goal(ctx, can, turn_deg, xy, z)


class ClawCarry(CarryPP, claw.ClawPickPlace):
    """CarryPP (lift / over / front vias, trunk fill, keep-outs) with the cylinder top claw as its hand shape."""
    shape_cls = claw.CylClawShape


class TrunkHome(Skill):
    """The trunk joints back to their start posture (info init_targets), minimum jerk (the can reaches lean it)."""
    name = "trunk_home"

    def __init__(self, T=1.6):
        self.T, self.claims, self.timeout_s = float(T), ("trunk",), float(T) + 2.0

    def start(self, ctx):
        init = ctx.info["init_targets"]
        names = [n for n in ctx.info["actuator_names"] if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        self.q1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        self.q0 = commanded(ctx, names)
        self.t0 = ctx.t

    def step(self, ctx):
        u = M.minjerk((ctx.t - self.t0) / self.T)
        write(ctx, {n: self.q0[n] + (self.q1[n] - self.q0[n]) * u for n in self.q1})
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class LandChoiceReach(JP.JointPathReach):
    """The right hand's way home with the LANDING chosen at plan time. The path up to the pre knot is the
    JointPathReach choice (same vias, same scoring); then each `pres` candidate (the pre knot's offset from the rest
    pose) is scored with the trunk where TrunkHome will have it, and the first whose deepest penetration is within
    `tol` of the rest pose's own (the hand lies on the thigh there) wins, else the least deep. Measured cause (g6):
    the spline from the behind-above pre knot (0, -0.07, 0.06) dips 20 mm into the thigh at u 0.96 and the thumb tip
    lands 4 cm behind the rest place at 0.45 m/s: Thumb3-thigh 98 N, 0.29 s over 50 N."""

    def __init__(self, *a, pres=(), tol=0.002, trunk_T=1.8, **kw):
        super().__init__(*a, **kw)
        self.pres, self.tol, self.trunk_T = [np.asarray(v, float) for v in pres], float(tol), float(trunk_T)

    def start(self, ctx):
        from scipy.interpolate import CubicSpline
        super().start(ctx)
        if not self.pres:
            return
        s, names, k = self.side, self.names, ctx.kin
        q3, P3, hq = self.target(ctx)
        q3 = {n: float(q3[n]) for n in names}
        q0 = {n: float(v) for n, v in zip(names, self.spl(0.0))}
        q1 = {n: float(v) for n, v in zip(names, self.spl(self.knots[1]))}
        init = ctx.info["init_targets"]
        tn = [n for n in ctx.info["actuator_names"] if n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        tr1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in tn}
        tr0 = commanded(ctx, tn)
        old = self.assume_at
        self.assume_at = lambda c, t: {n: tr0[n] + (tr1[n] - tr0[n]) * M.minjerk(min(1.0, t / self.trunk_T)) for n in tn}
        try:
            v3 = np.array([q3[n] for n in names])
            v0 = np.array([q0[n] for n in names])
            rest, _ = self._score(ctx, (lambda u: v3 if u > 0.999 else v0), names)   # the rest pose alone, trunk home
            table, best = [], None
            def _sol(d_):
                self._base(ctx)
                k.set_commanded({**tr1, **q3, **hq})
                return k.solve(s, Pose(np.asarray(P3.p, float) + d_, P3.R), trunk=False, keep_out=None, hand_q=hq,
                               iters=150, restarts=False)
            for dp in self.pres:
                # [x, y, z] = the pre knot; [x, y, z, x2, y2, z2, u2] = the pre knot, then a second knot at
                # (x2, y2, z2) from the rest pose at path parameter u2: the last part comes straight down from it
                sol = _sol(dp[:3])
                q2 = {n: float(sol.targets.get(n, q3[n])) for n in names}
                if len(dp) >= 7:
                    s2 = _sol(dp[3:6])
                    q2b = {n: float(s2.targets.get(n, q3[n])) for n in names}
                    Q = np.array([[q[n] for n in names] for q in (q0, q1, q2, q2b, q3)])
                    kn = np.array(self.knots[:3] + (float(dp[6]), self.knots[3]))
                else:
                    Q = np.array([[q[n] for n in names] for q in (q0, q1, q2, q3)])
                    kn = np.array(self.knots)
                spl = CubicSpline(kn, Q, axis=0, bc_type="clamped")
                w, where = self._score(ctx, spl, names)
                table.append({"pre": [round(float(x), 3) for x in dp], "pen_mm": round(1e3 * w, 1), "at": where,
                              "err_mm": round(1e3 * sol.pos_err_m, 1)})
                if best is None or w < best[0] - 1e-9:
                    best = (w, spl, dp)
                if w <= rest + self.tol:
                    break
        finally:
            self.assume_at = old
            k.sync(ctx.obs["mj_qpos"])
        self.spl = best[1]
        ctx.mark(skill="land_choice", side=s, rest_mm=round(1e3 * rest, 1), pre=[round(float(x), 3) for x in best[2]],
                 pen_mm=round(1e3 * best[0], 1), table=table)


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def r_pre_target(can, th):
    """Opt-in r_pre: JointPathReach target of the right hand's pre-reach during the door's opening: the open
    pinch R_PRE_D m off the first can's grasp pose (above the tote, toward the person), arm only (never the trunk or
    the left arm: the left hand is working the door)."""
    def f(ctx):
        sh = PP.PinchShape.of(ctx, "R")
        g = top_rim_pinch(ctx, can, th)
        Wg = PP._wrist_pose(sh, float(g["w"]), g["c"], g["u"], g["a"])
        G = Pose(np.asarray(Wg.p, float) + np.array(R_PRE_D, float), np.asarray(Wg.R, float))
        return ik_target(lambda c: G, sh.q(float(g["w"]) + OPEN_MARGIN, int(g.get("fingers", 4))), side="R", parts=())(ctx)
    return f


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}   # body v4 (HM)
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.blackboard["hm6r_bar"] = Bar(ctx)
        ctx.blackboard["hm6r_hookf"] = hook_frame(ctx, HOOK_L)
        steps = []
        door_done = None
        if STAGE in ("full", "door"):
            q0 = door_q(ctx)
            pre = ik_target(lambda c: hook_pose(c, q0, PRE_SLIDE, PRE_GAP), HOOK_L)
            steps += [
                Step("L_reach", JP.JointPathReach("L", pre, T=T_REACH, pre=(-0.02, -0.05, 0.0),
                                                  hand_window=(0.2, 0.8)), lane="L"),
                Step("L_open", BarHookOpen("L"), lane="L", after="L_reach"),
                Step("L_home1", JP.JointPathReach("L", home_target_of("L"), T=1.6, vias=HOME_VIAS_L, pre=HOME_PRE_L,
                                                  hand_window=(0.1, 0.6)), lane="L", after="L_open")]
            door_done = "L_open"
            if R_PRE and STAGE == "full" and SEL and MOVES[SEL[0]][4] is not None:   # opt-in
                steps.append(Step("R_pre", JP.JointPathReach("R", r_pre_target(MOVES[SEL[0]][0], MOVES[SEL[0]][1]),
                                                             T=T_RPRE, hand_window=(0.3, 0.9)),
                                  lane="R", after="L_reach", on_fail=Skip()))
        last_R = None
        if STAGE in ("full", "cans"):
            cx, cy, cz = shelf(info)
            prev = R_START if (STAGE == "full" and R_START) else door_done
            pspot = None
            for i in SEL:
                can, th, turn, spot, fr = MOVES[i]
                tote = spot == "tote"     # a turn in place in the tote (open top: the forearm can stand steep)
                xy = None if tote else (cx + spot[0], cy + spot[1])
                kw = {"T_reach": T_REACH_RG} if fr is None else {"lift": LIFT, "T_carry": T_CARRY, "over": OVER,
                                                                 "T_reach": T_REACH_C,
                                            "front": (lambda c, p=(xy[0] + fr[0], fr[1], fr[2]): np.array(p))}
                vias = []
                if EXIT is not None and pspot is not None and fr is not None:
                    # out of the cabinet first, straight toward the person (the reach from the shelf to
                    # REACH_VIA swept the forearm across the open door)
                    vias.append((min(pspot[0] + EXIT[0], EXIT_XMAX), EXIT[1], EXIT[2]))
                if fr is not None and can in REACH_VIA and pspot is not None:   # (from the lap: the reach's own
                    # come-up behind the table edge; p5: REACH_VIA from the lap scraped the table's front edge, 18 mm)
                    vias.append(REACH_VIA[can])
                if vias:
                    kw["via"] = lambda c, v=tuple(vias): np.array(v, float)
                pspot = xy if not tote else None
                kw.update(PP_KW)          # opt-in ({} = unchanged)
                if CLAW:
                    kw.update(palm_gap=CLAW_PG, shape_kw=CLAW_KW, cap=(dict(CLAW_CAP) if CLAW_CAP else None))
                sk = (ClawCarry if CLAW else CarryPP)("R", can, **kw,
                                  grasp=lambda c, can=can, th=th: (top_cyl_claw if CLAW else top_rim_pinch)(c, can, th),
                                  goal=PP.frozen(f"hm6r_goal{i}", lambda c, can=can, turn=turn, xy=xy:
                                                 can_goal_at(c, can, turn, xy, cz)),
                                  flip=False, trunk=True, seek=SEEK, open_margin=OPEN_MARGIN,
                                  keep_out_kw=(KO_EARLY if (prev == R_START and R_START) else KO),
                                  grip_load=(CLAW_PP["grip_load"] if CLAW else GRIP), retreat=RETREAT,
                                  **({k_: v_ for k_, v_ in CLAW_PP.items() if k_ != "grip_load"} if CLAW else {}), timeout_s=14.0 + 2.2 * ST_N.get(can, 0) + (8.0 if can in PRE else 0.0),
                                  pre_turn=({**PRE[can], "th": th} if (can in PRE and fr is not None) else None),
                                  strokes=({"n": ST_N[can], "th": th + turn, "dir": ST_DIR.get(can)} if (ST_N.get(can, 0) and not tote) else None))
                name = f"pp{i}_{can}"
                steps.append(Step(name, sk, lane="R", after=prev, overlap_s=0.0, on_fail=Skip()))   # (dev c6: an
                # overlap started the next arm skill while the fingers were still letting go: the can knocked over)
                prev = last_R = name
            if last_R is not None:
                # jh_r 1: out of the cabinet straight toward the person (JointHome's retreat), then its checked
                # joint blend to a hover over the thigh and a slow landing (the old path: thumb on the thigh 98-105 N)
                steps.append(Step("R_home", (JH.JointHome("R", T=T_("jh_r_T", 1.4), retreat=(0.0, -1.0, 0.0),
                                                          retreat_m=T_("jh_r_m", 0.14), retreat_T=T_("jh_r_Tr", 0.6),
                                                          scene=(DOOR,)) if T_("jh_r", 0) else
                                             LandChoiceReach("R", home_target_of("R"), T=T_RHOME, vias=HOME_VIAS_R,
                                                             pre=HOME_PRE_R, hand_window=(0.1, 0.6), pres=LAND_PRES,
                                                             trunk_T=1.8)),
                                  lane="R", after=last_R))
                steps.append(Step("trunk_home", TrunkHome(1.8), lane="trunk", after=last_R))
        if STAGE in ("full", "door") and CLOSE:
            bar = ctx.blackboard["hm6r_bar"]
            n_open = bar.at(Q_OPEN)[1]
            aft = last_R if last_R is not None else "L_home1"
            if last_R is not None:
                if RCLEAR > 0:
                    steps.append(Step("R_wait", Rest(RCLEAR), lane="R2", after=last_R))
                steps.append(Step("R_clear", SetFlag("hm6t_rclear"), lane="R2", after=("R_wait" if RCLEAR > 0 else "R_home")))
                gate = (lambda c: c.blackboard.get("hm6t_rclear", False))
            else:
                gate = None
            cpre = ik_target(lambda c: hook_pose(c, door_q(c), C_PRE_SLIDE, PRE_GAP, C_BACK), HOOK_L, home_trunk=C_TRH > 0)
            steps += [
                Step("L_creach", DoorPreReach("L", cpre, T=T_("t_creach", 1.8), margin=T_("c_margin", 0.012), pre=tuple(0.06 * n_open + np.array([0, 0, 0.01])),
                                              pre_d=T_("c_pre_d", 0.06),   # opt-in knobs (defaults unchanged):
                                              # c_direct 1 = no come-up via (the left hand already waits beside the door;
                                              # the default 20-25 cm come-up taps the door top and swings it shut)
                                              **({"vias": ((0.0, -0.03, 0.02), (-0.03, -0.03, 0.0), (-0.05, -0.05, 0.04), (0.0, 0.02, 0.20))} if T_("c_direct", 1) else {}),
                                              hand_window=(0.2, 0.8)), lane="L", after=aft,
                     overlap_s=T_("c_ovl", 0.0)),
                Step("L_close", BarWrapClose("L", gate=gate), lane="L", after="L_creach"),
                Step("L_home2", (JH.JointHome("L", T=1.6, retreat=None, scene=(DOOR,), arm_rate=T_("jh_l_rate", 140.0)) if T_("jh_l", 1) else   # 0 = the old path: L hand on the trunk 170 N
                                 JP.JointPathReach("L", home_target_of("L"), T=1.6, vias=HOME_VIAS_L, pre=HOME_PRE_L,
                                                   hand_window=(0.1, 0.6))), lane="L", after="L_close")]
        steps.append(Step("rest", Rest(T_("t_rest", 0.3)), lane="watch", after=steps[-1].name))
        return Plan(*steps)


def _dump_log(policy, obs, a):
    """Diagnostics only (never changes an action): the executor log to $HGB_ADL_LOG_DIR on finish and once a second."""
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 60 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)


_act = Policy.act


def _act_logged(self, obs):
    a = _act(self, obs)
    _dump_log(self, obs, a)
    return a


Policy.act = _act_logged
