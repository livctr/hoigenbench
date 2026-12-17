"""Reference plan for bottle_backpack (ADL-089, seated), 2026-11-21/22.

Latest: all four stages run (77.56, E1-E5 + E7 + E8,
X3 / X6 full, audit OK; X5 0 only by the rubric's E6 gate: 349 deg CW at the first seated frame vs 351).
Stage C: the R hand lets go of the placed full bottle and grasps it afresh at C_SPOT; the L hand re-pinches the
lid lying on the counter with a tripod whose lid axis is tilted LID2_TILT 15 deg in the hand (the shape default 28.4 was
6 mm IK-short there: curled fingers on the counter keep-out), descending with the shape's own preshape (a_seek 0) and
drink_water's step-scoped range centring (_CEN) on the reach / pinch; lid up, carry, ThreadSeat, TwistStrokes(-1) x 14
(drink_water's re-screw tail). Stage D: the R hold carries the full bottle (D_T 4 s) with the backpack's own geoms as
keep-outs (KinOpt) and the trunk, its wrist at W_D -90 deg round the bottle (HeadingGoal; probe: IK 0 mm there),
the base servoed onto the pocket axis (BaseServo outer integral: the IK equilibrium left it 4-11 mm off), lowered
IN_DEPTH into the 4 mm-clearance sleeve (LOW_T 2 s) and let go slowly (REL_T 2 s, thumb not swung) so it slides down.

Stages B-D (dev knob BB_STAGE). B: the open
bottle is set down at WORK and grasped afresh (after the lid strokes the wrap rolled it in the hand when uprighted), lifted
to PRE_DX right of the stream; the left hand lifts the lever from below (_lib/leverlift; lever FIRST: with the
bottle under the outlet every lift pose is IK-short 10-20 mm, plan-time probes), then the bottle comes into the stream; at
N_STOP particles the left hand pushes the lever down (leverlift direction -1). C: drink_water's re-screw tail mirrored
(left tripod; the bottle held in the air tilted SC_TILT toward the left forearm: probe). D: over the pocket, base
IN_DEPTH into the sleeve, let go (text reading 5: the guided slide counts). First B-D version: 36.80 (E1-E4).

Stage A grasp: R grasp with drink_water's wide approach preshape
(the plain wrap's thumb knocked the empty bottle 46 mm away), drink_water's holding-hand Hold settings mirrored plus
alpha_min / ratio (BB_DEV hold_kw), a via point for the L lid reach (it struck the presented cap rising from the lap).
Dev knobs: BB_AZ (grasp azimuth), BB_NS (strokes), BB_DEV json {hold_kw, via, wide, thumb_open,
approach_up, reach_trunk}. At az -30, alpha_min 0.7, ratio 4.5: pinch + 4 strokes, thread 214 of 390 deg, then the
palm-less R grip let the bottle wobble (tilt 36-61 deg) and drop at 20.6 s. With these defaults (az -30, 8 strokes):
STAGE A DONE, 24.23, E1 + E2 (thread free at 27.4 s after 7 strokes of 12-56 deg, lid placed, R holds to the end).

A scripted policy on the public skill library (Reach, WrapGrasp, Hold, HoldOnSupport, TripodPinch, TwistStrokes,
PinchCarry, PinchHold, PinchRelease, Home) plus drink_water's lid pose helpers (hoigenbench/agents/adl/plans/
bottle_pour.py: the same bottle / cap entity names and closure). Reads only info / obs / ctx.kin.

    nice -n 10 python reference/run_ref.py bottle_backpack \
        reference/bottle_backpack/plan.py <out> [--start h1] [--max-seconds S]

Stage A: the right hand wraps the
bottle, lifts it and presents it in the air tilted 50 deg toward the left forearm (Present, free_yaw); the left hand
pinches the cap (tripod, at the stroke window's start azimuth), unscrews it in strokes (CCW, drink_water's twist
settings), lifts it clear and sets it on the counter in front of the basin. OPEN: the right hand loses the bottle during
the first stroke (palm never seated). WORK / HoldOnSupport / Place are left from an earlier variant (bottle standing: infeasible turn).
Planned stages: B fill (R carries the open bottle under the spout, L lifts the lever from below (_lib/leverlift's
recipe), fill to N_FULL, L pushes the lever down); C lid on (R sets the bottle back and holds it; L re-pinches the lid,
ThreadSeat, TwistStrokes CW); D pocket (R lifts the bottle over the rim, lowers it in, lets go); homes.
"""
from __future__ import annotations

import json
import math
import os

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import leverlift as LL  # noqa: E402
from _lib import pour as PL  # noqa: E402
from _lib import press_turn as PT  # noqa: E402

from hoigenbench.agents.adl.plans.bottle_pour import _up_frame, lid_clear_live, lid_spot_pose
from hoigenbench.agents.adl.policy import PlanPolicy
from hoigenbench.skills import events as E
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Plan, Retry, Skip, Step
from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
from hoigenbench.skills.reach import Home, Reach
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.transport import Carry, HoldOnSupport, Lift, Place, Present
from hoigenbench.skills.twist import ThreadSeat, TwistStrokes, seat_approach_pose

BOT, CAP = "bottle", "cap"
GRASP_H = 0.055                 # m: the right palm's contact height on the 0.10 m body (its middle, under the shoulder)
GRASP_H2 = 0.07                 # m: the re-grasp height at WORK (0.055 closed on palm + thumb only, no grasp twice;
                                # 0.07 grasped; 0.075 grasped but the fill missed the stream)
GRASP_AZ = float(os.environ.get("BB_AZ", "-30"))                # deg: palm on the bottle's front-right (the mirror image of drink_water's left grasp, -140)
WORK = (0.17, 0.06)             # m: the bottle's work spot on the counter for the lid (probe: the left tripod on the cap
                                # at the bottle's start (0.24, 0.15) is IK-short 49 mm; at (0.17, 0.06) 0.1 mm; right of the
                                # basin's corner (0.14, 0.09) by 42 mm > the 34 mm radius)
TRIPOD_H = 0.008                # m: pad height on the cap (drink_water's B2 harness balanced the three tips at 8 mm)
PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
                                # drink_water's PINCH_KW_C06N (force-driven tripod close, centred)
TWIST_KW = dict(comply=True, stiff_comply=0.6, load_T=0.35, approach=0.015, return_T=0.6, regrip_seek_mm_s=50,
                regrip_feel_lost=True, regrip_open_a=-0.3, back_guard=True, regrip_seek_through_N=2.0, center_tripod=True,
                lift_freeze=True, edge_margin_end_deg=1.0, lift_off_m=0.025, lift_T=0.5)
                                # drink_water's TWIST_KW_C06N (with the defaults every regrip missed the middle digit)
LID_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5})   # drink_water: compliant lid carry
N_STROKES = int(os.environ.get("BB_NS", "8"))                   # ~1.1 turns of thread at ~100 deg per stroke ("regripping as needed")
BRACE = 1.3                     # holding arm stiffness against the lid's torque (API 4.5: 1.3-1.5)
LID_SPOT = tuple(json.loads(os.environ.get("BB_DEV", "{}")).get("lid_spot", (-0.15, 0.04)))
                                # m: the lid's place on the counter strip in front of the basin (0 < y < 0.09), left hand
                                # side ((-0.10, 0.05) -> (-0.15, 0.04): mid-strip, an earlier release tipped the lid on its rim
                                # and the back-off rolled it 33 mm over the basin's front rim into the basin; and 5 cm clear of
                                # the bottle at C_SPOT for the re-screw)
LID_PLACE_KW = dict(touch_h=0.04, touch_v=0.04, touch_press_m=0.003, place_tol_m=0.04, ik_rescue_mm=30)
LID_RELEASE_KW = dict(soft=True, unpress=True, ik_kw={"restarts": False})
                                # drink_water's official lid set-down (bottle_pour LID_PLACE_R4 / LID_RELEASE_C06N): a slow
                                # touch-down with a 3 mm press, then the digits open without stiffness steps while the arm
                                # command moves to where the hand is (the default release tipped the lid 2 -> 68 deg)
# The lid is turned with the bottle PRESENTED in the air by the right hand, tilted toward the left forearm (drink_water's
# 'tilted50' mirrored). Probe: standing on the counter the left forearm cannot turn the vertical cap (stroke window
# 12-44 deg, forearm 61-69 deg off the cap's axis); probe: presented here, 96-98 deg (forearm 47-52 deg off the axis).
PRESENT_DX, PRESENT_Y, PRESENT_Z = 0.03, 0.0, 0.06   # m: base 3 cm right of the chest midline, over the counter's front
                                # edge, 6 cm above the counter
PRESENT_TILT, PRESENT_DIR = 50.0, -135.0   # deg: axis tilted 50 deg toward the left-front (the left forearm)
TRIPOD_AXIS_TILT = 45.0         # deg: the tripod's approach tilted with the bottle (drink_water tilted50)
DEV0 = json.loads(os.environ.get("BB_DEV", "{}"))
STAGE = os.environ.get("BB_STAGE", "D")   # dev: the last stage built (A lid off, B fill, C lid on, D pocket)
# ---- stage B: fill. The left hand lifts the lever FIRST (leverlift; kettle_fill's order), then the right
# hand brings the open bottle into the stream from its right (probes: with the bottle already under the outlet every
# lever-lift pose is IK-short 10-20 mm: the bottle blocks the clean 'side' candidates, the rest end at the clavicle's
# protraction limit; with the bottle 7 cm to the right the 'side' lift is clean, 0.5 mm)
OUT_XY = None                   # the outlet (info constants objects.faucet.emitter.outlet, read in build)
FILL_Z = float(os.environ.get("BB_FZ", "0.77"))   # m: the bottle's base under the outlet (mouth 0.1483 above it: 5 cm under
                                # the 0.968 outlet; the feasibility rig's stream stayed within 5 mm of the axis)
PRE_T = float(os.environ.get("BB_PRE_T", "3.0"))   # s: the uprighting carry (the default ~0.9 s turned the
                                # palm-less held bottle 50 -> 9 deg in 0.5 s and it rolled in the hand: 54 mm, 25 deg off)
W_FILL = float(DEV0.get("w_fill", -60.0))   # deg: the right wrist's world azimuth around the bottle at the fill (HeadingGoal)
PRE_DX = 0.07                   # m: the bottle waits this far right of the stream while the lever goes up
LEVER_S = 0.115                 # m from the pivot on the 0.13 m bar (leverlift / kettle_fill: near its free end)
Q_ON = math.radians(float(os.environ.get("BB_Q", "10")))   # lever lift: flow linear between 2 and 25 deg (407 p/s full):
                                # ~140 p/s at 10 deg, a narrow stream; fewer particles spill while the bottle comes in
IN_Q = Q_ON - math.radians(2.0)   # the bottle starts in when the lever passes this (kettle_fill)
Q_OFF = math.radians(1.0)       # the push-down's end, under the 2 deg dead band (E5 / X4)
N_STOP = int(os.environ.get("BB_NSTOP", "1110"))   # particles in the bottle when the push-down starts (82 % of the 1086
                                # = 80 % full count; the push-down adds ~0.5-1 s of flow)
FILL_S = 14.0                   # s: the push-down starts at the latest this long after the lift
LEV_PARTS = ("faucet", "faucet_lever")
R_HOLD_B = json.loads(os.environ.get("BB_DEV", "{}")).get("hold_b", {"palm_N": 3.0, "move_alpha": 0.9})   # the R hold from stage B on (FillHold)
R_HOLD_C = DEV0.get("hold_c", {})   # opt-in: the R hold's GripSpec from the push-down's end on (FillHold after_c):
                                # ratio_max 6 / ratio 4.5 squeezed the fingertip wrap to 18-24 N and rolled the full bottle OUT
                                # 1.1 s into the place (at 12 N: it slid down the hand but landed): off
R_HOLD_D = {}                   # dev (hold_d): the R hold's GripSpec from the lid's release on, e.g. {"ratio_max": 6.0}
                                # (FillHold after_c restores the spec ratio 4.5): it squeezed 25-30 N and carried as well as
                                # without it (15 N, D_T 4.0); a loss 1.3 s into the carry was at D_T 3.0
L_BACK = 0.09                   # m: the lift's release backs the left hand off this far, left-front (0.09 fixed
                                # stage B, 0.06 / 0.08 let the left thumb rest on the filling bottle; at 0.03 then the
                                # push-down reach swept the left thumb into the incoming bottle, 6.3 N, and knocked it out)
# ---- stage C: lid on. The right hand holds the full bottle in the air tilted SC_TILT toward the left forearm
# (probe: the left tripod's stroke window on the cap at (0.0, 0.04, 0.80): upright 46 deg, tilted 20 deg 70 deg);
# M5 wants <= 20 deg once water is in. The left hand re-pinches the lid on the counter, lifts it, carries it over the neck
# and screws it on: drink_water's re-screw tail (ThreadSeat + TwistStrokes(-1), its official settings) mirrored.
C_SPOT = tuple(json.loads(os.environ.get("BB_DEV", "{}")).get("c_spot", (-0.05, 0.05)))
                                # m: the full bottle stands HERE on the counter strip in front of the basin for the
                                # re-screw, held by the right hand (drink_water's on-table re-screw, its work spot (chest
                                # +0.03, 0.05) mirrored for the left tripod); probe: left tripod
                                # stroke window on the seated cap 48 deg at x -0.06 / -0.03, 38 at 0.0, 50 at -0.09; right
                                # wrap IK 0.0 mm (the in-air screw pose lost the full bottle from the right wrap on
                                # the carry, grip 15 -> 0 N in 0.4 s)
CPL_T = float(DEV0.get("cpl_t", 3.0))   # s: the full bottle's place from the stream to C_SPOT (in 1.6 s the
                                # fingertip wrap (palm 1-2 cm off) let the 0.5 kg bottle slide out 0.6 s in)
CPL_DOWN_T = float(DEV0.get("cpl_down_t", 1.0))   # s: its final lowering onto the counter (Place default 0.7)
CPL_STIFF = float(DEV0.get("cpl_stiff", 1.1))     # the carrying arm's stiffness (as R_up / R_lift2)
SC_P = (0.0, 0.04, 0.80)        # m: the bottle's base for the re-screw (probe above)
SC_TILT = float(os.environ.get("BB_SCT", "15"))   # deg: under M5's 20 deg full-credit line (closed-loop error ~5 deg)
SC_DIR = -135.0                 # deg: toward the left forearm, as in stage A
SC_T = 2.5                      # s: the full bottle's carry from the outlet to the re-screw pose
LID2_PINCH_KW = dict(PINCH_KW, dz=float(DEV0.get("lid2_dz", -0.002)), a_seek=DEV0.get("lid2_aseek", 0.0))
                                # a_seek: the re-pinch descends with the tripod's own preshape (else TripodPinch takes
                                # the blackboard's pinch_a_cap, the stage-A carry's depth on another shape: the
                                # pre-closed tips met the lid's top 7-10 mm above the contact pose at 9-15 N, the close then
                                # ran from there: index missing / 16-29 N)
LID2_TILT = 15.0                # deg: the lid's axis in the tripod's hand frame (tilt from the palm normal toward the wrist;
                                # shape default 28.4), one shape for the re-pinch, seat and screw (as drink_water). Probes:
                                # at the default the re-pinch reach on the lid lying at
                                # LID_SPOT is 6 mm IK-short (the curled fingers on the counter's keep-out;
                                # reach 5.7-8.5 mm off, the pads landed high on the lid at 20-45 N, index missing), 0 mm at
                                # 15; the seated cap's stroke window at C_SPOT: 48 deg at 15 (as at 0), none at 28.4 / 45;
                                # 60 reaches the lid (0 mm) but not the seated cap (17 mm)
_CEN = {"w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}
                                # drink_water's range centering on the re-pinch reach / pinch (step-scoped solve_defaults)
LID2_CARRY = {"grip_mode": "depth", "F_floor_N": 1.0, "grip_kw": {"stiff_hand": 0.5, "stiff_ramp": True}, "arm_rate_deg_s": 150,
              "ik_kw": {"restarts": False, "w_center": 1e-4, "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}}
SEATCARRY = {"free_yaw": False, "q_nom_key": "twist_window_cap_seat_q",
             "ik_kw": {"restarts": False, "margin_deg": 4.0, "w_center": 1e-4,
                       "center_joints": ["wrist_flex", "wrist_dev", "clav_elev", "clav_prot"]}}
SEAT_GOAL_KW = {"up_m": 0.04, "key": "twist_window_cap_seat", "edge_margin_deg": 6.0,
                "weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "pick": "span", "margin_deg": 10.0}
SEAT_KW = {"control": "track", "drop_in": False, "grip_mode": "depth", "F_floor_N": 1.0,
           "grip_kw": {"stiff_hand": 1.0, "stiff_ramp": True}, "ik_kw": SEATCARRY["ik_kw"], "arm_rate_deg_s": 150,
           "q_nom_key": "twist_window_cap_seat_q", "press_gain": 0.004, "tilt_gain": 2.0, "max_tries": 4,
           "dz_max": 0.0005, "dz_backoff": 3e-05, "push_N": 1.5}
SCREW_KW = {"n_strokes": 30, "window_key": "twist_window_cap_seat", "use_live": True, "load_T": 0.15, "approach": 0.012,
            "return_T": 0.3, "regrip_seek_mm_s": 80, "regrip_feel_lost": True, "regrip_open_a": -0.3, "back_guard": True,
            "regrip_seek_through_N": 2.0, "center_tripod": True, "lift_freeze": True, "min_turn_deg": 15.0,
            "edge_margin_deg": 5.0, "edge_margin_end_deg": 3.0, "path_margin_deg": 10.0, "back_home_ki": 2.0,
            "regrip_home_ki": 4.0, "comply": False, "pinch_min_tips": 2, "regrip_window_s": 0.6, "roll": False,
            "max_strokes": 40, "max_failed": 8, "timeout_s": 60, "regrip_branch_ik": True, "regrip_memory": False,
            "path_weights": {"wrist_flex": 1.0, "wrist_dev": 1.0}, "regrip_arrive_mm": 2.0, "seat_tol_deg": 3.0,
            "release_wait_s": 0.12, "release_open_T": 0.2, "release_unload_T": 0.08}
                                # drink_water's official re-screw tail (bottle_pour.tune: lid2_*, seat_*, screw_kw),
                                # timeout 110 -> 60 s (this episode is 120 s)
SCREW_KW["n_strokes"] = int(DEV0.get("screw_n", 30))   # dev; at 9 (~48 deg strokes): 2 strokes of 49 deg, then the
                                # live window shrank to ~31 deg (25-27 deg strokes) and two re-grips failed: slower than 30
# ---- stage D: into the pocket. The right hand carries the closed bottle upright over the pocket (base RIM_UP over
# the rim), lowers it until the base is IN_DEPTH inside the sleeve and lets go: the wrap's little finger sits ~1.5 cm
# over the base, so the hand cannot follow the bottle down the 4 mm-clearance sleeve; the rubric counts the guided slide
# after the let-go (text reading 5: a body link on the bottle within 0.3 s after its base passed the rim)
RIM_UP = 0.025                  # m: the base this far over the rim on arrival (feasibility rig: 10-30 mm releases seat)
IN_DEPTH = 0.025                # m: the base this far under the rim when the hand opens (6 -> 25 mm, a shorter
                                # drop to the floor; the wrap's little finger sits ~5 cm over the base, above the rim)
REL_T, REL_THUMB = 2.0, 0.0     # the let-go in the sleeve: the digits open over 2.0 s and the thumb is not swung away, so
                                # the full bottle slides down through the loosening fingers (the default 0.6 s / 25
                                # deg tipped it 12 deg as the grip went, and it wedged 51 mm down the 4 mm-clearance sleeve)
W_D = -90.0                     # deg: the right wrist's world azimuth round the bottle over / into the pocket (probe
                                # with the backpack's geoms as keep-outs + trunk: palm az -90 IK 0 mm over the rim, 0-2 mm
                                # lowered; -60: 6-7 / 6-14 mm; Present(free_yaw) chose a heading 6-12 mm IK-short:
                                # the lowering lagged, the bottle tilted 9-13 deg and caught on the rim); None = free_yaw
LOW_T = 2.0                     # s: the 5 cm lowering into the sleeve (at 1.2 s: the bottle tilted 9 deg in the
                                # hand in the first 0.5 s, before any pack contact, and caught on the rim at 13 deg)
OVER_TOL = 0.002                # m: the bottle's base on the pocket's axis within this before it is lowered (the sleeve's
                                # radial clearance is 4 mm; 'arrived' at the default 15 mm, the base landed on the rim;
                                # at 4 mm: 4.4 mm off in y, on the rim -> BaseServo)
D_T = 4.0                       # s: the full bottle's carry from C_SPOT to over the pocket (~0.5 m; 2.5 -> 3.0, the
                                # fingertip wrap slid on the 1.6 s place)
R_HOLD_KW = {"thumb_alpha": 0.3, "pull_in": {"mcp": -0.2, "curl": 0.35, "cmc": 0.3}, "brace_alpha": 0.6,
             "alpha_min": 0.7, "ratio": 4.5}   # alpha_min / ratio keep the palm-less wrap from relaxing
                                # (without: alpha fell to 0.3 and the bottle slid out); ratio 4.5 = C4's full band 4.5-6.2
                                # drink_water's holding hand (bottle_pour L_HOLD_KW + brace 0.6), mirrored to the right
R_THUMB_OPEN, R_APPROACH_UP = 20.0, 0.015   # drink_water's bottle reach: thumb opened 20 deg, approach 15 mm higher
L_VIA = (-0.10, -0.15, 0.14)    # m from the cap: the left lid reach passes there, above and outside the presented cap
                                # (b4: rising straight from the lap the tripod's index tip struck the cap's side at 22 N,
                                # 0.5 s into the reach, and knocked the bottle 19 deg in the right hand)
DEV = json.loads(os.environ.get("BB_DEV", "{}"))   # dev knobs
REGRASP3 = bool(DEV.get("regrasp3", True))   # stage C: the R hand lets go of the placed full bottle and grasps it afresh


class FillHold(Hold):
    """Hold whose load mass follows the water in the bottle (bottle + particles inside x mass_each, from obs), so the
    grip regulator's force / load ratio stays in C4's band as the bottle fills (Hold's GripSpec.mass_kg is read each
    tick)."""
    def __init__(self, *a, m_each=2.8e-4, after_a=None, after_c=None, after_c_step="L_down", **kw):
        super().__init__(*a, **kw)
        self.m_each, self._k, self.after_a = float(m_each), 0, dict(after_a or {})
        self.after_c, self.after_c_step = dict(after_c or {}), after_c_step

    def step(self, ctx):
        self._k += 1
        if self.after_a and ctx.blackboard.get("steps", {}).get("L_lid_release") == "done":
            # from stage B on (c1 / c2: the palm-less wrap rolled the bottle in the hand while it was turned upright,
            # palm 7.3 -> 1.8 N): the arm keeps the palm seated (Hold palm_N) and the grip is floored during moves
            for k_, v_ in self.after_a.items():
                setattr(self, k_, v_)
            self.after_a = None
        reg = getattr(self, "reg", None)
        if self.after_c and reg is not None and ctx.blackboard.get("steps", {}).get(self.after_c_step) == "done":
            # the full bottle about to be carried: the regulator's spec ratio restored and kept (GripSpec.ratio_max
            # 2.5 < the spec ratio 4.5, so every slip reflex had LOWERED the ratio to 2.5: earlier runs held the full
            # 0.5 kg bottle at 12 N, it crept down the fingertip wrap (arm integral +26 mm at the fill, +50 mm on the
            # place) and slid out); people squeeze before they move a heavier load (Flanagan & Wing 1997)
            for k_, v_ in self.after_c.items():
                setattr(reg.spec, k_, v_)
            reg.ratio = max(float(reg.ratio), float(reg.spec.ratio))
            ctx.mark(skill="bb_plan", event="grip_c", ratio=round(float(reg.ratio), 2), **self.after_c)
            self.after_c = None
        if reg is not None and self._k % 6 == 0:
            n = int(np.count_nonzero(PL.in_container_mask(ctx, BOT)))
            reg.spec.mass_kg = float(self.mass_kg) + n * self.m_each
        return super().step(ctx)


class MouthServo:
    """Goal for the fill Present: the bottle upright (its own heading kept, PL.level_yaw), its MOUTH (base + axis x
    mouth_z, measured) driven onto the outlet's vertical and its base to z_fill by an outer integral (ki 1/s, clip
    clip_m) on top of the arm driver's own object integral. Without it the bottle sat 11 mm off the stream for 13 s
    ('arrived' within Present's 15 mm tolerance; driver integral 18 mm, unsaturated, IK clean), the mouth (11 mm radius)
    missed the 14 mm stream and the fill stalled at ~half. Reads only the scene's object poses."""
    def __init__(self, out_xy, z_fill, mouth_z, ki=0.8, clip_m=0.02, near_m=0.015, delay_s=1.5, dead_m=0.0015):
        self.tgt = np.array([out_xy[0], out_xy[1], z_fill], float)
        self.mouth_z, self.ki, self.clip = float(mouth_z), float(ki), float(clip_m)
        self.near, self.delay, self.dead = float(near_m), float(delay_s), float(dead_m)
        self.I, self.t, self.t0 = np.zeros(3), None, None

    def __call__(self, c):
        o = c.scene.obj(BOT)
        base, R = np.asarray(o.base, float), np.asarray(o.R, float)
        mouth = base + R[:, 2] * self.mouth_z
        err = np.array([self.tgt[0] - mouth[0], self.tgt[1] - mouth[1], self.tgt[2] - base[2]])
        dt = 0.0 if self.t is None else min(0.05, max(0.0, c.t - self.t))
        self.t = c.t
        self.t0 = c.t if self.t0 is None else self.t0
        n = float(np.linalg.norm(err))
        # integrate only once the bottle is at the stream (integrating the 7 cm transit wound the integral up to
        # its clip, the bottle overshot 43 mm and Present's recover re-captured it three times, then lost it)
        if c.t - self.t0 > self.delay and n < self.near and n > self.dead:
            self.I = np.clip(self.I + self.ki * dt * err * (n - self.dead) / n, -self.clip, self.clip)
        return Pose(self.tgt + self.I, PL.level_yaw(R))


class HeadingGoal:
    """Goal pose at p (callable or array) with the bottle upright and turned about its own axis so the right wrist ends
    at world azimuth w_deg around the bottle (computed once, at the first call, from obs link_pos and the bottle pose).
    The re-grasp leaves the hand anywhere around the bottle (wrist azimuth -64 / -88 deg in two runs at 42 s) and
    Present(free_yaw) turned it another +24 deg; at the fill the wrist at -40 put the upper arm on the trunk
    keep-out (clearance 0.1 mm, IK 14-22 mm short, bottle 15 mm off the stream); -48 and -57 filled."""
    def __init__(self, p, w_deg):
        self.p, self.w, self.R = p, math.radians(float(w_deg)), None

    def __call__(self, c):
        if self.R is None:
            from hoigenbench.skills import _b2util as U
            o = c.scene.obj(BOT)
            hp, _ = U.hand_pose(c, "R")
            d = np.asarray(hp, float) - np.asarray(o.base, float)
            dz = self.w - math.atan2(float(d[1]), float(d[0]))
            cz, sz = math.cos(dz), math.sin(dz)
            self.R = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]) @ PL.level_yaw(np.asarray(o.R, float))
            c.mark(skill="bb_plan", event="heading", w_now=round(math.degrees(math.atan2(float(d[1]), float(d[0]))), 1),
                   w_goal=round(math.degrees(self.w), 1))
        p = self.p(c) if callable(self.p) else self.p
        return Pose(np.asarray(p, float), self.R)


class BaseServo:
    """Goal for the pocket moves: the bottle's BASE driven onto target_fn(c) (a point) by an outer integral (ki 1/s, clip
    clip_m, only once within near_m) on top of the arm driver's own object integral, heading from `heading` (a goal
    callable whose .R is used). `prev`: a BaseServo whose integral this one starts from (the lowering keeps the over
    pose's correction). Without it, over the pocket the base stayed 4.4 mm off in y / 10 mm low with the IK 6.7 mm short
    (no joint at a wall, no keep-out binding: the trunk cost's equilibrium) and the base landed on the 4 mm rim.
    Reads only the scene's object poses."""
    def __init__(self, target_fn, heading, ki=0.8, clip_m=0.02, near_m=0.03, dead_m=0.0008, prev=None):
        self.f, self.h, self.ki, self.clip, self.near, self.dead = target_fn, heading, float(ki), float(clip_m), float(near_m), float(dead_m)
        self.I, self.t, self.prev = None, None, prev

    def __call__(self, c):
        if self.I is None:
            self.I = np.zeros(3) if self.prev is None or self.prev.I is None else self.prev.I.copy()
        tgt = np.asarray(self.f(c), float)
        base = np.asarray(c.scene.obj(BOT).base, float)
        err = tgt - base
        dt = 0.0 if self.t is None else min(0.05, max(0.0, c.t - self.t))
        self.t = c.t
        n = float(np.linalg.norm(err))
        if self.dead < n < self.near:
            self.I = np.clip(self.I + self.ki * dt * err * (n - self.dead) / n, -self.clip, self.clip)
        return Pose(tgt + self.I, self.h(c).R)


class KinOpt(Skill):
    """One-tick plan step: switches the side's container keep-out model (Kin.set_container_keep_outs, kin's
    opt-in) for every later IK of that arm; claims nothing."""
    name = "kin_opt"

    def __init__(self, containers, side):
        self.containers, self.side, self.claims = containers, side, ()

    def start(self, ctx):
        ctx.kin.set_container_keep_outs(self.containers, side=self.side)

    def step(self, ctx):
        return Status.DONE


def step_is(name, status):
    return lambda c: c.blackboard.get("steps", {}).get(name) == status


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        sc = ctx.scene
        bot, cap = sc.obj(BOT), sc.obj(CAP)
        hL, hR = ctx.hands["L"], ctx.hands["R"]
        m_each = 1000.0 * float(info["constants"].get("particles", {}).get("v_p", 2.8e-7))   # kg per particle (water)
        wrap = hR.shape("wrap", radius=bot.radius_at(GRASP_H), obj=bot, thumb="body")
        wrap_goal = lambda c: wrap.wrist_for(c.scene.obj(BOT), region=(GRASP_H, GRASP_AZ))   # noqa: E731
        wrap_app, thumb_open = wrap, DEV.get("thumb_open", R_THUMB_OPEN)
        if DEV.get("wide", True):
            # drink_water's C2 wide approach preshape (power.choose_wide_shape: the straight-in angle whose digits keep
            # the largest swept clearance); b1/b2: with the plain wrap the thumb's proximal phalanx swept 2.8 mm into the
            # bottle, hit it at 7.3 N at the reach's end and pushed the empty bottle 46 mm away (palm never seated)
            from hoigenbench.grasp.families.power import choose_wide_shape
            wrap_app, _ = choose_wide_shape(ctx, "R", wrap, wrap_goal, BOT, approach_degs=(15.0, 30.0, 40.0),
                                            approach_up=R_APPROACH_UP)
            thumb_open = 0.0
        tripod = hL.shape("tripod", radius=cap.radius_at(TRIPOD_H), h=TRIPOD_H, axis_tilt_deg=TRIPOD_AXIS_TILT)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        chest = 0.5 * (np.asarray(k.body_pose("LeftArm").p) + np.asarray(k.body_pose("RightArm").p))
        d = math.radians(PRESENT_DIR)
        present = Pose(np.array([chest[0] + PRESENT_DX, PRESENT_Y, sc.table_z + PRESENT_Z]),
                       _up_frame(PRESENT_TILT, toward=np.array([math.cos(d), math.sin(d), 0.0])))
        ctx.mark(skill="bb_plan", event="present", p=np.round(present.p, 3).tolist())
        lid_axis = lambda c: (c.scene.obj(CAP).base, c.scene.obj(CAP).axis)   # noqa: E731
        def lid_az(c):
            """The lid reach's thumb azimuth at the stroke window's start (a4: at the default azimuth the first stroke
            began at the window's edge and turned 5 deg); twist.stroke_start_az caches the window for TwistStrokes."""
            from hoigenbench.skills.twist import stroke_start_az
            return stroke_start_az(c, "L", CAP, tripod, mate=BOT, trunk=False)

        steps = [
            Step("R_reach", Reach("R", goal=wrap_goal,
                                  shape=wrap_app, size=2 * bot.radius_at(GRASP_H), obj=BOT, trunk=DEV.get("reach_trunk", True),
                                  thumb_open_deg=thumb_open,
                                  approach_up=DEV.get("approach_up", R_APPROACH_UP)), lane="R",
                 on_fail=Retry("R_reach", max=1)),
            Step("R_grasp", WrapGrasp("R", BOT, wrap_app, grip=0.5), lane="R", after="R_reach", overlap_s=0.15,
                 on_fail=Retry("R_reach", max=1)),
            Step("R_hold", Hold("R", BOT, wrap, mass_kg=bot.mass, **DEV.get("hold_kw", R_HOLD_KW)),
                 lane="R_hand", after="R_grasp", until=step_is("L_lid_release" if STAGE == "A" else "R_place", "done"),
                 guard_trunk=True),
            Step("R_lift", Lift("R", BOT, dz=0.06, T=0.8, lifted_frac=0.7, stiff_arm=1.1), lane="R", after="R_grasp"),
            Step("R_present", Present("R", BOT, goal=lambda c: present, hold_T=None, stiff_arm=BRACE, free_yaw=True), lane="R",
                 after="R_lift", overlap_s=0.4, until=step_is("L_lid_release", "done"), guard_trunk=True),
            Step("L_reach_lid", Reach("L", goal=lambda c: tripod.wrist_for(c.scene.obj(CAP), region=(TRIPOD_H, lid_az(c))),
                                      shape=tripod, size=2 * cap.radius_at(TRIPOD_H), obj=CAP, other_arm_clear=0.005,
                                      via=lambda c: np.asarray(c.scene.obj(CAP).base, float) + np.array(DEV.get("via", L_VIA)),
                                      stiff_arrive=1.0, tilt_fail_deg=80.0), lane="L",
                 when=E.all_of(step_is("R_present", "active"),
                               E.any_of(lambda c: bool(c.blackboard.get(f"presented_{BOT}")),
                                        lambda c: float(np.linalg.norm(c.scene.obj(BOT).base - present.p)) < 0.12),
                               E.held_for(E.stationary(BOT, v=0.03, w=0.3), 0.5)),
                 on_fail=Retry("L_reach_lid", max=2)),
            Step("L_pinch_lid", TripodPinch("L", CAP, tripod, **PINCH_KW), lane="L", after="L_reach_lid",
                 on_fail=Retry("L_reach_lid", max=2)),
            Step("L_unscrew", TwistStrokes("L", CAP, lid_axis, tripod, direction=+1, n_strokes=N_STROKES, mate=BOT,
                                           trunk=False, **TWIST_KW), lane="L", after="L_pinch_lid",
                 until=E.held_for(E.thread_free(), 1.5), on_fail=Retry("L_reach_lid", max=2)),
            Step("L_lid_off", PinchCarry("L", CAP, goal=lid_clear_live, T=0.6, **LID_GRIP), lane="L",
                 after="L_unscrew", on_fail=Retry("L_reach_lid", max=2)),
            Step("L_lid_place", PinchCarry("L", CAP, goal=lambda c: lid_spot_pose(c, LID_SPOT), T=1.2,
                                           lower_to_contact=True, **LID_GRIP, **LID_PLACE_KW), lane="L", after="L_lid_off",
                 on_fail=Skip()),
            Step("L_lid_settle", PinchHold("L", CAP, tripod, grip_mode="depth"), lane="L", after="L_lid_place",
                 until=E.held_for(E.stationary(CAP, v=0.004, w=0.05), 0.25), timeout_s=1.2, on_fail=Skip()),
            Step("L_lid_release", PinchRelease("L", CAP, tripod, **LID_RELEASE_KW), lane="L", after="L_lid_settle",
                 on_fail=Skip()),
        ]
        if STAGE == "A":
            steps.append(Step("L_home", Home("L"), lane="L", after="L_lid_release", overlap_s=0.2))
            return Plan(*steps)
        # ---- stage B: fill
        out = np.asarray(info["constants"]["objects"]["faucet"]["emitter"]["outlet"], float)
        up = _up_frame(0.0)
        prefill = Pose(np.array([out[0] + PRE_DX, out[1], FILL_Z]), up)
        fillp = Pose(np.array([out[0], out[1], FILL_Z]), up)
        lev_up = LL.Lever(ctx, "faucet", s=LEVER_S)
        lev_dn = LL.Lever(ctx, "faucet", s=LEVER_S, direction=-1)
        lp_up, reach_up = LL.planned_reach("L", lev_up, Q_ON, modes=("side", "pads", "point"))
        lp_dn, reach_dn = LL.planned_reach("L", lev_dn, Q_OFF, modes=("point", "pads", "side"), label="leverpush_down")
        n_in = lambda c: int(np.count_nonzero(PL.in_container_mask(c, BOT)))   # noqa: E731
        full = lambda c: n_in(c) >= N_STOP                                     # noqa: E731
        near = lambda pose, tol: (lambda c: float(np.linalg.norm(c.scene.obj(BOT).base - pose.p)) < tol)   # noqa: E731
        downp = Pose(np.array([WORK[0], WORK[1], sc.table_z + 0.02]), up)
        dn_go = E.any_of(E.all_of(step_is("R_fill", "active"), E.held_for(E.stationary(BOT, v=0.03, w=0.3), 0.5)),
                         step_is("L_fill", "done"))   # the push-down reach waits over the lever (bottle in the stream)
        lev_go = E.all_of(step_is("R_prefill", "active"), near(prefill, 0.03))   # the lever lift starts (bottle waiting)
        # the re-grasp at WORK (at GRASP_H / GRASP_AZ the fresh wrap closed on palm + thumb, middle / ring 0.3 N:
        # no grasp twice; the identical goal grasped only after a 40 mm seek)
        g2h, g2az = float(DEV.get("g2h", GRASP_H2)), float(DEV.get("g2az", GRASP_AZ))
        wrap2 = hR.shape("wrap", radius=bot.radius_at(g2h), obj=bot, thumb="body")
        wrap2_goal = lambda c: wrap2.wrist_for(c.scene.obj(BOT), region=(g2h, g2az))   # noqa: E731
        wrap2_app = wrap2
        if DEV.get("wide", True):
            from hoigenbench.grasp.families.power import choose_wide_shape
            wrap2_app, _ = choose_wide_shape(ctx, "R", wrap2, wrap2_goal, BOT, approach_degs=(15.0, 30.0, 40.0),
                                             approach_up=R_APPROACH_UP)
        steps += [
            # the open bottle set down on the counter and grasped afresh (c1-c3: after the 7 lid strokes the palm-less wrap
            # rolled the bottle in the hand whenever it was turned upright in the air, 2-5 cm / 5-25 deg, then lost it)
            Step("R_up", Present("R", BOT, goal=lambda c: downp, T=PRE_T, hold_T=None, stiff_arm=1.1, free_yaw=True), lane="R",
                 after="R_present", until=E.any_of(lambda c: bool(c.blackboard.get(f"presented_{BOT}")),
                                                    E.held_for(E.stationary(BOT, v=0.02, w=0.2), 0.6)), guard_trunk=True),
            Step("R_place", Place("R", BOT, spot_xy=WORK, T=0.8), lane="R", after="R_up"),
            Step("R_release", Release("R", BOT, wrap, back_off=0.04), lane="R", after="R_place"),
            Step("R_reach2", Reach("R", goal=wrap2_goal, shape=wrap2_app, size=2 * bot.radius_at(g2h), obj=BOT,
                                   trunk=DEV.get("reach_trunk", True), thumb_open_deg=thumb_open,
                                   approach_up=DEV.get("approach_up", R_APPROACH_UP)), lane="R", after="R_release",
                 overlap_s=0.1, on_fail=Retry("R_reach2", max=1)),
            Step("R_grasp2", WrapGrasp("R", BOT, wrap2_app, grip=0.5), lane="R", after="R_reach2", overlap_s=0.15,
                 on_fail=Retry("R_reach2", max=1)),
            Step("R_hold2", FillHold("R", BOT, wrap2, mass_kg=bot.mass, m_each=m_each, after_a=R_HOLD_B, after_c=R_HOLD_C,
                                     **DEV.get("hold_kw", R_HOLD_KW)),
                 lane="R_hand", after="R_grasp2", until=(step_is("R_cplace", "done") if REGRASP3 else (step_is("R_lower", "done") if STAGE == "D" else None)),
                 guard_trunk=True),
            Step("R_lift2", Lift("R", BOT, dz=0.06, T=0.8, lifted_frac=0.7, stiff_arm=1.1), lane="R", after="R_grasp2"),
            Step("R_prefill", Present("R", BOT, goal=HeadingGoal(prefill.p, W_FILL), T=PRE_T, hold_T=None, stiff_arm=BRACE,
                                      free_yaw=False), lane="R",
                 after="R_lift2", overlap_s=0.3, until=step_is("L_lift", "done"), guard_trunk=True),
            # the left hand stays where the lid release left it (over the lid, arm held) while the right re-grasps (c5: left
            # idle at the executor's rest stiffness for 14 s, its thumb hung on the counter's front edge 6.2 s at 38 N: C3 0;
            # resting on the lap instead, the lever reach from the lap ended IK-short 88 mm)
            Step("L_rest", PT.HoldArm("L", until=lambda c: lev_go(c), timeout_s=None), lane="L", after="L_lid_release"),
            Step("L_reach", reach_up, lane="L", after="L_rest", overlap_s=0.0),
            Step("L_lift", LL.LeverPush("L", lev_up, lp_up, Q_ON, LEV_PARTS, hold_s=0.1, drop=0.03, back=DEV0.get("l_back", L_BACK),
                                        back_dir=tuple(DEV0.get("l_back_dir", (-1.0, -0.3, 0.0))), release_T=0.5), lane="L",
                 after="L_reach"),
            # the bottle's own heading kept (c4: free_yaw re-chose psi -180 for this 7 cm move, the bottle turned on its
            # axis, the arm ended IK-short 101 mm and the bottle stayed 22 mm off the stream: X3 0, lever left on)
            Step("R_fill", Present("R", BOT, goal=MouthServo(out, FILL_Z, float(info["constants"]["objects"][BOT]["mouth_z"])),
                                   hold_T=None, stiff_arm=BRACE, free_yaw=False), lane="R",
                 after="R_prefill", until=E.all_of(step_is("L_down", "done"), E.held_for(E.stationary(BOT, v=0.03, w=0.3), 0.3)),
                 guard_trunk=True),
            Step("L_fill", PT.Wait(FILL_S, until=full), lane="timer", after="L_lift"),
            # the left arm held between the lift and the push-down reach (idle at the executor's rest stiffness
            # it sagged onto the filling bottle 4 s after the lift and knocked it out of the right hand)
            Step("L_lhold", PT.HoldArm("L", until=lambda c: dn_go(c), timeout_s=None), lane="L", after="L_lift"),
            Step("L_dn_reach", reach_dn, lane="L", after="L_lhold"),
            Step("L_hover", PT.HoldArm("L", until=step_is("L_fill", "done"), timeout_s=40.0), lane="L", after="L_dn_reach"),
            Step("L_down", LL.LeverPush("L", lev_dn, lp_dn, Q_OFF, LEV_PARTS, hold_s=0.2, drop=0.03, F_set=8.0, F_max=14.0,
                                        lead_max=0.15, press_in=0.006, settle_T=0.4), lane="L", after="L_hover"),
        ]
        if STAGE == "B":
            steps.append(Step("L_home", Home("L", T=2.4, fresh_start=True, nom_blend=True), lane="L", after="L_down",
                              overlap_s=0.2))
            return Plan(*steps)
        # ---- stage C: lid on
        h2 = float(DEV0.get("lid2_h", TRIPOD_H))   # m: pad height on the lid lying on the counter (dev)
        t2 = DEV0.get("lid2_tilt", LID2_TILT)
        tripod0 = hL.shape("tripod", radius=cap.radius_at(h2), h=h2, **({} if t2 is None else {"axis_tilt_deg": float(t2)}))
        dc = math.radians(SC_DIR)
        screwp = Pose(np.array(SC_P, float), _up_frame(SC_TILT, toward=np.array([math.cos(dc), math.sin(dc), 0.0])))

        def lid_up_goal(c):
            lb = np.asarray(c.scene.obj(CAP).base, float)
            top = float(np.asarray(c.scene.obj(BOT).top, float)[2])
            return Pose(np.array([lb[0], lb[1], max(lb[2] + 0.06, top + 0.03)]), np.eye(3))   # drink_water lid_up

        # the full bottle grasped afresh where it stands (after the place the fingertip wrap that carried it was
        # 'lost' 0.7 s into HoldOnSupport, its fingers slid off as the arm pressed the bottle onto the counter)
        g3h = float(DEV.get("g3h", GRASP_H2))
        wrap3 = hR.shape("wrap", radius=bot.radius_at(g3h), obj=bot, thumb="body")
        g3az = DEV.get("g3az", None)   # deg, the palm contact azimuth; None = facing the shoulder (the shape default: grasped,
                                       # palm 3.8 N; -30 knocked the full bottle over, -60: reach failed)
        wrap3_goal = lambda c: wrap3.wrist_for(c.scene.obj(BOT), region=(g3h, None if g3az is None else float(g3az)))   # noqa: E731
        wrap3_app = wrap3
        if DEV.get("wide", True):
            from hoigenbench.grasp.families.power import choose_wide_shape
            wrap3_app, _ = choose_wide_shape(ctx, "R", wrap3, wrap3_goal, BOT, approach_degs=(15.0, 30.0, 40.0),
                                             approach_up=R_APPROACH_UP)
        at_screw = E.all_of(step_is("R_chold", "active"), E.held_for(E.stationary(BOT, v=0.01, w=0.1), 0.3))
        steps += [
            # the left arm held over the lever until the full bottle stands at C_SPOT (an earlier order re-pinched the lid while
            # the right arm carried the bottle: the tripod closed at 26-43 N on the lid ('disturbed') and the full bottle
            # slid out of the fingertip wrap 0.6 s into the 1.6 s place, 2.6 cm down the hand, palm never on it)
            Step("L_cwait", PT.HoldArm("L", until=lambda c: at_screw(c), timeout_s=None), lane="L", after="L_down"),
            # the full bottle set down at C_SPOT and held there (HoldOnSupport) while the left hand screws the lid on
            Step("R_cplace", Place("R", BOT, spot_xy=C_SPOT, T=CPL_T, down_T=CPL_DOWN_T, stiff_arm=CPL_STIFF), lane="R",
                 after="R_fill"),
            *((Step("R_open3", Release("R", BOT, wrap2, back_off=0.03), lane="R", after="R_cplace"),
               Step("R_reach3", Reach("R", goal=wrap3_goal, shape=wrap3_app, size=2 * bot.radius_at(g3h), obj=BOT,
                                      trunk=DEV.get("reach_trunk", True), thumb_open_deg=thumb_open,
                                      approach_up=DEV.get("approach_up", R_APPROACH_UP)), lane="R", after="R_open3",
                    overlap_s=0.1, on_fail=Retry("R_reach3", max=1)),
               Step("R_grasp3", WrapGrasp("R", BOT, wrap3_app, grip=0.5), lane="R", after="R_reach3", overlap_s=0.15,
                    on_fail=Retry("R_reach3", max=1)),
               Step("R_hold3", FillHold("R", BOT, wrap3, mass_kg=bot.mass, m_each=m_each, after_c=DEV0.get("hold_d", R_HOLD_D),
                                        after_c_step="L_lid2_release", **DEV.get("hold_kw", R_HOLD_KW)),
                    lane="R_hand", after="R_grasp3", until=((lambda c: c.blackboard.get("steps", {}).get("R_lower") in ("done", "skipped")) if STAGE == "D" else None),
                    guard_trunk=True)) if REGRASP3 else ()),
            Step("R_chold", HoldOnSupport("R", BOT, stiff_arm=BRACE), lane="R", after="R_grasp3" if REGRASP3 else "R_cplace",
                 until=step_is("L_lid2_release", "done")),
            Step("L_reach_lid2", Reach("L", goal=lambda c: tripod0.wrist_for(c.scene.obj(CAP), region=(h2, None)),
                                       shape=tripod0, size=2 * cap.radius_at(h2), obj=CAP, other_arm_clear=0.005,
                                       stiff_arrive=1.0, upper_margin=0.01,
                                       approach_v_max=float(DEV0.get("lid2_v", 0.15))), lane="L",
                 after="L_cwait", on_fail=Retry("L_reach_lid2", max=2)),
            Step("L_pinch_lid2", TripodPinch("L", CAP, tripod0, **LID2_PINCH_KW), lane="L", after="L_reach_lid2",
                 on_fail=Retry("L_reach_lid2", max=2)),
            Step("L_lid_up", PinchCarry("L", CAP, goal=lid_up_goal, T=1.2, **LID2_CARRY), lane="L", after="L_pinch_lid2",
                 on_fail=Retry("L_reach_lid2", max=2)),
            Step("L_lid_carry", PinchCarry("L", CAP, goal=lambda c: seat_approach_pose(c, "L", CAP, BOT, tripod0, direction=-1,
                                                                                       **SEAT_GOAL_KW),
                                           **{**LID2_CARRY, **SEATCARRY}), lane="L", after="L_lid_up", when=at_screw,
                 on_fail=Retry("L_reach_lid2", max=2)),
            Step("L_seat", ThreadSeat("L", CAP, BOT, lid_axis, tripod0, **SEAT_KW), lane="L", after="L_lid_carry",
                 on_fail=Retry("L_reach_lid2", max=2)),
            Step("L_screw", TwistStrokes("L", CAP, lid_axis, tripod0, direction=-1, mate=BOT, trunk=False, **SCREW_KW),
                 lane="L", after="L_seat", until=E.held_for(E.cap_seated(), 0.3)),
            Step("L_lid2_release", PinchRelease("L", CAP, tripod0, soft=True, unpress=True, ik_kw={"restarts": False},
                                                back_off=0.09), lane="L", after="L_screw"),
        ]
        steps.append(Step("L_home", Home("L", T=2.4, fresh_start=True, nom_blend=True), lane="L",
                          after="L_lid2_release", overlap_s=0.2))
        if DEV0.get("lid2_cen", True):
            from hoigenbench.agents.adl.plans.bottle_pour_v4 import _JointCost
            for s_ in steps:
                if s_.name in ("L_reach_lid2", "L_pinch_lid2"):
                    s_.skill = _JointCost(s_.skill, {"solve_defaults": dict(_CEN)})
        if STAGE == "C":
            return Plan(*steps)
        # ---- stage D: into the pocket
        pk = info["constants"]["objects"]["backpack"]["pocket"]

        def pocket_pose(dz):
            def g(c):
                o = c.scene.obj("backpack")
                f = np.asarray(o.base, float) + np.asarray(o.R, float) @ np.asarray(pk["centre_local"], float)
                P = Pose(np.array([f[0], f[1], f[2] + (pk["rim_z_local"] - pk["floor_z_local"]) + dz]), up)
                if not c.blackboard.get(f"bb_pocket_{dz}"):
                    c.blackboard[f"bb_pocket_{dz}"] = True
                    c.mark(skill="bb_plan", event="pocket_goal", dz=dz, p=np.round(P.p, 4).tolist(),
                           bottle=np.round(np.asarray(c.scene.obj(BOT).pos, float), 4).tolist())
                return P
            return g
        over, lower = pocket_pose(RIM_UP), pocket_pose(-float(DEV0.get("in_depth", IN_DEPTH)))
        w_d = DEV0.get("w_d", W_D)
        free_d = w_d is None
        if not free_d:
            # the bottle turned about its own axis on the way so the right wrist ends at world azimuth W_D round it; the
            # lowering keeps that heading
            hg = HeadingGoal(lambda c: over(c).p, float(w_d))
            if DEV0.get("servo_d", True):
                over_g = BaseServo(lambda c: over(c).p, hg)
                lower_g = BaseServo(lambda c: lower(c).p, hg, prev=over_g)
            else:
                over_g = hg
                lower_g = lambda c: Pose(lower(c).p, hg.R if hg.R is not None else lower(c).R)   # noqa: E731
        else:
            over_g, lower_g = over, lower
        steps += [
            # the backpack as its own collision geoms for the right arm's keep-outs from here on (kin's opt-in;
            # probe: as the default capsule of its widest radius, 0.17 m round its axis, every wrap on the bottle over
            # the pocket was 62-104 mm short, trunk or not; as geoms 0-1 mm with the trunk, wrist in front of the bottle)
            Step("R_kopt", KinOpt(containers=("backpack",), side="R"), lane="R_opt", after="R_chold"),
            Step("R_lift3", Lift("R", BOT, dz=0.05, T=0.8, lifted_frac=0.7, stiff_arm=1.1), lane="R", after="R_kopt"),
            Step("R_over", Present("R", BOT, goal=over_g, T=float(DEV0.get("d_t", D_T)), hold_T=None, stiff_arm=1.1, free_yaw=free_d, trunk=True,
                                   tol_m=float(DEV0.get("over_tol", OVER_TOL)), tol_deg=3.0), lane="R",
                 after="R_lift3", overlap_s=0.3, until=E.any_of(E.all_of(lambda c: bool(np.linalg.norm(np.asarray(c.scene.obj(BOT).base, float)[:2] - over(c).p[:2])
                                                                                     <= float(DEV0.get("over_tol", OVER_TOL))),
                                                                E.held_for(E.stationary(BOT, v=0.01, w=0.1), 0.3)),
                                                         E.held_for(E.stationary(BOT, v=0.01, w=0.1), 2.0)), guard_trunk=True),
            Step("R_lower", Carry("R", BOT, goal=lower_g, T=float(DEV0.get("low_t", LOW_T)), hold_T=0.2, stiff_arm=1.1, tol_m=0.010,
                                  trunk=bool(DEV0.get("low_trunk", True))), lane="R",
                 after="R_over", guard_trunk=True, on_fail=Skip()),
            Step("R_let_go", Release("R", BOT, wrap3 if REGRASP3 else wrap2, back_off=0.06, T=float(DEV0.get("rel_t", REL_T)),
                                     thumb_away_deg=float(DEV0.get("rel_thumb", REL_THUMB))), lane="R", after="R_lower"),
            Step("R_home", Home("R", T=2.4, fresh_start=True, nom_blend=True), lane="R", after="R_let_go", overlap_s=0.2),
        ]
        return Plan(*steps)
