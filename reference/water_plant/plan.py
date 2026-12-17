"""Reference plan for water_plant (ADL-028, seated) (2026-11-21).

A scripted policy on the public skill library (Reach, Hold, Lift, Carry, Place, Release, TrunkTo, Home) plus the shared
pour helpers reference/_lib/pour.py (bar_hook_shape, HookGrasp, NomCarry, TiltPour). It reads only
`info` / `obs` and the policy's private kinematic copy (ctx.kin): no simulator state, no glue, no assist.

    python reference/run_ref.py water_plant reference/water_plant/plan.py <out>

1. The right hand reaches over the watering can's top handle (one blended movement from the lap: up behind the table
   edge only until the fingertips clear the top, then on) and closes on the bar from above: palm on the bar, grasping's
   medium-wrap fingers (Feix 3) over its far side and under it, the thumb on the bar's near side toward the spout end,
   opposing the fingers (PL.THUMB_SIDE; the hand opens with the thumb spread wide, PL.THUMB_SPREAD; hand v3 power
   window). Thumb fix (2026-11-21): the earlier steering thumb along the bar top (cmc_abd -23) drove the thumb's proximal
   phalanx into the index metacarpal (a 60 N hand self-contact through the hold); no thumb in the palm plane
   clears it on this rig. With the side thumb on the can the grip sums ~28 N (6x the load, C2 0 of 6; the earlier thumb
   pressed the palm, not the can: 14 N); lowering the thumb's share (Hold thumb_alpha 0.2-0.5) lost the can's tilt-back
   (dev runs: E7-E9 missed), so the grip stays.
2. Lift 6 cm, carry the can upright (trunk free, the per-tick IK pulled toward a plan-time posture of the pre-pour pose,
   the object integral on the vertical only: the can swings on the bar otherwise) until the spout's end is over the
   pot's near / can-side quarter, 3.5 cm higher than the pour height.
3. TiltPour about the spout's end: to 40 deg (measured in the pour plane; the commanded tilt rises until the measured
   one gets there: the can hangs ~11 deg less tilted than the hand), the spout's end lowered to 2 cm over the rim and
   servoed there on the measured pose; hold until the water on the soil plus the water still falling reaches N_STOP;
   tilt back upright about the spout's end (the servo's correction unwound), raised 4 cm.
4. Carry back over its spot 10 cm up (the trunk comes upright meanwhile), Place, Release (open, then up / back), Home.
The left hand is never commanded (it stays on the lap). Constants below, each with its reason (dev runs
and plan-time probes).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import pour as PL  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402   (writes plan_log.json to $HGB_ADL_LOG_DIR)
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.grasp import Hold, Release  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home, Reach, TrunkTo  # noqa: E402
from hoigenbench.skills.transport import Carry, Lift, Place  # noqa: E402

SIDE, CAN, POT = "R", "can", "pot"
AZS = range(-150, -20, 10)   # deg: palm-contact azimuths scanned round the bar (grasping's convention); the plan takes
                             # the one whose palm normal points most nearly down (the grasp "from above" of the text)
LIFT_DZ = 0.06               # m: straight up off the table before the carry (E3 needs base >= table + 3 cm)
PRE_TILT = 0.0               # deg: tilt reached during the carry (flow starts between 35 and 45 deg: feasibility rig;
                             # a 20 deg pre-pour pose needs 7-12 deg of trunk lean, 10 deg ~4-5: plan-time probe)
POUR_TILT = 40.0             # deg: the pour tilt (rig: 41 mL/s, 99.9 % in the basin; 55 deg splashed 8 %)
OUT_SIDE = 0.035             # m: the spout's end this far from the pot's axis back toward the can (along -spout) ...
OUT_NEAR = 0.03              # m: ... and this far toward the person (world -y): 45 mm from the 14 mm stem, inside the
                             # 73 mm rim radius (M3); the near side needs no trunk lean at the pour (plan-time probe: wrist
                             # 4 cm nearer; the far-side pour pose had the upper arm against the chest keep-out in a dev run)
OUT_UP = 0.02                # m: the spout's end above the rim while pouring (spout bottom ~23 mm over the rim at 45 deg)
PRE_UP = 0.035               # m: the spout's end comes in this much higher and is lowered during the tilt-in (at 10 deg
                             # the spout falls 20 deg toward the can: its bottom over the rim needs >= 28 mm)
TILT_RATE = 20.0             # deg/s: the tilt-in (30 deg/s with the arm at its limits lost the can)
N_STOP = 430                 # particles (x 0.28 mL = 120 mL) on the soil + still falling: tilt back (X3 full >= 100 mL;
                             # the tilt-back lets ~10-20 mL more out)
TRUNK = True                 # the pour poses need a little trunk lean (plan-time IK probe:
                             # arm-only 20-50 mm short with the library keep-outs, 0.3-0.7 mm with the trunk)
HOLD_KW = dict(digit_floor_N=3.0, pull_in={"mcp": -0.1, "curl": 0.4}, ratio=1.6)   # every wrapping finger aims >= 3 N, the
                             # curl pulls the bar up into the palm: with the regulator alone the bar hung on the index
                             # and thumb (7-8 N), ring / little 1-2 N, palm 0, and the can turned 12-18 deg in the hand
                             # about the pour axis during the tilt-in (the little-finger side carries the tilt torque)
TRUNK_UP_T = 2.5             # s: the trunk comes back upright while the can is carried back (slowly: the left hand rests
                             # on the lap; a trunk return inside Home, ~1 s, swung it into the table); keeping the lean,
                             # the arm's rest posture put the right hand 21 mm into the hips
VIA_UP = 0.06                # m: the reach's via height above the table (the lap hand's fingertips behind the edge)
BACK_UP = 0.10               # m: the can comes back over its spot this high (the spout's end 0.20 m above the table, its
                             # low end clear of the pot's near rim on the way; at 4 cm the spout caught
                             # the rim), then Place lowers it straight down
MASS = 0.45                  # kg: can 0.20 + 900 x 0.28 g of water (constants)


def can_up(ctx):
    p, R = PL.obj_frame(ctx, CAN)
    return p, PL.level_yaw(R)


def spout_dir(ctx):
    """Horizontal unit direction of the spout (the can's front axis, constants front_axis)."""
    c = ctx.info["constants"]["objects"][CAN]
    _, R = PL.obj_frame(ctx, CAN)
    u = R @ np.asarray(c.get("front_axis", (1.0, 0.0, 0.0)), float)
    u[2] = 0.0
    return u / np.linalg.norm(u)


def tilt_axis(ctx):
    """k = z x u: a right-hand turn about k lowers the spout."""
    return np.cross([0.0, 0.0, 1.0], spout_dir(ctx))


def outlet_local(ctx):
    return np.asarray(ctx.info["constants"]["objects"][CAN]["spout"]["outlet"], float)


def pour_point(ctx, up=0.0):
    """The spout end's goal: OUT_SIDE back from the pot's axis toward the can, OUT_UP (+ up) above the rim."""
    pc = ctx.info["constants"]["objects"][POT]
    pp, _ = PL.obj_frame(ctx, POT)
    return pp + np.array([0.0, -OUT_NEAR, float(pc["rim_z"]) + OUT_UP + up]) - OUT_SIDE * spout_dir(ctx)


def pre_pour_goal(ctx):
    _, R0 = can_up(ctx)
    R = PL.rot_about(tilt_axis(ctx), math.radians(PRE_TILT)) @ R0
    return Pose(pour_point(ctx, PRE_UP) - R @ outlet_local(ctx), R)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.sync(ctx.obs["mj_qpos"])
        h = info["constants"]["objects"][CAN]["handle"]
        hs = PL.bar_hook_shape(ctx, SIDE, radius=float(h["radius"]), thumb_closed=PL.THUMB_SIDE,
                               thumb_squeezed=PL.THUMB_SIDE_SQ, thumb_open=PL.THUMB_SPREAD)
        p_start, R_start = can_up(ctx)
        spot = (float(p_start[0]), float(p_start[1]))
        table_z = float(p_start[2])
        H_MID = 0.5 * float(h["length"])

        def grasp_pose(c):
            v = PL.bar_view(c, CAN, h)
            best = None
            for az in AZS:
                P = hs.wrist_for(v, region=(H_MID, az))
                down = -float((P.R @ np.array([0.0, 0.0, -1.0]))[2])
                if best is None or -down < best[0]:
                    best = (-down, P)
            return best[1]

        w0 = np.asarray(ctx.kin.wrist(SIDE).p, float)
        g0 = grasp_pose(ctx).p

        def reach_via(c):
            """Up behind the table edge only until the hand clears the table top by VIA_UP, then on toward the
            handle in one blended movement (the library default rises to the approach height first: path / straight
            line 1.88, M6 full at <= 1.6)."""
            return np.array([w0[0] + 0.3 * (g0[0] - w0[0]), w0[1], table_z + VIA_UP])

        def back_goal(c):
            return Pose(np.array([spot[0], spot[1], table_z + BACK_UP]), R_start)

        def stop(c):
            a, b = PL.landed_or_falling(c, CAN, POT)
            return a + b >= N_STOP

        placed = lambda c: c.blackboard.get("steps", {}).get("R_place") == "done"   # noqa: E731
        hold_over = lambda c: c.blackboard.get("steps", {}).get("R_hold") == "done"  # noqa: E731
        return Plan(
            Step("R_reach", Reach(SIDE, goal=grasp_pose, shape=hs, size=2 * float(h["radius"]), obj=CAN,
                                  upper_margin=0.01, via=reach_via, lift=0.0), lane=SIDE),
            Step("R_grasp", PL.HookGrasp(SIDE, CAN, hs), lane=SIDE, after="R_reach", overlap_s=0.15),
            Step("R_hold", Hold(SIDE, CAN, hs, mass_kg=MASS, lose_s=1e6, **HOLD_KW), lane=f"{SIDE}_hand", after="R_grasp",
                 until=placed),
            Step("R_lift", Lift(SIDE, CAN, dz=LIFT_DZ, T=0.7, trunk=TRUNK), lane=SIDE, after="R_grasp"),
            Step("R_carry", PL.NomCarry(SIDE, CAN, goal=pre_pour_goal, T=1.8, trunk=TRUNK, hand_q=hs.at(1.0),
                                                 calm=True, cmd_slew=0.25, cmd_slew_deg=60.0), lane=SIDE, after="R_lift", overlap_s=0.3),
            Step("R_pour", PL.TiltPour(SIDE, CAN, outlet_local(ctx), tilt_axis, POUR_TILT, stop, lower_m=PRE_UP,
                                       raise_m=0.04, trunk=TRUNK, rate_deg_s=TILT_RATE,
                                       hand_q=hs.at(1.0)), lane=SIDE, after="R_carry", overlap_s=0.3),
            Step("R_back", Carry(SIDE, CAN, goal=back_goal, T=1.4), lane=SIDE, after="R_pour", overlap_s=0.2),
            Step("trunk_up", TrunkTo(joints=("_flex", "_rot", "_lat"), T=TRUNK_UP_T), lane="trunk", after="R_pour"),
            Step("R_place", Place(SIDE, CAN, spot_xy=spot), lane=SIDE, after="R_back", overlap_s=0.3),
            Step("R_release", Release(SIDE, CAN, hs, back_off=0.03, up=0.06), lane=SIDE, after="R_place",
                 when=hold_over),
            Step("R_home", Home(SIDE, T=2.4, lift_out=False), lane=SIDE, after="R_release", overlap_s=0.2),
        )
