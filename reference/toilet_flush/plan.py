"""Reference plan for toilet_flush (ADL-045), 2026-11-21; body v4 re-tune (2026-11-21).

A scripted policy on the public skill library; it reads only `info` / `obs` and the policy's private kinematic copy
(ctx.kin): no simulator state, no glue. The standing body, its balance controller and the toilet's soft-close dampers
do the rest.

    python reference/run_ref.py toilet_flush reference/toilet_flush/plan.py <out>

Approach (the left hand does everything; feasibility.md: from this stance only the left hand reaches the parts):
1. Lid (and seat with it, rubric CHOICE 1): the handle family's lid-edge grip (handle 2.7: the index behind the
   raised lid's top edge, the thumb on its front face), actuated from its 102 deg stop to LID_ACT_DEG (just past
   vertical) and released; the lid's soft-close damper lowers lid and seat together. The standing recipe: the reach's
   trunk inside standing.TRUNK_BOX_LEFT_REACH, tilt 0, no via (16/17 lowered and released, stance lost 1/17).
2. Lever: straight from the released lid, a joint-space reach WITH the trunk (button.JointReach trunk=True) to the
   pointing hand's pose LEVER_GAP above the lever arm's top face at LEVER_R from the hub; the arm waits there (HoldArm)
   while the soft-close damper lowers the lid; then press_turn.JointPress straight down (force-limited, the arm plus
   the trunk's flexion joints, extra_joints=TRUNK_FLEX) until the lever is at LEVER_DONE_DEG, a short hold and a
   retract; the lever's spring returns it. The press waits until the lid is down (the rubric counts the lever only
   after the lid, "then press").
   Body v4: the v3 route (library standing Home, wait, arm-only reach) failed on v4: the standing Home ended with
   the index ON the lever (pressed to 43 deg while the lid fell), the arm-only IK then missed by 95 mm, and
   with a trunk reach the arm-only press ran the elbow into full extension 9 mm above the lever. A person bends
   forward a little to press a low lever, and goes there straight from the lid (all E1-E6, 94.82).
3. Home (from the lever): press_turn.JointHome (arm, hand and trunk back to the recorded start posture on one minimum-jerk joint path;
   the library's standing Home ran the hand into the hip at 57-67 N), then REST_S held still.
The right hand is never commanded (it hangs).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import press_turn as PT  # noqa: E402

from hoigenbench.grasp import api, select  # noqa: E402
from hoigenbench.grasp.protocol import SetFlag  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import button as B  # noqa: E402
from hoigenbench.skills import standing  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

SIDE = "L"
TOILET = "toilet"
LID = "toilet_lid"
LID_ACT_DEG = 85.0        # act 5 deg past vertical, then release (earlier versions used 88; at 88 the seat, pushed only to
                          # 88.7 deg by the lid, fell away from it on its own: the rubric's E1 (CHOICE 1) needs the lid
                          # pressing on the seat, with a hand on the lid, after the seat left its stop by 5 deg)
LID_DOWN_RAD = 0.03       # the press waits until the lid is this close to resting (rubric E2: <= 3 deg for 0.2 s)
LEVER_R = 0.050           # m from the hub along the 70 mm handle: the press point (chosen: on the handle, 20 mm in from
                          # its end, so the fingertip stays on it as the lever turns)
LEVER_GAP = 0.03          # m: the reach ends with the index tip this far above the lever's top face
LEVER_DONE_DEG = 36.0     # the press ends at this angle (rubric E3 needs >= 30 deg of the 45 deg stroke)
# the pointing hand's (yaw, tilt, roll) for the lever, tried in order (first clean IK wins; JointReach selfcol ranks
# poses with the arm near the body after clean ones): the lever is at the front of the left hip, 0.15 m below it, so
# the forearm slopes forward-down and the finger continues it (tilt -35 to -55: leaning away from the body), palm down
# (roll 180) first, then thumb up (roll 90 / 270). Chosen after a dev run (tilt -25 roll 270: the upper arm pressed the chest)
LEVER_YTR = ((0.0, -45.0, 180.0), (0.0, -35.0, 180.0), (0.0, -55.0, 180.0), (0.0, -45.0, 90.0), (0.0, -45.0, 270.0),
             (0.0, -30.0, 90.0), (0.0, -30.0, 270.0))
VIA_FRAC, VIA_FRAC_X, VIA_UP = 0.4, 0.1, 0.03   # chosen: the lid reach's via (lid_via): rise first, beside the
                                # raised seat (its top edge ~0.86 m), then over to the lid
HOME_T = 1.8              # s: each joint-space return to the hanging posture (press_turn.JointHome; a person lowers the
                          # arm in ~1-2 s)
HOME_VIA = (-0.06, -0.03, 0.06)   # m: the final home's wrist first leaves the lever left, back and up (a straight joint
                          # path from the press dropped the hand through the lever and onto the tank)
REST_S = 1.5              # s: the arm held still at home at the end (rubric E6 needs both wrists home AND still)
F_SET, F_MAX = 9.0, 13.0  # N: the press force goal / back-off level (rig: 1.1 N at the tip to start, 6.8 N at full
                          # stroke, i.e. ~9.5 N at 50 mm; rubric C3 full credit <= 15 N net)


def lever_point(ctx) -> np.ndarray:
    """The press point on the lever arm's top face at rest (a9_toilet: the arm box is 12 mm tall, centred on the hub)."""
    h = PT.hinge_const(ctx, TOILET, "lever")
    tip = np.asarray(h["tip_local"], float)              # [len, -0.016, 0] in the lever frame (toilet yaw 0 here)
    return PT.hinge_point(ctx, TOILET, "lever", (LEVER_R, tip[1], 0.006), 0.0)


def lid_via(ctx, rk) -> np.ndarray:
    """A via point for the family's lid reach: VIA_FRAC of the way (VIA_FRAC_X sideways) from the hanging wrist to
    the reach's approach start (`far`, Reach.start's own formula), VIA_UP above the higher of the two: the hanging hand
    starts beside the raised seat's edge (a straight via swept the fingers into the seat, 26 N, stance lost). Without it Reach.start's seated "over and in" branch (the hand
    starts below the scene's table_z) sent the wrist 0.45 m BEHIND the body to a table edge this scene does not have
    (2.6 m/s wrist peak, first-reach path ratio 5.2)."""
    from hoigenbench.skills.reach import approach_dir
    ctx.kin.sync(ctx.obs["mj_qpos"])
    p0 = np.asarray(ctx.kin.wrist(SIDE).p, float)
    G = rk.G
    far = G.p - (rk.standoff + rk.lead) * approach_dir(rk.shape, G.R) + np.array([0.0, 0.0, rk.approach_up])
    v = p0 + VIA_FRAC * (far - p0)
    v[0] = p0[0] + VIA_FRAC_X * (far[0] - p0[0])        # stay right of the raised seat's edge while rising
    v[2] = max(far[2], p0[2]) + VIA_UP
    return v


class Policy(PlanPolicy):
    def build(self, info, ctx):
        obj = api.catalog_object("toilet_seat_lid")
        _, gs = select.grasp_steps(obj, LID, SIDE, ctx, intent="actuate", family="handle")
        gs = standing.adapt(gs, ctx, reach_kw={"tilt": 0, "via": None, "trunk_box": standing.TRUNK_BOX_LEFT_REACH})
        for st in gs.steps:                               # the family's reach: a direct via (see lid_via)
            if st.name == f"{SIDE}_reach":
                st.skill.via = lambda c, rk=st.skill: lid_via(c, rk)
        act = list(gs.actuate("L_lower", math.radians(LID_ACT_DEG), after=gs.grasped(SIDE)))
        last_act = [s.name for s in act if s.lane == SIDE][-1]
        rel = list(gs.release("lid_flag"))
        last_rel = [s.name for s in rel if s.lane == SIDE][-1]
        pt = lever_point(ctx)
        toward_body = np.array([0.0, -1.0, 0.0])         # the person faces +y (the wall)
        frame = B.finger_frame(ctx, SIDE)
        goals = lambda c: PT.down_press_poses(c, SIDE, pt, toward_body, gap=LEVER_GAP, frame=frame, ytr=LEVER_YTR)
        lid_down = PT.q_extra(f"{LID}_q", hi=LID_DOWN_RAD)
        done = PT.q_extra(f"{TOILET}_lever_q", lo=math.radians(LEVER_DONE_DEG))
        q_home = PT.posture_now(ctx, SIDE, trunk=True)    # the hanging arm and the upright trunk at the start
        home = PT.JointHome(SIDE, q_home, T=HOME_T, via_dp=HOME_VIA)
        steps = list(gs.steps) + act + [Step("lid_flag", SetFlag(api.release_key(LID)), lane="flag", after=last_act)] + rel
        steps += [
            # straight from the lid (v4): the hand leaves the falling lid sideways (the lid takes ~4 s to land)
            Step("lever_reach", B.JointReach(SIDE, goals, hand_q=B.point_q(SIDE), trunk=True, selfcol=0.005,
                                             servo=True), lane=SIDE, after=last_rel),
            Step("lever_wait", PT.HoldArm(SIDE, until=lid_down), lane=SIDE, after="lever_reach"),
            Step("lever_press", PT.JointPress(SIDE, pt, (0.0, 0.0, 1.0), (f"{TOILET}_lever",), done, F_set=F_SET,
                                              F_max=F_MAX, seek_max=0.08, extra_joints=PT.TRUNK_FLEX), lane=SIDE,
                 after="lever_wait", when=lid_down),
            Step("home", home, lane=SIDE, after="lever_press", overlap_s=0.2),
            Step("rest", PT.HoldArm(SIDE, T=REST_S), lane=SIDE, after="home"),
        ]
        return standing.adapt_plan(Plan(*steps), ctx)


def _dump_log(policy, obs, a):
    """Diagnostics only (never changes an action): the executor log to $HGB_ADL_LOG_DIR on finish and once a second."""
    import json
    import os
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
