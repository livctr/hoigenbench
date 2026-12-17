"""Reference plan for push_in_chair (ADL-046, standing), v2, built on v1
(2026-11-16). v2 keeps v1's reach and grip and closes the push on the MEASURED chair; what changed and why (found on the
official start and s1-s8, and on fresh starts n15, m2, m10, which are dev starts since):
  - the steering offset along the rail is measured from where the palm IS on the rail (the anchor follows the palm's
    slide while pushing): v1 measured it from the planned grip, so after the palm slid 7 cm toward the centre its
    '+4 cm' correction pushed the chair the wrong way (s5);
  - the hand's goal follows the measured chair sideways (v1's reference kept the start x: after a 7 cm kick the 6.6 cm
    lateral error was released at the let-go, s6), but along the push it never chases a chair that ran ahead;
  - the settle holds the hand's goal along the push (v1 kept pressing the sliding chair 3-5 cm past 'done', s8, h2);
  - the push ends on a stall past 3.5 cm (v1 pushed 3.5 s at a stall 1 mm short of its 75 mm cap, s5);
  - staged let-go (back off and lift, then toward the body, undoing half the palm's slide; v1 dragged the palm along
    the rail or swept the fingers through its near end on the way home);
  - the via behind the grip is solved by continuation when the one-shot IK misses (s8: 43.7 mm, the hand then landed on
    the rail's top); a palm that starts on the rail's top, or a push stuck at the lead cap, is re-seated once;
  - ArmDriver.cmd_slew 0.3 m/s in the push (per-tick IK flips moved the hand 4-12 cm in 0.1 s and hit the chair);
  - the idle left arm abducts 0.2 rad during the task (it pressed Spine2 17-25 mm when the trunk turned).
v1's docstring follows.

Reference plan for push_in_chair (ADL-046, standing), 2026-11-16. Replaces an earlier work in
progress. Grip from a reach survey: the palm on the
top rail's BACK face, facing forward (tilted TILT deg down), the fingers pointing down and PHI deg lateral (away from
the body), SITE m inside the rail's near end.

A scripted policy on the public skill library (workspace API.md section 10): plan-local skills written as API.md 10.4
"Your own skill" describes, on the library's ArmDriver (per-tick IK on the private model), hinge.py's ContactGuard /
GuardedProgress / approach_scale (G7), the standing Lean and the executor. It reads only `info` / `obs` and the
policy's private kinematic copy (ctx.kin): no simulator state, no glue.

    hgb run push_in_chair --policy reference/push_in_chair/plan.py --out <dir>

The person stands beside the pulled-out chair (to its left), facing the table. The right hand
1. RailReach: swings back beside the chair (one smooth joint path through two vias, all plan-time IK on the private
   model: medial of the rail's near end and behind it, then behind the grip site) and comes forward onto the rail's
   back face, the last centimetres slowed by approach_scale and gated by a ContactGuard. The thumb lies back along the
   index (retroposed) so it clears the rail;
2. RailPush: pushes the chair along a reference path (minimum-jerk blend of the measured start pose to the goal:
   squared to the table, the seat front UNDER_GOAL past its edge, not shifted sideways). The hand's goal is the grip
   carried by the REFERENCE pose, PRESS_DZ below it (a light press down so the chair slides instead of tipping), so the
   lead of the reference over the measured chair sets the push and its yaw error steers the chair through the palm's
   friction (an over-turned chair is pushed sideways at the rail, an under-turned one pulled). The reference only
   advances while the ContactGuard allows it and its lead stays below LEAD_MAX;
3. lets go (the press fades, the hand backs off the rail) and the arm hangs again (JointHome).
Before the push the body leans slightly forward (standing Lean, an anticipatory postural adjustment); it leans back
after the let-go. The left arm is never commanded.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.hinge import ContactGuard, GuardedProgress, approach_scale, stance_margin
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, blend, commanded, write
from hoigenbench.skills.standing import Lean

SIDE = "R"
CHAIR = "dchair"
# hand posture: fingers nearly straight (a flat hand on the face), the thumb retroposed along the index (cmc_abd at -0.5
# rad lies it ~8 deg behind the palm plane: a plan-time probe, 19-23 mm clear of the rail with the palm on it)
# cmc_abd -0.5 (near the -30 deg retroposition limit) drove Thumb2 into the palm (self-contact median 56 N,
# max 97); now cmc_flex -0.3 (17 deg radial abduction) + cmc_abd -0.2: no thumb-palm contact, total identical (98.24)
FLAT = {"R_index_mcp_flex": 0.15, "R_index_curl": 0.15, "R_middle_mcp_flex": 0.15, "R_middle_curl": 0.15,
        "R_ring_mcp_flex": 0.15, "R_ring_curl": 0.15, "R_little_mcp_flex": 0.15, "R_little_curl": 0.15,
        "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": -0.3, "R_thumb_cmc_abd": -0.2, "R_thumb_cmc_opp": 0.0,
        "R_thumb_mcp_flex": 0.0, "R_thumb_ip_flex": 0.0}
SITE = 0.12               # m: the grip this far inside the rail's near (-x) end (reach survey: 8-12 cm)
PHI = 45.0                # deg: the fingers from straight down toward the chair's +x (lateral, away from the body)
GRIPS = ((15.0, 0.02), (15.0, 0.035), (0.0, 0.02), (0.0, 0.035), (25.0, 0.02), (25.0, 0.035))   # (tilt deg, dz m):
                          # tilt = the palm normal below horizontal (forward-down: the push presses down a little), dz =
                          # the palm's planned centre above the rail's mid height before the placement; the first whose
                          # grip solves along the path (TRUE wrist error <= 8 mm) with the forearm >= FOREARM_CLEAR off
                          # the chair is used
FOREARM_CLEAR = 0.005     # m: the forearm / upper arm clear of the chair at the grip (rubric C4: only hands touch it)
PRESS_IN = 0.004          # m: the grip goal this far past first contact (the palm presses onto the face)
VIA2_TOL, VIA2_STEPS = 0.008, 5   # m, n: a via (behind the grip) that misses by more than VIA2_TOL is re-solved by continuation
VIA_BACK = 0.025          # m: the last via this far behind the grip (chair -y), in the grip's orientation
# first via, POSITION ONLY (the hand keeps the arm's natural orientation): medial of the rail's near end and behind its
# back face (chair-frame offsets from the near end's back top corner, m); the first whose planned path clears the chair
# by CLEAR_MIN is used (a plan-time probe: the grip's orientation there is out of reach, 46-159 mm)
VIA1 = ((-0.08, -0.10, 0.08), (-0.12, -0.10, 0.03), (-0.04, -0.12, 0.08), (0.0, -0.12, 0.05), (-0.08, -0.10, 0.03))
T_REACH = 1.5             # s: start -> grip (the approach's last part runs slower near the rail: approach_scale)
CLEAR_MIN = 0.008         # m: the planned arm path keeps this from the chair (plan-time check, logged)
SELF_TOL = 0.002          # m: ... and its arm at most this deeper into the trunk than the hanging arm at the start
PROJECT_N = 0             # the joint spline's first two segments re-solved at this many sub-intervals (0 = off; v2 dev:
                          # 2 or 4 with SELF_SELECT keeps E6 9/9 and cuts the self-penetration to 4-14 mm, but LDLJ
                          # falls to -9.3..-11.3 (M6 smoothness fails) and the press near the grip stays 170-295 N; a dev
                          # run at 4: Chest-RightArm peak 273 -> 142 N but E6 lost and LDLJ -9.8 -> -11.2: not adopted)
SELF_SELECT = False       # the first via chosen on the self clearance too (off: logged only; see PROJECT_N)
SELF_BUMP = {}            # {joint: weight}: the reach path's self-clearance bump (opt-in, NOT adopted: a shoulder
                          # abduction bump moved the worst self clearance only -24 -> -20 mm and cut the chair clearance)
SELF_BUMP_AMPS = (0.1, 0.2, 0.3, 0.45)   # rad: bump amplitudes tried, smallest first, both signs
SELF_OK = 0.003           # m: the arm may come this deep into the trunk (rubric M6 self-penetration limit 5 mm)
UNDER_GOAL = 0.07         # chosen: the goal seat front this far past the table edge (rubric full credit >= 3 cm)
T_PUSH = 2.8              # s: the reference path (0.3 m and 10 deg; rubric M3 full credit <= 6 s for the whole action)
LEAD_MAX = 0.06           # m: the reference grip point may lead the measured one by at most this along the push
PRESS_DZ = 0.01           # m: the hand's goal this far below the grip while pushing (light press down; the rig needs
                          # ~15-30 N down for the chair to slide before it tips; a dev run at 0.02: tilt <= 0.1 deg)
UNDER_REF = 0.11          # m: the reference path runs to this depth (past the goal: its lead keeps pushing near the end,
                          # a dev run stalled at 32 mm with a 16 mm lead, 14 N); the push ends at DONE_DEPTH
YAW_FRAC = 0.5            # the yaw target reaches square after this fraction of the measured travel
K_LAT, K_LAT_D, LAT_MAX = 0.50, 0.10, 0.040   # chosen: lateral hand offset (m) per rad of yaw error and per rad/s of
                          # yaw rate (chair +x for an over-turned chair: the palm's friction turns it back), capped
                          # (a dev run at 0.30 / 0.05 / 0.025 saturated and ended at -5.1 deg)
T_PRESS = 0.4             # s: the press ramps in / out
SOFTEN_T = 0.8            # s: keep-outs the arm violates at the hand-over ramp back in over this (ArmDriver.soften_keep_out)
PUSH_MODE = "ref"         # "ref" (v2): the lead is the reference travel minus the measured grip travel; "speed": a
                          # speed loop (dev only, NOT adopted: 7/9 vs 8/9 on official + s1-s8)
V_MAX = 0.22              # ("speed" mode only) m/s: the desired chair speed cap (chosen; the reference's own peak is ~0.21 m/s)
V_TAU = 0.06              # s: low-pass of the measured grip speed
KP_S = 2.0                # 1/s: position feedback of the desired speed on the reference travel
K_LV = 1.0                # (m/s of lead) per (m/s of speed error)
LEAD_MIN = 0.0            # m
F_SOFT, K_F = 30.0, 0.004   # N, (m/s) per N: the lead bleeds off above F_SOFT (the chair slides at ~16 N: pads mu 0.3)
LEFT_ABD = 0.2            # rad: the idle left arm abducted this much during the reach and push (0 = never commanded, v1)
CMD_SLEW = 0.3            # m/s: ArmDriver.cmd_slew during the push (None = off)
DEBUG = False             # per-tick diagnostics marks during the push (dev only)
ANCHOR = True             # the steering offset is measured from where the palm is on the rail (v2)
ANCHOR_F = 2.0            # N: ... while the palm touches the chair with at least this summed force
ANCHOR_TAU = 0.15         # s: low-pass of that anchor
SLIDE_MIN, SLIDE_MAX = -0.03, 0.10   # m: the anchor's range along the rail from the palm's start (chair +x)
ARRIVE = 0.0              # m: the lead cap falls from LEAD_MAX to LEAD_END over this last stretch before UNDER_GOAL (0 = off)
LEAD_END = 0.02           # m
STALL_T, STALL_DD, STALL_DEPTH = 0.5, 0.002, 0.035   # s, m, m: the push ends when the chair is past this depth and moved
                          # less than STALL_DD in STALL_T (v1 s5 pushed at a stall 1 mm short of DONE_DEPTH_MAX for 3.5 s)
LETGO_SPLIT = 0.5         # the let-go backs off and lifts over its first half, moves toward the body over its second (0 = v1)
LETGO_SLIDE = 0.5         # the let-go's medial move also undoes this fraction of the palm's slide toward the chair's centre
                          # (s5: the hand slid 34 mm, and homing swept the fingers through the rail's near end, -3.5 deg)
RESEAT = True             # re-seat the palm on the rail's back face when it starts on the rail's top or the push is stuck
RS_Y, RS_Z = 0.012, 0.045   # m: 'on the top' = the palm this far past the planned grip toward the chair AND this far above it
                          # (dev starts: official 8 / 41 mm, others <= 8 / 42; on the top: 21 / 57)
RS_BACK, RS_UP, T_RS = 0.04, 0.04, 1.2   # m, m, s: the re-seat path (lift and back, down behind, forward)
STUCK_T, STUCK_DS = 0.6, 0.015   # s, m: 'stuck' = the lead at its cap for STUCK_T and the chair moved less than STUCK_DS
SETTLE_HOLD = True        # the settle holds the hand's goal along the push instead of following the chair
SETTLE_BACK = 0.006       # m: ... and backs it off this much (PRESS_IN 4 mm + 2)
T_SETTLE_LEAD = 0.25      # s: the lead fades faster than the press (v1 kept pushing 5 cm past 'done' on 3 starts)
F_CAP, F_HARD = 55.0, 85.0         # N: the push guard (rubric C2 full credit <= 50 N net; the rig ~37-40 N resultant)
DONE_DEPTH = 0.05         # m: the push is done when the seat front is this far under the edge ...
DONE_YAW = math.radians(3.5)       # ... and the chair this square; or at DONE_DEPTH_MAX at any yaw
DONE_DEPTH_MAX = 0.075    # m (a dev run kept pushing at 78 mm and -5.3 deg until T_PUSH_MAX)
T_PUSH_MAX = 6.0          # s: the push gives up after this
T_SETTLE = 0.6            # s: the push, press and steering offset fade out before the let-go
T_LETGO = 0.7             # s: the hand backs off the rail (v1 0.45, one stage)
BACK_OFF, LIFT, MEDIAL = 0.07, 0.03, 0.06   # m: back (chair -y), up, and toward the body (chair -x): the thumb
                          # cleared the rail's near end on the way home (a dev run touched it at 8.9-9.2 s)
LEAN_AP = 0.015           # chosen: forward COM lean before the push (m; library LEAN_MAX_M 0.017)
T_HOME = 1.6              # s: the arm returns to hanging
T_REST = 1.2              # s: ... and rests there before the plan ends (v1 ended 0.2 s after: E6, which needs the
                          # hand still, was missed on 6 of 16 perturbed starts)
TRUNK_BOX = {"flex": (-1.0, 3.0), "rot": (-20.0, 20.0), "lat": (-3.0, 3.0)}   # chosen: deg per spinal joint about
                          # its start: the chest may turn toward the chair but barely bend


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def obj_pose(ctx, name):
    i = ctx.info["object_names"].index(name)
    return np.asarray(ctx.obs["obj_pos"][i], float), quat_R(ctx.obs["obj_quat"][i])


def yaw_of(R):
    """The chair's yaw: its front axis (local +y) in the floor plane from world +y (rad, about +z)."""
    f = R[:, 1]
    return math.atan2(-f[0], f[1])


def to_world(p, yaw, P: Pose) -> Pose:
    Rz = rot_z(yaw)
    return Pose(p + Rz @ P.p, Rz @ P.R)


class ChairModel:
    """The chair from the scene constants and the obs: the rail box in the chair frame, the start and goal poses
    (floor point under the seat's centre, yaw)."""

    def __init__(self, ctx):
        c = ctx.info["constants"]
        cc = c["objects"][CHAIR]
        rail = cc["rail_local"]
        self.rc, self.rh = np.asarray(rail["centre"], float), np.asarray(rail["half"], float)
        self.seat_front = float(cc["seat_front_local"][1])
        self.edge_y = float(np.asarray(c["table"]["polygon"], float)[:, 1].min())
        p, R = obj_pose(ctx, CHAIR)
        self.p0, self.yaw0 = p, yaw_of(R)
        self.goal = (np.array([p[0], self.edge_y + UNDER_GOAL - self.seat_front, p[2]]), 0.0)

    def measured(self, ctx):
        p, R = obj_pose(ctx, CHAIR)
        return p, yaw_of(R)


def trunk_box(ctx):
    from hoigenbench.skills.kin import TRUNK
    out = {}
    init = ctx.info["init_targets"]
    for nm in TRUNK:
        i = ctx.cmd.index.get(nm)
        if i is None:
            continue
        q0 = float(init[nm] if isinstance(init, dict) else init[i])
        lo, hi = TRUNK_BOX[nm.split("_")[-1]]
        out[nm] = (q0 + math.radians(lo), q0 + math.radians(hi))
    return out


class HandGeometry:
    """The right hand's collision geoms in the wrist frame at a posture (private model), placed at any wrist pose to
    measure exact distances to the chair (mj_geomDistance on the private model's buffers; restored by kin.sync)."""

    def __init__(self, ctx, hand_q):
        k = ctx.kin
        m = k.m
        self.k = k
        live = lambda g: (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) != 0
        bname = lambda g: m.body(int(m.geom_bodyid[g])).name or ""
        self.hand = [g for g in range(m.ngeom) if live(g) and bname(g).startswith("RightHand")]
        self.arm = [g for g in range(m.ngeom) if live(g) and bname(g) in ("RightForeArm", "RightArm")]
        self.trunk = [g for g in range(m.ngeom) if live(g) and bname(g) in ("Chest", "Spine2", "Spine1", "Hips")]
        ent = ctx.info["constants"]["objects"][CHAIR].get("entity", CHAIR)
        b0 = int(m.body(ent).id)
        self.chair = [g for g in range(m.ngeom) if live(g) and int(m.geom_bodyid[g]) == b0]
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(hand_q)
        W = k.wrist(SIDE)
        self.local = {g: (W.R.T @ (k.d.geom_xpos[g] - W.p), W.R.T @ k.d.geom_xmat[g].reshape(3, 3))
                      for g in self.hand}
        self.names = {g: bname(g) for g in self.hand}
        k.sync(ctx.obs["mj_qpos"])

    def dist(self, G: Pose, chair_p=None, chair_yaw=None, ctx=None):
        """(min distance, geom) of the hand placed at wrist pose G (world) to the chair at its synced pose."""
        k, m = self.k, self.k.m
        for g, (p, R) in self.local.items():
            k.d.geom_xpos[g] = G.p + G.R @ p
            k.d.geom_xmat[g] = (G.R @ R).ravel()
        ft = np.zeros(6)
        best, gb = 0.3, None
        for g in self.hand:
            for o in self.chair:
                d = float(k.mj.mj_geomDistance(m, k.d, g, o, 0.3, ft))
                if d < best:
                    best, gb = d, g
        return best, gb

    def self_clearance(self, ctx, q: dict):
        """Min distance of the right upper arm / forearm geoms to the trunk (Chest, Spine2, Spine1, Hips) with the
        arm at joint targets q (hand FLAT unless q sets it)."""
        k, m = self.k, self.k.m
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(FLAT)
        k.set_commanded(q)
        ft = np.zeros(6)
        best = 0.3
        for g in self.arm:
            for o in self.trunk:
                best = min(best, float(k.mj.mj_geomDistance(m, k.d, g, o, 0.3, ft)))
        k.sync(ctx.obs["mj_qpos"])
        return best

    def forearm_clearance(self, ctx, q: dict):
        """Min distance of the right forearm / upper arm geoms to the chair with the arm at joint targets q."""
        k, m = self.k, self.k.m
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(q)
        ft = np.zeros(6)
        best = 0.3
        for g in self.arm:
            for o in self.chair:
                best = min(best, float(k.mj.mj_geomDistance(m, k.d, g, o, 0.3, ft)))
        k.sync(ctx.obs["mj_qpos"])
        return best

    def arm_clearance(self, ctx, q: dict, hand_q=None):
        """Min distance of the right forearm / hand geoms to the chair with the arm at joint targets q (the hand in
        hand_q, default FLAT, unless q sets it)."""
        k, m = self.k, self.k.m
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(FLAT if hand_q is None else hand_q)
        k.set_commanded(q)
        ft = np.zeros(6)
        best = 0.3
        for g in self.hand + self.arm:
            for o in self.chair:
                best = min(best, float(k.mj.mj_geomDistance(m, k.d, g, o, 0.3, ft)))
        return best


def grip_orientation(ctx, hand_q, tilt_deg, phi_deg):
    """Wrist orientation (chair frame) for the palm facing forward-down (normal tilt_deg below horizontal) with the
    fingers pointing down the palm plane and phi_deg toward the chair's +x."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    W = k.wrist(SIDE)
    kn = k.body_pose("RightHandMiddle1").p
    f = unit(kn - W.p)
    a = unit(k.body_pose("RightHandPinky1").p - k.body_pose("RightHandIndex1").p)
    a = unit(a - f * float(a @ f))
    n = np.cross(f, a)
    A = np.stack([W.R.T @ f, W.R.T @ a, W.R.T @ n], 1)
    kn_loc = W.R.T @ (kn - W.p)
    pc_loc = 0.5 * kn_loc + 0.012 * (W.R.T @ n)
    k.sync(ctx.obs["mj_qpos"])
    ex, ey, ez = np.eye(3)
    r = math.radians(90.0 - tilt_deg)
    nn = math.cos(r) * -ez + math.sin(r) * ey
    e2 = np.cross(nn, ex)
    ph = math.radians(phi_deg)
    ff = math.cos(ph) * e2 + math.sin(ph) * ex
    aa = np.cross(nn, ff)
    U, _, Vt = np.linalg.svd(np.stack([ff, aa, nn], 1) @ A.T)
    return U @ Vt, pc_loc


def place_grip(ctx, cm: ChairModel, hg: HandGeometry, tilt_deg, dz):
    """The grip wrist pose in the CHAIR frame: orientation from (tilt, PHI), the palm's planned centre SITE inside the
    near end and DZ above the rail's mid height, moved along the chair's +y from 5 cm behind the back face to the
    hand's first contact (exact geom distance, the chair at its start pose), then PRESS_IN further."""
    R, pc_loc = grip_orientation(ctx, FLAT, tilt_deg, PHI)
    c = np.array([cm.rc[0] - cm.rh[0] + SITE, cm.rc[1] - cm.rh[1] - 0.05, cm.rc[2] + dz])
    GL = Pose(c - R @ pc_loc, R)
    yl = np.array([0.0, 1.0, 0.0])
    d, g = 0.0, None
    for _ in range(14):
        d, g = hg.dist(to_world(cm.p0, cm.yaw0, GL))
        if abs(d) < 2e-4:
            break
        GL = Pose(GL.p + yl * (d if d < 0.29 else 0.05), GL.R)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    touch = hg.names.get(g, "?")
    return Pose(GL.p + yl * PRESS_IN, GL.R), touch


class RailReach(Skill):
    """Plan the grip (first TILTS entry whose grip pose solves at u = 1, .5, 0 of the push, by continuation from the
    forward pose back to the start), two vias (behind the grip; medial of the near end and behind), and drive one
    smooth joint path start -> via1 -> via2 -> grip (Hermite through the vias, minimum-jerk timing over the total).
    The last segment's progress is scaled by approach_scale (hand <-> chair distance) and a ContactGuard; DONE when
    the path ends or the hand presses the rail."""
    name = "rail_reach"

    def __init__(self, side=SIDE, timeout_s=6.0):
        self.side = side
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.timeout_s = timeout_s
        self.t_expected_end = None

    def _solve(self, ctx, G, seed=None):
        """kin.solve from the start posture (or `seed`), returning (solution, TRUE wrist position error): kin's
        pos_err_m is the error before its last step, which differs from the returned posture when the solve does not
        settle (behind the body: reported 4 mm, true 80 mm)."""
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        if seed:
            kin.set_commanded(seed)
        sol = kin.solve(self.side, G, trunk=True, keep_out=self.ko, hand_q=FLAT, iters=200, restarts=True,
                        w_center=3e-3, trunk_bounds=self.tb, trunk_mode="always")
        return sol, float(np.linalg.norm(kin.wrist(self.side).p - G.p))

    def start(self, ctx):
        kin, s = ctx.kin, self.side
        cm: ChairModel = ctx.blackboard["chair"]
        hg = HandGeometry(ctx, FLAT)
        ctx.blackboard["hand_geom"] = hg
        self.ko = kin.default_keep_outs(ctx.scene, s, grasp=(CHAIR,), cross_body=True)
        self.tb = trunk_box(ctx)
        (gp, gy) = cm.goal
        best = None
        for tilt, dz in GRIPS:
            GL, touch = place_grip(ctx, cm, hg, tilt, dz)
            errs, seed, sols = [], None, {}
            for u in (1.0, 0.75, 0.5, 0.25, 0.0):               # continuation from the forward pose back to the start
                p = cm.p0 + u * (gp - cm.p0)
                y = cm.yaw0 + u * (gy - cm.yaw0)
                sol, te = self._solve(ctx, to_world(p, y, GL), seed)
                if te > 0.008:                                   # the continuation lost the branch: a fresh solve
                    alt, ta = self._solve(ctx, to_world(p, y, GL))
                    if ta < te:
                        sol, te = alt, ta
                errs.append(te)
                seed = dict(sol.targets)
                sols[u] = sol
            fc = min(hg.forearm_clearance(ctx, sols[u].targets) for u in (0.0, 0.5, 1.0))
            key = max(errs) + max(0.0, FOREARM_CLEAR - fc)
            if best is None or key < best[0]:
                best = (key, (tilt, dz), GL, touch, errs, sols, fc)
            if key < 0.008:
                break
        key, tilt, GL, touch, errs, sols, fc = best
        ctx.blackboard["grip_local"] = GL
        G0 = to_world(cm.p0, cm.yaw0, GL)
        sol_g = sols[0.0]
        Rz = rot_z(cm.yaw0)
        sol_v2, e2 = self._solve(ctx, Pose(G0.p + Rz @ np.array([0.0, -VIA_BACK, 0.0]), G0.R), sol_g.targets)
        if e2 > VIA2_TOL and VIA2_STEPS:
            # continuation from the grip back to the via in small steps (v2 on s8: the one-shot solve missed by
            # 43.7 mm, the joint path's last knot pair was then 4 cm off and the hand landed on the rail's top)
            seed, sc = sol_g.targets, None
            for k in range(1, VIA2_STEPS + 1):
                sc, ec = self._solve(ctx, Pose(G0.p + Rz @ np.array([0.0, -VIA_BACK * k / VIA2_STEPS, 0.0]), G0.R), seed)
                seed = dict(sc.targets)
            if ec < e2:
                sol_v2, e2 = sc, ec
        other = "L_" if s == "R" else "R_"
        names = [k for k in sol_g.targets if not k.startswith(other) and k not in FLAT]
        q0 = commanded(ctx, names + list(FLAT))
        corner = np.array([cm.rc[0] - cm.rh[0], cm.rc[1] - cm.rh[1], cm.rc[2] + cm.rh[2]])
        knot = lambda sol: {**{k: sol.targets.get(k, q0[k]) for k in names}, **FLAT}
        self_0 = hg.self_clearance(ctx, {})                     # the hanging arm's own contact with the trunk
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        kin.set_commanded(sol_v2.targets)
        W2 = kin.wrist(s)
        choice = None
        for off in VIA1:
            pw = cm.p0 + Rz @ (corner + np.array(off))
            sol_v1, e1 = self._solve(ctx, Pose(pw, None))
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded(sol_v1.targets)
            W1 = kin.wrist(s)
            knots = [q0, knot(sol_v1), knot(sol_v2), knot(sol_g)]
            em = []
            if PROJECT_N:
                # projection: the plain joint spline swung the upper arm 15-37 mm into the chest between the knots
                # (a dev run: 273 N Chest-RightArm). Interior samples of the first two
                # segments keep their wrist pose (FK) and are re-solved with the keep-outs (incl. the upper arm vs the
                # trunk, cross_body), seeded by the sampled posture; a sample whose re-solve misses is kept as it was
                self._build(ctx, knots)
                new = [knots[0]]
                for i in range(2):
                    for j in range(1, PROJECT_N):
                        s_ = self.S[i] + j / PROJECT_N * (self.S[i + 1] - self.S[i])
                        qs = dict(zip(self.names, self.path(s_)))
                        kin.sync(ctx.obs["mj_qpos"])
                        kin.set_commanded(ctx.cmd.targets)
                        kin.set_commanded(qs)
                        Wq = kin.wrist(s)
                        sp, ep = self._solve(ctx, Pose(Wq.p.copy(), Wq.R.copy()), {k: qs[k] for k in names})
                        em.append(round(ep * 1e3, 1))
                        new.append(knot(sp) if ep < 0.010 else qs)
                    new.append(knots[i + 1])
                knots = new + [knots[-1]]
            self._build(ctx, knots)
            cc, cs = [], []
            for s_ in np.linspace(0.0, 1.0, 41):
                q = dict(zip(self.names, self.path(s_)))
                cs.append(hg.self_clearance(ctx, q))
                if s_ <= self.S[-2] + 0.85 * (1.0 - self.S[-2]):
                    cc.append(hg.arm_clearance(ctx, q))
            c, cself = min(cc), min(cs)
            score = min(c - CLEAR_MIN, cself - min(self_0, 0.0) + SELF_TOL) if SELF_SELECT else c - CLEAR_MIN
            if choice is None or score > choice[0]:
                choice = (score, off, e1, knots, c, cself, em)
            if score >= 0.0:
                break
        _, off, e1, knots, c, cself, em = choice
        self._build(ctx, knots)
        bump_log = None
        if DEBUG:
            prof = []
            for s_ in np.linspace(0.0, 1.0, 21):
                q = dict(zip(self.names, self.path(s_)))
                prof.append(round(1e3 * hg.self_clearance(ctx, q), 1))
            ctx.mark(skill=self.name, event="self_profile", S=np.round(self.S, 3).tolist(), clear_mm=prof,
                     knots={n: [round(float(k[n]), 2) for k in knots] for n in self.names
                            if not n.startswith("R_wrist") and "thumb" not in n and "index" not in n and "middle" not in n
                            and "ring" not in n and "little" not in n})
        if SELF_BUMP and cself < -SELF_OK:
            # the joint spline swings the upper arm into the chest (dev runs: Chest-RightArm 273-508 N, M6 self-
            # penetration 15-26 mm): add a smooth bump of shoulder abduction (and the listed joints) over the path up to
            # the via behind the grip (zero value and slope at both ends: the start and the final approach are
            # unchanged) and take the smallest that keeps the arm SELF_OK off the trunk and the chair clearance
            ss = np.linspace(0.0, 1.0, 41)
            def clear_of(bump):
                self.bump = bump
                cs_, cc_ = [], []
                for s_ in ss:
                    q = dict(zip(self.names, self.path(s_)))
                    cs_.append(hg.self_clearance(ctx, q))
                    if s_ <= self.S[-2] + 0.85 * (1.0 - self.S[-2]):
                        cc_.append(hg.arm_clearance(ctx, q))
                return min(cs_), min(cc_)
            tried, pick = [], None
            for amp in SELF_BUMP_AMPS:
                for sign in (1.0, -1.0):
                    bump = {k: sign * amp * w for k, w in SELF_BUMP.items() if k in self.names}
                    cs_, cc_ = clear_of(bump)
                    tried.append((round(sign * amp, 2), round(1e3 * cs_, 1), round(1e3 * cc_, 1)))
                    if cs_ >= -SELF_OK and cc_ >= min(c, CLEAR_MIN):
                        pick = (bump, cs_, cc_)
                        break
                if pick:
                    break
            if pick is None:
                best = max(tried, key=lambda r: min(r[1] / 1e3 + SELF_OK, r[2] / 1e3 - min(c, CLEAR_MIN)))
                pick = ({k: best[0] * w for k, w in SELF_BUMP.items() if k in self.names}, best[1] / 1e3, best[2] / 1e3)
            self.bump = pick[0]
            bump_log = {"bump": {k: round(v, 2) for k, v in self.bump.items()}, "self_mm": round(1e3 * pick[1], 1),
                        "chair_mm": round(1e3 * pick[2], 1), "tried": tried}
            ctx.mark(skill=self.name, event="self_bump", **bump_log)
        kin.sync(ctx.obs["mj_qpos"])
        self.tau = 0.0
        self.t0 = ctx.t
        self.guard = ContactGuard(s, (CHAIR,), f_cap=15.0, f_hard=40.0)
        self.t_expected_end = ctx.t + T_REACH
        ctx.mark(skill=self.name, event="plan", tilt_dz=tilt, forearm_clear_mm=round(1e3 * fc, 1), touch=touch, sweep_err_mm=[round(e * 1e3, 1) for e in errs],
                 via1=list(off), via_err_mm=[round(e1 * 1e3, 1), round(e2 * 1e3, 1)],
                 knots_s=np.round(self.S, 3).tolist(), min_clear_mm=round(1e3 * c, 1),
                 min_self_clear_mm=round(1e3 * cself, 1), self_start_mm=round(1e3 * self_0, 1), mid_err_mm=em)

    def _build(self, ctx, knots):
        kin, s = ctx.kin, self.side
        self.names = list(knots[0])
        self.Q = np.array([[kq[n] for n in self.names] for kq in knots])
        wp = []
        for kq in knots:                                         # knot parameters by the wrist's travel (FK)
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            kin.set_commanded(kq)
            wp.append(kin.wrist(s).p.copy())
        seg = np.array([np.linalg.norm(wp[i + 1] - wp[i]) for i in range(len(wp) - 1)])
        self.S = np.concatenate([[0.0], np.cumsum(seg) / max(seg.sum(), 1e-6)])
        n = len(self.Q)
        self.Mt = np.zeros_like(self.Q)
        for i in range(1, n - 1):
            self.Mt[i] = (self.Q[i + 1] - self.Q[i - 1]) / (self.S[i + 1] - self.S[i - 1])
        kin.sync(ctx.obs["mj_qpos"])

    def path(self, s_):
        S, Q, Mt = self.S, self.Q, self.Mt
        i = int(np.clip(np.searchsorted(S, s_, side="right") - 1, 0, len(S) - 2))
        h = S[i + 1] - S[i]
        t = (s_ - S[i]) / max(h, 1e-9)
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        q = h00 * Q[i] + h10 * h * Mt[i] + h01 * Q[i + 1] + h11 * h * Mt[i + 1]
        bump = getattr(self, "bump", None)
        if bump and s_ < S[-2]:
            b = math.sin(math.pi * s_ / S[-2]) ** 2
            q = q.copy()
            for k, v in bump.items():
                q[self.names.index(k)] += v * b
        return q

    def step(self, ctx):
        s_ = M.minjerk(self.tau)
        scale = 1.0
        if s_ >= self.S[-2]:
            g = self.guard.update(ctx)
            scale = min(g, 1.0) if g < 1.0 else approach_scale(ctx, self.side, (CHAIR,))
        if scale > 0:
            self.tau = min(1.0, self.tau + scale * ctx.dt / T_REACH)
        write(ctx, dict(zip(self.names, self.path(M.minjerk(self.tau)))))
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        ctx.cmd.stiff(f"{self.side}_hand", 1.2)
        F = self.guard.F
        if self.tau >= 1.0 or F > 8.0:
            ctx.mark(skill=self.name, event="contact" if F > 2.0 else "end", F=round(F, 1),
                     tau=round(self.tau, 3), t=round(ctx.t - self.t0, 2))
            return Status.DONE
        return Status.RUNNING


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class RailPush(Skill):
    """Push the chair by the rail with the hand already on it, then let go (v2: closed on the MEASURED chair).
    Phases: push -> settle -> letgo. The hand's goal is the grip carried by the MEASURED chair pose, plus
    - a lead along the push direction: a 1-D reference travel (minimum jerk over T_PUSH, advanced by GuardedProgress
      at the ContactGuard's scale, held while it leads the measured travel by more than LEAD_MAX) minus the measured
      travel, capped by LEAD_MAX and, near the goal depth, by a cap that falls to LEAD_END (the chair arrives slowly);
    - a steering offset along the rail (yaw error and yaw rate), measured from where the palm IS on the rail: the
      palm slides along the rail under that offset, and the anchor follows the slide (v1 measured the offset from the
      planned grip, so after a 7 cm slide toward the centre a +4 cm 'correction' pushed the chair 3 cm the wrong way,
      s5);
    - a light press down.
    The chair's sideways drift is not corrected (v1's reference kept the start x: after a 7 cm kick its 6.6 cm lateral
    error was released at the let-go and kicked the chair 10 deg, s6). The settle fades lead, steering and press in
    the measured frame."""
    name = "rail_push"

    def __init__(self, side=SIDE, timeout_s=10.0):
        self.side = side
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.timeout_s = timeout_s

    def palm_local(self, ctx, p_m, y_m):
        from hoigenbench.skills.reach import hand_link, link_pose
        ph, _ = link_pose(ctx, hand_link(self.side))
        return rot_z(y_m).T @ (np.asarray(ph, float) - p_m)

    def start(self, ctx):
        self.cm: ChairModel = ctx.blackboard["chair"]
        self.GL = ctx.blackboard["grip_local"]
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        Wc = drv.commanded_wrist(ctx)
        self.ps, self.ys = self.cm.measured(ctx)
        self.gp, self.gy = self.cm.goal
        self.dir = unit((self.gp - self.ps) * np.array([1.0, 1.0, 0.0]))
        self.L = float(np.linalg.norm((self.gp - self.ps)[:2]))
        self.L_ref = self.L + (UNDER_REF - UNDER_GOAL)
        G0 = to_world(self.ps, self.ys, self.GL)
        self.off0 = np.asarray(Wc[0], float) - G0.p                  # IK residual at the hand-over, faded out
        self.G0p = G0.p.copy()
        self.h0 = self.palm_local(ctx, self.ps, self.ys)
        self.slide, self.slide_letgo = 0.0, 0.0
        self.prog = GuardedProgress(T_PUSH)
        self.guard = ContactGuard(self.side, (CHAIR,), f_cap=F_CAP, f_hard=F_HARD)
        self.phase, self.t_ph, self.t0 = "push", ctx.t, ctx.t
        self.press, self.back, self.lead, self.lat = 0.0, 0.0, 0.0, 0.0
        self.y_prev, self.w_y = self.ys, 0.0
        self.n_lead, self.next_mark = 0, ctx.t + 0.5
        self.d_hist = []
        self.g_prev, self.v_m, self.s_r_prev = 0.0, 0.0, 0.0
        if PUSH_MODE == "speed":
            # the commanded wrist's lead over the planned grip along the push is kept (it is the arm's lag, not an IK
            # residual: s8 started 34 mm 'ahead' and still short of the rail; fading it pulled the hand back)
            self.lead = float(np.clip(self.off0 @ self.dir, 0.0, LEAD_MAX))
            self.off0 = self.off0 - self.dir * (self.off0 @ self.dir)
        drv.track = _FnTrack(self.wrist_goal)
        drv.homing = False
        drv.trunk, drv.trunk_bounds = True, trunk_box(ctx)
        drv.keep_out = ctx.kin.default_keep_outs(ctx.scene, self.side, grasp=(CHAIR,), cross_body=True)
        if SOFTEN_T:
            drv.soften_keep_out(ctx, SOFTEN_T)
        if CMD_SLEW is not None:
            # ArmDriver.cmd_slew (opt-in): the commanded wrist may not outrun the goal by more than CMD_SLEW m/s
            # (v2 on n15 / s8: a per-tick IK flip moved the hand 4-12 cm in 0.1 s in the settle / let-go and hit
            # the chair, 25-52 N, 4-10 deg)
            drv.cmd_slew = CMD_SLEW
        self.ctx = ctx
        self.n_reseat, self.stuck_hist = 0, []
        ab = self.h0 - self.GL.p
        if RESEAT and ab[1] > RS_Y and ab[2] > RS_Z:
            self.begin_reseat(ctx, "on_top")
        ctx.mark(skill=self.name, event="push", chair=np.round(self.ps[:2], 3).tolist(),
                 yaw=round(math.degrees(self.ys), 1), off0_mm=np.round(self.off0 * 1e3, 1).tolist(),
                 palm_local_mm=np.round(self.h0 * 1e3, 0).tolist(),
                 above_grip_mm=np.round((self.h0 - self.GL.p) * 1e3, 0).tolist())

    def wrist_goal(self, t):
        p, y = self.cm.measured(self.ctx)
        if self.phase == "reseat":
            G = to_world(p, y, self.GL)
            return G.p + rot_z(y) @ self.rs_off, G.R
        GL = Pose(self.GL.p + np.array([self.slide, 0.0, 0.0]), self.GL.R)
        G = to_world(p, y, GL)
        fade = max(0.0, 1.0 - (t - self.t0) / 0.5)
        pos = (G.p + fade * self.off0 + self.dir * self.lead + np.array([0.0, 0.0, -PRESS_DZ * self.press])
               + rot_z(y) @ np.array([self.lat, 0.0, 0.0]))
        if self.back:
            # staged: back off and lift first, then move toward the body (v2 on the official start: the simultaneous medial move
            # dragged the palm along the rail's back face, 38 N, -2.3 deg)
            ub = M.minjerk(min(1.0, self.back / LETGO_SPLIT)) if LETGO_SPLIT > 0 else self.back
            um = M.minjerk(max(0.0, (self.back - LETGO_SPLIT) / (1.0 - LETGO_SPLIT))) if LETGO_SPLIT > 0 else self.back
            pos = pos + rot_z(y) @ np.array([-(MEDIAL + LETGO_SLIDE * max(self.slide_letgo, 0.0)) * um,
                                              -BACK_OFF * ub, LIFT * ub])
        return pos, G.R

    def begin_reseat(self, ctx, why):
        """The palm is on the rail's top, not on its back face (or the push is stuck): lift and back off, come down
        behind the rail, and come forward onto the back face again (chair frame, from the commanded wrist)."""
        drv = ArmDriver.of(ctx, self.side)
        Wc = drv.commanded_wrist(ctx)
        p, y = self.cm.measured(ctx)
        G = to_world(p, y, self.GL)
        self.rs0 = rot_z(y).T @ (np.asarray(Wc[0], float) - G.p)
        self.rs_off = self.rs0.copy()
        self.phase, self.t_ph = "reseat", ctx.t
        self.n_reseat += 1
        self.lead, self.lat, self.slide = 0.0, 0.0, 0.0
        ctx.mark(skill=self.name, event="reseat", why=why, off_mm=np.round(self.rs0 * 1e3, 0).tolist())

    def end_reseat(self, ctx):
        """Restart the push from here (the reference from the measured chair, no hand-over offset)."""
        self.ps, self.ys = self.cm.measured(ctx)
        self.dir = unit((self.gp - self.ps) * np.array([1.0, 1.0, 0.0]))
        self.L = float(np.linalg.norm((self.gp - self.ps)[:2]))
        self.L_ref = self.L + (UNDER_REF - UNDER_GOAL)
        self.G0p = to_world(self.ps, self.ys, self.GL).p.copy()
        self.h0 = self.palm_local(ctx, self.ps, self.ys)
        self.off0 = np.zeros(3)
        self.prog = GuardedProgress(T_PUSH)
        self.phase, self.t_ph, self.t0 = "push", ctx.t, ctx.t
        self.y_prev, self.stuck_hist = self.ys, []
        ctx.mark(skill=self.name, event="reseated", chair=np.round(self.ps[:2], 3).tolist(),
                 yaw=round(math.degrees(self.ys), 1), above_grip_mm=np.round((self.h0 - self.GL.p) * 1e3, 0).tolist())

    def mark_state(self, ctx, ev, **kw):
        p, y = self.cm.measured(ctx)
        depth = p[1] + self.cm.seat_front - self.cm.edge_y
        ctx.mark(skill=self.name, event=ev, t=round(ctx.t - self.t0, 2), chair=np.round(p[:2], 3).tolist(),
                 yaw=round(math.degrees(y), 1), depth_mm=round(1e3 * depth, 0), F=round(self.guard.F, 1),
                 u=round(self.prog.u, 3), slide_mm=round(1e3 * self.slide, 1),
                 margin_mm=(round(1e3 * self.guard.margin, 1) if self.guard.margin is not None else None), **kw)

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, FLAT)
        scale = self.guard.update(ctx)
        p_m, y_m = self.cm.measured(ctx)
        u_ph = ctx.t - self.t_ph
        depth = p_m[1] + self.cm.seat_front - self.cm.edge_y
        # the anchor: where the palm is along the rail (chair frame), low-passed, within the reachable range
        hx = float(self.palm_local(ctx, p_m, y_m)[0] - self.h0[0])
        if ANCHOR and self.guard.F > ANCHOR_F and self.phase == "push":
            # only while pushing (dev starts m2, m10: an anchor that kept following the palm in the settle let the hand
            # wander 3-7 cm along the rail, dragging the chair -12 deg)
            self.slide += (float(np.clip(hx, SLIDE_MIN, SLIDE_MAX)) - self.slide) * min(1.0, ctx.dt / ANCHOR_TAU)
        self.w_y += (((y_m - self.y_prev) / ctx.dt) - self.w_y) * min(1.0, ctx.dt / 0.05)
        self.y_prev = y_m
        GLs = Pose(self.GL.p + np.array([self.slide, 0.0, 0.0]), self.GL.R)
        g_m = float((to_world(p_m, y_m, GLs).p - self.G0p) @ self.dir)
        if self.phase == "reseat":
            u = u_ph / T_RS
            wa = np.array([self.rs0[0], -RS_BACK, self.rs0[2] + RS_UP])
            wb = np.array([0.0, -RS_BACK, 0.0])
            if u < 0.35:
                self.rs_off = self.rs0 + M.minjerk(u / 0.35) * (wa - self.rs0)
            elif u < 0.7:
                self.rs_off = wa + M.minjerk((u - 0.35) / 0.35) * (wb - wa)
            else:
                self.rs_off = wb + M.minjerk(min(1.0, (u - 0.7) / 0.3)) * (np.zeros(3) - wb)
            self.press = 0.0
            if u >= 1.0 or (u > 0.75 and self.guard.F > 8.0):
                self.end_reseat(ctx)
        elif self.phase == "push":
            self.press = min(1.0, (ctx.t - self.t0) / T_PRESS)
            s_m = float((p_m - self.ps) @ self.dir)
            # the measured GRIP's travel (it includes the turn); the hand's goal along the push is the reference
            # travel, never more than `cap` ahead of the grip, and never chases a chair that ran ahead (a dev run on s1:
            # a goal fixed to the measured grip chased the kicked chair and flung it 18 cm)
            s_r = M.minjerk(self.prog.u) * self.L_ref
            if s_r - g_m > LEAD_MAX and scale > 0:
                scale = 0.0
                self.n_lead += 1
            self.prog.step(ctx.dt, scale)
            s_r = M.minjerk(self.prog.u) * self.L_ref
            cap = LEAD_MAX
            if ARRIVE:
                cap = LEAD_END + (LEAD_MAX - LEAD_END) * float(np.clip((UNDER_GOAL - depth) / ARRIVE, 0.0, 1.0))
            if PUSH_MODE == "speed":
                # speed loop: the hand's goal is the measured grip plus a lead that integrates the chair's speed
                # error (desired = reference speed + position feedback, capped), and is bled off when the summed
                # contact force exceeds F_SOFT; the lead stays within [LEAD_MIN, cap] (the palm keeps a light contact)
                v_r = (s_r - self.s_r_prev) / ctx.dt
                self.s_r_prev = s_r
                self.v_m += (((g_m - self.g_prev) / ctx.dt) - self.v_m) * min(1.0, ctx.dt / V_TAU)
                self.g_prev = g_m
                v_des = float(np.clip(v_r + KP_S * (s_r - g_m), 0.0, V_MAX))
                dl = K_LV * (v_des - self.v_m)
                if self.guard.F > F_SOFT:
                    dl -= K_F * (self.guard.F - F_SOFT)
                self.lead = float(np.clip(self.lead + dl * ctx.dt, LEAD_MIN, cap))
            else:
                self.lead = float(min(s_r - g_m, cap))
            if DEBUG:
                hl = self.palm_local(ctx, p_m, y_m)
                ctx.mark(skill=self.name, event="dbg", t=round(ctx.t - self.t0, 3), F=round(self.guard.F, 1),
                         lead=round(1e3 * self.lead, 1), g_m=round(1e3 * g_m, 1), s_r=round(1e3 * s_r, 1),
                         hy=round(1e3 * (hl[1] - self.h0[1]), 1), hx=round(1e3 * (hl[0] - self.h0[0]), 1),
                         yaw=round(math.degrees(y_m), 2), lat=round(1e3 * self.lat, 1), sc=round(scale, 2),
                         hz=round(1e3 * (hl[2] - self.h0[2]), 1),
                         goal_loc=np.round(1e3 * (rot_z(y_m).T @ (self.wrist_goal(ctx.t)[0] - p_m) - self.h0), 1).tolist(),
                         ik_err=(round(1e3 * drv.ik.pos_err_m, 1) if drv.ik is not None else None))
            d_m = s_m
            y_des = self.ys + (self.gy - self.ys) * min(1.0, max(0.0, d_m / max(YAW_FRAC * self.L, 1e-3)))
            self.lat = float(np.clip(K_LAT * (y_des - y_m) - K_LAT_D * self.w_y, -LAT_MAX, LAT_MAX))
            self.d_hist.append((ctx.t, depth))
            while self.d_hist and self.d_hist[0][0] < ctx.t - STALL_T:
                self.d_hist.pop(0)
            stalled = (depth >= STALL_DEPTH and ctx.t - self.t0 > 1.0 and len(self.d_hist) > 2
                       and self.d_hist[-1][1] - self.d_hist[0][1] < STALL_DD and ctx.t - self.d_hist[0][0] >= 0.9 * STALL_T)
            done = (depth >= DONE_DEPTH and abs(y_m) <= DONE_YAW) or depth >= DONE_DEPTH_MAX
            # stuck far from the goal: pushing at the lead cap while the chair does not move (v2 on n15: the palm on
            # the rail's top pressed 41-63 N for 4.5 s and the chair moved 3 cm)
            self.stuck_hist.append((ctx.t, s_m, self.lead >= 0.9 * LEAD_MAX))
            while self.stuck_hist and self.stuck_hist[0][0] < ctx.t - STUCK_T:
                self.stuck_hist.pop(0)
            if (RESEAT and self.n_reseat < 1 and depth < 0.0 and ctx.t - self.t0 > STUCK_T
                    and all(h[2] for h in self.stuck_hist) and self.stuck_hist[-1][1] - self.stuck_hist[0][1] < STUCK_DS):
                self.begin_reseat(ctx, "stuck")
                drv.update(ctx)
                return Status.RUNNING
            if ctx.t >= self.next_mark:
                self.next_mark += 0.5
                self.mark_state(ctx, "progress", lead_mm=round(1e3 * self.lead, 1), lat_mm=round(1e3 * self.lat, 1))
            if done or stalled or (ctx.t - self.t0) > T_PUSH_MAX:
                self.lead_done, self.lat_done = self.lead, self.lat
                self.g_done = g_m + self.lead          # the hand's goal along the push at 'done' (absolute)
                self.phase, self.t_ph = "settle", ctx.t
                self.mark_state(ctx, "settle", done=bool(done), stalled=bool(stalled), n_lead=self.n_lead,
                                n_hold=self.guard.n_hold, peak=round(self.guard.peak, 1),
                                min_margin_mm=(round(1e3 * self.guard.min_margin, 1)
                                               if self.guard.min_margin is not None else None))
        elif self.phase == "settle":
            a = M.minjerk(min(1.0, u_ph / T_SETTLE))
            al = M.minjerk(min(1.0, u_ph / T_SETTLE_LEAD))
            if SETTLE_HOLD:
                # the goal along the push stops where it was at 'done' and backs off by SETTLE_BACK: it no longer
                # follows the chair (v2 on s6: a goal that followed the measured grip kept pressing the sliding chair
                # 35 mm on and turned it 12 deg after 'done')
                self.lead = min((1.0 - al) * self.lead_done, self.g_done - SETTLE_BACK * al - g_m)
            else:
                self.lead = (1.0 - al) * self.lead_done
            self.press = 1.0 - a
            self.lat = (1.0 - a) * self.lat_done
            if u_ph >= T_SETTLE + 0.05:
                self.phase, self.t_ph = "letgo", ctx.t
                self.slide_letgo = self.slide
                self.mark_state(ctx, "letgo")
        elif self.phase == "letgo":
            self.back = min(1.0, u_ph / T_LETGO) if LETGO_SPLIT > 0 else M.minjerk(min(1.0, u_ph / T_LETGO))
            if u_ph >= T_LETGO + 0.1:
                self.mark_state(ctx, "released", peak=round(self.guard.peak, 1))
                drv.update(ctx)
                return Status.DONE
        ctx.cmd.stiff(f"{self.side}_hand", 1.2)
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        drv.update(ctx)
        return Status.RUNNING


class JointHome(Skill):
    """The arm (and hand, and trunk) back to the start posture in joint space, minimum jerk."""
    name = "joint_home"

    def __init__(self, side=SIDE, T=T_HOME, timeout_s=4.0):
        self.side, self.T = side, float(T)
        self.claims = (f"{side}_arm", f"{side}_hand", "trunk")
        self.timeout_s = timeout_s

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        from hoigenbench.skills.kin import TRUNK
        names = [n for n in ctx.info["actuator_names"] if n.startswith(f"{self.side}_") or n in TRUNK]
        names = [n for n in names if not any(n.endswith(x) for x in ("hip_flex", "hip_abd", "hip_rot", "knee_flex",
                                                                       "ankle_plantar", "ankle_inv", "toe_flex"))]
        init = ctx.info["init_targets"]
        self.q1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        self.q0 = commanded(ctx, names)
        self.t0 = ctx.t
        ctx.mark(skill=self.name, event="start")

    def step(self, ctx):
        tt = ctx.t - self.t0
        u = M.minjerk(tt / self.T)
        uh = M.minjerk((tt - 0.4 * self.T) / (0.6 * self.T))     # the hand relaxes in the second half (its thumb
        hand = ("thumb", "index", "middle", "ring", "little")    # swings forward as it relaxes: clear of the rail first)
        write(ctx, {n: self.q0[n] + ((uh if any(h in n for h in hand) else u) * (self.q1[n] - self.q0[n]))
                    for n in self.q1})
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        return Status.DONE if tt >= self.T + T_REST else Status.RUNNING


class LeftArmAway(Skill):
    """The idle left arm's shoulder abduction to `abd` rad above its start target (minimum jerk over T; DONE after T).
    v2 dev runs: with the trunk turned toward the chair the hanging left arm pressed into Spine2 (rubric M6
    self-penetration 17-25 mm, 'Spine2-LeftArm')."""
    name = "left_away"

    def __init__(self, abd: float, T: float = 0.6, name: str | None = None, timeout_s: float = 3.0):
        self.abd, self.T = float(abd), float(T)
        self.claims = ("L_arm",)
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def start(self, ctx):
        init = ctx.info["init_targets"]
        n = "L_shoulder_abd"
        self.q_init = float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]])
        self.q0 = commanded(ctx, [n])[n]
        self.t0 = ctx.t

    def step(self, ctx):
        u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T))
        write(ctx, {"L_shoulder_abd": self.q0 + u * (self.q_init + self.abd - self.q0)})
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.blackboard["chair"] = ChairModel(ctx)
        ctx.kin.solve_defaults["rhythm"] = True    # scapulohumeral rhythm (kin.RHYTHM_PARAMS)
        steps = [Step("reach", RailReach(SIDE), lane=SIDE),
                 Step("push", RailPush(SIDE), lane=SIDE, after="reach")]
        if LEAN_AP:
            steps += [Step("lean", Lean(ap_m=LEAN_AP, T=0.8, settle=0.0), lane="legs"),
                      Step("unlean", Lean(ap_m=0.0, T=0.8, settle=0.0, name="unlean"), lane="legs", after="push")]
        if LEFT_ABD:
            steps += [Step("laway", LeftArmAway(LEFT_ABD), lane="L"),
                      Step("lback", LeftArmAway(0.0, T=0.8, name="left_back"), lane="L", after="home")]
        steps.append(Step("home", JointHome(SIDE), lane=SIDE, after="push"))
        return Plan(*steps)


def _dump_log(policy, obs, a):
    """Diagnostics only (never changes an action): the executor log to $HGB_ADL_LOG_DIR on finish and twice a second."""
    import json
    import os
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 30 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)


_act = Policy.act


def _act_logged(self, obs):
    a = _act(self, obs)
    _dump_log(self, obs, a)
    return a


Policy.act = _act_logged
