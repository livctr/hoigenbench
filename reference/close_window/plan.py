"""Reference plan for close_window (ADL-087, standing), 2026-11-22, body v4.
Official start 97.6: E1-E4, audit OK.

An earlier attempt found a flat palm-down pad push on the raised rail top 65-113 mm out of v4 IK reach (wrist extension / pronation
at their ends). That was the grip, not the rail: plan-time IK probes (cases1-13,
v4 with the clavicle cost) found two human-looking contacts with < 1 mm residual and no joint at a range end:
  - the SASH: a two-finger HOOK over the meeting-rail top (index + middle distal pads on the top, the palm facing the
    rail's inner face from below-front, ring / little relaxed, thumb along the index). Reaches the rail at q 0.15 and 0
    with wrist extension 22-44 deg, pronation 55-73 deg, the distal phalanges yawed 15 deg medial (HOOK_B); the ring /
    little fingers curled with the hook went 7-24 mm into the rail face (cases3-5), so they stay relaxed.
  - the LOCK: the LEFT index. The cam turns from -x through the front, so the first push is toward the person, from
    behind the knob (tip at y ~0.50, 16 mm from the upper glass). The right hand cannot do it: with its yaw toward the
    knob its fist lies in the upper glass, and the yaws that keep the fist clear put pronation / wrist deviation at their
    ends (cases10: 90-370 mm residuals). The left hand reaches the whole arc (cases11-13) with a HOOKED INDEX (MCP 1.1,
    curl 0.5; middle / ring / little curled; thumb along the index): the tip trails the knob on its 50 mm circle, the
    hand pointing 35-60 deg right of ahead (PSI_KNOTS), the distal phalanx 25 deg off vertical; per-tick IK keeps the
    wrist near neutral. "With one or both hands" (text.md ambiguity 1): the right hand closes, the left hand locks.

A scripted policy on the public skill library (the ArmDriver per-tick IK, kin.solve) and plan-local skills; reaches by
_lib/jointpath.py (a collision-checked joint-space spline through vias, one movement). It
reads only info / obs / ctx.kin: the window frame, rail and lock pivot from info constants; the sash height and cam
angle from the obs extras (window_sash_q, window_lock_q); contact forces from obs; the measured fingertip by FK of the
measured posture (obs mj_qpos) on the private model. No simulator state, hooks, welds or assist.

1. Right hand: JointPathReach (vias out to the side and up first: the direct joint path ran the hand into the stool,
   r1) to a pre-hook pose (pads 3 cm above the rail top, 2 cm toward the person).
2. SashPush: the hook comes over the edge (minimum-jerk fade, 0.6 s) and down onto the rail (5 cm/s while free); a
   regulated pull (target F_PUSH 17 N, F_LAND 15 N over the last 3 cm; depth integrator K_DEPTH) rides the measured
   rail height down until the sash rests on the sill (q <= 1.5 mm), a 6 N seat for 0.35 s, then the fingers lift
   4.5 cm and draw back 2 cm. Dev: one continuous ~1.5 s push at 10-12 N net, landing < 0.3 m/s.
3. Right arm home (JointPathReach, back off the rail first) while the left hand reaches (vias out to its side) to the
   pre-lock pose: tip 4 cm above and 2 cm in front of its start behind the knob (fist clear of the upper glass).
4. LockSweep: the tip comes over the knob and down behind it (0.5 s) and sweeps the circle (minimum jerk, 1.6 s, plus
   up to 0.8 s): the commanded tip angle never runs more than LEAD (20 deg; 12 deg past 172 deg of cam) ahead of the
   measured knob, so the finger keeps pushing the knob instead of passing it; a measured-tip servo (K_TIP 4/s, clip
   3 cm) corrects the wrist for finger posture / sway while the tip is free (frozen in contact). Once the cam reads
   179 deg the hand lifts 4 cm (0.7 s) and the left arm goes home (out to its side, back and down; the fist opens late).

Chosen constants (reasons inline below): rail point RAIL_X 0.16 (probe: 0.10-0.22 all reach), PAD_IN 12 mm (pads on
the 35 mm rail top), F_PUSH 17 N (the rig starts the sash at 13.5 N; C2 full <= 30 N), R_TIP 50 mm (the knob radius),
DELTA 16 deg (6 mm knob + 8 mm fingertip on 50 mm), TIP_Z 5 -> 12 mm over the second half of the arc (knob centre at
12 mm; the rise keeps the fist off the upper rail top: dev runs lv/lw pinky 16 N at the stop), PSI_KNOTS -35 / -50 /
-60 / -50 deg (fist clear of the glass at the start and end, wrist deviation inside its range), hand shapes HOOK / PEG
(constants; arm angles all from IK).

    python reference/run_ref.py close_window reference/close_window/plan.py <out> [--start h1]
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import jointpath as JP  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills import button as B
from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, blend, commanded, write

WIN, SASH, LOCK = "window", "window_sash", "window_lock"
# ---- hand shapes (chosen; probe cases4/5) ----
THUMB_ALONG = {"R_thumb_cmc_flex": 0.0, "R_thumb_cmc_abd": -0.3, "R_thumb_cmc_opp": 0.0, "R_thumb_mcp_flex": 0.1,
               "R_thumb_ip_flex": 0.1}
HOOK = dict(THUMB_ALONG)
HOOK.update({f"R_{f}_{j}": v for f in ("index", "middle") for j, v in (("mcp_flex", 0.7), ("curl", 0.8))})
HOOK.update({f"R_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 0.0), ("curl", 0.1))})
HOOK.update({"R_index_mcp_abd": 0.0})
PEG = {"L_index_mcp_flex": 1.1, "L_index_curl": 0.5, "L_index_mcp_abd": 0.0, "L_middle_mcp_flex": 1.3,
       "L_middle_curl": 1.5, "L_thumb_cmc_flex": 0.45, "L_thumb_cmc_abd": 0.25,
       "L_thumb_cmc_opp": 0.2, "L_thumb_mcp_flex": 0.3, "L_thumb_ip_flex": 0.2}     # LEFT hand: hooked index, fist, thumb on the middle finger
PEG.update({f"L_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 1.4), ("curl", 1.6))})
PEG.update({"L" + k[1:]: v for k, v in THUMB_ALONG.items()})   # thumb along the index (as in HOOK), clear of the tip
                                    # (dev runs le-lg: a thumb opposed on the middle finger hung below the index and
                                    # pressed the knob down; 5-10 N thumb-index self-contact)
# ---- sash push ----
RAIL_X = 0.16     # m: hook point right of the lock (probe: x 0.10-0.22 all reach)
PAD_IN = 0.012    # m: the distal pads this far in from the rail's inner face (rail 35 mm deep)
HOOK_B = -15.0    # deg: distal direction yaw from straight ahead (- = medial; probe cases5)
PRE_UP, PRE_BACK = 0.03, 0.02   # m: the reach ends with the pads this far above
                                    # the rail top / toward the person (one smooth reach onto the rail: rubric M4 LDLJ)
REACH_PRE = (0.0, -0.04, -0.03)   # m: the reach's last part arrives along -REACH_PRE
T_REACH = 1.6
T_FADE = 0.6                        # s: the hook comes over the edge (min-jerk fade of the reach-end offset)
V_DESC = 0.05                       # m/s: descent of the pads onto the rail while there is no contact
F_PUSH = 17.0     # N target downward pull (rubric C2 full <= 30 N; starts at 13.5 N (feasibility rig), rolls at
                                    # ~(F - 12) / 20 m/s: 0.25 m/s; C1 wants <= 0.30 m/s over the last 2 cm)
F_LAND = 15.0     # N over the last LAND_Q m
LAND_Q = 0.03
T_FRAMP = 0.6
K_DEPTH = 0.0015                    # m/(N s)
DEPTH_LIM = (-0.04, 0.03)
Q_CLOSED = 0.0015
T_SEAT, F_SEAT = 0.35, 6.0
LIFT, T_LIFT = 0.045, 0.6
LIFT_BACK = 0.02                    # m: the unhooking hand also draws back off the rail face
# ---- lock ----
R_TIP = 0.050                       # m: tip circle radius (the knob's centre radius)
PHI0 = 158.0                        # deg: start, behind the knob (knob at 180; contact at ~164)
PHI1 = 365.0        # deg: end (knob at the 180 deg stop when the tip is at ~344)
TIP_Z = 0.005
TIP_Z_END = 0.012   # m: the tip rises over the last half of the arc (fist clear of the upper rail)      # m: tip above the rail top (knob centre at 12 mm, handle bar 7-13 mm)
PSI_KNOTS = ((158.0, -35.0), (210.0, -50.0), (254.0, -60.0),
             (365.0, -50.0))   # (tip angle, hand yaw) deg: the LEFT hand
                                    # points 50-70 deg right of ahead (probe cases11/12: the right hand cannot start behind
                                    # the knob without its fist in the upper glass or pronation / deviation at their ends)
TILT = 25.0                        # deg: distal phalanx off vertical toward the pointing direction
LOCK_UP = 0.04
LOCK_BACK = 0.02   # m: the approach starts this far toward the person (fist clear of the upper glass)
LOCK_UP_ = 0.035                     # m: approach / leave height above the sweep
T_TOLOCK = 1.9
DELTA = 16.0                        # deg: the tip centre trails the knob centre by this much in contact (6 + 8 mm on 50)
K_TIP, OFF_TIP = 4.0, 0.03   # 1/s, m: measured-tip servo gain / clip
LEAD_END = 12.0   # deg: softer push over the last few deg (the cam meets its stop)
LEAD_SWITCH = 172.0
T_EXTRA = 0.8                       # s: extra time for the capped sweep to reach the stop
LEAD = 20.0          # deg: the commanded tip runs at most this far into the knob (measured cam angle)
T_DOWN, T_SWEEP, T_UP = 0.5, 1.6, 0.7
LOCK_DONE = math.radians(179.0)
T_HOME, T_REST = 1.8, 1.5
T_HOME_L = 2.2
REACH_VIAS = ((0.06, 0.08, 0.28), (0.08, 0.05, 0.30), (0.04, 0.10, 0.25), (0.0, 0.08, 0.30))  # m: wrist rises first, out to the side
LOCK_VIAS = ((-0.06, 0.08, 0.28), (-0.08, 0.05, 0.30), (-0.04, 0.10, 0.25), (0.0, 0.08, 0.30))  # m: L reach (mirror)
HOME_VIAS_L = ((-0.10, -0.16, -0.04), (-0.12, -0.20, -0.06), (-0.08, -0.18, -0.02))  # m: L leaves the lock out to its
                                    # side, back and down (ln: straight back at head height hit the head, 41 N)
HOME_VIAS = ((0.05, -0.18, 0.02), (0.08, -0.15, 0.0), (0.03, -0.20, 0.03))   # m (R; mirrored for L): back off the rail first


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def obs_q(ctx, name):
    return float(ctx.obs["extra"].get(f"{name}_q", 0.0))


def frame_pose(loc, c, pairs) -> Pose:
    """Wrist pose putting the wrist-local point loc at world c, local directions onto world directions (SVD fit)."""
    A = np.stack([a for a, _ in pairs], 1)
    Bm = np.stack([unit(b) for _, b in pairs], 1)
    U, _, Vt = np.linalg.svd(Bm @ A.T)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return Pose(np.asarray(c, float) - R @ loc, R)


def hand_frame(ctx, hand_q, fingers, point, side="R"):
    """Wrist-local finger point and directions in posture hand_q: 'pad' = the fingers' distal pad skin, 'tip' = tip end;
    dd = distal direction, pn = distal pad normal (both in the wrist frame)."""
    k, pre = ctx.kin, ("RightHand" if side == "R" else "LeftHand")
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    ix, pk = k.body_pose(f"{pre}Index1").p, k.body_pose(f"{pre}Pinky1").p
    a = unit(pk - ix)
    dips = [k.body_pose(f"{pre}{g}3").p for g in fingers]
    tips = [np.asarray(k.site(f"{pre}{g}End"), float) for g in fingers]
    dd = unit(np.mean([unit(t - d) for t, d in zip(tips, dips)], 0))
    a = unit(a - dd * float(a @ dd))
    pn = unit(np.cross(dd, a)) * (1.0 if side == "R" else -1.0)
    p = np.mean(tips, 0) if point == "tip" else np.mean([0.5 * (t + d) for t, d in zip(tips, dips)], 0) + 0.006 * pn
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (p - W.p), W.R.T @ dd, W.R.T @ pn


class Window:
    """Rail top and lock pivot from the constants, as functions of the sash height q."""

    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"][WIN]
        s, lk = c["sash"], c["lock"]
        self.axis = unit(s["axis_world"])
        self.ex = unit(c["frame"]["x_world"])                  # along the wall, to the person's right
        self.ey = unit(c["frame"]["y_world"])                  # into the wall
        self.top0 = np.asarray(s["meet_top_mid_q0_world"], float)   # rail top, mid-depth, mid-width
        self.depth = float(s["outer_face_y"]) - float(s["inner_face_y"])   # the sash (rail) depth
        self.pivot0 = np.asarray(lk["pivot_q0_world"], float)

    def w(self, x, y, z=0.0):
        """Window-frame offset (x along the wall, y into it, z up) as a world vector."""
        return x * self.ex + y * self.ey + np.array([0.0, 0.0, z])

    def pad_point(self, q):
        return self.top0 + self.w(RAIL_X, PAD_IN - 0.5 * self.depth) + q * self.axis

    def tip_point(self, phi_deg, q=0.0, up=0.0):
        a = math.radians(phi_deg)
        z = float(np.interp(phi_deg, [254.0, 347.0], [TIP_Z, TIP_Z_END]))
        return self.pivot0 + q * self.axis + self.w(R_TIP * math.cos(a), R_TIP * math.sin(a), z + up)


def hook_pose(ctx, q, up=0.0, back=0.0):
    w, (loc, dd, pn) = ctx.blackboard["win"], ctx.blackboard["hookf"]
    b = math.radians(HOOK_B)
    c = w.pad_point(q) + w.w(0.0, -back, up)
    return frame_pose(loc, c, [(dd, w.w(math.sin(b), math.cos(b))), (pn, [0.0, 0.0, -1.0])])


def tip_pose(ctx, phi, up=0.0, q=0.0, back=0.0):
    w, (loc, dd, pn) = ctx.blackboard["win"], ctx.blackboard["pegf"]
    ps = math.radians(float(np.interp(phi, [a for a, _ in PSI_KNOTS], [b for _, b in PSI_KNOTS])))
    tl = math.radians(TILT)
    h = w.w(-math.sin(ps), math.cos(ps))
    d_w = h * math.sin(tl) + np.array([0.0, 0.0, -math.cos(tl)])
    n_w = -h * math.cos(tl) + np.array([0.0, 0.0, -math.sin(tl)])
    return frame_pose(loc, w.tip_point(phi, q, up) - w.w(0.0, back), [(dd, d_w), (pn, n_w)])


def hand_forces(ctx, parts=(SASH, WIN, LOCK), pre="RightHand"):
    """Net force of one hand ON the parts (world, N)."""
    f = np.zeros(3)
    for c in ctx.obs["contacts"]:
        if c["a"].startswith(pre) and c["b"] in parts:
            f += c["force"] * np.asarray(c["normal"], float)
        elif c["b"].startswith(pre) and c["a"] in parts:
            f -= c["force"] * np.asarray(c["normal"], float)
    return f


PARTS = (SASH, WIN, LOCK)


def ik_target(goal_fn, hand_q, side="R"):
    """JointPathReach target: plan-time IK (restarts, keep-outs with the window parts excluded) of goal_fn(ctx)."""
    def f(ctx):
        k = ctx.kin
        G = goal_fn(ctx)
        ko = k.default_keep_outs(ctx.scene, side, grasp=PARTS, cross_body=True, mounted="geom")
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        sol = k.solve(side, G, keep_out=ko, hand_q=hand_q, iters=200, restarts=True, err="final", w_center=3e-3)
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ik_target", side=side, pos_mm=round(1e3 * sol.pos_err_true_m, 1),
                 rot_deg=round(math.degrees(sol.rot_err_true_rad), 1), pen_mm=round(1e3 * sol.penetration_m, 1))
        return {n: v for n, v in sol.targets.items() if n.startswith(side + "_")}, G, hand_q
    return f


def home_target_of(side):
    return lambda ctx: home_target(ctx, side)


def home_target(ctx, side="R"):
    """JointPathReach target: the start posture of the right arm and hand (info init_targets) and its wrist pose."""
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
    hand = {n: v for n, v in q.items() if any(f in n for f in ("thumb", "index", "middle", "ring", "little"))}
    arm = {n: v for n, v in q.items() if n not in hand}
    return arm, P, hand


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class SashPush(Skill):
    """Hook over the rail top, then a regulated downward pull riding the rail until the sash is shut; seat; lift off."""
    name = "sash_push"

    def __init__(self, side="R", timeout_s=9.0):
        self.side, self.claims, self.timeout_s = side, (f"{side}_arm", f"{side}_hand"), timeout_s

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        self.depth, self.lift, self.phase, self.t_ph, self.t0 = -PRE_UP, 0.0, "push", ctx.t, ctx.t
        self.q = obs_q(ctx, SASH)
        W = drv.commanded_wrist(ctx)
        G = hook_pose(ctx, self.q, up=PRE_UP)
        self.e0 = np.asarray(W[0], float) - np.asarray(G.p, float)
        self.peak, self.vmax = 0.0, 0.0
        self._ctx = ctx
        drv.track = _FnTrack(self.wrist_goal)
        ctx.mark(skill=self.name, event="start", e0_mm=np.round(self.e0 * 1e3, 1).tolist())

    def wrist_goal(self, t):
        G = hook_pose(self._ctx, self.q, up=-self.depth + self.lift, back=getattr(self, "lift_back", 0.0))
        fade = 1.0 - M.minjerk((t - self.t0) / T_FADE)
        return np.asarray(G.p, float) + fade * self.e0, np.asarray(G.R, float)

    def step(self, ctx):
        self._ctx = ctx
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        dt, u = ctx.dt, ctx.t - self.t_ph
        self.q = obs_q(ctx, SASH)
        F = float(-hand_forces(ctx)[2])
        self.peak = max(self.peak, F)
        write(ctx, HOOK)
        if self.phase == "push":
            f_goal = F_LAND if self.q < LAND_Q else F_PUSH
            f_t = f_goal * M.minjerk(min(1.0, u / T_FRAMP))
            desc = V_DESC * dt if (F < 0.5 and ctx.t - self.t0 > 0.05) else 0.0
            self.depth = float(np.clip(self.depth + K_DEPTH * (f_t - F) * dt * (F >= 0.5) + desc, *DEPTH_LIM))
            if self.q <= Q_CLOSED:
                self.phase, self.t_ph = "seat", ctx.t
                ctx.mark(skill=self.name, event="closed", F=round(F, 1), peak=round(self.peak, 1))
        elif self.phase == "seat":
            self.depth = float(np.clip(self.depth + K_DEPTH * (F_SEAT - F) * dt, *DEPTH_LIM))
            if u >= T_SEAT:
                self.phase, self.t_ph = "lift", ctx.t
        elif self.phase == "lift":
            self.lift = LIFT * M.minjerk(min(1.0, u / T_LIFT))
            self.lift_back = LIFT_BACK * M.minjerk(min(1.0, u / T_LIFT))
            if u >= T_LIFT:
                ctx.mark(skill=self.name, event="lifted", q=round(self.q, 4), peak=round(self.peak, 1))
                drv.update(ctx)
                return Status.DONE
        if int(round(ctx.t / dt)) % 12 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(self.q, 4), F=round(F, 1),
                     depth_mm=round(1e3 * self.depth, 1))
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        drv.update(ctx)
        return Status.RUNNING


class LockSweep(Skill):
    """Index tip down behind the knob, minimum-jerk sweep along the 50 mm circle to the right stop, lift off."""
    name = "lock_sweep"

    def __init__(self, side="L", timeout_s=6.0):
        self.side, self.claims, self.timeout_s = side, (f"{side}_arm", f"{side}_hand"), timeout_s

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        self._ctx = ctx
        self.t0, self.t_end, self.q = ctx.t, None, obs_q(ctx, SASH)
        W = drv.commanded_wrist(ctx)
        self.e0 = np.asarray(W[0], float) - np.asarray(tip_pose(ctx, PHI0, LOCK_UP, self.q, LOCK_BACK).p, float)
        self.back = LOCK_BACK
        self.peak, self.phi_cap, self.off = 0.0, 999.0, np.zeros(3)
        drv.track = _FnTrack(self.wrist_goal)
        ctx.mark(skill=self.name, event="start", e0_mm=np.round(self.e0 * 1e3, 1).tolist())

    def path(self, t):
        u = t - self.t0
        s_dn = M.minjerk(u / T_DOWN)
        s_sw = M.minjerk((u - 0.7 * T_DOWN) / T_SWEEP)
        up = LOCK_UP * (1.0 - s_dn)
        self.back = LOCK_BACK * (1.0 - M.minjerk(u / (0.7 * T_DOWN)))
        phi = PHI0 + (PHI1 - PHI0) * s_sw
        if self.t_end is not None:
            up += LOCK_UP * M.minjerk((t - self.t_end) / T_UP)
            return self.phi_end, up, 1.0
        return min(phi, self.phi_cap), up, s_sw

    def tip_rel(self, ctx):
        """Measured index tip in the lock frame: radius mm, angle deg, height above the rail top mm."""
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.mj.mj_kinematics(k.m, k.d)
        nm = ("LeftHand" if self.side == "L" else "RightHand") + "IndexEnd"
        w = ctx.blackboard["win"]
        out = []
        for cmd in (False, True):
            if cmd:
                k.set_commanded(ctx.cmd.targets)
                k.mj.mj_kinematics(k.m, k.d)
            d = np.asarray(k.site(nm), float) - (w.pivot0 + self.q * w.axis)
            out += [round(1e3 * math.hypot(d[0], d[1]), 1), round(math.degrees(math.atan2(d[1], d[0])) % 360, 1),
                    round(1e3 * d[2], 1)]
        k.sync(ctx.obs["mj_qpos"])
        return out

    def wrist_goal(self, t):
        phi, up, _ = self.path(t)
        G = tip_pose(self._ctx, phi, up, self.q, getattr(self, "back", LOCK_BACK))
        fade = 1.0 - M.minjerk((t - self.t0) / T_DOWN)
        return np.asarray(G.p, float) + fade * self.e0 + self.off, np.asarray(G.R, float)

    def tip_servo(self, ctx, phi, up):
        """Integrate the measured index-tip error into a wrist offset (finger posture, sag, sway): all axes while
        the tip is free, only the height while it pushes the knob (the tangential lag there is the push itself)."""
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.mj.mj_kinematics(k.m, k.d)
        tip = np.asarray(k.site(("LeftHand" if self.side == "L" else "RightHand") + "IndexEnd"), float)
        w = ctx.blackboard["win"]
        want = w.tip_point(phi, self.q, up) - w.w(0.0, self.back)
        e = want - tip
        if self.touching:                      # pushing the knob: no tangential correction, never press further down
            e[:] = 0.0
        self.off = np.clip(self.off + K_TIP * e * ctx.dt, -OFF_TIP, OFF_TIP)
        return e

    def step(self, ctx):
        self._ctx = ctx
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, PEG)
        lq = obs_q(ctx, LOCK)
        lead = LEAD if lq < math.radians(LEAD_SWITCH) else LEAD_END
        self.phi_cap = max(PHI0 + 8.0, 180.0 + math.degrees(lq) - DELTA + lead)   # never run ahead of the knob
        F = hand_forces(ctx, (LOCK,), "LeftHand" if self.side == "L" else "RightHand")
        self.touching = float(np.linalg.norm(F)) > 0.3 or lq > math.radians(2.0)
        phi_, up_, _ = self.path(ctx.t)
        if self.t_end is None:
            self.tip_servo(ctx, phi_, up_)
        self.peak = max(self.peak, float(np.linalg.norm(F)))
        phi, up, s = self.path(ctx.t)
        if self.t_end is None and (lq >= LOCK_DONE or (s >= 1.0 and ctx.t - self.t0 > 0.7 * T_DOWN + T_SWEEP + T_EXTRA)):
            self.t_end, self.phi_end = ctx.t, phi
            ctx.mark(skill=self.name, event="locked", lock_deg=round(math.degrees(lq), 1), phi=round(phi, 1),
                     peak=round(self.peak, 1))
        if self.t_end is not None and ctx.t - self.t_end >= T_UP:
            ctx.mark(skill=self.name, event="done", lock_deg=round(math.degrees(lq), 1), peak=round(self.peak, 1))
            drv.update(ctx)
            return Status.DONE
        if int(round(ctx.t / ctx.dt)) % 12 == 0:
            tr = self.tip_rel(ctx)
            jn = [f"{self.side}_{j}" for j in ("shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex",
                                                "forearm_pron", "wrist_flex", "wrist_dev")]
            cq = commanded(ctx, jn)
            ctx.mark(skill=self.name, event="dbg", phi=round(phi, 1), up_mm=round(1e3 * up, 1),
                     lock_deg=round(math.degrees(lq), 1), F=np.round(F, 1).tolist(), tip=tr,
                     off=np.round(1e3 * self.off, 1).tolist(),
                     jc=[round(math.degrees(cq[n])) for n in jn])
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        drv.update(ctx)
        return Status.RUNNING


class JointHome(Skill):
    """The arm (and hand) back to the start posture in joint space, minimum jerk (open_lever_door's)."""
    name = "joint_home"

    def __init__(self, side, T=T_HOME, timeout_s=4.0):
        self.side, self.T = side, float(T)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        names = [n for n in ctx.info["actuator_names"] if n.startswith(f"{self.side}_")]
        init = ctx.info["init_targets"]
        self.q1 = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}
        self.q0 = commanded(ctx, names)
        self.t0 = ctx.t

    def step(self, ctx):
        u = M.minjerk((ctx.t - self.t0) / self.T)
        write(ctx, blend(self.q0, self.q1, u))
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        return Status.DONE if ctx.t - self.t0 >= self.T + 0.2 else Status.RUNNING


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}   # body v4 (HM)
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.blackboard["win"] = Window(ctx)
        ctx.blackboard["hookf"] = hand_frame(ctx, HOOK, ("Index", "Middle"), "pad")
        ctx.blackboard["pegf"] = hand_frame(ctx, PEG, ("Index",), "tip", "L")
        q0 = obs_q(ctx, SASH)
        pre_hook = ik_target(lambda cc: hook_pose(cc, q0, up=PRE_UP, back=PRE_BACK), HOOK)
        pre_lock = ik_target(lambda cc: tip_pose(cc, PHI0, LOCK_UP, obs_q(cc, SASH), LOCK_BACK), PEG, "L")
        return Plan(
            Step("R_reach", JP.JointPathReach("R", pre_hook, T=T_REACH, vias=REACH_VIAS, pre=REACH_PRE,
                                              hand_window=(0.2, 0.8)), lane="R"),
            Step("R_push", SashPush("R"), lane="R", after="R_reach"),
            Step("R_home", JP.JointPathReach("R", home_target_of("R"), T=T_HOME, vias=HOME_VIAS, pre=(0.0, 0.03, 0.08),
                                             hand_window=(0.0, 0.35)), lane="R", after="R_push"),
            Step("L_tolock", JP.JointPathReach("L", pre_lock, T=T_TOLOCK, vias=LOCK_VIAS, pre=(0.0, -0.06, 0.05),
                                               hand_window=(0.2, 0.8)), lane="L", after="R_push"),
            Step("L_lock", LockSweep("L"), lane="L", after="L_tolock"),
            Step("L_home", JP.JointPathReach("L", home_target_of("L"), T=T_HOME_L, vias=HOME_VIAS_L,
                                             pre=(0.0, 0.03, 0.08),
                                             hand_window=(0.45, 0.95)), lane="L", after="L_lock"),
            Step("rest", Rest(T_REST), lane="watch", after="L_home"),
        )


def _dump_log(policy, obs, a):
    import json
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
