"""Reference plan for open_lever_door (ADL-007, standing): L3 reference "v2" (2026-11-16).

The original plan with variant v2 fixed in (made standalone:
no environment variable, no loading of other plan files). v2 changes four things in the original plan:
  a. the push phase runs on hinge.LetGoRegulator: the hand lets go at the MEASURED door speed that coasts the
     leaf to 88 deg (coast model from the task's hinge friction, damping and leaf inertia);
  b. hinge.ContactGuard gates the push (hand-force cap + stance-margin gate, G7);
  c. the press ends (-> push) once the latch has released (lever >= release + 3 deg) and the door moves (> 1 deg),
     not only at the lever's stop;
  d. hinge.LeafSettle at the end: the policy waits for the door to come to rest before it finishes.
Measured: official 96.83; 16/16 perturbed starts at full X points.

The original plan's docstring follows.

Reference plan for open_lever_door (ADL-007, standing), 2026-11-16.

A scripted policy on the public skill library (workspace API.md section 10): plan-local skills written as API.md 10.4
"Your own skill" describes, on the library's ArmDriver (per-tick IK on the private model) and the executor. It reads
only `info` / `obs` and the policy's private kinematic copy (ctx.kin): no simulator state, no glue.

    hgb run open_lever_door --policy reference/open_lever_door/plan.py --out <dir>

The person stands in front of the closed door. The right hand
1. reaches (one plan-time IK, a minimum-jerk joint path; arm only, the trunk is left to the balance controller) to a
   pose with the open hand behind and above the lever grip, palm facing forward-down;
2. moves in until the palm meets the grip and closes the fingers over it and the thumb under it (a power grip);
3. pushes the lever down along its arc to its stop (the hand follows the grip point, its orientation turning by half
   the lever's angle, as a person's grip rolls on the bar), force-limited, until the lever is past the latch's release
   angle (obs extra door_lever_q: what a person feels and sees);
4. holding the lever down, pushes the door along its opening arc (the hand rides with the leaf: obs extra door_q),
   accelerating it to a chosen swing speed, then opens the fingers and lets the door swing on to the stop;
5. lets go: the hand backs off the lever, which springs back, and the arm hangs again (a joint-space return).
The left arm is never commanded.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills import hinge
from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import ArmDriver, blend, commanded, write

SIDE = "R"
DOOR, LEVER = "door", "door_lever"
# hand postures (right hand). OPEN: fingers nearly straight, slightly flexed, thumb abducted and opposed (clears the
# bar on the way in). CLOSED: fingers wrapped over the bar's top and far side, thumb under it; set past contact so the
# grip channel (effort) sets the squeeze.
OPEN = {"R_index_mcp_flex": 0.15, "R_index_curl": 0.2, "R_middle_mcp_flex": 0.15, "R_middle_curl": 0.2,
        "R_ring_mcp_flex": 0.15, "R_ring_curl": 0.2, "R_little_mcp_flex": 0.15, "R_little_curl": 0.2,
        "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": 0.6, "R_thumb_cmc_opp": 0.5,
        "R_thumb_mcp_flex": 0.1, "R_thumb_ip_flex": 0.1}
PRE = {"R_index_mcp_flex": 1.0, "R_index_curl": 1.0, "R_middle_mcp_flex": 1.0, "R_middle_curl": 1.0,
       "R_ring_mcp_flex": 1.0, "R_ring_curl": 1.0, "R_little_mcp_flex": 1.0, "R_little_curl": 1.0,
       "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.1, "R_thumb_cmc_abd": 0.6, "R_thumb_cmc_opp": 0.5,
       "R_thumb_mcp_flex": 0.1, "R_thumb_ip_flex": 0.1}   # a hook pre-shape: the fingers pass over the bar's far side
CLOSED = {"R_index_mcp_flex": 1.35, "R_index_curl": 1.9, "R_middle_mcp_flex": 1.35, "R_middle_curl": 1.9,
          "R_ring_mcp_flex": 1.35, "R_ring_curl": 1.9, "R_little_mcp_flex": 1.35, "R_little_curl": 1.9,
          "R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.5, "R_thumb_cmc_abd": 0.5, "R_thumb_cmc_opp": 0.9,
          "R_thumb_mcp_flex": 0.6, "R_thumb_ip_flex": 0.5}
GRIP_EFFORT = 0.35        # chosen: grip channel effort while holding (0..1 of the flexion torque cap)
S_GRIP = 0.075            # chosen: grip point, m along the lever grip from its root (the spindle is ~12 mm behind the
                          # root: ~87 mm lever arm; the latch needs ~1.2 N m at the stop -> ~14 N)
GRIP_BACK = 0.045         # chosen: the knuckles sit this far behind the palm-normal placement (a dev run: the fingers'
                          # middle joints reached the door face 58 mm in front of the bar)
PALM_D = 0.014            # chosen: from the middle knuckle's axis to the palm skin (m)
PRE_BACK = 0.0           # the reach ends with the palm on the bar
VIA = (0.0, -0.10, 0.12)   # chosen: the reach ends this far behind (-y) and above the grip pose (world, m), the hand
VIA_TURN = 0.0            # turned this much fingers-up (deg), so the fingers then come over the bar's far side from
                           # above (dev runs: a hand rising straight to the grip slid its fingers under the bar)
T_VIA = 1.1                # s: the reach to the via (a person takes ~1-1.5 s)
T_IN = 0.8                 # s: from the via over the bar and down onto the grip
ABOVE = 0.09               # chosen: the path passes this far straight above the grip pose (m): the hooked fingers
                           # come down the bar's far side
PSI = (-40.0, -30.0, -50.0, -20.0)   # deg: palm tilt from facing down (0) toward facing the door (+) or the
                          # person (-): - = the fingers point forward-down along the forearm (an overhand grip)
T_REACH = 1.4             # s: the reach (a person takes ~1-1.5 s)
K_ALIGN, V_ALIGN, ALIGN_MAX = 5.0, 0.12, 0.08   # chosen: wrist servo gain (1/s), speed cap (m/s), correction cap (m)
ALIGN_TOL, T_ALIGN_MAX = 0.005, 0.5              # m, s: the align phase ends within this error or after this long
T_CLOSE = 0.40           # s: the fingers close
Q_STOP = math.radians(40.0)      # the lever's stop (constants joint.range)
Q_OVER = math.radians(5.0)       # chosen: the command runs this far past the stop (contact force at the stop)
T_PRESS = 0.6             # s: the press (a person: ~0.5 s)
F_LEV_MAX = 22.0          # N: back off the press above this (rubric C2 full credit <= 25 N)
ROT_FRAC = 0.5            # chosen: the hand turns by this fraction of the lever's angle (actuate_rot_frac 0.5)
TH_PUSH = math.radians(16.0)     # chosen: the hand rides with the leaf to this angle, then lets go
W_GOAL = 0.85             # chosen: door speed at the let-go (rad/s). Rig (feasibility.md): a 10 N, 0.3 s push at the
                          # latch edge (2.43 N m s -> 0.85 rad/s on 2.86 kg m^2) coasts to the stop (94 deg)
T_ACC = 0.55              # s: the push's ramp to W_GOAL
T_LETGO = 0.25            # s: fingers open while the hand slows and backs off
BACK_OFF = 0.06           # m: the hand backs off from the bar after the let-go
T_HOME = 1.6              # s: the arm returns to hanging


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot_about(axis, ang):
    a = unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def obj_pose(ctx, name):
    i = ctx.info["object_names"].index(name)
    return np.asarray(ctx.obs["obj_pos"][i], float), quat_R(ctx.obs["obj_quat"][i])


def door_q(ctx):
    return float(ctx.obs["extra"].get("door_q", 0.0))


def lever_q(ctx):
    return float(ctx.obs["extra"].get("door_lever_q", 0.0))


class DoorModel:
    """The door's kinematics from the scene constants and the first obs (what a person sees of a door): the hinge axis
    and pivot, the lever spindle, the grip's frame at rest. `pose(T, q, th)` maps a pose rigidly attached to the grip at
    rest to where it is with the lever at q and the leaf at th (the hand's orientation turns by ROT_FRAC of q)."""

    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"]
        jd, jl = c[DOOR]["joint"], c[LEVER]["joint"]
        self.h_axis, self.h_piv = unit(jd["axis_world"]), np.asarray(jd["pivot_world"], float)
        self.l_axis, self.l_piv = unit(jl["axis_world"]), np.asarray(jl["pivot_world"], float)
        self.q_stop = float(jl["range"][1])
        self.release = math.radians(float(c[DOOR]["latch"]["release_deg"]))
        self.r_bar = float(c[LEVER]["handle"]["radius"])
        p0, R0 = obj_pose(ctx, LEVER)                     # the grip frame now (z along the grip, root -> free end)
        self.th0, self.q0 = door_q(ctx), lever_q(ctx)
        self.grip_p0, self.grip_R0 = p0, R0
        self.fwd = -self.l_axis                           # into the door, along the spindle (horizontal)
        z = R0[:, 2]
        self.up = unit(np.cross(self.fwd, z))             # perpendicular to the grip, in the lever's plane of turn
        if self.up[2] < 0:
            self.up = -self.up
        self.bar = p0 + S_GRIP * z                        # the grip point at rest
        self.along = z

    def pose(self, p, R, q, th, rot_frac=ROT_FRAC):
        Rl = rot_about(self.l_axis, q)
        p1 = self.l_piv + Rl @ (p - self.l_piv)
        R1 = rot_about(self.l_axis, rot_frac * q) @ R
        Rd = rot_about(self.h_axis, th)
        return self.h_piv + Rd @ (p1 - self.h_piv), Rd @ R1


def hand_frame(ctx, q_hand):
    """Wrist-frame vectors of the hand in posture q_hand (private model): the middle knuckle, the finger direction,
    the across direction (index -> little) and the palmar normal."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q_hand)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(SIDE)
    kn = k.body_pose("RightHandMiddle1").p
    ix = k.body_pose("RightHandIndex1").p
    pk = k.body_pose("RightHandPinky1").p
    f = unit(kn - W.p)
    a = unit(pk - ix)
    a = unit(a - f * float(a @ f))
    n = np.cross(f, a)
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (kn - W.p), W.R.T @ f, W.R.T @ a, W.R.T @ n


def grip_poses(ctx, dm: DoorModel, hf, back: float):
    """Wrist poses with the palm on the bar at the grip point (`back` m behind it along the palm normal), the index
    toward the lever's free end, for the palm tilts PSI (0 = palm down on top, 90 = palm facing the door)."""
    kn_loc, f_loc, a_loc, n_loc = hf
    A = np.stack([f_loc, a_loc, n_loc], 1)
    out = []
    for psi in PSI:
        s = math.radians(psi)
        a = -dm.along                                    # index -> little points back toward the root
        n = unit(-math.cos(s) * dm.up + math.sin(s) * dm.fwd)
        f = np.cross(a, n)
        B = np.stack([f, a, n], 1)
        U, _, Vt = np.linalg.svd(B @ A.T)
        R = U @ Vt
        kn_goal = dm.bar - n * (dm.r_bar + PALM_D) + np.array([0.0, 0.0, back]) - GRIP_BACK * dm.fwd
        out.append(Pose(kn_goal - R @ kn_loc, R))
    return out


class JointReach(Skill):
    """Reach in joint space through a via point: plan-time IK (restarts, range centring, keep-outs, the hand in its
    pre-shape) of the grip pose and of the via pose for the first palm tilt that solves cleanly, then two overlapping
    minimum-jerk joint movements (superposed, so the hand never stops at the via)."""
    name = "joint_reach"

    def __init__(self, side, goals, hand_q, timeout_s=5.0):
        self.side, self.goals, self.hand_q = side, goals, dict(hand_q)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s
        self.t_expected_end = None

    def start(self, ctx):
        kin, s = ctx.kin, self.side
        ko = kin.default_keep_outs(ctx.scene, s, grasp=(DOOR, LEVER, "door_frame"), cross_body=True)

        def solve(G):
            kin.sync(ctx.obs["mj_qpos"])
            kin.set_commanded(ctx.cmd.targets)
            return kin.solve(s, G, trunk=False, keep_out=ko, hand_q=self.hand_q, iters=200, restarts=True,
                             w_center=3e-3)
        best = None
        for i, G in enumerate(self.goals(ctx)):
            sol = solve(G)
            key = (not sol.ok, round(sol.pos_err_m, 3))
            if best is None or key < best[0]:
                best = (key, i, sol, G)
            if sol.ok:
                break
        _, i, sol, G = best
        dm = ctx.blackboard["door_model"]
        Gv = Pose(G.p + np.asarray(VIA, float), rot_about(-dm.along, math.radians(VIA_TURN)) @ G.R)
        solv = solve(Gv)
        ctx.blackboard["grip_goal"] = G
        ctx.blackboard["psi_index"] = i
        other = "L_" if s == "R" else "R_"
        pick = lambda so: {k: v for k, v in so.targets.items() if not k.startswith(other) and k not in self.hand_q}
        self.q2 = pick(sol)
        self.q2.update(self.hand_q)
        self.qv = {k: solv.targets.get(k, self.q2[k]) for k in self.q2}
        self.qv.update(self.hand_q)
        self.q0 = commanded(ctx, list(self.q2))
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + T_VIA
        ctx.mark(skill=self.name, event="plan", pose=i, psi=PSI[i], via_err_mm=round(solv.pos_err_m * 1e3, 1),
                 **sol.summary())

    def step(self, ctx):
        u = ctx.t - self.t0
        a = M.minjerk(u / T_VIA)
        write(ctx, {k: self.q0[k] + a * (self.qv[k] - self.q0[k]) for k in self.q2})
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        return Status.DONE if u >= T_VIA else Status.RUNNING


def hand_force(ctx, part=LEVER, side=SIDE):
    """Summed contact force of the hand's links on `part` this tick (obs contacts)."""
    pre = "RightHand" if side == "R" else "LeftHand"
    tot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(pre) and b == part:
                tot += float(c["force"])
    return tot


class _FnTrack:
    """A wrist track the ArmDriver reads (`at(t) -> (p, R)`), computed by a function each tick."""

    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class LeverOpen(Skill):
    """Grip the lever, press it to its stop, push the door open on its arc, let go. One skill so the hand never leaves
    the arm driver between phases (a person's continuous movement). Phases: in -> close -> press -> push -> letgo."""
    name = "lever_open"

    def __init__(self, side, dm_key="door_model", timeout_s=9.0):
        self.side = side
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s
        self.dm_key = dm_key

    def start(self, ctx):
        self.dm: DoorModel = ctx.blackboard[self.dm_key]
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.to_wrist(ctx, rebase=True)
        self.Wv = drv.commanded_wrist(ctx)                 # the reach's end (the via)
        G = ctx.blackboard["grip_goal"]
        self.W0 = (np.asarray(G.p, float), np.asarray(G.R, float))   # the grip pose (palm on the bar)
        p, R = self.W0
        self.s_in = 0.0
        hf = ctx.blackboard["hand_frame"]
        n_world = R @ hf[3]
        self.n = n_world
        self.in_d = 0.0                                    # m moved down onto the bar
        self.corr = np.zeros(3)                            # closed-loop correction of the wrist goal (align phase)
        self.q_cmd, self.th_cmd, self.w_cmd = 0.0, 0.0, 0.0
        self.letgo_d = 0.0
        self.phase, self.t_ph = "in", ctx.t
        self.peak_lev, self.touch_t = 0.0, None
        drv.track = _FnTrack(self.wrist_goal)
        drv.homing = False
        ctx.mark(skill=self.name, event="start")

    def wrist_goal(self, t):
        p0, R0 = self.W0
        if self.s_in < 1.0:                                # from the via onto the grip: straight line + slerp
            pv, Rv = self.Wv
            s = self.s_in
            pa = p0 + np.array([0.0, 0.0, ABOVE])
            sa, sb = M.minjerk(s / 0.6), M.minjerk((s - 0.4) / 0.6)   # two overlapping legs: forward, then down
            p0 = pv + sa * (pa - pv) + sb * (p0 - pa)
            R0 = Rv @ M._exp(s * M._rotvec(Rv.T @ R0))
        p = p0 + self.corr - np.array([0.0, 0.0, self.in_d])   # straight down onto the bar
        p, R = self.dm.pose(p, R0, self.q_cmd, self.th_cmd)
        if self.letgo_d:                                   # up and back, off the bar
            p = p + self.letgo_d * unit([0.0, 0.0, 1.0] - 0.6 * self.dm.fwd)
        return p, R

    def n_now(self, R):
        return R @ self.W0[1].T @ self.n

    def set_phase(self, ctx, ph, **kw):
        self.phase, self.t_ph = ph, ctx.t
        ctx.mark(skill=self.name, event=ph, q_lev=round(math.degrees(lever_q(ctx)), 1),
                 th=round(math.degrees(door_q(ctx)), 1), **kw)

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        dt, u = ctx.dt, ctx.t - self.t_ph
        F = hand_force(ctx)
        self.peak_lev = max(self.peak_lev, F)
        ql, th = lever_q(ctx), door_q(ctx)
        if self.phase in ("in", "align"):
            # the body sways back and the arm sags as it reaches: servo the measured wrist onto the planned one (only
            # while the hand is not yet pressing on the lever)
            write(ctx, PRE)
            if self.phase == "in" and F <= F_LEV_MAX:      # the descent halts while the hand presses hard
                self.s_in = max(self.s_in, min(1.0, u / T_IN))
            i = ctx.info["link_names"].index("RightHand" if self.side == "R" else "LeftHand")
            goal, _ = self.wrist_goal(ctx.t)
            err = goal - self.corr - np.asarray(ctx.obs["link_pos"][i], float)
            if F + hand_force(ctx, DOOR) < 2.0:
                d = K_ALIGN * dt * err
                n = float(np.linalg.norm(d))
                if n > V_ALIGN * dt:
                    d *= V_ALIGN * dt / n
                self.corr = self.corr + d
                m = float(np.linalg.norm(self.corr))
                if m > ALIGN_MAX:
                    self.corr *= ALIGN_MAX / m
            if ql >= self.dm.release + math.radians(5.0):
                # the palm landing on the bar has already pressed the lever past the latch's release: hold it there
                self.set_phase(ctx, "close", err_mm=np.round(err * 1e3, 1).tolist(), F=round(F, 1), pressed=True)
            elif self.phase == "in" and u >= T_IN:
                self.set_phase(ctx, "align", err_mm=np.round(err * 1e3, 1).tolist(), F=round(F, 1))
            elif self.phase == "align" and ((float(np.linalg.norm(err)) < ALIGN_TOL) or F > 3.0 or u > T_ALIGN_MAX):
                self.set_phase(ctx, "close", err_mm=np.round(err * 1e3, 1).tolist(), F=round(F, 1),
                               corr_mm=np.round(self.corr * 1e3, 1).tolist())
        elif self.phase == "close":
            write(ctx, blend(PRE, CLOSED, M.minjerk(u / T_CLOSE)))
            if u >= T_CLOSE + 0.1:
                self.set_phase(ctx, "push" if ql >= self.dm.q_stop - math.radians(3.0) else "press", F=round(F, 1))
        elif self.phase == "press":
            write(ctx, CLOSED)
            goal = self.dm.q_stop + Q_OVER
            if F > F_LEV_MAX:
                self.q_cmd = max(ql, self.q_cmd - 0.5 * dt)
            else:
                self.q_cmd = min(goal, self.q_cmd + goal / T_PRESS * dt * (0.5 + 1.5 * M.minjerk_vel(min(1.0, u / T_PRESS)) / 1.875))
            if ql >= self.dm.q_stop - math.radians(3.0) and u > 0.2:
                self.set_phase(ctx, "push", F=round(F, 1), peak=round(self.peak_lev, 1))
            elif u > 3.0:
                ctx.mark(skill=self.name, event="failed", reason="lever not down", peak=round(self.peak_lev, 1))
                drv.update(ctx)
                return Status.FAILED
        elif self.phase == "push":
            write(ctx, CLOSED)
            if F > F_LEV_MAX and self.q_cmd > ql:
                self.q_cmd = max(ql, self.q_cmd - 0.5 * dt)
            self.w_cmd = W_GOAL * M.minjerk(min(1.0, u / T_ACC))
            self.th_cmd += self.w_cmd * dt
            if self.th_cmd >= TH_PUSH:
                self.set_phase(ctx, "letgo", w=round(float(ctx.obs["extra"].get("door_q", 0.0)), 3))
                self.th_let = self.th_cmd
        elif self.phase == "letgo":
            v = M.minjerk(min(1.0, u / T_LETGO))
            write(ctx, blend(CLOSED, PRE, v))
            self.w_cmd = W_GOAL * (1.0 - v) * 0.5
            self.th_cmd += self.w_cmd * dt
            self.q_cmd = (1.0 - v) * self.q_cmd + v * 0.0 if v < 1.0 else 0.0
            self.letgo_d = BACK_OFF * v
            if u >= T_LETGO + 0.15:
                ctx.mark(skill=self.name, event="released", F=round(F, 1), peak=round(self.peak_lev, 1),
                         q_lev=round(math.degrees(ql), 1), th=round(math.degrees(th), 1))
                drv.update(ctx)
                return Status.DONE
        ctx.cmd.stiff(f"{self.side}_hand", 1.2)
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        if self.phase in ("close", "press", "push"):
            for f in ("thumb", "index", "middle", "ring", "little"):
                ctx.cmd.effort(f"{self.side}_{f}", GRIP_EFFORT)
        drv.update(ctx)
        return Status.RUNNING

TH_TARGET = math.radians(88.0)   # chosen: the angle the measured let-go speed coasts the leaf to
TH_MAX_PUSH = math.radians(35.0) # chosen: the hand lets go by this leaf angle at the latest
PRESS_TO_PUSH = math.radians(3.0)  # chosen: press -> push once the lever is this far past the latch release ...
DOOR_MOVES = math.radians(1.0)     # ... and the leaf has opened this far


class LeverOpenV2(LeverOpen):
    """The original LeverOpen with v2's push: LetGoRegulator + ContactGuard, and press -> push at latch release."""

    def start(self, ctx):
        super().start(ctx)
        self.leaf = hinge.HingeLeaf(ctx, DOOR)
        self.leaf.update(ctx)
        self.reg = None
        self.guard = hinge.ContactGuard(self.side, (DOOR, LEVER))

    def step(self, ctx):
        if self.phase not in ("push", "letgo"):
            if self.phase == "press" and ctx.t - self.t_ph > 0.2 \
                    and lever_q(ctx) >= self.dm.release + PRESS_TO_PUSH and door_q(ctx) > DOOR_MOVES:
                self.set_phase(ctx, "push", F=round(hand_force(ctx), 1), peak=round(self.peak_lev, 1), latch=True)
            st = super().step(ctx) if self.phase != "push" else Status.RUNNING
            if self.phase == "push" and self.reg is None:
                self.leaf.update(ctx)
                self.reg = hinge.LetGoRegulator(self.leaf, th_target=TH_TARGET, th_max=TH_MAX_PUSH)
                self.th_cmd = max(self.th_cmd, self.leaf.th)
            return st
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        dt, u = ctx.dt, ctx.t - self.t_ph
        F = hand_force(ctx)
        self.peak_lev = max(self.peak_lev, F)
        ql = lever_q(ctx)
        if self.phase == "push":
            write(ctx, CLOSED)
            if F > F_LEV_MAX and self.q_cmd > ql:
                self.q_cmd = max(ql, self.q_cmd - 0.5 * dt)
            scale = self.guard.update(ctx)
            self.th_cmd = self.reg.step(ctx, dt, scale)
            if self.reg.letgo:
                self.th_cmd = min(self.th_cmd, self.leaf.th)
                self.set_phase(ctx, "letgo", **self.reg.info, peak_N=round(self.guard.peak, 1),
                               min_margin_mm=(round(1e3 * self.guard.min_margin, 1)
                                              if self.guard.min_margin is not None else None))
        else:
            self.leaf.update(ctx)
            v = M.minjerk(min(1.0, u / T_LETGO))
            write(ctx, blend(CLOSED, PRE, v))
            self.th_cmd = min(self.th_cmd + max(self.leaf.w, 0.0) * dt * (1.0 - v), self.leaf.th)
            self.q_cmd = (1.0 - v) * self.q_cmd if v < 1.0 else 0.0
            self.letgo_d = BACK_OFF * v
            if u >= T_LETGO + 0.15:
                ctx.mark(skill=self.name, event="released", F=round(F, 1), peak=round(self.peak_lev, 1),
                         q_lev=round(math.degrees(ql), 1), th=round(math.degrees(self.leaf.th), 1), w=round(self.leaf.w, 3))
                drv.update(ctx)
                return Status.DONE
        ctx.cmd.stiff(f"{self.side}_hand", 1.2)
        ctx.cmd.stiff(f"{self.side}_arm", 1.2)
        if self.phase == "push":
            for f in ("thumb", "index", "middle", "ring", "little"):
                ctx.cmd.effort(f"{self.side}_{f}", GRIP_EFFORT)
        drv.update(ctx)
        return Status.RUNNING


class JointHome(Skill):
    """The arm (and hand) back to the start posture in joint space, minimum jerk."""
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
        ctx.mark(skill=self.name, event="start")

    def step(self, ctx):
        u = M.minjerk((ctx.t - self.t0) / self.T)
        write(ctx, blend(self.q0, self.q1, u))
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", 0.1)
        return Status.DONE if ctx.t - self.t0 >= self.T + 0.2 else Status.RUNNING


class Policy(PlanPolicy):
    def build(self, info, ctx):
        # body v4 (2026-11-21): the clavicle costs 20x the other arm joints in the IK (kin.solve joint_cost; the
        # SC pivot made it a cheap way to move the hand and the equal-cost IK pressed the arm into the chest, 481 N)
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True    # the cost relaxes in the IK's last phase (98.23 vs 96.28)
        dm = DoorModel(ctx)
        hf = hand_frame(ctx, PRE)
        ctx.blackboard["door_model"] = dm
        ctx.blackboard["hand_frame"] = hf
        return Plan(
            Step("reach", JointReach(SIDE, lambda c: grip_poses(c, dm, hf, PRE_BACK), PRE), lane=SIDE),
            Step("lever_open", LeverOpenV2(SIDE), lane=SIDE, after="reach"),
            Step("home", JointHome(SIDE), lane=SIDE, after="lever_open"),
            Step("settle", hinge.LeafSettle(DOOR), lane="watch", after="home"),
        )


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
