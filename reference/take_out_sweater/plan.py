"""Reference plan for take_out_sweater (ADL-043) v6 STANDING. As of 2026-12-11: E1 + E2 (16.75), work in progress.
Standing chain (baked defaults BAKED_TUNE, stage k13ridge; k13p_stage.py beside this file): lean first (TrunkTo the
trunk part of a trunk+arm hook IK), arm-only hook planned from the MEASURED body, 4-segment pull with trunk-free IK and a
search over the hand's rotation about the bar axis (E2, q ~0.266), lean2, k13p_stage's ridge pinch R then L (L fails: its drag
slides the drawer), then lift / lay / push / home (untested: never reached).
Older docstring (seated):

Reads only info / obs / ctx.kin (plan-time IK, measured cloth vertices from obs extra): no simulator state, no glue.

  1. R: overhand hook behind the drawer's bar, pull the drawer out to Q_OPEN riding the measured slide, let go
     (file_bill / utensils_in_drawer's DrawerHookOpen, R hand).
  2. Both hands: a whole-hand "rake and close" side grip of the folded stack (body fingers, no stand-ins): the hand comes
     down beside the side fold, palm facing the stack, fingers pointing down with the fingertips on the drawer floor just
     outboard of the fold and the thumb over the stack's edge strip; the fingers then curl toward the palm (the tips
     sweep in under / against the fold) while the thumb closes down on the top: the gathered fold is held between the
     curled finger pads and the thumb.
  3. Lift (stage knob TS_STAGE=grasp ends here with a lift test).
Env (dev only): TS_TUNE json of knobs, TS_STAGE (open | grasp | all), TS_SIDES (R | L | RL).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import standbal as SB  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, grip_effort, write  # noqa: E402

ENV = os.environ.get
BAKED_TUNE = {'leanfirst': 1, 'clav_cost': 200, 'relax': False, 'tbox': {'flex': [-1, 20], 'lat': [-8, 8], 'rot': [-15, 15]}, 'q_open': 0.27, 'hook_dz': -0.004, 'settle_max': 1.0, 'pre_gap': 0.007, 'hook_wrot': 0.15, 'free_last': 1, 'xo': 0.195, 'sides': 'RL', 'liftr': [[0, 0.02, 0.05], [0, 0.06, 0.2], [0, 0.08, 0.42]], 'rot': [0, 30, 60], 'lift_hold': 0.2, 'lean2': 1.18, 'T0': 10.0, 'th_search': [0, 20, 40, -20, -40], 'tfree_all': 1, 'seq': 0, 'T_reach_r': 2.5, 'T_drag': 3.0, 'lift_up': 0.28, 'T_lift': 2.5, 'L_after': 'rR_drag', 'tail': 1, 'local_z': 1, 'l_drag': 0.15, 'mlift': [[0, -0.02, 0.05], [0, -0.04, 0.12]], 'mlift2': [[0, 0.0, 0.1, 15], [0, 0.03, 0.2, 35]], 'T_lift2': 2.5, 'unlean': 0.3, 'lay_pts': [[0.33, 1.2], [0.42, 1.12], [0.34, 1.02], [0.26, 0.94], [0.11, 1.05]], 'homeL_after': 'push_out', 'push_q': [0.19, 0.1, 0.06, 0.035], 'T_unlean': 1.8, 'T_ppre': 1.4, 'T_pseg': 0.8, 'lay_lean': 1.3, 'lay2': {'carry': [[0.13, 1.22, -15], [0.24, 1.25, -5], [0.38, 1.28, 10], [0.55, 1.27, 10]], 'yoff': 0.02, 'T_carry': 3.0, 'hold': 0.2, 'T_lay': 2.8, 'yend': 0.42, 'wait': 0.5, 'T_wait': 5.5, 'tidy': [[0, -0.07, 0.15], [0, -0.04, 0.11], [0, -0.03, 0.09]], 'T_tidy': 2.2, 'abs': [[0.48, 0.34, 0.25], [0.44, 0.22, 0.5], [0.405, 0.14, 0.75], [0.39, 0.1, 1.0]], 'pit_end': -35}, 'push_until': 0.0101, 'homeL_via': {}, 'homeL_wvias': [[0, -0.18, 0.02]], 'T_homeL': 3.0, 'ank_lean': 0.03, 'ank_after': 'rR_layA', 'T_ank': 1.5, 'lay_lim': 26, 'T_reach_L': 3.5, 'L_idle': {'mode': 'shoulder', 'off': [0, -0.07, 0]}}   # (v9 env): the earlier defaults + L_idle pendulum with world offset [0,-0.07,0] (idle L arm hangs at the side, clears the opening drawer) + pre_gap 0.007 (hook seats behind the bar with the L arm forward) + lean2 1.18 (L grasp in reach) + lift_up 0.28 + lay abs end y 0.39
TUNE = json.loads(ENV("TS_TUNE", "")) if ENV("TS_TUNE") else dict(BAKED_TUNE)
STAGE = ENV("TS_STAGE", "k13ridge")
SIDES = ENV("TS_SIDES", "RL")


def T_(k, v):
    return type(v)(TUNE.get(k, v))


DRAWER, SW = "drawer", "sweater"
HS = "R"
Q_OPEN = T_("q_open", 0.29)
HOOK_MCP, HOOK_CURL = T_("mcp", 1.0), T_("curl", 0.7)
HOOK = {f"{HS}_{f}_{j}": v for f in ("index", "middle") for j, v in (("mcp_flex", HOOK_MCP), ("curl", HOOK_CURL))}
HOOK.update({f"{HS}_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", T_("rl_mcp", 1.3)), ("curl", T_("rl_curl", 1.4)))})
HOOK.update({f"{HS}_index_mcp_abd": 0.0, f"{HS}_thumb_cmc_flex": 0.0, f"{HS}_thumb_cmc_abd": -0.3,
             f"{HS}_thumb_cmc_opp": 0.0, f"{HS}_thumb_mcp_flex": 0.1, f"{HS}_thumb_ip_flex": 0.1})
HOOK_FINGERS = ("Index", "Middle")
XO = T_("xo", 0.05)             # m along the bar from its centre: the pull IK is clean (<= 3 mm, chest 12 N; xo 0 = 32 mm)
PRE_DZ, PRE_GAP, HOOK_DZ = T_("pre_dz", 0.035), T_("pre_gap", 0.004), T_("hook_dz", -0.004)
PULL_D, LEAD = T_("pull_d", 0.006), T_("lead", 0.03)
T_REACH, T_IN, T_OPEN, T_OUT = T_("t_reach", 1.6), T_("t_in", 0.5), T_("t_open", 2.0), T_("t_out", 0.7)
OUT_GAP, OUT_DZ = T_("out_gap", 0.006), T_("out_dz", 0.05)
PUSH_OVER, PUSH_GAP, T_SHUT = T_("push_over", 0.03), T_("push_gap", 0.016), T_("t_shut", 1.8)

# ---- side grip knobs ----
G_TILT = T_("g_tilt", 20.0)       # deg: fingers' long axis tilted inboard from straight down
G_OUT = T_("g_out", 0.012)        # m: fingertip centroid outboard of the fold's outer x
G_DZ = T_("g_dz", 0.008)          # m: fingertip centroid above the drawer floor at touch-down
G_DY = T_("g_dy", -0.02)          # m: grip centre along y from the stack's centre (toward the person < 0)
G_HOVER = T_("g_hover", 0.07)     # m: hover height above the touch-down pose
G_IN = T_("g_in", 0.02)           # m: wrist moved inboard during the curl
G_DOWN = T_("g_down", 0.004)      # m: wrist moved down during the curl
G_E = T_("g_e", 0.8)              # grip effort in the close
T_DOWN, T_CURL = T_("t_down", 1.8), T_("t_curl", 1.2)
LIFT = T_("lift", 0.15)           # m: lift test height (stage grasp)
T_LIFT = T_("t_lift", 1.5)
OPEN_Q = {"index_mcp_flex": 0.15, "index_curl": 0.15, "middle_mcp_flex": 0.15, "middle_curl": 0.15,
          "ring_mcp_flex": 0.15, "ring_curl": 0.15, "little_mcp_flex": 0.15, "little_curl": 0.15,
          "index_mcp_abd": 0.0, "thumb_cmc_flex": T_("th_flex0", 0.3), "thumb_cmc_abd": T_("th_abd0", 0.6),
          "thumb_cmc_opp": T_("th_opp0", 0.6), "thumb_mcp_flex": 0.1, "thumb_ip_flex": 0.1}
CLOSE_Q = {"index_mcp_flex": T_("c_mcp", 1.3), "index_curl": T_("c_curl", 1.5), "middle_mcp_flex": T_("c_mcp", 1.3),
           "middle_curl": T_("c_curl", 1.5), "ring_mcp_flex": T_("c_mcp", 1.3), "ring_curl": T_("c_curl", 1.5),
           "little_mcp_flex": T_("c_mcp", 1.3), "little_curl": T_("c_curl", 1.5), "index_mcp_abd": 0.0,
           "thumb_cmc_flex": T_("th_flex1", 0.8), "thumb_cmc_abd": T_("th_abd1", 0.4),
           "thumb_cmc_opp": T_("th_opp1", 0.9), "thumb_mcp_flex": T_("th_mcp1", 0.5), "thumb_ip_flex": T_("th_ip1", 0.5)}


def hq(side, q):
    return {f"{side}_{k}": v for k, v in q.items()}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def drawer_q(ctx):
    return float(ctx.obs["extra"].get(f"{DRAWER}_q", 0.0))


def verts(ctx):
    return np.asarray(ctx.obs["extra"]["sweater_verts"], float).reshape(-1, 3)


class Bar:
    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"][DRAWER]
        h, P0 = c["handle"], c["handle_pose0"]
        R0 = quat_R(P0["quat"])
        self.c0 = np.asarray(P0["pos"], float) + R0 @ np.asarray(h["centre_local"], float)
        self.al = unit(R0 @ np.asarray(h["axis_local"], float))
        self.n = unit(R0 @ np.asarray(h["out_local"], float))
        self.axis = unit(c["joint"]["axis_world"])
        self.r = float(h["radius"])

    def at(self, q):
        return self.c0 + q * self.axis


def hook_frame(ctx, hand_q, side=HS, fingers=HOOK_FINGERS):
    k, pre = ctx.kin, ("RightHand" if side == "R" else "LeftHand")
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hand_q)
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    ix, pk = k.body_pose(f"{pre}Index1").p, k.body_pose(f"{pre}Pinky1").p
    f = unit(k.body_pose(f"{pre}Middle1").p - W.p)
    a = unit(pk - ix)
    a = unit(a - f * (a @ f))
    seg = [(k.body_pose(f"{pre}{g}4").p, np.asarray(k.site(f"{pre}{g}End"), float)) for g in fingers]
    d = unit(np.mean([unit(b - a_) for a_, b in seg], 0))
    d = unit(d - a * (a @ d))
    pn = unit(np.cross(d, a)) * (1.0 if side == "R" else -1.0)
    p = np.mean([0.5 * (a_ + b) for a_, b in seg], 0) + 0.0065 * pn
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (p - W.p), W.R.T @ pn, W.R.T @ a


def frame_pose(loc, c, pairs) -> Pose:
    (l1, w1), (l2, w2) = pairs
    A = np.stack([l1, l2, np.cross(l1, l2)], 1)
    B = np.stack([w1, w2, np.cross(w1, w2)], 1)
    U, _, Vt = np.linalg.svd(B @ np.linalg.inv(A))
    R = U @ Vt
    return Pose(np.asarray(c, float) - R @ loc, R)


ROT_TH = [0.0]   # hand rotation about the bar axis (deg; the hook wraps a cylinder, so any angle keeps the hook)


def hook_pose(ctx, q, dz=0.0, gap=0.0):
    bar, (loc, pn_l, a_l) = ctx.blackboard["ts_bar"], ctx.blackboard["ts_hookf"]
    c = bar.at(q) + XO * bar.al + dz * np.array([0.0, 0.0, 1.0]) - (bar.r + gap) * bar.n
    th = math.radians(ROT_TH[0])
    if th:
        n2 = math.cos(th) * bar.n + math.sin(th) * np.cross(bar.al, bar.n)
        c = bar.at(q) + XO * bar.al + dz * np.array([0.0, 0.0, 1.0]) - (bar.r + gap) * n2
        return frame_pose(loc, c, [(pn_l, n2), (a_l, bar.al * (1.0 if HS == "R" else -1.0))])
    return frame_pose(loc, c, [(pn_l, bar.n), (a_l, bar.al * (1.0 if HS == "R" else -1.0))])


def ik_target(goal_fn, hand_q, side=HS, parts=(DRAWER, DRAWER + "_drawer")):
    def f(ctx):
        k = ctx.kin
        G = goal_fn(ctx)
        ko = k.default_keep_outs(ctx.scene, side, grasp=parts, cross_body=True, mounted="geom", containers="exact")
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        sol = k.solve(side, G, keep_out=ko, hand_q=hand_q, iters=200, restarts=True, err="final")
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ik_target", side=side, pos_mm=round(1e3 * sol.pos_err_true_m, 1),
                 rot_deg=round(math.degrees(sol.rot_err_true_rad), 1), pen_mm=round(1e3 * sol.penetration_m, 1))
        return {n: v for n, v in sol.targets.items() if n.startswith(side + "_")}, G, hand_q
    return f


def hand_force(ctx, parts, pre):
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


class DrawerHookOpen(Skill):
    """file_bill's hook pull / push (R hand) on the K2 drawer."""
    name = "drawer_hook_open"

    def __init__(self, side=HS, timeout_s=8.0, q_goal=None, T=None, name=None):
        self.side, self.claims, self.timeout_s = side, (f"{side}_arm", f"{side}_hand"), timeout_s
        self.qg, self.T = (Q_OPEN if q_goal is None else float(q_goal)), (T_OPEN if T is None else float(T))
        self.name = name or self.name
        self.t_expected_end = None

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        drv.wrist_cmd, drv.mode = None, None
        drv.to_wrist(ctx, rebase=True)
        drv.homing = False
        self._ctx = ctx
        self.q0 = drawer_q(ctx)
        self.qc = self.q0
        self.push = self.qg < self.q0
        self.dz, self.gap, self.peak = PRE_DZ, PRE_GAP, 0.0
        W = drv.commanded_wrist(ctx)
        self.e0 = np.asarray(W[0], float) - np.asarray(hook_pose(ctx, self.q0, self.dz, self.gap).p, float)
        self.t0, self.t1, self.t2 = ctx.t, None, None
        self.phase = "in"
        drv.track = _FnTrack(self.wrist_goal)
        self.t_expected_end = ctx.t + T_IN + self.T + T_OUT + 0.5
        ctx.mark(skill=self.name, event="start", e0_mm=np.round(self.e0 * 1e3, 1).tolist(), q0=round(self.q0, 3))

    def wrist_goal(self, t):
        G = hook_pose(self._ctx, self.qc, self.dz, self.gap)
        fade = 1.0 - M.minjerk((t - self.t0) / T_IN)
        return np.asarray(G.p, float) + fade * self.e0, np.asarray(G.R, float)

    def step(self, ctx):
        self._ctx = ctx
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        write(ctx, HOOK)
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        q, t = drawer_q(ctx), ctx.t
        bar = ctx.blackboard["ts_bar"]
        F = hand_force(ctx, (DRAWER, f"{DRAWER}_drawer"), "LeftHand" if self.side == "L" else "RightHand")
        self.peak = max(self.peak, float(F @ bar.axis))
        if self.phase == "in":
            u = M.minjerk((t - self.t0) / T_IN)
            self.dz = PRE_DZ + (HOOK_DZ - PRE_DZ) * u
            if u >= 1.0:
                self.phase, self.t1 = "pull", t
                ctx.mark(skill=self.name, event="hooked", F=np.round(F, 1).tolist(), q=round(q, 3))
        elif self.phase == "pull":
            s = t - self.t1
            self.gap = PRE_GAP + ((PUSH_GAP if self.push else -PULL_D) - PRE_GAP) * M.minjerk(s / 0.3)
            prof = self.q0 + (self.qg - self.q0) * M.minjerk(s / self.T)
            self.qc = max(prof, q - LEAD) if self.push else min(prof, q + LEAD)
            if self.push and s > self.T and q > 0.004:
                self.qc = max(q - LEAD, -PUSH_OVER * M.minjerk((s - self.T) / 0.6))
            if s >= self.T and (abs(q - self.qg) <= (0.004 if self.push else 0.01) or s > self.T + (1.2 if self.push else 0.8)):
                self.phase, self.t2, self.gap2 = "out", t, self.gap
                self.qc = max(q, 0.0) if self.push else max(q, self.qc - PULL_D)
                ctx.mark(skill=self.name, event="opened", q=round(q, 3), peak=round(self.peak, 1), s=round(s, 2))
        elif self.phase == "out":
            u = (t - self.t2) / T_OUT
            self.gap = self.gap2 + ((PRE_GAP if self.push else OUT_GAP) - self.gap2) * M.minjerk(u / 0.35)
            self.dz = HOOK_DZ + (OUT_DZ - HOOK_DZ) * M.minjerk((u - 0.2) / 0.8)
            if u >= 1.0:
                ctx.mark(skill=self.name, event="done", q=round(q, 3))
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        return Status.RUNNING


PULL_TRUNK = bool(T_("pull_trunk", 0))
T_PIN, T_PULL = T_("t_pin", 0.6), T_("t_pull", 2.4)


HOOK_OPEN = dict(HOOK, **{f"{HS}_{f}_{j}": v for f in ("index", "middle", "ring", "little")
                           for j, v in (("mcp_flex", 0.3), ("curl", 0.3))})


def hook_knots(spec, tag, hand=None, trunk_q=None, tfree=False):
    """Joint knots of the hook at (q, dz, gap) triples (q None = the measured slide position), warm-started in a chain:
    plan-time IK with the body / drawer keep-outs, so the pulling arm keeps clear of the chest (the driver's per-tick
    wrist tracking drove the upper arm into the chest at 227 N at q 0.19)."""
    def f(ctx):
        k = ctx.kin
        ko = k.default_keep_outs(ctx.scene, HS, grasp=(DRAWER, DRAWER + "_drawer"), cross_body=True, mounted="geom",
                                 containers="exact")
        out, seed, errs = [], ctx.blackboard.get("ts_hook_seed"), []
        qm = drawer_q(ctx)
        for qv, dzv, gv in spec:
            qv = qm if qv is None else qv
            if LEANFIRST and tfree and TUNE.get("th_search"):
                best = None
                for th in TUNE["th_search"]:
                    ROT_TH[0] = float(th)
                    so = solve_meas(ctx, HS, hook_pose(ctx, qv, dzv, gv), HOOK, ko, seed=seed, iters=200,
                                    restarts=True, w_rot=float(TUNE.get("hook_wrot", 0.5)), trunk_q=trunk_q, trunk=True)
                    if best is None or so.pos_err_true_m < best[1].pos_err_true_m - 1e-4:
                        best = (float(th), so)
                ROT_TH[0], sol = best
                errs.append(("th", best[0]))
                ROT_TH[0] = 0.0 if tag not in ("out",) else ROT_TH[0]
            elif LEANFIRST:
                sol = solve_meas(ctx, HS, hook_pose(ctx, qv, dzv, gv), HOOK, ko, seed=seed, iters=200,
                                 restarts=seed is None, w_rot=float(TUNE.get("hook_wrot", 0.5)), trunk_q=trunk_q, trunk=tfree)
            else:
                sol = FH.solve(ctx, HS, hook_pose(ctx, qv, dzv, gv), HOOK, ko, seed=seed, iters=200,
                               restarts=seed is None, trunk=PULL_TRUNK, w_rot=float(TUNE.get("hook_wrot", 0.5)))
            seed = FH.arm_q(sol, HS, hand or HOOK)
            if not (PULL_TRUNK or tfree):
                seed = {n: v for n, v in seed.items() if n.startswith(HS + "_")}
            out.append(seed)
            errs.append((round(qv, 3), round(1e3 * float(sol.pos_err_true_m), 1), round(1e3 * float(sol.penetration_m), 1)))
        k.sync(ctx.obs["mj_qpos"])
        ctx.blackboard["ts_hook_seed"] = seed
        ctx.mark(skill="ts_hook_plan", tag=tag, err=errs)
        return out
    return f


def open_steps(after):
    qs = [Q_OPEN * u for u in (0.25, 0.5, 0.75)] + [Q_OPEN + 0.005]
    return [
        Step("R_pin", FH.JointPath(HS, hook_knots([(0.0, HOOK_DZ, PRE_GAP), (0.0, HOOK_DZ, -PULL_D)], "pin"), T=T_PIN,
                                   stiff={f"{HS}_arm": 1.0, f"{HS}_hand": 1.0}, name="R_pin",
                                   claims=(f"{HS}_arm", f"{HS}_hand") + (("trunk",) if PULL_TRUNK else ())), lane=HS, after=after),
        Step("R_pull", FH.JointPath(HS, hook_knots([(q, HOOK_DZ, -PULL_D) for q in qs], "pull"), T=T_PULL,
                                    stiff={f"{HS}_arm": 1.0, f"{HS}_hand": 1.0}, name="R_pull", hold_s=0.2,
                                    claims=(f"{HS}_arm", f"{HS}_hand") + (("trunk",) if PULL_TRUNK else ())),
             lane=HS, after="R_pin"),
        Step("R_unhook", FH.JointPath(HS, hook_knots([(None, 0.5 * OUT_DZ, -0.004), (None, OUT_DZ, -0.004)], "out"), T=T_OUT,
                                      name="R_unhook", claims=(f"{HS}_arm", f"{HS}_hand") + (("trunk",) if PULL_TRUNK else ())),
             lane=HS, after="R_pull"),
    ]


# ---- the side grip ----------------------------------------------------------------------------------------------------
def stack_frame(ctx):
    """Measured stack: outer x of each side fold, y centre, floor z, top z."""
    V = verts(ctx)
    return dict(xL=float(V[:, 0].min()), xR=float(V[:, 0].max()), yc=float(np.median(V[:, 1])),
                y0=float(V[:, 1].min()), y1=float(V[:, 1].max()), zf=float(V[:, 2].min()) - 0.003, zt=float(V[:, 2].max()))


G_MODE = T_("g_mode", "fwd")     # fwd: fingers forward-down along the fold, palm facing the stack; down: fingers down
G_PITCH = T_("g_pitch", 35.0)     # deg (fwd): fingers' long axis below horizontal
G_ROLL = T_("g_roll", 40.0)       # deg (fwd): index -> thumb axis above horizontal (thumb over the stack)
G_TY = T_("g_ty", 0.06)           # m (fwd): fingertips this far beyond the stack's y centre


def grip_pose(ctx, side, open_q, dx=0.0, dz=0.0, sf=None):
    """Wrist pose of the open side grip. fwd: the ulnar fingertips (middle..little) G_OUT outboard of the fold and G_DZ
    over the drawer floor, fingers forward-down (G_PITCH), index -> thumb axis toward inboard-up (G_ROLL): the little /
    ring fingers lie beside the fold, the thumb over the stack's edge strip. down: fingers down (G_TILT inboard)."""
    sf = sf or ctx.blackboard["ts_sf"]
    sgn = 1.0 if side == "R" else -1.0            # +1: the right fold (outboard = +x)
    hg = FH.HandGeo(ctx, side, open_q)
    xo = sf["xR"] if side == "R" else sf["xL"]
    if G_MODE == "fwd":
        tips = np.mean([hg.tip[f] for f in ("middle", "ring", "little")], 0)
        pt, rl = math.radians(G_PITCH), math.radians(G_ROLL if side == "R" else TUNE.get("g_roll_L", G_ROLL))
        d_f = np.array([0.0, math.cos(pt), -math.sin(pt)])
        inb = np.array([-sgn * math.cos(rl), 0.0, math.sin(rl)])
        yt = sf["yc"] + G_TY
    else:
        tips = np.mean([hg.tip[f] for f in ("index", "middle", "ring")], 0)
        th = math.radians(G_TILT)
        d_f = np.array([-sgn * math.sin(th), 0.0, -math.cos(th)])
        inb = unit(np.array([-sgn * math.cos(th), 0.0, math.sin(th)]))
        yt = sf["yc"] + G_DY
    R = FH.align(hg.fingers_dir(), d_f, hg.axis("index", "thumb"), inb)
    tgt = np.array([xo + sgn * G_OUT - sgn * dx, yt, sf["zf"] + G_DZ + dz])
    return Pose(tgt - R @ tips, R)


def grip_knots(side):
    def f(ctx):
        sf = ctx.blackboard["ts_sf"] = stack_frame(ctx)
        oq, cq = hq(side, OPEN_Q), hq(side, CLOSE_Q)
        ko = FH.keep_outs(ctx, side, table=True)
        P_h = grip_pose(ctx, side, oq, dz=G_HOVER, sf=sf)
        P_d = grip_pose(ctx, side, oq, sf=sf)
        P_c = grip_pose(ctx, side, oq, dx=G_IN, dz=-G_DOWN, sf=sf)
        P_v = Pose(P_h.p + np.asarray(TUNE.get("g_via", (0.0, -0.08, 0.12)), float), P_h.R)   # over the drawer front
        out, seed, errs = [], None, []
        seq = [(P_v, oq), (P_h, oq), (P_d, oq)]
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k._fk()
        W = k.wrist(side)
        if float(W.p[2]) > 0.76:                      # a hand above the table (R after the drawer): straight up first
            seq.insert(0, (Pose(np.asarray(W.p, float) + np.array([0.0, 0.0, 0.08]), np.asarray(W.R, float).copy()), oq))
        for P, q in seq:
            sol = FH.solve(ctx, side, P, q, ko, seed=seed, iters=200, restarts=seed is None)
            seed = FH.arm_q(sol, side, q)
            out.append(seed)
            errs.append((round(1e3 * float(sol.pos_err_true_m), 1), round(math.degrees(sol.rot_err_true_rad), 1)))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ctx.blackboard[f"ts_grip_{side}"] = (P_c, cq, seed)
        ctx.mark(skill="ts_grip_plan", side=side, sf={k: round(v, 4) for k, v in sf.items()}, err=errs,
                 tgt=np.round(P_d.p, 3).tolist())
        return out
    return f


def curl_knots(side):
    def f(ctx):
        P_c, cq, seed = ctx.blackboard[f"ts_grip_{side}"]
        ko = FH.keep_outs(ctx, side, table=True)
        oq = hq(side, OPEN_Q)
        sol = FH.solve(ctx, side, P_c, oq, ko, seed=seed, iters=150, restarts=False)
        q = FH.arm_q(sol, side, cq)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ts_curl_plan", side=side, err_mm=round(1e3 * float(sol.pos_err_true_m), 1))
        return [q]
    return f


def lift_knots(side, dz, dy=0.0):
    """Arm-only knot: the current commanded wrist moved by (0, dy, dz), hand unchanged (IK from the current command)."""
    def f(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k._fk()
        W = k.wrist(side)
        P = Pose(np.asarray(W.p, float) + np.array([0.0, dy, dz]), np.asarray(W.R, float).copy())
        hand = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in FH.hand_names(ctx.info, side)}
        ko = FH.keep_outs(ctx, side, table=True)
        sol = FH.solve(ctx, side, P, hand, ko, iters=150, restarts=False)
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ts_lift_plan", side=side, err_mm=round(1e3 * float(sol.pos_err_true_m), 1))
        return [FH.arm_q(sol, side)]
    return f


class Logger(Skill):
    """Diagnostics only: per-digit / palm contact force on the sweater for both hands, cloth stats, every DT s."""
    name = "ts_log"

    def __init__(self, dt=0.1):
        self.dt, self.claims, self.next = dt, (), 0.0
        self.t_expected_end = None

    def start(self, ctx):
        self.V0 = verts(ctx)

    def step(self, ctx):
        if ctx.t + 1e-9 < self.next:
            return Status.RUNNING
        self.next = ctx.t + self.dt
        V = verts(ctx)
        rec = {"q": round(drawer_q(ctx), 3)}
        for s in "RL":
            fs = [round(FH.link_force(ctx, s, SW, finger=f), 1) for f in ("thumb", "index", "middle", "ring", "little")]
            rec[s] = fs + [round(FH.link_force(ctx, s, SW, palm=True), 1)]
        zf = float(self.V0[:, 2].min())
        rec["n_up3"] = int((V[:, 2] > zf + 0.03).sum())
        rec["frac_top"] = round(float((V[:, 2] > 0.91).mean()), 3)
        rec["zmax"] = round(float(V[:, 2].max()), 3)
        rec["xr"] = [round(float(V[:, 0].min()), 3), round(float(V[:, 0].max()), 3)]
        rec["dxy"] = [round(float(v), 3) for v in (V[:, :2] - self.V0[:, :2]).mean(0)]
        rec["n_out"] = int((V[:, 2] > 0.90).sum())
        rec["zmin"] = round(float(V[:, 2].min()), 3)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k._fk()
        for s in SIDES:
            th, fp = pads_world(ctx, s)
            near = np.zeros(len(V), bool)
            for p in fp:
                near |= seg_dist(V, th, p) < 0.02
            over = np.zeros(len(V), bool)       # cloth lying over a finger pad (within 2.5 cm in plan, above the pad)
            for p in fp:
                over |= (np.linalg.norm(V[:, :2] - p[:2], axis=1) < 0.025) & (V[:, 2] > p[2])
            under_th = (np.linalg.norm(V[:, :2] - th[:2], axis=1) < 0.025) & (V[:, 2] < th[2])
            rec["cap" + s] = [int(near.sum()), int(over.sum()), int(under_th.sum()),
                              round(float(min(np.linalg.norm(th - p) for p in fp)), 3),
                              round(float(th[2] - zf), 3), round(float(min(p[2] for p in fp) - zf), 3)]
            pre = "Right" if s == "R" else "Left"
            rec["Fd" + s] = round(sum(float(c["force"]) for c in ctx.obs["contacts"] for a, b in ((c["a"], c["b"]), (c["b"], c["a"]))
                                      if a.startswith(pre) and "Leg" not in a and "Foot" not in a and "Toe" not in a
                                      and b in (DRAWER, DRAWER + "_drawer", DRAWER + "_mount", "table")), 1)
        ctx.mark(skill="ts_log", **rec)
        return Status.RUNNING


def grip_steps(side, after):
    e = {f"{side}_{f}": G_E for f in ("thumb", "index", "middle", "ring", "little")}
    return [
        Step(f"{side}_down", FH.JointPath(side, grip_knots(side), T=T_DOWN, name=f"{side}_down"), lane=side, after=after),
        Step(f"{side}_curl", FH.JointPath(side, curl_knots(side), T=T_CURL, efforts=e, stiff={f"{side}_hand": 1.0},
                                          name=f"{side}_curl", hold_s=0.3), lane=side, after=f"{side}_down"),
    ]


def ik_scan(ctx):
    """Plan-time only (TS_STAGE=scan): IK error of the open grip pose (hover / touch-down / curled) per side over a grid
    of pitch / roll; marks one line per combination."""
    global G_PITCH, G_ROLL
    sf = ctx.blackboard["ts_sf"] = stack_frame(ctx)
    ctx.mark(skill="ts_scan_sf", sf={k: round(v, 4) for k, v in sf.items()}, q=round(drawer_q(ctx), 3))
    for side in SIDES:
        oq = hq(side, OPEN_Q)
        ko = FH.keep_outs(ctx, side, table=True)
        for pt in TUNE.get("scan_pitch", (20.0, 35.0, 50.0)):
            for rl in TUNE.get("scan_roll", (20.0, 40.0, 60.0)):
                G_PITCH, G_ROLL = pt, rl
                errs, seed = [], None
                for dz in (G_HOVER, 0.0):
                    sol = FH.solve(ctx, side, grip_pose(ctx, side, oq, dz=dz, sf=sf), oq, ko, seed=seed, iters=200,
                                   restarts=seed is None)
                    seed = FH.arm_q(sol, side, oq)
                    errs.append((round(1e3 * float(sol.pos_err_true_m), 1), round(math.degrees(sol.rot_err_true_rad), 1),
                                 round(1e3 * float(sol.penetration_m), 1)))
                ctx.mark(skill="ts_scan", side=side, pitch=pt, roll=rl, err=errs)
    ctx.kin.sync(ctx.obs["mj_qpos"])


# ---- gather probe (TS_STAGE=gather): one hand (or both), over the drawer walls, thumb pin + finger sweep ---------
D_MARGIN = T_("d_margin", 0.008)
HOVER2 = T_("hover2", 0.16)
S_MCP, S_CURL = T_("s_mcp", 1.2), T_("s_curl", 0.3)       # sweep: fingers swing about the knuckles, kept straight
Q_MCP, Q_CURL = T_("q_mcp", 1.3), T_("q_curl", 0.9)       # squeeze
T_VIA, T_PINCH, T_SWEEP, T_SQ, HOLD_LIFT = T_("t_via", 1.6), T_("t_pinch", 0.5), T_("t_sweep", 1.0), T_("t_sq", 0.6), T_("hold_lift", 2.0)
PIN_FIRST = T_("pin_first", 1)
FNG = ("index", "middle", "ring", "little")
THUMB_J = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def hand_post(side, mcp, curl, thumb_closed):
    q = dict(OPEN_Q)
    for f in FNG:
        q[f + "_mcp_flex"], q[f + "_curl"] = mcp, curl
    if thumb_closed:
        q.update({j: CLOSE_Q[j] for j in THUMB_J})
    return hq(side, q)


def drawer_boxes(ctx):
    """The moving drawer box at the measured slide + the cabinet top, as IK keep-outs (the planner's own keep-outs do
    not include them). Dimensions: the K2 drawer of this scene (constants: mount pos, params)."""
    c = ctx.info["constants"]["objects"][DRAWER]
    m = np.asarray(c["mount"]["pos"], float)
    y0, zc, G = m[1] - drawer_q(ctx), m[2] + 0.08, ("upper", "forearm", "hand", "fingers")
    return [((m[0], y0 - 0.03, zc), (0.276, 0.03, 0.076), G, D_MARGIN, "dr_front"),
            ((m[0] - 0.2463, y0 + 0.1825, zc), (0.006, 0.1825, 0.06), G, D_MARGIN, "dr_side_l"),
            ((m[0] + 0.2463, y0 + 0.1825, zc), (0.006, 0.1825, 0.06), G, D_MARGIN, "dr_side_r"),
            ((m[0], m[1] + 0.2, m[2] + 0.1525), (0.28, 0.2, 0.0075), G, D_MARGIN, "cab_top")]


def gather_plan(ctx, side):
    """Plan once per side: wrist poses (hover / mid / touch-down / swept) with the drawer box keep-outs; marks the IK
    errors and where every digit sits relative to the fold (x outboard of the fold, z over the floor) per posture."""
    key = f"ts_gp_{side}"
    if key in ctx.blackboard:
        return ctx.blackboard[key]
    sf = ctx.blackboard["ts_sf"] = stack_frame(ctx)
    sgn = 1.0 if side == "R" else -1.0
    oq = hand_post(side, 0.15, 0.15, False)
    posts = {"open": oq, "pin": hand_post(side, 0.15, 0.15, True), "sweep": hand_post(side, S_MCP, S_CURL, True),
             "squeeze": hand_post(side, Q_MCP, Q_CURL, True)}
    ko = FH.keep_outs(ctx, side, table=True, boxes=drawer_boxes(ctx))
    global G_PITCH
    P = {"down": grip_pose(ctx, side, oq, sf=sf), "swept": grip_pose(ctx, side, oq, dx=G_IN, dz=-G_DOWN, sf=sf)}
    pt0 = G_PITCH                                     # the hand levels out as it rises (a fixed-pitch hover is out of reach)
    G_PITCH = T_("pitch_mid", 12.0)
    P["mid"] = grip_pose(ctx, side, oq, dz=0.5 * HOVER2, sf=sf)
    G_PITCH = T_("pitch_hover", 0.0)
    P["hover"] = grip_pose(ctx, side, oq, dz=HOVER2, sf=sf)
    G_PITCH = pt0
    sol, seed, errs = {}, None, {}
    for n in ("down", "swept", "mid", "hover"):       # chained from the touch-down solution: one arm branch
        if n == "mid":
            seed = sol["down"]
        s = FH.solve(ctx, side, P[n], oq, ko, seed=seed, iters=250, restarts=seed is None)
        seed = FH.arm_q(s, side, oq)
        sol[n] = seed
        errs[n] = (round(1e3 * float(s.pos_err_true_m), 1), round(math.degrees(s.rot_err_true_rad), 1),
                   round(1e3 * float(s.penetration_m), 1))
    geo = {}
    xo = sf["xR"] if side == "R" else sf["xL"]
    for n, q in posts.items():
        hg = FH.HandGeo(ctx, side, q)
        pts = dict({"th": hg.pad["thumb"]}, **{f[:2]: hg.tip[f] for f in FNG})
        geo[n] = {a: [round(float(v), 3) for v in ((P["down"].p + P["down"].R @ l) - np.array([xo, sf["yc"], sf["zf"]])) * np.array([sgn, 1, 1])]
                  for a, l in pts.items()}
    if STAGE == "geo" and TUNE.get("thumb_scan"):
        rows = []
        for fl in (0.0, 0.4, 0.8, 1.2):
            for ab in (-0.3, 0.2, 0.6, 1.0):
                for op in (0.0, 0.6, 1.2):
                    for mi in (0.2, 0.7):
                        q = dict(OPEN_Q, thumb_cmc_flex=fl, thumb_cmc_abd=ab, thumb_cmc_opp=op, thumb_mcp_flex=mi, thumb_ip_flex=mi)
                        l = FH.HandGeo(ctx, side, hq(side, q)).pad["thumb"]
                        w = ((P["down"].p + P["down"].R @ l) - np.array([xo, sf["yc"], sf["zf"]])) * np.array([sgn, 1, 1])
                        rows.append([fl, ab, op, mi] + [round(float(v), 3) for v in w])
        ctx.mark(skill="ts_thumb_scan", side=side, rows=rows)
    if STAGE in ("tent", "geo"):                      # the rise after the inboard push, same levelling as the approach
        G_PITCH = T_("pitch_mid", 12.0)
        P["mid_in"] = grip_pose(ctx, side, oq, dx=G_IN, dz=0.5 * HOVER2, sf=sf)
        G_PITCH = T_("pitch_hover", 0.0)
        P["hover_in"] = grip_pose(ctx, side, oq, dx=G_IN, dz=HOVER2, sf=sf)
        G_PITCH = pt0
        seed = sol["swept"]
        for n in ("mid_in", "hover_in"):
            s = FH.solve(ctx, side, P[n], oq, ko, seed=seed, iters=250, restarts=False)
            seed = FH.arm_q(s, side, oq)
            sol[n] = seed
            errs[n] = (round(1e3 * float(s.pos_err_true_m), 1), round(math.degrees(s.rot_err_true_rad), 1),
                       round(1e3 * float(s.penetration_m), 1))
    if STAGE == "geo" and TUNE.get("ko_diag"):
        global G_ROLL, G_TY
        rows, r0, ty0 = [], G_ROLL, G_TY
        for kw in ({}, {"other_arm": False}, {"cross_body": False}, {"body": False}, {"boxes": False}):
            for G_ROLL in TUNE.get("diag_rolls", [r0]):
                for G_TY in TUNE.get("diag_tys", [ty0]):
                    for trunk in (False, True):
                        k2 = dict(kw)
                        bx = drawer_boxes(ctx) if k2.pop("boxes", True) else ()
                        ko2 = FH.keep_outs(ctx, side, table=True, boxes=bx, **k2)
                        for nm, dz_, pch in (("hover", HOVER2, 0.0), ("down", 0.0, pt0)):
                            G_PITCH = pch
                            s = FH.solve(ctx, side, grip_pose(ctx, side, oq, dz=dz_, sf=sf), oq, ko2, iters=250, restarts=True, trunk=trunk)
                            rows.append([str(kw), G_ROLL, G_TY, trunk, nm, round(1e3 * float(s.pos_err_true_m), 1), round(1e3 * float(s.penetration_m), 1)])
        G_ROLL, G_TY, G_PITCH = r0, ty0, pt0
        ctx.mark(skill="ts_ko_diag", side=side, rows=rows)
    if STAGE in ("tent", "geo") and T_("cont", 1):     # continuation from the hover down (the down-first solve is fragile)
        def pose_u(u, dx):
            global G_PITCH
            G_PITCH = pt0 + u * (T_("pitch_hover", 0.0) - pt0)
            try:
                return grip_pose(ctx, side, oq, dx=dx, dz=u * HOVER2 - (G_DOWN if dx else 0.0), sf=sf)
            finally:
                G_PITCH = pt0
        def run(us, dx, seed, first_restarts):
            out, worst = [], 0.0
            for i, u in enumerate(us):
                s = FH.solve(ctx, side, pose_u(u, dx), oq, ko, seed=seed, iters=250, restarts=(first_restarts and i == 0))
                seed = FH.arm_q(s, side, oq)
                out.append((seed, (round(1e3 * float(s.pos_err_true_m), 1), round(math.degrees(s.rot_err_true_rad), 1),
                                   round(1e3 * float(s.penetration_m), 1))))
                worst = max(worst, out[-1][1][0])
            return out, worst
        US = [1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0]
        best = None
        for seed0 in (None, sol["hover"], sol["down"]):
            dn, w = run(US if seed0 is not sol["down"] else US[::-1], 0.0, seed0, seed0 is None)
            if seed0 is sol["down"]:
                dn = dn[::-1]
            if best is None or w < best[1]:
                best = (dn, w)
            if w < 3.0:
                break
        dn = best[0]
        nin = max(1, int(round(G_IN / 0.0125)))
        ins, seed = [], dn[-1][0]
        for i in range(1, nin + 1):
            r, _ = run([0.0], G_IN * i / nin, seed, False)
            seed = r[0][0]
            ins.append(r[0])
        up, _ = run(US[::-1][1:], G_IN, seed, False)
        P.update(hover=pose_u(1.0, 0.0), mid=pose_u(0.5, 0.0), down=pose_u(0.0, 0.0), swept=pose_u(0.0, G_IN),
                 mid_in=pose_u(0.5, G_IN), hover_in=pose_u(1.0, G_IN))
        for n, (q, e_) in (("hover", dn[0]), ("mid", dn[4]), ("down", dn[8]), ("swept", ins[-1]), ("mid_in", up[3]), ("hover_in", up[7])):
            sol[n], errs[n] = q, e_
        sol["path_dn"], sol["path_in"], sol["path_up"] = [q for q, _ in dn], [q for q, _ in ins], [q for q, _ in up]
        errs["worst"] = [max(e_[0] for _, e_ in x) for x in (dn, ins, up)]
    ctx.kin.sync(ctx.obs["mj_qpos"])
    ctx.mark(skill="ts_gather_plan", side=side, sf={k: round(v, 3) for k, v in sf.items()}, err=errs, geo=geo,
             wrist=np.round(P["down"].p, 3).tolist())
    ctx.blackboard[key] = (sol, posts, P)
    return ctx.blackboard[key]


def gather_target(side):
    def f(ctx):
        sol, posts, P = gather_plan(ctx, side)
        return {n: v for n, v in sol["hover"].items() if n.startswith(side + "_") and n not in posts["open"]}, P["hover"], posts["open"]
    return f


def gather_steps(side, after, lap):
    e = {f"{side}_{f}": G_E for f in ("thumb",) + FNG}
    e0 = dict(e, **{f"{side}_thumb": T_("th_e", 0.15)})      # light thumb while pinning / sweeping
    S = lambda n: f"{side}_{n}"
    kn = lambda *names: (lambda ctx: [gather_plan(ctx, side)[0][n] for n in names])
    post = lambda n: (lambda ctx: gather_plan(ctx, side)[1][n])
    st = []
    if lap:
        st.append(Step(S("via"), JP.JointPathReach(side, gather_target(side), T=T_VIA, pre=(0.0, -0.03, 0.03),
                                                   hand_window=(0.2, 0.8)), lane=side, after=after))
        st.append(Step(S("down"), FH.JointPath(side, kn("mid", "down"), T=T_DOWN, name=S("down")), lane=side, after=S("via")))
    else:
        st.append(Step(S("down"), FH.JointPath(side, kn("hover", "mid", "down"), T=T_VIA + T_DOWN, name=S("down")),
                       lane=side, after=after))
    prev = S("down")
    if PIN_FIRST:
        st.append(Step(S("pin"), FH.JointPath(side, lambda ctx: [post("pin")(ctx)], T=T_PINCH, efforts=e0, stiff={f"{side}_hand": 1.0}, name=S("pin"), hold_s=0.2), lane=side, after=prev))
        prev = S("pin")

    def sweep(ctx):
        sol, posts, P = gather_plan(ctx, side)
        return [dict(sol["swept"], **posts["sweep"])]
    st.append(Step(S("sweep"), FH.JointPath(side, sweep, T=T_SWEEP, efforts=e0, stiff={f"{side}_hand": 1.0}, name=S("sweep"),
                                            hold_s=0.2), lane=side, after=prev))

    def squeeze(ctx):
        sol, posts, P = gather_plan(ctx, side)
        return [dict(sol["swept"], **posts["squeeze"])]
    st.append(Step(S("sq"), FH.JointPath(side, squeeze, T=T_SQ, efforts=e, stiff={f"{side}_hand": 1.0}, name=S("sq"),
                                         hold_s=0.3), lane=side, after=S("sweep")))
    if LIFT > 0:
        st.append(Step(S("lift"), FH.JointPath(side, lift_knots(side, LIFT), T=T_LIFT, efforts=e, stiff={f"{side}_hand": 1.0},
                                               name=S("lift"), hold_s=HOLD_LIFT), lane=side, after=S("sq")))
    return st


# ---- two-sided tent (TS_STAGE=tent): both finger rows on opposite creases push inboard, then close and lift --------
T_PUSH, T_CLOSE = T_("t_push", 1.5), T_("t_close", 1.0)
C_MCP, C_CURL = T_("cl_mcp", 1.2), T_("cl_curl", 0.3)     # close: fingers swing inboard about the knuckles
P_MCP, P_CURL = T_("p_mcp", 0.15), T_("p_curl", 0.15)     # finger posture during the push
TH_CLOSE_WITH = T_("th_with", 1)                          # 1: thumb closes with the fingers; 0: in the squeeze only


def _flag(n):
    def f(ctx):
        ctx.blackboard["ts_f_" + n] = True
        return True
    return f


def _got(*ns):
    return lambda ctx: all(ctx.blackboard.get("ts_f_" + n) for n in ns)


def tent_steps(side, after, lap):
    e = {f"{side}_{f}": G_E for f in ("thumb",) + FNG}
    e0 = dict(e, **{f"{side}_thumb": T_("th_e", 0.15)})
    S = lambda n: f"{side}_{n}"
    hk = {"stiff": {f"{side}_hand": 1.0, f"{side}_arm": 1.0}}
    def kn(*names, post=None):
        def f(ctx):
            sol, posts, P = gather_plan(ctx, side)
            hp = {} if post is None else hand_post(side, *post)
            return [dict(sol[n], **hp) for n in names]
        return f
    st = []
    if lap:
        st.append(Step(S("via"), JP.JointPathReach(side, gather_target(side), T=T_VIA, pre=(0.0, T_("via_py", -0.03), T_("via_pz", 0.03)),
                                                   hand_window=(0.2, 0.8)), lane=side, after=after))
        st.append(Step(S("down"), FH.JointPath(side, kn("mid", "down"), T=T_DOWN, name=S("down")), lane=side, after=S("via"),
                       expect=_flag(S("down"))))
    else:
        st.append(Step(S("down"), FH.JointPath(side, kn("hover", "mid", "down"), T=T_VIA + T_DOWN, name=S("down")),
                       lane=side, after=after, expect=_flag(S("down"))))
    both = _got(*[f"{s}_down" for s in SIDES])
    st.append(Step(S("push"), FH.JointPath(side, kn("swept", post=(P_MCP, P_CURL, False)), T=T_PUSH, efforts=e0, name=S("push"),
                                           hold_s=0.3, **hk), lane=side, after=S("down"), when=both))
    st.append(Step(S("close"), FH.JointPath(side, kn("swept", post=(C_MCP, C_CURL, bool(TH_CLOSE_WITH))), T=T_CLOSE, efforts=e0,
                                            name=S("close"), hold_s=0.2, **hk), lane=side, after=S("push")))
    st.append(Step(S("sq"), FH.JointPath(side, kn("swept", post=(Q_MCP, Q_CURL, True)), T=T_SQ, efforts=e, name=S("sq"),
                                         hold_s=0.3, **hk), lane=side, after=S("close")))
    if LIFT > 0:
        st.append(Step(S("lift"), FH.JointPath(side, kn("mid_in", "hover_in", post=(Q_MCP, Q_CURL, True)), T=T_LIFT, efforts=e,
                                               name=S("lift"), hold_s=HOLD_LIFT, **hk), lane=side, after=S("sq")))
    return st


def pads_world(ctx, side):
    k, S = ctx.kin, ("RightHand" if side == "R" else "LeftHand")
    th = np.asarray(k.body_pose(f"{S}Thumb3_pad").p, float).copy()
    fp = [np.asarray(k.body_pose(f"{S}{b}4_pad").p, float).copy() for b in ("Index", "Middle", "Ring", "Pinky")]
    return th, fp


def seg_dist(V, a, b):
    ab = b - a
    u = np.clip(((V - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(V - (a + u[:, None] * ab), axis=1)


# ---- lean first, then the arm hook planned from the MEASURED posture ---------------------------------------------
LEANFIRST = bool(T_("leanfirst", 0))
TRUNK_P = ("Spine", "Chest")
BODY_SKIP = ("Spine", "Chest", "Neck", "Head", "R_hip", "R_knee", "R_ankle", "R_toe", "L_hip", "L_knee", "L_ankle", "L_toe")
FREE_LAST = bool(T_("free_last", 0))
T_LEAN, LEAN_SCALE, LEAN_ADD = T_("t_lean", 2.0), T_("lean_scale", 1.0), T_("lean_add", 0.0)


def tnames(ctx):
    return [n for n in ctx.info["actuator_names"] if n.startswith(TRUNK_P)]


def tsum(q, names):
    return {a: round(sum(math.degrees(q[n]) for n in names if n.endswith(a)), 1) for a in ("flex", "lat", "rot")}


def trunk_meas(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    return {n: float(k.d.qpos[k.m.joint(n).qposadr[0]]) for n in tnames(ctx)}


def trunk_cmd(ctx):
    return {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in tnames(ctx)}


def solve_meas(ctx, side, pose, hand_q, ko, seed=None, iters=200, restarts=None, w_rot=0.5, trunk_q=None, trunk=False):
    """Arm-only IK on the MEASURED body (root, legs, trunk, neck as synced); the arms at their command / the seed;
    trunk_q: the trunk joints set to this (the segment-end command of a concurrent trunk ramp)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets, skip=BODY_SKIP)
    if trunk_q:
        k.set_commanded(trunk_q)
    if seed:
        k.set_commanded({n: v for n, v in seed.items() if n.startswith(side + "_") or (trunk and n.startswith(TRUNK_P))})
    return k.solve(side, pose, trunk=trunk, keep_out=ko, hand_q=hand_q, iters=iters, restarts=restarts, err="final",
                   w_rot=w_rot)


class Settle(Skill):
    """Wait (no claims) until the measured trunk flex sum is still (< vtol deg/s for 0.2 s), tmin..tmax s; logs cmd vs meas."""
    def __init__(self, tmin=0.4, tmax=1.5, vtol=4.0, name="settle"):
        self.tmin, self.tmax, self.vtol, self.name, self.claims = tmin, tmax, vtol, name, ()
        self.t_expected_end = None

    def start(self, ctx):
        self.t0, self.prev, self.quiet = ctx.t, None, 0.0

    def step(self, ctx):
        names = tnames(ctx)
        m = tsum(trunk_meas(ctx), names)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        if self.prev is not None:
            dt = max(ctx.t - self.prev[0], 1e-3)
            v = max(abs(m[a] - self.prev[1][a]) for a in m) / dt
            self.quiet = self.quiet + dt if v < self.vtol else 0.0
        self.prev = (ctx.t, m)
        s = ctx.t - self.t0
        ry = float(np.asarray(ctx.obs["mj_qpos"], float)[1])
        if getattr(self, "ry", None) is not None:
            dt = max(ctx.t - self.ry[0], 1e-3)
            if abs(ry - self.ry[1]) / dt > T_("root_vtol", 0.006):
                self.quiet = 0.0
        self.ry = (ctx.t, ry)
        if (s >= self.tmin and self.quiet >= T_("quiet_s", 0.3)) or s >= self.tmax:
            ctx.mark(skill=self.name, event="settled", s=round(s, 2), planned=ctx.blackboard.get("ts_lean_sum"),
                     cmd=tsum(trunk_cmd(ctx), names), meas=m)
            return Status.DONE
        return Status.RUNNING


class TMon(Skill):
    """Diagnostics: trunk cmd vs meas sums, R index / middle tips vs the bar, drawer q, stance margin, every dt s."""
    def __init__(self, dt=0.25):
        self.dt, self.next, self.name, self.claims = dt, 0.0, "ts_tmon", ()
        self.t_expected_end = None

    def start(self, ctx):
        pass

    def step(self, ctx):
        if ctx.t + 1e-9 < self.next:
            return Status.RUNNING
        self.next = ctx.t + self.dt
        names = tnames(ctx)
        m = tsum(trunk_meas(ctx), names)
        k = ctx.kin
        tips = [np.round(np.asarray(k.site(f"RightHand{g}End"), float), 3).tolist() for g in ("Index", "Middle")]
        bar = ctx.blackboard["ts_bar"].at(drawer_q(ctx)) + XO * ctx.blackboard["ts_bar"].al
        ex = ctx.obs["extra"]
        ctx.mark(skill="ts_tmon", cmd=tsum(trunk_cmd(ctx), names), meas=m, tips=tips, bar=np.round(bar, 3).tolist(),
                 q=round(drawer_q(ctx), 3), margin=round(1e3 * float(ex.get("stance_margin", float("nan"))), 0))
        return Status.RUNNING


def lean_plan(ctx):
    """Plan time: trunk + arm IK of the hook pin pose (trunk box); returns the trunk part (scaled / offset) + the arm seed."""
    ko = ctx.kin.default_keep_outs(ctx.scene, HS, grasp=(DRAWER, DRAWER + "_drawer"), cross_body=True, mounted="geom",
                                   containers="exact")
    sol = FH.solve(ctx, HS, hook_pose(ctx, 0.0, HOOK_DZ, PRE_GAP), HOOK, ko, iters=200, restarts=True, trunk=True,
                   w_rot=float(TUNE.get("hook_wrot", 0.5)))
    names = tnames(ctx)
    q = {n: float(sol.targets[n]) * LEAN_SCALE + (math.radians(LEAN_ADD) if n.endswith("_flex") else 0.0) for n in names}
    ctx.kin.sync(ctx.obs["mj_qpos"])
    ctx.blackboard["ts_lean_q"] = q
    ctx.blackboard["ts_lean_sum"] = tsum(q, names)
    ctx.mark(skill="ts_lean_plan", err_mm=round(1e3 * float(sol.pos_err_true_m), 1), lean=tsum(q, names),
             per_joint={n: round(math.degrees(v), 1) for n, v in q.items()})
    return q


def pre_knots(spec, tag):
    """Arm-only knots with the trunk at the PLANNED lean (plan time / step start), for the approach during the lean."""
    def f(ctx):
        ko = ctx.kin.default_keep_outs(ctx.scene, HS, grasp=(DRAWER, DRAWER + "_drawer"), cross_body=True,
                                       mounted="geom", containers="exact")
        seed, out, errs = dict(ctx.blackboard["ts_lean_q"]), [], []
        for qv, dzv, gv in spec:
            sol = FH.solve(ctx, HS, hook_pose(ctx, qv, dzv, gv), HOOK, ko, seed=seed, iters=200, restarts=len(out) == 0,
                           trunk=False, w_rot=float(TUNE.get("hook_wrot", 0.5)))
            seed = dict(FH.arm_q(sol, HS, HOOK), **ctx.blackboard["ts_lean_q"])
            out.append({n: v for n, v in seed.items() if n.startswith(HS + "_")})
            errs.append(round(1e3 * float(sol.pos_err_true_m), 1))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ts_pre_plan", tag=tag, err=errs)
        return out
    return f


def lean_steps(ctx):
    lean_plan(ctx)
    cl = (f"{HS}_arm", f"{HS}_hand")
    return [Step("tmon", TMon(), lane="tmon"),
            Step("lean", SB.TrunkTo(ctx.blackboard["ts_lean_q"], T=T_LEAN, name="lean"), lane="trunk"),
            Step("R_pre", FH.JointPath(HS, pre_knots([(0.0, T_("pre_up", 0.10), -T_("pre_fwd", 0.06))], "pre"), T=T_LEAN,
                                       name="R_pre", claims=cl), lane=HS),
            Step("settle", Settle(tmax=T_("settle_max", 1.5)), lane="settle", after="lean"),
            Step("R_over", FH.JointPath(HS, hook_knots([(0.0, PRE_DZ, PRE_GAP)], "over"), T=T_("t_over", 0.7),
                                        name="R_over", claims=cl, stiff={f"{HS}_arm": 1.0, f"{HS}_hand": 1.0}),
                 lane=HS, after="settle")] + lean_open_steps("R_over")


def lean_open_steps(after):
    cl = (f"{HS}_arm", f"{HS}_hand")
    st = {f"{HS}_arm": 1.0, f"{HS}_hand": 1.0}
    out = [Step("R_pin", FH.JointPath(HS, hook_knots([(0.0, HOOK_DZ, PRE_GAP), (0.0, HOOK_DZ, -PULL_D)], "pin"), T=T_PIN,
                                      stiff=st, name="R_pin", claims=cl), lane=HS, after=after)]
    n, prev = int(T_("n_seg", 4)), "R_pin"
    end = T_("lean_end", 0.1)
    for i in range(1, n + 1):
        u = i / n
        def qt(ctx, u=u):
            q0 = ctx.blackboard["ts_lean_q"]
            return {k_: v_ * (1.0 - u * (1.0 - end)) for k_, v_ in q0.items()}
        class _K:
            def __init__(self, u):
                self.u = u
            def __call__(self, ctx):
                tq = qt(ctx, self.u)
                return hook_knots([((Q_OPEN + 0.005) * self.u, HOOK_DZ, -PULL_D)], f"pull{i}", trunk_q=tq)(ctx)
        if FREE_LAST and (i == n or T_("tfree_all", 0)):
            out.append(Step(f"R_pull{i}", FH.JointPath(HS, hook_knots([((Q_OPEN + 0.005) * u, HOOK_DZ, -PULL_D)], f"pull{i}", tfree=True),
                                                       T=T_PULL / n, stiff=st, name=f"R_pull{i}", claims=cl + ("trunk",),
                                                       hold_s=0.02), lane=HS, after=prev))
        else:
            out += [Step(f"T{i}", SB.TrunkTo(lambda c, u=u: qt(c, u), T=T_PULL / n, name=f"T{i}"), lane="trunk", after=prev),
                    Step(f"R_pull{i}", FH.JointPath(HS, _K(u), T=T_PULL / n, stiff=st, name=f"R_pull{i}", claims=cl,
                                                    hold_s=0.02), lane=HS, after=prev)]
        prev = f"R_pull{i}"
    out.append(Step("R_unhook", FH.JointPath(HS, hook_knots([(None, 0.5 * OUT_DZ, -PULL_D), (None, OUT_DZ, -PULL_D - T_("out_back", 0.01))], "out",
                                                            trunk_q=None, tfree=FREE_LAST), T=T_OUT, name="R_unhook",
                                             claims=cl + (("trunk",) if FREE_LAST else ())),
                    lane=HS, after=prev))
    return out


class Noop(Skill):
    def __init__(self):
        self.name, self.claims, self.t_expected_end = "noop", (), None

    def start(self, ctx):
        pass

    def step(self, ctx):
        return Status.DONE


class Diag(Skill):
    """Plan-time only: hook pose IK at several drawer q (measured body), trunk free / arm only, with / without keep-outs."""
    def __init__(self):
        self.name, self.claims, self.t_expected_end = "diag", (), None

    def start(self, ctx):
        k = ctx.kin
        ko = k.default_keep_outs(ctx.scene, HS, grasp=(DRAWER, DRAWER + "_drawer"), cross_body=True, mounted="geom", containers="exact")
        print("DIAG root", np.round(np.asarray(ctx.obs["mj_qpos"][:3], float), 3).tolist(), "q", round(drawer_q(ctx), 3), flush=True)
        for xo in (0.195, 0.17):
            for qv in (0.24, 0.25, 0.27):
                for tf in (True, False):
                    for kk, kv in (("ko", ko), ("noko", [])):
                        global XO
                        xo0, XO = XO, xo
                        sol = solve_meas(ctx, HS, hook_pose(ctx, qv, HOOK_DZ, -PULL_D), HOOK, kv, iters=250, restarts=True, w_rot=0.15, trunk=tf)
                        XO = xo0
                        tq = {n: float(sol.targets.get(n, 0.0)) for n in tnames(ctx)}
                        print("DIAG xo %.3f q %.2f trunk %d %s err %.1f mm pen %.1f mm rot %.1f deg" % (xo, qv, tf, kk, 1e3 * sol.pos_err_true_m, 1e3 * sol.penetration_m, math.degrees(sol.rot_err_true_rad)),
                              tsum(tq, tnames(ctx)) if tf else "", {a: round(math.degrees(sol.targets[f"{HS}_{a}"])) for a in ("shoulder_flex", "shoulder_abd", "elbow_flex", "wrist_flex")}, flush=True)
        k.sync(ctx.obs["mj_qpos"])

    def step(self, ctx):
        return Status.DONE


def plan_all(ctx):
    ctx.blackboard["ts_bar"] = Bar(ctx)
    ctx.blackboard["ts_hookf"] = hook_frame(ctx, HOOK)
    resumed = bool(ctx.info.get("start"))
    if STAGE == "diag":
        return [Step("diag", Diag(), lane="diag")]
    if resumed and STAGE.startswith("k13"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import k13p_stage
        return [Step("log", Logger(), lane="log"), Step("tmon", TMon(), lane="tmon"), Step("R_unhook", Noop(), lane="noop")] + \
            k13p_stage.steps(ctx, STAGE, TUNE, __import__("types").SimpleNamespace(**globals()))
    if STAGE == "scan":
        ik_scan(ctx)
        return [Step("log", Logger(), lane="log")]
    steps = [Step("log", Logger(), lane="log")]
    if not resumed:
        q0 = drawer_q(ctx)
        pre = ik_target(lambda c: hook_pose(c, q0, PRE_DZ, PRE_GAP), HOOK)
        if LEANFIRST:
            steps += lean_steps(ctx)
        elif TUNE.get("standreach"):                 # standing: trunk-enabled knots, in front of / above the bar, then over it
            steps += [Step("R_reach", FH.JointPath(HS, hook_knots([(0.0, 0.08, -0.06), (0.0, PRE_DZ, PRE_GAP)], "reach"), T=T_REACH,
                                                   name="R_reach", claims=(f"{HS}_arm", f"{HS}_hand", "trunk")), lane=HS)] + open_steps("R_reach")
        else:
            steps += [
                Step("R_reach", JP.JointPathReach(HS, pre, T=T_REACH, pre=(0.0, -0.02, 0.04), hand_window=(0.2, 0.8)), lane=HS),
            ] + open_steps("R_reach")
        if STAGE == "open":
            return steps
        if STAGE.startswith("k13"):
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import k13p_stage
            return steps + k13p_stage.steps(ctx, STAGE, TUNE, __import__("types").SimpleNamespace(**globals()))
        after = {"R": "R_unhook", "L": None}
    else:
        after = {"R": None, "L": None}
    if STAGE == "tent":
        for s in SIDES:
            steps += tent_steps(s, after[s], lap=(s == "L" or not resumed) and s != HS)
        return steps
    if STAGE in ("gather", "geo"):
        if STAGE == "geo":
            for s in SIDES:
                gather_plan(ctx, s)
            return steps
        for s in SIDES:
            steps += gather_steps(s, after[s], lap=(s == "L" or not resumed) and s != HS)
        return steps
    for s in SIDES:
        steps += grip_steps(s, after[s])
    if STAGE == "grasp":
        e = {f"{s}_{f}": G_E for s in SIDES for f in ("thumb", "index", "middle", "ring", "little")}
        for s in SIDES:
            steps.append(Step(f"{s}_lift", FH.JointPath(s, lift_knots(s, LIFT), T=T_LIFT, efforts=e, name=f"{s}_lift",
                                                        hold_s=1.0), lane=s, after=f"{s}_curl"))
    return steps


class Policy(PlanPolicy):
    def build(self, info, ctx):
        cc = float(TUNE.get("clav_cost", 20.0))
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": cc, "clav_prot": cc}
        ctx.kin.solve_defaults["joint_cost_relax"] = bool(TUNE.get("relax", True))
        if TUNE.get("tbox"):                       # (standing): absolute trunk box for every solve (standing.trunk_box)
            from hoigenbench.skills import standing as ST_
            ST_.trunk_box(ctx, {k_: tuple(v_) for k_, v_ in TUNE["tbox"].items()}, install=True)
        return Plan(*plan_all(ctx))


FH.dump_log_hook(Policy)
