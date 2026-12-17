"""file_bill reference plan (2026-11-24).
FB_STAGE = open | file (open + the bill filed + left home) | all (default; + push shut, right home).

Approach (seated, official start; poses from info constants + plan-time IK on ctx.kin; contact only, no simulator
state, hooks, welds, teleports or assist):
  1. R reach (JointPathReach) + DrawerHookOpen: the overhand two-finger hook behind the bar pull, as
     reference/utensils_in_drawer (the code below is that plan's, with the hand a parameter:
     here the RIGHT hand, the drawer stands right of the midline and the left hook is 102 mm short, feasibility.md).
     The slide command follows a minimum-jerk profile to Q_OPEN, at most LEAD ahead of the measured slide.
  2. L: BillPP = _lib/pickplace PinchPickPlace: thumb on top / index + middle pads under the near edge where it
     overhangs the desk (pads DEPTH from the edge), lifted and TURNED OVER in one blended carry (the hand pronates: the
     bill ends hanging edge-down in the folder's plane, thumb toward the person, palm forward-down), lowered into the
     Bills mouth (lower edge D_IN below the mouth), let go: it slides to the folder's bottom.
  3. R pushes the drawer shut with the same hook (finger backs on the front panel); both hands home.
Env knobs (FB_*) are for dev runs only."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import jointpath as JP  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, write  # noqa: E402

ENV = os.environ.get
TUNE = json.loads(ENV("FB_TUNE", "{}"))
STAGE = ENV("FB_STAGE", "all")


def T_(k, v):
    return type(v)(TUNE.get(k, v))


DRAWER, BILL = "file_drawer", "bill"
HS, BS = "R", "L"                    # the hooking hand, the bill's hand
Q_OPEN = T_("q_open", 0.25)          # m: the Bills mouth is then 15 cm clear of the cabinet, 14 cm behind the desk edge
HOOK_MCP, HOOK_CURL = T_("mcp", 1.0), T_("curl", 0.7)
HOOK = {f"{HS}_{f}_{j}": v for f in ("index", "middle") for j, v in (("mcp_flex", HOOK_MCP), ("curl", HOOK_CURL))}
HOOK.update({f"{HS}_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 1.3), ("curl", 1.4))})
HOOK.update({f"{HS}_index_mcp_abd": 0.0, f"{HS}_thumb_cmc_flex": 0.0, f"{HS}_thumb_cmc_abd": -0.3,
             f"{HS}_thumb_cmc_opp": 0.0, f"{HS}_thumb_mcp_flex": 0.1, f"{HS}_thumb_ip_flex": 0.1})
HOOK_FINGERS = ("Index", "Middle")
XO = T_("xo", 0.02)                  # m along the bar from its centre (world x): in front of the right shoulder
PRE_DZ = T_("pre_dz", 0.035)         # m: pads above the bar's axis at the end of the reach (tips clear of the bar)
PRE_GAP = T_("pre_gap", 0.004)       # m: pads behind the bar's back while coming down (finger ~14 mm in a 23 mm gap)
HOOK_DZ = T_("hook_dz", -0.004)      # m: pad centre under the bar's axis while pulling
PULL_D = T_("pull_d", 0.006)         # m: pads commanded this far into the bar while pulling
LEAD = T_("lead", 0.03)              # m: the commanded slide position runs at most this far ahead of the measured one
T_REACH, T_IN, T_OPEN, T_OUT = T_("t_reach", 1.6), T_("t_in", 0.5), T_("t_open", 2.0), T_("t_out", 0.7)
OUT_GAP, OUT_DZ = T_("out_gap", 0.006), T_("out_dz", 0.05)
PUSH_OVER = T_("push_over", 0.03)   # m: extra commanded travel past shut when the drawer stalls short of it
PUSH_GAP = T_("push_gap", 0.016)     # m: pads behind the bar's back while pushing (finger backs 6 mm into the front panel)
T_SHUT = T_("t_shut", 1.8)           # s: 0.14 m/s mean (Jain et al. 2010), peak 0.26 m/s (C4 full <= 0.65)
# the bill
DEPTH = T_("depth", 0.007)           # m: pad centres from the bill's near edge (20 mm overhang; fingertips stay off the desk's face)
PICK_DX = T_("pick_dx", 0.0)         # m: the pinch along the near edge from its middle (bill frame x)
D_IN = T_("d_in", 0.04)              # m: the bill's lower edge below the folder's mouth at the release
X_IN = T_("x_in", 0.105)             # m: the bill's centre in the folder (world x; the pocket spans -0.01 .. 0.29)
HOVER = T_("hover", 0.10)            # m: the bill's lower edge 6 cm over the mouth (2.4 cm over the drawer front) before it is lowered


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


class Bar:
    """The bar pull from the constants: centre when shut, along-bar axis, outward normal, slide axis, radius."""

    def __init__(self, ctx):
        c = ctx.info["constants"]["objects"][DRAWER]
        h, P0 = c["handle"], c["handle_pose0"]
        R0 = quat_R(P0["quat"])
        self.c0 = np.asarray(P0["pos"], float) + R0 @ np.asarray(h["centre_local"], float)
        self.al = unit(R0 @ np.asarray(h["axis_local"], float))           # along the bar (world +x here)
        self.n = unit(R0 @ np.asarray(h["out_local"], float))            # out of the front, toward the person
        self.axis = unit(c["joint"]["axis_world"])                       # the slide's opening direction
        self.r = float(h["radius"])

    def at(self, q):
        return self.c0 + q * self.axis


def hook_frame(ctx, hand_q, side=HS, fingers=HOOK_FINGERS):
    """Wrist-local distal-pad point, pad normal and finger-stack axis (index -> little) of the hand in hand_q."""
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


def hook_pose(ctx, q, dz=0.0, gap=0.0):
    """Wrist pose of the overhand hook (hand HS) with the slide at q: distal pads `gap` m behind the bar's back (negative =
    pressed in), `dz` m above the bar's axis; pads facing the person, index -> little along the bar toward -x."""
    bar, (loc, pn_l, a_l) = ctx.blackboard["fb_bar"], ctx.blackboard["fb_hookf"]
    c = bar.at(q) + XO * bar.al + dz * np.array([0.0, 0.0, 1.0]) - (bar.r + gap) * bar.n
    return frame_pose(loc, c, [(pn_l, bar.n), (a_l, bar.al * (1.0 if HS == "R" else -1.0))])


def ik_target(goal_fn, hand_q, side=HS, parts=(DRAWER, DRAWER + "_drawer")):
    """JointPathReach target: plan-time IK (restarts, exact keep-outs, the grasped parts excluded) of goal_fn(ctx)."""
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


class DrawerHookOpen(Skill):
    """Bring the hooked fingers down behind the bar, pull the drawer out riding the measured slide, unload, lift out."""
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
        self.push = self.qg < self.q0           # push shut: the finger backs press the front panel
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
        bar = ctx.blackboard["fb_bar"]
        F = hand_force(ctx, (DRAWER, f"{DRAWER}_drawer"), "LeftHand" if self.side == "L" else "RightHand")
        Fp = float(F @ bar.axis)
        self.peak = max(self.peak, Fp)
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
            if self.push and s > self.T and q > 0.004:   # short of shut at the profile's end: keep pressing in (slowly)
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
        if int(round(t / ctx.dt)) % 15 == 0:
            ctx.mark(skill=self.name, event="dbg", ph=self.phase, q=round(q, 3), qc=round(self.qc, 3),
                     F=np.round(F, 1).tolist(), ik_mm=round(1e3 * drv.ik.pos_err_m, 1) if drv.ik is not None else None)
        drv.update(ctx)
        return Status.RUNNING


# ---- the bill ---------------------------------------------------------------------------------------------------------
def folder(ctx, label="Bills"):
    """World mouth centre (x, y, z) of the labelled folder with the slide at its MEASURED position, and the pocket's
    x half-width."""
    c = ctx.info["constants"]["objects"][DRAWER]
    f = next(f for f in c["folders"] if f["label"] == label)
    m = np.asarray(c["mount"]["pos"], float)
    lo, hi = np.asarray(f["lo"], float), np.asarray(f["hi"], float)
    mid = 0.5 * (lo + hi)
    return np.array([m[0] + mid[0], m[1] + mid[1] - drawer_q(ctx), m[2] + hi[2]]), 0.5 * float(hi[0] - lo[0])


def bill_grasp(ctx):
    """Thumb on top, finger pads under the overhanging near edge; the hand comes at the edge from the person's side."""
    o = ctx.scene.obj(BILL)
    lo, hi = (np.asarray(v, float) for v in ctx.info["constants"]["objects"][BILL]["aabb"])
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    c = p + R @ np.array([PICK_DX, lo[1] + DEPTH, 0.5 * (lo[2] + hi[2])])
    return {"c": c, "u": -R[:, 2], "a": R[:, 1].copy(), "w": float(hi[2] - lo[2]), "fingers": int(T_("nf", 2))}


def bill_goal(ctx):
    """The bill's frame at the release: turned over and hanging edge-down in the Bills folder's plane (its far edge
    down, its top face toward the person), the lower edge D_IN below the mouth."""
    lo, hi = (np.asarray(v, float) for v in ctx.info["constants"]["objects"][BILL]["aabb"])
    mouth, _ = folder(ctx)
    R = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]])       # bill x -> -x, y -> -z, z -> -y
    centre = np.array([X_IN, mouth[1], mouth[2] - D_IN + 0.5 * float(hi[1] - lo[1])])
    ctx.mark(skill="fb_goal", mouth=np.round(mouth, 4).tolist(), centre=np.round(centre, 4).tolist(), q=round(drawer_q(ctx), 4))
    return Pose(centre - R @ np.array([0.0, 0.0, 0.5 * (lo[2] + hi[2])]), R)


class BillPP(PP.PinchPickPlace):
    """PinchPickPlace whose set-down is an INSERTION: the descent ends at the goal pose (the bill hangs free in the
    pocket, no support to feel), then the hand lets go."""

    def _mid(self, poses):
        """The carry's middle knot with the forearm in NEUTRAL rotation: pinch axis (thumb -> fingers) forward-down, palm
        toward the midline. The pick (palm forward, supinated) and the filing pose (palm forward-down, pronated) are 180
        deg apart, so the library's half-way attitude is undefined (it took the turn the arm cannot make: knot 258 mm
        off, run f1)."""
        if len(poses) == 6 and TUNE.get("mid", 1):
            sx = 1.0 if self.side == "L" else -1.0
            c = poses[2].p + poses[2].R @ self.shape.frame(0.001)[0]
            poses[2] = PP._wrist_pose(self.shape, 0.001, c, np.array([0.0, 0.7071, -0.7071]), np.array([sx, 0.0, 0.0]))
        return poses

    def _chain(self, ctx, poses, hand_qs):
        return super()._chain(ctx, self._mid(poses), hand_qs)

    def _hold_plan(self, ctx, poses, hand_qs):
        return super()._hold_plan(ctx, self._mid(poses), hand_qs)

    def step(self, ctx):
        if self.phase == "down":
            t = ctx.t
            self.zd += self.v_down * ctx.dt * M.minjerk(min(1.0, (t - self.t0) / 0.25))
            f = min(1.0, self.zd / max(self.hover, 1e-3))
            self._arm(ctx, [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names])
            self._grip(ctx)
            if f >= 1.0:
                o = ctx.scene.obj(self.obj)
                ctx.mark(skill=self.name, event="touch", f=1.0, bill=np.round(o.pos, 4).tolist(),
                         bill_R=np.round(np.asarray(o.R, float), 3).tolist())
                self.phase, self.t0, self.f_end = "open", t, f
                self.h_rel = PP.commanded(ctx, list(self.q_open))
            return Status.RUNNING
        return super().step(ctx)


def home_via(side):
    def f(ctx):
        """Home path's via: back toward the person and up over the desk edge, attitude kept."""
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        kin.mj.mj_kinematics(kin.m, kin.d)
        W = kin.wrist(side)
        p = np.array([float(W.p[0]), min(float(W.p[1]), -0.12), max(float(ctx.scene.table_z) + 0.10, float(W.p[2]) - 0.08)])
        sol = kin.solve(side, Pose(p, W.R), trunk=False, iters=200, restarts=False)
        kin.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="fb_home", side=side, via=np.round(p, 3).tolist(), err_mm=round(float(sol.pos_err_m) * 1e3, 1))
        return FH.arm_q(sol, side)
    return f


def plan_all(ctx):
    ctx.blackboard["fb_bar"] = Bar(ctx)
    ctx.blackboard["fb_hookf"] = hook_frame(ctx, HOOK)
    q0 = drawer_q(ctx)
    pre = ik_target(lambda c: hook_pose(c, q0, PRE_DZ, PRE_GAP), HOOK)
    steps = [
        Step("H_reach", JP.JointPathReach(HS, pre, T=T_REACH, pre=(0.0, -0.02, 0.04), hand_window=(0.2, 0.8)), lane=HS),
        Step("H_open", DrawerHookOpen(HS), lane=HS, after="H_reach")]
    if STAGE == "open":
        steps.append(Step("H_home", FH.JointHome(HS, T=1.8, knots=home_via(HS)), lane=HS, after="H_open"))
        return steps
    if ENV("FB_ROUTE", "hand") == "hand":               # left key-pinch pick -> handover -> right files (handover.py)
        import types
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import handover
        steps += handover.steps(types.SimpleNamespace(T_=T_, TUNE=TUNE, BILL=BILL, DEPTH=DEPTH, folder=folder, home_via=home_via), "H_open")
        if STAGE == "all":
            def reach2(c):
                """Back from the folder to the bar HIGH, then straight down behind it: the old straight joint path
                dragged the hooked ring / little fingers over the drawer's front and pulled it out to its stop (run f4:
                23 N, q 0.239 -> 0.30, the hook then landed on the bar's top with 86 N)."""
                k = c.kin
                G = hook_pose(c, drawer_q(c), PRE_DZ, PRE_GAP)
                ko = k.default_keep_outs(c.scene, HS, grasp=(DRAWER, DRAWER + "_drawer"), cross_body=True, mounted="geom", containers="exact")
                out, seed, errs = [], None, []
                for dp in (TUNE.get("r2_up", (0.0, -0.03, 0.12)), (0.0, 0.0, 0.01)):
                    sol = FH.solve(c, HS, Pose(G.p + np.asarray(dp, float), G.R), HOOK, ko, seed=seed, iters=200, restarts=True)
                    seed = FH.arm_q(sol, HS, HOOK); out.append(seed); errs.append(round(1e3 * float(sol.pos_err_true_m), 1))
                k.sync(c.obs["mj_qpos"])
                c.mark(skill="fb_hand", knot="h_reach2", err_mm=errs)
                return out
            steps += [
                Step("H_reach2", FH.JointPath(HS, reach2, T=T_("t_r2", 1.5), name="h_reach2"), lane=HS, after="R_up"),
                Step("H_shut", DrawerHookOpen(HS, q_goal=0.0, T=T_SHUT, name="drawer_hook_shut"), lane=HS, after="H_reach2"),
                Step("H_home", FH.JointHome(HS, T=1.8, knots=home_via(HS)), lane=HS, after="H_shut")]
        return steps
    ppk = dict(flip=False, grip_load=T_("gl", 50.0), pre=T_("pre", 0.05), open_margin=T_("om", 0.03), apex=T_("apex", 0.04),
               hover=HOVER, v_down=T_("v_down", 0.08), retreat=T_("retreat", 0.06), servo=bool(T_("servo", 1)),
               T_carry=TUNE.get("tc"), T_reach=TUNE.get("tr"), mid_frac=T_("mid_frac", 0.5), sync=True,
               keep_out_kw={"mounted": "geom", "containers": "exact"}, timeout_s=16.0)
    if TUNE.get("th", 1):
        ppk["trunk_hold"] = {"at": TUNE.get("at", "both"), "upright": True, "fix": TUNE.get("fix", True)}
    steps += [
        Step("B_pp", BillPP(BS, BILL, bill_grasp, bill_goal, **ppk), lane=BS, after="H_open"),
        Step("B_home", FH.JointHome(BS, T=T_("t_bhome", 1.8), knots=home_via(BS), trunk=True), lane=BS, after="B_pp")]
    if STAGE == "all":
        pre2 = ik_target(lambda c: hook_pose(c, drawer_q(c), PRE_DZ, PRE_GAP), HOOK)
        steps += [
            Step("H_reach2", JP.JointPathReach(HS, pre2, T=1.0, vias=((0.0, 0.0, 0.0),), pre=(0.0, 0.0, 0.01),
                                               hand_window=(0.0, 0.5)), lane=HS, after="B_pp"),
            Step("H_shut", DrawerHookOpen(HS, q_goal=0.0, T=T_SHUT, name="drawer_hook_shut"), lane=HS, after="H_reach2"),
            Step("H_home", FH.JointHome(HS, T=1.8, knots=home_via(HS)), lane=HS, after="H_shut")]
    return steps


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}   # body v4 (HM)
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        return Plan(*plan_all(ctx))


FH.dump_log_hook(Policy)
