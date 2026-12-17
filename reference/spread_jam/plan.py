"""2026-12-03 (task v4): official 26.58 (E1-E3);
stage A joint ranges fixed (KTP flex 15: R elbow >= 30; wrist-flex pull on the first carry knots + side knot: R wrist flex <= 54);
the lid stage is DEV ONLY (SJ_STAGE=all): the L table hold tilts the jar 11-21 deg.
spread_jam reference plan (2026-11-30): official 26.58 (E1 E2 E3).
Contact only: poses from info constants + plan-time IK on
ctx.kin; no simulator state, hooks, welds, teleports or assist.

  1. R_reach (_lib/finehand.JointPath, arm + trunk): from the lap over the table edge (via) to the overhand hook pose
     above the bar (pads PRE_DZ over the bar's axis, PRE_GAP behind its back); the trunk leans / turns on the same
     spline to ONE posture found by _lib/leanreach.search for the hook poses (pre, hooked shut, hooked open, out).
  2. R_open: utensils_in_drawer's DrawerHookOpen (left hand there, same fixture) mirrored to the right
     hand: pads down behind the bar, pull riding the measured slide to Q_OPEN 0.25, unload, lift out. R_home1: JointHome.
  3. K_reach / K_close / K_lift (stage "knife", the default): joint-space pick of the knife out of the open drawer on
     a held trunk (35 deg flex + 14 deg rot via leanreach.posture, inside the joint ranges): via, knots 30 cm over the
     knife (the hanging fingers clear the front wall), vertical descent knots every 3-4 cm, the drawer walls as IK
     keep-out boxes; three-jaw handle pinch (_lib/pickplace.handle_pinch); the descent chain solved grasp-first
     and top-down, the better kept; kgate: one knot 8 mm under the grasp and the descent ends at a fingertip touch
     (>= 1.5 N below z 0.79), the hand closes where the arm stopped; lift 24 cm.
  4. K_carry / K_open / K_up / R_home2: the knife carried high over the box's left wall and laid across the plate's
     front rim ("lays it on the plate's rim"), the hand up and out left of the drawer front, JointHome (trunk back).
Missing: the lid (E4), scoop (E5), spread (E6), final home (E7).
Env knobs SJ_* are for dev runs only (unset in an official run).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import leanreach as LR  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, write  # noqa: E402

ENV = os.environ.get
TUNE = {"roff": 1, "k2fp": 1, "k2fk": 0.5, "k2fF": 0.5, "k2fing": 3, "k2depth": 0.055,      # pinned knobs
        "k2dips": [[0.045, 0.025, 0.005, -0.015]],
        **{"rhy": 2.0, "tol": 0.005, "hook_dz": -0.01, "kvia": [0.28, -0.12, 0.98], "klift": [0.03, 0.07, 0.11, 0.15], "kcar": [[0.3, 0.15, 0.92, 0], [0.16, 0.12, 0.91, 1], [0.08, 0.12, 0.9, 1], [0.03, 0.135, 0.86, 1], [0.03, 0.135, 0.8, 1], [0.03, 0.135, 0.785, 1]], "rhyk": 2.0, "kshut": 1, "rhykc": 12.0},     # pinned knobs (task v7)
        **{"kjb": 0.01, "rvia": [0.12, 0.0, 0.95], "rlift": 0.02, "rstand": 0.02, "rlead": 0.02, "k2dz": [0.12, 0.08, 0.05, 0.03, 0.016, 0.007, 0.0, -0.008], "k2_tr": 3.8, "lk2": [0.0, 0.0, 0.03], "t_lk2": 2.5},     # pinned knobs (carry, lid reach, K2 descent, L lap)
        **{"kcq": {"clav_elev": 10, "clav_prot": -8, "shoulder_flex": 41, "shoulder_abd": 43, "shoulder_rot": -1, "elbow_flex": 95, "forearm_pron": 55, "wrist_flex": 43, "wrist_dev": 3}, "kcnr": 1, "kcross": [[-0.2, 0.11], [-0.12, 0.11], [-0.05, 0.1]], "kdz": [0.09, 0.065, 0.045, 0.03, 0.015, 0.0], "kvia": [0.28, -0.1, 0.92], "kcw": 0.001, "kcvia": 0, "kpre": [[0.29, -0.17, 0.8], [0.31, -0.13, 0.9]], "klift": [0.03, 0.06, 0.09, 0.12], "kcar": [[0.3, 0.15, 0.89, 0], [0.16, 0.12, 0.88, 1], [0.08, 0.12, 0.88, 1], [0.03, 0.135, 0.86, 1], [0.03, 0.135, 0.8, 1], [0.03, 0.135, 0.785, 1]]},     # pinned knobs (task v8): low-elbow drawer pick (kcq seed/pull, pre-via, lower knots / lift / carry start)
        "lhome_up": 1, "lup": [0.0, 0.0, 0.05],     # pinned knobs: the lid-stage L_home lands at the lk2 offset (before: L hand | L thigh 90 N, 1.6 s > 50 N)
        **json.loads(ENV("SJ_TUNE", "{}"))}
STAGE = ENV("SJ_STAGE", "lift")   # the lid stage (SJ_STAGE=all) tilts the jar 12-20 deg in the L hold: dev only


def T_(k, v):
    return type(v)(TUNE.get(k, v))


DRAWER = "drawer"
SIDE = "R"
Q_OPEN = T_("q_open", 0.25)
HOOK_MCP, HOOK_CURL = T_("mcp", 1.0), T_("curl", 0.7)
HOOK = {f"R_{f}_{j}": v for f in ("index", "middle", "ring", "little")
        for j, v in (("mcp_flex", HOOK_MCP), ("curl", HOOK_CURL))}
HOOK.update({f"R_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 1.3), ("curl", 1.4))})
HOOK.update({"R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.0, "R_thumb_cmc_abd": -0.3, "R_thumb_cmc_opp": 0.0,
             "R_thumb_mcp_flex": 0.1, "R_thumb_ip_flex": 0.1})
HOOK_FINGERS = ("Index", "Middle")
XO = T_("xo", -0.03)                 # m along the bar from its centre (world x; toward the right shoulder)
PRE_DZ = T_("pre_dz", 0.035)
PRE_GAP = T_("pre_gap", 0.004)
HOOK_DZ = T_("hook_dz", -0.004)
PULL_D = T_("pull_d", 0.006)
LEAD = T_("lead", 0.03)
T_REACH, T_IN, T_OPEN, T_OUT = T_("t_reach", 1.7), T_("t_in", 0.35), T_("t_open", 2.0), T_("t_out", 0.7)
OUT_GAP, OUT_DZ = T_("out_gap", 0.006), T_("out_dz", 0.05)
PUSH_GAP = T_("push_gap", 0.016)
VIA = TUNE.get("via", [0.26, -0.11, 0.93])      # m: wrist via over the table edge (0.22 behind, 0.18 above clears)
FLEX = tuple(TUNE.get("flex", (0.0, 6.0, 12.0, 18.0, 24.0, 30.0)))
ROT = tuple(TUNE.get("rot", (0.0, 6.0, -6.0, 12.0, -12.0)))
LAT = tuple(TUNE.get("lat", (0.0, 4.0, -4.0)))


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


def hook_frame(ctx, hand_q, side=SIDE, fingers=HOOK_FINGERS):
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
    """Wrist pose of the right overhand hook with the slide at q (pads facing the person, index -> little along +x)."""
    bar, (loc, pn_l, a_l) = ctx.blackboard["sj_bar"], ctx.blackboard["sj_hookf"]
    c = bar.at(q) + XO * bar.al + dz * np.array([0.0, 0.0, 1.0]) - (bar.r + gap) * bar.n
    return frame_pose(loc, c, [(pn_l, bar.n), (a_l, bar.al)])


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
    """utensils_in_drawer's DrawerHookOpen with the hand shape and side as parameters."""
    name = "drawer_hook_open"

    def __init__(self, side=SIDE, timeout_s=8.0, q_goal=None, T=None, name=None):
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
        bar = ctx.blackboard["sj_bar"]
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
            if s >= self.T and (abs(q - self.qg) <= (0.004 if self.push else 0.01) or s > self.T + 0.8):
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


def reach_knots(ctx):
    """[via knot, pre knot]: one trunk posture (leanreach search over the hook poses) + arm-only IK knots."""
    ctx.blackboard["sj_bar"] = Bar(ctx)
    ctx.blackboard["sj_hookf"] = hook_frame(ctx, HOOK)
    poses = [hook_pose(ctx, 0.0, PRE_DZ, PRE_GAP), hook_pose(ctx, 0.0, HOOK_DZ, -PULL_D),
             hook_pose(ctx, Q_OPEN, HOOK_DZ, -PULL_D), hook_pose(ctx, Q_OPEN, OUT_DZ, OUT_GAP)]
    ko = FH.keep_outs(ctx, SIDE)
    r = LR.search(ctx, SIDE, poses, HOOK, ko=ko, flex=FLEX, lat=LAT, rot=ROT, key=0, tol=T_("tol", 0.004), verbose=True)
    ctx.blackboard["sj_lean"] = r
    ctx.mark(skill="sj_lean", deg=r["deg"], err_mm=r["err_mm"], gap_mm=r["gap_mm"], ok=r["ok"])
    print("SJ lean", r["deg"], r["err_mm"], r["gap_mm"], r["ok"], flush=True)
    tq = r["trunk"]
    # via: wrist over the table edge, the pre knot's attitude, on half the lean
    tq_half = {n: 0.5 * (v + LR.trunk_q(ctx)[n]) for n, v in tq.items()}
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(ctx.cmd.targets)
    k.set_commanded(tq_half)
    k.set_commanded({n: v for n, v in r["knots"][0].items() if n not in tq})
    sol = k.solve(SIDE, Pose(np.asarray(VIA, float), poses[0].R), trunk=False, keep_out=ko, hand_q=HOOK, iters=200,
                  restarts=False, err="final", w_rot=0.1)
    k.sync(ctx.obs["mj_qpos"])
    arm = [n for n in k.actuator_names if n.startswith(SIDE + "_") and n in sol.targets]
    via_q = {**tq_half, **{n: float(sol.targets[n]) for n in arm}, **HOOK}
    print("SJ via err_mm", round(1e3 * float(sol.pos_err_m), 1), flush=True)
    pre_q = {**r["knots"][0], **HOOK}
    keys = set(via_q) | set(pre_q)
    cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in keys}
    return [{n: via_q.get(n, cur[n]) for n in keys}, {n: pre_q.get(n, cur[n]) for n in keys}]


# ---------------- stage "knife": joint-space pick of the knife out of the open drawer ----------------
GK = ("upper", "forearm", "hand")
TQ = TUNE.get("tq", {"Spine1_flex": 0.15, "Spine2_flex": 0.15, "Chest_flex": 0.15, "Spine1_rot": 0.25})   # plan-time scan
KGX, KZL, KROW = T_("kgx", -0.035), T_("kzl", 0.003), T_("krow", -10.0)
KW, KOM, KOVER = T_("kw", 0.015), T_("kom", 0.035), T_("kover", 0.010)
KDZ = TUNE.get("kdz", [0.26, 0.22, 0.18, 0.15, 0.12, 0.09, 0.065, 0.045, 0.03, 0.015, 0.0])   # pinch-centre heights over the grasp
KCROSS = TUNE.get("kcross", [[-0.20, 0.30], [-0.12, 0.30], [-0.05, 0.30]])   # (dy, dz) pinch-centre knots over the front wall
KDY = T_("kdy", -0.03)        # m: the top knot this far toward the person (linear to 0 at the grasp)
KLIFT = TUNE.get("klift", [0.03, 0.07, 0.12, 0.18, 0.24])
EFF = {f"R_{f}": 1.0 for f in ("thumb", "index", "middle", "ring", "little")}


def dboxes(ctx, q):
    """Drawer walls / bar at slide position q as IK keep-out boxes (front wall and bar for the fingers too).
    Placed from the measured bar frame (the old hard-coded boxes were the v6 drawer: X0 0.40, front 0.30, H 0.20, W 0.42)."""
    if not T_("dgeo", 1):
        X0, Y0, H, W = 0.40, 0.30, 0.20, 0.42
    else:
        o = ctx.scene.obj(DRAWER)
        hp = np.asarray(o.pos, float)
        X0, Y0 = hp[0] + 0.07, hp[1] + 0.047 + q
        H = (hp[2] - 0.004 - K_TABLE_Z) / 0.65 + 0.008
        W = float(TUNE.get("dw", 0.32 if H < 0.17 else 0.42))
    T0 = K_TABLE_Z
    bh = (H - 0.04) / 2.0
    zb = T0 + 0.02 + bh
    zf = T0 + H / 2.0
    zbar = T0 + 0.004 + 0.65 * (H - 0.008)
    return [((X0, Y0 - 0.0095 - q, zf), (W / 2 - 0.004, 0.0095, H / 2 - 0.004), GK, T_("kfm", 0.012), "dfront"),
            ((X0, Y0 - 0.0095 - q, zf), (W / 2 - 0.004, 0.0095, H / 2 - 0.004), ("fingers",), 0.012, "dfront_f"),
            ((X0, Y0 - 0.047 - q, zbar), (0.075, 0.03, 0.012), GK + ("fingers",), 0.010, "dbar"),
            ((X0 - W / 2 + 0.0337, Y0 + 0.1825 - q, zb), (0.006, 0.1825, bh), GK + ("fingers",), 0.008, "dside_l"),
            ((X0 + W / 2 - 0.0337, Y0 + 0.1825 - q, zb), (0.006, 0.1825, bh), GK + ("fingers",), 0.008, "dside_r"),
            ((X0, Y0 + 0.359 - q, zb), (W / 2 - 0.040, 0.006, bh), GK + ("fingers",), 0.008, "dback")]


K_TABLE_Z = 0.74      # the table top (task.yaml table height 0.74)


def knife_frame(ctx):
    o = ctx.scene.obj("knife")
    return np.asarray(o.R, float), np.asarray(o.pos, float)


def _ksolve(*a, **k):    # knob kqn: knife (drawer) stages' IK pulls the clavicle toward 0 (as K2QN), not toward its start
    if T_("kqn", 0):
        k = dict(k); k.setdefault("q_nom", {"R_clav_elev": 0.0, "R_clav_prot": 0.0})
    return FH.solve(*a, **k)


def _kcq_rad():
    """Knob kcq {joint: deg} (R_ omitted): comfortable R posture at the drawer pick (inv design, elbow below the shoulder)."""
    return {"R_" + n: math.radians(v) for n, v in TUNE.get("kcq", {}).items()}


def _kcs(*a, **k):      # knife_plan's IK with the kcq pull (q_cont / w_cont kcw); without kcq = _ksolve unchanged
    if TUNE.get("kcq"):
        k = dict(k)
        if T_("kcw", 0.3) > 0:
            k["q_cont"] = _kcq_rad(); k["w_cont"] = float(T_("kcw", 0.3))
        if T_("kcnr", 0):          # no random restarts: keep the comfortable seed's branch
            k["restarts"] = False
    return _ksolve(*a, **k)


def knife_plan(ctx):
    bb = ctx.blackboard
    if "sj_K" in bb:
        return bb["sj_K"]
    q = drawer_q(ctx)
    R, p = knife_frame(ctx)
    shape = PP.PinchShape.of(ctx, "R", tip=True)
    g = PP.handle_pinch(ctx, "R", p + R @ np.array([KGX, 0.0, KZL]), R[:, 1], R[:, 0], KW, fingers=2, tip=True,
                        toward=np.array(TUNE.get("ktow", [0.0, -1.0, -1.0]), float), row_deg=KROW)
    c, u, a = np.asarray(g["c"], float), np.asarray(g["u"], float), np.asarray(g["a"], float)
    hq_open, hq_close = shape.q(KW + KOM, fingers=2), shape.q(KW - KOVER, fingers=2)
    ko = FH.keep_outs(ctx, "R", table=False, boxes=dboxes(ctx, q) if T_("kko", 1) else ())
    k = ctx.kin
    base = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in LR.trunk_names(ctx)}
    tq = dict(base, **TQ)
    if TUNE.get("tqd", [35.0, 0.0, 14.0]):          # flex / lat / rot deg split over the spine inside the joint ranges
        tq = LR.posture(ctx, *TUNE.get("tqd", [35.0, 0.0, 14.0]), base=base)
    print("SJ tq", {n: round(v, 3) for n, v in tq.items()}, flush=True)
    zs = sorted(KDZ)            # grasp first (0.0), then up

    def chain(order, seed0, restart_first):
        kn_, er_, sd = {}, {}, dict(seed0)
        for j, dz in enumerate(order):
            frac = dz / max(zs)
            cc = c + np.array([0.0, KDY * frac, dz])
            P = PP._wrist_pose(shape, KW + KOM, cc, u, a)
            sol = _kcs(ctx, "R", P, hq_open, ko, seed=sd, iters=200, restarts=(restart_first and j == 0))
            qk = FH.arm_q(sol, "R", hq_open)
            qk.update(tq)
            sd = qk
            kn_[dz], er_[dz] = qk, round(1e3 * float(sol.pos_err_m), 1)
        return [kn_[dz] for dz in zs], [er_[dz] for dz in zs]

    tqs = dict(tq, **_kcq_rad()) if T_("kcseed", 1) else tq     # seed the descent chains at the comfortable posture
    cands = [chain(zs, tqs, True), chain(zs[::-1], tqs, True)]
    k0, e0 = cands[0]
    cands.append(chain(zs, k0[min(3, len(zs) - 1)], False))     # grasp re-seeded from the 4.5 cm knot of chain 0
    score = [max(e[:4]) + 0.2 * max(e) for _, e in cands]
    bi = int(np.argmin(score))
    knots, errs = cands[bi]
    print("SJ knife chains", [e[:4] for _, e in cands], "pick", bi, flush=True)
    knots = knots[::-1]          # top -> grasp
    errs = errs[::-1]
    cross, cerr = [], []
    seed = knots[0]
    for dy, dz in KCROSS[::-1]:
        P = PP._wrist_pose(shape, KW + KOM, c + np.array([0.0, dy, dz]), u, a)
        sol = _kcs(ctx, "R", P, hq_open, ko, seed=seed, iters=200)
        qc_ = FH.arm_q(sol, "R", hq_open)
        qc_.update(tq)
        seed = qc_
        cross.insert(0, qc_)
        cerr.insert(0, round(1e3 * float(sol.pos_err_m), 1))
    knots = cross + knots
    errs = cerr + errs
    if T_("kgate", 1):          # contact-gated descent (dev): one knot KGEXT below the grasp; K_reach stops at a tip touch
        P = PP._wrist_pose(shape, KW + KOM, c + np.array([0.0, 0.0, -T_("kgext", 0.008)]), u, a)
        sol = _kcs(ctx, "R", P, hq_open, FH.keep_outs(ctx, "R", table=False, boxes=()), seed=knots[-1], iters=200)
        qx = FH.arm_q(sol, "R", hq_open)
        qx.update(tq)
        knots.append(qx)
        errs.append(round(1e3 * float(sol.pos_err_m), 1))
    # via over the table edge, same trunk
    Pv = Pose(np.asarray(TUNE.get("kvia", [0.28, -0.12, 1.10]), float), PP._wrist_pose(shape, KW + KOM, c, u, a).R)
    solv = (_kcs if T_("kcvia", 1) else _ksolve)(ctx, "R", Pv, hq_open, FH.keep_outs(ctx, "R", table=True, boxes=dboxes(ctx, q)), seed=knots[0], iters=200)
    via = FH.arm_q(solv, "R", hq_open)
    # the lean spreads over the reach: the via and the first crossing knots carry part of it (without it: 51 deg/s at 9.25 s)
    kmr = TUNE.get("kmixr", [0.45, 0.7, 0.9])
    via.update({n: base[n] + kmr[0] * (tq[n] - base[n]) for n in tq})
    for i_, f_ in enumerate(kmr[1:]):
        if i_ < len(KCROSS):
            tpart = {n: base[n] + f_ * (tq[n] - base[n]) for n in tq}
            dy, dz = KCROSS[i_]
            P = PP._wrist_pose(shape, KW + KOM, c + np.array([0.0, dy, dz]), u, a)
            sol = _kcs(ctx, "R", P, hq_open, ko, seed=dict(knots[i_], **tpart), iters=200)
            qx = FH.arm_q(sol, "R", hq_open)
            qx.update(tpart)
            knots[i_] = qx
            errs[i_] = round(1e3 * float(sol.pos_err_m), 1)
    close = dict(knots[-1])
    close.update(hq_close)
    lift, lerr = [], []
    seed = close
    for dz in KLIFT:
        P = PP._wrist_pose(shape, KW + KOM, c + np.array([0.0, KDY * min(1.0, dz / max(zs)), dz]), u, a)
        sol = _kcs(ctx, "R", P, hq_close, ko, seed=seed, iters=200)
        ql = FH.arm_q(sol, "R", hq_close)
        ql.update(tq)
        seed = ql
        lift.append(ql)
        lerr.append(round(1e3 * float(sol.pos_err_m), 1))
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded(knots[-1]); k._fk()
    print("SJ grasp wrist", np.round(k.wrist("R").p, 3).tolist(), "elbow", np.round(k.body_pose("RightForeArm").p, 3).tolist(), flush=True)
    k.sync(ctx.obs["mj_qpos"])
    print("SJ knife q", round(q, 3), "c", np.round(c, 3).tolist(), "a", np.round(a, 2).tolist(), "down err", errs,
          "via", round(1e3 * float(solv.pos_err_m), 1), "lift", lerr, flush=True)
    ctx.mark(skill="sj_knife_plan", q=round(q, 3), down_mm=errs, lift_mm=lerr, via_mm=round(1e3 * float(solv.pos_err_m), 1))
    keys = set(via) | set(close)
    cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in keys}
    full = lambda d: {n: d.get(n, cur[n]) for n in keys}   # noqa: E731
    pre = []
    if TUNE.get("kpre"):       # lift the hand straight up off the lap in front of the body before the via (no swing up-and-back,
        for pw in TUNE["kpre"]:   # no fingers under the pulled-out drawer box); low-elbow seed + kcq pull, trunk partly leaned
            solp = _kcs(ctx, "R", Pose(np.asarray(pw, float), Pv.R), hq_open, FH.keep_outs(ctx, "R", table=True, boxes=dboxes(ctx, q)),
                        seed=dict(via, **_kcq_rad()), iters=200)
            qp = FH.arm_q(solp, "R", hq_open)
            qp.update({n: base[n] + 0.2 * (tq[n] - base[n]) for n in tq})
            pre.append(qp)
            print("SJ pre knot", pw, "err", round(1e3 * float(solp.pos_err_m), 1), flush=True)
    bb["sj_K"] = ([full(x) for x in pre] + [full(via)] + [full(x) for x in knots], full(close), [full(x) for x in lift])
    return bb["sj_K"]


def _tip_touch(ctx):
    """A right fingertip on the drawer floor / the knife (>= KGN N) with the wrist inside the box (dev gate)."""
    n = 0.0
    for c_ in ctx.obs["contacts"]:
        a_, b_ = c_["a"], c_["b"]
        if ("RightHand" in a_ and b_ in ("drawer_drawer", "knife")) or ("RightHand" in b_ and a_ in ("drawer_drawer", "knife")):
            if float(np.asarray(c_.get("point", (0.0, 0.0, 0.0)))[2]) <= T_("kgz", 0.79):   # at the floor / knife only
                n = max(n, float(c_["force"]))
    return n >= T_("kgn", 1.5)


def _close_here(ctx):
    k_ = knife_plan(ctx)[1]
    if not T_("kgate", 1):
        return [k_]
    hand = set(FH.hand_names(ctx.info, "R"))
    cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in k_}
    return [{n: (k_[n] if n in hand else cur[n]) for n in k_}]


def knife_steps(after):
    cl = ("R_arm", "R_hand", "trunk")
    return [
        Step("K_reach", FH.JointPath(SIDE, lambda c: knife_plan(c)[0], T=T_("k_tr", 4.6), claims=cl, hold_s=0.15,
                                     stiff={"R_arm": 1.0, "R_hand": 1.0}, name="sj_k_reach",
                                     until=(_tip_touch if T_("kgate", 1) else None)), lane="R", after=after),
        Step("K_close", FH.JointPath(SIDE, _close_here, T=T_("k_tc", 0.7), claims=cl, hold_s=0.3,
                                     efforts=EFF, stiff={"R_arm": 1.0, "R_hand": 1.0}, name="sj_k_close"), lane="R", after="K_reach"),
        Step("K_lift", FH.JointPath(SIDE, lambda c: knife_plan(c)[2], T=T_("k_tl", 1.6), claims=cl, hold_s=T_("k_hold", 0.3),
                                    efforts=EFF, stiff={"R_arm": 1.0, "R_hand": 1.0}, name="sj_k_lift"), lane="R", after="K_close"),
    ]


# ---------------- knife set down on the table in front of the plate ----------------
KPLACE = TUNE.get("kplace", [0.03, 0.135, 0.768])   # +3 cm right (x 0 overlaps the jar)     # knife origin goal (yaw kept): across the plate's front rim
KTP = TUNE.get("ktp", [15.0, 0.0, 0.0])   # 5 -> 15 (R elbow < 30 deg for 2.5 s in the carry at 5)               # trunk at the place (flex / lat / rot deg)
KHOV = T_("khov", 0.10)
KCOMF = {"comfort": True} if T_("kcomf", 0) else {}   # IK comfort zone (wrist / forearm) on the carry + side knots
if T_("kwq", 0.5) > 0:      # pull the wrist toward mild flexion on the carry + side knots (Ryu 1991 ADL flexion <= 54 deg)
    KCOMF.update(q_cont={"R_wrist_flex": math.radians(T_("kwq_deg", 20.0))}, w_cont={"R_wrist_flex": T_("kwq", 0.5)})   # wrist flex 72-76 deg -> none > 54


def knife_place_plan(ctx):
    bb = ctx.blackboard
    if "sj_KP" in bb:
        return bb["sj_KP"]
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist("R")
    Wp, WR = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
    k.sync(ctx.obs["mj_qpos"])
    _, pk = knife_frame(ctx)
    hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in FH.hand_names(ctx.info, "R")}
    base = {n: float(ctx.info["init_targets"][ctx.cmd.index[n]]) if not isinstance(ctx.info["init_targets"], dict)
            else float(ctx.info["init_targets"][n]) for n in LR.trunk_names(ctx)}
    tq_now = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in LR.trunk_names(ctx)}
    tp = LR.posture(ctx, *KTP, base=base)
    goal = np.asarray(KPLACE, float)
    d = goal - pk                                     # knife origin travel; the wrist moves with it, attitude kept
    # knife-origin waypoints: high over the drawer box until its right end is left of the box, then down at the goal
    KO_ = TUNE.get("kcar", [[0.30, 0.15, 0.99, 0], [0.16, 0.12, 0.97, 1], [0.08, 0.12, 0.95, 1], [0.03, 0.135, 0.86, 1],
                             [0.03, 0.135, 0.80, 1], [0.03, 0.135, 0.785, 1]])
    # the trunk returns from the pick lean to the place posture spread over the carry's first four knots
    # (without it: all of it between knots 1 and 2 = 62 deg/s flexion at 15.7 s)
    mix = lambda f: {n: (1.0 - f) * tq_now[n] + f * tp[n] for n in tp}   # noqa: E731
    fr = TUNE.get("kmix", [0.0, 0.35, 0.65, 0.9, 1.0, 1.0])
    pts = [(Wp + (np.array(w[:3], float) - pk), mix(fr[min(i, len(fr) - 1)])) for i, w in enumerate(KO_)]
    pts.append((Wp + d, tp))
    ko = FH.keep_outs(ctx, "R", table=True, boxes=dboxes(ctx, drawer_q(ctx)) if T_("k2dko", 0) else ())
    out, errs, seed = [], [], None
    for i_k, (P, tq) in enumerate(pts):
        kc = KCOMF if i_k < T_("kwq_n", 3) else {}
        sol = _ksolve(ctx, "R", Pose(P, WR), hq, ko, seed=(dict(seed, **tq) if seed else tq), iters=200,
                       restarts=True, w_rot=(T_("kwrot", 0.2) if i_k < T_("kwq_n", 3) else 0.5), **kc)
        q_ = FH.arm_q(sol, "R", hq)
        q_.update(tq)
        seed = q_
        out.append(q_)
        errs.append(round(1e3 * float(sol.pos_err_m), 1))
    if T_("kjb", 0.0) > 0:     # knob kjb: the first carry knots' arm swivel pulled toward a joint-space blend from the lift-end
        jb = int(T_("kjb_i", 3))  # posture to knot jb's (low elbow) posture: no up-and-over arc (C 16 s), position still solved
        an = [n for n in out[jb] if n.startswith("R_") and n not in hq]
        qa = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in an}
        qb = {n: out[jb][n] for n in an}
        s_ = TUNE.get("kjb_s", [(i + 1.0) / (jb + 1.0) for i in range(jb)])
        for i_k in range(jb):
            P, tq = pts[i_k]
            qc = {n: (1.0 - s_[i_k]) * qa[n] + s_[i_k] * qb[n] for n in an}
            sol = _ksolve(ctx, "R", Pose(P, WR), hq, ko, seed=dict(qc, **tq), iters=200, restarts=False,
                           w_rot=T_("kjb_wr", 0.1), q_cont=qc, w_cont=float(T_("kjb", 0.0)), continuation=False)
            q_ = FH.arm_q(sol, "R", hq)
            q_.update(tq)
            out[i_k] = q_
            errs[i_k] = round(1e3 * float(sol.pos_err_m), 1)
    print("SJ place knots err", errs, "knife", np.round(pk, 3).tolist(), "goal", goal.tolist(), flush=True)
    ctx.mark(skill="sj_place_plan", err_mm=errs)
    opened = dict(out[-1])
    opened.update(PP.PinchShape.of(ctx, "R", tip=True).q(KW + KOM, fingers=2))
    up = dict(out[-4])
    up.update({n: opened[n] for n in hq})
    # then out to the right of the body over the table edge (the home from in front of the chest hit it: 297 N)
    Pside = Pose(np.asarray(TUNE.get("kside", [0.16, -0.07, 0.99]), float), WR)
    sol = _ksolve(ctx, "R", Pside, {n: opened[n] for n in hq}, ko, seed=up, iters=200, restarts=True, w_rot=0.1, **KCOMF)
    side_q = FH.arm_q(sol, "R", {n: opened[n] for n in hq})
    side_q.update(tp)
    print("SJ side knot err", round(1e3 * float(sol.pos_err_m), 1), flush=True)
    keys = set(out[0])
    cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in keys}
    full = lambda x: {n: x.get(n, cur[n]) for n in keys}   # noqa: E731
    bb["sj_KP"] = ([full(x) for x in out], full(opened), [full(up), full(side_q)])
    return bb["sj_KP"]


def place_steps(after):
    cl = ("R_arm", "R_hand", "trunk")
    st = {"R_arm": 1.0, "R_hand": 1.0}
    return [
        Step("K_carry", FH.JointPath(SIDE, lambda c: knife_place_plan(c)[0], T=T_("k_tcar", 4.2), claims=cl, hold_s=0.2,
                                     efforts=EFF, stiff=st, name="sj_k_carry"), lane="R", after=after),
        Step("K_open", FH.JointPath(SIDE, lambda c: [knife_place_plan(c)[1]], T=0.5, claims=cl, hold_s=0.2, stiff=st,
                                    name="sj_k_open"), lane="R", after="K_carry"),
        Step("K_up", FH.JointPath(SIDE, lambda c: knife_place_plan(c)[2], T=T_("k_tup", 1.6), claims=cl, hold_s=0.05, stiff=st,
                                  name="sj_k_up"), lane="R", after="K_open"),
        Step("R_home2", JH.JointHome(SIDE, T=T_("t_home2", 2.0), trunk=True,
                                     scene=(DRAWER, "drawer_drawer", "drawer_mount", "knife", "plate")), lane="R", after="K_up"),
    ]


# ---------------- left hand slides toward the knee while the trunk leans (else M4 self-penetration Hips-LeftForeArm) ----
LKNEE = TUNE.get("lknee", [-0.11, -0.07, 0.645])


class LandUpHome(JH.JointHome):
    """JointHome whose final rest posture is the start rest wrist pose moved by `up` (world xyz, the lk2 offset),
    solved by IK from the rest posture. Mid-episode the trunk is leaned a little, so the plain rest posture pressed the L hand into
    the L thigh at 64-90 N; landing 3 cm higher puts it where L_lap2 used to lift it to afterwards."""

    def __init__(self, side, *a, up=None, **kw):
        super().__init__(side, *a, **kw)
        self.up = None if up is None else np.asarray(up, float)

    def _plan(self, ctx):
        super()._plan(ctx)
        if self.up is None or self.traj is None:
            return
        s, k = self.side, ctx.kin
        arm = [n for n in self.q1 if n.startswith(f"{s}_")]
        self._set(ctx, self.q1)
        w1 = k.wrist(s)
        sol = k.solve(s, Pose(np.asarray(w1.p, float) + self.up, np.asarray(w1.R, float)), q_nom={n: self.q1[n] for n in arm},
                      iters=200, err="final")
        err = float(sol.pos_err_m)
        if err <= 0.008:
            q1 = dict(self.q1)
            q1.update({n: float(sol.targets[n]) for n in arm if n in sol.targets})
            self.q1 = q1
            self.traj.q1 = q1
        ctx.mark(skill=self.name, side=s, event="land_up", err_mm=round(1e3 * err, 1), used=bool(err <= 0.008))
        print(f"SJ land_up {s} err {1e3 * err:.1f} used {err <= 0.008}", flush=True)


def l_lap2_knots(ctx):
    """Knob lk2 [dx, dy, dz]: after the lid stage's L_home the L wrist moves by lk2 (toward the knee and a little up), so the
    K2 forward lean (trunk 20 deg) does not press the resting hand into the thigh (L hand | L thigh 90 N, > 50 N 12 s)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist("L")
    hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in FH.hand_names(ctx.info, "L")}
    ko = FH.keep_outs(ctx, "L", table=True, body=False, other_arm=True)
    sol = FH.solve(ctx, "L", Pose(np.asarray(W.p, float) + np.asarray(TUNE["lk2"], float), np.asarray(W.R, float)), hq, ko, iters=150)
    print("SJ lap2 err", round(1e3 * float(sol.pos_err_m), 1), flush=True)
    return [{n: v for n, v in FH.arm_q(sol, "L", hq).items() if n.startswith("L_")}]


def l_knee_knots(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist("L")
    WR, Wp = np.asarray(W.R, float).copy(), np.asarray(W.p, float).copy()
    k.sync(ctx.obs["mj_qpos"])
    hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in FH.hand_names(ctx.info, "L")}
    ko = FH.keep_outs(ctx, "L", table=True, body=False, other_arm=True)
    goal = np.asarray(LKNEE, float)
    out = []
    seed = None
    for f in (0.5, 1.0):
        P = Pose(Wp + f * (goal - Wp) + np.array([0.0, 0.0, 0.012 * (1.0 - abs(2 * f - 1.0))]), WR)
        sol = FH.solve(ctx, "L", P, hq, ko, seed=seed, iters=150)
        q_ = {n: v for n, v in FH.arm_q(sol, "L", hq).items() if n.startswith("L_")}
        seed = q_
        out.append(q_)
        print("SJ lknee err", round(1e3 * float(sol.pos_err_m), 1), flush=True)
    return out


# ---------------- one trunk lean (plan-time gate: with the trunk fixed upright the R arm has NO stroke window on the
# lifted lid: 57+ mm short across the body, other_arm keep-out > the tripod-to-L-wrap gap; leaned, the 58 mm lid gets
# 44 deg). The trunk moves once, min-jerk, to LR.posture(flex, lat, rot) about the start posture and stays there (idle
# actuators keep their command) through the L grasp / lift and the R unscrew; R_home3 (trunk=True) brings it back.
LEAN = TUNE.get("lean", [15.0, 0.0, 0.0])   # [flex, lat, rot] deg about the start trunk; None = no lean
# plan-time gate (lifted pose, 58 mm lid, the L arm re-IK'd to keep its wrap): with the twist
# other_arm margin 5 mm the trunk-fixed window is 24 deg upright, 36 at flex 10, 40 at flex 15 (-80..-40), 24 at flex 20.
# An earlier "every size gates with a lean" was an artifact (its trunk=True IK carried the L hand off the jar).
OAM = T_("oam", 0.0)              # m, twist other_arm margin (twist._with_other_arm_margin, opt-in; kin default 0.015) and the lid Reach's other_arm_clear;
# diag (t 32.3, the real L wrap): margin 5 mm -> IK 4-10 mm short at -90..-50 (no window); margin 0 -> 1-5 mm, window -80..-40


class TrunkLean(Skill):
    name = "sj_trunk_lean"

    def __init__(self, deg, rate: float = 25.0, T_min: float = 1.0):
        self.deg, self.rate, self.T_min = tuple(float(v) for v in deg), float(rate), float(T_min)
        self.claims = ("trunk",)
        self.t_expected_end = None

    def start(self, ctx):
        names = LR.trunk_names(ctx)
        an, init = list(ctx.info["actuator_names"]), ctx.info["init_targets"]
        self.q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in names}
        base = {n: float(init[an.index(n)]) for n in names}
        self.q1 = LR.posture(ctx, *self.deg, base=base)
        tot = [math.degrees(sum(self.q1[n] - self.q0[n] for n in names if n.endswith(ax))) for ax in ("_flex", "_lat", "_rot")]
        ang = float(np.linalg.norm(tot))
        self.T = max(self.T_min, 1.875 * ang / max(self.rate, 1e-3))     # min-jerk peak rate = 1.875 x angle / T
        self.t0 = ctx.t
        self.t_expected_end = ctx.t + self.T
        ctx.mark(skill=self.name, event="start", deg=list(self.deg), delta_deg=[round(v, 1) for v in tot], T=round(self.T, 2))

    def step(self, ctx):
        u = M.minjerk((ctx.t - self.t0) / max(self.T, 1e-3))
        write(ctx, {n: self.q0[n] + u * (self.q1[n] - self.q0[n]) for n in self.q0})
        return Status.DONE if u >= 1.0 else Status.RUNNING


def plan_all(ctx):
    steps = [
        Step("R_reach", FH.JointPath(SIDE, reach_knots, T=T_REACH, claims=("R_arm", "R_hand", "trunk"),
                                     stiff={"R_arm": 1.0, "R_hand": 1.0}, name="sj_reach"), lane="R"),
        Step("R_open", DrawerHookOpen(SIDE), lane="R", after="R_reach"),
        Step("R_home1", JH.JointHome(SIDE, T=T_("t_home", 1.8), trunk=True,
                                     scene=(DRAWER, "drawer_drawer", "drawer_mount")), lane="R", after="R_open"),
    ]
    if ENV("SJ_RESUME"):          # DEV ONLY: resumed from a snapshot taken after R_home1
        steps, last = [], None
    else:
        last = "R_home1"
    if ENV("SJ_RESUME") == "carry":   # DEV ONLY: resumed after K_lift
        return place_steps(None)
    if STAGE in ("knife", "all", "lid", "lift", "lift_all"):
        steps += knife_steps(last)
        steps += place_steps("K_lift")
        if T_("kshut", 0):            # C3: push the drawer shut by its bar once the knife lies on the plate
            from _lib import drawer_door as dd
            sh, last_sh = dd.fixture_cycle(ctx, DRAWER, SIDE, 0.0, "Ksh", after="K_up", home=False,
                                           T=(float(TUNE["kshT"]) if "kshT" in TUNE else None))
            for s_ in steps:
                if s_.name == "R_home2":
                    s_.after = last_sh
            steps += sh
        if T_("lk", 0):
            steps += [Step("L_knee", FH.JointPath("L", l_knee_knots, T=T_("t_lk", 1.4), hold_s=0.05, name="sj_l_knee"),
                           lane="L", after=last),
                      Step("L_home", JH.JointHome("L", T=1.6, scene=("plate", "jar")), lane="L", after="R_home2")]
    if STAGE in ("lid", "all"):
        steps += lid_steps(ctx, "R_home2", "R_home2")
    if STAGE in ("lift", "lift_all"):     # lift-and-present lid stage
        if LEAN is not None:              # one trunk lean to the twist-window posture before the jar is grasped
            steps.append(Step("R_lean", TrunkLean(LEAN, rate=T_("lean_rate", 25.0)), lane="R", after="R_home2"))
            steps += lid_lift_steps(ctx, "R_lean", T_("l_after", "R_lean"))
        else:
            steps += lid_lift_steps(ctx, "R_home2", T_("l_after", "R_home2"))
    return steps


LID_STEPS = ("R_off", "R_reach_lid", "R_pinch_lid", "R_unscrew", "R_repinch", "R_lid_off", "R_lid_over", "R_lid_place",
             "R_lid_settle", "R_lid_release")


K_STEPS = tuple(TUNE.get("ksteps", ("K_reach", "K_close", "K_lift", "K_carry", "K_open", "K_up")))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": T_("clavc", 20.0), "clav_prot": T_("clavc", 20.0)}   # knob
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        rh = {"w": float(T_("rhy", 0.0)), "c_deg": float(T_("rhyc", 4.0))}
        rhs = TUNE.get("rhs", "lid")
        if rh["w"] and rhs == "all":      # knob: scapulohumeral-rhythm row (kin.solve), clav_elev <= c + k theta_h
            ctx.kin.solve_defaults["rhythm"] = rh
        plan = Plan(*plan_all(ctx))
        if rh["w"] and rhs != "all":      # the rhythm row only while the named steps run (lid stage by default)
            from hoigenbench.agents.adl.plans.bottle_pour_v4 import _JointCost
            names = set(LID_STEPS if rhs == "lid" else rhs)
            for s_ in plan.steps:
                if s_.name in names:
                    s_.skill = _JointCost(s_.skill, {"solve_defaults": {"rhythm": dict(rh)}})
        rk = {"w": float(T_("rhyk", 0.0)), "c_deg": float(T_("rhykc", 4.0))}
        if rk["w"]:                       # the rhythm row in the knife (drawer) stage steps
            from hoigenbench.agents.adl.plans.bottle_pour_v4 import _JointCost
            for s_ in plan.steps:
                if s_.name in K_STEPS or s_.name.startswith("Ksh_"):
                    s_.skill = _JointCost(s_.skill, {"solve_defaults": {"rhythm": dict(rk)}})
        return plan


FH.dump_log_hook(Policy)




# ---------------- stage "lid" (v3+): L wraps the jar body on the table and holds it; R tripod unscrews the lid
# (refill_soap's TripodPinch / TwistStrokes settings), lifts it and sets it down on the table front-right of the jar.
L_WRAP_H, L_WRAP_AZ = T_("lwh", 0.062), T_("lwaz", -165.0)     # plan-time gate: az -165 h 0.062 PASS (h 0.045: pinky on the table)
LID_H, LID_AZ = T_("lid_h", 0.007), T_("lid_az", -90.0)          # gate: R tripod thumb az -90, 0.1 mm upright
LID_SPOT = TUNE.get("lid_spot", [-0.09, 0.04])   # was [-0.06, 0.05] (R forearm on the open drawer 1.2 s)                  # lid set down here (clear of the jar, plate, knife)
PINCH_KW = dict(F_tip_N=1.0, touch_hold=True, k_force=0.6, window_s=3.0, seek_through_N=2.0, timeout_s=5.0, center=True)
TWIST_KW = dict(n_strokes=4, comply=True, stiff_comply=0.6, load_T=0.35, approach=0.015, return_T=0.6,
                regrip_seek_mm_s=50, regrip_feel_lost=True, regrip_open_a=-0.3, back_guard=True, regrip_seek_through_N=2.0,
                center_tripod=True, lift_freeze=True, edge_margin_end_deg=1.0, lift_off_m=0.025, lift_T=0.5,
                edge_margin_deg=20.0)
TWIST_KW["grip_kw"] = {"F_max": 14.0}       # the TwistGrip 8 N cap could not break the 0.9 N m seat
TWIST_KW.update(TUNE.get("twk", {}))
LID_GRIP = dict(grip_mode="depth", F_floor_N=1.0, grip_kw={"stiff_hand": 0.5, "stiff_ramp": True}, arm_rate_deg_s=150,
                ik_kw={"restarts": False})
LID_PLACE_KW = dict(touch_h=0.04, touch_v=0.04, touch_press_m=0.003, place_tol_m=0.04, ik_rescue_mm=30)
LID_RELEASE_KW = dict(soft=True, unpress=True, ik_kw={"restarts": False})
L_REACH_KW = dict(upper_margin=0.01, approach_v_max=0.15, approach_up=0.015, thumb_open_deg=30.0)
L_HOLD_KW = {"thumb_alpha": 0.3, "pull_in": {"mcp": -0.2, "curl": 0.35, "cmc": 0.3}, "brace_alpha": 0.6}


def lid_steps(ctx, after_R, after_L):
    from hoigenbench.skills import events as EV
    from hoigenbench.skills.executor import Retry, Skip
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.twist import TwistStrokes
    sc = ctx.scene
    jar, lid = sc.obj("jar"), sc.obj("jar_lid")
    tz = float(sc.table_z)
    wrap = ctx.hands["L"].shape("wrap", radius=jar.radius_at(L_WRAP_H), obj=jar, thumb="body")
    tri = ctx.hands["R"].shape("tripod", radius=lid.radius_at(LID_H), h=LID_H, **({"axis_tilt_deg": float(TUNE["tat"])} if TUNE.get("tat") else {}))
    lid_axis = lambda c: (c.scene.obj("jar_lid").base, c.scene.obj("jar_lid").axis)   # noqa: E731
    free = lambda c: not bool((c.obs.get("extra") or {}).get("jar_thread_engaged", 1.0))   # noqa: E731
    done = lambda c: c.blackboard.get("steps", {}).get("R_lid_release") in ("done", "failed", "skipped")   # noqa: E731

    def clear(c):
        lb = np.asarray(c.scene.obj("jar_lid").base, float)
        return Pose(lb + np.array([0.0, 0.0, 0.05]), np.eye(3))

    def over(c):
        z = max(float(c.scene.obj("jar_lid").base[2]), tz + 0.12)
        return Pose(np.array([LID_SPOT[0], LID_SPOT[1], z]), np.eye(3))
    tq_seat, tq_run = T_("tq_seat", 1.0), T_("tq_run", 0.25)

    def lid_torque(c):       # the lid publishes seat / running torques, not breakaway_torque (twist.torque falls back to 0.12)
        a = math.degrees(float((c.obs.get("extra") or {}).get("jar_thread_angle", 0.0)))
        return tq_seat if a < 35.0 else tq_run
    st = [
        Step("L_reach_jar", Reach("L", goal=lambda c: wrap.wrist_for(c.scene.obj("jar"), region=(L_WRAP_H, L_WRAP_AZ)),
                                  shape=wrap, size=2 * jar.radius_at(L_WRAP_H), trunk=False, obj="jar", **L_REACH_KW),
             lane="L", after=after_L, on_fail=Retry("L_reach_jar", max=1)),
        Step("L_grasp_jar", WrapGrasp("L", "jar", wrap, grip=T_("lgrip", 0.5), push_stop_mm=4), lane="L",
             after="L_reach_jar", overlap_s=0.15, on_fail=Retry("L_reach_jar", max=1)),
        Step("L_hold_jar", Hold("L", "jar", wrap, mass_kg=T_("lmass", 3.0), lose_s=1e6, ratio=T_("lratio", 3.0), **L_HOLD_KW),
             lane="L_hand", after="L_grasp_jar", until=done, guard_trunk=True),
        Step("R_reach_lid", Reach("R", goal=lambda c: tri.wrist_for(c.scene.obj("jar_lid"), region=(LID_H, LID_AZ)), shape=tri,
                                  size=2 * lid.radius_at(LID_H), obj="jar_lid", other_arm_clear=0.005, stiff_arrive=1.0,
                                  tilt_fail_deg=80.0), lane="R", after=after_R,
             on_fail=Retry("R_reach_lid", max=4),
             when=lambda c: c.blackboard.get("steps", {}).get("L_grasp_jar") == "done"),
        Step("R_pinch_lid", TripodPinch("R", "jar_lid", tri, **PINCH_KW), lane="R", after="R_reach_lid",
             on_fail=Retry("R_reach_lid", max=4)),
        Step("R_unscrew", TwistStrokes("R", "jar_lid", lid_axis, tri, direction=+1, mate="jar", trunk=False,
                                       torque_fn=lid_torque, **TWIST_KW),
             lane="R", after="R_pinch_lid", until=EV.held_for(free, 1.0), on_fail=Retry("R_reach_lid", max=10)),
        Step("R_lid_off", PinchCarry("R", "jar_lid", goal=clear, T=0.6, **LID_GRIP), lane="R", after="R_unscrew",
             on_fail=Retry("R_reach_lid", max=4)),
        Step("R_lid_over", PinchCarry("R", "jar_lid", goal=over, T=1.0, **LID_GRIP), lane="R", after="R_lid_off",
             on_fail=Skip()),
        Step("R_lid_place", PinchCarry("R", "jar_lid", goal=lambda c: Pose(np.array([LID_SPOT[0], LID_SPOT[1], tz + 0.002]),
                                                                        np.eye(3)),
                                       T=1.0, lower_to_contact=True, **{**LID_GRIP, **LID_PLACE_KW}), lane="R",
             after="R_lid_over", on_fail=Skip()),
        Step("R_lid_settle", PinchHold("R", "jar_lid", tri, grip_mode="depth"), lane="R", after="R_lid_place",
             until=EV.held_for(EV.stationary("jar_lid", v=0.004, w=0.05), 0.25), timeout_s=1.2, on_fail=Skip()),
        Step("R_lid_release", PinchRelease("R", "jar_lid", tri, **LID_RELEASE_KW), lane="R", after="R_lid_settle",
             on_fail=Skip()),
        # the left hand lets the jar go once the lid is down and returns to the lap; the right hand goes home
        Step("L_jar_release", Release("L", "jar", wrap, T=0.6, up=0.02), lane="L", after="L_hold_jar", on_fail=Skip()),
        Step("L_home", JH.JointHome("L", T=T_("t_lhome", 1.8), scene=("jar", "jar_lid", "plate", "knife")), lane="L",
             after="L_jar_release"),
    ]
    if not T_("knife2", 0):
        st.append(Step("R_home3", JH.JointHome("R", T=T_("t_home3", 2.0), trunk=True,
                                               scene=("jar", "jar_lid", "plate", "knife", "bread")),
                       lane="R", after="R_lid_release"))
    return st


# ---------------- stage "lid", LIFT mode (lift-and-present; drink_water's bottle_pour recipe):
# the left hand wraps the jar body, lifts it a little and holds it in the air (Hold + Present braced); the right tripod
# unscrews the lid (TwistStrokes thread_torque=True), lifts it off and sets it down; the left hand sets the jar back down.
LIFT_D = TUNE.get("lift_d", [0.0, 0.0, 0.03])            # m: the presented jar base = its start + this (upright)
J_WRAP_H, J_WRAP_AZ = T_("jwh", 0.052), T_("jwaz", -165.0)
PMODE = TUNE.get("pmode", "here")
JAR_SPOT = TUNE.get("jar_spot", [-0.24, 0.12])  # was None (where it stood); the knife cleared the jar by < 0 at heading 60
#                   # jar set-down xy (None: where it stood)
TWIST_LIFT_KW = dict(TWIST_KW)
TWIST_LIFT_KW.pop("grip_kw", None)
TWIST_LIFT_KW["grip_kw"] = {"F_max": T_("fmax", 14.0)}
TWIST_LIFT_KW.update(TUNE.get("twl", {}))


# EV.thread_free() reads drink_water's cap_thread_engaged; this scene publishes jar_thread_engaged (the until never fired)
JAR_FREE = lambda c: not bool((c.obs.get("extra") or {}).get("jar_thread_engaged", 1.0))


# ---------------- stage "knife2" (2026-12-08): re-pick the knife (the drawer pick's handle pinch), dip it in the jam
# (tilt K2A from vertical, the handle leaning +x, the blade's -z face up = the loaded face), spread strokes over the bread with
# that face down (knife heading K2Y, tip down K2TAU, trunk lean K2LEAN), lay the knife back where it lay, home.
# Plan-time gate (t 56.3): pick 0.9 mm, dip A20 H180 0.0 mm (clav 4 elbow 81 pron -16), spread Y60 tau10
# lean 20 at the centre and two corners 0.0-0.1 mm (clav 0, elbow 63-91, pron ~30) with q_nom clavicle 0.
K2A, K2DEPTH, K2TIPX = T_("k2a", 20.0), T_("k2depth", 0.038), T_("k2tipx", -0.018)
K2Y, K2TAU, K2PEN = T_("k2y", 60.0), T_("k2tau", 5.0), T_("k2pen", 0.011)
K2LEAN = TUNE.get("k2lean", [20.0, 0.0, 0.0])
K2DIPS = TUNE.get("k2dips", [[0.045, 0.025, 0.005], [-0.015, -0.035, -0.055]])   # per dip: the strokes' tip lines (m along the knife axis from the bread centre)
K2SPAN, K2EDGE = T_("k2span", 0.075), T_("k2edge", 0.006)          # stroke half length (clipped to the bread top less K2EDGE)
K2QN = {"q_nom": {"R_clav_elev": 0.0, "R_clav_prot": 0.0}}
JAM_Z = 0.084


def _k2_shape(ctx):
    shape = PP.PinchShape.of(ctx, "R", tip=True)
    nf = T_("k2fing", 2)
    return shape, shape.q(KW + T_("k2kom", KOM), fingers=nf), shape.q(KW - T_("k2kover", KOVER), fingers=nf)


def _k2_full(ctx, kn):
    keys = set().union(*[set(x) for x in kn])
    cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in keys}
    return [{n: x.get(n, cur[n]) for n in keys} for x in kn]


def _k2_solve(ctx, P, hq, ko, seed, tq, errs):
    sol = FH.solve(ctx, "R", P, hq, ko, seed=dict(seed, **tq), iters=200, **K2QN)
    q = FH.arm_q(sol, "R", hq)
    q.update(tq)
    errs.append(round(1e3 * float(sol.pos_err_m), 1))
    return q


def k2_pick_plan(ctx):
    bb = ctx.blackboard
    if "k2_P" in bb:
        return bb["k2_P"]
    R, p = knife_frame(ctx)
    shape, hq_open, hq_close = _k2_shape(ctx)
    g = PP.handle_pinch(ctx, "R", p + R @ np.array([T_("k2gx", KGX), 0.0, KZL]), R[:, 1], R[:, 0], KW, fingers=T_("k2fing", 2), tip=True,
                        toward=np.array(TUNE.get("ktow", [0.0, -1.0, -1.0]), float), row_deg=T_("k2row", KROW))
    c, u, a = (np.asarray(g[k], float) for k in ("c", "u", "a"))
    ko = FH.keep_outs(ctx, "R", table=False)
    tq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in LR.trunk_names(ctx)}
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.cmd.index if n.startswith("R_")}
    down, errs = [], []
    for dz in TUNE.get("k2dz", [0.10, 0.06, 0.035, 0.018, 0.008, 0.0, -0.008]):
        seed = _k2_solve(ctx, PP._wrist_pose(shape, KW + KOM, c + np.array([0.0, 0.0, dz]), u, a), hq_open, ko, seed, tq, errs)
        down.append(seed)
    close = dict(down[-2])
    close.update(hq_close)
    lift, lerr = [], []
    seed = close
    for dz in (0.03, 0.08, 0.13):
        seed = _k2_solve(ctx, PP._wrist_pose(shape, KW + KOM, c + np.array([0.0, 0.0, dz]), u, a), hq_close, ko, seed, tq, lerr)
        lift.append(seed)
    print("SJ k2 pick down", errs, "lift", lerr, flush=True)
    ctx.mark(skill="sj_k2_pick", down_mm=errs, lift_mm=lerr)
    bb["k2_P"] = (_k2_full(ctx, down), _k2_full(ctx, [close])[0], _k2_full(ctx, lift), down, tq)
    return bb["k2_P"]


def _k2_X(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist("R")
    R, p = knife_frame(ctx)
    return W.R.T @ R, W.R.T @ (p - W.p)


def _k2_wrist(X, Rt, pt_local, pw):
    XR, Xp = X
    WR = Rt @ XR.T
    return Pose(pw - Rt @ pt_local - WR @ Xp, WR)


def k2_dip_knots(ctx, X, seed, tq, ko, hq, errs, i=0):
    """Over the jar -> down along the blade into the jam -> back out along the blade (the tip 1 cm over the rim)."""
    jar = ctx.scene.obj("jar")
    jb, ax = np.asarray(jar.base, float), np.asarray(jar.axis, float)
    ax = ax / np.linalg.norm(ax)
    A = math.radians(K2A)
    best = None
    HS = TUNE.get("k2dh", [180.0]) if i >= T_("k2dh_from", 0) else [180.0]
    for H in HS:                    # dip heading candidates (the tilt direction), least worst IK error
        e_ = []
        kn = _k2_dip_h(ctx, X, seed, tq, ko, hq, e_, A, jb, ax, np.array([math.cos(math.radians(H)), math.sin(math.radians(H)), 0.0]))
        if len(HS) > 1:
            print(f"SJ k2 dip H {H:.0f} err", e_, flush=True)
        if best is None or max(e_) < max(best[1]) - 0.5:
            best = (kn, e_)
    errs.extend(best[1])
    return best[0]


def _k2_dip_h(ctx, X, seed, tq, ko, hq, errs, A, jb, ax, h):
    xa = math.sin(A) * h - math.cos(A) * np.array([0.0, 0.0, 1.0])
    n = math.cos(A) * h + math.sin(A) * np.array([0.0, 0.0, 1.0])
    z = -n                                                  # the -z face (face 1) looks up: it loads
    Rt = np.column_stack([xa, np.cross(z, xa), z])
    tip = np.array([0.1075, 0.0, 0.001])
    end = jb + ax * (JAM_Z - K2DEPTH) + np.array([K2TIPX, 0.0, 0.0])
    lift_d = (0.140 + 0.012 - (JAM_Z - K2DEPTH)) / math.cos(A)    # along the blade until the tip is 12 mm over the rim
    top = end - xa * lift_d
    above = top + np.array([0.0, 0.0, 0.05])
    kn = []
    for pw in (above, top, end - xa * (lift_d * 0.5), end, end - xa * (lift_d * 0.5), top, above):
        seed = _k2_solve(ctx, _k2_wrist(X, Rt, tip, pw), hq, ko, seed, tq, errs)
        kn.append(seed)
    return kn


def k2_stroke_knots(ctx, X, seed, tq, ko, hq, errs, off, sg, comp=None, deep=0.0):
    """One stroke: the tip slides across the bread perpendicular to the knife (heading K2Y, tip down K2TAU), on the
    line `off` m along the knife axis from the bread centre, inside the bread's top by K2EDGE, direction sg."""
    b = ctx.scene.obj("bread")
    bt = np.asarray(b.base, float)
    top = bt[2] + 0.0127
    Y, tau = math.radians(K2Y), math.radians(K2TAU)
    d = np.array([math.cos(Y), math.sin(Y), 0.0])
    s = np.array([-math.sin(Y), math.cos(Y), 0.0])
    xa = math.cos(tau) * d - math.sin(tau) * np.array([0.0, 0.0, 1.0])
    zup = np.cross(np.cross(xa, [0.0, 0.0, 1.0]), xa)
    zup /= np.linalg.norm(zup)
    Rt = np.column_stack([xa, np.cross(zup, xa), zup])
    pt = np.array([0.1075, 0.0, -0.001])                    # the tip's bottom edge
    c0 = np.array([bt[0], bt[1], top]) + d * off
    lo, hi = -K2SPAN, K2SPAN                                 # clip the stroke to the bread top (half 60.5 x 54 mm) less K2EDGE
    for k, hb in ((0, 0.0605 - K2EDGE), (1, 0.054 - K2EDGE)):
        if abs(s[k]) > 1e-6:
            a1, a2 = sorted(((-hb - (c0[k] - bt[k])) / s[k], (hb - (c0[k] - bt[k])) / s[k]))
            lo, hi = max(lo, a1), min(hi, a2)
    if sg < 0:
        lo, hi = hi, lo
    pts = [c0 + s * lo + np.array([0, 0, 0.025])]
    for f in np.linspace(0.0, 1.0, 6):
        pts.append(c0 + s * (lo + f * (hi - lo)) - np.array([0, 0, K2PEN + deep]))
    pts.append(pts[-1] + np.array([0, 0, 0.03]))
    kn = []
    for pw in pts:
        seed = _k2_solve(ctx, _k2_wrist(X, Rt, pt, pw - (0.0 if comp is None else comp)), hq, ko, seed, tq, errs)
        kn.append(seed)
    return kn, round(abs(hi - lo) * 1e3)


def k2_group_plan(ctx, i):
    """Group i, from the knife pose measured in the hand NOW: (dip knots, transfer knots to over stroke 0 at the lean)."""
    bb = ctx.blackboard
    key = f"k2_U{i}"
    if key in bb:
        return bb[key]
    X = _k2_X(ctx)
    _, _, hq_close = _k2_shape(ctx)
    base = bb.setdefault("k2_trunk0", {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in LR.trunk_names(ctx)})
    tql = LR.posture(ctx, *K2LEAN, base=base)
    ko = FH.keep_outs(ctx, "R", table=True, boxes=dboxes(ctx, drawer_q(ctx)) if T_("k2dko", 0) else ())
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.cmd.index if n.startswith("R_")}
    e1, e2 = [], []
    dip = k2_dip_knots(ctx, X, seed, base, ko, hq_close, e1, i=i)
    kk, sp = k2_stroke_knots(ctx, X, dip[-1], tql, ko, hq_close, e2, K2DIPS[i][0], T_("k2sg", 1.0))
    xfer = [dict(kk[0], **{"_up": 1})] if False else [kk[0]]
    print(f"SJ k2 group {i} X", np.round(X[0], 2).tolist(), np.round(X[1], 3).tolist(), "err dip", e1, "xfer", e2[:1], flush=True)
    ctx.mark(skill="sj_k2_group", i=i, err_dip=e1, err_xfer=e2[:1])
    bb[key] = (_k2_full(ctx, dip), _k2_full(ctx, xfer))
    return bb[key]


def k2_stroke_plan(ctx, i, j):
    """Stroke j of group i, planned at its start from the MEASURED body (root, lean) and knife-in-hand pose."""
    bb = ctx.blackboard
    key = f"k2_S{i}{j}"
    if key in bb:
        return bb[key]
    X = _k2_X(ctx)
    _, _, hq_close = _k2_shape(ctx)
    tq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in LR.trunk_names(ctx)}
    ko = FH.keep_outs(ctx, "R", table=True, boxes=dboxes(ctx, drawer_q(ctx)) if T_("k2dko", 0) else ())
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.cmd.index if n.startswith("R_")}
    e2 = []
    k = ctx.kin                                              # static tracking offset of the wrist now (measured - commanded)
    k.sync(ctx.obs["mj_qpos"])
    wm = k.wrist("R").p.copy()
    k.set_commanded(ctx.cmd.targets)
    k._fk()
    wc = k.wrist("R").p.copy()
    k.sync(ctx.obs["mj_qpos"])
    comp = T_("k2comp", 1.0) * (wm - wc)
    kk, sp = k2_stroke_knots(ctx, X, seed, tq, ko, hq_close, e2, K2DIPS[i][j], T_("k2sg", 1.0) * (1.0 if j % 2 == 0 else -1.0), comp=comp)
    print(f"SJ k2 stroke {i}{j} err", e2, "span mm", sp, "offset mm", np.round(1e3 * (wm - wc), 1).tolist(), flush=True)
    if T_("k2fp", 0):                                        # force-held stroke: chain B = the same stroke K2FDEEP deeper
        eb = []
        kb, _ = k2_stroke_knots(ctx, X, kk[0], tq, ko, hq_close, eb, K2DIPS[i][j], T_("k2sg", 1.0) * (1.0 if j % 2 == 0 else -1.0), comp=comp,
                                deep=T_("k2fdeep", 0.025))
        print(f"SJ k2 strokeB {i}{j} err", eb, flush=True)
        full = _k2_full(ctx, kk + kb)
        bb[key] = (full[:len(kk)], full[len(kk):])
        return bb[key]
    bb[key] = _k2_full(ctx, kk)
    return bb[key]


def k2_lay_plan(ctx):
    """Back to the pick's lift knots (upright trunk), down to where it lay, open, up."""
    down, close, lift, down_raw, tq = k2_pick_plan(ctx)
    _, hq_open, hq_close = _k2_shape(ctx)
    kn = [dict(x) for x in lift[::-1]] + [dict(close)]
    lay = _k2_full(ctx, kn)
    opn = dict(lay[-1])
    opn.update(hq_open)
    up = _k2_full(ctx, [dict(x, **hq_open) for x in down[:3][::-1]])
    return lay, [opn], up


def knife2_steps(after):
    cl = ("R_arm", "R_hand", "trunk")
    st = {"R_arm": 1.0, "R_hand": 1.0}
    steps = [
        Step("K2_reach", FH.JointPath(SIDE, lambda c: k2_pick_plan(c)[0], T=T_("k2_tr", 3.2), claims=cl, hold_s=0.15, stiff=st,
                                      name="sj_k2_reach", until=(_tip_touch if T_("kgate", 1) else None)), lane="R", after=after),
        Step("K2_close", FH.JointPath(SIDE, lambda c: [dict({n: float(c.cmd.targets[c.cmd.index[n]]) for n in k2_pick_plan(c)[1]},
                                                            **_k2_shape(c)[2])], T=0.7, claims=cl, hold_s=0.3,
                                      efforts=EFF, stiff=st, name="sj_k2_close"), lane="R", after="K2_reach"),
        Step("K2_lift", FH.JointPath(SIDE, lambda c: k2_pick_plan(c)[2], T=T_("k2_tl", 1.4), claims=cl, hold_s=0.1,
                                     efforts=EFF, stiff=st, name="sj_k2_lift"), lane="R", after="K2_close"),
    ]
    last = "K2_lift"
    for i in range(len(K2DIPS)):
        nm = f"K2_dip{i}"
        steps.append(Step(nm, FH.JointPath(SIDE, (lambda c, i=i: k2_group_plan(c, i)[0]), T=T_("k2_td", 3.2), claims=cl,
                                           hold_s=0.05, efforts=EFF, stiff=st, name=f"sj_k2_dip{i}"), lane="R", after=last))
        steps.append(Step(f"K2_x{i}", FH.JointPath(SIDE, (lambda c, i=i: k2_group_plan(c, i)[1]), T=T_("k2_tx", 1.6), claims=cl,
                                                   hold_s=0.15, efforts=EFF, stiff=st, name=f"sj_k2_x{i}"), lane="R", after=nm))
        last = f"K2_x{i}"
        for j in range(len(K2DIPS[i])):
            nm = f"K2_s{i}{j}"
            if T_("k2fp", 0):
                from _lib import forcepath as FP
                from _lib import wipe as WP
                steps.append(Step(nm, FP.ForcePath(SIDE, (lambda c, i=i, j=j: k2_stroke_plan(c, i, j)), T_("k2_ts", 2.4),
                                                   lambda c: WP.pair_force(c, "knife", "bread"), target=T_("k2fF", 0.8),
                                                   k=T_("k2fk", 0.3), b0=T_("k2fb0", 0.2), b_lim=(-0.3, 1.2),
                                                   active=tuple(TUNE.get("k2fact", [1, 7])), claims=cl, hold_s=0.0,
                                                   efforts=EFF, stiff=st, name=f"sj_k2_s{i}{j}"), lane="R", after=last))
            else:
                steps.append(Step(nm, FH.JointPath(SIDE, (lambda c, i=i, j=j: k2_stroke_plan(c, i, j)),
                                                   T=T_("k2_ts", 2.4), claims=cl,
                                                   hold_s=0.0, efforts=EFF, stiff=st, name=f"sj_k2_s{i}{j}"), lane="R", after=last))
            last = nm
    if T_("k2_stop", 0):
        return steps
    steps += [
        Step("K2_lay", FH.JointPath(SIDE, lambda c: k2_lay_plan(c)[0], T=T_("k2_tlay", 3.0), claims=cl, hold_s=0.2,
                                    efforts=EFF, stiff=st, name="sj_k2_lay"), lane="R", after=last),
        Step("K2_open", FH.JointPath(SIDE, lambda c: k2_lay_plan(c)[1], T=0.5, claims=cl, hold_s=0.1, stiff=st,
                                     name="sj_k2_open"), lane="R", after="K2_lay"),
        Step("K2_up", FH.JointPath(SIDE, lambda c: k2_lay_plan(c)[2], T=1.2, claims=cl, hold_s=0.05, stiff=st,
                                   name="sj_k2_up"), lane="R", after="K2_open"),
        Step("R_home3", JH.JointHome("R", T=T_("t_home3", 2.0), trunk=True,
                                     scene=("jar", "jar_lid", "plate", "knife", "bread")), lane="R", after="K2_up"),
    ]
    return steps


def r_off_knots(ctx):
    """Lift the R hand up and forward off the lap before the lid reach (without it the reach dragged the hand up the
    belly / chest: R hand -> Spine2 74 N at 30.6 s)."""
    ctx.kin.sync(ctx.obs["mj_qpos"])
    W = ctx.kin.wrist("R")
    hq = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in FH.hand_names(ctx.info, "R")}
    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.cmd.index if n.startswith("R_")}
    ko = FH.keep_outs(ctx, "R", table=True)
    kn = []
    for dp in TUNE.get("roff_dp", [[0.01, 0.03, 0.05], [0.03, 0.08, 0.10]]):
        sol = FH.solve(ctx, "R", Pose(np.asarray(W.p) + np.asarray(dp, float), np.asarray(W.R)), hq, ko, seed=seed, iters=150)
        seed = FH.arm_q(sol, "R", hq)
        print("SJ r_off err mm", round(1e3 * float(sol.pos_err_m), 1), flush=True)
        kn.append(dict(seed))
    return kn


def lid_lift_steps(ctx, after_R, after_L):
    from hoigenbench.skills import events as EV
    from hoigenbench.skills.executor import Retry, Skip
    from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
    from hoigenbench.skills.pinch import PinchCarry, PinchHold, PinchRelease, TripodPinch
    from hoigenbench.skills.reach import Reach
    from hoigenbench.skills.transport import Lift, Place, Present
    from hoigenbench.skills.twist import TwistStrokes
    sc = ctx.scene
    jar, lid = sc.obj("jar"), sc.obj("jar_lid")
    tz = float(sc.table_z)
    jar0 = np.asarray(jar.base, float).copy()
    spot = (float(jar0[0]), float(jar0[1])) if JAR_SPOT is None else tuple(JAR_SPOT)
    wrap = ctx.hands["L"].shape("wrap", radius=jar.radius_at(J_WRAP_H), obj=jar, thumb="body")
    tri = ctx.hands["R"].shape("tripod", radius=lid.radius_at(LID_H), h=LID_H, **({"axis_tilt_deg": float(TUNE["tat"])} if TUNE.get("tat") else {}))
    lid_axis = lambda c: (c.scene.obj("jar_lid").base, c.scene.obj("jar_lid").axis)   # noqa: E731
    sdone = lambda n: (lambda c: c.blackboard.get("steps", {}).get(n) in ("done", "failed", "skipped"))   # noqa: E731
    present_p = jar0 + np.asarray(LIFT_D, float)

    def present_goal(c):      # PMODE "here": hold the jar where the lift left it (measured once); "fixed": jar0 + LIFT_D upright
        g = c.blackboard.get("sj_present")
        if g is None:
            if PMODE == "here":
                o = c.scene.obj("jar")
                g = Pose(np.asarray(o.base, float).copy(), np.asarray(o.R, float).copy())
            else:
                g = Pose(present_p, np.eye(3))
            c.blackboard["sj_present"] = g
            c.mark(event="sj_present", p=[round(float(v), 4) for v in g.p])
        return g

    def clear(c):
        lb = np.asarray(c.scene.obj("jar_lid").base, float)
        return Pose(lb + np.array([0.0, 0.0, 0.05]), np.eye(3))

    def over(c):
        z = max(float(c.scene.obj("jar_lid").base[2]), tz + 0.12)
        return Pose(np.array([LID_SPOT[0], LID_SPOT[1], z]), np.eye(3))

    def reach_goal(c):        # the pinch lands at the stroke window's start (twist.stroke_start_az, planned once at
        az = None             # the lifted jar's measured pose and kept on the blackboard, where TwistStrokes finds it)
        if OAM is not None:
            c.blackboard["twist_other_arm_margin"] = float(OAM)
        if T_("waz", 1):
            from hoigenbench.skills.twist import stroke_start_az
            az = stroke_start_az(c, "R", "jar_lid", tri, mate="jar", direction=+1,
                                 edge_margin_deg=float(TWIST_LIFT_KW.get("edge_margin_deg", 5.0)))
            if "sj_waz" not in c.blackboard:
                c.blackboard["sj_waz"] = az
                w = c.blackboard.get("twist_window_jar_lid") or {}
                c.mark(event="sj_window", az=az, lo=w.get("lo"), hi=w.get("hi"), span=w.get("span"))
        return tri.wrist_for(c.scene.obj("jar_lid"), region=(LID_H, LID_AZ if az is None else az))
    st = [
        Step("L_reach_jar", Reach("L", goal=lambda c: wrap.wrist_for(c.scene.obj("jar"), region=(J_WRAP_H, J_WRAP_AZ)),
                                  shape=wrap, size=2 * jar.radius_at(J_WRAP_H), trunk=False, obj="jar", **L_REACH_KW),
             lane="L", after=after_L, on_fail=Retry("L_reach_jar", max=1)),
        Step("L_grasp_jar", WrapGrasp("L", "jar", wrap, grip=T_("lgrip", 0.5)), lane="L",
             after="L_reach_jar", overlap_s=0.15, on_fail=Retry("L_reach_jar", max=1)),
        Step("L_hold_jar", Hold("L", "jar", wrap, mass_kg=T_("lmass", 1.5), lose_s=1e6, **L_HOLD_KW),
             lane="L_hand", after="L_grasp_jar", until=sdone("L_place_jar"), guard_trunk=True),
        Step("L_lift", Lift("L", "jar", dz=float(LIFT_D[2]), T=T_("tlift", 1.0), lifted_frac=T_("lfrac", 0.45), toward_body=T_("ltb", 0.04),
                                 stiff_arm=T_("lstiff", 1.1)), lane="L", after="L_grasp_jar", on_fail=Skip()),
        *(() if not T_("pres", 0) else (Step("L_present", Present("L", "jar", goal=present_goal, hold_T=None, free_yaw=bool(T_("pfy", 1)),
                                  stiff_arm=T_("brace", 1.3)), lane="L", after="L_lift", overlap_s=T_("pov", 0.0),
             until=sdone("R_lid_off"), guard_trunk=True),)),
        *((Step("R_off", FH.JointPath("R", r_off_knots, T=T_("roff_T", 0.9), hold_s=0.0, name="sj_r_off"), lane="R", after=after_R,
                when=EV.all_of(lambda c: c.blackboard.get("steps", {}).get("L_lift") in ("done", "skipped", "failed"),
                               EV.held_for(EV.stationary("jar", v=0.01, w=0.1), 0.5))),) if T_("roff", 0) else ()),
        Step("R_reach_lid", Reach("R", goal=reach_goal, shape=tri,
                                  size=2 * lid.radius_at(LID_H), obj="jar_lid",
                                  other_arm_clear=0.005 if OAM is None else float(OAM), stiff_arrive=1.0,
                                  tilt_fail_deg=80.0, lift=T_("rlift", 0.04), standoff=T_("rstand", 0.05), lead=T_("rlead", 0.04),
                                  **({"via": TUNE["rvia"]} if TUNE.get("rvia") else {})), lane="R", after="R_off" if T_("roff", 0) else after_R,
             on_fail=Retry("R_reach_lid", max=4),
             when=EV.all_of(lambda c: c.blackboard.get("steps", {}).get("L_present" if T_("pres", 0) else "L_lift")
                            in (("active",) if T_("pres", 0) else ("done", "skipped", "failed")),
                            EV.held_for(EV.stationary("jar", v=0.01, w=0.1), 0.5))),
        Step("R_pinch_lid", TripodPinch("R", "jar_lid", tri, **PINCH_KW), lane="R", after="R_reach_lid",
             on_fail=Retry("R_reach_lid", max=4)),
        Step("R_unscrew", TwistStrokes("R", "jar_lid", lid_axis, tri, direction=+1, mate="jar", trunk=False,
                                       thread_torque=True, **TWIST_LIFT_KW),
             lane="R", after="R_pinch_lid", until=EV.held_for(JAR_FREE, T_("tfree", 0.0)), on_fail=Retry("R_reach_lid", max=10)),
        # re-close the tripod on the freed lid before lifting it (the stroke-end release knocked it off the jar)
        *((Step("R_repinch", TripodPinch("R", "jar_lid", tri, **PINCH_KW), lane="R", after="R_unscrew", on_fail=Skip()),)
          if T_("repinch", 1) else ()),
        Step("R_lid_off", PinchCarry("R", "jar_lid", goal=clear, T=0.6, **LID_GRIP), lane="R",
             after="R_repinch" if T_("repinch", 1) else "R_unscrew", on_fail=Retry("R_reach_lid", max=4)),
        Step("R_lid_over", PinchCarry("R", "jar_lid", goal=over, T=1.0, **LID_GRIP), lane="R", after="R_lid_off",
             on_fail=Skip()),
        Step("R_lid_place", PinchCarry("R", "jar_lid", goal=lambda c: Pose(np.array([LID_SPOT[0], LID_SPOT[1], tz + 0.002]),
                                                                        np.eye(3)),
                                       T=1.0, lower_to_contact=True, **{**LID_GRIP, **LID_PLACE_KW}), lane="R",
             after="R_lid_over", on_fail=Skip()),
        Step("R_lid_settle", PinchHold("R", "jar_lid", tri, grip_mode="depth"), lane="R", after="R_lid_place",
             until=EV.held_for(EV.stationary("jar_lid", v=0.004, w=0.05), 0.25), timeout_s=1.2, on_fail=Skip()),
        Step("R_lid_release", PinchRelease("R", "jar_lid", tri, **LID_RELEASE_KW), lane="R", after="R_lid_settle",
             on_fail=Skip()),
        Step("L_place_jar", Place("L", "jar", spot_xy=spot, T=1.0), lane="L", after="L_present" if T_("pres", 0) else "L_lift",
             when=sdone("R_lid_off"), on_fail=Skip()),
        Step("L_jar_release", Release("L", "jar", wrap, T=0.6, up=0.02), lane="L", after="L_hold_jar", on_fail=Skip()),
        Step("L_home", (LandUpHome("L", T=T_("t_lhome", 1.8), scene=("jar", "jar_lid", "plate", "knife"), up=TUNE.get("lup", TUNE["lk2"]))
                        if TUNE.get("lhome_up") and TUNE.get("lk2") else
                        JH.JointHome("L", T=T_("t_lhome", 1.8), scene=("jar", "jar_lid", "plate", "knife"))), lane="L",
             after="L_jar_release"),
        *((Step("L_lap2", FH.JointPath("L", l_lap2_knots, T=T_("t_lk2", 1.2), hold_s=0.05, name="sj_l_lap2"), lane="L",
                after="L_home"),) if TUNE.get("lk2") and not TUNE.get("lhome_up") else ()),
    ]
    if not T_("knife2", 1):
        st.append(Step("R_home3", JH.JointHome("R", T=T_("t_home3", 2.0), trunk=True,
                                               scene=("jar", "jar_lid", "plate", "knife", "bread")),
                       lane="R", after="R_lid_release"))
    else:
        st += knife2_steps("R_lid_release")
    return st
