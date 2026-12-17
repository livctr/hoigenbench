"""cabinet_knob reference plan (task v5-v11, 2026-12-10/11; the v10 / v11 settings are in the knob blocks below).
v8 (2026-12-11): the driver set-down at hand roll -35 from V2 on (SD4_ROLL2; IK with scapulohumeral rhythm w 1.2,
SD_RHY / SD_RHW: no shrug; thumb beside the handle, not under it) opens the THUMB first (SD_THUMB1) at tip z 0.955 so it
settles in the tray without a toss; R retreats back toward the body, rests in the lap with a relaxed hand (R_low,
CANON2_LOWH) while L shuts the door, then rises via the retreat pose (CANON2_VIA) to the c2 reach: no raised parked arm.
Before (official 85.75, all of E1-E7): drawer-knob pinch solved with the open door leaf (swept along the pull) as a
plan-time obstacle, phi 225, pull 0.182 (palm off the leaf: 132 N -> < 10 N), elbow-low row in the c2 carry IK (no 2.3 s
wing), p2 re-pinch reach upper-arm elevation <= 80 (no 1.25 s wing), L knob pinch 7.5 N. Before that (official 84.5, all
of E1-E7; rhythm again L_rel..c2_wait: no clavicle window left): IK scapulohumeral rhythm until p2_wait (no shrug / chest
contact in the door opening), canonical joint-space re-entry of both arms before the screw stage (CANON), knob de-spin
frame for the c2 / c1 door-shut pinches (SPIN_FIX); 83.25 before: both homes are joint-space min-jerk paths to the t-0
arm targets (_jhome, HOME_JP*), no Home skill: the R / L arm-trunk 639 / 382 N homing contacts are gone, the door stays
within 2 deg. v7 (official 83.25, all of E1-E7; 82.5 before the L_close degree fix + fresh-start homes): POST=4 chain:
driver out (counter-twist -8), lean 10, carry right of the cab into the desk tool tray on the drawer top (tip
(0.54,0.16,0.95) yaw 100 tilt 20 roll -60), open + retreat up, L carries the door to 80, R pinch carries c2 / c1 to
shut, homes; bench stage exit at ph_end; dev knobs pinned below. v5 (2026-12-10, partial: E1 + E2 + E3 + E6, official
27.29 with env post0 at the butt, 26.57 before; v4: 11.64): drawer shut by the R hand holding the driver right after the
lift (FrontPush); drawer = R pad pinch on the round knob + PadPinchPull (dk_stage); drawer pull 196 -> 26 N (HOOK_SYNC,
T_DOPEN 3, LEAD 0.015), trunk leans, R_up. Task plan (one chain, official start, no assists): every pose from obs /
scene constants.
  A door_open_chain  (ck_door): R pad pinch on the knob carries the door 0 -> 37, re-pinch -> 78, inner-face push -> 110.
  B drawer           R overhand two-finger hook behind the bar (utensils_in_drawer's DrawerHookOpen, mirrored for R),
                     pulls the drawer to its stop (0.30 m): the driver's holder comes out to the table edge.
  C pick + strokes   (bench plans ck_kz + ck_kg on the task scene): powerwrap pick off the holder, lift, L pad pinch
                     on the knob (frozen target) + R present / land / strokes until the obs turn count says seated.
Knob values are pinned here (os.environ.setdefault before the modules load: the copied modules read them at import).
The copied modules: ck_ku / ck_kz / ck_kg / ck_door (sed copies: object 'tool' -> 'driver', holder 'post*' ->
'drawer_drawer_ins_*', bench_scene -> ck_bs (ENV None: every bench read-back skipped))."""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for k, v in dict(QS_TAGS="p2", QS_SHIFT_P2="0,7.1,-3.8", QS_VCLOSE="0.06", QS_OPEN="0.006", QS_TAPP="0.4", QS_KF="15", T_PULL2="3.0", S_IN="0.12", T_PUSH="2.5",
                 SPIN_L="1", RSYNC_Q="rsync_q.json", RSYNC_H="1", RSYNC_T="3.80", DC_T="3.5", DC_TP="1.55", DC_BLEND="2.0", DC_WZ="1.06").items():   # 2026-12-11 (v11): quick p2 re-pinch (one seat cycle, no reach settle: held door wing 4.5 s -> longest still 0.85 s), door push 12 cm in from the free edge (no upper arm on the chest: 216 -> 3 N), knob de-spin for the L brace, R arm + hand joint-space sync to the tuned drawer start (rsync_q.json) at the tuned time, slower drawer-close pre / push
    os.environ.setdefault(k, v)
for k, v in dict(SD_RET="0,0,0.05,-0.08,0.08,0.06,-0.14,0.16,0.06", SD_TRET="2.4").items():   # 2026-12-11 (v11): the post-set-down retreat ends forward / inward (was 22 cm back toward the body: R elbow > 10 cm behind the shoulder 5.8 -> 2.1 s), slower (2.4 s)
    os.environ.setdefault(k, v)
for k, v in dict(RELSKIP="1", OUT_ELOW="1", ELEV_TAGS="p2,c2", TURN_ELOW_DZ="0.08", TURN_ELOW_W="0.6", TURN_ELOW_PH="turn,hold,tk", ELOW_C2DZ="0.10", ELOW_W="1.5",
                 DC_LITTLE_E="0.5").items():   # 2026-12-11 (v11, 87.0): no re-release after the seating stroke, elbow-low stroke knots + driver pull-out + c2 carry, c2 reach elev 80, little-finger effort 0.5 while the fist pushes the drawer
    os.environ.setdefault(k, v)
for k, v in dict(DP_UPKO="1", EOUT_TAGS="p1", EOUT_DX="-0.04", EOUT_DY="-0.05", EOUT_W="0.5", DC_BMEAS="2", DC_BACK="0.008,0.04", DC_BT="0.9", DC_BACK2="-0.06,0.0",
                 RCANON_AFTER="R_dcback2", LSEAT_AFTER="R_dcback2", SDR_ELEV="75").items():   # 2026-12-11 (v11): door-knob pull p1 with the elbow out (no upper arm on the chest), upper-arm keep-out in the door push, drawer push ends with the hand on the drawer face, back-off from the MEASURED wrist (lift with slight forward pressure, then 6 cm toward the body: no drag / no unit-edge press), post-put-down retreat with the upper arm low (no wing)
    os.environ.setdefault(k, v)
for k, v in dict(SD4_YAW="105", SD4_V1="0.42,-0.10,0.90", SD4_V2="0.52,-0.16,0.83", SD4_V3="0.54,-0.18,0.785", SD4_P="0.54,-0.18,0.750", SD4_TILT="8",
                 SD_ELOW_DZ="0.08", SD_RET="0,0,0.05,-0.10,0.03,0.05,-0.22,0.10,0.05", HOME_DQR="R_shoulder_flex=-3", DC_BACK="0.0,0.03",
                 SD_TOPEN="0.8", T_SDD="0.9").items():   # 2026-12-11 (v11): put-down into the lined tool tray on the 0.74 m side table (bent elbow, hand ~15 cm below the shoulder, elbow-low IK row), flatter tilt (no COM drop at release), smaller drawer back-off lift (drawer stays shut), R home 3 deg lower (hand clear of the table underside: E7)
    os.environ.setdefault(k, v)
for k, v in dict(DC_WZ="0.96", LSEAT_AFTER="R_dcback", DC_BACK="0.02,0.07", SD4_V1="0.47,0.09,1.015", SD4_V2="0.52,0.14,0.995",
                 T_V1="1.2", T_V2="0.8", T_V3="0.6", SD_THUMB1="0.35", SD_TOPEN="0.5", T_SDD="0.6", T_PULL2C="1.8", ELOW_DZ="0.10").items():   # 2026-12-11 (v10; + faster release / c2 carry, lower c2 elbow): the 38 s push shuts the drawer itself (E6 40.9, no later bump), L brace seat after the R back-off, lower / faster tray carry (no shrug)
    os.environ.setdefault(k, v)
for k, v in dict(TOOL="driver", TARGET="cab", CYCLES="9", AIM="1.15", SENSE="arm", TURN_N="6.5", T_TURN="2.5", TURNB="85", V2="1",
                 BACK_OUT="0.010", NCORR_X="2", T_CORR="0.6", TIGHT_MIN="92", STOP_TURN="133", AX="0", SG="-1", PHI="270",
                 PT="pads", FDI="1", VIA_IN="0.06", S_IN="0.08", QB="78", Q2="108.5", F_MAX="12",
                 LOPEN="1", Q_OPEN="113", T_OPEN="1.5", LNKN="4", KREF="107",
                 POST="4", OUT_TW="-8", T_OUT2="3.0", SD_LEAN="10",
                 DK_EDGE="0.5", SD4_YAW="100", SD4_V1="0.47,0.09,1.04", SD4_V2="0.52,0.14,1.01",
                 SD4_V3="0.535,0.145,0.985", SD4_P="0.535,0.145,0.955", T_V1="1.8", T_V2="1.0",
                 T_V3="0.8", SD_RET="0,0,0.04,-0.10,-0.08,0.02,-0.20,-0.20,-0.15", SD4_TILT="20", SD4_ROLL="-60", SD4_ROLL2="-35", SD_RHY="1", SD_RHW="1.2",
                 HOME_FRESH_L="1", T_LH="2.5", HOME_FRESH_R="1", T_RH="3.0",
                 HOME_JPL="3.0", HOME_JPONLYL="1", HOME_JPR="1.8", HOME_JPONLYR="1", HOME_JPMR="0.2,0,50", T_PULL1="1.4",
                 CANON="1", RHY_OFF_AFTER="p2_wait", SPIN_FIX="1", RHY2_ON_AFTER="L_rel", RHY2_OFF_AFTER="c2_wait",
                 SPIN_FLAG="kg_open",
                 T_SIT="2.6", DC_BLEND="1.0", DC_BFROM="1", DC_FRESH="2", DC_KEEPP0="1", PRES_SETTLE="0.6", TURN_RHY="1", CANON2="1", CANON2_T="1.2", CANON2_LOW="0", CANON2_LOWW="0.5", CANON2_AFTER="L_rel", CANON2_LOWH="1", CANON2_VIA="1", LC_AFTER="R_sd_retreat", SD_TRET="2.0", SD_THUMB1="0.6", DK_LEAF="1", DK_PHI="225", DK_LEAFS="0.85", DK_Q="0.182", ELOW_TAGS="c2", ELOW_DZ="0.06", ELOW_W="0.3", ELEV_TAGS="p2", ELEV_DEG="80", FG_L="7.5", LPUSH="1", KG_SHIFT="3", LC_DEGFIX="0", QL="94", T_PULL2C="2.5",
                 CANON2_R="R_clav_elev=10.05;R_clav_prot=3.55;R_shoulder_flex=29.90;R_shoulder_abd=76.78;R_shoulder_rot=-4.95;R_elbow_flex=84.38;R_forearm_pron=27.39;R_wrist_flex=51.50;R_wrist_dev=24.56",
                 ).items():   # 85.75: blended fresh-IK drawer push, slower sit-back, R_present waits for the held door, rhythm in the stroke sweeps, R waits low before c2; v7: drawer-pull edge 0.5, POST=4 tray put-down: L re-presses the door to its stop; 85 deg strokes
    os.environ.setdefault(k, v)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import ck_door as CD  # noqa: E402
import ck_kg as KG  # noqa: E402
from _lib import stageplan as SP, jointpath as JP  # noqa: E402
from _lib.knobs import knob  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills import motion as M  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import ArmDriver, write  # noqa: E402

DRAWER = "drawer"
ASSUME = {}       # gate only: trunk targets assumed in the hook IK
STAGE = os.environ.get("CK_STAGE", "all")      # dev: "door" | "drawer" | "all"
# ---- B: the R drawer hook (utensils_in_drawer's DrawerHookOpen, mirrored: R hand, index -> little along +x) ----
HOOK_MCP, HOOK_CURL = 1.0, 0.7
HOOK = {f"R_{f}_{j}": v for f in ("index", "middle", "ring", "little") for j, v in (("mcp_flex", HOOK_MCP), ("curl", HOOK_CURL))}
HOOK.update({f"R_{f}_{j}": v for f in ("ring", "little") for j, v in (("mcp_flex", 1.3), ("curl", 1.4))})
HOOK.update({"R_index_mcp_abd": 0.0, "R_thumb_cmc_flex": 0.0, "R_thumb_cmc_abd": -0.3, "R_thumb_cmc_opp": 0.0,
             "R_thumb_mcp_flex": 0.1, "R_thumb_ip_flex": 0.1})
XO = knob("D_XO", 0.06)    # v5: toward the bar's near end (bar.al = -y)
UPV = np.array([float(v) for v in str(knob("D_UPV", "0,0,1")).split(",")])   # hook approach direction (straight down)
HYAW = math.radians(knob("D_HYAW", 40.0))   # v5: the hook frame turned about z (the side-facing bar: metacarpals forward-right, not +x)
PRE_DZ, PRE_GAP, HOOK_DZ, PULL_D, LEAD = 0.035, 0.004, knob("D_HDZ", -0.025), 0.006, knob("D_LEAD", 0.015)   # LEAD 0.03 -> 0.015 (196 N peak at 0.03)
IN_GAP = knob("D_INGAP", 0.009)    # the pads move this far behind the bar's back while coming down (4 mm missed in front)
T_REACH, T_IN, T_OPEN, T_OUT = knob("T_DREACH", 1.6), 0.5, knob("T_DOPEN", 3.0), 0.7
OUT_GAP, OUT_DZ, PUSH_GAP = knob("D_OGAP", 0.0), knob("D_ODZ", 0.13), 0.016   # was 0.006 / 0.05: the fingers pushed the front (0.195 -> 0.092)
LEAN_B, LEAN_F = knob("LEAN_B", -8.0), knob("LEAN_F", 10.0)
DBG_HOOK = int(knob("DBG_HOOK", 0))
HOOK_KO = int(knob("HOOK_KO", 0))
HOOK_SYNC = int(knob("HOOK_SYNC", 1))
LB_AFTER = knob("LB_AFTER", "R_dreach")    # trunk lean (deg) while pulling / for the pick
from _lib import seatlean as SL  # noqa: E402


class _SetStiff(Skill):   # one-tick stiffness reset (no claims)
    name = "set_stiff"

    def __init__(self, group, s):
        self.group, self.s = group, float(s)

    def start(self, ctx):
        pass

    def step(self, ctx):
        ctx.cmd.stiff(self.group, self.s)
        return Status.DONE
Q_OPEN = knob("Q_DOPEN", 0.185)    # 0.14 -> 0.22: the R pick of the driver needs it ~9 cm nearer (gk gate: err 47 -> 0 mm)


def unit(v):
    v = np.asarray(v, float); return v / max(np.linalg.norm(v), 1e-12)


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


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


def hook_frame(ctx, hand_q, side="R", fingers=("Index", "Middle")):
    k, pre = ctx.kin, ("RightHand" if side == "R" else "LeftHand")
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hand_q); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    ix, pk = k.body_pose(f"{pre}Index1").p, k.body_pose(f"{pre}Pinky1").p
    f = unit(k.body_pose(f"{pre}Middle1").p - W.p)
    a = unit(pk - ix); a = unit(a - f * (a @ f))
    seg = [(k.body_pose(f"{pre}{g}4").p, np.asarray(k.site(f"{pre}{g}End"), float)) for g in fingers]
    d = unit(np.mean([unit(b - a_) for a_, b in seg], 0)); d = unit(d - a * (a @ d))
    pn = unit(np.cross(d, a)) * (1.0 if side == "R" else -1.0)
    p = np.mean([0.5 * (a_ + b) for a_, b in seg], 0) + 0.0065 * pn
    k.sync(ctx.obs["mj_qpos"])
    return W.R.T @ (p - W.p), W.R.T @ pn, W.R.T @ a


def frame_pose(loc, c, pairs):
    (l1, w1), (l2, w2) = pairs
    A = np.stack([l1, l2, np.cross(l1, l2)], 1); B = np.stack([w1, w2, np.cross(w1, w2)], 1)
    U, _, Vt = np.linalg.svd(B @ np.linalg.inv(A))
    Rm = U @ Vt
    return Pose(np.asarray(c, float) - Rm @ loc, Rm)


def hook_pose(ctx, q, dz=0.0, gap=0.0):
    """R overhand hook: distal pads `gap` behind the bar's back, `dz` above its axis, pads toward the person, index -> little along +x."""
    bar, (loc, pn_l, a_l) = ctx.blackboard["ck_bar"], ctx.blackboard["ck_hookf"]
    c = bar.at(q) + XO * bar.al + dz * UPV - (bar.r + gap) * bar.n
    ch, sh = math.cos(HYAW), math.sin(HYAW); Rz = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1.0]])
    return frame_pose(loc, c, [(pn_l, Rz @ bar.n), (a_l, Rz @ bar.al)])


def hand_force(ctx, parts, pre):
    f = np.zeros(3)
    for c in ctx.obs["contacts"]:
        if c["a"].startswith(pre) and c["b"] in parts:
            f += c["force"] * np.asarray(c["normal"], float)
        elif c["b"].startswith(pre) and c["a"] in parts:
            f -= c["force"] * np.asarray(c["normal"], float)
    return f


def ik_target(goal_fn, hand_q, side="R", parts=(DRAWER,)):
    def f(ctx):
        k = ctx.kin
        if "ck_bar" not in ctx.blackboard:
            ctx.blackboard["ck_bar"] = Bar(ctx); ctx.blackboard["ck_hookf"] = hook_frame(ctx, HOOK)
        G = goal_fn(ctx)
        ko = k.default_keep_outs(ctx.scene, side, grasp=parts, cross_body=True, mounted="geom", containers="exact")
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets)
        if ASSUME:
            k.set_commanded(ASSUME)
        sol = k.solve(side, G, keep_out=ko, hand_q=hand_q, iters=200, restarts=True, err="final")
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="ik_target", side=side, pos_mm=round(1e3 * sol.pos_err_true_m, 1),
                 rot_deg=round(math.degrees(sol.rot_err_true_rad), 1), pen_mm=round(1e3 * sol.penetration_m, 1))
        k.set_commanded(sol.targets); k.mj.mj_kinematics(k.m, k.d)
        print("S11LF FK goal", np.round(G.p, 3), "wrist", np.round(k.wrist(side).p, 3), "idx4", np.round(k.body_pose("RightHandIndex4").p, 3),
              {n: round(math.degrees(v)) for n, v in sol.targets.items() if n.startswith("R_") and any(j in n for j in ("forearm", "wrist", "elbow"))}, flush=True)
        k.sync(ctx.obs["mj_qpos"])
        print(f"S11LF drawer reach IK err {1e3 * sol.pos_err_true_m:.1f} mm rot {math.degrees(sol.rot_err_true_rad):.1f} pen {1e3 * sol.penetration_m:.1f}", flush=True)
        return {n: v for n, v in sol.targets.items() if n.startswith(side + "_")}, G, hand_q
    return f


class _FnTrack:
    def __init__(self, fn):
        self.fn = fn

    def at(self, t):
        return self.fn(t)


class DrawerHook(Skill):
    """Hooked fingers down behind the bar, pull (or push shut) riding the measured slide, unhook, lift out."""
    def __init__(self, side="R", q_goal=None, T=None, name="drawer_hook", timeout_s=9.0):
        self.side, self.claims, self.timeout_s = side, (f"{side}_arm", f"{side}_hand"), timeout_s
        self.qg, self.T, self.name = (Q_OPEN if q_goal is None else float(q_goal)), (T_OPEN if T is None else float(T)), name
        self.t_expected_end = None

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self); drv.wrist_cmd, drv.mode = None, None
        if HOOK_SYNC:    # the driver's filter / warm start still held the door chain's arm posture (JointPathReach wrote the joints
            # itself): the first ticks swung the arm through that posture (abd 11, pron -46) and the hand landed 8 cm left of the bar
            ix = ctx.cmd.index
            qc = {n: float(ctx.cmd.targets[ix[n]]) for n in ix if n.startswith(self.side + "_") and n in (drv.targets or {})}
            if qc:
                drv.targets = dict(drv.targets, **qc); drv._qs_prev = dict(qc); drv.vel = {}
        drv.to_wrist(ctx, rebase=True); drv.homing = False
        if HOOK_KO:      # the tracking IK inherited a stale keep-out set (the hand jumped 8 cm off the bar in 0.1 s): use the hook's own
            drv.keep_out = ctx.kin.default_keep_outs(ctx.scene, self.side, grasp=(DRAWER,), cross_body=True, mounted="geom", containers="exact")
        self._ctx = ctx
        self.q0 = drawer_q(ctx); self.qc = self.q0
        self.push = self.qg < self.q0
        self.dz, self.gap, self.peak = PRE_DZ, PRE_GAP, 0.0
        W = drv.commanded_wrist(ctx)
        self.e0 = np.asarray(W[0], float) - np.asarray(hook_pose(ctx, self.q0, self.dz, self.gap).p, float)
        self.t0, self.t1, self.t2 = ctx.t, None, None
        self.phase = "in"
        k = ctx.kin; k.sync(ctx.obs["mj_qpos"])
        print("S11LJ hook start t %.2f cmd wrist" % ctx.t, np.round(W[0], 3), "act wrist", np.round(k.wrist(self.side).p, 3), "pre goal", np.round(hook_pose(ctx, self.q0, self.dz, self.gap).p, 3), flush=True)
        drv.track = _FnTrack(self.wrist_goal)
        self.t_expected_end = ctx.t + T_IN + self.T + T_OUT + 0.5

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
        ctx.cmd.stiff(f"{self.side}_hand", 1.0); ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        q, t = drawer_q(ctx), ctx.t
        bar = ctx.blackboard["ck_bar"]
        F = hand_force(ctx, (DRAWER, f"{DRAWER}_drawer"), "RightHand" if self.side == "R" else "LeftHand")
        self.peak = max(self.peak, float(F @ bar.axis))
        if self.phase == "in":
            u = M.minjerk((t - self.t0) / T_IN)
            self.dz = PRE_DZ + (HOOK_DZ - PRE_DZ) * u
            self.gap = PRE_GAP + (IN_GAP - PRE_GAP) * min(1.0, 2.0 * u)
            if u >= 1.0:
                self.phase, self.t1 = "pull", t
                k = ctx.kin; k.sync(ctx.obs["mj_qpos"])
                print("S11LJ hook in-end t %.2f bar" % t, np.round(bar.at(q), 3), "idx4", np.round(k.body_pose("RightHandIndex4").p, 3),
                      "mid4", np.round(k.body_pose("RightHandMiddle4").p, 3), "goal", np.round(self.wrist_goal(t)[0], 3), "wrist", np.round(k.wrist(self.side).p, 3), flush=True)
        elif self.phase == "pull":
            s = t - self.t1
            self.gap = IN_GAP + ((PUSH_GAP if self.push else -PULL_D) - IN_GAP) * M.minjerk(s / 0.3)
            prof = self.q0 + (self.qg - self.q0) * M.minjerk(s / self.T)
            self.qc = max(prof, q - LEAD) if self.push else min(prof, q + LEAD)
            if s >= self.T and (abs(q - self.qg) <= (0.004 if self.push else 0.01) or s > self.T + 0.8):
                self.phase, self.t2, self.gap2 = "out", t, self.gap
                self.qc = max(q, 0.0) if self.push else max(q, self.qc - PULL_D)
                print(f"S11LF drawer {self.name} q {q:.3f} peak {self.peak:.1f} N t {t:.2f}", flush=True)
        elif self.phase == "out":
            u = (t - self.t2) / T_OUT
            self.gap = self.gap2 + ((PRE_GAP if self.push else OUT_GAP) - self.gap2) * M.minjerk(u / 0.35)
            self.dz = HOOK_DZ + (OUT_DZ - HOOK_DZ) * M.minjerk((u - 0.2) / 0.8)
            if u >= 1.0:
                drv.update(ctx)
                return Status.DONE
        drv.update(ctx)
        if DBG_HOOK and t - self.t0 < 0.2:
            ix = ctx.cmd.index
            nm = [n for n in ix if n.startswith(self.side + "_") and any(j in n for j in ("shoulder", "elbow", "forearm", "wrist", "clav"))]
            print("S11LJ tick %.3f" % t, {n[2:]: round(math.degrees(float(ctx.cmd.targets[ix[n]]))) for n in nm}, "goal", np.round(self.wrist_goal(t)[0], 3), drv.mode, type(drv.track).__name__, flush=True)
        return Status.RUNNING


UP_DZ, UP_DY = knob("UP_DZ", 0.15), knob("UP_DY", -0.10)


def up_goal(c):
    """The R hand up over the open drawer, clear of its front, before the forward lean (the lean carried the idle hand into
    the front and pushed the drawer shut 0.195 -> 0.11)."""
    p = np.asarray(c.scene.obj("driver").pos, float) + np.array([0.0, UP_DY, UP_DZ])
    return [Pose(p, ArmDriver.of(c, "R").commanded_wrist(c)[1])]


def drawer_stage(ctx):
    res = ik_target(lambda c: hook_pose(c, drawer_q(c), PRE_DZ, PRE_GAP), HOOK)(ctx)    # solved at build (rest posture, drawer shut)
    pre = lambda c: res
    return SP.Stage("drawer_open", [
        SP.Raw(Step("R_dreach", JP.JointPathReach("R", pre, T=T_REACH, pre=(0.0, -0.02, 0.04), hand_window=(0.2, 0.8)), lane="R", after=SP.AUTO)),
        SP.Raw(Step("R_dopen", DrawerHook("R"), lane="R", after="R_dreach")),
        # sit back a little while pulling (hook IK at q 0.20: 46.7 mm short upright, 2.4 mm at -8 deg), then lean
        # forward for the pick off the holder (gk gate: R_pw_reach 4 mm at +10 deg); sit up after the lift (KG stage)
        *([SP.Raw(Step("T_lback", SL.SeatedLean(LEAN_B, T=1.0, until=lambda c: True, back=False), lane="trunk", after=LB_AFTER))] if LEAN_B else []),
        *([SP.Move("R_up", "R", goals=up_goal, T=1.0, after="R_dopen", plan_kw=dict(posture="adl"))] if UP_DZ else []),
        SP.Raw(Step("T_lfwd", SL.SeatedLean(LEAN_F - LEAN_B, T=1.2, until=lambda c: c.blackboard.__setitem__("ck_lf", True) or True, back=False), lane="trunk", after=("R_up" if UP_DZ else "R_dopen")))],
        exit=lambda c: (drawer_q(c) >= 0.12, f"drawer q {drawer_q(c):.3f}"))


# ---- v5: the round drawer KNOB (ENERYDA 35 mm, axis = out of the side-facing front) taken by an R pad pinch on its head,
# pulled along the slide with padpinch.PadPinchPull (seat + monitored straight pull + re-grips), then released ----
from _lib import padpinch as PD, finehand as FH  # noqa: E402
DKNOB = int(knob("D_KNOB", 1))
KH = np.array([0.0175, 0.0175, 0.007]); KORG = (0.0, 0.0, 0.028)          # the knob head (handle frame: z out of the front)
KOBST = [(np.array([0.0, 0.0, -0.0375]), np.eye(3), np.array([0.16, 0.16, 0.0095])),   # the drawer front (rel. head centre)
         (np.array([0.0, 0.0, -0.0175]), np.eye(3), np.array([0.007, 0.007, 0.0105]))]  # the stem
if int(knob("DK_STEM", 0)):      # pinch the stem BEHIND the head (the head is the stop for the pull)
    KH = np.array([0.007, 0.007, 0.0105]); KORG = (0.0, 0.0, 0.0105)
    KOBST = [(np.array([0.0, 0.0, -0.020]), np.eye(3), np.array([0.16, 0.16, 0.0095])),
             (np.array([0.0, 0.0, 0.0175]), np.eye(3), np.array([0.0175, 0.0175, 0.007]))]
GK = {}
DK_Q = knob("DK_Q", 0.253)          # slide travel that brings the driver handle to ~(0.36, 0.107) (plan-time gate)


def dk_axis(ctx):
    return unit(ctx.info["constants"]["objects"][DRAWER]["joint"]["axis_world"])


def dk_grasp(ctx):
    if "g" not in GK:
        pos, Rm = PD.obj_pose(ctx, DRAWER)
        phi = knob("DK_PHI", 210.0)
        obst = list(KOBST)
        if int(knob("DK_LEAF", 0)):     # opt-in: the open door leaf, swept along the pull, as a plan-time obstacle (palm clearance)
            p0, ed, no, W, _ = CD.frame(ctx)
            c = ctx.info["constants"]["objects"][CD.CAB]
            H = float(c["door_height"]); z = np.array([0.0, 0.0, 1.0]); ed = unit(ed); no = unit(np.cross(ed, z))
            cw = p0 + ed * W / 2 + z * (H / 2) + no * knob("DK_LEAFN", 0.0)
            Rb = Rm.T @ np.stack([ed, no, z], 1)
            hb = np.array([W / 2, 0.009 + knob("DK_LEAFI", 0.005), H / 2])
            ad = Rm.T @ dk_axis(ctx)
            for s in np.linspace(0.0, (DK_Q + 0.01) * knob("DK_LEAFS", 1.0), int(knob("DK_LEAFK", 6))):
                obst.append((Rm.T @ (cw - pos) - np.asarray(KORG) - ad * s, Rb, hb))
            print("S11MV LEAF cw", np.round(cw, 3), "knob", np.round(pos, 3), "ad", np.round(dk_axis(ctx), 3), "c_k", np.round(obst[2][0], 3), flush=True)
        gs = PD.plan(ctx, "R", KH, int(knob("DK_AX", 1)), sign=int(knob("DK_SG", 1)), obstacles=obst, origin=KORG, pose=(pos, Rm),
                     top=int(knob("DK_TOP", 1)), phis=None if phi < 0 else [math.radians(phi)], margin=knob("DK_MARG", 0.003))
        for g in gs:
            print("S11MV DKCAND", round(math.degrees(g.phi)), round(g.cost, 3), g.ik, getattr(g, "parts", None) and {k: v for k, v in g.parts.items() if "clear" in k}, flush=True)
        GK["g"] = gs[0]
        print("S11MK DKGRASP", round(math.degrees(gs[0].phi)), gs[0].ik, flush=True)
    return GK["g"]


def _canon0_items():   # opt-in: R arm joint path to a tuned run's posture at the pick start (27.7 s) after R_dkoff: the pick starts canonical
    if not int(knob("CANON0", 0)):
        return []
    q = {kv.split("=")[0]: math.radians(float(kv.split("=")[1])) for kv in str(knob("CANON0_R", "R_clav_elev=-2.28;R_clav_prot=-11.80;R_shoulder_flex=36.70;R_shoulder_abd=-4.80;R_shoulder_rot=-30.77;R_elbow_flex=99.44;R_forearm_pron=-32.83;R_wrist_flex=41.02;R_wrist_dev=26.73")).split(";")}
    return [SP.Raw(Step("R_canon0", FH.JointPath("R", lambda c: [q], T=knob("CANON0_T", 1.0), stiff={"R_arm": 1.0}, hold_s=0.2, name="R_canon0", claims=("R_arm",)),
                        lane="R", after="R_dkoff"))]


def dk_stage(ctx):
    FGk = knob("DK_FG", 8.0)
    pre = lambda c: [dk_grasp(c).wrist(*PD.obj_pose(c, DRAWER), back=knob("DK_PRE", 0.04))]

    def off(c):
        P = ArmDriver.of(c, "R").commanded_wrist(c)
        if int(knob("DK_OFFMEAS", 0)):     # opt-in: off goal from the measured wrist (the stored wrist goal is stale after the object-frame pull)
            k = c.kin; k.sync(c.obs["mj_qpos"]); w = k.wrist("R"); P = (np.asarray(w.p, float), np.asarray(w.R, float))
            print("S11MT dkoff from measured", np.round(P[0], 3), "stored", np.round(ArmDriver.of(c, "R").commanded_wrist(c)[0], 3), flush=True)
        return [Pose(np.asarray(P[0], float) + np.array([knob("DK_OFFX", 0.0), knob("DK_OFFY", -0.03), knob("DK_OFFZ", 0.06)]), P[1])]
    return SP.Stage("drawer_open", [
        SP.Move("R_dkreach", "R", goals=pre, hand_q=lambda c: dk_grasp(c).q_open(0.012, 0.012), settle=True, T=knob("DK_TR", 1.4), after=SP.AUTO),
        SP.Raw(Step("R_dkpull", PD.PadPinchPull("R", DRAWER, dk_grasp, "dk", axis=dk_axis, dist=DK_Q + 0.01, T=knob("DK_T", 3.0), F_goal=FGk,
                                                 regrips=int(knob("DK_REG", 2)), done=lambda c: drawer_q(c) >= DK_Q, grip_kw=dict(open_t=0.012, open_f=0.012),
                                                 pull_kw=dict(edge_abort=knob("DK_EDGE", 1.5), slip_mm=knob("DK_SLIP", 12.0))),
                    lane="R", after="R_dkreach_settle")),
        SP.Move("R_dkoff", "R", goals=off, hand_q=lambda c: dk_grasp(c).q_open(0.025, 0.025), T=knob("DK_OFFT", 0.7), after="R_dkpull"),
        *_canon0_items(),
        SP.Raw(Step("T_lfwd", SL.SeatedLean(0.0, T=0.2, until=lambda c: c.blackboard.__setitem__("ck_lf", True) or True, back=False), lane="trunk",
                    after="R_canon0" if int(knob("CANON0", 0)) else "R_dkoff"))],
        exit=lambda c: (drawer_q(c) >= 0.12, f"drawer q {drawer_q(c):.3f}"))


# ---- R pushes the drawer shut right after the lift, the driver still in the hand (lead-limited follow of the measured slide) ----
DCLOSE = int(knob("DCLOSE", 1))
DC_GAP, DC_Z = knob("DC_GAP", 0.05), knob("DC_Z", 0.88)


class FrontPush(Skill):
    def __init__(self, side="R", T=2.5, lead=0.012, name="front_push", timeout_s=8.0):
        self.side, self.claims, self.timeout_s, self.T, self.lead, self.name = side, (f"{side}_arm",), timeout_s, T, lead, name
        self.t_expected_end = None

    def start(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        drv.claim(self)
        fr = int(knob("DC_FRESH", 0))      # opt-in: fresh driver start (1: wrist goal from the commanded joints' FK; 2: also drop the old joint targets / rates)
        stale = drv.commanded_wrist(ctx) if int(knob("DC_KEEPP0", 0)) else None   # opt-in: keep the old push start p0 (the stored wrist goal) with a fresh IK state
        if fr:
            drv.wrist_cmd = None
        if fr >= 2:
            drv.targets, drv.vel, drv.ik, drv.t_last = {}, {}, None, None
            drv._qs_prev, drv._vs, drv._acc = {}, {}, {}
        drv.to_wrist(ctx, rebase=True); drv.homing = False
        W = drv.commanded_wrist(ctx)
        if stale is not None:
            W = stale
        self.p0, self.R0 = np.asarray(W[0], float).copy(), np.asarray(W[1], float).copy()
        if str(knob("DC_P0", "")) and self.name == "front_push":   # opt-in: absolute push-line start (wrist x,y,z) in front of the open drawer's face
            self.p0 = np.array([float(x) for x in str(knob("DC_P0", "")).split(",")])
        self.ax = -dk_axis(ctx)
        self.q0 = drawer_q(ctx); self.t0 = ctx.t; self.s = 0.0; self.tq = None
        self.qend = knob("DC_QEND", 0.0) if self.name == "front_push" else 0.0     # opt-in partial push (drawer left part-open)
        self.total = (self.q0 - self.qend + DC_GAP) if self.qend > 0 else (self.q0 + DC_GAP + knob("DC_OVER", 0.015))
        self.B = knob("DC_BLEND", 0.0) if self.name == "front_push" else 0.0   # opt-in: min-jerk blend from the measured wrist to p0 (no 2.5 m/s jump)
        self.tnow = ctx.t
        if self.B > 0:
            from scipy.spatial.transform import Rotation as _Rot, Slerp as _Slerp
            k = ctx.kin; k.sync(ctx.obs["mj_qpos"])
            if int(knob("DC_BFROM", 0)):      # 1: from the commanded joints' FK (continuous joint targets)
                k.set_commanded(ctx.cmd.targets)
            wk = k.wrist(self.side)
            self.pa = np.asarray(wk.p, float).copy()
            self.sl = _Slerp([0.0, 1.0], _Rot.from_matrix([np.asarray(wk.R, float), self.R0]))
            self.t0 = ctx.t + self.B
            print(f"S11MT blend from {np.round(self.pa, 3)} to {np.round(self.p0, 3)} over {self.B}", flush=True)
        drv.track = _FnTrack(self._target)
        self.t_expected_end = ctx.t + self.B + self.T + 0.6
        print(f"S11MK push start t {ctx.t:.2f} q {self.q0:.3f} wrist {np.round(self.p0, 3)}", flush=True)

    def _target(self, t):
        if self.B > 0 and self.tnow < self.t0:
            u = float(M.minjerk(max(0.0, min(1.0, 1.0 - (self.t0 - self.tnow) / self.B))))
            return (self.pa + u * (self.p0 - self.pa), self.sl([u]).as_matrix()[0])
        return (self.p0 + self.s * self.ax, self.R0)

    def _rtarget(self, t):
        t0, pa, pb = self._rel
        u = float(M.minjerk(max(0.0, min(1.0, (t - t0) / max(1e-3, knob("DC_RELT", 0.3) - 0.05)))))
        return (pa + u * (pb - pa), self.R0)

    def step(self, ctx):
        drv = ArmDriver.of(ctx, self.side)
        if drv.superseded(self):
            return Status.DONE
        q, t = drawer_q(ctx), ctx.t
        if knob("DC_LITTLE_E", -1.0) >= 0:   # opt-in: the little finger's grip effort (flexion torque cap) while the fist pushes (no past-stop flexion)
            ctx.cmd.effort(f"{self.side}_little", float(knob("DC_LITTLE_E", -1.0)))
        self.tnow = t
        if t < self.t0:
            drv.update(ctx)
            return Status.RUNNING
        prof = self.total * M.minjerk((t - self.t0) / self.T)
        self.s = min(prof, (self.q0 - q) + DC_GAP + self.lead)
        if self.tq is None and (q <= self.qend + 0.004 or t - self.t0 > self.T + 1.5):
            self.tq = t
            print(f"S11MK push end t {t:.2f} q {q:.3f} s {self.s:.3f}", flush=True)
            if int(knob("DC_REL", 0)) and self.name == "front_push":   # opt-in: at the push end, ease the command back to the measured wrist (+DC_RELZ up): stop pressing the front
                k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); wm = np.asarray(k.wrist(self.side).p, float) + np.array([0.0, 0.0, knob("DC_RELZ", 0.01)])
                pc, Rc = self._target(t); self._rel = (t, np.asarray(pc, float).copy(), wm)
                drv.track = _FnTrack(self._rtarget)
                print(f"S11NM release from {np.round(pc, 3)} to {np.round(wm, 3)}", flush=True)
        drv.update(ctx)
        if self.tq is not None and t - self.tq >= (knob("DC_RELT", 0.3) if getattr(self, "_rel", None) else 0.3):
            return Status.DONE
        return Status.RUNNING


def dc_pre(c):
    k = c.kin; k.sync(c.obs["mj_qpos"])
    W = ArmDriver.of(c, "R").commanded_wrist(c)
    names = [n for n in c.info["link_names"] if n.startswith("RightHand")]
    P = [np.asarray(k.body_pose(n).p, float) for n in names]
    dp, dR = PD.obj_pose(c, "driver")
    butt = dp + dR @ np.array([0.0, 0.0, -0.214])
    wa = np.asarray(k.wrist("R").p, float)
    a = math.radians(knob("DC_YAW", 30.0)); Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    wa0 = np.asarray(k.wrist("R").p, float)
    P = [wa0 + Rz @ (p - wa0) for p in P]; butt = wa0 + Rz @ (butt - wa0)
    xmax = max(max(p[0] for p in P), butt[0])
    zm = float(np.mean([p[2] for p in P]))
    xf = PD.obj_pose(c, DRAWER)[0][0]
    tgt = np.array([wa[0] + (xf - DC_GAP) - xmax, wa[1] + knob("DC_DY", 0.05), knob("DC_WZ", 0.94)])
    print("S11MK dc_pre xf %.3f xmax %.3f (butt %.3f) wrist %s -> %s" % (xf, xmax, butt[0], np.round(wa, 3), np.round(tgt, 3)), flush=True)
    return [Pose(tgt, Rz @ np.asarray(k.wrist("R").R, float))]


def dc_back(c):
    W = ArmDriver.of(c, "R").commanded_wrist(c)
    b = [float(x) for x in str(knob("DC_BACK", "-0.04,0.05")).split(",")]   # opt-in: back-off (dx, dz) after the drawer push
    _DCB["R"] = np.asarray(W[1], float).copy()   # the push-end commanded rotation (for DC_BACK2)
    if int(knob("DC_BMEAS", 0)):   # opt-in: back-off from the MEASURED wrist (the commanded one is ~5 cm inside the unit at push end)
        k = c.kin; k.sync(c.obs["mj_qpos"]); w = k.wrist("R")
        W = (np.asarray(w.p, float), np.asarray(w.R, float) if int(knob("DC_BMEAS", 0)) == 1 else np.asarray(W[1], float))   # 2: measured position, commanded rotation
        print("S11NM dc_back measured wrist %s -> %s" % (np.round(W[0], 3), np.round(W[0] + np.array([b[0], 0.0, b[1]]), 3)), flush=True)
    return [Pose(np.asarray(W[0], float) + np.array([b[0], 0.0, b[1]]), W[1])]


_DCB = {}


def dc_back2(c):
    """Opt-in DC_BACK2 'dx,dz': second back-off leg from the MEASURED wrist, back to the push-end commanded rotation."""
    b = [float(x) for x in str(knob("DC_BACK2", "")).split(",")]
    k = c.kin; k.sync(c.obs["mj_qpos"]); w = k.wrist("R"); p = np.asarray(w.p, float)
    Rg = _DCB.get("R", np.asarray(w.R, float)) if int(knob("DC_B2ROT", 1)) else np.asarray(w.R, float)
    print("S11NM dc_back2 measured wrist %s -> %s" % (np.round(p, 3), np.round(p + np.array([b[0], 0.0, b[1]]), 3)), flush=True)
    return [Pose(p + np.array([b[0], 0.0, b[1]]), Rg)]


def dc_items():
    mv = SP.Move("R_dcpre", "R", goals=dc_pre, held="driver", allow=("driver*", "drawer*"), T=knob("DC_TP", 1.4), after="R_lift", step_kw=dict(claims=("R_arm",)))
    mv.reach_tol = (knob("DC_TOL", 40.0), 10.0)
    return [mv,
            SP.Raw(Step("R_dcpush", FrontPush("R", T=knob("DC_T", 2.5)), lane="R", after="R_dcpre")),
            SP.Move("R_dcback", "R", goals=dc_back, held="driver", allow=("driver*", "drawer*"), T=knob("DC_BT", 0.7), after="R_dcpush", step_kw=dict(claims=("R_arm",)))] + \
           ([SP.Move("R_dcback2", "R", goals=dc_back2, held="driver", allow=("driver*", "drawer*"), T=knob("DC_BT2", 0.7), after="R_dcback", step_kw=dict(claims=("R_arm",)))]
            if str(knob("DC_BACK2", "")) else [])


class _KGate(PlanPolicy):
    """Plan-time gate of the drawer-knob pinch: candidates per (axis, sign) + IK along the pull."""
    def build(self, info, ctx):
        pos, Rm = PD.obj_pose(ctx, DRAWER); ax = dk_axis(ctx)
        print("S11MK knob pose", np.round(pos, 3).tolist(), "z", np.round(Rm[:, 2], 3).tolist(), "axis", np.round(ax, 3).tolist(), flush=True)
        names = FH.arm_names(ctx.info, "R")
        CL = int(knob("KG_CLAV", 1))
        for dz in [float(v) for v in str(knob("KG_DZ", "0")).split(",")]:
          p0 = pos + np.array([0.0, 0.0, dz])
          for a, sg in [(int(v[0]), int(v[1:])) for v in str(knob("KG_AS", "0+1,0-1,1+1,1-1")).split(",")]:
                gs = PD.plan(ctx, "R", KH, a, sign=sg, obstacles=KOBST, origin=KORG, pose=(p0, Rm), top=int(knob("KG_TOP", 3)), margin=0.003)
                for g in gs:
                    row = []
                    q = None
                    for dq in (0.0, 0.1, DK_Q):
                        sol = FH.solve(ctx, "R", g.wrist(p0 + dq * ax, Rm), g.q_open(), None, seed=q, iters=150, restarts=q is None, **({"q_nom": {"R_clav_elev": 0.0, "R_forearm_pron": 0.6}} if not CL else {}))
                        q = sol.targets
                        row.append((dq, round(sol.pos_err_true_m * 1e3, 1), {k[2:]: round(math.degrees(sol.targets[k])) for k in names if any(j in k for j in ("elbow", "clav_elev", "shoulder", "pron", "wrist"))}))
                    print("S11MK KG dz", dz, "ax", a, "sg", sg, "phi", round(math.degrees(g.phi)), "cost", round(g.cost, 3), row, flush=True)
        raise SystemExit("kgate only")


class _RhyOn(Skill):
    """Set the plan-level IK rhythm default (claims nothing, DONE at once)."""
    name = "rhy_on"
    claims = ()
    timeout_s = None

    def start(self, ctx):
        ctx.kin.solve_defaults["rhythm"] = {"k": 10.0 / 120.0, "c_deg": knob("RHY2_C", 4.0), "w": 1.0}

    def step(self, ctx):
        return Status.DONE


class _RhyOff(Skill):
    """Drop the plan-level IK rhythm default (claims nothing, DONE at once)."""
    name = "rhy_off"
    claims = ()
    timeout_s = None

    def start(self, ctx):
        ctx.kin.solve_defaults.pop("rhythm", None)

    def step(self, ctx):
        return Status.DONE


def stages(info, ctx):
    if str(knob("RHY_OFF_AFTER", "")):    # opt-in: scapulohumeral rhythm in every IK (plan-time too) until step RHY_OFF_AFTER ends (no shrug in the door opening)
        ctx.kin.solve_defaults["rhythm"] = {"k": 10.0 / 120.0, "c_deg": knob("RHY_C", 4.0), "w": knob("RHY_W", 1.0)}
    st = CD.chain_open(info, ctx)
    if str(knob("RHY_OFF_AFTER", "")):
        st[0].items.append(SP.Raw(Step("rhy_off", _RhyOff(), lane="rhy", after=str(knob("RHY_OFF_AFTER", "")))))
    if STAGE == "door":
        return st
    st.append(dk_stage(ctx) if DKNOB else drawer_stage(ctx))
    if STAGE == "drawer":
        return st
    kg = KG.stages(info, ctx)
    if knob("PRES_SETTLE", 0.0) > 0:   # opt-in: R_present waits until the L holds the door at its stop for PRES_SETTLE s (no stroke on a bouncing door)
        def _settled(c, S=knob("PRES_SETTLE", 0.0)):
            if not (c.blackboard.get("kg_held") and KG.door_q(c) >= knob("KREF", 108.0)):
                c.blackboard["ck_ds"] = None
                return False
            if c.blackboard.get("ck_ds") is None:
                c.blackboard["ck_ds"] = c.t
            return c.t - c.blackboard["ck_ds"] >= S
        for it in kg[0].items:
            if it.name == "R_present":
                it.step.when = _settled
    for it in kg[0].items:
        if it.name == "R_pw_reach":     # plan the pick on the leaned trunk (T_lfwd held)
            it.step_opts = dict(it.step_opts, when=lambda c: bool(c.blackboard.get("ck_lf")))
    if DCLOSE:
        for it in kg[0].items:
            if it.name == "R_pre":
                it.step.after = "R_dcback"
        k = [it.name for it in kg[0].items].index("R_lift") + 1
        kg[0].items[k:k] = dc_items()
        if int(knob("CANON", 0)):   # opt-in: canonical re-entry: both arms to pinned joint postures (from a tuned run) (deg) before the screw stage
            def canon(side, spec):
                q = {kv.split("=")[0]: math.radians(float(kv.split("=")[1])) for kv in spec.split(";")}
                return FH.JointPath(side, lambda c: [q], T=knob("CANON_T", 0.6), stiff={f"{side}_arm": 1.0}, hold_s=0.2, name=f"{side}_canon", claims=(f"{side}_arm",))
            kg[0].items.append(SP.Raw(Step("R_canon", canon("R", str(knob("CANON_R", "R_clav_elev=-1.84;R_clav_prot=-11.57;R_shoulder_flex=35.29;R_shoulder_abd=32.37;R_shoulder_rot=-8.01;R_elbow_flex=44.23;R_forearm_pron=-47.59;R_wrist_flex=56.57;R_wrist_dev=10.42"))),
                                            lane="R", after=knob("RCANON_AFTER", "R_dcback"))))   # opt-in RCANON_AFTER
            kg[0].items.append(SP.Raw(Step("L_canon", canon("L", str(knob("CANON_L", "L_clav_elev=-0.34;L_clav_prot=-0.13;L_shoulder_flex=-4.57;L_shoulder_abd=12.85;L_shoulder_rot=32.90;L_elbow_flex=75.52;L_forearm_pron=67.42;L_wrist_flex=-24.27;L_wrist_dev=10.87"))),
                                            lane="L", after="R_lift")))
            for it in kg[0].items:
                if it.name == "R_pre":
                    it.step.after = "R_canon"
                if it.name == "L_reach":
                    it.after = "L_canon"
    if str(knob("LSEAT_AFTER", "")):   # opt-in: the L brace seat waits for this step (e.g. R_dcpush: no push reaction during the seat)
        for it in kg[0].items:
            if it.name == "L_seat":
                it.step.after = str(knob("LSEAT_AFTER", ""))
    _ss = float(knob("TSIT_SLOW_DEG", 0.0))   # opt-in: the last _ss deg of the sit-back as a slow second ramp (TSIT_SLOW_T s); TSIT_STOP_DEG: stop that many deg short (upright rest)
    _sstop = float(knob("TSIT_STOP_DEG", 0.0))
    _tst = float(knob("TSIT_STIFF", 0.0)) or None   # opt-in: trunk stiffness scale during the sit-back (held until R_dcpush ends, then 1.0)
    kg[0].items.append(SP.Raw(Step("T_sit", SL.SeatedLean(-(LEAN_F - _ss - _sstop), T=knob("T_SIT", 1.2), until=lambda c: True, back=False, stiff=_tst), lane="trunk", after=str(knob("TSIT_AFTER", "R_lift")))))   # opt-in TSIT_AFTER
    if _ss > 0:
        kg[0].items.append(SP.Raw(Step("T_sit2", SL.SeatedLean(-_ss, T=knob("TSIT_SLOW_T", 1.5), until=lambda c: True, back=False, stiff=_tst), lane="trunk", after=str(knob("TSIT_SLOW_AFTER", "T_sit")))))
    if _tst is not None:
        kg[0].items.append(SP.Raw(Step("T_stiff0", _SetStiff("trunk", 1.0), lane="tstiff", after=str(knob("TSIT_STIFF_UNTIL", "R_dcpush")))))
    if int(knob("SDGATE", 0)):
        kg[0].items.append(SP.Raw(Step("R_sdgate", SdGate(), lane="gate", after=knob("SDGATE_AFTER", "ph_end"))))
    if int(knob("CLOSEGATE", 0)):   # opt-in: plan-time gate of the open-hand door-shut pushes (ck_close)
        import ck_close as CC
        kg[0].items.append(SP.Raw(Step("close_gate", (CC.GripGate() if int(knob("CLOSEGATE", 0)) == 2 else CC.CloseGate()), lane="gate", after=knob("CLOSEGATE_AFTER", "R_sd_open"))))
    if int(knob("POST", 0)) and int(knob("EXIT_PH", 1)):
        kg[0].exit_on = "ph_end"     # the held_ok exit check at the screw, not after the put-down (checked there, a run aborted at 97.9 s)
    if int(knob("POST", 0)) == 4:
        kg[0].items += post4_items(ctx)
    elif int(knob("POST", 0)) == 3:
        kg[0].items.append(SP.Raw(Step("R_rec", RecPick(), lane="rec", after="wait_ready")))
        kg[0].items += post3_items(ctx)
    elif int(knob("POST", 0)):
        kg[0].items += post_items(ctx)
    if str(knob("RHY2_ON_AFTER", "")):   # opt-in: rhythm again between two steps (post-E4 shrug at the c2 reach)
        kg[0].items.append(SP.Raw(Step("rhy2_on", _RhyOn(), lane="rhy2", after=str(knob("RHY2_ON_AFTER", "")))))
        kg[0].items.append(SP.Raw(Step("rhy2_off", _RhyOff(), lane="rhy2", after=str(knob("RHY2_OFF_AFTER", "c1_wait")))))
    return st + kg


# ---- after the screw is tight (ph_end): driver out + set down on the drawer unit's top (R); door close: L carries the knob
# 110 -> QL along the arc and lets go, R pad pinch phi 300 carries QL -> QC, R phi 90 carries QC -> 0 (ck_door's close chain); both home ----
def _rotz(a):
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def post_items(ctx):
    from _lib import cylwrap as CW, scoopdig as SDG, finehand as FH
    BP = KG.BP
    B0 = BP.B0
    SDP = np.array([knob("SD_X", 0.17), knob("SD_Y", 0.29), knob("SD_Z", 1.069)])     # tip on the cabinet's top (z 1.046), tool kept along -x

    def out_goals(c):
        B0.S["ih"] = CW.in_hand(c, "R", "driver")
        p, Ro = B0.tool(c)
        _, zs, _ = BP.target(c)
        return B0._chain(c, [B0.held_goal(c, p + 0.03 * zs, Ro), B0.held_goal(c, p + 0.08 * zs + np.array([0, 0, 0.04]), Ro)])

    def sd_R(c):
        p, Ro = B0.tool(c)
        z = Ro[:, 2]
        if not int(knob("SD_ROT", 0)):
            return Ro
        a = math.atan2(1.0, 0.0) - math.atan2(z[1], z[0])
        return _rotz(a) @ Ro

    def via_goals(c):
        B0.S["ih"] = CW.in_hand(c, "R", "driver")
        Rn = sd_R(c)
        return B0._chain(c, [B0.held_goal(c, SDP + np.array([0, 0, knob("SD_VIA", 0.07)]), Rn)])

    def down_goals(c):
        B0.S["ih"] = CW.in_hand(c, "R", "driver")
        return B0._chain(c, [B0.held_goal(c, SDP, sd_R(c))])

    def jpR(name, fn, T, after):
        return SP.Raw(Step(name, FH.JointPath("R", fn, T=T, stiff={"R_arm": 1.0}, hold_s=0.2, name=name, claims=("R_arm",)), lane="R", after=after))
    FG = knob("FG", 6.0)
    QL, QC = knob("QL", 80.0), knob("QC", 30.0)
    def tipgoal(pt):
        def fn(c):
            B0.S["ih"] = CW.in_hand(c, "R", "driver")
            return B0._chain(c, [B0.held_goal(c, np.array(pt, float), sd_R(c))])
        return fn
    v = lambda k, d: [float(x) for x in str(knob(k, d)).split(",")]  # noqa: E731
    items = [jpR("R_out", out_goals, knob("T_OUT2", 1.2), "ph_end"),
             jpR("R_park", tipgoal(v("SD_PARK", "0.30,-0.15,1.00")), knob("T_PARK", 1.0), "R_out"),
             jpR("R_lv1", tipgoal(v("SD_V1", "-0.05,-0.13,0.95")), knob("T_V1", 1.5), "L_home"),
             jpR("R_lv2", tipgoal(v("SD_V2", "-0.12,0.06,0.83")), knob("T_V2", 1.0), "R_lv1"),
             jpR("R_sddown", tipgoal(v("SD_P", "-0.12,0.06,0.765")), knob("T_SDD", 0.8), "R_lv2")]
    items += SDG.release_steps("R", "driver", lambda c: c.blackboard["pw_g"][0].q_open, key="pw", after="R_sddown", allow=("drawer*",))
    items += [SP.Raw(Step("L_close", FH.JointPath("L", lambda c: KG.open_knots(c, q_to=(QL if int(knob("LC_DEGFIX", 1)) else math.radians(QL))), T=knob("T_LC", 4.0), stiff={"L_arm": 1.0}, hold_s=0.2,
                                                  name="L_close", claims=("L_arm",)), lane="L", after=knob("LC_AFTER", "R_park"))),
              SP.Raw(Step("L_rel", CD.SetFlag("kg_open"), lane="flags", after="L_close")),
              SP.Raw(Step("L_wait", SP.Rest(0.5), lane="L", after="L_rel")),
              SP.Raw(Step("L_home", CD.Home("L", T=knob("T_LH", 1.5), fresh_start=bool(knob("HOME_FRESH_L", knob("HOME_FRESH", 0))), **_hkw("L")), lane="L", after="L_wait"))]
    if int(knob("POST", 0)) >= 2:
        g1, g2 = CD.grasp_k("c1", 0, 1, knob("PHI1", 90.0)), CD.grasp_k("c2", 0, -1, knob("PHI2", 300.0))
        items += CD.pinch_carry("c2", g2, QC, "R_sd_retreat", FG, knob("T_PULL2", 4.0))
        items += CD.pinch_carry("c1", g1, knob("Q1END", 0.0), "c2_wait", FG, knob("T_PULL1", knob("T_PULL", 3.0)))
        items += [SP.Raw(Step("R_home", CD.Home("R", T=knob("T_RH", 1.5), fresh_start=bool(knob("HOME_FRESH_R", knob("HOME_FRESH", 0))), **_hkw("R")), lane="R", after="c1_wait"))]
    return items


# ---- POST=3: drawer left OPEN through the strokes; driver back into its drawer holder (the recorded pick pose), release,
# free-hand push of the drawer front (E6), then door close (L carry + R pinch carries, ck_door's close chain), homes ----
class RecPick(Skill):
    """Records the driver's pose in its holder (the tick the lift starts) for the put-back."""
    def __init__(self):
        self.name, self.claims, self.t_expected_end = "rec_pick", (), None

    def start(self, ctx):
        p, Ro = KG.BP.B0.tool(ctx)
        ctx.blackboard["ck_pick"] = (np.asarray(p, float).copy(), np.asarray(Ro, float).copy(), drawer_q(ctx))
        print(f"S11MP rec pick t {ctx.t:.2f} p {np.round(p, 3)} dq {drawer_q(ctx):.3f}", flush=True)

    def step(self, ctx):
        return Status.DONE


def dc_pre_free(c, dz=0.0):
    """Free R hand in front of the drawer face: hand links' front DC_GAP before the face, hand-link mean z at DC_Z (+dz)."""
    k = c.kin; k.sync(c.obs["mj_qpos"])
    names = [n for n in c.info["link_names"] if n.startswith("RightHand")]
    P = [np.asarray(k.body_pose(n).p, float) for n in names]
    W = k.wrist("R"); wa = np.asarray(W.p, float)
    a = math.radians(knob("DF_YAW", 0.0)); Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    P = [wa + Rz @ (p - wa) for p in P]
    xmax = max(p[0] for p in P); zm = float(np.mean([p[2] for p in P])); ym = float(np.mean([p[1] for p in P]))
    xf = PD.obj_pose(c, DRAWER)[0][0]
    tgt = np.array([wa[0] + (xf - DC_GAP) - xmax, wa[1] + knob("DF_Y", 0.07) - ym, wa[2] + knob("DF_Z", 0.88) - zm + dz])
    print("S11MP df_pre xf %.3f xmax %.3f ym %.3f zm %.3f wrist %s -> %s" % (xf, xmax, ym, zm, np.round(wa, 3), np.round(tgt, 3)), flush=True)
    return Pose(tgt, Rz @ np.asarray(W.R, float))


def post3_items(ctx):
    from _lib import cylwrap as CW, scoopdig as SDG
    B0 = KG.BP.B0

    def out_goals(c):
        B0.S["ih"] = CW.in_hand(c, "R", "driver")
        p, Ro = B0.tool(c)
        _, zs, _ = KG.BP.target(c)
        return B0._chain(c, [B0.held_goal(c, p + 0.03 * zs, Ro), B0.held_goal(c, p + 0.08 * zs + np.array([0, 0, 0.04]), Ro)])

    def back_goals(dzs):
        def fn(c):
            B0.S["ih"] = CW.in_hand(c, "R", "driver")
            p0, R0, q0 = c.blackboard["ck_pick"]
            p0 = p0 + (drawer_q(c) - q0) * dk_axis(c)          # the holder moved with the drawer (partial push)
            return B0._chain(c, [B0.held_goal(c, p0 + np.array([0, 0, dz]), R0) for dz in dzs])
        return fn

    def jpR(name, fn, T, after):
        return SP.Raw(Step(name, FH.JointPath("R", fn, T=T, stiff={"R_arm": 1.0}, hold_s=0.2, name=name, claims=("R_arm",)), lane="R", after=after))
    hi = knob("PB_HI", 0.10)
    items = [jpR("R_out", out_goals, knob("T_OUT2", 1.2), "ph_end"),
             jpR("R_pbvia", back_goals([hi]), knob("T_PBV", 1.6), "R_out"),
             jpR("R_pbdown", back_goals([hi * 0.4, knob("PB_LO", 0.006)]), knob("T_PBD", 1.0), "R_pbvia")]
    items += SDG.release_steps("R", "driver", lambda c: c.blackboard["pw_g"][0].q_open, key="pw", after="R_pbdown", allow=("drawer*",))
    items += [SP.Move("R_dfpre", "R", goals=lambda c: [dc_pre_free(c, knob("DF_HI", 0.09)), dc_pre_free(c)], T=knob("DF_TP", 1.4), after="R_sd_retreat",
                      allow=("drawer*",), step_kw=dict(claims=("R_arm",))),
              SP.Raw(Step("R_dfpush", FrontPush("R", T=knob("DF_T", 2.0), name="free_push"), lane="R", after="R_dfpre"))]
    items[-2].reach_tol = (knob("DF_TOL", 20.0), 10.0)
    QL, QC, FG = knob("QL", 80.0), knob("QC", 30.0), knob("FG", 6.0)
    items += [SP.Raw(Step("L_close", FH.JointPath("L", lambda c: KG.open_knots(c, q_to=(QL if int(knob("LC_DEGFIX", 1)) else math.radians(QL))), T=knob("T_LC", 4.0), stiff={"L_arm": 1.0}, hold_s=0.2,
                                                  name="L_close", claims=("L_arm",)), lane="L", after=knob("LC_AFTER", "R_dfpush"))),
              SP.Raw(Step("L_rel", CD.SetFlag("kg_open"), lane="flags", after="L_close")),
              SP.Raw(Step("L_wait", SP.Rest(0.5), lane="L", after="L_rel")),
              SP.Raw(Step("L_home", CD.Home("L", T=knob("T_LH", 1.5), fresh_start=bool(knob("HOME_FRESH_L", knob("HOME_FRESH", 0))), **_hkw("L")), lane="L", after="L_wait"))]
    if int(knob("DOOR3", 0)):
        g1, g2 = CD.grasp_k("c1", 0, 1, knob("PHI1", 90.0)), CD.grasp_k("c2", 0, -1, knob("PHI2", 300.0))
        items += CD.pinch_carry("c2", g2, QC, "L_wait", FG, knob("T_PULL2", 4.0))
        items += CD.pinch_carry("c1", g1, knob("Q1END", 0.0), "c2_wait", FG, knob("T_PULL1", knob("T_PULL", 3.0)))
        items += [SP.Raw(Step("R_home", CD.Home("R", T=knob("T_RH", 1.5), fresh_start=bool(knob("HOME_FRESH_R", knob("HOME_FRESH", 0))), **_hkw("R")), lane="R", after="c1_wait"))]
    else:
        items += [SP.Raw(Step("R_home", CD.Home("R", T=knob("T_RH", 1.5), fresh_start=bool(knob("HOME_FRESH_R", knob("HOME_FRESH", 0))), **_hkw("R")), lane="R", after="R_dfpush"))]
    return items


def _rot_to(a, b):
    a, b = unit(a), unit(b); v = np.cross(a, b); cth = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K_ = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K_ + K_ @ K_ * (1.0 / (1.0 + cth))


def _axrot(d, ang):
    d = unit(d); K_ = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
    return np.eye(3) + math.sin(ang) * K_ + (1 - math.cos(ang)) * K_ @ K_


def sd_R4(Ro, yaw_deg, tilt_deg, roll_deg):
    """Tool axis (Ro[:,2], handle -> tip) to heading yaw (deg from +x), tip down tilt; then roll about the axis."""
    y, t_ = math.radians(yaw_deg), math.radians(tilt_deg)
    d = np.array([math.cos(y) * math.cos(t_), math.sin(y) * math.cos(t_), -math.sin(t_)])
    return _axrot(d, math.radians(roll_deg)) @ _rot_to(Ro[:, 2], d) @ Ro


class SdGate(Skill):
    """Plan-time gate (exact resume after E4): IK of the held driver at set-down candidates (tip pos, yaw, tilt, roll)."""
    def __init__(self):
        self.name, self.claims, self.t_expected_end = "sd_gate", (), None

    def start(self, ctx):
        from _lib import cylwrap as CW
        B0 = KG.BP.B0
        B0.S["ih"] = CW.in_hand(ctx, "R", "driver")
        p, Ro = B0.tool(ctx)
        print("S11MP SDG tool", np.round(p, 3), "axis", np.round(Ro[:, 2], 3), flush=True)
        if int(knob("SD_RHY", 0)):   # gate: same no-shrug rhythm as the set-down knots
            ctx.blackboard["sd_rhy"] = True
        cands = [c.split(":") for c in str(knob("SDG", "0.69,-0.04,0.972:0:8")).split(";")]
        for pc, yw, tl in cands:
            pt = np.array([float(v) for v in pc.split(",")])
            for rl in [float(v) for v in str(knob("SDG_ROLL", "0,60,120,180,240,300")).split(",")]:
                Rn = sd_R4(Ro, float(yw), float(tl), rl)
                print("S11MP SDG", pc, yw, tl, rl, flush=True)
                qs = B0._chain(ctx, [B0.held_goal(ctx, pt + np.array([0, 0, 0.06]), Rn), B0.held_goal(ctx, pt, Rn)])
                k = ctx.kin; k.set_commanded(qs[-1])   # gate: posture of the IK solution (wrist / elbow vs shoulder height)
                Sh, El, Wr = (np.asarray(k.body_pose(b).p, float) for b in ("RightArm", "RightForeArm", "RightHand"))
                print(f"S11NJ SDG post {pc} yaw {yw} tilt {tl} roll {rl}: wrist-sh dz {Wr[2]-Sh[2]:+.3f} elbow-sh dz {El[2]-Sh[2]:+.3f} wrist {np.round(Wr,3)} elbow {np.round(El,3)} sh {np.round(Sh,3)}", flush=True)
                k.sync(ctx.obs["mj_qpos"])
        raise SystemExit("sdgate only")

    def step(self, ctx):
        return Status.DONE


def post4_items(ctx):
    """POST=4: driver laid on the table LEFT of the open door (outside the door sweep), carried round the door's free edge
    (gate g3: tip (-0.12, 0.06), heading 180, tilt 8, roll -45: IK err 0); then the door close (L carry, R c2 / c1 pinch carries), homes."""
    from _lib import cylwrap as CW, scoopdig as SDG
    B0 = KG.BP.B0
    v = lambda k, d: [float(x) for x in str(knob(k, d)).split(",")]  # noqa: E731

    def out_goals(c):
        B0.S["ih"] = CW.in_hand(c, "R", "driver")
        p, Ro = B0.tool(c)
        c.blackboard["ck_Ro"] = np.asarray(Ro, float).copy()
        if int(knob("OUT_ELOW", 0)):   # opt-in: elbow-low row in the driver pull-out knots' IK (ck_ku._chain, SD_ELOW_DZ)
            c.blackboard["sd_elow"] = True
        _, zs, _ = KG.BP.target(c)
        print("S11MP out zs", np.round(zs, 3), "axis", np.round(Ro[:, 2], 3), flush=True)
        Rt = _axrot(Ro[:, 2], math.radians(knob("OUT_TW", 0.0))) @ Ro
        d1 = knob("OUT_D1", 0.03)
        return B0._chain(c, [B0.held_goal(c, p + 0.003 * zs, Rt), B0.held_goal(c, p + d1 * zs, Rt), B0.held_goal(c, p + 0.08 * zs + np.array([0, 0, 0.04]), Rt)])

    def tg(key, dflt, tilt, rk="SD4_ROLL"):   # opt-in rk: SD4_ROLL2 rolls the hand for V2 / V3 / the set-down only (default SD4_ROLL)
        def fn(c):
            B0.S["ih"] = CW.in_hand(c, "R", "driver")
            if knob("SD_ELOW_DZ", 0.0) > 0:   # opt-in: elbow-low row in the set-down knots' IK (ck_ku._chain); SD_ELOW_KEYS: which knots
                c.blackboard["sd_elow"] = str(knob("SD_ELOW_KEYS", "all")) == "all" or key in str(knob("SD_ELOW_KEYS", "all")).split(",")
            if rk == "SD4_ROLL2" and int(knob("SD_RHY", 0)):   # opt-in: scapulohumeral rhythm (no shrug) in the set-down IK (ck_ku._chain)
                c.blackboard["sd_rhy"] = True
            Rn = sd_R4(c.blackboard["ck_Ro"], knob("SD4_YAW", 180.0), tilt, knob(rk, knob("SD4_ROLL", -45.0)))
            return B0._chain(c, [B0.held_goal(c, np.array(v(key, dflt)), Rn)])
        return fn

    def jpR(name, fn, T, after):
        return SP.Raw(Step(name, FH.JointPath("R", fn, T=T, stiff={"R_arm": 1.0}, hold_s=0.2, name=name, claims=("R_arm",)), lane="R", after=after))
    TL = knob("SD4_TILT", 8.0)
    items = [jpR("R_out", out_goals, knob("T_OUT2", 1.2), "ph_end"),
             *([SP.Raw(Step("T_sdlean", SL.SeatedLean(knob("SD_LEAN", 0.0), T=1.5, until=lambda c: True, back=False), lane="trunk", after="R_out"))] if knob("SD_LEAN", 0.0) else []),
             jpR("R_v1", tg("SD4_V1", "0.04,-0.16,0.90", 0.0), knob("T_V1", 1.5), "T_sdlean" if knob("SD_LEAN", 0.0) else "R_out"),
             jpR("R_v2", tg("SD4_V2", "-0.12,-0.12,0.85", TL * 0.6, "SD4_ROLL2"), knob("T_V2", 1.2), "R_v1"),
             jpR("R_v3", tg("SD4_V3", "-0.12,0.06,0.79", TL, "SD4_ROLL2"), knob("T_V3", 1.0), "R_v2"),
             jpR("R_sddown", tg("SD4_P", "-0.12,0.06,0.750", TL, "SD4_ROLL2"), knob("T_SDD", 0.8), "R_v3")]
    def q_rel(c):
        g = c.blackboard["pw_g"][0]; fr = knob("SD_OPENFR", 1.0); ft = knob("SD_THUMBFR", fr)   # opt-in SD_THUMBFR: thumb opening fraction (the opening thumb lifted the driver)
        return {k: g.q_fist.get(k, v) + (ft if "thumb" in k else fr) * (v - g.q_fist.get(k, v)) for k, v in g.q_open.items()}
    rel = SDG.release_steps("R", "driver", q_rel, key="pw", after="R_sddown", allow=("table*", "drawer*"), T_open=knob("SD_TOPEN", 0.8))
    if knob("SD_THUMB1", 0.0):   # opt-in: after the servo is freed, open the THUMB first (it is under the handle, the palm on top), fingers still closed; then the hand opens
        def q_th(c):
            g = c.blackboard["pw_g"][0]; ft = knob("SD_THUMB1F", 1.0)
            return {k: (g.q_fist.get(k, v) + ft * (v - g.q_fist.get(k, v))) if "thumb" in k else g.q_fist.get(k, v) for k, v in g.q_open.items()}
        rel.insert(1, SP.Hand("R_sd_thumb", "R", q_th, knob("SD_THUMB1", 0.0), lane="R_hand", after="R_sd_free"))
        rel[2] = SP.Hand("R_sd_open", "R", q_rel, knob("SD_TOPEN", 0.8), lane="R_hand", after="R_sd_thumb")
    if knob("SD_RET", ""):
        def ret_goals(c):
            k = c.kin; k.sync(c.obs["mj_qpos"]); k._fk(); W = k.wrist("R")
            pts = [float(x) for x in str(knob("SD_RET", "")).split(",")]
            return [Pose(np.asarray(W.p) + np.array(pts[i:i + 3]), np.asarray(W.R)) for i in range(0, len(pts), 3)]
        rel[-1] = SP.Move("R_sd_retreat", "R", goals=ret_goals, hand_q=q_rel, allow=("driver*", "table*", "drawer*"), T=knob("SD_TRET", 1.5),
                          after="R_sd_open", reach_tol=(8.0, 6.0))
        if knob("SDR_ELEV", 0.0) > 0:   # opt-in: the retreat keeps the upper arm lower (ADL posture elev_deg; no wing)
            rel[-1].plan_kw = dict(rel[-1].plan_kw, posture={"elev_deg": knob("SDR_ELEV", 0.0)})
    items += rel
    if knob("SD_LEAN", 0.0):
        items.append(SP.Raw(Step("T_sdsit", SL.SeatedLean(-knob("SD_LEAN", 0.0), T=1.5, until=lambda c: True, back=False), lane="trunk", after="R_sd_retreat")))
    if int(knob("RDSHUT", 0)):   # opt-in: after the set-down R pushes the drawer shut with its finger pads (deliberate E6, LeafPush)
        from _lib import drawer_door as dd
        import ck_close as CC
        def _dsh(c, so):
            jc = c.info["constants"]["objects"][DRAWER]; ax = unit(np.asarray(jc["joint"]["axis_world"], float))
            hp = np.asarray(jc["handle_pose0"]["pos"], float)
            cpt = np.array([hp[0], knob("DS_Y", -0.035), knob("DS_Z", 0.85)]) + drawer_q(c) * ax
            a = math.radians(knob("DS_FA", 45.0)); f = np.array([0.0, math.sin(a), math.cos(a)])
            pf = dd.pad_frame(c, "R", CC.flat(c, "R", knob("DS_CURL", 0.15)), point="pads")
            P = dd.pad_pose(pf, cpt, -ax, f, so)
            print(f"S11NH dshut pre q {drawer_q(c):.3f} pad {np.round(cpt, 3)} wrist {np.round(P.p, 3)}", flush=True)
            return P
        _dax = lambda c: -unit(np.asarray(c.info["constants"]["objects"][DRAWER]["joint"]["axis_world"], float))
        items += [SP.Move("R_dsh_pre", "R", goals=lambda c: [_dsh(c, knob("DS_SO", 0.03))], hand_q=lambda c: CC.flat(c, "R", knob("DS_CURL", 0.15)),
                          allow=("drawer*",), T=knob("DS_TP", 0.9), after=knob("DS_AFTER", "R_sd_retreat")),
                  SP.Raw(Step("R_dshut", dd.LeafPush("R", DRAWER, 0.0, _dax, CC.flat(ctx, "R", knob("DS_CURL", 0.15)), T=knob("DS_T", 1.0),
                                                     parts=(DRAWER, "drawer_drawer"), retract=knob("DS_RET", 0.05)), lane="R", after="R_dsh_pre"))]
    QL, QC, FG = knob("QL", 80.0), knob("QC", 30.0), knob("FG", 6.0)
    LPUSH = int(knob("LPUSH", 0))   # opt-in (v10 friction hinge): L lets go of the knob, then pushes the leaf's outer face with an open palm 110 -> LP_Q
    if LPUSH:
        import ck_close as CC
        items += [SP.Raw(Step("L_lprel", CD.SetFlag("kg_open"), lane="flags", after=knob("LC_AFTER", "R_sd_retreat"))),
                  SP.Raw(Step("L_lpo", SP.Rest(knob("LP_OPEN_S", 0.5)), lane="L", after="L_lprel"))]
        _lpg = lambda c: [CC.l_pose(c, knob("LP_Q0", 109.0), standoff=knob("LP_SO", 0.015)),
                          CC.l_pose(c, knob("LP_Q", 97.0), standoff=-knob("LP_PRESS", 0.004))]
    items += [SP.Move("L_close", "L", goals=_lpg, hand_q=lambda c: CC.flat(c, "L", knob("LP_CURL", 0.15)), allow=("cab", "cab_door", "cab_knob"),
                      T=knob("T_LP", 2.0), after="L_lpo") if LPUSH else
              SP.Raw(Step("L_close", SP.Rest(knob("LC_SKIP", 0.0)), lane="L", after=knob("LC_AFTER", "R_sd_retreat"))) if knob("LC_SKIP", 0.0) else   # opt-in: L just lets go (no L_close carry)
              SP.Raw(Step("L_close", FH.JointPath("L", lambda c: KG.open_knots(c, q_to=(QL if int(knob("LC_DEGFIX", 1)) else math.radians(QL))), T=knob("T_LC2", knob("T_LC", 4.0)), stiff={"L_arm": 1.0}, hold_s=0.2,
                                                  name="L_close", claims=("L_arm",)), lane="L", after=knob("LC_AFTER", "R_sd_retreat"))),
              SP.Raw(Step("L_rel", CD.SetFlag("kg_open"), lane="flags", after="L_close")),
              SP.Raw(Step("L_wait", SP.Rest(0.5), lane="L", after="L_rel")),
              *_jhome("L", str(knob("LH_AFTER2", "L_wait"))),
              *([] if int(knob("HOME_JPONLYL", 0)) else [SP.Raw(Step("L_home", CD.Home("L", T=knob("T_LH", 1.5), fresh_start=bool(knob("HOME_FRESH_L", knob("HOME_FRESH", 0))), **_hkw("L")), lane="L", after="L_jhome" if knob("HOME_JPL", 0.0) else "L_wait"))])]
    if int(knob("LSTEADY", 0)):   # opt-in: L's open palm on the leaf's outer face steadies the door while R seats the c2 pinch (set LH_AFTER2=c2_seat)
        import ck_close as CC
        items.append(SP.Move("L_steady", "L", goals=lambda c: [CC.l_pose(c, math.degrees(CD.door_q(c)), standoff=-knob("LS_PRESS", 0.003))],
                             hand_q=lambda c: CC.flat(c, "L", knob("LP_CURL", 0.15)), allow=("cab", "cab_door", "cab_knob"), T=knob("T_LS", 0.8), after="L_rel"))
    if int(knob("DOOR3", 1)):
        g1, g2 = CD.grasp_k("c1", 0, 1, knob("PHI1", 90.0)), CD.grasp_k("c2", 0, int(knob("SG2", -1)), knob("PHI2", 300.0))   # opt-in SG2 (gate g2: sign +1 phi 300 = 0 mm at door 94-110)
        if int(knob("CANON2", 0)):   # opt-in: R to a pinned posture at the c2 reach (its grasp IK is local: 211 mm miss from a different put-down posture)
            q2 = {kv.split("=")[0]: math.radians(float(kv.split("=")[1])) for kv in str(knob("CANON2_R", "R_clav_elev=6.57;R_clav_prot=11.60;R_shoulder_flex=-16.80;R_shoulder_abd=71.67;R_shoulder_rot=-55.71;R_elbow_flex=95.85;R_forearm_pron=58.52;R_wrist_flex=44.34;R_wrist_dev=6.29")).split(";")}
            _VIA = {}
            items.append(SP.Raw(Step("R_canon2", FH.JointPath("R", lambda c: ([_VIA["q"]] if int(knob("CANON2_VIA", 0)) and "q" in _VIA else []) + [q2], T=knob("CANON2_T", 1.2), stiff={"R_arm": 1.0}, hold_s=0.2, name="R_canon2", claims=("R_arm",)),
                                     lane="R", after=knob("CANON2_AFTER", knob("LC_AFTER", "R_sd_retreat")))))
        if knob("CANON2_LOW", 0.0):   # opt-in: R rests low (joint path to its t-0 lap targets) while L shuts the door; set CANON2_AFTER to start R_canon2 later
            from hoigenbench.skills.reach import group_members

            LOWH = int(knob("CANON2_LOWH", 0))   # opt-in: the hand relaxes to its t-0 targets too (extended fingers poked the table)

            def lowq(c):
                names = list(c.info["actuator_names"]); init = np.asarray(c.info["init_targets"], float)
                arm = [n for n in group_members(c.info, "R_arm") if n in c.cmd.index]
                _VIA["q"] = FH.commanded(c, arm)   # the retreat-end arm pose: R_canon2's via knot (CANON2_VIA)
                return [{n: float(init[names.index(n)]) for n in arm + ([n for n in group_members(c.info, "R_hand") if n in c.cmd.index] if LOWH else [])}]
            items.append(SP.Raw(Step("R_low", FH.JointPath("R", lowq, T=knob("CANON2_LOW", 0.0), stiff={"R_arm": 1.0}, hold_s=0.2, name="R_low", claims=("R_arm", "R_hand") if LOWH else ("R_arm",)),
                                     lane="R", after=knob("LOW_AFTER", "R_sd_retreat"))))
            if knob("CANON2_LOWW", 0.0):   # opt-in: R rests in the lap this long before R_canon2 (CANON2_AFTER=R_lowwait)
                items.append(SP.Raw(Step("R_lowwait", SP.Rest(knob("CANON2_LOWW", 0.0)), lane="R", after="R_low")))
        c2i = CD.pinch_carry("c2", g2, QC, knob("C2_AFTER", "L_wait"), FG, knob("T_PULL2C", knob("T_PULL2", 4.0)))
        if int(knob("C2_QNOM", 0)):   # opt-in: the c2 reach plans with q_nom = the pre-pose IK (restarts) solved just before it
            import ck_close as CC
            qn = {}
            c2i.insert(0, SP.Raw(Step("c2_prep", CC.QnomPrep(g2, qn), lane="gate", after=c2i[0].after)))
            c2i[1].after = "c2_prep"
            c2i[1].plan_kw = {"q_nom": qn}
            c2i[1].reach_tol = (knob("C2_TOL", 6.0), 5.0)
            if int(knob("C2_ALLOW", 0)):
                c2i[1].allow = ("cab", "cab_door", "cab_knob")
            if knob("C2_VIA", ""):   # opt-in: reach via a wrist point offset (a along ed, b along the outer normal, c up) from the pre-pose
                from _lib import padpinch as PD
                va = [float(x) for x in str(knob("C2_VIA", "")).split(",")]

                def _c2goals(c, g=g2):
                    pos, Rm = PD.obj_pose(c, "cab_knob")
                    P = g(c).wrist(pos, Rm, back=knob("PRE", 0.04))
                    _, ed, no, _, _ = CD.frame(c)
                    return [Pose(np.asarray(P.p) + va[0] * ed + va[1] * no + np.array([0, 0, va[2]]), np.asarray(P.R)), P]
                c2i[1].goals = _c2goals
        items += c2i
        items += CD.pinch_carry("c1", g1, knob("Q1END", 0.0), "c2_wait", FG, knob("T_PULL1", knob("T_PULL", 3.0)))
        items += _jhome("R", str(knob("RHOME_AFTER", "c1_wait"))) + ([] if int(knob("HOME_JPONLYR", 0)) else [SP.Raw(Step("R_home", CD.Home("R", T=knob("T_RH", 1.5), fresh_start=bool(knob("HOME_FRESH_R", knob("HOME_FRESH", 0))), **_hkw("R")), lane="R", after="R_jhome" if knob("HOME_JPR", 0.0) else "c1_wait"))])
    else:
        items += [SP.Raw(Step("R_home", CD.Home("R", T=knob("T_RH", 1.5), fresh_start=bool(knob("HOME_FRESH_R", knob("HOME_FRESH", 0))), **_hkw("R")), lane="R", after="R_sd_retreat"))]
    return items


def _jhome(side, after):
    """Opt-in (HOME_JP<side> = T s, default 0 = none): a joint-space min-jerk path of the arm to its t-0 targets (no IK on
    the way: Home's wrist-space path swung the elbow into the trunk), optionally via HOME_JPM<side> = fraction f of the way plus
    shoulder-abduction offset (deg) "f,dabd"; Home then only relaxes the hand."""
    T = knob("HOME_JP" + side, 0.0)
    if not T:
        return []
    from hoigenbench.skills.reach import group_members

    def knots(c):
        names = list(c.info["actuator_names"]); init = np.asarray(c.info["init_targets"], float)
        arm = [n for n in group_members(c.info, f"{side}_arm") + (group_members(c.info, f"{side}_hand") if int(knob("HOME_JPH" + side, 0)) else [])
               if n in c.cmd.index]
        q1 = {n: float(init[names.index(n)]) for n in arm}
        for kv in [x for x in str(knob("HOME_DQ" + side, "")).split(";") if x]:   # opt-in: end-target offsets "joint=deg;..." (default none)
            jn, dv = kv.split("="); q1[jn] = q1[jn] + math.radians(float(dv))
        mid = str(knob("HOME_JPM" + side, ""))
        if not mid:
            return [q1]
        mv = [float(x) for x in mid.split(",")]
        f, dabd, delb = mv[0], mv[1], (mv[2] if len(mv) > 2 else 0.0)
        q0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in arm}
        qm = {n: q0[n] + f * (q1[n] - q0[n]) for n in arm}
        for n in arm:
            if "shoulder_abd" in n:
                qm[n] += math.radians(dabd)
            if "elbow_flex" in n:
                qm[n] += math.radians(delb)
        return [qm, q1]
    only, hand = int(knob("HOME_JPONLY" + side, 0)), int(knob("HOME_JPH" + side, 0))
    nm = f"{side}_home" if only else f"{side}_jhome"
    return [SP.Raw(Step(nm, FH.JointPath(side, knots, T=T, stiff={f"{side}_arm": 1.0}, hold_s=0.5 if only else 0.2, name=nm,
                                         claims=(f"{side}_arm", f"{side}_hand") if hand else (f"{side}_arm",)), lane=side, after=after))]


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(stages(info, ctx))


class _Dbg(Policy):
    def build(self, info, ctx):
        st = stages(info, ctx)
        for s in SP.steps(st):
            print("S11LF STEP", s.name, s.lane, s.after, flush=True)
        raise SystemExit("dbg only")


if int(os.environ.get("CK_DBG", "0")):
    Policy = _Dbg


class _Gate(Policy):
    """Plan-time IK gate of the R drawer hook at slide q in GATE_Q (no sim beyond build)."""
    def build(self, info, ctx):
        ctx.blackboard["ck_bar"] = Bar(ctx); ctx.blackboard["ck_hookf"] = hook_frame(ctx, HOOK)
        names = [n for n in ctx.info["actuator_names"] if n.startswith("R_") and any(j in n for j in ("shoulder", "elbow", "forearm", "wrist", "clav"))]
        from _lib import seatlean as SL
        global ASSUME
        for q, lean in [(float(a), float(b)) for a, b in (v.split(":") for v in os.environ.get("GATE_Q", "0:0").split(","))]:
          ASSUME = SL.lean_targets(ctx, lean) if lean else {}
          print("S11LF GATE lean", lean, flush=True)
          for dz, gap, tag in ((PRE_DZ, PRE_GAP, "pre"), (HOOK_DZ, -PULL_D, "hook")):
                tq, G, _ = ik_target(lambda c: hook_pose(c, q, dz, gap), HOOK)(ctx)
                print("S11LF GATE q", q, tag, "bar", np.round(ctx.blackboard["ck_bar"].at(q), 3), {n[2:]: round(math.degrees(v)) for n, v in tq.items() if n in names}, flush=True)
        raise SystemExit("gate only")


if int(os.environ.get("CK_GATE", "0")):
    Policy = _Gate


if int(os.environ.get("CK_KGATE", "0")):
    Policy = _KGate


def _hkw(side=""):
    """Opt-in Home options (defaults = none): HOME_NOM=1 nom_blend, HOME_WD=up|forearm withdraw leg, HOME_VMAX m/s.
    HOME_WDR / HOME_WDL = "x,y,z;x,y,z;..." world wrist waypoints (withdraw list) for that side only."""
    kw = {}
    wl = str(knob("HOME_WD" + side, "")) if side else ""
    if wl:
        kw["withdraw"] = [[float(a) for a in p.split(",")] for p in wl.split(";")]
    if side and knob("HOME_SETTLE" + side, 0.0):
        kw["settle_T"] = knob("HOME_SETTLE" + side, 0.0)
    if int(knob("HOME_NOM", 0)):
        kw["nom_blend"] = True
    if str(knob("HOME_WD", "")) and "withdraw" not in kw:
        kw["withdraw"] = str(knob("HOME_WD", ""))
    if side and knob("HOME_VMAX" + side, 0.0):
        kw["v_max"] = knob("HOME_VMAX" + side, 0.0)
    elif knob("HOME_VMAX", 0.0):
        kw["v_max"] = knob("HOME_VMAX", 0.0)
    return kw


# opt-in (SPIN_FIX=1, from t >= SPIN_T): the round knob ends the strokes spun about its own axis by a run-dependent angle and the c2 / c1 pad grasps
# are planned in the knob frame; remove that twist (swing-twist about the knob's z) against a reference orientation (f4's knob at the c2 reach) so every
# consumer (grasp plan, seat, hold, carry) sees the same canonical frame. The knob is rotationally symmetric about z, so the frame choice is free.
if int(knob("SPIN_FIX", 0)):
    _PD_obj_pose0 = PD.obj_pose
    _SPIN = {}

    def _despun(ctx, obj):
        pos, Rm = _PD_obj_pose0(ctx, obj)
        on = ctx.t >= knob("SPIN_T", 89.5) or (str(knob("SPIN_FLAG", "")) and bool(ctx.blackboard.get(str(knob("SPIN_FLAG", "")))))
        if obj != "cab_knob" and getattr(obj, "name", obj) != "cab_knob" or not on:
            return pos, Rm
        if "d" not in _SPIN:
            w, x, y, z = [float(v) for v in str(knob("SPIN_REFQ", "0.570499,-0.543232,0.452176,-0.418291")).split(",")]
            Rr = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            Rrel = Rr.T @ Rm                                  # ref -> now, in the ref knob frame
            _SPIN["d"] = math.atan2(Rrel[1, 0] - Rrel[0, 1], Rrel[0, 0] + Rrel[1, 1])   # twist about z
            print("S11MR SPIN deg", round(math.degrees(_SPIN["d"]), 1), "t", round(ctx.t, 2), flush=True)
        c, s = math.cos(_SPIN["d"]), math.sin(_SPIN["d"])
        return pos, Rm @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    PD.obj_pose = _despun
# opt-in (SPIN_L=1): the faster p2 re-pinch (QS_TAGS) leaves the loose round knob spun about its own axis by a few degrees (3.5-5.9),
# and the L brace grasp (planned in the knob frame) then reaches 18 cm higher and slips. From the door at its stop (>= SPIN_L_DOOR deg) until
# SPIN_FLAG (kg_open, where SPIN_FIX takes over) the knob frame's twist about z is removed against the installed run's knob at the L reach.
if int(knob("SPIN_L", 0)):
    _PD_obj_pose1 = PD.obj_pose
    _SPINL = {}

    def _despun_l(ctx, obj):
        pos, Rm = _PD_obj_pose1(ctx, obj)
        if obj != "cab_knob" and getattr(obj, "name", obj) != "cab_knob":
            return pos, Rm
        if ctx.blackboard.get(str(knob("SPIN_FLAG", "kg_open"))):
            return pos, Rm
        if "d" not in _SPINL:
            if math.degrees(float(ctx.obs["extra"].get("cab_door_q", 0.0))) < knob("SPIN_L_DOOR", 105.0):
                return pos, Rm
            w, x, y, z = [float(v) for v in str(knob("SPIN_L_REFQ", "0.487200,-0.473133,0.516708,-0.521338")).split(",")]
            Rr = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            Rrel = Rr.T @ Rm
            _SPINL["d"] = math.atan2(Rrel[1, 0] - Rrel[0, 1], Rrel[0, 0] + Rrel[1, 1])
            print("S11NV SPIN_L deg", round(math.degrees(_SPINL["d"]), 2), "t", round(ctx.t, 2), flush=True)
        c, s = math.cos(_SPINL["d"]), math.sin(_SPINL["d"])
        return pos, Rm @ np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    PD.obj_pose = _despun_l
