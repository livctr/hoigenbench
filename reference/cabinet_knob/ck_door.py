"""Bench: the R hand opens the cabinet door from CLOSED at layout E (cab on_table (0.275, 0.234) yaw 15):
pad pinch on the knob (frozen-target seat), carry the knob along the door arc to Q1 (JointPath, knots from the hinge
CONSTANTS), let go, round the free edge, flat pads on the INNER face, drawer_door.LeafPush to Q2 (the 110 deg stop).
No assists. Knobs (env): Q1 38, Q2 110, T_PULL 2.5, PRE 0.04, FG 6."""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import ck_kg as KP  # noqa: E402  (the knob-grip bench plan, copied for the task scene)
from _lib import stageplan as SP, padpinch as PD, finehand as FH, drawer_door as dd  # noqa: E402
from _lib.knobs import knob  # noqa: E402


class _UpKOPush(dd.LeafPush):
    """Opt-in DP_UPKO: the door-opening LeafPush plus kin.trunk_keep_outs 'upper' (the pushing upper arm vs Chest / Spine2, 5 mm)."""
    def start(self, ctx):
        r = super().start(ctx)
        from hoigenbench.skills.reach import ArmDriver as _AD
        drv = _AD.of(ctx, self.side)
        drv.keep_out = list(drv.keep_out or []) + ctx.kin.trunk_keep_outs(self.side, {"upper": (knob("DP_UPKO_M", 0.0) or True)})   # opt-in DP_UPKO_M (margin m)
        print("S11NM UPKO keep-outs %d" % len(drv.keep_out), flush=True)
        return r
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.grasp.protocol import SetFlag  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

R, K, CAB = "R", "cab_knob", "cab"
G = {}
ALLOW = ("cab", "cab_door", "cab_knob")


def hinge(ctx):
    h = ctx.info["constants"]["objects"][CAB]["hinge"]
    return np.asarray(h["pivot_world"], float), np.asarray(h["axis_world"], float)


def door_q(ctx):
    return float(ctx.obs["extra"].get("cab_door_q", 0.0))


class CabLeaf(dd.Leaf):
    """drawer_door.Leaf for the a18 cabinet door: hinge from constants[cab]["hinge"], angle from obs extra cab_door_q."""
    def __init__(self, ctx, name):
        p, a = hinge(ctx)
        self.name, self.hinge, self.axis, self.pivot = name, True, dd.unit(a), p
        self.range = tuple(math.radians(v) for v in ctx.info["constants"]["objects"][CAB]["hinge"]["range_deg"])

    def q(self, ctx):
        return door_q(ctx)


dd.Leaf = CabLeaf     # this process only (LeafPush builds its Leaf by name)


def rot(ax, a):
    return dd.rot_about(np.asarray(ax, float), a)


def frame(ctx, q=None):
    """Door frame at angle q (rad): ed (hinge -> free edge, horizontal), no (outer-face normal), pivot."""
    p, a = hinge(ctx)
    c = ctx.info["constants"]["objects"][CAB]
    q0 = door_q(ctx)
    kp, _ = PD.obj_pose(ctx, K)
    v = kp - p; v[2] = 0.0
    v = v / np.linalg.norm(v)
    kl = c["knob_local_door"]           # knob origin = xk along the door + td out of the OUTER face: undo the td offset
    ed0 = rot([0.0, 0.0, 1.0], math.atan2(-float(kl[1]), float(kl[0]))) @ v
    ed = rot(a, (q if q is not None else q0) - q0) @ ed0
    no = np.cross(ed, [0.0, 0.0, 1.0])
    return p, ed, no, float(c["door_width"]), float(kp[2])


def graspR(ctx):
    if "g" not in G:
        pos, Rm = PD.obj_pose(ctx, K)
        gs = PD.plan(ctx, R, KP.HALF, int(knob("AXR", 0)), sign=int(knob("SGR", 1)), obstacles=KP.OBST, origin=KP.ORG, pose=(pos, Rm),
                     top=1, phis=[math.radians(knob("PHIR", 90.0))])
        G["g"] = gs[0]
        print("S11LB RGRASP", gs[0].ik, flush=True)
    return G["g"]


def pre_pose(ctx):
    pos, Rm = PD.obj_pose(ctx, K)
    return graspR(ctx).wrist(pos, Rm, back=knob("PRE", 0.04))


def open_q(ctx):
    return graspR(ctx).q_open(0.010, 0.010)


def pull_knots(ctx):
    from hoigenbench.skills.reach import commanded
    p, a = hinge(ctx)
    q0 = door_q(ctx)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    p0, R0 = PD.obj_pose(ctx, K)
    W = ctx.kin.wrist(R)
    tp, tR = R0.T @ (np.asarray(W.p) - p0), R0.T @ np.asarray(W.R)
    names = FH.arm_names(ctx.info, R)
    q = commanded(ctx, names)
    hq = commanded(ctx, [n for n in ctx.info["actuator_names"] if n.startswith("R_") and n not in names])
    out, errs = [], []
    E0, S0 = np.asarray(ctx.kin.body_pose("RightForeArm").p, float), np.asarray(ctx.kin.body_pose("RightArm").p, float)
    for qd in np.linspace(q0, math.radians(knob("Q1", 38.0)), int(knob("NKN", 6)))[1:]:
        Rq = rot(a, qd - q0)
        pk, Rk = p + Rq @ (p0 - p), Rq @ R0
        kw = {}
        if os.environ.get("PK_TAG", "") and os.environ.get("PK_TAG", "") in str(knob("ELOW_TAGS", "")).split(","):   # opt-in: elbow-low point row in the carry IK
            kw["extra_points"] = [("RightForeArm", (0.0, 0.0, 0.0), np.array([E0[0], E0[1], S0[2] - knob("ELOW_" + os.environ["PK_TAG"].upper() + "DZ", knob("ELOW_DZ", 0.06))]), knob("ELOW_W", 0.3))]
        if os.environ.get("PK_TAG", "") and os.environ.get("PK_TAG", "") in str(knob("EOUT_TAGS", "")).split(","):   # opt-in: elbow-out point row (upper arm off the chest) in the carry IK
            kw["extra_points"] = [("RightForeArm", (0.0, 0.0, 0.0), E0 + np.array([knob("EOUT_DX", 0.0), knob("EOUT_DY", -0.03), knob("EOUT_DZ", 0.0)]), knob("EOUT_W", 0.3))]
        s1 = FH.solve(ctx, R, Pose(pk + Rk @ tp, Rk @ tR), hq, None, seed=q, iters=100, restarts=False, **kw)
        q = {n: float(s1.targets.get(n, q[n])) for n in names}
        out.append(dict(q)); errs.append(round(float(s1.pos_err_true_m) * 1e3, 1))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    print("S11LB pull knots err_mm", errs, "elbow", [round(math.degrees(k["R_elbow_flex"])) for k in out],
          "clav", [round(math.degrees(k["R_clav_elev"])) for k in out], "abd", [round(math.degrees(k["R_shoulder_abd"])) for k in out], os.environ.get("PK_TAG", ""), flush=True)
    return out


def flat_q(ctx):
    names = FH.arm_names(ctx.info, R)
    # fix: hand joints only (an earlier version also wrote R_hip / R_knee / R_ankle = 0: the right leg straightened and
    # lifted the pelvis 19 cm off the seat at the push, ch3 / f1-f7)
    return {n: (0.3 if n == "R_thumb_cmc_abd" else 0.0) for n in ctx.info["actuator_names"] if n.startswith("R_") and n not in names
            and any(f in n for f in ("thumb", "index", "middle", "ring", "little", "pinky"))}


def hook_q(ctx):
    q = flat_q(ctx)
    for n in q:
        if any(f in n for f in ("index", "middle", "ring", "pinky", "little")) and "abd" not in n:
            q[n] = knob("HOOK", 0.9)
    return q


def gate(ctx):
    names = FH.arm_names(ctx.info, R)
    for qd in [float(v) for v in os.environ.get("GQ", "40,60,85,110").split(",")]:
        for point in ("pads", "hook", "tips"):
            for k, f in enumerate(FD):
                w = float(ctx.info["constants"]["objects"][CAB]["door_width"])
                P = _pads(ctx, w - knob("S_IN", 0.04), 0.0, 0.0, (f,), q=math.radians(qd), point=point)[0]
                sol = FH.solve(ctx, R, P, flat_q(ctx) if point == "pads" else hook_q(ctx), None, iters=150, restarts=True)
                dg = {n[2:]: round(math.degrees(v)) for n, v in sol.targets.items() if n in names}
                print(f"S11LB GATE q {qd:.0f} {point} fd{k} err {sol.pos_err_true_m * 1e3:.0f} clav {dg.get('clav_elev')} sfl {dg.get('shoulder_flex')} sabd {dg.get('shoulder_abd')} elb {dg.get('elbow_flex')} pron {dg.get('forearm_pron')} wfl {dg.get('wrist_flex')} wdev {dg.get('wrist_dev')}", flush=True)
                ctx.kin.sync(ctx.obs["mj_qpos"])
    raise SystemExit("gate only")


def back_pose(ctx):
    """Straight out of the knob along the outer normal (6 cm), wrist orientation kept."""
    ctx.kin.sync(ctx.obs["mj_qpos"])
    W = ctx.kin.wrist(R)
    _, _, no, _, _ = frame(ctx)
    return Pose(np.asarray(W.p) + knob("BACK", 0.06) * no, np.asarray(W.R))


def _pads(ctx, s, n_off, standoff, fdirs, q=None, point="pads"):
    p, ed, no, w, z = frame(ctx, q)
    pf = dd.pad_frame(ctx, R, flat_q(ctx) if point == "pads" else hook_q(ctx), point=point)
    c = p + s * ed + n_off * no; c[2] = z + knob("DZ", 0.0)
    up = np.array([0.0, 0.0, 1.0])
    return [dd.pad_pose(pf, c, no, f(ed, up), standoff) for f in fdirs]


FD = (lambda ed, up: -ed, lambda ed, up: dd.unit(up - ed), lambda ed, up: up)


PT = os.environ.get("PT", "hook")
FDI = [int(v) for v in os.environ.get("FDI", "1").split(",")]


def hq_pt(ctx):
    return flat_q(ctx) if PT == "pads" else hook_q(ctx)


def via_pose(ctx):
    _, _, _, w, _ = frame(ctx)
    if int(knob("VIA_SOM", 0)):     # the via = the in pose backed off VIA_SO along the inner normal (planner routes round the edge)
        return _pads(ctx, w - knob("S_IN", 0.04), 0.0, knob("VIA_SO", 0.07), [FD[i] for i in FDI], point=PT)
    return _pads(ctx, w + knob("VIA_PAST", 0.05), -knob("VIA_IN", 0.03), 0.0, [FD[i] for i in FDI], point=PT)


def in_pose(ctx):
    _, _, _, w, _ = frame(ctx)
    return _pads(ctx, w - knob("S_IN", 0.04), 0.0, knob("STANDOFF", 0.03), [FD[i] for i in FDI], point=PT)


class DMon(Skill):
    name, claims = "dmon", ()

    def start(self, ctx):
        self.t_expected_end = ctx.t + 1e6; self.last = -1

    def step(self, ctx):
        k = int(ctx.t * 2)
        if k != self.last:
            self.last = k
            kp, _ = PD.obj_pose(ctx, K)
            print(f"S11LB t {ctx.t:.1f} door {math.degrees(door_q(ctx)):.1f} knob {np.round(kp, 3)} held {ctx.blackboard.get('rg_held')} "
                  f"F {ctx.blackboard.get('rg_F')} lost {ctx.blackboard.get('rg_lost')}", flush=True)
        return Status.RUNNING


def stages(info, ctx):
    FG = knob("FG", 6.0)
    pkw = {}
    if int(knob("QNOM", 1)):
        names = FH.arm_names(ctx.info, R)
        sol = FH.solve(ctx, R, pre_pose(ctx), open_q(ctx), None, iters=150, restarts=True)
        pkw = {"q_nom": {n: float(v) for n, v in sol.targets.items() if n in names}, **({"w_post": knob("W_POST", 1.0)} if int(knob("WP", 0)) else {}), **({"posture": None} if int(knob("NOPOST", 0)) else {})}
        ctx.kin.sync(ctx.obs["mj_qpos"])
        print("S11LB qnom", {n[2:]: round(math.degrees(v)) for n, v in pkw["q_nom"].items()}, "hook", {n: round(v, 2) for n, v in hook_q(ctx).items() if v}, flush=True)
    items = [SP.Raw(Step("dmon", DMon(), lane="mon4")),
             SP.Move("R_reach", R, goals=lambda c: [pre_pose(c)], hand_q=open_q, settle=True, T=knob("T_REACH", 2.0), plan_kw=pkw),
             SP.Raw(Step("R_seat", KP.FrozenPadSeat(R, K, graspR, "rg", F_goal=FG, moved_max=knob("MOVED", 0.03), edge_mm=3.0,
                                                    grip_kw=dict(open_t=0.010, open_f=0.010)), lane=R, after="R_reach_settle")),
             SP.Raw(Step("R_hold", PD.PadHold(R, K, graspR, "rg", F_goal=FG, timeout_s=60.0, open_t=0.010, open_f=0.010),
                         lane="R_hand", after="R_seat")),
             SP.Raw(Step("R_pull", FH.JointPath(R, pull_knots, T=knob("T_PULL", 2.5), stiff={"R_arm": 1.0}, hold_s=0.2, name="R_pull",
                                                claims=("R_arm",)), lane=R, after="R_seat")),
             SP.Raw(Step("R_rel", SetFlag("rg_open"), lane="flags", after="R_pull")),
             SP.Raw(Step("R_wait", SP.Rest(0.4), lane=R, after="R_rel")),
             SP.Move("R_back", R, allow=ALLOW, goals=lambda c: [back_pose(c)], hand_q=hq_pt, T=0.8, after="R_wait"),
             SP.Move("R_via", R, allow=(ALLOW if int(knob("VIA_ALLOW", 0)) else ()), goals=via_pose, hand_q=hq_pt, T=1.0, after="R_back"),
             SP.Move("R_in", R, allow=ALLOW, goals=in_pose, hand_q=hq_pt, settle=True, T=0.8, after="R_via"),
             SP.Raw(Step("R_dpush", (_UpKOPush if int(knob("DP_UPKO", 0)) else dd.LeafPush)(R, CAB, math.radians(knob("Q2", 110.0)), lambda c: frame(c)[2], hq_pt(ctx), parts=(CAB,),
                                               T=knob("T_PUSH", 2.0), f_set=knob("F_SET", 6.0), f_max=knob("F_MAX", 20.0), rot_frac=knob("ROTF", 1.0)),
                         lane=R, after="R_in_settle"))]
    if knob("Q2A", 0.0) > 0:      # two pushes: the first to Q2A (from the pull's end), re-place the hand, the second to Q2
        items[-1].step.skill.q_target = math.radians(knob("Q2A", 0.0))
        items += [SP.Move("R_via2", R, goals=via_pose, hand_q=hq_pt, T=1.0, after="R_push"),
                  SP.Move("R_in2", R, allow=ALLOW, goals=in_pose, hand_q=hq_pt, settle=True, T=0.8, after="R_via2"),
                  SP.Raw(Step("R_push2", dd.LeafPush(R, CAB, math.radians(knob("Q2", 110.0)), lambda c: frame(c)[2], hq_pt(ctx), parts=(CAB,),
                                                     T=knob("T_PUSH", 2.0), f_set=knob("F_SET", 6.0), f_max=knob("F_MAX", 20.0)),
                              lane=R, after="R_in2_settle"))]
    if int(knob("STOPAFTER", 0)):   # pinch carry only (close by the knob: Q1 below the start angle), then let go
        items = [it for it in items if it.name in ("dmon", "R_reach", "R_reach_settle", "R_seat", "R_hold", "R_pull", "R_rel", "R_wait")]
    if int(knob("NOPULL", 0)):     # door starts ajar: the R hand goes straight to the inner face and pushes it to the stop
        items = [it for it in items if it.name in ("dmon", "R_via", "R_in", "R_in_settle", "R_push")]
        for it in items:
            if it.name == "R_via":
                it.after = None
                it.T = knob("T_IN", 1.6)
    return [SP.Stage("door_open", items)]


class Policy0(PlanPolicy):
    def build(self, info, ctx):
        if int(knob("GATE", 0)):
            gate(ctx)
        return SP.plan(stages(info, ctx))


# ---- chained open from CLOSED: pinch carry 1 (phi 90) -> re-pinch carry 2 (phi 300) -> inner-face push to the stop ----
def grasp_k(tag, ax, sg, phi):
    def g(ctx):
        if tag not in G:
            pos, Rm = PD.obj_pose(ctx, K)
            G[tag] = PD.plan(ctx, R, KP.HALF, ax, sign=sg, obstacles=KP.OBST, origin=KP.ORG, pose=(pos, Rm), top=1, phis=[math.radians(phi)])[0]
            print("S11LB GRASP", tag, G[tag].ik, flush=True)
        return G[tag]
    return g


def knots_to(q_deg, side=R, tag=""):
    def fn(ctx):
        os.environ["Q1"] = str(q_deg)
        os.environ["PK_TAG"] = tag
        return pull_knots(ctx)
    return fn


def pinch_carry(tag, g, q_to, after, FG, T):
    def pre(ctx):
        pos, Rm = PD.obj_pose(ctx, K)
        return g(ctx).wrist(pos, Rm, back=knob("PRE", 0.04))

    def qnom_plan_kw(ctx):
        return {}
    qs = tag in str(knob("QS_TAGS", "")).split(",")   # opt-in QS_TAGS: quick re-pinch (no reach settle, pre-shifted frozen seat, faster close)
    op = knob("QS_OPEN", 0.010) if qs else 0.010
    skw, gkw = {}, dict(open_t=op, open_f=op)
    if qs:
        sh = str(knob("QS_SHIFT_" + tag.upper(), ""))
        if sh:
            skw["shift0"] = np.array([float(x) for x in sh.split(",")]) * 1e-3
        skw.update(T_app=knob("QS_TAPP", 0.6), settle_s=knob("QS_SETTLE", 0.12))
        gkw.update(v_close=knob("QS_VCLOSE", 0.03), kf=knob("QS_KF", 5.0))
    items = [SP.Move(f"{tag}_reach", R, goals=lambda c: [pre(c)], hand_q=lambda c: g(c).q_open(op, op), settle=not qs, T=knob("QS_TREACH", 1.2) if qs else 1.2, after=after),
            SP.Raw(Step(f"{tag}_seat", KP.FrozenPadSeat(R, K, g, tag, F_goal=FG, moved_max=knob("MOVED", 0.05), edge_mm=3.0,
                                                       grip_kw=gkw, **skw), lane=R, after=f"{tag}_reach" if qs else f"{tag}_reach_settle")),
            SP.Raw(Step(f"{tag}_hold", PD.PadHold(R, K, g, tag, F_goal=FG, timeout_s=60.0, open_t=0.010, open_f=0.010), lane="R_hand", after=f"{tag}_seat")),
            SP.Raw(Step(f"{tag}_carry", FH.JointPath(R, knots_to(q_to, tag=tag), T=T, stiff={"R_arm": 1.0}, hold_s=0.2, name=f"{tag}_carry", claims=("R_arm",)),
                        lane=R, after=f"{tag}_seat")),
            SP.Raw(Step(f"{tag}_rel", SetFlag(f"{tag}_open"), lane="flags", after=f"{tag}_carry")),
            SP.Raw(Step(f"{tag}_wait", SP.Rest(0.4), lane=R, after=f"{tag}_rel"))]
    if tag in str(knob("QN_TAGS", "")).split(","):     # opt-in: the pinch reach prefers an abducted shoulder (upper arm off the chest)
        items[0].plan_kw = dict(items[0].plan_kw, q_nom={"R_shoulder_abd": math.radians(knob("QN_ABD", 15.0))}, w_post={"shoulder_abd": knob("QN_W", 6.0)})
    if tag in str(knob("ELEV_TAGS", "")).split(","):     # opt-in: the re-pinch reach keeps the upper arm lower (ADL posture elev_deg)
        items[0].plan_kw = {"posture": {"elev_deg": knob("ELEV_DEG", 78.0), "w_elev": knob("ELEV_W", 60.0)}}   # opt-in ELEV_W (default = POSTURE_ADL w_elev)
    return items


def chain_open(info, ctx):
    FG = knob("FG", 6.0)
    g1, g2 = grasp_k("p1", 0, 1, 90.0), grasp_k("p2", 0, -1, knob("P2_PHI", 300.0))   # opt-in P2_PHI
    names = FH.arm_names(ctx.info, R)
    pos, Rm = PD.obj_pose(ctx, K)
    sol = FH.solve(ctx, R, g1(ctx).wrist(pos, Rm, back=knob("PRE", 0.04)), g1(ctx).q_open(0.01, 0.01), None, iters=150, restarts=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    it1 = pinch_carry("p1", g1, knob("QA", 38.0), None, FG, knob("T_PULL", 2.5))
    it1[0].plan_kw = {"q_nom": {n: float(v) for n, v in sol.targets.items() if n in names}}
    it1[0].reach_tol = (knob("P1_TOL", 6.0), 5.0)    # the drawer unit beside the knob leaves ~3 mm clearance (2.4-3 mm reach error)
    it2 = pinch_carry("p2", g2, knob("QB", 82.0), "p1_wait", FG, knob("T_PULL2", 4.0))
    items = [SP.Raw(Step("dmon", DMon(), lane="mon4"))] + it1 + it2 + [
        SP.Move("R_back", R, allow=ALLOW, goals=lambda c: [back_pose(c)], hand_q=hq_pt, T=0.8, after="p2_wait"),
        SP.Move("R_via", R, goals=via_pose, hand_q=hq_pt, T=1.2, after="R_back"),
        SP.Move("R_in", R, allow=ALLOW, goals=in_pose, hand_q=hq_pt, settle=True, T=0.8, after="R_via"),
        SP.Raw(Step("R_dpush", (_UpKOPush if int(knob("DP_UPKO", 0)) else dd.LeafPush)(R, CAB, math.radians(knob("Q2", 110.0)), lambda c: frame(c)[2], hq_pt(ctx), parts=(CAB, "cab_door", "cab_knob"),
                                          T=knob("T_PUSH", 2.0), f_set=knob("F_SET", 6.0), f_max=knob("F_MAX", 30.0),
                                          retract=knob("DP_RET", 0.04), T_retract=knob("DP_TRET", 0.4)), lane=R, after="R_in_settle"))]   # opt-in DP_RET / DP_TRET (defaults = LeafPush's)
    if knob("RSYNC_T", 0.0):   # opt-in RSYNC_T (s): after the push, a joint-space min-jerk move of the R arm to RSYNC_Q (json {joint: rad}:
        import json as _json     # the installed v11 run's R arm at its push end) so the drawer / driver chain starts from the tuned state
        from hoigenbench.skills.reach import group_members
        _qp = str(knob("RSYNC_Q", "rsync_q.json")); _q = _json.load(open(_qp if os.path.isabs(_qp) else os.path.join(HERE, _qp)))

        def _sync_knots(c):
            arm = [n for n in group_members(c.info, "R_arm") + (group_members(c.info, "R_hand") if int(knob("RSYNC_H", 0)) else [])
                   if n in c.cmd.index and n in _q]
            return [{n: float(_q[n]) for n in arm}]
        items.append(SP.Raw(Step("R_sync", FH.JointPath(R, _sync_knots, T=knob("RSYNC_T", 0.0), stiff={"R_arm": 1.0}, hold_s=0.2, name="R_sync",
                                                         claims=("R_arm", "R_hand") if int(knob("RSYNC_H", 0)) else ("R_arm",)), lane=R, after="R_dpush")))
    return [SP.Stage("door_open_chain", items)]


class ChainPolicy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(chain_open(info, ctx))


Policy = ChainPolicy if int(os.environ.get("CHAIN", "0")) else Policy0


# ---- chained CLOSE from the 110 stop: L knob pinch carry 110 -> QL, release; R re-pinch phi 300 QL -> QC; R phi 90 QC -> 0 ----
def chain_close(info, ctx):
    FG = knob("FG", 6.0)
    os.environ.setdefault("Q_OPEN", str(knob("QL", 80.0)))
    g1, g2 = grasp_k("p1", 0, 1, 90.0), grasp_k("p2", 0, -1, 300.0)
    items = [SP.Raw(Step("dmon", DMon(), lane="mon4")),
             SP.Move("L_reach", "L", goals=lambda c: [KP.pre_pose(c)], hand_q=KP.open_q, settle=True, T=2.0),
             SP.Raw(Step("L_seat", KP.FrozenPadSeat("L", K, KP.grasp, "kg", F_goal=FG, moved_max=0.05, edge_mm=3.0,
                                                    grip_kw=dict(open_t=0.010, open_f=0.010)), lane="L", after="L_reach_settle")),
             SP.Raw(Step("L_hold", PD.PadHold("L", K, KP.grasp, "kg", F_goal=FG, timeout_s=60.0, open_t=0.010, open_f=0.010), lane="L_hand", after="L_seat")),
             SP.Raw(Step("L_carry", FH.JointPath("L", KP.open_knots, T=knob("T_LC", 4.0), stiff={"L_arm": 1.0}, hold_s=0.2, name="L_carry",
                                                 claims=("L_arm",)), lane="L", after="L_seat")),
             SP.Raw(Step("L_rel", SetFlag("kg_open"), lane="flags", after="L_carry")),
             SP.Raw(Step("L_wait", SP.Rest(0.5), lane="L", after="L_rel")),
             SP.Raw(Step("L_home", Home("L", T=knob("T_LH", 1.5)), lane="L", after="L_wait"))]
    if int(knob("SKIP_P2", 0)):    # the L hand's way home swings the door on to ~26 deg (cc4 / cc6): R phi 90 carries it shut
        items += pinch_carry("p1", g1, 0.0, "L_home", FG, knob("T_PULL", 3.0))
    else:
        items += pinch_carry("p2", g2, knob("QC", 30.0), os.environ.get("P2_AFTER", "L_home"), FG, knob("T_PULL2", 4.0))
        items += pinch_carry("p1", g1, 0.0, "p2_wait", FG, knob("T_PULL", 3.0))
    return [SP.Stage("door_close_chain", items)]


class CloseChainPolicy(PlanPolicy):
    def build(self, info, ctx):
        return SP.plan(chain_close(info, ctx))


if int(os.environ.get("CCHAIN", "0")):
    Policy = CloseChainPolicy
