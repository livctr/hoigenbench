"""Door shut by open-hand pushes on the leaf's OUTER face (no knob pinch): L palm push from the stop (~101) to QLP,
then R fingertip push (palm down) QLP -> shut. Plan-time gate CloseGate (IK along the arc for both hands)."""
import math
import numpy as np
from _lib import finehand as FH, drawer_door as dd
from _lib.knobs import knob
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
import ck_door as CD

UP = np.array([0.0, 0.0, 1.0])
JN = ("clav_elev", "shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")


def flat(ctx, side, curl=0.0):
    names = FH.arm_names(ctx.info, side)
    q = {n: (0.3 if n.endswith("thumb_cmc_abd") else 0.0) for n in ctx.info["actuator_names"] if n.startswith(side + "_") and n not in names
         and not any(s in n for s in ("hip", "knee", "ankle"))}
    if curl:
        for n in q:
            if any(f in n for f in ("index", "middle", "ring", "pinky", "little")) and "abd" not in n:
                q[n] = curl
    return q


def leaf(ctx, q_deg):
    """pivot, ed (hinge -> free edge), no (outer normal), outer-face offset, knob z at door angle q_deg."""
    p, ed, no, w, z = CD.frame(ctx, math.radians(q_deg))
    return p, ed, no, w, z


def outer_pt(ctx, q_deg, r, z):
    p, ed, no, w, _ = leaf(ctx, q_deg)
    c = p + r * ed + knob("THK", 0.018) * no
    c[2] = z
    return c, ed, no


def l_pose(ctx, q_deg, r=None, z=None, fdir=None, standoff=0.0):
    r = knob("LP_R", 0.20) if r is None else r
    z = knob("LP_Z", 0.87) if z is None else z
    c, ed, no = outer_pt(ctx, q_deg, r, z)
    pf = dd.pad_frame(ctx, "L", flat(ctx, "L", knob("LP_CURL", 0.15)), point="pads")
    fd = int(knob("LP_FD", 1)) if fdir is None else fdir
    f = [-ed, dd.unit(UP - ed), UP, dd.unit(UP + no)][fd]
    return dd.pad_pose(pf, c, -no, f, standoff)


def r_pose(ctx, q_deg, r=None, z=None, standoff=0.0, yaw=None):
    r = knob("RP_R", 0.22) if r is None else r
    z = knob("RP_Z", 0.87) if z is None else z
    c, ed, no = outer_pt(ctx, q_deg, r, z)
    pf = dd.pad_frame(ctx, "R", flat(ctx, "R", knob("RP_CURL", 0.25)), point="tips")
    d = -no
    f = d if yaw is None else CD.rot(UP, math.radians(yaw)) @ d
    tilt = math.radians(knob("RP_TILT", 20.0))       # fingers pitched down a little: tips lead, palm faces down-back
    f = dd.unit(np.cos(tilt) * f - np.sin(tilt) * UP)
    nw = dd.unit(-UP - f * float(-UP @ f))
    return dd.pad_pose(pf, c, d, f, standoff, n_w=nw)


def ik_report(ctx, side, P, hq, tag):
    names = FH.arm_names(ctx.info, side)
    s = FH.solve(ctx, side, P, hq, None, iters=150, restarts=True)
    q = {n: math.degrees(float(s.targets.get(n, 0.0))) for n in names}
    k = ctx.kin
    k.set_commanded({n: float(s.targets[n]) for n in names if n in s.targets}); k.mj.mj_kinematics(k.m, k.d)
    pre = "Right" if side == "R" else "Left"
    el = np.asarray(k.body_pose(f"{pre}ForeArm").p); sh = np.asarray(k.body_pose(f"{pre}Arm").p); ch = np.asarray(k.body_pose("Spine2").p)
    print("S11ND GATE", tag, "err_mm", round(float(s.pos_err_true_m) * 1e3, 1), " ".join(f"{j}={q.get(side + '_' + j, float('nan')):.0f}" for j in JN),
          "elbow", np.round(el, 3).tolist(), "elb-chest_y", round(float(el[1] - ch[1]), 3), "wrist", np.round(P.p, 3).tolist(), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return s


class CloseGate(Skill):
    def __init__(self):
        self.name, self.claims, self.t_expected_end = "close_gate", (), None

    def start(self, ctx):
        print("S11ND GATE door", round(math.degrees(CD.door_q(ctx)), 1), flush=True)
        for fd in [int(v) for v in str(knob("G_LFD", "0,1,2")).split(",")]:
            for r in [float(v) for v in str(knob("G_LR", "0.16,0.22")).split(",")]:
                for q in [float(v) for v in str(knob("G_LQ", "101,90,80,70,60")).split(",")]:
                    ik_report(ctx, "L", l_pose(ctx, q, r=r, fdir=fd), flat(ctx, "L"), f"L fd{fd} r{r} q{q}")
        for yw in [float(v) for v in str(knob("G_RYAW", "0,20")).split(",")]:
            for q in [float(v) for v in str(knob("G_RQ", "80,70,60,45,30,15,0")).split(",")]:
                ik_report(ctx, "R", r_pose(ctx, q, yaw=yw), flat(ctx, "R"), f"R yaw{yw} q{q}")
        raise SystemExit("close gate only")

    def step(self, ctx):
        return Status.DONE


class GripGate(Skill):
    """c2 knob-pinch grasp IK over phi / sign at knob poses rotated about the hinge to door angles G_CQ (plan time)."""
    def __init__(self):
        self.name, self.claims, self.t_expected_end = "grip_gate", (), None

    def start(self, ctx):
        from _lib import padpinch as PD
        import ck_kg as KP
        p, a = CD.hinge(ctx)
        q0 = CD.door_q(ctx)
        pos0, R0 = PD.obj_pose(ctx, CD.K)
        print("S11ND GG door", round(math.degrees(q0), 1), "knob", np.round(pos0, 3).tolist(), flush=True)
        for qd in [float(v) for v in str(knob("G_CQ", "94,101,106,110")).split(",")]:
            Rq = CD.rot(a, math.radians(qd) - q0)
            pos, Rm = p + Rq @ (pos0 - p), Rq @ R0
            for sg in [int(v) for v in str(knob("G_SG", "-1,1")).split(",")]:
                for ph in [float(v) for v in str(knob("G_PHI", "0,30,60,90,120,150,180,210,240,270,300,330")).split(",")]:
                    try:
                        g = PD.plan(ctx, CD.R, KP.HALF, 0, sign=sg, obstacles=KP.OBST, origin=KP.ORG, pose=(pos, Rm), top=1, phis=[math.radians(ph)])[0]
                        print("S11ND GG q", qd, "sg", sg, "phi", ph, g.ik, flush=True)
                    except Exception as e:
                        print("S11ND GG q", qd, "sg", sg, "phi", ph, "ERR", repr(e)[:120], flush=True)
                    ctx.kin.sync(ctx.obs["mj_qpos"])
        raise SystemExit("grip gate only")

    def step(self, ctx):
        return Status.DONE


class QnomPrep(Skill):
    """Solve the pinch pre-pose IK (restarts) once and hand its arm targets to the reach Move as q_nom (planner seed / posture)."""
    def __init__(self, g, store, side="R"):
        self.name, self.claims, self.t_expected_end = "qnom_prep", (), None
        self.g, self.store, self.side = g, store, side

    def start(self, ctx):
        from _lib import padpinch as PD
        pos, Rm = PD.obj_pose(ctx, CD.K)
        g = self.g(ctx)
        P = g.wrist(pos, Rm, back=knob("PRE", 0.04))
        names = FH.arm_names(ctx.info, self.side)
        s = FH.solve(ctx, self.side, P, g.q_open(0.010, 0.010), None, iters=200, restarts=True)
        self.store.clear(); self.store.update({n: float(v) for n, v in s.targets.items() if n in names})
        print("S11ND QNOM err_mm", round(float(s.pos_err_true_m) * 1e3, 1), {n[2:]: round(math.degrees(v)) for n, v in self.store.items()}, flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])

    def step(self, ctx):
        return Status.DONE
