"""R cylinder wrap of the v4 banana base (below the hinges) on the L-held upright banana; L lets go after."""
import math, os
import numpy as np
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded
from _lib import finehand as FH, cylwrap as CW, posture as PO

BAN = "banana"
XB, HW, ZAX = -0.095, 0.040, 0.0195   # wrap zone (planner) height 40 mm; the real fist spans ~70 mm (index ~50 mm above the zone centre)
XC = XB + HW / 2
M = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)       # cylinder frame in the banana frame (cyl z = banana x)
SP = float(os.environ.get("PB_WSP", "105"))                   # wrap spin about the axis (banana frame), plan-time natural 90-120
CT = eval(os.environ.get("PB_WCT", "{'thumb': 12, 'index': 6, 'middle': 6, 'ring': 5, 'little': 3}"))
BACKS = eval(os.environ.get("PB_WBK", "[(0.09, 0.06), (0.05, 0.0), (0.0, 0.0)]"))   # (back along the approach, up) m
WT = float(os.environ.get("PB_WT", "2.4"))
_W = {}


def hand_now(ctx, side):
    return {n: float(ctx.obs["targets"][i]) for i, n in enumerate(ctx.info["actuator_names"])
            if n.startswith(side + "_") and n.split("_")[1] in ("thumb", "index", "middle", "ring", "little")}


def wrap_knots(ctx):
    o = ctx.scene.obj(BAN); Rb = np.asarray(o.R, float); pb = np.asarray(o.pos, float)
    pc = pb + Rb @ np.array([XC + float(os.environ.get('PB_WDX', '-0.012')), 0, ZAX])   # wrap centre shifted toward the base end
    w = CW.CylWrap(ctx, "R", 0.0205, HW, thumb_side=1.0, pF=eval(os.environ.get("PB_WPF", "(0.075, 0.09)")), gamma=eval(os.environ.get("PB_WGAM", "(0.0, 30.0)")))
    a = math.radians(SP)
    Ro = Rb @ M @ np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    hq = w.q(-1.0)
    Q, E = [], []
    ye = min(float(q[1]) for q in ctx.info["constants"]["table"]["polygon"])
    W0 = w.wrist_pose(pc, Ro, back=BACKS[0][0])
    V1 = eval(os.environ.get("PB_WV1", "(0.14, -0.20, 0.84)"))   # via 1 (dx from the pre-pose, y from the table edge, z): up from the lap, clear of the chest
    k = ctx.kin; k.sync(ctx.obs["mj_qpos"]); Wn = k.wrist("R"); Wn = Pose(np.asarray(Wn.p, float).copy(), np.asarray(Wn.R, float).copy())
    V0 = eval(os.environ.get("PB_WV0", "(0.05, 0.0, 0.12)"))     # via 0: the lap hand rises (and out) in its own orientation first
    goals = [Pose(Wn.p + np.array(V0), Wn.R)] if V0 else []
    goals += [Pose(np.array([W0.p[0] + V1[0], ye + V1[1], V1[2]]), W0.R),
             Pose(np.array([W0.p[0] + 0.06, ye - 0.14, W0.p[2] + BACKS[0][1]]), W0.R)]     # via 2: above the table top, behind the edge
    goals += [Pose(w.wrist_pose(pc, Ro, back=back).p + np.array([0, 0, up]), W0.R) for back, up in BACKS]
    for g in goals:
        r = PO.natural_solve(ctx, "R", {0: g}, hand_q=hq, backend="kin")
        arm = {k: v for k, v in r.q.items() if k.startswith("R_") and k.split("_")[1] not in ("thumb", "index", "middle", "ring", "little")}
        Q.append({**arm, **hq}); E.append(round(float(r.err_mm), 1))
    nv = len(goals) - len(BACKS)                                  # via knots: keep the upper arm off the chest (dev runs:
    ABD, CLP = [math.radians(float(x)) for x in os.environ.get("PB_WVA", "18,0").split(",")]   # clavicle retraction + adduction pressed it, 100-300 N)
    for kq in Q[:nv]:
        kq["R_shoulder_abd"] = max(kq["R_shoulder_abd"], ABD)
        kq["R_clav_prot"] = max(kq["R_clav_prot"], CLP)
    _W["cw"] = w
    print("S11GF wrap plan pc", np.round(pc, 3), "sp", SP, "errs", E, "opp", w.report.get("opp_deg"), flush=True)
    ctx.mark(skill="s11gf", event="wrap_plan", errs=E, pc=[round(float(x), 4) for x in pc])
    return Q


def l_open_knots(ctx):
    arm = commanded(ctx, FH.arm_names(ctx.info, "L"))
    return [{**arm, **{n: 0.0 for n in FH.hand_names(ctx.info, "L")}}]


def steps(after):
    wrapped = lambda c: c.blackboard.get("steps", {}).get("R_wgrasp") == "done"      # noqa: E731
    st = [Step("R_wpath", FH.JointPath("R", wrap_knots, WT, stiff={"R_arm": 1.0}, name="R_wpath"), lane="R", after=after),
          Step("R_wgrasp", CW.CylGrasp("R", BAN, lambda c: _W["cw"], targets=CT, T=0.6, hold_s=0.3, past_max=float(os.environ.get("PB_WPM", "0.6"))), lane="R", after="R_wpath"),
          Step("R_whold", CW.CylHold("R", BAN, targets=CT), lane="R_hand", after="R_wgrasp",
               until=lambda c: bool(c.blackboard.get("a_open")) and os.environ.get("PB_STAGE") in ("a", "a2")),
          Step("R_keep", FH.JointPath("R", lambda c: [commanded(c, FH.arm_names(c.info, "R"))], T=0.1, hold_s=60.0, name="R_keep",
                                      claims=("R_arm",), timeout_s=70.0, until=lambda c: bool(c.blackboard.get("a_open"))), lane="R", after="R_wgrasp"),
          Step("L_open", FH.JointPath("L", l_open_knots, 0.6, hold_s=float(os.environ.get("PB_WLH", "1.5")), name="L_open"), lane="L", after="L_keep")]
    return st, wrapped
