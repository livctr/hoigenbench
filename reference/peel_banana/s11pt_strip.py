"""BIMANUAL counter-rotation strip peel. The earlier stem pinch (s11gj_strip pre / close / open) with a new swing:
the R hand turns the held banana about strip k's LOWER hinge axis (through the hinge) by -PT_BETA x the strip's arc
while the L carries the pinch through the rest, so the strip opens by the full arc relative to the banana and the L's
world arc is (1 - PT_BETA) of it. Both knot lists are planned together at the swing start (banana pose + hinge
angles measured); the R lane runs its share as R_ctr (R_keep2 ends on blackboard pb_ctr)."""
import math, os, sys
from types import SimpleNamespace
import numpy as np
import s11gj_strip as SG
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded
from hoigenbench.sim.objects import a10_banana as AB
from _lib import finehand as FH

_C = {}


class _BCtx:
    """ctx stand-in whose banana sits at a planned pose (SG.goal reads only scene.obj('banana').pos / .R)."""
    def __init__(self, P, R):
        self.scene = self; self._o = SimpleNamespace(pos=P, R=R)

    def obj(self, name):
        return self._o


def hinge(k, PB, Rb):
    G = SG.G
    er = AB._er(AB.FLAPS[k]); hL = np.array([G["x_c"], 0, 0]) + G["r_v"] * er + np.array([0, 0, G["z_ax"]])
    ax = np.cross([1.0, 0, 0], er)
    return PB + Rb @ hL, Rb @ ax


def plan(ctx, k, spin, th_end, n, beta_frac):
    o = ctx.scene.obj("banana"); PB, Rb = np.asarray(o.pos, float), np.asarray(o.R, float)
    thL0, thU = SG.ang(ctx, k, "L"), SG.ang(ctx, k, "U")
    hw, aw = hinge(k, PB, Rb)
    kin = ctx.kin
    kin.sync(ctx.obs["mj_qpos"]); kin._fk(); Wa = kin.wrist("R")
    kin.set_commanded(ctx.cmd.targets); kin._fk(); Wc = kin.wrist("R"); kin.sync(ctx.obs["mj_qpos"])
    Wap, WaR = np.asarray(Wa.p, float), np.asarray(Wa.R, float)
    hw = hw + float(os.environ.get("PT_PIV", "0")) * (Wap - hw)   # pivot: 0 = the hinge, 1 = the R wrist (same turn, less R travel)
    beta = beta_frac * (math.radians(th_end) - thL0)
    ue = os.environ.get("PB_UEND", "")
    thU1 = math.radians(float(ue)) if ue != "" else thU
    n1 = int(os.environ.get("PB_N1", "3")) if ue != "" else 0
    gl, rots = [], []
    for i in range(n1):
        gl.append(SG.goal(ctx, k, thL0, thU + (thU1 - thU) * (i + 1) / n1, spin)); rots.append(np.eye(3))
    for i in range(n):
        u = (i + 1) / n
        Rr = FH.rot_about(aw, -beta * u)
        bc = _BCtx(hw + Rr @ (PB - hw), Rr @ Rb)
        gl.append(SG.goal(bc, k, thL0 + (math.radians(th_end) - thL0) * u, thU1, spin)); rots.append(Rr)
    _, hq = SG._tpl()
    QL, EL = SG._solve(ctx, gl, hq)
    # R: the held banana turned about the hinge, applied to the ACTUAL wrist with the present command-minus-actual sag kept
    sag, Rcor = np.asarray(Wc.p, float) - Wap, np.asarray(Wc.R, float) @ WaR.T
    hqR = commanded(ctx, FH.hand_names(ctx.info, "R"))
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0, other_arm=False)
    q0 = commanded(ctx, FH.arm_names(ctx.info, "R") + FH.hand_names(ctx.info, "R"))
    poses = [Pose(hw + Rr @ (Wap - hw) + sag, Rcor @ Rr @ WaR) for Rr in rots[n1:]]
    ch = FH.chain(ctx, "R", poses, [hqR] * n, ko)
    QR = [dict(q0)] * n1 + [x[0] for x in ch]
    ER = [round(1e3 * float(getattr(x[1], "pos_err_true_m", x[1].pos_err_m)), 1) for x in ch]
    sup = [round(math.degrees(q.get("R_forearm_rot", q.get("R_pronation", float("nan")))), 1) for q in QR]
    print(f"S11PT strip {k} thL0 {math.degrees(thL0):.1f} beta {math.degrees(beta):.1f} L errs {EL} R errs {ER}", flush=True)
    print("S11PT R arm last", {a: round(math.degrees(v), 1) for a, v in QR[-1].items() if a in FH.arm_names(ctx.info, "R")}, flush=True)
    ctx.mark(skill="s11pt", event=f"strip_{k}_biswing", errs_L=EL, errs_R=ER, beta_deg=round(math.degrees(beta), 1))
    _C[k] = QR
    ctx.blackboard["pb_ctr"] = True
    return QL


def steps(k, after, eR, spin=45.0, th_end=105.0, n=6, T_swing=3.0, beta_frac=None):
    bf = float(os.environ.get("PT_BETA", "0.5")) if beta_frac is None else beta_frac
    st = SG.steps(k, after, spin=spin, th_end=th_end, n=n, T_swing=T_swing)
    st[2].skill.knots_fn = lambda ctx: plan(ctx, k, spin, th_end, n, bf)
    keep = lambda c: [commanded(c, FH.arm_names(c.info, "R") + FH.hand_names(c.info, "R"))]   # noqa: E731
    st += [Step(f"R_{k}ctr", FH.JointPath("R", lambda c: _C[k], T_swing, efforts=eR, hold_s=0.3, name=f"R_{k}ctr"), lane="R", after="R_keep2"),
           Step(f"R_{k}keep", FH.JointPath("R", keep, T=0.1, efforts=eR, hold_s=50.0, name=f"R_{k}keep", timeout_s=70.0), lane="R", after=f"R_{k}ctr")]
    return st
