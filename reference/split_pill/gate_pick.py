"""Gate: can the body's side tip pinch (flatpick) lift a larger tablet off the table? Pick-only dev plan.
Env knobs: SP_TN (target N per tip), SP_CLR (tip clearance m), SP_LEAN (deg), SP_PRE (pre N), SP_ALONG (m)."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import flatpick as FK  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
if os.environ.get("SP_TIP1", "1") == "1":
    from tip1 import TipShape1  # noqa: E402
    FK.TipShape = TipShape1
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

E = lambda k, d: float(os.environ.get(k, d))


class Mon(Skill):
    def __init__(self, T=30.0):
        self.T, self.t0, self.last = T, None, -1.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        if ctx.t - self.last >= 0.25:
            self.last = ctx.t
            o = ctx.scene.obj("pill")
            F = SQ.pad_forces(ctx, "R", "pill", ("thumb", "index", "middle"))
            tf = FK.table_force(ctx, "R")
            tips = ""
            bb = ctx.blackboard.get("flatpick_R_pill")
            if bb is not None:
                sh, k = bb["shape"], ctx.kin
                k.sync(ctx.obs["mj_qpos"]); k._fk()
                P, R = np.asarray(o.pos, float), np.asarray(o.R, float)
                for dg, (g, bid, r, hl) in sh._g.items():
                    p = np.asarray(k.d.geom_xpos[g], float); zz = np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2]
                    ax = zz if float((p - np.asarray(k.d.xpos[bid], float)) @ zz) > 0 else -zz
                    tips += f" {dg[:2]}{np.round(1e3 * (R.T @ (p + hl * ax - P)), 1).tolist()}r{1e3 * r:.1f}"
            print(f"MON{tips} t {ctx.t:.2f} pill z {1e3 * float(o.pos[2]):.1f} xy {np.round(1e3 * np.asarray(o.pos[:2]), 1).tolist()} "
                  f"pads {[round(v, 2) for v in F.values()]} table {tf:.2f}", flush=True)
        return Status.RUNNING if ctx.t - self.t0 < self.T else Status.DONE


class Policy(PlanPolicy):
    def build(self, info, ctx):
        c = ctx.info["constants"]["objects"]["pill"]          # the tablet's box from its scene constants (flatpick reads "aabb")
        r, H = 0.5 * float(c["diameter"]), float(c["height"])
        c.setdefault("aabb", [[-r, -r, 0.0], [r, r, H]])
        steps, key = FK.side_pinch_steps("R", "pill", target_N=E("SP_TN", 1.5), lift=0.05, hold_s=1.0, carry=(-0.05, 0.0, 0.0),
                                         clear=E("SP_CLR", 0.0015), lean_deg=E("SP_LEAN", 20.0), pre_N=E("SP_PRE", 0.3),
                                         along=E("SP_ALONG", 0.0), via_back=0.16, T_reach=2.5)
        corr = [Step(f"corr{i}", FH.JointPath("R", tip_correct, T=0.5, name=f"corr{i}"), lane="R", after=("flatpick_R_pill_reach" if i == 0 else f"corr{i - 1}"))
                for i in range(int(E("SP_NCORR", 2)))]
        if corr:
            steps[1].after = corr[-1].name
        return Plan(Step("mon", Mon(T=14.0), lane="mon"), steps[0], *corr, *steps[1:])


def tip_mid(ctx):
    """Measured midpoint of the thumb / index tip-sphere centres (world), kin synced to obs."""
    sh, k = ctx.blackboard["flatpick_R_pill"]["shape"], ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    pts = {}
    for dg in ("thumb", "index"):
        g, bid, r, hl = sh._g[dg]
        p = np.asarray(k.d.geom_xpos[g], float); zz = np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2]
        ax = zz if float((p - np.asarray(k.d.xpos[bid], float)) @ zz) > 0 else -zz
        pts[dg] = p + hl * ax
    return 0.5 * (pts["thumb"] + pts["index"]), pts


def tip_correct(ctx):
    try:
        return _tip_correct(ctx)
    except Exception:
        import traceback; traceback.print_exc(); raise


def _tip_correct(ctx):
    """One corrective knot: shift the commanded wrist by the measured horizontal error of the tip midpoint vs the
    tablet centre (the pinch line through the centre) and the tips' height error vs `clear` over the table."""
    mid, pts = tip_mid(ctx)
    o = ctx.scene.obj("pill")
    zt = float(ctx.info["constants"]["table"]["z_top"])
    sh = ctx.blackboard["flatpick_R_pill"]["shape"]
    tgt_low = zt + E("SP_CLR", 0.0015)
    low = min(float(pts["thumb"][2]) - sh.r["thumb"], float(pts["index"][2]) - sh.r["index"])
    err = np.array([float(o.pos[0]) - mid[0], float(o.pos[1]) - mid[1], tgt_low - low])
    err = np.clip(err, -0.012, 0.012)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist("R")
    k.sync(ctx.obs["mj_qpos"])
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.0)
    hq = commanded(ctx, FH.hand_names(ctx.info, "R"))
    ch = FH.chain(ctx, "R", [Pose(W.p + err, W.R)], [hq], ko)
    print(f"CORR t {ctx.t:.2f} err_mm {np.round(1e3 * err, 1).tolist()} ik_mm {1e3 * float(ch[0][1].pos_err_m):.1f}", flush=True)
    return [ch[0][0]]
