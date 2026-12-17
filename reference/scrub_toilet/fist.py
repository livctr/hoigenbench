"""Tool-fist hold of the brush handle (_lib/toolfist; plan-time candidate gamma 50, pc (0.080, 0.010), thumb
toward the head). `Fist` has the interface the take / carry / servo code used from _lib/cylwrap (wrist_pose, q, standoff);
the grasp itself is HandTo(q_sq) + toolfist.SeatSqueeze, then `Hold` keeps the squeezed command. Knobs: BR_F*."""
from __future__ import annotations

import math
import os

import numpy as np

from _lib import cylwrap as CW
from _lib import finehand as FH
from _lib import toolfist as TF
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded, write

E = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
_F: dict = {}


class Fist:
    def __init__(self, ctx):
        self.H = E("BR_H", 0.44)
        tf = self.tf = TF.ToolFist(ctx, "R", "brush", "brush_handle", tip=(0, 0, -1), palm=(1, 0, 0), extra=("brush_disk",),
                                   gamma=E("BR_FG", 50), pc=(E("BR_FPC", 0.080), E("BR_FPCU", 0.010)), station=0.0)
        tf.station = float(tf.hc[2] - self.H)
        X = self.X = tf.X()
        qf, rep = tf.close(X)
        rth = tf.thumb_to(qf, X, phi=E("BR_PHI", 150), s_rng=(-0.02, 0.06))
        self.qf = qf
        self.along = FH.unit(E("BR_FAF", 1.0) * tf.F + E("BR_FAP", 1.0) * tf.P)       # handle's offset from its seat during the approach (wrist frame)
        self.standoff = E("BR_FSO", 0.06)
        offs = tuple(np.arange(0.0, self.standoff + 0.011, 0.01))
        q_pre = tf.pre_shape(X, qf, offs=offs, along=self.along, tol=E("BR_FTOL", 0.004))
        k = E("BR_FPK", 1.0)
        for f in TF.FINGERS4:
            for j in (f"R_{f}_mcp_flex", f"R_{f}_curl"):
                q_pre[j] *= k
        th = [g for g in tf.geoms if "Thumb" in g]
        dm = []
        for d in offs:
            tf.place(q_pre, (X[0], X[1] + d * self.along)); dm.append(round(1e3 * tf.dist(th, "tool"), 1))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        self.q_pre, self.q_sq = q_pre, tf.squeeze(qf, E("BR_FSM", 8), E("BR_FSC", 0.15), E("BR_FST", 6))
        self.dirs = tf.past_dirs(qf, X)
        print("FIST rep", rep, "thumb", str(rth)[:160], "thumb clear mm on approach", dm,
              "pre", {n: round(math.degrees(v)) for n, v in q_pre.items() if abs(v) > 0.02}, flush=True)

    def wrist_pose(self, p_centre, R_obj, back=0.0) -> Pose:
        R_obj = np.asarray(R_obj, float)
        G = TF.ToolFist.wrist_for(self.X, np.asarray(p_centre, float) - R_obj[:, 2] * self.H, R_obj)
        return Pose(np.asarray(G.p) - back * (np.asarray(G.R) @ self.along), G.R)

    def q(self, s):
        return dict(self.q_sq if s > 0.5 else self.q_pre)


def get(ctx):
    if "f" not in _F:
        _F["f"] = Fist(ctx)
    return _F["f"]


def _bb(ctx, q):
    ctx.blackboard.setdefault("cylwrap", {})["brush"] = {"q": dict(q), "ref": CW.in_hand(ctx, "R", "brush")}


class Squeeze(TF.SeatSqueeze):
    """SeatSqueeze with the dirs taken from the fist at start (the fist is built lazily, at plan time of the take)."""

    def start(self, ctx):
        self.dirs = {k: dict(v) for k, v in get(ctx).dirs.items()}
        self.q0 = dict(get(ctx).q_sq)
        super().start(ctx)


def squeeze():
    def done(sk, c):
        _bb(c, sk.q)
        print("FSQ ok", sk.ok, "F", {k_: round(v) for k_, v in sk.F.items()}, "past", {k_: round(v, 2) for k_, v in sk.past.items()}, flush=True)
    return Squeeze("R", "brush", {}, {}, target_N=E("BR_FN", 75), link_cap_N=E("BR_FCAP", 45), thumb_cap_N=E("BR_FTC", 30),
                   on_done=done, name="br_sq")


class Hold(Skill):
    """Keeps the squeezed hand command (efforts 1.0) until `br_release`. On a dev resume (no blackboard) it adopts the
    present command."""

    def __init__(self, name="br_hold"):
        self.name, self.claims = name, ("R_hand",)

    def start(self, ctx):
        g = ctx.blackboard.get("cylwrap", {}).get("brush")
        if g is None:
            _bb(ctx, commanded(ctx, list(get(ctx).q_sq)))
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        write(ctx, ctx.blackboard["cylwrap"]["brush"]["q"])
        for d in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"R_{d}", 1.0)
        return Status.DONE if ctx.blackboard.get("br_release", False) else Status.RUNNING


def take_probe(ctx):
    """Dev (BR_FTPROBE=1; plan time only): whole-body planner error of the fist's TAKE pose over the yaw about the handle,
    per (gamma, H): the wrist at the seat pose with its full orientation."""
    import time
    import arcreach as AR
    import brush as BR
    import scrub as SC
    from _lib import pour as PL
    p, R = PL.obj_frame(ctx, "brush")
    for gam in [float(v) for v in os.environ.get("BR_FGAMS", "50").split(",")]:
        for H in [float(v) for v in os.environ.get("BR_FHS", "0.44").split(",")]:
          for pc in [float(v) for v in os.environ.get("BR_FPCS", "0.080").split(",")]:
            os.environ["BR_FG"], os.environ["BR_H"], os.environ["BR_FPC"] = str(gam), str(H), str(pc)
            _F.pop("f", None)
            try:
                w = get(ctx)
            except Exception as ex:                                  # noqa: BLE001
                print("FTP gam", gam, "pc", pc, "FAILED", repr(ex)[:200], flush=True)
                continue
            print("FTP gam", gam, "H", H, "handle half", round(w.tf.half, 3), "hc", np.round(w.tf.hc, 3).tolist(), flush=True)
            pr = SC.PrepReach("R", [], point=("RightHand", [0.0, 0.0, 0.0]), scene_geoms=["brush_handle", "brush_disk", "brush_holder_base"], com_bias=0.0)
            pl = AR.RR.RimReachPlanner(ctx, **pr.pkw)
            pr._prep(pl)
            ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
            pr.ref = float(ref[0]) if ref is not None else pl.com_ap()
            x0 = pr._x0(pl); p0 = pl.palm().copy()
            for az in [float(v) for v in os.environ.get("BR_FAZS", ",".join(str(a) for a in range(0, 360, 30))).split(",")]:
                W = w.wrist_pose(p + R[:, 2] * H, R @ BR.rz(math.radians(az)))
                x, t0 = x0, time.time()
                for k in range(1, 5):
                    r = pr._solve(pl, (1 - k / 4) * p0 + (k / 4) * np.asarray(W.p), BR.ornt_of(W.R), x)
                    x = r["x"]
                print("  FTP az", az, "err mm", round(1e3 * r["err_m"]["R"], 1), "orient", r["orient_err_deg"], "pitch", round(math.degrees(x[2])),
                      "spine", round(math.degrees(sum(x[6:9]))), "knee", round(math.degrees(x[4])), "clear", round(1e3 * r["clear_min_m"]),
                      "self", round(1e3 * r["self_clear_m"]), "wrist", np.round(W.p, 2).tolist(), "fore", np.round(W.R[:, 0], 2).tolist(), "s", round(time.time() - t0, 1), flush=True)
