"""set_place_setting reference (2026-11-22). set_place_setting chain (2026-11-22): knife -> (napkin) -> fork -> (plate: the plate stage). Official start.
STATE: knife stage WORKS (deterministic): picked by the handle, turned ~79 deg, laid flat on the placemat
at (0.203, 0.171), released, home; knife C1/C2/C3/C4 full, audit OK, rhythm on. Fork stage built but its pinch misses
(pads close above the 3 mm handle). Napkin and plate chaining NOT built.
Knobs (env): STAGES (comma list: knife,fork), K_<key> / F_<key> override KNIFE / FORK below."""
import os, sys, math, json, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib import pickplace as PP
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import Home
E = os.environ.get
J = lambda n, d: json.loads(E(n, d))
MAT_Z = 0.743                      # placemat top (table 0.74 + 3 mm mat)


def handle_grasp(obj, x_loc, z_loc, w, fingers=2, tilt=0.0):
    """Pinch from above across the handle's width (object y): pads on the two side faces at the handle's mid-height."""
    def g(ctx):
        o = ctx.scene.obj(obj)
        R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
        from hoigenbench.skills.motion import _exp
        a = _exp(math.radians(tilt) * R[:, 1]) @ np.array([0.0, 0.0, -1.0])   # approach leaned about the pinch axis
        return {"c": p + R @ np.array([x_loc, 0.0, z_loc]), "u": R[:, 1].copy(), "a": a,
                "w": w, "fingers": fingers}
    return g


class CarryTrunkPP(PP.PinchPickPlace):
    """PinchPickPlace with the trunk only in the carry knots: wrist poses within NEAR m of the object's start pose are
    solved arm-only (the trunk held at its commanded value; the seek / reach stay as in the arm-only runs), the turned
    hover / set-down / retreat poses with the trunk (the 75-95 deg turn of the right hand is out of the arm's reach)."""
    NEAR = 0.15

    def _ik(self, ctx, pose, hand_q, restart):
        p0 = np.asarray(ctx.scene.obj(self.obj).pos, float)
        near = float(np.linalg.norm(np.asarray(pose.p, float) - p0)) < self.NEAR
        if not near:
            return super()._ik(ctx, pose, hand_q, restart)
        kin = ctx.kin
        names = [n for n in kin.actuator_names if (n.startswith(self.side + "_") and not PP._is_hand(n))
                 or n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        held = kin.get(names)
        self.trunk = False
        try:
            sol, q = super()._ik(ctx, pose, hand_q, restart)
        finally:
            self.trunk = True
        return sol, {**held, **q}


def goal_pose(xy, yaw_deg, z=MAT_Z):
    return lambda ctx: Pose(np.array([xy[0], xy[1], z]), PP.rz(yaw_deg))


# knife: thumb-index tip pinch across the handle at the knife's CoM (x -0.035: no pitch moment in the carry),
# pads 2 mm above the handle's bottom, approach leaned 30 deg about the pinch axis, aperture +5 cm, seek without the
# final 3-D correction (it pushed the knife), apex 14 cm (clears the napkin); yaw 95 commanded -> ~79 placed (in-hand
# slip ~16 deg; the arm-only turn saturates), lands ~(0.20, 0.17) on the mat.
KNIFE = dict(GX=-0.035, ZL=0.002, W=0.015, NF=2, TILT=-30, XY="[0.215, 0.215]", YAW=95, TIP=1, GL=8, PRE=0.06, OM=0.05,
             APEX=0.14, TR=2.0, TC=2.2, SEEK='{"tol": 0.05}', TRUNK=0, TH=1.8)
FORK = dict(KNIFE, GX=-0.03, ZL=0.006, W=0.013, XY="[-0.17, 0.19]", YAW=95)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        stages = E("STAGES", "knife").split(",")
        st, prev = [], None
        for pre, obj, d in (("K", "knife", KNIFE), ("F", "fork", FORK)):
            if obj not in stages:
                continue
            g = lambda n, pre=pre, d=d: E(f"{pre}_{n}", str(d[n]))
            cls = CarryTrunkPP if g("TRUNK") == "2" else PP.PinchPickPlace
            k = cls("R", obj, handle_grasp(obj, float(g("GX")), float(g("ZL")), float(g("W")), int(g("NF")), float(g("TILT"))),
                    goal_pose(json.loads(g("XY")), float(g("YAW"))), tip=g("TIP") == "1", flip=False,
                    keep_out_kw={"containers": "free", "exclude": ("plate", "placemat", "napkin"), "table": False},
                    grip_load=float(g("GL")), pre=float(g("PRE")), open_margin=float(g("OM")), apex=float(g("APEX")),
                    T_reach=float(g("TR")), T_carry=float(g("TC")), seek=json.loads(g("SEEK")), trunk=g("TRUNK") in ("1", "2"))
            st += [Step(f"{pre}_pp", k, lane="R", after=prev),
                   Step(f"{pre}_home", Home("R", T=float(g("TH"))), lane="R", after=f"{pre}_pp")]
            prev = f"{pre}_home"
        return Plan(*st)


from _lib import finehand as FH  # noqa: E402
FH.dump_log_hook(Policy)
