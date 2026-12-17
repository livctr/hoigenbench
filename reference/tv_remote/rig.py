"""Rig (tv_remote, stage only): turn the remote flat on the table BEFORE any pick, CW seen from above, about its
FRONT end: the right index tip, hooked over the far face near the BACK (right) end, pulls that end toward the body and
then to the left on an arc about the front end (closed loop: every waypoint is re-aimed from the measured remote pose).
Goal: remote yaw 180 -> ~65 deg (front forward-right), centre near (0.0, 0.09), where a plan-time probe found the front-ULNAR side
pinch reachable and that hold aimable at the TV. Then (RG_PICK=1) flatpick plan_side on the turned remote (plan time).
Env: RG_END (deg, default 65), RG_D (deg per waypoint, 12), RG_T (s per waypoint, 0.35), RG_PITCH (finger deg below
horizontal, 75), RG_HOFF (heading offset deg, 0), RG_PUSH (mm the tip centre is commanded inside the face, 3)."""
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import palmpress as PM  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

E = os.environ.get
S, OBJ = "R", "remote"
END = float(E("RG_END", "65"))
SW = float(E("RG_SW", "96"))        # phase 1 (hooked pull about the front end) stops here; phase 2 pushes the front end

DEG = float(E("RG_D", "6"))
TW = float(E("RG_T", "0.3"))
PITCH = math.radians(float(E("RG_PITCH", "75")))
HOFF = float(E("RG_HOFF", "0"))
PUSH = 1e-3 * float(E("RG_PUSH", "3"))
POINT = {**{f"R_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
         "R_index_mcp_flex": 0.7, "R_index_curl": 0.08, "R_index_mcp_abd": 0.0,
         "R_thumb_cmc_flex": 0.5, "R_thumb_cmc_abd": 0.2, "R_thumb_cmc_opp": 0.9, "R_thumb_mcp_flex": 0.5, "R_thumb_ip_flex": 0.5}


def Rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def yaw(c):
    R = np.asarray(c.scene.obj(OBJ).R, float)
    return math.degrees(math.atan2(R[1, 0], R[0, 0])) % 360.0


class TS(TipServo):
    def _go(self, ctx, pose, T):
        e = super()._go(ctx, pose, T)
        print(f"RG   ik_mm {1e3 * e:.1f} rot {getattr(self, 'rot_deg', 0):.0f}", flush=True)
        return e

    def start(self, ctx):
        try:
            return super().start(ctx)
        except Exception:
            import traceback; traceback.print_exc(); sys.stdout.flush(); raise

    def step(self, ctx):
        try:
            if getattr(self, "_li", None) != (self.i, self.nfix):
                self._li = (self.i, self.nfix)
                m = self._meas(ctx)
                print(f"RG wp {self.i} fix {self.nfix} t {ctx.t:.2f} tgt {np.round(self.tgt, 3).tolist()} meas {np.round(m, 3).tolist()} "
                      f"err_mm {1e3 * np.linalg.norm(m - self.tgt):.1f} yaw {yaw(ctx):.1f}", flush=True)
            return super().step(ctx)
        except Exception:
            import traceback; traceback.print_exc(); sys.stdout.flush(); raise


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return Plan(*pivot_steps(info, ctx, pick=bool(E("RG_PICK"))))


def pivot_steps(info, ctx, pick=False):
    if True:
        C = info["constants"]
        bb = np.asarray(C["objects"][OBJ]["aabb"], float)
        L, W = float(bb[1][0] - bb[0][0]), float(bb[1][1] - bb[0][1])
        zt = float(C["table"]["z_top"])
        st = {}

        def geo(c):
            hq = dict(POINT)
            _, n_loc, _ = PM.heel_local(c, S, hq)
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
            Wr = k.wrist(S); WR, Wp = np.asarray(Wr.R, float), np.asarray(Wr.p, float)
            ft = np.asarray(k.fingertips(S)[1], float)
            tip = WR.T @ (ft - Wp)
            f_loc = FH.unit(WR.T @ (ft - np.asarray(k.body_pose("RightHandIndex3").p, float)))
            k.sync(c.obs["mj_qpos"])
            st.update(hq=hq, n_loc=n_loc, f_loc=f_loc, pt=tip - 0.006 * f_loc, ko=FH.keep_outs(c, S, finger_table_m=0.0))

        def Rw(head_deg):
            h = Rz(head_deg - 90.0 + HOFF)
            f = h @ np.array([0, math.cos(PITCH), -math.sin(PITCH)])
            n = h @ np.array([0, -math.sin(PITCH), -math.cos(PITCH)])
            return FH.frame(st["f_loc"], f, st["n_loc"], n)

        def contact(c, d_rot):
            """Tip-centre target: the far-face point near the back end (measured), turned d_rot (CW) about the front end."""
            o = c.scene.obj(OBJ)
            P, R = np.asarray(o.pos, float), np.asarray(o.R, float)
            Fp = P + R @ np.array([L / 2, 0, 0])
            cl = np.array([-L / 2 + 0.022, -W / 2 - 0.0055 + PUSH, 0.011])
            cw = P + R @ cl
            return Fp + Rz(-d_rot) @ (cw - Fp)

        def wps(c):
            try:
                return _wps(c)
            except Exception:
                import traceback; traceback.print_exc(); sys.stdout.flush(); raise

        def _wps(c):
            geo(c)
            p0 = contact(c, 0.0)
            w = [{"p": np.array([0.25, -0.14, zt + 0.15]), "R": Rw(90), "T": 1.0},
                 {"p": p0 + np.array([0, 0.012, 0.07]), "R": Rw(90), "T": 0.8, "servo": 1},
                 {"p": p0 + np.array([0, 0.008, 0.0]), "R": Rw(90), "T": 0.5, "servo": 1}]
            n = int(math.ceil((180.0 - END) / DEG)) + 4
            for i in range(1, n + 1):
                ps = max(END, 180.0 - i * DEG)          # planned yaw: heading = the face's outward normal (pad faces the motion)
                w.append({"p": (lambda cc: contact(cc, DEG)), "R": Rw(90 if E("RG_FIXR", "1") != "0" else ps - 90.0), "T": TW, "restart": False})
            return w

        cnt = [0]

        def done(c):
            cnt[0] += 1
            y = yaw(c)
            if cnt[0] % int(E('RG_EVERY', '1000')) == 0:
                o = c.scene.obj(OBJ)
                print(f"RG t {c.t:.2f} yaw {y:.1f} pos {np.round(np.asarray(o.pos, float)[:3], 3).tolist()}", flush=True)
            return y <= SW

        def contact2(c, d_rot):
            """Phase 2 tip-centre target: the LEFT-face (local +y) point near the FRONT end, turned d_rot CW about the back end."""
            o = c.scene.obj(OBJ)
            P, R = np.asarray(o.pos, float), np.asarray(o.R, float)
            Bp = P + R @ np.array([-L / 2, 0, 0])
            cw = P + R @ np.array([L / 2 - 0.022, W / 2 + 0.0055 - PUSH, 0.011])
            return Bp + Rz(-d_rot) @ (cw - Bp)

        def wps2(c):
            p0 = contact2(c, 0.0)
            o = c.scene.obj(OBJ)
            nrm = np.asarray(o.R, float)[:, 1]
            w = [{"p": (lambda cc: TSL[0]._meas(cc) + np.array([0, 0, 0.06])), "R": Rw(90), "T": 0.5, "restart": False},
                 {"p": p0 + 0.010 * nrm + np.array([0, 0, 0.06]), "R": Rw(90), "T": 0.6, "restart": False},
                 {"p": p0 + 0.010 * nrm, "R": Rw(90), "T": 0.5, "servo": 1, "restart": False}]
            for i in range(int(math.ceil((SW - END) / DEG)) + 4):
                w.append({"p": (lambda cc: contact2(cc, DEG)), "R": Rw(90), "T": TW, "restart": False})
            return w

        TSL = []

        def done2(c):
            return yaw(c) <= END

        t1 = TS(S, wps, lambda c: st["pt"], lambda c: st["hq"], ko=lambda c: st["ko"], until=done, effort=1.0, name="pivot", timeout_s=25.0)
        TSL.append(t1)
        steps = [Step("pivot", t1, lane=S),
                 Step("pivot2", TS(S, wps2, lambda c: st["pt"], lambda c: st["hq"], ko=lambda c: st["ko"], until=done2, effort=1.0,
                                   name="pivot2", timeout_s=25.0), lane=S, after="pivot")]
        if pick:
            def pick(c):
                b = FK.plan_side(c, S, OBJ)
                print(f"RG PICK pos {np.round(np.asarray(c.scene.obj(OBJ).pos, float), 3).tolist()} yaw {yaw(c):.1f} best err {b['err_mm']:.1f} u {np.round(b['u'], 2).tolist()} pitch {b['pitch']}", flush=True)
                return {}
            steps.append(Step("pick", FH.JointPath(S, lambda c: [pick(c) or dict(c.cmd.targets)], T=0.2, name="pick"), lane=S, after="pivot"))
        return steps
