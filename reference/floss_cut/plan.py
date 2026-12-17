"""floss_cut plan (2026-11-27 .. 11-30; an 11-30 version scored 42.11 officially, E1 E2 E3, audit OK; 11-29: real-FK tip feedback, pitch 55, retreat along the tab normal, tail pinch at the measured tips). Stage A: the L index tip presses the near block down (steadies the dispenser), the
R index tip drags the cap open by the tab's near top edge (an earlier plan's held drag: push +y, follow the edge's arc).
Knobs: env FC_* (dev only); FC_STAGE=A ends after the flip."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import finehand as FH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402
from hoigenbench.skills import motion as M_  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

import importlib.util  # noqa: E402
from _lib import edgepinch as EP  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
_sp = importlib.util.spec_from_file_location("js_plan", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "juice_straw", "plan.py"))
JS = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(JS)       # reuse: ends / tip_geo / Grip (tip pinch addressed by fingertip distance) / tips_mid

ENV = os.environ.get
F = lambda k, d: float(ENV(k, d))  # noqa: E731
X, Y, Z = np.eye(3)
HINGE = np.array([0.0, 0.025, 0.015])     # item frame (task.yaml hinge pos)
EDGE = np.array([0.0, 0.0054, 0.019])     # the tab's near TOP edge, closed (task.yaml lid_tab box)
BLOCK_TOP = 0.015
RES = [False]                             # dev resume from a snapshot (info["start"])


def POINT(s, two=False):
    q = {f"{s}_index_mcp_flex": 0.15, f"{s}_index_curl": 0.25, f"{s}_index_mcp_abd": 0.0,
         f"{s}_middle_mcp_flex": 1.3, f"{s}_middle_curl": 1.9, f"{s}_ring_mcp_flex": 1.3, f"{s}_ring_curl": 1.9,
         f"{s}_little_mcp_flex": 1.3, f"{s}_little_curl": 1.9, f"{s}_thumb_cmc_flex": 0.5,
         f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.5, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.4}
    return q


def disp(c):
    o = c.scene.obj("dispenser")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def lid_deg(c):
    return math.degrees(float(c.obs["extra"].get("dispenser_q", 0.0)))


def cvec(ctx, side, obj):
    """Summed contact force VECTOR-less detail: list of (link, N) of this hand on obj."""
    S = FH.SIDE_NAME[side] + "Hand"
    out = []
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if a.startswith(S) and b == obj:
                out.append((a[len(S):], round(float(c["force"]), 2), [round(float(v), 2) for v in c.get("normal", [])] if "normal" in c else None))
    return out


class Mon(Skill):
    name = "mon"

    def __init__(self):
        self.claims = ()
        self.n = 0

    def start(self, ctx):
        if self.n == 0:
            print("CONTACT KEYS", list(ctx.obs["contacts"][0].keys()) if ctx.obs["contacts"] else None, flush=True)

    def step(self, ctx):
        self.n += 1
        if self.n % 30 == 0:
            print("T", round(ctx.t, 2), "lid", round(lid_deg(ctx), 1), flush=True)
        if self.n % 6 == 0:
            P, R = disp(ctx)
            f = {f"{s}{o[:3] if o != 'dispenser_part' else 'lid'}": cvec(ctx, s, o) for s in ("R", "L")
                 for o in ("dispenser", "dispenser_part", "floss")}
            f = {k: v for k, v in f.items() if v}
            ex = ctx.obs["extra"]
            if float(ex.get("floss_cut_sep", 0)) > 0 and ctx.blackboard.get("cut_t") is None:
                ctx.blackboard["cut_t"] = ctx.t
                ctx.mark(skill="mon", event="CUT", paid=round(float(ex.get("floss_paid", 0)), 4))
            ctx.mark(skill="mon", lid=round(lid_deg(ctx), 1), dp=np.round((P - np.array([0.1, 0.2, 0.74])) * 1e3, 1).tolist(),
                     yaw=round(math.degrees(math.atan2(R[1, 0], R[0, 0])), 1), paid=round(float(ex.get("floss_paid", 0)), 3), f=f,
                     cp=round(float(ex.get("floss_cut_p", 0)) * 1e-6, 2), sep=float(ex.get("floss_cut_sep", 0)), ia=ia_deg(ctx))
        return Status.RUNNING


def tip_loc(ctx, side, hq):
    """Index distal capsule END-CAP centre, distal direction, lateral (index -> middle knuckle) in the wrist frame; cap radius."""
    import mujoco
    k = ctx.kin
    SN = FH.SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(hq)
    k._fk()
    k.mj.mj_kinematics(k.m, k.d)
    Wr = k.wrist(side)
    tip = np.asarray(k.fingertips(side)[1], float)
    best = None
    for gi in range(k.m.ngeom):
        if k.m.body(int(k.m.geom_bodyid[gi])).name == f"{SN}HandIndex4" and int(k.m.geom_type[gi]) == mujoco.mjtGeom.mjGEOM_CAPSULE:
            c, Rg, h = k.d.geom_xpos[gi], k.d.geom_xmat[gi].reshape(3, 3), k.m.geom_size[gi][1]
            for sg in (1.0, -1.0):
                e = c + sg * h * Rg[:, 2]
                if best is None or np.linalg.norm(e - tip) < best[0]:
                    best = (np.linalg.norm(e - tip), e.copy(), float(k.m.geom_size[gi][0]))
    fdir = FH.unit(tip - np.asarray(k.body_pose(f"{SN}HandIndex3").p, float))
    lat = np.asarray(k.body_pose(f"{SN}HandMiddle1").p, float) - np.asarray(k.body_pose(f"{SN}HandIndex1").p, float)
    out = (Wr.R.T @ (best[1] - Wr.p), Wr.R.T @ fdir, Wr.R.T @ FH.unit(lat), best[2])
    k.sync(ctx.obs["mj_qpos"])
    return out


def point_R(side, floc, latloc, head_deg, pit_deg):
    """Wrist R: index pointing along heading head_deg (from +y toward +x), pit_deg below horizontal, palm down."""
    h, p = math.radians(head_deg), math.radians(pit_deg)
    hd = np.array([math.sin(h), math.cos(h), 0.0])
    fw = hd * math.cos(p) - Z * math.sin(p)
    lat = np.array([hd[1], -hd[0], 0.0]) * (1.0 if side == "R" else -1.0)   # middle knuckle: right of heading for R, left for L
    return FH.frame(floc, fw, latloc, lat)


class RTip(TipServo):
    """TipServo whose feedback reads the point from the MEASURED fingers (meas(ctx) -> world), not wrist + R @ pt at the
    commanded finger posture (5-8 mm apart at the flip and at the pinch)."""

    def __init__(self, *a, meas=None, **k):
        super().__init__(*a, **k)
        self.meas_fn = meas

    def _meas(self, ctx):
        if self.meas_fn is None or ENV("FC_RTIP", "1") != "1":
            return super()._meas(ctx)
        return np.asarray(self.meas_fn(ctx), float)


class Keep(TipServo):
    """TipServo that holds its last pose after the last waypoint until release(ctx)."""

    def __init__(self, *a, release=None, **k):
        super().__init__(*a, **k)
        self.release, self.fin = release, None

    def step(self, ctx):
        if self.fin is not None:
            FH.write(ctx, self.fin)
            return Status.DONE if (self.release and self.release(ctx)) else Status.RUNNING
        st = super().step(ctx)
        if st == Status.DONE and self.i >= len(self.wps):
            self.fin = dict(self.mv[3])
            ctx.blackboard[self.name + "_done"] = ctx.t
            return Status.RUNNING
        return st


def steady_wps(ctx):
    S = "L"
    hq = POINT(S)
    loc, floc, lat, r = tip_loc(ctx, S, hq)
    ctx.blackboard["L_pt"] = loc
    Rw = point_R(S, floc, lat, F("FC_LHEAD", "70"), F("FC_LPIT", "50"))
    ctx.blackboard["L_ko"] = FH.keep_outs(ctx, S, table=True, finger_table_m=0.0)
    it = np.array([F("FC_LX", "-0.018"), F("FC_LY", "-0.016"), BLOCK_TOP + r - F("FC_LPRESS", "0.005")])
    print("L tip r", round(r, 4), flush=True)
    at = lambda dz: (lambda c: disp(c)[0] + disp(c)[1] @ it + Z * dz)  # noqa: E731
    if RES[0]:
        return [{"p": at(0.0), "R": Rw, "T": 0.4, "servo": 0}]
    return [{"p": np.array([-0.10, -0.13, 0.86]), "R": Rw, "T": 1.1},
            {"p": at(0.035), "R": Rw, "T": 1.0, "servo": 1},
            {"p": at(0.0), "R": Rw, "T": 0.6, "servo": 0}]


def flip_wps(ctx):
    S = "R"
    hq = POINT(S)
    loc, floc, lat, r = tip_loc(ctx, S, hq)
    ctx.blackboard["R_pt"] = loc
    Rw = point_R(S, floc, lat, F("FC_RHEAD", "-30"), F("FC_PIT", "45"))
    ctx.blackboard["R_ko"] = FH.keep_outs(ctx, S, table=True, other_arm=False, finger_table_m=0.0)
    ang = [float(v) for v in ENV("FC_ANG", "20,45,75,105").split(",")]
    h = F("FC_H", "0.0")          # pad centre above the tab's top edge (m)
    press = F("FC_DR", "0.004")     # pad pressed this far into the edge along +y (m)
    xo = F("FC_RX", "-0.001")
    print("R tip r", round(r, 4), flush=True)
    v0 = EDGE - HINGE + np.array([0.0, -math.sqrt(max(r * r - h * h, 0.0)) + press, h])

    def arc_pt(th, back=0.0):
        th = math.radians(th)
        cy, sz = v0[1] - back, v0[2]
        return HINGE + np.array([xo, cy * math.cos(th) - sz * math.sin(th), -cy * math.sin(th) + sz * math.cos(th)])

    w = lambda it: (lambda c: disp(c)[0] + disp(c)[1] @ it)  # noqa: E731
    if ENV("FC_RSCAN", "1") == "1":                 # plan-time: the pointing heading / pitch that reaches the touch point best
        from hoigenbench.skills.kin import Pose
        P_, R_ = disp(ctx)
        tp = P_ + R_ @ arc_pt(0.0, press)
        best = None
        for hd in [float(v) for v in ENV("FC_RHEADS", "-50,-35,-20,-5,10").split(",")]:
            for pt in [float(v) for v in ENV("FC_PITS", "55,50,45,40").split(",")]:
                Rw_ = point_R(S, floc, lat, hd, pt)
                try:
                    e = float(FH.solve(ctx, S, Pose(tp - Rw_ @ loc, Rw_), hq, (FH.keep_outs(ctx, S, table=True, other_arm=False, finger_table_m=0.0) if ENV("FC_RKO0") else ctx.blackboard["R_ko"]), restarts=4, iters=200).summary()["pos_err_final_mm"])
                except Exception:  # noqa: BLE001
                    e = 999.0
                ctx.kin.sync(ctx.obs["mj_qpos"])
                print("FLIP IK head", hd, "pit", pt, "err mm", round(e, 1), flush=True)
                if best is None or e < best[0] - 0.3:
                    best = (e, hd, pt, Rw_)
        Rw = best[3]
        ctx.mark(skill="R_pre", event="ikscan", head=best[1], pit=best[2], err_mm=round(best[0], 1))
    wps = [{"p": np.array([0.16, -0.13, 0.86]), "R": Rw, "T": 1.1},
           {"p": w(arc_pt(0.0, 0.02) + np.array([0, 0, 0.03])), "R": Rw, "T": 1.0, "servo": 1},
           {"p": w(arc_pt(0.0, 0.006) + np.array([0, 0, F("FC_HOV", "0.0")])), "R": Rw, "T": 0.6, "servo": 3, "Tf": 0.25}]
    if RES[0]:
        wps = wps[int(F("FC_RESKIP", "1")):]
    ctx.blackboard["R_arc"] = arc_pt
    ctx.blackboard["R_Rw"] = Rw
    return wps


def tip_real(side):
    """The index distal end-cap centre from FK of the MEASURED qpos (fingers included; tip_meas assumes the commanded
    finger posture, 5 mm off when the pad is pushed back)."""
    import mujoco
    SN = FH.SIDE_NAME[side]
    def fn(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.mj.mj_kinematics(k.m, k.d)
        gis = ctx.blackboard.get("_tipg" + side)
        if gis is None:
            gis = ctx.blackboard["_tipg" + side] = [gi for gi in range(k.m.ngeom) if k.m.body(int(k.m.geom_bodyid[gi])).name == f"{SN}HandIndex4"
                                                    and int(k.m.geom_type[gi]) == mujoco.mjtGeom.mjGEOM_CAPSULE]
        p3 = np.asarray(k.body_pose(f"{SN}HandIndex3").p, float)
        best = None
        for gi in gis:
            c, Rg, h = k.d.geom_xpos[gi], k.d.geom_xmat[gi].reshape(3, 3), k.m.geom_size[gi][1]
            for sg in (1.0, -1.0):
                e = c + sg * h * Rg[:, 2]
                dd = np.linalg.norm(e - p3)
                if best is None or dd > best[0]:
                    best = (dd, e.copy())
        return best[1]
    return fn


def tip_meas(side, key):
    if ENV("FC_REALTIP", "1") == "1":
        return tip_real(side)
    def fn(ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(side)
        return np.asarray(W.p, float) + np.asarray(W.R, float) @ ctx.blackboard[key]
    return fn


class HandCart(EP.CartPath):
    """CartPath that also claims the hand and keeps writing its posture hq (the idle executor relaxes an unclaimed hand)."""

    def __init__(self, side, *a, hq=None, **k):
        super().__init__(side, *a, **k)
        self.hq = hq
        self.claims = self.claims + (f"{side}_hand",)

    def step(self, ctx):
        FH.write(ctx, self.hq(ctx) if callable(self.hq) else self.hq)
        st = super().step(ctx)
        self.nt = getattr(self, "nt", 0) + 1
        if self.nt % 8 == 1:
            d = self._path(M_.minjerk(self.tau))
            ctx.mark(skill=self.name, event="trk", tau=round(self.tau, 3), d=np.round(d * 1e3, 1).tolist(),
                     m=np.round(self._meas(ctx) * 1e3, 1).tolist(), corr=np.round(self.corr * 1e3, 1).tolist())
        return st


def drag_wps(ctx):
    """CartPath targets for the measured index end cap: onto the edge pressed by FC_DR, then along the edge's arc."""
    arc = ctx.blackboard["R_arc"]
    P, R = disp(ctx)
    ang = [float(v) for v in ENV("FC_ANG", "10,25,45,70,100,125").split(",")]
    pre = F("FC_DR", "0.004") + 0.003
    if ctx.blackboard.get("R_pressed") is None:          # first call (R_press): approach at the pad height, then press
        ctx.blackboard["R_pressed"] = True
        return [P + R @ arc(0.0, pre), P + R @ arc(0.0)]
    return [P + R @ arc(th) for th in ang]                # second call (R_flip): follow the edge's arc


R_FL = 0.0006                      # floss radius (task.yaml)
P_DIST = JS.R_TH + JS.R_IX + 2 * R_FL


def tail(ctx):
    V = np.asarray(ctx.obs["extra"]["floss_verts"], float).reshape(-1, 3)
    return V[-1], FH.unit(V[-1] - V[-2])


def pinch_wps(ctx):
    """R tip pinch (thumb near side, index far side, fingers down) brought over the standing tail."""
    S = "R"
    g = ctx.blackboard["gR"] = JS.Grip(ctx, S)
    do = P_DIST + 2 * F("FC_PCL", "0.002")
    hq = ctx.blackboard["R_pq"] = g.qd(do)
    cl, ul, dl, _ = JS.tip_geo(ctx, S, hq)
    if ENV("FC_PCLOSED", "1") == "1":      # place where the tips MEET (b2: they met 8 mm above / 7 mm beside the open midpoint)
        cc = JS.tip_geo(ctx, S, g.qd(P_DIST))[0]
        print("PINCH open mid", np.round(cl * 1e3, 1).tolist(), "closed mid", np.round(cc * 1e3, 1).tolist(), flush=True)
        cl = cc
    ctx.blackboard["R_pt2"] = cl
    ko = ctx.blackboard["R_ko2"] = FH.keep_outs(ctx, S, table=True, other_arm=False, finger_table_m=0.0)
    back = F("FC_PBACK", "0.007")     # pinch centre this far below the free end, along the tail
    ctx.cmd.stiff("R_arm", F("FC_PSTIFF", "1.0"))
    from hoigenbench.skills.kin import Pose
    p_t, u_t = tail(ctx)
    tgt = p_t - u_t * back
    best = None
    import itertools
    cands = list(itertools.product([float(v) for v in ENV("FC_PPSI", "60,45").split(",")],
                                   [float(v) for v in ENV("FC_PLEANS", "-0.3,0.0,0.3").split(",")],
                                   [float(v) for v in ENV("FC_PTY", "-0.5,0.0,0.5").split(",")]))
    for psi, lean, ty in cands:
        su = (psi, ty)
        uu = np.array([math.sin(math.radians(psi)), math.cos(math.radians(psi)), 0.0])
        Rw_ = FH.frame(ul, uu, dl, FH.unit(np.array([-lean, ty, -1.0])))
        try:
            sol = FH.solve(ctx, S, Pose(tgt - Rw_ @ cl, Rw_), hq, ko, restarts=4, iters=200)
            e = float(sol.summary()["pos_err_final_mm"])
        except Exception as ex:  # noqa: BLE001
            e = 999.0
        ctx.kin.sync(ctx.obs["mj_qpos"])
        print("PINCH IK lean", lean, "u", su, "err mm", round(e, 1), flush=True)
        if best is None or e < best[0] - 0.5:
            best = (e, lean, Rw_)
    Rw = best[2]
    ctx.mark(skill="R_topinch", event="ikscan", lean=best[1], err_mm=round(best[0], 1))

    def at(dz):
        def fn(c):
            p, u = tail(c)
            return p - u * back + Z * dz
        return fn
    return [{"p": at(0.05), "R": Rw, "T": F("FC_PT1", "0.9"), "servo": 1},
            {"p": at(0.0), "R": Rw, "T": 0.5, "servo": 2, "Tf": 0.25}]


def back_wps(ctx):
    """Retreat after the flip: off the lid's front face along its normal, then up and toward the body."""
    P, R = disp(ctx)
    m = tip_meas("R", "R_pt")(ctx)
    th = math.radians(lid_deg(ctx))
    n = R @ np.array([0.0, -math.cos(th), math.sin(th)])       # the lid's hinge -> tab direction = the tab end's outward normal
    a = m + n * F("FC_BN", "0.008")                             # (a2: a slide along the front face dragged the lid 128 -> 102 deg)
    return [a, a + Z * F("FC_BZ", "0.03") - R @ Y * F("FC_BY", "0.02")]


def pull_wps(ctx):
    P, R = disp(ctx)
    u = FH.unit(R @ np.array([0.25, 0.0, 0.37]))        # task.yaml feed_dir (the pull line through the exit)
    p0 = JS.tips_mid("R")(ctx)
    L = F("FC_PULL", "0.37")
    return [p0 + u * L]


# ---- L tip pinch of the dispenser across item y (thumb on the near face, index on the near block's far wall over the
# anvil, where the floss runs), lift + roll (+x up) about the pinch axis; R keeps the floss's item angle and sweeps it down
# over the blade (relative angle prescribed in the MEASURED dispenser frame). Knobs FC_* (dev only).
_SF0 = EP.side_forces
PIN_IT = np.array([0.006, 0.0075, 0.0112])      # constants floss.anvil_local.thumb_pin_local


def paid(c):
    return float(c.obs["extra"].get("floss_paid", 0.0))


def ia_deg(c):
    """Item-frame angle (x-z plane) of the R pinch midpoint seen from the pin point."""
    try:
        P, R = disp(c)
        v = R.T @ (JS.tips_mid("R")(c) - (P + R @ PIN_IT))
        return round(math.degrees(math.atan2(v[2], v[0])), 1)
    except Exception:  # noqa: BLE001
        return None


def lpin_geo():
    x = F("FC_LGX", "0.006")
    return (np.array([x + F("FC_LTHX", "0.0"), -0.025 - JS.R_TH + F("FC_LSQ", "0.0"), F("FC_LGZT", "0.012")]),
            np.array([x, 0.007 + JS.R_IX - F("FC_LSQ", "0.0"), F("FC_LGZ", "0.0145")]))


def lgrip_wps(ctx):
    from hoigenbench.skills.kin import Pose
    S = "L"
    g = ctx.blackboard["gL"] = JS.Grip(ctx, S)
    it_t, it_i = lpin_geo()
    dist = float(np.linalg.norm(it_i - it_t))
    ctx.blackboard["L_dist"] = dist
    hq = ctx.blackboard["L_pq"] = g.qd(dist + F("FC_LOPEN", "0.012"))
    cl, ul, dl, _ = JS.tip_geo(ctx, S, g.qd(dist))
    ctx.blackboard["L_pt2"] = cl
    ko = ctx.blackboard["L_ko2"] = FH.keep_outs(ctx, S, table=True, other_arm=False, finger_table_m=0.0)
    P, R = disp(ctx)
    c_it = 0.5 * (it_t + it_i)
    u = R @ FH.unit(it_i - it_t)
    phi = math.radians(F("FC_ROLL", "80"))
    ax = R @ Y
    best = None
    from _lib import leanreach as LR
    tcs = [tuple(float(x) for x in s.split(":")) for s in ENV("FC_LTRUNK", "0:0,8:0,12:0,10:-8,10:8").split(",")]
    for fl, ro in tcs:
        tq = LR.posture(ctx, flex=fl, rot=ro)
        for tx in [float(v) for v in ENV("FC_LTX", "0.0,0.3,0.6").split(",")]:
            ty = F("FC_LTY1", "0.0")
            d = R @ FH.unit(np.array([tx, ty, -1.0]))
            Rw_ = FH.frame(ul, u, dl, d)
            es = []
            for k_, Rt in enumerate((np.eye(3), FH.rot_about(ax, -phi))):
                cw = P + R @ c_it + (LD() if k_ else 0.0)
                Rk = Rt @ Rw_
                try:
                    es.append(float(FH.solve(ctx, S, Pose(cw - Rk @ cl, Rk), hq, ko, seed=tq, restarts=3, iters=150).summary()["pos_err_final_mm"]))
                except Exception:  # noqa: BLE001
                    es.append(999.0)
                ctx.kin.sync(ctx.obs["mj_qpos"])
            e = es[0] + 0.25 * es[1] + 0.3 * (abs(fl) + abs(ro))
            print("LGRIP IK trunk", fl, ro, "tx", tx, "err", [round(v, 1) for v in es], flush=True)
            if best is None or e < best[0] - 0.5:
                best = (e, tx, (fl, ro), Rw_, tq)
    ctx.blackboard["L_tq"] = best[4]
    Rw = best[3]
    ctx.mark(skill="L_grip", event="ikscan", tx=best[1], trunk=best[2], err_mm=round(best[0], 1))
    at = lambda dz: (lambda c: disp(c)[0] + disp(c)[1] @ c_it + Z * dz)  # noqa: E731
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(S)
    up = np.asarray(W.p, float) + np.asarray(W.R, float) @ cl + np.array([0.0, F("FC_LUPY", "-0.02"), F("FC_LUPZ", "0.03")])
    return [{"p": up, "R": Rw, "T": F("FC_LUT", "0.7"), "servo": 0},
            {"p": at(F("FC_LHOV", "0.04")), "R": Rw, "T": F("FC_LGT", "0.8"), "servo": 1},
            {"p": at(0.0), "R": Rw, "T": F("FC_LDT", "0.6"), "servo": 2, "Tf": 0.25}]


def LD():
    return np.array([F("FC_LDX", "-0.06"), F("FC_LDY", "-0.12"), F("FC_LIFT", "0.06")])


def _lforces(ctx, side, obj):
    a = _SF0(ctx, side, "dispenser")
    b = _SF0(ctx, side, "floss")
    return a[0] + b[0], a[1] + b[1], max(a[2], b[2])


class _LPH(EP.PinchHold):
    def start(self, ctx):
        g = ctx.blackboard["gL"]
        self.grip.g = g
        d = ctx.blackboard["L_dist"]
        self.w_open = self.w_release = g.w_of(d + F("FC_LOPEN", "0.012"))
        self.w_min = g.w_of(max(d - 0.012, 0.012))
        super().start(ctx)

    def step(self, ctx):
        EP.side_forces = _lforces
        try:
            return super().step(ctx)
        finally:
            EP.side_forces = _SF0


class LRoll(EP.CartPath):
    """L lifts the pinched dispenser and rolls it +x up by FC_ROLL about the dispenser's y axis through the pinch."""

    def start(self, ctx):
        self.turn = (disp(ctx)[1] @ Y, -math.radians(F("FC_ROLL", "80")), JS.tips_mid("L"))
        super().start(ctx)


class RSweep(EP.CartPath):
    """R pinch midpoint at item angle a(s) = a0 + (a1 - a0) s about the pin point, radius r0 + dr s, item y kept, in the
    MEASURED dispenser frame (so it follows L's roll)."""

    def start(self, ctx):
        P, R = disp(ctx)
        v = R.T @ (JS.tips_mid("R")(ctx) - (P + R @ PIN_IT))
        self.a0, self.r0, self.y0 = math.atan2(v[2], v[0]), math.hypot(v[0], v[2]), v[1]
        self.a1, self.dr = math.radians(F("FC_A1", "-55")), F("FC_RD", "0.004")
        if ENV("FC_R1", "0.40"):                                   # absolute end radius (R idles before the sweep: r0 varies)
            self.dr = F("FC_R1", "0.40") - self.r0
        self._c = ctx
        ctx.mark(skill="R_sweep", event="geo", a0=round(math.degrees(self.a0), 1), r0=round(self.r0, 4), y0=round(self.y0, 4))
        super().start(ctx)

    def _tgt(self, s_):
        P, R = disp(self._c)
        a, r = self.a0 + (self.a1 - self.a0) * s_, self.r0 + self.dr * s_
        return P + R @ (PIN_IT + np.array([r * math.cos(a), self.y0, r * math.sin(a)]))

    def _path(self, s_):
        return self._tgt(s_)

    def step(self, ctx):
        self._c = ctx
        return super().step(ctx)


class RSlack(EP.CartPath):
    """Once L leaves the near block, the taut strand yanks the free 17 g dispenser (dp 30 mm in 0.1 s with L 10 cm
    up). R gives FC_SLK of slack toward the exit first; L lets go only FC_SLW s after this starts."""

    def start(self, ctx):
        ctx.blackboard["slack_t"] = ctx.t
        super().start(ctx)


def slack_tgt(c):
    P, R = disp(c)
    t = JS.tips_mid("R")(c)
    return [t + FH.unit(P + R @ PIN_IT - t) * F("FC_SLK", "0.015")]


def slack_ok(c):
    return c.t >= c.blackboard.get("slack_t", 1e9) + F("FC_SLW", "0.5")


def cut_after(dt):
    return lambda c: c.blackboard.get("cut_t") is not None and c.t >= c.blackboard["cut_t"] + dt


def roll_now(ctx):
    """Signed roll of the dispenser about its own y axis (rad; + = +x up), from item z vs world z."""
    R = disp(ctx)[1]
    y, z = R[:, 1], R[:, 2]
    zz = FH.unit(Z - y * float(Z @ y))
    return math.atan2(float(np.dot(np.cross(zz, z), y)), float(zz @ z)) * -1.0


class LUnroll(EP.CartPath):
    """L brings the dispenser back flat (about its y axis through the pinch) and down onto the table."""

    def start(self, ctx):
        self.turn = (disp(ctx)[1] @ Y, roll_now(ctx), JS.tips_mid("L"))
        ctx.mark(skill="L_unroll", event="roll", deg=round(math.degrees(roll_now(ctx)), 1))
        super().start(ctx)


def lid_pt(th_deg, cy, sz, xo=0.0):
    th = math.radians(th_deg)
    return HINGE + np.array([xo, cy * math.cos(th) - sz * math.sin(th), -cy * math.sin(th) + sz * math.cos(th)])


def lidpre_wps(ctx):
    S = "L"
    hq = POINT(S)
    loc, floc, lat, r = tip_loc(ctx, S, hq)
    ctx.blackboard["L_pt3"] = loc
    ctx.blackboard["L_r"] = r
    ctx.blackboard["L_ko3"] = FH.keep_outs(ctx, S, table=True, other_arm=False, finger_table_m=0.0)
    th0 = lid_deg(ctx)
    cy, sz = -0.0176 + F("FC_CIN", "0.004"), -0.003 - r - F("FC_CGAP", "0.004")
    P, R = disp(ctx)
    tp = P + R @ lid_pt(th0, cy, sz)
    from hoigenbench.skills.kin import Pose
    best = None
    for hd in [float(v) for v in ENV("FC_CHEADS", "0,20,40,60").split(",")]:
        for pt in [float(v) for v in ENV("FC_CPITS", "60,45,30").split(",")]:
            Rw_ = point_R(S, floc, lat, hd, pt)
            try:
                e = float(FH.solve(ctx, S, Pose(tp - Rw_ @ loc, Rw_), hq, ctx.blackboard["L_ko3"], restarts=3, iters=150).summary()["pos_err_final_mm"])
            except Exception:  # noqa: BLE001
                e = 999.0
            ctx.kin.sync(ctx.obs["mj_qpos"])
            if best is None or e < best[0] - 0.3:
                best = (e, hd, pt, Rw_)
    ctx.mark(skill="L_lidpre", event="ikscan", head=best[1], pit=best[2], err_mm=round(best[0], 1), th0=round(th0, 1))
    ctx.blackboard["L_Rw3"] = best[3]
    w = lambda it: (lambda c: disp(c)[0] + disp(c)[1] @ it)  # noqa: E731
    return [{"p": w(lid_pt(th0, cy, sz) + np.array([0, 0.01, 0.03])), "R": best[3], "T": F("FC_CT1", "1.0"), "servo": 1},
            {"p": w(lid_pt(th0, cy, sz)), "R": best[3], "T": 0.5, "servo": 1, "Tf": 0.25}]


def lidarc_wps(ctx):
    """Index pad along the lid's far face from its angle down to FC_CSW, over the free edge, then on the top face to -FC_CEND."""
    P, R = disp(ctx)
    r = ctx.blackboard["L_r"]
    th0, sw = lid_deg(ctx), F("FC_CSW", "70")
    cyf = -0.0176 + F("FC_CIN", "0.004")
    sb = -0.003 - r + F("FC_CPR", "0.004")          # far face, pressed FC_CPR into it
    st = 0.0 + r - F("FC_CPR", "0.004")             # top face
    pts = [lid_pt(a, cyf, sb) for a in np.linspace(th0, sw, 4)[1:]]
    g = r + 0.002
    pts += [lid_pt(sw - 2, -0.0176 - 0.7 * g, -0.0015 - 0.7 * g), lid_pt(sw - 5, -0.0176 - g, -0.0015), lid_pt(sw - 8, -0.0176 + 0.002, g)]
    stp = r - F("FC_CPT", "0.002")
    pts += [lid_pt(a, -0.012, stp) for a in (sw - 20, 30, 12, -F("FC_CEND", "4"))]
    return [P + R @ q for q in pts]


def lup_wps(ctx):
    """Index straight up off the near block (POINT posture kept, no trunk change), before the grip (a swept
    0.6 N touch launched the 17 g dispenser)."""
    hq = POINT("L")
    loc, floc, lat, r = tip_loc(ctx, "L", hq)
    ctx.blackboard["L_ptu"] = loc
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist("L")
    p0 = np.asarray(W.p, float) + np.asarray(W.R, float) @ loc
    return [{"p": p0 + np.array([0.0, -0.01, F("FC_LUP0", "0.06")]), "R": np.asarray(W.R, float).copy(), "T": F("FC_LUP0T", "0.6"), "servo": 0}]


def cut_steps(resume):
    lp_held = EP.held("lp")
    st = []
    if resume and ENV("FC_NOR"):
        return [Step("L_grip", RTip("L", lgrip_wps, lambda c: c.blackboard["L_pt2"], lambda c: c.blackboard["L_pq"],
                                    ko=lambda c: c.blackboard["L_ko2"], name="L_grip", tol_mm=1.5, meas=JS.tips_mid("L")), lane="L"),
                Step("L_pinch", _LPH("L", _G(), "dispenser", "lp", w_open=None, w_min=None, F_goal=F("FC_LF", "3.0"),
                                     v_close=F("FC_LVC", "0.03"), effort=1.0, e_rest=0.3), lane="LH", after="L_grip"),
                Step("L_roll", LRoll("L", lambda c: [JS.tips_mid("L")(c) + LD()], F("FC_RT", "1.4"), point=JS.tips_mid("L"),
                                     ki=2.0, corr_max=0.02, hold_s=40.0, stiff=1.0, name="L_roll"), lane="L", after="L_grip", when=lp_held)]
    if resume:
        st += [Step("R_slack", RSlack("R", slack_tgt, F("FC_SLT", "0.5"), point=JS.tips_mid("R"), ki=2.0, corr_max=0.02,
                                      hold_s=F("FC_SLH", "0.1"), stiff=1.0, name="R_slack", until=lp_held), lane="R"),
               Step("R_pinch", _PH2("R", _G(), "floss", "p", w_open=None, w_min=None, F_goal=F("FC_PF", "1.5"),
                                    v_close=F("FC_PVC", "0.02"), effort=F("FC_PEFF", "1.0"), e_rest=0.3), lane="RH")]
    st += [Step("L_up", RTip("L", lup_wps, lambda c: c.blackboard["L_ptu"], POINT("L"), ko=lambda c: FH.keep_outs(c, "L", table=True, other_arm=False, finger_table_m=0.0),
                             name="L_up", tol_mm=3.0), lane="L", **({"when": slack_ok} if resume else {"after": "L_steady"})),
           Step("L_grip", RTip("L", lgrip_wps, lambda c: c.blackboard["L_pt2"], lambda c: c.blackboard["L_pq"],
                               ko=lambda c: c.blackboard["L_ko2"], name="L_grip", tol_mm=1.5, meas=JS.tips_mid("L"),
                               trunk=lambda c: c.blackboard["L_tq"]), lane="L", after="L_up"),
           Step("L_pinch", _LPH("L", _G(), "dispenser", "lp", w_open=None, w_min=None, F_goal=F("FC_LF", "3.0"),
                                v_close=F("FC_LVC", "0.03"), effort=1.0, e_rest=0.3),
                lane="LH", after="L_grip"),
           Step("L_roll", LRoll("L", lambda c: [JS.tips_mid("L")(c) + LD()], F("FC_RT", "1.4"), point=JS.tips_mid("L"),
                                ki=2.0, corr_max=0.02, hold_s=40.0, stiff=1.0, name="L_roll", until=cut_after(F("FC_CW", "0.4"))),
                lane="L", after="L_grip", when=lp_held),
           Step("R_sweep", RSweep("R", lambda c: [JS.tips_mid("R")(c)], F("FC_RT", "1.4"), point=JS.tips_mid("R"), ki=2.0,
                                  corr_max=0.02, hold_s=40.0, stiff=1.0, name="R_sweep", until=cut_after(F("FC_CW", "0.4"))),
                lane="R", after="R_slack", when=lp_held)]
    if ENV("FC_E5", "1") == "1":
        st += [Step("R_keep", EP.CartPath("R", lambda c: [JS.tips_mid("R")(c) + np.array([F("FC_RKX", "-0.04"), F("FC_RKY", "-0.08"), F("FC_RKZ", "-0.08")])],
                                          F("FC_RKT", "1.6"), point=JS.tips_mid("R"), ki=2.0, corr_max=0.02, hold_s=40.0, stiff=1.0, name="R_keep"),
                    lane="R", after="R_sweep"),
               Step("L_down", LUnroll("L", lambda c: [JS.tips_mid("L")(c) - LD() - Z * F("FC_LDN", "0.004")], F("FC_LDT2", "1.3"),
                                      point=JS.tips_mid("L"), ki=2.0, corr_max=0.02, hold_s=0.3, stiff=1.0, name="L_down"), lane="L", after="L_roll"),
               Step("L_open", EP.set_key("lp_open"), lane="aux2", after="L_down")]
        if ENV("FC_LID", "0") != "1":     # the index push on the lid of the FREE dispenser flipped it and drove the L upper arm into the chest (299 N): set down, release, home
            st += [Step("L_home", JH.JointHome("L", trunk=True, retreat="up", scene=("dispenser",)), lane="L", after="L_down", when=EP.released("lp"))]
            return st
        st += [
               Step("L_lidpre", RTip("L", lidpre_wps, lambda c: c.blackboard["L_pt3"], POINT("L"), ko=lambda c: c.blackboard["L_ko3"],
                                     name="L_lidpre", tol_mm=2.0, meas=tip_real("L")), lane="L", after="L_down", when=EP.released("lp")),
               Step("L_lid", HandCart("L", lidarc_wps, F("FC_CT", "1.8"), hq=POINT("L"), point=tip_real("L"), ki=F("FC_KI", "3.0"),
                                      corr_max=0.008, hold_s=0.5, stiff=F("FC_STIFF", "0.5"), name="L_lid"), lane="L", after="L_lidpre"),
               Step("L_home", JH.JointHome("L", trunk=True, retreat="up", scene=("dispenser",)), lane="L", after="L_lid")]
    return st


class Policy(PlanPolicy):
    def build(self, info, ctx):
        RES[0] = bool(info.get("start"))
        P, R = disp(ctx)
        V = np.asarray(ctx.obs["extra"]["floss_verts"], float).reshape(-1, 3)
        print("GEO disp", P.round(4).tolist(), "tail", V[-3:].round(4).tolist(), flush=True)
        st = [Step("mon", Mon(), lane="aux"),
              Step("L_steady", Keep("L", steady_wps, lambda c: c.blackboard["L_pt"], POINT("L"),
                                    ko=lambda c: c.blackboard["L_ko"], name="L_steady", timeout_s=60.0,
                                    release=lambda c: (ENV("FC_LPIN", "1") == "1" and paid(c) >= F("FC_LREL", "0.365") and c.t >= F("FC_LT", "11.0") and slack_ok(c))), lane="L"),
              Step("R_pre", RTip("R", flip_wps, lambda c: c.blackboard["R_pt"], POINT("R"),
                                      ko=lambda c: c.blackboard["R_ko"], name="R_pre", tol_mm=1.5, meas=(tip_real("R") if ENV("FC_RTIP_PRE", "0") == "1" else None)),
                   lane="R", when=lambda c: c.t >= F("FC_RT0", "0.5")),
              Step("R_press", HandCart("R", drag_wps, F("FC_PRT", "0.6"), hq=POINT("R"), point=tip_meas("R", "R_pt"), ki=F("FC_KI", "3.0"),
                                       corr_max=F("FC_CMAX", "0.008"), hold_s=F("FC_PRH", "0.3"), stiff=F("FC_STIFF", "0.5"), name="R_press"),
                   lane="R", after="R_pre"),
              Step("R_flip", HandCart("R", drag_wps, F("FC_DRT", "1.2"), hq=POINT("R"), point=tip_meas("R", "R_pt"), ki=F("FC_KI", "3.0"),
                                         corr_max=F("FC_CMAX", "0.008"), hold_s=0.2, stiff=F("FC_STIFF", "0.5"), name="R_flip",
                                         until=lambda c: lid_deg(c) >= F("FC_LIDEND", "118")),
                   lane="R", after="R_press"),
              Step("R_back", HandCart("R", back_wps, F("FC_BT", "0.8"), hq=POINT("R"), point=tip_meas("R", "R_pt"), ki=1.0,
                                      corr_max=0.004, hold_s=0.1, stiff=F("FC_STIFF", "0.5"), name="R_back"),
                   lane="R", after="R_flip"),
              ]
        if RES[0] and ENV("FC_FROM", "") == "cut":            # dev resume after the pull
            ctx.blackboard["gR"] = JS.Grip(ctx, "R")
            return Plan(st[0], *cut_steps(True))
        skip = RES[0] and ENV("FC_FROM", "") == "pinch"      # dev resume after the flip
        if skip:
            st = st[:2]
        if ENV("FC_STAGE", "B") != "A":
            tm = JS.tips_mid("R")
            opened = lambda c: lid_deg(c) >= F("FC_OPEN", "75")      # noqa: E731
            st += [
                Step("R_topinch", RTip("R", pinch_wps, lambda c: c.blackboard["R_pt2"], lambda c: c.blackboard["R_pq"],
                                           ko=lambda c: c.blackboard["R_ko2"], name="R_topinch", tol_mm=1.5, meas=JS.tips_mid("R")),
                     lane="R", **({} if skip else {"after": "R_back"}), when=opened),
                Step("R_pinch", _PH("R", _G(), "floss", "p", w_open=None, w_min=None, F_goal=F("FC_PF", "1.5"),
                                             v_close=F("FC_PVC", "0.02"), effort=F("FC_PEFF", "1.0"), e_rest=0.3),
                     lane="RH", after="R_topinch"),
                Step("R_pull", EP.CartPath("R", pull_wps, F("FC_PULLT", "1.2"), point=tm, ki=2.0, corr_max=0.02, hold_s=30.0,
                                           stiff=1.0, name="R_pull", until=((lambda c: paid(c) >= F("FC_LREL", "0.365") and c.t >= F("FC_LT", "11.0")) if ENV("FC_LPIN", "1") == "1" else None)),
                     lane="R", after="R_topinch", when=EP.held("p")),
            ]
            if ENV("FC_LPIN", "1") == "1":
                st += [Step("R_slack", RSlack("R", slack_tgt, F("FC_SLT", "0.5"), point=tm, ki=2.0, corr_max=0.02,
                                              hold_s=F("FC_SLH", "0.1"), stiff=1.0, name="R_slack", until=EP.held("lp")), lane="R", after="R_pull")]
            if ENV("FC_LPIN", "1") == "1":
                st += cut_steps(False)
        return Plan(*st)


class _G:
    """Lazy grip for PinchHold (the Grip is built in pinch_wps at run time)."""
    fingers = 1

    def q(self, w):
        return self.g.q(w)


class _PH(EP.PinchHold):
    def start(self, ctx):
        g = ctx.blackboard["gR"]
        self.grip.g = g
        self.w_open = self.w_release = g.w_of(P_DIST + 2 * F("FC_PCL", "0.002"))
        self.w_min = g.w_of(max(P_DIST - 0.006, 0.0062))
        super().start(ctx)


class _PH2(_PH):
    """Dev resume: start the R pinch from the touching aperture (not open)."""

    def start(self, ctx):
        super().start(ctx)
        self.w = self.grip.g.w_of(P_DIST - 0.001)


EP_PinchHold = _PH
FH.dump_log_hook(Policy)
