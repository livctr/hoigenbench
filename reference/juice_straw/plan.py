"""juice_straw reference plan (2026-11-25).

Chain: R tip pinch on the straw's exposed top (pinch line across x, tips a few mm in front of the axis: the box face is
1 mm behind the straw) -> draw straight up -> L pad pinch on the outer tube low -> R pulls the inner tube out (E4) ->
R lets go -> L aims the point over the foil hole (closed loop on the MEASURED point) and pushes straight down -> let go,
both hands home (_lib/jointhome)."""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import posescore as PS  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

ENV = os.environ.get
X, Y, Z = np.eye(3)
R_TH, R_IX = 0.0055, 0.004      # m: thumb / index fingertip capsule radii (as in phone_charger)


_END = {}


def tb(fn):
    def w(ctx, *a):
        try:
            return fn(ctx, *a)
        except Exception:
            import traceback
            traceback.print_exc(file=sys.stdout)
            sys.stdout.flush()
            raise
    return w


def ends(k, side):
    """World centres of the distal END CAPS of the thumb / index distal capsules (the surfaces that really meet in a tip
    pinch; the kin "fingertip" points sit 8-9 mm off the thumb capsule's axis). Call after an FK."""
    import mujoco
    SN = FH.SIDE_NAME[side]
    tips = k.fingertips(side)
    out = []
    for i, bn in enumerate((f"{SN}HandThumb3", f"{SN}HandIndex4")):
        if (side, i) not in _END:
            for gi in range(k.m.ngeom):
                if k.m.body(int(k.m.geom_bodyid[gi])).name == bn and int(k.m.geom_type[gi]) == mujoco.mjtGeom.mjGEOM_CAPSULE:
                    c, Rg, h = k.d.geom_xpos[gi], k.d.geom_xmat[gi].reshape(3, 3), k.m.geom_size[gi][1]
                    sg = min((1.0, -1.0), key=lambda s_: np.linalg.norm(c + s_ * h * Rg[:, 2] - np.asarray(tips[i], float)))
                    _END[(side, i)] = (gi, sg * h)
        gi, h = _END[(side, i)]
        out.append(k.d.geom_xpos[gi] + h * k.d.geom_xmat[gi].reshape(3, 3)[:, 2])
    return out


def tip_geo(ctx, side, q):
    """Thumb / index fingertip geometry (wrist frame) at hand posture q: tips' midpoint, unit thumb tip -> index tip,
    mean distal direction, tip distance (door_locks / phone_charger helper)."""
    k, SN = ctx.kin, FH.SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k._fk()
    W = k.wrist(side)
    k.mj.mj_kinematics(k.m, k.d)
    tips = ends(k, side)
    tt, ti = np.asarray(tips[0], float).copy(), np.asarray(tips[1], float).copy()
    d = FH.unit(tt - k.body_pose(f"{SN}HandThumb3").p) + FH.unit(ti - k.body_pose(f"{SN}HandIndex4").p)
    k.sync(ctx.obs["mj_qpos"])
    L = lambda v: W.R.T @ (v - W.p)   # noqa: E731
    ctx.blackboard["_th_loc"] = L(tt)
    return L(0.5 * (tt + ti)), W.R.T @ FH.unit(ti - tt), W.R.T @ FH.unit(d), float(np.linalg.norm(ti - tt))


class Grip:
    """PinchShape(tip=True) addressed by the fingertip distance (EP.PinchHold's grip interface: q(w), fingers)."""
    fingers = 1

    def __init__(self, ctx, side):
        self.ctx, self.side, self.shape, self._c = ctx, side, PP.PinchShape.of(ctx, side, tip=True), {}

    def w_of(self, dist):
        key = round(dist, 4)
        if key not in self._c:
            lo, hi = 0.006, 0.09
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                if tip_geo(self.ctx, self.side, self.shape.q(mid, 1))[3] < dist:
                    lo = mid
                else:
                    hi = mid
            self._c[key] = 0.5 * (lo + hi)
        return self._c[key]

    def q(self, w):
        return self.shape.q(w, 1)

    def qd(self, dist):
        return self.q(self.w_of(dist))

    def wrist(self, c, u, d, dist):
        """Wrist pose: tips' midpoint at c, thumb tip -> index tip along u, distal direction toward d."""
        cl, ul, dl, _ = tip_geo(self.ctx, self.side, self.qd(dist))
        R = FH.frame(ul, u, dl, d)
        return Pose(np.asarray(c, float) - R @ cl, R)


# ---- scene geometry (constants + live poses) ---------------------------------------------------------------------------
def C(ctx, name):
    return ctx.info["constants"]["objects"][name]


def straw_pose(ctx):
    o = ctx.scene.obj("box_straw")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def straw_axis_pt(ctx, z_loc):
    """World point on the straw's axis at height z_loc above its point (straw frame)."""
    p, R = straw_pose(ctx)
    ro = C(ctx, "box_straw")["r_out"]
    return p + R @ np.array([ro, 0.0, z_loc])


def straw_tip(ctx):
    p, R = straw_pose(ctx)
    return p.copy()


def box_pose(ctx):
    o = ctx.scene.obj("box")
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def hole_c(ctx):
    p, R = box_pose(ctx)
    return p + R @ np.asarray(C(ctx, "box")["hole"]["centre_local"], float)


def ext(ctx):
    return float(ctx.obs["extra"].get("box_straw_ext", 0.0))


def hand_geoms(k, side):
    return PS._geoms(k, lambda b: b.startswith(f"{FH.SIDE_NAME[side]}Hand"))


def probe_stub(ctx, ko):
    """Plan-time scan of the R tip pinch on the straw's exposed top: pitch x yaw x forward offset."""
    S = "R"
    g = Grip(ctx, S)
    cs = C(ctx, "box_straw")
    zt = cs["length_collapsed"]
    bp, bR = box_pose(ctx)
    face_y = (bp + bR @ np.array([0, -C(ctx, "box")["size"][1] / 2, 0]))[1]
    top_z = bp[2] + C(ctx, "box")["top_z"]
    dist = 2 * cs["r_in"] + R_TH + R_IX
    print("STUB", "tip", np.round(straw_tip(ctx), 4).tolist(), "axis top", np.round(straw_axis_pt(ctx, zt), 4).tolist(),
          "face_y", round(face_y, 4), "top_z", round(top_z, 4), "dist", dist, "w", round(g.w_of(dist), 4), flush=True)
    for zl in (float(v) for v in ENV("JS_PZ", "0.094,0.096").split(",")):
        for dy in (float(v) for v in ENV("JS_PDY", "0.002,0.003").split(",")):
            for pitch in (float(v) for v in ENV("JS_PP", "-75,-60,-45,-30,-15,0").split(",")):
                for yaw in (float(v) for v in ENV("JS_PY", "-20,0,20").split(",")):
                    c = straw_axis_pt(ctx, zl) - Y * dy
                    Rz = FH.rot_about(Z, math.radians(yaw))
                    u = Rz @ X
                    d = FH.rot_about(u, math.radians(pitch)) @ (Rz @ Y)
                    P = g.wrist(c, u, d, dist)
                    sol = FH.solve(ctx, S, P, g.qd(dist), ko, iters=200, restarts=True, trunk=ENV("JS_PT") == "1")
                    r = PS.score(ctx, S, sol, plane=(-Y, -face_y))
                    zmin, who = PS.plane_gap(ctx.kin, hand_geoms(ctx.kin, S), Z, top_z)
                    print(f"PST z {zl:.3f} dy {dy*1e3:.0f} p {pitch:.0f} y {yaw:.0f} | " + PS.row("", r)
                          + f" | ztop {zmin*1e3:.0f} {who}", flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])


# ---- stage A: R thumb presses the stub's front and slides the straw up, then the index closes behind it above the box ----
A_Z = float(ENV("JS_AZ", "0.0935"))       # m: thumb cap height on the straw from its point (inner top at 0.100)
A_PRESS = float(ENV("JS_APR", "0.002")) # m: thumb cap pressed into the stub's front (the box tips at ~0.4 N: self-limiting)
A_TILT = float(ENV("JS_ATILT", "28"))    # deg: pinch line (thumb -> index) tilted up while the index hovers over the box top
A_S = float(ENV("JS_AS", "0.018"))       # m: slide height
A_CL = float(ENV("JS_ACL", "0.022"))     # m: extra aperture while hovering
A_F = float(ENV("JS_AF", "2.5"))         # N per side
A_TILT1 = float(ENV("JS_ATILT1", "-5"))  # deg: pinch line tilt at the end of the slide (the cap rolls up the straw as it turns)
A_LIFT = float(ENV("JS_ALIFT", "0.12"))  # m: draw height
ROLL = [float(ENV("JS_AROLL", "30"))]   # deg: the hand rolled about the pinch line (wrist to the right for +)


def th_pose(ctx, g, q, th_w, tilt):
    """Wrist pose: thumb end cap centre at th_w, thumb -> index line in the y-z plane tilted up by tilt (deg)."""
    cl, ul, dl, _ = tip_geo(ctx, g.side, q)
    a = math.radians(tilt)
    u = np.array([0.0, math.cos(a), math.sin(a)])
    R = FH.frame(ul, u, dl, FH.rot_about(u, math.radians(ROLL[0])) @ np.array([0.0, math.sin(a), -math.cos(a)]))
    return Pose(np.asarray(th_w, float) - R @ ctx.blackboard["_th_loc"], R)


def a_point(ctx):
    cs = C(ctx, "box_straw")
    return straw_axis_pt(ctx, A_Z) - Y * (cs["r_in"] + R_TH - A_PRESS)


def tips_mid(side, which="mid"):
    def fn(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        k.mj.mj_kinematics(k.m, k.d)
        t = ends(k, side)
        return (0.5 * (np.asarray(t[0], float) + np.asarray(t[1], float))) if which == "mid" else np.asarray(t[which], float).copy()
    return fn


def srow(tag, sol):
    s = sol.summary()
    return f"{tag}: err {s['pos_err_final_mm']:.1f} mm / {s['rot_err_final_deg']:.1f} deg, margin {s['min_margin_deg']}"


def steps_A(ctx, g, ko):
    import geo
    S = "R"
    cs = C(ctx, "box_straw")
    dist = 2 * cs["r_in"] + R_TH + R_IX
    qo, qg = g.qd(dist + A_CL), g.qd(dist)
    T0 = a_point(ctx)
    P0 = th_pose(ctx, g, qo, T0, A_TILT)
    best = None
    for rs in (4, 8, 12):
        sol = FH.solve(ctx, S, P0, qo, ko, iters=300, restarts=rs)
        if best is None or sol.summary()["pos_err_final_mm"] < best.summary()["pos_err_final_mm"]:
            best = sol
    q_open = FH.arm_q(best, S, qo)
    print("A open", srow("", best), "box", geo.clear(ctx.kin, ctx, C, box_pose)[:2], flush=True)
    s_end = FH.solve(ctx, S, th_pose(ctx, g, qo, T0 + Z * A_S, A_TILT1), qo, ko, seed=q_open, iters=200, restarts=False)
    print("A slid", srow("", s_end), "box", geo.clear(ctx.kin, ctx, C, box_pose)[:2], flush=True)
    for tg, so in (("open", best), ("slid", s_end)):
        r = PS.score(ctx, S, so)
        print("A q", tg, r["q"], r["tight"], flush=True)
    s_pre = FH.solve(ctx, S, Pose(P0.p - Y * 0.03, P0.R), qo, ko, seed=q_open, iters=200, restarts=False)
    q_pre = FH.arm_q(s_pre, S, qo)
    print("A pre", srow("", s_pre), flush=True)
    # via: lift the hand off the lap in front of the table edge first (plan-time table gap 20-30 mm: pathchk.py)
    from scipy.spatial.transform import Rotation as Rot, Slerp
    from hoigenbench.skills.reach import commanded
    import pathchk
    ctx.kin.sync(ctx.obs["mj_qpos"])
    W0 = ctx.kin.wrist(S)
    Rv = Slerp([0, 1], Rot.from_matrix(np.stack([np.asarray(W0.R, float), P0.R])))([0.5]).as_matrix()[0]
    q0 = commanded(ctx, list(q_pre))
    s_via = FH.solve(ctx, S, Pose(np.array([0.10, -0.17, 0.84]), Rv), qo, ko, seed=q0, iters=300, restarts=False)
    q_via = FH.arm_q(s_via, S, qo)
    print("A path", pathchk.check(ctx, S, q0, [q_via, q_pre]), flush=True)
    print("A via", srow("", s_via), flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    tm, tt = tips_mid(S), tips_mid(S, 0)
    stiff = {"R_arm": 1.0}
    piv = {}

    def pivot(c):
        if "p" not in piv:
            piv["p"] = tt(c)
        return piv["p"]

    def slide(c):
        c.blackboard["_z_sl"] = float(straw_tip(c)[2])
        p0 = tt(c)
        piv["p"] = p0
        a = a_point(c)
        return [np.array([a[0], a[1], p0[2]]) + Z * A_S]

    def lift(c):
        p0 = tm(c)
        dy = float(ENV("JS_ADY", "0.0012"))
        return [p0 - Y * dy + Z * 0.004, p0 - Y * dy + Z * 0.03, p0 - Y * dy + Z * A_LIFT]
    st = [
        Step("a_reach", FH.JointPath(S, [q_via, q_pre], float(ENV("JS_ATR", "2.2")), stiff=stiff, hold_s=0.1,
                                     name="a_reach"), lane=S),
        Step("a_hand", FH.HandTo(S, qo, T=0.1, hold_until=flag("a_go"), name="a_hand"), lane="RH", after="a_reach"),
        Step("a_trim", EP.CartPath(S, lambda c: [a_point(c) - Y * 0.012, a_point(c)], 0.9, point=tt,
                                   ki=float(ENV("JS_AKI", "6")), corr_max=0.025, hold_s=0.4, stiff=1.0, name="a_trim"),
             lane=S, after="a_reach"),
        Step("a_press", EP.CartPath(S, lambda c: [a_point(c)], 0.4, point=tt, ki=float(ENV("JS_AKI", "6")),
                                    corr_max=0.025, hold_s=0.3, stiff=1.0, name="a_press"), lane=S, after="a_trim"),
        Step("a_slide", EP.CartPath(S, slide, float(ENV("JS_AST", "3.0")), point=tt, ki=float(ENV("JS_AKI", "6")),
                                    corr_max=0.02, hold_s=0.2, turn=(X, -math.radians(A_TILT - A_TILT1), pivot), stiff=1.0,
                                    until=lambda c: float(straw_tip(c)[2]) - c.blackboard.get("_z_sl", 9.0) >= float(ENV("JS_ALUP", "0.011")),
                                    name="a_slide"), lane=S, after="a_press"),
        Step("a_go", SetFlag("a_go"), lane="aux", after="a_slide"),
        Step("a_keep", EP.CartPath(S, lambda c: [tt(c)], 0.2, point=tt, ki=float(ENV("JS_AKI2", "3")), corr_max=0.01,
                                   hold_s=4.0, until=EP.held("a"), stiff=1.0, name="a_keep"), lane=S, after="a_slide"),
        Step("a_pinch", EP.PinchHold(S, g, "box_straw_inner", "a", w_open=g.w_of(dist + A_CL), w_min=g.w_of(dist - 0.008),
                                     effort=float(ENV("JS_AEFF", "0.6")), e_rest=0.3, F_goal=A_F,
                                     v_close=float(ENV("JS_AVC", "0.02")), T_open=0.4),
             lane="RH", after="a_hand"),
        Step("a_draw", EP.CartPath(S, lift, float(ENV("JS_ADT", "1.8")), point=tm, ki=2.0, corr_max=0.02, hold_s=0.3,
                                   stiff=1.0, name="a_draw"), lane=S, after="a_keep", when=EP.held("a")),
    ]
    return st, "a_draw"


# ---- stage L: the LEFT hand steadies the box first (tip pinch across its depth at the left end, thumb left of the sleeve)
LB_Z = float(ENV("JS_LBZ", "0.070"))      # m: pinch height above the box bottom
LB_IN = float(ENV("JS_LBIN", "0.006"))    # m: contacts this far in from the box's left face (sleeve outer wall at 12.4 mm)
LB_N = float(ENV("JS_LBN", "2.5"))        # N: close until the hand's force on the box reaches this
LB_SQ = float(ENV("JS_LBSQ", "0.012"))    # m: commanded aperture below the box depth while closing
LB_PIT = [float(v) for v in ENV("JS_LBPIT", "20,40,60").split(",")]
L_OFF = [float(v) for v in ENV("JS_LOFF", "-0.20,-0.13,0.86").split(",")]
EFF = lambda s: {f"{s}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}  # noqa: E731


def lbox_plan(ctx):
    from _lib import flatpick as FK
    bb = ctx.blackboard
    if "lbox" in bb:
        return bb["lbox"]
    import geo
    bp, bR = box_pose(ctx)
    BX, BY = C(ctx, "box")["size"][:2]
    sh = FK.TipShape.of(ctx, "L", BY, 20.0)
    c = bp + bR @ np.array([-BX / 2 + LB_IN, 0.0, LB_Z])
    ko = FH.keep_outs(ctx, "L", finger_table_m=0.0)
    q_open = sh.q(sh.w + 0.022)
    best = None
    for pit in LB_PIT:
        d_w = bR @ np.array([math.cos(math.radians(pit)), 0.0, -math.sin(math.radians(pit))])
        R = FH.frame(sh.u, bR @ np.array([0.0, 1.0, 0.0]), sh.d, d_w)
        P = Pose(c - R @ sh.c, R)
        sol = FH.solve(ctx, "L", P, q_open, ko, restarts=True)
        err = sol.summary()["pos_err_final_mm"]
        ctx.kin.set_commanded(FH.arm_q(sol, "L", sh.q(BY)))
        ctx.kin._fk()
        ctx.kin.mj.mj_kinematics(ctx.kin.m, ctx.kin.d)
        cl = geo.clear(ctx.kin, ctx, C, box_pose, prefixes=("LeftHand", "LeftForeArm"),
                       skip=("LeftHandThumb3", "LeftHandIndex4", "LeftHandMiddle4"))
        print(f"L lbox pitch {pit:.0f} err {err:.1f} mm margin {sol.summary()['min_margin_deg']} clear {cl[0]*1e3:.1f} {cl[1]} {cl[2]}", flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        if best is None or err < best[0] - 0.5:
            best = (err, P, d_w)
    _, P, d_w = best
    pre = Pose(P.p - 0.05 * d_w, P.R)
    off = Pose(np.asarray(L_OFF, float), P.R)
    ch = FH.chain(ctx, "L", [off, pre, P], [q_open] * 3, ko)
    print("L lbox errs_mm", [round(x[1].summary()["pos_err_final_mm"], 1) for x in ch], flush=True)
    bb["lbox"] = dict(knots=[x[0] for x in ch], sh=sh, P=P, pre=pre, ko=ko, q_open=q_open, BY=BY)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["lbox"]


def lbox_touch(ctx):
    return FH.link_force(ctx, "L", "box") >= LB_N


def keep_fn(side):
    from hoigenbench.skills.reach import commanded

    def kf(ctx):
        return [commanded(ctx, FH.arm_names(ctx.info, side) + FH.hand_names(ctx.info, side))]
    return kf


def steps_L(release_flag):
    from _lib import flatpick as FK

    def out(ctx):
        b = lbox_plan(ctx)
        ch = FH.chain(ctx, "L", [b["pre"]], [b["q_open"]], b["ko"])
        return [x[0] for x in ch]
    return [Step("L_box_reach", FH.JointPath("L", lambda c: lbox_plan(c)["knots"], T=float(ENV("JS_LT", "2.4")), hold_s=0.1,
                                             name="L_box_reach"), lane="L"),
            Step("L_box_close", FK.LazyHandTo("L", lambda c: lbox_plan(c)["sh"].q(lbox_plan(c)["BY"] - LB_SQ), T=0.8,
                                              efforts=EFF("L"), until=lbox_touch, name="L_box_close"), lane="L", after="L_box_reach"),
            Step("L_box_keep", FH.JointPath("L", keep_fn("L"), T=0.1, efforts=EFF("L"), hold_s=60.0, name="L_box_keep",
                                            timeout_s=70.0), lane="L", after="L_box_close", until=flag(release_flag)),
            Step("L_box_open", FK.LazyHandTo("L", lambda c: lbox_plan(c)["q_open"], T=0.4, name="L_box_open"), lane="L",
                 after="L_box_keep"),
            Step("L_box_out", FH.JointPath("L", out, T=0.6, name="L_box_out"), lane="L", after="L_box_open")]


# ---- stage B: L pinches the outer tube low, R pulls the inner tube to full length, R lets go and goes home ----------
B_Z = float(ENV("JS_BZ", "0.040"))        # m: L pinch height on the outer tube above the point (straw frame)
B_PIT = float(ENV("JS_BPIT", "60"))       # deg: L fingers pointing right and down
B_CL = float(ENV("JS_BCL", "0.016"))      # m: extra aperture on the approach
B_BACK = float(ENV("JS_BBACK", "0.025"))  # m: pre-pose back along the fingers
B_F = float(ENV("JS_BF", "6"))          # N per side while extending


def straw_axis(ctx):
    p, R = straw_pose(ctx)
    return R[:, 2].copy()


class TGrip:
    """flatpick.TipShape (thumb vs index + middle tips) behind EP.PinchHold's grip interface (q(w) = aperture)."""
    fingers = 2

    def __init__(self, sh):
        self.sh = sh

    def q(self, w):
        return self.sh.q(w)


def lb_plan_tri(ctx):
    """L tripod on the outer tube: fingers pointing forward (+y, pitched down B_PIT), thumb on the straw's left, index +
    middle tips on its right, stacked along the straw (they hold its tilt; a 2-point pinch lets it pivot)."""
    from _lib import flatpick as FK
    bb = ctx.blackboard
    cs = C(ctx, "box_straw")
    sh = FK.TipShape.of(ctx, "L", 2 * cs["r_out"], float(ENV("JS_BLEAN", "20")))
    bb["tgrip"] = TGrip(sh)
    a = math.radians(B_PIT)
    d = np.array([0.0, math.cos(a), -math.sin(a)])
    c = straw_axis_pt(ctx, B_Z)
    R = FH.frame(sh.u, X, sh.d, d)
    P = Pose(c - R @ sh.c, R)
    qo = sh.q(sh.w + B_CL)
    ko = keep(ctx, "L")
    from hoigenbench.skills.reach import commanded
    seed = commanded(ctx, FH.arm_names(ctx.info, "L"))
    s1 = FH.solve(ctx, "L", Pose(P.p - d * B_BACK, P.R), qo, ko, seed=seed, iters=300, restarts=4)
    s2 = FH.solve(ctx, "L", P, qo, ko, seed=FH.arm_q(s1, "L", qo), iters=200, restarts=False)
    k = ctx.kin
    k.set_commanded(FH.arm_q(s2, "L", qo))
    k._fk()
    k.mj.mj_kinematics(k.m, k.d)
    zmin, who = PS.plane_gap(k, hand_geoms(k, "L"), Z, c[2])
    print(f"B tri lowest {zmin*1e3:.1f} mm vs pinch ({who}); lpre", srow("", s1), "| lopen", srow("", s2), flush=True)
    bb["lb"] = dict(knots=[FH.arm_q(s1, "L", qo), FH.arm_q(s2, "L", qo)], qo=qo, d=d)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["lb"]


def lb_plan(ctx):
    bb = ctx.blackboard
    if "lb" in bb:
        return bb["lb"]
    if ENV("JS_BTRI", "0") == "1":
        return lb_plan_tri(ctx)
    gL = bb["gL"]
    cs = C(ctx, "box_straw")
    dist = 2 * cs["r_out"] + R_TH + R_IX
    qo = gL.qd(dist + B_CL)
    a = math.radians(B_PIT)
    d = np.array([math.cos(a), 0.0, -math.sin(a)])
    c = straw_axis_pt(ctx, B_Z)
    P = gL.wrist(c, Y, d, dist + B_CL)
    ko = keep(ctx, "L")
    from hoigenbench.skills.reach import commanded
    seed = commanded(ctx, FH.arm_names(ctx.info, "L"))
    s1 = FH.solve(ctx, "L", Pose(P.p - d * B_BACK, P.R), qo, ko, seed=seed, iters=300, restarts=4)
    s2 = FH.solve(ctx, "L", P, qo, ko, seed=FH.arm_q(s1, "L", qo), iters=200, restarts=False)
    k = ctx.kin
    k.set_commanded(FH.arm_q(s2, "L", qo))
    k._fk()
    k.mj.mj_kinematics(k.m, k.d)
    zmin, who = PS.plane_gap(k, hand_geoms(k, "L"), Z, c[2])
    print(f"B lhand lowest {zmin*1e3:.1f} mm vs pinch ({who}), pitch {B_PIT}", flush=True)
    print("B lpre", srow("", s1), "| lopen", srow("", s2), "| c", np.round(c, 4).tolist(), flush=True)
    bb["lb"] = dict(knots=[FH.arm_q(s1, "L", qo), FH.arm_q(s2, "L", qo)], qo=qo, dist=dist, d=d)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return bb["lb"]


def steps_B(after):
    gL_pt = tips_mid("L")
    tmR = tips_mid("R")

    def pull(c):
        S_ = C(c, "box_straw")["ext_max"]
        return [tmR(c) + straw_axis(c) * (S_ + float(ENV("JS_BOVER", "0.002")) - ext(c))]

    def r_out(c):
        return [tmR(c) + np.array([0.03, -0.04, 0.02])]
    from _lib import jointhome as JH
    st = [
        Step("L_free", SetFlag("L_free"), lane="aux2", after=after),
        Step("b_lreach", FH.JointPath("L", lambda c: lb_plan(c)["knots"], T=float(ENV("JS_BLT", "1.6")), hold_s=0.1,
                                      stiff={"L_arm": 1.0}, name="b_lreach"), lane="L", after="L_box_out"),
        Step("b_ltrim", EP.CartPath("L", lambda c: [straw_axis_pt(c, B_Z)], 0.5, point=gL_pt, ki=4.0, corr_max=0.02,
                                    hold_s=0.2, stiff=1.0, name="b_ltrim"), lane="L", after="b_lreach"),
        Step("b_lpinch", EP.PinchHold("L", None, "box_straw", "b", F_goal=B_F, v_close=0.02, T_open=0.4,
                                      effort=1.0, e_rest=0.3), lane="LH", after="b_ltrim"),
        Step("b_lkeep", EP.CartPath("L", lambda c: [gL_pt(c)], 0.2, point=gL_pt, ki=2.0, corr_max=0.01, hold_s=30.0,
                                    stiff=1.0, until=flag("b_pulled"), name="b_lkeep"), lane="L", after="b_ltrim"),
        Step("a_hold", EP.CartPath("R", lambda c: [tmR(c)], 0.2, point=tmR, ki=2.0, corr_max=0.01, hold_s=30.0, stiff=1.0,
                                   until=EP.held("b"), name="a_hold"), lane="R", after="a_draw"),
        Step("b_pull", EP.CartPath("R", pull, float(ENV("JS_BPT", "1.2")), point=tmR, ki=2.0, corr_max=0.015, hold_s=0.3,
                                   stiff=1.0, name="b_pull"), lane="R", after="a_hold"),
        Step("b_pulled", SetFlag("b_pulled"), lane="aux3", after="b_pull"),
        Step("b_ropen", SetFlag("a_open"), lane="aux4", after="b_pull"),
        Step("b_rout", EP.CartPath("R", r_out, 0.6, point=tmR, ki=0.0, corr_max=0.0, stiff=1.0, name="b_rout"), lane="R",
             after="b_ropen", when=EP.released("a")),
        Step("R_home", JH.JointHome("R", scene=("box",)), lane="R", after="b_rout"),
    ]
    return st, "b_pulled"


# ---- stage C: L levels the straw, aims its point over the foil, pushes it in, lets go, goes home ----------------------
C_UP = float(ENV("JS_CUP", "0.006"))      # m: aim height of the point over the foil
C_IN = float(ENV("JS_CIN", "0.027"))      # m: push depth of the point below the box top


C_F = float(ENV("JS_CF", "12"))           # N per side: the L pinch firmed up for the push (the tube slipped at 6 N)
C_STOP = float(ENV("JS_CSTOP", "0.025"))  # m: the push ends once the point is this far below the box top


class OverGrip:
    """A tip-pinch grip whose aperture runs on below its smallest shape (w0) as extra index MCP flexion (K rad per m):
    the finger actuators reach their force only when commanded past contact."""

    def __init__(self, base, w0, side, K=float(ENV("JS_COK", "30"))):
        self.base, self.w0, self.side, self.K = base, w0, side, K
        self.fingers = getattr(base, "fingers", 1)

    def q(self, w):
        q = dict(self.base.q(max(w, self.w0)))
        if w < self.w0:
            q[f"{self.side}_index_mcp_flex"] = q[f"{self.side}_index_mcp_flex"] + (self.w0 - w) * self.K
        return q

    def __getattr__(self, k):
        return getattr(self.base, k)


class Firm(Skill):
    """Raise the force goal of the L pinch "b" (the running PinchHold) before the push."""
    name = "firm"

    def __init__(self, key):
        self.key, self.claims, self.timeout_s = key, (), 1.0

    def start(self, ctx):
        sk = ctx.blackboard.get("pinch_b")
        if sk is not None:
            sk.F_goal = C_F
            sk.grip = OverGrip(sk.grip, sk.w_min, "L")
            sk.w_min = sk.w_min - float(ENV("JS_COVER", "0.02"))
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


def steps_C(after):
    from _lib import jointhome as JH
    gL_pt = tips_mid("L")
    # aim the tube's AXIS (fraction C_AX of the way from the point, which sits on the tube's wall) at the hole's
    # centre: with the point itself centred the 5 mm tube overlaps the 7 mm hole's edge by 1.5 mm and wedges at ~3 mm
    C_AX = float(ENV("JS_CAX", "0.8"))
    tip = lambda c: straw_tip(c) + C_AX * (straw_axis_pt(c, 0.0) - straw_tip(c))  # noqa: E731
    lev = {}

    def turn_axis(c):
        a = straw_axis(c)
        ax = np.cross(a, Z)
        n = float(np.linalg.norm(ax))
        lev["ang"] = math.asin(min(1.0, n))
        lev["ax"] = ax / n if n > 1e-6 else X
        lev["p"] = gL_pt(c)
        return [lev["p"]]

    class Level(EP.CartPath):
        def start(self, ctx):
            turn_axis(ctx)
            self.turn = (lev["ax"], lev["ang"], lev["p"])
            ctx.mark(skill="c_level", event="tilt", deg=round(math.degrees(lev["ang"]), 2))
            super().start(ctx)

    def aim(c):
        h = hole_c(c)
        p = tip(c)
        hi = max(p[2], h[2] + 0.025)
        return [np.array([p[0], p[1], hi]), np.array([h[0], h[1], hi]), h + Z * C_UP]

    def push(c):
        h = hole_c(c)
        return [h - Z * C_IN]

    def aim_knots(c):
        """Joint knots that carry the measured point over the hole (25 mm up, then C_UP up), the straw kept vertical; the
        wrist's yaw about the straw is searched for the best reach (the left hand crosses toward the hole)."""
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        W = k.wrist("L")
        WR, Wp = np.asarray(W.R, float), np.asarray(W.p, float)
        Tl = WR.T @ (tip(c) - Wp)
        h = hole_c(c)
        qh = {n_: c.cmd.targets[n_] for n_ in FH.hand_names(c.info, "L") if n_ in c.cmd.targets}
        from hoigenbench.skills.reach import commanded
        seed = commanded(c, FH.arm_names(c.info, "L"))
        ko = keep(c, "L")
        best = None
        a = straw_axis(c)
        ax = np.cross(a, Z)
        n_ = float(np.linalg.norm(ax))
        Rlev = FH.rot_about(ax / n_, math.asin(min(1.0, n_))) if n_ > 1e-6 else np.eye(3)
        c.mark(skill="c_aimJ", event="tilt", deg=round(math.degrees(math.asin(min(1.0, n_))), 2))
        for yaw in (float(v) for v in ENV("JS_CYAW", "0,20,40,-20").split(",")):
            Rn = FH.rot_about(Z, math.radians(yaw)) @ Rlev @ WR
            poses = [Pose(h + Z * (0.025 + C_UP) - Rn @ Tl, Rn), Pose(h + Z * C_UP - Rn @ Tl, Rn),
                     Pose(h - Z * C_IN - Rn @ Tl, Rn)]
            ch = FH.chain(c, "L", poses, [qh] * 3, ko, seed=seed, iters=200)
            er = [x[1].summary()["pos_err_final_mm"] for x in ch]
            mg = min(x[1].summary()["min_margin_deg"] or 0 for x in ch)
            print(f"C aim yaw {yaw:.0f} errs {np.round(er, 1).tolist()} margin {mg}", flush=True)
            sc_ = max(er) - 0.2 * min(mg, 10)
            if best is None or sc_ < best[0]:
                best = (sc_, yaw, ch)
        c.blackboard["c_push_q"] = best[2][2][0]
        c.mark(skill="c_aimJ", event="yaw", yaw=best[1])
        an = set(FH.arm_names(c.info, "L"))
        c.blackboard["c_push_q"] = {k_: v for k_, v in best[2][2][0].items() if k_ in an}
        return [{k_: v for k_, v in x[0].items() if k_ in an} for x in best[2][:2]]

    def l_out(c):
        return [gL_pt(c) + np.array([-0.04, -0.03, 0.03])]
    st = [
        Step("c_level", Level("L", turn_axis, float(ENV("JS_CLT", "0.8")), point=gL_pt, ki=2.0, corr_max=0.01,
                              hold_s=0.1, stiff=1.0, name="c_level"), lane="L", after=after),
        Step("c_aimJ", FH.JointPath("L", tb(aim_knots), T=float(ENV("JS_CAT", "1.8")), hold_s=0.1, stiff={"L_arm": 1.0}, claims=("L_arm",),
                                    name="c_aimJ"), lane="L", after="c_level"),
        Step("c_aim", EP.CartPath("L", lambda c: [hole_c(c) + Z * C_UP], 0.5, point=tip, ki=6.0, corr_max=0.015,
                                  hold_s=0.3, stiff=1.0, name="c_aim"), lane="L", after="c_aimJ"),
        Step("c_firm", Firm("c_firm"), lane="aux9", after="c_aimJ"),
        Step("c_push", EP.CartPath("L", push, float(ENV("JS_CPT", "1.5")), point=tip, ki=float(ENV("JS_CKI", "3")),
                                   corr_max=float(ENV("JS_CCM", "0.02")), hold_s=0.3, stiff=1.0, name="c_push",
                                   until=lambda c: hole_c(c)[2] - straw_tip(c)[2] >= C_STOP),
             lane="L", after="c_aim"),
        Step("c_lopen", SetFlag("b_open"), lane="aux5", after="c_push"),
        Step("c_lout", EP.CartPath("L", l_out, 0.6, point=gL_pt, ki=0.0, corr_max=0.0, stiff=1.0, name="c_lout"), lane="L",
             after="c_lopen", when=EP.released("b")),
        Step("L_home", JH.JointHome("L", scene=("box",)), lane="L", after="c_lout"),
    ]
    return st, "L_home"



# ---- stage E: after the L pierce the straw stands in the hole; L goes back to the box, the RIGHT hand takes the
# standing straw with a pad pinch (thumb vs index + middle stacked along the tube) and pushes it in along its axis ----
E_Z = float(ENV("JS_EZ", "0.042"))        # m: R pinch centre above the point
E_CL = float(ENV("JS_ECL", "0.030"))      # m: extra aperture on the approach
E_BACK = float(ENV("JS_EBACK", "0.035"))  # m: pre-pose back along the fingers
E_F = float(ENV("JS_EF", "8"))            # N per side
E_IN = float(ENV("JS_EIN", "0.023"))      # m: push depth of the point below the box top


class PadTri:
    """Pad pinch (thumb pad vs index + middle pads, EP.EdgeGrip) with TipShape's fields: the straw crosses the pads
    along v = d x u."""
    fingers = 2

    def __init__(self, ctx, side, w):
        self.g = EP.EdgeGrip(ctx, side, fingers=2, flat=ENV("JS_EFLAT", "0") == "1")
        self.w = float(w)
        cl, ul, al = self.g.shape.frame(self.w)
        self.c, self.u, self.d = np.asarray(cl, float), np.asarray(ul, float), np.asarray(al, float)
        self.v = np.cross(self.d, self.u)

    def q(self, w):
        return self.g.q(max(float(w), 0.002))


def tri_shape(ctx):
    if "padtri" not in ctx.blackboard:
        ctx.blackboard["padtri"] = PadTri(ctx, "R", 2 * C(ctx, "box_straw")["r_out"])
    return ctx.blackboard["padtri"]


def tri_pt(c):
    sh = tri_shape(c)
    k = c.kin
    k.sync(c.obs["mj_qpos"])
    W = k.wrist("R")
    return np.asarray(W.p, float) + np.asarray(W.R, float) @ sh.c


def tri_d(c):
    sh = tri_shape(c)
    k = c.kin
    k.sync(c.obs["mj_qpos"])
    return np.asarray(k.wrist("R").R, float) @ sh.d


def re_plan(c):
    bb = c.blackboard
    if "re" in bb:
        return bb["re"]
    import geo
    from hoigenbench.skills.reach import commanded
    sh = tri_shape(c)
    a = straw_axis(c)
    cw = straw_axis_pt(c, E_Z)
    qo = sh.q(sh.w + E_CL)
    ko = FH.keep_outs(c, "R", table=True, other_arm=False)
    seed = commanded(c, FH.arm_names(c.info, "R"))
    flip = float(ENV("JS_EFLIP", "1"))
    best = None
    for yaw in (float(v) for v in ENV("JS_EYAW", "-70,-55,-40,-25").split(",")):
        for pit in (float(v) for v in ENV("JS_EPIT", "0").split(",")):
            d0 = np.array([math.sin(math.radians(yaw)) * math.cos(math.radians(pit)),
                           math.cos(math.radians(yaw)) * math.cos(math.radians(pit)), -math.sin(math.radians(pit))])
            d = FH.unit(d0 - float(d0 @ a) * a)
            R = FH.frame(sh.v, -a * flip, sh.d, d)
            P = Pose(cw - R @ sh.c, R)
            s1 = FH.solve(c, "R", Pose(P.p - d * E_BACK, P.R), qo, ko, seed=seed, iters=300, restarts=4)
            s2 = FH.solve(c, "R", P, qo, ko, seed=FH.arm_q(s1, "R", qo), iters=200, restarts=False)
            s3 = FH.solve(c, "R", Pose(P.p - a * (E_IN - 0.004), P.R), qo, ko, seed=FH.arm_q(s2, "R", qo), iters=200, restarts=False)
            er = max(s_.summary()["pos_err_final_mm"] for s_ in (s1, s2, s3))
            mg = min(s_.summary()["min_margin_deg"] or 0 for s_ in (s1, s2, s3))
            k = c.kin
            cls = []
            for s_ in (s2, s3):
                k.set_commanded(FH.arm_q(s_, "R", sh.q(sh.w)))
                k._fk()
                k.mj.mj_kinematics(k.m, k.d)
                cls.append(geo.clear(k, c, C, box_pose, prefixes=("RightHand", "RightForeArm")))
            u_w = R @ sh.u
            print(f"E tri yaw {yaw:.0f} pit {pit:.0f} err {er:.1f} margin {mg} box clear grip {cls[0][0]*1e3:.1f} {cls[0][1]} "
                  f"pushed {cls[1][0]*1e3:.1f} {cls[1][1]} u {np.round(u_w, 2).tolist()}", flush=True)
            c.kin.sync(c.obs["mj_qpos"])
            sc_ = er - 0.2 * min(mg, 10) + (5.0 if cls[0][0] < 0.003 else 0.0) + (3.0 if cls[1][0] < 0.002 else 0.0)
            if best is None or sc_ < best[0]:
                best = (sc_, yaw, [FH.arm_q(s1, "R", qo), FH.arm_q(s2, "R", qo)], d, pit)
    c.mark(skill="e_rreach", event="yaw", yaw=best[1], pit=best[4])
    bb["re"] = dict(knots=best[2][:1], d=best[3])
    return bb["re"]


class PushLevel(EP.CartPath):
    """Push the point down while turning the hand (about the point) so the straw comes upright."""
    def start(self, ctx):
        a = straw_axis(ctx)
        ax = np.cross(a, Z)
        n = float(np.linalg.norm(ax))
        ang = min(math.asin(min(1.0, n)), math.radians(25.0)) * float(ENV("JS_ELEVK", "1.0"))
        self.turn = ((ax / n if n > 1e-6 else X), ang, straw_tip)
        ctx.mark(skill=self.name, event="tilt", deg=round(math.degrees(ang), 2))
        super().start(ctx)


def lbox2_plan(ctx):
    bb = ctx.blackboard
    if "lbox2" not in bb:
        bb.pop("lbox", None)
        bb["lbox2"] = lbox_plan(ctx)
    return bb["lbox2"]


class DumpCmd(Skill):
    """DEV: write the command arrays at the times in JS_DUMP (same list as the dev runner's --save-at) for a resumed run."""
    name = "dumpcmd"

    def __init__(self, ts, d):
        self.ts, self.d, self.claims, self.timeout_s = sorted(ts), d, (), 1e3

    def start(self, ctx):
        pass

    def step(self, ctx):
        while self.ts and ctx.t >= self.ts[0] - 1e-6:
            t = self.ts.pop(0)
            np.savez(os.path.join(self.d, f"cmd_{t:.2f}.npz"), targets=ctx.cmd.targets, stiffness=ctx.cmd.stiffness, grip=ctx.cmd.grip)
        return Status.RUNNING if self.ts else Status.DONE


class RestoreCmd(Skill):
    name = "restorecmd"

    def __init__(self, path):
        self.path, self.claims, self.timeout_s = path, (), 1.0

    def start(self, ctx):
        z = np.load(self.path)
        ctx.cmd.targets[:] = z["targets"]
        ctx.cmd.stiffness[:] = z["stiffness"]
        ctx.cmd.grip[:] = z["grip"]

    def step(self, ctx):
        return Status.DONE


def steps_E(after, resume=None):
    """after: the L pierce step (the L pinch "b" still holds the straw, its point in the hole). resume: DEV, a cmd dump."""
    from _lib import flatpick as FK
    from _lib import jointhome as JH
    tip = straw_tip
    gL_pt = tips_mid("L")
    kw = dict(effort=1.0, e_rest=0.3, F_goal=E_F, v_close=float(ENV("JS_EVC", "0.02")), T_open=0.4)

    class _P(EP.PinchHold):
        def start(self, c):
            sh = tri_shape(c)
            self.grip = sh
            self.w_open, self.w_min, self.w_release = sh.w + E_CL, max(0.002, sh.w - float(ENV("JS_EWMIN", "0.013"))), sh.w + E_CL
            super().start(c)

    def push(c):
        h = hole_c(c)
        p = tip(c)
        dz = max(0.0, p[2] - (h[2] - E_IN))
        if ENV("JS_EPAX", "0") == "1":
            return [p - straw_axis(c) * dz]
        return [np.array([h[0], h[1], h[2] - E_IN])]

    def r_out(c):
        return [tri_pt(c) - tri_d(c) * 0.04 + Z * 0.01]

    def l_away(c):
        return [gL_pt(c) + np.array([float(v) for v in ENV("JS_ELAWAY", "-0.07,-0.02,0.01").split(",")])]

    def lout(c):
        b = lbox2_plan(c)
        ch = FH.chain(c, "L", [b["pre"]], [b["q_open"]], b["ko"])
        return [x[0] for x in ch]
    st = []
    if resume:
        st += [Step("e_restore", RestoreCmd(resume), lane="aux0"),
               Step("e_lh", FH.JointPath("L", lambda c: [{n: v for n, v in keep_fn("L")(c)[0].items() if n in set(FH.hand_names(c.info, "L"))}],
                                         T=0.05, efforts=EFF("L"), hold_s=60.0, claims=("L_hand",), name="e_lh", timeout_s=70.0),
                    lane="LH", after="e_restore", until=flag("b_open")),
               Step("e_lh_open", FK.LazyHandTo("L", lambda c: c.blackboard["gL"].qd(2 * C(c, "box_straw")["r_out"] + R_TH + R_IX + B_CL),
                                               T=0.4, name="e_lh_open"), lane="LH", after="e_lh"),
               Step("e_lh_rel", SetFlag("b_released"), lane="aux1", after="e_lh_open")]
        after = "e_restore"
    st += [
        Step("e_lhold", EP.CartPath("L", lambda c: [gL_pt(c)], 0.2, point=gL_pt, ki=2.0, corr_max=0.01, hold_s=30.0, stiff=1.0,
                                    until=EP.released("b"), name="e_lhold"), lane="L", after=after),
        # R takes the straw above the L pinch
        Step("e_rreach", FH.JointPath("R", tb(lambda c: re_plan(c)["knots"]), T=float(ENV("JS_ERT", "1.6")), hold_s=0.05,
                                      stiff={"R_arm": 1.0}, name="e_rreach"), lane="R", after=after),
        Step("e_rtrim", EP.CartPath("R", lambda c: [straw_axis_pt(c, E_Z)], float(ENV("JS_ETT", "0.8")), point=tri_pt, ki=4.0,
                                    corr_max=0.02, hold_s=0.15, stiff=1.0, name="e_rtrim"), lane="R", after="e_rreach"),
        Step("e_rpinch", _P("R", None, "box_straw", "e", **kw), lane="RH", after="e_rtrim"),
        Step("e_rkeep", EP.CartPath("R", lambda c: [tri_pt(c)], 0.2, point=tri_pt, ki=2.0, corr_max=0.01, hold_s=8.0, stiff=1.0,
                                    until=lambda c: EP.held("e")(c) and flag("L_out")(c) and (ENV("JS_ENOL") == "1" or lbox_touch(c)), name="e_rkeep"),
             lane="R", after="e_rtrim"),
        # L lets go once R holds, and goes back to the box
        Step("e_lopen", SetFlag("b_open"), lane="aux5", after=after, when=EP.held("e")),
        Step("e_laway", EP.CartPath("L", l_away, 0.7, point=gL_pt, ki=0.0, corr_max=0.0, stiff=1.0, name="e_laway"), lane="L",
             after="e_lhold"),
        Step("e_loutf", SetFlag("L_out"), lane="aux6", after="e_laway"),
        Step("e_lreach", FH.JointPath("L", tb(lambda c: keep_fn("L")(c) if ENV("JS_ELSKIP") == "1" else lbox2_plan(c)["knots"][1:]), T=float(ENV("JS_ELT", "1.4")), hold_s=0.1,
                                      name="e_lreach"), lane="L", after="e_laway"),
        Step("e_lclose", FK.LazyHandTo("L", lambda c: lbox2_plan(c)["sh"].q(lbox2_plan(c)["BY"] - LB_SQ), T=0.8,
                                       efforts=EFF("L"), until=lbox_touch, name="e_lclose"), lane="L", after="e_lreach"),
        Step("e_lkeep", FH.JointPath("L", keep_fn("L"), T=0.1, efforts=EFF("L"), hold_s=60.0, name="e_lkeep",
                                     timeout_s=70.0), lane="L", after="e_lclose", until=flag("e_done")),
        Step("e_lbopen", FK.LazyHandTo("L", lambda c: lbox2_plan(c)["q_open"], T=0.4, name="e_lbopen"), lane="L", after="e_lkeep"),
        Step("e_lout", FH.JointPath("L", lout, T=0.6, name="e_lout"), lane="L", after="e_lbopen"),
        Step("L_home", JH.JointHome("L", scene=("box",)), lane="L", after="e_lout"),
        Step("e_push", PushLevel("R", push, float(ENV("JS_EPT", "1.4")), point=tip, ki=float(ENV("JS_EKI", "3")),
                                 corr_max=float(ENV("JS_ECM", "0.02")), hold_s=0.3, stiff=1.0, name="e_push"), lane="R", after="e_rkeep"),
        Step("e_open", SetFlag("e_open"), lane="aux7", after="e_push"),
        Step("e_rout", EP.CartPath("R", r_out, 0.5, point=tri_pt, ki=0.0, corr_max=0.0, stiff=1.0, name="e_rout"), lane="R",
             after="e_open", when=EP.released("e")),
        Step("e_done", SetFlag("e_done"), lane="aux8", after="e_rout"),
        Step("R_home", JH.JointHome("R", scene=("box",)), lane="R", after="e_rout"),
    ]
    return st, "R_home"


# ---- stage P: the L pinch stays on the straw as a guide; the RIGHT index pad presses the straw's top end along the
# MEASURED axis (force-limited admittance) until the point is >= P_IN below the box top; then both let go and go home ----
P_IN = float(ENV("JS_PIN", "0.0235"))     # m: stop depth of the point below the box top
P_F0 = float(ENV("JS_PF0", "3.0"))        # N: press force limit at the start
P_F1 = float(ENV("JS_PF1", "13.0"))        # N: largest press force limit
P_FR = float(ENV("JS_PFR", "4.0"))        # N/s: ramp of the limit while the straw does not move
P_V = float(ENV("JS_PV", "0.03"))         # m/s: fingertip speed along the axis at zero force
P_LF = float(ENV("JS_PLF", "1.5"))        # N per side: the L pinch as a guide


def point_q(ctx, side):
    v = {"thumb_cmc_flex": 0.5, "thumb_cmc_abd": 0.1, "thumb_cmc_opp": 0.7, "thumb_mcp_flex": 0.4, "thumb_ip_flex": 0.5,
         "index_mcp_abd": 0.0, "index_mcp_flex": float(ENV("JS_PMCP", "0.15")), "index_curl": float(ENV("JS_PCURL", "0.25")),
         "middle_mcp_abd": 0.0, "middle_mcp_flex": 1.35, "middle_curl": 1.7, "ring_cmc_flex": 0.0, "ring_mcp_abd": 0.0,
         "ring_mcp_flex": 1.35, "ring_curl": 1.7, "little_cmc_flex": 0.0, "little_mcp_abd": 0.0, "little_mcp_flex": 1.35,
         "little_curl": 1.7}
    return {f"{side}_{k_}": x for k_, x in v.items()}


def pad_w(ctx, side="R", cmd=None):
    """Measured (or commanded-posture) index pad: world point, outward pad normal, distal direction."""
    k, SN = ctx.kin, FH.SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"])
    if cmd is not None:
        k.set_commanded(cmd)
        k._fk()
    k.mj.mj_kinematics(k.m, k.d)
    pad = np.asarray(k.body_pose(f"{SN}HandIndex4_pad").p, float).copy()
    gi, h = _END.get((side, 1)) or (ends(k, side), _END[(side, 1)])[1]
    c, ax = k.d.geom_xpos[gi].copy(), k.d.geom_xmat[gi].reshape(3, 3)[:, 2] * (1.0 if h > 0 else -1.0)
    n = pad - c
    n = n - ax * float(n @ ax)
    r = float(k.m.geom_size[gi][0])
    nn = float(np.linalg.norm(n))
    n = n / nn if nn > 1e-5 else None
    W = k.wrist(side)
    Wp, WR = np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()
    if cmd is not None:
        k.sync(ctx.obs["mj_qpos"])
    return pad, n, ax.copy(), c, r, Wp, WR


def straw_top(ctx):
    return straw_axis_pt(ctx, C(ctx, "box_straw")["length_collapsed"] + ext(ctx))


def depth_in(ctx):
    return float(hole_c(ctx)[2] - straw_tip(ctx)[2])


def rp_plan(c):
    """R pre-pose: the index pad 25 mm above the straw's top on its axis, pad facing down the axis, the finger across it."""
    bb = c.blackboard
    if "rp" in bb:
        return bb["rp"]
    hq = point_q(c, "R")
    pad, n, ax, cc, r, Wp, WR = pad_w(c, "R", cmd=hq)
    pl, nl, al = WR.T @ (pad - Wp), WR.T @ n, WR.T @ ax
    print(f"P pad geom: pad-capsule axis dist {np.linalg.norm((pad - cc) - ax * ((pad - cc) @ ax)) * 1e3:.1f} mm r {r * 1e3:.1f} "
          f"nl {np.round(nl, 2).tolist()} al {np.round(al, 2).tolist()}", flush=True)
    a, T = straw_axis(c), straw_top(c)
    ko = keep(c, "R")
    from hoigenbench.skills.reach import commanded
    seed = commanded(c, FH.arm_names(c.info, "R"))
    best = None
    for yaw in (float(v) for v in ENV("JS_PYAW", "180,150,120,90").split(",")):
        f = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
        f = FH.unit(f - a * float(f @ a))
        for roll in (float(v) for v in ENV("JS_PROLL", "0").split(",")):
            Rw = FH.rot_about(f, math.radians(roll)) @ FH.frame(nl, -a, al, f)
            poses = [Pose(T + a * h_ - Rw @ pl, Rw) for h_ in (0.03, 0.0, -0.07)]
            ch = FH.chain(c, "R", poses, [hq] * 3, ko, seed=seed, iters=200)
            er = [x[1].summary()["pos_err_final_mm"] for x in ch]
            mg = min(x[1].summary()["min_margin_deg"] or 0 for x in ch)
            print(f"P reach yaw {yaw:.0f} roll {roll:.0f} errs {np.round(er, 1).tolist()} margin {mg}", flush=True)
            sc_ = max(er) - 0.2 * min(mg, 10)
            if best is None or sc_ < best[0]:
                best = (sc_, yaw, ch)
    c.mark(skill="p_reach", event="plan", yaw=best[1], top=np.round(T, 4).tolist())
    an = set(FH.arm_names(c.info, "R")) | set(hq)
    bb["rp"] = {"knots": [{k_: v for k_, v in best[2][0][0].items() if k_ in an}], "hq": hq}
    return bb["rp"]


class TopPress(EP.CartPath):
    """Admittance press of a fingertip pad on the straw's top end: each tick the commanded wrist moves by
    k_lat x (lateral error of the pad from the measured top) - axis x v (1 - F / F_lim); F_lim ramps F0 -> F1 while the
    measured depth does not grow. Logs depth vs force every 0.1 s."""
    name = "top_press"

    def __init__(self, side, T_max=8.0, name="p_press"):
        super().__init__(side, None, T_max, name=name, stiff=1.0, timeout_s=T_max + 1.0)
        self.claims = (f"{side}_arm", f"{side}_hand")

    def start(self, ctx):
        from hoigenbench.skills.reach import ArmDriver, commanded
        from hoigenbench.skills.kin import ARM
        ArmDriver.of(ctx, self.side).claim(self)
        self.names = [f"{self.side}_{j}" for j in ARM[2:]]
        self.qc = commanded(ctx, self.names)
        self.p0, self.R0 = self._fk_cmd(ctx)
        self.goal = self.p0.copy()
        self.hq = point_q(ctx, self.side)
        self.d_prev, self.brk = depth_in(ctx), 0
        self.t0, self.tl, self.Flim, self.Ff, self.d_best, self.t_prog = ctx.t, ctx.t, P_F0, 0.0, depth_in(ctx), ctx.t
        self.box0 = box_pose(ctx)[0].copy()
        ctx.mark(skill=self.name, event="start", depth_mm=round(self.d_best * 1e3, 1))

    def step(self, ctx):
        from hoigenbench.skills.reach import ArmDriver, write
        from hoigenbench.skills.kin import rotvec
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        dt = ctx.dt
        a, T = straw_axis(ctx), straw_top(ctx)
        pad = pad_w(ctx, self.side)[0]
        e = T - pad
        lat = e - a * float(e @ a)
        F = FH.link_force(ctx, self.side, ("box_straw", "box_straw_inner"))
        self.Ff += 0.3 * (F - self.Ff)
        d = depth_in(ctx)
        if d > self.d_best + 0.0005:
            self.d_best, self.t_prog = d, ctx.t
        elif ctx.t - self.t_prog > 0.3 and self.Ff > 0.6 * self.Flim:
            self.Flim = min(P_F1, self.Flim + P_FR * dt)
        v_ax = P_V * float(np.clip((self.Flim - self.Ff) / self.Flim, -1.0, 1.0))
        # lead of the commanded wrist over the measured one along the press direction (the arm's wind-up)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        pm = np.asarray(k.wrist(self.side).p, float).copy()
        pc, _ = self._fk_cmd(ctx)
        lead = float((pc - pm) @ (-a))
        if d - self.d_prev > float(ENV("JS_PBRK", "0.0006")) and d > 0.006:   # breakthrough: drop the wind-up
            self.goal = self.goal + a * max(0.0, lead - 0.002)
            self.Flim = float(ENV("JS_PF2", "3.0"))
            self.brk += 1
            lead = min(lead, 0.002)
        self.d_prev = d
        dl = (float(ENV("JS_PKL", "6")) if F < 0.15 else 0.0) * dt * lat
        nl = float(np.linalg.norm(dl))
        if nl > 0.03 * dt:
            dl *= 0.03 * dt / nl
        self.goal = self.goal + dl - a * v_ax * dt
        for _ in range(2):
            p, R = self._fk_cmd(ctx)
            dp = self.goal - p
            dR = rotvec(self.R0 @ R.T)
            if float(np.linalg.norm(dp)) < 1e-4 and float(np.linalg.norm(dR)) < 1e-3:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, dR, joints=self.names, w_rot=self.w_rot)
            for n_, v in dq.items():
                self.qc[n_] += float(np.clip(v, -self.dq_max, self.dq_max))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        write(ctx, self.qc)
        write(ctx, self.hq)
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        EP.grip_effort(ctx, self.side, 1.0, ("index",), 0.3)
        if ctx.t >= self.tl:
            self.tl += 0.1
            bp, bR = box_pose(ctx)
            print(f"P {ctx.t:.2f} depth {d * 1e3:.1f} F {F:.2f} Ff {self.Ff:.2f} lim {self.Flim:.1f} ext {ext(ctx) * 1e3:.1f} "
                  f"tilt {math.degrees(math.acos(min(1.0, a[2]))):.1f} lat {np.linalg.norm(lat) * 1e3:.1f} gap {float(e @ a) * 1e3:.1f} "
                  f"ax {np.round((straw_axis_pt(ctx, 0.0) + a * ((hole_c(ctx)[2] - straw_tip(ctx)[2]) / max(a[2], 0.2)) - hole_c(ctx))[:2] * 1e3, 1).tolist()} box {np.linalg.norm(bp - self.box0) * 1e3:.1f} btilt {math.degrees(math.acos(min(1.0, bR[2, 2]))):.1f} "
                  f"L {FH.link_force(ctx, 'L', ('box_straw', 'box_straw_inner')):.1f} Lbox {FH.link_force(ctx, 'L', 'box'):.1f} "
                  f"Rbox {FH.link_force(ctx, 'R', 'box'):.1f} lead {lead * 1e3:.1f} brk {self.brk}", flush=True)
        if d >= P_IN:
            ctx.mark(skill=self.name, event="in", depth_mm=round(d * 1e3, 1), F=round(self.Ff, 2), lim=round(self.Flim, 1))
            return Status.DONE
        if ctx.t - self.t0 >= self.T:
            ctx.mark(skill=self.name, event="timeout", depth_mm=round(d * 1e3, 1), F=round(self.Ff, 2))
            return Status.DONE
        return Status.RUNNING


class ResumePinch(EP.PinchHold):
    """DEV (resume): the L pinch "b" re-created in its hold phase at the aperture of the restored command."""

    def start(self, ctx):
        from hoigenbench.skills.reach import commanded
        g = ctx.blackboard["gL"]
        self.grip = g
        d_ = 2 * C(ctx, "box_straw")["r_out"] + R_TH + R_IX
        self.w_open, self.w_min = g.w_of(d_ + B_CL), g.w_of(d_ - float(ENV("JS_BWMIN", "0.012")))
        self.w_release = self.w_open
        super().start(ctx)
        n = [x for x in FH.hand_names(ctx.info, "L") if "index" in x or "thumb" in x]
        q0 = commanded(ctx, n)
        ws = np.linspace(self.w_min, self.w_open, 80)
        self.w = float(min(ws, key=lambda w: sum((g.q(w).get(x, q0[x]) - q0[x]) ** 2 for x in n)))
        self.phase = "hold"
        ctx.mark(skill="b_resume", event="w", w=round(self.w, 4))


def steps_P(after, resume=None, pinch_b=None):
    from _lib import jointhome as JH
    gL_pt = tips_mid("L")
    padR = lambda c: pad_w(c, "R")[0]  # noqa: E731
    st = []
    if resume:
        pinch_b = ResumePinch("L", None, "box_straw", "b", F_goal=B_F, v_close=0.02, T_open=0.4, effort=1.0, e_rest=0.3)
        st += [Step("e_restore", RestoreCmd(resume), lane="aux0"),
               Step("b_lpinch", pinch_b, lane="LH", after="e_restore")]
        after = "e_restore"

    class Soft(SetFlag):
        def start(self, ctx):
            pinch_b.F_goal = P_LF
            super().start(ctx)

    def r_up(c):
        return [padR(c) + straw_axis(c) * 0.035]

    def l_out(c):
        return [gL_pt(c) + np.array([-0.05, -0.03, 0.02])]
    def l_shift(c):
        """Centre the straw's AXIS on the hole (the pierce centred the POINT, which sits on the tube's wall: the 5 mm tube
        then does not fit the 7 mm hole, its bevel rides on the hole's edge)."""
        a, p, h = straw_axis(c), straw_axis_pt(c, 0.0), hole_c(c)
        q = p + a * ((h[2] - p[2]) / max(a[2], 0.2))
        d = (h - q) * float(ENV("JS_PSH", "0.0"))
        d[2] = 0.0
        c.mark(skill="p_lshift", event="shift", d_mm=np.round(d * 1e3, 2).tolist())
        return [gL_pt(c) + d]
    st += [
        Step("p_lshift", EP.CartPath("L", l_shift, 0.6, point=gL_pt, ki=3.0, corr_max=0.01, hold_s=0.1, stiff=1.0, name="p_lshift"),
             lane="L", after=after),
        Step("p_lhold", EP.CartPath("L", lambda c: [gL_pt(c)], 0.2, point=gL_pt, ki=2.0, corr_max=0.01, hold_s=30.0, stiff=1.0,
                                    until=flag("p_in"), name="p_lhold"), lane="L", after="p_lshift"),
        Step("p_rreach", FH.JointPath("R", tb(lambda c: rp_plan(c)["knots"]), T=float(ENV("JS_PRT", "1.6")), hold_s=0.05,
                                      stiff={"R_arm": 1.0}, name="p_rreach"), lane="R", after=after),
        Step("p_rtrim", EP.CartPath("R", lambda c: [straw_top(c) + straw_axis(c) * 0.006], 0.6, point=padR, ki=4.0,
                                    corr_max=0.02, hold_s=0.1, stiff=1.0, name="p_rtrim"), lane="R", after="p_rreach"),
        Step("p_soft", Soft("p_soft"), lane="aux5", after="p_rtrim"),
        Step("p_press", TopPress("R", T_max=float(ENV("JS_PTMAX", "8"))), lane="R", after="p_rtrim"),
        Step("p_in", SetFlag("p_in"), lane="aux6", after="p_press"),
        Step("p_rup", EP.CartPath("R", r_up, 0.5, point=padR, ki=0.0, corr_max=0.0, stiff=1.0, name="p_rup"), lane="R",
             after="p_press"),
        Step("R_home", JH.JointHome("R", scene=("box",)), lane="R", after="p_rup"),
        Step("p_lopen", SetFlag("b_open"), lane="aux7", after="p_lhold"),
        Step("p_lout", EP.CartPath("L", l_out, 0.6, point=gL_pt, ki=0.0, corr_max=0.0, stiff=1.0, name="p_lout"), lane="L",
             after="p_lopen", when=EP.released("b")),
        Step("L_home", JH.JointHome("L", scene=("box",)), lane="L", after="p_lout"),
        Step("p_done", SetFlag("p_done"), lane="aux8", after="L_home", when=lambda c: True),
    ]
    return st, "L_home"


class Watch(Skill):
    """Dev log: straw point / axis / slide, R tips vs the straw, pad forces, box contacts per link."""
    name = "watch"

    def __init__(self, T, dt=0.1):
        self.T, self.dt, self.claims, self.timeout_s = float(T), float(dt), (), float(T) + 2.0

    def start(self, ctx):
        self.t0, self.tn = ctx.t, ctx.t

    def step(self, ctx):
        if ctx.t >= self.tn:
            self.tn += self.dt
            p, R = straw_pose(ctx)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))
            out = []
            for side in ("R", "L"):
                hf = EP.hand_forces(ctx, side, "box_straw")
                hf.update({k + "*": v for k, v in EP.hand_forces(ctx, side, "box_straw_inner").items()})
                hb = EP.hand_forces(ctx, side, "box")
                fs = {k.replace("RightHand", "").replace("LeftHand", ""): round(v, 1) for k, v in hf.items() if v > 0.2}
                fb = {k.replace("RightHand", "").replace("LeftHand", ""): round(v, 1) for k, v in hb.items() if v > 0.2}
                if fs or fb:
                    out.append(f"{side} straw {fs} box {fb}")
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k.mj.mj_kinematics(k.m, k.d)
            tt = [v.copy() for v in ends(k, "R")]
            a = straw_axis_pt(ctx, A_Z)
            out.insert(0, f"th {np.round((np.asarray(tt[0]) - a) * 1e3, 1).tolist()} ix {np.round((np.asarray(tt[1]) - a) * 1e3, 1).tolist()}")
            print(f"W {ctx.t:.2f} tip {np.round(p * 1e3, 1).tolist()} tilt {tilt:.1f} ext {ext(ctx) * 1e3:.1f} "
                  f"hole {np.round((p - hole_c(ctx)) * 1e3, 1).tolist()} | " + " | ".join(out), flush=True)
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def flag(key):
    return lambda ctx: bool(ctx.blackboard.get(key))


class SetFlag(Skill):
    name = "flag"

    def __init__(self, key):
        self.key, self.claims, self.timeout_s = key, (), 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def keep(ctx, side):
    return FH.keep_outs(ctx, side, table=True)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        if ENV("JS_PROBE") == "stub":
            probe_stub(ctx, keep(ctx, "R"))
            return Plan(Step("rest", Rest(0.05), lane="watch"))
        if ENV("JS_PROBE_FILE"):
            exec(compile(open(ENV("JS_PROBE_FILE")).read(), ENV("JS_PROBE_FILE"), "exec"), dict(globals(), ctx=ctx))
            return Plan(Step("rest", Rest(0.05), lane="watch"))
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        g = Grip(ctx, "R")
        stg = ENV("JS_STAGE", "LABC")
        steps, last = [], None
        if "L" in stg:
            lbox_plan(ctx)
            steps += steps_L("L_free")
            last = "L_box_close"
        if "A" in stg:
            sa, last = steps_A(ctx, g, keep(ctx, "R"))
            if "L" in stg:
                sa[0].after = "L_box_close"
            steps += sa
        if "B" in stg:
            ctx.blackboard["gL"] = Grip(ctx, "L")
            ctx.blackboard["gL"].qd(2 * C(ctx, "box_straw")["r_out"] + R_TH + R_IX)
            sb, last = steps_B("a_draw")
            for st_ in sb:
                if st_.name == "b_lpinch" and ENV("JS_BTRI", "0") == "1":
                    sk = st_.skill
                    sk_start = sk.start

                    def _st(c, sk=sk, sk_start=sk_start):
                        lb_plan(c)
                        sk.grip = c.blackboard["tgrip"]
                        w0 = sk.grip.sh.w
                        sk.w_open, sk.w_min, sk.w_release = w0 + B_CL, w0 - float(ENV("JS_BWMIN", "0.012")), w0 + B_CL
                        return sk_start(c)
                    sk.start = _st
                elif st_.name == "b_lpinch":
                    st_.skill.grip = ctx.blackboard["gL"]
                    g_ = ctx.blackboard["gL"]
                    d_ = 2 * C(ctx, "box_straw")["r_out"] + R_TH + R_IX
                    st_.skill.w_open, st_.skill.w_min = g_.w_of(d_ + B_CL), g_.w_of(d_ - float(ENV("JS_BWMIN", "0.012")))
            steps += sb
        if "C" in stg and "B" not in stg and ENV("JS_RC") == "1":      # DEV: resume before stage C (after b_rout)
            ctx.blackboard["gL"] = Grip(ctx, "L")
            pb = ResumePinch("L", None, "box_straw", "b", F_goal=B_F, v_close=0.02, T_open=0.4, effort=1.0, e_rest=0.3)
            steps += [Step("e_restore", RestoreCmd(ENV("JS_RESUME")), lane="aux0"),
                      Step("b_lpinch", pb, lane="LH", after="e_restore")]
            sc_, last = steps_C("e_restore")
            steps += sc_
        elif "C" in stg:
            sc_, last = steps_C("b_rout")
            if ENV("JS_CLEVEL", "1") != "1":
                sc_ = [x for x in sc_ if x.name != "c_level"]
                for x in sc_:
                    if x.after == "c_level":
                        x.after = "b_rout"
            for st_ in steps:
                if st_.name == "b_lkeep":
                    st_.until = None
                    st_.skill.until = flag("b_pulled")
            steps += sc_
        if "P" in stg:
            if "C" in stg:
                steps = [x for x in steps if x.name not in ("R_home", "L_home", "c_lopen", "c_lout")]
                pb = next(x.skill for x in steps if x.name == "b_lpinch")
                se, last = steps_P("c_push", pinch_b=pb)
            elif ENV("JS_RC") == "1":      # DEV: resume before stage C (after b_rout)
                ctx.blackboard["gL"] = Grip(ctx, "L")
                pb = ResumePinch("L", None, "box_straw", "b", F_goal=B_F, v_close=0.02, T_open=0.4, effort=1.0, e_rest=0.3)
                steps += [Step("e_restore", RestoreCmd(ENV("JS_RESUME")), lane="aux0"),
                          Step("b_lpinch", pb, lane="LH", after="e_restore")]
                steps += [x for x in steps_C("e_restore")[0] if x.name not in ("L_home", "c_lopen", "c_lout")]
                se, last = steps_P("c_push", pinch_b=pb)
            else:
                ctx.blackboard["gL"] = Grip(ctx, "L")
                se, last = steps_P(None, resume=ENV("JS_RESUME"))
            steps += se
        if "E" in stg:
            if "C" in stg:
                steps = [x for x in steps if x.name not in ("R_home", "L_home", "c_lopen", "c_lout")]
                se, last = steps_E("c_push")
            else:
                ctx.blackboard["gL"] = Grip(ctx, "L")
                se, last = steps_E(None, resume=ENV("JS_RESUME"))
            steps += se
        if ENV("JS_DUMP"):
            steps.append(Step("dump", DumpCmd([float(v) for v in ENV("JS_DUMP").split(",")], os.environ["HGB_ADL_LOG_DIR"]), lane="dump"))
        if ENV("JS_DBG"):
            steps.append(Step("watch", Watch(float(ENV("JS_DBG")), float(ENV("JS_DBGDT", "0.1"))), lane="dbg"))
        for x in steps:
            if x.name == "b_lpinch":
                ctx.blackboard["pinch_b"] = x.skill
        steps.append(Step("rest", Rest(0.5), lane="watch", after=last))
        return Plan(*steps)


FH.dump_log_hook(Policy)
