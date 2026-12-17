"""file_bill route "hand": the LEFT hand picks the bill with a key (lateral) pinch (index along the near edge
under the overhang, thumb on top: text step 2), lifts it and holds it up tilted (far edge up TH deg, turned PSI deg toward the
right hand); the RIGHT hand takes the far (now top) edge from above in the filing grip (PinchShape, thumb on the top face =
toward the person), the left lets go, and the right carries the hanging bill over the open drawer and lowers it into the
Bills folder (the rubric counts a handover). Why: the key pinch cannot file, the filing
pinch cannot pick. Poses: IK from the measured bill pose and scene constants; key_L_65.json = the key pinch's hand posture
(offline thumb search). FB_TUNE keys: h_th h_psi h_x h_y h_z dxl dxr d_in hov sq."""
import json, math, os
import numpy as np
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
from _lib import finehand as FH, pickplace as PP
from _lib.retrace import Retrace

L, R = "L", "R"
KEY = json.load(open(os.path.join(os.path.dirname(__file__), "key_L_65.json")))


def Rax(a, t):
    a = np.asarray(a, float) / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def steps(P, after):
    """Steps of the route; P = the plan module (constants, folder(), home_via(), T_()); `after` = the drawer-open step."""
    T_ = P.T_; BILL = P.BILL; bb = lambda c: c.blackboard
    TH, PSI = math.radians(T_("h_th", 80.0)), math.radians(T_("h_psi", 50.0))
    PC_H = np.array([T_("h_x", -0.12), T_("h_y", -0.12), T_("h_z", 0.98)])      # offline scan (boxed L IK and R grip IK both < 1 mm)
    DXL, DXR, D_IN, HOV, SQ = T_("dxl", -0.06), T_("dxr", 0.05), T_("d_in", 0.04), T_("hov", 0.06), T_("sq", 0.17)
    DEPR = T_("depr", 0.015)                      # m: the right pinch's centre from the bill's far edge (a1: 7 mm = fingertip only, lost)
    DEPL = T_("depl", 0.009)                      # m: the key pinch's centre from the bill's near edge (offline thumb search)
    c_loc, rad, l = (np.array(KEY[n]) for n in ("c", "u", "l"))
    lw = Rax([0, 0, 1], math.radians(4)) @ Rax([0, 1, 0], -math.radians(5)) @ np.array([1, 0, 0.0])   # index line: along the edge
    uw = np.array([0, 0, 1.0]); uw -= lw * (uw @ lw); uw /= np.linalg.norm(uw)
    Rp = np.stack([uw, lw, np.cross(uw, lw)], 1) @ np.stack([rad, l, np.cross(rad, l)], 1).T           # L wrist in the bill frame
    qo, qg = dict(KEY["qo"]), dict(KEY["qg"])

    def clipq(c, q):
        k = c.kin
        return {n: float(np.clip(v, k.alo[k.index[n]], k.ahi[k.index[n]])) for n, v in q.items()}

    def qs(c):                                    # key pinch squeezed: the thumb SQ of the open -> closed step past contact
        return clipq(c, {n: qg[n] + SQ * (qg[n] - qo[n]) for n in qg})

    def geo(c):
        lo, hi = (np.asarray(v, float) for v in c.info["constants"]["objects"][BILL]["aabb"])
        return lo, hi, 0.5 * (lo[2] + hi[2])

    def bill(c):
        o = c.scene.obj(BILL)
        return np.asarray(o.pos, float), np.asarray(o.R, float)

    def WL(c, p, Rb):
        lo, hi, zc = geo(c)
        cb = np.array([DXL, lo[1] + DEPL, zc])
        return Pose(p + Rb @ cb - Rb @ Rp @ c_loc, Rb @ Rp)

    def rshape(c):
        sh = PP.PinchShape.of(c, R)
        q5, q25 = sh.q(0.005, 2), sh.q(0.025, 2)
        return sh, sh.q(0.035, 2), clipq(c, {n: q5[n] + 0.4 * (q5[n] - q25[n]) for n in q5})

    def WR(c, p, Rb):
        lo, hi, zc = geo(c)
        cb = np.array([DXR, hi[1] - DEPR, zc])
        return PP._wrist_pose(rshape(c)[0], 0.005, p + Rb @ cb, -Rb[:, 2], -Rb[:, 1])

    def ik(c, side, poses, hqs, tag, ko=None):
        if ko is None:
            ko = c.kin.default_keep_outs(c.scene, side, grasp=(BILL,), cross_body=True, mounted="geom", containers="exact")
        out, seed, errs = [], None, []
        for G, hq in zip(poses, hqs):
            sol = FH.solve(c, side, G, hq, ko, seed=seed, iters=200, restarts=True)
            seed = FH.arm_q(sol, side, hq); out.append(seed); errs.append(round(1e3 * float(sol.pos_err_true_m), 1))
        c.kin.sync(c.obs["mj_qpos"])
        c.mark(skill="fb_hand", knot=tag, err_mm=errs)
        return out

    rec = Retrace(L, every_s=T_("rt_dt", 0.25), n_max=int(T_("rt_n", 9)), measured=bool(T_("rt_meas", 1)), lead=int(T_("rt_lead", 0)))      # the left way in, re-run backwards as its way home
    # the left elbow sits at the flank during the hold (shoulder adducted 0.5 rad, elbow 2.4): lowering from there lays
    # the forearm on the belly (340-440 N). So first swing the elbow OUT (abduct, the elbow still flexed), then extend it
    # beside the trunk, then retrace the way in (measured: abd +0.13..0.31, rot -0.85..-0.69 where the way in passed).
    L_OUT = P.TUNE.get("l_out", [{"shoulder_abd": 0.25, "shoulder_rot": -0.85, "clav_prot": 0.2, "elbow_flex": 2.25},
                                 {"shoulder_abd": 0.35, "shoulder_rot": -0.7, "elbow_flex": 1.4, "forearm_pron": -0.05, "wrist_flex": 0.9}])
    Rb_h = Rax([0, 0, 1], PSI) @ Rax([1, 0, 0], TH)

    def l_reach(c):
        p, Rb = bill(c); bb(c)["fb_bill0"] = (p.copy(), Rb.copy())
        G = WL(c, p, Rb)
        pre = Pose(G.p + Rb @ np.array([0.0, -0.05, -0.012]), G.R)
        ks = ik(c, L, [pre, G], [qo, qo], "l_reach", ko=FH.keep_outs(c, L, finger_table_m=0.001))
        bb(c)["fb_lq_pre"] = dict(ks[0])
        return ks

    def trunk_ko(c):
        """The first hold had the left elbow INSIDE the trunk (elbow x -0.014 at the spine's y, between the Spine1 and
        Spine2 collision shapes; the default body keep-out lets it through), which is what wedged every way home. A box
        over the trunk keeps the upper arm and forearm beside / in front of it."""
        tb = P.TUNE.get("tb", [0.0, -0.39, 0.85, 0.12, 0.10, 0.25, 0.01])
        if not tb:
            return None
        return FH.keep_outs(c, L, boxes=[(np.array(tb[0:3]), np.array(tb[3:6]), ("upper", "forearm"), float(tb[6]), "trunk_box")])

    def l_lift(c):
        """Lift the pinched bill straight off the desk edge first (it pivots ~12 deg in the pinch as it leaves the
        desk), so the carry can be planned from the bill as the hand REALLY holds it."""
        p, Rb = bb(c)["fb_bill0"]; q = qs(c); G = WL(c, p, Rb)
        bb(c)["fb_t_lc"] = c.t
        ks = ik(c, L, [Pose(G.p + np.array(P.TUNE.get("lift", (0.0, -0.03, 0.05)), float), G.R)], [q], "l_lift")
        bb(c)["fb_lq_carry"] = dict(ks[0])
        return ks

    def in_hand(c):
        """Measured bill pose in the left wrist frame (rotation, centre)."""
        k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d); W = k.wrist(L)
        p, Rb = bill(c); Wp, WRm = np.asarray(W.p, float), np.asarray(W.R, float)
        return WRm.T @ Rb, WRm.T @ (p - Wp), p, Rb

    def WLm(X, p, Rb):
        Rw = Rb @ X[0].T
        return Pose(p - Rw @ X[1], Rw)

    def l_carry(c):
        # the hold = the bill at (PC_H, Rb_h) with the bill-in-hand transform MEASURED after the lift (earlier plans
        # planned it from the flat bill: the pinch tilts the bill 51 deg on the desk edge, so the planned hold showed
        # it 33 deg steeper than planned and the right hand's grip was out of reach)
        X = in_hand(c); q = qs(c); p, Rb = X[2], X[3]
        bb(c)["fb_X"] = X
        dR = Rb_h @ Rb.T
        ang = math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]])
        mid = (Rax(ax, 0.5 * ang) @ Rb) if ang > 1e-3 else Rb
        c.mark(skill="fb_hand", bill_in_hand=np.round(X[1], 3).tolist(), turn_deg=round(math.degrees(ang), 1), tilt0_deg=round(math.degrees(math.acos(np.clip(Rb[2, 2], -1, 1))), 1))
        return ik(c, L, [WLm(X, 0.5 * (p + PC_H) + np.array(P.TUNE.get("lmid", (0.0, 0.0, 0.02)), float), mid), WLm(X, PC_H, Rb_h)], [q, q], "l_carry", ko=trunk_ko(c))

    def l_back(c):
        G = WLm(bb(c)["fb_X"], PC_H, Rb_h)
        return ik(c, L, [Pose(G.p - T_("lbk", 0.02) * Rb_h[:, 1] + np.array(P.TUNE.get("lbv", (-0.03, 0.01, -0.03)), float), G.R)], [qo], "l_back")

    def l_home(c):
        """Retreat + home as ONE joint path, the hand's way in reversed (off the bill's edge, the carry's middle knot, the
        reach's pre-pick knot beside the lap, the lap): a straight joint-space home from the handover posture swings the
        flexed forearm into the chest (Chest 266 N, wrist stuck at z 0.92)."""
        back = l_back(c)[0]
        init = c.info["init_targets"]
        home = {n: float(init[n] if isinstance(init, dict) else init[c.cmd.index[n]]) for n in back}
        arm = lambda q: {n: v for n, v in q.items() if n.split("_")[1] not in FH.FINGERS}
        mids = [dict(arm(bb(c)[k]), **qo) for k in P.TUNE.get("lh_way", ("fb_lq_carry", "fb_lq_pre"))]
        return [back] + mids + [home]

    def r_pre(c):
        G = WR(c, PC_H, Rb_h)
        pre = G.p + 0.07 * Rb_h[:, 1]
        # a straight joint path from the drawer swept the hanging thumb through the bill's upper corner (9.5 N, the
        # bill turned 30 deg in the left pinch, run f1): come in high from the right first
        k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d); W0 = np.asarray(k.wrist(R).p, float)
        via = Pose(pre + T_("rvia", 0.08) * Rb_h[:, 1], G.R)                       # above the bill's top edge, in its plane
        up = Pose(np.array([W0[0] - 0.03, W0[1] + 0.02, via.p[2]]), G.R)           # straight up beside the drawer first
        return ik(c, R, [up, via, Pose(pre, G.R)], [rshape(c)[1]] * 3, "r_pre")

    def r_in(c):
        p, Rb = bill(c)                                   # the bill as the left hand really holds it
        bb(c)["fb_billh"] = (p.copy(), Rb.copy())
        c.mark(skill="fb_hand", bill_at_handover=np.round(p, 3).tolist(), tilt_deg=round(math.degrees(math.acos(np.clip(Rb[2, 2], -1, 1))), 1))
        return ik(c, R, [WR(c, p, Rb)], [rshape(c)[1]], "r_in")

    def file_pose(c, d):
        lo, hi, zc = geo(c); mouth, _ = P.folder(c)
        return np.array([mouth[0], mouth[1], mouth[2] - d + 0.5 * float(hi[1] - lo[1])]), Rax([1, 0, 0], math.pi / 2)

    def r_carry(c):
        p, Rb = bb(c)["fb_billh"]; qc = rshape(c)[2]
        ph, Rf = file_pose(c, -HOV)
        mid = Rax([0, 0, 1], 0.5 * PSI) @ Rax([1, 0, 0], 0.5 * (TH + math.pi / 2))      # a1: a far mid knot was 97 mm off
        return ik(c, R, [WR(c, p + np.array([0.05, 0.0, 0.08]), mid), WR(c, ph, Rf)], [qc, qc], "r_carry")

    def r_down(c):
        # a2: the bill hangs ~15 deg / 33 mm off the planned in-hand pose (mouth 10 mm): re-plan from the MEASURED bill-in-hand
        k = c.kin; k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d); W = k.wrist(R)
        p, Rb = bill(c); Wp, WRm = np.asarray(W.p, float), np.asarray(W.R, float)
        out, qc = [], rshape(c)[2]
        for d in (-HOV, D_IN):
            pt, Rf = file_pose(c, d)
            Rw = Rf @ Rb.T @ WRm
            out.append(Pose(pt - Rw @ (WRm.T @ (p - Wp)), Rw))
        c.mark(skill="fb_hand", regrasp_off_mm=np.round(1e3 * (p - file_pose(c, -HOV)[0]), 1).tolist(), tilt_deg=round(math.degrees(math.acos(np.clip(Rb[:, 1] @ np.array([0, 0, 1.0]), -1, 1))), 1))
        return ik(c, R, out, [qc, qc], "r_down")

    def r_up(c):
        ph, Rf = file_pose(c, -HOV)
        return ik(c, R, [WR(c, ph + np.array([0.0, -0.03, 0.0]), Rf)], [rshape(c)[1]], "r_up")

    def flag(key, ret=None):
        def f(c):
            bb(c)[key] = True
            return True if ret is None else bool(bb(c).get(ret))
        return f

    return [
        Step("L_reach", FH.JointPath(L, l_reach, T=T_("t_lr", 1.8), name="l_reach", gate=rec.gate), lane=L),
        Step("L_grip", _Lazy(lambda c: FH.HandTo(L, qs(c), T=0.5, name="l_grip")), lane=L, after="L_reach"),
        Step("L_lift", FH.JointPath(L, l_lift, T=T_("t_ll", 0.7), name="l_lift", gate=rec.gate), lane=L, after="L_grip"),
        Step("L_carry", FH.JointPath(L, l_carry, T=T_("t_lc", 2.0), name="l_carry", gate=rec.gate), lane=L, after="L_lift"),
        Step("L_wait", _Lazy(lambda c: FH.HandTo(L, qs(c), T=0.1, hold_until=flag("fb_l_at", "fb_r_closed"), timeout_s=14.0, name="l_wait")), lane=L, after="L_carry"),
        Step("L_open", FH.HandTo(L, qo, T=0.4, hold_until=flag("fb_l_open"), name="l_open"), lane=L, after="L_wait"),
        Step("L_home", FH.JointPath(L, rec.knots(hand_q=qo, pre=L_OUT, newest_t=lambda c: bb(c)["fb_t_lc"] + T_("rt_keep", 0.7), skip_last=0), T=T_("t_lh", 4.5), name="l_home"), lane=L, after="L_open"),
        Step("R_pre", FH.JointPath(R, r_pre, T=T_("t_rp", 2.8), name="r_pre"), lane=R, after=after),
        Step("R_in", FH.JointPath(R, r_in, T=0.9, name="r_in"), lane=R, after="R_pre", when=lambda c: bool(bb(c).get("fb_l_at"))),
        Step("R_close", _Lazy(lambda c: FH.HandTo(R, rshape(c)[2], T=0.45, hold_until=flag("fb_r_closed", "fb_l_open"), timeout_s=6.0, name="r_close")), lane=R, after="R_in"),
        Step("R_carry", FH.JointPath(R, r_carry, T=T_("t_rc", 2.6), name="r_carry"), lane=R, after="R_close"),
        Step("R_down", FH.JointPath(R, r_down, T=T_("t_rd", 1.8), name="r_down"), lane=R, after="R_carry"),
        Step("R_open", _Lazy(lambda c: FH.HandTo(R, rshape(c)[1], T=0.35, name="r_open")), lane=R, after="R_down"),
        Step("R_up", FH.JointPath(R, r_up, T=0.8, name="r_up"), lane=R, after="R_open"),
    ]


from hoigenbench.skills.context import Skill  # noqa: E402


class _Lazy(Skill):
    """A skill built at its start (its targets need the ctx: actuator ranges, the cached pinch shape)."""
    name = "lazy"

    def __init__(self, make):
        self.make, self.inner = make, None
        self.claims, self.timeout_s, self.t_expected_end = (), 20.0, None

    def start(self, ctx):
        self.inner = self.make(ctx)
        self.name, self.claims = self.inner.name, self.inner.claims
        self.timeout_s = getattr(self.inner, "timeout_s", self.timeout_s)
        self.inner.start(ctx)

    def step(self, ctx):
        return self.inner.step(ctx)
