"""PLAN-TIME gate for the sweep_floor emptying (dev only, plan.py SF_GATE=1; no body motion: called once inside a dev resume,
it only runs armplan goals_only IK on the planner's private model), with a pick override (pyaw / pshift: the standing pan
turned about its handle and moved). Grip variants are the measured in-hand pan pose moved by a
pan-local transform: spin alpha about the handle axis, slide dH down the handle (the hand holds dH lower).
env GATE_MODE diag | grid; GATE_OUT jsonl path; GATE_SPEC python literal (see run())."""
import os, json, math, time
import numpy as np
from hoigenbench.skills.kin import Pose
from _lib import armplan as AP

HANDLE_C = np.array([0.0, 0.09, 0.0])
GR = {"alpha": 0.0, "dH": 0.0, "D": None}
HGR0 = 0.84    # grasp centre on the handle (pan-local z) of the measured grip (CylWrap H 0.84; wrist at 0.917)


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def rot_about(ax, a):
    ax = np.asarray(ax, float) / np.linalg.norm(ax)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def gxf(alpha_deg, dH, gam_deg=0.0):
    """pan_new = pan_old o D, D = (R, t): slide dH, spin alpha about the handle, then gam about the pan y axis through the grasp."""
    Ra = rz(math.radians(alpha_deg))
    R1, t1 = Ra, HANDLE_C + np.array([0, 0, dH]) - Ra @ HANDLE_C
    if not gam_deg:
        return R1, t1
    cg = np.array([0.0, 0.09, HGR0]); Rg = ry(math.radians(gam_deg))     # gam about the palm normal (pan_old y) first
    return Rg @ R1, Rg @ t1 + cg - Rg @ cg


_orig = AP.Model.__init__


def _init(self, *a, **k):
    _orig(self, *a, **k)
    if self.rel and GR.get("chk"):
        adr, p, R = self.rel[0]; GR["chk"] = (p.copy(), R.copy())
    if self.rel and GR.get("rel") is not None:
        adr, p, R = self.rel[0]
        self.rel[0] = (adr, GR["rel"][0].copy(), GR["rel"][1].copy())
    elif self.rel and GR["D"] is not None:
        Ra, t = GR["D"]
        adr, p, R = self.rel[0]
        self.rel[0] = (adr, p + R @ t, R @ Ra)


AP.Model.__init__ = _init


def pan_pose(Gp, phi, Hg, th, piv=0.0):
    R0 = rz(math.radians(phi + 90.0))
    o0 = np.asarray(Gp, float) - R0 @ np.array([0.0, 0.09, Hg])
    Rd = rot_about(R0[:, 0], math.radians(th))
    P = np.asarray(Gp, float) + piv * (o0 + R0 @ np.array([0, -0.13, 0.0]) - np.asarray(Gp, float))
    return P + Rd @ (o0 - P), Rd @ R0


def trunk_post(flex=0.0, rot=0.0, lat=0.0):
    r = math.radians
    return {"Spine1_flex": 0.45 * r(flex), "Spine2_flex": 0.35 * r(flex), "Chest_flex": 0.20 * r(flex), "Spine1_lat": 0.3 * r(lat),
            "Spine2_lat": 0.4 * r(lat), "Chest_lat": 0.3 * r(lat), "Spine1_rot": 0.1 * r(rot), "Spine2_rot": 0.4 * r(rot), "Chest_rot": 0.5 * r(rot)}


def solve(c, goals, hq, trunk):
    t0 = time.time()
    res = AP.plan_path(c, "L", goals, hand_q=hq, held="dustpan", allow=("bin", "floor") + tuple("debris_p%02d" % i for i in range(30)), posture="adl", trunk=trunk, idle=None,
                       goals_only=True)
    out = []
    for g in res.report.get("goals", []):
        po = g.get("posture") or {}
        out.append({"err": round(float(g.get("err_mm") if g.get("err_mm") is not None else -1), 1), "cost": po.get("cost"), "flags": po.get("flags"),
                    "why": [str(b_.get("what", ""))[:70] + " %s" % b_.get("gain_mm") for b_ in ((g.get("why") or {}).get("blockers") or [])][:3]})
    return out, round(time.time() - t0, 1)


def run(c, obj_frame, wrist_now):
    pp, PR = obj_frame(c, "dustpan"); pp, PR = np.array(pp, float), np.array(PR, float)
    Wp, WR = wrist_now(c)
    rp, rR = WR.T @ (pp - Wp), WR.T @ PR
    hq = dict(c.blackboard["cylwrap"]["dustpan"]["q"])
    wl = PR.T @ (Wp - pp)
    k = c.kin
    tr = {n: round(math.degrees(float(c.cmd.targets[c.cmd.index[n]])), 1) for n in ("Spine1_flex", "Spine2_flex", "Chest_flex", "Spine1_rot", "Spine2_rot", "Chest_rot")}
    m_ = -PR[:, 1]
    print("GATEDIAG t", round(float(c.obs["t"]), 2), "pan p", np.round(pp, 3).tolist(), "mouth az", round(math.degrees(math.atan2(m_[1], m_[0])), 1),
          "tilt", round(math.degrees(math.acos(max(-1, min(1, PR[2, 2])))), 1), "wrist", np.round(Wp, 3).tolist(), "wrist in pan", np.round(wl, 3).tolist(),
          "wrist axes in pan (x,y,z cols)", np.round(PR.T @ WR, 2).tolist(), "trunk", tr, "cw keys", list(c.blackboard["cylwrap"]["dustpan"].keys()), flush=True)
    spec = eval(os.environ.get("GATE_SPEC", "{}"))
    if spec.get("fa"):
        from hoigenbench.skills.kin import Kin
        import mujoco
        kk = Kin(c.info); kk.sync(c.obs["mj_qpos"])
        for nm in ("L_wrist_flex", "L_wrist_dev"):
            kk.d.qpos[kk.qadr[kk.index[nm]]] = 0.0
        mujoco.mj_kinematics(kk.m, kk.d); kk._fk(); W0 = kk.wrist("L")
        fwd = kk.d.xpos[kk.m.body("LeftHand").id] - kk.d.xpos[kk.m.body("LeftForeArm").id]; fwd = fwd / np.linalg.norm(fwd)
        f_w = np.array(W0.R, float).T @ fwd
        kk.sync(c.obs["mj_qpos"]); mujoco.mj_kinematics(kk.m, kk.d)
        fnow = kk.d.xpos[kk.m.body("LeftHand").id] - kk.d.xpos[kk.m.body("LeftForeArm").id]; fnow = fnow / np.linalg.norm(fnow)
        wf = {n: round(math.degrees(float(c.obs["mj_qpos"][kk.qadr[kk.index[n]]])), 1) for n in ("L_wrist_flex", "L_wrist_dev", "L_forearm_pron", "L_elbow_flex")}
        print("GATEFA forearm axis in wrist frame (wrist flex/dev 0)", np.round(f_w, 3).tolist(), "now, world", np.round(fnow, 3).tolist(), "joints now", wf, flush=True)
        for sg in (1, -1):
            v = sg * (rR.T @ f_w)
            a_ = math.degrees(math.asin(max(-1, min(1, v[1])))); g_ = math.degrees(math.atan2(-v[2], v[0]))
            print("GATEFA sign", sg, "pan-x target in pan_old", np.round(v, 3).tolist(), "-> alpha", round(a_, 1), "gam", round(g_, 1),
                  "| other branch alpha", round(180 - a_, 1), "gam", round(g_ + 180 if g_ < 0 else g_ - 180, 1), flush=True)
    Hg0 = float(spec.get("Hg0", wl[2]))
    fo = open(os.environ.get("GATE_OUT", "/dev/null"), "a")

    def goal_of(o, R, Ra, t):
        rp2, rR2 = rp + rR @ t, rR @ Ra
        Rw = R @ rR2.T
        return Pose(o - Rw @ rp2, Rw)

    # hand-based grips: handle at angle b (deg) from the thumb axis toward the wrist in the palm plane, pan x spun a (deg) from the
    # in-palm perpendicular toward the back of the hand; a = b = 0: pan x along the forearm, mouth toward the palm (pronation tips)
    GR["chk"] = True
    AP.Model(c, "L", held="dustpan")
    cp, cR = GR["chk"]; GR["chk"] = None
    print("GATECHK model rel vs wrist rel: dp mm", round(float(np.linalg.norm(cp - rp)) * 1000, 2), "dR", round(float(np.linalg.norm(cR - rR)), 4), flush=True)
    g_h = rp + rR @ np.array([0.0, 0.09, HGR0])
    def hand_grip(b, a, dH):
        b, a = math.radians(b), math.radians(a)
        zp = np.array([-math.sin(b), -math.cos(b), 0.0]); u1 = np.array([math.cos(b), -math.sin(b), 0.0]); u2 = np.array([0, 0, 1.0])
        xp = math.cos(a) * u1 + math.sin(a) * u2; yp = np.cross(zp, xp)
        R_ = np.column_stack([xp, yp, zp])
        return g_h - R_ @ np.array([0.0, 0.09, HGR0 - dH]), R_
    for grip in spec.get("grips", [(0.0, 0.0)]):
        if isinstance(grip, dict):
            alpha, dH, gam = ("b%g a%g" % (grip["b"], grip["a"])), grip.get("dH", 0.0), 0.0
            rpn, rRn = hand_grip(grip["b"], grip["a"], dH)
            Ra, t = rR.T @ rRn, rR.T @ (rpn - rp)      # the same grip as a pan-local transform: rp + rR t = rpn, rR Ra = rRn
            GR["D"] = (Ra, t)
        else:
            alpha, dH = grip[0], grip[1]; gam = grip[2] if len(grip) > 2 else 0.0
            Ra, t = gxf(alpha, dH, gam); GR["D"] = (Ra, t)
        Hg = Hg0 - dH
        if isinstance(grip, dict):
            Hg = float((rRn.T @ (-rpn))[2])
        # pick: the pan standing where it is now
        if spec.get("pick", True):
            best = None
            hw = pp + PR @ HANDLE_C
            for pyaw, psh in spec.get("pposes", [(0.0, (0.0, 0.0))]):
              PRk = rz(math.radians(pyaw)) @ PR; ppk = hw + np.array([psh[0], psh[1], 0.0]) - PRk @ HANDLE_C
              mk = -PRk[:, 1]
              for tk in spec.get("pick_trunks", [(0, 0), (15, 0), (25, 0)]):
                r_, dt = solve(c, [goal_of(ppk, PRk, Ra, t)], hq, trunk_post(*tk))
                rec = {"kind": "pick", "alpha": alpha, "dH": dH, "gam": gam, "Hg": round(Hg, 3), "trunk": tk, "pyaw": pyaw, "psh": psh, "maz": round(math.degrees(math.atan2(mk[1], mk[0])), 1), "hw": np.round(hw + np.array([psh[0], psh[1], 0]), 3).tolist(), "res": r_, "dt": dt}
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                print("GATEPICK", json.dumps(rec)[:400], flush=True)
        if False:
            for tk in spec.get("pick_trunks", [(0, 0), (15, 0), (25, 0)]):
                r_, dt = solve(c, [goal_of(pp, PR, Ra, t)], hq, trunk_post(*tk))
                rec = {"kind": "pick", "alpha": alpha, "dH": dH, "gam": gam, "Hg": round(Hg, 3), "trunk": tk, "res": r_, "dt": dt}
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                print("GATEPICK", json.dumps(rec)[:400], flush=True)
        pairs = spec.get("pairs") or [(phi, G) for phi in spec.get("phis", []) for G in spec.get("Gs", [])]
        for phi, G in pairs:
            if True:
                Gp = np.array([G[0], G[1], (Hg + spec["dz"]) if "dz" in spec else G[2]])
                goals = [goal_of(*pan_pose(Gp, phi, Hg, th, spec.get("piv", 0.0)), Ra, t) for th in spec.get("ths", (0, 15, 30, 45))]
                for tk in spec.get("trunks", [(0, 0)]):
                    try:
                        r_, dt = solve(c, goals, hq, trunk_post(*tk))
                    except Exception as e_:
                        print("GATEERR", alpha, dH, phi, G, tk, repr(e_)[:200], flush=True); continue
                    rec = {"kind": "tip", "alpha": alpha, "dH": dH, "gam": gam, "piv": spec.get("piv", 0.0), "Hg": round(Hg, 3), "phi": phi, "G": np.round(Gp, 3).tolist(), "trunk": tk,
                           "ths": list(spec.get("ths", (0, 15, 30, 45))), "res": r_, "dt": dt,
                           "wrist": [np.round(g.p, 3).tolist() for g in goals]}
                    fo.write(json.dumps(rec) + "\n"); fo.flush()
                    print("GATETIP", alpha, dH, phi, G, tk, [(x["err"], x["cost"]) for x in r_], dt, flush=True)
    GR["D"] = None
    fo.close()
    if spec.get("exit", True):
        print("GATEDONE", flush=True)
        os._exit(0)
