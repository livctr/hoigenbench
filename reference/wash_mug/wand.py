"""wash_mug v7 dish-wand steps (dagger fist on the upright handle, thumb up). Dev module used by plan_v7.py."""
import math
import os
import numpy as np
from _lib import finehand as FH, inhand as IH, toolfist as TF, leanreach as LR
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose

WD = {"gam": 15.0, "zc": 0.14, "paz": (-45.0, 0.0), "pc": (0.068, 0.010), "phi": 100.0, "app": (1.0, 1.0), "thumbs": {"tf": {"cmc_flex": 0, "cmc_abd": 40, "cmc_opp": 10}, "A": {"cmc_flex": 10, "cmc_abd": 50, "cmc_opp": 10}, "C": {"cmc_flex": 0, "cmc_abd": 60, "cmc_opp": -10}, "D": {"cmc_flex": -3, "cmc_abd": 30, "cmc_opp": 0}, "E": {"cmc_flex": 0, "cmc_abd": 60, "cmc_opp": 20}, "G": {"cmc_flex": 20, "cmc_abd": 60, "cmc_opp": 40}}, "via": (0.28, -0.06, 0.97), "back": 0.15, "out": 0.055, "short": 0.006, "pre_k": 1.0, "sq_N": 80.0, "pre_tol": 0.005, "sag": (0.0, 0.0, 0.006), "lev_azs": (0.0, -20.0, 20.0, -40.0), "lev_pits": (50.0, 35.0),
      "lift": 0.09, "T": (3.0, 0.8, 0.7, 1.0, 2.2), "sq": (8, 0.15, 6), "lean": 10.0, "hold": 4.0,
      "lev_p": (0.09, 0.275, 0.80), "lev_az": -35.0, "lev_pitch": 50.0, "rolls": tuple(range(0, 360, 30)), "log": 0.25, "upto": "level"}
WD.update(eval(os.environ.get("WM_WD", "{}")))
ST = {"phase": "-"}
SPG = "sponge"
UP = np.array([0.0, 0.0, 1.0])


def _AX():
    """(v8 slanted holder): the wand's start axis (lift out / set back along it); UP when upright."""
    return np.asarray(ST["R0"], float)[:, 2] if "R0" in ST else UP


def axis_R(a, roll_deg):
    """Tool rotation with +z (tip -> handle end) along a, rolled about it."""
    a = FH.unit(a)
    x = np.cross([0.0, 0.0, 1.0], a) if abs(a[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = FH.unit(x - a * float(x @ a))
    return FH.rot_about(a, math.radians(roll_deg)) @ np.column_stack([x, np.cross(a, x), a])


def steps(ctx, last, G_, pre="W", mode="wet"):
    R = "R"
    _mg = G_["_mg_solve"]
    o = ctx.scene.obj(SPG)
    R0, p0 = np.asarray(o.R, float), np.asarray(o.pos, float)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    tq = LR.posture(ctx, flex=WD["lean"], base=LR.trunk_q(ctx))
    best = None
    for paz in (WD["paz"] if isinstance(WD["paz"], tuple) else (WD["paz"],)):
        a = math.radians(paz)
        palm_l = R0.T @ np.array([math.cos(a), math.sin(a), 0.0])             # tool face under the palm: the hand stands on this world side
        tf = TF.ToolFist(ctx, R, SPG, "sponge_handle", tip=(0, 0, 1), palm=tuple(palm_l), extra=("sponge_neck", "sponge_head_foam"), gamma=WD["gam"], pc=tuple(WD["pc"]), station=float(WD["zc"] - 0.1825))
        X = tf.X()
        Gp = tf.wrist_for(X, p0, R0)
        ctx.kin.sync(ctx.obs["mj_qpos"])
        e, q = _mg(ctx, R, Gp, {}, tq, restarts=True)
        print("WPAZ", paz, "err", round(e, 1), "wrist", np.round(Gp.p, 3), "fingers dir", np.round(Gp.R @ tf.F, 2), flush=True)
        if best is None or e < best[0] - 1.0:
            best = (e, paz, tf, X, Gp, palm_l)
    _, paz, tf, X, Gp, palm_l = best
    qf, rep = tf.close(X)
    rth = tf.thumb_to(qf, X, phi=WD["phi"], s_rng=(-0.02, 0.05))
    along = FH.unit(WD["app"][0] * tf.F + WD["app"][1] * tf.P)                # the handle's offset from its seat (wrist frame) during the approach
    q_pre = tf.pre_shape(X, qf, along=along, tol=WD["pre_tol"])
    for f in TF.FINGERS4:                                                     # the hooked middle finger met the handle 29 mm before the seat (14 N) and tipped the wand in its cup
        for j in (f"R_{f}_mcp_flex", f"R_{f}_curl"):
            q_pre[j] *= WD["pre_k"]
    th = [k_ for k_ in tf.geoms if "Thumb" in k_]
    offs = [d for d in (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08) if d <= WD["out"] + 1e-6]
    bt = None
    for nm, cnd in WD["thumbs"].items():
        q = dict(q_pre)
        for k_, v in cnd.items():
            j = f"R_thumb_{k_}"; q[j] = math.radians(float(np.clip(v, tf.rng[j][0] + 1, tf.rng[j][1] - 1)))
        dm = []
        for d in offs:
            tf.place(q, (X[0], X[1] + d * along)); dm.append(tf.dist(th, "tool"))
        tf.place(q, (X[0], X[1] + offs[-1] * along)); do = tf.dist([k_ for k_ in tf.geoms if "Thumb" not in k_], "tool")
        print("WTHUMB", nm, "min clear mm", round(min(dm) * 1e3, 1), [round(x * 1e3) for x in dm], "fingers at start", round(do * 1e3, 1), flush=True)
        if bt is None or min(dm) > bt[0]:
            bt = (min(dm), q)
    q_pre = bt[1]
    q_sq = tf.squeeze(qf, *WD["sq"])
    print("WAND p0", np.round(p0, 4), "paz", paz, "FIST", {f: rep[f][0] for f in rep}, "THUMB", rth, flush=True)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    out = -(np.asarray(Gp.R) @ along)                                          # world: from the grasp pose back to the approach start
    ST.update(Gp_R=np.asarray(Gp.R, float), tf=tf, X=X, tq=tq, p0=p0, R0=R0, out=out, q_pre=q_pre, q_sq=q_sq, mg=_mg)
    eff = {f"R_{f}": 1.0 for f in FH.FINGERS}

    def sol(c, P, hq, seed=None, tag=""):
        e, q = _mg(c, R, P, hq, tq, seed=seed, restarts=seed is None)
        c.mark(skill="wand", event="knot", tag=tag, err_mm=round(e, 1))
        print("WKNOT", tag, round(e, 1), flush=True)
        return {**q, **hq}

    def k_reach(c):
        ST["phase"] = "reach"
        qa = sol(c, Pose(Gp.p + out * WD["out"] + np.asarray(WD["sag"], float), Gp.R), q_pre, tag="above")
        qv = sol(c, Pose(np.asarray(WD["via"], float), Gp.R), q_pre, seed=qa, tag="via")
        qb = sol(c, Pose(Gp.p + out * WD["back"] + np.asarray(WD["sag"], float), Gp.R), q_pre, seed=qa, tag="back")   # descending from the high via the fingers swept through the handle (it stands 15 cm above the grasp): arrive level, along the approach line
        ST["q_above"] = qa
        return [qv, qb, qa]

    def k_in(c):
        ST["phase"] = "in"
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        Wm = np.array(k.wrist(R).p)
        k.set_commanded(c.cmd.targets); k._fk()
        e = Wm - np.array(k.wrist(R).p)
        k.sync(c.obs["mj_qpos"])
        o_ = c.scene.obj(SPG)
        Gn = tf.wrist_for(X, np.asarray(o_.pos, float), np.asarray(o_.R, float))
        ST["e"], ST["Gn"] = e, Gn
        print("WAIM arrival err mm", np.round(e * 1e3, 1), flush=True)
        return [sol(c, Pose(Gn.p - e + out * WD["short"], Gn.R), q_pre, seed=ST["q_above"], tag="in")]

    def k_lift(c):
        ST["phase"] = "lift"
        ST.update(q_sq=q_sq, q_pre=q_pre)                                     # this pick's hand postures (a second pick is built later: a dev run used its unsqueezed q_sq)
        Gn, e = ST["Gn"], ST["e"]
        q1 = sol(c, Pose(Gn.p - e + _AX() * 0.5 * WD["lift"], Gn.R), q_sq, seed=ST["q_above"], tag="lift1")
        q2 = sol(c, Pose(Gn.p - e + _AX() * WD["lift"], Gn.R), q_sq, seed=q1, tag="lift2")
        ST["q_lift"] = q2
        return [q1, q2]

    def k_level(c):
        Xm = IH.measure(c, R, SPG)[:2]
        ST["Xm"] = Xm
        print("WINHAND after lift: rot deg", round(TF.ang_deg(Xm[0], X[0]), 1), "dp mm", np.round((Xm[1] - X[1]) * 1e3, 1), flush=True)
        hc = np.asarray(WD["lev_p"], float)                                                           # head centre (world)
        best = None
        for azd in WD["lev_azs"]:
            for ptd in WD["lev_pits"]:
                az, pt = math.radians(azd), math.radians(ptd)
                ax = np.array([math.cos(az) * math.cos(pt), math.sin(az) * math.cos(pt), math.sin(pt)])     # head -> handle end
                for roll in WD["rolls"]:
                    Rt = axis_R(ax, roll)
                    P = IH.wrist_for(Xm, hc - Rt @ np.array([0.0, 0.0, 0.035]), Rt)
                    e, q = _mg(c, R, P, q_sq, tq, seed=ST["q_lift"])
                    d = sum(abs(q[n] - ST["q_lift"][n]) for n in q if n in ST["q_lift"] and n.startswith("R_"))
                    if WD.get("lev_el") is not None:                                      # the wet hold with a bent elbow (was < 10 deg at the stream)
                        el = math.degrees(float(q.get("R_elbow_flex", 0.0)))
                        e = e + max(0.0, WD["lev_el"] - el) * 0.5                          # elbow shortfall counts as error (deg -> mm-equivalent)
                    if best is None or (e > 3.0 and e < best[0] - 0.5) or (e <= 3.0 and (best[0] > 3.0 or d < best[1])):
                        best = (e, d, (azd, ptd, roll), q, P)
                if best[0] <= 3.0 and WD.get("lev_el") is None:
                    break
            if best[0] <= 3.0 and WD.get("lev_el") is None:
                break
        if WD.get("lev_el") is not None:
            print("WLEVEL elbow", round(math.degrees(float(best[3].get("R_elbow_flex", 0.0))), 1), flush=True)
        print("WLEVEL roll", best[2], "err", round(best[0], 1), "travel", round(best[1], 2), flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        Wn = Pose(np.asarray(ST["Gn"].p) + _AX() * WD["lift"], ST["Gn"].R)
        qm = sol(c, Pose(0.5 * (Wn.p + best[4].p) + _AX() * 0.02, IH.slerp(np.asarray(Wn.R), best[4].R, 0.5)), q_sq, seed=ST["q_lift"], tag="mid")
        ST["phase"] = "level"
        return [qm, {**best[3], **q_sq}]

    T = WD["T"]
    cl = ("R_arm", "R_hand", "trunk")
    st = [Step(pre + "_reach", FH.JointPath(R, k_reach, T[0], efforts=eff, stiff={"R_arm": 1.0}, claims=cl, name="w_reach"), lane=R, after=last, overlap_s=0.0),
          Step(pre + "_in", FH.JointPath(R, k_in, T[1], efforts=eff, stiff={"R_arm": 1.0}, claims=cl, name="w_in", hold_s=0.1, timeout_s=T[1] + 0.6, until=lambda c: ST["phase"] == "in" and FH.link_force(c, R, SPG, palm=True) > 1.0), lane=R, after=pre + "_reach", overlap_s=0.0),
          Step(pre + "_close", FH.HandTo(R, q_sq, T=T[2], efforts=eff, name="w_close"), lane=R, after=pre + "_in"),
          Step(pre + "_sq", TF.SeatSqueeze(R, SPG, q_sq, tf.past_dirs(qf, X), target_N=WD["sq_N"], on_done=lambda sk, c: (q_sq.update(sk.q), print("WSQ ok", sk.ok, "F", {k_: round(v) for k_, v in sk.F.items()} if isinstance(sk.F, dict) else sk.F, "past", {k_: round(v, 2) for k_, v in sk.past.items()}, flush=True)), name="w_sq"), lane=R, after=pre + "_close"),
          Step(pre + "_lift", FH.JointPath(R, k_lift, T[3], efforts=eff, stiff={"R_arm": 1.0}, claims=cl, name="w_lift", hold_s=0.3), lane=R, after=pre + "_sq")]
    if mode == "wet" and WD["upto"] in ("level",):
        st.append(Step(pre + "_level", FH.JointPath(R, k_level, T[4], efforts=eff, stiff={"R_arm": 1.0}, claims=cl, name="w_level", hold_s=WD["hold"]), lane=R, after=pre + "_lift"))
    return st, st[-1].name


def log(c, obs, t):
    if "tf" not in ST or t < ST.get("tlog", 0.0) or ST["phase"] in ("-", "reach"):
        return
    ST["tlog"] = t + WD["log"] - 1e-6
    Xn = IH.measure(c, "R", SPG)[:2]
    if ST["phase"] != ST.get("cur"):
        ST["cur"], ST["Xref"] = ST["phase"], Xn
    o = c.scene.obj(SPG)
    Rk = np.asarray(o.R, float)
    fr = {f[:2]: round(FH.link_force(c, "R", SPG, finger=f), 1) for f in ("thumb", "index", "middle", "ring", "little")}
    print(f"WL t {t:.2f} {ST['phase']} tip {np.round(o.pos, 3).tolist()} axis_up {math.degrees(math.acos(float(np.clip(Rk[2, 2], -1, 1)))):.0f} rX {TF.ang_deg(Xn[0], ST['X'][0]):.1f} dX {np.round((Xn[1] - ST['X'][1]) * 1e3).astype(int).tolist()} rRef {TF.ang_deg(Xn[0], ST['Xref'][0]):.1f} dRef {np.round((Xn[1] - ST['Xref'][1]) * 1e3).astype(int).tolist()} F {fr} palm {FH.link_force(c, 'R', SPG, palm=True):.1f}", flush=True)
    c.kin.sync(obs["mj_qpos"])


def log_in(c, obs, t):
    """dev: fine log during the approach: the thumb tip in the wrist frame, measured vs commanded, and the handle axis point."""
    if ST.get("phase") != "in" or t < ST.get("tlog2", 0.0):
        return
    ST["tlog2"] = t + 0.1 - 1e-6
    tf, k = ST["tf"], c.kin
    g3 = tf.geoms["Thumb3"][0]
    k.sync(obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist("R"); Wp, WR = np.array(W.p), np.array(W.R)
    tm = WR.T @ (np.array(k.d.geom_xpos[g3]) - Wp)
    o = c.scene.obj(SPG); Ro, po = np.asarray(o.R, float), np.asarray(o.pos, float)
    hm = WR.T @ (po + Ro @ np.array([0, 0, 0.14]) - Wp); am = WR.T @ Ro[:, 2]
    k.set_commanded(c.cmd.targets); k._fk()
    W2 = k.wrist("R")
    tc = np.array(W2.R).T @ (np.array(k.d.geom_xpos[g3]) - np.array(W2.p))
    k.sync(obs["mj_qpos"])
    Xp = ST["X"][1] + ST["X"][0] @ np.array([0, 0, 0.14])
    print(f"WIN t {t:.2f} thumb3 meas {np.round(tm * 1e3).astype(int).tolist()} cmd {np.round(tc * 1e3).astype(int).tolist()} handle(0.14) {np.round(hm * 1e3).astype(int).tolist()} axis {np.round(am, 2).tolist()} | seat X: handle {np.round(Xp * 1e3).astype(int).tolist()} axis {np.round(ST['X'][0][:, 2], 2).tolist()} F {tf.F.tolist()} P {tf.P.tolist()}", flush=True)


def _frame(c):
    o = c.scene.obj(SPG)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def _solve(hq=None):
    def f(c, P, seed):
        h = hq if hq is not None else ST["q_sq"]
        e, q = ST["mg"](c, "R", P, h, ST["tq"], seed=seed)
        k = c.kin
        for _ in range(2):                                                    # the IK's own residual (2-3 mm, centring term) put the head on the cup's rim: aim past it
            if e < 0.4:
                break
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(q); k._fk()
            d = np.asarray(P.p, float) - np.asarray(k.wrist("R").p, float)
            k.sync(c.obs["mj_qpos"])
            e2, q2 = ST["mg"](c, "R", Pose(np.asarray(P.p, float) + d, P.R), h, ST["tq"], seed=q)
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k.set_commanded(q2); k._fk()
            e2 = 1e3 * float(np.linalg.norm(np.asarray(P.p, float) - np.asarray(k.wrist("R").p, float)))
            k.sync(c.obs["mj_qpos"])
            if e2 >= e:
                break
            e, q = e2, q2
        for f_ in FH.FINGERS:                                                 # the fist keeps its squeeze (an unclaimed hand relaxes: a dev run dropped the wand)
            c.cmd.effort(f"R_{f_}", 1.0)
        return e, {**q, **h}
    return f


def _slog(tag):
    def f(sk):
        e = [x[1] for x in sk.terr[-3:]]
        print("WSERVO", tag, "ik max", max(sk.errs), "last track err mm", e, flush=True)
    return f


BD = {"up": 0.095, "dz": 0.004, "T": (2.0, 1.6, 0.6, 1.2, 1.8), "alpha": 0.3, "hov": 0.055, "Ttrim": 1.2, "dxy": (0.0, 0.0),
      # (the B2 head stopped on the rim 3.6-6 mm off and the released wand fell into the basin): aim the set-back on the
      # CADDY's axis (the cup centre line from its constants), not along the wand's resting axis (which leans 3 deg on the low wall: 2.7 mm
      # off at the rim over the 51 mm descent); then a sensed seat check: if the tip is not down in the cup, lift to the hover and re-insert
      "cax": True, "seat_z": 0.022, "seat_xy": 0.02, "retries": 2, "Tre": (1.0, 1.4), "reup_dz": 0.02, "corr_k": 1.0}
BD.update(eval(os.environ.get("WM_BD", "{}")))
# (after B2_open the old retreat followed the PICK's approach line in world axes; the wrist at release is rotated vs the
# pick, so in the hand frame it pulled the hand back along the fingers (115 mm x, 38 mm z): the open fingers raked the handle, 75 N,
# and the wand tipped 45 deg; one dev run happened to move along the palm normal (127 mm z) and was clean). Retreat in the hand frame MEASURED
# at release: th = angle from the palm normal (away from the handle) toward "back along the fingers"; d = distance; open_k scales the
# open shape's finger curls (1 = the pick's pre-shape); T_open = open duration (finger-open timing); up = then up (world) by this much.
try:
    from _lib.knobs import knob as _knob
except Exception:                                                          # noqa: BLE001
    def _knob(n, d):
        return d
RET2 = {"on": True, "th": _knob("ret_th", 15.0), "d": _knob("ret_d", 0.10), "open_k": _knob("ret_open_k", 1.0), "T_open": _knob("ret_T_open", 0.6),
        "up": _knob("ret_up", 0.0), "back": _knob("ret_back", 0.12), "T": 1.2, "Tb": 1.0, "n": 3}
# the palm-normal back-off alone was clean (0 N), but R_cap_back's straight fingertip line to the lever way point then ran the
# index / thumb web through the leaning handle (121 N): a second leg draws the hand back along the fingers (wrist +x; here toward the
# person) once the handle is well below the palm, so the cap-back line passes in front of the wand
RET2.update(eval(os.environ.get("WM_RET2", "{}")))


def _cad(c):
    """Caddy origin and rotation (static; task constants)."""
    K = c.info["constants"]["objects"]["caddy"]
    w, x, y, z = (float(v) for v in K["quat"])
    Rc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return np.asarray(K["origin"], float), Rc


def seat_frame(c, R0, p0):
    """(seated tip, insertion axis, tool rotation) for the set-back: on the caddy's axis (BD cax) or the old start-pose line."""
    if not BD.get("cax"):
        return p0 + np.array([BD["dxy"][0], BD["dxy"][1], 0.0]), _AX(), R0
    oc, Rc = _cad(c)
    a, b = np.asarray(R0, float)[:, 2], Rc[:, 2]
    ang = math.acos(max(-1.0, min(1.0, float(a @ b))))
    Rn = np.asarray(R0, float) if ang < 1e-6 else FH.rot_about(FH.unit(np.cross(a, b)), ang) @ np.asarray(R0, float)
    return oc + Rc[:, 2] * 0.0045, Rc[:, 2], Rn


def seat_state(c):
    """The wand tip in the caddy frame -> (seated?, local mm)."""
    p, _ = _frame(c)
    oc, Rc = _cad(c)
    loc = Rc.T @ (p - oc)
    ok = loc[2] <= BD["seat_z"] and abs(loc[0]) <= BD["seat_xy"] and abs(loc[1]) <= BD["seat_xy"]
    return ok, np.round(loc * 1e3, 1)


def back_steps(ctx, last, pre="B", final=None):
    """Held wand back into its cup: joint path to over the cup, ToolServo down on the measured tip, open, back out along the pick's approach line."""
    from _lib import toolservo as TS
    R = "R"
    eff = {f"R_{f}": 1.0 for f in FH.FINGERS}
    cl = ("R_arm", "R_hand", "trunk")
    SF = {}

    def sf(c):
        if "t" not in SF:
            SF["t"], SF["a"], SF["R"] = seat_frame(c, ST["R0"], ST["p0"])
            print("WSEAT", pre, "target tip", np.round(SF["t"], 4), "axis", np.round(SF["a"], 3), flush=True)
        return SF["t"], SF["a"], SF["R"]

    def k_over(c):
        ST["phase"] = "back"
        SF.clear(); SF["corr"] = np.zeros(2)
        if ST.get("tq0") is not None:                                              # back on the wand chain's trunk after the counter scrub
            ST["tq"] = ST.pop("tq0"); ST.pop("tq_scrub", None)
        tgt, ax, R0 = sf(c)
        Xm = IH.measure(c, R, SPG)[:2]
        P = IH.wrist_for(Xm, tgt + ax * BD["up"], R0)
        e, q = ST["mg"](c, R, P, ST["q_sq"], ST["tq"], seed=ST.get("q_lift"))
        print("WKNOT", pre, "over", round(e, 1), flush=True)
        return [{**q, **ST["q_sq"]}]

    def poses(c):
        tgt, ax, R0 = sf(c)
        return [(tgt + ax * BD["up"], R0, False), (tgt + ax * BD["hov"], R0, False)]

    def p_trim(c):
        tgt, ax, R0 = sf(c)
        return [(tgt + ax * BD["hov"], R0, False)]

    def poses2(c):
        tgt, ax, R0 = sf(c)
        return [(tgt + ax * BD["dz"], R0, False)]

    def p_reup(c):                                                                  # retry: up off the rim past the hover, shifted against the measured offset
        tgt, ax, R0 = sf(c)
        _, Rc = _cad(c)
        return [(tgt + ax * (BD["hov"] + BD.get("reup_dz", 0.02)) - Rc[:, :2] @ SF["corr"], R0, False)]

    def poses2_re(c):
        tgt, ax, R0 = sf(c)
        _, Rc = _cad(c)
        return [(tgt + ax * BD["dz"] - Rc[:, :2] @ SF["corr"], R0, False)]

    def reup_skip(c):                                                               # after a failed descent: learn the tip's sideways offset in the cup plane
        r = not_seated_skip(c)
        ok, loc = seat_state(c)
        if not r and loc[2] > 35.0:                                                 # perched on the rim / flare (inside the cup: just press again)
            SF["corr"] = SF.get("corr", np.zeros(2)) + BD.get("corr_k", 1.0) * np.asarray(loc[:2], float) * 1e-3
            print("WSEAT", pre, "retry: sideways correction mm", np.round(SF["corr"] * 1e3, 1).tolist(), flush=True)
        return r

    def not_seated_skip(c):                                                         # SkipIf skips when this is truthy (= already seated)
        ok, loc = seat_state(c)
        print("WSEAT", pre, "check: tip in the caddy frame mm", loc.tolist(), "seated" if ok else "NOT seated", flush=True)
        c.mark(skill="wand_seat", event="check", step=pre, seated=bool(ok), tip_local_mm=loc.tolist())
        return f"seated (tip local {loc.tolist()} mm)" if ok else None

    def k_ret(c):
        ST["phase"] = "ret"
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
        W = k.wrist(R); Wp, WR = np.array(W.p), np.array(W.R)
        k.sync(c.obs["mj_qpos"])
        out = ST["out"]
        Q, sd = [], None
        for d in (WD["out"], WD["back"]):
            e, q = ST["mg"](c, R, Pose(Wp + out * d, WR), ST["q_pre"], ST["tq"], seed=sd)
            print("WKNOT", pre, "ret", d, round(e, 1), flush=True)
            sd = q; Q.append({**q, **ST["q_pre"]})
        return Q

    def q_open():
        q = dict(ST["q_pre"])
        if RET2.get("on") and pre in RET2.get("pres", ("B2",)):
            for f in TF.FINGERS4:
                for j in (f"R_{f}_mcp_flex", f"R_{f}_curl"):
                    if j in q:
                        q[j] *= float(RET2["open_k"])
        return q

    def k_ret2(c):                                                                 # back off along the measured palm normal
        ST["phase"] = "ret"
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(R); Wp, WR = np.array(W.p, float), np.array(W.R, float)       # MEASURED wrist (not the commanded one: the set-back pressed down)
        th = math.radians(float(RET2["th"]))
        dirw = WR @ FH.unit(np.array([math.sin(th), 0.0, math.cos(th)]))          # wrist frame: +z = away from the palm (P = -z), +x = back along the fingers (F = -x)
        o = c.scene.obj(SPG); ax = np.asarray(o.R, float)[:, 2]; tip = np.asarray(o.pos, float)
        s_ = float(np.clip((Wp - tip) @ ax, 0.0, 0.28)); cp = tip + s_ * ax
        loc = WR.T @ (cp - Wp)
        print("WRET2", pre, "handle pt in the wrist frame mm", np.round(loc * 1e3).astype(int).tolist(), "dir world", np.round(dirw, 2).tolist(),
              "th", RET2["th"], "d", RET2["d"], "open_k", RET2["open_k"], "T_open", RET2["T_open"], "back", RET2["back"], flush=True)
        c.mark(skill="wand_release", event="retreat", handle_in_wrist_mm=np.round(loc * 1e3).astype(int).tolist(), dir=np.round(dirw, 3).tolist(), **{k_: RET2[k_] for k_ in ("th", "d", "open_k", "T_open", "up", "back")})
        qo = q_open()
        Q, sd = [], None
        n = int(RET2.get("n", 3))
        pts = [Wp + dirw * float(RET2["d"]) * (i + 1) / n for i in range(n)]
        if float(RET2.get("up", 0.0)) > 0:
            pts.append(pts[-1] + np.array([0.0, 0.0, float(RET2["up"])]))
        if float(RET2.get("back", 0.0)) > 0:
            pts += [pts[-1] + WR[:, 0] * float(RET2["back"]) * f_ for f_ in (0.5, 1.0)]
        for p_ in pts:
            e, q = ST["mg"](c, R, Pose(p_, WR), qo, ST["tq"], seed=sd)
            sd = q; Q.append({**q, **qo})
        print("WKNOT", pre, "ret2 errs", round(e, 1), flush=True)
        return Q

    T = BD["T"]
    fin = final or pre + "_ret"
    use2 = bool(RET2.get("on")) and pre in RET2.get("pres", ("B2",))             # B1 (the wet set-back before the soap) keeps its old retreat: clean in every run
    if use2:
        st_open = Step(pre + "_open", FH.HandTo(R, q_open(), T=float(RET2["T_open"]), efforts=eff, name="wb_open"), lane=R, after=None, overlap_s=0.0)
        st_ret = Step(fin, FH.JointPath(R, k_ret2, float(RET2["T"]) + (float(RET2["Tb"]) if float(RET2.get("back", 0.0)) > 0 else 0.0), stiff={"R_arm": 1.0}, claims=cl, name="wb_ret2", hold_s=0.1), lane=R, after=pre + "_open", overlap_s=0.0)
    st = [Step(pre + "_over", FH.JointPath(R, k_over, T[0], efforts=eff, stiff={"R_arm": 1.0}, claims=cl, name="wb_over", hold_s=0.2), lane=R, after=last, overlap_s=0.0),
          Step(pre + "_down", TS.ToolServo(R, poses, T[1], _frame, _solve(), dt=0.2, alpha=BD["alpha"], stiff={"R_arm": 1.0}, name="wb_down", claims=("R_arm", "R_hand"), log=_slog(pre + " down"), max_corr=(0.03, 0.2)), lane=R, after=pre + "_over", overlap_s=0.0),
          Step(pre + "_trim", TS.ToolServo(R, p_trim, BD["Ttrim"], _frame, _solve(), dt=0.2, alpha=0.5, stiff={"R_arm": 1.0}, name="wb_trim", claims=("R_arm", "R_hand"), log=_slog(pre + " trim"), max_corr=(0.03, 0.2)), lane=R, after=pre + "_down", overlap_s=0.0),
          Step(pre + "_down2", TS.ToolServo(R, poses2, T[4], _frame, _solve(), dt=0.2, alpha=0.3, stiff={"R_arm": 1.0}, name="wb_down2", claims=("R_arm", "R_hand"), log=_slog(pre + " down2"), max_corr=(0.03, 0.2)), lane=R, after=pre + "_trim", overlap_s=0.0),
          ]
    last_d = pre + "_down2"
    if BD.get("retries"):                                                          # sensed re-insert (runs only while the tip is not down in the cup)
        import plan_v7 as PV
        for i in range(int(BD["retries"])):
            nu, nd = f"{pre}_reup{i + 1}", f"{pre}_redown{i + 1}"
            st += [Step(nu, PV.SkipIf(TS.ToolServo(R, p_reup, BD["Tre"][0], _frame, _solve(), dt=0.2, alpha=0.5, stiff={"R_arm": 1.0}, name="wb_reup", claims=("R_arm", "R_hand"), log=_slog(nu), max_corr=(0.03, 0.2)), reup_skip, "wand seated"), lane=R, after=last_d, overlap_s=0.0),
                   Step(nd, PV.SkipIf(TS.ToolServo(R, poses2_re, BD["Tre"][1], _frame, _solve(), dt=0.2, alpha=0.3, stiff={"R_arm": 1.0}, name="wb_redown", claims=("R_arm", "R_hand"), log=_slog(nd), max_corr=(0.03, 0.2)), not_seated_skip, "wand seated"), lane=R, after=nu, overlap_s=0.0)]
            last_d = nd
        st.append(Step(pre + "_chk", PV.SkipIf(FH.HandTo(R, ST["q_sq"], T=0.05, efforts=eff, name="wb_chk"), not_seated_skip, "final seat check"), lane=R, after=last_d, overlap_s=0.0))
        last_d = pre + "_chk"
    if use2:
        st_open.after = last_d
        st += [st_open, st_ret]
        return st, fin
    st += [
          Step(pre + "_open", FH.HandTo(R, lambda c: ST["q_pre"], T=T[2], efforts=eff, name="wb_open") if False else FH.HandTo(R, ST["q_pre"], T=T[2], efforts=eff, name="wb_open"), lane=R, after=last_d, overlap_s=0.0),
          Step(fin, FH.JointPath(R, k_ret, T[3], stiff={"R_arm": 1.0}, claims=cl, name="wb_ret", hold_s=0.1), lane=R, after=pre + "_open", overlap_s=0.0)]
    return st, fin


SD = {"top": 0.125, "tip": 0.008, "e": 0.0125, "press": 0.002, "turns": 6, "Tt": 1.5, "T": (3.5, 0.0, 2.0), "alpha": 0.2, "npt": 12, "tilts": ((0.0, 0.0), (15.0, 0.0), (15.0, -90.0), (25.0, -45.0), (25.0, 0.0), (25.0, -90.0)), "mug": "mug", "zs": (0.0, 0.012)}
SD.update(eval(os.environ.get("WM_SD", "{}")))


def scrub_steps(ctx, last, final="R_scrub"):
    """Inside pass: the held wand lowered along the mug's axis (ToolServo), then the head's centre carried round a circle of
    radius e + press about the axis (pure translation: the head's side bears on the wall at every azimuth in turn), out, back in the cup."""
    from _lib import toolservo as TS
    R = "R"
    S = {}

    def mug(c):
        o = c.scene.obj(SD["mug"])
        return np.asarray(o.pos, float), np.asarray(o.R, float)

    def choose(c):
        if ST.get("tq_scrub") is not None and ST.get("tq0") is None:              # the scrub's own trunk (set by the L scrub-hold knot); B2 restores ST["tq"]
            ST["tq0"], ST["tq"] = ST["tq"], ST["tq_scrub"]
        pm, Rm = mug(c)
        pt, Rt = _frame(c)
        Xm = IH.measure(c, R, SPG)[:2]
        a0 = Rm[:, 2]
        best = None
        for tilt, az in SD["tilts"]:
            t_, a_ = math.radians(tilt), math.radians(az)
            ax = FH.unit(a0 * math.cos(t_) + math.sin(t_) * np.array([math.cos(a_), math.sin(a_), 0.0]))
            for roll in ([None] if tilt == 0 else []) + list(SD.get("rolls", range(0, 360, 30))):   # SD rolls pins the roll
                if roll is None:
                    x = FH.unit(Rt[:, 0] - ax * float(Rt[:, 0] @ ax)); Rw = np.column_stack([x, np.cross(ax, x), ax])
                else:
                    Rw = axis_R(ax, roll)
                tip = pm + a0 * SD["tip"]
                e1, q1 = ST["mg"](c, R, IH.wrist_for(Xm, tip, Rw), ST["q_sq"], ST["tq"], seed=None)
                e2, q2 = ST["mg"](c, R, IH.wrist_for(Xm, pm + a0 * SD["top"], Rw), ST["q_sq"], ST["tq"], seed=q1)
                if best is None or max(e1, e2) < best[0]:
                    best = (max(e1, e2), tilt, az, roll, Rw)
                if best[0] < 3.0:
                    break
            if best[0] < 3.0:
                break
        print("WSCRUB choose err", round(best[0], 1), "tilt", best[1:4], "mug", np.round(pm, 3), "axis", np.round(a0, 2), flush=True)
        if os.environ.get("WM_SCPROBE"):                                           # dev: reach table over trunk offsets x tilts (IK only)
            from _lib import leanreach as LR
            for fl, lat, rot in eval(os.environ["WM_SCPROBE"]):
                tqx = LR.posture(c, flex=fl, lat=lat, rot=rot, base=ST["tq"])
                bb = None
                for tilt in (0.0, 10.0, 15.0, 20.0):
                    for az in ([0.0] if tilt == 0 else range(-180, 180, 45)):
                        t_, a_ = math.radians(tilt), math.radians(az)
                        ax = FH.unit(a0 * math.cos(t_) + math.sin(t_) * np.array([math.cos(a_), math.sin(a_), 0.0]))
                        for roll in range(0, 360, 45):
                            Rw = axis_R(ax, roll)
                            e1, q1 = ST["mg"](c, R, IH.wrist_for(Xm, pm + a0 * SD["tip"], Rw), ST["q_sq"], tqx, seed=None)
                            e2, q2 = ST["mg"](c, R, IH.wrist_for(Xm, pm + a0 * SD["top"], Rw), ST["q_sq"], tqx, seed=q1)
                            if bb is None or max(e1, e2) < bb[0]:
                                bb = (max(e1, e2), tilt, az, roll)
                print("SCPROBE flex", fl, "lat", lat, "rot", rot, "best err", round(bb[0], 1), "tilt/az/roll", bb[1:], flush=True)
        if os.environ.get("WM_PPROBE"):                                            # dev: R wand-in-mug reach at hypothetical counter mug spots (IK only), on the wand chain's own trunk
            tq_b = ST.get("tq0") if ST.get("tq0") is not None else ST["tq"]
            for (px, py) in eval(os.environ["WM_PPROBE"]):
                pmx = np.array([px, py, pm[2]])
                bb = None
                for tilt in (0.0, 10.0, 15.0):
                    for az in ([0.0] if tilt == 0 else range(-180, 180, 45)):
                        t_, a_ = math.radians(tilt), math.radians(az)
                        ax = FH.unit(a0 * math.cos(t_) + math.sin(t_) * np.array([math.cos(a_), math.sin(a_), 0.0]))
                        for roll in range(0, 360, 30):
                            Rw = axis_R(ax, roll)
                            e1, q1 = ST["mg"](c, R, IH.wrist_for(Xm, pmx + a0 * 0.02, Rw), ST["q_sq"], tq_b, seed=None)
                            e2, q2 = ST["mg"](c, R, IH.wrist_for(Xm, pmx + a0 * SD["top"], Rw), ST["q_sq"], tq_b, seed=q1)
                            e3, q3 = ST["mg"](c, R, IH.wrist_for(Xm, pmx + a0 * 0.02 + 0.0145 * Rm[:, 1], Rw), ST["q_sq"], tq_b, seed=q1)
                            if bb is None or max(e1, e2, e3) < bb[0]:
                                bb = (max(e1, e2, e3), tilt, az, roll)
                print("PPROBE mug", (px, py), "best err", round(bb[0], 1), "tilt/az/roll", bb[1:], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        S.update(pm=pm, Rm=Rm, a0=a0, Rw=best[4])

    def p_in(c):
        ST["phase"] = "scin"
        choose(c)
        return [(S["pm"] + S["a0"] * SD["top"], S["Rw"], False), (S["pm"] + S["a0"] * SD["tip"], S["Rw"], False)]

    def p_turn(c):
        ST["phase"] = "scturn"
        pm, Rm = mug(c)
        a0 = S["a0"]
        r = SD["e"] + SD["press"]
        n = SD["npt"]
        P = []
        for i in range(SD["turns"] * n + 1):
            th = 2 * math.pi * i / n
            P.append((pm + a0 * (SD["tip"] + SD["zs"][(i // n) % len(SD["zs"])]) + r * (Rm[:, 0] * math.cos(th) + Rm[:, 1] * math.sin(th)), S["Rw"], False))
        P.append((pm + a0 * SD["tip"], S["Rw"], False))
        return P

    def _scout_roll(c, pm):
        """(The fixed-orientation lift out of the mug ran the forearm to -79..-81 deg supination for ~2.5 s, shoulder
        flexion 49 -> 92): per lift height, the roll about the wand's own axis (a cylinder: roll is free) with the most natural IK posture."""
        Rw = np.asarray(S["Rw"], float); a = Rw[:, 2]
        hs = (SD["top"] * 0.5, SD["top"], SD["top"] + SD["out_up"])
        out, sd, prev = [], None, 0.0
        for h in hs:
            P = pm + S["a0"] * h
            best = None
            for rho in np.arange(-SD.get("roll_max", 90.0), SD.get("roll_max", 90.0) + 1e-6, 15.0):
                if abs(rho - prev) > 45.0:
                    continue
                Rr = FH.rot_about(a, math.radians(float(rho))) @ Rw
                e, q = _solve()(c, IH.wrist_for(IH.measure(c, R, SPG)[:2], P, Rr), sd)
                pr, wf, wd = (math.degrees(float(q.get(n, 0.0))) for n in ("R_forearm_pron", "R_wrist_flex", "R_wrist_dev"))
                cost = max(0.0, -40.0 - pr) + max(0.0, pr - 50.0) + 0.3 * max(0.0, abs(wf) - 35.0) + 0.3 * max(0.0, abs(wd) - 20.0) + 0.02 * abs(rho) + 2.0 * max(0.0, e - 3.0)
                if best is None or cost < best[0]:
                    best = (cost, rho, Rr, q, e, pr)
            prev, sd = best[1], best[3]
            print("S11er SCOUT h", round(h, 3), "roll", best[1], "pron", round(best[5], 1), "err", round(best[4], 1), "cost", round(best[0], 1), flush=True)
            out.append((pm + S["a0"] * h, best[2], False))
        c.kin.sync(c.obs["mj_qpos"])
        return out

    def p_out(c):
        ST["phase"] = "scout"
        pm, _ = mug(c)
        if SD.get("out_up") is not None and SD.get("out_roll"):                     # the head is a cylinder: roll the tool about its OWN axis on the way up
            return _scout_roll(c, pm)                                               # (axis fixed: the head stays centred in the bore) to the roll that keeps the forearm natural
        if SD.get("out_up") is not None:                                            # straight up out of the mug only (B2_over carries it to the cup later)
            return [(pm + S["a0"] * SD["top"], S["Rw"], False), (pm + S["a0"] * (SD["top"] + SD["out_up"]) + np.asarray(SD.get("out_dx", (0.0, 0.0, 0.0)), float), S["Rw"], False)]   # out_dx = sideways (right, away from the face) while leaving the mug
        return [(pm + S["a0"] * SD["top"], S["Rw"], False), (ST["p0"] + _AX() * BD["up"], ST["R0"], False)]

    T = SD["T"]
    kw = dict(dt=0.2, stiff={"R_arm": 1.0}, claims=("R_arm", "R_hand"))
    st = [Step("R_scin", TS.ToolServo(R, p_in, T[0], _frame, _solve(), alpha=SD["alpha"], name="sc_in", log=_slog("scin"), max_corr=(0.04, 0.3), **kw), lane=R, after=last, overlap_s=0.0),
          Step("R_scturn", TS.ToolServo(R, p_turn, SD["turns"] * SD["Tt"], _frame, _solve(), alpha=0.0, name="sc_turn", log=_slog("scturn"), **kw), lane=R, after="R_scin", overlap_s=0.0),
          Step("R_scout", TS.ToolServo(R, p_out, T[2], _frame, _solve(), alpha=SD["alpha"], name="sc_out", log=_slog("scout"), max_corr=(0.04, 0.3), **kw), lane=R, after="R_scturn", overlap_s=0.0)]
    s2, fin = back_steps(ctx, "R_scout", pre="B2", final=final)
    return st + s2, fin
