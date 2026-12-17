"""(12-07: knife stage of slice_tomato v4, from an earlier dev plan; imported by plan.py.) Dev plan: in-air tool fist on the overhanging knife handle + load tests. Knobs: env H9 (JSON).
Stage: reach (via, above) -> guarded descent -> close -> lift -> edge-down hold (a) -> press 5 N / 15 N on the board corner (b)
-> 10 cm stroke at 5 N (c) -> set down on the overhang spot, release (d)."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH, posescore as PS, wipe as WP, forcepath as FP, inhand as IH
from _lib import toolfist as TF
from hoigenbench.agents.adl.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import Home

D = {"gam": 45, "st": -0.02, "pc": [0.080, 0.010], "lift": 0.08, "T": [2.4, 0.8, 0.7, 1.2, 2.4], "sq": [8, 0.15, 6], "pre_curl": 0.35, "pre_mcp": 0.0,
     "gap": 0.004, "up": 0.09, "via": [0.0, -0.10, 0.10], "eff": 1.0, "hold": 3.0, "psi": 40, "s_mid": 0.10, "edge_pt": [0.08, 0.22], "zb": 0.80, "sq_ul": 0.3, "set": [0.15, 0.17, 0.764, 135, 4], "phi": 170, "draw": 0.10,
     "Fp": [5.0, 15.0], "Tp": 4.0, "deep": [0.03, 0.06], "kf": 0.12, "stroke": 0.10, "Ts": 3.0, "log": 0.25, "upto": "hold", "pitch": 0.0, "keep": 70, "k_after": "trunk_home", "jhome": 2}
SP = {**D, **json.loads(os.environ.get("H9", "{}"))}
ST = {"phase": "reach"}
EDGE = np.array([0.0, -0.0325, 0.011])          # blade edge line (tool frame): EDGE + s * x


def R_use(psi_deg, pitch_deg=0.0):
    """Tool rotation edge-down: tip along (-sin psi, cos psi, 0) (psi 0 = away, + = toward the left), pitch + = tip down."""
    s, c = math.sin(math.radians(psi_deg)), math.cos(math.radians(psi_deg))
    R = np.column_stack([(-s, c, 0.0), (0.0, 0.0, 1.0), (c, s, 0.0)])
    return FH.rot_about(R[:, 2], -math.radians(pitch_deg)) @ R


def stations(tf, q, X):
    """Pad / link stations along the handle (mm from the handle centre toward the tip) of a posture at X."""
    W = tf.place(q, X)
    out = {}
    for f in ("thumb",) + TF.FINGERS4:
        b = tf.links(f)[-1]
        pad = np.mean([tf.d.geom_xpos[g] for g in tf.geoms[b]], axis=0)
        pl = X[0].T @ (W.R.T @ (pad - W.p) - X[1]) - tf.hc
        out[f[:2]] = (round(float(pl @ tf.tip) * 1e3), round(tf.dist([b]) * 1e3, 1))
    return out


def scan(ctx, tf, X, qf, R0, p0):
    pass


def build(ctx, info):
    tf = TF.ToolFist(ctx, "R", "knife", "knife_handle", extra=("knife_blade",), gamma=SP["gam"], rho=SP.get("rho", 0.0), pc=tuple(SP["pc"]), station=SP["st"])
    o = ctx.scene.obj("knife")
    R0, p0 = np.asarray(o.R, float), np.asarray(o.pos, float)
    print("KNIFE rest p", np.round(p0, 4), "roll deg", round(math.degrees(math.atan2(R0[2, 1], R0[2, 2])), 1), "tip", np.round(R0[:, 0], 3), flush=True)
    X = tf.X()
    qf, rep = tf.close(X)
    print("FIST", {k: v for k, v in rep.items()}, flush=True)
    s = "R"
    if SP.get("scan"):
        scan(ctx, tf, X, qf, R0, p0)
    rth = tf.thumb_to(qf, X, phi=SP["phi"], s_rng=(-0.01, 0.06))
    print("THUMB gap mm / phi / station mm / pen mm", rth, {j[8:]: round(math.degrees(qf[j])) for j in qf if "thumb" in j}, "STATIONS", stations(tf, qf, X), flush=True)
    q_pre = tf.pre_shape(X, qf)
    print("PRE", {f: (round(math.degrees(q_pre[f"R_{f}_mcp_flex"])), round(q_pre[f"R_{f}_curl"], 2)) for f in TF.FINGERS4}, flush=True)
    q_sq = tf.squeeze(qf, *SP["sq"])
    for f in ("ring", "little"):
        q_sq[f"R_{f}_curl"] += SP["sq_ul"]
    ctx.kin.sync(ctx.obs["mj_qpos"])
    eff = {f"R_{f}": float(SP["eff"]) for f in FH.FINGERS}
    ko = FH.keep_outs(ctx, "R", finger_table_m=0.002)
    ko_use = FH.keep_outs(ctx, "R")
    # use poses: the blade crosses the board's right edge (x = xe) tip-up by -pitch deg, so the load is a point at station s
    mid = np.array([SP["edge_pt"][0], SP["edge_pt"][1], SP["zb"]])
    if SP.get("scan"):
        for psi in (15, 30, 45):
            for pit in (-4, -10, -16):
                yc = mid[1]
                R = R_use(psi, pit)
                P = IH.wrist_for(X, np.array([mid[0], yc, mid[2] + 0.005]) - R @ (EDGE + [SP["s_mid"], 0.0, 0.0]), R)
                so = FH.solve(ctx, "R", P, q_sq, ko_use, restarts=True, trunk=True)
                r = PS.score(ctx, "R", so)
                lean = sum(math.degrees(v) for k, v in so.targets.items() if k.endswith("_flex") and k[0] in "SC")
                print(f"USE psi {psi} pitch {pit}: " + PS.row("", r)[:150] + f" lean {lean:.0f} wrist {np.round(P.p, 2)}", flush=True)
        ctx.kin.sync(ctx.obs["mj_qpos"])
    ST.update(tf=tf, X=X, p0=p0.copy(), R0=R0.copy(), mid=mid)

    def use_pose(Xh, s_at, dz, slide=0.0, pitch=None):
        """Wrist pose: blade station (s_at - slide) on the edge at the chord centre, edge dz above the board."""
        R = R_use(SP["psi"], SP["pitch"] if pitch is None else pitch)
        return IH.wrist_for(Xh, mid + [0.0, 0.0, dz] - R @ (EDGE + [s_at - slide, 0.0, 0.0]), R)

    import contextlib

    @contextlib.contextmanager
    def _pjc(c):        # opt-in knob pick_jcc: IK joint cost on the R clavicle elevation for the knife-PICK solves only (no shrug at the pick; the use / cut solves keep their defaults)
        v, old = SP.get("pick_jcc"), c.kin.solve_defaults.get("joint_cost")
        if v:
            c.kin.solve_defaults["joint_cost"] = {"clav_elev": float(v)}
        try:
            yield
        finally:
            if v:
                if old is None:
                    c.kin.solve_defaults.pop("joint_cost", None)
                else:
                    c.kin.solve_defaults["joint_cost"] = old

    def solve_set(c, Xh, poses, hq, seed, ko_, tag):
        out, sd = [], seed
        for nm, P in poses:
            so = FH.solve(c, "R", P, hq, ko_, seed=sd, iters=200, restarts=False)
            r = PS.score(c, "R", so)
            sd = {**FH.arm_q(so, "R", hq), **ST["TR"]}
            out.append(sd)
            print("KNOT", tag, PS.row(nm, r)[:170], flush=True)
        c.kin.sync(c.obs["mj_qpos"])
        return out

    def k_reach(c):
        G = tf.wrist_for(X, p0, R0)
        if SP.get("g_off"):     # pick-pose offset (world dp m, rotation vector rad): the hand pose the tuned grip was taken at (its trunk sat ~0.5 deg per joint off its command)
            rv_ = np.asarray(SP["g_off"].get("rv", [0, 0, 0]), float); an_ = float(np.linalg.norm(rv_))
            G = Pose(np.asarray(G.p, float) + np.asarray(SP["g_off"].get("dp", [0, 0, 0]), float), (FH.rot_about(rv_ / an_, an_) @ np.asarray(G.R)) if an_ > 1e-9 else G.R)
        Pu = use_pose(X, SP["s_mid"], 0.06)
        su = FH.solve(c, "R", Pu, q_sq, ko_use, restarts=True, trunk=True)
        ru = PS.score(c, "R", su)
        TR = {k: v for k, v in su.targets.items() if k[:2] not in ("R_", "L_")}
        ST["TR"] = TR
        ST["q_use0"] = {**FH.arm_q(su, "R", q_sq), **TR}
        print("KNOT use(trunk)", PS.row("hold", ru)[:170], "trunk", {k: round(math.degrees(v), 1) for k, v in TR.items() if abs(v) > 0.01}, flush=True)
        up = np.array([0.0, 0.0, 1.0])
        with _pjc(c):
            qs = solve_set(c, X, [("lift", Pose(G.p - R0[:, 0] * SP["draw"] + up * SP["lift"], G.R)), ("pick", Pose(G.p + up * SP["gap"], G.R)), ("above", Pose(G.p + up * SP["up"], G.R))]
                           + ([] if SP.get("pick_jcc_novia") else [("via", Pose(G.p + np.asarray(SP["via"], float), G.R))]), q_pre, None, ko, "pick")
        if SP.get("pick_jcc_novia") == 2:    # via from the DEFAULT chain (lift -> pick -> above -> via, no clavicle cost)
            qs += [solve_set(c, X, [("lift", Pose(G.p - R0[:, 0] * SP["draw"] + up * SP["lift"], G.R)), ("pick", Pose(G.p + up * SP["gap"], G.R)), ("above", Pose(G.p + up * SP["up"], G.R)),
                                    ("via", Pose(G.p + np.asarray(SP["via"], float), G.R))], q_pre, None, ko, "pick")[3]]
        elif SP.get("pick_jcc_novia"):     # the via knot (hand rising past the table edge) keeps the default IK (no clavicle cost: the low-shoulder path drags a knuckle on the table edge)
            qs += solve_set(c, X, [("via", Pose(G.p + np.asarray(SP["via"], float), G.R))], q_pre, qs[2], ko, "pick")
        ST.update(G=G, q_lift={**qs[0], **q_sq}, q_pick=qs[1], q_above=qs[2])
        return [qs[3], qs[2]]

    def k_down(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        Wm = np.array(k.wrist("R").p)
        k.set_commanded(c.cmd.targets); k._fk()
        e = Wm - np.array(k.wrist("R").p)
        G = ST["G"]
        with _pjc(c):
            so = FH.solve(c, "R", Pose(G.p - e + [0.0, 0.0, SP["gap"]], G.R), q_pre, ko, seed=ST["q_pick"], iters=150, restarts=False)
        print("KNOT aim: arrival error mm", np.round(e * 1e3, 1), "pick err", round(PS.score(c, "R", so).get("err_mm", 0), 1), flush=True)
        ST["e"] = e
        c.kin.sync(c.obs["mj_qpos"])
        ST["phase"] = "down"
        return [{**FH.arm_q(so, "R", q_pre), **ST["TR"]}]

    def k_lift(c):
        G, e = ST["G"], ST["e"]
        ST["phase"] = "lift"
        back = -R0[:, 0] * SP["draw"]
        ks = [("draw", Pose(G.p - e + back + (R0[:, 2] * 0.003 if SP.get("lift_n") else np.array([0.0, 0.0, 0.004])), G.R))]
        if SP.get("lift_n"):      # angled dock: leave the slot along its normal first (5 mm lips), then up
            ks.append(("liftn", Pose(G.p - e + back + R0[:, 2] * float(SP["lift_n"]), G.R)))
        ks.append(("lift", Pose(G.p - e + back + R0[:, 2] * float(SP.get("lift_n", 0.0)) + [0.0, 0.0, SP["lift"]], G.R)))
        with _pjc(c):
            qs = solve_set(c, X, ks, q_sq, ST["q_pick"], ko, "lift")
        return qs

    def k_hold(c):
        Xm = IH.measure(c, "R", "knife")[:2]
        ST["Xm"] = Xm
        print("INHAND after lift: rot vs fist X deg", round(TF.ang_deg(Xm[0], X[0]), 1), "dp mm", np.round((Xm[1] - X[1]) * 1e3, 1), "z mm", round((c.scene.obj("knife").pos[2] - p0[2]) * 1e3), flush=True)
        print("PALM normal (world) in the use pose", np.round(use_pose(Xm, SP["s_mid"], 0.06).R @ tf.P, 2), flush=True)
        Pm = use_pose(Xm, SP["s_mid"], 0.06)
        G = ST["G"]
        Pa = Pose(0.5 * (G.p + [0.0, 0.0, SP["lift"]] + Pm.p) + [0.0, 0.0, 0.03], IH.slerp(G.R, Pm.R, 0.5))
        qs = solve_set(c, Xm, [("hold", Pm)], q_sq, ST["q_use0"], ko_use, "use")
        qm = solve_set(c, Xm, [("mid", Pa)], q_sq, qs[0], ko_use, "use")
        ST["q_hold"] = qs[0]
        ST["phase"] = "hold"
        return [qm[0], qs[0]]

    def press_knots(deep, slide0, slide1):
        def fn(c):
            ST["phase"] = f"press{deep}_{slide1 - slide0:+.2f}"
            Xm = ST["Xm"]
            A = solve_set(c, Xm, [("A0", use_pose(Xm, SP["s_mid"], 0.005, slide0)), ("A1", use_pose(Xm, SP["s_mid"], 0.005, slide1))], q_sq, ST["q_hold"], ko_use, "pressA")
            B = [solve_set(c, Xm, [("B", use_pose(Xm, SP["s_mid"], -deep, sl))], q_sq, a, FH.keep_outs(c, "R", table=False), "pressB")[0] for a, sl in zip(A, (slide0, slide1))]
            return A, B
        return fn

    def k_set(c):
        ST["phase"] = "set"
        Xm = IH.measure(c, "R", "knife")[:2]
        ST["Xs"] = Xm
        print("INHAND before set-down: rot vs lift deg", round(TF.ang_deg(Xm[0], ST["Xm"][0]), 1), "dp mm", np.round((Xm[1] - ST["Xm"][1]) * 1e3, 1), flush=True)
        x, y, z, yaw, pit = SP["set"]
        Rs = FH.rot_about([0, 0, 1.0], math.radians(yaw)) @ FH.rot_about([0, 1.0, 0], math.radians(pit))
        Ga = IH.wrist_for(Xm, [x, y, z + 0.05], Rs)
        Gd = IH.wrist_for(Xm, [x, y, z], Rs)
        Wn = c.kin.wrist("R")
        Gm = Pose(0.5 * (Ga.p + Wn.p) + [0.0, 0.0, 0.03], IH.slerp(np.asarray(Wn.R), Ga.R, 0.5))
        qs = solve_set(c, Xm, [("s_mid", Gm), ("s_above", Ga), ("s_down", Gd)], q_sq, None, ko, "set")
        return qs

    def k_away(c):
        ST["phase"] = "away"
        G = ST["G"]
        W = c.kin.wrist("R")
        qs = solve_set(c, X, [("up", Pose(np.asarray(W.p) + [0.0, 0.0, 0.05], np.asarray(W.R))), ("via", Pose(G.p + np.asarray(SP["via"], float), G.R))], q_pre, None, ko, "away")
        return qs

    def ph(name):
        def f(c):
            ST["phase"] = name
            ST["Xref"] = IH.measure(c, "R", "knife")[:2]
            return 1.0
        return f

    Fkb = lambda c: WP.pair_force(c, "knife", "anvil")
    T = SP["T"]
    steps = [Step("k_reach", FH.JointPath("R", k_reach, T[0], efforts=eff, name="k_reach"), lane="R"),
             Step("k_down", FH.JointPath("R", k_down, T[1], efforts=eff, name="k_down", hold_s=0.1,
                                         until=lambda c: FH.link_force(c, "R", "knife", palm=True) > 1.0), lane="R", after="k_reach"),
             Step("k_close", FH.HandTo("R", q_sq, T=T[2], efforts=eff, name="k_close"), lane="R", after="k_down"),
             Step("k_lift", FH.JointPath("R", k_lift, T[3], efforts=eff, name="k_lift", hold_s=0.4), lane="R", after="k_close")]
    if SP.get("park"):          # keep the knife at the lift pose (clear of the board) until sim time SP["park"]
        steps += [Step("k_park", FH.JointPath("R", k_lift, 0.5, efforts=eff, name="k_park", hold_s=float(SP["park"]), timeout_s=float(SP["park"]) + 4.0,
                                              until=lambda c: c.t > float(SP["park"])), lane="R", after="k_lift")]
    if SP["upto"] in ("all", "hold", "press"):
        steps += [Step("k_hold", FH.JointPath("R", k_hold, T[4], efforts=eff, name="k_hold", hold_s=float(SP["hold"])), lane="R", after="k_park" if SP.get("park") else "k_lift")]
        if SP.get("keep"):
            steps += [Step("k_keep", FH.JointPath("R", k_hold, 0.5, efforts=eff, name="k_keep", hold_s=float(SP["keep"]), timeout_s=float(SP["keep"]) + 4.0), lane="R", after="k_hold")]
    if SP.get("cut"):          # sawing cuts through the tomato, force-limited (knife on tomato + board)
        def Fcut(c):
            return sum(float(k_["force"]) for k_ in c.obs["contacts"] if ("knife" in (k_["a"], k_["b"])) and
                       any(str(n).startswith(("tomato", "board")) for n in (k_["a"], k_["b"]) if n != "knife"))

        def _cut_geo(c, off):
            o = c.scene.obj("tomato")
            tp, Rt = np.asarray(o.pos, float), np.asarray(o.R, float)
            ax = math.degrees(math.atan2(Rt[1, 0], Rt[0, 0]))
            if SP.get("psi_auto"):  # noqa                            # blade normal along the lattice axis (tomato x), folded near the hold psi, per cut
                pc = SP.get("psi0", 40.0) + ((ax - SP.get("psi0", 40.0) + 90.0) % 180.0 - 90.0)
                SP["psi"] = min(max(pc, float(SP.get("psi_min", -90))), float(SP.get("psi_max", 90)))
            if SP.get("tframe"):                              # cut planes along the tomato's own x axis from its current pose
                return tp + Rt[:, 0] * off, float(SP.get("tom_h", 0.066)), [(-0.5 * float(SP.get("saw", 0.06)) if i % 2 == 0 else 0.5 * float(SP.get("saw", 0.06))) for i in range(int(SP.get("nstk", 4)) + 1)], ax
            psi = math.radians(SP["psi"]); nrm = np.array([math.cos(psi), math.sin(psi), 0.0])
            if "tp0" not in ST:
                ST["tp0"] = tp.copy()                         # cut planes from the tomato's first pose (slices may shift the root)
            L, n = float(SP.get("saw", 0.06)), int(SP.get("nstk", 4))
            sl = [(-0.5 * L if i % 2 == 0 else 0.5 * L) for i in range(n + 1)]
            return ST["tp0"] + nrm * off, float(SP.get("tom_h", 0.066)), sl, ax

        def _sep(c):
            ii = c.obs.get("extra", {}) if isinstance(c.obs.get("extra"), dict) else {}
            try:
                return float(ii.get("tomato_cut_sep", 0.0))
            except (TypeError, ValueError):
                return 0.0

        def _until_sep(c):                                    # end the pass once it separated an interface
            return bool(SP.get("until_sep")) and "sep0" in ST and _sep(c) > ST["sep0"] + 0.5

        def pre_knots(off):
            def fn(c):
                m0, h, sl, ax = _cut_geo(c, off)
                Xm = IH.measure(c, "R", "knife")[:2]
                ST["Xm"] = Xm
                ks = []
                if "mid_prev" in ST:                          # lift straight out of the last cut first
                    mid[:] = ST["mid_prev"]
                    ks.append(("lift", use_pose(Xm, SP["s_mid"], h + float(SP.get("pre_dz", 0.02)), sl[0])))
                mid[:] = m0
                ks.append(("pre", use_pose(Xm, SP["s_mid"], h + float(SP.get("pre_dz", 0.02)), sl[0])))
                ST["D"] = m0 + [0.0, 0.0, h + float(SP.get("pre_dz", 0.02))]
                ST["phase"] = f"cut{off:+.3f}"
                print(f"CUT off {off:+.3f} tomato x-az {ax:.0f} psi {SP['psi']:.1f} plane {np.round(m0, 3).tolist()}", flush=True)
                return solve_set(c, Xm, ks, q_sq, ST["q_hold"], ko_use, "cutP")
            return fn

        def cut_knots(off):
            def fn(c):
                m0, h, sl, ax = _cut_geo(c, off)
                ST["sep0"] = _sep(c)                          # separations at the pass start (until_sep)
                o = c.scene.obj("knife")
                Ea = np.asarray(o.pos, float) + np.asarray(o.R, float) @ (EDGE + [SP["s_mid"] - sl[0], 0.0, 0.0])
                e = Ea - ST["D"]
                m1 = m0.copy()
                m1[:2] -= float(SP.get("corr", 1.0)) * e[:2]
                mid[:] = m1
                ST["mid_prev"] = m1.copy()
                Xm = IH.measure(c, "R", "knife")[:2]
                ST["Xm"] = Xm
                print(f"CUT corr off {off:+.3f} edge err mm {np.round(e * 1e3).astype(int).tolist()}", flush=True)
                A = solve_set(c, Xm, [(f"A{i}", use_pose(Xm, SP["s_mid"], h + 0.008, s_)) for i, s_ in enumerate(sl)], q_sq, ST["q_hold"], ko_use, "cutA")
                ko2 = FH.keep_outs(c, "R", table=False)
                B = [solve_set(c, Xm, [("B", use_pose(Xm, SP["s_mid"], -float(SP.get("cdeep", 0.015)), s_))], q_sq, a, ko2, "cutB")[0] for a, s_ in zip(A, sl)]
                return A, B
            return fn
        prev = "k_hold"
        for i, off in enumerate(SP.get("offs", [0.0])):
            steps += [Step(f"cp{i}", FH.JointPath("R", pre_knots(float(off)), float(SP.get("Tp_", 1.2)), efforts=eff, name=f"cp{i}", hold_s=0.2), lane="R", after=prev),
                      Step(f"cut{i}", FP.ForcePath("R", cut_knots(float(off)), float(SP.get("Tc", 6.0)), Fcut, target=float(SP.get("Fc", 4.0)), k=SP["kf"], b0=0.0,
                                                   efforts=eff, name=f"cut{i}", profile="trap", active=(1, int(SP.get("nstk", 4)) + 1), until=_until_sep, timeout_s=float(SP.get("Tc", 6.0)) + 4.0), lane="R", after=f"cp{i}")]
            prev = f"cut{i}"
        if SP.get("lay"):         # lay the knife flat on the board (roll chosen by IK error / forearm), release, away, home
            def k_lay(c):
                ST["phase"] = "set"
                Xm = IH.measure(c, "R", "knife")[:2]
                x, y, z, yaw, pit = SP["lay"]
                best = None
                for yaw, roll in [(yw, rl) for yw in SP.get("lyaws", [yaw]) for rl in SP.get("rolls", (0.0, 180.0))]:
                    Rs = FH.rot_about([0, 0, 1.0], math.radians(yaw)) @ FH.rot_about([0, 1.0, 0], math.radians(pit)) @ FH.rot_about([1.0, 0, 0], math.radians(roll))
                    Ga, Gd = IH.wrist_for(Xm, [x, y, z + 0.05], Rs), IH.wrist_for(Xm, [x, y, z], Rs)
                    Wn = c.kin.wrist("R")
                    Gu = Pose(np.asarray(Wn.p) + [0.0, 0.0, float(SP.get("lup", 0.06))], np.asarray(Wn.R))   # clear the tomato top first
                    qs = solve_set(c, Xm, [("l_up", Gu), ("l_above", Ga), ("l_down", Gd)], q_sq, ST["q_hold"], ko, f"lay{roll:.0f}")
                    so = FH.solve(c, "R", Gd, q_sq, ko, seed=qs[-1], iters=100, restarts=False)
                    e = PS.score(c, "R", so).get("err_mm", 99.0)
                    c.kin.sync(c.obs["mj_qpos"])
                    print(f"LAY yaw {yaw:.0f} roll {roll:.0f} err mm {e:.1f} pron {math.degrees(qs[-1].get('R_forearm_pron', 0.0)):.0f}", flush=True)
                    if best is None or e < best[0] - 3.0:
                        best = (e, qs)
                return best[1]
            def lay_until(c):
                return ST["phase"] == "set" and abs(float(np.asarray(c.scene.obj("knife").R, float)[2, 2])) > float(SP.get("flat_c", 0.94)) and (WP.pair_force(c, "knife", "board") > 0.5 or FH.link_force(c, "R", "table") > 1.0)
            Tl = SP.get("Tl", [2.4, 0.6, 1.4, 1.6])
            steps += [Step("k_lay", FH.JointPath("R", k_lay, Tl[0], efforts=eff, name="k_lay", hold_s=0.3, until=lay_until), lane="R", after=prev),
                      Step("k_open", FH.HandTo("R", q_pre, T=Tl[1], name="k_open"), lane="R", after="k_lay"),
                      Step("k_away", FH.JointPath("R", lambda c: solve_set(c, X, [("up", Pose(np.asarray(c.kin.wrist("R").p) + [0.0, 0.0, 0.06], np.asarray(c.kin.wrist("R").R)))], q_pre, None, ko, "away"), Tl[2], name="k_away", hold_s=0.1), lane="R", after="k_open"),
                      Step("k_home", Home("R", T=Tl[3]), lane="R", after="k_away")]
    if SP["upto"] in ("all", "press"):
        steps += [Step("p5", FP.ForcePath("R", press_knots(SP["deep"][0], 0.0, 0.02), SP["Tp"], Fkb, target=SP["Fp"][0], k=SP["kf"], b0=0.1, efforts=eff, name="p5", profile="trap", active=(0, 2)), lane="R", after="k_hold"),
                  Step("p15", FP.ForcePath("R", press_knots(SP["deep"][1], 0.02, 0.0), SP["Tp"], Fkb, target=SP["Fp"][1], k=SP["kf"], b0=0.3, efforts=eff, name="p15", profile="trap", active=(0, 2)), lane="R", after="p5"),
                  Step("s5", FP.ForcePath("R", press_knots(SP["deep"][0], 0.0, SP["stroke"]), SP["Ts"], Fkb, target=SP["Fp"][0], k=SP["kf"], b0=0.3, efforts=eff, name="s5", profile="trap", active=(0, 2)), lane="R", after="p15")]
    if SP["upto"] == "all":
        steps += [Step("k_set", FH.JointPath("R", k_set, 3.0, efforts=eff, name="k_set", hold_s=0.3, until=lambda c: ST["phase"] == "set" and (WP.pair_force(c, "knife", "board") > 0.5 or FH.link_force(c, "R", "table") > 1.0)), lane="R", after="s5"),
                  Step("k_open", FH.HandTo("R", q_pre, T=0.7, name="k_open"), lane="R", after="k_set"),
                  Step("k_away", FH.JointPath("R", k_away, 1.6, name="k_away", hold_s=1.0), lane="R", after="k_open")]
    return steps


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return Plan(*build(ctx, info))

    def act(self, obs):
        a = super().act(obs)
        t = float(obs["t"])
        if self.ex is not None and "tf" in ST and t >= ST.get("tlog", 0.0):
            ST["tlog"] = t + SP["log"] - 1e-6
            try:
                self._log(self.ex.ctx, ST["tf"], obs, t)
            except Exception:
                import traceback; print("LOGERR", traceback.format_exc()[-600:], flush=True)
        return a

    def _log(self, c, tf, obs, t):
        Xn = IH.measure(c, "R", "knife")[:2]
        o = c.scene.obj("knife")
        Rk = np.asarray(o.R, float)
        cur = ST["phase"]
        if cur != ST.get("cur"):
            ST["cur"], ST["Xref"] = cur, Xn
        fr = {f[:2]: round(FH.link_force(c, "R", "knife", finger=f), 1) for f in ("thumb", "index", "middle", "ring", "little")}
        mar = tf.joint_margins(c)
        jm = min(mar, key=mar.get)
        wm = min((v for k, v in mar.items() if "wrist" in k or "forearm" in k), default=99)
        edge_dn = math.degrees(math.acos(float(np.clip(-Rk[2, 1], -1, 1))))        # angle of the edge direction (-y tool) from straight down
        fb = WP.pair_force(c, "knife", "anvil")
        if cur.startswith("cut"):
            ii = c.obs.get("extra", {}) if isinstance(c.obs.get("extra"), dict) else {}
            print(f"CUTLOG t {t:.2f} {cur} F {sum(float(k_['force']) for k_ in c.obs['contacts'] if 'knife' in (k_['a'], k_['b']) and any(str(n).startswith('tomato') for n in (k_['a'], k_['b']))):.1f} Fb {WP.pair_force(c, 'knife', 'board'):.1f} edge_s {np.round((np.asarray(o.pos) + Rk @ (EDGE + [SP['s_mid'], 0.0, 0.0]) - np.asarray(c.scene.obj('tomato').pos)) * 1e3).astype(int).tolist()} intact {ii.get('tomato_cut_intact', '?')} sep {ii.get('tomato_cut_sep', '?')}", flush=True)
        if SP.get("dbg") and cur.startswith("press"):
            print("PAIRS", sorted({(k_["a"], k_["b"], round(k_["force"], 1)) for k_ in obs["contacts"] if "knife" in (k_["a"] + k_["b"]) and "Hand" not in (k_["a"] + k_["b"])}), [k for k in obs["contacts"][0]], flush=True)
        cop = ""
        if fb > 0.2:
            pts = [(np.asarray(k_["point"], float), float(k_["force"])) for k_ in obs["contacts"] if {k_["a"], k_["b"]} == {"knife", "anvil"} and "point" in k_]
            if pts:
                pw = sum(p * f for p, f in pts) / max(sum(f for _, f in pts), 1e-9)
                cop = f" cop_s {float((Rk.T @ (pw - np.asarray(o.pos)))[0]) * 1e3:.0f}"
        print(f"L t {t:.2f} {cur} z {(o.pos[2] - ST['p0'][2]) * 1e3:.0f} rX {TF.ang_deg(Xn[0], ST['X'][0]):.1f} rRef {TF.ang_deg(Xn[0], ST['Xref'][0]):.1f} dRef {np.round((Xn[1] - ST['Xref'][1]) * 1e3).astype(int).tolist()} edge {edge_dn:.0f} F {fr} palm {FH.link_force(c, 'R', 'knife', palm=True):.1f} tbl {WP.pair_force(c, 'knife', 'table'):.1f} anv {fb:.1f}{cop} ht {FH.link_force(c, 'R', 'table') + FH.link_force(c, 'R', 'board'):.1f} jmin {jm[2:]} {mar[jm]:.0f} wr {wm:.0f}", flush=True)
        c.kin.sync(obs["mj_qpos"])


FH.dump_log_hook(Policy)
