"""load_washer body reference (2026-12-13: + a MEASURED flap check after the flick (towel z max > 0.80 / >= 3 verts within 3 cm of an L hand body / > 0.5 N contact) -> re-flick up to 2x, so Rise 1 never drags the towel out; 2026-12-13, task v8: basket 6 cm right + 8 cm higher; R pick fingers ay 0, pass grid toward the body hx -0.04 hy -0.10, no R counterweight in the L LowReach (oarm 0), second Rise with the L arm held (rfix), retract 6 cm straight back, a wrist flick (flex +0.6 rad and back, 1.6 s) after the release so no towel flap stays in the opened hand; the door swept to ~77 deg (swx -0.565) and closed by the edge2 route + via (35 deg push). Built on dev plans of 2026-12-12 and earlier). Chain (official start): L opens the door by its bar + backhand sweep, R heap pick in the basket, R -> L pass at the midline (SB.pass_search, wide grid), R home (armclear.home), L front hinge (standing.LowReach) + second LowReach through the porthole, LIFT inside the drum, DUMP (fingers tipped down), thumb-first release, straight up, Rise x2 with the hand pulled back, L home. Towel only (the shirt and the door close are not in the chain). Dev knobs by env LW_KV (json); DEFAULTS = the baked config."""
import json, os, sys, math
from pathlib import Path
import numpy as np
for _p in (Path(__file__).resolve().parents[1],):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from _lib import clothpinch as CP, clothpick as CK, clothrelease as CR, finehand as FH, laundryxfer as LX, standbal as SB  # noqa: E402
from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.reach import commanded  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

DEFAULTS = {'stages': 'door,push,towel,close', 'clmode': 'edge2', 'Tclr': 4.5, 'Tcl': 0.4, 'clfl': 35.0, 'clq': -5, 'clvia': 1, 'swx': -0.565, 'ibox': 0, 'upi': 3, 'plat': 4.0, 'armfirst': 0, 'rhome': 'ac', 'lfy': -0.05, 'lfz': 1.02, 'deep': 1, 'stuff': 0, 'ldy': 0.26, 'ldz': 1.06, 'llaz': 0.3, 'lldy': 0.02, 'Tlift': 2.2, 'llift': 1.09, 'lowz': 0.0, 'lclr': 0.1, 'ldump': 0.88, 'ldaz': -0.3, 'lout': 0.06, 'Tdump': 2.4, 'lretr': 0.06, 'lretx': 0.0, 'ay': 0.0, 'hx': -0.04, 'hy': -0.10, 'oarm': 0, 'rfix': 1, 'flick': [0.0, 0.6, 1.6], 'reflick': {'n': 2}}
KV = {**DEFAULTS, **json.loads(os.environ.get("LW_KV", "{}"))}
DOOR = "laundry_washer_door"
Z = np.array([0.0, 0.0, 1.0])
BODY_SKIP = ("Spine", "Chest", "Neck", "Head", "R_hip", "R_knee", "R_ankle", "R_toe", "L_hip", "L_knee", "L_ankle", "L_toe")


def g(k, d):
    return type(d)(KV[k]) if k in KV else d


class Mon(LX.Skill):
    name = "mon"

    def __init__(self, D):
        self.D, self.n = D, 0

    def start(self, ctx):
        pass

    def step(self, ctx):
        self.n += 1
        if self.n % 15 == 0:
            fr = []
            for nm in ("towel", "shirt"):
                V = CP.cloth_verts(ctx, nm)
                fr.append(float(((V[:, 0] > -0.703) & (V[:, 0] < -0.203) & (V[:, 1] > 0.02) & (V[:, 2] > 0.68) & (V[:, 2] < 1.18)).mean()))
            print("MON t %.2f door %.1f drum towel %.2f shirt %.2f" % (ctx.t, math.degrees(self.D.q(ctx)), fr[0], fr[1]), flush=True)
            if self.n % 60 == 0:
                V = CP.cloth_verts(ctx, "towel")
                o = ~((V[:, 0] > -0.703) & (V[:, 0] < -0.203) & (V[:, 1] > 0.02) & (V[:, 2] > 0.68) & (V[:, 2] < 1.18))
                try:
                    pl_ = CR.live_frame(ctx, "L")["pad"]
                    print("MON towel z %.3f..%.3f y %.3f..%.3f Lpad %s" % (V[:, 2].min(), V[:, 2].max(), V[:, 1].min(), V[:, 1].max(), np.round(pl_, 3).tolist()), flush=True)
                except Exception as e_:
                    print("MON diag err", e_, flush=True)
                if 0 < o.mean() < 0.5:
                    print("MON towel outside n %d mean %s min %s max %s" % (o.sum(), np.round(V[o].mean(0), 3).tolist(), np.round(V[o].min(0), 3).tolist(), np.round(V[o].max(0), 3).tolist()), flush=True)
        return LX.Status.RUNNING


def pinch_pose(loc, c_w, u, a):
    q_open, c_loc, u_loc, a_loc = loc
    R = FH.frame(u_loc, CP.unit(u), a_loc, CP.unit(a))
    return Pose(np.asarray(c_w, float) - R @ c_loc, R)


HX, HZ = 0.06, 0.08    # v8: the basket sits 6 cm further right and 8 cm higher
HAMPER = [((0.58, -0.36, 0.865), (0.26, 0.20, 0.025)), ((0.345, -0.36, 1.00), (0.025, 0.20, 0.11)), ((0.815, -0.36, 1.00), (0.025, 0.20, 0.11)),
          ((0.58, -0.535, 1.00), (0.26, 0.025, 0.11)), ((0.58, -0.185, 1.00), (0.26, 0.025, 0.11))]          # tasks/load_washer/task.yaml hamper parts (world)
MACHINES = [((-0.453, 0.40, 0.68), (0.343, 0.40, 0.68)), ((0.453, 0.40, 0.68), (0.343, 0.40, 0.68))]          # washer / dryer cabinets (laundry_pair: w 0.686, d 0.80, top 1.36, gap 0.22)


def item_steps(ctx, cloth, after, D):
    """R heap pick in the basket -> lift -> carry to the midline pass point (SB.pass_search; R re-oriented, arms only, balance-checked)
    -> L straddle pinch on the strand under R's pads -> R lets go and homes -> L carries the item through the porthole, lowers, lets go,
    backs out. Everything planned lazily from the live cloth."""
    T = cloth[0]
    kc, kh = "cp" + T, "hp" + T
    st = {}
    U = ctx.info["constants"]["laundry"]["units"]["washer"]
    pc = np.asarray(U["porthole_centre_world"], float)
    locR = CP.open_shape(ctx, "R", 0.05, 1, "natural")
    locL = CP.open_shape(ctx, "L", g("lw0", 0.06), 1, "natural")
    q_homeR = commanded(ctx, FH.arm_names(ctx.info, "R", True))
    q_homeL = commanded(ctx, FH.arm_names(ctx.info, "L", False))
    armRn, armLn = set(FH.arm_names(ctx.info, "R", False)), set(FH.arm_names(ctx.info, "L", False))
    trunk0 = {n: q_homeR[n] for n in SB.trunk_names(ctx)}
    only = lambda q, names: {k: v for k, v in q.items() if k in names}

    def planR(c):
        V = CP.cloth_verts(c, cloth)
        cc = np.asarray(c.scene.obj(cloth).pos, float)
        p, u, _ = SB.heap_site(V, CP.unit(np.array([g("ux", 0.4), 1.0, 0.0])), floor=0.81 + HZ)
        print("PICK", cloth, "p", np.round(p, 3).tolist(), flush=True)
        def mk(trunk):
            pl = CP.plan_pinch(c, "R", p, Z, u, w0=0.05, a=CP.unit(np.array([0.0, g("ay", 0.6), -0.8])), h=0.012, pre=0.06, via=(0.0, 0.0, g("vz", 0.14)),
                               trunk=trunk, ko=FH.keep_outs(c, "R", table=False))
            Pv = Pose(pl["P_pre"].p + np.array([0.0, 0.0, g("vz", 0.14)]), pl["P_grasp"].R)
            CLh, bestu = SB.Clearance(c, "R", pl["q_open"], HAMPER), None
            UPC = ((g("upx", 0.30), None, g("upy", -0.62)), (0.26, None, -0.60), (0.34, None, -0.64), (0.20, 0.0, 0.03), (0.17, -0.05, 0.06))
            for (ux_, dy_, dz_) in UPC[g("upi", 0):]:
                if dy_ is None:     # absolute wrist point IN FRONT of the basket's front wall at z 1.08 (shoulder flexion, no adduction into the chest)
                    Pu = Pose(np.array([ux_, dz_, g("upz", 1.08)]), Pv.R)
                else:
                    Pu = Pose(np.array([ux_, Pv.p[1] + dy_, Pv.p[2] + dz_]), Pv.R)   # up beside the basket wall first
                ku, _ = LX.solve_knots(c, "R", [Pu], pl["q_open"], trunk=trunk, seed=pl["knots"][0], tag="pick up-knot")
                k0 = dict(pl["knots"][0], **ku[0])
                cl = CLh.min_knots([k0, pl["knots"][0]])
                print("PICK up-knot", (ux_, dy_, dz_), "clearance", cl, flush=True)
                bestu = (cl, k0)      # the first candidate (in front of the basket) is used; every candidate reads -5 cm at segment 0 (the
                break                 # START posture: the hanging forearm beside the basket wall), so the clearance cannot rank them
            k0 = bestu[1]
            tn_ = SB.trunk_names(c)
            kA = dict(k0, **commanded(c, tn_))    # the arm first, trunk held (otherwise the trunk turned the chest into the hanging R arm wedged at the basket wall, 565 N, stance lost)
            pl["knots"] = ([kA] if g("armfirst", 1) else []) + [k0] + pl["knots"]
            return pl
        bxs = ({"flex": (-1.0, 12.0), "lat": (-g("plat", 1.5), g("plat", 1.5)), "rot": (-8.0, 8.0)}, {"flex": (-1.0, 5.0), "lat": (-1.5, 1.5), "rot": (-3.0, 3.0)}, None)
        pl, rep = SB.plan_balanced(c, mk, lambda q: q["knots"], g("Trp", 2.8), tag="pick reach " + cloth, boxes=bxs)   # lat 4 -> 1.5 (chest into the hanging R arm 231-290 N)
        st["trunk_pick"] = rep["box"] is not None
        print("SB pick reach clearance (m, link, seg)", SB.Clearance(c, "R", pl["q_open"], HAMPER).min_knots(pl["knots"]), "balance ok", rep["ok"], "box", rep["box"], flush=True)
        st["plR"] = pl
        return pl

    PANEL = [((-0.688, 0.0, 0.68), (0.108, 0.02, 0.68)), ((-0.218, 0.0, 0.68), (0.108, 0.02, 0.68)),
             ((-0.453, 0.0, 1.2085), (0.127, 0.02, 0.1515)), ((-0.453, 0.0, 0.4015), (0.127, 0.02, 0.4015))]   # washer front, porthole = inscribed square
    G4 = ("upper", "forearm", "hand", "fingers")

    def ins_knots(c):             # R alone (no pass): up over the basket's left wall, to the porthole front, deep into the drum, down
        fr = CR.live_frame(c, "R")
        locG = (locR[0], fr["W"].R.T @ (np.asarray(fr["pad"], float) - fr["W"].p), locR[2], locR[3])
        q0 = dict(commanded(c, FH.arm_names(c.info, "R", True)))
        hq = dict(commanded(c, FH.hand_names(c.info, "R")))
        zi = pc[2] + g("iz", 0.08)
        a1 = CP.unit(np.array([g("iax", -0.5), g("iay", 0.8), g("iaz", -0.3)]))
        a0 = CP.unit(np.array([-0.3, 0.6, -0.6]))
        pts = [((g("v1x", 0.16), g("v1y", -0.48), g("v1z", 1.18)), a0),
               ((pc[0] + g("fx", 0.05), g("fy", -0.05), zi + 0.02), a1),
               ((pc[0] + g("ix", 0.0), g("iy", 0.22), zi), a1),
               ((pc[0] + g("ix", 0.0), g("iy", 0.22), zi - g("idn", 0.08)), a1)]
        ko = FH.keep_outs(c, "R", [(cc, h, G4, 0.01, "panel%d" % i) for i, (cc, h) in enumerate(PANEL)], table=False, cross_body=False)
        best = None
        from hoigenbench.skills import standing as ST
        tb_old = c.kin.solve_defaults.get("trunk_bounds")
        bx = g("ibox", 1)
        if bx == 0:
            c.kin.solve_defaults.pop("trunk_bounds", None)
        else:
            c.kin.solve_defaults["trunk_bounds"] = ST.trunk_box(c, {"flex": (-1.0, g("ifl", 20.0)), "lat": (-6.0, 6.0), "rot": (-g("irot", 12.0), g("irot", 12.0))})
        W = fr["W"]
        P1 = Pose(W.p + (np.asarray(pts[0][0], float) - np.asarray(fr["pad"], float)), W.R)     # knot 1: the lift's hand orientation, translated
        s1 = FH.solve(c, "R", P1, hq, ko, seed=dict(q0), iters=150, trunk=True, restarts=True, w_rot=g("iwr", 0.4))
        k1 = FH.arm_q(s1, "R", hq)
        e1 = round(float(s1.pos_err_true_m) * 1e3, 1)
        # mirror the gate's only balanced solution (probe qR: a (0, 1, -0.3), pads vertical (u = a x (z x a)), y 0.22, z +0.05):
        # the deep knot first (restarts), then the entrance + down knots seeded from it, then the path k1 -> entrance -> deep -> down.
        for a_c in (np.array([g("iax", 0.0), g("iay", 1.0), g("iaz", -0.3)]),):
            a_c = CP.unit(a_c)
            uu = CP.unit(np.cross(a_c, np.cross(Z, a_c)))
            Pd = pinch_pose(locG, (pc[0] + g("ix", 0.0), g("iy", 0.22), pc[2] + g("iz", 0.05)), uu, a_c)
            Pe = pinch_pose(locG, (pc[0] + g("ix", 0.0), g("ey", -0.04), pc[2] + g("iz", 0.05) + 0.03), uu, a_c)
            Pn = pinch_pose(locG, (pc[0] + g("ix", 0.0), g("iy", 0.22), pc[2] + g("iz", 0.05) - g("idn", 0.06)), uu, a_c)
            sd = None
            for sdd in (None, dict(k1), dict(q0)):
                x_ = FH.solve(c, "R", Pd, hq, ko, seed=sdd, iters=200, trunk=True, restarts=True, w_rot=g("iwr", 0.4))
                print("INS deep seed", "none" if sdd is None else "set", "err mm %.1f" % (float(x_.pos_err_true_m) * 1e3), flush=True)
                if sd is None or x_.pos_err_true_m < sd.pos_err_true_m:
                    sd = x_
            qd = FH.arm_q(sd, "R", hq)
            # diag: the probe's exact call (open hand, open-shape centre) at the same point
            qo, co, uo, ao = locR
            Ro = FH.frame(uo, uu, ao, a_c)
            xo = FH.solve(c, "R", Pose(np.array([pc[0] + g("ix", 0.0), g("iy", 0.22), pc[2] + g("iz", 0.05)]) - Ro @ co, Ro), qo, ko, trunk=True, restarts=True)
            print("INS diag probe-call err mm %.1f" % (float(xo.pos_err_true_m) * 1e3), "trunk_bounds", "trunk_bounds" in c.kin.solve_defaults, flush=True)
            print("INS diag solve_defaults", {k: (v if not hasattr(v, "__len__") or len(str(v)) < 120 else str(v)[:120]) for k, v in c.kin.solve_defaults.items()}, flush=True)
            print("INS diag sol fields", [a for a in dir(xo) if not a.startswith("_")][:30], "pos_err_m", getattr(xo, "pos_err_m", None), flush=True)
            sv = dict(c.kin.solve_defaults); c.kin.solve_defaults.clear()
            xz = FH.solve(c, "R", Pose(np.array([pc[0] + g("ix", 0.0), g("iy", 0.22), pc[2] + g("iz", 0.05)]) - Ro @ co, Ro), qo, ko, trunk=True, restarts=True)
            c.kin.solve_defaults.update(sv)
            print("INS diag probe-call with EMPTY solve_defaults err mm %.1f" % (float(xz.pos_err_true_m) * 1e3), flush=True)
            k_ = c.kin; k_.sync(c.obs["mj_qpos"]); k_.set_commanded(c.cmd.targets)
            print("INS diag shoulderR", np.round(k_.shoulder("R"), 3).tolist(), "shoulderL", np.round(k_.shoulder("L"), 3).tolist(), flush=True)
            if g("diag", 0):    # why is the live-state IK 300-390 mm off? plan-time body vs measured body vs keep-outs
                k_ = c.kin
                qp = np.asarray(c.obs["mj_qpos"], float)
                tgt = np.array([pc[0] + g("ix", 0.0), g("iy", 0.22), pc[2] + g("iz", 0.05)])
                Pp = Pose(tgt - Ro @ co, Ro)
                k_.sync(qp); k_._fk(); wm = np.asarray(k_.wrist("R").p); sm = np.asarray(k_.shoulder("R"))
                k_.sync(qp); k_.set_commanded(c.cmd.targets); k_._fk(); wc = np.asarray(k_.wrist("R").p); sc_ = np.asarray(k_.shoulder("R"))
                k_.sync(qp); k_.set_commanded(c.cmd.targets, skip=BODY_SKIP); k_._fk(); wb = np.asarray(k_.wrist("R").p); sb = np.asarray(k_.shoulder("R"))
                print("DIAG root", np.round(qp[:7], 3).tolist(), flush=True)
                print("DIAG wristR meas", np.round(wm, 3).tolist(), "cmd-all", np.round(wc, 3).tolist(), "cmd-arm", np.round(wb, 3).tolist(), flush=True)
                print("DIAG shR meas", np.round(sm, 3).tolist(), "cmd-all", np.round(sc_, 3).tolist(), "cmd-arm", np.round(sb, 3).tolist(), "dist to tgt", round(float(np.linalg.norm(tgt - sm)), 3), flush=True)
                big = []
                for n in c.info["actuator_names"]:
                    try:
                        a_ = k_.m.joint(n).qposadr[0]
                    except KeyError:
                        continue
                    dd = float(c.cmd.targets[c.cmd.index[n]]) - float(qp[a_])
                    if abs(dd) > math.radians(5) and not n[2:].split("_")[0] in ("index", "middle", "ring", "little", "thumb"):
                        big.append((n, round(math.degrees(dd), 1)))
                print("DIAG cmd-meas > 5 deg", big[:40], flush=True)
                def sm_(trunk, kos, seed=None):
                    k_.sync(qp); k_.set_commanded(c.cmd.targets, skip=BODY_SKIP)
                    if seed: k_.set_commanded(seed)
                    return k_.solve("R", Pp, trunk=trunk, keep_out=kos, hand_q=qo, iters=200, restarts=True, err="final", w_rot=0.4)
                for nm, fn in (("FH ko", lambda: FH.solve(c, "R", Pp, qo, ko, trunk=True, restarts=True)),
                               ("FH noko", lambda: FH.solve(c, "R", Pp, qo, [], trunk=True, restarts=True)),
                               ("meas trunk ko", lambda: sm_(True, ko)), ("meas trunk noko", lambda: sm_(True, [])),
                               ("meas notrunk ko", lambda: sm_(False, ko)), ("meas trunk ko seedhome", lambda: sm_(True, ko, only(q_homeR, armRn)))):
                    x = fn()
                    print("DIAG", nm, "err mm %.1f final %.1f" % (x.pos_err_true_m * 1e3, x.pos_err_final_m * 1e3), "lean", getattr(x, "lean_deg", None), "kov", getattr(x, "keepout_violation_m", None), "note", str(getattr(x, "note", ""))[:200], flush=True)
                raise SystemExit("S11mw diag done")
            se = FH.solve(c, "R", Pe, hq, ko, seed=dict(qd), iters=200, trunk=True, restarts=False, w_rot=g("ewr", 0.2))
            qe = FH.arm_q(se, "R", hq)
            sn = FH.solve(c, "R", Pn, hq, ko, seed=dict(qd), iters=200, trunk=True, restarts=False, w_rot=g("iwr", 0.4))
            qn = FH.arm_q(sn, "R", hq)
            kn = [k1, qe, qd, qn]
            er = [e1] + [round(float(x.pos_err_true_m) * 1e3, 1) for x in (se, sd, sn)]
            cl = SB.Clearance(c, "R", {}, HAMPER + PANEL + MACHINES[1:]).min_knots(kn)
            rb = SB.check_knots(c, kn, g("Tins", 5.0), load=(0.12, None), tag="ins cand", verbose=False)
            print("INS", cloth, "a", np.round(a_c, 2).tolist(), "err mm", er, "clear", cl, "balance ok", rb["ok"], flush=True)
            best = (0.0, kn, "d7")
        print("INS pick", best[2], flush=True)
        if tb_old is None:
            c.kin.solve_defaults.pop("trunk_bounds", None)
        else:
            c.kin.solve_defaults["trunk_bounds"] = tb_old
        kn = best[1]
        SB.check_knots(c, kn, g("Tins", 5.0), load=(0.12, None), tag="R insert " + cloth)
        tn = set(SB.trunk_names(c))
        kn = [{k: v for k, v in q.items() if k in armRn or k in tn} for q in kn]
        st["ins"] = kn
        return kn

    pk = dict(F_hold=g("Fh", 4.0), F_max=g("Fmax", 10.0), effort=0.7, verbose=0.0, lift_mm=40.0, T_press=2.5)
    sR, pinR = CK.pick_steps("R", cloth, planR, key=kc, lift=[(0.0, 0.0, 0.035), (g("l2x", -0.04), 0.0, g("lz", 0.20))], T_reach=g("Trp", 2.8), T_lift=1.4, hold_s=0.1,
                             pinch_kw=pk, mode="gather", depth=0.06, pre_lift=1.4, trim_kw={"f_fast": 0.5}, trunk=True, after=after)
    armR = ("R_arm", "trunk")
    held = lambda c: bool(c.blackboard.get(kc + "_held"))
    # the trunk back to its start posture after the lift (after the pick the shoulders are turned ~13 deg toward the basket and the
    # insert IK cannot undo it: 292-367 mm off; at t 0 the same call is 3.6 mm), the arm keeps its joints; the insert is planned after this
    tb_ = lambda c: [dict(commanded(c, FH.arm_names(c.info, "R", False)), **trunk0)]
    class HGate(LX.Skill):     # plan-time hinge / squat reach gate (LowPosturePlanner, feet planted, COM at the stance ref) from the measured body
        name = "hgate"
        claims = ()
        def start(self, c):
            from hoigenbench.skills import standing as ST
            ex = (c.obs or {}).get("extra") or {}
            ref = ex.get("stance_ref")
            print("HG stance_ref", ref, flush=True)
            for side in KV.get("gsides", ["L", "R"]):
                for mode in KV.get("gmodes", ["hinge", "mixed"]):
                    for cl in (None, {"w": 300.0, "margin": 0.01, "self": "all", "scene": True, "spine_dofs": ("Spine1_rot", "Spine2_rot", "Chest_rot"),
                                      "arm_dofs": ("clav_prot", "shoulder_rot", "forearm_pron"), "clav_elev_max_deg": 10.0}):
                        for x in KV.get("gxs", [-0.30, -0.38, -0.45]):
                            for y in KV.get("gys", [0.06, 0.14]):
                                for z in KV.get("gzs", [0.95]):
                                    pl = ST.LowPosturePlanner(c, side, mode, clear=cl)
                                    ca = float(ref[0]) if ref is not None else pl.com_ap()
                                    p0 = pl.palm().copy(); tgt = np.array([x, y, z]); xx = pl.x0(); r = None
                                    for k in range(1, 9):
                                        r = pl.solve(p0 + k / 8.0 * (tgt - p0), ca, x_init=xx); xx = r["x"]
                                    pen = pl.penetration() if cl else (None, None)
                                    tq = r["targets"]
                                    sp = sum(math.degrees(tq.get(n, 0.0)) for n in ("Spine1_flex", "Spine2_flex", "Chest_flex"))
                                    print("HG %s %s clr %d tgt (%.2f %.2f %.2f) hand_err %.1f mm com_ap %.3f (ref %.3f) feet %.1f mm pen %s hip %.0f knee %.0f spine %.0f sh_fl %.0f abd %.0f elb %.0f root_z %.3f" % (
                                        side, mode, cl is not None, x, y, z, r["hand_err_m"] * 1e3, r["com_ap"], ca, r["feet_err_m"] * 1e3, pen,
                                        math.degrees(tq.get("R_hip_flex", 0)), math.degrees(tq.get("R_knee_flex", 0)), sp,
                                        math.degrees(tq.get(side + "_shoulder_flex", 0)), math.degrees(tq.get(side + "_shoulder_abd", 0)), math.degrees(tq.get(side + "_elbow_flex", 0)),
                                        float(pl.d.qpos[pl.ra + 2])), flush=True)
            raise SystemExit("S11mw hgate done")
        def step(self, c):
            return LX.Status.DONE
    if g("hgate", 0):
        return sR + [Step("hgate", HGate(), lane="hgate", after=kc + "_lift")], kc + "_lift"
    def ready(h):                 # R "ready" posture = home with the elbow flexed, shoulder a little flexed / abducted (forearm off the basket wall)
        r = dict(h)
        for j, k_, d_ in (("R_elbow_flex", "rel", 0.9), ("R_shoulder_flex", "rsf", 0.10), ("R_shoulder_abd", "rsa", 0.12)):
            if j in r:
                r[j] = r[j] + g(k_, d_)
        return r

    def carry_knots(c):           # R: straight up over the basket wall, then to the pass pose (re-oriented), trunk back to its start targets
        pl = st["plR"]
        hx, hy, hz = g("hx", 0.04), g("hy", -0.06), g("hz", 1.22)
        fr = CR.live_frame(c, "R")                               # the giver's REAL pinch point = its index pad now (5 cm from the open shape's centre, a3)
        locG = (locR[0], fr["W"].R.T @ (np.asarray(fr["pad"], float) - fr["W"].p), locR[2], locR[3])
        dg = []
        pw = g("pwide", 1)    # the earlier 8-point grid at tol 4 mm found 1 point at 3.3 mm and 0 points one day later: wider grid, more giver directions, tol 6
        res = SB.pass_search(c, "R", "L", locG, locL, xs=(hx, hx - 0.04) + ((hx + 0.04,) if pw else ()), ys=(hy, hy + 0.04) + ((hy - 0.04,) if pw else ()), zs=(hz, hz - 0.08) + ((hz - 0.04,) if pw else ()), drop=g("drop", 0.07),
                             g_dirs=[(-0.8, 0.0, -0.6), (-1.0, 0.3, 0.0)] + ([(-1.0, 0.0, -0.3), (-0.9, 0.3, -0.3), (-0.6, 0.0, -0.8)] if pw else []),
                             t_dirs=[(1.0, 0.0, 0.0), (1.0, 0.3, 0.0), (0.85, 0.5, 0.0), (1.0, -0.3, 0.0), (1.0, 0.2, 0.3)],
                             seedG=only(q_homeR, armRn), seedT=dict(q_homeL), boxes=MACHINES, pre=g("lpre", 0.08), tol_mm=g("ptol", 6.0), diag=dg, top=8)
        print("SB pass diag (H, errG, ..)", dg[:30], flush=True)
        if not res:
            raise RuntimeError("no pass point")
        r = st["pass"] = res[0]
        pg = np.asarray(pl["p"], float) + Z * 0.012
        up = CP.lift_knots(c, "R", pl, [(g("l2x", -0.04), 0.0, hz + g("cup", 0.06) - pg[2])], trunk=False)[0]
        kG, k0 = dict(only(r["qG"], armRn), **trunk0), dict(only(up[0], armRn), **trunk0)
        aG = CP.unit(np.asarray(r["aG"], float))
        uG = r["suG"] * CP.unit(np.cross(Z, aG))
        CL, best = SB.Clearance(c, "R", {}, HAMPER + MACHINES), None
        for via in (None, (0.22, -0.20, hz + 0.05), (0.26, -0.26, hz + 0.08), (0.20, -0.30, hz + 0.05)):   # the first path >= 15 mm clear of basket + machines
            kn = [k0, kG]
            if via is not None:
                so = FH.solve(c, "R", SB.pinch_pose(locG, via, uG, aG), locR[0], FH.keep_outs(c, "R", table=False), seed=dict(r["qG"]), iters=120, trunk=False, restarts=False, w_rot=0.3)
                kn = [k0, dict(only(FH.arm_q(so, "R", locR[0]), armRn), **trunk0), kG]
            cl = CL.min_knots(kn)
            print("SB carry via", via, "clearance (m, link, seg)", cl, flush=True)
            if best is None or cl[0] > best[0][0]:
                best = (cl, kn)
            if cl[0] >= 0.015:
                break
        kn = best[1]
        st["carry"] = kn
        SB.check_knots(c, kn, g("Tcar", 3.6), load=(0.12, None), tag="carry " + cloth)
        print("SB pass", r["H"], r["aG"], r["aT"], r["errG"], r["errT"], r["clear_mm"], flush=True)
        return kn

    def planL(c):                 # L: straddle the hanging strand `drop` m under R's pads, fingers along the search's taker direction
        V = CP.cloth_verts(c, cloth)
        fr = CR.live_frame(c, "R")
        zp = float(fr["pad"][2]) - g("ldrop", g("drop", 0.07))
        m = (np.abs(V[:, 2] - zp) < 0.02) & (np.linalg.norm(V[:, :2] - fr["pad"][:2], axis=1) < g("prad", 0.05))   # the strand right under R's pads
        p = np.array([fr["pad"][0], fr["pad"][1], zp])
        if m.sum() >= 3:          # the strand's centre, at most 2 cm from the pads' plumb line
            dxy = np.array([float(np.median(V[m, 0])), float(np.median(V[m, 1]))]) - p[:2]
            p[:2] += dxy * min(1.0, 0.02 / (np.linalg.norm(dxy) + 1e-9))
        band = V[np.abs(V[:, 2] - zp) < 0.02]
        print("PASS", cloth, "R pad", np.round(fr["pad"], 3).tolist(), "p", np.round(p, 3).tolist(), "n under pad", int(m.sum()), "band xy span mm",
              np.round(1e3 * (band[:, :2].max(0) - band[:, :2].min(0))).tolist() if len(band) else None,
              "len below R %.2f" % (float(fr["pad"][2]) - float(V[:, 2].min())), flush=True)
        r = st["pass"]
        a = CP.unit(np.asarray(r["aT"], float))
        pl = CP.plan_pinch(c, "L", p, -a, r["suT"] * CP.unit(np.cross(Z, a)), w0=g("lw0", 0.06), a=a, h=0.0, pre=g("lpre", 0.08), via=None,
                           trunk=False, ko=FH.keep_outs(c, "L", table=False))
        SB.check_knots(c, pl["knots"], g("Trl", 2.0), tag="L reach " + cloth)
        st["plL"] = pl
        return pl

    if g("route", "pass") == "pass":    # the R -> L pass, then L into the drum with a hip/spine hinge (standing.LowReach, feet planted)
        from hoigenbench.skills import standing as ST
        heldL = lambda c: bool(c.blackboard.get(kh + "_held"))
        steps = sR + [Step(T + "_carry", FH.JointPath("R", carry_knots, g("Tcar", 3.6), name=T + "_carry", claims=armR, hold_s=g("hang_s", 0.8)), lane="R", after=kc + "_lift", when=held)]
        sL, pinL = CK.pick_steps("L", cloth, planL, key=kh, lift=[(0.0, 0.0, 0.0)], T_reach=g("Trl", 2.0), T_lift=0.3, hold_s=0.1,
                                 pinch_kw=dict(F_hold=g("Fhl", 4.0), F_max=g("Fmax", 10.0), effort=0.7, verbose=0.0), mode="straddle", after=T + "_carry")
        steps += sL
        rs, lastR = CR.release_steps("R", cloth, pinR, after=kh + "_lift", key=kc, thumb_first=True, settle=0.2, out=g("rout2", 0.03), out_w=(g("rowx", 0.0), g("rowy", -0.05), g("rowz", 0.06)), T_out=1.2,
                                     F_slow=0.6, trunk=False, tag="rr" + T)
        steps += rs
        def rhome_knots(c):           # the R index hit the dryer's side (gap) on the way home -> stance lost 33.1 s: back out (-y) first
            h = only(q_homeR, armRn)
            if g("rvia", 1):
                c.kin.sync(c.obs["mj_qpos"]); c.kin.set_commanded(c.cmd.targets); W = c.kin.wrist("R")
                kv, _ = LX.solve_knots(c, "R", [Pose(W.p + np.array([g("rvx", 0.12), g("rvy", -0.02), g("rvz", -0.03)]), W.R)], commanded(c, FH.hand_names(c.info, "R")), trunk=False, tag="R home via")
                if g("rstay", 0):     # R waits at the withdrawn via (R-home link hit its stop rule) to test the L insert link
                    return [only(kv[0], armRn)]
                return [only(kv[0], armRn), ready(h)]   # the hanging home put the pinky on the basket wall (88 N) -> a ready posture (elbow flexed)
            paths = [[h]] + ([[only(st["carry"][1], armRn), h]] if len(st.get("carry", [])) == 3 else [])
            return SB.Clearance(c, "R", {}, HAMPER + MACHINES).best(paths, tag="R home " + cloth)[0]
        if g("rhome", "") == "ac":    # the way home as ONE planned joint trajectory with whole-arm clearance (armclear.home = JointHome; static furniture + the dryer door)
            from _lib import armclear as AC
            steps.append(Step(T + "_Rhome", AC.home("R", retreat=KV.get("rret", "up"), T=g("Trh", 1.8), retreat_m=g("rretm", 0.04), margin=g("rmar", 0.012),
                                                    scene=tuple(KV.get("rscene", ["laundry_dryer_door", "laundry_dryer_door_leaf"]))), lane="R", after=lastR))
        else:
            steps.append(Step(T + "_Rhome", FH.JointPath("R", rhome_knots, 2.8, name=T + "_Rhome", claims=("R_arm",)), lane="R", after=lastR))
        CLR = {"w": 300.0, "margin": 0.01, "self": "all", "scene": True, "spine_dofs": ("Spine1_rot", "Spine2_rot", "Chest_rot"),
               "arm_dofs": ("clav_prot", "shoulder_rot", "forearm_pron"), "clav_elev_max_deg": 10.0}
        tgt = (g("lrx", -0.42), g("lry", 0.10), g("lrz", 0.98))
        if g("hg2", 0):     # diag: why did the L hinge plan not move in the live state?
            class HG2(LX.Skill):
                name = "hg2"
                claims = ()
                def start(self, c):
                    ex = (c.obs or {}).get("extra") or {}
                    ca = float(ex["stance_ref"][0])
                    for nm, cl in (("none", None), ("CLR", CLR), ("CLR noscene", dict(CLR, scene=False)), ("CLR noself", dict(CLR, self=False)),
                                   ("plain clr", {"w": 300.0, "margin": 0.01})):
                        pl = ST.LowPosturePlanner(c, "L", "mixed", clear=cl)
                        x0 = pl.x0(); lo, hi = pl.bounds()
                        bad = [(i, round(float(x0[i]), 3), round(float(lo[i]), 3), round(float(hi[i]), 3)) for i in range(len(x0)) if x0[i] < lo[i] or x0[i] > hi[i]]
                        pen0 = pl.penetration() if cl else None
                        p0 = pl.palm().copy(); xx = x0; r = None
                        for k in range(1, 6):
                            r = pl.solve(p0 + k / 5.0 * (np.asarray(tgt) - p0), ca, x_init=xx); xx = r["x"]
                        print("HG2", nm, "pen0", pen0, "x0 out of bounds", bad[:8], "final hand_err mm %.1f" % (r["hand_err_m"] * 1e3), "pen", pl.penetration() if cl else None, flush=True)
                    raise SystemExit("hg2 done")
                def step(self, c):
                    return LX.Status.DONE
            steps.append(Step("hg2", HG2(), lane="hg2", after=T + "_Rhome"))
            return steps, T + "_Rhome"
        front = (g("lrx", -0.42), g("lfy", -0.10), g("lfz", 1.00))
        steps.append(Step(T + "_ins", ST.LowReach("L", target=front, plan_clear=CLR, other_arm=(not g("rstay", 0)) and bool(g("oarm", 1)), name=T + "_ins"), lane="L", after=T + "_Rhome", when=heldL))
        PANELB = [(cc, h, G4, 0.01, "panel%d" % i) for i, (cc, h) in enumerate(PANEL)]
        def ins2_knots(c):        # arm-only on the MEASURED body after the hinge: fingers forward through the porthole, deep, down
            k = c.kin
            fr = CR.live_frame(c, "L")
            loc = (locL[0], fr["W"].R.T @ (np.asarray(fr["pad"], float) - fr["W"].p), locL[2], locL[3])
            hq = dict(commanded(c, FH.hand_names(c.info, "L")))
            q0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
            st["Lfront"] = dict(q0)
            ko = FH.keep_outs(c, "L", PANELB, table=False, cross_body=False)
            a = CP.unit(np.array([g("lax", 0.15), 1.0, g("laz", -0.35)]))
            u = CP.unit(np.cross(a, Z)) * -1.0
            px = g("lrx", -0.42)
            pts = [(px, g("ley", -0.03), g("lez", 0.99)), (px, g("lry", 0.14), g("lrz", 0.97)), (px, g("lry", 0.14), g("lrz", 0.97) - g("ldn", 0.05))]
            out, errs, seed = [], [], dict(q0)
            for p_ in pts:
                P_ = pinch_pose(loc, p_, u, a)
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k.set_commanded(seed)
                so = k.solve("L", P_, trunk=False, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", w_rot=g("lwr", 0.3))
                q = {n_: float(v) for n_, v in so.targets.items() if n_ in armLn}
                seed = dict(seed, **q); out.append(dict(seed)); errs.append(round(float(so.pos_err_true_m) * 1e3, 1))
            print("INS2 L knots err mm", errs, "pad now", np.round(fr["pad"], 3).tolist(), flush=True)
            c.mark(skill="ins2", err=errs)
            st["ins2"] = out
            return out
        n_ins2 = len(steps)
        steps.append(Step(T + "_ins2", FH.JointPath("L", ins2_knots, g("Tin2", 3.0), name=T + "_ins2", claims=("L_arm",), hold_s=0.3), lane="L", after=T + "_ins", when=heldL))
        if g("stopins", 0):
            return steps, T + "_ins2"
        rl, lastL = CR.release_steps("L", cloth, pinL, after=T + "_ins2", key=kh, thumb_first=True, settle=0.3, out=g("lout", 0.05), T_out=1.0, F_slow=0.6, tag="rl" + T)
        steps += rl
        def lback_knots(c):       # the open hand dragged the towel back out (79 % -> 0 %): fingers tilted DOWN first (cloth slides off), then up and out
            if not g("lb2", 1):
                return [st["ins2"][0], st["Lfront"]]
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k._fk(); W = k.wrist("L")
            hq = dict(commanded(c, FH.hand_names(c.info, "L")))
            ko = FH.keep_outs(c, "L", PANELB, table=False, cross_body=False)
            th = math.radians(g("ltilt", 45.0))
            ax = CP.unit(np.cross(W.R[:, 0] if False else np.array([0.0, 1.0, 0.0]), Z))   # world axis normal to forward + up (x): pitch fingers down
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            Rt = (np.eye(3) + math.sin(-th) * K + (1 - math.cos(-th)) * K @ K) @ W.R
            P1 = Pose(W.p + np.array([0.0, -0.02, 0.0]), Rt)
            P2 = Pose(np.array([W.p[0], g("lby", -0.06), W.p[2] + g("lbz", 0.08)]), Rt)
            out, errs, seed = [], [], {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
            for P_ in (P1, P2):
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k.set_commanded(seed)
                so = k.solve("L", P_, trunk=False, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", w_rot=0.5)
                seed = dict(seed, **{n_: float(v) for n_, v in so.targets.items() if n_ in armLn}); out.append(dict(seed)); errs.append(round(float(so.pos_err_true_m) * 1e3, 1))
            print("LBACK knots err mm", errs, flush=True)
            return out + [st["Lfront"]]
        steps.append(Step(T + "_Lback", FH.JointPath("L", lback_knots, g("Tlb", 3.0), name=T + "_Lback", claims=("L_arm",)), lane="L", after=lastL))
        def stuff_knots(c):       # push the tail draped over the porthole's bottom rim into the drum (index pressing on it, sliding in)
            k = c.kin
            V = CP.cloth_verts(c, cloth)
            o = ~((V[:, 0] > -0.703) & (V[:, 0] < -0.203) & (V[:, 1] > 0.02) & (V[:, 2] > 0.68) & (V[:, 2] < 1.18))
            px = float(np.clip(np.mean(V[o, 0]) if o.any() else -0.44, -0.52, -0.36))
            zt = float(np.max(V[o, 2])) if o.any() else 0.79
            fr = CR.live_frame(c, "L")
            loc = (locL[0], fr["W"].R.T @ (np.asarray(fr["pad"], float) - fr["W"].p), locL[2], locL[3])
            hq = dict(commanded(c, FH.hand_names(c.info, "L")))
            ko = FH.keep_outs(c, "L", [(cc, h, ("upper", "forearm", "hand"), 0.0, "panel%d" % i) for i, (cc, h) in enumerate(PANEL)], table=False, cross_body=False)
            a = CP.unit(np.array([0.0, 1.0, g("saz", -0.5)]))
            u = CP.unit(np.cross(a, Z)) * -1.0
            zp = zt + g("szp", 0.0)
            pts = [(px, -0.10, zp + 0.08), (px, -0.06, zp), (px, g("sy", 0.12), zp + 0.01), (px, g("sy", 0.12) - 0.02, zp + 0.12), (px, -0.07, zp + 0.14)]
            out, errs, seed = [], [], {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
            for p_ in pts:
                k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k.set_commanded(seed)
                so = k.solve("L", pinch_pose(loc, p_, u, a), trunk=False, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", w_rot=0.3)
                seed = dict(seed, **{n_: float(v) for n_, v in so.targets.items() if n_ in armLn}); out.append(dict(seed)); errs.append(round(float(so.pos_err_true_m) * 1e3, 1))
            print("STUFF x %.3f ztop %.3f n out %d knots err mm %s" % (px, zt, int(o.sum()), errs), flush=True)
            return out + ([st["Lfront"]] if "Lfront" in st else [])
        if g("deep", 0):
            # (arm-only from the front hinge stops at pad y 0.13 -> the released towel lands ASTRIDE the rim, y -0.08..0.10): a SECOND whole-body
            # LowReach straight through the porthole (palm line front point -> deep point, plan_clear self + scene), release there, lift, Rise back along it
            # (hand retraces the same line), [stuff], Rise along the first path, home.
            del steps[n_ins2:]
            class BB(LX.Skill):
                name = "bb"
                claims = ()
                def __init__(self, fn):
                    self.fn = fn
                def start(self, c):
                    self.fn(c)
                def step(self, c):
                    return LX.Status.DONE
            def stash(c):
                st["path1"] = (list(c.blackboard["low_reach_path"]), c.blackboard.get("low_reach_T"))
                st["hqL"] = dict(commanded(c, FH.hand_names(c.info, "L")))
            def unstash(c):
                c.blackboard["low_reach_path"], c.blackboard["low_reach_T"] = st["path1"]
                if g("rnoarm", 0):   # on the way back along path 1 the L fingers cross the porthole's right edge while the Rise leans the body forward
                    # (index on the washer front 29 N, stance lost 54.7 in 7 of 7): the second Rise moves legs / trunk / R arm only, the L arm keeps its joints
                    # (the hand rises and backs off with the trunk) and goes home afterwards
                    c.blackboard["low_reach_path"] = [{k_: v_ for k_, v_ in q_.items() if k_ not in armLn} for q_ in st["path1"][0]]
                st["Lfront"] = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
            deep = (g("ldx", -0.44), g("ldy", 0.20), g("ldz", 1.08))
            oa = (not g("rstay", 0)) and bool(g("oarm", 1))
            steps.append(Step(T + "_stash", BB(stash), lane="bb", after=T + "_ins"))
            steps.append(Step(T + "_ins2", ST.LowReach("L", target=deep, plan_clear=CLR, other_arm=oa, n_way=g("dway", 6), T=KV.get("Tdeep"), name=T + "_ins2"), lane="L", after=T + "_stash", when=heldL))
            aft = T + "_ins2"
            if g("llift", 0.0):   # a single pinch hangs >= 0.39 m (half the towel's diagonal) and the deepest pad is 0.29 m from the rim edge: LIFT the pinch
                # inside the drum (arm only, measured body, fingers pitched up, forearm under the porthole's top) until the tail is off the rim, then let go
                def lift_knots(c):
                    k = c.kin
                    fr = CR.live_frame(c, "L")
                    loc = (locL[0], fr["W"].R.T @ (np.asarray(fr["pad"], float) - fr["W"].p), locL[2], locL[3])
                    hq = dict(commanded(c, FH.hand_names(c.info, "L")))
                    ko = FH.keep_outs(c, "L", PANELB, table=False, cross_body=False)
                    a = CP.unit(np.array([g("llax", 0.0), 1.0, g("llaz", 0.75)]))
                    u = CP.unit(np.cross(a, Z)) * -1.0
                    pd = np.asarray(fr["pad"], float)
                    tgt = (pd[0] + g("lldx", 0.0), pd[1] + g("lldy", 0.0), g("llift", 0.0))
                    mid = (pd[0], pd[1], 0.5 * (pd[2] + tgt[2]))
                    out, errs, seed = [], [], {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
                    for p_ in (mid, tgt):
                        k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k.set_commanded(seed)
                        so = k.solve("L", pinch_pose(loc, p_, u, a), trunk=False, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", w_rot=g("llwr", 0.2))
                        seed = dict(seed, **{n_: float(v) for n_, v in so.targets.items() if n_ in armLn}); out.append(dict(seed)); errs.append(round(float(so.pos_err_true_m) * 1e3, 1))
                    V = CP.cloth_verts(c, cloth)
                    print("LIFT knots err mm", errs, "pad now", np.round(pd, 3).tolist(), "target", np.round(tgt, 3).tolist(), "towel zmin %.3f" % V[:, 2].min(), flush=True)
                    return out
                steps.append(Step(T + "_lift", FH.JointPath("L", lift_knots, g("Tlift", 1.6), name=T + "_lift", claims=("L_arm",), hold_s=g("llhold", 0.4)), lane="L", after=T + "_ins2", when=heldL))
                aft = T + "_lift"
                if g("ldump", 0.0):   # with the fingers pitched up the opened hand cups the towel and carries it back out. DUMP: lower the
                    # pinch to ldump m with the fingers tipped DOWN (the towel, now wholly inside, settles on the drum floor), then let go
                    def dump_knots(c):
                        k = c.kin
                        fr = CR.live_frame(c, "L")
                        loc = (locL[0], fr["W"].R.T @ (np.asarray(fr["pad"], float) - fr["W"].p), locL[2], locL[3])
                        hq = dict(commanded(c, FH.hand_names(c.info, "L")))
                        ko = FH.keep_outs(c, "L", PANELB, table=False, cross_body=False)
                        pd = np.asarray(fr["pad"], float)
                        out, errs, seed = [], [], {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
                        for f_ in (0.5, 1.0):
                            a = CP.unit(np.array([0.0, 1.0, g("llaz", 0.75) + f_ * (g("ldaz", -0.8) - g("llaz", 0.75))]))
                            u = CP.unit(np.cross(a, Z)) * -1.0
                            p_ = (pd[0], pd[1] + f_ * g("lddy", 0.0), pd[2] + f_ * (g("ldump", 0.0) - pd[2]))
                            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k.set_commanded(seed)
                            so = k.solve("L", pinch_pose(loc, p_, u, a), trunk=False, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", w_rot=g("ldwr", 0.3))
                            seed = dict(seed, **{n_: float(v) for n_, v in so.targets.items() if n_ in armLn}); out.append(dict(seed)); errs.append(round(float(so.pos_err_true_m) * 1e3, 1))
                        V = CP.cloth_verts(c, cloth)
                        print("DUMP knots err mm", errs, "pad now", np.round(pd, 3).tolist(), "towel z %.3f..%.3f y %.3f..%.3f" % (V[:, 2].min(), V[:, 2].max(), V[:, 1].min(), V[:, 1].max()), flush=True)
                        return out
                    steps.append(Step(T + "_dump", FH.JointPath("L", dump_knots, g("Tdump", 1.8), name=T + "_dump", claims=("L_arm",), hold_s=0.3), lane="L", after=T + "_lift", when=heldL))
                    aft = T + "_dump"
            rl, lastL = CR.release_steps("L", cloth, pinL, after=aft, key=kh, thumb_first=True, settle=0.3, out=g("lout", 0.03), out_w=(0.0, g("lowy", 0.0), g("lowz", 0.05)), T_out=1.0, F_slow=0.6, tag="rl" + T)
            steps += rl
            if KV.get("flick"):     # the opened hand still cups a towel flap (palm + thumb + index contacts) and Rise 1 drags half out: roll / flex the wrist there and back first
                fk = KV["flick"]
                def flick_knots(c):
                    q0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
                    q1 = dict(q0); q1["L_forearm_pron"] = q0["L_forearm_pron"] + fk[0]; q1["L_wrist_flex"] = q0["L_wrist_flex"] + fk[1]
                    return [q1, dict(q0)]
                steps.append(Step(T + "_flick", FH.JointPath("L", flick_knots, fk[2], name=T + "_flick", claims=("L_arm",), hold_s=0.2), lane="L", after=lastL))
                lastL = T + "_flick"
            if KV.get("reflick"):   # MEASURED flap check after the flick (towel z max 0.942 at CLR vs 0.738 in a clean run -> Rise 1 dragged it out): while a flap is still on / under the L hand, flick again
                rf = KV["reflick"]
                HLn = CP.SIDE_NAME["L"] + "Hand"
                def flap_now(c):
                    V = CP.cloth_verts(c, cloth)
                    k = c.kin; k.sync(c.obs["mj_qpos"])
                    if "hb" not in st:
                        st["hb"] = [i for i in range(k.m.nbody) if k.m.body(i).name.startswith(HLn)]
                    P = np.array([k.d.xpos[i] for i in st["hb"]])
                    d = np.min(np.linalg.norm(V[:, None, :] - P[None, :, :], axis=2), axis=1)
                    nn = int((d < rf.get("d", 0.03)).sum())
                    F = 0.0
                    for x in c.obs["contacts"]:
                        if (x["a"].startswith(HLn) and x["b"] == cloth) or (x["b"].startswith(HLn) and x["a"] == cloth):
                            F += float(x["force"])
                    zx = float(V[:, 2].max())
                    flap = zx > rf.get("z", 0.80) or nn >= rf.get("nv", 3) or F > rf.get("F", 0.5)
                    print("FLAP t %.2f zmax %.3f n_near %d F %.2f -> %s" % (c.t if hasattr(c, "t") else -1, zx, nn, F, flap), flush=True)
                    return flap
                def mk_rf(i):
                    key = "flap%d" % i
                    def rf_knots(c):
                        st[key] = flap_now(c)
                        q0 = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
                        if not st[key]:
                            return [dict(q0)]
                        out = []
                        for dp, df in rf.get("k", [[0.0, 0.6], [0.0, -0.2], [0.0, 0.6]]):
                            q1 = dict(q0); q1["L_forearm_pron"] = q0["L_forearm_pron"] + dp; q1["L_wrist_flex"] = q0["L_wrist_flex"] + df
                            out.append(q1)
                        return out + [dict(q0)]
                    return key, rf_knots
                for i in range(int(rf.get("n", 2))):
                    key, kf = mk_rf(i)
                    steps.append(Step(T + "_rflk%d" % i, FH.JointPath("L", kf, rf.get("T", 2.0), name=T + "_rflk%d" % i, claims=("L_arm",), hold_s=0.2, until=(lambda c, key=key: not st.get(key, True))), lane="L", after=lastL))
                    lastL = T + "_rflk%d" % i
                def chk(c):
                    flap_now(c)
                steps.append(Step(T + "_fchk", BB(chk), lane="bb", after=lastL))
            if g("lclr", 0.0):    # straight up off the heap before the Rise retraces the palm line (the down-tipped fingers raked the towel out)
                def clr_knots(c):
                    k = c.kin
                    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k._fk(); W = k.wrist("L")
                    hq = dict(commanded(c, FH.hand_names(c.info, "L")))
                    ko = FH.keep_outs(c, "L", PANELB, table=False, cross_body=False)
                    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
                    k.set_commanded(seed)
                    so = k.solve("L", Pose(W.p + np.array([0.0, g("lcly", -0.02), g("lclr", 0.0)]), W.R), trunk=False, keep_out=ko, hand_q=hq, iters=200, restarts=True, err="final", w_rot=0.3)
                    V = CP.cloth_verts(c, cloth)
                    print("CLR knot err mm %.1f towel z %.3f..%.3f y %.3f..%.3f" % (float(so.pos_err_true_m) * 1e3, V[:, 2].min(), V[:, 2].max(), V[:, 1].min(), V[:, 1].max()), flush=True)
                    return [dict(seed, **{n_: float(v) for n_, v in so.targets.items() if n_ in armLn})]
                steps.append(Step(T + "_clr", FH.JointPath("L", clr_knots, g("Tclr2", 1.2), name=T + "_clr", claims=("L_arm",), hold_s=0.2), lane="L", after=lastL))
                lastL = T + "_clr"
            if g("stuff", 1) == 2:   # the push-in stroke from the DEEP posture (from the front hinge its deep knots were 75 mm off)
                steps.append(Step(T + "_stuff", FH.JointPath("L", stuff_knots, g("Tst", 5.0), name=T + "_stuff", claims=("L_arm",)), lane="L", after=lastL))
                lastL = T + "_stuff"
            if g("lfist", 1) == 1:   # the OPEN hand's index hit the washer front in the Rise (26 N, stance lost 55.8): back to the pinch-closed shape the way in had
                steps.append(Step(T + "_fist", LX.HandTo("L", lambda c: st["hqL"], 0.8, name=T + "_fist"), lane="L_hand", after=lastL))
            steps.append(Step(T + "_rise1", ST.Rise("L", other_arm=bool(g("oarmr", oa)), T=KV.get("Trise1"), name=T + "_rise1"), lane="L", after=lastL))
            steps.append(Step(T + "_unstash", BB(unstash), lane="bb", after=T + "_rise1"))
            if g("lfist", 1) == 2:   # closing the hand DURING Rise 1 re-grabbed a towel flap still over the index (half dragged out): close after Rise 1
                steps.append(Step(T + "_fist", LX.HandTo("L", lambda c: st["hqL"], 0.8, name=T + "_fist"), lane="L_hand", after=T + "_rise1"))
            prev = T + "_unstash"
            if g("lretr", 0.0):   # alternative: pull the L hand back from the panel (arm only) before the second Rise
                def retr_knots(c):
                    k = c.kin
                    k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets, skip=BODY_SKIP); k._fk(); W = k.wrist("L")
                    hq = dict(commanded(c, FH.hand_names(c.info, "L")))
                    seed = {n: float(c.cmd.targets[c.cmd.index[n]]) for n in armLn}
                    k.set_commanded(seed)
                    so = k.solve("L", Pose(W.p + np.array([g("lretx", 0.06), -g("lretr", 0.0), 0.04]), W.R), trunk=False, keep_out=FH.keep_outs(c, "L", PANELB, table=False, cross_body=False), hand_q=hq, iters=200, restarts=True, err="final", w_rot=0.3)
                    print("RETR knot err mm %.1f" % (float(so.pos_err_true_m) * 1e3), flush=True)
                    return [dict(seed, **{n_: float(v) for n_, v in so.targets.items() if n_ in armLn})]
                steps.append(Step(T + "_retr", FH.JointPath("L", retr_knots, 1.2, name=T + "_retr", claims=("L_arm",)), lane="L", after=prev))
                prev = T + "_retr"
            if g("stuff", 1) == 1:
                steps.append(Step(T + "_stuff", FH.JointPath("L", stuff_knots, g("Tst", 5.0), name=T + "_stuff", claims=("L_arm",)), lane="L", after=prev))
                prev = T + "_stuff"
            steps.append(Step(T + "_rise", (RiseArmFixed if g("rfix", 0) else ST.Rise)("L", other_arm=bool(g("oarmr", oa)), T=KV.get("Trise"), lean_mm=g("rlean", float(ST.RISE_LEAN_MM)), name=T + "_rise"), lane="L", after=prev))   # step_back at 86 % of the default 2.4 s rise
            steps.append(Step(T + "_Lhome", FH.JointPath("L", lambda c: [only(q_homeL, armLn)], 2.0, name=T + "_Lhome", claims=("L_arm",)), lane="L", after=T + "_rise"))
            return steps, T + "_Lhome"
        if g("stuff", 1):
            steps.append(Step(T + "_stuff", FH.JointPath("L", stuff_knots, g("Tst", 5.0), name=T + "_stuff", claims=("L_arm",)), lane="L", after=T + "_Lback"))
        steps.append(Step(T + "_rise", ST.Rise("L", other_arm=(not g("rstay", 0)) and bool(g("oarm", 1)), name=T + "_rise"), lane="L", after=T + "_stuff" if g("stuff", 1) else T + "_Lback"))
        steps.append(Step(T + "_Lhome", FH.JointPath("L", lambda c: [only(q_homeL, armLn)], 2.0, name=T + "_Lhome", claims=("L_arm",)), lane="L", after=T + "_rise"))
        return steps, T + "_Lhome"
    steps = sR + [Step(T + "_tback", FH.JointPath("R", tb_, g("Ttb", 1.6), name=T + "_tback", claims=armR), lane="R", after=kc + "_lift", when=held)]
    steps += [Step(T + "_ins", FH.JointPath("R", ins_knots, g("Tins", 5.0), name=T + "_ins", claims=armR, hold_s=g("ins_hold", 0.4)), lane="R", after=T + "_tback", when=held)]
    rs, lastR = CR.release_steps("R", cloth, pinR, after=T + "_ins", key=kc, thumb_first=True, settle=0.3, out=g("rout", 0.06), out_w=(0.0, -0.02, 0.04), T_out=1.2,
                                 F_slow=0.6, trunk=False, tag="rr" + T)
    steps += rs
    def rhome_knots(c):           # R back out through the porthole front knot, then home
        h = only(q_homeR, armRn)
        return [dict(only(st["ins"][1], armRn), **trunk0), only(st["ins"][0], armRn) | trunk0, h | trunk0]
    steps.append(Step(T + "_Rhome", FH.JointPath("R", rhome_knots, g("Tho", 3.6), name=T + "_Rhome", claims=armR), lane="R", after=lastR))
    return steps, T + "_Rhome"


class Policy(PlanPolicy):
    def build(self, info, ctx):
        stages = KV["stages"].split(",")
        steps, last = [], None
        D = LX.HingeDoor(ctx, DOOR)
        steps.append(Step("mon", Mon(D), lane="mon"))
        if "door" in stages:
            s, last, D = LX.door_open_steps(ctx, "L", DOOR, q_pull_deg=g("qp", 40.0), n=g("dn", 6), yaw_k=g("yk", 1.0), lead=g("lead", 0.015), T_pull=g("Tpull", 2.4), unlatch=g("unl", 0.07), T_unlatch=g("Tunl", 0.35),
                                            mcp=g("hmcp", 0.3), curl=g("hcurl", 0.8), up=g("dup", 0.08), trunk=bool(g("dtr", 0)), after=last)
            steps += s
            if "push" in stages:    # backhand sweep OVER the door's top edge: fingers down inside the leaf, the back of the fingers on the inner face
                ys, y0, zs, x1 = g("swy", -0.26), g("swy0", -0.18), g("swz", 1.12), g("swx", -0.62)
                x0 = g("swx0", -0.31)
                A = [(x0 + 0.01, y0 - 0.08, zs + 0.14), (x0, y0, zs)]
                B = [(x, y0 + (ys - y0) * min(1.0, (i + 1) / 3.0), zs) for i, x in enumerate(np.linspace(x0, x1, 6)[1:])]
                Cc = [(x1 + 0.10, ys - 0.02, zs + 0.12)]
                s, last = LX.sweep_steps(ctx, "L", A, B, Cc, (1.0, 0.0, 0.0), (g("swfx", 0.0), g("swfy", 0.0), -1.0), T_reach=g("Tswr", 1.6), T_sweep=g("Tsw", 1.4),
                                         after=last, tag="sw", trunk=bool(g("swtr", 0)))
                steps += s
                if g("lpark", 1):    # L back to its start posture after the sweep (it was parked in front of the washer, blocking R's insert)
                    qL0 = commanded(ctx, FH.arm_names(ctx.info, "L", False))
                    def park_knots(c):    # first right + back, away from the open leaf (d8: L thumb on the leaf 50 N -> stance lost 11.6 s), then the start posture
                        c.kin.sync(c.obs["mj_qpos"]); c.kin.set_commanded(c.cmd.targets); W = c.kin.wrist("L")
                        kv, _ = LX.solve_knots(c, "L", [Pose(np.array([g("pkx", -0.28), g("pky", -0.34), g("pkz", 1.16)]), W.R)], commanded(c, FH.hand_names(c.info, "L")), trunk=False, tag="L park via")
                        return [kv[0], qL0]
                    steps.append(Step("L_park", FH.JointPath("L", park_knots, g("Tpark", 2.4), name="L_park", claims=("L_arm",)), lane="L", after=last))
                    steps.append(Step("L_parkh", LX.HandTo("L", commanded(ctx, FH.hand_names(ctx.info, "L")), 1.0, name="L_parkh"), lane="L_hand", after=last))
        for it in [x for x in ("towel", "shirt") if x in stages]:
            s, last = item_steps(ctx, it, last, D)
            steps += s
        if "close" in stages:   # L pads over the door's top edge on the OUTER face (fingers down, palm medial-forward), swept along the arc until shut
            zc, sc, pr = g("clz", 1.115), g("cls", 0.25), g("clp", 0.03)
            face = lambda q, off: np.array([*(D.piv + D.lea(q) * sc + D.n_out(q) * (0.05 + off))[:2], zc])
            q_homeL = commanded(ctx, FH.arm_names(ctx.info, "L", False))
            A = lambda c: [face(D.q(c), -0.10) + Z * 0.12, face(D.q(c), 0.05) + Z * 0.11, face(D.q(c), 0.04)]
            B = lambda c: [face(q, -pr) for q in np.linspace(D.q(c), 0.0, 7)[1:]]
            Cc = lambda c: [face(0.0, 0.05) + np.array([0.08, -0.04, 0.03])]
            ang = math.radians(g("clang", 53.0))
            if g("clmode", "edge") == "edge":   # the old route (sc 0.25, pads 2 cm OFF the outer face) missed 112-268 mm and pushed the door OPEN (73 -> 136 deg).
                # New: over the top edge near the free edge, fingers down on the outer face 12 cm below the top (above the pull bar), pads pressed pr INTO the face, along the arc
                sc, zc, zt = g("cls", 0.36), g("clz", 1.03), g("clzt", 1.22)
                fo = lambda q, off, z: np.array([*(D.piv + D.lea(q) * sc + D.n_out(q) * off)[:2], z])
                A = lambda c: [fo(D.q(c), -g("clin", 0.10), zt), fo(D.q(c), g("clout", 0.05), zt), fo(D.q(c), g("clout", 0.05) - 0.02, zc)]
                B = lambda c: [fo(q, -pr, zc) for q in np.linspace(D.q(c), 0.0, 7)[1:]] + [fo(0.0, -pr - g("clpush", 0.02), zc)]
                Cc = lambda c: [fo(0.0, 0.06, zc + 0.02) + np.array([0.06, -0.03, 0.0])]
            if g("clmode", "edge") == "edge2":  # over-the-top needs the wrist at z 1.39 (144 mm off). AROUND THE FREE EDGE: the hand (fingers down, pads above
                # the pull bar, wrist just above the top edge) slides in from beyond the free edge along the outer face, then presses along the arc
                sc, zc = g("cls", 0.38), g("clz", 1.03)
                E = lambda q, s_, off, z=None: np.array([*(D.piv + D.lea(q) * s_ + D.n_out(q) * off)[:2], zc if z is None else z])
                A = lambda c: ([np.array([g("clvx", -0.42), g("clvy", -0.58), zc])] if g("clvia", 0) else []) + [E(D.q(c), 0.44 + g("clbe", 0.10), g("clo0", 0.06)), E(D.q(c), sc, g("clo1", 0.04))]   # clvia (d5: at 73 deg the straight reach clipped the free edge and pushed the door open)
                B = lambda c: [E(q, sc, -pr) for q in np.linspace(D.q(c), 0.0, 7)[1:]] + [E(0.0, sc, -pr - g("clpush", 0.02))]
                Cc = lambda c: [E(0.0, sc, 0.06, zc + 0.02) + np.array([0.06, -0.03, 0.0])]
                if g("clfl", 0.0):   # the fingers-down pose cannot follow the leaf past ~45 deg (25-134 mm off): a short brisk push over clfl deg, the door swings shut by itself
                    B = lambda c: [E(q, sc, -pr) for q in np.linspace(D.q(c), D.q(c) - math.radians(g("clfl", 0.0)), 4)[1:]]
                    Cc = lambda c: [E(D.q(c) + math.radians(8.0), sc, 0.10, zc + 0.03)]
                ang = math.radians(g("clang", 40.0))
            s, last = LX.sweep_steps(ctx, "L", A, B, Cc, (math.cos(ang), math.sin(ang), 0.0), (0.0, 0.0, -1.0), use="palm", T_reach=g("Tclr", 2.0), T_sweep=g("Tcl", 2.6),
                                     after=last, tag="cl", until=lambda c: D.q(c) < math.radians(g("clq", 0.3)), trunk=bool(g("cltr", 0)))
            steps += s
            steps.append(Step("L_home", FH.JointPath("L", lambda c: [q_homeL], 2.2, name="L_home", claims=("L_arm",)), lane="L", after=last))
            steps.append(Step("L_rest", LX.HandTo("L", commanded(ctx, FH.hand_names(ctx.info, "L")), 1.0, name="L_rest"), lane="L_hand", after=last))
        return Plan(*steps)


def _trim_start_safe(self, ctx):    # plan-local: the trunk=True trim knot B can miss trunk entries when its IK misses (KeyError 'Spine1_flex'): no trim motion on those joints
    A, B = self.knots2(ctx)
    self.names = list(A)
    self.dq = {x: float(B.get(x, A[x])) - float(A[x]) for x in self.names}
    self.A = commanded(ctx, self.names)
    self.b, self.b_chk = 0.0, None


CK.ArmTrim.start = _trim_start_safe


from hoigenbench.skills import standing as _ST


class RiseArmFixed(_ST.Rise):
    """The second Rise backs the trunk / legs up the front hinge's path with the L ARM held at its current posture
    (the reversed path's arm rows hooked the L index on the porthole's right rim, runs g3 / h / i): the trunk's extension
    draws the hand back off the panel; the L home follows."""

    def start(self, ctx):
        path = ctx.blackboard.get("low_reach_path")
        if path:
            arm = set(FH.arm_names(ctx.info, "L"))
            cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in arm}
            ctx.blackboard["low_reach_path"] = [{k: (cur[k] if k in arm else v) for k, v in q.items()} for q in path]
        return _ST.Rise.start(self, ctx)
