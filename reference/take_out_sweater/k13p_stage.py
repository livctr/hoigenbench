"""Stages for take_out_sweater (dev): k13geo (plan-time reach table), k13pick (two-hand fold-edge pick + lift)."""
import math
import numpy as np
from _lib import garment as GM
from _lib import clothpinch as CP
from _lib import finehand as FH
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.executor import Step

CLOTH = "sweater"
SUPPORT = ("drawer*", "table*")


class Gate(Skill):
    name = "k13_gate"
    claims = ()

    def __init__(self, fn):
        self.fn, self.timeout_s = fn, 5.0

    def start(self, ctx):
        self.fn(ctx)

    def step(self, ctx):
        return Status.DONE


_GateCls = Gate   # module-level alias (steps() binds a local Gate)


class AnkLean(Skill):
    """Opt-in: shift the balance reference fore-aft by `dx` m (whole-body ankle lean; the stance controller reads the policy's
    mean ankle_plantar command as a lean: lean_ap = -(ctrl - t0) * h0) over T s, minimum jerk. dx=None returns to the init targets."""
    name = "ank_lean"
    claims = ()

    def __init__(self, dx, T=1.5, h0=0.95):
        self.dx, self.T, self.h0 = dx, float(T), float(h0)

    def start(self, ctx):
        names = list(ctx.info["actuator_names"])
        self.t0 = float(ctx.t)
        self.ns = [n for n in ("R_ankle_plantar", "L_ankle_plantar") if n in ctx.cmd.index]
        self.a = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.ns}
        it = {n: float(ctx.info["init_targets"][names.index(n)]) for n in self.ns}
        self.b = {n: it[n] - (float(self.dx) / self.h0 if self.dx is not None else 0.0) for n in self.ns}
        ctx.mark(skill="ank_lean", dx=self.dx, a=self.a, b=self.b)

    def step(self, ctx):
        x = min(1.0, (ctx.t - self.t0) / max(self.T, 1e-3))
        u = x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
        for n in self.ns:
            ctx.cmd.set(n, self.a[n] + u * (self.b[n] - self.a[n]))
        return Status.DONE if x >= 1.0 else Status.RUNNING


def stack(ctx):
    V = CP.cloth_verts(ctx, CLOTH)
    return V, V.min(0), V.max(0)


def steps(ctx, STAGE, TUNE, P):
    T0 = float(TUNE.get("T0", 8.0))
    S = {"R": 1.0, "L": -1.0}

    def site(ctx, side, y=None, inb=0.015, z=None):
        V, lo, hi = stack(ctx)
        xf = hi[0] if side == "R" else lo[0]
        yc = 0.5 * (lo[1] + hi[1]) if y is None else y
        if z is None and TUNE.get("local_z") and side == "L":        # the fold's own top (the other hand may already lift its side)
            near = np.abs(V[:, 0] - (xf - S[side] * inb)) < 0.05
            z = float(np.percentile(V[near, 2], 90)) if near.any() else hi[2]
        return np.array([xf - S[side] * inb, yc, hi[2] if z is None else z])

    if STAGE == "k13geo":
        def gate(ctx):
            V, lo, hi = stack(ctx)
            print("GM stack lo", lo.round(3), "hi", hi.round(3), "drawer q", round(P.drawer_q(ctx), 4), flush=True)
            u = np.array([0.0, 1.0, 0.0])
            for side in "RL":
                ko = FH.keep_outs(ctx, side, boxes=P.drawer_boxes(ctx))
                for row in TUNE.get("rows", (4, 5, 6)):
                    for pit in TUNE.get("pits", (45, 60, 75, 88)):
                        t = math.radians(pit)
                        ap = np.array([0.0, math.cos(t), -math.sin(t)])
                        pl = CP.plan_pinch(ctx, side, site(ctx, side, lo[1] + 0.04 * row, inb=0.04), (0, 0, 1), u, w0=0.06, a=ap, ko=ko, via=None, verbose=False)
                        q, so = pl["sols"][-1]
                        ang = {k: round(math.degrees(q.get(f"{side}_{k}", 0.0))) for k in GM.ANG}
                        print("GM pose %s row %d pit %d err %.1f pen %.1f mm wrist %s | %s" % (side, row, pit, pl["err_mm"][-1], 1e3 * float(so.penetration_m),
                              np.round(pl["P_grasp"].p, 3).tolist(), " ".join(f"{k.split('_')[0][:2]}{k.split('_')[1][:3]} {v}" for k, v in ang.items())), flush=True)
        return [Step("k13_gate", Gate(gate), lane="gate", after="R_unhook", when=lambda c: c.t >= T0)]
    # ---- k13pick: two-hand ridge pinch (pad axis along y) beside each side fold, then a synchronous lift ----------
    from hoigenbench.skills.kin import Pose
    INB, W0, PIT = float(TUNE.get("inb", 0.04)), float(TUNE.get("w0", 0.06)), math.radians(float(TUNE.get("pit", 45.0)))
    ROW = float(TUNE.get("row", 4))
    LIFT = [tuple(o) for o in TUNE.get("lift", [(0.0, 0.0, 0.06), (0.0, -0.05, 0.18), (0.0, -0.08, 0.32)])]
    VIA = {"R": [(0.05, -0.10, 0.10)], "L": [(-0.26, -0.22, 0.10), (-0.10, -0.10, 0.12)]}
    pk = dict(verbose=0.25, F_press=float(TUNE.get("Fp", 2.5)), F_anchor=float(TUNE.get("Fa", 2.5)), F_hold=float(TUNE.get("Fh", 4.0)),
              d_squeeze=float(TUNE.get("dsq", 0.030)), d_min=float(TUNE.get("dmin", 0.018)), T_gather=float(TUNE.get("Tg", 4.0)),
              h_fold=float(TUNE.get("hfold", 0.012)), lift_mm=float(TUNE.get("lmm", 25.0)), T_press=4.0, tries=int(TUNE.get("tries", 2)))
    st = {}

    def plan_fn(side):
        def f(ctx):
            V, lo, hi = stack(ctx)
            st.setdefault("V0", V.copy())
            y = lo[1] + 0.04 * ROW
            u = np.array([0.0, 1.0, 0.0])
            ap = np.array([0.0, math.cos(PIT), -math.sin(PIT)])
            ap = ap - u * float(ap @ u)
            ko = FH.keep_outs(ctx, side, boxes=P.drawer_boxes(ctx))
            pl = CP.plan_pinch(ctx, side, site(ctx, side, y, inb=INB), (0, 0, 1), u, w0=W0, a=ap / np.linalg.norm(ap), ko=ko, via=None, verbose=False)
            Pg = pl["P_grasp"]
            zc = max(Pg.p[2] + 0.10, float(TUNE.get("z_clear", 1.06)))
            vias = [(Pg.p[0], -0.20, zc), (Pg.p[0], Pg.p[1] - 0.02, Pg.p[2] + 0.14)]
            if side == "L":
                vias = [(-0.27, -0.22, 0.92), (-0.20, -0.12, zc + 0.01)] + vias[1:]
            poses = [Pose(np.asarray(v, float), Pg.R) for v in vias[::-1]]
            sols = FH.chain(ctx, side, poses, [pl["q_open"]] * len(poses), ko, seed=pl["knots"][0], iters=120)[::-1]
            pl["knots"] = [q for q, _ in sols] + pl["knots"]
            print("GM plan", side, "site", np.round(pl["p"], 3).tolist(), "err mm", [round(e, 1) for e in pl["err_mm"]],
                  "via err", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols], "wrist", np.round(Pg.p, 3).tolist(), flush=True)
            return pl
        return f

    if STAGE == "k13drag":
        # probe: both hands land as open pinches (thumb + index pads on the stack), press by position and drag the
        # stack toward the drawer front; does an all-layer ridge rise between the thumbs and the front panel?
        from hoigenbench.skills.reach import commanded  # noqa: F401
        DZ, DRAG = float(TUNE.get("dz", 0.02)), float(TUNE.get("drag", 0.07))
        out = []

        def drag_knots(side):
            def f(ctx):
                pl = st.get("pl" + side) or plan_fn(side)(ctx)
                st["pl" + side] = pl
                Pg = pl["P_grasp"]
                ko = FH.keep_outs(ctx, side, boxes=P.drawer_boxes(ctx))
                offs = [(0.0, 0.0, -DZ), (0.0, -0.5 * DRAG, -DZ), (0.0, -DRAG, -DZ)]
                sols = FH.chain(ctx, side, [Pose(Pg.p + np.asarray(o, float), Pg.R) for o in offs], [pl["q_open"]] * 3, ko, seed=pl["knots"][-1], iters=150)
                print("GM drag", side, "err mm", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols], flush=True)
                return [q for q, _ in sols]
            return f

        def reach_knots(side):
            def f(ctx):
                st["pl" + side] = st.get("pl" + side) or plan_fn(side)(ctx)
                return st["pl" + side]["knots"]
            return f
        for side in "RL":
            out.append(Step(f"d{side}_reach", FH.JointPath(side, reach_knots(side), 3.0, name=f"d{side}_reach"), lane=side,
                            after="R_unhook" if side == "R" else None, when=lambda c: c.t >= T0))
            out.append(Step(f"d{side}_drag", FH.JointPath(side, drag_knots(side), float(TUNE.get("T_drag", 3.5)), name=f"d{side}_drag", hold_s=3.0),
                            lane=side, after=f"d{side}_reach"))

        class Watch2(Skill):
            name = "k13_watch2"
            claims = ()

            def __init__(self):
                self.timeout_s, self.nx, self.V0 = 100.0, 0.0, None

            def start(self, ctx):
                self.V0 = CP.cloth_verts(ctx, CLOTH).copy()

            def step(self, ctx):
                if ctx.t >= self.nx:
                    self.nx = ctx.t + 0.5
                    V = CP.cloth_verts(ctx, CLOTH)
                    lay = np.digitize(self.V0[:, 2], [0.772, 0.779])
                    F = {s_: sum(GM.digit_force_on(ctx, s_, d, (CLOTH,))[0] for d in ("thumb", "index")) for s_ in "RL"}
                    print("GM drag t %.2f q %.3f" % (ctx.t, P.drawer_q(ctx)), "ymin %.3f" % V[:, 1].min(),
                          "ridge mm by layer", [round(1e3 * float((V[lay == k, 2] - self.V0[lay == k, 2]).max()), 1) for k in (0, 1, 2)],
                          "n>2cm", [int(((V[lay == k, 2] - self.V0[lay == k, 2]) > 0.02).sum()) for k in (0, 1, 2)],
                          "dy mm", [round(1e3 * float((V[lay == k, 1] - self.V0[lay == k, 1]).mean()), 1) for k in (0, 1, 2)],
                          "F R/L %.1f %.1f" % (F["R"], F["L"]), "rms %.2f" % (100 * GM.kabsch_rms(V, self.V0)), flush=True)
                return Status.RUNNING
        out.append(Step("k13_watch2", Watch2(), lane="watch", when=lambda c: c.t >= T0))
        return out

    if STAGE == "k13ridge":
        # ridge pinch: tilted open pinch (thumb high), the index presses and the ARM drags the stack to the drawer front
        # (all-layer ridge at row 1), the thumb then closes onto the ridge's near flank; lift when every side holds.
        PHI, W0r = math.radians(float(TUNE.get("phi", 30.0))), float(TUNE.get("w0", 0.07))
        DZ, DRAG, YEND = float(TUNE.get("dz", 0.022)), float(TUNE.get("drag", 0.08)), float(TUNE.get("y_end", -0.003))
        LIFTR = [tuple(o) for o in TUNE.get("liftr", [(0.0, 0.0, 0.05), (0.0, -0.02, 0.18), (0.0, 0.0, 0.32)])]   # pad-midpoint offsets after the drag
        ROT = [math.radians(float(r)) for r in TUNE.get("rot", [0.0, 0.0, 0.0])]                                   # hand turn about the pad axis per lift knot
        SIDESR = str(TUNE.get("sides", "R"))
        SEQ = bool(TUNE.get("seq", 1))

        def plan_r(ctx, side):
            if "pl" + side in st:
                return st["pl" + side]
            V, lo, hi = stack(ctx)
            st.setdefault("V0", V.copy())
            u = np.array([0.0, math.cos(PHI), -math.sin(PHI)])
            ap = np.array([0.0, -math.sin(PHI), -math.cos(PHI)])
            ko = FH.keep_outs(ctx, side, boxes=P.drawer_boxes(ctx))
            h = 0.012 + 0.5 * W0r * math.sin(PHI)
            DRG = float(TUNE["l_drag"]) if (side == "L" and TUNE.get("l_drag") is not None) else DRAG   # a longer L drag runs the drawer to its stop, then buckles
            LAT = side == "L" and TUNE.get("l_lat") is not None    # L drags sideways (+x, toward R's held side):
            DRL = float(TUNE.get("l_lat") or 0.0)                    # the drawer runs on y rails, so the drag cannot slide it
            if LAT:
                u = np.array([-math.cos(PHI), 0.0, -math.sin(PHI)])
                ap = np.array([math.sin(PHI), 0.0, -math.cos(PHI)])
                p0 = site(ctx, side, float(TUNE.get("l_y", YEND + DRAG)), inb=float(TUNE.get("l_inb", 0.02)))
            else:
                p0 = site(ctx, side, YEND + DRG, inb=INB)
            pl = CP.plan_pinch(ctx, side, p0, (0, 0, 1), u, w0=W0r, a=ap, h=h, ko=ko, via=None, verbose=False)
            Pg = pl["P_grasp"]
            zc = max(Pg.p[2] + 0.10, 1.06)
            vias = [(Pg.p[0], -0.20, zc), (Pg.p[0], Pg.p[1] - 0.02, Pg.p[2] + 0.14)]
            if side == "L":
                vias = [(-0.27, -0.22, 0.92), (-0.20, -0.12, zc + 0.01)] + vias[1:]
            sols = FH.chain(ctx, side, [Pose(np.asarray(v, float), Pg.R) for v in vias[::-1]], [pl["q_open"]] * len(vias), ko, seed=pl["knots"][0], iters=120)[::-1]
            pl["knots"] = [q for q, _ in sols] + pl["knots"]
            offs = [(0.0, 0.0, -DZ), (0.0, -0.5 * DRG, -DZ), (0.0, -DRG, -DZ)]
            if LAT:
                offs = [(0.0, 0.0, -DZ), (0.5 * DRL, 0.0, -DZ), (DRL, 0.0, -DZ)]
            ds = FH.chain(ctx, side, [Pose(Pg.p + np.asarray(o, float), Pg.R) for o in offs], [pl["q_open"]] * 3, ko, seed=pl["knots"][-1], iters=150)
            pl["drag"] = [q for q, _ in ds]
            # lift: the pad midpoint follows LIFTR from its place after the drag; the hand turns about the pad axis u
            c_loc = Pg.R.T @ (p0 + np.array([0.0, 0.0, h]) - Pg.p)
            mid1 = p0 + (np.array([DRL, 0.0, h - DZ]) if LAT else np.array([0.0, -DRG, h - DZ]))
            sg = 1.0 if side == "R" else -1.0
            poses = []
            for o, th in zip(LIFTR, ROT):
                c_, s_ = math.cos(sg * th), math.sin(sg * th)
                K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
                Rl = (np.eye(3) + s_ * K + (1 - c_) * K @ K) @ Pg.R
                poses.append(Pose(mid1 + np.asarray(o, float) - Rl @ c_loc, Rl))
            from _lib import edgepinch as EP
            seed_l = dict(pl["drag"][-1])
            if TUNE.get("lift_up") is not None:          # standing: the trunk rises during the lift (flex only)
                if "q_up" not in st:
                    tc = P.trunk_cmd(ctx)
                    st["q_up"] = {n: (v * float(TUNE["lift_up"]) if n.endswith("_flex") else 0.0) for n, v in tc.items()}
                seed_l.update(st["q_up"])
            ls = FH.chain(ctx, side, poses, [pl["q_open"]] * len(poses), FH.keep_outs(ctx, side, table=False), seed=seed_l, iters=200, w_rot=0.3)
            pl["lift"] = [EP.arm_only(ctx, side, q, False) for q, _ in ls]
            pl["Rl_end"], pl["c_loc"], pl["mid1"] = Rl, c_loc, mid1
            if TUNE.get("low"):
                c_, s_ = math.cos(sg * ROT[-1]), math.sin(sg * ROT[-1])
                Rl = (np.eye(3) + s_ * K + (1 - c_) * K @ K) @ Pg.R
                lw = FH.chain(ctx, side, [Pose(mid1 + np.asarray(TUNE["low"], float) - Rl @ c_loc, Rl)], [pl["q_open"]], FH.keep_outs(ctx, side, table=False), seed=ls[-1][0], iters=200, w_rot=0.3)
                pl["low"] = [EP.arm_only(ctx, side, lw[0][0], False)]
                print("GM low plan", side, "err mm", round(float(lw[0][1].pos_err_true_m) * 1e3, 1), flush=True)
            LAY = [tuple(o) for o in TUNE.get("lay", [])]
            if LAY:
                c_, s_ = math.cos(sg * ROT[-1]), math.sin(sg * ROT[-1])
                Rl = (np.eye(3) + s_ * K + (1 - c_) * K @ K) @ Pg.R
                lp = [Pose(mid1 + np.asarray(o, float) - Rl @ c_loc, Rl) for o in LAY]
                ys = FH.chain(ctx, side, lp, [pl["q_open"]] * len(lp), FH.keep_outs(ctx, side, table=False, boxes=P.drawer_boxes(ctx)), seed=ls[-1][0], iters=200, w_rot=0.3)
                pl["lay"] = [EP.arm_only(ctx, side, q, False) for q, _ in ys]
                print("GM lay plan", side, "err mm", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in ys], "pad mid", [np.round(mid1 + np.asarray(o, float), 3).tolist() for o in LAY], flush=True)
            print("GM ridge plan", side, "wrist", np.round(Pg.p, 3).tolist(), "err mm", [round(e, 1) for e in pl["err_mm"]],
                  "via", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols],
                  "drag", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in ds],
                  "lift", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in ls],
                  "lift wrist z", [round(float(P_.p[2]), 3) for P_ in poses], flush=True)
            st["pl" + side] = pl
            return pl

        MLIFT = TUNE.get("mlift")       # lift planned at its START from the measured body (commanded arm on the synced
                                        # root / legs / trunk), wrist world offsets from there, orientation kept, trunk fixed

        LE = TUNE.get("ledge")          # keep-folded pick (opt-in): R lifts its ridge pinch first (ledge_pre), L then straddles the
                                        # LIFTED tent crest at natural spacing (no buckling drag) and levels with R (taut edge)

        def plan_e(ctx):
            if "plL" in st:
                return st["plL"]
            V, V0 = CP.cloth_verts(ctx, CLOTH), st["V0"]
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets, skip=P.BODY_SKIP)
            k._fk()
            wR = k.wrist("R")
            padR = wR.p + np.array(wR.R) @ plan_r(ctx, "R")["c_loc"]
            k.sync(ctx.obs["mj_qpos"])
            if LE.get("regrasp"):          # approach 3: R holds the stack free-hanging; L pinches THROUGH all three layers at the hanging
                RG = LE["regrasp"]         # left-crease bundle (material point x0 on the near rows), pads horizontal, fingers forward-down
                x0c = float(V0[:, 0].min()) + float(RG.get("inb", 0.07))
                ysort = np.sort(np.unique(np.round(V0[:, 1], 3)))
                rows = [float(ysort[int(i)]) for i in RG.get("rows", (0, 1))]
                m = (np.abs(V0[:, 0] - x0c) < float(RG.get("dx", 0.025))) & (np.abs(V0[:, 1][:, None] - np.array(rows)[None, :]).min(1) < 0.005)
                z0_ = float(V0[:, 2].min())
                lay_ = np.digitize(V0[:, 2], [z0_ + 0.003, z0_ + 0.0095])
                cl = [np.round(V[m & (lay_ == k_)].mean(0), 3).tolist() for k_ in (0, 1, 2)]
                p = V[m].mean(0) + np.asarray(RG.get("off", (0.0, 0.0, 0.0)), float)
                pt, yw = math.radians(float(RG.get("pit", 40.0))), math.radians(float(RG.get("yaw", 0.0)))
                Rz = np.array([[math.cos(yw), -math.sin(yw), 0], [math.sin(yw), math.cos(yw), 0], [0, 0, 1]])
                u, ap = Rz @ np.array([-1.0, 0.0, 0.0]), Rz @ np.array([0.0, math.cos(pt), -math.sin(pt)])
                ko = FH.keep_outs(ctx, "L", boxes=P.drawer_boxes(ctx))

                def down(phi, roll, yaw):       # fingers down (the ridge pinch's family: thumb near, index far), rolled about y (fingers toward +x), yawed about z
                    a1, a2, a3 = math.radians(phi), math.radians(roll), math.radians(yaw)
                    Ry = np.array([[math.cos(a2), 0, -math.sin(a2)], [0, 1, 0], [math.sin(a2), 0, math.cos(a2)]])
                    Rz_ = np.array([[math.cos(a3), -math.sin(a3), 0], [math.sin(a3), math.cos(a3), 0], [0, 0, 1]])
                    return Rz_ @ Ry @ np.array([0.0, math.cos(a1), -math.sin(a1)]), Rz_ @ Ry @ np.array([0.0, -math.sin(a1), -math.cos(a1)])
                if RG.get("mode") == "down":
                    u, ap = down(float(RG.get("phi", 30.0)), float(RG.get("roll", 20.0)), float(RG.get("yaw", 0.0)))
                    for ph_, ro_, yw_ in RG.get("table", ()):
                        u_, ap_ = down(ph_, ro_, yw_)
                        g = CP.plan_pinch(ctx, "L", p, (0, 0, 1), u_, w0=float(RG.get("w0", 0.08)), a=ap_, h=0.0, pre=float(RG.get("pre", 0.08)), ko=ko, via=None, verbose=False)
                        q_ = g["sols"][-1][0]
                        print("GM rgate phi %d roll %d yaw %d err %.0f %.0f" % (ph_, ro_, yw_, g["err_mm"][0], g["err_mm"][1]),
                              [round(math.degrees(q_.get(f"L_{k_}", 0.0))) for k_ in ("forearm_pron", "wrist_flex", "wrist_dev", "elbow_flex")], flush=True)
                if RG.get("ycen"):             # straddle the WHOLE local cross-section of the hanging bundle (pads along y), not only the target rows
                    loc = (np.abs(V[:, 0] - p[0]) < 0.04) & (np.abs(V[:, 2] - p[2]) < 0.03)
                    yr = [float(V[loc, 1].min()), float(V[loc, 1].max())] if loc.any() else [float(p[1])] * 2
                    p = np.array([p[0], 0.5 * (yr[0] + yr[1]), p[2]])
                    print("GM regrasp section y", np.round(yr, 3).tolist(), "n", int(loc.sum()), flush=True)
                pl = CP.plan_pinch(ctx, "L", p, (0, 0, 1), u, w0=float(RG.get("w0", 0.08)), a=ap, h=0.0, pre=float(RG.get("pre", 0.08)), ko=ko, via=None, verbose=False,
                                   slide=RG.get("slide"))
                Pg = pl["P_grasp"]
                vias = [tuple(v) for v in RG.get("vias", [(-0.25, -0.20, 0.95)])] + [tuple(pl["P_pre"].p + np.asarray(o, float)) for o in RG.get("vias_rel", ())]
                sols = FH.chain(ctx, "L", [Pose(np.asarray(v, float), Pg.R) for v in vias[::-1]], [pl["q_open"]] * len(vias), ko, seed=pl["knots"][0], iters=120)[::-1]
                pl["knots"] = [q for q, _ in sols] + pl["knots"]
                pl["c_loc"], pl["mid1"], pl["Rl_end"], pl["x0c"] = Pg.R.T @ (p - Pg.p), p, Pg.R, x0c
                q_ = pl["sols"][-1][0]
                print("GM regrasp site", np.round(p, 3).tolist(), "n", int(m.sum()), "layers b/m/t", cl, "padR", np.round(padR, 3).tolist(), "err mm", [round(e, 1) for e in pl["err_mm"]],
                      "via", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols], "wrist", np.round(Pg.p, 3).tolist(),
                      {k_: round(math.degrees(q_.get(f"L_{k_}", 0.0))) for k_ in GM.ANG}, flush=True)
                ctx.mark(skill="ts_regrasp_plan", p=np.round(p, 3).tolist(), layers=cl, err=[round(e, 1) for e in pl["err_mm"]])
                st["plL"] = pl
                return pl
            if LE.get("ugate"):            # plan-time table (dev): THROUGH-thickness pinch poses at the edge R has lifted (thumb under / index on top, and the reverse)
                UG = LE["ugate"]
                ysort = np.sort(np.unique(np.round(V0[:, 1], 3)))
                z0_ = float(V0[:, 2].min())
                lay_ = np.digitize(V0[:, 2], [z0_ + 0.003, z0_ + 0.0095])

                def mp(x0, row, dx=0.02):
                    m_ = (np.abs(V0[:, 0] - x0) < dx) & (np.abs(V0[:, 1] - float(ysort[row])) < 0.005)
                    return V[m_].mean(0), [np.round(V[m_ & (lay_ == k_)].mean(0), 3).tolist() for k_ in (0, 1, 2)]
                ko_ = FH.keep_outs(ctx, "L", boxes=P.drawer_boxes(ctx))
                for inb_ in UG["inb"]:
                    x0c = float(V0[:, 0].min()) + inb_
                    pc, cl = mp(x0c, 0)
                    t_ = mp(x0c + 0.05, 0)[0] - mp(x0c - 0.03, 0)[0]
                    s_ = mp(x0c, 2)[0] - pc
                    t_, s_ = t_ / np.linalg.norm(t_), s_ / np.linalg.norm(s_)
                    n_ = np.cross(t_, s_)
                    n_ = n_ / np.linalg.norm(n_) * (1.0 if np.cross(t_, s_)[2] > 0 else -1.0)
                    p_ = pc + 0.02 * s_
                    print("GM ugate inb %.2f site %s floor+%.3f layers b/m/t %s t %s s %s n %s" % (inb_, np.round(p_, 3).tolist(), p_[2] - z0_ + 0.003, cl, np.round(t_, 2).tolist(),
                          np.round(s_, 2).tolist(), np.round(n_, 2).tolist()), flush=True)
                    for nm, usign in (("thumb_under", 1.0), ("thumb_top", -1.0)):
                        for psi in UG["psi"]:
                            c_, s2 = math.cos(math.radians(psi)), math.sin(math.radians(psi))
                            for nm2, a_ in (("+", c_ * t_ + s2 * s_), ("-", -c_ * t_ + s2 * s_)):
                                g = CP.plan_pinch(ctx, "L", p_, (0, 0, 1), usign * n_, w0=0.07, a=a_, h=0.0, pre=0.07, ko=ko_, via=None, verbose=False, slide=s_)
                                q_ = g["sols"][-1][0]
                                print("GM ugate   %s fingers %st psi %d err %.0f %.0f" % (nm, nm2, psi, g["err_mm"][0], g["err_mm"][1]),
                                      [round(math.degrees(q_.get(f"L_{k_}", 0.0))) for k_ in ("shoulder_abd", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev")], flush=True)
            zf, hmin, xs, prof = float(V0[:, 2].min()) - 0.003, float(LE.get("hmin", 0.06)), None, []
            for x in np.arange(float(V[:, 0].min()) + 0.02, float(padR[0]) - float(LE.get("dmin", 0.10)), 0.01):
                m = np.abs(V[:, 0] - x) < 0.025
                zt = float(np.percentile(V[m, 2], 95)) if m.sum() >= 3 else zf
                prof.append((round(float(x), 2), round(zt - zf, 3)))
                if xs is None and zt - zf >= hmin:
                    xs = float(x)
            if LE.get("inb") is not None:          # the top flap's free end lies 3.3 cm inside the left crease: pinch >= 5 cm inboard to hold all 3 layers
                xs = float(V[:, 0].min()) + float(LE["inb"])
            if LE.get("x") is not None:
                xs = float(LE["x"])
            xs = xs if xs is not None else float(padR[0]) - float(LE.get("dmin", 0.10))
            m = np.abs(V[:, 0] - xs) < 0.025
            zt = float(np.percentile(V[m, 2], 95))
            top = m & (V[:, 2] >= zt - 0.012)
            yc = float(V[top, 1].mean())
            fl = m & (V[:, 2] < zt - 0.02) & (V[:, 2] > zt - 0.06)
            p = np.array([xs, yc + float(LE.get("dy", 0.0)), zt - float(LE.get("din", 0.02))])
            ph = math.radians(float(LE.get("phi", 0.0)))
            u = np.array([0.0, math.cos(ph), -math.sin(ph)])
            ap = np.array([0.0, -math.sin(ph), -math.cos(ph)])
            ko = FH.keep_outs(ctx, "L", boxes=P.drawer_boxes(ctx))
            if LE.get("gate"):          # plan-time reach table of the L straddle pose at the lifted crest (dev)
                G = LE["gate"]
                for kon, ko_ in (("box", ko), ("nobox", FH.keep_outs(ctx, "L", table=False))):
                    for x_ in G["x"]:
                        for y_ in G["y"]:
                            for z_ in G["z"]:
                                for ph_ in G["phi"]:
                                    for yw in G["yaw"]:
                                        a1, a2 = math.radians(ph_), math.radians(yw)
                                        Rz = np.array([[math.cos(a2), -math.sin(a2), 0], [math.sin(a2), math.cos(a2), 0], [0, 0, 1]])
                                        u_, ap_ = Rz @ np.array([0.0, math.cos(a1), -math.sin(a1)]), Rz @ np.array([0.0, -math.sin(a1), -math.cos(a1)])
                                        g = CP.plan_pinch(ctx, "L", np.array([x_, y_, z_]), (0, 0, 1), u_, w0=float(LE.get("w0", 0.07)), a=ap_, h=0.0, pre=0.07, ko=ko_, via=None, verbose=False)
                                        q_ = g["sols"][-1][0]
                                        print("GM lgate %s x %.2f y %.2f z %.2f phi %d yaw %d err %.1f %.1f" % (kon, x_, y_, z_, ph_, yw, g["err_mm"][0], g["err_mm"][1]),
                                              {k_: round(math.degrees(q_.get(f"L_{k_}", 0.0))) for k_ in GM.ANG}, flush=True)
            pl = CP.plan_pinch(ctx, "L", p, (0, 0, 1), u, w0=float(LE.get("w0", 0.07)), a=ap, h=0.0, pre=float(LE.get("pre", 0.07)), ko=ko, via=None, verbose=False)
            Pg = pl["P_grasp"]
            zc = max(Pg.p[2] + 0.10, 1.06)
            vias = [(-0.27, -0.22, 0.92), (-0.20, -0.12, zc + 0.01)]
            sols = FH.chain(ctx, "L", [Pose(np.asarray(v, float), Pg.R) for v in vias[::-1]], [pl["q_open"]] * len(vias), ko, seed=pl["knots"][0], iters=120)[::-1]
            pl["knots"] = [q for q, _ in sols] + pl["knots"]
            pl["c_loc"], pl["mid1"], pl["Rl_end"] = Pg.R.T @ (p - Pg.p), p, Pg.R
            ctx.mark(skill="ts_ledge_plan", p=np.round(p, 3).tolist(), padR=np.round(padR, 3).tolist(), prof=prof, err=[round(e, 1) for e in pl["err_mm"]])
            print("GM ledge plan site", np.round(p, 3).tolist(), "crest z-floor", round(zt - zf, 3), "padR", np.round(padR, 3).tolist(), "prof", prof,
                  "flank y", (np.round([V[fl, 1].min(), V[fl, 1].max()], 3).tolist() if fl.any() else None), "err mm", [round(e, 1) for e in pl["err_mm"]],
                  "via", [round(float(so.pos_err_true_m) * 1e3, 1) for _, so in sols], "wrist", np.round(Pg.p, 3).tolist(), flush=True)
            st["plL"] = pl
            return pl

        def mlift_knots(side, key):
            def f(ctx):
                from _lib import edgepinch as EP
                pl = plan_r(ctx, side)
                k = ctx.kin
                k.sync(ctx.obs["mj_qpos"])
                k.set_commanded(ctx.cmd.targets, skip=P.BODY_SKIP)
                k._fk()
                w = k.wrist(side)
                seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith(side + "_")}
                ko, out_, errs = FH.keep_outs(ctx, side, table=False), [], []
                offs = TUNE.get(f"{key}_{side}", TUNE.get(key))          # per-side offsets (opt-in key_<side>)
                if LE and side == "L" and key == "mlift":                # L levels with R, the edge between the pinches taut
                    wR = k.wrist("R")
                    padR, padL = wR.p + np.array(wR.R) @ plan_r(ctx, "R")["c_loc"], w.p + np.array(w.R) @ pl["c_loc"]
                    V, V0 = CP.cloth_verts(ctx, CLOTH), st["V0"]
                    iR, iL = int(np.argmin(np.linalg.norm(V - padR, axis=1))), int(np.argmin(np.linalg.norm(V - padL, axis=1)))
                    span = float(LE.get("taut", 0.97)) * abs(float(V0[iR, 0]) - float(pl.get("x0c", V0[iL, 0])))
                    oR = np.asarray(TUNE.get("mlift_R", TUNE.get("mlift"))[-1], float)
                    d = padR + np.array([-span, 0.0, 0.0]) + np.asarray(LE.get("lvl", (0.0, 0.0, 0.0)), float) - padL
                    offs = [0.5 * d + np.array([0.0, 0.0, 0.01]), d + oR]
                    ctx.mark(skill="ts_ledge_level", padR=np.round(padR, 3).tolist(), padL=np.round(padL, 3).tolist(), span=round(span, 3))
                    print("GM ledge level padR", np.round(padR, 3).tolist(), "padL", np.round(padL, 3).tolist(), "span", round(span, 3), "offs", np.round(offs, 3).tolist(), flush=True)
                for o in offs:
                    Rw = np.array(w.R)
                    if len(o) > 3:                   # opt-in: 4th = pitch (deg) about world x, as the lay2 knots (fingers toward +y)
                        a_ = math.radians(float(o[3]))
                        Rw = np.array([[1, 0, 0], [0, math.cos(a_), -math.sin(a_)], [0, math.sin(a_), math.cos(a_)]]) @ Rw
                        o = o[:3]
                    so = P.solve_meas(ctx, side, Pose(w.p + np.asarray(o, float), Rw), pl["q_open"], ko, seed=seed, iters=200,
                                      w_rot=float(TUNE.get("mlift_wrot", 0.5)))
                    q = {n: float(v) for n, v in so.targets.items() if n.startswith(side + "_")}
                    seed = dict(seed); seed.update(q)
                    out_.append(EP.arm_only(ctx, side, seed, False)); errs.append(round(1e3 * float(so.pos_err_true_m), 1))
                ctx.mark(skill="ts_mlift", side=side, key=key, wrist=np.round(w.p, 3).tolist(), err=errs)
                print("GM mlift", side, key, "wrist", np.round(w.p, 3).tolist(), "err mm", errs, flush=True)
                return out_
            return f

        def mk(side):
            class RidgePinch(GM.GarmentPick):
                def start(self, ctx):
                    pl = plan_r(ctx, side)
                    self.n0, self.q_open = pl["n"], dict(pl["q_open"])
                    return GM.GarmentPick.start(self, ctx)
            return RidgePinch(side, CLOTH, f"g{side}", (0, 0, 1), {}, mode="straddle", arm=False, verbose=0.25, F_hold=float(TUNE.get("Fh", 8.0)),
                              F_held=float(TUNE.get("Fheld", 3.0)), share_th=0.5, T_squeeze=6.0, tries=1, d_min=0.02)
        if TUNE.get("gate"):
            from _lib import seatlean as SL
            G_ = TUNE["gate"]

            class Gate(Skill):
                name = "s11_gate"
                claims = ()

                def __init__(self):
                    self.timeout_s = 900.0

                def start(self, ctx):
                    for side in SIDESR:
                        pl = plan_r(ctx, side)
                        for lean in G_["leans"]:
                            lt = SL.lean_targets(ctx, lean)
                            for dx, y, z in G_["pts"]:
                                p = np.array([pl["mid1"][0] + dx, y, z])
                                Rl = pl["Rl_end"]
                                if G_.get("rot") is not None:
                                    import math as _m
                                    u_ = np.array([0.0, _m.cos(PHI), -_m.sin(PHI)]); th = _m.radians(G_["rot"]) * (1 if side == "R" else -1)
                                    K_ = np.array([[0, -u_[2], u_[1]], [u_[2], 0, -u_[0]], [-u_[1], u_[0], 0]])
                                    Rl = (np.eye(3) + _m.sin(th) * K_ + (1 - _m.cos(th)) * K_ @ K_) @ pl["P_grasp"].R
                                seed = dict(pl["lift"][-1]); seed.update(lt)
                                (q, so), = FH.chain(ctx, side, [Pose(p - Rl @ pl["c_loc"], Rl)], [pl["q_open"]], FH.keep_outs(ctx, side, table=False), seed=seed, iters=200, w_rot=float(G_.get("w_rot", 0.3)))
                                print("S11 gate %s lean %d x %.2f y %.2f z %.2f err %.1f" % (side, lean, p[0], y, z, so.pos_err_true_m * 1e3), {k: round(math.degrees(q.get(f"{side}_{k}", 0.0))) for k in GM.ANG}, flush=True)

                def step(self, ctx):
                    return Status.DONE
            return [Step("s11_gate", Gate(), lane="gate", when=lambda c: c.t >= T0)]
        held = lambda c: all(bool(c.blackboard.get(f"g{s_}_held")) for s_ in SIDESR)
        out = []
        AFTER_R = "R_unhook"
        if TUNE.get("lean2") is not None:
            # standing: lean the trunk (flex only, from a trunk + arm IK of the R grasp pose, scaled), settle,
            # then the arm-only ridge plan from the measured body (plan_r at the reach start).
            def lean2_q(ctx):
                pl = plan_r(ctx, "R")
                ko = FH.keep_outs(ctx, "R", boxes=P.drawer_boxes(ctx))
                sol = FH.solve(ctx, "R", pl["P_grasp"], pl["q_open"], ko, iters=200, restarts=True, trunk=True)
                names = P.tnames(ctx)
                cur = P.trunk_cmd(ctx)
                q = {n: (float(sol.targets.get(n, cur[n])) * float(TUNE["lean2"]) if n.endswith("_flex") else 0.0) for n in names}
                ctx.kin.sync(ctx.obs["mj_qpos"])
                st.pop("plR", None)
                st.pop("plL", None)
                st["q_lean2"] = dict(q)
                ctx.mark(skill="ts_lean2", err_mm=round(1e3 * float(sol.pos_err_true_m), 1), lean=P.tsum(q, names),
                         ik=P.tsum({n: float(sol.targets.get(n, cur[n])) for n in names}, names), has_trunk=[n in sol.targets for n in names][:1])
                return q
            out += [Step("lean2", P.SB.TrunkTo(lean2_q, T=float(TUNE.get("T_lean2", 1.5)), name="lean2"), lane="trunk", after="R_unhook"),
                    Step("settle2", P.Settle(tmin=0.3, tmax=float(TUNE.get("settle2_max", 0.8)), name="settle2"), lane="settle2", after="lean2")]
            AFTER_R = "settle2"
        for side in SIDESR:
            if LE and side == "L":      # L straddles the crest R has lifted (rR_pre), then levels with R in rL_lift
                RGm = bool(LE.get("regrasp"))
                out += [Step("rL_reach", FH.JointPath("L", lambda c: plan_e(c)["knots"], float(LE.get("T_reach", 2.5)), name="rL_reach", hold_s=0.2), lane="L", after="rR_lift2" if RGm else "rR_pre"),
                        Step("rL_pinch", mk("L"), lane="L_hand", after="rL_reach"),
                        Step("rL_lift", FH.JointPath("L", mlift_knots("L", "mlift"), float(TUNE.get("T_lift", 4.0)), name="rL_lift", hold_s=float(TUNE.get("lift_hold", 3.0)),
                                                     claims=("L_arm",)), lane="L", after="rL_reach", when=held),
                        Step("rL_lift2", FH.JointPath("L", mlift_knots("L", "mlift2"), float(LE.get("T_l2", 0.4)) if RGm else float(TUNE.get("T_lift2", 2.0)), name="rL_lift2", hold_s=0.2, claims=("L_arm",)), lane="L",
                             after="rL_lift" if RGm else "lift_trunk")]
                continue
            if side == "L" and TUNE.get("L_idle"):     # opt-in: the idle L arm hangs as a pendulum (shoulder->wrist fixed in
                from _lib import idlearm as IA      # the world) while the trunk leans, instead of riding back with the trunk
                class _IdleKeep(IA.IdleHold):       # ends in place at the release (no ramp back to the start posture)
                    def step(self, ctx):
                        if self.t_rel is None and self.release is not None and self.release(ctx):
                            return Status.DONE
                        return IA.IdleHold.step(self, ctx)
                _LI = TUNE["L_idle"]
                out.append(Step("L_idle", _IdleKeep("L", mode=_LI.get("mode", "shoulder"), T_in=float(_LI.get("T_in", 0.8)), offset=tuple(_LI.get("off", (0.0, 0.0, 0.0))),  # opt-in off: world offset (clears the opening drawer)
                                                    release=(lambda c, tr=T0 - float(_LI.get("lead", 0.1)): c.t >= tr)), lane="L"))
            out += [Step(f"r{side}_reach", FH.JointPath(side, (lambda sd: lambda c: plan_r(c, sd)["knots"])(side), float(TUNE.get(f"T_reach_{side}", TUNE.get("T_reach_r", 3.0))), name=f"r{side}_reach"), lane=side,
                         after=AFTER_R if side == "R" else (TUNE.get("L_after") if SEQ else None),
                         when=(lambda c: c.t >= T0) if (side == "R" or not SEQ or TUNE.get("L_after")) else (lambda c: c.t >= T0 + 3.0)),
                    Step(f"r{side}_drag", FH.JointPath(side, (lambda sd: lambda c: plan_r(c, sd)["drag"])(side), float(TUNE.get(f"T_drag_{side}", TUNE.get("T_drag", 3.5))), name=f"r{side}_drag", hold_s=0.3),
                         lane=side, after=f"r{side}_reach", when=None if (side == "R" or not SEQ) else (lambda c: bool(c.blackboard.get("gR_held")))),
                    Step(f"r{side}_pinch", mk(side), lane=f"{side}_hand", after=f"r{side}_drag"),
                    Step(f"r{side}_lift", FH.JointPath(side, mlift_knots(side, "mlift") if MLIFT else (lambda sd: lambda c: plan_r(c, sd)["lift"])(side), float(TUNE.get("T_lift", 4.0)), name=f"r{side}_lift", hold_s=float(TUNE.get("lift_hold", 3.0)),
                                                       claims=(f"{side}_arm",)), lane=side, after="rR_pre" if (LE and side == "R") else f"r{side}_drag", when=held)]
            if LE and side == "R":      # R alone lifts its held ridge (the near edge rises as a tent crest toward L's side)
                out.append(Step("rR_pre", FH.JointPath("R", mlift_knots("R", "ledge_pre"), float(LE.get("T_pre", 2.0)), name="rR_pre", hold_s=0.2, claims=("R_arm",)), lane="R",
                                after="rR_drag", when=lambda c: bool(c.blackboard.get("gR_held"))))
            if MLIFT:
                out.append(Step(f"r{side}_lift2", FH.JointPath(side, mlift_knots(side, "mlift2"), float(TUNE.get("T_lift2", 2.0)), name=f"r{side}_lift2",
                                                                hold_s=0.2, claims=(f"{side}_arm",)), lane=side, after="lift_trunk"))

        if TUNE.get("lift_up") is not None:
            if LE and LE.get("regrasp"):     # the trunk rises with R alone holding (before L's regrasp)
                out.append(Step("lift_trunk", P.SB.TrunkTo(lambda c: st["q_up"], T=float(TUNE.get("T_lift", 4.0)), name="lift_trunk"), lane="trunk",
                                after="rR_pre", when=lambda c: bool(c.blackboard.get("gR_held"))))
            else:
                out.append(Step("lift_trunk", P.SB.TrunkTo(lambda c: st["q_up"], T=float(TUNE.get("T_lift", 4.0)), name="lift_trunk"), lane="trunk",
                                after=f"r{SIDESR[-1]}_lift" if MLIFT else f"r{SIDESR[-1]}_drag", when=held))
        if TUNE.get("laygate"):        # plan-time reach + balance table for the lay, from the MEASURED body after lift2
            from _lib import standbal as SB_

            def _laygate(ctx):
                G = TUNE["laygate"]
                for side in SIDESR:
                    pl = plan_r(ctx, side)
                    c_loc = pl["c_loc"]
                    k = ctx.kin
                    k.sync(ctx.obs["mj_qpos"])
                    k.set_commanded(ctx.cmd.targets, skip=P.BODY_SKIP)
                    k._fk()
                    w = k.wrist(side)
                    Rm, padm = np.array(w.R), w.p + np.array(w.R) @ c_loc
                    print("LG", side, "wrist", np.round(w.p, 3).tolist(), "pad", np.round(padm, 3).tolist(), flush=True)
                    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith(side + "_")}
                    ko = FH.keep_outs(ctx, side, table=False)
                    for lf in G.get("lean", [1.0, 1.4]):
                        tq = {n: (min(math.radians(float(G.get("lim", 20.0))), v * lf) if n.endswith("_flex") else 0.0) for n, v in st["q_lean2"].items()}
                        for pit in G.get("pit", [0, 30, 60]):
                            a = math.radians(pit)
                            Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
                            R_ = Rx @ Rm
                            for z in G["z"]:
                                row = []
                                for y in G["y"]:
                                    so = P.solve_meas(ctx, side, Pose(np.array([padm[0], y, z]) - R_ @ c_loc, R_), pl["q_open"], ko, seed=seed,
                                                      iters=150, w_rot=float(G.get("wrot", 0.5)), trunk_q=tq)
                                    q = {n: float(v) for n, v in so.targets.items() if n.startswith(side + "_")}
                                    kn = dict(tq); kn.update(q)
                                    mg = SB_.check_knots(ctx, [kn], verbose=False)["worst"]["margin_mm"]
                                    row.append(f"{1e3 * float(so.pos_err_true_m):.0f}/{mg:.0f}")
                                print(f"LG {side} lean {lf} pit {pit} z {z}:", " ".join(f"y{y}:{r}" for y, r in zip(G["y"], row)), flush=True)
                    k.sync(ctx.obs["mj_qpos"])
            out.append(Step("laygate", _GateCls(_laygate), lane="lgate", after=f"r{SIDESR[-1]}_lift2" if MLIFT else "lift_trunk"))
        if TUNE.get("tail"):
            # standing tail: lean + curtain lay on the dresser top (pre, touch-down far, draw back + down), release,
            # hands up; R hooks the bar and pushes the drawer shut (trunk-free hook knots, bar-axis rotation search); homes.
            from _lib import clothpick as CK
            from _lib import edgepinch as EP
            LT = [tuple(o) for o in TUNE.get("lay_pts", [(0.45, 1.25), (0.54, 1.19), (0.39, 1.06), (0.24, 0.93), (0.12, 1.05)])]
            LAYF, LIM = float(TUNE.get("lay_lean", 1.3)), math.radians(float(TUNE.get("lay_lim", 20.0)))   # opt-in lay_lim (deg)

            def q_lay(ctx):
                if "q_lay" not in st:
                    st["q_lay"] = {n: (min(LIM, v * LAYF) if n.endswith("_flex") else 0.0) for n, v in st["q_lean2"].items()}
                    ctx.mark(skill="ts_q_lay", lean=P.tsum(st["q_lay"], list(st["q_lay"])))
                return st["q_lay"]

            def lay_knots(side, idx, trunk=None):
                def f(ctx):
                    pl = plan_r(ctx, side)
                    Rl, c_loc, x = pl["Rl_end"], pl["c_loc"], float(pl["mid1"][0])
                    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith(side + "_")}
                    if trunk:
                        seed.update(trunk(ctx))
                    poses = [Pose(np.array([x, LT[i][0], LT[i][1]]) - Rl @ c_loc, Rl) for i in idx]
                    sols = FH.chain(ctx, side, poses, [pl["q_open"]] * len(poses), FH.keep_outs(ctx, side, table=False), seed=seed,
                                    iters=200, w_rot=float(TUNE.get("lay_wrot", 0.3)))
                    ctx.mark(skill="ts_lay_plan", side=side, idx=list(idx), err=[round(1e3 * float(so.pos_err_true_m), 1) for _, so in sols])
                    return [EP.arm_only(ctx, side, q, False) for q, _ in sols]
                return f
            TA, TB = float(TUNE.get("T_layA", 2.0)), float(TUNE.get("T_layB", 2.5))
            out.append(Step("lay_lean", P.SB.TrunkTo(q_lay, T=TA, name="lay_lean"), lane="trunk", after=f"r{SIDESR[-1]}_lift2" if MLIFT else "lift_trunk"))
            if TUNE.get("ank_lean"):         # opt-in: balance reference forward during the lay (keeps the shoulders over the top)
                out.append(Step("ank_lean", AnkLean(float(TUNE["ank_lean"]), T=float(TUNE.get("T_ank", 1.5))), lane="ankle",
                                after=TUNE.get("ank_after") or (f"r{SIDESR[-1]}_lift2" if MLIFT else "lift_trunk")))
                out.append(Step("ank_back", AnkLean(None, T=float(TUNE.get("T_ank_back", 1.5))), lane="ankle2",
                                after=TUNE.get("ank_back_after", "rR_up")))
            L2 = TUNE.get("lay2")        # measured-posture carry over the top + taut draw-back lay (opt-in)

            def lay2_knots(side, which):
                def f(ctx):
                    from _lib import edgepinch as EP
                    pl = plan_r(ctx, side)
                    c_loc = pl["c_loc"]
                    k = ctx.kin
                    k.sync(ctx.obs["mj_qpos"])
                    k.set_commanded(ctx.cmd.targets, skip=P.BODY_SKIP)
                    k._fk()
                    w = k.wrist(side)
                    Rm = np.array(w.R)
                    pad = w.p + Rm @ c_loc
                    st.setdefault("R0" + side, Rm)
                    R0, top = st["R0" + side], float(L2.get("top", 0.88))
                    if which == "carry":
                        tg = [(float(y), float(z), float(pt)) for y, z, pt in L2["carry"]]
                    elif which == "lay":
                        V = CP.cloth_verts(ctx, CLOTH)
                        h0 = float(pad[2]) - top
                        yf = float(pad[1]) + float(L2.get("yoff", 0.0))
                        p0, p1 = float(L2["carry"][-1][2]), float(L2.get("pit_end", 0.0))
                        tg = []
                        for fr, th in L2.get("path", [(0.15, 80), (0.4, 65), (0.65, 50), (0.85, 40)]):
                            s_, l_ = fr * h0, (1.0 - fr) * h0
                            tg.append((yf - s_ - l_ * math.cos(math.radians(th)), max(top + float(L2.get("zpad", 0.05)), top + l_ * math.sin(math.radians(th))),
                                       p0 + (p1 - p0) * fr))
                        if L2.get("abs") is not None:        # opt-in: absolute lay knots [y, z above top, pitch fraction] (descend far, then draw back)
                            tg = [(float(y_), top + float(z_), p0 + (p1 - p0) * float(f_)) for y_, z_, f_ in L2["abs"]]
                        elif L2.get("yend") is not None:     # compress the draw-back so the last pad y = yend (the cloth follows the hands)
                            ye, yl = float(L2["yend"]), tg[-1][0]
                            tg = [(yf - (yf - y_) * (yf - ye) / max(1e-3, yf - yl), z_, p_) for y_, z_, p_ in tg]
                        ctx.mark(skill="ts_lay2_cloth", side=side, h0=round(h0, 3), zmin=round(float(V[:, 2].min()), 3), y=[round(float(V[:, 1].min()), 3), round(float(V[:, 1].max()), 3)])
                    elif which == "tidy":                  # opt-in: still pinched, a short two-hand squaring pull [dx outward, dy, z above top]
                        sg = 1.0 if side == "R" else -1.0
                        dys = float(L2.get("tidy_dy" + side, 0.0))     # per-side y shift (the laid stack lies yawed)
                        tg = [(float(pad[1]) + float(k_[1]) + dys, top + float(k_[2]), float(k_[3]) if len(k_) > 3 else float(L2.get("pit_end", 0.0)),
                               float(pad[0]) + sg * float(k_[0])) for k_ in L2["tidy"]]     # optional 4th = pitch (deg, as in carry)
                    elif which == "nudge":                 # opt-in: open fingers push the laid stack's near edge back (+y) on the top
                        V = CP.cloth_verts(ctx, CLOTH)
                        on = (np.abs(V[:, 0] - float(pad[0])) < 0.08) & (V[:, 2] >= top - 0.003)
                        yN = float(V[on, 1].min()) if on.any() else 0.20      # measured near edge (on the top) on this side
                        yN = max(yN, float(L2.get("nudge_ymin", 0.17)))
                        tg = [(yN + float(k_[0]) + float(L2.get("nudge_dy" + side, 0.0)), top + float(k_[1]), float(k_[2]) if len(k_) > 2 else float(L2.get("pit_end", 0.0)))
                              for k_ in L2["nudge"]]
                        ctx.mark(skill="ts_nudge", side=side, yN=round(yN, 3))
                    else:
                        dy, dz = L2.get("up", (-0.06, 0.10))
                        tg = [(float(pad[1]) + dy, float(pad[2]) + dz, float(L2.get("pit_end", 0.0)))]
                    tq = q_tidy(ctx) if (which in ("tidy", "up", "nudge") and L2.get("tidy_lean")) else q_lay(ctx)
                    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith(side + "_")}
                    ko, out_, errs = FH.keep_outs(ctx, side, table=False), [], []
                    for kn in tg:
                        y, z, pt = kn[:3]
                        xk = float(kn[3]) if len(kn) > 3 else float(pad[0])
                        a = math.radians(pt)
                        R_ = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]) @ R0
                        so = P.solve_meas(ctx, side, Pose(np.array([xk, y, z]) - R_ @ c_loc, R_), pl["q_open"], ko, seed=seed,
                                          iters=200, w_rot=float(L2.get("wrot", 0.5)), trunk_q=tq)
                        q = {n: float(v) for n, v in so.targets.items() if n.startswith(side + "_")}
                        seed = dict(seed)
                        seed.update(q)
                        out_.append(EP.arm_only(ctx, side, seed, False))
                        errs.append(round(1e3 * float(so.pos_err_true_m), 1))
                        if (which == "tidy" and L2.get("tidy_lean")) or TUNE.get("lay_gate"):      # gate (lay_gate = every lay2 knot)
                            from _lib import standbal as SB2
                            kn_ = dict(tq); kn_.update(q)
                            errs.append("m%.0f" % SB2.check_knots(ctx, [kn_], verbose=False)["worst"]["margin_mm"])
                    k.sync(ctx.obs["mj_qpos"])
                    ctx.mark(skill="ts_lay2", side=side, which=which, pad=np.round(pad, 3).tolist(), tg=[[round(v, 3) for v in t_] for t_ in tg], err=errs)
                    print("GM lay2", side, which, "pad", np.round(pad, 3).tolist(), "tg", [[round(v, 3) for v in t_] for t_ in tg], "err mm", errs, flush=True)
                    return out_
                return f
            def q_tidy(ctx):                      # opt-in: a deeper lean for the tidy (reach the pinch row further back)
                if "q_tidy" not in st:
                    lim = math.radians(float(L2.get("tidy_lim", 20.0)))
                    st["q_tidy"] = {n: (min(lim, v * float(L2["tidy_lean"])) if n.endswith("_flex") else 0.0) for n, v in st["q_lean2"].items()}
                    ctx.mark(skill="ts_q_tidy", lean=P.tsum(st["q_tidy"], list(st["q_tidy"])))
                return st["q_tidy"]
            if L2 and L2.get("tidy") and L2.get("tidy_lean"):
                out.append(Step("tidy_lean", P.SB.TrunkTo(q_tidy, T=float(L2.get("T_tidy_lean", 0.8)), name="tidy_lean"), lane="trunk",
                                after=f"r{SIDESR[-1]}_layB"))
            for side in SIDESR:
                arm = (f"{side}_arm",)
                if L2:
                    out += [Step(f"r{side}_layA", FH.JointPath(side, lay2_knots(side, "carry"), float(L2.get("T_carry", 3.0)), name=f"r{side}_layA",
                                                              hold_s=float(L2.get("hold", 0.3)), claims=arm), lane=side, after="rL_lift2" if (LE and LE.get("regrasp")) else (f"r{side}_lift2" if MLIFT else f"r{side}_lift")),
                            Step(f"r{side}_layB", FH.JointPath(side, lay2_knots(side, "lay"), float(L2.get("T_lay", 3.5)), name=f"r{side}_layB", hold_s=0.2, claims=arm),
                                 lane=side, after=f"r{side}_layA"),
                            Step(f"rel_{side}", CK.Release(f"g{side}"), lane=f"rel{side}", after=f"r{side}_layB"),
                            Step(f"r{side}_up", FH.JointPath(side, lay2_knots(side, "up"), 1.5, name=f"r{side}_up", claims=arm), lane=side, after=f"rel_{side}")]
                    if L2.get("tidy"):                 # tidy (squaring pull) between the lay and the release
                        out[-2] = Step(f"r{side}_tidy", FH.JointPath(side, lay2_knots(side, "tidy"), float(L2.get("T_tidy", 1.5)), name=f"r{side}_tidy",
                                                                     hold_s=float(L2.get("tidy_hold", 0.2)), claims=arm), lane=side,
                                       after="tidy_lean" if (L2.get("tidy_lean") and not L2.get("tidy_lean_par")) else f"r{side}_layB")
                        out.insert(len(out) - 1, Step(f"rel_{side}", CK.Release(f"g{side}"), lane=f"rel{side}", after=f"r{side}_tidy"))
                    if L2.get("nudge"):                # nudge the stack back after the hands come up (opt-in)
                        assert out[-1].name == f"r{side}_up"     # the nudge replaces the hands-up move (it starts up and back)
                        out[-1] = Step(f"r{side}_nudge", FH.JointPath(side, lay2_knots(side, "nudge"), float(L2.get("T_nudge", 2.0)), name=f"r{side}_nudge",
                                                                      hold_s=0.1, claims=arm), lane=side, after=f"rel_{side}")
                    if L2.get("wait") and side == "L":     # the idle L arm drifts toward home (a fraction) during the push, not frozen raised
                        def _wait_q(ctx, a=float(L2["wait"])):
                            names, it = list(ctx.info["actuator_names"]), ctx.info["init_targets"]
                            return [{n: float(ctx.cmd.targets[ctx.cmd.index[n]]) + a * (float(it[i]) - float(ctx.cmd.targets[ctx.cmd.index[n]]))
                                     for i, n in enumerate(names) if n.startswith("L_") and not any(l_ in n for l_ in ("hip", "knee", "ankle", "toe"))}]
                        out.append(Step("rL_wait", FH.JointPath("L", _wait_q, float(L2.get("T_wait", 5.5)), name="rL_wait", claims=arm), lane="L", after="rL_nudge" if L2.get("nudge") else "rL_up"))
                    continue
                out += [Step(f"r{side}_layA", FH.JointPath(side, lay_knots(side, [0, 1], trunk=q_lay), TA, name=f"r{side}_layA", claims=arm),
                             lane=side, after=f"r{side}_lift2" if MLIFT else f"r{side}_lift"),
                        Step(f"r{side}_layB", FH.JointPath(side, lay_knots(side, [2, 3]), TB, name=f"r{side}_layB", hold_s=0.3, claims=arm),
                             lane=side, after=f"r{side}_layA"),
                        Step(f"rel_{side}", CK.Release(f"g{side}"), lane=f"rel{side}", after=f"r{side}_layB"),
                        Step(f"r{side}_up", FH.JointPath(side, lay_knots(side, [4]), 1.5, name=f"r{side}_up", claims=arm),
                             lane=side, after=f"rel_{side}")]
            LP = TUNE.get("lpush")            # opt-in: after the lay (both still pinched) L lets go, pushes the drawer shut by its bar
            if LP and L2:                     # (R keeps the stack pinched on the top, so E5 cannot fire), comes back and re-pinches, then the tidy
                from _lib import drawer_door as dd
                from _lib import palmpress as PPm
                hqL = PPm.flat_q("L", float(LP.get("mcp", 0.15)), float(LP.get("curl", 0.2)))
                _dax = lambda c: -dd.unit(np.asarray(c.info["constants"]["objects"][P.DRAWER]["joint"]["axis_world"], float))

                def _lp_meas(ctx):
                    k = ctx.kin
                    k.sync(ctx.obs["mj_qpos"])
                    k.set_commanded(ctx.cmd.targets, skip=P.BODY_SKIP)
                    k._fk()
                    w = k.wrist("L")
                    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith("L_")}
                    return w, seed

                def _lp_solve(ctx, poses, hq, seed, tag):
                    ko = FH.keep_outs(ctx, "L", boxes=P.drawer_boxes(ctx))
                    sols = FH.chain(ctx, "L", poses, [hq] * len(poses), ko, seed=seed, iters=200)
                    errs = [round(1e3 * float(so.pos_err_true_m), 1) for _, so in sols]
                    ctx.mark(skill="ts_lpush", tag=tag, err=errs)
                    print("GM lpush", tag, "t %.2f" % ctx.t, "wrists", [np.round(p_.p, 3).tolist() for p_ in poses], "err mm", errs, flush=True)
                    return [EPm.arm_only(ctx, "L", q, False) if hq is None else q for q, _ in sols]

                from _lib import edgepinch as EPm

                def _push_pose(ctx, so):
                    hp = np.asarray(ctx.info["constants"]["objects"][P.DRAWER]["handle_pose0"]["pos"], float)
                    ax = -_dax(ctx)
                    cpt = np.array([float(LP.get("x", -0.05)), hp[1] - 0.005, hp[2] + float(LP.get("dz", 0.0))]) + P.drawer_q(ctx) * ax
                    return _pp(ctx, cpt, -ax, so, float(LP.get("b", 0.0)), LP.get("f", [0.0, 0.0, -1.0]))

                def _pp(ctx, cpt, d, so, b, f):       # pads facing d tilted b deg downward; fingers along f (made perpendicular)
                    bb_ = math.radians(b)
                    n_w = np.array([d[0], d[1] * math.cos(bb_), -math.sin(bb_)])
                    pf = dd.pad_frame(ctx, "L", hqL, point="pads")
                    return dd.pad_pose(pf, cpt, d, np.asarray(f, float), so, n_w=n_w)

                def lp_down(ctx):              # up off the released stack, over the top's front edge, down to the bar (pads on its body side)
                    w, seed = _lp_meas(ctx)
                    st["lp_rel"] = (np.array(w.p), np.array(w.R), dict(seed))
                    if LP.get("gate"):          # plan-time table: L pad on the bar's body side, from the measured body
                        hp = np.asarray(ctx.info["constants"]["objects"][P.DRAWER]["handle_pose0"]["pos"], float)
                        ax = -_dax(ctx)
                        for x_ in LP["gate"].get("x", [-0.08, -0.03]):
                            for dz_ in LP["gate"].get("dz", [0.0]):
                                cpt = np.array([x_, hp[1] - 0.005, hp[2] + dz_]) + P.drawer_q(ctx) * ax
                                for b_ in LP["gate"].get("b", [0, 30, 60]):
                                    for fn_, f_ in (("in", [1, 0, 0]), ("down", [0, 0.3, -1]), ("up", [0, 0.3, 1]), ("out", [-1, 0, 0])):
                                        Pg = _pp(ctx, cpt, -ax, 0.0, b_, f_)
                                        (qg, sg), = FH.chain(ctx, "L", [Pg], [hqL], FH.keep_outs(ctx, "L", boxes=P.drawer_boxes(ctx)), seed=seed, iters=200)
                                        print("GM lpgate x %.2f dz %.2f b %d f %s err %.1f" % (x_, dz_, b_, fn_, 1e3 * float(sg.pos_err_true_m)),
                                              {k_: round(math.degrees(qg.get(f"L_{k_}", 0.0))) for k_ in GM.ANG}, flush=True)
                    Pp = _push_pose(ctx, float(LP.get("so", 0.03)))
                    vias = [Pose(w.p + np.array([0.0, 0.0, float(LP.get("up", 0.05))]), w.R)]
                    vias += [Pose(np.asarray(v, float), Pp.R) for v in LP.get("vias", [[-0.06, 0.02, 1.02]])]
                    return _lp_solve(ctx, vias + [Pp], hqL, seed, "down")

                def lp_back(ctx):              # retract, up over the front edge, back above the release pose, down onto it (hand open)
                    w, seed = _lp_meas(ctx)
                    p0, R0, q0 = st["lp_rel"]
                    hq_open = dict(plan_r(ctx, "L")["q_open"])
                    vias = [Pose(w.p + np.asarray(LP.get("bup", [0.0, -0.03, 0.06]), float), w.R)]
                    vias += [Pose(np.asarray(v, float), R0) for v in LP.get("bvias", [[-0.06, 0.12, 1.04]])]
                    vias += [Pose(p0 + np.array([0.0, 0.0, float(LP.get("up", 0.05))]), R0), Pose(p0 + np.array([0.0, 0.0, float(LP.get("dz2", 0.0))]), R0)]
                    return _lp_solve(ctx, vias, hq_open, seed, "back")

                class RePinch(GM.GarmentPick):
                    def start(self, ctx):
                        pl = plan_r(ctx, "L")
                        self.n0, self.q_open = pl["n"], dict(pl["q_open"])
                        return GM.GarmentPick.start(self, ctx)
                held2 = lambda c: bool(c.blackboard.get("gL2_held"))
                if LP.get("hook"):             # the L hand (empty after the lay: its pinch lets go at ~35.3 s) does the mirror of R's hook push;
                    HL = {"L" + k_[1:]: v_ for k_, v_ in P.HOOK.items()}       # R keeps the stack pinched, so E5 waits for the tidy's release

                    def lh_knots(spec, tag, store=False, hand=None):
                        def f(ctx):
                            w, seed = _lp_meas(ctx)
                            if store:
                                st["lp_rel"] = (np.array(w.p), np.array(w.R), dict(seed))
                            bar = ctx.blackboard["ts_bar"]
                            if "lh_f" not in st:
                                st["lh_f"] = P.hook_frame(ctx, HL, side="L")
                            loc, pn_l, a_l = st["lh_f"]
                            ko = ctx.kin.default_keep_outs(ctx.scene, "L", grasp=(P.DRAWER, P.DRAWER + "_drawer"), cross_body=True, mounted="geom", containers="exact")
                            outq, errs = [], []
                            for qv, dzv, gv in spec:
                                qv = P.drawer_q(ctx) if qv is None else float(qv)
                                c = bar.at(qv) + float(LP.get("xo", -0.195)) * bar.al + dzv * np.array([0.0, 0.0, 1.0]) - (bar.r + gv) * bar.n
                                so = P.solve_meas(ctx, "L", P.frame_pose(loc, c, [(pn_l, bar.n), (a_l, -bar.al)]), HL, ko, seed=seed, iters=200,
                                                  restarts=True, w_rot=float(LP.get("wrot", 0.15)), trunk=bool(LP.get("trunk", 0)) and tag.startswith("push"))
                                q = {n: float(v) for n, v in so.targets.items() if n.startswith("L_") or (LP.get("trunk") and tag.startswith("push") and n in P.tnames(ctx))}
                                q.update(HL if hand is None else hand)
                                seed = dict(q)
                                outq.append(q)
                                errs.append(round(1e3 * float(so.pos_err_true_m), 1))
                            ctx.mark(skill="ts_lhook", tag=tag, err=errs)
                            print("GM lhook", tag, "t %.2f q %.3f err mm" % (ctx.t, P.drawer_q(ctx)), errs, flush=True)
                            return outq
                        return f
                    stL = {"L_arm": 1.0, "L_hand": 1.0}
                    clL = ("L_arm", "L_hand")
                    out += [Step("lp_rel", CK.Release("gL"), lane="relLp", after="rL_layB"),
                            Step("lh_pre", FH.JointPath("L", lh_knots([(None, P.PRE_DZ + 0.04, P.PRE_GAP - 0.04), (None, P.PRE_DZ, P.PRE_GAP)], "pre", True),
                                                        float(LP.get("T_pre", 1.6)), name="lh_pre", claims=clL), lane="L", after="lp_rel"),
                            Step("lh_in", FH.JointPath("L", lh_knots([(None, P.HOOK_DZ, P.PUSH_GAP)], "in"), 0.6, name="lh_in", claims=clL, stiff=stL), lane="L", after="lh_pre")]
                    prev_ = "lh_in"
                    for i_, qv_ in enumerate(LP.get("push_q", [0.19, 0.10, 0.06, 0.035])):
                        Tps_ = LP.get("T_pseg", 0.8)
                        out.append(Step(f"lh_push{i_}", FH.JointPath("L", lh_knots([(float(qv_), P.HOOK_DZ, P.PUSH_GAP)], f"push{i_}"), float(Tps_[i_] if isinstance(Tps_, list) else Tps_),
                                                                     name=f"lh_push{i_}", claims=clL + (("trunk",) if LP.get("trunk") else ()), stiff=stL, hold_s=0.02), lane="L", after=prev_))
                        prev_ = f"lh_push{i_}"
                    if LP.get("open_first"):       # the curled ring / little fingers catch the drawer when the hook lifts out: open the hand at the bar first
                        out.append(Step("lh_open", FH.JointPath("L", lh_knots([tuple(x_) for x_ in LP["open_first"]], "open", hand=hqL), float(LP.get("T_open", 0.4)),
                                                                name="lh_open", claims=clL), lane="L", after=prev_))
                        prev_ = "lh_open"
                    out += [Step("lh_out", FH.JointPath("L", lh_knots([tuple(x_) for x_ in LP["out_spec"]] if LP.get("out_spec") else [(None, P.OUT_DZ, P.PRE_GAP - 0.03)], "out", hand=hqL if LP.get("open_first") else None), float(LP.get("T_out", 0.7)), name="lh_out", claims=clL), lane="L", after=prev_),
                            Step("lp_back", FH.JointPath("L", lp_back, float(LP.get("T_back", 2.2)), name="lp_back", hold_s=0.1, claims=("L_arm", "L_hand")), lane="L", after="lh_out")]
                    for s_ in out:
                        if s_.name in ("rR_tidy", "rL_tidy"):
                            s_.after = "lp_back"
            if LP and L2 and not LP.get("hook"):
                out += [Step("lp_rel", CK.Release("gL"), lane="relLp", after="rL_layB"),
                        Step("lp_down", FH.JointPath("L", lp_down, float(LP.get("T_down", 2.0)), name="lp_down", claims=("L_arm",)), lane="L", after="lp_rel"),
                        Step("lp_push", dd.LeafPush("L", P.DRAWER, float(LP.get("q", 0.0)), _dax, hqL, T=float(LP.get("T", 1.5)), parts=(P.DRAWER, P.DRAWER + "_drawer"),
                                                    retract=float(LP.get("ret", 0.04)), seek_max=float(LP.get("seek", 0.08))), lane="L", after="lp_down"),
                        Step("lp_back", FH.JointPath("L", lp_back, float(LP.get("T_back", 2.2)), name="lp_back", hold_s=0.1, claims=("L_arm", "L_hand")), lane="L", after="lp_push"),
                        Step("lp_pinch", RePinch("L", CLOTH, "gL2", (0, 0, 1), {}, mode="straddle", arm=False, verbose=0.25, F_hold=float(TUNE.get("Fh", 8.0)),
                                                 F_held=float(TUNE.get("Fheld", 3.0)), share_th=0.5, T_squeeze=6.0, tries=1, d_min=0.02), lane="L_hand", after="lp_back")]
                if LP.get("hold_drift"):       # R is not frozen while it waits: a slow small drift of its pinch (wrist offset, orientation kept)
                    TUNE.setdefault("lp_drift", [LP["hold_drift"]])
                    out.append(Step("lp_rwait", FH.JointPath("R", mlift_knots("R", "lp_drift"), float(LP.get("T_drift", 5.0)), name="lp_rwait", claims=("R_arm",)), lane="R", after="rR_layB"))
                for s_ in out:
                    if s_.name in ("rR_tidy", "rL_tidy"):
                        s_.after, s_.when = "lp_back", held2
                    if s_.name == "rel_L":
                        s_.skill = CK.Release("gL2")
            RPU = TUNE.get("rpush")           # opt-in (the L push is out of reach): after the lay L keeps the stack pinched on the top,
            if RPU and L2:                    # R lets go, does the hook push (push_pre .. push_out, rewired below), comes back, re-pinches; then the tidy
                def _meas(ctx, side):
                    k = ctx.kin
                    k.sync(ctx.obs["mj_qpos"])
                    k.set_commanded(ctx.cmd.targets, skip=P.BODY_SKIP)
                    k._fk()
                    w = k.wrist(side)
                    seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith(side + "_")}
                    return w, seed

                def rp_up(ctx):
                    w, seed = _meas(ctx, "R")
                    st["rp_rel"] = (np.array(w.p), np.array(w.R))
                    ko = FH.keep_outs(ctx, "R", table=False)
                    sols = FH.chain(ctx, "R", [Pose(w.p + np.asarray(o, float), w.R) for o in RPU.get("up", [[0.0, -0.02, 0.06]])],
                                    [dict(plan_r(ctx, "R")["q_open"])] * len(RPU.get("up", [[0.0, -0.02, 0.06]])), ko, seed=seed, iters=200)
                    print("GM rpush up t %.2f err mm" % ctx.t, [round(1e3 * float(so.pos_err_true_m), 1) for _, so in sols], flush=True)
                    return [q for q, _ in sols]

                def rp_back(ctx):
                    w, seed = _meas(ctx, "R")
                    p0, R0 = st["rp_rel"]
                    ko = FH.keep_outs(ctx, "R", boxes=P.drawer_boxes(ctx))
                    poses = [Pose(np.asarray(v, float), R0) for v in RPU.get("vias", [[0.30, 0.10, 1.05]])]
                    poses += [Pose(p0 + np.array([0.0, 0.0, float(RPU.get("above", 0.05))]), R0), Pose(p0 + np.array([0.0, 0.0, float(RPU.get("dz2", 0.0))]), R0)]
                    sols = FH.chain(ctx, "R", poses, [dict(plan_r(ctx, "R")["q_open"])] * len(poses), ko, seed=seed, iters=200)
                    errs = [round(1e3 * float(so.pos_err_true_m), 1) for _, so in sols]
                    ctx.mark(skill="ts_rpush_back", err=errs)
                    print("GM rpush back t %.2f wrist0" % ctx.t, np.round(p0, 3).tolist(), "err mm", errs, flush=True)
                    return [q for q, _ in sols]

                class RePinchR(GM.GarmentPick):
                    def start(self, ctx):
                        pl = plan_r(ctx, "R")
                        self.n0, self.q_open = pl["n"], dict(pl["q_open"])
                        return GM.GarmentPick.start(self, ctx)
                out += [Step("rp_rel", CK.Release("gR"), lane="relRp", after="rR_layB"),
                        Step("rp_up", FH.JointPath("R", rp_up, float(RPU.get("T_up", 1.0)), name="rp_up", claims=("R_arm", "R_hand")), lane="R", after="rp_rel"),
                        Step("rp_back", FH.JointPath("R", rp_back, float(RPU.get("T_back", 2.4)), name="rp_back", hold_s=0.1, claims=("R_arm", "R_hand")), lane="R", after="push_out"),
                        Step("rp_pinch", RePinchR("R", CLOTH, "gR2", (0, 0, 1), {}, mode="straddle", arm=False, verbose=0.25, F_hold=float(TUNE.get("Fh", 8.0)),
                                                  F_held=float(TUNE.get("Fheld", 3.0)), share_th=0.5, T_squeeze=6.0, tries=1, d_min=0.02), lane="R_hand", after="rp_back")]
                if RPU.get("l_drift"):         # L is not frozen while it holds: a slow small drift of its pinch
                    TUNE.setdefault("rp_drift", [RPU["l_drift"]])
                    out.append(Step("rp_lwait", FH.JointPath("L", mlift_knots("L", "rp_drift"), float(RPU.get("T_drift", 5.0)), name="rp_lwait", claims=("L_arm",)), lane="L", after="rL_layB"))
                held2r = lambda c: bool(c.blackboard.get("gR2_held"))
                for s_ in out:
                    if s_.name in ("rR_tidy", "rL_tidy"):
                        s_.after, s_.when = "rp_back", held2r
                    if s_.name == "rel_R":
                        s_.skill = CK.Release("gR2")
            UNL = TUNE.get("unlean")          # straighten to this fraction of lean2's flex before the push (stance)
            if UNL is not None:
                out.append(Step("unlean", P.SB.TrunkTo(lambda c: {n: (v * float(UNL) if n.endswith("_flex") else 0.0) for n, v in st["q_lean2"].items()},
                                                       T=float(TUNE.get("T_unlean", 1.5)), name="unlean"), lane="trunk",
                                after=TUNE.get("unlean_after") or ("rR_nudge" if (L2 and L2.get("nudge")) else "rR_up")))   # opt-in unlean_after
            stR = {"R_arm": 1.0, "R_hand": 1.0}
            clR = ("R_arm", "R_hand", "trunk")
            def _pxo(fn):                       # push_xo = hook the bar nearer its middle for the push (stance)
                if TUNE.get("push_xo") is None:
                    return fn

                def g(ctx):
                    P.hook_pose.__globals__["XO"] = float(TUNE["push_xo"])   # P is a namespace copy: set the module global
                    return fn(ctx)
                return g
            out += [Step("push_pre", FH.JointPath("R", _pxo(P.hook_knots([(None, P.PRE_DZ + 0.04, P.PRE_GAP - 0.04), (None, P.PRE_DZ, P.PRE_GAP)], "ppre", tfree=True)),
                                                  float(TUNE.get("T_ppre", 1.8)), name="push_pre", claims=clR), lane="R",
                                 after="unlean" if UNL is not None else ("rR_nudge" if (L2 and L2.get("nudge")) else "rR_up")),
                    Step("push_in", FH.JointPath("R", P.hook_knots([(None, P.HOOK_DZ, P.PUSH_GAP)], "pin2", tfree=True), 0.6, name="push_in",
                                                 claims=clR, stiff=stR), lane="R", after="push_pre")]
            prev = "push_in"
            for i, qv in enumerate(TUNE.get("push_q", [0.19, 0.10, 0.02, -0.01])):
                out.append(Step(f"push{i}", FH.JointPath("R", P.hook_knots([(float(qv), float(TUNE.get("push_dz", P.HOOK_DZ)), P.PUSH_GAP)], f"push{i}", tfree=True),
                                                         float(TUNE.get("T_pseg", 0.6)), name=f"push{i}", claims=clR, stiff=stR, hold_s=0.02),
                                lane="R", after=prev,
                                until=None if TUNE.get("push_until") is None else (lambda c: P.drawer_q(c) <= float(TUNE["push_until"]))))   # opt-in: stall-aware push (stop pressing once closed)
                prev = f"push{i}"

            def home_knots(side):
                def f(ctx):
                    names, it = list(ctx.info["actuator_names"]), ctx.info["init_targets"]
                    return [{n: float(it[i]) for i, n in enumerate(names) if n.startswith(side + "_")
                             and not any(l_ in n for l_ in ("hip", "knee", "ankle", "toe"))}]
                return f
            def _hvia(f):                       # opt-in homeL_via {joint: +deg}: lift the L hand off the dresser front (elbow) before home
                def g(ctx):
                    if TUNE.get("homeL_wvias") is not None:   # wrist offsets (world, from the current wrist): back from the dresser front, then home
                        from hoigenbench.skills.kin import Pose as _Po
                        from _lib import edgepinch as EPm
                        k = ctx.kin
                        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets, skip=P.BODY_SKIP); k._fk()
                        w = k.wrist("L")
                        seed = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in ctx.info["actuator_names"] if n.startswith("L_")}
                        poses = [_Po(w.p + np.asarray(o, float), w.R) for o in TUNE["homeL_wvias"]]
                        sols = FH.chain(ctx, "L", poses, [None] * len(poses), FH.keep_outs(ctx, "L", boxes=P.drawer_boxes(ctx)), seed=seed, iters=200)
                        print("GM homeL vias t %.2f" % ctx.t, [np.round(p_.p, 3).tolist() for p_ in poses], "err mm", [round(1e3 * float(so.pos_err_true_m), 1) for _, so in sols], flush=True)
                        return [EPm.arm_only(ctx, "L", q, False) for q, _ in sols] + f(ctx)
                    cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in f(ctx)[0]}
                    via = {n: v + math.radians(float(TUNE["homeL_via"].get(n, 0.0))) for n, v in cur.items()}
                    return [via] + f(ctx)
                return g
            out += [Step("push_out", FH.JointPath("R", P.hook_knots([(None, P.OUT_DZ, P.PRE_GAP - 0.03)], "pout", tfree=True), 0.7,
                                                  name="push_out", claims=clR), lane="R", after=prev),
                    Step("homeR", FH.JointPath("R", home_knots("R"), 2.0, name="homeR", claims=("R_arm", "R_hand")), lane="R", after="push_out"),
                    Step("homeT", P.SB.TrunkTo(None, T=2.0, name="homeT"), lane="trunk", after="push_out"),
                    Step("homeL", FH.JointPath("L", home_knots("L") if (TUNE.get("homeL_via") is None and TUNE.get("homeL_wvias") is None) else _hvia(home_knots("L")), float(TUNE.get("T_homeL", 2.5)), name="homeL", claims=("L_arm", "L_hand")), lane="L", after=TUNE.get("homeL_after", "rL_up"))]   # homeL_after push_out = the L hand's home pose lands on the open drawer's front
            if TUNE.get("lpush") and TUNE.get("lay2"):      # the drawer is already shut (L, before the tidy): no R hook push; homes after the hands come up
                _pn = {"push_pre", "push_in", "push_out"} | {f"push{i}" for i in range(len(TUNE.get("push_q", [0, 0, 0, 0])))}
                out = [s_ for s_ in out if s_.name not in _pn]
                for s_ in out:
                    if s_.name == "homeR":
                        s_.after = "rR_up"
                    if s_.name == "homeT":
                        s_.after = "unlean" if TUNE.get("unlean") is not None else "rR_up"
                    if s_.name == "homeL":
                        s_.after = "rL_up"
            if TUNE.get("rpush") and TUNE.get("lay2"):      # R's hook push runs right after R lets go at the lay end (no unlean: L holds the stack)
                for s_ in out:
                    if s_.name == "push_pre":
                        s_.after = "rp_up"
                    if s_.name == "homeR":
                        s_.after = "rR_up"
                    if s_.name == "homeT":
                        s_.after = "unlean" if TUNE.get("unlean") is not None else "rR_up"
                    if s_.name == "homeL":
                        s_.after = "rL_up"
        if TUNE.get("lay"):
            from _lib import clothpick as CK
            for side in SIDESR:
                out += [Step(f"r{side}_lay", FH.JointPath(side, (lambda sd: lambda c: plan_r(c, sd)["lay"][:-1])(side), float(TUNE.get("T_lay", 5.0)), name=f"r{side}_lay", hold_s=0.5,
                                                          claims=(f"{side}_arm",)), lane=side, after=f"r{side}_lift"),
                        Step(f"rel_{side}", CK.Release(f"g{side}"), lane=f"rel{side}", after=f"r{side}_lay"),
                        Step(f"r{side}_up", FH.JointPath(side, (lambda sd: lambda c: plan_r(c, sd)["lay"][-1:])(side), 2.0, name=f"r{side}_up", claims=(f"{side}_arm",)),
                             lane=side, after=f"r{side}_lay", when=(lambda sd: lambda c: bool(c.blackboard.get(f"g{sd}_released")))(side))]

        if TUNE.get("lean"):
            # lay on top by a seated lean: the lean carries the held curtain over the chest top, the arms lower it
            # into a pile, both pinches open, the arms rise, the trunk sits back.
            from _lib import clothpick as CK
            from _lib import seatlean as SL
            rel = lambda c: all(bool(c.blackboard.get(f"g{s_}_released")) for s_ in SIDESR)
            out.append(Step("k13_lean", SL.SeatedLean(float(TUNE["lean"]), T=float(TUNE.get("T_lean", 2.5)), until=rel, back=True, T_back=2.5),
                            lane="trunk", after=f"r{SIDESR[-1]}_lift"))
            for side in SIDESR:
                out += [Step(f"r{side}_low", FH.JointPath(side, (lambda sd: lambda c: plan_r(c, sd)["low"])(side), float(TUNE.get("T_low", 3.0)), name=f"r{side}_low", hold_s=0.4,
                                                          claims=(f"{side}_arm",)), lane=side, after=f"r{side}_lift", when=lambda c: c.t >= c.blackboard.get("k13_t_lean", 1e9)),
                        Step(f"rel_{side}", CK.Release(f"g{side}"), lane=f"rel{side}", after=f"r{side}_low"),
                        Step(f"r{side}_up", FH.JointPath(side, (lambda sd: lambda c: plan_r(c, sd)["lift"][-1:])(side), 2.0, name=f"r{side}_up", claims=(f"{side}_arm",)),
                             lane=side, after=f"r{side}_low", when=(lambda sd: lambda c: bool(c.blackboard.get(f"g{sd}_released")))(side))]

            class LeanClock(Skill):
                name = "k13_leanclock"
                claims = ()

                def __init__(self):
                    self.timeout_s = 5.0

                def start(self, ctx):
                    ctx.blackboard["k13_t_lean"] = ctx.t + float(TUNE.get("T_lean", 2.5)) + 0.2

                def step(self, ctx):
                    return Status.DONE
            out.append(Step("k13_leanclock", LeanClock(), lane="clock", after=f"r{SIDESR[-1]}_lift"))

        class Watch3(Skill):
            name = "k13_watch3"
            claims = ()

            def __init__(self):
                self.timeout_s, self.nx = 100.0, 0.0

            def start(self, ctx):
                pass

            def step(self, ctx):
                if ctx.t >= self.nx and "V0" in st:
                    self.nx = ctx.t + 0.5
                    V, V0, bb = CP.cloth_verts(ctx, CLOTH), st["V0"], ctx.blackboard
                    z0_ = float(V0[:, 2].min())
                    lay = np.digitize(V0[:, 2], [z0_ + 0.003, z0_ + 0.0095])
                    print("GM ridge t %.2f q %.3f" % (ctx.t, P.drawer_q(ctx)), GM.hold_stats(V, V0, 0.91), "rise mm by layer",
                          [round(1e3 * float((V[lay == k, 2] - V0[lay == k, 2]).max()), 0) if (lay == k).any() else None for k in (0, 1, 2)],
                          "y %.2f..%.2f" % (float(V[:, 1].min()), float(V[:, 1].max())), "zmax %.3f" % float(V[:, 2].max()), "rel", [bool(bb.get(f"g{s_}_released")) for s_ in SIDESR],
                          "held", [bool(bb.get(f"g{s_}_held")) for s_ in SIDESR], "fail", [bool(bb.get(f"g{s_}_failed")) for s_ in SIDESR],
                          "slip", [round(1e3 * float(bb.get(f"g{s_}_slip") or 0.0), 1) for s_ in SIDESR], flush=True)
                    if LE:
                        print("GM shape t %.2f rms_cm %.2f x %.3f..%.3f z %.3f..%.3f" % (ctx.t, 100 * GM.kabsch_rms(V, V0), V[:, 0].min(), V[:, 0].max(), V[:, 2].min(), V[:, 2].max()), flush=True)
                return Status.RUNNING
        out.append(Step("k13_watch3", Watch3(), lane="watch", when=lambda c: c.t >= T0))
        return out

    both = lambda c: bool(c.blackboard.get("gR_held")) and bool(c.blackboard.get("gL_held"))
    out = []
    for side in "RL":
        ss, pinch = GM.pick_steps(side, CLOTH, plan_fn(side), support=SUPPORT, follow_mm=float(TUNE.get("follow", 8.0)), key=f"g{side}",
                                  lift=LIFT, T_reach=float(TUNE.get("T_reach", 3.0)), T_lift=float(TUNE.get("T_lift", 3.0)), hold_s=3.0,
                                  pinch_kw=dict(pk), arm=bool(TUNE.get("arm", 1)), after="R_unhook" if side == "R" else None)
        ss[0].when = lambda c: c.t >= T0
        ss[-1].when = both
        out += ss

    class Watch(Skill):
        name = "k13_watch"
        claims = ()

        def __init__(self):
            self.timeout_s, self.nx = 100.0, 0.0

        def start(self, ctx):
            pass

        def step(self, ctx):
            if ctx.t >= self.nx and "V0" in st:
                self.nx = ctx.t + 0.5
                V = CP.cloth_verts(ctx, CLOTH)
                bb = ctx.blackboard
                print("GM watch t %.2f q %.3f" % (ctx.t, P.drawer_q(ctx)), GM.hold_stats(V, st["V0"], 0.91), "z>0.80 %.2f" % float((V[:, 2] > 0.80).mean()),
                      "held", bool(bb.get("gR_held")), bool(bb.get("gL_held")), "fail", bool(bb.get("gR_failed")), bool(bb.get("gL_failed")), flush=True)
            return Status.RUNNING
    out.append(Step("k13_watch", Watch(), lane="watch", when=lambda c: c.t >= T0))
    return out
