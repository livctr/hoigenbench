"""dry_pot_towel v4 wipe stage, after plan.py's towel take + pan pick: in-hand
re-grip of the pinched towel into a fist (clothgrip.ClothGrip from_hold), then >= 20 s of arc strokes along the held pan's
inner wall (clothgrip.StrokeLoad). Replaces plan.py's earlier wipe items; the last step is named W_exit."""
import json, math, os
from pathlib import Path
import numpy as np
from _lib import clothgrip as CG
from _lib import finehand as FH
from _lib import pour as PL
from _lib import thintool as TT
from _lib.knobs import knob
from hoigenbench.skills.executor import Step
from hoigenbench.skills.kin import Pose
from dp_mon import Mon

KEY, CLOTH, POT = "cg", "towel", "pot"
UP = (knob("K.ux", 0.10), knob("K.uy", 0.12), knob("K.uz", 1.06))      # wrist while the hand turns thumb-up
FDIR = (knob("K.fx", -0.4), knob("K.fy", 0.9), knob("K.fz", 0.1))      # finger direction (world) in the fist hold
TILT = knob("K.tilt", 0.0)                                             # deg: little-finger side off straight down, toward -x
UPZ = knob("K.up", 0.0)
PX, PY, HP = knob("K.px", 0.0), knob("K.py", 0.0), knob("K.h", 0.13)   # pinch over the pan (pan frame x, y; m over the rim)
MAXT, LEAN = knob("K.maxt", 0.0), knob("K.lean", 0.0)
PICK = int(knob("K.pick", 0))
REST = int(knob("P.rest", 1))    # the pan is set on the counter after the re-grip; the strokes wait for it
MODE = str(knob("K.mode", "pan"))      # "pan": re-grip over the held pan, strokes on its inner wall (case b). "table": re-grip where the
#                                        towel was parked after the take off the BAR, strokes on the counter top (case c)
ON_TABLE = MODE in ("table", "pantable")   # "pantable": re-grip over the pan (as case b), strokes on the counter top
TX0, TX1, TY, TZG = knob("K.tx0", 0.14), knob("K.tx1", 0.28), knob("K.ty", 0.20), knob("K.tzg", 0.05)
AUTO_F, ACROSS = int(knob("K.autof", 1)), knob("K.across", 65.0)
T_ROLL, T_OVER, T_IN = knob("K.Troll", 3.5), knob("K.Tover", 2.5), knob("K.Tin", 1.6)
ZG, RIN = knob("K.zg", 0.06), knob("K.rin", 0.045)                     # fist centre above the pan floor; its distance inside the wall at depth 0
AZ0, SPAN = knob("K.az0", -1.0), knob("K.span", 110.0)                 # arc centre (deg, pan frame; < 0: scan) and width
NLO, NHI = knob("K.Nlo", 5.0), knob("K.Nhi", 12.0)
TMAX = knob("K.tmax", 62.0)
TS, TSTROKE = knob("K.Ts", 20.5), knob("K.Tstroke", 1.7)
FD, FMAX = knob("K.Fd", 2.0), knob("K.Fmax", 6.0)
# stroke pattern over the RESTED pan (reach scan: 0-11 mm at every 30 deg azimuth, so the whole wall is in reach).
# "arc" = the back-and-forth arc of K.span; "lap" = continuous laps of NSEC sectors at each level of ZLEV (direction
# reversed per lap), then NFLOOR passes across the floor, then the cycle again
PAT = str(knob("K.pat", "arc"))   # d4: "lap" 62.8 % inside vs d3 "arc" 72.1 % (cloth on the palm side only)
NSEC = int(knob("K.nsec", 3))
ZLEV = (knob("K.z1", 0.06), knob("K.z2", 0.045))
NFLOOR, ZF, RF = int(knob("K.nfloor", 2)), knob("K.zf", 0.045), knob("K.rf", 0.025)
# outside strokes on the rested pan (fist outside the outer wall, pressed radially in), back and forth over the
# pan-frame azimuth window [OA0, OA1] (the handle is at 0) in NOSEC sectors, levels OZ alternated per pass
OUT = int(knob("K.out", 0))     # d4: towel lost in G_oin (inside -> outside over the rim); outside reach only az 60-180
OA0, OA1, NOSEC = knob("K.oa0", 60.0), knob("K.oa1", 300.0), int(knob("K.nosec", 2))
OZ = (knob("K.oz1", 0.040), knob("K.oz2", 0.020))
ROUT, TOS = knob("K.rout", 0.045), knob("K.Tos", 14.0)
# the hang with the FIST kept closed (towel_s9ll.py's pinch-shape t_hang dropped the towel ~3 s in, onto the table edge / lap).
# Fist-centre path (world): over the table behind the bar, along it, then forward and down over the bar; open; back out.
HANG2 = int(knob("P.hang2", 1))
_hp = lambda i, d: tuple(knob(f"H.p{i}{a}", v) for a, v in zip("xyz", d))   # noqa: E731
HPTS = [_hp(1, (0.15, 0.05, 0.88)), _hp(2, (0.30, 0.04, 0.85)), _hp(3, (0.44, 0.04, 0.84)), _hp(4, (0.44, -0.06, 0.77)),
        _hp(5, (0.43, -0.12, 0.71)), _hp(6, (0.42, -0.16, 0.67)), _hp(9, (0.42, -0.20, 0.60))]
# h1: the absolute exit knots were 64-104 mm out of reach with the open hand: exit relative to the wrist (back toward the
# person, then left and down), clear of the towel's front layer
HEXIT = [_hp(7, (0.0, -0.08, -0.02)), _hp(8, (-0.06, -0.14, -0.05))]
T_HANG, T_HEXIT = knob("H.T", 7.0), knob("H.Texit", 1.6)


def wipe_items(SP, info, qR, pot_dims, done, eff, pinch_loc):
    st = {}
    Z_T = float(info["constants"]["table"]["z_top"]) if "table" in info["constants"] else 0.74
    held = lambda c: CG.hold_ok(c, KEY)   # noqa: E731
    ko = lambda c: FH.keep_outs(c, "R", table=True)   # noqa: E731

    def setup(c):
        if "G" not in st:
            qo, qf = CG.shapes(c, "R")
            st["qo"], st["qf"], st["G"] = qo, qf, CG.geo(c, "R", qo, qf)
            G = st["G"]
            t = math.radians(TILT)
            lat_w = np.array([-math.sin(t), 0.0, -math.cos(t)])
            st["R"] = FH.frame(G.lat, lat_w, G.f, CG.unit(np.array(FDIR, float)))
            print("K12 GEO g", np.round(G.g, 3), "n_w", np.round(st["R"] @ G.n, 2), "f_w", np.round(st["R"] @ G.f, 2), flush=True)
        return st

    def knots(c, poses, hq, tag):
        seed = dict(FH.commanded(c, FH.arm_names(c.info, "R")), **hq)
        sols = FH.chain(c, "R", poses, [hq] * len(poses), ko(c), seed=seed, iters=150)
        print("K12 KNOTS", tag, "err mm", [round(float(getattr(s, "pos_err_true_m", s.pos_err_m)) * 1e3, 1) for _, s in sols], flush=True)
        return [CG.arm_only(c, "R", q) for q, _ in sols]

    def above(c):                         # the pinch (hold orientation kept) to K.h over the pan's rim centre: the towel hangs into / over the pan
        W = TT.cur_wrist(c, "R")
        p, Rp = pan(c)
        r_bot, r_top, H = pot_dims(c)
        tgt = p + Rp @ np.array([PX, PY, H]) + np.array([0.0, 0.0, HP])
        return knots(c, [Pose(tgt - np.asarray(W.R, float) @ pinch_loc, W.R)], qR, "above")

    def lift_only(c):                     # table mode: no pan; the pinch goes over the towel's bulk on the table (sensed), K.th
        W = TT.cur_wrist(c, "R")              # above the table, so the cloth hangs straight down from it
        pin = np.asarray(W.p, float) + np.asarray(W.R, float) @ pinch_loc
        V = CG.cloth_verts(c, CLOTH)
        near = V[(np.linalg.norm(V[:, :2] - pin[:2], axis=1) < 0.35) & (V[:, 2] > Z_T - 0.02)]
        b = near.mean(0) if len(near) else pin
        tgt = np.array([float(np.clip(b[0], 0.10, 0.25)), float(np.clip(b[1], 0.08, 0.25)), Z_T + knob("K.th", 0.30)])
        print("K12 BULK", np.round(b, 3), "pinch ->", np.round(tgt, 3), flush=True)
        return knots(c, [Pose(tgt - np.asarray(W.R, float) @ pinch_loc, W.R)], qR, "lift")

    def roll(c):
        s_ = setup(c)
        W = TT.cur_wrist(c, "R")
        pin = np.asarray(W.p, float) + np.asarray(W.R, float) @ pinch_loc      # the turn is about the PINCH point
        k = c.kin
        k.sync(c.obs["mj_qpos"])
        Wm = k.wrist("R")
        pin_m = np.asarray(Wm.p, float) + np.asarray(Wm.R, float) @ pinch_loc
        d = CG.exit_dir(CG.cloth_verts(c, CLOTH), pin_m)
        f_w = CG.across_dir(d, "R", ACROSS) if AUTO_F else np.array(FDIR, float)
        st["R"], off = CG.regrip_frame(s_["G"], f_w, d, max_deg=MAXT, lean_deg=LEAN)
        if PICK:                              # K.pick 1: (across, up) by reach error, then posture cost (tools/joint_ranges table)
            from _lib import posture as PO
            rows = []
            for ac in (65.0, 50.0, 80.0):
                for up in (0.1, 0.35, -0.15):
                    Rc, _ = CG.regrip_frame(s_["G"], CG.across_dir(d, "R", ac, up), d, max_deg=MAXT, lean_deg=LEAN)
                    sol = FH.solve(c, "R", Pose(pin + np.array([0.0, 0.0, UPZ]) - Rc @ pinch_loc, Rc), qR, ko(c), restarts=False)
                    q = FH.arm_q(sol, "R", qR)
                    e = float(getattr(sol, "pos_err_true_m", sol.pos_err_m)) * 1e3
                    rows.append((round(e / 10.0) * 2.0 + float(PO.posture_cost(q, c, "R")), e, ac, up, Rc))
            c.kin.sync(c.obs["mj_qpos"])
            rows.sort(key=lambda r: r[0])
            print("K12 PICK", [(round(r[0], 1), round(r[1], 1), r[2], r[3]) for r in rows[:4]], flush=True)
            st["R"] = rows[0][4]
        Rm = FH.frame(*_mid_axes(W.R, st["R"], s_["G"]))
        P1 = Pose(pin + np.array([0.0, 0.0, UPZ]) - st["R"] @ pinch_loc, st["R"])
        mid = Pose(pin + np.array([0.0, 0.0, 0.5 * UPZ]) - Rm @ pinch_loc, Rm)
        print("K12 ROLL pinch", np.round(pin, 3), "cloth dir", np.round(d, 2), "fingers ->", np.round(st["R"] @ s_["G"].f, 2), "palm ->", np.round(st["R"] @ s_["G"].n, 2), "off deg", round(off, 1),
              "wrist ->", np.round(P1.p, 3), flush=True)
        c.mark(skill="k12_roll", cloth_dir=np.round(d, 2).tolist(), off_deg=round(off, 1))
        return knots(c, [mid, P1], qR, "roll")

    def _mid_axes(Ra, Rb, G):
        la, lb = Ra @ G.lat, Rb @ G.lat
        fa, fb = Ra @ G.f, Rb @ G.f
        return G.lat, CG.unit(la + lb), G.f, CG.unit(fa + fb)

    def pan(c):
        p, Rp = PL.obj_frame(c, POT)
        return np.asarray(p, float), np.asarray(Rp, float)

    def gpose(c, loc):                    # wrist pose putting the fist centre at pan-frame point loc
        s_ = setup(c)
        p, Rp = pan(c)
        return Pose(p + Rp @ np.asarray(loc, float) - s_["R"] @ s_["G"].g, s_["R"])

    def tpose(c, x, depth):               # table mode: the fist centre TZG - depth over the table at (x, TY)
        s_ = setup(c)
        return Pose(np.array([x, TY, Z_T + TZG - depth]) - s_["R"] @ s_["G"].g, s_["R"])

    def over(c):
        if ON_TABLE:
            return knots(c, [tpose(c, TX0, -0.10)], setup(c)["qf"], "over")
        r_bot, r_top, H = pot_dims(c)
        return knots(c, [gpose(c, (0.0, 0.0, H + 0.10))], setup(c)["qf"], "over")

    def radius(c, depth):
        r_bot, r_top, H = pot_dims(c)
        return r_bot + (r_top - r_bot) / H * ZG - RIN + depth

    def scan(c):
        if "az0" in st:
            return st["az0"]
        if AZ0 >= 0:
            st["az0"] = AZ0
            return AZ0
        s_ = setup(c)
        errs = []
        for a in range(0, 360, 30):
            ar = math.radians(a)
            P = gpose(c, (radius(c, 0.0) * math.cos(ar), radius(c, 0.0) * math.sin(ar), ZG))
            sol = FH.solve(c, "R", P, s_["qf"], ko(c), restarts=False)
            errs.append(float(getattr(sol, "pos_err_true_m", sol.pos_err_m)) * 1e3)
        c.kin.sync(c.obs["mj_qpos"])
        n = len(errs)
        w = max(1, int(round(SPAN / 30.0)))
        best = min(range(n), key=lambda i: max(errs[(i + j) % n] for j in range(w + 1)))
        st["az0"] = (best * 30.0 + SPAN / 2.0) % 360.0
        print("K12 SCAN az err mm", [round(e, 1) for e in errs], "-> centre", st["az0"], flush=True)
        c.mark(skill="k12_scan", errs=[round(e, 1) for e in errs], az0=st["az0"])
        return st["az0"]

    def arc(c, depth, a0, a1, n=5):
        r = radius(c, depth)
        return [gpose(c, (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), ZG)) for a in np.linspace(a0, a1, n + 1)[1:]]

    def into(c):
        if ON_TABLE:
            return knots(c, [tpose(c, TX0, -0.03), tpose(c, TX0, -0.005)], setup(c)["qf"], "in")
        az = scan(c)
        r_bot, r_top, H = pot_dims(c)
        return knots(c, [gpose(c, (0.0, 0.0, ZG + 0.02)), *arc(c, -0.01, az - SPAN / 2, az - SPAN / 2, 1)], setup(c)["qf"], "in")

    def rad_at(c, z, depth):
        r_bot, r_top, H = pot_dims(c)
        return r_bot + (r_top - r_bot) / H * z - RIN + depth

    def lap_stroke(c, depth, i):
        az = scan(c)
        nl = NSEC * len(ZLEV)
        k = i % (nl + NFLOOR)
        if k < nl:
            lap, j = divmod(k, NSEC)
            z = ZLEV[lap]
            step = 360.0 / NSEC
            if lap % 2 == 0:
                a0, a1 = az + j * step, az + (j + 1) * step
            else:
                a0, a1 = az + (NSEC - j) * step, az + (NSEC - j - 1) * step
            r = rad_at(c, z, depth)
            return [gpose(c, (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), z)) for a in np.linspace(a0, a1, 6)[1:]]
        f = k - nl                                    # floor pass: a diameter through the centre, pressed down by depth
        a = math.radians(az + 90.0 * f)
        u = np.array([math.cos(a), math.sin(a)])
        pts = [(-RF + 2 * RF * x) for x in np.linspace(0, 1, 5)]
        return [gpose(c, (p * u[0], p * u[1], ZF - depth)) for p in pts]

    def out_rad(c, z, depth):
        r_bot, r_top, H = pot_dims(c)
        return r_bot + (r_top - r_bot) / H * z + ROUT - depth

    def oscan(c):
        if "oscan" in st:
            return
        s_ = setup(c)
        r_bot, r_top, H = pot_dims(c)
        errs = []
        for a in range(0, 360, 30):
            ar = math.radians(a)
            r = out_rad(c, OZ[0], 0.0)
            sol = FH.solve(c, "R", gpose(c, (r * math.cos(ar), r * math.sin(ar), OZ[0])), s_["qf"], ko(c), restarts=False)
            errs.append(round(float(getattr(sol, "pos_err_true_m", sol.pos_err_m)) * 1e3, 1))
        c.kin.sync(c.obs["mj_qpos"])
        st["oscan"] = errs
        print("S11dp OSCAN az 0..330 err mm", errs, flush=True)
        c.mark(skill="oscan", errs=errs)

    def out_stroke(c, depth, i):
        oscan(c)
        n = NOSEC * len(OZ)
        k = i % n
        lev, j = divmod(k, NOSEC)
        z = OZ[lev]
        step = (OA1 - OA0) / NOSEC
        if lev % 2 == 0:
            a0, a1 = OA0 + j * step, OA0 + (j + 1) * step
        else:
            a0, a1 = OA1 - j * step, OA1 - (j + 1) * step
        r = out_rad(c, z, depth)
        return [gpose(c, (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), z)) for a in np.linspace(a0, a1, 6)[1:]]

    def out_into(c):
        oscan(c)
        r_bot, r_top, H = pot_dims(c)
        a = math.radians(OA0)
        r = out_rad(c, OZ[0], -0.01)
        u = np.array([math.cos(a), math.sin(a)])
        return knots(c, [gpose(c, (0.0, 0.0, H + 0.10)), gpose(c, (r * u[0], r * u[1], H + 0.06)), gpose(c, (r * u[0], r * u[1], OZ[0]))],
                     setup(c)["qf"], "out_in")

    def stroke(c, depth, i):
        if PAT == "lap" and not ON_TABLE:
            return lap_stroke(c, depth, i)
        if ON_TABLE:
            xa, xb = (TX0, TX1) if i % 2 == 0 else (TX1, TX0)
            return [tpose(c, xa + (xb - xa) * u, depth) for u in (0.25, 0.5, 0.75, 1.0)]
        az = scan(c)
        a0, a1 = (az - SPAN / 2, az + SPAN / 2) if i % 2 == 0 else (az + SPAN / 2, az - SPAN / 2)
        return arc(c, depth, a0, a1)

    def wpose(c, pw):                     # wrist pose putting the fist centre at world point pw (fist orientation kept)
        s_ = setup(c)
        return Pose(np.asarray(pw, float) - s_["R"] @ s_["G"].g, s_["R"])

    def hang_path(c):
        return knots(c, [wpose(c, p) for p in HPTS], setup(c)["qf"], "hang")

    def hang_exit(c):
        W = TT.cur_wrist(c, "R")
        return knots(c, [Pose(np.asarray(W.p, float) + np.asarray(p, float), W.R) for p in HEXIT], setup(c)["qo"], "hexit")

    def out(c):
        if ON_TABLE:
            W = TT.cur_wrist(c, "R")
            return knots(c, [Pose(np.asarray(W.p, float) + np.array([0.0, 0.0, 0.10]), W.R)], setup(c)["qf"], "exit")
        r_bot, r_top, H = pot_dims(c)
        return knots(c, [gpose(c, (0.0, 0.0, H + 0.10))], setup(c)["qf"], "exit")

    class Grip(CG.ClothGrip):
        def start(self, ctx):
            s_ = setup(ctx)
            self.q_open, self.q_fist, self.g_loc = dict(s_["qo"]), dict(s_["qf"]), s_["G"].g
            return CG.ClothGrip.start(self, ctx)

    grip = Grip("R", CLOTH, KEY, {}, {n: 0.0 for n in FH.hand_names(info, "R")}, from_hold=True, keep=("thumb", "index", "middle"),
                go=done("G_roll"), effort=dict(eff), effort_hold=knob("K.eff", 0.6), F_digit=FD, F_max=FMAX, verbose=0.1)
    strokes = CG.StrokeLoad("R", KEY, stroke, {}, wall=(("table",) if ON_TABLE else (POT,)), cloth=CLOTH, T_total=TS, T_stroke=TSTROKE, N_goal=(NLO, NHI),
                            d0=knob("K.d0", 0.0), d_max=knob("K.dmax", 0.03), ko=ko)

    class Strokes(CG.StrokeLoad):
        pass
    strokes.hand_q = None

    def _sstart(ctx, _orig=strokes.start):
        strokes.hand_q = dict(setup(ctx)["qf"])
        return _orig(ctx)
    strokes.start = _sstart
    ostrokes = CG.StrokeLoad("R", KEY, out_stroke, {}, wall=(POT,), cloth=CLOTH, T_total=TOS, T_stroke=TSTROKE, N_goal=(NLO, NHI),
                             d0=knob("K.d0", 0.0), d_max=knob("K.dmax", 0.03), ko=ko)
    ostrokes.name = "cg_ostrokes"

    def _ostart(ctx, _orig=ostrokes.start):
        ostrokes.hand_q = dict(setup(ctx)["qf"])
        return _orig(ctx)
    ostrokes.start = _ostart
    A = ("R_arm",)

    class OpenHand(FH.HandTo):            # open to the claw shape (known only at runtime) to let the towel go on the bar
        def start(self, ctx):
            self.q1 = dict(setup(ctx)["qo"])
            return FH.HandTo.start(self, ctx)

    class _G:
        g = None
    out_dir = Path(os.environ.get("HGB_ADL_LOG_DIR", "."))

    class Mon2(Mon):
        def step(self, ctx):
            self.G = setup(ctx)["G"]
            return Mon.step(self, ctx)
    mon = Mon2(grip, strokes, KEY, CLOTH, "R", lambda: Path(os.environ.get("HGB_ADL_LOG_DIR", ".")) / "cg.json", None)

    class Guard(FH.Skill):                # dev: fail the plan (run_ref --stop-on-fail) when the re-grip fails or the towel is lost
        name, claims, timeout_s = "k_guard", (), 1e6

        def start(self, ctx):
            pass

        def step(self, ctx):
            bb = ctx.blackboard
            if bb.get(KEY + "_failed") or bb.get(KEY + "_lost") or ctx.t > TMAX:
                self.t_bad = getattr(self, "t_bad", ctx.t)
                if ctx.t - self.t_bad > 1.5:
                    print("K12 GUARD stop: failed", bb.get(KEY + "_failed"), "lost", bb.get(KEY + "_lost"), "t", round(ctx.t, 2), flush=True)
                    return FH.Status.FAILED
            return FH.Status.RUNNING
    return [
        SP.Raw(Step("K_mon", mon, lane="k12mon", after="R_grip", until=done("W_exit"))),
        SP.Raw(Step("K_guard", Guard(), lane="k12guard", after="R_grip", until=done("W_exit"))),
        SP.Raw(Step("G_grip", grip, lane="R_hand", after="R_grip", until=done("H_place" if HANG2 else "W_exit"))),
        SP.Raw(Step("G_above", FH.JointPath("R", (lift_only if MODE == "table" else above), T_OVER, claims=A, name="G_above"), lane="R", after="R_grip")),
        SP.Raw(Step("G_roll", FH.JointPath("R", roll, T_ROLL, claims=A, name="G_roll", hold_s=0.4), lane="R", after="G_above")),
        SP.Raw(Step("G_over", FH.JointPath("R", over, knob("K.Tgo", 1.5), claims=A, name="G_over"), lane="R", after="G_roll",
                    when=(lambda c: held(c) and done("L_rdown")(c)) if REST else held)),
        SP.Raw(Step("G_in", FH.JointPath("R", into, T_IN, claims=A, name="G_in"), lane="R", after="G_over")),
        SP.Raw(Step("G_strokes", strokes, lane="R", after="G_in")),
        *([SP.Raw(Step("G_oin", FH.JointPath("R", out_into, knob("K.Toin", 2.5), claims=A, name="G_oin"), lane="R", after="G_strokes")),
           SP.Raw(Step("G_ostrokes", ostrokes, lane="R", after="G_oin"))] if OUT and not ON_TABLE else []),
        SP.Raw(Step("W_exit", FH.JointPath("R", out, 1.5, claims=A, name="W_exit", hold_s=1.0), lane="R",
                    after="G_ostrokes" if OUT and not ON_TABLE else "G_strokes")),
        *([SP.Raw(Step("H_place", FH.JointPath("R", hang_path, T_HANG, claims=A, name="H_place", hold_s=0.5), lane="R", after="W_exit")),
           SP.Raw(Step("H_open", OpenHand("R", {}, T=0.6, efforts=dict(eff), name="H_open"), lane="R_hand", after="H_place")),
           SP.Raw(Step("H_exit", FH.JointPath("R", hang_exit, T_HEXIT, claims=A, name="H_exit", hold_s=0.2), lane="R", after="H_open"))]
          if HANG2 else []),
    ]
