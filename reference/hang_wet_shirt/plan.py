# 2026-12-14: reference v6 motion = the previous plan with the H1 tune baked in (no env knobs).
# 2026-12-14: reference v6 = the previous plan with the R3 tune baked in (no env knobs).
# 2026-12-14: first reference for hang_wet_shirt v4 = the v3 plan with the N1 tune baked in (no env knobs).
"""hang_wet_shirt v3 plan (2026-12-13). First body chain.

Chain (skills: _lib/twohandlift.py, clothpick.py, leanreach.py, armclear.py):
  1. R hand to the folded-up arm of the airer (open thumb-index span round the tube, fingers pointing left), push it over
     along its arc past its balance point; it swings down onto its stop (hinge damping) across the person's front.
  2. lean the trunk forward; both hands slide onto the shirt's hanging shoulder corners from the sides (thumb in front,
     index behind the hanging edge, under the washer top's lip) and pinch (ClothPick straddle).
  3. lift: off the lip and up between the rung and the washer until the shirt hangs open BEYOND the rung with `h0` of its
     length above the rung; stand upright again.
  4. cross: the hands come over the rung to the person's side (the rung now carries the shirt's middle), then lower
     quickly to just above the rung so the near half sags into a loop (a slow lowering feeds the cloth over the rung to
     the far side 1:1); release; out; home; stand still while the shirt stops swinging.
Knobs: env TS_TUNE (json).
"""
import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import clothpinch as CP  # noqa: E402
from _lib import twohandlift as TH  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

DEF = {"rho": 0.42, "lead": 0.045, "qpush": [0, 12, 24, 34], "Tpre": 1.6, "Tpush": 1.6, "Twait": 1.8, "pw0": 0.055,
       "psi": 25.0, "w0": 0.05, "ux": 0, "pv": 1.0, "vy": -0.10, "Tr": 2.4, "Fh": 4.0, "Fm": 10.0,
       "h0": 0.40, "yl": 0.045, "Tl": 3.0, "zh": 1.45, "zs": 1.02, "Ts": 1.6, "hsag": 1.0, "Tra": 1.3, "hl": 0.7, "Tun": 1.0, "yc": -0.065, "Tc": 1.2, "hc": 0.3,
       "zd": 0.08, "yd": -0.065, "Td": 0.5, "hd": 0.5, "hr": 0.4, "To": 1.0, "hs": 5.0, "trim": 1}
N1 = {"sag": 0, "h0": 0.85, "yc": -0.02, "Tc": 0.8, "yd": -0.03, "zd": 0.45, "Td": 2.0, "hd": 2.5, "yo": 0.035, "To2": 1.0, "ho": 1.0, "rho": 0.55, "qpush": [0, 10, 20, 30], "hs": 14.0, "seq2": 1, "pull": 0, "yq": -0.06, "zq": 0.85, "hq": 0.6, "yg": 0.06, "zl": 0.33, "Tlo": 2.0, "hlo": 0.6, "yf": -0.12, "zf": 0.2, "yn": -0.05, "zn": 0.34, "Tn": 2.0, "hn": 1.0, "ox": 0.13, "oy": -0.1, "oz": 0.05, "Fh": 6.5, "Fm": 12, "iy": 23, "yl": 0.06, "zh": 1.48, "hli": 1.0, "Tf": 1.4}   # N1 (baked 12-14): folded shirt (v4), lift 1.48 above the gap, lower in the gap, fold over, release
R3 = {'zh': 1.3, 'pdep': 0.05, 'pv': 0.5, 'norise': 1, 'rhy': 1, 'Twait': 0.6, 'iy': 21, 'gz': 0.002, 'gzth': 0.001, 'ph': 0.035, 'tkw': {'v_down': 0.04}, 'pkx': {'lift_mm': 10}}   # R3 (12-14, baked): floor-guarded pick, rhythm IK + no L rise (no shrug / wing), lift 1.30
H1 = {"fl": 1, "oy": -0.02, "flc2": ["out"], "hf": 0.0, "hr": 0.0, "fll": {"out": [0.15, 0.07]}}   # H1 (12-14, baked): stage blending (_lib/blend.py) lift -> low -> fold as one flowing motion (top / low holds become creeps), no fold / release holds, out flows into home 2 cm less backward
TUNE = {**DEF, **N1, **R3, **H1}
X, Y, Z = np.eye(3)
ST = {}
NY = 25


def g(k, d=None):
    return TUNE.get(k, d)


# ---- (2026-12-14) floor guard for the corner pick on the washer top ---------------------------------------
# The cloth collides with geoms only at its 1.5 mm vertex spheres, so a digit capsule pressed onto the cloth can settle
# BETWEEN vertices onto the washer top, and the gather then folds the sheet over it (the digit ends inside the cloth).
# A person never pushes a fingertip through a shirt into the washer. Guard: while the pick presses / gathers / squeezes on
# the top, no thumb / index capsule may go lower than GZ_TOP + gz (its underside stays above the vertex centres, so the
# capsule rests ON the sheet); a digit that is lower is raised (pad Jacobian), and ArmTrim stops pressing / raises the hand.
# Reads only the private kinematic model synced to obs (ctx.kin) and the washer top's height from the task layout.
GZ_TOP = 0.98
GZ_GEOMS = {"thumb": ("Thumb2", "Thumb3"), "index": ("Index3", "Index4")}


def _gz_low(k, side, digits):
    pre = "RightHand" if side == "R" else "LeftHand"
    lo = {}
    for d in digits:
        z = 9.0
        for b in GZ_GEOMS.get(d, ()):
            gid = k.m.geom(pre + b + "_c0").id
            c, r = k.d.geom_xpos[gid], float(k.m.geom_size[gid][0])
            hl = float(k.m.geom_size[gid][1]) if int(k.m.geom_type[gid]) == 3 else 0.0
            z = min(z, float(c[2]) - abs(float(k.d.geom_xmat[gid][8])) * hl - r)
        lo[d] = z
    return lo


def guard_classes(CP0, AT0, gz, tau=0.03):
    from hoigenbench.skills.context import Status as _St
    from hoigenbench.skills.reach import write as _write
    floor = GZ_TOP + float(gz)
    fl = {"thumb": GZ_TOP + float(g("gzth", gz)), "index": floor}   # per-digit floor (thumb may sit lower)
    PH = ("press", "gather", "squeeze", "check")

    class GuardPick(CP0):
        def step(self, ctx):
            st = super().step(ctx)
            if st != _St.RUNNING or getattr(self, "phase", None) not in PH:
                return st
            k = ctx.kin
            lo = _gz_low(k, self.side, self.digits)
            moved = False
            for d in self.digits:
                v = fl.get(d, floor) - lo[d]
                if v > 0.0:
                    _, J = self.jac[d].eval(ctx)
                    dq = CP.dls(J, np.array([0.0, 0.0, v * min(1.0, ctx.dt / tau)]))
                    for x, dv in zip(self.jac[d].names, dq):
                        self.q[x] += float(dv)
                    moved = True
                    self.gz_hits = getattr(self, "gz_hits", 0) + 1
            if moved:
                _write(ctx, self.q)
            return st

    class GuardTrim(AT0):
        def start(self, ctx):
            super().start(ctx)
            self.b_lim = (-2.0, self.b_lim[1])   # the guard may raise the hand more than the default 0.4 x depth

        def step(self, ctx):
            b0 = self.b
            st = super().step(ctx)
            if st != _St.RUNNING:
                return st
            k = ctx.kin
            k.sync(ctx.obs["mj_qpos"])
            lo = _gz_low(k, self.side, tuple(g("gzt", ["thumb"])))
            v = max(fl.get(d_, floor) + 0.0005 - z_ for d_, z_ in lo.items())
            if g("gzv", 0) and ctx.t >= getattr(self, "_nl", 0.0):
                self._nl = ctx.t + 0.1
                print("GZT", self.side, round(ctx.t, 2), {x: round(y * 1e3, 1) for x, y in lo.items()}, round(self.b, 3), round(b0, 3), flush=True)
            if v > 0.0:
                self.b = float(min(self.b, b0) - v * min(1.0, ctx.dt / tau) / self.depth)
                _write(ctx, {x: self.A[x] + self.b * self.dq[x] for x in self.names})
            return st

    return GuardPick, GuardTrim


def yawv(v, deg):
    th = np.radians(deg)
    c, s_ = np.cos(th), np.sin(th)
    v = np.asarray(v, float)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])


def targets(ctx):
    """The two shoulder corners' pinch points: the grid nodes one cell in from each side edge, top two rows."""
    if "tg" not in ST:
        V = CP.cloth_verts(ctx, "shirt")
        a = V[1 * NY + int(g("iy", 22))] * 1.0
        b = V[16 * NY + int(g("iy", 22))] * 1.0
        if a[0] < b[0]:
            a, b = b, a
        ST["tg"] = {"R": a, "L": b}
        print("S targets R", a.round(3).tolist(), "L", b.round(3).tolist(), "edge z", V[np.arange(18) * NY + 24, 2].round(3).tolist()[::4], flush=True)
    return ST["tg"]


class Probe(TH.Hold):
    """Print the two-arm IK error (mm) of candidate pinch frames / targets / leans (plan-time only; nothing moves)."""
    def start(self, ctx):
        from _lib import leanreach as LR
        from _lib import finehand as FH
        self.t0 = ctx.t
        k = ctx.kin
        for lean in (0, 16, 30):
            lq = LR.posture(ctx, flex=float(lean))
            for nm, aR, uR in (("yaw0", -X, Y), ("yaw25", yawv(-X, -25), yawv(Y, -25)), ("yaw50", yawv(-X, -50), yawv(Y, -50)),
                               ("pit45", np.array([-0.707, 0, -0.707]), Y), ("down", -Z, Y), ("fwd_dn", np.array([0, 0.5, -0.866]), -X),
                               ("fwd", Y, -X)):
                tw = TH.TwoHand("shirt", {"R": {"key": "zz", "u": uR, "a": aR}}, tag="pb", verbose=False)
                row = []
                for (y, z) in ((0.078, 0.912), (0.078, 1.0), (0.078, 1.08), (0.0, 0.95), (-0.065, 0.94), (-0.065, 1.30), (0.045, 1.30)):
                    k.sync(ctx.obs["mj_qpos"])
                    k.set_commanded(ctx.cmd.targets, skip=TH.BODY_SKIP)
                    k.set_commanded(lq)
                    so = k.solve("R", tw.pose(ctx, "R", [0.229, y, z]), trunk=False, keep_out=FH.keep_outs(ctx, "R", table=False),
                                 hand_q=dict(tw.shape(ctx, "R")[0]), iters=200, restarts=True, err="final", w_rot=0.5)
                    row.append(round(float(so.pos_err_true_m) * 1e3))
                print("S probe lean", lean, nm, row, flush=True)
        k.sync(ctx.obs["mj_qpos"])


class Mark(TH.Hold):
    """Set a blackboard flag (no claims)."""
    def __init__(self, key):
        TH.Hold.__init__(self, 0.0, key)
        self.key = key

    def start(self, ctx):
        self.t0 = ctx.t
        ctx.blackboard[self.key] = True


class Policy(PlanPolicy):
    def build(self, info, ctx):
        from _lib import clothpick as CK
        from _lib import armclear as AC
        from _lib import finehand as FH
        from _lib import leanreach as LR
        rk = info["constants"]["objects"]["rack"]
        H = np.asarray(rk["hinge"]["point"], float)
        od = np.asarray(rk["open_dir"], float)           # world direction of the arm when open (-x here)
        zr = float(H[2])
        yr = float(H[1])
        if g("rhy", 0):   # scapulohumeral rhythm in every plan-time IK (kin.RHYTHM_PARAMS: clav_elev <= 4 + theta_h/12 deg)
            ctx.kin.solve_defaults["rhythm"] = True
        rho, lead = g("rho"), g("lead")

        def arc(qdeg, lead_=0.0):
            q = np.radians(qdeg)
            p = H + rho * (od * np.sin(q) + Z * np.cos(q))
            t = od * np.cos(q) - Z * np.sin(q)           # direction of motion of that point
            return p + t * lead_

        ps = TH.TwoHand("shirt", {"R": {"key": "pq", "u": {"Y": Y, "Z": Z, "YZ": (Y + Z) / np.sqrt(2)}[g("pu", "Y")], "a": od, "w0": g("pw0")}}, tag="ps")
        psi = g("psi")
        th = TH.TwoHand("shirt", {"R": {"key": "cp", "u": (X if g("ux") else Y), "a": -Z, "w0": g("w0")}, "L": {"key": "cl", "u": (-X if g("ux") else Y), "a": -Z, "w0": g("w0")}})

        def both(fn):
            def f(c):
                t = targets(c)
                return {s: [np.asarray(q, float) for q in fn(t[s], 1.0 if s == "R" else -1.0)] for s in ("R", "L")}
            return f

        def adir(sg):
            return yawv(-X * sg, -psi * sg)

        steps = []
        # 1. open the airer
        steps += ps.seg("pre", lambda c: {"R": [arc(-5.0, g("plead", -0.075))]}, g("Tpre"), after=None, hold_s=0.1, open_hand=True, claims_hand=True)
        steps += ps.seg("push", lambda c: {"R": [arc(q, lead) for q in g("qpush")]}, g("Tpush"), after="preR", hold_s=0.2)
        steps += [Step("open_wait", TH.Hold(g("Twait"), "open_wait"), lane="w0", after="pushR")]
        # the L hand rises close to the body to chest height first: coming straight from the side it caught the open arm from
        # below and swung it back up (a5: stance lost)
        if not g("norise", 0):   # norise = the L hand stays at its rest hang during the push (rising, it shrugged the L shoulder for 5.6 s)
          steps += th.seg("rise", lambda c: {"L": [np.array([-0.229, yr - 0.10, 1.15])]}, 1.6, after=None, sides=("L",), open_hand=True,
                        claims_hand=True)
        if g("probe", 0):
            return Plan(*(steps + [Step("probe", Probe(0.2, "probe"), lane="w5", after="open_wait")]))
        # 2. both hands gather a fold at the shoulder corners from above (fingers down, thumb toward the person)
        def planf(side):
            def f(c):
                return CP.plan_pinch(c, side, targets(c)[side], Z, (X if side == "R" else -X) if g("ux") else Y, w0=g("w0"), h=g("ph", 0.012), pre=0.06, via=(0.0, g("vy"), 0.06))
            return f
        pk = dict(F_hold=g("Fh"), F_max=g("Fm"), verbose=g("pv"), **g("pkx", {}))   # pkx extra pinch kw
        for side, key in (("R", "cp"), ("L", "cl")):
            _cp0, _at0 = CK.ClothPick, CK.ArmTrim
            if g("gz", 0):   # floor guard (scoped swap: pick_steps builds its classes from these module names)
                CK.ClothPick, CK.ArmTrim = guard_classes(_cp0, _at0, g("gz"))
            try:
                st_, _ = CK.pick_steps(side, "shirt", planf(side), key=key, lift=[(0.0, 0.0, g("pl", 0.03))], T_reach=g("Tr" + side, g("Tr")), T_lift=g("Tpl" + side, g("Tpl", 0.5)), hold_s=0.1,
                                       pinch_kw=pk, after=g("aft" + side, "open_wait"), depth=g("pdep", 0.03), trim_kw=g("tkw"))
            finally:
                CK.ClothPick, CK.ArmTrim = _cp0, _at0
            steps += st_ + [Step("up" + side, Mark("up" + side), lane="m" + side, after=key + "_lift")]
        steps += [Step("held", TH.WaitAll(("upR", "upL"), "held", timeout_s=40.0), lane="w1", after="open_wait")]
        # 3. lift off the lip, up beyond the rung; upright again
        zt = zr + g("h0")
        # lift HIGH above the gap between rung and washer (the shirt is 0.72 m long and lies on the top: at hand height H
        # only H - 0.98 of it is off the top), then lower in the gap: the sagging loop's weight (> friction of the rest,
        # needs H > ~1.37) draws the rest off the top; raise again until `h0` of the shirt is above the rung
        steps += th.seg("lift", both(lambda p, sg: [p + [0, -0.04, 0.07], [p[0], yr + g("yl"), g("zh")]]), g("Tl"), after="held",
                        hold_s=g("hli", 0.2), trim=bool(g("trim")))
        if g("sp", 0) or g("dy", 0):   # replace the top hold by a real motion (lateral spread = shake-out sp / pull toward the person dy)
            steps += th.seg("spr", both(lambda p, sg: [[p[0] + sg * g("sp", 0.0), p[1] + g("dy", 0.0), p[2] + g("dz", 0.0)]]), g("Tsp", 1.0),
                            after={"R": "liftR", "L": "liftL"}, hold_s=g("hsp", 0.05), trim=bool(g("trim")))
        SAG = bool(g("sag", 1))
        if SAG:
          steps += th.seg("sag", both(lambda p, sg: [[p[0], yr + g("yl"), g("zs")]]), g("Ts"), after={"R": "liftR", "L": "liftL"},
                        hold_s=g("hsag"), trim=bool(g("trim")))
        if SAG:
          steps += th.seg("raise", both(lambda p, sg: [[p[0], yr + g("yl"), zt]]), g("Tra"), after={"R": "sagR", "L": "sagL"},
                        hold_s=g("hl"), trim=bool(g("trim")))
        if g("seq2", 0):   # pull off the top to the near side high, carry over the rung high, lower in the gap, fold back over, release
            zt = g("zh")
            pv = "spr" if (g("sp", 0) or g("dy", 0)) else "lift"
            if g("seq3", 0):   # drag it off the top to the near side (cross + drop), raise it clear of the rung, carry it over
                zt = zr + g("h0")
                steps += th.seg("cr3", both(lambda p, sg: [[p[0], yr + g("yc"), zt]]), g("Tc"), after={"R": "liftR", "L": "liftL"},
                                hold_s=g("hc"), trim=bool(g("trim")))
                steps += th.seg("dr3", both(lambda p, sg: [[p[0], yr + g("yd"), zr + g("zd")]]), g("Td"), after={"R": "cr3R", "L": "cr3L"},
                                hold_s=g("hd"), trim=bool(g("trim")))
            if g("seq3", 0) and g("nl", 0):   # h5: the shirt straddles the rung after the drag-off: lower the hands on the near side, the far part feeds by gravity
                steps += th.seg("nl3", both(lambda p, sg: [[p[0], yr + g("yn", -0.05), zr + g("zn", 0.32)]]), g("Tn", 2.0), after={"R": "dr3R", "L": "dr3L"},
                                hold_s=g("hn", 1.0), trim=bool(g("trim")))
                pv = "nl3"
            if g("seq3", 0) and not g("nl", 0):
                steps += th.seg("ri3", both(lambda p, sg: [[p[0], yr + g("yq", -0.06), zr + g("zq", 0.85)]]), g("Tq", 1.5), after={"R": "dr3R", "L": "dr3L"},
                                hold_s=g("hq", 0.6), trim=bool(g("trim")))
                steps += th.seg("ov3", both(lambda p, sg: [[p[0], yr + g("yg", 0.06), zr + g("zq", 0.85)]]), g("Tg", 1.2), after={"R": "ri3R", "L": "ri3L"},
                                hold_s=g("hg", 0.3), trim=bool(g("trim")))
                pv = "ov3"
            if g("pull", 1) and not g("seq3", 0):
                steps += th.seg("pull", both(lambda p, sg: [[p[0], yr + g("yp", -0.07), zt]]), g("Tp", 1.4), after={"R": "liftR", "L": "liftL"},
                                hold_s=g("hp", 0.8), trim=bool(g("trim")))
                steps += th.seg("over2", both(lambda p, sg: [[p[0], yr + g("yg", 0.04), zt]]), g("Tg", 1.2), after={"R": "pullR", "L": "pullL"},
                                hold_s=g("hg", 0.3), trim=bool(g("trim")))
                pv = "over2"
            if not g("nl", 0):
              steps += th.seg("low", both(lambda p, sg: [[p[0], yr + g("yg", 0.04), zr + g("zl", 0.36)]]), g("Tlo", 1.4), after={"R": pv + "R", "L": pv + "L"},
                            hold_s=g("hlo", 0.5), trim=bool(g("trim")))
            if not g("nl", 0):
              steps += th.seg("fold", both(lambda p, sg: [[p[0] + 0.5 * sg * g("fx", 0.0), yr + 0.5 * (g("yg", 0.04) + g("yf", -0.09)), zr + g("zl", 0.36) + 0.03],
                                                         [p[0] + sg * g("fx", 0.0), yr + g("yf", -0.09), zr + g("zf", 0.18)]]), g("Tf", 1.4), after={"R": "lowR", "L": "lowL"},
                            hold_s=g("hf", 0.3), trim=bool(g("trim")))
            last, ylast = "fold", g("yf", -0.09)
            zd_out = g("zf", 0.18)
            if g("nl", 0):
                last, ylast, zd_out = "nl3", g("yn", -0.05), g("zn", 0.32)
        # 4. cross to the near side, lower quickly, release
        if g("seq2", 0):
            pass
        else:
          steps += th.seg("cross", both(lambda p, sg: [[p[0], yr + g("yc"), zt]]), g("Tc"), after=({"R": "raiseR", "L": "raiseL"} if SAG else {"R": "liftR", "L": "liftL"}),
                        hold_s=g("hc"), trim=bool(g("trim")))
          steps += th.seg("drop", both(lambda p, sg: [[p[0], yr + g("yd"), zr + g("zd")]]), g("Td"), after={"R": "crossR", "L": "crossL"},
                        hold_s=g("hd"), trim=bool(g("trim")))
          last, ylast = "drop", g("yd")
          zd_out = g("zd")
        if g("yo", None) is not None and not g("seq2", 0):      # the shirt now hangs from the hands on the NEAR side: carry its upper part back over the rung
            steps += th.seg("over", both(lambda p, sg: [[p[0], yr + g("yo"), zr + g("zd")]]), g("To2", 1.0), after={"R": "dropR", "L": "dropL"},
                            hold_s=g("ho", 1.0), trim=bool(g("trim")))
            last, ylast = "over", g("yo")
        steps += [Step("relR", CK.Release("cp"), lane="w2", after=last + "R"), Step("relL", CK.Release("cl"), lane="w3", after=last + "L"),
                  Step("hrel", TH.Hold(g("hr"), "hrel"), lane="w4", after="relL")]
        oaf = {"R": "hrel", "L": "hrel"}
        if g("poke", 0):       # c2: the hem row stays hooked on the top's front edge: sweep it off with the open fingertips
            ye = float(info["constants"]["table"].get("front_y", 0.07))
            zt_ = float(info["constants"]["table"]["z_top"])
            steps += th.seg("poke", both(lambda p, sg: [[p[0] - sg * 0.05, ye + 0.05, zt_ + 0.06], [p[0] - sg * 0.05, ye + 0.05, zt_ + g("pz", 0.012)],
                                                        [p[0] - sg * 0.05, ye - 0.03, zt_ + g("pz", 0.012)], [p[0] - sg * 0.05, ye - 0.06, zt_ + 0.10]]),
                            g("Tpk", 3.0), after=oaf, hold_s=0.2)
            oaf = {"R": "pokeR", "L": "pokeL"}
        steps += th.seg("out", both(lambda p, sg: [[p[0] + sg * g("ox", 0.05), yr + ylast + g("oy", -0.03), zr + zd_out + g("oz", 0.10)]]), g("To"),
                        after=oaf)
        steps += [Step("homeR", AC.home("R"), lane="R", after="outR"), Step("homeL", AC.home("L", trunk=True), lane="L", after="outL")]
        steps += [Step("settle", TH.Hold(g("hs"), "settle"), lane="w9", after="homeL")]
        if g("fl", 0):                   # stage blending (_lib/blend.py): lift..fold as ONE flowing motion, timeline kept
            from _lib import blend as BL
            names = {s_.name for s_ in steps}
            for sd in "RL":
                ch = [n + sd for n in g("flc", ["lift", "spr", "low", "fold"]) if n + sd in names]
                BL.flow(steps, ch, v=g("flv", 0.04), hold_creep=g("flh", 0.15), stop_last=bool(g("fls", 1)), corner_m=g("flk", 0.006))
                ch2 = [n + sd for n in g("flc2", []) if n + sd in names]
                if ch2:
                    BL.flow(steps, ch2, v=g("flv", 0.04), hold_creep=g("flh", 0.15), stop_last=bool(g("fls2", 0)), corner_m=g("flk", 0.006))
                for nm, cs in (g("flt", None) or {}).items():
                    BL.creep_in(steps, nm + sd, cs, g("flvc", 0.03))
                    {s_.name: s_ for s_ in steps}[nm + sd].skill.hold_s = (g("flth", 0.0).get(nm, 0.0) if isinstance(g("flth", 0.0), dict) else g("flth", 0.0))
                for nm, (ld, lv) in (g("fll", None) or {}).items():   # {"lift": [0.15, 0.07]}: brisk start from rest (inside the stage's T)
                    sk = {s_.name: s_ for s_ in steps}[nm + sd].skill
                    sk.lead, sk.T = (float(ld), float(lv)), sk.T - float(ld)
        if g("flr", None):               # {"cl_reach": [s, v]}: a pick reach (FH.JointPath) starts briskly (lead inside its T)
            from _lib import blend as BL
            F_ = BL.flow_class()
            by_ = {s_.name: s_ for s_ in steps}
            for nm, (ld, lv) in g("flr").items():
                st_ = by_[nm]
                f_ = st_.skill if isinstance(st_.skill, F_) else F_.of(st_.skill)
                f_.lead, f_.T = (float(ld), float(lv)), f_.T - float(ld)
                st_.skill = f_
        return Plan(*steps)
