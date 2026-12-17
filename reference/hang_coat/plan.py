"""hang_coat v3 (ledge-partition start) reference plan (2026-12-12). First body reference.

Chain (skill: _lib/twohandlift.py): both hands reach the hanging loop under the ledge and
pinch its tape 3 vertices either side of the apex (fingertips toward each other, thumb in front); back out 6.5 cm; arc
round the ledge's top at 11 cm (over_support: never moving away from the near top edge on the near side), the collar
flap page-turns over the top row and the coat comes off the partition; rise with the tape in FRONT of the hook's tip
and the collar edge (which rides on the index fingers) BEHIND it; advance over the shank; release both pinches; slide
out; home; stand still 4 s while the coat stops swinging. Every segment is solved at its start on the measured body
for both arms (trunk fixed) with the droop trim and the standbal check. Knobs: env TS_TUNE (json); defaults = the bake.
First path (TS_TUNE {"mode": "k14d"}): the tape went over the hook's tip at the release, not as a placed lowering.
2026-12-12: DEFAULT "place" path after the crossing: forward in front of the tip, pitch the pinches 55 deg (fingertips
down: the collar drops off the index backs), rise with the tape 3.5 cm in front of the tip to tip top + 4 cm, advance to tip
y + 4.5 cm, LOWER until the tape rests on the shank behind the tip with both pinches closed (the hook takes the coat), hold,
release, 0.5 s, out toward the person first, home."""
import json
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import clothpinch as CP  # noqa: E402
from _lib import twohandlift as TH  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402

# 2026-12-12: yw 5 / yw2 10 (pinch frames yawed about z, mirror) = the bake (94.00, official start only;
# {"yw": 0, "yw2": 0} = the earlier 89.18 plan, which also hangs s2 / s3 under rubric v4). {"rhy": 1} = IK scapulohumeral rhythm (no
# clavicle shrug): breaks the hang (stance lost at the lowering). 2026-12-12: defaults = the placed hang. {"mode": "k14d"} = the first path (87.46).
DEF = {"mode": "place", "To": 3.0, "hr": 0.5, "ya": 0.045, "ob": 0.04, "ou": 0.01, "ob2": 0.12, "zl": -0.035, "pitch": 55, "dx": 0.01,
       "zh": 0.04, "cen": 0.0, "sd": 0.0, "yw": 5.0, "yw2": 10.0}   # pinch frames yawed 5 / 10 deg about z
DEF.update({"rhy": 1, "rhc": 10, "top": 1.3, "sz": 1.4, "Fh": 18, "Fm": 40, "Fc": 45, "Tu": 2.4, "pitch": 55, "zh": 0.04, "far": -0.02, "fy2": 0.035, "ya": 0.035, "ob": 0.06, "ou": 0.0})   # task v5: rhythm IK (no shrug), carry short of the far face, firmer pinch, rise closer to the tip
DEF.update({"noa": 1, "av": [0.4, 0.4, 0.8], "uv": [1, 0.4, 0], "avl": [0.4, 0.75, 0.5], "avo": [0.2, 0.0, 1.0], "no3": 1, "ny4": 0.06, "nz4": 1.50, "tq": [{"shoulder_flex": 20, "shoulder_abd": 20, "shoulder_rot": 30, "elbow_flex": 120, "forearm_pron": -20, "wrist_flex": 0, "wrist_dev": 0}], "Ttq": 1.6, "ox1": 0.02, "ob": 0.04, "ou": -0.03, "ox3": 0.03, "ob2": 0.08, "oz2": -0.06, "To": 1.6, "kot": 1, "hr": 0.2, "To": 1.2, "oz2": -0.03, "Tob": 0.8, "To": 1.0, "ou": -0.02, "ob": 0.04, "ox1": 0.03, "oz2": -0.02})   # 2026-12-12: elbows-down hook stage (fingers up/forward pinch frames av/avl/avo, other-arm keep-out off, partition keep-out on), release along -finger dir, low back-off, rise over the ledge, joint tuck, home
DEF.update({"fl": 1, "flc": ["back", "near", "cross", "fwd", "shed", "rise", "adv", "low"], "hc": 1.0, "yav": 15, "yavl": 15, "flh": 5, "Tl": 1.8, "hl": 0.2, "flc2": ["tuck"], "flt": {"low": 0.3}, "flvc": 0.04, "flth": 0.2})   # 2026-12-14: stage blending (_lib/blend.py): lift + hook stage as ONE flowing chain, lowering creeps in, tuck flows into home; yav / yavl 15 = wrist relief. {"fl": 0, "flh": 0.15, "Tl": 1.2, "hl": 0.4, "hc": 0.5, "yav": 0, "yavl": 0} = the previous plan
TUNE = {**DEF, **json.loads(os.environ.get("TS_TUNE", "{}") or "{}")}
X, Y, Z = np.eye(3)
ST = {}


def yaw(v, sg, key="yw"):
    """Rotate a pinch frame vector about world z by sg * TUNE[key] deg (R +, L -): mirror-symmetric."""
    th = np.radians(sg * float(TUNE.get(key, 0.0)))
    c, s_ = np.cos(th), np.sin(th)
    v = np.asarray(v, float)
    return np.array([c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2]])


def g(k, d):
    return TUNE.get(k, d)


def targets(ctx):
    """Both hands on the loop's tape, k vertices either side of its apex (R: the +x side, L: the -x side)."""
    if "tg" not in ST:
        V = CP.cloth_verts(ctx, "coat")
        reg = ctx.info["constants"]["objects"]["coat"]["regions"]
        li, lo = np.array(reg["loop"], int), np.array(reg["loop_outer"], int)
        P = 0.5 * (V[li] + V[lo])
        m, k = len(li) // 2, int(g("k", 3))
        a, b = P[m - k], P[m + k]
        if a[0] < b[0]:
            a, b = b, a
        off = np.array([0.0, g("gy", -0.004), g("gz", 0.0)])
        ST["tg"] = {"R": a + off + [g("gx", 0.0), 0, 0], "L": b + off - [g("gx", 0.0), 0, 0]}
        print("S targets apex", P[m].round(3).tolist(), "R", a.round(3).tolist(), "L", b.round(3).tolist(), flush=True)
    return ST["tg"]


class AnkLean(TH.Skill):
    """As take_out_sweater's AnkLean: shift the balance reference fore-aft by dx m over T s (whole-body ankle lean: the
    stance controller reads the mean ankle_plantar command as a lean). dx None: back to the initial targets."""
    name = "ank_lean"
    claims = ()

    def __init__(self, dx, T=1.0, h0=0.95):
        self.dx, self.T, self.h0 = dx, float(T), float(h0)

    def start(self, ctx):
        names = list(ctx.info["actuator_names"])
        self.t0 = float(ctx.t)
        self.ns = [n for n in ("R_ankle_plantar", "L_ankle_plantar") if n in ctx.cmd.index]
        self.a = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.ns}
        it = {n: float(ctx.info["init_targets"][names.index(n)]) for n in self.ns}
        self.b = {n: it[n] - (float(self.dx) / self.h0 if self.dx is not None else 0.0) for n in self.ns}

    def step(self, ctx):
        x = min(1.0, (ctx.t - self.t0) / max(self.T, 1e-3))
        u = x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)
        for n in self.ns:
            ctx.cmd.set(n, self.a[n] + u * (self.b[n] - self.a[n]))
        return TH.Status.DONE if x >= 1.0 else TH.Status.RUNNING


class LTH(TH.TwoHand):
    """TwoHand whose segments named in `lean_segs` solve the arms on a trunk leaned forward by TUNE lean (deg flex,
    leanreach.posture split) and command that trunk with the R arm's knots (co-solved: the hands keep their world path)."""
    lean_segs = ()
    _lean_q = None
    _cur = None

    def knots(self, ctx, name, pts, open_hand=False, trim=False):
        self._cur = name
        return super().knots(ctx, name, pts, open_hand, trim)

    def _solve(self, ctx, side, pts, hand_q, w_rot=0.5, trim=None):
        if self._cur not in self.lean_segs:
            return super()._solve(ctx, side, pts, hand_q, w_rot, trim)
        from _lib import leanreach as LR
        if self._lean_q is None:
            self._lean_q = LR.posture(ctx, flex=float(g("lean", 0)))
        k = ctx.kin
        out, seed = [], None
        if trim is not None:
            pts = [np.asarray(p, float) + trim for p in pts]
        for p in pts:
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets, skip=TH.BODY_SKIP)
            k.set_commanded(self._lean_q)
            if seed:
                k.set_commanded({n: v for n, v in seed.items() if n.startswith(side + "_")})
            so = k.solve(side, self.pose(ctx, side, p), trunk=False, keep_out=TH.FH.keep_outs(ctx, side, table=False), hand_q=hand_q,
                         iters=200, restarts=(True if seed is None else None), err="final", w_rot=w_rot)
            seed = TH.FH.arm_q(so, side, hand_q)
            q = dict(seed, **self._lean_q) if side == "R" else dict(seed)
            out.append((q, float(so.pos_err_true_m) * 1e3))
        return out


class Policy(PlanPolicy):
    def build(self, info, ctx):
        from _lib import clothpick as CK
        from _lib import armclear as AC
        if g("rhy", 0):                  # scapulohumeral rhythm in every IK solve (no clavicle shrug; kin.RHYTHM_PARAMS)
            ctx.kin.solve_defaults["rhythm"] = {"k": 10.0 / 120.0, "c_deg": g("rhc", 4.0), "w": 1.0}
        th = LTH("coat", {"R": {"key": "cp", "u": yaw(Y, 1.0), "a": yaw(-X, 1.0)}, "L": {"key": "cl", "u": yaw(Y, -1.0), "a": yaw(X, -1.0)}},
                        mass=g("mass", None))
        if g("lean", 0) and g("la", "cross") == "fwd":
            th.lean_segs = tuple(g("lsegs", ["fwd"]))
        top, flap = g("top", 1.35), g("flap", 0.20)
        dsy = (float(info["constants"]["objects"]["table"]["origin"][1]) - 0.15) * g("sd", 1.0)   # support y from the scene
        E0, E1 = g("e0", 0.11) + dsy, g("e1", 0.19) + dsy
        hk = [h for h in info["constants"]["objects"]["coat_hooks"]["hooks"] if h["name"] == g("hook", "hook_m")][0]
        hy = 0.5 * (hk["base"][1] + hk["tip"][1]) + g("hy", -0.018)
        hz = hk["tip"][2]

        def both(fn):
            def f(c):
                t = targets(c)
                return {s: [np.asarray(q, float) for q in fn(t[s], 1.0 if s == "R" else -1.0)] for s in ("R", "L")}
            return f

        def os_(i):
            def f(c):
                t = targets(c)
                return TH.over_support(top, E0, E1, ("R", t["R"]), ("L", t["L"]), r=g("r", 0.11), far=g("far", 0.022))[i]
            return f
        pk = dict(F_hold=g("Fh", 12.0), F_max=g("Fm", 30.0), F_ceil=g("Fc", 34.0), verbose=g("pv", 0.0))
        zt = hz + g("zt", 0.055)
        steps = []
        if g("lean", 0) and g("la", "cross") == "start":   # lean the trunk forward first; every segment solves on it
            from _lib import finehand as FH
            from _lib import leanreach as LR
            steps += [Step("lean", FH.JointPath("R", lambda c: [LR.posture(c, flex=float(g("lean", 0)))], g("Tlean", 0.8), name="lean",
                                                claims=("trunk",), hold_s=0.05), lane="w6", after=None)]
        if g("al", 0):                   # stand with the balance reference al m forward (ankle lean) before the reach; back with home
            steps += [Step("lean", AnkLean(float(g("al", 0)), T=g("Tal", 1.0)), lane="ankle", after=None)]
        steps += th.seg("reach", both(lambda p, sg: [p + [sg * g("prx", 0.04), 0, -0.01], p]), g("Tr", 2.4), after=("lean" if steps else None), hold_s=0.1,
                       open_hand=True, claims_hand=True)
        steps += [Step("pinchR", th.pinch("R", **pk), lane="R_hand", after="reachR", overlap_s=g("pov", 0.0)),
                  Step("pinchL", th.pinch("L", **pk), lane="L_hand", after="reachL", overlap_s=g("pov", 0.0)),
                  Step("held", TH.WaitAll(("cp_held", "cl_held"), "held"), lane="w1", after="reachR")]
        if g("bl1", 0):                  # BLENDED lift: back -> near -> cross as ONE flowing path (no stop at the knots)
            steps += multi_seg("cross", [(th, "back", both(lambda p, sg: [[p[0], E0 - g("bk", 0.065), p[2] + 0.01]])), (th, "near", os_(0)),
                                         (th, "cross", os_(1))], g("Tlift", 4.6), after="held", hold_s=g("hc", 0.5), trim=bool(g("trim", 1)))
        elif g("blg", "") == "bn":       # back + near merged, cross separate
            steps += multi_seg("near", [(th, "back", both(lambda p, sg: [[p[0], E0 - g("bk", 0.065), p[2] + 0.01]])), (th, "near", os_(0))],
                               g("Tbn", 3.0), after="held", hold_s=0.05, trim=bool(g("trim", 1)))
            steps += th.seg("cross", os_(1), g("Tc", 1.8), after={"R": "nearR", "L": "nearL"}, hold_s=g("hc", 0.5), trim=bool(g("trim", 1)))
        elif g("blg", "") == "nc":       # back separate, near + cross merged
            steps += th.seg("back", both(lambda p, sg: [[p[0], E0 - g("bk", 0.065), p[2] + 0.01]]), g("Tb", 0.9), after="held")
            steps += multi_seg("cross", [(th, "near", os_(0)), (th, "cross", os_(1))], g("Tnc", 3.9), after={"R": "backR", "L": "backL"},
                               hold_s=g("hc", 0.5), trim=bool(g("trim", 1)))
        else:
            steps += th.seg("back", both(lambda p, sg: [[p[0], E0 - g("bk", 0.065), p[2] + 0.01]]), g("Tb", 0.9), after="held")
            steps += th.seg("near", os_(0), g("Tn", 2.2), after={"R": "backR", "L": "backL"}, trim=bool(g("trim", 1)))
            steps += th.seg("cross", os_(1), g("Tc", 1.8), after={"R": "nearR", "L": "nearL"}, hold_s=g("hc", 0.5), trim=bool(g("trim", 1)))
            if g("lov", 0):              # back / near end DONE at path tau >= lov (the next segment starts in their slow tail)
                for s_ in steps:
                    if s_.name in ("backR", "backL", "nearR", "nearL"):
                        s_.skill.until = (lambda jp_: (lambda c: jp_.tau >= float(g("lov", 0))))(s_.skill)
        fy = E1 + g("far", 0.022)
        t2 = None
        if g("mode", "k14d") == "place":
            st_, t2 = place(th, both, info, hk, g, after={"R": "crossR", "L": "crossL"})
            steps += st_
            hy, hz = hk["tip"][1] + g("ya", 0.025), hk["tip"][2]
        else:
          steps += th.seg("thr", both(lambda p, sg: [[p[0], fy, zt], [p[0], hy, zt], [p[0], hy, hz + g("zd", 0.017)]] + ([[p[0], hy, hz + g("zd2", 0.0)]] if g("zd2", None) is not None else [])), g("Tt", 3.0),
                        after={"R": "crossR", "L": "crossL"}, hold_s=g("ht", 0.4), trim=bool(g("trim", 1)))
        lr = "lowR" if g("mode", "k14d") == "place" else "thrR"
        steps += [Step("relR", CK.Release("cp"), lane="w2", after=lr), Step("relL", CK.Release("cl"), lane="w3", after=lr[:-1] + "L")]
        if g("hr", 0.0) > 0:
            steps += [Step("hrel", TH.Hold(g("hr", 0.0), "hrel"), lane="w4", after="relL")]
        tho = t2 if (g("mode", "k14d") == "place" and g("out2", 1)) else th
        if g("mode", "k14d") == "place" and g("out3", 1):
            yl, zl, dx = hk["tip"][1] + g("ya", 0.025), hk["tip"][2] + g("zl", 0.012), g("dx", 0.0)
            outf = place_both(hk, g)(lambda p, sg: [[p[0] + sg * (dx + g("ox1", 0.0)), yl + (ST.get("cady", 0.0) if g("caout", 0) else 0.0) - g("ob", 0.0), zl + g("ou", 0.03)], [p[0] + sg * (dx + g("ox3", 0.04)), yl + (ST.get("cady", 0.0) if g("caout", 0) else 0.0) - g("ob2", 0.10), zl + g("oz2", g("ou", 0.03) - 0.01)],
                                       [p[0] + sg * 0.10, g("ny", 0.05), hk["tip"][2] + g("oz3", -0.02)]][:(2 if g("no3", 0) else 3)])
        else:
            outf = place_both(hk, g)(lambda p, sg: [[p[0] + sg * g("ox", 0.06), hy, hz + 0.03], [p[0] + sg * 0.10, g("ny", 0.05), hz - 0.02]])
        oaf = {"R": "hrel", "L": "hrel"} if g("hr", 0.0) > 0 else {"R": "relR", "L": "relL"}
        ok_ = "out"
        if getattr(tho, "_t3", None) is not None:   # retreat in two frames: free + back off (t3), then fingers up in front of the ledge (t4)
            steps += tho._t3.seg("out", outf, g("To", 2.0), after=oaf)
            outb = place_both(hk, g)(lambda p, sg: [[p[0] + sg * g("ox4", 0.10), g("ny4", 0.06), g("nz4", 1.47)]]
                                     + ([[p[0] + sg * g("ox5", 0.15), g("k5", None)[0], g("k5", None)[1]]] if g("k5", None) is not None else []))
            steps += tho.seg("outb", outb, g("Tob", 1.0), after={"R": "outR", "L": "outL"})
            ok_ = "outb"
            if g("tq", None) is not None:      # joint-space tuck (hands at the chest, upper arms down) before home
                from _lib import finehand as FH
                for sd in "RL":
                    steps += [Step("tuck" + sd, FH.JointPath(sd, (lambda sd_: (lambda c: [{f"{sd_}_{k}": np.radians(v) for k, v in kn.items()} for kn in g("tq", None)]))(sd),
                                                               g("Ttq", 1.4), name="tuck" + sd, hold_s=0.05), lane=sd, after="outb" + sd)]
                ok_ = "tuck"
        else:
            steps += tho.seg("out", outf, g("To", 2.0), after=oaf)
        if g("home", 1):
            steps += [Step("homeR", AC.home("R"), lane="R", after=ok_ + "R"), Step("homeL", AC.home("L", trunk=True), lane="L", after=ok_ + "L")]
        if g("al", 0):
            steps += [Step("unlean", AnkLean(None, T=g("Tal0", 1.6)), lane="ankle", after=ok_ + "R")]
        steps += [Step("settle", TH.Hold(g("hs", 4.0), "settle"), lane="w9", after=("homeL" if g("home", 1) else ok_ + "L"))]
        if g("fl", 0):                   # stage blending (_lib/blend.py): the lift + hook chain as ONE flowing motion, timeline kept
            from _lib import blend as BL
            names = {s_.name for s_ in steps}
            for sd in "RL":
                ch = [n + sd for n in g("flc", ["back", "near", "cross", "hk"]) if n + sd in names]
                BL.flow(steps, ch, v=g("flv", 0.04), hold_creep=g("flh", 0.15), stop_last=bool(g("fls", 1)), corner_m=g("flk", 0.006))
                ch2 = [n + sd for n in g("flc2", []) if n + sd in names]      # second chain (the retreat): ends moving into home unless fls2
                if ch2:
                    BL.flow(steps, ch2, v=g("flv", 0.04), hold_creep=g("flh", 0.15), stop_last=bool(g("fls2", 0)), corner_m=g("flk", 0.006))
                for nm, cs in (g("flt", None) or {}).items():      # {"reach": 0.45}: stages that creep in (an event follows)
                    BL.creep_in(steps, nm + sd, cs, g("flvc", 0.03))
                    {s_.name: s_ for s_ in steps}[nm + sd].skill.hold_s = (g("flth", 0.0).get(nm, 0.0) if isinstance(g("flth", 0.0), dict) else g("flth", 0.0))
                for nm, (ld, lv) in (g("fll", None) or {}).items():   # {"back": [0.15, 0.07]}: brisk start from rest (inside the stage's T)
                    sk = {s_.name: s_ for s_ in steps}[nm + sd].skill
                    sk.lead, sk.T = (float(ld), float(lv)), sk.T - float(ld)
        return Plan(*steps)


class NOA(TH.TwoHand):
    """TwoHand whose IK ignores the other arm's keep-out (the other arm is still at its old pose when one side is solved)."""
    def _solve(self, ctx, side, pts, hand_q, w_rot=0.5, trim=None):
        from _lib import finehand as FH
        k = ctx.kin
        out, seed = [], (getattr(self, "_seed0", None) or {}).get(side)     # multi_seg seeds a later piece from the previous knot
        rs0 = seed is None or bool(g("bsr", 0))
        if trim is not None:
            pts = [np.asarray(p, float) + trim for p in pts]
        for i_, p in enumerate(pts):
            k.sync(ctx.obs["mj_qpos"])
            k.set_commanded(ctx.cmd.targets, skip=TH.BODY_SKIP)
            if seed:
                k.set_commanded({n: v for n, v in seed.items() if n.startswith(side + "_")})
            so = k.solve(side, self.pose(ctx, side, p), trunk=False, keep_out=FH.keep_outs(ctx, side, table=bool(g("kot", 0)), other_arm=False),
                         hand_q=hand_q, iters=200, restarts=(True if (i_ == 0 and rs0) else None), err="final", w_rot=float(g("wr", w_rot)), joint_cost=g("jc", None))
            seed = FH.arm_q(so, side, hand_q)
            out.append((seed, float(so.pos_err_true_m) * 1e3))
        return out


def place(th, both, info, hk, g, after):
    """Placed hang: shed the collar off the fingers (re-orient the pinch: roll / pitch), rise with the tape in front
    of the hook tip and the collar below it, advance (the tip holds the collar in front, the tape goes over), lower the
    tape onto the shank. Targets from the scene's hook (tip y, tip top, shank z)."""
    def ori(rl, pt, ak="av", uk="uv"):
        u = np.array([0.0, np.cos(np.radians(rl)), -np.sin(np.radians(rl))])          # roll about x: thumb goes up
        out = {}
        for s, sg in (("R", 1.0), ("L", -1.0)):
            a = np.array([-sg * np.cos(np.radians(pt)), 0.0, -np.sin(np.radians(pt))])   # pitch: fingertips down
            a = a - u * (a @ u)
            if g(ak, None) is not None:      # explicit pinch frame (R; L mirrored in x): a = finger dir, u = thumb->finger
                av, uv = np.asarray(g(ak, None), float), np.asarray(g(uk, g("uv", [1.0, 0.0, 0.0])), float)
                a = np.array([-sg * av[0], av[1], av[2]]); a = a / np.linalg.norm(a)
                uu = np.array([sg * uv[0], uv[1], uv[2]]); uu = uu - a * (a @ uu)
                yk = {"av": "yav", "avl": "yavl", "avo": "yavo"}.get(ak)       # yaw the explicit frame about z (R +, L mirrored)
                if yk and g(yk, 0):
                    a, uu = yaw(a, sg, yk), yaw(uu, sg, yk)
                out[s] = {"key": th.holds[s]["key"], "u": uu / np.linalg.norm(uu), "a": a}
                continue
            out[s] = {"key": th.holds[s]["key"], "u": yaw(u, sg, "yw2"), "a": yaw(a / np.linalg.norm(a), sg, "yw2")}
        return out
    hx = hk["tip"][0] + g("hxo", 0.0)

    def both(fn):                       # hook stages centred on the hook's x (the loop's rest x differs per start)
        def f(c):
            t = targets(c)
            sh = (hx - 0.5 * (t["R"][0] + t["L"][0])) * g("cen", 1.0)
            return {s: [np.asarray(q, float) for q in fn(np.asarray(t[s], float) + [sh, 0, 0], 1.0 if s == "R" else -1.0)] for s in ("R", "L")}
        return f
    t2 = (NOA if g("noa", 0) else TH.TwoHand)("coat", ori(g("roll", 0.0), g("pitch", 45.0)), tag="th2", mass=g("mass", None))
    t2._sh = th._sh
    t3 = t2
    if g("avl", None) is not None:       # own pinch frame for the lowering + release (knobs avl / uvl)
        t3 = (NOA if g("noa", 0) else TH.TwoHand)("coat", ori(0.0, 0.0, "avl", "uvl"), tag="th3", mass=g("mass", None))
        t3._sh = th._sh
    t4 = t3
    if g("avo", None) is not None:       # own pinch frame for the release retreat (knobs avo / uvo)
        t4 = (NOA if g("noa", 0) else TH.TwoHand)("coat", ori(0.0, 0.0, "avo", "uvo"), tag="th4", mass=g("mass", None))
        t4._sh = th._sh
        t4._t3 = t3
    ty, ttop, sz = hk["tip"][1], hk.get("tip_top", hk["tip"][2] + 0.03), hk["tip"][2]
    fy = ty - g("fy2", 0.035)
    zh = ttop + g("zh", 0.02)
    tr = bool(g("trim", 1))
    st = []
    def lean_step(aft):                  # trunk-forward lean (deg, total flex over the spine), knob la = where
        from _lib import finehand as FH
        from _lib import leanreach as LR
        lj = FH.JointPath("R", lambda c: [LR.posture(c, flex=float(g("lean", 0)))], g("Tlean", 0.8), name="lean", claims=("trunk",),
                          hold_s=0.05)
        return [Step("lean", lj, lane="w6", after=aft)]
    if g("lean", 0) and g("la", "cross") == "cross":
        st += lean_step(after["R"] if isinstance(after, dict) else after)
        after = {"R": "lean", "L": "lean"}
    if g("bh", 0):                       # BLENDED hook stage: fwd -> (shed folded in) -> rise -> adv as ONE flowing path
        P_f = both(lambda p, sg: [[p[0], g("sy", 0.195), g("sz", 1.46)]])
        P_r = both(lambda p, sg: ([[p[0] + sg * g("dx", 0.0), g("sy", 0.195) + g("bry", 0.0), g("sz", 1.46) + g("brz", 0.02)]] if g("bsh", 1) else [])
                   + [[p[0] + sg * g("dx", 0.0), fy, zh - 0.04], [p[0] + sg * g("dx", 0.0), fy, zh]])
        P_a = both(lambda p, sg: [[p[0] + sg * g("dx", 0.0), ty + g("ya", 0.025), zh]])
        pcs = ([(th, "fwd", P_f)] if g("bfw", 1) else []) + [(t2, "rise", P_r), (t2, "adv", P_a)]
        if g("bl", 0):                   # the lowering folded into the same path (no stall at the advance's end)
            pcs += [(t3, "low", both(lambda p, sg: [[p[0] + sg * g("dx", 0.0) * g("dxl", 1.0), ty + g("ya", 0.025) + g("bly", 0.0), sz + g("zl", 0.012)]]))]
            st += multi_seg("low", pcs, g("Thk", 4.4), after=after, hold_s=g("hl", 0.4), trim=tr)
            return st, t4
        st += multi_seg("hk", pcs, g("Thk", 4.4), after=after, hold_s=g("bhh", 0.05), trim=tr, until=g("bov", None))
        aft = {"R": "hkR", "L": "hkL"}
        for i in range(int(g("ca", 0))):     # CLOSED-LOOP advance (measured tape vs the hook tip), 0 = off (old plan)
            st += ca_seg(t2, i, both, ty, zh, hx, aft, tr, ttop)
            aft = {"R": f"ca{i}R", "L": f"ca{i}L"}
        st += t3.seg("low", both(lambda p, sg: [[p[0] + sg * g("dx", 0.0) * g("dxl", 1.0), ty + g("ya", 0.025) + ST.get("cady", 0.0) + g("caly", 0.0),
                                                 sz + g("zl", 0.012)]]), g("Tl", 1.2), after=aft, hold_s=g("hl", 0.4), trim=tr)
        return st, t4
    if g("pre", 1):
        st += th.seg("fwd", both(lambda p, sg: [[p[0], g("sy", 0.195), g("sz", 1.46)]]), g("Tf", 0.8), after=after, hold_s=0.1, trim=tr)
        after = {"R": "fwdR", "L": "fwdL"}
    st += t2.seg("shed", both(lambda p, sg: [[p[0], g("sy", 0.195), g("sz", 1.46) + g("sdz", 0.0)]]), g("Ts", 1.0), after=after, hold_s=g("hs0", 0.3), trim=tr)
    ra = {"R": "shedR", "L": "shedL"}
    if g("lean", 0) and g("la", "cross") == "shed":
        st += lean_step("shedR")
        ra = {"R": "lean", "L": "lean"}
    st += t2.seg("rise", both(lambda p, sg: [[p[0] + sg * g("dx", 0.0), fy, zh - 0.04], [p[0] + sg * g("dx", 0.0), fy, zh]]), g("Tu", 1.6), after=ra, hold_s=0.2, trim=tr)
    st += t2.seg("adv", both(lambda p, sg: [[p[0] + sg * g("dx", 0.0), ty + g("ya", 0.025), zh]]), g("Ta", 1.2), after={"R": "riseR", "L": "riseL"}, hold_s=0.2, trim=tr)
    st += t3.seg("low", both(lambda p, sg: [[p[0] + sg * g("dx", 0.0) * g("dxl", 1.0), ty + g("ya", 0.025), sz + g("zl", 0.012)]]), g("Tl", 1.2), after={"R": "advR", "L": "advL"},
                 hold_s=g("hl", 0.4), trim=tr)
    return st, t4


def tape_y(ctx, hx):
    """The loop tape (mid-line of loop / loop_outer) within 3 cm of the hook's x: (y min, z min) in world."""
    V = CP.cloth_verts(ctx, "coat")
    reg = ctx.info["constants"]["objects"]["coat"]["regions"]
    L = 0.5 * (V[np.array(reg["loop"], int)] + V[np.array(reg["loop_outer"], int)])
    nx = L[np.abs(L[:, 0] - hx) < 0.03]
    if not len(nx):
        nx = L[[len(L) // 2]]
    return float(nx[:, 1].min()), float(nx[:, 2].min())


def ca_seg(t2, i, both, ty, zh, hx, aft, tr, ttop=None):
    """One closed-loop advance step. Measure the loop tape (cmode "min": the tape's least y within 3 cm of the hook's x;
    "apex": the pinched apex); if its y is short of tip y + cam, move both pinch targets forward by the shortfall (capped per step
    cas, in total cacap); with caz_t set, also move them DOWN so the apex goes to tip top + caz_t (an arc over the tip: the tape
    drapes over it instead of dragging the pinned collar into it); caF: end the step early once coat|hooks force > caF N."""
    key = f"ca{i}_dy"

    def pts(c):
        if key not in ST:
            y, z = tape_y(c, hx)
            if g("cmode", "min") == "apex":
                V = CP.cloth_verts(c, "coat")
                reg = c.info["constants"]["objects"]["coat"]["regions"]
                L = 0.5 * (V[np.array(reg["loop"], int)] + V[np.array(reg["loop_outer"], int)])
                y, z = (float(v) for v in L[len(L) // 2][1:])
            need = ty + g("cam", 0.015) - y
            dy = float(min(np.clip(need, 0.0, g("cas", 0.03)), max(0.0, g("cacap", 0.06) - ST.get("cady", 0.0))))
            dz = 0.0
            if g("caz_t", None) is not None and ttop is not None:
                dz = float(np.clip(ttop + g("caz_t", 0.02) - z, -g("cazs", 0.04), 0.0))
                dz = 0.0 if abs(dz) < g("catol", 0.004) else dz
            if any(ST.get(f"ca{j}_dyF") for j in range(i)):     # an earlier step hit the force cap: no further advance
                dy = 0.0
            ST[key] = dy if need > g("catol", 0.004) else 0.0
            if any(ST.get(f"ca{j}_dyF") for j in range(i)) and g("caret", 0):
                ST[key], dz = 0.0, 0.0       # caret: no further steps after a force stop
            ST[key + "z"] = dz
            ST["cady"] = ST.get("cady", 0.0) + ST[key]
            ST["cadz"] = ST.get("cadz", 0.0) + dz
            print("S ca", i, "t", round(c.t, 2), "tape y", round(y, 3), "z", round(z, 3), "need", round(need, 3), "dy", round(ST[key], 3),
                  "dz", round(dz, 3), "tot", round(ST["cady"], 3), round(ST["cadz"], 3), flush=True)
        return both(lambda p, sg: [[p[0] + sg * g("dx", 0.0), ty + g("ya", 0.025) + ST["cady"], zh + ST.get("cadz", 0.0) + g("caz", 0.0) * (i + 1)]])(c)
    steps = t2.seg(f"ca{i}", pts, g("Tca", 0.7), after=aft, hold_s=g("cah", 0.05), trim=tr)

    def until(c):
        if ST.get(key, 1.0) == 0.0 and ST.get(key + "z", 1.0) == 0.0:
            return True
        if g("caF", 0):
            from _lib import clothgrip as CG
            f = CG.pair_force(c, ["coat"], ["coat_hooks"])
            if f > g("caF", 0):
                if not ST.get(key + "F"):
                    ST[key + "F"] = 1
                    if g("caret", 0):    # the lowering / retreat use the last command that did not hit the force cap
                        ST["cady"] = ST.get("cady", 0.0) - ST.get(key, 0.0)
                    print("S ca", i, "force stop t", round(c.t, 2), "F", round(f, 1), flush=True)
                return True
        return False
    for s_ in steps:
        s_.skill.until = until
    return steps


def multi_seg(name, pieces, T, *, after, hold_s=0.05, trim=False, until=None):
    """One synchronized two-hand JointPath per side whose knots are the concatenated knots of several (TwoHand, name, pts_fn)
    pieces (each piece keeps its own pinch frame), all solved at the path's start: the spline flows through every knot (no stop)."""
    from _lib import finehand as FH
    steps = []
    for side in ("R", "L"):
        def kn(ctx, side=side):
            key = f"mk_{name}"
            if key not in ctx.blackboard:
                acc, prev = {"R": [], "L": []}, None
                for tho, nm, fn in pieces:
                    tho._seed0 = prev if g("bsd", 1) else None
                    r_ = tho.knots(ctx, nm, fn(ctx), False, trim)
                    tho._seed0 = None
                    for s_ in acc:
                        acc[s_] += r_[s_]
                    prev = {s_: dict(r_[s_][-1]) for s_ in acc}
                ctx.blackboard[key] = acc
            return ctx.blackboard[key][side]
        jp = FH.JointPath(side, kn, T, name=f"{name}{side}", hold_s=hold_s, claims=(f"{side}_arm",))
        if until is not None:            # end DONE at path progress tau >= until (the next stage overlaps the tail)
            jp.until = (lambda jp_: (lambda c: jp_.tau >= float(until)))(jp)
        steps.append(Step(f"{name}{side}", jp, lane=side, after=(after[side] if isinstance(after, dict) else after)))
    return steps


def place_both(hk, g):
    hx = hk["tip"][0] + g("hxo", 0.0)

    def both(fn):
        def f(c):
            t = targets(c)
            sh = (hx - 0.5 * (t["R"][0] + t["L"][0])) * g("cen", 1.0)
            return {s: [np.asarray(q, float) for q in fn(np.asarray(t[s], float) + [sh, 0, 0], 1.0 if s == "R" else -1.0)] for s in ("R", "L")}
        return f
    return both
