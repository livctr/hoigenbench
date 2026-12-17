"""pasta_bag body plan (11-30; the dev-run settings are the defaults: the scissors pinch holds on the table, the lift loses them). Seated, unassisted, no glue. Stage 1 = take the scissors with the R hand:
thumb tip down into the near (part) loop, index + middle tips down into the far (base) loop, close the pinch on the two
inner loop bars (closing = the scissors' own closing direction, so the pinch holds them shut on their 0 deg stop),
lift, hold, set back down, release, home. Flatpick side-pinch machinery on a virtual box = the two inner loop bars."""
from __future__ import annotations
import math, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import slidepick as SP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

E = os.environ.get
S, OBJ = "R", "scissors"
SCI = ("scissors", "scissors_part")
UP = np.array([0.0, 0.0, 1.0])
TWO = E("PB_TWO", "1") == "1"            # thumb + index only (middle tucked like ring / little)
DIG = ("thumb", "index") if TWO else ("thumb", "index", "middle")
EFF = {f"{S}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
STAGE = E("PB_STAGE", "take")
LOOP_X = float(E("PB_LX", "-0.056"))      # loop-hole centre along the scissors' x (frame at the pivot)
W_IN = float(E("PB_W", "0.026"))          # outer faces of the two inner loop bars (y +-0.013)
OPEN_M = float(E("PB_OPEN", "0.045"))     # shape range (spread strokes)
APP_M = float(E("PB_APP", "0.012"))       # approach aperture: tips must stay inside the 18 mm holes
SPREAD = float(E("PB_SPREAD", "0.040"))   # stroke aperture above w
NSTROKE = int(E("PB_NS", "0"))
DESC = float(E("PB_DESC", "0.012"))       # guarded descent until the tips touch the table
TABLE_N = float(E("PB_TN", "0.8"))
DRAG = float(E("PB_DRAG", "0.0"))         # loops pinch drags the scissors this far toward the near table edge (-y)
DZC = float(E("PB_DZC", "0.010"))           # wrist descent while the pinch closes (keeps the rising tips low)
LIFT = float(E("PB_LIFT", "0.08"))
TN = float(E("PB_N", "6"))
LEAN = float(E("PB_LEAN", "30"))
CLEAR = float(E("PB_CLEAR", "0.0"))
METHOD = E("PB_METHOD", "loops")           # loops | slide (rake to the near edge, thumb-under pinch of the near loop)
SX = float(E("PB_SX", "-0.036"))          # slide: box centre along the scissors' x (loop0 bars)

# ---- the scissors as one object (both halves) for the pad-force reads; run-local patch, no library edit
_lf = FH.link_force
def _link_force(ctx, side, obj, finger=None, palm=False):
    return _lf(ctx, side, SCI if obj == OBJ else obj, finger=finger, palm=palm)
FH.link_force = _link_force
_dims = FK.dims
def _dims_sci(ctx, obj):
    if obj != OBJ:
        return _dims(ctx, obj)
    o = ctx.scene.obj(OBJ)
    P, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    zt = float(ctx.info["constants"]["table"]["z_top"])
    if METHOD == "slide" or ctx.blackboard.get("pb_mode") == "slide":
        cen = P + R @ np.array([SX, 0.0, 0.003])
        return cen[:2].copy(), R[:, 1].copy(), R[:, 0].copy(), 0.074, 0.05, 0.006, zt
    cen = P + R @ np.array([LOOP_X, 0.0, 0.003])
    return cen[:2].copy(), R[:, 0].copy(), R[:, 1].copy(), 0.034, W_IN, 0.006, zt
FK.dims = _dims_sci


class TipShapeTI(FK.TipShape):
    """Thumb vs the index tip alone: the 'middle' digit of the solve is the index (level / spacing terms vanish);
    the middle finger is tucked with ring and little (out of the 34 x 18 mm loop hole)."""
    def __init__(self, ctx, side, w, lean_deg=20.0, **kw):
        old = dict(FK.DIST)
        FK.DIST.update(middle="Index4")
        try:
            super().__init__(ctx, side, w, lean_deg, **kw)
        finally:
            FK.DIST.clear(); FK.DIST.update(old)

    def qx(self, x):
        q = super().qx(x)
        s = self.side
        q[f"{s}_middle_mcp_flex"], q[f"{s}_middle_curl"] = float(x[7]), float(x[8]) + self.tuck
        q[f"{s}_index_mcp_flex"], q[f"{s}_index_curl"] = float(x[5]), float(x[6])
        return q


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        C = info["constants"]
        bb = ctx.blackboard
        ko_fn = lambda c: FH.keep_outs(c, S, finger_table_m=0.0)
        KEY = "pb_take"

        def st(c):
            if KEY not in bb:
                kk = f"flatpick_shape_{S}_{round(W_IN * 1e3)}_{round(LEAN)}"
                c.blackboard[kk] = (TipShapeTI if TWO else FK.TipShape)(c, S, W_IN, LEAN, open_m=OPEN_M)
                b = FK.plan_side(c, S, OBJ, lean_deg=LEAN, clear=CLEAR)
                sh, P = b["shape"], b["pose"]
                q_open = sh.q(sh.w + APP_M)
                ye = min(float(p[1]) for p in C["table"]["polygon"])
                via = Pose(np.array([P.p[0], ye - 0.16, max(P.p[2] + 0.02, b["zt"] + 0.15)]), P.R)
                pre = Pose(P.p + 0.08 * UP, P.R)
                ch = FH.chain(c, S, [via, pre, P], [q_open] * 3, ko_fn(c))
                b["knots"] = [x[0] for x in ch]
                b["q_open"] = q_open
                o = c.scene.obj(OBJ)
                b["p0"] = np.asarray(o.pos, float).copy()
                print("PB take u", np.round(b["u"], 2).tolist(), "pitch", b["pitch"], "errs_mm",
                      [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                bb[KEY] = b
            return bb[KEY]

        def touching(c):
            F = SQ.pad_forces(c, S, OBJ, DIG)
            return F["thumb"] >= 1.0 and max(F[d] for d in DIG[1:]) >= 1.0

        def close_q(c):
            sh = st(c)["shape"]
            return sh.q(sh.w - sh.over_m)

        def squeezed(sk, c):
            b = st(c)
            b["q_hold"] = dict(sk.q)
            tips(c, "2")
            print("PB squeeze", sk.reg.summary(), "F", {k: round(v, 1) for k, v in SQ.pad_forces(c, S, OBJ, DIG).items()}, flush=True)

        def cur_wrist(c):
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            W = k.wrist(S)
            W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
            k.sync(c.obs["mj_qpos"])
            return W

        def move(dv, n=2, key=None, hq=None):
            def knots(c):
                b = st(c)
                W = cur_wrist(c)
                hq_ = b["q_open"] if hq == "open" else (b.get("q_hold") or close_q(c))
                ch = FH.chain(c, S, [Pose(W.p + np.asarray(dv) * (i + 1) / n, W.R) for i in range(n)], [hq_] * n, ko_fn(c))
                return [x[0] for x in ch]
            return knots

        def close_knots(c):
            b = st(c)
            W = cur_wrist(c)
            sh = b["shape"]
            qs = [sh.q(sh.w + 0.5 * APP_M), close_q(c)]
            ch = FH.chain(c, S, [Pose(W.p - DZC * UP * f, W.R) for f in (0.5, 1.0)], qs, ko_fn(c))
            return [x[0] for x in ch]

        def report(c):
            o = c.scene.obj(OBJ)
            import mujoco
            k = c.kin
            j = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_JOINT, "scissors_hinge")
            q = round(math.degrees(float(c.obs["mj_qpos"][k.m.jnt_qposadr[j]])), 2)
            print(f"PB t {c.t:.2f} sci z {float(o.pos[2]) - st(c)['p0'][2]:+.4f} q {q} F",
                  {k: round(v, 1) for k, v in SQ.pad_forces(c, S, OBJ, DIG).items()}, flush=True)
            return True

        def tips(c, tag=""):
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            sh = st(c)["shape"]
            o = c.scene.obj(OBJ)
            P, R = np.asarray(o.pos, float), np.asarray(o.R, float)
            out = {}
            for dg, (g, bid, r, hl) in sh._g.items():
                p, z, ob = np.asarray(k.d.geom_xpos[g], float), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2], np.asarray(k.d.xpos[bid], float)
                ax = z if float((p - ob) @ z) > 0 else -z
                out[dg] = np.round(1e3 * (R.T @ (p + hl * ax - P)), 1).tolist()
            cs = sorted({(x["a"], x["b"], round(float(x["force"]), 1)) for x in c.obs["contacts"] if x["a"].startswith("RightHand") or x["b"].startswith("RightHand")})
            print(f"PB tips{tag} t {c.t:.2f} (mm, scissors frame; holes x -73..-39, y +-13..31)", out, "contacts", cs[:12], flush=True)
            return True

        def on_table(c):
            return float(c.scene.obj(OBJ).pos[2]) < st(c)["p0"][2] + 0.003

        n = lambda s: f"pb_{s}"
        JP, HT = FH.JointPath, FK.LazyHandTo
        if METHOD == "slide":
            stp, key = SP.slide_pick_steps(S, OBJ, F_goal=float(E("PB_FG", "6")), hold_s=0.5, lift=LIFT, carry=(0.0, -0.05, 0.03),
                                           end_hold_s=0.5, rake_kw=dict(lead=0.02, lost=0.035))
            bb["pb_key"] = key
            def rep2(c):
                o = c.scene.obj(OBJ)
                import mujoco
                k = c.kin
                j = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_JOINT, "scissors_hinge")
                print(f"PB t {c.t:.2f} sci pos {np.round(np.asarray(o.pos, float), 3).tolist()} q {math.degrees(float(c.obs['mj_qpos'][k.m.jnt_qposadr[j]])):.2f}", flush=True)
                return False
            from hoigenbench.skills.context import Skill, Status
            class Rep(Skill):
                name = "pb_rep"; claims = ()
                def start(self, c): self.tn = c.t; self.t_expected_end = c.t + 60
                def step(self, c):
                    if c.t >= self.tn:
                        rep2(c); self.tn = c.t + 0.5
                    return Status.RUNNING
            return Plan(Step("rep", Rep(), lane="mon"), *stp)
        steps = [
            Step(n("reach"), JP(S, lambda c: st(c)["knots"], T=2.4, name=n("reach")), lane=S),
            Step(n("tip0"), HT(S, lambda c: st(c)["q_open"], T=0.05, until=lambda c: tips(c, "0")), lane=S, after=n("reach")),
            Step(n("desc"), JP(S, move(-DESC * UP, n=1, hq="open"), T=0.8, until=lambda c: FK.table_force(c, S) > TABLE_N, name=n("desc")), lane=S, after=n("tip0")),
            Step(n("tip1"), HT(S, lambda c: st(c)["q_open"], T=0.05, until=lambda c: tips(c, "d")), lane=S, after=n("desc")),
            (Step(n("close"), JP(S, close_knots, T=1.0, efforts=EFF, until=touching, name=n("close")), lane=S, after=n("tip1")) if DZC > 0 else
             Step(n("close"), HT(S, close_q, T=1.0, efforts=EFF, until=touching, hold_until=lambda c: tips(c, "1"), name=n("close")), lane=S, after=n("tip1"))),
            Step(n("sq"), SQ.Squeeze(S, OBJ, DIG, target_N=TN, on_done=squeezed, drift_mm=15.0, name=n("sq")), lane=S, after=n("close")),
        ]
        steps += [
            Step(n("lift"), JP(S, move(LIFT * UP), T=1.0, efforts=EFF, hold_s=0.6, until=None, name=n("lift")), lane=S, after=n("sq")),
            Step(n("rep"), HT(S, lambda c: st(c)["q_hold"], T=0.2, efforts=EFF, until=report, name=n("rep")), lane=S, after=n("lift")),
        ] if DRAG <= 0 else [
            Step(n("drag"), JP(S, move(np.array([0.0, -DRAG, -0.002]), n=3), T=2.4, efforts=EFF, name=n("drag")), lane=S, after=n("sq")),
            Step(n("rep"), HT(S, lambda c: st(c)["q_hold"], T=0.2, efforts=EFF, until=report, name=n("rep")), lane=S, after=n("drag")),
            Step(n("dopen"), HT(S, lambda c: st(c)["q_open"], T=0.4, name=n("dopen")), lane=S, after=n("rep")),
            Step(n("dup"), JP(S, move(0.06 * UP, n=1, hq="open"), T=0.6, until=lambda c: c.blackboard.__setitem__("pb_mode", "slide") or False, name=n("dup")), lane=S, after=n("dopen")),
        ]
        if DRAG > 0:
            stp, key = SP.slide_pick_steps(S, OBJ, rake=False, F_goal=float(E("PB_FG", "6")), hold_s=0.5, lift=LIFT, carry=(0.0, -0.05, 0.03),
                                           end_hold_s=0.5, after=n("dup"))
            return Plan(*steps, *stp)
        steps += [
        ]
        prev = n("rep")
        for i in range(NSTROKE):
            steps += [Step(n(f"o{i}"), HT(S, lambda c: st(c)["shape"].q(st(c)["shape"].w + SPREAD), T=0.5, efforts=EFF, hold_until=report, name=n(f"o{i}")), lane=S, after=prev),
                      Step(n(f"c{i}"), HT(S, lambda c: st(c)["q_hold"], T=0.5, efforts=EFF, hold_until=report, name=n(f"c{i}")), lane=S, after=n(f"o{i}"))]
            prev = n(f"c{i}")
        steps += [
            Step(n("down"), JP(S, move(-(LIFT + 0.004) * UP), T=1.2, efforts=EFF, until=on_table, hold_s=0.1, name=n("down")), lane=S, after=prev),
            Step(n("open"), HT(S, lambda c: st(c)["q_open"], T=0.4, name=n("open")), lane=S, after=n("down")),
            Step(n("up"), JP(S, move(0.07 * UP), T=0.5, name=n("up")), lane=S, after=n("open")),
            Step(n("home"), JH.JointHome(S, T=1.6, retreat=None, scene=SCI), lane=S, after=n("up")),
        ]
        return Plan(*steps)
