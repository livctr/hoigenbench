"""tv_remote reference (11-24; pivot + ring press / JointHome 11-25: official 81.33, E1-E9, audit OK).

STATUS (11-24): WORK IN PROGRESS (best cut run 19.8, E1-E3). Pick + lift + in-hand measure + index press work; the
AIM is plan-time infeasible with this grip (best IK miss 30 mm over ~500 poses).

Right hand only, one fixed trunk posture (trunk=False everywhere):
  reach -> flatpick side TIP pinch (thumb tip on the near side face, MIDDLE + RING tips on the far side face, index
  lifted) -> squeeze to ~9 N per finger -> lift -> re-measure the remote in the hand (_lib/inhand) -> turn it so its
  front end points at the TV receiver (IK scan over position / roll about the pointing axis) -> the INDEX finger of the
  holding hand presses the power button until it clicks, lifts off -> check the TV is on -> back over the start spot ->
  lower, open, withdraw -> retrace home.
Manner caveat: the text asks for a thumb press in a cradle power grasp. With a side pinch the thumb IS the grip, so the
free index presses instead (rubric C2 0.25, C1 low). The other hand may not press (rubric: right hand only).
"""
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import finehand as FH  # noqa: E402
from _lib import flatpick as FK  # noqa: E402
from _lib import inhand as IH  # noqa: E402
from _lib import posescore as PS  # noqa: E402
from _lib import squeeze as SQ  # noqa: E402
from _lib.retrace import Retrace  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rig as RG  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

E = os.environ.get
S, OBJ = "R", "remote"
UP = np.array([0.0, 0.0, 1.0])
DIG = ("thumb", "index", "middle") if E("TV_IM", "1") != "0" else ("thumb", "middle", "ring")
ALONG = float(E("TV_ALONG", "0.02"))      # pinch centre this far toward the front end: the index then sits over the button
LIFT = float(E("TV_LIFT", "0.09"))
TARGET_N = float(E("TV_N", "9"))
IDX0 = {"R_index_mcp_flex": 0.10, "R_index_curl": 0.15, "R_index_mcp_abd": 0.0}      # index lifted while pinching
EFF = {f"{S}_{d}": 1.0 for d in ("thumb", "index", "middle", "ring", "little")}
KEY = "tv"
PXS = tuple(float(v) for v in E("TV_PX", "-0.15,0.0,0.15").split(","))
PYS = tuple(float(v) for v in E("TV_PY", "-0.05,0.1").split(","))
YAWS = tuple(float(v) for v in E("TV_YAW", "0,15,-15").split(","))
ROLLS = tuple(float(v) for v in E("TV_ROLLS", "0,-45,45,90,-90,180").split(","))


class TipShapeMR(FK.TipShape):
    """flatpick.TipShape with the MIDDLE + RING tips opposing the thumb; the index stays free (lifted) for the press."""

    def __init__(self, ctx, side, w, lean_deg=20.0, **kw):
        old = dict(FK.DIST)
        FK.DIST.update(index="Middle4", middle="Ring4")
        try:
            super().__init__(ctx, side, w, lean_deg, **kw)
        finally:
            FK.DIST.clear(); FK.DIST.update(old)

    def qx(self, x):
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(FK.TV, x[:5])}
        for f, (m, c) in (("middle", (x[5], x[6])), ("ring", (x[7], x[8])), ("little", (x[7], x[8] + self.tuck))):
            q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = float(m), float(c), 0.0
        q.update(IDX0)
        return q


PF = E("TV_PF", "ring")     # the pressing finger (index | ring | little)
PFJ = tuple(f"R_{PF}_{j}" for j in ("mcp_flex", "curl", "mcp_abd"))


def index_fk(ctx, q0, q):
    """(tip-sphere centre, distal axis, radius) of the right index in the wrist frame at hand command q."""
    import mujoco
    k = ctx.kin
    bid = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, "RightHand" + PF.capitalize() + "4")
    g = [g for g in range(k.m.ngeom) if k.m.geom_bodyid[g] == bid and k.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE][0]
    r, hl = float(k.m.geom_size[g][0]), float(k.m.geom_size[g][1])
    k.sync(q0); k.set_commanded(q); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(S)
    p, z, o = np.asarray(k.d.geom_xpos[g], float), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3)[:, 2], np.asarray(k.d.xpos[bid], float)
    ax = z if float((p - o) @ z) > 0 else -z
    return W.R.T @ (p + hl * ax - W.p), W.R.T @ ax, r


def index_to(ctx, q0, hq, tgt_fn, n_w, seed=None):
    """Index joints putting the tip sphere's centre at tgt_fn(r) (wrist frame), the distal phalanx toward -n_w."""
    from scipy.optimize import minimize
    names = PFJ
    lo, hi = np.array([-0.2, 0.0, -0.25]), np.array([1.45, 1.4, 0.25])
    x0 = np.array([0.5, 0.8, 0.0]) if seed is None else np.array([seed[n] for n in names])

    def cost(x):
        e, a, r = index_fk(ctx, q0, dict(hq, **dict(zip(names, map(float, x)))))
        return 4e4 * float(np.sum((e - tgt_fn(r)) ** 2)) + 0.02 * float(np.sum((a + n_w) ** 2)) + 1e-3 * float(np.sum((x - x0) ** 2))
    best = None
    for s0 in ([x0] if seed is not None else [x0, np.array([0.2, 1.1, 0.0]), np.array([0.9, 0.5, 0.0])]):
        rr = minimize(cost, s0, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 200})
        if best is None or rr.fun < best.fun:
            best = rr
    e, a, r = index_fk(ctx, q0, dict(hq, **dict(zip(names, map(float, best.x)))))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return dict(zip(names, map(float, best.x))), 1e3 * float(np.linalg.norm(e - tgt_fn(r)))


class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["rhythm"] = True
        C = info["constants"]
        ro = C["objects"][OBJ]
        rc = np.asarray(C["objects"]["tv"]["receiver"]["point_world"], float)
        btn = np.asarray(ro["button"]["centre"], float) + np.array([0, 0, float(ro["button"]["proud"])])
        bb = ctx.blackboard
        rec = Retrace(S)
        ko_fn = lambda c: FH.keep_outs(c, S, finger_table_m=0.0)
        hand_names = lambda c: FH.hand_names(c.info, S)

        def st(c):
            if KEY not in bb:
                cxy, al, aw, L, W, H, zt = FK.dims(c, OBJ)
                if E("TV_IM", "1") == "0":
                    bb[f"flatpick_shape_{S}_{round(W * 1e3)}_20"] = TipShapeMR(c, S, W, 20.0)
                b = FK.plan_side(c, S, OBJ, along=ALONG)
                sh, P = b["shape"], b["pose"]
                q_open = sh.q(sh.w + sh.open_m)
                ye = min(float(p[1]) for p in C["table"]["polygon"])
                via = Pose(P.p + 0.13 * UP, P.R)   # the hand is already over the table after the pivot
                pre = Pose(P.p + 0.08 * UP, P.R)
                ch = FH.chain(c, S, [via, pre, P], [q_open] * 3, ko_fn(c))
                b["knots"] = [x[0] for x in ch]
                b["q_open"] = q_open
                o = c.scene.obj(OBJ)
                b["p0"], b["R0"] = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
                print("TV reach errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
                bb[KEY] = b
            return bb[KEY]

        def touching(c):
            F = SQ.pad_forces(c, S, OBJ, DIG)
            return F["thumb"] >= 1.0 and max(F[DIG[1]], F[DIG[2]]) >= 1.0

        def close_q(c):
            sh = st(c)["shape"]
            return sh.q(sh.w - sh.over_m)

        def squeezed(sk, c):
            b = st(c)
            b["q_hold"] = dict(sk.q)
            print("TV squeeze", sk.reg.summary(), flush=True)

        def cur_wrist(c):
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(c.cmd.targets); k._fk()
            W = k.wrist(S)
            W = Pose(np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy())
            k.sync(c.obs["mj_qpos"])
            return W

        def lift_knots(c):
            b = st(c)
            W = cur_wrist(c)
            ch = FH.chain(c, S, [Pose(W.p + LIFT * UP * f, W.R) for f in (0.5, 1.0)], [b["q_hold"]] * 2, ko_fn(c))
            b["lift_q"] = ch[-1][0]
            return [x[0] for x in ch]

        def aim_knots(c):
            b = st(c)
            X = IH.measure(c, S, OBJ)
            b["X"] = X
            p0, R0 = X[2], X[3]
            ko, hq = ko_fn(c), b["q_hold"]
            seed = dict(b["lift_q"])
            best = None
            zt = float(C["table"]["z_top"])
            rows = []
            for px in PXS:
                for py in PYS:
                    for pz in (zt + 0.12, zt + 0.20):
                        p = np.array([px, py, pz])
                        for yaw in YAWS:
                            f = FH.rot_about(UP, math.radians(yaw)) @ FH.unit(rc - p)
                            for roll in ROLLS:
                                z = FH.rot_about(f, math.radians(roll)) @ FH.unit(UP - (UP @ f) * f)
                                Rg = np.column_stack([f, np.cross(z, f), z])
                                G = IH.wrist_for(X, p, Rg)
                                sol = FH.solve(c, S, G, hq, ko, seed=seed, restarts=True)
                                r = PS.score(c, S, sol)
                                cost = r["err_mm"] + (0 if r["margin_deg"] >= 5 else 5) + 0.02 * abs(yaw)
                                dp = (px, py, round(pz - zt, 2), yaw)
                                rows.append((cost, f"TV aim {dp} {roll} {PS.row('', r)[:150]}"))
                                if best is None or cost < best[0] - 0.2:
                                    best = (cost, G, sol, p, Rg, dp, roll, r["err_mm"])
            for _, t in sorted(rows)[:12]:
                print(t, flush=True)
            _, G, sol, p, Rg, dp, roll, err = best
            print(f"TV aim best dp {dp} roll {roll} err {err:.1f} mm", flush=True)
            mid = IH.wrist_for(X, 0.5 * (p0 + p), IH.slerp(R0, Rg, 0.5))
            ch = FH.chain(c, S, [mid], [hq], ko, seed=seed)
            qa = FH.arm_q(sol, S, hq)
            b["aim_mid_q"], b["aim_q"] = ch[0][0], qa
            return [ch[0][0], qa]

        def idx_q(depth):
            def f(c):
                b = st(c)
                X = IH.measure(c, S, OBJ)
                n_w = X[0][:, 2]
                
                q, err = index_to(c, b["shape"].q0, b["q_hold"], lambda r: X[1] + X[0] @ (btn + np.array([0, 0, r - depth])), n_w,
                                  seed=b.get("idx_seed"))
                b["idx_seed"] = q
                print(f"TV {PF} depth {1e3 * depth:.0f} mm q {[round(v, 2) for v in q.values()]} err {err:.1f} mm", flush=True)
                return dict(b["q_hold"], **q)
            return f

        def cstate(c, tag):
            o = c.scene.obj(OBJ)
            Ro = np.asarray(o.R, float)
            fx = Ro[:, 0]
            v = rc - (np.asarray(o.pos, float) + Ro @ np.asarray(ro["ir"]["origin"], float))
            aim = math.degrees(math.acos(float(np.clip(fx @ v / np.linalg.norm(v), -1, 1))))
            cs = {}
            for x in c.obs["contacts"]:
                a, b2 = x["a"], x["b"]
                if b2.startswith("remote") and not a.startswith("remote"):
                    a, b2 = b2, a
                if a.startswith("remote") and not b2.startswith("remote"):
                    kk = f"{b2}>{'btn' if 'button' in a else 'case'}"
                    cs[kk] = cs.get(kk, 0.0) + float(x["force"])
            ex = c.obs["extra"]
            print(f"TVC {tag} t={c.t:.2f} yaw {math.degrees(math.atan2(Ro[1, 0], Ro[0, 0])):.1f} pitch {math.degrees(math.asin(float(np.clip(fx[2], -1, 1)))):.1f}"
                  f" aim {aim:.1f} z {float(o.pos[2]):.3f} depth_mm {1e3 * float(ex.get('remote_button_depth', 0)):.2f} presses {ex.get('remote_presses')} tv {ex.get('tv_on')} | "
                  + " ".join(f"{kk}:{vv:.1f}" for kk, vv in sorted(cs.items(), key=lambda t: -t[1]) if vv > 0.2), flush=True)

        _pc = [0]

        def pressed(c):
            _pc[0] += 1
            if _pc[0] % 6 == 1:
                cstate(c, "press")
            ex = c.obs["extra"]
            return bool(ex.get("remote_presses", 0) >= 1 or ex.get("tv_on"))

        def report(c):
            cstate(c, "off")
            ex = c.obs["extra"]
            print(f"TV state t={c.t:.2f} presses {ex.get('remote_presses')} tv_on {ex.get('tv_on')} F_btn {FH.link_force(c, S, 'remote_button'):.1f}", flush=True)
            return True

        def back_knots(c):
            b = st(c)
            hq = b["q_hold"]
            # over the start spot, the remote as it is held now put back at its start pose (measured in the hand)
            X = IH.measure(c, S, OBJ)
            ko = ko_fn(c)
            Gup = IH.wrist_for(X, b["p0"] + 0.05 * UP, b["R0"])
            Gdn = IH.wrist_for(X, b["p0"] + 0.002 * UP, b["R0"])
            mid = dict(b["aim_mid_q"], **hq)
            ch = FH.chain(c, S, [Gup, Gdn], [hq] * 2, ko, seed=dict(b["lift_q"]))
            print("TV back errs_mm", [round(1e3 * float(x[1].pos_err_m), 1) for x in ch], flush=True)
            b["down_q"] = ch[1][0]
            return [mid, ch[0][0], ch[1][0]]

        def on_table(c):
            return any(("table" in x["a"] and x["b"].startswith("remote") or "table" in x["b"] and x["a"].startswith("remote")) and float(x["force"]) > 0.3
                       for x in c.obs["contacts"]) and float(c.scene.obj(OBJ).pos[2]) < st(c)["p0"][2] + 0.004

        def up_knots(c):
            b = st(c)
            W = cur_wrist(c)
            ch = FH.chain(c, S, [Pose(W.p + 0.07 * UP, W.R)], [b["q_open"]], ko_fn(c))
            return [ch[0][0]]

        n = lambda s: f"tv_{s}"
        JP, HT = FH.JointPath, FK.LazyHandTo
        steps = [
            *RG.pivot_steps(info, ctx),
            Step(n("reach"), JP(S, lambda c: st(c)["knots"], T=2.0, gate=rec.gate, name=n("reach")), lane=S, after="pivot2"),
            Step(n("close"), HT(S, close_q, T=1.0, efforts=EFF, until=touching, name=n("close")), lane=S, after=n("reach")),
            Step(n("sq"), SQ.Squeeze(S, OBJ, DIG, target_N=TARGET_N, on_done=squeezed, drift_mm=15.0, name=n("sq")), lane=S, after=n("close")),
            Step(n("lift"), JP(S, lift_knots, T=0.9, efforts=EFF, hold_s=0.15, name=n("lift")), lane=S, after=n("sq")),
            Step(n("aim"), JP(S, aim_knots, T=1.5, efforts=EFF, hold_s=0.35, name=n("aim")), lane=S, after=n("lift")),
            Step(n("hover"), HT(S, idx_q(-0.010), T=0.45, efforts=EFF, name=n("hover")), lane=S, after=n("aim")),
            Step(n("press"), HT(S, idx_q(0.005), T=0.6, efforts=EFF, until=pressed, name=n("press")), lane=S, after=n("hover")),
            Step(n("off"), HT(S, idx_q(-0.012), T=0.3, efforts=EFF, until=None, hold_until=report, name=n("off")), lane=S, after=n("press")),
            Step(n("back"), JP(S, back_knots, T=1.8, efforts=EFF, until=on_table, hold_s=0.1, name=n("back")), lane=S, after=n("off")),
            Step(n("open"), HT(S, lambda c: st(c)["q_open"], T=0.45, name=n("open")), lane=S, after=n("back")),
            Step(n("up"), JP(S, up_knots, T=0.5, name=n("up")), lane=S, after=n("open")),
            Step(n("home"), JH.JointHome(S, T=float(E("TV_HT", "1.6")), retreat=None, scene=("remote",)), lane=S, after=n("up")),
        ]
        extra = []
        if E("TV_MON"):
            extra.append(Step("mon", FK.Monitor(S, OBJ, KEY, every=0.25, T=float(E("TV_MON"))), lane="mon"))
        return Plan(*extra, *steps)
