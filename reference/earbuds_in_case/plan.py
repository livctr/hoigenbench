"""Reference plan for earbuds_in_case (ADL-079, seated; 2026-11-26). Stages: side-by-side tip
pinch on the lying bud, stood up stem-down by pivoting it in the pinch about its stem tip on the table (hand orientation
kept), carried over its well and let go.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from _lib import edgepinch as EP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib import seatlean as SL  # noqa: E402
from _lib import tipservo as TS  # noqa: E402

from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Skill, Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402

# 2026-11-30: the measured recipe as defaults (an explicit EB_* env still overrides).
# Right-hand FENCE behind the case (index radial side on the back wall near the right end, thumb tucked: F2T* 0); the left
# index stays under the tab along the whole arc to ~88-106 deg (TABARC; E1's 0.5 N touch comes in the arc, no press);
# retreat; bud_L pinched with a stiff hand (HSTIFF 0.8, effort 1.0: ~3 N per pad), carried stem-down to the well read from
# the case as it lies now (DYNWELL); then the right hand leaves the fence (FHOLD) and picks bud_R (BUDR; its seat not yet).
for _k, _v in {"EB_FENCE": "2", "EB_TABARC": "1", "EB_F2Y": "0.003", "EB_F2P": "50", "EB_F2X": "0.016", "EB_TABX": "0.005",
               "EB_NOPRESS": "1", "EB_DYNWELL": "1", "EB_FHOLD": "16", "EB_TABIN": "0.007", "EB_TABDN": "0.010",
               "EB_LARC": "6,12,20,30,40,50,60,70,80,90,105,120", "EB_DIRECT": "1", "EB_WYAW": "0", "EB_STAGE": "well",
               "EB_DC": "0.016", "EB_HSTIFF": "0.8", "EB_EG": "1.0", "EB_F2TA": "0.0", "EB_F2TO": "0.0", "EB_F2TF": "0.0",
               "EB_BUDR": "1", "EB_WYAWR": "110",
               # 11-30: fence held until the left hand has let go (RHOLD), off it straight up then over bud_R (RLIFT,
               # RAFTER: the idle sag had shoved bud_R and turned it 57 deg, so the planned pinch ran along its stem); carry high over
               # the open lid, then straight down into the right well (RHI); small release aperture + lift off (RELOPEN, AWAY)
               "EB_RHOLD": "Lb_done", "EB_RAFTER": "fence", "EB_RLIFT": "0.02", "EB_RHI": "0.05", "EB_RELOPEN": "0.004",
               "EB_AWAY": "0.04",
               # 11-30: the RIGHT hand shuts the lid right after its release (no away lift): straight up, over the
               # lid, down behind it, one servo fix, then a FIXED-attitude sweep (index along the hinge axis, its side then pad on
               # the plate) along the lid's arc about the measured hinge in 1.6 s (1.3 s slid the case 25 mm and jammed the lid);
               # then both hands home at once, R's JointHome taking the trunk back at <= 15 deg/s per joint.
               # the index presses the lid's top-front CORNER from above-behind (KY / KZ: centre 3.5 mm off the
               # corner at 45 deg between the plate's normal and the free edge), so the push has a downward part near vertical
               # (case tilt 1-4 deg, was 6-11 with the pad on the plate); arcs of 1.4-1.75 s all shut the lid
               "EB_KCLOSE": "1", "EB_KSWEEP": "1", "EB_KHOME": "1", "EB_KNOOFF": "1", "EB_KNOAWAY": "1", "EB_KTA": "1.2",
               "EB_KFIX": "1", "EB_KFT": "0.05", "EB_KFTF": "0.2", "EB_KHOLD": "0.1", "EB_KT": "1.75",
               "EB_KY": "-0.0285", "EB_KZ": "0.0175"}.items():
    os.environ.setdefault(_k, _v)

ENV = os.environ.get
UP = np.array([0.0, 0.0, 1.0])

# ---- the earbud (catalog earbud_a7, its frame: +x along the stem, z up as it lies) ----
HEAD_C = np.array([-0.008, 0.0, 0.009])     # head ellipsoid centre (catalog geometry)
HEAD_W = 0.0218                             # head width along the bud's y (the pinched faces)
STEM_TIP = np.array([0.0119, 0.0, 0.0035])  # rubric.md section 0
TIP_R = 0.0095                              # thumb 5.5 + index 4 mm fingertip radii


class Rest(Skill):
    name = "rest"

    def __init__(self, T):
        self.T, self.claims, self.timeout_s = float(T), (), float(T) + 2.0

    def start(self, ctx):
        self.t0 = ctx.t

    def step(self, ctx):
        return Status.DONE if ctx.t - self.t0 >= self.T else Status.RUNNING


def tip_geo(ctx, side, q):
    """Thumb / index fingertip geometry (wrist frame) at hand posture q: (tips' midpoint, unit thumb tip -> index tip,
    mean distal direction, tip distance m) (phone_charger's helper)."""
    k, S = ctx.kin, FH.SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k._fk()
    W = k.wrist(side)
    tips = k.fingertips(side)
    tt, ti = np.asarray(tips[0], float), np.asarray(tips[1], float)
    d = FH.unit(tt - k.body_pose(f"{S}HandThumb3").p) + FH.unit(ti - k.body_pose(f"{S}HandIndex4").p)
    k.sync(ctx.obs["mj_qpos"])
    L = lambda v: W.R.T @ (v - W.p)   # noqa: E731
    return L(0.5 * (tt + ti)), W.R.T @ FH.unit(ti - tt), W.R.T @ FH.unit(d), float(np.linalg.norm(ti - tt))


def w_for_tip_dist(ctx, shape, side, target, nf=1):
    lo, hi = 0.008, 0.08
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if tip_geo(ctx, side, shape.q(mid, nf))[3] < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def case_geo(ctx):
    c = ctx.info["constants"]["objects"]["case"]
    o = ctx.scene.obj("case")
    return c, np.asarray(o.pos, float), np.asarray(o.R, float)


def well_goal(ctx, which, drop, yaw_deg=0.0):
    """World pose (p of the bud FRAME origin, R) of a bud held stem-down over well `which`, its stem tip `drop` m over
    the well's floor and its head centre over the well's centre: bud +x -> down, bud y -> case x turned yaw_deg about the
    vertical (the ellipsoid head, semi-axes <= 10.9 mm, fits the 25 x 23 mm well at any yaw)."""
    c, pc, Rc = case_geo(ctx)
    lo, hi = (np.asarray(v, float) for v in (c["wells"][which]["lo"], c["wells"][which]["hi"]))
    R = FH.rot_about(Rc[:, 2], math.radians(yaw_deg)) @ Rc @ np.stack([[0, 0, -1.0], [1.0, 0, 0], [0, -1.0, 0]], 1)
    hc = pc + Rc @ np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2] + drop + float(STEM_TIP[0] - HEAD_C[0])])
    return hc - R @ HEAD_C, R


def summ(sol):
    sm = sol.summary()
    return f"{sm['pos_err_final_mm']:.0f}/{sm['rot_err_final_deg']:.0f}/{sm['keepout_violation_mm']:.0f}"


def jdeg(q, side):
    return " ".join(f"{n[2:].replace('shoulder', 'sh').replace('forearm_', '').replace('wrist_', 'w')}:{math.degrees(q[n]):.0f}"
                    for n in FH.arm_names({}, side) if n in q) if False else \
        " ".join(f"{n.split('_', 1)[1]}:{math.degrees(v):.0f}" for n, v in q.items()
                 if n.startswith(side + "_") and any(s in n for s in ("clav", "shoulder", "elbow", "forearm", "wrist")))


def probe_geo(ctx):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    print("GEO table", ctx.info["constants"]["table"], flush=True)
    for sd in ("L", "R"):
        W = k.wrist(sd)
        print("GEO", sd, "shoulder", np.round(k.shoulder(sd), 3).tolist(), "wrist", np.round(W.p, 3).tolist(),
              "R", np.round(W.R, 2).tolist(), flush=True)
        shape = PP.PinchShape.of(ctx, sd, tip=True)
        for w in (0.02, 0.0374):
            q = shape.q(w, 1)
            cl, ul, dl, dist = tip_geo(ctx, sd, q)
            hg = FH.HandGeo(ctx, sd, q)
            print("GEO", sd, "w", w, "cl", np.round(cl, 3).tolist(), "ul", np.round(ul, 2).tolist(), "dl", np.round(dl, 2).tolist(),
                  "dist", round(dist, 4), "fingers_dir", np.round(hg.fingers_dir(), 2).tolist(),
                  "across", np.round(FH.unit(hg.little_knuckle - hg.knuckle), 2).tolist(), flush=True)
    c, pc, Rc = case_geo(ctx)
    print("GEO case", np.round(pc, 4).tolist(), {k_: c[k_] for k_ in ("wells", "rim_z_local", "tab_local", "joint", "aabb")}, flush=True)


TV = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex", "index_mcp_flex",
      "index_curl", "index_mcp_abd")


def side_q(side, x, tuck=(1.35, 1.7)):
    q = {f"{side}_{n}": float(v) for n, v in zip(TV, x)}
    for f in ("middle", "ring", "little"):
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"], q[f"{side}_{f}_mcp_abd"] = tuck[0], tuck[1], 0.0
    return q


def probe_shape(ctx):
    """S9L_PROBE=2: which fingertip-line headings (beta, deg from the hand's long axis toward 'across') can the thumb /
    index tips make at the bud head's tip distance, with both distal phalanges normal to the line?"""
    from scipy.optimize import minimize
    k = ctx.kin
    side = "R"
    lo = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.35])
    hi = np.array([1.2, math.radians(55), 1.4, 0.6, 0.6, 1.45, 1.4, 0.35])
    for i, n in enumerate(TV):
        j = k.index.get(f"{side}_{n}")
        jl, jh = max(float(k.jlo[j]), float(k.alo[j])), min(float(k.jhi[j]), float(k.ahi[j]))
        print("RANGE", n, round(math.degrees(jl), 1), round(math.degrees(jh), 1), flush=True)
        lo[i], hi[i] = max(lo[i], jl + 0.05), min(hi[i], jh - 0.05)
    hg = FH.HandGeo(ctx, side, side_q(side, 0.5 * (lo + hi)))
    f = hg.fingers_dir()
    ac = FH.unit(hg.little_knuckle - hg.knuckle)
    ac = FH.unit(ac - (ac @ f) * f)
    n_ = np.cross(f, ac)
    dist = HEAD_W + TIP_R
    x0 = np.clip(np.array([0.5, 0.8, 0.9, 0.3, 0.3, 0.8, 0.5, 0.0]), lo, hi)
    for beta in [float(b) for b in ENV("S9L_BETA", "0,30,45,60,75,90,-90").split(",")]:
        t = math.cos(math.radians(beta)) * f + math.sin(math.radians(beta)) * ac
        best = None
        for sgn in (1.0, -1.0):
            def cost(x):
                cl, ul, dl, d = tip_geo(ctx, side, side_q(side, x))
                k.sync(ctx.obs["mj_qpos"]); k.set_commanded(side_q(side, x)); k._fk()
                tp = k.fingertips(side)
                a_ = FH.unit(np.asarray(tp[0]) - k.body_pose("RightHandThumb3").p)
                b_ = FH.unit(np.asarray(tp[1]) - k.body_pose("RightHandIndex4").p)
                par = float(ENV("S9L_PAR", "0.3")) * (1 - float(a_ @ b_))
                return (4000.0 * (d - dist) ** 2 + 1.0 * (1 - sgn * float(ul @ t)) + 0.5 * float(ul @ dl) ** 2 + par
                        + 0.01 * float(np.sum(((x - x0) / (hi - lo)) ** 2)))
            r = minimize(cost, x0, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 300})
            if best is None or r.fun < best[0]:
                best = (r.fun, sgn, r.x)
        _, sgn, x = best
        q = side_q(side, x)
        cl, ul, dl, d = tip_geo(ctx, side, q)
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(q); k._fk()
        W = k.wrist(side); S = "RightHand"
        tips = k.fingertips(side)
        dt = W.R.T @ FH.unit(np.asarray(tips[0]) - k.body_pose(S + "Thumb3").p)
        di = W.R.T @ FH.unit(np.asarray(tips[1]) - k.body_pose(S + "Index4").p)
        k.sync(ctx.obs["mj_qpos"])
        comp = lambda v: [round(float(v @ f), 2), round(float(v @ ac), 2), round(float(v @ n_), 2)]
        print(f"SHAPE beta {beta:5.0f} sgn {sgn:+.0f} fun {best[0]:.3f} dist {d * 1e3:.1f} line(f,ac,n) {comp(ul)} thumb_d {comp(dt)} "
              f"index_d {comp(di)} mid {comp(cl)} x {[round(math.degrees(v)) for v in x]}", flush=True)


class SideShape:
    """Thumb and index tips SIDE BY SIDE: the fingertip line across the hand (index -> little direction), both distal
    phalanges roughly normal to it (index straight down from the knuckle, thumb beside it), the other fingers tucked.
    One posture per fingertip distance (solved on the private kinematic copy, warm-started along the grid)."""
    GRID = np.arange(0.018, 0.0521, 0.004)
    LO = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.35])
    HI = np.array([1.2, math.radians(55), 1.4, 0.6, 0.6, 1.45, 1.4, 0.35])
    X0 = np.array([0.25, 0.55, 0.0, 0.1, 0.0, 1.4, 0.0, 0.0])

    @classmethod
    def of(cls, ctx, side):
        key = f"s9l_sideshape_{side}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side)
        return ctx.blackboard[key]

    def __init__(self, ctx, side):
        from scipy.optimize import minimize
        self.ctx, self.side = ctx, side
        k, S = ctx.kin, FH.SIDE_NAME[side]
        lo, hi = self.LO.copy(), self.HI.copy()
        for i, n in enumerate(TV):
            j = k.index.get(f"{side}_{n}")
            jl, jh = max(float(k.jlo[j]), float(k.alo[j])), min(float(k.jhi[j]), float(k.ahi[j]))
            lo[i], hi[i] = max(lo[i], jl + 0.05), min(hi[i], jh - 0.05)
        hg = FH.HandGeo(ctx, side, side_q(side, 0.5 * (lo + hi)))
        f = hg.fingers_dir()
        ac = FH.unit(hg.little_knuckle - hg.knuckle)
        self.f, self.ac = f, FH.unit(ac - (ac @ f) * f)
        self.n = FH.unit(hg.mid() - (hg.mid() @ f) * f - (hg.mid() @ self.ac) * self.ac)     # palmar normal
        x0 = np.clip(self.X0, lo, hi)
        xs, prev = [], x0
        for w in self.GRID:
            def cost(x, w=w, prev=prev):
                cl, ul, dl, d = tip_geo(ctx, side, side_q(side, x))
                k.sync(ctx.obs["mj_qpos"]); k.set_commanded(side_q(side, x)); k._fk()
                tp = k.fingertips(side)
                a_ = FH.unit(np.asarray(tp[0]) - k.body_pose(S + "HandThumb3").p)
                b_ = FH.unit(np.asarray(tp[1]) - k.body_pose(S + "HandIndex4").p)
                return (4000.0 * (d - w) ** 2 + 1.0 * (1 - float(ul @ self.ac)) + 0.5 * float(ul @ dl) ** 2
                        + 0.3 * (1 - float(a_ @ b_)) + 0.01 * float(np.sum(((x - x0) / (hi - lo)) ** 2))
                        + 0.05 * float(np.sum(((x - prev) / (hi - lo)) ** 2)))
            r = minimize(cost, prev, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 200})
            xs.append(r.x)
            prev = r.x
        self.xs = np.array(xs)
        self.d_real = np.array([tip_geo(ctx, side, side_q(side, x))[3] for x in self.xs])
        k.sync(ctx.obs["mj_qpos"])

    def q(self, d):
        d = float(np.clip(d, self.d_real[0], self.d_real[-1]))
        return side_q(self.side, [np.interp(d, self.d_real, self.xs[:, j]) for j in range(self.xs.shape[1])])

    def geo(self, d):
        """(tips' midpoint, unit thumb tip -> index tip, hand long axis, palmar normal) in the wrist frame."""
        cl, ul, dl, _ = tip_geo(self.ctx, self.side, self.q(d))
        return cl, ul, self.f, self.n


def bud_grasp(ctx, side, bud, shape, d, pitch_deg, yaw_deg=0.0, up_mm=0.0, back_mm=0.0):
    """Wrist pose for the side-by-side tip pinch on the lying bud's head: the fingertip line along the bud's width (y),
    the hand's long axis pitched `pitch_deg` below the horizontal, heading away from the body (turned yaw_deg about z);
    the tips' midpoint at the head centre (+ up_mm, + back_mm toward the head's end)."""
    o = ctx.scene.obj(bud)
    p0, R0 = np.asarray(o.pos, float), np.asarray(o.R, float)
    cl, ul, f, n = shape.geo(d)
    sg = 1.0 if side == "R" else -1.0                 # thumb -> index: toward the hand's own side when palm-down
    u = FH.rot_about(UP, math.radians(yaw_deg)) @ (sg * R0[:, 1] * (1.0 if R0[0, 1] > 0 else -1.0))
    fwd = FH.unit(np.cross(UP, u)) * sg               # horizontal, normal to the line, away from the body
    ph = math.radians(pitch_deg)
    f_w = math.cos(ph) * fwd - math.sin(ph) * UP
    Rg = FH.frame(ul, u, f, f_w)
    ct = p0 + R0 @ (HEAD_C + np.array([-back_mm * 1e-3, 0.0, up_mm * 1e-3]))
    return Pose(ct - Rg @ cl, Rg), p0, R0


def probe_side(ctx):
    """S9L_PROBE=3: the side-by-side tip pinch on each lying bud (hand pitch x lean) and the stem-down pose over its
    well (the same grasp turned 90 deg about the bud's width axis): IK errors, tightest joints."""
    LT = SL.lean_targets(ctx, float(ENV("S9L_LEAN", "20")))
    print("PROBE lean", {n: round(math.degrees(v), 1) for n, v in LT.items()})
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    print("SHOULDER0", np.round(k.shoulder("R"), 3).tolist())
    k.set_commanded(LT); k._fk()
    print("SHOULDER lean", np.round(k.shoulder("R"), 3).tolist())
    k.sync(ctx.obs["mj_qpos"])
    for side, bud in (("L", "bud_L"), ("R", "bud_R"))[:int(ENV("S9L_SIDES", "2"))]:
        shape = SideShape.of(ctx, side)
        print("SHAPE", side, "d_real", np.round(shape.d_real * 1e3, 1).tolist(), "x@31", [round(math.degrees(v)) for v in
              (shape.q(HEAD_W + TIP_R)[f"{side}_{n}"] for n in TV)], flush=True)
        ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
        d = HEAD_W + TIP_R
        qt = shape.q(d)
        for drop in [float(x) for x in ENV("S9L_DROP", "0.016").split(",")]:
            for pitch in [float(x) for x in ENV("S9L_PITCH", "45,60,75").split(",")]:
                for yaw in [float(x) for x in ENV("S9L_YAW", "0").split(",")]:
                    Pg, p0, R0 = bud_grasp(ctx, side, bud, shape, d, pitch)
                    pg_, Rg_ = well_goal(ctx, side, drop, yaw * (1 if side == "R" else -1))
                    dR = Rg_ @ R0.T
                    Pl = Pose(Pg.p + UP * 0.05, Pg.R)
                    Pw = Pose(pg_ + dR @ (Pg.p - p0), dR @ Pg.R)
                    s1 = FH.solve(ctx, side, Pg, qt, ko, seed=dict(LT), iters=200, restarts=True)
                    if 0: print("   after solve: wrist", np.round(k.wrist(side).p, 3).tolist(), "goal", np.round(Pg.p, 3).tolist(),
                          "shoulder", np.round(k.shoulder(side), 3).tolist(), "targets", {n: round(math.degrees(v)) for n, v in s1.targets.items() if not any(f in n for f in FH.FINGERS)})
                    q1 = FH.arm_q(s1, side, qt)
                    s2 = FH.solve(ctx, side, Pl, qt, ko, seed=q1, iters=100, restarts=False)
                    q2 = FH.arm_q(s2, side, qt)
                    s3 = FH.solve(ctx, side, Pw, qt, ko, seed=q2, iters=200, restarts=False)
                    s3b = FH.solve(ctx, side, Pw, qt, ko, seed=dict(LT), iters=200, restarts=True)
                    q3 = FH.arm_q(s3b, side, qt)
                    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(q1); k._fk()
                    if 0: print("   grasp: shoulder", np.round(k.shoulder(side), 3).tolist(), "wrist", np.round(k.wrist(side).p, 3).tolist(),
                          "trunk", {n: round(math.degrees(v), 1) for n, v in q1.items() if "Spine" in n or "Chest" in n})
                    k.sync(ctx.obs["mj_qpos"])
                    mg = sorted(s3b.margins.items(), key=lambda kv: kv[1])[:3]
                    print(f"  drop {drop} pitch {pitch:.0f} yaw {yaw:.0f} grasp {summ(s1)} lift {summ(s2)} well(warm) {summ(s3)} "
                          f"well(restart) {summ(s3b)} wristW {np.round(Pw.p, 3).tolist()} | G {jdeg(q1, side)} | W {jdeg(q3, side)} | "
                          f"{[(a, round(b, 1)) for a, b in mg]}", flush=True)


def probe_model(ctx):
    """S9L_PROBE=4: contact parameters of the private kinematic copy's fingertip / bud / case geoms (model constants)."""
    import mujoco
    m = ctx.kin.m
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if any(t in b for t in ("RightHandThumb3", "RightHandIndex4", "RightHandIndex3", "bud_R", "case")):
            print("GEOM", b, gn, "type", int(m.geom_type[g]), "size", np.round(m.geom_size[g], 4).tolist(), "condim", int(m.geom_condim[g]),
                  "fric", np.round(m.geom_friction[g], 4).tolist(), "con", int(m.geom_contype[g]), int(m.geom_conaffinity[g]),
                  "prio", int(m.geom_priority[g]), "pos", np.round(m.geom_pos[g], 4).tolist(), flush=True)
    print("OPT cone", int(m.opt.cone), "impratio", float(m.opt.impratio), "noslip", int(m.opt.noslip_iterations))


def probe_grasp(ctx):
    """S9L_PROBE=5: the bud grasp alone: lean x pitch x pickup yaw (hand heading turned inward) -> IK error, joints, margins;
    with S9L_TRUNK=1 the trunk is solved too (lean = its start)."""
    k = ctx.kin
    side, bud = "L", "bud_L"
    shape = SideShape.of(ctx, side)
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    d = HEAD_W + TIP_R
    qt = shape.q(d)
    tr = bool(int(ENV("S9L_TRUNK", "0")))
    for lean in [float(x) for x in ENV("S9L_LEANS", "30,36").split(",")]:
        LT = SL.lean_targets(ctx, lean)
        for pitch in [float(x) for x in ENV("S9L_PITCHS", "55,70,85").split(",")]:
            for yaw in [float(x) for x in ENV("S9L_GYAW", "0,15,30").split(",")]:
                Pg, p0, R0 = bud_grasp(ctx, side, bud, shape, d, pitch, yaw_deg=-yaw)
                s1 = FH.solve(ctx, side, Pg, qt, ko, seed=dict(LT), iters=200, restarts=True, trunk=tr)
                q1 = FH.arm_q(s1, side, qt)
                sh = np.round(k.shoulder(side), 3).tolist()
                el = np.round(k.body_pose("LeftForeArm").p, 3).tolist()
                mg = sorted(s1.margins.items(), key=lambda kv: kv[1])[:4]
                trk = {n: round(math.degrees(v)) for n, v in s1.targets.items() if "Spine" in n or "Chest" in n}
                print(f"GRASP lean {lean:.0f} pitch {pitch:.0f} gyaw {yaw:.0f} err {summ(s1)} wrist {np.round(Pg.p, 3).tolist()} sh {sh} elbow {el} | "
                      f"{jdeg(q1, side)} | {[(a, round(b, 1)) for a, b in mg]} {trk}", flush=True)


def probe_bud(ctx):
    """S9L_PROBE=1: each bud's tip pinch at rest (thumb side x tilt), the lift and the stem-down pose over its well."""
    tz = float(ctx.info["constants"]["table"]["z_top"])
    LT = SL.lean_targets(ctx, float(ENV("S9L_LEAN", "20")))
    print("PROBE lean", {n: round(math.degrees(v), 1) for n, v in LT.items()})
    for side, bud in (("L", "bud_L"), ("R", "bud_R"))[:int(ENV("S9L_SIDES", "2"))]:
        shape = PP.PinchShape.of(ctx, side, tip=True)
        ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
        o = ctx.scene.obj(bud)
        p0, R0 = np.asarray(o.pos, float), np.asarray(o.R, float)
        wc = w_for_tip_dist(ctx, shape, side, HEAD_W + TIP_R)
        qt = shape.q(wc, 1)
        cl, ul, dl, dist = tip_geo(ctx, side, qt)
        ct = p0 + R0 @ HEAD_C
        print(f"PROBE {bud} p0 {np.round(p0, 4).tolist()} head_c {np.round(ct, 4).tolist()} wc {wc:.4f} tipdist {dist * 1e3:.1f} "
              f"ul.dl {float(ul @ dl):.2f}", flush=True)
        for drop in [float(x) for x in ENV("S9L_DROP", "0.016").split(",")]:
            pg_, Rg_ = well_goal(ctx, side, drop)
            dR = Rg_ @ R0.T
            for sign in (-1.0, 1.0):
                for th in [float(x) for x in ENV("S9L_TH", "-40,-20,0,20,40").split(",")]:
                    u = sign * R0[:, 1]
                    d_w = FH.rot_about(R0[:, 1], math.radians(th)) @ np.array([0.0, 0.0, -1.0])
                    Rg = FH.frame(ul, u, dl, d_w)
                    Pg = Pose(ct - Rg @ cl, Rg)
                    Pl = Pose(Pg.p + UP * 0.06, Rg)
                    Pw = Pose(pg_ + dR @ (Pg.p - p0), dR @ Rg)
                    s1 = FH.solve(ctx, side, Pg, qt, ko, seed=dict(LT), iters=200, restarts=True)
                    if 0: print("   after solve: wrist", np.round(k.wrist(side).p, 3).tolist(), "goal", np.round(Pg.p, 3).tolist(),
                          "shoulder", np.round(k.shoulder(side), 3).tolist(), "targets", {n: round(math.degrees(v)) for n, v in s1.targets.items() if not any(f in n for f in FH.FINGERS)})
                    q1 = FH.arm_q(s1, side, qt)
                    s2 = FH.solve(ctx, side, Pl, qt, ko, seed=q1, iters=100, restarts=False)
                    s3 = FH.solve(ctx, side, Pw, qt, ko, seed=FH.arm_q(s2, side, qt), iters=200, restarts=False)
                    s3b = FH.solve(ctx, side, Pw, qt, ko, seed=dict(LT), iters=200, restarts=True)
                    q3 = FH.arm_q(s3b, side, qt)
                    mg = sorted(s3b.margins.items(), key=lambda kv: kv[1])[:3]
                    print(f"  drop {drop} sign {sign:+.0f} th {th:5.1f} grasp {summ(s1)} lift {summ(s2)} well(warm) {summ(s3)} "
                          f"well(restart) {summ(s3b)} | G {jdeg(q1, side)} | W {jdeg(q3, side)} | {[(a, round(b, 1)) for a, b in mg]}",
                          flush=True)




# ---- stage constants (EB_* env knobs are dev-only) ----
LEAN = float(ENV("EB_LEAN", "28"))         # deg: one held seated lean
PITCH = float(ENV("EB_PITCH", "60"))       # deg: the hand's long axis below the horizontal at the pinch (kept to the well)
GYAW = float(ENV("EB_GYAW", "15"))         # deg: heading turned inward at the pinch
WYAW = float(ENV("EB_WYAW", "45"))         # deg: heading turned inward over the well (p5: 0 / 15 -> 105 / 51 mm)
DROP = float(ENV("EB_DROP", "0.016"))      # m: stem tip over the well floor at the let-go
D_OPEN, D_CLOSE = 0.012, float(ENV("EB_DC", "0.007"))
E_GRIP = float(ENV("EB_EG", "0.35"))
ARC = [float(a) for a in ENV("EB_ARC", "30,60,88").split(",")]   # deg: pivot angles of the bud about its stem tip
ARC_R = float(ENV("EB_ARCR", "0.0"))       # m: arc radius shortened by this (keeps the tip pressed on the table)
LIFT = float(ENV("EB_LIFT", "0.04"))
STAGE = ENV("EB_STAGE", "well")
OUT_BACK, OUT_UP = (-0.10, 0.01), (-0.07, 0.07)
T_REACH, T_CLOSE = 2.4, 0.5
T_LEAN0, T_LEAN = 0.9, 1.5


def efforts(side, e):
    return {f"{side}_{f}": e for f in FH.FINGERS}


def flag(key):
    return lambda ctx: bool(ctx.blackboard.get(key))
class SetFlag(Skill):
    name = "flag"

    def __init__(self, key):
        self.key, self.claims, self.timeout_s = key, (), 1.0

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return Status.DONE


class BudMark(Skill):
    """Diag: mark a bud's pose (height over the table mm, stem axis angle from straight down deg, stem tip in the case
    frame mm) and the hand's force on it."""
    name = "budmark"

    def __init__(self, bud, side, tag):
        self.bud, self.side, self.tag, self.claims, self.timeout_s = bud, side, tag, (), 1.0

    def start(self, ctx):
        o = ctx.scene.obj(self.bud)
        p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
        c, pc, Rc = case_geo(ctx)
        tip = Rc.T @ (p + R @ STEM_TIP - pc)
        hc = Rc.T @ (p + R @ HEAD_C - pc)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(-R[2, 0])))))
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        tp = k.fingertips(self.side)
        hw = p + R @ HEAD_C
        rel = [np.round(1e3 * (np.asarray(tp[i], float) - hw), 1).tolist() for i in (0, 1)]
        k.set_commanded(ctx.cmd.targets); k._fk()
        tc = k.fingertips(self.side)
        relc = [np.round(1e3 * (np.asarray(tc[i], float) - hw), 1).tolist() for i in (0, 1)]
        k.sync(ctx.obs["mj_qpos"])
        ctx.mark(skill="budmark", tag=self.tag, thumb_index_meas_mm=rel, thumb_index_cmd_mm=relc, head_z_mm=round(1e3 * (float((p + R @ HEAD_C)[2]) - 0.74), 1), axis_deg=round(ang, 1),
                 tip_case_mm=np.round(1e3 * tip, 1).tolist(), head_case_mm=np.round(1e3 * hc, 1).tolist(),
                 F=round(float(FH.link_force(ctx, self.side, self.bud)), 2), Fth=round(float(FH.link_force(ctx, self.side, self.bud, "thumb")), 2),
                 Fix=round(float(FH.link_force(ctx, self.side, self.bud, "index")), 2), t=round(ctx.t, 2),
                 tip_z_mm=round(1e3 * (float((p + R @ STEM_TIP)[2]) - 0.74), 1),
                 others=sorted({c["b"] if c["a"].startswith(("Left", "Right")) else c["a"] for c in ctx.obs["contacts"] if self.bud in (c["a"], c["b"]) and float(c["force"]) > 0.05}))

    def step(self, ctx):
        return Status.DONE


def out_knots(ctx, side, ko, LT):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    W = k.wrist(side)
    w0, R0 = np.asarray(W.p, float), np.asarray(W.R, float)
    tz = float(ctx.info["constants"]["table"]["z_top"])
    edge = float(min(y for x, y in ctx.info["constants"]["table"]["polygon"]))
    out, q = [], None
    for g in (np.array([w0[0], w0[1] + OUT_BACK[0], w0[2] + OUT_BACK[1]]), np.array([w0[0], edge + OUT_UP[0], tz + OUT_UP[1]])):
        s_ = FH.solve(ctx, side, Pose(g, R0), None, ko, seed=q, iters=80, restarts=False, w_rot=0.2)
        q = EP.arm_only(ctx, side, FH.arm_q(s_, side))
        out.append(q)
    return out




class BTS(TS.TipServo):
    """TipServo that starts from, and leaves, its measured bias on the blackboard (a fresh TipServo after a seek
    starts at bias 0, and with the lean held the hand then sits ~35 mm off: s1 measured (-21, -4, -33) mm)."""
    def __init__(self, *a, bias_key="bias", **kw):
        super().__init__(*a, **kw)
        self.bias_key = bias_key

    def start(self, ctx):
        FH.ArmDriver.of(ctx, self.side).claim(self)
        self.wps = self.wps_fn(ctx)
        self.hq = self.hq_fn(ctx) if callable(self.hq_fn) else dict(self.hq_fn)
        self.pt = np.asarray(self.pt_fn(ctx) if callable(self.pt_fn) else self.pt_fn, float)
        self.ko = self.ko_fn(ctx) if callable(self.ko_fn) else self.ko_fn
        self.i, self.nfix = 0, 0
        self.bias = np.array(ctx.blackboard.get(self.bias_key, np.zeros(3)), float)
        self.t_expected_end = ctx.t + sum(w.get("T", 0.6) for w in self.wps) + 1.0
        self._next(ctx)

    def step(self, ctx):
        s = super().step(ctx)
        if self.effort is not None and ENV("EB_HSTIFF"):     # keep the pinching hand stiff while the arm servos (it idles at 0.5)
            ctx.cmd.stiff(f"{self.side}_hand", float(ENV("EB_HSTIFF")))
        ctx.blackboard[self.bias_key] = self.bias.copy()
        return s


def bud_axes(ctx, bud):
    o = ctx.scene.obj(bud)
    p, R = np.asarray(o.pos, float), np.asarray(o.R, float)
    return p + R @ HEAD_C, p + R @ STEM_TIP, R


def arc_point(ctx, key, deg):
    """The head centre pivoted `deg` about the stem tip (both read from the bud at the arc's start, cached), about the
    horizontal axis normal to tip -> head: 90 deg = head straight above the tip (stem down)."""
    if key not in ctx.blackboard:
        h, t, R = bud_axes(ctx, key.split(":")[1])
        ctx.blackboard[key] = (h, t)
    h, t = ctx.blackboard[key]
    v = h - t
    ax = FH.unit(np.cross(v, UP))
    r = np.linalg.norm(v) - ARC_R
    return t + FH.rot_about(ax, math.radians(deg)) @ (FH.unit(v) * r)


def plan_bud(ctx, side, LT, after=None):
    """One bud, stage by stage: reach over it (joint path from the lap), servo the tips' midpoint onto the head centre,
    close the side-by-side tip pinch, pivot the bud about its stem tip on the table (hand orientation kept), lift."""
    bud, P = f"bud_{side}", f"{side}b"
    shape = SideShape.of(ctx, side)
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    d = HEAD_W + TIP_R
    qo, qc = shape.q(d + D_OPEN), shape.q(d - D_CLOSE)
    cl = shape.geo(d)[0]
    sg = 1.0 if side == "R" else -1.0
    Pg, p0, R0 = bud_grasp(ctx, side, bud, shape, d, PITCH, yaw_deg=sg * GYAW)
    Rg = Pg.R
    fw = Rg @ shape.f
    hc0 = p0 + R0 @ HEAD_C
    ppre = hc0 - 0.035 * fw + 0.015 * UP
    s1 = FH.solve(ctx, side, Pg, qo, ko, seed=dict(LT), iters=200, restarts=True)
    qg = FH.arm_q(s1, side, qo)
    s0 = FH.solve(ctx, side, Pose(ppre - Rg @ cl, Rg), qo, ko, seed=dict(qg, **LT), iters=100, restarts=False)
    qp = FH.arm_q(s0, side, qo)
    o1, o2 = out_knots(ctx, side, ko, LT)
    ctx.mark(skill="plan", side=side, ik={"pre": summ(s0), "grasp": summ(s1)}, grasp_deg=jdeg(qg, side))
    AO = lambda q: EP.arm_only(ctx, side, q)   # noqa: E731
    hand = lambda q, hq: dict(AO(q), **hq)     # noqa: E731
    E = efforts(side, E_GRIP)
    head = lambda c: bud_axes(c, bud)[0]       # noqa: E731
    wps_in = lambda c: [{"p": ppre, "R": Rg, "T": 0.6, "servo": 1, "seed": dict(AO(qp))},
                        {"p": head, "R": Rg, "T": 0.7, "servo": 2}]
    key = f"arc:{bud}"
    wps_arc = lambda c: ([{"p": (lambda c, a=a: arc_point(c, key, a)), "R": Rg, "T": 0.45, "servo": 0} for a in ARC]
                         + [{"p": (lambda c: arc_point(c, key, ARC[-1]) + LIFT * UP), "R": Rg, "T": 0.8, "servo": 1}])
    pw, Rw = well_goal(ctx, side, DROP, sg * (float(ENV("EB_WYAWR", str(WYAW))) if side == "R" else WYAW))
    dR = Rw @ R0.T
    Rh = dR @ Rg                                # the wrist over the well (the grasp turned with the bud)
    hcw = pw + Rw @ HEAD_C                      # the head centre at the let-go
    from hoigenbench.skills.motion import _exp, _rotvec
    Rmid = _exp(0.5 * _rotvec(Rh @ Rg.T)) @ Rg

    def held(c, goal):
        """hand-point target that puts the MEASURED head centre on `goal` (in-hand offset read now)."""
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        hp = np.asarray(W.p, float) + np.asarray(W.R, float) @ cl
        return np.asarray(goal(c) if callable(goal) else goal, float) + hp - head(c)
    lift0 = {}

    def lifted_pt(c):
        if "p" not in lift0:
            lift0["p"] = head(c).copy()
        return lift0["p"] + LIFT * UP
    wps_up = lambda c: [{"p": lambda c: held(c, lifted_pt), "R": Rg, "T": 0.8, "servo": 1}]
    qrel = shape.q(d + float(ENV("EB_RELOPEN", str(D_OPEN))))

    def wps_away(c):
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        hp = np.asarray(W.p, float) + np.asarray(W.R, float) @ cl
        return [{"p": hp + float(ENV("EB_AWAY")) * UP, "R": np.asarray(W.R, float), "T": float(ENV("EB_AWAYT", "0.7")), "servo": 0}]
    def wps_carry(c):
        hw, Rh_, Rm_ = hcw, Rh, Rmid
        if ENV("EB_DYNWELL"):                  # the case turns 10-25 deg while the lid opens: well goal from the case as it lies now
            pw_, Rw_ = well_goal(c, side, DROP, sg * (float(ENV("EB_WYAWR", str(WYAW))) if side == "R" else WYAW))
            Rh_ = (Rw_ @ R0.T) @ Rg
            hw = pw_ + Rw_ @ HEAD_C
            Rm_ = _exp(0.5 * _rotvec(Rh_ @ Rg.T)) @ Rg
        if side == "R" and ENV("EB_RHI"):      # over the open lid (stem tip above its top edge), then straight down into the well
            hi = float(ENV("EB_RHI"))
            mid = 0.5 * (lift0["p"] + hw); mid[2] = hw[2] + hi + float(ENV("EB_RMIDUP", "0.02"))
            return [{"p": lambda c: held(c, mid), "R": Rm_, "T": float(ENV("EB_RT1", "0.9")), "servo": 0},
                    {"p": lambda c: held(c, hw + hi * UP), "R": Rh_, "T": float(ENV("EB_RT2", "0.9")), "servo": 0},
                    {"p": lambda c: held(c, hw + 0.025 * UP), "R": Rh_, "T": 0.7, "servo": 2},
                    {"p": lambda c: held(c, hw), "R": Rh_, "T": 0.6, "servo": 1}]
        return [{"p": lambda c: held(c, 0.5 * (lift0["p"] + LIFT * UP + hw) + 0.03 * UP), "R": Rm_, "T": 0.9, "servo": 0},
                {"p": lambda c: held(c, hw + 0.025 * UP), "R": Rh_, "T": 0.9, "servo": 2},
                {"p": lambda c: held(c, hw), "R": Rh_, "T": 0.6, "servo": 1}]
    knots = [hand(qp, qo)] if (ENV("EB_DIRECT") and after) else [hand(o1, qo), hand(o2, qo), hand(qp, qo)]
    if side == "R" and ENV("EB_RLIFT") and side in FENCE:   # off the fence straight UP, then over the bud, then down to the pre-grasp
        qf, hqf, Pf = FENCE[side]
        lz = float(ENV("EB_RLIFT"))
        sa = FH.solve(ctx, side, Pose(np.asarray(Pf.p, float) + np.array([float(ENV("EB_RLX", "0")), float(ENV("EB_RLY", "0")), lz]), Pf.R), hqf, ko, seed=dict(qf, **LT), iters=150, restarts=False)
        qa = FH.arm_q(sa, side, hqf)
        sb_ = FH.solve(ctx, side, Pose(ppre - Rg @ cl + float(ENV("EB_RABOVE", "0.05")) * UP, Rg), qo, ko, seed=dict(qp, **LT), iters=150, restarts=False)
        qb_ = FH.arm_q(sb_, side, qo)
        ctx.mark(skill="plan", side=side, what="rreach", ik={"lift": summ(sa), "above": summ(sb_)})
        knots = [dict(AO(qa), **hqf), hand(qb_, qo), hand(qp, qo)]
        if ENV("EB_RAFTER") == "fence":
            after = "Rfence_hold"
    st = [
        Step(f"{P}_reach", FH.JointPath(side, knots, float(ENV("EB_RTREACH", str(T_REACH))) if side == "R" else T_REACH, name="reach",
                                        stiff={f"{side}_arm": 1.0}), lane=side, after=after),
        Step(f"{P}_seek", BTS(side, wps_in, cl, qo, ko=ko, tol_mm=2.0, bias_key=(f"bias_{side}b" if ENV("EB_BUDBIAS") else f"bias_{side}")), lane=side, after=f"{P}_reach"),
        Step(f"{P}_m0", BudMark(bud, side, "reached"), lane=side, after=f"{P}_seek"),
        Step(f"{P}_close", FH.HandTo(side, qc, T_CLOSE, efforts=E, name="close", stiff=(float(ENV("EB_HSTIFF")) if ENV("EB_HSTIFF") else None)), lane=side, after=f"{P}_m0"),
        Step(f"{P}_m1", BudMark(bud, side, "closed"), lane=side, after=f"{P}_close"),
    ]
    last = f"{P}_m1"
    if STAGE == "well":
        st += [Step(f"{P}_up", BTS(side, wps_up, cl, qc, ko=None, tol_mm=3.0, effort=E_GRIP, bias_key=(f"bias_{side}b" if ENV("EB_BUDBIAS") else f"bias_{side}")), lane=side, after=last),
               Step(f"{P}_m2", BudMark(bud, side, "lifted"), lane=side, after=f"{P}_up"),
               Step(f"{P}_carry", BTS(side, wps_carry, cl, qc, ko=None, tol_mm=2.0, effort=E_GRIP, bias_key=(f"bias_{side}b" if ENV("EB_BUDBIAS") else f"bias_{side}")), lane=side, after=f"{P}_m2"),
               Step(f"{P}_m3", BudMark(bud, side, "over_well"), lane=side, after=f"{P}_carry"),
               Step(f"{P}_open", FH.HandTo(side, qrel, 0.35, efforts=efforts(side, 0.3), name="open"), lane=side, after=f"{P}_m3"),
               Step(f"{P}_wait", Rest(float(ENV("EB_RELWAIT", "0.6"))), lane=side, after=f"{P}_open"),
               Step(f"{P}_m4", BudMark(bud, side, "released"), lane=side, after=f"{P}_wait")]
        last = f"{P}_m4"
        if ENV("EB_AWAY") and not (side == "R" and ENV("EB_KNOAWAY")):   # the close's own lift replaces R's away
            st += [Step(f"{P}_away", BTS(side, wps_away, cl, qrel, ko=None, tol_mm=4.0, bias_key=(f"bias_{side}b" if ENV("EB_BUDBIAS") else f"bias_{side}")), lane=side, after=last)]
            last = f"{P}_away"
        st += [Step(f"{P}_fl", SetFlag(f"{P}_done"), lane="F" + side, after=last)]
    if STAGE == "lift":
        st += [Step(f"{P}_arc", BTS(side, wps_arc, cl, qc, ko=None, tol_mm=3.0, effort=E_GRIP, bias_key=(f"bias_{side}b" if ENV("EB_BUDBIAS") else f"bias_{side}")), lane=side, after=last),
               Step(f"{P}_m2", BudMark(bud, side, "lifted"), lane=side, after=f"{P}_arc"),
               Step(f"{P}_hold", FH.HandTo(side, qc, 1.0, efforts=E, name="hold"), lane=side, after=f"{P}_m2"),
               Step(f"{P}_m3", BudMark(bud, side, "held"), lane=side, after=f"{P}_hold")]
        last = f"{P}_m3"
    return st, last


def probe_turn(ctx):
    """EB_PROBE=1: pick (side-by-side pinch, pitch P) and place (the same grasp turned 90 deg about the pinch line, bud
    stem-down over its well, stem tip EB_DROP over the floor) IK on a held lean: errors and the main joints."""
    side, bud = ENV("EB_SIDE", "L"), f"bud_{ENV('EB_SIDE', 'L')}"
    shape = SideShape.of(ctx, side)
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    d = HEAD_W + TIP_R
    qo, qc = shape.q(d + D_OPEN), shape.q(d - D_CLOSE)
    sg = 1.0 if side == "R" else -1.0
    for lean in [float(x) for x in ENV("EB_LEANS", "20,28").split(",")]:
        LT = SL.lean_targets(ctx, lean)
        for pitch in [float(x) for x in ENV("EB_PITCHS", "75,85,92").split(",")]:
          for gy in [float(x) for x in ENV("EB_GYAWS", str(GYAW)).split(",")]:
            for wy in [float(x) for x in ENV("EB_WYAWS", "0,30").split(",")]:
                Pg, p0, R0 = bud_grasp(ctx, side, bud, shape, d, pitch, yaw_deg=sg * gy)
                s1 = FH.solve(ctx, side, Pg, qo, ko, seed=dict(LT), iters=200, restarts=True)
                q1 = FH.arm_q(s1, side, qo)
                pw, Rw = well_goal(ctx, side, float(ENV("EB_DROP", "0.014")), sg * wy)
                dR = Rw @ R0.T
                Pw = Pose(pw + dR @ (Pg.p - p0), dR @ Pg.R)
                s2 = FH.solve(ctx, side, Pw, qc, ko, seed=dict(q1, **LT), iters=200, restarts=True)
                q2 = FH.arm_q(s2, side, qc)
                print(f"TURN lean {lean:.0f} pitch {pitch:.0f} gyaw {gy:.0f} wyaw {wy:.0f} pick {summ(s1)} [{jdeg(q1, side)}] place {summ(s2)} wz {Pw.p[2]-0.74:.3f} [{jdeg(q2, side)}]", flush=True)


# ---- the lid (L index fingertip; pill_organizer's lid_open pattern) ----
POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},   # noqa: E731
                   f"{s}_index_mcp_flex": 0.7, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.5, f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.9, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.5}
LPITCH, LYAW = float(ENV("EB_LPITCH", "70")), float(ENV("EB_LYAW", "-45"))   # task v2: LYAW -30 -> -45 = the case's new yaw (finger square to the tab); scene coordinate only
L_TAB_Y, L_TAB_Z = 0.029, 0.011            # tab's outer edge in front of the hinge line; tab's underside over the hinge line
L_IN = (float(ENV("EB_LINY", "-0.023")), float(ENV("EB_LINZ", "-0.0055")))    # pad centre under the front skirt's edge (lid frame y, z)
L_ARC = [float(a) for a in ENV("EB_LARC", "30,55,80,103").split(",")]
L_PRESS = (float(ENV("EB_LPY", "-0.006")), float(ENV("EB_LPZ", "0.007")), float(ENV("EB_LPD", "0.003")))


def lid_deg(c):
    return math.degrees(float(c.obs["extra"]["case_q"]))


def lid_geo(ctx, side="L", pitch=None, yaw=None):
    """(hand posture, pad centre in the wrist frame, wrist R, P(y, z, x) = point in the hinge-line frame (case axes))."""
    from _lib import palmpress as PM
    S = FH.SIDE_NAME[side]
    hq = POINT(side)
    _, n_loc, _ = PM.heel_local(ctx, side, hq)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side); WR, Wp = np.asarray(W.R, float), np.asarray(W.p, float)
    tip = WR.T @ (k.fingertips(side)[1] - Wp)
    f_loc = FH.unit(WR.T @ (np.asarray(k.fingertips(side)[1], float) - np.asarray(k.body_pose(f"{S}HandIndex3").p, float)))
    k.sync(ctx.obs["mj_qpos"])
    pitch = LPITCH if pitch is None else pitch
    yaw = LYAW if yaw is None else yaw
    a, b = math.radians(pitch), math.radians(yaw if side == "L" else -yaw)
    Rz = FH.rot_about(UP, b)
    Rw = FH.frame(f_loc, Rz @ np.array([0, math.cos(a), -math.sin(a)]), n_loc, Rz @ np.array([0, -math.sin(a), -math.cos(a)]))
    c, pc, Rc = case_geo(ctx)
    hinge = pc + Rc @ np.asarray(c["joint"]["pivot_local"], float)
    return hq, tip - 0.007 * f_loc, Rw, (lambda y, z, x=0.0: hinge + Rc @ np.array([x, y, z]))


def lid_pt(th_deg, y, z):
    """Lid-frame point (y, z) at lid angle th, in the hinge-line frame (y, z)."""
    t = math.radians(th_deg)
    return y * math.cos(t) + z * math.sin(t), -y * math.sin(t) + z * math.cos(t)


class LidMark(Skill):
    name = "lidmark"

    def __init__(self, side, tag):
        self.side, self.tag, self.claims, self.timeout_s = side, tag, (), 1.0

    def start(self, ctx):
        c, pc, Rc = case_geo(ctx)
        ctx.mark(skill="lidmark", tag=self.tag, t=round(ctx.t, 2), lid_deg=round(lid_deg(ctx), 1),
                 F_lid=round(float(FH.link_force(ctx, self.side, "case_lid")), 2), F_case=round(float(FH.link_force(ctx, self.side, "case")), 2),
                 case_mm=np.round(1e3 * pc, 1).tolist(), case_tilt=round(math.degrees(math.acos(min(1.0, float(Rc[2, 2])))), 1))

    def step(self, ctx):
        return Status.DONE


class LidWatch(Skill):
    """Diag (lane W): peak hand-lid force and the lid angle, marked every 0.25 s while flag unset."""
    name = "lidwatch"

    def __init__(self, side, until):
        self.side, self.until, self.claims, self.timeout_s = side, until, (), 60.0

    def start(self, ctx):
        self.t0, self.pk = ctx.t, 0.0

    def step(self, ctx):
        self.pk = max(self.pk, float(FH.link_force(ctx, self.side, "case_lid")))
        self.pr = max(getattr(self, "pr", 0.0), float(FH.link_force(ctx, "R", "case")) + float(FH.link_force(ctx, "R", "case_lid")))
        if ctx.t - self.t0 >= 0.25:
            c, pc, Rc = case_geo(ctx)
            ctx.mark(skill="lidmark", tag="w", t=round(ctx.t, 2), lid_deg=round(lid_deg(ctx), 1), Fpk=round(self.pk, 2), FR=round(self.pr, 2),
                     yaw=round(math.degrees(math.atan2(Rc[1, 0], Rc[0, 0])), 1),
                     case_mm=np.round(1e3 * pc, 1).tolist(), tilt=round(math.degrees(math.acos(min(1.0, float(Rc[2, 2])))), 1))
            self.t0, self.pk, self.pr = ctx.t, 0.0, 0.0
        return Status.DONE if self.until(ctx) else Status.RUNNING


H_X, H_Z, H_PITCH, H_YAW = float(ENV("EB_HX", "0.024")), float(ENV("EB_HZ", "0.012")), float(ENV("EB_HPITCH", "30")), float(ENV("EB_HYAW", "0"))
H_DC, H_EG = float(ENV("EB_HDC", "0.006")), float(ENV("EB_HEG", "0.35"))
H_ROLL = float(ENV("EB_HROLL", "15"))
H_OUT, H_OPEN = float(ENV("EB_HOUT", "0.045")), float(ENV("EB_HOPEN", "0.014"))


def plan_hold(ctx, side, LT):
    """The other hand holds the case's base by its end: side-by-side tip pinch across the base's depth (thumb on the
    front wall, index on the back wall, 12 mm over the table: under the open lid's reach). The hand comes in from the
    case's end at table height (from above it landed on the lid), fixes its error at the stand-off, slides in."""
    shape = SideShape.of(ctx, side)
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    c, pc, Rc = case_geo(ctx)
    d = float(c["params"]["depth"]) + TIP_R
    qo, qc = shape.q(d + H_OPEN), shape.q(d - H_DC)
    Pg, ct, Rg, cl = hold_pose(ctx, side, shape, d, H_PITCH, H_YAW)
    Pp, cp = hold_pose(ctx, side, shape, d, H_PITCH, H_YAW, out=H_OUT, up=0.004)[:2]
    s1 = FH.solve(ctx, side, Pg, qo, ko, seed=dict(LT), iters=200, restarts=True)
    qg = FH.arm_q(s1, side, qo)
    s0 = FH.solve(ctx, side, Pp, qo, ko, seed=dict(qg, **LT), iters=100, restarts=False)
    qp = FH.arm_q(s0, side, qo)
    ctx.mark(skill="plan", what="hold", ik={"pre": summ(s0), "grasp": summ(s1)}, grasp_deg=jdeg(qg, side))
    o1, o2 = out_knots(ctx, side, ko, LT)
    AO = lambda q: EP.arm_only(ctx, side, q)   # noqa: E731
    wps = lambda c_: [{"p": cp, "R": Rg, "T": 0.4, "servo": 2, "seed": dict(AO(qp)), "restart": False},   # noqa: E731
                      {"p": ct, "R": Rg, "T": 0.6, "seed": dict(AO(qg)), "restart": False}]
    P_ = f"{side}hold"
    st = [Step(f"{P_}_reach", FH.JointPath(side, [dict(AO(o1), **qo), dict(AO(o2), **qo), dict(AO(qp), **qo)], T_REACH, name="reach",
                                           stiff={f"{side}_arm": 1.0}), lane=side),
          Step(f"{P_}_seek", BTS(side, wps, cl, qo, ko=ko, tol_mm=2.0, bias_key=f"bias_{side}"), lane=side, after=f"{P_}_reach"),
          Step(f"{P_}_m0", LidMark(side, "atcase"), lane=side, after=f"{P_}_seek"),
          Step(f"{P_}_close", FH.HandTo(side, qc, T_CLOSE, efforts=efforts(side, H_EG), name="close"), lane=side, after=f"{P_}_m0"),
          Step(f"{P_}_m", LidMark(side, "held"), lane=side, after=f"{P_}_close"),
          Step(f"{P_}_f", SetFlag("case_held"), lane=side, after=f"{P_}_m")]
    return st, "case_held"


def hold_pose(ctx, side, shape, d, pitch, yaw, x=None, z=None, out=0.0, up=0.0):
    """Wrist pose of the case-hold pinch: pinch line = the base's depth axis turned `yaw` deg about the vertical (the hand's
    heading turns with it), long axis `pitch` below the horizontal, tips' midpoint at the base's end (+ out m along the
    hand's backward horizontal, + up m)."""
    c, pc, Rc = case_geo(ctx)
    sg = 1.0 if side == "R" else -1.0
    cl, ul, f, n = shape.geo(d)
    Rz = FH.rot_about(UP, math.radians(-sg * yaw))
    u, fwd = Rz @ Rc[:, 1], Rz @ (-sg * Rc[:, 0])
    ro = math.radians(H_ROLL)                                # index tip lower than the thumb tip (hand supinated by H_ROLL): the index's
    u = math.cos(ro) * u - math.sin(ro) * UP                 # middle phalanx otherwise leans over the lid's back edge (clearance check: 1-6 mm, pushed the case 21 mm)
    ph = math.radians(pitch)
    Rg = FH.frame(ul, u, f, math.cos(ph) * fwd - math.sin(ph) * UP)
    ct = pc + Rc @ np.array([sg * (H_X if x is None else x), 0.0, H_Z if z is None else z]) - out * fwd + up * UP
    return Pose(ct - Rg @ cl, Rg), ct, Rg, cl


def probe_hold(ctx):
    """EB_PROBE=2: the case-hold pinch over hand pitch x pinch-line yaw x lean: IK error and joints."""
    side = ENV("EB_SIDE", "R")
    shape = SideShape.of(ctx, side)
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    c, pc, Rc = case_geo(ctx)
    d = float(c["params"]["depth"]) + TIP_R
    qo = shape.q(d + 0.014)
    k = ctx.kin
    for n in ("forearm_pron", "shoulder_rot", "wrist_flex", "wrist_dev", "shoulder_abd"):
        j = k.index.get(f"{side}_{n}")
        print(f"RANGE {n} {math.degrees(max(k.jlo[j], k.alo[j])):.0f} {math.degrees(min(k.jhi[j], k.ahi[j])):.0f}", flush=True)
    for lean in [float(x) for x in ENV("EB_LEANS", "28").split(",")]:
        LT = SL.lean_targets(ctx, lean)
        for pitch in [float(x) for x in ENV("EB_PITCHS", "60,75,90").split(",")]:
            for yaw in [float(x) for x in ENV("EB_HYAWS", "-30,0,30").split(",")]:
                for jc in [float(x) for x in ENV("EB_JCS", "1").split(",")]:
                    P, ct, Rg, cl = hold_pose(ctx, side, shape, d, pitch, yaw)
                    kw = {"joint_cost": {"clav_elev": 20.0, "clav_prot": 20.0, "forearm_pron": jc, "_relax": 1.0}} if jc != 1 else {}
                    s1 = FH.solve(ctx, side, P, qo, ko, seed=dict(LT), iters=200, restarts=True, **kw)
                    P2 = hold_pose(ctx, side, shape, d, pitch, yaw, out=0.045)[0]
                    s2 = FH.solve(ctx, side, P2, qo, ko, seed=dict(FH.arm_q(s1, side, qo), **LT), iters=100, restarts=False, **kw)
                    print(f"HOLD lean {lean:.0f} pitch {pitch:.0f} yaw {yaw:.0f} jc {jc:.0f} ik {summ(s1)} pre {summ(s2)} [{jdeg(FH.arm_q(s1, side, qo), side)}]", flush=True)


def plan_lid(ctx, side, LT, after=None):
    """Lid open by the index fingertip: under the 3 mm tab, up ~30 deg, in under the front skirt's edge, along the arc to
    ~103 deg (hinge friction holds it), then a press DOWN into the open lid's hollow on its back skirt (it lies behind
    the hinge line: the push goes to the 110-deg stop and down into the table, the case is not pushed back)."""
    S = {}
    ko = FH.keep_outs(ctx, side)
    o1, o2 = out_knots(ctx, side, ko, LT)
    AO = lambda q: EP.arm_only(ctx, side, q)   # noqa: E731
    hq = POINT(side)

    def geo(c):
        if "g" not in S:
            S["g"] = lid_geo(c, side)
        return S["g"]

    def wps_open(c):
        S.pop("g", None)                       # the case as it lies AFTER the hold has landed (it moves 2-5 mm)
        hq_, tipc, Rw, P0_ = geo(c)
        TX = float(ENV("EB_TABX", "0"))        # lift at the tab's right part (nearer the fence: less yaw lever)
        P = lambda y, z: P0_(y, z, TX)         # noqa: E731
        w = [{"p": P(-L_TAB_Y - 0.022, L_TAB_Z + 0.02), "R": Rw, "T": 0.5, "servo": 1, "seed": dict(AO(qpre)), "restart": False},
             {"p": P(-L_TAB_Y - 0.012, L_TAB_Z - 0.009), "R": Rw, "T": 0.5, "servo": 2},
             {"p": P(-L_TAB_Y - 0.005, L_TAB_Z - 0.009), "R": Rw, "T": 0.3},
             {"p": P(-L_TAB_Y - 0.005, L_TAB_Z + 0.006), "R": Rw, "T": 0.35},
             {"p": P(*lid_pt(L_ARC[0], -L_TAB_Y - 0.004, L_TAB_Z - 0.006)), "R": Rw, "T": 0.4}]
        if ENV("EB_TABARC"):
            w = w[:3]
        for th in L_ARC:
            if ENV("EB_TABARC"):               # stay under the tab along the whole arc (the hand-over to the skirt's edge dropped the lid and jammed the case 1.2 N)
                w.append({"p": P(*lid_pt(th, -L_TAB_Y - float(ENV("EB_TABIN", "0.004")), L_TAB_Z - float(ENV("EB_TABDN", "0.006")))), "R": Rw, "T": float(ENV("EB_TABT", "0.3"))})
            else:
                w.append({"p": P(*lid_pt(th, *L_IN)), "R": Rw, "T": 0.4})
        return w

    def wps_hollow(c):
        """Past ~50 deg the tip loses the tab (it ends above / behind the free edge, g19); go under the front skirt's
        free edge into the lid's hollow and push its inner top plate along the arc to ~100 deg (the lid at 55-60 deg
        leaned over the left well and pushed the carried bud 15 mm forward, g31)."""
        hq_, tipc, Rw, P0_ = geo(c)
        TX = float(ENV("EB_TABX", "0"))
        P = lambda y, z: P0_(y, z, TX)         # noqa: E731
        th0 = lid_deg(c)
        hy, hz = float(ENV("EB_HOLY", "-0.017")), float(ENV("EB_HOLZ", "0.005"))
        w = [{"p": P(*lid_pt(th0, -L_TAB_Y - 0.008, -0.004)), "R": Rw, "T": 0.3},
             {"p": P(*lid_pt(th0, -0.031, -0.011)), "R": Rw, "T": 0.3},
             {"p": P(*lid_pt(th0, hy, -0.011)), "R": Rw, "T": 0.35},
             {"p": P(*lid_pt(th0, hy, hz)), "R": Rw, "T": 0.3}]
        for th in [float(a) for a in ENV("EB_HOLARC", "65,80,95,105").split(",")]:
            if th > th0 + 3:
                w.append({"p": P(*lid_pt(th, hy, hz)), "R": Rw, "T": 0.35})
        return w

    def wps_press(c):
        hq_, tipc, Rw, P = geo(c)
        if ENV("EB_NOPRESS"):                  # E1's 0.5 N touch already comes during the arc (g17 / g18); the press knocked the case over
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist(side)
            now = np.asarray(W.p, float) + np.asarray(W.R, float) @ tipc
            _, pc_, Rc_ = case_geo(c)
            back = -Rc_[:, 1]                  # toward the subject (away from the lid's face)
            if ENV("EB_HOLLOW"):               # tip inside the open lid's hollow (lid ~95-105 deg): straight toward the subject, then down-front
                return [{"p": now + 0.02 * back, "R": Rw, "T": 0.35},
                        {"p": now + 0.05 * back - 0.01 * UP, "R": Rw, "T": 0.4}]
            return [{"p": now + 0.004 * back + 0.014 * UP, "R": Rw, "T": 0.35},     # g19: the tip ends above / behind the lid's free edge:
                    {"p": now + 0.025 * back + 0.024 * UP, "R": Rw, "T": 0.4},      # up first, then toward the subject over it
                    {"p": now + 0.05 * back + 0.03 * UP, "R": Rw, "T": 0.4}]
        th = lid_deg(c)
        y0, z0 = lid_pt(th, L_IN[0], L_IN[1] - 0.012)       # off the skirt's edge, along the lid's inward normal
        yp, zp = lid_pt(th, L_PRESS[0], L_PRESS[1])
        return [{"p": P(y0, z0), "R": Rw, "T": 0.3},
                {"p": P(yp - 0.004, zp + 0.022), "R": Rw, "T": 0.5, "servo": 1},
                {"p": P(yp, zp + 0.004), "R": Rw, "T": 0.4, "servo": 1},
                {"p": P(yp, zp - L_PRESS[2] - 0.004), "R": Rw, "T": 0.4},
                {"p": P(yp - 0.004, zp + 0.03), "R": Rw, "T": 0.4},
                {"p": P(-0.02, 0.09), "R": Rw, "T": 0.5}]
    P_ = f"{side}lid"
    pt = lambda c: geo(c)[1]                   # noqa: E731
    _, tipc0, Rw0, P0 = geo(ctx)
    s0 = FH.solve(ctx, side, Pose(P0(-L_TAB_Y - 0.022, L_TAB_Z + 0.02) - Rw0 @ tipc0, Rw0), hq, ko, seed=dict(LT), iters=200, restarts=True)
    qpre = FH.arm_q(s0, side, hq)
    s1 = FH.solve(ctx, side, Pose(P0(*lid_pt(L_ARC[-1], *L_IN)) - Rw0 @ tipc0, Rw0), hq, ko, seed=dict(qpre, **LT), iters=200, restarts=False)
    ctx.mark(skill="plan", what="lid", ik={"pre": summ(s0), "arc_end": summ(s1)}, pre_deg=jdeg(qpre, side), end_deg=jdeg(FH.arm_q(s1, side, hq), side))
    st = [Step(f"{P_}_reach", FH.JointPath(side, [dict(AO(o1), **hq), dict(AO(o2), **hq), dict(AO(qpre), **hq)], T_REACH, name="reach", stiff={f"{side}_arm": 1.0}), lane=side),
          Step(f"{P_}_open", BTS(side, wps_open, pt, hq, ko=ko, tol_mm=2.5, bias_key=f"bias_{side}"), lane=side, after=f"{P_}_reach", when=(flag(after) if after else None)),
          Step(f"{P_}_hol", (BTS(side, wps_hollow, pt, hq, ko=ko, tol_mm=2.5, bias_key=f"bias_{side}") if ENV("EB_HOLLOW") else Rest(0.0)),
               lane=side, after=f"{P_}_open"),
          Step(f"{P_}_m0", LidMark(side, "opened"), lane=side, after=f"{P_}_hol"),
          Step(f"{P_}_press", BTS(side, wps_press, pt, hq, ko=ko, tol_mm=2.5, bias_key=f"bias_{side}"), lane=side, after=f"{P_}_m0"),
          Step(f"{P_}_m1", LidMark(side, "pressed"), lane=side, after=f"{P_}_press"),
          Step("W_lid", LidWatch(side, flag("lid_done")), lane="W"),
          Step(f"{P_}_done", SetFlag("lid_done"), lane=side, after=f"{P_}_m1")]
    return st, f"{P_}_done"


# ---- the holding hand as a FENCE behind the case (no straddle): right hand palm down behind the back wall,
# fingers pointing along the case's -x (its long axis, toward its left end) and down by F_A deg, the index's radial side
# against the back wall a few mm over the table. It stops the case sliding back and tipping about its back bottom edge
# (a0: unheld, the tab lift slid the case 13 mm back at 0.15 N and tipped it 25 deg). Every hand geom inside the lid's
# sweep (|x| <= 31 mm) stays under z = F_ZMAX (the open lid sweeps z >= 25 mm behind the hinge).
# ---- lid close (index pad on the back of the open lid's top plate, near its free edge; follow the arc to shut) ----
C_Y, C_Z, C_X = float(ENV("EB_CY", "-0.024")), float(ENV("EB_CZ", "0.0185")), float(ENV("EB_CX", "-0.008"))
C_ARC = [float(a) for a in ENV("EB_CARC", "95,80,65,50,35,20,8,0,-4").split(",")]
C_PITCH, C_YAW, C_T = float(ENV("EB_CPITCH", "90")), float(ENV("EB_CYAW", "-45")), float(ENV("EB_CT", "0.3"))


def plan_close(ctx, side, gate):
    """After both buds are in (flag `gate`): the index tip over the open lid and down behind it, in onto the back of the top
    plate near the free edge, then along the lid's arc to shut (the tip pressed 4 mm into the plate), a short press, off."""
    S = {}
    hq = POINT(side)

    def geo(c):
        if "g" not in S:
            S["g"] = lid_geo(c, side, pitch=C_PITCH, yaw=C_YAW)
        return S["g"]

    def wps(c):
        S.pop("g", None)
        hq_, tipc, Rw, P0_ = geo(c)
        P = lambda y, z: P0_(y, z, C_X)        # noqa: E731
        th0 = min(lid_deg(c), 110.0)
        yt, zt = lid_pt(th0, C_Y, C_Z)
        w = [{"p": P(yt + float(ENV("EB_CVY", "0.02")), zt + float(ENV("EB_CVZ", "0.05"))), "R": Rw, "T": float(ENV("EB_CT0", "1.0")), "servo": 1},
             {"p": P(yt + 0.015, zt + 0.004), "R": Rw, "T": 0.6, "servo": 1},
             {"p": P(yt, zt), "R": Rw, "T": 0.45, "servo": 0}]
        for th in C_ARC:
            if th < th0 - 3:
                w.append({"p": P(*lid_pt(th, C_Y, C_Z)), "R": Rw, "T": C_T})
        return w

    def wps_off(c):
        hq_, tipc, Rw, P0_ = geo(c)
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        now = np.asarray(W.p, float) + np.asarray(W.R, float) @ tipc
        return [{"p": now + float(ENV("EB_COFF", "0.04")) * UP, "R": np.asarray(W.R, float), "T": 0.6, "servo": 0}]
    pt = lambda c: geo(c)[1]                   # noqa: E731
    P_ = f"{side}c"
    st = [Step(f"{P_}_go", BTS(side, wps, pt, hq, ko=None, tol_mm=3.0, bias_key=f"bias_{side}c"), lane=side, when=flag(gate)),
          Step(f"{P_}_m0", LidMark(side, "shut"), lane=side, after=f"{P_}_go"),
          Step(f"{P_}_off", BTS(side, wps_off, pt, hq, ko=None, tol_mm=4.0, bias_key=f"bias_{side}c"), lane=side, after=f"{P_}_m0")]
    return st, f"{P_}_off"


def home_step(ctx, side, after, name=None):
    from _lib import jointhome as JH
    return Step(name or f"{side}_home", JH.JointHome(side, T=float(ENV("EB_HT", "1.6")), trunk=False, retreat="up",
                                                    scene=("case", "case_lid", "bud_L", "bud_R")), lane=side, after=after)


F_A, F_YAW, F_ROLL = float(ENV("EB_FA", "25")), float(ENV("EB_FYAW", "0")), float(ENV("EB_FROLL", "0"))
F_X, F_ZC, F_GAP = float(ENV("EB_FX", "-0.004")), float(ENV("EB_FZC", "0.003")), float(ENV("EB_FGAP", "-0.001"))
F_HQ = (float(ENV("EB_FMCP", "0.15")), float(ENV("EB_FCURL", "0.15")))


def fence_hq(side):
    from _lib import palmpress as PM
    q = PM.flat_q(side, *F_HQ)
    q.update({f"{side}_thumb_cmc_abd": float(ENV("EB_FTABD", "0.0")), f"{side}_thumb_cmc_opp": float(ENV("EB_FTOPP", "0.2")),
              f"{side}_thumb_cmc_flex": float(ENV("EB_FTFLEX", "0.3"))})
    return q


def fence_pose(ctx, side, gap=F_GAP, back=0.0, up=0.0, verbose=False):
    """(wrist Pose, tip point world, Rw, tip in wrist frame, info). Wrist placed so that the hand spheres near the case's
    x range sit `gap` m off the back wall (negative = pressed in), the lowest sphere F_ZC over the table."""
    from _lib import palmpress as PM
    hq = fence_hq(side)
    heel, n_loc, f_loc = PM.heel_local(ctx, side, hq)
    sph = PM.hand_spheres(ctx, side, hq)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side); WR, Wp = np.asarray(W.R, float), np.asarray(W.p, float)
    tipl = WR.T @ (np.asarray(k.fingertips(side)[1], float) - Wp)
    k.sync(ctx.obs["mj_qpos"])
    c, pc, Rc = case_geo(ctx)
    D2 = 0.5 * float(c["params"]["depth"]); W2 = 0.5 * float(c["params"]["width"])
    a, ps, ro = math.radians(F_A), math.radians(F_YAW), math.radians(F_ROLL)
    h = np.array([-math.cos(ps), math.sin(ps), 0.0])
    fc = math.cos(a) * h + np.array([0, 0, -math.sin(a)])
    nc = np.array([0.0, 0.0, -1.0])
    lat = FH.unit(np.cross(fc, nc))
    nc = math.cos(ro) * nc + math.sin(ro) * lat
    Rw = FH.frame(f_loc, Rc @ fc, n_loc, Rc @ nc)
    Rl = Rc.T @ Rw                                           # wrist frame -> case frame
    S = [(Rl @ ce, r, nm) for ce, r, nm in sph]
    t0 = Rl @ tipl
    wx = F_X - t0[0]
    wz = max(F_ZC - min(s[2] - r for s, r, _ in S if abs(s[0] + wx) <= W2 + r + 0.01), float(ENV("EB_FZALL", "0.004")) - min(s[2] - r for s, r, _ in S))
    zmin_all = min(s[2] - r for s, r, _ in S) + wz
    near = [(s, r) for s, r, _ in S if abs(s[0] + wx) <= W2 + r and s[2] + wz - r < float(c["params"]["base_h"])]
    wy = D2 + gap - min(s[1] - r for s, r in near) if near else D2 + gap - t0[1]
    wc = np.array([wx, wy + back, wz + up])
    tip_c = t0 + wc
    hi = max([s[2] + wc[2] + r for s, r, _ in S if abs(s[0] + wc[0]) <= W2 + r and s[1] + wc[1] - r < 0.038] or [0.0])
    try:
        bR = Rc.T @ (np.asarray(ctx.kin.body_pose('bud_R').p, float) - pc)
        bcl = min(float(np.linalg.norm((s + wc)[:2] - bR[:2]) - r - 0.013) if (s + wc)[2] - r < 0.022 else 9.0 for s, r, _ in S)
    except Exception as e:
        bR, bcl = np.zeros(3), str(e)[:60]
    info = dict(zmin_all_mm=round(1e3 * zmin_all, 1), tip_mm=np.round(1e3 * tip_c, 1).tolist(), zmax_in_sweep_mm=round(1e3 * hi, 1),
                wrist_mm=np.round(1e3 * wc, 1).tolist(), budR_mm=np.round(1e3 * bR, 0).tolist(), bud_clear_mm=(round(1e3 * bcl, 1) if isinstance(bcl, float) else bcl))
    if verbose:
        lo = sorted((((s + wc), r, nm) for s, r, nm in S), key=lambda e: float(e[0][2] - e[1]))
        sw = [(s + wc, r, nm) for s, r, nm in S if abs(s[0] + wc[0]) <= W2 + r]
        info["wall"] = [[nm[-12:], np.round(1e3 * p, 0).astype(int).tolist()] for p, r, nm in sorted(sw, key=lambda e: float(e[0][1] - e[1]))[:3]]
        info["high"] = [[nm[-12:], np.round(1e3 * p, 0).astype(int).tolist()] for p, r, nm in sorted([e for e in sw if e[0][1] - e[1] < 0.038], key=lambda e: -float(e[0][2] + e[1]))[:3]]
        info["low"] = [[nm[-14:], np.round(1e3 * p, 0).astype(int).tolist(), round(1e3 * r, 1)] for p, r, nm in lo if abs(p[0]) < W2 + 0.012][:12:2]
    wp = pc + Rc @ wc
    return Pose(wp, Rw), pc + Rc @ tip_c, Rw, tipl, info, hq


def plan_fence(ctx, side, LT):
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    Pg, tg, Rw, tipl, info, hq = fence_pose(ctx, side, verbose=True)
    Pb, tb = fence_pose(ctx, side, gap=0.008)[:2]
    Pp, tp = fence_pose(ctx, side, gap=0.008, back=0.02, up=0.045)[:2]
    s1 = FH.solve(ctx, side, Pg, hq, ko, seed=dict(LT), iters=200, restarts=True)
    qg = FH.arm_q(s1, side, hq)
    s0 = FH.solve(ctx, side, Pp, hq, ko, seed=dict(qg, **LT), iters=150, restarts=True)
    qp = FH.arm_q(s0, side, hq)
    sb = FH.solve(ctx, side, Pb, hq, ko, seed=dict(qg, **LT), iters=100, restarts=False)
    qb = FH.arm_q(sb, side, hq)
    ctx.mark(skill="plan", what="fence", ik={"pre": summ(s0), "back": summ(sb), "fence": summ(s1)}, fence_deg=jdeg(qg, side), **info)
    o1, o2 = out_knots(ctx, side, ko, LT)
    AO = lambda q: EP.arm_only(ctx, side, q)   # noqa: E731
    wps = lambda c_: [{"p": tp, "R": Rw, "T": 0.4, "servo": 2, "seed": dict(AO(qp)), "restart": False},   # noqa: E731
                      {"p": tb, "R": Rw, "T": 0.7, "servo": 1, "seed": dict(AO(qb)), "restart": False},
                      {"p": tg, "R": Rw, "T": 0.5, "seed": dict(AO(qg)), "restart": False}]
    P_ = f"{side}fence"
    st = [Step(f"{P_}_reach", FH.JointPath(side, [dict(AO(o1), **hq), dict(AO(o2), **hq), dict(AO(qp), **hq)], T_REACH, name="reach",
                                           stiff={f"{side}_arm": 1.0}), lane=side),
          (Step(f"{P_}_seek", BTS(side, wps, tipl, hq, ko=ko, tol_mm=2.0, bias_key=f"bias_{side}"), lane=side, after=f"{P_}_reach")
           if ENV("EB_FSERVO") else
           Step(f"{P_}_seek", FH.JointPath(side, [dict(AO(qb), **hq), dict(AO(qg), **hq)], float(ENV("EB_FT", "1.4")), name="fence",
                                            stiff={f"{side}_arm": 1.0}), lane=side, after=f"{P_}_reach")),
          Step(f"{P_}_m0", LidMark(side, "fenced"), lane=side, after=f"{P_}_seek"),
          Step(f"{P_}_f", SetFlag("case_held"), lane=side, after=f"{P_}_m0")]
    return st, "case_held"


# fence v2: the right index points down-left (along the case's -x, F2P deg below horizontal), palm down, its RADIAL side
# against the back wall near the right end (case x ~ F2X); the hand stays out past the end (x > 31 mm) above z 25.
F2P, F2X, F2Z, F2Y = float(ENV("EB_F2P", "50")), float(ENV("EB_F2X", "0.024")), float(ENV("EB_F2Z", "0.012")), float(ENV("EB_F2Y", "0.006"))


def fence2_pose(ctx, side, dy=0.0, dx=0.0, dz=0.0, thumb_y=None):
    from _lib import palmpress as PM
    hq = POINT(side)
    hq.update({f"{side}_thumb_cmc_flex": float(ENV("EB_F2TF", "0.2")), f"{side}_thumb_cmc_abd": float(ENV("EB_F2TA", "0.3")),
               f"{side}_thumb_cmc_opp": float(ENV("EB_F2TO", "0.4")), f"{side}_thumb_mcp_flex": 0.15, f"{side}_thumb_ip_flex": 0.15})
    _, n_loc, _ = PM.heel_local(ctx, side, hq)
    k = ctx.kin
    S = FH.SIDE_NAME[side]
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side); WR, Wp = np.asarray(W.R, float), np.asarray(W.p, float)
    tipw = np.asarray(k.fingertips(side)[1], float)
    tip = WR.T @ (tipw - Wp)
    f_loc = FH.unit(WR.T @ (tipw - np.asarray(k.body_pose(f"{S}HandIndex3").p, float)))
    k.sync(ctx.obs["mj_qpos"])
    c, pc, Rc = case_geo(ctx)
    a = math.radians(F2P)
    fc, nc = np.array([-math.cos(a), 0.0, -math.sin(a)]), np.array([math.sin(a), 0.0, -math.cos(a)])
    Rw = FH.frame(f_loc, Rc @ fc, n_loc, Rc @ nc)
    rad = Rc.T @ Rw @ FH.unit(np.cross(f_loc, n_loc))
    D2 = 0.5 * float(c["params"]["depth"])
    tc = np.array([F2X + dx, D2 + F2Y + dy, F2Z + dz])
    tw = pc + Rc @ tc
    if thumb_y is not None:                    # thumb pad on the FRONT wall near the right end (stops the yaw about the index: g7 -45 -> -84 deg)
        wp = tw - Rw @ tip
        tt = pc + Rc @ np.array([F2TX + dx, -D2 - thumb_y, F2TZ + dz])
        hq, err = thumb_fit(ctx, side, hq, Rw.T @ (tt - wp))
        rad = rad + [round(1e3 * err, 1)]
    return Pose(tw - Rw @ tip, Rw), tw, Rw, tip, hq, np.round(rad, 2).tolist()


F2TX, F2TZ = float(ENV("EB_F2TX", "0.022")), float(ENV("EB_F2TZ", "0.013"))
F2TY, F2TO = float(ENV("EB_F2TY", "0.004")), float(ENV("EB_F2TOPEN", "0.016"))
TJ = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def thumb_fit(ctx, side, hq, tl):
    """Thumb joints putting the thumb tip site at tl (wrist frame); coordinate descent within the actuator ranges."""
    k = ctx.kin
    names = [f"{side}_{j}" for j in TJ]
    rng = []
    for n in names:
        try:
            r = np.asarray(k.m.actuator(n).ctrlrange, float)
        except Exception:
            r = np.array([-0.5, 1.5])
        rng.append(r)
    q = dict(hq)

    def err(qq):
        k.set_commanded(qq); k._fk()
        W = k.wrist(side)
        return float(np.linalg.norm(np.asarray(W.R, float).T @ (np.asarray(k.fingertips(side)[0], float) - np.asarray(W.p, float)) - tl))
    k.sync(ctx.obs["mj_qpos"])
    e = err(q)
    for stp in (0.2, 0.1, 0.05, 0.02, 0.01):
        for _ in range(6):
            imp = False
            for n, r in zip(names, rng):
                for sgn in (1, -1):
                    qq = dict(q); qq[n] = float(np.clip(q[n] + sgn * stp, r[0], r[1]))
                    ee = err(qq)
                    if ee < e - 1e-5:
                        q, e, imp = qq, ee, True
            if not imp:
                break
    k.sync(ctx.obs["mj_qpos"])
    return q, e


FENCE = {}


def plan_fence2(ctx, side, LT):
    ko = FH.keep_outs(ctx, side, finger_table_m=0.0)
    TH = bool(ENV("EB_F2THUMB"))
    Pg, tg, Rw, tipl, hq, rad = fence2_pose(ctx, side, thumb_y=(F2TY if TH else None))
    hqo = fence2_pose(ctx, side, thumb_y=(F2TY + F2TO if TH else None))[4] if TH else hq
    Pp, tp = fence2_pose(ctx, side, dy=(0.0 if TH else 0.012), dx=0.015, dz=0.03)[:2]
    s1 = FH.solve(ctx, side, Pg, hq, ko, seed=dict(LT), iters=200, restarts=True)
    qg = FH.arm_q(s1, side, hq)
    s0 = FH.solve(ctx, side, Pp, hq, ko, seed=dict(qg, **LT), iters=150, restarts=False)
    qp = FH.arm_q(s0, side, hq)
    ctx.mark(skill="plan", what="fence2", ik={"pre": summ(s0), "fence": summ(s1)}, fence_deg=jdeg(qg, side), rad=rad,
             thumb={j: round(hq[f"{side}_{j}"], 2) for j in TJ}, thumb_open={j: round(hqo[f"{side}_{j}"], 2) for j in TJ})
    hqc = hq
    hq = hqo
    FENCE[side] = (qg, hqc, Pg)                # the R bud reach leaves from here (lift first: the idle drop shoved bud_R)
    o1, o2 = out_knots(ctx, side, ko, LT)
    AO = lambda q: EP.arm_only(ctx, side, q)   # noqa: E731
    P_ = f"{side}fence"
    st = [Step(f"{P_}_reach", FH.JointPath(side, [dict(AO(o1), **hq), dict(AO(o2), **hq), dict(AO(qp), **hq)], T_REACH, name="reach",
                                           stiff={f"{side}_arm": 1.0}), lane=side),
          Step(f"{P_}_seek", FH.JointPath(side, [dict(AO(qg), **hq)], float(ENV("EB_FT", "1.0")), name="fence",
                                           stiff={f"{side}_arm": 1.0}), lane=side, after=f"{P_}_reach"),
          Step(f"{P_}_close", FH.JointPath(side, [dict(AO(qg), **hqc)], 0.5, name="fclose", stiff={f"{side}_arm": 1.0}), lane=side, after=f"{P_}_seek"),
          Step(f"{P_}_m0", LidMark(side, "fenced"), lane=side, after=f"{P_}_close"),
          Step(f"{P_}_f", SetFlag("case_held"), lane="F", after=f"{P_}_close"),
          Step(f"{P_}_hold", FH.JointPath(side, [dict(AO(qg), **hqc)], (40.0 if ENV("EB_RHOLD") else float(ENV("EB_FHOLD", "10"))), name="fhold",
                                           stiff={f"{side}_arm": 1.0}), lane=side, after=f"{P_}_m0",
               until=(flag(ENV("EB_RHOLD")) if ENV("EB_RHOLD") else None))]   # hold until the left hand has let go of its bud
    return st, "case_held"



# ---- lid close with the RIGHT hand right after it lets go of bud_R. Flat fingers (no curled knuckles to catch the
# lid's edge), the middle finger's pad on the back of the open lid's top plate near its free edge, then ONE blended joint
# path along the lid's arc about the MEASURED hinge axis to shut (the finger's pitch follows the plate, floored at K_PMIN).
# Approach (one blended path over the lid, then down behind it) -> servo fix of the measured pad error -> arc -> lift off.
K_Y, K_Z, K_X = float(ENV("EB_KY", "-0.022")), float(ENV("EB_KZ", "0.0185")), float(ENV("EB_KX", "0.0"))
K_ARC = [float(a) for a in ENV("EB_KARC", "100,88,76,64,52,40,28,16,6,0").split(",")]
K_PO, K_PMIN, K_PMAX = float(ENV("EB_KPO", "0")), float(ENV("EB_KPMIN", "45")), float(ENV("EB_KPMAX", "105"))
K_T, K_TA, K_OUT = float(ENV("EB_KT", "1.6")), float(ENV("EB_KTA", "1.3")), float(ENV("EB_KOUT", "0.012"))
K_VIA = (float(ENV("EB_KVY", "0.03")), float(ENV("EB_KVZ", "0.07")))


def flatq(side):
    q = {}
    for f in ("index", "middle", "ring", "little"):
        q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"], q[f"{side}_{f}_mcp_abd"] = float(ENV("EB_KMCP", "0.45")), float(ENV("EB_KCURL", "0.15")), 0.0
    q.update({f"{side}_thumb_cmc_flex": 0.2, f"{side}_thumb_cmc_abd": 0.1, f"{side}_thumb_cmc_opp": 0.2,
              f"{side}_thumb_mcp_flex": 0.15, f"{side}_thumb_ip_flex": 0.15})
    return q


def kgeo(ctx, side, hq):
    """(pad point = the middle finger's pad, its distal direction, the palm normal), wrist frame, hand at hq."""
    from _lib import palmpress as PM
    S = FH.SIDE_NAME[side]
    _, n_loc, _ = PM.heel_local(ctx, side, hq)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side); WR, Wp = np.asarray(W.R, float), np.asarray(W.p, float)
    tip = np.asarray(k.fingertips(side)[2], float)
    d_loc = FH.unit(WR.T @ (tip - np.asarray(k.body_pose(f"{S}HandMiddle3").p, float)))
    pad = WR.T @ (tip - Wp) - 0.007 * d_loc
    k.sync(ctx.obs["mj_qpos"])
    return pad, d_loc, n_loc


def kframe(ctx):
    """(P(y, z) = hinge-frame point in world, wrist R at finger pitch a deg, current lid angle) from the MEASURED case."""
    c, pc, Rc = case_geo(ctx)
    hinge = pc + Rc @ np.asarray(c["joint"]["pivot_local"], float)
    P = lambda y, z, x=K_X: hinge + Rc @ np.array([x, y, z])   # noqa: E731
    return P, Rc, min(lid_deg(ctx), 110.0)


def kR(Rc, d_loc, n_loc, a):
    a = math.radians(a)
    return FH.frame(d_loc, Rc @ np.array([0.0, math.cos(a), -math.sin(a)]), n_loc, Rc @ np.array([0.0, -math.sin(a), -math.cos(a)]))


def kpitch(th):
    return float(np.clip(th + K_PO, K_PMIN, K_PMAX))


class KTS(BTS):
    """BTS that also writes the arm's stiffness every tick (an arm idles at 0.5 between steps)."""
    def step(self, ctx):
        ctx.cmd.stiff(f"{self.side}_arm", 1.0)
        return super().step(ctx)


K_SW = [float(v) for v in ENV("EB_KSW", "40,0,30").split(",")]   # sweep: beta, h, psi (deg) of the fixed wrist attitude (sR)


def plan_rclose(ctx, side, after):
    SW = bool(ENV("EB_KSWEEP"))                # fixed attitude, index along the hinge axis (side / pad of the index on the plate)
    hq = sweepq(side) if SW else flatq(side)
    S = {}

    def geo(c):
        if "g" not in S:
            S["g"] = sgeo(c, side, hq) if SW else kgeo(c, side, hq)
        return S["g"]

    def kRx(Rc, d_loc, n_loc, a):
        return sR(Rc, d_loc, n_loc, *K_SW) if SW else kR(Rc, d_loc, n_loc, a)

    def solve_knots(c, pts, bias, tag, restart_first=False):
        pad, d_loc, n_loc = geo(c)
        ko = FH.keep_outs(c, side)
        out, seed, errs = [], None, []
        for i, (p, R) in enumerate(pts):
            sol = FH.solve(c, side, Pose(p - R @ pad + bias, R), hq, ko, seed=seed, iters=150, restarts=(restart_first and i == 0))
            q = EP.arm_only(c, side, FH.arm_q(sol, side))
            errs.append(round(1e3 * float(sol.pos_err_m), 1))
            out.append(dict(q, **hq)); seed = q
        c.kin.sync(c.obs["mj_qpos"])
        c.mark(skill="kclose", event=tag, ik_mm=errs, bias_mm=np.round(1e3 * bias, 1).tolist())
        return out

    def app_knots(c):
        pad, d_loc, n_loc = geo(c)
        P, Rc, th0 = kframe(c)
        S["th0"] = th0
        y0, z0 = lid_pt(th0, K_Y, K_Z + K_OUT)
        R0 = kRx(Rc, d_loc, n_loc, kpitch(th0))
        pts = [(P(y0 + K_VIA[0], z0 + K_VIA[1]), R0), (P(y0, z0), R0)]
        S["pre"] = (P(y0, z0), R0)
        b = np.array(c.blackboard.get("bias_Rb", np.zeros(3)), float) if ENV("EB_KUSEB") else np.zeros(3)
        up = float(ENV("EB_KUP", "0.06"))
        if up > 0:                             # straight up first, attitude kept (the joint blend to the via otherwise sweeps the hand through the case)
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
            W = k.wrist(side)
            sol = FH.solve(c, side, Pose(np.asarray(W.p, float) + up * UP, np.asarray(W.R, float)), None, FH.keep_outs(c, side), iters=150, restarts=False)
            q1 = EP.arm_only(c, side, FH.arm_q(sol, side))
            c.mark(skill="kclose", event="lift", ik_mm=round(1e3 * float(sol.pos_err_m), 1))
            return [q1] + solve_knots(c, pts, b, "app", restart_first=True)
        return solve_knots(c, pts, b, "app", restart_first=True)

    def fix_wps(c):
        p, R = S["pre"]
        return [{"p": p, "R": R, "T": float(ENV("EB_KFT", "0.25")), "servo": int(ENV("EB_KFIX", "2")), "Tf": float(ENV("EB_KFTF", "0.3")), "restart": False}]

    def arc_knots(c):
        pad, d_loc, n_loc = geo(c)
        P, Rc, th0 = kframe(c)
        pts = [(P(*lid_pt(th0, K_Y, K_Z)), kRx(Rc, d_loc, n_loc, kpitch(th0)))]
        for th in K_ARC:
            if th < th0 - 3:
                pts.append((P(*lid_pt(th, K_Y, K_Z)), kRx(Rc, d_loc, n_loc, kpitch(th))))
        c.mark(skill="kclose", event="arc", th0=round(th0, 1), case_mm=np.round(1e3 * case_geo(c)[1], 1).tolist())
        return solve_knots(c, pts, np.array(c.blackboard.get("bias_Rk", np.zeros(3)), float), "arcik")

    def off_knots(c):
        pad, d_loc, n_loc = geo(c)
        k = c.kin
        k.sync(c.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(side)
        now = np.asarray(W.p, float) + np.asarray(W.R, float) @ pad
        return solve_knots(c, [(now + float(ENV("EB_KOFF", "0.04")) * UP, np.asarray(W.R, float))], np.zeros(3), "offik")

    P_ = f"{side}k"
    stf = {f"{side}_arm": 1.0}
    st = [Step(f"{P_}_app", FH.JointPath(side, app_knots, K_TA, stiff=stf, name="kapp"), lane=side, after=after),
          Step(f"{P_}_fix", KTS(side, fix_wps, lambda c: geo(c)[0], hq, ko=None, tol_mm=2.0, bias_key="bias_Rk"), lane=side, after=f"{P_}_app"),
          Step(f"{P_}_arc", FH.JointPath(side, arc_knots, K_T, stiff=stf, name="karc", hold_s=float(ENV("EB_KHOLD", "0.2"))), lane=side, after=f"{P_}_fix"),
          Step(f"{P_}_m0", LidMark(side, "shut"), lane=side, after=f"{P_}_arc"),
          Step("W_close", LidWatch(side, flag("all_done")), lane="W", after=after)]
    if ENV("EB_KNOOFF"):                       # the home's own retreat lifts the hand off
        return st, f"{P_}_m0"
    st += [Step(f"{P_}_off", FH.JointPath(side, off_knots, float(ENV("EB_KOFFT", "0.5")), stiff=stf, name="koff"), lane=side, after=f"{P_}_m0"),
           Step(f"{P_}_m1", LidMark(side, "off"), lane=side, after=f"{P_}_off")]
    return st, f"{P_}_m1"


def khome_steps(ctx, after):
    """Both hands home at once once the lid is shut: R's JointHome takes the trunk back (rate-capped), L's the arm only."""
    from _lib import jointhome as JH
    sc = ("case", "case_lid", "bud_L", "bud_R")
    T = float(ENV("EB_HT", "1.6"))
    return [Step("K_done", SetFlag("lean_off"), lane="R", after=after),
            Step("R_home", JH.JointHome("R", T=T, trunk=True, trunk_rate=float(ENV("EB_KTR", "15")), retreat="up", scene=sc), lane="R", after="K_done"),
            Step("L_home", JH.JointHome("L", T=T, trunk=False, retreat="up", scene=sc), lane="L",
                 when=(lambda c: bool(c.blackboard.get("lean_off"))))]



def kprobe(ctx):
    """EB_KPROBE=1 (late mode, from a snapshot): IK error (final) of the close's pad poses over finger pitch offset x
    heading offset x hand shape, at the arc's start (lid at th0), middle (55) and end (0)."""
    side = "R"
    ko = FH.keep_outs(ctx, side)
    P, Rc, th0 = kframe(ctx)
    print("KPROBE th0", round(th0, 1), "case", np.round(1e3 * case_geo(ctx)[1], 1), flush=True)
    jn = ("R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron", "R_wrist_flex", "R_wrist_dev")
    for shp in ENV("EB_KSHAPES", "flat,point").split(","):
        hq = flatq(side) if shp == "flat" else POINT(side)
        pad, d_loc, n_loc = kgeo(ctx, side, hq)
        for po in [float(v) for v in ENV("EB_KPOS", "-30,0,20").split(",")]:
            for h in [float(v) for v in ENV("EB_KHS", "-60,-30,0,30,60").split(",")]:
                Rh = FH.rot_about(UP, math.radians(h))
                row = []
                seed = None
                for th in (th0, 55.0, 0.0):
                    a = float(np.clip(th + po, K_PMIN, K_PMAX + 30))
                    R = Rh @ kR(Rc, d_loc, n_loc, a)
                    p = P(*lid_pt(th, K_Y, K_Z))
                    sol = FH.solve(ctx, side, Pose(p - R @ pad, R), hq, ko, seed=seed, iters=200, restarts=True)
                    q = sol.targets
                    row.append(f"th{th:4.0f} a{a:4.0f} e{1e3 * float(sol.pos_err_m):5.1f} r{math.degrees(float(getattr(sol, 'rot_err_rad', 0.0))):4.0f} " + " ".join(f"{math.degrees(float(q.get(j, 0.0))):4.0f}" for j in jn))
                print(f"KPROBE {shp:5s} po{po:4.0f} h{h:4.0f} | " + " | ".join(row), flush=True)


def sweepq(side):
    """Flat hand for the side sweep (fence-like: fingers nearly straight, side by side; thumb tucked along the index)."""
    from _lib import palmpress as PM
    q = PM.flat_q(side, float(ENV("EB_KMCP", "0.15")), float(ENV("EB_KCURL", "0.15")))
    q.update({f"{side}_thumb_cmc_abd": 0.0, f"{side}_thumb_cmc_opp": float(ENV("EB_KTOPP", "0.2")), f"{side}_thumb_cmc_flex": float(ENV("EB_KTFLEX", "0.3"))})
    return q


def sgeo(ctx, side, hq, back=None):
    """(index axis point `back` m from its tip, index distal direction, palm normal), wrist frame, hand at hq."""
    from _lib import palmpress as PM
    S = FH.SIDE_NAME[side]
    _, n_loc, _ = PM.heel_local(ctx, side, hq)
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
    W = k.wrist(side); WR, Wp = np.asarray(W.R, float), np.asarray(W.p, float)
    tip = np.asarray(k.fingertips(side)[1], float)
    d_loc = FH.unit(WR.T @ (tip - np.asarray(k.body_pose(f"{S}HandIndex3").p, float)))
    pad = WR.T @ (tip - Wp) - float(ENV("EB_KBACK", "0.010") if back is None else back) * d_loc
    k.sync(ctx.obs["mj_qpos"])
    return pad, d_loc, n_loc


def sR(Rc, d_loc, n_loc, beta, h, psi):
    """Wrist R: index along the case's -x tilted down by beta, turned h about the vertical, palm down rolled psi toward -y."""
    b, s_ = math.radians(beta), math.radians(psi)
    Rh = FH.rot_about(UP, math.radians(h))
    return FH.frame(d_loc, Rh @ Rc @ np.array([-math.cos(b), 0.0, -math.sin(b)]), n_loc, Rh @ Rc @ np.array([0.0, -math.sin(s_), -math.cos(s_)]))


def kprobe2(ctx):
    side = "R"
    ko = FH.keep_outs(ctx, side)
    P, Rc, th0 = kframe(ctx)
    hq = sweepq(side)
    pad, d_loc, n_loc = sgeo(ctx, side, hq)
    kz = float(ENV("EB_KZ2", "0.0185"))
    print("KPROBE2 th0", round(th0, 1), flush=True)
    jn = ("R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex", "R_forearm_pron", "R_wrist_flex", "R_wrist_dev")
    for beta in [float(v) for v in ENV("EB_KBETAS", "0,20,40").split(",")]:
        for h in [float(v) for v in ENV("EB_KHS", "-30,0,30").split(",")]:
            for psi in [float(v) for v in ENV("EB_KPSIS", "-30,0,30,60").split(",")]:
                R = sR(Rc, d_loc, n_loc, beta, h, psi)
                row, seed, emax = [], None, 0.0
                for th in (th0, 80.0, 55.0, 30.0, 0.0):
                    p = P(*lid_pt(th, K_Y, kz))
                    sol = FH.solve(ctx, side, Pose(p - R @ pad, R), hq, ko, seed=seed, iters=200, restarts=seed is None)
                    seed = EP.arm_only(ctx, side, FH.arm_q(sol, side))
                    e = 1e3 * float(sol.pos_err_m); emax = max(emax, e)
                    row.append(f"{e:5.1f}")
                q = sol.targets
                print(f"KPROBE2 b{beta:3.0f} h{h:4.0f} psi{psi:4.0f} emax{emax:6.1f} | " + " ".join(row) + " | end " + " ".join(f"{math.degrees(float(q.get(j, 0.0))):4.0f}" for j in jn), flush=True)


class LateLean(SL.SeatedLean):
    """Dev only (EB_LATE): hold the trunk as commanded at the resume, then back to the start posture (SeatedLean's lean is
    RELATIVE to the commanded trunk, so a resumed SeatedLean would lean twice)."""
    def __init__(self, until, back=True):
        super().__init__(0.0, T=0.05, until=until, back=back)

    def start(self, ctx):
        super().start(ctx)
        init = dict(zip(ctx.info["actuator_names"], np.asarray(ctx.info["init_targets"], float)))
        self.q1 = dict(self.q0)
        self.q0 = {n: float(init[n]) for n in self.names}

class Policy(PlanPolicy):
    def build(self, info, ctx):
        ctx.kin.solve_defaults["joint_cost"] = {"clav_elev": 20.0, "clav_prot": 20.0}
        ctx.kin.solve_defaults["joint_cost_relax"] = True
        ctx.kin.solve_defaults["rhythm"] = True
        if ENV("EB_PROBE") == "F":
            plan_fence(ctx, "R", SL.lean_targets(ctx, LEAN))
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if ENV("EB_PROBE") == "2":
            probe_hold(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if ENV("EB_PROBE"):
            probe_turn(ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        pr = ENV("S9L_PROBE")
        if pr:
            {"0": probe_geo, "1": probe_bud, "2": probe_shape, "3": probe_side, "4": probe_model, "5": probe_grasp}[pr](ctx)
            return Plan(Step("rest", Rest(0.1), lane="watch"))
        if ENV("EB_LATE"):                     # dev only (resume from a snapshot after bud_R's release): close + homes
            ctx.cmd.targets[:] = np.asarray(ctx.obs["targets"], float)
            if ENV("EB_KB0"):
                ctx.blackboard["bias_Rb"] = 1e-3 * np.array([float(v) for v in ENV("EB_KB0").split(",")])
            if ENV("EB_KPROBE"):
                (kprobe2 if ENV("EB_KPROBE") == "2" else kprobe)(ctx)
                return Plan(Step("rest", Rest(0.1), lane="watch"))
            steps = [Step("T_lean", LateLean(until=flag("lean_off" if ENV("EB_KHOME") else "all_done"), back=not ENV("EB_KHOME")), lane="T")]
            sc, last = plan_rclose(ctx, "R", None)
            steps += sc
            if ENV("EB_KHOME"):
                steps += khome_steps(ctx, last)
                last = "R_home"
            steps.append(Step("done", SetFlag("all_done"), lane="R", after=last))
            return Plan(*steps)
        LT = SL.lean_targets(ctx, LEAN)
        koR = FH.keep_outs(ctx, "R")
        r1, r2 = out_knots(ctx, "R", koR, LT)
        steps = [Step("T_wait", Rest(T_LEAN0), lane="T"),
                 Step("T_lean", SL.SeatedLean(LEAN, T=T_LEAN, until=flag("lean_off" if ENV("EB_KHOME") else "all_done"), back=not ENV("EB_KHOME")), lane="T", after="T_wait"),
                 ]
        hl = None
        if ENV("EB_FENCE"):
            sh, hl = (plan_fence2 if ENV("EB_FENCE") == "2" else plan_fence)(ctx, "R", LT)
            steps += sh
        elif ENV("EB_HOLD"):          # this hold pose is 105-138 mm out of reach (shoulder rot at its end): dev only
            sh, hl = plan_hold(ctx, "R", LT)
            steps += sh
        else:
            steps.append(Step("R_out", FH.JointPath("R", [r1, r2], 1.3, name="rout"), lane="R"))
        sl, last = plan_lid(ctx, "L", LT, after=hl)
        steps += sl
        if STAGE != "lid":
            sb, last = plan_bud(ctx, "L", LT, after=last)
            steps += sb
            if ENV("EB_BUDR"):                 # then bud_R with the right hand (it leaves the fence when its hold ends)
                sb, last = plan_bud(ctx, "R", LT, after=last)
                steps += sb
                if ENV("EB_KCLOSE"):           # the right hand shuts the lid right after its release; both hands home, R's takes the trunk back
                    sc, last = plan_rclose(ctx, "R", last)
                    steps += sc
                    if ENV("EB_KHOME"):
                        steps += khome_steps(ctx, last)
                        last = "R_home"
                if ENV("EB_CLOSE"):            # the left index shuts the lid once bud_R is in; then both hands home
                    sc, lastL = plan_close(ctx, "L", "Rb_done")
                    sc[0].after = "Lb_fl"
                    steps += sc
                    if ENV("EB_HOME"):
                        steps += [home_step(ctx, "R", last), home_step(ctx, "L", lastL)]
                        last = lastL   # the trunk returns while the hands go home
        steps.append(Step("done", SetFlag("all_done"), lane="L", after=last))
        return Plan(*steps)


FH.dump_log_hook(Policy)
