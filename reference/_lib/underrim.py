"""underrim: palm-up "fingers under a rim / flared wall, thumb on top" hold (plate, covered bowl;
2026-11-21). Opt-in, plan-local. Reads only info / obs / ctx.kin (the policy's private model); no simulator state.

What a seated person does with a plate lying flat: the fingertips hook under the near rim, the near side is tilted
up (the plate pivots on its far edge, half its weight stays on the table), the fingers slide in under the plate while
its rim rides along them, the thumb comes down on the rim, and only then the plate is lifted (thumb down on the rim,
fingertips up 4-6 cm further in: the couple that a rim-only pinch lacks). The set-down is the reverse.

    from _lib import underrim as UR
    sh = UR.UnderShape.of(ctx, "R")                           # near-straight fingers + thumb postures (open ... closed)
    G = UR.GraspFrame.at(ctx, "plate", az_deg, r_edge)        # frame at the rim edge: x inward, z up, origin at the bottom
    rp = UR.RelPose(ctx, sh, G)                               # hand poses RELATIVE to the object, by geom distances
    Wr = rp.support(rho, phi_deg, delta, parts=...)           # wrist pose (G frame): tips rho in, slope phi, gap delta

Geometry conventions (G frame, m): x = horizontal, from the rim edge toward the object's axis; z = up from the
object's lowest plane; rho = the finger-pad point's x; phi = the fingers' slope relative to the object's base plane
(negative: the tips point down, the knuckles are higher).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.kin import Pose

from . import finehand as FH

_SN = {"L": "Left", "R": "Right"}
_TH = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def compose(A: Pose, B: Pose) -> Pose:
    return Pose(A.p + A.R @ B.p, A.R @ B.R)


def inverse(A: Pose) -> Pose:
    return Pose(-A.R.T @ A.p, A.R.T)


class UnderShape:
    """Finger posture (near-straight, palm up) and the hand's finger frame in the wrist frame:
    T0 = the index / middle pad midpoint, e_f = MCP -> pads direction, e_n = the palmar normal, e_l = e_n x e_f."""

    @classmethod
    def of(cls, ctx, side, **kw):
        key = f"ur_shape_{side}_{sorted(kw.items())}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, **kw)
        return ctx.blackboard[key]

    def __init__(self, ctx, side, *, mcp=0.10, curl=0.12, spread=0.04, thumb0=(0.35, 0.45, 0.25, 0.05, 0.10),
                 little=(0.0, 0.0), ring=(0.0, 0.0)):
        import mujoco as mj
        self.mj, self.ctx, self.side = mj, ctx, side
        s, S, k, m = side, _SN[side], ctx.kin, ctx.kin.m
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        qf = {}
        for f, a in (("index", spread), ("middle", 0.0), ("ring", -spread), ("little", -1.5 * spread)):
            qf[f"{s}_{f}_mcp_flex"], qf[f"{s}_{f}_curl"], qf[f"{s}_{f}_mcp_abd"] = float(mcp), float(curl), float(a)
        for f, (dm, dc) in (("little", little), ("ring", ring)):      # extra MCP flexion / curl of the short fingers
            qf[f"{s}_{f}_mcp_flex"] += float(dm)
            qf[f"{s}_{f}_curl"] += float(dc)
        self.q_fing = qf
        self.thumb0 = np.asarray(thumb0, float)
        self.t_lo = np.array([m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{s}_{n}")][0] for n in _TH])
        self.t_hi = np.array([m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{s}_{n}")][1] for n in _TH])
        W, P = self._fk(self.q(self.thumb0))
        self.T0 = 0.5 * (P["index"] + P["middle"])
        mcp_p = 0.5 * (P["index_mcp"] + P["middle_mcp"])
        self.e_f = FH.unit(self.T0 - mcp_p)
        v = P["thumb"] - mcp_p
        self.e_n = FH.unit(v - (v @ self.e_f) * self.e_f)
        # palmar normal: perpendicular to the finger fan (index -> ring), on the thumb's side
        lat = FH.unit(P["ring"] - P["index"])
        n = np.cross(self.e_f, lat)
        self.e_n = FH.unit(n * np.sign(n @ self.e_n))
        self.e_l = np.cross(self.e_n, self.e_f)
        self.len_f = float(np.linalg.norm(self.T0 - mcp_p))
        hand = lambda g: (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "")
        self.geoms = {"thumb": [], "fingers": [], "palm": [], "index": [], "middle": [], "ring": [], "little": []}
        for g in range(m.ngeom):
            b = hand(g)
            if not b.startswith(f"{S}Hand") or not m.geom_contype[g]:
                continue
            r = b[len(S) + 4:]
            self.geoms["thumb" if r.startswith("Thumb") or "thenar" in r and "hypo" not in r else
                       "fingers" if r[:5] in ("Index", "Middl", "Ring1", "Ring2", "Ring3", "Ring4", "Pinky") and not r.endswith("1")
                       else "palm"].append(g)
            for f, pre in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
                if r.startswith(pre) and not r.endswith("1"):
                    self.geoms[f].append(g)
        k.sync(self.q0)

    def q(self, thumb) -> dict:
        q = dict(self.q_fing)
        q.update({f"{self.side}_{n}": float(v) for n, v in zip(_TH, thumb)})
        return q

    def _fk(self, q):
        k, S = self.ctx.kin, _SN[self.side]
        k.sync(self.q0)
        k.set_commanded(q)
        k._fk()
        W = k.wrist(self.side)
        loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)
        P = {"thumb": loc(k.body_pose(f"{S}HandThumb3_pad").p), "thumb3": loc(k.body_pose(f"{S}HandThumb3").p)}
        for f, b in (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky")):
            P[f] = loc(k.body_pose(f"{S}Hand{b}4_pad").p)
            P[f + "_mcp"] = loc(k.body_pose(f"{S}Hand{b}2").p)
        return W, P

    def wrist_rel(self, rho, h, phi_deg, y=0.0) -> Pose:
        """Wrist pose in the G frame: pad point at (rho, y, h), finger slope phi, palm up."""
        a = math.radians(phi_deg)
        f, n = np.array([math.cos(a), 0.0, math.sin(a)]), np.array([-math.sin(a), 0.0, math.cos(a)])
        R = FH.frame(self.e_f, f, self.e_n, n)
        return Pose(np.array([rho, y, h], float) - R @ self.T0, R)


class GraspFrame:
    """G: origin at the object's rim edge (radius r_edge at world azimuth az about the object's axis) on its lowest
    plane, x toward the axis, z up. Holds the object's collision geoms' poses in G (from the private model at rest)."""

    @classmethod
    def at(cls, ctx, obj, az_deg, r_edge, z_bot=None):
        return cls(ctx, obj, az_deg, r_edge, z_bot)

    def __init__(self, ctx, obj, az_deg, r_edge, z_bot=None):
        import mujoco as mj
        k = ctx.kin
        m, d = k.m, k.d
        k.sync(ctx.obs["mj_qpos"])
        k._fk()
        o = ctx.scene.obj(obj)
        c = np.asarray(o.pos, float).copy()
        if z_bot is not None:
            c[2] = z_bot
        a = math.radians(az_deg)
        er = np.array([math.cos(a), math.sin(a), 0.0])
        x = -er
        z = np.array([0.0, 0.0, 1.0])
        self.obj, self.az, self.r_edge = obj, az_deg, float(r_edge)
        self.rest = Pose(c + er * r_edge, np.stack([x, np.cross(z, x), z], 1))
        self.c0 = c
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, obj)
        sub = {bid}
        for b in range(m.nbody):                       # child bodies (e.g. a cover) are listed but kept separate
            if m.body_parentid[b] in sub and b != 0:
                sub.add(b)
        self.geoms = []
        Gi = inverse(self.rest)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in sub and (m.geom_contype[g] or m.geom_conaffinity[g]):
                P = compose(Gi, Pose(np.asarray(d.geom_xpos[g], float).copy(), np.asarray(d.geom_xmat[g], float).reshape(3, 3).copy()))
                self.geoms.append((g, mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or str(g), P))
        # the object's body pose in G (to turn a G pose back into an object pose)
        self.body_in_G = compose(Gi, Pose(np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()))

    def tilted(self, theta_deg, pivot_x, lift=0.0, shift=(0.0, 0.0, 0.0)) -> Pose:
        """G's world pose with the object tilted theta (near side up) about the horizontal axis through x = pivot_x on
        its base plane, then raised by lift and moved by shift (world)."""
        Rt = roty(math.radians(theta_deg))
        piv = np.array([pivot_x, 0.0, 0.0])
        T = Pose(piv - Rt @ piv, Rt)
        P = compose(self.rest, T)
        return Pose(P.p + np.array([0.0, 0.0, lift]) + np.asarray(shift, float), P.R)


class RelPose:
    """Hand poses relative to the object from geom distances (mj_geomDistance on the private model; the object's geoms
    are placed relative to the hand, so no arm IK is involved)."""

    def __init__(self, ctx, shape: UnderShape, G: GraspFrame, skip=()):
        self.ctx, self.sh, self.G = ctx, shape, G
        self.obj_geoms = [(g, n, P) for g, n, P in G.geoms if not any(s in n for s in skip)]
        self._ft = np.zeros(6)

    def dists(self, Wr: Pose, thumb, parts=("fingers",), dmax=0.05):
        """{part: (distance m, object geom name)} of the hand parts at wrist pose Wr (G frame), thumb posture given."""
        sh, k = self.sh, self.ctx.kin
        W, _ = sh._fk(sh.q(thumb))
        m, d, mj = k.m, k.d, sh.mj
        A = compose(W, inverse(Wr))
        for g, n, P in self.obj_geoms:
            X = compose(A, P)
            d.geom_xpos[g] = X.p
            d.geom_xmat[g] = X.R.reshape(-1)
        out = {}
        for part in parts:
            best = (9.0, "")
            for hg in sh.geoms[part]:
                for g, n, P in self.obj_geoms:
                    v = float(mj.mj_geomDistance(m, d, int(hg), int(g), dmax, self._ft))
                    if v < best[0]:
                        best = (v, n + "/" + (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, hg) or ""))
            out[part] = best
        k.sync(sh.q0)
        return out

    def support(self, rho, phi_deg, delta=0.0, thumb=None, parts=("fingers",), h_lo=-0.06, h_hi=0.08, y=0.0):
        """Wrist pose (G frame) with the pad point rho in, slope phi, raised until the listed parts are `delta` from
        the object (bisection on h: the hand comes up from below). Returns (Wr, h, {part: (d, geom)})."""
        th = self.sh.thumb0 if thumb is None else thumb
        f = lambda h: min(v[0] for v in self.dists(self.sh.wrist_rel(rho, h, phi_deg, y), th, parts).values()) - delta
        lo, hi = h_lo, h_hi
        if f(lo) < 0:
            return self.sh.wrist_rel(rho, lo, phi_deg, y), lo, self.dists(self.sh.wrist_rel(rho, lo, phi_deg, y), th, parts)
        h = lo                                           # scan up (2 mm steps) to the first touch: a thin rim is not skipped
        while h < h_hi and f(h + 0.002) > 0:
            h += 0.002
        lo, hi = h, h + 0.002
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        Wr = self.sh.wrist_rel(rho, lo, phi_deg, y)
        return Wr, lo, self.dists(Wr, th, ("fingers", "thumb", "palm"))

    def thumb_solve(self, Wr: Pose, target, delta=0.0, x0=None, n_w=0.3, win_deg=8.0, extra=None):
        """Thumb posture (5 joints) with the pad body at `target` (G frame) -- or, with delta given, the thumb's
        geoms `delta` from the object near it -- pad facing down, joints >= win_deg from their range ends (soft)."""
        from scipy.optimize import minimize
        sh = self.sh
        x0 = sh.thumb0 if x0 is None else np.asarray(x0, float)
        tgt = np.asarray(target, float)

        def cost(x):
            W, P = sh._fk(sh.q(x))
            T = Wr.R @ P["thumb"] + Wr.p
            nrm = Wr.R @ FH.unit(P["thumb"] - P["thumb3"])
            c = 4e4 * float(np.sum((T - tgt) ** 2)) + n_w * (1.0 + float(nrm[2]))
            mrg = np.minimum(x - sh.t_lo, sh.t_hi - x)
            c += 30.0 * float(np.sum(np.maximum(0.0, math.radians(win_deg) - mrg) ** 2))
            c += 0.02 * float(np.sum((x - x0) ** 2))
            if extra is not None:
                c += extra(x)
            return c
        best = None
        for seed in (x0, x0 + np.array([0.25, 0.15, 0.3, 0.1, 0.1]), x0 + np.array([-0.15, -0.2, 0.4, 0.2, 0.2])):
            r = minimize(cost, np.clip(seed, sh.t_lo, sh.t_hi), bounds=list(zip(sh.t_lo, sh.t_hi)), method="L-BFGS-B",
                         options={"maxiter": 150})
            if best is None or r.fun < best.fun:
                best = r
        W, P = sh._fk(sh.q(best.x))
        self.ctx.kin.sync(sh.q0)
        T = Wr.R @ P["thumb"] + Wr.p
        nrm = Wr.R @ FH.unit(P["thumb"] - P["thumb3"])
        return best.x, {"err_mm": np.round((T - tgt) * 1e3, 1).tolist(), "n_z": round(float(nrm[2]), 2),
                        "deg": np.round(np.degrees(best.x), 0).tolist(),
                        "margin_deg": np.round(np.degrees(np.minimum(best.x - sh.t_lo, sh.t_hi - best.x)), 0).tolist()}


def ik_chain(ctx, side, poses, hand_qs, ko, seed=None, trunk=False, iters=120, first_restarts=True, **kw):
    """Warm-started IK along world wrist poses; the first solve may use restarts. [(q, sol)]."""
    out, q = [], seed
    for i, (P, hq) in enumerate(zip(poses, hand_qs)):
        sol = FH.solve(ctx, side, P, hq, ko, seed=q, iters=iters if i else 200, trunk=trunk,
                       restarts=(None if (i == 0 and first_restarts) else False), **kw)
        q = FH.arm_q(sol, side, hq)
        out.append((q, sol))
    ctx.kin.sync(ctx.obs["mj_qpos"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# plan + steps: reach under the rim, tilt the near side up, scoop the fingers in, thumb down, lift / carry / set down
# ---------------------------------------------------------------------------------------------------------------------
def g_world(G: GraspFrame, theta=0.0, pivot_x=0.2, lift=0.0, shift=(0.0, 0.0), yaw=0.0) -> Pose:
    """G's world pose: object tilted theta (deg, near side up, about x = pivot_x), turned yaw (deg) about its own
    vertical axis, moved by shift (xy) and raised by lift."""
    P = G.tilted(theta, pivot_x)
    a = math.radians(yaw)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    c = G.c0
    p = c + Rz @ (P.p - c) + np.array([shift[0], shift[1], lift])
    return Pose(p, Rz @ P.R)


def plan_scoop(ctx, side, obj, *, az, r_edge, key="ur", theta=13.0, pivot_x=0.20, enter=(0.018, -14.0, 0.001),
               slide=((0.030, -25.0), (0.045, -22.0), (0.062, -20.0)), hold=(0.062, 5.0, -0.001),
               thumb_at=(0.010, -0.015, 0.024), thumb_gap=0.004, thumb_sq=0.012, pre_back=0.045, pre_up=0.012,
               lift=0.08, goal_shift=None, goal_yaw=0.0, goal_dz=0.0, cock=0.0, shape_kw=None, skip=(), z_bot=None,
               trunk=False, finger_table_m=0.0, via=None, mid_lift=None, boxes=(), ik_kw=None, hold_shape_kw=None, pre_pitch=-15.0):
    """Plan-time IK knots for the whole pick (cached on the blackboard under key + '_plan').

    enter = (rho, phi, delta): the pose under the rim (object at rest); slide = [(rho, phi)]: poses with the rim
    riding on the fingers (object tilted theta); hold = (rho, phi, delta): tips up against the underside;
    thumb_at = (rho, y, h_top): where the thumb pad meets the top. goal_shift (xy) / goal_yaw / goal_dz: the set-down
    pose of the object relative to its start (None: set it back where it was)."""
    bb = ctx.blackboard
    if key + "_plan" in bb:
        return bb[key + "_plan"]
    sh = UnderShape.of(ctx, side, **(shape_kw or {}))
    G = GraspFrame.at(ctx, obj, az, r_edge, z_bot)
    rp = RelPose(ctx, sh, G, skip=skip)
    ko = FH.keep_outs(ctx, side, finger_table_m=finger_table_m, boxes=boxes)
    # enter: (rho, phi, delta) = raised under the rim to delta; (rho, phi, None, h) = the pad point at height h
    rel = {"A": (rp.support(*enter[:2], enter[2])[0] if enter[2] is not None else sh.wrist_rel(enter[0], enter[3], enter[1])),
           }
    sh2 = sh if hold_shape_kw is None else UnderShape.of(ctx, side, **hold_shape_kw)     # the hold's finger posture
    rp2 = rp if sh2 is sh else RelPose(ctx, sh2, G, skip=skip)
    rel["D"] = rp2.support(*hold[:2], hold[2])[0]
    rel["S"] = [rp.support(r, p, 0.0)[0] for r, p in slide]
    tt = np.array([thumb_at[0], thumb_at[1], thumb_at[2] + thumb_gap])
    x_c, rep_c = rp2.thumb_solve(rel["D"], tt)
    x_s, rep_s = rp2.thumb_solve(rel["D"], tt - np.array([0, 0, thumb_gap + thumb_sq]), x0=x_c, win_deg=4.0)
    q_open, q_c, q_open2 = sh.q(sh.thumb0), sh2.q(x_c), sh2.q(sh2.thumb0)
    tA = rel["A"].R @ sh.T0 + rel["A"].p                   # pre: turned tip-down about the pad point, back and up
    Rp = roty(-math.radians(pre_pitch))
    pre = Pose(tA + Rp @ (rel["A"].p - tA) + np.array([-pre_back, 0, pre_up]), Rp @ rel["A"].R)
    gs = (0.0, 0.0) if goal_shift is None else tuple(goal_shift)
    W = lambda Wr, th=0.0, li=0.0, sft=(0.0, 0.0), yaw=0.0: compose(g_world(G, th, pivot_x, li, sft, yaw), Wr)
    mid = lift if mid_lift is None else mid_lift
    names = ["pre", "A", "A1"] + [f"S{i}" for i in range(len(slide))] + ["D", "L1", "L2", "M", "G2", "G1", "GD"] + \
            [f"GS{i}" for i in range(len(slide))][::-1] + ["GA1", "GA", "Gpre"]
    poses = [W(pre), W(rel["A"]), W(rel["A"], theta)] + [W(s, theta) for s in rel["S"]] + \
            [W(rel["D"], theta), W(rel["D"], 0.5 * theta - 0.5 * cock, 0.4 * lift), W(rel["D"], -cock, lift),
             W(rel["D"], -cock, mid, (0.5 * gs[0], 0.5 * gs[1]), 0.5 * goal_yaw),
             W(rel["D"], -cock, lift + goal_dz, gs, goal_yaw), W(rel["D"], 0.5 * theta - 0.5 * cock, 0.4 * lift + goal_dz, gs, goal_yaw),
             W(rel["D"], theta, goal_dz, gs, goal_yaw)] + \
            [W(s, theta, goal_dz, gs, goal_yaw) for s in rel["S"]][::-1] + \
            [W(rel["A"], theta, goal_dz, gs, goal_yaw), W(rel["A"], 0.0, goal_dz, gs, goal_yaw), W(pre, 0.0, goal_dz, gs, goal_yaw)]
    hqs = [q_open2 if n in ("D", "L1", "L2", "M", "G2", "G1", "GD") else q_open for n in names]
    # solve from the grasp pose outward so that every knot shares its arm branch
    iD = names.index("D")
    ikw = dict(ik_kw or {})
    sD = FH.solve(ctx, side, poses[iD], q_open2, ko, iters=200, trunk=trunk, **ikw)
    seedD = FH.arm_q(sD, side, q_open2)
    fwd = ik_chain(ctx, side, poses[iD:], hqs[iD:], ko, seed=seedD, trunk=trunk, first_restarts=False, **ikw)
    back = ik_chain(ctx, side, poses[:iD][::-1], hqs[:iD][::-1], ko, seed=seedD, trunk=trunk, first_restarts=False, **ikw)[::-1]
    ch = back + fwd
    Q = {n: q for n, (q, s) in zip(names, ch)}
    err = {n: round(s.pos_err_m * 1e3, 1) for n, (q, s) in zip(names, ch)}
    vp = np.asarray(via, float) if via is not None else np.array([poses[0].p[0], min(poses[0].p[1] - 0.05, -0.17), poses[0].p[2] + 0.02])
    s_via = FH.solve(ctx, side, Pose(vp, poses[0].R), q_open, ko, seed=Q["pre"], trunk=trunk, **ikw)
    Q["via"] = FH.arm_q(s_via, side, q_open)
    err["via"] = round(s_via.pos_err_m * 1e3, 1)
    ctx.kin.sync(ctx.obs["mj_qpos"])
    def gcoord(Wr):
        t = Wr.R @ sh.T0 + Wr.p
        return [round(t[0] * 1e3), round(t[2] * 1e3), round(math.degrees(math.asin((Wr.R @ sh.e_f)[2])))]
    ctx.mark(skill="underrim", event="rel", A=gcoord(rel["A"]), S=[gcoord(s) for s in rel["S"]], D=gcoord(rel["D"]),
             dA={k: (round(v[0] * 1e3, 1), v[1]) for k, v in rp.dists(rel["A"], sh.thumb0, ("index", "middle", "ring", "little")).items()})
    out = dict(shape=sh2, shape_in=sh, G=G, rel=rel, Q=Q, err=err, x_c=x_c, x_s=x_s, q_open=q_open, q_c=q_c, names=names,
               poses=dict(zip(names, poses)), thumb=(rep_c, rep_s), n_slide=len(slide), theta=theta)
    ctx.mark(skill="underrim", event="plan", obj=obj, az=az, err_mm=err, thumb_c=rep_c, thumb_s=rep_s)
    bb[key + "_plan"] = out
    return out


def _arm_only(q):
    return {n: v for n, v in q.items() if n.split("_")[1] not in FH.FINGERS}


class ThumbHold(FH.Skill):
    """The thumb comes down on the top (minimum jerk to its contact posture), then a force loop on its squeeze
    (s in [0, s_max] between the contact and squeezed postures: ds/dt = k (F_goal - F_thumb) / F_goal); the fingers keep
    their posture. Sets blackboard[key + '_held'] once thumb and fingers load the object; on key + '_open' the thumb
    opens (minimum jerk) and key + '_released' is set."""
    name = "thumb_hold"

    def __init__(self, side, obj, plan_fn, key, *, F_goal=5.0, T_close=0.35, T_open=0.35, k=1.5, s_max=1.6,
                 F_min=0.5, stiff=None, timeout_s=60.0, objs=None):
        self.side, self.obj, self.plan_fn, self.key = side, obj, plan_fn, key
        self.F_goal, self.T_close, self.T_open, self.k, self.s_max, self.F_min = F_goal, T_close, T_open, k, s_max, F_min
        self.stiff_, self.timeout_s = stiff, timeout_s
        self.objs = tuple(objs) if objs else (obj,)
        self.claims = (f"{side}_hand",)

    def start(self, ctx):
        p = self.plan_fn(ctx)
        self.sh, self.x_c, self.x_s = p["shape"], np.asarray(p["x_c"]), np.asarray(p["x_s"])
        names = [f"{self.side}_{n}" for n in _TH]
        self.x0 = np.array([FH.commanded(ctx, names)[n] for n in names])
        self.t0, self.s, self.phase, self.t_ok = ctx.t, 0.0, "close", None
        self.t_expected_end = ctx.t + self.T_close

    def forces(self, ctx):
        th = FH.link_force(ctx, self.side, self.objs, finger="thumb")
        fi = sum(FH.link_force(ctx, self.side, self.objs, finger=f) for f in ("index", "middle", "ring", "little"))
        return th, fi

    def step(self, ctx):
        bb = ctx.blackboard
        th, fi = self.forces(ctx)
        if self.phase != "open" and bb.get(self.key + "_open"):
            self.phase, self.t_rel = "open", ctx.t
            self.x_rel = self.x_c + self.s * (self.x_s - self.x_c)
        if self.phase == "close":
            u = FH.M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_close))
            x = self.x0 + u * (self.x_c - self.x0)
            if u >= 1.0 or th > 1.0:
                self.phase = "hold"
                self.x_c = x.copy() if u < 1.0 else self.x_c
                ctx.mark(skill=self.name, event="touch", thumb=round(th, 2), fingers=round(fi, 2), u=round(u, 2))
        if self.phase == "hold":
            self.s = float(np.clip(self.s + self.k * (self.F_goal - th) / self.F_goal * ctx.dt, 0.0, self.s_max))
            x = self.x_c + self.s * (self.x_s - self.x_c)
            ok = th > self.F_min * self.F_goal and fi > self.F_min * self.F_goal
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
            if self.t_ok is not None and ctx.t - self.t_ok >= 0.12 and not bb.get(self.key + "_held"):
                bb[self.key + "_held"] = True
                ctx.mark(skill=self.name, event="held", thumb=round(th, 2), fingers=round(fi, 2), s=round(self.s, 2))
        if self.phase == "open":
            u = FH.M.minjerk(min(1.0, (ctx.t - self.t_rel) / self.T_open))
            x = self.x_rel + u * (self.sh.thumb0 - self.x_rel)
            if u >= 1.0:
                bb[self.key + "_released"] = True
                FH.write(ctx, self.sh.q(x))
                return FH.Status.DONE
        x = np.clip(x, self.sh.t_lo, self.sh.t_hi)
        FH.write(ctx, self.sh.q(x))
        bb[self.key + "_s"] = self.s
        if self.stiff_ is not None:
            ctx.cmd.stiff(f"{self.side}_hand", self.stiff_)
        return FH.Status.RUNNING


class _SetKey(FH.Skill):
    name = "set_key"
    claims = ()

    def __init__(self, key):
        self.key = key

    def start(self, ctx):
        ctx.blackboard[self.key] = True

    def step(self, ctx):
        return FH.Status.DONE


def scoop_steps(side, obj, plan_fn, *, key="ur", F_goal=5.0, T_reach=1.8, T_tilt=0.7, T_scoop=1.1, T_carry=2.4,
                T_set=1.0, T_out=1.4, hold_s=0.3, after=None, stiff_arm=None, hand_stiff=None, home=True, objs=None,
                T_home=1.8, carry=True):
    """Steps: reach (via, pre, under the rim) -> tilt -> scoop (thumb open) -> thumb hold -> lift / carry / tilt down at
    the goal -> thumb opens -> fingers out (reverse scoop) -> home."""
    from hoigenbench.skills.executor import Step
    L = side
    P = lambda ctx: plan_fn(ctx)
    ns = lambda ctx: P(ctx)["n_slide"]
    st_arm = {f"{L}_arm": stiff_arm} if stiff_arm else None

    def reach(ctx):
        Q = P(ctx)["Q"]
        return [Q["via"], Q["pre"], Q["A"]]

    def tilt(ctx):
        return [P(ctx)["Q"]["A1"]]

    def scoop(ctx):
        Q = P(ctx)["Q"]
        return [Q[f"S{i}"] for i in range(ns(ctx))] + [Q["D"]]

    def lift(ctx):
        Q = P(ctx)["Q"]
        ks = ["L1", "L2"] + (["M", "G2", "G1", "GD"] if carry else ["L1", "D"])
        return [_arm_only(Q[n]) for n in ks]

    def out(ctx):
        p = P(ctx)
        Q = p["Q"]
        pre = "G" if carry else ""
        ks = ([f"GS{i}" for i in range(ns(ctx))][::-1] + ["GA1", "GA", "Gpre"]) if carry else \
             ([f"S{i}" for i in range(ns(ctx))][::-1] + ["A1", "A", "pre"])
        return [dict(Q[n]) for n in ks]

    held = lambda ctx: bool(ctx.blackboard.get(key + "_held"))
    released = lambda ctx: bool(ctx.blackboard.get(key + "_released"))
    kw = dict(after=after) if after else {}
    st = [Step(f"{L}_{key}_reach", FH.JointPath(L, reach, T=T_reach, hold_s=0.0), lane=L, **kw),
          Step(f"{L}_{key}_tilt", FH.JointPath(L, tilt, T=T_tilt, hold_s=0.0, stiff=st_arm), lane=L, after=f"{L}_{key}_reach"),
          Step(f"{L}_{key}_scoop", FH.JointPath(L, scoop, T=T_scoop, hold_s=0.05, stiff=st_arm), lane=L, after=f"{L}_{key}_tilt"),
          Step(f"{L}_{key}_thumb", ThumbHold(L, obj, plan_fn, key, F_goal=F_goal, stiff=hand_stiff, objs=objs), lane=f"{L}_hand",
               after=f"{L}_{key}_scoop"),
          Step(f"{L}_{key}_carry", FH.JointPath(L, lift, T=T_carry, hold_s=hold_s, stiff=st_arm, claims=(f"{L}_arm",)), lane=L,
               after=f"{L}_{key}_scoop", when=held),
          Step(f"{L}_{key}_open", _SetKey(key + "_open"), lane=f"{L}k", after=f"{L}_{key}_carry"),
          Step(f"{L}_{key}_out", FH.JointPath(L, out, T=T_out, hold_s=0.0), lane=L, after=f"{L}_{key}_open", when=released)]
    if home:
        st.append(Step(f"{L}_{key}_home", FH.JointHome(L, T=T_home), lane=L, after=f"{L}_{key}_out", overlap_s=0.1))
    return st
