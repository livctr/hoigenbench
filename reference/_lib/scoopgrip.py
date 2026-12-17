"""Opt-in: grips of a thin bar END (a spoon / tool handle) from geoms, plan-time.

* Tri: semi-pronated tripod, thumb left face / middle right face / index on top. A side pinch: it picks the bar
  but cannot carry a tool's moment (pure pivot, measured). Kept as the base class.
* Under: the 'scoop' (underhand lateral) grip for a bar end that overhangs a low surface: index + middle slide
  UNDER the bar ahead (distal phalanges / pads on the bottom face, the bar in their valley), the thumb pad presses on TOP
  `lever` behind them. Vertical opposition: normal forces carry the moment (spoon 35 g, 0.065 N m: 3 N of thumb, level).
  Costs: contacts by geom SDF to a FINITE bar, a stepped floor (the low surface ahead of `edge`, a drop before it),
  hand self-collision (thumb vs fingers / palm), thumb bounds opp <= 70, ip <= 40 deg.
  Use: un = Under(kin, qpos, side, b_end=...); z, f = un.solve(0, -40, 220); fam = un.family(z) -> {gap: x};
  un.q(x) hand targets; un.wrist(z, c_world, Rb_world) wrist pose; approach = slide along the bar (+b) with the open
  posture (thumb gap 20 mm, fingers 1.5 mm under), close with EP.PinchHold, leave the same way.
  Example: reference/burner_stir/plan.py. Limits: a carried attitude turned > ~60 deg
  about the bar inverts the opposition."""
import math
import numpy as np
import mujoco
from scipy.optimize import minimize

D = math.radians
VARS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex",
        "index_mcp_flex", "index_curl", "index_mcp_abd", "middle_mcp_flex", "middle_curl", "middle_mcp_abd",
        "ring_mcp_flex", "ring_curl")
LO = np.array([D(3), D(-25), D(-9), 0.0, 0.0, 0.0, 0.10, D(-12), 0.0, 0.10, D(-12), 0.3, 0.3,
               -0.3, -0.3, -0.3, D(5), D(-45), D(-60)])
HI = np.array([D(80), D(54), D(84), D(30), D(45), 1.40, 1.30, D(12), 1.40, 1.30, D(12), 1.4, 1.6,
               0.3, 0.3, 0.3, D(70), D(45), D(60)])
X0 = np.array([0.6, 0.6, 0.9, 0.25, 0.3, 0.6, 0.5, 0.0, 0.8, 0.6, 0.0, 1.1, 1.2])
NX = len(VARS)


def rot(i, ang):
    c, s = math.cos(ang), math.sin(ang)
    j, k = [(1, 2), (2, 0), (0, 1)][i]
    R = np.eye(3)
    R[j, j], R[j, k], R[k, j], R[k, k] = c, -s, s, c
    return R


class Tri:
    def __init__(self, kin, q0, side="R", hw=0.0065, hh=0.004, floor=-0.021, hb=None):
        self.k, self.q0, self.side, self.hw, self.hh, self.floor = kin, np.asarray(q0, float).copy(), side, hw, hh, floor
        self.ib = (0.0, 0.045) if hb is None else tuple(hb)   # the index pad's range along the bar (m)
        m = kin.m
        S = "RightHand" if side == "R" else "LeftHand"
        self.S = S
        bn = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        col = lambda g: m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0
        ids = [g for g in range(m.ngeom) if col(g) and bn(g).startswith(S)]
        self.ids = np.array(ids)
        self.names = [bn(g)[len(S):] for g in ids]
        ty = m.geom_type[ids]
        sz = m.geom_size[ids]
        self.rad = np.where(ty == 6, sz.min(1), sz[:, 0])
        self.half = np.where(ty == 3, sz[:, 1], 0.0)
        nm = np.array(self.names)
        self.iT = np.where(nm == "Thumb3_pad")[0]
        self.iI = np.where(nm == "Index4_pad")[0]
        self.iM = np.where(nm == "Middle4")[0]
        self.iMp = np.where(nm == "Middle4_pad")[0]
        self.free = np.ones(len(ids), bool)
        self.iT3 = np.where(nm == "Thumb3")[0]               # the thumb's distal capsule may carry the contact too
        self.free[np.concatenate([self.iT, self.iI, self.iM, self.iMp])] = False
        kin.sync(self.q0)
        self._fk(X0)
        W = kin.wrist(side)
        loc = lambda b: W.R.T @ (np.asarray(kin.body_pose(S + b).p, float) - W.p)
        a = loc("Middle1"); a /= np.linalg.norm(a)
        lat = loc("Pinky2") - loc("Index2")
        pn = np.cross(a, lat); pn /= np.linalg.norm(pn)
        if pn @ (0.5 * (loc("Index4_pad") + loc("Thumb3_pad")) - loc("Middle1")) < 0:
            pn = -pn
        pn = pn - (pn @ a) * a; pn /= np.linalg.norm(pn)
        self.Rb0 = np.stack([a, -pn, np.cross(a, -pn)], 1)

    def q(self, x):
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(VARS[:11], x[:11])}
        for f in ("ring", "little"):
            q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = float(x[11]), float(x[12]), 0.0
        return q

    def _fk(self, x):
        k = self.k
        k.set_commanded(self.q(x))
        mujoco.mj_kinematics(k.m, k.d)

    def Rb(self, z):
        return self.Rb0 @ rot(2, z[NX + 3]) @ rot(1, z[NX + 4]) @ rot(0, z[NX + 5])

    def geo(self, z):
        """centres (n,3), axes (n,3) in bar coords; pad normals (thumb, index) in bar coords."""
        k = self.k
        self._fk(z[:NX])
        W = k.wrist(self.side)
        A = self.Rb(z).T @ W.R.T
        o = z[NX:NX + 3]
        c = (k.d.geom_xpos[self.ids] - W.p) @ A.T - self.Rb(z).T @ o
        ax = k.d.geom_xmat[self.ids].reshape(-1, 3, 3)[:, :, 2] @ A.T
        nT = A @ (np.asarray(k.body_pose(self.S + "Thumb3_pad").R) @ np.array([0, 0, -1.0]))
        nI = A @ (np.asarray(k.body_pose(self.S + "Index4_pad").R) @ np.array([0, 0, -1.0]))
        return c, ax, nT, nI

    def sdf(self, P):
        q = np.abs(P[..., 1:]) - np.array([self.hh, self.hw])
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)

    def parts(self, z):
        c, ax, nT, nI = self.geo(z)
        ks = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        P = c[:, None, :] + ks[None, :, None] * (self.half[:, None, None] * ax[:, None, :])
        sd = self.sdf(P) - self.rad[:, None]                 # (n, 5) signed clearances from the bar (infinite along b)
        zc = P[..., 1] - self.rad[:, None]                   # lowest point height (bar coords)
        return c, ax, nT, nI, P, sd, zc

    def cost(self, z, g=0.0, full=False, gi=None):
        c, ax, nT, nI, P, sd, zc = self.parts(z)
        hw, hh = self.hw, self.hh
        h = lambda v: np.minimum(v, 0.0) ** 2                # v >= 0 wanted
        W = 4e4
        T = c[self.iT].mean(0); I = c[self.iI].mean(0); M = c[self.iM][0]; aM = ax[self.iM][0]
        dT, dI, dM = sd[self.iT].min(), sd[self.iI].min(), min(sd[self.iM].min(), sd[self.iMp].min())
        t = {}
        t["T"] = W * ((dT - g) ** 2 + h(0.0015 - abs(T[1])) + h(-hw - T[2]) + h(0.012 - abs(T[0])))
        t["M"] = W * ((dM - g) ** 2 + h(0.003 - abs(M[1])) + h(M[2] - hw) + h(M[0] + 0.005) + h(0.03 - M[0])) + 0.6 * aM[2] ** 2
        t["I"] = W * ((dI - (0.5 * g if gi is None else gi)) ** 2 + h(0.003 - abs(I[2])) + h(I[1] - hh) + h(I[0] - self.ib[0]) + h(self.ib[1] - I[0]))
        t["n"] = 1.0 * (1 - nT[2]) + 1.5 * (1 + nI[1])
        t["keep"] = W * float(h(sd[self.free] - 0.0015).sum()) + W * float(h(sd[~self.free] - min(g, 0.0) + 0.0003).sum())
        t["floor"] = W * float(h(zc - self.floor).sum())
        t["reg"] = 0.02 * float(np.sum(((z[:NX] - X0) / (HI[:NX] - LO[:NX])) ** 2))
        if full:
            return t, dict(dT=dT, dI=dI, dM=dM, T=T, I=I, M=M)
        return float(sum(t.values()))

    def solve(self, pitch=35.0, yaw=0.0, roll=0.0, x0=None, o0=None):
        z0 = np.concatenate([X0 if x0 is None else x0, np.zeros(3), [D(pitch), D(yaw), D(roll)]])
        if o0 is None:
            c = self.geo(z0)[0]
            ctr = 0.5 * (c[self.iT].mean(0) + c[self.iM][0])   # bar coords with o = 0 -> wrist-frame point
            z0[NX:NX + 3] = self.Rb(z0) @ ctr
        else:
            z0[NX:NX + 3] = o0
        r = minimize(self.cost, z0, bounds=list(zip(LO, HI)), method="L-BFGS-B", options={"maxiter": 500, "maxfun": 30000})
        return r.x, float(r.fun)

    def family(self, z, gs=(-0.008, -0.006, -0.0045, -0.003, -0.0015, 0.0, 0.003, 0.006, 0.010, 0.014), gi=None):
        """Postures at gaps gs with the bar fixed in the wrist frame -> {g: x}. gi(g): the index pad's own gap off the
        top face (default 0.5 g), so the index can hover while the thumb and middle close, then press."""
        out, lo, hi = {}, LO.copy(), HI.copy()
        lo[NX:], hi[NX:] = z[NX:], z[NX:]
        for g in sorted(gs, key=abs):
            near = z if not out else out[min(out, key=lambda gg: abs(gg - g))]
            r = minimize(lambda zz: self.cost(zz, g, gi=None if gi is None else gi(g)) + 0.05 * float(np.sum(((zz[:NX] - near[:NX]) / (HI[:NX] - LO[:NX])) ** 2)),
                         near, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 300})
            out[g] = r.x
        return out

    def wrist(self, z, c_w, Rb_w):
        from hoigenbench.skills.kin import Pose
        R = np.asarray(Rb_w, float) @ self.Rb(z).T
        return Pose(np.asarray(c_w, float) - R @ z[NX:NX + 3], R)


# ---- Under ----

X0_U = np.array([0.5, 0.5, 0.6, 0.2, 0.3, 0.25, 0.35, 0.0, 0.25, 0.35, 0.0, 0.5, 0.6])
UX0 = X0_U
ULO = LO.copy(); UHI = HI.copy()
ULO[11], ULO[12] = 0.1, 0.1


class Under(Tri):
    def __init__(self, kin, q0, side="R", hw=0.0065, hh=0.004, b_end=-0.03, edge=0.004, floor=0.020, drop=0.040,
                 fb=(0.0, 0.030), lever=0.015, clear=0.0015, fclear=0.002, x0=None):
        super().__init__(kin, q0, side, hw, hh)
        self.b_end, self.b_edge = b_end, b_end - edge          # bar end; the low surface's front edge (b)
        self.t_floor, self.t_drop = -hh - floor, -hh - floor - drop
        self.fb, self.lever, self.clear, self.fclear = fb, lever, clear, fclear
        self.x0 = X0_U if x0 is None else np.asarray(x0, float)
        nm = np.array(self.names)
        self.gI = np.where(np.isin(nm, ["Index4_pad", "Index4", "Index3"]))[0]
        self.gM = np.where(np.isin(nm, ["Middle4_pad", "Middle4", "Middle3"]))[0]
        self.gT = np.where(np.isin(nm, ["Thumb3_pad"]))[0]
        self.pI = np.where(nm == "Index4_pad")[0]; self.pM = np.where(nm == "Middle4_pad")[0]
        self.free = np.ones(len(nm), bool)
        self.free[np.concatenate([self.gI, self.gM, self.gT, np.where(nm == "Thumb3")[0]])] = False
        self.lo, self.hi = ULO.copy(), UHI.copy()
        # self-collision pairs (the kin model has none): thumb vs index / middle / palm, index vs middle (non-adjacent links)
        fam_ = lambda pre: np.where([n.startswith(pre) for n in nm])[0]
        th = np.where(np.isin(nm, ["Thumb2", "Thumb3", "Thumb3_pad"]))[0]
        oth = np.concatenate([fam_("Index"), fam_("Middle"), np.where(nm == "")[0]])
        self.sc = [(th, oth), (np.where(np.isin(nm, ["Index3", "Index4"]))[0], np.where(np.isin(nm, ["Middle3", "Middle4"]))[0])]
        self.sc_gap = 0.001
        self.wn, self.wreg, self.wnear = 0.05, 0.05, 0.3
        self.hi[2], self.hi[4] = D(70), D(40)

    def selfc(self, P):
        v = 0.0
        for A, B in self.sc:
            d = np.linalg.norm(P[A][:, :, None, None, :] - P[B][None, None, :, :, :], axis=-1)      # (nA,5,nB,5)
            cl = d - self.rad[A][:, None, None, None] - self.rad[B][None, None, :, None] - self.sc_gap
            v += float((np.minimum(cl, 0.0) ** 2).sum())
        return v

    def sdf(self, P):                                        # finite bar: b >= b_end
        q = np.stack([self.b_end - P[..., 0], np.abs(P[..., 1]) - self.hh, np.abs(P[..., 2]) - self.hw], -1)
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)

    def fl(self, P):                                         # clearance of points over the cooktop (b >= b_edge) / table
        q = np.stack([self.b_edge - P[..., 0], P[..., 1] - self.t_floor], -1)
        d = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)
        return np.minimum(d, P[..., 1] - self.t_drop)

    def cost(self, z, g=0.0, full=False, gi=None):
        c, ax, nT, nI, P, sd, zc = self.parts(z)
        h = lambda v: np.minimum(v, 0.0) ** 2
        W = 4e4
        gf = min(g, self.clear) if gi is None else gi
        T = c[self.gT].mean(0); I = c[self.pI].mean(0); M = c[self.pM].mean(0)
        dT, dI, dM = sd[self.gT].min(), sd[self.gI].min(), sd[self.gM].min()
        fb = self.fb
        t = {}
        t["T"] = W * ((dT - g) ** 2 + h(T[1] - self.hh - 0.002) + h(0.003 - abs(T[2])) + h(T[0] - self.b_end - 0.004)
                      + h(min(I[0], M[0]) - self.lever - T[0]))
        for k, d_, C in (("I", dI, I), ("M", dM, M)):
            t[k] = W * ((d_ - gf) ** 2 + h(-self.hh - 0.002 - C[1]) + h(self.hw + 0.004 - abs(C[2])) + h(C[0] - fb[0]) + h(fb[1] - C[0]))
        t["n"] = self.wn * (1 + nT[1])
        t["keep"] = W * float(h(sd[self.free] - 0.002).sum()) + W * float(h(sd[~self.free] - min(g, gf, 0.0) + 0.0003).sum())
        t["floor"] = W * float(h(self.fl(P) - self.rad[:, None] - self.fclear).sum())
        t["self"] = W * self.selfc(P)
        t["reg"] = self.wreg * float(np.sum(((z[:NX] - self.x0) / (HI[:NX] - LO[:NX])) ** 2))
        if full:
            return t, dict(dT=dT, dI=dI, dM=dM, T=T, I=I, M=M, floor=float((self.fl(P) - self.rad[:, None]).min()))
        return float(sum(t.values()))

    def solve(self, pitch=0.0, yaw=0.0, roll=180.0, span=(25.0, 40.0, 45.0), x0=None):
        z0 = np.concatenate([self.x0 if x0 is None else x0, np.zeros(3), [D(pitch), D(yaw), D(roll)]])
        c = self.geo(z0)[0]
        ctr = 0.5 * (c[self.gT].mean(0) + 0.5 * (c[self.pI].mean(0) + c[self.pM].mean(0)))
        z0[NX:NX + 3] = self.Rb(z0) @ ctr
        lo, hi = self.lo.copy(), self.hi.copy()
        for i, (v, s) in enumerate(zip((pitch, yaw, roll), span)):
            lo[NX + 3 + i], hi[NX + 3 + i] = D(v - s), D(v + s)
        self.lo_s, self.hi_s = lo, hi
        r = minimize(self.cost, z0, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 600, "maxfun": 40000})
        return r.x, float(r.fun)

    def family(self, z, gs=(-0.008, -0.006, -0.0045, -0.003, -0.0015, 0.0, 0.003, 0.006, 0.010, 0.014, 0.020), gi=None):
        out, lo, hi = {}, self.lo.copy(), self.hi.copy()
        lo[NX:], hi[NX:] = z[NX:], z[NX:]
        for g in sorted(gs, key=abs):
            near = z if not out else out[min(out, key=lambda gg: abs(gg - g))]
            r = minimize(lambda zz: self.cost(zz, g, gi=None if gi is None else gi(g)) + self.wnear * float(np.sum(((zz[:NX] - near[:NX]) / (HI[:NX] - LO[:NX])) ** 2)),
                         near, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 300})
            out[g] = r.x
        return out
