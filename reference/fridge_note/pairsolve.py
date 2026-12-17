"""fridge_note helper (from the hand-over search): `Pair`, the closed two-arm chain on armplan's private
model (L wrist = H*GL, R wrist = H*GR, one shared trunk, the note pose H free; armplan residual rows: IK, keep-outs incl.
arm-arm and the held note, limit box `lmd` deg off every stop, clavicle window, total trunk limit). Levenberg-Marquardt
from one seed (no multi-start)."""
import math
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from _lib import armplan as AP  # noqa: E402
from hoigenbench.skills.kin import Pose, expmap, TRUNK  # noqa: E402


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.0]])


def place(G, p, R):
    return Pose(p + R @ G[0], R @ G[1])


class Pair:
    """Closed two-arm chain on armplan's model. x = [trunk (nT), armL (9), armR (9)], H updated multiplicatively."""

    def __init__(self, ctx, GL, GR, hL, hR, *, tl=None, lmd=10.0, box=None, w_box=300.0, base=None, jbox=None):
        """base: {joint: rad} (arm + trunk) the models are rebased to before the limit box is built (armplan relaxes the
        `lmd` box to the START posture where that is already inside it; here: base = the frozen pair posture)."""
        self.ctx = ctx
        # every armplan option spelled out (armplan's defaults on 2026-12-02 unless noted)
        self.ML = AP.Model(ctx, "L", held="note", allow=(), margin=None, hand_q=hL, objects=True, ignore=(), q_base=None,
                           held_other=True, other_moves=False)
        self.MR = AP.Model(ctx, "R", held=None, allow=("note",), margin=None, hand_q=hR, objects=True, ignore=(), q_base=None,
                           held_other=False, other_moves=False)
        if base:
            for M_ in (self.ML, self.MR):
                q0 = M_.q0.copy()
                for i, n in enumerate(M_.names):
                    if n in base:
                        q0[i] = base[n]
                M_.rebase(q0)
        # the held note relative to the L hand from GL (wrist pose in the note frame): note in hand frame = GL^-1
        adr = self.ML.rel[0][0]
        self.ML.rel[0] = (adr, -GL[1].T @ GL[0], GL[1].T)
        self.GL, self.GR = GL, GR
        self.hL = np.array([float(hL.get(n, self.ML.h0[i])) for i, n in enumerate(self.ML.hn)])
        self.hR = np.array([float(hR.get(n, self.MR.h0[i])) for i, n in enumerate(self.MR.hn)])
        kw = dict(natural=None, w_post=None, q_nom=None, drop=(), relax_lim=None, trunk_limit=tl, limit_margin_deg=lmd)
        self.PL = AP._Problem(self.ML, nt=len(TRUNK), **kw); self.PR = AP._Problem(self.MR, nt=len(TRUNK), **kw)
        self.na, self.nt = 9, len(TRUNK)
        self.box, self.w_box = box, w_box
        self.jbox = dict(jbox or {})     # {joint: (lo, hi) rad} ADL-range box on arm joints, intersected with the limit box

    def qs(self, x):
        t, aL, aR = x[:self.nt], x[self.nt:self.nt + 9], x[self.nt + 9:]
        return np.concatenate([aL, t, self.hL]), np.concatenate([aR, t, self.hR])

    def resid(self, x, H):
        na, nt = self.na, self.nt
        qL, qR = self.qs(x)
        self.MR.set(qR)
        pH, RH = H
        gL = place(self.GL, pH, RH); gR = place(self.GR, pH, RH)
        rL, JL = self.PL.knot(qL, gL)
        rR, JR = self.PR.knot(qR, gR)
        nx = nt + 18 + 6
        A = np.zeros((len(rL), nx)); A[:, :nt] = JL[:, na:na + nt]; A[:, nt:nt + 9] = JL[:, :na]
        B = np.zeros((len(rR), nx)); B[:, :nt] = JR[:, na:na + nt]; B[:, nt + 9:nt + 18] = JR[:, :na]
        for M_, G_ in ((A, self.GL), (B, self.GR)):
            v = RH @ G_[0]
            M_[0:3, nx - 6:nx - 3] = -AP.WP * np.eye(3)
            M_[0:3, nx - 3:] = AP.WP * skew(v)
            M_[3:6, nx - 3:] = -AP.WR * np.eye(3)
        rs, Js = [rL, rR], [A, B]
        if self.box is not None:                       # soft box on the note centre (m)
            lo, hi = self.box
            for i in range(3):
                for sgn, bd in ((1.0, lo[i]), (-1.0, hi[i])):
                    h = sgn * (bd - pH[i])
                    if h > 0:
                        row = np.zeros((1, nx)); row[0, nx - 6 + i] = -sgn * self.w_box
                        rs.append(np.array([self.w_box * h])); Js.append(row)
        return np.concatenate(rs), np.vstack(Js)

    def bounds(self):
        nt = self.nt
        lo = np.concatenate([self.PL.lo[9:9 + nt], self.PL.lo[:9], self.PR.lo[:9]])
        hi = np.concatenate([self.PL.hi[9:9 + nt], self.PL.hi[:9], self.PR.hi[:9]])
        names = list(TRUNK) + list(self.ML.arm) + list(self.MR.arm)
        for i, n in enumerate(names):
            if n in self.jbox:
                a, b = self.jbox[n]
                lo[i], hi[i] = max(lo[i], a), min(hi[i], b)
                if lo[i] > hi[i]:
                    lo[i] = hi[i] = 0.5 * (lo[i] + hi[i])
        return lo, hi

    def solve(self, x0, H0, iters=80):
        lo, hi = self.bounds()
        x = np.clip(np.array(x0, float), lo, hi); H = (np.array(H0[0], float), np.array(H0[1], float))
        r, J = self.resid(x, H)
        c, lam = float(r @ r), 1e-2
        n = len(x)
        for _ in range(iters):
            gr, Hs = J.T @ r, J.T @ J
            ok = False
            for _t in range(6):
                fr = np.ones(n + 6, bool)
                fr[:n] = ~(((x <= lo + 1e-9) & (gr[:n] > 0)) | ((x >= hi - 1e-9) & (gr[:n] < 0)))
                d = np.zeros(n + 6)
                Hf = Hs[np.ix_(fr, fr)]
                d[fr] = -np.linalg.solve(Hf + lam * (np.diag(np.diag(Hf)) + 1e-6 * np.eye(int(fr.sum()))), gr[fr])
                s = np.max(np.abs(d))
                if s > 0.25:
                    d *= 0.25 / s
                xn = np.clip(x + d[:n], lo, hi)
                Hn = (H[0] + d[n:n + 3], expmap(d[n + 3:]) @ H[1])
                rn, Jn = self.resid(xn, Hn)
                cn = float(rn @ rn)
                if cn < c:
                    conv = (c - cn) < 1e-7 * (1 + c) and np.max(np.abs(d)) < 1e-5
                    x, H, r, J, c, lam = xn, Hn, rn, Jn, cn, max(lam * 0.4, 1e-6)
                    ok = True
                    break
                lam *= 5.0
            if not ok or conv:
                break
        return x, H, c

    def report(self, x, H):
        qL, qR = self.qs(x)
        self.MR.set(qR)
        out = {}
        for side, M_, P_, q, G_ in (("L", self.ML, self.PL, qL, self.GL), ("R", self.MR, self.PR, qR, self.GR)):
            if side == "R":
                self.ML.set(qL); self.MR.set(qR)
            goal = place(G_, *H)
            e, er = AP._err(M_, q, goal)
            sl, w, _ = M_.clearance(q)
            lim = np.degrees(np.minimum(q[:9] - P_.hard_lo[:9], P_.hard_hi[:9] - q[:9]))
            jd = {n.split("_", 1)[1]: round(math.degrees(v)) for n, v in zip(M_.arm, q[:9])}
            bd = [f"{n.split('_', 1)[1]}{'-' if q[i] < P_.lo[i] + 0.01 else '+'}" for i, n in enumerate(M_.arm)
                  if q[i] < P_.lo[i] + 0.01 or q[i] > P_.hi[i] - 0.01]
            out[side] = dict(err=round(1e3 * e, 2), bd=bd, rot=round(math.degrees(er), 2), slack=round(1e3 * sl, 1),
                             tight=(w[0], w[2], round(1e3 * w[3], 1)) if w else None, limmin=round(float(lim.min()), 1),
                             limj=M_.arm[int(np.argmin(lim))].split("_", 1)[1],
                             wr=[jd["forearm_pron"], jd["wrist_flex"], jd["wrist_dev"]], el=jd["elbow_flex"],
                             clav=[jd["clav_elev"], jd["clav_prot"]], sh=[jd["shoulder_flex"], jd["shoulder_abd"], jd["shoulder_rot"]])
        t = x[:self.nt]; t0 = self.ML.q0[9:9 + self.nt]
        out["tbd"] = [n for i, n in enumerate(TRUNK) if t[i] < self.PL.lo[9 + i] + 0.005 or t[i] > self.PL.hi[9 + i] - 0.005]
        tr = {n: round(math.degrees(v)) for n, v in zip(TRUNK, t)}
        fl = [i for i, n in enumerate(TRUNK) if n.endswith("_flex")]
        out["trunk"] = dict(abs=tr, flex_tot=round(math.degrees(float(t[fl].sum()))), flex_add=round(math.degrees(float((t - t0)[fl].sum()))))
        ang = math.degrees(math.acos(np.clip(H[1][2, 2], -1, 1)))     # note normal vs world z
        out["H"] = dict(p=np.round(H[0], 3).tolist(), n=np.round(H[1][:, 2], 2).tolist(), tilt_from_up=round(ang))
        return out
