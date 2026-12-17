"""tipik.py: joint-space IK for a FINGERTIP press: the index / middle / ring distal pads lead along a world press
direction `dirn` (every other hand sphere >= CLR behind, the three tips within TOL of each other) with their contact
centroid at a target point, every arm joint inside the natural (ADL) bands, the trunk at a fixed seated lean. SLSQP over
the 7 arm joints (FK only, the private kin model). Knots come out as {channel: rad} dicts (arm + trunk + hand)."""
import math

import mujoco
import numpy as np
from scipy.optimize import minimize

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import palmpress as PM, seatlean as SL  # noqa: E402

J = ["shoulder_flex", "shoulder_abd", "shoulder_rot", "elbow_flex", "forearm_pron", "wrist_flex", "wrist_dev"]
BANDS = {"shoulder_flex": (0, 130), "shoulder_abd": (-10, 75), "shoulder_rot": (-60, 58), "elbow_flex": (32, 128),
         "forearm_pron": (-48, 66), "wrist_flex": (-55, 40), "wrist_dev": (-15, 18)}
CLR, TOL = 0.008, 0.004



def tips_q(side="R", mcp=0.5, curl=0.9):
    hq = PM.flat_q(side)
    for f_ in ("index", "middle", "ring", "little"):
        hq[f"{side}_{f_}_mcp_flex"], hq[f"{side}_{f_}_curl"] = mcp, curl
    hq[f"{side}_little_curl"] = min(1.4, curl + 0.4)
    hq.update({f"{side}_thumb_cmc_abd": 0.2, f"{side}_thumb_cmc_opp": 0.6, f"{side}_thumb_cmc_flex": 0.6,
               f"{side}_thumb_mcp_flex": 0.5, f"{side}_thumb_ip_flex": 0.5})
    return hq


class TipIK:
    def __init__(self, ctx, side="R", hq=None, lean=15.0, bands=None, nf=2, rot=0.0):
        self.ctx, self.side, self.nf = ctx, side, nf
        self.hq = hq or tips_q(side)
        self.k = ctx.kin
        self.m, self.d = self.k.m, self.k.d
        m = self.m
        sph = PM.hand_spheres(ctx, side, self.hq)
        nm = [n for _, _, n in sph]
        self.C = np.array([c for c, _, _ in sph]); self.r = np.array([rr for _, rr, _ in sph])
        self.fing = [np.array([f"{fn}4" in n for n in nm]) for fn in ("Index", "Middle", "Ring")]
        self.tip = self.fing[0] | self.fing[1] | self.fing[2]
        self.adr = [m.jnt_qposadr[m.joint(f"{side}_{j}").id] for j in J]
        self.wb = m.body(f"{'Right' if side == 'R' else 'Left'}Hand").id
        self.bands = {**BANDS, **(bands or {})}
        self.B = [self.bands[j] for j in J]
        init = ctx.info.get("init_targets")
        base = None
        if init is not None:
            base = {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in SL.FLEX if n in ctx.cmd.index}
        self.trunk = SL.lean_targets(ctx, lean, base=base)     # absolute lean from the seated start
        if rot:                                             # trunk axial rotation (deg, total over 3 joints) from the start
            for n_, f_ in zip(("Spine1_rot", "Spine2_rot", "Chest_rot"), (0.4, 0.35, 0.25)):
                if n_ in ctx.cmd.index:
                    b0 = float(init[n_] if isinstance(init, dict) else init[ctx.cmd.index[n_]]) if init is not None else 0.0
                    self.trunk[n_] = b0 + math.radians(float(rot)) * f_
        q0 = np.array(ctx.obs["mj_qpos"], float)
        for n_, v in self.trunk.items():
            q0[m.jnt_qposadr[m.joint(n_).id]] = v
        for n_, v in self.hq.items():                       # curl -> pip / dip (approximation of the actuator map)
            f_ = n_.split("_")[1]
            if n_.endswith("_curl"):
                for jj in ("pip_flex", "dip_flex"):
                    q0[m.jnt_qposadr[m.joint(f"{side}_{f_}_{jj}").id]] = v
            else:
                try:
                    q0[m.jnt_qposadr[m.joint(n_).id]] = v
                except KeyError:
                    pass
        self.qb = q0
        self.nsamp = 20000

    def fk(self, x, dirn):
        self.d.qpos[:] = self.qb
        self.d.qpos[self.adr] = np.radians(x)
        mujoco.mj_kinematics(self.m, self.d)
        R = self.d.xmat[self.wb].reshape(3, 3); p = self.d.xpos[self.wb]
        dl = R.T @ dirn
        h = self.C @ dl + self.r
        hm = np.array([h[f].max() for f in self.fing])
        o = np.argsort(-hm)[:self.nf]                     # the leading nf fingers carry the press
        pts = [self.C[self.fing[i]][np.argmax(h[self.fing[i]])] + self.r[self.fing[i]][np.argmax(h[self.fing[i]])] * dl for i in o]
        cp = p + R @ np.mean(pts, axis=0)
        lead = hm[o].min() - h[~self.tip].max()           # those tips ahead of every non-tip sphere
        spread = hm[o].max() - hm[o].min()
        return cp, lead, spread, R, p

    def solve(self, target, dirn=(0.0, 1.0, 0.0), seed=None, prev=None, w_prev=4.0, starts=6, rng=None, tol_mm=2.0):
        dirn = np.asarray(dirn, float); dirn /= np.linalg.norm(dirn)
        t = np.asarray(target, float)
        lo = np.array([b[0] for b in self.B]); hi = np.array([b[1] for b in self.B])
        mid, spn = 0.5 * (lo + hi), hi - lo
        cons = [dict(type="ineq", fun=lambda x: (tol_mm * 1e-3) ** 2 - float(np.sum((self.fk(x, dirn)[0] - t) ** 2))),
                dict(type="ineq", fun=lambda x: self.fk(x, dirn)[1] - CLR),
                dict(type="ineq", fun=lambda x: TOL - self.fk(x, dirn)[2])]
        if prev is not None:
            obj = lambda x: float(np.sum(((x - mid) / spn) ** 2)) * 0.2 + w_prev * float(np.sum(((x - prev) / spn) ** 2))
        else:
            obj = lambda x: float(np.sum(((x - mid) / spn) ** 2))
        rng = rng or np.random.default_rng(0)
        best = None

        def run(x0):
            nonlocal best
            res = minimize(obj, np.clip(x0, lo, hi), method="SLSQP", bounds=list(zip(lo, hi)), constraints=cons,
                           options=dict(maxiter=300, ftol=1e-7))
            ok = all(c["fun"](res.x) >= -1e-5 for c in cons)
            key = (not ok, res.fun if ok else -min(c["fun"](res.x) for c in cons))
            if best is None or key < best[0]:
                best = (key, res.x, ok)
            return ok

        for x0 in ([np.asarray(prev, float)] if prev is not None else []) + ([np.asarray(seed, float)] if seed is not None else []):
            if run(x0) and prev is not None:
                break
        if best is None or not best[2]:                  # sampled seeds (also when the warm start fails)
            S_ = rng.uniform(lo, hi, size=(int(self.nsamp if prev is None else self.nsamp // 4), len(lo)))
            sc = []
            for x_ in S_:
                cp_, ld_, sp_, _, _ = self.fk(x_, dirn)
                sc.append(np.linalg.norm(cp_ - t) * 1e3 + 5e3 * max(0.0, CLR - ld_) + 5e3 * max(0.0, sp_ - TOL)
                          + (0.0 if prev is None else 30.0 * float(np.sum(((x_ - prev) / spn) ** 2))))
            for i in np.argsort(sc)[:starts]:
                if run(S_[i]) and prev is not None:
                    break
        x = best[1]
        cp, lead, spread, R, p = self.fk(x, dirn)
        return dict(x=x, ok=best[2], err_mm=1e3 * float(np.linalg.norm(cp - t)), lead_mm=1e3 * lead, spread_mm=1e3 * spread,
                    R=R.copy(), p=p.copy(), cp=cp)

    def knot(self, x):
        q = {f"{self.side}_{j}": math.radians(v) for j, v in zip(J, x)}
        q.update(self.trunk)
        q.update(self.hq)
        return q
