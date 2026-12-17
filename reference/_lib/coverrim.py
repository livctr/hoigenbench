"""coverrim: one-hand rim grip of a COVERED flared bowl (thumb pad on the cover's top, finger pads under the flared outer
wall), 2026-11-21. Opt-in, plan-local; builds on rimgrip.InRimShape / InRimCarry.

The text of microwave_leftovers: "pick up the covered bowl by the rim nearest them, the thumb on the cover and the
fingers under the rim pointing away from them". The bowl (catalog bowl_covered_leftovers) is a ring of 16 wall boxes
leaning out 35.5 deg, a 162 mm cover disc on the rim, food and floor inside: the thumb cannot go inside (InRimShape),
so it presses DOWN on the cover while the finger pads push IN + UP on the flare's underside (the outer wall faces 58 %
downward). Reads only info / obs / ctx.kin (the private model), no simulator state, no hooks, no welds.

    from _lib import coverrim as CR
    sh = CR.CoverRimShape.of(ctx, "R", "bowl", **SHAPE)
    grasp = lambda c: RG.rim_grasps(c, "R", "bowl", AZ, shape=CR.CoverRimShape.of(c, "R", "bowl", **SHAPE), approach_deg=60)
    Step("R_bowl", CR.CoverRimCarry("R", "bowl", grasp, goal, shape_kw=SHAPE, ...), lane="R")
"""
from __future__ import annotations

import math

import numpy as np

from . import finehand as FH
from . import rimgrip as RG


def cover_bowl(ctx, obj):
    """bowl_const-style dict for a bowl built from wall BOXES + a cover CYLINDER (grasp_object parts), from the private
    model's geoms of the object's body: top / r_top = the walls' outer top edge, slope, t (wall thickness), cover_top /
    cover_r (the widest cylinder above the walls)."""
    import mujoco as mj
    k = ctx.kin
    m, d = k.m, k.d
    k.sync(ctx.obs["mj_qpos"])
    k._fk()
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, obj)
    c = np.asarray(d.xpos[bid], float)
    walls, cyls = [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != bid or not (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])):
            continue
        R = np.asarray(d.geom_xmat[g], float).reshape(3, 3)
        p = np.asarray(d.geom_xpos[g], float)
        s = np.asarray(m.geom_size[g], float)
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
            walls.append((p, R, s))
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
            cyls.append((p, R, s))
    tops, bots, ts = [], [], []
    for p, R, s in walls:
        er = p[:2] - c[:2]
        er = np.array([*(er / np.linalg.norm(er)), 0.0])
        sx = 1.0 if (R[:, 0] @ er) > 0 else -1.0                  # the box axis that points radially out
        sz = 1.0 if R[2, 2] > 0 else -1.0
        o_top = p + sx * s[0] * R[:, 0] + sz * s[2] * R[:, 2]      # outer face, top edge (box centre line)
        o_bot = p + sx * s[0] * R[:, 0] - sz * s[2] * R[:, 2]
        rad = lambda q: float(np.hypot(q[0] - c[0], q[1] - c[1]))
        tops.append((o_top[2], rad(o_top)))
        bots.append((o_bot[2], rad(o_bot)))
        ts.append(2.0 * s[0])
    z1, r1 = np.mean(tops, 0)
    z0, r0 = np.mean(bots, 0)
    cov = max(cyls, key=lambda x: x[2][0])
    cp, cR, cs = cov
    return {"geom": -1, "top": float(z1), "bot": float(z0), "r_top": float(r1), "r_bot": float(r0),
            "slope": math.atan2(r1 - r0, z1 - z0), "c": c[:2].copy(), "body": int(bid), "t": float(np.mean(ts)),
            "cover_top": float(cp[2] + cs[1]), "cover_bot": float(cp[2] - cs[1]), "cover_r": float(cs[0])}


class CoverRimShape(RG.InRimShape):
    """InRimShape with the thumb pad on TOP of the cover, `thumb_in` m in from the rim's outer edge, pressing down;
    finger pads on the outer wall d_fing below the rim (as InRimShape). The cover disc is part of the hand-clearance
    shell. Orientation target (rim frame: x radial out, z up): L_des / N_des given directly (the hand's long axis and
    palm normal), else InRimShape's palm_tilt / over. Keywords as InRimShape plus thumb_in, L_des, N_des."""
    thumb_lead = 0.6           # the thumb lands on the cover while the fingers are still this fraction open

    def __init__(self, ctx, side, obj, *, thumb_in=0.015, L_des=None, N_des=None, open_thumb=0.014, open_fing=0.026,
                 sq=0.012, B=None, seeds=(), x_ref=None, **kw):
        B = dict(B) if B is not None else cover_bowl(ctx, obj)
        pad_h = kw.get("pad_h", 0.0055)
        self.cz = B["cover_top"] - B["top"]                # cover top above the rim origin (m)
        self.cz0 = B["cover_bot"] - B["top"]
        self.cr = B["cover_r"] - B["r_top"]                # cover edge beyond the rim origin (radial, m)
        self.T_c = np.array([-thumb_in, 0.0, self.cz + pad_h])
        self._Lc = None if L_des is None else FH.unit(np.asarray(L_des, float))
        self._Nc = None if N_des is None else FH.unit(np.asarray(N_des, float))
        self._xref = RG._X0 if x_ref is None else np.asarray(x_ref, float)
        super().__init__(ctx, side, obj, B=B, open_thumb=open_thumb, open_fing=open_fing, sq=sq, **kw)
        if len(seeds):
            # extra seeds (e.g. straighter fingers for the palm-up form): keep the best, redo the grip report
            from scipy.optimize import minimize
            best = (float(self.cost(self.x)), self.x)
            for sd in seeds:
                r = minimize(self.cost, np.clip(np.asarray(sd, float), RG._S_LO, RG._S_HI), bounds=list(zip(RG._S_LO, RG._S_HI)),
                             method="L-BFGS-B", options={"maxiter": kw.get("iters", 150)})
                if r.fun < best[0]:
                    best = (float(r.fun), r.x)
            self.x = best[1]
            self.report = self.audit(self.x)
            self.W_rim = self.report.pop("_W")
            self.q_grip = self.qdict(self.x)
        er, ez = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
        n = self.n_wall
        self.x_open = self._solve_move(open_thumb * ez + 0.004 * er, open_fing * er - 0.004 * ez)
        self.q_open = self.qdict(self.x_open)
        oc = self._clear(self.x_open)
        self.report["open_pads_mm"], self.report["open_other_mm"] = oc["pads_mm"], oc["other_mm"]
        self.x_sq = self._solve_move(-sq * ez, -sq * n)
        self.q_sq = self.qdict(self.x_sq)
        self.ctx.kin.sync(self.q0)

    # signed distance of a rim-frame point from the bowl (wall shell U cover disc)
    def _cover_sd(self, p):
        rho = math.hypot(p[0] + self.B["r_top"], p[1]) - self.B["r_top"]
        dz = max(p[2] - self.cz, self.cz0 - p[2])
        dr = rho - self.cr
        if dz <= 0 and dr <= 0:
            return max(dz, dr)
        return math.hypot(max(dz, 0.0), max(dr, 0.0))

    def _sd(self, p):
        return min(super()._sd(p), self._cover_sd(p))

    def _wrist(self, P, N):
        Fc = (P["index"] + P["middle"] + P["ring"]) / 3.0
        Nf = FH.unit(N["index"] + N["middle"] + N["ring"])
        A = np.stack([FH.unit(Fc - P["thumb"]), 0.5 * N["thumb"], 0.5 * Nf], 1)
        Bm = np.stack([FH.unit(self.F_t - self.T_c), 0.5 * np.array([0.0, 0.0, -1.0]), -0.5 * self.n_wall], 1)
        U, _, Vt = np.linalg.svd(Bm @ A.T)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        from hoigenbench.skills.kin import Pose
        return Pose(0.5 * (self.T_c + self.F_t) - R @ (0.5 * (P["thumb"] + Fc)), R)

    def cost(self, x):
        q, Wr, P, N, dother = self._terms(x)
        T = P["thumb"]
        c = 4e4 * float(np.sum((T - self.T_c) ** 2))
        c += 0.3 * (1.0 + float(N["thumb"][2]))
        for f in ("index", "middle", "ring"):
            dep = -P[f][2]
            c += 1e5 * (self._shell(P[f])[0] - self.pad_h) ** 2
            c += 1e4 * (max(0.0, self.d_fing - self.win - dep) ** 2 + max(0.0, dep - self.d_fing - self.win) ** 2)
            c += 0.3 * (1.0 + float(N[f] @ self.n_wall))
        sp = [P["index"][1], P["middle"][1], P["ring"][1]]
        c += 1e4 * sum(max(0.0, 0.016 - abs(a - b)) ** 2 for a, b in ((sp[0], sp[1]), (sp[1], sp[2])))
        c += 1e4 * (sum(sp) / 3.0 - T[1]) ** 2 * 0.25
        Ld = self._Lc if self._Lc is not None else self.L_des
        Nd = self._Nc if self._Nc is not None else self.N_des
        c += self.w_orient * ((1.0 - float((Wr.R @ self.L_loc) @ Ld)) + (1.0 - float((Wr.R @ self.N_loc) @ Nd)))
        c += 1e5 * max(0.0, self.clear - dother) ** 2
        c += 1e5 * max(0.0, 0.001 + self.pad_h - self._shell(P["little"])[0]) ** 2 * (P["little"][2] < 0)
        for j, (lo, hi) in RG.THUMB_PAD_WIN.items():
            v = math.degrees(q[f"{self.side}_{j}"])
            c += 1e-3 * (max(0.0, lo + 3 - v) ** 2 + max(0.0, v - hi + 3) ** 2)
        for j in RG._VARS[:3]:
            v = q[f"{self.side}_{j}"]
            mrg = min(v - self.lo[j], self.hi[j] - v)
            c += 50.0 * max(0.0, math.radians(8) - mrg) ** 2
        c += 0.02 * float(np.sum(((x - self._xref) / (RG._HI - RG._LO)) ** 2))
        return c

    def _gaps(self, P):
        return {r: round(((p[2] - self.cz) if r == "thumb" else self._shell(p)[0]) * 1e3 - self.pad_h * 1e3, 1)
                for r, p in P.items()}

    def audit(self, x):
        q, Wr, P, N, dother = self._terms(x)
        Ld = self._Lc if self._Lc is not None else self.L_des
        Nd = self._Nc if self._Nc is not None else self.N_des
        return {"T_err_mm": np.round((P["thumb"] - self.T_c) * 1e3, 1).tolist(),
                "depth_mm": {r: round(-p[2] * 1e3, 1) for r, p in P.items()},
                "tang_mm": {r: round(p[1] * 1e3, 1) for r, p in P.items()},
                "pad_gap_mm": self._gaps(P), "other_clear_mm": round(dother * 1e3, 1),
                "thumb_nz": round(float(N["thumb"][2]), 2),
                "n_dot": {r: round(float(N[r] @ self.n_wall), 2) for r in P if r != "thumb"},
                "thumb_deg": {j: round(math.degrees(q[f"{self.side}_{j}"]), 1) for j in RG._VARS[:5]},
                "x": np.round(x, 3).tolist(), "wrist_rim": np.round(Wr.p, 4).tolist(),
                "L_dot": round(float((Wr.R @ self.L_loc) @ Ld), 2), "N_dot": round(float((Wr.R @ self.N_loc) @ Nd), 2),
                "cost": round(float(self.cost(x)), 4), "_W": Wr}

    def _clear(self, x):
        q, Wr, P, N, dother = self._terms(x, Wr=self.W_rim)
        return {"pads_mm": self._gaps(P), "other_mm": round(dother * 1e3, 1)}

    def q(self, w, fingers=4):
        """InRimShape.q with the thumb landing first (thumb_lead, as RimShape)."""
        s = (float(w) - self.W_GRASP) / self.open_span
        if s >= 0:
            s = min(s, 1.3)
            x = self.x + s * (self.x_open - self.x)
            st = float(np.clip((s - self.thumb_lead) / (1.0 - self.thumb_lead), 0.0, 1.3))
            x[:5] = self.x[:5] + st * (self.x_open[:5] - self.x[:5])
        else:
            x = self.x + min(-s * self.open_span / (self.W_GRASP - 0.004), 1.0) * (self.x_sq - self.x)
        return self.qdict(np.clip(x, RG._S_LO - 0.1, RG._S_HI + 0.1))


class CoverRimCarry(RG.InRimCarry):
    """InRimCarry (load sharing, feed-forward cock, no-rise set-down) with the cover grip (CoverRimShape). grasp =
    rim_grasps(..., shape=CoverRimShape.of(...), approach_deg=45..70): the hand comes in from outside and above (the open
    fingers pass outside the rim's lip, the thumb above the cover)."""
    shape_cls = CoverRimShape
    cock_per_kg = 0.0          # measured per bowl / grip (InRimCarry's 28 deg/kg is the thumb-inside grip's)
