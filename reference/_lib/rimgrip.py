"""rimgrip: one-hand RIM grip of a round bowl (2026-11-21). Opt-in, plan-local.

Reads only info / obs / ctx.kin (the policy's private model: the bowl's collision hull is in it); no simulator state,
no hooks, no welds.

The grip: the thumb pad on TOP of the rim (over the wall, r = rim - 2..6 mm), the index / middle / ring pads on the
OUTER wall 12-28 mm below the rim, pressing inward; the little finger follows the ring. On a flared bowl (the outer wall
leans out ~19 deg on a15_pet_bowl) the finger pads sit INWARD of the thumb and push in + up, so the thumb-down /
fingers-in couple carries the bowl's tipping moment (statics: the thumb's friction balances the fingers' inward push;
needs mu ~0.8 at the thumb for a COM 66 mm in from the rim, inside the skin's 0.8-1.1 at 2-5 N).

    from _lib import rimgrip as RG
    sh = RG.RimShape.of(ctx, "R", "bowl")                    # plan-time hand posture + wrist pose in the RIM frame
    g = RG.rim_grasps(ctx, "R", "bowl", azimuths=(-110, -95, -125))      # PinchPickPlace-style grasp candidates
    st = RG.RimPickPlace("R", "bowl", g, goal, via_dz=0.10)  # reach, close (force loop), lift, carry, set down, release
    Step("R_bowl", st, lane="R")

Search (RimShape): 12 hand variables (thumb 5, index / middle / ring MCP + curl, spread), the wrist pose given by a
Wahba alignment of the thumb pad and the finger-pad centroid (points + pad normals) onto their rim targets, costs on
the pad targets, the pad normals, the thumb's natural window (pad family) and a clearance of every other hand geom
from the hull by mj_geomDistance (the hull placed relative to the hand: no arm needed). rim_grasps then turns the
rim-frame wrist pose to each azimuth and keeps those whose plan-time arm IK solves.

STATUS (2026-11-21): NOT YET A WORKING CARRY. pet_water_bowl official start, right hand,
az 30 (far-right rim), plan IK 4 mm, shape search 1-2 s: the thumb lands first on the rim top and the hand holds the
bowl on the mat (thumb 3.8-6 N, index 3.2, middle 1.6-2.5, ring 0-1.5 N; tilt <= 4.5 deg with the horizontal finger
squeeze), and in one dev run the bowl was held clear of the mat by contact only for ~0.3 s, but every lift so far tips it
(9-16 deg, the far side down) and it slips out within 0.3-0.8 s. The shallow index (depth 8-12 mm) carries most of the
finger force; the deep fingers that give the moment arm carry little. Safe on a loss: 'lost' retreats straight up
from the real wrist with the hand unchanged (the bowl stays on the mat). The mat's keep-out capsule must be
dropped (supports=...): with it every rim pose is 115-200 mm out of IK.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.kin import Pose

from . import finehand as FH
from . import pickplace as PP

_SN = {"L": "Left", "R": "Right"}
_VARS = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex",
         "i_mcp", "i_curl", "m_mcp", "m_curl", "r_mcp", "r_curl", "spread")
_LO = np.array([0.0, -0.4, -0.1, -0.1, -0.1, 0.3, 0.2, 0.3, 0.2, 0.3, 0.2, -0.20])
_HI = np.array([1.3, 0.9, 1.4, 0.50, 0.75, 1.57, 1.7, 1.57, 1.7, 1.57, 1.7, 0.20])
_X0 = np.array([0.5, 0.3, 0.6, 0.15, 0.2, 1.3, 0.9, 1.3, 0.9, 1.3, 0.9, 0.0])
THUMB_PAD_WIN = {"thumb_mcp_flex": (-9.0, 30.0), "thumb_ip_flex": (-15.0, 45.0)}    # hand.THUMB_WINDOWS["pad"]


def bowl_geom(ctx, obj):
    """(hull geom id, rim top z (world), rim outer radius, outer-wall slope (rad from vertical), centre xy) of a round
    bowl from the private model: the largest collision mesh / cylinder of the object's body that the hands meet."""
    import mujoco as mj
    k = ctx.kin
    m, d = k.m, k.d
    k.sync(ctx.obs["mj_qpos"])
    k._fk()
    bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, obj)
    best = None
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != bid or not (m.geom_conaffinity[g] & 1) or m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        W = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        if best is None or len(V) > best[1]:
            best = (g, len(V), W)
    g, _, W = best
    c = np.asarray(d.xpos[bid], float)[:2]
    r = np.hypot(W[:, 0] - c[0], W[:, 1] - c[1])
    z0, z1 = W[:, 2].min(), W[:, 2].max()
    r0, r1 = r[W[:, 2] < z0 + 1e-4].mean(), r[W[:, 2] > z1 - 1e-4].mean()
    return {"geom": int(g), "top": float(z1), "bot": float(z0), "r_top": float(r1), "r_bot": float(r0),
            "slope": math.atan2(r1 - r0, z1 - z0), "c": c.copy(), "body": int(bid)}


def rim_frame(B, az_deg):
    """Pose of the rim frame at azimuth az (deg, world, about the bowl axis): origin = the hull's outer top edge,
    x = radial outward, y = tangent (CCW), z = up."""
    a = math.radians(az_deg)
    er = np.array([math.cos(a), math.sin(a), 0.0])
    et = np.array([-math.sin(a), math.cos(a), 0.0])
    p = np.array([B["c"][0], B["c"][1], B["top"]]) + B["r_top"] * er
    return Pose(p, np.stack([er, et, [0.0, 0.0, 1.0]], 1))


class RimShape:
    """The rim grip's hand posture (q_grip) and its wrist pose in the rim frame (W_rim), cached per side / object.
    Targets (rim frame, m): thumb pad body at (-thumb_in, 0, +pad_h); finger pads on the outer wall `depth` below the top,
    spread along the rim; pad normals: thumb down, fingers into the wall."""

    @classmethod
    def of(cls, ctx, side, obj, **kw):
        key = f"rg_shape_{side}_{obj}_{sorted(kw.items())}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, obj, **kw)
        return ctx.blackboard[key]

    def __init__(self, ctx, side, obj, *, thumb_in=0.008, depth=0.020, pad_h=0.0055, clear=0.003, open_thumb=0.014,
                 open_fing=0.024, iters=120, x0=None, palm_tilt=25.0,
                 w_orient=1.0, sq_depth=0.045, sq_thumb=0.025):
        import mujoco as mj
        self.mj = mj
        self.ctx, self.side, self.obj = ctx, side, obj
        self.B = B = bowl_geom(ctx, obj)
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        self.depth, self.thumb_in, self.pad_h, self.clear = depth, thumb_in, pad_h, clear
        k, S, m = ctx.kin, _SN[side], ctx.kin.m
        sl = B["slope"]
        self.n_wall = np.array([math.cos(sl), 0.0, -math.sin(sl)])          # outward wall normal (rim frame)
        self.T_t = np.array([-thumb_in, 0.0, pad_h])
        self.F_t = np.array([-depth * math.tan(sl), 0.0, -depth]) + pad_h * self.n_wall
        # hand geoms by role
        pads = {"thumb": f"{S}HandThumb3_pad", "index": f"{S}HandIndex4_pad", "middle": f"{S}HandMiddle4_pad",
                "ring": f"{S}HandRing4_pad", "little": f"{S}HandPinky4_pad"}
        bid = {r: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b) for r, b in pads.items()}
        self.pad_geoms = {r: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b] for r, b in bid.items()}
        padset = {g for v in self.pad_geoms.values() for g in v}
        self.other_geoms = [g for g in range(m.ngeom) if m.geom_contype[g]
                            and (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith(f"{S}Hand")
                            and g not in padset]
        self.dist_bodies = {r: f"{S}Hand{b}" for r, b in (("thumb", "Thumb3"), ("index", "Index4"), ("middle", "Middle4"),
                                                          ("ring", "Ring4"), ("little", "Pinky4"))}
        self.pads = pads
        self.lo = {n: float(m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{side}_{n}")][0]) for n in _VARS[:5]}
        self.hi = {n: float(m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{side}_{n}")][1]) for n in _VARS[:5]}
        self._ft = np.zeros(6)
        # hand axes in the wrist frame (long axis: wrist -> middle knuckle; palm normal: the side the fingers flex to)
        k.sync(self.q0)
        k._fk()
        W = k.wrist(side)
        mk = W.R.T @ (k.body_pose(f"{S}HandMiddle1").p - W.p)
        self.L_loc = FH.unit(mk)
        k.set_commanded({f"{side}_middle_mcp_flex": 1.4, f"{side}_middle_curl": 0.2})
        k._fk()
        W = k.wrist(side)
        tip = W.R.T @ (k.body_pose(f"{S}HandMiddle4").p - W.p)
        v = tip - mk
        self.N_loc = FH.unit(v - (v @ self.L_loc) * self.L_loc)
        b = math.radians(palm_tilt)
        self.L_des = np.array([-math.cos(b), 0.0, -math.sin(b)])      # long axis: radially in, tilted down
        self.N_des = np.array([-math.sin(b), 0.0, math.cos(b)]) * -1.0 if False else np.array([math.sin(b), 0.0, -math.cos(b)])
        self.w_orient = w_orient
        from scipy.optimize import minimize
        x0 = _X0 if x0 is None else np.asarray(x0, float)
        best = None
        for seed in (x0, x0 + np.array([0.3, 0.1, 0.3, 0, 0, -0.2, 0.2, -0.2, 0.2, -0.2, 0.2, 0.05]),
                     x0 + np.array([-0.2, 0.2, 0.2, 0.1, 0.1, 0.2, -0.2, 0.2, -0.2, 0.2, -0.2, -0.05])):
            r = minimize(self.cost, np.clip(seed, _LO, _HI), bounds=list(zip(_LO, _HI)), method="L-BFGS-B",
                         options={"maxiter": iters})
            if best is None or r.fun < best.fun:
                best = r
        self.x = best.x
        self.report = self.audit(self.x)
        self.q_grip = self.qdict(self.x)
        self.W_rim = self.report.pop("_W")
        # open posture: thumb pad lifted off the top, finger pads off the wall (solved for the same wrist pose)
        self.q_open = self._open(open_thumb, open_fing)
        self.x_open = self._xo
        self._open(-sq_thumb, -sq_depth, dx_thumb=0.0, f_dir=np.array([-0.96, 0.0, -0.28]))
        self.x_sq = self._xo
        self.q_sq = self.qdict(self.x_sq)
        k.sync(self.q0)

    # ---- kinematics --------------------------------------------------------------------------------------------------
    def qdict(self, x) -> dict:
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(_VARS[:5], x[:5])}
        sp = float(x[11])
        for f, mcp, curl, abd in (("index", x[5], x[6], sp), ("middle", x[7], x[8], 0.0), ("ring", x[9], x[10], -sp),
                                  ("little", x[9] + 0.1, x[10], -1.6 * sp)):
            q[f"{s}_{f}_mcp_flex"], q[f"{s}_{f}_curl"], q[f"{s}_{f}_mcp_abd"] = float(mcp), float(curl), float(abd)
        return q

    def _fk(self, q):
        k = self.ctx.kin
        k.sync(self.q0)
        k.set_commanded(q)
        k._fk()
        W = k.wrist(self.side)
        loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)
        P = {r: loc(k.body_pose(b).p) for r, b in self.pads.items()}
        N = {r: FH.unit(P[r] - loc(k.body_pose(self.dist_bodies[r]).p)) for r in self.pads}
        return W, P, N

    def _wrist(self, P, N):
        """Wrist pose (rim frame) aligning the thumb pad -> finger centroid vector and the pad normals to the targets."""
        Fc = (P["index"] + P["middle"] + P["ring"]) / 3.0
        Nf = FH.unit(N["index"] + N["middle"] + N["ring"])
        A = np.stack([FH.unit(Fc - P["thumb"]), 0.5 * N["thumb"], 0.5 * Nf], 1)
        Bm = np.stack([FH.unit(self.F_t - self.T_t), 0.5 * np.array([0, 0, -1.0]), -0.5 * self.n_wall], 1)
        U, _, Vt = np.linalg.svd(Bm @ A.T)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        p = 0.5 * (self.T_t + self.F_t) - R @ (0.5 * (P["thumb"] + Fc))
        return Pose(p, R)

    def _place_hull(self, W_world, Wr):
        """Put the hull (private model only, after FK) where it is relative to a wrist at Wr (rim frame): the hand's
        actual wrist pose W_world = rim pose X Wr  =>  hull' = W_world Wr^-1 Rim^-1 Hull."""
        m, d, g = self.ctx.kin.m, self.ctx.kin.d, self.B["geom"]
        Rim = rim_frame(self.B, 0.0)
        Hp, HR = self._hull0
        # hull in the rim frame
        hp, hR = Rim.R.T @ (Hp - Rim.p), Rim.R.T @ HR
        # into the wrist frame
        wp, wR = Wr.R.T @ (hp - Wr.p), Wr.R.T @ hR
        d.geom_xpos[g] = W_world.p + W_world.R @ wp
        d.geom_xmat[g] = (W_world.R @ wR).reshape(-1)

    def _dist(self, g):
        return float(self.mj.mj_geomDistance(self.ctx.kin.m, self.ctx.kin.d, int(g), self.B["geom"], 0.03, self._ft))

    def _terms(self, x):
        q = self.qdict(x)
        W, P, N = self._fk(q)
        Wr = self._wrist(P, N)
        to = lambda v: Wr.R @ v + Wr.p
        T = to(P["thumb"])
        Fs = {f: to(P[f]) for f in ("index", "middle", "ring")}
        if not hasattr(self, "_hull0"):
            k = self.ctx.kin
            k.sync(self.q0)
            k._fk()
            g = self.B["geom"]
            self._hull0 = (np.asarray(k.d.geom_xpos[g], float).copy(), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3).copy())
            W, P, N = self._fk(q)
        # rotate the hull frame so that rim_frame(B, 0) is the rim frame used here (az 0)
        self._place_hull(W, Wr)
        dpad = {r: min(self._dist(g) for g in gs) for r, gs in self.pad_geoms.items()}
        dother = min(self._dist(g) for g in self.other_geoms)
        return q, Wr, T, Fs, dpad, dother, {r: Wr.R @ n for r, n in N.items()}

    def cost(self, x):
        q, Wr, T, Fs, dpad, dother, N = self._terms(x)
        sl = self.B["slope"]
        c = 4e4 * float(np.sum((T - self.T_t) ** 2))
        c += 1e5 * dpad["thumb"] ** 2
        for f, P in Fs.items():
            dep = -P[2]
            c += 1e5 * dpad[f] ** 2
            c += 1e4 * (max(0.0, self.depth - 0.010 - dep) ** 2 + max(0.0, dep - self.depth - 0.010) ** 2)
            c += 0.3 * (1.0 + float(N[f] @ self.n_wall))
        c += 4e4 * ((Fs["index"][1] - Fs["middle"][1]) * np.sign(Fs["index"][1] - Fs["ring"][1]) < 0.012) * 0.0
        sp = [Fs["index"][1], Fs["middle"][1], Fs["ring"][1]]
        c += 1e4 * sum(max(0.0, 0.016 - abs(a - b)) ** 2 for a, b in ((sp[0], sp[1]), (sp[1], sp[2])))
        c += 0.3 * (1.0 + float(N["thumb"][2]))
        c += self.w_orient * ((1.0 - float((Wr.R @ self.L_loc) @ self.L_des)) + (1.0 - float((Wr.R @ self.N_loc) @ self.N_des)))
        c += 1e5 * max(0.0, self.clear - dother) ** 2 + 1e5 * max(0.0, 0.0 - dpad["little"]) ** 2
        for j, (lo, hi) in THUMB_PAD_WIN.items():
            v = math.degrees(q[f"{self.side}_{j}"])
            c += 1e-3 * (max(0.0, lo + 3 - v) ** 2 + max(0.0, v - hi + 3) ** 2)
        for j in _VARS[:3]:
            v = q[f"{self.side}_{j}"]
            mrg = min(v - self.lo[j], self.hi[j] - v)
            c += 50.0 * max(0.0, math.radians(8) - mrg) ** 2
        c += 0.02 * float(np.sum(((x - _X0) / (_HI - _LO)) ** 2))
        return c

    def audit(self, x):
        q, Wr, T, Fs, dpad, dother, N = self._terms(x)
        out = {"T_err_mm": np.round((T - self.T_t) * 1e3, 1).tolist(),
               "depth_mm": {f: round(-P[2] * 1e3, 1) for f, P in Fs.items()},
               "tang_mm": {f: round(P[1] * 1e3, 1) for f, P in Fs.items()},
               "pad_gap_mm": {r: round(v * 1e3, 1) for r, v in dpad.items()},
               "other_clear_mm": round(dother * 1e3, 1),
               "thumb_n_z": round(float(N["thumb"][2]), 2),
               "fing_n_dot": {f: round(float(N[f] @ self.n_wall), 2) for f in Fs},
               "thumb_deg": {j: round(math.degrees(q[f"{self.side}_{j}"]), 1) for j in _VARS[:5]},
               "L_dot": round(float((Wr.R @ self.L_loc) @ self.L_des), 2),
               "N_dot": round(float((Wr.R @ self.N_loc) @ self.N_des), 2),
               "cost": round(float(self.cost(x)), 4), "_W": Wr}
        return out

    def _open(self, d_thumb, d_fing, dx_thumb=0.004, f_dir=None):
        """f_dir: the fingers' offset direction for d_fing < 0 (default: along the wall normal)."""
        """Hand posture with the wrist where it is at the grip: thumb pad d_thumb above the top, finger pads d_fing out
        from the wall (a small solve over the same 12 variables)."""
        from scipy.optimize import minimize
        Wr = self.W_rim
        T_o = self.T_t + np.array([dx_thumb, 0.0, d_thumb])
        Fgrip = {}
        W, P, N = self._fk(self.q_grip)
        for f in ("index", "middle", "ring"):
            Fgrip[f] = Wr.R @ P[f] + Wr.p

        def cost(x):
            W, P, N = self._fk(self.qdict(x))
            T = Wr.R @ P["thumb"] + Wr.p
            c = 4e4 * float(np.sum((T - T_o) ** 2))
            for f in ("index", "middle", "ring"):
                Fo = (Fgrip[f] + d_fing * self.n_wall + np.array([0, 0, -0.004])) if (d_fing > 0 or f_dir is None) \
                    else (Fgrip[f] - d_fing * f_dir)
                c += 4e4 * float(np.sum((Wr.R @ P[f] + Wr.p - Fo) ** 2))
            c += 0.05 * float(np.sum(((x - self.x) / (_HI - _LO)) ** 2))
            return c
        r = minimize(cost, self.x, bounds=list(zip(_LO, _HI)), method="L-BFGS-B", options={"maxiter": 80})
        self._xo = r.x
        return self.qdict(r.x)

    # ---- PinchPickPlace shape protocol (q(w), frame(w)) ----------------------------------------------------------------
    W_GRASP = 0.03

    def q(self, w, fingers=4):
        """w = W_GRASP: the contact posture; w = W_GRASP + open_span: open; smaller w: squeezed past contact
        (extrapolated along the closing direction, clipped to the joint ranges)."""
        s = (float(w) - self.W_GRASP) / self.open_span
        if s >= 0:
            s = min(s, 1.5)
            x = self.x + s * (self.x_open - self.x)
            st = float(np.clip((s - self.thumb_lead) / (1.0 - self.thumb_lead), 0.0, 1.5))   # the thumb lands first
            x[:5] = self.x[:5] + st * (self.x_open[:5] - self.x[:5])
        else:
            x = self.x + min(-s * self.open_span / (self.W_GRASP - 0.004), 1.0) * (self.x_sq - self.x)
        return self.qdict(np.clip(x, _LO - 0.1, _HI + 0.15))

    open_span = 0.03
    thumb_lead = 0.7           # the thumb reaches its contact posture when the fingers are this fraction still open

    def frame(self, w=None):
        """(rim-frame origin, tangent, approach) in the wrist frame: _wrist_pose then returns W_rim at that azimuth."""
        Wr = self.W_rim
        c = Wr.R.T @ (np.zeros(3) - Wr.p)
        u = Wr.R.T @ np.array([0.0, 1.0, 0.0])
        a = Wr.R.T @ self.approach_rim
        return c, u, a

    approach_rim = np.array([-0.5, 0.0, -0.866])            # from above and outside, toward the bowl (rim frame)


def rim_grasps(ctx, side, obj, azimuths, shape=None, approach_deg=60.0):
    """Grasp candidates (PinchPickPlace's dict) at the given rim azimuths (deg, world): c = the rim origin, u = the
    tangent, a = the approach (approach_deg below horizontal, coming in from outside)."""
    sh = shape or RimShape.of(ctx, side, obj)
    a_r = math.radians(approach_deg)
    sh.approach_rim = np.array([-math.cos(a_r), 0.0, -math.sin(a_r)])   # 90: straight down (the thumb-inside grip)
    out = []
    for az in azimuths:
        F = rim_frame(sh.B, az)
        out.append({"c": F.p, "u": F.R[:, 1], "a": F.R @ sh.approach_rim, "w": sh.W_GRASP, "fingers": 4, "az": az})
    return out


def supports_under(ctx, obj):
    """Scene objects the bowl stands on (their keep-out would forbid the fingers on its lower wall): every other object
    whose AABB contains the bowl's centre in xy and whose top is within 2 cm under the bowl's base."""
    C = ctx.info["constants"]["objects"]
    o = ctx.scene.obj(obj)
    p = np.asarray(o.pos, float)
    out = []
    for n, c in C.items():
        if n == obj or "aabb" not in c and "size" not in c:
            continue
        try:
            on = ctx.scene.obj(n)
        except Exception:
            continue
        lo, hi = getattr(on, "aabb_lo", None), getattr(on, "aabb_hi", None)
        if lo is None:
            if "size" in c and n != obj:
                sz = np.asarray(c["size"], float)
                q = np.asarray(on.pos, float)
                lo, hi = q - sz, q + sz
            else:
                continue
        if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] and p[2] - 0.02 <= hi[2] <= p[2] + 0.005:
            out.append(n)
    return out


class RimPickPlace(PP.PinchPickPlace):
    """PinchPickPlace (reach with a via behind the table edge, close, force-loop grip, carry with an apex, servo,
    guarded set-down, open, retreat: one blended joint spline per phase) with the RimShape grip. grasp(ctx) -> the
    rim_grasps candidates (azimuths in preference order; the first whose whole chain solves is used). Extra args:
    shape_kw (RimShape keywords), supports (objects to drop from the keep-outs; default supports_under).
    Events: skill "pinch_pp" (as PinchPickPlace) + "rimgrip" (shape)."""

    def __init__(self, side, obj, grasp, goal, *, shape_kw=None, supports=None, **kw):
        kw.setdefault("flip", False)
        kw.setdefault("pre", 0.07)
        kw.setdefault("grip_load", 6.0)
        kw.setdefault("trunk", True)
        kw.setdefault("v_close", 0.05)
        super().__init__(side, obj, grasp, goal, **kw)
        self.shape_kw, self.supports = dict(shape_kw or {}), supports
        self._rim = None

    @property
    def shape(self):
        return self._rim

    @shape.setter
    def shape(self, v):
        pass

    def _ik(self, ctx, pose, hand_q, restart):
        kin = ctx.kin
        names = [n for n in kin.actuator_names if (n.startswith(self.side + "_") and not PP._is_hand(n))
                 or n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        held = kin.get(names)
        ko = kin.default_keep_outs(ctx.scene, self.side, grasp=(self.obj, *self._sup), **self.keep_out_kw)
        sol = kin.solve(self.side, pose, trunk=self.trunk, keep_out=ko, hand_q=hand_q, iters=200, restarts=restart,
                        w_center=3e-3)
        other = "L_" if self.side == "R" else "R_"
        q = {k: float(v) for k, v in sol.targets.items() if not k.startswith(other) and not PP._is_hand(k)}
        return sol, {**held, **q}

    def start(self, ctx) -> None:
        self._sup = tuple(self.supports if self.supports is not None else supports_under(ctx, self.obj))
        sh = self._rim = self.shape_cls.of(ctx, self.side, self.obj, **self.shape_kw)
        rep = {k: v for k, v in sh.report.items() if not k.startswith("_")}
        ctx.mark(skill="rimgrip", side=self.side, obj=self.obj, event="shape", supports=list(self._sup),
                 **{k: (v if not isinstance(v, dict) else {a: float(b) for a, b in v.items()}) for k, v in rep.items()})
        self.open_margin = sh.open_span
        self.squeeze_max = sh.W_GRASP - 0.004
        super().start(ctx)
        ctx.mark(skill="rimgrip", event="poses", az=self.grasp(ctx)[self._ci]["az"] if hasattr(self, "_ci") else None,
                 Wg=np.round(self.poses[1].p, 4).tolist(), Wpre=np.round(self.poses[0].p, 4).tolist(),
                 Whov=np.round(self.poses[3].p, 4).tolist())
        self._lost_t = None

    def step(self, ctx):
        """The close phase (thumb first, via RimShape.q) waits for the grip: F >= close_frac x the target with the
        thumb on (>= thumb_N), or close_max_s; the other phases are PinchPickPlace's."""
        if self.phase in ("carry", "servo", "down") and self.phase != "down":
            F = self._F(ctx)
            if F < self.lost_N:
                self._lost_t = ctx.t if self._lost_t is None else self._lost_t
                if ctx.t - self._lost_t > self.lost_s:
                    # the object is no longer in the hand: no servo onto it (it would ram the bowl); open and retreat
                    ctx.mark(skill="rimgrip", event="lost", phase=self.phase, F=round(F, 2))
                    self.y_rel = [float(v) for v in PP.commanded(ctx, self.names).values()]
                    ctx.kin.sync(ctx.obs["mj_qpos"])        # the private model is NOT synced per tick: read the real wrist
                    ctx.kin._fk()
                    W = ctx.kin.wrist(self.side)
                    up, _, _ = self._chain(ctx, [Pose(np.asarray(W.p, float) + np.array([0.0, 0.0, 0.08]), W.R)],
                                           [self.q_open])
                    self.qs = list(self.qs[:5]) + [up[0]]          # retreat straight up from where the hand is
                    self.phase, self.t0 = "retreat", ctx.t
                    self.q_open = PP.commanded(ctx, list(self.q_open))   # keep the hand as it is (no fingers swung out)
                    return PP.Status.RUNNING
            else:
                self._lost_t = None
        if self.phase != "close":
            return super().step(ctx)
        from hoigenbench.skills.reach import hand_forces
        t = ctx.t
        self._arm(ctx, self._spl_reach(self.Tr))
        hf = hand_forces(ctx, self.side, self.obj)
        F = float(sum(hf.values()))
        Ft = float(sum(v for k_, v in hf.items() if "Thumb" in k_))
        if not hasattr(self, "ap"):
            self.ap = self.w + self.open_margin
        if F < 0.5 and self.ap > self.w - 0.002 and not getattr(self, "_touched", False):
            self.ap -= self.v_close * ctx.dt
            PP.write(ctx, self.shape.q(self.ap, self.nf))
        else:
            self._touched = True
            self._grip(ctx)
            tgt = self.grip_load * self.mass * 9.81
            if (F >= self.close_frac * tgt and Ft >= self.thumb_N) or t - self.t0 > self.close_max_s:
                ctx.mark(skill=self.name, event="closed", F=round(F, 1), F_thumb=round(Ft, 1),
                         squeeze_mm=round(self.sq * 1e3, 1), forces={k_[-8:]: round(v, 1) for k_, v in hf.items()})
                qs = self.qs
                self.phase, self.t0 = "carry", t
                self._spl_carry = self._spline([qs[1], qs[2], qs[3]],
                                               [(0.0, 0.62 * self.Tc), (0.38 * self.Tc, 0.62 * self.Tc)])
                self.q_hov, self.q_down = qs[3], qs[4]
        return PP.Status.RUNNING

    close_frac, thumb_N, close_max_s = 0.85, 1.0, 3.5
    shape_cls = RimShape               # InRimShape (thumb inside a hollow bowl) via a subclass / attribute
    hand_stiff = 1.5

    def _grip(self, ctx):
        super()._grip(ctx)
        ctx.cmd.stiff(f"{self.side}_hand", self.hand_stiff)
    lost_N, lost_s = 0.3, 0.25


# ---- two-hand side hold: each hand a rim grip, at opposite azimuths ------------------------------------------------------
_TRUNK = ("Spine1", "Spine2", "Chest")


class RimPair(PP.Skill):
    """Both hands hold the bowl from its sides (the task text's 'both hands hold it from the sides'): each hand a
    RimShape grip (thumb pad on the rim top, finger pads on the flared outer wall) at opposite azimuths, so the two
    inward finger pushes balance each other through the bowl and neither hand has to carry the tipping moment.
    Plan-time: ONE joint chain for both arms and the trunk (each knot: the lead side solved with the trunk, then the
    other side with the trunk and keep_other, so both wrists are met by one trunk posture), so one joint spline drives
    both arms through reach / lift / carry and the hands stay a rigid distance apart. Phases: reach (both hands open on
    the way) -> close (thumb first, per-hand force loop, waits for BOTH hands) -> carry (lift to an apex, hover over the
    goal) -> guarded descent until the support carries the bowl -> open -> retreat up. 'lost' (no hand force for
    lost_s in the carry): open where the hands are and retreat straight up. Events (skill "rimpair"): plan, closed,
    touch, released, lost.
    STATUS (2026-11-21): NOT YET WORKING. pet_water_bowl stays at E1. The reach fails:
    the left hand on the bowl's left side is at full extension, the lifted knots are out of IK, and the sim trunk
    under-rotates (Chest_rot commanded -15, reached -6 deg)."""
    name = "rimpair"

    def __init__(self, obj, goal, *, az=None, shape_kw=None, supports=("mat",), approach_deg=75.0, pre=0.10,
                 grip_load=4.0, apex=0.07, hover=0.03, T_carry=None, v_down=0.05, v_close=0.05, retreat=0.08,
                 stiff_arm=1.1, hand_stiff=1.5, trunk=True, lead="L", close_max_s=3.0, timeout_s=25.0,
                 solve_kw=None):
        self.obj, self.goal = obj, goal
        self.az = dict(az or {"L": -180.0, "R": 0.0})
        self.shape_kw, self.supports = dict(shape_kw or {}), tuple(supports)
        self.approach_deg, self.pre, self.grip_load, self.apex, self.hover = approach_deg, pre, grip_load, apex, hover
        self.T_carry, self.v_down, self.v_close, self.retreat = T_carry, v_down, v_close, retreat
        self.stiff_arm, self.hand_stiff, self.trunk, self.close_max_s = stiff_arm, hand_stiff, trunk, close_max_s
        self.order = (lead, "R" if lead == "L" else "L")
        self.claims = ("L_arm", "L_hand", "R_arm", "R_hand") + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s
        self.t_expected_end = None
        self.solve_kw = dict(solve_kw or {})          # extra kin.solve keywords for the trunk solves (e.g. w_trunk)

    close_frac, thumb_N, lost_N, lost_s, open_span = 0.85, 0.8, 0.3, 0.25, 0.03

    # ---- plan-time ---------------------------------------------------------------------------------------------------
    def _chain(self, ctx, poses, hqs, via_first=False):
        """poses / hqs: {side: [Pose ...]} / {side: [hand q ...]} -> list of joint dicts (both arms + trunk).
        via_first: knot 0 is the lift-off via over the table edge (arms only, position first: w_rot 0.1)."""
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        out, errs = [], []
        for i in range(len(poses["L"])):
            e = []
            for j, s in enumerate(self.order):
                ko = kin.default_keep_outs(ctx.scene, s, grasp=(self.obj, *self.supports))
                via = via_first and i == 0
                tr = self.trunk and not via
                sol = kin.solve(s, poses[s][i], trunk=tr, keep_out=ko, hand_q=hqs[s][i], iters=200,
                                restarts=True, w_center=3e-3, keep_other=(j == 1 and tr), w_rot=0.1 if via else 0.5,
                                **(self.solve_kw if tr else {}))
                kin.set_commanded(sol.targets)
                e.append(round(float(sol.pos_err_m) * 1e3, 1))
            # the lead side's wrist after the second solve (keep_other moved its joints)
            kin._fk()
            e.append(round(float(np.linalg.norm(kin.wrist(self.order[0]).p - poses[self.order[0]][i].p)) * 1e3, 1))
            out.append(kin.get(self.names))
            errs.append(e)
        kin.sync(ctx.obs["mj_qpos"])
        return out, errs

    def _spline(self, knots, timing):
        Y = np.array([[k[n] for n in self.names] for k in knots])
        D = np.diff(Y, axis=0)

        def f(tau, Y=Y, D=D, timing=list(timing)):
            y = Y[0].copy()
            for d, (t0, T) in zip(D, timing):
                y = y + d * PP._M.minjerk(float(np.clip((tau - t0) / T, 0.0, 1.0)))
            return y
        f.T = max(t0 + T for t0, T in timing)
        return f

    def start(self, ctx) -> None:
        from hoigenbench.skills.motion import _exp, _rotvec
        from hoigenbench.skills.reach import Reach
        kin = ctx.kin
        arm = ("clav", "shoulder", "elbow", "forearm", "wrist")
        self.names = [n for n in kin.actuator_names if (n[:2] in ("L_", "R_") and not PP._is_hand(n)
                                                        and n.split("_")[1] in arm)
                      or (self.trunk and n.split("_")[0] in _TRUNK)]
        o = ctx.scene.obj(self.obj)
        self.mass = float(ctx.info["constants"]["objects"][self.obj].get("mass", o.mass))
        p0, R0 = np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()
        G = self.goal(ctx)
        dR = np.asarray(G.R, float) @ R0.T
        up = np.array([0.0, 0.0, 1.0])
        self.S, P, H = {}, {}, {}
        self.w, self.ap, self.touched, self.ok = {}, {}, {}, {}
        tz = float(ctx.scene.table_z)
        edge = float(Reach._edge_y(ctx))
        kin.sync(ctx.obs["mj_qpos"])
        kin._fk()
        W0 = {s: kin.wrist(s) for s in "LR"}
        for s in "LR":
            sh = self.S[s] = RimShape.of(ctx, s, self.obj, **self.shape_kw)
            g = rim_grasps(ctx, s, self.obj, [self.az[s]], shape=sh, approach_deg=self.approach_deg)[0]
            w = self.w[s] = sh.W_GRASP
            Wg = PP._wrist_pose(sh, w, g["c"], g["u"], g["a"])
            a = FH.unit(np.asarray(g["a"], float))
            Wpre = Pose(Wg.p - self.pre * a, Wg.R)
            move = lambda Wp, pg: Pose(pg + dR @ (Wp.p - p0), dR @ Wp.R)
            Wdown = move(Wg, np.asarray(G.p, float))
            Whov = Pose(Wdown.p + self.hover * up, Wdown.R)
            mid = 0.5 * (Wg.p + Whov.p)
            mid[2] = max(Wg.p[2], Whov.p[2]) + self.apex
            Wmid = Pose(mid, _exp(0.5 * _rotvec(Whov.R @ Wg.R.T)) @ Wg.R)
            Wret = Pose(Wdown.p + self.retreat * up - 0.04 * a, Wdown.R)
            # via over the table edge: behind the pre pose when it lies on the hand's own side (no sweep over the bowl),
            # else a quarter of the way across (a cross-body via low in front of the chest meets the torso keep-out)
            own = (Wpre.p[0] - W0[s].p[0]) * (1.0 if s == "R" else -1.0) > 0.0
            vx = Wpre.p[0] if own else W0[s].p[0] + 0.25 * (Wpre.p[0] - W0[s].p[0])
            pv = np.array([vx, min(W0[s].p[1], edge - 0.13),
                           max(tz + 0.14, Wpre.p[2] - 0.01)])
            Wv = Pose(pv, _exp(0.5 * _rotvec(Wpre.R @ W0[s].R.T)) @ W0[s].R)
            P[s] = [Wv, Wpre, Wg, Wmid, Whov, Wdown, Wret]
            qo, qg = sh.q(w + self.open_span), sh.q(w + 0.004)
            H[s] = [qo, qo, qg, qg, qg, qg, qo]
            self.ap[s], self.touched[s], self.ok[s] = w + self.open_span, False, False
        self.q_open = {s: H[s][0] for s in "LR"}
        self.h_start = {s: PP.commanded(ctx, list(self.q_open[s])) for s in "LR"}
        qs, errs = self._chain(ctx, P, H, via_first=True)
        self.qs, self.poses, self.G = qs, P, G
        q_start = PP.commanded(ctx, self.names)
        d1 = max(float(np.linalg.norm(P[s][0].p - W0[s].p)) for s in "LR")
        d2 = max(float(np.linalg.norm(P[s][1].p - P[s][0].p)) for s in "LR")
        T1, T2 = 0.5 + 1.5 * d1, 0.6 + 1.5 * d2
        self._spl_reach = self._spline([q_start, qs[0], qs[1], qs[2]],
                                       [(0.0, T1), (0.75 * T1, T2), (0.75 * T1 + 0.93 * T2, 0.7)])
        self.Tr = self._spl_reach.T
        dcar = max(float(np.linalg.norm(P[s][3].p - P[s][2].p) + np.linalg.norm(P[s][4].p - P[s][3].p)) for s in "LR")
        self.Tc = self.T_carry or max(1.6, 1.0 + 2.5 * dcar)
        self.phase, self.t0 = "reach", ctx.t
        self.t_expected_end = ctx.t + self.Tr + 1.0 + self.Tc + 2.0
        ctx.mark(skill=self.name, event="plan", az=self.az, ik_err_mm=errs, T_reach=round(self.Tr, 2),
                 T_carry=round(self.Tc, 2), Wg={s: np.round(P[s][2].p, 3).tolist() for s in "LR"},
                 shape={s: {k: v for k, v in self.S[s].report.items() if k in ("depth_mm", "pad_gap_mm", "thumb_deg")}
                        for s in "LR"})

    # ---- run-time ----------------------------------------------------------------------------------------------------
    def _arm(self, ctx, y):
        PP.write(ctx, {n: float(v) for n, v in zip(self.names, y)})
        for s in "LR":
            ctx.cmd.stiff(f"{s}_arm", self.stiff_arm)

    def _forces(self, ctx, s):
        hf = PP.hand_forces(ctx, s, self.obj)
        return float(sum(hf.values())), float(sum(v for k, v in hf.items() if "Thumb" in k)), hf

    def _grip(self, ctx, s, F):
        tgt = self.grip_load * self.mass * 9.81
        d = float(np.clip(2e-3 * (tgt - F), -0.03, 0.03)) * ctx.dt
        w = self.w[s]
        self.ap[s] = float(np.clip(self.ap[s] - d, w - (w - 0.004), w + self.open_span))
        PP.write(ctx, self.S[s].q(self.ap[s]))
        ctx.cmd.stiff(f"{s}_hand", self.hand_stiff)

    def _hold(self, ctx):
        Fs = {}
        for s in "LR":
            F, Ft, _ = self._forces(ctx, s)
            self._grip(ctx, s, F)
            Fs[s] = F
        return Fs

    def step(self, ctx):
        t = ctx.t
        qs = self.qs
        if self.phase == "reach":
            self._arm(ctx, self._spl_reach(t - self.t0))
            u = PP._M.minjerk(min(1.0, (t - self.t0) / (0.7 * self.Tr)))
            for s in "LR":
                PP.write(ctx, PP.blend_q(self.h_start[s], self.q_open[s], u))
            if t - self.t0 >= self.Tr:
                self.phase, self.t0 = "close", t
        elif self.phase == "close":
            self._arm(ctx, self._spl_reach(self.Tr))
            tgt = self.grip_load * self.mass * 9.81
            rep = {}
            for s in "LR":
                F, Ft, hf = self._forces(ctx, s)
                if not self.touched[s] and F < 0.5 and self.ap[s] > self.w[s] - 0.002:
                    self.ap[s] -= self.v_close * ctx.dt
                    PP.write(ctx, self.S[s].q(self.ap[s]))
                    ctx.cmd.stiff(f"{s}_hand", self.hand_stiff)
                else:
                    self.touched[s] = True
                    self._grip(ctx, s, F)
                self.ok[s] = F >= self.close_frac * tgt and Ft >= self.thumb_N
                rep[s] = {"F": round(F, 1), "Ft": round(Ft, 1), "sq_mm": round((self.w[s] - self.ap[s]) * 1e3, 1),
                          "links": {k[-8:]: round(v, 1) for k, v in hf.items() if v > 0.2}}
            if all(self.ok.values()) or t - self.t0 > self.close_max_s:
                ctx.mark(skill=self.name, event="closed", t_close=round(t - self.t0, 2), **rep)
                self._spl_carry = self._spline([qs[2], qs[3], qs[4]],
                                               [(0.0, 0.62 * self.Tc), (0.38 * self.Tc, 0.62 * self.Tc)])
                self.phase, self.t0, self._lost_t = "carry", t, None
        elif self.phase == "carry":
            self._arm(ctx, self._spl_carry(t - self.t0))
            Fs = self._hold(ctx)
            if self._check_lost(ctx, Fs):
                return PP.Status.RUNNING
            if t - self.t0 >= self.Tc:
                self.phase, self.t0, self.zd = "down", t, 0.0
        elif self.phase == "down":
            self.zd += self.v_down * ctx.dt * PP._M.minjerk(min(1.0, (t - self.t0) / 0.25))
            f = self.zd / max(self.hover, 1e-3)
            self._arm(ctx, [qs[4][n] + f * (qs[5][n] - qs[4][n]) for n in self.names])
            self._hold(ctx)
            Fsup = PP.support_force_ext(ctx, self.obj)
            if Fsup > 0.5 * self.mass * 9.81 or f > 2.0:
                ctx.mark(skill=self.name, event="touch", support_N=round(Fsup, 2), f=round(f, 2))
                self.phase, self.t0, self.f_end = "open", t, f
                self.y_rel = [qs[4][n] + f * (qs[5][n] - qs[4][n]) for n in self.names]
                self.h_rel = {s: PP.commanded(ctx, list(self.q_open[s])) for s in "LR"}
        elif self.phase == "open":
            self._arm(ctx, self.y_rel)
            u = PP._M.minjerk((t - self.t0) / 0.35)
            for s in "LR":
                PP.write(ctx, PP.blend_q(self.h_rel[s], self.q_open[s], u))
            F = sum(self._forces(ctx, s)[0] for s in "LR")
            if u >= 1.0 and (F < 0.1 or t - self.t0 > 0.9):
                ctx.mark(skill=self.name, event="released", F=round(F, 2))
                self.phase, self.t0 = "retreat", t
        elif self.phase == "retreat":
            u = PP._M.minjerk((t - self.t0) / 0.6)
            q_ret = self.q_ret if hasattr(self, "q_ret") else qs[6]
            self._arm(ctx, [a + u * (q_ret[n] - a) for a, n in zip(self.y_rel, self.names)])
            for s in "LR":
                PP.write(ctx, self.q_open[s])
            if u >= 1.0:
                return PP.Status.DONE
        return PP.Status.RUNNING

    def _check_lost(self, ctx, Fs):
        if sum(Fs.values()) >= self.lost_N:
            self._lost_t = None
            return False
        self._lost_t = ctx.t if self._lost_t is None else self._lost_t
        if ctx.t - self._lost_t <= self.lost_s:
            return False
        ctx.mark(skill=self.name, event="lost", phase=self.phase, F={s: round(v, 2) for s, v in Fs.items()})
        self.y_rel = [float(v) for v in PP.commanded(ctx, self.names).values()]
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])          # the private model is not synced per tick: the REAL wrists
        kin._fk()
        P = {s: [Pose(np.asarray(kin.wrist(s).p, float) + np.array([0.0, 0.0, 0.08]), kin.wrist(s).R)] for s in "LR"}
        H = {s: [PP.commanded(ctx, list(self.q_open[s]))] for s in "LR"}
        (self.q_ret,), _ = self._chain(ctx, P, H)
        self.q_open = {s: H[s][0] for s in "LR"}
        self.phase, self.t0 = "retreat", ctx.t
        return True


# ---- one-hand SPAN grip from above ----------------------------------------------------------------------------------------
# How a seated person picks up a small flared bowl with one hand when the rim pinch is weak: the hand comes down over
# the bowl, palm down, the thumb pad on the near outer wall and the finger pads over the far outer wall, both a little
# below the rim. On a flared wall (wider at the rim) every pad normal points in AND up, so the inward squeeze itself
# carries the weight (no friction needed) and the bowl cannot tip about the grip: the two pad groups are a diameter
# apart, with the COM between and below them.
_S_LO = np.array([0.0, -0.4, -0.1, -0.1, -0.1, -0.1, 0.0, -0.1, 0.0, -0.1, 0.0, -0.25])
_S_HI = np.array([1.3, 0.9, 1.4, 0.50, 0.75, 1.57, 1.7, 1.57, 1.7, 1.57, 1.7, 0.25])
_S_X0 = np.array([0.3, 0.6, 0.5, 0.1, 0.3, 0.5, 0.7, 0.5, 0.7, 0.5, 0.7, 0.1])


class SpanShape(RimShape):
    """Span grip posture + wrist pose in the BOWL frame G (origin: the axis at the rim top; x = thumb -> fingers,
    z up). Variables: the 12 hand variables + the wrist pose (6). Same protocol as RimShape (q(w), frame(w), report)."""
    W_GRASP = 0.04
    open_span = 0.04
    thumb_lead = 0.0
    approach_rim = np.array([0.0, 0.0, -1.0])

    def __init__(self, ctx, side, obj, *, depth=0.022, win=0.008, clear=0.003, open_r=0.022, open_up=0.004, sq_r=0.030,
                 iters=150, yaw_seeds=(20.0, 50.0, -10.0), wrist0=(-0.085, 0.0, 0.05), pitch0=15.0, top_clear=0.004,
                 w_bal=30.0):
        import mujoco as mj
        from scipy.optimize import minimize
        from hoigenbench.skills.motion import _exp
        self.mj = mj
        self.ctx, self.side, self.obj = ctx, side, obj
        self.B = B = bowl_geom(ctx, obj)
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        self.depth, self.win, self.clear, self.top_clear, self.w_bal = depth, win, clear, top_clear, w_bal
        k, S, m = ctx.kin, _SN[side], ctx.kin.m
        pads = {"thumb": f"{S}HandThumb3_pad", "index": f"{S}HandIndex4_pad", "middle": f"{S}HandMiddle4_pad",
                "ring": f"{S}HandRing4_pad", "little": f"{S}HandPinky4_pad"}
        bid = {r: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b) for r, b in pads.items()}
        self.pad_geoms = {r: [g for g in range(m.ngeom) if m.geom_bodyid[g] == b] for r, b in bid.items()}
        padset = {g for v in self.pad_geoms.values() for g in v}
        self.other_geoms = [g for g in range(m.ngeom) if m.geom_contype[g]
                            and (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith(f"{S}Hand")
                            and g not in padset]
        self.dist_bodies = {r: f"{S}Hand{b}" for r, b in (("thumb", "Thumb3"), ("index", "Index4"), ("middle", "Middle4"),
                                                          ("ring", "Ring4"), ("little", "Pinky4"))}
        self.pads = pads
        self.lo = {n: float(m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{side}_{n}")][0]) for n in _VARS[:5]}
        self.hi = {n: float(m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{side}_{n}")][1]) for n in _VARS[:5]}
        self._ft = np.zeros(6)
        k.sync(self.q0)
        k._fk()
        g = B["geom"]
        self._hull0 = (np.asarray(k.d.geom_xpos[g], float).copy(), np.asarray(k.d.geom_xmat[g], float).reshape(3, 3).copy())
        self.Gp = np.array([B["c"][0], B["c"][1], B["top"]])
        W = k.wrist(side)
        mk = W.R.T @ (k.body_pose(f"{S}HandMiddle1").p - W.p)
        self.L_loc = FH.unit(mk)
        k.set_commanded({f"{side}_middle_mcp_flex": 1.4, f"{side}_middle_curl": 0.2})
        k._fk()
        W = k.wrist(side)
        tip = W.R.T @ (k.body_pose(f"{S}HandMiddle4").p - W.p)
        v = tip - mk
        self.N_loc = FH.unit(v - (v @ self.L_loc) * self.L_loc)
        A = np.stack([self.L_loc, self.N_loc, np.cross(self.L_loc, self.N_loc)], 1)
        best = None
        for yaw in yaw_seeds:
            # palm down, the long axis from the thumb side to the finger side, the wrist a little raised (pitch0),
            # turned by yaw about z (the thumb sits on the hand's radial side, so the grip axis is not the long axis)
            pb = math.radians(pitch0)
            Ld, Nd = np.array([math.cos(pb), 0.0, -math.sin(pb)]), np.array([-math.sin(pb), 0.0, -math.cos(pb)])
            sg = 1.0 if side == "R" else -1.0
            Rz = _exp(np.array([0.0, 0.0, math.radians(sg * yaw)]))
            R0 = Rz @ np.stack([Ld, Nd, np.cross(Ld, Nd)], 1) @ A.T
            self._R0, self._p0 = R0, Rz @ np.asarray(wrist0, float)
            x0 = np.concatenate([_S_X0, np.zeros(6)])
            lo = np.concatenate([_S_LO, [-0.06] * 3, [-0.8] * 3])
            hi = np.concatenate([_S_HI, [0.06] * 3, [0.8] * 3])
            r = minimize(self.cost, x0, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": iters})
            if best is None or r.fun < best[0].fun:
                best = (r, R0, self._p0, yaw)
        r, self._R0, self._p0, self.yaw = best
        self.x = r.x[:12].copy()
        self.xw = r.x[12:].copy()
        self.W_rim = self._W(r.x)
        self.report = self.audit(r.x)
        self.report["yaw_seed"] = self.yaw
        self.q_grip = self.qdict(self.x)
        self.x_open = self._move(open_r, open_up)
        self.q_open = self.qdict(self.x_open)
        self.report["open_clear_mm"] = self._clear_of(self.x_open)
        self.x_sq = self._move(-sq_r, 0.0)
        self.q_sq = self.qdict(self.x_sq)
        k.sync(self.q0)

    def _W(self, x):
        from hoigenbench.skills.motion import _exp
        return Pose(self._p0 + x[12:15], _exp(np.asarray(x[15:18], float)) @ self._R0)

    def _place(self, W_world, Wr):
        m, d, g = self.ctx.kin.m, self.ctx.kin.d, self.B["geom"]
        Hp, HR = self._hull0
        hp = Hp - self.Gp
        wp, wR = Wr.R.T @ (hp - Wr.p), Wr.R.T @ HR
        d.geom_xpos[g] = W_world.p + W_world.R @ wp
        d.geom_xmat[g] = (W_world.R @ wR).reshape(-1)

    def _terms(self, x, Wr=None):
        q = self.qdict(x[:12])
        W, P, N = self._fk(q)
        Wr = Wr or self._W(x)
        self._place(W, Wr)
        Pg = {r: Wr.R @ p + Wr.p for r, p in P.items()}
        Ng = {r: Wr.R @ n for r, n in N.items()}
        dpad = {r: min(self._dist(g) for g in gs) for r, gs in self.pad_geoms.items()}
        dother = min(self._dist(g) for g in self.other_geoms)
        return q, Wr, Pg, Ng, dpad, dother

    def _wall_n(self, p):
        """Outward normal of the outer wall at the azimuth of p (G frame)."""
        sl = self.B["slope"]
        er = FH.unit(np.array([p[0], p[1], 0.0]))
        return math.cos(sl) * er + np.array([0.0, 0.0, -math.sin(sl)])

    def cost(self, x):
        q, Wr, P, N, dpad, dother = self._terms(x)
        c = 0.0
        ers = {}
        for r in ("thumb", "index", "middle", "ring"):
            dep = -P[r][2]
            c += 1e5 * dpad[r] ** 2
            c += 1e4 * (max(0.0, self.depth - self.win - dep) ** 2 + max(0.0, dep - self.depth - self.win) ** 2)
            c += 0.3 * (1.0 + float(N[r] @ self._wall_n(P[r])))
            ers[r] = FH.unit(np.array([P[r][0], P[r][1], 0.0]))
        # the thumb opposes the fingers (inward pushes balance): thumb at az 180, the fingers' mean at az 0
        ef = FH.unit(ers["index"] + ers["middle"] + ers["ring"])
        c += self.w_bal * (float(np.sum((ers["thumb"] + ef) ** 2)) + (1.0 - ef[0]))
        ty = [P[f][1] for f in ("index", "middle", "ring")]
        c += 1e4 * sum(max(0.0, 0.016 - abs(a - b)) ** 2 for a, b in ((ty[0], ty[1]), (ty[1], ty[2])))
        c += 1e5 * max(0.0, self.clear - dother) ** 2 + 1e5 * max(0.0, 0.001 - dpad["little"]) ** 2
        for j, (lo, hi) in THUMB_PAD_WIN.items():
            v = math.degrees(q[f"{self.side}_{j}"])
            c += 1e-3 * (max(0.0, lo + 3 - v) ** 2 + max(0.0, v - hi + 3) ** 2)
        for j in _VARS[:3]:
            v = q[f"{self.side}_{j}"]
            mrg = min(v - self.lo[j], self.hi[j] - v)
            c += 50.0 * max(0.0, math.radians(8) - mrg) ** 2
        c += 0.02 * float(np.sum(((x[:12] - _S_X0) / (_S_HI - _S_LO)) ** 2))
        return c

    def audit(self, x):
        q, Wr, P, N, dpad, dother = self._terms(x)
        az = {r: round(math.degrees(math.atan2(P[r][1], P[r][0])), 1) for r in ("thumb", "index", "middle", "ring", "little")}
        return {"depth_mm": {r: round(-P[r][2] * 1e3, 1) for r in P}, "az_deg": az,
                "pad_gap_mm": {r: round(v * 1e3, 1) for r, v in dpad.items()}, "other_clear_mm": round(dother * 1e3, 1),
                "n_dot": {r: round(float(N[r] @ self._wall_n(P[r])), 2) for r in P},
                "thumb_deg": {j: round(math.degrees(q[f"{self.side}_{j}"]), 1) for j in _VARS[:5]},
                "x": np.round(x[:12], 3).tolist(), "wrist_G": np.round(Wr.p, 4).tolist(),
                "L_G": np.round(Wr.R @ self.L_loc, 2).tolist(), "N_G": np.round(Wr.R @ self.N_loc, 2).tolist(),
                "span_mm": round(float(np.linalg.norm(P["thumb"] - P["middle"])) * 1e3, 1),
                "cost": round(float(self.cost(x)), 4)}

    def _clear_of(self, xh):
        q, Wr, P, N, dpad, dother = self._terms(np.concatenate([xh, self.xw]), Wr=self.W_rim)
        return {"pads": {r: round(v * 1e3, 1) for r, v in dpad.items()}, "other": round(dother * 1e3, 1),
                "r_mm": {r: round(float(np.hypot(P[r][0], P[r][1])) * 1e3, 1) for r in P}}

    def _move(self, d_r, d_up):
        """Hand posture with the wrist as at the grip and every pad moved radially by d_r (+ out) and up by d_up."""
        from scipy.optimize import minimize
        Wr = self.W_rim
        W, P, N = self._fk(self.q_grip)
        T = {}
        for r in ("thumb", "index", "middle", "ring"):
            p = Wr.R @ P[r] + Wr.p
            T[r] = p + d_r * FH.unit(np.array([p[0], p[1], 0.0])) + np.array([0.0, 0.0, d_up])

        def cost(x):
            W, P, N = self._fk(self.qdict(x))
            c = sum(4e4 * float(np.sum((Wr.R @ P[r] + Wr.p - T[r]) ** 2)) for r in T)
            return c + 0.05 * float(np.sum(((x - self.x) / (_S_HI - _S_LO)) ** 2))
        r = minimize(cost, self.x, bounds=list(zip(_S_LO, _S_HI)), method="L-BFGS-B", options={"maxiter": 80})
        return r.x

    def q(self, w, fingers=4):
        s = (float(w) - self.W_GRASP) / self.open_span
        if s >= 0:
            x = self.x + min(s, 1.3) * (self.x_open - self.x)
        else:
            x = self.x + min(-s * self.open_span / (self.W_GRASP - 0.004), 1.0) * (self.x_sq - self.x)
        return self.qdict(np.clip(x, _S_LO - 0.1, _S_HI + 0.1))

    def frame(self, w=None):
        Wr = self.W_rim
        return Wr.R.T @ (-Wr.p), Wr.R.T @ np.array([1.0, 0.0, 0.0]), Wr.R.T @ self.approach_rim


def span_grasps(ctx, side, obj, headings, shape=None, **kw):
    """Grasp candidates for the span grip: heading = world direction (deg, about z) of the thumb -> fingers axis."""
    sh = shape or SpanShape.of(ctx, side, obj, **kw)
    c = np.array([sh.B["c"][0], sh.B["c"][1], sh.B["top"]])
    out = []
    for h in headings:
        a = math.radians(h)
        out.append({"c": c, "u": np.array([math.cos(a), math.sin(a), 0.0]), "a": np.array([0.0, 0.0, -1.0]),
                    "w": sh.W_GRASP, "fingers": 4, "az": h})
    return out


# ---- thumb-INSIDE rim grip of a hollow bowl ---------------------------------------------------------------------------------
# The text's grip ("the thumb inside, the fingers outside"): the thumb pad on the INNER wall just below the rim, the
# finger pads on the OUTER wall lower down. The bowl's tipping moment (COM one radius in from the grip) is carried by
# NORMAL forces: the thumb pushes the wall's top outward, the fingers push its lower part inward, a couple with arm
# a = the height between them (~25 mm): pinch ~ W x r / a ~ 2.5-3.5 x the weight, no friction needed for the moment.
# Needs a bowl whose wall the hands meet on both faces (cup `hollow`, or a ring of wall boxes with nothing inside).
def bowl_const(ctx, obj):
    """bowl_geom's dict from the object's constants (a cup-builder bowl: interior_profile, outer_radius, rim_z), for
    bowls without a hull mesh; adds 't' (wall thickness, m)."""
    c = ctx.info["constants"]["objects"][obj]
    o = ctx.scene.obj(obj)
    p = np.asarray(o.pos, float)
    (z0, rb), (z1, rt) = c["interior_profile"]
    sl = math.atan2(rt - rb, z1 - z0)
    t = (float(c["outer_radius"]) - rt) * math.cos(sl)
    return {"geom": -1, "top": float(p[2] + c["rim_z"]), "bot": float(p[2]), "r_top": float(c["outer_radius"]),
            "r_bot": float(rb + t / math.cos(sl)), "slope": sl, "c": p[:2].copy(), "body": -1, "t": float(t)}


class InRimShape(RimShape):
    """Rim grip with the thumb inside (see the section comment). Rim frame as RimShape (origin: the outer top edge at
    the grip azimuth, x radial out, z up). Analytic wall (a cone shell of thickness t): no hull geom needed.
    d_thumb / d_fing: pad depths below the rim (m); open_thumb / open_fing: pad clearances from the wall when open;
    sq: how far past contact each pad's target goes at full squeeze; palm_tilt: the long axis' lean from vertical
    (deg; the wrist above and outside the rim, the fingers pointing down along the wall)."""
    W_GRASP = 0.03
    open_span = 0.03
    thumb_lead = 0.0
    approach_rim = np.array([0.0, 0.0, -1.0])

    def __init__(self, ctx, side, obj, *, B=None, d_thumb=0.012, d_fing=0.034, pad_h=0.0055, clear=0.003,
                 open_thumb=0.014, open_fing=0.026, sq=0.012, palm_tilt=25.0, w_orient=0.5, iters=150, win=0.006,
                 over=None):
        """over (deg): the REACH-OVER form (the hand over the bowl, palm down, hooking the FAR rim: the long axis
        radially outward and `over` deg below horizontal; the forearm comes in low from the near side). None: the
        wrist above / outside the rim (palm_tilt)."""
        self.ctx, self.side, self.obj = ctx, side, obj
        self.B = B = dict(B) if B is not None else bowl_const(ctx, obj)
        self.t = t = float(B.get("t", 0.003))
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        self.pad_h, self.clear, self.win, self.d_fing, self.w_orient = pad_h, clear, win, d_fing, w_orient
        import mujoco as mj
        self.mj = mj
        k, S, m = ctx.kin, _SN[side], ctx.kin.m
        sl = B["slope"]
        self.n_wall = n = np.array([math.cos(sl), 0.0, -math.sin(sl)])
        on_out = lambda d: np.array([-d * math.tan(sl), 0.0, -d])
        self.T_t = on_out(d_thumb) - (t + pad_h) * n
        self.F_t = on_out(d_fing) + pad_h * n
        pads = {"thumb": f"{S}HandThumb3_pad", "index": f"{S}HandIndex4_pad", "middle": f"{S}HandMiddle4_pad",
                "ring": f"{S}HandRing4_pad", "little": f"{S}HandPinky4_pad"}
        self.pads = pads
        self.dist_bodies = {r: f"{S}Hand{b}" for r, b in (("thumb", "Thumb3"), ("index", "Index4"), ("middle", "Middle4"),
                                                          ("ring", "Ring4"), ("little", "Pinky4"))}
        padb = set(pads.values())
        self.other = []                       # (geom id, radius, half length) of the hand's non-pad colliders
        for g in range(m.ngeom):
            b = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            if m.geom_contype[g] and b.startswith(f"{S}Hand") and b not in padb:
                cap = m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE
                self.other.append((g, float(m.geom_size[g][0]), float(m.geom_size[g][1]) if cap else 0.0))
        self.lo = {n_: float(m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{side}_{n_}")][0]) for n_ in _VARS[:5]}
        self.hi = {n_: float(m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"{side}_{n_}")][1]) for n_ in _VARS[:5]}
        k.sync(self.q0)
        k._fk()
        W = k.wrist(side)
        mk = W.R.T @ (k.body_pose(f"{S}HandMiddle1").p - W.p)
        self.L_loc = FH.unit(mk)
        k.set_commanded({f"{side}_middle_mcp_flex": 1.4, f"{side}_middle_curl": 0.2})
        k._fk()
        W = k.wrist(side)
        v = W.R.T @ (k.body_pose(f"{S}HandMiddle4").p - W.p) - mk
        self.N_loc = FH.unit(v - (v @ self.L_loc) * self.L_loc)
        b = math.radians(palm_tilt)
        self.L_des = np.array([-math.sin(b), 0.0, -math.cos(b)])       # wrist above / outside, fingers pointing down
        self.N_des = np.array([-math.cos(b), 0.0, math.sin(b)])        # the palm faces the wall
        if over is not None:
            b = math.radians(over)
            self.L_des = np.array([math.cos(b), 0.0, -math.sin(b)])
            self.N_des = np.array([-math.sin(b), 0.0, -math.cos(b)])
        from scipy.optimize import minimize
        best = None
        for seed in (_X0, _X0 + np.array([0.3, 0.1, 0.3, 0, 0, -0.5, 0.0, -0.5, 0.0, -0.5, 0.0, 0.05]),
                     _X0 + np.array([-0.2, 0.2, 0.2, 0.1, 0.1, -0.8, -0.4, -0.8, -0.4, -0.8, -0.4, -0.05])):
            r = minimize(self.cost, np.clip(seed, _S_LO, _S_HI), bounds=list(zip(_S_LO, _S_HI)), method="L-BFGS-B",
                         options={"maxiter": iters})
            if best is None or r.fun < best.fun:
                best = r
        self.x = best.x
        self.report = self.audit(self.x)
        self.W_rim = self.report.pop("_W")
        self.q_grip = self.qdict(self.x)
        er = np.array([1.0, 0.0, 0.0])
        self.x_open = self._solve_move(-open_thumb * er + np.array([0, 0, 0.003]), open_fing * er)
        self.q_open = self.qdict(self.x_open)
        oc = self._clear(self.x_open)
        self.report["open_pads_mm"], self.report["open_other_mm"] = oc["pads_mm"], oc["other_mm"]
        self.x_sq = self._solve_move(sq * er, -sq * er)
        self.q_sq = self.qdict(self.x_sq)
        k.sync(self.q0)

    # signed distances (m) of a rim-frame point from the wall shell: > 0 outside the wall material
    def _shell(self, p):
        rho = math.hypot(p[0] + self.B["r_top"], p[1]) - self.B["r_top"]
        s_out = rho * self.n_wall[0] + p[2] * self.n_wall[2]
        s_in = -s_out - self.t
        return s_out, s_in

    def _sd(self, p):
        s_out, s_in = self._shell(p)
        d = max(s_out, s_in)
        return math.hypot(p[2], max(d, 0.0)) if p[2] > 0 else d

    def _wrist(self, P, N):
        Fc = (P["index"] + P["middle"] + P["ring"]) / 3.0
        Nf = FH.unit(N["index"] + N["middle"] + N["ring"])
        A = np.stack([FH.unit(Fc - P["thumb"]), 0.5 * N["thumb"], 0.5 * Nf], 1)
        Bm = np.stack([FH.unit(self.F_t - self.T_t), 0.5 * self.n_wall, -0.5 * self.n_wall], 1)
        U, _, Vt = np.linalg.svd(Bm @ A.T)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        return Pose(0.5 * (self.T_t + self.F_t) - R @ (0.5 * (P["thumb"] + Fc)), R)

    def _terms(self, x, Wr=None):
        q = self.qdict(x)
        W, P, N = self._fk(q)
        Wr = Wr or self._wrist(P, N)
        d = self.ctx.kin.d
        M = Wr.R @ W.R.T
        to = lambda pw: M @ (np.asarray(pw, float) - W.p) + Wr.p            # world (private model) -> rim frame
        Pg = {r: Wr.R @ p + Wr.p for r, p in P.items()}
        Ng = {r: Wr.R @ n for r, n in N.items()}
        dother = 1.0
        for g, rad, hl in self.other:
            c = to(d.geom_xpos[g])
            ax = M @ np.asarray(d.geom_xmat[g], float).reshape(3, 3)[:, 2]
            for s in ((-1.0, 0.0, 1.0) if hl > 0 else (0.0,)):
                dother = min(dother, self._sd(c + s * hl * ax) - rad)
        return q, Wr, Pg, Ng, dother

    def cost(self, x):
        q, Wr, P, N, dother = self._terms(x)
        T = P["thumb"]
        c = 4e4 * float(np.sum((T - self.T_t) ** 2)) + 1e5 * (self._shell(T)[1] - self.pad_h) ** 2
        c += 0.3 * (1.0 - float(N["thumb"] @ self.n_wall))
        for f in ("index", "middle", "ring"):
            dep = -P[f][2]
            c += 1e5 * (self._shell(P[f])[0] - self.pad_h) ** 2
            c += 1e4 * (max(0.0, self.d_fing - self.win - dep) ** 2 + max(0.0, dep - self.d_fing - self.win) ** 2)
            c += 0.3 * (1.0 + float(N[f] @ self.n_wall))
        sp = [P["index"][1], P["middle"][1], P["ring"][1]]
        c += 1e4 * sum(max(0.0, 0.016 - abs(a - b)) ** 2 for a, b in ((sp[0], sp[1]), (sp[1], sp[2])))
        c += 1e4 * (sum(sp) / 3.0 - T[1]) ** 2 * 0.25                    # the thumb opposite the fingers' middle
        c += self.w_orient * ((1.0 - float((Wr.R @ self.L_loc) @ self.L_des)) + (1.0 - float((Wr.R @ self.N_loc) @ self.N_des)))
        c += 1e5 * max(0.0, self.clear - dother) ** 2
        c += 1e5 * max(0.0, 0.001 + self.pad_h - self._shell(P["little"])[0]) ** 2 * (P["little"][2] < 0)
        for j, (lo, hi) in THUMB_PAD_WIN.items():
            v = math.degrees(q[f"{self.side}_{j}"])
            c += 1e-3 * (max(0.0, lo + 3 - v) ** 2 + max(0.0, v - hi + 3) ** 2)
        for j in _VARS[:3]:
            v = q[f"{self.side}_{j}"]
            mrg = min(v - self.lo[j], self.hi[j] - v)
            c += 50.0 * max(0.0, math.radians(8) - mrg) ** 2
        c += 0.02 * float(np.sum(((x - _X0) / (_HI - _LO)) ** 2))
        return c

    def audit(self, x):
        q, Wr, P, N, dother = self._terms(x)
        return {"T_err_mm": np.round((P["thumb"] - self.T_t) * 1e3, 1).tolist(),
                "depth_mm": {r: round(-p[2] * 1e3, 1) for r, p in P.items()},
                "tang_mm": {r: round(p[1] * 1e3, 1) for r, p in P.items()},
                "pad_gap_mm": {r: round((self._shell(p)[1 if r == "thumb" else 0] - self.pad_h) * 1e3, 1) for r, p in P.items()},
                "other_clear_mm": round(dother * 1e3, 1),
                "n_dot": {r: round(float(N[r] @ self.n_wall), 2) for r in P},
                "thumb_deg": {j: round(math.degrees(q[f"{self.side}_{j}"]), 1) for j in _VARS[:5]},
                "x": np.round(x, 3).tolist(), "wrist_rim": np.round(Wr.p, 4).tolist(),
                "L_dot": round(float((Wr.R @ self.L_loc) @ self.L_des), 2),
                "N_dot": round(float((Wr.R @ self.N_loc) @ self.N_des), 2),
                "cost": round(float(self.cost(x)), 4), "_W": Wr}

    def _clear(self, x):
        q, Wr, P, N, dother = self._terms(x, Wr=self.W_rim)
        return {"pads_mm": {r: round((self._shell(p)[1 if r == "thumb" else 0] - self.pad_h) * 1e3, 1) for r, p in P.items()},
                "other_mm": round(dother * 1e3, 1)}

    def _solve_move(self, d_thumb, d_fing):
        """Posture with the wrist as at the grip, the thumb pad moved by d_thumb and the finger pads by d_fing (rim frame)."""
        from scipy.optimize import minimize
        Wr = self.W_rim
        W, P, N = self._fk(self.q_grip)
        T = {r: Wr.R @ P[r] + Wr.p + (d_thumb if r == "thumb" else d_fing) for r in ("thumb", "index", "middle", "ring")}

        def cost(x):
            W, P, N = self._fk(self.qdict(x))
            c = sum(4e4 * float(np.sum((Wr.R @ P[r] + Wr.p - T[r]) ** 2)) for r in T)
            return c + 0.05 * float(np.sum(((x - self.x) / (_S_HI - _S_LO)) ** 2))
        return minimize(cost, self.x, bounds=list(zip(_S_LO, _S_HI)), method="L-BFGS-B", options={"maxiter": 80}).x

    def q(self, w, fingers=4):
        s = (float(w) - self.W_GRASP) / self.open_span
        if s >= 0:
            x = self.x + min(s, 1.3) * (self.x_open - self.x)
        else:
            x = self.x + min(-s * self.open_span / (self.W_GRASP - 0.004), 1.0) * (self.x_sq - self.x)
        return self.qdict(np.clip(x, _S_LO - 0.1, _S_HI + 0.1))


class InRimPickPlace(RimPickPlace):
    """RimPickPlace with the thumb-inside grip (InRimShape; grasp = rim_grasps(..., approach_deg=90)). The reach ends
    ABOVE the rim before it comes down (the open thumb has to go inside the wall, the fingers outside): the spline's
    via -> pre segment starts late (via_overlap) so the hand is up at the pre height before it is over the bowl."""
    shape_cls = InRimShape
    via_overlap, down_overlap, T_down = 0.25, 0.10, 0.7

    def start(self, ctx) -> None:
        super().start(ctx)
        from hoigenbench.skills.motion import _exp, _rotvec
        from hoigenbench.skills.reach import Reach
        s, poses, qs = self.side, self.poses, self.qs
        W0 = ctx.kin.wrist(s)
        tz = float(ctx.scene.table_z)
        knots, timing, tcur = [self.q_start], [], 0.0
        if W0.p[2] < tz + 0.03:
            edge = float(Reach._edge_y(ctx))
            pv = np.array([W0.p[0] + 0.35 * (poses[0].p[0] - W0.p[0]), min(W0.p[1], edge - 0.12),
                           max(tz + 0.11, poses[0].p[2] - 0.01)])
            Wv = Pose(pv, _exp(0.5 * _rotvec(poses[0].R @ W0.R.T)) @ W0.R)
            (qv,), vbad, verr = self._chain(ctx, [Wv], [self.q_open])
            d1, d2 = float(np.linalg.norm(pv - W0.p)), float(np.linalg.norm(poses[0].p - pv))
            T1 = 0.5 + 1.5 * d1
            knots.append(qv)
            timing.append((0.0, T1))
            tcur = (1.0 - self.via_overlap) * T1
        else:
            d2 = float(np.linalg.norm(poses[0].p - W0.p))
        T2 = (0.6 + 1.5 * d2) if self.T_reach is None else self.T_reach
        # a knot short of the pre pose, at its height and attitude, on the side the hand comes from: the joint-space
        # segment into the pre pose is then short and cannot dip into the bowl (a dev run: a 7 cm dip knocked it 5 cm)
        src = np.asarray(pv if len(knots) > 1 else W0.p, float)
        back = src[:2] - poses[0].p[:2]
        back = back / max(float(np.linalg.norm(back)), 1e-6)
        Wb = Pose(poses[0].p + np.array([self.back * back[0], self.back * back[1], self.back_dz]), poses[0].R)
        (qb,), bbad, berr = self._chain(ctx, [Wb], [self.q_open])
        ctx.mark(skill="rimgrip", event="back_knot", p=np.round(Wb.p, 3).tolist(), ok=not bbad, err_mm=round(berr * 1e3, 1))
        Tb = 0.45 + 1.5 * self.back
        timing += [(tcur, T2), (tcur + 0.75 * T2, Tb), (tcur + 0.75 * T2 + (1.0 - self.down_overlap) * Tb, self.T_down)]
        self._spl_reach = self._spline(knots + [qb, qs[0], qs[1]], timing)
        self.Tr = self._spl_reach.T
        self.t_expected_end = ctx.t + self.Tr + 1.2 + self.Tc + 1.5

    back, back_dz = 0.12, 0.02


# ---- heavy bowl: load sharing, feed-forward cock, no-rise set-down --------------------------------------------------
from hoigenbench.skills.reach import hand_forces as _hand_forces  # noqa: E402

_F3 = ("Index", "Middle", "Ring")
_IDX = {"Thumb": slice(0, 5), "Index": slice(5, 7), "Middle": slice(7, 9), "Ring": slice(9, 11)}


class InRimCarry(InRimPickPlace):
    """InRimPickPlace for a HEAVY bowl (pet_water_bowl at the full bowl's 0.49 kg: lift 100 mm, tilt
    <= 4.6 deg, official + two held-out starts). Opt-in. Adds:
    - cock (feed-forward): the bowl turns IN the hand as the grip takes its weight (finger / thumb compliance, measured
      ~28 deg / kg here: 13.7 deg at 0.49 kg; the hand itself turns only ~2 deg). The carry knots are therefore turned
      by that angle about the grip line (the rim tangent through the grip point), with a short 'load' knot at the grasp
      before the lift: the hand takes up the slack while the bowl still stands on its support, and it leaves level.
    - share: each of index / middle / ring is squeezed toward its own share of the grip force (the thumb takes
      thumb_share), up to s_max x the shape's squeeze travel, instead of one common aperture.
    - no_rise: the loaded arm arrives below the planned hover; the set-down then starts from where the bowl is (x / y
      corrected), instead of climbing back to the hover first.
    - level (off; experimental): an integral wrist servo on the bowl's attitude. It moves the bowl sideways (the wrist
      joints do not turn about the grip) and upset the servo / set-down in a dev run: use cock instead."""
    share = True            # per-finger force sharing
    level = False           # wrist level servo while the bowl is held
    s_max = 2.0             # max per-finger squeeze fraction (x_grip -> x_sq = 1)
    k_share = 0.10          # squeeze fraction per (N s)
    rate_share = 1.5        # max squeeze fraction per s
    thumb_share = 0.5       # the thumb's share of the summed pad force
    k_level, level_max, level_rate = 4.0, 0.45, 0.8     # 1/s, rad, rad/s
    level_dead = 0.01       # rad
    _wj = ("forearm_pron", "wrist_flex", "wrist_dev")

    no_rise = True
    cock_per_kg, cock_deg, T_load = 28.0, None, 0.4     # feed-forward: the hand turns about the grip line as it takes the load

    def start(self, ctx) -> None:
        super().start(ctx)
        from hoigenbench.skills.motion import _exp
        th = np.radians(self.cock_deg if self.cock_deg is not None else self.cock_per_kg * self.mass)
        self._q_load = None
        if abs(th) > 1e-3:
            g = min(self.grasp(ctx), key=lambda g_: float(np.linalg.norm(
                PP._wrist_pose(self.shape, float(g_["w"]), g_["c"], np.asarray(g_["u"], float), g_["a"]).p - self.poses[1].p)))
            c0, u = np.asarray(g["c"], float), np.asarray(g["u"], float)
            Rc = _exp(th * u / np.linalg.norm(u))
            P = self.poses
            out = [Pose(c0 + Rc @ (P[1].p - c0) + np.array([0.0, 0.0, 0.002]), Rc @ P[1].R)]
            for i in (2, 3, 4):
                # the grip point as carried with pose i (the wrist moved rigidly with the object), then the same turn about it
                M = P[i].R @ P[1].R.T
                ci = P[i].p + M @ (c0 - P[1].p)
                Ri = _exp(th * (M @ u) / np.linalg.norm(u))
                out.append(Pose(ci + Ri @ (P[i].p - ci), Ri @ P[i].R))
            qs, bad, err = self._chain(ctx, [P[1]] + out, [self.q_grip] * 5)       # P[1] first: the chain's seed
            qs = qs[1:]
            bad, err = sum(1 for ok, _ in self._errs[1:] if not ok), max(e for _, e in self._errs[1:]) * 1e-3
            self._q_load = qs[0]
            self.qs = list(self.qs[:2]) + list(qs[1:]) + list(self.qs[5:])
            self.poses = list(P[:2]) + out[1:] + list(P[5:])
            ctx.mark(skill="rimgrip", event="cock", deg=round(float(np.degrees(th)), 1), ik_bad=bad, err_mm=round(err * 1e3, 1))

    def step(self, ctx):
        ph = self.phase
        r = super().step(ctx)
        if ph == "close" and self.phase == "carry" and self._q_load is not None:
            qs, Tc, Tl = self.qs, self.Tc, self.T_load
            self._spl_carry = self._spline([qs[1], self._q_load, qs[2], qs[3]],
                                           [(0.0, Tl), (0.7 * Tl, 0.62 * Tc), (0.7 * Tl + 0.38 * Tc, 0.62 * Tc)])
            self.Tc = Tc + 0.7 * Tl
        if ph == "carry" and self.phase == "servo" and self.no_rise:
            # the loaded arm and grip sag, so the bowl arrives lower than the planned hover: do not climb back up
            # to it (a visible dip-and-rise); fix x / y only and go down from the height the bowl is at
            o = ctx.scene.obj(self.obj)
            h = float(o.pos[2] - self.G.p[2])
            if 0.006 < h < self.hover:
                e = np.asarray(self.G.p, float) - np.asarray(o.pos, float)
                e[2] = 0.0
                Wh = self.poses[3]
                c2, _, _ = self._chain(ctx, [Pose(Wh.p + e, Wh.R), Pose(Wh.p + e - np.array([0.0, 0.0, h]), Wh.R)],
                                       [self.q_grip, self.q_grip])
                self.q_hov2, self.q_down, self.hover = c2[0], c2[1], h
                ctx.mark(skill="rimgrip", event="no_rise", h_mm=round(h * 1e3, 1))
        return r

    # ---- grip ---------------------------------------------------------------------------------------------------
    def _grip(self, ctx):
        if not self.share:
            return super()._grip(ctx)
        sh = self.shape
        if not hasattr(self, "_s"):
            s0 = max(0.0, (self.w - self.ap) / (sh.W_GRASP - 0.004)) if self.ap < sh.W_GRASP else 0.0
            self._s = {f: s0 for f in ("Thumb",) + _F3}
        hf = _hand_forces(ctx, self.side, self.obj)
        Ff = {f: float(sum(v for k, v in hf.items() if f in k)) for f in ("Thumb",) + _F3}
        tgt = self.grip_load * self.mass * 9.81
        tf = (1.0 - self.thumb_share) * tgt / 3.0
        for f in _F3:
            d = float(np.clip(self.k_share * (tf - Ff[f]), -self.rate_share, self.rate_share)) * ctx.dt
            self._s[f] = float(np.clip(self._s[f] + d, -0.3, self.s_max))
        # the thumb: the reference side. It follows the fingers' mean squeeze (its force is the fingers' reaction)
        d = float(np.clip(self.k_share * (self.thumb_share * tgt - Ff["Thumb"]), -self.rate_share, self.rate_share)) * ctx.dt
        self._s["Thumb"] = float(np.clip(self._s["Thumb"] + d, -0.3, min(self.s_max, 1.2)))
        x = sh.x.copy()
        dx = sh.x_sq - sh.x
        for f, sl in _IDX.items():
            x[sl] = sh.x[sl] + self._s[f] * dx[sl]
        x[11] = sh.x[11] + float(np.mean([self._s[f] for f in _F3])) * dx[11]
        PP.write(ctx, sh.qdict(np.clip(x, _S_LO - 0.1, _S_HI + 0.1)))
        ctx.cmd.stiff(f"{self.side}_hand", self.hand_stiff)
        self.sq = float(np.mean(list(self._s.values()))) * (sh.W_GRASP - 0.004)
        self._Ff = Ff

    # ---- level servo ----------------------------------------------------------------------------------------------
    def _wrist_jac(self, ctx):
        k, s = ctx.kin, self.side
        k.sync(ctx.obs["mj_qpos"])
        k._fk()
        R0 = np.asarray(k.wrist(s).R, float).copy()
        q0 = k.get([f"{s}_{j}" for j in self._wj])
        J = np.zeros((3, 3))
        from hoigenbench.skills.motion import _rotvec
        for i, j in enumerate(self._wj):
            n = f"{s}_{j}"
            k.set_commanded({n: q0[n] + 0.05})
            k._fk()
            J[:, i] = _rotvec(np.asarray(k.wrist(s).R, float) @ R0.T) / 0.05
            k.set_commanded({n: q0[n]})
        k._fk()
        return J

    def _arm(self, ctx, y):
        if self.level and self.phase in ("carry", "servo", "down") and getattr(self, "_spl_carry", None) is not None:
            if not hasattr(self, "_lv"):
                self._lv, self._lv_t = np.zeros(3), -1.0
                self._lv_i = [self.names.index(f"{self.side}_{j}") for j in self._wj]
            if ctx.t - self._lv_t > 0.15:
                self._J, self._lv_t = self._wrist_jac(ctx), ctx.t
            u = np.asarray(ctx.scene.obj(self.obj).R, float)[:, 2]
            e = np.cross(u, [0.0, 0.0, 1.0])                 # rotation vector (world) that brings the bowl axis upright
            n = float(np.linalg.norm(e))
            if n > self.level_dead and self._F(ctx) > 0.5:
                e = e * (n - self.level_dead) / n
                dq = np.linalg.lstsq(self._J[:2] if False else self._J, e, rcond=1e-2)[0] * self.k_level
                dq = np.clip(dq, -self.level_rate, self.level_rate) * ctx.dt
                self._lv = np.clip(self._lv + dq, -self.level_max, self.level_max)
        elif hasattr(self, "_lv") and self.phase == "retreat":
            self._lv = self._lv * (1.0 - min(1.0, 4.0 * ctx.dt))          # relax the wrist as the hand leaves
        y = np.array(y, float)
        if hasattr(self, "_lv"):
            for i, v in zip(self._lv_i, self._lv):
                y[i] += v
        super()._arm(ctx, y)
