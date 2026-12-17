"""Pull-stable precision pinch on small rigid boxes: pads on FACE CENTRES, every phalanx clear.

Why (measured): hair_dryer (key pinch on a 34 x 40 x 20 mm plug: thumb 2-4 mm from the near edge, index
knuckle on a side edge, both roll off under the 15 N pull), remote_batteries (pinch digits on the case walls),
cereal_milk (re-grips on the cap's rim). The existing shapes place only the two pad points; nothing checks where
the other phalanges are, nothing senses where the pads landed, and the pull is open loop.

Three opt-in pieces (nothing uses this file unless a plan imports it):

  plan(ctx, side, half, axis, ...) -> [PadGrasp]   PLAN TIME. A box `half` (m, object frame), pinched across `axis`
      (0 / 1 / 2). The two pad ORIGINS (on the skin) sit on the two face centres, pad normals along the pinch line; the
      hand posture (thumb 5 joints + index MCP / curl) is solved per roll angle `phi` of the hand about the pinch line
      with a clearance penalty of EVERY hand collision geom (capsules / pad spheres, sampled) against the box and
      against `obstacles` (boxes in the object frame: a wall behind a plug, the walls of a battery well). The solve is
      what lifts the thumb (more CMC abduction / IP flexion) when its proximal phalanx would meet an edge. Each PadGrasp
      has .wrist(pos, R) (world wrist Pose for the object's pose), .q(dt, df) (hand targets with each side backed off
      / pressed in by mm along the pinch line), .clear (worst geoms), .report().
  PadSeat(side, obj, grasp, key, ...)              arm + hand Skill: closed-loop approach of the open pinch onto the
      object's MEASURED pose, per-side guarded close, then SENSE the two contact points in the object frame; a side
      within `edge_mm` of a face edge (or on the wrong face) -> open, shift the wrist by the measured offset, close
      again (<= `tries`); then squeeze to F_goal per side. DONE with blackboard[key + "_held"], FAILED otherwise.
  PadHold(side, obj, grasp, key, ...)              hand-only Skill after PadSeat: keeps the per-side force loop and the
      contact monitor (blackboard key + "_edge" = mm of each side's contact from the nearest face edge, key + "_F",
      key + "_drift", key + "_lost") until blackboard[key + "_open"].
  PadPull(side, obj, grasp, key, axis=, dist= | turn=, ...)   arm Skill for the loaded move while PadHold holds: the
      wrist follows a straight pull (or a turn about the object's axis) with the pinch frame rigid; each tick it reads
      PadHold's monitor: a contact within `edge_abort` mm of an edge, in-hand slip above `slip_mm`, or a lost side
      stops the move (FAILED, blackboard key + "_abort" = why) so the plan can re-seat (see pull_steps: seat / hold /
      pull with up to `regrips` re-seats on the object's measured pose).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.hand import THUMB_WINDOWS
from hoigenbench.skills.kin import ARM, Pose, rotvec
from hoigenbench.skills.reach import ArmDriver, commanded, grip_effort, write

from . import pickplace as PP

_SN = {"R": "RightHand", "L": "LeftHand"}
_PADS = {"thumb": "Thumb3_pad", "index": "Index4_pad", "middle": "Middle4_pad"}
_OTHERS = {"tuck": (1.35, 1.7), "half": (0.75, 1.3), "open": (0.12, 0.12)}
_D = math.radians


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def box_sdf(p, half):
    """Signed distance (m) of points p (N, 3, box frame) to the box |x_i| <= half_i."""
    q = np.abs(p) - np.asarray(half, float)
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


class HandGeoms:
    """Every collision geom of one hand (capsules sampled along their axis, spheres) for plan-time clearance."""
    NS = 7

    @classmethod
    def of(cls, ctx, side):
        key = f"padpinch_geoms_{side}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side)
        return ctx.blackboard[key]

    def __init__(self, ctx, side):
        import mujoco
        k = ctx.kin
        m = k.m
        S = _SN[side]
        self.side = side
        gid, loc, rad, own, names = [], [], [], [], []
        for i in range(m.ngeom):
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]) or ""
            if not b.startswith(S) or (m.geom_contype[i] == 0 and m.geom_conaffinity[i] == 0):
                continue
            t = int(m.geom_type[i])
            if t == 2:
                pts = np.zeros((1, 3))
            elif t == 3:
                pts = np.zeros((self.NS, 3))
                pts[:, 2] = np.linspace(-1, 1, self.NS) * float(m.geom_size[i][1])
            else:
                continue
            j = len(names)
            names.append((b[len(S):] or "Palm", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or str(i)))
            for p in pts:
                gid.append(i), loc.append(p), rad.append(float(m.geom_size[i][0])), own.append(j)
        self.gid, self.loc, self.rad, self.own = np.array(gid), np.array(loc), np.array(rad), np.array(own)
        self.names = names
        self.body = np.array([n[0] for n in names])

    def points(self, k, W):
        """Sample centres in the wrist frame W (after FK on k)."""
        d = k.d
        R = d.geom_xmat[self.gid].reshape(-1, 3, 3)
        p = d.geom_xpos[self.gid] + np.einsum("nij,nj->ni", R, self.loc)
        return (p - W.p) @ W.R


class PadGrasp:
    """One solved pinch (see plan). Frames: O = the object's box frame, W = the wrist."""

    def __init__(self, pl, x, phi, others, cost, parts):
        self.pl, self.side, self.x, self.phi, self.others = pl, pl.side, np.array(x, float), float(phi), others
        self.cost, self.parts = float(cost), parts
        g = pl._geo(self.x, others)
        self.R_wo, self.c_w = pl._frame(g, phi)            # object frame in the wrist frame: p_w = c_w + R_wo p_o
        self.w, self.half, self.axis, self.sign = pl.w, pl.half, pl.axis, pl.sign
        self.a_o = self.R_wo.T @ g["a"]                    # distal direction in the object frame
        self.u_o = pl.u_o
        self.clear = pl._clear_rows(self.x, phi, others)
        self.ik = None
        self._tab = None

    # ---- poses ----------------------------------------------------------------------------------------------------
    def wrist(self, pos, R, back: float = 0.0, shift=None) -> Pose:
        """World wrist Pose for the object at (pos, R); back m off along the distal direction; shift (object frame)."""
        R = np.asarray(R, float)
        Rw = R @ self.R_wo.T
        o = np.asarray(pos, float) + R @ self.pl.origin + (R @ np.asarray(shift, float) if shift is not None else 0.0)
        return Pose(o - Rw @ self.c_w - R @ self.a_o * float(back), Rw)

    def pads_o(self):
        """Planned pad points (thumb, finger) in the object frame (the two face centres + the planned offset)."""
        h = self.half[self.axis]
        return self.pl.off_o - self.u_o * h, self.pl.off_o + self.u_o * h

    # ---- hand postures: each side moved along the pinch line (plan-time table, run-time interpolation) ------------
    D = np.arange(-0.014, 0.0101, 0.002)                   # m: + = pressed in past the face (a force target: ~0.6 N per mm), - = backed off

    def _table(self):
        """Per side, per offset d: that side's joints re-solved with the object FIXED in the wrist frame: the pad
        origin d past its face centre along the pinch line, pad normal kept, every non-touching geom still clear of
        the box (a plain 'move the pad along the line' step swings the proximal phalanx into the near edge: hair_dryer
        Thumb2 took 8-10 N on the edge and the pad 2 N)."""
        if self._tab is None:
            pl = self.pl
            i0 = int(np.argmin(np.abs(self.D)))
            T = np.tile(self.x, (len(self.D), 1))
            for sl, side in ((slice(0, 5), "thumb"), (slice(5, 7), "finger")):
                for rng in (range(i0 + 1, len(self.D)), range(i0 - 1, -1, -1)):
                    x = self.x.copy()
                    for i in rng:
                        x = pl._side_solve(self, x, side, float(self.D[i]))
                        T[i, sl] = x[sl]
            self._tab = T
            pl._restore()
        return self._tab

    def xq(self, dt: float = 0.0, df: float = 0.0) -> np.ndarray:
        T = self._table()
        dt, df = float(np.clip(dt, self.D[0], self.D[-1])), float(np.clip(df, self.D[0], self.D[-1]))
        x = np.array([np.interp(dt, self.D, T[:, j]) for j in range(5)] + [np.interp(df, self.D, T[:, j]) for j in (5, 6)])
        return x

    def q(self, dt: float = 0.0, df: float = 0.0) -> dict:
        """Hand targets: the thumb pad dt m and the finger pad df m past the planned face (negative = open)."""
        return self.pl._q(self.xq(dt, df), self.others)

    def q_open(self, open_t: float = 0.008, open_f: float = 0.008) -> dict:
        return self.q(-open_t, -open_f)

    def report(self) -> dict:
        pl, k = self.pl, self.pl.ctx.kin
        j = {}
        for v, val in zip(PP._VARS[:5], self.x[:5]):
            i = k.index[f"{self.side}_{v}"]
            jl, jh = max(float(k.jlo[i]), float(k.alo[i])), min(float(k.jhi[i]), float(k.ahi[i]))
            j[v] = (round(math.degrees(val), 1), round(math.degrees(min(val - jl, jh - val)), 1))
        j["f_mcp"], j["f_curl"] = round(math.degrees(self.x[5]), 1), round(math.degrees(self.x[6]), 1)
        return dict(phi=round(math.degrees(self.phi), 0), others=self.others, cost=round(self.cost, 4),
                    parts={k_: round(float(v), 4) for k_, v in self.parts.items()}, joints=j,
                    clear_mm=[(n, round(d * 1e3, 1)) for n, d in self.clear[:4]], ik=self.ik)


class Planner:
    """The plan-time solve behind plan(); kept on the PadGrasp (per-side stepping, clearance read-outs)."""
    W_GAP, W_NRM, W_FLAT, W_PEN, W_REG = 3e4, 1.0, 0.3, 1e5, 0.02

    def __init__(self, ctx, side, half, axis, *, sign=1, obstacles=(), fingers=1, margin=0.004, pad_margin=0.0,
                 off=(0.0, 0.0, 0.0), press=0.0005, stop_frac=0.08, stop_deg=10.5, origin=(0.0, 0.0, 0.0), hand_axis=None, cone_deg=25.0, w_axis=1.0,
                 index_abd=False):
        self.ctx, self.side, self.nf = ctx, side, int(fingers)
        self.half, self.axis, self.sign = np.asarray(half, float), int(axis), float(np.sign(sign) or 1.0)
        self.u_o = np.eye(3)[self.axis] * self.sign                    # thumb -> finger, object frame
        b = np.eye(3)[(self.axis + 1) % 3]
        self.b_o, self.c_o = b, np.cross(self.u_o, b)
        self.off_o = np.asarray(off, float) - (np.asarray(off, float) @ self.u_o) * self.u_o
        self.origin = np.asarray(origin, float)                       # the box centre in the object's own frame
        self.w = 2.0 * self.half[self.axis] - 2.0 * float(press)       # pad origins this far apart (skin pressed in)
        self.obst = [(np.asarray(c, float), np.asarray(R, float), np.asarray(h, float)) for c, R, h in obstacles]
        self.margin, self.pad_margin = float(margin), float(pad_margin)
        # hand_axis (object frame): where the hand's long axis (wrist -> middle knuckle) should point, free inside a
        # cone (the wrist takes that up); without it the solve falls back to the easiest opposition, whose pinch line
        # runs ALONG the hand (thumb proximal, index pad curled back): the forearm then has to lie along the pinch line
        self.hand_axis = None if hand_axis is None else _unit(hand_axis)
        self.cone, self.w_axis = _D(cone_deg), float(w_axis)
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        self.G = HandGeoms.of(ctx, side)
        k = ctx.kin
        lo, hi = PP._LO.copy(), PP._HI.copy()
        lo[3], lo[4], lo[5], lo[6] = -0.3, -0.3, 0.0, 0.0
        hi[5], hi[6] = 1.45, 1.3
        win = THUMB_WINDOWS["pad"]
        for j, v in enumerate(PP._VARS[:5]):
            i = k.index[f"{side}_{v}"]
            jl, jh = max(float(k.jlo[i]), float(k.alo[i])), min(float(k.jhi[i]), float(k.ahi[i]))
            mg = max(stop_frac * (jh - jl), _D(stop_deg))               # thumbs not parked on a stop (joint_ranges.py
            hi[j] = min(hi[j], jh - mg)                                 # flags < 10 deg from a model stop for > 1 s)
            lo[j] = min(max(lo[j], jl + (mg if v != "thumb_cmc_flex" else 0.0)), hi[j])
            if v in win:
                lo[j], hi[j] = max(lo[j], _D(win[v][0] + 3.0)), min(hi[j], _D(win[v][1] - 3.0))
        self.lo, self.hi = lo, hi
        self.x0 = np.clip(np.array([0.5, 0.9, 0.9, 0.1, 0.0, 1.0, 0.25]), lo, hi)
        S = _SN[side]
        tb = [_PADS["thumb"][:-4], _PADS["thumb"]]
        fb = [n for f in ("index", "middle")[:self.nf] for n in (_PADS[f][:-4], _PADS[f])]
        # the pinching digits' distal phalanx + pad: no clearance margin against the OBJECT (they touch it)
        self.touch = np.isin(self.G.body, tb + fb)
        self._S = S
        k.sync(self.q0)
        k._fk()
        W = k.wrist(side)
        self.lax = _unit(W.R.T @ (np.asarray(k.body_pose(S + "Middle1").p, float) - W.p))
        k.sync(self.q0)

    # ---- kinematics ---------------------------------------------------------------------------------------------------
    def _q(self, x, others="tuck") -> dict:
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(PP._VARS[:5], x[:5])}
        om, oc = _OTHERS[others] if isinstance(others, str) else others
        for i, f in enumerate(PP._FING):
            q[f"{s}_{f}_mcp_flex"] = float(x[5]) if i < self.nf else om
            q[f"{s}_{f}_curl"] = float(x[6]) if i < self.nf else oc
            q[f"{s}_{f}_mcp_abd"] = 0.0
        return q

    def _restore(self):
        self.ctx.kin.sync(self.q0)

    def _geo(self, x, others="tuck") -> dict:
        k, S = self.ctx.kin, self._S
        k.sync(self.q0)
        k.set_commanded(self._q(x, others))
        k._fk()
        W = k.wrist(self.side)
        loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)   # noqa: E731
        links = [("Thumb3", "Thumb2")] + [("Index4", "Index3"), ("Middle4", "Middle3")][:self.nf]
        out = []
        for d_, p_ in links:
            P, B = k.body_pose(f"{S}{d_}_pad"), k.body_pose(S + d_)
            nrm = np.asarray(P.R, float)[:, 2]                 # pad frame: origin ON the skin, +z = outward normal
            ax = np.asarray(P.p, float) - np.asarray(B.p, float)
            ax = ax - (ax @ nrm) * nrm
            out.append((loc(P.p), W.R.T @ nrm, W.R.T @ _unit(ax)))
        T, tn, ta = out[0]
        F = np.mean([o[0] for o in out[1:]], 0)
        fn, fa = _unit(np.mean([o[1] for o in out[1:]], 0)), _unit(np.mean([o[2] for o in out[1:]], 0))
        d = F - T
        u = _unit(d)
        a = ta + fa
        a = _unit(a - (a @ u) * u)
        return {"T": T, "F": F, "tn": tn, "fn": fn, "ta": ta, "fa": fa, "u": u, "a": a, "n": float(np.linalg.norm(d)),
                "pts": self.G.points(k, W)}

    def _frame(self, g, phi):
        """(R_wo, c_w): the object's box frame in the wrist frame for roll phi (distal direction = cos b + sin c)."""
        a_o = math.cos(phi) * self.b_o + math.sin(phi) * self.c_o
        A = np.stack([g["u"], g["a"], np.cross(g["u"], g["a"])], 1)
        B = np.stack([self.u_o, a_o, np.cross(self.u_o, a_o)], 1)
        R_wo = A @ B.T
        return R_wo, 0.5 * (g["T"] + g["F"]) - R_wo @ self.off_o

    def _dist(self, g, phi):
        """Per sample: signed clearance to the object box and to the nearest obstacle (m)."""
        R_wo, c_w = self._frame(g, phi)
        po = (g["pts"] - c_w) @ R_wo
        d_obj = box_sdf(po, self.half) - self.G.rad
        d_obs = np.full(len(po), 1.0)
        for c, R, h in self.obst:
            d_obs = np.minimum(d_obs, box_sdf((po - c) @ R, h) - self.G.rad)
        return d_obj, d_obs

    def _cost(self, x, phi, others, parts=None):
        g = self._geo(x, others)
        u = g["u"]
        gap = self.W_GAP * (g["n"] - self.w) ** 2
        nrm = self.W_NRM * ((1 - g["tn"] @ u) + (1 + g["fn"] @ u))
        flat = self.W_FLAT * ((g["ta"] @ u) ** 2 + (g["fa"] @ u) ** 2) + 0.1 * (1 - g["ta"] @ g["fa"])
        d_obj, d_obs = self._dist(g, phi)
        tch = self.touch[self.G.own]
        v = np.maximum(0.0, np.where(tch, self.pad_margin, self.margin) - d_obj)
        vo = np.maximum(0.0, self.margin - d_obs)
        pen = self.W_PEN * (float(np.sum(v ** 2)) + float(np.sum(vo ** 2))) / self.G.NS * 3.0
        reg = self.W_REG * float(np.sum(((x - self.x0) / (self.hi - self.lo + 1e-9)) ** 2))
        ax_deg = 0.0
        if self.hand_axis is not None:
            R_wo = self._frame(g, phi)[0]
            ang = math.acos(float(np.clip((R_wo.T @ self.lax) @ self.hand_axis, -1, 1)))
            ax_deg = math.degrees(ang)
            reg += self.w_axis * max(0.0, ang - self.cone) ** 2
        if parts is not None:
            parts.update(axis_deg=ax_deg, gap_mm=(g["n"] - self.w) * 1e3, nrm=nrm, flat=flat, pen=pen, reg=reg,
                         thumb_n_deg=math.degrees(math.acos(float(np.clip(g["tn"] @ u, -1, 1)))),
                         finger_n_deg=math.degrees(math.acos(float(np.clip(-g["fn"] @ u, -1, 1)))),
                         clear_obj_mm=float(np.min(np.where(tch, 1.0, d_obj))) * 1e3,
                         clear_obs_mm=float(np.min(d_obs)) * 1e3 if self.obst else 999.0,
                         pen_touch_mm=float(np.min(np.where(tch, d_obj, 1.0))) * 1e3)
        return gap + nrm + flat + pen + reg

    def _clear_rows(self, x, phi, others):
        g = self._geo(x, others)
        d_obj, d_obs = self._dist(g, phi)
        rows = {}
        for i, o in enumerate(self.G.own):
            n = "/".join(self.G.names[o])
            for tag, d in (("obj", d_obj[i]), ("obs", d_obs[i])):
                if tag == "obs" and not self.obst:
                    continue
                if tag == "obj" and self.touch[o]:
                    continue
                key = f"{n}:{tag}"
                rows[key] = min(rows.get(key, 1.0), float(d))
        self._restore()
        return sorted(rows.items(), key=lambda r: r[1])

    def solve(self, phi, others="tuck", seeds=()):
        from scipy.optimize import minimize
        best = None
        for s in list(seeds) + [self.x0]:
            r = minimize(self._cost, np.clip(s, self.lo, self.hi), args=(phi, others), bounds=list(zip(self.lo, self.hi)),
                         method="L-BFGS-B", options={"maxiter": 120})
            if best is None or r.fun < best.fun:
                best = r
        parts = {}
        c = self._cost(best.x, phi, others, parts)
        self._restore()
        return PadGrasp(self, best.x, phi, others, c, parts)

    def _side_solve(self, g, x, side, d):
        """x with `side`'s joints re-solved for its pad origin d m past the face centre (+ = into the object), in the
        FIXED frame of grasp g, pad normal along the pinch line, the side's non-touching geoms kept clear."""
        from scipy.optimize import minimize
        sl = slice(0, 5) if side == "thumb" else slice(5, 7)
        sgn = 1.0 if side == "thumb" else -1.0
        u_w = g.R_wo @ self.u_o
        tp, fp = g.pads_o()
        tgt = g.c_w + g.R_wo @ ((tp if side == "thumb" else fp) + sgn * self.u_o * d)
        tch = self.touch[self.G.own]
        x = np.array(x, float)
        x_ref = x[sl].copy()
        span = (self.hi - self.lo + 1e-9)[sl]

        def cost(v):
            xx = x.copy()
            xx[sl] = v
            gg = self._geo(xx, g.others)
            P, n = (gg["T"], gg["tn"]) if side == "thumb" else (gg["F"], gg["fn"])
            po = (gg["pts"] - g.c_w) @ g.R_wo
            d_obj = box_sdf(po, self.half) - self.G.rad
            vio = np.maximum(0.0, np.where(tch, -1.0, self.margin) - d_obj)
            if self.obst:
                d_obs = np.full(len(po), 1.0)
                for c, R, h in self.obst:
                    d_obs = np.minimum(d_obs, box_sdf((po - c) @ R, h) - self.G.rad)
                vio = vio + np.maximum(0.0, self.margin - d_obs)
            return (self.W_GAP * float(np.sum((P - tgt) ** 2)) + self.W_NRM * (1 - sgn * float(n @ u_w))
                    + self.W_PEN * float(np.sum(vio ** 2)) / self.G.NS * 3.0
                    + 0.05 * float(np.sum(((v - x_ref) / span) ** 2)))
        r = minimize(cost, x_ref, bounds=list(zip(self.lo[sl], self.hi[sl])), method="L-BFGS-B", options={"maxiter": 60})
        x[sl] = r.x
        return x

    def _side_step(self, x, d_t, d_f, others, rho=0.02, lam=1e-5, h=1e-3):
        """x after the thumb pad moved d_t m toward the fingers and the finger pad d_f m toward the thumb along the
        pinch line, each on its own joints, pad normals kept (PulpShape.close_step on this module's geometry)."""
        from scipy.optimize import lsq_linear
        x = np.array(x, float)
        g0 = self._geo(x, others)
        u = g0["u"]
        J, Jn = np.zeros((3, 7)), np.zeros((3, 7))
        for j in range(7):
            xx = x.copy()
            xx[j] += h
            g = self._geo(xx, others)
            kp, kn = ("T", "tn") if j < 5 else ("F", "fn")
            J[:, j], Jn[:, j] = (g[kp] - g0[kp]) / h, (g[kn] - g0[kn]) / h
        for sl, d in ((slice(0, 5), u * d_t), (slice(5, 7), -u * d_f)):
            if not np.any(d):
                continue
            m_ = sl.stop - sl.start
            A = np.vstack([J[:, sl], rho * Jn[:, sl], math.sqrt(lam) * np.eye(m_)])
            b = np.concatenate([d, np.zeros(3 + m_)])
            x[sl] += lsq_linear(A, b, bounds=(np.minimum(self.lo[sl] - x[sl], -1e-9), np.maximum(self.hi[sl] - x[sl], 1e-9))).x
        return np.clip(x, self.lo, self.hi)


def plan(ctx, side, half, axis, *, sign=1, obstacles=(), fingers=1, others=("tuck",), phis=None, margin=0.004,
         top=4, pose=None, ik=True, ko=None, off=(0.0, 0.0, 0.0), prefer=None, **kw):
    """-> [PadGrasp] best first. half: box half sizes (m); axis: pinched axis; sign +1: the thumb on the -axis face.
    origin= the box centre in the object's own frame (aabb centre; obstacles / off are relative to the box centre).
    hand_axis= (object frame) where the hand's long axis should point (cone_deg free), see Planner.
    obstacles: [(centre, R, half)] boxes in the OBJECT frame (walls, a face plate); phis: roll angles (rad) of the
    hand about the pinch line to try (default every 30 deg; the distal direction = cos(phi) e[axis+1] + sin(phi)
    u x e[axis+1]); others: postures of the non-pinching fingers to try ("tuck" | "half" | "open").
    pose = (pos, R) of the object in the world: with ik=True each of the `top` candidates gets an IK row
    (g.ik = dict(err_mm, rot_deg, wrist_flex, wrist_dev, pron)) and unreachable ones (> 4 mm) are ranked last.
    prefer(g) -> extra cost (e.g. a pull direction's angle to the fingers)."""
    pl = Planner(ctx, side, half, axis, sign=sign, obstacles=obstacles, fingers=fingers, margin=margin, off=off, **kw)
    phis = np.radians(np.arange(0, 360, 30)) if phis is None else np.asarray(phis, float)
    out, seed = [], ()
    for o in others:
        for phi in phis:
            g = pl.solve(float(phi), o, seeds=seed)
            seed = (g.x,)
            if prefer is not None:
                g.cost += float(prefer(g))
            out.append(g)
    out.sort(key=lambda g: g.cost)
    out = out[:max(top, 1)]
    pl._restore()
    if pose is not None and ik:
        from . import finehand as FH
        for g in out:
            P = g.wrist(*pose)
            sol = FH.solve(ctx, side, P, g.q_open(), ko, iters=150, restarts=True)
            s = sol.summary()
            q = sol.targets
            g.ik = dict(err_mm=round(s["pos_err_final_mm"], 1), rot_deg=round(s["rot_err_final_deg"], 1),
                        wrist_flex=round(math.degrees(q.get(f"{side}_wrist_flex", 0.0)), 0),
                        wrist_dev=round(math.degrees(q.get(f"{side}_wrist_dev", 0.0)), 0),
                        pron=round(math.degrees(q.get(f"{side}_forearm_pron", 0.0)), 0))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        out.sort(key=lambda g: (g.ik["err_mm"] > 4.0 or g.ik["rot_deg"] > 5.0, g.cost))
    else:
        out.sort(key=lambda g: g.cost)
    return out


# ======================================================================================================================
# Run time: sensing, the per-side force loop, the closed-loop seat, the monitored pull / twist
# ======================================================================================================================
def obj_pose(ctx, obj):
    o = ctx.scene.obj(obj)
    return np.asarray(o.pos, float).copy(), np.asarray(o.R, float).copy()


def sense(ctx, g: PadGrasp, obj, pose=None, entities=None) -> dict:
    """The pinch's two sides on obj this tick, in the OBJECT frame: {"thumb" / "finger": dict(F = N, p = force-weighted
    contact point (m) or None, edge = mm from that point to the nearest edge of the planned face (negative: off the
    face, i.e. on an edge / a neighbouring face), links = {link: N})}, "other": N of every other hand link on obj."""
    S = _SN[g.side]
    pos, R = obj_pose(ctx, obj) if pose is None else pose
    ents = (obj,) if entities is None else tuple(entities)
    fing = tuple(S + n for n in ("Index", "Middle")[:g.pl.nf])
    acc = {"thumb": [0.0, np.zeros(3), {}], "finger": [0.0, np.zeros(3), {}]}
    other = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b not in ents or not a.startswith(S):
                continue
            f = float(c["force"])
            sd = "thumb" if a.startswith(S + "Thumb") else ("finger" if a.startswith(fing) else None)
            if sd is None:
                other += f
                continue
            acc[sd][0] += f
            acc[sd][1] += f * np.asarray(c.get("point", np.zeros(3)), float)
            acc[sd][2][a[len(S):]] = acc[sd][2].get(a[len(S):], 0.0) + f
    out = {"other": other}
    h, ax = g.half, g.axis
    for sd, sgn in (("thumb", -1.0), ("finger", 1.0)):
        F, P, links = acc[sd]
        p, edge = None, None
        if F > 1e-6:
            p = R.T @ (P / F - pos) - g.pl.origin
            off_face = abs(float(p @ g.u_o) * sgn - h[ax])            # m from the planned face's plane
            e = min(h[j] - abs(p[j]) for j in range(3) if j != ax)
            edge = 1e3 * (e if off_face < 0.003 else -off_face)
        out[sd] = dict(F=F, p=p, edge=edge, links=links)
    return out


class _Arm:
    """Wrist pose servo on the arm joints (CartPath's damped Jacobian step + integral correction on the measured wrist)."""

    def __init__(self, side, ki=4.0, corr_max=0.02, dq_max=0.03, w_rot=0.5):
        self.side, self.ki, self.corr_max, self.dq_max, self.w_rot = side, ki, corr_max, dq_max, w_rot

    def start(self, ctx):
        self.names = [f"{self.side}_{j}" for j in ARM[2:]]
        self.qc = commanded(ctx, self.names)
        self.corr = np.zeros(3)

    def cmd_pose(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(self.qc)
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()

    def meas(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        W = k.wrist(self.side)
        return np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()

    def go(self, ctx, p, R, correct=True):
        """One tick toward wrist pose (p, R); -> measured position error (m)."""
        pm, _ = self.meas(ctx)
        err = np.asarray(p, float) - pm
        if correct:
            self.corr = self.corr + self.ki * ctx.dt * err
            n = float(np.linalg.norm(self.corr))
            if n > self.corr_max:
                self.corr *= self.corr_max / n
        goal = np.asarray(p, float) + self.corr
        for _ in range(2):
            pc, Rc = self.cmd_pose(ctx)
            dp, dR = goal - pc, rotvec(np.asarray(R, float) @ Rc.T)
            if float(np.linalg.norm(dp)) < 1e-4 and float(np.linalg.norm(dR)) < 1e-3:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, dR, joints=self.names, w_rot=self.w_rot)
            for n_, v in dq.items():
                self.qc[n_] += float(np.clip(v, -self.dq_max, self.dq_max))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        write(ctx, self.qc)
        return float(np.linalg.norm(err))


class _Grip:
    """The hand side of the pinch. Closing: per-side offsets d_t / d_f (m along the pinch line, PadGrasp.q) until each
    side touches. Squeezing: NOT a deeper position target (that pivots the finger about its pad until a proximal
    phalanx lands on an edge: hair_dryer: Index3 2 -> 11 N on the near-top edge) but a joint-target offset
    dq = (Fc / kp) J^T u at the touch posture = the joint torques of a pure force Fc along the pinch line at the pad
    (no moment about the pad). Fc per side is integrated on that side's measured normal force. Plus the monitor."""

    def __init__(self, side, g: PadGrasp, obj, key, *, F_goal=8.0, F_touch=0.5, v_close=0.03, kf=5.0, F_max=45.0,
                 open_t=0.008, open_f=0.008, effort=1.0, e_rest=0.3, entities=None, tau_f=0.05, stiff=None, balance=False):
        self.side, self.g, self.obj, self.key = side, g, obj, key
        self.balance = bool(balance)   # opt-in: servo the MEAN of the two sides (see force_tick); default = the old per-side loop
        self.F_goal, self.F_touch, self.v_close, self.kf, self.F_max = F_goal, F_touch, v_close, kf, F_max
        self.open_t, self.open_f, self.effort, self.e_rest, self.entities = open_t, open_f, effort, e_rest, entities
        self.tau_f, self.stiff = tau_f, stiff
        self.d = {"thumb": -open_t, "finger": -open_f}
        self.Fc = {"thumb": 0.0, "finger": 0.0}
        self.Ff = {"thumb": 0.0, "finger": 0.0}
        self.ref, self.t_lost, self.s, self.dirs = None, None, None, None

    def read(self, ctx):
        self.s = sense(ctx, self.g, self.obj, entities=self.entities)
        a = min(1.0, ctx.dt / self.tau_f)
        for sd in ("thumb", "finger"):
            self.Ff[sd] += a * (self.s[sd]["F"] - self.Ff[sd])
        return self.s

    def _press_dirs(self, ctx):
        """Per shape variable: rad of target offset per N of pad force along the pinch line (kp^-1 J^T u)."""
        import mujoco
        g, pl, k = self.g, self.g.pl, ctx.kin
        x = g.xq(self.d["thumb"], self.d["finger"])
        u_w = g.R_wo @ g.u_o
        g0 = pl._geo(x, g.others)
        names = list(PP._VARS[:5]) + ["index_mcp_flex", "index_curl"]
        dirs, h = np.zeros(7), 1e-3
        sc = float(self.stiff) if self.stiff else 1.0
        for j in range(7):
            xx = x.copy()
            xx[j] += h
            gj = pl._geo(xx, g.others)
            kp_ = "T" if j < 5 else "F"
            J = (gj[kp_] - g0[kp_]) / h
            ia = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{self.side}_{names[j]}")
            kp = float(k.m.actuator_gainprm[ia][0]) * sc if ia >= 0 else 5.0
            dirs[j] = float(J @ (u_w if j < 5 else -u_w)) / max(kp, 1e-3)
        pl._restore()
        ctx.kin.sync(ctx.obs["mj_qpos"])
        return dirs

    def x_cmd(self, ctx):
        x = self.g.xq(self.d["thumb"], self.d["finger"])
        if self.Fc["thumb"] > 0.0 or self.Fc["finger"] > 0.0:
            if self.dirs is None:
                self.dirs = self._press_dirs(ctx)
            x[:5] += self.Fc["thumb"] * self.dirs[:5]
            x[5:] += self.Fc["finger"] * self.dirs[5:]
        return x

    def write(self, ctx):
        grip_effort(ctx, self.side, self.effort, ("thumb", "index", "middle")[:1 + self.g.pl.nf], self.e_rest)
        if self.stiff:
            ctx.cmd.stiff(f"{self.side}_hand", float(self.stiff))
        write(ctx, self.g.pl._q(self.x_cmd(ctx), self.g.others))

    def open_(self):
        self.d = {"thumb": -self.open_t, "finger": -self.open_f}
        self.Fc = {"thumb": 0.0, "finger": 0.0}
        self.ref, self.dirs = None, None

    def close_tick(self, ctx) -> bool:
        """Guarded per-side close; True once both sides touch."""
        both = True
        for sd in ("thumb", "finger"):
            if self.s[sd]["F"] > self.F_touch:
                continue
            both = False
            if self.d[sd] < self.g.D[-1]:
                self.d[sd] += self.v_close * ctx.dt
        return both

    def force_tick(self, ctx, F_goal=None):
        Fg = self.F_goal if F_goal is None else F_goal
        if getattr(self, "balance", False):
            # two independent integrators cannot both reach Fg when a steady load acts along the pinch line (the sides then differ
            # by that load): one command walks to 0, the other to F_max, and the object creeps to a pad edge (hair_dryer plug:
            # 1.3 N/s, thumb edge 6.7 -> 0.1 mm in 9 s). Servo the mean; the difference between the commands stays as it was.
            e = Fg - 0.5 * (self.Ff["thumb"] + self.Ff["finger"])
            for sd in ("thumb", "finger"):
                self.Fc[sd] = float(np.clip(self.Fc[sd] + self.kf * e * ctx.dt, 0.0, self.F_max))
            return
        for sd in ("thumb", "finger"):
            self.Fc[sd] = float(np.clip(self.Fc[sd] + self.kf * (Fg - self.Ff[sd]) * ctx.dt, 0.0, self.F_max))

    def monitor(self, ctx) -> dict:
        """After a force_tick: publish edge / drift / lost on the blackboard; -> the same dict."""
        s, bb = self.s, ctx.blackboard
        if self.ref is None and s["thumb"]["p"] is not None and s["finger"]["p"] is not None:
            self.ref = (s["thumb"]["p"].copy(), s["finger"]["p"].copy())
        drift = 0.0
        if self.ref is not None:
            for sd, r in zip(("thumb", "finger"), self.ref):
                if s[sd]["p"] is not None:
                    dv = s[sd]["p"] - r
                    dv = dv - (dv @ self.g.u_o) * self.g.u_o
                    drift = max(drift, 1e3 * float(np.linalg.norm(dv)))
        lost_now = min(self.Ff["thumb"], self.Ff["finger"]) < 0.3
        self.t_lost = (self.t_lost if self.t_lost is not None else ctx.t) if lost_now else None
        m = dict(edge=(s["thumb"]["edge"], s["finger"]["edge"]), drift=drift, F=(self.Ff["thumb"], self.Ff["finger"]),
                 Fc=(self.Fc["thumb"], self.Fc["finger"]), other=s["other"],
                 lost=self.t_lost is not None and ctx.t - self.t_lost > 0.12)
        bb[self.key + "_mon"] = m
        if m["lost"]:
            bb[self.key + "_lost"] = True
        return m

    def state(self):
        return dict(d=dict(self.d), Fc=dict(self.Fc), Ff=dict(self.Ff), ref=self.ref, dirs=self.dirs)

    def load(self, st):
        self.d, self.Fc, self.Ff, self.ref, self.dirs = dict(st["d"]), dict(st["Fc"]), dict(st["Ff"]), st["ref"], st["dirs"]


class _Seat:
    """The closed-loop seat (see module docstring); engine shared by PadSeat and PadPinchPull."""

    def __init__(self, arm: _Arm, grip: _Grip, *, edge_mm=3.0, tries=3, T_app=0.6, tol=0.002, strict=False,
                 shift_max=0.008, settle_s=0.12, timeout_s=8.0, name="pad_seat", shift0=None, moved_max=0.015):
        self.arm, self.grip, self.g, self.obj, self.key = arm, grip, grip.g, grip.obj, grip.key
        self.edge_mm, self.tries, self.T_app, self.tol, self.strict = edge_mm, tries, T_app, tol, strict
        self.shift_max, self.settle_s, self.timeout_s, self.name = shift_max, settle_s, timeout_s, name
        self.shift0, self.moved_max = shift0, moved_max

    def start(self, ctx):
        self.shift = np.zeros(3) if self.shift0 is None else np.asarray(self.shift0, float).copy()
        self.n, self.t0 = 0, ctx.t
        self.pos0 = obj_pose(ctx, self.obj)[0]
        self._to(ctx, "approach")

    def _to(self, ctx, phase):
        self.phase, self.tp = phase, ctx.t
        if phase == "approach":
            self.p0, self.R0 = self.arm.cmd_pose(ctx)
            self.d0, self.F0 = dict(self.grip.d), dict(self.grip.Fc)      # opened smoothly while the wrist moves

    def _target(self, ctx):
        pos, R = obj_pose(ctx, self.obj)
        return self.g.wrist(pos, R, shift=self.shift)

    def step(self, ctx) -> str:
        gr, bb = self.grip, ctx.blackboard
        s = gr.read(ctx)
        if ctx.t - self.t0 > self.timeout_s:
            ctx.mark(skill=self.name, event="timeout", phase=self.phase)
            return "fail"
        moved = float(np.linalg.norm(obj_pose(ctx, self.obj)[0] - self.pos0))
        if moved > self.moved_max:                 # the object was knocked away: do NOT chase it with the closing hand
            ctx.mark(skill=self.name, event="object_moved", mm=round(moved * 1e3, 1), phase=self.phase)
            ctx.blackboard[self.key + "_knocked"] = True
            return "fail"
        P = self._target(ctx)
        if self.phase == "approach":
            u = M.minjerk(min(1.0, (ctx.t - self.tp) / self.T_app))
            Rg = M._exp(u * M._rotvec(P.R @ self.R0.T)) @ self.R0
            err = self.arm.go(ctx, self.p0 + u * (P.p - self.p0), Rg)
            for sd, o in (("thumb", gr.open_t), ("finger", gr.open_f)):         # (re)open while moving
                gr.d[sd] = self.d0[sd] + u * (-o - self.d0[sd])
                gr.Fc[sd] = (1.0 - u) * self.F0[sd]
            if u >= 1.0:
                gr.ref, gr.dirs = None, None
            if u >= 1.0 and (err < self.tol or ctx.t - self.tp > self.T_app + 0.8):
                ctx.mark(skill=self.name, event="at", err_mm=round(err * 1e3, 1), n=self.n,
                         shift_mm=np.round(self.shift * 1e3, 1).tolist())
                self._to(ctx, "close")
        elif self.phase == "close":
            self.arm.go(ctx, P.p, P.R)
            if gr.close_tick(ctx):
                self._to(ctx, "sense")
            elif ctx.t - self.tp > 2.5:
                ctx.mark(skill=self.name, event="no_touch", F=[round(s[k_]["F"], 1) for k_ in ("thumb", "finger")])
                return "fail"
        elif self.phase == "sense":
            self.arm.go(ctx, P.p, P.R, correct=False)
            gr.force_tick(ctx, F_goal=max(1.0, 2.0 * gr.F_touch))               # a light hold while reading
            if ctx.t - self.tp >= self.settle_s:
                e = [s[k_]["edge"] if s[k_]["edge"] is not None else -99.0 for k_ in ("thumb", "finger")]
                bad = [k_ for k_, v in zip(("thumb", "finger"), e) if v < self.edge_mm]
                ctx.mark(skill=self.name, event="sense", n=self.n, edge_mm=[round(v, 1) for v in e],
                         links=[sorted(s[k_]["links"], key=s[k_]["links"].get)[-1:] for k_ in ("thumb", "finger")],
                         other=round(s["other"], 1),
                         p_mm=[None if s[k_]["p"] is None else np.round(s[k_]["p"] * 1e3, 1).tolist() for k_ in ("thumb", "finger")])
                if not bad or self.n >= self.tries:
                    if bad:
                        bb[self.key + "_edge_warn"] = e
                        if self.strict:
                            return "fail"
                    self._to(ctx, "squeeze")
                else:
                    tp, fp = self.g.pads_o()
                    dv = np.zeros(3)
                    for k_, ref in (("thumb", tp), ("finger", fp)):
                        if k_ in bad and s[k_]["p"] is not None:
                            dv += (s[k_]["p"] - ref) / len(bad)
                    dv = dv - (dv @ self.g.u_o) * self.g.u_o               # in-face part: move the hand back by it
                    nv = float(np.linalg.norm(dv))
                    if nv > self.shift_max:
                        dv *= self.shift_max / nv
                    self.shift = self.shift - dv
                    self.n += 1
                    bb[self.key + "_recentred"] = self.n
                    self._to(ctx, "approach")
        elif self.phase == "squeeze":
            self.arm.go(ctx, P.p, P.R, correct=False)
            gr.force_tick(ctx)
            ok = min(gr.Ff["thumb"], gr.Ff["finger"]) > 0.7 * gr.F_goal
            self.t_ok = (getattr(self, "t_ok", None) or ctx.t) if ok else None
            if self.t_ok is not None and ctx.t - self.t_ok >= 0.15:
                gr.ref = None
                m = gr.monitor(ctx)
                bb[self.key + "_held"], bb[self.key + "_state"] = True, gr.state()
                ctx.mark(skill=self.name, event="held", F=[round(v, 1) for v in m["F"]], edge_mm=m["edge"],
                         d_mm=[round(gr.d[k_] * 1e3, 1) for k_ in ("thumb", "finger")],
                         Fc=[round(gr.Fc[k_], 1) for k_ in ("thumb", "finger")], recentred=self.n)
                gr.write(ctx)
                return "done"
        gr.write(ctx)
        return "run"


class PadSeat(Skill):
    """Closed-loop seat of a planned PadGrasp on obj (claims arm + hand). Start with the wrist near
    grasp.wrist(pos, R, back=...) and the hand at grasp.q_open(). `grasp` may be a callable ctx -> PadGrasp.
    DONE: blackboard[key + "_held"]; FAILED: no touch / timeout (/ a pad still on an edge with strict=True)."""
    name = "pad_seat"

    def __init__(self, side, obj, grasp, key, *, F_goal=8.0, grip_kw=None, **seat_kw):
        self.side, self.obj, self.grasp, self.key, self.F_goal = side, obj, grasp, key, F_goal
        self.grip_kw, self.seat_kw = dict(grip_kw or {}), seat_kw
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = seat_kw.get("timeout_s", 8.0) + 1.0

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        g = self.grasp(ctx) if callable(self.grasp) else self.grasp
        self.arm = _Arm(self.side)
        self.arm.start(ctx)
        self.grip = _Grip(self.side, g, self.obj, self.key, F_goal=self.F_goal, **self.grip_kw)
        self.seat = _Seat(self.arm, self.grip, name=self.name, **self.seat_kw)
        self.seat.start(ctx)
        self.t_expected_end = ctx.t + 1.5
        ctx.mark(skill=self.name, event="start", phi=round(math.degrees(g.phi)), axis=g.axis)

    def step(self, ctx):
        r = self.seat.step(ctx)
        return Status.RUNNING if r == "run" else (Status.DONE if r == "done" else Status.FAILED)


class PadHold(Skill):
    """Hand-only hold after PadSeat (same grasp / key): per-side force loop + contact monitor until
    blackboard[key + "_open"], then opens (key + "_released"). F_goal: N per side or callable ctx -> N."""
    name = "pad_hold"

    def __init__(self, side, obj, grasp, key, *, F_goal=8.0, T_open=0.3, timeout_s=60.0, **grip_kw):
        self.side, self.obj, self.grasp, self.key, self.F_goal = side, obj, grasp, key, F_goal
        self.T_open, self.grip_kw = T_open, grip_kw
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s

    def start(self, ctx):
        g = self.grasp(ctx) if callable(self.grasp) else self.grasp
        F = self.F_goal(ctx) if callable(self.F_goal) else self.F_goal
        self.grip = _Grip(self.side, g, self.obj, self.key, F_goal=F, **self.grip_kw)
        st = ctx.blackboard.get(self.key + "_state")
        if st:
            self.grip.load(st)
        self.t_rel = None
        self.t_expected_end = ctx.t + 1.0

    def step(self, ctx):
        gr, bb = self.grip, ctx.blackboard
        gr.read(ctx)
        if self.t_rel is None and bb.get(self.key + "_open"):
            self.t_rel, self.d_rel, self.F_rel = ctx.t, dict(gr.d), dict(gr.Fc)
        if self.t_rel is not None:
            u = M.minjerk(min(1.0, (ctx.t - self.t_rel) / self.T_open))
            for sd, o in (("thumb", gr.open_t), ("finger", gr.open_f)):
                gr.d[sd] = self.d_rel[sd] + u * (-o - self.d_rel[sd])
                gr.Fc[sd] = (1.0 - u) * self.F_rel[sd]
            gr.write(ctx)
            if u >= 1.0:
                bb[self.key + "_released"] = True
                return Status.DONE
            return Status.RUNNING
        gr.force_tick(ctx, F_goal=self.F_goal(ctx) if callable(self.F_goal) else None)
        gr.monitor(ctx)
        bb[self.key + "_state"] = gr.state()
        gr.write(ctx)
        return Status.RUNNING


class _Pull:
    """The monitored loaded move: straight pull (axis, dist) and / or a turn (axis_t, angle, pivot) of the wrist,
    rigid with the pinch; reads the grip's monitor every tick."""

    def __init__(self, arm: _Arm, key, *, axis=None, dist=0.0, turn=None, T=1.0, edge_abort=1.5, slip_mm=12.0,
                 until=None, name="pad_pull", progress=None):
        self.arm, self.key, self.T, self.until, self.name = arm, key, float(T), until, name
        self.axis, self.dist, self.turn = (None if axis is None else _unit(axis)), float(dist), turn
        self.edge_abort, self.slip_mm, self.progress = edge_abort, slip_mm, progress

    def start(self, ctx, frac0=0.0):
        self.p0, self.R0 = self.arm.cmd_pose(ctx)
        self.t0, self.u, self.frac0 = ctx.t, 0.0, float(frac0)
        if self.turn is not None:
            ax, ang, pv = self.turn
            self.pv = np.asarray(pv(ctx) if callable(pv) else pv, float)

    def step(self, ctx, mon) -> str:
        bb = ctx.blackboard
        why = None
        if mon is not None:
            e = [v for v in mon["edge"] if v is not None]
            if mon["lost"] or len(e) < 2:
                why = "lost"
            elif min(e) < self.edge_abort:
                why = f"edge {min(e):.1f} mm"
            elif mon["drift"] > self.slip_mm:
                why = f"slip {mon['drift']:.1f} mm"
        if why:
            bb[self.key + "_abort"] = why
            ctx.mark(skill=self.name, event="abort", why=why, u=round(self.u, 3))
            return "abort"
        rem = 1.0 - self.frac0
        self.u = M.minjerk(min(1.0, (ctx.t - self.t0) / max(self.T * rem, 0.25)))
        f = self.u * rem
        p, R = self.p0.copy(), self.R0
        if self.turn is not None:
            ax, ang, _ = self.turn
            Rt = M._exp(_unit(ax) * float(ang) * f)
            p, R = self.pv + Rt @ (self.p0 - self.pv), Rt @ self.R0
        if self.axis is not None:
            p = p + self.axis * self.dist * f
        self.arm.go(ctx, p, R)
        if self.until is not None and self.until(ctx):
            ctx.mark(skill=self.name, event="until", u=round(self.u, 3))
            return "done"
        return "done" if self.u >= 1.0 else "run"

    def frac(self):
        return self.frac0 + self.u * (1.0 - self.frac0)


class PadPull(Skill):
    """Arm-only monitored pull / twist while a PadHold (same key) holds the object. axis: world unit vector or
    callable ctx -> vector; dist m; turn = (axis_world, angle_rad, pivot_world | callable). FAILED on a monitor abort
    (blackboard[key + "_abort"] = why): re-seat (PadSeat) and pull again, or use PadPinchPull which does that."""
    name = "pad_pull"

    def __init__(self, side, key, *, axis=None, dist=0.0, turn=None, T=1.0, until=None, **kw):
        self.side, self.key, self.kw = side, key, dict(axis=axis, dist=dist, turn=turn, T=T, until=until, **kw)
        self.claims = (f"{side}_arm",)
        self.timeout_s = T + 4.0

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.arm = _Arm(self.side)
        self.arm.start(ctx)
        kw = dict(self.kw)
        if callable(kw["axis"]):
            kw["axis"] = kw["axis"](ctx)
        self.pull = _Pull(self.arm, self.key, name=self.name, **kw)
        self.pull.start(ctx)
        self.t_expected_end = ctx.t + self.kw["T"]

    def step(self, ctx):
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        r = self.pull.step(ctx, ctx.blackboard.get(self.key + "_mon"))
        return Status.RUNNING if r == "run" else (Status.DONE if r == "done" else Status.FAILED)


class PadPinchPull(Skill):
    """Seat + monitored pull / twist + re-grip in one Skill (claims arm + hand): PadSeat's seat, then the move with the
    force loop running; on a monitor abort (edge / slip / lost) the hand opens, re-seats on the object's MEASURED pose
    and the move goes on for the remaining fraction, up to `regrips` times. Ends DONE with the pinch still squeezed
    (follow with PadHold on the hand lane for a carry), FAILED when the re-grips are used up or a seat fails.
    F_pull: N per side during the move (default F_goal). done(ctx) -> True ends the move early (e.g. withdrawal)."""
    name = "pad_pinch_pull"

    def __init__(self, side, obj, grasp, key, *, axis=None, dist=0.0, turn=None, T=1.0, F_goal=8.0, F_pull=None,
                 regrips=2, done=None, grip_kw=None, seat_kw=None, pull_kw=None, hold_s=0.0):
        self.side, self.obj, self.grasp, self.key = side, obj, grasp, key
        self.axis, self.dist, self.turn, self.T, self.done = axis, dist, turn, T, done
        self.F_goal, self.F_pull, self.regrips = F_goal, (F_goal if F_pull is None else F_pull), regrips
        self.grip_kw, self.seat_kw, self.pull_kw, self.hold_s = dict(grip_kw or {}), dict(seat_kw or {}), dict(pull_kw or {}), hold_s
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = (regrips + 1) * (T + 9.0)

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        g = self.grasp(ctx) if callable(self.grasp) else self.grasp
        self.g = g
        self.arm = _Arm(self.side)
        self.arm.start(ctx)
        self.grip = _Grip(self.side, g, self.obj, self.key, F_goal=self.F_goal, **self.grip_kw)
        self.seat = _Seat(self.arm, self.grip, name=self.name, **self.seat_kw)
        self.seat.start(ctx)
        self.phase, self.n_re, self.frac = "seat", 0, 0.0
        self.t_expected_end = ctx.t + self.T + 2.0
        ctx.mark(skill=self.name, event="start", phi=round(math.degrees(g.phi)), axis=g.axis)

    def _begin_pull(self, ctx):
        ax = self.axis(ctx) if callable(self.axis) else self.axis
        self.pull = _Pull(self.arm, self.key, axis=ax, dist=self.dist, turn=self.turn, T=self.T, until=self.done,
                          name=self.name, **self.pull_kw)
        self.pull.start(ctx, frac0=self.frac)
        self.phase = "pull"

    def step(self, ctx):
        bb = ctx.blackboard
        if self.phase == "seat":
            r = self.seat.step(ctx)
            if r == "fail":
                return Status.FAILED
            if r == "done":
                self._begin_pull(ctx)
            return Status.RUNNING
        gr = self.grip
        gr.read(ctx)
        if self.phase == "pull":
            gr.force_tick(ctx, F_goal=self.F_pull)
            mon = gr.monitor(ctx)
            r = self.pull.step(ctx, mon)
            gr.write(ctx)
            bb[self.key + "_state"] = gr.state()
            if r == "done":
                ctx.mark(skill=self.name, event="pulled", regrips=self.n_re, F=[round(v, 1) for v in mon["F"]],
                         edge_mm=mon["edge"], drift_mm=round(mon["drift"], 1))
                bb[self.key + "_pulled"], bb[self.key + "_regrips"] = True, self.n_re
                self.phase, self.t_end = "hold", ctx.t
            elif r == "abort":
                if self.done is not None and self.done(ctx):
                    bb[self.key + "_pulled"] = True
                    return Status.DONE
                if self.n_re >= self.regrips:
                    return Status.FAILED
                self.n_re += 1
                self.frac = self.pull.frac()
                bb.pop(self.key + "_lost", None)
                gr.t_lost = None
                self.seat.start(ctx)                      # opens, re-approaches the measured pose, closes, senses
                self.phase = "seat"
            return Status.RUNNING
        gr.force_tick(ctx, F_goal=self.F_pull)             # "hold": a short settle with the loop on
        gr.monitor(ctx)
        gr.write(ctx)
        bb[self.key + "_state"] = gr.state()
        return Status.DONE if ctx.t - self.t_end >= self.hold_s else Status.RUNNING
