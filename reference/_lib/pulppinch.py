"""Pulp pinch: pads placed FLAT, pulp to pulp, opposed through the object's centre.

Why (measured): PinchShape's "pad normal" terms use link origin -> pad centre, which is mostly the distal phalanx's own
axis, so its postures point the distal phalanges AT each other (a tip pinch: steep phalanges, contact on the capsule's
round end). Under a pull along the fingers the tips then roll off (hair_dryer plug: thumb normal 22 -> 11 -> 0 N,
plug out 4.4 of 15.4 mm), and on a thin handle the object pivots / toggles between two near-point contacts (utensils).
People hold such things on the flat pulp of the distal pads (pulp pinch, Feix 9 / 8 "palmar pinch" / "prismatic
2 finger"): distal phalanges parallel to the faces, the two pad normals on one line through the object.

PulpShape = PinchShape's variables and aperture grid, with the cost on the pads' TRUE outward normals (the pad bodies'
own axis): thumb pad normal along thumb -> fingers, finger pad normals against it, the pad centres `w` apart. The line
between the pad centres is then the common normal: the squeeze is balanced (no net force, no net moment).
Opt-in: nothing uses it unless a plan asks (PulpShape.of(...), PinchPickPlace(shape=...)).

Per-side closing: over the aperture grid the thumb is nearly a fixed anvil (the fingers' MCP does the closing),
so a shape aperture cannot bring the THUMB to an object or back it off. close_step(x, d_t, d_f) moves each side's pad
centre along the line between the pads with its pad normal kept (damped least squares on that side's own joints: the
thumb's 5, the fingers' 2); q_open(w, open_t, open_f) is the pinch at w with each side backed off by its own margin (the
hand a plan reaches with, so that a few mm of reach error still straddles the object); padgrip.PadHold closes each side
from there until it touches.
"""
from __future__ import annotations

import math

import numpy as np

from . import pickplace as PP


class PulpShape(PP.PinchShape):
    """One posture per aperture w (m between the thumb pad centre and the finger pad centre(s)).
    fingers = 1: thumb pulp against the index pulp; 2: against the index + middle pulps (their midpoint).
    Extra readouts (wrist frame, at aperture w): attitude(w) -> dict(thumb_deg, finger_deg = each distal phalanx's
    angle to the face plane (0 = flat), normal_deg = angle between the two pad normals' line and thumb -> fingers,
    tip_ahead = m the fingertips reach past the pad centres along the distal direction); distal(w) -> unit distal
    direction normal to thumb -> fingers (the way the pads point: use it as the approach `a` to lay the phalanges
    along a face)."""
    GRID = np.array([0.003, 0.008, 0.014, 0.02, 0.027, 0.035, 0.045, 0.06, 0.08])
    K_NORMAL = 1.0           # weight of the pad-normal opposition (PinchShape: 0.3 on the phalanx axes)

    @classmethod
    def of(cls, ctx, side: str, fingers: int = 1, in_range: str = "natural") -> "PulpShape":
        key = f"pp_pulpshape_{side}_{fingers}_{in_range}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, fingers=fingers, in_range=in_range)
        return ctx.blackboard[key]

    def __init__(self, ctx, side: str, fingers: int = 1, in_range: str = "natural"):
        from scipy.optimize import minimize
        self.side, self.ctx, self.nf_opp = side, ctx, int(fingers)
        self.tip = fingers == 1                      # PinchShape._fk: F = the index pad alone
        self.in_range = self._mode(in_range)
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        lo, hi = PP._LO.copy(), PP._HI.copy()
        lo[3], lo[4], lo[5], lo[6] = -0.3, -0.3, 0.0, 0.0       # the pulp pinch extends the thumb IP / MCP and the
        hi[5] = 1.45                                           # finger IPs (clipped to the hand's ranges below)
        self._sgn = None
        if self.in_range != "legacy":
            lo, hi = self._range_bounds(lo, hi)
        self._lo, self._hi = lo.copy(), hi.copy()
        x0 = np.clip(np.array([0.5, 0.9, 0.9, 0.1, 0.0, 1.0, 0.25]), lo, hi)
        span = PP._HI - PP._LO
        xs, prev = [], x0.copy()
        for w in self.GRID[::-1]:                    # from wide to narrow: each posture seeds the next
            def cost(x, w=w, prev=prev):
                g = self._geo(x)
                d = g["F"] - g["T"]
                n = float(np.linalg.norm(d))
                u = d / (n + 1e-9)
                c = 4000.0 * (n - w) ** 2 + self.K_NORMAL * ((1 - g["tn"] @ u) + (1 + g["fn"] @ u))
                c += 0.3 * (g["ta"] @ u) ** 2 + 0.3 * (g["fa"] @ u) ** 2      # distal phalanges in the face plane
                c += 0.1 * (1 - g["ta"] @ g["fa"])                            # ... and pointing the same way
                return c + 0.02 * float(np.sum(((x - x0) / span) ** 2)) + 0.05 * float(np.sum(((x - prev) / span) ** 2))
            best = None
            for seed in (prev, x0):
                r = minimize(cost, seed, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 300})
                if best is None or r.fun < best.fun:
                    best = r
            xs.append(best.x)
            prev = best.x
        self.xs = np.array(xs[::-1])
        self.w_real = np.array([float(np.linalg.norm(self._fk(x)[1] - self._fk(x)[0])) for x in self.xs])
        ctx.kin.sync(self.q0)

    # ---- geometry ----------------------------------------------------------------------------------------------------
    def _geo(self, x) -> dict:
        """Wrist-frame pad centres T / F, outward pad normals tn / fn, distal phalanx directions ta / fa, fingertips."""
        k, s = self.ctx.kin, PP._SN[self.side]
        k.sync(self.q0)
        k.set_commanded(self._q(x))
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        loc = lambda p: W.R.T @ (np.asarray(p, float) - W.p)   # noqa: E731
        links = [("Thumb3", "Thumb2")] + [("Index4", "Index3"), ("Middle4", "Middle3")][:self.nf_opp]
        if self._sgn is None:
            # the pad body's z axis is the pad disc's normal; outward = away from the phalanx's axis
            self._sgn = {}
            for d_, p_ in links:
                P, B, A = k.body_pose(f"{s}{d_}_pad"), k.body_pose(s + d_), k.body_pose(s + p_)
                ax = (B.p - A.p) / np.linalg.norm(B.p - A.p)
                off = (P.p - B.p) - ((P.p - B.p) @ ax) * ax
                self._sgn[d_] = 1.0 if float(P.R[:, 2] @ off) >= 0 else -1.0
        out = []
        for d_, p_ in links:
            P, B, A = k.body_pose(f"{s}{d_}_pad"), k.body_pose(s + d_), k.body_pose(s + p_)
            ax = P.p - B.p                                  # distal joint -> pad centre, less its normal part
            nrm = self._sgn[d_] * P.R[:, 2]
            ax = ax - (ax @ nrm) * nrm
            out.append((loc(P.p), W.R.T @ nrm, W.R.T @ (ax / (np.linalg.norm(ax) + 1e-9))))
        tips = k.fingertips(self.side)
        T, tn, ta = out[0]
        F = np.mean([o[0] for o in out[1:]], 0)
        fn = np.mean([o[1] for o in out[1:]], 0)
        fa = np.mean([o[2] for o in out[1:]], 0)
        return {"T": T, "F": F, "tn": tn, "fn": fn / np.linalg.norm(fn), "ta": ta, "fa": fa / np.linalg.norm(fa),
                "tipT": loc(tips[0]), "tipF": loc(tips[1]), "pads": [o[0] for o in out[1:]]}

    def attitude(self, w: float) -> dict:
        g = self._geo(self.x(w))
        self.ctx.kin.sync(self.q0)
        d = g["F"] - g["T"]
        u = d / np.linalg.norm(d)
        a = self._distal(g, u)
        return {"w": float(np.linalg.norm(d)),
                "thumb_deg": math.degrees(math.asin(float(np.clip(abs(g["ta"] @ u), 0, 1)))),
                "finger_deg": math.degrees(math.asin(float(np.clip(abs(g["fa"] @ u), 0, 1)))),
                "normal_deg": (math.degrees(math.acos(float(np.clip(g["tn"] @ u, -1, 1)))),
                               math.degrees(math.acos(float(np.clip(-g["fn"] @ u, -1, 1))))),
                "tip_ahead": (float((g["tipT"] - g["T"]) @ a), float((g["tipF"] - g["F"]) @ a)),
                "between_deg": math.degrees(math.acos(float(np.clip(g["ta"] @ g["fa"], -1, 1))))}

    @staticmethod
    def _distal(g, u):
        a = g["ta"] + g["fa"]
        a = a - (a @ u) * u
        return a / (np.linalg.norm(a) + 1e-9)

    def distal(self, w: float) -> np.ndarray:
        g = self._geo(self.x(w))
        self.ctx.kin.sync(self.q0)
        d = g["F"] - g["T"]
        return self._distal(g, d / np.linalg.norm(d))

    def frame(self, w: float, approach: str = "distal"):
        """(centre between the pads, unit thumb -> fingers, unit approach) in the wrist frame. approach "distal"
        (default): the way the distal phalanges point (lay it along the face the pads rest on); "wrist": PinchShape's
        wrist -> centre direction."""
        if approach != "distal":
            return super().frame(w)
        g = self._geo(self.x(w))
        self.ctx.kin.sync(self.q0)
        d = g["F"] - g["T"]
        u = d / np.linalg.norm(d)
        return 0.5 * (g["T"] + g["F"]), u, self._distal(g, u)

    def q(self, w: float, fingers: int | None = None) -> dict:
        """Hand targets at aperture w; `fingers` long fingers stay in the shape (default: the opposing ones), the rest
        tucked."""
        return self._q(self.x(w), self.nf_opp if fingers is None else fingers)

    # ---- per-side closing ----------------------------------------------------------------------------------------
    def q_of(self, x, fingers: int | None = None) -> dict:
        return self._q(np.asarray(x, float), self.nf_opp if fingers is None else fingers)

    def close_step(self, x, d_t: float = 0.0, d_f: float = 0.0, rho: float = 0.02, lam: float = 1e-5,
                   h: float = 1e-3) -> np.ndarray:
        """Shape variables after the thumb pad moved d_t m toward the fingers and the finger pad(s) d_f m toward the
        thumb (negative = away), along the line between the pad centres, each side on its own joints and with its pad
        normal kept (weight rho m per rad). Steps of <= 2 mm; clipped to the shape's joint bounds."""
        from scipy.optimize import lsq_linear
        x = np.array(x, float)
        n = max(1, int(math.ceil(max(abs(d_t), abs(d_f)) / 0.002)))
        for _ in range(n):
            g0 = self._geo(x)
            u = g0["F"] - g0["T"]
            u = u / (np.linalg.norm(u) + 1e-9)
            J, Jn = np.zeros((3, 7)), np.zeros((3, 7))
            for j in range(7):
                xx = x.copy()
                xx[j] += h
                g = self._geo(xx)
                kp, kn = ("T", "tn") if j < 5 else ("F", "fn")
                J[:, j], Jn[:, j] = (g[kp] - g0[kp]) / h, (g[kn] - g0[kn]) / h
            for sl, d in ((slice(0, 5), u * (d_t / n)), (slice(5, 7), -u * (d_f / n))):
                if not np.any(d):
                    continue
                m_ = sl.stop - sl.start
                A = np.vstack([J[:, sl], rho * Jn[:, sl], math.sqrt(lam) * np.eye(m_)])
                b = np.concatenate([d, np.zeros(3 + m_)])
                # bounded: a joint at its limit is left out by the solve itself (clipping after it bends the step)
                x[sl] += lsq_linear(A, b, bounds=(np.minimum(self._lo[sl] - x[sl], -1e-9), np.maximum(self._hi[sl] - x[sl], 1e-9))).x
            x = np.clip(x, self._lo, self._hi)
        self.ctx.kin.sync(self.q0)
        return x

    def x_open(self, w: float, open_t: float = 0.006, open_f: float = 0.015) -> np.ndarray:
        return self.close_step(self.x(w), -float(open_t), -float(open_f))

    def q_open(self, w: float, open_t: float = 0.006, open_f: float = 0.015, fingers: int | None = None) -> dict:
        """Hand targets of the pinch at aperture w with the thumb pad backed off open_t m and the finger pad(s)
        open_f m (each along the pinch line, pad normals kept): pose the hand with frame(w), reach with this."""
        return self.q_of(self.x_open(w, open_t, open_f), fingers)

    def sides(self, x) -> dict:
        """Wrist-frame pad centres / normals of the shape variables x (dev read-out)."""
        g = self._geo(np.asarray(x, float))
        self.ctx.kin.sync(self.q0)
        return g
