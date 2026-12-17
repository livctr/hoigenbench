"""webpinch: the "web" pinch of a thick flat object at a free edge (a book's spine, a tray's rim, a board's edge).

Opt-in hand shape (2026-11-22). Nothing imports it unless a plan does. Reads only ctx.obs and the
private kinematic copy ctx.kin (plan time), like the reference plans' _lib shapes: no simulator state, hooks or welds.

    from hoigenbench.grasp import webpinch as WP
    sh = WP.WebPinchShape.of(ctx, "R", thick=0.028)        # solved once per (side, thickness, options), cached
    q = sh.q(1.0)                                          # hand targets: -1 open, 0 preshape, 1 contact, 2 squeezed
    c, u, a, e = sh.frame()                                # wrist frame: pinch centre, thumb->fingers, finger heading,
                                                           # edge point (where the object's free edge sits in the web)
    P = sh.wrist_pose(c_w, u_w, a_w)                       # wrist Pose putting the pinch centre at c_w (world) with
                                                           # thumb->fingers along u_w and the fingers pointing along a_w
    sh.report                                              # thumb joint angles (deg), comfort check, depth, aperture

The grip: the four long fingers lie nearly straight and side by side on one face (their proximal and middle phalanges
carry the contact), the thumb is in palmar abduction and presses its pad on the other face, opposite the index /
middle proximal phalanges; the object's free edge sits in the first web space (between the thumb's proximal phalanx
and the index metacarpal). The pinch axis is the PALM NORMAL and the aperture is the object's thickness. This is how a
person holds a hardcover by its spine to shelve it, or a tablet / tray by its edge (the "lateral-palmar" or C grip).

Why a new shape: PalmPinchShape (reference/_lib/flatpinch.py) and the precision pinches oppose the thumb pad to
the index / middle DISTAL pads; their optimum is a tip pinch (index MCP 0.8-0.9, curl 1.1, max aperture 47 mm), so
the pinch axis lies along the fingers and a 28 mm book held by its spine needs the hand turned 60-90 deg out of the
"handshake" orientation (IK 30-260 mm at the shelf gap). Here the finger contact is the flat
palmar surface of the proximal / middle phalanges, so the aperture is set by the thumb alone (palmar abduction).

Thumb comfort: the solve keeps the thumb MCP / IP inside the "pad" window of skills.hand.THUMB_WINDOWS
(MCP -9..30 deg, IP -15..45 deg) and every thumb joint >= 6 deg inside this body's range (hand v3's anatomical CMC
ranges); `report["thumb_ok"]` re-checks the solved posture. Long fingers: MCP 0-35 deg, curl 0-30 deg (nearly
straight, the fingers flat on the face; ring / little slightly more flexed, as a relaxed hand).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.hand import END_MARGIN_DEG, THUMB_WINDOWS
from hoigenbench.skills.kin import Pose

SN = {"R": "RightHand", "L": "LeftHand"}
LONG = (("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("little", "Pinky"))
THUMB_J = ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex")
_VARS = THUMB_J + ("f_mcp_flex", "f_curl")
# solve windows (rad): thumb MCP / IP inside the "pad" window; long fingers nearly straight
_W = THUMB_WINDOWS["pad"]
_FING_LO = np.array([0.0, 0.0])
_FING_HI = np.array([0.26, 0.45])       # MCP <= 15 deg: with the fingers flat on the face a flexed MCP puts the palm
                                        # across the object's thickness and the wrist past its extension range
_X0 = np.array([0.6, 0.6, 0.6, 0.15, 0.15, 0.25, 0.15])


def _unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


class WebPinchShape:
    """One thickness, one hand posture family. Options:
      thick       object thickness at the grip (m): the aperture between the thumb pad skin and the finger skin
      depth       wanted distance (m) from the free edge to the thumb pad along the fingers (default 0.035)
      squeeze_m   at a = 2 the thumb pad is aimed this far inside the far face (default 0.012)
      open_m      at a = -1 the thumb pad is this far outside the far face (default 0.035); a = 0: open_m / 3
      thumb_on    "index" (pad opposite the index, default) | "mid" (between index and middle)
      mcp_max     long-finger MCP flexion cap (rad, default 0.26): more MCP flexion buys depth (the pad lands further
                  along the fingers: 35 mm at 42 deg) but swings the palm across the thickness, so the wrist must
                  extend by as much (the shelf-gap pose ran out of wrist extension at 42 deg)
    """

    @classmethod
    def of(cls, ctx, side, thick, **kw):
        key = f"webpinch_{side}_{float(thick):.4f}_" + "_".join(f"{k}={v}" for k, v in sorted(kw.items()))
        bb = ctx.blackboard
        if key not in bb:
            bb[key] = cls(ctx, side, thick, **kw)
        return bb[key]

    def __init__(self, ctx, side, thick, depth=0.035, squeeze_m=0.012, open_m=0.035, thumb_on="index",
                 mcp_max=None):
        self.ctx, self.side, self.thick, self.depth = ctx, side, float(thick), float(depth)
        self.squeeze_m, self.open_m, self.thumb_on = float(squeeze_m), float(open_m), thumb_on
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        k = ctx.kin
        info = ctx.info
        jr = dict(zip(info["joint_names"], np.asarray(info["joint_ranges"], float)))
        ar = dict(zip(info["actuator_names"], np.asarray(info["actuator_ranges"], float)))
        self.lo, self.hi = {}, {}
        for a in info["actuators"]:
            n = a["name"]
            if n.startswith(side + "_"):
                lo, hi = ar[n]
                if a["kind"] == "joint" and a["target"] in jr:
                    lo, hi = max(lo, jr[a["target"]][0]), min(hi, jr[a["target"]][1])
                self.lo[n], self.hi[n] = float(lo), float(hi)
        m = math.radians(END_MARGIN_DEG)
        lo, hi = [], []
        for j in THUMB_J:
            l_, h_ = self.lo[f"{side}_{j}"] + m, self.hi[f"{side}_{j}"] - m
            if j in _W:
                l_, h_ = max(l_, math.radians(_W[j][0])), min(h_, math.radians(_W[j][1]))
            lo.append(l_)
            hi.append(h_)
        self.x_lo = np.r_[lo, _FING_LO]
        self.x_hi = np.r_[hi, _FING_HI]
        if mcp_max is not None:
            self.x_hi[5] = float(mcp_max)
        self._geoms(k)
        self._palmar_axis(k)
        # the contact posture (a = 1), the preshape (a = 0), open (a = -1), squeezed (a = 2)
        self.x1, self.diag1 = self._solve(self.thick, _X0)
        self.x0, self.diag0 = self._solve(self.thick + self.open_m / 3, self.x1, fingers=self.x1[5:])
        self.xo, self.diago = self._solve(self.thick + self.open_m, self.x0, fingers=self.x1[5:])
        self.x2, self.diag2 = self._solve(max(0.002, self.thick - self.squeeze_m), self.x1, fingers=self.x1[5:],
                                          free_edge=True)
        k.sync(self.q0)
        self.report = self._report()

    # -- model geometry ------------------------------------------------------------------------------------------------
    def _geoms(self, k):
        m, S = k.m, SN[self.side]
        self.gid = {}
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if b.startswith(S) and (m.geom_contype[g] | m.geom_conaffinity[g]):
                self.gid.setdefault(b[len(S):] or "palm", []).append(g)

    def _q(self, x):
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(THUMB_J, x[:5])}
        for i, (f, _) in enumerate(LONG):
            extra = 0.03 * max(0, i - 1)                       # ring / little a touch more flexed (all flat on the face)
            q[f"{s}_{f}_mcp_flex"] = float(x[5]) + extra
            q[f"{s}_{f}_curl"] = float(x[6]) + extra
            q[f"{s}_{f}_mcp_abd"] = 0.0
        return q

    def _pose(self, x):
        k = self.ctx.kin
        k.sync(self.q0)
        k.set_commanded(self._q(x))
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return W

    def _caps(self, W, part):
        """[(a, b, r)] capsule axis ends + radius (sphere: a = b) of a hand part, in the wrist frame."""
        k = self.ctx.kin
        out = []
        for g in self.gid.get(part, []):
            p = W.R.T @ (k.d.geom_xpos[g] - W.p)
            R = W.R.T @ k.d.geom_xmat[g].reshape(3, 3)
            r, h = float(k.m.geom_size[g][0]), float(k.m.geom_size[g][1])
            if int(k.m.geom_type[g]) == 3:
                out.append((p - h * R[:, 2], p + h * R[:, 2], r))
            else:
                out.append((p, p, r))
        return out

    def _palmar_axis(self, k):
        """The index proximal phalanx's palmar direction in its own body frame (finite difference of MCP flexion)."""
        S, s = SN[self.side], self.side
        x = _X0.copy()
        x[5], x[6] = 0.0, 0.0
        W = self._pose(x)
        b = k.m.body(f"{S}Index2").id
        Rb = W.R.T @ k.d.xmat[b].reshape(3, 3)
        tip0 = W.R.T @ (k.d.xpos[k.m.body(f"{S}Index4").id] - W.p)
        base = W.R.T @ (k.d.xpos[b] - W.p)
        x[5] = 0.2
        W = self._pose(x)
        tip1 = W.R.T @ (k.d.xpos[k.m.body(f"{S}Index4").id] - W.p)
        d = _unit(tip0 - base)
        n = _unit((tip1 - tip0) - ((tip1 - tip0) @ d) * d)
        self.n_loc = Rb.T @ n
        del s

    def _plane(self, W, x):
        """The finger face frame at posture x (wrist frame): origin O on the palmar skin at the index/middle MCPs,
        d along the proximal phalanges, n palmar normal (toward the thumb side of the object), l radial (index side)."""
        k, S = self.ctx.kin, SN[self.side]
        R2 = W.R.T @ k.d.xmat[k.m.body(f"{S}Index2").id].reshape(3, 3)
        n = _unit(R2 @ self.n_loc)
        ci, cm = self._caps(W, "Index2")[0], self._caps(W, "Middle2")[0]
        # the MCP end of each proximal phalanx capsule (the end nearer the wrist) -> its distal end
        ai, bi = (ci[0], ci[1]) if np.linalg.norm(ci[0]) < np.linalg.norm(ci[1]) else (ci[1], ci[0])
        am, bm = (cm[0], cm[1]) if np.linalg.norm(cm[0]) < np.linalg.norm(cm[1]) else (cm[1], cm[0])
        d = _unit(0.5 * ((bi - ai) + (bm - am)))
        n = _unit(n - (n @ d) * d)
        l = _unit(np.cross(n, d))
        if (ai - am) @ l < 0:
            l = -l
        r = 0.5 * (ci[2] + cm[2])
        O = 0.5 * (ai + am) + r * n
        half = 0.5 * float((ai - am) @ l)
        return O, d, n, l, half

    def _thumb_pad(self, W):
        """(skin point, outward pad normal) of the thumb pad, wrist frame."""
        pads = self._caps(W, "Thumb3_pad")
        P = np.mean([p[0] for p in pads], axis=0)
        rp = pads[0][2]
        a, b, _ = self._caps(W, "Thumb3")[0]
        t = np.clip((P - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        npad = _unit(P - (a + t * (b - a)))
        return P + rp * npad, npad

    def geometry(self, x):
        """Everything the cost and the frame need at posture x (wrist frame)."""
        W = self._pose(x)
        O, d, n, l, half = self._plane(W, x)
        T, npad = self._thumb_pad(W)
        rel = T - O
        g = {"O": O, "d": d, "n": n, "l": l, "half": half, "T": T, "npad": npad,
             "tn": float(rel @ n), "td": float(rel @ d), "tl": float(rel @ l)}
        # the edge: the most distal point (along d) of any thumb / palm geometry inside the slab 0 < n < w
        w = g["tn"]
        e, who = -1.0, ""
        for part in ("Thumb1", "Thumb2", "Thumb3", "palm", "_pad_thenar", "Index1", "Middle1"):
            for a, b, r in self._caps(W, part):
                for s_ in np.linspace(0, 1, 7):
                    p = a + s_ * (b - a) - O
                    pn, pd = float(p @ n), float(p @ d)
                    if part == "Thumb3" and pn - r >= w - 0.004:
                        continue                                 # the distal phalanx on the far face (the contact)
                    if pn + r > 0.002 and pn - r < w - 0.002 and pd + r > e:
                        e, who = pd + r, part
        g["edge_d"], g["edge_by"] = e, who
        # finger tips (for the hand's reach along the face)
        tips = [self._caps(W, f"{B}4")[0] for _, B in LONG]
        g["tip_d"] = float(max(max((p[0] - O) @ d, (p[1] - O) @ d) for p in tips))
        g["W"] = W
        return g

    # -- solve ---------------------------------------------------------------------------------------------------------
    def _solve(self, w, x_init, fingers=None, free_edge=False):
        from scipy.optimize import minimize
        lo, hi = self.x_lo.copy(), self.x_hi.copy()
        if fingers is not None:
            lo[5:], hi[5:] = fingers, fingers
        mid = 0.5 * (lo + hi)
        span = np.maximum(hi - lo, 1e-6)
        x_init = np.clip(x_init, lo, hi)

        def cost(x):
            g = self.geometry(x)
            c = 4e4 * (g["tn"] - w) ** 2                          # aperture (m^2 -> 1 cm = 4)
            c += 3.0 * (1.0 + float(g["npad"] @ g["n"]))           # pad faces the fingers (opposition)
            lat = g["tl"] - (g["half"] if self.thumb_on == "index" else 0.0)
            c += 1e4 * lat ** 2                                    # pad opposite the index (or the index/middle line)
            if not free_edge:
                dep = g["td"] - max(g["edge_d"], 0.0)              # edge -> pad distance along the fingers
                c += 2e4 * max(0.0, self.depth - dep) ** 2
                c += 2e3 * max(0.0, g["edge_d"] - 0.025) ** 2      # the web stays near the knuckles
            c += 0.15 * float(np.sum(((x - mid) / span) ** 2))     # mid-range (comfort)
            return c

        best = None
        deep = np.clip(np.r_[np.radians([40.0, 37.0, 83.0, 17.0, -10.0]), hi[5], 0.2], lo, hi)   # a deep-web seed
        for x_s in (x_init, mid, np.clip(_X0, lo, hi), deep):
            r = minimize(cost, x_s, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 400})
            if best is None or r.fun < best.fun:
                best = r
        g = self.geometry(best.x)
        diag = {"cost": float(best.fun), "aperture": g["tn"], "pad_along_m": g["td"], "pad_lateral_m": g["tl"],
                "edge_m": g["edge_d"], "edge_by": g["edge_by"], "depth_m": g["td"] - max(g["edge_d"], 0.0),
                "oppose_deg": math.degrees(math.acos(np.clip(-float(g["npad"] @ g["n"]), -1, 1))),
                "tip_along_m": g["tip_d"]}
        return best.x, diag

    # -- public --------------------------------------------------------------------------------------------------------
    def q(self, a=1.0):
        """Hand targets at a: -1 open, 0 preshape (thumb open_m/3 off the face), 1 contact, 2 squeezed (squeeze_m)."""
        grid = [(-1.0, self.xo), (0.0, self.x0), (1.0, self.x1), (2.0, self.x2)]
        a = float(np.clip(a, -1.0, 2.0))
        for (a0, x0), (a1, x1) in zip(grid, grid[1:]):
            if a <= a1:
                u = (a - a0) / (a1 - a0)
                return self._q(x0 + u * (x1 - x0))
        return self._q(self.x2)

    def frame(self, a=1.0):
        """(c, u, f, e) in the wrist frame at the contact posture: c = pinch centre (midway between the thumb pad skin
        and the finger face), u = unit thumb -> fingers (minus the palmar normal), f = unit finger heading (along the
        proximal phalanges, normal to u), e = a point on the free edge's line (where the object's edge sits)."""
        g = self.geometry(self.x1)
        self.ctx.kin.sync(self.q0)
        O, d, n = g["O"], g["d"], g["n"]
        foot = O + g["td"] * d + g["tl"] * g["l"]                # the thumb pad's foot on the finger face
        c = foot + 0.5 * g["tn"] * n
        u = -n
        e = O + max(g["edge_d"], 0.0) * d + 0.5 * g["tn"] * n
        return c, u, d, e

    def wrist_pose(self, c, u, f) -> Pose:
        """Wrist pose with the pinch centre at c (world), thumb -> fingers along u, the finger heading toward f."""
        cl, ul, fl, _ = self.frame()
        u = _unit(u)
        f = _unit(np.asarray(f, float) - float(np.dot(f, u)) * u)
        A = np.stack([ul, fl, np.cross(ul, fl)], 1)
        B = np.stack([u, f, np.cross(u, f)], 1)
        R = B @ A.T
        return Pose(np.asarray(c, float) - R @ cl, R)

    def thumb_ok(self, q):
        """(ok, violations): thumb joints >= 6 deg inside the body's range, MCP / IP inside the pad window."""
        out = []
        for j in THUMB_J:
            k = f"{self.side}_{j}"
            v = math.degrees(q[k])
            lo, hi = math.degrees(self.lo[k]), math.degrees(self.hi[k])
            if min(v - lo, hi - v) < END_MARGIN_DEG - 1e-6:
                out.append((j, round(v, 1), (round(lo, 1), round(hi, 1)), "near its range end"))
            if j in _W and not (_W[j][0] - 1e-6 <= v <= _W[j][1] + 1e-6):
                out.append((j, round(v, 1), _W[j], "outside the pad window"))
        return (not out), out

    def _report(self):
        rep = {}
        for tag, x, dg in (("open", self.xo, self.diago), ("pre", self.x0, self.diag0), ("contact", self.x1,
                                                                                         self.diag1),
                           ("squeeze", self.x2, self.diag2)):
            q = self._q(x)
            ok, bad = self.thumb_ok(q)
            rep[tag] = {"deg": {n: round(math.degrees(v), 1) for n, v in zip(_VARS, x)},
                        "thumb_ok": ok, "violations": bad,
                        **{k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in dg.items()}}
        return rep
