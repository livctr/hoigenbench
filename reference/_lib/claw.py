"""claw: palm-down whole-hand grasp from above (Feix 11 power sphere / "claw") for round and ellipsoid objects lying
on a support (an apple, a plush toy), with pick -> carry -> set-down. Plan-local, opt-in.

How it works (nothing read from the simulator beyond obs / constants; every pose from scene constants + IK):
  * ClawShape (solved once per object size on the policy's private kinematic copy, cached on the blackboard):
    the object = an ellipsoid with semi-axes (ru across the grip, rv along it, rz up) in a grasp frame (u = thumb ->
    fingers, v, z up). One L-BFGS-B solve chooses the hand posture (thumb 5, per-finger MCP flexion + curl, the
    finger spread) AND the object's centre / heading in the wrist frame so that: the five pads touch the surface at
    about pad height `dz` (m above the centre), facing it; the palm sits `palm_gap` over the top; no other hand
    segment enters the object; the pads' inward normals balance (thumb opposes the fingers); thumb MCP / IP inside
    the hand v3 power window (skills.hand.THUMB_WINDOWS["power"]) and every joint 6 deg inside its range.
    The closing path runs from a flat, spread open hand (palm level over the top) to that posture and past it by
    up to `over` (the squeeze); intermediate postures are re-solved to stay clear of the object (no finger sweeps
    through it), so the fingers come down round the flanks. PinchShape's interface: q(w), frame(w), w_real, where
    w = the thumb pad - mean finger pad distance along the path (the force loop's "aperture").
  * ClawPickPlace = pickplace.PinchPickPlace with a ClawShape: reach over the object with the hand opening (flat,
    spread), a vertical descent until the palm is just over the top, the digits close on a force loop (grip_load x
    weight), one blended carry (lift apex, hover over the goal), a guarded descent until the support carries the
    object, the hand opens, retreat up.
  * top_claw(ctx, name, ...) -> the grasp dict for a sphere / ellipsoid object: centre, across axis (the shortest
    horizontal axis of an ellipsoid; a heading chosen toward the hand's shoulder for a sphere), approach straight down.

Usage (inside Policy.build(info, ctx)):
    from _lib import claw
    goal = lambda c: Pose(np.array([x, y, z_rest]), np.eye(3))     # where the object frame ends up (rest attitude)
    sk = claw.ClawPickPlace("L", "apple", claw.top_claw_fn("apple", side="L"), goal)
    Step("L_apple", sk, lane="L", after=...)
The object frame convention is the catalog's (origin at the support contact, z up); the ellipsoid comes from the
object's catalog parts (one sphere / ellipsoid part) via ellipsoid_of(ctx, name).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.kin import Pose

from . import pickplace as PP

_SN = {"R": "RightHand", "L": "LeftHand"}
_FING = ("index", "middle", "ring", "little")
_PADB = ("Index4_pad", "Middle4_pad", "Ring4_pad", "Pinky4_pad")
_D = math.radians
# hand v3 power window for the thumb MCP / IP (skills.hand.THUMB_WINDOWS["power"]), 6 deg END_MARGIN inside
_THUMB_WIN = {"thumb_mcp_flex": (_D(-9.0), _D(35.0)), "thumb_ip_flex": (_D(-5.0), _D(45.0))}
# variables: thumb cmc_flex, cmc_abd, cmc_opp, mcp, ip | mcp_flex x4 | curl x4 | spread | cx, cy, cz | psi
_NH = 14
_HX0 = np.array([0.5, 0.9, 0.9, 0.2, 0.3, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.15])
_OPEN = np.array([0.15, 0.4, 0.3, 0.1, 0.1, 0.15, 0.15, 0.15, 0.15, 0.12, 0.12, 0.12, 0.12, 0.2])   # flat, spread, thumb in the palm plane


def ellipsoid_of(ctx, name: str):
    """(centre in the object frame, semi-axes (x, y, z) in the object frame) of the object's sphere / ellipsoid part."""
    parts = ctx.info["constants"]["objects"][name].get("catalog_parts") or []
    for p in parts:
        t = p.get("primitive", p.get("type"))
        if t in ("sphere", "ellipsoid"):
            s = [float(v) for v in p["size"]]
            ax = s * 3 if t == "sphere" else s
            return np.asarray(p.get("pos", [0, 0, 0]), float), np.asarray(ax[:3], float)
    raise ValueError(f"claw: {name} has no sphere / ellipsoid part")


class ClawShape:
    """See the module docstring. Cached per (side, axes, dz, palm_gap) on the blackboard: ClawShape.of(...)."""

    @classmethod
    def of(cls, ctx, side: str, axes, dz: float = 0.0, palm_gap: float = 0.004, **kw) -> "ClawShape":
        key = "claw_shape_" + repr((side, tuple(round(float(a), 4) for a in axes), round(dz, 4), round(palm_gap, 4),
                                    tuple(sorted(kw.items()))))
        if cls is not ClawShape:               # subclasses (CylClawShape) cache under their own key
            key = cls.__name__ + "_" + key
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side, axes, dz=dz, palm_gap=palm_gap, **kw)
        return ctx.blackboard[key]

    def __init__(self, ctx, side: str, axes, dz: float = 0.0, palm_gap: float = 0.004, pad_gap: float = 0.0015,
                 clear: float = 0.006, over: float = 0.5, n_path: int = 9, fingers: int = 4, h_c: float | None = None,
                 span: float = 0.06, thumb_out: float = 0.018,
                 palm_max: float = 0.03, dz_hi: float = 0.25, table_clear: float = 0.006,
                 thumb_up: float = 0.004, sweep_lo: float = 0.0, open_clear: float = 0.0, open_thumb=None,
                 open_fingers=None, c_box=None, thumb_lim=None, psi_lim=None, dz_thumb: float | None = None):
        import mujoco
        self.ctx, self.side, self.mj = ctx, side, mujoco
        self.ax = np.asarray(axes, float)                 # (ru, rv, rz)
        self.dz, self.palm_gap, self.pad_gap, self.clear, self.nf = dz, palm_gap, pad_gap, clear, fingers
        self.h_c = float(self.ax[2] if h_c is None else h_c)    # the centre's height over the support
        self.thumb_out, self.thumb_up = thumb_out, thumb_up
        # (opt-in): sweep_lo < 0 = the open hand's descent clearance is also checked down to |sweep_lo| PAST the grasp
        # knot (the cap descent: the palm lands on the object's top first), for the digit segments only (the palm and the
        # finger metacarpals are what lands); open_clear = the clearance the open digits keep on that descent (0: clear)
        self.sweep_lo, self.open_clear = sweep_lo, open_clear
        # (opt-in): open_thumb = the open thumb's 5 joints (deg: cmc_flex, cmc_abd, cmc_opp, mcp, ip) instead of the
        # radial-target solve; open_fingers = (mcp_flex, curl) deg of the open long fingers
        self.open_thumb = None if open_thumb is None else np.radians(np.asarray(open_thumb, float))
        self.open_fingers = None if open_fingers is None else np.radians(np.asarray(open_fingers, float))
        # (opt-in): c_box = ((x lo, hi), (y lo, hi), (z lo, hi)) m: bounds of the object centre in the wrist frame
        # (keeps the object's top under the palm proper, off the thumb's metacarpal)
        self.c_box = c_box
        # (opt-in): psi_lim = (lo_deg, hi_deg) bounds on the grasp frame's turn about the palm normal (keeps the hand's
        # heading on the object where a plan's reach was checked, e.g. an apple reach at psi ~ +20 deg)
        self.psi_lim = None if psi_lim is None else (_D(psi_lim[0]), _D(psi_lim[1]))
        # (opt-in; None = unchanged): dz_thumb = the THUMB pad's target height over the centre (m; the fingers keep
        # dz). A wide ellipsoid (toys' plush, 120 mm across vs a ~113 mm opposed span) has no level opposed grip, but
        # a diagonal one: thumb low on the near flank (dz_thumb < 0), fingers high on the far flank (dz > 0); the two
        # pad normals are then nearly collinear (antipodal points p and -p are |2p| < 120 mm apart off the equator).
        self.dz_thumb = dz_thumb
        self.palm_max, self.dz_hi, self.table_clear = palm_max, dz_hi * float(self.ax[2]), table_clear
        k = ctx.kin
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        sn = _SN[side]
        self.sx = -1.0 if side == "R" else 1.0            # the fingers point along -x (R) / +x (L) of the wrist frame
        m = k.m
        self.caps, self.pads, self.digit = [], [], []
        bid = lambda n: m.body(sn + n).id
        self.pad_ids = [bid("Thumb3_pad")] + [bid(b) for b in _PADB[:fingers]]
        self.tip_ids = [bid("Thumb3")] + [bid(b.replace("_pad", "")) for b in _PADB[:fingers]]
        skip = set(self.pad_ids) | set(self.tip_ids)
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            nm = self.mj.mj_id2name(m, self.mj.mjtObj.mjOBJ_BODY, b) or ""
            if not nm.startswith(sn) or (int(m.geom_contype[g]) | int(m.geom_conaffinity[g])) == 0 or "_pad" in nm:
                continue
            if int(m.geom_type[g]) == self.mj.mjtGeom.mjGEOM_CAPSULE:
                self.caps.append((g, float(m.geom_size[g][0]), float(m.geom_size[g][1]), b in skip))
                rest = nm[len(sn):]
                self.digit.append(rest.startswith("Thumb") or (rest[-1:] in "234" and rest != ""))
        # hand joint bounds: actuator range 6 deg inside, thumb MCP / IP in the power window
        lo, hi = [], []
        for n in self._hnames():
            i = list(k.actuator_names).index(f"{side}_{n}")
            a, b_ = float(k.alo[i]) + _D(6), float(k.ahi[i]) - _D(6)
            if n in _THUMB_WIN:
                a, b_ = max(a, _THUMB_WIN[n][0]), min(b_, _THUMB_WIN[n][1])
            lo.append(a)
            hi.append(b_)
        self.hlo, self.hhi = np.array(lo), np.array(hi)
        self.hlo[13], self.hhi[13] = 0.0, 0.3            # spread (index / little abduction)
        # (opt-in): thumb_lim = {joint: (lo_deg | None, hi_deg | None)} tighter thumb bounds (joint = "cmc_flex",
        # "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex"; actuator degrees) so that the hold keeps the thumb off its range
        # ends (hand v3: not two joints within 6 deg of an end; the default bounds sit exactly 6 deg inside)
        for jn, (l_, h_) in (thumb_lim or {}).items():
            j = self._hnames().index("thumb_" + jn)
            if l_ is not None:
                self.hlo[j] = max(self.hlo[j], _D(l_))
            if h_ is not None:
                self.hhi[j] = min(self.hhi[j], _D(h_))
        self._solve_grasp()
        self._solve_path(over, n_path, span)
        k.sync(self.q0)

    # ---- kinematics -------------------------------------------------------------------------------------------------
    @staticmethod
    def _hnames():
        return ("thumb_cmc_flex", "thumb_cmc_abd", "thumb_cmc_opp", "thumb_mcp_flex", "thumb_ip_flex",
                "index_mcp_flex", "middle_mcp_flex", "ring_mcp_flex", "little_mcp_flex",
                "index_curl", "middle_curl", "ring_curl", "little_curl", "index_mcp_abd")

    def qdict(self, h) -> dict:
        s = self.side
        q = {f"{s}_{n}": float(v) for n, v in zip(self._hnames()[:13], h[:13])}
        sp = float(h[13])
        q.update({f"{s}_index_mcp_abd": sp, f"{s}_middle_mcp_abd": 0.0, f"{s}_ring_mcp_abd": 0.5 * sp,
                  f"{s}_little_mcp_abd": 1.2 * sp, f"{s}_ring_cmc_flex": 0.15, f"{s}_little_cmc_flex": 0.25})
        return q

    def _fk(self, h):
        """Hand at posture h: pads, tip bones, capsule segments, palm point, in the wrist frame."""
        k = self.ctx.kin
        k.sync(self.q0)
        k.set_commanded(self.qdict(h))
        self.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        Rt, p0 = W.R.T, W.p
        P = np.array([Rt @ (k.d.xpos[i] - p0) for i in self.pad_ids])
        B = np.array([Rt @ (k.d.xpos[i] - p0) for i in self.tip_ids])
        segs = []
        for g, r, hl, tip in self.caps:
            c = Rt @ (k.d.geom_xpos[g] - p0)
            z = Rt @ k.d.geom_xmat[g].reshape(3, 3)[:, 2]
            segs.append((c, z, r, hl, tip))
        return P, B, segs

    def palm(self):
        """palm centre and its outward normal in the wrist frame (standing.py's palm point; palmar side = -z)."""
        return np.array([0.07 * self.sx, 0.0, -0.022]), np.array([0.0, 0.0, -1.0])

    def gframe(self, c, psi):
        """grasp axes (u, v, z) in the wrist frame: z = the wrist's dorsal normal, u = -x turned by psi about z."""
        u = np.array([self.sx * math.cos(psi), math.sin(psi), 0.0])
        z = np.array([0.0, 0.0, 1.0])
        return np.stack([u, np.cross(z, u), z], 1)

    def sd(self, p, c, G):
        q = G.T @ (np.asarray(p) - c)
        kk = math.sqrt(float(np.sum((q / self.ax) ** 2))) + 1e-9
        return float(np.linalg.norm(q)) * (1.0 - 1.0 / kk), q

    def n_in(self, q, G):
        g = q / self.ax ** 2
        return -(G @ g) / (np.linalg.norm(g) + 1e-12)

    def _pen(self, segs, c, G, margin, tips=True):
        e = 0.0
        for cc, z, r, hl, tip in segs:
            if tip and not tips:
                continue
            for s in (-1.0, 0.0, 1.0):
                d, _ = self.sd(cc + s * hl * z, c, G)
                e += max(0.0, margin + r - d) ** 2
        return e

    def _table(self, segs, c, G):
        """every capsule above the support plane (z = -h_c in the grasp frame) by table_clear"""
        e = 0.0
        for cc, z, r, hl, tip in segs:
            for s_ in (-1.0, 1.0):
                zz = float(G[:, 2] @ (cc + s_ * hl * z - c))
                e += max(0.0, -self.h_c + self.table_clear + r - zz) ** 2
        return e

    # ---- the grasp posture ------------------------------------------------------------------------------------------
    def _cost_grasp(self, x):
        h, c, psi = x[:_NH], x[_NH:_NH + 3], x[_NH + 3]
        G = self.gframe(c, psi)
        P, B, segs = self._fk(h)
        e = 0.0
        ns = []
        for i in range(len(P)):
            d, q = self.sd(P[i], c, G)
            e += 2e4 * (d - self.pad_gap) ** 2
            e += 1e3 * (q[2] - (self.dz if (i > 0 or self.dz_thumb is None) else self.dz_thumb)) ** 2
            e += 3e4 * (max(0.0, q[2] - self.dz_hi) ** 2 + max(0.0, -self.h_c + self.table_clear + 0.003 - q[2]) ** 2)
            n = self.n_in(q, G)
            ns.append(n)
            t = P[i] - B[i]
            e += 0.3 * (1.0 - float(t @ n) / (np.linalg.norm(t) + 1e-9))
        ns = np.array(ns)
        hf = ns[1:].mean(0) + ns[0]
        e += 2.0 * float(hf[:2] @ hf[:2]) if self.dz_thumb is None else 2.0 * float(hf @ hf)
        pp, pn = self.palm()
        d, _ = self.sd(pp, c, G)
        e += 1e4 * (max(0.0, self.palm_gap - d) ** 2 + max(0.0, d - self.palm_max) ** 2) + 30.0 * (d - self.palm_gap) ** 2
        e += 3e4 * self._pen(segs, c, G, 0.0015, tips=False)
        e += 3e4 * self._table(segs, c, G)
        e += 0.02 * float(np.sum(((h - _HX0) / (self.hhi - self.hlo)) ** 2))
        return e

    def _solve_grasp(self):
        from scipy.optimize import minimize
        pp, pn = self.palm()
        best = None
        pl = self.psi_lim or (-0.8, 0.8)
        inits = (0.0, 0.35, -0.35) if self.psi_lim is None else \
            sorted({float(np.clip(v, pl[0], pl[1])) for v in (0.0, 0.35, -0.35, 0.5 * (pl[0] + pl[1]))})
        for psi0 in inits:
            c0 = pp + pn * (self.ax[2] + self.palm_gap + 0.01) + np.array([0.01 * self.sx, 0.0, 0.0])
            x0 = np.concatenate([np.clip(_HX0, self.hlo, self.hhi), c0, [psi0]])
            xb = (-0.2, 0.0) if self.sx < 0 else (0.0, 0.2)
            bnds = list(zip(self.hlo, self.hhi)) + ([xb, (-0.08, 0.08), (-0.2, 0.0)] if self.c_box is None else
                                                    [tuple(b) for b in self.c_box]) + [pl]
            if self.c_box is not None:
                x0[_NH:_NH + 3] = [0.5 * (b[0] + b[1]) for b in self.c_box]
            r = minimize(self._cost_grasp, x0, bounds=bnds, method="L-BFGS-B", options={"maxiter": 400})
            if best is None or r.fun < best.fun:
                best = r
        x = best.x
        self.hg, self.c, self.psi, self.cost = x[:_NH].copy(), x[_NH:_NH + 3].copy(), float(x[_NH + 3]), float(best.fun)
        self.G = self.gframe(self.c, self.psi)
        self.report = self.audit(self.hg)

    def audit(self, h):
        """pads' surface gap / height over the centre, the deepest other segment, thumb joints (deg)."""
        P, B, segs = self._fk(h)
        pads = [(round(self.sd(p, self.c, self.G)[0] * 1e3, 1), round(float(self.sd(p, self.c, self.G)[1][2]) * 1e3, 1))
                for p in P]
        worst = min(self.sd(cc + s * hl * z, self.c, self.G)[0] - r for cc, z, r, hl, tip in segs for s in (-1, 0, 1)
                    if not tip)
        pp, _ = self.palm()
        return {"pads_mm": pads, "seg_min_mm": round(worst * 1e3, 1), "palm_mm": round(self.sd(pp, self.c, self.G)[0] * 1e3, 1),
                "thumb_deg": [round(math.degrees(v)) for v in h[:5]], "fingers_deg": [round(math.degrees(v)) for v in h[5:14]],
                "psi_deg": round(math.degrees(self.psi), 1), "c_mm": np.round(self.c * 1e3, 1).tolist(), "cost": round(self.cost, 4)}

    # ---- the closing path -------------------------------------------------------------------------------------------
    def _solve_path(self, over: float, n: int, span: float):
        """lam 0 = open (flat spread hand), 1 = the grasp posture, 1 + over = squeezed; the postures for 0 < lam < 1 are
        pulled to the straight interpolation but kept `clear` off the object (every segment, pads included)."""
        from scipy.optimize import minimize
        ho = np.clip(_OPEN, self.hlo, self.hhi)
        ho[13] = self.hg[13]
        lams = list(np.linspace(0.0, 1.0, n)) + [1.0 + over * f for f in (0.5, 1.0)]
        # the open thumb pad sits radially outside its grasp contact (same azimuth round the object, 18 mm out, 4 mm up):
        # closing then moves it straight in, not round the surface (a tangential sweep rolled the apple, dev runs)
        Pg = self._fk(self.hg)[0][0]
        qg = self.G.T @ (Pg - self.c)
        rad = np.array([qg[0], qg[1], 0.0]) / (np.hypot(qg[0], qg[1]) + 1e-9)
        self.thumb_open_target = self.c + self.G @ (qg + self.thumb_out * rad + np.array([0.0, 0.0, self.thumb_up]))
        # open thumb: from its grasp posture, the 5 thumb joints moved so that its pad reaches the radial target while
        # every thumb segment clears the object on the vertical descent
        sweepz = [s_ * self.G[:, 2] for s_ in (0.0, 0.02, 0.05, 0.09)]
        lo_z = [s_ * self.G[:, 2] for s_ in np.linspace(self.sweep_lo, 0.0, 4)[:-1]] if self.sweep_lo < 0 else []

        def thumb_cost(xt):
            h = ho.copy()
            h[:5] = xt
            P, B, segs = self._fk(h)
            e = 3e3 * float(np.sum((P[0] - self.thumb_open_target) ** 2)) + 0.05 * float(np.sum((xt - self.hg[:5]) ** 2))
            for up in sweepz:
                e += 3e4 * self._pen([(cc + up, z, r, hl, tip) for cc, z, r, hl, tip in segs], self.c, self.G,
                                     self.clear + 0.004, tips=True)
            dsegs = [sg for sg, dg in zip(segs, self.digit) if dg]
            for up in lo_z:                   # the thumb also clear on the cap descent past the grasp knot
                e += 3e4 * self._pen([(cc + up, z, r, hl, tip) for cc, z, r, hl, tip in dsegs], self.c, self.G,
                                     self.open_clear, tips=True)
            return e
        if self.open_fingers is not None:
            ho[5:9], ho[9:13] = self.open_fingers[0], self.open_fingers[1]
            ho[5:13] = np.clip(ho[5:13], self.hlo[5:13], self.hhi[5:13])
        if self.open_thumb is not None:
            ho[:5] = np.clip(self.open_thumb, self.hlo[:5], self.hhi[:5])
        else:
            rt = minimize(thumb_cost, self.hg[:5].copy(), bounds=list(zip(self.hlo[:5], self.hhi[:5])), method="L-BFGS-B",
                          options={"maxiter": 200})
            ho[:5] = rt.x
        hs = []
        for lam in lams:
            # staged closure: the fingers flex at the MCP before they curl; the thumb, already beside the object,
            # moves straight in over the second half
            sm = lambda a, b: float(np.clip((lam - a) / (b - a), 0.0, 10.0))
            ft = sm(0.4, 1.0) if lam <= 1.0 else lam
            f = np.array([ft] * 5 + [sm(0.0, 0.8) if lam <= 1.0 else lam] * 4 + [sm(0.2, 1.0)] * 4 + [1.0])
            f = np.minimum(f, max(lam, 1.0))
            lin = np.clip(ho + f * (self.hg - ho), self.hlo, self.hhi)
            if lam < 1.0:
                cl = self.clear * (1.0 - lam) + 0.001 * lam
                sweep = (0.0, 0.02, 0.05, 0.09) if lam == 0.0 else (0.0,)

                def cost(h, lin=lin, cl=cl, sweep=sweep):
                    P, B, segs = self._fk(h)
                    e = float(np.sum(((h - lin) / (self.hhi - self.hlo)) ** 2))
                    for s_ in sweep:          # the open hand must come straight down onto the object (lam 0)
                        up = s_ * self.G[:, 2]
                        e += 3e4 * self._pen([(cc + up, z, r, hl, tip) for cc, z, r, hl, tip in segs], self.c, self.G,
                                             cl + (0.004 if lam == 0.0 else 0.0), tips=True)
                    if lam == 0.0:            # digits clear on the cap descent past the grasp knot
                        dsegs = [sg for sg, dg in zip(segs, self.digit) if dg]
                        for up in lo_z:
                            e += 3e4 * self._pen([(cc + up, z, r, hl, tip) for cc, z, r, hl, tip in dsegs], self.c,
                                                 self.G, self.open_clear, tips=True)
                    return e
                r = minimize(cost, lin, bounds=list(zip(self.hlo, self.hhi)), method="L-BFGS-B", options={"maxiter": 150})
                lin = r.x
            hs.append(lin)
        self.lams, self.hs = np.array(lams), np.array(hs)
        self.w_path = np.array([self._w(h) for h in hs])
        # the force loop's "aperture" is a virtual closure coordinate, linear in lam and scaled to the real pad
        # distance at the open (lam 0) and grasp (lam 1) postures (the real distance is not monotone along a staged
        # path: the thumb swings out first); past lam 1 it falls at the same rate per lam
        w0, w1 = float(self.w_path[0]), float(self.w_path[n - 1])
        w0 = w1 + span            # virtual: the force loop's v_close 0.08 m/s then closes the claw in ~0.75 s
        self.w_real = np.where(self.lams <= 1.0, w0 - self.lams * (w0 - w1), w1 - (self.lams - 1.0) * (w0 - w1))
        self.w_open, self.w_grasp = w0, w1
        self.clear_path = [round(self._minclear(h) * 1e3, 1) for h in hs]

    def _w(self, h):
        P, _, _ = self._fk(h)
        return float(np.linalg.norm(P[1:].mean(0) - P[0]))

    def _minclear(self, h):
        P, B, segs = self._fk(h)
        return min(self.sd(cc + s * hl * z, self.c, self.G)[0] - r for cc, z, r, hl, tip in segs for s in (-1, 0, 1))

    def lam(self, w: float) -> float:
        w = float(np.clip(w, self.w_real[-1], self.w_real[0]))
        wr, lr = self.w_real[::-1], self.lams[::-1]
        return float(np.interp(w, wr + 1e-7 * np.arange(len(wr)), lr))

    def h(self, w: float) -> np.ndarray:
        lam = self.lam(w)
        return np.array([np.interp(lam, self.lams, self.hs[:, j]) for j in range(_NH)])

    def q(self, w: float, fingers: int = 4) -> dict:
        return self.qdict(self.h(w))

    def frame(self, w: float = None):
        """(object centre, u thumb -> fingers, approach = palm normal) in the wrist frame (PinchShape.frame's role)."""
        u = self.G[:, 0]
        a = -self.G[:, 2]
        return self.c.copy(), u, a


class CylClawShape(ClawShape):
    """(opt-in): ClawShape for an UPRIGHT CYLINDER taken from above (a can out of a bag: the palm over the lid,
    the thumb and the fingers spread round the upper side wall). axes = (r, r, half height); the centre = the
    cylinder's centre; dz = the pads' height over it (> 0: the upper wall). Pads are pulled onto the SIDE wall (the
    lid's rim counts as outside for the pads: a pad on the lid has the axial normal and no grip). Use through
    ClawPickPlace subclasses with shape_cls = CylClawShape and a grasp dict carrying "axes" / "dz".
    tilt (deg, default 0) = the hand pitched about the grasp's v axis, the WRIST raised (the palm slopes down toward
    the fingers, as a hand reaching into a bag): a level palm 6 mm over a lid that stands under a container's rim
    puts the wrist 15 mm over that rim and asks ~45 deg of wrist extension to keep the forearm off the wall."""

    def __init__(self, *a, tilt: float = 0.0, az=None, az_w: float = 3.0, bal_w: float = 4.0, sim_w: float = 0.3,
                 share_pref=(1.0, 1.0, 1.0, 1.0), **kw):
        self.tilt = _D(tilt)
        # (opt-in; az None = the plain cylinder cost, unchanged): az = the four fingers' target azimuths round the axis (deg,
        # index..little, measured from the point OPPOSITE the thumb pad, + = toward the index side), e.g. (60, 20, -20,
        # -60): the thumb opposes the middle / ring and the index / little brace +-60 deg, so that the pad normals can
        # carry a grip with zero net force and zero moment about the horizontal axes (pads at one height; the normals
        # of a cylinder pass through its axis). The base cost only balanced the MEAN finger normal against the thumb:
        # index at 91 deg had no opponent and the can turned 26 deg / tilted 14 deg as it left the support (dev run).
        # bal_w = weight of the zero-net-force / zero-moment residual for the force shares that balance the target
        # layout; sim_w = neighbouring fingers keep similar MCP flexion / curl (a hand, not four independent hooks).
        # After the solve: self.shares = (thumb, index..little) force fractions (sum 1) with zero net horizontal force
        # and least moment for the SOLVED pads (ClawPickPlace cap {"balance": True, "shares": True} squeezes to them).
        self.az = None if az is None else tuple(_D(float(v)) for v in az)
        self.az_w, self.bal_w, self.sim_w = az_w, bal_w, sim_w
        # share_pref = the fingers' relative loads the shares are pulled to (index..little), e.g. (0.5, 1.5, 1.5, 0.5):
        # thumb / middle / ring carry the grip as a tripod, the index and the little finger brace
        self.share_pref = np.asarray(share_pref, float)
        super().__init__(*a, **kw)

    def _cost_grasp(self, x):
        if self.az is None:
            return super()._cost_grasp(x)
        h, c, psi = x[:_NH], x[_NH:_NH + 3], x[_NH + 3]
        G = self.gframe(c, psi)
        P, B, segs = self._fk(h)
        e = 0.0
        qs = []
        for i in range(len(P)):
            d, q = self.sd(P[i], c, G)
            qs.append(q)
            e += 2e4 * (d - self.pad_gap) ** 2
            e += 3e3 * (q[2] - (self.dz if (i > 0 or self.dz_thumb is None) else self.dz_thumb)) ** 2
            e += 3e4 * (max(0.0, q[2] - self.dz_hi) ** 2 + max(0.0, -self.h_c + self.table_clear + 0.003 - q[2]) ** 2)
            t = P[i] - B[i]
            e += 0.3 * (1.0 - float(t @ self.n_in(q, G)) / (np.linalg.norm(t) + 1e-9))
        qs = np.array(qs)
        rr = np.hypot(qs[:, 0], qs[:, 1]) + 1e-9
        rad = qs[:, :2] / rr[:, None]                       # outward radial unit vectors (grasp frame)
        ref = math.atan2(-rad[0, 1], -rad[0, 0])            # the point opposite the thumb
        sgn = -self.sx                                      # R: + = counter-clockwise seen from above (index side)
        wsh = 1.0 / sum(math.cos(a) for a in self.az)       # each finger's force per unit thumb force (target layout)
        for i, a in enumerate(self.az[:len(P) - 1]):
            da = math.atan2(rad[i + 1, 1], rad[i + 1, 0]) - ref - sgn * a
            da = (da + math.pi) % (2.0 * math.pi) - math.pi
            e += self.az_w * da * da
        net = -rad[0] - wsh * rad[1:].sum(0)                # inward normals: thumb 1, fingers wsh each
        mom = -rad[0] * qs[0, 2] - wsh * (rad[1:] * qs[1:, 2:3]).sum(0)
        e += self.bal_w * (float(net @ net) + float(mom @ mom) / float(self.ax[0]) ** 2)
        m_, c_ = h[5:9], h[9:13]
        e += self.sim_w * float(np.sum(np.diff(m_) ** 2) + np.sum(np.diff(c_) ** 2))
        pp, pn = self.palm()
        d, _ = self.sd(pp, c, G)
        e += 1e4 * (max(0.0, self.palm_gap - d) ** 2 + max(0.0, d - self.palm_max) ** 2) + 30.0 * (d - self.palm_gap) ** 2
        e += 3e4 * self._pen(segs, c, G, 0.0015, tips=False)
        e += 3e4 * self._table(segs, c, G)
        e += 0.02 * float(np.sum(((h - _HX0) / (self.hhi - self.hlo)) ** 2))
        return e

    def _solve_grasp(self):
        super()._solve_grasp()
        self.shares = self._shares()
        self.report["shares"] = [round(float(v), 3) for v in self.shares]
        self.report["az_deg"] = [round(math.degrees(v)) for v in self._az]

    def _solve_path(self, over: float, n: int, span: float):
        super()._solve_path(over, n, span)
        if self.az is None:
            return
        # the squeezed postures (lam > 1) press every pad RADIALLY into the wall (same azimuth and height, half
        # the virtual aperture's fall each). The base path extrapolates the open -> grasp joint motion, which moved the
        # thumb / ring / little pads 0.5-1 mm OUTWARD per 0.25 lam on the can (plan-time probe): those digits never loaded
        # (ring 0.4 N, dev run) and the grip could not be balanced by any force share.
        from scipy.optimize import minimize
        Pg = self._fk(self.hg)[0]
        qg = np.array([self.G.T @ (p_ - self.c) for p_ in Pg])
        rad = qg[:, :2] / (np.hypot(qg[:, 0], qg[:, 1])[:, None] + 1e-9)
        h_prev = self.hg.copy()
        for j in np.flatnonzero(self.lams > 1.0 + 1e-9):
            dep = 0.5 * (float(self.lams[j]) - 1.0) * span
            tg = qg.copy()
            tg[:, :2] -= dep * rad
            T = np.array([self.c + self.G @ t_ for t_ in tg])

            def cost(h, tg=tg, h_prev=h_prev):
                # radial depth and height are the target; the azimuth may slide (weight 0.15): a brace finger at
                # +-60 deg flexes in a plane that is not radial
                P = self._fk(h)[0]
                e = 0.0
                for i in range(len(P)):
                    q = self.G.T @ (P[i] - self.c)
                    e += 1e4 * ((float(rad[i] @ q[:2]) - float(rad[i] @ tg[i, :2])) ** 2 + (q[2] - tg[i, 2]) ** 2)
                    e += 1.5e3 * float(rad[i, 0] * q[1] - rad[i, 1] * q[0]) ** 2
                return e + 0.05 * float(np.sum(((h - h_prev) / (self.hhi - self.hlo)) ** 2))
            b = list(zip(self.hlo, self.hhi))
            r = minimize(cost, h_prev, bounds=b, method="L-BFGS-B", options={"maxiter": 200})
            self.hs[j] = r.x
            h_prev = r.x
        self.clear_path = [round(self._minclear(h) * 1e3, 1) for h in self.hs]

    def _shares(self):
        """force fractions (thumb, index..little; sum 1, each >= 0.06) with the least net horizontal force and moment
        about the horizontal axes for the solved pads (radial normals), pulled lightly to equal finger loads"""
        from scipy.optimize import minimize
        P = self._fk(self.hg)[0]
        qs = np.array([self.G.T @ (p - self.c) for p in P])
        rad = qs[:, :2] / (np.hypot(qs[:, 0], qs[:, 1])[:, None] + 1e-9)
        self._az = [math.atan2(r[1], r[0]) for r in rad]
        r0 = float(self.ax[0])

        def cost(f):
            net = (f[:, None] * rad).sum(0)
            mom = (f[:, None] * rad * qs[:, 2:3]).sum(0) / r0
            g = f[1:] / self.share_pref[:len(f) - 1]
            return float(net @ net) + float(mom @ mom) + 0.02 * float(np.sum((g - g.mean()) ** 2))
        n = len(P)
        f0 = np.array([0.4] + [0.6 / (n - 1)] * (n - 1))
        r = minimize(cost, f0, bounds=[(0.06, 0.6)] * n, constraints=[{"type": "eq", "fun": lambda f: f.sum() - 1.0}],
                     method="SLSQP")
        self.share_res = float(np.linalg.norm((r.x[:, None] * rad).sum(0)))
        return r.x

    def gframe(self, c, psi):
        G = super().gframe(c, psi)
        if not self.tilt:
            return G
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        u, v, z = G[:, 0], G[:, 1], G[:, 2]
        return np.stack([ct * u + st * z, v, ct * z - st * u], 1)

    def sd(self, p, c, G):
        q = G.T @ (np.asarray(p) - c)
        dr, dzz = math.hypot(q[0], q[1]) - float(self.ax[0]), abs(q[2]) - float(self.ax[2])
        d = min(max(dr, dzz), 0.0) + math.hypot(max(dr, 0.0), max(dzz, 0.0))
        return float(d), q

    def n_in(self, q, G):
        dr, dzz = math.hypot(q[0], q[1]) - float(self.ax[0]), abs(q[2]) - float(self.ax[2])
        if dzz > dr and dzz > -0.004:              # over the lid: axial
            g = np.array([0.0, 0.0, math.copysign(1.0, q[2])])
        else:
            g = np.array([q[0], q[1], 0.0]) / (math.hypot(q[0], q[1]) + 1e-12)
        return -(G @ g)


def top_claw(ctx, name: str, side: str, *, dz: float = 0.0, headings=(0.0, 25.0, -25.0, 50.0), tilts=(0.0,),
             rolls=(0.0,)):
    """Grasp candidates (PinchPickPlace's dict, ClawShape's w) for a sphere / ellipsoid object from above: c = its
    centre (world), u = the across axis (an ellipsoid's shorter horizontal axis, either sign; a sphere: from the
    hand's shoulder toward the object, turned by `headings` deg), a = straight down, pitched by `tilts` deg about
    v = z x u (+: the finger side up, the palm turned toward the thumb side) and rolled by `rolls` deg about u."""
    from hoigenbench.skills.motion import _exp
    o = ctx.scene.obj(name)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    cen, ax = ellipsoid_of(ctx, name)
    c = p + R @ cen
    out = []
    if abs(ax[0] - ax[1]) < 1e-4:
        sh = np.asarray(ctx.kin.shoulder(side), float)
        d = c[:2] - sh[:2]
        base = math.atan2(d[1], d[0])
        dirs = [base + math.radians(hd) * (1 if side == "R" else -1) for hd in headings]
        axes = (float(ax[0]), float(ax[1]), float(ax[2]))
    else:
        i = 0 if ax[0] <= ax[1] else 1               # the shorter horizontal axis is the grip's
        ui = R[:, i]
        b = math.atan2(ui[1], ui[0])
        dirs = [b + math.radians(hd) for hd in headings if abs(hd) < 1e-6 or abs(abs(hd) - 180) < 1e-6] or [b, b + math.pi]
        axes = (float(ax[i]), float(ax[1 - i]), float(ax[2]))
    for th in dirs:
        u0 = np.array([math.cos(th), math.sin(th), 0.0])
        v = np.cross([0.0, 0.0, 1.0], u0)
        for t in tilts:
            for r in rolls:
                Rt = _exp(math.radians(r) * u0) @ _exp(-math.radians(t) * v) if (t or r) else np.eye(3)
                u, a = Rt @ u0, Rt @ np.array([0.0, 0.0, -1.0])
                out.append({"c": c, "u": u, "a": a, "axes": axes, "dz": dz, "fingers": 4, "head": round(math.degrees(th)),
                            "tilt": t, "roll": r})
    return out


class ClawPickPlace(PP.PinchPickPlace):
    """PinchPickPlace with a ClawShape (see the module docstring). Extra args: palm_gap, dz (pad height over the
    centre), shape_kw (ClawShape keywords). Events as PinchPickPlace (skill "pinch_pp") plus "claw" (the shape)."""

    shape_cls = ClawShape                  # a subclass may set CylClawShape

    def __init__(self, side, obj, grasp, goal, *, palm_gap: float = 0.004, shape_kw: dict | None = None,
                 cap: dict | None = None, **kw):
        kw.setdefault("flip", False)
        kw.setdefault("pre", 0.08)
        kw.setdefault("grip_load", 4.0)
        kw.setdefault("squeeze_max", 0.03)
        super().__init__(side, obj, grasp, goal, **kw)
        self.palm_gap, self.shape_kw = palm_gap, dict(shape_kw or {})
        self._claw = None
        # (opt-in) cap = {"depth": m past the grasp knot, "v": m/s, "f": N, "hold_s": s}: after the reach the open
        # hand keeps descending along the approach (guarded, at v) until the PALM (palm / metacarpal / pad links) carries
        # f on the object, then the digits close with the object pinned between the palm and the support (a free sphere
        # rolls away from any single digit's touch, dev runs: under a pressing palm it cannot roll). The grip loop then
        # counts the DIGIT forces only (the palm's press is not grip).
        self.cap = None if cap is None else {"depth": 0.03, "v": 0.03, "f": 1.0, "hold_s": 0.1, **cap}
        self._capmap, self._cap_state = {}, None

    @property
    def shape(self):
        return self._claw

    @shape.setter
    def shape(self, v):                    # PinchPickPlace.start assigns its PinchShape: keep the claw
        pass

    def _ik(self, ctx, pose, hand_q, restart):
        """trunk=True: kin.solve's trunk_mode "auto" returns only the joints it moved (the trunk only where the arm alone
        cannot reach); the others were held at the private model's CURRENT values, which after the previous knot's solve
        are that knot's, not the commanded ones (filling them with commanded values put the grasp knot 20 cm off in a dev
        run). Every knot therefore gets the arm + trunk joints the solver held, at the values it held them."""
        kin = ctx.kin
        names = [n for n in kin.actuator_names if (n.startswith(self.side + "_") and not PP._is_hand(n))
                 or n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
        held = kin.get(names)
        ko = (self.cap or {}).get("ko")
        if ko is not None and pose is getattr(self, "_cap_pose", None):
            # (opt-in) cap["ko"] = default_keep_outs keywords merged into keep_out_kw for the CAP knot only (and its
            # servo re-solves), e.g. {"objects": False}: the cap knot lies ~20 mm past the grasp only to give the guarded
            # creep its direction; a neighbour's 10 mm keep-out there (pack_lunch_bag: the palm heel over the 103 mm juice
            # box in front of the apple) bent its IK 17-38 mm sideways and the creep drifted the hand 18 mm off
            kw0 = self.keep_out_kw
            self.keep_out_kw = {**kw0, **ko}
            try:
                sol, q = super()._ik(ctx, pose, hand_q, restart)
            finally:
                self.keep_out_kw = kw0
            return sol, {**held, **q}
        sol, q = super()._ik(ctx, pose, hand_q, restart)
        return sol, {**held, **q}

    # ---- the palm cap ------------------------------------------------------------------------------------------------
    def _chain(self, ctx, poses, hand_qs):
        if self.cap is None or len(poses) != 6:
            return super()._chain(ctx, poses, hand_qs)
        sl = float(self.cap.get("slant", 0.0))
        self._slant_dir = None
        if sl:
            # (opt-in) cap["slant"] = deg: the approach line (pre pose -> reach end -> creep) leans by this angle
            # from the grasp's approach toward the FINGER side (the hand comes down from the thumb's side and moves
            # across as it descends, attitude unchanged). With ClawShape(dz_thumb < 0) the thumb pad ends under the
            # object's equator: on a straight descent the open thumb landed on the near flank 3 cm early (toys plush
            # p1: Thumb3 3 N at +17 mm, fingers in the air). Use with cap["vertical"] False.
            uw = np.asarray(poses[1].R, float) @ self._claw.G[:, 0]
            a0 = np.asarray(poses[1].p, float) - np.asarray(poses[0].p, float)
            L0 = float(np.linalg.norm(a0))
            a0 /= L0 + 1e-12
            uw = uw - (uw @ a0) * a0
            at = a0 + math.tan(math.radians(sl)) * uw / (np.linalg.norm(uw) + 1e-12)
            at /= np.linalg.norm(at)
            poses = [Pose(np.asarray(poses[1].p, float) - L0 * at, poses[0].R)] + list(poses[1:])
            self._slant_dir = at
        a = np.asarray(poses[1].p, float) - np.asarray(poses[0].p, float)
        a /= np.linalg.norm(a) + 1e-12
        if self.cap.get("vertical", True):     # press straight down (a tilted push would roll the object)
            a = np.array([0.0, 0.0, -1.0])
        Wc = Pose(np.asarray(poses[1].p, float) + self.cap["depth"] * a, poses[1].R)
        self._cap_pose = Wc
        rise = float(self.cap.get("rise", 0.0))
        if rise > 0.0:                         # (opt-in): the reach stops `rise` short; the creep (servoed) does the rest
            ag = np.asarray(poses[1].p, float) - np.asarray(poses[0].p, float)
            ag /= np.linalg.norm(ag) + 1e-12
            poses = [poses[0], Pose(np.asarray(poses[1].p, float) - rise * ag, poses[1].R)] + list(poses[2:])
        out, bad, err = super()._chain(ctx, poses[:2] + [Wc] + poses[2:], hand_qs[:2] + [hand_qs[0]] + hand_qs[2:])
        # the cap knot only gives the creep's direction (the palm lands ~10-15 mm down): not counted in the candidate's
        # IK quality
        e = list(self._errs)
        cap_err = e.pop(2)
        self._errs = e + [("cap",) + tuple(cap_err)]
        bad = sum(1 - ok for ok, _ in e)
        err = max(v for _, v in e) * 1e-3
        res = out[:2] + out[3:]
        self._capmap[id(res)] = (out[2], res, Wc)
        return res, bad, err

    def _digit(self, link: str) -> bool:
        r = link[len(_SN[self.side]):]
        return any(r.startswith(f) and len(r) > len(f) and r[len(f)] in "234"
                   for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"))

    def _F(self, ctx) -> float:
        if self.cap is None:
            return super()._F(ctx)
        return float(sum(v for k, v in PP.hand_forces(ctx, self.side, self.obj).items() if self._digit(k)))

    def _Fpalm(self, ctx) -> float:
        return float(sum(v for k, v in PP.hand_forces(ctx, self.side, self.obj).items() if not self._digit(k)))

    def _Fsplit(self, ctx):
        hf = PP.hand_forces(ctx, self.side, self.obj)
        th = sum(v for k, v in hf.items() if self._digit(k) and "Thumb" in k)
        fi = sum(v for k, v in hf.items() if self._digit(k) and "Thumb" not in k)
        return float(th), float(fi)

    def _close_cap(self, ctx):
        """cap mode's close: close at v_close until the thumb AND a finger carry >= 0.3 N, then the grip force loop; done
        when thumb, fingers >= 0.5 N and the digit sum >= 0.8 x the grip target, held for 0.15 s (a single digit's impact
        spike ended PinchPickPlace's close with the fingers still in the air, dev run), or after 2.5 s."""
        t = ctx.t
        self.t_expected_end = max(self.t_expected_end or 0.0, t + 0.2 + self.Tc + 2.0)
        self._arm(ctx, self._spl_reach(self.Tr))
        th, fi = self._Fsplit(ctx)
        if self.cap.get("closed_distal"):
            # (opt-in): "closed" counts the distal pads only (a proximal phalanx on the object's top passed the test
            # with the far-flank pads at 0.4-0.6 N: the plush dropped 0.6 s into the carry, dev run)
            fdd = self._Fdig(ctx, distal=True)
            th, fi = float(fdd[0]), float(fdd[1:].sum())
        F = th + fi
        tgt = self.grip_load * self.mass * 9.81
        if not hasattr(self, "ap"):
            self.ap = self.w + self.open_margin
            self.ap_t = self.ap_f = self.ap
            self._ok_t = None
        if self.cap.get("per_digit") and not getattr(self, "_touched", False):
            # (opt-in): every digit closes until IT carries >= 0.3 N (or reaches the squeezed end), then the grip loop
            # moves all five together (a whole-hand claw on an irregular object: the first finger's touch stopped the
            # other three in the air, dev run)
            lo = self.w - self.squeeze_max
            if not hasattr(self, "ap_d"):
                self.ap_d = np.full(5, self.ap)
            fd = self._Fdig(ctx)
            if self.cap.get("distal"):
                # a digit stops on its DISTAL segment's touch (thumb 3, fingers 4) or on any segment's firm touch: a
                # proximal phalanx brushing the object's flank stopped the thumb's pad above the equator (dev run)
                fdist = self._Fdig(ctx, distal=True)
                stop = [fdist[i] >= 0.3 or fd[i] >= self.cap.get("stop_any", 1.2) for i in range(5)]
            else:
                stop = [fd[i] >= 0.3 for i in range(5)]
            for i in range(5):
                if not stop[i]:
                    self.ap_d[i] = max(self.ap_d[i] - self.v_close * ctx.dt, lo)
            self.ap_t, self.ap_f = float(self.ap_d[0]), float(self.ap_d[1:].mean())
            self.ap = 0.5 * (self.ap_t + self.ap_f)
            PP.write(ctx, self._q2())
            if all(stop[i] or self.ap_d[i] <= lo + 1e-6 for i in range(5)) or t - self.t0 > 1.6:
                self._touched = True
        elif not (th >= 0.3 and fi >= 0.3) and not getattr(self, "_touched", False):
            # each digit group closes until IT touches (the thumb waits on the object while the fingers come round)
            lo = self.w - self.squeeze_max
            if th < 0.3:
                self.ap_t = max(self.ap_t - self.v_close * ctx.dt, lo)
            if fi < 0.3:
                self.ap_f = max(self.ap_f - self.v_close * ctx.dt, lo)
            self.ap = 0.5 * (self.ap_t + self.ap_f)
            PP.write(ctx, self._q2())
        else:
            self._touched = True
            self._grip(ctx)
        ok = th >= 0.5 and fi >= 0.5 and F >= 0.8 * tgt
        self._ok_t = (self._ok_t or t) if ok else None
        if (self._ok_t is not None and t - self._ok_t >= 0.15) or t - self.t0 > 2.5:
            ctx.mark(skill=self.name, event="closed", F=round(F, 1), thumb_N=round(th, 2), fingers_N=round(fi, 2),
                     palm_N=round(self._Fpalm(ctx), 2), squeeze_mm=round(self.sq * 1e3, 1))
            qs = self.qs
            self.phase, self.t0 = "carry", t
            self._spl_carry = self._spline([qs[1], qs[2], qs[3]], [(0.0, 0.62 * self.Tc), (0.38 * self.Tc, 0.62 * self.Tc)])
            self.q_hov, self.q_down = qs[3], qs[4]
        return PP.Status.RUNNING

    def _q2(self) -> dict:
        """the hand posture with the thumb at aperture ap_t and the fingers at ap_f (cap mode); per_digit: each digit at
        its own aperture ap_d (the spread from the fingers' mean)"""
        qt, qf = self.shape.q(self.ap_t, self.nf), self.shape.q(self.ap_f, self.nf)
        if hasattr(self, "ap_d"):
            out = {k: (qt[k] if "thumb" in k else qf[k]) for k in qf}
            for i, dn in enumerate(("index", "middle", "ring", "little")):
                qi = self.shape.q(float(self.ap_d[i + 1]), self.nf)
                for k in qi:
                    if f"_{dn}_" in k and "abd" not in k:
                        out[k] = qi[k]
            return out
        return {k: (qt[k] if "thumb" in k else qf[k]) for k in qf}

    def _Fdig(self, ctx, distal: bool = False) -> np.ndarray:
        """(thumb, index, middle, ring, little) contact force on the object (N), digit links only (distal: the thumb's
        3rd and the fingers' 4th segment only)"""
        hf = PP.hand_forces(ctx, self.side, self.obj)
        out = np.zeros(5)
        for k, v in hf.items():
            if self._digit(k):
                r = k[len(_SN[self.side]):]
                i = [r.startswith(f) for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")].index(True)
                if distal and not r[len(("Thumb", "Index", "Middle", "Ring", "Pinky")[i]):].startswith("3" if i == 0 else "4"):
                    continue
                out[i] += v
        return out

    def _grip(self, ctx) -> None:
        if self.cap is None or not hasattr(self, "ap_t"):
            return super()._grip(ctx)
        F, tgt = self._F(ctx), self.grip_load * self.mass * 9.81
        d = float(np.clip(self.k_grip * (tgt - F), -self.squeeze_rate, self.squeeze_rate)) * ctx.dt
        lo, hi = max(self.w - self.squeeze_max, 0.004), self.w + self.open_margin
        if hasattr(self, "ap_d") and self.cap.get("balance"):
            # (opt-in): balanced squeeze: the thumb closes toward half the target and each finger toward its share
            # of the other half (one common loop let the thumb take 90 % of the grip and push the toy off the fingers,
            # dev run)
            # (opt-in) balance = "distal": only the distal segments' forces count (a proximal phalanx lying on the
            # object's top filled its finger's share and that finger's pad never pressed, toys plush dev run)
            fd = self._Fdig(ctx, distal=self.cap.get("balance") == "distal")
            share = np.array([0.5] + [0.5 / 4.0] * 4) * tgt
            if self.cap.get("shares") and getattr(self.shape, "shares", None) is not None:
                share = np.asarray(self.shape.shares, float) * tgt     # (opt-in): the shape's zero-net-force shares
            dd_ = np.clip(self.k_grip * (share - fd) * np.array([1.0, 4.0, 4.0, 4.0, 4.0]), -self.squeeze_rate,
                          self.squeeze_rate) * ctx.dt
            self.ap_d = np.clip(self.ap_d - dd_, lo, hi)
            self.ap_t, self.ap_f = float(self.ap_d[0]), float(self.ap_d[1:].mean())
        elif hasattr(self, "ap_d"):
            self.ap_d = np.clip(self.ap_d - d, lo, hi)
            self.ap_t, self.ap_f = float(self.ap_d[0]), float(self.ap_d[1:].mean())
        else:
            self.ap_t = float(np.clip(self.ap_t - d, lo, hi))
            self.ap_f = float(np.clip(self.ap_f - d, lo, hi))
        self.ap = 0.5 * (self.ap_t + self.ap_f)
        self.sq = self.w - self.ap
        PP.write(ctx, self._q2())
        ctx.cmd.stiff(f"{self.side}_hand", 1.0)

    def step(self, ctx):
        if self.cap is not None and self.phase == "close" and (self._cap_state or {}).get("done"):
            return self._close_cap(ctx)
        if self.cap is None or self.phase != "close" or (self._cap_state or {}).get("done"):
            return super().step(ctx)
        # the guarded cap descent (between the reach and the close): grasp knot -> cap knot at up to cap["v"]
        t, cs = ctx.t, self._cap_state
        if cs is None:
            qc, _, self._Wcap = self._capmap.get(id(self.qs), (None, None, None))
            y0 = np.array([self.qs[1][n] for n in self.names])
            y1 = y0 if qc is None else np.array([qc[n] for n in self.names])
            cs = self._cap_state = {"t0": t, "u": 0.0, "y0": y0, "y1": y1, "t_hit": None, "t_srv": -1.0,
                                    "shift": np.zeros(3), "L": self.cap["depth"] + float(self.cap.get("rise", 0.0)),
                                    "n_srv": 0}
        from hoigenbench.skills import motion as _M
        # the executor starts the next step (Home) at t_expected_end - overlap: push it past the close + carry + place
        self.t_expected_end = max(self.t_expected_end or 0.0, t + 2.7 + self.Tc + 2.0)
        Fp, Fd = self._Fpalm(ctx), self._F(ctx)
        if cs["t_hit"] is None and self.cap.get("servo", False) and t - cs["t_srv"] >= self.cap.get("servo_dt", 0.15) \
                and cs["u"] < 0.9:
            # seen-object servo: the object's centre in the MEASURED wrist frame (obs pose + FK of the measured joints)
            # against the shape's design centre; the across-palm error (wrist x / y) shifts the rest of the creep
            kin = ctx.kin
            kin.sync(ctx.obs["mj_qpos"])
            W = kin.wrist(self.side)
            o = ctx.scene.obj(self.obj)
            cen, _ = ellipsoid_of(ctx, self.obj)
            cw = np.asarray(o.pos, float) + np.asarray(o.R, float) @ cen
            e = W.R.T @ (cw - W.p) - self._claw.c
            if self.cap.get("servo_off") is not None:
                # (opt-in): the servo's goal = the design centre + this wrist-frame offset (m): the relative pose
                # of a proven grasp when the converged servo's differs from it (two toys dev runs: 15 mm across)
                e = e - np.asarray(self.cap["servo_off"], float)
            ew = W.R @ e
            if getattr(self, "_slant_dir", None) is not None:
                # (slant): the hand is still (remaining - depth) short of the design pose along the leaning line
                ew = ew - ((1.0 - cs["u"]) * cs["L"] - self.cap["depth"]) * self._slant_dir
                e = W.R.T @ ew
            if not self.cap.get("servo_z", False):
                e[2] = 0.0
                ew = W.R @ e
                ew[2] = 0.0
            # (opt-in) servo_z: the height error is corrected too (a shape whose palm stays above the object never
            # lands on it, and the arm stopped 15 mm high: pads above the equator, the apple slid out on the lift, dev runs)
            if float(np.linalg.norm(ew)) > 0.002:
                # gain < 1 and a capped total: the arm lags the command by ~0.3 s, so a full-gain integrator wound up
                # (dev run: 65 mm)
                sh_ = cs["shift"] + self.cap.get("servo_gain", 0.4) * ew
                mx = self.cap.get("servo_max", 0.02)
                n_ = float(np.linalg.norm(sh_))
                cs["shift"] = sh_ if n_ <= mx else sh_ * (mx / n_)
                Wc = self._Wcap
                self._cap_pose = Pose(np.asarray(Wc.p, float) + cs["shift"], Wc.R)
                (qn,), _, _ = PP.PinchPickPlace._chain(self, ctx, [self._cap_pose], [self.q_open])
                ycur = cs["y0"] + cs["u"] * (cs["y1"] - cs["y0"])
                cs["L"] = (1.0 - cs["u"]) * cs["L"]
                cs["y0"], cs["y1"], cs["u"] = ycur, np.array([qn[n] for n in self.names]), 0.0
                cs["n_srv"] += 1
            cs["t_srv"] = t
        if cs["t_hit"] is None:
            ramp = _M.minjerk(min(1.0, (t - cs["t0"]) / 0.25))
            cs["u"] = min(1.0, cs["u"] + ramp * self.cap["v"] * ctx.dt / max(cs["L"], 1e-4))
            Fo = float(sum(v for k, v in PP.hand_forces(ctx, self.side, None).items())) - Fp - Fd   # the table etc.
            if Fp >= self.cap["f"] or Fd >= self.cap["f"] or Fo >= self.cap["f"] or cs["u"] >= 1.0:
                cs["t_hit"] = t
                ctx.mark(skill="claw", event="cap", palm_N=round(Fp, 2), digit_N=round(Fd, 2), other_N=round(Fo, 2),
                         shift_mm=np.round(cs["shift"] * 1e3, 1).tolist(), n_srv=cs["n_srv"],
                         depth_mm=round(cs["u"] * cs["L"] * 1e3, 1), dt=round(t - cs["t0"], 2))
        y = cs["y0"] + cs["u"] * (cs["y1"] - cs["y0"])
        self._arm(ctx, y)
        PP.write(ctx, self.q_open)
        if cs["t_hit"] is not None and t - cs["t_hit"] >= self.cap["hold_s"]:
            cs["done"] = True
            yc = y.copy()
            f = lambda tau, yc=yc: yc
            f.T = self.Tr
            self._spl_reach = f                       # the close phase holds the capped arm posture
            self.qs = list(self.qs)
            self.qs[1] = {n: float(v) for n, v in zip(self.names, yc)}     # the carry starts from it (no jump)
            self.t0 = t
        return PP.Status.RUNNING

    def start(self, ctx) -> None:
        self._cap_state = None
        g0 = self.grasp(ctx)
        g0 = g0 if isinstance(g0, (list, tuple)) else [g0]
        self._claw = self.shape_cls.of(ctx, self.side, g0[0]["axes"], dz=g0[0].get("dz", 0.0), palm_gap=self.palm_gap,
                                  **self.shape_kw)
        sh = self._claw
        ctx.mark(skill="claw", side=self.side, obj=self.obj, event="shape", **sh.report, w_open=round(sh.w_open, 4),
                 w_grasp=round(sh.w_grasp, 4), clear_path_mm=sh.clear_path)
        for g in g0:
            g["w"] = sh.w_grasp
        self.open_margin = sh.w_open - sh.w_grasp - 1e-4
        grasp = self.grasp
        self.grasp = lambda c: g0
        try:
            super().start(ctx)
        finally:
            self.grasp = grasp
