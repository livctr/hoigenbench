"""Held-cylinder side wrap with an opposed, palm-clear thumb (2026-11-25). Opt-in.

Why: the library wrap's planning model ignores hand self-collision; on an 80 mm mug its thumb CMC (80, -25, 2 deg) is
18 mm inside the palm, the sim thumb stalls on the palm and its base bones end up inside the object. This
planner works on the private kin model with the REAL constraints: every hand link's signed gap to the cylinder (and to
obstacle capsules, e.g. a mug handle, and the support plane) and the thumb's gap to the palm / finger bases.

    from _lib import cylwrap as CW
    w = CW.CylWrap(ctx, "L", radius=0.04, height=0.096, zc=0.0, palm_az=180.0, obstacles=CW.geom_capsules(ctx, "mug", ("mug_handle_grip",)))
    w.report                       # per-link gaps (mm), contact azimuths, opposition, thumb joints, palm-clear margin
    W = w.wrist_pose(p_centre, R_obj)         # wrist Pose for the cylinder centre / object frame (z = axis, +z = thumb side)
    w.q(-1.0) open pre-grasp (clear along w.approach_local for w.standoff), w.q(0) .. w.q(1.0) first contact
    Step("g", CW.CylGrasp("L", "mug", w, targets={"thumb": 5, "index": 2.5, ...}), lane="L")     # close + per-digit force ramp
    Step("h", CW.CylHold("L", "mug", w), lane="L_hand", until=...)                               # keeps the per-digit floors, logs
    Step("lift", CW.LiftCheck("L", "mug", knots, T), ...)  # FAILED unless the object rose with the hand

Frames. Wrist frame (kin): F = -x (to the fingers), U = ulnar, P = palmar. The cylinder axis t runs along -U (radial =
thumb side) turned gamma deg about P; azimuth about the axis: 0 = the palm side, + = the way the fingers wrap.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import commanded, write

from . import finehand as FH

SN = {"R": "Right", "L": "Left"}
FB = {"index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}
FINGERS4 = ("index", "middle", "ring", "little")
DIGITS = ("thumb",) + FINGERS4
THUMB_OPEN = {"cmc_flex": 10.0, "cmc_abd": 50.0, "cmc_opp": 10.0, "mcp_flex": 0.0, "ip_flex": 0.0}   # palm-clear in sim
# Thumb CMC commands (deg) the SIM joint follows to < 3 deg with no thumb-on-palm contact (sweeps, both hands, free
# space, MCP / IP 0 and 30: abd <= 5 stalls on the palm at 20-145 N; abd 10 is marginal; flex 85 / opp 85 sit on the range stops).
# The kin capsules overlap the palm by 4-25 mm at EVERY CMC pose, so a capsule self-gap cannot give this limit.
PALM_CLEAR = {"cmc_flex": (0.0, 70.0), "cmc_abd": (18.0, 58.0), "cmc_opp": (0.0, 75.0)}
THUMB_WIN = {"mcp_flex": (-9.0, 35.0), "ip_flex": (-5.0, 45.0)}                                   # skills.hand THUMB_WINDOWS["power"]


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def geom_capsules(ctx, body, names, pad=0.0):
    """Obstacle capsules [(p0, p1, r)] in `body`'s frame from the kin model's capsule geoms (e.g. a mug's handle)."""
    m, out = ctx.kin.m, []
    for n in names:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        Rg = np.zeros(9)
        mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
        ax = Rg.reshape(3, 3)[:, 2] * float(m.geom_size[g][1])
        out.append((m.geom_pos[g] - ax, m.geom_pos[g] + ax, float(m.geom_size[g][0]) + pad))
    return out


class CylWrap:
    def __init__(self, ctx, side, radius, height, *, zc=0.0, palm_az=180.0, thumb_side=1.0, obstacles=(), centre_z=None, floor_clear=None,
                 pF=(0.075, 0.09, 0.105), gamma=(0.0,), cmc=None, tol=0.0005, standoff=0.06, clr=0.004,
                 thumb_fixed=None, w_lever=2.5, verbose=False):
        """radius, height (m). zc: height of the middle finger's base above the cylinder CENTRE along the axis (m).
        palm_az (deg): azimuth in the OBJECT frame where the palm sits; thumb_side +1: the thumb toward the object's +z.
        obstacles: capsules (p0, p1, r) in the object frame, origin at centre_z (default height / 2) on the axis above
        the object origin. floor_clear: if set, no hand link may go lower than this (m) above the cylinder's base plane.
        pF: candidates, m from the wrist along the fingers where the axis crosses; gamma: axis tilt candidates (deg).
        cmc: thumb CMC grid {"cmc_flex": [...], "cmc_abd": [...], "cmc_opp": [...]} (deg), clipped to PALM_CLEAR (the
        range the sim thumb reaches without stalling on the palm).
        thumb_fixed: {joint: deg} skips the thumb search. w_lever: score penalty (deg per mm) on the axial offset between
        the thumb pad and the index-ring pads beyond 8 mm (an offset pinch is a couple: the object tilts out on the lift)."""
        self.ctx, self.side, self.k = ctx, side, ctx.kin
        self.R, self.h = float(radius), float(height) / 2.0
        self.zc, self.palm_az, self.ts = float(zc), float(palm_az), float(thumb_side)
        self.centre_z = self.h if centre_z is None else float(centre_z)
        self.floor = None if floor_clear is None else -self.h + float(floor_clear)
        self.tol, self.standoff, self.clr, self.w_lever = float(tol), float(standoff), float(clr), float(w_lever)
        m = self.m = self.k.m
        self.d = self.k.d
        S = SN[side] + "Hand"
        self.names = FH.hand_names(ctx.info, side)
        G, Sx, Rr, self.part, self.pgeoms = [], [], [], {}, {}
        for b in range(m.nbody):
            bn = m.body(b).name
            if not bn.startswith(S):
                continue
            i0 = len(G)
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            for g in gs:
                hl = float(m.geom_size[g][1]) if m.geom_type[g] == 3 else 0.0
                for s in (np.linspace(-hl, hl, max(2, int(hl / 0.003) + 2)) if hl > 0 else [0.0]):
                    G.append(g); Sx.append(s); Rr.append(float(m.geom_size[g][0]))
            self.part[bn[len(S):] or "palm"] = slice(i0, len(G))
            self.pgeoms[bn[len(S):] or "palm"] = gs
        self.G, self.Sx, self.Rr = np.array(G), np.array(Sx)[:, None], np.array(Rr)
        p = side + "_"
        self.q_open = {n: 0.0 for n in self.names}
        self.q_open.update({p + "thumb_" + j: math.radians(v) for j, v in THUMB_OPEN.items()})
        jr = lambda n: np.degrees(m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])   # noqa: E731
        self.rng = {n: jr(n) for n in self.names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0}
        self.obst = [(np.asarray(a, float), np.asarray(b, float), float(r)) for a, b, r in obstacles]
        self._ft = np.zeros(6)
        self.thumb_parts = ["Thumb1", "Thumb2", "Thumb3", "Thumb3_pad"]
        self.base_parts = ["palm", "_pad_thenar", "_pad_hypothenar"] + [FB[f] + "1" for f in FINGERS4]
        cmc = cmc or {"cmc_flex": (5, 20, 35, 50, 65), "cmc_abd": (18, 28, 38, 48, 58), "cmc_opp": (0, 20, 40, 60, 75)}
        cmc = {j: sorted({float(np.clip(v, *PALM_CLEAR[j])) for v in vs}) for j, vs in cmc.items()}
        self.k.sync(ctx.obs["mj_qpos"])
        ax = lambda v: np.sign(v[np.argmax(np.abs(v))]) * np.eye(3)[np.argmax(np.abs(v))]       # noqa: E731  nearest wrist axis
        p0 = self._pts(self.q_open)
        mean = lambda pp, n: pp[self.part[n]].mean(axis=0)                                       # noqa: E731
        self.F, self.U = ax(mean(p0, "Middle4_pad") - mean(p0, "Middle1")), ax(mean(p0, "Pinky1") - mean(p0, "Index1"))
        self.P = ax(mean(self._pts({**self.q_open, p + "middle_mcp_flex": 1.0}), "Middle4_pad") - mean(p0, "Middle4_pad"))
        self._u0 = float(self._pts(self.q_open)[self.part["Middle1"]].mean(axis=0) @ self.U)
        best, rows = None, []
        for g_ in gamma:
            for pf in pF:
                r = self._plan(float(pf), float(g_), cmc, thumb_fixed)
                rows.append({k_: r[k_] for k_ in ("pF", "gamma", "score", "opp_deg", "thumb_touch", "palm_gap_mm", "thumb_deg")})
                if verbose:
                    print("CW cand", rows[-1], flush=True)
                if best is None or r["score"] > best["score"]:
                    best = r
        self.k.sync(ctx.obs["mj_qpos"])
        self.cands, self.report = rows, best
        self.c, self.t, self.q_contact = best["c"], best["t"], best["q"]
        self._frame(self.t)
        self._preshape()
        self.k.sync(ctx.obs["mj_qpos"])

    # ---- kinematics on the private model ---------------------------------------------------------------------------
    def _pts(self, q):
        k = self.k
        k.set_commanded(q)
        k._fk()
        W = k.wrist(self.side)
        pw = self.d.geom_xpos[self.G] + self.d.geom_xmat[self.G].reshape(-1, 3, 3)[:, :, 2] * self.Sx
        return (pw - W.p) @ W.R

    def _frame(self, t):
        self.e_p = unit(-self.P - float(-self.P @ t) * t)
        ef = self.F - float(self.F @ t) * t
        self.e_f = unit(ef - float(ef @ self.e_p) * self.e_p)
        a = math.radians(self.palm_az)
        dx, s = np.array([math.cos(a), math.sin(a), 0.0]), self.ts
        zo = np.array([0.0, 0.0, 1.0])
        # object-frame vector -> wrist frame (proper rotation): z_o -> s t, dir(palm_az) -> e_p
        self.M = np.column_stack([self.e_p, np.cross(s * t, self.e_p), s * t]) @ np.column_stack([dx, np.cross(zo, dx), zo]).T
        self.Mi = self.M.T

    def _gap(self, pts, c, t, obst=True):
        """Signed gap (m) of every hand sample to the solid cylinder (and obstacles / floor)."""
        v = pts - c
        z = v @ t
        rho = np.linalg.norm(v - z[:, None] * t, axis=1)
        dr, dz = rho - self.R, np.abs(z) - self.h
        g = np.where((dr > 0) & (dz > 0), np.hypot(np.maximum(dr, 0), np.maximum(dz, 0)), np.maximum(dr, dz))
        if obst:
            if self.obst:
                vo = v @ self.M                                         # wrist -> object frame (M orthonormal)
                for a, b, r in self.obst:
                    ab = b - a
                    u = np.clip((vo - a) @ ab / max(float(ab @ ab), 1e-12), 0, 1)
                    g = np.minimum(g, np.linalg.norm(vo - a - u[:, None] * ab, axis=1) - r)
            if self.floor is not None:
                g = np.minimum(g, self.ts * z - self.floor)
        return g - self.Rr

    def _pg(self, g, parts):
        return min(float(g[self.part[p]].min()) for p in parts)

    def links(self, f):
        return self.thumb_parts if f == "thumb" else [FB[f] + x for x in ("2", "3", "4", "4_pad")]

    def self_gap(self, q=None):
        """Diagnostic only (negative at every pose: the thumb base capsules are embedded in the palm's): least distance
        (m) thumb links <-> palm and finger bases, kin capsules."""
        if q is not None:
            self.k.set_commanded(q); self.k._fk()
        tg = [g for p in self.thumb_parts[:3] for g in self.pgeoms[p]]
        og = [g for p in ("palm", "_pad_hypothenar") + tuple(FB[f] + "1" for f in FINGERS4) for g in self.pgeoms[p]]
        return min(float(mujoco.mj_geomDistance(self.m, self.d, int(a), int(b), 0.05, self._ft)) for a in tg for b in og)

    def _finger_gap(self):
        tg = [g for p in self.thumb_parts[1:] for g in self.pgeoms[p]]
        og = [g for f in FINGERS4 for p in self.links(f) for g in self.pgeoms[p]]
        return min(float(mujoco.mj_geomDistance(self.m, self.d, int(a), int(b), 0.03, self._ft)) for a in tg for b in og)

    def _close_fingers(self, q, c, t):
        s = self.side
        for f in FINGERS4:
            L_ = self.links(f)
            jm, jc = f"{s}_{f}_mcp_flex", f"{s}_{f}_curl"
            a, hi = 0.0, self.rng[jm][1] - 3.0
            while a < hi:
                q[jm] = math.radians(a + 1.5)
                if self._pg(self._gap(self._pts(q), c, t), L_) <= self.tol:
                    q[jm] = math.radians(a)
                    break
                a += 1.5
            cu = 0.0
            while cu < 2.6:
                q[jc] = cu + 0.03
                if self._pg(self._gap(self._pts(q), c, t), L_[1:]) <= self.tol:
                    q[jc] = cu
                    break
                cu += 0.03
        return q

    def _centre(self, pf, depth, t):
        return pf * self.F + self._u0 * self.U + depth * self.P - self.zc * t

    def _seat(self, q, pf, t, parts, d0=None):
        """Smallest palm depth (axis distance from the wrist plane) at which `parts` clear the cylinder."""
        pts = self._pts(q)
        d = self.R + 0.002 if d0 is None else d0
        while d < self.R + 0.06 and self._pg(self._gap(pts, self._centre(pf, d, t), t), parts) < self.tol:
            d += 0.001
        return d

    def _plan(self, pf, gam, cmc, thumb_fixed):
        s, g = self.side, math.radians(gam)
        t = unit(-math.cos(g) * self.U + math.sin(g) * self.F)
        self._frame(t)
        fbase = self.base_parts + [FB[f] + "2" for f in FINGERS4]
        d0 = self._seat(self.q_open, pf, t, fbase)
        fing, best = {}, None
        th = lambda q, j, v: q.__setitem__(f"{s}_thumb_{j}", math.radians(v))          # noqa: E731
        grid = [thumb_fixed] if thumb_fixed else [{"cmc_flex": a, "cmc_abd": b, "cmc_opp": o} for a in cmc["cmc_flex"] for b in cmc["cmc_abd"] for o in cmc["cmc_opp"]]
        for cand in grid:
            q = dict(self.q_open)
            for j, v in cand.items():
                th(q, j, v)
            th(q, "mcp_flex", cand.get("mcp_flex", 0.0)); th(q, "ip_flex", cand.get("ip_flex", 0.0))
            pts = self._pts(q)
            d = self._seat(q, pf, t, ["Thumb1", "Thumb2"], d0)             # the thumb's base bones stay outside the object
            if d - d0 > 0.012 and not thumb_fixed:
                continue
            dk = round(d, 3)
            if dk not in fing:
                fing[dk] = self._close_fingers(dict(self.q_open), self._centre(pf, d, t), t)
            c = self._centre(pf, d, t)
            q.update({n: v for n, v in fing[dk].items() if "thumb" not in n})
            if self._pg(self._gap(self._pts(q), c, t), self.thumb_parts) < 0 and not thumb_fixed:
                continue
            if not (thumb_fixed and "mcp_flex" in thumb_fixed):
                for j, parts in (("mcp_flex", self.thumb_parts[1:]), ("ip_flex", self.thumb_parts[2:])):
                    a = 0.0
                    while a < THUMB_WIN[j][1]:
                        th(q, j, a + 1.5)
                        if self._pg(self._gap(self._pts(q), c, t), parts) <= self.tol or self._finger_gap() <= self.tol:
                            break
                        a += 1.5
                    th(q, j, a)
            gp = self._gap(self._pts(q), c, t)
            pts = self._pts(q)
            sg = self._finger_gap()
            pad_gap = min(self._pg(gp, ["Thumb3_pad"]), self._pg(gp, ["Thumb3"]))
            az = lambda P_: math.degrees(math.atan2(float((P_ - c) @ self.e_f), float((P_ - c) @ self.e_p)))   # noqa: E731
            ctr = lambda p_: pts[self.part[p_]].mean(axis=0)                                                   # noqa: E731
            a_th = az(ctr("Thumb3_pad"))
            a_f = {f: az(ctr(FB[f] + "4_pad")) for f in FINGERS4}
            ut = unit((ctr("Thumb3_pad") - c) - float((ctr("Thumb3_pad") - c) @ t) * t)
            uf = unit(sum(unit((ctr(FB[f] + "4_pad") - c) - float((ctr(FB[f] + "4_pad") - c) @ t) * t) for f in ("index", "middle")))
            opp = math.degrees(math.acos(float(np.clip(ut @ uf, -1, 1))))
            touch = pad_gap <= 0.0015
            palm_gap = self._pg(self._gap(pts, c, t, obst=False), self.base_parts)
            zt = float((ctr("Thumb3_pad") - c) @ t)
            zf = float(np.mean([(ctr(FB[f] + "4_pad") - c) @ t for f in ("index", "middle", "ring")]))
            lever = abs(zt - zf)                                        # thumb vs finger line along the axis: a couple tilts the object
            score = opp - 3e3 * max(palm_gap, 0.0) - (0 if touch else 60 + 2e3 * pad_gap) - (0 if sg >= 0.0 else 200) - (0 if abs(zt) < self.h - 0.004 else 100) - self.w_lever * 1e3 * max(lever - 0.008, 0.0)
            if best is None or score > best["score"]:
                best = {"pF": pf, "gamma": gam, "score": round(score, 1), "opp_deg": round(opp, 1), "thumb_touch": bool(touch), "thumb_pad_gap_mm": round(1e3 * pad_gap, 1),
                        "palm_gap_mm": round(1e3 * palm_gap, 1), "thumb_finger_gap_mm": round(1e3 * sg, 1), "depth_mm": round(1e3 * d, 1), "thumb_az": round(a_th), "thumb_z_mm": round(1e3 * zt), "finger_z_mm": round(1e3 * zf),
                        "finger_az": {f: round(v) for f, v in a_f.items()},
                        "thumb_deg": {j: round(math.degrees(q[f"{s}_thumb_{j}"]), 1) for j in ("cmc_flex", "cmc_abd", "cmc_opp", "mcp_flex", "ip_flex")},
                        "gaps_mm": {p_: round(1e3 * float(gp[sl].min()), 1) for p_, sl in self.part.items() if not p_.endswith("_pad") or "Thumb" in p_},
                        "finger_deg": {f: (round(math.degrees(q[f"{s}_{f}_mcp_flex"])), round(q[f"{s}_{f}_curl"], 2)) for f in FINGERS4},
                        "lowest_mm": round(1e3 * float((self.ts * ((pts - c) @ t) - self.Rr).min() + self.h), 1),
                        "q": dict(q), "c": c, "t": t}
        if best is None:
            best = {"pF": pf, "gamma": gam, "score": -1e3, "opp_deg": 0.0, "thumb_touch": False, "palm_gap_mm": None, "thumb_deg": None, "q": dict(self.q_open),
                    "c": self._centre(pf, d0, t), "t": t}
        return best

    def _preshape(self):
        """Open pre-grasp: fingers extended, thumb opened toward THUMB_OPEN until the straight approach along
        approach_local (wrist frame, toward the object) is clear by clr over the standoff."""
        s, qc = self.side, self.q_contact
        offs = np.linspace(0.006, self.standoff, 10)
        ok = None
        for ang in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0):      # approach line in the plane across the axis
            a_ = math.radians(ang)
            dl = -(math.cos(a_) * self.e_p + math.sin(a_) * self.e_f)
            for fo, to in ((0.5, 0.0), (0.75, 0.0), (1.0, 0.0), (0.75, 0.5), (1.0, 0.5), (1.0, 1.0)):
                q = dict(qc)
                for f in FINGERS4:
                    q[f"{s}_{f}_mcp_flex"] = qc[f"{s}_{f}_mcp_flex"] * (1 - fo) + math.radians(-8.0) * fo
                    q[f"{s}_{f}_curl"] = qc[f"{s}_{f}_curl"] * (1 - fo)
                for j, v in THUMB_OPEN.items():
                    n = f"{s}_thumb_{j}"
                    q[n] = qc[n] * (1 - to) + math.radians(v) * to if j.startswith("cmc") else math.radians(-5.0)
                pts = self._pts(q)
                gs = [self._gap(pts, self.c + o * dl, self.t) for o in offs]
                gmin = min(float(g_.min()) for g_ in gs)
                if ok is None or gmin > ok[0]:
                    worst = min(self.part, key=lambda p_: min(float(g_[self.part[p_]].min()) for g_ in gs))
                    ok = (gmin, q, fo, to, ang, dl, worst)
                if gmin >= self.clr:
                    break
            if ok[0] >= self.clr:
                break
        self.approach_local = ok[5]
        self.q_pre = ok[1]
        self.report.update(pre_clear_mm=round(1e3 * ok[0], 1), pre_open=(ok[2], ok[3]), approach_deg=ok[4], pre_worst=ok[6],
                           pre_gap0_mm=round(1e3 * float(self._gap(self._pts(ok[1]), self.c, self.t).min()), 1))

    # ---- use -----------------------------------------------------------------------------------------------------
    def q(self, a):
        """-1 = open pre-grasp, 0 = pre-grasp at the seat, 1 = first contact; linear in joint space between."""
        a = float(np.clip(a, -1.0, 1.0))
        u = max(a, 0.0)
        return {n: self.q_pre[n] * (1 - u) + self.q_contact[n] * u for n in self.q_contact}

    def wrist_pose(self, p_centre, R_obj, back=0.0) -> Pose:
        """Wrist pose (world or base frame of the inputs) holding the cylinder whose CENTRE is p_centre and frame R_obj
        (z = axis); back (m): withdrawn along the approach line."""
        Rw = np.asarray(R_obj, float) @ self.Mi
        return Pose(np.asarray(p_centre, float) - Rw @ (self.c + back * self.approach_local), Rw)

    def press_dirs(self, d=0.05):
        """{digit: {joint: weight}} squeeze directions: fingers MCP + curl 1:1; thumb MCP / IP (and CMC opposition if it
        moves the pad toward the axis and stays palm-clear), numeric on the private model."""
        s, k = self.side, self.k
        out = {f: {f"{s}_{f}_mcp_flex": 1.0, f"{s}_{f}_curl": 1.0} for f in FINGERS4}
        k.sync(self.ctx.obs["mj_qpos"])

        def rad(q):
            v = self._pts(q)[self.part["Thumb3_pad"]].mean(axis=0) - self.c
            return float(np.linalg.norm(v - float(v @ self.t) * self.t))
        r0, w = rad(self.q_contact), {}
        for j in ("mcp_flex", "ip_flex", "cmc_opp"):
            n = f"{s}_thumb_{j}"
            q2 = {**self.q_contact, n: self.q_contact[n] + d}
            g_ = (r0 - rad(q2)) / d
            if j == "cmc_opp" and math.degrees(self.q_contact[n]) > PALM_CLEAR["cmc_opp"][1] - 12.0:
                g_ = 0.0
            w[n] = max(g_, 0.0)
        k.sync(self.ctx.obs["mj_qpos"])
        mx = max(max(w.values()), 1e-6)
        out["thumb"] = {n: v / mx for n, v in w.items() if v / mx > 0.15}
        return out


def grip_forces(ctx, side, obj):
    out = {"palm": FH.link_force(ctx, side, obj, palm=True)}
    for f in DIGITS:
        out[f] = FH.link_force(ctx, side, obj, finger=f)
    out["sum"] = sum(out.values())
    return out


def in_hand(ctx, side, obj):
    """(p, R) of the object in the measured wrist frame (kin synced to the observation)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k._fk()
    W = k.wrist(side)
    o = ctx.scene.obj(obj)
    return W.R.T @ (np.asarray(o.pos, float) - W.p), W.R.T @ np.asarray(o.R, float), np.asarray(W.p, float).copy()


def slip(ref, now):
    """(mm, deg) in-hand displacement / rotation between two in_hand() results."""
    c = float(np.clip((np.trace(ref[1].T @ now[1]) - 1) / 2, -1, 1))
    return 1e3 * float(np.linalg.norm(now[0] - ref[0])), math.degrees(math.acos(c))


class _Reg:
    """Per-digit force regulator: each digit ramps past contact along dirs[d] while its own low-passed force on obj is
    under targets[d] (0.75 x once reached), backs off above 1.8 x, never beyond past_max rad."""

    def __init__(self, side, obj, q0, dirs, targets, rate=0.6, past_max=0.6, tau_f=0.06):
        self.side, self.obj, self.q0, self.dirs, self.tg = side, obj, dict(q0), dirs, dict(targets)
        self.rate, self.past_max, self.tau_f = rate, past_max, tau_f
        self.past, self.F, self.hit = {d: 0.0 for d in dirs}, None, {d: False for d in dirs}
        self.q = dict(q0)

    def update(self, ctx):
        f = grip_forces(ctx, self.side, self.obj)
        a = 1.0 if self.F is None else min(1.0, ctx.dt / self.tau_f)
        self.F = f if self.F is None else {k: self.F[k] + a * (f[k] - self.F[k]) for k in f}
        moving = False
        for d in self.dirs:
            tg = self.tg.get(d, 0.0)
            if self.F[d] >= tg:
                self.hit[d] = True
            if self.F[d] < tg * (0.75 if self.hit[d] else 1.0) and self.past[d] < self.past_max:
                self.past[d] = min(self.past_max, self.past[d] + self.rate * ctx.dt)
                moving = True
            elif self.F[d] > 1.8 * tg and self.past[d] > 0.0:
                self.past[d] = max(0.0, self.past[d] - 0.3 * self.rate * ctx.dt)
            for j, w in self.dirs[d].items():
                self.q[j] = self.q0[j] + w * self.past[d]
        write(ctx, self.q)
        for d in DIGITS:
            ctx.cmd.effort(f"{self.side}_{d}", 1.0)
        return moving

    def row(self):
        return {k: round(v, 1) for k, v in self.F.items()}


class CylGrasp(Skill):
    """Close wrap.q(0 -> 1) in T s (thumb and fingers together), then ramp each digit to its measured force target.
    DONE when every target is met for hold_s; FAILED (the plan stops) if after timeout_s the thumb or fewer than
    `min_fingers` fingers carry min_N. Leaves ctx.blackboard["cylwrap"][obj] = {"q", "F", "ref" (in-hand pose), "reg"}."""
    name = "cyl_grasp"

    def __init__(self, side, obj, wrap, targets=None, T=0.6, hold_s=0.25, timeout_s=4.0, min_N=1.0, min_fingers=2, past_max=0.6,
                 rate=0.6, name=None):
        self.side, self.obj, self.wrap = side, obj, wrap
        self.tg = {"thumb": 5.0, "index": 2.5, "middle": 2.5, "ring": 2.5, "little": 1.5, **(targets or {})}
        self.T, self.hold_s, self.timeout_s, self.min_N, self.min_fingers = T, hold_s, timeout_s, min_N, min_fingers
        self.past_max, self.rate = past_max, rate
        self.claims = (f"{side}_hand",)
        if name:
            self.name = name

    def start(self, ctx):
        w = self.wrap(ctx) if callable(self.wrap) else self.wrap
        self.w = w
        self.qa = commanded(ctx, list(w.q_contact))
        self.t0, self.reg, self.t_ok = ctx.t, None, None
        self.dirs = w.press_dirs()
        self.pre = in_hand(ctx, self.side, self.obj)
        self.t_expected_end = ctx.t + self.T + 1.5
        ctx.mark(skill=self.name, event="start")

    def step(self, ctx):
        t = ctx.t - self.t0
        if t < self.T:
            u = t / self.T
            u = u * u * (3 - 2 * u)
            write(ctx, {n: self.qa[n] * (1 - u) + self.w.q_contact[n] * u for n in self.qa})
            for d in DIGITS:
                ctx.cmd.effort(f"{self.side}_{d}", 1.0)
            return Status.RUNNING
        if self.reg is None:
            self.reg = _Reg(self.side, self.obj, self.w.q_contact, self.dirs, self.tg, rate=self.rate, past_max=self.past_max)
        moving = self.reg.update(ctx)
        F = self.reg.F
        met = all(F[d] >= 0.9 * self.tg[d] or self.reg.hit[d] for d in self.dirs)
        self.t_ok = (self.t_ok or ctx.t) if met else None
        end = (self.t_ok is not None and ctx.t - self.t_ok >= self.hold_s) or t - self.T >= self.timeout_s or (not moving and not met and t - self.T > 1.0)
        if not end:
            return Status.RUNNING
        ok = F["thumb"] >= self.min_N and sum(F[f] >= self.min_N for f in FINGERS4) >= self.min_fingers
        ref = in_hand(ctx, self.side, self.obj)
        mm, dg = slip(self.pre, ref)
        ctx.blackboard.setdefault("cylwrap", {})[self.obj] = {"q": dict(self.reg.q), "F": dict(F), "ref": ref, "reg": self.reg, "ok": ok}
        ctx.mark(skill=self.name, event="grasped" if ok else "no_grasp", met=bool(met), F=self.reg.row(), past={d: round(v, 2) for d, v in self.reg.past.items()},
                 pushed_mm=round(mm, 1), pushed_deg=round(dg, 1))
        return Status.DONE if ok else Status.FAILED


class CylHold(Skill):
    """Keep the grasp (hand lane) until the step's `until`: the regulator keeps every digit above 0.75 x its target.
    Logs forces and the in-hand slip (mm, deg vs the grasp's reference) every log_s. targets: override (e.g. more for a
    scrub load). Never ends by itself."""
    name = "cyl_hold"

    def __init__(self, side, obj, targets=None, log_s=0.25, name=None):
        self.side, self.obj, self.tg, self.log_s = side, obj, targets, log_s
        self.claims = (f"{side}_hand",)
        if name:
            self.name = name

    def start(self, ctx):
        self.g = ctx.blackboard["cylwrap"][self.obj]
        self.reg = self.g["reg"]
        if self.tg:
            self.reg.tg.update(self.tg)
        self.t_log, self.worst = -1e9, (0.0, 0.0)
        self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        self.reg.update(ctx)
        self.g["q"], self.g["F"] = dict(self.reg.q), dict(self.reg.F)
        if ctx.t - self.t_log >= self.log_s:
            self.t_log = ctx.t
            mm, dg = slip(self.g["ref"], in_hand(ctx, self.side, self.obj))
            self.worst = (max(self.worst[0], mm), max(self.worst[1], dg))
            ctx.mark(skill=self.name, event="hold", F=self.reg.row(), slip_mm=round(mm, 1), rot_deg=round(dg, 1), past={d: round(v, 2) for d, v in self.reg.past.items()})
        return Status.RUNNING


class LiftCheck(FH.JointPath):
    """A short joint path (the first lift, ~1-5 cm) that FAILS unless the object rose with the hand: object rise >=
    frac x the wrist's rise and in-hand slip <= slip_mm. Put it before any carry / turn (a dev run flung a lost mug)."""
    name = "lift_check"

    def __init__(self, side, obj, knots, T, frac=0.7, slip_mm=6.0, **kw):
        super().__init__(side, knots, T, **kw)
        self.obj, self.frac, self.slip_mm = obj, frac, slip_mm

    def start(self, ctx):
        super().start(ctx)
        self.ref = in_hand(ctx, self.side, self.obj)
        self.z0 = float(np.asarray(ctx.scene.obj(self.obj).pos)[2])

    def step(self, ctx):
        st = super().step(ctx)
        if st is Status.DONE:
            now = in_hand(ctx, self.side, self.obj)
            rise_o, rise_w = float(np.asarray(ctx.scene.obj(self.obj).pos)[2]) - self.z0, float(now[2][2] - self.ref[2][2])
            mm, dg = slip(self.ref, now)
            ok = rise_o >= self.frac * rise_w and mm <= self.slip_mm
            ctx.mark(skill=self.name, event="lifted" if ok else "not_lifted", obj_rise_mm=round(1e3 * rise_o, 1), wrist_rise_mm=round(1e3 * rise_w, 1),
                     slip_mm=round(mm, 1), rot_deg=round(dg, 1))
            return Status.DONE if ok else Status.FAILED
        return st


class CylRelease(Skill):
    """Open the hand from its present command to the wrap's open pre-grasp in T s (thumb and fingers together)."""
    name = "cyl_release"

    def __init__(self, side, wrap, T=0.5, name=None):
        self.side, self.wrap, self.T = side, wrap, float(T)
        self.claims = (f"{side}_hand",)
        if name:
            self.name = name

    def start(self, ctx):
        w = self.wrap(ctx) if callable(self.wrap) else self.wrap
        self.q1 = dict(w.q_pre)
        self.q0, self.t0 = commanded(ctx, list(self.q1)), ctx.t
        self.t_expected_end = ctx.t + self.T

    def step(self, ctx):
        u = min(1.0, (ctx.t - self.t0) / self.T)
        u = u * u * (3 - 2 * u)
        write(ctx, {n: self.q0[n] + u * (self.q1[n] - self.q0[n]) for n in self.q1})
        return Status.DONE if u >= 1.0 else Status.RUNNING
