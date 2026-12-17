"""toolfist: oblique power grip (fist) on a thin tool handle held FREE IN THE AIR (2026-11-24). Opt-in.

SIM-VALIDATED (slice_tomato knife, handle r 11 mm x 140 mm, right hand, 5 runs): pick from a rest that leaves the whole
handle free (>= 6 cm over the table), draw, lift, turn edge-down, 3 s hold (drift 0.2-1.3 deg), blade-down load up to ~4 N
(1 deg) and a 10 cm stroke at ~3 N (0.7 deg). LIMITS (measured): the tool turns in the hand ~1 deg / N: 5.6-6.9 deg at
5-6 N on a blade station 65-90 mm from the heel (~0.75 N m about the handle centre); 15 N was never held (max 11.8-13.2 N at
10-18 deg). NOT validated: set-down (2 of 2 failed), pick from flat on a table (impossible in this shape: knuckles at the
table), rho != 0, left hand, other tools. A harder squeeze does not raise the limit.

Later (2026-11-24, dev runs): SeatSqueeze (below) ramps the flexors past contact to a
MEASURED squeeze (83-292 N reached at 0.16-0.44 rad past contact; palm share only 14-69 N), thumb_to(phi=95) lands the thumb
at phi 135. Effect on the load limit: SMALL and not monotonic. First 5 N press: 1.5-5.7 deg at 5.6-6.6 N (was 5.6-6.9);
best at the LIGHTER squeezes (83-122 N: 1.5-3.2 deg), worst at 292 N (5.7 deg). The rotation is a creep, not a stiffness: a
second 4 s press at 4.8 N added 9.2 deg. 15 N: still never held under 5 deg (9-17 deg at peaks of 12.7-16.1 N).
Set-down (release_knots, tip-first at the smallest pitch that lets the fist open clear of the table): the knife ended at
rest on the board within 6 mm of the planned spot in 3 of 3 runs, but dropped 21 mm and turned 23-26 deg at release, and the
opening fingers touched the table at 8-11 N. So: plan cuts at <= 4-5 N and short presses; the grip is NOT fixed.

Geometry (plan time, private kin model, no sim): the handle crosses the palm `gamma` deg off the hand's transverse axis
(0 = hammer grip, 45 = oblique power grip), working end toward the thumb side, the palm on the tool face `palm`. At
gamma 45 the hand covers ~12 cm of handle: put `station` so the little finger is ON the handle (print the pad stations).

    tf = ToolFist(ctx, "R", "knife", "knife_handle", tip=(1, 0, 0), palm=(0, 0, 1), extra=("knife_blade",), station=-0.01)
    X = tf.X()                                   # tool pose in the wrist frame (R, p), handle seated on the palm
    q_fist, rep = tf.close(X)                    # fingers flexed to first contact (air); then the thumb pad:
    tf.thumb_to(q_fist, X, phi=170, s_rng=(-0.01, 0.06))
    q_pre = tf.pre_shape(X, q_fist)              # open-thumb hook that clears the tool on a straight approach along the palm normal
    q_sq = tf.squeeze(q_fist)                    # commanded past contact
    G = tf.wrist_for(X, p_tool, R_tool)          # plan-time reach helper: wrist Pose for a wanted tool pose
    G = tf.wrist_for_point(X, pt_tool, p_world, R_tool)   # ... for a wanted world position of a tool point (blade station)
Steps that worked: JointPath via -> 6 cm above G (q_pre) -> re-aim on the arrival error -> down to 4 mm (until palm force
> 1 N) -> HandTo(q_sq, 0.7 s, efforts 1.0) -> lift; then _lib/inhand.measure and plan the use poses from the MEASURED X.
In the use pose the forearm leaves the tool axis by gamma minus the ulnar deviation: scan psi / pitch before fixing a layout.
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


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def ang_deg(Ra, Rb):
    return math.degrees(math.acos(float(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


class ToolFist:
    def __init__(self, ctx, side, obj, handle, *, tip=(1.0, 0.0, 0.0), palm=(0.0, 0.0, 1.0), extra=(), gamma=45.0, rho=0.0,
                 pc=(0.080, 0.010), station=0.005):
        """handle: the handle's capsule / cylinder geom (axis, radius, length are read from the model).
        tip: tool-frame unit vector along the handle toward the working end. palm: tool-frame face the palm lies on.
        pc: palm point the handle axis passes over (m along the fingers, m ulnar, from the wrist).
        station: m along `tip` from the handle's centre that sits over pc."""
        self.ctx, self.side, self.obj, self.k = ctx, side, obj, ctx.kin
        m = self.m = self.k.m
        self.d = self.k.d
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.hg = gid(handle)
        self.tool_geoms = [self.hg] + [gid(n) for n in extra]
        Rg = np.zeros(9)
        mujoco.mju_quat2Mat(Rg, m.geom_quat[self.hg])
        ax = Rg.reshape(3, 3)[:, 2]
        self.tip = unit(tip)
        assert abs(float(ax @ self.tip)) > 0.95, "tip must run along the handle geom's axis"
        self.palm_face = unit(np.asarray(palm, float) - float(np.dot(palm, self.tip)) * self.tip)
        self.hc = np.asarray(m.geom_pos[self.hg], float).copy()          # handle centre, tool frame
        self.radius, self.half = float(m.geom_size[self.hg][0]), float(m.geom_size[self.hg][1])
        self.gamma, self.rho, self.pc, self.station = float(gamma), float(rho), tuple(pc), float(station)
        S = SN[side]
        self.geoms = {}
        for b in range(m.nbody):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if bn.startswith(S + "Hand"):
                self.geoms[bn[len(S) + 4:] or "palm"] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        self._ft = np.zeros(6)
        self.names = FH.hand_names(ctx.info, side)
        jr = lambda n: m.jnt_range[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
        self.rng = {n: np.degrees(jr(n)) for n in self.names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0}
        # hand axes in the wrist frame: F (wrist -> fingers), U (ulnar), P (palmar)
        self.F, self.U = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]) * (1.0 if side == "R" else -1.0)
        self.P = np.cross(self.F, self.U) * (1.0 if side == "R" else -1.0)
        self.q_open = {n: 0.0 for n in self.names}
        self.q_open.update({f"{side}_thumb_cmc_abd": math.radians(40), f"{side}_thumb_cmc_opp": math.radians(10)})

    # ---- geometry -------------------------------------------------------------------------------------------------
    def X(self, gamma=None, rho=None, pc=None, station=None, seat=True, q=None):
        """Tool pose in the wrist frame (R, p): handle axis gamma deg off the transverse axis, seated on the open palm."""
        g = math.radians(self.gamma if gamma is None else gamma)
        rho = math.radians(self.rho if rho is None else rho)
        pc = self.pc if pc is None else pc
        st = self.station if station is None else station
        t = math.sin(g) * self.F - math.cos(g) * self.U
        n = FH.rot_about(t, rho) @ (-self.P)
        R = FH.frame(self.tip, t, self.palm_face, n)
        a_pt = self.hc + st * self.tip                                  # the handle-axis point that sits over pc
        p_ax = pc[0] * self.F + pc[1] * self.U + (self.radius + 0.023) * self.P
        X = (R, p_ax - R @ a_pt)
        if seat:
            q = self.q_open if q is None else q
            for _ in range(60):
                self.place(q, X)
                dpl = self.dist(["palm", "_pad_thenar", "_pad_hypothenar"])
                if dpl < 0.001:
                    break
                X = (X[0], X[1] - self.P * min(dpl, 0.002))
        return X

    def half_dists(self, q, X, parts=("palm", "_pad_thenar", "_pad_hypothenar")):
        """(front, back) distances (m) from the hand `parts` to the working-end half and the butt half of the handle."""
        self.place(q, X)
        m, d, g = self.m, self.d, self.hg
        size0, pos0 = m.geom_size[g].copy(), d.geom_xpos[g].copy()
        ax = d.geom_xmat[g].reshape(3, 3)[:, 2] * (1.0 if float(self.m.geom_quat[g][0]) != 2 else 1.0)
        W = self._W
        tipw = W.R @ (X[0] @ self.tip)
        sg = 1.0 if float(ax @ tipw) > 0 else -1.0
        out = []
        try:
            m.geom_size[g][1] = size0[1] / 2
            for e in (1.0, -1.0):
                d.geom_xpos[g] = pos0 + e * sg * ax * size0[1] / 2
                out.append(min(float(mujoco.mj_geomDistance(m, d, int(a), int(g), 0.08, self._ft)) for p in parts for a in self.geoms.get(p, [])))
        finally:
            m.geom_size[g] = size0
            d.geom_xpos[g] = pos0
        return tuple(out)

    def seat2(self, X, q=None, amax=25.0, step=0.5, gap=0.001, parts=("palm", "_pad_thenar", "_pad_hypothenar")):
        """Tilt the seated tool about the palm-plane axis across the handle until BOTH halves of the handle lie on the palm
        (two-station seat: the palm then stops the handle's rotation in the palm-normal plane at both ends). Returns (X, tilt deg, (front, back) mm)."""
        q = self.q_open if q is None else q
        R0, p0 = X
        t = R0 @ self.tip
        w = unit(np.cross(self.P, t))
        a_pt = R0 @ (self.hc + self.station * self.tip) + p0             # pivot: the handle-axis point over pc (wrist frame)
        best = None
        for a in np.arange(-amax, amax + 1e-9, step):
            Ra = FH.rot_about(w, math.radians(float(a)))
            Xa = (Ra @ R0, a_pt + Ra @ (p0 - a_pt))
            for _ in range(80):
                f, b = self.half_dists(q, Xa, parts)
                dm = min(f, b)
                if abs(dm - gap) < 0.0003:
                    break
                Xa = (Xa[0], Xa[1] - self.P * float(np.clip(dm - gap, -0.003, 0.003)))
            if best is None or abs(f - b) < best[0]:
                best = (abs(f - b), Xa, float(a), (round(f * 1e3, 1), round(b * 1e3, 1)))
        self.k.sync(self.ctx.obs["mj_qpos"])
        return best[1], best[2], best[3]

    def seat_crease(self, X, mcp_deg=85.0, gap=0.001, step=0.001, max_m=0.04, fingers=FINGERS4, palm_parts=("palm", "_pad_thenar", "_pad_hypothenar")):
        """Opt-in: slide a palm-seated handle toward the fingers until it meets the PROXIMAL phalanges flexed at
        mcp_deg, keeping it on the palm: the handle then sits in the MCP crease (palm + proximal bones = stiff stops, not
        pads). X: from X(pc=(~0.068, u)) (the open-palm seat fails beyond ~0.075). Returns (X, q0 with the MCPs flexed for
        close(q0=...), {finger: proximal gap mm}, palm gap mm)."""
        s = self.side
        q = dict(self.q_open)
        for f in fingers:
            q[f"{s}_{f}_mcp_flex"] = math.radians(min(mcp_deg, self.rng[f"{s}_{f}_mcp_flex"][1]))
        prox = [FB[f] + "2" for f in fingers]
        R, p = X
        for _ in range(int(max_m / step) * 3):
            self.place(q, (R, p))
            dx, dp = self.dist(prox), self.dist(list(palm_parts))
            if dx <= gap + 1e-4 and abs(dp - gap) <= 3e-4:
                break
            p = p + self.F * float(np.clip(dx - gap, -step, step)) - self.P * float(np.clip(dp - gap, -step, step))
        self.place(q, (R, p))
        gaps = {f: round(self.dist([FB[f] + "2"]) * 1e3, 1) for f in fingers}
        dp = round(self.dist(list(palm_parts)) * 1e3, 1)
        self.k.sync(self.ctx.obs["mj_qpos"])
        return (R, p), q, gaps, dp

    def place(self, q, X):
        """Hand at q on the private model; the tool's geoms put at X in the wrist frame. Returns the (kin) wrist pose."""
        k = self.k
        k.sync(self.ctx.obs["mj_qpos"])
        k.set_commanded(q)
        k._fk()
        W = k.wrist(self.side)
        Rk, pk = W.R @ X[0], W.p + W.R @ X[1]
        for g in self.tool_geoms:
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, self.m.geom_quat[g])
            self.d.geom_xpos[g] = pk + Rk @ self.m.geom_pos[g]
            self.d.geom_xmat[g] = (Rk @ Rg.reshape(3, 3)).reshape(-1)
        self._W = W
        return W

    def dist(self, parts, to=None, dmax=0.08):
        """Smallest distance (m) between the hand parts' geoms and the handle (to=None), tool geoms or other parts."""
        if to is None:
            tg = [self.hg]
        elif to == "tool":
            tg = self.tool_geoms
        else:
            tg = [a for p in to for a in self.geoms.get(p, [])]
        return min((float(mujoco.mj_geomDistance(self.m, self.d, int(a), int(g), dmax, self._ft))
                    for p in parts for a in self.geoms.get(p, []) for g in tg), default=9.0)

    def plane_gap(self, parts, plane):
        """Smallest signed gap (m) of the parts' capsule / sphere geoms above a plane (point, normal) in kin-world."""
        p0, n = plane
        z = 9.0
        for p in parts:
            for a in self.geoms.get(p, []):
                c, r = self.d.geom_xpos[a], self.m.geom_size[a][0]
                h = float(n @ (c - p0))
                if self.m.geom_type[a] == 3:
                    ax = self.d.geom_xmat[a].reshape(3, 3)[:, 2] * self.m.geom_size[a][1]
                    h -= abs(float(n @ ax))
                z = min(z, h - r)
        return z

    def _plane(self, X, table):
        """The table plane seen from the kin wrist when the tool lies at its world pose (Rt, pt) and table top z."""
        (Rt, pt), z = table
        W = self._W
        Rv = np.asarray(Rt, float) @ X[0].T                              # virtual wrist in the real world
        pv = np.asarray(pt, float) - Rv @ X[1]
        M = W.R @ Rv.T
        return W.p + M @ (np.array([pv[0], pv[1], z]) - pv), M @ np.array([0.0, 0.0, 1.0])

    def links(self, f):
        if f == "thumb":
            return ["Thumb1", "Thumb2", "Thumb3", "Thumb3_pad"]
        B = FB[f]
        return [B + "2", B + "3", B + "4", B + "4_pad"]

    def close(self, X, table=None, q0=None, tol=0.0005, fingers=FINGERS4, thumb=True, step=1.0, curl_max=3.0,
              thumb_abd=None, thumb_order=("cmc_opp", "cmc_flex", "mcp_flex", "ip_flex"), thumb_max=None):
        """Flex each finger's MCP to first contact (handle / tool / table), then its curl; then the thumb joint by
        joint (thumb_order) to first contact with the tool, the table or the fingers. table = ((R_tool, p_tool), z_top).
        Returns (q, report {digit: (joint values, link distances to the handle in mm)})."""
        q, s, rep = dict(self.q_open if q0 is None else q0), self.side, {}

        def free(parts, others=None):
            self.place(q, X)
            if self.dist(parts, "tool") <= tol:
                return False
            if others and self.dist(parts, others, dmax=0.02) <= tol:
                return False
            return table is None or self.plane_gap(parts, self._plane(X, table)) > tol

        for f in fingers:
            links = self.links(f)
            jm, jc = f"{s}_{f}_mcp_flex", f"{s}_{f}_curl"
            hi = self.rng[jm][1]
            a = math.degrees(q.get(jm, 0.0))
            while a < hi:
                q[jm] = math.radians(a + step)
                if not free(links):
                    q[jm] = math.radians(a)
                    break
                a += step
            c = q.get(jc, 0.0)
            while c < curl_max:
                q[jc] = c + 0.02
                if not free(links[1:]):
                    q[jc] = c
                    break
                c += 0.02
            self.place(q, X)
            rep[f] = ((round(a), round(c, 2)), [round(self.dist([l]) * 1e3, 1) for l in links])
        if thumb:
            links = self.links("thumb")
            others = [l for f in FINGERS4 for l in [FB[f] + "1"] + self.links(f)]
            if thumb_abd is not None:
                q[f"{s}_thumb_cmc_abd"] = math.radians(thumb_abd)
            vals = []
            for j in thumb_order:
                jn = f"{s}_thumb_{j}"
                hi = self.rng[jn][1] - 3.0 if thumb_max is None or j not in thumb_max else thumb_max[j]
                a = math.degrees(q.get(jn, 0.0))
                while a < hi:
                    q[jn] = math.radians(a + step)
                    if not free(links[1:] if j != "cmc_opp" else links, others):
                        q[jn] = math.radians(a)
                        break
                    a += step
                vals.append(round(a))
            self.place(q, X)
            rep["thumb"] = (tuple(vals), [round(self.dist([l]) * 1e3, 1) for l in links])
        self.k.sync(self.ctx.obs["mj_qpos"])
        return q, rep

    def finger_on_table(self, q, X, table, f, touch=0.0015, tol=0.0005, dc=0.06, da=2.0, curl_max=2.6):
        """One finger for the pick: tip on the table beside the handle (curl raised until the distal links touch the
        handle while the MCP rests the tip on the table). A finger that lands ON the handle (top) is closed as in the air.
        Returns (mode, mcp_deg, curl)."""
        s, links = self.side, self.links(f)
        jm, jc = f"{s}_{f}_mcp_flex", f"{s}_{f}_curl"
        hi = self.rng[jm][1]

        def sweep(c):
            q[jc] = c
            a = 0.0
            while a < hi:
                q[jm] = math.radians(a + da)
                self.place(q, X)
                if self.dist(links, "tool") <= tol:
                    q[jm] = math.radians(a)
                    return a, "tool"
                if self.plane_gap(links, self._plane(X, table)) <= tol:
                    q[jm] = math.radians(a)
                    return a, "table"
                a += da
            return a, "free"

        c, best = 0.0, None
        while c <= curl_max:
            a, why = sweep(c)
            self.place(q, X)
            if why == "tool":
                if best is None:                                   # lands on the handle: a top finger
                    q[jc] = c
                    while q[jc] < curl_max:
                        q[jc] += 0.02
                        self.place(q, X)
                        if self.dist(links[1:], "tool") <= tol or self.plane_gap(links, self._plane(X, table)) <= tol:
                            q[jc] -= 0.02
                            break
                    return "top", a, q[jc]
                break
            best = (a, c)
            if why == "table" and self.dist(links[2:]) <= touch:
                return "side", a, c
            c += dc
        if best is not None:
            q[jm], q[jc] = math.radians(best[0]), best[1]
            return "near", best[0], best[1]
        return "none", 0.0, 0.0

    def thumb_to(self, q, X, phi=100.0, s_rng=(0.0, 0.05), table=None, sweeps=3, n=11, margin=4.0, w_phi=0.004):
        """Thumb joints (coordinate search inside the joint ranges minus `margin` deg) that put the pad on the handle
        at angle phi about its axis (0 = the palm face, 90 = the side opposite the fingers, 180 = opposite the palm),
        at a station in s_rng (m from the palm station toward the working end). No penetration of tool / table / fingers.
        Returns (pad gap mm, phi reached deg, station mm)."""
        s = self.side
        jn = [f"{s}_thumb_{j}" for j in ("cmc_abd", "cmc_opp", "cmc_flex", "mcp_flex", "ip_flex")]
        links = self.links("thumb")
        others = [l for f in FINGERS4 for l in [FB[f] + "1"] + self.links(f)] + ["palm"]
        side_t = np.cross(self.palm_face, self.tip) * (1.0 if s == "R" else -1.0)
        a0 = self.hc + self.station * self.tip
        info = {}

        def cost():
            W = self.place(q, X)
            pad = np.mean([self.d.geom_xpos[g] for g in self.geoms["Thumb3_pad"]], axis=0)
            pl = X[0].T @ (W.R.T @ (pad - W.p) - X[1]) - a0            # pad in the tool frame, from the palm station
            st = float(pl @ self.tip)
            rad = pl - st * self.tip
            ph = math.degrees(math.atan2(float(rad @ side_t), float(rad @ self.palm_face)))
            gap = self.dist(["Thumb3_pad"])
            pen = min(self.dist(links, "tool"), self.dist(links[1:], others, dmax=0.02))
            if table is not None:
                pen = min(pen, self.plane_gap(links, self._plane(X, table)))
            c = max(gap, 0.0) + w_phi * abs(ph - phi) / 30.0 + max(s_rng[0] - st, 0.0, st - s_rng[1]) + 50.0 * max(0.0005 - pen, 0.0)
            info.update(gap=gap, phi=ph, st=st, pen=pen)
            return c

        best = cost()
        for _ in range(sweeps):
            for j in jn:
                lo, hi = self.rng[j][0] + margin, self.rng[j][1] - margin
                v0 = q.get(j, 0.0)
                for v in np.linspace(lo, hi, n):
                    q[j] = math.radians(v)
                    c = cost()
                    if c < best - 1e-6:
                        best, v0 = c, q[j]
                q[j] = v0
        cost()
        return round(info["gap"] * 1e3, 1), round(info["phi"]), round(info["st"] * 1e3), round(info["pen"] * 1e3, 1)

    def pick_shape(self, X, table, thumb_phi=105.0, thumb_s=(0.0, 0.05)):
        """Hand posture for the pick as the tool lies: X = tool in the wrist frame at the pick (a fist X moved off the
        palm), table = ((R_tool, p_tool), z_top). Returns (q, report)."""
        q, rep = dict(self.q_open), {}
        for f in FINGERS4:
            rep[f] = self.finger_on_table(q, X, table, f)
        rep["thumb"] = self.thumb_to(q, X, phi=thumb_phi, s_rng=thumb_s, table=table)
        self.k.sync(self.ctx.obs["mj_qpos"])
        return q, rep

    def pre_shape(self, X, q_fist, offs=(0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06), along=None, tol=0.002, step=2.0):
        """Open-thumb hook for a straight approach: each finger flexed (MCP, then curl, never past the fist's values)
        only as far as it stays `tol` clear of the tool at EVERY approach offset (m back along `along`, default the
        palm normal). Returns q."""
        s, q = self.side, dict(self.q_open)
        along = self.P if along is None else np.asarray(along, float)
        Xs = [(X[0], X[1] + d * along) for d in offs]

        def free(parts):
            for Xo in Xs:
                self.place(q, Xo)
                if self.dist(parts, "tool") <= tol:
                    return False
            return True

        for f in FINGERS4:
            links = self.links(f)
            jm, jc = f"{s}_{f}_mcp_flex", f"{s}_{f}_curl"
            a, hi = 0.0, math.degrees(q_fist[jm])
            while a + step <= hi:
                q[jm] = math.radians(a + step)
                if not free(links):
                    q[jm] = math.radians(a)
                    break
                a += step
            c, hi = 0.0, q_fist[jc]
            while c + 0.05 <= hi:
                q[jc] = c + 0.05
                if not free(links[1:]):
                    q[jc] = c
                    break
                c += 0.05
        self.k.sync(self.ctx.obs["mj_qpos"])
        return q

    def offset(self, X, dF=0.0, dP=0.0):
        """X moved dF m toward the fingertips and dP m off the palm."""
        return X[0], X[1] + dF * self.F + dP * self.P

    def squeeze(self, q, mcp_deg=8.0, curl=0.15, thumb_deg=6.0, fingers=FINGERS4):
        """q commanded past first contact (the position servo then presses)."""
        s, o = self.side, dict(q)
        for f in fingers:
            o[f"{s}_{f}_mcp_flex"] = min(o[f"{s}_{f}_mcp_flex"] + math.radians(mcp_deg), math.radians(self.rng[f"{s}_{f}_mcp_flex"][1]))
            o[f"{s}_{f}_curl"] = o[f"{s}_{f}_curl"] + curl
        for j in ("cmc_opp", "mcp_flex", "ip_flex"):
            jn = f"{s}_thumb_{j}"
            o[jn] = min(o[jn] + math.radians(thumb_deg), math.radians(self.rng[jn][1]))
        return o

    # ---- seated, over-closed grip -----------------------------------------------------------------------------------
    def thumb_press_dir(self, q, X, d=0.03):
        """{thumb joint: weight in [-1, 1]}: the joint direction that moves the thumb pad toward the handle axis
        (numeric, plan time, private model); weights scaled so the largest is 1. Used by SeatSqueeze for the thumb."""
        s = self.side
        a0 = self.hc + self.station * self.tip

        def rad(qq):
            W = self.place(qq, X)
            pad = np.mean([self.d.geom_xpos[g] for g in self.geoms["Thumb3_pad"]], axis=0)
            pl = X[0].T @ (W.R.T @ (pad - W.p) - X[1]) - a0
            return float(np.linalg.norm(pl - float(pl @ self.tip) * self.tip))

        r0, w = rad(q), {}
        for j in ("cmc_opp", "cmc_flex", "mcp_flex", "ip_flex"):
            jn = f"{s}_thumb_{j}"
            w[jn] = (r0 - rad({**q, jn: q.get(jn, 0.0) + d})) / d
        self.k.sync(self.ctx.obs["mj_qpos"])
        mx = max(abs(v) for v in w.values())
        return {k: (v / mx if mx > 1e-6 else 0.0) for k, v in w.items()}

    def past_dirs(self, q, X, fingers=FINGERS4, thumb=True):
        """Per-digit over-close directions for SeatSqueeze: {digit: {joint: weight}} (fingers: MCP flexion and curl 1:1)."""
        s = self.side
        out = {f: {f"{s}_{f}_mcp_flex": 1.0, f"{s}_{f}_curl": 1.0} for f in fingers}
        if thumb:
            out["thumb"] = self.thumb_press_dir(q, X)
        return out

    def release_knots(self, X, q_grip, table=None, n=6, open_curl=0.25, open_mcp_deg=10.0):
        """Hand postures that open a fist AROUND a handle resting / held over a surface without sweeping the fingertips
        down: the order (curl first, MCP first or together) with the largest smallest finger-to-table gap is chosen.
        table = ((R_tool, p_tool), z_top) or None. Returns (knots [q], min gap mm or None, order name).
        The thumb goes to its open pose over the first half. Run with FH.JointPath(side, knots, T, claims=(side + "_hand",))."""
        s = self.side
        qo = dict(self.q_open)
        for f in FINGERS4:
            qo[f"{s}_{f}_mcp_flex"] = min(math.radians(open_mcp_deg), q_grip[f"{s}_{f}_mcp_flex"])
            qo[f"{s}_{f}_curl"] = min(open_curl, q_grip[f"{s}_{f}_curl"])
        best = None
        for order in ("curl_first", "together", "mcp_first"):
            ks, gmin = [], 9.0
            for i in range(1, n + 1):
                u = i / n
                uc = {"curl_first": min(1.0, 2 * u), "together": u, "mcp_first": max(0.0, 2 * u - 1)}[order]
                um = {"curl_first": max(0.0, 2 * u - 1), "together": u, "mcp_first": min(1.0, 2 * u)}[order]
                q = {}
                for k_, v in q_grip.items():
                    w_ = uc if k_.endswith("_curl") else (min(1.0, 2 * u) if "thumb" in k_ else um)
                    q[k_] = v + w_ * (qo.get(k_, 0.0) - v)
                ks.append(q)
                if table is not None:
                    self.place(q, X)
                    gmin = min(gmin, self.plane_gap([l for f in FINGERS4 for l in self.links(f)], self._plane(X, table)))
            if best is None or gmin > best[1]:
                best = (ks, gmin, order)
        self.k.sync(self.ctx.obs["mj_qpos"])
        return best[0], (None if table is None else round(best[1] * 1e3, 1)), best[2]

    # ---- plan-time reach helpers ------------------------------------------------------------------------------------
    @staticmethod
    def wrist_for(X, p_tool, R_tool) -> Pose:
        """Wrist pose that puts the tool (held at X) at world pose (p_tool, R_tool)."""
        Rw = np.asarray(R_tool, float) @ X[0].T
        return Pose(np.asarray(p_tool, float) - Rw @ X[1], Rw)

    @staticmethod
    def wrist_for_point(X, pt_tool, p_world, R_tool) -> Pose:
        """Wrist pose that puts the tool-frame point pt_tool (e.g. a blade station on the edge) at p_world, tool at R_tool."""
        R_tool = np.asarray(R_tool, float)
        return ToolFist.wrist_for(X, np.asarray(p_world, float) - R_tool @ np.asarray(pt_tool, float), R_tool)

    def measure(self, ctx):
        """The tool's pose in the wrist frame now (R, p), from obs (the same as _lib/inhand.measure()[:2])."""
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        o = ctx.scene.obj(self.obj)
        return np.asarray(W.R).T @ np.asarray(o.R, float), np.asarray(W.R).T @ (np.asarray(o.pos, float) - np.asarray(W.p))

    def joint_margins(self, ctx, digits=True):
        """Smallest distance (deg) of each measured hand joint (and the wrist joints) from its range: {joint: margin}."""
        m, out = self.m, {}
        qpos = np.asarray(ctx.obs["mj_qpos"], float)
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
            if not n.startswith(self.side + "_") or not m.jnt_limited[j]:
                continue
            if not (any(f in n for f in ("thumb", "index", "middle", "ring", "little")) or "wrist" in n or "forearm" in n):
                continue
            v = math.degrees(qpos[m.jnt_qposadr[j]])
            lo, hi = np.degrees(m.jnt_range[j])
            out[n] = round(min(v - lo, hi - v), 1)
        return out


def grip_forces(ctx, side, obj):
    """Contact forces (N) of one hand on obj this tick: {"palm", "thumb", "index", "middle", "ring", "little", "sum"}."""
    out = {"palm": FH.link_force(ctx, side, obj, palm=True)}
    for f in ("thumb",) + FINGERS4:
        out[f] = FH.link_force(ctx, side, obj, finger=f)
    out["sum"] = sum(out.values())
    return out


class SeatSqueeze(Skill):
    """Seat a handle the fingers already enclose on the palm, then over-close to a MEASURED squeeze (hand only).

    Position-servoed flexors reach their force caps only 0.4-0.6 rad past contact, so a fist closed "to contact"
    holds at a few percent of capacity. This skill ramps each digit's targets past contact along dirs[digit]
    ({joint: weight}, ToolFist.past_dirs) at `rate` rad/s until the hand's force on `obj` (palm + digits, low-pass
    filtered) reaches target_N, then holds it for hold_s (a digit resumes if the sum falls under 0.85 target_N).
    Phase 1 (seat): only the `seat_digits` (default the four fingers) ramp, until the PALM carries seat_N: the fingers
    draw the handle onto the palm before the thumb loads it. A digit stops ramping while its own force exceeds
    link_cap_N (comfort cap) or it is `past_max` rad past its start. efforts 1.0 are written every tick.
    Result: self.q (final hand command: put it in every later knot), self.F (forces), self.past {digit: rad},
    self.ok (target reached). on_done(skill, ctx) is called once at the end."""
    name = "seat_squeeze"

    def __init__(self, side, obj, q_start, dirs, *, target_N=90.0, seat_N=10.0, link_cap_N=45.0, thumb_cap_N=30.0, past_max=0.9,
                 rate=0.8, hold_s=0.3, seat_digits=FINGERS4, seat_timeout_s=1.5, timeout_s=6.0, tau_f=0.05, on_done=None, name=None, caps=None):
        self.caps = dict(caps or {})                                    # per-digit force caps (N), e.g. {"index": 15} keeps the index light
        self.side, self.obj, self.q0, self.dirs = side, obj, dict(q_start), {k: dict(v) for k, v in dirs.items()}
        self.target, self.seat_N, self.cap, self.thumb_cap = float(target_N), float(seat_N), float(link_cap_N), float(thumb_cap_N)
        self.past_max, self.rate, self.hold_s = float(past_max), float(rate), float(hold_s)
        self.seat_digits, self.seat_timeout_s, self.timeout_s, self.tau_f = tuple(seat_digits), float(seat_timeout_s), float(timeout_s), float(tau_f)
        self.on_done = on_done
        self.claims = (f"{side}_hand",)
        if name:
            self.name = name

    def start(self, ctx):
        q0 = self.q0(ctx) if callable(self.q0) else self.q0
        self.q0 = {**q0, **commanded(ctx, list(q0))}                    # ramp from the present command
        self.q = dict(self.q0)
        self.past = {d: 0.0 for d in self.dirs}
        self.F, self.t0, self.t_ok, self.seated, self.ok, self._fin = None, ctx.t, None, False, False, False
        self.t_expected_end = ctx.t + 2.0
        ctx.mark(skill=self.name, event="start")

    def _finish(self, ctx, why):
        if not self._fin:
            self._fin = True
            ctx.mark(skill=self.name, event=why, sum_N=round(self.F["sum"], 1), palm_N=round(self.F["palm"], 1),
                     past={d: round(v, 2) for d, v in self.past.items()})
            if self.on_done is not None:
                self.on_done(self, ctx)
        return Status.DONE

    def step(self, ctx):
        f = grip_forces(ctx, self.side, self.obj)
        a = 1.0 if self.F is None else min(1.0, ctx.dt / max(self.tau_f, ctx.dt))
        self.F = f if self.F is None else {k: self.F[k] + a * (f[k] - self.F[k]) for k in f}
        F, t = self.F, ctx.t - self.t0
        if not self.seated and (F["palm"] >= self.seat_N or t >= self.seat_timeout_s):
            self.seated = True
            ctx.mark(skill=self.name, event="seated" if F["palm"] >= self.seat_N else "seat_timeout", palm_N=round(F["palm"], 1))
        active = self.seat_digits if not self.seated else tuple(self.dirs)
        moving = False
        if F["sum"] < (self.target if self.t_ok is None else 0.85 * self.target):
            self.t_ok = None
            for d in active:
                cap = self.caps.get(d, self.thumb_cap if d == "thumb" else self.cap)
                if d in self.dirs and F[d] < cap and self.past[d] < self.past_max:
                    self.past[d] = min(self.past_max, self.past[d] + self.rate * ctx.dt)
                    moving = True
        elif self.t_ok is None:
            self.t_ok, self.ok = ctx.t, True
        for d, w in self.dirs.items():
            for j, wj in w.items():
                self.q[j] = self.q0.get(j, 0.0) + wj * self.past[d]
        write(ctx, self.q)
        for d in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{d}", 1.0)
        if self.t_ok is not None and ctx.t - self.t_ok >= self.hold_s:
            return self._finish(ctx, "squeezed")
        if self.seated and not moving and self.t_ok is None:
            return self._finish(ctx, "saturated")                     # every digit capped / at past_max, target not reached
        if t >= self.timeout_s:
            return self._finish(ctx, "timeout")
        return Status.RUNNING


def torque_budget(ctx, side, obj, hc, axis, tip=(1.0, 0.0, 0.0), loads=()):
    """Diagnostic: where a held tool's load torque goes this tick. Moments (N m) about the handle centre `hc` (tool frame) along `axis`
    (tool frame; for a blade-down load use the blade plane's normal) of the NORMAL contact forces of each digit / the palm on `obj`, and of
    the contacts with the bodies in `loads` (e.g. the anvil / food). The rest, -(hand normals + load), is what skin FRICTION carries
    (plus ~0.1 N m of weight): {"palm", "thumb", ..., "hand_n", "load", "friction"}. A grip whose "friction" share is most of "load" creeps."""
    o = ctx.scene.obj(obj)
    R, p = np.asarray(o.R, float), np.asarray(o.pos, float)
    hc, axis, tip = np.asarray(hc, float), unit(np.asarray(axis, float)), unit(np.asarray(tip, float))
    S = FH.SIDE_NAME[side] + "Hand"
    fn = {"Thumb": "thumb", "Index": "index", "Middle": "middle", "Ring": "ring", "Pinky": "little"}
    out = {k: 0.0 for k in ("palm", "thumb") + FINGERS4 + ("load",)}
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b != obj or "point" not in c or not (a.startswith(S) or a in loads):
                continue
            pl = R.T @ (np.asarray(c["point"], float) - p) - hc
            n = R.T @ np.asarray(c["normal"], float)
            inward = (pl @ tip) * tip - pl                       # toward the tool's long axis: the force on the tool points into it
            if n @ inward < 0:
                n = -n
            mom = float(np.cross(pl, float(c["force"]) * n) @ axis)
            key = "load" if a in loads else next((v for k, v in fn.items() if a.startswith(S + k)), "palm")
            out[key] += mom
    out["hand_n"] = sum(out[k] for k in ("palm", "thumb") + FINGERS4)
    out["friction"] = -(out["hand_n"] + out["load"])
    return {k: round(v, 3) for k, v in out.items()}
