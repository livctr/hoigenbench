"""doorswing: standing pull of a hinged door by its handle bar past a self-close zone, balance-aware (2026-11-21,
from a milk_to_fridge dev plan's carry and release path). Opt-in, plan-local. Reads only info / obs / ctx.kin; no
simulator state, no hooks, no welds.

Pieces (all validated inside milk_to_fridge's dev plan at the official stance; stance kept, contact only, audit OK):
- Door: the hinge from the constants (pivot, cam, friction, leaf inertia), door-fixed points at an angle, the arc
  tangent, the coast prediction, and the door frame (s along the leaf from the hinge, n out of the OUTER face).
- grip_roll: the bar wrap's world azimuth / tilt rolled with the door angle (az -60 / tilt 20 at the breakaway,
  az -30 / tilt 40 from 16 deg: the plan-time IK then solves 10-28 deg with the trunk).
- NetGuard: hinge.ContactGuard on the hand's NET force along an axis.
- CatchLean: anticipatory lean back while the fingers close (APA, 15 mm), held until the seal breaks; at the breakaway the
  lean command jumps to where the pull carried the COM (lean += com - ref) and decays (minimum jerk). Without it the
  stance controller snaps the COM back and overshoots behind the heels (step_back 0.8 s after the breakaway).
- trunk_box / shrink_box: ABSOLUTE trunk bounds for ArmDriver.trunk_bounds. kin.solve's trunk_limit_deg is relative to
  each solve's start, so in a per-tick IK it creeps (milk_to_fridge: lat 27 / rot -37 deg summed, the head on the door).
- DoorFramePath: a wrist path through waypoints given in the door frame as measured at its start (Catmull-Rom, one
  minimum-jerk time scaling over the arc length, the hand turned to a target orientation, front-loaded).

Known limit: at milk_to_fridge's official stance the hand / arm cannot pass the free edge beside the hip without
pushing the door shut unless the door stands at >= ~32 deg (the body's right side is only 9-14 cm outside the free
edge's arc).

    from _lib import doorswing as DS
    door = DS.Door.of(ctx, "fridge_door")
    lean = DS.CatchLean(lean_back=0.015)       # lean.step(ctx, phase, moved, u) each tick of the pull
    path = DS.DoorFramePath(door, q_now, p0, R0, [(ds, dn, dz, "rel"), (s, n, z), ...], p_end, R_end, T=2.4, t0=ctx.t)
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills import standing as SS
from hoigenbench.skills.hinge import ContactGuard

TRUNK_J = ("Spine1_flex", "Spine1_lat", "Spine1_rot", "Spine2_flex", "Spine2_lat", "Spine2_rot",
           "Chest_flex", "Chest_lat", "Chest_rot")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def door_q(ctx, name):
    """Door angle (rad) as the task logs it (obs extra <name>_q, + = open)."""
    return float(ctx.obs["extra"].get(f"{name}_q", 0.0))


class Door:
    """A hinged door from its constants entry: pivot, door-fixed points, arc tangent, coast end, door frame."""

    def __init__(self, c, q0, p_handle, R_handle, name="door"):
        self.c, self.name = c, name
        self.piv = np.asarray(c["joint"]["pivot_world"], float)
        self.q0 = float(q0)
        self.p0 = self.piv + Rz(-self.q0) @ (np.asarray(p_handle, float) - self.piv)   # handle root at q = 0
        self.up = unit(np.asarray(R_handle, float)[:, 2])
        self.sx = float(c.get("door_x_sign", -1.0))                                    # leaf direction from the hinge

    @classmethod
    def of(cls, ctx, name):
        i = ctx.info["object_names"].index(name)
        return cls(ctx.info["constants"]["objects"][name], door_q(ctx, name), ctx.obs["obj_pos"][i],
                   quat_R(ctx.obs["obj_quat"][i]), name)

    def at(self, p0, q):
        """World point of the door-fixed point p0 (given at q = 0) with the door at q (rad)."""
        return self.piv + Rz(q) @ (np.asarray(p0, float) - self.piv)

    def tangent(self, q):
        r = self.at(self.p0, q) - self.piv
        return unit(np.cross([0.0, 0.0, 1.0], r))

    def frame(self, q):
        """(e_s, e_n): along the leaf from the hinge toward the free edge, and the outer-face normal, at angle q (a door
        opening toward the person with its hinge on the right: e_s = (-cos q, -sin q), e_n = (sin q, -cos q))."""
        es = np.array([self.sx * math.cos(q), self.sx * math.sin(q), 0.0])
        en = np.array([-self.sx * math.sin(q), self.sx * math.cos(q), 0.0])
        return es, en

    def world(self, s, n, z, q):
        es, en = self.frame(q)
        return np.array([self.piv[0], self.piv[1], 0.0]) + s * es + n * en + np.array([0.0, 0.0, z])

    def sn(self, p, q):
        es, en = self.frame(q)
        d = np.asarray(p, float) - self.piv
        return float(d @ es), float(d @ en)

    def coast_end(self, q, w):
        """Angle (rad) where the leaf stops if let go at q with speed w (rad/s): friction, damping, triangle cam."""
        c = self.c
        I = float(c["moving"]["mass"]) * (float(c["door_width"]) ** 2 + float(c["door_thickness"]) ** 2) / 3.0
        fc, cd = float(c["joint"]["frictionloss"]), float(c["joint"]["damping"])
        sc = (c.get("model") or {}).get("self_close") or {}
        tp, qp, qe = float(sc.get("tau_peak", 0.0)), float(sc.get("q_peak", 1.0)), float(sc.get("q_end", 1.0))
        h = 0.002
        for _ in range(3000):
            if w <= 0.0:
                break
            cam = 0.0 if q >= qe else tp * (q / qp if q <= qp else (qe - q) / (qe - qp))
            w -= h * (fc + cd * w + cam) / I
            q += h * max(w, 0.0)
        return q


def grip_roll(q, az0=-60.0, tilt0=20.0, az1=-30.0, tilt1=40.0, qb0=6.0, qb1=16.0):
    """(az, tilt) deg of a bar wrap rolled with the door angle q (rad), minimum jerk between qb0 and qb1 deg."""
    u = M.minjerk(min(1.0, max(0.0, (math.degrees(q) - qb0) / max(qb1 - qb0, 1e-6))))
    return az0 + u * (az1 - az0), tilt0 + u * (tilt1 - tilt0)


class NetGuard(ContactGuard):
    """hinge.ContactGuard (force cap + stance margin) on the hand's NET contact force on the door along axis_fn(ctx)."""

    def __init__(self, side, parts, axis_fn, **kw):
        super().__init__(side, parts, **kw)
        self.axis_fn = axis_fn
        self.net_vec = np.zeros(3)

    def net(self, ctx):
        pre, f = ("RightHand" if self.side == "R" else "LeftHand"), np.zeros(3)
        for c in ctx.obs["contacts"]:
            if c["a"].startswith(pre) and c["b"] in self.parts:
                f += c["force"] * np.asarray(c["normal"], float)
            elif c["b"].startswith(pre) and c["a"] in self.parts:
                f -= c["force"] * np.asarray(c["normal"], float)
        self.net_vec = f
        return float(f @ self.axis_fn(ctx))

    def update(self, ctx):
        from hoigenbench.skills.hinge import stance_margin
        self.F = abs(self.net(ctx))
        self.peak = max(self.peak, self.F)
        sf = 1.0 if self.F <= self.f_cap else (0.0 if self.F <= self.f_hard else
                                                 -min(1.0, (self.F - self.f_hard) / max(self.f_hard, 1e-6)))
        m = stance_margin(ctx)
        self.margin = m
        if m is None or m >= self.m_soft:
            sm = 1.0
        elif m >= self.m_hard:
            sm = (m - self.m_hard) / max(self.m_soft - self.m_hard, 1e-6)
        else:
            sm = -min(1.0, (self.m_hard - m) / max(self.m_hard, 1e-6))
        if m is not None:
            self.min_margin = m if self.min_margin is None else min(self.min_margin, m)
        self.scale = min(sf, sm)
        self.n_hold += int(self.scale < 1.0)
        return self.scale


class CatchLean:
    """APA lean back + lean catch at the seal's breakaway. The skill that pulls claims "legs" and calls
    step(ctx, phase, moved, u, t_close) every tick: phase "in" (no lean), "close" (ramps to -lean_back over t_close),
    "pull" before the breakaway (held), anything after the breakaway (moved=True): catch then minimum-jerk decay."""

    def __init__(self, lean_back=0.015, cap=0.045, catch=True, k=1.0, t_decay=1.6):
        self.lean_back, self.cap, self.catch, self.k, self.t_decay = lean_back, cap, catch, k, t_decay
        self.lean, self.t_bk, self.lean_bk, self.com0 = 0.0, None, 0.0, None

    def step(self, ctx, phase, moved, u, t_close=0.775):
        ex = ctx.obs["extra"]
        if self.com0 is None:
            self.com0 = float(np.ravel(ex.get("stance_com", [0.0]))[0])
        if phase == "in":
            self.lean = 0.0
        elif phase == "close":
            self.lean = -self.lean_back * M.minjerk(min(1.0, u / t_close))
        elif phase == "pull" and not moved:
            self.lean = -self.lean_back
        else:
            if self.t_bk is None:
                self.t_bk = ctx.t
                c = float(np.ravel(ex.get("stance_com", [self.com0]))[0])
                r = float(np.ravel(ex.get("stance_ref", [c]))[0])
                self.lean_bk = (min(self.cap, max(-self.lean_back, self.lean + self.k * (c - r))) if self.catch
                                else self.lean)
                ctx.mark(skill="catch_lean", event="lean_catch", com_mm=round(1e3 * (c - self.com0), 1),
                         lean_mm=round(1e3 * self.lean_bk, 1))
            self.lean = self.lean_bk * (1.0 - M.minjerk(min(1.0, (ctx.t - self.t_bk) / self.t_decay)))
        for n, v in SS.lean_targets(ctx, self.lean).items():
            ctx.cmd.set(n, v)
        return self.lean


def init_targets(ctx, names):
    init = ctx.info["init_targets"]
    return {n: float(init[n] if isinstance(init, dict) else init[ctx.cmd.index[n]]) for n in names}


def trunk_box(ctx, rot=(-12.0, 4.0), lat=(-3.0, 3.0), flex=(-3.0, 3.0)):
    """Absolute per-joint trunk bounds (rad) around the start posture, for ArmDriver.trunk_bounds (deg per segment;
    rot - = toward the right)."""
    q0 = init_targets(ctx, TRUNK_J)
    rng = {"rot": rot, "lat": lat, "flex": flex}
    return {n: (q + math.radians(rng[n.split("_")[-1]][0]), q + math.radians(rng[n.split("_")[-1]][1]))
            for n, q in q0.items()}


def box_from_here(ctx, commanded_fn, pad_deg=0.5):
    """Bounds spanning the trunk's commanded posture now and the start posture (then shrink_box returns it)."""
    q0, cur = init_targets(ctx, TRUNK_J), commanded_fn(ctx, list(TRUNK_J))
    p = math.radians(pad_deg)
    return {n: (min(cur[n], q0[n]) - p, max(cur[n], q0[n]) + p) for n in TRUNK_J}


def shrink_box(ctx, box, w, pad_deg=0.5):
    """box blended toward start +- pad (w 0 -> 1): the per-tick IK must bring the trunk back while it tracks the hand."""
    q0, p = init_targets(ctx, TRUNK_J), math.radians(pad_deg)
    return {n: (lo + w * (q0[n] - p - lo), hi + w * (q0[n] + p - hi)) for n, (lo, hi) in box.items()}


class DoorFramePath:
    """Wrist path from (p0, R0) through waypoints in the door frame at angle q, ending at (p_end, R_end).
    A waypoint is (s, n, z) absolute, or (ds, dn, dz, "rel") relative to the start's (s, n, z). pose(t) -> (p, R)."""

    def __init__(self, door, q, p0, R0, wps, p_end, R_end, T=2.4, t0=0.0, rot_k=2.0):
        from scipy.spatial.transform import Rotation as Rot, Slerp
        p0 = np.asarray(p0, float)
        s0, n0 = door.sn(p0, q)
        pts = [p0]
        for w in wps:
            if len(w) == 4 and w[3] == "rel":
                pts.append(door.world(s0 + w[0], n0 + w[1], p0[2] + w[2], q))
            else:
                pts.append(door.world(w[0], w[1], w[2], q))
        pts.append(np.asarray(p_end, float))
        P = np.array(pts)
        ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        samp = []
        for i in range(1, len(ext) - 2):
            a, b, c, d = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
            for tt in np.linspace(0.0, 1.0, 40, endpoint=False):
                samp.append(0.5 * (2 * b + (-a + c) * tt + (2 * a - 5 * b + 4 * c - d) * tt ** 2
                                   + (-a + 3 * b - 3 * c + d) * tt ** 3))
        samp.append(P[-1])
        S = np.array(samp)
        L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
        self.S, self.Ln, self.length = S, L / max(L[-1], 1e-9), float(L[-1])
        self.pts, self.T, self.t0, self.rot_k = P, float(T), float(t0), float(rot_k)
        self.slerp = Slerp([0.0, 1.0], Rot.from_matrix([np.asarray(R0, float), np.asarray(R_end, float)]))

    def share(self, t):
        return min(1.0, max(0.0, (t - self.t0) / self.T))

    def pose(self, t):
        u = M.minjerk(self.share(t))
        p = np.array([np.interp(u, self.Ln, self.S[:, k]) for k in range(3)])
        return p, self.slerp([min(1.0, self.rot_k * u)]).as_matrix()[0]
