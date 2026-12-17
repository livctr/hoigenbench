"""edgepinch: edge pinch of thin flat pieces (a plate's overhang, a card's flap, a rim); 2026-11-21.

Plan-local (NOT the core library); reads only info / obs / ctx.kin (no simulator state, hooks, welds).

    from _lib import edgepinch as EP
    eg = EP.EdgeGrip(ctx, "R", fingers=2)          # thumb pad on one face, index (+ middle ...) pads on the other
    P = eg.wrist(c, u, a, w)                       # wrist Pose: pinch centre c (world), u = thumb -> fingers (unit, the
                                                   # piece's normal: (0,0,-1) = thumb on top), a = approach direction
                                                   # (the way the fingers point onto the edge, normal to u), w aperture
    Step("grip", EP.PinchHold("R", eg, "papers", key="r_grip", F_goal=2.5), lane="R_hand")
        # closes the pads onto the piece (to first touch at v_close, then a force loop on the aperture), holds F_goal
        # until blackboard[key + "_open"] is set, then opens (minimum jerk) and ends. blackboard[key + "_held"] = True
        # once both sides carry load (use EP.held(key) as a `when` of the arm's next step).
    Step("carry", EP.CartPath("R", waypoints, T, point=fn, ...), lane="R")
        # the arm alone: the commanded wrist follows one blended Cartesian path (Hermite through the waypoints on a
        # minimum-jerk progress, no stop at a waypoint) by one damped Jacobian step per tick (kin.jacobian_step at the
        # commanded posture; wrist orientation held, or turned about an axis through `pivot`), with a slow integral
        # correction from a MEASURED point (`point(ctx)`: an object point from obs, default the measured wrist), so arm
        # sag (~1 cm on body v4) does not reach the piece. `until(ctx)` ends it early (e.g. a force).
    EP.obj_point(name, local)                      # ctx -> world position of a point fixed on an object (live obs pose)
    EP.set_key(key) / EP.held(key)                 # tiny skill / predicate for the blackboard hand-shake

Why this shape: a thin piece gives no faces to wrap, so the pads must come onto its edge from the side with the piece
between them (aperture open by pad thickness + margin), close to touch, and hold a small force. PinchShape
(_lib/pickplace) supplies the natural pad-opposed posture (thumb MCP / IP <= 0.5 rad) per aperture.

STATUS (2026-11-21): NOT yet shown to hold a piece.
  * Checked in a sim run (staple_papers): JointPath to the pre pose, then CartPath
    slides the open pinch onto the stack's overhanging edge and ends 1.0-1.3 mm from the IK goal (correction 3.5 mm):
    the closed-loop slide removes the arm sag. That run used pickplace's PinchShape with the old EdgeGrip default.
  * PinchHold started but never reported "touch" in that run (the chosen hand heading was a poor IK pose, 69 mm
    error on the stapler pose); its force loop is UNTESTED. CartPath's `turn`, set_key / held / released: untested.
  * FlatPinchShape: solved (finger joints 3-4 mm beyond the pads, thumb MCP 0.40 / IP 0.24 rad), but its wrist pose
    (metacarpals ~75 deg steep) was NOT reachable at the desk edge by the seated arm (IK error 87-228 mm): use
    EdgeGrip(flat=False) at a desk edge until that is solved; flat=True is the constructor default, pass it explicitly.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import ARM, Pose, rotvec
from hoigenbench.skills.reach import ArmDriver, commanded, grip_effort, hand_forces, write

from . import finehand as FH
from . import pickplace as PP

_FKEY = {"thumb": "Thumb", "index": "Index", "middle": "Middle", "ring": "Ring", "little": "Pinky"}


def obj_point(name, local):
    local = np.asarray(local, float)

    def fn(ctx):
        o = ctx.scene.obj(name)
        return np.asarray(o.pos, float) + np.asarray(o.R, float) @ local
    return fn


def held(key):
    return lambda ctx: bool(ctx.blackboard.get(key + "_held"))


def released(key):
    return lambda ctx: bool(ctx.blackboard.get(key + "_released"))


class set_key(Skill):
    """Sets blackboard[key] = True and ends (claims nothing)."""
    name = "set_key"
    claims = ()
    timeout_s = 1.0

    def __init__(self, key):
        self.key = key

    def start(self, ctx):
        ctx.blackboard[self.key] = True
        self.t_expected_end = ctx.t

    def step(self, ctx):
        return Status.DONE


class FlatPinchShape(PP.PinchShape):
    """PinchShape with the fingers kept SHALLOW behind the piece ("duck-bill" / intrinsic-plus pad pinch: MCP flexed,
    finger joints nearly straight), for a thin piece with little room behind it (a plate 18 mm over a desk). Same
    variables and natural thumb bounds as pickplace.PinchShape; an added cost on how far the finger joints (MCP .. distal,
    index and middle) lie beyond the finger pads along thumb -> fingers. PinchShape's hook-like posture (MCP 0.95, curl 0.93)
    put the DIP joint 35-40 mm under the plate; this one stays within about a finger's thickness. MCP may flex to
    1.45 rad (83 deg; the joint's range is 90)."""
    GRID = np.array([0.005, 0.012, 0.02, 0.03, 0.045, 0.06, 0.08])

    @classmethod
    def of(cls, ctx, side):
        key = f"ep_flatshape_{side}"
        if key not in ctx.blackboard:
            ctx.blackboard[key] = cls(ctx, side)
        return ctx.blackboard[key]

    def __init__(self, ctx, side):
        from scipy.optimize import minimize
        self.side, self.ctx = side, ctx
        self.q0 = np.asarray(ctx.obs["mj_qpos"], float).copy()
        lo, hi, x0 = PP._LO.copy(), PP._HI.copy(), PP._X0.copy()
        hi[5], x0[5], x0[6] = 1.45, 1.3, 0.2
        xs, prev = [], x0.copy()
        for w in self.GRID:
            def cost(x, w=w, prev=prev):
                T, F, tn, fn = self._fk(x)[:4]
                d = F - T
                n = float(np.linalg.norm(d))
                u = d / (n + 1e-9)
                dep = self._depth(u, F)
                return (400.0 * (n - w) ** 2 + 0.3 * (1 - tn @ u) + 0.3 * (1 + fn @ u) + 2000.0 * dep ** 2
                        + 0.02 * float(np.sum(((x - x0) / (hi - lo)) ** 2))
                        + 0.05 * float(np.sum(((x - prev) / (hi - lo)) ** 2)))
            r = minimize(cost, prev, bounds=list(zip(lo, hi)), method="L-BFGS-B", options={"maxiter": 200})
            xs.append(r.x)
            prev = r.x
        self.xs = np.array(xs)
        self.w_real = np.array([float(np.linalg.norm(self._fk(x)[1] - self._fk(x)[0])) for x in self.xs])
        self.depth = np.array([self._depth_x(x) for x in self.xs])
        ctx.kin.sync(self.q0)

    def _depth(self, u, F):
        """Max distance (m) of the index / middle joints beyond the finger pads along u (call right after _fk)."""
        k, s = self.ctx.kin, PP._SN[self.side]
        W = k.wrist(self.side)
        dep = 0.0
        for f in ("Index", "Middle"):
            for i in (1, 2, 3, 4):
                p = W.R.T @ (k.body_pose(f"{s}{f}{i}").p - W.p)
                dep = max(dep, float((p - F) @ u))
        return dep

    def frame(self, w):
        """(centre between the pads, unit thumb -> fingers, unit FINGER HEADING normal to it) in the wrist frame: here
        the approach axis is the way the index finger points (knuckle -> pad), not PinchShape's wrist -> centre direction."""
        x = self.x(w)
        T, F = self._fk(x)[:2]
        k, s = self.ctx.kin, PP._SN[self.side]
        W = k.wrist(self.side)
        kn = W.R.T @ (k.body_pose(s + "Index1").p - W.p)
        k.sync(self.q0)
        u = (F - T) / np.linalg.norm(F - T)
        a = F - kn
        a = a - (a @ u) * u
        return 0.5 * (T + F), u, a / np.linalg.norm(a)

    def _depth_x(self, x):
        T, F = self._fk(x)[:2]
        return self._depth((F - T) / np.linalg.norm(F - T), F)


class EdgeGrip:
    """Geometry of the pad pinch for an edge: wrist poses and hand postures per aperture. flat=True: FlatPinchShape
    (shallow fingers), else pickplace.PinchShape."""

    def __init__(self, ctx, side, fingers=2, flat=True):
        self.side, self.fingers = side, fingers
        self.shape = FlatPinchShape.of(ctx, side) if flat else PP.PinchShape.of(ctx, side)

    def q(self, w):
        return self.shape.q(w, self.fingers)

    def wrist(self, c, u, a, w, roll_deg=0.0) -> Pose:
        """Wrist pose with the pinch centre at c, thumb -> fingers along u, the hand coming along a (made normal to
        u); roll_deg turns the hand about u (the finger heading, e.g. to ease the arm)."""
        cl, ul, al = self.shape.frame(w)
        u = FH.unit(u)
        a = np.asarray(a, float) - float(np.dot(a, u)) * u
        a = FH.rot_about(u, math.radians(roll_deg)) @ FH.unit(a)
        A = np.stack([ul, al, np.cross(ul, al)], 1)
        B = np.stack([u, a, np.cross(u, a)], 1)
        R = B @ A.T
        return Pose(np.asarray(c, float) - R @ cl, R)


def side_forces(ctx, side, obj):
    """(thumb N, long fingers N, number of long fingers > 0.5 N) on obj this tick."""
    S = FH.SIDE_NAME[side] + "Hand"
    hf = hand_forces(ctx, side, obj)
    th = sum(v for k, v in hf.items() if k.startswith(S + "Thumb"))
    per = [sum(v for k, v in hf.items() if k.startswith(S + _FKEY[f])) for f in ("index", "middle", "ring", "little")]
    return th, float(sum(per)), int(sum(p > 0.5 for p in per))


class PinchHold(Skill):
    """Close the pad pinch on a thin piece and hold it (lane <side>_hand). Aperture w (m, PinchShape): from the current
    w_open down at v_close until both the thumb and the fingers touch (> F_touch), then
    dw/dt = -k (F_goal - min(thumb, fingers)) (PinchShape's loop gain), w kept in [w_min, w_open]. Ends after
    blackboard[key + "_open"]: the pads open to w_open over T_open (minimum jerk); sets key + "_released"."""
    name = "pinch_hold"

    def __init__(self, side, grip: EdgeGrip, obj, key, *, w_open=0.045, w_min=0.004, F_goal=2.5, F_touch=0.3,
                 v_close=0.06, k=2e-3, T_open=0.35, w_release=None, timeout_s=40.0, effort=None, e_rest=None):
        self.side, self.grip, self.obj, self.key = side, grip, obj, key
        # effort / e_rest (opt-in; None = inherit, 0.1 after an idle spell): grip effort of the pinching digits /
        # of the others, written every tick (_efforts; a subclass with its own step calls it)
        self.effort, self.e_rest = effort, e_rest
        self.w_open, self.w_min, self.F_goal, self.F_touch = w_open, w_min, F_goal, F_touch
        self.v_close, self.k, self.T_open = v_close, k, T_open
        self.w_release = w_release if w_release is not None else w_open
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s

    def start(self, ctx):
        self.w, self.phase, self.t_ok, self.t_rel = self.w_open, "close", None, None
        self.t_expected_end = ctx.t + 0.6
        ctx.mark(skill=self.name, event="start", w=self.w)

    def _efforts(self, ctx):
        grip_effort(ctx, self.side, self.effort, ("thumb", "index", "middle", "ring", "little")[:1 + int(getattr(self.grip, "fingers", 1))],
                    self.e_rest)

    def step(self, ctx):
        bb, dt = ctx.blackboard, ctx.dt
        self._efforts(ctx)
        th, fi, n = side_forces(ctx, self.side, self.obj)
        if self.phase != "open" and bb.get(self.key + "_open"):
            self.phase, self.t_rel, self.w_rel0 = "open", ctx.t, self.w
            ctx.mark(skill=self.name, event="open", w=round(self.w, 4), thumb=round(th, 2), fingers=round(fi, 2))
        if self.phase == "close":
            if th > self.F_touch and fi > self.F_touch:
                self.phase = "hold"
                ctx.mark(skill=self.name, event="touch", w=round(self.w, 4), thumb=round(th, 2), fingers=round(fi, 2))
            else:                                      # one side touching: slower, the piece is being moved
                v = self.v_close * (0.4 if (th > self.F_touch or fi > self.F_touch) else 1.0)
                self.w = max(self.w_min, self.w - v * dt)
        if self.phase == "hold":
            F = min(th, fi)
            self.w = float(np.clip(self.w - self.k * (self.F_goal - F) * dt, self.w_min, self.w_open))
            ok = F > 0.5 * self.F_goal and n >= min(2, self.grip.fingers)
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
            if self.t_ok is not None and ctx.t - self.t_ok >= 0.12 and not bb.get(self.key + "_held"):
                bb[self.key + "_held"] = True
                ctx.mark(skill=self.name, event="held", w=round(self.w, 4), thumb=round(th, 2), fingers=round(fi, 2))
        if self.phase == "open":
            u = M.minjerk(min(1.0, (ctx.t - self.t_rel) / self.T_open))
            self.w = self.w_rel0 + u * (self.w_release - self.w_rel0)
            write(ctx, self.grip.q(self.w))
            if u >= 1.0:
                bb[self.key + "_released"] = True
                return Status.DONE
            return Status.RUNNING
        write(ctx, self.grip.q(self.w))
        ctx.blackboard[self.key + "_w"] = self.w
        return Status.RUNNING


class CartPath(Skill):
    """The arm alone along one blended Cartesian path, closed on a measured point.

    waypoints(ctx) -> list of world positions for the TRACKED point (after its position at the start); the tracked
    point is `point(ctx)` (default: the measured wrist, FK of obs). The commanded wrist is moved by the same
    displacement (the hand holds the piece rigidly) plus an integral correction ki * (desired - measured) (clipped to
    corr_max), with a damped Jacobian step per tick at the commanded posture. Orientation: held, or turned by
    `turn` = (axis_world, angle_rad, pivot_world or callable) in step with the progress (the tracked waypoints must
    then already describe the turned path). `until(ctx)` ends it early; hold_s extra time at the end (correction on).
    """
    name = "cart_path"

    def __init__(self, side, waypoints, T, *, point=None, ki=4.0, corr_max=0.03, until=None, hold_s=0.0, turn=None,
                 trunk=False, stiff=None, dq_max=0.03, name=None, timeout_s=None, settle_tol=None, w_rot=0.5):
        self.side, self.wp_fn, self.T = side, waypoints, float(T)
        self.point, self.ki, self.corr_max, self.until = point, ki, corr_max, until
        self.hold_s, self.turn, self.stiff_, self.dq_max = float(hold_s), turn, stiff, dq_max
        self.settle_tol, self.w_rot = settle_tol, w_rot
        self.trunk = trunk
        self.claims = (f"{side}_arm",) + (("trunk",) if trunk else ())
        self.timeout_s = timeout_s if timeout_s is not None else self.T + self.hold_s + 4.0
        if name:
            self.name = name

    # -- kinematics on the private copy -------------------------------------------------------------------------
    def _fk_cmd(self, ctx):
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        k.set_commanded(ctx.cmd.targets)
        k.set_commanded(self.qc)
        k.mj.mj_kinematics(k.m, k.d)
        W = k.wrist(self.side)
        return np.asarray(W.p, float).copy(), np.asarray(W.R, float).copy()

    def _meas(self, ctx):
        if self.point is not None:
            return np.asarray(self.point(ctx), float)
        k = ctx.kin
        k.sync(ctx.obs["mj_qpos"])
        return np.asarray(k.wrist(self.side).p, float).copy()

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.names = [f"{self.side}_{j}" for j in ARM[2:]]
        self.qc = commanded(ctx, self.names)
        self.p0, self.R0 = self._fk_cmd(ctx)
        self.m0 = self._meas(ctx)
        wps = self.wp_fn(ctx) if callable(self.wp_fn) else self.wp_fn
        self.W = np.array([self.m0] + [np.asarray(w, float) for w in wps])
        seg = np.linalg.norm(np.diff(self.W, axis=0), axis=1) + 1e-6
        self.S = np.concatenate([[0.0], np.cumsum(seg) / seg.sum()])
        n = len(self.W)
        self.Mt = np.zeros_like(self.W)
        for i in range(1, n - 1):
            self.Mt[i] = (self.W[i + 1] - self.W[i - 1]) / max(self.S[i + 1] - self.S[i - 1], 1e-9)
        self.tau, self.corr, self.done_t = 0.0, np.zeros(3), None
        self.t_expected_end = ctx.t + self.T + self.hold_s
        ctx.mark(skill=self.name, event="start", p0=np.round(self.m0, 4).tolist(),
                 goal=np.round(self.W[-1], 4).tolist())

    def _path(self, s_):
        S, Q, Mt = self.S, self.W, self.Mt
        i = int(np.clip(np.searchsorted(S, s_, side="right") - 1, 0, len(S) - 2))
        h = S[i + 1] - S[i]
        t = float(np.clip((s_ - S[i]) / max(h, 1e-9), 0.0, 1.0))
        h00, h10 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t
        h01, h11 = -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
        return h00 * Q[i] + h10 * h * Mt[i] + h01 * Q[i + 1] + h11 * h * Mt[i + 1]

    def step(self, ctx):
        if ArmDriver.of(ctx, self.side).superseded(self):
            return Status.DONE
        self.tau = min(1.0, self.tau + ctx.dt / self.T)
        s = M.minjerk(self.tau)
        d = self._path(s)
        meas = self._meas(ctx)
        err = d - meas
        self.corr = self.corr + self.ki * ctx.dt * err
        nc = float(np.linalg.norm(self.corr))
        if nc > self.corr_max:
            self.corr *= self.corr_max / nc
        Rg = self.R0
        if self.turn is not None:                      # the wrist turns rigidly with the piece about the pivot
            axis, ang, pivot = self.turn
            Rt = FH.rot_about(axis, ang * s)
            pv = np.asarray(pivot(ctx) if callable(pivot) else pivot, float)
            goal = pv + Rt @ (self.p0 - pv) + (d - (pv + Rt @ (self.m0 - pv))) + self.corr
            Rg = Rt @ self.R0
        else:
            goal = self.p0 + (d - self.m0) + self.corr
        for _ in range(2):
            p, R = self._fk_cmd(ctx)
            dp = goal - p
            dR = rotvec(Rg @ R.T)
            if float(np.linalg.norm(dp)) < 1e-4 and float(np.linalg.norm(dR)) < 1e-3:
                break
            dq = ctx.kin.jacobian_step(self.side, dp, dR, joints=self.names, w_rot=self.w_rot)
            for n_, v in dq.items():
                self.qc[n_] += float(np.clip(v, -self.dq_max, self.dq_max))
        ctx.kin.sync(ctx.obs["mj_qpos"])
        write(ctx, self.qc)
        if self.stiff_ is not None:
            ctx.cmd.stiff(f"{self.side}_arm", self.stiff_)
        if self.until is not None and self.until(ctx):
            ctx.mark(skill=self.name, event="until", tau=round(self.tau, 3), err_mm=np.round(err * 1e3, 1).tolist())
            return Status.DONE
        if self.tau >= 1.0:
            if self.done_t is None:
                self.done_t = ctx.t
            settled = self.settle_tol is None or float(np.linalg.norm(err)) <= self.settle_tol
            if ctx.t - self.done_t >= self.hold_s and (settled or ctx.t - self.done_t >= self.hold_s + 1.0):
                ctx.mark(skill=self.name, event="done", err_mm=np.round(err * 1e3, 1).tolist(),
                         corr_mm=np.round(self.corr * 1e3, 1).tolist())
                return Status.DONE
        return Status.RUNNING


def arm_only(ctx, side, q, trunk=False):
    """The arm (and trunk) entries of a posture dict (for FH.JointPath knots with claims = arm only)."""
    names = set(FH.arm_names(ctx.info, side, trunk))
    return {k: v for k, v in q.items() if k in names}
