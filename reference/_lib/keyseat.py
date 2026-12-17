"""Firm key-pinch SEAT / HOLD / PULL on a small or thin part (2026-12-08): a foil tab, a plug body, a card.

Why (measured): the two-pad tip pinch on the yogurt foil tab lost the tab at ~5 N of pull
although the pads read 12-16 N, because the pads press 31 deg off the tab's normal: 35-63 % of each contact's friction
cone (foil mu 0.7) is used up by the squeeze itself. A key (lateral) pinch presses ALONG the normal: the index's middle
phalanx is a fixed anvil (keypinch.KeyShape: its posture never changes with the aperture) and only the thumb moves, by
flexion, straight onto it. So there is ONE force integrator (the thumb), the index is held in place by the ARM (wrist
servo on the measured wrist), and a pull is a wrist displacement added to the seat pose while the thumb servo runs on.

    from _lib import keypinch as KP, keyseat as KS
    ks = KP.KeyShape.of(ctx, "R")                                # couple 0: the thumb pad opposite the index contact
    face = lambda ctx: (c_w, u_w, tip_w)                         # pinch point (mid-thickness), unit normal thumb -> index,
                                                                 #   direction the index phalanx points (toward its tip)
    SP.Move("reach", "R", goals=lambda c: [KS.poses(c, ks, face(c), t)["pre"]], hand_q=lambda c: ks.q(t + 0.014))
    Step("seat", KS.KeySeat("R", ks, "k", face, t=0.001, entities=("lid",), F_goal=10.0, motion=fn), lane="R")
      blackboard: k_held (set after the thumb force held >= 0.6 F_goal for 0.12 s), k_F (thumb N, index N), k_slip_mm (the
      part's pinch point drift in the wrist frame since held), k_lost (why), k_open -> opens, k_released.
      motion(ctx, t_held) -> (dp_world, R_rel or None): wrist displacement / rotation relative to the seat pose (a pull,
      a carry); None = hold still. entities: the contact-log names of the part (a yogurt tab reports as `lid`).
The part enters between the open thumb and the index from the FINGERTIP side (the hand travels along tip_w with the
index `clear` off its face), then the arm lays the index's side on the face and the thumb closes.
Opt-in: nothing uses this file unless a plan imports it.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose
from hoigenbench.skills.reach import write

from . import padpinch as PD

_SN = {"R": "RightHand", "L": "LeftHand"}


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def poses(ctx, ks, face, t, *, clear=0.005, drop=0.035, lever=0.0, pad_true=False):
    """{"seat", "down", "pre"} wrist Poses for the face (c, u, tip): seat = the pinch point at c with the index's side on
    the face; down = index `clear` off the face; pre = down, `drop` m back along the phalanx (the part not yet between the
    digits). The roll axis' sign is the one that makes the phalanx point along tip."""
    c, u, tip = (np.asarray(v, float) for v in face)
    u = _unit(u)
    best = None
    for sg in (1.0, -1.0):
        a = sg * _unit(np.cross(tip, u))
        P = ks.wrist(c, u, a, t, lever=lever)
        l_w = P.R @ ks.line(t)
        if best is None or float(l_w @ tip) > best[0]:
            best = (float(l_w @ tip), P, l_w, a)
    _, P, l_w, a = best
    if pad_true:
        # A RIGID flat part (a card) settles on the thumb PAD's plane (9 spheres) and only on a line of the index (a cylinder), so it
        # ends up turned about the phalanx by the pad normal's offset from the pinch axis (13 deg at 1 mm: 8-20 deg of card tilt,
        # bench c). Seat the hand turned by that angle about the phalanx, through the pinch point: the pad is then flat on the part.
        g = ks._geo(ks.x(t))
        ks.ctx.kin.sync(ks.q0)
        l_l, u_l = _unit(g["l"]), _unit(g["u"])
        tn = np.asarray(g["tn"], float) - (np.asarray(g["tn"], float) @ l_l) * l_l
        phi = math.atan2(float(np.cross(u_l, tn) @ l_l), float(u_l @ tn))          # pad normal's angle from u about the phalanx
        Q = _rot(l_w, -phi)
        P = Pose(c + Q @ (P.p - c), Q @ P.R)
    mk = lambda d: Pose(P.p + d, P.R)                                   # noqa: E731
    return {"seat": P, "down": mk(u * clear), "pre": mk(u * clear - l_w * drop), "line": l_w, "roll": a, "u": u}


def digit_forces(ctx, side, entities):
    """(thumb N, index N, other hand links N) on the entities this tick (contact-log links; no pad entities exist)."""
    S = _SN[side]
    th = ix = ot = 0.0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b in entities and a.startswith(S):
                f = float(c["force"])
                if a.startswith(S + "Thumb"):
                    th += f
                elif a.startswith(S + "Index"):
                    ix += f
                else:
                    ot += f
    return th, ix, ot


class KeySeat(Skill):
    """Seat a key pinch on a part and hold it: see the module doc. Phases: down (pre -> index `clear` off the face, at the
    pinch height) -> in (index side onto the MEASURED face; ends on touch or arrival) -> close (thumb from w_open at
    v_close until it loads) -> hold (dw/dt = -k (F_goal - F_thumb); the arm keeps the wrist on seat pose + motion()) ->
    open (blackboard key_open). FAILED with key_lost = "no_touch" / "lost" / "slip"."""
    name = "key_seat"

    def __init__(self, side, shape, key, face_fn, *, t, entities, F_goal=10.0, F_touch=0.4, w_open=None, clear=0.005,
                 drop=0.035, lever=0.0, T_down=0.6, T_in=0.4, v_close=0.03, k=1.2e-3, deep=0.012, motion=None, hold_s=None,
                 slip_mm=6.0, effort=1.0, e_rest=0.3, T_open=0.35, track_in=True, arm_kw=None, timeout_s=60.0, pad_true=False):
        self.pad_true = bool(pad_true)
        self.side, self.ks, self.key, self.face_fn, self.t = side, shape, key, face_fn, float(t)
        self.entities = tuple(entities)
        self.F_goal, self.F_touch = float(F_goal), float(F_touch)
        self.w_open = self.t + 0.014 if w_open is None else float(w_open)
        self.deep = float(deep)
        self.clear, self.drop, self.lever = float(clear), float(drop), float(lever)
        self.T_down, self.T_in, self.v_close, self.k = float(T_down), float(T_in), float(v_close), float(k)
        self.motion, self.hold_s, self.slip_mm = motion, hold_s, float(slip_mm)
        self.effort, self.e_rest, self.T_open, self.track_in = float(effort), float(e_rest), float(T_open), bool(track_in)
        self.arm = PD._Arm(side, **(arm_kw or {}))
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = float(timeout_s)

    # ---- helpers ------------------------------------------------------------------------------------------------------
    def _poses(self, ctx):
        return poses(ctx, self.ks, self.face_fn(ctx), self.t, clear=self.clear, drop=self.drop, lever=self.lever, pad_true=self.pad_true)

    def _efforts(self, ctx):
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", self.effort if f in ("thumb", "index") else self.e_rest)

    def _local(self, ctx):
        """The part's pinch point in the measured wrist frame (slip read-out)."""
        c = np.asarray(self.face_fn(ctx)[0], float)
        p, R = self.arm.meas(ctx)
        return R.T @ (c - p)

    def start(self, ctx):
        if callable(self.ks) and not hasattr(self.ks, "wrist"):            # shape(ctx) -> KeyShape (built at run time)
            self.ks = self.ks(ctx)
        self.w_min = max(self.t - self.deep, -self.ks.W_SQUEEZE)
        self.arm.start(ctx)
        self.P = self._poses(ctx)
        self.W0 = self.arm.meas(ctx)
        self.phase, self.t0, self.w, self.n_tick = "down", ctx.t, self.w_open, 0
        self.t_ok = self.t_held = self.t_lost = None
        self.c0 = None
        self.slip = 0.0
        self.t_expected_end = ctx.t + self.T_down + self.T_in + 1.0 + (self.hold_s or 0.0)
        ctx.mark(skill=self.name, event="start", w=self.w)

    def _to(self, ctx, phase):
        self.phase, self.t0 = phase, ctx.t
        ctx.mark(skill=self.name, event=phase, w=round(self.w, 4))

    def step(self, ctx):
        bb, key = ctx.blackboard, self.key
        self._efforts(ctx)
        th, ix, ot = digit_forces(ctx, self.side, self.entities)
        bb[key + "_F"] = (th, ix, ot)
        ph = self.phase
        if ph != "open" and bb.get(key + "_open"):
            self.w_rel0 = self.w
            self._to(ctx, "open")
            ph = "open"
        if ph == "down":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_down))
            self.n_tick += 1
            if self.track_in and self.n_tick % 4 == 0:                   # a part that is still moving (the other hand settling on it)
                self.P = self._poses(ctx)
            self.arm.go(ctx, self.W0[0] + u * (self.P["down"].p - self.W0[0]), self.P["down"].R)
            if u >= 1.0:
                if self.track_in:
                    self.P = self._poses(ctx)                            # the part as it stands now
                self.Wd = self.arm.meas(ctx)
                self._to(ctx, "in")
        elif ph == "in":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_in))
            self.n_tick += 1
            if self.track_in and self.n_tick % 4 == 0 and th + ix + ot < self.F_touch:
                self.P = self._poses(ctx)                                # until the hand touches the part: seat on where it is
            self.arm.go(ctx, self.Wd[0] + u * (self.P["seat"].p - self.Wd[0]), self.P["seat"].R)
            if u >= 1.0 or ix > self.F_touch:
                self.Ws = (self.P["seat"].p.copy(), self.P["seat"].R)
                self._to(ctx, "close")
        elif ph == "close":
            self.n_tick += 1
            if self.track_in and self.n_tick % 4 == 0 and th + ix + ot < self.F_touch and self.w > self.t + 0.004:
                self.P = self._poses(ctx)
                self.Ws = (self.P["seat"].p.copy(), self.P["seat"].R)
            self.arm.go(ctx, *self.Ws)
            self.w = max(self.w_min, self.w - self.v_close * ctx.dt)
            if th > self.F_touch:
                self._to(ctx, "hold")
            elif self.w <= self.w_min + 1e-6 and ctx.t - self.t0 > 1.5:
                bb[key + "_lost"] = "no_touch"
                return Status.FAILED
        elif ph == "hold":
            self.w = float(np.clip(self.w - self.k * (self.F_goal - th) * ctx.dt, self.w_min, self.w_open))
            ok = th > 0.6 * self.F_goal
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
            if self.t_held is None and self.t_ok is not None and ctx.t - self.t_ok >= 0.12:
                self.t_held, self.c0 = ctx.t, self._local(ctx)
                bb[key + "_held"] = True
                bb[key + "_Ws"] = (self.Ws[0].copy(), np.asarray(self.Ws[1], float).copy())     # seat wrist pose (world)
                bb[key + "_c"] = np.asarray(self.face_fn(ctx)[0], float).copy()                 # pinch point at the seat (world)
                ctx.mark(skill=self.name, event="held", w=round(self.w, 4), thumb=round(th, 2), index=round(ix, 2))
            p, R = self.Ws
            if self.t_held is not None:
                if self.motion is not None:
                    mv = self.motion(ctx, ctx.t - self.t_held)
                    if mv is not None:
                        p = p + np.asarray(mv[0], float)
                        R = R if mv[1] is None else np.asarray(mv[1], float) @ R
                self.slip = 1e3 * float(np.linalg.norm(self._local(ctx) - self.c0))
                bb[key + "_slip_mm"] = self.slip
                self.t_lost = (self.t_lost if self.t_lost is not None else ctx.t) if th < self.F_touch else None
                why = "lost" if (self.t_lost is not None and ctx.t - self.t_lost > 0.2) else ("slip" if self.slip > self.slip_mm else None)
                if why:
                    bb[key + "_lost"] = why
                    ctx.mark(skill=self.name, event=why, slip_mm=round(self.slip, 1))
                    return Status.FAILED
                if (self.hold_s is not None and ctx.t - self.t_held >= self.hold_s) or bb.get(key + "_done"):
                    bb[key + "_hold_done"] = True
                    return Status.DONE
            self.arm.go(ctx, p, R)
        if ph == "open":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_open))
            self.w = self.w_rel0 + u * (self.w_open - self.w_rel0)
            write(ctx, self.ks.q(self.w))
            if u >= 1.0:
                bb[key + "_released"] = True
                return Status.DONE
            return Status.RUNNING
        write(ctx, self.ks.q(self.w))
        bb[key + "_w"] = self.w
        return Status.RUNNING


class Leveler:
    """Closed-loop levelling of a part held in a key pinch (a card tilts 8-20 deg about the index's line when it leaves its support: the
    thumb pad is not exactly over the phalanx's line). Each tick: R = step(n_meas, n_want, dt) turns the hand so the part's measured
    normal goes to n_want (rate k per s, total <= max_deg); use it in a KeySeat motion() as
        dp, R_rel = d + KS.about(bb["k_Ws"][0], bb["k_c"] + d, R), R        (the turn is about the pinch point, not the wrist)."""

    def __init__(self, k=3.0, max_deg=35.0):
        self.k, self.max, self.R = float(k), math.radians(max_deg), np.eye(3)

    def step(self, n_meas, n_want, dt):
        e = np.cross(_unit(n_meas), _unit(n_want))
        s = float(np.linalg.norm(e))
        if s > 1e-5:
            dR = _rot(e / s, self.k * math.asin(min(1.0, s)) * dt)
            R = dR @ self.R
            if math.acos(float(np.clip((np.trace(R) - 1) / 2, -1, 1))) <= self.max:
                self.R = R
        return self.R


def _rot(a, th):
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def about(p_wrist, c, R_rel):
    """Wrist displacement that makes a hand rotation R_rel turn about the world point c instead of the wrist origin."""
    v = np.asarray(p_wrist, float) - np.asarray(c, float)
    return np.asarray(R_rel, float) @ v - v


# ---- whole-hand hold of a small container: the flat hand pressed on its top by the ARM (force servo) ----------------------
def hand_force(ctx, side, entities):
    """Sum of this hand's contact forces on the entities (N) and the number of hand links touching."""
    S = _SN[side]
    F, n = 0.0, 0
    for c in ctx.obs["contacts"]:
        for a, b in ((c["a"], c["b"]), (c["b"], c["a"])):
            if b in entities and a.startswith(S):
                F += float(c["force"])
                n += 1
    return F, n


def palm_plan(ctx, side, p, heading_deg, *, mcp=0.15, curl=0.12, back=0.06, pads=False, tilt_deg=0.0):
    """Flat-hand hold plan: thinsheet.flat_posture (4 fingers nearly straight, thumb clear), finger pads facing down, the fingers
    pointing heading_deg from +y toward -x, the hand point `back` m behind the pad centre (about the knuckles) over p.
    -> dict(q, R, off (wrist = point - R @ off... as Pose via pose(h)), pose(h) = wrist Pose with the pad plane h above p)."""
    from . import thinsheet as TS
    from . import finehand as FH
    fp = None
    th = math.radians(heading_deg)
    f_w = np.array([-math.sin(th), math.cos(th), 0.0])
    if pads:                 # finger PADS on p, the palm raised clear (thinsheet.slide_wrist): the load goes where the pads are
        fp = TS.flat_posture(ctx, side, nf=4, verbose=False)
        R = TS.slide_wrist(fp, np.zeros(3), heading_deg, tilt_deg).R
        ref = np.asarray(fp["c"], float)
    else:                    # PALM on p (stiff, does not drag the container): frame from the flat hand, fingers then set to mcp / curl
        f0 = TS.flat_posture(ctx, side, nf=4, verbose=False)
        R = FH.frame(f0["nrm"], np.array([0.0, 0.0, -1.0]), f0["fwd"], f_w)
        ref = np.asarray(f0["c"], float) - back * np.asarray(f0["fwd"], float)
        q = dict(f0["q"])
        for f in ("index", "middle", "ring", "little"):
            q[f"{side}_{f}_mcp_flex"], q[f"{side}_{f}_curl"] = float(mcp), float(curl)
        fp = dict(f0, q=q)
    p = np.asarray(p, float)
    return dict(q=fp["q"], R=R, pose=lambda h: Pose(p + np.array([0.0, 0.0, h]) - R @ ref, R))


class PalmHold(Skill):
    """Hold a container (a multipack, a box, a pad) down with the flat hand: from the pre pose (plan["pose"](h0)) the arm lowers the
    hand at v_down until the hand reads F_touch on `entities`, then servoes the wrist height on the summed hand force
    (b' = kv (F_goal - F)); key_on after 0.2 s at >= 0.6 F_goal; blackboard key_open lifts the hand `lift` m and ends.
    plan(ctx) -> palm_plan(...)."""
    name = "palm_hold"

    def __init__(self, side, key, plan, entities, *, F_goal=12.0, F_touch=0.5, h0=0.03, v_down=0.04, kv=0.004, depth_max=0.05,
                 lift=0.05, tau_f=0.06, effort=1.0, timeout_s=90.0, debug=False):
        self.debug = bool(debug)
        self.side, self.key, self.plan, self.entities = side, key, plan, tuple(entities)
        self.F_goal, self.F_touch, self.h0, self.v_down, self.kv = float(F_goal), float(F_touch), float(h0), float(v_down), float(kv)
        self.depth_max, self.lift, self.tau_f, self.effort = float(depth_max), float(lift), float(tau_f), float(effort)
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = float(timeout_s)

    def start(self, ctx):
        self.pl = self.plan(ctx) if callable(self.plan) else self.plan
        self.arm = PD._Arm(self.side)
        self.arm.start(ctx)
        self.W0 = self.arm.meas(ctx)
        self.b, self.phase, self.t0, self.Ff, self.t_ok = self.h0, "over", ctx.t, 0.0, None
        self.t_expected_end = ctx.t + 2.0

    def step(self, ctx):
        bb, key = ctx.blackboard, self.key
        for f in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{self.side}_{f}", self.effort)
        write(ctx, self.pl["q"])
        F, n = hand_force(ctx, self.side, self.entities)
        self.Ff += min(1.0, ctx.dt / self.tau_f) * (F - self.Ff)
        bb[key + "_F"] = (self.Ff, n)
        ph = self.phase
        if self.debug and int(ctx.t / ctx.dt) % 30 == 0:
            print("PALM t", round(ctx.t, 2), ph, "b_mm", round(1e3 * self.b, 1), "F", round(self.Ff, 1), "links", n, "wrist", self.arm.meas(ctx)[0].round(3).tolist(), flush=True)
        if ph != "lift" and bb.get(key + "_open"):
            self.phase, self.t0, self.b0 = "lift", ctx.t, self.b
            ph = "lift"
        if ph == "over":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / 0.4))
            P = self.pl["pose"](self.h0)
            self.arm.go(ctx, self.W0[0] + u * (P.p - self.W0[0]), P.R)
            if u >= 1.0:
                self.phase = "down"
            return Status.RUNNING
        if ph == "down":
            self.b -= self.v_down * ctx.dt
            if self.Ff > self.F_touch:
                self.phase = "press"
            elif self.b < -self.depth_max:
                bb[key + "_fail"] = "no_touch"
                return Status.FAILED
        elif ph == "press":
            self.b = float(np.clip(self.b - np.clip(self.kv * (self.F_goal - self.Ff), -self.v_down, self.v_down) * ctx.dt, -self.depth_max, self.h0))
            ok = abs(self.Ff - self.F_goal) < 0.2 * self.F_goal            # settled on the goal (the container may shift while it loads)
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
            if self.t_ok is not None and ctx.t - self.t_ok > 0.4:
                bb[key + "_on"] = True
        elif ph == "lift":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / 0.6))
            self.b = self.b0 + u * self.lift
            if u >= 1.0:
                bb[key + "_released"] = True
                return Status.DONE
        P = self.pl["pose"](self.b)
        self.arm.go(ctx, P.p, P.R)
        return Status.RUNNING
