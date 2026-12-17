"""flappinch (2026-12-10): SUPPORT-THEN-CLOSE pinch of a floppy thin flap, and its hold. OPT-IN: nothing uses this file unless a plan imports it.

Why (measured): a compliant flap (a drooping leaf blade on a thin stalk, a bag's top fin, a wrapper's free end) moves away from
whichever digit meets it first; a symmetric close pushes it round before the second digit arrives. And a pinch closed by a one-shot hand step is LOST
0.25 s after that step ends (executor._relax_idle_hands opens an unclaimed hand: 3.8 N per digit for 0.45 s, then 0 N).

Pieces:
  flap_grasp(ctx, side, half, frame, *, sign, phis, hand_axis=None, off=, obstacles=, ...) -> padpinch.PadGrasp
      padpinch.plan on the flap's box (pinched across its thin axis 2), IK-ranked at `frame` = (centre, R) of the flap box in the world; prints
      the pad-normal angles (pads must FACE the flap) and the IK row. sign +1: the thumb on the -z face of the box.
  FlapPinch(side, grasp, frame_fn, key, *, entities, support="thumb", ...)      arm + hand Skill, started near grasp.wrist(*frame, back):
      in      wrist onto the MEASURED flap frame (integral correction on the measured wrist), the support digit `gap_s` short of its face, the
              closing digit `open_c` open; the frame is frozen when the wrist arrives
      support the support digit alone advances until it touches the flap (any contact for 3 ticks, or the flap riding up `touch_m` along the pinch
              line: a 0.6 g leaf is lifted below the contact list's force floor) and `rest_m` further: the flap rests on it
      close   the opposing digit closes at v_close until it touches (F_touch); contact check: BOTH sides on the flap for 3 ticks
      squeeze ONE force integrator (the closing digit; the support digit is the position anchor) to F_goal; held after both sides carry
              >= 0.5 F_goal for 0.15 s -> DONE, blackboard key_held / key_state / key_ref. A side that never touches -> open, re-read the frame,
              again (<= tries) -> FAILED with key_fail = reason.
  FlapHold(side, grasp, frame_fn, key, *, entities, ...)                        hand-only Skill straight after FlapPinch: keeps the force loop every
      tick (so the hand is never idle) and publishes key_F = (support N, closer N), key_slip_mm (pad midpoint's in-plane travel in the flap frame
      since held), key_lost; until key_open, then opens (key_released).
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import rotvec
from hoigenbench.skills.reach import ArmDriver

from . import finehand as FH
from . import padpinch as PD
from .tooltip import _exp

_OTHER = {"thumb": "finger", "finger": "thumb"}


def flap_grasp(ctx, side, half, frame, *, sign=1, phis=(90, 120, 60, 150, 180, 210, 240, 270), hand_axis=None, off=(0.0, 0.0, 0.0), obstacles=(),
               cone_deg=25.0, w_axis=30.0, ik_mm=4.0, prefer=None, rank=None, ko=None, verbose=True, tag="FLAP", **kw):
    """-> the cheapest IK-reachable PadGrasp on the flap box (None if no candidate reaches within ik_mm). prefer(g) -> extra cost (e.g. a clearance)
    before the IK; rank(g) -> sort key among the reachable ones (g.ik = err_mm, rot_deg, wrist_flex, wrist_dev, pron), e.g. wrist comfort."""
    extra = {} if hand_axis is None else dict(hand_axis=np.asarray(hand_axis, float), cone_deg=cone_deg, w_axis=w_axis)
    gs = PD.plan(ctx, side, np.asarray(half, float), 2, sign=sign, obstacles=obstacles, phis=np.radians(np.asarray(phis, float)), off=off, pose=frame,
                 ik=True, ko=ko if ko is not None else FH.keep_outs(ctx, side, table=True), top=len(phis), prefer=prefer, **extra, **kw)
    if verbose:
        for g in gs:
            pr = g.report()["parts"]
            print(tag, "cand", side, "phi", round(math.degrees(g.phi)), "cost", round(g.cost, 2), "ik", g.ik, "pad normals off deg (thumb, finger)",
                  round(pr["thumb_n_deg"]), round(pr["finger_n_deg"]), "gap_mm", round(pr["gap_mm"], 1), "clear obj mm", round(pr["clear_obj_mm"], 1), flush=True)
    if not verbose:
        print(tag, "ik (phi: err_mm, wflex, wdev, pron)", {round(math.degrees(g.phi)): (g.ik["err_mm"], g.ik["wrist_flex"], g.ik["wrist_dev"], g.ik["pron"]) for g in gs}, flush=True)
    ok = [g for g in gs if g.ik["err_mm"] <= ik_mm and g.ik["rot_deg"] <= 5.0]
    if rank is not None:
        ok.sort(key=rank)
    return ok[0] if ok else None


class _FGrip(PD._Grip):
    """padpinch._Grip read on a flap whose frame comes from frame_fn (a box that is part of a larger object), with a one-sided force loop."""

    def __init__(self, side, g, key, frame_fn, entities, **kw):
        super().__init__(side, g, entities[0], key, entities=tuple(entities), **kw)
        self.frame_fn, self.pose = frame_fn, None

    def read(self, ctx):
        self.pose = self.frame_fn(ctx)
        self.s = PD.sense(ctx, self.g, self.obj, pose=self.pose, entities=self.entities)
        a = min(1.0, ctx.dt / self.tau_f)
        for sd in ("thumb", "finger"):
            self.Ff[sd] += a * (self.s[sd]["F"] - self.Ff[sd])
        return self.s

    def force_one(self, ctx, sd, Fg):
        self.Fc[sd] = float(np.clip(self.Fc[sd] + self.kf * (Fg - self.Ff[sd]) * ctx.dt, 0.0, self.F_max))

    def digits_z(self, ctx):
        """mm of the two distal link frames from the flap's mid-plane, along the pinch line (thumb -> finger = +)."""
        k, S = ctx.kin, PD._SN[self.side]
        k.sync(ctx.obs["mj_qpos"])
        pos, R = self.pose
        u = np.asarray(R, float) @ self.g.u_o
        return [round(1e3 * float((k.d.xpos[k.m.body(S + b).id] - np.asarray(pos, float)) @ u), 1) for b in ("Thumb3", "Index4")]

    def pad_mid(self, ctx):
        """Midpoint of the two pinching digits' distal link frames in the flap frame (m)."""
        k, S = ctx.kin, PD._SN[self.side]
        k.sync(ctx.obs["mj_qpos"])
        p = 0.5 * (k.d.xpos[k.m.body(S + "Thumb3").id] + k.d.xpos[k.m.body(S + "Index4").id])      # distal link frames
        pos, R = self.pose
        return np.asarray(R, float).T @ (p - np.asarray(pos, float))


class FlapPinch(Skill):
    """Support-then-close pinch of a floppy flap (module doc). support: "thumb" | "finger" = the digit the flap rests on (it touches first)."""
    name = "flap_pinch"

    def __init__(self, side, grasp, frame_fn, key, *, entities, support="thumb", F_goal=1.5, F_touch=0.1, gap_s=0.003, open_c=0.012, v_sup=0.006,
                 v_close=0.012, rest_m=0.0015, touch_m=0.0007, sup_max=0.006, back=0.03, T_in=0.9, tol=0.0025, tries=2, kf=4.0, F_max=8.0, effort=1.0, stiff=1.5,
                 timeout_s=14.0, name=None):
        self.side, self.grasp, self.frame_fn, self.key, self.entities, self.sup, self.cl = side, grasp, frame_fn, key, tuple(entities), support, _OTHER[support]
        self.F_goal, self.F_touch, self.gap_s, self.open_c, self.v_sup, self.v_close = F_goal, F_touch, gap_s, open_c, v_sup, v_close
        self.rest_m, self.sup_max, self.back, self.T_in, self.tol, self.tries, self.kf, self.F_max = rest_m, sup_max, back, T_in, tol, tries, kf, F_max
        self.effort, self.stiff, self.touch_m = effort, stiff, touch_m
        self.claims = (f"{side}_arm", f"{side}_hand")
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def _open_d(self):
        return {self.sup: -self.gap_s, self.cl: -self.open_c}

    def _begin(self, ctx):
        self.ph, self.t0 = "in", ctx.t
        self.W0 = self.arm.cmd_pose(ctx)
        self.grip.Fc = {"thumb": 0.0, "finger": 0.0}
        self.grip.dirs, self.d0 = None, dict(self.grip.d)
        self.n_s = self.n_b = 0
        self.d_touch, self.t_ok = None, None

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.g = self.grasp(ctx) if callable(self.grasp) else self.grasp
        self.arm = PD._Arm(self.side)
        self.arm.start(ctx)
        self.grip = _FGrip(self.side, self.g, self.key, self.frame_fn, self.entities, F_goal=self.F_goal, F_touch=self.F_touch, kf=self.kf, F_max=self.F_max,
                           effort=self.effort)
        self.grip.d = self._open_d()
        self.n_try = 0
        self._begin(ctx)
        self.t_expected_end = ctx.t + self.T_in + 2.0
        ctx.mark(skill=self.name, event="start", phi=round(math.degrees(self.g.phi)), support=self.sup)

    def _fail(self, ctx, why):
        bb = ctx.blackboard
        self.n_try += 1
        ctx.mark(skill=self.name, event="retry" if self.n_try < self.tries else "fail", why=why)
        print(f"FLAP {self.key} t {ctx.t:.2f} {why} (try {self.n_try} of {self.tries})", flush=True)
        if self.n_try >= self.tries:
            bb[self.key + "_fail"] = why
            return Status.FAILED
        self._begin(ctx)
        return Status.RUNNING

    def step(self, ctx):
        gr, bb = self.grip, ctx.blackboard
        s = gr.read(ctx)
        if self.stiff:
            ctx.cmd.stiff(f"{self.side}_arm", float(self.stiff))
        if self.ph == "in":
            u = M.minjerk(min(1.0, (ctx.t - self.t0) / self.T_in))
            Wg = self.g.wrist(*gr.pose)
            Wb = self.g.wrist(*gr.pose, back=self.back)
            # the last part of the way in is along the hand's distal direction: via the backed-off pose at u = 0.5
            if u < 0.5:
                v = M.minjerk(u / 0.5)
                p = self.W0[0] + v * (np.asarray(Wb.p) - self.W0[0])
                R = self.W0[1] @ _exp(v * np.asarray(rotvec(self.W0[1].T @ np.asarray(Wb.R)), float))
            else:
                v = (u - 0.5) / 0.5
                p, R = np.asarray(Wb.p) + v * (np.asarray(Wg.p) - np.asarray(Wb.p)), np.asarray(Wg.R)
            for sd in ("thumb", "finger"):
                gr.d[sd] = self.d0[sd] + u * (self._open_d()[sd] - self.d0[sd])
            err = self.arm.go(ctx, p, R)
            gr.write(ctx)
            if u >= 1.0 and (err < self.tol or ctx.t - self.t0 > self.T_in + 1.2):
                self.F0, self.Wg = (np.asarray(gr.pose[0], float).copy(), np.asarray(gr.pose[1], float).copy()), Wg
                self.ph, self.t0 = "support", ctx.t
                print(f"FLAP {self.key} t {ctx.t:.2f} in: wrist err {err * 1e3:.1f} mm, touching {s['thumb']['F']:.2f} / {s['finger']['F']:.2f} N (thumb / finger), other links {s['other']:.2f} N, distal links at {gr.digits_z(ctx)} mm of the flap plane", flush=True)
            return Status.RUNNING
        self.arm.go(ctx, self.Wg.p, self.Wg.R)
        if self.ph == "support":
            self.n_s = self.n_s + 1 if s[self.sup]["F"] > 1e-4 else 0
            o = gr.g.pl.origin + gr.g.pl.off_o                      # the pinch point in the flap frame
            lift = float(((gr.pose[0] + gr.pose[1] @ o) - (self.F0[0] + self.F0[1] @ o)) @ (self.F0[1] @ gr.g.u_o)) * (1.0 if self.sup == "thumb" else -1.0)
            # a very light flap rides up on the support digit below the contact list's force floor: its travel along the pinch line is the touch signal
            if self.d_touch is None and (self.n_s >= 3 or lift > self.touch_m):
                self.d_touch = gr.d[self.sup]
            lim = self.sup_max if self.d_touch is None else min(self.sup_max, self.d_touch + self.rest_m)
            if gr.d[self.sup] < lim:
                gr.d[self.sup] += self.v_sup * ctx.dt
            else:
                bb[self.key + "_support"] = self.d_touch is not None
                print(f"FLAP {self.key} t {ctx.t:.2f} support: touch at d {('%.1f mm' % (self.d_touch * 1e3)) if self.d_touch is not None else 'NONE'}, "
                      f"flap rode up {lift * 1e3:.1f} mm, F {s[self.sup]['F']:.3f} N links {s[self.sup]['links']}, other {s['other']:.2f} N, distal links at {gr.digits_z(ctx)} mm", flush=True)
                self.ph, self.t0 = "close", ctx.t
        elif self.ph == "close":
            if s[self.cl]["F"] > self.F_touch:
                self.n_b = self.n_b + 1 if s[self.sup]["F"] > 1e-4 else 0
                if self.n_b >= 3:
                    print(f"FLAP {self.key} t {ctx.t:.2f} close: both sides on (support {s[self.sup]['F']:.2f} N, closer {s[self.cl]['F']:.2f} N at d {gr.d[self.cl] * 1e3:.1f} mm)", flush=True)
                    self.ph, self.t0 = "squeeze", ctx.t
                elif ctx.t - self.t0 > 3.0:
                    gr.d = self._open_d()
                    return self._fail(ctx, "support side not on the flap at the close")
            elif gr.d[self.cl] < gr.g.D[-1] - 1e-4:
                gr.d[self.cl] += self.v_close * ctx.dt
            else:
                gr.d = self._open_d()
                return self._fail(ctx, "closing digit never touched")
        elif self.ph == "squeeze":
            gr.force_one(ctx, self.cl, self.F_goal)
            ok = min(gr.Ff["thumb"], gr.Ff["finger"]) >= 0.5 * self.F_goal
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
            if self.t_ok is not None and ctx.t - self.t_ok >= 0.15:
                bb[self.key + "_held"], bb[self.key + "_state"], bb[self.key + "_ref"] = True, gr.state(), gr.pad_mid(ctx)
                bb[self.key + "_F"] = (gr.Ff[self.sup], gr.Ff[self.cl])
                print(f"FLAP {self.key} t {ctx.t:.2f} HELD: support {gr.Ff[self.sup]:.2f} N closer {gr.Ff[self.cl]:.2f} N", flush=True)
                gr.write(ctx)
                return Status.DONE
            if ctx.t - self.t0 > 3.0:
                gr.d, gr.Fc = self._open_d(), {"thumb": 0.0, "finger": 0.0}
                return self._fail(ctx, f"no squeeze (support {gr.Ff[self.sup]:.2f} N, closer {gr.Ff[self.cl]:.2f} N)")
        gr.write(ctx)
        return Status.RUNNING


class FlapHold(Skill):
    """Hand-only hold after FlapPinch (same grasp / frame_fn / key / support): the one-sided force loop every tick + slip / lost monitor until
    blackboard[key + "_open"], then opens over T_open (key + "_released")."""
    name = "flap_hold"

    def __init__(self, side, grasp, frame_fn, key, *, entities, support="thumb", F_goal=1.5, kf=4.0, F_max=8.0, effort=1.0, T_open=0.3, open_m=0.012,
                 timeout_s=90.0, name=None):
        self.side, self.grasp, self.frame_fn, self.key, self.entities, self.sup, self.cl = side, grasp, frame_fn, key, tuple(entities), support, _OTHER[support]
        self.F_goal, self.kf, self.F_max, self.effort, self.T_open, self.open_m = F_goal, kf, F_max, effort, T_open, open_m
        self.claims = (f"{side}_hand",)
        self.timeout_s = timeout_s
        if name:
            self.name = name

    def start(self, ctx):
        g = self.grasp(ctx) if callable(self.grasp) else self.grasp
        self.grip = _FGrip(self.side, g, self.key, self.frame_fn, self.entities, F_goal=self.F_goal, kf=self.kf, F_max=self.F_max, effort=self.effort)
        st = ctx.blackboard.get(self.key + "_state")
        if st:
            self.grip.load(st)
        self.ref = ctx.blackboard.get(self.key + "_ref")
        self.t_rel, self.t_lost, self.slip = None, None, 0.0
        self.t_expected_end = ctx.t + 1.0

    def step(self, ctx):
        gr, bb = self.grip, ctx.blackboard
        gr.read(ctx)
        if self.t_rel is None and bb.get(self.key + "_open"):
            self.t_rel, self.d_rel, self.F_rel = ctx.t, dict(gr.d), dict(gr.Fc)
        if self.t_rel is not None:
            u = M.minjerk(min(1.0, (ctx.t - self.t_rel) / self.T_open))
            for sd in ("thumb", "finger"):
                gr.d[sd] = self.d_rel[sd] + u * (-self.open_m - self.d_rel[sd])
                gr.Fc[sd] = (1.0 - u) * self.F_rel[sd]
            gr.write(ctx)
            if u >= 1.0:
                bb[self.key + "_released"] = True
                return Status.DONE
            return Status.RUNNING
        Fg = self.F_goal(ctx) if callable(self.F_goal) else self.F_goal
        gr.force_one(ctx, self.cl, Fg)
        lost_now = min(gr.Ff["thumb"], gr.Ff["finger"]) < 0.05
        self.t_lost = (self.t_lost if self.t_lost is not None else ctx.t) if lost_now else None
        if self.t_lost is None and self.ref is not None:
            dv = gr.pad_mid(ctx) - self.ref
            self.slip = float(np.linalg.norm(dv[:2])) * 1e3
        bb[self.key + "_slip_mm"], bb[self.key + "_F"] = self.slip, (gr.Ff[self.sup], gr.Ff[self.cl])
        if self.t_lost is not None and ctx.t - self.t_lost > 0.15:
            bb[self.key + "_lost"] = True
        bb[self.key + "_state"] = gr.state()
        gr.write(ctx)
        return Status.RUNNING
