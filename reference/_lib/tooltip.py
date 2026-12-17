"""tooltip (2026-12-10): TOOL-TIP PLACEMENT SERVO. OPT-IN: nothing uses this file unless a plan imports it.

Why (measured): an absolute wrist goal computed from a nominal or once-measured in-hand pose leaves the
arm's static error (9-11 mm at 2-4 N) plus the tool's turn in the grip (7-18 deg on loop-held scissors) at the tool's working point; re-solving a
fresh IK goal per correction step jumps between arm postures and does not converge (13 -> 34 mm in a dev run).

  ToolTipServo(side, tip_fn, target_fn, key, *, tol=0.003, ...)        arm Skill (the hand keeps whatever holds the tool: another step's claim)
      every tick: tip_fn(ctx) -> (p_tip, R_tool) MEASURED now (world; e.g. the scissors' jaw point from the tool's pose in obs), target_fn(ctx) ->
      (p_target, R_target | None). The position error at the TIP (and the attitude error, if a target attitude is given) is integrated into the
      COMMANDED wrist pose (gain 1/s, rate limits v_max / w_max; the attitude correction turns the wrist about the measured tip) and tracked with
      damped Jacobian steps on the arm joints: one posture branch, no IK restarts. Position has priority (w_rot): an unreachable attitude costs
      attitude, not the tip. The commanded wrist never leads the measured one by more than lead_max (12 mm ~ 4 N); held there for block_s -> key_blocked, the command drops back to the measured wrist (a blocked tool must not push a light, movable target along: the target then runs away with it). DONE when |tip error| < tol (and attitude < rot_tol_deg if asked) for hold_s; FAILED at timeout_s.
      Blackboard: key_err_mm (live), key_rot_deg, key_done, key_timeout. hold_until(ctx): keep servoing after key_done (through a cut) until it is true. target_fn may move (a stand-off that shrinks): the tip follows with lag v / gain.
"""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import rotvec
from hoigenbench.skills.reach import ArmDriver

from . import padpinch as PD


def _exp(w):
    th = float(np.linalg.norm(w))
    if th < 1e-9:
        return np.eye(3)
    u = np.asarray(w, float) / th
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class ToolTipServo(Skill):
    name = "tool_tip_servo"

    def __init__(self, side, tip_fn, target_fn, key, *, tol=0.003, hold_s=0.15, gain=4.0, v_max=0.06, rot_gain=2.5, w_max=0.8, rot_tol_deg=None,
                 w_rot=0.3, stiff=1.5, lead_max=0.012, block_s=0.4, timeout_s=6.0, on_timeout="fail", hold_until=None, hold_max_s=20.0, name=None, verbose=True):
        self.side, self.tip_fn, self.target_fn, self.key = side, tip_fn, target_fn, key
        self.tol, self.hold_s, self.gain, self.v_max, self.rot_gain, self.w_max, self.rot_tol = tol, hold_s, gain, v_max, rot_gain, w_max, rot_tol_deg
        self.w_rot, self.stiff, self.on_timeout, self.verbose, self.lead_max = w_rot, stiff, on_timeout, verbose, lead_max
        self.block_s, self.t_sat = block_s, None
        self.claims = (f"{side}_arm",)
        self.hold_until = hold_until           # after the tip is on target: keep servoing until hold_until(ctx) (e.g. the cut is done)
        self.timeout_s = timeout_s + 1.0 + (hold_max_s if hold_until is not None else 0.0)
        self.T_max = timeout_s
        if name:
            self.name = name

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.arm = PD._Arm(self.side, w_rot=self.w_rot)
        self.arm.start(ctx)
        self.p, self.R = self.arm.cmd_pose(ctx)
        self.t0, self.t_ok, self.t_pr = ctx.t, None, -1.0
        self.t_expected_end = ctx.t + 1.5

    def step(self, ctx):
        bb = ctx.blackboard
        if self.stiff:
            ctx.cmd.stiff(f"{self.side}_arm", float(self.stiff))
        p_tip, R_tool = self.tip_fn(ctx)
        p_t, R_t = self.target_fn(ctx)
        e = np.asarray(p_t, float) - np.asarray(p_tip, float)
        dp = self.gain * ctx.dt * e
        n = float(np.linalg.norm(dp))
        if n > self.v_max * ctx.dt:
            dp *= self.v_max * ctx.dt / n
        rot = 0.0
        if R_t is not None:
            w = rotvec(np.asarray(R_t, float) @ np.asarray(R_tool, float).T)
            rot = math.degrees(float(np.linalg.norm(w)))
            dw = self.rot_gain * ctx.dt * np.asarray(w, float)
            nw = float(np.linalg.norm(dw))
            if nw > self.w_max * ctx.dt:
                dw *= self.w_max * ctx.dt / nw
            dR = _exp(dw)
            pm, _ = self.arm.meas(ctx)
            self.p = self.p + (dR - np.eye(3)) @ (pm - np.asarray(p_tip, float))     # turn about the measured tip
            self.R = dR @ self.R
        self.p = self.p + dp
        pm, _ = self.arm.meas(ctx)
        lead = self.p - pm                                   # anti-windup: a blocked tip must not wind the command into a shove
        nl = float(np.linalg.norm(lead))
        if nl > self.lead_max:
            self.p = pm + lead * (self.lead_max / nl)
            self.t_sat = self.t_sat if self.t_sat is not None else ctx.t
            if ctx.t - self.t_sat > self.block_s:              # the tool (or the hand) is against something: stop pushing, report
                self.p = pm + lead * (0.25 * self.lead_max / nl)
                self.arm.go(ctx, self.p, self.R, correct=False)
                if not bb.get(self.key + "_blocked"):
                    print(f"TIP {self.key} t {ctx.t:.2f} BLOCKED: wrist {nl * 1e3:.0f} mm behind its command for {self.block_s} s, tip error {float(np.linalg.norm(e)) * 1e3:.1f} mm", flush=True)
                bb[self.key + "_blocked"] = True
                bb[self.key + "_done"] = True
                if self.on_timeout != "done":
                    return Status.FAILED
                return Status.DONE if (self.hold_until is None or self.hold_until(ctx)) else Status.RUNNING
        else:
            self.t_sat = None
        self.arm.go(ctx, self.p, self.R, correct=False)
        err = float(np.linalg.norm(e))
        bb[self.key + "_err_mm"], bb[self.key + "_rot_deg"] = err * 1e3, rot
        ok = err < self.tol and (self.rot_tol is None or rot < self.rot_tol)
        self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if ok else None
        if self.verbose and ctx.t - self.t_pr >= 0.25:
            self.t_pr = ctx.t
            print(f"TIP {self.key} t {ctx.t:.2f} err {np.round(e * 1e3, 1).tolist()} mm |{err * 1e3:.1f}| rot {rot:.1f} deg", flush=True)
        if bb.get(self.key + "_done"):
            return Status.DONE if (self.hold_until is None or self.hold_until(ctx)) else Status.RUNNING
        if self.t_ok is not None and ctx.t - self.t_ok >= self.hold_s:
            bb[self.key + "_done"] = True
            if self.verbose:
                print(f"TIP {self.key} t {ctx.t:.2f} ON TARGET err {err * 1e3:.1f} mm rot {rot:.1f} deg after {ctx.t - self.t0:.2f} s", flush=True)
            return Status.DONE if self.hold_until is None else Status.RUNNING
        if ctx.t - self.t0 > self.T_max:
            bb[self.key + "_timeout"] = err * 1e3
            print(f"TIP {self.key} t {ctx.t:.2f} TIMEOUT err {err * 1e3:.1f} mm rot {rot:.1f} deg", flush=True)
            if self.on_timeout != "done":
                return Status.FAILED
            bb[self.key + "_done"] = True
            return Status.DONE if self.hold_until is None else Status.RUNNING
        return Status.RUNNING
