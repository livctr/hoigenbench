"""ringpull (2026-12-12): RING-PULL TAB LIFT. OPT-IN: nothing uses this file unless a plan imports it.

A fingertip slid UNDER a stay-on tab's flicked-up ring and lifted about the rivet, closed loop on the MEASURED ring (the can's pose + the tab's
angle from obs) and the MEASURED fingertip (kin synced to obs). Why: the tab only turns under a force on the
ring's UNDERSIDE along the plate normal (lever 23.5 mm at the free end); a push along the plate toward the rivet has zero lever (measured:
15-17 N on the tab, 0.02-0.06 of the 0.14 N m at the panel). Open-loop wrist goals miss the 16 x 18 mm well by 7-23 mm.

  ring_frame(ctx, can, q=None) -> RingFrame: pivot, axis a, bar direction d(q) (bend -> free end), lift normal n(q), point(s, q) on the
      ring's underside s m from the bend, end(q) = the free end's lower edge. q defaults to the measured tab angle (obs extra <can>_tab_q).
  finger_frame(kin, side, back, digit="Index") -> (C, Rf): the dorsal ("nail side") contact point `back` m behind the distal capsule's end
      centre and the finger frame [axis toward the tip, lateral, dorsal normal] at the kin model's current posture.
  claw_q(side, mcp=-0.25, curl=0.6): pointing hand with the index a little hooked (MCP extended, PIP / DIP flexed): the lift's lever on the
      MCP drops from ~75 to ~58 mm (index MCP extension limit 1.12 N m = 15 N on a straight finger: at the limit of the 15.4 N pop).
  plan_wrist(ctx, side, can, hand_q, ...) -> dict: wrist poses "entry" (the fingertip out_m outside the ring end on the slide line, up_m
      above it) and "under" for the best of a small attitude family (roll about the finger, yaw about the lift normal, extra pitch);
      kin.solve with the plan's keep-outs; "table" lists every candidate.
  RingPull(side, can, tab, key, ...): arm Skill (the hand keeps the shape the reach left). Phases
      seek  : contact point -> the entry point (closed loop, tol 3 mm)
      slide : along the finger axis under the ring's free end (target s_in from the bend, gap under the plate); ends on the target or on touch
      lift  : the commanded tab angle q_c runs ahead of the measured one (<= lead rad) at rate; the contact point tracks the ring END EDGE at
              q_c; the tip error is integrated into the wrist command (wrist lead <= lead_max = the force limit: the arm's servo error makes
              the force); frozen above F_max. On the pop (measured angle rate) the stored lead is dropped.
      out   : back along the finger axis and up, the tab left raised.
      Blackboard: key_phase, key_under (bool: slid in), key_done, key_fail (reason), key_q_deg, key_F (live).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from hoigenbench.skills import button as B
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.kin import Pose, rotvec
from hoigenbench.skills.reach import ArmDriver, write

from . import padpinch as PD
from . import pour as PL

_SN = {"L": "Left", "R": "Right"}


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def _rot(axis, ang):
    return PL.rot_about(axis, ang)


@dataclass
class RingFrame:
    pv: np.ndarray
    a: np.ndarray
    b0: np.ndarray      # the bend (world) at q = 0
    d0: np.ndarray
    n0: np.ndarray
    L: float
    th: float
    q: float            # measured tab angle (rad)

    def d(self, q=None):
        return _rot(self.a, self.q if q is None else q) @ self.d0

    def n(self, q=None):
        return _rot(self.a, self.q if q is None else q) @ self.n0

    def point(self, s, q=None, gap=0.0):
        """Underside point s m from the bend, `gap` m below the plate."""
        R = _rot(self.a, self.q if q is None else q)
        return self.pv + R @ (self.b0 + s * self.d0 - (0.5 * self.th + gap) * self.n0 - self.pv)

    def end(self, q=None, gap=0.0):
        return self.point(self.L, q, gap)


def ring_frame(ctx, can, q=None, th=0.0012) -> RingFrame:
    T = ctx.info["constants"]["objects"][can]["tab"]
    p, R = PL.obj_frame(ctx, can)
    pvl = np.asarray(T["pivot_local"], float)
    pv, a = p + R @ pvl, _unit(R @ np.asarray(T["axis_local"], float))
    e0 = p + R @ np.asarray(T["ring_end_local"], float)
    b0 = p + R @ (pvl + np.array([float(T["nose_x"][0]), 0.0, 0.0]))
    d0 = _unit(e0 - b0)
    n0 = _unit(np.cross(a, d0))
    qm = float((ctx.obs.get("extra") or {}).get(f"{can}_tab_q", 0.0)) if q is None else float(q)
    return RingFrame(pv, a, b0, d0, n0, float(T["ring_len"]), th, qm)


def finger_frame(kin, side, back=0.003, digit="Index"):
    """(C, Rf) at the kin model's CURRENT posture (call kin.sync / set_commanded first)."""
    S = _SN[side]
    m, d = kin.m, kin.d
    g = [i for i in range(m.ngeom) if m.geom(i).name == f"{S}Hand{digit}4_c0"][0]
    c, ax = d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3)[:, 2].copy()
    r, hl = float(m.geom_size[g][0]), float(m.geom_size[g][1])
    if float(ax @ (c - kin.body_pose(f"{S}Hand{digit}3").p)) < 0:
        ax = -ax
    pad = kin.body_pose(f"{S}Hand{digit}4_pad").p
    v = pad - c
    nd = -_unit(v - float(v @ ax) * ax)
    C = c + (hl - back) * ax + r * nd
    return C, np.column_stack([ax, np.cross(nd, ax), nd])


def claw_q(side, mcp=-0.25, curl=0.6):
    q = dict(B.point_q(side))
    q[f"{side}_index_mcp_flex"], q[f"{side}_index_curl"] = float(mcp), float(curl)
    return q


def _target_Rf(rf: RingFrame, q, roll=0.0, yaw=0.0, pitch=0.0):
    """Finger frame: axis along the ring toward the rivet, dorsal = the lift normal; then pitch about the hinge axis (+ = steeper), yaw about
    the lift normal, roll about the finger axis (rad)."""
    f, n = -rf.d(q), rf.n(q)
    Rp = _rot(rf.a, pitch)
    f, n = Rp @ f, Rp @ n
    Ry = _rot(n, yaw)
    f = Ry @ f
    n = _rot(f, roll) @ n
    return np.column_stack([f, np.cross(n, f), n])


def plan_wrist(ctx, side, can, hand_q, *, back=0.003, s_in=0.018, gap=0.0008, out_m=0.022, up_m=0.004, rolls=(0.0, -15.0, 15.0, -30.0, 30.0),
               yaws=(0.0, -10.0, 10.0), pitches=(0.0, 10.0), keep_out=None, trunk=False, iters=200, verbose=True):
    kin = ctx.kin
    rf = ring_frame(ctx, can)
    kin.sync(ctx.obs["mj_qpos"])
    kin.set_commanded(ctx.cmd.targets)
    kin.set_commanded(hand_q)
    kin.mj.mj_kinematics(kin.m, kin.d)
    W = kin.wrist(side)
    C, Rf = finger_frame(kin, side, back)
    c_loc, Rf_loc = W.R.T @ (C - W.p), W.R.T @ Rf
    rows, best = [], None
    for pitch in pitches:
        for yaw in yaws:
            for roll in rolls:
                Rt = _target_Rf(rf, rf.q, math.radians(roll), math.radians(yaw), math.radians(pitch))
                Rw = Rt @ Rf_loc.T
                under = rf.point(s_in, gap=gap)
                entry = under - out_m * Rt[:, 0] + up_m * rf.n()
                Pe, Pu = Pose(entry - Rw @ c_loc, Rw), Pose(under - Rw @ c_loc, Rw)
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                se = kin.solve(side, Pe, trunk=trunk, keep_out=keep_out, hand_q=hand_q, iters=iters, restarts=True)
                key = se.pos_err_m + 0.05 * se.rot_err_rad + 10.0 * se.penetration_m + 2e-5 * (abs(roll) + abs(yaw) + abs(pitch))
                row = {"roll": roll, "yaw": yaw, "pitch": pitch, "err_mm": round(se.pos_err_m * 1e3, 1), "rot_deg": round(math.degrees(se.rot_err_rad), 1),
                       "pen_mm": round(se.penetration_m * 1e3, 1), "key": round(key * 1e3, 2)}
                rows.append(row)
                if best is None or key < best[0]:
                    best = (key, {"entry": Pe, "under": Pu, "Rf": Rt, "c_loc": c_loc, "Rf_loc": Rf_loc, "row": row, "approach_local": Rw.T @ Rt[:, 0]})
    out = best[1]
    out["table"] = rows
    if verbose:
        print(f"RINGPULL plan {side}: best {out['row']} of {len(rows)}; top {[(r['roll'], r['yaw'], r['pitch'], r['err_mm'], r['pen_mm']) for r in sorted(rows, key=lambda r: r['key'])[:10]]}", flush=True)
    return out


class RingPull(Skill):
    name = "ring_pull"

    def __init__(self, side, can, tab, key, plan_fn, *, back=0.003, back_lift=0.007, s_in=0.018, gap=0.0008, q_goal=math.radians(55.0), done=None,
                 rate=math.radians(30.0), lead=math.radians(25.0), lead_max=0.045, F_max=24.0, F_touch=1.0, gain=5.0, v_max=0.05, v_slide=0.02,
                 rot_gain=2.5, w_max=0.8, w_rot=0.5, stiff=2.0, hand_stiff=2.0, tol=0.003, turn_with=0.0, out_m=0.03, timeout_s=14.0, hand_q=None,
                 lift_mode="arc", back_deg=0.0, F_set=16.0, F_ramp=2.0, e_lift=0.006, verbose=True):
        self.side, self.can, self.tab, self.key, self.plan_fn = side, can, tab, key, plan_fn
        self.back, self.back_lift, self.s_in, self.gap, self.q_goal, self.done = back, back_lift, s_in, gap, q_goal, done
        self.rate, self.lead, self.lead_max, self.F_max, self.F_touch = rate, lead, lead_max, F_max, F_touch
        self.gain, self.v_max, self.v_slide, self.rot_gain, self.w_max, self.w_rot = gain, v_max, v_slide, rot_gain, w_max, w_rot
        self.stiff, self.hand_stiff, self.tol, self.turn_with, self.out_m, self.verbose = stiff, hand_stiff, tol, turn_with, out_m, verbose
        self.hand_q = dict(hand_q) if hand_q else None      # held every tick (an unclaimed hand relaxes: in a dev run the wrist turned 60 deg to compensate)
        self.claims = (f"{side}_arm", f"{side}_hand") if hand_q else (f"{side}_arm",)
        self.timeout_s = timeout_s + 1.0
        self.T_max = timeout_s
        self.lift_mode, self.back_deg, self.F_set, self.F_ramp, self.e_lift = lift_mode, back_deg, F_set, F_ramp, e_lift

    def start(self, ctx):
        ArmDriver.of(ctx, self.side).claim(self)
        self.arm = PD._Arm(self.side, w_rot=self.w_rot)
        self.arm.start(ctx)
        self.p, self.R = self.arm.cmd_pose(ctx)
        self.off0 = self.p - self.arm.meas(ctx)[0]          # the arm's static offset (command - measured) at the start: not a "lead"
        self.pl = self.plan_fn(ctx)
        self.Rf_t = np.asarray(self.pl["Rf"], float)        # target finger frame (world), fixed unless turn_with
        self.phase, self.t0, self.tp, self.t_pr = "seek", ctx.t, ctx.t, -1.0
        if self.verbose:
            print(f"RINGPULL {self.key} t {ctx.t:.2f} start: static offset {np.round(self.off0 * 1e3, 1).tolist()} mm", flush=True)
        self.sl, self.qc, self.q0, self.qprev, self.t_ok = 0.0, 0.0, 0.0, None, None
        self.Fmax_seen, self.tilt0 = 0.0, PL.obj_frame(ctx, self.can)[1][:, 2].copy()
        ctx.blackboard[self.key + "_phase"] = "seek"

    def _set(self, ctx, ph):
        if self.verbose:
            print(f"RINGPULL {self.key} t {ctx.t:.2f} phase {self.phase} -> {ph}", flush=True)
        self.phase, self.tp, self.t_ok = ph, ctx.t, None
        ctx.blackboard[self.key + "_phase"] = ph

    def _servo(self, ctx, C, Rf, target, Rt, v_max, lead_max):
        e = np.asarray(target, float) - C
        dp = self.gain * ctx.dt * e
        n = float(np.linalg.norm(dp))
        if n > v_max * ctx.dt:
            dp *= v_max * ctx.dt / n
        w = rotvec(Rt @ Rf.T)
        dw = self.rot_gain * ctx.dt * np.asarray(w, float)
        nw = float(np.linalg.norm(dw))
        if nw > self.w_max * ctx.dt:
            dw *= self.w_max * ctx.dt / nw
        dR = PL.rot_about(dw / (nw + 1e-12), nw) if nw > 1e-9 else np.eye(3)
        pm, _ = self.arm.meas(ctx)
        self.p = self.p + (dR - np.eye(3)) @ (pm - C) + dp
        self.R = dR @ self.R
        ld = self.p - pm - self.off0
        nl = float(np.linalg.norm(ld))
        if nl > lead_max:
            self.p = pm + self.off0 + ld * (lead_max / nl)
        self.arm.go(ctx, self.p, self.R, correct=False)
        if self.hand_q:
            write(ctx, self.hand_q)
        return float(np.linalg.norm(e)), math.degrees(float(np.linalg.norm(w))), min(nl, lead_max)

    def step(self, ctx):
        bb, k = ctx.blackboard, ctx.kin
        ctx.cmd.stiff(f"{self.side}_arm", float(self.stiff))
        if self.hand_stiff:
            ctx.cmd.stiff(f"{self.side}_hand", float(self.hand_stiff))
        rf = ring_frame(ctx, self.can)
        k.sync(ctx.obs["mj_qpos"])
        C, Rf = finger_frame(k, self.side, self.back)
        Cl, _ = finger_frame(k, self.side, self.back_lift)
        F = B.part_force(ctx, self.side, (self.tab,))
        self.Fmax_seen = max(self.Fmax_seen, F)
        Rt, f = self.Rf_t, self.Rf_t[:, 0]
        under = rf.point(self.s_in, gap=self.gap)
        entry = under - 0.022 * f + 0.004 * rf.n()
        qd = math.degrees(rf.q)
        bb[self.key + "_q_deg"], bb[self.key + "_F"] = qd, F
        err = rot = ld = 0.0
        if self.phase == "seek":
            err, rot, ld = self._servo(ctx, C, Rf, entry, Rt, self.v_max, 0.012)
            self.t_ok = (self.t_ok if self.t_ok is not None else ctx.t) if err < self.tol else None
            if self.t_ok is not None and ctx.t - self.t_ok > 0.1:
                self.sl = 0.0
                self._set(ctx, "slide")
            elif ctx.t - self.tp > 4.0:
                bb[self.key + "_fail"] = f"seek {err * 1e3:.1f} mm"
                return self._fail(ctx)
        elif self.phase == "slide":
            self.sl = min(1.0, self.sl + self.v_slide * ctx.dt / float(np.linalg.norm(under - entry)))
            tgt = entry + self.sl * (under - entry)
            err, rot, ld = self._servo(ctx, C, Rf, tgt, Rt, self.v_max, 0.010)
            eu = float(np.linalg.norm(under - C))
            if (self.sl >= 1.0 and eu < self.tol) or (F >= self.F_touch and eu < 0.006):
                bb[self.key + "_under"] = True
                self.q0, self.qc, self.h0 = rf.q, rf.q, None
                self._set(ctx, "lift")
            elif ctx.t - self.tp > 5.0:
                bb[self.key + "_fail"] = f"slide {eu * 1e3:.1f} mm from under, F {F:.1f}"
                return self._fail(ctx)
        elif self.phase == "lift":
            if F < self.F_max:
                self.qc = min(self.qc + self.rate * ctx.dt, rf.q + self.lead, self.q_goal + self.lead)
            else:
                self.qc = max(self.qc - 0.5 * self.rate * ctx.dt, rf.q)
            if self.turn_with:
                Rt = _rot(rf.a, self.turn_with * (rf.q - self.q0)) @ self.Rf_t
            tgt = rf.end(self.qc)
            popped = rf.q - self.q0 > math.radians(12.0)
            if self.lift_mode == "up" and not popped:
                # force-regulated lift along a fixed direction: world up tilted back_deg toward the hand (away from the rivet). The arc tangent
                # (0.42 forward) shoved the can top forward through the ring's friction (12 deg of can pitch); only the lateral error is tracked
                fh = _unit(np.array([f[0], f[1], 0.0]))
                b = math.radians(self.back_deg)
                u = math.cos(b) * np.array([0.0, 0.0, 1.0]) - math.sin(b) * fh
                Fs = min(self.F_set + self.F_ramp * (ctx.t - self.tp), self.F_max)
                hz = rf.end(rf.q) - Cl                       # hold the contact point's HORIZONTAL place on the ring end (it drifted out in a dev run)
                hz[2] = 0.0
                if self.h0 is None:
                    self.h0 = hz.copy()                      # ... as it was when the lift began (a constant 2 mm reference mismatch wound
                hz = hz - self.h0                            # up into a forward shove on the can)
                nh = float(np.linalg.norm(hz))
                if nh > 0.004:
                    hz *= 0.004 / nh
                tgt = Cl + hz + self.e_lift * float(np.clip((Fs - F) / Fs, -0.5, 1.0)) * u
            # pop: the tab ran ahead fast -> drop the stored wrist lead (no fling)
            if self.qprev is not None and (rf.q - self.qprev) / ctx.dt > math.radians(150.0):
                pm, _ = self.arm.meas(ctx)
                self.p = pm + self.off0 + 0.3 * (self.p - pm - self.off0)
            err, rot, ld = self._servo(ctx, Cl, Rf, tgt, Rt, self.v_max, self.lead_max)
            ok = self.done(ctx) if self.done is not None else rf.q >= self.q_goal
            if ok:
                bb[self.key + "_done"] = True
                self._set(ctx, "out")
            elif ctx.t - self.tp > self.T_max - 5.0:
                bb[self.key + "_fail"] = f"lift stalled at tab {qd:.1f} deg, F max {self.Fmax_seen:.1f} N"
                return self._fail(ctx)
        elif self.phase == "out":
            tgt = self.p_out if hasattr(self, "p_out") else None
            if tgt is None:
                self.p_out = tgt = C - self.out_m * f + 0.015 * np.array([0.0, 0.0, 1.0])
            err, rot, ld = self._servo(ctx, C, Rf, tgt, Rt, self.v_max, 0.012)
            if err < 0.006 or ctx.t - self.tp > 1.5:
                return Status.DONE
        self.qprev = rf.q
        if self.verbose and ctx.t - self.t_pr >= 0.2:
            self.t_pr = ctx.t
            tilt = math.degrees(math.acos(min(1.0, float(PL.obj_frame(ctx, self.can)[1][:, 2] @ self.tilt0))))
            ex = ctx.obs.get("extra") or {}
            eu = under - C
            print(f"RINGPULL {self.key} t {ctx.t:.2f} {self.phase} err {err * 1e3:.1f} mm (to under: along {float(eu @ f) * 1e3:.1f} lat {float(eu @ rf.a) * 1e3:.1f} "
                  f"up {float(eu @ rf.n()) * 1e3:.1f}) rot {rot:.1f} lead {ld * 1e3:.0f} mm F {F:.1f} N (can {B.part_force(ctx, self.side, (self.can,)):.1f}) tab {qd:.1f} "
                  f"(cmd {math.degrees(self.qc):.0f}) panel {math.degrees(float(ex.get(self.can + '_panel_x', 0.0))):.1f} can tilt {tilt:.1f}", flush=True)
        return Status.RUNNING

    def _fail(self, ctx):
        print(f"RINGPULL {self.key} t {ctx.t:.2f} FAILED: {ctx.blackboard.get(self.key + '_fail')}", flush=True)
        return Status.FAILED


class GroupStiff(Skill):
    """Hold a stiffness group at `s` every tick until until(ctx) (no claims: for a hand whose shape another skill holds)."""
    name = "group_stiff"

    def __init__(self, group, s, until):
        self.group, self.s, self.until = group, float(s), until

    def start(self, ctx):
        return None

    def step(self, ctx):
        ctx.cmd.stiff(self.group, self.s)
        return Status.DONE if self.until(ctx) else Status.RUNNING
