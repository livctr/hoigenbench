"""Squeeze a closed PINCH to a measured per-pad force and hold it there (2026-11-24). Opt-in, hand only.

Why: finger joints are position actuators whose force caps are reached only 0.4-0.6 rad PAST contact, so a pinch
commanded "to contact" holds at 2-8 N per pad and the object slips / turns. This is toolfist.SeatSqueeze's per-digit
ramp for pinches: no palm seat, a target per PAD instead of a sum, a thumb / finger balance rule and a drift guard.

    from _lib import squeeze as SQ
    dirs = SQ.press_dirs(ctx, "R", ("thumb", "index", "middle"))          # {digit: {joint: weight}}, numeric thumb
    # (a) as a step after a close (KeyHold, claw, handle_claw, an own HandTo ...):
    Step("sq", SQ.Squeeze("R", "fork_b", ("thumb", "index", "middle"), target_N=10.0), lane="R")
    #     afterwards put skill.q (the final hand command) in every later knot, or keep a PadSqueeze running (b).
    # (b) inside a skill that writes the hand every tick (PinchPickPlace's hold, a carry): the regulator alone
    reg = SQ.PadSqueeze("R", obj, digits, target_N=10.0); reg.start(ctx)
    q = reg.update(ctx, q_base)            # every tick: q_base + the per-digit offsets, written, efforts 1.0

Rules (each tick, forces low-passed tau_f):
  * a finger ramps (rate rad/s along dirs[finger]) while its own pad force is under target_N (0.85 target_N once the
    target was reached), backs off above cap_N, and never goes beyond past_max rad past its start;
  * the thumb opposes the fingers, so its target is their sum (clipped to thumb_cap_N); it ramps only while it is not
    further past contact than thumb_lead x the fingers' mean (the object stays between the pads instead of being
    pushed toward the fingers);
  * balance: if thumb and finger-sum differ by more than `balance` of the larger for balance_s, something else carries
    the pinch (palm, a third body, a pad on an edge): only the lighter side may ramp;
  * drift guard (first ramp only, off once the target was reached): the object moving more than drift_mm / drift_deg in
    the wrist frame since the start stops the ramp (status "drift"): more squeeze is then pushing the object out.
status: "ramp" | "hold" (target reached) | "saturated" (every digit capped / at past_max) | "unbalanced" | "drift".
Measured on the utensils fork carry and the pack_handbag keys."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.reach import commanded, write

from . import finehand as FH
from . import inhand

SN = {"R": "Right", "L": "Left"}
PAD = {"thumb": "Thumb3_pad", "index": "Index4_pad", "middle": "Middle4_pad", "ring": "Ring4_pad", "little": "Pinky4_pad"}
THUMB_J = ("cmc_opp", "cmc_flex", "mcp_flex", "ip_flex")


def _pad_pos(ctx, side, q, digits):
    """{digit: pad position in the wrist frame} with the hand at command q (private model; hand joints only matter)."""
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"])
    k.set_commanded(q)
    k._fk()
    W = k.wrist(side)
    Wp, WR = np.asarray(W.p, float), np.asarray(W.R, float)
    out = {}
    for d in digits:
        b = mujoco.mj_name2id(k.m, mujoco.mjtObj.mjOBJ_BODY, f"{SN[side]}Hand{PAD[d]}")
        gs = [g for g in range(k.m.ngeom) if k.m.geom_bodyid[g] == b] if b >= 0 else []
        p = np.mean([k.d.geom_xpos[g] for g in gs], axis=0) if gs else np.asarray(k.d.xpos[max(b, 0)], float)
        out[d] = WR.T @ (np.asarray(p, float) - Wp)
    k.sync(ctx.obs["mj_qpos"])
    return out


def press_dirs(ctx, side, digits=("thumb", "index", "middle"), q=None, *, finger_curl=0.0, numeric_fingers=False, d=0.03):
    """{digit: {joint: weight}} closing directions for PadSqueeze. Thumb: numeric (the joint direction that moves its pad
    toward the mean finger pad at hand command q, default the present command; largest weight 1, opening joints 0).
    Fingers: MCP flexion 1 (+ curl x finger_curl), or numeric toward the thumb pad with numeric_fingers=True."""
    s = side
    fingers = [f for f in digits if f != "thumb"]
    names = FH.hand_names(ctx.info, side)
    q = {**commanded(ctx, names), **(q or {})}
    out = {f: {f"{s}_{f}_mcp_flex": 1.0, **({f"{s}_{f}_curl": float(finger_curl)} if finger_curl else {})} for f in fingers}
    if "thumb" not in digits and not numeric_fingers:
        return out

    def gap(qq, a, others):
        P = _pad_pos(ctx, side, qq, (a,) + tuple(others))
        return float(np.linalg.norm(P[a] - np.mean([P[o] for o in others], axis=0)))

    def grad(a, others, joints):
        g0, w = gap(q, a, others), {}
        for jn in joints:
            if jn in q:
                w[jn] = max(0.0, (g0 - gap({**q, jn: q[jn] + d}, a, others)) / d)
        mx = max(w.values(), default=0.0)
        return {k: (v / mx if mx > 1e-6 else 0.0) for k, v in w.items()}

    if "thumb" in digits and fingers:
        out["thumb"] = grad("thumb", fingers, [f"{s}_thumb_{j}" for j in THUMB_J])
    if numeric_fingers and "thumb" in digits:
        for f in fingers:
            out[f] = grad(f, ("thumb",), [f"{s}_{f}_mcp_flex", f"{s}_{f}_curl"])
    return out


def pad_forces(ctx, side, obj, digits):
    """{digit: N on obj this tick} (all links of that digit)."""
    return {d: FH.link_force(ctx, side, obj, finger=d) for d in digits}


class PadSqueeze:
    """The regulator (no Skill): start(ctx), then update(ctx, q_base) every tick. See the module docstring."""

    def __init__(self, side, obj, digits=("thumb", "index", "middle"), *, target_N=10.0, cap_N=None, thumb_cap_N=None, dirs=None,
                 past_max=0.6, rate=0.6, back_rate=0.3, band=0.85, thumb_lead=1.0, balance=0.4, balance_s=0.2,
                 drift_mm=5.0, drift_deg=10.0, tau_f=0.05, effort=1.0, check_every=5):
        self.side, self.obj, self.digits = side, obj, tuple(digits)
        self.fingers = tuple(d for d in self.digits if d != "thumb")
        self.target = float(target_N)
        self.cap = float(cap_N) if cap_N is not None else 1.6 * self.target
        nf = max(len(self.fingers), 1)
        self.thumb_target = self.target * nf
        self.thumb_cap = float(thumb_cap_N) if thumb_cap_N is not None else 1.6 * self.thumb_target
        self.dirs = None if dirs is None else {k: dict(v) for k, v in dirs.items()}
        self.past_max, self.rate, self.back_rate, self.band = float(past_max), float(rate), float(back_rate), float(band)
        self.thumb_lead, self.balance, self.balance_s = float(thumb_lead), float(balance), float(balance_s)
        self.drift_mm, self.drift_deg, self.tau_f, self.effort = drift_mm, drift_deg, float(tau_f), effort
        self.check_every = int(check_every)
        self.started = False

    def start(self, ctx, q0=None):
        if self.dirs is None:
            self.dirs = press_dirs(ctx, self.side, self.digits, q0)
        self.past = {d: 0.0 for d in self.digits}
        self.F, self.status, self.ok, self.reached = None, "ramp", False, False
        self.t0, self.t_unbal, self.n, self._drifted = ctx.t, None, 0, False
        self.X0 = inhand.measure(ctx, self.side, self.obj)[:2]
        self.drift = (0.0, 0.0)
        self.peak = {d: 0.0 for d in self.digits}
        self.started = True

    def _drift(self, ctx):
        R, p = inhand.measure(ctx, self.side, self.obj)[:2]
        c = float(np.clip((np.trace(self.X0[0].T @ R) - 1.0) / 2.0, -1.0, 1.0))
        self.drift = (float(np.linalg.norm(p - self.X0[1])) * 1e3, math.degrees(math.acos(c)))
        return self.drift

    def offsets(self):
        q = {}
        for d, w in self.dirs.items():
            for j, wj in w.items():
                q[j] = q.get(j, 0.0) + wj * self.past.get(d, 0.0)
        return q

    def update(self, ctx, q_base=None, do_write=True):
        if not self.started:
            self.start(ctx, q_base)
        f = pad_forces(ctx, self.side, self.obj, self.digits)
        a = 1.0 if self.F is None else min(1.0, ctx.dt / max(self.tau_f, ctx.dt))
        self.F = f if self.F is None else {k: self.F[k] + a * (f[k] - self.F[k]) for k in f}
        F = self.F
        for d in self.digits:
            self.peak[d] = max(self.peak[d], F[d])
        Ft = F.get("thumb", 0.0)
        Ff = sum(F[d] for d in self.fingers)
        self.n += 1
        if self.reached:
            self._drifted = False
        elif (self.drift_mm is not None or self.drift_deg is not None) and self.n % self.check_every == 0:
            mm, dg = self._drift(ctx)
            self._drifted = (self.drift_mm is not None and mm > self.drift_mm) or (self.drift_deg is not None and dg > self.drift_deg)
        drifted = self._drifted
        # balance: who may ramp
        big = max(Ft, Ff, 1.0)
        unbal = "thumb" in self.digits and bool(self.fingers) and abs(Ft - Ff) > self.balance * big and big > 0.5 * self.target
        self.t_unbal = (self.t_unbal if self.t_unbal is not None else ctx.t) if unbal else None
        blocked = None
        if unbal and ctx.t - self.t_unbal >= self.balance_s:
            blocked = "thumb" if Ft > Ff else "fingers"                       # the heavier side waits
        lo = self.band if self.reached else 1.0
        moving, short = False, False
        dr = self.rate * ctx.dt
        mean_f = float(np.mean([self.past[d] for d in self.fingers])) if self.fingers else 0.0
        for d in self.digits:
            th = d == "thumb"
            tgt, cap = (self.thumb_target, self.thumb_cap) if th else (self.target, self.cap)
            if th and "thumb" in self.digits and self.fingers:
                tgt = min(tgt, self.thumb_cap)
            if F[d] > cap:
                self.past[d] = max(0.0, self.past[d] - self.back_rate * ctx.dt)
                continue
            if F[d] >= lo * tgt:
                continue
            short = True
            if drifted or blocked == ("thumb" if th else "fingers") or self.past[d] >= self.past_max:
                continue
            if th and self.fingers and self.past[d] > self.thumb_lead * mean_f + 0.02 and Ff < lo * self.target * len(self.fingers):
                continue                                                      # the fingers catch up first
            self.past[d] = min(self.past_max, self.past[d] + dr)
            moving = True
        if not short:
            self.reached, self.ok, self.status = True, True, "hold"
        elif moving:
            self.status = "ramp"
        elif drifted:
            self.status = "drift"
        elif blocked is not None:
            self.status = "unbalanced"
        else:
            self.status = "saturated"
        if short and not moving:
            self.ok = False
        q = dict(q_base) if q_base is not None else dict(getattr(self, "q_base", {}))
        for j, v in self.offsets().items():
            q[j] = q.get(j, 0.0) + v
        if do_write:
            write(ctx, q)
            if self.effort is not None:
                for d in self.digits:
                    ctx.cmd.effort(f"{self.side}_{d}", float(self.effort))
        self.q = q
        return q

    def summary(self):
        return {"status": self.status, "ok": self.ok, "F": {d: round(v, 1) for d, v in (self.F or {}).items()},
                "past": {d: round(v, 2) for d, v in self.past.items()}, "drift_mm": round(self.drift[0], 1),
                "drift_deg": round(self.drift[1], 1)}


class Squeeze(Skill):
    """Step form: ramp a closed pinch to target_N per finger pad (thumb = their sum), hold hold_s, DONE. Result: self.q
    (the final hand command: put it in every later knot), self.reg (PadSqueeze: F, past, status, ok, drift).
    q_start = hand command to ramp from (dict | callable ctx -> dict | None = the present command of that hand).
    Ends early on "saturated" / "unbalanced" / "drift" held for 0.3 s, or at timeout_s. on_done(skill, ctx) once."""
    name = "squeeze"

    def __init__(self, side, obj, digits=("thumb", "index", "middle"), *, target_N=10.0, q_start=None, hold_s=0.3,
                 timeout_s=4.0, on_done=None, name=None, **reg_kw):
        self.side, self.obj, self.q0 = side, obj, q_start
        self.reg = PadSqueeze(side, obj, digits, target_N=target_N, **reg_kw)
        self.hold_s, self.timeout_s, self.on_done = float(hold_s), float(timeout_s), on_done
        self.claims = (f"{side}_hand",)
        if name:
            self.name = name

    def start(self, ctx):
        names = FH.hand_names(ctx.info, self.side)
        q0 = self.q0(ctx) if callable(self.q0) else (self.q0 or {})
        self.qb = {**commanded(ctx, names), **q0}
        self.reg.start(ctx, self.qb)
        self.q = dict(self.qb)
        self.t0, self.t_st, self.last, self._fin = ctx.t, ctx.t, "ramp", False
        self.t_expected_end = ctx.t + 1.5
        ctx.mark(skill=self.name, event="start", target_N=self.reg.target, digits=list(self.reg.digits))

    def step(self, ctx):
        self.q = self.reg.update(ctx, self.qb)
        st = self.reg.status
        if st != self.last:
            self.last, self.t_st = st, ctx.t
        if (st != "ramp" and ctx.t - self.t_st >= self.hold_s) or ctx.t - self.t0 >= self.timeout_s:
            if not self._fin:
                self._fin = True
                ctx.mark(skill=self.name, event="done" if st != "ramp" else "timeout", **self.reg.summary())
                if self.on_done is not None:
                    self.on_done(self, ctx)
            return Status.DONE
        return Status.RUNNING
