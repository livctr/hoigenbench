"""Grip-hold: keep a grasped object held through lift / carry / shake / turn / use (2026-12-02).
Opt-in, hand lane only (`<side>_hand`), closed loop on what a policy senses (obs contacts, object pose / velocity,
joint positions; info gains and torque caps). No arm motion, no simulator internals.
STATUS: EXPERIMENTAL, mixed result, NOT validated (grasp bench, power family, right hand, seeds 131-150, n = 20 each):
soup 16 -> 20 / 20, water 19 -> 19, glass 0 -> 0, pill bottle 17 -> 6 (the bench's Place times
out with the bottle still held). Grip / load is NOT in the human band yet (7-14 vs 4.5-6.2). No task or pinch run.

Why (measured): the default hold leaves the fingers as SATURATED TORQUE SOURCES: grip effort at
its floor (0.05) with targets 0.3-0.6 rad past contact. The summed normal force is then 16-27 N on a 2-3.4 N load, but
the fingers have no stiffness: nothing restores the object's pose in the hand, it tilts 5-12 deg, and a digit that
sits on an edge (the thumb on a glass's rim) pops over it in 1-2 ticks. GripHold instead keeps every holding joint's
target just past its MEASURED contact posture with the torque cap ABOVE the servo torque, so each finger is a spring
(kp) about the object's pose in the hand, and regulates the summed normal force with one slow loop.

    from _lib import griphold as GH
    Step("R_hold", GH.GripHold("R", "glass", mass_kg=0.2), lane="R_hand", after="R_grasp", until=...)
    Step("L_pinch_hold", GH.GripHold("L", "stem", N_target=6.0, digits=("thumb", "index")), lane="L_hand", ...)

The loop, per tick:
1. sense: per-digit normal force on the object, palm force, thumb-on-finger force of the same hand, the object's
   pose in the hand frame (slip), its acceleration (low-passed obj_vel difference);
2. goal: G* = clip(ratio x m |g + a|, G_min, G_max), ratio 5.3 = the middle of the human band 4.5-6.2 for the SUM of
   normal forces (hoigenbench/grasp/metrics.py HUMAN_GRIP_LOAD: Flanagan & Wing 1997, Ebner-Karestinos 2016, derived);
   or a fixed `N_target` (N, or callable ctx -> N) for a pinch whose load is not a weight;
3. slip reflex: object speed in the hand frame > slip_mm_s -> the ratio is raised x slip_gain (after the human
   latency 70 ms, Johansson & Westling 1987), decays over slip_decay_s; capped at ratio_max;
4. act: one depth u (rad) moves every holding digit along its closing direction from its contact posture
   (integral law on G* - G, rate-limited: no chatter); a digit under `digit_floor_N` gets its own extra depth, and a
   digit whose force collapses (< 30 % of its 0.2 s mean) follows the object at follow_rate (contact-loss reflex); the
   torque cap (grip effort) follows cap_margin x the servo torque (slow), so the servo stays in its linear range and a
   transient overload is clipped at ~cap_margin x the steady force;
5. shape check (marks + `self.quality`): `bal` = |sum F n| / sum F (0 opposed .. 1 one-sided), `axial` = the net
   normal force's vertical part (N; below -max(1 N, load): status "squeeze_out", the grip itself pushes the object
   down out of the hand, e.g. digits on a rim: squeezing harder makes it worse), `ff` thumb-on-finger force. While ff > ff_max the depth does not rise (no saturation of a pinch on the finger instead of the object)
   and the thumb backs off by `ff_backoff`; status "ff" in the marks. Re-placing the thumb is NOT done here.
Limits: it does not move the arm, so it cannot re-seat a hand that grasped too high.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from hoigenbench.skills.context import Skill, SkillContext, Status
from hoigenbench.skills.reach import (commanded, finger_of_actuator, finger_of_link, hand_actuators, hand_link,
                                      link_pose, obj_pose, write)

G0 = 9.81
HUMAN_RATIO = 5.3            # middle of metrics.HUMAN_GRIP_LOAD (4.5-6.2, sum of normal forces / load; derived there)
FLEX_KEYS = ("_flex", "_curl", "_opp")


def sense(ctx: SkillContext, side: str, obj: str) -> dict:
    """Per-digit normal force on obj ('palm', 'thumb', 'index', ...), their sum, the balance |sum F n| / sum F, the
    thumb-on-finger force of the same hand, and the force-weighted contact centre per digit (world)."""
    pre = hand_link(side)
    per: dict = {}
    pts: dict = {}
    net = np.zeros(3)
    tot = ff = 0.0
    p_o = obj_pose(ctx, obj)[0]
    for c in ctx.obs["contacts"]:
        a, b = c["a"], c["b"]
        ah, bh = a.startswith(pre), b.startswith(pre)
        if ah and bh:
            fa, fb = finger_of_link(side, a), finger_of_link(side, b)
            if (fa == "thumb") != (fb == "thumb") and "palm" not in (fa, fb):
                ff += float(c["force"])
            continue
        if not ((ah and b == obj) or (bh and a == obj)):
            continue
        seg = finger_of_link(side, a if ah else b)
        if not seg:
            continue
        F = float(c["force"])
        p = np.asarray(c["point"], float)
        n = np.asarray(c["normal"], float)
        if float(n @ (p_o - p)) < 0.0:
            n = -n
        per[seg] = per.get(seg, 0.0) + F
        w, q = pts.get(seg, (0.0, np.zeros(3)))
        pts[seg] = (w + F, q + F * p)
        net += F * n
        tot += F
    return {"per": per, "sum": tot, "bal": (float(np.linalg.norm(net)) / tot if tot > 0.3 else None), "ff": ff,
            "net": net, "pts": {k: q / w for k, (w, q) in pts.items() if w > 0}}


class GripHold(Skill):
    name = "griphold"

    def __init__(self, side: str, obj: str, *, mass_kg: float | None = None, N_target=None, ratio: float = HUMAN_RATIO,
                 ratio_max: float = 9.0, G_min: float = 3.0, G_max: float = 60.0, digits=None, shape=None,
                 k_i: float = 0.012, rate: float = 0.8, u_min: float = -0.06, u_max: float = 0.6,
                 cap_margin: float = 2.5, e_min: float = 0.08, e_max: float = 1.0, e_tau: float = 0.4,
                 digit_floor_N: float | None = 0.5, floor_rate: float = 0.5, floor_max: float = 0.35,
                 digit_cap_N: float = 25.0, slip_mm_s: float = 8.0, slip_gain: float = 1.3, slip_decay_s: float = 3.0,
                 slip_latency_s: float = 0.07, ff_max: float = 2.0, ff_backoff: float = 0.3, a_tau: float = 0.1,
                 follow_rate: float = 3.0, follow_from_N: float = 1.0,
                 handover_T: float = 0.25, lose_s: float | None = 0.15, log_every: int = 6,
                 u_min_auto: float | None = None, support_unload: bool = False, support_N: float = 0.3):
        self.side, self.obj, self.mass_kg, self.N_target = side, obj, mass_kg, N_target
        # opt-ins (defaults = the original behaviour): u_min_auto (rad, None off): the depth may go down to the MEASURED
        # contact posture minus this (u_min = -(largest inherited offset o0 / closing direction) - u_min_auto), so the
        # loop can shed the default hold's saturated offset on a light object (measured: u pinned at -0.06, 6-8 N on a
        # 0.5 N bottle); support_unload: the load is m|g + a| minus the force a support (any non-hand contact of the
        # object, from obs) carries, and the slip reflex does not fire while a support touches the object (the hand-frame
        # motion is the set-down pushing it, not a slip): a person's grip falls as the table takes the weight
        self.u_min_auto, self.support_unload, self.support_N = u_min_auto, bool(support_unload), float(support_N)
        self.ratio, self.ratio_max, self.G_min, self.G_max = float(ratio), float(ratio_max), float(G_min), float(G_max)
        self.digits, self.shape = (tuple(digits) if digits else None), shape
        self.k_i, self.rate, self.u_min, self.u_max = k_i, rate, u_min, u_max
        self.cap_margin, self.e_min, self.e_max, self.e_tau = cap_margin, e_min, e_max, e_tau
        self.digit_floor_N, self.floor_rate, self.floor_max, self.digit_cap_N = digit_floor_N, floor_rate, floor_max, digit_cap_N
        self.slip_mm_s, self.slip_gain, self.slip_decay_s, self.slip_latency_s = slip_mm_s, slip_gain, slip_decay_s, slip_latency_s
        self.ff_max, self.ff_backoff, self.a_tau, self.handover_T = ff_max, ff_backoff, a_tau, handover_T
        self.lose_s, self.log_every = lose_s, log_every
        self.follow_rate, self.follow_from_N = follow_rate, follow_from_N
        self.claims = (f"{side}_hand",)
        self.quality: dict = {}

    # ---- helpers --------------------------------------------------------------------------------------------------
    def _measured(self, ctx) -> dict:
        hm = ctx.hands.get(self.side) if ctx.hands else None
        try:
            return dict(hm.measured(ctx.obs)) if hm is not None else {}
        except (NotImplementedError, KeyError):
            return {}

    def start(self, ctx: SkillContext) -> None:
        s = self.side
        names = hand_actuators(ctx, s)
        an = list(ctx.info["actuator_names"])
        kp, fr = np.asarray(ctx.info["kp"], float), np.asarray(ctx.info["forcerange"], float)
        self.kp = {n: float(kp[an.index(n)]) for n in names}
        self.cap = {n: (abs(float(fr[an.index(n)][0])), abs(float(fr[an.index(n)][1]))) for n in names}   # (ext, flex)
        gn = list(ctx.info["grip_channels"]["names"])
        self.ch = {d: gn.index(f"{s}_{d}") for d in ("thumb", "index", "middle", "ring", "little") if f"{s}_{d}" in gn}
        self.e_floor = float(ctx.info["grip_channels"].get("min_effective", 0.05))
        cmd0, meas = commanded(ctx, names), self._measured(ctx)
        S = sense(ctx, s, self.obj)
        if self.digits is None:
            wrap = tuple((getattr(self.shape, "options", None) or {}).get("fingers", ()) or ())
            touching = tuple(d for d in self.ch if S["per"].get(d, 0.0) > 0.2)
            self.digits = tuple(dict.fromkeys(("thumb",) + (wrap or touching)))
        # closing direction per joint: the shape's closure if given, else the commanded offset past the measured posture
        q_far = self.shape.at(2.0) if self.shape is not None and hasattr(self.shape, "at") else cmd0
        self.q0, self.o0, self.dir, self.joints = {}, {}, {}, {}
        for d in self.digits:
            js = [n for n in names if finger_of_actuator(n) == d and n in meas and n.endswith(FLEX_KEYS)]
            dv = {n: float(q_far.get(n, cmd0[n]) - meas[n]) for n in js}
            mx = max((abs(v) for v in dv.values()), default=0.0)
            if mx < 0.02:
                dv, mx = {n: 1.0 for n in js}, 1.0
            e_now = float(ctx.cmd.grip[self.ch[d]]) if d in self.ch else 1.0
            for n in js:
                self.dir[n] = max(0.0, dv[n] / mx)                 # closing only: a joint that would open stays put
                # the offset that reproduces the torque the previous step applied (its servo was saturated at e_now)
                lim = max(e_now, self.e_floor) * self.cap[n][1] / max(self.kp[n], 1e-6)
                self.o0[n] = float(np.clip(cmd0[n] - meas[n], -lim, lim))
                self.q0[n] = meas[n]
            self.joints[d] = js
        self.cmd0 = cmd0
        if self.u_min_auto is not None:
            back = max([self.o0[n] / self.dir[n] for n in self.o0 if self.dir.get(n, 0.0) > 0.2] or [0.0])
            self.u_min = min(self.u_min, -max(0.0, back) - float(self.u_min_auto))
        self.u = 0.0
        self.x = {d: 0.0 for d in self.digits}                     # per-digit extra depth
        self.e = {d: (float(ctx.cmd.grip[self.ch[d]]) if d in self.ch else 1.0) for d in self.digits}
        self.t0 = ctx.t
        self.ratio_now = self.ratio
        self.v_prev, self.a_f = None, np.zeros(3)
        self.hist: deque = deque()
        self.pending: deque = deque()
        self.t_reflex = -1e9
        self.n_reflex = 0
        self.G_goal = max(S["sum"], self.G_min)                    # starts at what is there: no step in force
        self.lost_since = None
        self.n = 0
        self.peak = 0.0
        self.nf = {d: S["per"].get(d, 0.0) for d in self.digits}
        self.n_follow = 0

    def _load(self, ctx) -> float:
        if self.mass_kg is None:
            return 0.0
        i = list(ctx.info["object_names"]).index(self.obj)
        v = np.asarray(ctx.obs["obj_vel"][i][:3], float)
        if self.v_prev is not None:
            self.a_f += min(1.0, ctx.dt / max(self.a_tau, ctx.dt)) * ((v - self.v_prev) / ctx.dt - self.a_f)
        self.v_prev = v
        return float(self.mass_kg) * float(np.linalg.norm(np.array([0.0, 0.0, G0]) + self.a_f))

    def _support(self, ctx) -> float:
        """Normal force (N) on the object from anything that is not this body (table, shelf, other objects), obs."""
        body = set(ctx.info["link_names"])
        tot = 0.0
        for c in ctx.obs["contacts"]:
            a, b = c["a"], c["b"]
            if (a == self.obj and b not in body) or (b == self.obj and a not in body):
                tot += float(c["force"])
        return tot

    def _slip(self, ctx) -> float:
        p_h, R_h = link_pose(ctx, hand_link(self.side))
        rel = R_h.T @ (obj_pose(ctx, self.obj)[0] - p_h)
        self.hist.append((ctx.t, rel))
        while self.hist and self.hist[0][0] < ctx.t - 0.1 - 1e-9:
            self.hist.popleft()
        if len(self.hist) < 3:
            return 0.0
        return 1e3 * float(np.linalg.norm(rel - self.hist[0][1])) / max(ctx.t - self.hist[0][0], ctx.dt)

    def step(self, ctx: SkillContext) -> Status:
        s, t, dt = self.side, ctx.t, ctx.dt
        S = sense(ctx, s, self.obj)
        per, G = S["per"], S["sum"]
        self.peak = max(self.peak, G)
        L = self._load(ctx)
        v_rel = self._slip(ctx)
        Fs = self._support(ctx) if self.support_unload else 0.0
        if self.support_unload:
            L = max(0.0, L - Fs)
        on_support = self.support_unload and Fs > self.support_N
        if v_rel > self.slip_mm_s and t > self.t_reflex + 0.25 and not on_support:
            self.pending.append(t + self.slip_latency_s)
            self.t_reflex = t
        while self.pending and self.pending[0] <= t + 1e-9:
            self.pending.popleft()
            self.ratio_now = min(self.ratio_max, self.ratio_now * self.slip_gain)
            self.n_reflex += 1
        self.ratio_now = self.ratio + (self.ratio_now - self.ratio) * math.exp(-dt / max(self.slip_decay_s, dt))
        if self.N_target is not None:
            goal = float(self.N_target(ctx) if callable(self.N_target) else self.N_target) * self.ratio_now / self.ratio
        else:
            goal = self.ratio_now * L
        goal = float(np.clip(goal, self.G_min, self.G_max))
        # the goal moves smoothly from the force found at the start (0.25 s) and follows the load in ~0.1 s
        w = min(1.0, (t - self.t0) / max(self.handover_T, dt))
        tau = 0.08 if goal > self.G_goal else 0.3                  # up fast (load rises), down slowly (relaxation)
        self.G_goal += min(1.0, dt / tau) * w * (goal - self.G_goal)
        # one depth for the whole grip
        du = float(np.clip(self.k_i * (self.G_goal - G), -self.rate, self.rate)) * dt
        ff_bad = S["ff"] > self.ff_max
        if ff_bad and du > 0.0:
            du = 0.0
        self.u = float(np.clip(self.u + du, self.u_min, self.u_max))
        for d in self.digits:
            F = per.get(d, 0.0)
            nf = self.nf.get(d, F)
            lost_d = nf > self.follow_from_N and F < 0.3 * nf      # this digit's contact collapsed: follow it, fast
            self.nf[d] = nf + min(1.0, dt / 0.2) * (F - nf) if not lost_d else nf * math.exp(-dt / 0.3)
            if d == "thumb" and ff_bad:                            # the thumb presses on a finger: back off, slowly
                self.x[d] = max(-self.floor_max, self.x[d] - self.ff_backoff * dt)
            elif lost_d:
                self.x[d] = min(self.floor_max, self.x[d] + self.follow_rate * dt)
                self.n_follow += 1
            elif F > self.digit_cap_N:
                self.x[d] = max(-self.floor_max, self.x[d] - self.floor_rate * dt)
            elif self.digit_floor_N is not None and F < self.digit_floor_N and not ff_bad:
                self.x[d] = min(self.floor_max, self.x[d] + self.floor_rate * dt)
            elif self.digit_floor_N is not None and F > 3.0 * self.digit_floor_N and self.x[d] > 0.0:
                self.x[d] = max(0.0, self.x[d] - 0.5 * self.floor_rate * dt)
            elif self.x[d] < 0.0:
                self.x[d] = min(0.0, self.x[d] + 0.5 * self.ff_backoff * dt)
        meas = self._measured(ctx)
        q = {}
        for d in self.digits:
            tq = 0.0
            for n in self.joints[d]:
                q[n] = self.q0[n] + self.o0[n] + (self.u + self.x[d]) * self.dir[n]
                if n in meas:
                    tq = max(tq, self.kp[n] * abs(q[n] - meas[n]) / max(self.cap[n][1], 1e-6))
            if d in self.ch:
                e_want = float(np.clip(self.cap_margin * tq, self.e_min, self.e_max))
                tau_e = 0.05 if e_want > self.e[d] else self.e_tau          # caps rise fast (never starve the servo)
                self.e[d] += min(1.0, dt / tau_e) * (e_want - self.e[d])
                ctx.cmd.grip[self.ch[d]] = self.e[d]
        write(ctx, q)
        g_ok = per.get("thumb", 0.0) > 0.2 and any(per.get(f, 0.0) > 0.2 for f in ("index", "middle", "ring", "little"))
        self.lost_since = None if g_ok else (t if self.lost_since is None else self.lost_since)
        self.quality = {"G": G, "G_goal": self.G_goal, "L": L, "bal": S["bal"], "ff": S["ff"], "u": self.u,
                        "slip_mm_s": v_rel, "ratio": self.ratio_now, "axial": float(S["net"][2]), "support_N": Fs,
                        "status": "ff" if ff_bad else ("squeeze_out" if -S["net"][2] > max(1.0, L) else "ok")}
        self.n += 1
        if self.n % self.log_every == 1:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="grip", F=round(G, 2), L=round(L, 3),
                     F_goal=round(self.G_goal, 2), ratio=round(self.ratio_now, 2), u=round(self.u, 4),
                     x={k: round(v, 3) for k, v in self.x.items() if v}, e={k: round(v, 2) for k, v in self.e.items()},
                     bal=(round(S["bal"], 2) if S["bal"] is not None else None), axial=round(float(S["net"][2]), 2), ff=round(S["ff"], 2),
                     slip_mm_s=round(v_rel, 1), reflexes=self.n_reflex, follows=self.n_follow, status=self.quality["status"],
                     **({"Fs": round(Fs, 2), "u_min": round(self.u_min, 3)} if self.support_unload or self.u_min_auto is not None else {}),
                     segs={k: round(v, 2) for k, v in per.items()})
        if self.lose_s is not None and self.lost_since is not None and t - self.lost_since >= self.lose_s:
            ctx.mark(skill=self.name, side=s, obj=self.obj, event="lost", segs={k: round(v, 2) for k, v in per.items()})
            return Status.FAILED
        return Status.RUNNING


def bench_hold_factory(**kw):
    """A drop-in for skills.grasp.Hold's constructor in a grasp family (test wiring: `G.Hold = bench_hold_factory()`):
    Hold(side, obj, shape, mass_kg=..., <Hold options ignored>) -> GripHold(side, obj, mass_kg=, shape=, **kw)."""
    def make(side, obj, shape, mass_kg=None, **_ignored):
        return GripHold(side, obj, mass_kg=mass_kg, shape=shape, **kw)
    return make
