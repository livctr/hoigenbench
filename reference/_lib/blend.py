"""Stage blending (2026-12-14). OPT-IN: nothing here runs unless a plan imports it.

A staged plan (Step chain of FH.JointPath, each a minimum-jerk rest-to-rest move + a hold) is stop-go: the hand is below
2 cm/s in every tail + hold + head. This module makes a chain ONE velocity-continuous motion without re-planning it:

* Flow(FH.JointPath): same knots / same lazy solve at its own start, but
    - ENTRY: starts with the commanded joint velocity the previous Flow of that arm left (blackboard record), so the hand
      does not stop at the junction; the corner is rounded by the Hermite start tangent (overshoot capped by `corner_m`);
    - EXIT `v_out` (m/s, wrist metric): passes its last knot at that speed along its last chord instead of stopping;
    - `lead=(s, v)`: a slow lead-in of s seconds at v m/s (a HOLD replaced by slow continuous motion along the next path);
    - `tail=(s, v)`: the last s seconds creep in at v m/s (the arm keeps moving while a digit closes: start the grasp
      with Step(overlap_s=s) on the hand lane); `gate` / `until` / efforts / stiff as in JointPath;
    - T="auto": duration from the path length and a human peak speed (minimum jerk: T = 1.875 L / v_peak, clipped).
* flow(steps, chain, ...): retrofit. The named consecutive JointPath steps of one arm become Flows in place. The
  timeline is KEPT: a hold shorter than `hold_creep` is absorbed into its stage's T, a longer one becomes the next
  stage's lead-in creep, so every knot is passed when the staged plan left it (object dynamics stay close).
* creep_in(steps, name, s, v): the tail creep for a stage that ends in an event (grasp closing, contact).
* limit_cost(...): IK joint cost that keeps wrist / forearm joints off their stops (the 'no held near-stop pose' rule).
* measure(run, t0, t1) / CLI `python reference/_lib/blend.py <run> [t0 t1]`: the motion-review numbers (pauses
  < 2 cm/s > 0.5 s, still fractions, joints HELD near a stop, stance margin)."""
from __future__ import annotations

import numpy as np

KEY = "flow_v_"


def _m(u):
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _b(u):
    return 30 * u * u * (1 - u) ** 2


def law(dt, T, r0, r1, lead=None, tail=None):
    """Progress table s(k dt) in [0, 1] with entry rate r0 and exit rate r1 (1/s): optional lead-in creep (dur, rate),
    main phase (minimum-jerk bump on a linear rate ramp, duration T, shortened if the entry / exit rates alone already
    cover the distance), optional tail creep (dur, rate). Returns (t, s)."""
    ph, ds_l, ds_t = [], 0.0, 0.0
    if lead and lead[0] > 0:
        ds_l = lead[0] * 0.5 * (r0 + lead[1])
    if tail and tail[0] > 0:
        ds_t = tail[0] * tail[1]
    k = min(1.0, 0.6 / max(ds_l + ds_t, 1e-9))            # creeps never take more than 60 % of the path
    rs, re = r0, r1
    if ds_l > 0:
        ph.append((lead[0] * k, r0, lead[1], 0.0))
        rs = lead[1]
    if ds_t > 0:
        re = tail[1]
    ds = 1.0 - k * (ds_l + ds_t)
    A = ds / T - 0.5 * (rs + re)
    if A < 0:
        T, A = 2.0 * ds / (rs + re), 0.0
    ph.append((T, rs, re, A))
    if ds_t > 0:
        ph.append((tail[0] * k, tail[1], tail[1], 0.0))
    rates = []
    for dur, a, b, A_ in ph:
        n = max(1, int(round(dur / dt)))
        u = (np.arange(n) + 0.5) / n
        rates.append(a * (1 - _m(u)) + b * _m(u) + A_ * _b(u))
    r = np.concatenate(rates)
    s = np.concatenate([[0.0], np.cumsum(r) * dt])
    return np.arange(len(s)) * dt, s / s[-1]


def _flow_cls():
    from _lib import finehand as FH

    class Flow(FH.JointPath):
        name = "flow"

        def __init__(self, side, knots, T, *, v_out=0.0, v_in=True, lead=None, tail=None, corner_m=0.006, v_peak=0.35,
                     T_lim=(0.5, 4.0), **kw):
            self.auto_T = (T == "auto")
            super().__init__(side, knots, 1.0 if self.auto_T else T, **kw)
            self.v_out, self.v_in, self.lead, self.tail = v_out, v_in, lead, tail
            self.corner_m, self.v_peak, self.T_lim = corner_m, v_peak, T_lim
            if kw.get("timeout_s") is None:
                self.timeout_s = self.T + 6.0 + (lead[0] if lead else 0.0) + (tail[0] if tail else 0.0)

        @classmethod
        def of(cls, jp, **kw):
            """A Flow with an existing FH.JointPath's knots / T / efforts / gate / until / hold / claims."""
            f = cls(jp.side, jp.knots_fn, jp.T, efforts=jp.efforts, stiff=jp.stiff_, gate=jp.gate, until=jp.until,
                    hold_s=jp.hold_s, name=jp.name, claims=jp.claims, **kw)
            return f

        def start(self, ctx):
            drv = FH.ArmDriver.of(ctx, self.side)
            drv.claim(self)
            knots = self.knots_fn(ctx) if callable(self.knots_fn) else self.knots_fn
            names = list(knots[-1])
            q0 = FH.commanded(ctx, names)
            Qd = [q0] + [dict(q0, **kq) for kq in knots]
            self.names = names
            self.Q = np.array([[q[n] for n in names] for q in Qd])
            kin = ctx.kin

            def wrist(qv):
                kin.sync(ctx.obs["mj_qpos"])
                kin.set_commanded(ctx.cmd.targets)
                kin.set_commanded(dict(zip(names, qv)))
                kin._fk()
                return kin.wrist(self.side).p.copy()
            wp = [wrist(q) for q in self.Q]
            seg = np.array([np.linalg.norm(wp[i + 1] - wp[i]) + 0.02 * np.linalg.norm(self.Q[i + 1] - self.Q[i])
                            for i in range(len(wp) - 1)])
            self.L = float(max(seg.sum(), 1e-6))
            self.S = np.concatenate([[0.0], np.cumsum(seg) / self.L])
            n = len(self.Q)
            self.Mt = np.zeros_like(self.Q)
            for i in range(1, n - 1):
                self.Mt[i] = (self.Q[i + 1] - self.Q[i - 1]) / max(self.S[i + 1] - self.S[i - 1], 1e-9)
            if self.auto_T:
                self.T = float(np.clip(1.875 * self.L / self.v_peak, *self.T_lim))
            # entry: the velocity the previous Flow of this arm left in the command
            dt = ctx.dt
            qd0, rec = np.zeros(len(names)), ctx.blackboard.get(KEY + self.side)
            if self.v_in and rec is not None and ctx.t - rec["t"] <= 2.5 * dt:
                qd0 = np.array([rec["qd"].get(nm, 0.0) for nm in names])
            v0 = (np.linalg.norm(wrist(self.Q[0] + qd0 * dt) - wp[0]) + 0.02 * np.linalg.norm(qd0 * dt)) / dt
            kin.sync(ctx.obs["mj_qpos"])
            r0 = 0.0
            if v0 > 0.004:
                r0 = v0 / self.L
                over = 0.148 * seg[0]                      # Hermite overshoot along the old direction for a right-angle corner
                kc = min(1.0, self.corner_m / max(over, 1e-9))
                self.Mt[0] = kc * qd0 / r0
                r0 = r0 / kc
            v1 = self.v_out
            v1 = min(0.05 if v1 == "auto" else float(v1), 0.8 * self.L / self.T)   # never leave faster than the stage's mean speed
            r1 = float(v1) / self.L
            if r1 > 0:
                self.Mt[-1] = (self.Q[-1] - self.Q[-2]) / max(self.S[-1] - self.S[-2], 1e-9)
            ld = (self.lead[0], self.lead[1] / self.L) if self.lead else None
            tl = (self.tail[0], self.tail[1] / self.L) if self.tail else None
            self.tt, self.tab = law(dt, self.T, r0, r1, ld, tl)
            self.Ttot = float(self.tt[-1])
            self.clock, self.tau, self.t0, self.done_t = 0.0, 0.0, ctx.t, None
            self._qp = self.Q[0].copy()
            self.t_expected_end = ctx.t + self.Ttot + self.hold_s
            ctx.mark(skill=self.name, event="start", knots=n - 1, L=round(self.L, 3), v0=round(float(v0), 3),
                     v1=round(float(v1), 3), T=round(self.Ttot, 2))

        def step(self, ctx):
            drv = FH.ArmDriver.of(ctx, self.side)
            if drv.superseded(self):
                return FH.Status.DONE
            scale = 1.0 if self.gate is None else float(np.clip(self.gate(ctx), 0.0, 1.0))
            self.clock = min(self.Ttot, self.clock + scale * ctx.dt)
            self.tau = self.clock / max(self.Ttot, 1e-9)
            q = self.path(float(np.interp(self.clock, self.tt, self.tab)))
            FH.write(ctx, dict(zip(self.names, q)))
            ctx.blackboard[KEY + self.side] = {"t": ctx.t, "qd": dict(zip(self.names, (q - self._qp) / ctx.dt))}
            self._qp = q
            for ch, e in self.efforts.items():
                ctx.cmd.effort(ch, e)
            for g_, s_ in self.stiff_.items():
                ctx.cmd.stiff(g_, s_)
            if self.until is not None and self.until(ctx):
                ctx.mark(skill=self.name, event="until", tau=round(self.tau, 3))
                return FH.Status.DONE
            if self.clock >= self.Ttot - 1e-9:
                if self.done_t is None:
                    self.done_t = ctx.t
                if ctx.t - self.done_t >= self.hold_s:
                    return FH.Status.DONE
            return FH.Status.RUNNING
    return Flow


_FLOW = None


def Flow(*a, **kw):
    """Flow(side, knots, T, v_out=0.0, lead=None, tail=None, ...): see the module doc."""
    return flow_class()(*a, **kw)


def flow_class():
    global _FLOW
    if _FLOW is None:
        _FLOW = _flow_cls()
    return _FLOW


def flow(steps, chain, *, v=0.04, hold_creep=0.15, stop_last=True, keep_time=True, corner_m=0.006, verbose=True):
    """Retrofit: the steps named in `chain` (consecutive FH.JointPath stages of ONE arm) become one flowing motion, in place.
    v: junction speed (m/s; each exit uses min(v, 0.8 x its mean speed)). A stage's hold >= hold_creep becomes the NEXT
    stage's lead-in creep (same seconds, speed v); a shorter one is absorbed into the stage's T (keep_time) or dropped.
    stop_last: the last stage ends at rest and keeps its hold. Returns steps."""
    from _lib import finehand as FH
    F = flow_class()
    by = {s.name: s for s in steps}
    carry = 0.0
    for i, nm in enumerate(chain):
        st = by[nm]
        jp = st.skill
        assert isinstance(jp, FH.JointPath), f"{nm}: not a JointPath"
        last = i == len(chain) - 1
        f = F.of(jp, corner_m=corner_m)
        if isinstance(jp, F):
            f.lead, f.tail = jp.lead, jp.tail
        if carry > 0:
            f.lead = (carry, v)
        carry = 0.0
        if not (last and stop_last):
            h = f.hold_s
            f.hold_s = 0.0
            if h >= hold_creep:
                carry = h
            elif keep_time:
                f.T += h
            f.v_out = v
        st.skill = f
        if verbose:
            print("BL flow", nm, "T", round(f.T, 2), "lead", f.lead, "tail", f.tail, "v_out", f.v_out, "hold", f.hold_s, flush=True)
    return steps


def creep_in(steps, name, s, v=0.03):
    """The stage `name` arrives creeping: its last s seconds at v m/s (inside its T: the knot is reached when it was)."""
    F = flow_class()
    st = {x.name: x for x in steps}[name]
    f = st.skill if isinstance(st.skill, F) else F.of(st.skill)
    f.tail = (float(s), float(v))
    f.T = max(0.2, f.T - float(s))
    st.skill = f
    return steps


def limit_cost(ctx, side, joints=("wrist_flex", "wrist_dev", "forearm_pron"), w=5.0):
    """{joint: weight} for kin.solve(joint_cost=...): pulls the named joints of `side` toward mid-range in an IK solve so a
    held pose is not parked near a stop. Check the IK error afterwards (the hand frame may not allow it)."""
    return {f"{side}_{j}": float(w) for j in joints}


def measure(run, t0=1.5, t1=None, v_still=0.02, pause_s=0.5, stop_margin_deg=10.0, held_s=1.0, verbose=True):
    """Motion-review numbers from <run>/log.npz: per hand pauses (< v_still for > pause_s, hand away from its start),
    still fractions, wrist / forearm joints HELD (> held_s, < 2 deg/s median) within stop_margin_deg of a stop, stance margin."""
    import json
    d = np.load(f"{run}/log.npz")
    m = json.load(open(f"{run}/log_meta.json"))
    t = d["t"]
    end = int(m.get("policy_end_frame") or len(t))
    t1 = float(t[min(end, len(t)) - 1]) if t1 is None else t1
    ln, jn, P = m["link_names"], m["joint_names"], d["link_pos"]
    q = np.degrees(d["qpos"][:, :len(jn)])
    dt = float(np.median(np.diff(t)))
    W = (t >= t0) & (t <= t1)

    def eps(mask, mn):
        out, i = [], 0
        while i < len(mask):
            if mask[i]:
                j = i
                while j < len(mask) and mask[j]:
                    j += 1
                if (j - i) * dt >= mn:
                    out.append((round(float(t[i]), 2), round((j - i) * dt, 2)))
                i = j
            else:
                i += 1
        return out
    res, st = {}, {}
    rng = m.get("joint_ranges")
    for s, n in (("R", "Right"), ("L", "Left")):
        h = P[:, ln.index(n + "Hand")]
        v = np.r_[0, np.linalg.norm(np.diff(h, axis=0), axis=1) / dt]
        vs = np.convolve(v, np.ones(5) / 5, "same")
        home = np.linalg.norm(h - h[0], axis=1) < 0.03
        st[s] = vs < v_still
        r = {"pauses": eps(st[s] & ~home & W, pause_s), "frac_still": round(float(np.mean(st[s][W])), 3), "near_stop": {}}
        for j in ("wrist_flex", "wrist_dev", "forearm_pron"):
            k = jn.index(f"{s}_{j}")
            x = q[:, k]
            if rng is None:
                continue
            lo, hi = np.degrees(rng[k]) if not isinstance(rng, dict) else np.degrees(rng[f"{s}_{j}"])
            near = ((x - lo < stop_margin_deg) | (hi - x < stop_margin_deg)) & W
            sp = np.abs(np.r_[0, np.diff(x)]) / dt
            held = [(a, b_) for a, b_ in eps(near, held_s)
                    if np.median(sp[(t >= a) & (t <= a + b_)]) < 2.0]
            r["near_stop"][j] = {"range": [round(float(x[W].min()), 1), round(float(x[W].max()), 1)], "stops": [round(float(lo)), round(float(hi))],
                                 "near_total_s": round(float(near.sum() * dt), 2), "held": held}
        res[s] = r
    res["both_still"] = round(float(np.mean((st["R"] & st["L"])[W])), 3)
    if "extra/stance_margin" in d:
        mg = d["extra/stance_margin"]
        k = np.where(W)[0][np.argmin(mg[W])]
        res["stance_min_mm"] = (round(float(mg[k]) * 1e3, 1), round(float(t[k]), 2))
    if verbose:
        for s in "RL":
            r = res[s]
            print(f"{s} pauses>{pause_s} {r['pauses']} frac<{v_still * 100:.0f}cm/s {r['frac_still']}")
            for j, x in r["near_stop"].items():
                print(f"   {j} range {x['range']} stops {x['stops']} near<{stop_margin_deg:.0f}deg {x['near_total_s']}s held {x['held']}")
        print("both still", res["both_still"], "stance min mm", res.get("stance_min_mm"))
    return res


if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    measure(a[0], *(float(x) for x in a[1:3]))
