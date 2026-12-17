"""ArcReach: standing whole-body reach to a hinged part, then a push ALONG ITS HINGE ARC indexed by the
part's MEASURED angle (obs extra <part>_q) plus a lead, then a release move. Opt-in, dbg only.

Planning (start): hoigenbench.skills._lib.rimreach.RimReachPlanner (feet planted, COM at the balance reference, keep-outs,
hand working point + per-knot orientation terms), warm-started knot to knot:
  approach knots (time-based, minimum-jerk), arc knots at angles th_k (the working point fixed in the part's frame),
  release knots (time-based).
Run (step): approach by time; then the arc: the commanded angle th_c = min(th_meas + lead, th_c + rate dt), never
decreasing, and the whole-body targets are interpolated at th_c (a part that stops following holds the hand at
th_meas + lead: no run-away); the arc ends at th_end (measured) or on timeout; then release by time.
Leaves ctx.blackboard["arc_rise"] = {"q0": start targets, "via": the first approach knot's targets, "h", "ank0"}.
"""
from __future__ import annotations

import math
import os

import numpy as np

from hoigenbench.skills import standing as SS
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills._lib import rimreach as RR


def mj(a):
    a = float(np.clip(a, 0.0, 1.0))
    return a * a * a * (10 - 15 * a + 6 * a * a)


class ArcReach(Skill):
    def __init__(self, side, approach, arc, release, *, q_name, th_end, lead=0.08, rate=0.6, T_app=3.0, T_rel=1.0,
                 point=None, hand_pose=None, hand_cmd=None, scene_geoms=(), hand_scene=(), mode="hinge",
                 ko_margin=0.012, hand_margin=0.008, self_margin=0.02, arc_timeout=8.0, dwell=0.3, name="arc_reach",
                 spine_dofs=None, log=None, corr_iters=3, corr_period=0.5, corr_gain=0.8, corr_clip=0.2, corr_mode="palm",
                 corr_shift_max=0.06, blend_s=0.6, force=None, F_min=4.0, stiff=None, press_vec=None, lead_i_rate=0.0,
                 lead_i_max=0.12, com_bias=0.0, com_bias_th=0.5, regrip=None):
        """approach / release: [(xyz, orient list)]; arc: [(th_rad, xyz, orient list)] (th increasing).
        regrip (opt-in): {"th_on": rad, "rate": rad/s, "T": s, "arc": second knot list on the SAME angles}. When the
        measured angle first passes th_on the commanded angle runs DOWN at `rate` for T (the part follows on its own damper,
        the contact unloads) while the posture blends from the first knot family to the second (e.g. the fingertip deeper
        under the part: a loaded tip is friction-locked, measured); then the servo goes on along the second family."""
        self.regrip = dict(regrip) if regrip else None
        self.side, self.approach, self.arc, self.release = side, approach, arc, release
        self.q_name, self.th_end, self.lead, self.rate = q_name, float(th_end), float(lead), float(rate)
        self.T_app, self.T_rel, self.arc_timeout, self.dwell = float(T_app), float(T_rel), float(arc_timeout), float(dwell)
        kw = dict(reach=side, support=None, point=point, orient=None, hand_pose=hand_pose, scene_geoms=scene_geoms,
                  hand_scene=hand_scene, ko_margin=ko_margin, hand_margin=hand_margin, self_margin=self_margin, mode=mode)
        if spine_dofs is not None:
            kw["spine_dofs"] = tuple(spine_dofs)
        self.pkw = kw
        self.hand_cmd = dict(hand_cmd or {})
        self.name, self.log = name, log
        self.corr_iters, self.corr_period, self.corr_gain, self.corr_clip = int(corr_iters), float(corr_period), \
            float(corr_gain), float(corr_clip)
        self.corr_sum, self._corr_prev, self._corr_last, self._corr_n = {}, {}, {}, 0
        self.force, self.F_min, self.stiff = force, float(F_min), dict(stiff or {})
        self.press_vec = press_vec
        self.lead_i_rate, self.lead_i_max = float(lead_i_rate), float(lead_i_max)
        self.com_bias, self.com_bias_th = float(com_bias), float(com_bias_th)
        self.corr_mode, self.corr_shift_max, self.blend_s = corr_mode, float(corr_shift_max), float(blend_s)
        self.claims = ("legs", "trunk", f"{side}_arm", f"{side}_hand")

    def _pctx(self, ctx):
        return ctx

    def _prep(self, pl):
        pass

    def _x0(self, pl):
        return pl.x0()

    def _solve(self, pl, tgt, orient, x):
        pl.orient = []
        for o_ in orient or []:
            o2 = dict(o_)
            o2["_b"] = pl.m.body(o2["body"]).id
            pl.orient.append(o2)
        r = RR.solve(pl, (np.asarray(tgt, float),), self.ref, x_init=x)
        return r

    def start(self, ctx):
        pl = RR.RimReachPlanner(self._pctx(ctx), **self.pkw)     # _pctx: the context the planner reads its start posture from
        self._prep(pl)                                      # planner hook (default no-op)
        ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
        self.ref = float(ref[0]) if ref is not None else pl.com_ap()
        self.h = SS.com_height(ctx)
        self.ank0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in SS.ANKLES}
        x = self._x0(pl)                                    # seed hook (default = pl.x0(), unchanged behaviour)
        p0 = pl.palm().copy()
        self.rows = []

        def rec(tag, r):
            row = {"tag": tag, "err_mm": round(1e3 * r["err_m"][self.side], 1), "orient": r["orient_err_deg"],
                   "clear_mm": round(1e3 * r["clear_min_m"], 1), "hand_clear_mm": round(1e3 * r["hand_clear_m"], 1),
                   "self_mm": round(1e3 * r["self_clear_m"], 1),
                   "pitch": round(math.degrees(r["x"][2]), 1), "spine": round(math.degrees(sum(r["x"][6:9])), 1),
                   "hip": round(math.degrees(r["x"][3]), 1), "knee": round(math.degrees(r["x"][4]), 1)}
            self.rows.append(row)
            if self.log is not None:
                print("PLAN", row, flush=True)

        # approach: n sub-steps from the hanging palm to the first knot, then knot to knot
        app_q, prev = [], p0
        for i, (tgt, orient) in enumerate(self.approach):
            n = 4 if i == 0 else 2
            for k in range(1, n + 1):
                a = k / n
                r = self._solve(pl, (1 - a) * prev + a * np.asarray(tgt, float), orient, x)
                x = r["x"]
            rec(f"app{i}", r)
            app_q.append(dict(r["targets"]))
            prev = np.asarray(tgt, float)
        self.arc_th, arc_q = [], []
        self.pl = pl
        ref0 = self.ref
        for th, tgt, orient in self.arc:
            self.ref = ref0 + self.com_bias * min(1.0, th / max(self.com_bias_th, 1e-6))
            r = self._solve(pl, tgt, orient, x)
            x = r["x"]
            if not hasattr(self, "x_c"):
                self.x_c, self.q_c = x.copy(), dict(r["targets"])
            rec(f"arc{math.degrees(th):.0f}", r)
            self.arc_th.append(float(th))
            arc_q.append(dict(r["targets"]))
            if self.regrip and th <= self.regrip["th_on"] + 1e-9:
                x_rg = x.copy()                               # seed of the second family: the last knot before the regrip
        arc_q2 = []
        if self.regrip:
            xs2, x2 = {}, x_rg
            order = sorted(range(len(self.arc)), key=lambda i_: (self.arc[i_][0] > self.regrip["th_on"] + 1e-9, -self.arc[i_][0] if self.arc[i_][0] <= self.regrip["th_on"] + 1e-9 else self.arc[i_][0]))
            for i_ in order:                                  # from th_on down to 0, then from th_on up (each chain warm-started)
                th, tgt, orient = self.regrip["arc"][i_]
                if th > self.regrip["th_on"] + 1e-9 and not xs2.get("up"):
                    x2, xs2["up"] = xs2["on"], True
                self.ref = ref0 + self.com_bias * min(1.0, th / max(self.com_bias_th, 1e-6))
                r = self._solve(pl, tgt, orient, x2)
                x2 = r["x"]
                xs2.setdefault("on", x2.copy())
                xs2[i_] = dict(r["targets"])
                rec(f"rg{math.degrees(th):.0f}", r)
            arc_q2 = [xs2[i_] for i_ in range(len(self.arc))]
            x = x2                                            # the release continues from the second family's last knot
        self.ref = ref0
        rel_q = []
        for i, (tgt, orient) in enumerate(self.release):
            r = self._solve(pl, tgt, orient, x)
            x = r["x"]
            rec(f"rel{i}", r)
            rel_q.append(dict(r["targets"]))
        names = list(app_q[0])
        self.names = names
        self.q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in names}
        self.app = [self.q0] + app_q
        self.arcq = np.array([[q[n] for n in names] for q in arc_q])
        self.arcq2 = np.array([[q[n] for n in names] for q in arc_q2]) if arc_q2 else None
        self._rg = 0                                          # regrip state: 0 before, 1 during, 2 after
        self.rel = [(arc_q2 or arc_q)[-1]] + rel_q
        self.hand0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.hand_cmd}
        self.phase, self.t0 = "app", float(ctx.t)
        self.th_c = self.arc_th[0]
        self.t_expected_end = self.t0 + self.T_app + self.arc_timeout + self.T_rel
        ctx.mark(skill=self.name, event="arc_plan", rows=self.rows)
        ctx.blackboard["arc_rise"] = {"q0": self.q0, "via": app_q[0], "h": self.h, "ank0": self.ank0}

    @staticmethod
    def _path(P, u):
        keys = list(P[0])
        A = np.array([[q[k] for k in keys] for q in P])
        seg = np.linalg.norm(np.diff(A, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg)] / max(float(seg.sum()), 1e-9)
        i = int(np.clip(np.searchsorted(s, u, side="right") - 1, 0, len(P) - 2))
        a = float(np.clip((u - s[i]) / max(s[i + 1] - s[i], 1e-9), 0.0, 1.0))
        return {k: (1 - a) * P[i][k] + a * P[i + 1][k] for k in keys}

    def _apply(self, ctx, q):
        for k, v in q.items():
            ctx.cmd.set(k, v)

    def _correction(self, ctx, tgt, orient) -> dict:
        """Palm mode: shift the planner's contact target by the MEASURED working-point error (cumulative, gain), re-solve the
        whole body warm-started from the planned contact posture; the correction = new - planned targets (all joints)."""
        import mujoco
        k = ctx.kin
        dd = mujoco.MjData(k.m)
        dd.qpos[:] = ctx.obs["mj_qpos"]
        mujoco.mj_kinematics(k.m, dd)
        pt = self.pkw["point"]
        b = k.m.body(pt[0]).id
        meas = dd.xpos[b] + dd.xmat[b].reshape(3, 3) @ np.asarray(pt[1], float)
        err = np.asarray(tgt, float) - meas
        if not hasattr(self, "shift"):
            self.shift = np.zeros(3)
        self.shift = self.shift + self.corr_gain * err
        n = float(np.linalg.norm(self.shift))
        if n > self.corr_shift_max:
            self.shift *= self.corr_shift_max / n
        r = self._solve(self.pl, np.asarray(tgt, float) + self.shift, orient, self.x_c)
        dq = {nm: float(r["targets"][nm] - self.q_c[nm]) for nm in self.q_c}
        if self.press_vec is not None:                     # the press as an ARM-ONLY delta (stiff), not whole-body
            pl = self.pl
            free = [9, 10, 11] + [pl.i_more + k_ for k_, n_ in enumerate(pl.names_more) if n_.startswith(self.side + "_")]
            r2 = RR.solve(pl, (np.asarray(tgt, float) + self.shift + np.asarray(self.press_vec, float),), self.ref,
                          x_init=r["x"], free=free)
            for nm in r2["targets"]:
                if nm.startswith(self.side + "_"):
                    dq[nm] = dq.get(nm, 0.0) + float(r2["targets"][nm] - r["targets"][nm])
            if self.log is not None:
                print("PRESS", {k_: round(math.degrees(float(r2["targets"][k_] - r["targets"][k_])), 1) for k_ in r2["targets"]
                                if k_.startswith(self.side + "_") and abs(r2["targets"][k_] - r["targets"][k_]) > 0.01}, flush=True)
        if self.log is not None:
            print("CORRP", round(1e3 * float(np.linalg.norm(err)), 1), np.round(1e3 * err, 1).tolist(), "shift", np.round(1e3 * self.shift, 1).tolist(), flush=True)
        ctx.mark(skill=self.name, event="arc_correct", err_mm=np.round(1e3 * err, 1).tolist())
        return dq

    def _correction_arm(self, ctx, tgt, orient) -> dict:
        """Arm-only re-solve from the MEASURED posture to the contact target (RimReach's correction): dq on the arm."""
        try:
            pl = RR.RimReachPlanner(ctx, **self.pkw)
            pl.orient = []
            for o_ in orient or []:
                o2 = dict(o_)
                o2["_b"] = pl.m.body(o2["body"]).id
                pl.orient.append(o2)
            e0 = float(np.linalg.norm(pl.palms()[self.side] - np.asarray(tgt, float)))
            free = [9, 10, 11] + [pl.i_more + k for k, n in enumerate(pl.names_more) if n.startswith(self.side + "_")]
            r = RR.solve(pl, (np.asarray(tgt, float),), self.ref, free=free)
            meas = {n: float(pl.q0[pl.qa[n]]) for n in r["targets"]}
            dq = {n: float(np.clip(self.corr_gain * (r["targets"][n] - meas[n]), -self.corr_clip, self.corr_clip))
                  for n in r["targets"] if n.startswith(self.side + "_")}
            ctx.mark(skill=self.name, event="arc_correct", err_mm=round(1e3 * e0, 1),
                     dq_deg={k: round(math.degrees(v), 1) for k, v in dq.items() if abs(v) > 0.01})
            if self.log is not None:
                print("CORR", round(1e3 * e0, 1), {k: round(math.degrees(v), 1) for k, v in dq.items() if abs(v) > 0.01}, flush=True)
            return dq
        except Exception as ex_:                             # noqa: BLE001
            ctx.mark(skill=self.name, event="arc_correct", error=repr(ex_)[:160])
            return {}

    def _apply_c(self, ctx, q):
        for g_, v_ in self.stiff.items():
            ctx.cmd.stiff(g_, v_)
        for k, v in q.items():
            ctx.cmd.set(k, v + self.corr_sum.get(k, 0.0))

    def th_meas(self, ctx):
        return float(((ctx.obs or {}).get("extra") or {}).get(self.q_name, 0.0))

    def step(self, ctx) -> Status:
        t = float(ctx.t) - self.t0
        if self.phase == "app":
            u = mj(t / self.T_app)
            self._apply(ctx, self._path(self.app, u))
            if self.hand_cmd:
                w = mj(t / max(0.5 * self.T_app, 1e-3))
                for n, v in self.hand_cmd.items():
                    ctx.cmd.set(n, self.hand0[n] + w * (v - self.hand0[n]))
            if t >= self.T_app + self.dwell:
                self.phase, self.t0 = ("corr" if self.corr_iters > 0 else "arc"), float(ctx.t)
            return Status.RUNNING
        if self.phase == "corr":
            k = int(t // self.corr_period)
            if k >= self.corr_iters:
                self.corr_sum = {n: self._corr_prev.get(n, 0.0) + self._corr_last.get(n, 0.0)
                                 for n in set(self._corr_prev) | set(self._corr_last)}
                self.phase, self.t0 = "arc", float(ctx.t)
                ctx.mark(skill=self.name, event="arc_start", th=round(math.degrees(self.th_meas(ctx)), 1))
                return Status.RUNNING
            if k >= self._corr_n:
                self._corr_prev = {n: self._corr_prev.get(n, 0.0) + self._corr_last.get(n, 0.0)
                                   for n in set(self._corr_prev) | set(self._corr_last)}
                tgt0, or0 = self.approach[-1]
                if self.corr_mode == "palm":            # absolute: replace, not add
                    new = self._correction(ctx, tgt0, or0)
                    self._corr_prev = dict(self.corr_sum)
                    self._corr_last = {nm: new.get(nm, 0.0) - self._corr_prev.get(nm, 0.0) for nm in set(new) | set(self._corr_prev)}
                else:
                    self._corr_last = self._correction_arm(ctx, tgt0, or0)
                self._corr_n = k + 1
            w = mj((t - k * self.corr_period) / self.corr_period)
            self.corr_sum = {n: self._corr_prev.get(n, 0.0) + w * self._corr_last.get(n, 0.0)
                             for n in set(self._corr_prev) | set(self._corr_last)}
            self._apply_c(ctx, self.app[-1])
            return Status.RUNNING
        if self.phase == "arc":
            th = self.th_meas(ctx)
            F = self.force(ctx) if self.force is not None else 99.0
            self.Ff = 0.8 * getattr(self, "Ff", 0.0) + 0.2 * F
            gate = 1.0 if self.Ff >= self.F_min else 0.0         # no lift before the pad presses (it slid over the edge)
            if gate and not hasattr(self, "t_gate"):
                self.t_gate = t
                ctx.mark(skill=self.name, event="arc_gate", t=round(t, 2), F=round(F, 2))
            ramp = 0.0 if not hasattr(self, "t_gate") else min(1.0, (t - self.t_gate) / 0.4)
            # integral lead: a part that stalls under the push (th not rising) gets a growing lead, up to lead_max
            if not hasattr(self, "_li"):
                self._li, self._th_hist = 0.0, []
            self._th_hist.append((t, th))
            while len(self._th_hist) > 2 and self._th_hist[1][0] <= t - 0.25:
                self._th_hist.pop(0)
            dth = th - self._th_hist[0][1]
            if gate and t - self._th_hist[0][0] >= 0.2:
                if dth < math.radians(1.0):
                    self._li = min(self._li + self.lead_i_rate * ctx.dt, self.lead_i_max)
                elif dth > math.radians(2.5):
                    self._li = max(self._li - 0.5 * self.lead_i_rate * ctx.dt, 0.0)
            tgt = min(th + gate * ramp * (self.lead + self._li), self.arc_th[-1])
            th_k = np.array(self.arc_th)
            if self.regrip and self._rg == 0 and th >= self.regrip["th_on"]:
                self._rg, self._rg_t = 1, t
                ctx.mark(skill=self.name, event="regrip_start", th=round(math.degrees(th), 1), th_c=round(math.degrees(self.th_c), 1))
            if self._rg == 1:
                s_ = (t - self._rg_t) / self.regrip["T"]
                self.th_c = max(self.th_c - self.regrip["rate"] * ctx.dt * min(1.0, 4.0 * s_, 4.0 * (1.0 - s_) + 0.25), self.arc_th[0])
                w_ = mj(s_)
                q = np.array([(1 - w_) * np.interp(self.th_c, th_k, self.arcq[:, j]) + w_ * np.interp(self.th_c, th_k, self.arcq2[:, j])
                              for j in range(self.arcq.shape[1])])
                self._apply_c(ctx, dict(zip(self.names, q)))
                self._last_arc = dict(zip(self.names, q))
                if s_ >= 1.0:
                    self._rg, self._li, self._th_hist = 2, 0.0, []
                    self.arcq = self.arcq2
                    ctx.mark(skill=self.name, event="regrip_end", th=round(math.degrees(th), 1), th_c=round(math.degrees(self.th_c), 1))
                return Status.RUNNING
            step = min(tgt, self.th_c + self.rate * ctx.dt) - self.th_c
            trmax = math.radians(float(os.environ.get("ARC_TRMAX", 30.0)))
            if step > 0 and trmax > 0:
                # the planned postures of neighbouring arc knots can differ by 20 deg of trunk side-bend over 6 deg
                # of lid (72 deg/s summed lateral at t 13.3). Bound the summed trunk command rate per axis by slowing
                # the commanded angle there (the hand stays on the planned arc, it only passes that stretch more slowly).
                if not hasattr(self, "_tr_ax"):
                    print("ARC trunk-rate bound on", [n for n in self.names if n.split("_")[0] in ("Spine1", "Spine2", "Chest")], flush=True)
                    self._tr_ax = [[j for j, n in enumerate(self.names) if n.endswith(ax) and n.split("_")[0] in ("Spine1", "Spine2", "Chest")]
                                   for ax in ("_flex", "_lat", "_rot")]
                qa_, qb_ = (np.array([np.interp(x, th_k, self.arcq[:, j]) for j in range(self.arcq.shape[1])]) for x in (self.th_c, self.th_c + step))
                r_ = max([abs(float((qb_ - qa_)[ix].sum())) for ix in self._tr_ax if ix] or [0.0]) / ctx.dt
                if r_ > trmax:
                    step *= trmax / r_
            self.th_c = max(self.th_c, self.th_c + step)
            q = np.array([np.interp(self.th_c, th_k, self.arcq[:, j]) for j in range(self.arcq.shape[1])])
            wb = mj(t / self.blend_s)                          # from the touching posture into the pressed arc
            qa = np.array([self.app[-1][n] for n in self.names])
            q = (1 - wb) * qa + wb * q
            self._apply_c(ctx, dict(zip(self.names, q)))
            self._last_arc = dict(zip(self.names, q))
            if th >= self.th_end or t >= self.arc_timeout:
                ctx.mark(skill=self.name, event="arc_end", th=round(math.degrees(th), 1), t=round(t, 2))
                if th < self.th_end:                          # failed: no release sweep, hand the posture to the rise
                    return Status.DONE
                self.rel[0] = self._last_arc
                self.phase, self.t0 = "rel", float(ctx.t)
            return Status.RUNNING
        u = mj(t / self.T_rel)
        self._apply_c(ctx, self._path(self.rel, u))
        return Status.DONE if t >= self.T_rel + 0.2 else Status.RUNNING


class ArcRise(Skill):
    """From the current targets through the approach's first knot back to the start posture (one minimum-jerk sweep,
    joint space), the hand opened over the second half."""

    def __init__(self, side, T=2.5, settle=0.6, hand_open=None, via=True, name="arc_rise"):
        self.side, self.T, self.settle, self.via, self.name = side, float(T), float(settle), via, name
        self.hand_open = dict(hand_open or {})
        self.claims = ("legs", "trunk", f"{side}_arm", f"{side}_hand")

    def start(self, ctx):
        bb = ctx.blackboard["arc_rise"]
        names = list(bb["q0"])
        cur = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in names}
        self.P = [cur] + ([bb["via"]] if self.via else []) + [bb["q0"]]
        self.t0 = float(ctx.t)
        self.hand0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.hand_open}
        self.t_expected_end = self.t0 + self.T + self.settle

    def step(self, ctx):
        t = float(ctx.t) - self.t0
        q = ArcReach._path(self.P, mj(t / self.T))
        for k, v in q.items():
            ctx.cmd.set(k, v)
        if self.hand_open:
            w = mj((t / self.T - 0.3) / 0.5)
            for n, v in self.hand_open.items():
                ctx.cmd.set(n, self.hand0[n] + w * (v - self.hand0[n]))
        return Status.DONE if t >= self.T + self.settle else Status.RUNNING


class PoseReach(ArcReach):
    """Whole-body reach (RimReachPlanner: feet planted, COM on the balance reference, keep-outs) through approach knots
    [(xyz, orient)], then the palm-mode correction on the last knot; DONE there (no arc, no release). The hand fingers blend to
    hand_cmd over the first half. approach / point / orient as ArcReach. Knots may be a callable(ctx) -> list."""

    def __init__(self, side, approach, hand_fn=None, **kw):
        self._app_fn, self._hand_fn = approach, hand_fn
        kw.setdefault("name", "pose_reach")
        super().__init__(side, [], [], [], q_name="none", th_end=9.0, **kw)

    def start(self, ctx):
        app = self._app_fn(ctx) if callable(self._app_fn) else self._app_fn
        self.approach = list(app)
        self.arc = [(0.0, self.approach[-1][0], self.approach[-1][1])]
        if self._hand_fn is not None:
            self.hand_cmd = dict(self._hand_fn(ctx))
            hp = {}
            for k_, v_ in self.hand_cmd.items():            # actuator curl -> kin pip / dip (lid.py's split)
                if k_.endswith("_curl"):
                    hp[k_.replace("_curl", "_pip_flex")] = v_ * 87 / 110
                    hp[k_.replace("_curl", "_dip_flex")] = v_ * 58 / 110
                else:
                    hp[k_] = v_
            self.pkw["hand_pose"] = hp
        super().start(ctx)

    def step(self, ctx):
        if self.phase == "arc":
            self.corr_final = dict(self.corr_sum)
            return Status.DONE
        return super().step(ctx)
