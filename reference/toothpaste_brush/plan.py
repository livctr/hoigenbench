"""toothpaste_brush no-regrip chain (task v4 layout: brush yaw -90 in an 8 cm cup, tube standing on its cap; tuned knobs pinned as defaults; L lid-reach knots lifted near the table edge, `lr_lift`).
R: armplan pinch of the standing tube's plates, lift, hold. L: index flips the lid tab (arc about the hinge), then ONE
handle_pinch carries the brush from the cup to the bristles-up hold. R: nozzle over the bristles, squeeze (old plan's law),
lid close, set the tube down standing, home. TB env JSON overrides SP."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import armplan as AP  # noqa: E402
from _lib import finehand as FH  # noqa: E402
from _lib import jointhome as JH  # noqa: E402
from _lib import pickplace as PP  # noqa: E402
from _lib.apreach import APReachPP, joint_path_fn  # noqa: E402
from _lib.tipservo import TipServo  # noqa: E402

from hoigenbench.agents.adl.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

SP = {"stage": 9, "tw": 0.028, "rlift": 0.06, "rgl": 8.0, "kg": 8e-3,
      "bs": 0.045, "bu": 225.0, "bnf": 2, "blift": 0.13, "bom": 0.05, "hT": 2.0, "hold": [-0.06, 0.16, 0.90], "hyaw": 0.0, "bgl": 25.0,
      "lid_r0": [-0.016, -0.0169, -0.0248], "lid_th": [0, 30, 60, 90, 115, 135], "lid_T": 0.35, "lid_lead": 25.0, "lid_pre": [-0.015, -0.004, 0.0],
      "lid_fw": [0.612, 0.612, -0.5], "lid_pw": [0.05, -0.66, -0.75], "lid_end": 105.0, "lid_out": [-0.04, -0.03, 0.03],
      "ax": 0.010, "ax2": 0.004, "nz3": 0.008, "nz2": 0.010, "nzpre": 0.05, "nzT": 1.4, "stol": 0.003, "nsv": 18, "fr": 3.0, "fmax": 26.0, "nout": 5, "ts": 0.6,
      # tuned knobs (pinned)
      "bhold": {"pads": 0.8, "N_min": 8.0, "deep": 0.03, "effort": 1.0}, "hfix": 1, "hroll": -25, "nzspin": 15, "nztilt": 35, "lvl": 0.5,
      "rgl2": 14.0, "mbias": 0.06, "lift_d": [0.04, 0.0, 0.03], "lift_T": 1.6,
      # E4 / E5: carry to a tilted pose above the set-down spot, press the lid on the table, stand the tube up on it
      "psi": -60.0, "beta": 35.0, "spot": [0.12, 0.15], "h_a": 0.015, "r0": 0.002, "rgl3": 18.0, "lidL": 0.0295, "r_pr": 0.002, "dz_pr": 0.002, "pT1": 1.6, "pT2": 3.0, "arc_f": [0.0, 0.25, 0.5, 0.75, 1.0],
      "pdw": 0.3, "relT": 0.4, "q_stand": 55.0, "psv_n": 40, "dq": 6.0, "dal": 10.0, "psvT": 0.3, "sT": 0.8, "ret_s": 0.07, "ret_up": 0.03, "retT": 0.7,
      # the L lid reach sags ~1 cm below its plan over the table edge (curled ring / little hit it, 100 N): lift its interior knots
      "lr_lift": {"dz": 0.015, "w": [0, 0, 0.3, 0.7, 1.0, 1.0, 0]},
      **json.loads(os.environ.get("TB", "{}"))}
AXIS, MOUTH, PXC = 0.016, 0.086, -0.010
HINGE = np.array([0.086, 0.0, 0.031])
BR_TOP = np.array([0.0815, 0.0135, 0.0065])
POINT = lambda s: {**{f"{s}_{f}_{j}": v for f in ("middle", "ring", "little") for j, v in (("mcp_flex", 1.35), ("curl", 1.3), ("mcp_abd", 0.0))},
                   f"{s}_index_mcp_flex": 0.12, f"{s}_index_curl": 0.08, f"{s}_index_mcp_abd": 0.0,
                   f"{s}_thumb_cmc_flex": 0.5, f"{s}_thumb_cmc_abd": 0.2, f"{s}_thumb_cmc_opp": 0.9, f"{s}_thumb_mcp_flex": 0.5, f"{s}_thumb_ip_flex": 0.5}
S = {}


def T_(name, ctx):
    o = ctx.scene.obj(name)
    return np.asarray(o.pos, float), np.asarray(o.R, float)


def nozzle(ctx):
    p, R = T_("tube", ctx)
    return p + R @ np.array([MOUTH, 0.0, AXIS])


def lid_deg(ctx):
    return math.degrees(float(ctx.obs["extra"]["tube_q"]))


def _rot(k, deg):
    k = np.asarray(k, float) / np.linalg.norm(k); b = math.radians(deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(b) * K + (1 - math.cos(b)) * K @ K


def tube_pose(beta, psi, H=None, spot=None, dz=0.0):
    """The tube standing (rest attitude spun psi about vertical), tilted beta with its hinge side down, placed so
    the hinge is at H (or, standing on its closed lid at `spot`, dz below its rest height when H is None)."""
    Rs = _rot([0, 0, 1.0], psi) @ S["tR0"]
    k = np.cross(Rs[:, 2], [0.0, 0.0, -1.0])
    Rt = _rot(k, beta) @ Rs if beta else Rs
    if H is None:
        p = np.array([spot[0], spot[1], S["tz0"] - dz])
        return p, Rt, p + Rs @ HINGE
    return H - Rt @ HINGE, Rt, H


def cmd_wrist(ctx, side):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
    W = k.wrist(side)
    W = Pose(np.array(W.p, float), np.array(W.R, float))
    k.sync(ctx.obs["mj_qpos"])
    return W


def meas_wrist(ctx, side):
    k = ctx.kin
    k.sync(ctx.obs["mj_qpos"]); k.mj.mj_kinematics(k.m, k.d)
    W = k.wrist(side)
    return np.array(W.p, float), np.array(W.R, float)


def paste_counts(ctx):
    P = ctx.scene.particles
    if P is None or not len(P):
        return 0, 0
    P = np.asarray(P, float).reshape(-1, 3)
    (tp, tR), (bp, bR) = T_("tube", ctx), T_("brush", ctx)
    lt, lb = (P - tp) @ tR, (P - bp) @ bR
    on = (np.abs(lb[:, 0] - 0.0815) <= 0.0155) & (np.abs(lb[:, 2] - 0.0065) <= 0.0095) & (lb[:, 1] >= 0.0115) & (lb[:, 1] <= 0.0255)
    return int((lt[:, 0] > MOUTH + 0.003).sum()), int(on.sum())


class HoldPP(PP.PinchPickPlace):
    """PinchPickPlace that HOLDS after the carry (old plan's HoldPP): cb(ctx, self) each tick may go() / change grip_load."""
    name = "pinch_pp"
    _mv = None

    def go(self, ctx, pose, T, tag=""):
        hq = self.shape.q(self.ap, self.nf)
        ko = ctx.kin.default_keep_outs(ctx.scene, self.side, objects=False, cross_body=True, trunk=True)
        sol = FH.solve(ctx, self.side, pose, hq, ko, restarts=False, trunk=False)
        a = self.q_now(ctx)
        b = {n: float(sol.targets.get(n, a[n])) for n in self.names}
        self._mv = (ctx.t, float(T), a, b)
        ctx.mark(skill="hold_pp", event="go", side=self.side, tag=tag, err_mm=round(sol.pos_err_m * 1e3, 1), T=T, goal=np.round(pose.p, 3).tolist())
        return sol.pos_err_m

    def go_q(self, ctx, q, T, tag=""):
        a = self.q_now(ctx)
        self._mv = (ctx.t, float(T), a, {n: float(q.get(n, a[n])) for n in self.names})
        ctx.mark(skill="hold_pp", event="go_q", side=self.side, tag=tag, T=T)

    def go_path(self, ctx, goals, T=None, tag="", held=None, allow=(), **kw):
        """An armplan path (trunk fixed, posture adl) through wrist goals, the held object kept off obstacles."""
        hq = self.shape.q(self.ap, self.nf)
        res = AP.plan_path(ctx, self.side, goals if isinstance(goals, list) else [goals], hand_q=hq, held=held, allow=allow,
                           **{"trunk": "fixed", "posture": "adl", **kw})
        print(AP.table(res.report, tag=f"go_path {tag} "), flush=True)
        T = float(T or res.T)
        a = self.q_now(ctx)
        f, qe = joint_path_fn(ctx, self.side, list(self.names), a, res.knots, T)
        self._mv = (ctx.t, T, a, dict(zip(self.names, qe)), f)
        ctx.mark(skill="hold_pp", event="go_path", side=self.side, tag=tag, ok=bool(res.ok), T=round(T, 2),
                 err=[g.get("err_mm") for g in res.report.get("goals", [])])
        return res

    def q_now(self, ctx):
        if self._mv is None:
            return dict(self.q_cmd)
        if len(self._mv) == 5:
            t0, T, a, b, f = self._mv
            return dict(zip(self.names, map(float, f(min(ctx.t - t0, T)))))
        t0, T, a, b = self._mv
        u = PP._M.minjerk(float(np.clip((ctx.t - t0) / T, 0.0, 1.0)))
        return {n: a[n] + u * (b[n] - a[n]) for n in self.names}

    @property
    def moving(self):
        return self._mv is not None

    def step(self, ctx):
        if self.phase != "hold":
            ph0 = self.phase
            st = super().step(ctx)
            if ph0 != self.phase:
                pm, Rm = meas_wrist(ctx, self.side)
                gi = {"close": 1, "carry": 1}.get(self.phase)
                ctx.mark(skill="s11ab", event="phase", side=self.side, ph=self.phase, F=round(self._F(ctx), 1),
                         **({"wrist_err_mm": np.round((pm - self.poses[gi].p) * 1e3, 1).tolist()} if gi is not None else {}))
            if self.phase in ("servo", "down"):
                self.phase, self.t_hold, self._mv = "hold", ctx.t, None
                self.q_cmd = {n: float(self.q_hov[n]) for n in self.names}
                ctx.mark(skill="hold_pp", event="hold", side=self.side, F=round(self._F(ctx), 1))
            return st
        PP.grip_effort(ctx, self.side, self.effort or 1.0, ("thumb",) + PP._FING[:self.nf])
        q = self.q_now(ctx)
        if self._mv is not None and ctx.t - self._mv[0] >= self._mv[1]:
            self.q_cmd, self._mv = dict(self._mv[3]), None
            ctx.mark(skill="hold_pp", event="arrived", side=self.side)
        self._arm(ctx, [q[n] for n in self.names])
        if getattr(self, "_rel", None) is not None:          # release = blend the hand to its open shape
            u = PP._M.minjerk(min(1.0, (ctx.t - self._rel[0]) / SP.get("relT", 0.4)))
            PP.write(ctx, PP.blend_q(self._rel[1], self.q_open, u))
        else:
            self._grip(ctx)
            if getattr(self, "fbias", None):                  # extra flex on chosen finger joints (a pad kept on)
                cq = PP.commanded(ctx, list(self.fbias))
                PP.write(ctx, {n: cq[n] + v for n, v in self.fbias.items()})
        r = self.cb(ctx, self)
        return r if r is not None else PP.Status.RUNNING


class APHold(HoldPP, APReachPP):
    """HoldPP whose reach is one armplan path; `allow` = what the hand may touch at plan time (default the object)."""

    def __init__(self, *a, allow=None, ap_split=False, **kw):
        super().__init__(*a, **kw)
        self.allow, self.ap_split = allow, ap_split

    def start(self, ctx):
        PP.PinchPickPlace.start(self, ctx)
        hq = {n: float(v) for n, v in self.q_open.items()}
        kw = {"trunk": "fixed", **self.ap_kw}
        if self.ap_split:     # start -> pre with the object as an obstacle, then pre -> grasp with it allowed (one spline)
            r1 = AP.plan_path(ctx, self.side, [self.poses[0]], hand_q=hq, allow=tuple(a for a in (self.allow or ()) if a != self.obj), **kw)
            print(AP.table(r1.report, tag=f"APReach1 {self.side} "), flush=True)
            r2 = AP.plan_path(ctx, self.side, [self.poses[1]], hand_q=hq, allow=tuple(self.allow or (self.obj,)), q_start=dict(r1.knots[-1]), **kw)
            print(AP.table(r2.report, tag=f"APReach2 {self.side} "), flush=True)
            knots, Tt, ok = list(r1.knots) + list(r2.knots), float(r1.T) + float(r2.T), bool(r1.ok and r2.ok)
        else:
            res = AP.plan_path(ctx, self.side, [self.poses[0], self.poses[1]], hand_q=hq, allow=tuple(self.allow or (self.obj,)), **kw)
            print(AP.table(res.report, tag=f"APReach {self.side} "), flush=True)
            knots, Tt, ok = res.knots, float(res.T), bool(res.ok)
        ctx.mark(skill=self.name, event="apreach", side=self.side, ok=ok, T=round(Tt, 2), n=len(knots))
        T = Tt * self.ap_T_scale
        f, q_end = joint_path_fn(ctx, self.side, list(self.names), dict(self.q_start), knots, T)
        g = lambda tau, f=f: f(tau)
        g.T = T + self.ap_dwell
        self._spl_reach, self.Tr = g, g.T
        self.qs = list(self.qs)
        self.qs[1] = dict(zip(self.names, q_end))
        self.t_expected_end = ctx.t + self.Tr + 0.6 + self.Tc + 1.5


def FH_rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


class APPath(FH.JointPath):
    """One armplan path (trunk fixed, posture adl) to goal_fn(ctx) -> wrist Pose, hand at hq (merged into every knot)."""

    def __init__(self, side, goal_fn, hq, allow=(), ap_kw=None, name="ap_path", **kw):
        super().__init__(side, None, 1.0, name=name, **kw)
        self.goal_fn, self.hq, self.allow, self.ap_kw = goal_fn, hq, tuple(allow), dict(ap_kw or {})

    def start(self, ctx):
        hq = self.hq(ctx) if callable(self.hq) else dict(self.hq)
        G = self.goal_fn(ctx)
        res = AP.plan_path(ctx, self.side, G if isinstance(G, list) else [G], hand_q=hq, allow=self.allow, **{"trunk": "fixed", "posture": "adl", **{k: v for k, v in self.ap_kw.items() if k != "T_scale"}})
        print(AP.table(res.report, tag=f"APPath {self.name} "), flush=True)
        ctx.mark(skill=self.name, event="appath", ok=bool(res.ok), T=round(float(res.T), 2), n=len(res.knots),
                 err=[g.get("err_mm") for g in res.report.get("goals", [])])
        self.T = float(res.T) * self.ap_kw.get("T_scale", 1.0) if "T_scale" in self.ap_kw else float(res.T)
        self.timeout_s = self.T + 4.0
        self.knots_fn = [dict(k, **hq) for k in res.knots]
        lf = SP.get("lr_lift") if self.name == "l_reach" else None
        if lf is not None:                       # lift interior knots (arm-only Jacobian steps, wrist R kept); goal knot unchanged
            kin, out = ctx.kin, []
            for i, k in enumerate(self.knots_fn):
                kin.sync(ctx.obs["mj_qpos"]); kin.set_commanded(ctx.cmd.targets); kin.set_commanded(k); kin._fk()
                p0, R0 = kin.wrist(self.side).p.copy(), kin.wrist(self.side).R.copy()
                w = float(lf["w"][i]) if i < len(lf["w"]) - 1 and i < len(self.knots_fn) - 1 else 0.0   # never the goal knot
                k2 = dict(k)
                for _ in range(4 if w > 0 else 0):
                    W = kin.wrist(self.side)
                    dq = kin.jacobian_step(self.side, p0 + np.array([0.0, 0.0, lf["dz"] * w]) - W.p, np.zeros(3) + FH_rotvec(R0 @ W.R.T))
                    for n_, v in dq.items():
                        k2[n_] = k2.get(n_, 0.0) + v
                    kin.set_commanded(k2); kin._fk()
                W = kin.wrist(self.side)
                out.append(k2)
                print(f"[lr_lift] knot {i} w {w:.2f} p {np.round(p0, 3).tolist()} -> {np.round(W.p, 3).tolist()} rot {np.degrees(np.linalg.norm(FH_rotvec(R0 @ W.R.T))):.2f}", flush=True)
            kin.sync(ctx.obs["mj_qpos"])
            self.knots_fn = out
        return super().start(ctx)


class Policy(PlanPolicy):
    def build(self, info, ctx):
        mg = 0.117 * 9.81
        shr = PP.PinchShape.of(ctx, "R", in_range="natural")
        shl = PP.PinchShape.of(ctx, "L", in_range="natural")
        tp0, tR0 = T_("tube", ctx)
        S["tz0"], S["tR0"], S["tp0"] = float(tp0[2]), tR0.copy(), tp0.copy()
        ctx.kin.sync(ctx.obs["mj_qpos"])
        S["wL0"], S["wR0"] = np.asarray(ctx.kin.wrist("L").p, float).copy(), np.asarray(ctx.kin.wrist("R").p, float).copy()

        # ---- R: the standing tube's plates, lifted, held ---------------------------------------------------------
        def g_plates(c):
            tp, tR = T_("tube", c)
            return PP.handle_pinch(c, "R", tp + tR @ np.array([PXC, 0.0, AXIS]), -tR[:, 2], tR[:, 0], SP["tw"], fingers=2, shape=shr)

        def goal_tube(c):
            tp, tR = T_("tube", c)
            return Pose(tp + np.array([0.0, 0.0, SP["rlift"]]), tR)

        def sq_tgt(c):
            bp, bR = T_("brush", c)
            return bp + bR @ BR_TOP + np.array([SP.get("ax2", SP["ax"]), 0.0, SP.get("nz3", SP["nz2"])])

        def r_cb(c, h):
            st, t = S.setdefault("r", "wait"), c.t
            if st == "wait":
                S["r_held"], S["r"] = t, "held"
                c.mark(skill="s11ab", event="r_held", noz=np.round(nozzle(c), 3).tolist(), lid=round(lid_deg(c), 1))
            elif st == "held" and S.get("brush_ready") and not h.moving and t - S["brush_ready"] > 0.2:
                bp, bR = T_("brush", c)
                tgt = bp + bR @ BR_TOP + np.array([SP["ax"], 0.0, SP["nz2"]])
                if "nz_above" in S:                  # the final nozzle spot (may differ from the approach's)
                    tgt = sq_tgt(c)
                if "nz_above" not in S:
                    S["nz_above"] = t
                    W = cmd_wrist(c, "R")
                    nz0 = nozzle(c)
                    def spun(deg, tilt=0.0, tax=(0.0, 1.0, 0.0)):   # wrist turned about the vertical through the nozzle, then tilted about tax
                        a = math.radians(deg)
                        Rz = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
                        k_ = np.asarray(tax, float) / np.linalg.norm(tax); b_ = math.radians(tilt)
                        K = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
                        Rt = np.eye(3) + math.sin(b_) * K + (1 - math.cos(b_)) * K @ K
                        Q = Rt @ Rz
                        return Pose(tgt + np.array([0.0, 0.0, SP["nzpre"]]) + Q @ (W.p - nz0), Q @ W.R)
                    if SP.get("nzprobe"):
                        hq = h.shape.q(h.ap, h.nf)
                        for dg in SP.get("pr_spin", [-30, 0, 15, 30, 45]):
                            for tl in SP.get("pr_tilt", [0, 20, 40]):
                                for tax in SP.get("pr_tax", [S["tax"]]):
                                    rr = AP.plan_path(c, "R", [spun(dg, tl, tax)], hand_q=hq, held=("tube",), trunk="fixed", posture="adl", goals_only=True)
                                    gg = rr.report["goals"][0]
                                    po = gg.get("posture")
                                    print("NZPROBE spin", dg, "tilt", tl, tax, "err", gg.get("err_mm"), "pc", po.get("cost") if isinstance(po, dict) else po,
                                          "blk", [str(b.get("what"))[:70] for b in (gg.get("why") or {}).get("blockers", [])[:2]], flush=True)
                    Wa = spun(SP.get("nzspin", 0.0), SP.get("nztilt", 0.0), S["tax"])
                    if SP.get("rpath", 1):           # the tube kept off the brush / L hand on the way (armplan, held tube)
                        h.go_path(c, Wa, T=SP["nzT"], tag="above", held=("tube",))
                    else:
                        h.go(c, Wa, SP["nzT"], "above")
                    return None
                e = tgt - nozzle(c)
                S["n_servo"] = S.get("n_servo", 0) + 1
                if np.linalg.norm(e) < SP["stol"]:
                    S["r"], S["t_sq"], S["F0"] = "squeeze", t, h.grip_load * mg
                    if SP.get("mbias"):                   # the middle pad rides at ~1 N: flex it on (C2 reads a 2-finger grasp)
                        h.fbias = {"R_middle_mcp_flex": SP["mbias"], "R_middle_curl": SP["mbias"]}
                    c.mark(skill="s11ab", event="squeeze_start", e_mm=np.round(e * 1e3, 1).tolist())
                elif S["n_servo"] > SP["nsv"]:
                    S["r"] = "fail"
                    c.mark(skill="s11ab", event="servo_fail", e_mm=np.round(e * 1e3, 1).tolist())
                else:
                    W = cmd_wrist(c, "R")
                    h.go(c, Pose(W.p + e, W.R), float(np.clip(np.linalg.norm(e) / 0.12, 0.4, 1.6)), "servo")
            elif st == "squeeze":
                n_out, n_on = paste_counts(c)
                if SP.get("sqsv", 1) and not h.moving:        # keep the nozzle on its spot while the grip rises (closed loop, obs)
                    e = sq_tgt(c) - nozzle(c)
                    if np.linalg.norm(e) > SP.get("sqtol", 0.0015):
                        W = cmd_wrist(c, "R")
                        h.go(c, Pose(W.p + SP.get("sqk", 1.0) * e, W.R), SP.get("sqT", 0.3), "sqservo")
                h.grip_load = min(S["F0"] + SP["fr"] * (t - S["t_sq"]), SP["fmax"]) / mg
                if n_out >= SP["nout"] or t - S["t_sq"] > 8.0:
                    c.mark(skill="s11ab", event="squeeze_end", n_out=n_out, n_on=n_on, F=round(h._F(c), 1), T=round(t - S["t_sq"], 2))
                    h.grip_load, S["r"], S["t_rel"] = SP.get("rgl2", SP["rgl"]), "settle", t   # keep both fingers on (C2 reads the grasp to E3)
            elif st == "settle" and t - S["t_rel"] > SP["ts"]:
                n_out, n_on = paste_counts(c)
                c.mark(skill="s11ab", event="paste", n_out=n_out, n_on=n_on)
                W = cmd_wrist(c, "R")
                h.go(c, Pose(W.p + np.array(SP["lift_d"], float), W.R), SP["lift_T"], "lift")   # slow, up and away from the brush (+x)
                S["r"], S["paste_done"] = "after", t
            elif st == "after" and not h.moving and t - S["paste_done"] > SP["lift_T"] + 0.25 and SP["stage"] >= 3:
                th_now = lid_deg(c)
                def press_poses(be0, ps_, sp_):
                    """(a) tilted be0 (hinge side down) so the open lid points a0 = be0 - (lid - 90) deg past vertical toward the
                    far side, its tip h_a over its landing point P; then the hinge on an arc about P (the lid tip on the table,
                    folding under the end face) while the tilt goes to 0: the tube ends standing on its closed lid at sp_."""
                    pd, Rs, Hd = tube_pose(0.0, ps_, spot=sp_, dz=SP["dz_pr"])
                    yh = -Rs[:, 2]; L = SP["lidL"]; r = L - SP["r_pr"]
                    P = Hd + L * yh
                    a0 = max(0.0, be0 - (th_now - 90.0))
                    hinge = lambda al, rr: P + rr * (-math.sin(math.radians(al)) * yh + np.array([0, 0, math.cos(math.radians(al))])) + np.array([0, 0, 0.002 * math.sin(math.radians(al))])
                    out = [tube_pose(be0, ps_, H=hinge(a0, L + SP["h_a"]))]
                    for fr in SP["arc_f"]:
                        al = a0 + fr * (90.0 - a0)
                        out.append((pd, Rs, Hd) if fr >= 1.0 else tube_pose(be0 * (1.0 - fr), ps_, H=hinge(al, (L + SP["r0"]) if fr <= 0 else r)))
                    return out
                S["press_poses"] = press_poses
                if SP.get("eprobe") and "eprobe_done" not in S:
                    S["eprobe_done"] = 1
                    hq = h.shape.q(h.ap, h.nf)
                    for sp_ in SP.get("ep_spot", [[0.12, 0.15], [0.10, 0.12]]):
                        for ps_ in SP.get("ep_psi", [-60.0, -45.0, -30.0]):
                            for be_ in SP.get("ep_beta", [35.0, 40.0, 45.0, 50.0]):
                                poses = press_poses(be_, ps_, sp_)
                                G = AP.carry_goals(c, "R", "tube", [(pp[0], pp[1]) for pp in poses])
                                out = []
                                for nm, g_ in zip("a01234", G):
                                    rr = AP.plan_path(c, "R", [g_], hand_q=hq, held=("tube",), allow=("table",), trunk="fixed", posture="adl", goals_only=True)
                                    gg = rr.report["goals"][0]; po = gg.get("posture")
                                    fl = po.get("flags") if isinstance(po, dict) else None
                                    out.append(f"{nm} {gg.get('err_mm')} pc {po.get('cost') if isinstance(po, dict) else po} {str([f_[:14] for f_ in fl if 'thumb' not in f_]) if fl else ''}")
                                print(f"EPROBE spot {sp_} psi {ps_} beta {be_} | " + " | ".join(out), flush=True)
                poses = press_poses(SP["beta"], SP["psi"], SP["spot"])
                S["poses"] = poses
                Ga = AP.carry_goals(c, "R", "tube", [(poses[0][0], poses[0][1])])
                h.go_path(c, Ga, T=SP["pT1"], tag="to_press", held=("tube",))
                S["r"] = "to_press"
                c.mark(skill="s11ai", event="to_press", lid=round(lid_deg(c), 1), P=np.round(poses[1][2], 3).tolist())
            elif st == "to_press" and not h.moving and SP.get("psv", 1):
                h.grip_load = SP.get("rgl3", h.grip_load)        # a firmer pinch while the lid is pressed (the tube slid in the pinch)
                S["r"], S["n_psv"] = "press_sv", 0
                c.mark(skill="s11ai", event="press_sv_start", lid=round(lid_deg(c), 1))
            elif st == "press_sv" and not h.moving:
                # closed loop on the MEASURED lid angle: the lid tip stays on the table (its contact point Q) and the tube is
                # never uprighted faster than the lid folds (tilt = lid - 90 + alpha: the lid always leans alpha deg past
                # vertical toward the far side, so the press turns it shut); the hinge is pushed ahead on the circle about Q
                q = lid_deg(c); tp, tR = T_("tube", c); qr = math.radians(q)
                Hm = tp + tR @ HINGE; u = tR @ np.array([math.sin(qr), 0.0, -math.cos(qr)]); L = SP["lidL"]; Q = Hm + L * u
                ztab = S["tz0"] - 0.0875
                _, Rs, _ = tube_pose(0.0, SP["psi"], spot=SP["spot"])
                yh = -Rs[:, 2]
                S["n_psv"] += 1
                if q <= SP["q_stand"] or S["n_psv"] > SP["psv_n"]:
                    Hf = np.array([Q[0], Q[1], ztab]) - L * yh + np.array([0, 0, 0.0015 - SP["dz_pr"]])
                    pf = (Hf - Rs @ HINGE, Rs)
                    G = AP.carry_goals(c, "R", "tube", [pf])
                    h.go(c, G[0], SP["sT"], "stand")
                    S["r"] = "press"
                    c.mark(skill="s11ai", event="stand", lid=round(q, 1), n=S["n_psv"], Q=np.round(Q, 3).tolist())
                    return None
                al_m = math.degrees(math.atan2(float(u @ yh), float(-u[2])))
                if Q[2] > ztab + 0.003:                                   # not on the table yet: descend
                    al_t, q_t, press = al_m, q, (Q[2] - ztab) + SP["r_pr"]
                    Ht = Hm - np.array([0, 0, min(press, 0.012)])
                    be_t = max(0.0, min(SP["beta"], q - 90.0 + al_m))
                else:
                    q_t = q - SP["dq"]
                    al_t = min(90.0, al_m + SP["dal"])
                    be_t = q_t - 90.0 + al_t
                    if be_t > SP["beta"]:
                        be_t = SP["beta"]; al_t = be_t - q_t + 90.0
                    be_t = max(0.0, be_t)
                    a_ = math.radians(al_t)
                    Ht = np.array([Q[0], Q[1], ztab]) - (L - SP["r_pr"]) * (math.sin(a_) * yh - math.cos(a_) * np.array([0, 0, 1.0]))
                pt = tube_pose(be_t, SP["psi"], H=Ht)
                G = AP.carry_goals(c, "R", "tube", [(pt[0], pt[1])])
                h.go(c, G[0], SP["psvT"], "psv")
                if S["n_psv"] % 2 == 1:
                    c.mark(skill="s11ai", event="psv", n=S["n_psv"], lid=round(q, 1), al=round(al_m, 1), be_t=round(be_t, 1), Qz_mm=round((Q[2] - ztab) * 1e3, 1))
            elif st == "to_press" and not h.moving:
                G = AP.carry_goals(c, "R", "tube", [(pp[0], pp[1]) for pp in S["poses"][1:]])
                c.mark(skill="s11ai", event="press", lid=round(lid_deg(c), 1), hinge=np.round(T_("tube", c)[0] + T_("tube", c)[1] @ HINGE, 3).tolist())
                h.grip_load = SP.get("rgl3", h.grip_load)        # a firmer pinch while the lid is pressed (the tube slid in the pinch)
                h.go_path(c, G, T=SP["pT2"], tag="press", held=("tube",), allow=("table",))
                S["r"] = "press"
            elif st == "press" and not h.moving:
                S["r"], S["t_pr"] = "pressed", t
                c.mark(skill="s11ai", event="pressed", lid=round(lid_deg(c), 1), tube_dz_mm=round((T_("tube", c)[0][2] - S["tz0"]) * 1e3, 1))
            elif st == "pressed" and t - S["t_pr"] > SP["pdw"]:
                h.fbias = None
                h._rel = (t, PP.commanded(c, list(h.q_open)))
                S["r"] = "release"
                c.mark(skill="s11ai", event="release", lid=round(lid_deg(c), 1))
            elif st == "release" and t - h._rel[0] > SP["relT"] + 0.1:
                W = cmd_wrist(c, "R")
                tp_, tR_ = T_("tube", c)
                sg = 1.0 if float(tR_[:, 1] @ (meas_wrist(c, "R")[0] - tp_)) > 0 else -1.0
                h.go(c, Pose(W.p + SP["ret_s"] * sg * tR_[:, 1] + np.array([0, 0, SP["ret_up"]]), W.R), SP["retT"], "retreat")
                S["r"] = "retreat"
            elif st == "retreat" and not h.moving:
                c.mark(skill="s11ai", event="r_done", lid=round(lid_deg(c), 1), tube_dz_mm=round((T_("tube", c)[0][2] - S["tz0"]) * 1e3, 1))
                return PP.Status.DONE
            return None

        rp = APHold("R", "tube", g_plates, goal_tube, flip=False, servo=False, effort=1.0, shape=shr, allow=("tube", "tube_plate_top", "tube_plate_bot"),
                    grip_load=SP["rgl"], k_grip=SP["kg"], squeeze_rate=0.06, open_margin=0.04, pre=0.06, apex=0.0, hover=0.0, timeout_s=60.0,
                    ap_kw={"trunk": "fixed", "posture": "adl"})
        rp.cb = r_cb

        # ---- L: index flips the lid tab (pad on an arc about the hinge) ------------------------------------------
        def lid_wps(c):
            from _lib import palmpress as PM
            hq = POINT("L")
            _, n_loc, _f = PM.heel_local(c, "L", hq)
            k = c.kin
            k.sync(c.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
            W = k.wrist("L")
            tip = np.asarray(W.R, float).T @ (np.asarray(k.fingertips("L")[1], float) - np.asarray(W.p, float))
            f_loc = FH.unit(np.asarray(W.R, float).T @ (np.asarray(k.fingertips("L")[1], float) - np.asarray(k.body_pose("LeftHandIndex3").p, float)))
            k.sync(c.obs["mj_qpos"])
            tipc = tip - 0.008 * f_loc
            Rw = FH.frame(f_loc, FH.unit(np.array(SP["lid_fw"], float)), n_loc, np.array(SP["lid_pw"], float))
            S["lid_pt"], S["lid_ko"] = tipc, FH.keep_outs(c, "L", table=True)
            r0 = np.array(SP["lid_r0"], float)

            def arc(th):
                a = math.radians(th)
                Ry = np.array([[math.cos(a), 0.0, -math.sin(a)], [0.0, 1.0, 0.0], [math.sin(a), 0.0, math.cos(a)]])   # R_y(-th)
                return HINGE + Ry @ r0

            def wp_at(loc):
                return lambda c_, loc=loc: (lambda tp, tR: tp + tR @ loc)(*T_("tube", c_))
            if SP.get("lprobe"):
                from _lib import posture as PO
                tp, tR = T_("tube", c)
                P = tp + tR @ arc(0.0)
                cands = {}
                for az in range(0, 360, 45):
                    for el in (-60, -30, 0, 30):
                        fw = np.array([math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))])
                        e1 = FH.unit(np.cross(fw, [0, 0, 1.0]) if abs(fw[2]) < 0.9 else np.cross(fw, [1.0, 0, 0]))
                        e2 = np.cross(fw, e1)
                        for rl in range(0, 360, 60):
                            pw = math.cos(math.radians(rl)) * e1 + math.sin(math.radians(rl)) * e2
                            R_ = FH.frame(f_loc, fw, n_loc, pw)
                            cands[(az, el, rl, tuple(np.round(pw, 2)))] = Pose(P - R_ @ tipc, R_)
                res = PO.natural_solve(c, "L", cands, hand_q=hq, keep_out=S["lid_ko"], backend="kin")
                print(res.table("LIDPROBE "), flush=True)
                for r in sorted(res.rows, key=lambda r: r.get("score", 0) if isinstance(r, dict) else 0)[:25]:
                    print("LIDROW", r, flush=True)
            S["lid_arc"], S["lid_Rw"] = arc, Rw
            wps = []
            for j, th in enumerate(SP["lid_th"]):
                wps.append({"p": wp_at(arc(th + (SP["lid_lead"] if j else 0.0))), "R": Rw, "T": SP["lid_T"] if j else 0.5, "servo": 1 if j == 0 else 0, "restart": False})
            return wps

        def lid_pre(c):
            lid_wps(c)
            tp, tR = T_("tube", c)
            return Pose(tp + tR @ (S["lid_arc"](0.0) + np.array(SP["lid_pre"])) - S["lid_Rw"] @ S["lid_pt"], S["lid_Rw"])

        def lid_until(c):
            if lid_deg(c) > SP["lid_end"] and "lid_done" not in S:
                S["lid_done"] = c.t
                c.mark(skill="s11ab", event="lid_done", deg=round(lid_deg(c), 1))
            return "lid_done" in S and c.t - S["lid_done"] > 0.15

        def out_wps(c):
            p, R = meas_wrist(c, "L")
            return [{"p": p + R @ S["lid_pt"] + np.array(SP["lid_out"]), "R": R, "T": 0.6}]

        steps = [Step("R_pick", rp, lane="R"),
                 Step("L_reach", APPath("L", lid_pre, POINT("L"), allow=("tube", "tube_part"), name="l_reach", ap_kw=SP.get("lr_kw")), lane="L", when=lambda c: "r_held" in S),
                 Step("L_lid", TipServo("L", lid_wps, lambda c: S["lid_pt"], POINT("L"), ko=lambda c: S["lid_ko"], until=lid_until, name="lid_open"),
                      lane="L", after="L_reach"),
                 Step("L_out", TipServo("L", out_wps, lambda c: S["lid_pt"], POINT("L"), ko=lambda c: S["lid_ko"], name="lid_out"), lane="L", after="L_lid")]
        if SP["stage"] <= 1:
            return Plan(*steps)

        # ---- L: one handle_pinch: cup -> lift -> bristles-up hold --------------------------------------------------
        def g_brush(c):
            bp, bR = T_("brush", c)
            w = 0.013
            phi = math.radians(SP["bu"])
            u = -math.cos(phi) * bR[:, 1] + math.sin(phi) * bR[:, 2]
            cc = bp + bR @ np.array([SP["bs"], 0.0, 0.0065])
            g = PP.handle_pinch(c, "L", cc, u, bR[:, 0], w, fingers=SP["bnf"], shape=shl, toward=S.get("b_toward", cc - S["wL0"]))
            if SP.get("uprobe") and c.t > 2 and "uprobe_done" not in S:
                S["uprobe_done"] = 1
                hx = np.array([math.cos(math.radians(SP["hyaw"])), math.sin(math.radians(SP["hyaw"])), 0.0])
                Rb = np.stack([hx, [0, 0, 1.0], np.cross(hx, [0, 0, 1.0])], 1)
                pb = np.array(SP["hold"], float) - Rb @ BR_TOP
                dR = Rb @ bR.T
                for s_ in SP.get("up_s", [0.03, 0.035, 0.04, 0.045]):
                    for ph in SP.get("up_phi", list(range(150, 301, 15))):
                        for nf in SP.get("up_nf", [2]):
                            for tw in (1, -1):
                                u_ = -math.cos(math.radians(ph)) * bR[:, 1] + math.sin(math.radians(ph)) * bR[:, 2]
                                cc_ = bp + bR @ np.array([s_, 0.0, 0.0065])
                                g_ = PP.handle_pinch(c, "L", cc_, u_, bR[:, 0], w, fingers=nf, shape=shl, toward=tw * S["b_toward"])
                                Wg = PP._wrist_pose(shl, g_["w"], g_["c"], g_["u"], g_["a"])
                                hq_ = shl.q(g_["w"] + SP["bom"], nf)
                                Wp = Pose(Wg.p - SP.get("bpre", 0.06) * g_["a"], Wg.R)
                                out = []
                                for nm, Wx, al in (("pre", Wp, ()), ("grasp", Wg, ("brush",)), ("hold", Pose(pb + dR @ (Wg.p - bp), dR @ Wg.R), ("brush",))):
                                    try:
                                        rr = AP.plan_path(c, "L", [Wx], hand_q=hq_ if nm != "hold" else shl.q(g_["w"], nf), allow=al, trunk="fixed", posture="adl", goals_only=True)
                                        gg = rr.report["goals"][0]
                                        po = gg.get("posture")
                                        bl = (gg.get("why") or {}).get("blockers", [])
                                        out.append(f"{nm} {gg.get('err_mm')} pc {po.get('cost') if isinstance(po, dict) else po} {str(bl[0].get('what'))[:60] if bl else ''}")
                                    except Exception as ex:
                                        out.append(f"{nm} EXC {str(ex)[:60]}")
                                print(f"UPROBE s {s_} phi {ph} nf {nf} tw {tw} a {np.round(g_['a'], 2).tolist()} | " + " | ".join(out), flush=True)
            if SP.get("bprobe") and c.t > 2:
                W = PP._wrist_pose(shl, g["w"], g["c"], g["u"], g["a"])
                res = AP.plan_path(c, "L", [W], hand_q=shl.q(g["w"], SP["bnf"]), allow=("brush",), trunk="fixed", posture="adl", goals_only=True)
                print("BPROBE2 t", round(c.t, 2), "c", np.round(g["c"], 4).tolist(), "u", np.round(g["u"], 3).tolist(), "a", np.round(g["a"], 3).tolist(), "W", np.round(W.p, 3).tolist(), "err", res.report["goals"][0].get("err_mm"), flush=True)
                print(AP.table(res.report, tag="BPROBE2 "), flush=True)
            return g

        def goal_brush(c):
            bp, bR = T_("brush", c)
            if SP.get("baxial", 1):              # draw the brush out along its own axis (the cup rim then never levers it in the pinch)
                return Pose(bp + SP["blift"] * bR[:, 0], bR)
            return Pose(bp + np.array([0.0, 0.0, SP["blift"]]), bR)

        def l_cb(c, h):
            if "l_hold_go" not in S or (SP.get("hfix") and not h.moving and "hfix_go" not in S and "brush_ready" not in S):
                if "l_hold_go" in S:              # corrective sub-movement: the brush turned in the pinch on the way -> re-aim from obs
                    S["hfix_go"] = c.t
                    bp, bR = T_("brush", c)
                    top = bp + bR @ BR_TOP
                    c.mark(skill="s11ag", event="hfix", top_err_mm=np.round((top - np.array(SP["hold"])) * 1e3, 1).tolist(),
                           up_deg=round(math.degrees(math.acos(float(np.clip(bR[2, 1], -1, 1)))), 1))
                S["l_hold_go"] = S.get("l_hold_go", c.t)
                bp, bR = T_("brush", c)
                pm, Rm = meas_wrist(c, "L")
                W = cmd_wrist(c, "L")
                hx = np.array([math.cos(math.radians(SP["hyaw"])), math.sin(math.radians(SP["hyaw"])), 0.0])
                Rb = np.stack([hx, [0, 0, 1.0], np.cross(hx, [0, 0, 1.0])], 1)
                if SP.get("hroll") and "hfix_go" not in S:   # pre-tilt the bristles about the handle against the measured in-pinch roll
                    a_ = math.radians(SP["hroll"]); K = np.array([[0, -hx[2], hx[1]], [hx[2], 0, -hx[0]], [-hx[1], hx[0], 0]])
                    Rb = (np.eye(3) + math.sin(a_) * K + (1 - math.cos(a_)) * K @ K) @ Rb
                pb = np.array(SP["hold"], float) - Rb @ BR_TOP
                dR = Rb @ bR.T                       # brush now -> brush at hold; the wrist moves rigidly with it (measured relation)
                Wd = Pose(pb + dR @ (pm - bp) + (W.p - pm), dR @ W.R)
                if SP.get("hpath", 1):
                    h.go_path(c, Wd, T=(SP.get("hfT", 1.0) if "hfix_go" in S else SP.get("hT")), tag="hfix" if "hfix_go" in S else "hold", held=("brush",))
                else:
                    h.go(c, Wd, SP.get("hT", 1.4), "hold")
            elif not h.moving and "brush_ready" in S and SP.get("lvl") and c.t - S.get("lvl_t", 0.0) > SP.get("lvl_dt", 0.4):
                S["lvl_t"] = c.t                     # keep the bristles level (obs): the pinch rolls slowly and the paste creeps downhill
                bp, bR = T_("brush", c)
                y = bR[:, 1]; ax_ = np.cross(y, [0.0, 0.0, 1.0]); sn = float(np.linalg.norm(ax_))
                ang = math.atan2(sn, float(y[2]))
                if math.degrees(ang) > SP["lvl"]:
                    k_ = ax_ / sn; K = np.array([[0, -k_[2], k_[1]], [k_[2], 0, -k_[0]], [-k_[1], k_[0], 0]])
                    dR = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
                    top = bp + bR @ BR_TOP
                    W = cmd_wrist(c, "L")
                    h.go(c, Pose(top + dR @ (W.p - top), dR @ W.R), SP.get("lvl_T", 0.35), "lvl")
            elif not h.moving and "brush_ready" not in S:
                S["brush_ready"] = c.t
                c.mark(skill="s11ab", event="brush_ready", top=np.round(T_("brush", c)[0] + T_("brush", c)[1] @ BR_TOP, 3).tolist())
            return None

        _hx = np.array([math.cos(math.radians(SP["hyaw"])), math.sin(math.radians(SP["hyaw"])), 0.0])
        S["tax"] = np.array(SP["nztax"], float) if SP.get("nztax") else np.cross([0.0, 0.0, 1.0], _hx)
        S["b_toward"] = np.array(SP.get("btw", [0.864, 0.282, -0.416]))     # pinned approach (world): the two roll solutions near-tie
        if SP.get("bprobe"):
            g = g_brush(ctx)
            for sg in (1.0, -1.0):
                W = PP._wrist_pose(shl, g["w"], g["c"], sg * g["u"], g["a"])
                res = AP.plan_path(ctx, "L", [W], hand_q=shl.q(g["w"], SP["bnf"]), allow=("brush",), trunk="fixed", posture="adl", goals_only=True)
                gg = res.report["goals"][0]
                print("BPROBE sg", sg, "c", np.round(g["c"], 4).tolist(), "u", np.round(g["u"], 3).tolist(), "a", np.round(g["a"], 3).tolist(), "W", np.round(W.p, 3).tolist(), "err", gg.get("err_mm"), flush=True)
        lp = APHold("L", "brush", g_brush, goal_brush, flip=False, servo=False, effort=1.0, shape=shl, grip_load=SP["bgl"], k_grip=SP["kg"],
                    squeeze_rate=0.06, open_margin=SP["bom"], pre=SP.get("bpre", 0.06), apex=0.0, hover=0.0, timeout_s=60.0, ap_kw={"trunk": "fixed", "posture": "adl"},
                    allow=("brush",), ap_split=True, ap_dwell=SP.get("bdw", 0.3), hold=SP.get("bhold"))
        lp.cb = l_cb
        steps.append(Step("L_pick", lp, lane="L", after="L_out"))
        if SP["stage"] >= 3:
            steps.append(Step("R_home", JH.JointHome("R", T=SP.get("homeT", 1.6), retreat=SP.get("hret", "up"), scene=("tube", "brush", "cup")), lane="R", after="R_pick"))
        return Plan(*steps)
