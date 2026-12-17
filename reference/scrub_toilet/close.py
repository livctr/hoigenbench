"""scrub_toilet: lid down + hands home.
close: the LEFT hand reaches over the raised lid's top edge (four fingers hooked behind it, palm down), draws the edge
forward along the hinge arc to CL_TH1 deg and lifts off; the lid then comes down on its own hinge damper (scene: damping
3 N m s / rad, gravity torque <= 2.3 N m: terminal speed <= 43 deg/s). One whole-body reach, one minimum-jerk sweep.
home: every commanded joint back to its value at t = 0 (one minimum-jerk sweep, joint space)."""
from __future__ import annotations

import math
import os

import numpy as np

import lid as LID
import scrub as SC
from arcreach import PoseReach, mj
from hoigenbench.skills.context import Skill, Status

E = lambda k, d: float(os.environ.get(k, d))  # noqa: E731
D = math.radians
PAD = "LeftHandIndex4"
FROM_BACK = lambda: os.environ.get("ST_FROM", "lid") in ("lid", "brush", "scrub", "back")  # noqa: E731
_H: dict = {}
# the close chain's hip / knee flexion per knot 1..10 (deg; a dev run's own chain, made monotone over the last three knots)
HPROF = "66.6,71.2,61.8,54.4,47.8,42.1,37.9,32,26,19.8"
KPROF = "29.3,30.9,27.4,24.5,21.8,19.5,17.7,15,12.5,10.1"


def save_home(ctx):
    _H["q"] = {n: float(ctx.cmd.targets[i]) for n, i in ctx.cmd.index.items()}
    if os.environ.get("CL_HOME_OUT"):                       # dev only
        import json
        json.dump(_H["q"], open(os.environ["CL_HOME_OUT"], "w"))


def home_q(ctx):
    if "q" not in _H and os.environ.get("CL_HOME_JSON"):    # dev resume only
        import json
        _H["q"] = json.load(open(os.environ["CL_HOME_JSON"]))
    return _H["q"]


class StandReach(PoseReach):
    """PoseReach planned from the standing posture (as scrub.HeldReach: started from a deep bend the planner stays in it).
    CL_SEED=1: knot 1 (over the lid's edge) is solved first and knot 0 is seeded from it, so the body goes from the
    brush-return bend straight into the reach (before: knot 0 solved from the upright seed, 69 mm short at hip 10 deg, and
    the body rose, bowed 60 deg in 0.9 s and came back up). Timing (CL_TA / CL_TB): two minimum-jerk sweeps, present
    posture -> hook on the edge, then the draw along the hinge arc; they meet at rest where the legs and trunk reverse."""
    _pctx = SC.HeldReach._pctx

    def _prep(self, pl):
        SC.HeldReach._prep(self, pl)
        kmax = E("CL_KNEE", 0.0)
        if kmax > 0:
            for a in ("R_knee_flex", "L_knee_flex"):
                if a in pl.rng:
                    pl.rng[a] = (pl.rng[a][0], min(pl.rng[a][1], D(kmax)))
        tw = E("CL_TW", 0.0)                                 # trunk twist allowed both ways (prep: right shoulder forward only)
        if tw > 0:
            fr = {"Spine1_rot": 0.08, "Spine2_rot": 0.32, "Chest_rot": 0.60}
            for n in pl.names_more:
                if n in fr:
                    pl.rng[n] = (-D(tw) * fr[n], D(tw) * fr[n])
        spf = E("CL_SPF", 0.0)
        if spf > 0:
            for n in pl.names_sp:
                pl.rng[n] = (pl.rng[n][0], D(spf) / 3)

    def _x0(self, pl, scan=True):
        if scan and os.environ.get("CL_SCAN"):
            self._scan(self._ctx)
        x = pl.x0()
        if E("CL_SEED", 0) <= 0:
            return x
        prev = pl.palm().copy()
        for i, n in ((0, 4), (1, 2)):                       # as before: knot 0 from the standing seed, then knot 1
            tgt, orient = self.approach[i]
            for k in range(1, n + 1):
                r = self._solve(pl, (1 - k / n) * prev + (k / n) * np.asarray(tgt, float), orient, x)
                x = r["x"]
            prev = np.asarray(tgt, float)
        return x                                            # the planner now stands in knot 1's posture: knot 0 starts there

    def _scan(self, ctx):
        if True:                                            # dev only: plan rows of several variants, then stop
            import arcreach as AR
            for var in os.environ["CL_SCAN"].split(";"):
                kv = dict(x.split("=") for x in var.split(",") if x)
                os.environ.update(kv)
                self.approach = list(self._app_fn(ctx))
                self._ctx = ctx
                pl = AR.RR.RimReachPlanner(self._pctx(ctx), **self.pkw)
                self._prep(pl)
                ref = ((ctx.obs or {}).get("extra") or {}).get("stance_ref")
                self.ref = float(ref[0]) if ref is not None else pl.com_ap()
                x = self._x0(pl, scan=False)
                rows = []
                for i in (1, 2, 0, 3, 6, 9):
                    tgt, orient = self.approach[i]
                    r = self._solve(pl, tgt, orient, x if i != 0 else rows[0][1])
                    rot = sum(float(r["targets"].get(n_, 0.0)) for n_ in ("Spine1_rot", "Spine2_rot", "Chest_rot"))
                    if i != 0:
                        x = r["x"]
                    rows.append((i, r["x"], r))
                    sh = pl.d.xpos[pl.m.body("LeftArm").id]
                    print("SCAN", var, "k", i, "err", round(1e3 * r["err_m"]["L"], 1), "or", r["orient_err_deg"], "pitch", round(math.degrees(r["x"][2]), 1),
                          "hip", round(math.degrees(r["x"][3]), 1), "knee", round(math.degrees(r["x"][4]), 1), "sp", round(math.degrees(sum(r["x"][6:9])), 1),
                          "dz", round(float(r["x"][1]), 3), "sh", np.round(sh, 3).tolist(), "elbow", round(math.degrees(r["x"][11]), 1),
                          "com", round(float(r["com_ap"]) - self.ref, 3), "self", round(1e3 * r["self_clear_m"], 1), "rot", round(math.degrees(rot), 1), flush=True)
            raise SystemExit(0)
    def _solve(self, pl, tgt, orient, x):
        hp, kp = os.environ.get("CL_HPROF", HPROF), os.environ.get("CL_KPROF", KPROF)
        if hp and hp != "0":
            # hip (and knee) flexion PRESCRIBED per knot (corridor +-2 deg), as the carry: the free chain lands in
            # another basin after an upstream change (knees 5 deg straighter, hips 38 -> 47 -> 20 over the last knots,
            # margin -3.5 mm; the earlier chain, tabulated here, fell monotonically 66 -> 11 and kept +23 mm).
            if not hasattr(self, "_rng0"):
                self._rng0 = {}
            d = [float(np.linalg.norm(np.asarray(tgt, float) - np.asarray(k_[0], float))) for k_ in self.approach]
            i = int(np.argmin(d))
            x = np.array(x, float)
            for key, ix, tabs in (("hip_flex", 3, hp), ("knee_flex", 4, kp)):
                if not tabs or tabs == "0":
                    continue
                tab = [float(v) for v in tabs.split(",")]
                nm = [a_ for a_, _b in pl.names_sym if key in a_][0]
                self._rng0.setdefault(nm, pl.rng[nm])
                if d[i] < 1e-4 and 1 <= i < len(tab) + 1:
                    h = D(tab[i - 1])
                    pl.rng[nm] = (h - 0.035, h + 0.035)
                    x[ix] = float(np.clip(x[ix], h - 0.03, h + 0.03))
                else:
                    pl.rng[nm] = self._rng0[nm]
        ref0, cb = self.ref, E("CL_COMB", 0.0)               # COM reference CL_COMB m further forward for this chain (the bowed
        self.ref = ref0 + cb                                 # body sat 25-29 mm from the heel-side edge of the base, 0 while rising)
        try:
            r = super()._solve(pl, tgt, orient, x)
        finally:
            self.ref = ref0
        self._rs.append((np.asarray(tgt, float).copy(), r["x"].copy()))
        return r

    def start(self, ctx):
        self._rs = []
        super().start(ctx)
        for nm, r0 in getattr(self, "_rng0", {}).items():      # the per-knot corridors end with the chain
            self.pl.rng[nm] = r0
        n = len(self.approach)
        if E("CL_TA", 3.6) > 0 and E("CL_TB", 4.0) > 0 and E("CL_K0ARM", 1) > 0:
            self.t_expected_end = self.t0 + E("CL_TA", 3.6) + E("CL_TB", 4.0) + self.arc_timeout + self.T_rel
        if E("CL_K0ARM", 1) > 0 and n > 1:
            # knot 0 (the hand above the lid, in front of it) keeps knot 1's legs and trunk; only the arm is re-solved
            import arcreach as AR
            pl = self.pl
            x1 = [x for t_, x in self._rs if np.allclose(t_, self.approach[1][0])][-1]
            free = [9, 10, 11] + [pl.i_more + k_ for k_, n_ in enumerate(pl.names_more) if n_.startswith(self.side + "_")]
            p0, p1 = (np.asarray(self.approach[i][0], float) for i in (0, 1))
            nv = int(E("CL_NV", 2))                         # + nv arm-only knots on the straight line knot 0 -> knot 1
            via, x = [], x1
            for k in range(nv + 1):
                a_ = k / (nv + 1)
                orient = self.approach[0][1] if k == 0 else self.approach[1][1]
                pl.orient = []
                for o_ in orient or []:
                    o2 = dict(o_)
                    o2["_b"] = pl.m.body(o2["body"]).id
                    pl.orient.append(o2)
                lift = np.array([0.0, 0.0, E("CL_VLIFT", 0.08)])   # the bent body sits ~3 deg under its command: the hand ran 4 cm low
                r = AR.RR.solve(pl, ((1 - a_) * p0 + a_ * p1 + lift,), self.ref, x_init=x, free=free)
                x = r["x"] if k > 0 else x1                 # each via from knot 1's own arm (the nearer branch), knot 0 first
                print("CLOSE via", k, "arm-only on knot 1's body: err mm", round(1e3 * r["err_m"][self.side], 1), "orient", r["orient_err_deg"],
                      "self mm", round(1e3 * r["self_clear_m"], 1), "elbow", round(math.degrees(r["x"][11]), 1), flush=True)
                via.append(dict(r["targets"]))
            self.app = [self.app[0]] + via + self.app[2:]
            if E("CL_K1LIFT", 0.06) > 0:                     # knot 1 itself higher over the edge (arm only): the thumb base met the lid at speed
                r = AR.RR.solve(pl, (p1 + np.array([0.0, 0.0, E("CL_K1LIFT", 0.06)]),), self.ref, x_init=x1, free=free)
                print("CLOSE knot 1 lifted: err mm", round(1e3 * r["err_m"][self.side], 1), "orient", r["orient_err_deg"], flush=True)
                self.app[1 + len(via)] = dict(r["targets"])
            self._ka = 3 + nv
        else:
            self._ka = min(3, n)
                               # app index of the hook knot (q0, k0, k1, k2)
        if self.log is not None:
            for nm in ("R_hip_flex", "R_knee_flex", "Spine1_lat", "Chest_rot", "L_shoulder_flex", "L_elbow_flex"):
                if nm in self.app[0]:
                    print("CLQ", nm, [round(math.degrees(q[nm]), 1) for q in self.app], flush=True)

    @staticmethod
    def _at(P, s, u):
        i = int(np.clip(np.searchsorted(s, u, side="right") - 1, 0, len(P) - 2))
        a = float(np.clip((u - s[i]) / max(s[i + 1] - s[i], 1e-9), 0.0, 1.0))
        return {k: (1 - a) * P[i][k] + a * P[i + 1][k] for k in P[0]}

    def _times(self):
        """Knot parameters of the two sweeps. A: by joint-space length up to knot 1 (hand over the edge) at CL_U1, the
        lowering onto the edge in the rest (the hand arrives over the lid slowly). B: each leg's share = the time it
        needs at the rate bounds (legs / pelvis CL_VLEG, summed trunk per axis CL_VTR, arm CL_VARM deg/s)."""
        A, B = self.app[:self._ka + 1], self.app[self._ka:]
        keys = list(A[0])
        M = np.array([[q[k] for k in keys] for q in A])
        seg = np.linalg.norm(np.diff(M, axis=0), axis=1)
        u1 = E("CL_U1", 0.8)
        sa = np.r_[0.0, np.cumsum(seg[:-1]) / max(float(seg[:-1].sum()), 1e-9) * u1, 1.0]
        vl, vt, va = D(E("CL_VLEG", 25.0)), D(E("CL_VTR", 20.0)), D(E("CL_VARM", 90.0))
        tr = [[k for k in keys if k.endswith(ax) and k.split("_")[0] in ("Spine1", "Spine2", "Chest")] for ax in ("_flex", "_lat", "_rot")]
        d = []
        P = [np.asarray(k_[0], float) for k_ in self.approach[2:]]          # the hand's knot points of sweep B
        vh = E("CL_VHAND", 0.15)
        for i_, (q0, q1) in enumerate(zip(B[:-1], B[1:])):
            c = [abs(q1[k] - q0[k]) / (vl if ("hip" in k or "knee" in k or "ankle" in k) else va) for k in keys
                 if k.split("_")[0] not in ("Spine1", "Spine2", "Chest")]
            c += [abs(sum(q1[k] - q0[k] for k in g)) / vt for g in tr if g]
            if len(P) == len(B):
                c.append(float(np.linalg.norm(P[i_ + 1] - P[i_])) / vh)
            d.append(max(max(c), 1e-3))
        sb = np.r_[0.0, np.cumsum(d)] / float(np.sum(d))
        print("CLOSE timing: A knots at", np.round(sa, 2).tolist(), "B legs need s", np.round(d, 2).tolist(), "sum", round(float(np.sum(d)), 2), flush=True)
        return A, sa, B, sb

    @staticmethod
    def _prof(x, r):
        """0 -> 1 with a smooth start and stop (ramps r of the time each, cubic speed ramps) and a constant-speed middle:
        peak speed 1 / (1 - r) of the mean (a minimum-jerk sweep: 1.875)."""
        x = float(np.clip(x, 0.0, 1.0))
        g = lambda y: r * (y ** 3 - 0.5 * y ** 4)           # noqa: E731  integral of 3 y^2 - 2 y^3 over the ramp
        if x < r:
            v = g(x / r)
        elif x <= 1 - r:
            v = 0.5 * r + (x - r)
        else:
            v = (1 - r) - g((1 - x) / r)
        return v / (1 - r)

    def step(self, ctx):
        ta, tb = E("CL_TA", 3.6), E("CL_TB", 4.0)
        if self.phase != "app" or ta <= 0 or tb <= 0 or E("CL_K0ARM", 1) <= 0:
            return super().step(ctx)
        if not hasattr(self, "_tm"):
            self._tm = self._times()
        A, sa, B, sb = self._tm
        t = float(ctx.t) - self.t0
        if t <= ta:
            q = self._at(A, sa, mj(t / ta))
        else:
            q = self._at(B, sb, self._prof((t - ta) / tb, E("CL_RAMP", 0.35)))
        self._apply(ctx, q)
        if self.hand_cmd:
            w = mj(t / max(E("CL_THAND", 0.6) * ta, 1e-3))
            for n_, v in self.hand_cmd.items():
                ctx.cmd.set(n_, self.hand0[n_] + w * (v - self.hand0[n_]))
        if t >= ta + tb + self.dwell:
            self.phase, self.t0 = "arc", float(ctx.t)
        return Status.RUNNING


def hook_cmd(ctx):
    c, m = D(E("CL_CURL", 80)), D(E("CL_MCP", 5))
    q = {}
    for f in ("index", "middle", "ring", "little"):
        q[f"L_{f}_mcp_flex"], q[f"L_{f}_curl"] = m, c
    q.update({"L_thumb_cmc_abd": D(-25), "L_thumb_cmc_flex": D(20), "L_thumb_cmc_opp": 0.0, "L_thumb_mcp_flex": D(10), "L_thumb_ip_flex": D(10)})
    return q


def close_knots(ctx):
    ex = ctx.obs.get("extra") or {}
    th0 = float(ex.get("toilet_lid_q", D(102)))
    th1, kh = D(E("CL_TH1", 65)), E("CL_KH", 0.5)
    X = E("CL_X", -0.05)
    a_h, b_h = LID.A_EDGE - E("CL_AIN", -0.015), LID.B_TOP + E("CL_B", -0.008)   # v3: the top face is LID.B_TOP (v2: 0.001)

    def ornt(th):
        t = th0 + kh * (th - th0)
        return [{"body": PAD, "local": [1.0, 0, 0], "world": list(-LID.u_(t)), "w": 2.0},
                {"body": PAD, "local": [0, 0, -1.0], "world": list(-LID.n_(t)), "w": E("CL_WN", 1.0)}]
    K = [(LID.lid_pt(th0, LID.A_EDGE + 0.06, -0.10, X), ornt(th0)),
         (LID.lid_pt(th0, LID.A_EDGE + 0.05, E("CL_BB", 0.035), X), ornt(th0)),
         (LID.lid_pt(th0, a_h, E("CL_BB", 0.035), X), ornt(th0))]
    n = int(E("CL_N", 6))
    for i in range(n + 1):
        th = th0 + (th1 - th0) * i / n
        K.append((LID.lid_pt(th, a_h, b_h, X), ornt(th)))
    K.append((LID.lid_pt(th1, LID.A_EDGE + 0.05, 0.05, X), ornt(th1)))
    print("CLOSE lid deg", round(math.degrees(th0), 1), "knots", [np.round(k[0], 3).tolist() for k in K], flush=True)
    return K


class Home(Skill):
    """All commanded joints from their present targets to the t = 0 targets, one minimum-jerk sweep."""

    def __init__(self, T=3.5, settle=0.5, name="home"):
        self.T, self.settle, self.name = float(T), float(settle), name
        self.claims = ("legs", "trunk", "L_arm", "L_hand", "R_arm", "R_hand")

    def start(self, ctx):
        self.q1 = dict(home_q(ctx))
        self.q0 = {n: float(ctx.cmd.targets[ctx.cmd.index[n]]) for n in self.q1 if n in ctx.cmd.index}
        self.t0 = float(ctx.t)
        self.t_expected_end = self.t0 + self.T + self.settle
        big = sorted(((abs(self.q1[n] - v), n) for n, v in self.q0.items()), reverse=True)[:5]
        print("HOME start", round(ctx.t, 2), "largest moves deg", [(n, round(math.degrees(d), 1)) for d, n in big], flush=True)

    def step(self, ctx):
        t = float(ctx.t) - self.t0
        w = mj(t / self.T)
        for n, v in self.q0.items():
            ctx.cmd.set(n, v + w * (self.q1[n] - v))
        for g in ("L_arm", "R_arm"):
            ctx.cmd.stiff(g, 1.0)
        return Status.DONE if t >= self.T + self.settle else Status.RUNNING


def lid_dbg(ctx):
    ex = ctx.obs.get("extra") or {}
    f = {f'{c["a"]}>{c["b"]}': round(float(c["force"]), 1) for c in ctx.obs["contacts"]
         if "toilet_lid" in (c["a"], c["b"]) or "toilet_seat" in (c["a"], c["b"])}
    print("LID at", round(ctx.t, 2), "deg", round(math.degrees(ex.get("toilet_lid_q", 0.0)), 1), "contacts", f, flush=True)


class LidLog(Skill):
    def __init__(self, every=0.25, name="lid_log"):
        self.every, self.name, self.claims = every, name, ()

    def start(self, ctx):
        self.tn = float(ctx.t); self.t_expected_end = ctx.t + 1e6

    def step(self, ctx):
        if ctx.t >= self.tn - 1e-9:
            self.tn += self.every
            lid_dbg(ctx)
        return Status.RUNNING


def close_steps(Call):
    sg = ["toilet_seat_front", "toilet_seat_l", "toilet_seat_r", "brush_handle", "brush_disk"]
    S = []
    if E("CL_LOG", 0) > 0:
        S.append(("lid_log", LidLog(), "lidlog"))
    if E("CL_RPAR", 1) > 0:                                  # the right arm leaves the brush for a hang 0.35 rad out while the body turns to the lid
        from _lib import finehand as FH

        def r_knots(c):
            h = home_q(c)
            q = {n: v for n, v in h.items() if n.startswith("R_") and n in c.cmd.index}
            q["R_shoulder_abd"] = q["R_shoulder_abd"] + E("CL_RABD", 0.35)
            q["R_elbow_flex"] = q["R_elbow_flex"] + E("CL_RELB", 0.3)
            via = os.environ.get("CL_RVIA", "53,-16,64,8;47,12,55,14")
            if not via or via == "0":
                return [q]
            # via knots "flex,abd,rot,elbow" (deg, absolute) before the hang: the straight joint path abducted the arm
            # while the hand was still beside the brush and the little finger swept the handle (tilted 32 deg, X5 lost)
            from hoigenbench.skills.reach import commanded
            q0 = commanded(c, list(q))
            V = [[D(float(v)) for v in k_.split(",")] for k_ in via.split(";")]
            K = []
            for i_, v in enumerate(V):
                a_ = (i_ + 1) / (len(V) + 1)
                k_ = {n: (1 - a_) * q0[n] + a_ * q[n] for n in q}
                k_.update(dict(zip(("R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot", "R_elbow_flex"), v)))
                for n in q:                                   # the fingers stay as they are until the last leg
                    if any(f in n for f in ("thumb", "index", "middle", "ring", "little")):
                        k_[n] = q0[n]
                K.append(k_)
            return K + [q]
        S.append(("R_away", FH.JointPath("R", r_knots, E("CL_TR", 3.0), name="R_away", claims=("R_arm", "R_hand"), stiff={"R_arm": 1.0}), "Rc",
                  ({"after": "ret_back"} if FROM_BACK() else {})))
    S.append(("close", StandReach("L", close_knots, hand_fn=hook_cmd, point=(PAD, [E("CL_PX", 0.005), 0.0, 0.0]), T_app=E("CL_T", 6.0),
                                  scene_geoms=sg, log=True, com_bias=0.0, corr_iters=0, dwell=0.0, stiff={"L_arm": 1.0, "L_hand": 1.0},
                                  name="close"), "M"))
    S.append(("close_dbg", Call(lid_dbg), "M"))
    return S


def home_steps(Call):
    return [("home", Home(E("CL_TH", 3.5)), "M"), ("home_dbg", Call(lid_dbg), "M")]
