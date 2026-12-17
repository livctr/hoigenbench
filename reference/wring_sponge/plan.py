"""Reference plan for wring_sponge v2 (ADL-064, seated; sponge 84 mm behind the basin's front wall),
2026-11-24. Official start: total 85.10, all events E1-E7; h1-h5: 2 of 5.

One right-hand movement chain on _lib/pickplace.PinchPickPlace (subclass WringPP below, plan-local):
  1. reach: the hand rises in front of its own shoulder, crosses the front rim high (via), comes down on the sponge;
     the trunk holds a 24 deg seated lean. Pinch from above across the 72 mm width: thumb on the near long edge, index
     (and middle) on the far one.
  2. lift, nearly straight up and a little toward the basin's middle. Held by two pads off the middle of its length,
     the sponge swings about the pinch line and HANGS, long axis vertical. Near the carry's apex the clock slows to a
     stop and the WHOLE HAND closes on it (all four fingers curl in against the thumb, pad aperture SQ_AP): volume
     ~51-56 % for ~0.8 s at ~30-35 N; the hand opens back to the holding pinch and the clock runs on (one squeeze).
  3. the carry ends over the caddy with the hand in its pick orientation; the hanging sponge is lowered end first into
     the basket, WALL_D from the wall toward the basin's middle; the hand leans its top toward that wall (LEAN_D) and
     lets go: the sponge stands on its end, large faces vertical.
  4. return: the measured way in replayed backwards (arm, trunk, idle arm; PCHIP through the samples), then the gated
     library Home for the last centimetres.

Known gaps: only the thumb and ONE finger carry the hanging sponge (rubric C1 0/6 and M8 0/2: its grasp needs the thumb
and two fingers, first met in the squeeze); the left hand moves ~14 cm off the lap while the trunk leans (M3 0/3); the
sponge stands free on its 14 mm end (not leaning on the wall); HANG is a measured constant.

The sponge is a flex whose object frame is a corner node without orientation, so its centre and axes are read from
obs["extra"]["sponge_verts"]. Dev overrides by env S9N_* / S9R_* (S9P_*: the nudge, off by default, old layout).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import pickplace as PP  # noqa: E402
from hoigenbench.harness.policy import PlanPolicy  # noqa: E402
from hoigenbench.skills.context import Status  # noqa: E402
from hoigenbench.skills.executor import Plan, Step  # noqa: E402
from hoigenbench.skills.kin import Pose  # noqa: E402
from hoigenbench.skills.reach import Home  # noqa: E402

_f = lambda k, d: float(os.environ.get(k, d))
PSI, LEAN, DB, DROP = _f("S9N_PSI", "35"), _f("S9N_LEAN", "24"), _f("S9N_DB", "0.0"), _f("S9N_DROP", "0.035")
SQ_AP, SQ_AT, SQ_T = _f("S9N_SQ_AP", "0.004"), _f("S9N_SQ_AT", "0.45"), eval(os.environ.get("S9N_SQ_T", "(0.5, 0.5, 0.4)"))
NF = int(_f("S9N_NF", "2"))
GZ, TILT, GY = _f("S9N_GZ", "0.016"), _f("S9N_TILT", "0"), _f("S9N_GY", "-0.004")
# the nudge (the sponge lies 24 mm from the basin's front wall: a pinch there puts the wrist on the rim)
D_N, BETA, WALL_Y = _f("S9P_D", "0.0"), _f("S9P_BETA", "0"), _f("S9P_WALL", "0.09")
N_MCP, N_CURL, N_LEANDEG = _f("S9P_MCP", "0.15"), _f("S9P_CURL", "0.2"), _f("S9P_LEAN", "24")
N_AB = eval(os.environ.get("S9P_AB", "(0.03, 0.135, -35.0)"))       # the knot above the gap: tips +y m, height m, extra tilt deg
N_PB = _f("S9P_PB", "-12")                 # deg: the fingers' tilt change by the end of the push (less wrist flexion)
N_WG, N_VZ = _f("S9P_WG", "-0.006"), _f("S9P_VZ", "0.03")
N_T = eval(os.environ.get("S9P_NT", "(0.9, 0.7, 1.0, 0.6, 1.1)"))     # s: via -> above, down, push, lift, -> pre
VIA_Z, VIA_M = _f("S9N_VIA_Z", "0.92"), _f("S9R_VIA_M", "0.0")
VIA_X = _f("S9R_VIA_X", "0.05")


def via(ctx):
    """Wrist waypoints of the reach: up behind the counter's edge, then over the basin's front rim high enough for
    the hanging fingers; the descent to the sponge is then vertical."""
    c, _ = sponge_frame(ctx)
    xs = float(ctx.kin.body_pose("RightArm").p[0]) + VIA_X          # the hand rises in front of its own shoulder (elbow down:
    xm = 0.5 * (xs + c[0] + 0.03)                                    # at the sponge's x the upper arm pressed on the chest, 130 N)
    return np.array([[xs, -0.16, VIA_Z - 0.04], [xm, -0.05, VIA_Z + VIA_M], [c[0] + 0.03, c[1] - 0.05, VIA_Z]][:: 1 if VIA_M >= 0 else 2])
WALL_D, PLACE_Y, CLEAR, LEAN_D = _f("S9R_WALL_D", "0.028"), _f("S9R_PLACE_Y", "0.0"), _f("S9R_CLEAR", "0.004"), _f("S9R_LEAN_D", "0.022")
HANG = eval(os.environ.get("S9R_HANG", "(-0.019, 0.008, -0.025)"))
RETRACE, RET_T, RET_HOP = int(_f("S9R_RETRACE", "1")), _f("S9R_RET_T", "3.2"), _f("S9R_RET_HOP", "4.0")
LEAN_T = _f("S9R_LEAN_T", "0.5")
NF_SQ = int(_f("S9R_NF_SQ", "4"))
MID = eval(os.environ.get("S9R_MID", "(-0.08, 0.0)"))


def mid_obj(ctx):
    """The sponge's (x, y) at the carry's apex: nearly straight up from where it lay, a little toward the basin's
    middle (a straight line to the caddy brushed the sponge on the caddy's wall while it was squeezed)."""
    return np.asarray(ctx.scene.obj(SP).pos, float)[:2] + np.asarray(MID)


KW = eval(os.environ.get("S9N_KW", "{}"))            # dev: PinchPickPlace overrides
HOME = eval(os.environ.get("S9N_HOME", "{}"))
SP, CADDY = "sponge", "caddy"
_M = PP._M


def sponge_frame(ctx):
    """(centre, R) of the sponge from its vertices: R's columns = long axis, width axis, thickness axis (world)."""
    V = np.asarray(ctx.obs["extra"][f"{SP}_verts"], float).reshape(-1, 3)
    f = ctx.info["constants"]["objects"][SP]["faces"]
    ax = lambda k: V[f["+" + k]].mean(0) - V[f["-" + k]].mean(0)
    x, y = ax("x"), ax("y")
    x /= np.linalg.norm(x)
    y -= (y @ x) * x
    y /= np.linalg.norm(y)
    return V.mean(0), np.stack([x, y, np.cross(x, y)], 1)


def grasp(ctx):
    c, R = sponge_frame(ctx)
    size = ctx.info["constants"]["objects"][SP]["size"]
    a = PP._M._exp(math.radians(TILT) * R[:, 1]) @ np.array([0.0, 0.0, -1.0])     # approach leaned about the pinch axis
    c = c + (GY + (0.0 if ctx.blackboard.get("s9p_nudged") else D_N)) * R[:, 1] * (1.0 if R[1, 1] > 0 else -1.0)   # where the nudge leaves it
    return {"c": c + np.array([0.0, 0.0, GZ]), "u": R[:, 1].copy(), "a": a, "w": float(size[1]), "fingers": NF}


def goal(ctx):
    """The object frame's pose at the touch-down. The hand keeps its pick orientation (R = I): held by the thumb and
    the index across its width, off the middle of its length, the sponge swings about the pinch line and HANGS with its
    long axis vertical (measured: large faces 0-15 deg from vertical in the carry). It is lowered end first into the
    basket, its lower end WALL_D from the inside of the basket's wall toward the basin's middle (the wall its face
    looks at), CLEAR above the basket floor; the hand then leans its top onto that wall (WringPP "lean") and lets go.
    HANG = the hanging sponge's centre relative to where a rigid carry would have it (hand frame = world at this
    orientation), measured in sim."""
    c0, _ = sponge_frame(ctx)
    size = ctx.info["constants"]["objects"][SP]["size"]
    box = np.asarray(ctx.info["constants"]["objects"][CADDY]["regions"]["interior"]["box_world"], float)
    tgt = np.array([box[0][0] + 0.5 * float(size[2]) + WALL_D, 0.5 * (box[0][1] + box[1][1]) + PLACE_Y,
                    box[0][2] + 0.5 * float(size[0]) + CLEAR])
    p0 = np.asarray(ctx.scene.obj(SP).pos, float)
    return Pose(p0 + tgt - c0 - np.asarray(HANG), np.eye(3))


class WringPP(PP.PinchPickPlace):
    """PinchPickPlace + a squeeze near the carry's apex (clock slowed to a stop, smooth) + a timed (not
    support-guarded) descent to the release pose: the sponge is let go above its resting place."""
    name = "pinch_pp"

    # ---- the nudge, inside the reach (one spline, no stop) ---------------------------------------------------
    def _nudge_plan(self, ctx):
        """The fingertips go down between the front wall and the sponge (flat hand, fingers pointing down, palm toward
        the body, the wrist over the basin) and the backs of the fingers slide the sponge D_N toward the basin's
        middle; the hand lifts and turns over into the pinch's pre pose. Knots are arm-only about the held trunk."""
        from _lib import palmpress as PM, finehand as FH, posescore as PS
        k, s = ctx.kin, self.side
        c, R = sponge_frame(ctx)
        size = np.asarray(ctx.info["constants"]["objects"][SP]["size"], float)
        floor, edge = float(c[2] - 0.5 * size[2]), float(c[1] - 0.5 * size[1])
        hq = self.q_flat = PM.flat_q(s, N_MCP, N_CURL)
        heel, n_loc, f_loc = PM.heel_local(ctx, s, hq)
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(hq); k._fk()
        W = k.wrist(s)
        tip = np.mean([W.R.T @ (k.body_pose(f"RightHand{f}4_pad").p - W.p) for f in ("Index", "Middle", "Ring")], 0)
        k.sync(ctx.obs["mj_qpos"])

        def pose(tw, beta):
            b = math.radians(beta)
            Rw = FH.frame(f_loc, np.array([0.0, -math.sin(b), -math.cos(b)]), n_loc, np.array([0.0, -math.cos(b), math.sin(b)]))
            return Pose(np.asarray(tw, float) - Rw @ tip, Rw)
        fing = PS._geoms(k, lambda b: b.startswith("RightHand") and any(f in b for f in ("Index", "Middle", "Ring", "Pinky")))
        hand = PS._geoms(k, lambda b: b.startswith("RightHand"))
        fa, tb = PS._geoms(k, lambda b: b == "RightForeArm"), PS._geoms(k, lambda b: b == "table")
        tp = self._hold["pick"]
        base = {**self.q_start, **tp}
        yg, z = 0.5 * (WALL_Y + edge), floor + 0.013
        rows = []

        top = floor + float(size[2])

        def sp_gap():
            """Clearance (m) of the finger parts below the sponge's top from its near edge plane (capsule samples)."""
            best = 9.0
            for gi in fing:
                cg, Rg, sz = k.d.geom_xpos[gi], k.d.geom_xmat[gi].reshape(3, 3), k.m.geom_size[gi]
                for u in np.linspace(-1.0, 1.0, 7):
                    pt = cg + u * (sz[1] if int(k.m.geom_type[gi]) == 3 else 0.0) * Rg[:, 2]
                    if pt[2] - sz[0] < top:
                        best = min(best, edge - (pt[1] + sz[0]))
            return best

        def solve(tag, P, b, restart=False):
            sol, q = self._arm_solve(ctx, P, hq, self.names, base=b, restart=restart)
            k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k.set_commanded({**q, **hq}); k._fk()
            g = {"floor": PS.plane_gap(k, fing, [0, 0, 1.0], floor)[0], "wall": PS.plane_gap(k, hand, [0, 1.0, 0], WALL_Y)[0],
                 "sp": sp_gap(), "fa_tb": PS.gap(k, fa, tb)[0]}
            r = PS.score(ctx, s, sol)
            rows.append(f"{tag} W {np.round(k.wrist(s).p, 3).tolist()} err {1e3 * sol.pos_err_m:.1f} "
                        + " ".join(f"{a} {1e3 * v:.0f}" for a, v in g.items()) + f" up {r['up_mm']:.0f} fa {r['fa_mm']:.0f} q "
                        + " ".join(str(v) for v in r.get("q", {}).values()))
            k.sync(ctx.obs["mj_qpos"])
            return q, g, float(sol.pos_err_m)
        x = float(c[0])
        q2, g, e = solve("down0", pose([x, yg, z], BETA), base, True)
        for _ in range(2):
            z += 0.003 - g["floor"]                               # the lowest finger 3 mm above the basin floor
            yg += N_WG - g["wall"]                                # this far off the front wall (< 0: sliding down it)
            q2, g, e2 = solve("down", pose([x, yg, z], BETA), q2)
        dy = max(g["sp"], 0.0) + D_N
        q3, _, e3 = solve("push", pose([x, yg + dy, z + 0.002], BETA + N_PB), q2)
        P1 = pose([x, yg + N_AB[0], floor + N_AB[1]], BETA + N_AB[2])
        q1, _, e1 = solve("above", P1, q2)
        q4, _, e4 = solve("lift", pose([x, yg + dy - 0.02, z + 0.05], BETA - 10.0), q3)
        k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
        W0 = k.wrist(s)
        k.sync(ctx.obs["mj_qpos"])
        Pv = Pose(np.array([0.5 * (P1.p[0] + W0.p[0]), -0.15, P1.p[2] + N_VZ]), _M._exp(0.5 * _M._rotvec(P1.R @ W0.R.T)) @ W0.R)
        qv, _, ev = solve("via", Pv, q1)
        self.n_err = max(e1, e2, e3, e4)
        for r in rows:
            print("NUDGE", r, flush=True)
        ctx.mark(skill=self.name, event="nudge_plan", rows=rows, err_mm=round(1e3 * self.n_err, 1))
        Tv, Td, Tp, Tl, Tq = N_T
        T0 = 0.9
        tm = [(0.0, T0), (0.65 * T0, Tv)]
        t1 = 0.65 * T0 + Tv
        tm += [(t1 - 0.15, Td), (t1 - 0.15 + Td, Tp), (t1 - 0.2 + Td + Tp, Tl)]
        t4 = t1 - 0.2 + Td + Tp + 0.7 * Tl
        tm += [(t4, Tq), (t4 + 0.93 * Tq, 0.6)]
        self._spl_reach = self._spline([self.q_start, qv, q1, q2, q3, q4, self.qs[0], self.qs[1]], tm)
        self.Tr = self._spl_reach.T
        self._n_t = {"flat": t1 - 0.15, "pushed": t1 - 0.15 + Td + Tp, "open": (t4 + 0.15, t4 + 0.8 * Tq)}
        hr = self._hold_reach
        hr["Tpre"] = t1 - 0.1
        hr["lead"] = min(hr["lead"], 0.4)
        self.t_expected_end = ctx.t + self.Tr + 0.6 + self.Tc + 1.5
        if os.environ.get("S9P_PLAN_ONLY"):
            raise SystemExit

    def start(self, ctx):
        super().start(ctx)
        self._n_t = None
        if D_N > 0 and not ctx.blackboard.get("s9p_nudged"):
            self._nudge_plan(ctx)

    def _regrasp(self, ctx):
        """After the push: the pinch's pre and grasp knots go where the sponge now IS (hold_fix re-solves the grasp knot)."""
        ctx.blackboard["s9p_nudged"] = True
        g = grasp(ctx)
        sgn = float(np.sign(self.g_sel["u"] @ np.asarray(g["u"], float)) or 1.0)
        Wg = PP._wrist_pose(self.shape, self.w, g["c"], sgn * np.asarray(g["u"], float), g["a"])
        d = Wg.p - self.poses[1].p
        self.poses[1] = Wg
        self.g_sel = {"c": np.asarray(g["c"], float), "u": sgn * np.asarray(g["u"], float), "a": np.asarray(g["a"], float)}
        ctx.mark(skill=self.name, event="regrasp", d_mm=np.round(1e3 * d, 1).tolist(), c=np.round(g["c"], 3).tolist())

    def _grip(self, ctx):
        if getattr(self, "_sq_ap", None) is not None:
            st = self._sq                                   # the other fingers close in with the squeeze (whole hand)
            u = (st["ap0"] - self._sq_ap) / max(st["ap0"] - SQ_AP, 1e-6)
            PP.write(ctx, PP.blend_q(self.shape.q(self._sq_ap, self.nf), self.shape.q(self._sq_ap, NF_SQ), min(1.0, 3.0 * u)))
            ctx.cmd.stiff(f"{self.side}_hand", 1.0)
            return
        super()._grip(ctx)

    def _squeeze(self, ctx):
        """Clock rate of the carry in [0, 1] and the squeeze's aperture command (None outside the squeeze)."""
        t = ctx.t
        st = getattr(self, "_sq", None)
        if st is None:
            if t - self.t0 < SQ_AT * self.Tc:
                return
            st = self._sq = {"t": t, "ap0": float(self.ap), "done": False}
            ctx.mark(skill=self.name, event="squeeze_start", ap_mm=round(self.ap * 1e3, 1))
        if st["done"]:
            return
        Tin, Th, Tout = SQ_T
        Tr = 0.35                                              # clock ramp down / up
        tau = t - st["t"]
        if tau < Tr:
            rate = 1.0 - _M.minjerk(tau / Tr)
        elif tau < Tr + Tin + Th + Tout:
            rate = 0.0
        else:
            rate = _M.minjerk(min(1.0, (tau - Tr - Tin - Th - Tout) / Tr))
        s = tau - 0.5 * Tr                                     # the squeeze starts while the hand is still slowing
        if s < 0:
            u = 0.0
        elif s < Tin:
            u = _M.minjerk(s / Tin)
        elif s < Tin + Th:
            u = 1.0
        else:
            u = 1.0 - _M.minjerk(min(1.0, (s - Tin - Th) / Tout))
        self._sq_ap = st["ap0"] + u * (SQ_AP - st["ap0"])
        if s >= Tin + Th + Tout:
            self._sq_ap = None
            self.ap = st["ap0"]
        if tau >= 2 * Tr + Tin + Th + Tout:
            st["done"] = True
            ctx.mark(skill=self.name, event="squeeze_end", F=round(self._F(ctx), 1))
        self.t0 += (1.0 - rate) * ctx.dt

    def step(self, ctx):
        if self.phase == "reach" and self._n_t is not None:
            tau, nt = ctx.t - self.t0, self._n_t
            if tau >= nt["pushed"] + 0.25 and not ctx.blackboard.get("s9p_nudged"):
                self._regrasp(ctx)
            st = super().step(ctx)
            if self.phase == "reach":
                a, b = nt["open"]
                hq = PP.blend_q(self.h_start, self.q_flat, _M.minjerk(min(1.0, tau / max(0.7 * nt["flat"], 1e-3))))
                if tau > a:
                    hq = PP.blend_q(self.q_flat, self.q_open, _M.minjerk(min(1.0, (tau - a) / (b - a))))
                PP.write(ctx, hq)
            return st
        if self.phase == "reach" and RETRACE:
            # the way in, MEASURED every 0.2 s (arm, trunk, idle arm): the return replays it backwards (the library
            # Home from over the caddy swung the forearm into the trunk, 340 N)
            rec = self.__dict__.setdefault("_rec", [])
            if not rec or ctx.t - rec[-1][0] >= 0.2:
                k = ctx.kin
                k.sync(ctx.obs["mj_qpos"]); k._fk()
                m = k.get(self.names)
                rec.append((ctx.t, float(k.wrist(self.side).p[2]), np.array([m[n] for n in self.names], float)))
        if self.phase == "retrace":
            R = self._ret
            u = _M.minjerk(min(1.0, (ctx.t - R["t"]) / RET_T))
            self._arm(ctx, list(R["cs"](u * R["S"])))
            PP.write(ctx, PP.blend_q(self.q_open, self.h_start, _M.minjerk(float(np.clip((u - 0.6) / 0.4, 0.0, 1.0)))))
            return self._done(ctx) if u >= 1.0 else Status.RUNNING
        if self.phase == "carry":
            self._squeeze(ctx)
        if self.phase == "down":
            t = ctx.t
            T = max(0.4, self.hover / self.v_down)
            f = _M.minjerk(min(1.0, (t - self.t0) / T))
            self._arm(ctx, [self.q_hov2[n] + f * (self.q_down[n] - self.q_hov2[n]) for n in self.names])
            self._grip(ctx)
            if f >= 1.0:
                # lean: the hand moves LEAN_D toward the wall the sponge's face looks at; the lower end stays where it
                # stands (or hangs just above the floor), the top tips onto the wall; then the pinch opens
                if getattr(self, "_lean", None) is None:
                    k = ctx.kin
                    k.sync(ctx.obs["mj_qpos"]); k.set_commanded(ctx.cmd.targets); k._fk()
                    W = k.wrist(self.side)
                    k.sync(ctx.obs["mj_qpos"])
                    sol, q = self._arm_solve(ctx, Pose(W.p + np.array([-LEAN_D, 0.0, -0.5 * CLEAR]), W.R), self.q_grip, self.names)
                    self._lean = {"t": t, "q0": dict(self.q_down), "q1": q}
                    ctx.mark(skill=self.name, event="lean", err_mm=round(1e3 * sol.pos_err_m, 1))
                L = self._lean
                u = _M.minjerk(min(1.0, (t - L["t"]) / LEAN_T))
                self.q_down = {n: L["q0"][n] + u * (L["q1"][n] - L["q0"][n]) for n in self.names}
                self._arm(ctx, [self.q_down[n] for n in self.names])
                if u >= 1.0:
                    ctx.mark(skill=self.name, event="touch", support_N=round(PP.support_force_ext(ctx, self.obj), 2), f=1.0)
                    self.phase, self.t0, self.f_end = "open", t, 1.0
                    self.h_rel = PP.commanded(ctx, list(self.q_open))
            return Status.RUNNING
        st = super().step(ctx)
        if self.phase == "upright" and RETRACE and getattr(self, "_rec", None):
            from scipy.interpolate import PchipInterpolator
            rec = self._rec
            top = int(np.argmax([r[1] for r in rec]))                     # the wrist's highest sample: over the front rim
            cmd, q0 = PP.commanded(ctx, self.names), self.q_start
            f = lambda q: np.array([q[n] for n in self.names] if isinstance(q, dict) else q, float)
            pts = [f(cmd)] + [r[2] for r in rec[top::-1]]
            pts.append(f(q0))
            d = [RET_HOP] + [1.0] * (len(pts) - 2)                        # path parameter: the hop from the caddy, then even
            sk = np.concatenate([[0.0], np.cumsum(d)])
            self._ret = {"t": ctx.t, "cs": PchipInterpolator(sk, np.stack(pts)), "S": float(sk[-1])}
            self.phase = "retrace"
            ctx.mark(skill=self.name, event="retrace", n=len(pts), top_z=round(rec[top][1], 3))
        return st


def _scan(ctx, base):                          # dev: plan-time IK of the whole chain over PSI x LEAN x trunk mode
    global PSI, LEAN
    import time
    for tm, tkw in (("arm", {}), ("trunk", {"trunk": True}), ("hold", {"trunk_hold": True})):
        if tm not in os.environ.get("S9N_SCAN_TM", "arm,trunk,hold"):
            continue
        for PSI in [float(v) for v in os.environ.get("S9N_SCAN_PSI", "0,45,90,135,180").split(",")]:
            for LEAN in [float(v) for v in os.environ.get("S9N_SCAN_LEAN", "24").split(",")]:
                t0 = time.time()
                pp = WringPP("R", SP, grasp, goal, **{**base, **tkw})
                try:
                    pp.start(ctx)
                    tr = [m for m in ctx.log if m.get("event") == "plan"][-1]["tried"]
                    for ci, sg, bad, err, errs in tr:
                        print(f"SCAN {tm} psi {PSI:.0f} lean {LEAN:.0f} flip {sg:+.0f}: bad {bad} |",
                              " ".join(f"{e[1]:.0f}" for e in errs), f"| {time.time() - t0:.1f}s", flush=True)
                    from _lib import posescore as PS
                    k = ctx.kin
                    hand = PS._geoms(k, lambda b: b.startswith("RightHand"))
                    fa = PS._geoms(k, lambda b: b == "RightForeArm")
                    tb, cd = PS._geoms(k, lambda b: b == "table"), PS._geoms(k, lambda b: b.startswith(CADDY))
                    for i, hq in ((1, pp.q_grip), (4, pp.q_grip)):
                        sol, _ = pp._ik(ctx, pp.poses[i], hq, True)
                        g = [PS.gap(k, A, B) for A, B in ((hand, tb), (fa, tb), (hand, cd), (fa, cd))]
                        print(f"   knot {i} err {1e3 * sol.pos_err_m:.0f} W {np.round(k.wrist('R').p, 3).tolist()} el "
                              f"{np.round(k.d.xpos[k.m.body('RightForeArm').id], 3).tolist()} gaps hand~table fa~table "
                              f"hand~caddy fa~caddy:", " ".join(f"{1e3 * a:.0f}({b[0][9:] if b else ''})" for a, b in g), flush=True)
                except Exception as e:                # noqa: BLE001
                    print("SCAN", tm, PSI, LEAN, "error", repr(e)[:200], flush=True)
    raise SystemExit


class Policy(PlanPolicy):
    def build(self, info, ctx):
        kw = {"flip": True, "servo": False, "sync": True, "trunk_hold": {"lean_deg": N_LEANDEG, "upright": True}, "mid_obj": mid_obj, "grip_load": 15.0, "k_grip": 0.01, "squeeze_max": 0.03, "keep_out_kw": {"containers": "exact", "table": False}, "hover": 0.13, "via": None if D_N > 0 else via, "pre": 0.13,
              "v_down": 0.09, "apex": 0.10, "effort": 1.0, **KW}
        if os.environ.get("S9P_PROBE"):
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import probe
            (probe.run_n if os.environ["S9P_PROBE"] == "n" else probe.run)(ctx, sponge_frame)
        if os.environ.get("S9N_SCAN") == "2":
            from _lib import pulppinch as PU
            for tag, sh in (("pinch", PP.PinchShape.of(ctx, "R")), ("tip", PP.PinchShape.of(ctx, "R", tip=True)),
                            ("pulp2", PU.PulpShape.of(ctx, "R", fingers=2)), ("pulp4", PU.PulpShape.of(ctx, "R", fingers=4))):
                for w in (0.04, 0.072):
                    c, u, a = sh.frame(w)
                    print(f"FRAME {tag} w {w}: along u {1e3 * (c @ u):.0f} along a {1e3 * (c @ a):.0f} w_real "
                          f"{np.round(np.asarray(sh.w_real)[[0, -1]], 3).tolist()}", flush=True)
            raise SystemExit
        if os.environ.get("S9N_SCAN"):
            _scan(ctx, kw)
        pp = WringPP("R", SP, grasp, goal, **kw)
        ex = {"withdraw": "up", "v_max": 0.7, "a_max": 4.0, "nom_blend": True, **HOME}
        return Plan(Step("R_pp", pp, lane="R"),
                    Step("R_home", Home("R", gate="R_pp", ko_exclude=(CADDY,), **{"T": 1.8, **ex}), lane="R", after="R_pp", overlap_s=0.0))


def _dump_log(policy, obs, a):                  # dev log (plan marks only; reads nothing from the simulator)
    import json
    d = os.environ.get("HGB_ADL_LOG_DIR")
    if d and policy.ex is not None and (a is None or int(obs["frame"]) % 60 == 0):
        with open(os.path.join(d, "plan_log.json"), "w") as fh:
            json.dump({"t": float(obs["t"]), "steps": policy.ex.summary(), "log": policy.ex.ctx.log}, fh, default=str)


_act = Policy.act


def _act_logged(self, obs):
    a = _act(self, obs)
    _dump_log(self, obs, a)
    return a


Policy.act = _act_logged
