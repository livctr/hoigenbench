"""trigger: squeeze a spray bottle's trigger with the index (+ middle) of the hand that holds the bottle
(2026-11-24). Opt-in, plan-local; reads obs / constants only (the trigger angle as the task logs it: obs extra
<bottle>_trigger_q). STILL NOT VALIDATED: one dev run on wipe_spill (index 73-83 N on the lever's
SIDE, travel 32 %, bottle drifted 5.4 deg / 10.6 mm in the hand); a body wrap cannot put the index pad in FRONT of the lever
unless the index stays open during the wrap (`to=` blends it shut afterwards).

    Step("spray", TG.TriggerSqueeze("R", "bottle", n=2), lane="R_hand", after=<carry to the aim pose>)

The bottle is already held in a wrap whose index lies on the lever (wrap height: index at the lever, the other fingers on
the body / shoulder). The skill claims the hand: thumb, ring and little keep their commanded posture (grip effort
written every tick), the trigger fingers flex by up to `dq` rad per joint until the trigger passes `hi` of its travel,
then ease back until it is under `lo` (the stroke re-arms), n times. FAILED when a stroke does not complete in t_max."""
from __future__ import annotations

import math

import numpy as np

from hoigenbench.skills.context import Skill, Status

from . import inhand as IH


class TriggerSqueeze(Skill):
    name = "trigger_squeeze"

    def __init__(self, side, bottle, n=2, fingers=("index", "middle"), dq=1.2, rate=3.0, hi=0.95, lo=0.2, t_max=2.5,
                 effort=1.0, hold_effort=1.0, open_dq=0.15, to=None, u_max=1.0, brace=0.0, brace_T=0.3, stiff=None):
        self.stiff = stiff                                   # hand stiffness channel, written every tick
        # brace (rad): the holding digits' flexion joints close this much further for the whole skill (ramped over
        # brace_T) so the grip resists the lever's reaction (a to-contact grip let the bottle turn 6.5 deg: travel 48-64 %)
        self.brace, self.brace_T = float(brace), float(brace_T)
        self.side, self.bottle, self.n = side, bottle, int(n)
        self.fingers, self.dq, self.rate, self.hi, self.lo = tuple(fingers), float(dq), float(rate), float(hi), float(lo)
        self.t_max, self.effort, self.hold_effort, self.open_dq = float(t_max), float(effort), float(hold_effort), float(open_dq)
        # to = {actuator: value} (or a callable ctx -> dict): the trigger fingers' posture at u = 1 (e.g. the wrap's closed
        # index); the pull then blends start -> to (u up to u_max, extrapolating) instead of adding dq to every joint
        self.to, self.u_max = to, float(u_max)
        self.claims = (f"{side}_hand",)

    def frac(self, ctx):
        return float(ctx.obs["extra"][f"{self.bottle}_trigger_q"]) / self.travel

    def start(self, ctx):
        from hoigenbench.skills.reach import commanded
        S = self.side
        names = [n for n in ctx.info["actuator_names"] if n.startswith(f"{S}_")
                 and n.split("_")[1] in ("thumb", "index", "middle", "ring", "little")]
        self.q0 = commanded(ctx, names)
        # flexion joints of the trigger fingers (not the spread)
        self.act = [n for n in names if n.split("_")[1] in self.fingers and not n.endswith(("abd", "spread"))]
        self.travel = float(ctx.info["constants"]["objects"][self.bottle]["trigger"]["travel"])
        self.u, self.done_n, self.phase, self.t0 = 0.0, 0, "pull", ctx.t
        self.t_in = ctx.t
        self.hold = [n for n in names if n.split("_")[1] not in self.fingers and not n.endswith(("abd", "spread", "opp", "cmc_abd"))]
        self.peak = 0.0
        self.trig_ent = ctx.info["constants"]["objects"][self.bottle]["trigger"]["entity"]
        self.X0 = IH.measure(ctx, S, self.bottle)
        to = self.to(ctx) if callable(self.to) else self.to
        self.to_q = {n: float(v) for n, v in (to or {}).items() if n in self.act}
        rng = {a["name"]: a["range"] for a in ctx.info.get("actuators", []) if a.get("name") in self.q0}
        self.rng = rng

    def drift(self, ctx):
        """(deg, mm) the bottle moved in the wrist frame since the start (_lib/inhand.measure)."""
        X = IH.measure(ctx, self.side, self.bottle)
        dR = X[0] @ self.X0[0].T
        return (math.degrees(math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))),
                1e3 * float(np.linalg.norm(X[1] - self.X0[1])))

    def step(self, ctx):
        from hoigenbench.skills.reach import write
        S, dt = self.side, 1.0 / float(ctx.info.get("control_hz", 60))
        f = self.frac(ctx)
        self.peak = max(self.peak, f)
        if self.stiff is not None:
            ctx.cmd.stiff(f"{S}_hand", self.stiff)
        from . import finehand as FH
        self.padN = max(getattr(self, "padN", 0.0), FH.link_force(ctx, S, self.trig_ent, finger="index"))
        if self.phase == "pull":
            self.u = min(self.u_max, self.u + self.rate * dt)
            if f >= self.hi:
                self.phase, self.t0 = "ease", ctx.t
        else:
            self.u = max(0.0 if self.to_q else -self.open_dq / self.dq, self.u - self.rate * dt)
            if f <= self.lo:
                self.done_n += 1
                dg, mm = self.drift(ctx)
                ctx.mark(skill=self.name, event="stroke", n=self.done_n, t=round(ctx.t, 2), drift_deg=round(dg, 1),
                         drift_mm=round(mm, 1))
                print("TRG stroke", self.done_n, "t", round(ctx.t, 2), "in-hand drift deg", round(dg, 1), "mm", round(mm, 1),
                      "peak travel", round(self.peak, 2), "index-on-lever peak N", round(self.padN, 1), flush=True)
                self.padN = 0.0
                if self.done_n >= self.n:
                    q = dict(self.q0)
                    write(ctx, q)
                    return Status.DONE
                self.phase, self.t0 = "pull", ctx.t
        if ctx.t - self.t0 > self.t_max:
            dg, mm = self.drift(ctx)
            ctx.mark(skill=self.name, event="timeout", phase=self.phase, frac=round(f, 2), peak=round(self.peak, 2),
                     n=self.done_n, drift_deg=round(dg, 1), drift_mm=round(mm, 1))
            print("TRG timeout", self.phase, "frac", round(f, 2), "peak", round(self.peak, 2), "n", self.done_n,
                  "in-hand drift deg", round(dg, 1), "mm", round(mm, 1), "index-on-lever peak N", round(self.padN, 1), flush=True)
            write(ctx, dict(self.q0))
            return Status.FAILED
        q = dict(self.q0)
        for n in self.act:
            q[n] = self.q0[n] + self.u * ((self.to_q[n] - self.q0[n]) if self.to_q else self.dq)
            if n in self.rng:
                q[n] = min(max(q[n], self.rng[n][0]), self.rng[n][1])
        if self.brace:
            w = min(1.0, (ctx.t - self.t_in) / max(self.brace_T, 1e-3))
            for n in self.hold:
                q[n] = self.q0[n] + w * self.brace
                if n in self.rng:
                    q[n] = min(max(q[n], self.rng[n][0]), self.rng[n][1])
        write(ctx, q)
        for fg in ("thumb", "index", "middle", "ring", "little"):
            ctx.cmd.effort(f"{S}_{fg}", self.effort if fg in self.fingers else self.hold_effort)
        return Status.RUNNING


# ---- neck grip (2026-11-24): plan-time geometry of a trigger grip, the index pad in FRONT of the lever -----------------
def _Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class NeckGrip:
    """Plan-time trigger grip on a spray bottle (private kin model, no sim): the bottle upright in the hand (its axis
    toward the thumb side), the palm behind / beside the shoulder, the index straight past the lever's side during the
    wrap and then hooked so its distal pad lies on the lever's FRONT face. `plan()` scans the bottle's pose in the wrist
    frame (phi = angle of the bottle's forward axis from the fingers' direction toward the palm normal, pF = where the
    axis crosses the palm) and the index joints by FK; returns X (bottle pose in the wrist frame, as _lib/inhand),
    q_open (approach), q_pre (index hooked in front, lever at rest), q_grip (other digits at contact), q_full (index at
    the lever's full travel)."""

    def __init__(self, ctx, side, bottle):
        import mujoco
        from . import toolfist as TF
        self.tf = tf = TF.ToolFist(ctx, side, bottle, f"{bottle}_neck", tip=(0, 0, 1), palm=(-1, 0, 0),
                                   extra=(f"{bottle}_body", f"{bottle}_shoulder", f"{bottle}_head", f"{bottle}_lever"))
        self.side, self.m, self.d = side, tf.m, tf.d
        self.lev = mujoco.mj_name2id(tf.m, mujoco.mjtObj.mjOBJ_GEOM, f"{bottle}_lever")
        self.piv = np.asarray(tf.m.body_pos[tf.m.geom_bodyid[self.lev]], float).copy()
        self.lpos, self.lhalf = np.asarray(tf.m.geom_pos[self.lev], float).copy(), np.asarray(tf.m.geom_size[self.lev], float).copy()
        self.travel = float(ctx.info["constants"]["objects"][bottle]["trigger"]["travel"])
        self.lq = 0.0
        self.pads = tf.geoms["Index4_pad"]
        self.hand_parts = [p for p in tf.geoms if not p.startswith("Thumb")]

    def place(self, q, X, lq=None):
        tf = self.tf
        lq = self.lq if lq is None else lq
        from . import toolfist as TF
        W = TF.ToolFist.place(tf, q, X)
        Rk, pk = W.R @ X[0], W.p + W.R @ X[1]
        self._b = (Rk, pk)
        Rl = _Ry(lq)
        self.d.geom_xpos[self.lev] = pk + Rk @ (self.piv + Rl @ self.lpos)
        self.d.geom_xmat[self.lev] = (Rk @ Rl).reshape(-1)
        self._f = (Rk @ Rl, pk + Rk @ (self.piv + Rl @ self.lpos))
        return W

    def in_bottle(self, part):
        """Mean position of a hand part's geoms in the bottle frame (after place)."""
        R, p = self._b
        return R.T @ (np.mean([self.d.geom_xpos[g] for g in self.tf.geoms[part]], axis=0) - p)

    def pad_local(self):
        """Index pad sphere centres in the lever box's frame (x > half-x = in front of the front face)."""
        R, p = self._f
        return np.array([R.T @ (self.d.geom_xpos[g] - p) for g in self.pads])

    def X(self, phi, pF, depth, zc=0.174, uI=-0.023):
        tf = self.tf
        ph = math.radians(phi)
        bz, bx = -tf.U, math.cos(ph) * tf.F + math.sin(ph) * tf.P
        R = np.stack([bx, np.cross(bz, bx), bz], axis=1)
        return (R, pF * tf.F + uI * tf.U + depth * tf.P - R @ np.array([0.0, 0.0, zc]))

    def seat(self, phi, pF, q, zc=0.174, gap=0.001):
        d = 0.09
        for _ in range(120):
            X = self.X(phi, pF, d, zc)
            self.place(q, X, 0.0)
            g = self.tf.dist(self.hand_parts, "tool")
            if g < gap:
                break
            d -= min(max(g - gap, 0.0005), 0.004)
        return X, d

    def index_scan(self, X, q, lq, zt=-0.0095, gap=(0.0005, 0.003), mcps=range(-10, 91, 5), curls=np.arange(0.0, 2.41, 0.1), abds=(-10, 0, 10)):
        """Best index (abd, mcp, curl) putting the pad centre (s0) `gap` m in front of the lever's front face at lever
        angle lq, the index links clear of the bottle. Returns (cost, q) or None."""
        s, best = self.side, None
        fx = float(self.lhalf[0]) + 0.002
        for ab in abds:
            for mc in mcps:
                for cu in curls:
                    qq = {**q, f"{s}_index_mcp_abd": math.radians(ab), f"{s}_index_mcp_flex": math.radians(mc), f"{s}_index_curl": float(cu)}
                    self.place(qq, X, lq)
                    c = self.pad_local()
                    c0 = c.mean(axis=0)
                    g = c0[0] - fx
                    if not (gap[0] <= g <= 0.012 and abs(c0[1]) < 0.007 and -0.019 < c0[2] < 0.012):
                        continue
                    if c[:, 0].min() - fx < -0.0005:
                        continue
                    cost = abs(g - gap[1]) * (1.0 if g > gap[1] else 0.0) + 0.5 * abs(c0[1]) + 0.3 * abs(c0[2] - zt) + 0.002 * abs(ab) / 10.0
                    if best is not None and cost >= best[0]:
                        continue
                    if self.tf.dist(["Index1", "Index2", "Index3", "Index4"], "tool") < 0.0003:
                        continue
                    best = (cost, qq, (round(1e3 * g, 1), round(1e3 * c0[1], 1), round(1e3 * c0[2], 1), ab, mc, round(float(cu), 2)))
        return best

    def plan(self, phis=(0, 20, 40, 60, 80, 100), pFs=(0.06, 0.075, 0.09, 0.105), zc=0.174, verbose=True):
        tf, rows = self.tf, []
        q0 = dict(tf.q_open)
        for phi in phis:
            for pF in pFs:
                X, d = self.seat(phi, pF, q0, zc)
                b = self.index_scan(X, q0, 0.0)
                f = self.index_scan(X, q0, self.travel, gap=(-0.0005, 0.0005)) if b else None
                if verbose:
                    print("NECK phi", phi, "pF", pF, "depth mm", round(1e3 * d, 1), "pre", b and b[2], "full", f and f[2], flush=True)
                if b and f:
                    rows.append((b[0] + f[0], phi, pF, X, b[1], f[1]))
        self.tf.k.sync(self.tf.ctx.obs["mj_qpos"])
        return sorted(rows, key=lambda r: r[0])

    def finish(self, X, q_pre, **kw):
        """Close middle / ring / little and the thumb to first contact around the hooked index (toolfist.close)."""
        s = self.side
        self.lq = 0.0
        tf = self.tf
        place0 = tf.place
        tf.place = lambda q, X_: self.place(q, X_, 0.0)       # the lever where it really is (the base class puts it at the body origin)
        try:
            q, rep = tf.close(X, q0=dict(q_pre), fingers=("middle", "ring", "little"), **kw)
        finally:
            tf.place = place0
        return q, rep
