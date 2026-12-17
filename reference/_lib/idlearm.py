"""Keep the IDLE hand where it hangs in the WORLD while the trunk moves. OPT-IN; no library default changes.

Why: an idle arm's joint targets ride with the trunk. When the working arm's per-tick IK
turns / side-bends the trunk (a wide door pull: 20+ deg), the idle hand swings forward / back / up into whatever stands
next to the body and the upper arm presses on the chest; the stance monitor counts both as hand load. Fixed joint
offsets (hingedoor.ArmTuck) did not help. IdleHold moves 3 joints of the idle arm (shoulder flex / abd, elbow: no null
space, so no posture drift) by one damped Jacobian step per tick so that the wrist stays at its world position, with
the trunk as the other lane commands it. Once `release(ctx)` holds it ramps the arm back to the posture it started in.

    from _lib import idlearm as IA
    Step("L_hold", IA.IdleHold("L", release=IA.after_step("R_home")), lane="L", after="R_reach")
    IA.IdleHold("L", offset=(0.0, -0.03, 0.0), T_in=1.0)     # hold 3 cm (world) from where the wrist was
    IA.IdleHold("L", goal=lambda ctx: p_world)               # or an explicit (possibly moving) world point

mode "hang" (default): x, y fixed in the world, z rides with the shoulder (a straight hanging arm cannot follow a rising
shoulder down: with z fixed the goal leaves the reach and the solve presses the arm on the trunk). mode "world": x, y, z
fixed. mode "shoulder": the shoulder -> wrist vector fixed in world axes (a pendulum).
What did NOT work (sim): a full kin.solve per tick (9 joints, position goal): shoulder_rot / pronation wander by
+-30 deg per second (null space), or, with a rest pull, the hold loses 70 mm and the upper arm sinks 57 mm into the chest
(the relative trunk guard creeps when every tick restarts it).
"""
from __future__ import annotations

import numpy as np

from hoigenbench.skills import motion as M
from hoigenbench.skills.context import Skill, Status
from hoigenbench.skills.reach import commanded, write

JOINTS = ("shoulder_flex", "shoulder_abd", "elbow_flex")


def after_step(*names, state=("done", "failed", "skipped")):
    """release predicate: every named plan step has ended."""
    return lambda ctx: all(ctx.blackboard.get("steps", {}).get(n) in state for n in names)


class IdleHold(Skill):
    name = "idle_hold"

    def __init__(self, side, release=None, goal=None, offset=(0.0, 0.0, 0.0), T_in=0.8, T_home=1.5, hold_s=None, mode="hang",
                 joints=JOINTS, gain=0.5, step_max=0.01, rate=2.0, timeout_s=120.0, debug=False):
        self.side, self.release, self.goal, self.offset = side, release, goal, np.asarray(offset, float)
        self.T_in, self.T_home, self.hold_s, self.mode = float(T_in), float(T_home), hold_s, mode
        self.joints, self.gain, self.step_max, self.rate, self.debug = tuple(joints), float(gain), float(step_max), float(rate), debug
        self.claims, self.timeout_s = (f"{side}_arm",), float(timeout_s)

    def _model(self, ctx):
        kin = ctx.kin
        kin.sync(ctx.obs["mj_qpos"])
        kin.set_commanded(ctx.cmd.targets)
        return kin

    def start(self, ctx):
        s = self.side
        self.names = [f"{s}_{j}" for j in self.joints if f"{s}_{j}" in ctx.cmd.index]
        self.q0 = commanded(ctx, self.names)
        self.q = dict(self.q0)
        kin = self._model(ctx)
        self.p0 = np.asarray(kin.wrist(s).p, float).copy()
        self.d0 = self.p0 - np.asarray(kin.shoulder(s), float)        # shoulder -> wrist, world axes
        self.t0, self.t_rel, self.q_rel, self.err_max = ctx.t, None, None, 0.0
        ctx.mark(skill=self.name, side=s, event="start", p=[round(float(x), 3) for x in self.p0])

    def step(self, ctx):
        s, t = self.side, ctx.t
        if self.t_rel is None and ((self.release is not None and self.release(ctx))
                                   or (self.hold_s is not None and t - self.t0 >= self.hold_s)):
            self.t_rel, self.q_rel = t, dict(self.q)
            ctx.mark(skill=self.name, side=s, event="release", err_max_mm=round(1e3 * self.err_max, 1))
        if self.t_rel is not None:
            u = min(1.0, (t - self.t_rel) / max(self.T_home, 1e-6))
            w = M.minjerk(u)
            self.q = {n: self.q_rel[n] + w * (self.q0[n] - self.q_rel[n]) for n in self.names}
            write(ctx, self.q)
            return Status.DONE if u >= 1.0 else Status.RUNNING
        kin = self._model(ctx)
        kin.set_commanded(self.q)
        if self.goal is not None:
            g = np.asarray(self.goal(ctx), float)
        else:
            sh = np.asarray(kin.shoulder(s), float)
            g = sh + self.d0 if self.mode == "shoulder" else self.p0.copy()
            if self.mode == "hang":
                g[2] = sh[2] + self.d0[2]
            g = g + M.minjerk(min(1.0, (t - self.t0) / max(self.T_in, 1e-6))) * self.offset
        e = g - np.asarray(kin.wrist(s).p, float)
        n = float(np.linalg.norm(e))
        self.err_max = max(self.err_max, n)
        dp = self.gain * e * min(1.0, self.step_max / max(self.gain * n, 1e-9))
        dq = kin.jacobian_step(s, dp, joints=self.names, damping=1e-3)
        cap = self.rate * ctx.dt
        for k in self.names:
            self.q[k] += float(np.clip(dq.get(k, 0.0), -cap, cap))
        write(ctx, self.q)
        if self.debug and int(round(t / ctx.dt)) % 60 == 0:
            print("DBG idle t %.2f err %s mm | dq %s" % (t, np.round(1e3 * e).tolist(), " ".join(
                "%s %+.0f" % (k.split("_", 1)[1], np.degrees(self.q[k] - self.q0[k])) for k in self.names)), flush=True)
        return Status.RUNNING

    def stop(self, ctx):
        pass
