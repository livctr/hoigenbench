"""Plan -> Policy adapters.

`PlanPolicy` is what a policy.py subclasses to run a skills plan as `Policy.act` (API.md section 10):

    from hoigenbench.harness.policy import PlanPolicy
    from hoigenbench.skills.executor import Plan, Step
    from hoigenbench.skills.reach import Reach

    class Policy(PlanPolicy):
        def build(self, info, ctx):            # called once, on the first act(); ctx.scene / kin / hands are ready
            ...
            return Plan(Step("reach", Reach("R", goal=..., shape=...), lane="R"), ...)

On the first act() the executor is created (it builds the layers from `info`: SceneModel, Kin, HandModel per side),
the scene is updated from obs, the private kinematic model is synced to obs["mj_qpos"] (kin_sync "build", the default;
"tick" re-syncs before every tick; "none" never), build() is called and the command buffers are seeded from
obs["targets"] / ["stiffness"] / ["grip"] (so a run resumed from a snapshot continues from the action in force).
act() returns None once every step is done (or skipped), or after a failure whose on_fail is Abort.

`HarnessPolicy` is the same adapter driven by a spec (hoigenbench.harness.plan.Builder) with a per-tick observer;
the skill harness runs it through the official runner (hoigenbench.sim.runner.run_policy).
"""
from __future__ import annotations

import time

import numpy as np


class PlanPolicy:
    kin_sync = "build"                 # build | tick | none

    def __init__(self, info: dict):
        self.info = info
        self.ex = None
        self.policy_s = 0.0            # wall time spent inside act()

    def build(self, info: dict, ctx):
        raise NotImplementedError("subclass PlanPolicy and return a skills.executor.Plan from build(info, ctx)")

    def _setup(self, obs: dict) -> None:
        from hoigenbench.skills.executor import Plan, PlanExecutor, StepState
        self.ex = PlanExecutor(self.info, Plan())
        ctx = self.ex.ctx
        ctx.obs, ctx.t = obs, float(obs["t"])
        ctx.scene.update(obs)
        if self.kin_sync in ("build", "tick"):
            ctx.kin.sync(obs["mj_qpos"])
        self.ex.plan = self.build(self.info, ctx)
        self.ex.state = {s.name: StepState() for s in self.ex.plan.steps}
        cmd = ctx.cmd
        cmd.targets[:] = np.asarray(obs["targets"], float)
        cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
        cmd.grip[:] = np.asarray(obs["grip"], float)

    def act(self, obs: dict):
        t0 = time.perf_counter()
        try:
            if self.ex is None:
                self._setup(obs)
            elif self.kin_sync == "tick":
                self.ex.ctx.kin.sync(obs["mj_qpos"])
            return self.ex.tick(obs)
        finally:
            self.policy_s += time.perf_counter() - t0


class HarnessPolicy(PlanPolicy):
    """A spec's plan as a policy, with an observer called after every tick: on_tick(policy, obs, action)."""

    def __init__(self, info: dict, spec=None, params: dict | None = None, placements: dict | None = None,
                 on_tick=None, kin_sync: str = "build"):
        super().__init__(info)
        self.spec, self.params, self.placements = spec, dict(params or {}), placements or {}
        self.on_tick = on_tick
        self.kin_sync = kin_sync
        self.builder = None
        self.build_error = None

    def build(self, info, ctx):
        from .plan import Builder
        self.builder = Builder(self.spec, ctx, self.params, ex=self.ex, placements=self.placements)
        return self.builder.build_plan()

    def act(self, obs: dict):
        a = super().act(obs)
        if self.on_tick is not None:
            self.on_tick(self, obs, a)
        return a
