"""The plan policy the bench runs (and a plan of the grasp library can run): a skills Plan as Policy.act.

The same semantics as the ADL plan adapter (agents/adl/policy.PlanPolicy, which is not shipped to a model's
workspace): on the first act the executor's layers are built from info / obs, `build(info, ctx)` returns the Plan, the
command buffers are seeded from obs["targets"] / ["stiffness"] / ["grip"], then every act is one executor tick.
"""
from __future__ import annotations

import numpy as np

from hoigenbench.skills.executor import Plan, PlanExecutor, StepState


class GraspPlanPolicy:
    def __init__(self, info: dict):
        self.info = info
        self.ex: PlanExecutor | None = None

    def build(self, info: dict, ctx) -> Plan:
        raise NotImplementedError

    def act(self, obs: dict):
        if self.ex is None:
            self.ex = PlanExecutor(self.info, Plan())           # layers first, so build() can use ctx.scene / kin
            self.ex.ctx.obs = obs
            self.ex.ctx.scene.update(obs)
            self.ex.plan = self.build(self.info, self.ex.ctx)
            self.ex.state = {s.name: StepState() for s in self.ex.plan.steps}
            cmd = self.ex.ctx.cmd
            cmd.targets[:] = np.asarray(obs["targets"], float)
            cmd.stiffness[:] = np.asarray(obs["stiffness"], float)
            cmd.grip[:] = np.asarray(obs["grip"], float)
        return self.ex.tick(obs)
