"""Policy adapter: a Plan becomes `Policy.act` (hoigenbench/agents/workspace/API.md section 2).

    from hoigenbench.agents.adl.policy import PlanPolicy
    from hoigenbench.agents.adl.plans.bottle_pour import build_plan

    class Policy(PlanPolicy):
        def build(self, info, ctx):
            return build_plan(info, ctx)

Snapshot resume (simulate.py --from): on the first act the executor's command buffers are seeded from obs["targets"]
/ ["stiffness"] / ["grip"], and `info["start"]` lets a plan skip to the step whose preconditions already hold
(`Plan` steps with `when` predicates do this naturally: a lifted bottle makes the cap steps ready). `info["dev_args"]`
are passed to build() for phase jumps and parameter sweeps; they are {} in the official run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from hoigenbench.skills.executor import Plan, PlanExecutor, StepState


class PlanPolicy:
    log_dir: str | None = None                 # set to write the executor log next to the run (dev only)

    def __init__(self, info: dict):
        self.info = info
        self.ex: PlanExecutor | None = None
        self._started = False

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
            # DEV resume (`devrun --from <snapshot> --set plan.start_at=<step>`): continue the plan at that step
            # (executor.resume_at). Only with a snapshot start; official runs have no dev_args and no start.
            dv = self.info.get("dev_args") or {}
            if self.info.get("start") and dv.get("plan.start_at"):
                self.ex.ctx.t = float(obs["t"])
                self.ex.resume_at(dv["plan.start_at"], done=dv.get("plan.resume_done") or (),
                                  restart=dv.get("plan.resume_restart"), label=str(dv.get("plan.resume_label") or ""))
        a = self.ex.tick(obs)
        # the executor log (plan_log.json) goes to the dev run's folder, or in an official run to $HGB_ADL_LOG_DIR
        # (a gate script sets it to the gate's folder): diagnostics only, it never changes an action
        log_dir = self.log_dir or (self.info.get("dev_args") or {}).get("log_dir") or os.environ.get("HGB_ADL_LOG_DIR")
        if log_dir and (a is None or self.ex.ctx.obs["frame"] % 60 == 0):      # on finish, and once a second
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            (Path(log_dir) / "plan_log.json").write_text(
                json.dumps({"t": float(obs["t"]), "steps": self.ex.summary(), "thumb_stats": self.ex.ctx.blackboard.get("thumb_stats"),
                            "arm_trace": self.ex.ctx.blackboard.get("arm_trace"),
                            "log": self.ex.ctx.log}, default=str, indent=0))
        return a

