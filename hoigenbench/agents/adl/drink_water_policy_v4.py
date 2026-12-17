"""The file handed to the runner: `hgb run drink_water --policy hoigenbench/agents/adl/drink_water_policy.py --out ...`.

Assist off, nothing but the Policy API. The runner imports this file by path (hoigenbench.sim.runner.load_policy),
so it may import the installed hoigenbench package (the official run does the same for hoigenbench.grasping).
"""
from __future__ import annotations

from hoigenbench.agents.adl.plans.bottle_pour_v4 import build_plan
from hoigenbench.agents.adl.policy import PlanPolicy


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return build_plan(info, ctx)
