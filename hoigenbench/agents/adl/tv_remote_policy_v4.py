"""The file handed to the runner: `hgb run tv_remote --policy hoigenbench/agents/adl/tv_remote_policy.py --out ...`.

Assist off, nothing but the Policy API (info, obs incl. contacts and extra). The plan: hoigenbench/agents/adl/plans/
tv_remote.py on the skill library (reach, slab grasp / hold / place / release, transport, press, home).
"""
from __future__ import annotations

from hoigenbench.agents.adl.plans.tv_remote_v4 import build_plan
from hoigenbench.agents.adl.policy import PlanPolicy


class Policy(PlanPolicy):
    def build(self, info, ctx):
        return build_plan(info, ctx)
