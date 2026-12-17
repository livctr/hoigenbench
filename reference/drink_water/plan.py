"""drink_water reference plan: the package policy that made the official run, hoigenbench/agents/adl/drink_water_policy.py
(plan: hoigenbench/agents/adl/plans/bottle_pour.py), from the official start with assist off and no other settings.

    python reference/run_ref.py drink_water reference/drink_water/plan.py runs/drink_water

runs it the way `hgb run drink_water --policy hoigenbench/agents/adl/drink_water_policy.py --out runs/drink_water`
followed by `hgb eval runs/drink_water` does; run_ref.py also writes audit.json and summary.json."""
from hoigenbench.agents.adl.drink_water_policy import Policy  # noqa: F401
