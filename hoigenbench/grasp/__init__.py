"""hoigenbench.grasp: a grasp library for the objects of the 100 ADL tasks.

    catalog.yaml          every graspable object (schema: api.validate_entry, API.md section 1)
    api.py / API.md       the contract: catalog entry, family interface (GraspSteps), bench protocol numbers
    families/<name>.py    family planners (power, precision, flat, handle; legacy = today's skills, the baseline)
    select.py             which family for an object and intent (applicable() scores)
    protocol.py           the bench's lift / hold / shake / place / release / home steps
    bench.py              one trial / many trials on the standard bench scene (`hgb grasptest`)
    metrics.py, report.py per-trial metrics; the object x family x side matrix

Planners are pure functions of the catalog entry and what a policy sees (ctx.info / ctx.obs / the skills' layers);
only the bench (the evaluator) reads simulator state, for metrics.
"""
from .api import API_VERSION, GraspSteps, hold_until, release_key, step_over  # noqa: F401
