"""ADL task plans: short, declarative plans of hoigenbench.skills calls whose parameters come from the scene.

`policy.PlanPolicy` adapts a Plan to the Policy API (policy.py for `hgb run`); `plans/` holds one module per task
family (a plan may name its task; the skills never do). `measure.py` counts task-specific vs generic lines and
estimates which of the 100 library tasks (tasks/adl_library.csv) the implemented skills and objects cover.
"""
