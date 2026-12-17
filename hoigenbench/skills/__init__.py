"""Reusable manipulation skills for hoigenbench policies (object-agnostic building blocks).

Usage: docs/PRIMITIVES.md. Everything here depends only on what a policy gets (`info`, `obs`, its scene XML
copy: hoigenbench/agents/workspace/API.md) and on hoigenbench primitives (hoigenbench.grasping, the sim's
`physics_step` for private rollouts). No module here names a task.

Layers (bottom up):
* `scene`    object views from info / obs / the XML copy (axis, base, radius profile, mass, kind)
* `kin`      whole-arm IK on the private model with keep-outs (table, other objects, own body)
* `motion`   pose / joint tracks, minimum-jerk timing, overlap blending (coarticulation)
* `hand`     hand shapes (wrap, tripod, pinch) as one aperture scalar, thumb comfort
* `grip`     grip-force regulation
* `events`   contact / pose predicates on obs (grasp held, lifted, stationary, thread engaged, fill level)
* `context`  SkillContext (what every skill sees), Skill base class, Status
* skills:    `reach`, `grasp`, `transport`, `twist`, `pour`
* `executor` Plan / Step / Lane and the 60 Hz executor that becomes Policy.act
* `audit`    the no-glue audit of a compiled scene, classified for a policy run
"""
