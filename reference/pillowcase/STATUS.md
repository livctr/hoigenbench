# pillowcase: status

"Put a pillowcase on a pillow". Task version 1, seated body, 60 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs, in which the planned case and pillow are grafted onto the real rest log. No plan or run exists, so the
task counts as 0 in the benchmark score.

## What builds

The table and the chair.

## What is missing

- **Objects:** the sewn case and the soft pillow are planned objects (`scene.pending_objects`), and neither has a
  builder:
  - The case is an envelope: two panels that share the side and closed-end vertices.
  - The pillow is a 3D trilinear flex sponge, and its stiffness still needs a load-deflection rig.
- **Fit:** the case cloth cannot stretch, so it is planned 5 cm wider and 10 cm longer than the pillow. Filling the
  corners may need the pillow squashed into them, which only the 3D flex can do.
- **Cost:** contact between the 2D case and the 3D pillow next to the body has not been measured. The estimate is
  10-40 ms per step.

Details: `tasks/pillowcase/source/feasibility.md`.
