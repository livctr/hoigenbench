# replace_trash_bag: status

"Replace the kitchen trash bag". Task version 1, standing body, 90 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs, in which the planned objects are grafted onto the real rest log. No plan or run exists, so the task
counts as 0 in the benchmark score.

## What builds

The counter and the 13-gallon step can with its hinged lid. A stand-alone rig of the step can's lid exists (no body).

## What is missing

- **Objects:** both trash bags (film flex) and the trash inside the full bag are planned objects
  (`scene.pending_objects`, which the scene builder ignores). The bag builder's "lining" shape (top folded over the
  can's rim) and the folded new-bag packet are not written.
- **Film physics:** the film has no stretch (a real liner stretches over the rim), no knot (a "tie" can only be a
  gathered neck) and no bending. Lifting a 1.27 kg filled bag by its film rim has not been checked.
- **Body skills:** the low (0.55-0.65 m) and sideways contacts need a standing knee bend or lean that the body does not
  have.
- **Cost:** two 365-vertex bags next to the standing body come to an estimated 50-150 ms per step, or about 40 min to
  2 h of CPU per 90 s run.

Details: `tasks/replace_trash_bag/source/feasibility.md`.
