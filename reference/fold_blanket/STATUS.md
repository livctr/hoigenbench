# fold_blanket: status

"Fold a throw blanket and drape it on the couch". Task version 1, standing body, 90 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs, in which the planned throw is grafted onto the real rest log. No plan or run exists, so the task counts
as 0 in the benchmark score.

## What builds

The couch.

## What is missing

- **Object:** the 1.27 x 1.52 m throw (a 525-vertex cloth flex) is a planned object (`scene.pending_objects`). Its
  folded start shape needs a builder extension that does not exist yet.
- **Physics and cost:** a stand-alone rest check of the planned start (two folds) on the couch passed, at about 21 ms
  per step. A throw folded in quarters with self-collision on, however, overflowed a 400 MB arena at once (11,848
  contacts). Next to the body, while the
  hands fold it, the estimate is 120-250 ms per step, or about 1.5-3 h per 90 s run. The cloth has no bending and no
  stretch.
- **Body skills:**
  - The pick-up from the 0.43 m cushion needs a squat or deep stoop that the standing body lacks.
  - Spreading 1.27 m between two pinched corners is near full arm reach.
  - Folding limp cloth in the air needs a cloth-folding skill. The simpler towel thirds fold (`fold_towel`) has not
    been solved.

Details: `tasks/fold_blanket/source/feasibility.md`.
