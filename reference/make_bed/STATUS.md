# make_bed: status

"Make the bed". Task version 1, walking posture (the body starts standing), 180 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric reads the planned comforter's
signals and has been checked only on synthetic logs. No plan or run exists, so the task counts as 0 in the benchmark
score.

## What builds

The queen bed, and the pillow as a rigid stand-in (a soft pillow is planned).

## What is missing

- **Walking:** the comforter has to be pulled up a 2.03 m bed and squared from both sides. The body has no gait; its
  static stance cannot step.
- **Cloth:** the comforter is planned as a 2.29 x 2.29 m cloth flex. While it drapes it costs about 310 ms per step,
  which is about 1.7 h of CPU per 40 s of episode.

The premise needs locomotion, so this task is out of reach for the current body.

Details: `tasks/make_bed/source/feasibility.md`.
