# unwrap_bandage: status

"Unwrap an adhesive bandage". Task version 5, seated body, 75 s episode.

**Level L1: every event fires, but not accepted as solved.** The scene, task text and rubric are complete and run end
to end. The best run fires every event, but its motion was judged unnatural, so it is not a verified solution and the
task counts as 0 in the benchmark score.

## Best run

- **80.17 / 100**, events E1-E7 of E7: a hand up, box opened, bandage taken out, wrapper opened, first tab off, both
  tabs off, hands home.
- Files: Hugging Face dataset, `runs/unwrap_bandage/`. Official start, t = 0, no assisting forces: no weld, equality or
  applied force (audit OK). The wrapper seal and the liner tabs use a declared, sourced adhesive material (EN 868-5
  peel seal), not glue.
- Re-run on 2026-12-14 with an identical log.

## What works

The body opens the box, takes the bandage out, peels the wrapper open, peels both backing tabs off, lays the strip down
and goes home.

## Why it is not counted as solved

The holds are made at full arm length. The left elbow stays below 30 deg of flexion for 40.5 s, and the right elbow for
14.6 s plus 7.9 s with the arm raised sideways. Both hands are still 59 % of the time. The left arm presses on the chest
with 84 N, and the right hand presses the table with 96 N. The cause is the seat and kit layout. Layouts nearer the seat
(including a tipped wrapper) lose the box opening, the take-out or a tab (best 27.55).

## Run the plan

```
python reference/run_ref.py unwrap_bandage reference/unwrap_bandage/plan.py runs/unwrap_bandage
```

The plan is tuned to the official start; exact reproduction is expected only on aarch64 Linux with the same wheels.
