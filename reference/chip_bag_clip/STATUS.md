# chip_bag_clip: status

"Close a chip bag with a bag clip". Task version 8, seated body, 40 s episode.

**Level L1: feasible, not solved.** The scene, task text and rubric are complete and run end to end. A body run reaches
the first half of the task, but there is no verified full solution, so the task counts as 0 in the benchmark score.

## Best run

- **49.16 / 100**, events E1-E4 of E7: a hand up, air squeezed out, top rolled down twice, clip squeezed open.
  Missing: E5 clip clamped on the roll, E6 clip holds firmly, E7 hands home.
- Files: Hugging Face dataset, `runs/chip_bag_clip/`. Official start, t = 0, no assisting forces (audit OK: film flex
  and object hooks only). No finger-through-film check was run on this run.

## What works

The body presses the air out of the bag, rolls the top over twice and squeezes the long-lever clip open.

## What blocks a full solve

- Physics: the bag is a film flex with no bending stiffness under the body's solver, so the rolled top is fragile
  (it held in about 1 of 5 tries). A bendable laminate is probably needed.
- Grasp and reach: carrying the open clip to the roll is out of reach by 60-87 mm in both tried carries, and the clip
  rolls about 45 deg inside the lever pinch.
- A 2 mm jaw variant of the clip broke the timing of the fold.

## Run the plan

```
python reference/run_ref.py chip_bag_clip reference/chip_bag_clip/plan.py runs/chip_bag_clip
```

`press_v6.py` in this folder is a helper of the plan. The plan is tuned to the official start; exact reproduction is
expected only on aarch64 Linux with the same wheels.

## Caveats

The run was last reproduced on 2026-12-07. The shared plan library (`reference/_lib/`) was edited after that date, so
a re-run may not reproduce 49.16 exactly.
