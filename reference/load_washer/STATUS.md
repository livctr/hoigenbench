# load_washer: status

"Load a front-loading washer". Task version 8, standing body, 100 s episode.

**Level L1: feasible, not solved.** The scene, task text and rubric are complete and run end to end. A body run loads
the towel but not the shirt; there is no verified full solution, so the task counts as 0 in the benchmark score.

## Best run

- **66.70 / 100**, events E1, E2, E4, E5 of E5: door opened, first item in the drum, door latched, hands home.
  Missing: E3 all items in the drum (the shirt).
- Files: Hugging Face dataset, `runs/load_washer/`. Official start, t = 0, no assisting forces (audit OK: cloth flex,
  fixture and cloth hooks). A cloth-crossing check on this towel chain found no finger passing through the cloth.
- The plan reproduced the run 4 of 4 times from the official start (2026-12-13).

## What works

The standing body opens the door, picks the towel from the basket with the right hand, passes it to the left hand,
reaches into the drum and drops it, then closes and latches the door and goes home.

## What blocks a full solve

- The knit shirt (E3): it lies in a crumpled heap about 5 cm high. A real pinch of it failed in 6 of 6 tries; the thumb
  never loads. An earlier shirt chain only worked by hooking fingers through the cloth, which is not a valid grasp.
- Time: loading both items and closing the door takes about 130-140 s with the current skills; the episode is 100 s.
- Motion: trunk angular speed reaches 79 deg/s, the right arm presses on the chest with up to 220 N, and the shoulders
  stay shrugged for about 12 s.

## Run the plan

```
python reference/run_ref.py load_washer reference/load_washer/plan.py runs/load_washer
```

The plan is tuned to the official start; exact reproduction is expected only on aarch64 Linux with the same wheels.

## Rubric notes

v7 counts an item in the drum at 90 % of its vertices (was 98 %) and adds an end-state clause to X3. v8 moved the
basket and both heaps 6 cm in x.
