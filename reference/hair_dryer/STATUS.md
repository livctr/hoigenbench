# hair_dryer: status

"Put away a hair dryer". Task version 5, seated body, 60 s episode.

**Level L1: feasible, not solved.** The scene, task text and rubric are complete and run end to end. A body run
reaches the drawer but does not put the dryer away; there is no verified full solution, so the task counts as 0 in the
benchmark score.

## Best run

- **49.75 / 100** (rubric v5), events E1-E5 of E8: a hand up, unplugged by the plug body, dryer lifted, cord wrapped,
  drawer opened. Missing: E6 dryer in the drawer, E7 drawer closed with everything in, E8 hands home.
- Files: Hugging Face dataset, `runs/hair_dryer/`. Official start, t = 0, no assisting forces (audit OK: cord flex,
  fixture hooks).
- Re-run on 2026-12-14 with an identical log.

## What works

The body unplugs the dryer by the plug body, hands it over and lifts it, winds the cord round the grip with the left
hand (2.13 turns, held for 35 s) and opens the drawer.

## What blocks a full solve

- E6-E8 (dryer into the drawer, drawer closed, hands home) were never built into the plan.
- The cord wind is marginal: E4 counts only because rubric v5 counts turns down to the grip's root cap + 5 mm. With
  the earlier root margin the same log reads about 1.07 turns. A different wind (forearm-neutral peg hold) holds
  2.66-2.95 turns for 39-50 s but scores lower (42-46): the drawer is dragged open, the plug rests on the forearm and
  the left arm touches the chair back.

## Run the plan

```
python reference/run_ref.py hair_dryer reference/hair_dryer/plan.py runs/hair_dryer
```

The plan is tuned to the official start; exact reproduction is expected only on aarch64 Linux with the same wheels.
