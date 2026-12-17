# dry_pot_towel: status

"Dry a pot with a dish towel". Task version 6, seated body, 150 s episode.

**Level L1: feasible, not solved.** The scene, task text and rubric are complete and run end to end. A body run fires
every event but one; there is no verified full solution, so the task counts as 0 in the benchmark score.

## Best run

- **67.16 / 100** under the current (v6) rubric, events E1-E4 and E6-E8 of E8: R hand up, towel taken off the bar, pot
  lifted from the drainer, inside dried, pot upright on the table, towel hung back over the bar, both hands home.
  Missing: E5 outside dried.
- Files: Hugging Face dataset, `runs/dry_pot_towel/`. Official start, t = 0, no assisting forces (audit OK: cloth flex,
  sourced support friction pairs, object hooks).
- The run was made under rubric v5. Its `score.json` may still hold the v5 total, 67.03; scoring the same log with the
  v6 rubric (`hgb eval`) gives 67.16.
- Re-run on 2026-12-12 with an identical log.

## What works

The body takes the towel off the bar, lifts the pot, dries its inside, sets it upright, hangs the towel back and goes
home.

## What blocks a full solve

- The outside wipe (E5): full credit needs 60 % of the 43 outside patches. The run covers only a few of them. An opt-in
  towel-covered-hand wipe (`reference/_lib/towelhand.py`, real cloth presses of 5-9 N) reaches 10 of 43 patches. With
  the pot at rest, the right hand reaches only 2-3 of its 12 wall sectors, and the towel leaves the fist when the hand
  re-orients.
- A layout with the pot 15 cm further away broke the rest of the chain.
- Motion: trunk angular speed reaches 75.5 deg/s, and the right hand presses the table with 108 N at the towel take.

## Run the plan

```
python reference/run_ref.py dry_pot_towel reference/dry_pot_towel/plan.py runs/dry_pot_towel
```

The other `.py` files in this folder are helpers of the plan. The plan is tuned to the official start; exact
reproduction is expected only on aarch64 Linux with the same wheels.

## Rubric notes

v6 counts a wipe only when the pressing contact lies on the patch's side of the pot wall, and it needs the pot left
alone for 1.0 s for E6. v5 gives full coverage credit at 60 % (it was 80 %).
