# trim_leaves: status

"Trim dead leaves off a houseplant". Task version 6, seated body, 90 s episode.

**Level L1: every event fires, but not accepted as solved.** The scene, task text and rubric are complete and run end
to end. The best run fires every event, but its motion was judged unnatural, so it is not a verified solution and the
task counts as 0 in the benchmark score.

## Best run

- **85.66 / 100**, events E1-E6 of E6: a hand up, scissors taken, first dead leaf snipped, all dead leaves snipped,
  scissors laid down, hands home.
- Files: Hugging Face dataset, `runs/trim_leaves/`. Official start, t = 0, no assisting forces (audit OK). The stalks
  are cut by the shared stress-driven fracture law (`FractureHook`, sourced 7.0 MPa stalk strength): a stalk parts
  only where the blade contact pressure exceeds it.
- Re-run on 2026-12-14 with an identical log.

## What works

The body takes the scissors, cuts all three dead stalks with two-handed snips from the bottom up, lays the scissors on
the tray and goes home.

## Why it is not counted as solved

The scissor grip is palm-up. The right forearm is supinated 40-46 deg for 31.6 s, and the thumb's IP joint sits near
its limit for 27 s. Three alternatives were tried: a thumb-up scissor grip (opt-in options of
`reference/_lib/loopgrip.py`), a change to the dead-leaf azimuths, and turning the plant. Each one improves only the
first leaf; the thumb-up grip cuts supination to 20-26 deg but still extends the wrist 62-67 deg. The second and third
leaves then stall, because the right upper arm presses on the chest (20-47 N).

## Run the plan

```
python reference/run_ref.py trim_leaves reference/trim_leaves/plan.py runs/trim_leaves
```

The plan is tuned to the official start; exact reproduction is expected only on aarch64 Linux with the same wheels.
