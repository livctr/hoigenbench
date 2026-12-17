# fold_towel: status

"Fold a towel in half lengthwise and then in thirds". Task version 3, seated body, 45 s episode.

**Level L1: feasible in part, not solved.** The scene, task text and rubric are complete and run end to end. The body
lays the towel flat and folds it in half; the thirds fold has not been shown. The task counts as 0 in the benchmark
score.

## Best run

- **50.61 / 100**, events E1-E5 of E8: hands up, towel held, towel picked up, laid flat, folded in half lengthwise.
  Missing: E6 folded in thirds, E7 released, E8 hands home.
- Files: Hugging Face dataset, `runs/fold_towel/`. Official start, t = 0, no assisting forces (audit OK: cloth flex and
  object hooks only). A cloth-crossing check found no finger passing through the towel in this run.
- Re-run on 2026-12-12 with a byte-identical log.

## What works

The towel is a MuJoCo 4 woven-cloth flex. The seated body picks it up, lays it flat and folds it in half lengthwise
with both hands.

## What blocks a full solve

- The thirds fold (E6): end pinches, single-hand flaps (low or offset) and a two-hand end fold were all tried. In each
  the cross-body reach falls 34-107 mm short or the wrong finger pads touch the cloth, so E6, and after it E7 and E8,
  never fire. The missing piece is a cloth-folding skill, not physics.
- Motion: the wrist flexes 54-72 deg during the fold, beyond what the motion items accept.
- Robustness: the half fold (E5) holds on 1 of 3 perturbed starts.

## Run the plan

```
python reference/run_ref.py fold_towel reference/fold_towel/plan.py runs/fold_towel
```

The plan is tuned to the official start. Exact reproduction is expected only on the platform the run was made on
(aarch64 Linux) with the same wheels.

## Notes

`reference/_lib/hemfold.py` is an opt-in hem-on-hem half fold. It gives a neater half fold (hem gap 6-8 mm) but no
higher score, and the plan does not use it.
