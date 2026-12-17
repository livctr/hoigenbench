# peel_banana: status

"Peel a banana". Task version 6, seated body, 90 s episode.

**Level L1: feasible, not solved.** The scene, task text and rubric are complete and run end to end. A body run reaches
the first strip; there is no verified full solution, so the task counts as 0 in the benchmark score.

## Best run

- **30.77 / 100**, events E1-E4 of E9: a hand up, banana taken, stem snapped (peel split), first strip pulled down.
  Missing: E5 all three strips down, E6 flesh out of the peel, E7 banana on the plate, E8 peel beside the plate,
  E9 hands home.
- Files: Hugging Face dataset, `runs/peel_banana/`. Official start, t = 0, no assisting forces (audit OK: banana object
  hook, sourced support friction pairs).
- Re-run on 2026-12-14 with an identical log.

## What works

The body takes the banana, snaps the stem and pulls the first strip down by turning the two hands against each other.

## What blocks a full solve

Strips b and c (E5): every pose the left hand can reach puts the left arm into the trunk. An axial right-hand grip hits
the wrist's deviation and pronation limits during the turn. A hand-over re-grip has only one marginal candidate pose.

## Run the plan

```
python reference/run_ref.py peel_banana reference/peel_banana/plan.py runs/peel_banana
```

The plan reads the frozen template `pb_tpl.json`; the other `.py` files in this folder are its helpers. The plan is
tuned to the official start; exact reproduction is expected only on aarch64 Linux with the same wheels.

## Caveats

- An older plan reached every event (85.72) on task version 3. It is not a valid result: versions 4-6 changed the
  banana (start position, held base, strip lengths, a band-like peel strip), and that run's motion was unnatural (right
  forearm supinated 50-80 deg in a palm-up hold for about 64 s, left elbow locked nearly straight). On version 6 the
  same line of plans scores about 11.
