# close_umbrella: status

"Close an umbrella and fasten its strap". Task version 9, seated body, 96 s episode.

**Level L1: every event fires, not verified.** The scene, task text and rubric are complete and run end to end. The
best run fires every event, but it was never reviewed for motion quality or robustness and has known open issues
(below). It is not a verified solution, so the task counts as 0 in the benchmark score.

## Best run

- **82.15 / 100**, events E1-E7 of E7: umbrella in hand, runner released, collapsed, canopy wrapped, strap wrapped,
  snapped (tab fastened), set down closed.
- Files: Hugging Face dataset, `runs/close_umbrella/`. Official start, t = 0, no assisting forces (audit OK: the
  umbrella's own internal mechanisms and hooks only).
- Re-run on 2026-12-14 with an identical log.

## What works

From t = 0 the body picks the umbrella up, releases the runner, collapses it, gathers the canopy, winds the strap about
one turn, presses the hook-and-loop tab shut with a middle-finger drag and sets the umbrella down.

## Open issues

- The fastening is knife-edge. Only one value of the plan's orbit angle (-44 deg) both fastens the tab and keeps E7;
  -40, -42, -45 and -47 fail, and three other press approaches failed.
- Posture: the right wrist deviates 20-29 deg and the shoulder rotates 60-67 deg at the gather pose (22-35 s). The left
  wrist extends about 66 deg at the runner pinch.
- Model: the canopy is a stand-in of 8 rigid, spring-loaded gores (no cloth). In v9 the strap's hook-and-loop fastener
  is active, with a 30 N opening force that is an estimate.

## Run the plan

```
python reference/run_ref.py close_umbrella reference/close_umbrella/plan.py runs/close_umbrella
```

The plan is tuned to the official start; exact reproduction is expected only on aarch64 Linux with the same wheels.
