# Feasibility: toilet_flush (ADL-045)

## Reach (standing; the standing ReachChecker)

taskcheck skips the reach check for standing tasks; this is the standing IK (hoigenbench/validation/standing_tasks.py:
legs fixed, arm only = A, arm + trunk inside TRUNK_BOX_DEG (5 deg flexion) = B, else D; targets are WRIST positions,
~7-8 cm above / behind the contact). Not modelled: the toilet as a keep-out, an ankle lean, a squat.

| layout | targets (wrist) | result |
|---|---|---|
| in front, feet (0, 0.0) / (0, 0.05) | seat / lid top edges raised or at 80 deg, lever (left of the tank, 0.70 m) | all D, 6-46 cm short |
| beside, feet (0.38, 0.50) | the same, edges' middles; lever right 0.78-0.90 m | L: seat / lid A-B, lever B at 0.84, A at 0.90; R: all D |
| **final**, feet (0.46, 0.48) | seat top corner raised (0.15, 0.60, 0.88) / at 80 deg (0.15, 0.53, 0.86); lid top corner raised (0.15, 0.70, 0.96) / 80 deg (0.15, 0.56, 0.92); lever tip (0.26, 0.66, 0.87) | **L: A, B, A, A, A**; R: all D |

The final stance was moved 8 cm right of the first side layout: at (0.38, 0.50) the hanging left hand rested on the
raised seat and pushed the standing body out of balance during the settle. Only the left hand reaches the parts from
this side, so the scene's natural hand is the left; the events accept either.

## Mechanism

A rig through env.step (the balance controller running), test forces in xfrc_applied (a RIG, not the task):
- seat: a 3 N push at its top edge until 80 deg, then let go: down on the bowl 2.8 s later (soft close), 0.0 deg;
- lid (after the seat): down on the seat 3.1 s after the let-go; lid pushed first with the seat raised: both come down
  together (3.1 s);
- lever: starts at 1.1 N at the handle tip, full stroke (45 deg) at 6.8 N, back on its rest stop 0.03 s after release.
- Rest: all parts still over the null run (the raised lid first rested on a centre-mounted lever arm: the lever moved
  to the tank's corner; the raised seat and lid first overlapped: hinges 20 mm / 25 mm apart, stops 94 / 102 deg).

## Physics notes

- No water; the flush is the lever press-and-release (text.md adaptation 3).
- Soft-close dampers: 4 / 3 N m s/rad (chosen to lower in ~3 s, product range 3-5 s).
- Balance v2: the reach is arm-only at the corners; no squat needed.

## Items no body has passed yet

All of them: no policy has attempted this task. Hard parts: reaching the raised seat's top corner across the body with
the left hand from a standing stance, pulling it past upright without tipping the stance, the lever press at 0.80 m.
