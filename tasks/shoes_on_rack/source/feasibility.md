# Feasibility: shoes_on_rack (ADL-071) - DRAFT

2026-11-14. Body: SMPL-X v1.1 neutral, betas 0, `body: {preset: v3}`, seated as drink_water.

## 1. Reach (kinematic)

Tool: an authoring script on hoigenbench/validation/seated_reach.py. The rack is an analytic keep-out box
(x -0.18..0.18, y 0.13..0.45, z 0.74..0.79). The grasp from above is modelled as the palm over the instep (palm normal
down, fingers along the shoe), the probe's "mouse grip".

| contact | hand / kind | point | n, f | class | shoulder dist |
|---|---|---|---|---|---|
| shoeR_pick (palm over the right shoe's instep, 45 deg yaw) | R palm | (0.349, 0.139, 0.835) | down, along the toe (45 deg) | A | 0.582 |
| shoeR_on_rack (toes away, heel at y 0.15) | R palm | (0.07, 0.22, 0.885) | down, +y | B (flex 4.6, rot 1.7 deg) | 0.620 |
| shoeL_pick | L palm | (-0.349, 0.139, 0.835) | down, along the toe (135 deg) | A | 0.582 |
| shoeL_on_rack | L palm | (-0.07, 0.22, 0.885) | down, +y | B (flex 4.6, rot -1.7 deg) | 0.620 |
| shoeR_side_pinch (optional: thumb and fingers on the side walls) | R pinch | (0.349, 0.139, 0.800) | across the shoe, fingers down | A | 0.593 |

Every required contact is class A or B (the task class is B: a 4.6 deg lean to set a shoe toes-away on the rack). An earlier
check of the boot reading (wrap round the shaft) found the same spots arm-only.
The probe found a transverse hand on a toes-away shoe 25-30 cm out of reach (probe notes, try 2): a
person sets it down with the fingers along the shoe, as checked here.

## 2. Mechanisms

None (static rack, free rigid shoes). Scene check (the body held 2 s after
reset): both shoes drift 0.00 mm and tilt 0.00 deg at the official start, audit clean
(also the 16 perturbed starts).

## 3. Physics notes

- The shoe is the earlier probe's rigid closed sneaker (shoe.py): no collar opening, laces or soft upper. A person
  picks a shoe up either by hooking the heel counter through the collar or from above (thumb on one side wall,
  fingers on the other); only the second exists on this model. The text describes it.
- Object-on-table friction is 1.0 (MuJoCo's max rule). The sourced support-friction values would let a shoe slide
  more easily on the rack board.

## 4. Items no body has passed yet

Every item from E2 (a low sneaker lifted) on. The probe's five grasp attempts on this shoe held it briefly and lost it
within 0.45-0.6 s of the lift (probe notes: the closed top gives the fingers nothing to oppose the
thumb; the thumb metacarpal props the hand up). The rest of the chain (carry, turn toes-away, set down on the rack,
release) is shown unassisted for the ankle-boot reading (probe task adl_probe_071b, not released: 8 of 9 held-out runs). None of the
items is shown infeasible; the blocking step is the grasp (control and object model, not a threshold).
