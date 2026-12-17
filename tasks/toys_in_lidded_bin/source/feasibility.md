# Feasibility: toys_in_lidded_bin (ADL-073) - DRAFT

2026-11-14. Body: SMPL-X v1.1 neutral, betas 0, `body: {preset: v3}`, seated as drink_water.

## 1. Reach (kinematic)

Tool: a reach script on hoigenbench/validation/seated_reach.py. The box is an open analytic box
(x -0.05..0.35, y 0.06..0.31, z 0.74..0.94, 6 mm walls).

| contact | hand / kind | point | class | shoulder dist |
|---|---|---|---|---|
| lid_tab (the closed lid's finger lip) | R pinch | (0.15, 0.052, 0.945) | A | 0.438 |
| lid_open_60 (the lid's front edge at 60 deg) | R pinch | (0.15, 0.185, 1.157) | A | 0.586 |
| lid_top_at_90 (the open lid's top edge, pulled forward to close) | R pinch | (0.15, 0.30, 1.18) | A | 0.704 |
| lid_face_at_90 (alternative: palm on the open lid's face) | R palm | (0.15, 0.30, 1.08) | B (13.5 deg flexion) | 0.686 |
| plush_L / plush_R | L / R power | (-0.25, 0.18, 0.81) | A / D (right wrist at its margin) | 0.603 / 0.722 |
| block_a_L / block_a_R | L / R pinch | (-0.12, 0.16, 0.76) | A / A | 0.597 / 0.657 |
| block_b_R | R pinch | (0.42, 0.20, 0.76) | A | 0.684 |
| drop_in_box_R / _L (a toy held inside the box, below the rim) | R / L power | (0.15 / 0.05, 0.185, 0.91) | A / A | 0.575 / 0.611 |

Every required contact group is class A. The plush toy needs the LEFT hand (the right hand across the midline is
class D): the text names the left hand for it. An earlier check of the draft found pushing the open lid shut (at
80 deg) class B, 13.6 deg; pulling its top edge forward is arm-only here.

## 2. Mechanism rig: PASS

The box alone in a bare MuJoCo model with the task's solver options (implicitfast, CG, elliptic cones, impratio 10,
noslip 10); forces applied by the rig only.

| check | result | expected |
|---|---|---|
| lid released at 5 / 30 / 60 / 80 / 94 deg, 2 s | drift 0.0 / 0.0 / 0.0 / 0.0 / 0.0 deg | holds (lid support) |
| smallest upward force at the tab that opens it past 5 deg | 3.1 N | 3.0 N derived ((m g D/2 + frictionloss) / lever) |
| 5 N up-and-back push at the tab | stops at 95.0 deg | the stop (95 deg) |
| 3 N push toward the person on the open lid (from 85 deg) | 0.0 deg (closed) | closes |

Without the noslip pass MuJoCo's soft dry friction creeps (a lid left at 5 deg fell shut within 2 s; at 30 deg it lost
6 deg): every contact-v3 task has noslip_iterations 10, and this task.yaml does. Scene check (scene_check.py, body held
2 s after reset): every object 0.00 mm / 0.00 deg; audit clean, the lid hook classified "object mechanism hook
(allowed)" (also on the 16 perturbed starts).

## 3. Physics notes

- The box is static (furniture-like); a real 1-2 kg box could slide if pushed hard. Nothing in the task pushes it.
- The plush toy is a rigid ellipsoid with the standard prop contact (text.md adaptation 4); a real plush toy is
  squeezed into the hand.
- The lid opens toward the person's face only to 95 deg (its stop); toy-chest lid supports are a safety requirement
  (ASTM F834, unverified) and the friction model reproduces "stays where it is left".

## 4. Items no body has passed yet

No body or policy has attempted the task: every item from E2 on is unverified on a body. Expected hard parts: the tab
pinch and swinging the lid through its arc (a hinge-arc motion like the cabinet-door grasp skill, 5/10 held out), a
26 mm block off the table (precision family), the rigid plush toy (power family, 16 cm ellipsoid), lowering a toy
into a 20 cm deep box without the hand catching the rim.
