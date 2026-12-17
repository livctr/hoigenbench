# sharpen_pencil: feasibility (2026-11-14)

## 1. Reach (seated_reach machinery)

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| Pinch on the pencil, 3 cm below its point, standing in the cup | R pinch | the pencil at [0.20, 0.24] leaning to the person | A |
| Thumb and fingers on the sharpener's sides, from above, on the desk | L pinch | (-0.12, 0.20, 0.755) | A |
| Sharpener raised in front of the body, hole facing right | L pinch | (-0.03, 0.16, 0.86), paired with the next | A |
| Pencil horizontal, point in the sharpener 12 cm to the left | R pinch | (0.09, 0.16, 0.875), paired | A |
| Pencil held point up over the cup (return) | R pinch | (0.20, 0.24, 0.90) | A |

All required contacts are class A (arm only). The perturbed starts move the objects by <= 3 cm, inside the same
reach.

## 2. Mechanism rig

**Setup.** The real sharpener and pencil builders, with the solver as body v3 (implicitfast, CG, elliptic, impratio
10, noslip 10, dt 2 ms). The sharpener is fixed and the pencil sits on a rig mount (a slide and a hinge along its own
axis). The mount stands in for the aligning hand and is not part of the task. Steps:
1. Push the pencil in with an axial force F, ramped over 0.3 s.
2. Turn it at 1 rev/s with a velocity servo; the mean servo torque is the friction torque.
3. Remove the push and pull with a 2 N/s ramp until the pencil moves 2 mm.

| F (N) | friction torque (N m) | seat travel (mm) | pull-out (N) |
|---|---|---|---|
| 1 | 0.032 (sd 0.019) | 0.8 | 0.04 |
| 2 | 0.046 (sd 0.024) | 1.1 | 0.05 |
| 5 | 0.078 (sd 0.023) | 1.9 | 0.12 |
| 10 | 0.079 (sd 0.024) | 3.7 | 3.9 |
| 5, reverse sense | 0.078 | 1.9 | 0.12 |

**Readings.**
- **The pencil seats and turns** in both senses under 1-10 N of push. The sense matters only to the rubric (the
  blade's cutting direction).
- **The torque grows with the push**, more than the simple estimate mu F r / sin(12 deg) (0.003-0.034 N m).
  - The likely causes are the elliptic cone with impratio 10, torsional friction, and the contact radius growing as
    the 6 g pencil sinks into the cone walls.
  - At 5-10 N it levels near 0.08 N m. That may be the rig's servo limit: kv 0.05 gives at most 0.31 N m at stall,
    and the measured turn rate was 1.6 of 1.5 expected turns, so the servo was not stalled.
  - Real cutting torque is not known (U). The model's torque is descriptive, not validated.
- **Contact compliance.** The seat travel of 0.8-3.7 mm is the compliance of a light body's soft contacts: the radial
  sink is up to 0.8 mm at 10 N. The tip sphere and the bore walls already use a stiffer impedance (solimp 0.99 0.999,
  as the towel's flex: mujoco_upgrade.md 7.3).
- **The taper self-locks** after a hard push: 3.9 N to pull the pencil out after a 10 N push. mu 0.4 exceeds
  tan 12 deg = 0.21, so this is physical for a rigid taper. A hand can pull 3.9 N.

**Rig history.**
- v1 locked solid: a hexagonal point inside a 12-faceted cone interlocks.
- v2 let the fast-moving pencil tunnel through the 1 mm cone walls when the push started as a step.

The builder therefore has:
- a smooth spherical tip as the only part that touches the cone;
- a slimmer pencil cone (7 deg), which keeps the hexagonal shoulder in the cylindrical guide;
- 3 mm cone walls.

## 3. Scene and audit (hgb taskcheck)

- The scene builds.
- The audit after reset is clean: three free objects, no mechanism, no hooks.
- The three objects rest still over 3 s (drift < 2 mm). That includes the pencil leaning in the cup.
- The real 3 s null run scores 0.

## 4. Physics notes: what the simulator cannot do (the stand-in)

- **No cutting.** No shavings form, the pencil does not get shorter, the point does not change, and the pencil does
  not advance into the cone as it is cut. The success criterion is a proxy: cutting-sense turns while engaged
  (rubric.md section 0).
- **The pencil's point is a sphere** (1.8 mm radius, a worn point) on a slim cone. Only the sphere touches the
  sharpener.
- **The resisting torque is friction only.** The cutting torque is not modelled separately; see section 2 for the
  value and its uncertainty.

## 5. Items nobody has passed yet

All items from E2 on: no policy has run this task. Named explicitly: **X3, E6 and M3 have not been
passed by any body** (nor C2 / C3, which need >= 1 net turn since CHOICE SP-2). The two risky skills are in rubric.md
section 8:
- rolling the pencil in the fingers under load;
- the left-hand hold of a small box against the twist.

**Stroke arithmetic.** 6 net turns = 2160 deg.
- At ~30 deg per stroke (the seated body's measured cap-twist windows in drink_water were 24-38 deg) that is ~72
  strokes. At ~1 stroke per second that is ~72 s: past M4's 25 s full-credit band and past the 60 s episode.
- A person rolls a 7 mm pencil about half a turn per finger roll (thumb travel ~11 mm on a 22 mm circumference,
  estimate) and adds forearm rotation, so 6 turns take ~12-24 strokes, ~8-16 s (estimate; no timed data found).
- The bands are a person's, so they stay. If a reach / rig study shows this body cannot exceed ~30 deg per stroke on
  a 7 mm rod, that is a change-rule case (a) and goes to a numbered CHOICE with the evidence; not before.
