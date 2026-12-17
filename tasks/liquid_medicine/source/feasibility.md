# liquid_medicine (ADL-059): feasibility

2026-11-15, MuJoCo 4.0.1. Scene: refill_soap's tabletop cabinet (same place, same door) holding the new
`a14_cr_bottle` (threaded_bottle + child-resistant outer shell, 150 particles = 42 mL) and the new `a14_dosing_cup`
(30 mL class, 10 mL line); builders in hoigenbench/sim/objects/a14_medicine.py.

## 1. Reach (source/reach.yaml; seated_reach via taskcheck)

Contacts: the door bar closed and opened 60 deg (refill_soap's, classes A / B there), the bottle in the cabinet (a power
grasp at (0.34, 0.22), 4 cm right of refill_soap's refill), the cup in the cabinet (a pinch at (0.25, 0.21)), the bottle
on the table (0.05, 0.15) for the right hand and steadied by the left, the cap push-and-turn from above-front, the pour
over the cup at (-0.06, 0.20), and the bottle back in the cabinet. Classes: taskcheck prints them
(all required contacts must be A / B; the cup-on-table pinch is
optional, `decided`).

## 2. Mechanism rigs

### 2a. Child-resistant push-and-turn cap (an authoring rig)
A kinematic vise holds the bottle; a speed-capped torque (3 rad/s, torque on below the cap) and a downward force on the
OUTER SHELL stand in for the hand.

| test | push | torque | result |
|---|---|---|---|
| A rest 2 s | - | - | bottle, cap, cup drift 0.0 mm; shell at its upper stop |
| B turn, no push | 0 N | 0.25 N m CCW, 1 s | inner cap turned 0.5 deg (the shell spins on it): not opened |
| C turn, light push | 6 N (< 9.3 N engage) | 0.25 N m CCW, 1 s | 1.3 deg: not opened |
| D push and turn | 14 N | 0.25 N m CCW | unscrewed through 390 deg and free in 1.44 s; shell depressed 2.5-2.8 mm |
| E push and turn back | 14 N | 0.25 N m CW | caught the thread and seated in 0.95 s |
| F seated, no push | 0 N | 0.4 N m CCW / CW, 1 s each | 1.9 deg / 0.0 deg: stays closed |

Numerical aids found on the rig (in the builder's docstring): the shell's slide armature 0.05 kg (a 3 g slide overshot
the 4 ms stroke limit by 1.3 mm under 14 N and its lugs locked under the inner lugs), spin armature 1e-4 kg m^2 and an
inertia floor 1e-5 kg m^2 (as the thread follower / threaded_bottle cap). A rig drive must be speed-capped: a pure
0.25 N m torque on the free shell spins it to ~1e4 rad/s and its damping then drives the cap (not a hand's behaviour).

### 2b. The dose pour (an authoring rig)
A kinematic drive tilts the open bottle (cap moved to the table; bottle and particles placed together upright on the
table) about its mouth over the cup standing on the table; it stops tilting when the cup holds `stop` particles and
tilts back at 60 deg/s. Flow starts at 96-107 deg of tilt.

| tilt rate | stop at | mouth vs cup rim centre (x, z) | in cup | dose | error | spilled | cup pushed |
|---|---|---|---|---|---|---|---|
| 20 deg/s | 20 | -4 mm, +20 mm | 35 | 9.8 mL | 2 % | 21 | 15 mm |
| 20 deg/s | 26 | -4 mm, +20 mm | 44 | 12.3 mL | 23 % | 21 | 15 mm |
| 10 deg/s | 26 | -4 mm, +20 mm | 35 | 9.8 mL | 2 % | 21 | 15 mm |
| 20 deg/s | 33 | -4 mm, +16 mm | 55 | 15.4 mL | 54 % | 5 | 17 mm |
| 20 deg/s | 33 | +8 mm, +10 mm | 12 | 3.4 mL | 66 % | 138 | 17 mm |

So the 10 mL line is reachable within X5's +-10 % band (2 of 5 rig trials, both 9.8 mL) with a slow tilt and an
anticipatory stop: the stream keeps flowing while the bottle tilts back (9-18 particles after the stop), as a person
knows. Where the mouth sits matters (a mouth on the bottle's side of the cup sends most of the stream past it). In
these rig runs the kinematic bottle grazed the 6 g cup (moved 15-17 mm) and 5-21 particles spilled; X9's full band (<= 5
% of what left the bottle) was not met (best 5 of 60 = 8 %, X9 0.83; the 9.8 mL runs 21 of 56 = 38 %, X9 0): the spill
item is the hardest manner item here, partly because the rig's kinematic bottle pushed the cup.

Second set after review, aimed mouth:

| tilt rate | stop at | mouth (x, z) | in cup | dose | error | spilled / left the bottle | cup pushed |
|---|---|---|---|---|---|---|---|
| 20 deg/s | 18 | -4 mm, +16 mm | 31 | 8.7 mL | 13 % | 6 / 37 = 16 % | 17 mm |
| 10 deg/s | 20 | -4 mm, +16 mm | 27 | 7.6 mL | 24 % | 6 / 33 = 18 % | 17 mm |
| 20 deg/s | 20 | -8 mm, +18 mm | 39 | 10.9 mL | 9 % | 15 / 54 = 28 % | 21 mm |

X9 full (<= 5 %) is still not shown: the best spill share is 8 % (set 1) to 16 % here, X9 0.45-0.83. In every rig run
the kinematic bottle shoved the 6 g cup 15-21 mm (a held or steadied cup, as the text allows, would not move), so the
rig's spill is an upper bound; an open item, not a change: X9 stays as written (rule (a) needs a body showing it
infeasible, which this rig does not).

## 3. Physics notes

- The liquid is drink_water's particle stand-in (r 3.5 mm, v_p 0.28 mL calibrated in the 500 mL bottle); the dose is a
  count (10 mL = 36 particles; 1 particle = 2.8 % of the line). The rubric's +-10 % band = +-3.6 particles.
- The 28 mm neck (bore 21.8 mm, 3.1 particle diameters) flows like drink_water's; a real medicine bottle's bore is
  narrower (adaptation 4).
- The dosing cup's mass (6 g, estimate) makes it easy to knock; a bottle resting on its rim moves it (rig 2b).
- The snap-fit dosing cup over the cap is not modelled (adaptation 2); the real cap ratchets shut without a push
  (adaptation 5).
- thread_coast_stop is off for this bottle (its driver test counts only the cap's own colliders and would stop the cap
  while the shell's lugs drive it); an engaged cap released at speed coasts ~4 deg at 5 rad/s against the 0.06 N m
  running torque (I w^2 / 2 tau with the 3e-4 kg m^2 follower armature).
- Light-part check (the rule for sub-gram parts): no part here is below 3 g (cap 3 g, shell 3 g with floors), and the
  particles are drink_water's.

## 4. Items no body has passed yet

Everything after opening the door: the take-outs with the body, the push-and-turn with one hand while the other holds
the bottle, the precise pour (X5), the re-cap, the return. drink_water's unscrew / re-screw and pour skills exist
but not with a push.
