# scrape_scraps feasibility (ADL-055)

2026-11-15, MuJoCo 4.0.1. Scene: drink_water's table and chair; catalog dinner_plate (YCB enamel plate,
258 mm, 279 g) with six a17_scraps lumps on it; catalog dinner_fork; the lidded_box builder as the scrap bin (0.20 x 0.20 x
0.17 m, front face 6 cm onto the table, lid stop 80 deg); a17_zone drying mat at the left.

## 1. Reach (source/reach.yaml; taskcheck)

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| lid tab, closed (lift) | R, pinch | (0.34, 0.053, 0.915) | **A** |
| lid tab, open at the 80 deg stop (pull shut) | R, pinch | (0.34, 0.229, 1.115) | **A** |
| fork handle on the counter | R, pinch | (0.185, 0.073, 0.752) | **A** |
| plate rim at rest | L, pinch | (-0.12, 0.22, 0.762) | **A** |
| plate rim, the plate tipped 25 deg over the bin | L, pinch | (0.063, 0.11, 1.058) | **A** |
| fork in a tripod grip, scraping | R, pinch | (0.13, 0.07, 1.03) | **A** |
| plate rim, set down on the mat | L, pinch | (-0.36, 0.14, 0.762) | **A** |

Layout history: with the bin's front 14 cm onto the table and the lid's default 95 deg stop, the open lid's tab stood
at (0.36, 0.37, 1.12), ~0.75 m from the right shoulder (closing it would need a large lean); the bin moved to 6 cm and
the stop to 80 deg (the open tab at 0.67 m: class A). The plate is held over the bin's front half (its centre y 0.11)
so that its back rim clears the open lid by ~1 cm.

## 2. Mechanisms

- **Lid.** The lidded_box builder: a friction hinge (frictionloss = 1.3 x the lid's gravity torque, so it stays where it is
  left: 0.14 N m), stiff stops at 0 and 80 deg. Rig (2026-11-15): set to 80 deg and to 70 deg
  it holds for 1 s (no drift).
- **Scraping rig.** The plate moved kinematically (the hand's
  stand-in: up 0.27 m, then over the bin tipped 25 deg, 1.8 s), the lid open, the fork driven by a compliant xfrc
  drive (300 N/m capped at 3 N + gravity; attitude PD in the fork's inertial frame) pushing each lump along the plate
  past its low edge: **6 of 6 lumps in the bin**, 0 left on the plate; no lump left the plate during the carry; the
  fork pressed on the plate with a median 0.4 N (95th percentile 1.2 N); two lumps went in together with the lump
  pushed before them. Rig history: (1) the plate's straight path from the counter to the bin passed its edge through
  the bin's wall (a kinematic plate penetrating a static wall: the lumps flew; fixed by lifting first, as a person
  does); (2) an attitude PD written in the body frame instead of the inertial frame was unstable about the fork's long
  axis and MuJoCo reset the state (the lid then read closed); fixed.
- **Rest.** Plate, scraps, fork and lid rest still over the null run (drift 0.0 mm / 0.0 deg) and on every perturbed
  start (taskcheck --starts).

## 3. Physics notes and stand-ins

- Scraps are rigid lumps (friction 0.5 own; 1.0 against the plate under MuJoCo's max rule): they cannot smear or
  stick. At 1.0 they do not slide off a plate tipped 25 deg by themselves (tan 25 = 0.47), so the fork does the work, as
  with sticky food; a plate tipped beyond 45 deg sheds them without the fork (scored by C1, not the outcome).
- Light-part check: 2 N x 0.0101 x 1.6e-5 / 0.004 kg = 0.08 mm at a 2 N push (budget 0.3 mm).
- The step pedal is not modelled: the lid is lifted by hand (adaptation 1).

## 4. Items no body has passed yet

Everything after the lid opening: the fork pick-up from the counter (a thin utensil lying flat: precision family),
holding the 0.28 kg plate by its rim tipped over the bin with one hand, the fork pushes, the level carry to the mat,
pulling the lid shut.
