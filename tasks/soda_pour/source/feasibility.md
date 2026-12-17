# soda_pour (ADL-035): feasibility

2026-11-15, MuJoCo 4.0.1.

## 1. Reach (source/reach.yaml; taskcheck)

taskcheck (MuJoCo 4.0.1, 06:02): steady_can_L B, tab_ring_R A, can_grasp_R A, glass_hold_L A, pour_over_glass_R A.
Every required contact is class A or B.

## 2. Mechanism rig: the pull tab and the scored panel

Rig only (not the task): the can held where it stands by a mocap weld (the steadying hand's stand-in), a 7 mm
fingertip sphere placed in the finger well under the ring, lifted straight up 8 mm, then carried along the ring's arc
about the rivet (0 -> 80 deg in 2 s). Empty can (fill 0) for speed; the B run repeats it with the 900 particles in
the can (same 15.4 N).

| quantity | value |
|---|---|
| peak probe-tab normal force before the panel broke | 15.4 N (target: the 15 N estimate) |
| tab angle at the break | 8.9 deg (panel 12.8 deg, damage past soften / 2) |
| final tab / panel angle | 97 deg / 96-100 deg (the panel at its 100 deg stop) |
| can drift / tilt while held | <= 0.3 mm / <= 1.4 deg |

Unsteadied (an earlier run without the weld, empty can 0.13 kg): the lift tipped the can 14-26 deg and slid it 30 mm
before the panel moved. A full can (0.38 kg) tips at ~2.3 N of ring lift (moment balance about the base's far edge:
3.73 N x 33 mm / (33 + 21 mm)): a person steadies the can (text step 1; C1).

After the panel folds to its stop, the tab's tip rests on it at ~67 deg; a finger pushing on beyond that meets a hard
stop (the rig's mocap pushed 92 N into it): a person stops there, as with a real tab.

## 3. Pour rig (soda_rig_B.json)

After the tab rig (900 particles in the can), the can welded to a mocap gripper, its mouth carried to 3 cm above the
glass's rim while tilting to 60 deg in 1.5 s, then tilted on at 15 deg/s: soda reaches the glass from 82 deg of tilt;
inflow ~170 particles/s (48 mL/s) at 110-130 deg; the glass half full (367 particles) at 5.8 s; 8-14 particles outside
both (in flight or missed: 1-3 %).

## 4. Physics notes

- The opening law is _a5_breakaway's M1 (the shared law, reused), on the panel's own hinge, driven
  only by the load its hinge carries (the tab's tip pushing the panel), state visible as the panel's pose, documented
  in text.md. Dry joint friction (frictionloss 0.02 N m, MJCF-native) keeps the bent
  panel where it was pushed.
- The force is an estimate (no published can-end acceptance value was found).
- The tab's nose plate collides only with the hands; its tip (a 1.2 mm capsule) presses the panel. The tab does not
  collide with the particles.
- Foam is not modelled (adaptation 1); "pour slowly" is a tilt-rate manner item.

## 5. Items no body has passed yet

Every item after E1. In particular the tab lift (a fingertip under the ring, ~15 N up, while the can is steadied) has
not been done by the body; the rig shows the mechanism opens at the estimated force. The body's fingertip lift force
has not been measured against 15 N.
