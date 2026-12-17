# load_plate_dishwasher: feasibility (status pending_physics)

## 1. The missing capability

The lower rack's floor is 0.16 m above the floor, its tines to 0.26 m; pulled out 0.30 m it lies over the open door
(at ~0.11-0.16 m), 0.3-0.8 m in front of the counter line. Standing (heels at (-0.30, -0.30)) the right palm would have
to reach ~1.1 m below the shoulder: class D for the static stance (a reach-sphere screen). The standing check:
the lowest held posture so far puts the hands at ~0.55 m (hip 60 / knee 30 deg, no skill makes it) and FALL_DROP_M
(0.15 m COM drop) calls deeper squats a fall. Needed: a balanced deep squat (or a kneel with a kneel-to-stand
transition) and FALL_DROP_M revisited. The door's handle bar (0.80 m, closed) and the plate on the counter are class
A-B.

## 2. Mechanism rig

The dishwasher as in unload_glasses (door latched at rest, falls open from 30 deg; racks blocked by the closed door).
The plate (catalog dinner_plate: 258 mm, 0.28 kg; profile estimated) stands between tines spaced 35 mm (29 mm gap for a
24 mm plate profile) [E]; not yet rigged standing in the tines.

## 3. Items no body has passed yet

All; none can be attempted honestly until the deep-squat capability exists.

## Scoping, 2026-11-21: NOT L1 yet

Section 1 predates `balance: v2` + `LowReach` . The task declares `balance: v2` (task.yaml version 2; taskcheck --write-rest --starts READY). LowReach + Rise from this
stance (heels (-0.12, -0.30)), generic standing env (no dishwasher keep-outs), 0.28 kg at the hand
(an authoring rig): plate-rim palm targets in the lower rack
pulled out 0.24 m, (0.25, -0.12, 0.42) and (0.22, 0.00, 0.42): stance kept both (margin 22 / 25 mm, COM down ~250 mm),
palm lowest 0.39 / 0.38 m, but the palm ends **88 / 124 mm** off (short forward by 7-10 cm, 5-6 cm too far right).
Height is within LowReach's envelope; the forward + sideways combination is not. Next: a layout / stance change or
more planner reach, then the plate-in-tines rig (section 2: not yet rigged).

## Scoping (2026-11-21): backing the stance off does not fix the reach
LowReach + Rise (balance v2, generic env, 0.25 kg) to the glasses' palm targets (0.30 / 0.48, -0.035, 0.56) from heels
(-0.12, -0.45): 174 / 90 mm; from (0.0, -0.45): 93 / 175 mm (stance kept; palm short forward, ends at y -0.09..-0.18, and
3-7 cm too far right). So the misses are not the stance distance. Next:
LowReach's palm feedback (corr_mode "palm", corr_iters > 1) or lower grasp heights; then a layout change if still short.

## Reach (2026-11-21): the lower-rack plate targets are reachable from the task's stance (body v4)
LowReach + Rise, balance v2, generic standing env, heels (-0.12, -0.30) (task stance, unchanged), 0.28 kg at the hand,
**without the measured-posture correction** (`LowReach(..., correct=False)`): plate rim targets (0.25, -0.116, 0.42)
and (0.22, 0.004, 0.42): palm ends 28.7 / 35.3 mm off, stance kept (margin >= 17 mm), back standing. The residual is a
steady servo sag (palm 2.2-2.7 cm low, 1.9-2.4 cm short in y), so a plan aims ~2.5 cm high / 2 cm far. The 74-175 mm
misses of the two scopings above came from LowReach's default one-step joint correction (it moves the palm away after the sweep had
brought it within 3-4 cm); `corr_mode="palm"` (2-4 steps) diverges here and loses the stance (falls) in 6 of 6 runs.
Runs p1_h0 / p2_h0. Rack rigs: not done (unload_glasses'
rig has the door / slide parts to copy; the lower rack needs the door horizontal).

## Rig + reach (2026-11-21): every success-gating interaction rigged (2/2) and reached on body v4; ready for L1
**Rig** lp_rig.py (an authoring rig, from the unload_glasses rig; no
body, no glue, no xfrc, no state set; the task's own builders and params; stand-ins H = flat skin finger plate on capped
servos, G = two skin pads on x/y/z + pitch, squeeze SQ 40 N). Runs **lp12** (tine gap x -0.1475, bank 0) and **lp13**
(gap -0.1125), both pass the chain: door pulled past the latch (24.5 N), let go at 15 deg, falls to 90 (E1; last finger
contact 0.024 s before the 3 deg crossing); lower rack pulled by its bar to 0.362 m (E2 >= 0.24; text "at least 30 cm";
finger on the bar at the 1 cm crossing); plate pinched at its right rim (upper pad = thumb on the rim top, 4.5 cm in;
lower pad = fingers, a 4 mm pad slid under the well, 3 mm above the counter), lifted 0.24 m level (tilt 0.6 deg), carried
out past the counter's front edge, turned on edge (pitch 90 -> 0: hangs below the grip, face normal along x), lowered
into the tine gap until it touched the rack, released (E3, E4: axis 88.4 deg from vertical, centre 0.9 cm from the gap
centre, contact dw_lower only); rack pushed in by its bar to 0.000 with the plate still in its slot (E5); door lifted
from horizontal to 0.0 (E6; contact median 32 N, 0.1 s peak 64 N, as unload_glasses).
Rig lessons (lp1-lp11): a box pad on the plate's 6 mm rim is ONE contact point (box-cylinder), so a rim pinch is a
pivot and the plate dangles 20-50 deg and strips out on the counter edge; segmented pads (3 x 2 cm) plus the thin finger
pad under the well (lever ~4 cm) hold it level; carry straight out past the counter edge before turning (the back half
hit the counter on a diagonal carry); park the other hand out of the turn's sweep.
**Reach (body v4, task stance (-0.12, -0.30), unchanged)**: door bar and door lift as unload_glasses (same dishwasher
and stance: tasks/unload_glasses/source/feasibility.md); lower rack bar
(LowReach, correct=False): closed, aim (0.28, 0.005, 0.30): palm 4.0 cm in front of the bar,
0.7 cm above (lb0); pulled 0.30 / 0.36 m: palm 3.2 / 1.9 cm in front, 1.5 / 1.3 cm above (lb30, lb36); plate in the gap
at rack 0.36, aim (0.2525, -0.185, 0.45), 0.28 kg: palm (0.250, -0.201, 0.431), 1.3 cm from the plate's top rim (pl36);
stance kept in all (COM drop 0.23-0.32 m, margin >= 21 mm). Plate pick-up (standing ReachChecker): a wrap
at the plate's right rim edge on the counter A (3.1 mm); wrist points lifted 20 cm and out past the counter edge
(y -0.27, z 1.15) A; palm-down lever on the rim edge D at 0.9 mm and wrist points 2-5 cm over the counter D (3-34 mm).
**Open (not L1-blocking, for L3):** Rise while holding the door near horizontal, ~14 N at the bar
(corrected 2026-11-25; the earlier "~60 N" was the leaf's whole weight, not the lift force: measured on the model at
90 deg, gravity moment 22.3 N m - spring 12.7 N m (8.09 N m/rad) = 9.5 N m net -> 14 N to hold at the bar (r 0.68 m),
15.5 N to start lifting with the 1 N m hinge friction; 43 N only at r 0.22 m, the earlier rig point) (a skill-library gap, as unload_glasses); the
rubric's thumb-opposition test of E3 needs a body hand (the rig's pads are its stand-in).

## Rig (2026-11-22): plate pick-up with FINGER-SIZED pads on dinner_plate_shell (addresses a review finding)
**Rig** = the previous lp_rig.py (same chain, same stand-ins, the task's own builders and
params: task v3, plate = dinner_plate_shell since v3) with: the lower ("fingers") pad **10 mm thick** (lowpad_half
0.005, as the body's fingertip: Index4 capsule r 3.98 mm + 2 mm pad sphere), spanning 3-13 mm over the counter
(lowpad_z 0.009), its inner end at r 96 mm (grip_in 0.033). The shell fits it: its underside is 12.3 mm at r 96, 14.3 at
r 100, 18-21 mm under the rim (mj_ray on the built plate). Fix found on the
way: the previous rig's upper ("thumb") pad rested 9 cm above the plate, 4 cm beyond its 5 cm slide range, so it never reached the
plate (the lower pad levered the near rim up into it; v1-v3: 13-20 deg tilt, plate dropped). New opt-in `top_gap` starts
the thumb pad 8 mm over the bead; `open_q -0.01` opens the pads 1 cm wider at the release.
**Runs** (`top_gap=0.008 open_q=-0.01 grip_in=0.033`; SQ 40 as lp12): **w3** and its re-run
**w3r** identical (every key): E1 door 90 deg, E2 rack 0.362 m, plate lifted 0.204 m at a steady 10 deg tilt (far edge
UP: the pinch couple, as a hand holding a plate by its rim), carried out past the counter, turned on edge, lowered into
the tine gap (x -0.1475), released: E4 axis 85.9 deg from vertical, in the slot box, contact dw_lower only; E5 rack in
with the plate in its slot; E6 door shut (plate 85.3 deg, in slot). Pads after the lift (w3r `pads_after_lift`):
thumb pad 40.0 N on the rim top (r 106 mm) and bead (r 126 mm); finger pad 43.4 N under the well wall at r 101.5 mm,
z 15.1 mm (inboard of the thumb: the couple holds the plate). Grip depth: grip_in 0.030 (pad end at r 99 mm) also
passes (w1 SQ 40: E4 86.1 deg; w2 SQ 25: E4 85.0 deg).
**Reach:** the grip is the previous rig's rim pinch at the plate's +x edge (pads 3.3 cm in from the rim edge), so its standing
ReachChecker points stand (wrist 7 cm out / 2-4 cm up A, rim-edge wrap A, lifted
20 cm A, out past the counter edge A); the rest of the chain's reach is as above.
**Lower pinch force** (same args + SQ): **w4 SQ=20** all E1-E6 pass (lift 0.202 m, tilt 9.5 deg, E4 axis 85.0 deg; pads
20.0 / 23.5 N); **w5 SQ=12** all pass (lift 0.204 m, tilt 9.5 deg, E4 73.5 deg; pads 12.0 / 15.3 N). So the grip does
not need lp12's 40 N. **Limits:** the pads are flat skin boxes (thumb 12 mm, fingers 10 mm x 36 mm x 60 mm).

**Door bar (task v4, 2026-11-25):** the finger gap behind the door bar is 27 mm (was 21 mm, unsourced);
bar axis 36 mm in front of the door face. Reach rows above were taken on the 21 mm bar (the bar is 6 mm nearer the person now).
