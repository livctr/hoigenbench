# clean_mirror feasibility (ADL-063)

2026-11-15, MuJoCo 4.0.1. Scene: drink_water's table and chair; a17_wall_mirror (static, glass 0.36 x 0.28
m, face y 0.21, glass z 0.84-1.12); the cabinet_door fixture as a tabletop cabinet at the right (liquid_medicine's size and
catch); spray_bottle_trigger and a17_cloth_pad (rigid folded cloth, standing on edge) inside it.

## 1. Reach (source/reach.yaml; taskcheck)

Seated reach checker (hoigenbench/taskkit/reach.py, multi-start IK) with the cabinet's five panels and the
mirror as keep-out boxes; the wiping contacts may touch the mirror box (the 10 mm pad lies between the palm and the
glass). Pad-centre points reach the glass's edge cells (pad 0.15 m: centre within 0.06 m of each edge).

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| door bar pull, door closed | R, power | (0.245, 0.033, 0.902) | **A** |
| door bar pull, door open 60 deg | R, power | (0.378, -0.197, 0.902) | **A** |
| spray bottle in the cabinet | R, power | (0.42, 0.135, 0.85) | **B** |
| standing cloth's top edge | R, pinch | (0.255, 0.16, 0.895) | **A** |
| bottle neck while spraying | R, power | (0.02, -0.08, 0.945) | **A** |
| pad on the glass (R_low_right) | R, palm | (0.08, 0.2, 0.9) | **A** |
| pad on the glass (R_high_right) | R, palm | (0.08, 0.2, 1.06) | **A** |
| pad on the glass (R_mid) | R, palm | (-0.04, 0.2, 0.98) | **A** |
| pad on the glass (L_low_left) | L, palm | (-0.16, 0.2, 0.9) | **A** |
| pad on the glass (L_high_left) | L, palm | (-0.16, 0.2, 1.06) | **A** |
| pad on the glass (L_mid) | L, palm | (-0.04, 0.2, 0.98) | **A** |
| pad on the glass (R_low_left) | R, palm | (-0.16, 0.2, 0.9) | **B** |
| pad on the glass (R_high_left) | R, palm | (-0.16, 0.2, 1.06) | **B** |
| spray bottle put back | R, power | (0.42, 0.135, 0.85) | **B** |

History: the first run without `touch: [mirror]` put every wiping contact in class D: the palm 1 cm in front of the
glass intrudes the mirror's keep-out margin; without boxes the same
points are class A (a probe: palm-forward points at y 0.08-0.20 all A). The wiping hand touches the pad, which
touches the glass, so the mirror is a touched box for those contacts.

## 2. Mechanisms

- **Cabinet door.** The cabinet_door fixture, catch 'low' (2.5 N at the bar to start opening, Jain et al. 2010 Fig. 7),
  hinge friction 0.10 N m; the same fixture and size as liquid_medicine / refill_soap (both L1). Not re-rigged.
- **Spray trigger.** spray_bottle_trigger, unchanged (rig: tasks/wipe_spill/source/feasibility.md section 2:
  leaves its stop at 8.3 N, full travel at 19.8 N, 3 strokes counted
  for 3 squeezes).
- **Wiping rig.** The rigid pad pressed flat on the glass by a
  compliant drive standing in for the hand (5 N along +y, a 400 N/m tangential PD along the success fake's raster, weak
  attitude centring; the body seated still): contact on 99 % of the frames, normal force median 5.6 N (5-95 % 1.7-10.4
  N), pad tilt <= 0.5 deg (it lies flat on the glass by contact), lag behind the target median 8 mm (max 16 mm),
  tangential drive force median 1.7 N (the friction a hand must supply: 0.4 x 5 N + the pad's weight 0.26 N); the
  rubric's coverage proxy from the rig's own log: 100 % of the 456 cells wiped >= 2 times (wiping on 70 % of the
  frames: the stroke ends are slower than 2 cm/s). The proxy and the flatness rule therefore behave on real contacts.
- **The cloth at rest.** Standing on its 10 mm edge, 3 cm from the cabinet's left panel: rest drift 0.0 mm / 0.0 deg
  over the 2 s null run, and on every perturbed start (taskcheck --starts).

## 3. Physics notes and stand-ins

- No liquid: the spray is re-checked from the bottle's pose (the centre line meets the glass within 0.6 m); "streak-
  free" is the two-pass coverage proxy. The cleaner's wetting (which lowers friction) is not modelled.
- The cloth is a rigid pad: it cannot fold around the fingers or conform to the glass; its friction on
  glass is an estimate (0.4).
- The mirror is 36 x 28 cm (the seated reach), not a full bathroom mirror.

## 4. Items no body has passed yet

Everything after the door opening: taking the 0.55 kg bottle out of the cabinet, the 20 N trigger stroke by the
holding hand's index finger while aiming, the pinch of the standing cloth, holding the rigid pad flat on the vertical
glass and stroking it (the hand must supply ~1.7 N of drag at a 5 N press), both returns and the door closing.
