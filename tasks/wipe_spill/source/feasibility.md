# wipe_spill: feasibility (2026-11-14)

## 1. Reach (seated_reach)

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| Power grasp on the bottle body from behind | R power | (0.17, 0.27, 0.86) | B |
| Bottle raised and tilted towards the spill | R power | (0.13, -0.05, 0.93) | A |
| Pinch on the towel in the dispenser's slot | R pinch | (0.35, 0.18, 0.855) | A |
| Palm flat on the towel, near edge of the spill | R palm | (0.0, 0.15, 0.745) | B |
| Palm flat, far edge | R palm | (0.0, 0.25, 0.745) | B |
| Palm flat, left edge | R palm | (-0.06, 0.20, 0.745) | B |
| Towel held over the trash can beside the chair | R pinch | (0.45, -0.18, 0.50) | A |

All required contacts are class A or B.

**Layout history.** With the spill at [-0.06, 0.28], its far and left edges were class C for a flat palm. The spill
moved to [0.0, 0.20]. The bottle moved to [0.17, 0.30] and the dispenser to [0.35, 0.18], keeping them clear of the
wiped area.

## 2. Mechanism rig: the trigger

**Setup.** The bottle is fixed. A finger force F, applied as the joint torque F x 40 mm (the patent's measuring
point), ramps 0 -> 30 N -> 0 twice, then is held at 30 N for 2.5 s and released.

| measure | design | rig |
|---|---|---|
| force at which the trigger leaves its rest stop | 8 N (preload, estimate) | 8.3 N |
| force at full travel (14 deg) | 20 N (US 8,322,631: 18.1-20.6 N at 40 mm) | 19.8 N |
| strokes counted for 3 squeezes (one held 2.5 s) | 3 | 3 |
| rest angle after release | 0 | -0.02 deg |

**Rig history.**
- v1 had the lever inside the bottle's body cylinder, and its stops were too soft: it rested 7-9 deg past the stop
  under the preload.
- The lever now hangs in front of a narrower shoulder and is excluded from colliding with its own bottle (object
  internal). Its stops use solref 0.004 / solimp 0.99-0.999.

## 3. Scene and audit (hgb taskcheck)

The scene builds, the audit after reset is clean, and the objects rest still (taskcheck output in the status line):
- the spray hook is an object mechanism of hoigenbench.sim.objects;
- the bottle-lever exclude is object-internal;
- the spill decal is a visual-only world geom with no collision.

## 4. Physics notes: what the simulator cannot do

- **No liquid.**
  - Neither the spray nor the spill is simulated.
  - A spray is a valid trigger stroke whose cone, computed from the pose, contains the spill.
  - "Dry" means wiped twice over 90 % of the patch.
  - The towel absorbs nothing, and the cleaner's wetness (which changes friction) is not modelled.
- **No tearing.** A pop-up dispenser presents the towel, a reading change.
- **The towel is a rigid 3 mm pad.** Paper towel is cloth. A crumpled or folded towel pressed under the fingers is
  close to a pad for wiping, but it cannot fold around the fingers.

## 5. Items nobody has passed yet

All items from E2 on. The risks are in rubric.md section 8:
- the 20 N trigger pull while holding the bottle;
- pinching the 3 g towel out of the slot;
- wiping with a light pad under a flat hand.
