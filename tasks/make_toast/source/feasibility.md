# Feasibility: make_toast (ADL-008), PENDING_PHYSICS

2026-11-14. Built on MuJoCo 3.14 today: drink_water's table and chair, the toaster (new builder
hoigenbench/sim/objects/a4_toaster.py, type a4_toaster), two rigid slices and the bread clip (catalog.d/A4.yaml).
Pending: the bread bag (a4_bag envelope, MuJoCo 4.0.1). Body v3, seated.

## 1. Reach (source/reach.yaml, hoigenbench/taskkit/reach.py -> validation/seated_reach.py; the toaster as a keep-out box)

| contact | hand, kind | point (world) | class |
|---|---|---|---|
| clip_pinch_off | R pinch | (0.015, 0.22, 0.745) | A |
| hold_bag_mouth | L pinch | (0.06, 0.20, 0.79) | A |
| slice_end_in_bag | R pinch | (-0.065, 0.22, 0.765) | A |
| slice_into_slot | R pinch | (0.165, 0.27, 1.00) | A |
| lever_press | R press | (0.20, 0.115, 0.90) | A |
| gather_neck_R | R pinch | (0.05, 0.22, 0.75) | A |
| gather_neck_L | L pinch | (0.02, 0.25, 0.75) | B |
| clip_back_on | R pinch | (0.015, 0.22, 0.75) | A |

Layout decisions made from reach (before the items): the toaster turned with its lever toward the person (yaw -90;
the first draft's yaw 90 put the knob at the far end), the bag group 6 cm left of the first draft so the opened mouth
clears the toaster (2.5 cm), the loaf shortened to two slices near the opening.

## 2. Mechanism rig: the toaster lever

MuJoCo 3.14 standalone, the task's toaster with a 27.3 g slice standing on each rack, body v3's solver; the builder's
ToasterHook driven by hand; a probe force on the lever body (rig only).

| case | result |
|---|---|
| own weight (carriage + 2 slices, 1.5 N), 3 s | does not move (0.0 mm), never latches |
| ramped presses (0.5 s) of 5 / 8 / 10 / 12 / 13 N | stop at 25 / 63 / 77 / 78 / 79 mm (in the catch's detent), not latched, back to 0 mm when let go |
| ramped presses of 14 / 15 / 20 N | reach the 90 mm stop, latch (0.33-0.54 s), held at 77.8 mm after release; the slices 78 mm down |
| step presses of 8 / 10 / 12 N | 8 and 10 N stop short (63 / 79 mm) and return; 12 N overshoots into the catch and latches |

So: a press below the catch force does not latch (statically ~13.3 N with two slices; a sudden 12 N jab latches by
momentum), a full press latches, the weight never does. Inside the "8-15 N to latch" estimate.
The first law (3 N + 55 N/m, 3 N detent over 4 mm, damping 3, soft stops) latched at an 8 N step press and let the
carriage pass its stop by 25 mm: the slices' weight had been ignored; retuned to 4 N + 80 N/m, a 4 N detent over 10 mm,
damping 6 N s/m, stiff stops (solreflimit 0.004), with the rig as the check. Audit after reset: OK (taskcheck): the hook
writes only the joint's own spring reference from its own position (the fixtures.py pattern).

## 3. Planned physics and its gaps

The bag: a4_bag envelope 9 x 17 (265 vertices), 0.30 x 0.457 m, 4 g, vertex radius 1 mm, friction 0.2, edge equality
(inextensible, no bending). Not run on 4.0.1 for this task; the chip_bag_clip rig (flex on
4.0.1) is the nearest evidence: a flat envelope rests (0.9 mm), folds stay put, but a rigid clip
squeezed that film out of its jaws. The bread clip here works differently (the neck passes through a slot, nothing
squeezes it), but whether a 0.8 g, 1.2 mm rigid tab stays on a limp film neck is untested.

Gaps (text.md adaptation 1): no twist tie (1D flex plasticity does not exist in 4.0: the clip replaces it); the film
cannot be tied, stretched or creased; the closed initial shape (the film around the slices, its top gathered under the
clip) is not a builder option yet (`closed` in task.yaml is the request; the fakes map the flat envelope onto it,
approximately). The slices are rigid (they do not squash: the grip is capped). No toast cycle.

Cost: 265 vertices ~10-15 ms/step at rest standalone (X's scaling), 3-5x with hands in the film, plus the body (~15-20
ms/step): ~30-90 ms/step, a 60 s episode (30 000 steps) ~15-45 min of CPU per run.

## 4. Items no body can pass yet

All of them (pending_physics: no bag before the flip). Specific doubts: pinching a 1.2 mm, 0.8 g clip off a film neck
(the precision grasp family has no part that thin), drawing a slice out through the film mouth with a coarse mesh, standing
a slice upright in a 36 mm slot (an in-hand reorientation from flat to upright: the text gives the turn on the way, a
regrasp may be needed), the lever press force (14 N) from a seated reach.

## 5. taskcheck

`hgb taskcheck make_toast --starts`: run at authoring.

## Rigs (2026-11-26): the slot + lever half is RIGGED; the bag half is NOT (no closed-bag builder): NOT ready for L1

MuJoCo 4.0.1, a rig kit, the task's own toaster and slice from task.yaml, task physics (dt 2 ms,
noslip 10). A slot rig; its runs are in the table below. Stand-ins (rig only): a pinch
whose two skin pads close on the slice's FACES 13 mm from its end (force cap per pad), carrier x/y/z + a roll hinge;
a 20 x 20 mm skin palm pad pressing the knob (z force cap). The slice starts flat (121 mm edge along world y) on a
rig-only block with 25 mm of its end overhanging (stand-in for "drawn out of the bag by its end"). No weld, no equality
on objects; the ToasterHook only writes its own spring reference (as in the task).

| run | pads, grip (total) | carry / turn | result |
|---|---|---|---|
| s1 | r 6 mm cylinders, line along world y, 5 N | 2.5 s | the slice pivots in the pinch about the pad line, jams 36 deg tilted 1 cm into the slot, falls flat on the housing |
| s2 | cylinders, line along world x, 5 N | 2.5 s | **placed**: centre in the near slot, tilt 0.17 deg, released, still; press 16 N latches; 77.8 mm down with no hand, slice lowered 77.8 mm |
| b1 | 18 x 18 mm box pads, 5 N | 2.5 s | **placed** as s2 (tilt 0.0 deg, still < 1 cm/s); latched, lowered 77.8 mm |
| b6 | box pads, **3 N** | 4.0 s | **placed** (tilt 0.0 deg; rocks in the 36 mm slot, then < 1 cm/s for 0.5 s from 12.3 s, the kit's STILL_V); latched, lowered 77.8 mm |
| s3 / b2 | cylinders / box, 3 N | 2.5 s | s3: slips in the fast turn; b2: placed (still 0.5 s from 11.25 s), latched, lowered 77.8 mm |
| s4 / s5 / b3 / b5 | the far slot (x 0.235) | 2.5-4 s | not placed: the slice leaves the pinch during the longer carry (rig program; not diagnosed). The near slot is the text's |

Lever: a 15 N press latches as well, but only without a slice on the rack (s4, b3, b5: 77.7 mm); with the slice in, 16 N
was used (the authoring rig: 14 N latches with two slices, <= 13 N does not).
So E5 (upright in a slot, released, still) and E6 (latched by a hand press, slice lowered >= 3 cm, no hand 1 s) are
shown with a 3-5 N face pinch and a 15-16 N press. C4 (3 N full credit) is met with box pads (b2, b6); cylinder pads need 5 N.

**The bag: measured blocker.** A rest rig builds task.yaml's pending `bread_bag` (a4_bag
envelope 9 x 17) with the slices and clip, 2 s rest: the film lies FLAT on the table (z 0.741-0.746 m after 2 s, drift
3.0 mm), the `closed` option is not implemented (ignored): the slices sit on the film, not inside it, the clip lies on
the table beside it, and the flat 0.457 m film reaches x 0.247 m, under the toaster's footprint (x 0.115-0.285).
26.8 ms/step for the film alone (a 60 s episode ~13 min of CPU before the body). So E2 (clip off), E3 (open), E4 (slice
drawn out) and E7 (gather + clip back on: success X6, and E4 gates X5) cannot be rigged until a closed-bag builder
exists (film around the slices, the open end gathered through the Kwik Lok slot; ~1.5 cm cells at the
neck suggested). No scene change removes this: every reading of the text needs film around the slices and a film neck in a clip.
