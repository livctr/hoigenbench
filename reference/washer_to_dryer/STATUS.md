# washer_to_dryer: status

"Move wet clothes from the washer to the dryer". Task version 4, standing body, 90 s episode.

**Level L1: feasible, not solved; no body plan.** The scene, task text and rubric are complete and the scene builds in
full: a front-loading washer and dryer, and four wet garments (two towels, two shirts) as MuJoCo 4 cloth flex, starting
as heaps settled offline in the washer drum. Feasibility was shown with stand-in rig hands only, and on an earlier task
version. No body run exists, so the task counts as 0 in the benchmark score.

## Feasibility evidence (rig hands, not the body)

- The rig hands are force-capped pinch pads with skin contact and no glue.
- The chain ran in four stages linked by saved garment states:
  1. Both towels go from the washer drum to the dryer with a hand-over.
  2. Shirt 2 goes to the dryer.
  3. Shirt 1 is picked from the washer's lip, inserted and released, and its tail is tucked in.
  4. A door rig shuts the dryer door.
- Result: all 4 garments ended fully in the dryer, the washer was empty and the door latched. A re-run of all four
  stages was bit-identical.
- Robustness was weak. The tail tuck worked 8 of 14 times. The right hand's towel take worked 5 of 196 times, at the
  ends of the joint ranges. Grip forces were 2-4 times human values.
- **Stale:** this evidence predates task version 4. Version 4 gave the two shirts knit-like stretch and re-settled the
  heaps, and the rig chain was not re-run.
- The rig scripts are not included in this release. They chain saved intermediate garment states and use rig-only
  helper modules from the authoring workspace.

## What blocks a solve

No body plan exists. The task shares the blockers of `load_washer`:

- the standing right-to-left hand-over;
- lifting a garment out of the drum and withdrawing the hand;
- a real pinch on a garment in a crumpled heap.

There it failed for the knit shirt.

## Rubric notes

v2 sets both doors' open angle to 55 deg. The rubric reads each garment's logged vertices.
