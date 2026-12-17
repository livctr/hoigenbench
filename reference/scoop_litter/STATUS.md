# scoop_litter: status

"Scoop the litter box". Task version 2, seated body, 120 s episode.

**Level L1: feasible, not solved; no body plan.** The scene, task text and rubric are complete and the scene builds in
full: litter bed, three clumps, scoop on its mat, a lipped film waste bag on a bag-holder rack, and a lipped spring bag
clip. Feasibility was shown with stand-in rig hands only, not with the body. No body run exists, so the task counts as
0 in the benchmark score.

## Feasibility evidence (rig hands, not the body)

- The rig hands are force-capped pads and plates with skin contact. They use no weld, equality, adhesion or applied
  force on the bag, the clip or the clumps.
- The chain was rigged in parts, not as one run: opening the flap, taking and returning the scoop, scooping the clumps,
  three single-clump pours into the rack bag, and lifting, gathering and clipping the bag.
- The bag-clip closure was re-run identically. 25 film vertices sit between the jaws at 2.77 N or more, from both
  panels; both hands are off for 1.55 s at 0 N, and all 3 clumps stay below the jaw line. 7 of 9 rig variants meet E7's
  conditions. The neck is held shut, not sealed.
- The rig scripts are not included in this release. They start from saved intermediate states of earlier rigs and use
  rig-only helper modules from the authoring workspace.

## What blocks a solve

- No body plan exists.
- Grasp skills are missing:
  - The scoop handle lies 16 mm above its mat and needs a lift-then-wrap grasp.
  - The dig needs a tool power grip under load.
  - Picking the clip up from the table was checked for reach only.
- Physics: the clamp force comes from the film's 1 mm numerical contact thickness squeezed into the jaw gap. The
  modelled clip spring could give up to about 6 N at the lips.

## Rubric caveats

A mouth (choke) test for E7 has been proposed and accepted in principle: a closure at or above the jaw line, so that a
clip on one wall plus a stray front vertex does not count. It is not implemented, and it should be decided before any
run is accepted as a solution.
