# pasta_bag: status

"Cut open a bag of pasta and pour it into a pot". Task version 3, seated body, 60 s episode.

**Level L1: feasible, not solved; stub body plan only.** The scene, task text and rubric are complete and the scene
builds in full: a film bag holding 227 pasta pieces, scissors and a pot. Feasibility was shown with stand-in rig hands. The
body plan is a stub, and no body run is published, so the task counts as 0 in the benchmark score.

## Feasibility evidence (rig hands, not the body)

A chained rig from the official lying start ran these steps:

1. It stands the bag up by its fin.
2. It cuts the top off with the scissors. The cut uses the shared stress-driven fracture law (`FractureHook`, sourced
   48 MPa film strength): 22 of 22 interfaces and 88 of 88 ligaments fail, with no pre-cut piece.
3. It puts the scissors down closed.
4. It pours 141 of 227 pieces (62 %) into the pot and spills none.

The rig used no weld and no applied force, and at most two hands at a time. Each pinch pad carried 8.3 N or less. Two
re-runs were identical in all 1287 logged frames.

The rig's "hands" are stand-ins: the scissors hand is a servo on the scissors body, not a contact grasp, and the rig
was run only from the official start. The rig script is not included in this release (it depends on rig-only helpers
from the authoring workspace).

## The stub plan

`plan.py` does stage 1 only: the right hand takes the scissors by the loops (thumb in one loop, index in the other),
lifts them, sets them down and goes home. Its last run scored 1.51 (E1 only). That log is not published.

```
python reference/run_ref.py pasta_bag reference/pasta_bag/plan.py runs/pasta_bag
```

## What blocks a solve

- Reach: the bag's fin cannot be reached with the bag lying flat. A start with the bag upright (a scene change) is the
  suggested way forward.
- Grasp: the loop grip on the scissors loses pitch when the jaws open, and a cutting bench made 0 cuts in 7 tries. The
  newer scissor-hold skill (`reference/_lib/scissorhold.py`) has not been tried on this task.
