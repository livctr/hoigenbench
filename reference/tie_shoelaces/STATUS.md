# tie_shoelaces: status

"Tie a sneaker's shoelaces". Task version 1, seated body, 45 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs, in which the planned laces are grafted onto the real rest log. No plan or run exists, so the task counts
as 0 in the benchmark score.

## What builds

The shoe and the furniture. Lifting the shoe can be simulated today, but no policy has tried it.

## What is missing

- **Objects:** the eyelets and the lace are planned objects (`scene.pending_objects`).
- **Knots:** stand-alone knot probes (rig forces on the lace ends, no body) compared three lace models:
  - A 1D flex lace stretches about 50 % or flies apart under 3-8 N, so it is not usable.
  - A capsule chain on ball joints (4.2 mm segments) stays inextensible, and its strands never pass through each
    other.
  - The chain holds a half knot while both ends pull 8 N. When one end eases to 1 N the knot slips and unwinds, as a
    real first half knot also loosens; the slip magnitude is not validated.

  The lace therefore has to be built as a joint chain, not as the planned 1D flex.
- **Still open:**
  - Threading the eyelet rings round the chain.
  - Finger pinches on sub-gram (about 0.02 g) segments.
  - The bow: two loops, a wrap and a pull-through.
  - The shoe lift with the bow intact.
  - The run cost next to the body.

Details: `tasks/tie_shoelaces/source/feasibility.md`.
