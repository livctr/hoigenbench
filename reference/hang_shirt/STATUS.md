# hang_shirt: status

"Hang a button-up shirt on a hanger". Task version 1, standing body, 90 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs, in which the planned shirt is grafted onto the real rest log. No plan or run exists, so the task counts
as 0 in the benchmark score.

## What builds

The counter, the closet rod and the J-hook hanger. Taking the hanger off the rod and hanging it back can be simulated
today, but no policy has tried it.

## What is missing

- **Object:** the button-up shirt is a planned object (`scene.pending_objects`). No garment builder exists: the cloth
  builder makes rectangles, and the shirt needs panels sewn at the shoulders and sides, sleeves and a collar band.
- **Physics:** the top button needs a button and a buttonhole slit, and no interlock model for them exists. Without
  bending the collar and shoulders do not keep their shape on the hanger. The rubric reads positions, not shape.

Details: `tasks/hang_shirt/source/feasibility.md`.
