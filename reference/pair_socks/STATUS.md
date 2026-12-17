# pair_socks: status

"Pair and fold socks". Task version 1, seated body, 60 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs, in which the planned socks are grafted onto the real rest log. No plan or run exists, so the task counts
as 0 in the benchmark score.

## What builds

The table, the chair and the basket.

## What is missing

- **Objects:** the four socks are planned objects (`scene.pending_objects`). No knit-tube builder exists: the cloth
  builder makes rectangles, and a sock needs two layers joined at the edges, with the toe closed and the cuff open.
- **Stretch:** turning one sock's cuff back over the pair needs about 8-15 % circumferential stretch. The inextensible
  edge constraints of the only cloth that runs under the body's solver cannot give it. Elastic stretch needs MuJoCo's
  deformable mode, which diverges on a squeezed fold.
- Cloth-cloth contact is off by default.

Details: `tasks/pair_socks/source/feasibility.md`.
