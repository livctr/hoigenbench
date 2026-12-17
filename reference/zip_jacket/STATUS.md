# zip_jacket: status

"Zip up a jacket". Task version 1, seated body, 40 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs (success 95 or more, 12 exploit cases). No plan or run exists, so the task counts as 0 in the benchmark
score.

## What builds

The table and the chair only.

## What is missing

- **Objects:** the jacket panels and the zipper are planned objects (`scene.pending_objects`), and no jacket builder
  exists.
- **Zipper:** a tooth-pair join law has been rigged on its own, without a body or cloth panels. Still missing are
  inserting the pin through the slider by contact, sewn cloth panels, and the slider's hinged pull tab.
- **Modelling choice:** the teeth are modelled at a 1 cm pitch (41 pairs); real #5 teeth are about 2.5 mm apart. The
  rubric counts modelled pairs.

Details: `tasks/zip_jacket/source/feasibility.md`.
