# plastic_wrap: status

"Cover a bowl of leftovers with plastic wrap". Task version 1, seated body, 90 s episode.

**Level L0: authored, physics pending.** The task text and rubric are written. The rubric has been checked only on
synthetic logs, in which the planned film is grafted onto the real rest log. No plan or run exists, so the task counts
as 0 in the benchmark score.

## What builds

The drawer, the wrap box and the bowl. Opening the drawer, taking the box out and putting it back can be simulated
today, but no policy has tried them.

## What is missing

- **Object:** the cling film is a planned object (`scene.pending_objects`), and no film builder exists.
- **Tearing:** the film must part on the box's serrated edge. MuJoCo 4.0.1 has no tearing. The stress-driven fracture
  law used by `trim_leaves` and `pasta_bag` could cover it, but it has not been applied here.
- **Cling:** the film must cling to itself and seal on the bowl's rim. No material-level adhesion model exists: adhesion
  is allowed only as a constant, sourced, declared patch, and cling is a property of the whole sheet. On today's engine
  the film never parts and slides off the rim.
- The film is about 10 um thick, far thinner than any contact margin, so the contact thickness is a stand-in.

Details: `tasks/plastic_wrap/source/feasibility.md`.
