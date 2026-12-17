# How hoigenbench was made

## Who wrote what

hoigenbench was built between 2026-11-13 and 2026-12-14 by Claude agents working in this repository, with a human
author setting the goals and reviewing the results. Claude Fable and Claude Opus wrote the simulator
extensions, the task scenes, texts and rubrics, a shared skill library (`hoigenbench/skills/`, `reference/_lib/`) and
one controller ("plan") per task (`reference/<task>/plan.py`). Claude Sonnet reviewed the
work: rubrics against synthetic exploit logs, and every claimed solution against the rules below.

Library and plans grew together. Agents moved what worked in one task into the shared library (reaches with
plan-time collision checks, pinch and wrap grasps, force-controlled presses, cloth pinches, tool grips, stage-graph
plans with plan-time gates, parameter search from exact checkpoints), and later plans were built from it.
docs/PRIMITIVES.md indexes the result.

## What a controller can see and do

A plan is an ordinary policy (docs/CONTRACT.md section 6). Each control tick (60 Hz) it gets the body's and the
objects' kinematics and the contact forces between named bodies. It may also load a private copy of the compiled
scene for planning (IK, look-ahead). It returns joint position targets, plus per-limb stiffness and per-finger grip
effort. It cannot write simulator state. Objects move only through contact with the body and through gravity.

The reference plans were developed with the rubric visible: the runner reports which items fall short. They are
existence proofs that each task can be done by this body under these physics. They are not blind attempts. For a
blind attempt, use the model-under-test harness (`hgb agent`), which hides the rubric by default.

## What counts as solved

Every official run is **unassisted**: no welds, mocap, external forces, hidden colliders or scripted object motion
attach or move an object, and object mechanisms (threads, latches, buttons, adhesive seals, fracture) act only
inside their own object. Each official run is **audited**. `hoigenbench.skills.audit.audit_run` classifies every
constraint and actuator of the compiled scene at reset (`audit.json`). The run starts from the task's official
starting state at t = 0, with no snapshots or developer options.

Each task carries a level in `tasks/catalog.yaml`:

- **L0**: the scene, text and rubric are written and the rubric has been checked on synthetic logs (do-nothing,
  scripted success, one exploit per event). Some physics or a key object is not built yet, or nothing has been
  shown feasible in simulation.
- **L1**: as L0, and feasibility has been shown (a stand-in rig, or a partial run with the body), but no verified
  reference solution exists.
- **L3**: solved and verified. An official, unassisted, audited reference run from the official start scores at least
  60 with every success item passed. A reviewer re-ran it and found it reproducible, and checked its motion: joint
  ranges and near-limit postures held over time, body-on-body and impact forces, stalls and stop-go motion. Reviewers
  rejected some runs that passed every rubric item on motion grounds.

## Results

- 100 tasks over 24 ADL categories in 5 topics.
- 79 tasks are solved and verified (L3), and 77 of them score 80 or more out of 100.
- The mean score over the solved tasks is 90.11.
- The benchmark score is 71.19: the mean over all 100 tasks, with each unsolved task counted as 0.
- Of the 21 unsolved tasks, 9 have an unverified best run and 12 have a scene, text and rubric only; 12 are L1 and
  9 are L0. Most of them involve cloth, films, laces or garments.

Each rubric gives 100 points: motion 25, contact 30, manipulation 45. The simulator is MuJoCo 4.0.1 (cloth via flex).
The body is the SMPL-X v1.1 neutral body, generated locally from the user's own SMPL-X download.

## Known limitations

- **Tuned to one start.** Most plans are tuned to the exact official starting state. From perturbed or held-out starts
  (`reference/run_ref.py --start h1`) they often score much lower.
- **Exact reproduction needs the same platform.** All runs were made on aarch64 Linux. Small numerical differences
  (another CPU architecture, other wheels) can change contact-rich runs, so exact reproduction is expected only on
  the same platform with the locked wheels.
- **Human-likeness is imperfect.** The reviews screened out the worst postures and impacts. Many solutions are still
  slower, stiffer or more stop-go than a person, and some hold grip forces above the human range.
- **Body model.** The body is rigid links with capsule colliders, soft fingertip pads and position servos with human
  time constants and strength caps. The residual gaps are listed in docs/CONTRACT.md section 10.
