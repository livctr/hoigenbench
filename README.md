# hoigenbench

hoigenbench is a benchmark for human-object-interaction (HOI) motion generation in physics simulation. It has 100
everyday-living tasks (ADLs), such as unscrewing a bottle and pouring a cup, plugging in a phone, hanging a towel or
slicing a tomato. Each task has a MuJoCo scene with a full-body human (the SMPL-X neutral body), a precise text
description of the motion and interactions, and a 100-point rubric (motion 25, contact 30, manipulation 45) that is
scored on the simulation log. A controller drives the body's joints. Objects move only through contact and gravity,
never through welds, glue or scripted motion. The repository also has the reference controllers, written by Claude
agents, that solve 79 of the tasks, a shared skill library, a harness that lets a model attempt a task, and the
code for the results site.

## Results

| | |
|---|---|
| Tasks | 100, over 24 ADL categories in 5 topics |
| Solved and verified (L3) | 79; 77 of them score 80 or more out of 100 |
| Mean score of the solved tasks | 90.11 |
| Benchmark score (mean over all 100, unsolved = 0) | 71.19 |
| Unsolved | 21 (12 L1, 9 L0): 9 with an unverified best run, 12 with scene, text and rubric only |

- **Project page**: https://livctr.github.io/blog/agentic-hoi
- **Results site** (every task replayed in 3D next to its rubric): https://livctr.github.io/projects/hoigenbench/
- **Motions dataset** (the raw logs, scores and audits of the 88 official runs): https://huggingface.co/datasets/livctr/hoigenbench
- Compact motions of the official runs are in [`motions/`](motions/) (format: [docs/MOTIONS.md](docs/MOTIONS.md)).

How the controllers were made, and what L0 / L1 / L3 mean: [docs/HOW_IT_WAS_MADE.md](docs/HOW_IT_WAS_MADE.md).

## Install

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). MuJoCo 4.0.1 and the other dependencies are pinned in
`uv.lock`.

```bash
git clone https://github.com/livctr/hoigenbench && cd hoigenbench
uv sync                  # add --extra dev for pytest
uv run hgb list          # the tasks and their status
```

On a headless machine, set `MUJOCO_GL=egl` for rendering.

## SMPL-X body (required for the tasks)

Every task uses the SMPL-X v1.1 neutral body. The SMPL-X licence forbids redistribution, so this repository and the
dataset ship no SMPL-X data: no mesh, vertices or model parameters. Download it yourself and install it once:

1. Register at https://smpl-x.is.tue.mpg.de, accept the licence, and download SMPL-X v1.1 (NPZ),
   `models_smplx_v1_1.zip`.
2. Install it:

   ```bash
   uv run hgb smplx install ~/Downloads/models_smplx_v1_1.zip   # copies SMPLX_{NEUTRAL,MALE,FEMALE}.npz (gitignored)
   uv run hgb smplx build --id neutral --fit                    # optional: any use of the body builds it on demand
   uv run hgb smplx status                                      # what is installed
   ```

hoigenbench builds the simulated body (rigid links, skin-fitted capsule colliders, hand rig) from these files into
gitignored folders. The generated files stay under the SMPL-X licence. Without them, a task's scene build stops with a
FileNotFoundError that says how to install them.

## Regenerate a motion

Each task's reference controller is `reference/<task>/plan.py`. To run it from the official start, score it and audit
it:

```bash
uv run python reference/run_ref.py drink_water reference/drink_water/plan.py runs/drink_water
```

This writes `log.npz`, `log_meta.json`, `constants.json`, `score.json`, `audit.json` (the no-glue audit of the
compiled scene), `summary.json` and, for most plans, `plan_log.json` to `runs/drink_water/` (the default when the
output directory is left out), and prints one summary line. A run takes minutes. `--video` also renders videos, and
`--start h1` runs from a perturbed start (`tasks/<task>/source/perturbation.yaml`). The run also writes the compiled
`scene.xml`, which embeds the SMPL-X body: keep it local.

- **Use a clean environment.** Plans read tuning knobs from environment variables with `os.environ.setdefault`
  (for example `TH`, `AZ`, `FG`, `PULL_*`). A stray variable with one of these names changes the plan.
- **Exact reproduction needs the same platform.** The official runs were made on aarch64 Linux with the locked wheels.
  Many plans are tuned to the exact starting state, so a small numerical difference (another CPU architecture or
  other wheels) can change a contact-rich run.
- **On that platform the shipped plans reproduce the published runs.** All 88 were re-run from a fresh environment
  (2026-12-15):
  - 68 logs are byte-identical to the published ones.
  - 17 standing tasks differ only in frame 0's foot-contact forces, and only on their first run, while the scene's
    settled start is not yet cached (`results/.cache`). Later runs are byte-identical.
  - dust_bookshelf and toys_in_lidded_bin ship a later revision of their plan than the one that made the published
    run. They score 94.03 and 83.50 (published: 91.48 and 82.53).
  - load_washer (L1) is deterministic but leaves the published run at 38 s. It scores 66.44 (published: 66.70).
- **Python's hash seed is pinned.** A few plans iterate over sets, whose order follows the hash seed, so
  `reference/run_ref.py` restarts itself with `PYTHONHASHSEED=4000000000`. Set `HGB_KEEP_HASH_SEED=1` to turn this off.
- **Not every task has a plan.** `tasks/catalog.yaml` gives each task's level. L3 tasks have a verified plan; some
  unsolved tasks have a partial plan.

## Score a run

```bash
uv run hgb eval runs/drink_water        # re-scores the log with the task's rubric -> score.json
uv run hgb report runs/drink_water      # -> report.html: scene, text, every rubric item with its evidence
```

## Load motions

`motions/<task>.npz` holds a compact copy of each official run (30 fps): root and link poses, joint angles, object
poses and joint values, the stiffness and grip channels, and a per-pair contact-force summary.
[docs/MOTIONS.md](docs/MOTIONS.md) describes the format and the frames.

```python
from hoigenbench.motion_io import load_motion

m = load_motion("motions/drink_water.npz")
pos, quat = m.link("RightHand")                        # (T, 3), (T, 4): world frame, metres, wxyz
elbow = m.qpos[:, m.joint_index["R_elbow_flex"]]       # (T,) rad
```

The full logs (every contact, particles, cloth vertices, scores and audits) are in the
[Hugging Face dataset](https://huggingface.co/datasets/livctr/hoigenbench).

## Run your own controller

A controller is a `policy.py` that defines `Policy(info)` with `act(obs) -> targets` (docs/CONTRACT.md section 6), or
a `motion.npz` of joint targets:

```bash
uv run hgb scene drink_water --render out/scene                       # build a scene and render its cameras
uv run hgb run drink_water --policy my_policy.py --out runs/mine --video
uv run hgb eval runs/mine
```

## Run a model on a task (the Claude agent harness)

`hgb agent` gives a model a fresh workspace with the task text, the scene, renders, the policy API and a
`tools/simulate.py`. The model writes `policy.py` through the Claude Agent SDK. The harness then runs that policy
officially, scores it and writes an HTML report.

```bash
uv run hgb agent drink_water --model claude-fable-5-1 --budget-min 90 --subagents 2
uv run hgb agent drink_water --dry-run        # build the workspace only
```

The rubric is hidden unless you pass `--show-rubric`. `--grasp-library` and `--skills v1` expose the grasp primitives
and the skill library. This needs Claude Code credentials for the Agent SDK. On Linux, the model's shell commands run
in Claude Code's bubblewrap sandbox. Outputs go to `runs/<run_id>/<task>/workspace/` and `results/<run_id>/<task>/`.

## Live viewer

```bash
uv run hgb view                                     # the body under its real actuators and physics
uv run hgb view --scenario cylinder_hold            # rom, fist, thumb_across, hand_on_chest, arms_crossed,
                                                    # cylinder_hold, pad_press, seated_settle
uv run hgb view --headless --all --seconds 2        # no window: step every scenario, print the accuracy HUD
```

Keys: space pauses, the left and right arrows change scenario, V switches between the hand and body cameras, and
ctrl + right-drag pushes a body. `hgb view --help` lists them all.

## Other commands

| command | what it does |
|---|---|
| `hgb taskcheck <task>` | checks whether a task folder is complete (docs/AUTHORING.md) |
| `hgb skilltest ...` | skill acceptance harness (docs/PRIMITIVES.md section F) |
| `hgb grasptest ...` | grasp bench: catalog objects x grasp families (docs/PRIMITIVES.md section F) |
| `uv run pytest` | the test suite (needs `--extra dev`; some tests need SMPL-X installed) |
| `uv run python tools/build_bench_site.py --runs <dataset>/runs` | builds the results site into `results/bench_site/` from the dataset's raw logs (scenes are rebuilt from `tasks/`) |

## Repository layout

```
tasks/                 catalog.yaml (the 100 tasks) + one folder per task: task.yaml (scene), text.md, rubric.py, source/
reference/             one reference controller per task (<task>/plan.py), _lib/ (their shared library), run_ref.py
motions/               compact motions of the official runs (docs/MOTIONS.md)
hoigenbench/sim/       MuJoCo scene composer, body + actuators, object builders, env, runner, contact logging
hoigenbench/rubric/    rubric engine and shared checks
hoigenbench/skills/    skill library (executor, reach, grasps, pinches, transport, twist, ...)
hoigenbench/taskkit/   task-authoring kit (rubric primitives, fake logs, scene templates, taskcheck)
hoigenbench/agents/    the Claude agent harness (claude_code.py) and its workspace docs, baselines
hoigenbench/report/    rendering and HTML reports
hoigenbench/viz/       live viewer, replay, results-site page
hoigenbench/assets/    vendored SOMA-X subjects and skins (NOTICE); SMPL-X files you install (gitignored)
tools/                 results-site builder, motion export, plan-time gate, parameter search, run analysis
docs/                  CONTRACT.md (interfaces), PRIMITIVES.md (skills), AUTHORING.md (new tasks), MOTIONS.md,
                       HOW_IT_WAS_MADE.md
```

## Licence

- **Code**: [Apache License 2.0](LICENSE).
- **Data recorded on or fitted to the SMPL-X body**: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  This covers `motions/` (the compact motions), `tasks/*/source/rest_log/`, `hoigenbench/validation/data/`,
  `hoigenbench/skills/solve_store.json` (cached hand poses and grasp-shape solves for the SMPL-X subject) and the whole
  [Hugging Face dataset](https://huggingface.co/datasets/livctr/hoigenbench). The body's proportions come from SMPL-X,
  so any use of this data must also comply with the
  [SMPL-X licence](https://smpl-x.is.tue.mpg.de/modellicense.html). Please cite SMPL-X alongside hoigenbench (below).
- SMPL-X itself is not included and not redistributed. You install your own copy from https://smpl-x.is.tue.mpg.de
  under its own non-commercial licence, and the files hoigenbench generates from it stay local. The repository and
  the dataset contain motion logs and primitive collider sizes recorded on the SMPL-X neutral body, but no SMPL-X
  model files, mesh, vertices or model parameters.
- Third-party notices are in [NOTICE](NOTICE): the vendored SOMA-X bodies, skins and hand rig are Apache-2.0
  (NVIDIA), with Anny identities (NAVER; Apache-2.0 code, CC0 data).

## Citation

```bibtex
@misc{li2026hoigenbench,
  author = {Li, Victor},
  title  = {hoigenbench},
  year   = {2026},
  url    = {https://github.com/livctr/hoigenbench}
}
```

The body is SMPL-X; please also cite it:

```bibtex
@inproceedings{pavlakos2019smplx,
  author    = {Pavlakos, Georgios and Choutas, Vasileios and Ghorbani, Nima and Bolkart, Timo and Osman, Ahmed A. A.
               and Tzionas, Dimitrios and Black, Michael J.},
  title     = {Expressive Body Capture: {3D} Hands, Face, and Body from a Single Image},
  booktitle = {Proceedings IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {10975--10985},
  year      = {2019}
}
```

See also [CITATION.cff](CITATION.cff).
