# Interfaces and conventions

This file fixes the interfaces between hoigenbench's modules: the world frame, the scene constants, the object
library, the simulation and policy API, the log, the rubric and score.json, and the body options.

## 0. What hoigenbench is

A benchmark of 100 physics scenarios for human-object-interaction (HOI) motion generation. Each scenario
(`tasks/<id>/`) is a scene (a seated or standing human + furniture + objects), a precise text description, and a
100-point rubric (motion / contact / manipulation items) scored **on simulation logs only**. A controller
(`policy.py` or a reference `plan.py`) drives the human's joints; the benchmark runs it in a fresh simulation, logs
it, scores the log, and can render an HTML report.

## 1. Environment

```bash
uv sync --extra dev
uv run pytest -q tests/test_<module>.py
uv run hgb <cmd>                       # or: uv run python -m hoigenbench.cli <cmd>
```
* Python 3.12, MuJoCo 4.0.1, numpy, scipy, trimesh, pyyaml, imageio (+ffmpeg), pillow, pytest, claude-agent-sdk
  (pinned in `pyproject.toml` / `uv.lock`).
* Rendering: `MUJOCO_GL=egl` for headless machines.
* Bodies: the SOMA-X subjects are vendored in `hoigenbench/assets/people/` (provenance and licences: its README.md and
  `NOTICE`). SMPL-X subjects are generated locally from the user's own model files (`hgb smplx install <zip>`; never
  committed: SMPL-X's licence forbids redistribution; section 3).
* Scratch output goes to `results/` or `runs/` (gitignored).

## 2. Layout

| path | what |
|---|---|
| `hoigenbench/tasks.py`, `tasks/catalog.yaml`, `tasks/<id>/task.yaml` | task registry and specs |
| `hoigenbench/log.py` | log schema |
| `hoigenbench/cli.py` | the `hgb` command |
| `hoigenbench/sim/` | body + actuators, poses, scene composer, env, runner, contacts; `sim/objects/` the object builders |
| `hoigenbench/rubric/`, `tasks/<id>/rubric.py` | rubric engine, shared checks, per-task rubrics |
| `hoigenbench/agents/claude_code.py`, `hoigenbench/agents/workspace/` | the model-under-test harness (Claude Agent SDK) and its workspace docs |
| `hoigenbench/report/` | renderer and HTML report |
| `hoigenbench/skills/`, `reference/_lib/` | the skill library and the reference plans' shared library (docs/PRIMITIVES.md) |

## 3. World conventions

* Units: metres, kilograms, seconds, radians (degrees only in human-facing text). Quaternions **wxyz** (MuJoCo).
* World frame: z up; origin on the floor under the midpoint of the table's near edge; +y away from the subject
  (the subject faces +y); +x is the subject's right. `on_table: [x, y]` in task.yaml = a point on the table top.
* Every object's logged frame has its **up axis = local +z**, origin at the centre of its base (bottle, cup) or of
  its underside (cap), so `tilt(O)` = angle between local +z and world z.
* The subject is a rigid-body MJCF `body.xml`:
  - an SMPL-X body `subject: {set: smplx, version: v1_1, id: neutral | male | female}` (the stock SMPL-X v1.1 model
    at betas 0, straightened into the SOMA T-pose, generated on first use into the gitignored
    `hoigenbench/assets/people/smplx/` and `assets/skin/*smplx*` by `hoigenbench.sim.smplx_body` from the model files
    `hgb smplx install` puts in `hoigenbench/assets/smplx/`). All 100 benchmark tasks use the SMPL-X neutral body.
  - or a vendored SOMA-X body `hoigenbench/assets/people/clinicians/v2/<id>/body.xml` (see `hoigenbench.assets`). `clinicians/v2/c000` is the default when task.yaml names no subject.

  Both kinds have the same frame, link names, joints and actuators. Link names are SOMA's: `Hips` (pelvis),
  `Spine1..Chest`, `Neck1, Neck2, Head`, `{Left,Right}{Shoulder,Arm,ForeArm,Hand}` (Arm = upper arm, Hand = the
  wrist/palm link), fingers `{Side}Hand{Thumb1,Thumb2,Thumb3}` and `{Side}Hand{Index,Middle,Ring,Pinky}{2,3,4}` (the
  last of each is the distal phalanx; `...Index2` / `...Pinky2` frame origins are the MCP knuckles),
  `{Side}{Leg,Shin,Foot,ToeBase}` (Leg = thigh). Root = free joint on `Hips`. Body v1 had 106 hinges named
  `<Link>_{x,y,z}`; body v2 and later (section 10) use anatomical names (`R_elbow_flex`, `R_index_curl`, ...). The
  actuator list in `info` is authoritative.

## 4. Scene constants (`constants.json`, built by the scene composer from the builders' `constants`)

An example (drink_water; numbers abbreviated):

```jsonc
{
  "task": "drink_water",
  "world": {"up": [0,0,1], "subject_facing": [0,1,0], "gravity": -9.81},
  "sim": {...}, "initial_pose": {...},
  "table": {"entity": "table", "z_top": 0.74, "z_underside": 0.71, "polygon": [[x,y], ...], "thickness": 0.03},
  "chair": {"entity": "chair", "z_seat": 0.41, "seat_polygon": [[x,y], ...], "seat_front_y": -0.095},
  "subject": {"set": "smplx", "version": "v1_1", "id": "neutral", "mass_kg": 75.17, "stature_m": 1.729},
  "objects": {                       // one entry per logged object name
    "bottle": {"entity": "bottle", "up_axis": [0,0,1], "radius": 0.034, "height": 0.200,
               "shoulder_z": 0.150,  // contacts above this (bottle frame) are on the neck/cap, not the body
               "mouth_z": 0.1983, "mouth_radius": 0.0109, "neck_radius": 0.0137, "V_interior": 5.47e-4,
               "interior_profile": [[z, r], ...]},   // axisymmetric interior, bottle frame; inside(p) <=> z0<=z<=z1 and rho<=r(z)
    "cap":    {"entity": "cap", "parent": "bottle", "R_cap": 0.0152, "height": 0.016,
               "h_seat": 0.184,      // cap frame origin along the bottle axis, in the bottle frame, when seated
               "h_free": 0.18747,    // ... where the threads disengage
               "phi_eng": 6.807,     // cap rotation (rad) from seated to free (390 deg)
               "pitch": 0.0032,      // m per turn
               "breakaway_torque": 0.12, "running_torque": 0.06},   // N m
    "cup":    {"entity": "cup", "up_axis": [0,0,1], "outer_radius": 0.035, "rim_z": 0.080,
               "inner_height": 0.075, "interior_profile": [[z, r], ...], "V_cup": 2.055e-4}
  },
  "particles": {"entity": "water", "N": 900, "radius": 0.0035, "v_p": 2.8e-7,   // v_p = settled volume per particle (measured in the cup)
                "start_container": "bottle", "total_volume": 2.52e-4},
  "cameras": ["cam_front", "cam_side", "cam_top", "cam_hands"]
}
```
Rubrics read every scene number from here, never from code constants.

## 5. Object library (`hoigenbench/sim/objects/base.py`)

Builders are registered with `@register("<type>")` and return `ObjectParts` (MJCF fragments + entity map + logged
frames + particles + constants + runtime `Hook`s). Every module in `hoigenbench/sim/objects/` is imported by the
scene composer, so the decorators run; a type name that already exists is refused (the first registration wins).

Contact defaults for props: `condim="4"`, friction `1.0 0.01 0.001` unless there is a reason. Particles are
**frictionless** (`condim="1"`, priority 1): with friction a pile never converges under CG and jitters forever. Every
MuJoCo body/geom is named with the object's name as a prefix (`bottle_wall_03`, `cap`, `water_p017`).

### Threads
MuJoCo cannot collide a fine helical thread robustly, so the thread is a **kinematic constraint with real
mechanics**: a light *follower* body is attached to the bottle by a hinge (about the bottle axis) and a slide (along
it), coupled by a joint equality `slide = h_seat + pitch * hinge / 2pi` (hinge range [0, phi_eng], with
frictionloss/damping to give breakaway and running torque). The cap is a free body, welded to the follower while
**engaged** (weld equality toggled via `data.eq_active`). Engaged and the follower reaches phi_eng -> the weld turns
off and the cap is free (unscrewed). Disengaged and the cap is brought back onto the neck (axes within ~10 deg,
centred within ~2 mm, h within h_free -2/+1 mm) and turned ~8 deg CW -> the follower is set to match the cap and the
weld turns on again (re-engagement measured at h_free - 0.075 mm); turning it CW drives it down the helix to h_seat.
While engaged, cap-neck geometric contacts are excluded and the engagement is logged as a (bottle, cap) contact
(`Hook.constraint_contacts`). Logged: `extra/cap_thread_engaged`, `extra/cap_thread_angle` (follower hinge, rad),
`extra/cap_thread_h`. The weld is part of the object's own mechanism (it acts only between the cap and its thread
follower), not a hand-object attachment.

### Water
Granular spheres (`water_pNNN`, free joints), started settled inside the source container. Containers are hollow
(walls = rings of boxes/capsules, never a convex hull of the whole container). `v_p` (settled volume per particle) is
calibrated so that `count * v_p` gives the fill volume.

## 6. Simulation, policy and runner

```python
from hoigenbench.sim.scene import build_scene      # Scene: .model .xml .constants .entities .hooks .summary()
from hoigenbench.sim.env import Env                # env = Env(task); obs = env.reset(); obs = env.step(action)
from hoigenbench.sim.runner import run_policy, load_policy   # run_policy(task, policy, out_dir, video=False) -> Log
```
* The contact log records every pair above 0.001 N (object-table and object-furniture contacts are detected at
  0.01 N by rubrics: a resting 3 g cap weighs 0.03 N); the policy's `obs.contacts` keeps a 0.05 N cut.
* Physics: MuJoCo CPU, elliptic cones, impratio 10, `sim_dt` 2 ms by default (task.yaml `episode.sim_dt`; some
  cloth and fracture tasks use 1 ms or less), control and logging at `control_hz` (60 Hz). Solver CG by default
  (Newton factorises a particle system at >100 ms/step); task.yaml `physics:` may set `solver`, `iterations`,
  `noslip_iterations`. Contacts in a frame are averaged over the physics steps of that control tick (rubric
  thresholds are 0.5 N, so per-step noise matters).
* Actuation: one position actuator per hinge (PD: `kp`, `kv`), per-group gains and `forcerange` torque caps of a
  healthy adult; gravity compensation through the actuators (`actuatorgravcomp`), so it counts against the caps.
  The root (pelvis) is unactuated: the body sits on the chair (or stands) under gravity. MuJoCo also applies the
  links' gravcomp to the free root; `hoigenbench.sim.env.physics_step` cancels it between `mj_step1` and `mj_step2`,
  so every stepping of the scene (including a policy's private planning copy) must use `physics_step`, not `mj_step`.
* Initial state: the task's `initial_pose` (seated: `seated_hands_under_table`, hips/knees ~90 deg, feet flat, trunk
  upright, hands resting on the thighs below the table top; standing: `standing`), settled; the scene's objects at
  rest.
* **Policy API** (what a controller implements; documented for the model under test in
  `hoigenbench/agents/workspace/API.md`):
  ```python
  class Policy:
      def __init__(self, info: dict): ...          # info: see below
      def act(self, obs: dict) -> np.ndarray | dict | None:  # PD targets (rad); None = done (runner settles, ends)
  ```
  `info`: `task_id, text, control_hz, duration_s, actuator_names, actuator_ranges (nu,2), kp, kv, forcerange,
  link_names, object_names, entity_names, constants, scene_xml_path` (a standalone copy of the compiled scene the
  policy may load into its own MjModel for kinematics/planning), `init_targets (nu,)`.
  `obs`: `t, frame, qpos (J,), qvel (J,), root_pos, root_quat, link_pos (L,3), link_quat (L,4),
  obj_pos (O,3), obj_quat (O,4), obj_vel (O,6), contacts` (list of dicts `a, b, force, point, normal` for every
  pair above 0.05 N this tick), `particles (N,3)`, `mj_qpos, mj_qvel` (the full MuJoCo state, so a planning model
  can be synced), `extra` (dict of the hooks' extras). All arrays are copies; the policy never touches the live sim.
  A controller therefore sees kinematics and contact forces only; it cannot write simulator state.
* Submissions: `policy.py` (defines `Policy`) or `motion.npz` (`targets (T, nu)` at control_hz; replayed, then done).
* The runner: fresh `Env`, loop `act` -> `step` until None or `duration_s`, then hold the last targets `settle_s`;
  write `log.npz`, `log_meta.json` (`control_hz, joint_names, joint_ranges, link_names, link_parents,
  object_names, entity_names, particle_entity, policy_end_frame, n_frames, wall_time_s, realtime_factor, subject,
  error`, ...), `constants.json`, and with `video=True` `video_<cam>.mp4` (30 fps, rendered during the run via
  `hoigenbench.report.render.Renderer`). A policy exception ends the episode (logged in meta `error`) and the log is
  still scored.
* `hoigenbench/agents/baselines.py`: `NullPolicy` (hold init_targets) for tests and anti-exploit checks.

## 7. Log (`hoigenbench/log.py`)

See the module docstring: per-frame body/link/object poses, particle positions, sparse per-pair contact records
(force-summed, force-weighted point and normal), `extra/*`. `Log.force(a, b)`, `Log.touching(a, b)` (0.5 N),
`Log.contact_point`, `Log.link_pose`, `Log.obj_pose`. The compact motion files in `motions/` are derived from these
logs (docs/MOTIONS.md).

## 8. Rubric

```python
from hoigenbench.rubric import Rubric, Item, ItemResult, evaluate
# tasks/<id>/rubric.py:
def build_rubric() -> Rubric: ...      # items' pts sum to 100
res = evaluate(rubric, log)            # -> dict (score.json schema); evaluate_run(run_dir) writes run_dir/score.json
```
`Item(id, category in {"motion","contact","manipulation"}, part, requirement, pts, check, multiplier=None|"progress",
gate=None|callable)`; `check(ctx) -> ItemResult(score in [0,1], evidence: dict, note: str)`. `ctx` gives the log, the
constants, the detected events and a signal cache. Shared, task-agnostic pieces (ramp, stationary, contact episodes
with gap merging, swing-twist, unwrap, grasp predicates cyl/tripod, turn strokes, interior tests from
`interior_profile`, fill height from volume, LDLJ) live in `hoigenbench/rubric/`; the task kit
`hoigenbench/taskkit/rubric.py` adds check factories (docs/AUTHORING.md).

**score.json** (the report reads exactly this):
```jsonc
{"task": "drink_water", "title": "...", "total": 37.5, "max": 100,
 "by_category": {"motion": {"points": 9.1, "max": 25}, "contact": {...}, "manipulation": {...}},
 "progress": 0.44,
 "events": [{"id": "E1", "name": "L hand up", "frame": 120, "t": 2.0, "note": null}, ...],   // frame/t null if undetected; note set if its detector errored
 "items": [{"id": "M1", "category": "motion", "part": "Body", "requirement": "...", "pts": 7,
            "score": 0.43, "multiplier": 1.0, "gated": false, "gate": "X3" | null, "points": 3.0,
            "note": "6/14 precedence constraints hold", "evidence": {...}}],
 "log": {"n_frames": 7260, "duration_s": 121.0, "policy_end_frame": 7200, "error": null}}
```

## 9. Model-under-test harness and report

* `hoigenbench/agents/claude_code.py`: `run_agent(task_id, model, out_root, budget_min, max_subagents, show_rubric,
  ...)` runs a model under test with the **Claude Agent SDK** (`claude_agent_sdk`) in a fresh workspace
  `runs/<run_id>/<task>/workspace/`: the task text, scene constants, initial renders, `API.md`, and a
  `tools/simulate.py` that runs `policy.py` and prints a summary (events it can measure itself, contacts, object
  states) and can render frames. The model writes `policy.py`. It may use up to `max_subagents` subagents (enforced
  with an SDK hook on the Agent/Task tool, not only by prompt). It does not see the rubric unless `show_rubric`. The
  transcript, cost, tokens and wall time are recorded. Then the official evaluation: a fresh
  `run_policy(..., video=True)` -> `evaluate_run` -> `build_report`. Options `--grasp-library` and `--skills v1`
  expose the grasp primitives and the skill library to the model (API.md sections 9 and 10).
* `hoigenbench/report/render.py`: `Renderer(model, width, height)` -> `.render(data, camera) -> (H,W,3) uint8`;
  `render_scene_views(scene, out_dir)` -> PNGs of the initial scene from every camera.
* `hoigenbench/report/html.py`: `build_report(run_dir, out=None)` -> one self-contained HTML (images inlined) with
  (1) the original scene (renders), (2) the text description, (3) the rubric with the evaluation of every item
  (points, score, note, evidence, gate/multiplier), events timeline, and the attempt's video/keyframes if present.
  Also `build_benchmark_report(results_root)` -> a summary over all tasks (the benchmark score = mean of task totals).

## 10. The body

The body is meant to behave as much like a healthy adult as the simulator allows. A controller mainly commands
**joint positions**, plus two force-like channels: **stiffness per limb** (co-contraction) and **grip effort per
finger**. Link (body) names stay SOMA's (`RightHand`, `RightHandIndex4`, ...); joint and actuator names are
anatomical.

### 10.1 Anatomical joints (everything proximal to and including the wrist)
Prefix `R_` / `L_`. Positive = flexion / abduction (away from the midline) / pronation / internal rotation /
elevation / protraction / opposition, the **same sign on both sides** (mirror-symmetric). Hinge order per joint is
chosen so gimbal singularities fall outside the human range (not at the seated or reaching poses). DoFs a human
joint does not have are removed (fixed at their rest value).

| link | joints |
|---|---|
| `Spine1, Spine2, Chest, Neck1, Neck2, Head` | `<Link>_flex`, `<Link>_lat` (+ = bend to the subject's right), `<Link>_rot` (+ = turn to the subject's left) |
| `{Side}Shoulder` (clavicle) | `S_clav_elev`, `S_clav_prot` |
| `{Side}Arm` | `S_shoulder_flex`, `S_shoulder_abd`, `S_shoulder_rot` |
| `{Side}ForeArm` | `S_elbow_flex`, `S_forearm_pron` (the carrying-angle DoF is removed) |
| `{Side}Hand` (wrist) | `S_wrist_flex`, `S_wrist_dev` (+ = ulnar deviation); the third DoF is removed |
| `{Side}Leg` | `S_hip_flex`, `S_hip_abd`, `S_hip_rot` |
| `{Side}Shin` | `S_knee_flex` (others removed) |
| `{Side}Foot` | `S_ankle_plantar`, `S_ankle_inv` |
| `{Side}ToeBase` | `S_toe_flex` |

### 10.2 The hand (`hoigenbench/sim/hand.py`)
Everything distal to the wrist joints: the palm's geoms and all child bodies, built per side and per subject (sized
to the subject's hand).
* **Palm arch / fitted hand**: metacarpal bodies `{Side}HandIndex1 .. {Side}HandPinky1` (index and middle CMC
  fixed; ring and little CMC flex for the palm arch), colliders fitted to the subject's skin.
* **Thumb opposition**: `S_thumb_cmc_flex`, `S_thumb_cmc_abd`, `S_thumb_cmc_opp` (axial rotation turning the pad to
  face the fingers), `S_thumb_mcp_flex`, `S_thumb_ip_flex`, with anatomical ranges.
* **Tendon-coupled fingers**: per finger f in {index, middle, ring, little}: `S_f_mcp_flex`, `S_f_mcp_abd` (position
  actuators), and `S_f_pip_flex`, `S_f_dip_flex` driven together by one tendon actuator `S_f_curl` (passive joint
  springs set the free-motion ratio, about DIP = 2/3 PIP; on contact the distal joint keeps curling). Also
  `S_ring_cmc_flex`, `S_little_cmc_flex`.
* **Strength**: flexion caps well above extension caps.
* **Joint limits**: task.yaml `body.limits`: `soft` = MuJoCo's default limit impedance (finger joints yield 2-23 deg
  past their range under flexor load); `stiff` = hand.py `STIFF_LIMIT_*` (time constant 2 dt, impedance
  0.99-0.999; MCP abduction 0.015 s), < 1 deg under a full-effort fist (needs `physics.noslip_iterations` > 0);
  `v3` (section 10.5) keeps the stiff hand limit impedance.
* Link names of phalanges: `{Side}HandThumb1..3`, `{Side}Hand{Index,Middle,Ring,Pinky}2..4`.

```python
@dataclass
class HandParts:
    side: str                          # "Right" | "Left"
    palm_children_xml: str             # goes inside <body name="{Side}Hand"> after its wrist joints: geoms, sites, child bodies
    palm_inertial_xml: str | None      # replaces the Hand body's <inertial> if the mass is redistributed
    assets_xml: str; tendon_xml: str; equality_xml: str; actuator_xml: str; contact_xml: str
    joints: list[dict]                 # {name, link, kind: "actuated"|"coupled", range, kp, kv, cap_flex, cap_ext}
    actuators: list[dict]              # {name, kind: "joint"|"tendon", target (joint or tendon), ctrlrange, kp, kv,
                                       #  cap_flex, cap_ext, group: "S_hand", grip_channel: "S_index"|... |None}
    grip_channels: list[str]           # ["S_thumb", "S_index", "S_middle", "S_ring", "S_little"]
    entity_map: dict[str, str]         # MuJoCo body -> contact entity; metacarpals map to "{Side}Hand"
    pad_anchors: list["PadAnchor"]     # from hoigenbench.sim.pads
    relaxed_pose: dict[str, float]     # a relaxed hand posture (rad / tendon units) for initial poses
def build_hand(side: str, subject: dict) -> HandParts
```

### 10.3 Soft pads (`hoigenbench/sim/pads.py`)
Spring-mounted pad bodies (a child body of the anchor with a slide joint along the palmar normal: stiffness, damping,
small mass), shaped to give a contact patch of several points, with skin friction. On each distal phalanx (5 per
hand) and on the palm's thenar and hypothenar eminences. Target: about 2-3 mm of compression at 3-5 N, no jitter at
dt = 2 ms under CG.

```python
@dataclass
class PadAnchor:
    body: str                 # MuJoCo body the pad attaches to (e.g. "RightHandIndex4", "RightHand")
    entity: str               # the contact entity the pad's contacts count as (the phalanx, or "{Side}Hand" for the palm)
    pos: tuple                # pad centre in the body frame (m), on the skin surface
    normal: tuple             # unit palmar normal in the body frame (pointing out of the skin)
    axis: tuple               # unit long axis of the pad in the body frame (along the phalanx)
    length: float; width: float
    kind: str                 # "tip" | "thenar" | "hypothenar"
def build_pads(anchors: list[PadAnchor], params: dict | None = None) -> "PadParts"
# PadParts: children_xml: dict[body -> xml to insert inside that body], default_xml, contact_xml,
#           entity_map: dict[pad body -> entity], params used
```
Pad bodies are named `<anchor body>_pad` (`_pad_thenar` / `_pad_hypothenar` on the palm); slide joints `<pad>_slide`.
Pads are tissue: their slide joints are not in `joint_names`, the log's `qpos` or its `link_names`, and their contacts
count as the anchor's entity. Under `contact: v3` the fingertip pads are dynamic: 9 spheres `<pad>_s0..s8`, a
progressive pulp on the slide, and `PadParts.custom_xml` (`hgb_pad_*`) in the scene's `<custom>`. `env.physics_step`
(and `hand.HandSim` through a hook) sets their spheres' friction and ring radius from qpos before every mj_step1
(`pads.PadRuntime`). `pads.pad_state(model, data)` gives each pad's current load and mu. The contact log names hand
links only (pad contacts count as their anchor link), so per-pad forces cannot be read from a log.

### 10.4 Actuation and the two force channels
* Position actuators on every actuated joint and tendon (ctrlrange = range), except that the finger flexion targets
  (`S_f_curl`, `S_f_mcp_flex`, thumb flexions) may go a margin **past** closure, so that a finger closed on an object
  squeezes up to its cap.
* **Strength**: direction-dependent caps (`forcerange` lo/hi) everywhere. Per-side strength scale in task.yaml
  (`subject: {..., strength: {right: 1.0, left: 1.0}}`).
* **Stiffness channel**: groups `trunk` (spine, neck, head), `R_arm`, `L_arm` (clavicle to wrist), `R_hand`,
  `L_hand`, `legs`. A value s in [0.2, 1.5] (default 1.0) multiplies the group's kp; kv scales by sqrt(s) (constant
  damping ratio). Caps (strength) and gravity compensation are unchanged.
  - With `limits: v3`, gravity compensation follows s (min(s, 1); `body.GRAVCOMP_BY_STIFFNESS`).
  - With `dynamics: v3` (`sim/joint_dynamics.py`), s maps to a gain scale g(s): kp = kp1 g, kv = kv1 sqrt(g). g is
    linear from REL_LO at s = 0.2 (a relaxed person's joint stiffness / kp1: shoulder 10.8, elbow 8.7, wrist
    0.8-1.5, forearm rotation 0.22, finger 0.04, ankle 15.6 / 8.6, knee 29 N m/rad; trunk, neck, hip 0.2) to 1 at
    s = 1, then kp s as before up to 1.5. Below s 0.4 the arm is relaxed: targets are soft intentions and the limb
    settles onto supports (env.step's `servo.FeedForward`: the setpoint relaxes toward the joint,
    d' = (w (q - target) - d) / LEAK_TAU, w = (0.4 - s) / 0.2; LEAK_TAU 0.3 s and LEAK_S_MAX 0.4 are calibrations).
  - Known gap: kp1 (s = 1) is above people's strong co-contraction stiffness at the shoulder (250 vs ~95 N m/rad),
    elbow (150 vs ~50) and ankle (300 vs ~120).
* **Velocity feed-forward** (`dynamics: v3` only; `sim/servo.py`, applied in `env.step`): the actuator command is
  target + tau(s) v_ref + (M / kp(s)) a_ref, tau(s) = (kv(s) + passive damping) / kp(s). v_ref and a_ref come from
  the policy's last targets: sign(v1) min(|v1|, 2 |v0|) when the last two target velocities agree in sign, else 0.
  Held targets, single jumps (step commands) and alternating jitter get none. Its state is in env snapshots.
  Private copies stepped with `physics_step` and `ctrl = targets` do not get it (`servo.FeedForward` reproduces it).
* **Impedance v4** (body key `impedance: v3 | v4`, default v3; v4 needs `dynamics: v3`; `sim/joint_dynamics.py`
  K_V4 / FINGER_V4, `sim/servo.py` InternalModel / FeedForwardV4). Same policy interface (targets, stiffness, grip).
  - kp(s) through human anchors per joint: s = 0.2 relaxed, 1 normal posture / movement, 1.5 high co-contraction.
    Shoulder 10.8 / 30 / 112, elbow 8.7 / 20 / 59, wrist flexion 0.8 / 3 / 30, index MCP 0.04 / 2 / 6, curl (PIP)
    0.04 / 0.6 / 2, ankle 15.6 / 40 / 119 N m/rad. The trunk, neck, head, hip, knee and toe keep v3's kp.
  - No MuJoCo gravity compensation. Every physics step the actuators' bias term carries a torque feed-forward from
    the body's own model at the commanded reference (gravity minus passive torques, scaled by w_g(s); inertia +
    Coriolis along the reference, bounded to half the actuator's cap each way; damping x reference velocity).
  - Held objects are not in the internal model: at s = 1 a load in the hand sags by its weight / (90-110 N/m) until
    the policy anticipates or corrects it. `info["kp_map"]` / `servo.effective_gains` give the joint stiffness for a
    J^T (m g) / kp(s) target correction.
  - Private copies reproduce the run by calling `servo.feedforward(model, control_hz).command(targets, data)` per
    tick and stepping with `physics_step`.
* **Grip floor** (body key `grip_floor: 0.05 | 0.02 | 0.01`, default 0.05): the floor of the grip channel,
  max(e, floor) x the flexion cap. `info["grip_channels"]["min_effective"]` reports it.
* **Grip channel**: per finger (`R_thumb ... L_little`, 10 values), effort e in [0, 1] (default 1.0) sets the
  flexion-direction cap of that finger's flexion actuators to max(e, floor) x cap_flex. With the curl target past
  closure, "curl fully at e = 0.6" squeezes at 60% of maximum.
* **Policy action**: `act(obs)` returns either an ndarray `(n_act,)` of targets (stiffness and grip at their
  defaults) or a dict `{"targets": (n_act,), "stiffness": (6,), "grip": (10,)}` (stiffness and grip optional).
  `motion.npz`: `targets`, optional `stiffness`, `grip`. `info` adds `stiffness_groups` (names, members, range,
  default) and `grip_channels` (names, actuators, default); `obs` adds `stiffness`, `grip` (current values) and
  `tendon_length` (per tendon actuator).
* **Log** adds `stiffness (T, 6)` and `grip (T, 10)`; meta adds `stiffness_groups`, `grip_channels`. `joint_names`
  / `qpos` cover all skeletal hinges (actuated and tendon-coupled), not pad slides.

### 10.5 Body options and presets

Every body change sits behind a task.yaml `body:` key (read by `hoigenbench.sim.body`: `body_options()`,
`hand_option()`, `resolve_body()`). Every benchmark task uses `body: {preset: v3}` (standing tasks add
`stance: standing`, some also `balance: v2`) on the SMPL-X neutral body.

```yaml
body: {preset: v3}                    # = {hand: v3, pads: on, colliders: capsule, contact: v3, selfcol: v3, limits: v3, dynamics: v3}
body: {preset: v3, limits: stiff}     # explicit keys override the preset
```
* `body.BODY_PRESETS`: `v3` as above; `v2` (hand v2, pads on, hull, contact v2, selfcol v2, limits stiff);
  `v3h4` (v3 + `fingers: v4`, opt-in).
* `resolve_body` expands a preset and puts explicit keys on top. Unknown keys raise.
* A task.yaml override (`build_scene(task, overrides=...)`, `hgb run --body-preset v3 --body selfcol=v2`) whose
  `body:` names a preset **replaces** task.yaml's whole body block (`body.merge_body`). Without a preset, overrides
  merge key by key.
* `info["body"]` and the log meta record the body options.

| key | v2 (default) | v3 | code |
|---|---|---|---|
| `colliders` | `hull`: 46 convex hulls + 24 capsules + pad spheres | `capsule`: every human collider a capsule fitted to the subject's skin (one per phalanx and metacarpal, palm / thenar / hypothenar, a few per trunk link, pelvis and thighs fitted to the seated skin, trunk and arms to an arms-down skin), plus the pads' spheres. A mirror-symmetric subject (SMPL-X) gets exactly mirrored left / right links. A skin is vendored for clinicians/v2/c000; SMPL-X subjects' skins are generated with them (`hoigenbench.sim.smplx_body`) | `sim/colliders.py`, `assets/skin/` |
| `contact` | `v2` | `v3`: skin mu 1.0; rigid hand torsion 4.33 mm = (2/3) mu a (a = 6.5 mm); 7-point pads with sub-patch torsion; body geoms condim 4 with torsion 0.01 m; **priority 1 on every human geom** (the skin's parameters govern skin-object contacts); rigid hand colliders solref 0.004, pads solimp 0.98 0.998 0.002; water particles priority 2; **seated soft tissue**: pelvis and thigh colliders solref 0.05 1, solimp 0.3 0.95 0.05 (`SEAT_TISSUE_V3`) and the seated pose starts 10 mm into the pan (`SEAT_SINK_M`), so the seated load splits buttocks / thighs / feet 43 / 43 / 15 % (Drummond 1982: ~41 / 42 / 18) with ~19 mm of ischial sink (Sonenblum 2020: ~23 mm) | `sim/contact_model.py`, `sim/pads.py` |
| `selfcol` | `v2` | `v3`: human-human contacts only through explicit `<pair>`s with their own impedance (solref 0.004, solimp 0.95 0.99 0.001). Not checked: parent-child pairs, the axial chain (pelvis, spine, chest, neck, head) and the clavicles against it, pads vs their anchor's neighbours, the thenar-thumb pair, deep rest overlaps within a hand. Trunk vs thigh is soft beyond a seated-lean sweep allowance; arm vs trunk is rigid beyond the overlap of an arms-at-rest x clavicle x lean sweep. Every decision is in `Body.selfcol.table` | `sim/selfcollision.py` |
| `limits` | `soft`, `stiff` | `v3`: passive range of motion by sex and age bracket (Soucie 2011; shoulder external rotation per Gill / Fleisig; cervical per Youdas); coupled limits as limited fixed tendons (`S_shoulder_er_abd`, `S_hamstrings`, `S_f_mcp_abd_flex_hi/lo`, `S_thumb_conjunct`, `S_thumb_retro`: 24 in all); passive end-range torques (Silder 2007 double exponentials for the lower limb, a generic 15 % x cap term elsewhere), added to `qfrc_passive` in `env.physics_step` (so private copies must step with `physics_step`); stiff hand limit impedance | `sim/joint_limits.py` |
| `dynamics` | `v2`: armature 0.02 / damping 2 on every body hinge; 20 Hz critically damped finger servos | `v3`: first-order servos with human time constants tau = (kv + passive) / kp (wrist 0.055 s, fingers 0.07, thumb 0.10, else 0.065), passive damping per joint from measurements, armature only where implicitfast needs it (h c_max / M <= 2), forearm-rotation kp 30; the stiffness map, gravcomp floor and velocity feed-forward (section 10.4) | `sim/joint_dynamics.py`, `sim/servo.py` |
| `impedance` | `v3` | `v4` (opt-in, needs dynamics v3): section 10.4 | `sim/joint_dynamics.py`, `sim/servo.py`, `sim/body.py` |
| `grip_floor` | `0.05` | `0.02`, `0.01` | `sim/body.py` |

Further keys (`body.STANCE_OPTION_CHOICES`, `body.V4_OPTION_CHOICES`; the first value is the default):

| key | values | meaning |
|---|---|---|
| `stance` | `seated`, `standing` | standing: feet planted, a balance controller in the body (`sim/stance.py`) |
| `sway` | `off`, `on` | standing only: physiological postural sway |
| `balance` | `v1`, `v2` | standing only: v2 = required-COP stance monitor (hand loads counted), fall = descent speed / trunk on the floor, fore-aft and sideways lean |
| `ankle_ff` | `off`, `on` | standing + balance v2: the ankle setpoint follows the angle the commanded posture needs to keep the COM on the balance reference (a heels-down squat) |
| `shoulder` | `v4`, `v3` | v4 (default): the clavicle hinges pivot at the sternoclavicular joint (Klein Breteler et al. 1999; Holzbaur et al. 2005; Ludewig et al. 2009); v3: at SMPL-X's collar joint |
| `legs` | `v4`, `v3` | standing rest pose; v4 (default) without the knee / shin contact |
| `ankle` | `soucie`, `wb` | dorsiflexion limit: 12.7-13.8 deg passive goniometry, or 39 deg weight-bearing lunge |
| `chest` | `v4`, `overhead` | overhead: the chest's shoulder-top colliders trimmed clear of a raised arm |
| `fingers` | `v3`, `v4` | v4 (opt-in): a finger flexor at its force cap keeps a force-dependent joint stiffness (Milner & Franklin 1998) |

Notes:
* **noslip is required**: `build_scene` raises a ValueError for `contact: v3` without `physics.noslip_iterations` > 0.
  Torsional friction creeps without noslip, and a power grasp is dropped. Tasks use 10.
* **Contact depth** (`sim/contacts.py`): for analytic geom pairs, the logged depth counts beyond a negative pair
  margin (a selfcol-v3 overlap allowance), and for contact v3's seated tissue (pelvis / thigh vs the static scene)
  beyond `contact_model.SEAT_TISSUE_ALLOW_M` (25 mm); `contact_depth_raw` (logged when it differs) keeps the plain
  depth.
* Self-penetration metric, report-only: `rubric.hygiene.self_penetration_geometric`
  (`selfcollision.log_penetration`).
* Integration test: `tests/test_body_v3.py` (preset resolution, every option active in the compiled drink_water scene,
  3 s null-policy settle with <= 1 mm self-penetration beyond allowance and <= 1 deg limit excess).
* Validation scripts: `hoigenbench.validation.cup_of_water --subject smplx` (a cup of water held and moved without
  glue), `hoigenbench.validation.seat_load` (the seated load split), `hoigenbench.validation.anthropometry`,
  `hoigenbench.validation.dynamics`.
* `hgb view` defaults to SMPL-X neutral on preset v3 (c000 if SMPL-X is not installed).
* The model-under-test workspace gets the task's body (the workspace task.yaml carries every non-default key; the
  official run gets the same body), and its API.md section 4.6 describes the options.
