# Motions

`motions/<task>.npz` is a compact copy of the official reference run of each task that has one: 88 tasks
(79 solved and verified, L3; 9 L1 best runs, unverified), 30 frames per second, 79 MB in all, at most 2.4 MB
per file. `motions/index.json` lists them (task, title, ADL category and topic, level, score, events reached,
duration, frames, file size).

The files are derived from the raw episode logs (`hoigenbench/log.py`) that are published in the
[Hugging Face dataset](https://huggingface.co/datasets/livctr/hoigenbench) (`runs/<task>/log.npz`), by
`tools/export_motions.py`. The body model is **not** included (see [The body model](#the-body-model)).
Licence: CC BY-NC 4.0 (`motions/LICENSE`); the body's proportions come from SMPL-X, so use must also comply with the
SMPL-X licence, and please cite SMPL-X alongside hoigenbench.

## Load

```python
from hoigenbench.motion_io import load_motion

m = load_motion("motions/drink_water.npz")
m.T, m.fps, m.duration_s                         # 3088 frames, 30.0, 102.9 s
pos, quat = m.link("RightHand")                  # (T, 3) m, (T, 4) wxyz, world frame
elbow = m.qpos[:, m.joint_index["R_elbow_flex"]] # (T,) rad
bottle_p, bottle_q = m.obj("bottle")
f = m.contact_force_between(["RightHandThumb3", "RightHandIndex4"], "cap")   # (T,) N
m.meta["score"]["total"], m.meta["events"]       # 90.974, [{"id": "E1", "name": "L hand up", "t": 0.35}, ...]
```

The files are plain NumPy archives without pickled objects, so `np.load(path)` also works (names are string arrays,
`meta` is a JSON string: `json.loads(str(z["meta"]))`). Arrays with two or more axes are stored time-major (Fortran
order) because that deflates about twice as well; `np.load` returns them with the shapes below, and `load_motion`
returns them C-contiguous.

## Contents

T = frames, J = 96 hinges, L = 53 links, O = object frames, Q = object joints, P = contact pairs, E = entities.
All arrays are float32 unless stated.

| array | shape | unit | content |
|---|---|---|---|
| `t` | (T,) float64 | s | simulation time of each kept log frame |
| `src_frame` | (T,) int32 | | index of that frame in the raw `log.npz` (60 Hz) |
| `root_pos`, `root_quat` | (T, 3), (T, 4) | m, wxyz | pelvis free joint (the root of the body) |
| `qpos` | (T, J) | rad | the body's hinge angles, in `joint_names` order |
| `joint_names`, `joint_ranges` | (J,) str, (J, 2) | rad | hinge names and limits |
| `link_pos`, `link_quat` | (T, L, 3), (T, L, 4) | m, wxyz | world pose of every body link frame |
| `link_names`, `link_parents` | (L,) str, (L,) int16 | | link names; parent link index (-1 for `Hips`) |
| `obj_pos`, `obj_quat` | (T, O, 3), (T, O, 4) | m, wxyz | the task's logged object frames |
| `object_names` | (O,) str | | |
| `obj_joint_q`, `obj_joint_names` | (T, Q), (Q,) str | rad or m | articulated object joints (doors, drawers, knobs, lids, ...) |
| `grip`, `grip_channels` | (T, 10), (10,) str | | grip effort per finger channel (CONTRACT.md section 10.4) |
| `stiffness`, `stiffness_groups` | (T, 6), (6,) str | | stiffness per limb group (CONTRACT.md section 10.4) |
| `contact_pairs` | (P, 2) int16 | | entity index pairs (into `entity_names`) with at least one body link |
| `contact_force` | (T, P) | N | summed normal force of each pair at each frame |
| `entity_names` | (E,) str | | the 53 links, then the scene's furniture, objects, particle aggregates (e.g. `water`) and `floor` |
| `extra/<key>` | (T, ...) | varies | small object-state channels of the log (<= 16 values per frame) |
| `verts/<key>`, `verts_idx/<key>` | (T, K, 3), (K,) int32 | m | <= 64 vertices of a cloth, cable or film, and their indices in the log's vertex array |
| `meta` | JSON string | | see [Metadata](#metadata) |

## Frames and time

The logs run at the 60 Hz control rate. The motion keeps, for every k / 30 s, the log frame nearest in time (every
second frame). Log frames sit on the physics-step grid (2 ms for most tasks, so frames are 16 or 18 ms apart), so `t`
is within 0.67 ms of `k / 30`; `t` holds the exact simulation time and `src_frame` the log frame. `t[0] = 0` is the
settled start state. The last 1-1.5 s (after `meta["policy_end_t"]`) is the hold after the controller finished; it is
part of the scored log.

**Link and object poses lag the joint state by one physics step.** `root_pos`, `root_quat`, `qpos` and
`obj_joint_q` are the state at `t`. `link_pos`, `link_quat`, `obj_pos` and `obj_quat` are MuJoCo's `xpos` / `xquat`
after `mj_step`, which are computed in `mj_step1` from the state before the step's integration, i.e. at
`t - sim_dt` (`meta["source"]["sim_dt"]`, 2 ms for most tasks). The difference is the distance travelled in one
physics step (`root_pos` and the `Hips` link differ by at most 0.6 mm over all files). Forward kinematics of `qpos` at
`t` therefore matches `link_pos` closely, and better after moving `qpos` back by `sim_dt` (see
[Validation](#validation)).

## Conventions

* Units: metres, radians, seconds, Newtons. World frame (docs/CONTRACT.md section 3): z up, origin on the floor under
  the midpoint of the table's near edge, the subject faces +y, +x is the subject's right.
* Quaternions are **w, x, y, z** (MuJoCo order), unit norm up to the rounding below (renormalise before use if it
  matters). `q` and `-q` are the same rotation; the sign is MuJoCo's, not made continuous.
* Joint angles are anatomical (docs/CONTRACT.md section 10.1): positive = flexion, abduction, pronation, internal
  rotation, elevation, protraction or opposition, the same sign on both sides; `<Link>_lat` + = bend to the subject's
  right, `<Link>_rot` + = turn to the subject's left; `S_wrist_dev` + = ulnar deviation.
* Joint order (`joint_names`, the same in every file): `Spine1`, `Spine2`, `Chest`, `Neck1`, `Neck2`, `Head` each
  `_flex, _lat, _rot` (18); then the right arm and hand (32): `R_clav_elev, R_clav_prot, R_shoulder_flex,
  R_shoulder_abd, R_shoulder_rot, R_elbow_flex, R_forearm_pron, R_wrist_flex, R_wrist_dev, R_thumb_cmc_flex,
  R_thumb_cmc_abd, R_thumb_cmc_opp, R_thumb_mcp_flex, R_thumb_ip_flex`, `R_index_` and `R_middle_` each
  `mcp_abd, mcp_flex, pip_flex, dip_flex`, `R_ring_` and `R_little_` each `cmc_flex, mcp_abd, mcp_flex, pip_flex,
  dip_flex`; the same 32 for the left (`L_`); then the legs (14): `R_hip_flex, R_hip_abd, R_hip_rot, R_knee_flex,
  R_ankle_plantar, R_ankle_inv, R_toe_flex` and the same for `L_`.
* Links (`link_names`, SOMA names, the same in every file): `Hips` (pelvis, root), `Spine1, Spine2, Chest, Neck1,
  Neck2, Head`, per side `{Right,Left}Shoulder` (clavicle), `Arm` (upper arm), `ForeArm`, `Hand` (wrist / palm),
  `HandThumb1-3`, `HandIndex2-4`, `HandMiddle2-4`, `HandRing2-4`, `HandPinky2-4` (the last of each finger is the
  distal phalanx; `Index2` ... `Pinky2` origins are the MCP knuckles), and `{Right,Left}Leg` (thigh), `Shin`, `Foot`,
  `ToeBase`. `link_parents` gives the tree. A link frame's origin is the joint centre at the link's proximal end.
* Objects: `object_names` are the task's logged object frames (CONTRACT.md section 3: each frame's up axis is local
  +z, its origin at the centre of the base). A frame can be a fixed child of the body of the same name (a door's
  frame is its handle, a crisper drawer's its lip); cloth objects add corner frames `<cloth>_c00, _c10, _c01, _c11`.
  `obj_joint_names[i]` is `<name>` of the log channel `extra/<name>_q` (a hinge angle in rad or a slide in m; the
  sign convention is the object builder's, listed in the run's `constants.json`).

## Contacts

`contact_force[:, p]` is the summed normal force between the two entities of `contact_pairs[p]` at each kept frame, as
logged (the average over that frame's physics steps). Only pairs with at least one body link whose force exceeds
0.5 N (the rubrics' contact threshold) at some kept frame are stored; this includes the body on the chair, floor and
table and the body touching itself. Contact points, normals and depths, object-object and object-furniture pairs, and
contacts on the dropped frames (shorter than 1/30 s) are only in the raw logs. Fingertip pads are reported as the
finger link that carries them.

## Precision

Values are float32 rounded to fixed power-of-two grids, so their low mantissa bits are zero and the files deflate
well (`meta["quantization"]`; the largest error is half a step):

| channels | step | largest error |
|---|---|---|
| positions (root, links, objects), cloth vertices | 2^-14 m = 61 um | 31 um |
| quaternion components (root, links, objects) | 2^-13 = 1.2e-4 | 6.1e-5 (about 0.007 deg) |
| hinge angles, object joint values | 2^-14 = 6.1e-5 rad (m) | 3.1e-5 rad (0.0017 deg) |
| contact forces | 2^-6 N = 15.6 mN | 7.8 mN |
| grip, stiffness | 2^-12 | 1.2e-4 |
| `extra/*` | 16-bit mantissa | 7.6e-6 relative |

Lossless float32 at 30 fps would take about 240 MB; these grids are far below what the simulation resolves (contact
margins are millimetres).

## Metadata

`meta` (a dict in `load_motion(...).meta`): `format` ("hoigenbench-motion"), `version` (1), `task`, `title`, `adl`,
`adl_task`, `category`, `topic`, `level`; `score` (`total`, `max`, `by_category`, `progress`, from the run's
`score.json`); `events` (every rubric event with its time, `null` if not reached) and `events_reached`; `fps`,
`n_frames`, `duration_s`, `policy_end_t`; `units`, `quantization`, `frame_convention`; `body` (the subject's set, id,
mass and stature, the body options; `model_included: false`); `extra_channels`, `vertex_sets`, `not_exported` (log
channels left out); `source` (the raw log's path in the dataset, its SHA-1, control rate, `sim_dt`, frame count,
`policy_end_frame`, simulator); `fields` (the table above in short).

## Replay in MuJoCo

`tools/replay_motion.py` rebuilds the task's scene from `tasks/<task>/` (which needs the SMPL-X body, below) and plays
the motion kinematically: each frame writes the root and hinge angles, the free objects' poses and the articulated
object joints into `qpos` and runs `mj_kinematics` (no physics).

```bash
python tools/replay_motion.py motions/milk_to_fridge.npz --check          # forward-kinematics check
MUJOCO_GL=egl python tools/replay_motion.py motions/milk_to_fridge.npz --video milk.mp4 [--frames 0:600]
python tools/replay_motion.py motions/milk_to_fridge.npz --view           # interactive viewer
```

By hand:

```python
import mujoco
from hoigenbench.sim.scene import build_scene
from hoigenbench.tasks import load_task

sc = build_scene(load_task(m.task))
d = mujoco.MjData(sc.model)
d.qpos[:] = sc.pose_qpos
k = 900
d.qpos[sc.joint_qadr] = m.qpos[k]                       # joint_names are sc.joint_names, same order
d.qpos[sc.root_qadr:sc.root_qadr + 7] = [*m.root_pos[k], *m.root_quat[k]]
mujoco.mj_kinematics(sc.model, d)                       # d.xpos[sc.link_body] ~ m.link_pos[k]
```

Objects: `sc.object_names` / `sc.object_body` are the logged frames. A free object's free joint takes the logged pose
when the frame is the free body itself; `replay_motion.KinematicReplay` also handles frames on fixed children and
finds each `extra/<name>_q` joint (the single hinge or slide between object `<name>`'s frame and the world, else by
name). Cloth, cables and particles stay at their start state in a kinematic replay. To re-simulate a run exactly, use
the reference plan (`reference/run_ref.py`), not the motion.

## Validation

* Export (`tools/export_motions.py --check`, all 88 files): every array reloaded from disk matches the raw log at
  `src_frame` within half a grid step: positions 3.05e-5 m, quaternions 6.1e-5, angles 3.05e-5, contact forces
  7.8e-3 N, `extra/*` 7.7e-6 relative; `t` and `src_frame` exact; `t` within 0.67 ms of k / 30.
* Forward kinematics (`tools/replay_motion.py --check`, every frame, SMPL-X neutral rebuilt locally): link position
  error of FK(`qpos`) against `link_pos`

  | task | as stored: median / p99 / max | `qpos` moved back by `sim_dt`: median / p99 / max | link rotation p99 / max |
  |---|---|---|---|
  | drink_water (seated) | 0.070 / 1.04 / 5.3 mm | 0.061 / 0.45 / 3.4 mm | 0.14 / 2.6 deg |
  | milk_to_fridge (standing, door and drawers) | 0.079 / 1.50 / 2.9 mm | 0.058 / 0.26 / 1.4 mm | 0.12 / 1.1 deg |
  | cabinet_knob (drawer, door, screw) | 0.061 / 0.99 / 2.9 mm | 0.056 / 0.17 / 1.2 mm | 0.06 / 1.7 deg |

  The medians are the rounding of `qpos` and `link_pos`; the tails are the one-step lag, which a linear
  interpolation over 1/30 s removes only partly at fast finger closures and impacts (on the 60 Hz raw drink_water log
  the corrected median is 0.0014 mm and 5 of 6175 frames exceed 1 mm). Object frames placed by the replay (free
  objects and parts on matched joints) agree within 2.3 mm (p99 <= 0.46 mm).
* All 88 files (every 10th frame, same check): with `qpos` moved back by `sim_dt` the median link position error is
  0.06 mm, the per-task p99 at most 1.1 mm and the largest 3.6 mm; link rotation p99 at most 0.24 deg. The replay
  places 275 of the 329 logged object frames (the others are cloth corners and parts on joints the log does not carry)
  within 4.4 mm (p99 <= 1.2 mm) and matches 84 of the 86 object joints (not matched: `egg_split` in crack_egg,
  `toaster_lever` in make_toast).

## What the raw logs add

The [Hugging Face dataset](https://huggingface.co/datasets/livctr/hoigenbench) has, per task, `runs/<task>/`:
`log.npz` (every 60 Hz frame at full float32 precision; all contact records with force, force-weighted point and
normal, and penetration depth, for every entity pair including object-object, object-furniture and object-floor;
particle centres for water, rice and other granular or liquid tasks; every cloth, cable and film vertex; every
`extra/*` channel), `log_meta.json` (names, rates, actuators and gains, body options), `constants.json` (the scene
constants the rubric reads), `score.json` (every rubric item with its evidence), `summary.json`, `audit.json` (the
no-assistance audit), for most runs `plan_log.json` (the reference plan's own trace) and, for 32 runs,
`replay_full.npz` (every MuJoCo body's world pose at about 15 fps). The scene XML is not published (it embeds the body
model; `build_scene` rebuilds it from `tasks/<task>/`).

## The body model

The subject is SMPL-X v1.1 neutral, generated locally from each user's own SMPL-X download (`hgb smplx install
<zip>`, then `hgb smplx build --id neutral`; docs/CONTRACT.md section 3). The SMPL-X licence does not allow
redistribution, so no SMPL-X mesh, vertices, shape or pose parameters, skinning weights or regressors are in the
motions or the logs: they hold the simulator's hinge angles and the link frames' world poses (plus the subject's mass
and stature in `meta`). Rendering a mesh, replaying in the scene or re-simulating needs the locally built body.

## Regenerate

```bash
python tools/export_motions.py --runs <dataset>/runs --out motions --fps 30 --check
```

`--tasks a,b` exports a subset (index.json is rebuilt from every file in `--out`), `--verts 0` drops the vertex
subsets, `--quant angle=16,...` changes a grid (step 2^-bits). Exports are deterministic: the same logs give
byte-identical files.

## Limitations

* 30 fps: events and contacts shorter than 1/30 s can fall between frames; use the raw logs for them.
* Link and object poses lag `qpos` by one physics step (above).
* No particles; cloth, cables and films only as vertex subsets without faces (the full vertex arrays are in the logs).
* The 9 L1 runs are best attempts, not verified solutions (`level` in `index.json` and in each file's `meta`); some of them miss events
  (`events_reached`) or success items.
* The motions replay kinematically on any platform. Re-simulating a reference plan reproduces a run exactly only on
  the platform it was made on (aarch64 Linux, MuJoCo 4.0.1, Python 3.12). Three runs are not reproduced by the
  shipped plans (see "Exact reproduction" in the README).
