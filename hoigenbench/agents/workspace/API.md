# Policy API and simulation reference

Your deliverable is `policy.py` in this directory. It defines a class `Policy` that drives a simulated person (a
SOMA-X body, about 62 kg and 1.66 m, seated at a table) in a MuJoCo physics scene. 60 times per second it returns
**joint position targets** and, optionally, two force-like channels: **stiffness** per limb and **grip effort** per
finger. This file covers the interface, the world frame, the body and hand, contacts and objects, kinematics and
planning, and the tools. The exact per-actuator numbers of this scene (ranges, gains, torque caps, initial targets,
and what each actuator does at the seated pose) are in `scene/body.md`; the scene geometry is in
`scene/constants.json`.

This scene's body: hand **{{hand}}**, soft pads **{{pads}}**, joint limits **{{limits}}**, colliders **{{colliders}}**, contact **{{contact}}**, self-collision **{{selfcol}}** (section 4.6).
<!-- if grasps=on -->

This workspace also includes **grasp primitives** (`hoigenbench.grasping`): the GRASP taxonomy and hand shapes that
adapt to an object's size and to where on it the hand should hold (section 9).
<!-- endif -->

## 1. The episode

* Physics: MuJoCo (CPU), physics step `sim_dt` = 2 ms, gravity −9.81 m/s² along −z.
* Control: `act()` is called at `control_hz` = 60 Hz (8 or 9 physics steps per call). The action you return is held
  until the next call. Logging also runs at 60 Hz.
* Length: up to `duration_s` seconds (`info["duration_s"]`, 120 s here). Return `None` from `act()` when you are done:
  the runner then holds your last action (targets and channels) for `settle_s` = 1 s and ends the episode. If you
  never return `None`, the episode ends at `duration_s`, followed by the same 1 s settle.
* Initial state: the person sits on the chair (hips and knees about 90°, feet flat, trunk upright), hands resting on
  the thighs under the table, the objects at rest. The state has already settled under gravity when your first
  `act()` is called. `info["init_targets"]` holds that pose: returning it every tick keeps the person still.
* Determinism: the official run starts from exactly this state and MuJoCo on CPU is deterministic, so a policy that
  depends only on `obs` behaves the same in `tools/simulate.py` and in the official run. Do not use wall-clock time,
  unseeded randomness or files outside this directory.
* Errors: if `act()` raises or returns an invalid action, the policy phase ends at that tick (the error is recorded)
  and the log up to there is scored. Keep `act()` fast (a few ms is ideal); the official run has a total wall-clock
  cap.

## 2. The interface

```python
import numpy as np

class Policy:
    def __init__(self, info: dict):
        ...
    def act(self, obs: dict):
        ...   # an action (below), or None when done
```

### The action

Return either an array of targets, or a dict with the targets and the two channels:

| form | meaning |
|---|---|
| `np.ndarray (nu,)` | targets only; both channels at their default 1.0 for this tick |
| `{"targets": (nu,), "stiffness": (6,), "grip": (10,)}` | `stiffness` and `grip` are each optional (missing = 1.0) |

| key | shape, order | range (values outside are clipped) | meaning |
|---|---|---|---|
| `targets` | (nu,), `info["actuator_names"]` | `info["actuator_ranges"]` | PD position targets: a joint angle (rad) for a joint actuator, a tendon length for a tendon actuator (`*_curl`, if the hand has them; section 4.3) |
| `stiffness` | (6,), `info["stiffness_groups"]["names"]` = `trunk, R_arm, L_arm, R_hand, L_hand, legs` | 0.2 .. 1.5 | multiplies the group's kp (section 4.5) |
| `grip` | (10,), `info["grip_channels"]["names"]` = `R_thumb, R_index, R_middle, R_ring, R_little, L_thumb, ..., L_little` | 0 .. 1 | caps each finger's flexion torque (section 4.5) |

The channels are **not remembered** between ticks: send them in every action you want them to apply to. An action of
the wrong shape, with NaN, or with an unknown dict key is invalid.

### `info` (given once)

| key | type | meaning |
|---|---|---|
| `task_id`, `text` | str | the task id and the task text (as in TASK.md) |
| `control_hz`, `duration_s`, `settle_s`, `sim_dt` | float | 60 Hz; the maximum episode length; the final hold; the physics step |
| `actuator_names` | list[str] (nu) | the order of `targets`; a joint actuator is named after its joint |
| `actuators` | list[dict] (nu) | per actuator: `name`, `kind` (`"joint"` or `"tendon"`), `target` (the joint or tendon it drives), `range`, `kp`, `kv`, `cap_flex`, `cap_ext`, `group` (stiffness group), `grip_channel` (or None) |
| `actuator_kinds`, `tendon_actuators` | list[str] | `"joint"`/`"tendon"` per actuator; the names of the tendon actuators |
| `actuator_ranges` | (nu, 2) | target limits (targets outside are clipped); finger flexion targets reach past closure (section 4.5) |
| `kp`, `kv`, `forcerange` | (nu,), (nu,), (nu, 2) | PD gains at stiffness 1.0 (N·m/rad, N·m·s/rad) and the torque caps (N·m) at full strength, before the angle/speed scaling |
| `kp_map` | dict | how the stiffness channel scales the gains: `s` = [0.2, 1, 1.5], `rel_lo`, `rel_hi` (nu,): kp(s) = kp × g(s), kv(s) = kv × √g(s), g piecewise linear through (0.2, rel_lo), (1, 1), (1.5, rel_hi) of the actuator's group's s. `hoigenbench.sim.servo.effective_gains(info, stiffness)` returns (kp(s), kv(s)) (section 4.5) |
| `joint_names`, `joint_ranges` | list[str] (J), (J, 2) | every skeletal hinge (actuated and tendon-coupled), the order of `obs["qpos"]` |
| `link_names`, `link_parents` | list[str] (L), list[int] | body links, the order of `obs["link_pos"]` / `obs["link_quat"]`; parent index (−1 = root) |
| `object_names` | list[str] (O) | logged objects, e.g. `["bottle", "cap", "cup"]`, the order of `obs["obj_*"]` |
| `entity_names` | list[str] | everything that can appear in a contact: links, objects, `table`, `chair`, `floor`, `water` |
| `particle_entity`, `n_particles` | str, int | the particle group's entity name and particle count |
| `stiffness_groups` | dict | `names`, `members` (actuator names per group), `range`, `default` |
| `grip_channels` | dict | `names`, `actuators` (the flexion actuators of each finger), `range`, `min_effective` (0.05), `default` |
| `body` | dict | `hand`, `pads`, `strength` (per-side cap scale), `limits`, `colliders`, `contact`, `selfcol`, `dynamics` (section 4.6) |
| `constants` | dict | the scene constants (= `scene/constants.json`): table, chair, object geometry, particles, cameras |
| `scene_xml_path` | str | a standalone copy of the compiled scene for your own kinematics and planning (section 6) |
| `init_targets` | (nu,) | the initial pose as targets |
| `start` | dict or None | `None` from the initial state (always in the official run); with `simulate.py --from` the snapshot's `{"t", "frame", "snapshot"}` (section 8.1) |
| `dev_args` | dict | the values given with `simulate.py --set key=value` / `--sweep`; `{}` in the official run |

### `obs` (every tick; arrays are copies, you cannot touch the live simulation)

| key | shape | meaning |
|---|---|---|
| `t`, `frame` | float, int | time (s) and tick index |
| `qpos`, `qvel` | (J,) | hinge angles (rad) and velocities, in `info["joint_names"]` order (map to actuators by name) |
| `tendon_length` | (n_tendon,) | current length of each tendon actuator's tendon, in `info["tendon_actuators"]` order |
| `targets`, `stiffness`, `grip` | (nu,), (6,), (10,) | the action applied during the last tick (after clipping) |
| `root_pos`, `root_quat` | (3,), (4,) | pelvis (`Hips`) position and orientation (free joint, unactuated) |
| `link_pos`, `link_quat` | (L, 3), (L, 4) | world pose of every link frame |
| `obj_pos`, `obj_quat` | (O, 3), (O, 4) | world pose of every object frame |
| `obj_vel` | (O, 6) | object velocities (linear xyz, angular xyz), world frame |
| `contacts` | list[dict] | every touching pair this tick with total normal force > 0.05 N: `{"a", "b", "force", "point", "normal"}` (entity names; force in N averaged over the tick's physics steps; `normal` points from `a` to `b`) |
| `particles` | (N, 3) | centres of the granular "water" particles |
| `mj_qpos`, `mj_qvel` | (nq,), (nv,) | the full MuJoCo state, to sync your own model (section 6) |
| `extra` | dict | ground truth from object mechanisms, e.g. the bottle thread (section 5) |

`scene/body.md` lists the exact keys, shapes and dtypes recorded from a real `reset()`. Quaternions are **w, x, y, z**
(MuJoCo). Units: metres, kilograms, seconds, radians.

## 3. The world frame

* z up. The origin is on the floor, under the midpoint of the table's near edge (the edge facing the person).
* **+y points away from the person** (the person faces +y), **+x is the person's right**, so −x is their left.
* The table top is at `constants["table"]["z_top"]` (about 0.74 m), its outline `constants["table"]["polygon"]`. The
  chair seat height is `constants["chair"]["z_seat"]`.
<!-- if task=drink_water -->
* Every object's frame has its **up axis = local +z**. Bottle and cup frames sit at the centre of their base; the cap
  frame at the centre of its underside. Tilt of an object = angle between its local +z and world +z.
<!-- endif -->
<!-- if task!=drink_water -->
* Every object's frame has its **up axis = local +z** (section 5 says where each object's frame sits). Tilt of an
  object = angle between its local +z and world +z.
<!-- endif -->

## 4. The body

### 4.1 Links

Links (SOMA names, the entries of `link_names` and the names in contacts): `Hips` (pelvis, the free root), `Spine1`,
`Spine2`, `Chest`, `Neck1`, `Neck2`, `Head`; per side (`Left`/`Right`): `Shoulder` (clavicle), `Arm` (upper arm),
`ForeArm`, `Hand` (the wrist/palm link), the fingers `HandThumb1..3` and `HandIndex2..4`, `HandMiddle2..4`,
`HandRing2..4`, `HandPinky2..4` (the last of each is the distal phalanx, the fingertip; `...Index2` and `...Pinky2`
frame origins are the knuckles), and `Leg` (thigh), `Shin`, `Foot`, `ToeBase`.
<!-- if hand=v2,v3 -->

The hand also has metacarpal bodies `{Side}HandIndex1 .. {Side}HandPinky1` inside the palm (`HandThumb1` is the
thumb's metacarpal); they are not in `link_names`, and their contacts count as `{Side}Hand` (the palm). Fingertip
sites `{Side}HandThumbEnd`, `{Side}HandIndexEnd`, ..., `{Side}HandPinkyEnd` mark the tips (in your private model:
`d.site_xpos[m.site("RightHandIndexEnd").id]`).
<!-- endif -->

### 4.2 Joints

Joints are **anatomical** hinges, named `R_<joint>` / `L_<joint>` per side (written `S_<joint>` below) and
`<Link>_flex|lat|rot` on the trunk, neck and head. Positive is the **same anatomical direction on both sides**:
flexion, abduction (away from the midline), internal rotation, pronation, elevation, protraction, ulnar deviation,
plantarflexion, inversion. So `R_shoulder_flex = L_shoulder_flex = 90°` points both arms forward. Zero is the
anatomical neutral: standing straight, arms hanging at the sides, elbows straight, palms facing the thighs (forearm
pronation 0 = palm facing the midline). The hinge order makes every joint singularity-free within its range, except
the shoulder at abduction ±90° (the arm straight out sideways), so abduction is capped at 85°: to raise an arm high,
use flexion.

Note: the model's MuJoCo default pose `qpos0` (what `mj_resetData` gives a private copy) is the T-pose, with
`S_shoulder_abd` = 90° and the palms down, not the seated pose. Sync private copies from `obs["mj_qpos"]` or the
scene's keyframe `"init"`.

Body joints (right side and midline; the left side has the same names with `L_` and the same ranges and caps; caps
at strength 1.0, see `info["body"]["strength"]`):

<!-- table:body_joints -->

**Torque caps** are direction-dependent (columns `cap + / −`: the + direction, e.g. flexion, then the − direction) and
change with the joint angle and speed, every physics step:
cap = base × f_angle(q) × f_speed(q̇). `cap vs angle` gives f_angle at a few angles (the shoulder weakens as the arm
rises: flexion keeps 59% of its cap at 90°). f_speed: a joint moving in the direction it pushes (shortening) loses
force, to about 0.85 at 1 rad/s and 0.65 at 3 rad/s (shoulder 0.81 / 0.70, elbow flexion 0.71 / 0.53, floor 0.1);
a joint forced backwards against its push (lengthening) gains up to 10%. Gravity compensation is applied through the
same capped actuators, so holding a limb up uses part of the budget.
<!-- if hand=v2,v3 -->

### 4.3 The hand ({{hand}})
<!-- endif -->
<!-- if hand=v3 -->

Hand v3 (this body) has the structure described in this section (hand v2's five actuated thumb hinges, tendon curl and palm arch) with anatomical thumb ranges fitted to this subject, the thumb's base hinges at the anatomical carpometacarpal joint, and two coupled thumb limits in your private copy of the scene (fixed tendons `S_thumb_conjunct`: opposition together with flexion; `S_thumb_retro`: how far the thumb can swing back behind the palm plane for a given `cmc_flex`). The rest angles and forces quoted below were measured on hand v2 and are indicative only; the table below and `scene/body.md` give this body's ranges and caps.
<!-- endif -->
<!-- if hand=v2,v3 -->

Each hand is sized to the subject, with metacarpals, an opposable thumb and tendon-driven fingers. At the zero pose the
fingers are straight and the thumb lies straight along its metacarpal, which sits about 22° out to the side and 23°
in front of the palm plane, with the thumb pad facing towards the fingers' side. Right hand (the left hand: prefix
`L_`, the same numbers):

<!-- table:hand -->

* **Thumb opposition.** The thumb has five hinges. The three at its base (CMC) are applied in order: `cmc_flex`
  sweeps the thumb across the palm, `cmc_abd` lifts it off the palm plane, and `cmc_opp` rolls it about its own axis so
  that its pad faces the finger pads. A pinch or a wrap grasp needs all three: abduct (`cmc_abd` ≈ 30–40°) to clear
  the object, oppose (`cmc_opp` well positive) so the pad, not the side of the thumb, meets the object, then flex
  (`cmc_flex`, `mcp_flex`, `ip_flex`) to close. The thumb's MCP flexion also pronates the tip (about 0.4 rad per
  rad), which lets the thumb reach the ring and little finger pads.
* **Tendon curl.** Each finger has `S_f_mcp_flex` and `S_f_mcp_abd` at the knuckle, and its two distal joints
  (`S_f_pip_flex`, `S_f_dip_flex`, in `qpos` but not actuated) are driven together by one tendon actuator `S_f_curl`.
  Its target is the tendon length, curl = pip + c·dip in radians (c is the coefficient in the table above; `scene/body.md`
  lists the coupled joints). Moving freely, the finger curls with DIP ≈ 2/3 PIP (passive springs set the ratio).
  When the middle phalanx is blocked by an object, the tendon keeps pulling and the distal joint keeps closing, so
  the finger wraps around the object. To read a finger's curl, use `obs["tendon_length"]`.
* `S_ring_cmc_flex` and `S_little_cmc_flex` cup the palm (the palm arch), which helps a wrap grasp on a cylinder.
* Strength: flexion caps are 2.5–4× the extension caps. Index 1.0, middle 1.08, ring 0.78, little 0.55 of the
  index's strength. At full effort, a hand wrapped around a 68 mm cylinder squeezes it with about 260 N in total,
  and the thumb presses with 50–77 N in a tripod pinch.
<!-- endif -->
<!-- if hand=v1 -->

### 4.3 The hand (v1)

Fingers: `<Side>Hand<Finger>2_abd` (spread) and `<Side>Hand<Finger>2_flex`, `...3_flex`, `...4_flex` (bending;
positive = flexion, curling towards the palm), thumb `<Side>HandThumb1_abd`, `...Thumb1_flex`, `...Thumb2_flex`,
`...Thumb3_flex`. Each finger hinge has its own position actuator. Right hand (left: `LeftHand...`, the same numbers):

<!-- table:hand -->
<!-- endif -->
<!-- if pads=on -->

**Soft pads.** Each fingertip and the palm's thenar and hypothenar eminences carry a spring-mounted pad, which gives a
contact patch of several points instead of one rigid point, so a pinch resists twisting and rocking. Stiffness:
<!-- text:pads -->. A pad's contacts count as the link it sits on (`RightHandIndex4`, or `RightHand` for the palm
pads). Pads are tissue: their slide joints are in `mj_qpos` but not in `qpos`/`joint_names`, and they are not
actuated.
<!-- endif -->

### 4.4 Actuation

* Every actuator is a PD position servo: torque = kp·(target − q) − kv·q̇, clipped to its caps (section 4.2) and, for
  finger flexion, to the grip channel (section 4.5). For a tendon actuator, q is the tendon length and the force acts
  on both coupled joints (in proportion to their coefficients).
* A PD target is not a trajectory: with finite kp the joint lags and sags under load, and a held object adds load. If
  precise hand placement matters, close the loop with `obs` (compare where the hand is with where you want it) or plan
  with margins. Large target jumps saturate the caps and give fast, jerky motion: move targets smoothly (e.g. a
  minimum-jerk profile over 0.5–1.5 s per reach).
* The pelvis is not actuated: the person stays seated by sitting under gravity. Leaning far, pushing hard on the table
  or bracing against the chair moves the whole body.
* Contacts are real: fingers, palm, forearms and thighs collide with the table, chair, objects and each other. Grasps
  hold by friction (skin 1.2 against props of about 1.0).

### 4.5 The two channels: stiffness and grip

**Stiffness** s (one value per group: `trunk`, `R_arm`, `L_arm`, `R_hand`, `L_hand`, `legs`; 0.2 .. 1.5, default 1.0)
multiplies the group's kp, and kv by √s (constant damping ratio). It models co-contraction. It does not raise the
torque caps or change gravity compensation. Higher s: less sag and deflection under load, faster tracking. Lower s:
a compliant limb that turns position errors into gentle forces. When to use it:

| situation | suggestion |
|---|---|
| twisting the cap, pushing, or holding something steady against a torque | stiffen the working arm (and the hand): `R_arm`/`L_arm` 1.3–1.5, so the reaction turns the cap rather than the wrist or forearm |
| placing an object on the table, first contact with an object | low arm stiffness, about 0.4–0.7, so a small height error sets the object down softly instead of knocking it |
| free reaching, holding a light object | the default 1.0 |

**The gains at any s** are kp(s) = `info["kp"]` × g(s) and kv(s) = `info["kv"]` × √g(s), with g from `info["kp_map"]`
(g(1) = 1; below 1 linear down to `rel_lo` at 0.2, above 1 linear up to `rel_hi` at 1.5). `from hoigenbench.sim.servo
import effective_gains; kp_s, kv_s = effective_gains(info, obs["stiffness"])` computes them.

**Under body v3** (`dynamics: v3`, section 4.6) the low end means *relaxed*. At s = 0.2 each joint has a relaxed
person's stiffness (shoulder ~11, elbow ~9, wrist ~1, finger ~0.04 N·m/rad), rising linearly to the full kp at s = 1;
s ≥ 1 is as above. Gravity compensation follows s (min(s, 1) of a limb's weight is compensated). **Below s 0.4 the
arm is relaxed: targets are soft intentions and the limb settles onto supports.** The servo's setpoint drifts toward
where the joint actually is (time constant 0.3 s), so a relaxed hand resting on the thigh rides along when the thigh
moves, a relaxed forearm puts part of its weight on the table, and an arm "let go" at s = 0.2 sinks onto whatever is
below it; a relaxed arm does not hold a raised posture. 0.4 and above: unchanged (the targets are equilibria; e.g.
placing an object at 0.4–0.7 as in the table above). Use s ≥ 0.4 for anything that has to stay where you command it.

**Position targets get velocity feed-forward under body v3.** A position servo lags a moving target by its time
constant, about 65 ms. To remove that lag, the simulator adds a lead of τ(s)·v + (M/kp)·a to each actuator's command,
where v and a are the velocity and acceleration of your own targets over the last ticks. So a smooth trajectory
(e.g. minimum-jerk, updated every tick) is followed within about 5 % of its amplitude. A target that jumps once (a
step), a held target, or jitter that alternates direction gets no lead, so a step is executed by the servo itself at
human speed: wrist ~1000°/s, fingers ~800°/s, elbow ~500°/s, t90 ≈ 0.13–0.19 s. Plan smooth target trajectories
rather than steps, and do not lead the targets yourself. Your private copy (section 6) does not add this lead unless
you call `hoigenbench.sim.servo.FeedForward` per tick as the real run does.

**If the body block says `impedance: v4`** (`info["body"]["impedance"]`; off unless the task sets it), the joints have
a person's stiffness and the body carries its own limbs with an internal model of their dynamics:
* The stiffness channel keeps its range, with these meanings:
  - s = 0.2: relaxed;
  - s = 1: a person's stiffness in normal posture and movement, e.g. shoulder ~30 N·m/rad, elbow ~20, wrist ~3,
    finger MCP ~2;
  - s = 1.5: strong co-contraction, about 3-10x that (shoulder ~110, wrist ~30).
* The body supplies the torque for its own weight, inertia and passive tissue along your target trajectory. It does
  this every physics step, from your targets' position, velocity and acceleration. A smooth trajectory is followed
  within ~1-6 % of its amplitude (lag 0-6 ms) even at this low stiffness.
* It takes your targets' acceleration only up to what a planned movement has (arm 100 rad/s², trunk 20, legs 100,
  fingers 800), and its inertial torque is at most half of the joint's cap. A jerky target stream (velocity or
  acceleration changing abruptly from tick to tick, e.g. a rate-clipped IK re-solved every tick, or a bang-bang
  acceleration-limited tracker) gets no more than that, so it never produces a maximal-effort burst; but the low
  stiffness then lets the limb deviate several degrees from such a stream (a recorded rate-clipped reach: up to
  10 deg; v3 4.8). Plan from your own commanded trajectory rather than from the measured pose, and keep the targets
  smooth in acceleration too (e.g. minimum-jerk segments), not only bounded in speed or acceleration.
* Your targets are still equilibria at s >= 0.4: the limb stays where you command it.
* A target that jumps (a step) gets no feed-forward. It is pulled only by the low stiffness, so a shoulder step
  overshoots ~15-20 %. Send smooth trajectories.
* What the body does NOT know is what you hold. At s = 1 the arm is a human arm without your anticipation: a held
  load sags by its weight / (90-110 N/m) at the hand until you anticipate or correct it, so 3 cm for a 0.3 kg glass
  and 6 cm for a 0.6 kg bottle; s = 1.5 cuts that to about 0.4x. Anticipating the load is your job, as it is the
  brain's: raise the targets by the load's static torque over the joint stiffness, Δq = J^T (m g) / kp(s) per
  joint (J: the hand's Jacobian from your scene copy, m from the object's mass there, kp(s) from
  `effective_gains`), ramped in over the lift; or close the loop on the observed hand / object pose (a correction
  over ~0.3-0.5 s brings it back); or stiffen the arm while holding.
* Contacts are softer: a target 1 cm past a surface presses ~5x less than under v3.
* Fingers are 3x softer at s = 1 (MCP ~0.5 N per mm of target past contact at the fingertip, curl ~0.5 N/mm; v3:
  1.5 / 3.5). Their target ranges reach further past closure (cap / kp), so a target at the top of its range still
  squeezes at e × cap.
* In a private copy: build the shaping with `ff = hoigenbench.sim.servo.feedforward(model, control_hz)` and set
  `data.ctrl[:] = ff.command(targets, data)` once per tick before `physics_step`. This reproduces the run exactly.
  Without it the copy gets only the static support at ctrl, with no velocity / acceleration torque.

**Grip effort** e (one value per finger: `S_thumb`, `S_index`, `S_middle`, `S_ring`, `S_little`; 0 .. 1, default 1.0)
scales the flexion-direction cap of that finger's flexion actuators (`info["grip_channels"]["actuators"]`, column
`grip channel` above) to max(e, floor) × cap, floor = `info["grip_channels"]["min_effective"]` (0.05 unless the body
block sets `grip_floor: 0.02` or `0.01`). It does not move the finger and does not affect opening (extension caps)
or spreading. Effort sets how hard a closed finger can squeeze, not where it goes.

**How squeeze works.** A finger closing on an object stops at the surface; the PD error (target − actual) then makes
torque = kp × error, up to the flexion cap. The finger flexion targets (the actuators listed in
`info["grip_channels"]["actuators"]`) reach past the anatomical closure by a margin of cap / kp (compare the `joint
range` and `target range` columns in section 4.3). A target at the top of its target range, or at least that margin
past the contact angle, saturates the actuator at e × cap, so the squeeze is set by e alone, not by the exact target.
A recipe:

1. Pre-shape the open hand before the approach (fingers extended, thumb abducted and opposed).
2. Close: ramp the flexion targets to the top of their target range over 0.3–0.5 s, with e already at the level you
   want.
<!-- if task=drink_water -->
3. Hold: keep those targets. The grip force is about e × the maximum: grip effort about 0.3–0.6 for the cup (about
   0.15 kg), higher (0.6–1.0) for the filled bottle (about 0.28 kg) and for the fingers that twist the
   cap (the thread needs 0.12 N·m to break loose, then 0.06 N·m).
<!-- endif -->
<!-- if task!=drink_water -->
3. Hold: keep those targets. The grip force is about e × the maximum: a light object (about 0.1-0.15 kg) needs a grip
   effort of roughly 0.3–0.6, a heavier one or a part you twist more (measured on drink_water's cup and bottle).
<!-- endif -->
4. Release: lower the flexion targets; opening uses the extension caps, so e does not matter.

Fingers that take no part in a grasp: give them low effort and relaxed targets, so they do not push on the object.

### 4.6 Body options

The body is set by the task's `body:` block (`lib/tasks/<task>/task.yaml`, and `info["body"]`); this scene's values
are at the top of this file. Two bodies are available: body v2 (the defaults below, plus hand v2 and pads) and body
v3, `body: {preset: v3}` = `{hand: v3, pads: on, colliders: capsule, contact: v3, selfcol: v3, limits: v3, dynamics: v3}`.
Each key:

* `colliders`: `hull` (convex hulls on the palm, trunk, thighs and feet; capsules on the long bones) or `capsule` (every
  collider a capsule fitted to the subject's skin, the soft pads on top).
* `contact`: `v2` or `v3` (skin friction 1.0, torsional friction from a fingertip contact patch, 7-point pads; the
  skin's contact parameters govern every contact between the body and an object).
* `selfcol`: `v2` (some body parts may pass into each other: e.g. the upper arm into the chest) or `v3` (body parts touch
  and do not pass through each other: an arm against the trunk or the other arm, hand against hand or thigh; the
  trunk's own segments and the abdomen on the thighs give way like soft tissue).
* `limits`: `soft`, `stiff` (the hand's limits hold under a full grip) or `v3` (joint ranges for the subject's sex
  and age, a few coupled limits, e.g. external rotation of the shoulder grows with abduction, finger abduction narrows
  as the finger flexes, the thumb cannot swing behind the palm when flexed; and passive tissue resistance near the end
  of every range, so resting at a limit takes effort). The ranges in `scene/body.md` and `info["actuator_ranges"]` are
  this scene's.
* `dynamics`: `v2` (fingers close in ~40 ms; the wrist and forearm are slow, as if the hand weighed ~3 kg) or `v3`
  (servo time constants from people's fastest movements, with passive joint damping and segment inertia: a 50° wrist
  step peaks ~1000°/s and reaches 90 % in 0.13 s, a 60° finger flexion ~800°/s in 0.19 s). `v3` also brings the
  stiffness channel's relaxed end and the targets' velocity feed-forward (section 4.5).
* `impedance`: `v3` (as `dynamics` gives) or `v4` (with dynamics v3): a person's joint stiffness, and the body carries
  its own limbs by an internal model (section 4.5, "If the body block says impedance: v4").
* `grip_floor`: `0.05` (default), `0.02` or `0.01`: the lowest effective grip effort (section 4.5).

Your private copy of the scene (section 6) contains the colliders, contact parameters, self-collision pairs and
coupled limits; the passive end-range torques are applied by `hoigenbench.sim.env.physics_step`.

<!-- section:objects -->
## 6. Kinematics and planning with your own model

`info["scene_xml_path"]` (also `scene/scene.xml`) is the compiled scene. Load it once into your own `MjModel`, copy
the live state from `obs["mj_qpos"]`, and use MuJoCo's kinematics; this never affects the real simulation. Joint
actuators drive a joint; tendon actuators (`*_curl`) drive a tendon, so map actuators through the model (or
`info["actuators"]`), never assume every actuator is a joint:

```python fk-ik-example
import mujoco
import numpy as np


class Kinematics:
    """Forward kinematics and damped-least-squares IK on a private copy of the scene."""

    def __init__(self, xml_path: str, actuator_names: list[str]):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)
        self.index = {n: i for i, n in enumerate(actuator_names)}
        ids = np.array([self.m.actuator(n).id for n in actuator_names])
        self.is_joint = self.m.actuator_trntype[ids] == mujoco.mjtTrn.mjTRN_JOINT   # False: a tendon actuator
        self.trn = self.m.actuator_trnid[ids, 0]           # the joint id, or the tendon id of a tendon actuator
        j = np.where(self.is_joint, self.trn, 0)
        self.qadr = self.m.jnt_qposadr[j]                  # where each actuated joint lives in qpos
        self.dadr = self.m.jnt_dofadr[j]                   # ... and in qvel / the Jacobian's columns
        limited = self.is_joint & self.m.jnt_limited[j].astype(bool)
        self.lo = np.where(limited, self.m.jnt_range[j, 0], -np.inf)
        self.hi = np.where(limited, self.m.jnt_range[j, 1], np.inf)

    def _fk(self) -> None:
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_tendon(self.m, self.d)

    def sync(self, mj_qpos: np.ndarray) -> None:
        self.d.qpos[:] = mj_qpos
        self._fk()

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xquat[b].copy()        # world position, wxyz

    def targets(self) -> np.ndarray:
        """The private model's pose as a full (nu,) target vector: joint angles for joint actuators, tendon lengths
        for tendon actuators."""
        out = self.d.qpos[self.qadr].copy()
        out[~self.is_joint] = self.d.ten_length[self.trn[~self.is_joint]]
        return out

    def solve_ik(self, body: str, target, joints: list[str], offset=(0.0, 0.0, 0.0), iters: int = 100,
                 tol: float = 1e-3, damping: float = 1e-3) -> float:
        """Move the private model's `joints` (joint actuators) so the point `offset` (in the body's frame) reaches the
        world point `target`. Both may be (k, 3) arrays: k points on the body, which also fixes its orientation.
        Returns the largest remaining point error (m). Call sync() first; read the result with targets()."""
        b = self.m.body(body).id
        idx = np.array([self.index[n] for n in joints])
        assert self.is_joint[idx].all(), "IK moves joint actuators only"
        off, tgt = np.broadcast_arrays(np.atleast_2d(np.asarray(offset, float)), np.atleast_2d(np.asarray(target, float)))
        jacp = np.zeros((3, self.m.nv))
        err = np.inf
        for _ in range(iters):
            pts = self.d.xpos[b] + off @ self.d.xmat[b].reshape(3, 3).T
            e = (tgt - pts).reshape(-1)
            err = float(np.linalg.norm(tgt - pts, axis=1).max())
            if err < tol:
                break
            rows = []
            for p in pts:
                mujoco.mj_jac(self.m, self.d, jacp, None, p, b)
                rows.append(jacp[:, self.dadr[idx]].copy())
            J = np.vstack(rows)
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(e)), e)
            q = self.d.qpos[self.qadr[idx]] + np.clip(dq, -0.2, 0.2)
            self.d.qpos[self.qadr[idx]] = np.clip(q, self.lo[idx], self.hi[idx])
            self._fk()
        return err
```

Typical use inside your policy:

```python fk-ik-usage
kin = Kinematics(info["scene_xml_path"], info["actuator_names"])
kin.sync(obs["mj_qpos"])
right_arm = ["R_clav_elev", "R_clav_prot", "R_shoulder_flex", "R_shoulder_abd", "R_shoulder_rot",
             "R_elbow_flex", "R_forearm_pron", "R_wrist_flex", "R_wrist_dev"]
p_hand, _ = kin.body_pose("RightHand")
err = kin.solve_ik("RightHand", target=p_hand + np.array([0.0, 0.15, 0.15]), joints=right_arm)
q_goal = kin.targets()      # full (nu,) vector: the other actuators keep their synced values
```

Then interpolate smoothly from your current targets to `q_goal` (e.g. a minimum-jerk profile over a second), rather
than jumping. The synced values of the joints you did not move are the *actual* (slightly sagged) pose; to keep your
own targets for them, copy only the IK joints: `q = my_targets.copy(); q[idx] = q_goal[idx]`. For an orientation goal,
give two or three points on the hand (`offset` and `target` as (k, 3) arrays). The joint signs and the effect of each
actuator at the seated pose are tabulated in `scene/body.md`.

**Full physics on a private copy.** To test what an action would do, step your copy with
`hoigenbench.sim.env.physics_step` and set the channels with `set_channels` (both importable in `policy.py`). A bare
`mujoco.mj_step` is wrong here: the body's gravity compensation must be cancelled on the free pelvis between
`mj_step1` and `mj_step2` (otherwise the body floats off the chair), the torque caps must follow the joint angle
and speed, and with joint limits `v3` the passive end-range torques are added there too (section 4.6). `set_channels` writes the stiffness and grip into the copy's model, exactly as the real run does for your
returned action.

```python planning-example
import mujoco
import numpy as np
from hoigenbench.sim.env import physics_step, set_channels


class Rollout:
    """Hold an action for a while on a private copy of the scene and see what happens."""

    def __init__(self, xml_path: str):
        self.m = mujoco.MjModel.from_xml_path(xml_path)
        self.d = mujoco.MjData(self.m)

    def run(self, obs: dict, action, seconds: float) -> mujoco.MjData:
        """Start from obs's state and hold `action` (an array or a dict, as act() returns it) for `seconds`."""
        if not isinstance(action, dict):
            action = {"targets": action}
        m, d = self.m, self.d
        d.qpos[:] = obs["mj_qpos"]
        d.qvel[:] = obs["mj_qvel"]
        d.ctrl[:] = action["targets"]
        set_channels(m, action.get("stiffness"), action.get("grip"))     # None = the defaults (1.0)
        if "cap_thread_engaged" in obs["extra"]:      # the copy has no thread mechanism: mirror its state
            d.eq_active[m.equality("bottle_thread_weld").id] = int(bool(obs["extra"]["cap_thread_engaged"]))
        mujoco.mj_forward(m, d)
        physics_step(m, d, n=int(round(seconds / m.opt.timestep)))
        return d
```

A private copy contains the whole scene, particles included, so it steps no faster than the real simulation (about
0.5× real time at rest, 0.2-0.3× while the hands hold things): 1 s of lookahead costs 2-5 s of wall clock. Use it offline, in a script, to check a phase or tune
<!-- if task=drink_water -->
numbers, not on every tick. It has no thread mechanism (the cap does not engage or disengage) and no contact log;
`tools/simulate.py` is the faithful test.
<!-- endif -->
<!-- if task!=drink_water -->
numbers, not on every tick. It has none of the objects' mechanism hooks (section 5; e.g. a nonlinear spring or a
detector that runs every physics step) and no contact log; `tools/simulate.py` is the faithful test.
<!-- endif -->

## 7. Speed and practical notes

<!-- if task=drink_water -->
* The full simulation runs at about 0.5× real time at rest and 0.2-0.3× while the hands grasp objects or particles
  flow (the scene uses MuJoCo's noslip solver so grasps do not creep), so a full 120 s episode takes 6-10 minutes of
  wall clock. Most of that is the 900 water particles. Three things make iteration much faster (section 8.1):
  `--no-water` (about 6× faster: 12 s of reach, grasp and lift took 10 s of wall clock instead of 66 s), snapshots
  (`--save-at` once, then `--from` to work on a later phase without replaying the earlier ones), and parallel runs
  (`--policy a.py,b.py` or `--sweep`; each run uses one core, and several at once run at about full speed each).
<!-- endif -->
<!-- if task!=drink_water -->
* The full simulation runs at about 0.5× real time at rest and 0.2-0.3× while the hands grasp objects (the scene uses
  MuJoCo's noslip solver so grasps do not creep): an episode of {{duration_s}} s takes roughly {{episode_wall}} of wall clock.
  Two things make iteration much faster (section 8.1): snapshots (`--save-at` once, then `--from` to work on a later
  phase without replaying the earlier ones) and parallel runs (`--policy a.py,b.py` or `--sweep`; each run uses one
  core, and several at once run at about full speed each).
<!-- endif -->
  Structure the policy so that its early phases are stable before you work on later ones.
* Keyframes are cheap: `--keyframes 2,5,9.5` renders only those instants, during the run. `--video` records 30
  frames per second of each camera (by default `cam_hands` and `cam_front`, about 10% more wall time); you cannot
  watch an mp4, so keyframes at the instants you care about are usually the better tool.
* Joint torques are capped and the caps fall with speed: a target far from the current pose saturates the actuator.
  Move targets smoothly.
* Check grasps with `tools/contacts.py`, not the summary's totals: `--from/--to` gives which parts touch an object
  together frame by frame; `--at` gives where each link presses and what else each hand touches. For example, a
  thumb pressed on the index finger shows up under "non-object contacts".

## 8. Tools in this workspace

* `python tools/simulate.py` runs `policy.py` in the real environment (the same code path as the official run) and
  prints a compact summary: the run status and speed; object poses and tilts over time; the cap thread state; particle
  counts per container; the wrists' heights; **each hand's contacts per link** over time (which link touches what,
  with what force); the **stiffness and grip channels** over time; contacts with objects and other contacts; and the
  final state. Options: `--seconds 20` (stop early), `--every 0.5` (table resolution), `--keyframes 2,5,9.5` (PNG
  strips of those instants, `sim_runs/<name>/keyframes_<cam>.jpg`, open them with Read; the summary then also lists the contacts at each of those instants, as `tools/contacts.py --at` does), `--cams cam_hands,cam_front`
  (the default; `all` = every scene camera: `cam_front`, `cam_side`, `cam_top`, `cam_hands`; plus the hand close-ups `hand_left`, `hand_right`), `--video` (mp4 per
  camera at `--fps` 30), `--policy other.py`, `--name try3`, `--json` (machine-readable summary), and for speed
  `--no-water`, `--save-at`, `--from`, `--set`, `--sweep`, `--jobs` (section 8.1). Each run leaves its
  log in `sim_runs/<name>/` (`log.npz`, `log_meta.json`; the schema is in `lib/hoigenbench/log.py`; the log also
  records `stiffness` (T, 6) and `grip` (T, 10)) for your own analysis.
* `python tools/contacts.py sim_runs/<name> ...` reads a finished run's log (no re-simulation, under a second) and
  reports **time-resolved** hand-object contacts. The summary's per-hand table shows the strongest contact in each
  interval, so a finger that touches now and then looks like one that holds: check a grasp here.
  * `--at 6.3,9 [--window 0.1]`: at each instant (averaged over the window), for each object (bottle, cap, cup) and
    each hand, the links pressing on it (> 0.5 N) with their mean force; where they press, given as height above the
    object's base along its axis (`h`), distance from the axis (`r`), and angle around the axis (0° = your right, +x;
    90° = away from you, +y; 180° = left; 270° = toward you); and how many of the window's frames they touched.
    Also listed: the hand parts not touching each object, each object's other contacts (table, cup, thread), and each
    hand's contacts with non-objects (its own fingers, the other hand, the table, your body).
  * `--from 5 --to 9 [--object bottle] [--side left]`: frame by frame, which hand parts (palm, thumb, index, middle,
    ring, little) touch the object **at the same time**. Prints the most common sets with their share of frames
    (e.g. `palm+middle+ring+little 86% | palm+thumb+middle+ring+little 14%`) and each part's share.
  * `--images` (with `--at`): close-ups of both hands at those instants, `sim_runs/<name>/closeups_<times>.jpg`
    (open with Read).
  * From Python: `sys.path.insert(0, "tools"); from contacts import snapshot_text, cocontact_text` (each takes a
    `hoigenbench.log.Log`).
* Two extra cameras follow the hands: `hand_left` and `hand_right`, close-ups (25 cm away) from the thumb side and
  the fingertips. Use them like the scene cameras, e.g. `--cams hand_left,hand_right` in `simulate.py`.
* `python tools/scene_info.py` prints the initial state: the body (hand, pads, channels), link and object positions,
  distances between the hands and the objects, and the `info`/`obs` keys.
* `scene/*.png`: renders of the initial scene from the scene cameras. `scene/body.md`: the measured actuator table.
* `lib/` is a read-only copy of the simulator package used by the tools (`lib/hoigenbench/sim/`); reading it is fine,
  but editing it changes nothing in the official run.
* A `motion.npz` (`targets (T, nu)` at 60 Hz, optional `stiffness (T, 6)`, `grip (T, 10)`, `actuator_names`) is
  accepted instead of `policy.py`: it is replayed, then the episode ends.

`python` on PATH is this workspace's interpreter (numpy, scipy, mujoco, imageio, pillow, trimesh are available; there
is no network, so nothing else can be installed).

<!-- if task=drink_water -->
### 8.1 Faster iteration: no-water mode, snapshots, parallel runs

None of these exist in the official run: it always starts from the initial state, with the water, `info["start"]`
`None` and `info["dev_args"]` `{}`. Check the whole policy with a plain `python tools/simulate.py` before you finish.

* **`--no-water`**: the scene without the 900 particles; their mass (77 g) rides in the bottle as a rigid load at
  the fill's centre of mass, so the full bottle weighs the same. Grasping, lifting and the cap behave nearly the same
  (the bottle's path stayed within a few mm of the full scene over 12 s of reach, grasp and lift). Nothing sloshes or
  pours: test the pour with water. Contacts that only graze (a link pressing a few N at the edge of a grasp) can
  differ between the two modes: a thumb base that touched the bottle in every frame without water touched it in 14%
  of frames with water. Confirm each grasp with water (`tools/contacts.py --from/--to`) before you rely on it.
  `info["constants"]["particles"]` keeps the full scene's values, with `"in_scene": False`; `obs["particles"]` is empty.
<!-- endif -->
<!-- if task!=drink_water -->
### 8.1 Faster iteration: snapshots, parallel runs

None of these exist in the official run: it always starts from the initial state, with `info["start"]` `None` and
`info["dev_args"]` `{}`. Check the whole policy with a plain `python tools/simulate.py` before you finish.

<!-- endif -->
* **Snapshots**: `--save-at 9.5,20` writes `sim_runs/<name>/state_9.50.npz` and `state_20.00.npz` (episode times).
  `--from sim_runs/<name>/state_20.00.npz` starts a run there: `obs["t"]` and `obs["frame"]` continue from the snapshot,
  `--seconds` counts from it, `--keyframes` and `--save-at` stay episode times, and the log starts at that frame. The
  simulation continues bit for bit; only your policy object is new, so it must pick up from `obs` (see the example
  below). A snapshot is refused if the simulator or the scene changed since it was taken. Taken with water, it can be
  resumed in `--no-water` mode (the particles are dropped); taken in `--no-water` mode while the cap is still on, it can
  be resumed with water (the particles are put back in the bottle as in its initial fill and settle in ~0.2 s).
* **`--set key=value`** (repeatable): `info["dev_args"]["key"]` in your policy (values are parsed as JSON when they can
  be: `--set grip=0.7 --set phase=cap --set offset=[0,0.01,0]`). Use it to jump to a phase or to try a parameter
  without editing the file.
* **Parallel runs**: `--policy work/a.py,work/b.py` runs each file, `--sweep grip=0.5,0.7,0.9` runs one variant per
  value (several `--sweep` flags: every combination), each as its own process, `--jobs` at a time (default 6;
  each run uses one core; TASK.md gives the machine's cores). The other flags apply to every variant. Each variant's summary is printed
  under its own header, then a one-line-per-variant comparison; the runs are `sim_runs/<name>_<i>` or
  `sim_runs/<name>_<key>=<value>`. Subagents can run their own simulations at the same time; keep the total number of
  simultaneous runs within the limit in TASK.md.

A policy that resumes cleanly reads its starting point from `obs` instead of assuming the initial pose:

```python
class Policy:
    def __init__(self, info):
        self.info = info
        start = info["start"]                         # None in the official run
        dev = info["dev_args"]                        # {} in the official run
        self.phase = dev.get("phase") or ("reach" if start is None else self.phase_at(start["t"]))
        self.grip_effort = float(dev.get("grip", 0.8))
        self.q = None

    def phase_at(self, t):                            # which phase a snapshot at time t falls in (your own timeline)
        return "reach" if t < 6.0 else "lift" if t < 12.0 else "cap"

    def act(self, obs):
        if self.q is None:                            # first tick: continue from what the body is doing now
            self.q = obs["targets"].copy()            # the targets in force (init_targets at t = 0)
            self.stiffness, self.grip = obs["stiffness"].copy(), obs["grip"].copy()
            self.t0 = obs["t"]                        # time phases from here, not from t = 0
        ...                                           # advance self.phase from obs (contacts, object poses, time)
        return {"targets": self.q, "stiffness": self.stiffness, "grip": self.grip}
```

<!-- if task=drink_water -->
Typical loop: `python tools/simulate.py --no-water --seconds 14 --save-at 9.5 --name lift` once the grasp and lift
work; then iterate on the cap with `python tools/simulate.py --no-water --from sim_runs/lift/state_9.50.npz --seconds 8
--set phase=cap --keyframes 12,15`; compare settings side by side with `--sweep`; finally run the whole episode with
water.
<!-- endif -->
<!-- if task!=drink_water -->
Typical loop: `python tools/simulate.py --seconds 8 --save-at 5 --name grasp` once the grasp works; then iterate on
the next phase with `python tools/simulate.py --from sim_runs/grasp/state_5.00.npz --seconds 6 --set phase=next
--keyframes 7,9`; compare settings side by side with `--sweep`; finally run the whole episode.
<!-- endif -->
<!-- if grasps=on -->

## 9. Grasp primitives (`hoigenbench.grasping`)

`from hoigenbench import grasping as G` (allowed in `policy.py`; the official run uses the same code). It turns "which
grasp, on which part of the object" into numbers: **hand targets** (a dict of actuator name -> target, section 4.3)
and **wrist poses** (position and rotation of the `RightHand` / `LeftHand` link, for your own IK, section 6). It does
not move anything: you still plan the arm, time the motion, set grip and stiffness, and check contacts. Hand v2 only.

**Taxonomy.** `G.TAXONOMY[n]` holds the 33 types of the GRASP taxonomy (Feix et al. 2016): name, `kind` (power:
palm contact, stable under load / intermediate / precision: fingertips, fine control), `opposition` (palm, pad or
side), thumb abducted or adducted, and the digits in contact. `G.list_types()` lists them with `status` and
`evidence` (`G.EVIDENCE[n]`: what was tested):

| status | meaning | types |
|---|---|---|
| validated | placement + shape picked up and held a free object in this simulator | 1 Large Diameter, 3 Medium Wrap, 9 Palmar Pinch, 11 Power Sphere, 14 Tripod, 24 Tip Pinch, 33 Inferior Pincer |
| static | the contacts hold on a fixed object; not tested lifting | 2 Small Diameter |
| shape only | targets exist; not checked, or the check failed | 4, 5, 10, 12, 26, 27, 28 |
| data only | taxonomy entry only: build the shape yourself | the other 18 |

`G.suggest(kind, size, intent)` gives candidates for an object, e.g. `G.suggest("bottle", 0.034, "pour")` ->
Large Diameter, Medium Wrap; `G.suggest("cap", 0.015, "unscrew")` -> Tripod, Palmar Pinch, Tip Pinch.

**Shapes.** `G.shape(gtype, side, radius, close, squeeze=0, **options)`:
* `radius`: the cylinder or sphere radius; for the tripod and the pad grasps (9, 24, 33, 27, 12) the radius of the
  cylinder the pads hold (a cap, a rod, a lid). The shape is computed from it (wraps: each finger's phalanges
  wrapped round a circle of that radius; tripod / pads: an IK solve putting the pads on the side, opposed), not
  tuned per object.
* `close`: 0 = the preshape (hand open, thumb out of the way; use it while the arm travels), 1 = pads just meeting
  the object; in between interpolates. `squeeze` (rad, about 0.2-0.3) drives the flexors past contact so the PD
  presses; the grip channel caps how hard (section 4.5).
* Options: tripod `h` (pad height above the cap's base), `preload=(thumb_m, fingers_m)` (how far inside the cap wall
  each pad aims: about (0.016, 0.011) presses 15-23 N per tip on a cap held fixed; a free 3 g cap pops out above
  about (0.006, 0.006)), `roll` in [-1, 1] (the preloaded pads rolled up to about 25° round the cap axis, + =
  counter-clockwise seen from above the cap, i.e. unscrewing: sweep -1 -> +1 while the wrist turns and the fingers
  add about 20° of cap rotation to each stroke; `G.tripod_roll(R_cap)` gives the two ends), `axis_tilt_deg` /
  `axis_tilt_dir_deg` (where the cap's axis points in the hand frame; choose them so your arm can reach and twist).
  Pad grasps: `h` (pad height above the object's base point). Wraps: `tilt_deg` (knuckle line vs the object's axis, default 15),
  `thumb="natural"` (thumb kept inside its comfortable range; the default "legacy" thumb opposes harder),
  `rim_h` / `index="straight"` / `palm_pull=True` for short open containers (the thumb goes round the outside
  below the rim, the index tip stays out of the opening, the other fingers pull the object onto the palm).
* `G.thumb_comfort(targets, gtype=n)` -> `(ok, violations)`: is the thumb inside the natural envelope for that kind of
  grasp (people rarely hold a thumb at the end of its range, and almost never two joints at once).
  `G.THUMB_ENVELOPES`: "functional" (everyday activities, the default), "power" (palm grasps), "pad" (fingertip
  grasps), "twist" (loaded twisting); `G.envelope_for(n)` picks one. `G.clamp_thumb(targets, envelope)` clips.
* The first call takes about 1 s; compute shapes in `__init__`, not in `act()`.

**Placement.** Describe the object by `axis` (unit vector, e.g. the bottle's up axis rotated by its quaternion),
`center` (a point on the axis at the object's base: the bottle's and cup's frame origins; the cap's frame origin is
the cap's base) and `radius`. A contact region is `(h, az)`: height along the axis from `center` (m) and azimuth
around it (deg; 0 = world +x projected off the axis). `G.azimuth_toward(axis, center, shoulder_pos)` picks the side
facing your shoulder. Then:
* `a = G.approach(gtype, side, axis, center, radius, region=(h, az), standoff=0.05, lift=0.0)`: `a.pre_pos` (wrist
  `standoff` m out from the contact pose), `a.pos` (final wrist target; wraps go 4 mm past contact so the palm
  seats), `a.R` (hand rotation, world frame), `a.direction` (the straight final approach, along the palm normal),
  `a.above` (a waypoint `lift` m above `pre_pos`: come over and down so the forearm stays off the table), `a.at(s)`.
* Wraps put the palm on the surface at the region with the palm normal toward the axis and the knuckle line along
  it (thumb toward +axis). Spheres (10, 11, 26, 28) are taken from above: `center` = the sphere's centre, the
  fingers point toward azimuth `az`. The tripod (14) and the pad grasps (9, 24, 33, 27, 12) come down the object's
  axis with the thumb pad at azimuth `az` (tripod: index and middle about 120° and 240° round; pinches: the index
  opposite). `G.palm_frame(...)` gives the contact pose alone; `G.sphere_frame`, `G.tripod_frame`, `G.pad_frame` are
  the specific versions.
* The hand frame (`RightHand` / `LeftHand` link): palm normal −z, thumb −y, fingers −x (right hand) / +x (left).

**Composing with the arm.** `G.to_action(targets, info, shape)` writes a shape into a (nu,) target vector;
`G.blend(a, b, s)` morphs one shape into another; `G.min_jerk(s)` is a smooth time profile. People shape the hand
*while* the arm travels: the hand opens early in the reach, stays open, and closes only as the palm arrives. Plan the
wrist path (e.g. `a.above` -> `a.pre_pos` -> `a.pos`) and drive the hand from the same progress variable:

```python grasp-wrap-example
import numpy as np
from hoigenbench import grasping as G


def plan_wrap(info, obs, side="L", obj="bottle", h=0.05, standoff=0.06):
    """Approach and hand shapes for a Large Diameter wrap on an object standing on the table."""
    k = info["object_names"].index(obj)
    base = np.asarray(obs["obj_pos"][k])                       # frame origin = centre of the base
    axis = np.array([0.0, 0.0, 1.0])                           # upright
    r = info["constants"]["objects"][obj]["radius"]
    shoulder = obs["link_pos"][info["link_names"].index("LeftArm" if side == "L" else "RightArm")]
    az = G.azimuth_toward(axis, base, shoulder)                # palm on the side the hand comes from
    a = G.approach(1, side, axis, base, r, region=(h, az), standoff=standoff, lift=0.04)
    return a, G.shape(1, side, r, close=0.0), G.shape(1, side, r, close=1.0, squeeze=0.25)


def wrist_and_hand(a, start_hand, pre, grip, s, s_close=0.85):
    """Wrist target (pos, R) and hand shape at reach progress s in [0, 1]: one smooth wrist path above -> standoff
    -> contact; the hand goes from its starting shape to the preshape over the first 40 % and closes only over the
    last 15 %, as the palm arrives. start_hand: the hand targets when the reach began (same keys as pre)."""
    u = G.min_jerk(s)
    if u < 0.7:                                                # transport to the standoff pose
        p = a.above + (a.pre_pos - a.above) * (u / 0.7)
    else:                                                      # straight in along the palm normal
        p = a.pre_pos + (a.pos - a.pre_pos) * ((u - 0.7) / 0.3)
    if s < s_close:
        hand = G.blend(start_hand, pre, G.min_jerk(s / 0.4))
    else:
        hand = G.blend(pre, grip, G.min_jerk((s - s_close) / (1.0 - s_close)))
    return p, a.R, hand
```

Feed `p, R` to your IK each tick (or plan the joint path once) and `G.to_action(q, info, hand)` for the fingers.
On a free object, the closing fingers can press it into the table so that the palm only touches once it is lifted.

```python grasp-tripod-example
import numpy as np
from hoigenbench import grasping as G


def plan_tripod(info, obs, side="R", az=0.0):
    """Approach and shapes for a tripod on the cap (on the bottle or on the table)."""
    k = info["object_names"].index("cap")
    w, x, y, z = obs["obj_quat"][k]                            # cap frame: origin at its base, z = its axis
    axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    base = np.asarray(obs["obj_pos"][k])
    R_cap = info["constants"]["objects"]["cap"]["R_cap"]
    a = G.approach(14, side, axis, base, R_cap, region=(0.011, az), standoff=0.03)
    open_ = G.shape(14, side, R_cap, close=0.0)
    hold = G.shape(14, side, R_cap, close=1.0, preload=(0.016, 0.011))     # twisting a cap held by the bottle
    carry = G.shape(14, side, R_cap, close=1.0, preload=(0.004, 0.004))    # carrying the free cap
    roll_start, roll_end = G.tripod_roll(R_cap, side=side)   # blend start -> end during a CCW (unscrew) wrist turn
    return a, open_, hold, carry, (roll_start, roll_end)
```

Check what the hand actually touches with `tools/contacts.py` (section 8): a shape is a target, and the arm's
tracking error, the object's motion and the other fingers decide the real contacts.
<!-- endif -->
<!-- if skills=v1,v2 -->

## 10. Skill library and skill test harness (`hoigenbench.skills`, `hoigenbench.harness`; exposure v1)

This workspace includes a library of manipulation **skills** (closed-loop controllers for one hand or both, written
for this body and simulator), a **plan executor** that runs them as your `Policy.act`, and a **skill test harness**
that runs a skill sequence on perturbed copies of the scene and measures it. Everything in the library reads only
what a policy gets (`info`, `obs`, the private copy of the scene from section 6), so a policy built on it is an
ordinary policy: the official run executes your `policy.py` and nothing else. Using the library is optional; it is a
set of tools, not a solution, and it does not know your task: you choose the skills, their order, their goals and
parameters, and you check the result. The code is in `lib/hoigenbench/skills/` (comments stripped; this section is
its documentation) and the official run imports exactly that copy.

### 10.1 A plan as a policy

```python skills-policy-example
from hoigenbench.harness.policy import PlanPolicy
from hoigenbench.skills.executor import Plan, Step
from hoigenbench.skills.grasp import Hold, Release, WrapGrasp
from hoigenbench.skills.reach import Home, Reach
from hoigenbench.skills.transport import Lift, Place


class Policy(PlanPolicy):
    def build(self, info, ctx):
        """Called once, on the first act(): return the plan. ctx.scene / ctx.kin / ctx.hands are ready."""
        obj = ctx.scene.obj("bottle")
        h = 0.05                                                   # palm height above the object's base (m)
        wrap = ctx.hands["L"].shape("wrap", radius=obj.radius_at(h), obj=obj, thumb="body")
        spot = obj.pos[:2].copy()                                  # put it back where it stood
        st = lambda name: self.ex.state[name].status               # a step's live status
        return Plan(
            Step("reach", Reach("L", goal=lambda c: wrap.candidates(c.scene.obj("bottle"), h=h), shape=wrap,
                                size=2 * obj.radius_at(h), trunk=True, obj="bottle"), lane="L"),
            Step("grasp", WrapGrasp("L", "bottle", wrap), lane="L", after="reach", overlap_s=0.2),
            Step("hold", Hold("L", "bottle", wrap, mass_kg=obj.mass), lane="L_hand", after="grasp",
                 until=lambda c: st("place") == "done"),
            Step("lift", Lift("L", "bottle", dz=0.05, trunk=True), lane="L", after="grasp"),
            Step("place", Place("L", "bottle", spot_xy=spot, trunk=True), lane="L", after="lift", overlap_s=0.25),
            Step("release", Release("L", "bottle", wrap), lane="L", after="place",
                 when=lambda c: st("hold") in ("done", "failed", "skipped")),
            Step("home", Home("L", trunk=True), lane="L", after="release", overlap_s=0.2),
        )
```

`PlanPolicy` (in `hoigenbench.harness.policy`): on the first `act()` it builds the executor (`self.ex`), updates the
scene model from `obs`, syncs the private kinematic model to `obs["mj_qpos"]`, calls your `build()`, and seeds the
command buffers from `obs["targets"]` / `["stiffness"]` / `["grip"]` (so it also resumes from a snapshot). Every tick
the active skills write their actuators and channels into one action. `act()` returns `None` when every step is done
(or skipped), or after a failure whose `on_fail` is `Abort()`. You can mix your own code in: subclass, override
`act()`, call `super().act(obs)` and edit the returned action, or write your own `Skill` (below).

### 10.2 Plans: steps, lanes, timing, recovery

`Plan(*steps)`; `Step(name, skill, lane, after=None, when=None, until=None, overlap_s=0.0, on_fail=Abort(),
timeout_s=None, guard_trunk=False)` (all in `hoigenbench.skills.executor`, with `Retry(step, max)`, `Skip()`, `Abort()`).

* **Lanes** run concurrently: one per arm (`"L"`, `"R"`), plus `"L_hand"` / `"R_hand"` for a hold that runs while the
  same arm transports (`Hold` claims only the hand), and any other name for a skill that claims nothing. Within a
  lane, steps run in order.
* `after`: the step whose DONE starts this one; `overlap_s`: start that many seconds before the previous step's
  expected end, cross-faded (coarticulation: no stop between phases). `when(ctx) -> bool`: an extra start condition
  (a sync between lanes). `until(ctx) -> bool`: ends the step as done. A step also ends on its skill's DONE or FAILED,
  or after `timeout_s`.
* `on_fail`: `Abort()` (default: the policy returns None and the episode settles), `Skip()`, or `Retry("step", max=n)`
  (re-arms the lane from the named earlier step).
* **Claims**: each skill claims actuator groups (`trunk`, `R_arm`, `L_arm`, `R_hand`, `L_hand`); two active steps may
  not claim the same group (the later one waits 0.5 s, then fails). An unclaimed hand relaxes after 0.25 s (low grip
  effort, relaxed posture); an unclaimed arm whose hand is below the table top rests at stiffness 0.5.
* `guard_trunk=True` on a step: while it is active, steps of the other side's lanes may not move the trunk (a step
  that wanted to lean is run arm-only). Use it on the hand that holds an object for the other hand.
* Predicates for `when` / `until` (`hoigenbench.skills.events`): `grasp_cyl(side, obj)` (palm + thumb + >= 2 long
  fingers, the contact azimuths spread round the object), `grasp_tripod(side, obj)` (thumb, index and middle tips only),
  `touching(link_prefix, obj, min_N)`, `lifted(obj, dz)`, `stationary(obj, v, w)`, `thread_engaged()`,
  `thread_free()`, `cap_seated()`, `fill_at(container, fraction)`, `held_for(pred, s)`, `timeout(s)`, `after(t)`,
  `all_of(...)`, `any_of(...)`, `negate(p)`. Any `lambda ctx: ...` works.
* Facts the skills leave in `ctx.blackboard`: `grasp_T_<obj>` (hand pose in the object frame at the grasp),
  `grasp_shape_<obj>`, `presented_<obj>` (Present holds it on its goal), `stabilised_<obj>` (Stabilise holds it still),
  `stroke_phase` (TwistStrokes), `steps` (every step's status, updated at the end of each tick). `ctx.log` is a list of
  events (`{"t", "step" | "skill", "event", ...}`): print it to see what each skill did.

### 10.3 Layers: scene, hand shapes, kinematics

* `ctx.scene` (`SceneModel`, updated from `obs` every tick): `ctx.scene.obj(name)` -> an `ObjectView` with `pos`, `quat`
  (wxyz), `R`, `axis` (its local +z in the world), `base` / `top` (points on the axis), `height`, `radius`,
  `radius_at(h)`, `mass` (including a fill), `vel`; `ctx.scene.table_z`; `ctx.scene.touching(link_prefix, obj, min_N)`
  -> the links pressing it; `ctx.scene.contact_force(a, b)`; `ctx.scene.fill_fraction(container)`.
* `ctx.hands["L" | "R"]` (`HandModel`): `.shape(kind, radius, **opts)` -> a `HandShape`. Kinds: `"wrap"` (the
  C-approach wrap of a cylinder-like object; opts `obj=<ObjectView>` (its radius profile and height), `h` (palm height),
  `thumb="body"`, `fingers=("middle", "ring", "little")` for a short object), `"tripod"` (thumb, index and middle pads
  on a small cylinder; opts `h` (pad height above its base), `preload=(thumb_m, fingers_m)` (0.004, 0.004 for a free
  light part), `axis_tilt_deg`), `"pinch"` (pad-to-pad; `gtype` 24 tip pinch or 9 palmar pinch, `h`). A `HandShape`
  gives `at(a)` -> {actuator: target} (a = -1 open, 0 preshape, 1 pads at the surface, > 1 squeeze),
  `wrist_for(obj, region=(h, az), standoff=0)` -> the wrist pose (`kin.Pose(p, R)`) for contact at height h, azimuth az
  (deg about the object's axis from world +x; None = the side facing the shoulder), and `candidates(obj, h=None)` ->
  several such poses round the object (a `Reach` given a list keeps the one the arm reaches best).
* `ctx.kin` (`Kin`, a private copy of the scene): `Pose(p, R)` (`hoigenbench.skills.kin`), `ctx.kin.sync(mj_qpos)`,
  `ctx.kin.wrist(side)`, `ctx.kin.solve(side, goal_pose, trunk=..., keep_out=...)` (whole-arm IK with the table, other
  objects and your own body as keep-outs; returns `ok`, `pos_err_m`, `targets`, joint `margins`).

### 10.4 The skills (v1 surface)

Every skill takes the side first (`"L"` / `"R"`); the parameters listed are the stable surface of exposure v1 (the
constructors accept more keyword arguments: they exist in this copy and may change in a later version). `goal`
arguments are functions `ctx -> kin.Pose` (or a list of poses for Reach), evaluated every tick, so a moving object is
followed. Object-frame skills move the OBJECT's frame (its base), not the wrist, using the grasp transform captured
at the grasp.

| skill (module) | what it does | key parameters | needs before / ends when |
|---|---|---|---|
| `Reach(side, goal, shape)` (reach) | one smooth wrist path (over the table edge if the hand starts below it, then a straight final approach of `standoff` m), the hand opening to its maximum aperture on the way and settling to `shape.at(0)`; IK with keep-outs every tick; follows a moving goal | `size` (object width, sets the aperture), `trunk` (allow leaning), `obj` (the target, excluded from keep-outs), `standoff` 0.05, `approach_up`, `forearm_clear`, `thumb_open_deg`, `T`, `via` | done: wrist within `arrive_m` (12 mm) / `arrive_deg` of the goal or the palm blocked by contact; fails: unreachable or timeout (6 s) |
| `Home(side)` (reach) | back to the rest pose in the lap (up and behind the table edge first) | `trunk`, `T` | done at rest |
| `WrapGrasp(side, obj, shape)` (grasp) | continues the reach, seeks in until the palm touches, closes the fingers then the thumb (contact-gated) | `grip`, `grip_thumb`, `close_T`, `seek_max`, `min_long` | after a Reach to a wrap pose; done: palm + thumb + >= 2 long fingers (or thumb + >= 3 long fingers) pressing 0.2 s; fails: object tipped or no grasp |
| `Hold(side, obj, shape, mass_kg)` (grasp, lane `<side>_hand`) | keeps a wrap: grip effort and closure depth regulated to the load (weight + the planned acceleration of Lift / Carry / Place) | `ratio` (grip safety factor), `thumb_alpha`, `pull_in` (palm-seating finger posture, e.g. `{"mcp": -0.2, "curl": 0.35, "cmc": 0.3}`) | after WrapGrasp; never done by itself (use `until`); fails when the object leaves the hand |
| `Lift(side, obj, dz)` (transport) | the object straight up by `dz`, levelled | `T`, `trunk`, `stiff_arm` | with a Hold; done when lifted |
| `Carry(side, obj, goal)` (transport) | the object frame along one smooth path to a pose; orientation interpolated | `T`, `trunk`, `free_yaw` (an axisymmetric object may turn about its axis for arm comfort), `tol_m` | with a Hold; done on arrival |
| `Present(side, obj, goal)` (transport) | Carry, then keep the object on the goal closed-loop (for the other hand to work on it); recovers after a knock | `free_yaw`, `stiff_arm`, `hold_T` | with a Hold; never done unless `hold_T`; sets `presented_<obj>` |
| `Place(side, obj, spot_xy)` (transport) | over the spot, then down until the object rests on its support, upright, at low arm stiffness | `surface_z`, `T`, `trunk`, `upright` | with a Hold; done: support contact and still 0.2 s |
| `Stabilise(side, obj, shape)` (transport) | keeps an object that stands on the table still while the other hand acts on it: a light contact-gated wrap, grip at `hold_N` of total force, horizontal position held | `hold_N` (4 N), `stiff_arm` | after a Reach; never done (use `until`); sets `stabilised_<obj>` |
| `Release(side, obj, shape)` (grasp) | efforts down, hand open, then the hand backs off along the approach | `T`, `back_off`, `up` | after Place (wait for the Hold to end: `when`); done when free |
| `TripodPinch(side, obj, shape)` (pinch) | comes down the object's axis, first touch stops the approach, the pads close; force-driven when `F_tip_N` is set | `F_tip_N` (per-tip force goal), `touch_hold`, `k_force`, `window_s`, `az` | after a Reach to `shape.wrist_for(...)`; done: thumb, index, middle tips only, on the side wall, 0.2 s |
| `PadPinch(side, obj, shape)` (pinch) | the same with thumb-index pad opposition | as TripodPinch | as TripodPinch |
| `PinchCarry(side, obj, goal, T)` (pinch) | moves a pinched light object (object frame) with a per-digit grip loop; `lower_to_contact=True` ends on touching the support (a place) | `shape`, `grip_mode` ("depth" or "regulator"), `F_floor_N`, `grip_kw` (e.g. `{"stiff_hand": 0.5}`) | after a pinch; done on arrival / contact |
| `PinchHold(side, obj, shape)` (pinch, lane `<side>_hand`) | the pinch's grip loop alone while Lift / Carry / Place move the arm | `grip_mode` | after a pinch; never done (use `until`) |
| `PinchRelease(side, obj, shape)` (pinch) | unload the pads, open radially, then withdraw up the object's axis | `back_off`, `T_open` | after a place; done when free |
| `TwistStrokes(side, obj, axis_fn, shape)` (twist) | turns a part about an axis in grip-turn-release strokes (re-gripping between strokes), sized from the measured slip | `direction` (+1 unscrew), `n_strokes`, `total_deg`, `mate` (the part it turns against), `done_fn`, `grip`, `stiff` | `axis_fn(ctx) -> (point, axis)`; often after a TripodPinch on the part; done after the strokes or when `done_fn` holds |
| `CounterTwist(side, obj, ...)` (twist) | the holding hand turns the mate against the other hand's stroke | `deg`, `lid`, `ride=True` (rides on the Present / Carry holding it, own lane) | alongside TwistStrokes |
| `ThreadSeat(side, obj, target_obj, axis_fn, shape)` (twist) | sets a held part on a mating part and turns it until the thread catches | `push_N`, `turn_rate_deg_s`, `drop_in` | holding the part over the target |
| `Pour(side, src, dst, fill)` (pour) | tilts a held container over another until `fill` (fraction of the destination's volume) is reached, then back | `mouth_offset`, `tilt_max_deg`, `rate_deg_s` | with a Hold on the source; `dst` steady |

**Status of each skill.** These are measured rates, not promises. Unless a row says otherwise,
they come from plans written only from this section, on the drink_water scene (realistic table friction, MuJoCo
4.0.1), on 10 held-out starts with the object moved up to +-2 cm. The bracket is the 95 % Wilson interval.

| skill / combination | result |
|---|---|
| bottle pickup: `Reach(goal=wrap.candidates(bottle, h=0.06), ...)` + `WrapGrasp` + `Lift`, plain `Reach` | 0/10 [0.00, 0.28]: the hand knocks the bottle over at the hand-over to `WrapGrasp` |
| the same with `Reach(..., **transport.WRAP_REACH_KW)` (thumb swung out 20 deg, approach 15 mm higher, tracking options) | 20/20 [0.84, 1.00] |
| cup steadying: plain `Reach` to `wrap.candidates(cup, h=0.04)` + `Stabilise(hold_N=4)` | 0/10 [0.00, 0.28] (5 toppled, 5 pushed 8-20 cm) |
| cup steadying: `steady_reach` + `Stabilise.recipe` (10.4a) | 8/10 [0.49, 0.94]; cup tilt at most 3.4-6.6 deg, moved 2-10 mm |
| pour with the cup steadied by the recipe: `Pour.recipe` (10.4a) | poured to 0.73-0.755 in 9/10 [0.60, 0.98]; 0-27 particles (of 900) outside in 7, 141 and 206 in 2 |
| the same with the default `Pour(...)` | reached a 0.6 fill in 1/5 [0.04, 0.62] of the starts where the cup was steadied; 399-732 particles (of 900) landed outside; the skill timed out (25 s) in 5/5 |
| full documented-surface chain with plain reaches and the default `Pour` | the cup was knocked before the pour in 10/10; poured 0/10 [0.00, 0.28] |
| `TripodPinch` + `PinchCarry` + `PinchRelease` of the bottle cap (library developers' spec cap_pinch_carry) | 9/9 (MuJoCo 4.0.1) |
| `TwistStrokes` / `CounterTwist` / `ThreadSeat` | not tested on held-out starts from this section. The developers' chain unscrews and re-screws on its own tuned starts |
| `Place` + `Release` of the poured bottle (after the recipe pour) | the bottle ended upright on the table in 6/10; it fell over or leaned in 3 (the developers' chain keeps the hand on it with `HoldOnSupport` instead) |
| flat-object skills (`slab.py`, `press.py`) | see the end of 10.4a: low rates |
| `Carry(..., cmd_slew=0.1)`, alone or with `soften_keep_out=True` (10.4a) | grasp bench (not the drink_water scene): a pen, a pencil and a straw pinched off the table, then lifted with `Carry`, 60 paired held-out starts. Held through a 3 s hold: 20/60 [0.23, 0.46] with `cmd_slew` against 14/60 [0.14, 0.35] without; with `soften_keep_out=True` as well, 37/60 [0.49, 0.73] against 32/60 [0.41, 0.65]. The largest one-tick step of the arm command was 5-8 mm instead of 13-19 mm (the planned step was about 4 mm). Placed and released: 4/60 [0.03, 0.16] at best |
| grasp harness, handle family: the faucet lever by its tip, tune `lever_grasp="tip"` (hoigenbench/grasp/families/handle_tip.py; opt-in, not part of this section's surface) | grasp bench, faucet_lever_single, lift to the stop, hold 1 s, push back down, release; held-out starts 101-120, both hands: v0.2 17/40 [0.29, 0.58] (v0.1 19/40 [0.33, 0.63]); the default bar wrap 0/20 [0.00, 0.16]. Lost after the lift in 15 of 40 (the push-down does not finish); the pinch force peaks at 20-100 N during the lift (the lever needs ~3 N): not human-like yet |
| grasp harness, handle family: the faucet lever's tip pinch driven by force, tune `lever_grasp="tip"` + `lt_force_drive=true` (handle_tip.py LeverTipForceActuate; opt-in, not part of this section's surface) | grasp bench, faucet_lever_single, same protocol; held-out 101-120, both hands: 23/40 [0.42, 0.71] (L 13/20, R 10/20) vs the position arc (v0.2) 17/40 [0.29, 0.58] on the same seeds. Peak summed pinch force (hold grip events): median 14.4 N (v0.2 25.5), over 20 N in 6 of 34 (v0.2 24 of 34), max 58 N (v0.2 113). Band (derived): the rig torque / the pinch radius x the per-digit grip/load ratio 1.2-3 = ~4.7-11.6 N lifting, ~3.5-8.7 N pushing down; the lift's peak is inside it in 16 of 34 (above in 18). Failures: grasp at the hook 6, lift stalled 5, lost after the lift 4, push-down unfinished 2 |
| grasp harness, handle family: the force drive's still-lever escalation, tune `lt_fd_ramp=true` (+ `lt_fd_ramp_lead_max_m=0.045`) with `lt_force_drive=true` (opt-in, not part of this section's surface) | grasp bench, faucet_lever_single, fresh seeds, both hands, paired: 121-140 force drive 18/40 [0.31, 0.60] vs + ramp 19/40 [0.33, 0.63]; 141-160 24/40 [0.45, 0.74] vs + ramp + lead 25/40 [0.47, 0.76]. Within noise; lift stalls 5 -> 3 on 141-160. The lift's peak pinch is above the derived band's top (3 x F_req) in about half the trials, as transients. No default change |
| grasp library, open containers as their own walls: `select.grasp_steps(..., tune={"container_keep_outs": "geom"})` or `ctx.kin.set_container_keep_outs("geom", side)` (opt-in, not part of this section's surface). By default every other free object is ONE solid capsule of its widest radius in the reach's keep-outs; a FREE hollow object (a tote, a bin, a box: at least 2 collision geoms whose joint bounding-box centre is air, `kin.open_container_geoms`) then covers everything inside it. With "geom" (or a tuple of object names) that side's later keep-outs use the container's own collision geoms; "capsule" restores the default. Mounted fixtures (a cabinet) are never changed | kinematic only: cans_in_pantry official start, power family feasibility for a can in the tote, 113-238 mm short with the capsule vs 55-69 mm short with "geom" (the phantom capsule is gone; no family yet grasped a can there). Not tested in episodes |
| grasp library, every neighbour object as its own collision geoms: `select.grasp_steps(..., tune={"container_keep_outs": "free"})` (every FREE neighbour, hollow or not; mounted fixtures stay as before) or `"exact"` (every neighbour, free or mounted); also `ctx.kin.set_container_keep_outs("free" | "exact", side)` (opt-in, not part of this section's surface). The default capsule of the widest radius along +z over-covers flat, lying and offset neighbours (a pot beside a stove knob, a tray in a drawer) | kinematic only (the family's plan-time feasibility check at the official start, 10 tasks): grasp rows accepted that the default rejects: 6 with "free", 11 with "exact"; tasks with every grasp feasible: 0 -> 2 with either (burner_off_pot, utensils_in_drawer). "exact" also changes the keep-outs round mounted fixtures, which once broke a left bar wrap on a cabinet door in an episode. Not tested in episodes |
| grasp library, one family used twice by one hand: `select.grasp_steps(..., prefix="c2_")` (= `gs.renamed("c2_")`; opt-in, not part of this section's surface). Every step name gets the prefix (`after`, Retry targets, the hold and grasped steps and the step-status predicates follow), and that hold ends on `ctx.blackboard[api.release_key(name, "c2_")] = True` instead of the shared key, so ending the first hold no longer ends the second | unit-tested only (tests/test_hx7_library_gaps.py, no simulation); not yet run in a task episode |
| grasp harness, handle family: a faucet LEVER now gets the tip recipe by default (`lever_grasp="auto"`, handle VERSION 2.5): on fixtures of class "lever" with joint variant "faucet" the family applies `handle_tip.FAUCET_TIP_RECIPE` = `{"lever_grasp": "tip", "lt_force_drive": true, "lt_fd_trunk": false}`; door levers keep the bar wrap. `lever_grasp="wrap"` restores the old path | grasp bench, faucet_lever_single, all 120 held-out starts R+L (101-160): 78/120 with the recipe vs 65/120 with the trunk left in the force drive (paired, sign test p 0.047); the old default bar wrap held 0/20 [0.00, 0.16]. The default bar wrap was 51-90 mm out of reach at plan time in bottle_backpack, kettle_fill and pet_water_bowl. **The peak pinch is still above the derived band in about half of the trials** (lift peaks in the band 57/104, push-down peaks 30/100). Not yet run in a task episode |
| kinematics: `IKSolution.pos_err_final_m` / `rot_err_final_rad` / `ok_final` (2026-11-16): the error at the posture `Kin.solve` RETURNS. `pos_err_m` keeps its old value (measured before the solver's last step; it under-reports a solve that did not settle: 120 vs 254 mm in one probe goal). `Kin.solve(..., err="final")` or `ctx.kin.solve_defaults["err"] = "final"` makes `ok`, `pos_err_m` and the restart choice use the final error (opt-in) | probe, drink_water scene, 36 wrist goals round the body: final = FK of the returned posture exactly; legacy differs > 1 mm in 11/36, > 10 mm in 6/36. A coverage audit (52 tasks, 432 plan-time checks): residual changes > 1 mm in 68, accept / reject flips 0, one task class B -> C (utensils_in_drawer). Default: references bit-identical. The checkers seated_reach / taskkit reach and the standing ReachChecker now judge the final error |
| grasp harness, handle family: custom fixtures (handle VERSION 2.6; default ON only for these objects, where the family used to decline; `handle.CUSTOM_FIXTURES = False` restores 2.5): close_window's window sash (hook over a sash lift, pulled down) and cam lock (tip pinch, turned about the vertical), the toilet flush lever (bar wrap), wash_basin's twin faucet handles (tip pinch, turned about the vertical) and the lidded box lid by its tab (tip pinch; also the kibble bin and the rice canister) | plan time only (official start): sash R+L accepted 1.0 mm; lid tab accepted in 7 of 8 hand x task rows (toys_in_lidded_bin, dog_food_bowl, rice_to_pot R+L, scrape_scraps R); twin faucet accepted R only with exact walls (3.0 mm); toilet lever L 25.5 mm short (exact walls), R out of reach (the author's layout is left-hand); cam lock 28-32 mm short (exact walls, sash up or down). No episode run: NOT validated |
| grasp harness, handle family: edge grips on hinged panels without handle geometry (handle VERSION 2.7; default ON only for these two objects, where the family used to decline; `handle.CUSTOM_FIXTURES = False` restores 2.5): the microwave door by its free edge (only when ajar, q >= 5 deg: press the release button first; opened to 90 deg) and the raised toilet lid by its top edge (q >= 45 deg), both with the lever-tip pinch; the lid is lowered: `gs.actuate(name, radians(88))` (just past vertical), then the release, and its soft-close damper lowers it | plan time: toilet lid R 1.6 / L 0.1 mm (official start); microwave door R / L 0.0 mm with the door set 12 deg ajar (the release button's pop-open), declined when closed. Episodes, toilet_flush left hand, act 88 deg + release (SP/hx16/ep): held-out starts h1-h8 5/8 lowered and released without a failed step (Wilson 0.31-0.86; h1 actuate failed, h8 grasp failed, h5 stance lost in the reach); the standing body lost its stance after the release in 3 more (Home); peak hand force on the 1 kg lid 4-13 N in 3 of the 5 successes, 52 and 105 N in the other two. Right hand: stance lost in the reach (official). The microwave door has no episode yet (needs the release press, then a plan made with the door ajar). NOT validated as a task step |
| standing library: the Home and reach opt-ins for a standing reach to the side (off by default): `standing.adapt_skill(home, None, standing.HOME_PACED_KW)` (StandingHome `trunk_ramp=True`: the trunk returns on a ramp in step with the arm instead of as a per-tick IK variable; `pace="margin"`: the movement waits while `hinge.stance_margin` is below 25 mm, holds below 12 mm, at most 3 s) and `standing.adapt(gs, ctx, reach_kw={"tilt": 0, "via": None, "trunk_box": standing.TRUNK_BOX_LEFT_REACH})` (StandingReach `trunk_box=`: per-joint (lo, hi) deg) | toilet_flush raised lid, left hand (handle 2.7 edge grip, act to 88 deg then release), official + h1-h8 + s1-s8: lowered and released with no failed step 16/17 [0.73, 0.99], stance lost 1/17 (in the reach) vs 10/17 without; peak hand-lid force 6.4-7.2 N (52-134 N without: the homing hand struck the falling lid). The box was chosen on 7 of the starts (2 tries). Other tasks and the right hand: untested |
| skills: `button.JointReach(..., guard=True or {...})` (opt-in): the path's progress advances by `hinge.GuardedProgress` at a contact-and-margin guard's scale (the whole arm's force on the named parts, default every scene object: hold above f_cap, back off above f_hard or below the hard margin); a hold of `block_s` (1.5 s) ends the reach (FAILED, or DONE with on_block="done"). And (G23, default): a JointReach that ends clears its side's ArmDriver wrist goal, so the next to_wrist starts where the arm is | guard: no episode yet. G23: reset_gfci bit-identical; the stale goal had made the next skill jump 4-13 cm (soda_pour, open_sliding_door dev runs) |
| grasp harness, handle family: a K-schema fixture published under kind "sliding_door" (open_sliding_door's patio slider) is read as fixture class "sliding_door" (bar wrap, slide actuate, q_open = open_success_m) (handle VERSION 2.8; default ON for that kind only, where the family used to decline; `handle.CUSTOM_FIXTURES = False` restores 2.7) | plan time on the adapted open_sliding_door (45 mm clear): left hand 13.7 mm, right hand 141.6 mm (body keep-outs), both REJECTED with the default keep-outs. Dev episode (left hand, the reference plan's latch steps first): latch opened, the wrap 24.8 mm short, stance lost in the hook. NOT a working slide |

### 10.4a Recipes and options added later

The defaults above did not change. The calls below build the arguments the library developers' own drink_water chain
uses. Each comes with its measured rate on held-out starts, which describes those tests and does not promise the same
result for your plan. Rates are quoted with 95 % Wilson intervals.

**Picking up a standing bottle.** `Reach(goal=wrap.candidates(bottle, h=0.06), shape=wrap, ..., **transport.WRAP_REACH_KW)`
before `WrapGrasp`. It swings the thumb out 20 deg, starts the approach 15 mm higher, and adds the tracking options (status table above).

**Steadying a standing cup.** In earlier sessions, a plain `Reach` to `wrap.candidates(cup, h=0.04)` followed by
`Stabilise`'s default mode ("wrap") toppled the cup. Use this instead:

```python
from hoigenbench.skills.transport import Stabilise, steady_reach, steady_shape
cupw = steady_shape(ctx, "R", "cup", h=0.06)       # middle, ring and little fingers round the cup; index lifted off the rim
Step("R_reach_cup", steady_reach("R", "cup", cupw, h=0.06), lane="R", after=...),
Step("R_steady", Stabilise.recipe("R", "cup", cupw, release_flag="poured"), lane="R", after="R_reach_cup",
     overlap_s=0.2, guard_trunk=True),             # ends DONE once it has let go: do not end it with `until`
```

- **`steady_reach(side, obj, shape, h=0.06, az=None, standoff=0.0, tracking=True, **overrides)`** goes straight to the
  shape's contact pose.
  - It tries the azimuths in `STEADY_AZ[side]` (right hand -40, -20, -60, 0 deg about the cup's axis from world +x)
    and keeps the one the arm reaches best.
  - The thumb is swung out 45 deg, the approach starts 2 cm higher, and the trunk may lean.
  - It also turns on the arm-tracking options `R2S_REACH_KW`: plan-time reachability with projection, IK continuity
    and anti-windup. The anti-windup is on during the reach only.
  - `overrides` replace any of these `Reach` arguments.
  - If a step of the other hand has `guard_trunk=True`, the reach becomes arm-only. The cup then has to be within
    the arm's own reach: arm-only from the lap, a cup 2 cm further out was 27 mm out of reach, and the palm never
    touched it.
- **`Stabilise.recipe(side, obj, shape, name="steady", **overrides)`** = `Stabilise(mode="steady",
  passenger={"mcp_flex": -0.5})`:
  - the palm seeks onto the cup;
  - each digit closes until it touches, then holds a light per-digit force;
  - the cup is kept upright, and `stabilised_<obj>` is set while the grip holds a still, upright cup.
  - With `release_flag` set, the hand opens by itself when that blackboard key turns true (`Pour` sets "poured"), and
    the step ends DONE once the hand is free. `release_after_s` does the same after a fixed time.
- Measured: 8/10 [0.49, 0.94] for the recipe, against 0/10 [0.00, 0.28] for the plain reach with the default
  `Stabilise` (status table above).

**Pouring.** `Pour`'s default knocked the bottle over within 2 s in earlier sessions.
`Pour.recipe(side, src, dst, fill=0.75, name="bottle_to_cup", **overrides)` uses the arguments of the working
pour (`POUR_RECIPES["bottle_to_cup"]`, the v3 pour). It moves the object frame in one coupled motion:
- **Clearances:** the bottle's outline is kept 1.2 cm over the table, and 1 cm over the rim inside the cup's
  footprint + 8 mm.
- **Approach:** 8 cm above the pour pose. The mouth ends 2 cm in from the far rim and 2.5 cm above it.
- **Tilt:** 22 deg/s up to the first flow, then servoed on the measured outflow (90 particles/s, slowing near the
  mark). It stops at `fill`, cuts the stream, and tilts back while retreating toward the shoulder.
- **Arm only:** `trunk=False`.

Preconditions, which the recipe does not check:
1. The source is held by `Hold` in the `<side>_hand` lane, and the arm is free (your `Present` / `Lift` steps are over).
2. The cap is off and out of the pour path.
3. The cup is steadied by the other hand as above. Start the pour on
   `when=E.held_for(lambda c: bool(c.blackboard.get("stabilised_cup")), 0.2)`, with `guard_trunk=True` on the
   steadying step.
4. `pour_az_deg` is the world direction from the bottle to the cup (0 = toward +x). The validated case is the left
   hand pouring into a cup on its right; the recipe sets 180 for the right hand, which is untested.

Measured: with the cup steadied by the recipe, `Pour.recipe` poured to 0.73-0.755 in 9/10 held-out starts (status
table above).

**Unscrewing and re-screwing.** `TwistStrokes.recipe(side, obj, axis_fn, shape, name, **overrides)` has two recipes:
- **`"unscrew_cap"`**, the tested unscrew (`TWIST_RECIPES`). It was tuned with:
  - the bottle presented by the other hand 50 deg tilted toward the twisting hand;
  - the tripod shape built with `axis_tilt_deg=45`;
  - the pinch `TripodPinch(..., **TRIPOD_PINCH_KW)`.
- **`"rescrew_cap"`**, the tested on-table re-screw (`use_live=True`: it turns from the pinch it is handed).

The knobs earlier sessions dug for (all of them are `TwistStrokes` arguments):
- `n_strokes` and `total_deg` set the per-stroke target: remaining / strokes left. Each stroke's wrist turn is
  **clipped to the forearm window**: the `window` event's `span`, minus `edge_margin_deg` at each end. When the `turn`
  event says `window_limited`, you get more strokes than `n_strokes`. The window depends on where the part is held
  (about 60 deg arm-only at the tested presentation, about 130 with `trunk=True`), not on `n_strokes`.
- `stroke_deg` caps every stroke.
- `min_turn_deg`: a stroke that turns the part less than this is not "productive".
- `roll` / `roll_amp`: the tripod's in-hand roll adds about 20 deg x `roll_amp` of part turn per stroke. That turn
  comes from the fingers, not the forearm.
- `approach_T`, `return_T`, `load_T` (s): the re-grip descent, the open-hand return and the load-up.
- `pinch_min_tips`: the digits a re-grip needs (3 = thumb, index and middle; 2 accepts a degraded pinch).
- `center_tripod=True` centres the tripod on the part. Without it, the middle finger reaches the cap only by curling
  onto its top edge; that is the "missing: ['middle']" re-grip failure.
- `regrip_seek_through_N`, `regrip_feel_lost`, `regrip_open_a`: the re-grip seeks on through light contacts, feels
  for a digit that lost the wall, and opens wide on the return.
- `torque_hint` (N m): the expected turning torque, used when the part publishes none.
- `comply` / `stiff_comply`: a compliant arm during the turn.

Measured: these recipes are the developers' tuned configurations. They have not been tested on held-out starts from
this section.

**Carry / Present options.**
- `goal` is the pose of the object's **base frame** (`obj.base`, on its axis), not of its lowest point. A bottle
  presented "3 cm above the table, tilted 40 deg" has its base rim lower than that.
- `clearance_m=0.02` raises the goal (never lowers it) so the object's lowest outline point, from its radius profile
  at the goal orientation, stays that high above the table; a `goal_raised` event says by how much.
- `soften_keep_out=True`: at the carry's start, keep-outs the arm already violates at its commanded pose (a hand just
  lifted off the table) are relaxed and ramped back over the carry, instead of snapping the arm out in one tick.
  Measured, with the bottle presented as in an earlier session (base 1.5 cm over the table, tilted 40 deg; 5 held-out
  starts): without `clearance_m` the bottle touched the table (> 0.5 N) in 5/5; with `clearance_m=0.02` the goal
  rose 27 mm and it touched in 0/5 [0.00, 0.43]. `soften_keep_out` ran in those 5 without effect: no keep-out was
  violated at the carry's start, so its benefit is untested.
- `cmd_slew` (m/s; off by default) limits how fast the arm command may move beyond the goal's own motion during this
  carry. `cmd_slew_deg` (deg/s) does the same for orientation. Use it when the carry starts from a hand pressed onto
  the table, for example right after a pinch. There the arm's per-tick IK can stick on the table keep-out for 0.2 s
  and then let go in one tick, stepping the hand 14 mm in 1/60 s and shaking a light object out of the fingers. With
  `cmd_slew=0.1` the step is spread over about 0.1 s. Measured on the grasp bench (status table above): it helps alone
  and together with `soften_keep_out=True`. The option ends with the step.

**Flat objects** (`skills/slab.py`, `skills/press.py`: `SlabGrasp`, `SlabTilt`, `SlabPinch`, `SlabHold`, `SlabPlace`,
`SlabRelease`, `EdgeGrasp`, `Press`). These are in `lib/`, but they are not part of the stable surface, and their
measured rates are low:
- the flat family built on them held its objects on 2/38 held-out bench starts (5 %, [0.01, 0.17]) and the TV remote
  on 2/10 ([0.06, 0.51]) (grasp bench matrix_v3, MuJoCo 3.14);
- no policy has yet produced a valid held, pointed press of the remote's button with `Press`.
- on MuJoCo 4.0.1 (grasp bench matrix_v4, right hand, held-out starts) the same family succeeded on 1/42 [0.00, 0.12]
  and held 4/42; all of these were the TV remote. The lighter flat objects (pill cutter, pill organiser, deck of cards,
  spoons) were pushed 15-27 mm across the table while the hand came down: the thumb lands on the near top edge first
  and presses 3-4 N before any finger touches. The attempt then aborts.
- held-out 101-110, both hands, 4.0.1: the LEFT hand now works with the flat family (mirrored design);
  default family held 20/100 [0.13, 0.29], success 4/100 [0.02, 0.10]; tv_remote left hand held 10/10, success 3/10.
  Opt-in `closure="caliper"` (thumb held back, both sides close together): grasped 60/100 without pushing (remote and
  pill organiser 20/20) but held 1/100 [0.00, 0.05]: the slab slips out in the first centimetres of the lift.
- hold fixes + mid-height pads (opt-in flat keys, recipe in hoigenbench/grasp/API.md 3b): the
  caliper with the thumb and finger pads on the slab's SIDE faces at mid height (not its rounded top edges) held
  48/100 [0.38, 0.58] and succeeded 13/100 [0.08, 0.21] on held-out 101-110, both hands (remote 20/20 held, 6 succeed;
  pill organiser 18/20, 5; deck 9/20, 2; pill cutter and phone ~0), grip/load ~4.8 (in the human band). Most later
  losses start when the holding upper arm strikes the chest during the bench's shake toward the midline.

What none of them provides is a grasp that holds a remote along the palm with the thumb free on its top face.

**Pressing a button fixed in the scene** (`skills/button.py`, from the reset_gfci reference plan).
`press.py` presses a button on a HELD object with the thumb. `button.py` presses a button that is fixed in the scene
(a wall outlet's Reset, a light switch, a doorbell, an appliance key) with the pointing index finger:

```python
import numpy as np
from hoigenbench.skills import button as B
from hoigenbench.skills.reach import Home
o = info["constants"]["objects"]["outlet"]                 # the button's centre, the surface normal (out), the wall's up
btn, nrm, up = np.asarray(o["reset"]["centre_world"]), np.asarray(o["normal"]), np.asarray(o.get("up", [0, 0, 1]))
q = B.point_q("R")                                         # index straight, other fingers curled, thumb tucked
fr = B.finger_frame(ctx, "R", q)                           # the index tip in the wrist frame (private model)
latched = lambda c: c.obs["extra"].get("outlet_latched", 0.0) > 0.5
Step("reach", B.JointReach("R", lambda c: B.press_poses(c, "R", btn, nrm, up=up, gap=0.030, frame=fr), q,
                           T=1.5, grasp="outlet", mounted="capsule"), lane="R"),
Step("press", B.ButtonPress("R", btn, nrm, "outlet_reset", latched, plate="outlet", hand_q=q), lane="R", after="reach"),
Step("home", Home("R"), lane="R", after="press", overlap_s=0.2),
```

- **`press_poses(ctx, side, point, normal, up=(0,0,1), gap=0.030, yaw_tilt_roll=...)`** returns wrist poses that put
  the index tip `gap` m in front of the button, the finger pointing into the surface. There is one pose per (yaw from
  the normal, tilt up, palm roll) in degrees; the default tries (0, -30, 270) and then (0, -10, 270).
- **`JointReach(side, goals, hand_q, T=None, min_T=1.0, trunk=False, grasp=None, mounted="geom", selfcol=None)`** makes
  one IK solve at the step's start, for the first goal pose that solves cleanly, and then moves the arm along a
  minimum-jerk joint path (the hand goes to `hand_q` on the way).
  - Keep-outs: the default ones, with `grasp` excluded and the upper arm kept off the trunk. `mounted="geom"`
    (default) models a fixed object as its own collision shapes; `"capsule"` is the older, coarser model.
  - `selfcol` (m, off by default) ranks first the solutions whose arm stays that far from the body (an exact
    collision check). It is untested in the simulation.
  - By default, when no goal solves cleanly it still moves to the best solution, however far that is from the goal.
    It fails only on a timeout (6 s).
  - `max_err` (m, off by default) fails the reach at its first tick, before the arm moves, when the best
    solution misses its goal by more than that (event 'infeasible', with what binds). List `goals` from preferred to
    fallback (for example a via 12, 8 and 4 cm above the target): the first that solves cleanly is taken.
    `trunk_fallback=True` (claims the trunk) first re-solves with the trunk.
  - Measured on a standing reach to a via near a door (17 starts): the hand ended within 2 mm of the plan-time
    residual on 15 of 17, and that residual was 14-54 mm, mostly from the body keep-outs. So the residual predicts
    the miss, and `max_err` is worth setting. The trunk fallback changed it by at most 0.1 mm there.
  - `guard=True` or a dict (off by default): the path advances only as fast as a contact-and-margin guard
    allows (hinge.ContactGuard's rule on the whole arm's contact force with the named `parts`, default every scene
    object, and the stance margin); it holds, backs along its own path, and ends after `block_s` (1.5 s) blocked.
    Untested in an episode.
  - When a JointReach ends it clears the side's ArmDriver wrist goal, so a following
    ArmDriver skill starts from where the arm is, not from an older Reach's or press's goal.
  - `servo=True` (off by default) closes the loop on the measured wrist over the path's end and for up to `servo_s`
    (0.5 s) after it. It removes arm sag and body sway, not an infeasible goal: it drives the hand to the solved pose,
    not to the goal. On the same 17 reaches, sag and sway were only 1-2 mm. The servo improved the median miss by
    1.1 mm and was worse on 2 of 17, where sway had happened to carry the hand nearer the goal.
- **`ButtonPress(side, point, normal, parts, done=None, plate=(), hand_q=None)`** is a closed loop on the measured
  fingertip:
  1. align: the tip is servoed to `align_gap` (15 mm) in front of the button, for at most `align_s` (1.5 s);
  2. seek: a force-limited advance along -normal, the tip kept on the button's axis. Contact force with `parts`
     counts as the press; contact over 2 N with `plate` means the tip landed beside the button, and it backs off
     and re-aligns;
  3. hold `hold_s` (0.2 s) once `done(ctx)` holds (with `done=None`, once the force reaches `F_set`);
  4. retract 3 cm past the first touch over 0.5 s. DONE when the force is gone.
  - Forces: `F_set` 21 N, `F_max` 26 N (the reference plan's values for the GFCI Reset, whose latch needs 15 N).
  - FAILED when the seek travels `seek_max` (6 cm) without `done`.
- `part_force(ctx, side, parts)` gives the summed force of the side's hand links on the named parts this tick.

Status: **validated on reset_gfci (official 98.33, held-out 5/5 [0.57, 1.00]); other buttons untested.**
- Right hand only; the left hand's poses are mirrored but have not been run.
- In the press pose the upper arm presses into the chest. The human-likeness item for self-contact fails on that run,
  even though the button presses cleanly.

**Pushing a hinged leaf open and letting it swing** (`skills/hinge.py`, from the open_lever_door
reference plan). For a room door, a cabinet door or a lid whose constants carry a `joint` of type hinge (axis_world,
pivot_world, range, frictionloss, damping, and optionally `inertia`). It uses only `info`, `obs` and `ctx.kin`. The
hand must already be on the leaf or its handle (your own reach and grasp); the pieces then cover the push, the let-go
and the wait:

```python
import math
from hoigenbench.skills import hinge
leaf = hinge.HingeLeaf(ctx, "door")          # hinge from the constants; leaf.update(ctx) once per tick -> leaf.th, leaf.w
guard = hinge.ContactGuard("R", ("door", "door_lever"))    # scale = guard.update(ctx): 1 push, 0 hold, < 0 back off
reg = hinge.LetGoRegulator(leaf, th_target=math.radians(88.0), th_max=math.radians(35.0))
th_cmd = reg.step(ctx, ctx.dt, guard.update(ctx))     # each tick: the leaf angle your hand rides to; reg.letgo -> open
# or the ready-made skill, with the hand already holding the leaf / handle:
Step("push", hinge.HingePushLetGo("R", "door", parts=("door", "door_lever"), open_q=OPEN_HAND), lane="R", after="press"),
Step("settle", hinge.LeafSettle("door"), lane="watch", after="home"),   # claims nothing: waits until the leaf is still
```

- **`HingeLeaf(ctx, name)`**: the measured angle `th` (rad, from obs extra `<name>_q` when the task publishes it, else
  from the leaf's pose) and its low-passed speed `w` (rad/s). `letgo_speed(th_target)` is the speed at which a let-go
  now coasts to `th_target`, from the free-coast model I dw/dt = -tau_f - b w (friction and damping from the
  constants; I from `inertia`, else a uniform slab about its edge). On the reference's logs the model is conservative
  by ~6 deg.
- **`LetGoRegulator(leaf, th_target=None, w_margin=0.10, w_max=1.2, th_min=8 deg, th_max=30 deg, ...)`**: per tick,
  `step(ctx, dt, scale)` returns the commanded leaf angle; the command leads the measured angle and accelerates to the
  speed that coasts to `th_target` (x 1.1, at most 1.2 rad/s). `letgo` turns True once the MEASURED speed reaches it,
  or at `th_max` (`reg.short` then says it was too slow). Default target: 7 deg short of the leaf's stop.
- **`ContactGuard(side, parts, f_cap=40, f_hard=70, margin_soft=0.025, margin_hard=0.012)`**: from the hand's contact
  force on `parts` (obs contacts) and the stance margin (obs extra `stance_margin`), a scale: 1 below 40 N and above a
  25 mm margin, 0 (hold) between, negative (back off) past 70 N or a 12 mm margin. `peak` and `min_margin` are kept
  for your log. Seated bodies have no margin channel; then only the force term acts.
- **`GuardedProgress(T, back_T=None)`**: the progress `u` (0..1) of a timed approach, advanced by dt / T x the guard's
  scale and run back when the scale is negative. Use it for a path that may run into the leaf (a timed path keeps
  driving into what it meets).
- **`HingePushLetGo(side, leaf, parts=None, open_q=None, hold_q=None, th_target=None, guard=True, t_letgo=0.25,
  back_off=0.06, ...)`**: the regulator, the guard and the let-go as one skill. The wrist rides rigidly about the hinge;
  at the let-go the hand opens to `open_q` and backs off `back_off` m.
  Opt-ins (off by default; tested only in the latched-door stress test, official + 8 starts):
  `relieve=0.03` moves the wrist goal up to 3 cm off the push face while the guard's scale is negative (the stance
  margin is low). It turned the one stance loss of 9 into 0 of 9 and changed nothing on the other 8. It does not stop
  the single-frame 129 N spike when the contact switches from the palm to the fingertips. `stall_s=1.0` lets go
  of a leaf that has not turned after 1 s (latched): it also kept the stance, but the let-go against the latched door
  peaked at 98-305 N, so it is not recommended.
- **`LeafSettle(leaf, w_rest=2 deg/s, t_rest=0.6, timeout_s=8)`**: DONE once the leaf has been still for `t_rest`.
  Without it a plan can end while the door still coasts.
- `push_lean_m(ctx, F, hand_z)` (a forward lean before a push, for `standing.Lean`), `hand_force(ctx, side, parts)` and
  `stance_margin(ctx)` are helpers.

Status: **validated on open_lever_door (official 96.83; 16/16 perturbed starts at full X points, held-out 8/8
[0.68, 1.00]); other hinged leaves untested.**
- The validated path is the reference plan's own lever skill with the regulator, the guard, the press ending once the
  latch releases and the door moves, and `LeafSettle`: reference/open_lever_door/plan.py, class `LeverOpenV2`.
  `HingePushLetGo` as a standalone skill has only been run in a stress test.
- The pre-lean (`push_lean_m` with `standing.Lean`) made the push worse in testing; it is not part of the reference.
- The guard does not stop impacts that land before it reacts: an approach driven into a door face still peaked at
  83-157 N.
- **`approach_scale(ctx, side, parts, d_slow=0.05, d_min=0.01, s_min=0.2)`** (opt-in) slows a timed approach near
  `parts`. It returns 1 when the hand is more than 5 cm away, falling to 0.2 at 1 cm. The distance comes from
  `hand_distance(ctx, side, parts)`, an exact geom distance on the private model; it re-syncs that model to obs.
  Use it while the guard's scale is positive: `gp.step(dt, min(s, approach_scale(...)) if s > 0 else s)`.
  - In the same stress test (9 starts), it cut the approach's peak force from a median of 118 N to 58 N (lower on
    9 of 9). The first-touch force fell from 46 N to 2 N.
  - In one of those 9 runs, the stance was lost later, during the 2 s push on the latched door; that phase is not
    changed by this helper. Not used by the reference.

Your own skill: subclass `hoigenbench.skills.context.Skill`, set `claims` (groups above), implement `start(ctx)`,
`step(ctx) -> Status.RUNNING | DONE | FAILED` (write through `ctx.cmd.set(actuator, target)`, `ctx.cmd.set_many({...})`,
`ctx.cmd.stiff(group, s)`, `ctx.cmd.effort(channel, e)`) and optionally `stop(ctx)`; put it in a `Step` like any other.

### 10.5 The skill test harness (`tools/skilltest.py`)

It answers "does this skill sequence work on this body, on several slightly different scenes, and how human-like is
it" before you put it in `policy.py`. A **spec** (YAML) declares the test; every seed is a full simulation of this
scene (the same code as `tools/simulate.py`) on your own machine time, never the scored episode.

```
python tools/skilltest.py run my_test.yaml --jobs 2            # every seed of the spec
python tools/skilltest.py run my_test.yaml --seeds 0 --set h=0.06
python tools/skilltest.py search my_test.yaml --params h,lift_dz --budget 12 --pop 4 --jobs 2
python tools/skilltest.py show my_test.yaml
```

`tools/skilltest_example.yaml` is a complete spec. The keys:

* `name`, `description`; `water` (false = no-water mode, faster); `episode: {duration_s, settle_s}`; `body: {}` (leave
  it empty: the official run uses this scene's body).
* `scene`: `keep: [objects]` (others removed), `objects: {name: {params: {...}}}` (per-object changes for the test),
  `placement: {name: {dxy: 0.01, yaw: false}}` (each seed moves the object by up to dxy in x and y; reproducible),
  `placement: {name: {base: [x, y], dxy, yaw: true, via: free_joint}}` (a free part put on the table at reset, then
  settled: a test initial condition the task itself does not start from).
* `seeds: {tuned: [...], held_out: [...]}`: tune parameters on the first list only; the second tells you whether they
  carry over. The report gives both separately.
* `params: {name: {default: v, low: a, high: b}}` (or `choices: [...]`, `log: true`); a bare value is a fixed
  parameter. Use `"$name"` anywhere in `shapes`, `goals` or the plan.
* `shapes: {name: {side, kind, radius, obj, opts}}`; in a step's args `shape: name` (or `"@name"`) is that HandShape.
* `goals: {obj: <xy>}`: where an object should end (metric `objects.<obj>.goal_err_mm`).
* `plan: {steps: [{name, skill, lane, args, after, when, until, overlap_s, on_fail, timeout_s}]}`. Skill names as in
  10.4 plus `Wait` (args `T`). Expressions (one-key mappings): values `{$radius_at: [obj, h]}`, `{$diameter_at: [obj, h]}`,
  `{$mass: obj}`, `{$obj_xy: obj}`, `{$obj_pos: obj}`, `{$placed_xy: obj}`, `{$table_z: null}`, `{$goal: name}`,
  `{$add: [a, b]}`, `{$mul: [a, b]}`; goals `{$wrist_for: {shape, obj, h, az, standoff}}`, `{$candidates: {shape, obj,
  h}}`, `{$pose: {obj, offset: [dx, dy, dz], xy: [x, y], z_over_table: dz, R: level_obj | obj | identity, once: false}}`;
  predicates `{$step_done: name}`, `{$step_over: name}`, `{$step: [name, [statuses]]}`, `{$event: [grasp_tripod, R, cap]}`
  (any function of 10.2), `{$held_for: [pred, s]}`, `{$latched_for: [pred, s]}`, `{$flag: key}`, `{$all_of: [...]}`,
  `{$any_of: [...]}`, `{$not: pred}`; `on_fail: abort | skip | {retry: step, max: n}`. Or `plan: {python:
  "module:function"}` with `function(ctx, params, builder) -> Plan` (put the module in your workspace).
* `focus: [objects]` (what the metrics describe), `success: [...]` (all must hold): `{steps: all | [names], status:
  done}`, `{metric: <path>, lt|le|gt|ge|eq|ne|in: v}`, `{no_error: true}`, `{all|any: [...]}`, `{not: ...}`.
* `objective: {terms: [{success: 100}, {metric: <path>, w: -1.0, clip: [lo, hi]}]}` for `search`.
* `runner: {kin_sync: build, max_seconds, keyframes: first | all | none, keyframe_cams: [hand_left, cam_hands]}`.

Results: `skill_runs/<name>/<tag>/report.md` (a table per seed), `summary.json`, and per seed `seedN/metrics.json`,
`plan_log.json` (the step statuses and the skills' event log), `log.npz` (open it with `tools/contacts.py
skill_runs/<name>/<tag>/seedN --at ...`), keyframe PNGs at every step start and end for the first seed of each list.
Metrics (paths for `success` / `objective`; all measured in the run): `steps.<step>.status|t_start|t_end`, `fail`
(the first failed step and its note), `marks.<skill>:<event>` (first time of each skill event), per focus object
`objects.<obj>.lift_max_mm | moved_mm | end_tilt_deg | tilt_max_deg | goal_err_mm | end_on_support | end_hand_N |
end_z_over_table_mm | toppled | other_body_max_N`, `contacts.<obj>.segments.<palm|thumb|index|middle|ring|little>.on_frac |
med_N | max_N` (while the holding hand touches it), `grip.<obj>.grip_load_med` (sum of the hand's normal forces /
weight, while held off its support), `grip.<obj>.slip_held.pos_mm_max | rot_deg_max` (the object's drift in the hand
frame while held), `smoothness.<step>.ldlj | n_peaks | path_ratio | peak_mps | stops` (the step's hand path),
`self_penetration.depth_mm`, `joint_margins.<trunk|L_arm|R_arm|L_thumb|R_thumb>.min_margin_deg | near_limit_frac`,
`non_object_contacts.<L|R>.hand_table_max_N | forearm_table_max_N`, `hand_speed_max_mps`.

`search` tries `budget` parameter sets (the first is the defaults; method `cem` refines a Gaussian over the declared
ranges generation by generation, `random` samples uniformly) on the tuned seeds only, then runs the defaults and the
best set on the held-out seeds: `search.md` shows tuned and held-out results side by side. A set that wins on the
tuned seeds and fails held out has learned the seeds, not the skill. Cost: one seed of a short sequence takes 20-40 s
of wall clock without water, so a search of 12 sets on 3 seeds is about 10 minutes with 2 jobs. Keep `--jobs` within
the parallel limit in TASK.md.
<!-- endif -->
