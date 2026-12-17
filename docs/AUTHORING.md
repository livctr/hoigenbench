# Authoring a task: the procedure, the folder, the rubric template

**The fast path:**
1. Copy `tasks/_template/`, a complete working task built on the task kit (`hoigenbench/taskkit/`).
2. Rename it and replace the scene, text, rubric and fakes.
3. Run `hgb taskcheck <slug>` until it says READY.

The kit has five parts:
- `hoigenbench.taskkit.rubric` (K): rubric primitives and check factories;
- `hoigenbench.taskkit.fakes`: fake logs on the task's real rest frame;
- `hoigenbench.taskkit.testing`: the standard tests in a few lines;
- `hoigenbench.taskkit.scenes`: scene templates;
- `hoigenbench.taskkit.perturb`: perturbed starts.

Two tasks are the patterns. Read them before writing anything:
- `tasks/tv_remote/`: task.yaml, text.md, rubric.py, perturb.py, source/rubric.md, source/perturbation.yaml. This is
  the cleaner model, the one to copy.
- `tasks/drink_water/`: rubric.py, source/hmg_rubric.md. Read it for the lessons (its CHOICE list), not the layout.
- tests: `tests/test_rubric_tv_remote.py`, plus the fake logs in `tests/fixtures/synth_tv_remote.py`.

## 0. Rules that bind every task

1. **No glue.** Objects move only by contact forces and gravity:
   - no welds, mocap, xfrc / qfrc, hidden colliders, or scripted object motion;
   - no object parameter chosen to make a grasp easier;
   - no simulator state the policy cannot see.

   A mechanism hook (a button, a latch, a detent) may act only inside its own object, from that object's own state
   (the remote.py / fixtures.py pattern). Audit the scene after `env.reset()` (`hoigenbench/skills/audit.py`;
   taskcheck does it).
2. **Every number has a source,** or it is labelled *estimate* or *chosen*. This covers scene dimensions, masses,
   frictions, heights and thresholds. A threshold you chose is not a validation.
3. **Feasibility before items.** Run a reach check, and a rig for each mechanism, before you write a rubric item.
4. **Gate every item on the action it names.** Fake every event with a synthetic log that imitates it without the
   action.
5. **Manner items never gate the event chain.** Grip type, which finger, force, speed and smoothness are scored
   whenever the action happened. Only the success criterion, and items that mean something only after it, may chain.
6. **Human-likeness counts as much as success:**
   - grip in the human range;
   - a natural thumb;
   - no stop-go motion;
   - no pushing the object around before closing the hand.
7. **Adaptation is allowed and written down; faking is not.** See section 3.

## 1. The procedure, step by step

Each step has an output and a check. Do them in order.

| # | Step | Output | Check |
|---|---|---|---|
| 1 | **Read the ADL row** in tasks/adl_library.csv (description, success criteria), its tasks/adl_triage.csv row (objects, mechanisms, posture, tier, seated variant), and the catalog entries of its objects (`hoigenbench/grasp/catalog.yaml`, `grep -n "ADL-0xx"`) | notes | you can state the functional goal and the main motor demand in one line each |
| 2 | **Adaptations**: decide posture (seated at the drink_water table, standing at a counter, ...), the scene layout, rigid stand-ins, shortening (section 3) | text.md "## Adaptations from the ADL" | each keeps the functional goal and the main motor demand; none needs glue |
| 3 | **Scene**: task.yaml from a scene template (section 4), objects from the catalog (`grasp_object` with `params: {catalog: <name>}`), an existing builder (cup, threaded_bottle, remote, tv, shoe, drawer, cabinet_door, lever, knob, ...), or a new builder module `hoigenbench/sim/objects/<name>.py` (auto-discovered, section 4.3) | tasks/<slug>/task.yaml, builders | `hgb scene <slug>` builds; objects rest still 2 s; the audit is clean (taskcheck) |
| 4 | **Text** in the drink_water / tv_remote style: "## Scene", "## Motion and interaction", "## Adaptations from the ADL", "## Ambiguities and readings" (section 5) | tasks/<slug>/text.md | every word that changes what counts as correct has a numbered reading |
| 5 | **Feasibility**: reach classes of every contact the text implies, a rig per mechanism, physics notes (section 6) | tasks/<slug>/source/feasibility.md, tasks/<slug>/source/reach.yaml | no required contact is class C / D without an explicit decision |
| 6 | **rubric.md** from the template (section 7) | tasks/<slug>/source/rubric.md | 100 = Motion + Contact + Manipulation; every threshold labelled; the ambiguity list; feasibility status |
| 7 | **rubric.py** implementing rubric.md (section 8) | tasks/<slug>/rubric.py with `build_rubric()` | the points sum to 100 (the engine refuses otherwise) |
| 8 | **Fake-log tests**: do-nothing <= 2, synthetic success >= 95, one fake per event (section 9) | tasks/<slug>/fakes.py (success_log, EXPLOITS), tests/test_rubric_<slug>.py | `pytest tests/test_rubric_<slug>.py` passes in seconds, no simulator |
| 9 | **Perturbation file**: 8 scoring + 8 held-out starts, fixed numbers (section 10) | tasks/<slug>/source/perturbation.yaml (+ perturb.py when needed) | every start builds, rests still and stays in the reach class of the official start |
| 10 | **taskcheck** (section 11) and the **recurring-holes checklist** (section 14) | | `hgb taskcheck <slug>` READY, or each red item explained in feasibility.md; a fake in EXPLOITS for every section-14 hole that applies |

Status in task.yaml:
- `draft`: steps 1-8 are in progress.
- `implemented`: steps 1-10 are done, and scene, text and rubric run end to end.
- `pending_physics`: the scene, text and rubric are written against physics or objects that are not built yet. Say
  the gap in text.md and feasibility.md.

## 2. The task folder

```
tasks/<slug>/                       slug = short snake_case (e.g. set_place_setting), not the ADL id
  task.yaml                         adl_id, title, status, posture, body, scene  (section 4)
  text.md                           the model under test reads this             (section 5)
  rubric.py                         build_rubric() -> hoigenbench.rubric.Rubric (section 8)
  fakes.py                          synthetic logs: success_log(**kw), EXPLOITS (section 9)
  perturb.py                        only if the starts need more than moving objects (tv_remote/perturb.py pattern)
  source/
    rubric.md                       the human-readable rubric spec              (section 7)
    perturbation.yaml               8 scoring + 8 held-out starts               (section 10)
    feasibility.md                  reach classes, mechanism rigs, physics notes, items no body has passed yet
    reach.yaml                      the contacts to reach-check (section 6)
    rest_log/                       GENERATED by hgb taskcheck: frames 0 and last of a real null run (the fakes' start)
tests/test_rubric_<slug>.py         at the repo level, next to tests/test_rubric_tv_remote.py
hoigenbench/grasp/catalog.d/<name>.yaml       new catalog objects (merged by the catalog loader; schema: grasp/API.md s.1)
hoigenbench/sim/objects/<name>.py             new builders (auto-discovered; unique type names)
```

## 3. Adapting an ADL (write each adaptation down)

Keep two things:
- the ADL's **functional goal** (what is true at the end);
- its **main motor demand** (the interaction a person does: pour, twist, press, insert, wipe, fold).

Allowed:
- a different posture: a seated relocation at the drink_water table, or standing at a counter;
- scene layout and start poses;
- furniture heights within real ranges (section 4);
- a real product of the same class;
- rigid stand-ins where the deformable is not the point;
- shortening a long task to its core;
- the nearest supported material model.

Not allowed:
- glue or scripted object motion;
- emulated cutting with welds or hooks (cutting must come from stress-driven fracture of the material);
- a task that no longer needs real contact physics.

A task whose core cannot be simulated yet is still written. Either adapt it so that it keeps the core motor skill
under real physics, or give it status `pending_physics` (scene + text + rubric against the planned physics, with the
gap stated). Never fake it.

Write every adaptation in text.md "## Adaptations from the ADL" (what, why), as a numbered list. Example from
tv_remote: "Coffee table: the scene uses drink_water's 0.74 m table as the stand-in, so the body, chair and
calibrations carry over; a real coffee table is ~0.45 m high and farther away (not modelled)."

## 4. Scenes

### 4.1 task.yaml (seated template: drink_water's table and chair)

```yaml
# Benchmark scenario ADL-0xx (tasks/adl_library.csv row xx).
# Sources: source/rubric.md, source/feasibility.md, the builders' docstrings for every scene number.
id: <slug>
adl_id: ADL-0xx
title: <one line, the ADL's task name>
status: draft                 # draft | pending_physics | implemented
version: 1
posture: seated               # seated | standing | floor
tags: [seated, unimanual, ...]
text: text.md
rubric: rubric.py
sources: [../adl_library.csv, source/rubric.md, source/perturbation.yaml, source/feasibility.md]
subject: {set: smplx, version: v1_1, id: neutral}     # the stock SMPL-X neutral, betas 0 (healthy adult)
initial_pose: seated_hands_under_table
body: {preset: v3}
episode: {duration_s: 30, settle_s: 1.0, control_hz: 60, sim_dt: 0.002}   # duration: ~3x a person's time (source it)
physics: {noslip_iterations: 10}                      # contact v3 needs the noslip pass; particles also need iterations: 300
scene:
  furniture:
    - {name: table, type: table, params: {width: 1.2, depth: 0.8, height: 0.74, top_thickness: 0.03}}
    - {name: chair, type: chair, params: {seat_height: 0.40, seat_depth: 0.45, seat_width: 0.46, back: true}, pos: [0.0, -0.32, 0.0]}
  objects:
    - {name: glass, type: grasp_object, on_table: [0.13, 0.22], yaw_deg: 0, params: {catalog: drinking_glass}}
```

World frame (CONTRACT.md section 3):
- z up; +y away from the subject; +x to the subject's right;
- the origin is on the floor, under the midpoint of the table's near edge;
- `on_table: [x, y]` puts an object's base on the table top.

Seated body numbers (`hoigenbench/validation/seated_reach.py`):
- shoulder centres (+-0.158, -0.382, 1.007);
- thigh top 0.589 m;
- the knees 0.10 m past the table edge;
- drink_water's cup at [0.13, 0.22] is 0.64 m from the right shoulder.

Near-edge grasps at a seated table are out of reach: keep objects 0.15-0.30 m onto the table and inside ~0.65 m of
the shoulder.

### 4.2 Scene templates (`hoigenbench.taskkit.scenes`)

Each template returns the task.yaml block: posture, initial pose (+ args), body, physics, and the furniture.
`scenes.task_yaml(slug, adl_id, title, block, objects=[...])` writes a whole task.yaml from it.

| template | posture | furniture (builder) | heights (sources in the builders' docstrings) |
|---|---|---|---|
| `seated_table()` | seated | drink_water's table + chair (`table`, `chair`) | table 0.74 m, seat 0.40 m |
| `counter()` | standing | a kitchen counter with cabinet and toe kick (`counter`) | 0.91 m (36 in, NKBA via secondary sources), 0.61 m deep, toe kick 0.10 x 0.075 m |
| `sink(kind)` | standing / seated | counter + rectangular basin (`sink_counter`): `kitchen` 0.91, `vanity` 0.864 (ADA 606.3 max), `roll_under` 0.74 seated (open below, 0.12 m basin) | basin interior box in constants["sink"]["basin"] |
| `bed()` | standing | frame + RIGID mattress box (`bed`) | mattress top 0.55 m (chosen inside the 16-25 in range) |
| `floor()` | standing | none | objects at `pos: [x, y, 0]` |

Notes:
- **The counter or sink work surface is the entity `table`.** constants["table"] carries z_top and the polygon, so
  `on_table`, the rubric helpers and the skills' scene model work unchanged.
- **Standing body:** `body: {preset: v3, stance: standing}` (add `balance: v2` for the required-COP stance monitor),
  `initial_pose: standing`, `initial_pose_args: {feet_xy: [0.0, -0.30]}` (the heels 0.30 m behind the counter edge).
  Standing reach and balance studies: `hoigenbench/validation/standing.py`, `standing_tasks.py`. Measured: arms-down
  palm height ~0.75 m without a bend; ~0.55-0.6 m with a hip + knee bend, ~0.3 m ahead of the toes; arm-only counter
  reaches to 0.25 m, trunk reaches to 0.35 m, a sideways door pull of 20-28 N.
- A rigid stand-in (the mattress, a towel) is an adaptation: write it in text.md.

### 4.3 New objects and builders

- **A catalog object** is a free rigid body built from catalog parts: `type: grasp_object, params: {catalog: <name>}`.
  - A new object goes in a `hoigenbench/grasp/catalog.d/<name>.yaml`, with every dimension and mass sourced
    (`dims_refs`, `mass_refs`) or listed in `estimates`.
  - `hgb grasptest check` validates it, and `hgb grasptest --object <name> --family <fam>` benches its grasp.
- **A new builder** (a mechanism, a container with an interior, a fixture) is a new file
  `hoigenbench/sim/objects/<name>.py` with `@register("<type>")` (`hoigenbench/sim/objects/base.py`). scene.py imports
  every module in that folder automatically. Rules for the type name:
  - A type name that already exists is refused: the first registration wins, and the core builders come first.
  - A module that fails to import is skipped and recorded in `scene.IMPORT_ERRORS`. Use a unique type name (prefix it
    with your task, e.g. `pill_organizer`).
  - Follow remote.py / fixtures.py for mechanisms. The constants go under `constants["objects"][name]`:
    - `kind`, `entity`, and `parts` (the audit groups);
    - the joint, with its units;
    - every sourced number, cited.

    Per-frame mechanism state goes to the log through `Hook.extra()` as `extra/<name>_<key>` (e.g. `remote_presses`,
    `<drawer>_q`). The rubric re-checks it; it never trusts it alone.
- **Object-owned actuators** (adhesive patches only; the audit checks them): set
  `parts.actuator = '<general name="<obj>_adh_<k>" body="<obj>_adh_<k>" gainprm="0" biastype="affine" biasprm="F 0 0"
  .../>'` and `parts.actuator_ctrl = {"<obj>_adh_<k>": 0.0}` on the ObjectParts your builder returns.
  - scene.py appends them after the body's actuators.
  - They are never in the action vector: env.step drives the first `body_nu(model)` actuators only.
  - Their ctrl is the declared constant.
  - Declare the sourced spec in `constants["objects"][obj]["adhesion"]` (skills/audit.py `adhesion_verdict`).
- **Fixtures** (`hoigenbench/sim/objects/fixtures.py`) are a drawer, a cabinet_door, a lever (door | faucet) and a
  knob. Their constants give the joint, `handle_pose0`, and `extra/<name>_q`.
- **Cloth, films and cuttable material** use MuJoCo 4 flex (`hoigenbench/taskkit/cloth.py`, the cloth builders in
  `hoigenbench/sim/objects/`) and the shared stress-driven fracture hook; see the cloth tasks (fold_towel,
  hang_hand_towel) and the cutting tasks (slice_tomato, trim_leaves) for patterns.

## 5. text.md

Required sections, in this order (taskcheck checks the headings, their order, and that the last two are numbered lists):

```markdown
## Scene
<what is where, in the person's words: furniture, objects, their state (closed, full, off), which hand is nearer>

## Motion and interaction
<the whole action in order, drink_water / tv_remote style: which hand, the grasp (named as a person would: "a power
grasp: the remote along the palm, fingers around its sides and underside, the thumb on its top face"), each phase,
the end state, what the idle hand does, the return>

## Adaptations from the ADL
1. <what changed from tasks/adl_library.csv ADL-0xx> - <why> (class: posture | layout | stand-in | shortened | material)

## Ambiguities and readings
1. **<word or phrase>**: <the reading this rubric uses> (<why; what a person commonly does>).
```

Write the text the rubric scores against. Rules:
- If an item needs a word, the word is in the text ("once", "buttons facing up", "returns to its original position").
- Do not demand an in-hand regrasp without saying how.
- Describe what a person commonly does. A manner the text does not state cannot be required later (the change rule,
  case b).

## 6. Feasibility (source/feasibility.md)

1. **Reach.** List every contact the text implies. For each, give the hand, the kind
   (`power | hook | pinch | press | palm`), the world point, the palm normal, and the handle axis or finger
   direction. Classify it with `hoigenbench/validation/seated_reach.py`:

   | class | meaning |
   |---|---|
   | A | arm only |
   | B | moderate lean: flexion <= 20 deg, rotation <= 15 deg, side bend <= 10 deg |
   | C | a larger lean |
   | C* | only at the joint margins |
   | D | unreachable |

   Put the contacts in `source/reach.yaml`. taskcheck classifies them for seated tasks
   (`hoigenbench/taskkit/reach.py`, ~1-3 min) and writes `results/authoring/taskcheck/<slug>_reach.json`. The format
   is in reach.py's docstring and `tasks/_template/source/reach.yaml`:

   ```yaml
   contacts:
     - {cid: grasp_glass_start, side: R, kind: power, p: [0.13, 0.22, 0.78], n: [0, 1, 0], t: [0, 0, 1], r: 0.032}
     - {cid: far_shelf, side: R, kind: pinch, p: [...], n: [...], f: [...], decided: "class C accepted: ..."}
   boxes: [{name: shelf, lo: [x, y, z], hi: [x, y, z]}]     # keep-outs beyond the task's table / counter / sink / bed
   ```

   A required contact in class C or D needs an explicit choice: change the scene, the reading of the text, or the
   rubric. Record the decision in the contact's `decided:` field.

   Standing tasks: taskcheck skips the reach check. Use the standing reach maps
   (`hoigenbench/validation/standing_tasks.py`) and cite them in feasibility.md.
2. **Mechanism rig** per articulated or event-producing object. Examples:
   - tv_remote's button rig: a 1 N touch does not click; 2.5-7 N presses click once; the remote's own weight never
     does;
   - a drawer opens at the sourced force;
   - a lid latches.
3. **Physics notes.** Write down:
   - what the simulator cannot do yet, and the stand-in;
   - which items no body has passed yet (tv_remote's feasibility notes are the model).

## 7. source/rubric.md: the template

Copy the structure of `tasks/tv_remote/source/rubric.md`. Its sections are:

0. **Primitives**
   - what is logged: entities, extra/* keys;
   - the scene constants used;
   - derived signals;
   - grasp predicates;
   - **events** (a table: ID, event, definition; each the first frame meeting it, undetected = infinity).
1. **Motion** (a table: ID, points, requirement quoted from the text, check -> score).
2. **Contact** (same table).
3. **Manipulation** (same table).
4. **Gating and anti-exploit** (below).
5. **Thresholds and their status** (a table: threshold, value, status, basis).
6. **Assumptions from ambiguous text**, numbered: the same list as text.md "Ambiguities and readings".
7. **Lessons applied**, and the fakes.
8. **Feasibility status**: the items nobody can pass yet, and why.

### 7.1 Point split and item kinds

The default split is **Motion 25 + Contact 30 + Manipulation 45**. Change it only with a reason written in rubric.md.

| kind | what it scores | typical items (tv_remote ids) | gate / multiplier |
|---|---|---|---|
| **Events** | the phases, as frames | E1 hand up, E2 grasp held 0.2 s, E3 lifted, ..., E9 hand home | (not items) |
| **Order** | phases in the stated order | M1: fraction of precedence constraints that hold | none |
| **Posture** | stays seated / standing | M2: pelvis on the seat >= 98 %, displacement <= 10 cm | `multiplier="progress"` |
| **Contact predicates** | the grasp the text names | C1: the slab grip at E2 and over [lift, set-down] | none (scored when it happens) |
| **Outcomes** | the ADL's success criterion and end state | X3 TV on (the biggest item), X5 set down buttons up, X6 end state | X3 binary; X4-X6 gated on what they presuppose |
| **Manner** | how: finger, force, steadiness, path, time | C2 thumb, C4 press force band, M3 steady aim, M5 time band, M6 path ratio | never gate the chain; gated only on the action having happened (C3/C4: E5) |
| **Hygiene** | plausibility and allowed contacts | M7 joint limits / penetration / speed / LDLJ; C5 only-allowed-contacts time | `multiplier="progress"` so doing nothing earns 0 |
| **Idle hand / return** | "the left hand stays on the lap", "returns" | M4 (gate E3), M8 (gate E8) | gated, so doing nothing earns 0 |

### 7.2 Gating and anti-exploit (section 4 of rubric.md): the checklist

- **Doing nothing scores <= 2.** Hygiene items take `multiplier="progress"`. Idle-hand, return and end-state items are
  gated on an event that doing nothing cannot fire.
- **Every event is gated on the action it names.** Examples:
  - "lifted" needs the grasp (a knocked, slid or flicked object never lifts *in a grasp*);
  - "pressed" needs the named hand on the button, with the object held and lifted (pressing against the table, the
    thigh, or with the other hand never counts);
  - "seated" or "inserted" needs the motion that seats it (in drink_water, a cap carried past the bottle once fired
    "seated");
  - "poured" needs the source tilted by the hand and the particles leaving its mouth (a spill with the cap on is not
    a pour).
- **Mechanism state is re-checked, not trusted.** tv_remote's E6 needs the logged `tv_on` to rise at a press that the
  rubric itself finds valid and aimed (pointing recomputed from the logged poses). A broken mechanism or a tampered log
  earns nothing.
- **Mashing and repetition** cost the count item and any "stays" item (tv_remote C3 and X4).
- **Chains are chosen, not inherited.** The success criterion may be a cliff, and the items that mean something only
  after it may hang on it. Everything else stands alone:
  - tv_remote's set-down (E7) is searched after the last valid press, *or* after the lift when there is no press;
  - a run with no press still earns ~55.
- **Manner items never gate the chain.** An index-finger press still turns the TV on (X3 full; C2 gives 0.25).
- **Then run the recurring-holes checklist (section 14).**

### 7.3 Threshold labels (section 5 of rubric.md)

Every number in rubric.py gets one label:

| label | meaning |
|---|---|
| **calibrated** | fitted to people's data for this measure |
| **derived** | computed from sourced human or product data |
| **chosen** | our decision, no data |
| **placeholder** | to be replaced |
| **estimate** | a scene number without a source |

Mark each source V (opened, number seen), V-cit (seen in a secondary source) or U (unverified). Quote the table, the
figure and the page.

The rubric.py comment carries the same label, so taskcheck can lint it:
- every UPPER_CASE numeric constant needs one of the label words, or "as drink_water / tv_remote" or "CHOICE" in its
  trailing comment;
- an indented `#` line below continues the comment;
- a comment starting with "..." inherits the label of the constant above;
- unit conversions (`DEG = np.pi / 180`) are exempt.

Example from tv_remote:

```python
FORCE_FULL, FORCE_ZERO = 8.0, 20.0     # derived (full: 1.8 N x 2.5-3.9 Armstrong 1994, <= 4.4x Jindrich 2004) / chosen
TIME_FULL, TIME_ZERO = 10.0, 20.0      # derived (Alt Murphy 2006 drinking task 6.84 +- 1.00 s: mean + 3 SD) / chosen
HOME_M, HOME_ANG = 0.05, 30 * DEG      # chosen (as drink_water)
LDLJ_MIN, LDLJ_CUTOFF_HZ = -9.0, 8.0   # placeholder (as drink_water CHOICE 7)
```

### 7.4 Time and force bands

- **Time:** one band per task, or per phase:
  - full credit up to about the mean + 3 SD of the closest timed human sequence, 0 at about twice that;
  - tv_remote M5: full <= 10 s from Alt Murphy et al. 2006, 6.84 +- 1.00 s, then chosen 20 s;
  - do not lengthen the episode to fit a slow plan.
- **Force:**
  - a cap on every deliberate force the text implies: a press, a push, a twist torque, a grip;
  - tv_remote C4: full <= 8 N, 0 at 20 N;
  - support forces where crushing is possible: the palm on the table at 20-35 N cost drink_water nothing, and it
    should have.
- **Grip:** `K.grip_load` / `K.check_grip_band` compute the grip / load ratio as the SUM of the hand's normal forces
  / m|a - g|. Its human band is **4.5-6.2 (derived**: two-digit GF/LF 2.25-3.1, Flanagan & Wing 1997,
  Ebner-Karestinos 2016, x 2 digits); the floor is ~1.0-1.25 (1 / mu), crushing starts at 3 x 6.2 = 18.6. Typical
  bands: (1.0, 4.5, 6.2, 18.6) or (2.0, 4.5, 6.2, 12.0), with the zero-points labelled chosen. Not rated under
  0.1 kg (a minimum grip dominates). A rim cantilever (a plate held by its edge) needs more: m g (2r/a - 1); derive
  its band. A grasp that holds by crushing is a manner loss, not a fail of the outcome.

### 7.5 The ambiguity list (section 6 of rubric.md)

Number every reading. tv_remote had 10: which hand; which grasp; who presses; what "point at" means; one press or
until it turns on; pressed while lifted; where the remote ends up; "original position"; what "turns on" means; the
coffee table stand-in.

Write each as: the phrase; the reading; why (what people commonly do); what the rubric does with the alternatives.

## 8. rubric.py: patterns from tv_remote

The engine (`hoigenbench/rubric/engine.py`):
- **`Item(id, category, part, requirement, pts, check, multiplier=None | "progress", gate=None, gate_label=None)`**.
  - `check(ctx) -> ItemResult(score 0..1, evidence, note)`;
  - a check that raises scores 0, with the error in its note.
- **`Event(id, name, detect, definition)`**: `detect(ctx)` returns a frame, or None for undetected (infinity).
  Detection is lazy and memoised, so events may depend on each other.
- **`Rubric(task, title, items, events)`** validates that the points sum to 100, that ids are unique, and that
  categories are known.
- **`ctx`:**
  - `ctx.log`, `ctx.C` (constants), `ctx.T`, `ctx.hz`, `ctx.t`;
  - `ctx.ct` (ContactTable: `c(a, b)` cleaned episodes at > 0.5 N; `force`; `point`; `pairs`);
  - `ctx.event(id)`, `ctx.window(a, b)`, `ctx.item(id)` (ungated result), `ctx.memo(key, fn)`, `ctx.fmt_t(f)`.
- **Shared modules:**
  - `basics`: ramp, first_held, stationary, onset, clean_episodes;
  - `signals`: quaternions, tilt, to_local, straightness, polygons;
  - `anatomy` (`SOMA.hand("R")`: palm, fingers, distal, links);
  - `grasp` (cyl, tripod);
  - `containers` (interior tests, fill);
  - `strokes`;
  - `hygiene`: joint limits, penetration, self-penetration, speed, LDLJ.

**Scene constants, read once, memoised** (never hard-code a scene number in the rubric):

```python
class Scene:
    def __init__(self, C: dict):
        tab = C["table"]
        self.z_T = float(tab["z_top"])
        self.poly = np.asarray(tab["polygon"], dtype=np.float64)
        obj = C["objects"]
        rname = next(k for k, v in obj.items() if v.get("kind") == "remote")
        self.remote = rname
        self.e_button = obj[rname]["button"]["entity"]

def sc(ctx) -> Scene:
    return ctx.memo("scene", lambda: Scene(ctx.C))
```

**Object-furniture contacts use 0.01 N**, not 0.5 N (a light object resting on the table loads it with less than
0.5 N):

```python
OBJ_TOUCH_N = 0.01
def on_table(ctx):
    s = sc(ctx)
    return ctx.memo("on_table", lambda: ctx.ct.c(s.e_remote, s.table, threshold=OBJ_TOUCH_N)
                                        | ctx.ct.c(s.e_button, s.table, threshold=OBJ_TOUCH_N))
```

**Events gated on the action they name** (E3 needs the grip, E4 needs E3, E8 comes after E7):

```python
def e3(ctx):
    s = sc(ctx)
    ok = ~on_table(ctx) & (pose(ctx, s.remote)[0][:, 2] >= s.z_T + LIFT_M) & slab_grip(ctx)["holds"]
    return B.first_true(ok, ctx.event("E2"))

def e8(ctx):
    return B.first_held(~ctx.ct.c(RH.links, rem_parts(ctx)), ctx.hz, HOLD_S, B.after(ctx.event("E7")))
```

**A press re-checked from the log** (who touched the button in the 0.15 s before the closure; only right-hand links;
the remote lifted and held). See `presses()` in tasks/tv_remote/rubric.py: copy it for any button, switch or trigger.

**Gates with labels** (doing nothing cannot pass them):

```python
def gate_e8(ctx):
    return ctx.event("E8") is not None, "E8 (remote released) not detected"

Item("M8", "motion", "R hand", "The right hand \"returns to its original position\"", 2, check_m8,
     gate=gate_e8, gate_label="E8"),
```

**Hygiene items take the progress multiplier:**

```python
Item("M7", "motion", "Body", "Physically plausible human motion", 4, check_m7, multiplier="progress"),
Item("C5", "contact", "All links", "Only the right hand touches the remote, and nothing else is touched", 5,
     check_c5, multiplier="progress"),
```

**Notes are sentences a reviewer can read without the code.** Every item returns a note, even at full score; tests
assert it. Example:

> "Peak right-hand force on the button around the press: 25.3 N (full credit <= 8 N, people press keys with 2.5-4x
> the 1.8 N actuation force; 0 at 20 N)."

**Allowed contacts (C5)** list what may touch what. Everything else adds to the violation time:
- the acting hand's links may touch the object and the table *top* (contact normal up);
- the forearms may touch the table top;
- the pelvis and legs may touch the chair and the floor;
- the torso may touch the chair.

See `c5_violations()` in tasks/tv_remote/rubric.py. With the kit this is one call with an `allowed` dict (below).

**Speed:** a 2-minute log must evaluate in under 20 s (tv_remote test). Memoise every per-frame signal with
`ctx.memo`, and never loop over frames in Python where numpy will do.

### 8.1 The same with the kit (`from hoigenbench.taskkit import rubric as K`)

`tasks/_template/rubric.py` is the complete example. Most of a rubric is configuration:

```python
GLASS = "glass"
HOLD_S = 0.2                  # chosen (as drink_water / tv_remote): a grasp held >= 0.2 s
REGION = K.Region(kind="polygon", polygon=PLACEMAT, z=PLACE_Z, name="placemat")
ALLOWED = {**K.ALLOWED_SEATED, "R_hand": [GLASS, "table:top"]}

EVENTS = [
    Event("E2", "R grasps glass", K.ev(lambda c: K.grasped_by(c, "R", GLASS).holds, hold_s=HOLD_S), "..."),
    Event("E3", "Glass lifted", K.ev(lambda c: K.held_lifted(c, "R", GLASS, 0.03).holds, after="E2"), "..."),
    Event("E4", "On the placemat", K.ev(lambda c: K.placed(c, GLASS, REGION, upright_deg=15, support="table"),
                                        after="E3"), "..."),
    Event("E5", "Released", lambda c: K.released(c, "R", GLASS, c.event("E4")), "..."),
    Event("E6", "R hand home", K.ev(lambda c: K.home_mask(c, "R"), after="E5"), "..."),
]
ITEMS = [
    Item("M1", "motion", "Body", "Phases in order", 6, K.check_order([("E1", "<", "E2"), ("E2", "<", "E3"), ...])),
    Item("M2", "motion", "Pelvis", "Stays seated", 2, K.check_seated(), multiplier="progress"),
    Item("M3", "motion", "L hand", "\"The left hand stays on the lap\"", 3, K.check_idle_hand("L"),
         gate=K.gate_event("E3", "glass lifted"), gate_label="E3"),
    Item("M4", "motion", "Body", "Person-like time", 3, K.check_time_band(("onset", "R", "E2"), "E6", 10.0, 20.0)),
    Item("M6", "motion", "Body", "Plausible motion", 5, K.check_plausibility([GLASS], reach=("R", ("onset", "E2"), "E2")),
         multiplier="progress"),
    Item("C1", "contact", "R hand", "Grasped until set down", 8, K.check_predicate(grasp, "E3", "E4", at="E2")),
    Item("C2", "contact", "R hand", "Person-like grip force", 5, K.check_grip_band("R", GLASS, GRIP_BAND)),
    Item("C3", "contact", "All links", "Nothing else touched", 6, K.check_allowed_contacts(ALLOWED),
         multiplier="progress"),
    Item("C5", "contact", "Glass", "Set down gently", 4, K.check_force_cap(GLASS, "table", "E4", 10.0, 30.0)),
    Item("X2", "manipulation", "Glass", "Upright on the placemat", 15, K.check_event("E4", "On the placemat at {t}.",
                                                                                     "Never placed (E4).")),
    ...
]
```

What the primitives mean (docstrings in hoigenbench/taskkit/rubric.py):

| primitive | definition (defaults labelled in the module) |
|---|---|
| `grasped_by(side, obj, min_fingers=2, opposer="thumb")` | the opposer (thumb / palm / either) and >= 2 long fingers touch the object, and the opposer's contact normal is >= 90 deg from the fingers' mean normal. Contacts are cleaned episodes > 0.5 N. A one-sided push fails it; any real grasp shape passes it (manner goes in a separate item) |
| `lifted(obj, dz=0.03)` | >= dz over its start height and touching no support (furniture + floor) at > 0.01 N |
| `held_lifted(side, obj, dz)` | grasped_by & lifted & no other body link touching |
| `Region` / `in_region` / `placed(obj, region, upright_deg, support, hands_off)` | goal tests: polygon + z, or a box in another object's frame (inside a bin); stationary is forward-looking 0.5 s |
| `opened(name, q_open)` / `closed(name, tol)` / `joint_q(name)` | fixtures' extra/<name>_q against q_closed from the constants |
| `presses(obj, side, require=...)` | tv_remote's press re-check, generic: who touched the button in the 0.15 s before each closure, valid = `side`'s hand alone + require(ctx)[frame] |
| `poured(src, dst)` | the fraction of particles in src / dst interiors per frame (gate the pour on the action yourself: src held and tilted) |
| `released(side, obj, after)`, `home_mask(side)`, `onset(side)` | as tv_remote E8 / E9 / M6 |
| `allowed_contact_violations(allowed)` | body-vs-nonbody contacts not in `allowed` ({group or link: [entity, "entity:top"]}); groups R_hand, L_hand, hands, forearms, R_arm, pelvis, torso, head, legs, feet |
| `stance()`, `check_stance()`, `peak_body_force()` | standing body: extra/stance_margin / stance_lost / stance_loads |
| `grip_load(side, obj)` | the sum of hand normal forces / m\|a - g\| over held-up frames, median (dynamic) |

Check factories return `check(ctx) -> ItemResult` with a sentence note:
- `check_order`, `check_seated`, `check_standing`, `check_event`, `check_predicate`, `check_idle_hand`, `check_home`;
- `check_time_band`, `check_path_ratio`, `check_force_cap`, `check_allowed_contacts`, `check_plausibility`;
- `check_smoothness`, `check_joint_margin`, `check_grip_band`, `check_count`, `check_end_state`.

Write task-specific checks as plain functions next to them; the template's `check_no_push` and `check_carry` are
examples.

Every carry / "stays in the hand" check uses `K.carry_touch_frac(ctx, obj, a, b)` (or the same rule): it drops the
trailing touch run, so a carry's own touchdown never counts against it. The object touches the table before it is
still, and the "placed" event waits for stillness.

## 9. Fake-log tests (tests/test_rubric_<slug>.py)

Fake logs are `hoigenbench.log.Log` objects built without the simulator. `hoigenbench.taskkit.fakes` starts from the
task's REAL rest frame, `tasks/<slug>/source/rest_log` (written by `hgb taskcheck <slug>`). The fakes therefore have the
real entity names, link names, constants and resting contacts.

- `F.null_log(F.rest_log(slug), duration_s)` is do-nothing: automatic for every task.
- `fl = F.FakeLog(rest, duration_s)` is the script API:

| call | does |
|---|---|
| `fl.reach(side, obj, t0, t1, style=None)` | the palm to an automatic grip pose on obj (one smooth arc); returns the layout. Styles `wrap` / `pinch` / `slab` / `handle`, chosen from the constants when None; `fl.layout(...)` to inspect or edit the contact points |
| `fl.grasp(side, obj, t_close, t_open, lay, force)` | contact records for the layout's links (points on the object's box, normals into it); the hand rides with the object over the hold and stays at its release pose until the next scripted move |
| `fl.move(obj, [(t, pos, quat), ...], support_after="table", arc=0.1)` | object keyframes (min-jerk; `arc` = one smooth lift-carry-lower); it rests on `support_after` afterwards (resting contacts carried in its frame) |
| `fl.place_at(obj, t0, t1, pos)`, `fl.home(side, t0, t1)`, `fl.hand_track(side, keys, arc)` | shortcuts |
| `fl.press(obj, link, t)` / `fl.press_frames(obj)` | button depth pulse + `<obj>_button_closed` / `<obj>_presses` from constants button S2 / release |
| `fl.actuate(fixture, [(t, q), ...])` | extra/<name>_q and the handle frame (fixtures.handle_pose_at) |
| `fl.pour(src, dst, t0, t1, frac, spill)` | particles from src into dst's interior (particle tasks) |
| `fl.set_extra(key, values)`, `fl.touch(link, obj, t0, t1, local)`, `fl.contact(a, b, frames, points, normals)` | anything else |
| `fl.slide(side, obj, t0, t1, dxy)`, `fl.knock_over(obj, t0, t1)`, `fl.flick(side, obj, t)` | exploit transforms |

A kit-scripted tv_remote success (reach, slab grasp, lift, aim, thumb press, TV on, set down, home: ~15 lines) scores
100 on tv_remote's real rest frame. The generator is not tied to one task. Cloth tasks use
`hoigenbench.taskkit.cloth_fakes`.

**tasks/<slug>/fakes.py** keeps two things:
- `success_log(**kw)`: the scripted ideal, with keyword switches for every fake;
- `EXPLOITS = {name: spec}`, which taskcheck and the tests both run.

Spec keys:
- `kw` (the switches) or `log` (a callable);
- `no_events` / `events` (must not / must fire);
- `zero` (items at 0 points), `gated`;
- `max_total` / `min_total`;
- `lost_only` (`{item: points}` or a list: exactly these are lost against the success log, changes < 0.1 point
  ignored);
- `note` (`{item: "text in its note"}`);
- `why` (what it imitates).

**tests/test_rubric_<slug>.py** is then a few lines (`tests/test_taskkit_template.py` is the example):

```python
import pytest
from hoigenbench.taskkit.testing import TaskTests
T = TaskTests("<slug>")

def test_structure():   T.structure(split={"motion": 25, "contact": 30, "manipulation": 45}, n_events=6,
                                    gated={...}, progress={...})
def test_do_nothing():  T.do_nothing()
def test_success():     T.success()
@pytest.mark.parametrize("name", T.exploit_names())
def test_exploit(name): T.exploit(name)
def test_fast():        T.fast()          # success_log(duration_s=121) evaluates in < 20 s
```

Required coverage (tv_remote and the template have all of it):
1. Structure: the points sum to 100, with the category split; gated and multiplied items pinned.
2. Doing nothing: total <= 2, progress 0.
3. Synthetic success: total >= 95, progress 1, every item has a note, the events in order.
4. **One fake per event.** Each fake imitates the event without the action. It must not fire that event, and the item
   named after it must score 0. The standard fakes (adapt them to the task):

   | fake | what it does | must not fire / must lose |
   |---|---|---|
   | push instead of grasp | `fl.slide`: the palm slides the object across the table | grasp, lift, everything chained on them |
   | the other hand | `success_log(side="L")` | the action event; the idle-hand item; allowed contacts |
   | carried past | the object passes the goal region and is set down elsewhere | "placed" / "seated" |
   | knocked over | `fl.knock_over` after the placement | the end state |
   | held without the action | the grasp is held, the turn / press / pour / lift never happens | the action items |
   | mechanism faked | the logged state changes without a valid action (tv_remote `force_tv_on`) | the outcome |
   | mashing | the action repeated n times | the count item and the "stays" item |
   | flicked / thrown | `fl.flick` | lift-in-grasp |
   | never lifted | the action done with the object on its support | the lift and anything gated on it |
   | slow | `slow=3` | only the time band (`lost_only: ["M4"]`) |
   | no return | the hand stays where it released | the home / return items |
5. Targeted manner failures lose exactly their own item (`lost_only`). This is the proof that manner does not leak
   into the chain.
6. Speed: a 2-minute fake log evaluates in under 20 s.

## 10. Perturbation file (source/perturbation.yaml)

Copy tasks/_template/source/perturbation.yaml (or tv_remote's):
- an `official` start (task.yaml's);
- `ranges`, argued in the header comment (tv_remote +-3 cm, +-20 deg yaw; drink_water +-2 cm);
- 8 `scoring` and 8 `held_out` starts as **fixed numbers** drawn once with a named seed (say which), not seeds;
- what moves (usually the task's free objects; furniture and the body never move).

`hoigenbench.taskkit.perturb.overrides(slug, start_id)` reads three start forms:
- `{id, moves: {<object>: {dx, dy, dyaw_deg}}}`;
- the single-object `{id, dx, dy, dyaw_deg}`, which moves the top-level `object:` (else the first object);
- drink_water's `{id, <object>: [dx, dy(, dyaw_deg)]}`.

It also accepts `tuning:` as an alias of `scoring:`. A task's own `perturb.py` with `overrides(start_id)` wins
(tv_remote has one). `perturb.validate(slug)` lists problems; taskcheck runs it. `reference/run_ref.py --start <id>`
runs a plan from a perturbed start.

The official score is the fixed start. Next to it, report the perturbed mean and minimum over the 8 scoring starts,
and the held-out starts for anyone who tunes on the 8. Quote rates with Wilson 95 % intervals.

## 11. `hgb taskcheck <slug>`

One command; READY means the task is complete. The code is `hoigenbench/taskkit/check.py`. The report goes to stdout
and to `results/authoring/taskcheck/<slug>.json`.

| check | what passes |
|---|---|
| files | task.yaml (id = folder; adl_id, title, status, posture, body preset v3, SMPL-X subject), text.md, rubric.py, source/{rubric.md, perturbation.yaml, feasibility.md}, the test file |
| text.md | the four headings, in order, non-empty; adaptations and readings numbered |
| thresholds | the label lint above |
| catalog | every `grasp_object` `params.catalog` resolves (catalog.yaml + catalog.d); entry problems listed |
| builders | every scene type registered; scene.IMPORT_ERRORS and refused re-registrations reported |
| rubric | build_rubric() loads; the split, gated and x-progress items listed |
| scene builds | Env builds and runs a 2 s null episode (+ settle) without error |
| audit | `skills/audit.audit_run` after `env.reset()`: no violation |
| objects rest | every logged object drifts < 2 mm and turns < 2 deg over the null run |
| real null run | the real null episode scores <= 2 |
| rest log | written on the first run (or with --write-rest): source/rest_log for the fakes |
| do-nothing | the automatic null fake log over the episode's duration scores <= 2 |
| success / exploits | fakes.success_log() >= 95; every EXPLOITS entry meets its expectations |
| perturbation | perturb.validate: 8 scoring, >= 8 held-out, valid overrides (with `--starts`: each start builds, audits clean and rests) |
| reach | seated tasks: every required contact of source/reach.yaml is class A / B, or has a `decided:` |
| rubric tests | pytest of the test file passes |

Options:
- `--no-sim`: the static and fake-log checks only, in seconds.
- `--write-rest`: refresh the rest log after a scene change. **Re-run it whenever task.yaml's scene changes.**
- `--starts`: the 16 starts, ~20 s each.
- `--core`: drink_water / tv_remote scene XML sha256 still pinned. Use it after adding a builder module.
- `--no-tests`.
- `--qa`: read-only, never writes into the task folder (for reviewing another author's task).

## 12. Changing an item later (the change rule)

An item may be changed when it is shown too restrictive:
- (a) it is infeasible for this body (a reach check or a rig shows it);
- (b) it prescribes a manner the ADL text does not ask for, and people commonly do otherwise;
- (c) it rests on an unsourced threshold that excludes normal human behaviour.

**Never because the current policy fails it.** A rubric should not be changed by whoever owns the controller it
grades.

Each change is a numbered CHOICE in that task's rubric.md, with the old rule, the new rule and the evidence; the tests
are updated, the stored runs re-scored, and the task's `version` in task.yaml bumped.

## 13. Pitfalls already paid for

- **Exact counts the body cannot make.** drink_water first demanded exactly 3 unscrew strokes, i.e. 130 deg of cap per
  stroke, which a seated body cannot give. It became 3-5 strokes. Check feasibility before writing the count.
- **Thresholds above the body's window.** The re-screw stroke threshold of 45 deg sat above the seated body's 24-38
  deg window, and it was found late. Reach-check every manner threshold too.
- **A predicate tied to one grasp shape.** The `cyl` palm rule was fragile, and tv_remote's slab grip does not require
  the palm. Ask for the contacts the function needs (an opposition across the object), not one hand shape.
- **A light object on the table loads it with < 0.5 N.** Use `OBJ_TOUCH_N = 0.01` for object-object and
  object-furniture contacts.
- **The logged state is sampled at 60 Hz, the mechanism decides at 2 ms.** Allow for it, as tv_remote does with a +2
  deg tolerance on the re-check.
- **Particle tasks** need `iterations: 300` (drink_water's task.yaml header explains why). Interior and fill tests are
  in `hoigenbench/rubric/containers.py`.
- **One start is not a benchmark.** Moving drink_water's bottle by <= 1 cm once changed the same plan's score from
  0.5 to 79.
- **Angle units: radians everywhere.** scene.py compiles with `angle="radian"`, so object builders write every joint
  range and `euler` in radians (`math.radians(x_deg)`; orient cylinders by `zaxis`, not `euler="0 90 0"`), and every
  hand-built rig XML declares `<compiler angle="radian" autolimits="true"/>`. MuJoCo's default is degrees: a rig
  without it reads a builder's radian range as degrees, and a builder that writes degrees gets them as radians in the
  task (a 120 deg lid stop became 120 rad).
- **Starts after a shared builder changes.** A `--starts` run is valid only for the builder files of that moment
  (`hoigenbench/sim/objects/fixtures.py`, `grasp_object.py` and the other shared modules). Re-run it after they change.
- **A cliff after an event that waits for a later one.** An item that scores only after E(k+1) loses everything when
  E(k+1) is missed by a hair. Prefer a ramp, or gate on E(k) only.
- **Each force threshold against the body's capability** as well as the person's need. A 48 N fridge breakaway is
  above the standing body's validated pull: say so in feasibility.md.
- **The capture range of every snap, fit or insertion.** A lid whose fingers meet a sharp bead without a lead-in snaps
  only when placed within < 1 mm of centre, so every item gated on the snap is near-infeasible for a hand that places
  within a few mm. Rig the mechanism at 1 / 2 / 3 / 4 mm off-centre and a few degrees of tilt, give it a lead-in (a
  30-45 deg chamfer, as real snap fits have) until it captures >= 3 mm, and state the range in feasibility.md.
- **Spill / waste shares: a denominator the policy can inflate.** "Spilled / water released" falls when the faucet is
  left running into the basin; use the water the person handled (in the vessel at the end + spilled), or a fixed
  full amount.

## 14. Recurring holes: check before calling a task ready

Each hole below was found in one or more tasks. Write a fake for each one that applies to your task, put it in
EXPLOITS, and say in rubric.md section 4 which item closes it.

| # | hole | how it shows up | the fake that finds it | the fix | found in |
|---|---|---|---|---|---|
| 1 | **An item is gated only on a touch or grasp event**, so it pays without the action it names | end-state items ("stays where it was", "not moved"), force or manner items, or an event "held once" that pays after a brief grasp followed by the action done another way | touch the object for 0.2 s and leave; or grasp it for 0.3 s, then do the action with an open palm or the forearm | gate each item on the action itself: the set-down, a travel of the object while held (close_curtains: >= 70 % of the travel while held), the lid moved by the hand | push_in_chair, wipe_spill, set_place_setting, close_curtains, milk_to_fridge |
| 2 | **A force item sums contact-force magnitudes**, so grip squeeze counts as push or pull force | `K.force` and `ContactTable.force` return the SUM of normal-force magnitudes. Two fingers squeezing a handle at 20 N each read 40 N, while the net force on the handle is 0 | the success log with an extra opposing pair of 10-20 N records on the handle or door (no net change) | judge the NET force vector: sum over contact records of force x normal (`ct.outward_normal`), then take the component along the motion or the mechanism axis. Keep magnitude sums for grip and crush checks only | milk_to_fridge, produce_to_crisper, push_in_chair, open_sliding_door |
| 3 | **A sum of absolute per-frame increments**, so wiggling, rocking or noise counts | rotation, stroke or path counts built from sum(abs(diff(x))), or from the positive increments only, grow with a back-and-forth motion of zero net progress, and with logging noise | a +-20-35 deg wiggle at ~2.5 Hz over the action window; Gaussian noise of 0.2 deg (or 1 mm) per frame | count NET progress: the growth of the running maximum of the signed, unwrapped angle, or drink_water's per-stroke reversal rule. Low-pass the signal before counting | sharpen_pencil (91.0 -> 64.1 after the fix), peel_carrot (rocking = 2824 deg) |
| 4 | **"Release" is taken as the last body contact before an event**, so a tap after the landing cancels a drop | an item that judges the release height, speed or placement from the last frame the hand touched the object | the success log, plus a 0.1 s fingertip tap on the object after it lands | define the release as the end of the GRASP (the last frame `K.grasped_by` holds), or the first frame from which the hand stays off for >= `HOLD_S` (`K.released`); ignore touches after the object is still | toys_in_lidded_bin, microwave_leftovers, pack_lunch_bag, pack_handbag |
| 5 | **An outcome event is gated on the hand or grasp manner** (rule 5) | the door closed with the forearm, a pan handle nudged with an open hand, a lid released from the rim: the outcome happened, but the event chain needs a grasp first, so every later item is lost | the success log with the outcome done by another body part or another hand shape | the outcome needs only the mechanism state plus "moved by the body" (any body contact); score the manner in a separate item that never gates. Exception: the ADL text itself names the grasp. Which hand: section 14.1 | microwave_leftovers, burner_off_pot, toys_in_lidded_bin |
| 6 | **Perturbed starts interpenetrate**, so objects jump or fall at reset | two moved objects overlap after the moves, or an object sinks into its support | compute the pairwise surface gaps of every start from the ranges BEFORE running the starts; then `hgb taskcheck <slug> --starts` | draw the starts with a minimum gap (>= 5 mm, chosen) and reject the overlapping draws; shrink the ranges if needed | produce_to_crisper, peel_carrot |
| 7 | **The goal is reached by an object that nobody carries** | a toss, a roll, or a log in which the object moves with no body contact still scores the placement | the success log with the hand released 10 cm above the support and the object flying into the goal; the object moved with every body contact removed | require the object to be held (or touched by the body) within a short window before it enters the goal region, and that it arrives slowly enough to count as set down | produce_to_crisper, milk_to_fridge |
| 8 | **Free points with nothing done** | items about the end state of objects the task never moved (a placemat, a pan, a door) pay as soon as some other event fires | the success log with the task's main object untouched | gate each end-state item on the event that moves its object | burner_off_pot, open_sliding_door, produce_to_crisper |
| 9 | **An end state is read with the hand still doing the job** | a "hangs on the hook", "stands in the rack" or "stays in" item read at the last frame passes while a hand still holds the object in the goal pose | the success log with the hand never letting go (the release and the return removed) | the end-state item needs the object to hold there on its own: the release event (no hand for >= 0.5 s, still) fired and the state still holds at the last frame | hang_coat, reset_gfci |
| 10 | **A manner item measures carrying as pushing** | "not pushed around" / "stays put" items take the object's whole displacement, so lifting it in the hand (a common manner the ADL does not forbid) costs the item | the success log with the object lifted and held a few cm away by the holding hand, then set back | count only the displacement while no hand grasps the object (knocked or slid), or judge the set-down pose | baby_bottle |
| 11 | **Allowed contacts forbid the body on limp material that hangs** | "only the hands touch X" counts a throw, a towel or peel strips draping on the forearms, chest or thighs as disallowed, though hanging material does that in every normal performance | the success log plus 1 N records between the forearm / torso and the hanging object over the handling window | allow every body link on the limp object (cloth, peel, bag); keep the furniture and floor limits | fold_blanket, peel_banana |
| 12 | **A threshold derived on a taut or idealised fake shape** | "spread", "beside", "draped" read from one frame of a long or articulated object, or a band chosen from a fake held taut, fails the pose the text itself describes | rebuild the fake at this body's numbers (shoulder 1.385 m standing, the object's real length, a sagging edge; the object laid in another orientation) | derive the band from the body and the object (and from what a wrong state can show at most: a halved cloth shows <= 50 % of its area); measure an articulated object at its nearest resting point, not one frame | fold_blanket, peel_banana |
| 13 | **A role is pinned to the hand that did the first step** | the grasp-kept, carry-smoothness and release items follow "the holder" = the hand grasping at the lift event, so a handover (one hand picks up, the other places), which an "either hand for each step" reading allows, loses them | the success log with the object grasped by one hand, then taken by the other mid-carry | "held" = grasped by EITHER hand; the release and carry items follow the hand that carried it in | file_bill |
| 14 | **A band derived from an AVERAGE speed applied to a PEAK speed** | a "no slam" / "not too fast" item reads the peak speed in a window, but its full point is a published mean speed (+ k SD) over a whole stroke, so normal fast-but-human strokes lose | the success log with the stroke run at the source's mean + 2-3 SD average speed | convert: peak = mean x 1.875 for a minimum-jerk stroke (or measure the same statistic the source reports) | utensils_in_drawer |
| 15 | **A part moved THROUGH another part is not "moved by the body"** | "moved by the body" needs a body link on the part itself, but people move it by pushing a neighbouring part that pushes it (a toilet lid lowered with the seat under it, a stack, a sliding door's other panel), and the text allows that | the success log with the body only on the pushing part and a part-part contact record carrying the motion | accept a body link on the part OR on a part that touches it while it moves (the chain of contacts ends at the body) | toilet_flush |
| 16 | **A tool stroke credited when the material was between the blades on ANY frame** | a cut / snip / clip event checks "material in the jaws" over the whole stroke and the separation in the next second, so material squeezed out of the open jaws, blades closed empty, and a piece pulled or torn off by hand count as a cut | the success log with the tool shifted off the material right after the stroke starts (still open), the separation unchanged | the material must be between the blades on a frame where the opening is at or below the material's blocking angle (2 atan(r / d) + tolerance), i.e. the blades closed THROUGH it | trim_leaves (99.83 -> 12.97), pasta_bag |
| 17 | **A "fell off" / "dropped" check reads a HELD object hanging below the support** | "nothing falls off the table / floor" takes the lowest vertex over the whole log, so cloth or a long object lifted and worked in the air at the table's edge counts as fallen | the success log with the held item's far end 15-20 cm below the support top for 1 s while a hand holds it | count a fall only on frames with no hand on the item (or on the item it is bundled with), or when it comes to rest below the limit | pair_socks, pillowcase |
| 18 | **Allowed contacts forbid the arm on the work opening** | "nothing else touched" allows the forearm only on the door or table top, but reaching into a drawer, a porthole or a cabinet mouth rests the forearm (or upper arm) on its rim, as people do | the success log plus 5 N forearm / upper-arm records on the opening's rim for ~1 s per placement | allow forearms and upper arms on the fixture being worked (keep the floor and unrelated furniture limits) | plastic_wrap, load_washer |
| 19 | **A "held over the whole phase" item counts a PARKED object as a failure** | "held in a grasp from the take-out to the use" takes the share of frames in [Ea, Eb] with the object grasped, so setting it down between two steps (often the ADL's own order) loses the item | the success log with the object set down and let go for 2-4 s inside [Ea, Eb], then picked up again | judge only the frames on which the object MOVES (speed > ~1 cm/s): a miss is a moving object with no hand grasping it (dragged, slid, tossed); a parked object is free | clean_mirror |
| 20 | **An item pays full credit when the action it judges never happened** | a force / speed / quality item returns 1.0 when its judging window is empty ("the fork never pressed the plate while scraping" = full), so a run that skips the action keeps the item | the success log with the action done another way or not at all | return 0 when the action never occurred; keep full credit only for an action that occurred with no measurable force | scrape_scraps |
| 21 | **A set-down force window anchored at the hands-off event misses the landing** | "set down gently" reads the object-support force within +-0.3 s of an event that fires when the hand has let go, so the impact, which comes when the object lands while the hand still holds it, is outside the window whenever the hand lets go > 0.3 s after the landing | the success log plus a 40 N object-support spike at the landing, the hand letting go 0.4 s later | open the window at the landing: the first frame of the object-support contact run that ends at the event, minus the window; or anchor the set-down event at the touchdown | soda_pour, liquid_medicine, refill_soap, scrape_scraps, dry_pot_towel |
| 22 | **Particles still inside the SOURCE container count as inside the TARGET** | fill / pour-start counts take "inside the target's interior grown by 3 mm" without excluding the source; with the source's mouth at the target's rim the two interiors overlap, so the pour-start event fires with nothing poured | the success log with nothing poured, plus ~20 source particles placed where the two interiors overlap on the pouring frames | a particle inside the source is never in the target (`target & ~source`); read the end fill after the source is put away | soda_pour (75.0 -> 31.4), liquid_medicine, refill_soap, sippy_cup, sweep_crumbs, sweep_floor, pill_organizer |
| 23 | **An amount item counts material that reached the target without the named tool** | a second reservoir within reach lets a hand put material into the target, or dilute a spill share, while the item reads ALL material in the target at the end | the success log with a partial pour, plus material from the reservoir placed in the target late with no tool | count only material whose first frame in the target follows a frame in the HELD tool within ~1 s, and use that count in spill denominators | dog_food_bowl, rice_to_pot |
| 24 | **A "not forced" window ENDS at the in / seated / snap event while the hand still presses** | "slid in / pressed on, not forced" items read the part-target force up to the event that fires when the part first enters its tolerance; the hand stays on the part after it, and a fast push snaps a cap early in its force ramp, so the jam or the overshoot comes AFTER the event | the success log plus a 20-50 N part-target record for ~0.15 s right after the event, the hand still on the part | run the window to the hand's let-go (the first frame from which no hand touches the part for 0.2 s), capped at the next closing event | remote_batteries, file_bill, wallet_card_cash, earbuds_in_case, baby_bottle |

### 14.1 Hand naming

- **Hand-named event chains in older tasks stand** (tv_remote, drink_water, burner_off_pot, lamp_bulb, phone_charger,
  laptop_charger): their layouts put the parts on the named hand's side, so the named hand is the common manner.
- **Newer tasks**: events accept EITHER hand, unless the ADL row names a hand or the bimanual roles require one
  (e.g. one hand steadies the bottle while the other turns the cap; then the chain may follow the role, whichever hand
  plays it).
- **The named hand is scored as a manner item:** a few points for the hand the text names, which never gates an event
  (shelve_book, refill_soap, baby_bottle).
- **Probe:** mirror the success fake to the other hand. The chain must still fire, and only the manner item may drop.
