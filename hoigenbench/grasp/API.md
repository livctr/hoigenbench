# hoigenbench.grasp API v1.4 (2026-11-14)

The contract between the object catalog, the family planners (power, precision, flat, handle) and the bench. Code:
`hoigenbench/grasp/api.py` (pure data + helpers, no simulator). The family interface (section 2) stays stable.

## 1. Catalog entry (`hoigenbench/grasp/catalog.yaml`)

Additions to the first proposal are marked NEW. Units m / kg / deg; quaternions w x y z.

Top level: `version`, `materials` {id: {contact_model, note}}, `refs` {key: {cite, url, verified: web|abstract|no,
note}}, `classes` (geometry classes: id, label, members, size_range, mass_range, tasks, family), `objects` (list).

| field | type | meaning |
|---|---|---|
| `name` | snake id | unique; the bench names the scene object after it |
| `triage_names` | [str] | the names in tasks/adl_triage.csv `objects` |
| `kind` | free \| fixture_part \| deformable \| furniture | the bench runs `free` rigid objects (lift / hold / shake / place) and fixture parts with a registered `builder` (the actuate protocol, section 3b) |
| `geometry_class` | class id | |
| `tasks` | [{id: ADL-xxx, step: text}] | the task step that needs the grasp |
| `frame` | text | the object frame, in words. Default convention: the REST pose, +z up, origin = centre of the support contact (bottom face), +x = the object's "front" (a remote's IR end, a mug's handle side, a knife's tip) |
| `parts` | list | graspable features and the rest of the shape, in the object frame: `{name, primitive: box\|cylinder\|capsule\|sphere\|ellipsoid, size (MuJoCo: half-sizes; radius, half-length), pos, quat, material, graspable: bool, role: body\|handle\|cap\|lid\|blade\|button\|..., mass (optional, kg)}` (`type` is accepted for `primitive`) |
| `mass` | kg | the whole object as used at the step (a full bottle) |
| `com` | [x, y, z] | optional; the builder otherwise uses uniform density over the parts |
| `material` | id | main material (friction class, `materials`) |
| `support` | dict | `{pose: upright\|flat\|on_side\|hanging\|mounted, on: table\|shelf\|rack\|holder\|counter\|wall\|floor\|fixture, note}` plus NEW optional bench keys: `yaw_deg` (nominal yaw on the table for the RIGHT hand: 0 = object +x along world +x, the subject's right), `mirror_left` (default true: the left hand gets 180 - yaw), `range` {dxy, yaw_deg} (this object's own perturbation, default +-0.03 m / +-30 deg), `spot` ([x, y] for the right hand, mirrored for the left, or {R: [x, y], L: [x, y]}; default R [0.13, 0.22], L [-0.13, 0.22]: drink_water's cup spot and its mirror), `quat` (a rotation applied to the parts for the rest pose when the frame is NOT the rest pose; default identity) |
| `intents` | [str] | lift-hold-place \| pour \| carry \| tool_use \| rotate_in_hand \| press_while_held \| insert \| actuate \| stabilise |
| `grasps` | [{feix: int, name, at, source: [ref keys], note}] | the Feix types a person uses (hoigenbench.grasping.TAXONOMY numbers), natural choice first |
| `family` | power \| precision \| flat \| handle \| none | primary family (NEW: module names; the letters W / N / F / K are accepted by the loader) |
| `alt_families` | [family] | others that may also apply (the bench scores every family with applicable() > 0) |
| `needs` | text | when family is none: what is missing |
| `size_range` / `mass_range` | {dim: [lo, hi]} / [lo, hi] | of the class this entry stands for |
| `estimates` | [field names] | fields that are estimates, not sourced |
| `dims_refs` / `mass_refs` | [ref keys] | every dimension and mass sourced |
| `builder` | {type, params} | an existing hoigenbench.sim.objects builder (cup, threaded_bottle, remote, ...). NEW: the bench uses it (`--build auto`, default) when the type is registered: the task's own sourced model; params must keep it particle-free (threaded_bottle: `fill_count: 0`). `--build catalog` forces the primitives |
| `bench` | bool | NEW, optional: false keeps a free object off the bench (say why in `notes`) |
| `round_profile` | {axis: z, points: [[z, outer radius], ...], open_top, tube, wall} | optional (v1.2): a planner-only description of a round body whose catalog walls are rings of boxes (glass, mug, bowl, saucepan, ...); NOT geometry (the builder ignores it; the live object's colliders are the parts) |
| `round_body` | {radius, height, part} | optional (opt-in): for an upright round body built as a shell (rings of boxes, no solid z cylinder: `dinner_plate_shell`), the radius / height grasp_object logs as the constants `radius` / `height` / `round_part` (the skills' scene-model cylinder) when `round_body()` finds no cylinder part |
| `fixture` | {joint, axis, range, damping / detent refs} | fixture parts |
| `notes` | text | |

**Extension files: `hoigenbench/grasp/catalog.d/<author>.yaml`**, one per task author, same schema (a top
level `objects:` list, optional `materials` / `refs` / `classes`). `api.load_catalog()` (default path) merges them in
file-name order after catalog.yaml: each entry gets `_source: catalog.d/<file>`; a name that already exists is NOT
replaced (first definition wins) and is reported in `catalog_d_conflicts` (as are conflicting refs / materials keys);
`hgb grasptest check` validates every entry with its source. Authors never edit catalog.yaml (generated).

`api.validate_entry(e)` lists problems; `api.load_catalog()`, `api.catalog_objects(benchable_only=True)`,
`api.catalog_object(name)`. Geometry helpers (pure): `api.dims(obj)` (AABB, extents, largest / smallest, height),
`api.aabb(obj)`, `api.graspable_parts(obj)`, `api.part(obj, name_or_role)`, `api.feix_types(obj)`, `api.intents(obj)`.

The bench's builder (`hoigenbench/sim/objects/grasp_object.py`, type `grasp_object`) makes one free body from the
parts: visible primitives only (no hidden colliders), the props' standard contact parameters (cup / remote:
`condim 4, friction 1 0.01 0.001, solref 0.004 1`), uniform density unless parts give their own mass, the lowest point
on the table. The material is recorded in the constants; under contact v3 the skin's own friction decides every
skin-object contact (skin geoms have priority 1, contact_model.py), so the material does not change grip friction in
this round (it would under contact_model.MATERIAL_FRICTION, OFF).

Constants the policy sees for the object (`info["constants"]["objects"][name]`): kind `grasp_object`, `catalog`
(name), `catalog_parts` (as in the catalog, object frame; `parts` is reserved for entity names by the audit), `mass`, `material`, `support`, `aabb`, `dims`, and for an upright
round body (the largest graspable cylinder / capsule with its axis along z) `radius` + `height`, so
`ctx.scene.obj(name)` gives a cylinder profile (skills.scene); otherwise the scene model bins the XML copy's colliders.

## 2. Family module (`hoigenbench/grasp/families/<family>.py`)

```python
FAMILY = "power"
GRASP_TYPES = [1, 2, 3, 10, 11, 26]          # Feix numbers it implements
VERSION = "1"                                # bump when behaviour changes; the bench records it + the file's sha256
TUNE = {...}                                 # the planner's numbers (defaults); `--tune key=json` overrides
TUNED_ON = ["soda_can_12oz", ...]            # optional: catalog objects you tuned on (the report splits them out)

def applicable(obj: dict, intent: str) -> float:      # 0 cannot .. 1 the natural human choice (select.py uses it)
def grasp_steps(obj: dict, name: str, side: str, ctx, tune: dict) -> GraspSteps:
```

* `obj` is the catalog entry (dict), `name` the scene object name, `side` "R" | "L", `tune` = {**TUNE, **overrides}.
* CHANGED from the draft contract: the 4th argument is the policy's **SkillContext** `ctx` on its first tick, not
  `info`: `ctx.info` is the Policy API info, `ctx.obs` the first obs, `ctx.scene` / `ctx.kin` / `ctx.hands` the skills'
  layers built from them (hand shapes need `ctx.hands[side].shape(...)`). Read nothing else: no simulator state (the
  policy rule). Goals and predicates are functions of ctx evaluated every tick, as in every plan.
* Return `api.GraspSteps`:

| field | meaning |
|---|---|
| `steps` | executor Steps from the hand at rest to "object held, still on its support". Lanes: `side` (arm), `f"{side}_hand"` (holds), `"trunk"`. Names start with the side (`R_reach`); the prefix `bench_` is reserved |
| `hold_step` | name of a step in `steps`, lane `f"{side}_hand"`, keeping the grip; `until=api.hold_until(name)` (the bench sets `ctx.blackboard[api.release_key(name)] = True` after the place). None only if `transport` and `place` keep the grip themselves (a pinch carry that claims the hand) |
| `release` | `release(after: str) -> list[Step]`: open + withdraw (lane `side`); first step `after=after`, `when=api.step_over(hold_step)` (it takes the hand back from the hold). The bench appends Home |
| `grasped_step` | optional: the arm-lane step whose DONE = held on the support (default: the last arm-lane step of `steps`) |
| `transport` | optional `transport(name, goal, *, after, T, hold_T) -> Step` (goal: ctx -> kin.Pose of the OBJECT frame). Default `protocol.carry_step` = skills.transport.Carry |
| `place` | optional `place(name, spot_xy, yaw_deg, *, after) -> list[Step]`. Default `protocol.place_steps` = skills.transport.Place (upright) |
| `regrasp` | optional Steps after the pickup, before the bench's lift (F: pickup grasp -> task grasp). The last arm-lane regrasp step then counts as the grasped step |
| `grasp_type` | Feix number chosen; `shape` the hand shape; `meta` what the planner chose (part, h, az, ...), recorded |

`GraspSteps.check(side)` lists contract problems. A planner that cannot serve an object or a hand raises `NotImplementedError` in grasp_steps: the bench records the trial as n/a (declined), not as a failure, and the report lists it apart. Helpers: `api.hold_until(name)`, `api.Flag(key)`,
`api.step_over(name)`, `api.step_done(name)`, `api.release_key(name)`.

Example (the legacy wrap adapter, `families/legacy.py`, condensed):

```python
from hoigenbench.grasp import api
from hoigenbench.skills.executor import Step
from hoigenbench.skills.grasp import WrapGrasp, Hold, Release
from hoigenbench.skills.reach import Reach

def grasp_steps(obj, name, side, ctx, tune):
    o = ctx.scene.obj(name)
    h = min(tune["h"], 0.75 * o.height)
    shape = ctx.hands[side].shape("wrap", radius=o.radius_at(h), obj=o)
    steps = [Step(f"{side}_reach", Reach(side, goal=lambda c: shape.candidates(c.scene.obj(name), h), shape=shape,
                                         size=2 * o.radius_at(h), trunk=True, obj=name), lane=side),
             Step(f"{side}_grasp", WrapGrasp(side, name, shape), lane=side, after=f"{side}_reach", overlap_s=0.2),
             Step(f"{side}_hold", Hold(side, name, shape, mass_kg=o.mass), lane=f"{side}_hand",
                  after=f"{side}_grasp", until=api.hold_until(name))]
    rel = lambda after: [Step(f"{side}_release", Release(side, name, shape), lane=side, after=after,
                              when=api.step_over(f"{side}_hold"))]
    return api.GraspSteps(steps, f"{side}_hold", rel, grasp_type=1, shape=shape, meta={"h": h})
```

Task plans use the library through `select`: `select.rank(obj, intent)` (families with applicable() > 0, best first),
`select.choose(obj, intent)` and `fam, gs = select.grasp_steps(obj, name, side, ctx, intent)` (the chosen family's
GraspSteps with its TUNE); the plan appends its steps after `gs.grasped(side)`, sets
`ctx.blackboard[api.release_key(name)] = True` to end the hold, then `gs.release(after)`. Opt-ins: `select.grasp_steps(..., prefix="c2_")` (= `gs.renamed(prefix)`) prefixes every step name so one hand can use a family twice in one plan (`after`, Retry targets, hold / grasped steps follow; predicates see the renamed steps' status); that hold ends on `api.release_key(name, prefix)` instead of the shared key. `tune["container_keep_outs"]="geom"` (or a tuple of object names) calls `ctx.kin.set_container_keep_outs(value, side)`: every later library keep-out of that side models FREE hollow objects (a tote, a bin, a box) as their own collision geoms instead of one solid capsule of the widest radius (`kin.open_container_geoms`). Opt-ins: `tune["container_keep_outs"]="free"` (every FREE neighbour object, hollow or not, as its own collision geoms; mounted fixtures stay with `mounted`) and `"exact"` (every neighbour, free or mounted, as its own geoms: the 'exact' keep-out model); also `ctx.kin.set_container_keep_outs("free" | "exact", side)`. Power `pipeline="top"` (the from-above rim grasp for an object in a walled container: the precision family's pinch with the pads `h_from_top` under the top, `power.TOP_TUNE`, overrides in `top_kw`) is PARKED, not validated (bench food_can_labelled R seeds 1-2: 0/2 for every variant tried). Precision opt-ins behind it (all off): `h_from_top`, `all_digits`, `rim_follow`, `gtype=12`.

## 3. Bench (`hgb grasptest`, bench.py / protocol.py)

* Scene: drink_water's table (0.74 m) and chair, SMPL-X neutral at betas 0, `body: {preset: v3}`, seated, no other
  objects, physics `noslip_iterations 10` (iterations 100: no particles). The object at its support pose at the hand's
  spot + the seed's perturbation (`api.placement(obj, side, seed)`: default_rng(20000 + seed) -> dx, dy in +-3 cm,
  dyaw in +-30 deg; mirrored for the left hand; seed 0 = the nominal start). Seeds 1-8 tuning, 101-120 held out.
* Protocol after the family's grasped step (step names `bench_*`): lift 10 cm (0.8 s) -> hold 3 s at the lift pose ->
  shake: carry 15 cm sideways toward the midline (>= 0.7 s at the carry speed cap), turn the wrist 30 deg (about the
  forearm direction through the wrist, 0.5 s, held 0.2 s) and back (0.5 s) -> place back at the start spot -> raise the
  release flag -> the family's release -> Home. Cap 22 s of policy time (a failed step aborts the plan earlier).
* Thin-rod rule (2026-11-14): an object with a cylinder part of radius <= 10 mm (`api.thin_rod`)
  runs with `ccd_tolerance 1e-10, ccd_iterations 200` (`api.THIN_ROD_PHYSICS`): at MuJoCo's default 1e-6 a lying thin
  cylinder spins by itself on the table box. Recorded per trial as
  `physics_overrides`; every other object at the defaults; task scenes unchanged. `--physics key=json` adds a declared
  extra override (recorded the same way).
* Assist off; no welds / mocap / xfrc / object parameter changes; the classified audit (skills/audit.py) of the
  compiled model on every trial, its hidden-collider envelope check at `bench.audit_pose` (the settled initial state
  with each free object in its own frame).
* Every trial records: object, family (+ VERSION, sha, the tune it ran, grasp type, meta), side, seed, split,
  placement, stages, metrics (section 4), audit, wall time.

## 3b. Fixtures (actuate protocol; API v1.2)

A catalog entry with `kind: fixture_part` and a `builder: {type, params, params_left}` whose type is registered
(hoigenbench/sim/objects/fixtures.py: drawer | cabinet_door | lever | knob) is benched with the actuate protocol
(chosen automatically). Scene item = the fixture builders' format `{name, type, on_table: the point under the middle of the mount's front
face, yaw_deg, params}`: `support.spot` (right hand; mirrored x for the left) + the seed's dx, dy (+-2 cm), the handle
height `params.handle_dz` + the seed's dz (+-2 cm, a 4th draw; free objects' draws unchanged), yaw 0 (a mount keeps
facing the subject), `params_left` on top for the left hand (a cabinet door's hinge side, a lever's direction).
Protocol after the family's grasped step: `bench_open` = actuate(q_open) -> `bench_ahold` (1 s, closed loop on the
handle) -> `bench_close` = actuate(q_closed) -> `bench_flag` -> the family's release -> `bench_home`.
q_open (api.FIXTURE_OPEN): drawer +0.10 m, cabinet_door +30 deg, lever its range's stop, knob +90 deg (the
entry's `actuate.q_open` overrides; clipped to the range); q_closed = constants joint.q_closed.
`GraspSteps.actuate(step_name, q_target, *, after, T=None) -> list[Step]` (lane side; the first argument is the step
name the bench asks for, `bench_open` / `bench_close`; the object is the one the GraspSteps were made for; DONE when
obs extra `<obj>_q` is within the family's tol of q_target) is the family's own actuation (a callable with a
`step_name=` keyword is called as (object name, q_target, after=, step_name=)); without it the bench uses
`protocol.default_actuate` (a closed-loop Carry of the handle frame to `fixtures.handle_pose_at(const, q_target)`).
Needs: constants `joint {type slide|hinge, axis_world, pivot_world, range, q_closed}`, obs / log extra `<name>_q`.
Handle family options (opt-in): `lever_grasp="tip"` takes a lever that points at the user (the faucet) by its tip in a lateral pinch (handle_tip.py, keys `lt_*`; trial meta `lever_tip_version` / `lever_tip_sha`); Actuate's `actuate_rot_point` (a callable ctx -> world point, with `actuate_rot_frac`) keeps that held point on the hinge's arc while the hand turns by the fraction. Opt-ins (all off): `lt_force_drive` (the lever tip's lift / push-down driven by the hand's torque on the lever, digits' apertures force-regulated; keys `lt_fd_*`); `actuate_rot_point="contacts"` (the held point = the hand's force-weighted contact centroid on the handle); `actuate_fresh_capture` (every Actuate and the bench's hold on the handle re-anchor the hand-handle relation, FreshCarry); `bw_free_reach_check` (free vessels: each bar-wrap approach reach-checked, the DE re-run with shrunk pose bounds, `bw_free_reach_scales`). More opt-ins (all off): `lt_fd_ramp` (with `lt_force_drive`: the force target ramps while the lever is still, capped by the derived pinch band, 3 x the rig torque / the pinch radius - 1 N; keys `lt_fd_tau_*`, `lt_fd_band_*`, `lt_fd_ramp_*`) and `lt_fd_ramp_lead_max_m` (the command lead grows while the lever is still at the lead with a low force). `actuate_fresh_capture` (measured, held-out 101-120 R+L): neutral on the drawer (38/40 both, grip about halved) and door_lever (39 vs 38/40), but it regresses the cabinet door rig (full protocol 35/40 -> 25/40). Handle VERSION 2.2 (2026-11-15): `actuate_fresh_capture="auto"` is the default and turns it on for the fixture classes in `actuate_fresh_capture_fixtures` (default `("drawer",)`) only; cabinet doors, levers, knobs and free vessels keep the 2.1 path. True / False force it for every class. Opt-ins (all off): `bw_lever_stations` (the bar wrap's candidate stations on a lever fixture, m from the bar's middle, + toward the free end; e.g. [0.012, 0.024] moves the left hand off the lever's root, where at actuate_rot_frac 0.5 its push went through the hub) and `lt_fd_trunk=False` (with `lt_force_drive`: the force drive moves the arm alone; with the trunk in the IK the command's lead went into the trunk's servo lag and the lift stalled at F ~0-2 N). Handle VERSION 2.3, handle_tip 0.3 (2026-11-16): `lt_fd_trunk=False` is LT_TUNE's default (it acts only with `lt_force_drive`); the faucet's tip recipe is `handle_tip.FAUCET_TIP_RECIPE` = `{"lever_grasp": "tip", "lt_force_drive": true, "lt_fd_trunk": false}` (paired held-out 120 R+L 65 -> 78). `bw_lever_stations="auto"` (default) = `bw_lever_stations_auto` [0.012, 0.024] on door levers (fixture class "lever" whose joint variant is not "faucet") when `actuate_rot_frac` is set (`bw_lever_stations_when="rot_frac"`; "always" = every door lever): at the default rot_frac None the outer station cost the left hand 20/20 -> 17/20, so the default path stays 2.2's; drawers, cabinet doors, knobs, faucets and free vessels keep `stations`. A list forces the stations on every lever; None restores `stations`. Handle VERSION 2.4: `bar_frame` takes the fixture's mount front normal (constants `mount.front_normal_world`) when the fixture publishes no `handle.out_local` and the local -y default points into the face (the room_door lever); fixtures that publish `out_local` are unchanged. Handle VERSION 2.5 (2026-11-16): `lever_grasp="auto"` is the default and applies `handle_tip.FAUCET_TIP_RECIPE` on faucet levers (fixture class "lever", joint variant "faucet"), the bar wrap on every other lever; `"wrap"` restores 2.4 everywhere; `"tip"` forces the tip grasp with the caller's own `lt_*` keys. Evidence: the paired held-out rows (120 R+L, 65 -> 78); the peak pinch is still above the derived band in about half of the trials (lift peaks in the band 57/104, push-down 30/100). Handle VERSION 2.6: custom fixtures that publish their own constants are adapted to the fixture schema from the policy-visible model (the handle's collision geom and its body's joint in `ctx.kin.m`, the joint's displacement from obs `mj_qpos`): the window sash (hook over a sash lift) and cam lock, the toilet's flush lever, the twin faucet handles, and the lidded box lid by its finger tab (the kibble bin and the rice canister call it unchanged). Before, the family declined them; ordinary fixtures are unchanged; `handle.CUSTOM_FIXTURES = False` restores 2.5. Plan-time evidence only (no episode). Handle VERSION 2.7: two hinged panels without handle geometry are adapted the same way and taken by the lever-tip pinch at their free edge: the microwave door (only once it is ajar, q >= 5 deg, i.e. after its release button popped it; closed, the family declines with that message; opened to 90 deg) and the raised toilet lid (q >= 45 deg; the index behind its top edge on the tank side, the thumb on the front face; it LOWERS the lid: act to ~88 deg, just past vertical, then release, and the lid's soft-close damper lowers it). Plan time: lid R 1.6 / L 0.1 mm, door (12 deg ajar) R / L 0.0 mm. Episodes (toilet_flush, left hand, held-out starts h1-h8): 5/8 lowered past vertical and released with no failed step (Wilson 0.31-0.86); the standing body lost its stance in 4/8 (mostly in the Home after the release); peak hand force on the lid up to 105 N in one start.
Flat family (VERSION stays 0.4, the file's sha changed): the LEFT hand now runs (SlabShape's left
design is the exact mirror of the right one: same joint values, T_obj = (M p, M R M), M = diag(-1, 1, 1); the
right-hand path is unchanged). Opt-in `closure="caliper"`: SlabCaliper closes the lateral pinch from both sides (the
thumb held back `caliper_thumb_retract` rad in the preshape, then thumb and fingers approach together, equal and
opposite force goals ramp together, the arm compliant across the slab, no-push abort); keys `caliper_*`; it also lets
mode() take slabs up to `caliper_span_max` 0.10 m wide and `caliper_h_min` 6 mm high (phone, wallet).
Caliper hold opt-ins (all off by default): `caliper_thumb_hold` "force" (default) | "anvil" (the
thumb's command frozen once grasped, SlabCaliper `thumb_hold`; the hold then has no thumb goal and the fingers' loops
squeeze against it, as in the lateral pinch); `caliper_finger_dx` [-0.024, 0.0, 0.024] puts the thumb opposite the
finger centroid (the default spacing leaves them 28-43 mm apart along the slab, a yaw couple); `caliper_kw`
{"unload_rise": 0.03, "unload_max_s": 0.8} lets the unload run until the arm command has caught up with the hand
(otherwise the bench lift starts 10-15 mm behind it and jumps); `transport_kw` (any family-transport Carry argument,
e.g. {"cmd_slew": 0.1}).
Mid-height caliper pads (all off by default): `caliper_shape_extra` (SlabShape keywords merged
over the caliper's shape) with SlabShape's new "diag"-mode keys `mid_frac` (the thumb pad's skin point on the near SIDE
face at mid_frac x H, `mid_gap` outside it, its normal facing the slab), `mid_frac_f` / `mid_gap_f` (the finger pads on
the far face), `mid_w_n`, `mid_end_min`, `mid_starts`; the 45 deg design left the thumb on the near top rounded edge.
Recipe = the caliper hold opt-ins above + `caliper_shape_extra={"mid_frac":0.45,"mid_frac_f":0.35,"mid_gap_f":0.007,"tip_dz":[-0.004,0.0,0.0]}`.
Status (held-out 101-110 R+L, deck / pill cutter / phone / organiser / remote, 100 trials): held_3s
48/100 [0.38, 0.58], success 13/100 [0.08, 0.21] (the caliper hold recipe alone 27 / 0, default 20 / 4); grip/load median 4.77, every
hold inside 4.5-6.2. Remote 20/20 held (6 succeed), organiser 18/20 (5), deck 9/20 (2; right hand 0/10), pill cutter
1/20, phone 0/20. Of the later losses, 20 of 23 in the shake / turn start with the holding upper arm striking the chest
(13-252 N, the bench's shake toward the midline), not with slip. Also opt-in: `caliper_place_kw` (Place arguments for
the caliper's own place, e.g. {"obj_integrate": false}) and the `cage_*` keys now reach the caliper's hold.
Slab set-down, opt-in (SlabPlace unchanged): `skills.slab.SlabSetDown(side, obj, shape, spot_xy,
yaw_deg=None, ...)` is a drop-in for SlabPlace (same claims, followed by SlabRelease). spot_xy = where the slab's
bottom-face centre ends up. It keeps the grip's roll (clipped to `tilt_hi` 30 deg; the long edge lowest NOW goes first,
`edge="free"` = SlabPlace's choice) and heading (a turn toward yaw_deg of at most `max_turn_deg` 10), carries it over
the spot (`clear` 2 cm) and lowers it with one blended descent (`down_T` 0.7 s, overlapped `overlap` 0.25 s), then a
slow seek (`seek_mm_s` 15, `seek_max_mm` 25). The digits keep their force goals all the way (`force_hold`: SlabForceHold
arguments; "auto" = on when the grasp left its DigitForce on the blackboard). Touch-down (mark `touch`, `kind`): the
support carries >= `support_N` of the slab ("object"), a hand link touches the support with >= `hand_N` ("hand"), or
the descent stopped while the arm cannot follow (IK residual or command-minus-measured >= `stall_mm`, |v_z| <
`stall_v` for `stall_s`: "stall"); no simulator state beyond obs / ctx.kin. Unload: roll flat about the touch-down
contacts (`pivot="contact"`; "edge" = the low edge's axis) over `roll_T`, `press_mm` into the support
(`hand_touch="ease"`: instead keep the hand and ease the digits' goals to `ease_F`); the object integrals stay on until
the slab lands (mark `landed`), the roll stops once it lies flat (`down`). The hand opens only when the support carries
it, flat and still (mark `open`), or `settle_s` after the roll: `open_mode="relax"` eases each digit off along its own
closing direction by `relax` rad while the press comes off and the hand rises `lift_mm`. DONE "placed" / "placed_open"
(never a stall). Status: tv_remote (lateral pinch at 30 deg roll) only: the remote stays held through the carry and is
never stalled, but it flops flat out of the pinch at 15-25 deg (X2 2.5 / 5, as the official drop); not adopted.
Stages: contact, grasped, opened (|q - q_open| <= 20 % of the travel at the end of the open steps), closed (same for
q_closed), released, home (thresholds chosen); `held` = closed. Metrics: open_err / close_err (|q - target| at the end
of each actuate), open_s / close_s, open_hand_N {median, max}, q_reached_max_frac, hand_force_max_N, digits.
Handle VERSION 2.8: a handle-family-schema fixture whose builder published kind "sliding_door" (the patio slider) is read as fixture class "sliding_door" (bar wrap, `q_open` = the builder's `open_success_m`); plan time on open_sliding_door's 45 mm bar: L 13.7 / R 141.6 mm, rejected. Catalog re-map (2026-11-16): `bookmark_card` (new; family null, bench false: a tab pinch of the overhang), `tp_spindle` family power (alt none), `wooden_spoon` family power (alt none).

## 4. Metrics per trial (metrics.py; harness/metrics.py underneath)

Stages (first failure stops the chain): `contact` (a hand link presses the object >= 0.5 N), `grasped` (the grasped
step DONE), `lifted` (>= 80 mm above its start, no support contact), `held_3s` (still >= 50 mm up and in the hand at
the end of the hold), `shaken` (in the hand after the shake), `placed` (on the table, tilt < 10 deg, within 50 mm of
its start; flat objects: their rest attitude), `released` (no hand contact, the object still and upright 0.5 s after
the release), `home`. Plus: slip (mm / deg, object in the hand frame, over the held window), tilt change in the hand,
drop (lost while lifted), grip / load ratio (sum of the hand's normal forces / m g) against a human band, digits in
contact (segment on-fractions), thumb comfort (the hand v3 envelope: HandShape.thumb_ok on the logged thumb), hand-table
force and penetration depth, hand-object penetration, self-collision depth, time to grasp, LDLJ per bench step.
Thresholds are chosen (labelled so in the report).

Also recorded per trial: `library` = sha fingerprint of skills/*.py, validation/grasp_wrap.py, grasp/protocol.py,
grasp/api.py, the builder and contact_model.py (hashed when the worker imports them), `family_version.sha` (the module,
hashed at import), `not_applicable` (the family raised NotImplementedError: counted apart), `variant` (mass_lo /
mass_hi: the catalog's mass_range end), `pre_grasp.{pushed_mm, tilt_deg_max}` and `approach_stops` (human-likeness of
the approach).

## 4b. Additions (v1.4; additive)

* `support_friction` (bench default ON since 2026-11-14 19:58): the bench's table / counter item gets the support-friction switch
  (sourced object-on-table mu, explicit pairs, audited); `--physics support_friction=0` = the old mu-1.0 bench (a scene
  option popped from the physics dict, never a MuJoCo `<option>`). `trial.json support_friction` = what the compiled
  scene has (scene_on, n_pairs, pairs_audit_ok, materials). A resumed run refuses to mix settings.
* Seeds 121-140 = split `fresh` (api.FRESH_SEEDS): a confirmation block for cells that pass on 101-120
  (`hgb grasptest confirm`).
* `metrics.timing` per protocol trial (onset, first contact, lift-off; approach, wrist speed at contact, contact -> lift,
  per-sub-movement LDLJ) against human bands (metrics.HUMAN_TIMING).
* `trial.json purpose` ("smoke" for `hgb grasptest smoke`: never evidence; report.py drops / refuses it in evidence
  reports). Fixtures are benched with intent `actuate` (the matrix asked lift-hold-place before).
* Reports key rows by family LABEL (family, or family@sha8[+sf|+mu1][+standing] when a run mixes code versions or
  conditions: never pooled) and open with the go / no-go table (`gonogo.json`).
* `--posture standing` uses validation/standing_tasks.py's standing_bench_spec and skills.standing.adapt_plan.
* Reference-plan pick-and-place (`reference/_lib/pickplace.py`, PinchPickPlace; plan-local, not this package):
  opt-in `seek={..., "trunk": True | {settle_v, settle_max, tol, n, T_min, T_max, bias, bias_max}}`
  closes the reach end on the MEASURED trunk and root: the seek-start knot is solved from the grasp knot with its
  trunk held (trunk=True), a gate at the reach end settles (joint speeds < settle_v deg/s, <= settle_max s) and, when
  the pinch centre is > tol m off (default 0.01), re-solves the arm about the measured trunk / root (trunk command
  held, optional `bias` raises it by the measured shortfall) and moves there in one min-jerk correction; every seek
  retarget is solved the same way. Event `seek_gate` (e_mm per check, n, ik_mm, wait_s). It cannot absorb a trunk
  shortfall the arm has no room for (set_place_setting near edge: 77 -> 40-43 mm, forearm on the table). Pair it with
  `keep_out_kw={"cross_body": True}` when the trunk-leaned reach crosses the body (upper arm on the chest, 297-340 N).
  Absent = unchanged.
* Trunk keep-outs for seated, trunk-leaning IK (`hoigenbench/skills/kin.py`, opt-in, defaults
  bit-identical): `kin.default_keep_outs(..., trunk=True | {"chair", "idle", "upper"})` appends
  `kin.trunk_keep_outs(side, trunk)`. Every one is *relative*: a pair touching at the solve's start may stay as it
  is but not press deeper (a forearm resting on the lap is not lifted off).
  - `"chair": True | margin` (10 mm): the trunk links (Spine1 .. Head, both clavicle links) vs the chair BACKREST
    geoms (`<chair>_back`, dining_chair `_post*` / `_rail`). Acts only in solves that move the trunk. Without it,
    trunk solutions lean back into the backrest (205-386 N).
  - `"idle": True | "keep" | "relax" | "hold" | {"relax": bool | "hold", "rest": {joint: rad}, "margin": m,
    "hold_w": (w_pos, w_rot)}` (10 mm): the idle arm's forearm, hand and fingers vs the trunk, the hips, both thighs
    and the table top. `True` / `"keep"`: the trunk may not lean the idle arm into them (the lean stops; the plan
    IK error shows what is left). `"relax"`: the idle arm's joints are solved too, pulled toward `rest`. `"hold"`:
    relax, and the idle wrist is also kept at its world pose (soft rows, `kin.HOLD_W` = 0.3 / 0.05: it yields to the
    reach). Use `"hold"`: the executor keeps an unclaimed idle arm soft (stiffness 0.5), so the resting hand stays
    on the thigh and the arm folds with the lean. A "relax" command that lifts the hand off is not followed, and the
    folded arm then acts as a strut that holds the trunk ~2 deg short per joint. With relax or hold, the
    solution's targets include the idle arm's 9 joints, and the caller must command them.
  - `"upper": True | margin` (5 mm): the solving arm's upper arm vs the Chest hulls TRIMMED clear of the raised arm
    (`kin.chest_trim_hulls()`, body option `chest: overhead`; so the shoulder-top artefact is not a
    keep-out) and vs Spine2. Acts in every solve. New KeepOut kind `"hull"`: (body, [convex pieces]) with exact
    signed distances.
  - KeepOut fields behind these: `probe` ("" = the solving arm, "other", "trunk"), `relative`, `relax`, `rest`,
    `hold_w`.
  - PinchPickPlace: `keep_out_kw={"trunk": {"idle": "hold", "chair": True, "upper": True}}` with `trunk=True`. The
    idle arm's rest is its commanded posture at the skill start. Every knot then carries the idle arm's joints
    (the knot spline drives them; there is no extra phase). Recommended together with `seek={"tol": 0.05, "trunk":
    {"n": 2}}`.
* `_lib/jointpath.py` JointPathReach scorer opt-ins (None = unchanged):
  - `chest="trim"`: the arm's capsules vs the Chest are measured on the trimmed hulls, so the always-present
    shoulder-top hull (15-30 mm on every raised path) no longer outranks real head or scene hits;
  - `start_pairs="delta"`: pairs are keyed by body, and a pair touching at the path start scores only its depth
    beyond the start depth.

* Web pinch, opt-in (a NEW file `hoigenbench/grasp/webpinch.py`, nothing imports it): `WebPinchShape.of(ctx,
  side, thick, depth=0.035, squeeze_m=0.012, open_m=0.035, thumb_on="index", mcp_max=0.26)` holds a THICK flat object
  (a hardcover by its spine, a tray / tablet by its edge) across its thickness at a free edge, the edge in the first
  web: the long fingers nearly straight on one face, the thumb in palmar abduction pressing its pad on the other face
  opposite the index; the pinch axis is the PALM NORMAL and the aperture is `thick` (the precision / PalmPinch shapes
  oppose the distal pads: a tip pinch, max aperture 47 mm, pinch axis along the fingers). Solved once on the private
  kinematic copy (cached on ctx.blackboard), thumb MCP / IP inside skills.hand.THUMB_WINDOWS["pad"] and every thumb
  joint >= 6 deg inside the body's range (`report[...]["thumb_ok"]`). `q(a)`: -1 open (thumb `open_m` off the far
  face), 0 preshape (open_m / 3), 1 contact, 2 squeezed (`squeeze_m` inside the face; only the thumb moves). `frame()`
  -> (pinch centre, thumb->fingers u, finger heading f, a point on the edge line) in the wrist frame; `wrist_pose(c, u,
  f)` -> the wrist Pose; `geometry(x)` / `report` give the pad depth from the edge, the web edge position and the
  opposition angle. Depth vs wrist: with flat fingers (MCP <= 15 deg) the pad lands only 12 mm behind the edge; MCP
  22 deg (`mcp_max=0.38`) gives 20 mm, 31 deg gives 28 mm, but the palm then swings across the thickness and the wrist
  must extend by as much (shelve_book's gap pose: wrist extension 43 deg flat, 63 deg at MCP 22, past the range at 31).
  Sim facts (shelve_book rig): the thick thumb capsules make the realised hold a pinch between
  the thumb's proximal phalanx and the index base (the edge deep in the web, 23 + 34 N), which lifts the 0.65 kg book;
  the planned pad-on-face hold needs the edge 4 mm deeper than the web contact point (plan `MARG=-0.004`).
  Absent = unchanged.

## 5. Versioning

API v1 = the first publication (2026-11-14); v1.1 / v1.2 (additive): fixtures and GraspSteps.actuate (section 3b),
TUNED_ON, NotImplementedError = declined, select.grasp_steps for task plans; v1.3: catalog.d extension files;
v1.4: section 4b. The family interface (section 2) is unchanged. Field additions stay backward
compatible and are announced ("H API v1.x"); a change of the family signature would be v2 (not planned).
