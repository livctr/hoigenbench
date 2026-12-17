# The grasp library (`hoigenbench.grasp`)

A library of grasp planners for everyday objects, behind one interface, and a bench that measures a grasp on perturbed
starts. It runs on the skill library (`hoigenbench.skills`, API.md section 10) and uses only what a policy sees.
Using it is optional: it is a tool, not a solution.

## Objects: the catalog

`hoigenbench/grasp/catalog.yaml` describes graspable objects as primitives in the object's rest frame (+z up, origin at
the centre of the support contact): `parts` (box / cylinder / capsule / sphere / ellipsoid with MuJoCo sizes, pos,
quat), `mass` (kg), `support` (rest pose), `intents`, `grasps` (Feix taxonomy numbers, natural choice first),
`family` (the planner family a person's grasp belongs to). Helpers (pure): `api.catalog_objects()`,
`api.catalog_object(name)`, `api.dims(obj)`, `api.graspable_parts(obj)`, `api.feix_types(obj)`. For an object of your
task that is not in the catalog, write an entry dict with the same fields (the planners read the geometry from it and
from `ctx.scene`).

## Planners: families

`hoigenbench/grasp/families/<family>.py` (power, precision, flat, handle, legacy) each expose
`applicable(obj, intent) -> float` (0 = cannot .. 1 = the natural choice) and
`grasp_steps(obj, name, side, ctx, tune) -> api.GraspSteps`:

* `steps`: executor Steps from the hand at rest to "object held, still on its support"; `gs.grasped(side)` names the
  step whose DONE means that;
* `hold_step`: a step in lane `f"{side}_hand"` that keeps the grip until `ctx.blackboard[api.release_key(name)]` is set;
* `release(after) -> [Step]`: open and withdraw.

In a plan (`ctx` = the plan executor's context on its first tick):

```python
from hoigenbench.grasp import api, select
fam, gs = select.grasp_steps(obj, "cup", "R", ctx, intent="lift-hold-place")   # the best family's steps
steps = gs.all_steps()                                # then your own steps, after=gs.grasped("R")
# ... when your carry is done: a step that sets ctx.blackboard[api.release_key("cup")] = True, then:
steps += gs.release(after="my_last_step")
```

Power family, opt-in `tune={"contact_fix": True}`: keeps the highest planned digit contact >= 10 mm under the
rim / top and re-plans an unreachable wrap with a smaller wrist refine box (short open glasses: 0 -> 9/20 on the bench;
no change where the default plan is reachable). See power.CONTACT_FIX.

`select.rank(obj, intent)` lists the families that apply, best first. A planner that cannot serve an object or a hand
raises `NotImplementedError`.

## The bench

`hgb grasptest --object <catalog name> --family <family> --side R --seeds 1-4` runs a family's grasp on a seated table
scene with only that object, at its rest pose plus a seeded perturbation (+-3 cm, +-30 deg), then lifts it 10 cm, holds
it 3 s, carries it 15 cm sideways, turns the wrist 30 deg, places it back, releases and returns home. Each trial writes
`trial.json` (stages reached: contact, grasped, lifted, held_3s, shaken, placed, released, home; slip in the hand;
grip / load = the summed hand-object normal force / weight, people hold at ~4.5-6.2 on this scale; smoothness) under
`<workspace>/grasp_runs/<run>/`, and `hgb grasptest report <run>` builds a matrix with 95 % intervals. Runs use your
own simulations (like `tools/simulate.py`), never the scored episode; at most the workspace's parallel limit.

A grasp that works on one start may fail on the next: compare pass rates over several seeds, not single trials.
