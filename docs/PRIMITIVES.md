# Skills and primitives

The reference controllers ("plans", `reference/<task>/plan.py`) are written against three layers of shared code:

1. **The core skill library**, `hoigenbench.skills`: the plan executor (steps in lanes, contact-event transitions,
   retries), whole-arm kinematics on the policy's private model, reach / home, grasp / hold / release, pinches,
   transport, twisting, pressing, hinged leaves, standing adaptations (section C2).
2. **The plan library**, `reference/_lib/`: higher-level helpers the plans share (planned joint paths, pinch-pick-place
   chains, force-controlled presses, cloth pinches, tool grips, stage-graph plans, plan-time checks; section C1).
   Plans import it with
   `sys.path.insert(0, str(Path(__file__).resolve().parents[1])); from _lib import finehand as FH`.
3. **Grasp primitives**: `hoigenbench/agents/reference/grasps.py` (hand shapes and wrist poses for the GRASP
   taxonomy; section E) and the grasp bench `hoigenbench.grasp` (section F).

Every primitive reads only what a policy may read: `obs`, `info` and a private copy of the scene for planning
(docs/CONTRACT.md section 6). None of them writes simulator state; objects move only through contact.

Status words in the tables: **validated** = shown in simulation in the setting named (often one task or one bench
only); **stage-validated** = on one stage of one task; **partly** = some cases work; **plan-time only** = a planning
aid never checked in simulation on its own; **experimental** / **not validated** = runs, but not shown to do its job;
**doc** = the module docstring's own status line; **?** = no status recorded (trust the example plan's run). [n] =
the number of reference plans that use a name or module.

## A. Which primitive for which action

| action | use first | also / one-offs |
|---|---|---|
| plan structure + plan-time gate (any new or rebuilt plan) | `SP` stageplan: `SP.Stage(name, [SP.Move / SP.Hand / SP.Home / SP.Raw], entry=, exit=, choices=)` -> `SP.plan(stages)`; Moves plan from obs at step start (armplan `posture="adl"`, per-geom keep-outs, `settle=True`); then `tools/gate.py <plan.py> --task <slug>` before any simulation (reach, posture, per-geom clearance, door / drawer `sweep`, load) | `--logged <run>` for cloth / pushed-object stages; keep-out names that match nothing FAIL the gate (armplan ignores them silently) |
| tune 1-4 stage knobs (force, gain, speed, offset) automatically | `tools/search.py <spec.yaml>`: exact-resume trials from one checkpoint, stopped at the stage's decision (`run_ref.py --stop-after`), LHS + successive halving + CEM, motion checks as a hard constraint; knobs via env var, a JSON env key, or `_lib/knobs.py` `knob()` | structural failures (grasp, path, missing skill) are tuned by hand; pin the best knobs as defaults and make a full run from t = 0 |
| reach (seated) | `FH.solve` (IK, `err="final"`) + `FH.JointPath(side, knots, T)` [42]; from the lap first `JT.JointTakeoff` [12]; library `Reach` [21] | `LR` leanreach [10] if the arm wedges on the chest; `JP.JointPathReach` [10]; `TipServo` [15] closed-loop fingertip / hand point |
| pick small / boxy, carry, place | `PP.PinchShape` + `PP.PinchPickPlace(side, obj, grasp, goal, ...)` [18], `top_pinch` [5]; `trunk_hold=` when the arm needs the trunk | skills.pinch `TripodPinch` / `PinchCarry` [6-7]; `claw.ClawPickPlace` (round, from above) [4]; `grasp.select.grasp_steps` (hoigenbench/grasp/API_model.md) |
| pick a thin flat thing | `FK` flatpick (side tip pinch, < ~25 mm high) [10]; `EP` edgepinch `EdgeGrip` / `CartPath` [15] | flatpinch, slidepick (experimental), skills.slab, grasp.webpinch (thick edge) |
| bowls / rims / cylinders | skills.grasp `WrapGrasp` / `Hold` / `Release` [12-16] | one-offs: rimgrip, underrim, coverrim, cylwrap |
| carry with the object as held | `IH.measure` + `IH.wrist_for` after a short lift [8] | `level` (pinched part level); transport `Lift` / `Carry` / `Place` [10-12] |
| press a button / part | `PM.PalmPress` [6] (flat palm, force-controlled); `PT.JointPress` [3]; skills.button `JointReach` [9] | press_turn `HoldArm` [9] keeps an arm still; skills.press `Press` (no plan uses it) |
| turn a knob / key / cap | key / tab: `KP.KeyShape` + `KP.KeyHold` + `roll_knots`; cooktop knob: `KT.KnobTurn` (one-off, burner_off_pot); cap: skills.twist `TwistStrokes` [5]; child-resistant cap: `recap` [3] | `leverlift` [6] (faucet lever by contact) |
| pinch a tiny part, hold its force | `SQ.Squeeze(side, obj)` to a measured pad force [8] | pulppinch (experimental) |
| tool grip | thin handle that must not swing: `leverkey.poses`; tool off a table: `thintool`; tool by its round handle: `handle_claw`; tool under load: `powerwrap` | one-offs: toolfist (in the air only), scoopgrip, trigger (not validated), toolservo (held long tool) |
| hand-over / regrasp | scan the hold with BOTH arms' IK, taker up-first then along the object's plane; `IH.measure` after | example: reference/file_bill/handover.py |
| two-hand hold / steady | hold a light (< ~100 g) container with the other hand before working its lid; `PT.HoldArm` [9] | transport `HoldOnSupport` [6] / `Stabilise`; pairhold (experimental) |
| press-held stroke, wipe, sweep | `ForcePath(side, knots2, T, force, ...)` force-trimmed path | wipe `ForceWipe` (experimental); `wbsweep` (standing palm, partly); `trunkramp` for per-tick strokes |
| doors, drawers, lids | `dd.Leaf` + `dd.LeafPush` [3-5] (drawer_door, 12 plans) | hingedoor (partly), doorswing, barhook, skills.hinge `ContactGuard` [4] |
| pour | `PL` pour: `HookGrasp` [6] + `TiltPour` [5] | skills.pour `Pour` (no plan uses it) |
| cloth | `clothpick` `ClothPick` / `pick_steps` (flat, over a bar, heap); `clothpinch` `ClothPinch`; `clothrelease` `release_steps` | clothfold (two-hand fold on a table), hemfold, clothgrip (handful grip, experimental), garment |
| home | `JH.JointHome(side, gate=, trunk=True, retreat="up", scene=(...))` [31] | `retrace`, `softhome`; not `finehand.JointHome` [19] (no plan-time clearance check) |
| trunk lean (seated) | `SL.SeatedLean(deg)` / `lean_targets`; one posture per stage | seathinge (hip hinge, one-off); `TR.Bounded`; idlearm (not validated) |
| standing bend / low reach | `SB.Bend(spine_deg, knee_deg)` / `Unbend` | skills._lib.lowreach2 (squat / hip-hinge low reach), skills._lib.rimreach (low reach over a rim); a deep squat needs `body: {ankle: wb, ankle_ff: on}` |
| natural posture (joint ranges) | `PO.natural_solve` / `PO.choose_hold` over candidate holds (`PO.spin` about an object axis / contact, `PO.shift`); `AP.plan_path(..., posture="adl")` for goals AND path; `PO.run_flags(run)` = joint ranges + elevation | `AP.check_path(..., posture=True)` on a plan's knots |
| smooth, blended motion | `blend.flow(steps, chain)`: turns a chain of rest-to-rest `FH.JointPath` moves into one blended motion (no stop-go) | `skills.motion` `minjerk`, `PoseTrack` |

Gotchas that recur across tasks:
- **Grip effort is sticky**: a hand left idle 0.25 s or sent `Home` stays at effort 0.1 until a step writes efforts.
  `PinchPickPlace` subclasses (claw, rim), edgepinch `PinchHold` / `FlatHold`, knobturn, underrim inherit
  it: pass `effort=`. Check a run with `tools/grip_log.py <run> <obj> <R|L>`.
- **Grip force vs stiffness**: fingers are position actuators whose force cap is reached only 0.4-0.6 rad past
  contact. A carry that must not slip: over-close >= 0.6 rad, effort 1.0. A tool that must not turn: seat it on the
  palm, <= ~0.2 rad past contact, stiffness 1.5.
- **Stale driver targets**: after a joint-space skill (`FH.JointPath`, `button.JointReach`, `FH.JointHome`,
  pickplace knots) the next driver skill (Reach / Home / pick-place) starts from old targets (a 15-90 deg step in one
  tick). New code: `DS.synced(skill)` or `Step(..., DS.Sync(side))`. Do not apply it blanket to a tuned plan.
- **IK error trap** (`Kin.solve(err=)`): the legacy `pos_err_m` can read 0.1 mm for a pose 12-21 mm short. Solve
  with `err="final"` (or `ctx.kin.solve_defaults["err"] = "final"`) or recompute by FK.
- **Trunk**: one fixed lean per stage, arm knots solved on it; `LR.posture(ctx, flex=...)` is relative to the
  commanded trunk: call it once and cache it. An arm idle for a while must get its stiffness written again.
- Library `Reach` can report done with the hand under the table: put the first via in front of the table edge.
  `JointTakeoff` may switch the next Reach to another IK candidate (pin it).
- A plan-time pass is necessary, not sufficient: score poses with the whole hand shape (`PS.score`), then simulate
  early.
- Plans read their tunable knobs from environment variables with `os.environ.setdefault` (e.g. `TH`, `AZ`, `FG`,
  `PULL_*`); run reference plans in a clean environment so stray variables do not change them.

## B. What a primitive can sense (docs/CONTRACT.md section 6)

Each tick `ctx.obs` holds: `t`, `qpos` / `qvel` (joints), `root_pos` / `root_quat`, `link_pos` / `link_quat` (link
poses; link velocities only via `qvel` + the private model), `obj_pos` / `obj_quat` / `obj_vel` (6-dof),
`contacts` = every pair above 0.05 N this tick as dicts `a, b, force, point, normal` (averaged over the tick's physics
steps; the log keeps pairs > 0.001 N), `particles`, `mj_qpos` / `mj_qvel` (full state, to sync a planning model) and
`extra` (task hooks, e.g. `<bottle>_trigger_q`). `info` gives `constants`, actuator ranges / gains / `forcerange`
and `scene_xml_path`, a private scene copy for look-ahead planning (`ctx.kin` IK, `ctx.scene`); step any copy with
`hoigenbench.sim.env.physics_step`, never `mj_step`. All arrays are copies: nothing touches the live sim.
Contacts name hand links, not pads (a pad's contact counts as its anchor link). Helpers that read contacts:
`FH.link_force` [18], `PT.hand_force`, `dd.hand_force_on`, `SQ.pad_forces`, `wipe.pair_force`.

## C. Module index

### C1. `reference/_lib` (90 modules)

plans: plan.py files that import the module directly; +n = more tasks that reach it only through the plan's helper
.py files or other _lib modules ("uses _lib"). API: public names, most-used first, at most 6 (+n more); [n] = tasks
using the name; args = required ones, `...` = optional ones exist; `Name<Base>` = no own `__init__`. The module
docstrings give the full signatures and details.

| module | plans | example | status | purpose (docstring) | API | uses _lib |
|---|---|---|---|---|---|---|
| **finehand** | 65 +7 | baby_bottle | ? | plan-local helpers for fine-hand reference plans (pinch / peel / twist) | JointPath(side, knots, T, ...)[52]; keep_outs(ctx, side, ...)[52]; solve(ctx, side, pose, hand_q, ko, ...)[43]; arm_q(sol, side, ...)[39]; rot_about(axis, ang)[30]; dump_log_hook(Policy, ...)[29]; +11 | - |
| **pickplace** | 39 +29 | baby_bottle | ? | pick -> carry -> place -> release (-> home) step chains for reference plans | PinchShape(ctx, side, ...)[30]; PinchPickPlace(side, obj, grasp, goal, ...)[19]; blend_q(a, b, s)[7]; rz(deg)[5]; top_pinch(ctx, name, ...)[5]; top_pinches(ctx, name, ...)[5]; +7 | seatlean |
| **jointhome** | 36 +7 | cans_in_pantry | validated: in sim on toys_in_lidded_bin `shut_home` and dust_bookshelf `R_home`; ... | a joint-space way home with a plan-time clearance check and a soft landing | JointHome(side, ...)[39]; Traj(q0, qr, qh, q1, Tr, T, Tl, overlap, land_overlap, via) | drvsync |
| **drawer_door** | 19 +4 | cabinet_knob | ? | Drawer / door / lid helpers for reference plans | pad_frame(ctx, side, hand_q, ...)[17]; pad_pose(pf, c, d, f_w, ...)[17]; LeafPush(side, leaf, q_target, d_fn, hand_q, ...)[8]; Leaf(ctx, name)[6]; rot_about(axis, ang)[6]; joint_q(ctx, name)[4]; +6 | - |
| **press_turn** | 18 +14 | baby_bottle | ? | Press / turn / knob helpers for reference plans | HoldArm(side, ...)[9]; JointPress(side, point, normal, parts, done, ...)[6]; Wait(T, ...)[5]; down_press_poses(ctx, side, point, toward_body, ...)[5]; q_extra(name, ...)[4]; hand_force(ctx, side, parts)[3]; +5 | - |
| **stageplan** | 18 +1 | cabinet_knob | validated: opt-in; validated on close_shower_curtain (copy reproduces 88.78) and ... | a stage-graph plan template: stages that plan from the MEASURED state, check it on entry / exit, and pin ... | Move(name, side, ...)[19]; Stage(name, items, ...)[19]; Raw(step, ...)[18]; plan(stages)[16]; Home(name, side, ...)[7]; Flag(key)[7]; +13 | armplan,finehand |
| **palmpress** | 17 +3 | baby_bottle | ? | a force-controlled flat-palm press DOWN on a part | flat_q(side, ...)[12]; heel_local(ctx, side, hand_q)[11]; PalmPress(side, point, parts, done, ...)[8]; plan(ctx, side, point, ...)[4]; plan_contact(ctx, side, point, ...)[4]; reach_target(plan_fn)[4]; +2 | finehand,press_turn,seatlean |
| **armplan** | 15 +17 | cereal_milk | ? | a plan-time arm planner: exact IK goals, a collision-checked blended joint path, and a feasibility report | plan_path(ctx, side, goals, ...)[15]; table(rep, ...)[9]; path_step(side, plan_fn, ...)[5]; settle_goal(ctx, side, goal, ...)[3]; carry_goals(ctx, side, obj, obj_poses, ...)[2]; fk(ctx, side, q, ...)[2]; +4 | finehand,posture |
| **edgepinch** | 15 +10 | burner_stir | doc: not validated: NOT yet shown to hold a piece | edge pinch of thin flat pieces (a plate's overhang, a card's flap, a rim) | CartPath(side, waypoints, T, ...)[10]; arm_only(ctx, side, q, ...)[7]; EdgeGrip(ctx, side, ...)[6]; set_key(key)[5]; PinchHold(side, grip, obj, key, ...)[4]; held(key)[4]; +4 | finehand,pickplace |
| **pour** | 14 +1 | bottle_backpack | ? | Pour helpers for reference plans: grasp a container -> carry -> tilt-pour about its outlet -> tilt back ... | obj_frame(ctx, name)[11]; rot_about(axis, ang)[9]; HookGrasp(side, obj, shape, ...)[7]; level_yaw(R)[7]; bar_hook_shape(ctx, side, radius, ...)[7]; bar_view(ctx, obj, ...)[6]; +11 | - |
| **tipservo** | 13 +4 | cereal_milk | stage-validated: on toothpaste_brush (lid tab flip, brush-handle approach) | closed-loop fingertip / hand-point placement | TipServo(side, wps, pt_loc, hand_q, ...)[16] | finehand,pickplace |
| **seatlean** | 12 +59 | cabinet_knob | ? | a held seated forward lean on the trunk lane | lean_targets(ctx, deg, ...)[11]; SeatedLean(deg, ...)[7]; plan_lean(ctx, ok, ...) | - |
| **jointtakeoff** | 12 +3 | cereal_milk | validated: in sim on toys_in_lidded_bin's `shut_reach`; used in toys_in_lidded_bin | a joint-space take-off from the lap to an elbow-out pre-reach posture | JointTakeoff(side, ...)[11]; path_gap(ctx, side, q0, q1, ...)[1] | armguard,drvsync |
| **jointpath** | 12 +1 | baby_bottle | ? | a planned joint-space reach to a known IK posture | JointPathReach(side, target, ...)[12] | - |
| **squeeze** | 11 +6 | deck_from_box | validated: on two parked dev stages only | Squeeze a closed PINCH to a measured per-pad force and hold it there | Squeeze(side, obj, ...)[9]; pad_forces(ctx, side, obj, digits)[5]; PadSqueeze(side, obj, ...)[1]; press_dirs(ctx, side, ...) | finehand,inhand |
| **flatpick** | 11 +4 | deck_from_box | validated: on the tv_remote remote only | pick a THIN object (< ~25 mm high) lying flat on a table | LazyHandTo(side, q_fn, ...)[11]; TipShape(ctx, side, w, ...)[6]; side_pinch_steps(side, obj, ...)[5]; dims(ctx, obj)[4]; plan_side(ctx, side, obj, ...)[3]; Monitor(side, obj, key, ...)[2]; +3 | finehand,inhand,posescore,squeeze |
| **posescore** | 10 +25 | clean_mirror | plan-time only: planning aid, plan-time only (no sim validation) | Plan-time pose-family scoring | score(ctx, side, ...)[12]; row(tag, r)[8]; gap(k, A, B)[3]; plane_gap(k, G, n, d)[2] | - |
| **inhand** | 10 +13 | clean_mirror | validated: on file_bill only | Re-plan a carry from the object as the hand REALLY holds it | measure(ctx, side, obj)[11]; wrist_for(X, p_obj, R_obj)[11]; slerp(Ra, Rb, f)[8] | - |
| **posture** | 9 +23 | clean_mirror | ? | plan-time naturalness for arm postures: cost, review-style sustained flags, a natural IK wrapper, a hold ... | natural_solve(ctx, side, goals, ...)[5]; spin(goal, point, axis, degs)[4]; posture_terms(...)[2]; posture_cost(...)[2]; flags_of(terms)[2]; choose_hold(ctx, side, cands, ...)[2]; +9 | armplan |
| **leanreach** | 9 +3 | cereal_milk | validated: in sim on toothpaste_brush's squeeze hold only | wedge-free reaches by a small trunk adjustment searched at plan time | posture(ctx, ...)[8]; trunk_q(ctx)[4]; trunk_names(ctx)[2]; guard(ctx, side, ...)[2]; gap_mm(ctx, side, ...)[2]; search(ctx, side, poses, ...)[2]; +2 | armguard,posescore |
| **knobs** | 9 +1 | cabinet_knob | validated: on lamp_bulb stage 1 (finds a hand-tuned thumb force window) ... | one documented way for a plan to read tunable parameters from outside | knob(name, ...)[10]; env_name(name); used() | - |
| **drvsync** | 8 +35 | cans_in_pantry | validated: in sim on a free-space repro; opt-in | drop the stale state of reach.ArmDriver before a driver skill | synced(skill, ...)[6]; sync(ctx, side, ...)[5]; Sync(side, ...); stale(ctx, side); watch(...) | - |
| **padpinch** | 7 +3 | cabinet_knob | validated: opt-in; validated on the hair_dryer v3 unplug ONLY (3 of 3 starts, ... | Pull-stable precision pinch on small rigid boxes: pads on FACE CENTRES, every phalanx clear | obj_pose(ctx, obj)[7]; plan(ctx, side, half, axis, ...)[6]; PadSeat(side, obj, grasp, key, ...)[4]; PadHold(side, obj, grasp, key, ...)[4]; PadPinchPull(side, obj, grasp, key, ...)[3]; HandGeoms(ctx, side)[1]; +5 | finehand,pickplace |
| **clothpinch** | 6 +2 | hang_coat | validated: bench-validated on a FLAT towel only (3 of 4 starts); bar and heap ... | a reactive thumb-index pinch on CLOTH (flex) that presses, gathers a fold, squeezes and holds it by ... | cloth_verts(ctx, cloth)[6]; plan_pinch(ctx, side, p, n, u, ...)[4]; unit(v)[3]; ClothPinch(side, cloth, key, n, q_open, ...)[1]; open_shape(ctx, side, w0, ...)[1]; lift_knots(ctx, side, plan, offsets, ...)[1]; +7 | edgepinch,finehand,pickplace |
| **claw** | 6 +1 | cans_in_pantry | ? | palm-down whole-hand grasp from above (Feix 11 power sphere / "claw") for round and ellipsoid objects ... | ClawPickPlace(side, obj, grasp, goal, ...)[6]; ClawShape(ctx, side, axes, ...)[3]; top_claw(ctx, name, side, ...)[3]; CylClawShape(...)[1]; ellipsoid_of(ctx, name) | pickplace |
| **cylwrap** | 5 +3 | cabinet_knob | stage-validated: validated on the wash_mug mug, LEFT hand, dev stage only | Held-cylinder side wrap with an opposed, palm-clear thumb | grip_forces(ctx, side, obj)[6]; CylWrap(ctx, side, radius, height, ...)[5]; in_hand(ctx, side, obj)[5]; CylGrasp(side, obj, wrap, ...)[4]; CylHold(side, obj, ...)[4]; slip(ref, now)[3]; +4 | finehand |
| **clothpick** | 5 +1 | hang_coat | partly: bench-validated, right body hand: flat towel on a table (2 and 15 cm ... | a cloth pick that works from several cloth states | Release(...)[5]; pick_steps(side, cloth, plan_fn, ...)[3]; ArmTrim(side, pinch, knots2, ...)[1]; ClothPick(side, cloth, key, n, q_open, ...); fold_between(V, pa, pb, n, ...) | clothpinch,finehand |
| **leverlift** | 5 +1 | bottle_backpack | ? | push a hinged lever along its arc by hand contact on its trailing face, e.g. lift a single-lever faucet ... | Lever(ctx, fixture, ...)[6]; LeverPush(side, lever, plan, q_target, parts, ...)[6]; planned_reach(side, lever, q_target, ...)[4]; contact_frame(ctx, side, mode, ...)[2]; plan_push(ctx, side, lever, q_target, ...)[2]; pinch_q(ctx, side, ...)[1]; +4 | press_turn |
| **wipe** | 5 +1 | clean_mirror | doc: experimental: EXPERIMENTAL, not validated in a scored run | Wipe / sweep / scrape helpers for reference plans | pair_force(ctx, a0, b0)[4]; hand_frame(ctx, side, q)[2]; surface_keep_outs(ctx, side, tool, ...)[2]; FlatShape(q, approach_dir_local)[1]; flat_wrist_pose(fr, point, fdir_world, ...)[1]; hand_force(ctx, side, obj)[1]; +4 | - |
| **retrace** | 4 +1 | baby_bottle | validated: on file_bill's left arm only | Wedge-free arm return: retrace the arm's own way in | Retrace(side, ...)[5] | finehand |
| **armclear** | 4 | hang_coat | ? | Whole-arm clearance for a plan | home(side, ...)[4]; trunk_box(ctx, ...)[1]; limit_trunk(ctx, ...)[1]; boxed(skill, box)[1]; lean(ctx, ...)[1]; reach(side, goal, ...)[1]; +4 | armplan,finehand,jointhome |
| **keypinch** | 3 +5 | peel_carrot | stage-validated: validated on the door_locks tab (stage only) | Key (lateral) pinch: the thumb pad on the RADIAL SIDE of the index's middle (or proximal) phalanx, the ... | KeyShape(ctx, side, ...)[5]; KeyHold(side, shape, obj, key, t, ...)[3]; roll_knots(ctx, side, P, pivot, axis, degs, hand_q, ko, ...)[3]; roll_pose(P, pivot, axis, deg, ...)[2]; arm_row(ctx, side, q)[1] | edgepinch,finehand |
| **forcepath** | 3 +4 | clean_mirror | validated: on wipe_spill only | Force-trimmed joint path: a FH.JointPath whose knots are blended between TWO pre-solved chains (A = ... | ForcePath(side, knots2, T, force, ...)[5] | finehand |
| **flatpinch** | 3 +3 | staple_papers | doc: the FREE-EDGE pinch LIFTS a piece | palm-up flat pad pinch of a thin flat piece at a free edge | PalmPinchShape(ctx, side, ...)[1]; Grip(shape, ...)[1]; FlatHold()[1]; keep_outs(ctx, side, ...)[1]; scan(ctx, side, shape, c, n, d, w, ...)[1]; plan_edge(ctx, side, obj, c, n, d, ...)[1]; +11 | edgepinch,finehand,pickplace |
| **slidepick** | 3 +1 | pack_handbag | experimental: lift + carry work, in-hand drift does NOT meet 5 mm / 5 deg | method (c) for a thin object lying flat away from the table edge | slide_pick_steps(side, obj, ...)[3]; Monitor(side, obj, key, ...)[1]; plan_rake(ctx, side, obj, ...)[1]; Rake(side, obj, st, over_fn, ...); nearest_edge(ctx, cxy); geom(ctx, obj, ...); +1 | edgepinch,finehand,flatpick,flatpinch,inhand,pickplace,posescore |
| **clothgrip** | 3 | hang_coat | experimental: 1 of 3 cloth states | a reactive HANDFUL grip on cloth (flex) by an in-hand re-grip: from a pinch that holds the cloth, the ... | ClothGrip(side, cloth, key, q_open, q_fist, ...)[1]; StrokeLoad(side, key, stroke_fn, hand_q, wall, cloth, ...)[1]; shapes(ctx, side, ...)[1]; geo(ctx, side, q_open, q_fist)[1]; hand_forces(ctx, side, objs)[1]; pair_force(ctx, a_names, b_names)[1]; +12 | clothpinch,finehand,posture |
| **clothrelease** | 3 | hang_hand_towel | ? | let go of a pinched cloth so that it stays where it was placed | release_steps(side, cloth, pinch, after, ...)[3]; live_frame(ctx, side, ...)[2]; ThumbFirst(pinch, ...) | clothpinch,finehand |
| **knobturn** | 3 | burner_off_pot | ? | a horizontal (cooktop) knob turned by a skirt pinch with regrips | KnobTurn(side, knob, ...)[2]; SkirtGrip(ctx, side, ...); knob_geo(ctx, name); knob_q(ctx, name); box_of(ctx, name, ...); knob_keep_outs(ctx, side, name, ...); +5 | finehand,pickplace |
| **scoopdig** | 3 | cabinet_knob | validated: bench-validated in the rice_to_pot scene (overrides), right body ... | Scooping with a held, handled tool under load | wrist_pose(ih, p, R)[2]; release_steps(side, tool, q_open, ...)[2]; ToolPath(side, tool, poses, T, ...)[1]; pose(p_mouth, psi, ...)[1]; dig_poses(bed_c, bed_z, ...)[1]; grasp(ctx, side, obj, handle, ...)[1]; +3 | axialpush,cylwrap,finehand,powerwrap,stageplan,toolfist |
| **softhome** | 3 | dust_bookshelf | stage-validated: on pack_handbag's two mid-task homes; not in any default plan | soft landing for the library Home (opt-in; the library Home is untouched) | SoftHome(side, ...)[3] | - |
| **standbend** | 3 | produce_to_crisper | validated: as a pure bend only | Explicit standing bend / squat with a prescribed posture | Bend(...)[3]; Unbend(...)[2]; plan_bend(ctx, spine_deg, knee_deg, ...) | - |
| **thintool** | 3 | scrape_scraps | partly/plan-time only: pick + carry validated on the scrape_scraps fork ONLY; the hold FAILS ... | pick a thin tool (fork, spoon, table knife) lying flat on a table and test the hold under a tip load | cur_wrist(c, S)[2]; Monitor(side, tool, key, ...)[1]; pick_steps(info, side, tool, ...)[1]; BoxFist(ctx, side, obj, handle, ...); rot_deg(Ra, Rb); overhang(c, tool); +3 | finehand,flatpick,forcepath,inhand,jointtakeoff,leverkey,toolfist |
| **armguard** | 2 +21 | dust_bookshelf | experimental: removes the wedge force but NOT validated (both test stages broke) | Upper-arm / forearm clearance from the trunk in plan-time IK | Guarded(skill, ...)[1]; with_guard(ctx, side, ...)[1]; gaps(ctx, side)[1]; trunk_geoms(ctx, ...); trunk_guard(ctx, side, ...); solve(ctx, side, pose, ...); +1 | posescore |
| **toolfist** | 2 +9 | dog_food_bowl | validated: in the air on the slice_tomato knife only | oblique power grip (fist) on a thin tool handle held FREE IN THE AIR | ToolFist(ctx, side, obj, handle, ...)[6]; SeatSqueeze(side, obj, q_start, dirs, ...)[4]; ang_deg(Ra, Rb)[2]; grip_forces(ctx, side, obj)[1]; unit(v); torque_budget(ctx, side, obj, hc, axis, ...) | finehand |
| **standbal** | 2 +2 | take_out_sweater | ? | standing reach with a plan-time balance check + pieces of a hand-to-hand pass of a held soft item | check_knots(ctx, knots, ...)[2]; TrunkTo(...)[1]; Clearance(ctx, side, hand_q, boxes, ...)[1]; trunk_names(ctx)[1]; pinch_pose(loc, c_w, u, a)[1]; pass_search(ctx, giver, taker, locG, locT, ...)[1]; +14 | edgepinch,finehand |
| **powerwrap** | 2 +1 | rice_to_pot | validated: bench-validated, right body hand: 22 mm round handle 1.8 N m pitch <= ... | tool power grip that holds under load | digit_forces(ctx, side, obj)[3]; pick_steps(side, obj, grasp_fn, ...)[3]; WrapServo(side, obj, q_start, dirs, ...)[2]; plan(tf, ...)[2]; contact_table(ctx, side, obj, hc, tip, palm_face)[1]; finger_press_dir(tf, q, X, f, ...) | stageplan,toolfist |
| **tooltip** | 2 +1 | wallet_card_cash | ? | an absolute wrist goal computed from a nominal or once-measured in-hand pose leaves the arm's static ... | ToolTipServo(side, tip_fn, target_fn, key, ...)[2] | padpinch |
| **apreach** | 2 | produce_to_crisper | ? | PinchPickPlace whose REACH (start -> pre -> grasp) is planned by _lib/armplan.plan_path | APReachPP(...)[2]; joint_path_fn(ctx, side, names, q0, knots, T)[2] | armplan,pickplace |
| **flappinch** | 2 | trim_leaves | ? | SUPPORT-THEN-CLOSE pinch of a floppy thin flap, and its hold | FlapPinch(side, grasp, frame_fn, key, entities, ...)[2]; FlapHold(side, grasp, frame_fn, key, entities, ...)[2]; flap_grasp(ctx, side, half, frame, ...)[1] | finehand,padpinch,tooltip |
| **hingedoor** | 2 | milk_to_fridge | partly: STAGE-validated on milk_to_fridge only; wide open NOT working | open a hinged appliance / cabinet door by its bar handle while standing, swing it wide, close it | JointHome(side, ...)[2]; configure(...)[2]; setup(ctx, ...)[2]; Rest(T)[1]; ArcPush(side, key, q_target, ...)[1]; BarPush(side, ...)[1]; +25 | drawer_door |
| **level** | 2 | baby_bottle | validated: on baby_bottle's cap only | Levelling a pinched object in the hover | level_rotation(z_obj, z_goal, ...)[2]; rotate_about(p, R, c, dR) | - |
| **rimgrip** | 2 | microwave_leftovers | doc: not validated: NOT YET A WORKING CARRY | one-hand RIM grip of a round bowl | rim_grasps(ctx, side, obj, azimuths, ...)[2]; InRimShape(ctx, side, obj, ...)[1]; InRimCarry<InRimPickPlace>[1]; RimShape(ctx, side, obj, ...); RimPickPlace(side, obj, grasp, goal, ...); RimPair(obj, goal, ...); +7 | finehand,pickplace |
| **seathinge** | 2 | microwave_leftovers | ? | a seated forward lean that hinges at the HIPS | SeatedHinge(hip_deg, ...)[2]; hinge_targets(ctx, hip_deg, ...)[1]; assumed_qpos(ctx, hip_deg, ...)[1]; assumed(ctx, hip_deg)[1]; pelvis_pitch_deg(ctx, ref_quat) | seatlean |
| **trunkramp** | 2 | dust_bookshelf | validated: in sim on dust_bookshelf's `R_dust` only | Bounded trunk for per-tick tracking skills | plan(ctx, side, wrist_at, t0, t1, ...)[2]; Bounded(skill, ...)[1]; split(windows, ...)[1]; TrunkRamp(names, ts, Q, report, binding); box(ctx, ...); hold_posture(ctx, side, poses, prev, ...) | leanreach |
| **twohandlift** | 2 | hang_coat | ? | standing TWO-HAND garment lift over a support, placement, balance-checked withdrawal | WaitAll(keys, ...)[2]; Hold(T, ...)[2]; TwoHand(cloth, holds, ...)[2]; over_support(top_z, near_y, far_y, lead, follow, ...)[1]; unit(v) | clothpick,clothpinch,finehand,standbal |
| **leverkey** | 1 +3 | yogurt_spoon | validated: on the yogurt_spoon spoon only | key pinch on the END of a flat tool handle with the thumb laid ALONG the handle as a lever | poses(ctx, side, end_w, x_w, ...)[1] | keypinch |
| **griphold** | 1 +2 | cereal_milk | experimental: mixed bench result, NOT validated | Grip-hold: keep a grasped object held through lift / carry / shake / turn / use | sense(ctx, side, obj)[1]; GripHold(side, obj, ...); bench_hold_factory(...) | - |
| **loadhold** | 1 +2 | cereal_milk | experimental: bench 2 of 5 load cases improved, no task run | This module scores a hold by statics BEFORE the reach is planned | Contact(p, n, ...); Hold(key, contacts, digits, ...); load(F, at, ...); gravity(mass, com, ...); capacity(contacts, wrenches, ...); pinch_cands(ctx, side, c, faces, axis, ...); +5 | armplan,finehand,griphold,inhand,pickplace,posture |
| **idlearm** | 1 +1 | cereal_milk | not validated: runs, not validated as a fix | Keep the IDLE hand where it hangs in the WORLD while the trunk moves | IdleHold(side, ...)[2]; after_step(...)[1] | - |
| **pulppinch** | 1 +1 | wring_sponge | experimental: not validated in sim | Pulp pinch: pads placed FLAT, pulp to pulp, opposed through the object's centre | PulpShape(ctx, side, ...)[2] | pickplace |
| **thinsheet** | 1 +1 | wallet_card_cash | validated: bench-validated, right body hand: a 0.8 mm card flat on the table ... | thin rigid sheets and tabs: press-and-slide to the table edge + edge pick; anchored tab seat | edge_pick_steps(side, obj, ...)[1]; PadSlide(side, obj, key, plan, remaining, ...); AnchorTabSeat(...); plan_sheet_pinch(ctx, side, half, at, pose, ...); slide_posture(ctx, g, ...); flat_posture(ctx, side, ...); +4 | finehand,flatpinch,padpinch,pickplace,sheethold,slidepick |
| **toolservo** | 1 +1 | wash_mug | partly: validated on the sweep_floor broom (dev runs) | a HELD long tool's frame driven along a pose path with continuous feedback | ToolServo(side, poses, T, frame, solve, ...)[2]; contact_force(ctx, a_names, b_names)[1] | finehand |
| **underrim** | 1 +1 | scrape_scraps | ? | palm-up "fingers under a rim / flared wall, thumb on top" hold (plate, covered bowl) | UnderShape(ctx, side, ...)[2]; GraspFrame(ctx, obj, az_deg, r_edge, ...)[2]; RelPose(ctx, shape, G, ...)[2]; ThumbHold(side, obj, plan_fn, key, ...)[2]; roty(a)[2]; compose(A, B)[2]; +5 | finehand |
| **barhook** | 1 | produce_to_crisper | stage-validated: dev-validated on the dishwasher door only | overhand hook of a horizontal bar handle with a narrow finger gap, pull along a bottom-hinged door's ... | hq(q, ...)[1]; HandQ<WS.HandTo>; Wait(T); Say(tag, ...); piv(ctx); rot(q); +8 | drawer_door,standbend,tipservo,wbsweep |
| **bipour** | 1 | soda_pour | ? | The receiver hand: (pre steps, e.g. armclear.lift_off) -> library Reach to a low side wrap (azimuth ... | Receiver(ctx, side, obj, toward, ...)[1]; tilt_pose(p0, R0, toward, tilt_deg, r_base, ...) | armclear,pour |
| **blend** | 1 | hang_coat | ? | A staged plan (Step chain of FH.JointPath, each a minimum-jerk rest-to-rest move + a hold) is stop-go: ... | flow(steps, chain, ...)[1]; creep_in(steps, name, s, ...)[1]; law(dt, T, r0, r1, ...); Flow(...); flow_class(); limit_cost(ctx, side, ...); +1 | finehand |
| **clothfold** | 1 | fold_towel | ? | two-hand cloth work on a table: a mirrored corner pick and a fold | ClothGeom(const, V0)[1]; Wait(T, ...)[1]; plan_pinch(ctx, side, p, n, u, ...)[1]; wrist_knots(ctx, side, plan, offsets, ...)[1]; arc_offsets(travel, ...)[1]; both_held(ctx, ...)[1]; +4 | clothpick,clothpinch,finehand |
| **counterhold** | 1 | unwrap_bandage | ? | Two-hand counter-hold: one hand keeps a thin plate / sheet / held item STILL while the other hand peels, ... | HoldWatch(key, ...)[1]; ShapeHold(side, shape, key, entities, ...)[1]; ArmKeep(side, key, ...)[1]; LeafFollow(side, key, target_fn, angle_fn, tip_fn, q_goal, ...)[1]; hand_box(ctx, side, pose, ...)[1]; edge_hold(ctx, side, pose, half, ...)[1]; +6 | finehand,padpinch |
| **coverrim** | 1 | microwave_leftovers | ? | one-hand rim grip of a COVERED flared bowl (thumb pad on the cover's top, finger pads under the flared ... | CoverRimShape(ctx, side, obj, ...)[1]; CoverRimCarry<RG.InRimCarry>[1]; cover_bowl(ctx, obj) | finehand,rimgrip |
| **doorswing** | 1 | produce_to_crisper | ? | standing pull of a hinged door by its handle bar past a self-close zone, balance-aware | Door(c, q0, p_handle, R_handle, ...)[1]; DoorFramePath(door, q, p0, R0, wps, p_end, R_end, ...)[1]; NetGuard(side, parts, axis_fn, ...); CatchLean(...); unit(v); Rz(a); +7 | - |
| **gate** | 1 | clean_mirror | validated: opt-in; validated on close_shower_curtain (copy reproduces 88.78) and ... | plan-time check of EVERY stage's FULL motion before any sim (reach, posture, per-geom clearance, load ... | set_state(ctx, ...)[1]; LoggedCtx(run, ...); env_ctx(slug, ...); logged_ctx(run, ...); clearance(ctx, side, knots, T, ...); eval_move(ctx, st, mv, ...); +3 | armplan,stageplan |
| **handle_claw** | 1 | sweep_crumbs | stage-validated: one tool, pan-only stage | a tool lying on a table taken by its round handle from above and CARRIED (claw.ClawShape on the bar) | bar(ctx, obj, station_m)[1]; shape(ctx, side, obj, station_m, ...)[1]; spec(ctx, obj, station_m, ...)[1] | claw,pour |
| **laundryxfer** | 1 | load_washer | ? | standing laundry transfer on the body | HingeDoor(ctx, door)[1]; HandTo(side, hand_q, ...)[1]; solve_knots(ctx, side, poses, hand_q, ...)[1]; door_open_steps(ctx, side, door, ...)[1]; sweep_steps(ctx, side, pts_reach, pts_sweep, pts_out, palmar_w, f_w, ...)[1]; Until(fn, ...); +11 | edgepinch,finehand |
| **loopgrip** | 1 | trim_leaves | ? | Finger-loop tool grip: the thumb through one loop of a pair of scissors and the index finger's middle ... | Stroke(side, tool, fam, ...)[1]; full_q(side, q)[1]; wrist_pose(G, p_tool, R_tool, ...)[1]; tool_pose_now(ctx, tool)[1]; hinge_deg(ctx, tool)[1]; hand_at(fam, th_deg)[1]; +14 | - |
| **pairhold** | 1 | microwave_leftovers | experimental: seated bench passed 5/5 with a small bowl; standing not passed | two hands on ONE object: a plan-time closed-chain solve (`plan_pair`) + a run-time reactive hold ... | Knot(c, rel, ...)[1]; PairMove(plan, ...)[1]; hold_rel(half, ...)[1]; hand_shape(...)[1]; plan_pair(ctx, knots, ...)[1]; obj_pose(ctx, obj)[1]; +11 | armplan |
| **ratchet** | 1 | sharpen_pencil | experimental: sharpen_pencil dev runs only, bench NOT run | Reactive turning strokes with a re-grip | RatchetTurn(side, obj, counter, axis_fn, hand_closed, hand_open, ...)[1]; rel_axis_increment(Ro_prev, Rc_prev, Ro, Rc, d); own_axis_increment(R_prev, R, d) | finehand |
| **recap** | 3 | pill_organizer | doc: opt-in | recap / screw-down of a child-resistant (push-and-turn) cap at a person-like rate | ThreadReader(cap)[3]; phased(Base)[3]; seated_fn(cap, ...); ordinary(ctx, side, cap, bot, shape, pfx, after, ...) | - |
| **ringpull** | 1 | soda_pour | ? | A fingertip slid UNDER a stay-on tab's flicked-up ring and lifted about the rivet, closed loop on the ... | RingPull(side, can, tab, key, plan_fn, ...)[1]; GroupStiff(group, s, until)[1]; ring_frame(ctx, can, ...)[1]; finger_frame(kin, side, ...)[1]; claw_q(side, ...)[1]; plan_wrist(ctx, side, can, hand_q, ...)[1]; +1 | padpinch,pour |
| **scissorhold** | 1 | trim_leaves | ? | keep loop-held scissors (loopgrip.py: thumb + index through the loops) usable through a cut cycle | OpenHold(side, tool, fam, q_goal, until, ...)[1]; wedge_family(kin, side, tool, fam, ...)[1]; pitch_play(kin, side, tool, g, ...); in_hand_pitch(ctx, side, tool, R_ref) | loopgrip |
| **scoopgrip** | 1 | burner_stir | ? | grips of a thin bar END (a spoon / tool handle) from geoms, plan-time | Under(kin, q0, ...)[1]; rot(i, ang)[1]; Tri(kin, q0, ...) | - |
| **trigger** | 1 | clean_mirror | doc: not validated: run once on wipe_spill | squeeze a spray bottle's trigger with the index (+ middle) of the hand that holds the bottle | TriggerSqueeze(side, bottle, ...)[1]; NeckGrip(ctx, side, bottle)[1] | finehand,inhand,toolfist |
| **axialpush** | 0 +3 | cabinet_knob | validated: bench-validated, right body hand: 6 N in a cross recess 3 s (wobble ... | Firm arm push along a held tool's axis | AxialPush(side, knots, T, tool, ...)[1]; push_gate(ctx, side, q, p_world, axis, F, ...)[1]; tare(ctx, side, ...)[1]; axial_force(ctx, tool, others, axis, ...)[1]; release(side, tool, ...)[1]; push_bias(ctx, side, p_world, F_world, ...); +2 | finehand |
| **keyseat** | 0 +2 | wallet_card_cash | validated: bench-validated on the yogurt foil tab (pull) and a card (hold); NOT ... | Firm key-pinch SEAT / HOLD / PULL on a small or thin part: a foil tab, a plug body, a card | KeySeat(side, shape, key, face_fn, t, entities, ...)[1]; PalmHold(side, key, plan, entities, ...)[1]; poses(ctx, ks, face, t, ...)[1]; about(p_wrist, c, R_rel)[1]; palm_plan(ctx, side, p, heading_deg, ...)[1]; Leveler(...); +2 | finehand,padpinch,thinsheet |
| **sheethold** | 0 +2 | wallet_card_cash | experimental: bench 1 FAILED, bench 2 PARTIAL | moment-capable thin-sheet / tab holds | Sheet(c, n, ax, ...); TabSeat(side, tab, grasp, key, part_pose_fn, ...); patch(c, ...); plan_sheet_hold(ctx, side, sheet, load_wrench, ...) | loadhold,padpinch,pickplace |
| **garment** | 0 +1 | take_out_sweater | ? | Garment handling on the body: a hold on a folded / hanging garment whose cloth has cloth-on-cloth ... | GarmentPick(side, cloth, key, n, q_open, ...)[1]; digit_force_on(ctx, side, digit, objs)[1]; pick_steps(side, cloth, plan_fn, ...)[1]; kabsch_rms(V, V0)[1]; hold_stats(V, V0, z_ref)[1]; reach_table(ctx, rows, ...) | clothpick,clothpinch,finehand |
| **rollhold** | 0 +1 | cabinet_knob | doc: plan-time + sim bench on dry_pot_towel's rested pan ... | thumb-around power grip on a BOX stick handle (pan / pot handle), opt-in, new module | BoxFist(ctx, side, obj, handle, ...)[1]; contact_report(tf, q, X) | finehand,toolfist |
| **tabpeel** | 0 +1 | yogurt_spoon | ? | two-hand PEEL of a tab / flap off a surface | TabPeel(side, key, grasp, frame_fn, front_fn, entities, ...)[1]; KeyGrasp(ctx, side, frame, t, at, ...)[1]; side_pinch(ctx, side, half, frame, origin, sign, phis, hand_axis, ...)[1]; yogurt_frame(ctx, ...)[1]; yogurt_front(ctx, ...)[1]; yogurt_obstacles(...)[1]; +1 | finehand,keypinch,keyseat,padpinch |
| **wbsweep** | 0 +1 | produce_to_crisper | partly: validated (one standing pose) | one-hand whole-body palm sweeps WITH hand orientation | Done(key); OneHandOri(...); WB(side, fn, T, name, ...); HandTo(side, q, ...); flag(k); dw_bar_point(ctx, q_rad, x, ...) | - |
| **hemfold** | 0 | - | ? | a wrist turn-over for cloth folds on a table + a closed-loop hem sweep | HemSweep(side, cloth, plan, V0, ex, ey, ...); turn_schedule(n, deg, ...); turn_knots(ctx, side, plan, offsets, axis, ang, ...); digit_total(ctx, side, digit, objs); make_total_pick(...); hem_pick_steps(side, cloth, plan, ...); +3 | clothfold,clothpick,clothpinch,finehand |
| **towelhand** | 0 | - | experimental: opt-in, not used by any plan | a towel-holding hand wiping the OUTSIDE of a round vessel at stations round its wall | Coverage(rb, pot_const, ...); StationWipe(side, key, G_fn, hand_q_fn, frame_fn, dims_fn, wall, cloth, ...); palm_in(G, radial_w, ...); face_pose(G, R, pt_w); wall_point(p, Rp, dims, az_deg, z, off); scan(ctx, side, G, hand_q, ko, p, Rp, dims, azs, z, ...) | clothgrip,finehand,pour |
### C2. Core library entry points (`hoigenbench.*`; 28 modules)

Names that reference plans import or use ([n] = plans), else the module's classes. grasp rows: only modules plans
import, plus api / select (usage: hoigenbench/grasp/API_model.md).

| module | plans | example | purpose (docstring) | entry points |
|---|---|---|---|---|
| skills.executor | 88 | baby_bottle | Plan executor: steps in lanes, contact-event transitions, failure recovery, compiled into Policy.act at ... | Step(name, skill, lane, ...)[87]; Plan(...)[76]; Skip()[16]; Retry(step, ...)[6]; PlanExecutor(info, plan, ...)[1]; +2 |
| skills.kin | 81 | baby_bottle | Whole-arm kinematics on the policy's private model, with keep-outs | Pose(p, R, ...)[83]; KeepOut(kind, params, ...)[9]; rotvec(R)[8]; expmap(w)[1]; +3 |
| skills.reach | 61 | baby_bottle | Reach: transport one hand to a wrist pose (or a moving goal) with a coarticulated hand preshape | commanded(ctx, names)[42]; write(ctx, q)[38]; ArmDriver(side)[31]; Home(side, ...)[27]; Reach(side, goal, ...)[21]; blend(a, b, s)[9]; +30 |
| skills.context | 60 | baby_bottle | What every skill sees and returns: SkillContext, Skill, Status | Status<enum.Enum>[66]; Skill()[61]; SkillContext(info, ...)[4]; +1 |
| skills.motion | 34 | baby_bottle | Motion generation: smooth tracks and overlap blending, for the velocity feed-forward servo (API.md 4.5) | minjerk(u)[29]; minjerk_vel(u)[1]; PoseTrack(p0, R0, ...)[1]; +11 |
| skills.transport | 18 | baby_bottle | Moving a held object: lift, carry to a pose, place on a surface, stabilise (hold still against another ... | Lift(side, obj, ...)[12]; Carry(side, obj, goal, ...)[11]; Place(side, obj, spot_xy, ...)[10]; HoldOnSupport(side, obj, ...)[6]; Present(side, obj, goal, ...)[4]; support_force_ext(ctx, obj)[1]; +8 |
| skills.grasp | 16 | baby_bottle | Grasp skills: close a preshaped hand on an object, gated on contact, then hold with regulated grip; ... | Hold(side, obj, shape, mass_kg, ...)[16]; Release(side, obj, shape, ...)[16]; WrapGrasp(side, obj, shape, ...)[11]; +3 |
| skills.button | 14 | burner_off_pot | Fixed-button press with a fingertip | JointReach(side, goals, ...)[11]; point_q(side)[9]; finger_frame(ctx, side, ...)[6]; tip_site(side)[2]; press_poses(ctx, side, point, normal, ...)[2]; part_force(ctx, side, parts)[2]; +3 |
| skills.events | 9 | baby_bottle | Predicates on the context, for step triggers, `until` conditions and failure detection | held_for(pred, seconds)[10]; stationary(obj, ...)[7]; all_of(...)[3]; thread_free()[1]; cap_seated(...)[1]; any_of(...)[1]; +12 |
| skills.pinch | 9 | baby_bottle | Precision grasps on small objects: tripod and pad pinches, and carrying a light free object in them | TripodPinch(side, obj, shape, ...)[8]; PinchRelease(side, obj, ...)[8]; PinchHold(side, obj, ...)[7]; PinchCarry(side, obj, goal, ...)[7]; sync_driver(ctx, side, p, R, ...)[1]; +2 |
| skills.standing | 7 | door_locks | Standing adaptations of the skill library: reach, grasp and home at a counter for the standing body ... | trunk_box(ctx, ...)[4]; tilt_pose(P, c0, tilt_deg)[2]; com_height(ctx)[1]; adapt_plan(plan, ...)[1]; adapt(gs, ...)[1]; lean_targets(ctx, ...)[1]; +18 |
| skills.twist | 6 | baby_bottle | Turning things about an axis with a pinch: strokes with regrasp, counter-twist by the other hand, thread ... | TwistStrokes(side, obj, axis_fn, shape, ...)[6]; stroke_start_az(ctx, side, obj, shape, ...)[5]; seat_approach_pose(ctx, side, obj, mate, shape, ...)[3]; ThreadSeat(side, obj, target_obj, axis_fn, shape, ...)[3]; frame_view(c, axis, radius, ...)[1]; seat_window(ctx, side, obj, mate, shape, ...)[1]; +11 |
| skills.hinge | 5 | milk_to_fridge | Hinged leaves pushed by a hand: room doors, cabinet doors, lids | stance_margin(ctx)[4]; ContactGuard(side, parts, ...)[4]; HingeLeaf(ctx, name)[1]; LetGoRegulator(leaf, ...)[1]; LeafSettle(leaf, ...)[1]; GuardedProgress(T, ...)[1]; +9 |
| grasp.api | 3 | liquid_medicine | hoigenbench.grasp API: the contract between the object catalog, the grasp family planners and the bench | release_key(name, ...)[3]; family_tune(mod, ...)[2]; catalog_object(name, ...)[1]; +34 |
| grasp.families.handle | 3 | door_locks | Handle family: grasps of handles and operable fixture parts, and their actuation | grasp_steps(obj, name, side, ctx, ...)[2]; knob_frame(ctx, name)[1]; KnobLateralPlanner(ctx, side, name, T)[1]; +52 |
| grasp.protocol | 3 | liquid_medicine | The bench protocol: the steps the bench appends after a family's grasp (API.md section 3) | SetFlag()[4]; +14 |
| grasp.families.power | 2 | baby_bottle | Power grasps: whole-hand wraps of upright round bodies with either hand, sized from the object's ... | choose_wide_shape(ctx, side, shape, goal_fn, obj, ...)[2]; +16 |
| grasp.select | 1 | toilet_flush | Family selection: which family planner grasps an object for an intent, from the families' own ... | grasp_steps(obj, name, side, ctx, ...)[1]; +3 |
| grasp.webpinch | 1 | shelve_book | the "web" pinch of a thick flat object at a free edge (a book's spine, a tray's rim, a board's edge) | WebPinchShape(ctx, side, thick, ...)[1] |
| skills._lib.rimreach | 1 | fill_bathtub | Standing low reach OVER A RIM with a supporting hand | RimReachPlanner(ctx, ...)[2]; solve(pl, targets, com_ap, ...)[1]; RimReach(segments, ...)[1]; RimRise(...)[1] |
| skills._lib.lowreach2 | 0 | - | Two-hand (or one-hand) squat / hip-hinge low reach with keep-outs and palm vias | KeepOutMixin(); OneHandKO(ctx, ...); TwoHandKO(ctx, ...); LowReach2(targets, ...); Rise2(...); +3 |
| skills.grip | 0 | - | Grip-force regulation for a held object, as people do it: a reusable skill for any grasp and hand | GripSpec(obj, ...); GripCommand(grip, alpha, releasing, ...); GripRegulator(info, spec); TwistGripSpec(radius, ...); TwistGrip(spec, af0, dt) |
| skills.hand | 0 | - | Hand shapes as one aperture scalar, for any grasp type, both hands, the subject's own hand | HandShape(kind, side, radius, ...); HandModel(info, side) |
| skills.padgrip | 0 | - | Pad-force grip regulation for a two-sided pinch | PadForceGrip(side, obj, shape, ...); PadHold(side, obj, shape, w, ...); +6 |
| skills.pour | 0 | - | Pour from a held container into a target, closed-loop on the fill level | Pour(side, src, dst, ...)[1]; +1 |
| skills.press | 0 | - | PRESS: a digit pad presses a button to its actuation point, holds until the result shows, then lets go ... | ThumbIK(ctx, side); Press(side, obj, button_local, ...); +1 |
| skills.scene | 0 | - | Scene model: the objects as a policy can know them, from info / obs / the scene XML copy | ObjectView(name, kind, mass, height, profile, ...); SceneModel(info, ...); +1 |
| skills.slab | 0 | - | Flat-object (slab) grasp: pick a remote / phone / slab lying flat on the table the way people do, by ... | SlabShape(ctx, side, obj, ...); SlabGrasp(side, obj, shape, ...); DigitForce(ctx, side, thumb_vec, ...); SlabTilt(side, obj, shape, ...); SlabRegrip(side, obj, shape, ...); SlabPinch(side, obj, shape, ...); +15 |
## D. Known open limits

- **Arm tracking**: the hand is 3-8 mm off plan in the final approach. Causes: trunk-servo sag, the arm servo under
  load, IK posture jumps (44-51 mm), the plan's IK residual. An opt-in fix, `Reach(track={...})`, brings the median to
  1.6-3.0 mm without changing success, but adds a 1.5 mm hand twitch on the first tick and a sharper lift at the grasp
  reset; it is not used by the reference plans, which were tuned on the sagging hand. The library `Reach`'s per-tick
  IK can whip the trunk (Chest-vs-Hips 174-272 deg/s): check with `tools/trunk_rate.py`; measure tracking with
  `tools/track_run.py` + `tools/track_report.py`.
- **Solves hold at the official start only**: most reference plans are tuned to the exact official starting state;
  perturbed or held-out starts (`hgb taskcheck --starts`, `run_ref.py --start h1`) often fail.
- toolfist: load limit ~0.75 N m about the handle (cuts <= 4 N near the heel); set-down not validated.
- thintool: the hold fails a tip load; the chef's knife pick fails; `work_hold` / `BoxFist` never run in simulation.
- slidepick: in-hand drift does not meet 5 mm / 5 deg.
- hingedoor: wide open not working. armguard applied plan-wide broke both test stages.
- jointhome: its default `retreat="forearm"` is less tested than `"up"` / None.
- Docstring status vs use: edgepinch ("NOT yet shown to hold a piece") is imported by 15 plans, rimgrip ("NOT YET A
  WORKING CARRY") and wipe ("EXPERIMENTAL") by 2 each: trust the example plan's run.
- Seated thigh-thigh and standing knee-pair forces are collider artefacts (`tools/trunk_episodes.py --legs`).
- Cloth: folding in thirds, laying cloth over a bar, a hand-to-hand pass of a garment and an honest pinch of knit
  cloth from a crumpled heap are not solved (see the unsolved tasks in `tasks/catalog.yaml`).

## E. Grasp library (`hoigenbench/agents/reference/grasps.py`)

`grasps.py` turns "which grasp, on which part of which object" into numbers for the hand. It returns **hand targets**
(actuator name -> PD target, rad; `*_curl` is the curl tendon) and **wrist poses** (position and rotation of the
`RightHand` / `LeftHand` link) for your own arm IK. It never moves anything: the controller still plans the arm,
times the motion and sets grip and stiffness. Tests: `tests/test_grasps.py`.

**Taxonomy.** `TAXONOMY[n]` holds the 33 types of the GRASP taxonomy (Feix et al., IEEE THMS 2016): name, `kind`
(power / intermediate / precision), `opposition` (palm / pad / side), thumb abducted or adducted, the virtual fingers
and the digits in contact, and `validated`. Look types up with `TAXONOMY[n]` or `by_name("Tripod")`.

**Frames.** The hand frame is the `{Side}Hand` link: palm normal -z, thumb -y, fingers -x (right) / +x (left). An
object is described by `axis` (unit vector), `center` (a point on the axis at its base) and `radius`. A contact region
is `(h, az)`: the height along the axis from `center`, and the azimuth in degrees round it.

| call | returns |
|---|---|
| `shape(gtype, side, radius, close=0..1, squeeze=0, **opts)` | hand targets; `close` 0 = preshape for the transport, 1 = pads meet the object; `squeeze` (rad) presses past contact |
| `palm_frame(gtype, side, axis, center, radius, region=(h, az), **opts)` | `(wrist_pos, R_world_hand, info)` at contact |
| `approach(..., standoff, press, lift)` | standoff pose, final pose, approach direction (the palm normal) and an over-and-down waypoint; `at(s)` interpolates |
| `REGIONS[...]` | named contact regions: `bottle.body`, `bottle.body_natural`, `cup.body`, `cap.side` |
| `VARIANTS[...]` | tuned recipes, each a pair of `shape` / `place` keyword sets (`cup`, `cup_natural`, `bottle_natural_L`, `bottle_inline_L`, ...) |
| `thumb_comfort(q, gtype=)`, `clamp_thumb(q, envelope=)` | thumb envelope check / clip |
| `VALIDATION[n]` | the evidence behind each `validated` flag |

How each family is computed: wraps (types 1-5) fit each finger's phalanges round a circle of the object's radius
(chord model); tripod (14) and pad grasps (9, 24, 33, 27, 12) solve IK for the pads on the side wall, spread round it,
pads facing the axis, every joint at least 6 deg inside its range and the thumb inside its envelope; power sphere (11)
is placed from above. Tripod options: `preload=(thumb_m, fingers_m)`, `roll` in [-1, 1] (in-hand roll up to 25 deg),
`variant="screw"`, `axis_tilt_deg` / `axis_tilt_dir_deg`. Wrap options: `thumb="natural"`, `thumb_pre_deg` /
`thumb_close_deg`, `rim_h`, `index="straight"`, `palm_pull`.

```python
from hoigenbench.agents.reference import grasps as G
ap = G.approach(1, "L", axis=bottle_axis, center=bottle_base, radius=0.034,
                region=(0.045, az), standoff=0.04)               # az: the side the hand comes from (G.azimuth_toward)
pre  = G.shape(1, "L", 0.034, close=0.0)                          # during the reach to ap.pre_pos
grip = G.shape(1, "L", 0.034, close=1.0, squeeze=0.25)            # after the straight move to ap.pos
```

What is validated (the placement and shape pick up and hold a free object in a standalone test, pads on):

| type | status | evidence |
|---|---|---|
| 1 Large Diameter | validated | bottle r 34 / cup r 33.5 mm after a 10 cm free lift; left bottle lifted and tilted 60 deg at 4 azimuths |
| 3 Medium Wrap | validated | free 0.5 kg bottle, both hands |
| 9 Palmar Pinch, 33 Inferior Pincer | validated | free rod r 8 mm, closed and lifted 5 cm |
| 24 Tip Pinch | validated | rod r 6 mm; on r 3-4 mm the contacts are only 130-150 deg apart |
| 11 Power Sphere | validated | from above, spheres r 35-40 mm, 10 cm lift (r 30 mm: only 2 fingers touch) |
| 14 Tripod | validated | threaded cap presented upright, 6/6 including a 60 deg turn; free cap lift + carry 3/3 |
| 2 Small Diameter | static | holds a fixed rod; a free 18 cm rod is knocked over by the approach |
| 27 Quadpod, 12 Precision Disk | shape only | the solve works, but the index never touches the free object |
| others | data only | taxonomy entry only |

**Thumb envelopes** (`THUMB_ENVELOPES`): *functional* (default; Hume et al. 1990: thumb MCP ~21 deg, IP ~18 deg
across 11 everyday tasks), *power* (IP <= 45 deg, MCP >= -9 deg; loaded jar twisting reaches IP 36-86 deg), *pad* (IP
down to -15 deg, opposition up to 54 deg, flags the "hitchhiker" pattern), *twist*. `thumb_comfort(targets, gtype=n)`
also flags any two joints within 6 deg of their limits. These check *commanded* targets: on a 68 mm bottle the contact
pushes the measured thumb CMC to about 41-45 deg abduction whatever is commanded.

**Known limits**: quadpod and precision disk do not reach the object with the index; small diameter has no
free-object pass; the approach can push tall thin objects over; the cup needs a tuned recipe (a plain wrap's thumb
lands on the rim); a free 3 g cap stays in the pinch only at light preload (about 6 mm, 3-7 N per tip).

**Model-facing option**: `hgb agent <task> --grasp-library` gives the model under test `hoigenbench.grasping`
(`hoigenbench/grasping.py`), a documented facade generated from `grasps.py` at workspace build time that adds
`suggest()`, `to_action()` and `blend()`; API.md section 9 in the workspace is its guide.

## F. Test benches

**Skill acceptance harness** (`hoigenbench/harness/`, `hgb skilltest`): a test is a declarative YAML spec (a scene,
per-seed placements, a plan built from skills, success items), run on tuned and held-out seeds through the official
runner, with the no-glue audit on every run and human-likeness metrics (grip / load, slip, smoothness, joint margins)
in the report.

```
hgb skilltest list                                       # shipped specs (hoigenbench/harness/specs/)
hgb skilltest show cap_pinch_carry                       # params, seeds, steps, success items
hgb skilltest run cap_pinch_carry --tag base --jobs 2    # tuned + held-out seeds -> results/harness/<spec>/<tag>/
hgb skilltest search bottle_wrap_lift --params h,approach_up --budget 12 --pop 4 --jobs 2
```
The spec keys are documented in `hoigenbench/harness/spec.py`, the expression vocabulary in `hoigenbench/harness/plan.py`.

**Grasp bench** (`hoigenbench/grasp/`, `hgb grasptest`): one catalog describes every graspable object of the 100
tasks (`hoigenbench/grasp/catalog.yaml`, with sourced dimensions and masses); family planners (power, precision,
flat, handle, and `legacy` = the skill library) propose a grasp of any catalog object with either hand, and one
standard bench measures it across objects, hands and perturbed starts. The contract is `hoigenbench/grasp/API.md`.

```
hgb grasptest check                                      # catalog entries valid? family modules honour the contract?
hgb grasptest list                                       # catalog objects x each family's applicable() score
hgb grasptest --object soda_can_12oz --family power --side R --seeds 1-8 --run my_dev --jobs 3
hgb grasptest matrix --run matrix_v1                     # every benchable object x every applicable family, both hands
```
Results go to `results/grasp/bench/<run>/`. `hgb grasptest --help` lists the other subcommands.
