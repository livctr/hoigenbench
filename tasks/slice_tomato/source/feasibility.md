# slice_tomato: feasibility (2026-11-15; pending_physics)

## 1. Reach (source/reach.yaml)

| contact | side | kind | class |
|---|---|---|---|
| take_tomato | L | power | B |
| steady_tomato | L | pinch | A |
| take_knife | R | power | A |
| cut_grip | R | power | B |
| lay_knife | R | power | A |

All class A / B (taskcheck). A knife handle along y (tip away) with the palm down was class D at every
spot tried (wrist deviation 200+ mm error), so the knife lies across the body and the cutting grip runs forward-right
at ~30 deg with the palm turned down-in (class B).

## 2. Why pending_physics (the gap)

Cutting separates material. MuJoCo 3.14 and 4.0.1 have no separation; a soft explicit contact pair has a mass-scaled
force that cannot follow a sourced cutting curve; emulated cutting
with welds or hooks is not allowed; a slotted "cut-front" tomato was rejected. On 3.14 the blade stops on the rigid stand-in (fake `rigid_stop_3_14`: 27.6 points, no cut).

Planned physics (what the rubric expects): a tomato the blade passes through under a sourced cutting force, the slices
separating and staying on the board; the rubric reads only the tomato's frame, the knife's frame and contacts, so it
runs on that scene unchanged.

## 3. Light-part check

Not limiting (pending for separation anyway). The tomato (123 g) and the knife (165 g) are not light.

## 4. Sources

Tomato 66 mm / 123 g: USDA SR Legacy 11529 (U). Knife and board: the catalog (Victorinox Fibrox 8 in; cutting_board).
No sourced slicing force for a chef's knife on a tomato was found (searched "tomato cutting force"; probe skin-puncture
values 3-8 N, U): C3's cap is chosen.

## 5. Items nobody has passed yet

All (no policy, and no cut is possible on 3.14).

## Fracture rig (2026-11-21): the cut is built (stress-driven fracture)

**Scene change (task.yaml):** tomato = `f7_cuttable` (catalog
tomato_rigid shape and mass as a bonded lattice of 16 slab cells along its local x, pitch 4.1 mm), knife =
`f7_blade_tool` (catalog chefs_knife_8in with a wedge blade, blade friction 0.3 chosen); `pending_objects` dropped.
Model, sources, chosen numbers, limits: hoigenbench/sim/objects/_f7_fracture.py (the stress-driven fracture model).
Sections 2 and 4 above are superseded for the cut (the tomato now separates; strengths are sourced: Li 2012).

**taskcheck** (`hgb taskcheck slice_tomato --write-rest --starts`): READY,
audit OK (contact_pair:allowed 30, hook:allowed 1), objects rest, 16/16 starts, reach on v4: take_tomato B,
steady_tomato A, take_knife A, cut_grip A, lay_knife A; rubric tests 17 passed (the rubric is unchanged; the constants
keep catalog names and dims).

**Rig** (st_rig.py, authoring rig, not released; contact only; knife hand = capped PD wrench on the knife, steady
hand = a skin pad with a force cap; max |xfrc_applied| on the tomato = 0 in every run; `summ.py <name>` prints a run):

| run | what | result |
|---|---|---|
| hold | 10 N pinch on the ends, lift 49 mm, 3 s | 0 ligaments fail, bond slip 0.40 mm |
| flat20 / spine20 | knife side 16.6 N / spine 16.3 N on the top | 0 fail |
| cut10y30 | edge down, yawed 30 deg off the lattice plane, 17.6 N | 0 fail, edge stays on top |
| cut05 / cut1 / cut2 | edge-on push cap 0.5 / 1 / 2 N, 2 cm/s, aimed 1 mm off a plane | cut through (115 ligaments), 2 pieces |
| slice5o, slice8 | 4 cuts aimed at planes 2, 5, 8, 11 from the current state, push 5 / 8 N, steady 5 N | 4 cuts, 5 pieces, all on the board |
| slice3, slice4, slice5 | same, push 3-5 N, other aim offsets | 2-3 cuts only (3-4 pieces): the edge stalls on a ridge |

**Not shown / left:** the take-and-place of the tomato and the knife with hands (rigid grasps, standard); the rubric's
cut events on a real log (the tomato's logged frame is the cell next to the middle: after cuts it follows that slice;
the rubric's footprint test may need a change to read constants.fracture / extra/tomato_cut_*); the model's limits
(ridge stalls, low whole-cut force, fiber force spikes); text.md adaptation 4 and the rubric docstring still
say pending_physics.

## Fracture rig: robustness (2026-11-21)

Scripts and runs (not released): st_rig.py = the first fracture rig + the changes below, batch.sh, summ.py,
runs/*.json, tc_1.log. Contact only as before (mech force on the tomato 0).

What was wrong (three causes, all found by tracing the edge against the target plane):
1. **The rig's knife hand chattered.** Its rotation PD (200 rad/s) on the blade's thin axis was a limit cycle of
   +-2-3 deg at ~30 Hz (step response: `mode=kfree`), so the edge landed up to 3 mm off, hit ridges and gave one-step
   fiber spikes (136 MPa in the first fracture rig). WR=100 is critically damped (error 0.04 deg after 80 ms). Rig bug, not the model.
2. **The aim ignored the tomato's tilt.** The steadied tomato leans 2-5 deg about y; the first rig's aim took the interface
   centre's x and a vertical blade, so on the dome the edge landed 1.5-2 mm off the groove. `AIM3D=1` (default now)
   puts the blade IN the interface plane as it lies (rim top point, plane normal, level edge) and descends along it.
3. **The groove's outer wall was level on the dome** (builder). With the ridge measured radially, the outer cell's
   wall towards the groove rises only ~6 deg at interface 2 (dome slope 31 deg), so an edge landing 0.5 mm on the outer
   side rested there (contact normal vertical, stall at the rim top). Builder default is now `groove: level`
   (the groove floor is RIDGE below the OUTER neighbour's centre rim: both walls rise >= RIDGE over half a pitch);
   `groove: radial` is the old shape.

Results (4 cuts aimed at interfaces 2, 5, 8, 11 -> 5 pieces of 3 cells = 12.4 mm; all pieces on the board):

| variant | cuts through | planes cut | p_max MPa |
|---|---|---|---|
| old groove, WR 100, plane aim, push 2 / 3 / 4 / 5 / 8 N, aim on the plane | 5 of 5 | the 4 targets | 0.70-1.26 |
| old groove, aim 0.5-1.5 mm to the outer side (if 2, if 11) | 0 of 6 dome cuts | stall | - |
| **level groove**, push 2-8 N, aim -1.5 ... +1.5 mm off the plane (s0-s4) | 5 of 5 | the 4 targets | 0.71-1.19 |
| level groove, the first rig's vertical aim (AIM3D=0), +0.5 mm (s5) | 4 of 4 cuts | the 4 targets | 0.81 |
| level groove, aim +2.0 / -2.0 mm (half a pitch) (s6, s7) | 4 of 4 | targets / one cut on the next plane | 0.86-0.90 |
| level groove, 5 cuts at 1, 4, 7, 10, 13 (s8) | 4 of 5 | interface 13 (the end cap, 2 cells from the end) stalls | 1.08 |

Negative controls on the new shape: 10 N pinch + 5 cm lift 0 failed (bond slide 0.40 mm); flat blade 12 N, spine
13-17 N, edge-on but yawed 10 deg 12.8 N: 0 failed. Edge-on push 0.5 N and 1 N cut through (115 ligaments).
taskcheck after the shape change: READY (audit OK, rest still, 16/16 starts, reach unchanged, rubric tests pass).

Honest limits that remain:
- Aim tolerance is +-1.5 mm about a lattice plane (pitch 4.1 mm); at half a pitch the edge takes the next plane.
- The outermost interfaces (0-1, 13-14) stall: the rim there is too steep for the wedge. The rubric's 4 cuts
  >= 6 mm apart fit well inside (interfaces 2-12).
- Whole-cut force stays low: 0.5 N of push cuts through. Decision: the edge width stays 0.1 mm. Reason: per ligament the
  criterion needs 0.09 N (flesh) / 0.25 N (skin); a level edge on a full mid row would need ~1.6 N if the row shared
  the load, but rigid fibers take it one at a time (unzip). Raising the force by the edge width would need
  w_e > 0.6 mm (not a knife). Sharp-knife push cuts on tomato are of the order of 1-3 N; the rubric only penalises
  > 20 N (C3), so no item depends on it. A blade pressed any way but edge-first in a lattice plane still cuts nothing.
- The steadying pad is a rig pad (3-5 N); the rubric log has not been produced from a rig run (needs a body).

### The rubric's cut reading on rig logs (for the L1 check)

`st_rig.py` now logs the knife pose, the tomato's LOGGED frame (the lattice root cell) and the knife-tomato contact
force at 62.5 Hz, and `rubric_read()` applies the cut reading of rubric.py to them (its own FOOT_FRAC, TOP_MARGIN,
BOARD_MARGIN, CUT_SEP, OBJ_TOUCH_N and blade-edge points; the same footprint, pass rule and plane position). Left out
because the rig has no body: the E3 / E4 gates and the steadying-hand share (`steady`), and `K.touching` itself (the
rig sums contact forces between the knife's geoms and the geoms of the tomato entity's bodies, fibers included).

| run (runs/r*.json) | passes read | touched | plane positions (mm) | distinct (>= 6 mm apart) | logged frame shift | edge points in the footprint (min) |
|---|---|---|---|---|---|---|
| r0: interfaces 2, 5, 8, 11, aim +1 mm, 4 N | 4 | 4 | -20.0, -8.1, 3.9, 15.6 | 4 | <= 0.26 mm | 1, 3, 3, 1 |
| r2: same planes, aim 0, 3 N | 4 | 4 | -20.2, -8.2, 3.9, 15.5 | 4 | <= 0.32 mm | 1, 3, 3, 1 |
| r1: interfaces 3, 6, 9, 12, aim -1 mm, 5 N | 4 | 4 | -17.0, -4.3, 7.9, 20.0 | 4 | <= 0.54 mm | 1, 3, 3, 1 |

So the logged frame (root cell, in the middle piece) stays put while the steadied tomato is cut, and the outer planes
(+-20 mm) are inside the 28 mm footprint, but with a thin margin: only 1 of the 11 edge points (20 mm apart) is inside
during those passes. If a hand-held run shows the middle piece shifting by several mm, a footprint change (from
constants.fracture) may still be needed; none is planned now. Not shown: the full rubric on an env log with hands.

## v3 layout (2026-11-24)

Knife `on_table: [0.26, 0.18], yaw_deg: 90` (handle toward the person, tip away, edge right); was [0.34, 0.16] yaw 0.
Why: at the v2 lie a right-hand cutting grip is 59-318 mm out of reach at pick-up (plan-time
scans, obliquity -55..55 deg), only a side grip from above reached. At v3 the
cutting grip with the handle 55 deg oblique in the palm solves the pick and all 4 cut planes at 0.0 mm (plan
time). This supersedes the 2026-11-15 note above ("a handle along y with the
palm down was class D"): that was the grip square to the handle. Not validated: the finger closure of the oblique grip
in sim. Starts: same deltas; gaps knife-board 51-127 mm, tomato-board 29-79 mm (built scenes). Rubric unchanged.
