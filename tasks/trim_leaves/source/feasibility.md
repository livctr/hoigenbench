# trim_leaves feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

All eight declared contacts (source/reach.yaml) are class A: take the scissors, hold each of the three dead leaves
(left pinch), snip each (right hand holding the scissors on edge beside the stalk), lay the scissors down. The leaf at
the back right (leaf_1) is class A for the left hand at the official start; the text allows turning the plant.

## 2. What builds today (MuJoCo 4.0.1) and its sources

- Table, chair: drink_water's.
- plant_pot (plant_care.py): 6 in nursery pot, 152 mm rim, 135 mm, 1.2 kg (estimates in its docstring), main stem
  14 mm x 160 mm. Rests (taskcheck: drift < 2 mm).
- Scissors: a4_hinged (free base + one hinged half; an object-internal revolute, no hook). Two halves of 18 g
  each (total 36 g: estimate for 5 in scissors; the catalog's YCB kitchen scissors are 82 g at 200 mm), blades 52 mm
  long, 8 mm wide, 2 mm thick, stacked; finger loops of 5 mm bar (inner opening ~19 x 13 mm); pivot frictionloss
  0.003 N m and damping 5e-4 N m s (estimates: a light screw pivot). Audit OK, rests.
- Light-part check: a 5 N pinch on an 18 g half at solimp 0.95 and timeconst 4 ms gives ~0.2 mm of
  steady penetration (F (1-d)/d tc^2 / m): acceptable; the halves are not sub-gram.

## 3. Planned physics and the gap

- **Leaves** (pending `leaves`, builder a13_leafy_plant): each leaf a rigid blade on a stalk attached to the main stem
  by a springy joint (bending), masses 0.6-1.5 g (estimates). The rigid part builds today; it is not built because
  the leaf must also come off.
- **The gap: separation.** A stalk must part where the closing blades cross it (a cut). MuJoCo 4.0.1 has no fracture
  or cutting, and the benchmark's rules forbid emulated cutting with welds or hooks; a breakaway law inside one object
  would keep the leaf attached (not removal). So the task waits for real separation physics.
- **Light parts under a pinch**: a 0.6-1.5 g leaf blade pinched by the holding hand is the
  sub-gram case; the planned builder needs a pinch rig at the sourced mass before the task can leave pending_physics.
- **What today's engine gives** (fake `rigid_stop_4_0_1`): the blades close on the uncut stalk and stop at ~6 deg; no
  snip event fires.

## 4. Items no body has passed yet

All of them (pending_physics): X2-X5, C1-C3, C5 need the planned leaves; E2 / X1 / X6 (take and lay down the
scissors) are buildable today but untested.

## Rig 1 (2026-11-21): NOT L1 yet; stalks are cuttable strands on the shared fracture law; first full cut by closing scissor blades shown, not yet robust

Builders (new, hoigenbench/sim/objects/f8_strand.py; task.yaml NOT switched yet): `f8_leafy_plant` = plant_pot + 7
leaves, each stalk a chain of 7 bead cells (pitch 5.7 mm) bonded by `_f7_fracture.FractureHook` interfaces (4
ligaments on a ring, 4 fibers each one pitch long); `f8_scissors` = a4_hinged whose blade geoms carry the fiber bit.
Beads meet the body / table only, fibers meet blades only: a blade bears on the nearest interface's fibers wherever it
closes (v1, necks for the blade to enter, stalled when a blade landed on a bead: run c4). Strength 7.0 MPa (dry wheat
straw double-shear 6.81-7.12 MPa, a stand-in: no petiole value found), edge width 0.2 mm (chosen), kappa 2e10 (chosen).
Rig: base on a force-capped PD wrench, pivot closed by a capped
internal torque; no hand on the leaf yet.

- Rest (rest1): 307 dofs, 0 warnings, dead leaf sags 2.1 deg, nothing fails. An armature concern did not show.
- Scene fix needed in task.yaml: the blades' inner edges must lie near the pivot line (base blade y in [-7.25, +0.75]
  mm, part mirrored), as the rubric's jaw model (phi in [0, q]) assumes; today's boxes are centred (+-4 mm).
- Cut, v2 lattice, torque ramp to 0.3 N m: d5 (interface 3, 20 mm from the pivot): 4 of 4 fibers fail at 7.0-7.2 MPa
  (blade loads 3-5 N, pivot torque 0.06-0.07 N m, q 6.8 -> 0 deg), the interface separates and the leaf falls 48 mm.
  d2 (interface 1, 30 mm from the pivot, plane 1 mm off): 2 of 4 fibers fail, then the unheld stalk slips out of the
  jaws and the blades shut on nothing (leaf still attached). d1 / d3 / d4 did not run (env pool full).
- Left: a pinch stand-in on the leaf (the task's holding hand), then cut variants over interface / radius / offset /
  both hands of scissors; negative controls (pull 2 N, bend, flat / spine of a blade, closed blades pressed on);
  taking the scissors (loops) and laying them down; then task.yaml + taskcheck + the rubric's snip reading on a log.

## Rig 2 (2026-11-21): the cut is robust at the task's numerics; task.yaml switched (v2); loops NOT rigged

Rig: rig 1 + a leaf pinch stand-in and diagnostics (defaults = the
task's sim_dt and plant params); run grids grid1, grid2, grid3.
Stand-ins (rig only, contact only): scissors base on a force-capped PD wrench (5 N), pivot closed by a capped internal
torque ramp; the holding hand = two skin pads (cylinders r 6 mm) on force-capped servos (1 N each) on an x/y/z carrier
(1.5 N cap) pinching the leaf blade, which carries the clipping away (30 mm along the stalk + 20 mm up) after the cut.

- **Why rig 1's cuts were partial.** Not slipping: the blades went through the last two fibers (contact stiffness
  scales with the 36 g scissors' effective mass; at dt 2 ms the fiber contact is softer than a fiber radius at the
  2.6 N cutting force). With the pinch and dt 2 ms, solref 0.01: h1, h3 still 2 of 4 fibers. With solref 0.004
  (the stiffest at dt 2 ms): 2 of 4 cases cut at kappa 2e10 (s1_*), 0 of 3 at 4e10 (`k_*DT0002*`).
- **Task numerics** (declared in task.yaml's header): sim_dt 0.001, fiber_solref 0.002, Newton, kappa 4e10.
- **Cuts at the task's configuration (grid3, k_*)**: 11 of 11 separate (4 of 4 fibers): interface 1 at 20 / 30 / 45
  mm from the pivot, interface 2 with the blade plane -2 / +2 mm, interface 3 at 45 mm, interface 5 at 20 mm, dead
  leaves 1 and 2, a 0.3 s torque ramp, CG. Peak blade loads 2.5-13.9 N, pivot torque at the first fiber 0.06-0.12 N m, peak pressure
  7.1-8.6 MPa, q from 30 deg (first fiber at 4-12 deg) to <= 0.5 deg (the rubric's Q_OPEN 20, Q_SHUT 3 deg). The pinch
  then carries the clipping: leaf frame 29-38 mm from its node at the end, past 15 mm (DETACH_M) 0.18-0.73 s after
  the blades shut (SEP_S 1 s). Earlier, at kappa
  2e10 (grid1 + grid2, g_*): 26 of 26.
- **Negative controls (kn_*, 0 fibers fail in each):** pinch pull-away without a cut (carrier 3 N; the pads slip, the
  leaf stays on); pads squeezing the stalk end at 10 N each; closed blades pressed spine-first on the stalk (up to 10
  N); 2 N pull along the leaf; 5 N pull down; rest (dead leaf sag 1.05 deg).
- **taskcheck** (`hgb taskcheck trim_leaves --write-rest --starts`):
  see the status line; audit rule 3f passes on the task scene (fracture:allowed 1), 437 dofs, null run 181 frames
  in ~21 s.
- **Rubric hole found (fixed in task v4):** `detached` reads the leaf FRAME's distance
  to the node; the frame rides on the stalk's last cell, so bending an attached stalk moves it: a 2 N pull puts it
  23 mm away with 0 fibers failed (kn_pullx2).
- **NOT shown (L1 blockers):**
  1. The scissors in a hand: no rig of fingers in the loops (take from the table, open, close, lay down). The loops'
     inner opening is 19 x 13 mm; the body's index distal capsule is 16.6 mm across, the middle segment 19 mm: a
     finger cannot go "through" a loop, only a fingertip in it. Needs a sourced loop size for small scissors (scene
     change, AUTHORING s.3) or a reading of the text / rubric C1, then a loop rig.
  2. The scissors' pivot limit is soft (default limit solref with ~3e-5 kg m^2: q reached -14 deg under 0.3 N m in
     rig 1's c runs). The rig stops driving at q = 0; a hand squeezing the loops will overshoot unless the hinge gets
     `solreflimit` (a4_hinged passes it through) or the loops' bars stop on each other.
  3. The rubric's snip reading on a real log (in_jaws / snips need body links in the log: wait for a hand rig or a plan).
  4. The single-edge case is not characterised: one open blade pressed on a stalk above 2.6 N fails a fiber (a knife
     cut, by the law's design); the rubric only counts closing strokes.
  5. The wheat-straw strength citation is unverified (authors / moisture could not be checked).

## Rig 3 (2026-11-21): the scissors in a hand stand-in take, open, cut and lay down; leaves 1 and 2 cut cleanly, leaf 0 only with collisions; NOT L1 yet

**Scene change (task.yaml v3; taskcheck `--write-rest --starts` READY):**
- Finger loops: inner opening 22 x 22 mm (was 19 x 13), 5 mm bar; scissors now 113 x 73 mm. Source, as an aggregate
  of retail listings found by web search on 2026-11-21 (search-result summaries only; the product pages themselves
  were not opened or did not show the numbers, so treat it as weakly sourced): finger-ring inserts for hair scissors
  16-20 mm inner diameter (one maker's set: 16 / 17.5 / 19 / 20 mm; a "universal" insert 20 mm inner, 25 mm outer),
  sizing rings sold for scissor openings of 20 / 21 / 22 mm, rubber ring grips 22 mm inner. No published loop size
  for 5 in household scissors was found. Body check (task scene's colliders): thumb distal 11 mm and proximal 19.4 mm
  across, index distal 16.6 mm (tip segment 8 mm) and middle segment 19 mm, middle finger 16 / 18.2 mm: all pass 22 mm.
- Pivot end stops: hinge `solreflimit [0.004, 1]`, `solimplimit [0.99, 0.999, 0.001]`. A 10 N-per-peg squeeze on the shut
  loops now leaves q >= -0.9 deg (was -14 deg under 0.3 N m in rig 1's runs).

**Rig** (run grids c, d, e, f). No wrench on the scissors and no pivot torque: everything goes through contacts with a hand stand-in.
Cutting hand = a carrier (x / y / z, roll, in-plane tilt; force-capped position servos) with two finger pegs sized
from the body (finger: tip r 5.5, then r 8.3, then r 9.5 mm; thumb: r 5.5, then r 9.7 mm) on force-capped slides and
a palm plate 26 mm from the peg tips. Holding hand = rig 2's leaf pinch (two pads, 1 N each). The plant is yawed in
the rig so that the target stalk is square to the blade plane (the text allows turning the plant).
Sequence: peg tips into the loops of the scissors lying flat -> squeeze the loops' inner bars (5 N cap) and lift ->
roll pegs-up and let go, so that the loops slide down the pegs to the palm -> roll level (scissors hang on the pegs)
-> tilt in the blade plane -> open by pushing the loops' outer bars -> read the jaws' pose and move them around the
stalk -> close (10 N cap per peg, 1 s) -> the pinch carries the clipping away -> blade tips onto the table, let go,
withdraw the pegs.

- **Take / open / close / lay down (every run):** lifted by friction on the loops' inner bars; seated flat on the
  palm; opens to 29-38 deg at the commanded 28-36 deg (rubric Q_OPEN 20); shuts to <= 0.5 deg (Q_SHUT 3); ends lying
  flat on the table, released, at rest, pivot 0-1 deg open.
- **Leaf 1** (jaw axis 14 deg below level, stalk 42 mm from the pivot; e1-e7, e12): 8 of 8 separate the stalk (4 of 4
  fibers) at interface 1, 2 or 3; variants: target interface 1 / 2, plane -3 mm, radius 35 / 50 mm, 0.5 s close,
  28 deg opening, peg cap 6 N. First fiber at 5.4-7.2 deg; leaf frame > 15 mm from its node 0.65-1.05 s after the
  blades shut (set by the rig's carry schedule; SEP_S is 1 s). Other contacts are brushes: scissors on leaf 0's blade
  0.1-1.4 N, hand on leaf 3's blade 0.2-5.2 N (5.2 only at radius 35 mm). At a jaw axis 20 deg below level (e8) the
  scissors run into the main stem (6.9 N) and nothing is cut.
- **Leaf 2** (e10, e11): 2 of 2 separate; e11 touches nothing else.
- **Control (e9, NOCUT):** the same sequence closing in the air: 0 fibers, no plant contact.
- **Leaf 0 (the lowest leaf): NOT clean.** 4 of 18 approaches cut it (c10, d6, f2, f3), each while pushing on leaf
  2's blade (3-6 N), the main stem or the pot (up to 14 N). Its node is 25 mm above the rim, so a level approach
  puts the lower loop on the pot's rim, and a steeper one meets leaf 1 or leaf 2 (their blades droop beside it) or
  leaf 3. In several failed runs the scissors were deflected onto a neighbour (b1 and c6 cut leaf 1 instead). Untested
  and likely the answer: cut leaves 2 and 1 first (then their blades are gone), or turn / tilt the plant.
- **Where the cut lands:** 0-2 interfaces (0-11 mm) from the targeted one, from the slack of the loops on the pegs
  (rubric X3: full credit within 10 mm of the stem, 0 at 30 mm).
- **Laying down is a flop:** the scissors land at 0.5-0.9 m/s (blade tips on the table at 25 deg, then the loops drop
  ~40 mm as the pegs withdraw). A stand-in limit (straight pegs cannot lay a flat tool flat), not a scene limit.

**Still open before "ready for L1 review":** (1) leaf 0 cut without collisions (order 2, 1, 0 or a turned plant);
(2) the rubric's snip reading on a log with body links (strokes / in_jaws / snips): still not done, the rig has no
body; (3) the single open blade pressed on a stalk; (4) the wheat-straw strength citation (the PDF returned 403).

## Rig 4 (2026-11-22): all three dead leaves cut in ONE run (leaf 0 last), on the task scene as it is; rubric snip reading on the rig's physics 3/3; v4 reach A

**What changed (rig only; task.yaml v4 and the scene are UNCHANGED, no shared-library edit):**
rig 3's hand rig, extended (runs hold per-10 ms rows). The three dead leaves are cut in one run, in the order ORDER, on one plant (yawed once). The
cutting-hand carrier gains a yaw joint; between cuts it retreats, moves out to 0.26 m from the stem axis and orbits it
(a rigid rotation of the hand about the stem = turning the plant, which the text allows), then comes in radially. Each
dead leaf has its own rig 2 pinch stand-in (two r 6 mm skin pads, 1 N each, carrier capped 3 N), closing while the
scissors open; it starts the carry 0.15 s after the blades shut (q <= 3 deg), LIFTS 45 mm first (the dead leaf 0
drapes over the pot rim: a sideways carry snagged it on the rim in o2), then lays the clipping on the table 0.19 m
from the stem axis and opens. Everything else as rig 3: pegs in the loops, palm plate, no wrench, no pivot torque.

**Leaf 0 is a matter of ORDER, not of the scene.** With leaf 2 (the dead leaf above it, whose blade droops beside it)
cut first and its clipping laid on the table, leaf 0 cuts cleanly: leaf 0 separates in 8 of 8 runs with leaf 2 first
(o1, o2, o3, n1, p1, p2, p3, q1; rig 3: 4 of 18 one-leaf runs), and in 0 of 1 with leaf 0 first (o4: scissors on the
rim wall 17.8 N, on leaf 2's blade and its pinch). Runs on the task's scene (closed pot hull) with the final carry:

| run | order | leaf 2 | leaf 1 | leaf 0 | other contact during the three closes | off after shut |
|---|---|---|---|---|---|---|
| n1 | 2,0,1 | c1 | c2 | c0 | stem 0.37 N (leaf 0) | 0.79 / 0.47 / 0.79 s |
| q1 | 2,0,1, R0 42 mm | c1 | c1 | c0 | stem 0.13 N | 0.79 / 0.47 / 0.51 s |
| p3 | 2,1,0 | c1 | c0 | c1 | stem 0.27 N (leaf 1) | 0.79 / 0.79 / 0.47 s |

Each run: 4 of 4 fibers at the separating interface, first fiber at q 4.6-5.2 deg, separated at q <= 3 deg, the
scissors opened to 30.6-37.4 deg before each cut (Q_OPEN 20), peg force 18.6-20.5 N total (10 N cap per peg), pivot
q >= -0.42 deg; healthy leaves 4 of 4 intact, touched only as brushes (hand / scissors on leaf 3 or 4 <= 0.55 N, during
approaches); scissors end lying flat, released, at rest (q 0-2.6 deg; the lay-down is still rig 3's 0.9-1.0 m/s flop).
Diagnostic only (not the task scene): an open-top pot collider (hull to the soil, walls solid; rig flag OPEN=1) gives
the same result (p1, p2, 2,1,0: leaf 0 at c1 with no other contact): the pot's convex hull is NOT what blocked leaf 0.
Older carry (clipping held in the air 12 cm out; o1-o3): all three still separate, but the next approach pushes the
held clipping (2-3.5 N) and o2's leaf-0 clipping slipped out of the pinch at the rim: the reason for lift + lay aside.

**Rubric snip reading on the rig's physics**: a hybrid log in
which the scissors' pose, the pivot angle and the three dead leaves' frames are the rig's simulated rows (mapped from
the rig's plant frame into the task's), the hands synthetic (right hand on the scissors from the pick-up to the
release, thumb / index / middle contacts; left hand on each leaf while its pinch stand-in touches it); then
tasks/trim_leaves/rubric.py as is. n1, p3, q1: 3 strokes, each with the stalk in the jaws under the blocking-angle
rule (17-53 frames), each leaf detached within SEP_S (0.47-0.79 s): **X2 20 / 20 (3 of 3 dead snips), X3 5.43 / 6.00 /
6.00** (cut points 2-16 mm from the stem), X4 6 / 6. The C items, E5 / E6 / X6 and X5 are NOT read here (synthetic
hands; see the open points). In o1 (old carry) leaf 2's snip was rejected: off 1.05 s after the stroke > SEP_S: the
reason the carry now reacts to the shut.

**v4 reach** (current body = v4 defaults): `hgb taskcheck trim_leaves --write-rest --starts` (rig 3):
all 8 declared contacts A. Plus the rig's own snip poses
(reach run o1): the reach.yaml snip model (power grip on the
scissors on edge, palm normal = the rig's measured jaw bisector, 14-20 deg below level, p 6 cm behind the cut) with
the plant turned so the cut stalk points to azimuth 60 / 90 / 120 deg: leaf 2 A / A / B, leaf 0 A / A / B, leaf 1
A / B / B: every dead leaf has an A turn (60 deg).

**Stalk strength citation verified**: Tavakoli, Mohtasebi, Jafari (2008),
CIGR Ejournal vol. X: wheat straw shear strength 6.81-7.12 MPa at 10.24 % moisture w.b. (abstract read).

**Open (not success-gating):** (1) X5: leaf 0's clipping stays on the lower pad when the pinch opens and lifts (ends
84 mm up); leaves 1 / 2 lie on the table but their frames sit 35 mm up (the drooped rigid blade props the stalk end), above
X5's 3 cm: a possible rubric question (frame height vs a drooped clipping lying on its blade), not a CHOICE yet.
(2) The rig's hand items (C1 thumb / finger in the loops, C3 finger clearance) are stand-ins; C1 readings need a body
log. (3) Lay-down flop (stand-in). (4) The single open blade pressed on a stalk (rig 2) still not characterised.
