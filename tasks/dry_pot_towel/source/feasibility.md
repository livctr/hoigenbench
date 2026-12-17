# Feasibility: dry_pot_towel (ADL-057), PENDING_PHYSICS

2026-11-14. Rigid parts on MuJoCo 3.14 (the repo), body v3, seated at drink_water's table; the towel
planned on MuJoCo 4.0.1 (a4_cloth).

## 1. Reach (source/reach.yaml, hoigenbench/taskkit/reach.py -> validation/seated_reach.py)

| contact | hand, kind | point (world) | class |
|---|---|---|---|
| take_towel_at_bar | R pinch | (0.38, -0.06, 0.66) | A |
| grasp_pot_handle_rack | L power | (-0.15, 0.106, 0.783) | B |
| hold_pot_drying | L power | (-0.12, 0.10, 0.93) | A |
| dry_outside_base (pair: hold) | R palm | (0.0, 0.27, 0.99) | B |
| dry_outside_near_wall (pair) | R palm | (0.0, 0.17, 0.95) | A |
| dry_inside_floor (pair) | R palm | (0.0, 0.27, 0.90) | B |
| dry_inside_far_wall (pair) | R palm, palm tilted 45 deg into the pot | (0.0, 0.29, 0.94) | B |
| set_pot_on_table | L power | (0.05, 0.126, 0.826) | B |
| hang_towel_over_bar | R pinch | (0.385, -0.04, 0.72) | A |

First run (taskcheck reach 19:58): the far inner wall wiped with a flat palm facing +y at (0, 0.33, 0.93) was class C;
the text therefore has the left hand tip the pot toward the person, and the contact is the palm angled 45 deg into the
pot at (0, 0.29, 0.94) (class B). Every required contact is class A or B. The drying
contacts are representative points of the wiped surfaces (the pot held in front at chest height), not the full set.

The towel bar sits right of the knees: its left bracket at x 0.166, the towel's edge at x 0.182; the right thigh's
bounding spheres reach x ~0.15 (scene probe), so the hanging towel clears the
thigh by ~2-3 cm at rest. A swinging towel may touch the thigh (a legs-towel contact would count against C4).

## 2. Rigid parts on 3.14 (no mechanism)

There is no mechanism: the drainer and the bar are static fixtures (a4_static: visible, colliding, furniture contact
parameters), the pot is a free catalog object (grasp_object saucepan_2qt). Taskcheck: the scene builds, the audit is
clean after reset (110 allowed contact pairs), and the upside-down pot rests on the drainer's two wires (drift < 2 mm,
turn < 2 deg over the null run; one pot-drainer contact pair carrying its 8.4 N weight). Builder note: a4_props
_geoms indexes size[2] for every part type, so a capsule needs a 3-number size ([r, half, 0]); task.yaml does that.

Perturbed starts (taskcheck --starts): first draft turned the pot alone on the wires (yaw +-15 deg): 4 of 16 starts
(s1, s6, h4, h6, yaw 7.5-10 deg) slid 3-11 mm (the 20-sided rim lands corner-first on a wire at some yaws). The
drainer now turns with the pot as one rigid pair (perturb.py): 16 / 16 starts build, audit clean and rest still.

## 3. Planned physics (the towel) and its gaps

- **Model**: a4_cloth (hoigenbench/sim/objects/a4_flex.py): a 2D flexcomp, 15 x 23 vertices over 0.406 x 0.660 m
  (2.9 / 3.0 cm), 0.10 kg, edge equality (inextensible), contact / edge impedance solref 0.004 1, solimp 0.99 0.999
  0.001, priority 1 (skin-towel friction = the skin's), friction 0.3 against the bar and furniture (builder default,
  unverified), selfcollide "auto" (the towel folds onto itself around the hand and inside the pot: needed), shape
  hang_over the 12.5 mm-radius bar. The builder refuses MuJoCo < 3.16.
- **Standalone 4.0.1 rest check** (body solver options: implicitfast,
  CG 300, noslip 10, air): see section 3.1.
- **Gaps** (text.md adaptation 6): no bending stiffness (a wad of towel in the palm has no body; the towel cannot be
  pushed into the pot's corner by its own stiffness, only by the fingers); no stretch; no absorption or wetness (the
  "dry" items are a coverage proxy); a 3 cm grid limits how tightly the towel follows the 19 cm pot's inside and the
  hand's fingers; a pinch that raises a fold from a flat towel needs ~0.75 cm (a pad rig), so the towel is caught where
  it hangs (a layer hanging below the bar can be pinched from both faces, a hanging-edge rig: held at 1.5 cm grid).
- **Cost** (estimate from earlier cloth measurements): the
  body alone 1.7 ms/step; + a 441-vertex towel 15 ms/step at rest, 3-5x more while a hand presses it (50-70 ms/step).
  This towel has 345 vertices (selfcollide adds +2-42 %): ~12-17 ms/step at rest and ~40-90 ms/step while wiping. A
  60 s episode (30,000 steps) is then ~20-45 min of wall time in one process: an official gate of 1 + 8 + 8 starts is
  ~6-13 h of one core.

### 3.1 Standalone 4.0.1 rest check

The planned towel (the exact a4_cloth points and triangles of task.yaml's pending params) over a 12.5 mm-radius capsule
bar, the table top beside it, 3 s from rest:

| measure | value |
|---|---|
| compiles on 4.0.1 / finite | yes / yes |
| lowest vertex start -> end | 0.382 -> 0.379 m (it stays on the bar) |
| mean vertex displacement | 4.5 mm |
| max displacement at 0.5 / 1 / 1.5 / 2 / 2.5 / 3 s | 14 / 9 / 16 / 5 / 13 / 6 mm (a slow sway) |
| max vertex speed at 3 s | 0.11 m/s |
| cost | 8.9 ms/step standalone (no body), 252 contacts |

So the towel hangs on the bar under the body's solver. It still sways at 3 s (0.11 m/s) even with air: E7's "still"
test (every vertex < 2 cm/s for 0.5 s, the kit default) may wait several seconds after a real hang-back; if a real
run shows the sway does not die out within the episode, SETTLE_V is the item to revisit (change rule (c), with the
log as evidence).

## 4. Items no body can pass yet

All items: the towel does not build before the 4.0.1 flip, so E2 (towel taken), E4 / E5 (dried), E7 (towel back) and
everything gated on them cannot happen; E3 (pot lifted by its handle) and E6 (set down upright) are rigid and could be
attempted on 3.14 with a scene without the towel, but no policy exists. Specific doubts: the handle grip of the
inverted pot from above (class B) with a 0.86 kg pot on a 15 cm lever (grip / load for a stick handle is not sourced:
C6's band is chosen); the turn of the pot in the left hand from inverted to upright (a wrist rotation of ~180 deg about
the handle: forearm pronation / supination range, not checked); keeping the towel between the palm and the metal
(C3) with no bending stiffness.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Core rig (bar settle): the 0.406 x 0.66 m, 100 g towel over a 12.5 mm CYLINDER bar, kicked 0.1 m/s, gamma 1/s. It stays draped, the ends hang 0.300 / 0.302 m, and every vertex is under 2 cm/s from 5.0 s. 2.0 ms/step.
- **Result: hang-back core PASS.** Before conversion:
  - the scene's a4_static towel bar is a CAPSULE of r 12.5 mm and would drop the towel (F1), so it must be a cylinder part;
  - wiping inside the pot with a hand-held towel is not screened;
  - gamma was not yet in the scene.


## Conversion to draft (2026-11-15, MuJoCo 4.0.1, standard solver, no glue)

- **Scene.** The towel is now real: `a32_cloth` (base a4_cloth, the same 15 x 23 grid, 0.10 kg) with vertex damping
  gamma = 1/s (hoigenbench/sim/objects/a32_cloth.py). Cloth-cloth contact is off: the
  rubric reads coverage and the hang, not layers. Physics: standard air, CG 300, noslip 10.
- **Bar.** The towel bar is a CYLINDER r 12.5 mm spanning x 0.16..0.61 (was a capsule, which a flex falls through:
  F1 above).
- **Pot start.** The pot is built 2 mm above the wires (z 0.8720, was 0.8700). At 0.3 mm, under standard air, its rim
  jammed onto the 6 mm wires during the initial settle: 3 mm penetration and 44.7 kN of opposed wall-wire forces at
  rest (pot probe variants with no air, or z 0.871-0.874, rest at 8.4 N = m g). All 16
  perturbed starts now rest at 8.4 N.
- **Initial settle.** `episode.init_settle_s: 8`: built in an analytic fold, the towel needs ~5-7 s to come to rest
  (max vertex speed < 2 cm/s from 5.2 s). The settle runs once per
  scene before the episode, and is cached.
- **Null run** (taskcheck, after the settle): every towel vertex drifts <= 0.3 mm over 3.5 s, max speed <= 3 mm/s.
  Towel-bar contact 1.27 N, the towel touches nothing else. Cost 3.1 ms/step at rest next to the seated body (89
  contacts).
- **Fakes** now start from the real rest log (the towel's real constants and settled vertices); F.graft is gone.
- **taskcheck --write-rest --starts:** READY. Success 100, 21/21 exploits, 16/16 starts rest, 26 tests.
- **Still open** (not rigged): wiping inside the pot with a hand-held towel (3 cm grid, no self-contact, so the bunched
  towel can pass through itself); the pickup off the bar; the hang-back by a hand. The cloth screen's core rig showed the static
  hang-back core only.

## Wipe and bar rigs (2026-11-16, MuJoCo 4.0.1, the task's physics block, no body, no glue)

Rig scripts: a wipe rig, a bar rig (towel off the bar / back on it) and a thin-wall test; runs w_* (wipe),
b_* (bar). The pot, the towel and the bar are built by the
task's own builders. The hand stand-ins are rig-only (never in the task scene):
- a skin CYLINDER "fingers" pad (r 11 mm, 6 cm long; the four fingers together);
- a skin cylinder "thumb" (r 8 mm) on a slide that clamps one hanging half of the towel against the fingers' side
  with 4 N;
- skin cylinder pinch pads (r 6 mm, 5 cm long, 6 N);
- all on force-capped position servos.

### Finding 1: the pot's 3 mm box walls let the towel's edges through (scene change: a rolled rim)
- **The test.** MuJoCo 4.0.1 collides a 2D flex with a BOX only at its vertices, but with a CYLINDER by its elements.
  The thin-wall test drops the task's towel (2.9 x 3.0 cm grid) on a 3 mm box blade placed between two vertex rows: it
  falls through (ends at z -12 m, 0 contacts). A 1.5 mm cylinder at the same place catches it (56 contacts).
- **The consequence.** The catalog saucepan's wall is 20 boxes 3 mm thick. With the bare box rim, the wiping hand
  drew the towel over the rim and 42-56 towel edges ended crossing the wall below the rim.
  The towel locked to the pot and the hand stalled:
  - w_in3: inside coverage 56 %;
  - w_out3: outside coverage 40 %;
  - 30-100 N of contact.
- **The change (task.yaml).** The pot's catalog entry is inlined unchanged, plus 20 rim cylinders along the walls' top
  edges, r 1.5 mm = half the wall (a rolled rim, flush with both faces). This follows the same rule as the cylinder
  bar.
- **Rubric.** Role 'rim' parts are not read by pot_geometry, so the rubric is unchanged.
- **Re-check.** `hgb taskcheck dry_pot_towel --write-rest --starts` READY:
  - audit OK, the pot and the towel still, 16/16 starts, 23/23 exploits, reach 9/9 A/B, 28 tests;
  - the pot now rests on the wires 1.1 mm higher (origin z 0.8708, was 0.8697);
  - the 'catalog' check now reads "skip, no catalog references", because the entry is inline.
- **Residual risk.** The handle is still a box. One outside run that swept within 20 deg of the handle (w_out3r) put
  the towel through the handle box, with a solver blow-up of 1-20 kN on the pot. The final outside runs keep 35 deg
  away from the handle.

### Wipe inside and outside (X3 / X4, C3): RIGGED with the rim
- **The hold.** The towel hangs over the fingers (the builder's hang_over shape round them) and the thumb clamps it.
  The pot is fixed in space, which stands in for the left hand holding it by the handle.
- **Inside** (w_in4r, w_in5r; pot upright).
  - The hand lowers the towel into the pot; its hanging halves pile on the floor.
  - It presses the pile at the centre and round the floor ring.
  - It presses the fingers radially out against the inner wall at three heights, in 60 deg strokes with 10 deg
    overlap (6 N press cap, about 12 cm/s). It releases between strokes and alternates the direction per pass.
- **Outside** (w_out5r = w_out7r; pot upright, held in the air).
  - The fingers press radially in on the outer wall at three heights, in strokes from 35 to 325 deg (clear of the
    handle). They retreat 9 cm between strokes.
  - Then they press up under the base, at the centre and in strokes round the ring.
- **Coverage** uses the rubric's own definition (rubric.py pot_patches, R_PRESS_M 6 cm, D_TOUCH_M 2 cm, side test),
  with the pads as the hand links.

| run | coverage (surface) | 80 % reached at | bare skin (C3) | net force on the pot (hold load) | towel retention |
|---|---|---|---|---|---|
| w_in5r (inside, alternating) | inside 100 % (36/36 wall, 7/7 floor) | 35.5 s | 0 s (no pad-pot contact) | median 13.2 N, p95 17.9 N, max 24.8 N | still on the fingers (hang vertex 1.3 cm from their axis, max 1.7 cm); lifted out with the hand, 0 towel-pot contacts at the end |
| w_in4r (inside, one direction) | inside 100 % | 27.5 s | 0 s | (pot contact sum p95 21 N) | the same (1.2 cm) |
| w_out7r (outside) | outside 95.3 % (wall 34/36, base 7/7) | 36.9 s | 0 s (9 pad-pot frames, each within 1.4-1.7 cm of a towel vertex) | median 11.5 N, p95 20.3 N, max 39.4 N | hang vertex 2.0 cm from the fingers' axis at the end (max 5.6 cm); the towel leaves with the hand |

Notes on the table:
- The press force is the servo cap, 6 N (estimate: a moderate wipe).
- The summed contact magnitudes on the outer wall (p95 116 N) are the towel's hoop squeeze while it wraps the pot. The
  holding hand feels only the net force above.
- The drying-hand C3 bare-skin time is 0 s in every rim run.
- Wiping a 360 deg sweep without releasing wrapped the 0.41 m-wide towel round the pot, and the capstan stalled the
  hand (w_in0, w_out1, w_out4r). Short strokes with release fixed it.
- Without the rim the same programs stall (finding 1).

### Towel off the bar (E2): RIGGED
- **b_pick2.** One pinch (2 pads x 6 N, 5 cm long) closes on both hanging layers 3.5 cm under the bar. It draws them
  5 cm toward the person (the back pad clears the bar), then lifts 0.30 m and draws back 0.30 m.
- **Result.** The rubric's E2 (a pinch holds the towel and no vertex is on the bar, 0.2 s) fires at 3.66 s. The towel
  is held to the end (summed pad force mean 12.7 N, peak 36 N; lowest vertex 0.56 m).
- **Replicates.**
  - Cloth contact off: 3 of 3 (b_pick2, b_pick4 with a 0.40 m lift, b_pick5 with a 0.08 m pre-draw and a 0.35 m
    lift). E2 at 3.54-3.68 s; summed pad force mean 12.8-13.4 N.
  - Cloth contact on: 2 of 3. b_pick4c and b_pick5c pass, with E2 at 3.34-3.52 s. b_pick3c's 0.30 m lift leaves a
    part of the towel on the bar.
- **Lifts that fail.** A straight 0.15 m lift (b_pick0, b_pick1) leaves the outer parts of the towel's 0.41 m width
  draped over the bar, or loses the pinch.

### Towel hung back by hand (E7 / X6): NOT RIGGED with the task's towel (0 of 11 attempts)
| attempt | method | outcome |
|---|---|---|
| b_hang0, b_hang2, b_hang3 | towel over the fingers laid on the bar (draped at 3.4 s), thumb opens, fingers slide out along the bar (0.27-0.40 m, 2-3 s) | the fingers drag the fold along x (skin friction 1.0, and the fingers' leading end must lift the fold 2.2 cm). The towel ends at 4-20 % / 39-50 % side mass, still touching the hand |
| b_hang4 | the same with a rounded (capsule) fingertip | 13 % / 52 %, hand still touching |
| b_hn1, b_hn2 | the slow slide that passes with cloth contact on (0.38-0.40 m in 8 s), with contact off | 10-18 % / 36-46 % side mass, 18-26 % above the band, hand still touching |
| b_hang1 | fingers laid in front of the bar, fold over both, drop 5 cm, draw back | the towel slides forward off the bar (0 % / 86 %) |
| b_hd0, b_hd1 | fold over bar and fingers side by side, thumb opens, fingers drop 10 cm in 0.08 / 0.3 s | draped 5.0-6.3 s, then dragged forward by the drop (12 % / 76 %; 0 % / 100 %) |
| b_ph0, b_ph1 | after b_pick2's pick-up: the pinched fold carried 0.40 m over the bar and lowered so the bar would go between the layers | both layers land on the same side of the bar (0 % / 33 %). With cloth-cloth contact off the two layers of a pinched fold coincide, so nothing parts them |

- **With cloth_contact ON** (a32_cloth option, rig only: b_hang5-13, b_hs1-4).
  - The one-hand slide-out works when it is slow and goes toward +x: the towel over the fingers is laid on the bar,
    the thumb opens, and the fingers slide 0.38-0.42 m out along the bar in 7-9 s (about 5 cm/s), then lift away.
  - It passes the rubric's E7 in **5 of 5** runs (b_hang11, b_hs1-4; Wilson 95 % lower bound 0.57): draped with sides
    29-32 % / 49-50 %, 0.6-1.7 % of the mass above the band (limit 2 %), drop ratio 0.66-0.90, hand-free and still
    from 13.0-13.9 s.
  - Failures: the same slide toward -x (b_hang12), faster slides of 3-5 s (b_hang5-7, b_hang13: the fold bunches
    3.5-22 % above the band), and shorter 6 cm fingers (b_hang8-10).
  - So the hang-back needs the fold's layers to stay apart. That needs cloth_contact on for the task's
    towel.
  - **But cloth contact breaks the wipe.** The same wipe programs with contact on still cover the pot, but the towel's
    bunched layers in and round the pot jam the solver:

| run (contact on) | coverage | jam: summed pot contact | net force on the pot | C3 bare skin | towel retention |
|---|---|---|---|---|---|
| w_in6rc | inside 100 % | mean 5.7 kN, p95 9.2 kN | max 43 kN | 7.5 s (C3 scores 0) | lost: the thumb holds 25 % of the time, the towel slides 0.35 m along the fingers and stays in the pot |
| w_out8rc | outside 83.7 % | mean 1.5 kN, max 9.6 kN | max 123 N | 1.5 s | lost: the thumb holds 47 %; the towel ends 0.16 m off; still moving at 6.9 m/s |

    - The pick-up with contact on passes 2 of 3 (b_pick4c, b_pick5c).
    - **No single towel setting shows the whole chain today.** The wipe needs contact off (plus the rim); the hang-back
      needs contact on.
- **What is shown.** The end state hangs: the cloth screen's core rig, and the rest state that taskcheck rests 16/16 times.
- **What is not shown.** A hand putting the towel there.
- **Gap for L1.** X6 (success) is gated on E2, and its hang-back interaction has no passing rig. The task stays L0 for
  this alone.
- **Options.**
  - A two-hand drape after the pot is set down.
  - The hand opening under the fold with lower skin-cloth friction (not available today).
  - cloth_contact on, so that a pinched fold's layers stay apart and the bar can enter between them. Cost ~3.5x.

## Rig (2026-11-21): E2 rigged with a disc pinch; hang-back (E7 / X6) still NOT rigged
A hang rig. Task towel / bar / physics, towel from the rest log, cloth contact OFF (task setting),
hand = a disc-pad cloth pinch, no body, no glue.
- **Why the old two-layer pick-up is wrong:** pinching BOTH hanging layers below the bar closes a loop of towel round
  the bar through the pinch (h0: carrier stalls at its 20 N cap, 91 N pad force). The earlier b_pick2 passed only because
  its line pads let the loop slip.
- **E2: RIGGED, single-layer pinch of the near half** (pick=edge ein=0.20): the open pads (24 mm) slide in from the
  towel's side edge 7 cm below the bar axis, the back pad between the two hanging layers (3.5 cm apart), close on the
  near layer at mid-width, lift 0.40 m while drawing to y -0.12, then draw to y -0.30 (+0.08 m). E2 (pinch holds, no
  vertex on the bar, 0.2 s) at 6.75-6.86 s in every run that used this pick: h4, h6, h7 (task bar), h8, h8s (bar 1.75 cm
  further out), u1-u4 (bar 6 cm lower), plus h5 (ein 0.10); slip <= 2.2 mm, pad force mean 24-47 N, max 80 N. All
  from the official rest state: perturbed starts (seed=N) not run yet. Without the second draw-back (h2, h3) 5-7 % of the towel stays over the bar.
  A pick at the side edge itself (ein 0.02) lost the towel (h9). Reach of the pick point (0.38, -0.06, 0.62) on v4:
  not checked yet.
- **Hang-back, current geometry (slot 2.75 cm between the bar and the table edge): FAILS.** A towel held at one point
  hangs as a ~10-15 cm-deep bunch (rig snapshot), so its hems cannot be fed down the slot from above
  (h6, h7; also with a rig-only 4.5 cm slot, h8: the bunch sits on the table edge, far side <= 4 %). Then the lay-over
  arc pulls the whole towel to the person's side.
- **Hang-back with the bar lowered 6 cm (rig-only bar_dz=-0.06: bar axis 11 cm below the table top, room under the
  slab): the drape FORMS, the release FAILS.** The hand carries the bunch over the bar under the slab (z 0.676) to just
  behind it: u3 is draped (sides 35-41 % / 36-42 %, on the bar, <= 0.3 % above) from 15.3 to 15.9 s. But the pads
  cannot let go: the bunch wraps round the closed pad pair, so opening only reaches 15-19 mm against the loop, the pads
  keep 20-25 N on the cloth, and the sideways exit drags 30 % of the towel back over the bar (u1-u4: no E7).
- **Open next steps:** (1) a release that does not wrap: pinch a short fold, not a bunch (re-pinch near an edge
  before the drape), or withdraw the pads along the squeeze axis; (2) if the lowered bar works, it is a scene change
  (text adaptation 2 says "5 cm below the table top"; an oven handle sits ~6-11 cm below the counter top: source to
  find), then taskcheck --write-rest --starts and the E2 rig again; (3) the earlier alternative (fold over the fingers, slow
  slide-out) still needs cloth_contact, which breaks the wipe (not decided).

## Rig (2026-11-21): hang-back (E7 / X6) physics RIGGED by a slot release; the body cannot do its in-slot step (reach D)
A slot rig (final config u0, u_s0..u_s11). The task's
bar + brackets, table slab, towel and physics, cloth contact OFF (task setting). Hand = the wipe rig's hand (skin
CYLINDER fingers r 9 mm, 9 cm along x; x / y / z position servos capped at 15 N) with the towel hung over the fingers
(the builder's hang_over shape round them: the state the wipe rig carries the towel in), settled 4.5 s. No glue.
- **Program.** Lay (as the wipe rig): the fingers come down onto the bar top (1 mm clear); the halves straddle the bar and the far
  half drops into the 2.75 cm bar-table slot. Release (new): the fingers roll off the bar's back (along its contour, 2 mm
  clear) to the slot centre at the bar-axis height, sink until their top is 8 mm under the brackets' underside (the
  crease passes onto the bar crest; the fingers are then inside the fold and carry nothing), move forward under the bar
  axis (between the two hanging halves), slide out +x under the bar and the right bracket (0.29 m), then leave toward
  the person. The sink depth is computed from the bracket (a fixed 5 cm sink hit the right bracket in one seed).
- **Result (nominal + seeds 0-11; a seed perturbs x +-5 cm, lay height +0-4 mm, slot y +-2 mm, sink +0-15 mm, every
  phase duration x0.8-1.25):** rubric E7 (draped, no hand on it, every vertex < 2 cm/s for 0.5 s) in **11 of 13**
  (Wilson 95 % lower bound 0.58), 0.9-3.7 s after the hand's last move; X6 (draped and hand-free at the end) 12 of 13.
  Side masses at the end 0.30-0.48 / 0.40-0.49, above the band 0 % (two runs 0.3-0.6 %), drop ratio 0.83-0.99; hand
  force on the towel after the lay <= 2.2 N. Failures: u_s7 (towel 1.3 cm right of nominal; w7b with x nominal
  passes): at the lay the crease right of the fingers lands on the table's front corner and stays there as a ridge,
  3.5 % of the mass above the band (limit 2 %); u_s2: draped and hand-free but one vertex chatters at 2.1 cm/s every
  ~1.6 s (no 0.5 s still window in 9 s; X6 passes).
- **Control:** the earlier slide-out along the bar top (mode=along) from the same lay fails (s2: 21 N drag, still touching).
- **Reach on v4** (the yaml's towel_bar box, which fills
  the slot, split into the bar + two brackets): every source/reach.yaml contact keeps its class (A / B). E2 rig points
  (edge pinch (0.385, -0.058, 0.62), lift end (0.385, -0.12, 1.02), draw-back end (0.385, -0.30, 1.10)): A. Hang-back
  (pinch kind, palm facing the table edge, fingers +x): on the bar A, under the bar A, slide end B, but **in the slot:
  at the bar-axis height D, below the bar C\***. With the bar moved out to y -0.065 / -0.08 (slot 5.25 / 6.75 cm) both
  slot points stay D. Other orientations at the official bar (palm facing the person; fingers slanted 30 / 45 deg down;
  fingertips straight down, palm above the table top) are D at the bar-axis height too, and C\* (slant 30) or D below the
  bar: the solver's resting hand (fingers half curled, ~5 cm
  thick) does not fit a 2.75 cm slot in any orientation, so it cannot judge a flat-finger entry either.
- **Verdict: NOT ready for L1.** The physics of a one-hand hang-back over this bar is shown (the far half must enter
  the slot from a line support, and the hand must leave from inside the fold, behind the bar, not drag the crease), but
  the body cannot take the rig's fingers through the slot: with the fingers along the slot, the palm and forearm lie in
  the slot's plane, where the slab (above) and the brackets (spanning the slot at the bar's ends) block them.
- **Next options (cheapest first):** (1) a hand variant that enters the slot fingertips-down (palm above the table top)
  and leaves the fold through its bottom or side, re-rigged with slanted / vertical fingers; (2) a documented scene
  change that gives the hand room behind the bar (e.g. the bar on the apron well below the slab, brackets clear of the
  forearm's path), then taskcheck --write-rest --starts and the E2 rig again; (3) cloth_contact for the towel (the earlier
  5 / 5 slide-out) needs a decision and breaks the wipe.

## Rig (2026-11-21): hang-back (E7 / X6) RIGGED by a FRONT roll-off release; v4 reach A / B on the whole path (no scene change)
The slot rig plus `mode=front`, `ffwd`, and study keys `bar_dz`,
`tprio` / `tfric` (~4 min wall per run). The task's bar + brackets (official geometry, bar_dz 0), table slab, towel
(a32_cloth, cloth contact OFF, gamma 1/s) and physics block; hand = the wipe-rig fingers (skin CYLINDER r 9 mm, 9 cm
along x, x / y / z servos capped at 15 N) with the towel hung over them (the state the wipe rig carries it in). No glue.
- **Program.** Lay (as the wipe and slot rigs): fingers down onto the bar top. Release (new): the fingers roll off the bar's
  FRONT (person side) along its contour (2 mm clear) to the bar-axis height, sink until their top is 6 mm under the bar
  (the crease passes onto the bar crest; the far half already hangs behind it), move back under the bar axis (between
  the halves: `ffwd`=1, the near half then hangs free of the fingers), slide out +x 0.29 m under the bar and the right
  bracket, then away toward the person and down.
- **Result, final config (ffwd=1), nominal + seeds 0-11** (a seed perturbs x +-5 cm, lay height +0-4 mm, every phase
  duration x0.8-1.25): rubric E7 (draped, mass-weighted sides >= 20 %, <= 2 % above, no hand touch, every vertex
  < 2 cm/s for 0.5 s) **12 of 13** (Wilson 95 % lower bound ~0.67), X6 (draped + hand-free at the end) 12 of 13. Sides
  at the end 0.35-0.52, above 0-0.9 %, drop ratio 0.66-0.95, hand force on the towel after the lay <= 1.24 N. The one
  failure (ff_s8): 2.6 % of the mass above the band (limit 2 %), hand-free. Without the move under the bar (front
  only, fr_s0..11 + fr0 / fr1): 11 of 14 (3 slide-outs dragged the near half along the fingers).
- **v4 reach** (knife hand: palm facing the table edge, fingers +x; seated_reach solver): lay on the bar A (slot rig),
  front roll-off mid-arc A, front at the axis height A, front below the bar A (6 mm and 30 mm under it),
  under the bar axis A (slot rig), slide end B (slot rig at y -0.04; B at y -0.0635 too), away B.
- **Studies, not adopted:** (1) bar lowered 4-6 cm with drop brackets (the slot rig's option 2): the slot release passes
  physically (a40, a60, a40y10) but the in-slot points stay D / C for the v4 hand (limit: wrist flex / deviation margins,
  shortfall 9-16 mm with the trunk, no keep-out intrusion), so lowering does not
  help; (2) towel contact priority 2 with friction 0.4-0.5 (skin-fabric, Gerhardt 2008) on the earlier slide-along: still
  fails (towel rides on the fingers, 20 % above), al_f0.4 / al_f0.5 / al_ctl.
- **Verdict: ready for L1** together with the earlier rigs: E2 (single-layer pinch, reach A), the wipe inside /
  outside with the rolled rim, the pot's handle grip / set-down (rigid; the hang-back was the only L1 gap).
  No task.yaml, scene, rubric or text change. Open for an L3 later: the hand must reach the towel-over-fingers carry
  state from the wipe grip (the wipe rig's state), and the release's fingers-only stand-in becomes the body's knife hand.
