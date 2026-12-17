# Feasibility: fold_blanket (ADL-075), PENDING_PHYSICS

2026-11-14. The couch on MuJoCo 3.14 (the repo), body v3 STANDING (static stance, heels' midpoint
(0, -0.30)); the throw planned on MuJoCo 4.0.1 (a4_cloth).

## 1. Reach (standing: not checked by any tool yet)

The kit's reach check is seated-only; taskcheck skips it for a standing task; standing reach is a separate
check (validation/standing_tasks.py). Its first numbers: arms-down palm ~0.75 m without a bend, ~0.55-0.6 m
with a hip + knee bend ~0.3 m ahead of the toes; lower pending a squat skill. The contacts the text implies
(source/reach.yaml) with heights and straight-line distance from the shoulder (right (0.158, -0.208, 1.385), left
(-0.158, -0.208, 1.385)):

| contact | hand, kind | point (world) | height (m) | from the shoulder (m) | note |
|---|---|---|---|---|---|
| pinch_corner_on_heap_R | R pinch | (0.287, 0.355, 0.43) | 0.43 | 1.12 | **below the bend range: needs a deep stoop / squat** |
| pinch_corner_on_heap_L (pair) | L pinch | (0.414, 0.355, 0.43) | 0.43 | 1.25 | the same, across the body |
| spread_R / spread_L | R, L pinch | (+-0.55, 0.25, 1.48) | 1.48 | 0.61 | arms forward and apart, a little above the shoulders |
| halve_together_R / _L | R, L pinch | (+-0.03, 0.25, 1.40) | 1.40 | 0.48 | |
| fold_edge_L (pair) | L pinch | (-0.35, 0.25, 1.05) | 1.05 | 0.60 | |
| strip_middle_R | R pinch | (0.51, 0.25, 0.85) | 0.85 | 0.79 | forward-right, low |
| lay_on_arm_R | R palm | (0.43, -0.15, 0.63) | 0.63 | 0.80 | beside the right hip, low: a side bend |

The pick-up from the cushion (0.43 m) is out of the standing body's present range (lower than ~0.55 m pending a
squat skill); the drape over the 0.61 m arm is at its edge. These are reach problems of the static standing body, not
of the rubric: the options are a squat skill, a higher couch seat (Lispenard's range tops at 0.432 m), or a seated
adaptation the triage rejected (seated_variant "no": the shake-out needs the arm span).

## 2. Rigid parts on 3.14 (no mechanism)

The couch (a4_static: seat block "cushion", back rest, two arms; regions arm_near, arm_far, seat_top, back_top) is a
static fixture: no joints, nothing moves. Taskcheck: the scene builds, the audit is clean after reset, the null run
scores 0. First build: the seat block named "seat" made scene.py add contact v3's seated soft-tissue pairs (pelvis /
thigh x every geom named *_seat) against it, which the audit flags for a standing body: the part is named "cushion".
Perturbed starts (taskcheck --starts): 16 / 16 build, audit clean and rest still (the planned cloth itself
is not in the 3.14 scene; its perturbed rest is untested until the flip).

## 3. Planned physics (the throw) and its gaps

- **Model**: a4_cloth (hoigenbench/sim/objects/a4_flex.py), 21 x 25 grid over 1.27 x 1.524 m (6.35 cm square cells;
  nx - 1 and ny - 1 divisible by 4 so each halving falls on a grid line), 525 vertices, 0.35 kg, edge equality, contact /
  edge impedance solref 0.004 1, solimp 0.99 0.999 0.001, priority 1, friction 0.3 against furniture (builder default,
  unverified), selfcollide "auto" (needed: folding stacks the throw on itself).
- **Start ("shape: folds", a planned a4_cloth extension)**: the flat grid folded along grid column 9 and grid row 9
  (off-centre on purpose), each fold one layer (3.5 mm) higher, turned 180 deg and laid on the cushion. Edge strain of
  the start <= 1.4 % (the layer offset across a crease; a fold crossing many layers strains more, which is why the
  heap has only two folds and no crumple: a true crumple is not generable isometrically on this grid). The fakes build
  it with the same recipe (fakes.folded_start); the builder needs the extension (apply `folds` before the
  pose; convention in task.yaml).
- **Standalone 4.0.1 rest check** (an authoring rig; body solver
  options, air): the planned start on the couch (cushion, back, both arms as boxes), 3 s:

  | measure | value |
  |---|---|
  | compiles / finite | yes / yes |
  | lowest vertex start -> end | 0.4115 -> 0.4115 m (rests on the cushion) |
  | max displacement | 10.5 mm in the first 0.5 s (the 1.4 % start strain relaxing), then none |
  | max vertex speed at 3 s | 0.0001 m/s |
  | cost | 21.2 ms/step standalone, 2856 contacts (self-contacts of the stacked layers + the cushion) |

- **Cost estimate** (from earlier measurements: a 441-vertex towel next to the
  body 15 ms/step at rest vs 6.8 standalone, 3-5x more under a hand; self-collision +2-42 %): this throw is ~21 ms/step
  standalone at rest, so ~40-50 ms/step next to the body at rest and ~120-250 ms/step while the hands fold it (more
  self-contacts as it stacks). A 90 s episode (45,000 steps) is ~1.5-3 h of wall time in one process; an official gate
  of 1 + 8 + 8 starts ~1-2 days of one core. Cheaper options for later: a coarser grid (15 x 18 at ~8.5 cm: ~270
  vertices), or a graded mesh (fine only at the corners the hands pinch).
- **Gaps** (text.md adaptations 1-3): no bending (the throw holds no crease; a folded stack stays folded by friction and
  gravity only); no stretch; a coarse grid for pinching (~0.75 cm to raise a fold from flat cloth; the corners must be
  caught where they lie free or on top of the heap); rigid cushions.

## 4. Items no body can pass yet

All of them (the throw does not build before the flip; no policy exists). The doubtful ones after the flip: E2 / C1
(the pick-up at 0.43 m: a squat or deep stoop the standing body lacks; section 1), E3 (spreading 1.27 m between two
pinched corners at shoulder height, the arms near full reach), E4 / X6 (folding limp cloth in the air with aligned
layers), E5 (the drape at 0.61 m beside the hip), M3 (the 40 s band against a slow, cautious policy), and the cost.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Core rig (screen_rig.py fold=quarters fb0): a 1.27 x 1.524 m, 0.35 kg throw folded in half twice, conaffinity 17: with self-collision on, it overflows a 400 MB arena at once (11,848 contacts, 39,262 constraints).
- **Result: FAIL, stays pending_physics.** Also needs F3 (builder conaffinity).
