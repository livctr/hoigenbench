# Feasibility: hang_coat (ADL-074), PENDING_PHYSICS

2026-11-14. Rigid parts on MuJoCo 3.14 (the repo), body v3 STANDING (static stance, heels' midpoint
(0, -0.30)); the coat planned on MuJoCo 4.0.1 (a4_cloth with a loop).

## 1. Reach (standing: not checked by any tool yet)

The kit's reach check (hoigenbench/taskkit/reach.py -> validation/seated_reach.py) classifies seated contacts only;
taskcheck skips it for a standing task. Standing reach is a separate check (validation/standing_tasks.py). Its first
numbers: arms-down palm height ~0.75 m without a bend, ~0.55-0.6 m with a hip + knee bend ~0.3 m
ahead of the toes. The contacts the text implies (source/reach.yaml, same fields as a seated reach file) with their
heights and straight-line distance from the shoulder (rest log: right shoulder (0.158, -0.208, 1.385), left (-0.158,
-0.208, 1.385); wrists at rest (+-0.232, -0.165, 0.874)):

| contact | hand, kind | point (world) | height (m) | from the shoulder (m) | note |
|---|---|---|---|---|---|
| pinch_collar_on_chair | R pinch | (0.40, -0.19, 0.82) | 0.82 | 0.62 | down and to the right, beside the hip; the thumb behind the fabric against the chair back |
| hold_collar_up | R pinch | (0.17, 0.00, 1.25) | 1.25 | 0.25 | |
| pinch_loop (pair: hold) | L pinch | (0.30, 0.00, 1.33) | 1.33 | 0.51 | across the midline |
| loop_over_middle_hook | L pinch | (0.0, 0.21, 1.57) | 1.57 | 0.48 | above shoulder height, 0.41 m ahead of the shoulder |
| collar_below_middle_hook (pair) | R pinch | (0.10, 0.22, 1.45) | 1.45 | 0.44 | |
| loop_over_left_hook (alternative) | L pinch | (-0.15, 0.21, 1.57) | 1.57 | 0.46 | any hook counts |
| loop_over_right_hook (alternative) | R pinch | (0.15, 0.21, 1.57) | 1.57 | 0.46 | |

Open: classify these with the standing reach maps; the collar pinch (0.62 m, down to the side)
is the doubtful one. If it is out of reach, the change is a scene change (the chair closer or its back higher), not a
rubric change.

## 2. Rigid parts on 3.14 (no mechanism)

The chair (a4_static: seat, four legs, a solid back plate; regions seat_top, back_top) and the wall with the hook rail
and three hooks (a4_static) are static fixtures: no joints, no mechanism, nothing that moves. Taskcheck: the scene
builds, the audit is clean after reset, the null run scores 0. No free rigid object exists in this task (the coat is
the only movable object, and it is planned).
Perturbed starts (taskcheck --starts): 16 / 16 build, audit clean and rest still (the planned cloth itself
is not in the 3.14 scene; its perturbed rest is untested until the flip).

## 3. Planned physics (the coat) and its gaps

- **Model**: a4_cloth (hoigenbench/sim/objects/a4_flex.py), 13 x 17 grid over 0.60 x 0.80 m (5 cm) + a 5-vertex loop
  = 226 vertices, 1.05 kg, edge equality (inextensible), contact / edge impedance solref 0.004 1, solimp 0.99 0.999
  0.001, priority 1, friction 0.5 against furniture (fabric on wood 0.4-0.6, estimate; the builder's default 0.3 would
  let the unbalanced fold slide off), selfcollide "auto", shape hang_over the back plate's top (r 15 mm).
- **Standalone 4.0.1 rest check** (an authoring rig;
  implicitfast, CG 300, noslip 10, air): the coat over the back plate (box 0.46 x 0.03 x 0.50, top
  0.96) and the seat, 3-4 s:

  | measure | value |
  |---|---|
  | lowest vertex start -> end | 0.365 -> 0.364 m (it does not slide off) |
  | collar row (iy 16) | 0.773 -> 0.766-0.779 m (moved <= 7 mm) |
  | grid: mean / max displacement at 4 s | 12 / 57 mm (edge and corner vertices sway) |
  | loop | flips from above the collar edge (0.79-0.81 m) to hanging below it (0.74-0.76 m): limp |
  | max vertex speed at 1 / 2 / 3 / 4 s | 0.31 / 0.18 / 0.13 / 0.08 m/s (a slow sway) |
  | cost | 7.0 ms/step standalone, 200 contacts |

- **Rejected start**: an open-back chair (a 30 mm crest rail
  on two posts) so that the collar would hang free: the coat did not stay on the rail in any variant (panel 0.44 or
  0.60 m wide, fold balanced or collar-short, cylinder or capsule rail): mean displacement 8-81 cm in 3 s, two variants
  on the floor. The solid back keeps it (its faces hold the hanging sides still).
- **Builder notes** (a4_flex.py, not edited here): (1) `loop_points` builds the loop as a triangle FAN to the
  collar's middle vertex, i.e. a filled tab, not a loop: a hook cannot pass through it in the real simulation; the loop
  must be an open strip (two rows of vertices `width` apart, `width` is currently unused) so that its hole is empty.
  (2) The arch rises along the object's +z, which for a hang_over or flat start is out of the sheet's plane (for this
  start it lies in the flap's plane, overlapping it); a real hanging loop continues the sheet beyond the collar edge.
  The rubric needs only the loop's vertex indices and its two collar ends (as the builder defines them), so it stands
  once the builder makes the loop open. (3) The loop's base spans two grid cells (10 cm at this grid; a tape loop is
  6-8 cm).
- **Gaps** (text.md adaptations 1-3): no bending (no standing collar, no shoulders; a limp loop); no sleeves or tube; the
  collar lies against the back plate, so a pinch must reach behind the fabric from its free lower edge; a 5 cm grid is
  coarse for a pinch that raises a fold (~0.75 cm needed on a flat sheet; a hanging edge works at 1.5 cm).
- **Cost** (estimate from earlier measurements): body alone 1.7 ms/step; a
  441-vertex towel adds ~13 ms/step at rest next to the body, 3-5x more under a hand. This coat (226 vertices,
  7 ms/step standalone) should cost ~8-12 ms/step at rest and ~25-50 ms/step while held: a 20 s episode (10,000 steps)
  ~4-8 min of wall time in one process.

## 4. Items no body can pass yet

All of them (the coat does not build before the flip; no policy exists). The doubtful ones after the flip: C1 (the
collar pinch against the chair back), C2 / E3 (finding a limp loop that hangs below the collar edge), E4 (threading the
loop over the hook: the loop must be an open strip in the builder first, section 3), M2 / M8 (standing reach to 0.82 m
at the side without a step), M3 (10 s for a pick-up, a regrasp and a threading).


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Core rig (screen_rig.py hook hk1): the a4_cloth coat (0.60 x 0.80 m, 1.05 kg, with its hanging loop) on a 5 mm cylinder hook. It stays on (loop top 1.796 m, hook 1.785 m) and every vertex is under 5 cm/s from 4.8 s (E5's rule). 1.9 ms/step.
- **Result: core PASS.** Before conversion: the hook in the scene must be a cylinder (F1); gamma needs approval; the hook-by-loop pickup is not rigged.


## Conversion to draft (2026-11-15, MuJoCo 4.0.1, standard solver, no glue)

- **Scene.** The coat is now real: `a32_cloth` (base a4_cloth, 13 x 17 grid plus a 2 x 5-vertex open loop strip = 231
  vertices, 1.05 kg, friction 0.5) with vertex damping gamma = 1/s. Cloth-cloth contact is off: the rubric
  reads no layers. Physics: standard air, CG 300, noslip 10. The coat has a logged frame (its grid-centre vertex), so
  the audit groups its vertex bodies as one object.
- **Hooks.** Shanks and tips are CYLINDERS with the capsules' former extents (cloth screen F1).
- **Chair moved +4 cm** (x 0.59). At 0.55, start s3 (dx -3 cm, dy +1.5 cm) put the collar flap on the resting right
  hand (wrist x 0.232): the coat kept moving (1.8 m/s vertex jitter) and slid off the back. The reach point
  pinch_collar_on_chair and the chair boxes in reach.yaml moved with it.
- **Initial settle.** `episode.init_settle_s: 8`: built in an analytic fold, the coat needs ~6-8 s to come to rest (max
  vertex speed 0.45 m/s at 1 s, < 2 cm/s from 6.2 s, 7 mm/s at 7.7 s). It
  runs once per scene, and is cached.
- **Null run** (after the settle): drift <= 0.5 mm over 3.5 s, max speed 2 mm/s. Coat-chair contact 13.1 N (m g =
  10.3 N, wrapped over the edge); the coat touches nothing else. Cost 5.7 ms/step next to the standing body (199
  contacts).
- **Fakes** start from the real rest log (the coat's real constants and settled vertices); F.graft is gone.
- **taskcheck --write-rest --starts:** READY. Success 100, 14/14 exploits, 16/16 starts rest (s3 now drifts 0.1 mm),
  20 tests.
- **Still open** (not rigged): the collar pinch against the chair back, finding the limp loop, and threading it over a
  hook by hand. The cloth screen rig showed only that the coat stays on a hook by its loop and settles (hk1). Standing reach is
  still unclassified (section 1).

## Rig 1 (2026-11-16, MuJoCo 4.0.1, the task's physics block, no body, no glue)

Rig scripts and runs: hook_rig.py, coat_pickup_rig.py, reach_hang_coat_rig.py; runs
(h*, hs_*, cp*). The coat, the hooks and the chair are built by the task's own builders
from task.yaml (a32_cloth over a4_cloth with its loop, 1.05 kg, friction 0.5, gamma 1/s; a4_static hooks with CYLINDER
shanks and tips). The hands are rig-only stand-ins on force-capped servos: skin CYLINDER pads (pinch) and a skin
cylinder "index finger" (r 8 mm). They never appear in the task scene.

### Loop threading onto a hook (E3 / E4 / X2): RIGGED, 11 of 11
- **Method** (the two-hand move in reach.yaml contacts 3-5): the coat hangs from the left index finger hooked through
  its loop (2 cm beside the arch's apex) and the right pinch on the collar 7 mm under the collar's middle vertex
  (cap 10 N per pad). The right hand draws the collar down so that the loop's opening is ~8 cm tall (finger at
  z 1.585, collar pinch at 1.500); both hands carry the coat 16 cm toward the wall, so that the opening passes over
  the upturned tip and straddles the shank. Both hands lower 4.5 cm, so that the arch lands on the shank. The finger
  drops 3 cm below the arch and slides out of the loop toward the person. The right pinch opens, rises 2.5 cm into the
  opening (under the shank) and comes out forward. The coat then hangs alone for 10 s.
- **Result.** Hooked by the rubric's own test (loop polygon winding |w| = 1.00 round the shank, centroid along the
  shank, arch above and both collar ends below), from t = 8.6-10.9 s through the end in every run. The checks:
  - Runs: middle hook h8 plus 8 variants (finger z 1.58 / 1.59, collar z 1.495 / 1.505, carry depth y 0.255 / 0.27);
    left hook h7; right hook h9. That is 11 / 11 (Wilson 95 % lower bound 0.74).
  - Settled (every vertex < 5 cm/s for 0.5 s) from 17.7-22.6 s.
  - Never on the floor (lowest vertex 0.63-0.64 m). X4 vertical extent / length 1.04-1.06.
  - Hook-and-rail contact at the end 12-22 N (coat weight 10.3 N; the coat also leans on the rail).
- **Forces.** These are summed pad normal forces, not grip forces.
  - Finger on the loop while carrying: mean 17-21 N, peak 25-46 N.
  - Collar pinch while carrying: mean 24-28 N (both pads).
  - Peaks of 31-146 N occur when the collar pinch's back pad passes 2 mm under the tip with the cloth between (one
    variant, collar z 1.505).
- **What failed first.**
  - A pinch on the loop's apex instead of a finger (h1, h2) lost the loop when the collar was drawn down (the tape
    slipped out of 2 x 8-10 N pads).
  - Releasing the finger by sliding it straight out (h4) dragged the loop off the end of the hook.
  - A collar release by sliding sideways (h6) dragged the coat at up to 72 N on the hook until it freed. It still
    hooked and settled, but it was slow.
- **Reach** (the standing ReachChecker, feet (0, -0.30), wrist 8 cm short of the contact): every finger and collar
  point of the middle / left / right hook runs is reached by the arm alone. At the contact point itself, the right
  hook's finger points need the trunk.

### Pick-up off the chair (E2: a hand holds the coat, off the chair and the floor): NOT RIGGED (0 of 11)
- 11 variants (cp0-cp10) from the settled rest state:
  - one pad pinch, cap 10-20 N, pads 2.4-5 cm long;
  - grips on the free left / right side edges where they hang past the chair back's ends (x 0.32-0.335 or 0.85,
    z 0.60-0.88), and on the hem's middle (z 0.40);
  - lifts of 2.5-6 s to z 1.35-1.50, drawn 0.3-0.6 m toward the person.
- **No run reached E2.** Two failure modes:
  - The pinch slips off the coat (cp0, cp2, cp5, cp7-cp10: the pinched vertex ends 0.53-0.94 m from the hand).
  - The pads wedge in the cloth and the coat stays draped over the chair back (cp1, cp3, cp6). Summed pad forces are
    650-1700 N, which is a locked cloth-pad state and not a grip: cloth-cloth contact is off and the curled edge's
    layers pass through each other.
- **The natural grips are blocked.** The collar flap and the loop hang 5 mm in front of the back plate's seat-side
  face, so neither a pad nor a finger fits behind them.
- **Gap for L1.** E2 gates X2 and its interaction has no passing rig. The task stays L0 until a pick-up is shown.
- **Options** (scene changes):
  - the coat laid over the chair seat or over the back with its collar end outward;
  - the chair turned so that the collar flap hangs free;
  - a cloth_contact pickup grip.

## Rig 2 (2026-11-21, MuJoCo 4.0.1, the task's physics block, no body, no glue)

Pick-up off the chair (E2) re-tried with the new pad pinch (clothpinch.py: facing disc pads,
impedance pinch, compressed-thickness stop). Script coat_pickup_rig.py (rig 1's with the hand
replaced), runs c0-c7.

- **Result: NOT RIGGED.** The pinch holds the coat in 7 of 7 runs (both pads on the coat at the end, the pinched
  point moves <= 2.9 cm), but the summed pad forces are 240-1240 N, far above the 12-15 N pinch command, and E2 is
  never detected (the coat still touches the chair at the end of a 0.65-0.8 m lift toward the person).
- **Cause of the forces.** The contact normals between the pad faces and the coat's 5 cm triangles lie in the cloth
  plane (x / z), not along the squeeze axis (y), from the first closed frame (c1-c3 logs, dist -0.9 to -6.7 mm against
  a 1.5 mm flex radius). The two pads then push against each other through one triangle. The same pads on a terry
  towel with 1.5 cm cells stay at 10-40 N (14 of 16 lifts held).
- **Tried.** The side overhang at x 0.322, z 0.70 (rig 1's point; c0-c3: stop gap 0.7 / 1.5 / 2 mm) and a two-layer
  pinch 5 cm past the back's end at z 0.80-0.88 with a 6 cm opening (c5-c7).
- **Next.** A 1.5 cm refined zone at the collar (the builder is a4_cloth, a uniform grid, so this needs the coat on
  cloth_graded or a refine option in a4_cloth), and a longer pull so the coat slides off the back.
- **Level: stays L0.**

## Rig 3 (2026-11-21, MuJoCo 4.0.1, the task's physics block, no body, no glue)

Pick-up off the chair (E2) with a graded coat. Script coat_pickup_rig.py (rig 2's: the task's
chair and coat params, start = the old rest log with the refine vertices interpolated, then 1.5 s free settle; one
rig-only Pinch on force-capped servos), runs p*, q*, r*, k*, b*, u*, v* (each
with params + series).

- **New builder (opt-in, new file): `c7b_cloth`** (hoigenbench/sim/objects/c7b_cloth.py). a4_cloth's panel + loop with
  the SAME vertex order (grid k = ix * ny + iy, then the loop, then the refine vertices), so rubric.py reads it
  unchanged; a ~1.25 cm graded zone (cloth_graded.graded_mesh, root = the 5 cm grid) around `refine` points given in
  a4's material frame (x across, s along); raw flex with lumped-area vertex masses (loop vertices keep a4's 4.5 g);
  gamma via a32_cloth's hook; `interp_matrix(params)` completes a scripted grid shape for fakes. Checked: grid + loop
  rest points identical to a4_cloth's (max diff 0), regions identical, total mass 1.05 kg; 2 refine points add 145
  vertices (376 total), 6-7 ms/step standalone. task.yaml is NOT switched (no passing rig yet; switching needs
  --write-rest and fakes.py extended with interp_matrix for the extra vertices).
- **The refine zone removes rig 2's kN wedge on a quiet grip**: same pinch on the plain grid 494 N (p0c, as rig 2); on the
  graded coat 14-24 N at the close (p0, r1, k1).
- **Three blockers found (measured):**
  1. *The side overhang is wrapped round the back's end.* The coat (0.60 m) is 14 cm wider than the back plate
     (0.46 m): at x 0.33-0.34, z 0.84 the local sheet normal is +-x (d2: SVD normal (0.92-0.99, ., .)), i.e. both
     layers wrap the plate's end face; a y-squeeze there meets the cloth edge-on (contacts on the pad rims, p0/p1/q*).
     Below the flap (z 0.70) the edge strip faces y (r1: normal (-0.1, -0.99, 0)).
  2. *Dragging the coat over the back needs 20-40 N.* Lifting the collar pulls the long rear side over the top
     (capstan, mu 0.5 over ~180 deg: e^(0.5 pi) = 4.8 x the rear side's ~7.5 N = ~36 N; the same capstan that keeps
     the rest). Carriers capped at 40 N stall with the coat still wrapped round the back (k5: on_chair false only
     because no vertex is within 4 mm of the top regions; 95 N coat-back contact); pulling the side edge outward
     (-x) drags the coat along the top and round the right end's wrap (r5: 112 N in x).
  3. *Under that load the disc pads wedge again*, even on 1.25 cm cells: rim contacts with in-plane normals, summed pad
     force 100-250 N for a 40 N command (r1, r2, r6, r9, k5); straight up beside the end the pads jam the cloth on
     the back's top corner (r4: 200 N, the cap).
- **Best so far (not a pass):** flat BOX pads (rig-only; a flex meets a box at its vertices, cloth screen F1, so no rim to wrap)
  2 x 3 cm, 20 N, squeezing along x on the side wrap 8 cm under the fold apex (gx 0.333, gz 0.88, approach from below,
  refine (-0.27, 0.55) and (-0.27, 0.66)), then peel up and away (0.30, -0.25, 1.10) -> (0.15, -0.35, 1.45): the coat
  leaves the back without sliding over it. E2 detected and held to the end in 4 of 11 (u2, u5, u9, v3), with mean
  pad force 50-60 N, peaks 114-254 N, slip 0.6-19 cm; it fails at +-3 mm in gx (u6, u7, v1, v2) and at z 0.87 / 0.89
  with the larger pad (v4, v5). Not robust and over the pinch's force standard: **NOT RIGGED**.
- **Recommendation (scene change):** the pick-up fights a physical capstan that
  the rest needs. Either (a) start the coat lying folded on a hall table / bench top at ~0.85-0.90 m with the collar
  band toward the person (a peel-off lift with no capstan, <= the coat's 10 N in the pinch; the flat gather-pinch held
  10/12 on towels; needs a rubric change for on_chair -> on the table), or (b) a chair back as wide as
  the coat (>= 0.60 m, a wide-back armchair) so no side wraps, plus a pick-up by the side fold (peel, no drag). (a) is
  the cheaper and keeps the text's goal and motor demand (pinch the collar, lift, find the loop, thread it).
- **Level: stays L0.**
- **First table-start probe (table_pickup_rig.py, runs t1-t3; rig-only box table top at
  0.885 m, the coat folded once by c7b_cloth shape "folds", the flat gather pinch, discs 12-15 N): NOT passing.**
  With cloth-cloth contact off the folded top layer falls through the bottom one (site z 0.886 = one layer: cloth screen F3),
  the gather closes on little cloth (5.3 N at the close) and the coat slips out at the lift (0 of 3); 29-34 ms/step
  (box top: ~5 contacts per vertex, as rig 2). Next: the coat UNFOLDED on a 0.6 m-deep top with the collar band hanging
  ~10 cm over the front edge (the hanging-hem pinch, 14/16 on towels; drag off the top ~8 N: mu 0.5 x the weight on
  the top + a 90 deg edge capstan), or cloth_contact on for the fold (3.5x cost).

## Rig 4 (2026-11-21, MuJoCo 4.0.1, the task's physics block, no body, no glue): table start RIGGED (rig scene, task.yaml not yet switched)

Scripts: drape_pickup_rig.py (pick-up), seeds.sh (perturbed batches), hook_rig_c7b.py (rig 1's
threading rig, unchanged except the coat = c7b_cloth), hk_variants.sh (rig 1's 11-run set), reach_table_pickup.py (v4
reach); runs d*, e*, s*, g*, h*, j*, m*, hk*, hv_*, reach1-3 (params + summary + series).

- **Rig scene (proposed start):** a side table to the person's right: a rig-only box top 0.80 x 0.64 m,
  top z 0.86 (entryway console tables 30-34 in = 0.76-0.86 m: furniture-guide aggregates),
  2 cm board, its -x end at x 0.36 (where the chair seat began), y -0.36..0.28. The coat = c7b_cloth with the task's
  params, shape drape_over (flat on the top along +x, round the -x end, the collar band hanging 8 cm: drape at 0.90),
  yaw 90, centre line y -0.04, one refine point at material (x -0.18, s 0.78) (fine 1.25 cm, radius 4 cm, grade 3 cm).
- **Pick-up (E2): RIGGED, 11 of 12 perturbed (m0-m11), 12 of 12 with a lift end that the body cannot reach (h0-h11).**
  Rig 2's pad pinch (disc pads r 8 mm, 12 N, stop min_gap 2.0 mm) closes on the hanging band 2 cm above the collar edge,
  squeezing along x, approached from 8 cm below; then peel 5 cm away from the table end, lift to (0.21, -0.12, 1.11)
  and to the threading start (0.00, 0.10, 1.50) (min-jerk 1.1-1.9 s per segment); seeds perturb the pinch point
  +-3 cm along the collar, +-1 cm in height, the coat +-2 cm, the approach yaw +-15 deg and the speed +-30 %. E2 (both
  pads on the coat, no vertex within 4 mm of the top, none below 1 cm, held 0.2 s) at 4.6-7.0 s and held to the end
  in 11 / 12; slip 0.1-5.8 mm. m1 fails: the coat snags on the table's end while the hand moves toward +y (table
  contact 229 N, carrier stalls at its 40 N cap). **Forces:** net squeeze per pad (axial) summed over both pads,
  mean 5.7-19.6 N, peak 24-63 N; the summed |normal| over all pad contacts (rig 2's metric) is higher, mean 54-115 N,
  peak 76-180 N, because the cloth wraps the pads' cylindrical sides: contact dump e4d_dump5.50.json shows rim
  contacts all round a pad whose normals cancel (hoop load), face contacts < 0.3 N. Not a kN wedge, but above the pinch's
  towel numbers (summed peak <= 40 N on a 0.1 kg towel; the coat is 1.05 kg).
- **What changed the outcome (measured):** min_gap 1.5 mm (the pinch's towel value): 52-57 N summed at the close (pads on
  their stops inside the 3 mm coat, d1/d2); 2.6 mm: close 1-10 N but 8 / 12 (s*: pads pushed apart at the lift start);
  2.0 mm: 7 / 8 (g*, pinch on the collar middle), 12 / 12 (h*, side). A 10 cm band at z 0.73 (top 0.80) is out of the
  v4 arm's reach (reach1); at top 0.86 with an 8 cm band the pinch at z 0.806 is reached by the arm (wrist 8 cm back:
  reach2 err 0.0 mm, both y -0.14 and -0.22), the lift points by the arm (reach3).
- **Threading (E3/E4/X2) on the c7b coat: 11 of 11 with refine at (-0.18, 0.78)** (hk7, hkL, hkR + 8 hv_ variants:
  rig 1's h7/h8/h9 + hs_ set; hooked at 8.56-8.83 s through the end, settled, never on the floor, X4 1.04-1.05,
  hook contact 12-27 N; peak pad forces A 28-50 N, B 35-311 N (hkL: B's back pad under the tip, as rig 1's 146 N case)).
  A refine zone within ~7 cm of the loop's ends breaks it: refine (0, 0.75) hk1, (0, 0.78) hk3/hk4, (-0.10, 0.78) hk2
  all 0 of 1 (the 2:1-balanced cells split the collar edge between the loop ends and the opening collapses); no refine
  (hk5) and refine far away (hk6) hook, and rig 1's own rig still reproduces (hk0_a39 identical to h8).
- **Not rigged (a transition, not a gate):** the regrasp between the two: after the pick-up at the collar's side
  (material x -0.18) the left index enters the loop and the right hand re-pinches under the collar's middle (rig 1's B).
- **Level: stays L0 until the scene switch.** Next: the task.yaml switch + the rubric part.

## Scene switch (2026-11-21, MuJoCo 4.0.1): task.yaml / text / fakes / perturb switched to the table start

The rubric part (start-support swap) is a separate change.
- **task.yaml (version 2):** `chair` replaced by `table` (a4_static, kind console_table): top box half-sizes
  0.40 x 0.32 x 0.01 at z 0.85 (upper face 0.86), pos (0.76, -0.04, 0) so the near end is at x 0.36 and y spans
  -0.36..0.28; four 4 x 4 cm legs 6 cm in from the near end (x 0.42..0.46 world) and 2 cm in from the sides; region
  `top` {box: [[-0.40, -0.32, 0.86], [0.40, 0.32, 0.866]]}. The coat: type c7b_cloth, pos (0.36, -0.04, 0.862),
  yaw_deg 90, the task's params minus base / bar, plus shape drape_over, drape {at 0.90, edge_radius 0.01, drop 0.08},
  refine [{point: [-0.18, 0.78]}], fine 0.0125, refine_radius 0.04, refine_grade 0.03 (rig 4's m* rig scene;
  324 vertices = 221 grid + 10 loop + 93 refine). init_settle_s 8 -> 4.
- **Rest (null run, the task's scene with the standing body):** the coat lies still: max vertex move 1.7 mm between
  the null run's first and last frames; collar row at z 0.772-0.781 (band hanging ~8.5 cm), the limp loop the lowest
  part (z 0.73-0.76), coat x 0.347..1.08, y -0.34..0.26 (on the top). New source/rest_log written.
- **fakes.py:** coat_params() via c7b_cloth.split_params; `full(V)` completes every scripted a4 shape with the 93
  refine vertices (c7b_cloth.interp_matrix: V_extra = W @ V_grid); the coat-chair contact record became a coat-table
  record (on the top under the coat's flat part); exploits renamed coat_pushed_off_table / coat_rests_on_table (the
  hem's corner left on the table top). All 16 fakes build on the new rest log (324 vertices).
- **perturb.py / perturbation.yaml:** MOVES ("table", "coat"), the same 16 fixed shifts (+-3 cm, no yaw).
- **text.md:** Scene and Motion for the table; adaptation 3 rewritten (the ADL's chair start, the physics reason:
  capstan ~36 N + pad wedge, best 4 / 11; the table start 11 / 12 pick-up, 11 / 11 threading; 0.86 m labelled
  ESTIMATE from weak furniture-guide aggregates); adaptation 4 and readings 2, 6, 7 say table.
- **reach.yaml:** pinch_collar_on_table at (0.35, -0.22, 0.81) (rig 4's rig site; v4 arm reach2/3), box table_top.
- **taskcheck --write-rest --starts:** scene builds (85 s), audit OK,
  objects rest, real null run 0.00, rest log written, starts 16 / 16 build, audit clean and rest; success / exploits /
  one test FAIL only because rubric.py reads objs["chair"]: with the start-support swap in a scratch copy (CHAIR =
  "table", regions ("top",)) taskcheck's check_fakes gives success 100.00, null 0.00, exploits 16 / 16.
- **Rubric part:** on_chair -> the table's `top` region (Scene reads objs["table"]), ALLOWED hands [COAT, "table",
  HOOKS], texts and exploit names (chair -> table / start support).

## L1 re-check on the task's BUILT v2 scene (2026-11-22, MuJoCo 4.0.1, no body, no glue): NOT ready

Scripts: hc_task_pickup.py (rig 4's drape_pickup_rig.py, but every scene object of task.yaml
v2 (console `table` a4_static with legs, `coat_hooks`, `coat` c7b_cloth with its own fixed refine point) is built by
scene._build_part as build_scene does; task physics; `<compiler angle="radian" autolimits="true"/>`; perturbation.yaml
start shifts move table + coat; E2 = the rubric's on_support box +-4 mm / FLOOR_Z_M), hc_task_thread.py (rig 4's
hook_rig_c7b.py with hooks + coat via scene._build_part and the radian compiler), hc_reach_v4.py.
- **Radian check:** rig 4's rigs (drape_pickup_rig.py, hook_rig_c7b.py, coat_pickup_rig.py,
  table_pickup_rig.py) and rig 1's hook_rig.py declare only `<compiler autolimits="true"/>`. Their XML has no angular
  values (quats, slide joints, no hinge ranges / euler), and the re-check's copies with the radian compiler reproduce
  rig 4 bit for bit: threading tk7 / tkL / tkR = hk7 / hkL / hkR (same hook times 8.70 / 8.66 / 8.67 s, same loop
  end, same zmin series). So rig 4's threading 11 / 11 stands as is (the remaining 8 variants were not re-run).
- **v4 reach (hc_reach_v4.py, default body = V4_OPTION_CHOICES v4, HGB_BODY_DEFAULTS unset; wrist at the point and 8 cm
  back):** pick-up pinch (site z 0.805 +-1 cm) wrist8 reached by the arm at the official start (z 0.805 / 0.815; 0.795 by
  the trunk), at dx -0.03 (all three, arm), at dx +0.03 (trunk all three, arm at 0.815); lift points by the arm;
  threading finger / collar points at all three hooks by the arm except the right hook's finger contact points (trunk),
  as rig 1. Reach holds on v4.
- **Pick-up on the task's built scene: 4 of 8 (rig 4's lift path).** Official start (t_off): E2 at 5.71 s, held to the
  end, slip 1.1 mm, table force <= 27 N. Starts s1-s8 with seeds 0-7 (pinch site +-3 cm, height +-1 cm, approach yaw
  +-15 deg, speed +-30 %): s2, s4, s5, s8 pass (E2 4.7-6.1 s, slip 5-9 mm); s1, s3, s6, s7 FAIL: the coat snags on the
  table's near end (table force 146-266 N), the carrier stalls or the pads lose the coat (s1, s6, s7 dropped; s3 held
  but the coat still on the top).
  Cause: NOT the table's friction. The flex contact (a4_flex CONTACT) has priority 1, so the coat's own friction 0.5
  and its solref / solimp govern coat-table contacts in both rig 4's rig box and the task's a4_static (FURN 1.0) top.
  Observed: |dx| >= 0.024 m failed in all four (s1 +0.024, s3 -0.030, s6 -0.029, s7 -0.024), |dx| <= 0.017 passed in
  all four (s2, s4, s5, s8), with the seed tied to the start (the pinch's offset from the fine zone does not track it:
  0.2-1.4 cm in failures, up to 2.7 cm in passes). A "peel-up" lift path (up and +x along the coat) was worse (q_off / q_s3 / q_s7: 1 of 3; the
  pads pressed the coat into the top, up to 1369 N).
  Diagnostics: f_s1 / f_s3 / f_s7 (table geoms. friction overridden to 0.5) are bit-identical to p_s1 / p_s3 / p_s7 (e.g. 198.39 N,
  slip 15.6 mm): the priority rule holds, friction is not it. g_seed0 / g_seed6 (seeds 0 / 6 at the OFFICIAL start)
  both pass (E2 6.53 s = rig 4's m0 to the ms, and 6.96 s): the failures come with the start shift, not the seed's
  pinch / yaw / speed draw alone. And g_s1nom (the s1 shift, no seed) passes identically to the official start (E2
  5.712 s, slip 1.1 mm): a pure translation is invariant at the nominal pinch. So seed 0 passes at the official start and
  fails at the s1 shift: the perturbed lift runs close to a snag bifurcation, and round-off-level differences flip it.
  g_s7nom (the s7 shift, no seed): E2 at 6.35 s, but one pad lets go at 6.83 s (coat not on the floor; E2 held 58 %
  after the top). The lift path is marginal (rig 4's diagonal toward +y while the band is still below the top's edge), not the scene.
- **Not ready for L1.** Next: a more robust lift path (e.g. draw the band up past the top's edge first, then toward
  the person at the top's height, before any +y move), then re-run the 13 starts (s1-s8, h1-h5) with
  the batch script (its `W=` set to the new path); target >= 11 / 13. Threading (11 / 11, identical rig) and
  v4 reach are done.

## Rig 5 (2026-11-22, MuJoCo 4.0.1, the task's BUILT v2 scene, no body, no glue): pick-up RIGGED, official + 13 / 13 perturbed starts

Scripts: hc9_pickup.py (the re-check's hc_task_pickup.py unchanged except: per-segment duration weights
`Tws`, an optional blended path `blend=1` (not used for the claim), and a log of the largest coat-table contact when the
table force > 50 N), hc9_batch.sh (official + s1-s8 / h1-h5 with seeds 0-12 as the re-check's hc_batch.sh), hc9_sum.py (one
line per run), hc9_reach.py / hc9_reach_dense.py (v4 ReachChecker at the waypoints / densely ALONG the path).
- **Result (path E, `e_*`):** `way=-0.05,0,0;-0.05,0.02,0.40;-0.03,0.04,0.60;-0.12,0.05,0.85;-0.36,0.32,0.69`,
  `Tws=0.5,1,0.6,0.8,1.2` (x Tw 1.5 s, seed x0.7-1.3). Offsets from the grasp point g (official: 0.353, -0.215, 0.805):
  peel 5 cm off the end, lift nearly straight up beside the table's near end to z ~1.2 and ~1.4 (hand 2-5 cm outside the
  end, almost no +y), up and slightly back toward the body to z ~1.66, then over to the threading start (-0.007, 0.105,
  1.495) = rig 4's end point. Official start: E2 at 5.66 s, held to the end, slip 1.8 mm, table force <= 26 N.
  Perturbed (s1-s8, h1-h5 with seeds 0-12): **13 / 13 pass**,
  E2 at 4.67-6.86 s, held to the end, coat never on the floor (lowest vertex at the end z 0.61-0.68), slip at the end
  0.2-11.5 mm, table force max 23-31 N except h3 64 N / h4 43 N (the re-check's failures: 146-266 N). s1 / s3 / s6 / s7, the
  four re-check failures, pass with the same seeds.
  E2 (rubric form: both pads on the coat, no vertex within the top box +-4 mm, none below 1 cm, 0.2 s) is reached at the
  high point in every run and held for the rest (held fraction after the path end 1.00). Pad loads (rig 2's metric, summed
  |normal| incl. the hoop load on the pad rims) max 60-128 N, net axial squeeze 3.3-11.5 N mean (rig 4: 76-180 / 6-20 N).
- **Why the old path snagged (diagnosed with the contact log):** the coat only leaves the top when the hand is ~0.8 m
  (the coat's length from the pinch) from the near edge. Rig 4's path reaches that only at its end, while the hand is
  already far -x and the coat hangs below the top's level, so the last tail is dragged over the edge from below
  (the re-check's 146-266 N). Any +y (toward the wall) move while part of the coat is still on the top is worse: it pulls the
  coat's -y edge, which lies 2 cm from the board's person-side edge, over that edge and under the board (logged contacts
  on the board's underside z 0.84 at y -0.29..-0.36, x 0.39-0.73, 50-190 N). Paths that clear the shoulder by moving
  forward first fail this way: C (`c_*`) 1 / 2, V1 (`d_*`) official FAIL + s2 / s6 FAIL, s5 / s8 pass at 122-145 N.
  Path A (`a_*`: the same idea as E, rising 10-13 cm -x of the end) gave 13 / 13 + official, but its rise passes 10 cm
  from the right shoulder joint (pinch at (0.244, -0.18, 1.41), shoulder (0.158, -0.207, 1.384)): not reachable, rejected.
- **v4 reach of path E (hc9_reach_dense.py):** every sample of the stop-go path (3 per segment) at the
  official start and dx +-0.03 is reached by the ARM (only the blended variant's first sample, a 3 cm dip, needs the trunk).
  The closest approach to the right shoulder is 0.17 m at the official start and 0.14 m at dx -0.03 (z 1.34-1.41), reached
  with the wrist 8 cm below the pinch (fingers up, as the pads approach from below) or at the pinch; 'wrist8' (hand
  pointing away from the shoulder) fails there. The checker is wrist IK only (no hand-shoulder collision): this
  hand-beside-the-shoulder pose needs a check (like carrying a coat at the shoulder).
- **Not done:** the blended (`blend=1`) version of path E (motion naturalness is an L3 plan concern; the rig is stop-go
  per waypoint like rig 4's); threading stands at rig 4's 11 / 11 (identical rig, re-check), v4 reach of the pinch and
  threading points stands (re-check).

## v3 (2026-12-12, MuJoCo 4.0.1, WITH the body, no glue): ledge partition in front
- SUPERSEDES the table-start sections above (rigs 3-5, the scene switch and the L1 re-check describe v2's console table, no longer in the scene).
- Scene: a solid hall partition IN FRONT of the person (0.72 m wide, top 1.35 m (ESTIMATE), top y 0.11..0.19, an 8 cm x 21 cm
  ledge on the person's side, a 2.4 cm panel flush with the far face to the floor); the coat drapes over the ledge
  (`hang_over`, fold radius 0.045), its loop (13 x 1.1 cm tape) hangs under the ledge at z ~1.07. Hooks unchanged (tips y 0.23).
- Body evidence (reference/hang_coat/plan.py): a first run 87.46 (tape over the tip at the release); the reference run
  89.18, E1-E6, audit ok, PLACED hang (the tape lowered onto the shank behind the tip with both pinches closed; E4 fires
  before the release). Starts: s1 42.1 (E1-E4), s3 92.99 (E1-E6).
- Measured limits: pinches 3 tape vertices from the apex leave 3.3 cm to each loop end (the loop's opening <= ~2.6 cm
  tall: the collar can only pass the tip in FRONT of it, not under the shank); the hook tips are only 4 cm behind the
  partition's far top edge (2.5 cm on s3): the hung panel's edge can rest on it (1-5 vertices, <= 4 N) -> on_support blocks
  E4 / E5 on some trajectories. A 3 cm move of the partition toward the person broke the crossing (dev test, reverted).
