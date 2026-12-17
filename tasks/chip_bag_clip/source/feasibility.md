# Feasibility: chip_bag_clip (ADL-077), PENDING_PHYSICS

2026-11-14. Built on MuJoCo 3.14 today: drink_water's table and chair, the spring clip (a4_hinged, free
base). Pending: the chip bag (a4_bag envelope, MuJoCo 4.0.1). Body v3, seated.

## 1. Reach (source/reach.yaml, hoigenbench/taskkit/reach.py -> validation/seated_reach.py)

| contact | hand, kind | point (world) | class |
|---|---|---|---|
| press_start (the squeeze starts) | R palm | (0.0, 0.255, 0.745) | B |
| press_end_near_top | R palm | (0.0, 0.20, 0.745) | B |
| roll_right_corner | R pinch | (0.075, 0.18, 0.75) | A |
| roll_left_corner | L pinch | (-0.075, 0.18, 0.75) | A |
| clip_levers_pickup | R pinch | (0.18, 0.178, 0.75) | A |
| clip_onto_roll | R pinch | (0.0, 0.17, 0.77) | A |
| lift_rolled_end | L pinch | (-0.03, 0.235, 0.76) | A |

The palm contacts declare `touch: [table]` (the hand lies on the bag, millimetres above the table). First run: a palm
press at the bag's middle (y 0.28) was class C, so the squeeze starts at y 0.255 and the reading asks for a sweep over
a quarter of the bag's length (8.3 cm) rather than from the bottom (rubric.md reading 1).

## 2. Mechanism rig: the spring clip (chip_bag_clip_rig.py)

MuJoCo 3.14 standalone, the task's clip params, body v3's solver (implicitfast, CG 300, noslip 10, dt 2 ms).

- **Spring law** (passive hinge torque, mj_forward): 0.375 N m preload closed; at 9.9 deg (a 6 mm gap at the roll line)
  0.418 N m = 12.0 N at the jaw (35 mm) / 16.7 N at the lever (25 mm); at 13.2 deg (Q_PASS, 8 mm gap) 17.3 N at the
  lever; at the 25 deg stop 19.4 N. Inside the "5-20 N clamp, 10-25 N to open" estimate and below
  the ADA 309.4 22.2 N operable-part maximum (V).
- **Rest 2 s**: drift 0.007 mm, jaw angle -1.06 deg (the preloaded jaw sits 1 deg into its soft joint limit).
- **Clamp on a round roll stand-in** (a fixed capsule on the lower jaw, the jaw released from 0.25 rad): 3 mm roll ->
  3.3 deg, 11.2 N jaw-roll normal force (design 11.1 N); 6 mm -> 8.2 deg, 11.8 N (design 11.7 N). The 1.6-1.7 deg under
  the geometric angle is the ~1 mm contact penetration (solimp width 1 mm). These calibrate Q_ON_ROLL = 1.5 deg.
- **Run 1 failure, fixed**: without armature the preloaded spring drove the 5 g jaw 53 deg THROUGH its stop (the soft
  default joint limit cannot hold 0.375 N m on ~7e-6 kg m^2) and the clip slid 117 mm; armature 4e-4 kg m^2 (labelled
  in task.yaml) fixes it. It slows the jaw's snap to ~45 ms.
- Gravity cannot open it: the base hanging from the upper jaw gives 0.0014 N m against the 0.375 N m preload.
- Audit after reset: OK (taskcheck); the clip's hinge and spring are object-internal.

## 3. Planned physics and its gaps (chip_bag_clip_flex401.py)

The bag: a4_bag envelope 9 x 23 (361 vertices), 0.20 x 0.33 m, 4.5 g, vertex radius 0.5 mm, selfcollide auto, edge
equality (inextensible, no bending). Standalone on MuJoCo 4.0.1 with body v3's solver:

| case | result |
|---|---|
| A. flat, 2 s | rests: mean vertex motion 0.86 mm, 0.46 mm above the table; 22-24 ms/step |
| B. top folded over twice (two 3 cm flat folds), 3 s | **the roll stays**: turning 360 deg, 6 layers, extent 0.27 m at the start and the end (mean motion 2 mm); 35-48 ms/step (self-contacts) |
| C. B on the real clip's lower jaw, the upper jaw released from 0.30 rad (12 N spring) | **the clamp does not hold**: within 0.1 s the jaw closes to -3.8 deg (on nothing), the film is squeezed out of the jaws and displaced ~10 cm (max 26 cm), the roll partly unwinds; 62 ms/step |
| C at 5 N (k 0.1, damping 0.02: the low end of the sourced range, slower snap) | still squeezed out: jaw -0.4 deg, 2 band vertices between the jaws, turning 103 deg |

So in the planned model: the squeeze and the roll are physically possible (case B confirms the rubric's roll measures
on real 4.0.1 vertices and that the roll does not spring back), but **a rigid clip does not clamp this film**: the
light vertices (12 mg each) on a 2.5 x 1.5 cm mesh slip out between two flat jaws. Candidate fixes after the flip
(not tried): a finer graded mesh in the top band (0.75 cm made a pinch hold in a cloth test), a larger vertex radius, jaw
ridges / a capsule lip on the jaws, softer flex contact. Until one works, E5, E6 (X4, X5, X6, C5, M6, M7) are infeasible
in the planned model, not only unpassed.

Other gaps (text.md adaptation 1): no bending stiffness and no crease memory (a real laminate springs back; this roll
stays by itself: easier); no air (the squeeze is scored as the action); no chips; the roll is two flat folds >= 1.5 cm
(mesh); the initial "open" bag lies flat by its own weight.

Cost: 22-24 ms/step flat and 35-62 ms/step folded / clamped standalone, before the body (~15-20 ms/step on its own);
a hand pressing cloth was measured at 3-5x more: a 40 s episode (20 000 steps) is ~1-3 h of CPU per run.

## 4. Items no body can pass yet

All of them (pending_physics: no bag before the flip). Infeasible in the planned model as it stands: E5 / E6 and the
items on them (section 3). Specific doubts besides: pinching the top edge from flat (an edge pinch holds, a flat
pinch needs ~0.75 cm), folding with a 1.5 cm mesh, sliding the lower jaw under a lifted roll, M6's LDLJ band (kit
placeholder).

## 5. taskcheck

`hgb taskcheck chip_bag_clip`: every check passes (scene builds, audit, objects rest, real null run 0, do-nothing 0,
success 99.97, 15/15 exploits, perturbation, reach A/B, 20 tests). The pending part is not built by taskcheck: the
`requires: {mujoco: ">=4.0.1"}` key and scene.pending_objects say so.

## Clamp rig (2026-11-21): the clamp still fails; not ready for L1

Script chip_clamp_rig.py (rig kit rigkit.py), runs cc_*.
MuJoCo 4.0.1 standalone: the task's clip (a4_hinged, task params) and chip bag (a4_bag envelope, task params; the top
rolled by two 3 cm isometric folds, layers pressed to half height, the band over the lower jaw), the task's physics
block; stand-in (rig only) = a fingertip pad pressing the upper lever (cap 25 N, opens the jaw to its 25 deg stop) that
then lifts over 0.3 s, so the spring closes the jaw onto the roll; then no hand for 3 s.

| variant | result |
|---|---|
| task physics as written (iterations 100) | the film diverges within 0.05 s (NaN, auto-reset) with the jaw still open: **a flex scene needs physics.iterations 300** (stable in every run below) |
| base (radius 0.5 mm, no film-film contact) | jaw closes to -1.08 deg (closed on nothing), between_jaws 0 after 0.4 s; the band vertices end UNDER the lower plate (z -0.5 mm) or ABOVE the upper jaw: the jaws pass through the film; 35 ms/step |
| film-film contact on (conaffinity 17) | squeezed out: jaw -7 deg, the roll pushed 2-7 cm away; **510 ms/step** |
| radius 1.5 mm | jaw -3.7 deg, 3 vertices left between the jaws, 144 N wedge force; 41 ms/step |
| contact dmax 0.9999 (radius 0.5 / 1.5 mm) | diverges repeatedly (auto-resets) |

Why (agrees with a cloth-pinch contact probe): MuJoCo's soft contact sinks by
r = rho F / (m k) with m = the vertex mass. The film's vertices weigh 12 mg, so a 12 N clamp on a few vertices sinks
millimetres into a 1 mm thick film model: the jaws tunnel or wedge. Large flat jaws (6 x 8 cm, many cells under them)
also crumple the light vertices, as the cloth-pinch probe found for pads larger than one cell. Its working pinch needs a compressed
thickness stop (min_gap); a rigid spring clip has none, and adding a jaw stop would let a clip "clamp" without
squeezing, which defeats Q_ON_ROLL / "holds firmly".

Not shown, therefore: E5 / E6 (X4, X5, X6) and everything after them. Not rigged yet either: the squeeze (E2), the
two-fold roll by hand (E3, pick-up of the top edge from flat), the lever squeeze in the hand (E4). Candidate paths:
(1) a ridge / channel clip whose closed jaws keep a min gap, with a rubric change for
Q_ON_ROLL and a check that the bent film path holds a sourced pull; (2) a heavier, thicker film model in the clamp
band (a labelled numerical choice); (3) the deformable mode (shell elasticity; the deformable
physics mode). Scene unchanged (the bag stays a pending object); taskcheck not re-run.

## Jaw-stop rig (2026-11-21): jaw stop clamps; E4 -> E6 chain rigged; E2 / E3 NOT yet; not ready for L1

Scripts chip_stop_rig.py, chip_insert_rig.py, chip_squeeze_rig.py, rollcheck.py (= the rubric's own
roll_measures / rolled / panel_gap on rig frames). MuJoCo 4.0.1, the task's clip and bag via
their builders, iterations 300, rig-only stand-ins (rigkit pinch / palm), no glue.

**Jaw stop.** The clip hinge's lower limit at 0.393 deg = a 0.24 mm gap at the roll line (35 mm from the pivot)
= 6 layers x 40 um (the laminate estimate), stiff limit (solreflimit 0.004 1, solimplimit 0.95 0.99 0.001;
string edit of the built joint in the rigs: the a4_hinged option is not written yet). It stands in for the film's
incompressibility (a 12 mg vertex has no thickness stiffness). Results:
- s1: the jaw closes on the rolled band and sits at 0.373 deg; 19 band vertices between the jaws; clip-film normal force
  8.4 N, steady for 2.5 s hands-off; 38 ms/step.
- p_cap3 / p_cap8 (pull test: palm holds the bag's bottom end, a pinch drags the clip away): holds 0.77 N with 0.0 mm slip,
  slips out at ~0.9 N (only the 2 body layers carry the pull: no film-film contact inside the roll).
- Rubric consequence: Q_ON_ROLL 1.5 deg is unreachable (the angle is ~0.37 deg clamped or empty): a rubric change
  (clamped = band vertices >= 4 & clip-film force >= 1.0 N & q < Q_PASS), to implement with the scene change (rubric.md section 9).

**E4 -> E5 -> E6 chain (i2, chip_insert_rig.py defaults).** Start constructed like the clamp rig's roll: fold2 roll, the bag's part
left of x 0.07 turned up 12 deg (isometric; the left hand has lifted the rolled end, text.md), pinch L closes on the roll's
left end at x -0.06; pinch R (pads on the upper lever / under the lower lever, 20 N, clip nose-down 10 deg) holds the clip.
- E4: the lever squeeze in the air opens the jaw to 23.9 deg (>= 13.2 = Q_PASS).
- Slide: 5.8 cm +y from the roll's front edge, 26 band vertices between the jaws.
- Release: the jaw springs shut on the roll (0.37 deg, 20 vertices, 7.9 N).
- Then L lowers the end, opens, slides its lower finger out of the roll's end (-x), rises; R backs out.
- Hands off 2.5 s (7.5-10 s): 7 vertices between the jaws, clip-film 2.42 N, q 0.37 deg, rolled (turn 365 deg, 6 layers,
  5.7 cm shorter), clip on the table (base 1 mm up). That is E5 + E6 under the v2 clamp rule. 25 ms/step.

**E2 squeeze: FAILS in this model.**
- sq1 (palm 4 N, sweep 11.5 cm toward the top): the whole bag slides 11 cm with the palm. Skin-film mu 1.0 (skin priority)
  beats film-table 0.5.
- sq2 (+ a left palm holding the bottom end, 5 N): the palm plows the front panel into a pile at the open mouth (turn 130 deg,
  gap 5 mm, normal 26 N); the bag still creeps; sweep 4.1 of 8.25 cm.
- Cause: no bending stiffness, so any in-plane compression buckles the film; a real laminate lets the hand slide over it.
- Ideas not tried:
  (1) a rolling palm: heel-to-fingers rocking, so the contact point moves with no slip (rubric only reads the contact point);
  (2) shorter strokes inside one pressing run;
  (3) a material change (contact_model.py keeps skin mu >= glass for plastics, so lowering skin-film mu is against the model).

**E3 roll from flat: not rigged.** Plan:
- A cloth-probe gather pinch on the rim corners (flat recipe: dip 2 mm, gather 5 cm; the gather
  axis along the bag's 1.5 cm rows).
- Two flips, or a scroll (Pinch + a roll hinge about x, 360 deg while translating ~6 cm), then withdraw along x.
- The left pinch stays on the roll for the lift (text.md), which feeds the i2 start.

**Scene change still to do (with the clamp rule):**
- a4_hinged opt-in hinge keys solreflimit / solimplimit.
- task.yaml: clip range_deg [0.393, 25] + those keys; the bag from pending_objects into objects; physics iterations 300
  (the clamp rig: 100 diverges); status implemented.
- `hgb taskcheck chip_bag_clip --write-rest --starts`. Body reach on v4 not re-checked (reach.yaml points unchanged).

## Squeeze and roll rigs (2026-11-21): E2 rigged (rolling palm); E3 fold 1 works, fold 2 + release NOT yet; task v2 scene change done; not ready for L1

Scripts chip_squeeze_rig.py (modes roll / rock / tbl) and chip_roll_rig.py (new).

**E2 squeeze: RIGGED with a rolling palm** (chip_squeeze_rig.py `roll=0.13 shape=capsule tbl=0 press=3 every=0.016667`, run rp11):
a skin capsule of radius 13 cm (the curved palm, heel to finger pads; axis x, 8 cm wide) on y / z slides + a hinge about x
driven to theta = -dy / R (rolling, no slip: no drag on the front panel, which plowed in sq1 / sq2), press cap 3 N.
The rubric's own e2_detect logic on the 60 Hz log (clean_episodes(W >= 2 N), gain = u - running min): sweep 11.6 cm
(>= 8.25), panel gap 2.0 mm max (<= 5), the bag's seam moves <= 2 mm, hand-bag force 2-6.8 N (C4 full <= 30). The palm
turns 36 deg by the threshold frame (51 deg over the whole 11.5 cm): heel-to-fingers rocking. R 10 cm also passes (rp12,
9.3 cm); R 6 cm passes (rp9 / rp10, 11.5-11.7 cm) but turns 80-110 deg.
- Limit (L3 risk): the rolling palm collides with the film only (contype 0 / conaffinity 16). With table contact too
  (tbl=1) every capsule / cylinder run blew up at ~1.1 s (rp1-rp4: the convex palm + table squeeze the 12 mg vertices);
  press 4.5 N without table contact also blew up (rp7, rp8). The body's hand does touch the table, so an L3 plan needs
  the same light press (~3 N) and should be checked early.
- Tried and failed: a flat box rocking heel-to-fingers (rk1 / rk2: 40-90 N wedge sums, panel gap 30 mm).

**E3 roll from flat: fold 1 works, fold 2 / release not yet** (chip_roll_rig.py: two disc pinches + a roll hinge
about x, gather-pinch at the corners x = +-0.075, squeeze axis world y, a half-circle swing about a fold line `rho`
beyond the pinch while the pads roll -180 deg; pads collide with the film only (tbl=0): with table contact the pads put
their press on the table and gather nothing, rr1: 0.1-0.3 N, 0 vertices).
- rr3 (dip 2 mm, press 2.5 N, gather 3 cm, rho 3 cm): fold 1 gives turn 196-213 deg, 6-8 layers, 7.5 cm shorter (both
  pinches 2-6 vertices, 1-5 N). Fold 2 (re-gather at the fold-1 edge) reached turn 336-346 and `rolled` (336 deg, 7
  layers, 13 cm) for 0.25 s; rr5 (+ slide-out) `rolled` 13 frames = 0.65 s with best turn 456.
- Failure: after opening, film stays hooked on one pad (R b-pad still 3-7 N while open, slid out and lifted), so the
  release drags the roll apart (end turn 116-244, 4 layers) and the slide-out (xout) drags the L corner column away
  (rr4 crashed: no corner vertices left for fold 2's edge search).
- Next: release that does not hook: open wider (the gathered ridge wraps a disc), lower the pinch force before opening,
  withdraw along the squeeze axis away from the roll, or smaller discs (r 6 mm); fold widths 2-2.5 cm (13 cm shorter is
  more than the text's ~3 cm roll); then E3's 0.5 s hold with a hand on the band, and both hands (C1).

**Task v2 scene change (done):** clip hinge range_deg [0.393, 25] + solreflimit [0.004, 1] + solimplimit [0.95, 0.99,
0.001] (new opt-in keys in build_a4_hinged; default XML identical for all 7 a4_hinged items;
other tasks re-scored = the v4 baseline: gfci 98.30, old 98.23, pic 98.40, tv 49.249, dw 90.974); chip_bag pending_objects ->
objects; physics iterations 300; status implemented, version 2; text.md adaptation 1 (the
jaw stop); fakes.py / the jaw-stop rigs read the bag from objects. The rubric's clamp rule: rubric.md section 9.

## Audit fix and roll release (2026-11-21): audit fixed (opt-in object_frame); E3 release diagnosed (embedded vertices), NOT solved; not ready for L1

**Audit (fixed).** taskcheck (`--write-rest --starts`) FAILED the audit and all 16
starts: with the bag moved from pending_objects to objects (task v2), `a4_bag` registered no scene object, so the audit read
its 361 vertex bodies `chip_bag_<k>` as 361 objects and flagged the flex and its edge equality (`eq0 (flex)`) as coupling
different objects. Fix: new OPT-IN `a4_bag` param `object_frame: true` (hoigenbench/sim/objects/a4_flex.py; frame = the back
panel's centre vertex body, as a32_cloth does for a4_cloth; default off, XML unchanged), set in
task.yaml: audit ok.

**E3 roll from flat: the release hook is EMBEDDED VERTICES, and the gather window is narrow** (chip_roll_rig.py, new
options rel_grip / xwide / rise1 / dz2 / keep / npz, a per-pad `emb` count = film vertices inside the disc volume;
runs rr6-rr8, f1a-f1e):
- f1a (the previous section's settings, min_gap 0.5 mm, press 2.5 N, dip 2 mm): the 1-3 vertices "between" the faces are INSIDE the discs
  (emb = n through the whole hold): a 2-panel ridge (4 x 0.5 mm vertex radius) cannot fit a 0.5 mm stop. On opening
  (even 12 mm per pad past open, xwide) the embedded vertex rides out with its pad (R 4.5-6 N while open) and drags the fold.
- Larger stop: min_gap 3 mm / 4 N (f1b) and 4 mm / 3 N (f1c): the film tunnels through the table (z min 0.59-0.70 m) during
  the close or at the wide release (pads collide with the film only; a pad rim pressing 12 mg vertices into the table).
- Softer press: press 1.5 N, dip 0 (f1d, f1e, min_gap 1-1.5 mm): the pads never load the film (0-0.6 N): nothing gathered.
- rr6 / rr8 (2 folds + ease to 1 N + 12 mm wide open + 1 cm straight rise): fold 1 the same as rr3 (turn ~200, 6-8 layers),
  then the hooked release lifts the band 4 cm; fold 2 grabs a crumple; end 2 layers (rr6) or a bunched 26 cm-short wad
  (rr8, 235 N); rr7 (2.5 cm folds) crashed (a corner column dragged away, edge search empty).
- Conclusion: a disc gather-pinch on this film (radius 0.5 mm, 2.5 x 1.5 cm cells, no bending) has no window where it both
  grips (dip >= 2 mm) and releases (no vertex inside a pad), and the turn measure flickers on the crumpled middle columns
  (e.g. 125 -> 358 deg in 0.05 s). Options: (a) a finer top-band mesh (text.md adaptation 4 already
  names it) so a pad face clamps triangle interiors (the cloth-pinch mesh rule: face <= one cell, needs ~1.5 cm cells in x too);
  (b) a different stand-in: a crease press (a flat finger bar pressing the band down beside the pinch while the pinch opens
  and withdraws, so the film is held by the press, not the pad); (c) a rubric / ADL change for E3 (e.g. one fold + crease)
  only under the change rule with evidence (a), never to fit the rig.

## Edge-pinch rig (2026-11-22): edge pinch (nail under the edge) folds the band with no embedded vertex, but every pad force is 0.01-0.07 N; E3 NOT shown; not ready for L1

Script chip_edge_rig.py (timeline + rubric E3 reading: tl.py RUN.json), runs
e1-e7 (json + npz vertex frames). Each hand: the thumb's nail (a thin skin plate 16 x 14 x 0.5 mm,
tilted 10 deg front-down, lowest corner 0.25 mm below the table top: it collides with the film only) slides 1 cm along the
table under the open top edge; the index pad (box, 3 mm thick) closes on the rim over the nail (force cap `grip`, joint stop
`min_gap`); a half-circle swing about a fold line `w` beyond the edge while the wrist rolls -180 deg lays the band on the
front; the thumb lifts while the index opens by the same amount (the index stays), the index slides out (+y, or +x for the
right hand on the last fold), rises, rolls back. Fold 2 re-takes the fold-1 crease the same way. No glue.
- **No embedded vertex in any run** (emb 0, film z min >= 0.06 mm above the table: no tunnelling): the edge pinch avoids
  the ridge hook of the release runs above.
- **The pad forces are 0.01-0.07 N in every run, whatever the cap.** Cause (the key finding): a film vertex weighs 12.5 mg
  (4.5 g / 361) and MuJoCo's soft contact gives F = r m k / rho (the cloth-pinch probe; pad solimp 0.99 -> rho 0.0101,
  k = 1/(d tc)^2 = 63.8e3): a vertex pressed 0.2-0.3 mm (less than its 0.5 mm radius) carries ~0.02 N. e3 (min_gap 0.5 mm,
  cap 3 N): the rim vertices sit 0.2 mm above the nail face under the index, 0.02 N per pad. A pad reads >= 0.5 N only with
  vertices INSIDE it (f1a above), which is the release hook. 0.02-0.07 N is still enough to carry the band (~1 g).
- e1 (min_gap 1.2 mm, w 2 / 2.5 cm, +y release): fold 1 turn 221-239 deg held, 180 after the release (layers 4, shorter
  2.7 -> 1.3 cm: the index slide-out drags the band back); fold 2 turn 334-366, layers 6, 4.3-6.0 cm shorter, `rolled` for a
  0.6 s run from 11.0 s (during the release / slide-out), then lost when the pads rose (81 vertices lifted up to 4 cm: the
  weightless film rides on the index pad).
- e3 (min_gap 0.5 mm): fold 2 turn 315-329, layers 6, 2.95 cm shorter (< 3): not rolled. e2 (tilt 15 deg): fold 1 only
  ~100 deg. e4 (nail mu 1.0, cap 2 N): the nail pushes the edge instead of sliding under; nothing lifted. e5 (+x slide-out on
  both folds, L keeps the roll): fold 1's x slide-out dragged the left corner 9 mm toward the person; fold 2's left pinch
  closed on nothing.
- e7 (e1 + w2 3 cm, keep=L, the right hand withdraws +x 3.5 cm on fold 2): after the right hand left, `rolled` for 0.4 s
  (turn 344-350, 6 layers, 4.5 cm shorter), then its rise / move back over the roll (the film draped on its index, 0.02-0.03
  N) disturbed it: end turn 283-327 (flickers), 5 layers, 3.4 cm. e6 (w1 2.5 cm): fold 1 holds 180 deg through its
  release, but fold 2's nail never got under the crease (index at its stop, 0 N): nothing re-taken. The script now leaves
  the released hand risen out to the side when the other keeps the roll (e8).
- **e8 = the E3 rig** (`chip_edge_rig.py OUT.json min_gap=0.0012 w1=0.02 w2=0.03 out_dir=x keep=L out_x=0.05`, deterministic:
  identical to e7 up to 10.5 s): both hands fold twice; on fold 2 the right hand withdraws +x 5 cm out of the fold's end
  and stays risen to the side, the left keeps the roll's left end (the text: the right hand lets go for the clip, the left
  lifts the rolled end = the i2 start above). `rolled` (the rubric's roll_measures via rollcheck.py) for 1.25 s from 11.25 s
  (turn 347-360 deg, 6 layers, 4.5 cm shorter), a 0.25 s flicker of the turn measure only (174 deg; layers and shortening
  unchanged: the unwrap on a near-vertical segment, as in the release runs above), then rolled to the end (13.45 s: turn 350, 6 layers,
  4.5 cm). No embedded vertex, no tunnelling, pad forces 0.00-0.02 N. Caveats: one
  deterministic run (no perturbed starts); on fold 2 the index sits at its stop (the crease is carried on the nail, not
  clamped); E3's touch passes only under the v3 touch rule (e8 at 0.01 N: touched, E3 at 11.25 s; at 0.5 N: never touched).
- **E3 by the rubric's own reading fails in every run on the touch, not only the geometry:** e3_detect needs a hand link on
  the top band at > 0.5 N (K.touching body default) within 0.5 s before the roll forms; no non-engulfing finger contact
  on this film reaches it. Proposed: the v3 touch rule (rubric.md section 9; rule (a)).
- Next: (1) the touch rule (v3); (2) geometry: hold the roll with one hand (keep L) while R withdraws along
  +x; withdraw the index only after the thumb presses the band (the film follows any moving skin contact: mu 1.0 skin vs 0.5
  film-film, no weight to resist); the fold-2 re-take is the fragile step (it often works by draping, the index at its stop).

## Shelf-pinch rig (2026-11-22): draw-to-the-edge "shelf" pinch, body-sized box pads, nothing inside the table; E3 rigged (c7)

Fixes two faults of the edge-pinch rig (its nail plate sat 0.25 mm inside the table; its palm-up landing
was reach D). No scene, rubric or task.yaml change; no shared-library edit. Script chip_shelf_rig.py
(docstring = the sequence), timeline + E3 reading at the v3 0.01 N: tl2.py RUN.json; runs
saved as json + npz vertex frames.
- **Strategy (what people do with a flat sheet on a table: draw it to the edge):** per hand, side-on (fingers along the
  edge, palm down, thumb toward the person; the fold is forearm rotation): (1) the index pad presses the band 3 cm behind
  the open edge and draws the bag 15.8 cm toward the person until the edge reaches the table's front edge (the thumb
  hovers 1 cm up); (2) the thumb goes round the table edge and waits IN FRONT of it (back face 0.8 mm from the table's
  front face, top face 0.8 mm below the table top: outside the table); (3) the index draws the band a further ~2 cm, so the
  open edge row slides off the table onto the thumb; (4) the index lifts, moves over the thumb and closes (servo to a 0.7
  mm gap, cap 3 N); (5) the edge-pinch rig's half-circle swing about a fold line 2 cm beyond the edge with a -180 deg roll (after a 4 mm
  back / 8 mm up lift-off, so the thumb clears the table corner); (6) the thumb lifts, the index opens and slides out +y;
  (7) fold 2: the index presses the bag body behind the folded stack and draws it ~4.4 cm so the fold-1 crease lands on
  the thumb (`auto`: crease row to the thumb's centre), re-take with a 1.6 mm gap, swing about a line 3 cm beyond the
  crease; the right hand opens and withdraws +x 5 cm out of the fold's end, the left keeps (the edge-pinch rig's e8 ending).
- **Body-faithful pads:** thumb box 20 x 16 x 8 mm, index box 20 x 12 x 6 mm (no nail), skin mu 1.0, condim 3; both collide
  with the film AND the table (contype 0 / conaffinity 17). Logged per frame: pad-table force and the lowest pad corner
  above the table's footprint (`inside_mm`).
- **c7 = the E3 rig** (`chip_shelf_rig.py OUT.json npz=1 auto=0.0001 min_gap=0.0007 mg2=0.0016`, official flat start, task
  dt 0.002, iterations 300; re-run c7r with the final script, md5 75ffb780, log identical): fold 1 turn 218-248 deg / 4 layers / 3.0 cm shorter at landing; the +y slide-out rolls it on to
  turn 288-331, 6 layers, 4.5 cm, so the rubric reads `rolled` from 12.21 s for 0.9 s (a pad on the band >= 0.01 N in the
  0.5 s before: E3 at 12.21 s under v3), then fold 2; END: rolled for the last 2.4 s (18.1 -> 20.5 s, turn 337-359 deg,
  6 layers, 5.3 cm shorter). Pad film forces 0.01-0.12 N; 0 embedded vertices; pad-table force 0.00 N in every frame; lowest
  pad corner over the table 0.82 mm ABOVE the top; no film vertex inside the table (min z over the footprint +0.04 mm; film
  hangs to -11.6 mm only along the front face, y = -0.8 mm).
- **Perturbed starts: 0/4** (bag +-1 cm, +-3 deg; perturbation.yaml allows +-3 cm / +-10 deg; `sx= sy= syaw=`, the hands aim at
  the shifted bag): p1 (+1, -1 cm, +3 deg) / p2 (-1, +1 cm, -3 deg): fold 1 forms (200-270 deg, 4 layers) and is dragged
  open by the release / the return to the shelf (p2 collapses at 10.8 s, turn 23); q1 / q2 (= p1 / p2 + out_y 5 cm): q1
  reaches 307 deg / 5 layers / 6.3 cm but ends 229 deg, 4 layers (not rolled); q2 collapses at 11 s as p2. So c7 shows
  feasibility, not robustness: the fold-1 release and the hand's return over the fold are the fragile steps.
- Caveats: at the end the left pinch carries 0.00 N (the roll rests on its
  own) and the withdrawn right index still has film draped on it (0.07 N at x 0.125: the weightless film follows skin,
  as in the edge-pinch rig): a plan must lower / slide the hand off before E5/E6's hands-off. c8 (fold-2 gap 1.2 mm instead of 1.6):
  END not rolled (turn 180, 8 layers), so the fold-2 re-take gap matters. The roll ends at the table's front edge (edge
  row y -8 mm), so the clip (E4 -> E6, the i2 chain) is applied there, not at the official top position: not re-run.
- Reach v4 (reach_shelf.py, task furniture boxes): all 12 poses class A (both hands:
  drag start y 0.19, drag mid, the shelf pinch at y -0.011 z 0.739, the swing top, fold-1 and fold-2 landings palm up).
- Dead ends (do not repeat): condim 4 box pads on film lying on the table diverge at first contact (a1 / a3 / a5, dt 0.002
  and 0.001; condim 3 is stable at the task dt, b2); a 3 mm thumb-table gap lets the edge row fall into it (c1: row at z
  -7 mm); the bag's two panels' vertices COINCIDE at 0.5 mm, so a 2-panel stack is 1 mm thick and a 1.2 mm gap holds nothing
  (c3 / c4); a 1.7 mm index height never touches the film (a1).
