# pasta_bag feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

Seven declared contacts (source/reach.yaml), all class A: take the bag by its top (left), hold it upright, take the
scissors (right), the cutting grip at both ends of the cut line, lay the scissors down, tip the bag over the pot.

## 2. What builds today (MuJoCo 4.0.1) and its sources

- Table, chair: drink_water's.
- Pot: the `cup` builder at pot size (inner 180-190 mm, 110 mm deep, 3 mm wall, 1.0 kg: estimates for a 3 qt pot; the
  handle-less stand-in is adaptation 3). Rests; audit OK (its hidden smooth hull is the builder's own, allowed).
- Kitchen scissors: a4_hinged, two 41 g halves (82 g: YCB scissors, the catalog's mass_refs), blades 90 mm, loops
  of 6 mm bar (inner ~34 x 18 mm), pivot frictionloss 0.006 N m, damping 1e-3 N m s (estimates). Rests; audit OK.

## 3. Planned physics and the gap

- **The bag** (pending `bag`, builder a13_sealed_bag): an a4_bag-style pillow pack (two panels of 9 x 13 vertices
  sharing all four seams, the top seam sealed), 20 x 28 cm, ~6 g of film (estimate), inextensible 2D flex with no
  bending (4.0.1 under the body's solver). The film itself runs today (a4_bag builds on 4.0.1); a bag
  that HOLDS 300 rigid particles is untested (particle-film contact count and cost).
- **The pasta** (pending `pasta`): 300 rigid spheres of 6 mm radius, 1.5 g each (454 g; estimates); particles need
  iterations 300 (drink_water). Cost: a granular pour is ~16x a rigid scene (estimate).
- **The gap: the cut.** The film must part along the line where the blades close. MuJoCo 4.0.1 cannot cut, and
  emulated cutting is not allowed; a peel / breakaway law inside the bag would keep the strip attached. The task
  waits for real separation physics.
- **What today's engine gives** (fake `rigid_4_0_1`): the blades close on the film and stop; no column parts; no cut
  event, so the pour (gated on the cut) never counts.

## 4. Items no body has passed yet

All of them (pending_physics): E3-E6 and X2, X4, X5, C1-C3, C5 need the planned bag; E2 / X1 (take the scissors) and
the scissors' set-down (E4 / X3, gated on the cut) build today but are untested.

## Scissors and pour rig (2026-11-21)

MuJoCo 4.0.1, no body, no glue, rigkit stand-ins (rigkit.py, authoring rig, not released).
Scene unchanged (no taskcheck re-run). **Not ready for L1**: the pour is not shown yet and the cut is not rigged.

| interaction | gating | status | evidence |
|---|---|---|---|
| take the scissors (E2 / X1) | X1 | **rigged** | `scissors_rig.py` -> runs/sc8.json: two loop-filling skin pins (r 8 mm) in the finger loops, closing squeeze (cap 3 N each); lifted 6.0 cm, carried 5 cm |
| open / close strokes | (X2) | rigged on the table | sc8: 3 strokes q 0 -> 47.6 -> -2 deg (rubric window 20 / 3 deg met 3x). In the air the pin-friction grip drops the scissors when the squeeze reverses (a hand carries the loops on the fingers, blade plane vertical): not shown |
| set down closed (E5 / X3) | X3 | **rigged** (end state) | sc8: on the table, q -0.22 deg, speed 0, no pin contact for 1.0 s |
| bag holds the pasta | X4 | **rigged** (opened-bag stand-in) | `pour_rig.py` -> runs/p2_fm02.json: 300 / 300 spheres stay in the hanging film bag through settle 1.2 s, lift 12 cm, carry 26 cm |
| pour into the pot (E6 / X4 / X5) | X4 | **NOT shown** | runs/p3.json, p4.json: the film slips out of the pinches at 13 deg (p3) / 25-60 deg (p4) of tip; the bag drops; 0 in the pot |
| cut across the top (E3 / E4 / X2) | X2 | **NOT rigged** | blocker; a stress-driven fracture model is allowed |

Pour rig details (`pour_rig.py`, authoring rig, not released):
- Opened bag = a4_bag's `open_box` film, 0.14 x 0.06 x 0.22 m (perimeter 0.40 = the 20 cm pillow; 22 cm = the 28 cm
  bag less the 6 cm strip above the cut), 9 x 11 rows; pasta = the pending object's 300 rigid spheres r 6 mm, 1.5 g,
  friction 0.4 (estimate), particles.py bits. Held by two pinches at the mouth's two ends (pads facing y, roll hinge
  turned to the hold axis), tip about that axis toward the pot.
- Finding 1: the stock a4_flex bits (contype 16 / conaffinity 1) meet neither particles (contype 2) nor the pot's walls
  (contype 8): the film needs conaffinity 11. A real a13_sealed_bag builder must set this.
- Finding 2: film radius 1 mm leaks pasta through the film (55 / 300 in 1.5 s, bag bottom on the table); 3 mm: 10 / 300;
  4 mm diverges (MuJoCo auto-reset). Bag hanging (bottom off the table), 3 mm: 0 / 300.
- Finding 3: at the task's film mass (5-6 g) the edges strain 12-31 % under the 454 g load and the model explodes
  within 0.8 s (p1_air_fm0.005.json); at 20 g (numerical vertex-mass conditioning, 4x) it holds, strain ~8-17 %,
  16-25 ms/step at iterations 300.
- Finding 4 (the gap): pinching film under a 0.45 kg load that turns with the tip fails (strain 20-41 % at the pads,
  pads 12-20 N caps, r 8-12 mm). Next: a second stand-in under the bag's bottom during the tip (a two-hand pour), a finer
  mesh at the hold, or a flex pinch helper.

## Two-hand pour rig (2026-11-21): two-hand pour (palm under the bottom) tried; pour still NOT shown

Script pour2_rig.py (authoring rig, not released) = pour_rig.py + stand-in C (`palm=1`): a skin box 8 x 10 x 1.6 cm on
x / y / z slides + a hinge about the tip axis (world y), force caps `cf`, aimed `cin` into the bag's bottom along the bag
axis, following the tip on the rigid arc (people pour with one hand at the mouth and one under the bottom). Film 20 g,
radius 3 mm (the scissors and pour rig's numerical choices), runs q1-q3.
- q1 (pinch 12 N, pad r 8 mm, cin 4 mm, cap 12 N): the palm carries 3.5-5 N through the lift and carry (300 / 300 in the
  bag), but at 6 deg of tip the pinches hit their caps (26-30 N), edge strain 0.42, the bag leaves both pinches at 4.2 s
  and falls onto the pot with the pasta inside (0 in the pot).
- q2 (pinch 20 N, pad r 12 mm, pad_dz 2 cm, tip 3 s, palm cin 0, cap 10 N): palm contact intermittent (0-9 N); the bag's
  bottom swings toward the rim (bottom-minus-rim -0.215 -> -0.018 m) as the pasta shifts; pinch A lost at 19 deg (47 N),
  B at ~55 deg; strain then 5-10 (numerical breakdown); 4 in the pot max, 283 spilled.
- q3 (same, no palm): 0 in the pot (the scissors and pour rig's p4 again).
- Reading: the limit is the film model under 0.45 kg (strain 0.1-0.26 even when held, and it breaks down once the load
  shifts), not only the grip. Next: a cupped support under the bag's BODY (not the bottom face) through the whole tip, or a
  stiffer film representation (finer mesh at the holds / heavier film in the hold band, labelled numerical choices).

## Cradle pour rig (2026-11-22): cradle hand under the bag's body + box-pad mouth hold at dt 0.001: pour RIGGED (k2, 43 % in the pot, both hands holding); the cut is not, so NOT ready for L1

Script pour3_rig.py (authoring rig, not released) = pour2_rig.py + stand-in C moved off the bottom face (`cradle=1`):
a cupped hand in the bag's frame, a skin palm plate on the +x wide face (the face that ends up UNDER the bag once it is
tipped past ~60 deg; `ph` along the bag from its bottom, `pw` wide) + a lip under the bottom face (`fl`), x / y / z slides
+ a hinge about the tip axis, caps 12 N / 6 N m, following the bag's rigid tip arc. pour2_rig.py's palm under the bottom face
points UP past 90 deg, so it handed the load back to the mouth pinches. New probes: botc / pastac / rimc, carrier
positions vs targets, film vertices embedded in the cradle (`emb`, 0 in every run), final contacts by geom, side
snapshots (`snaps=`). New options: `box=1` (box pads at the mouth, condim 3, `psolref`), `dt` (numerical choice),
`cup` (thumb / little-finger walls, untested). Film 20 g, radius 3 mm (the scissors and pour rig's numerical choices).
- c1 / c2 (L-cradle, ph 10 cm, lip 8 cm, tip 2 / 3 s): the mouth pinches are lost at 5-20 deg (pad forces 20-43 N) and the
  bag slides off the cradle; 0-1 in the pot.
- **f2 = g1** (flat-hand cradle ph 16 cm, lip 4 cm, tip 4 s, cylinder pinches; repeat identical): the pinches lose the
  mouth at ~25-30 deg (4.6-5 s), the cradle alone carries the bag through the tip (cradle film force 2-6 N, 0 embedded),
  and the pasta pours: **in_pot 97 / 300 at 8.0 s (32 %), 105 at the end (35 %), 7 spilled (6 % of poured), 188 left in
  the bag**, tipped 96 frames. E6's terms would read: in_pot >= 30 % yes, a hand (the cradle) on the bag yes, tipped yes.
  Caveats: the mouth hand has let go; the bag has drifted ~10 cm sideways (+y) to the palm's edge (Cp-film 18 N during
  the hold); the pour stops at 35 % with the mouth crumpled; the rig's "back upright" phase brings the palm plate down onto
  the pot wall (12 N at the end: a program artifact, the return should first move away from the pot).
- Not robust: h1 (= g1 with no aim into the bag, cin = cinx = 0) pours 0 (the crumpled mouth stays shut through the hold);
  h2 (tip 5 s) pours 0 during the hold and 129 (43 %) only while the bag is turned back upright; g2 (tip 140 deg, hold
  3.5 s) wedges the film against the palm (358 N), 0 in the pot; f1 (pinch 6 N, tip 2 s) slides off, 74 in / 220 spilled.
- **k1 (g1 + box pads at the mouth, dt 0.002): the mouth hand HOLDS through the whole tip and hold** (pads 10-30 N, first
  time in these rigs), but the pinches gather the short walls and the mouth closes (snapshot k1_6.5_side.png): 0 in the pot.
- **k2 = THE POUR RIG (g1 + box pads at the mouth + sim_dt 0.001 + pad solref 0.002, the film-pinch numerics):
  BOTH hands hold the bag the whole run** (mouth pads 24-29 N through lift, carry, tip, hold and return; cradle 2-4 N;
  0 embedded vertices; film strain 0.03-0.07) **and the pasta pours during the hold: in_pot 124 / 300 at 8.0 s, 129 at
  the end (43 %); 25 spilled (16 % of the poured: pieces bounce off the pot and roll off the table); 146 left in the bag;
  tipped 92 frames.** E6's terms: in_pot >= 30 % yes (from 7.6 s), hands on the bag yes, tipped yes; X5's band (30-70 %)
  full; C3 (spill <= 5 % full, 0 at 30 %) partial. Caveats: one run; the rig's return brings the palm plate onto the pot
  wall (12 N at the end; k3 / k4 below test a return 6 cm away from the pot); needs `episode.sim_dt: 0.001` for
  pasta_bag (per-task numerics, as for scoop_litter: at 0.002 the box pads give the grip but
  the mouth closes, k1); film 20 g / radius 3 mm remain the scissors and pour rig's labelled numerical choices; opened-bag stand-in (no cut).
- **k3 (= k2 + `back_dx=0.06`: the return moves 6 cm away from the pot before righting): identical to k2 through the
  hold; 131 / 300 in the pot (44 %), 25 spilled, 144 in the bag; at the end both hands still hold the bag upright and
  NOTHING touches the pot** (final contacts: the pads and the cradle on the film only). k4 (k3 with tip 3.5 s): both hands
  hold, 91 in the pot (30.3 %), 69 spilled (43 % of the poured), pad peak 125 N during the return: a faster tip spills.
  Command (k3; authoring rig, not released): `.venv/bin/python pour3_rig.py OUT.json film_mass=0.02 rad=0.003 lift=0.12
  every=0.05 tip_T=4.0 ph=0.16 fl=0.04 box=1 dt=0.001 psolref=0.002 back_dx=0.06` (script md5 8edbccbc; k3 ran on eff1a0ee = the same without the sx / sy keys),
  ~6 min in the env pool.
- Perturbed starts (k3 + bag start `sx sy` = (+2, -2) / (-2, +2) cm; the hands aim at the shifted bag; perturbation.yaml
  allows more): **both hands hold the bag in both** (pads 24-45 N, cradle 1-8 N, 0 embedded), but the amount that lands
  in the pot is open-loop luck: p1 284 in (95 %, 9 spilled; above X5's band), p2 25 in (8 %, 100 spilled: the stream
  misses the pot). So the HOLD is robust at dt 0.001 (5 / 5 runs: k2-k4, p1, p2) and the POUR TARGET is not; a plan needs
  closed-loop aim (tip until the stream starts, then hold the mouth over the pot centre), as people do.
- m1 (mouth held by its upper lip, both pads on the -x wall's rim 7 cm apart, dt 0.002): the lip pinches lose the film at
  ~5 s and the bag drops at 8 s (dead end at 0.002; not tried at 0.001).
- Reading: the cradle solves the LOAD (film strain 0.02-0.08 cradled vs 0.1-0.4 in pinches alone); box pads at dt 0.001
  solve the mouth GRIP and keep the mouth open enough to pour. Left: closed-loop aim of the stream (perturbed p1 / p2 above),
  spill (aim the mouth lower / closer to the pot centre), then chaining after the cut. The cut (E3 / X2) is not rigged,
  so pasta_bag cannot reach L1 from the pour alone.

## Cut rig (2026-11-22): the bag is BUILT (b9_pasta_bag) and its top is CUT by the shared fracture law; task.yaml v2

**Builder** hoigenbench/sim/objects/b9_pasta_bag.py (new; a cuttable pasta bag): the cradle pour rig's tube
(open_box film 0.14 x 0.06 x 0.22 m, 9 x 11, 20 g, r 3 mm) as a raw flex with one body per vertex + a rigid sealed top
(5.8 cm, 3 g) on a free joint; the 22 top-ring vertex bodies are child cells of the top (3 slides + ball each), bonded by
4 ligaments each with one fiber per ligament on the top (FractureHook, unmodified, rule 3f). Strength: cast PP film
48 MPa (Transcendia CPPHS-F, ASTM D882), film 50 um, scissor edge 0.2 mm -> 0.48 N per ligament. Opt-in pasta (300
spheres inside). The post-cut bag is kinematically the pour stand-in tube (the freed ring vertices have zero stiffness).

**Rig** cutpour_rig.py (authoring rig, not released; pour3_rig.py + the built bag + f8_scissors with the task's
params; json + log + phase PNGs). Stand-ins: the holding hand = box pads on the top's seal fin (5 N; "pick the bag
up by its top"); the mouth pads (the cradle pour rig's box pads) on the two short walls 1.8 cm BELOW the cut line; the cradle pour rig's cradle under
the bottom; the cutting hand = the scissors base on force-capped slide servos (20 N, orientation held) + a capped pivot
servo (0.3 N m = ~6 N at the loops). Strokes are placed closed-loop on the still-uncut film (the base blade 2.5 mm
outside the farthest uncut fiber, the first uncut point 5.5 cm along the blades; a person looks where the cut is),
open 58 deg -> close -> reopen.
- **The law cuts, nothing else does:** fibers fail at p = 48 MPa (the logged p at each failure, s1d), 4-6 ligaments per
  stroke, from the near short wall across both walls; the top hangs on the uncut ring vertices until the last one goes.
- **c3** (CG, 60 pasta, top held): 0 solver warnings, 16 / 22 ring vertices free (65 / 88 ligaments) after 8 strokes,
  steady 6 ligaments per stroke. **chain1 / chain2** (CG, 300 pasta, the full chain): 86 / 88 ligaments, 21 / 22 ring
  vertices free after 10 strokes, then CG DIVERGES (t 23.585 s, a ring cell's ball dof; deterministic: chain2 = chain1).
  s1 / s2 (CG, kappa 2.5e9): diverged at the 2nd separation; s3 / n1 (Newton): never a warning. -> the cut needs
  `physics.solver: Newton` (as open_envelope) or a fix of the CG path (open).
- Without the top held (s3, n1, c1, c2): the top and the uncut front wall are shoved out of the jaws and the strokes
  stall or miss (n1: 6 / 22, jaws jam at 12 deg); holding the top is what makes the cut progress (as a person does).
- Pour: the cradle pour rig's k3 (the same tube, the same mouth pads / cradle / dt) stays the pour evidence; on the built bag the chained
  pour is in chain3 (Newton, below).

**Task v2** (tasks/pasta_bag/task.yaml): bag = b9_pasta_bag lying on its wide face at
[-0.42, 0.20], top toward +x (yaw 90 + lying), blades = the scissors'; pasta from the builder; pending_objects removed;
scissors a4_hinged -> f8_scissors (same params); `episode.sim_dt: 0.001` (cradle pour rig k1 vs k2). Bag frame = the lower wall's
middle vertex (bag_114; the bottom fan centre drifted 4.8 mm at rest). Reach rows added for the rig's poses
(hold_mouth_cut, cut_mid, cradle_body, pour_mouth, pour_cradle). Rubric change (proposed; source/rubric.md s.7c):
column parted = its two ring interfaces separated (extra/bag_cut_if<k>, constants.bag.column_interfaces) instead of a
3x edge stretch (a cut in several strokes never parts by 7 cm until the top comes off); in-bag box from the film's
vertices. fakes.py: only a fallback to the v1 planned bag spec so taskcheck runs (rewired later).
- taskcheck2 (frame = bottom fan centre): builders, audit OK (fracture:allowed 1, flex 1, hook 2), real null 0,
  do-nothing 0; FAIL objects rest (bag 4.8 mm) and the 16 starts (all audit OK, only the same bag drift 4.2-5.0 mm);
  success fake 91.9 / 3 exploits / 1 rubric test (fakes still graft the planned bag); reach crashed on my palm rows
  without `f` (fixed). taskcheck3 (frame bag_114, palm rows fixed): below.
- **n60 (Newton, 60 pasta, the full chain; 0 solver warnings, 20.6 ms/step): THE TOP COMES OFF BY THE LAW: all 88
  ligaments / 22 ring vertices separated at t 23.3 s after 10 closed-loop strokes** (6-8 ligaments per stroke; phase PNGs
  runs/n60_1_stroke0/3, n60_2_cut_done: open rectangular mouth held by the side pads); the holding hand carries the cut-off
  top aside and puts it on the table. **The chained pour then FAILS: 0 / 60 in the pot** (tipped 100 frames; n60_3_pour_hold:
  the mouth crumpled shut, mouth pad B down to 0.8-3.6 N at times): the mouth pads sit 1.8 cm below the cut line (to let
  the blades pass above them), so the limp 1.8 cm lip folds over; the cradle pour rig's working pour held the mouth AT the rim
  (pad_dz 0.005, 2 cm pads). Next: re-grip the mouth at the new rim after the cut (or pads at pad_dz 0.012, bz 0.006)
  and run with the task's 300 pieces. chain3 (Newton, 300 pasta): 150 ms/step, killed (would need ~2 h).
- **c4 (CG = the task's solver, 300 pasta, ring-vertex rotational inertia 1e-4): the WHOLE CUT runs on CG: 88 / 88
  ligaments, 22 / 22 ring vertices free at t 23.35 s after 10 strokes, no solver warning during the cut** (same stroke
  log as n60). Then CG diverges at t 31.37 s (a freed ring cell's dof) while the cut bag is lifted / carried: no pour
  evidence from c4. Builder default lip_inertia -> 1e-4 (taskcheck3 below ran at 1e-6).
- **taskcheck3** (frame bag_114, CG): files, text, thresholds, builders, rubric loads, scene builds, **audit OK
  (fracture:allowed 1)**, **objects rest PASS**, real null 0, do-nothing 0, perturbation, **starts 16 / 16 PASS**, **reach
  12 / 12 A/B** (take_bag A, hold_upright B, take_scissors A, cut_start A, cut_end A, lay_scissors A, pour A,
  hold_mouth_cut B, cut_mid A, cradle_body B, pour_mouth A, pour_cradle B). FAIL only success fake 91.87 / 3 exploits /
  1 rubric test: the fakes still graft the v1 planned bag (until the task v2 rubric change).
- **Status: NOT ready for L1.** Shown: the cut by the law (n60 Newton, c4 CG), the scissors open / close / withdraw on
  capped servos, the top carried away. Not shown: the pour from the CUT bag (n60: mouth folded shut with the pads 1.8 cm
  below the rim; c4: CG diverged after the cut), take / set-down of the scissors on the built scene (sc8 on a4_hinged, scissors and pour rig).

## Cut-and-pour rig (2026-11-22): post-cut CG stability fixed in the builder; the FULL CHAIN cut -> re-grip -> pour runs on the task's solver

**Why CG diverged after the cut (cut rig c4) - two numerical causes, both in the builder, both fixed (b9_pasta_bag.py):**
1. *Stale constraint weights.* MuJoCo scales each soft constraint's regulariser by body / dof / flexedge invweight0,
   computed once at compile with the BONDED ring cells (the law's bond armature K / OMEGA_MAX^2 ~ 13x a vertex's mass on
   each ring slide). When FractureHook frees a ring vertex it drops that armature to ARM_FREE, so the freed rim's
   invweight0 is 14-37x stale (setconst_diff.py: ring body_invweight0 852 -> 12135):
   contacts / flex edges on the cut rim are far stiffer than their solref and CG diverges at the first pad load on the
   rim (rig `precut=1`, pads at the rim: p1 / p3 / pQ1-pQ3 diverge at t 0.07 s for ring-cell inertia 1e-9..1e-4, top
   inertia x400, noslip 0, ls_iterations 300, 60 or 300 pasta; Newton pN1 and PGS pQ2 hold but cost 100-150 ms/step).
   Fix: BagVertsHook (the bag's own logging hook, not a fracture hook) re-runs `mj_setConst` on a SCRATCH MjData
   whenever the number of separated ring vertices changes (and after reset / set_state). Only body_invweight0,
   dof_invweight0, dof_M0, flexedge_invweight0 change; the live state is untouched (setconst_diff.py). It writes no
   force and no state: the constants MuJoCo would compute for the bag compiled in its current bond state.
2. *Light top, heavy freed children.* The freed ring cells still hang on the 3 g top (own rotational inertia ~6e-6
   kg m^2) while their composite inertia (22 x lip_inertia 1e-4 + their masses at up to 0.3 m) was ~400x larger;
   implicitfast integrates the velocity-product coupling explicitly and the top spun up (with fix 1 only: s4, top on
   the table, diverged mid-tip; s5, top kept in the hand, poured 189 / 300 then diverged on the return; ch2, Newton +
   60 pasta, diverged mid-tip). Fix: builder defaults `top_inertia` 1e-3 kg m^2 (the top's 3 g unchanged; numerical,
   labelled) and `lip_inertia` 1e-6 (ratio < 0.4).
- **s6** (precut, top dropped on the table, pads at the rim, CG, 300 pasta, both fixes): 0 warnings over the whole pour,
  254 / 300 in the pot, 45 spilled.

**Rig** cutpour2_rig.py (authoring rig, not released) = cutpour_rig.py + `rg=1`: after the scissors withdraw and
the holding hand puts the cut-off top on the table, each mouth pinch in turn opens 8 mm, slides up to 5 mm under the
MEASURED new rim (closed loop on the ring vertices) and closes again while the other pinch and the cradle hold the bag
(a person slides the fingers up to the cut edge); the pour (cradle pour rig k3: cradle under the body, 125 deg tip) then holds
the mouth AT the rim, as k3 did. Keys `topI`, `lipI` pass the builder numerics; `tkeep` (diagnostic) keeps the top.
- **ch3 = THE FULL CHAIN on the task's solver (CG, 300 pasta, sim_dt 0.001, iterations 300), 0 solver warnings,
  11 ms/step:** 10 closed-loop strokes cut 88 / 88 ligaments by the law (22 / 22 ring vertices free at t 23.3 s;
  6 ligaments / stroke) -> scissors out -> the top carried aside and dropped -> re-grip at the rim (rim 7.9 mm under
  the old cut line; pads 25.6 -> 26.1 cm) -> lift, carry, tip, hold, return: **192 / 300 in the pot (64 %; rubric band
  30-70 % = full), 0 left in the bag, 108 spilled** (the pile avalanches out near the end of the tip and the stream
  lands past the pot's far rim: the mouth ended over the far half, x +2.3 cm from the pot centre, 21 cm up). Pads
  0.85-102 N (min during lift..hold), cradle <= 5 N, film strain <= 0.38 after the cut, 0 embedded.
- **ch4 = ch3 with the mouth over the near half of the pot and lower (pour_x -0.04, pour_z 1.0): the full chain again on
  CG, 0 warnings: cut 22 / 22 at t 23.3 s (10 strokes), re-grip, pour: 300 / 300 in the pot, 0 spilled, 0 left in the
  bag** (the pile leaves in ~1 s near the end of the tip). The amount is the policy's choice (tip angle / hold time;
  ch3 64 %, ch4 100 %); spill depends on where the mouth is held (ch3 108 vs ch4 0). Pad loads spike to 135 N while
  the pile leaves (both pinches + the cradle hold; one pinch dips to ~0 N for a frame), film strain <= 0.31.
- Not rigged on the built scene: the scissors take / set-down (E2 / E5: the scissors and pour rig's sc8 rigged them on a4_hinged with the
  same params; f8_scissors only adds the blades' fiber bits). Hands: the rig holds the bag with the mouth pinches
  1.8 cm under the cut line + the cradle + the top hand DURING the cut (stand-ins); a two-hand body plan needs the
  table to carry the bag body during the cut (task v2 lays it flat) with the left hand on the top.

Command (ch3; authoring rig, not released): `.venv/bin/python cutpour2_rig.py OUT.json film_mass=0.02 rad=0.003
lift=0.12 tip_T=4.0 ph=0.16 fl=0.04 box=1 dt=0.001 psolref=0.002 back_dx=0.06 n=300 pour=1 bz=0.008 every=0.05
pad_dz=0.018 rg=1 rgdz=0.005 topI=1e-3 lipI=1e-6` (~20 min in the env pool; phase PNGs OUT_*.png).
- **taskcheck on the final builder** (`--write-rest --starts`): audit
  OK (fracture:allowed 1, hook:allowed 2), objects rest PASS, rest log rewritten, real null 0, do-nothing 0, starts 16 / 16
  PASS, reach 12 / 12 A/B; FAIL only the fakes-based success (91.90) / exploits (17 / 19) / 1 rubric test: the fakes still
  graft the v1 planned bag (until the task v2 rubric change).
- **Status: ready for an L1 review**: the cut by the law and the pour from the cut bag chained on the task's solver with the
  task's 300 pieces (ch3, ch4), reach 12 / 12, audit / rest / starts clean; open: the task v2 rubric change and a judgment of the
  stand-in hands during the cut (above).

## cut2h8 rig (2026-11-23): the CUT with one holding hand + the scissors hand is shown; the two-hand pour is shown only from a precut start, NOT chained after the real cut: NOT ready for L1

Rig cut2h8_rig.py (authoring rig, not released; generated by mkrig.py from cut2h_rig.py; `one=1`), runs
(json + log + phase PNGs), wrapper run.sh, common args common_args.txt / g_args.txt.
Builder and task.yaml unchanged. Solver CG, 300 pieces, sim_dt 0.001, iterations 300, 0 divergence in every run below.
The log counts the stand-ins per frame (`n_hands`, `L_both`, `R_both`, per-pad normal forces `Bpad` / `Tpad`, `A_N`).

**Stand-ins (never more than two touch anything; hands_max 2, L_both / R_both 0 frames in f1, g1):**
- hand L = ONE pinch `T` on the seal fin during the cut (two 6 x 1.2 cm pads, 5 N per pad, carrier caps 20 N), the bag
  standing on the table (the table carries it; no pad inside the sealed bag: the earlier rigs' mouth pads A / B had one pad
  INSIDE the sealed bag before the cut, which a hand cannot do); after the cut the same hand = ONE pinch `B` (two
  4 x 1.6 cm pads, 12 N per pad, carrier caps 15 N, wrist roll cap 1.5 N m). Pinch `A` is parked for the whole run
  (A_N_max 0.0 in every run).
- hand R = the scissors (slides 20 N, pivot 0.3 N m) until they lie on the table released, then the cradle (12 N).

**Shown on the full chain (f1 = g1 = g2 up to the pick-up; deterministic):**
- Cut: 10 closed-loop strokes, 88 / 88 ligaments, 22 / 22 ring vertices free by the law at t 23.3 s; in the cut phase
  the mouth pads and the cradle read 0 N, T reads 10.0 N (5 N per pad, Tpad max 5.3 N).
- Scissors out of the cut SIDEWAYS (6 cm away from the bag) before lifting (cut2h_rig.py r3 lifted them through the cut and
  knocked the top out of the pinch: T 28 N), carried to the table, closed, laid down and released (servo force ranges
  set to 0): q -0.09 deg, at rest. The cut-off top stays in hand L (top z 0.222 until put down), is carried aside and
  put on the table (Tpad <= 5.3 N).
- When the last ring vertex goes, the bag's body is held by nothing and slumps (rim from 22 cm to ~10 cm in 1.5 s): the
  pasta fills only ~5 cm of the 22 cm limp tube.

**Pour with ONE pinch + the cradle (two stand-ins), from the PRECUT start only** (`precut=1`: the bag starts cut, top in
hand L; the slumped bag is a 17 cm tent with its rim on top): hand L pinches the highest rim point (closed loop on the
vertices), lifts until the sack hangs (bottom on the table), hand R brings the cradle under the measured pile, closed-loop
tip (until `trig` of the pieces left the bag), tip back.
- p1 (tip 125 deg): 73 / 300 in the pot (24 %), 13 spilled, pinch 12-14 N per pad (peak 20 N); the pinch lost the film on
  a 1 s tip-back.
- **q2 (tip 160 deg, pour_x -0.02, pour_z 1.0, tip-back 2 s): 104 / 300 in the pot (34.7 %, inside X5's 30-70 % band),
  23 spilled (18 % of the poured), 173 left in the bag; hands_max 2; pinch 11-13 N per pad through lift, carry and tip,
  14-24 N during the stream and the hold, 25-37 N on the tip-back, peak 46 N per pad over the run (wrist roll cap was
  6 N m; 1.5 N m since, not re-measured from precut); cradle <= 5.5 N before the stream.** Then my
  first set-down routine slid the cradle into the pot (final 56 in the pot): fixed after (set down 10 cm further away),
  not re-run from precut. q1 (mouth 2 cm further, 4 cm higher): 84 in, 108 spilled. p2 (pinch aimed 2 cm below the
  heap's peak): missed the film.

**NOT shown: the pour chained after the real cut.** After the real cut the bag is a flat crumpled heap (9-12 cm, rim
folded under; f1_2b_regrip.png) instead of the precut tent:
- f1 (pinch on the highest rim vertex, 2.9 cm below the heap's peak): touches film, loses it on the lift; 0 poured.
- g1 / g2 (pinch on the heap's peak, bite 12 / 18 mm, lift test + one retry): the pinch holds (24-26 N on both pads) but
  mid-film, several plies: the sack hangs closed (pinch to bottom 18 / 12 cm instead of 23), 3 / 0 in the pot at 170 deg;
  g1's pads then read up to 177 N (both pads > 100 N at once, more than the 12 N pad servos can make on film: cause not
  diagnosed, probably pad on pad or pad on the cradle through the film; not a human load: a failed run, not evidence).
  g2 also has 20 frames with the parked T pinch and B both touching (L_both; the retry passes over the put-down top).
- **Blocker:** a one-hand pick-up of the cut bag that ends with the RIM in the pinch and the mouth open. Options:
  (a) open the slumped mouth with both free hands (each pinches one lip of the rim, pull apart, then hand R
  goes under as the cradle: still two hands at a time); (b) a pick-up that finds an EXPOSED rim vertex (no film above it)
  and checks the hang length (pinch to bottom >= 20 cm) before the cradle comes, else puts the bag down and tries again;
  (c) a fuller bag: 454 g of real short pasta fills ~15 cm of the bag and keeps its walls up, the 12 mm spheres only
  ~5 cm (text adaptation 4): larger pieces would be a documented task change (taskcheck, new pour evidence).
- Not rigged here: the take of the scissors (sc8, scissors and pour rig) and picking the bag up from lying to standing.

**Text:** text.md adaptation 5 rewritten (the fracture law, CPP 48 MPa, 0.48 N per ligament, audit rule 3f; class
material); reading 7 added ("hold it upright": by its top, the bottom may rest on the table; the bag may sag after the
cut).

**A proposed rubric change (not implemented), evidence from the real cut:** on f1's cut the
rubric's own rule scores 0 / 9 valid columns (the proposal: 1 / 9), although every vertex is between the blades
when the law frees it: vertices are cut at q 11-57 deg, strokes() opens its window at the last q >= 20 deg frame (7 of
9 columns part before it), and the ring sits 5.7-7.8 mm from the blade mid-plane (Z_TOL 6 mm). Scripts jaw_eval.py,
jaw_sep.py (20 Hz rig log; a rig, not a body run).

Command (g1; authoring rig, not released): `run.sh g1 $(cat g_args.txt) rgdz=0.012`
(~22 min in the env pool); precut q2: `run.sh q2 $(cat .../common_args.txt) precut=1 pour_x=-0.02 pour_z=1.0` (the
script has changed since q2: set-down 10 cm further, roll cap 1.5 N m, the pile's y aimed at the pot).

## cut2h9 rig (2026-11-23): the slump is avoided by a TAB hold (strip left on by the far end, hand L keeps it), t2: 8 of 9 columns cut, no slump; the pour from that hold is NOT rigged: NOT ready for L1

Rig cut2h9_rig.py (authoring rig, not released; mkrig.py: exact-anchor patches on cut2h8_rig.py; `tab=1`), wrapper
run.sh. Builder, task.yaml, rubric, shared library: untouched.

**Why not a pinch below the cut line (ruled out by geometry and the earlier rigs, not by new runs):**
- The built bag's sealed top is a RIGID 14 x 6 cm cell and the cut line is a 6 cm deep ring: before the cut, a pinch on a
  wall below the line needs a pad INSIDE the sealed bag (cut2h8 rig), and two plies cannot be pinched together from outside
  (a real pillow pack is flat under its seal: there a hand pinches both plies just under the cut; this bag cannot).
- The cut needs the top held (cut rig: without it the strokes stall, 6 / 22), so hand L is on the strip (T) and hand R on
  the scissors until the last ligament goes: a third stand-in on the body would break the two-stand-in rule.
- After the last ligament the rim falls from 22 to 10 cm in ~1.5 s (g1 log: 23.3 -> 25.0 s): one hand cannot put the
  strip away and reach the rim in that time.

**Tab hold (t1, full chain from the cut2h8 rig's g_args, CG, 0 divergence, hands_max 2, L_both / R_both 0 frames):** the cut stops
with the far (+y) end uncut, hand L keeps the strip, so the body hangs from the tab while hand R lays the scissors down
(q 0.32 deg, at rest). Law facts used: a ligament fails only under blade pressure (_f7_fracture.py: p_j > sigma_j), so
the tab carries tension; the rubric's "across" is >= 8 of 9 columns.
- Result: **the body does not slump** (rim 16-25 cm above the table 3.8 s after the scissors are released and after
  raising the strip 3 cm; the cut2h8 rig's full cut: 10 cm heap), T 5.0 N per pad, film strain 0.026.
- **But only 6 of 9 columns parted (16 / 22 ring vertices; X2 needs 8):** t1 kept the blade tips 6 mm short of the
  tab and the last ~3 cm near the tips did not cut (6 more strokes, working ligaments stuck at 8). 11 pieces ended on
  the table (3 already visible in t1_2t_tab.png, before the lift test; which step spilled them was not traced).
  Raising the strip 6 cm more: the bottom is still on the table (the bag hangs skew), T 5 N holds.
- **t2 (`tabm=0 tabup=0`: no tip limit; each closing stroke stops as soon as the working fibres are cut, the jaws back
  out along the blades): 8 of 9 columns parted (18 / 22 ring vertices) in 9 strokes; the tab is the far end only
  (14 ligaments at y +6.8..7.0 cm: the far short wall); scissors laid down and released at 26.6 s (q 0.11 deg, at
  rest); the rim stays 18-25 cm above the table; hands_max 2, L_both / R_both 0 frames; T <= 5.8 N per pad; film
  strain 0.029; 0 divergence.** 5 pieces left the mouth, the first at 29.3 s, i.e. while my test raised the strip
  3 cm (`tablift`) and waited: use `tablift=0`. One run, not repeated.
- NOT shown with the tab: the pour (the strip stays on the bag: the mouth hangs bunched at the far end, x up to
  +10 cm; place() would have to hinge on T, which has no roll joint) and a rim pinch by hand R under the strip.

**g1's 177 N pad readings (cut2h8 rig) diagnosed from its log (no new run):** not a squeeze by the 12 N pad servos. From
43.7 s (tip 30 deg) the film is stretched 11-13 % between the mid-film pinch and the cradle on the rigid tip arc
(the arc assumes a straight 17.7 cm sack, but the pinch holds several plies mid-film), the pad pair is dragged 1.2 cm
off its carrier and across (padq +0.014 -> -0.013), and the readings (60-117 N; film on pad 90-130 N) STAY with the
pads commanded open and the carrier lifted 34 cm above the table (55-56.6 s): a wedged multi-ply fold between the box
pads, held by film strain (my reading of the log; no contact dump). It appears only with the mid-film pick-up; q2
(rim in the pinch) read 11-46 N.

**Proposed scene change (not implemented here):** the bag model, not the body, blocks the human
hold: (i) larger pieces so the walls stand (option c above) or (ii) a top that tapers to a flat seal so two plies can
be pinched under the cut line.

Commands (authoring rig, not released): `run.sh t1 $(cat g_args.txt) tab=1 rg=0 pour=0`
(~21 min, env pool); t2 adds `tabm=0 tabup=0`.

## cut2h10 rig (2026-11-23/24): the pour from the tab hold is NOT shown (hand R's rim pinch misses: the rim hangs under the strip); official start: the lying bag is stood up by its fin, but the cut then fails: NOT ready for L1

Rig cut2h10_rig.py (authoring rig, not released; mkrig.py: exact-anchor patches on cut2h9_rig.py), wrapper run.sh
(python -u). Common args: the cut2h8 rig's g_args.txt + `tab=1 tabm=0 tabup=0 tablift=0
tabT=1.0 rg=1 rgsel=3 rgdz=0.012`. Builder, task.yaml, rubric, text, shared library: untouched. Five runs, each ONE run;
j2-j5 were stopped after the step under test (no json; logs and PNGs kept). No pour in the rubric band, no set-down.

**Route tried = the cut2h9 rig's route 2** (hands in the probe for `tab=1`: R = scissors, then pinch B; L = strip T, then cradle C):
after the scissors are released, hand R pinches the rim from above (closed loop on the rim vertices, `rgsel=3`: the
rim's -x-most cluster, kept 4 cm clear of the strip), hand L lets the strip go and comes back as the cradle, then the cut2h8 rig's
closed-loop pour. Route 1 (pour hinged on the strip) was not run.

- **j1 (rig start, full chain to the end, CG, 0 divergence): the cut repeats t2** (8 of 9 columns, 18 / 22 ring vertices,
  tab = 14 ligaments, scissors released 26.6 s, q 0.11 deg) **and `tablift=0` keeps all 300 pieces in the bag** (300 at
  the strip's release, 32.5 s). **The rim pinch MISSED (B 0.0 N before the release and at the hang)**: without the 3 cm
  raise the rim is not pulled out to -x as in t2; it stays under the 14 x 6 cm strip (rim x -4.0..+2.9 cm, y -3.4..+7.0,
  z 16.6-22.2 cm; strip bottom ~22.7 cm), so the pinch, kept clear of the strip, closed on air 3 cm from the film.
  The tip then ran with the cradle alone (a failed run, not pour evidence): 0 in the pot, 11 spilled, 289 left in
  the bag; the pot was pushed 3.5 cm; cradle readings up to 50.9 N; B's 12.0 N is pad on pad. hands_max 2, L_both /
  R_both 0 frames, T <= 5.8 N per pad, A 0 N, film strain 0.027, 14 ligaments still on at the end.
- **j4 (`tabdx=0.07`: hand L first moves the strip 7 cm toward +x): missed again (B 0.0 N).** The strip went 5 cm
  (top x +0.050), 300 in the bag, T 4.7 / 5.0 N, but the whole rim follows the strip (rim min x +0.3 cm): the mouth
  hangs from the tab, it does not stand on its own. Stopped after the miss.
- **What the two misses say:** from above, the rim is always under the strip. Not tried: (a) `tablift=0.03` + `rgsel=3`
  (t2's geometry had the rim's near end at x -8..-11 cm, clear of the strip, but 5 pieces left the bag there: cause
  untraced); (b) a pinch coming in along +y under the strip (gap strip-to-rim 0.5-6 cm); (c) a lid hinge on T (hand L
  swings the strip up and back about the tab before hand R comes); (d) route 1.

**Official start (`off=1`: bag lying as task.yaml places it, b9 `lying`, top toward +x; scissors closed at [0.33, 0.10],
tips toward +x; the take itself is cited: sc8, scissors and pour rig).** T gets a wrist roll about world y and starts on the lying fin
(pads above / below); the scissors carrier gets a yaw hinge and starts at the task's pose.
- j2 (pads at their 5 N cap, roll driven): the fin was lost at once (snapshot only; the log was block-buffered and lost;
  my reading: two capped servos carry nothing along the squeeze axis). j3 (finger-stiffness pad targets, 4 N squeeze,
  roll driven 90 -> 0): lost again (top still lying at z 3.7 cm).
- **j5 (stiffness targets + PASSIVE wrist roll through a 3 s straight lift, then the servo levels it): the bag is stood
  up** at 6.45 s: 300 in the bag, 88 / 88 ligaments, T 4.8 / 4.9 N at rest (peak pad reading 17.9 N in the lift), film
  strain 0.028. But the strip ends tilted 12 deg (top z axis 0.208 / 0 / 0.978), 2.9 cm off in x and 0.5 cm low, the
  bottom 7 cm short of its place. The scissors arrive at the cut pose (errors <= 0.3 mm, yaw 0).
- **The cut then FAILS in j5: 1 / 22 ring vertices, 0 of 9 columns, 80 of 88 ligaments left** (the blade height is a
  constant of the level strip; the strokes ran, scissors laid down 46.75 s). The rim pinch missed as in j1 / j4.

**Verdict: NOT ready for L1.** Open: (1) a rim pinch that reaches under / past the strip, then the pour and the
set-down; (2) after the stand-up, level the strip (re-seat the pinch or hold the roll) or make the stroke height closed
loop on the fibres' z, then the cut from the official start. The proposed scene change (fuller bag or a flat-seal top) would
remove (1): unchanged, still pending.

## cut2h11 rig (2026-11-24): task v3 fuller bag implemented; from the official start ONE chained run stands the bag up, cuts the top fully off (closed-loop stroke height) and lays the scissors down; the pour is NOT in the band: NOT ready for L1

Scene change (option (i) of the proposed scene change): task.yaml v3 = 227 spheres r 9 mm x 2.0 g (454 g),
`lattice: hex` (builder opt-in in b9_pasta_bag.py: staggered rows 7 / 6 / 7, 12 layers, top of the lattice 20.5 cm < the
22 cm tube; the square grid would stand ~36 cm); text.md adaptation 4. Rubric untouched. Tab hold dropped (ruled out).
Rig cut2h11_rig.py (authoring rig, not released; mkrig.py: exact-anchor patches on cut2h10_rig.py), run.sh, args
n_args.txt (the cut2h8 rig's g_args + `n=227 pr=0.009 pm=0.002 lat=hex rgsel=1`), runs/. New rig options: `zcl=1` (default): each
stroke's HEIGHT is the mean z of the uncut fibres within 4 cm of the first uncut one (x / y already were closed loop);
`uph` (free-hang lift before setting the bag on its place, default 0.08: use `uph=0`). Three runs, each ONE run.

- **n1 (rig start, standing bag, full chain, CG):** full cut 22 / 22 interfaces, 88 / 88 ligaments, 10 strokes, cut done
  23.3 s (fracture law only, no tab); scissors released 28.15 s (q -0.09 deg); hand L puts the top on the table. **The
  bag stands on its pasta after the cut** (rim pick point 16.1 cm, film top 18.2 cm above the table; v2: a 10 cm heap),
  227 in the bag. The rim pinch holds (B 27 N), but the cut2h8 rig's pour settings (`hang=0.245`: rim raised to 24.5 cm) lift the
  whole bag 7 cm off the table by ONE rim pinch and the tip does not turn it (n1_3_pour_hold.png: bag hanging mouth-up
  beside the cradle): 0 in the pot, 227 back in the bag. Pad readings up to 108 N (B 82.9 N): not human pinch loads.
- **n2 (official start, `uph=0.08`):** the fin slipped out of the 5 N pinch when the pinch had to carry the whole bag;
  the bag stayed standing by itself (227 in, top 20.9 cm, leaning 21 deg). Stopped. Do not lift the bag clear by the fin.
- **n3 (official start, `uph=0`, full chain, CG): stand-up as j5** (6.45 s, 227 in the bag, 88 / 88 ligaments, T 4.98 /
  5.01 N, strip tilted 12 deg, 2.2 cm off in x), **then the FULL cut with the closed-loop height: 22 / 22 interfaces,
  88 / 88 ligaments, 10 strokes, done 31.6 s** (stroke heights -3.6 .. -6.8 mm from the level-strip constant; j5 without
  it: 1 / 22). Scissors released 36.45 s (q -0.09 deg), top put on the table, rim pick at 18.1 cm (B 24.6 N), tip to
  170 deg: 103 pieces out of the film box at the trigger, 150 after the tip back, but **at most 20 in the pot (8.8 %;
  E6 needs >= 30 %) and 212 back in the bag at the end**. hands_max 2, R_both 0, **L_both 36 frames (unexplained: hand
  L's T and B both loaded; check which frames)**, pad readings up to 65.6 N (B 49.1, T 18.9 N in the lift).

**Verdict: NOT ready for L1.** Shown in one chained official-start run: stand-up, full cut by the fracture law,
scissors down, top aside, the bag standing on its fill. Open: (1) the pour in the band and the set-down for the
standing, stiff bag (the cut2h8 rig's hang / Leff / cradle settings were tuned to the slumped 300-piece sack: take the bag by its
side wall near the rim without lifting it clear, cradle under the bottom, hinge at the rim; `hang` ~ the measured rim
height + 1 cm, `Leff` from the log); (2) pad loads <= ~6 N per pad in the pick-up and the tip (27-83 N now); (3) the
L_both frames; (4) taskcheck / fakes / tests on v3.

## Standing-pour rig (2026-11-24): pour re-planned for the standing bag (`sp=1`): L_both explained and removed, standing rest fill 13.0 cm; the pour is still NOT shown (0 in the pot: the rim pinch holds the mouth shut): NOT ready for L1

Rig: mkrig.py exact-anchor patches on cut2h11_rig.py (authoring rig, not released), run.sh, args
p_args.txt. Four runs p1-p4, all from the PRECUT rig start (`precut=1`: the documented post-cut start; the top is
free at t 0, scissors laid down, top put aside, bag standing by 5.75 s). No official-start run here: n3 (cut2h11 rig) stays the
chained evidence up to the standing cut bag. Rubric / fakes / tests untouched.

New rig options (`sp=1`): the parked top stand-in T goes to hand L's side (`tpx`); the rim pinch stays at the measured
rim height + `hup` 1 cm (the bag is not lifted clear by the pinch); the tip lowers the mouth to the pot (`pour_dz` -6 cm:
rim centre 26 -> 20 cm above the table, pot rim 11.6 cm) and is over the pot by half the tip (`xu` 0.5); the set-down
height comes from the measured `Leff`; `rgsel=4` = pinch the -x wide wall's own rim middle (by layout index).

- **L_both explained and removed.** n3's 36 L_both frames (47.6-49.2 s) were the cradle stand-in C leaving its park
  and brushing the parked T stand-in (parks 15 cm apart; T read 2.4-18.9 N while B held the rim): stand-in against
  stand-in, not hand L on two things. With T parked at x -0.50: L_both 0, R_both 0, hands_max 2 in p1-p4.
- **Standing rest fill (v3, precut start, after the top is put aside, 6.5-7.5 s): top of the pasta 13.0 cm** above the
  table (highest piece centre 12.1 cm + r 0.9 cm; mean piece height 6.3 cm; film top 17.9 cm). Inside the 12-14 cm estimated for task v3.
- **The pour: 0 in the pot in all four runs.** The 5 cm of film above the fill folds INWARD after the cut. `rgsel=1`
  (p1 tip 135 deg, p2 120 deg) pinches an inward fold at the mouth's centre (target 0.2 cm from the bag's axis);
  `rgsel=4` (p3 135, p4 120) finds the -x wall's own rim also folded in (0.8 cm past the axis, 14.8-16.4 cm high). In
  both cases the pinch holds the mouth shut: the bag goes over (tipped 131-147 frames in p3 / p4, bottom up to 18 cm
  above the rim in p1) and nothing leaves it (out at the trigger 0). n3's 20 in the pot / 152 spilled (the cut2h11 rig's notes read
  `settled_in_bag` 212 as "back in the bag": it is a start value; n3 ended with 55 in the bag) was the same shut mouth
  leaking sideways at 170 deg from 14-20 cm above the pot.
- **Cradle approach:** with the bag hanging on the pinch (`lift0` 4 cm) the cradle coming in from +x pushes the bag's
  bottom 10 cm toward -x before it is under it (p1 16.8-17.6 s). The set-down then spills 10-22 pieces (p3 / p4); the
  pot is not knocked (pot xy unchanged in p3 / p4, 6 mm in p1).
- **Pad loads: lower, not yet human throughout.** `pinch=8`: B pads 7.4-11.6 N in the hold, cradle 3.6-4.7 N (the
  bag's 4.5 N). Peaks remain: 42-71 N on one B pad in p1 (the cradle pushing the pinched bag sideways; the bag flopping
  over the pinch at 135 deg), 30.7-31.8 N in p3 / p4 in the tip. They are the carrier servos (15 N per axis) and the
  cradle (12 N per axis) pulling the film against each other, read on the pad as film tension, not squeeze.

**Verdict: NOT ready for L1.** Open, in order: (1) a hold that leaves the mouth OPEN: either open it first (the inside
pad goes down inside the -x wall at the wall's nominal x and pushes the fold out, then pinch one wall), or hold the
filled BODY (a pad pair across the 6 cm depth at 8-11 cm height, where the fill is a firm column) and leave the rim
free; (2) bring the cradle in with the bag still on the table (no `lift0`), or a palm at the bottom corner without the
finger plate; (3) keep the carrier caps near the bag's weight so the two hands cannot pull 30 N through the film;
(4) then trig / tip_deg for the 30-70 % band, the set-down, and ONE chained official-start run.

## c1 re-run (2026-11-26): the chained OFFICIAL-START run c1 re-run bit-identically; every success item rigged in ONE run: L1 claim

Run c1 was made on 2026-11-24. Rig cut2h13_rig.py (authoring rig, not released;
the `bh=1` body hold on top of the earlier rigs, see its docstring), unchanged; task.yaml v3
(unchanged since 11-24 00:41, before c1). Args = c1's params minus the defaults and the derived values (cox / coy / hang /
Leff / op): (`off=1` = the official lying start, `precut=0`, `h2=1 htop=1 one=1`,
`bh=1 gy=-0.04`, `pour_x=-0.045 pour_y=-0.025 pour_dz=-0.04 tip_deg=115 tip_T=6 trig=0.3 tbT=1.5`, `bsdx=0.07`).
Re-run r1 (with a per-phase table). **r1 equals c1
in all 1287 logged frames** (counts and pad loads), 13.9 ms/step, MuJoCo 4.0.1, CG, dt 1 ms.

| phase (s) | what happens | numbers (r1 = c1) |
|---|---|---|
| 0-6.45 stand-up | hand L (T pinch on the seal fin) stands the lying bag up on its bottom | 227 in the bag, 88 / 88 ligaments intact, T 5.0 N per pad (peak 17.6 N in the lift) |
| 6.45-31.6 cut | hand L holds the top (T), hand R works the f8_scissors (base on capped slides, 0.3 N m pivot servo), 10 closed-loop strokes | **22 / 22 interfaces, 88 / 88 ligaments failed by the fracture law** (no pre-cut, no timer); T <= 5.4 N |
| 31.6-36.45 scissors down | hand R lays the scissors on the table closed and lets go (servos zeroed) | **q -0.09 deg**, qvel 0 after the release |
| 36.45-49.55 re-grip | hand L = B pads across the bag's 6 cm depth at 10 cm height (rim free); hand R = the cradle under the bottom | B 6-19 N per pad, cradle <= 7.6 N |
| 49.55-57.05 pour | tip to 115 deg over the pot, closed-loop tip-back when 30 % has left | **141 / 227 in the pot = 62 %** (E6 >= 30 %; X4's band 30-70 %), **0 spilled**, 86 in the bag; B <= 22.9 N per pad, cradle <= 6.0 N |
| 57-62 set-down | the bag set back on the table, hands off | final 141 / 86 / 0; hands_max 2, R_both 0 |

Success items: X2 (cut across the top: all 9 columns, E3 + E4), X3 (scissors set down closed, E5: q -0.09 deg, still, no
stand-in on them for 25 s), X4 (pasta in the pot, E6: 62 %, a hand on the bag, tipped) are all shown in this ONE
chained official-start run, with at most two hands at any time. The path to L1: cut with
one holding hand + the scissors hand, all 22 freed by the law on CG: yes; pour with <= 2 hands, X4 in 30-70 % with
little spill: yes (0 spilled); text.md adaptation 5 already rewritten (fracture law).

Caveats (measured): (1) **pad loads**: B up to 22.9 N per pad in the pour, T 17.6 N peak in the stand-up lift;
the pinch servo cap is 8 N per pad, the rest is the carrier servos pulling the film (the standing-pour rig's reading). 22.9 N is ~30 % of
the female 20-24 palmar-pinch mean (77 N, Mathiowetz 1985): inside a
healthy hand's capacity, above a relaxed hold. (2) **L_both 7 frames (47.7-48.0 s)**: the PARKED T pad (hand L's
cut-time pinch) is touched (1.4-8.3 N, one pad) while B holds the bag and the cradle comes in: two rig bodies stand in
for one hand; which body touches T was not resolved (the top piece lies still on the table). (3) Stand-ins, not the
body: the scissors hand is a stiff base on capped slides, the cradle a palm box. (4) Reach (inferred, not re-run):
taskcheck reach 17 / 17 A / B; the rig's standing cut line (~x -0.19, y 0.20, z ~0.955) and pour poses are within
~5 cm of the declared hold_mouth_tbl / cut_tbl_* / pour_mouth / pour_cradle contacts; no body IK was run on the rig's
own trajectories. (5) One start only (the official); no perturbed starts.
`hgb taskcheck pasta_bag --no-sim --qa` 2026-11-26: READY (exploits 18 / 18, tests 27). No scene change, no rubric change.
