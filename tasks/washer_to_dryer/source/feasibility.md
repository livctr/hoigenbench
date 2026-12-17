# washer_to_dryer: feasibility (status pending_physics)

## 1. Missing capabilities

1. **Cloth.** Wet garments are the point of the task (a rigid stand-in would not be "clothes"). MuJoCo 4.0.1 flex is
   chosen but not flipped; cloth grasping is a new skill family. The rubric reads the planned per-garment
   signals: the centroid frame `garment_<k>` and extra/garment_<k>_in_<unit>.
2. **Reach into a drum.** Porthole centre 0.93 m high (pedestal 0.38 + 0.55), drum 0.50 m square x 0.55 m deep. From
   heels at (0, -0.62) the drum's front half is class A-B for the near hand, its back class C (reach
   sphere; a forward lean of ~10-15 cm is needed: the stance's forward lean limit was measured at ~45 mm of COM
   travel with an anticipatory lean). SUPERSEDED by the layout below (1b).

## 1b. Layout after the reach review (2026-11-15; MuJoCo 4.0.1)

The candidate layout applied: heels (0, -0.30), laundry `gap` 0.02 -> 0.22 (each machine 0.10 m further out; hinges at x
-+0.673, closed handles (-+0.283, -0.08, 0.85), porthole centres (-+0.453, 0, 0.93)).
- **Standing IK (the standing ReachChecker;** targets
  reach_targets.json): the near hand reaches its machine's closed handle (lever) A and its porthole mouth (wrist 12 cm in
  front of the port) A, both hands; the far hand D for both (cross-body: not required, the text says the near hand).
  The handle at 45 deg open is D (6.6 mm short with the trunk, beside the hip): the door is pulled to ~30 deg by its
  handle, then pushed open from its edge (not required).
- **Door sweep** (door sweep: the settled rest pose, each hinge set 0 -> 120 deg, mj_geomDistance to
  every body geom): excluding the opening hand's own arm (it holds the handle and moves with the door) the minimum
  clearance is 58 mm at 25 deg (the hips), 118 mm closed, >= 156 mm past 45 deg.
  Including the hanging hand on that side the door meets the index
  finger at 15 deg (-17 mm): the hand on the door's side must be the one opening it or
  be moved out of the way. With the starts' +-3 cm the clearance stays >= 28 mm.
- The drum's back stays C / D at any stance (trunk flexion to 0.9 m, 0.5 m deep): unchanged (pending_physics).

## 2. Mechanism rigs

Doors: the latch (catch law, 25 N at the handle) and hinge friction as the other fixtures of this family; not separately rigged yet.
Scene (hgb taskcheck): builds, the doors rest closed (2 objects still over 3 s), audit clean.

## 3. Items no body has passed yet

All; the task cannot be attempted until the cloth physics and a cloth grasp exist.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3, in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Screen: no rig was run.
- Garments pass through each other (F3).
- A corner pinch cannot gather a garment through a porthole (the gather gap).
- Bunched starts need an offline settle.
- **Result: FAIL (blocked), stays pending_physics.**

## Rig 1 (2026-11-22; body v4; NOT ready for L1)

Rig-only hands (rig-kit Pinch carriers with BOX pads, skin contact, force-capped servos), NO glue. No shared-library,
task.yaml, rubric or text edits. Scripts: wd_reach.py (v4 ReachChecker screens), wd_door.py (load_washer's lw_door.py rig +
unit=washer|dryer, the dryer mirrored in x, + garments=<state prefix>), wd_heap.py (offline drum heaps), wd_pick.py
(L pick through the porthole -> handover -> R into the dryer).
- **Doors: 80 deg is infeasible for the static stance -> task v2 (doors >= 55 deg; mirror of load_washer's door change,
  READY).** Dryer (R, reachR / reachL2 R2): handle wrist A to 35 deg (45: 23.8 mm short); free-edge closing grip A at
  45-57 deg (trunk 0.1-0.7 mm), 58: 9.8 mm, 65: 26.5 mm short; inner-face push A to 65. Door rig dd2 (load_washer's d2 params,
  q2 55): hook through the 25 N latch to 35.51 deg (29.3 N), palm to 56.09 deg (41.1 N), stays released; fingertips shut
  it (19.6 N): latched, nothing touching 1.5 s = load_washer's d2 numbers (mirror). Washer door = load_washer's d2.
- **Garments (not yet in task.yaml): four wet items as cl8_heap_cloth** (wd_heap.py; wet = dry areal density x 1.5,
  residual moisture ~50 %, EU 2019/2014 spin class B 45-54 %, estimate): towel 0.40 x 0.66 (681 v, 180 g), two shirts
  0.50 x 0.70 (827 v, 168 g each), hand towel 0.30 x 0.45 (305 v, 92 g). Offline heap: pins lower the sheets from above
  with the washer top + drum roof collisions OFF (lowering only; restored before release, 0 vertices above the roof),
  drag to the heap points, release, settle 4.5 s. **hp2** (heaps/hp2_*.npz): all 4 100 % in the drum, vmax <= 0.022 m/s,
  heaps in the drum's FRONT-RIGHT (x -0.61..-0.32, y 0.04..0.23, tops z 0.74-0.77; floor 0.68). This placement is an
  adaptation (layout): the drum's back stays out of reach (1b).
- **Drum reach (L, reachL / reachL2 / reachP):** the pinch convention (wrist 8 cm back) reaches only z >= 0.86 at y <= 0.10;
  with extended fingers (pads 16-18 cm from the wrist toward the shoulder; the feed convention used for
  load_washer) the front-right drum x -0.30..-0.38, y 0.04..0.12, z 0.74..0.80 is A (w16), and the rig's grips are A at
  w18: towel / hand towel (-0.36..-0.34, 0.15, 0.73) trunk 1.2-2.2 mm, (-0.40, 0.10, 0.72) 2.3, (-0.36, 0.08, 0.70) 2.8.
  NOT reachable: the shirts' fine-zone tops (-0.41..-0.43, 0.16-0.18, 0.72-0.73): 15-26 mm short at w18.
- **Pick through the porthole (wd_pick.py stage 1; L carrier enters at y -0.25, z 0.95 over the grip point, lowers to the
  landing-top mean - dip 0.025 (lw_rig4's gz rule), pads open 6 cm along x, 10 N pinch, lifts to 0.98, out to y -0.18,
  to H (-0.04, -0.10, 1.12)):** p3 hand towel (grip (-0.344, 0.152, 0.732), w18 A): closed on cloth (gap 6 mm), lifted the
  whole garment (zmin 0.682 -> 0.777), out of the washer by y -0.18, held at H (zmin 0.82); L peak 37 N. It also brought
  the towel (overlapping heaps; cloth-cloth contact is off): both out of the washer. p5 shirt at a COARSE corner point
  (-0.422, 0.108, 0.721; w18 A 4.1 mm): gap 10 mm, lifted, 99.5 % out at H (4 vertices over the lip), L peak 52 N.
  Path points A: lift (-0.34..-0.42, 0.11-0.15, 0.98) w8, out (-0.29..-0.37, -0.18, 1.02) at, H w16 (w8 38 mm short).
- **Handover + into the dryer (stage 2):** R closes 10 cm below L on the hanging bunch (from the front, 27-39 N), L opens
  and leaves, R carries to (0.423, -0.15, 1.06) and enters to y 0.28: towel + hand towel 100 % inside the dryer box (p4,
  p6, p8). R path points A (take w16 4.8 mm, entry / release w8 / w16). **Release FAILS:** the open box pads keep ~4 N
  (the tangle's weight: it hangs on a pad) and the withdrawal drags both back out (p4 / p6 / p8: 0.0 in the dryer;
  open 6 / 10 cm, 0.4 s open-hold, slide-up 10 cm). Shirt p7: entry at z 1.08 stripped the shirt off R on the panel
  above the porthole (the 10 cm above R's pads catch).
  p10, a toss (the text's "tossing it the last bit": open at 55 % of a fast entry to y 0.40): 36-40 % stay in, the rest is
  still hung on the pads. p11, an R single-layer hem take (the lowest vertex + 4 cm, squeezing along the local PCA normal):
  in the dryer box 1.0, but the "open" pads keep 42-52 N, so the hand towel is dragged out (the towel stays 85 % in).
  Likely cause: the pads tunnel through the bundle. min_gap 1.5 mm is below the thickness of the compressed 2 x 4 mm terry
  (cloth rig rule 3), and cloth-cloth contact is off, so the pair forms loops. Test: min_gap 4-5 mm (p12 / p13, below).
- **Dryer door over garments (door_in.sh):** hpD = the 4 garments settled offline in the dryer (wd_heap unit=dryer;
  y 0.21-0.44, all 100 % in). ddG = wd_door from 56 deg (load_washer's d2 params): fingertips shut it (19.6 N); **latched (q 0.0),
  nothing touching for 1.5 s, all 4 garments 1.0 inside, seal 0 / 0 / 0 / 0.** So the X2 interaction with a full drum works.
  The garments' state comes from an offline settle, not from the transfer chain; the chain's release is still open.
- **Release, larger stop (p12-p15).** With the L stop at 4-5 mm the L pick FAILS (the hand towel stays in the washer, p12 /
  p13), so L keeps 1.5 mm and R gets its own stop (min_gapR). Results: p14 (R stop 5 mm, bundle take) still hangs at
  4.5-5.9 N and is dragged out (0.0 in). p15 (R stop 4 mm + hem take) is lower, 1.8 N open, but the hand towel is still
  dragged out: 0.02 in; the towel stays 0.62 in. **The release is the open blocker.** Next: one garment per grab (heaps
  that do not overlap, or the top garment only), bigger pads (load_washer rig's rL 0.014 boxes), a thumb-first release, and a
  check for a pad inside a cloth loop (cloth-cloth contact is off).
- **Not done:** the garments are not in task.yaml (the task is still v1 with planned garments). Building them needs:
  cl8_heap_cloth items with hp2's heaps in data/, standard air and iterations 300, and rubric wiring (the rubric reads
  `garment_k` centroid frames + extra/garment_k_in_<unit>; built cloth logs extra/garment_k_verts), then
  perturb.py and taskcheck --write-rest --starts. Also not done: the full per-garment chain (washer empty, all 4 in the
  dryer, then the door) and the shirts' insertion (p7: an entry at z 1.08 stripped the shirt off R on the panel above the
  porthole; p9: entry at 1.00 with dzR 0.06 wedged at 1013 N).

## Rig 2 (2026-11-22; body v4; NOT ready for L1)

wd_pick2.py = rig 1's
wd_pick.py + release options (thumb-first = one-pad-first opening, `thumb=1 thumb_sel thumb_T thumb_hold thumb_up`;
R pad size `pad_rR`, taller R plates `pad_hzR`; post-open moves `wdn` (down) / `wax` (along the squeeze axis) / `wyaw`;
withdraw `wout_dy wout_dz`; `diag_open` = where each open pad still touches cloth, in the pad's frame, + force). Same
rig-only hands (rig-kit Pinch carriers, box pads, skin contact, force-capped servos), NO glue. Common to all runs: hp2 heaps,
L picks the hand towel (garment_3; the towel garment_0 comes along: overlapping heaps, cloth-cloth contact off), handover,
R carries into the dryer and lowers so the bunch rests on the drum floor (z_rel 0.80; rig 1 released at 0.92) before opening.
- **Release in the dryer: still FAILS in every variant (q1-q7, table below).** Diagnosis (diag_open): after the pads open,
  the cloth touches the pads only lightly (0.04-0.5 N) but on the plates' TOP edges and OUTER faces: the cloth that was
  above R's grip (after a hem take the whole towel falls over R when L lets go; after a bundle take the 3-10 cm between
  L and R) folds over the 16 mm plates, so the plate hooks it and the withdrawal drags it out over the porthole lip
  (zmin 0.50-0.64 m = hanging outside the dryer). Bundle takes (q5-q7) leave the bunch BETWEEN the open pads (bR 1-6
  vertices, 3-19 N on one face): in q7 pad b keeps 19 N with 39 contacts whose mean lies on the plate's MID-plane, i.e.
  cloth on BOTH faces of one plate: the plate is threaded through the bunch. Likely cause: R grips coarse cells (hem or
  bunch; 3.1-3.8 cm cells, flex contact by vertex spheres) with a 16 mm plate that fits through a cell (the cloth rig rule: grip
  zone cells ~ the pad size), and the towel's coarse parts tangle with the hand towel (cloth-cloth contact off).

| run | change (all: z_rel 0.80, rel_hold 0.4, min_gapR 4 mm) | open-hold pad contact (diag_open) | end in dryer (g3 / g0) |
|---|---|---|---|
| q1 | hem take (rig 1 p15) + release low (y 0.20) | tops of both plates, 0.26 / 0.12 N | 0.00 / 0.60, g3 hangs out (zmin 0.52) |
| q2 | q1 + thumb-first (b opens first, +3 cm up) | top of f (9 contacts) 0.52 N | 0.04 / 0.60, still hooked |
| q3 | q1 + hem_up 0.012 (edge at the plate top) | tops, 0.36 / 0.04 N (9.3 N peak) | 0.00 / 0.61 |
| q4 | q1 + post-open down 6 cm, withdraw dz 0.10 | tops; 2-3 vertices between in the move | 0.00 / 0.58, dragged 11 N |
| q5 | bundle take dzR 0.03 (just below L) | f bottom on the pile 3.0 N, b top 0.4 N | 0.02 / 0.01 (both dragged, 21 N) |
| q6 | q5 + tall R plates (hz 25 mm), dzR 0.045 | b face, 63 contacts, 7.5 N; 5 vertices between | 0.00 / 0.03 |
| q7 | q5 + open gap 14 cm, release (0.40, 0.16) | b, 39 contacts on both faces, 19 N | 0.00 / 0.00 |
| **q8** | **q7 + R plates 50 x 50 mm (pad_rR 0.025), dzR 0.045** | **f bottom 0.07 N, b 1.65 N; 0 vertices between** | **0.993 / 0.960, nothing touching, withdraw 7 N** |

- **Release SOLVED in the rig (q8), first time:** R = a whole-hand bunch grasp stand-in, two 50 x 50 x 8 mm skin plates
  (a person closes four fingers ~8 cm wide against the thumb on a wet bunch; estimate), takes the bunch 4.5 cm below L's
  pinch (so almost no cloth is above R when L lets go), carries into the dryer, lowers the bunch onto the drum floor (plate
  centres at (0.40, 0.16, 0.80); v4 reach by mirror of rig 1's reachL rows (-0.38 / -0.43, 0.16, 0.79): w16 class A,
  trunk 0.4 / 1.2 mm), opens to a 14 cm gap, holds 0.4 s, withdraws (0, -0.40, +0.08). At the open hold no vertex is
  between the plates and the plates keep 0.07 / 1.65 N; withdrawal peak 7 N; after 1.5 s settle the hand towel is
  99.3 % and the towel 96.0 % inside the dryer box (rubric VFRAC 0.90), the hand touches nothing. Run
  args: `wd_pick2.py q8 heap=hp2 g=garment_3 stage=2 rel_hold=0.4
  min_gapR=0.004 z_ent=1.0 x_rel=0.40 y_rel=0.16 z_rel=0.80 dzR=0.045 gapR=0.14 pad_rR=0.025`.
  Why it works (diag): 16 mm plates fit through the 3.1-3.8 cm coarse cells (or tunnel at the 40-70 N carry loads) and
  the bunch stays threaded on one plate; 50 mm plates do not, and the small dzR leaves nothing to fold over the top.
- **Task build v3 (task.yaml + data + perturb.py; rubric NOT touched):** task.yaml v3 has the 4 garments as
  cl8_heap_cloth `garment_0..3` (hp2 heaps copied to hoigenbench/sim/objects/data/cl9_washer_to_dryer_garment_<k>.npz,
  pos = each heap's ref_pos), physics standard air + iterations 300, `requires: mujoco >= 4.0.1`, `pending:` updated.
  perturb.py moves the garments rigidly WITH the machines (the laundry's dx, dy; cl8_heap_cloth shifts the heap by
  pos - ref_pos, so the heap keeps its place in the drum; source/perturbation.yaml comment updated).
  Rig 1's wd_pick.py / wd_heap.py / wd_door.py now drop the task's garment_* before adding their own
  (else "repeated name garment_0"); wd_door without garments= skips them as before.
- **Rubric wiring needed:** (1) `pose(ctx, g)`: a cloth item has no `garment_<k>`
  frame; use the centroid of extra/garment_<k>_verts (as load_washer's verts()). (2) `in_drum`: the vertex fraction from
  the verts and the drum box (extra/garment_<k>_in_<unit> is not logged). (3) `present()`: key on extra/garment_<k>_verts
  (check that flex items are in meta object_names). (4) Contacts: WD-2 `ct.c(HANDS, g)`, X5 `oc(g, "floor")`, E4's
  `body_on(g)` need the flex->entity mapping of hoigenbench/sim/contacts.py (l.80: a flex maps to the entity named like
  it): check that `garment_<k>` resolves. (5) "rests 0.3 s" (E3/E4) from the vertex speeds. (6) fakes.py: graft the
  garments as verts on the new rest log (not planned frames), as load_washer's fakes.
- **taskcheck v3 (`hgb taskcheck washer_to_dryer --write-rest --starts`):**
  PASS files, text, thresholds, builders (cl8_heap_cloth, laundry_pair), rubric loads, scene builds (181 null frames, 56 s),
  audit OK (flex:allowed 4, equality:allowed 4, hook:allowed 10), objects rest (22 objects, 3 s), real null run 0.00, rest
  log written (source/rest_log), do-nothing 0.00, perturbation, **starts rest 16/16**. FAIL success fake (31.27), exploit
  leaning_on_the_machine, rubric tests (1 failed): the rubric / fakes still read the planned garment signals -> the wiring
  list above.
- **Shirt with the q8 hand (q9, FAIL):** coarse-corner L pick (p5 point) lifts the shirt out (0.995 at H, hangs to z 0.69);
  R takes 4.5 cm below L (62 vertices between the plates), but L leaves with 87 N (its pads still tangled, 7 vertices) and R
  95-139 N during the carry; R loses the shirt (bR 52 -> 11 -> 0) before the porthole; it ends outside both drums
  (zmin 0.94, caught on the cabinet / open door). The shirts' insertion stays open (also rig 1 p7 / p9).
- **Release repeats:** q8s = q8 + save_state: identical (0.9934 / 0.9604; the rig is deterministic). q10 = the q8 hand
  releasing deeper at (0.42, 0.20, 0.80): **both 1.000 in the dryer, 0 N on the open plates, 0 N in the withdrawal.**
  (Reach at (0.42, 0.20, 0.80) by mirror lies between A at y 0.16 and 14.7 mm short at y 0.22 (w16): see reachRel below.)
- **Dryer door over the CHAIN's garments (ddQ = wd_door garments=st_q8s items=1 skip_open=1 q2=56 q_end=0 lead=0.008
  T3=3.0):** fingertips shut it (19.6 N), latched (q 0.0), nothing touching 1.5 s; towel 0.971 / hand towel 0.993 in
  (rubric VFRAC 0.90 met), but 20 towel vertices (and 2 hand-towel) lie in rig 1's door-seal band (y -0.07..0.02): the
  4 % of the towel over the lip is shut in the door. A deeper release (q10, 1.000 / 1.000) should remove it: ddQ2 below.
- **reachRel (v4 ReachChecker R, wd_reach group=PR; reachRel.json):** release plate points (0.40, 0.16, 0.80): w16
  trunk 0.4 mm, w18 arm 2.0 / trunk 0.1 mm (A); (0.42, 0.20, 0.80): w16 trunk 1.8 mm, w18 trunk 0.5 mm (A with the trunk;
  arm alone 28.6 mm short); (0.42, 0.16, 0.80): w16 trunk 0.6, w18 trunk 0.2 (A). Fingers extended (wrist 16-18 cm from the
  plates), as the drum pick.
- **Chain for 2 of 4 garments (q10s -> ddQ2):** q10s = q10 + save_state (identical: towel + hand towel 1.000 in the dryer,
  nothing touching); ddQ2 = wd_door over that state (garments=st_q10s, same door args): fingertips shut it, **latched
  (q 0.0), nothing touching 1.5 s, both 1.000 inside, seal 0 / 0.** So pick (L, drum) -> handover -> R into the dryer ->
  release -> dryer door works end to end for the hand towel + towel, unassisted, no glue. Left: the two shirts (q9) and the
  rubric wiring.

## Rig 3 (2026-11-22; body v4; NOT ready for L1)

wd_pick3.py = rig 2's wd_pick2.py
+ L-release options `T_Lopen` (L opens slowly while holding still), `Lleave` (L's exit vector), `Lpark=1` (L then parks at
(-0.30, -0.45, 0.95)), `Rapp_c` (R approaches part-closed: 0.4 = an ~8 cm mouth instead of 14 cm), per-phase counts for ALL
garments (`bRall`, `drall`). Same rig-only hands (rig-kit Pinch carriers, box pads, skin contact, force-capped servos), NO glue.
Every run starts from rig 2's chain state st_q10s (towel + hand towel already 1.000 in the dryer, both shirts in the
washer) and picks shirt garment_2 at its coarse corner (Px -0.407, Py 0.115, Pall 1; a shirt's fine zone is 11-21 mm out
of reach at w18: reachS).
- **Pick depth / reach:** with st_q10s the landing tops are 1.2 cm lower than in hp2 (the towel is gone), so rig 2's dip
  0.025 puts the pad point at (-0.422, 0.108, 0.709): 17.8 mm short at w18 (reachP2). dip 0.013 gives (-0.422, 0.108,
  0.721) = rig 1's p5 point (w18 A 4.1 mm; reachPath re-checks it) and still lifts the shirt out (100 % out of the washer).
- **Carry FIXED (q9 lost the shirt):** L opens over 0.8 s, then leaves along the plate plane (0, -0.12, +0.03) and parks
  (q9 left along the squeeze axis, so one pad swept through the bunch: 87 N); R's stop min_gapR 1.5 mm (q9's 4 mm is two
  2 mm shirt layers, so R squeezed only thick folds). s1-v2: L leaves with 0 N in the park, R keeps the shirt to the dryer
  (bR 33-122 at the insert vs q9's 11 -> 0) and **the shirt goes 100 % inside the dryer box in all 8 runs** (z_ent 1.04,
  T_carry 2.0). Carry pad loads 44-67 N (u2/v1: 44-46 N; s1 171 N peak).
- **Release of the shirt: FAILS in every run (table).** Signature: at the open hold the shirt is still on the open plates,
  on BOTH faces of pad b over the full plate height (s1-u1: 111-155 contacts, 14-31 N) or bridging both plate tops (u2: 90
  vertices between the open plates, f 21 N + b 19 N), and the withdrawal drags it out over the lip. Most likely cause: the
  shirt's neck between R and L (coarse 3.1 cm cells) and the corner beyond L's pinch flop over the 50 mm plates when L lets go
  (cloth-cloth contact is off, so the flaps pass through each other and wrap a plate freely). Short plates taken just
  under L (v1: 50 x 30 mm, dzR 0.03, part-closed approach) nearly fix it: 3 vertices between at the open hold, pad b 3 N on
  its SIDE edge, but the withdrawal still drags it out (1.0 in until the hand has gone ~10 cm, then 0.12 in; 3-5 N).
- **Co-pick (open):** the two shirts' heaps overlap: every reachable pick point of garment_2 has 11-26 garment_1 vertices in
  the pads' capture box (dip 0.013-0.025; scratch analysis, same box as the pick). The pick drags garment_1 out (s3-v2: 10.3 %
  left in the washer); R holds only garment_2 (bRall), so garment_1 ends draped over the washer's porthole lip, hanging
  outside down to z 0.27 (not on the floor), top inside the drum at (-0.351, 0.035, 0.779).

| run | change (all: dip 0.013 except s1; min_gapR 1.5 mm, T_Lopen 0.8, Lleave 0,-0.12,0.03, Lpark, z_ent 1.04) | open hold | g2 in dryer at end |
|---|---|---|---|
| s1 | dip 0.025 (pick out of reach), release (0.42, 0.20, 0.80), plates 50 x 50, dzR 0.045 | b both faces 115 c, 31 N | 0.001 |
| s3 | s1 with dip 0.013 | b both faces 111 c, 14 N | 0.029 |
| t1 / t2 | s3, release (0.423, 0.22, 0.92) / (0.42, 0.20, 0.86) | b 155 c 20 N / 112 c 18 N | 0.000 / 0.013 |
| u1 | t1 + post-open move 5 cm toward f (wax -0.05) | b 20 N | 0.000 |
| u2 | t1 + part-closed approach (Rapp_c 0.4) | 90 v between; f 21 N, b 19 N | 0.016 |
| v2 | t1 + plates 50 x 30 mm (pad_hzR 0.015), dzR 0.03 | 76 v between; f 80 c 4.4 N | 0.000 |
| **v1** | **u2 + plates 50 x 30 mm, dzR 0.03** | **3 v between; b 3 N on its side edge** | **0.123 (1.0 until mid-withdraw)** |
| w1 | v1 + post-open move 5 cm toward f (wax -0.05), then withdraw | 2 v between after the move, 4 N | 0.023 (falls off R outside, zmin 0.40) |
| w2 | v1 + slide up 10 cm and +x 4 cm (wup 0.10, wdx 0.04), then withdraw | 7 v between after the slide, 5 N | 0.002 (DROPPED to the floor, zmin 0.008) |

- **Next:** (1) v1's release: the shirt follows the withdrawing hand even at 2-7 vertices / 3-10 N (w1, w2 moved
  the open hand first and still lost it). Untested: thumb-first (open only f, slide b out downward), a twist (wyaw), a
  down-move first (wdn), a slower / two-stage withdrawal (pause after 5 cm), a wider open (gapR 0.18), and log the pad contacts
  DURING the withdrawal (diag_open covers only the open hold). (2) garment_1: pick it from the lip (L at its inside top
  (-0.351, 0.035, 0.779), pads along x clear the panel by ~7 mm; reach not yet checked), or take both shirts in one R grab.
  (3) Then the chain st_q10s -> shirt 2 -> shirt 1 -> wd_door (rig 2's args) and v4 reach of every new pose.

## Rig 4 (2026-11-22; body v4; the 4-garment chain + dryer door closes)

`wsum.py <tags>` prints the
release phases + pad contacts. wd_pick4.py = rig 3's wd_pick3.py + `ckpt=` / `resume=` (FULL MuJoCo state, mj_getState
INTEGRATION, after R_insert; a resumed run is bitwise identical to the uninterrupted one: g1s vs g1f end vertices max |diff|
0.0), `ckptH=`/`resumeH=` (after L_hold), a per-pad contact log in the pad frame during the release (`wdiag`, `hookdump=1`
adds each touching triangle's vertices + normal), `seq=` (relative carrier moves with per-pad closures after the open hold;
`seq_lower=1` starts it at the insert with the grip closed), `Ralign=1` (R's plates parallel to the hanging sheet at the
take: squeeze axis = PCA normal of the cloth within 6 cm of the take point, edge-on approach along the plates' length, the
wrist turns back to yaw 90 during the carry), `marginR` (R pads' contact margin), `radS` (shirt radius, diagnostic only).
Same rig-only hands (rig-kit Pinch carriers, box pads, skin contact, force-capped servos), NO glue, no task.yaml / rubric edit.
- **Why the shirt stayed on the open plates (diagnosis, from the c1 checkpoint = rig 3's v1 replayed, identical 0.123):**
  during the withdrawal pad b keeps 2-30 contacts ON ITS BACK END FACE / bottom-back-inner corner (pad frame x = +r), 3-6 N;
  after the hand stops outside (r3, settle) the shirt hangs from that corner on 2 contacts (5 N). hookdump: the two
  triangles touching it share an edge that runs through the box corner, one flat on the inner face, one wrapping under
  the plate to the outer side, with the contact normal pushing the cloth UP: the sharp 90 deg box corner has pierced the
  2 mm shirt shell (radius_cloth 0.001) and the cloth hangs on it like a hook. Release moves cannot unhook it (all from the
  same checkpoint, shirt fraction in the dryer at the end): -x move 5 cm then withdraw 0.49; shake +-3 cm x 4 at 3 Hz 0.43;
  4 cm deeper + 5 cm up first 0.46; low release z 0.80 0.71; two tosses (wind-up then forward-down while opening) 0.02 /
  0.05; a wider open hand gapR 0.18 (c2, full run) 0.00; a thicker shirt shell from the checkpoint (radS 2 / 1.5 mm) 0.02 /
  0.33 (already hooked). Aligned plates alone (c3, Ralign=1, full run): 0.01.
- **Fix = a rounded skin layer on R's pads (marginR 0.002):** contact acts within 2 mm of each box, i.e. the pad is the
  50 x 30 x 8 mm box swept by a 2 mm sphere (54 x 34 x 12 mm with 2 mm edge radius; a finger is thicker and rounder:
  this is closer to a finger than the sharp box). Same normal-force + friction law, no adhesion, grip still capped by the
  servos. **c4 (Ralign=1 + marginR 0.002, full run from st_q10s): the shirt garment_2 is 1.000 inside the dryer, 0 vertices
  between the open plates, 2.2 N peak at the open hold, 0.0 N during the withdrawal, nothing touching at the end** (carry
  41-51 N; release at (0.423, 0.22, 0.92) as v1). Both parts are needed: c5 (marginR without Ralign, full run) 0.04
  (61 vertices between the open plates: the bunch is threaded on b), c3 (Ralign without marginR) 0.01.
- **garment_1 from the washer lip (co-pick):** the shirts' heaps overlap (every reachable garment_2 pick point has 3-28
  garment_1 vertices in the pads' capture box, and vice versa: scratch analysis), so the garment_2 pick drags garment_1 onto
  the washer's porthole lip (10.3 % inside, hanging outside to z 0.27; rubric WD-2 already counts "dragged out by another
  garment, then carried by hand"). L picks it there: lp2 = top vertex near (-0.312, 0.023), dip 0.012 -> pad point
  (-0.3125, 0.0229, 0.768): out of the washer 100 %, R takes 48 vertices (aligned yaw 107 deg), carried in (0.889 in at the
  insert). Lowering + opening leaves 10 % of its long tail over the dryer lip (lp2 0.896, e1 deeper/lower 0.8996, e2 0.59).
  **Pull-in release (g1 = lp2 + seq_lower: the closed grip rises 8 cm and goes 3 cm deeper to (0.423, 0.31, 1.12), which
  draws the tail over the lip, then opens in place, holds, withdraws down-out): garment_1 1.000 in, all four garments 1.000
  in the dryer, nothing touching, 0 N in the withdrawal** (g2, +4 cm up / +5 cm deeper: also 1.000).
- **Dryer door over the chain's 4 garments (dd1 = wd_door garments=st_g1 items=1 skip_open=1 q2=56 q_end=0
  lead=0.008 T3=3.0):** fingertips shut it (19.6 N), **latched (q 0.0), nothing touching 1.5 s, all 4 garments 1.000
  inside, seal 0 / 0 / 0 / 0.**
- **Chain (all unassisted, no glue):** rig 2 q10s (hand towel + towel) -> c4 (shirt 2) -> lp2 + g1 (shirt 1, from the lip)
  -> dd1 (door). Reproduced with full uninterrupted runs (chain.sh: st_q10s -> shirt 2 ->
  shirt 1 -> door; ~15 min in the env pool). The doors' opening rigs: rig 1 (dd2, v2's 55 deg).
- **v4 reach (wd_reach, reachG1 + reachNew; pinch convention, fingers extended):** lip pick pad point (-0.3125,
  0.0229, 0.768) w16 / w18 A (arm alone), its approach (-0.3125, 0.003, 0.850), lift (-0.3125, 0.023, 0.98), out (-0.2625,
  -0.18, 1.02) A at w8-w18; H (-0.04, -0.10, 1.12) w16 A (trunk 1.5 mm); R aligned approach starts (-0.069, -0.21, 1.089)
  w18 A (trunk 4.0 mm) and (0.016, -0.215, 1.089) w8-w18 A; take (-0.02, -0.10, 1.089) w16 A; insert (0.423, 0.28, 1.04)
  w16 A; pull-in (0.423, 0.31, 1.12) w16 A; withdraw ends (0.423, -0.14, 1.02) / (0.423, -0.18, 1.00) A. Drum pick
  (-0.422, 0.108, 0.721) w18 A and release (0.423, 0.22, 0.92) A: rig 3 / rig 1.
- **Robustness of the shirt-2 release (honest: FRAGILE).** Same recipe with one change, full runs: c7 (take 4 cm below L
  instead of 3) 0.029 (81 vertices between the open plates: the bunch threaded on a plate); c8 (narrower approach mouth,
  Rapp_c 0.5) 0.392 (2 vertices between at the open hold, then dragged); c5 (no Ralign) 0.04; c3 (no margin) 0.01. The
  pull-in release does not rescue a threaded bunch (h7 from c7's checkpoint 0.023, h5 from c5's 0.140). So c4 shows the
  interaction is feasible for this body and hand stand-in, but the drum-bunch take is not yet robust (the lip take of
  garment_1 released cleanly in lp2, e1, g1, g2).
- **taskcheck (`hgb taskcheck washer_to_dryer --qa --starts`): READY** (files,
  text, thresholds, builders, rubric 6 events / 16 items, scene builds, audit OK, objects rest, real null 0.00, do-nothing
  0.00, success fake 98.80, exploits 11/11, perturbation 8 + 8, starts rest 16/16, rubric tests 16 passed).
- **4 mm skin margin (marginR 0.004 = pads 58 x 38 x 16 mm with 4 mm edge radius, closer to a finger) is more robust
  for the shirt-2 take/release** (full runs from st_q10s, Ralign=1): c9 (dzR 0.03) 1.000, c11 (Rapp_c 0.5) 1.000, c12
  (dzR 0.025) 1.000, c10 (dzR 0.04) 0.135; i.e. 3 / 4 vs 1 / 3 with 2 mm (c4 / c7 / c8).
- **Pull-in height and the forearm:** the g1 pull-in pad point (0.423, 0.31, 1.12) puts the w16 wrist at (0.357, 0.18,
  1.186), above the drum roof (1.18): only feasible with the wrist extended (forearm low through the porthole), which the
  point ReachChecker does not show. g2's pull-in (0.423, 0.33, 1.08): w16 wrist (0.360, 0.202, 1.152), under the roof;
  it also gives 1.000. A deeper-only pull-in (g3, (0.423, 0.34, 1.04)) fails (0.411): the shirt must hang free when the
  hand opens. **Chain with g2's pull-in: g2s (from ck_lp2) all four 1.000 -> dd2 door latched (q 0.0), nothing touching,
  all 4 garments 1.000 inside, seal 0.** chain.sh now uses g2's pull-in. Note for L3: even the rigs 1-3 insert pose
  (0.423, 0.28, 1.04) has its w16 wrist 14 cm inside the drum at z 1.12-1.14, so the forearm passes the porthole near its
  top edge (1.11): check forearm vs porthole clearance with the full body.
- **Margin-4 chain not closed:** lp4 (garment_1 lip pick on c9's state with the 4 mm hand + g2's pull-in) 0.098 (19
  vertices threaded at the open hold); from its checkpoint q1 (g1's higher pull-in) 0.239, q2 (plain release) 0.237.
  The complete chain is the 2 mm one (c4 -> lp2 -> g1 / g2 -> dd1 / dd2).

## Rig 5 (2026-11-23; body v4; reachable shirt-1 release = tail tuck; full chain + door; every pose machine-reachable)

Answers the L1 review's rejection: rig 4's g2 pull-in (0.423, 0.33, 1.08) was 30.5 mm
out of reach with the dryer front in the way. A first pass (rig 5a) replaced it by a tail tuck; rig 5 finished the
reach check and re-ran the chain. Rig scripts are rig 4's wd_pick4.py, rig 2's
wd_pick2.py and rig 1's wd_door.py, unchanged since the L1 review's no-glue check. No task.yaml / rubric / fakes / builder /
shared-library edit.
- **Shirt-1 release = insert, open, tail tuck (all inside the L1 review's reachable set).** After the lip pick and handover (rig 4's
  lp2 args), R inserts to (0.423, 0.28, 1.04) and opens there (garment_1 0.889 -> 0.900 in: the tail hangs over the dryer
  lip, x 0.33-0.47, down to z 0.58). Then the open hand goes back to the lip inside the drum, above the cloth, (0.415,
  0.08, 0.86) in 1.0 s, down to (0.415, 0.08, 0.75) in 0.6 s, closes (0.6 s; pad force peak 44-46 N),
  pulls the cloth deeper and up to (0.415, 0.22, 0.95) in 1.0 s, opens (0.4 s), holds 0.4 s and withdraws to (0.415,
  -0.18, 1.00) in 1.2 s. **garment_1 1.000, all four garments 1.000 in the dryer, 0 vertices between the open plates,
  0.0 N in the withdrawal, nothing touching** (rig 5a f1 from rig 4's ck_lp2; e1 / y1 = the same as a full run).
- **Full chain, full uninterrupted runs from the official heaps (hp2 = task v3's garments), task scene = task.yaml's
  laundry_pair, rig-only hands, NO glue** (chain8.sh, ~25 min in the env pool):
  e0 towels (rig 2 q10: garment_3 + garment_0 1.000) -> e2 shirt garment_2 (rig 4 c4 args: 1.000; drags garment_1 onto the
  washer lip, 10.3 % left inside, WD-2) -> e1 shirt garment_1 (lip pick + tuck: all four 1.000, washer 0) -> ed dryer door
  (fingertips 19.6 N, **latched q 0.0, nothing touching, 4 / 4 garments frac_in 1.000, seal 0**). End vertices are
  bitwise equal (max |diff| 0.0) to rig 5a's own full chain (st_y0, y2, y1), to rig 2's st_q10s, to rig 4's st_c4,
  and e1 to the resumed f1.
- **Tuck window (resumed from rig 4's ck_lp2, full grip unless noted; garment_1 fraction in the dryer at the end):**

  | re-grasp point (x, y, z) | pull to | result | run |
  |---|---|---|---|
  | (0.415, 0.08, 0.75) | (0.415, 0.22, 0.95) | 1.000 | f1 (chain) |
  | (0.415, 0.10, 0.75) / (0.400, 0.08, 0.75) / (0.430, 0.08, 0.75) | same dx, dy, dz | 1.000 / 1.000 / 1.000 | t2 / t3 / t4 |
  | (0.415, 0.08, 0.75) | (0.415, 0.22, 0.90) / (0.415, 0.20, 0.95) | 1.000 / 1.000 | t5 / t6 |
  | (0.415, 0.08, 0.76) / (0.415, 0.10, 0.77) | (.., 0.22, 0.95) | 1.000 / 1.000 | t8 / t9 |
  | (0.415, 0.08, 0.77) | same | 0.152; with closure 0.8 (14 N): 1.000 | rig 5a f5 / f5c |
  | (0.415, 0.06, 0.75) | same | 0.169 | t1 |
  | (0.415, 0.08, 0.74) / (0.415, 0.08, 0.73) / (0.415, 0.10, 0.73) | same | 0.110 / 0.061 / 0.086 | t7 / rig 5a f2 / t10 |
  | (0.415, 0.08, 0.75) / (.., 0.73), closure 0.8 | same | 0.132 / 0.108 | rig 5a f1c / f2c |
  | (0.415, 0.08, 0.75), approach half closed | same | 0.114 | rig 5a fa1 |

  Full grip: 8 of 14 succeed (closure 0.8: 1 of 3). It works when the pads close at or just above the lip level (z 0.75-0.77; the porthole's
  lower edge is at 0.75) and 8-10 cm inside; 1-2 cm lower or 2 cm nearer the lip it fails. Every failure has the same
  signature: cloth between the open plates at the open hold (11-53 vertices; the bunch is threaded on a plate), and the
  withdrawal drags the shirt back out over the lip (worse than no tuck, 0.90). Honest: the tuck is not robust in z, and
  the grip is 2-4x a human pinch. Rig 5a's other tries: plain release 0.8996 (r2), small pull-in + 2 cm 0.26 (r1), lower
  insert (0.24, 1.00) + tuck 0.53 (li1).
- **Machine-aware full-arm IK of EVERY chain pose (the L1 review's check; pik.py = the review's porthole IK + a points
  file and an early stop; standing v4 body, feet (0, -0.30), flat hand, middle distal pad ON the rig's pinch point;
  keep-outs = the reach layer's + the unit's front panel around the porthole, drum roof / sides / floor, margin 0;
  ok = pad <= 5 mm, <= 5 deg, no intrusion; MAXOK=3 stops a point after 3 ok solves, so n_ok is a lower bound):**

  | poses | result (ok / tried; arm alone or trunk; tightest machine clearance) |
  |---|---|
  | L washer picks: q10 (-0.344, 0.152, 0.732), drum (-0.422, 0.108, 0.721), lip (-0.3125, 0.023, 0.768) | 3/22, 3/6 (fingers pitched 60 deg down, trunk at its box limit, panel 1 mm; the L1 review: 18/250, 8/250), 3/130 (trunk 2.5 deg) |
  | L approach / above / lift / out of the washer (12 points) | 3 of 51-163 each, arm alone except 3 with the trunk (<= 9 deg) |
  | L handover H (-0.04, -0.10, 1.12), L leave (2), L park | 3/59, 3/21, 3/74, 3/87, arm alone |
  | R approach starts (-0.02, -0.22, 1.075), (-0.069, -0.21, 1.089), (0.016, -0.215, 1.089) | 1/159, 1/159, 2/158, arm alone |
  | R take (-0.02, -0.10, 1.089) (shirts) | 2/249 (trunk 5 deg; body clearance 11 mm) |
  | **R take (-0.02, -0.10, 1.075) (towels)** | **30-deg hand families 0/250 + 0/160 (best 10.0 / 12.3 mm); 10-deg family around the best: 5/196, pad 1.2 mm (pitch 50, yaw -40, roll 0; trunk 3 deg)** |
  | R carry (0.42, -0.15, 1.00 / 1.04) | 3/140, arm alone |
  | R insert (0.423, 0.28, 1.04); towels' (0.42, 0.28, 1.00) | 3/76 (trunk at its box limit, forearm 1.1 mm under the porthole top, as the L1 review); 3/94 |
  | R releases (0.42, 0.20, 0.80), (0.423, 0.22, 0.92) | 3/182, 3/92 (trunk) |
  | **Tuck: above (0.415, 0.08, 0.86), grip (.., 0.75), mid (2), pull (0.415, 0.22, 0.95), withdraw** | **45/213, 21/250, 24/231, 35/226, 17/241, 29/228 (all orientations tried; arm alone except the grip; clearances >= 15 mm)** |
  | Tuck grip variants (0.415, 0.10, 0.75), (0.40, ..), (0.43, ..), (0.415, 0.10, 0.73), (0.415, 0.08, 0.73) | 3/28, 3/22, 3/32, 3/36, 13/250 (trunk) |
  | R withdraw ends, R park | 3 of 88-147 (one with the trunk, 3 deg) |
  | Dryer door (10 fingertip / hook / palm points), washer door (5) | 3 of 141-208 each |

  So no pose is out of reach with the machines in the way; the tuck replaces the only one that was. Margins (honest):
  the insert and the drum picks need the trunk at its box limit with clavicle protraction at 90 % (the L1 review's note stands);
  the R takes at the handover, 20 cm in front of the chest and 2 cm across the midline, sit at joint-range ends
  (clavicle elevation / protraction 90 %, shoulder rotation 84-96 %, wrist deviation 90 %, body clearance ~10 mm), and
  the towels' take passes only with a hand orientation between the 30-deg grid points. The L1 review's default family (pitch <= 40)
  gives 0/150 on the two drum picks (21-26 mm): they need the 60-deg pitch, as in the L1 review's own table.
- **taskcheck (`hgb taskcheck washer_to_dryer --qa --starts`, 2026-11-23):
  READY** (scene builds, real null 0.00, do-nothing 0.00, success fake 98.80, exploits 11/11, perturbation 8 + 8,
  starts rest 16/16, audit clean). Task files and builders are unchanged since the L1 review's READY run; hoigenbench/sim/scene.py
  changed since (an opt-in arena size), hence the re-run.
- **For L3 (not shown here):** rig 4's and the L1 review's notes stand (the shirt-2 drum-bunch take is fragile: 1 of 3 at the 2 mm
  margin; L's drum pick carries on pad edges; carry grips 40-50 N). New: keep the tuck re-grasp at or above the lip
  level and >= 8 cm inside; move the hand-to-hand take to the right of the midline or do without it (the R take is at
  the range ends); the handover is the rig's choice, not the task's.
