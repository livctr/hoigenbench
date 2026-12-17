# Feasibility: scoop_litter (ADL-091), pending_physics

2026-11-14. MuJoCo 3.14, body v3, seated at drink_water's table (the seated relocation).

## 1. Built on 3.14 vs planned

| part | 3.14 | numbers |
|---|---|---|
| hooded litter box (tray + hood, entry 0.18 x 0.15 m) with a flap hinged at the entry's top, falling shut by its weight | built (a4_hinged static base) | 0.40 x 0.30 x 0.30 m (estimate; a Petmate large hooded box is 478 x 386 x 356 mm, U) |
| three clumps | built (rigid spheres) | 36 mm, 30 g each (estimate; clump size not found) |
| slotted scoop | built (grasp_object, inline parts: 6 floor bars with 10 mm slots, walls, handle) | 235 x 100 x 45 mm, 70 g (catalog scoop_utility, estimate); slots 10 mm (Imperial Cat 3/8 in grid, U) |
| scoop mat (the scoop's place) | built (a4_static) | stands for the ADL's wall hook (text.md adaptation 3) |
| **litter** | **planned** | frictional granular particles, 6 mm grains in a 1.5 cm layer (~2000 particles, estimate); real bentonite grains 0.35-1.7 mm, bulk 0.96-1.2 g/cm3 (US 9,185,878, V): the grain / slot ratio (~0.1 real) is not kept, only "grains pass, clumps do not" |
| **waste bag** | **planned** | a4_bag envelope 9 x 13 in, 15 um (PetSmart, V), 4 g (estimate); MuJoCo 4.0.1 edge-equality film; a knot needs film self-friction + a knot test: scored as a gathered neck that stays gathered with no hand |

taskcheck: the 3.14 scene builds, audit OK, the objects rest.

## 2. Reach (source/reach.yaml)

flap_lift (L) B, scoop_handle (R pinch from above on the handle lying on its mat) A, scoop_in_box (R power, handle
toward the person) A, bag_open (L) B, drop_in_bag (R) B, tie_bag B. A palm-down wrap of the handle lying on the table
and a handle-away grip into the entry were class D (reach sweeps): the text asks for a pinch pickup
and a handle-toward-you scoop.

## 3. Physics notes

- Frictional granular particles cost ~16x per step (particles.py); ~2000 of them with a scoop sifting through them is
  the costliest planned part of this batch of tasks; the fakes use 300.
- The hood flap is a free hinge falling shut by its weight (no spring); the left hand must hold it up while the scoop
  passes.
- The litter box is static here (a real one slides on the floor; a box on a table pushed by a scoop would move).

## 4. Items no body can pass yet

All (pending_physics); E5-E7 and the spill item also need the litter and the bag.

## Rig 1 (2026-11-21): flap and scoop

2026-11-21, MuJoCo 4.0.1, no body, no glue, rigkit stand-ins. Scene unchanged.
**Not ready for L1**: the litter scoop / sift and the bag (drop, tie) are not rigged.

| interaction | gating | status | evidence |
|---|---|---|---|
| lift the flap (E2 / X1 / C4) | entry to X3 | **rigged** | rigid_rig.py run rigid1: a pinch on the flap's bottom edge (cap 4 N) lifts it outward along its arc to 68 deg and holds it (>= 45 deg with the pinch on it for 5.7 s) |
| take the scoop off its mat (E3 / X2) | X3 gate | **rigged** | rigid1: side pinch on the handle (cap 10 N) lifts the scoop 5.4 cm, held 1.5 s |
| scoop back on its mat (X6) | X6 | **rigged** (end state) | rigid1: set down, released, on the mat with no contact for 1.0 s |
| scoop a clump from the litter, sift (E4 / E5, X3 / X7) | X3 | **NOT rigged** | needs the litter |
| clumps into the bag (E6 / X4), bag tied (E7 / X5) | X4 / X5 | **NOT rigged** | needs the film bag rig |

Notes:
- Litter count: a 1.5 cm layer of 6 mm grains over the 0.38 x 0.28 m tray is ~8500 grains at packing 0.6 (the pending
  note's ~2000 fills only ~0.35 cm). rice_to_pot's 1000 frictional spheres cost 17-30 ms/step, so the full bed is roughly
  150-250 ms/step (estimate): needs a decision (local patch, a thinner layer, or larger grains with wider slots).
- Contact bits: the grasp_object scoop and clumps (contype 16 / conaffinity 17) do not meet particles (contype 2 /
  conaffinity 3); they need conaffinity 19 (the a22_rice / e6_litter pattern). The a4_flex film meets the clumps (17 includes bit 16).
- The film (from pasta_bag's pour rig): the task's 4 g film may need heavier vertices under a load (pasta_bag: 5 g
  exploded under 454 g, 20 g held); 90 g of clumps is lighter, untested. Tie proxy: all 12 rim vertices within 2.5 cm
  of their centroid with no hand for 1 s; the rim's inextensible 3.8 cm edges must zigzag; the film has no bending
  stiffness (no spring-back), so a gathered neck may stay gathered: untested.

## Rig 2 (2026-11-21): litter bed and scoop

2026-11-21, MuJoCo 4.0.1, no body, no glue. **Not ready for L1**: the litter is built
and cheap, the scoop gets under a clump and lifts it with the grains draining, but no run with a stable grasp
stand-in carries a clump out of the box; the bag (open, drop) and the tie are not rigged.

Scene changes (task.yaml; taskcheck --write-rest --starts READY: audit OK,
16/16 starts rest, 13/13 fakes, reach A/B):
- **litter** = new builder `e6_litter_bed` (hoigenbench/sim/objects/e6_litter.py): a rigid packed bed (the lower 9 mm,
  static box) + 1100 loose 6 mm frictional grains (one layer, ~40 % of a monolayer; condim 6, friction 0.7, rolling
  1 mm: angular granules do not roll) + a cushion of ~18 grains under each clump. **Cost 2.7-2.9 ms/step** for the
  whole rig (vs ~150-250 ms/step estimated for a full 8500-grain layer). Scene choice for cost, stated in the builder.
- grains kept 22 mm clear of the clumps; tasks/scoop_litter/perturb.py (new) moves the clear points with the clumps.
- clumps: flattened lumps (ellipsoid 40 x 34 x 24 mm, 30 g) on their cushion, z 0.7631; a 36 mm sphere rolls off any
  tilted scoop. Clumps and scoop `water_contact: true` (conaffinity 19, meet the grains). Pending litter entry removed.

Rig `sl_rig.py` (flap: rigkit pinch, cap 4 N, contact only; scoop: capped PD
wrench F <= 30 N, T <= 1.5 N m, per-axis rotation gains). Runs:

| interaction | status | evidence |
|---|---|---|
| flap lifted and held (E2 / X1 / C4) | **rigged** | every run: -72 deg with the pad on it 12-15 s |
| scoop through the entry under the flap, lip under a clump (E4) | partly | s3d / s3e / s4g: lip pushed to the back wall under clump2, clump in the bowl box and the scoop >= 4.5 cm over the floor for 2-6 s |
| sift (E5 / X7) | shown (rubric definition) | s3d, s4g: 42 grains in the bowl -> 0 while the clump is in it, lifted |
| clump carried out of the box (X3) | **NOT shown** | s5j carried clump2 out to y -0.07 but its rotation PD was unstable (explicit damping, kdr dt / I = 4: the scoop vibrated and pumped the clump in); with stable gains (s7*, s8*) the clump slides back off the lip at the wall |
| clumps into the bag (X4), bag tied (X5) | **NOT rigged** | |
| scoop back on its mat (X6) | rigged in rig 1 (rigid1) | |

Why the scoop is hard here: the handle must pass over the entry's 10 cm sill, so with the bowl on the bed the scoop
is pitched 18-28 deg nose-down (lip lowest); a clump on the lip then slides toward the lip, and lifting needs the
bowl >= 8 cm up before it can be levelled. Next steps: (1) a faster jab in open litter with the clump on its cushion
(s8s: lip under, clump lost at the lift), (2) lift along the wall to the level height before backing off (runs
s4*), (3) a cranked handle (real litter scoops often have one) as a sourced product choice. Tie: the film cannot
hold a knot (no film-film contact affordable, no bending); a drawstring bag (a real product of the same class) needs
a tendon threaded through every other rim vertex (a finer rim, count >= 13 across) and an ObjectParts `tendon` field
in scene.py (shared-library edit): it needs an ADL adaptation + CHOICE.

## Rig 3 (2026-11-21): clump carry

2026-11-21, MuJoCo 4.0.1, no body, no glue. **The clump carry (X3) is now rigged for all three clumps.**
The task is **NOT ready for L1**: the bag (open, hold, drop: X4) and the tie (X5) are not rigged.

**Why rig 2's clump slid off: a self-locking wedge, not the grasp.** In run a2's clump-in-scoop-frame log, the lip stalls 4 mm short
of the clump's centre. The clump is pressed against the back wall and the bars form a 17-21 deg ramp (the pitch the sill line
needs). With the props' default friction of 1.0 on both faces, the push force needed is W tan(alpha + 2 phi), which is unbounded,
so the clump never gets onto the bars and falls off the lip during the lift.

| clump mu | runs | result |
|---|---|---|
| 0.4 | b1 | lost during the lift |
| 0.5 | b3 | lost during the lift |
| 0.3 | b2, c1, c2 | carried out |
| 0.2 | c4 | carried out |

**Scene change (material).** The clump's surface friction is now 0.3. It is set by a new grasp_object opt-in, `friction` plus
`priority: 1`, which governs every contact of the clump. The default XML is unchanged.
- **Refcheck** equals the v4 baseline: gfci 98.30, old 98.23, pic 98.40, tv 49.249, dw 90.974.
- **The value is an estimate [E] bracketed by sources:**
  - hydrated bentonite, peak friction angle 10.2 deg (tan 0.18): Fox et al. 1998, hydrated unreinforced GCL, via
    geosyntheticsmagazine.com 2013-02 "static shear strength of GCLs";
  - bentonite against a smooth geomembrane, 3-4 deg: hrcak.srce.hr/file/458921;
  - 0.3 (16.7 deg) leaves room for the dry granules stuck on a used clump.
- **The result depends on this value:** 0.4 or more fails, as the table shows. It is a material choice.
- `hgb taskcheck scoop_litter --write-rest --starts`: **READY**. Audit OK, rest log rewritten, 16/16 starts, 13/13 exploits,
  success 98.04, rubric tests 17.

**Rig.** Script: `sl_rig2.py`, rig 2's rig with a new per-clump program:
1. push the lip to 2 mm from the back wall;
2. back off 8 mm and up 2 mm (this releases the wedge);
3. lift vertically over 1.2 s while the nose-down pitch falls as the sill line allows;
4. tip nose-up 10 deg where the line allows;
5. shake side to side 4 times at +-8 mm;
6. move to the entry's middle (x 0), then out under the flap.

The stand-ins are unchanged: the flap pinch (cap 4 N) and the scoop's capped PD wrench (30 N, 1.5 N m, per-axis gains).
Runs d1-d3 use the task's built friction (no override):

| run | clump | scooped at | outside the box, in the bowl | peak scoop-clump force | litter outside |
|---|---|---|---|---|---|
| d1 | clump1 | 6.76 s | 3.1 s, ends at y -0.050, z 0.956 | 0.62 N | 1.6 % |
| d2 | clump2 | 6.76 s | 3.1 s, ends at y -0.053 | 0.67 N | 0.5 % |
| d3 | clump3 | 5.56 s | 3.2 s, ends at y -0.065 | 1.57 N | 1.4 % |

The flap is held at 45 deg or more with the pad on it for 16 s in every run.

Limits:
- The clump rides 4-6 mm inside the lip; it is held by friction, nose-up.
- clump3 lies near the entry. During its approach the scoop presses on the front wall (tracking error 7.5 cm, 24 deg, within
  the caps): a cleaner plan pushes clump3 back first.
- d1 and d2 show a 15 deg tracking peak.
- The rubric's sift detector (grains >= 3, then drained) does not fire in these runs: few grains enter the bowl. X7 is not a
  success item.

**Next: the bag (X4) and the tie (X5).**
1. Put waste_bag into scene.objects. Use an a4_bag envelope with `object_frame: true` (as chip_bag_clip).
   - fakes.py `rest()` currently grafts a planned waste_bag. Once the bag is built, it must use the built one: this is a
     fakes-only CHOICE (as spread_jam).
   - Test the 4 g film under 30 g clumps (pasta_bag: 5 g burst under 454 g, 20 g held).
2. Hold-open stand-in: two rigkit pinches on one carrier, a thumb pad on the front rim and finger pads on the back rim,
   6-8 cm apart.
   - Opening the flat bag from the table is the hard part: it lies with a 2 mm gap.
3. Tip the clump in: rig 2's `mode=bag` stub (roll by tip_deg over the mouth).
4. Tie: the film cannot hold a knot (no film self-contact, no bending stiffness). A released gathered neck that stays bunched
   only by table friction would pass the proxy, but it is not a tie; do not claim it. The honest options are a drawstring
   (a tendon through the rim vertices: a shared scene.py edit) or a twist tie. Either needs an adaptation plus a CHOICE.

## Rig 4 (2026-11-21): lip bag, open and hold

2026-11-21, MuJoCo 4.0.1, no body, no glue. **NOT ready for L1**: the
bag can now be opened and held by one hand stand-in (one run), the drop of the clumps into it is not yet shown, the tie
is a proposal (v2 change 2). task.yaml is UNCHANGED (the bag is still a pending object).

**Why the planned bag cannot be opened (run o1, cost.py).** a4_flex film has no film-film contact (contype 16 /
conaffinity 1): a flat envelope's two panels settle into ONE plane (front-back 0.1 mm), so a pad touching the mouth
touches both layers. Turning self-contact on costs 185-205 ms/step even on a 9 x 13 bag (2 000-18 000 contacts; at 50
iterations it blows up) and real hands open bags by skin adhesion or a fingernail; adhesion on the hand is an audit
violation (audit.py R1) and MuJoCo flex has no adhesion. The flat 15 x 21 bag alone costs 93 ms/step (3 300 flex-table
contacts).

**New builder `k8_lip_bag`** (hoigenbench/sim/objects/k8_bag.py, new file, no shared edit): a4_bag's envelope with the
back panel running `lip` past the front panel's open edge (bread / produce / wicket bag style); regions rim_back,
rim_front, rim, lip, bottom, back, front; object_frame always on; a4_flex's contact / edge / mass parameters.
Proposed as v2 change 1 (then waste_bag into scene.objects + fakes.rest() on the built
bag + taskcheck).

**Open + hold (bag_open.py; the rigkit disc Pinch: skin discs r 8 mm, impedance pinch, stop).** The pads
land on the lip 5 cm apart (squeeze along x), press, close (the lip buckles into a ridge), lift:

| run | radius / stop | press / pinch | result |
|---|---|---|---|
| l1 | 0.5 / 1.5 mm | 1 / 2 N | back panel only (front 0-1, back 3 between the faces), mouth 16 cm at 15 cm up, then the ridge slipped out |
| l3, l4 (lip 4.5 cm) | | 1 N | no ridge (pads between rows) |
| l5, l6, l7 | 0.5 / 0.8-1.1 mm | 3 / 2 N | ridge + mouth 12-17 cm, then the kN pad wedge (stop closer than 2 radii) |
| **l8** | **1.0 / 1.6 mm** | **3 / 2 N, lift 2 s** | **back panel only (front 0, back 3), lifted 15 cm and held 1.2 s, mouth 15.5 cm open, peak pad force 1.56 N, stable** |

**Drop (bag_drop.py: the l8 pinch + the X3 rig's capped PD wrench scoop, clumps in its bowl, tipped 70 deg nose-down
10 cm over the measured mouth).** d1 / d3: the pinch lifted before its close finished and wedged (d1 diverged, d3 lost the
bag); d4 / d5 (close, then lift):
- **d4 (3 clumps): the open-and-hold works with the load in play**: the lip pinch lifts the bag to z 1.00 and holds it
  to the end (6 s), mouth 18-19 cm, pad force <= 1.8 N, no divergence. The scoop tips at 6.1-7.3 s; all three clumps pass
  through the mouth region (rubric in_bag true at 6.8 s) but **none stays**: the bag hangs only half up (its lower part lies
  on the table, the front panel flat), so the clumps land on / slide off the front panel (end: one on the table left of the
  bag, one 37 cm beyond its bottom, one thrown to the floor). **X4 NOT shown.**
- d5 (1 clump): the pinch lost the lip as the lift began (2 of 3 holds in l8 / d4 / d5).
- **Rubric hole found:** in d5 the clump tipped onto the FLAT, unopened bag counts as "in the bag" (in_bag's
  bounding box +-2 cm in z includes a clump lying on top of a flat bag). Proposed fix: v2 change 3.
- Next: hold the bag fully hanging (pinch >= z 1.12, or lift the lip and then hand the bag over to a two-point rim hold),
  tip from 3-5 cm over the mouth with the lip INSIDE the mouth; slower tip (clump1's throw = the 30 N wrench meeting the
  bag / clump).

Limits: one stable open-and-hold run (l8); the pinch is fragile (stop vs radius); the bag lying flat costs ~100 ms/step.

**Tie.** v2 change 2 (proposal): a bag clip (chip_bag_clip's spring clip and its clamp rule) across the gathered
neck instead of a knot; not rigged.

## Rig 5 (2026-11-22): lip-up bag, drop

2026-11-22, MuJoCo 4.0.1, no body, no glue (contact friction only). Scripts:
bag_lift.py, bag_drop2.py. task.yaml UNCHANGED.

**OUTCOME: see the "Rig 5 result" line at the end of this section.**

**Lip-up laying (flip=1).** With no film-film contact the two panels of the flat bag end up coplanar on the table whichever
is on top, so flipping does not change the physics; it fixes the ORIENTATION: laid lip-up (the bag rotated 180 deg about
its long axis, pos z + 2 mm), lifting the lip puts the back panel above the front panel with both outward normals
pointing out (rig 4's lip-down laying lifts the back panel through the front one: the bag is then inside out for any
normal-based in_bag test, v2 change 3). Proposed scene item for v2 change 1: k8_lip_bag, centre (-0.33, 0.20) on the table,
mouth toward the person: quat [0, 1, 0, 0] (yaw 180 then 180 about the bag axis = 180 about world x; bag_lift.bag_item()
flip=1 yaw=180), pos = bottom-seam middle [-0.33, 0.365, table + 0.002]; params as rig 4 (size [0.229, 0.33], count [15, 23], mass 0.004,
radius 0.001, friction 0.3, lip 0.03).

**Pinch landing fix.** The lip region's mean lies between its two rows (0.75 cm from the edge): the pads overhang the
edge and the lift loses the bag (f1-f4 first try, 0 of 4). Landing on the vertex row 1.5 cm from the edge (rig 4's l8)
holds 4 of 4 (f1-f4: hold points (-0.33, 0.10/0.20/0.30/0.10, 0.95/1.02/1.10/1.13), pad 1.0-1.7 N). A 1.0 s 10 cm lift
lost the lip 3 of 3 (g1-g3); 1.6 s holds (g4-g9).

**Mouth geometry (bag_lift f1-f4).** Lifting the lip 21-28 cm with the bag's lower part still on the table makes a
vertical POCKET: the back panel hangs nearly vertically under the pinch, the front rim is lifted 4-15 cm by the side
seams, the slot between them is 6-8 cm deep (y) and ~15-20 cm wide; projected mouth area 24-25 cm2 for holds 21-28 cm
up (f1, f2), only 10 cm2 with the bag fully hanging (f3, f4: the panels close up). So: hold the lip ~25 cm up, mostly
over the bag (f2-like), and pour INTO the slot from above-front.

**Rubric-hole evidence for v2 change 3 (g1, g3).** With the pinch lost, the three clumps ended on the table UNDER / beside the
flat bag: CHOICE 3's box test reads in_bag = True for 3 of 3, the panel test (signed distance to the nearest front and
back triangle, outward normals) reads outside for 3 of 3 (front sd +0.4 to +0.5 mm, i.e. below the front panel). So the
hole covers clumps under a flat bag too, not only on top of it (rig 4's d5). Proposed fake: `under_flat_bag`.

**Drop runs (bag_drop2.py: lip pinch + capped-PD scoop, 3 clumps, nose over the measured slot, pour about the nose).**
g4-g7 (1.6 s lift, hold (-0.33, 0.20, 1.00) or (-0.33, 0.15, 0.97), scoop yaw 120 deg): the pocket opens (40-49 cm2), the
scoop's nose reaches the slot and the clumps leave the bowl, but the lip pinch (2 N per pad) lets go exactly as they
land (F -> 0 at 8.6-8.8 s in g4, g6, g7); the bag falls; 0-1 of 3 end between the panels (g7: 1). 3 N per pad diverges at
3.2 s (g8, g9: the pad wedge); a 7 cm gather loses the lip at the lift (g10, g12); g11 (a 0.3, tip 55 deg) lost it at
9.3 s and the clumps were flung metres (a contact blow-up). g5 also blew up (scoop yaw 90).

**Rig 5 result: X4 NOT shown; v2 change 2 clip rig NOT started; NOT ready for L1.** Next:
a second support for the bag during the pour (two-point lip hold on one carrier, or one clump per pour with a slow tip),
then the hang-gather clip rig.

## Rig 6 (2026-11-22): two-point hold, clip

2026-11-22, MuJoCo 4.0.1, no body, no glue (contact friction only). task.yaml UNCHANGED.
Scripts: bag_drop3.py (= rig 5's bag_drop2 + `npin` lip pinches on one offset path, `Ttip` tip
duration, `min_gap` / `psolref` / `dt` / `Tlift` options, contact logs, a mid-state save `<run>_mid.json`),
bag_clip.py (v2 change 2 clip rig continuing a bag_drop3 mid state), reach_v4.py.

**v4 reach re-check (reach_v4.py, the taskcheck solver: seated_reach.solve_contact, current default body, the task's
table box).** The rig's poses for the lip-up k8_lip_bag at (-0.33, 0.20): lip pick on the table
(-0.33, 0.02, 0.755) L pinch **A**; lip hold for the pour (-0.33, 0.20, 1.00) **A**; scoop at the pour (handle centre
(-0.275, 0.138, 1.094), tipped 70 deg, yaw 120) R power **B** (trunk flex 13-20 deg); lip hold for the clip (-0.33, 0.20,
1.04) **A**; clip on the neck (-0.28, 0.20, 0.97) R pinch **B** (trunk 5 deg); lip laid back (-0.33, 0.05, 0.76) **A**.
No C / D. (Hang height 1.12 not re-checked.)

**Second bag support, two-point lip hold (npin 2, sep 7-8 cm, one rigid offset path = one hand): FAILS AT THE LIFT,
4 of 4.** h1, h2 (stop 1.6 mm), i3 (stop 1.4 mm, 2.5 s lift): both gathers close, then both lose the lip at 2.7-2.8 s as
the lift starts (pad force <= 0.3 N per pad, 0 film vertices left between the faces); h4 (sep 8 cm, hold z 0.96)
diverged at 1.9 s during the close (18 MN, the pad wedge). Two gathers on one lip constrain the film between them; neither
ridge stays up.

**One-point pinch variants (the hold itself is the blocker).** The single l8 pinch reproduces rig 5's g7 bit for bit (k2:
F [2.01, 0.19] N at 6.0 s, as g7; the hold is deterministic but MARGINAL: h3, which differs from g7 only in the pinch's
press-height sample radius (3 vs 4 cm), lost the lip at 3.0 s). Stop 1.4 mm: held the lift (i1, to 6.0 s) then diverged
(594 N wedge); dt 0.001 (per-task numerics): diverged in the close at 1.7 s (j1, stop 1.4 mm); 2.5 s lift at stop 1.6 mm:
diverged at 3.2 s (i2, 1927 N). The pinch's grip is asymmetric (one pad 2.0-2.3 N, the other 0.1-0.3 N): the ridge
leans on one face, so friction capacity is ~0.3-0.5 N and any tug (landing clumps, a clip sliding on) pulls it out.
Slow tip (Ttip 2.5 s), soft pad contact, low hold: below (k1, m1, n1).

**v2 change 2 clip rig (bag_clip.py), first runs c1 / c2 (from k2's mid state: the bag held by the l8 pinch, no clumps in
it).** The task's clip (chip_bag_clip v2 item, jaw stop) is held open by an R lever pinch (rigkit discs on the base plate
and the upper lever 20 mm behind the pivot, squeeze axis = plate normal = world y, stop at the lever stack for q 0.40 rad:
held at 22.0-22.8 deg, 40 N summed pad force, steady while carried 0.5 m), hinge axis vertical, jaw tips -x. Measured
neck under the single lip pinch: **10.8-10.9 cm wide** (x -0.397..-0.289) and 9-12 cm deep (y) in the jaw's 8 cm band, at
hang z 1.04 (c1, 7 cm under the pinch) and 1.12 (c2, 5.5 cm under): a one-point lip hold does NOT gather the neck (the jaw
is 6.5 cm deep). Sliding the open clip on (-x, 1.4 s) puts 4-6 film vertices between the jaws (jaw-film 0.02-0.04 N) and
**pulls the lip out of the pinch at 4.8 s in both runs**; the released clip then shuts on nothing (q 0.37 deg, 0 between)
and drops. Clamp >= 1 N NOT shown.

**What the clip needs:** (1) a bag hold that takes load; (2) a gathered neck <= 5 cm wide. The text-faithful
route is v2 change 2's own "bimanual gather": after the pour, the R hand (scoop parked) closes a WIDE gather (rigkit Pinch,
open_gap ~0.20-0.24 m, squeeze along x = across the hanging bag, 5-10 cm under the lip pinch) to bunch both panels into a
thick neck (a multi-layer bunch grips far better than the one-layer lip ridge), the L hand lets go of the lip and takes
the bunch above the R gather (or holds the bunch while R regrasps), then R brings the open clip below the hold. bag_clip.py
already measures the neck (`neck` line), slides the clip on and logs jaw-film force / between / below-the-jaw-line;
add the gather phase before T_meas.

**Slow tip (rig 5's option b), k1 = g7 + Ttip 2.5 s (single l8 pinch).** Identical to g7 until 8.0 s; the clumps leave the
bowl at 9.1-9.2 s (tip ~35 deg) and touch the bag with 0.09-0.13 N (clump-bag contact log), and the lip still lets go at
9.3 s; end: clump 1 outside the back panel, clumps 2 / 3 on the film plane of the flattened bag (sd ~0), X4 0 of 3. So
the grip capacity is ~0.1-0.2 N, far below the 0.9 N load of three 30 g clumps. Reading of the pad log: one pad presses
2.0-2.3 N, the opposite pad 0.1-0.3 N, i.e. the film is not clamped between the faces but DRAPED over one pad (a
towel-over-a-bar hold). Soft pad contact (psolref 0.008, pinch 3 N) diverged at 3.46 s (m1). **Low hold (n1: lip at
z 0.90, so the clumps land on the part lying on the table):** the lip holds through the approach (mouth only 3 cm2 at
6.0 s), the clumps land at 9.35 s (clump-bag contact up to 2.0 N) and the lip is lost at 9.4 s; X4 0 of 3 (box test 2 of 3).

**Wide gather of the hanging bag (fix A, bag_clip.py wg > 0: a gather carrier G with open gap 0.20-0.24 m closes across
the hanging bag 6 cm under the lip, then the lip pinch lets go).** c3 (wg 0.24, pinch 3 N, hang z 1.12) and c5 (wg 0.20,
2 N, z 1.04) DIVERGED during G's close (3.2-3.4 s, one G pad 4.7 N then the QACC blow-up); c4 (wg 0.24, 1.5 N) closed
without gripping (G pad forces ~0, 0 vertices between; neck under it still 10.3 cm) and diverged later (8.9 s). So a
24 cm gather of the hanging film does not bunch it with these pads either.

**Rig 6 result: X4 NOT shown (0 of 3 in every run); v2 change 2 clamp NOT shown (the lip pinch lets go when the clip slides
on; the one-point neck is 11 cm wide); v4 reach of the new bag poses A / B (shown). NOT ready for L1.** The blocker
for both X4 and the clip is one mechanism: a no-glue hold of the 4 g, 1 mm-radius film that takes ~1 N. The one-layer lip
ridge (any stop 1.4-1.6 mm, pinch 2-3 N, dt 0.001-0.002, one or two gathers) either drapes over one pad (<= 0.2 N) or
wedges; a low hold (n1) and a wide gather of the hanging bag (c3-c5) did not change that. This is a grip-model gap of
the rigkit pinch on this film (the towels it was tuned on have a 2 mm vertex radius), not a policy or aiming problem. Next:
a decision on the film-grip stand-in (e.g. pad faces matched to the film as the
chip_bag_clip jaw stop was, or a sourced lip-region property), then re-run k1 (X4) and bag_clip (v2 change 2).

## Rig 7 (2026-11-22): film grip

2026-11-22, MuJoCo 4.0.1, contact only, task.yaml UNCHANGED. This is the film grip
rig 6 asked for. Scripts: filmpinch.py = the stand-in,
bag_tug.py = bag lift + 1 N tug, bag_drop4.py / bag_clip2.py = rig 6's rigs with `film=1`.

**Why the rigkit pinch drapes.** Its pads are cylinders, and MuJoCo 4.0.1 collides a flex triangle with a cylinder through the
general convex collider. A flat sheet of this film sandwiched between two disc faces is ejected within ~10 steps, even at a
0.05 mm press (sheet_probe.py, 7 of 7 settings). Box pads keep the sheet put. The second cause: contact on 6.6 mg vertices
is mass-scaled, so at sim_dt 0.002 a box face loads only 0.1-0.3 N.

**Film-matched stand-in:**
- pads: box pads (16 x 16 mm faces), min_gap 1.6 mm;
- contact: pad solref 0.002 and the film's own solimp (0.99 0.999 0.001, pad priority 2);
- numerics: sim_dt 0.001 (per-task numerics);
- grasp: the l8 lip point with an 8 cm gather.

**Results:**
- Bag-only lift + 1 N tug: net clamp 2.0 / 2.0 N, then 2.33 / 2.33 N under the tug, slip 0.1 mm (g2). Perturbed start
  (+2 cm, +10 deg): 1.47 N on both pads, slip 0.2 mm (g7). The rigkit l8 pinch loses the lip at 0.25-0.5 N.
- k1 re-run (k1g): the lip held for the whole run, including the clump landing (1.5-1.7 N per pad). X4 is still 0 of 3:
  the 8 cm gather narrows the mouth at the pour to 6-10 cm2 (k1: 39-42 cm2).
- bag_clip (c1g): the lip held while the clip slid on. The 13 cm neck gave no clamp.
- A 7 cm gather wedges or blows up (g8y, k1h).

**Needed:**
- episode.sim_dt 0.001 (with this evidence).
- For X4: re-aim at the new mouth, or an edge pinch that keeps the lip width.
- For v2 change 2: the bimanual neck gather.
- Options (b) hemmed lip and (c) self-contact are not needed for the grip.

## Rig 8 (2026-11-22): in-bag test, re-aim

2026-11-22, MuJoCo 4.0.1, no body, contact only (rig 7's box-pad film pinch, sim_dt 0.001),
task.yaml UNCHANGED, no shared-library edit. Scripts: bag_drop5.py (= rig 7's bag_drop4 + `snaps`,
`aim=front|slot`, `appz`, `Tm`, a per-log-entry dump `<run>_traj.npz` of the bag vertices and clump poses, a `DIVDOF` line
naming the body of a QACC blow-up), inbag_wn.py (in-bag test by winding number + the vertical drop-target metric); runs
r0-r3, s1-s3, s2b, v1, v2, hA, hB.

**New in-bag test (inbag_wn.py), proposed for v2 change 3.** The bag surface = the front panel + the back panel below the
front rim's row (lip excluded), closed by a fan over the mouth loop (front rim + back row jf), triangles oriented outward,
cap orientation from the boundary edges (all 28 mouth edges consistent). A clump centre (body origin + 12 mm along its z)
is inside when the generalized winding number |w| > 0.5. Checked on a synthetic opened bag (inside 1.00, above / below /
beyond the mouth 0.00) and on the hanging bag (a wedge-shaped interior, below). It does not depend on which triangle is
nearest when the film folds (bag_drop3's sd test does).

**What the mouth really is (k1g geometry, winding map at T_m, x -0.31).** With rig 7's 8 cm gather the whole bag hangs from
the pinch as a near-vertical sack: bottom seam on the table at y 0.30, back panel rising to the pinch (y 0.27 at z 0.89,
0.215 at 0.99, overhanging the mouth), front panel in front of it, its rim at y 0.19, z 0.89-0.94, the front panel sloping
+y under the rim. Interior: z 0.93 y 0.21-0.28; z 0.90 0.21-0.29; z 0.85 0.22-0.30; z 0.80 0.25-0.295; z 0.76 0.28-0.295.
So the target a falling clump can use is small: **vertical drop target (columns inside the bag at 3, 8 and 13 cm under
the rim) 3-12 cm2, a 2-3 cm (y) x 3-7 cm (x) patch at (-0.30, 0.28-0.30), right under the back panel's overhang, and it
sways (6.0 / 7.0 / 7.5 s: 10 / 3 / 12 cm2)**. Rig 7's 6-10 cm2 reading was right in effect (mouth_geom's polygon uses the back row jf near the pinch, not the back panel
at the rim's height, so it is only a proxy). k1g's nose (y 0.194) was at the FRONT RIM (y 0.175-0.19): the clumps slid
down the outside of the front panel.

**Re-aim runs (all rig 7 grip settings, gather 8 cm, hold (-0.33, 0.20, 1.00), Ttip 2.5; X4 = winding test).**
| run | aim (nose) | result |
|---|---|---|
| r0 | k1g replica (+ snaps) | identical to k1g; 0/3 |
| r1 | front rim + 1.5 cm in, 3 cm up | clumps out the front; diverged 13.3 s |
| r2 | uyaw 90, rim + 4 cm in, 1.5 cm up, flat entry | scoop on the bag: LIP LOST 10.5 s; 0/3 |
| r3 | rim + 5 cm in, 1 cm up | diverged 8.25 s (entry) |
| s1 / s2 (s2b = s2 + dump) | slot centre (0.5 / 0.6 of rim -> back panel), 5 / 3.5 cm up | 0/3 at every time; the scoop's light touch (0.02-0.3 N) pushes the pocket +y by ~4 cm (winding map 8.0-9.2 s), the clumps fall down the outside of the front panel |
| s3 | 0.75, 3 cm up | diverged 8.28 s (entry) |
| v1 | Tm 7.0, 0.7, 5.5 cm up, slower approach | 0/3; pinch forces jump 1-7 N while the scoop touches the bag |
| v2 | Tm 7.0, 0.9, 3 cm up | diverged 8.5 s, DIVDOF = body L (the pinch carrier yaw dof rig 7 flagged) |
Every entry low enough to reach the 3-12 cm2 target touches the bag; every touch either moves the target, loses the lip, or
blows up the L carrier. Aiming alone does not close X4 with the 8 cm gather.

**But the mouth seen from above, just under the rim, is large.** Columns inside the bag 3 cm under the rim: 84-86 cm2 at
6.0 / 7.5 s (73-77 cm2 if also inside at 6 cm), centroid (-0.31, 0.25), about 7 cm (y 0.21-0.285) x 10 cm (x -0.36..-0.26).
A clump that enters there hits the inside of the sloping front panel and stays in the pocket; the vertical drop target
above counts only columns that miss the panels for 13 cm. So the pour must release the clumps over (-0.31, 0.25) from
above the rim WITHOUT touching the bag. The failed aims either released them at y 0.18-0.22 (the clumps sit 2-5 cm
behind the nose, toward -u, with uyaw 120: they leave over the front rim, s1) or touched the bag (r1-r3, s2, s3, v1, v2).

**Hold position (bag-only, T_end 7.6).** hA, hold (-0.33, 0.12, 0.95): a thinner slanted sack (interior 3-6 cm thick,
y 0.11-0.18 at z 0.90 to 0.16-0.22 at z 0.78), mouth 64-69 cm2 at 3 cm, 46-47 cm2 at 6 cm, vertical drop target 0, pad
1.8-1.9 N: no better than (0.20, 1.00). hB, hold (-0.33, 0.30, 0.95): diverged at 4.85 s (DIVDOF a bag vertex) in the move.

**Pour across the mouth with no bag contact (w1, w2: uyaw 180 = handle to the right, nose -x at x -0.29, y 0.245 / 0.228,
5 / 6 cm above the rim).** Scoop-bag force 0.00-0.01 N throughout (no touch), mouth (3 cm under the rim) 69-80 cm2 centred
(-0.33, 0.23) as the clumps leave at 9.1-9.2 s from (-0.29..-0.32, 0.22-0.26, 0.90-0.96), i.e. over the mouth. They still
end outside (winding 0/3 at every time; box 0/3): each clump touches the film only briefly (clump-bag 0.02-0.3 N, 9.1-9.3 s)
and falls on to the table at y 0.21-0.27 under the sloping front panel; the front rim swings toward the person by 4-8 cm
as it is hit (w1 midF y 0.206 -> 0.124) and the pinch force drops (w1 1.8 / 1.0 -> 0.66 / 1.14 N). The slack front panel
does not catch a 30 g clump.

**Why (w1d = w1 to 9.6 s, logged every 5 ms).** During the release (9.05-9.27 s) clumps 1 and 2 stay in contact with BACK-panel
vertices (closest vertex at 1.05-1.2 ellipsoid radii, i.e. touching through the 1 mm film radius) with winding 0 at every
sample: they slide down the OUTSIDE of the back panel. Near the pinch the gathered back panel forms a ROOF over the mouth
(at x -0.31 it runs from the pinch (y 0.20, z 1.00) through (0.236, 0.987), (0.255, 0.973), (0.265, 0.947); beside the
8 cm ridge, at x -0.23..-0.29 where the clumps are released, it droops lower). The 70-85 cm2 opening lies UNDER that roof
and faces the person; it is not reachable by a pour from above, and an entry from the front (under the roof) touches the
bag (r1-r3, s3, v1, v2: blow-ups, a lost lip, or a pocket pushed away).

**Rig 8 result: X4 NOT shown (0 of 3 in all 13 pour runs: winding test where dumped (s2b, s3, v1, v2,
w1, w2, w1d), box / sd test for r0-r3, s1, s2); v2 change 2 clip NOT attempted (X4 first);
task.yaml unchanged (episode.sim_dt 0.001 still to be set with the k8_lip_bag switch, rig 7 evidence); NOT ready for L1.**
Next: make the back panel lean AWAY from the person at the pour (hold further +y, over or
past the bottom seam, with a slower move than hB's; or turn the squeeze axis so the ridge runs along y and the lip's width
is kept), check with inbag_wn.drop_target (depths 0.03 only, plus a clear column above) BEFORE pouring, then pour with uyaw
180 (no bag contact, handle to the right) one clump at a time as text.md has it.

## Rig 9 (2026-11-22): bag-holder rack

2026-11-22, MuJoCo 4.0.1, no body, contact only, task.yaml / rubric UNCHANGED, no
shared-library edit. Scripts: bag_drop6.py (= rig 8's bag_drop5 + `pdx` / `pdy` pinch offset,
`lift_z`, `pyaw` = pinch-only yaw), mouthscan.py (bag-only mouth metrics from a traj: inside 3 cm under the front rim,
vertical drop target, clear column), rack_drop.py (the step-2 rack rig, below).

**Step 1: one-hand lip pinch (rig 7 box pads, dt 0.001), rig 8's options (a) and (b). Not closed.**
| run | what | result |
|---|---|---|
| hC | (a) hold past the bottom seam (-0.33, 0.42, 0.98), up first (lift_z 0.24), Thold 2.5, bag only | lip held (1.8 N / pad); the bag is dragged with the pinch and hangs VERTICAL (y 0.38-0.49), no lean: mouth 55 cm2 3 cm under the rim but a 15 x 4 cm slot, vertical drop target 23 cm2, no column clear by 2 cm |
| pC1 | hC + 1-clump pour | DIVERGED 2.04 s in the gather (bag vertex), same grip settings as hC: the one-hand grip is numerically marginal |
| pC3 | hC + 3-clump pour, uyaw 180, nose over the slot 5 cm up | scoop-bag <= 0.01 N, clumps leave over the slot: 0/3 inside (winding 0 at every sample), on the table at y 0.45-0.49; diverged 11.4 s |
| hD2 | (b) pinch turned 90 deg (squeeze along y, 2.5 cm gather on the lip edge), bag only | lip held by 1 vertex at 0.1 N / pad; mouth 120 cm2 3 cm under the rim but slanted (drop target 0, clear 3 cm2) |
| pD2 | hD2 + 1-clump pour (uyaw 90, from the person's side) | 0/1: the clump was thrown off the table in the tip |
(hD = hD2 with the bag's own yaw changed by mistake: void.) With the 8 cm gather the hanging bag is a sack whatever the hold;
the edge pinch keeps the width but holds at 0.1 N. Step 1 stopped there.

**Step 2: proposed v2 change 4, the bag stands open on a bag-holder rack (rim folded over two arms).**
rack_drop.py: rack = base 30 x 20 x 1 cm on the table at (-0.33, 0.27) + two horizontal capsule arms (r 4 mm, friction
0.5; posts not modelled) at y 0.22 -+ ya. Start state = the SAME k8_lip_bag (flat rest lengths) placed as an opened
pillow (each panel a circular arc, sagitta 0 at row 8 -> 3.5 cm at the mouth row; rows 0-7 flat on the base; lip folded
down outward; placement strain -7.5..+7.2 % relaxes in the first steps), then the mouth vertices are moved KINEMATICALLY
(setup only, t < T_rel) outward over the arms and down, released (no pin, weld or equality after T_rel) and settled; the
scoop is the X3 rig's capped PD wrench (uyaw 180, nose 1 cm right of the rack centre, 5-6 cm above the arm tops), as
bag_drop5. X4 = rig 8's winding-number test (inbag_wn.py).
| run | rack | result |
|---|---|---|
| k0 | arms 6 cm, 8.1 cm apart, rim 1.5 cm below the arm tops, 7 middle vertices pinned | rim slid back inside at release: bag collapsed (no fold) |
| k1 | the same, rim lowered 8.5 cm | rim stays on both arms (1.5 cm outside after release), bag-arm 0.026 N steady 3.1-4.6 s; inside 3 cm under the rim 76-78 cm2 |
| p1 | k1 + ONE clump per pour (text.md) | **1/1 inside (winding 1.0 from 7.0 s to the end, 12 s)**, scoop-bag 0.00 N throughout; the back rim slid in on the clump's impact (bag partly slumped) |
| p3 | arms 3 cm lower than k1's (slacker inside), rim set 4.5 cm below the arm tops (after release: front rim at the crest, back 1.3 cm below), 3 clumps in one pour | **3/3 inside (winding 1.0 from 7.2 s to the end, 12 s)**, scoop-bag 0.00 N, no divergence; the front rim slid in at the landing |
| r1 | taut-loop rack (arms 2 x 4.8 cm long, the whole 45.8 cm mouth loop moved round both arms, then down) | rim fell inside at release, bag collapsed below the arms (killed at 5 s) |
| p3b | p3 with the aim moved 2 cm in x, 1.5 cm in y | **3/3 inside to the end**, scoop-bag 0.00 N; BOTH rims came off the arms on the landing (bag collapsed round the clumps) |
| p3c | arm tops 11 cm above the base (arm_drop 0.07), rim 12.5 cm down: 3.3 cm below the arm tops after release (bag-arm 0.052 N steady 3.0-6.5 s) + 3 clumps | **3/3 inside to the end**, scoop-bag 0.00 N; front rim slid in on the landing, back rim stayed |
| p1c | p3c rack + ONE clump (text.md) | **1/1 inside to the end**, scoop-bag 0.00 N; BOTH rims stay on the arms (1.5 cm below the tops, bag-arm 0.042 N steady to the end); mouth (inside 3 cm under the front rim) 83 cm2 before, 89 cm2 after the pour |
| q3 | p3c rack, THREE single-clump pours in sequence (clumps 2, 3 put back in the scoop between pours: a rig stand-in for the X3 scoop cycle) | **3/3 inside to the end (entries at 7.0 / 14.5 / 22.0 s, winding 1.0 each to 27 s), scoop-bag 0.00 N throughout, both rims stay on the arms throughout (bag-arm >= 0.018 N), no divergence** |
So X4 is shown on the rack in 6 of 6 runs (p1, p1c, p3, p3b, p3c, q3; winding 1.0 from the landing to the end, no scoop-bag
contact), but the friction-only fold (arm friction 0.5, 1.5-4.5 cm outside) does not survive a three-clump landing on the
side the clumps hit; with ONE clump per pour (p1c, q3: the text's manner) both rims stay on, and three single-clump pours in a row (q3) end
with 3/3 in the open bag. **Not shown:** the closure (lift the bag off the rack, bimanual gather, clip per v2 change 2: c1g's 13 cm neck under one pinch
gave no clamp); a real re-scoop between pours (q3 re-loads the scoop); perturbed starts. **NOT ready for L1**: v2 change 4
is decided first; the closure rig is the next step.

## Rig 10 (2026-11-22): rack builders, closure

2026-11-22, MuJoCo 4.0.1, contact only, no shared-library edit, task.yaml / rubric /
text.md UNCHANGED. v2 change 4 (bag on a bag-holder rack) was ACCEPTED IN PRINCIPLE. Scripts:
closure.py, closure2.py, make_start.py, two reach scripts.

**1. Start state as data + builders (ready for the scene switch).** New file hoigenbench/sim/objects/k9_rack_bag.py (new
builders only; k8_bag.py / a4_flex.py untouched):
- `k9_bag_rack`: static (no joints) base 24 x 20 x 1 cm + two horizontal capsule arms (r 4 mm, 6 cm long, centres 8.1 cm
  apart, axes 11.78 cm above the table = rig 9's p3c / q3 rack), friction 0.5 (E), sizes (E) for a hands-free bag-holder
  rack (Jokari type); posts not modelled. Base narrowed from rig 9's 30 cm to 24 cm so it clears the litter box's left
  wall (x -0.20) by 1 cm at the rack's place (-0.33, 0.22).
- `k9_rack_bag`: the SAME k8_lip_bag mesh / mass / contact / edge parameters, written as explicit vertex bodies with
  named slide joints (flexcomp's equal vertex mass 6.61e-6 kg and box inertia 1.10e-10 reproduced) + raw <flex> +
  <equality><flex>, so the start shape is set by ObjectParts.init_qpos and the edge rest lengths stay the FLAT sheet's
  (cl8_heap_cloth precedent). Refuses a start file whose mesh params differ.
- Start file hoigenbench/sim/objects/data/k9_rack_bag_77a0070f8dd5.npz, made by make_start.py from run s1 (rig 9's
  rack_drop.py bagonly=1, p3c rack: kinematic rim placement until 2.8 s, RELEASED, settled 3.0 s with no pin; the
  scoop never touched the bag). Builder check (make_start.py, bag + rack only, 2 s, no pin): load error 4e-7 m, edge
  length0 = flat (max rel err 5e-5), start strain -0.6..+1.0 %, both rims stay folded over the arms 3.1-3.2 cm below the
  arm tops for 2 s, bag-arm 0.04 N steady, max vertex drift 2.1 cm (free lip edge), qvel <= 0.1 m/s at the end.
- task.yaml snippet for the switch (NOT applied; to be applied after the closure is rigged, then text / rubric / fakes):
  `- {name: bag_rack, type: k9_bag_rack, pos: [-0.33, 0.22, 0.74], params: {kind: bag_rack}}` and
  `- {name: waste_bag, type: k9_rack_bag, pos: [-0.33, 0.365, 0.742], quat: [0.0, -1.0, 0.0, 0.0], params: {size: [0.229, 0.33],
  count: [15, 23], mass: 0.004, radius: 0.001, friction: 0.3, selfcollide: auto, kind: waste_bag, lip: 0.03,
  start: k9_rack_bag_77a0070f8dd5.npz}}` (remove the pending waste_bag), episode.sim_dt 0.001 (rig 7's box-pad film grip).

**2. Closure rig (v2 change 2 on the rack bag): NOT closed.** closure.py / closure2.py start from rig 9's q3 last frame (three
clumps in the bag on the rack, zero velocities; scoop not modelled), rig 7's film box pads (psolref 0.002, solimp
0.99/0.999, priority 2, sim_dt 0.001), the chip_bag_clip task clip + rig 6's lever pinch RC (22 deg open, 40 N).
| run | program | result |
|---|---|---|
| c1, c3 | seam pinches squeezing along y (row 19 / 17) | miss: at the mouth's x-ends the walls run along y, the pads slide along them (c3 lost both, clump 1 out) |
| c2 | seams squeezed along x (thumb inside the corner, fingers outside), lift to z 1.02 + stretch the corners to -+10 cm; palms (G, box 4 x 4 cm, along x) gather to gmin 0.02 at 4 N | lift-off works (both hands 3-7 N, folded rim off the arms, bag 4 cm off the base, wn 1.0 x3); palms DIVERGED at 5.4 s (kN wedge at gap 1.5 cm) |
| c4 / c7 | c2 with gmin 0.045, 2.5 N; L re-grips the gathered neck (along y) above the palms; palms + R open | gather to 4.5 cm OK (palms 0.4-1.7 N); R's inside pad hooks the corner on release and drags the bag up 8 cm (c7: also straight up first), L loses the neck |
| c8 | c7 resequenced: R lets go while the palms still hold, then L re-grips, then the palms open; clip slid on under L | R released cleanly (0 N from 6.3 s); L holds 1-8 N; the clip closed on the neck's edge: jaw-film 3.0 N, 5 vertices between (11.0 s), then slipped off under its own weight in 0.25 s: the neck under L is 12.5 cm wide at the clip's height (80 mm-tall jaw spans z 0.91-0.99) |
| c9 / c10 | taller palms (6 cm), gmin 0.03 / 0.045 | c9 diverged at 5.4 s; c10: the bigger palm plates drag the film on withdrawal (4 N, bag on the arm 3 N), L lost the neck |
| e1 / e2 | c8 + the left neck pinch turned 170 deg about z (twist) after the palms let go (e2: corner pinches 3 N) | e1: neck still 11.9 cm wide at the clip height; clip closed on its edge, 4.5 N on 4 vertices, slipped off in 0.5 s; L still touches the bag after opening (2.3 / 1.1 N); e2 diverged 5.5 s (gather with 3 N corner pinches) |
| d1 / d2 | closure2: left FIST (along x, aperture 16 cm, gmin 4.5 cm) under the corners, R and L let go, clip from ABOVE (tips down, jaw width along x, clamp along y) on the gathered top | d1 diverged at 7.9 s (fist 2 cm under the corner pads); d2: R released, the fist holds (~1 N/pad) but L's inside pad drags the bag up 6 cm; the gathered top above the fist is 11 x 10 cm (not a band), the clip closed to its stop with film only on its outside (jaw-film 0.8-2.3 N, 0 vertices between); after opening, fist and L still touch the bag (1.4-2.7 N) |
Shown: lift-off + stretch from the rack (x-squeeze seam pinch, 6 runs), bimanual palm gather to 4.5 cm with no divergence
(c4, c7, c8), a hand-over sequence that releases a corner without dragging (c8: release while the palms hold), a clip
clamp on film (c8, 3.0 N, transient). **Blockers:** (a) the 80 x 60 mm clip needs the neck <= ~5.5 cm wide and <= ~2.5 cm
thick over its 8 cm jaw height; the gather holds only under the pads and the neck fans out to 11-12.5 cm 2-5 cm away
(c8, d2); (b) opened box pads with film draped over them (a thumb inside a corner, a large palm plate) drag the bag on
withdrawal (c4, c7, c10, d2): skin friction 1.0 on draped film, no fingertip taper.
Next: a taller gather (a fist holding >= 8 cm of neck, the clip slid on inside the gathered band) once the
release drag is fixed, or fold the gathered neck over before clipping, or amend v2 change 2 to a narrower closure (twist
tie / bread-bag tab clip; the clip's 80 mm jaw height is the mismatch) by a CHOICE (a 170 deg twist, e1, did not help); release pads only with the film slack (bag
resting) and withdraw along the squeeze axis before lifting (c8's order for every release).
In the task scene the right corner at the full stretch (xs 0.10, pads to x -0.202) touches the litter box's left wall
(x -0.20, roof z 1.036): use xs <= 0.08 (d2 ran 0.08) or a smaller stretch.

**3. v4 reach of the new poses** (two reach scripts, taskcheck's solver, current body, task furniture): seam_L A,
seam_R B, lift_L / lift_R B, corner pinches at the gather B / B, neck_L (left pinch on the neck) A, clip_R (right lever
pinch at the clip) B, clip approach B, neck_L lowered A; palm_L B; **palm_R C (trunk_free) in all three orientations**
(fingers up / forward / down): the right palm at x -0.30, y 0.22, z 0.97 is far left of the body. The palms gather
needs a different right-hand role (e.g. the left fist of closure2, whose poses are the A/B ones above) or the rack nearer
the midline (blocked by the litter box at x -0.20).
**NOT ready for L1**: the closure (v2 change 2) is not rigged; scene switch prepared (builders + start file + snippet),
not applied.

## Rig 11 (2026-11-22): clip slip-off

2026-11-22, MuJoCo 4.0.1, contact only, no shared-library edit, task.yaml / rubric /
text.md UNCHANGED (rig 10's scene snippet is still NOT applied: the closure is not fully rigged). Scripts:
closure3.py = rig 10's closure.py + keys `hz` / `qstop` (clip stop), `hang`, `cdz` (clip height), `laway` /
`laway2` (L's withdrawal), `lover` (L re-grips from above), `save_t` / `load` (checkpoint just before the clip approach:
runs/h0_state.npz, so a clip trial costs ~2 min), `diag` (per-20-ms clip contact data, pad / film geometry); dg.sh, show.py.

**1. Cause of the clip slipping off (contact data, runs i1, i2, g1, k2; rig 10's c8 / e1 re-read).**
- The film never gets INTO the jaw. At rig 10's clip place (4.5 cm under L's pinch) the neck is 12.5 cm wide and 7.2 cm thick
  (y 0.184-0.256), the open jaw's mouth is 25 mm at the tips: the jaws plough the fan ahead of them. Every vertex between
  the jaws sits 51-65 mm from the pivot (the jaw is 5-65 mm), also when the clip is pushed 3 cm further in (i2: still
  59-64 mm). On closing, those tip vertices are squeezed out over the tip edge (9 -> 5 -> 1 in 0.1 s).
- One clamped vertex is a pivot: after the right hand lets go the 12 g clip turns about it (clip axis from vertical to
  45-90 deg in 0.1 s, i1 / i2) and slides off, although 2.4 N on that vertex would carry 0.12 N by friction.
- The jaw stop is not the cause: a wider stop loses the clamp (g1, stop 2.6 deg: jaw-film 0.16 -> 0 N; k2, 1.5 deg: 1 N on
  10 tip vertices, slips off in 0.9 s). The chip_bag_clip clip UNCHANGED (stop 0.393 deg) is the one that clamps.
  (f1 / f2, a parallel-jaw variant with the hinge raised 1.6 mm: void, the changed model re-rolled the marginal seam lift
  and L lost its seam at 3.3 s. The rig is deterministic for an identical model, g0 = c8 to 7 s, but any model change
  re-rolls the lift.)
- Hanging the neck 6 cm higher (g2) narrows it only to 10.0 x 5.3 cm: the 33 cm bag stays slack on the base.

**2. Fix for the clamp: put the clip BESIDE the neck pinch, at the pinch's height** (`cdz=0.053 xin=0.014`: jaw centre at the
pinch height z 1.00, tips 5 mm short of L's pads; the film is thin in y only where L flattens it). From the checkpoint:
| run | what | result |
|---|---|---|
| j1 / j2 | clip at / 2.3 cm under the pinch height, tips INTO L's pads (xin -0.02) | 20-40 vertices in the open jaw (27-65 mm deep), but the jaw closes on L's pads (j2 stuck at 17.6 deg; j1 pushed out, 2 vertices, fell) |
| k1 / k3 | tips 5 mm short of the pads, unchanged clip | **clip clamps 3 vertices (51-56 mm, two of them 31 mm apart across the jaw) at 3.3-3.6 N, steady for 2.5 s after the right hand lets go (11.14-13.6 s), clip hangs on the neck tilted 45 deg; jaw line at the bag's top 1.5 cm (rest y 0.315-0.33), all three clumps below it, winding 1.0 x3** |
| k2 | the same, stop 1.5 deg | 1 N, slips off |
So the film model CAN hold this clip: no CHOICE for a narrower closure is filed.

**3. Still open: letting go with the left hand (rig 10's blocker (b)).** After the clip holds, L opens (gap 4 cm) and must
leave. In every direction tried the opened front pad takes film with it and the clip is pulled off or the hand keeps
touching the bag:
| run | L after the clip holds | result |
|---|---|---|
| k3 | lower 3 cm, open, away -y 6 / +z 8 cm (rig 10's) | film lifted with the pad (zmax 0.98 -> 1.05, FL 0.9 N), clip off at 14.1 s |
| m1 / q2 | away -x 8 / 15 cm | m1: **clip keeps 1.41-1.45 N on 1 vertex for the 1.5 s window, clumps below the jaw line, but L's pad still carries film (0.18-0.2 N, film dragged 4 cm)**: hands NOT off; q2 (15 cm): film dragged 10 cm, clip off |
| m2, n1, n2 | away +z; up-left along the contact normal; n2 with open gap 2 cm | film carried up 7-8 cm (FL 1.0-1.1 N), clip off (n2: 1.3 N on 1 vertex, both pads carry film) |
| p1, p2, q1 | no lowering before opening | worse: the open pad lifts the whole bag (zmin 0.79, FL 1.3-1.7 N) |
| r1 | lower 3 cm, open, away -y 8 / -z 5 cm (down and out) | **clip keeps 2.75 N on 2 vertices to the end (1.3 s)**; the pad rests on the film (0.48 N), not off |
| s1 / s2 | r1 then a second leg -y 10 cm / -y 8 +z 6 cm | the pad drags the bag (FL 1.5-1.9 N, bag bottom lifted 2 cm), clip off |
Pad geometry at the opening (m3, p1 `diag`): film vertices lie on BOTH faces of the opened front pad at pad height and wrap
round its +x / bottom edges (contacts 0.05-0.5 N on the +x face and the bottom corner). The pad is enclosed by film on
several sides (moving down pushes film down, r1 0.48 N; moving up, -x or -y carries it and the pull grows to 1.3-1.9 N as
the film tightens round the pad: a self-locking wrap at skin friction 1.0 on a 4 g film). Likely origin (NOT verified):
L re-gripped the neck by sliding 4 cm along the gathered mouth with its pads open, so one pad went inside the mouth /
under the folded-over rim. **Region identified (w1, `diag` PADREG at the opening):** all 10 film vertices within 2 cm of the
front pad are BACK-panel vertices; rest y 0.27-0.285 lie on the pad's inner face (+y), the lip / top rows (rest y 0.30-0.33)
on its outer face (-y), all 4-19 mm below the pad centre: the back panel's top 3-4.5 cm (the cuff that was folded over the
rack arm) is folded over the front pad, a pocket open only DOWNWARD; no front-panel vertex is near. So the pinch sits in
the rim cuff: the exit is down out of the cuff (r1's direction), or the cuff must be unfolded / the pinch placed below it.
A re-grip from above (`lover=0.05`: L rises out of the mouth, crosses, comes down astride the gathered top; u1, and u2 with a
7 cm open gap) did not fix it: the neck under L changes (12.5-14.8 cm wide at the pinch height, the clip target computed
for the old neck closes on 0-2 vertices) and after opening the BACK pad carries film (u1 2.6 N, zmax 1.09; u2 0.7 N).

**4. State.** Shown (new): the cause of the slip-off; the unchanged task clip clamping the gathered neck at 3.3-3.6 N on 3
vertices with the right hand off for 2.5 s (k1 / k3), all clumps below the jaw line; 1.4 N (m1) / 2.75 N (r1) kept for the
whole window after the left hand opened, but with the left pad still touching film (0.2 / 0.5 N). **Not shown: both hands
off for 1 s with the clip >= 1 N (the condition for v2 change 2).** Also not done: v4 reach of the new clip pose (clip 5.3 cm
higher than rig 10's clip_R = B) and of L's withdrawal. **NOT ready for L1.** Scene switch: still prepared, not applied
(apply_scene.py = rig 10's snippet + the unchanged chip_bag_clip clip at on_table [-0.14, 0.04],
sim_dt 0.001; NOT run, clip place not reach-checked).
Next: (i) keep the front pad out of the pocket: L's neck pinch from OUTSIDE both walls and outside the folded
rim (unfold / pull the rim up first, or re-grip below the rim's free edge, >= 5 cm under the top), then open by <= 1 cm and
leave along -y; (ii) or hand over: the RIGHT hand, after releasing the levers, holds the clipped neck (a pinch on the
clip's plates / the film right under it) while L leaves, then lets go where no film wraps it; (iii) more clamped vertices:
tips 5 mm from the pads is the limit with 16 mm pads; a pinch with the pads' long side vertical (4 x 1.6 cm) would flatten
the neck over the jaw's 8 cm width (filmpinch box pads are square: needs an opt-in size key). Use the checkpoint
(`save_t=1` writes <run>_state.npz at the neck measurement; `load=`): a clip / release trial costs 2 min, a full run 4.5.
Do not change the model before the checkpoint (any change re-rolls the seam lift; f1 / f2).

## Rig 12 (2026-11-22): hand-over

2026-11-22, MuJoCo 4.0.1, contact only, no shared-library edit, rubric / text.md
UNCHANGED. Scripts: closure4.py = rig 11's closure3.py + keys `rhold` / `hgrip` / `rlow` (right-hand
hold on the clip levers), `lopen` (L opens part-way), `reseat` / `regrip` (push the clip further on after L opens), `t_law`; run.sh,
s2.sh, sum.sh, a reach script, apply_scene.py. All trials but e1 / e2 start from rig 11's checkpoint (8.65 s, just before the
clip approach), so everything before it is rig 11's k1 run unchanged.

**1. Letting go with the left hand: hand-over to the right hand (rig 11's option (ii) + "leave straight down").**
After the right hand lets the levers close (unchanged clip beside the neck pinch at pinch height, tips 5 mm short of L's
pads, as rig 11's k1), it does NOT let go: it keeps a light pinch on the clip's levers (pads opened to the closed-lever span
minus 2 mm: 3.2 N per pad measured, which takes ~1 N off the 4.4 N clamp) and so holds the clip and the neck up. L then opens
(4 cm), leaves 5 cm straight DOWN (out of the rim cuff) and then away; the right hand lowers the clip 4 cm, opens fully and
retreats (+x 7 / +z 3 cm). The clipped neck then sinks onto the slack bag (clip rest height z 0.78).
| run | L's leave after opening (right hand holding the clip) | hands-off window (1.55 s) |
|---|---|---|
| **l2** | **down 5 cm, then -x 10 cm** | **both hands 0.00 N (pads-film, pads-clip); jaw-film 1.32-1.34 N on 1 vertex, steady; clumps 3/3 below the jaw line, winding 1.0 x3** |
| **a2** | **down 5 / -y 1.5 cm, then -y 10 / +z 2 cm** | **both hands 0.00 N; jaw-film 1.49-1.50 N on 1 vertex, steady; clumps 3/3 below the jaw line, winding 1.0 x3** |
| a1 | down 4 cm, then -y 10 cm | clip off (0.03 N), L's pad on film 0.31 N |
| b2 | down 6 / -y 1 cm in 0.9 s, then as a2 | clip off at 13.6 s |
| f1 | down 4 / -y 2 cm, then as a2 | clip off at 13.2 s |
| c1 | up 5 cm, then -y | film lifted (2.3 N), clip keeps 0.2 N |
| c2 | -x 6 cm, then -y | clip off, pad on film 0.86 N |
| b1 / f3 | a2 with the hold at 0.7 / 3.0 N per pad (nominal) | clip lost while closing (b1: L's pads take 5-6 N; f3: 0.07 N) |
| d1 / d2 | L opens only 1 cm, leaves -x / up | pads still carry film (0.4-2.4 N), clip off |
**The closure condition (both hands off >= 1 s, clip on the film >= 1 N) is met in two runs (l2, a2) with different leave paths.
It is THIN and parameter-sensitive: 1 clamped vertex at 1.3-1.5 N (the clamp is 2 vertices at 4.4 N before L opens; L's
opening stroke tugs both pads at 1.7 N and leaves 1-2), and the 9 other variants below fail.** Deterministic: h2 (a2 with the no-op `clipfric`) repeats a2 to 3 digits.

**2. Why the clamp stays thin (new evidence).** The bag film collides with a 1 mm radius (2 mm per layer); the clip's
jaw stop (0.393 deg, the chip_bag_clip stand-in for 6 x 40 um) leaves 0.45 mm at the tips, so a gathered neck is squeezed
out as the jaw closes and only 1-3 vertices stay, held in soft-contact penetration.
- Re-seat (after L opens, squeeze the levers again and push the clip 2.5 cm further on BETWEEN L's opened pads, close):
  15-21 vertices in the open jaw; unchanged stop (g1, g2): 0-2 left after closing. The jaw going in also strips the film
  off L's front pad (0.0 N afterwards).
- Re-seat with a wider stop (i1: 2.0 deg = 2.3 mm at the tips, about one film collision layer; i2: 3.0 deg, 3.5 cm): 15-18
  vertices STAY between the jaws at 2.2-2.4 N (i1) / 4.3 N (i2) after closing, but that hold is weak (the stop carries
  the spring): L's back pad leaving at 0.3-0.7 N pulls them out (k1, k2 down then -x; j1 up: back pad carries 2.4-3 N; j2
  -x: 0.5 N on 2 vertices, pad on film 0.8 N). The film on L's BACK pad hangs over its top (leaving up lifts it).
- A lower neck pinch with the clip above it (e1 / e2, zl_off 0.05 / 0.04, full runs): the film above the pinch flops over
  (zmax 0.985 with the pinch at 0.97), nothing for the jaw to take. `clipfric` has no effect (a4_hinged props are already
  friction 1.0).
- Re-seat with a 1.0 deg stop (m1, l2's leave): 23 vertices at closing, 5 at 5-6 N after it, then L's front pad (1.6 N) pulls them out.
Not tried: a smaller film collision radius; ridged jaws (geometry).

**3. v4 reach (a reach script, taskcheck's solver, current body, task furniture).** Right-hand lever
pinch at the clip: approach / in place (-0.221, 0.213, 1.00) / lowered 4 cm / retreat: all B (trunk_free). Left hand: neck
pinch A, down 5 cm A, away -x 10 cm B. The clip's table place on_table [-0.14, 0.04] (lever pinch from above): A. (Seams,
lift, palms, corners: rig 10's reach scripts, unchanged poses.) The clip's place is clear of the litter-box
flap's swing (flap x +-0.088, clip x -0.18..-0.10) and of the scoop (0.26, 0.10).

**4. Scene switch APPLIED** (apply_scene.py = rig 11's): bag_rack (k9_bag_rack) + waste_bag (k9_rack_bag, start data
hoigenbench/sim/objects/data/k9_rack_bag_77a0070f8dd5.npz) + clip (the chip_bag_clip clip unchanged, on_table [-0.14, 0.04],
yaw 90) replace the pending_objects note; sim_dt 0.002 -> 0.001. version / status / rubric.py untouched (v2 changes
2-5 are implemented with the switch). `hgb taskcheck scoop_litter --write-rest --starts`: READY: scene builds,
audit OK, 6 objects rest still (3 s), null 0.00, synthetic success 98.04, 13/13 exploits, 16/16 starts build and rest still, 17 rubric
tests pass; rest_log rewritten.

## Rig 13 (2026-11-22): lipped clip

2026-11-22, MuJoCo 4.0.1, contact only, no shared-library edit, rubric / text.md
UNCHANGED. Answers the L1 review's finding (one rim vertex clamped; chip_bag_clip's clamp rule needs >= 4).
Scripts: closure5.py = rig 12's closure4.py + key `lip` (lip height; `lipw`, `lipx`), logs of
front / back panel vertices between the jaws, rim spread, neck cover; batch.sh + v.txt / x.txt (variants), tab.sh (table),
s2.sh, a reach script, apply_lip.py, throat.py (ring areas: NOT a usable closure measure, crumpled rings cancel).
All runs start from rig 11's checkpoint (8.65 s), so everything before the clip is rig 11's k1 run unchanged; 2.5 min each.

**1. Cause and fix: the clip's jaws were two flat plates; they now carry gripping lips (a model fix of the clip, sourced).**
The film's vertices weigh ~6 mg, so MuJoCo's soft contact cannot carry the clip's ~10 N: flat jaws closing to 0.45 mm
squeeze every 2 mm thick film layer out toward the tips (rig 12), and flat jaws stopped wider hold nothing (control v11: flat,
stop 3.925 deg, re-seat 4.5 cm: 0 vertices; v12: flat, stop 0.393 deg: 0 vertices). Real spring bag clips do not grip with
flat plates: the jaw end carries ribs / teeth and the bag sits in the mouth behind them (US 6,925,689 "Spring clip", bag-clip
embodiment: jaw end transversely enlarged, ribs round its periphery enhance gripping; US 5,473,796: gripper teeth as crosswise
ridges hold the bag in the jaws' mouth; US 2003/0233740: spaced ridges or teeth; read from search excerpts, not full texts).
Model: a 2 mm high, 3 mm deep box rib across the tip of each jaw (x 62-65 mm, the full 80 mm width), jaw stop 3.925 deg =
lips 0.45 mm apart (the chip_bag_clip film gap, now at the lips), a 2.7-4.4 mm hollow behind the lips. Spring, masses, levers
unchanged. The lips hold the gathered film by FORM (a bead of film behind the lips), not by penetration force.
Lip height: 1.5 mm (v9) loses the film (2 vertices), 2.5 mm (v10, x7) holds 10-13, 3 mm (b1) 3 at 0.3 N; 2 mm is used.

**2. Motion (rig 12's hand-over + rig 12's re-seat, now the working path).** The right hand slides the open clip on beside L's
neck pinch (tips 5 mm short of L's pads) and lets it close but keeps a LIGHT pinch on the levers (`hgrip=0.7`: 4.7 N on both
pads together); L opens 4 cm; the right hand squeezes the levers again, pushes the clip 4.5 cm further onto the neck between
L's opened fingers and lets it close (keeping the light hold); L leaves 5 cm down and 10 cm to -x; the right hand lowers
the clip 4 cm, lets go and retreats. The clipped neck sinks onto the slack bag (clip rest z 0.77-0.78).

**3. Results in the hands-off window (1.55 s, minima over the window; clamp = chip_bag_clip's clamp rule: >= 4 vertices between the
jaws AND jaw-film >= 1 N; in every run of the table: clumps 3/3 below the jaw line, winding 1.0 x3; no run diverged).**
Light hold (`hgrip` 0.4-0.7), 2 mm lips, re-seat 4-5 cm: **8 of 9 pass everything; 9 of 9 clamp with BOTH panels in the jaw.**
| run | variant | vertices between the jaws (front / back panel) | jaw-film N | hands N |
|---|---|---|---|---|
| **x2** | L leaves down 6 cm, then -x 10 cm | **25 (8 / 17)** | **2.77** | 0.00 |
| v7 | down 5, -x 10 | 15 (2 / 13) | 5.83 | 0.00 |
| x1 | down 4, -x 10 | 21 (3 / 18) | 3.05 | 0.00 |
| x4 | UP 6.5 cm, then -y 12 | 18 (1 / 17) | 6.76 | 0.00 |
| x10 | down 5, then diagonal -x 7 / -y 7 | 14 (2 / 12) | 3.90 | 0.00 |
| x5 | hold 0.4 | 12 (2 / 11) | 2.21 | 0.00 |
| x8 | re-seat 4 cm | 29 (3 / 27) | 2.36 | 0.00 |
| x9 | re-seat 5 cm | 20 (1 / 20) | 4.00 | 0.00 |
| x3 (fail) | down 5 / -y 1.5, then -y 10 / +z 2 | 16 (1 / 15) at 2.94 N: clamp holds | 2.94 | L's back pad rests on the film, 1.22 N |
Firmer hold (`hgrip` 1.0-3.0: the right hand's pads keep film on L's front pad at 2-3.5 N after the re-seat, so L's leave
tugs the neck): 11 runs with 2 mm lips (a1, a2, b2, v1-v6, v8, x6): the film STAYS in the jaw in 10 of 11 (5-18 vertices,
both panels in 9) but jaw-film falls to 0.4-2.2 N: 3 pass (a2, b2, v8), 5 fail on jaw-film < 1 N (0.39-0.91 N; v5 also has
its jaw line under the clumps), 3 on a hand still touching (a1 with 3 vertices, v1, x6). All 24 lipped runs (any lip height
/ hold): 13 pass, 16 clamp. So the light hold is part of the method.

**4. Is the mouth CLOSED? Honest reading.** The clip (jaw 6 cm deep, 8 cm wide) clamps BOTH panels of the neck, 4-10 cm
under the rim (rim vertices 4.2-10.2 cm from the clip in x2), across most of the neck's width: in the jaw's 8 cm band,
134 film vertices lie inside the tips and 32 beyond them, up to 2.7 cm past the tips (x2; 1.2-5.0 cm over the nine runs).
So the neck is pinched shut over 6 cm and a 1-5 cm fold of slack film stays outside the tips: closed against the clumps
(they lie 20+ cm below, winding 1.0), NOT a seal. The rim above the clip is gathered, not flat: rim vertices at most
3.5-6.1 cm from their centroid (median 2.3-4.2 cm; rig 12: 5.6-8.3 cm), front rim to the nearest back rim vertex at most
1.8-4.9 cm. A tighter neck needs a tighter gather before the checkpoint (palms to < 4.5 cm diverged in rig 10).

**5. v4 reach (a reach script, taskcheck's solver, current body).** New poses: right-hand lever pinch at
the re-seated clip (-0.266, 0.213, 1.00), lowered 4 cm, retreat: all B (trunk_free). Rig 12's poses re-run unchanged: clip
approach / place / lowered / retreat B, neck pinch A, down A, away B, clip pick-up from the table (top) A.

**6. Scene: the clip in tasks/scoop_litter/task.yaml now has the lips** (apply_lip.py):
base part `lip_lo`, moving part `lip_up`, hinge range_deg [3.925, 25], constants.lip. The clip is no longer the
chip_bag_clip clip unchanged (that task is untouched). `hgb taskcheck scoop_litter --write-rest --starts`: READY: scene builds, audit OK, 6 objects rest still, null 0.00, synthetic success 98.04, 13/13 exploits, 16/16 starts rest, reach as rig 12, 17 rubric tests pass; rest_log rewritten.

**7. Notes for the rubric.** (a) v2 change 2's clamp can now be chip_bag_clip's full clamp rule (N_IN 4, 1 N, jaws not held open): x2 has 25 vertices at
2.8 N. (b) The fake `clip_on_open_rim` needs the both-panels condition: proposed as v2 change 6.
(c) The jaw-open test (chip_bag_clip's Q_PASS) must sit above the new stop: the closed clip rests at 3.9 deg (4.0-4.5 deg seen
with film). (d) Re-run of the evidence: `batch.sh x.txt` (10 runs, 2 at a
time, env pool), then `tab.sh x1 x2 ...`; pass keys in the json: `max_hand_off` 0,
`min_jaw_film_off` >= 1, `min_between_off` >= 4, `min_nF_off` / `min_nB_off` >= 1. v7.out / v8.out were truncated by a
duplicate batch (the json files are complete). (e) Not rigged (as before): the clip's pick-up from the table (reach A only).
