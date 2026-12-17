# Feasibility: spread_jam (ADL-010), pending_physics

2026-11-14. MuJoCo 3.14, body v3, seated at drink_water's table (support friction on).

## 1. Built on 3.14 vs planned

| part | 3.14 | numbers |
|---|---|---|
| utensil drawer (desktop unit, 0.20 m tall, 6 N to start opening) | built | fixtures.py drawer (Jain et al. 2010, V) |
| butter knife (31 g) | built, in the drawer box | catalog table_knife (YCB) |
| dinner plate | built | catalog dinner_plate (YCB); its top is a 258 mm disc at 24 mm |
| bread slice (rigid stand-in, 27.3 g) | built, on the plate | catalog.d/A4.yaml bread_slice_rigid (Cook's Country 121 x 108 x 12.7 mm, USDA 27.3 g; V) |
| jam jar | built as a closed rigid jar (lid fused) | catalog jam_jar_halfpint (Ball half-pint, 0.45 kg) |
| **hollow jar + threaded lid** | **planned** | drink_water's thread mechanism with wide-mouth geometry (70 mm two-piece lid, ~1.25 turns, estimate) |
| **jam** | **planned** | adhesive particles on MuJoCo 4.0.1 (geom adhesion needs a margin = gap band to deliver its pull-off); ~60 particles of r 4 mm in the jar (~16 mL); the adhesion rule: a constant, sourced adhesive property, not in the action vector; parameters to be fitted to yield stress 7-970 Pa |

taskcheck: the scene builds, the audit is OK, all 5 objects rest.
A first placement put the bread inside the plate's rim disc and the plate against the drawer's front: the settle
threw the bread 1.6 m up; moved (bread on the disc at 0.764 m, drawer at x 0.40, jar at (-0.19, 0.20)).

## 2. Reach (source/reach.yaml)

drawer_pull B, drawer_pull_open A, knife_in_drawer A, jar_steady (L) A, lid_turn (R palm) B, scoop_in_jar A,
spread_on_bread A, with the jar at (-0.19, 0.20). At (-0.20, 0.25) the right palm on the lid was class C; at
(-0.17, 0.25) the jar overlapped the plate's rim on 4 perturbed starts (taskcheck --starts); the starts' range is
+-2 cm so that the jar clears the plate at every start.

## 3. Physics notes

- The drawer slide and the knife riding in its box are rigid-body physics already validated by
  utensils_in_drawer.
- The planned jam has to stick to the blade under its own weight (20 g on a 25 cm2 blade face ~ 80 Pa, inside the
  sourced yield-stress range) yet be wiped off by the bread: an adhesion strength between knife and jam lower than
  between bread and jam would do it; that asymmetry is a modelling choice to document when the model is built.
- Cost: ~60 particles plus the scene: small.

## 4. Items no body can pass yet

All (pending_physics); E4, E5, E6, X3-X5 also need the planned lid and jam.

## Particle jam rig (2026-11-21)

MuJoCo 4.0.1, the task's own builders (rigkit.build_parts from task.yaml), the task's physics; rig-only stand-in hands
(force-capped skin pads on servoed carriers), no body, no weld or hook on any object except thread.py's thread.

**Built** (hoigenbench/sim/objects/e6_jam.py, every number labelled in its docstring):
- `e6_jam_jar`: hollow glass jar (catalog 62 x 88 mm body, 4 mm wall), a 69 mm thread finish (neck ring) and the 70 mm,
  20 g lid `jar_lid` on thread.py's generic thread (6 TPI, 1.25 turns, GPI-70 seat torque 2.37 N m / running 0.20 N m,
  estimates); a rigid jam bed to 66 mm and 60 jam particles (r 4 mm, 1.35 g/mL, 0.36 g each,
  21.7 g = about one 20 g serving), entity `jam`, log `particles`. Frictional, condim 6, NO adhesion. Mixing (equal
  priority, max rule): jam-jam sliding 0.3 / rolling 0.0001 (the pile flows round a dipping blade), jam-steel 0.5 /
  rolling 4 mm (holds on a blade tilted <= 27 deg), jam-crumb 1.0 / rolling 4 mm (the bread scrapes it off the blade).
- `e6_particle_prop`: grasp_object unchanged + conaffinity bit 2 (knife, plate, bread meet the jam) + a friction
  override (knife "0.5 0.005 0.004", bread "1 0.01 0.004"; rolling acts only in the jam's condim-6 contacts).
- taskcheck: READY (audit OK, 6 objects rest, reach all A/B, 15/15
  exploits); after the final friction / bed edits: READY again, and READY with --starts (16/16 starts
  build, audit clean, rest).

| interaction | rig result | verdict |
|---|---|---|
| E4 lid off (lid_rig.json) | jar steadied by 2 pads at 40 N; lid gripped by 3 pads at 30 N; 5 strokes of 110 deg with regrips; breakaway 2.56 N m, running 0.29 N m; thread released after 450 deg (1.25 turns) at 7.7 s; rubric lid_off true at 10.1 s after a 4 cm lift; jar yaw 0.0 deg, travel 0.02 mm, no jam out | **shown** |
| E4 control (lid_rig_grip15.json) | 3 pads at 15 N (1.6 N m < 2.37): 0 deg turned | contact-driven |
| E5 scoop (scoop_t6 / spread_t11) | knife pinched on its handle (2 pads, 4 N); tip dipped at 40 deg to 5 mm above the bed, swept 14 mm to the far side while flattening to 22 deg (the near rim allows no flatter blade at that depth), lifted straight out, levelled to 6 deg: **4 particles on the blade above the jar for ~3 s** (max 5-6) | shown, at the threshold (SCOOP_N 4) |
| scoop variants | jam-jam rolling 4 mm: the packed layer jammed, the tip stopped on top (scoop_t3, 0-1 particle); steel 0.7: 4 (max 6); r 3 mm x 100: 2-5 at 2x cost (8.3-8.8 vs 3.6-4.7 ms/step); sideways shovel with roll: lost on the lift (face tilt > 27 deg); a second dip at the same spot: 1-2 | |
| transfer to the bread (spread_t11) | blade lowered flat, rolled about its low edge to 40 deg, drawn 12 mm away: 4 of 4 left the blade; blade-bread force 0.4-0.8 N (C5 band 0.5-5 N); bread travel 0.0 mm; no spill | **shown** |
| E6 / X5 coverage >= 60 % | 2 cycles: 8 % (spread_t11); 3 cycles (dips alternated): 10 scooped, 6 on the bread, 12 % (3 cells; the proposed disc reading 16 %; spread_t12, all deposits at the bread's -x end: the rig's target list wasted every 2nd event, the jam rides on the blade's tip) | **NOT shown** |
| E2 / E3 drawer, knife out | not re-rigged here (utensils_in_drawer validated the same drawer fixture and knife) | cited |
| X6 bread on plate | bread travel 0.0 mm under 0.4-1.8 N blade forces | shown |

**Why coverage fails (the blocker for L1).** Each frictional particle covers at most one of the 25 cells, so 60 %
needs >= 15 particles on 15 different cells. Without cohesion a dip lifts a single layer on the 20 mm blade (4-6
particles, ~1.5-2 g, where a person lifts ~10 g of jam), and a deposit lands in 1-2 cells; at the measured 4 %
per cycle, 60 % needs >= 8 dip-and-deposit cycles. Real jam (yield stress 7-970 Pa) is cohesive and spreads to a
~1.1 mm film (one 20 g serving over the 121 x 108 mm slice [D]); the stand-in cannot split or smear.
Options (none implemented):
1. A disc reading: coverage counts a cell when the film disc a particle stands for
   (0.268 mL at 1.13 mm = r 8.7 mm [D]) overlaps it.
2. Jam-jam cohesion as a constant, sourced material property. The audit's adhesion rule (a patch
   < 90 % of an object's footprint) forbids adhesion on whole particles, so this needs a rule change.
3. Many more dips (>= 8), or more and smaller particles (cost 2x, yield not better in one try).

## Film-reading rig (2026-11-21): path (b) "calibrated film reading" tried, NOT reachable yet

The particle jam rig's spread rig, extended (per-dip spots `dips`,
deposit `spots` + roll `pulse`, a spreading phase, an npz trajectory log), with offline readings from the
logged particle / knife / bread poses. Knife carried by the
rig's force-capped carrier + 4 N skin pads (contact only); no hook on the jam or the bread.

**Proposed reading (path b), computed offline.** Union area, on a 1 mm raster of the bread's top, of one disc per
counted particle (today's rules: 8 mm band, inside the top, not on the blade, via the knife). Calibration: a person's
regular layer covers the slice (FSANZ 2011 "Spreads added to bread measures program": jam thin 4 g (2-7), regular 8 g
(3-15), thick 15 g (10-19), n 36; search snippet, the table page itself did not load: U) and is laid in N person dips
(per-dip load NOT found: searched; N = 1-3 assumed); the stand-in lifts n = 5 particles per dip (rig 4-6), so one
particle = A_top / (N n) of film (N 3: r 16.7 mm, N 2: 20.4 mm, N 1: 28.8 mm); mass and film thickness cancel (8 g at
1.35 g/mL over 13068 mm2 = 0.45 mm). Variant "smear": the disc counts only after the blade's underside passed over the
particle (centre under the blade outline, 0-11 mm below its bottom face), else the particle's own 4 mm footprint.

| run (3 dips each) | on bread | today | film N3 smear / no | N2 smear / no | N1 smear / no | strokes, force |
|---|---|---|---|---|---|---|
| t1a: 1 deposit per dip, sideways strokes (roll 12 deg, cap 3 N) | 6 before strokes, 0 after | 12 % -> 0 | 10 / 24 % before | 14 / 33 % | 25 / 59 % | the first stroke pushed all 6 off the bread (y +64-78 mm, onto the plate) |
| t1b: 2 pulse deposits per dip (40 deg for 0.12 s), sideways strokes | 7 (5 cells) before, 0 after | 20 % -> 0 | 3 / 35 % before | 3 / 47 % | 3 / 73 % | all pushed off |
| **t2a: pulse deposits + along-blade strokes (pitch +-6 deg, cap 1.5 N, 5 lanes)** | **7 kept** | **20 %** | **22 / 32 %** | **30 / 43 %** | **50 / 70 %** | M6 6 strokes, blade-bread median 0.43 N, max 3.5 N, bread 5.0 mm, spill 0 |
| t2b: as t2a, dips 2-3 deeper (-2 mm) | 3 | 8 % | | | | worse scoops |

Fakes (film N3 / N2, smear | no-smear): ideal 55 / 63 | 83 / 86 %; one_stroke 8 / 8 | 83 / 86 %;
half_spread_knife_on_bread 24 / 30 | 52 / 55 %; thin_smear_jar_jam 2 / 2 | 23 / 26 %; corner5 (5 particles at interior
cell corners, never stroked) 2 / 2 | 33 / 46 %; corner4 2 / 2 | 27 / 40 %; corner5 then stroked 27 / 37 %. N1 no-smear
lets corner5 pass (67 %): only N >= 2 discriminates; the smear variant would also change one_stroke's expectation
(it loses E6) and needs wider strokes in the ideal fake.

**Findings.** (1) Sideways strokes with the blade on the bread always push the frictional particles: passing under
the raised edge needs roll >= 24 deg (20 mm blade, 8 mm particle), but the underside then pushes the particle
forward (hold needs tan(slope) below ~1/3 with steel 0.5 / crumb 1.0, i.e. <= ~18 deg). Strokes along the blade with
a 6 deg pitch press them in place (t2a kept 7 of 7): use s_mode=axis. (2) Pulse deposits spread a dip over 2 spots
(7 particles in 5 cells). (3) The binding limit is the delivered jam: 10 particles lifted in 3 dips (dip 1: 3-4,
dips 2-3: 1-3; 3 fall back into the jar on the carry), 7 delivered = 2.5 g where a regular layer is 8 g. At N 2-3 the
rig reads 22-43 %, far from 60 %; reachability needs >= 10-12 delivered, well-separated particles (N 2). No rubric
change written (not reachable). Next: dip yield (other dip x, a deeper particle layer = scene change, steel 0.7 gave
max 6 in the particle jam rig) or path (a) cohesion (a policy decision, pending).

## Adhesion rig (2026-11-21): sourced jam adhesion (audit rule 3p) + jam-face-down deposit; NOT reachable yet

Rig: the film-reading rig's contact-only setup with the knife
in a capped carrier + 4 N skin pads, plus `dep=flip`: over the bread the blade rolls 180 deg so the scooped jam faces
down, is pressed between blade and crumb under a 1.5 N z cap and wiped along the blade toward the handle, then rolls
back). No hook, weld or glue on the jam, knife or bread.

**Material (now in task.yaml, opt-in builder params of e6_jam_jar).** Variant B (bitmask-selective, never on skin):
cohesion 9.55 mN = 190 Pa x pi (4 mm)^2 [Peinado 2012 T2 max; jar jam 590-970 Pa, Thermo V-272: the stand-in stays
less sticky than jam] and surface 19.1 mN = 2 x cohesion [S: Derjaguin approximation, a sphere on a flat pulls twice as
hard as two equal spheres (F = 2 pi R* W, R* = R vs R/2; same factor for capillary bridges, 4 pi gamma R vs 2 pi gamma R),
Israelachvili 2011 ch. 11]. A bread-only "crumb" kind is DROPPED (no source): crumb vs steel stays the existing
friction 1.0 vs 0.5 [C] (wall slip of pastes on smooth walls, Barnes 1995, qualitative). 120 particles over a bed
lowered from 66 to 54 mm (three free layers; [C]). Audit rule 3p: checked with taskcheck. Cost 10-10.8 ms/step
(60 frictional particles: 3.5-4.4).

| run | change | delivered per dip | on bread | today | film8g* | notes |
|---|---|---|---|---|---|---|
| t1 | 60 particles, adhesion, flip | 5, 0, 0 | 5 | 12 % | | dips 2-3 load nothing |
| t2 | 120 / bed 54, old tip depth | 11, then jar tipped | 13 | 20 % | | invalid (spill 27): tip_dz must follow the bed |
| v1, v2 | 1 dip, 2-3 partial presses (roll 205 / pitch 8-4-0) | all at the 1st press | 8, 12 | 12, 16 % | | the load is ONE cohesive clump |
| v3, v4 | 1 dip, 100 mm wipe (pitch 8 / 4) | 9, 10 | | 16 % | | no trail: all within 24 mm of the press |
| v5, v6 | + sideways strokes (roll 12 / 30) | | 0, 5 | 0, 8 % | | the clump is pushed whole (off / to the edge) |
| **f1** | 3 dips y 0 / +12 / -12 mm, axis strokes | **9, 3, 0** | **12 (4.3 g)** | **20 %** | 20 % | spill 0, bread 1.0 mm, blade-bread median 0.36 N |
| f2 | sideways shovel scoop | 2, 0, 1 | 3 | 12 % | 11 % | worse |
| **g1** | dips 2-3 6 mm deeper | **9, 1, 1** | **11** | **24 %** | 22 % | spill 0, bread 0.05 mm |
| g2 | dips 2-3 same spot, -8 / -14 mm | 9, 5, then spill | 14 | 24 % | 23 % | invalid (spill 32) |

*film8g: offline, union area of one disc per counted particle on a 1 mm raster, disc = A_top x m_p / 8 g (FSANZ
regular layer; r 13.7 mm). Not a rubric reading; shown only as a placement-insensitive cross-check.

**Findings.** (1) With the sourced adhesion and a deeper free layer, dip 1 now delivers 9 particles (3.3 g) every run
(frictional: 3-4; a slump deposit with adhesion: 0-1), by contact only; the crumb's friction keeps the jam when
the face-down blade slides off it. (2) A dip's load is one cohesive clump: every press puts all of it in one
~25 x 25 mm patch (1-4 of the 25 cells); partial presses and long wipes do not split it, sideways strokes push the
whole clump, along-blade strokes leave it in place. Discrete 8 mm particles cannot smear. (3) Dips 2-3 load 0-5
(the first dip's hole; deeper dips meet the bed or tip the jar). (4) Best today's reading 24 % (g1). Even with three
9-particle dips, three patches reach at most ~12 cells (48 %), and only with patches on cell corners: today's reading
(60 %) is NOT reachable in 1-3 dips with this material; film8g 20-23 %, ~60 % would need ~27 particles in three
separate patches (not shown). No CHOICE written (path b needs reachability evidence).

**Next.** (a) Dip 2-3 yield (fresh spots: x offsets toward the near wall, a re-levelling pass, tip depth
from the live jam surface). (b) Smearing needs a material that splits: a computed jam film on the bread (plant state
from blade-jam / blade-bread contact) is the likely route to a person-like 60 % in 1-3
dips; or (c) path (b) with the mass-calibrated film once (a) delivers ~27 particles in three patches.

## Computed jam film (2026-11-21): E5 / E6 / X5 SHOWN on the model; ready for L1 review

Scene change (documented ADL adaptation; the computed jam film): task.yaml's jar is
`k8_jam_film_jar` (hoigenbench/sim/objects/k8_paste.py): e6_jam's glass jar, thread and lid unchanged, the jam a computed
179 mL volume (JamFilmHook: dip -> blade load -> bread film, yield-stress spill law, volume conserved, read-only, no
contact).
Rig: the adhesion rig's contact-only stand-in ( carrier + 2 skin pads pinching the handle at 6 N;
the task's builders; every hook's before_step / after_step run as in the env).

| run | program | dip loads (mL) | cover end | 5x5 cells >= 1/2 | film / spill (mL) | blade-bread med / max (N) | knife-jar max | bread travel |
|---|---|---|---|---|---|---|---|---|
| **c3** | 2 dips (th_in 40, tip 22 mm under the surface, drag 20 mm flattening to 34 deg, lift, level), each: roll 176 (loaded face down), tip-down 8 deg, 2 lanes x 2 sideways strokes (90 mm) | 4.17, 3.78 | **76.0 %** | 84 % | 4.51 / 0 | 0.80 / 2.2 | 2.8 N | 0.01 mm |
| c5 | 1 dip, 4 lanes | 4.17 | 57.4 % | 60 % | 3.40 / 0 | 0.81 | 2.8 N | 0.01 mm |
| n1 | no dip, same strokes | 0 | 0 | 0 | 0 / 0 | | | |
| c4 | 2 dips, pressed at every lane, never slid | 4.17, 4.04 | **0** | 0 | 0 / 0 | 0.69 | | |
| n3 | the handle end dipped | 0 | 0 | 0 | 0 / 0 | | | |

Conservation: balance_ml 0 to round-off in every run; pinch never lost (slip <= 6.3 mm); no divergence; 0.29-0.62 ms/step.
Findings: (1) the dip geometry is bounded by the jar's near rim: at 26 deg and 20 mm depth the blade levers on the rim
(13-21 N); 34 deg / 22 mm loads 4.2 mL at 2.8 N. (2) Upside down the 8 mm handle sits 6 mm below the blade's face: spread
tip-down (handle up), as people do. (3) A per-step slide criterion let pinch jitter print the blade's footprint (n2b: 18 %
without strokes); the law now needs a >= 1 mm slide since the last transfer (c4: 0).
E4 lid: the thread / lid are e6_jam's, unchanged; the lid rig re-run on the film jar: breakaway 2.57 N m, running 0.32 N m, released after 450 deg at 9.4 s, rubric lid_off from 10.8 s, jar yaw 0.0 deg / travel 0.02 mm.
taskcheck (--write-rest --starts): audit OK (hook:allowed 3), 6 objects rest,
null 0, 16/16 starts, reach A/B; success / exploits / rubric tests FAIL until the task v2 rubric change (the rubric read particles).
Next: the task v2 rubric change (rubric + fakes + tests), re-run c3 / c4 / n1 / n3; then an L3 reference is plausible.
