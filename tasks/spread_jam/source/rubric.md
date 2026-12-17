# Rubric: spread jam on bread (ADL-010, task spread_jam), PENDING PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-010 ("Open the drawer and take out the butter
knife, unscrew the jam lid, scoop jam with the knife, and spread it across the bread." Success: "Jam covers most of the
bread's top surface; bread stays on the plate."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests:
tests/test_rubric_spread_jam.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. Written against the planned jam (adhesive particles, MuJoCo
4.0.1) and the planned threaded lid; the drawer, knife, plate, bread and a rigid jar are in the 3.14 scene.

## 0. Primitives

**Logged**: link poses; objects `drawer`, `knife`, `plate`, `bread`, `jar`, (planned) `jar_lid`; entities incl. the
drawer's `drawer` (bar pull), `drawer_drawer` (box), `drawer_mount`; `extra/drawer_q` (m); the computed jam film's
ledger `extra/jar_jam_*` (load_ml, film_ml, spill_ml, jar_ml, picked_ml, cover, balance_ml; k8_paste.JamFilmHook,
task v2; it replaced the planned `particles`).

**Derived** (task v2): `on_blade` = extra/jar_jam_load_ml, the jam (mL) on the knife's blade; `coverage` =
extra/jar_jam_cover, the share of the bread's top area holding film >= the thin layer (FSANZ 4 g a slice, 0.227 mm;
CHOICE 2; jam on the blade is never film: SJ-Q1; film comes only from the blade's load: SJ-Q2, by construction in the
hook, plus a ledger guard: a frame whose film exceeds picked - load - spill counts 0); `lid_off` = the lid >= 2 cm above the jar's top or off its footprint, not touching the jar;
`spread frames` = knife-bread contact after E5.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the table top |
| E2 | Drawer opened | the drawer reaches >= 10 cm out with a hand on it within 0.5 s (CHOICE 1) |
| E3 | Knife taken out | after E2: knife held, >= 2 cm above the drawer's top, off the drawer |
| E4 | Lid off | `lid_off` begins with a hand on the lid within 0.5 s (CHOICE 3) |
| E5 | Jam scooped | after E3 and E4: >= 1.07 mL on the blade (task v2; was 4 particles x 0.268 mL), knife held, above the jar's top |
| E6 | Jam spread | after E5: coverage >= 60 % of the top area (task v2) |
| E7 | Hands home, knife down | after E6: both wrists home, no hand on the knife |

## 1. Motion (25)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 5 | order | fraction of E1<E2<E3<E5, E4<E5, E5<E6<E7 (6) |
| M2 | 2 | stays seated | x p |
| M3 | 3 | person-like time | ramp(R onset -> E7; 30 s -> 60 s) |
| M4 | 5 | plausible motion | x p. kit plausibility (drawer, knife, plate, bread, jar) |
| M5 | 2 | "reaches to the drawer" | kit path ratio, R, onset -> E2 |
| M6 | 3 | "several back-and-forth strokes" | gated on spreading. ramp(strokes >= 2 cm; 4 -> 1) |
| M7 | 3 | "both hands return to the lap" | Gate E6. binary E7 |
| M8 | 2 | the bread held still while spread | gated on spreading. ramp(bread travel; 2 -> 6 cm) |

## 2. Contact (30)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| C1 | 6 | the knife held by its handle | ramp(share of hand-knife contacts on the handle half; 90 % -> 50 %) |
| C2 | 5 | the other hand holds the jar while the lid is turned | ramp(share of lid-turning frames with the other hand on the jar; 70 % -> 30 %) |
| C3 | 6 | only the hands touch the table things | x p. kit allowed contacts |
| C4 | 4 | the drawer pulled by its handle | binary: a hand on the bar pull at E2 |
| C5 | 4 | person-like spreading pressure | gated. band(median blade-bread force; 0.2 / 0.5-5 / 12 N) |
| C6 | 5 | the bread not crushed | gated. ramp(peak force on the bread; 10 -> 25 N) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| X1 | 4 | drawer opened | binary E2 |
| X2 | 5 | knife taken out | binary E3 |
| X3 | 6 | lid unscrewed and off | binary E4 |
| X4 | 6 | jam scooped with the knife | binary E5 |
| X5 | 16 | **success**: jam covers most of the top | ramp(coverage at the end; 60 % -> 30 %), only after E5 (jam from the jar on the knife) |
| X6 | 6 | **success**: bread on the plate | Gate E5. last frame: resting on the plate, centre within the 10.5 cm well |
| X7 | 2 | jam not spilled | Gate E5. ramp(spill_ml / picked_ml at the end; 5 % -> 25 %) (task v2; was particles on the table / floor) |

## 4. Gating and anti-exploit

- Do-nothing 0; hygiene x p; M6 / M8 / C5 / C6 gated on spreading, X6 / X7 on E5 (an untouched bread lies on the plate).
- **Mechanism re-checks**: the drawer's logged slide counts only with a hand on it at the opening (fake
  `drawer_opens_by_itself`); the lid only with a hand on it when it leaves the jar; coverage only for jam scooped by
  the knife first (fake `jam_appears_on_bread`: particles on the bread with no scoop earn no X5).
- Chains: X5 / X6 are end states; the drawer, knife, lid and scoop items stand alone.
- Manner fakes lose only their item: `one_stroke` (M6), `bread_crushed` (C6), `jar_not_held` (C2), `knife_by_its_blade`
  (C1), `drawer_pushed_by_front` (C4), `slow` (M3).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Drawer open | 10 cm | chosen | the knife lies 16 cm behind the front |
| Knife clear / lid off | 2 cm / 2 cm or off the footprint | chosen | |
| Scoop | >= 4 particles | estimate | ~1 g at 0.27 mL per particle (planned) |
| Cells / height | 5 x 5 / 8 mm | chosen | |
| Coverage | 60 % full, 0 at 30 % | chosen | "most of the top surface" |
| Strokes | 4 full, 0 at 1; >= 2 cm | chosen | "several" |
| Spread force | 0.2 / 0.5-5 / 12 N | chosen | |
| Bread force cap | 10 N full, 0 at 25 N | chosen | stands in for tearing (rigid slab) |
| Bread travel | 2 -> 6 cm | chosen | |
| Handle share / steady share | 90 % / 70 % | chosen | |
| Spill | 5 % -> 25 % | chosen | |
| Time band | 30 s full, 0 at 60 s | estimate / chosen | no timed study found |
| Jam (planned material) | yield stress 7-190 Pa / 590-970 Pa; 1.35 g/mL; 20 g a serving | V | Peinado et al. 2012 Table 2 (Herschel-Bulkley, strawberry spreads); Thermo Fisher application note V-272 (raspberry jam in the jar); USDA FoodData Central (1 tbsp = 20 g): sources.md section 2 |

## 6. Assumptions (= text.md "Ambiguities and readings")

1. Knife out = held and clear of the drawer. 2. CHOICE 3: lid off by a hand; where it goes is free. 3. Scoop = >= 4
particles on the blade, lifted. 4. CHOICE 2: coverage of 5 x 5 cells, 60 % full; only jam scooped with the knife.
5. Strokes >= 4. 6. Bread stays on the plate (end) and still (during). 7. Right hand works, left steadies (manner).
8. Hands home, knife put down. CHOICE 1: the drawer only by a hand.

## 7. Lessons and fakes

Reach first (source/reach.yaml: all A / B; the drawer moved right of the plate so the plate's 258 mm rim clears it,
the jar to (-0.19, 0.20) where the right palm on the lid is class B and the jar clears the rim at every start;
the bread sits on the plate's top disc at 0.764 m: the first placement, inside the rim, exploded the settle);
events gated on their actions; manner separate; 8 + 8 starts (the jar moves +-2 cm). 13 fakes.

### CHOICE SJ-Q1 (2026-11-16; AUTHORING 14 hole 22; L0 task)

- Old: coverage counted every jam particle within 8 mm above the bread's top, including those still on the knife's
  blade. The knife laid flat on a bare part of the bread with jam on its blade (blade + particle < 8 mm) added a row of
  cells: a half spread (48 %) and the loaded knife laid down at the end scored 100 (E6, E7, X5 full).
- New: a particle on the blade (the `on_blade` test: on its top face, inside its outline, knife frame) never covers a
  cell. Jam under the blade while spreading lies below the blade's top face and still counts.
- Fake `half_spread_knife_on_bread` (coverage 0.5, then on the last 2 s the knife on a bare row with 20 particles on its
  blade): 100.00 -> 82.22 (= the half spread). Success and the other fakes unchanged.

### CHOICE SJ-Q2 (2026-11-16; AUTHORING 14 hole 23; L0 task)

- Old: once E5 fired (>= 4 particles scooped onto the blade), coverage counted every jam particle on the bread, though
  X5's note says "counts only jam scooped from the jar with the knife". Jam tipped out of the jar or pushed by a finger
  counted: a 20 % spread plus 27 jar particles on the bread scored 100.
- New: a particle covers a cell only from the first frame it rested on the knife's blade onward (`via_knife`).
- Fake `thin_smear_jar_jam` (coverage 0.2, then 30 never-scooped particles on the bread on the last 5 s):
  100.00 -> 72.62 (= `thin_smear`). Success and the other fakes unchanged.

### Task v2: the computed jam film (2026-11-21; rule (a))

- Old: E5 / E6 / X5 / X7 read jam particles (`particles`, on_blade / via_knife / coverage on 5 x 5 cells). The scene
  now builds the jam as the computed jam film (task.yaml jar `k8_jam_film_jar`): no particles exist, so E5 / E6 / X5 / X7 could not fire for any body. With the
  particle jam the best coverage was 24 % (8 mm grains cannot smear): infeasible by the material, not the person.
- New (thresholds unchanged; only the readings move to the logged ledger): E5 = load_ml >= 1.07 mL (the old 4 x
  0.268 mL) with the knife held above the jar's top; coverage = cover (area share with film >= thin_m); COVER_FULL 60 %
  / COVER_ZERO 30 % unchanged; X5 only after E5 (unchanged); a frame whose film exceeds the jam lifted on the knife and
  not still on it or spilled (film_ml > picked_ml - load_ml - spill_ml + 0.01 mL) counts 0 (SJ-Q2 on the ledger; never
  true in a hook log: re-dips only return jam to the jar); X7 = spill_ml / picked_ml, 5 % -> 25 % unchanged.
- Fakes on the ledger (load 5 mL at the scoop, cover rising to `coverage`, film = cover x 0.75 x the regular layer,
  spill 0): success 100.00; thin_smear 72.62; jam_appears_on_bread (cover 0.8, nothing ever on the blade) 41.09, no
  E5 / E6; half_spread_knife_on_bread (cover 0.5, then the knife laid on the bread with 5.4 mL on its blade) 83.29, no
  E6; thin_smear_jar_jam (cover 0.2, then 8 mL of jar jam on the bread that never rode the knife) 72.62, no E6.
  Tests 19/19.
- Review evidence: the rig re-run identical (c3 cover 76.0 %, dips 4.17 / 3.78 mL; n1 no dip 0;
  c4 pressed never slid 0 with 4.04 mL on the blade; n3 the handle dipped 0); further negatives: h1 the loaded blade
  stroked 6 mm above the bread (no contact) 0, f1 the loaded face up (unloaded face on the bread, 1.4 N) 0; ledger guard
  margin >= 0 at every logged frame of every run.
- Known limit: under the sourced law the spill cannot fire for this blade (the heap profile caps a face's mean layer
  at <= 2/3 sqrt(2 a hy) = 11.3 mm < a = 14.3 mm, and h_slide >= a at any tilt), so X7 (2 pts) is full whenever E5
  fires; a knocked-over jar keeps its jam (the hook does not model it).

## 8. Feasibility status

pending_physics: no jam and no thread exist yet, so E4 (in the 3.14 scene the lid is fused to the rigid jar), E5, E6
and X5 cannot be passed by anything until the planned models land. The adhesive-particle jam is a modelling decision
(the adhesion rule allows a constant, sourced adhesive patch; a cohesive particle paste is an alternative): its parameters
must be fitted so that a knife can carry ~20 g and leave it on bread, then checked against the rheology numbers.
