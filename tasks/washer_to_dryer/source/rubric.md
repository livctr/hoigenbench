# Rubric: move wet clothes from the washer to the dryer (ADL-070, task washer_to_dryer), pending_physics

2026-11-14. Source row: tasks/adl_library.csv ADL-070 ("Open both doors, move all the clothes from the
washer to the dryer, close the dryer door, and leave the washer door ajar." Success: "All clothes in the dryer; dryer
door latched; washer empty."). Text ../text.md, code ../rubric.py, fakes ../fakes.py (the planned garments grafted onto
the real rest frame), tests tests/test_rubric_washer_to_dryer.py, feasibility.md. 100 = Motion 25 + Contact 30 +
Manipulation 45.

## 0. Primitives

Logged: objects `laundry_washer_door`, `laundry_dryer_door` (handles); the built garments `garment_0..3` (task v3,
cl8_heap_cloth: vertices extra/garment_<k>_verts; their object frame is a corner vertex, not read); entities `laundry`
(machines), the doors' handles and leaves, the garments (the flex maps to the entity of its name), `floor`; extra/*_q
(not trusted), extra/stance_*. Derived: door angles from the handles' poses (CHOICE 1); `in_drum(g, unit)` = centroid
(mean of the vertices) inside the drum box and >= 90 % of the vertices inside it (CHOICE 2); `moved_by_hand(g)` = a
hand on the garment within 0.5 s of it leaving the washer drum.

| ID | Event | Definition |
|---|---|---|
| E1 | Washer door open | >= 55 deg (v2); a body contact when it moved |
| E2 | Dryer door open | >= 55 deg (v2); a body contact when it moved |
| E3 | First garment in the dryer | a garment moved by hand rests (untouched) in the dryer drum 0.3 s |
| E4 | All garments in the dryer | every garment so |
| E5 | Dryer door latched | after E4: <= 1 deg with every garment inside, 0.3 s |
| E6 | Arms hang again | after E5 |

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order | fraction of E1<E3, E2<E3, E3<=E4, E4<E5, E5<E6 |
| M2 | 8 | Standing and balanced | x p. whole-body block |
| M3 | 3 | Person-like time | ramp(onset -> E5; 30 -> 60 s) |
| M4 | 2 | Direct reach | path ratio of the right hand to its first door, 1.6 -> 2.5 |
| M5 | 2 | Arm hangs again | gate E5 |
| M6 | 6 | Plausible motion | x p |
| C1 | 7 | Garments taken with the fingers | fraction of garments moved by hand with a finger (not only the palm) on them |
| C2 | 5 | Person-like door forces | gate E1. ramp(peak body force on the doors; 50 -> 120 N) |
| C3 | 6 | Doors by their handles | mean over the 2 openings: handle >= 50 % -> 1, the door -> 0.5 |
| C4 | 6 | Only hands / forearms touch things | x p. hands: doors, garments, machine tops; forearms: garments, machine tops; feet: floor |
| C5 | 6 | No leaning on the machines | gate E1. ramp(peak body force on the machines; 40 -> 150 N) |
| X1 | 20 | **All clothes in the dryer** (end) | 20 x fraction of garments in the dryer drum at the last frame; 0 if the stance was lost |
| X2 | 10 | **Dryer door latched** (end) | gate E2. <= 1 deg at the end |
| X3 | 5 | **Washer empty** (end) | gate E3. no garment in the washer drum |
| X4 | 5 | Washer door left ajar | gate E1. >= 5 deg at the end |
| X5 | 5 | No garment dropped on the floor | gate E3 |

Gating and fakes (tests): doing nothing 0; `dryer_door_opens_by_itself` loses E2 / X2; `a_garment_left_in_the_washer`
never reaches E4 and loses X3; `dropped_on_the_floor` loses X5; `swept_by_the_forearm` never counts that garment
(E4); `dryer_left_open` loses X2; `washer_closed` loses only X4; `fell` loses M2 / X1; leaning on a machine loses C5;
`hanging_out_of_the_dryer` (20 % of one garment's vertices over the door lip) never reaches E4 / E5.

Thresholds: doors 55 deg (v2; was 80) / 3 deg moved / 1 deg latched / 5 deg ajar, 90 % vertices, 0.3 s holds, time 30-60 s, lean
40-150 N: chosen; door forces 50-120 N derived (latch 25 N, laundry_pair.py) / chosen; the whole-body block as elsewhere.
Scene numbers: laundry_pair.py (estimates).

Assumptions (= text.md): 1. doors >= 55 deg by the person (v2); 2. every garment moved by hand into the dryer (tossing the
last bit counts); 3. dryer latched; 4. washer door not latched; 5. manner; 6. balance, arms hang again.

Feasibility: pending (cloth; the drum's back needs a lean). Every item unpassed.

## Changes after review (2026-11-14)

- **CHOICE WD-2 (rule (c)).** *Old:* a garment counted as moved by hand only if a hand touched it around its
  FIRST exit from the washer. *New:* around its LAST exit, or a hand on it on some frame while it was outside both
  drums (dragged out by another garment, then carried by hand, counts).
- **CHOICE WD-3 (s.14 hole 8).** *Old:* X2 (dryer latched, 10) gated on E2; C5 gated on E1. *New:* X2 gated on
  E2 + E3 and scaled by the fraction of garments moved into the dryer; C5 gated on E3. Fake `doors_only_nothing_moved`
  (was 40.7): no E3, X2 = C5 = X3 = 0.
- **CHOICE WD-4 (s.14 hole 2).** *Old:* C2 = the summed magnitudes of body forces on both doors. *New:* the
  larger of the two doors' peak NET body force (0.1 s mean), as C4 in the dishwasher tasks.
- **CLOSED (2026-11-15), see feasibility.md 1b: heels y -0.30, laundry gap 0.22; handles and portholes A for the near hand, door sweep clears the torso by >= 58 mm.** Previously **OPEN, reach (not fixed; stated):** from heels y -0.62 every required contact is C / D on the sphere
  screen (handles 0.70 / 0.78 m, portholes 0.72 / 0.86 m, the drum floor 1.10-1.24 m) and the text's RIGHT hand unloads
  the washer on the far side. Moving the heels to y -0.30 makes the handles and the near porthole A (0.54-0.55 m) but
  puts the body in the doors' swing: the outer-hinged doors' free edges (hinges x -+0.573, y -0.05, handle radius 0.39 m)
  pass x -0.17 to -0.24, y -0.20 to -0.33 at 20-40 deg, where the torso and the left arm are. Candidate
  fix: heels y -0.30 with the machines 0.10 m further apart each (free edges then clear the arm by ~4 cm; the near
  porthole ~0.58 m, B) and the near hand unloading the washer (text below), then a door-sweep check and --starts. The
  drum floor stays C / D (trunk flexion to 0.9 m and 0.5 m deep: the standing body's low reach) at any stance.
  Text changed now: either hand takes the garments (the left is nearer the washer) and may pass them to the right.
- taskcheck --no-sim READY: 9/9 exploits, 14 tests, success 98.8 (scene unchanged; no --starts needed).

## Changes after review (2026-11-22)
- **Task v2 (2026-11-22; rule (a) infeasible for the body at the fixed stance + (c) the
  chosen 80 deg; the mirror of load_washer's door change).** *Old:* E1 / E2 need each door >= 80 deg. *New:* >= 55 deg.
  Evidence (v4 ReachChecker, standing feet (0, -0.30), same laundry_pair as load_washer): washer side = load_washer's; dryer
  side (R hand, mirror; rig 1's reachR, reachL2): handle wrist A to 35 deg (45: 23.8 mm
  short), free-edge closing grip A (trunk) at 45-57 deg, 58 deg 9.8 mm short, 65 deg 26.5 mm short; door rig dd2
  (rig 1's wd_door.py, rig-only force-capped fingers, no glue; re-run identical): hook through the
  25 N latch to 35.5 deg, palm to 56.1 deg, held, fingertips round the free edge shut + latched, nothing touching.
  Fakes: success opens both doors to 58 deg (was 100); new exploit `doors_half_open` (45 deg: no E1 / E2). Task v2.
- **Wiring to the built garments (2026-11-22; task v3; NOT a rule change, no CHOICE).** Task v3 builds
  the garments as cl8_heap_cloth, so the planned signals are gone (the `garment_<k>` frame is now a corner vertex;
  extra/garment_<k>_in_<unit> is not logged). rubric.py: `present()` keys on extra/garment_<k>_verts; `in_drum()` takes
  the centroid and the in-box fraction from the vertices (CHOICE 2 as written: centroid in the box AND >= 90 %);
  contacts read the entity `garment_<k>` (flex name, sim/contacts.py; the rest log has garment-laundry records). Rules and
  thresholds unchanged. fakes.py: no graft (the rest log carries the garments); each garment's vertices follow its
  scripted frame rigidly; the dryer goal = the washer heap shifted by the drum-to-drum offset; new exploit
  `hanging_out_of_the_dryer`. Success fake 98.8 (as before the wiring), 11/11 exploits, 16 tests;
  taskcheck --qa --starts READY. Rig 2's item (5)
  ("rests 0.3 s" from vertex speeds) was NOT added: E3 stays "inside and untouched for 0.3 s" as written; a speed gate
  would be a new threshold (a CHOICE with evidence). No stored task runs to re-score (taskcheck start runs only).
