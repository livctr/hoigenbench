# Rubric: fold a towel (ADL-017, task fold_towel), draft, status pending_physics

2026-11-14. Source row: tasks/adl_library.csv ADL-017 ("Take the towel from the basket, lay it
flat on the bed, fold it in half lengthwise and then in thirds, and leave it on the bed." Success: "Towel folded into a
neat rectangle about 1/6 of its flat size."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests:
tests/test_rubric_fold_towel.py. Cloth measures: ../cloth_measures.py (to become hoigenbench/taskkit/cloth.py).

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the drink_water / tv_remote split).

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; contacts (entities: body links, `towel` = the flex, `table`, `chair`,
`floor`); `extra/towel_verts` (T, V, 3): every vertex of the towel.
Contact rules as tv_remote (body > 0.5 N, objects / furniture > 0.01 N; episodes cleaned).

**Scene constants**: table top z_T and polygon; towel `grid` [24, 15] (vertex k = ix * 15 + iy), `rest_size`
[0.46, 0.28] m, landmarks c00 / c10 / c01 / c11 (near-left, near-right, far-left, far-right in the towel's own
material frame).

**Derived signals** (cloth_measures.py; evaluated every 0.25 s and at the last frame)
- *footprint*: the towel's triangles rasterised on the table plane (1 cm cells); per cell the number of triangles
  covering its centre = the number of layers (a flat towel 1, folded in half 2, half + thirds 6). Ratio = footprint
  area / flat area (L W).
- *min rectangle*: minimum-area bounding rectangle of the footprint: sides (long, short); rectangularity = area / its
  area (crumpled heap ~0.65, a fold ~1).
- *long-edge gap*: mean horizontal distance between vertex pairs (ix, 0) and (ix, ny - 1), the two long edges; ~0
  after a lengthwise fold (and after the thirds that follow it).
- *settled*: every vertex slower than 2 cm/s for 0.5 s.
- *holds(H)*: `pinch` (a thumb link and an index / middle link on the towel, points within 4 cm, normals >= 90 deg
  apart) or `gather` (thumb or palm + >= 2 long fingers on the towel). A palm alone or one dragging finger is not a
  hold.

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | Hands up | a wrist above z_T |
| E2 | Towel held | holds(R) or holds(L) for >= 0.2 s, after E1 |
| E3 | Towel picked up | after E2: >= 50 % of the vertices > 3 cm above z_T while a hand holds it |
| E4 | Laid flat | after E3 (v2) and a later hold: ratio >= 0.85, single layer on >= 85 % of the footprint, every vertex within 2 cm of z_T, settled. v3: vertices within 3 cm of a hand phalanx touching the towel (contact point or link origin) are left out of the 2 cm and stillness tests (the cloth bunched inside a pinch); E4's stillness = every other vertex's velocity averaged over 0.1 s (displacement over 0.1 s) < 2 cm/s for 0.5 s |
| E5 | Folded in half lengthwise | after E4 and a later hold: ratio 0.40-0.60, sides within 25 % of (L, W/2), rectangularity >= 0.85, long-edge gap <= 3 cm, settled |
| E6 | Folded in thirds | after E5 and a later hold: ratio 0.12-0.22, >= 4 layers on >= 70 % of the footprint, rectangularity >= 0.85, sides within 30 % of (L/3, W/2), long-edge gap <= 3 cm, settled |
| E7 | Released | after E6: no hand link on the towel for 0.5 s |
| E8 | Hands home | after E7: both wrists within 5 cm and 30 deg of their t = 0 pose |

Progress p = detected / 8.

## 1. Motion (25)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | fraction of E1<E2, E2<=E3, E2<E4, E4<E5, E5<E6, E6<E7, E7<E8 |
| M2 | 3 | Stays seated | x p. taskkit check_seated (pelvis on the seat >= 98 %, <= 10 cm) |
| M3 | 4 | A person-like time | gate E7. ramp(onset -> E7; 30 s -> 60 s) |
| M4 | 5 | Physically plausible motion | x p. taskkit check_plausibility (joint limits, penetration into towel / table / chair, self-penetration, speed caps) |
| M5 | 3 | A smooth reach to the towel | gate E2. LDLJ of the right wrist onset -> E2, ramp -12 -> -6 (placeholder) |
| M6 | 5 | Both hands "return to their lap" | gate E7. mean of check_home(R), check_home(L): ramp(end distance 5 -> 20 cm), halved if > 30 deg |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 8 | Both hands hold the towel to spread it and for the lengthwise fold | gate E2. 0.5 each: in [E2, E4] and in [E4, E5] both hands hold it together for >= 0.2 s |
| C2 | 8 | "Grasp corners": the folding hands hold the corners being moved | gate E4. 0.5 each fold (E4-E5, E5-E6): some hold has its thumb contact within 6 cm of a towel corner |
| C3 | 6 | Only the hands touch the towel; nothing else is touched | x p. taskkit check_allowed_contacts (seated allowances + hands on towel and table top) ramp 0.1 -> 1.5 s |
| C4 | 4 | Light pressure (smoothing) | gate E2. peak hand force on towel + table, ramp 30 -> 60 N |
| C5 | 4 | The hands let go of the folded towel | gate E6. E7 detected |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | The towel is picked up | E3 detected |
| X2 | 8 | "Lay it flat" | E4 detected |
| X3 | 9 | "Fold it in half lengthwise" | E5 detected |
| X4 | 14 | "Then in thirds": a neat rectangle about 1/6 of its flat size (the success criterion) | E6 detected |
| X5 | 4 | "Leave it on the bed" (table) | gate E6. the towel never touched the floor, ends with every vertex over the table polygon, resting on it (<= 6 cm high), released |
| X6 | 4 | "Neat" | gate E6. at the last frame 0.5 ramp(rectangularity 0.95 -> 0.85) + 0.5 ramp(long-edge gap 1 -> 3 cm) |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test): every outcome needs an event that needs a hold; M2 / M4 / C3 are x p.
- **Every fold event needs the hands**: E4, E5, E6 each require a hold after the previous event, so a towel that
  changes shape with no hand on it (a faked mechanism or a tampered log) earns no outcome (fake `teleport`: 1.75).
- **A hold is a pinch or a handful**, never a palm press or a dragging finger (fake `palm_only`: 1.75).
- **Lengthwise is checked by shape** (sides ~ L x W/2 and the long-edge pairs aligned): a widthwise first fold earns
  no X3 and no X4 (fake `widthwise_first_fold`: 34).
- **A crumpled ball with the right footprint is not a fold**: E6 also needs >= 4 layers over 70 % of the footprint,
  rectangularity >= 0.85 and the long edges aligned (fake `bunched_ball`: no E6, X4 = 0).
- Chains (chosen): X4 is the success criterion and a cliff; X5 / X6 / C5 hang on it. X1 / X2 / X3 stand alone, so a
  run that only spreads and half-folds still earns ~54 (fake `half_only`).
- Manner never gates: one-handed folding loses C1 only (fake `one_hand`: lost {C1}); a hard press loses C4 only; slow
  loses M3 only.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Towel size | 46 x 28 cm (11 x 18 in) | derived | fingertip towel "usually 11 by 18 inches" (towelsupercenter.com fingertip towel guide, V-cit via search summary 2026-11-14; U for the page) |
| Towel areal density / thickness | 450 g/m^2 / 4 mm | derived | terry 318-626 g/m^2, 3.6-6.8 mm at 0.1 kPa (Krasteva & Kandzhikova 2015, JTATM 9(3), Tables 2-3, V) |
| Hold window | 0.2 s | chosen | as drink_water / tv_remote |
| Lifted: 3 cm, 50 % of vertices | | chosen | a towel held up hangs; most of it leaves the table |
| Flat: 85 % area, 85 % single, 2 cm | | chosen | ripples and a turned-under corner are normal; 2 cm = a few terry layers (4 mm each) plus waviness |
| Settled 2 cm/s for 0.5 s | | chosen | a fold judged once the cloth has stopped moving |
| Half band 0.40-0.60, side tolerance 25 % | | chosen | ideal 0.5; widthwise (0.5 x 1.2 aspect) fails the side test |
| Sixth band 0.12-0.22, sides 30 %, >= 4 layers on 70 % | | chosen | ideal 0.167 and 6 layers; rasterised edges read fewer layers; "about 1/6" |
| Rectangularity >= 0.85 | | chosen | synthetic folds read 1.0, a crumpled heap ~0.65 (tests) |
| Long-edge gap <= 3 cm | | chosen | edges "line up" within a finger's width |
| Corner grasp <= 6 cm | | chosen | a pinch at the corner, with 2 cm vertex spacing |
| Pinch gap 4 cm, opposition 90 deg | | chosen | cloth_measures PINCH_GAP_M / PINCH_OPPOSE_DEG |
| Time band | full <= 30 s, 0 at 60 s | chosen | no timed human towel-folding data found; a small towel takes a person ~10-15 s (estimate) |
| Press cap | full <= 30 N, 0 at 60 N | chosen | smoothing needs a few N; drink_water's 20-35 N palm pushes as the upper normal bound |
| Release 0.5 s; home 5 cm / 30 deg | | chosen | as tv_remote |
| LDLJ band -12 -> -6 | | placeholder | taskkit check_smoothness default |

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings": 1 lay flat; 2 lengthwise; 3 in thirds; 4 neat 1/6 rectangle;
5 left on the bed (table); 6 which hands (both; one-handed loses C1 only); 7 grasp (pinch or handful); 8 return.

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility before items | source/feasibility.md: reach of every pinch the text implies (source/reach.yaml); the bath towel's far corners are out of reach, hence adaptation 1 |
| Gate every item on the action it names | fold events need a hold after the previous event; holds are pinch / handful |
| Mechanism state re-checked | the towel's state is read from its vertices, never from a flag; the "teleport" fake shows no state change counts without the hands |
| Chains chosen | only X4's dependants chain; X1-X3 stand alone |
| One start is not a benchmark | source/perturbation.yaml: 8 + 8 crumple seeds and heap positions |
| Speed and effort | M3 time band, C4 force cap |

Fakes (fakes.py, EXPLOITS; all pass): widthwise_first_fold, half_only, palm_only, teleport, bunched_ball,
dropped_on_floor (lost X5 only), one_hand (C1 only), slow (M3 only), no_return (M6, M1 and the x p items), hard_press
(C4 only). Do-nothing 0; synthetic success 100.

## 8. Feasibility status (items nobody can pass yet)

Everything: the scene needs MuJoCo 4.0.1 flex cloth (pending_physics). Known blockers from an early
MuJoCo 4.0.1 study: no hand has lifted cloth in a pinch (0 of 9 attempts, a skill problem: the
thumb leaves the surface while closing); self-collision (needed for a towel folded onto itself) has a measured cost of
+2-12 % at rest but no folding run yet; the cost is ~50-70 ms per step while a hand presses the cloth
(a 45 s episode ~ 20-30 min). No item has been passed by any body.
