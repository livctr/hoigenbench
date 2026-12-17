# yogurt_spoon (ADL-034 "Open a yogurt cup and take a spoonful"): rubric specification

2026-11-15. v2 (2026-11-21): the lid rule and the spoonful rule (section 9) on the built
k8_yogurt_cup scene. Implementation:
tasks/yogurt_spoon/rubric.py; fakes: tasks/yogurt_spoon/fakes.py; tests: tests/test_rubric_yogurt_spoon.py.

ADL text: "Hold the cup, peel the foil lid off by its tab, set the lid aside, and scoop a spoonful of yogurt." Success:
"Lid fully removed; spoon holds yogurt and is held level."

## 0. Primitives

- **Logged:** objects `cup` (k8_yogurt_cup: rim at its dims height 65 mm, mouth_radius 35.5 mm, top / base diameters),
  `spoon` (e6_concave_spoon on catalog dinner_spoon: bowl ellipsoid at local x 0.0665, 31 x 20 x 6 mm half sizes),
  `lid` (frame = the tab strip's crease centre, z normal to the foil, +x toward the tab; hinged on its last crease at
  the far rim); extra/lid_sealed (per strip, 1 = its seal patch in contact; e6_yogurt.LidLog), extra/lid_strips (strip
  centres, world); extra/cup_yog_load_g (grams in the spoon's dish; k8_paste.SpoonfulHook); contacts.
- **Derived:** lid tilt (lid normal vs the cup's axis); lid away (lid frame >= 6 cm from the rim's centre); lid open
  (every seal released and lid away; v2 lid rule); strip over the opening (a strip centre above the rim within the mouth
  radius, or below the rim inside the tapered inner wall, cup frame; v2 lid rule); spoonful (extra/cup_yog_load_g, g;
  v2 spoonful rule); scooped (spoonful >= 7.5 g = 5 % of objects.cup.yogurt.mass_g, the spoon grasped, the bowl >= 1 cm above
  the rim); spoon tilt (the spoon's z axis vs vertical).
- **Events:**

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | lid peeled back | after E1: lid tilt >= 45 deg, a hand on it |
| E3 | lid peeled fully back | after E2: lid open (every seal released, lid frame >= 6 cm from the rim's centre), a hand on it, 0.2 s (v2 lid rule) |
| E4 | lid set aside | after E3: lid open, no strip over the opening, no hand 0.5 s, still; a hand on it within 1 s before (v2 lid rule) |
| E5 | spoon taken | after E1: lifted >= 3 cm, a hand on it, 0.2 s |
| E6 | spoonful scooped | after E2 and E5: the first scooped frame (>= 7.5 g; v2 spoonful rule) |
| E7 | held level | after E6: scooped and spoon tilt <= 20 deg for 1 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | order | E1<E2<E3<E4<E6, E5<E6<=E7 |
| M2 | 2 | seated | K.check_seated (x progress) |
| M3 | 4 | time | E1 -> E7 full <= 30 s, 0 at 60 s |
| M4 | 3 | reach for the tab | path ratio of the lid hand to E2 |
| M5 | 6 | plausible motion | K.check_plausibility (x progress) |
| M6 | 6 | spoonful lifted smoothly | LDLJ of the spoon hand from the last frame with the bowl in the cup to E7 + 1 s: full >= -6, 0 at -12; gated E7 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 6 | cup held while peeling | share of the peel frames (the grasp run that peeled to E3) with the other hand on the cup: full >= 70 %, 0 at 20 %; gated E3 |
| C2 | 6 | fingertip pinch on the tab | share of the hand force on the lid from thumb / index / middle tips while peeling: full >= 80 %, 0 at 40 %; gated E3 |
| C3 | 5 | cup not knocked | cup displacement with no hand on it, from E2: full <= 1 cm, 0 at 5 cm; gated E2 |
| C4 | 5 | nothing else touched | allowed contacts (x progress) |
| C5 | 8 | grip on the spoon | K.check_grip_band, band 2 / 4.5 / 6.2 / 12 (30 g > the 25 g light limit); gated E6 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 6 | lid peeled back | E2 |
| X2 | 10 | lid peeled fully back (success, part 1; v2 lid rule) | E3 |
| X3 | 5 | lid set aside | E4 |
| X4 | 4 | spoon taken | E5 |
| X5 | 8 | spoonful scooped | E6 |
| X6 | 12 | held level (success, part 2) | E7 |

## 4. Gating and anti-exploit

1. touch-only (hole 1): the peel needs the lid tilted with a hand on it; the full peel-back needs every seal off and the lid away with a hand on it;
   C-items gated on E2 / E3 / E6.
2. force sums (hole 2): no push item; C5 is a grip.
3. repeats (hole 3): no count item.
4. release tap (hole 4): E4 takes the first frame of a 0.5 s no-hand stretch.
5. outcome gated on manner (hole 5): holding the cup, the tab pinch and the grip are manner (`no_steady`, `palm_peel`,
   `squeeze`); the scoop needs only the lid open (E2), not its full peel (`lid_left_on_rim` still scoops).
6. starts interpenetrate (hole 6): gaps checked before acceptance (perturbation.yaml, >= 130 mm).
7. goal by an object nobody carries (hole 7): E2 / E3 need a hand on the lid, E4 one within 1 s (`lid_flicked`).
   v2 lid rule: E3 needs every seal off (`lid_left_on_rim`: root seal left), E4 no strip over the opening
   (`lid_springs_back`).
8. free points (hole 8): C-items gated; M6 on E7.
9. end state held (hole 9): E4 needs the lid released 0.5 s (`lid_kept`).
10. carrying as pushing (hole 10): C3 counts the cup's motion only with no hand on it (`cup_knocked`).
13. handover (hole 13): the lid hand and the spoon hand are each the hand touching it on more frames; every event
    takes either hand (`left_hand_peels`).
20. empty window (hole 20): C1 / C2 return 0 with no peel frames (and are gated on E3).
22. yogurt in the source (hole 22): a spoonful counts only with the bowl >= 1 cm above the rim (`held_in_cup`); the
    hook loads the dish only when it leaves the yogurt (yogurt still in the cup never counts by construction); less
    than 7.5 g is no spoonful (`shallow_scoop`), a tilt spills it (`tilted`).
Holes 11, 12, 14-19, 21 do not apply.
`never_peeled` (lid sealed, the spoon dipped onto the foil) scores 7.4.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S / REST_S / CARRY_S | 0.2 / 0.5 / 1.0 s | chosen | as drink_water / tv_remote |
| LEVEL_S | 1 s | chosen | held, not passed through |
| PEEL_DEG | 45 deg | chosen | peeled back |
| AWAY_D | 6 cm | chosen | the lid frame off a 75 mm lid's rim (folded back: 97 mm in the lid rig) |
| SCOOP_SHARE | 5 % (7.5 g of objects.cup.yogurt.mass_g 150 g) | chosen | a dinner spoon holds ~5-10 g (v2 spoonful rule: grams, same 7.5 g; HEAP_Z dropped: the hook's heap cap replaces it) |
| the opening | mouth_radius 35.5 mm; tapered inner wall | derived | the cup's constants (v2 lid rule; no new number) |
| ABOVE_RIM | 1 cm | chosen | out of the cup (hole 22) |
| LEVEL_DEG | 20 deg | chosen | held level |
| STEADY_FULL / ZERO | 70 / 20 % | chosen | cup held while peeling |
| TIPS_FULL / ZERO | 80 / 40 % | chosen | a fingertip pinch |
| CUP_FULL / ZERO | 1 / 5 cm | chosen | not knocked |
| GRIP_BAND | 2 / 4.5 / 6.2 / 12 | derived / chosen | the grip-load v2 band 4.5-6.2 (AUTHORING 7.4) |
| TIME_FULL / ZERO | 30 / 60 s | estimate / chosen | ~15 s by phases |

## 6. Assumptions from ambiguous text

The same six readings as text.md "Ambiguities and readings".

## 7. Lessons applied, and the fakes

Recurring holes above; either hand. Fakes (v2, the built scene's extras): success 100, do-nothing 0, 15 EXPLOITS.

## 8. Feasibility status

v2 (2026-11-21): the scene is built (k8_yogurt_cup); rigs and reach in source/feasibility.md "Rig 5, task v2".

## 9. Task v2: the lid rule and the spoonful rule (2026-11-21)

- **Lid rule (rule a).** A fully removed
  lid would be a free 0.4 g part, which the modelling rules exclude (free sub-gram parts under contact stay pending,
  2026-11-14; peel laws keep the parts connected). The lid is peeled fully BACK instead, still hinged on its
  last crease at the far rim: E3 = every seal strip released (extra/lid_sealed all 0), the lid frame >= AWAY_D from the
  rim's centre, a hand on it, 0.2 s ("not touching the cup" dropped: the hinge always touches it); E4 = then no strip
  centre over or in the opening (mouth radius and tapered wall from the cup's constants; the wall is used instead of
  a "z > rim - 5 mm" test so that no new number is added: a strip hanging down the outer wall is outside the
  wall, one in the cup counts), released 0.5 s and still, a hand on it within 1 s before. X2's label "peeled fully
  back". Evidence: the lid rig on this scene (run lay_k8_n5, re-run identical): 6/6 seals released by
  pinch contact, folded back (tab strip 121 deg), 0 strips over the opening (strip centres 46-92 mm from the axis),
  tab frame 97 mm from the rim's centre, release pull 0.41 N, lid force 0. Goal (the cup open for the spoon) and motor
  demand (tab pinch + peel while the other hand holds the cup) kept.
- **Spoonful rule (rule a).** The yogurt has no particles on the built
  scene (computed volume, 2026-11-21), so a particle share is always 0. spoonful() = grams in the dish
  (extra/cup_yog_load_g); scooped >= SCOOP_SHARE x objects.cup.yogurt.mass_g = 7.5 g, the SAME threshold (5 % of
  150 g). Evidence: the rig's f_all 13.75 g held level 22.7 mm above the rim 2 s (re-run identical); negatives
  no dip / handle end / face down 0 g, straight in-out 1.6 g, tipped 75 deg 0.5 g.
