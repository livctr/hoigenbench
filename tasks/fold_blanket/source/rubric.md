# Rubric: fold a throw blanket and drape it on the couch (ADL-075, task fold_blanket), PENDING_PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-075 ("Shake the blanket out, fold it in
half twice, and drape it over the arm of the couch." Success: "Blanket neatly folded and draped over the couch arm.").
Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_fold_blanket.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the drink_water / tv_remote split). Every check runs on the
log. Status pending_physics: the throw is a planned MuJoCo 4.0.1 flex (a4_cloth); no real log exists.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; the standing body's balance (extra/stance_*); contact entities `blanket` (the
flex), `couch`, `floor`; the throw's vertices `extra/blanket_verts` ((T, 525, 3), world: a 21 x 25 grid, k = ix * 25 +
iy, x across the 1.27 m width, y along the 1.524 m length; 6.35 cm square cells).

**Scene constants**: `objects.blanket` (count, size, mass, regions.corners); `objects.couch.regions` (arm_near box,
arm_far, seat_top, back_top: box_world).

**Derived signals**
- **mirror images**: under a way of halving twice, each vertex has three images: "xy" (in half across x, then across
  y): (20-i, j), (i, 24-j), (20-i, 24-j); "xx" (twice across x): (20-i, j), (10-v, j), (10+v, j) with v = min(i, 20-i);
  "yy" likewise across y with 24 / 12. **stacked(pattern)** = the fraction of vertices whose three images all lie within
  6 cm of it; **best stack** = the largest over the three patterns. Pose-independent: it holds for a folded throw lying,
  hanging or draped, and fails for a crumple or a single fold.
- **corner held(side)**: the hand holds the throw (taskkit.cloth.holds: a pinch, or a handful with opposed normals) with
  a contact within 6 cm of one of the 4 corner vertices.
- **spread**: two hands hold two different corners, the throw's area projected on the vertical plane through those
  corners (taskkit.cloth.footprint, 2 cm raster) >= 55 % of its flat area, <= 30 % of the vertices resting on the floor or
  a couch top (from the vertices: within 1 cm above the floor, the seat top, the back top or an arm top) (section 6).
- **arm state**: fractions of the vertices on the near arm's top (over it, within 8 cm above its top) and hanging >= 3 cm
  below its top beyond each side face (outside: y below the arm; inside: y above it, toward the seat).

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | A hand reaches the throw | a hand link touches it |
| E2 | Picked up | after E1: a hand holds it, <= 5 % of its vertices on the couch, 0.2 s |
| E3 | Shaken out | after E1: spread, held 0.3 s (section 6) |
| E4 | Folded in half twice | after E2: best stack >= 75 %, held 0.5 s |
| E5 | Draped over the arm | after E2: >= 4 % on the arm's top, >= 10 % hanging on each side; no hand for 0.5 s; every vertex < 2 cm/s for 0.5 s |
| E6 | Hands home | after E5: both wrists within 10 cm / 45 deg of t = 0, stationary |

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | fraction of 5: E1<E2<E3<E4<E5<E6 |
| M2 | 3 | Stays standing in place | x p. kit check_standing |
| M3 | 3 | Person-like time | ramp(onset -> E6; 40 s -> 80 s) |
| M4 | 5 | Physically plausible motion | x p. kit check_plausibility (reach LDLJ of the R hand onset -> E2) |
| M5 | 3 | Keeps the balance | x p. kit check_stance |
| M6 | 2 | the reach to the throw is one movement | kit smoothness (LDLJ -6 -> -12), onset -> the lifting hand's first closure |
| M7 | 3 | both hands return | Gate E5. mean of kit check_home R, L (10 -> 25 cm, 45 deg) |
| M8 | 2 | "shake" it | Gate E3. the largest bump (a rise and a fall, or a dip and a rise) of the held corners' mid-height between E3 and E4: ramp(3 cm -> 10 cm) |

## 2. Contact (30 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | "grasp corners" | Gate E3. at E3: 0.5 + 0.25 per hand pinching its corner (a handful counts half) |
| C2 | 6 | only the hands touch the couch; nothing else touched | x p. kit allowed contacts: feet -> floor; hands -> blanket, couch; every other body link -> blanket (section 6) |
| C3 | 6 | kept off the floor while handled | Gate E2. mean fraction of the vertices on the floor over [E2, E5]: ramp(5 % -> 25 %) |
| C4 | 4 | both hands fold it | Gate E4. fraction of [E3, E4] without both hands on it: ramp(30 % -> 70 %) |
| C5 | 4 | laid over, not thrown | Gate E5. peak vertex speed in the 0.5 s before it rests over the arm: ramp(1 -> 3 m/s) |
| C6 | 4 | let go once draped | Gate E5. s from the drape to hands off: ramp(1.5 -> 5 s) |

## 3. Manipulation (45 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 5 | shaken out | binary: E3 |
| X2 | 10 | **success**: folded in half twice | binary: E4 |
| X3 | 5 | about a quarter of its area | Gate E4. footprint on its own best-fit plane / flat area, best over [E4, E4 + 3 s] frames that count as folded (sampled 0.1 s): band 15 / 20-32 / 40 % (section 6) |
| X4 | 12 | **success**: draped over the couch arm at the end | Gate E2. binary at the last frame: arm state draped, no hand for 0.5 s, still |
| X5 | 8 | **success**: still folded at the end | Gate E4. ramp(best stack at the last frame; 40 % -> 75 %); 0 while a hand still holds it (no hand for 0.5 s at the last frame: section 6) |
| X6 | 5 | **success**: neatly | Gate E4. at the tightest fold in [E4, E4 + 3 s] before the drape: 0.5 ramp(corner spread; 3 -> 10 cm) + 0.5 ramp(fold-line angle to the edges; 10 -> 30 deg) (section 6) |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test; also on the real 3.14 null run, which has no throw). Hygiene items (M2, M4, M5, C2)
  x p; the end state X4 needs the pick-up (E2); X3, X5, X6 need the fold (E4); the return needs E5.
- **Each event is gated on its action**: E2 needs a hand holding it off the couch; E3 needs two hands at two corners
  AND the area spread (corners held together never spread it: `never_shaken_out`; held up by two corners 1.27 m apart
  but never opened, folded in half: `held_up_still_halved`, section 6); E4 is the intrinsic four-fold test
  (a single halving reads two images, not four: `folded_in_half_once`; laid over the arm unfolded: `draped_unfolded`);
  E5 needs the near arm's top AND both sides AND no hand AND stillness (`left_on_the_seat`, `dropped_on_floor`,
  `all_on_one_side`, `hand_stays_on_throw`); vertices that move with no hand never fire E1 / E2 (`throw_moves_by_itself`).
- Chains: X2 / X4 / X5 / X6 are separate; a draped but unfolded throw earns X4 and loses X2 / X5. Manner (C1, C3-C6,
  M6, M8) never gates an event.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Held / spread held / folded held | 0.2 / 0.3 / 0.5 s | chosen | |
| At a corner | 6 cm | chosen | one 6.35 cm cell |
| Spread area / support | >= 55 % / <= 30 % | derived bound / derived (section 6; was 70 % / 10 % chosen) | 55 % > the 50 % any throw folded in half can show (area conservation) and the start heap's 34.7 %; the text's hold (short edge, corners >= 1 m apart, hands at or above the 1.385 m shoulders) reads 59-99 % with 4-25.5 % on the floor (synthetic hangs, section 6) |
| Support tolerance | 1 cm | chosen | the 1.5 mm cloth radius + slack |
| Picked up | <= 5 % on the couch | chosen | a trailing hem |
| Stacked | 6 cm, 75 % (X5 0 at 40 %) | chosen | one grid cell + 4 fleece layers |
| Footprint X3 | 15 / 20-32 / 40 % | chosen | a quarter is 25 % plus the fold bulges |
| Neat X6 | corners 3 -> 10 cm; 10 -> 30 deg | chosen | |
| Draped | top band 8 cm; >= 4 % on top; >= 10 % each side; 3 cm below the top | chosen | 4 layers + loft |
| Still | < 2 cm/s for 0.5 s | chosen (taskkit.cloth.settled) | the planned throw on the seat settles to 0.0001 m/s (feasibility.md) |
| Time band M3 | 40 s full, 0 at 80 s | estimate / chosen | fold a throw 15-30 s (estimate) + shake-out and drape |
| Shake M8 | 3 -> 10 cm bump | chosen | |
| Floor C3 | 5 -> 25 % | chosen | |
| Bimanual C4 | 30 -> 70 % one-handed | chosen | |
| Fling C5 | 1 -> 3 m/s | chosen | |
| Release C6 | 1.5 -> 5 s | chosen | |
| Home (standing) | 10 cm / 45 deg; 10 -> 25 cm | chosen (as push_in_chair) | |
| Sampling, raster | 0.1 s, 2 cm | chosen | cost |
| Standing, stance, plausibility, smoothness, allowed contacts | kit defaults | chosen / placeholder | hoigenbench/taskkit/rubric.py |

Scene numbers: task.yaml comments and source/feasibility.md (throw 50 x 60 in, 180 g/m2, V; mass derived; couch seat /
arm / depth, Herman Miller Lispenard, V; length, arm width, back, estimate).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Shaken out = spread by two corners in the air (spread, below); the shake is M8.
2. Corners: pinch full, handful half.
3. Folded in half twice = the intrinsic four-fold test, either way; footprint about a quarter.
4. Neat = corners meet, folds parallel; still folded at the end.
5. Draped over the near arm: top + both sides, resting, hands off; the far arm does not count.
6. Off the floor while handled.
7. Return: both hands.
8. Standing: feet planted.

Spread: projected area on the vertical plane through the two held corners, not on a fixed plane, so the
person may face any way.
Folded: intrinsic mirror-image test instead of a top-view layer count, so that a throw folded in the air or
draped over the arm still reads folded.
Neatness frame: judged where the layers lie tightest within 3 s after E4, before the drape (a fold being
completed is not yet neat).
Footprint frame: judged at the flattest folded frame within 3 s after E4 (a stack bent round a hand projects
smaller).

Change (2026-11-14, rules (c) / (a)): E3 'shaken out' thresholds.
- Old rule: projected area >= 70 % of the flat area AND <= 10 % of the vertices on the floor / couch (both chosen; basis
  "~80 %" from the fake, whose 1.27 m edge is held taut).
- Evidence (an envelope of synthetic hangs of the 21 x 25 grid:
  "pleat" = the edge gathered to the span, "sag" = the 1.27 m edge as a parabola of that arc length, the upper bound on
  sag). This body's shoulders are at 1.385 m and the throw hangs 1.524 m from its short edge, so at shoulder height 3 of
  its 25 rows (12.0 %) lie on the floor at EVERY span, even taut: the old 10 % cap could never be met at the height the
  text names, and with the edge sagging 15-27.6 % lie there (span 1.1-0.9 m). Projected area at the hold the text names
  (spans 1.0-1.27 m, hands 1.385-1.50 m): pleat 71-99 %, sag 59-99 %; the reach.yaml pose (1.1 m, 1.48 m)
  reads 73 % / 16.8 % on the floor sagged (fails the old rule). A hem on the floor is normal (reading 6), and C3 rates the
  floor contact separately.
- New rule: projected area >= 55 % AND <= 30 % on the floor / couch. 55 % is a derived bound: a throw folded in half
  shows at most 50 % of its area on any plane (area conservation; the fakes' halves read 48.9 % and the crosswise half
  held 1.27 m apart 50 %), and the start heap lifted as it lies shows 34.7 %, so a throw never opened cannot fire E3.
  30 % passes the sagging edge at shoulder height (27.6 % at 0.9 m) and still rejects a throw held at waist height
  (1.05 m: 32 % on the floor).
- Text: the hold is now "about 1 m or more apart" (was "about shoulder width or more apart": at 0.32-0.4 m the throw
  shows 25-30 % of its area, a gathered bunch, which no threshold above 50 % can call open).
- Fakes / tests: `held_up_still_halved` (EXPLOITS: held 1.27 m apart by two corners, folded in half: no E3, X1 / C1 / M8
  0, total 78.6); `low_hold` (test: shoulder height, 1.0 m span, sagging edge, 25.5 % on the floor: E3 fires, 100.0;
  under the old rule 78.6). No stored real runs (pending_physics): nothing to re-score.

Change (2026-11-14, rules (b) / (c)): C2 allowed contacts.
- Old rule: only the hands may touch the throw (ALLOWED hands -> blanket, couch; feet -> floor); any other body link on
  the throw for 1.5 s scored C2 0.
- Evidence: the text has a 1.27 x 1.52 m throw shaken out and folded in the air in front of the standing body (the
  halving at y 0.25 m, z 1.40 m, 0.46 m in front of the shoulders), so the hanging cloth brushing the forearms, chest or
  thighs for seconds is the normal manner; neither the ADL row nor the text forbids it. Probe `brush_body` (chest + both
  forearms on the throw over the two halvings, 3.8 s): C2 0.0 / 6 under the old rule (total 94.0), 6.0 now (100.0).
- New rule: every body link may touch the throw; the couch stays hands-only, the floor feet-only.

Change (2026-11-14, AUTHORING section 14 hole 9): X5 'still folded at the end' needs the hands off.
- Old rule: X5 = the stack fraction at the last frame, gated on E4 only, so a throw folded and still held in the hand at
  the end (never draped, or draped and held) earned X5 8 / 8.
- New rule: X5 scores only when no hand has touched the throw for 0.5 s at the last frame (the same `hands_off` X4
  uses); else 0. `hand_stays_on_throw` now zeroes X5 too (66.7 -> 58.7).

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility first | standing: contacts and heights listed for a standing reach check; the planned start checked on 4.0.1 (it rests) before the items |
| Gate events on their action | E3 two corners + spread; E4 intrinsic; E5 arm top + sides + hands off + still |
| Label thresholds | section 5 |
| Ambiguities up front | section 6 / text.md |
| Chains chosen | outcomes separate; manner never gates |
| One start is not a benchmark | perturbation.yaml: 8 + 8 fixed starts (only +-1 cm / 1 deg: the throw fills the seat) |
| Speed and effort | M3, C5, C6 |

Fakes (fakes.py EXPLOITS; tests/test_rubric_fold_blanket.py runs them all): never shaken out, held up still halved
(section 6), throw moves by itself,
folded in half once, draped unfolded, left on the seat, dropped on the floor, all on one side, hand stays on the throw;
manner: layers slide apart (X5 only), sloppy fold (X6 only), dragged on the floor (C3 only), one-hand folding (C4 only),
thrown over the arm (C5, and M4's wrist speed cap), no shake (M8 only), slow (M3, C6), no return.

## 8. Feasibility status (items nobody can pass yet)

All of them: the throw does not exist before the MuJoCo 4.0.1 flip and no policy exists. Specific doubts after the
flip: the corners lie on the cushion at 0.42 m, 1.1-1.3 m from the shoulders (a deep stoop or squat the standing body
does not have yet); pinching a corner lying on top of the heap at a 6.35 cm grid (lifting a fold from flat cloth
needs ~0.75 cm; a free corner is easier); the drape over the arm at 0.61 m beside the hip (0.8 m from the shoulder);
folding in the air with limp cloth (no bending: the strip hangs, and the hands must keep the layers aligned); the cost
of a 525-vertex self-colliding cloth (feasibility.md).
