# Rubric: close a chip bag with a bag clip (ADL-077, task chip_bag_clip), PENDING_PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-077 ("Squeeze the air out of the bag, roll the
top down twice, open the clip, and clamp it over the rolled top." Success: "Bag rolled and clamped shut; clip holding
firmly."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_chip_bag_clip.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the drink_water / tv_remote split). Every check runs on the
log. The bag is PLANNED (a4_bag on MuJoCo 4.0.1); the rubric is written against its planned log (vertices, regions)
and tested on fake logs that graft the planned bag onto the real 3.14 rest frame.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; the clip's base frame `clip` (a4_hinged, free base) and its jaw angle
`extra/clip_q` (rad, 0 = closed; the rig's closed-at-rest value is -1.1 deg, the soft joint limit); contact entities
`clip` (lower jaw + lower lever), `clip_part` (upper jaw + upper lever), `chip_bag` (the flex), `table`, `chair`,
`floor`; the bag's vertices `extra/chip_bag_verts` (V x 3, world; a4_flex VertsHook). Contacts as drink_water: body
links > 0.5 N in cleaned episodes; object-object / object-furniture 0.01 N.

**Scene constants**: the bag's `count` (nx 9 x ny 23: back panel vertex k = i ny + j, front interior vertices appended;
the side and bottom seams shared), `size` (0.20 x 0.33 m), `regions` (bottom, rim, rim_front, rim_back, top_band = the
top 25 % of rows of both panels, front, back); the clip's `jaw` (x 0.005-0.065 m from the pivot, half width 0.04,
lower jaw top z 0.004, hinge z 0.006), `lever` (x -0.030 to -0.004), the spring (k 0.25 N m/rad, q_ref -1.5 rad).

**Derived signals**
- bag axes per frame: e_x along the bottom seam, e_v = up made normal to it, e_u along the bag (seam -> open top).
- `turn`: net turning (deg) of the top half of a column polyline in the plane normal to the seam (median over the
  middle half of the columns, front and back panels): two same-sense half-turn folds = 360; a crumple / pleat ~0.
- `layers`: the number of film crossings of a line normal to the bag, front + back of the same column, median over
  the middle columns, max over 15 probes across the top band (flat bag 2; one fold 4; two folds 6).
- `shorten`: the bag's FLAT length (size[1] 0.33 m) minus its extent along e_u now (v5; was frame 0's extent).
- `rim_v`: median height of the open top's vertices (rim) over the seam plane, along e_v (v5).
- `rolled` = turn >= 150 deg AND layers >= 4 AND shorten >= 3 cm AND rim_v >= -5 mm (v5; was 300 deg / 6 layers,
  no rim test: "twice").
- `panel_gap` = mean distance between paired front / back interior vertices.
- `press point` = the force-weighted hand-bag contact point's position along e_u (from the seam midpoint), per frame.
- `press force` (v4) = summed hand-film normal force + summed hand-TABLE normal force at contact points
  under the film (inside a back-panel cell whose 4 corners lie within 1 cm of the table top; the contact within 5 mm of
  the table top), counted only in frames with a hand on the film (> FILM_TOUCH_N).
- `near(region)`: a hand link touches the bag at a point within 3 cm of a vertex of the region.
- `between_jaws` = number of top-band vertices inside the jaw box (clip frame: jaw x range, |y| <= 0.04, z between
  the lower jaw's top and the upper jaw's underside at that x, +- 2 mm).
- `jaw_film_force` = summed normal force between the clip (base + moving part) and the bag's film (logged contacts).
- `clamped` = between_jaws >= 4 AND jaw_film_force >= 1 N AND clip_q < 0.23 rad (section 9).
- `lever_pinch(side)`: the side's thumb on one clip body and a long finger on the other, both contact points on the
  lever side of the pivot (clip-frame x <= -0.004 + 5 mm), their contact normals opposed (>= 90 deg apart).

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | R or L wrist z > table top |
| E2 | Air squeezed out | within a pressing run (press force >= 2 N: film + table under the film, v4), the press point moves >= 25 % of the bag's length toward the open top in the bag's own frame; panel gap <= 5 mm at that frame (reading 1) |
| E3 | Top rolled down (v5: at least one fold over onto the bag) | the first run of `rolled` lasting 0.5 s whose first frame had a hand on the top band within the 0.5 s before (reading 2) |
| E4 | Clip squeezed open | clip_q >= 0.23 rad with a hand on the moving (upper) lever within the last 0.2 s |
| E5 | Clip clamped on the roll | after E3 and E4: clamped AND rolled AND no body link on the clip, held 0.5 s |
| E6 | Clip holds firmly | from E5: clamped AND rolled AND no body link on the clip or the bag for 2 s (the frame the 2 s complete) |
| E7 | Hands home | after E6: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | fraction of 6: E1<E2, E2<E3, E3<E5, E4<E5, E5<E6, E6<E7 |
| M2 | 2 | The person stays seated | x p. kit check_seated (pelvis on the seat >= 98 %, <= 10 cm) |
| M3 | 4 | Person-like time | ramp(R onset -> E5; 20 s -> 40 s) |
| M4 | 5 | Physically plausible motion | x p. kit check_plausibility (joint limits, penetration incl. clip and bag, self-penetration, speed caps, reach LDLJ) |
| M5 | 2 | the right hand reaches to the bag | kit path ratio, R onset -> E2 (1.6 -> 2.5) |
| M6 | 3 | the clip carried to the roll smoothly | kit smoothness of the R wrist over [E4, E5] (LDLJ -6 -> -12) |
| M7 | 4 | both hands "return to the lap" | Gate E6. mean of kit check_home R and L (5 -> 20 cm) |

## 2. Contact (30 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | "both hands ... roll the top down" | in [E2, E3]: both hands on the top band -> 1; one hand -> 0.5 (reading 3) |
| C2 | 8 | "squeezes the levers together" (thumb + index) | in the 0.3 s up to E4: a lever pinch -> 1; the clip touching the table (opened by pressing its top lever) -> 0.5; else 0 (reading 4) |
| C3 | 6 | only the hands touch the bag and the clip; nothing else touched | x p. kit allowed contacts: both hands -> bag, clip, clip_part, table top; seated defaults |
| C4 | 4 | the bag pressed with person-like force | peak hand force on the bag over [E1, E6]: ramp(30 N -> 60 N) |
| C5 | 6 | the hands "let go" and the clip holds | binary: E6 |

## 3. Manipulation (45 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | the air squeezed out | binary: E2 |
| X2 | 12 | **success**: the top rolled down twice | binary: E3 |
| X3 | 5 | the clip opened | binary: E4 |
| X4 | 12 | **success**: the clip clamped over the rolled top | binary: E5 |
| X5 | 6 | **success**: "clip holding firmly" | Gate E5. binary: E6 |
| X6 | 4 | end state: rolled, clamped, hands off, the bag on the table | Gate E5. 1/4 each at the last frame |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test; also the real 3.14 null run with no bag: every bag signal raises, so its events stay
  undetected and its items score 0). Hygiene items (M2, M4, C3) x p; the return and the end state / firm hold are gated
  on events doing nothing cannot fire (M7: E6; X5, X6: E5).
- **Each event is gated on its action**: E2 is measured in the bag's own frame (a bag pushed across the table, fake
  `bag_pushed_not_squeezed`, or a press on one spot, `pressed_on_one_spot`, never fires); E3 needs a hand on the top
  band as the roll forms (`roll_forms_by_itself`); E4 needs a hand on the moving lever (`clip_opens_by_itself`: a jaw
  angle that rises with no hand is a faked mechanism); E5 needs E3 and E4 and the hand off the clip
  (`clip_never_released`); E6 needs the roll and the clamp to survive 2 s hands-off (`roll_unwinds`).
- **Rolled is three conditions**: a pleated / crumpled top (`top_crumpled`) has many layers and is shorter but its folds
  cancel (turning ~0); a single fold (`folded_once`) has 4 layers and 180 deg; a clip on the unrolled top
  (`clip_on_unrolled_bag`) never fires E3, hence no E5.
- **The clip's state is re-checked from geometry and force**: clamped needs the roll's vertices between the jaws AND the
  jaws pressing the film (>= 1 N) AND the jaws not held open (< 0.23 rad); a clip put down beside the roll
  (`clip_beside_the_roll`) closes on nothing; jaws shut at the stop with the band in the jaw box but not pinched
  (`closed_on_nothing`) or propped open on the roll with only its weight on the jaw (`clip_resting_open_on_film`) read
  no clamp force (section 9).
- Chains: X2 and X4 are the success criterion; X5 / X6 hang on E5; X1, X3 stand alone. Manner items (C1, C2, C4, M3,
  M5, M6) score whenever their action happened and never gate an event (fakes `one_hand_rolls`,
  `clip_opened_on_table`, `crushing_press`, `slow` lose exactly their own item).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Squeeze: press force / sweep / flat | 2 N / 25 % of the length / 5 mm | chosen | a flat-hand press; the reachable part of a 33 cm bag at a seated table (feasibility.md). v4: the 2 N is read as film + table under the film (the a4_flex film carries 0.2-1.3 N of a 3-15 N body press) |
| Film lies on the table (LIE_M, v4) | 4 cell corners within 1 cm of the table top | derived | the 6-layer roll is ~6 mm (text.md adaptation 1); a lifted end is not between hand and table |
| Rolled (v5): turning / layers / shorter / rim | 150 deg / 4 / 3 cm vs flat / -5 mm | chosen / derived / chosen / chosen | one half-turn fold = 180 deg (30 deg tolerance); 2 panels x 2 passes; a fold >= 1.5 cm (row spacing) measured against the flat 0.33 m (the top starts draped over the edge); the rim on the bag, not over the edge (-60 mm) or under the top (v4: 300 / 6 / vs frame 0, no rim) |
| Hand on the band at the roll's start | 0.5 s, within 3 cm | chosen | as open_book |
| Clip open | 0.23 rad | derived | asin(8 mm / 35 mm): a 6 mm roll + 2 mm at the roll line |
| Hand on the film (FILM_TOUCH_N) | > 0.01 N | derived | v3: a pad on a 12.5 mg film vertex carries ~0.02 N under a sub-radius press (F = r m k / rho); edge-pinch rig e1 / e3 / e5 peak pads 0.07 / 0.22 / 0.06 N while they fold the band; >= 0.5 N only with vertices inside the pad. Used for E3's hand on the top band, C1, and the bag in hands_off (E6 / X6 / end) |
| Clip on the roll (clamp force) | >= 1.0 N summed jaw-film normal force | derived | section 9: chip_stop_rig (runs s1, p_cap3; re-run on the v2 clip): the clamp 8.4 N holds 0.77 N of pull with 0 slip (0.092 N per N) x the empty film's weight 0.044 N x 2 = 0.96 N; propped open on the roll 0.004-0.007 N. Replaced `>= 1.5 deg` (calibrated on a rigid roll), unreachable with the task v2 jaw stop (clamped 0.373 deg, closed on nothing ~0.37-0.39 deg) |
| Vertices between the jaws / tolerance | 4 / 2 mm | chosen | 4 x the planned vertex radius 0.5 mm + the rig's ~1 mm jaw penetration |
| Lever contact | clip x <= -0.004 + 5 mm | chosen | the lever's front end at the pivot |
| Holds | 0.5 s (rolled, clamped) / 2 s (firm) | chosen | "clip holding firmly" |
| Time band M3 | 20 s full, 0 at 40 s | estimate / chosen | close a chip bag 5-10 s (estimate: no measurement found), x2 for reaching a seated layout |
| Hand force on the bag C4 | 30 N full, 0 at 60 N | chosen | a flat-hand squeeze is a few N; chips crush |
| Clip spring (scene) | k 0.25 N m/rad, q_ref -1.5 rad: 11-12 N at the jaw on a 3-6 mm roll, 16-19 N at the lever | estimate | "5-20 N clamp, 10-25 N to open" (estimate), a reviewer's 22 N (U); the ADA 309.4 22.2 N operable-part maximum (V) bounds the lever force |
| Hinge armature (scene) | 0.0004 kg m^2 | chosen | the preloaded spring vs the soft joint limit on a 5 g jaw at dt 2 ms: without it the jaw passed 53 deg through its stop (rig run 1) |
| Path ratio, smoothness, home, plausibility, seated, allowed contacts | kit defaults | chosen / placeholder | hoigenbench/taskkit/rubric.py (as drink_water) |

Scene numbers (task.yaml comments): the bag 0.20 x 0.33 m, 4.5 g (estimates derived from Target A-47085532, V); the clip 95 x 80 x 8 mm, 12 g (catalog bag_clip_spring estimate, widened jaw).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Squeeze = a pressing sweep toward the opening. 2. Rolled twice = turning, layers, shortening, by the
hands. 3. Both hands roll (half for one). 4. Open = >= 0.23 rad with a hand on the lever; the
lever pinch full, a table press half. 5. Clamped = vertices between the jaws, jaw resting on them, hands
off. 6. Holding firmly = 2 s hands-off; the end state. 7. Return: kit home. 8. Gentle press: C4.

Reading 1 (the squeeze without air): the planned film has no air and lies flat by its own weight; the item scores the
action (the press-sweep in the bag's frame) and checks flatness, which is automatic here.
Reading 2 (rolled): three vertex measures together (turning, layers, shortening) so neither a pleat nor a single fold
passes; the hand must be on the top band when the roll forms.

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility first | source/reach.yaml through taskcheck (seated classes) and the clip rig before the items |
| Gate events on their action | E2 in the bag's frame; E3 hand on the band; E4 hand on the lever; E5 after E3 + E4, hand off |
| Mechanism state re-checked | the jaw angle is trusted only together with the roll's vertices between the jaws |
| Chains chosen | X1 / X3 stand alone; a run that never rolls still earns the squeeze and the clip opening |
| One start is not a benchmark | perturbation.yaml: the bag +-3 cm, +-10 deg, 8 + 8 fixed starts (seed 77) |

Fakes (tests run them all): bag pushed instead of squeezed; pressed on one spot; top crumpled; folded once; roll forms
by itself; clip beside the roll; closed on nothing; clip resting open on the film; clip on the unrolled bag; clip never
released; clip opens by itself; roll unwinds;
one hand rolls (C1 half); clip opened on the table (C2 half); crushing press (C4); slow (M3); no return (M7).

## 8. Feasibility status (items nobody can pass yet)

The task is pending_physics: no bag exists before the MuJoCo 4.0.1 flip, so every item from E2 on is unpassed and
untested on a body. Specific doubts: pinching the bag's top edge from flat (an edge pinch holds, a flat pinch
needs a ~0.75 cm mesh), folding with a 1.5 cm mesh, the clip's lower jaw sliding under a lifted roll, the cost of a
361-vertex film with selfcollide next to the body (feasibility.md).

## 9. Changes after review

- **The open top 9 cm over the edge, the clip at the front edge (2026-12-04, task v6, scene only).** The open top hangs 9 cm over the front edge (bag pos y 0.27 ->
  0.24) and the clip lies at the front edge with its levers overhanging 2.5 cm (on_table [0.17, 0.005]). Rubric and thresholds
  unchanged. Film bending stiffness cannot be modelled under the body's solver (MuJoCo 4.0.1 refuses flex elasticity under
  implicitfast); mass 34 g/m2 is inside the 40 um laminate estimate.
- **The open top over the table edge; one fold over reads as rolled (2026-12-04; task v5).** The bag's open top hangs 6 cm over
  the table's front edge (pos y 0.49 -> 0.27; drapes in the settle). E3 `rolled`: turn >= 150 (was 300), layers >= 4 (was 6),
  shorten vs the flat length (was frame 0), + rim_v >= -5 mm (the fold's sense). Fakes: folded_once now passes; flap_draped,
  flap_stood_up, flap_tucked_under fail; targets shift with the bag.

- **Clamped read from the jaw-film force (2026-11-21, with the task v2 scene
  change; AUTHORING 12 rule (a)).** Task v2 gives the clip's hinge a jaw stop at the rolled film's sourced thickness
  (0.393 deg = 0.24 mm at the roll line = 6 x 40 um laminate; text.md adaptation 1; the film has no thickness stiffness in
  MuJoCo). With it the jaw angle cannot separate clamped (0.373 deg) from closed on nothing (~0.37-0.39 deg), so the old
  `clip_q >= 1.5 deg` (Q_ON_ROLL, calibrated on a rigid 3-6 mm roll) was unreachable for any policy (E5, E6, X4-X6, C5,
  M7 = 0). New: `clamped` = between_jaws >= 4 AND summed clip-film normal force >= F_GRIP 1.0 N (K.force(ctx, [clip,
  clip_part], chip_bag)) AND clip_q < 0.23 rad; F_GRIP derived from the jaw-stop rig, not a run (0.77 N pull held per 8.4 N clamp
  x the empty bag's weight x 2). N_IN, JAW_TOL_M, Q_PASS, CLAMP_HOLD_S, FIRM_HOLD_S and every weight unchanged. A re-run of
  chip_stop_rig s1 on the task v2 clip: identical (0.373 deg, 19 band vertices between, 8.422 N hands-off). Fakes:
  `closed_on_nothing` (shut at the stop, 12 band vertices in the jaw box, 0 N) and `clip_resting_open_on_film` (0.15 rad,
  36 vertices, 5 mN: it passed E5 under the old angle rule) both fail E5; the success fake's jaws press the film 8.4 N.
  fakes.rest() now returns the built rest log as is (the bag is built in v2; the planned-bag graft duplicated `chip_bag`).
- **Hand-film touch read at 0.01 N (2026-11-22; rule (a)).** Old: the hand-on-the-top-band
  test (near_region: E3's touch within 0.5 s before the roll forms, C1's which hands roll) read hand-film contacts at
  the kit's body threshold 0.5 N. In the a4_flex film (4.5 g / 361 vertices) a non-engulfing pad carries 0.01-0.2 N
  (edge-pinch rig runs e1 / e3 / e5 peak_pad_N 0.07 / 0.22 / 0.06 while the band folds 1-2 turns), and >= 0.5 N
  needs vertices inside the pad, which hook the film (feasibility.md): no hand, rig or body, could pass E3 without breaking the
  roll. New: hand-film contacts read at FILM_TOUCH_N = 0.01 N (OBJ_TOUCH_N, as drink_water). Also (the reverse
  hole, stricter): hands_off(BAG) for E6 / X6 / the end state now also fails while a hand touches the film
  at > 0.01 N (a hand keeping the roll shut at 0.05 N read as "off"). E2's >= 2 N press, the 3 cm distance and the
  0.5 s windows are unchanged. Fakes: light_touch_roll (0.03 N per pad) old 31.41 (no E3) -> 99.97; roll_held_lightly
  (0.05 N after the release) old 99.97 -> 77.59 (no E6). Task v3.
- **Press force includes the hand-table force under the film (2026-11-30, option (a); rule (a)).**
  Old: E2's pressing run read the summed hand-FILM normal force >= 2 N. In the a4_flex film (12.5 mg vertices, 2.5 x
  1.5 cm cells) the body's hand links pass the film and meet the table, which takes the rest of the press: dev runs a1-a4 and
  the official o1 / o2: film <= 1.28 N while the same links put 4.5-14.7 N on
  the table INSIDE the bag's outline (a re-read of the logs: RightHandThumb3 / Index4 / Middle4 / Ring4, the same
  distal links that touch the film; no palm contact); edge-pinch rig pads 0.01-0.22 N (v3, same mechanism). A real bag lies
  between the hand and the table there and carries all of it. New: `press force` = film + hand-table force under the
  film (back-panel cells lying on the table), counted only while a hand touches the film; PRESS_N 2 N, the sweep (25 %
  in the bag's frame, the press point = the hand-FILM contact point), the flatness and C4 unchanged. Re-scored: official
  16.43 -> 16.43 (presses now read 5.5-7.8 N, but no press run sweeps >= 25 %: best gain 1.5 cm), dev runs a1-a7 no E2
  (best gain 3.1 cm). Fakes: press_through_film (1 N film + 4 N table under it) old 87.59 (no E2) -> 99.97;
  light_stroke (0.5 N) and light_stroke_lean_on_table (0.5 N + the left palm 10 N on the table beside the bag) no E2.
  Task v4. Open note (not changed): C4's crushing-force cap still reads the film only.
