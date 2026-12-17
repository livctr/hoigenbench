# Rubric: dry a pot with a dish towel (ADL-057, task dry_pot_towel), draft

2026-11-14. Source row: tasks/adl_library.csv ADL-057 ("Take the towel, dry the pot inside
and out, set the pot on the counter, and hang the towel back over the oven handle." Success: "Pot dry and on the
counter; towel hanging on the handle."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests:
tests/test_rubric_dry_pot_towel.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the drink_water / tv_remote split). Every check runs on the
log. Status draft (2026-11-15): the towel is a real MuJoCo 4.0.1 flex (a32_cloth over a4_cloth, vertex damping
1/s) on a cylinder bar; the rubric reads only its simulated vertices, the pot's frame, the fixtures' constants and
contacts ("dry" stays the towel-coverage proxy: wetness is not simulated and nothing reads it).

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; the object frame `pot` (catalog saucepan_2qt: origin at the base centre, z
up through the opening, handle on +x); contact entities `pot`, `towel` (the flex: one entity), `dish_rack`,
`towel_bar`, `table`, `chair`, `floor`; the towel's vertices `extra/towel_verts` ((T, 345, 3), world; the planned
a4_cloth hook). Contacts as drink_water: body links > 0.5 N in cleaned episodes; object-object / object-furniture
0.01 N.

**Scene constants**: `table.z_top`; `objects.towel_bar.bar` (a, b, radius); `objects.towel` (count 15 x 23, size,
mass, regions; vertex k = ix * 23 + iy); `objects.pot` (catalog_parts, mass, aabb); `objects.dish_rack`.

**Derived signals**
- Pot surfaces from catalog_parts: base radius 0.0795 m, outer top radius 0.098 m, depth 0.0767 m, wall 3 mm, floor
  4 mm. **Patches** (pot frame): 12 around x 3 levels on the outer wall + a 7-point disc on the base underside =
  43 *outside*; the same on the inner wall + the floor top = 43 *inside*; each with the normal of the side a towel lies
  on.
- **covered(patch)** at a frame (every 2nd frame in [E3, E6]): a hand-towel contact point lies within 6 cm of the
  patch centre and on the patch's side of the pot wall (a hand presses the towel there, against that surface: outside
  the pot for outside patches, inside the cavity for inside patches, by the pot's geometry; v6, section 9) AND a
  towel vertex lies within 2 cm of it on its side of the wall (offset along the patch normal >= -1 mm). Coverage of a surface = the fraction of its patches covered at least once.
  This is the "dry" proxy (wetness is not modelled).
- **bar state** = taskkit.cloth.hang_over_bar(V, a, b, r): on_bar (vertices on top of the bar), side masses below the
  bar, draped (on the bar, >= 20 % each side, <= 2 % above).
- **towel held** = taskkit.cloth.holds: a pinch (thumb + index / middle within 4 cm, opposed) or a handful (thumb or
  palm + >= 2 long fingers, opposed normals).
- **pot grasp(side)** (v4, section 9) = kit grasped_by(side, pot) with the thumb as opposer, OR with the palm as
  opposer while every contact of that hand lies on the handle (an overhand stick-handle grip); opposed normals either way.
- **pot held-lifted(side)** = pot grasp(side) & lifted 3 cm off every support (table, drainer, chair, floor)
  & no other body part on it.
- **handle grip(side)**: every contact of that hand on the pot lies within 1.5 cm of the handle's box (pot frame) and
  the hand grasps the pot (pot grasp).

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist z > table top |
| E2 | Towel taken off the bar | a hand holds the towel and no towel vertex is on the bar, held 0.2 s (judgment call 1) |
| E3 | Pot lifted from the drainer | either hand: pot held-lifted, held 0.2 s |
| E4 | Inside dried | the frame >= 60 % of the inside patches have been covered (since E3) (v5; was 80 %) |
| E5 | Outside dried | the same for the outside patches |
| E6 | Pot upright on the table | after E3: tilt <= 15 deg, on the table, not on the drainer, still, no hand on it, for 1.0 s (the start of that second; v6) |
| E7 | Towel hung back | after E2: draped over the bar, no hand on it, still (vertices < 2 cm/s), for 0.5 s |
| E8 | Both hands home | after E6 and E7: both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | fraction of 11: E1<E2, E2<E4, E3<E4, E2<E5, E3<E5, E4<E6, E5<E6, E4<E7, E5<E7, E6<E8, E7<E8 |
| M2 | 2 | The person stays seated | x p. kit check_seated |
| M3 | 3 | Person-like time | ramp(onset -> E8; 30 s -> 60 s) |
| M4 | 5 | Physically plausible motion | x p. kit check_plausibility (pot + furniture; reach LDLJ of the R hand onset -> E2) |
| M5 | 3 | the pot is "held up" while dried | Gate E3. ramp(fraction of (E3, E6) the pot touches the table / drainer, the set-down's own touchdown excluded: kit carry_touch_frac; 10 % -> 50 %) |
| M6 | 2 | the reach to the towel is one movement | kit smoothness (LDLJ -6 -> -12) of the towel hand from its onset to the grab (the start of the holding run leading to E2) |
| M7 | 3 | both hands "return to the lap" | Gate E7. mean of kit check_home R and L (5 -> 20 cm) |
| M8 | 2 | "reaches to the towel" directly | path / straight line, onset -> grab (1.6 -> 2.5) |

## 2. Contact (30 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | the towel is held in the drying hand while drying | Gate E3. miss = fraction of [E3, E6] the drying hand (the one not lifting the pot) does not hold the towel: ramp(5 % -> 50 %) |
| C2 | 6 | the left hand holds the pot "by its handle" | Gate E3. ramp(1 - handle-grip fraction of [E3, E6]; 5 % -> 50 %) x (1 left hand, 0.5 right hand) (judgment call 4) |
| C3 | 5 | the towel, not the bare hand, wipes | Gate E3. ramp(s of drying-hand skin on the pot in [E3, E6], a contact point with a towel vertex within 3 cm counting as through the towel (section 9); 0.5 -> 3 s) |
| C4 | 6 | only the hands touch pot, towel, drainer, bar; nothing else touched | x p. kit allowed contacts: hands -> pot, towel, dish_rack, towel_bar, table top; seated defaults |
| C5 | 4 | the pot is set down gently | Gate E6. peak pot-table force from 0.3 s before the landing (the pot-table contact run that ends at E6, not before E3 / E4 / E5) to 0.3 s after E6: ramp(15 N -> 40 N) (section 9) |
| C6 | 3 | person-like grip on the pot | Gate E3. kit grip / load (summed normal force / weight) of the lifting hand, band 2.0 / 4.5-6.2 / 12.0 |

## 3. Manipulation (45 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 5 | the towel is taken off the bar | binary: E2 |
| X2 | 5 | the pot is lifted out of the drainer | binary: E3 |
| X3 | 12 | **success**: dried inside (proxy) | Gate E3. coverage of the inside patches: ramp(30 % -> 60 %) (v5) |
| X4 | 12 | **success**: dried outside (proxy) | Gate E3. coverage of the outside patches: ramp(30 % -> 60 %) (v5) |
| X5 | 6 | **success**: pot upright on the table at the end | Gate E3. binary at the last frame (upright, on the table, not the drainer, no hand) |
| X6 | 5 | **success**: towel hung over the bar at the end | Gate E2. binary at the last frame: draped and no hand on it |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test; also on the real 3.14 null run, which has no towel: the towel items raise and score 0).
  Hygiene items (M2, M4, C4) x p; everything about the drying is gated on E3, the towel's end state on E2, the return
  on E7.
- **Each event is gated on its action**: E2 needs a hand holding the towel as it leaves the bar (a towel that falls
  off by itself never fires it: fake `towel_falls_off_bar`); E3 needs a grasp and a lift off every support (pushed or
  flicked pots never fire it: `pot_pushed_not_lifted`, `pot_flicked`); coverage needs towel vertices on the patch AND a
  hand pressing the towel there (a towel merely lying on the pot never dries it: `towel_laid_not_pressed`; the bare hand
  never does: `towel_never_taken`), and only counts after the lift (`dried_in_the_rack`); E6 needs upright, the table,
  stillness and no hand (`pot_left_upside_down`, `pot_back_in_rack`); E7 needs draped with mass on both sides and no
  hand (`towel_on_one_side`, `towel_dropped_on_table`, `hand_stays_on_towel`).
- Inside and outside are separate patch sets, 3 mm apart across the wall: a vertex on one face reads <= -4.5 mm on
  the other (the side test), so drying one face never credits the other (`inside_skipped`, `outside_skipped`).
- Chains: X3 / X4 / X5 / X6 are scored separately; a run that never hangs the towel back still earns the drying and
  the set-down. Manner items (M5, M6, M8, C1-C3, C5, C6) never gate an event.
- Hole 21 (a slam at the landing, the let-go later; section 9): C5 reads the force from the landing; fake `slam_then_hold`: C5 0, nothing else lost.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Held / lifted | 0.2 s / 3 cm | chosen (as drink_water / tv_remote) | |
| Upright | 15 deg | chosen (as the kit template) | |
| Patch grid | 12 x 3 per wall face + 7-point disc | chosen | patches 2.5-5 cm apart, finer than the towel's 3 cm vertex spacing |
| Covered | towel vertex within 2 cm, offset >= -1 mm; hand-towel contact within 6 cm AND on the patch's side of the pot wall by the pot's geometry (v6) | chosen | half the vertex spacing + cloth radius; a palm through the towel covers ~6-8 cm |
| Coverage credit | 60 % full, 30 % zero (v5; was 80 %) | chosen | a quick real wipe: a floating rig reaches 60-73 % inside / 47-59 % outside after 10-15 s per face, M3 gives the whole task 30 s |
| Sampling | every 2nd frame | chosen | a wipe moves < 2 cm per 1/30 s |
| Towel still / hung | < 2 cm/s for 0.5 s; 0.5 s hands off; >= 20 % mass each side | chosen (taskkit.cloth defaults) | with gamma 1/s a towel draped on a 12.5 mm cylinder bar and kicked 0.1 m/s has every vertex < 2 cm/s from 5.0 s (a hang-back rig); without gamma nothing draped meets 2 cm/s in 8 s |
| Time band M3 | 30 s full, 0 at 60 s | estimate / chosen | no timed source for drying a pot; ~15-25 s estimated (sources.md section 8: washing one dish ~15 s, U) |
| Pot touching supports while dried M5 | 10 % -> 50 % | chosen | |
| Bare skin on the pot C3 | 0.5 s -> 3 s | chosen | |
| Covered by the towel C3 (COVER_R) | 3 cm | derived | half the 2.9 x 3.0 cm cell's diagonal is 2.09 cm; rig poke-throughs 2.13-2.38 cm (section 9) |
| Set-down force C5 | 15 N full, 0 at 40 N | chosen | pot 0.857 kg (8.4 N), catalog saucepan_2qt (Hestan 2 qt, V-cit) |
| Grip / load C6 | 2.0 / 4.5-6.2 / 12.0 | derived / chosen | the grip-load v2 band 4.5-6.2 for the summed normal force (docs/AUTHORING.md 7.4, derived from two-digit GF/LF 2.25-3.1, Flanagan & Wing 1997); 0-points chosen as the template (after review; was 0.8 / 1.2-3.0 / 6.0, the per-digit scale) |
| Handle margin | 1.5 cm | chosen | |
| Path ratio, smoothness, home, plausibility, seated, allowed contacts | kit defaults | chosen / placeholder | hoigenbench/taskkit/rubric.py (as drink_water) |

Scene numbers: task.yaml comments and source/feasibility.md (towel 16 x 26 in, 340-425 g/m2, U; drainer 448 x 351 mm,
U; pot: catalog saucepan_2qt, V-cit; bar 25 mm, U; heights estimate).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Taken = held by a hand and off the bar (judgment call 1); either hand.
2. Dried = coverage >= 60 % of each surface under a pressing hand (the proxy), any order (v5; was 80 %).
3. The left hand on the handle; right on the handle half C2; a wall grip 0 on C2 (judgment call 4).
4. Held up while drying: M5 only.
5. The towel wipes: bare skin <= 0.5 s full credit.
6. On the counter = upright on the table, off the drainer, still, hands off.
7. Hung back = draped with >= 20 % each side, still, hands off.
8. Gently: C5.
9. Return: both hands.

Judgment call 1 (towel taken): E2 fires only while a hand holds the towel and the towel is entirely off the bar.
Judgment call 2 (coverage gate): coverage counts only from the pot's lift (E3) to its set-down (E6): "lift the pot, dry it,
set it down"; drying it in the drainer is not the task's motion.
Judgment call 3 (side test): the patch's side of the wall decides inside vs outside, so a vertex wrapping the rim is not
credited to both faces.
Judgment call 4 (handle grip): a mirrored sequence (right hand on the pot) is half of C2, not zero.
Slam at the set-down (after review; AUTHORING section 14 hole 21): see section 9.

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility first | source/reach.yaml through taskcheck (all class A / B after one change: the far inner wall is wiped with the pot tipped toward the person); rest of the rigid parts on 3.14 |
| Gate events on their action | E2 hand + off the bar; E3 grasp + lift; coverage needs a pressing hand; E7 hands off |
| Label thresholds | section 5 |
| Ambiguities up front | section 6 / text.md |
| Chains chosen | the four outcome items stand alone; manner never gates |
| One start is not a benchmark | perturbation.yaml: drainer + pot +-3 cm, pot yaw +-15 deg, 8 + 8 fixed starts |
| Speed and effort | M3, C5, C6 |

Fakes (fakes.py EXPLOITS; tests/test_rubric_dry_pot_towel.py runs them all): towel never taken (bare-hand wipe), towel
falls off the bar, pot pushed, pot flicked, dried in the rack, inside skipped, outside skipped, towel laid not pressed,
pot left upside down, pot back in the rack, towel dropped on the table, towel on one side, hand stays on the towel;
manner: pot held by its body (C2 only), slow (M3 only), no return, pot slammed down (C5 only), crushing grip (C6
only), bare fingers on the pot (C3 only), pot rested while drying (M5 only).

## 8. Feasibility status (items nobody can pass yet)

All of them: the towel does not exist before the MuJoCo 4.0.1 flip, so no body can take, wipe with or hang it, and no
policy exists. The rigid parts (drainer, pot, bar) build and rest on 3.14 (taskcheck). Specific doubts for after the
flip: taking a hanging towel needs a hand that catches a hanging layer (a pad rig: works at 1.5 cm for a hanging
edge, not for a fold on a flat sheet); wiping the inside needs the towel to follow the hand into a 19 cm pot with a
3 cm vertex grid; the coverage proxy's 2 cm / 6 cm radii are untested on a real flex log; cost (feasibility.md) limits
how many runs are affordable.

## 9. Changes after review (the change rule, AUTHORING 12)

- **A slam at the set-down unseen (moderate; AUTHORING section 14 hole 21).** Old: C5
  read the pot-table force within 0.3 s of E6, and E6 needs no hand on the pot, so a landing more than 0.3 s before
  the let-go was never read (the success fake lets go at the landing, 20.00 s, so its own `pot_slammed_down` was
  caught). Probe: with the hand holding the landed pot 0.5 s longer, a
  40 N or 80 N pot-table spike at the landing kept C5 4/4 (total 100.0). New: the window runs from 0.3 s before the
  landing (the first frame of the pot-table contact run that ends at E6, not before the last of E3 / E4 / E5 that
  precedes E6) to 0.3 s after E6; a run that reaches back to that bound (the pot already resting on the table before
  the last drying event) keeps the old window, so towel presses on a resting pot are not read as a set-down. Fake
  `slam_then_hold` (60 N at the landing, let go 0.4 s later): C5 4/4 -> 0 (100.0 -> 96.0), nothing else lost;
  `pot_slammed_down` and `pot_rested_while_drying` unchanged. Success unchanged. No stored runs (pending_physics).
  taskcheck --qa --no-sim READY, 21/21 exploits, 26 tests.

### The limp towel may touch any body link (2026-11-16; review of the flex conversion; AUTHORING 14 hole 11; change rule (b))
- **Old rule:** C4 allowed only the hands on the towel.
- **New rule:** every body link may touch the limp towel (forearms, arms, torso, pelvis, legs); the chair / floor / table-top limits stay.
- **Evidence:** a real flex towel held up drapes on the forearms and body in every normal performance (as in fold_blanket
  and peel_banana). Fake `towel_on_body` (1 N forearms / upper arm / torso / thighs on the towel, 4-18 s): 94.00 before (C4 0), 100.00 after; success unchanged.

### A contact under the towel is not bare skin (2026-11-16; an open C3 item from review; change rule (a): a physics artefact of the flex towel)

- Old: C3 charged every frame of drying-hand skin on the pot in [E3, E6] (0.5 s full, 3 s zero).
- Evidence (rig: the v3 right hand's 101 collision geoms at the task's
  rest pose as one rigid body, palm down, pressed onto this task's towel (a32_cloth on a4_cloth, 15 x 23, 0.10 kg,
  r 1.5 mm, gamma 1/s) lying on a steel plate, slid +-5 / +-3 cm; no glue): at 5-8 N no geom reached the plate in 6
  configurations (yaw 0 / 15 / 30, roll -40 / 0 / 40; one and two layers). At 15 N, single layer, yaw 0, the middle
  fingertip (RightHandMiddle4) poked through the tented towel and touched the plate on 92 % of 2.5 s (7.6 % of the
  hand's normal force), 2.13-2.38 cm from the nearest vertex; a second layer half a cell over stopped it (0 %), and
  yaw 30 / roll 20 at 15-20 N did not poke through. A lone 2.1 mm or 8 mm sphere pressed with 1 N at a cell centre
  passes through. So a firm single-layer press can charge C3 for skin that a real towel keeps off the pot.
- New: a drying-hand-pot contact counts as bare skin only where no towel vertex lies within COVER_R = 3 cm of the
  contact point (derived: a point under the sheet is <= 2.09 cm in-plane from a vertex; the bare control was
  >= 3.46 cm). Known gap: a bare fingertip within 3 cm of the towel's edge is not charged.
- Fakes: `fingertip_through_towel` (the middle fingertip on the pot 2.2 cm from a vertex for ~6 s) 95.00 -> 100.00
  (C3 0 -> 5); `bare_fingers_on_pot` (fingertips 8-15 cm from the towel) stays 95.00 (C3 0); `towel_never_taken`
  31.50 unchanged; success 100.

### The palm may oppose on the handle (2026-12-04, task v4; env / rubric change rule)
- **Old rule:** the pot grasp (E3, C2, C6) was kit grasped_by with the THUMB as the only opposer.
- **Blocker (measured, a body run at 4-9 s):** the left hand's overhand handle grip (palm on top, fingers
  wrapped round and under the handle) lifts the pan 7.3 cm with only that hand on it: lifted, only-hand, >= 2 fingers and
  opposition all true, but the thumb (closed over the index) is off the handle, so E3, C2 and C6 never fire.
- **New rule:** the opposer is the thumb anywhere on the pot, or the palm when every contact of that hand lies on the
  handle (handle box + 1.5 cm). Opposed normals (>= 90 deg) are still required, so a palm pushing from one side never
  counts; E3 still needs the lift off every support, no other body part and 0.2 s held, so the lifted pan must stay in the
  hand (pushed / flicked fakes unchanged). C6 reads the grip / load over this task's held-lifted frames (the kit's own
  held_lifted is thumb-only). Precedent: burner_off_pot's handle grip and dust_bookshelf (thumb_or_palm).
- **Why more sensible:** an overhand pan-handle grip with the palm on top is how people hold a pan; the text's "by its
  handle" names no thumb.
- **Fakes:** `overhand_palm_grip` (thumb off the handle, palm opposing): 99.64 (C6 2.64 of 3: the thumb's force missing);
  old rule: E3 never. `palm_clamp_off_handle` (palm inside the wall, fingers outside, no thumb, away from the handle): no
  E3 (22.33). Success 100 unchanged; 30 tests.

### Coverage full credit at 60 % (2026-12-04, task v5; env / rubric change rule)
- **Old rule:** X3 / X4 full credit at >= 80 % of a face's 43 patches covered (0 at <= 30 %); E4 / E5 at 80 %.
- **Blocker (measured):** a floating wipe rig (no body, ideal hand path) reaches inside
  50 % at 5 s, 73 % at 10 s and 80 % only at 27.5-35.5 s; outside 47 % at 10 s, 59 % at 15 s, 80 % at 36.9 s. M3 gives the WHOLE
  task (take, both faces, set-down, hang) 30 s for full time credit and this rubric estimates 15-25 s, i.e. ~5-10 s per face. The
  80 % mark therefore asks for ~1 min of wiping by an ideal hand, 2-4x what M3 calls person-like. Body: a body run (13 strokes,
  22 s) inside 72.1 %.
- **New rule:** COVER_FULL 0.60 (COVER_ZERO 0.30 kept); E4 / E5 fire at 60 %. Everything else unchanged: a patch still needs a
  towel vertex within 2 cm on its side of the wall AND a hand-towel contact within 6 cm, after the lift (E3); the bare hand, a laid
  towel and wiping in the rack still score 0. 60 % = 26 of 43 patches per face, so both faces still need real pressed strokes over
  most of the wall (and the outside over the side walls and / or the base).
- **Fakes:** new `half_wiped` (the towel pressed over only the base / floor disc and 3 wall patches per face: reads inside 49 %,
  outside 44 %): no E4 / E5, partial X3 / X4. The success fake still reaches 100. 31 tests pass; existing fakes unchanged.
- **Why more sensible:** "dry the pot inside and out" with a towel is a 10-20 s action; the threshold now matches what a quick real
  wipe covers instead of a minute of polishing. **Premise kept:** same ADL, scene, objects and end state (pot dry on the counter,
  towel hung); only the coverage fraction that counts as "dried".

### E6 needs the pot left alone 1.0 s (2026-12-12, task v6; accepted with conditions after review)
- **E6 needs the pot left alone for 1.0 s** (`SET_HOLD_S`; `K.ev(e6_mask, after="E3", hold_s=1.0)`): upright on the table, not on the
  drainer, still, no hand on it, for >= 1 s; the event is the START of that second. Was hold 0: a 0.25 s hands-off blip during a
  re-grip (pot stood on the table to change grip) fired E6 and closed the drying window [E3, E6]. The text's end state is "set
  down and lets go"; E7 already needs 0.5 s hands-off. C5's window, X5 and the order list keep their meaning (the event frame
  is the first frame of the hold). A run that ends < 1 s after the let-go loses E6.
- Fake `regrip_blip` (hand off 0.3 s between the faces, then lifted again, inside dried, final set-down): E6 at the final
  set-down only, E4 fires (v5 rubric: E6 at the blip, no E4, 84.6).
- Installed official run re-scored: E6 59.50 -> 60.28 s; the window grows 0.8 s: M5 0.306 -> 0.368, C1 3.353 -> 3.412; nothing else.

### The pressing contact on the patch's side of the wall (2026-12-12, task v6; accepted with conditions after review)
- **The pressing contact must be on the patch's side of the pot wall, by the pot's own surface** (`press_side`, `PRESS_SIDE_M`
  1 mm), for inside AND outside patches. The hand-towel contact point (pot frame: radius rho from the axis, height z; outer wall
  radius ro(z) = r_bot + (r_top - r_bot) z / H): outside patches (outer wall, base underside) need rho >= ro(z) - 1 mm OR
  z <= 1 mm (at / below the base underside); inside patches (inner wall, floor) need rho <= ro(z) - wall + 1 mm AND
  z >= floor thickness - 1 mm. NOT a tangent-plane test at the patch: on the convex outer wall an honest press point 6 cm from the
  patch centre lies ~2 cm below the patch's tangent plane. The 6 cm press radius, the 2 cm vertex radius and the vertex's own
  side test are unchanged.
- Why: with no side test, a hand INSIDE the pan pressing the towel on the inner wall counted outside patches within 6 cm
  through the 3 mm wall wherever a towel vertex hung on the outer face (4 of the installed run's 6 outside
  patches). The premise is "pressing the towel against the metal with the palm and fingers": against that surface.
- Fakes: `press_through_wall` (hand inside, towel also on the outer face: no E5, X4 0; v5 rubric: E5, 100);
  `outside_pressed_honestly` (press points 30 deg, ~4 cm, round the wall from the pad's patch, 1 cm below its tangent plane:
  full credit); `half_wiped` now reads outside 33 % (was 44 %: wad spill over the rim pressed from inside no longer counts).
- Installed official run re-scored: outside 6 -> 4 of 43 (X4 0 both), inside 31 of 43 unchanged (X3 12). Total 67.03 -> 67.16
  (all of it from the E6 hold window).
