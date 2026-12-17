# dust_bookshelf (ADL-066): rubric

2026-11-15. Implements
tasks/dust_bookshelf/rubric.py; text.md is the text the model reads. Structure as tasks/tv_remote/source/rubric.md.

## 0. Primitives

Logged: entities `duster` (handle + head), `hutch` (static two-shelf bookcase), `holder` (static tube), `mug`, `can`,
`glass`, `can_2`, `table`, `chair`; object frames duster (handle end, z up the handle) and the four items.
Scene constants: hutch pos / quat, interior box (between the sides, front edge to the back panel), boards' z_top_world
(the lower two are the shelves); holder pos; items' radii (catalog).

Derived signals:
- free cells(k): 2 cm cells of shelf k's interior minus discs of radius (item radius + 3 cm) around the items standing
  on that shelf at t = 0 (207 cells on each shelf at the official start; a recount, the earlier 189 / ~195 was
  stale);
- head contacts: per frame the force-weighted duster-hutch contact point (> 0.01 N), on shelf k when within 12 mm of its
  top and inside the interior, made by the head when its duster-frame z >= 0.18 m, valid when the duster is grasped;
- coverage(k, t): share of free cells within 3 cm of a valid head contact point up to t (cumulative);
- in_holder(t): duster origin <= 6 mm (xy) from the holder axis, its z within 1 cm of the start, tilt <= 15 deg.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | duster grasped | K.grasped_by(holder hand, opposer thumb or palm: section 9) held >= 0.2 s (holder hand = the first to grasp) |
| E3 | out of the holder | after E2: K.held_lifted(holder hand, duster, 9 cm) (the handle's end above the 8 cm tube) |
| E4 | lower shelf dusted | after E3: coverage(0) >= 70 % and band(0) >= 50 % (section 9) |
| E5 | upper shelf dusted | after E3: coverage(1) >= 70 % and band(1) >= 50 % |
| E6 | back in the holder | after E3: in_holder & still (0.5 s), a hand on the duster within 0.1 s of the start of that in-holder run |
| E7 | let go | after E6: no hand on the duster for >= 0.2 s |
| E8 | hands home | after E7: both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | steps in order | fraction of E1<E2, E2<E3, E3<E4, E3<E5, E4<E6, E5<E6, E6<E7, E7<E8 |
| M2 | 2 | stays seated | K.check_seated, x progress |
| M3 | 3 | person-like time | first onset -> E7: full <= 30 s, 0 at 60 s |
| M4 | 6 | plausible motion | K.check_plausibility (duster + items; the holder hand's reach), x progress |
| M5 | 2 | reaches toward the duster | K.check_path_ratio(holder hand, E2) |
| M6 | 4 | "returns to the lap" | mean of K.check_home(R), K.check_home(L); gate E7 |
| M7 | 4 | "the other hand stays resting on the lap" | K.check_idle_hand(the other hand); gate E3 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 8 | in the hand from taking out to putting back | grasped share of (E3, E6): full >= 95 %, 0 at 70 %; gate E3 |
| C2 | 5 | held "by its handle" | share of the holder hand's contact frames on the duster at duster-frame z < 0.18 m (lift -> return): full >= 90 %, 0 at 50 % |
| C3 | 6 | nothing else touched | K.check_allowed_contacts: hands on duster, holder, hutch, table top; forearms on table top, hutch; upper arms on the hutch (section 9); seated defaults; x progress |
| C4 | 5 | brushes "lightly" | 95th percentile duster-hutch force over valid shelf-contact frames: full <= 5 N, 0 at 20 N |
| C5 | 3 | brushed with the head | share of valid shelf-contact frames made by the head: full >= 90 %, 0 at 50 % |
| C6 | 3 | lowered gently into the holder | peak duster-holder force from 0.3 s before the in-holder run that ends in E6 (the touchdown) to the let-go E7 (at least E6 + 0.3 s; section 9): full <= 5 N, 0 at 20 N |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 5 | taken out of its holder | E3 |
| X2 | 12 | lower shelf dusted around and between its items | coverage(0) at the end: full >= 70 %, 0 at 30 %, x band(0) at the end: full >= 50 %, 0 at 10 % (section 9); gate E3 |
| X3 | 12 | upper shelf dusted around and between its items | coverage(1) x band(1), same ramps; gate E3 |
| X4 | 8 | items undisturbed | share of the 4 items ending <= 5 mm / 5 deg from their start and never tipped > 30 deg; gate: a shelf >= 30 % dusted |
| X5 | 8 | back in its holder | E6, E7, in_holder at the end, no hand on it at the end; gate E3 |

## 4. Gating and anti-exploit

- Doing nothing: every item is gated, event-based or x progress (null fake 0.0; real null run 0.0).
- Coverage counts only the HEAD's contacts with a shelf while the duster is GRASPED: strokes in the air
  (air_dusting), a duster passing without contact (no_duster_contact), the handle (dusted_with_handle) or a duster
  lying or sliding on its own earn nothing.
- No cliff: the coverage items are ramps; E4 / E5 serve only the order item. Between the items (section 9):
  front_only brushes 74 % of the free area of the 20 cm bookcase but only the band's front row (25 %): X2 / X3 x 0.375,
  total 79.5, no E4 / E5; one pass along the items' centre line (one_between_pass) meets the band (66 %, total 100).
- Recurring holes (AUTHORING 14): 1 X4 gated on real dusting (>= 30 % of a shelf), X5 on E3; 2 C4 is a press force of
  one object on another (magnitude is the press), no hand-force item; 3 coverage is a set of cells, not a sum of
  increments (wiggling in place covers nothing new); 4 E7 is the first 0.2 s hand-free run after E6; 5 the grasp shape
  never gates (held_by_head loses only C2); 6 starts move items by <= 1 cm with >= 1 cm clearance, --starts checks them;
  7 E6 needs a hand at the moment it comes to rest (dropped_into_holder); 8 X4 gated on dusting; 9 X5 needs E7 and no
  hand at the end (never_let_go); 10 no "not moved" item on the duster; 11 / 12 not applicable; 18 upper arms
  allowed on the bookcase (upper_arm_on_bookcase, section 9); 21 / 24 C6 reads from the touchdown to the let-go
  (jammed_after_seated, section 9).
- Either hand (14.1): other_hand (the left does it) scores 100; the idle hand is the other one.

Fakes (fakes.py EXPLOITS, all pass): push_instead_of_grasp, other_hand, air_dusting, no_duster_contact,
dusted_with_handle, held_by_head, upper_skipped, front_only, item_knocked, dropped_into_holder, laid_on_table,
never_let_go, heavy_press, slow, no_return, idle_hand_wanders; added with the section 9 changes: jammed_after_seated, upper_arm_on_bookcase,
one_between_pass, fist_thumb_on_fingers,
palm_and_fingers_one_side.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| LIFT_OUT_M | 9 cm | derived | the 8 cm tube + 1 cm |
| CELL_M, BRUSH_R | 2 cm, 3 cm | chosen / derived | BRUSH_R = half the head's 70 mm width |
| ITEM_MARGIN | 3 cm | derived | as BRUSH_R |
| COVER | 70 % / 30 % | chosen | text reading 2 |
| BAND_DY | 2 cm | chosen | section 9: the between-items band starts 2 cm in front of the items' centre line |
| BAND | 50 % / 10 % | chosen | section 9: share of the between-items band brushed |
| BOARD_DZ | 12 mm | chosen | |
| HEAD_Z | 0.18 m | derived | catalog.d/A11 handle length |
| head / handle shares | 90 % / 50 % | chosen | |
| PRESS | 5 / 20 N | chosen | light brushing; the duster weighs 0.6 N |
| item limits | 5 mm, 5 deg, 30 deg tip | chosen | text reading 4 |
| in-holder | 6 mm, 1 cm, 15 deg | derived / chosen | tube clearance 1.5 mm + tilt |
| TOUCHDOWN_S | 0.1 s | chosen | the shared set-down rule |
| CARRY | 95 % / 70 % | chosen | |
| SETDOWN | 5 / 20 N | chosen | |
| SETDOWN_WIN_S | 0.3 s | chosen | C6: margin before the touchdown (section 9) |
| TIME | 30 / 60 s | estimate / chosen | step sum ~15-20 s; no timed human data |
| HOME | 5 / 20 cm, 30 deg | chosen | as drink_water / tv_remote |
| scene: hutch, items, holder | see task.yaml / builders | estimate | the book_hutch / holder_cup builders |
| scene: hand duster 0.33 m, 60 g | catalog.d/A11.yaml | estimate (U listings) | |

## 6. Assumptions from ambiguous text

text.md "## Ambiguities and readings" (9): which grasp; "run it along each shelf" (coverage >= 70 %); "free area";
"around the items" / undisturbed; "lightly"; "return to its holder"; "each shelf" (the two inside); which hand;
"original position".

## 7. Lessons applied

The reach finding (the long duster at the wrist's limits) -> the short duster; coverage of a free area as in
wipe_spill / burner_stir's anti-air rule (contacts while held); the shared set-down and release rules; either hand (14.1);
ramps instead of cliffs.

## 8. Feasibility status

Reach and rigs in source/feasibility.md. Items no body has passed yet: everything after E2. No grasp-library planner
targets a duster standing in a narrow tube (the power family's handle wrap is the nearest); dusting strokes have not
been run by any policy. Feasibility.md s.6: a 70 x 150 mm head can brush at most 185 of the 207 free cells (89 %;
169-177 with the right hand's yaw schedules), so COVER_FULL 70 % stays (no change). A hand-stand-in rig along a planned
path reaches 72.5-82 % per shelf at the official start (72.5-75.4 % with the reach-friendlier yaws of path 3; 65.7-74.9 %,
mean 70.9 %, over the 8 scoring starts) with the contact p95 0.7-1.4 N and the items still (< 0.1 mm). The seated reach
of the grips in the corridor between the items is unresolved (feasibility.md 6.4: A / B at some points, D at others).

## 9. Rubric changes after review

- **C6 reads from the touchdown to the let-go (2026-11-16, review before registration; AUTHORING 14 holes 21 / 24).** Old: C6 read the peak
  duster-holder force within +-0.3 s of E6 (the first still frame in the holder). The hand stays on the duster until E7
  (0.43 s after E6 in the success fake), so a press or jam after it rests was not read: a 40 N record 0.32-0.40 s
  after E6, the hand still on it, kept C6 3 / 3. New: the window runs from 0.3 s before the start of the in-holder run
  that ends in E6 (the touchdown) to the let-go E7 (at least E6 + 0.3 s). Evidence: fake `jammed_after_seated`
  100.00 -> 97.00 (C6 3 -> 0); success and the other 16 fakes unchanged. Threshold unchanged (5 / 20 N, chosen).
- **Upper arms allowed on the bookcase (2026-11-16; AUTHORING 14 hole 18, rule (b)).** Old: C3 allowed the forearms but not the upper
  arms on the bookcase. Reaching into a 24 cm deep shelf under the upper board (its front edge at 0.98 m, near seated
  shoulder height) or into the corridor between the items (62-66 deg trunk flexion in the seated planner) can rest the
  upper arm on the board's front edge or a side panel, as people do. New: RightArm / LeftArm allowed on the hutch
  (shoulder, floor and other furniture limits unchanged). Evidence: fake `upper_arm_on_bookcase` (5 N for 1 s)
  96.14 -> 100.00 (C3 2.14 -> 6).
- **A between-items band (2026-11-22; AUTHORING 14 hole: a false
  positive, stricter, not a loosening).** Old: X2 / X3 and E4 / E5 read only the share of a shelf's whole free area.
  Task v2 (20 cm bookcase) shrank the free area 212 -> 166 cells, so the open front strip alone is 74 % of it and
  `front_only` (never between the items) took full X2 / X3 and E4 / E5 (total 100.0), though the text asks for
  "between and around the items". New: a between-items band per shelf = free cells whose bookcase-frame x lies between
  the two items' exclusion discs and whose y is >= the items' centre line - 2 cm (to the back panel), from the items'
  start poses (32 cells at the official start). X2 / X3 = ramp(coverage, 70 / 30 %) x ramp(band, 50 / 10 %); E4 / E5
  need coverage >= 70 % and band >= 50 %. Evidence: the sim rig path v2 (feasibility s.9-10)
  brushes 25 / 32 (lower) and 24 / 32 (upper) band cells with 75.3 / 74.7 % overall: full
  credit; success fake 86 % / band 88 %: 100.0; one pass along the items' centre line (one_between_pass) band 66 %:
  100.0; front_only 100.0 -> 79.5 (band 25 %, the front row only; no E4 / E5). Thresholds chosen; COVER unchanged.
  Task v3. Tests 23 / 23.
- **The palm may oppose the fingers (2026-11-23; AUTHORING 12 rule (b)).** Old: "duster
  grasped" (E2, E3's held_lifted, C1's share, the "held" condition of the coverage in X2 / X3 / E4 / E5) used
  K.grasped_by with the default opposer "thumb": a thumb link on the duster, opposing >= 2 fingers. New: opposer
  "thumb_or_palm" (rubric.py OPPOSER; the library option of dog_food_bowl, burner_off_pot, lamp_bulb, hair_dryer).
  Unchanged: >= 2 long fingers on the duster, opposer and fingers >= 90 deg apart, held >= 0.2 s, every threshold.
  Why: the text asks only "by its handle" and reading 1 leaves the grasp open; a fist round a 20 mm handle is opposed by
  the palm with the thumb lying on the fingers, which is how people commonly hold a thin handle. E2's own description
  already read "thumb or palm opposing >= 2 fingers"; the code did not follow it. Evidence (sim, official start,
  audit OK): the duster is lifted out and held 4 s by palm 11 N + fingers (thumb rule 0.00-0.05 of the frames, thumb or
  palm 1.00, palm 117-175 deg from the fingers); 29 835 thumb postures put the thumb pad on the handle nowhere without
  passing through the index. Not a policy fit: the duster is held firmly; only the named opposer differed.
  Fakes: fist_thumb_on_fingers (no thumb contact, palm opposes) 1.6 (E1 only) -> 100.0; guard
  palm_and_fingers_one_side (palm and fingers from the same side, no thumb, same motion) 1.6, no E2; push_instead_of_grasp
  1.6, held_by_head 95.0 and all others unchanged. Stored run re-scored: 30.83 -> 60.09
  (E1-E3, E5). Task v4. Tests 25 / 25.
