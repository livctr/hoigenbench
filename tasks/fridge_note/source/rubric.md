# fridge_note (ADL-080 "Write a note and stick it on the fridge"): rubric specification

2026-11-15. STATUS **pending_physics** (the click pen's toggle and the sub-gram adhesive note).
Implementation: tasks/fridge_note/rubric.py; fakes: tasks/fridge_note/fakes.py; tests: tests/test_rubric_fridge_note.py.
100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

- **Logged today** (built scene): objects `pad` (rigid block, catalog.d/A19.yaml), `door` (a4_static board; constants
  regions.face.box_world, quat), table, chair.
- **Planned**: object `pen` (a19_click_pen; constants tip_local; `extra/pen_tip` = the tip's extension, m) and object
  `note` (a19_sticky_note; frame z = the front face's normal; constants size). Fakes graft them onto the rest log.
- **Derived signals.** Written cells = distinct 3 mm cells of the note's face (note frame) visited by the tip while it
  is out (>= 1.2 mm), on the face (<= 1.5 mm off it) and the pen in a hand, accumulated. On the door = the note's front
  normal within 15 deg of the board's outward normal, its centre <= 3 mm off the face plane and inside the face, moving
  < 1 cm/s.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | Pen in hand | a hand link touches the pen |
| E2 | Pen clicked open | tip >= 1.2 mm, a hand on the pen in the 0.5 s before |
| E3 | Note written | after E2: written cells >= 20 |
| E4 | Pen clicked closed | after E3: tip <= 0.3 mm for 0.3 s, a hand on the pen in the 0.5 s before |
| E5 | Note peeled | after E3: the note >= 2 cm from its start, a hand on it in the 0.5 s before |
| E6 | Note on the door | after E5: on the door with no hand on the note for 1 s; a hand on it in the 2 s before |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<E3, E3<E4, E3<E5<E6 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | E1 -> E6: full <= 40 s, 0 at 80 s |
| M4 | 6 | plausible motion | K.check_plausibility, x progress |
| M5 | 4 | smooth carry to the door | LDLJ of the note hand from E5 to the note within 1 cm of the face: full >= -6, 0 at -12; gate E6 |
| M6 | 5 | smooth first reach | LDLJ from the first hand's onset to its first touch |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 8 | pen in a finger grip while writing | K.grasped_by(writing hand, pen) on the writing frames (first written frame to E3); full >= 80 %; gate E3 |
| C2 | 5 | pad steadied while writing | the other hand on the pad on the writing frames; full >= 50 %; gate E3 |
| C3 | 7 | note pressed onto the door | the largest per-frame NET hand force into the board (force x normal, hole 2) in the 2 s before E6: 0 at 0.5 N, full >= 2 N; gate E6 |
| C4 | 10 | nothing else touched | hands on pen, note, pad, board, table top; forearms on the board (hole 18); x progress |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 5 | pen clicked open | E2 |
| X2 | 12 | a short note written | E3 |
| X3 | 6 | pen clicked closed | E4 |
| X4 | 8 | note peeled off | E5 |
| X5 | 14 | **note stuck flat on the door** (the success criterion) | E6 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The pen touched and left (`touch_only`): 8.0.
- Writing needs the tip out on the note's face and the pen in hand; it is counted as cells covered, so a wiggle on one
  spot (`scribble_in_place`, 16.8: hole 3) or writing on the table (`written_off_note`, 16.8) does not count; an
  unclicked pen writes nothing (`pen_never_clicked`, 8.0), and an unwritten note does not count as stuck.
- The note must hold alone: `hand_holds_note` (67.2: hole 9), `note_dropped` (67.2), `note_crooked` (67.2: only the
  strip on the board), `written_side_in` (67.2). `note_not_peeled` 55.4; `pen_left_open` 90.2 (X3 only).
- Holes: 1 / 8 `touch_only`; 2 in C3 (net force into the board); 3 `scribble_in_place`; 5 / 14.1 `mirrored` (100); 9
  `hand_holds_note`; 18 in C4. Holes 4, 6, 7, 10-17 do not apply or are covered (no release-height item; the starts
  are drawn with a gap check; the note must arrive by a hand (pressed in the 2 s before); no displacement item; no limp
  item draping on links; no tool stroke).
- Manner fakes: `light_press` (C3), `pad_not_steadied` (C2), `pen_in_fist` (C1), `slow` (M3 only).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, TOUCH_S, PRESS_S | 0.3 / 0.5 / 2 s | chosen | |
| TIP_OUT / TIP_IN | 1.2 / 0.3 mm | chosen | planned tip travel 1.5 mm (estimate) |
| CELL, CELLS_MIN, TIP_H | 3 mm, 20 cells, 1.5 mm | chosen | a four-letter word in 8 mm letters covers ~25 cells (fake) |
| PEEL_M | 2 cm | chosen | |
| FLAT, FACE_D, STAY_S, STILL_V | 15 deg, 3 mm, 1 s, 1 cm/s | chosen | |
| PRESS_N | 0.5 / 2 N | estimate / chosen | a pressure-sensitive strip needs a firm press (estimate) |
| GRIP_FULL, STEADY_FULL | 80 %, 50 % | chosen | |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's check_smoothness defaults |
| TIME_FULL / ZERO | 40 / 80 s | estimate / chosen | a person ~20-30 s; no timed data found |
| scene: board 0.50 x 0.45 m, face at 0.23 m; pad 76 x 76 x 12 mm, 40 g | | estimate | catalog.d/A19.yaml (Post-it 3 x 3 in, U) |
| planned pen 140 x 10 mm, 10 g, click 4 N; note 0.45 g, strip 15 mm, adhesion 0.3 N | | estimate | |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-6.

## 7. Lessons applied

floss_cut / toothpaste_brush (mechanism events need a hand on the moving part); AUTHORING 14 as in section 4 (hole 2's
net-force rule for the press; hole 3's net-progress lesson as coverage cells instead of path length).

## 8. Feasibility status

No body has passed any item. The board and pad build and rest; the pen and the note are planned (feasibility.md).
