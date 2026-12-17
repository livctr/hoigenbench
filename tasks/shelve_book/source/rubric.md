# shelve_book rubric (ADL-072 "Shelve a book on the bookshelf")

DRAFT v1 (2026-11-14). Implements tasks/shelve_book/rubric.py; the text is text.md. Structure as
tasks/tv_remote/source/rubric.md. 100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

**Logged:** the body links; objects `book`, `nb_l1..nb_l3`, `nb_r1..nb_r3` (the row; `nb_l3` and `nb_r1` bound the
gap); entities the same plus `hutch` (the static bookcase). Constants: the hutch's bottom board top and front normal;
the book's catalog body box (half sizes 0.1175 x 0.08 x 0.014 m, centre 14 mm above the frame) and its spine side (-y of
the book frame).

**Derived signals** (per frame, from the logged poses):
- box centre, the head-tail axis (book x), the spine normal (book -y), the lowest corner's z, the spine point;
- upright = |head-tail axis . z| >= cos 15 deg;
- on the board = the lowest corner within -5 / +10 mm of the board top;
- in the gap = the box centre between the centres of `nb_l3` and `nb_r1` along the row, and within the book's
  half-depth of their mean centre front-to-back;
- spine out = spine normal . the hutch's front normal >= cos 30 deg; flush = the spine point within 3 cm (along the
  front normal) of the mean of the two bounding books' spine points;
- held_by = one hand's grasp (K.grasped_by: thumb opposing >= 2 long fingers) & only that hand touches the book & >= 3
  cm over its start, touching neither the table, the row nor the hutch;
- carry window = from the held run before E3 to the first book contact with the row or the hutch (the insertion
  start), or E5.

**Events:**

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a wrist above the table top |
| E2 | book grasped | a hand's grasp of the book, >= 0.2 s |
| E3 | book lifted | after E2: held_by > 0 for >= 0.2 s |
| E4 | turned upright in the hand | after E3: upright while the lifting hand grasps it |
| E5 | book in the gap | after E3: in the gap, upright, on the board, still, no hand on it, >= 0.2 s |
| E6 | hands home | after E5: both wrists within 5 cm and 30 deg of t = 0, still |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 5 | the phases in order | fraction of E1 < E2 < E3 < E4 < E5 < E6 |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 3 | person-like time | first hand onset (either hand) to E6: full <= 15 s, 0 at 30 s |
| M4 | 5 | carried to the bookcase in one smooth movement | ramp(LDLJ of the lifting wrist over the carry window; full >= -6, 0 at -12) |
| M5 | 5 | physically plausible motion | K.check_plausibility with the book, the hutch and the row as objects; x progress |
| M6 | 2 | the hand reaches directly for the book | wrist path / straight line from its onset to E2: full <= 1.6, 0 at 2.5 |
| M7 | 3 | both hands return | E6 -> 1, else the mean of K.check_home per hand; gated on E5 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | held in the hand from the lift to the row | (grasp holds >= 95 % of [E3, insertion start) + book on the table <= 1 % of it) / 2 |
| C2 | 5 | person-like grip | band(grip / load over the held carry frames; 2.0, 4.5, 6.2, 12.0) |
| C3 | 6 | only the hands touch the book, the row and the bookcase | K.check_allowed_contacts: hands -> book, row, hutch, table top; forearms -> table top, hutch top; seated defaults; x progress |
| C4 | 4 | slid in, not forced | peak book-row / book-hutch contact force from the insertion start to the release: full <= 20 N, 0 at 50 N |
| C5 | 4 | the neighbours at most nudged | the row's largest displacement over the episode: full <= 1.5 cm, 0 at 5 cm; 0 if the book was never lifted |
| C6 | 4 | grasped without being slid around first | the book's centre displacement before the grasp closes: full <= 2 cm, 0 at 5 cm |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 7 | "Pick up the book" | E3 |
| X2 | 15 | "Book upright in the gap" | E5 and, at the last frame, in the gap, upright, on the board, hands off |
| X3 | 6 | "spine facing out" (and in line) | for a book in the gap at the end: (spine out + flush) / 2 |
| X4 | 7 | "neighbors still upright" | every row book within 10 deg of its start tilt and moved < 5 cm at the end; gated on E3 |
| X5 | 5 | carried, not dragged | the book touches the table on <= 1 % of [E3, insertion start); gated on E3 |
| X6 | 5 | the row's success criterion | X2 & spine out & flush & X4 at the end; gated on E3 |

## 4. Gating and anti-exploit

- Doing nothing: M2 / M5 / C3 take the progress multiplier; M7 is gated on E5; X4-X6 on E3 (doing nothing leaves the
  row upright); every other item needs an event. Real 3 s null run 0.0; fake 30 s null 0.
- The book counts only if lifted in one hand's grasp: pushed, flicked or slid books earn nothing of X1 / X2 / X6
  (fakes `push_instead_of_grasp` <= 6, `flicked` <= 10, `never_lifted` <= 25).
- "In the gap" needs the book standing on the board between the gap's two books: a book laid flat in front of the gap
  (`laid_flat`) or set on the table (`carried_past`) does not count.
- Spine and flush are separate halves of X3: spine to the back loses both (`spine_in`), sticking out 5 cm loses the
  flush half and X6 (`sticking_out`).
- A toppled neighbour loses X4 and X6 (`toppled_neighbour`); a neighbour shoved 6 cm along the row loses C5, X4, X6
  (`shoved_neighbour`).
- Manner never gates: grip, insertion force, sliding before the grasp, dragging, time lose only their own items
  (`crushing_grip`, `forced_in`, `slid_first`, `dragged`, `slow`). Either hand may shelve it (`left_hand` >= 90).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, LIFT_M | 0.2 s, 3 cm | chosen | as drink_water / tv_remote |
| UPRIGHT_DEG | 15 deg | chosen | a shelved book leans < 5 deg against its neighbours; 15 tolerates a slight lean in the 7 mm clearance |
| SPINE_DEG | 30 deg | chosen | a book in a 35 mm gap can turn about its vertical axis by asin(7 / 160) ~ 2.5 deg at most once in; 30 deg judges the intent while it is being placed |
| FLUSH_M | 3 cm | chosen | "in line with the row": a person pushes the spine roughly flush; 3 cm is about a finger's width |
| BOARD_DZ | -5 / +10 mm | chosen | standing on the board, not resting on a neighbour or the bookends |
| NB_TILT_DEG, NB_MOVE_M | 10 deg, 5 cm | chosen | "still upright": toppled or pulled out vs nudged |
| NUDGE_FULL / ZERO | 1.5 / 5 cm | chosen | the 0.5 mm spacing and 7 mm clearance let the row shift a few mm; 1.5 cm is a nudge |
| INSERT_F_FULL / ZERO | 20 / 50 N | chosen | ~3x / 8x the book's 6.4 N weight; the grip itself is C2's |
| PUSH_FULL / ZERO | 2 / 5 cm | chosen | tilting the book up by an edge moves its centre < 1 cm |
| TIME_FULL / ZERO | 15 / 30 s | chosen | an estimate of a person's ~6-8 s (reach-grasp-transport ~3-4 s, cf. Alt Murphy et al. 2006's 6.84 s drinking sequence, plus the insertion); no timed study of shelving found |
| GRIP_BAND | 2.0 / 4.5-6.2 / 12.0 | derived / chosen | grip-load v2 (Flanagan & Wing 1997 two-digit GF/LF) |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's defaults |
| HELD_FRAC, SUPPORT_FRAC | 95 %, 1 % | chosen | as the template |
| PATH_FULL / ZERO | 1.6 / 2.5 | chosen | as tv_remote M6 |

## 6. Assumptions from ambiguous text

text.md "Ambiguities and readings": (1) either hand moves the book, the other may steady the row; (2) "pick up" =
lifted in one hand's grasp, tilting allowed, sliding not; (3) "upright" = head-tail axis within 15 deg of vertical,
head up or down (the Motion text matches since task v2); (4) "into the gap" = standing on the board between the gap's two books; (5) "spine facing out" =
within 30 deg and within 3 cm of the row's spine line; (6) neighbours within 10 deg / 5 cm; (7) no regrasp prescribed;
(8) "original position" = the t = 0 wrist pose.

## 7. Lessons applied, and the fakes

- Required contacts reach-checked first (all A / B); the row moved to the bottom board when the draft's tiers were too
  low for the book.
- The insertion force is measured on the book-row contacts, not the hand's summed grip (a 5x grip on a 0.65 kg book is
  32 N, which a hand-force cap would have punished as "forcing").
- The carry window ends where the insertion starts, so the insertion's own contacts never count as a drag.
- Fakes (tasks/shelve_book/fakes.py): success 100.0; null 0; 16 exploits / manner fakes; tests 20 pass.

## 8. Feasibility status

No policy has run this task; every item is unpassed (source/feasibility.md).

## 9. Changes

- **Task v2 (2026-11-22; rule (b) with (a) evidence; text only).** *Old:* the Motion
  text said "turn it upright, head up" while reading 3 (and the rubric's UPRIGHT_DEG on |axis z|) already accepted head
  down. *New:* "turn it upright (head up, or head down: reading 3)" plus adaptation 5. ADL-072 asks only "slide it upright
  into the gap, spine facing out" (head up was the author's addition); a plan IK check:
  the head-up hold at the table edge needs the R forearm past its supination limit (pinned at -82 deg, 25-138 mm off),
  head down (palm down, thumb under the overhang) solves at 0.0 mm at the table and 0.1 mm at the gap. Scoring unchanged.
