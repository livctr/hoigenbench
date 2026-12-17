# Rubric: open a book to the bookmarked page (ADL-029, task open_book), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-029 ("Open the book at the bookmark, remove the
bookmark and lay it beside the book, and leave the book open flat." Success: "Book open flat to the bookmarked pages;
bookmark out."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_open_book.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the drink_water / tv_remote split). Every check runs on the log.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `book` (the spine body, which lies ON the hinge axis) and
`bookmark`; contact entities `book_front`, `book_g1`..`book_g8` (leaf groups, e1 = the first pages), `book_back`,
`book_spine`, `bookmark`, `table`, `chair`, `floor`; the book's state `extra/book_hinge` (9 angles, rad: e0 front board,
e1..e8 groups; 0 = closed, pi = turned over to the left) and `extra/book_bend` (8 elastic-hinge angles, one per
group). Contacts as drink_water: body links > 0.5 N in cleaned episodes; object-object / object-furniture 0.01 N.

**Scene constants** (constants.json, from hoigenbench/sim/objects/a4_book.py): board size `Wb x Lb`, `n_groups` 8,
`bookmark_after` k = 5 (the bookmark lies between e5 and e6), `elements` (names, entities).

**Derived signals**
- upper half U = e0..e5 (cover + the groups above the bookmark), lower half L = e6..e8.
- `open_at(a)` = min angle of U >= a and max angle of L <= 10 deg.
- `outline_dist` = distance of the bookmark's centre outside the open book's outline (in the spine body's frame:
  x in [-Wb, Wb], y in [-Lb/2, Lb/2]; negative inside).
- `pinch(side, bookmark)` = the kit's grasped_by with >= 1 long finger opposing the thumb (thumb + finger on opposite
  faces of the card).

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist z > table top |
| E2 | Book opened at the bookmark | the first frame `open_at(30 deg)` begins whose rise (from the last frame U was below 5 deg) had a hand on the bookmark or a U element on >= 50 % of its frames (CHOICE 3, amended) |
| E3 | Book open flat at the bookmark | after E2: `open_at(165 deg)` held 0.5 s |
| E4 | Bookmark out | after E2: in (or within 0.3 s of) a pinch that STARTED after E2; centre >= 2.5 cm outside the outline; not touching the book (CHOICE 4) |
| E5 | Bookmark laid beside | after E4: on the table, untouched, off the book, centre within 20 cm of the outline, still 0.5 s |
| E6 | Book left open flat | after E3 (and after E5 when it fired): `open_at(165 deg)` with no body link on the book for 1 s |
| E7 | R hand home | after E6: R wrist within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | fraction of 7: E1<E2, E2<E3, E2<E4, E4<E5, E3<E6, E5<E6, E6<E7 (the bookmark may come out before the half is laid flat) |
| M2 | 2 | The person stays seated | x p. kit check_seated (pelvis on the seat >= 98 %, <= 10 cm) |
| M3 | 3 | Person-like time | ramp(onset -> E7; 12 s -> 24 s) |
| M4 | 5 | Physically plausible motion | x p. kit check_plausibility (joint limits, penetration incl. book and bookmark, self-penetration, speed caps, reach LDLJ) |
| M5 | 2 | "reaches to the right edge of the book" | kit path ratio, onset -> E2 (1.6 -> 2.5) |
| M6 | 2 | turned "in one continuous movement" | kit smoothness of the R wrist over [E2, E3] (LDLJ -6 -> -12) |
| M7 | 3 | "return to the lap" | Gate E6. kit check_home (5 -> 20 cm) |
| M8 | 3 | "without moving the book" | Gate E2. ramp(max book displacement on the table; 2 cm -> 6 cm) |

## 2. Contact (30 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | thumb and index "take hold of the bookmark's end and lift it" | in the 1 s before E2: a right-hand pinch on the bookmark -> 1; the right hand on a U element (lifting the pages) -> 0.5; else 0 (CHOICE 2) |
| C2 | 6 | thumb and index "pull it out" | binary: a right-hand pinch on the bookmark in the 0.3 s before E4 |
| C3 | 6 | only the hands touch book and bookmark; nothing else touched | x p. kit allowed contacts: R hand -> book, bookmark, table top; L hand -> book, table top; seated defaults |
| C4 | 4 | person-like force on the book | peak RIGHT-hand force on the book over [E1, E3] (opening and turning; the left hand's allowed hold-flat press is not judged): ramp(10 N -> 30 N) |
| C5 | 4 | "lay them down gently" | the U half's angular speed where it reaches 165 deg: ramp(180 -> 720 deg/s) |
| C6 | 4 | hands "let go"; the book stays open | binary: E6 |

## 3. Manipulation (45 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 8 | the book is opened at the bookmark | binary: E2 |
| X2 | 15 | **success**: open flat at the bookmarked pages at the end | binary at the last frame: `open_at(165 deg)` |
| X3 | 10 | **success**: bookmark out and beside the book at the end | 0.5 out (E4 fired, and at the end >= 2.5 cm outside, off the book) + 0.5 beside (on the table, within 20 cm, untouched) |
| X4 | 5 | pages not creased | Gate E2. ramp(max group bend; 30 -> 60 deg) |
| X5 | 4 | opened directly at the bookmark | Gate E2. binary: before E2 no other split opened (an element >= 20 deg with its neighbour < 10 deg) (CHOICE 1) |
| X6 | 3 | end state: in place, open flat, hands off | Gate X1. 1/3 each at the last frame (book within 3 cm of its start) |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test). Hygiene items (M2, M4, C3) x p; return, displacement, page care and directness are
  gated on an event doing nothing cannot fire (M7: E6; M8, X4, X5: E2; X6: X1).
- **The book's logged state is re-checked**: E2 needs a hand on the bookmark or the turned pages at the moment the book
  first opens at the bookmark (CHOICE 3): a book that opens with no hand on it, then is touched, never fires E2
  (fake `pages_open_by_themselves`).
- **Each event is gated on its action**: E4 needs a pinch since the opening (a bookmark shoved off the page by the palm
  never counts: fake `bookmark_shoved_out`); E5 needs E4; E6 needs E3 and E5 and no hand on the book.
- Opening at the wrong split never fires E2 / E3 and loses X1 / X2 (fake `opened_at_the_wrong_page`); opening
  elsewhere first, then at the bookmark, loses only X5 (fake `opened_elsewhere_first`).
- Chains: X2 / X3 are end states, scored whatever the path; manner items (C1, C2, C4, C5, X4, M3, M5, M6) score
  whenever their action happened and never gate an event.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Opened / open flat / other half closed | 30 / 165 / 10 deg | chosen | flat = the turned half lies on the table (~180 in the model) |
| Split elsewhere (X5) | 20 deg vs < 10 deg | chosen | |
| Hand on the pages during the opening (E2) | >= 50 % of the rise from 5 deg | chosen | CHOICE 3 |
| Removal pinch window (E4) | 0.3 s | chosen | as C2 |
| Held flat / left open / still | 0.5 / 1.0 / 0.5 s | chosen | "leave the book open flat" |
| Bookmark out / beside | 2.5 cm outside / within 20 cm | chosen | half the card's width; "beside" |
| Time band M3 | 12 s full, 0 at 24 s | estimate / chosen | open a book ~2-4 s (estimate); Jebsen-Taylor page turning 4.0-4.3 s for 5 cards, dominant hand, age 20-59 (Jebsen et al. 1969, Arch Phys Med Rehabil 50:311-319, V-cit via Shirley Ryan AbilityLab); reach + open + turn + remove + place + return ~8 s estimate |
| Hand force on the book C4 | 10 N full, 0 at 30 N | chosen | a page group weighs ~0.7 N, the upper half ~4 N |
| Landing speed C5 | 180 deg/s full, 0 at 720 | chosen | "lay down gently" |
| Page bend X4 | 30 deg full, 0 at 60 | chosen | |
| Book displacement M8 / X6 | 2 cm full, 0 at 6; 3 cm | chosen | "without moving the book" |
| Path ratio, smoothness, home, plausibility, seated, allowed contacts | kit defaults | chosen / placeholder | hoigenbench/taskkit/rubric.py (drink_water CHOICE 6, 7, 10) |

Scene numbers: a4_book.py docstring (trim 6 x 9 in; 200 leaves of 80 g/m2 at 0.12 mm; 2 mm greyboard 1260 g/m2, Eska
datasheet V; paper bending stiffness 0.22 mN m per unit width across the grain, derived from the MMBLOOM 80 g/m2
datasheet V; paper-paper friction 0.7, Alarcon et al. 2016 PRL V; bookmark 51 x 152 x 0.4 mm, 2 g).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. "Open at the bookmark" = the U half turned together; X5 asks for it directly (CHOICE 1).
2. Open flat = U >= 165 deg, L <= 10 deg, staying so for 1 s with no hand.
3. Bookmark beside = off the book, within 20 cm of its outline, untouched, any side.
4. The right hand acts; the left may hold the left half flat (allowed contact) or rest.
5. Opening by the bookmark's end (full C1) or by lifting the pages (half C1) (CHOICE 2).
6. Gently / without moving the book: C5, M8.
7. Page care: bend <= 30 deg full, 0 at 60.
8. Return: the kit's home check.

CHOICE 3 (event re-check; amended 2026-11-14): E2 is the first frame of an
opening at the bookmark whose rise from 5 deg had a hand on the bookmark / U elements on >= 50 % of its frames (was: a
hand within the 0.5 s before it; a 0.15 s tap then hands-off rising pages earned 92.0).

CHOICE 4 (2026-11-14): E4 needs a pinch that starts after E2 (was: any pinch since E2, so the opening
pinch held 0.4 s longer, then the bookmark flung off with the pages, earned 91.7); X3's 'out' half needs E4; E6 no
longer waits for E5 when the bookmark is never laid beside (no cliff); C4 judges the right hand over [E1, E3].

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility first | source/reach.yaml through taskcheck (seated_reach classes) and the opening rig (feasibility.md) before the items |
| Gate events on their action | E2 hand-at-opening; E4 pinch; E6 hands off; fakes in fakes.py EXPLOITS |
| Label thresholds | section 5 |
| Ambiguities up front | section 6 / text.md |
| Chains chosen | X2 and X3 are end states; a run that never removes the bookmark still earns X1, X2 (fake `bookmark_left_in`) |
| One start is not a benchmark | perturbation.yaml: book and bookmark +-3 cm, +-15 deg, 8 + 8 fixed starts |
| Speed and effort | M3 time band, C4 force cap, C5 landing speed |

Fakes (tests/test_rubric_open_book.py runs them all): book pushed instead of opened; opening pinch held then the
bookmark flung out (no E4); a tap then rising pages (no E2); pages open by themselves (faked
mechanism); opened at the wrong page; bookmark left in; bookmark shoved out; turned only upright; the other hand;
pages dropped (C5 only); pages creased (X4 only); opened elsewhere first (X5 only); slow (M3 only); no return (M7);
book shoved while turning (M8); hand left on the book (C6, M7).

## 8. Feasibility status (items nobody can pass yet)

No policy has attempted the task. The opening mechanics are shown by a scripted rig (two mocap probes, a rig only):
lifting the bookmark's protruding end opens exactly the half above it and a probe in the gap turns it flat; the book
stays open at the bookmark with the bookmark lying on the right page (feasibility.md). Unverified on a body: the
pinch of a 0.4 mm card's end (C1, C2: the card lies 11 mm above the table on the closed book, so the index can get
under its protruding end), the turn by the fingers under the pages, the force and landing bands. Every item after E1
is unpassed at approval.
