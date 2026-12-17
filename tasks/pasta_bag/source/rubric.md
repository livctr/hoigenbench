# pasta_bag (ADL-009 "Cut open a bag of pasta and pour it into a pot"): rubric specification

2026-11-15. Task v2 (2026-11-22): the bag, its cut (the shared fracture law) and the pasta are
built; the rubric reads them by the task v2 change (s.7c, 2026-11-22). Implementation: tasks/pasta_bag/rubric.py;
fakes: tasks/pasta_bag/fakes.py; tests: tests/test_rubric_pasta_bag.py. 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

- **Logged today:** entities `pot` (hollow; constants interior_profile), `scissors` + `scissors_part` (a4_hinged),
  table, chair; object frames pot, scissors; `extra/scissors_q` (pivot angle, rad). Scissors constants `blade` {r_min
  8 mm, r_max 92 mm, z_mid 3 mm}.
- **Built (b9_pasta_bag, task v2):** `extra/bag_verts` (243 film vertices, then 2 x 22 marker points on the sealed top
  cell), entity / logged object `bag` (frame = the frame vertex, no rotation; constants: grid back[i][j], front[i][j],
  9 x 13 (rows 0-10 the tube's rings, row 10 = the cut line (the top ring), rows 11-12 markers on the top cell, row 12 =
  the top edge of the seal), regions.top_ring (interface k -> its ring vertex), column_interfaces (column i -> its back-
  and front-wall ring interfaces)); `extra/bag_cut_if<k>` (FractureHook: intact ligament fraction of ring vertex k);
  `particles` (300) with entity `pasta`.
- **Derived (task v2).** Interface k SEPARATED from the first frame `bag_cut_if<k>` == 0 (all its ligaments failed by
  the blade-pressure criterion; audit rule 3f); column i PARTS when both of its interfaces have separated. Strokes:
  [last frame q >= 20 deg, first q <= 3 deg]. A column is CUT when it parts within 1 s after a stroke (in a hand, after
  E2) whose jaws held one of its two ring vertices (polar angle in [-2 deg, q + 2 deg], radius 8-92 mm, 6 mm of the
  blade plane) on a frame with q <= 5 deg (v1's stroke + jaw test, on the cut line; either wall, so the reading does not
  depend on which wall faces the fixed blade).
  in_bag = particles inside the axis-aligned box of the film's own vertices + 1 cm; in_pot = inside the pot's interior
  profile and not in_bag. tipped = the bag's row 7 below its bottom ring within 2 s.

| ID | event | definition |
|---|---|---|
| E1 | A hand up | a palm above the table top |
| E2 | Scissors taken | after E1: lifted >= 3 cm, a hand on them, 0.2 s |
| E3 | Bag opened | the frame the 3rd column is CUT (a 7.5 cm mouth; CHOICE PB-1) |
| E4 | Bag cut across the top | the frame the 8th of 9 columns is CUT |
| E5 | Scissors set down closed | after E3: on the table, q <= 5 deg, no hand 0.5 s, still; a hand on them in the second before |
| E6 | Pasta poured | after E3: in_pot >= 30 % (pieces inside the bag's box not counted: CHOICE PB-2), a hand on the bag within 0.5 s, tipped |
| E7 | Hands home | after E6: both wrists home, off the bag and scissors, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | phases in order (cut, scissors down, then pour) | E1<E2<E3<=E4<E5<E6<E7 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | E1 -> E6: full <= 30 s, 0 at 60 s |
| M4 | 6 | plausible motion | x progress |
| M5 | 3 | smooth reach to the scissors | LDLJ onset -> E2 |
| M6 / M7 | 3 + 3 | hands return | K.check_home, gate E6 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 6 | distal-type scissors grip | thumb on one half + a long finger on the other over the cutting strokes; full >= 80 %; gate E3 (opened) |
| C2 | 6 | the bag held while cut | the other hand on the bag over the cutting strokes; full >= 80 %; gate E3 (opened) |
| C3 | 8 | no spill | spilled / (in pot + spilled) at the end (spilled = outside the pot and the bag, < 5 cm over the table): full <= 5 %, 0 at 30 %; gate E6 |
| C4 | 5 | nothing else touched | hands on bag, pasta, pot, scissors, table top; bag / pasta on any link (hole 11); x progress |
| C5 | 5 | the cut near the top seal | mean logged distance from the cut columns' cut-line point (row 10) to the top edge of the seal (row 12), at the first frame: full <= 6 cm, 0 at 10 cm; gate E3 (opened). On b9 the cut line is fixed by the object: 6.3 cm -> 0.925 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 4 | scissors taken | E2 |
| X2 | 16 | **bag cut open across the top** (success 1) | CUT columns / (0.85 x 9), capped at 1 |
| X3 | 7 | **scissors set down closed** (success 3) | E5 |
| X4 | 12 | **pasta in the pot** (success 2) | E6 |
| X5 | 6 | about half | band(end in_pot: 0 at 10 %, full 30-70 %, 0 at 90 %); gate E6 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The cut is read from the audited fracture state and each ring vertex must be freed by the scissors'
  own stroke with that vertex in the jaws (`film_never_parts`, `freed_without_stroke`, `strokes_beside_bag`,
  `strokes_through_pasta`); the pour needs the cut, a hand on the tipped bag and the particles in the pot's interior
  (`never_poured`).
- Holes: 1 / 8 (`never_poured`: cutting alone earns the cut items only); 3 (repeated strokes can only cut each column
  once); 5 / 14.1 `left_hand_cuts`; 9 `scissors_kept`; 11 in C4. Holes 2, 4, 6 (starts gap-checked), 7, 10, 12 do not
  apply or are covered by the gates above.
- `slipped_then_freed` (the cut line slips out of the open jaws, the blades shut empty, the ring vertices come free
  anyway): no E3 (the trim_leaves hole; the law cannot do this, kept as defence in depth).
- Other fakes: `one_stroke`, `cut_two_thirds_poured`, `bag_dunked_in_pot`, `scissors_left_open`, `scissors_kept`,
  `poured_all`, `spilled`, `bag_not_held_for_cut`, `palm_squeeze`, `left_hand_cuts`, `slow`, `no_return`.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, REST_S, CARRY_S, TOUCH_S | 0.2 / 0.5 / 1.0 / 0.5 s | chosen | as drink_water / tv_remote |
| Q_OPEN / Q_SHUT / Q_CLOSED | 20 / 3 / 5 deg | chosen | as trim_leaves |
| PHI_TOL, Z_TOL | 2 deg, 6 mm | chosen | as trim_leaves |
| Q_FILM | 5 deg | chosen | the film between the blades as they shut (trim_leaves CHOICE TL-1) |
| SEP_S | 1 s | chosen | a ring vertex frees within 1 s of its stroke (SEP_X 3x removed in task v2) |
| BAND_FRAC | row floor(0.7 x 12) - 1 = 7 | chosen | tipped only (the band test went in task v2) |
| CUT_FRAC | 85 % (8 of 9 columns) | chosen | |
| OPEN_COLS | 3 columns | derived | v1: 7.5 cm, 6 diameters of the 12 mm pasta (a free-flowing mouth); on b9 (1.75 cm columns) 3 columns from a corner open the side wall + 3.5 cm of both walls |
| BAG_PAD | 1 cm | chosen | around the film's vertex box (task v2) |
| TOP_FULL / ZERO | 6 / 10 cm | chosen | |
| GRIP_FULL, STEADY_FULL | 80 % | chosen | |
| POUR_MIN, HALF_BAND | 30 %; 10 / 30-70 / 90 % | chosen | "about half" |
| TILT_WIN_S | 2 s | chosen | |
| SPILL_FULL / ZERO | 5 / 30 % | chosen | |
| TIME_FULL / ZERO | 30 / 60 s | estimate / chosen | ~22 s scripted; no timed data |
| scene: pot, scissors, bag, pasta numbers | | estimate | feasibility.md s.2-3 |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-6.

## 7. Lessons applied

trim_leaves (the scissors' stroke and jaw test, shared constants); slice_tomato (a cut needs the tool's action, the
gap stated with today's engine as a fake); drink_water (particles need iterations 300; pour gated on the action).

## 7b. Rubric changes (CHOICE PB-1, PB-2)

- **CHOICE PB-1 (AUTHORING 14 'a cliff after an event', rule (c)).** Old: the scissors set-down and the pour
  hung on E3 = the 8th of 9 columns cut (a chosen threshold), so a bag cut 2/3 across and poured half scored 24.55. New:
  E3 = the bag OPENED (3 columns cut: a 7.5 cm mouth, 6 pasta diameters) gates the set-down, the pour, C1 / C2 / C5;
  the full cut becomes E4 (X2 still ramps the columns, M1 orders it). Evidence: fake `cut_two_thirds_poured` (E3, E5,
  E6 fire, E4 not) 93.2; `one_stroke` (4 columns) opens and pours, X2 partial. Tests updated (7 events).
- **CHOICE PB-2.** Old: in_pot counted pieces still inside the bag, so the bag's filled end lowered into the
  pot after a tip fired the pour. New: pieces inside the bag's box (bag frame + 1 cm) are not in the pot. Evidence:
  fake `bag_dunked_in_pot` (no E6; X4, X5 0).

## 7c. Task v2 rubric change (2026-11-22)

Rule (c) + wiring to the built object.
- **Old (v1, written for a planned bag):** column i parted when both panels' top-band edges were > 3x their rest length
  within 1 s after a stroke whose jaws held the parted edge's midpoint; in_bag = the bag frame's box + 1 cm.
- **Why:** on the built b9 bag the tube's edges are inextensible flex edges and the cut is the fracture of the top ring's
  ligaments to the sealed top; the cut columns hang on the uncut ones until the last stroke, so v1's 3x stretch fired only
  when the whole top came off (cut rig c3: strain_max 3.4 %, 16 of 22 ring vertices free, top still in place): X2 / E4 were
  unreachable for any cut in more than one stroke. The b9 bag's frame is a vertex body with no rotation, so a bag-frame
  box is wrong once the bag tips.
- **New:** s.0 "Derived (task v2)": interface k separated = `bag_cut_if<k>` == 0 (written only by FractureHook, audit
  3f); a column parts when both of its ring vertices (constants.bag.column_interfaces) have separated; the stroke + jaw
  test is kept on the column's ring point, read as EITHER of its two ring vertices (the proposal named the back-wall one;
  on b9 the two plies are 6 cm apart, so a back-only test would score a mirrored cut, front wall at the fixed blade, 0).
  in_bag = the film vertices' axis-aligned box + 1 cm (also in C3's spill test, which used the box of all logged points
  incl. the discarded top). C5 reads the logged ring-to-seal-top distance (6.3 cm on b9; the proposal's 5.8 cm left
  out the 5 mm gap under the top's walls, so C5 = 0.925, not full: a TOP_FULL change or a measure to the seal's lower
  edge (5.0 cm; needs the fin height in the builder's constants) would be a new change).
- **Tests / fakes:** fakes.py rewritten on the built bag (the real rest log, nothing grafted; the bag rigid in its tube
  frame fitted to the rest frame; one stroke per column, blades spanning both walls; `bag_cut_if<k>` 1 -> 0.5 -> 0 as
  the blades shut); success 99.51 (C5 0.925, M5 0.96); 18 exploit fakes incl. the new `strokes_through_pasta` (ring
  vertices freed while the jaws are 10 cm lower) and `freed_without_stroke`; `cut_lower` dropped (the cut line is fixed by
  the object). tests/test_rubric_pasta_bag.py + 5 task v2 tests (rest is the built bag; one ply left whole; a vertex freed
  outside its stroke; C5 from the log; in_bag = film box). No stored body runs exist to re-score (the cut rigs are
  rigkit scenes without the hgb log).
- **Open risk (a candidate rubric change, not implemented):** the
  kept jaw test needs a ring vertex within q + 2 deg of the fixed blade at q <= 5 deg. b9's ring vertices are bonded to
  the rigid top and do not get drawn into the throat as v1's thin film would, and each vertex's 4 ligaments sit up to
  6.6 mm along the ring from it. Geometry: with the blades across both walls (fake manner), the near wall is <= 3.2 cm
  from the pivot (both walls within r_max 9.2 cm), lateral tolerance 3.2 x tan 7 deg = 3.9 mm < 6.6 mm, so only the FAR
  wall's vertex can pass (r ~9 cm: 11 mm); with the cut-and-pour rig's manner (blades along the walls, base blade edge at the back wall,
  pivot 5.5 cm before the first uncut point) the back wall sits at phi = atan(7.75 mm / r) = 4.8-8.0 deg: it passes only
  for r >= 6.3 cm, and the far wall (phi >= 36 deg) never does. So a real cut passes only if the policy keeps one wall's
  ring vertices within a few mm of the fixed blade line at closure. If the first real body run scores X2 low with
  22 / 22 vertices freed by valid strokes, the fix is to read the jaw test over the whole closing stroke [a, b] (the law
  already guarantees blade contact; Q_FILM's purpose, trim_leaves TL-1 "the film slipped out of the open jaws and
  parted anyway", cannot happen under the law). The fakes put the column's ring points on the jaws' bisector.

## 8. Feasibility status

No body has passed any item. Rigs on the built bag (feasibility.md "Cut rig", "Cut-and-pour rig"): the cut by the
fracture law (22 / 22 ring vertices) and the pour from the cut bag (ch3 64 % in the pot, ch4 100 %), with stand-in
holders.
