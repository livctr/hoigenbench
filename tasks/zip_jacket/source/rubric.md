# zip_jacket (ADL-044 "Zip up a jacket"): rubric source

2026-11-15, from docs/AUTHORING.md v1.8 and the patterns of tasks/close_umbrella (planned
objects) and tasks/close_shower_curtain (ClothLog fakes). Status pending_physics: the rubric is written against the
planned builder `a27_zip_jacket` (task.yaml pending_objects) and is exercised only by synthetic logs.

## 0. Primitives

- Logged (planned): object frames `zip_box`, `zip_slider`, `zip_pin` (local +y = up the zipper); extra
  `zip_box_teeth`, `zip_pin_teeth` (T x 41 x 3 tooth link centres, index 0 at the hem); extra `jacket_left_verts`,
  `jacket_right_verts` (cloth_graded convention; not read by this rubric); entities zip_box, zip_slider, zip_pin,
  zip_tape_box, zip_tape_pin, jacket_left, jacket_right.
- Scene constants (planned): objects.zipper {K, pitch, seat_local (the pin cavity in the box frame), seat_tol,
  pin_end_local (the pin's bottom end in its frame), length}.
- Derived signals: pin_seated (the pin's end in the cavity: |dx| <= 2 mm, dy <= +2 mm, |dz| <= 3 mm in the box frame);
  travel (index of the box-tape tooth nearest the slider / (K - 1)); joined (T, K) (a tooth pair's link centres within
  JOIN_D); behind_frac (joined share of the pairs below the slider); zipped (pin seated, travel >= 95 %, joined >=
  95 %); slider_held (a thumb-finger pinch or a gather on the slider: taskkit.cloth.holds); hands_off (no hand link on
  any zipper or jacket entity).

| event | name | definition |
|---|---|---|
| E1 | movement onset | a wrist moves > 5 cm/s for 0.1 s |
| E2 | pin seated | pin_seated for >= 0.3 s with a hand on the pin in the 0.5 s before; not seated from the start |
| E3 | zipping begun | after E2: travel >= 10 % with the pin seated, behind_frac >= 80 %, a hand holding the slider in the 0.5 s before |
| E4 | zipped to the collar | after E3: zipped for >= 0.3 s |
| E5 | let go, zipped | after E4: zipped and hands_off for 0.5 s |
| E6 | hands home | after E5: both wrists within 5 cm and 30 deg of their start |

## 1. Motion (25)

| id | pts | item | rule |
|---|---|---|---|
| M1 | 4 | phases in order | E1 <= E2 < E3 < E4 < E5 < E6 |
| M2 | 3 | stays seated | kit check_seated (x progress) |
| M3 | 4 | person-like time | E1 -> E5: full <= 20 s, 0 at 45 s (gate E5) |
| M4 | 5 | plausible motion | kit check_plausibility (x progress) |
| M5 | 4 | one smooth stroke | share of the slider's 10-90 % run spent below 1 cm/s: full <= 10 %, 0 at 40 % (gate E3) |
| M6 | 5 | hands return | kit check_home both (gate E5) |

## 2. Contact (30)

| id | pts | item | rule |
|---|---|---|---|
| C1 | 10 | the bottom held steady | the hand that is not pulling touches the box / pin, or a tape / panel within 5 cm of the box, on the first 25 % of the pull: full >= 80 % of the window, 0 at 30 % (gate E2) |
| C2 | 6 | the slider pulled by a hand holding it | share of the slider's upward travel made while slider_held: full >= 80 %, 0 at 30 % (gate E2) |
| C3 | 6 | only the hands on the zipper / jacket | kit check_allowed_contacts (seated set; forearms may rest on the jacket) (x progress) |
| C4 | 4 | a light pull | peak summed hand force on the slider while it is pulled (moving > 1 cm/s, +-0.1 s, in E2..E4), and from E4 to the let-go E5 moving or not: full <= 18.6 N, 0 at 37.2 N (gate E3; CHOICE ZJ-1, ZJ-Q2) |
| C5 | 4 | let go | E5 detected (gate E4) |

## 3. Manipulation (45)

| id | pts | item | rule |
|---|---|---|---|
| X1 | 12 | pin inserted | E2 detected |
| X2 | 13 | teeth joined | the most pairs joined with the pin seated after E2: full >= 95 %, 0 at 10 % (gate E2) |
| X3 | 15 | end state (success) | mean of: zipped at the last frame, hands off at the last frame, the jacket moved <= 15 cm (gate E3) |
| X4 | 5 | the jacket stays in place | the box (hem) and the top tooth (collar) drift: full <= 5 cm, 0 at 15 cm (x progress) |

## 4. Gating and anti-exploit

- Chain: E3 needs E2 (no zipping without the pin seated); E4 needs E3; manner items (M5, C1, C2, C4) never gate an
  event. The seat, the travel and the joining are read from logged geometry, never from a flag.
- Holes (AUTHORING 14): 4 (touch after release: E5 needs 0.5 s hands-off while zipped), 5 (a palm push on the slider
  is not a hold: E3 and C2 need a pinch or gather), 7 (teleport: E2 needs a hand on the pin, E3 a hand on the slider),
  9 (still holding at the end: E5, C5, X3), 14.1 (either hand: the slider hand is whichever made the travel).
- Exploit fakes (fakes.py EXPLOITS, 12): pin_short, slider_without_pin, teleport, stops_at_60, bottom_not_held, yanked,
  never_released, jacket_dragged, stop_go, slow, no_return, mirrored_hands.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S | 0.3 s | chosen | a state that lasts (close_umbrella) |
| TOUCH_S | 0.5 s | chosen | "moved by the body" window (close_umbrella) |
| seat_tol | 2 / 2 / 3 mm | chosen | a #5 pin (~3 mm) seated in its cavity (estimate) |
| JOIN_D | 5 mm | chosen | interlocked teeth ~5 mm wide (#5, U); open rows lie >= 2 cm apart |
| START_FRAC | 10 % | chosen | 4 cm of travel: zipping has begun |
| BEHIND_FRAC | 80 % | chosen | most pairs below the slider joined |
| TOP_FRAC | 95 % | chosen | "to the collar" (the top 2 cm may stay open) |
| HOLD_NEAR | 5 cm | chosen | "the bottom of the zipper" |
| EARLY_FRAC | 25 % | chosen | the first quarter of the pull, where the bottom must be held |
| STEADY | 80 % / 30 % | chosen | C1 ramp |
| PULL_HELD | 80 % / 30 % | chosen | C2 ramp |
| PULL | 18.6 / 37.2 N | derived / chosen | CHOICE ZJ-1: summed grip / load band 4.5-6.2 (AUTHORING 7.4) x the planned slider drag 3 N (estimate): full <= 6.2 x 3 N; 0 at 2x. Re-derive when the drag law is rig-measured |
| STALL_V | 1 cm/s | chosen | a stalled slider |
| STALL | 10 % / 40 % | chosen | stop-go pulling (roadmap v3 section 3: no stop-go) |
| MOVE | 5 / 15 cm | chosen | the jacket stays where it lies |
| RELEASE_S | 0.5 s | chosen | AUTHORING 14 hole 9 |
| TIME | 20 / 45 s | estimate | a person zips a jacket lying in front of them in ~6-10 s (no timed data found) |

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings" (7 readings: which hand; "insert the pin"; "hold the bottom
steady"; "pull the slider up to the collar"; "engaged and closed"; the jacket stays; the end of the task).

## 7. Lessons applied, and the fakes

- Geometry, not flags: the seat from the pin's end in the box frame, the zipping from tooth-pair distances.
- Either hand everywhere; C1 judges the hand that is not pulling.
- Human-likeness: M5 penalises stop-go pulling; C4 a yank.
- Fakes (tasks/zip_jacket/fakes.py, ClothLog from scratch): success (>= 95) and 12 EXPLOITS.

## 8. Feasibility status

See source/feasibility.md. pending_physics: the zipper mechanism (teeth joining behind the slider) needs a model
and a 4.0.1 rig; the cloth panels need a cloth_graded rig with the zipper chains sewn on. No body has attempted it.

## 9. Changes

- **CHOICE ZJ-1 (2026-11-15; change rule (c) + AUTHORING 14 hole 2).**
  - Old: C4 "a light pull" = the peak SUMMED hand normal force on the slider over the whole log, full <= 15 N, 0 at
    30 N (estimate / chosen). A pinch's squeeze is all normal force, so a person-like pinch on the tab read as a pull:
    for the planned 3 N drag, the project's derived summed grip / load band 4.5-6.2 (AUTHORING 7.4) gives 13.5-18.6 N,
    the upper part above full credit. The whole-log window also judged the box hand's squeeze on the slider resting on
    the box while the pin goes in (text step 1).
  - New: the same summed force, read only while the slider is pulled (moving > STALL_V 1 cm/s, +-0.1 s, between E2
    and E4 or the end); full <= 18.6 N (= 6.2 x the planned 3 N drag), 0 at 37.2 N (2x, as before). Re-derive both
    from the rig-measured drag law before the task moves to draft.
  - Evidence (fakes.py): `firm_tab_pinch` (9 N per digit, 18 N summed) C4 3.20 -> 4 / 4; `squeeze_at_insertion` (the
    box hand squeezes the slider at 24 N while the pin goes in) 1.60 -> 4 / 4; `yanked` (32 N) 0 -> 1.12 / 4 (still
    loses C4 only); success 100 and the other fakes unchanged. No stored body runs (pending_physics).
  - Open (for building the jacket): `yanked` is a squeeze, not a yank. Contacts carry normal forces only,
    so a tab pinch's pull (friction) is not in the log; a slider-speed or drag-law-based yank measure may judge a
    yank better than a squeeze.
- **CHOICE ZJ-Q2 (2026-11-16; AUTHORING 14 hole 24).** C4 read the slider force only
  while it moved, in E2..E4 (zipped). The hand keeps the tab pinched at the top stop until the let-go E5 (~1 s in the
  success fake), so a yank against the stop was never read. Now C4 also reads every frame from E4 to E5 (to the end if
  never let go), moving or not; ZJ-1's insertion exclusion (before the zipping) is unchanged. Fake `yank_at_top` (40 N
  on the tab 0.37-0.52 s after E4, still pinched): 100.00 -> 96.00 (C4 4 -> 0); success and the other fakes unchanged.
