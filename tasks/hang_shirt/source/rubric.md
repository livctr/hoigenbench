# hang_shirt (ADL-005 "Hang a button-up shirt on a hanger"): rubric specification

2026-11-15. STATUS **pending_physics** (garment + button). Implementation:
tasks/hang_shirt/rubric.py; fakes: tasks/hang_shirt/fakes.py; tests: tests/test_rubric_hang_shirt.py.
100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

- **Logged today:** `hanger` (frame: the hook arc's centre), `rod` (constants centre, axis_world, half_length, radius),
  the counter (`table`), the standing body (extra/stance_*).
- **Planned:** `extra/shirt_verts`, entity `shirt`; landmarks shoulder_L / shoulder_R / collar / top_button /
  top_buttonhole / hem; panels front_L / front_R / back. Fakes graft a coarse three-panel stand-in.
- **Derived.** tips = the hanger's arm ends (hanger frame (+-0.205, 0, -0.125)). inside(shoulder) = some tip with the
  nearest front and back vertices within 5 cm, the tip between them, within 7 cm of that shoulder landmark. rod_dist =
  the hook centre's distance to the rod's axis (inf beyond the rod's ends). buttoned = button-hole distance <= 6 mm.

| ID | event | definition |
|---|---|---|
| E1 | A hand up | a palm above the counter top |
| E2 | Hanger off the rod | after E1: rod_dist > 3 cm, a hand on the hanger, 0.2 s |
| E3 | First shoulder on | after E2: one shoulder inside, a hand on the shirt or hanger within 0.5 s |
| E4 | Both shoulders on | after E3: both inside |
| E5 | Top button fastened | after E1: buttoned 0.2 s, a hand on the shirt within 1 s |
| E6 | Hung on the rod | after E4: rod_dist <= 1.5 cm, both inside, the shirt >= 3 cm above the counter, no hand on hanger / shirt 0.5 s, still; a hand on the hanger in the second before |
| E7 | Hands home | after E6: both wrists home 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<E3<E4<=E5<E6<E7 |
| M2 | 2 | stays standing in place | K.check_standing, x progress |
| M3 | 4 | person-like time | E1 -> E7: full <= 45 s, 0 at 90 s |
| M4 | 6 | plausible motion | x progress |
| M5 | 3 | smooth reach up to the hanger | LDLJ onset -> E2 |
| M6 / M7 | 3 + 3 | hands return | gate E6 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 6 | the other hand holds the shirt during the insertion | frac of [E2, E4] with the other hand on the shirt; full >= 60 %; gate E4 |
| C2 | 6 | the shirt handled by collar / shoulders | share of hand-shirt contacts in [E2, E4] within 12 cm of the collar or a shoulder landmark; full >= 70 %; gate E4 |
| C3 | 5 | the button fastened with the fingertips | a thumb / index / middle tip within 6 cm of the button in the second before E5 = 1, else 0.3; gate E5 |
| C4 | 5 | nothing else touched | hands on hanger / shirt / rod / counter top; the shirt on any link (hole 11); x progress |
| C5 | 8 | balance kept | K.check_stance (standing balance margin), x progress |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 5 | hanger off the rod | E2 |
| X2 | 8 | into one shoulder | E3 |
| X3 | 10 | then the other (both on) | E4 |
| X4 | 8 | **top button fastened** | still buttoned at the end; gate E5 |
| X5 | 14 | **shirt hangs on the rod** (the success criterion) | E6; 1 if still so at the end, else 0.5; gate E6 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The shoulders need the arm tips between the panels near the seams (`draped_over_top`); hanging
  needs the hook on the rod, both shoulders and no hands (hole 9 `never_let_go`; `left_on_counter`); every event needs a
  hand (`teleported`).
- Holes: 1 / 8 (each item on its own event); 5 / 14.1 `mirrored`; 7 (a hand on the hanger in the second before it
  rests on the rod); 9 `never_let_go`; 11 in C4; 12 (the shoulder test reads the nearest vertices of a draped shirt, not
  a taut shape). Holes 2, 3, 4, 6, 10 do not apply.
- Other fakes: `one_shoulder`, `button_open`, `lifted_by_hem`, `slow`, `no_return`.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, REST_S, CARRY_S, TOUCH_S | 0.2 / 0.5 / 1.0 / 0.5 s | chosen | as drink_water / tv_remote |
| OFF_ROD_M / ON_ROD_M | 3 / 1.5 cm | chosen | hook radius 21 mm, rod 16 mm |
| PANEL_M, SHOULDER_M | 5 / 7 cm | chosen | planned mesh 3 cm; shoulder seam ~15 cm |
| BUTTON_M | 6 mm | chosen | an ~11 mm shirt button (estimate) |
| CLEAR_M | 3 cm | chosen | |
| COLLAR_M, COLLAR_FULL, STEADY_FULL | 12 cm, 70 %, 60 % | chosen | |
| TIME_FULL / ZERO | 45 / 90 s | estimate / chosen | a person ~20-30 s; no timed data |
| TIPS_LOCAL | (+-0.205, 0, -0.125) m | derived | catalog.d hanger_jhook |
| scene: rod 32 mm at 1.68 m; hanger 50 g, 410 mm | | estimate | feasibility.md s.2 |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-5.

## 7. Lessons applied

hang_hand_towel / take_out_sweater (cloth landmarks read from vertices; the gap stated); AUTHORING 14 as above.

## 8. Feasibility status

No body has passed any item; standing reach to the rod is not yet checked with the standing IK (feasibility.md s.1).
