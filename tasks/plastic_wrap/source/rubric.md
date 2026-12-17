# plastic_wrap (ADL-058 "Cover a bowl of leftovers with plastic wrap"): rubric specification

2026-11-15. STATUS **pending_physics** (tearing and cling). Implementation:
tasks/plastic_wrap/rubric.py; fakes: tasks/plastic_wrap/fakes.py; tests: tests/test_rubric_plastic_wrap.py.
100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

- **Logged today:** the drawer (entity `drawer` = the handle, `drawer_drawer`, `drawer_mount`; `extra/drawer_q` = the
  extension, m, a cross-check only: q is derived from the logged handle frame's travel along the joint axis; constants mount.box_world, joint.axis_world), `wrapbox`, `bowl`, table, chair; contacts.
- **Planned:** `extra/film_verts` (11 columns x 21 rows x 3, 3 cm; row 20 = the free end), entity `film`, constants
  `edge_local` (the serrated edge in the box frame), `spacing`; film-bowl contact records (the cling).
- **Derived.** drawn = the free end's distance beyond the edge line. parted = every column has a row edge > 3x its
  rest length; the parted rows' box-side ends' distance to the edge line. coverage = the fraction of 69 disc samples of
  the bowl's opening with a film vertex within 2.25 cm horizontally and -1..+4 cm of the rim plane. sealed = the
  fraction of 24 rim sectors holding a film-bowl contact within 1.5 cm of the rim (radius and height). box_in_drawer =
  the box's centre inside the carcass box moved out by the drawer's extension.

| ID | event | definition |
|---|---|---|
| E1 | A hand up | a palm above the table top |
| E2 | Drawer open | after E1: q >= 0.18 m, a hand or forearm on the drawer within 0.5 s (PW-1) |
| E3 | Box taken out | after E2: the box >= 5 cm over its rest height, a hand on it, 0.2 s |
| E4 | Film pulled out | after E3: drawn >= 0.30 m, a hand on the film within 0.2 s |
| E5 | Torn on the edge | after E4: parted with the box-side ends <= 3 cm from the edge, a hand on the film |
| E6 | Covered and sealed | after E5: coverage >= 95 %, sealed >= 90 %, no hand on the film for 0.5 s; a hand on it in the 2 s before |
| E7 | Box back in the drawer | after E6 (else E3): box_in_drawer, no hand 0.5 s, still; a hand on it in the second before |
| E8 | Drawer closed | after E7: q <= 1 cm for 0.2 s, a hand or forearm on the drawer in the 0.5 s before (PW-1) |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | phases in order | E2<E3<E4<E5<E6<E7<E8 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | E1 -> E8: full <= 45 s, 0 at 90 s |
| M4 | 6 | plausible motion | x progress |
| M5 | 3 | a smooth pull | LDLJ of the leading wrist from its first film touch to E4; gate E4 |
| M6 / M7 | 3 + 3 | hands return | gate E8 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 6 | "stretch it over the bowl" with both hands | both hands on the film within 0.3 s of its first reaching the rim = 1, else 0.4; gate E6 |
| C2 | 7 | "press it to the rim" | fraction of 24 rim sectors a fingertip came within 2.5 cm of between E5 and E6; gate E6 |
| C3 | 6 | the box held during the tear | the other hand on the box over the 0.5 s before E5; full >= 80 %; gate E5 |
| C4 | 5 | nothing else touched | hands on drawer / box / bowl / film / table top; film on any link (hole 11); x progress |
| C5 | 6 | the bowl stays put | largest excursion of the bowl during any stretch with no hand on it (PW-2): full <= 1 cm, 0 at 5 cm; gate E6 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 4 | drawer opened | E2 |
| X2 | 4 | box taken out | E3 |
| X3 | 5 | enough film pulled | E4 |
| X4 | 8 | torn on the serrated edge | E5 |
| X5 | 14 | **bowl fully covered and sealed** (success 1) | E6 |
| X6 | 5 | **box back in the drawer** (success 2) | E7 |
| X7 | 5 | **drawer closed** (success 3) | E8 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The drawer events need a hand on the drawer (hole 5: any hand link); the tear and the seal are
  re-derived from the film (vertices, film-bowl contacts), never from a flag (`rigid_4_0_1`, `torn_mid_air`).
- Holes: 1 / 8 (each item gated on its own event; the box items need the box moved by a hand); 5 / 14.1
  `left_hand_leads`; 7 (the box into the drawer needs a hand in the second before it rests); 9 `hands_never_leave`
  (the seal must hold with no hand on the film); 10 (C5 measures the bowl, never held by the task); 11 in C4; 12 (the
  coverage is read from the sheet as laid, with a sagging drape; `half_covered`). Holes 2, 3, 4, 6 do not apply (no
  force item, no counted increments, no release-height item, one moving object in the starts).
- Other fakes: `short_pull`, `not_pressed`, `box_left_out`, `drawer_left_open`, `one_hand_lay`,
  `box_not_held_for_tear`, `bowl_shoved`, `slow`.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, REST_S, CARRY_S, TOUCH_S, PRESS_S | 0.2 / 0.5 / 1.0 / 0.5 / 2.0 s | chosen | as drink_water / tv_remote |
| OPEN_M | 0.18 m | derived | the box's back face 0.185 m behind the carcass front |
| CLOSED_M, TAKE_M | 1 cm, 5 cm | chosen | |
| DRAWN_M | 0.30 m | derived | bowl 159 mm + ~7 cm overhang a side (chosen) |
| SEP_X, TEAR_TOL | 3x, 3 cm | chosen | inextensible film; one 3 cm row |
| COVER_FRAC, COVER_DZ | 95 %, -1..+4 cm | chosen | |
| SEAL_FRAC, SEAL_DZ, SEAL_DR | 90 %, 1.5 cm, 1.5 cm | chosen | |
| LAY_WIN_S, PRESS_R, STEADY_FRAC | 0.3 s, 2.5 cm, 80 % | chosen | |
| MOVE_FULL / ZERO | 1 / 5 cm | chosen | |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's defaults (drink_water CHOICE 7) |
| TIME_FULL / ZERO | 45 / 90 s | estimate / chosen | ~22-30 s; no timed data |
| RIM_R, RIM_Z | 79.5 mm, 53 mm | derived | catalog bowl round_profile (YCB) |
| planned film: 10 um, 9.5 g/m^2, 3 cm mesh | | estimate | |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-6.

## 7. Lessons applied

take_out_sweater (the drawer fixture in a seated task; the drawer moved by a hand); floss_cut / pasta_bag (a tear re-derived
from inextensible edges); AUTHORING 14 holes as in section 4.

## 7b. Changes after review

- **CHOICE PW-1 (rule (b), hole 5).** Old: the drawer events needed a HAND on the drawer, so a drawer pushed shut
  with the forearm never closed (probe 100 -> 78.3). New: a hand OR forearm on the drawer (utensils_in_drawer
  CHOICE 1 precedent); forearms allowed on the drawer in C4. Fake `drawer_shut_by_forearm` >= 95.
- **CHOICE PW-2 (rule (b), hole 10).** Old: C5 read the bowl's whole travel, so drawing it closer by hand cost C5.
  New: only the excursion during stretches with no hand on the bowl counts. Fake `bowl_drawn_closer_by_hand` >= 95;
  `bowl_shoved` (pushed unheld 3 cm) still loses C5.
- **Minor.** The drawer's extension is derived from the logged handle frame (fixtures' handle_pose0 + the joint
  axis); extra/drawer_q is no longer read. The fakes move the handle frame with fl.actuate.

## 8. Feasibility status

No body has passed any item; the film is planned (tearing and cling are the gap).
