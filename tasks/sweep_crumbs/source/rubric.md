# Rubric: sweep crumbs off the table (ADL-062, task sweep_crumbs), draft (layout v3 cleared the reach blocker)

2026-11-15. Source row: tasks/adl_library.csv ADL-062: "Hold the dustpan at the table edge, sweep the
crumbs into it with the brush, and empty the dustpan into the trash." Success: "No crumbs left on the table; crumbs
in the trash." Files: ../text.md, ../rubric.py, ../fakes.py, tests/test_rubric_sweep_crumbs.py. No new mechanism.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

Logged: poses of `brush`, `pan`; crumb positions (log["particles"], entity `crumbs`); contacts of `brush`, `pan`,
`crumbs`, `table`, `trash`. Derived: `in_pan` (crumb inside the pan's interior box + 5 mm, pan frame), `in_trash`
(inside the bin's interior_world and not in the pan: CHOICE SW-1), `on_table` (on the top within 2 cm, inside its outline, not in the pan); crumb
contacts at > 1e-3 N (the logger's floor: a pushed crumb loads the brush with ~1-3 mN). `pan_entries`: a crumb enters
the held pan with the held brush (or a hand) on the crumbs within 0.5 s; `trash_entries`: a crumb enters the trash,
in the pan within 1 s before, the pan held within 1 s.

| ID | Event | Definition |
|---|---|---|
| E1 | Brush picked up | held (thumb + 2 fingers) and >= 2 cm up, 0.2 s |
| E2 | Pan held | held 0.2 s |
| E3 | First crumb swept in | the first pan entry |
| E4 | Table clear | after E3: no crumb on the table |
| E5 | First crumb in the trash | after E3: the first trash entry |
| E6 | Pan emptied | after E5 (next frame on): no crumb in the pan |
| E7 | Tools put down | after E6: brush and pan still on a support, no body link, not in the trash, <= 45 deg, 0.2 s |
| E8 | Hands home | after E7 |

## 1-3. Items

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 4 | Order | E1<E3, E2<E3, E3<E4, E4<E5, E5<E6, E6<E7, E7<E8 |
| M2 | 2 | Seated | x p |
| M3 | 3 | Time | onset -> E8; 40 s full, 0 at 75 s (estimate / chosen) |
| M4 | 5 | Plausible motion | x p (brush, pan; table, chair, trash) |
| M5 | 3 | Pan carried level | gate E5; max tilt from the last pan entry to 0.5 s before E5: 20 -> 45 deg |
| M6 | 3 | Hands home | gate E7; mean of both check_home |
| M7 | 2 | Straight first reach | path ratio 1.6 -> 2.5 |
| M8 | 3 | Pan tipped to empty | gate E5; max tilt in the 1 s after E5: 45 deg full, 0 at 20 |
| C1 | 6 | Swept with the brush, not the hand | gate E3; share of pan entries with the brush x ramp(hand-crumb time 0.5 -> 2 s) |
| C2 | 5 | Brush held while sweeping | gate E3; held share of brush-crumb frames (miss 5 % -> 50 %) |
| C3 | 5 | Pan held while crumbs go in | gate E3; held share of entry frames (miss 5 % -> 50 %) |
| C4 | 4 | Person-like sweeping force | gate E3; median brush-table force while sweeping 10 -> 25 N (chosen); 0 if the brush never touched the crumbs (CHOICE SW-3, hole 20) |
| C5 | 6 | Nothing else touched | x p; hands on brush, pan, crumbs, table top, trash; arms on the table top, trash |
| C6 | 4 | Pan lip at the table top's level | gate E3; share of entry frames with the lip 3 cm below to 1 cm above the top |
| X1 | 2 | Brush picked up | E1 |
| X2 | 2 | Pan taken in hand | E2 |
| X3 | 12 | **No crumbs on the table** | gate E3; crumbs swept into the held pan (pan entries) and not back on the table at the end / N (CHOICE SW-2: a crumb pushed onto the floor is not cleared) |
| X4 | 16 | **Crumbs in the trash** | crumbs in the trash at the end that came from the pan / N |
| X5 | 4 | Pan emptied | gate E5; no crumb in the pan at the end |
| X6 | 5 | Nothing spilled | gate E3; share of crumbs elsewhere at the end: 0 -> 20 % |
| X7 | 4 | Tools put down | E7 |

## 4. Gating and anti-exploit

Gated: M5, M6, M8, C1-C4, C6, X3, X5, X6; x p: M2, M4, C5; doing nothing 0. Holes: 1 (X3 needs crumbs swept into
the held pan), 5 (crumbs pushed by hand still enter: hand_sweep loses C1 only), 7 (trash entries need the pan:
contactless_trash), 8 (X3 / X5 / X6 gated), 9 (E7 needs no body link: pan_kept), 14.1 (right_holds_pan >= 97); hole
2: C4 is the brush-table force; 3: no increment counts; 6: analytic gaps in perturbation.yaml. Fakes (11):
right_holds_pan, hand_sweep, one_stroke, swept_to_floor, pan_not_held, emptied_on_table, contactless_trash, pan_kept,
barely_tipped, hard_brush, slow; pan_dipped_in_bin (hole 22, SW-1) and most_swept_to_floor (SW-2).

## 5. Thresholds

As listed in rubric.py (every constant labelled; all chosen or estimate except the grip-free items: no grip band, the
tools are light).

## 6. Assumptions

The same list as text.md "Ambiguities and readings" (1-8).

## 8. Feasibility status

Layout v3: every required contact A / B (feasibility.md section 1). Sweeping rig v3: 12 / 20 crumbs into the pan
in four straight strokes (the rigid block stalls at the pan's 2 mm lip), 11 / 12 emptied into the bin; clearing the
table needs extra or angled strokes (no rig shows all 20). No body has run the task.

## 9. Changes after review (CHOICEs, 2026-11-15)

- **CHOICE SW-1 (minor hole H: AUTHORING 14 hole 22).** Old: `in_trash` = inside the bin's interior box,
  so a pan lowered into the bin counted the crumbs still in it as in the trash: a trash entry (E5) with nothing
  emptied, and M5 (pan carried level, gated on E5) paid. Probe: the full pan lowered
  level into the bin (below its rim) and brought back, never tipped: E5 fired, M5 3 / 3, 60.41. New: a crumb in the pan
  is never in the trash (`in_trash & ~in_pan`). Fake `pan_dipped_in_bin`: no E5 / E6, 55.21. Success unchanged.
- **CHOICE SW-2 (major hole H: X3 paid for crumbs pushed onto the floor).** Old: X3 "no crumbs left on the
  table" = 1 - crumbs on the table at the end / N, gated on one crumb swept into the pan (E3), so crumbs pushed off the
  table's edge counted as cleared. Probe: 19 of 20 crumbs pushed to the floor, one
  swept in and emptied: X3 12 / 12, total 79.80 (15 to the floor: 83.00). New: X3 = crumbs swept into the held pan (a
  pan entry) and not back on the table at the end / N; X6 still judges the spill. Fake `most_swept_to_floor` (19 to the
  floor): X3 0.60 / 12, 68.40 (15 to the floor: X3 3.0, 74.00). `one_stroke`, `emptied_on_table`, `hand_sweep` and the
  success fake are unchanged. text.md reading 4 updated to match.
- **CHOICE SW-3 (minor hole H: AUTHORING 14 hole 20).** Old: C4 (person-like sweeping force) returned full
  credit whenever the brush never pressed the table while touching crumbs, which included a brush that never touched
  them: `hand_sweep` (the crumbs pushed in with the fingers) kept C4 4 / 4 (89.00). New: 0 when the brush never touched
  the crumbs; full kept for a brush that swept without measurable table force. `hand_sweep` C4 0 (85.00), C2 already 0;
  success and `hard_brush` unchanged.
- No stored runs to re-score. --qa --starts READY 16/16 before the choices (the scene is unchanged); --qa --no-sim
  after them READY, 13/13 exploits, 18 tests.
