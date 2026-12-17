# slice_tomato (ADL-049 "Slice a tomato"): rubric specification

2026-11-15. STATUS pending_physics (task.yaml header). Implementation: tasks/slice_tomato/rubric.py;
fakes: tasks/slice_tomato/fakes.py; tests: tests/test_rubric_slice_tomato.py.

ADL text: "Take the tomato and set it on the board, take the knife from the block, hold the tomato steady and cut it
into about 5 slices, then lay the knife on the board." Success: "Tomato cut into separate slices on the board; knife
resting on the board."

## 0. Primitives

- **Logged:** objects `board`, `tomato`, `knife` (frames); contacts. Under the planned physics the tomato's frame is
  its first piece's (the board-side reference); nothing else is needed.
- **Constants:** the tomato's diameter / height (catalog.d/A10.yaml), the knife's blade box (catalog chefs_knife_8in:
  edge on local -y; 11 points along it), the board's height.
- **Derived:** edge_in_tomato (the lowest edge point within 85 % of the tomato's radius of its axis, height over its
  base); cuts (passes from >= the top - 5 mm to <= 3 mm over the base without leaving the footprint (v7:
  top and base = the fruit's own ellipsoid section on the cut plane, the base 0 where the plane crosses the resting patch;
  a round fruit's end slice ends ~8 mm over the board), knife-tomato
  contact, the other hand on the tomato >= half the pass; position = the in-footprint edge's mean along the blade's
  normal); distinct cuts (>= 6 mm apart).
- **Events:**

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | tomato taken | lifted >= 3 cm, a hand on it, 0.2 s |
| E3 | tomato on the board | resting on the board, no hand 0.5 s, still; a hand on it within 1 s before |
| E4 | knife taken | lifted >= 3 cm, a hand on it, 0.2 s |
| E5 | first cut | the first accepted pass after E3 and E4 |
| E6 | about 5 slices | the 4th distinct cut |
| E7 | knife on the board | after E5: resting on the board, no hand 0.5 s, still; a hand within 1 s before |
| E8 | hands home | after E7: both wrists home, hands off, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | order | E1<E2<E3<E5, E4<E5, E5<=E6<E7<E8 |
| M2 | 2 | seated | K.check_seated (x progress) |
| M3 | 4 | time | E1 -> E8 full <= 40 s, 0 at 75 s |
| M4 | 3 | reach for the tomato | path ratio of the steadying hand to E2 |
| M5 | 6 | plausible motion | K.check_plausibility (x progress) |
| M6 / M7 | 3 / 3 | hands home | K.check_home, gated E7 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 6 | claw | fingertips (no palm) on the tomato during the cuts: full >= 80 %, 0 at 30 %; gated E5 |
| C2 | 8 | fingers clear of the blade | min edge-to-finger-link distance in the cuts: full >= 15 mm, 0 at 5 mm; gated E5 |
| C3 | 5 | not forced | peak NET downward knife force on the tomato in the cuts: full <= 20 N, 0 at 40 N; gated E5 |
| C4 | 5 | nothing else touched | allowed contacts (x progress) |
| C5 | 6 | the tomato stays on the board | after E3, off the board and not held: full 0 s, 0 at 1 s; gated E3 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 6 | set it on the board | E3 |
| X2 | 5 | take the knife | E4 |
| X3 | 18 | cut into about 5 slices | distinct cuts / 4 |
| X4 | 6 | even slices | adjacent cut spacing within 8-20 mm; gated E6 |
| X5 | 6 | lay the knife on the board | E7 |
| X6 | 4 | end state | last frame: tomato on the board + knife on the board, hands off (0.5 each); gated E7 |

## 4. Gating and anti-exploit

1. touch-only: a cut needs a full pass of the edge through the footprint with contact (`beside_tomato`).
2. force sums: C3 takes the NET vertical force (recurring hole 2).
3. repeats: cuts count only at distinct planes (`same_plane`).
4. release tap: E7 takes the first frame of a 0.5 s no-hand stretch (`tap_after_lay`).
5. outcome gated on manner: the claw is C1 only (`palm_steady`); the steadying itself is named by the ADL, so it gates
   the cut (`not_steadied`).
6. starts interpenetrate: gaps checked before acceptance (perturbation.yaml).
7. goal by an object nobody carries: E3 / E7 need a hand within 1 s before the rest.
8. free points: C1-C3 gated on E5, X4 on E6, X6 / homes on E7.
9. end state held: E7 needs no hand 0.5 s (`knife_kept`).
10. carrying as pushing: none.
Current physics: `rigid_stop_3_14` (the blade stops on the stand-in) scores 27.6 with no cut. Either hand:
`left_hand_cuts`.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S / REST_S / CARRY_S | 0.2 / 0.5 / 1.0 s | chosen | as drink_water / tv_remote; set down, not dropped |
| FOOT_FRAC, TOP_MARGIN, BOARD_MARGIN | 85 %, 5 mm, 3 mm | chosen | a pass all the way through (v7: measured from the fruit's own top / bottom on the cut plane) |
| CUT_SEP, N_CUTS | 6 mm, 4 | chosen / derived | "about 5 slices" of a 66 mm tomato (~13 mm each) |
| SLICE_LO / HI | 8 / 20 mm | chosen | even slices |
| GAP_FULL / ZERO | 15 / 5 mm | chosen | a safe claw |
| PUSH_FULL / ZERO | 20 / 40 N | chosen | no sourced slicing force found |
| TIME_FULL / ZERO | 40 / 75 s | estimate / chosen | ~30 s by phases |
| tomato 66 mm, 123 g | | derived | USDA SR Legacy 11529 (U) |

## 6. Assumptions from ambiguous text

The same six readings as text.md "Ambiguities and readings".

## 7. Lessons applied, and the fakes

Recurring holes 1-10 above; either hand; net force. Fakes: success 100 (planned physics), do-nothing 0, 13 EXPLOITS.

## 8. Feasibility status

pending_physics: no body can cut the 3.14 stand-in. Reach and rest: source/feasibility.md.
