# Rubric: replace the kitchen trash bag (ADL-016, task replace_trash_bag), PENDING_PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-016 ("Open the lid, pull out the full bag and
tie it closed, set it aside, unfold the new bag, stretch its rim over the edge of the can, and close the lid." Success:
"New bag lines the can with its rim over the edge; full bag tied and set aside; lid closed."). Text: ../text.md. Code:
../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_replace_trash_bag.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. The bags are PLANNED (a4_bag open_box on MuJoCo 4.0.1); the
rubric reads their planned logs and is tested on fake logs that graft them onto the real 3.14 rest frame (standing
body, counter, can).

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; the can's base frame `trash_can` (a4_hinged, free base) and its lid angle
`extra/trash_can_q` (rad, 0 = closed, stop at 100 deg); contact entities `trash_can` (body), `trash_can_part` (lid),
`full_bag`, `new_bag` (flexes), `table` (the counter top), `floor`; the bags' vertices `extra/full_bag_verts`,
`extra/new_bag_verts` (V x 3, world); the standing body's balance `extra/stance_*`. Contacts as drink_water: body
links > 0.5 N in cleaned episodes; object-object / object-furniture 0.01 N.

**Scene constants**: the can's `regions` interior (x +-0.229, y +-0.172, z 0.01-0.648) and footprint (x +-0.235,
y +-0.178) in its own frame (box_local), `rim_z` 0.648, `hinge_pos_local`, `lid.depth` 0.356; each bag's `regions`
(rim = the top row, bottom = the bottom ring + centre, walls), `count` 9 x 13, `size` 0.48 x 0.75, `depth` 0.37.

**Derived signals**: vertices in the can frame (they follow the can if it moves); `rim_radius` = mean distance of a
bag's rim vertices from their centroid; `n_inside(box)`; `rim_over` = fraction of rim vertices outside the footprint
(xy), below the top edge and within 20 cm of it; `bottom_in` = fraction of bottom vertices inside the interior's xy and
its lower half; `near_rim(bag, side)` = a hand link touches the bag within 5 cm of a rim vertex; `vert_speed` = mean
vertex speed; the lid's front edge from the lid angle.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand moves | a wrist >= 10 cm from its start |
| E2 | Lid opened by hand | lid >= 70 deg for 0.5 s, a hand on the lid within the 1 s before the run starts (CHOICE 1) |
| E3 | Full bag out | after E2: no full-bag vertex inside the interior box, a hand on the bag within 0.5 s |
| E4 | Full bag tied (gathered) | after E3: rim_radius <= 5 cm with no body link on the bag for 2 s, a hand at its rim since E3 (CHOICE 2) |
| E5 | Full bag set aside | after E3: lowest vertex <= 2 cm, every vertex >= 2 cm outside the footprint, no body link, vertex speed <= 2 cm/s, 0.5 s |
| E6 | New bag opened | rim_radius >= 0.15 m with a hand on the new bag within 0.5 s |
| E7 | New bag lines the can | after E3 and E6: rim_over >= 90 % and bottom_in >= 80 %, no body link on it, 1 s |
| E8 | Lid closed | after E7: lid <= 5 deg for 1 s, a hand on the lid since E7 |
| E9 | Hands home | after E8: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | fraction of 7: E1<E2, E2<E3, E3<E5, E3<E7, E6<E7, E7<E8, E8<E9 |
| M2 | 2 | stands in place, no step | x p. kit check_standing (feet on the floor 98 %, feet <= 3 cm, pelvis <= 15 cm) |
| M3 | 2 | a stable stance | x p. kit check_stance (never lost; margin 3 cm full) |
| M4 | 3 | Person-like time | ramp(R onset -> E8; 60 s -> 120 s) |
| M5 | 5 | Physically plausible motion | x p. kit check_plausibility (can, both bags; reach LDLJ to E2) |
| M6 | 3 | the right hand reaches to the lid | path / straight line from the R onset to the first hand-lid contact (1.6 -> 2.5) |
| M7 | 3 | the hands return to the sides | Gate E8. mean of kit check_home R and L |
| M8 | 2 | the can stays where it stands | Gate E2. ramp(max can displacement; 3 -> 10 cm) |

## 2. Contact (30 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 4 | "hooks the fingers under the lip at the front edge of the lid" | in the 1 s up to E2: a hand contact within 6 cm of the lid's front edge -> 1; elsewhere on the lid -> 0.5 (CHOICE 3) |
| C2 | 5 | "both hands take the full bag's rim" | in [E2, E3]: both hands at the rim -> 1; one -> 0.5 |
| C3 | 6 | only the hands touch the bags, the can and the counter top | x p. kit allowed contacts: hands -> bags, can, lid, counter top; feet -> floor |
| C4 | 5 | both hands "pull its rim out over the can's top edge" | in the 3 s up to E7: both hands at the new bag's rim -> 1; one -> 0.5 |
| C5 | 4 | the lid closed, not slammed | the lid's speed as it reaches closed (E8): ramp(90 -> 360 deg/s) |
| C6 | 3 | the full bag set down, not dropped | the lowest vertex's downward speed as it reaches the floor: ramp(0.5 -> 2 m/s) |
| C7 | 3 | no leaning on the can | x p. peak body force on the can's body: ramp(30 -> 80 N) |

## 3. Manipulation (45 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 4 | the lid opened | binary: E2 |
| X2 | 8 | **success**: the full bag pulled out | binary: E3 |
| X3 | 7 | **success**: the full bag tied (gathered-neck proxy) | binary: E4 |
| X4 | 5 | **success**: set aside | binary: E5 |
| X5 | 4 | the new bag unfolded and opened | binary: E6 |
| X6 | 10 | **success**: the new bag lines the can, rim over the edge | binary: E7 |
| X7 | 4 | **success**: the lid closed | binary: E8 |
| X8 | 3 | end state: lining, lid closed, full bag gathered and aside, hands off | Gate E7. 1/4 each at the last frame |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test; also the real 3.14 null run with no bags: their signals raise, events undetected).
  Hygiene items (M2, M3, M5, C3, C7) x p; return, can displacement and end state gated (M7: E8; M8: E2; X8: E7).
- **Each event is gated on its action**: E2 needs a hand on the lid as it opens (`lid_opens_by_itself`); E3 needs a
  hand on the bag and the WHOLE bag out of the interior (`bag_lifted_part_way`); E4 needs a hand at the rim since E3
  and the gathered state to persist hands-off (`top_left_open`, `tie_springs_open`); E5 needs every vertex off the
  footprint (`set_down_against_the_can`); E6 needs a hand on the new bag; E7 needs the rim over the edge all round
  (`new_bag_dropped_inside`, `rim_over_half_the_edge`) and the full bag out first (E3); E8 needs a hand on the lid after
  the bag is in (`lid_left_open`).
- **The lid's logged angle is re-checked** against the hand contacts (E2, E8) and its geometry (C1 from the lid's front
  edge computed at the logged angle).
- **Vertex tests in the can's frame**: a can that is shoved does not make a bag "out" or "lining" (M8 also costs it).
- Chains: X2-X4 hang on E3; X6 / X7 on E7; X1 / X5 stand alone. Manner items (C1, C2, C4, C5, C6, C7, M4, M6) score
  whenever their action happened (fakes `lid_lifted_by_the_middle`, `bag_lifted_by_the_bottom`, `bag_dropped`,
  `one_hand_lines`, `lid_slammed`, `leaning_on_the_can`, `slow` lose exactly their own item).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Hand moves (E1) | 10 cm | chosen | standing: the hands hang at the sides |
| Lid open / hold / hand before | 70 deg / 0.5 s / 1 s | chosen | open enough to lift a 0.48 m bag past the lid's edge (stop at 100) |
| Lid front (C1) | 6 cm | chosen | the lip overhangs 12 mm, 16 mm deep |
| Lid closed / hold | 5 deg / 1 s | chosen | the rig's resting lid -0.05 deg |
| Hand on the bag / at the rim | 0.5 s / 5 cm | chosen | rim vertices ~6 cm apart |
| Tied: rim radius / hold | 5 cm / 2 s | chosen | a gathered neck (the brief); no knot model |
| Set aside: floor / margin / still | 2 cm / 2 cm / 2 cm/s for 0.5 s | chosen | vertex radius 1 mm |
| Opened (E6) | rim radius 0.15 m | chosen | folded packet ~0.06 m, open mouth ~0.25 m |
| Lining: rim over / drop / bottom in / hold | 90 % / 20 cm / 80 % / 1 s | chosen | "rim over the edge" all round |
| Time band M4 | 60 s full, 0 at 120 s | estimate / chosen | replacing a kitchen bag ~30-60 s (estimate; no timed study found) |
| Lid closing speed C5 | 90 deg/s full, 0 at 360 | chosen | the soft-close lid let go short of vertical closes at 41 deg/s (rig) |
| Set-down speed C6 | 0.5 m/s full, 0 at 2 m/s | chosen | a 0.4 m drop lands at 2.8 m/s |
| Leaning C7 | 30 N full, 0 at 80 N | chosen | measured: sustained hand force at the standing body ~20-30 N before the stance is lost |
| Can displacement M8 | 3 cm full, 0 at 10 cm | chosen | |
| Path ratio M6 | 1.6 / 2.5 | chosen (as the kit / tv_remote M6) | |
| Can (scene) | 648 x 470 x 356 mm, 9.8 kg | V | Target A-78833706 (simplehuman 13 gal rectangular step can) |
| Lid (scene) | 0.8 kg, stop 100 deg, damping 2 N m s | estimate | soft-close (the listing's name, V); the rig closes it in 5 s from 85 deg |
| Liners (scene) | 0.48 x 0.37 x 0.75 m, 22 g, 0.9 mil LLDPE | estimate / V | sized from the can (adaptation 3); 24 x 27 in, 0.9 mil, 200 bags 4.40 kg (Lavex 501LD13WU, V) |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Open = lifted by hand to >= 70 deg; by the lip full (CHOICE 1, CHOICE 3). 2. Pulled out = nothing left in the
interior, a hand on it; both hands at the rim full. 3. Tied = gathered neck (<= 5 cm) staying 2 s hands-off (CHOICE 2).
4. Set aside = on the floor off the footprint, still, set down. 5. Unfolded = mouth open (>= 15 cm). 6. Rim over the
edge = 90 % of the rim outside and just below the edge, the bottom inside, hands off; both hands full. 7. Lid closed
after the bag is in, gently. 8. Standing in place, no leaning. 9. Return: kit home.

CHOICE 1 (the lid by hand): the step pedal is not modelled (text.md adaptation 2).
CHOICE 2 (tied): the gathered-neck proxy; a knot needs film self-friction / plasticity, which the planned 2D flex lacks.
CHOICE 3 (lid grip): the text's lip grip full, any other lid contact half.

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility first | the lid rig (feasibility.md) and the standing envelope before the items; standing reach listed |
| Gate events on their action | E2 / E8 hand on the lid; E3 hand on the bag; E4 hand at the rim, hands-off hold; E7 after E3 + E6 |
| Mechanism state re-checked | the lid angle with the contacts and the lid geometry |
| One start is not a benchmark | perturbation.yaml: the can + full bag +-3 cm, +-10 deg, 8 + 8 fixed starts (seed 16) |

Fakes (tests run them all): lid opens by itself; bag lifted part way; top left open; tie springs open; set down
against the can; new bag never opened; new bag dropped inside; rim over half the edge; lid left open; lid lifted by the
middle (C1 half); bag lifted by the bottom (C2); bag dropped (C6); one hand lines (C4 half); lid slammed (C5); leaning on
the can (C7); slow (M4); no return (M7).

## 8. Feasibility status (items nobody can pass yet)

Pending_physics: no bag before the flip, every item from E3 on is unpassed and untested on a body. Specific risks
(feasibility.md): the standing body's reach to the floor-standing bag's neck and to the packet on the counter (a lean),
the ~20-30 N standing force limit for lifting the 1.27 kg bag out (12.5 N load: inside), the cost of two 365-vertex
bags with selfcollide (~50 ms/step at rest standalone, estimate), and whether a gathered film neck
stays gathered with no stiffness (it should: nothing springs it open).
