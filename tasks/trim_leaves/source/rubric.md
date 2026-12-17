# trim_leaves (ADL-094 "Trim dead leaves off a houseplant"): rubric specification

2026-11-15. STATUS **pending_physics** (the snip needs separation physics). Implementation:
tasks/trim_leaves/rubric.py; fakes: tasks/trim_leaves/fakes.py; tests: tests/test_rubric_trim_leaves.py.
100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

- **Logged today** (built scene): entities `plant` (pot, soil, main stem: plant_pot), `scissors` (the free lower
  half: blade + thumb loop) and `scissors_part` (the hinged upper half), table, chair; object frames `plant`,
  `scissors`; `extra/scissors_q` = the pivot angle (rad; 0 closed, + open; a4_hinged's HingeHook).
- **Planned** (pending `leaves`, builder a13_leafy_plant): seven logged objects `leaf_0..leaf_6`, each frame at its
  stalk's base on the stem with local x along the stalk; constants `dead`, `node_local` (pot frame), `dir_local`,
  `petiole_len` 0.04 m, `petiole_r` 1.5 mm, blade 70 x 45 mm. Fakes graft them onto the real rest log.
- **Scene constants used:** scissors `blade` {r_min 6 mm, r_max 54 mm, z_mid 2 mm} (task.yaml), plant `outer_radius`,
  table `z_top`.
- **Derived signals.** node(t) = plant pose x node_local. off(leaf, t) = |leaf frame + L x_leaf - node| > L + 15 mm (the stalk's leaf end; task v4, 2026-11-21: was |leaf frame - node| > 15 mm, true for an attached bent stalk). Stalk points:
  9 points s = 0..L along the leaf's x. In the jaws: a stalk point in the scissors frame with polar angle in
  [-2 deg, q + 2 deg], radius 6-54 mm, within 6 mm of the blade plane. Strokes: [last frame q >= 20 deg, first frame
  q <= 3 deg after it].
- **Snip** (reading 2, CHOICE TL-1): a stroke with a still-attached leaf's stalk between the blades on a frame where
  they are nearly shut (q <= the stalk's blocking angle 2 atan(r_stalk / r) + 2 deg at that point's radius r: the blades
  closed THROUGH the stalk), a hand on the scissors, the other hand
  on that leaf >= 50 % of the stroke, and the leaf off within 1 s after the stroke. Each leaf counted once.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | A hand up | a palm above the table top |
| E2 | Scissors taken | after E1: lifted >= 3 cm off the table, a hand on them, 0.2 s |
| E3 | First dead leaf snipped | the end frame of the first snip of a dead leaf (after E2) |
| E4 | All dead leaves snipped | the third distinct dead leaf snipped |
| E5 | Scissors laid down | after E3: resting on the table, no hand 0.5 s, still; a hand on them in the second before |
| E6 | Hands home | after E5: both wrists within 5 cm / 30 deg of t = 0, off the scissors, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<E3<=E4<E5<E6: fraction holding |
| M2 | 2 | stays seated | K.check_seated, x progress |
| M3 | 4 | person-like time | E1 -> E6: full <= 30 s, 0 at 60 s |
| M4 | 6 | plausible motion | K.check_plausibility (joint limits, penetration, speed), x progress |
| M5 | 3 | smooth reach to the scissors | LDLJ of the cutting wrist, onset -> E2 |
| M6 / M7 | 3 + 3 | each hand returns to the lap | K.check_home, gated on E5 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | scissors worked with the thumb in one loop, a finger in the other (distal type, Feix 19) | fraction of snip frames with the cutting thumb on one half and a long finger on the other; full >= 80 %; gate E3 |
| C2 | 5 | each dead leaf held in a pinch while snipped | K.grasped_by(holding hand, leaf, 1 finger) over the snip frames; full >= 80 %; gate E3 |
| C3 | 6 | holding fingers clear of the blades | min distance of the holding hand's finger link frames to the two blade edge lines during the snips: full >= 20 mm, 0 at 8 mm; 0 if the holding hand touches the scissors during a snip; gate E3 |
| C4 | 5 | nothing else touched | allowed contacts: hands on plant / scissors / leaves / table top; any body link on the leaves (hole 11); x progress |
| C5 | 7 | healthy leaves left alone | seconds of hand / scissors contact with healthy leaves after E1: full <= 2 s, 0 at 8 s; gate E3 |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 5 | scissors taken | E2 |
| X2 | 20 | **dead leaves snipped off** (the success criterion) | dead leaves snipped / 3 |
| X3 | 6 | snipped at the base of the stalk | mean over snips of ramp(cut point s: full <= 10 mm, 0 at 30 mm); gate E3 |
| X4 | 6 | healthy leaves stay on | healthy leaves attached at the end and never snipped / 4; gate E3 |
| X5 | 5 | clippings set aside | snipped leaves that come to rest on the table (frame <= 3 cm over the top, >= 5 cm outside the rim), released 0.5 s, still, a hand on them in the second before, and still there at the end / snipped; gate E3 |
| X6 | 3 | scissors laid down | E5 |

## 4. Gating and anti-exploit

- Doing nothing: 0 (hygiene x progress; every manner and end-state item gated on E3 or E5).
- Each event gated on its action: E2 needs a hand and a lift; a snip needs a stroke of the real pivot WITH the stalk
  in the jaws, the leaf coming off, the scissors in hand and the leaf held (the ADL names "hold each dead leaf": the
  slice_tomato precedent for a gate the text itself names, rule 5's exception).
- Mechanism re-checked: separation is derived from poses (the leaf's distance from its node), never trusted from a
  flag; the stroke from the logged pivot angle. A leaf already off before the stroke does not count (pulled off).
- Recurring holes (section 14): 1 (touch-only) `scissors_touched_only`; 3 (repeats) `same_stalk_thrice`; 4 (tap after
  rest) `tap_after_laid`; 5 / 14.1 (either hand) `left_hand_cuts`; 7 (no carry) `teleported_aside`; 8 (free points)
  `scissors_touched_only`, `healthy_snipped`; 9 (held to the end) `scissors_kept`; 11 (limp material on the body) in
  C4. Holes 2, 6, 10, 12 do not apply (no force item; perturbed starts gap-checked; no displacement manner item; no
  span threshold).
- Other fakes: `rigid_stop_4_0_1` (today's physics), `pulled_off`, `healthy_snipped`, `one_healthy_too`, `not_held`,
  `cut_far_from_stem`, `finger_on_blade`, `clippings_in_pot`, `brushes_healthy`, `palm_squeeze`, `slow`, `no_return`.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, REST_S, CARRY_S | 0.2 / 0.5 / 1.0 s | chosen | as drink_water / tv_remote / slice_tomato |
| LIFT_M | 3 cm | chosen | the kit's default |
| Q_OPEN | 20 deg | chosen | small scissors open ~40-60 deg (the built range 60 deg) |
| Q_SHUT | 3 deg | derived | a 3 mm stalk at r ~28 mm keeps the blades >= 2 atan(1.5/28) = 6 deg apart |
| PHI_TOL, Z_TOL | 2 deg, 6 mm | chosen | 60 Hz sampling; blade width 8 mm |
| DETACH_M, SEP_S | 15 mm, 1 s | chosen | an attached stalk's leaf end stays within L of its node (task v4) |
| STEADY_FRAC | 0.5 | chosen | as slice_tomato |
| BASE_FULL / ZERO | 10 / 30 mm | chosen | stalk 40 mm (estimate) |
| GAP_FULL / ZERO | 20 / 8 mm | chosen | link frames are joint centres (~8 mm inside the skin, estimate) |
| TOUCH_FULL / ZERO | 2 / 8 s | chosen | brushing foliage while reaching is normal |
| GRIP_FULL, PINCH_FULL | 80 % | chosen | |
| ASIDE_Z, ASIDE_OUT | 3 cm, 5 cm | chosen | |
| TIME_FULL / ZERO | 30 / 60 s | estimate / chosen | ~27 s scripted; no timed data found |
| scene: stalk 40 mm, blade 70 x 45 mm, leaf 0.6-1.5 g, node spacing 17 mm | | estimate | pothos / philodendron-class plant |
| scene: scissors 140 mm, 36 g, pivot friction 0.003 N m | | estimate | 5 in kids' / craft scissors |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-7.

## 7. Lessons applied

- slice_tomato's pattern: a cut = a tool stroke with contact, the steadying (here holding) hand gates it; the
  physics gap stated with a fake of what today's engine gives.
- AUTHORING 14 holes as listed in section 4; separation re-derived from poses.

## 7b. Changes after review

- **CHOICE TL-1.** Old rule: the stalk in the jaws on ANY frame of the stroke. Hole: the stalk
  squeezed out of the open blades, the blades shut empty and the holding hand pulled the leaf off within the second
  scored as the success (probe 99.83). New rule: the stalk must be between the blades on a frame where q <= its
  blocking angle (2 atan(1.5 mm / r) ~ 6 deg at r 28 mm, + PHI_TOL): the blades closed through it. Evidence: new fake
  `slipped_then_pulled` (no E3, X2 0, total 13.0); the success fake now keeps the stalk in the jaws' throat while the
  blades close (the scissors turn with the closing half-angle, as the edges centre a stalk), still 99.83. Tests updated.

## 8. Feasibility status

No body has passed any item; every item after E2 needs the planned leaves and the cut. The reach of every contact is
class A (source/feasibility.md). The scissors' pivot builds and rests today.
