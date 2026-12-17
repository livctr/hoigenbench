# pet_water_bowl (ADL-090): rubric

2026-11-15. Implements tasks/pet_water_bowl/rubric.py; text.md is the text the model reads. Structure
as tasks/kettle_fill/source/rubric.md (docs/AUTHORING.md section 7).

## 0. Primitives

Logged: entities `bowl` (a15_pet_bowl = cup builder at bowl size: wall boxes for the water, a hidden smooth hull for the
hands, floor plate, six feet), `mat` (free silicone mat), `faucet` (lever grip), `faucet_lever` (hub), `faucet_mount`,
`faucet_spout`, `table` (counter + basin), `chair`, `water` (400 faucet particles + 28 old-water particles, one entity);
object frames `bowl` (base centre, z up), `mat` (slab centre), `faucet` (lever frame); extra/faucet_q (rad, the lever
lift) and the emitter's extras (not trusted).

Scene constants: bowl interior_profile (inner radius 50 -> 66 mm over 42 mm, floor 5 mm), V_brim 0.447 L, rim_z 0.047 m;
mat half_extents (0.15, 0.11, 0.0015); particles v_p 1.37e-6 m^3 (calibrated in this bowl at 225 particles:
1.25 / 1.37 / 1.46e-6 at 160 / 225 / 280); faucet.old_water
{first 400, count 28}; the emitter's reservoir box; the basin's box (table constants).

Derived signals: masks per particle and frame: in the bowl (containers.Profile on the logged bowl pose), in the basin box
(not in the bowl), parked in the reservoir. n_in = all particles in the bowl; n_new_in = faucet particles (index < 400) in
the bowl; old_in_basin = share of the 28 old particles in the basin; n_released = faucet particles out of the reservoir.
n_full = round(0.75 V_brim / v_p) = 245. held_up = the bowl >= 3 cm over its start, touching no support (furniture,
floor, mat) at > 0.01 N, a hand on it. on_mat = the bowl's centre in the mat frame within the mat's half extents minus
the foot radius (53 mm), its base within 4 mm of the mat's top, tilt <= 10 deg.

Crossing rule (kettle_fill's; used by E5 E7): a lever crossing counts when a hand or forearm touches the lever within
0.1 s of the crossing frame, or on >= 50 % of the frames of the monotonic sweep that ends at it.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | a hand up | a palm above the counter top |
| E2 | bowl grasped | K.grasped_by(R or L) (thumb or palm opposing >= 2 fingers), or both hands on the bowl, >= 0.2 s |
| E3 | lifted off the mat | after E2: held_up >= 0.2 s |
| E4 | old water dumped | after E3: old_in_basin >= 80 % on a frame with a hand on the bowl in the 1 s before |
| E5 | faucet on | lever crosses 4 deg upward, crossing rule |
| E6 | fresh water in | after E5: n_new_in >= 25 % of n_full |
| E7 | faucet off | after E6: lever crosses 2 deg downward, crossing rule |
| E8 | back on the mat | after E6: on_mat and still; a hand on the bowl within 0.1 s of the first frame of that on_mat run |
| E9 | let go | after E8: no hand on the bowl for >= 0.2 s |
| E10 | hands home | after E7 and E9: both wrists within 5 cm / 30 deg of their start, stationary |

## 1. Motion (25)

| ID | pts | item | rule |
|---|---|---|---|
| M1 | 7 | order | E1<E2<E3<E4<E6, E5<E6, E6<E7<E8<E9<E10 (the text's order: dump, fill, turn off, set back) |
| M2 | 2 | stays seated (x progress) | K.check_seated |
| M3 | 4 | person-like time | first hand onset -> E9: full <= 30 s, 0 at 60 s |
| M4 | 6 | plausible motion (x progress) | K.check_plausibility (bowl, faucet; reach of the first hand on the bowl) |
| M5 | 2 | reach path | K.check_path_ratio of the first hand on the bowl up to E2 |
| M6 | 4 | hands home (gate E9) | K.check_home both hands, full 5 cm, 0 at 20 cm |

## 2. Contact (30)

| ID | pts | item | rule |
|---|---|---|---|
| C1 | 8 | never dropped (gate E3) | between E3 and E8, the longest run with no hand on the bowl and no support contact: full <= 0.1 s, 0 at 0.5 s |
| C2 | 4 | not squeezed | median over held_up frames of (both hands' summed normal force on the bowl) / ((bowl + water inside) x abs(a - g)): full <= 25, 0 at 67 |
| C3 | 7 | allowed contacts (x progress) | hands: bowl, mat, faucet parts, table (incl. basin), water; forearms: table top, water, bowl, mat; pelvis / torso / legs / head may meet the chair / floor and the water (splashes) |
| C4 | 5 | gentle set-down | K.check_force_cap bowl-mat around E8: full <= 12 N, 0 at 28 N |
| C5 | 3 | lever force | peak NET hand force on the lever within 0.3 s of E5 / E7: full <= 15 N, 0 at 40 N |
| C6 | 3 | mat stays put (gate E3) | the mat's end displacement: full <= 2 cm, 0 at 6 cm |

## 3. Manipulation (45)

| ID | pts | item | rule |
|---|---|---|---|
| X1 | 5 | picked up | E3 |
| X2 | 7 | old water dumped (gate E3) | old_in_basin at the end: full >= 80 %, 0 at 30 % |
| X3 | 4 | faucet on by a hand | E5 |
| X4 | 12 | bowl full (gate E3 & E5) | n_in x v_p / V_brim at the end: band full 60-90 %, 0 below 40 % or above 102 % |
| X5 | 4 | faucet off (gate E5) | E7 found and the lever <= 2 deg at the end |
| X6 | 8 | back on the mat (gate E3) | E8, E9, on_mat at the end and no hand on the bowl at the end |
| X7 | 5 | little spilled (gate E6) | particles outside the bowl, the basin and the reservoir at the end / (those + the particles in the bowl at the end; CHOICE 1): full <= 3 %, 0 at 15 % |

## 4. Gating and anti-exploit

Fakes in fakes.py EXPLOITS; each line names the item that closes the hole (docs/AUTHORING.md section 14):
- **hole 1 (touch-only gates)**: X2 scores the old water's place at the end, E4 needs the old water in the basin; C6 and
  C1 are gated on E3 (the bowl lifted); X6 needs the set-down (E8) and the release (E9). push_instead_of_lift: E3 never
  fires (the bowl stays on a support), total <= 15.
- **hole 2 (summed forces)**: C5 judges the NET force on the lever (force x normal, kettle_fill's net_force). C2 is a
  crush check and correctly uses the summed normal force.
- **hole 3 (absolute increments)**: none (no rotation or stroke counts).
- **hole 4 (release = last touch)**: E9 = the first 0.2 s with no hand after E8; tap_after_landing keeps >= 95.
- **hole 5 (outcome gated on the grasp manner)**: E3 needs a hand on the lifted bowl, no grip shape; two_hand_carry and
  filled_in_basin keep >= 95; E4 needs a hand on the bowl in the second before (not a grasp).
- **hole 6 (overlapping starts)**: only the bowl (with its old water) moves, within the mat; checked with --starts.
- **hole 7 (unheld arrival)**: E8 needs a hand on the bowl within 0.1 s of the touchdown: carried_by_nobody and
  tossed_onto_mat fail E8 / X6. E4 needs a hand on the bowl in the second before the dump completes (a bowl knocked
  into the sink by nobody... or knocked away does not count).
- **hole 8 (free points)**: every end-state item is gated on the event that moves its object (C6 / X2 / X6 on E3, X4 on
  E3 & E5, X5 on E5, X7 on E6); the do-nothing log scores <= 2.
- **hole 9 (end state with the hand still on)**: X6 needs E9 and no hand at the end: never_let_go loses X6 and M6.
- **hole 10 (carrying measured as pushing)**: C6 reads the mat, never the bowl; the bowl's travel is not penalised.
- **hole 11 (limp material on the body)**: water may touch every body link (splashes on the lap or arms).
- **hole 12 (threshold from an idealised shape)**: the fill band reads the particle count against the brim volume
  calibrated in this bowl (v_p at 225 particles); a brim-full bowl is ~0.95 (overfilled: X4 partial only).
- **hole 13 (role pinned to the first hand)**: no item follows a holder: C1 / C2 / E3 / E8 read either hand (or both);
  other_hand_holds and two_hand_carry keep >= 95.
- **holes 14-16**: no speed band, no part-through-part motion, no tool stroke.
- **either hand (14.1)**: the success mirrored (other_hand_holds) keeps every event.
- Others: faucet_without_hand (no E5: X3 / X4 / X5 / X6 lost), no_dump (X2 lost only + order), dumped_on_counter (X2 and
  X7 lost), faucet_left_on (X5), not_returned (X6), knocked_over (X6), slopped (X7), mat_dragged (C6), slow (M3),
  no_return (M6), crushing_grip (C2), underfilled (X4).

## 5. Thresholds and their status

| threshold | value | status / source |
|---|---|---|
| HOLD_S, LIFT_M | 0.2 s, 3 cm | chosen (drink_water / tv_remote) |
| crossing rule | 0.1 s / 50 % of the sweep | chosen (kettle_fill) |
| Q_ON / Q_OFF | 4 / 2 deg | chosen: 2 deg over the emitter's 2 deg dead band / derived: the dead band |
| DUMP_FRAC, X2 band | 80 %; 30-80 % | chosen |
| DUMP_TOUCH_S | 1 s | chosen |
| WATER_IN | 25 % of n_full | chosen (kettle_fill's E6) |
| FULL_FRAC | 75 % of the brim | chosen ('full' for a pet bowl leaves ~1 cm under the rim) |
| FILL_BAND | 40 / 60 / 90 / 102 % of the brim | chosen (text reading 4) |
| v_p | 1.37e-6 m^3 | calibrated in this bowl (pet_vp.json) |
| MAT_TILT, MAT_Z | 10 deg, 4 mm | chosen |
| TOUCHDOWN_S | 0.1 s | chosen (AUTHORING 14 hole 7, kettle_fill) |
| C1 drop | 0.1 / 0.5 s | chosen (kettle_fill C1) |
| M3 time | 30 / 60 s | estimate (~16 s for a person: see rubric.py) / chosen |
| C2 crush | 25 / 67 | derived (rim cantilever, AUTHORING 7.4: m g (2r/a - 1), r 69 mm, a ~30 mm estimate -> 3.6 x 4.5-6.2 = 16-22) / chosen (3 x 22) |
| C4 set-down | 12 / 28 N | chosen (~2.5x / 6x the full bowl's 4.8 N, kettle_fill C5's ratios) |
| C5 lever | 15 / 40 N | derived (kettle_fill C7: 4.7 N breakaway at the grip x ~3) / chosen |
| C6 mat | 2 / 6 cm | chosen |
| X7 spill | 3 / 15 % | chosen |
| M6 home | 5 / 20 cm | chosen (drink_water / tv_remote) |

## 6. Assumptions from ambiguous text

See text.md "Ambiguities and readings" 1-10: any hand or both; dump = >= 80 % of the old water into the basin from the held
bowl; filling held or standing in the basin; 'full' = 60-90 % of the brim at the end; water off implied; back on the mat =
upright, foot wholly on the mat, set down by a hand, let go; spill = water outside the bowl and the sink; no hand
preference; original position = the start pose; the mat may slide a little. Rinsing is allowed and not scored.

## 7. Lessons applied

kettle_fill's crossing rule, NET lever force and particle re-count; the dump does not gate the fill (no cliff from a
skipped step); the amount is a band item, not an event; AUTHORING v1.5 holes 1-16 each checked above.

## 8. Feasibility status

source/feasibility.md: reach (source/reach.yaml) and the mechanism rig
(the dump, the fill and the carry under a PD wrench standing in for the hand). No body has attempted the task.

## 9. Changes after review

- **CHOICE 1 (minor).** Old rule: X7's spill share = water outside the bowl and the basin / (released + 28
  old). New rule: / (water in the bowl at the end + that spilled water). Evidence: leaving the faucet running into the
  basin (up to all 400 particles) inflated the denominator up to 1.6x and so diluted a spill. Fakes unchanged
  (slopped still 0 on X7; success 100); stored runs: none.
