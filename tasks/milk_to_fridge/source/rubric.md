# Rubric: put a milk carton in the fridge (ADL-020, task milk_to_fridge), pending_physics

2026-11-14. Source row: tasks/adl_library.csv ADL-020 ("Take the milk out of the bag, open the
fridge door, place the carton upright on a door shelf, and close the door." Success: "Milk upright on a fridge door
shelf; fridge door closed."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests:
tests/test_rubric_milk_to_fridge.py. Feasibility: feasibility.md. Total 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

**Logged**: link poses; objects `fridge_door` (the door's handle frame), `fridge_crisper_l/_r`, `tote`, `milk`; entities
`fridge` (cabinet, shelves), `fridge_door` (handle bar), `fridge_door_leaf` (door + bins), crisper lips / boxes,
`tote`, `milk`, `table` (the counter), `floor`; extra/fridge_door_q (not trusted), extra/stance_*.

**Derived** (CHOICE 1): the door's rotation from closed = the handle frame's rotation from handle_pose0; the door
angle = its rotation about the hinge axis; the carton's base centre in the door body frame (the constants' bin boxes
are in it). `held` = a hand's grasp of the carton (taskkit grasped_by: a thumb opposing >= 2 long fingers, either
hand). Stance: the whole-body block (extra/stance_margin, stance_lost).

| ID | Event | Definition |
|---|---|---|
| E1 | Door opened | door angle >= 25 deg; a body contact on the door when it passed 2 deg |
| E2 | Carton grasped | held >= 0.2 s |
| E3 | Out of the bag | after E2: base >= the tote's rim + 5 mm, no carton-tote contact, held |
| E4 | In a door bin | after E3: base centre inside a bin box, the base's lowest point <= 5 mm above that bin's floor (task v5), tilt <= 15 deg, touching the door leaf, 0.3 s |
| E5 | Released | after E4: no body contact with the carton 0.2 s, still in the bin, upright |
| E6 | Door closed | after E5: door <= 1 deg for 0.3 s, the carton still in its bin, upright |
| E7 | Arm hangs again | after E6: R wrist within 10 cm / 45 deg of t = 0, still |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in a workable order (CHOICE 2: the door / bag order is free) | fraction of E2<E3, E1<E4, E3<E4, E4<E5, E5<E6, E6<E7 |
| M2 | 8 | Stays standing and balanced | x p. whole-body block: 0 if the stance is lost, else 0.5 + 0.5 ramp(min margin; 20 mm -> 0), halved if a foot moves > 3 cm |
| M3 | 3 | Person-like time | ramp(onset -> E6; 12 s -> 24 s) |
| M4 | 2 | The first reach is direct | ramp(path ratio onset -> first contact with the door or carton; 1.6 -> 2.5) |
| M5 | 2 | The arm hangs again | gate E5. ramp(end distance of the R wrist; 10 -> 30 cm), halved if > 45 deg |
| M6 | 6 | Plausible motion | x p. joint limits, penetration (door, cabinet, counter, carton, tote, floor, crispers), self-penetration, speed caps, reach LDLJ |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 7 | Power grasp of the carton (thumb opposite the fingers) | 2: held at E2; 5: ramp(fraction of [E3, E4] not held; 5 % -> 50 %) |
| C2 | 5 | Person-like grip force | gate E3. band(grip / load; 0 at 1.0, full 4.5-9.3, 0 at 18.6), the hand that held it longest |
| C3 | 5 | The door is pulled by its handle | while the door opens (1 deg -> E1): a hand on the handle >= 50 % of frames -> 1; a hand on the door -> 0.5; else 0 |
| C4 | 4 | Person-like door force | gate E1. ramp(peak body force on the door; 60 N -> 120 N) |
| C5 | 5 | Only the hands touch things | x p. Allowed: hands with the carton, tote, door (handle + leaf) and the counter TOP; feet with the floor. ramp(time; 0.1 -> 1.5 s) |
| C6 | 4 | No leaning on the counter or the refrigerator | gate E2. ramp(peak body force on counter + cabinet; 30 N -> 100 N) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | The milk is taken out of the bag | binary: E3 |
| X2 | 8 | Placed upright on a door shelf and let go | binary: E5 |
| X3 | 12 | **Milk upright on a door shelf** (success, end state) | binary at the last frame: in a bin, standing on the bin's floor over the last 0.3 s (task v5), tilt <= 15 deg, resting on the door, untouched, stance never lost |
| X4 | 10 | **Fridge door closed** (success, end state) | gate E1. Binary: door <= 1 deg at the last frame |
| X5 | 5 | Nothing dropped or knocked over | gate E2. 0.5: the carton never touches the floor; 0.5: the tote tilts <= 30 deg and stays on the counter |
| X6 | 4 | Carried without bumping | gate E3. ramp(time the carton touches anything but the hand between E3 and E4 - 0.5 s; 0.2 -> 1.0 s) |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (fake and real null run): M2 / M6 / C5 x p; M5, C2, C4, C6, X4-X6 gated.
- **The door is re-checked** from the handle's pose (CHOICE 1), and E1 needs a body contact when it leaves its seal:
  `door_opens_by_itself` (the logged door opens untouched) loses E1, X4, C3, C4.
- **Each event gated on its action**: E3 needs the grasp and clearance of the rim (`tote_dragged`: the tote slid with
  the carton loses E3-E5, X1-X3); E4 needs the carton inside a DOOR bin, upright, resting (`carried_past_the_bin`,
  `on_the_inner_shelf`, `tipped_in_the_bin`, `perched_on_the_bin_lip` lose X2 / X3); E5 needs the hand off (`never_let_go`); E6 needs the door
  shut with the carton still in its bin (`falls_out_when_closing` loses X3; `door_left_open` loses X4).
- Falling (`fell`) loses M2 and X3. Leaning 80 N on the counter loses only C6; a crushing grip only C2 (tests).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Door open enough | 25 deg | chosen | the reach screen: the bin's free-edge half is class A-B at 25-45 deg |
| Door left its seal / closed | 2 deg / 1 deg for 0.3 s | chosen | the gasket model pulls the door in over the last ~1 cm (refrigerator.py) |
| Upright | 15 deg | chosen | as tv_remote's set-down tilt |
| Out of the bag | rim + 5 mm, no contact | chosen | |
| Standing on the bin's floor | lowest point of the carton's box <= floor + 5 mm (door frame) | chosen | task v5: the same 5 mm as "out of the bag"; a resting carton settles < 1 mm (rig: 0.9000 on the 0.90 floor); the lip is 80 mm |
| In a bin | the bin's interior box, 0.3 s | derived / chosen | box from the builder; hold chosen |
| Grip / load band | 1.0 / 4.5-9.3 / 18.6 | derived / chosen | the grip-load v2 band 4.5-6.2 (derived from Flanagan & Wing 1997 two-digit GF/LF); full to 1.5x the top (chosen); crushing = 3x (team rule) |
| Door force | full <= 60 N, 0 at 120 N | derived / chosen | the gasket needs ~40 N at the handle (patents 40-70 N, V-cit/U; 16 CFR 1750.6 inside-release ceiling 66.7 N, V); rig peak 48 N |
| Support force | full <= 30 N, 0 at 100 N | chosen | a hand resting on a counter vs leaning on it |
| Bump time | 0.2 -> 1.0 s | chosen | |
| Time band | 12 -> 24 s | chosen | ~6 phases x 1.5-2 s; no timed human sequence found (U) |
| Tote tilt | 30 deg | chosen | |
| Stance margin, feet, home, contact, LDLJ | as the whole-body block / drink_water | chosen / placeholder | open_lever_door rubric.md s.5 |

Scene numbers: refrigerator.py (class dimensions estimated; gasket force from patents, V-cit/U), grocery_tote.py
(estimate), catalog milk_carton_halfgal (95 x 95 x 250 mm, 1.99 kg; catalog estimate).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Out of the bag: lifted in a grasp above the rim. 2. Door opened by the person to >= 25 deg; by the handle = manner.
3. Upright on a door shelf: base centre in a bin, base on the bin's floor (<= 5 mm, task v5), tilt <= 15 deg, resting, released. 4. Door closed <= 1 deg with the
carton still in the bin. 5. Hand and order free; power grasp = manner. 6. Grip force in a human band. 7. Standing,
no leaning (a hand may rest on the counter top). 8. Carried without bumping. 9. Arm hangs again: 10 cm / 45 deg.

## 7. Lessons applied

Feasibility first (reach screen, fridge rig: two builder bugs found and fixed before any item); every event gated on
its action with a fake (section 4); manner never gates (C1-C4, C6); the success criterion split into its two end
states (X3 carton, X4 door), both checked at the last frame.

## 8. Feasibility status

No policy has run this task. Open risk: the door breakaway (~40-48 N) vs the standing body's sustained-pull limit
(~25-30 N with a lean, measured); a brief peak may pass. Every item is unpassed so far.

**Status pending_physics (2026-11-14):** the gasket breakaway (40-48 N, sudden release) was measured outside the
standing envelope (feasibility.md 2b). The rubric is unchanged; the gasket is not weakened.

## 9. Changes (2026-11-14, AUTHORING s.14)

Tests: tests/test_rubric_milk_to_fridge.py (22 pass). No stored runs to re-score.

- **CHOICE 5 (hole 7 + 8: untouched carton 35.5, door only 23.5).** E5 (released in the bin) counts only if
  the body touched the carton without a break from its entry into the bin until its last touch, and let go <= 8 cm
  above where it rests (as produce_to_crisper CHOICE 5). X3 (end state) needs E5; X4 (door closed) needs E1 + E5.
  Fakes: `tossed_into_the_bin` (X2-X4 0), `carton_moves_untouched` 13.5, `door_only_no_milk` 13.5.
- **CHOICE 6 (hole 2: net 14 / 27 / 45 N read 40 / 75 / 125 N).** C4 = peak NET force on the door (vector
  sum, 0.1 s running mean); full <= 72 N (1.5 x the rig's 48 N breakaway, derived), 0 at 144 N (chosen).
  Fake `squeeze_on_the_handle`: nothing lost. Same logging limitation as produce_to_crisper CHOICE 7.
- **CHOICE 7 (AUTHORING rule 5).** E3 "out of the bag" needed a thumb-opposed grasp; now the carton supported by the body
  alone (a body contact, touching nothing else) with its base 5 mm above the rim. C1 keeps the grasp as manner; C6 and
  X5 are gated on E3 instead of E2 (the grasp). Fake `carried_without_thumb`: outcomes kept (E3-E6 fire), C1 / C2 lost.
- **X6.** The bump time drops the set-down's own touchdown run (K.carry_touch_frac) instead of a fixed 0.5 s.
- **Layout (IK reach check, feasibility.md 1).** Heels (0.20, -0.36) (8 cm back), the tote at (0.20, 0.13), the carton at
  its right end (0.28, 0.12): at the old stance the handle bar was 0.19 m in front of the ankles (IK: D) and the carton
  in the tote was D.
- **E1's 48 N** and the carton grasp inside the tote: unchanged; pending_physics stays (pending a balance controller
  extension). The 104 mm bin for the 95 mm carton stays an estimate (refrigerator.py).
- **Scene change, task v4 (2026-11-24, rule c).** Old: door bin floors 0.90 / 1.30 / 1.52 m (0.314 m from
  bin 0's lip to bin 1's underside; v2's derived pitch, no hand in it). New: 0.90 / 1.34 / 1.56 m (0.354 m = carton 0.25 +
  0.045 hand clearance, MIL-STD-1472D "hand plus object" via FAA HFDS 2003 Exhibit 4.4.3.3, + 0.03 below and above).
  Evidence: feasibility.md "v4". No item, threshold or test changes (the bin boxes come from the builder's constants;
  22 tests pass). Stored runs: none scores past E4 (best 41-44), and all were made on the v3 scene; they are not
  re-scored and are not comparable with v4 runs. Status: implemented, taskcheck --write-rest --starts READY.
- **Rubric change, task v5 (2026-11-24; correction, stricter only; scene = v4).** Old: "in a door bin" = the
  carton's base centre inside the bin's box (z from 10 mm below the floor to 240 mm above it) + tilt <= 15 deg + any
  contact with the door leaf. Hole (AUTHORING 14; found in a body run): a carton
  perched on bin 0's LIP (base centre 2 mm inside the box at y 0.171 of 0.174, base z 0.979 = the lip's top, floor 0.90,
  leaning 11.2 deg on the door panel, door at 56 deg) fired E4, E5 and X2 / X3 (20 points; 68.03). The ADL's success is
  the milk standing on the shelf. New: E4 / E5 / E6 / X3 also need the lowest point of the carton's box (constants
  aabb, door frame) <= 5 mm above that bin's floor (BIN_FLOOR_M; basis in section 5); X3 needs it over the last 0.3 s
  (IN_STILL_S: at rest). Unchanged: the box test, 15 deg, the door contact, and CHOICE 5's "entry into the bin" (the
  box), so a carton lowered in and let go <= 8 cm above the floor still counts once it stands on the floor. Tests: new
  fake `perched_on_the_bin_lip` (old rule 98.8, new 41.3; no E4-E6, X2 = X3 = 0), a carton leaning 10 deg ON the floor
  keeps X2 / X3; 24 tests pass; synthetic success 98.80 unchanged. Stored runs re-scored:
  run v2 68.03 -> 36.75, v3 42.52 -> 35.87, v4 44.27 -> 38.10 (their E4 was the same perch), v0
  39.44 unchanged; a rig's rest (carton at z 0.9000, tilt 0) satisfies the new rule. Status: implemented,
  taskcheck --write-rest --starts READY (17 / 17 exploits).
