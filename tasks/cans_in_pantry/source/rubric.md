# cans_in_pantry rubric (ADL-076 "Put canned goods in the pantry")

DRAFT v1 (2026-11-14). Implements tasks/cans_in_pantry/rubric.py; the text is text.md. Structure as
tasks/tv_remote/source/rubric.md. 100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

**Logged:** the body links; objects `pantry` (the cabinet's bar pull: the fixture's handle frame, z along the bar), `tote`,
`can_a`, `can_b`, `can_c`; entities `pantry` (bar), `pantry_door`, `pantry_mount` (carcass incl. the shelf), `tote`,
the cans; extra `pantry_q` (hinge angle, rad). Constants: the fixture's joint (axis, pivot), `handle_pose0`, the
mount's box (centre, half sizes, front normal), the panel thickness; each can's radius and `front_axis` (+x: the
label).

**Derived signals:**
- door angle q = the turn of the handle frame's x axis about the hinge axis since `handle_pose0` (from the logged
  pose; the logged `pantry_q` must agree within 3 deg + 2 deg sampling tolerance, else the frame does not count);
- hand on the door = any hand link touching `pantry_door` or `pantry` (> 0.5 N);
- can lifted = >= 3 cm over its start and touching no support (table, carcass, tote, another can) at > 0.01 N;
- held_by(can) = the right (1) or left (2) hand's grasp (K.grasped_by: thumb opposing >= 2 long fingers, normals >= 90
  deg apart) & that hand alone touches it & lifted;
- on the shelf = the can's base centre inside the cabinet's interior footprint (minus its radius, +5 mm), its base
  within -5 / +10 mm of the shelf top, axis within 10 deg of vertical;
- label out = the label direction (front_axis turned by the can's pose), on the floor plane, within 45 deg of the
  cabinet's outward normal.

**Events** (first frame meeting the definition; undetected = infinity):

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a wrist above the table top |
| E2 | door opened | q crosses 45 deg upward, a hand on the door in the second before |
| E3 / E5 / E7 | can A / B / C lifted | held_by > 0 for >= 0.2 s |
| E4 / E6 / E8 | can A / B / C on the shelf | after its lift: on the shelf, still (0.5 s forward), no hand on it, for >= 0.2 s |
| E9 | door closed | after E2 and the last of E4 / E6 / E8: q crosses below 3 deg and stays 0.2 s, a hand on the door in the second before |
| E10 | hands home | after the last of E4 / E6 / E8 / E9: both wrists within 5 cm and 30 deg of t = 0, still |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 5 | door opened before the cans go in, closed after; each can lifted before it is set | fraction of E2 < E4, E6, E8; E3 < E4; E5 < E6; E7 < E8; E4, E6, E8 < E9; E9 < E10 |
| M2 | 2 | stays seated | K.check_seated (pelvis on the seat >= 98 %, <= 10 cm); x progress |
| M3 | 3 | person-like time | first hand-movement onset (either hand) to E10: full <= 30 s, 0 at 60 s |
| M4 | 5 | each can carried in one smooth movement | mean over the cans of ramp(LDLJ of the carrying wrist from the lift start to the release; full >= -6, 0 at -12); a can not carried to the shelf scores 0 |
| M5 | 5 | physically plausible motion | K.check_plausibility (joint limits, penetration, self-penetration, speed caps); x progress |
| M6 | 2 | the hand reaches directly for the first can | wrist path / straight line from the hand's onset (after E2) to the grasp's closure: full <= 1.6, 0 at 2.5 |
| M7 | 3 | both hands return to their original position | E10 -> 1, else the mean of K.check_home per hand; gated on a can on the shelf |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | each can carried in the hand from the tote to the shelf | per can: (the lifting hand's grasp holds on >= 95 % of (lift, release) + the can touches a support on <= 1 % of (lift, set) excluding its final touchdown, K.carry_touch_frac) / 2; mean over the cans |
| C2 | 5 | person-like grip | per can: band(grip / load of the lifting hand; 2.0, 4.5, 6.2, 12.0); mean |
| C3 | 6 | only the hands touch the cans, the door and the cabinet; nothing else | K.check_allowed_contacts: hands -> cans, door, pull, carcass, tote, table top; forearms -> table top, carcass top; pelvis / legs / torso as K.ALLOWED_SEATED; x progress |
| C4 | 4 | the door is closed gently | peak |dq/dt| in the 0.3 s before E9: full <= 2 rad/s, 0 at 5 |
| C5 | 4 | each can set down, not dropped | per can: the release frame (last hand contact before its E_set) at most 3 cm above where it rests -> 1, else 0; mean |
| C6 | 4 | each can grasped without being pushed around first | per can: largest horizontal displacement between the grasping hand's onset (after the previous can's release) and the grasp's closure: full <= 1 cm, 0 at 3 cm; mean |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 6 | "Open the pantry door" | E2 detected |
| X2 / X3 / X4 | 7 each | can A / B / C stands upright on the shelf | its E_set detected and on the shelf, hands off at the last frame -> 1; dropped (released > 3 cm above) -> 0.5 |
| X5 | 6 | each can's label faces out | per can on the shelf at the end: label out at the last frame; mean over the three cans |
| X6 | 7 | "Close the door" | E9 -> 1 (0.5 if open again at the end); gated on E2 |
| X7 | 5 | "All cans upright on the shelf with labels out; pantry closed" (the row's success criterion) | all three X2-X4 full with labels out, E9 and q <= 3 deg at the end, the tote within 5 cm / 10 deg of its start; gated on a can on the shelf |

## 4. Gating and anti-exploit

- Doing nothing: C3 / M2 / M5 take the progress multiplier, M7 and X7 are gated on a can on the shelf, X6 on E2;
  every other item needs an event doing nothing cannot fire. The real 2 s null run scores 0.0; the fake 45 s null log
  scores 0.
- The door's state is recomputed from the handle's pose and tied to a hand on the door in the second before each
  crossing: a door swung by the mechanism or a tampered `pantry_q` earns nothing (fake `door_without_hand`).
- A can counts only if it was lifted in one hand's grasp (thumb opposing two fingers, off every support): tipped out,
  slid out or flicked out cans earn none of their items (fakes `tipped_in_tote`, `slid_not_lifted`, `flicked`).
- "On the shelf" needs the base on the shelf top: a can on top of another (`stacked`) or on the table in front of the
  cabinet (`carried_past`) does not count; a can knocked over later loses its item (`knocked_over`).
- Chains are chosen: each can stands alone (one can on the shelf earns its X item and its share of the per-can items:
  fake `one_can_only` <= 65); the door items stand alone (opened, closed after opening).
- Manner never gates: grip, smoothness, gentle door, set-down height and pushing lose only their own items
  (`crushing_grip`, `slammed_door`, `dropped_can`, `pushed_first`, `slow`). Either hand may do anything
  (`left_hand_cans` >= 90).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| LIFT_M | 3 cm | chosen | as drink_water E4 |
| OPEN_MIN | 45 deg | derived | at 45 deg the 0.30 m door's free edge is 0.21 m in front of the hinge, at x -0.06; 4 cm in front of the opening the leaf is at x -0.23, so a can carried in from the tote on the right passes clear (scene geometry) |
| CLOSED_MAX | 3 deg | chosen | as toys_in_lidded_bin; the catch's range is ~2 mm at the free edge (0.4 deg): 3 deg also accepts a door resting on the catch |
| HAND_WIN_S | 1 s | chosen | as toys_in_lidded_bin |
| Q_AGREE | 3 deg (+2 sampling) | chosen | as tv_remote's re-check tolerance |
| UPRIGHT_DEG | 10 deg | chosen | a can standing on a flat shelf tilts < 1 deg; 10 deg tolerates a can leaning on a neighbour |
| LABEL_DEG | 45 deg | chosen | half of the 90 deg turn between a frontal and a side-facing label (text.md reading 5) |
| SHELF_DZ | -5 / +10 mm | chosen | standing on the shelf (contact penetration < 1 mm), not on another can (+101 mm) |
| DROP_M, DROP_FACTOR | 3 cm, 0.5 | chosen | as toys_in_lidded_bin |
| TIME_FULL / ZERO | 30 / 60 s | chosen | an estimate of a person's ~15 s (open ~2 s, three cans ~3-4 s each with the label turn, close ~1.5 s; no timed study of this sequence found); full at 2x, 0 at 4x |
| GRIP_BAND | 2.0 / 4.5-6.2 / 12.0 | derived / chosen | grip-load v2 (Flanagan & Wing 1997; Ebner-Karestinos et al. 2016: two-digit GF/LF 2.25-3.1 -> summed 4.5-6.2); 0-points as the template |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's check_smoothness defaults (a single minimum-jerk movement is -5.3) |
| HELD_FRAC, SUPPORT_FRAC | 95 %, 1 % | chosen | as the template |
| DOOR_W_FULL / ZERO | 2 / 5 rad/s | chosen | 2 rad/s moves the free edge at 0.6 m/s |
| PUSH_FULL / ZERO | 1 / 3 cm | chosen | as the template (1 cm), 0 at 3 cm |
| TOTE_MOVE_M, TOTE_TILT_DEG | 5 cm, 10 deg | chosen | "the bag stays in place" |
| PATH_FULL / ZERO | 1.6 / 2.5 | chosen | as tv_remote M6 |
| forearm on the carcass top | allowed | chosen | resting the forearm on the shelf's front edge while placing a can is common |

## 6. Assumptions from ambiguous text

The list of text.md "Ambiguities and readings": (1) either hand; (2) "open" = >= 45 deg by a hand; (3) "take each can
from the bag" = lifted in one hand's grasp, around the body or from above; (4) "stand it upright on the shelf" = base
on the shelf, <= 10 deg, set down (dropped = half); (5) "label facing out" = within 45 deg of the cabinet's front, any
way of turning it; (6) "close the door" = < 3 deg at the end, by a hand, gently; (7) the tote stays in place; (8)
"original position" = the t = 0 wrist pose.

## 7. Lessons applied, and the fakes

- Mechanism state recomputed from poses and tied to a hand (a shared lid / door pattern; tv_remote's re-check).
- The carry's own touchdown is excluded from C1's support share (K.carry_touch_frac).
- Object-support contacts at 0.01 N (as drink_water).
- The required grasps were reach-checked first: the wrap of a can in the tote from the front-above is class C / C*,
  so the text admits the grasp from above (class A); the pull is held handshake-style (class A; palm-facing is D).
- Fakes (tasks/cans_in_pantry/fakes.py): success 99.6; null 0; 18 exploits / manner fakes (tests 22 pass).

## 8. Feasibility status

No policy has run this task; every item is unpassed. The hard parts: the door arc and its release, the grasp from
above out of the tote, the label turn, the class-B placements (source/feasibility.md).

## 9. Changes after review (2026-11-14)

**Release = the end of the grasp (hole).** The release (C5, the X2-X4 "dropped" half, C1's held share, M4's carry end) = the
last frame the lifting hand GRASPS the can before its first touchdown after the last held frame (old: the last hand
contact before E_set, so a 0.1 s fingertip tap after a 6 cm drop restored C5 and X2: 89.8 -> 98.0). Fake
`dropped_then_tapped` now loses exactly what `dropped_can` loses.

**Door moved by a hand or forearm (change rule (b), AUTHORING rule 5).** E2 / E9 need a hand OR forearm link on the door at
the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (the frames since the door last moved slower than
0.2 rad/s, at most 3 s); old: a HAND in the second before, so a forearm close lost X6, X7 and C4 (74.9). The hand
stays in the text and C3 charges the forearm-door contact. Fake `forearm_close`: E9 fires, >= 93. Thresholds added:
CROSS_WIN_S 0.1 s, PUSH_FRAC 50 %, SWEEP_STILL 0.2 rad/s (chosen). Same rule as toys_in_lidded_bin and
microwave_leftovers.

### C4 window opens at the first entry into the closed band (2026-11-16; AUTHORING 14 window rule)

C4 judged the closing speed only in the 0.3 s before the FINAL entry into the closed band. A door slammed shut that
rebounds out of the band and is then closed gently was judged by the gentle close alone. The window now opens 0.3 s
before the FIRST entry into the band since the door was last >= 15 deg from closed (chosen: 5 x the band; `slam_lo` in
rubric.py). If the door was never that far open before the event, the window is the old one. Probe (the success fake with the rubric's state rewritten to a slam at 1.5 x the zero-credit speed, a
rebound to 2 x the band within 0.1 s, and the original gentle entry 0.8 s later): C4 4.00 -> 0.00 (total 100.00 -> 96.00); the success fake is
unchanged. No fakes.py entry (the probe rewrites the state function, not the log).

### Episode 45 -> 60 s (2026-11-24; episode length only, no item changed)

**Old:** episode.duration_s 45 ("~3x a person's ~15 s"). **New:** 60 s = TIME_ZERO, the time at which M3 gives 0. Task
version 1 -> 2. M3 (full <= 30 s, 0 at 60 s), every other item, the scene, the start label directions and LABEL_DEG are
unchanged. text.md reading 5 gains one sentence (a turn may be made in several grasps).

**Why (change rule (c), applied to the episode cap, which is not a rubric item):**
- 45 s is chosen, not sourced: 3x an estimate, "no timed study of this sequence found" (section 5, TIME row).
- It contradicts the task's own M3 band: M3 still pays between 45 and 60 s, but the episode ended at 45 s, so that
  part of the band could not be reached. In the library the episode covers TIME_ZERO in about 65 of 80 tasks
  (baby_bottle, dry_pot_towel, dust_bookshelf, hair_dryer, load_washer: 30 / 60 s band, 60 s episode).
- The ~15 s estimate assumed one movement per can "with the label turn". Measured for this body at this layout
  (plan-time IK, full circle of hand headings, trunk included): one carry turns can_a by
  -30..+60 deg and can_c by 0..+75 deg; needed +180 and -90. The limit is arm reach plus wrist range (a top grasp
  with a near-horizontal forearm turns the can by wrist deviation and shoulder rotation only). So the label that
  starts facing away needs at least one re-grasp, which the estimate did not count. Not sourced: how many re-grasps
  a person uses, and their timing.
- **Not fitted:** a plan's measured chain is 55.0 s and ~57 s was proposed. 60 s
  is M3's existing zero point, set on 2026-11-14 before any policy ran. A 55 s performance earns M3 0.5 / 3.

**Rejected: candidate (A)** (start yaws -150 / 180 / -150, inside the one-carry range). It rewrites the scene text
("one faces away, one to the left, one to the right"), removes the half-turn, which is the reorientation demand the
task is tagged for, and is sized to what the current grasp family turns. Not sim-validated either.

**Tests / re-scores:** rubric.py not edited. The stored 78.88 run (the default plan, action
41.2 s) re-scored under v2: 78.875 -> 78.875, no item moved (M3 1.88 / 3, X5 2 / 6, X7 0 / 5). It was not re-simulated at 60 s. The task was L1
(unsolved), so this was treated as not a change to a verified task.
