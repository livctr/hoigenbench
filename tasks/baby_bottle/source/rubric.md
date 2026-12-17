# baby_bottle (ADL-027 "Assemble a baby bottle"): rubric

2026-11-14. Implements tasks/baby_bottle/rubric.py (taskkit K). Text: tasks/baby_bottle/text.md.
Feasibility: source/feasibility.md. 100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

**Logged.** Objects `bottle` (frame: base centre, z up), `bottle_ring` (frame: the nipple flange's underside; at the
seat = the rim plane), `bottle_cap` (frame: the centre of its open rim). Entities: `bottle`, `bottle_ring` (ring +
nipple), `bottle_cap` (cap + its 8 fingers), `table`, `chair`, `floor`, body links. extra/bottle_ring_phi (rad, the
thread angle: 0 = seated, + = counter-clockwise from above), extra/bottle_cap_finger_q (8 x rad, + = spread).

**Constants.** objects.bottle.thread {pitch 4.2 mm, phi_total_deg 360, rim_z}; objects.bottle_cap.snap
{cap_z_in_ring -4.73 mm: the cap frame's height in the ring frame when snapped}.

**Derived signals.**
- phi_pose = (ring height above the rim in the bottle frame) x 2 pi / pitch; twist = the ring's unwrapped yaw in the
  bottle frame. A frame is VALID when |phi_pose - phi| <= 15 deg, |twist change - phi change| <= 15 deg and the ring
  is coaxial within 2 mm. tight = valid & phi <= 2 deg.
- cap_snapped = cap within 1 mm of its snapped height on the ring, centred within 1.5 mm, axis within 6 deg of the
  ring's, and every finger spread <= 5 deg.
- net_press = sum over hand-cap contact records of force x (the record's normal out of the cap) . z: the net downward
  push (a side squeeze nets ~0).

**Grasp predicates.** K.grasped_by (thumb opposing >= 2 long fingers; >= 1 for the ring turn, C2), K.held_lifted.

**Events** (first frame meeting the definition; undetected = infinity):

| ID | event | definition |
|---|---|---|
| E1 | a hand up | either palm above the table top |
| E2 | bottle held | a hand grasps the bottle for >= 0.2 s |
| E3 | ring turning | a valid frame with phi <= phi(0) - 30 deg and a hand on the ring within 1 s before |
| E4 | ring tight | after E3: tight, a hand on the ring within 0.5 s before |
| E5 | cap lifted | a hand alone holds the cap >= 2 cm up, off the table, for 0.1 s |
| E6 | cap snapped on | cap_snapped holds for 0.5 s from this frame, a hand on the cap within 0.3 s before (searched from the start: not chained on E5) |
| E7 | hands off | after E6: no hand on bottle, ring or cap for >= 0.2 s |
| E8 | hands home | after E7: both wrists within 5 cm and 30 deg of their start, stationary |

## 1. Motion (25)

| ID | pts | requirement (text) | check -> score |
|---|---|---|---|
| M1 | 6 | phases in the stated order (ring, then cap) | fraction of E2<E3<E4<E5<E6<E7<E8 that hold |
| M2 | 2 | "You stay seated" | K.check_seated; x progress |
| M3 | 3 | person-like time | onset of the right wrist before E3 -> E8: full <= 30 s, 0 at 60 s |
| M4 | 6 | plausible human motion | K.check_plausibility (joint limits, penetration, self-penetration, speed caps, LDLJ of the reach to the ring); x progress |
| M5 | 2 | the cap carried in one smooth movement | LDLJ of the right wrist over [E5, E6] |
| M6 | 2 | the right hand returns to the thighs | K.check_home("R"); gate E7 |
| M7 | 2 | the left hand returns to the thighs | K.check_home("L"); gate E7 |
| M8 | 2 | "turn, loosen, turn back, grip again": regrips do not turn the ring back | largest unscrewing back-turn in [E3, E4] (running minimum of the valid phi): full <= 10 deg, 0 at 45 deg; gate E3 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 6 | the left hand holds the bottle while the ring is turned | share of [E3, E4] with grasped_by(L, bottle): full >= 90 %, 0 at 50 % |
| C2 | 5 | the right hand turns the ring with the fingertips, thumb opposing | share of the ring-turning frames (valid, dphi < -0.2 deg) in [E3, E4] with grasped_by(R, ring, 1 finger): full >= 90 %, 0 at 50 % |
| C3 | 6 | only the hands touch the bottle, ring and cap; nothing else is touched | K.check_allowed_contacts (hands: the three objects + the table top; seated defaults); x progress |
| C4 | 5 | "presses it straight down ... a short push of roughly 10 N" | peak net_press from 0.3 s before E6 to the hands' let-go of the cap (no hand 0.2 s; capped at E7): full <= 25 N, 0 at 50 N |
| C5 | 4 | the cap carried in the fingertips | share of [E5, E6] with a hand's grasp on the cap: full >= 70 %, 0 at 30 % |
| C6 | 4 | "nothing else is knocked or pushed": the bottle | the bottle base's horizontal travel before E7 on frames when no hand grasps it (running vector sum): full <= 2 cm, 0 at 6 cm; gate E3 |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 6 | the ring turned down its thread | (phi_pose(0) - min phi_pose over valid frames with a hand on the ring within 1 s) / 360 deg |
| X2 | 14 | "the ring tight" (ADL success) | E4 |
| X3 | 5 | the cap picked up | E5 |
| X4 | 12 | "the cap on" (ADL success) | E6 |
| X5 | 8 | end state: ring tight, cap on, bottle upright (<= 15 deg) on the table, hands off | K.check_end_state at the last frame (4 checks); gate E6 |

## 4. Gating and anti-exploit

- Doing nothing: 0 (M2, M4, C3 x progress; M6-M8, C6, X5 gated; X1-X4 events).
- The ring: the logged angle is never trusted alone. E3 / E4 / X1 need it to agree with the ring's pose (height on
  the helix, twist, coaxial) and a hand on the ring. Fakes: `thread_angle_tampered` (angle to 0, pose still: E3 / E4 /
  X1 / X2 = 0), `turned_without_hand` (E3 / E4 = 0), `ring_not_turned`.
- The cap: E6 needs the snapped pose AND the fingers closed AND a hand on the cap within 0.3 s: `cap_resting_not_snapped`
  (2 mm high, fingers spread: E6 = 0, X5 gated), `cap_teleported` (E5 / E6 = 0).
- AUTHORING section 14: #1 items gated on a touch: C6 is gated on E3 (the ring actually turned), not on a touch of the
  bottle; #2 summed magnitudes: C4 uses the net downward force (`press_with_squeeze`: a 20 N side squeeze changes
  nothing); #3 summed increments: X1 and M8 use running extrema of the pose-checked angle, no sums; #4 release = last
  touch: E7 needs 0.2 s with no hand; #5 outcome gated on manner: E6 is searched from the start, not after the grasp
  E5 (`cap_carried_without_grasp`: E6 fires, only X3, C5, M1, M5 and the progress share are lost); #6 interpenetrating
  starts: the bottle moves +-2 cm, the cap stays 16-20 cm away; #7 uncarried goal: a snap needs a 7-14 N push and a
  hand on the cap; #8 free points: X5 gated on E6, C6 on E3.
  #10 carrying counted as pushing (section 9): C6 counts only the bottle's travel while no hand grasps it
  (`bottle_carried_in_hand`: lifted 6 cm, held 8 cm nearer while turning = 100; `bottle_slid_by_palm`: slid 7 cm by an
  open palm and back = C6 0).
- Either hand may do either job (the ADL names no hand): `hands_swapped` fires the whole chain and loses only C1 / C2.
- Manner never gates: C1, C2, C4, C5, M5, M8 score whenever their action happened.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| PHI_TOL | 15 deg | chosen | helix compliance 0.17 mm per 10 N (rig 2.1) = 15 deg of pitch |
| XY_TOL_M | 2 mm | chosen | the ring rides the bottle's joints (0 mm in the sim) |
| TURN_START | 30 deg | chosen | a deliberate first stroke |
| TIGHT | 2 deg | chosen | the seat is a hard stop (rig: -0.01 deg at 0.5 N m) |
| NEAR_TURN_S / NEAR_TIGHT_S | 1.0 / 0.5 s | chosen | a stroke and its regrip |
| LIFT_CAP_M | 2 cm | chosen | a picked-up cap |
| SNAP_DZ_M / SNAP_XY_M / SNAP_TILT | 1 mm / 1.5 mm / 6 deg | chosen | a resting unsnapped cap sits >= 1.5 mm higher (rig 2.2: 3.3 mm under a 3 N press) |
| FINGERS_BACK | 5 deg | chosen | rig: 1.5-2.4 deg preload when snapped, ~9 deg over the bead |
| SNAP_HOLD_S / PRESS_NEAR_S | 0.5 / 0.3 s | chosen | |
| UPRIGHT | 15 deg | chosen | as the template |
| TIME_FULL / TIME_ZERO | 30 / 60 s | chosen | estimate: a person ~10-20 s; no timed study found |
| PRESS_FULL / PRESS_ZERO | 25 / 50 N | chosen | rig snap force 7-14 N |
| BACKTURN_FULL / ZERO | 10 / 45 deg | chosen | |
| PUSH_FULL / ZERO | 2 / 6 cm | chosen | the bottle's travel while no hand grasps it (section 9) |
| TURN_GRIP, HOLD, CARRY shares | 90/50 %, 90/50 %, 70/30 % | chosen | |

Scene numbers (builder docstring): bottle 58 mm (V-cit, retailer listing of Dr. Brown's narrow 8 oz), thread pitch
4.2 mm (U), one turn finger-loose to tight (estimate), running torque 0.02 N m (estimate), masses (estimate), snap
spring (chosen; rig numbers above).

## 6. Assumptions from ambiguous text

The seven readings of text.md "Ambiguities and readings": 1 screw = turned to the stop, re-checked from the pose,
either hand; 2 tight = home within 2 deg (no torque model beyond the stop); 3 turning the bottle against a held ring
counts; 4 snapped = snapped pose + fingers back + pressed by a hand; 5 order ring then cap (M1 only); 6 the end state;
7 firmness = a press force cap near the snap force.

## 7. Lessons applied, and the fakes

drink_water (a carried-past cap fired "seated"): E6 needs the pose held 0.5 s plus the fingers closed;
tv_remote (mechanism state re-checked): the thread angle against the pose; AUTHORING section 14 (above).
Fakes (tasks/baby_bottle/fakes.py): success 100.0; ring_not_turned, thread_angle_tampered, turned_without_hand,
cap_resting_not_snapped, cap_teleported, hands_swapped, slow (M3 only), no_return, hard_press (C4 only),
press_with_squeeze (nothing), cap_carried_without_grasp, regrip_backturn (M8 only), bottle_carried_in_hand (nothing),
bottle_slid_by_palm (C6 0). Do-nothing 0.

## 8. Feasibility status

No body has attempted it. Expected hardest: one turn of the ring in fingertip strokes (10-15 strokes at the seated
body's 24-38 deg per stroke on drink_water's cap), the 8 g cap's pick-up, and a straight 7-14 N press on it. The
thread is a joint pair with the ring started finger-loose (adaptation 2); version 2 with a free ring on the generic thread.py
is proposed.

## 9. Changes

### Bottle travel counted only while no hand grasps it (2026-11-14; AUTHORING s.14 hole 10; change rule (b))
- **Old rule:** C6 = the bottle base's largest horizontal move from its start, at any frame before E7 (full <= 2 cm,
  0 at 6 cm).
- **New rule:** C6 = the largest norm of the running vector sum of the base's horizontal frame-to-frame moves, taken
  only on frames when no hand grasps the bottle (the frame a grasp ends still counts as held); same ramp, same gate E3.
- **Evidence:** the ADL asks that "nothing else is knocked or pushed"; it does not ask that the bottle stay on the table
  while it is held, and a person commonly lifts or tilts a bottle in the holding hand while turning its ring. A probe:
  the bottle lifted 6 cm and held 8 cm nearer while turning scored C6 = 0
  (96.0) under the old rule. Under the new rule the same log (fake `bottle_carried_in_hand`) scores 100.0, and an open-palm slide
  of 7 cm and back before any grasp (fake `bottle_slid_by_palm`) still scores C6 = 0 (96.0). The vector sum keeps the
  rule noise-robust (s.14 hole 3). Stored runs: none (no body has attempted the task).

### Press window runs to the hands' let-go (2026-11-15; AUTHORING s.14 hole 21 at the window's END)
- **Old rule:** C4 = the peak net downward hand force on the cap in the 0.3 s before the snap (E6).
- **New rule:** the window runs from 0.3 s before E6 to the frame the hands let go of the cap (no hand on it for 0.2 s,
  chosen = the kit's HOLD_S), capped at E7.
- **Evidence:** a fast push snaps the cap early in its force ramp (the snap needs ~7-14 N, rig), so a ram's peak comes
  after the snap, while the thumb is still on the cap, and was never read. Fake `press_overshoot_after_snap` (snap at
  the usual 12 N, then 50 N for 0.16 s, thumb still on): 100.00 -> 95.00 (C4 5 -> 0). success, hard_press and
  hands_swapped unchanged. No stored runs re-scored (none on this task).
