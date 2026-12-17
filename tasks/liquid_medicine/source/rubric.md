# liquid_medicine (ADL-059) rubric: Pour liquid medicine into a dosing cup

Draft v1 (2026-11-15). Seated relocation (triage: relocate-approved, "medicine cabinet within seated reach").
Pattern: tasks/refill_soap (cabinet, thread, pour) with the authoring rules (either hand, AUTHORING 14 holes 1-16).
Implementation: tasks/liquid_medicine/rubric.py; fakes: tasks/liquid_medicine/fakes.py; tests:
tests/test_rubric_liquid_medicine.py.

## 0. Primitives

- **Logged:** the body links; objects `cabinet` (frame = the door's handle; entities cabinet, cabinet_door,
  cabinet_mount), `bottle` (entities bottle, bottle_neck), `cap` (entities cap, cap_engaged, cap_shell: the inner cap and
  its outer shell are one entity), `dosing_cup`; particles `medicine` (150, v_p 0.28 mL); extra/cabinet_q (door angle,
  cross-check only), extra/cap_push (the outer shell's depression, m), extra/cap_shell_spin, extra/cap_thread_*.
- **Scene constants:** cabinet mount box_world; cap h_seat, h_free, phi_eng (390 deg), cr {lug_gap 1 mm, engage_N
  9.33, preload 8 N, travel 2.5 mm}; bottle and cup interior profiles; dosing_cup line_ml 10.
- **Derived signals:** door angle from the handle frame's yaw; cap yaw relative to the bottle, its increments counted
  only while the cap touches the bottle (NET signed sums: AUTHORING 14 hole 3); cap height along the bottle axis; the
  hands' NET force on the cap along the bottle axis (force x normal summed: hole 2); particles inside each container's
  interior (of those in the bottle at t = 0).
- **Grasp predicate:** K.grasped_by (thumb or palm opposing >= 2 long fingers, > 0.5 N), either hand.

| ID | Event | Definition (first frame meeting it; undetected = infinity) |
|---|---|---|
| E1 | Hand on the door | a hand link touches the door or its bar |
| E2 | Door opened | door angle >= 45 deg (pose-derived, matching extra/cabinet_q within 3 deg), a body link on the door in the 1 s before |
| E3 | Bottle taken out | after E2: the bottle's base leaves the carcass with a body link on it within 0.2 s (any hand shape: hole 5) |
| E4 | Dosing cup taken out | as E3 for the cup |
| E5 | Cap pushed and turned off | cap >= 5 mm above h_free, off the neck, after a NET >= 80 % of 390 deg CCW; a hand on it and the PUSH on >= 50 % of the turning frames (push = extra/cap_push >= 0.8 x lug gap AND NET axial hand force >= 0.8 x 9.33 N) |
| E6 | Pour start | after the cap is physically off: >= 3 particles in the cup with a hand holding the bottle tilted >= 45 deg in the 0.5 s before |
| E7 | Pour end | after E6: cup count steady (< 1 particle change) over 1 s, bottle within 30 deg of upright |
| E8 | Cap pushed and turned back on | after the cap came off and E7: seated (drink_water E14) after >= 90 % of the turn CW, hand + push on >= 50 % of the turning frames |
| E9 | Bottle back | after E3 (E7, E8 when they happened): in the carcass on its floor, <= 15 deg tilt, still, no body link on bottle or cap, 0.2 s; a body link on it in the 0.3 s before its last entry (hole 7) |
| E10 | Door closed | after E9 (else E2): door <= 1.5 deg with a body link (hand OR forearm) on the door in the 1 s before |
| E11 | Hands home | after E10: both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | fraction of E2<E3, E2<E4, E5<E6, E6<E7, E7<E8, E8<E9, E9<E10, E10<E11 |
| M2 | 2 | Stays seated | K.check_seated; x progress |
| M3 | 4 | "at a person's pace (about 35-40 s)" | the earlier wrist onset (either hand) before E1 -> E11: full <= 60 s, 0 at 120 s |
| M4 | 5 | Plausible motion | K.check_plausibility (bottle, cap, cup; table, chair, cabinet mount); x progress |
| M5 | 3 | "carry both upright" (the bottle) | gate E3; max tilt over the carry out (lift-off to first table touch) and back in: full <= 20 deg, 0 at 45 |
| M6 | 3 | "tilt it slowly" | gate E6; peak tilt rate from 3 s before E6 to 1 s after: full <= 120 deg/s, 0 at 360 |
| M7 | 3 | "return both hands to your lap" | gate E10; K.check_home("R") |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | A hand holds the bottle in a grasp through the pour | gate E6; grasped by EITHER hand at E6 and over [E6, E7] (hole 13) |
| C2 | 5 | "one hand holds the bottle still" while the other turns the cap | over the cap's turning frames, the hand NOT on the cap touches the bottle; full >= 70 %, linear below |
| C3 | 4 | A person-like push | gate E5; peak NET axial hand force on the cap while turning: full <= 30 N, 0 at 60 N |
| C4 | 6 | Only hands (forearms on the door / table top) touch the cabinet, bottle, cap, cup; nothing else | K.check_allowed_contacts; x progress |
| C5 | 5 | A person-like grip on the bottle while pouring | gate E6; K.grip_load of the hand holding it at E6, the full bottle's mass: full 4.5-6.2, 0 below 2 / above 12 |
| C6 | 4 | The bottle put back gently | gate E9; peak bottle-cabinet floor force from 0.3 s before the landing (the bottle-floor contact run that ends at E9, not before E3 / E7 / E8) to 0.3 s after E9: full <= 10 N, 0 at 30 N (section 9) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 2 | The door is opened | E2 |
| X2 | 3 | The bottle is taken out | E3 |
| X3 | 2 | The dosing cup is taken out | E4 |
| X4 | 5 | The cap is pushed and turned off | E5 (turn, hand and push evidence) |
| X5 | **16** | **The cup is filled to the marked line** (success) | last frame: dose = particles in the cup x v_p; error vs 10 mL: full <= 10 %, 0 at 40 %; 0 without a valid pour (E6) |
| X6 | 6 | The bottle is recapped | gate E5; E8 |
| X7 | 5 | The bottle is back in the cabinet, upright | E9 |
| X8 | 3 | The door ends closed | gate E10; door <= 1.5 deg at the last frame |
| X9 | 3 | Little medicine spilled | gate E6; particles outside bottle and cup / particles that left the bottle: full <= 5 %, 0 at 25 % |

## 4. Gating and anti-exploit

- **Doing nothing**: 0 (M2, M4, C4 x progress; everything else needs an event). Real null run: taskcheck.
- **Push-and-turn re-checked, not trusted (hole 2, tampering):** E5 / E8 need BOTH the logged shell depression and a
  NET axial hand force re-derived from the contact records. Fakes no_push, push_logged_only, push_force_only: no E5, no
  E8 (X4, X6 = 0). A squeeze around the shell (opposed radial forces) has zero NET axial force (hole 2).
- **Hole 3 (wiggles):** the unscrew / re-screw turns are NET signed sums: fake cap_wiggled_off has no E5.
- **Pour gated on the action:** E6 needs a hand holding the bottle tilted >= 45 deg (fake_pour: no E6, X5 = 0). E6 is
  gated on the cap being physically off, not on E5's manner, so a push-and-turn the rubric cannot verify costs X4 / X6
  but not the dose (no cliff on a manner check).
- **Dose band both ways:** overdose (20 mL) X5 = 0; underdose (7.6 mL) X5 partial only (lost_only X5).
- **Hole 5 (outcome by another body part):** taken out by any body link; the door closed by the forearm counts
  (door_shut_by_forearm >= 97).
- **Hole 7 (nobody carries it):** E9 needs a body link on the bottle within 0.3 s before its last entry
  (bottle_tossed_in: no E9). refill_soap's 1 s window was too wide here (a bottle let go 0.8 s before entry counted).
- **Hole 9 (hand still doing the job):** E9 needs no body link on the bottle or cap for 0.2 s (never_let_go: no E9).
- **Hole 13 / 14.1 (either hand):** left_hand_roles (left pours and turns, right steadies) >= 97; C1 = either hand;
  C5 follows the hand holding the bottle at E6.
- **Hole 8 (free points):** X8 (door closed) is gated on E10, which needs a door that was opened (E2) and closed by the
  body.
- **Manner never gates the chain:** C2 (steady), C3 (push force), C5 (grip), M5 / M6 are scored whenever the action
  happened; lost_only fakes no_steady (C2), hard_push (C3), slow (M3).
- Holes 1, 4, 6, 10, 11, 12, 14, 15, 16: 1 (touch-only gates) none: every event names its action; 4 no release-height
  item; 6 starts drawn with a >= 5 mm gap (15.6 mm closest); 10 no "stays put" item; 11 / 12 no limp material; 14 no
  speed band derived from a mean (M6 is chosen); 15 the cap and shell are one entity (a push on the shell is a push on
  the cap); 16 no tool stroke.
- Hole 21 (a slam at the landing, the let-go later; section 9): C6 reads the force from the landing; fake `slam_setdown`: C6 0, nothing else lost.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| DOOR_OPEN | 45 deg | chosen | as refill_soap |
| DOOR_SHUT | 1.5 deg | derived | as refill_soap (catch gap 0.4 deg + margin) |
| UNSCREW_FRAC / SCREW_FRAC | 0.8 / 0.9 | chosen / as drink_water's re-screw rule | refill_soap |
| PUSH_DEPTH_FRAC, PUSH_FORCE_FRAC, PUSH_FRAC | 0.8, 0.8, 0.5 | chosen | margins for 60 Hz sampling and contact noise |
| engage_N | 9.33 N | estimate (builder) | spring preload 8 N + 1333 N/m x 1 mm; no measured push force for push-and-turn closures found |
| POUR_TILT / POUR_START | 45 deg / 3 particles | chosen | as refill_soap; 3 particles = 0.84 mL |
| DOSE_FULL / DOSE_ZERO | 10 % / 40 % | chosen | 1 particle = 2.8 % of the line; dosing errors > 20 % are counted as errors in parent studies (Yin et al. 2010, U) |
| SPILL | 5 % / 25 % | chosen | as refill_soap |
| TIME | 60 / 120 s | estimate / chosen | a person ~35-40 s (no timed source) |
| GRIP_BAND | 2 / 4.5 / 6.2 / 12 | derived / chosen | the grip-load v2 (AUTHORING 7.4) |
| PUSH_N | 30 / 60 N | chosen | 2.6x the full-stroke spring force; index-finger push maximum ~50-60 N (Di Domizio & Keir 2010, V-cit) |
| SETDOWN | 10 / 30 N | chosen | as refill_soap |
| TILT_RATE | 120 / 360 deg/s | chosen | as refill_soap |
| CARRY_IN_S | 0.3 s | chosen | hole 7 (see section 4) |

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings" 1-10: take = moved out by the body; remove the cup = taken out;
push-and-turn = >= 80 % CCW with hand + push evidence; to the line = +-10 % full, +-40 % none, final amount; either
hand; recap = >= 90 % CW seated with push; return = upright on the floor, released, carried in; door closed by hand or
forearm; the cup stays out; slow pour = manner.

## 7. Lessons applied, and the fakes

- refill_soap's door / take-out / thread / pour signals; drink_water's rules (turns counted while touching,
  re-screw 90 %, coaxial seat); AUTHORING 14.1 (either hand) and holes 2, 3, 5, 7, 9, 13.
- EXPLOITS (21): no_push, push_logged_only, push_force_only, cap_wiggled_off, cap_pulled_off, cap_pushed_on,
  fake_pour, overdose, underdose, big_spill, left_hand_roles, bottle_out_contactless, bottle_tossed_in, never_let_go,
  bottle_not_returned, door_left_open, door_shut_by_forearm, cup_left_in_cabinet, no_steady, hard_push, slow.

## 8. Feasibility status

See source/feasibility.md. Reach: every required contact class A / B (taskcheck). Rigs: the child-resistant cap
(no turn without the push, unscrew and re-cap with a 14 N push) and the dose pour
(source/feasibility.md section 2). No body has passed any item after the door yet: the push-and-turn with a
held bottle, the precise pour, and the re-cap are untested with the body (as every task when drafted).

## 9. Changes after review (2026-11-15)

- **Pour events without a pour (major; AUTHORING section 14 hole 22).** Old: a particle counted in
  the dosing cup (`in_cup`) when inside its interior grown by 3 mm, even while still inside the bottle. When the bottle's mouth
  is at the dosing cup's rim the two interiors overlap (the success fake's own poses: 1184 of 6416 bottle-interior grid points (18 %) inside the cup's +3 mm region at t 9.8 s; soda_pour's rig probe: 44-67
  in-can particles counted in the glass at 60-88 deg tilt before any flow), so E6 (pour start) / E7 (pour end) fire with nothing poured. A review
  probe: nothing poured 62.8; plus 20 particles still in the bottle lying in the
  overlap 84.0. New: a particle inside the bottle's interior is never in the dosing cup (`cup & ~bottle`); the end fill is
  read after the bottle is put away, so normal runs score the same. Fake `rim_overlap_no_pour`: no E6 / E7.

- **A slam at the return unseen (moderate; AUTHORING section 14 hole 21).** Old: C6 read
  the bottle-cabinet force within 0.3 s of E9, and E9 is the first frame of the 0.2 s hands-off window, so a landing
  more than 0.3 s before the let-go was never read. The success fake itself lands at 42.00 s and lets go at 42.40 s.
  A review probe: a 40 N or 80 N bottle-floor spike at the landing kept C6 4/4 (total 100.0).
  New: the window runs from 0.3 s before the landing (the first frame of the bottle-floor contact run that ends at E9,
  not before the last of E3 / E7 / E8) to 0.3 s after E9; a run that reaches back to that bound keeps the old window.
  Fake `slam_setdown` (40 N at the landing, let go 0.4 s later): C6 4/4 -> 0 (100.0 -> 96.0), nothing else lost.
  Success unchanged (C6 4/4 at 0.6 N). No stored runs to re-score. taskcheck --qa --no-sim READY, 23/23 exploits, 28 tests.
