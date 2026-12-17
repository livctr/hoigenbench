# Rubric: refill the hand soap dispenser (ADL-036, task refill_soap), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-036 ("Open the cabinet and take out the refill,
unscrew the pump head from the dispenser, unscrew the refill cap, pour until the dispenser is nearly full, then replace
both caps and return the refill." Success: "Dispenser nearly full with pump screwed on; refill capped and back in the
cabinet; door closed."), seated relocation (a tabletop cabinet). Text: ../text.md. Code:
../rubric.py (taskkit). Fakes: ../fakes.py. Tests: tests/test_rubric_refill_soap.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `cabinet` (the door's bar pull: the fixture's handle frame),
`dispenser`, `pump`, `refill`, `refill_cap`; the 800 particles; contact records (entities `cabinet`, `cabinet_door`,
`cabinet_mount`, `dispenser`, `pump`, `refill`, `refill_cap`, `soap`, `table`, `chair`, `floor`, body links); the
mechanisms' own state: `extra/cabinet_q` (door angle, rad), `extra/<closure>_thread_{engaged, angle, h}`.

**Scene constants**: the cabinet's mount box (world centre, half sizes), handle_pose0; each closure's h_seat, h_free,
phi_eng (390 deg); the dispenser's interior profile and V_interior (214 mL); particles v_p (0.28 mL), N 800.

**Derived signals** (CHOICE 1: every mechanism state from poses):
- *door angle* = |yaw of the handle frame about the vertical relative to t = 0|; must match extra/cabinet_q within
  3 deg;
- *closure turn* = yaw of the closure relative to its bottle, incremented only while it touches the bottle
  (drink_water CHOICE 2); *h* = its offset along the bottle axis;
- *seated* = |h - h_seat| <= min(1.5 mm, 10 % of h_free - h_seat), axes within 5 deg, axis offset <= 1.5 mm, touching
  (drink_water E14 + CHOICE 12);
- *in the dispenser / refill* = particles that started in the refill and are inside the interior profile (3 mm margin);
- *held* = K.grasped_by (thumb opposing >= 2 long fingers) by either hand.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Hand on the door | a hand link touches the door or its bar |
| E2 | Door opened | door angle >= 45 deg, matching the fixture's angle, a hand on the door in the 1 s before |
| E3 | Refill taken out | after E2, the frame the refill's base leaves the carcass, if a body link touches it within 0.2 s (any hand shape: AUTHORING 14 hole 5) |
| E4 | Pump head off | >= 5 mm above h_free and off the neck, after a NET >= 80 % of 390 deg CCW (signed sum: a wiggle nets 0, hole 3) with a hand on it >= 50 % of the turning frames (CHOICE 2) |
| E5 | Refill cap off | as E4 |
| E6 | Pour start | after E4 and E5: >= 1 % of the refill's particles in the dispenser, with a hand holding the refill tilted >= 45 deg within the 0.5 s before |
| E7 | Pour end | after E6: the dispenser count changes < 0.5 % of N over 1 s and the refill is within 30 deg of upright |
| E8 | Refill cap seated | after E5 and E7: seated, reached by >= 90 % of the turn CW (drink_water CHOICE 3) with a hand on it |
| E9 | Pump head seated | as E8, after E4 and E7 |
| E10 | Refill back | after its exit from the cabinet (and E7, E8 when they happened): inside the carcass, on its floor, within 15 deg of upright, still, no hand on it, for 0.2 s; carried in (a body link on it in the 1 s before it entered: hole 7) |
| E11 | Door closed | after E10 (else E2): door angle <= 1.5 deg with a hand on the door in the 1 s before |
| E12 | Hands home | after E11: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | Fraction of 9 constraints: E2<E3, E4<E6, E5<E6, E6<E7, E7<E8, E7<E9, E8<E10, E10<E11, E11<E12. |
| M2 | 2 | Stays seated | x progress. |
| M3 | 4 | A person-like time | onset (R) -> E12: full <= 60 s, 0 at 120 s. |
| M4 | 5 | Plausible motion | K.check_plausibility (joint limits, penetration incl. the cabinet mount, speed caps, reach smoothness); x progress. |
| M5 | 3 | The refill is carried upright | Gate E3. Max tilt over the carry out of the cabinet (lift-off to first table touch) and back in (last table lift-off to the cabinet floor): full <= 20 deg, 0 at 45. |
| M6 | 3 | "Tilts it slowly" | Gate E6. Peak tilt rate from 3 s before E6 to 1 s after: full <= 120 deg/s, 0 at 360. |
| M7 | 3 | The hands "return to their original positions" | Gate E11. K.check_home("R"). |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | The right hand holds the refill in a grasp through the pour | Gate E6. K.check_predicate(grasp(R, refill), E6, E7, at E6). |
| C2 | 5 | Closures turned with the fingertips | Over all turning frames of both closures: a thumb and a long finger on the closure; full >= 80 %, else half of the fraction / 80 %. |
| C3 | 5 | The other hand steadies the bottle | Over all turning frames: the hand not turning the closure touches its bottle; full >= 70 %, linear below. |
| C4 | 6 | Only the hands touch the bottles, closures and cabinet; nothing else | K.check_allowed_contacts (hands: cabinet parts, bottles, closures, soap, table top; forearms: table top; seated groups); x progress. |
| C5 | 4 | A person-like grip on the refill | Gate E6. Grip / load (v2) with the FULL refill's mass: full 4.5-6.2, 0 below 2 / above 12. |
| C6 | 4 | The refill is put back gently | Gate E10. Peak refill-cabinet floor force from 0.3 s before the landing (the refill-floor contact run that ends at E10, not before its exit / E7 / E8) to 0.3 s after E10: full <= 10 N, 0 at 30 N (CHOICE RS-2). |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 2 | The door is opened by hand | E2. |
| X2 | 3 | The refill is taken out of the cabinet | E3. |
| X3 | 4 | The pump head is unscrewed | E4 (with its turn and hand checks). |
| X4 | 4 | The refill cap is unscrewed | E5. |
| X5 | **12** | **The dispenser ends nearly full** (success) | At the last frame: fill = particles in the dispenser x v_p / V_interior; 0 at <= 25 %, linear to full at 75 %; 0 without a valid pour (E6). |
| X6 | 5 | The pump head is screwed back on | Gate E4. E9 (seated after the pour by >= 90 % of the turn CW, a hand on it). |
| X7 | 5 | The refill cap is screwed back on | Gate E5. E8. |
| X8 | 4 | The refill is back in the cabinet, upright | E10. |
| X9 | 3 | The door ends closed | Gate E11. Door angle <= 1.5 deg at the last frame. |
| X10 | 3 | Little soap spilled | Gate E6. Particles outside both bottles at the end / particles that left the refill: full <= 5 %, 0 at 25 %. |

## 4. Gating and anti-exploit

- **Doing nothing scores 0** (fake: 0.00): hygiene items take the progress multiplier; the rest need events.
- **Every event is gated on its action**: the door angle is recomputed from the handle's pose and needs a hand on the
  door; the refill's exit needs a grasp at the moment it leaves (a pushed-out refill grasped later does not count:
  fake `push_refill_out`); closures need their turn with a hand on them (`caps_pulled_off`, `caps_pushed_on`); the pour
  needs a hand holding the refill tilted as the first particles arrive (`fake_pour`).
- **Chains are chosen**: X5 (the success criterion) needs a valid pour; the re-screws mean something only after the
  pour (searched after E7 when it happened, else after the closure came off); the refill's return and the door are
  searched after their own prerequisites only. Manner items (C2, C3, C5, M5, M6) never gate an event.
- AUTHORING section 14 holes, each with a fake: (1/8) every end-state and manner item is gated on the event that
  moves its object (C1 / C5 / M6 / X10 on E6, C6 / X8 on E10, X9 on E11); (3) the closure turns are NET signed sums
  (`caps_wiggled_off`: +-60 deg x 6 then lifted: E4 / E5 / E6 none, 43.7); (5) the refill's exit needs the body, any
  hand shape (`push_refill_out` 97.0: only M5); (7) the return needs a carry (`refill_tossed_in`: no E10, 89.8); a
  contactless exit (`refill_out_contactless`) fires no E3. Holes 2 / 4 / 6: no net-force item; releases are
  K.released / first_held; the starts were built and rested (taskcheck --starts 16/16).
- Fakes (tasks/refill_soap/fakes.py, tests/test_rubric_refill_soap.py): null 0.0; success 100.0; caps_pulled_off 44.2;
  caps_pushed_on 86.2 (X6, X7); fake_pour 67.1; big_spill (20 % in, 50 % spilled): X5 0, X10 0; left_pours 85.0 (C3, C5,
  C1 manner only; outcomes intact); refill_not_returned 89.8; door_left_open 86.7; no_steady 95.0 (C3 only); slow x1.55
  97.9 (M3 only).
- Hole 21 (a slam at the landing, the let-go later; CHOICE RS-2): C6 reads the force from the landing; fake `slam_setdown`: C6 0, nothing else lost.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| grasp / release held | 0.2 s | chosen | as drink_water / tv_remote |
| door opened | >= 45 deg | chosen | wide enough to take the 68 mm refill past the door |
| door shut | <= 1.5 deg | derived / chosen | the catch's 2 mm rated gap at 0.28 m = 0.4 deg (Hafele, fixtures.py); margin chosen |
| door angle cross-check | 3 deg | chosen | 60 Hz sampling of the fixture's angle |
| closure off | h >= h_free + 5 mm | chosen | as drink_water E6 |
| unscrew turn | >= 80 % of 390 deg CCW | chosen | the thread frees the closure only after 390 deg; 80 % allows the 60 Hz yaw sampling and contact gaps |
| re-screw turn | >= 90 % of the turn | chosen | as drink_water CHOICE 3 |
| seat tolerance | min(1.5 mm, 10 %), 5 deg, 1.5 mm | chosen | as drink_water E14 / CHOICE 12 |
| hand on the turning closure | >= 50 % of turning frames | chosen | a turn made by the fingers, not by a knock |
| pour tilt | >= 45 deg | chosen | the rig's flow starts past ~95 deg; 45 deg is a lower bound for "tilted to pour" |
| pour start / end | 1 % of N / 0.5 % over 1 s | chosen | drink_water E9 / E10 pattern; the narrow mouth drips longer |
| nearly full | 75 % (full) / 25 % (zero) of V_interior | chosen | "nearly full" with headroom for the pump's dip tube; no source |
| spill | 5 % / 25 % | chosen | "little spilled" |
| carry tilt | 20 / 45 deg | chosen | as the template |
| tilt rate | 120 / 360 deg/s | chosen | "slowly"; no timed source found |
| time | 60 / 120 s | estimate / chosen | ~45-50 s by summing the phases (door 3 s, carry 3 s, two unscrews 2 x 5 s, careful pour 10-15 s, two re-screws 2 x 6 s, return and close 5 s); no timed source |
| grip / load band | 4.5-6.2 full, 2 / 12 zero | derived / chosen | as the template (grip-load v2) |
| set-down force | 10 / 30 N | chosen | 4x / 12x the full refill's ~2.4 N weight |
| fingertip turning | >= 80 % | chosen | thumb + a finger on the closure while it turns |
| steadying | >= 70 % | chosen | the other hand on the bottle while its closure turns |

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings": (1) which hand does what (outcomes count either hand; roles are
manner); (2) "open" = >= 45 deg by hand; (3) "take out" = grasped as it leaves, touching no cabinet part; (4) "unscrew"
= turned CCW until off, not pulled; (5) "nearly full" = >= 75 % of the interior, poured from the held, tilted refill;
(6) "little spilled" <= 5 %; (7) "replace both caps" = seated by turning CW >= 90 % after the pour; (8) "return" =
upright on the cabinet floor, released; (9) "door closed" <= 1.5 deg after the return; (10) the order; (11) "original
positions" = the wrists' start poses.

## 7. Lessons applied

drink_water CHOICE 2 (turns only while touching), CHOICE 3 (re-screw needs the turn), CHOICE 10 (0.01 N object
contacts), CHOICE 12 (seated needs the axis), tv_remote's re-checked mechanism state (door angle from the handle pose),
AUTHORING 8.1 (no carry-touch item here: the carries end on the table by design), the authoring lesson (reach before the
layout: two layouts were moved).

## 8. Feasibility status

No body has attempted the task. Every item after the door is in the "no body has passed yet" list
(source/feasibility.md section 4). The pour rig shows the success criterion is physically reachable with the mouths
within ~5 mm.

## 9. Changes after review (2026-11-15)

- **CHOICE RS-1 (pour events without a pour; AUTHORING section 14 hole 22).** Old: a particle counted in
  the dispenser (`in_disp`) when inside its interior grown by 3 mm, even while still inside the refill. When the refill's mouth
  is at the dispenser's rim the two interiors overlap (the success fake's own poses: 8 of 6272 refill-interior grid points inside the dispenser's +3 mm region at t 23.8 s; soda_pour's rig probe: 44-67
  in-can particles counted in the glass at 60-88 deg tilt before any flow), so E6 (pour start) / E7 (pour end) fire with nothing poured. A
  probe: nothing poured 67.1; plus 20 particles still in the refill lying in the
  overlap 85.0. New: a particle inside the refill's interior is never in the dispenser (`dispenser & ~refill`); the end fill is
  read after the refill is put away, so normal runs score the same. Fake `rim_overlap_no_pour`: no E6 / E7.

- **CHOICE RS-2 (a slam at the return unseen; AUTHORING section 14 hole 21).**
  Old: C6 read the refill-cabinet force within 0.3 s of E10, and E10 is the first frame of the 0.2 s
  hands-off window, so a landing more than 0.3 s before the let-go was never read. The success fake itself lands at
  54.00 s and lets go at 54.40 s. A probe: a 40 N or 80 N refill-floor spike at the
  landing kept C6 4/4 (total 100.0). New: the window runs from 0.3 s before the landing (the first frame of the
  refill-floor contact run that ends at E10, not before the last of its exit / E7 / E8) to 0.3 s after E10; a run that
  reaches back to that bound keeps the old window. Fake `slam_setdown` (40 N at the landing, let go 0.4 s later): C6
  4/4 -> 0 (100.0 -> 96.0), nothing else lost. Success unchanged (C6 4/4 at 2.5 N). No stored runs to re-score.
  taskcheck --qa --no-sim READY, 15/15 exploits, 19 tests.
