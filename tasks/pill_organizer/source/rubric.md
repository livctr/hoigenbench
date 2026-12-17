# pill_organizer (ADL-014) rubric: Fill a weekly pill organizer

Draft v1 (2026-11-15), status pending_physics (text.md adaptation 4). Seated variant (triage seated_variant
yes). The cap code is liquid_medicine's; the scene is its scaffold with the lid frames logged
(hoigenbench/sim/objects/a28_pill.py). Implementation: tasks/pill_organizer/rubric.py; fakes:
tasks/pill_organizer/fakes.py; tests: tests/test_rubric_pill_organizer.py.

## 0. Primitives

- **Logged:** the body links; objects `organizer` (the base; entities organizer + organizer_lid0..6), `organizer_lid0..6`
  (each lid's body frame: origin on the hinge line, closed = the organizer's orientation), `bottle`, `cap` (the inner
  cap and its push shell are one entity); particles `pills` (12 tablet stand-ins, radius 4.5 mm); extra/
  organizer_lid<k>_q (hinge angles, cross-check only), extra/cap_push (shell depression), extra/cap_thread_*.
- **Lid angle** = the angle between lid k's frame and the organizer's (pose-derived), accepted where it agrees with the
  logged hinge angle within 3 deg.
- **Tablet in compartment k** = its centre inside compartment k's box in the organizer frame (walls + 1 mm, floor to the
  lid's underside + 2 mm), counting only tablets that started in the bottle and are not inside it now (CHOICE PO-1).
- **Hand on tablet i** = a hand-tablets contact record within 8 mm of tablet i's centre (the nearest tablet).
- **Resting** = a tablet moving < 1 cm/s with no hand on it for 0.5 s.
- **Shaking** = a body link on the bottle (or cap) while the bottle is tilted >= 45 deg.
- The cap primitives (turn, push, seated) are liquid_medicine's, unchanged.

Events: E1 hand on the bottle; E2 cap pushed and turned off; E3 a tablet shaken out (after the cap is off, a tablet
leaves the bottle's interior with shaking in the 0.5 s before); E4 Wednesday's lid >= 60 deg open with a body link on it
in the 1 s before; E5 a tablet put in Wednesday's compartment (after E3 and E4: at rest there, carried in: a hand on it
or shaking with the mouth within 6 cm of the compartment in the 0.3 s before it entered); E6 the lid back <= 5 deg with
a body link on it in the 1 s before, after E5; E7 cap pushed and turned back on (after the cap came off and E3); E8 both
hands home after E6 and E7.

## 1. Motion (25)

| id | pts | item | gate |
|---|---|---|---|
| M1 | 5 | order: E2<E3, E3<E5, E4<E5, E5<E6, E3<E7, E6<E8, E7<E8 (E4 may precede E3; E6 / E7 either order) | - |
| M2 | 3 | stays seated | x progress |
| M3 | 5 | time from the first wrist onset to E8: full <= 60 s, 0 at 120 s | - |
| M4 | 6 | physically plausible human motion (kit) | x progress |
| M5 | 3 | both hands back home (mean of the two hands' home checks) | E6 and E7 |
| M6 | 3 | the bottle ends upright (<= 15 deg) on the table with no body link over the last 0.5 s | E7 |

## 2. Contact (30)

| id | pts | item | gate |
|---|---|---|---|
| C1 | 5 | the other hand steadies the bottle while the cap turns (>= 70 % of the turning frames) | - |
| C2 | 4 | peak NET axial push on the cap while turning: full <= 30 N, 0 at 60 N | E2 |
| C3 | 6 | only the hands touch the bottle, cap, organizer, lids and tablets; forearms only on the table top | x progress |
| C4 | 5 | grip / load on the bottle while shaking out (the hand that holds it in the 0.5 s before E3): band 2.0 / 4.5 / 12 / 25 (reading 7) | E3 |
| C5 | 5 | the organizer's net slide while no hand grasps it: full <= 1 cm, 0 at 5 cm (hole 10) | E4 |
| C6 | 5 | the placed tablet's peak speed over the 0.3 s before it entered: full <= 1.0 m/s (5 cm drop), 0 at 1.7 m/s (15 cm) | E5 |

## 3. Manipulation (45)

| id | pts | item | gate |
|---|---|---|---|
| X1 | 5 | the cap pushed and turned off (E2) | - |
| X2 | 3 | a tablet shaken out (E3) | - |
| X3 | 3 | Wednesday's lid opened (E4) | - |
| X4 | 15 | **exactly one tablet in Wednesday's compartment** at the end, no hand on it over the last 0.5 s: 1 = 1.0, 2 = 0.3, else 0 | E5 |
| X5 | 5 | Wednesday's lid ends <= 5 deg with no body link on it over the last 0.5 s | E6 |
| X6 | 7 | the cap pushed and turned back on (E7) | E2 |
| X7 | 4 | the other six compartments end empty (half) and closed (half) | E4 |
| X8 | 3 | tablets left outside the bottle and every compartment at the end: full 0, 0 at 3 | E3 |

## 4. Gating and anti-exploit (AUTHORING 14 holes; each with its fake in fakes.EXPLOITS)

- Hole 1 (gated on a touch only): X4 / C6 gate on E5 (a tablet carried in and at rest), X5 on E6, X7 / C5 on E4, X8 /
  C4 on E3: each names the action. Fakes `lid_shut`, `wrong_day`.
- Hole 2 (summed magnitudes): the push is the NET axial force (liquid_medicine). Fakes `push_logged_only`,
  `push_force_only`, `no_push`.
- Hole 3 (absolute increments): the cap's turn is the NET signed turn. Fake `cap_wiggled_off`; `cap_pulled_off`,
  `cap_pushed_on`.
- Hole 5 (outcome gated on manner): E4 / E6 accept any body link on the lid. Fake `lid_by_forearm` (C3 charges the
  forearm on the lid: hands only).
- Hole 7 (nobody carries it): E5 needs a hand on the tablet or the tilted bottle over the compartment in the 0.3 s before
  it entered. Fakes `tossed_pill` (thrown from 25 cm), `teleport_pill`, `upright_pour` (E3 needs the tilt).
- Hole 8 (free points): every end-state item is gated on the event that moves its object (X5 / E6, X7 / E4, M6 / E7).
- Hole 9 (end state with the hand still on it): X4 counts only tablets untouched over the last 0.5 s; X5 / M6 need no
  body link on the lid / bottle over the last 0.5 s. Fake `finger_on_pill`.
- Hole 10 (carrying counted as pushing): C5 counts the organizer's slide only on frames no hand grasps it. Fake
  `organizer_pushed`.
- Hole 13 / 14.1 (either hand): fake `left_hand_shakes` (97+).
- Hole 20 (full credit with no action): C6 is 0 when no tablet was put in; C1 / C2 are 0 when the cap never turned.
- Hole 22 (source counted as target): a tablet still inside the bottle is never counted in a compartment (CHOICE
  PO-1: in_comp excludes in_bottle; the shaking bottle's 26 mm neck fits the 26 x 39 mm compartment opening). Fake
  `pill_kept_in_dipped_neck`.
- Tampered mechanism logs: `lid_logged_only` (hinge angle logged, pose unmoved: E4 not detected).
- Not applicable: holes 4, 6 (the starts reject gaps < 5 mm; closest kept 34 mm), 11, 12, 15-19, 21 (no set-down force
  item).

## 5. Thresholds and their status

| threshold | value | status |
|---|---|---|
| lid open (E4) | 60 deg | chosen: leaves the 24 x 37 mm opening clear |
| lid shut (E6, X5, X7) | 5 deg | chosen: no snap modelled |
| lid pose vs hinge cross-check | 3 deg | chosen (as refill_soap's door) |
| body link on the lid before a crossing | 1 s | chosen (as refill_soap) |
| cap: 80 % CCW / 90 % CW of the thread turn, push 80 % of the gap and of 9.3 N on 50 % of the turning frames, hand 50 % | - | as liquid_medicine (sources there) |
| shake tilt | 45 deg in the 0.5 s before | chosen (as liquid_medicine's pour) |
| carry-in window | 0.3 s | chosen (as liquid_medicine E9; a 10 cm fall takes 0.14 s, derived) |
| mouth over the compartment | 6 cm | chosen |
| hand-tablet contact assignment | 8 mm | derived: radius 4.5 mm + 3.5 mm tolerance |
| tablet at rest | < 1 cm/s for 0.5 s | chosen |
| compartment margin | 1 mm | chosen |
| X4 one / two tablets | 1.0 / 0.3 | chosen |
| X8 spill | 0 full, 3 zero | chosen |
| C6 drop speed | 1.0 / 1.7 m/s | derived (v = sqrt(2 g h)) from chosen 5 / 15 cm drop heights |
| C5 slide | 1 / 5 cm | chosen |
| C4 grip band | 2.0 / 4.5 / 12 / 25 | 4.5 derived (grip-load v2, AUTHORING 7.4); the rest chosen (reading 7) |
| C2 push | 30 / 60 N | as liquid_medicine |
| C1 steady | 70 % | as liquid_medicine |
| M3 time | 60 / 120 s | estimate: a person ~30-45 s, no timed source / chosen 2x |
| M6 upright | 15 deg | chosen (as refill_soap) |

## 6. Assumptions from ambiguous text (text.md readings)

1. Push-and-turn both ways (as liquid_medicine).
2. "Shake out" = a hand tilts the bottle >= 45 deg until tablets leave; straight into the compartment or via the palm.
3. Today = Wednesday, compartment 3.
4. Exactly one = one tablet at rest in compartment 3 at the end, no hand on it; two = 0.3 (a double dose is a real
   error but less than none or a handful: chosen).
5. Carried in (hole 7): a hand on it or the tilted bottle over the compartment in the 0.3 s before it entered.
6. Closed = <= 5 deg, let go.
7. **C4's band for a 24 g bottle.** The harness's full band 4.5-6.2 (grip / load) was derived for objects of ordinary
   weight. The kit's grasp detector (K.grasped_by: thumb + 2 fingers, each > 0.5 N) needs at least 1.5 N in all, i.e.
   6.3 x this bottle's weight with its cap off, so a full band ending at 6.2 could never be met (rule (a), infeasible
   for the harness). People also grip very light objects with a grip floor well above the slip limit (safety margins rise
   as the load falls; Westling & Johansson 1984, U: no value taken). The upper full bound is set to 12 (2.9 N in all) and
   the zero to 25 (6 N), both chosen.
8. Order: E4 before or after E3; E6 / E7 either order (M1's pairs leave them free).

## 7. Lessons applied, and the fakes

- liquid_medicine's cap code and its exploits carried over unchanged (no_push, push_logged_only, push_force_only,
  cap_wiggled_off, cap_pulled_off, cap_pushed_on, hard_push, no_steady).
- Mechanism states from poses (the lid frames were added for this: a28_pill.py).
- The tablets are read from log["particles"]; the planned rigid tablets are logged the same way (as a20_kibble's rigid
  pieces), so the rubric does not change when the physics arrives.
- fakes.success_log() = 100.0; do-nothing 0; 26 exploits (tests/test_rubric_pill_organizer.py, 31 tests).

## 8. Feasibility status (source/feasibility.md)

- Reach: source/reach.yaml (taskcheck's seated reach).
- Rigs (dispense rig): the lid holds open at 100 deg, a
  0.01 N m closing torque shuts it to 0.01 deg with the tablets inside; shaking straight into the compartment gave exactly
  one tablet out and in in 1 of 5 kinematic tilts that stop at the first exit (feasibility.md s.2).
- No body has done the task. The pending physics (feasibility.md s.3) blocks the palm and pinch readings, not the
  straight-shake reading.

## 9. Changes after review

- **CHOICE PO-1 (2026-11-15, AUTHORING 14 hole 22).**
  - Old: a tablet counted in compartment k when its centre was in k's box, whether or not it was still inside the
    bottle; section 4 called hole 22 not applicable because the bottle starts 6.6 cm away.
  - New: in_comp excludes tablets inside the bottle's interior (+3 mm), so E5 ("at rest in the compartment"), C6, X4,
    X7 and X8 judge only tablets that left the bottle.
  - Evidence: the shaking bottle's neck (26 mm across) fits the 26 x 39 mm compartment opening. Fake
    `pill_kept_in_dipped_neck` (fakes.neck_dip_log: the shaken-out tablet kept in the neck dipped into the compartment
    from its entry to its rest + 0.7 s, then carried back in the bottle): 85.00 (E1-E8, C6 5, X4 0) -> 57.80 (no
    E5 / E6 / E8, C6 0). Success 100 unchanged. Stored body runs:
    none.
- C4's light-object band 2 / 4.5 / 12 / 25 (reading 7) is labelled chosen, with the
  grasp-detector reason.
