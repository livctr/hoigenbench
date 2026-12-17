# Rubric: lower the seat and lid and flush (ADL-045, task toilet_flush), DRAFT

2026-11-15. Source row: tasks/adl_library.csv ADL-045 ("Lower the seat, lower the lid, then press
the flush lever down." Success: "Seat and lid down; flush lever pressed and released."); posture standing (triage).
Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_toilet_flush.py. Standing body
with balance v2.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `toilet_seat`, `toilet_lid` (origin on their hinge axes),
`toilet_lever` (origin on its hinge, frame x along the handle); contacts (entities `toilet` (bowl + tank), the three
parts, `floor`, body); stance extras (balance v2); `extra/toilet_*_q` (reported only).

**Derived signals**: seat / lid angle = the angle between the part's z axis and world z (0 = down); lever angle = the
handle axis' drop below horizontal; *brought down* = a body link touched the part after it last left its raised stop
(>= 5 deg below it).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Seat down | seat <= 3 deg for 0.2 s, brought down by the body (a body link on the seat, or on the lid while the lid presses on the seat: CHOICE 1) |
| E2 | Lid down | from E1 on: the same for the lid |
| E3 | Lever pressed | after E2: lever >= 30 deg with a body link on it |
| E4 | Lever released | after E3: lever <= 5 deg, no body on it, for 0.3 s |
| E5 | Hands off | after E4: no body link on seat, lid or lever for 0.5 s |
| E6 | Hands home | after E5: both wrists home, still |

## 1. Motion (25)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 4 | stated order | fraction of E1<=E2<E3<E4<E5<E6 (CHOICE 1: together counts) |
| M2 | 8 | stays standing, balanced | K.check_stance (balance v2 signals); x progress |
| M3 | 3 | person-like time | earlier wrist onset -> E6: full <= 20 s, 0 at 40 s |
| M4 | 6 | plausible motion | K.check_plausibility (reach = onset -> first hand contact with a part); x progress |
| M5 | 2 | arms hang again | mean K.check_home R / L; gate E5 |
| M6 | 2 | direct first reach | path ratio (1.6 full, 2.5 zero) |

## 2. Contact (30)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| C1 / C2 | 5 / 5 | seat / lid lowered, not slammed | peak angular speed in the 0.4 s up to E1 / E2: full <= 120 deg/s (CHOICE 3), 0 at 300 |
| C3 | 5 | lever pressed with person-like force | peak NET body force on the lever (CHOICE 2): full <= 15 N, 0 at 30 N; needs E3 |
| C4 | 6 | only the hands touch the toilet; feet on the floor | K.check_allowed_contacts (standing; hands: toilet, seat, lid, lever); x progress |
| C5 | 4 | seat and lid moved by a hand | half each: a hand link touched it (for the seat: or the lid pressing on it, CHOICE 1) before it was down |
| C6 | 5 | lever pressed once | press cycles (30 deg up-crossings after <= 5 deg): 1 full, 2 half, 3+ zero; needs E3 |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| X1 | 10 | "lower the seat" | E1 |
| X2 | 10 | "lower the lid" | E2 |
| X3 | 10 | "then press the flush lever down" | E3 |
| X4 | 5 | lever released | E4 |
| X5 | 10 | end state | last frame: seat down, lid down, lever at rest, hands off (quarters); gate E5 |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M4 / C4 x progress; M5 / X5 gated on E5; C1-C3, C5, C6 need their events.
- The raised seat and lid rest past vertical on their stops, so they come down only if pushed: E1 / E2 need a body
  link after the part left its stop (`seat_falls_by_itself`: tampered log, nothing). E3 needs E2 (`flushed_first`).
- Recurring holes: 1 -> X5 gated on E5 after E4 (`lever_held_down`); 2 -> C3 takes the NET force (`hard_press` 40 N:
  C3 0); 3 -> C6 counts press cycles with a 5 deg re-arm (hysteresis), not increments (`pumped`); 4 -> no release
  height; 5 -> events need any body link, the hand is C5 (`seat_by_forearm`), either hand (`swapped_hand`); 6 -> one
  object moves in the starts (no overlaps), --starts; 7 -> the parts are hinged (cannot be tossed); 8 -> X3 needs E2,
  X4 needs E3 (`seat_left_up`, `lid_left_up`, `never_flushed`); 9 -> X5 gated on E5; 10 -> no "stays put" item.
- Other fakes: `seat_slammed` (C1 only), `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| DOWN_DEG / LEFT_UP_DEG | 3 / 5 deg | chosen | resting down / left the raised stop |
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| PRESS_DEG / REST_DEG | 30 / 5 deg | chosen | 2/3 of the 45 deg stroke / back at rest |
| RELEASE_S / OFF_S | 0.3 / 0.5 s | chosen | released / hands off |
| TIME_FULL / ZERO | 20 / 40 s | chosen | no timed data; ~8 s estimated |
| LAND_FULL / ZERO | 120 / 300 deg/s | chosen / derived | soft close lands at ~20-40 deg/s (rig), hand-guided ~90-150 deg/s (estimate, CHOICE 3); free fall from upright ~500 deg/s (sqrt(3 g / L)) |
| PRESS_F_FULL / ZERO | 15 / 30 N | chosen | rig 6.8 N full stroke; ADA 309.4 22.2 N ceiling |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Either hand. 2. Down within 3 deg, brought down by the body; letting a soft-close part go counts. 3. Seat before or
with the lid; the lever after the lid. 4. Pressed >= 30 deg, released <= 5 deg. 5. End state with hands off.

## 7. Lessons applied, and the fakes

- Angles from the logged poses (extras only reported). fakes.py: success 100, do-nothing 0, 13 exploits.

## 8. Feasibility status

Standing IK reach (the standing checker): the left hand reaches every contact (A, one B); rig in source/feasibility.md. No body
has attempted the task.

## 9. Changes (2026-11-15)

- **CHOICE 1** (rule (b), hole 5): old: E1 needed a body link on the SEAT, so bringing seat and lid down together by
  the lid (reading 3 allows it; the raised lid rests behind the seat) scored 2.0. New: the seat counts as brought down
  by a body link on the seat OR on the lid while the lid touches the seat (`moved_by`); C5 likewise; M1 allows E1 == E2.
  Evidence: the probe 'seat + lid together via the lid' 2.0 -> 100.0; new fake `together` (all events, >= 95).
- **CHOICE 2** (minor hole): old: C3 summed the hands' net force only while E3 accepts any body link (a 40 N forearm press
  kept C3 full). New: C3 takes the net force of every body link. Evidence: the probe 'together + forearm press 40 N'
  C3 5 -> 0 (total 92.0); new fake `forearm_press`.
- **CHOICE 3** (rule (c)): old: C1 / C2 full <= 60 deg/s, the soft-close's own landing speed, so a seat guided down by
  hand (~90-150 deg/s, estimate) lost 1-2 of 5. New: full <= 120 deg/s, zero 300 unchanged (`seat_slammed` at 400
  deg/s still 0).
- Stored runs: none (no body has attempted the task).

### CHOICE TF-Q1 (2026-11-16; rebound, AUTHORING 14 window rule)

C1 / C2 judged the closing speed only in the HOLD_S + 0.2 s before the FINAL entry into the closed band. A seat / lid slammed shut that
rebounds out of the band and is then closed gently was judged by the gentle close alone. The window now opens HOLD_S + 0.2 s
before the FIRST entry into the band since the seat / lid was last >= 15 deg from closed (chosen: 5 x the band; `slam_lo` in
rubric.py). If the seat / lid was never that far open before the event, the window is the old one. Probe
(the success fake with the rubric's state rewritten to a slam at 1.5 x the zero-credit speed, a
rebound to 2 x the band within 0.1 s, and the original gentle entry 0.8 s later): C1 / C2 C1 5.00 -> 1.39 and C2 5.00 -> 1.39 (each total 100.00 -> 96.39); the success fake is
unchanged. No fakes.py entry (the probe rewrites the state function, not the log). `--qa --no-sim` READY.
