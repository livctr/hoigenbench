# Rubric: put wireless earbuds back in their case (ADL-079, task earbuds_in_case), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-079 ("Flip open the case lid, set each earbud into
its matching slot, and close the lid." Success: "Both earbuds seated in the correct slots; lid closed."); triage:
seated variant yes, tier T2 ("hinged case lid with a snap and shaped pockets; 5 g earbuds need the cap-style stiff
contacts"; "as written (no magnets)"). Text: ../text.md. Code: ../rubric.py (taskkit; the same structure as
wallet_card_cash). Fakes: ../fakes.py. Tests: tests/test_rubric_earbuds_in_case.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `case` (the base: origin under its middle, +x right, +y the
hinge side), `case_lid` (origin on the hinge axis), `bud_L`, `bud_R` (catalog earbud_a7: +x along the stem); contacts
(entities `case`, `case_lid`, `bud_L`, `bud_R`, `table`, `chair`, `floor`, body links); `extra/case_q` (reported only).

**Scene constants**: the case's `wells` {L, R: lo, hi in the case frame}, `rim_z_local`; the bud's stem tip
(0.0119, 0, 0.0035) and head end (-0.019, 0, 0.009) in its frame (from the catalog geometry).

**Derived signals**:
- *lid angle* = the rotation between the lid's and the case's logged frames (0 shut);
- *seated(bud)* (reading 3): its stem tip inside its own well's outline within 6 mm of the floor, its head end over the
  well's outline +- 3 mm, its stem axis within 25 deg of down;
- *moved by the body*: a body link on the lid within the 1 s before; *not tossed*: a body link on the bud within 0.5 s;
- *pinch* = K.grasped_by(min_fingers=1): the thumb opposing >= 1 long finger (a two-finger pinch holds a 5 g earbud).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Lid opened | lid angle >= 60 deg, moved by the body |
| E2 | Left earbud lifted | pinched by either hand, >= 1 cm over its start, off table and floor |
| E3 | Left earbud seated | after E1 and E2: seated in the LEFT well, not tossed |
| E4 | Right earbud lifted | as E2 |
| E5 | Right earbud seated | after E1 and E4: seated in the RIGHT well, not tossed |
| E6 | Lid closed | after E3 and E5: lid angle <= 5 deg, moved by the body, both seated |
| E7 | Hands off | after E6: no body link on the case or the earbuds for >= 0.5 s |
| E8 | Hands home | after E7: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| M1 | 5 | the phases in a sensible order | fraction of E1<E3, E1<E5, E2<E3, E4<E5, E3<E6, E5<E6, E6<E7, E7<E8 |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 4 | person-like time | the earlier wrist onset before E1 -> E8: full <= 25 s, 0 at 50 s |
| M4 | 5 | plausible motion | K.check_plausibility (smoothness on the opening reach); x progress |
| M5 | 2 | the left earbud brought in one smooth movement | LDLJ of its holder's wrist over [E2, E3] |
| M6 | 2 | the same for the right earbud | [E4, E5] |
| M7 | 3 | "both hands return to rest on your lap" | mean of K.check_home R and L; gate E7 |
| M8 | 2 | the hand reaches the lid directly | path ratio onset -> first hand contact with the lid |

## 2. Contact (30)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| C1 | 6 | "a pinch on its head" kept until it is in (left) | holder's pinch over [E2, E3] (miss 5 % full, 50 % zero) |
| C2 | 6 | the same for the right earbud | [E4, E5] |
| C3 | 7 | only the hands touch the case and earbuds | K.check_allowed_contacts (hands: case, lid, buds, table top; forearms: table top); x progress |
| C4 | 6 | set in, not jammed | per earbud (half each): ramp(peak bud-case force held >= 50 ms from the lift to the hand's let-go after it is seated (section 9); 5 -> 15 N); 0 if never in (wallet_card_cash's rule) |
| C5 | 5 | "flip the lid up with the thumb or a finger ... push it down" | half each: a hand link on the lid within 1 s before E1 / E6 |

## 3. Manipulation (45)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| X1 | 5 | the lid flipped open | E1 |
| X2 | 12 | the left earbud in its matching well (success part 1) | E3 |
| X3 | 12 | the right earbud in its matching well (success part 1) | E5 |
| X4 | 8 | the lid closed over both (success part 2) | E6 |
| X5 | 8 | end state | last frame: lid shut, both seated, hands off (quarters); gate E7 |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (progress multipliers on M2 / M4 / C3; M7 / X5 gated on E7; C4 / C5 need their events).
- Every event is gated on its action: the lid needs a body on it in the second before; an earbud must be pinched to
  lift and touched in the last 0.5 s before it is seated; closing needs both still seated.
- The matching well is part of "seated" (the ADL's "matching slot"); the earbuds are identical in shape here, so the
  well's identity is a rule (text adaptation 3).
- Recurring holes (AUTHORING section 14): 1 -> X5 gated on the release after closing (`hand_stays_on_lid`); 2 -> C4 is a
  jam cap where a magnitude sum fits (`earbud_jammed`); 3 none counted; 4 no release-height item; 5 -> opening /
  closing by any body link, the hand is C5 (`lid_shut_by_forearm`), either hand (`swapped_hands`); 6 -> ranges keep
  >= 4 cm, --starts; 7 -> pinch + recent touch (`left_tossed_in`, `left_pushed_not_grasped`); 8 -> X4 needs both,
  X5 gated (`right_missing`); 9 -> X5 on E7 (`hand_stays_on_lid`); 10 no "stays put" item.
- Other fakes: `left_laid_across` (not stem-down), `left_not_down` (12 mm above the floor), `wells_swapped`,
  `never_closed`, `lid_shuts_by_itself`, `right_first`, `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| LIFT_M | 1 cm | chosen | off the table |
| OPEN_DEG / CLOSED_DEG | 60 / 5 deg | chosen | flipped open (opens to 110) / shut (rig rests at -0.1) |
| MOVED_S / TOUCH_S | 1.0 / 0.5 s | chosen | moved by the body / not tossed |
| FLOOR_TOL_M | 6 mm | chosen | resting on the well's floor |
| HEAD_TOL_M | 3 mm | chosen | the head over the well |
| DOWN_DEG | 25 deg | chosen | stem-down (rig: buds stand at 9-10 deg in the 2.5 mm clearance) |
| MIN_FINGERS | 1 | chosen | a thumb-index pinch holds a 5 g earbud (Feix 9 / 14) |
| OFF_S | 0.5 s | chosen | hands off |
| TIME_FULL / ZERO | 25 / 50 s | chosen | no timed data found; ~8-12 s estimated |
| INSERT_FULL / ZERO | 5 / 15 N | chosen | a bud jammed into its well |
| PEAK_HOLD_S | 50 ms | chosen | a force held >= 3 frames (as wallet_card_cash: lip spikes do not count) |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Which hand: either, every step. 2. "Flip open": >= 60 deg, by the body. 3. "Matching slot": stem-down in its own
well, resting near the floor, touched in the last 0.5 s. 4. Either order. 5. "Close": within 5 deg after both are in,
by the body, both still in. 6. Holding the case: allowed, not scored. 7. End state: shut, both in, hands off.

## 7. Lessons applied, and the fakes

State recomputed from poses (lid angle, the bud's tip / head points in the case frame); `extra/case_q` never trusted;
OBJ_TOUCH_N 0.01 N for bud-case contacts. fakes.py: success 100, do-nothing 0, 15 exploits.

## 8. Feasibility status

Reach: source/feasibility.md. Rig (source/feasibility.md): the closed case and the
lying buds rest (<= 0.02 mm in 2 s); 0.16 N up at the tab starts the lid, and an unheld case lifts off once the lid
passes ~78 deg (hold the case: text step 1); buds lowered stem-down stand in their wells at 9-10 deg; a -0.01 N m
torque shuts the lid over both, which stay seated. No body has attempted the task; every item past the reach is
unproven (the stem-down reorientation of a 5 g bud in a pinch, the 2.5 mm well clearance).

## 9. Changes after review

- **The force window ends at the let-go (2026-11-15, review of a registered task; AUTHORING 14 hole 21, the window's
  END).** Old rule: C4 read the bud-case force from the lift to the seated event (E3 / E5) (the first seated frame), so a press made after the seated event (E3 / E5), with the hand
  still on the earbud, was never read (the success fake keeps the hand on it 0.53 s after the seated event (E3 / E5)). New rule: the window runs
  to the frame the hand lets go of the earbud (no hand on it for 0.2 s, chosen = the kit's HOLD_S), capped at E6 (the lid closed).
  Evidence (fake `earbud_pressed_after_seated`): 100.00 -> 97.00 (C4 6 -> 3); success and the other fakes
  unchanged. No stored runs.
