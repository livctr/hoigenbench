# Rubric: put a card and cash into a wallet (ADL-081, task wallet_card_cash), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-081 ("Open the wallet, slide the card into a card
slot, place the bills in the bill compartment, and fold the wallet closed." Success: "Card in a slot; bills in the
compartment; wallet closed."); triage: seated variant yes, tier T2 ("hinged wallet with friction-fit slots; folded bills
as a thin rigid slab"). Text: ../text.md. Code: ../rubric.py (taskkit). Fakes: ../fakes.py. Tests:
tests/test_rubric_wallet_card_cash.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `wallet` (the right leaf, root: origin under the spine's
middle, +x across the right leaf, +y toward the leaves' far edge), `wallet_left` (the left leaf: origin on the spine's
hinge axis), `card` (catalog card_id1: bottom-face centre, +x the long side), `bills` (catalog bills_folded_2); contacts
(entities `wallet`, `wallet_left`, `card`, `bills`, `table`, `chair`, `floor`, body links); `extra/wallet_q` (the fold
angle, reported only).

**Scene constants**: the wallet's `card_slot` {frame wallet, lo, hi} and `bill_pocket` {frame wallet_left, lo, hi}
(pocket interiors), the card's and notes' `aabb`.

**Derived signals**:
- *leaf angle* = the angle between the two leaves' face normals from their logged poses (0 open flat, 180 deg closed);
- *in the slot / pocket* (readings 3-4): the object's bottom-face centre inside the pocket outline across the
  insertion axis, >= 60 % of its height along the insertion axis (y) inside, its bottom face within the pocket's gap
  +- 2 mm, its long side and its face normal within 15 deg of the pocket's;
- *moved by the body*: a body link touched the left leaf within the 1 s before; *not tossed*: a body link touched the
  card / notes within the 0.5 s before;
- *grasp* = K.grasped_by of either hand; the card's / notes' holder = the hand grasping at E2 / E4.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Wallet opened | leaf angle <= 30 deg, moved by the body |
| E2 | Card lifted | a hand grasps the card, >= 1 cm over its start, off table and floor |
| E3 | Card in the slot | after E1 and E2: in the slot, not tossed |
| E4 | Notes lifted | as E2 for the notes |
| E5 | Notes in the pocket | after E1 and E4: in the pocket, not tossed |
| E6 | Wallet closed | after E3 and E5: leaf angle >= 165 deg, moved by the body, card and notes still in |
| E7 | Hands off | after E6: no body link on the wallet, card or notes for >= 0.5 s |
| E8 | Hands home | after E7: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| M1 | 5 | the phases in a sensible order | fraction of E1<E3, E1<E5, E2<E3, E4<E5, E3<E6, E5<E6, E6<E7, E7<E8 |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 4 | person-like time | the earlier wrist onset (R or L) before E1 -> E8: full <= 30 s, 0 at 60 s |
| M4 | 5 | plausible motion | K.check_plausibility (smoothness on the opening reach: onset -> first hand contact with the leaf); x progress |
| M5 | 2 | "bring it to the wallet" (card) smoothly | LDLJ of the card holder's wrist over [E2, E3] |
| M6 | 2 | the same for the notes | [E4, E5] |
| M7 | 3 | "both hands return to rest on your lap" | mean of K.check_home R and L; gate E7 |
| M8 | 2 | the hand reaches the wallet directly | the opening hand's path ratio, onset -> first leaf contact (1.6 full, 2.5 zero) |

## 2. Contact (30)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| C1 | 6 | "pick the card up by its near edge (thumb under or on top: task v2)" and bring it | holder's grasp kept over [E2, E3] (miss 5 % full, 50 % zero) |
| C2 | 6 | the same for the notes | [E4, E5] |
| C3 | 7 | only the hands touch the wallet, card and notes | K.check_allowed_contacts (hands: wallet, leaf, card, notes, table (any face, v7); forearms: table top; seated contacts); x progress |
| C4 | 6 | "slide it in" (not forced) | per object (half each): ramp(peak object-wallet force held >= 50 ms from the lift to the hand's let-go after it is in (CHOICE WC-Q1); 10 -> 25 N, CHOICE 1); 0 for an object never in |
| C5 | 5 | "lift the top leaf by its free edge ... lift the left half" | half each: a hand link on the left leaf within 1 s before E1 / E6 |

## 3. Manipulation (45)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| X1 | 5 | the wallet opened | E1 |
| X2 | 12 | card in a slot (success part 1) | E3 |
| X3 | 12 | bills in the compartment (success part 2) | E5 |
| X4 | 8 | wallet folded closed over both (success part 3) | E6 |
| X5 | 8 | end state | last frame: closed, card in the slot, notes in the pocket, hands off (quarters); gate E7 |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M4 / C3 take the progress multiplier; M7 and X5 are gated on E7; C4 / C5 score 0 without
  their events; M5 / M6 / M8 need their segments.
- Every event is gated on its action: opening and closing need a body on the leaf in the second before (a leaf that
  turns with nobody on it is a tampered log); the card / notes need a grasp to lift and a body touch in the 0.5 s before
  they are in (no tossing); closing needs both still inside.
- Chain: X2 / X3 stand alone (either order); X4 needs both in; X5 needs the release. Manner (the hand on the leaf, the
  grasp kept, the insertion force, smoothness) never gates.
- Recurring holes (AUTHORING section 14): 1 (touch-only gates): X5 gated on the release after the closing, C4 / C5 per
  event -> `hand_stays_on_wallet`; 2 (force sums): C4 is a jam / crush cap, where a magnitude sum is the right measure
  -> `card_forced`; 3 (abs increments): none counted; 4 (release = last touch): no release-height item; 5 (outcome
  gated on manner): opening / closing need any body link, the hand is C5 -> `closed_with_forearm`; either hand ->
  `swapped_hands`; 6 (starts): ranges keep >= 5 cm between objects; --starts; 7 (nobody carries it): E3 / E5 need a
  touch in the last 0.5 s and E2 / E4 a grasp -> `card_tossed_in`, `card_pushed_not_grasped`; 8 (free points): X5
  gated, X4 needs both objects -> `no_bills`; 9 (hand still on): X5 gated on E7 -> `hand_stays_on_wallet`; 10 (carry =
  push): no "stays put" item.
- Other fakes: `card_half_in`, `card_on_top_of_slot`, `card_crooked`, `never_closed`, `leaf_turns_by_itself`,
  `card_falls_out_on_close`, `bills_first`, `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| LIFT_M | 1 cm | chosen | the pockets are 2.5 mm up |
| OPEN_DEG / CLOSED_DEG | 30 / 165 deg | chosen | open flat / folded shut |
| MOVED_S / TOUCH_S | 1.0 / 0.5 s | chosen | moved by the body / not tossed |
| IN_FRAC | 60 % | chosen | a card home sticks out ~8 mm of 54 (85 % in) |
| GAP_TOL_M | 2 mm | chosen | lying in the pocket's gap |
| AXIS_DEG | 15 deg | chosen | aligned with the pocket |
| OFF_S | 0.5 s | chosen | hands off |
| TIME_FULL / ZERO | 30 / 60 s | chosen | no timed data found; ~10-15 s estimated |
| INSERT_FULL / ZERO | 10 / 25 N | chosen | a card forced into a slot |
| PEAK_HOLD_S | 50 ms | chosen | CHOICE 1: a lip spike of 1-2 frames is not a forced insertion |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Which hand: either, for every step. 2. "Open": within 30 deg of flat, moved by the body. 3. Card in a slot: reading
3 above. 4. Bills in the compartment: the same, 60 % of 66 mm. 5. Card and notes in either order. 6. "Fold closed":
within 15 deg of closed, both still in, moved by the body. 7. Steadying the wallet: allowed. 8. End state: closed with
both inside, hands off.

## 7. Lessons applied, and the fakes

- State recomputed from poses (the leaf angle from the two leaves' frames; the pockets from the logged object poses),
  `extra/wallet_q` never trusted. OBJ_TOUCH_N 0.01 N for object-object contacts.
- carry_touch_frac is not needed (no "stays in the hand without touching" item).
- fakes.py: success 100, do-nothing 0, 16 exploits.

## 8. Feasibility status

Reach: all six contacts class A (source/feasibility.md; the open leaf rests on a 15 deg stop so its free edge can be
pinched). Rig: the closed wallet rests; 0.42 N at the free
edge starts the leaf; the leaf holds at 20-150 deg at rest and rests open at 15 deg without tipping the right leaf; a card and the notes carried by a soft weld slide into their pockets and
stay; the leaf folds closed over both and they stay in. No body has attempted the task; every item past the reach is
unproven (the pinch of a 0.76 mm card at a 15 mm overhang, the 1.8 mm slot's alignment).

## 9. Changes after review (2026-11-14)

- **CHOICE 1**: C4 took the peak object-wallet force; rigid plate-in-slot contacts spike at the lip for a
  frame or two. It now takes the largest force held on >= 3 consecutive frames (50 ms, chosen), as staple_papers' 2-frame
  drive rule does. The same rule is applied in earbuds_in_case C4.
- Minor 2 (M3's onset): already the earlier onset of both wrists (changed with staple_papers' CHOICE 2, before this
  read); the table above now says so.
- No stored runs to re-score. taskcheck --no-sim READY.
- **CHOICE WC-Q1 (2026-11-15; AUTHORING 14 hole 21, the window's
  END).** Old rule: C4 read the object-wallet force from the lift to the in event (E3 / E5) (the first frame in the slot / pocket), so a press made after the in event (E3 / E5), with the hand
  still on the card or notes, was never read (the success fake keeps the hand on it 0.48 / 0.78 s after the in event (E3 / E5)). New rule: the window runs
  to the frame the hand lets go of the card or notes (no hand on it for 0.2 s, chosen = the kit's HOLD_S), capped at E6 (the wallet closed).
  Evidence (fake `card_pressed_after_in`): 100.00 -> 97.00 (C4 6 -> 3); success and the other fakes
  unchanged. No stored runs.
- **Task v2 (2026-11-21; AUTHORING 12 rule (a), body; text only).** Old
  text: step 2 "thumb on top, fingers underneath" (step 3 "the same way"). New: either side, text.md adaptation 6. The ADL
  names no grip side. Evidence (plan-time scans): the thumb-on-top hook on the
  card's 15 mm overhang best 9.7 mm with the wrist at its extension limit, 12.2 mm with the reference arm rhythm, nothing
  under 6 mm; the palm-up flat pinch 12.9-42 mm with supination at its limit; executed attempts put the fingertips
  on the table's edge at 5-20 N. Thumb under: IK 0 mm with the arm mid-range; card lifted by contact from the
  official start and h1 / h4 / h5 (E2). Rubric unchanged (E2 / E4 / C1 / C2 use K.grasped_by, side-free). The goal and
  the motor demand (a precision pinch of a thin plate at its free edge, carried and slid into a slot) are kept.
