# Rubric: replace batteries in a TV remote (ADL-023, task remote_batteries), DRAFT

2026-11-15. Source row: tasks/adl_library.csv ADL-023 ("Slide off the battery cover, remove the old
batteries, insert the new ones matching the +/- markings, and slide the cover back on." Success: "New batteries
installed in the correct orientation; cover closed; old batteries set aside."); triage: seated yes, tier T2 ("sliding
cover with a snap and a battery bay with spring contacts; rigid batteries"). Text: ../text.md. Code: ../rubric.py.
Fakes: ../fakes.py. Tests: tests/test_rubric_remote_batteries.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `remote` (the case: origin on the table under its middle, +x
toward the IR end, z out of its back), `remote_cover`, `remote_old_a`, `remote_old_b`, `new_a`, `new_b` (cells: origin
under the middle lying on the side, +x = the + terminal); contacts (those entities, `table`, `chair`, `floor`, body).

**Scene constants** (remote): `wells` (A, B: box lo / hi in the case frame, `plus` = +1 / -1 along x, centre), `bay`
(box), `cover_closed` (pose in the case frame), `cell` radius; `aabb` (the footprint).

**Derived signals**: a cell's centre and +x axis in the case frame; *in well k* = centre in the well box +- 3 mm, axis
within 15 deg of x, sign(axis . x) = the well's `plus`; *out of the bay* = centre > 1 cm outside the bay box; the
cover's offset and angle from its closed pose (case frame); *moved by the body* = a body link on the part (or, for the
old cells, a hand on the remote) within 1 s; *not tossed* = a body link on the cell within 0.5 s.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Cover off | cover >= 6 cm from closed, a body link on it within 1 s |
| E2 | Old cell A out | after E1: out of the bay, moved by the body |
| E3 | Old cell B out | after E1: the same |
| E4 | New cell in well A | after E2: new_a or new_b in well A with + matching, not tossed |
| E5 | New cell in well B | after E3: the same for well B |
| E6 | Cover closed | after E4, E5: within 3 mm / 5 deg of closed, a body link on it within 1 s, both new cells in |
| E7 | Hands off | after E6: no body link on the remote, cover or cells for >= 0.5 s |
| E8 | Hands home | after E7: both wrists home, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | sensible order | fraction of E1<E2, E1<E3, E2<E4, E3<E5, E4<E6, E5<E6, E6<E7, E7<E8 |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 4 | person-like time | earlier wrist onset before E1 -> E8: full <= 45 s, 0 at 90 s |
| M4 | 5 | plausible motion | K.check_plausibility (reach = onset -> first hand contact with the remote / cover); x progress |
| M5 | 3 | each new cell carried smoothly | LDLJ of the carrying wrist from the cell's lift to its well: full >= -6, 0 at -12; half per cell |
| M6 | 3 | hands home | mean K.check_home R / L; gate E7 |
| M7 | 3 | direct reach to the remote | path ratio onset -> first contact (1.6 full, 2.5 zero) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | each new cell kept in the fingers to its well | grasp (thumb + >= 1 finger) missing <= 5 % full, 50 % zero, lift -> in; half per cell |
| C2 | 6 | only the hands touch the remote, cover, cells | K.check_allowed_contacts (hands: the six objects, table top; seated); x progress |
| C3 | 5 | the remote not pushed / knocked around | its horizontal travel on frames when no hand grasps it: full <= 2 cm, 0 at 8 cm; needs E1 |
| C4 | 4 | cells laid in, not forced | peak cell-case force held >= 50 ms, lift -> the hand lets go of the cell (no hand for 0.2 s; CHOICE RB-1): full <= 5 N, 0 at 15 N; half per cell |
| C5 | 5 | nothing falls to the floor | any of the six objects on the floor = 0; needs E1 |
| C6 | 4 | cover slid on, not forced | peak cover-case force held >= 50 ms from E5 to the hand's let-go of the cover after E6 (CHOICE RB-1): full <= 5 N, 0 at 15 N |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| X1 | 6 | cover slid off | E1 |
| X2 / X3 | 4 / 4 | old cells removed | E2 / E3 |
| X4 / X5 | 8 / 8 | new cell in well A / B, + / - matching (success part 1) | E4 / E5 |
| X6 | 8 | cover slid back on (success part 2) | E6 |
| X7 | 7 | end state (success part 3 + hands off) | last frame: both wells correct, cover closed, old cells on the table >= 3 cm off the footprint, hands off (quarters); gate E7 |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M4 / C2 x progress; M6 / X7 gated on E7; C3 / C5 need E1; C1 / C4 / M5 need a carried
  cell; C6 needs E6.
- Chain: E2 / E3 need E1 (cells changed through a closed cover = a tampered log); E4 / E5 need their well emptied; E6
  needs both new cells in. An old cell put back does not fill a well (E4 / E5 name the new cells).
- Recurring holes (AUTHORING section 14): 1 -> X7 gated on E7 after E6 (`hand_stays_on_cover`); C3 / C5 need E1;
  2 -> C4 / C6 are jam caps (magnitude sums are the right measure; `cover_forced`); 3 -> no increments counted;
  4 -> no release-height item; 5 -> outcomes need any body link, either hand (`swapped_hands`), holding the remote is
  not required (`no_hold`), tipping the cells out counts (`shaken_out`); 6 -> starts drawn with >= 1.2 cm gaps, --starts;
  7 -> E4 / E5 need a touch in the last 0.5 s (`new_cell_tossed_in`), E6 a body link (`cover_slides_by_itself`);
  8 -> every X item needs its own event (`cover_never_off`); 9 -> X7 gated on E7; 10 -> C3 counts only unheld travel.
- Other fakes: `wrong_polarity`, `old_cell_back_in`, `cover_left_off`, `old_cells_not_aside` (X7 quarter),
  `old_cell_on_floor` (C5 + X7 quarter), `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| LIFT_M | 1 cm | chosen | a 14.5 mm cell |
| OFF_M | 6 cm | derived | the 56 mm cover is clear of the 52 mm bay |
| OUT_M | 1 cm | chosen | outside the bay |
| WELL_TOL_M / AXIS_DEG | 3 mm / 15 deg | chosen | in the well, aligned |
| CLOSED_M / CLOSED_DEG | 3 mm / 5 deg | chosen | the grooves' play is 0.25-0.5 mm |
| MOVED_S / TOUCH_S / OFF_S | 1 / 0.5 / 0.5 s | chosen | as wallet_card_cash |
| ASIDE_M | 3 cm | chosen | set aside |
| TIME_FULL / ZERO | 45 / 90 s | chosen | no timed data; ~20-25 s estimated |
| MIN_FINGERS | 1 | chosen | a cell is pinched thumb vs one finger (as utensils_in_drawer) |
| PEAK_HOLD_S | 50 ms | chosen | as wallet_card_cash CHOICE 1 |
| INSERT / COVER_F FULL, ZERO | 5 / 15 N | chosen | no spring or latch modelled: laying in / sliding needs < 1 N |
| PUSH_FULL / ZERO | 2 / 8 cm | chosen | knocked around |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Either hand; holding the remote allowed. 2. Cover off >= 6 cm. 3. Old cells out of the bay by the body (tipping
counts). 4. New cells, + matching, not tossed. 5. Cover closed within 3 mm / 5 deg over both. 6. Old cells on the table
>= 3 cm away. 7. End state with hands off.

## 7. Lessons applied, and the fakes

- State from logged poses only; no hook, nothing logged by the mechanism.
- fakes.py: success 100, do-nothing 0, 15 exploits.

## 8. Feasibility status

Reach all A / B; rig results in source/feasibility.md. No body has attempted the task; every item past the first reach
is unproven.

## 9. Changes after review

- **CHOICE RB-1 (2026-11-15, AUTHORING 14 hole 21, the window's END).**
  Old rule: C4 read the cell-case force from the lift to E4 (the first frame the cell's centre is within its well's box
  +- 3 mm), C6 the cover-case force over [E5, E6] (E6 = within 3 mm / 5 deg of closed). A press made after the part is
  inside that tolerance but before the hand lets go (a cell pushed home, the cover jammed through its last 3 mm) was
  never read. New rule: each window ends where the hand lets go of the part (the first frame from which no hand touches
  it for 0.2 s, chosen = the kit's HOLD_S; the last frame if it never lets go). Evidence (fakes):
  `cell_pressed_after_in` (25 N on cell A after E4, hand still on it) 100.00 -> 98.00 (C4 4 -> 2); 
  `cover_jammed_after_closed` (30 N after E6, thumb still on) 100.00 -> 96.00 (C6 4 -> 0); success, cover_forced,
  swapped_hands, no_hold, hand_stays_on_cover unchanged. No stored runs (no body has attempted the task).
