# Rubric: file a bill in the desk drawer (ADL-082, task file_bill), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-082 ("Open the file drawer, find the labeled
folder, slip the bill into it, and close the drawer." Success: "Bill inside the correct folder; drawer closed.");
triage: seated variant yes, tier T2 ("file drawer plus hanging folders as rigid plates hinged on the rails; the bill as a
thin rigid sheet"). Text: ../text.md. Code: ../rubric.py (taskkit). Fakes: ../fakes.py. Tests:
tests/test_rubric_file_bill.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `file_drawer` (the bar pull: the drawer's handle frame), `file_drawer_drawer`
(the drawer box, the moving body: it only translates along the slide), `bill` (catalog bill_trifold_a9: bottom-face
centre, +x the long side); contacts (entities `file_drawer` (bar), `file_drawer_drawer` (drawer box + folders),
`file_drawer_mount` (carcass), `bill`, `table`, `chair`, `floor`, body links); `extra/file_drawer_q` (the slide
position, reported; only cross-checked).

**Scene constants**: the drawer's joint (axis_world, range), handle_pose0, mount pose, and `folders`: per folder its
label, tab colour and pocket box lo / hi in the mount frame at q = 0; the bill's `aabb`.

**Derived signals**:
- *slide q* = (bar position - its pose at q = 0) . axis_world (pose-derived; the logged q must agree within 7 mm);
- *in the Bills folder* (reading 4): the bill's centre, moved back by q along the slide and expressed in the mount
  frame, inside the "Bills" pocket box +- 2 mm, and >= 60 % of the bill's vertical extent (from its four corners)
  below the mouth;
- *moved by the body* (drawer): a body link on the drawer within +- 0.1 s of the crossing or on >= 50 % of the sweep
  that led to it (as utensils_in_drawer); *not tossed*: a body link on the bill within the 0.5 s before;
- *grasp* = K.grasped_by of either hand; the bill's holder = the hand grasping at E2; the release = the end of that
  grasp run (hole 4).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Drawer opened | q crosses 0.15 m upward, moved by the body |
| E2 | Bill lifted | a hand grasps the bill, >= 1 cm over its start, off table and floor |
| E3 | Bill in the Bills folder | after E1 and E2: in the Bills folder, not tossed |
| E4 | Drawer closed | after E3: q crosses below 1 cm and stays 0.2 s, moved by the body, the bill still in |
| E5 | Hands off | after E4: no body link on the bill or the drawer for >= 0.5 s |
| E6 | Hands home | after E5: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| M1 | 5 | the phases in a sensible order | fraction of E1<E3, E2<E3, E3<E4, E4<E5, E5<E6 |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 4 | person-like time | the earlier wrist onset (R or L) before E1 / E2 -> E6: full <= 25 s, 0 at 50 s |
| M4 | 5 | plausible motion | K.check_plausibility (smoothness on the opening reach: onset -> first hand contact with the drawer); x progress |
| M5 | 3 | "bring it over the open drawer" smoothly | LDLJ of the holder's wrist over [E2, E3] |
| M6 | 3 | "both hands return to rest on your lap" | mean of K.check_home R and L; gate E5 |
| M7 | 3 | the hand reaches the drawer directly | the opening hand's path ratio, onset -> first drawer contact (1.6 full, 2.5 zero) |

## 2. Contact (30)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| C1 | 7 | "pick the bill up by its near edge" and keep it in the fingers to the folder | holder's grasp kept over [E2, E3] (miss 5 % full, 50 % zero) |
| C2 | 6 | only the hands touch the bill and the drawer (forearms may push the drawer) | K.check_allowed_contacts (hands: bill, bar, drawer box, carcass, table top; forearms: table top, drawer box, bar; seated contacts); x progress |
| C3 | 5 | the drawer pulled / pushed with person-like force | peak \|NET arm normal force . slide axis\| per frame: full <= 25 N, 0 at 60 N; needs E1 or E4 |
| C4 | 4 | closed without slamming | peak slide speed in the 0.3 s up to E4: full <= 0.65 m/s, 0 at 1.2 m/s |
| C5 | 4 | "slip the bill in" (not forced) | peak bill-drawer force held >= 50 ms from E2 to the hand's let-go of the bill after E3 (section 9): full <= 10 N, 0 at 25 N; 0 without E3 |
| C6 | 4 | "lower the bill ... then let go" | the bill's lower edge above the mouth at the release (end of the grasp): full <= 3 cm, 0 at 10 cm; 0 without E3 |

## 3. Manipulation (45)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| X1 | 6 | "open the file drawer" | E1 |
| X2 | 16 | bill in the correct folder (success part 1) | E3 |
| X3 | 12 | drawer closed with the bill in (success part 2) | E4 |
| X4 | 11 | end state | last frame: drawer closed, bill in the Bills folder, hands off (thirds); gate E5 |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M4 / C2 take the progress multiplier; M6 and X4 are gated on E5; C3-C6 score 0 without
  their events; M5 / M7 need their segments.
- Every event is gated on its action: the drawer events need the body on the drawer at the crossing or during the sweep
  (a drawer that moves by itself earns nothing); the bill needs a grasp to lift and a body touch in the 0.5 s before it
  is in; E4 needs the bill still in its folder.
- Chain: X2 needs E1 and E2; X3 needs E3 (closing an empty drawer earns nothing); X4 needs the release. Manner (grasp
  kept, force, speed, lowering) never gates.
- Recurring holes (AUTHORING section 14): 1 (touch-only gates): X4 gated on the release after the closing; C3 needs a
  drawer event, C5 / C6 need E3 -> `hand_stays_on_drawer`; 2 (force sums): C3 takes the NET force along the slide ->
  `squeeze_on_bar` (30 N opposing pair: no loss), `hard_pull` (70 N net: C3 0); C5 is a jam cap (a magnitude sum is the
  right measure); 3 (abs increments): none counted; 4 (release = last touch): C6 takes the end of the grasp, not the
  last touch; 5 (outcome gated on manner): the drawer events need any body link -> `closed_with_forearm`; either hand ->
  `swapped_hands`, `one_hand_does_all`; 6 (starts): >= 17 cm between the bill and the unit at any draw; --starts;
  7 (nobody carries it): E3 needs a touch in the last 0.5 s and E2 a grasp -> `bill_tossed_in`,
  `bill_pushed_not_grasped`; a bill let go high that still falls in counts, C6 loses -> `dropped_from_above`; 8 (free
  points): X3 needs E3, X4 is gated -> `never_closed`, `bill_tossed_in`; 9 (hand still on): X4 gated on E5 ->
  `hand_stays_on_drawer`; 10 (carry = push): no "stays put" item.
- Other fakes: `wrong_folder`, `neighbour_folder_front`, `left_on_top`, `drawer_barely_opened`,
  `drawer_moves_by_itself`, `bill_falls_out_on_close`, `slammed`, `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| LIFT_M | 1 cm | chosen | a flat sheet |
| OPEN_MIN | 0.15 m | derived | the Bills folder's mouth (y_loc 0.087-0.097) is then >= 5 cm in front of the carcass top |
| CLOSED_MAX | 1 cm | chosen | as utensils_in_drawer |
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| CROSS_WIN_S / PUSH_FRAC / SWEEP_STILL | 0.1 s / 50 % / 2 cm/s | chosen | as utensils_in_drawer |
| Q_AGREE | 5 mm | chosen | logged vs pose-derived q |
| TOUCH_S | 0.5 s | chosen | not tossed (as wallet_card_cash) |
| IN_FRAC | 60 % | chosen | most of the bill inside (as wallet_card_cash) |
| POCKET_TOL_M | 2 mm | chosen | the centre inside the pocket |
| OFF_S | 0.5 s | chosen | hands off |
| TIME_FULL / ZERO | 25 / 50 s | chosen | no timed data found; ~10 s estimated (open 1.5, pick up 2, file 2.5, close 1.5, home 1.5 s) |
| PULL_FULL / ZERO | 25 / 60 N | chosen | as utensils_in_drawer (6 N to start, Jain et al. 2010; ADA 309.4 22.2 N) |
| CLOSE_V_FULL / ZERO | 0.65 / 1.2 m/s | derived / chosen | Jain et al. 2010 drawer speed 0.14 +- 0.068 m/s, an average over the stroke: mean + 3 SD = 0.344 m/s x 1.875 (peak / mean of a minimum-jerk stroke) = 0.65 m/s peak |
| PEAK_HOLD_S | 50 ms | chosen | as wallet_card_cash |
| INSERT_FULL / ZERO | 10 / 25 N | chosen | as wallet_card_cash C4 |
| DROP_FULL / ZERO | 3 / 10 cm | chosen | lowered in vs dropped from above |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Which hand: either, for every step; one hand may do all. 2. "Open": >= 15 cm, moved by the body. 3. "The labelled
folder": the "Bills" folder (blue tab, second). 4. "Slip in": centre in the pocket, >= 60 % below the mouth, not tossed;
dropping it in once it is in is normal. 5. "Close": within 1 cm for 0.2 s, by any body link, the bill still in. 6. End
state: closed, bill in, hands off.

## 7. Lessons applied, and the fakes

- State recomputed from poses (q from the bar's pose, the pocket test from the bill's pose and q); `extra/file_drawer_q`
  only cross-checked.
- The bill is 4.5 g: no grip / load item (docs/AUTHORING.md 7.4 does not rate objects under 0.1 kg).
- fakes.py: success 100, do-nothing 0, 19 exploits.

## 8. Feasibility status

Reach and rig: source/feasibility.md. No body has attempted the task; every item past the first reach is unproven (the
pinch of a 1 mm plate at a 20 mm overhang, turning it to hang edge-down, aiming it into a 10 mm mouth).

## 9. Changes after review (2026-11-15)

- **A handover counts** (rule (b), reading 1 'either hand may do each step'): old: C1, C6 and M5 followed the hand that grasped
  the bill at E2, so a handover (one hand picks the bill up, the other files it) lost C1 7 -> 1.4 and C6 4 -> 1.4
  (a probe: 99.6 -> 88.8, all events firing). New: C1 = the bill held by EITHER hand over [E2, E3] (held_any); C6's
  release and M5's carry follow the hand that carried the bill in (`carrier`: the hand holding it on the last held frame
  <= E3, from the start of that grasp run). Evidence: the probe 'handover L -> R mid-carry' 88.8 -> 100.0; new fake
  `handover` (all events, >= 95).
- Reach (moderate (a); on hold until a multi-start reach checker): reach.yaml's bar_closed_R free
  angles sampled every 15 deg (B again on 4.0.1); the unit was not moved.
- Stored runs: none (no body has attempted the task).
- **The force window ends at the let-go (2026-11-15, review of a registered task; AUTHORING 14 hole 21, the window's
  END).** Old rule: C5 read the bill-drawer force from E2 to E3 (the bill >= 60 % below the folder's mouth), so a press made after E3, with the hand
  still on the bill, was never read (the success fake keeps the hand on it 0.20 s after E3). New rule: the window runs
  to the frame the hand lets go of the bill (no hand on it for 0.2 s, chosen = the kit's HOLD_S), capped at E4 (the drawer closed).
  Evidence (fake `bill_pressed_after_in`): 99.60 -> 95.60 (C5 4 -> 0); success and the other fakes
  unchanged. No stored runs.

### The closing-speed window starts at the first entry (2026-11-16; a rebound note from review, AUTHORING 14 window rule)

C4 judged the closing speed only in the 0.3 s before the FINAL entry into the closed band. A drawer slammed shut that
rebounds out of the band and is then closed gently was judged by the gentle close alone. The window now opens 0.3 s
before the FIRST entry into the band since the drawer was last >= 5 cm from closed (chosen: 5 x the band; `slam_lo` in
rubric.py). If the drawer was never that far open before the event, the window is the old one. Probe (the success
fake with the rubric's state rewritten to a slam at 1.5 x the zero-credit speed, a
rebound to 2 x the band within 0.1 s, and the original gentle entry 0.8 s later): C4 4.00 -> 0.00 (total 99.60 -> 95.60); the success fake is
unchanged. No fakes.py entry (the probe rewrites the state function, not the log). `--qa --no-sim` READY.
