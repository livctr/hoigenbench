# Rubric: take a deck of cards out of its box (ADL-095, task deck_from_box), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-095 ("Open the tuck flap, slide the deck out, and
set it face-down beside the box." Success: "Deck out of the box in a neat stack; box set aside."); triage: seated
variant yes, tier T2 ("box with a hinged tuck flap (friction detent); the deck as one rigid block"). Text: ../text.md.
Code: ../rubric.py (taskkit). Fakes: ../fakes.py. Tests: tests/test_rubric_deck_from_box.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `box` (origin under its middle, +y its closed end, the open end
at -y), `box_flap` (origin on the flap's hinge), `deck` (catalog deck_of_cards: bottom-face centre, +x its long side);
contacts (entities `box`, `box_flap`, `deck`, `table`, `chair`, `floor`, body links); `extra/box_q` (reported only).

**Scene constants**: the box's `opening_y_local`, `aabb`; the deck's `aabb`.

**Derived signals**:
- *flap angle* = the rotation between the flap's and the box's logged frames (0 closed);
- *out fraction* = the part of the deck's length past the opening along the box's y (from the logged poses);
- *fully out* = the deck's far end 2 mm past the opening, or the deck clear of the box's sides, or on top of it;
- *beside* = the deck's centre >= 1 cm outside the box's outline, <= 30 cm from its centre, not touching box or flap;
- *a hand on the deck within 0.5 s* (slid by hand, not shaken out).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Flap opened | flap angle >= 60 deg, a body link on the flap within 1 s before |
| E2 | Deck sliding out | after E1: out fraction >= 30 %, a hand on the deck within 0.5 s |
| E3 | Deck out | after E2: fully out, a hand on the deck within 0.5 s |
| E4 | Deck set down beside the box | after E3: on the table, backs up (<= 20 deg), still, beside, fully out |
| E5 | Hands off | after E4: no body link on box, flap or deck for >= 0.5 s |
| E6 | Hands home | after E5: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| M1 | 5 | the phases in order | fraction of E1 < ... < E6 |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 4 | person-like time | the earlier wrist onset before E1 -> E6: full <= 20 s, 0 at 40 s |
| M4 | 5 | plausible motion | K.check_plausibility (smoothness on the reach to the flap); x progress |
| M5 | 3 | "both hands return to rest on your lap" | mean of K.check_home R and L; gate E5 |
| M6 | 2 | the hand reaches the flap directly | path ratio onset -> first hand / forearm contact with the flap |
| M7 | 2 | the deck carried to its spot smoothly | LDLJ of the deck hand's wrist over [E3, E4] |
| M8 | 2 | "set the deck down" (not dropped) | the hand's last hold on the deck ends <= 2 cm over the table; gate E4 |

## 2. Contact (30)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| C1 | 7 | "hold the box down on the table with one hand" | a hand on the box on >= 50 % of frames from 1 s before E2 to E3 |
| C2 | 7 | "take it between the thumb and fingers" until it is set down | the deck hand's grasp over [E3, E4] (miss 5 % full, 50 % zero) |
| C3 | 7 | only the hands touch the box and deck | K.check_allowed_contacts; x progress |
| C4 | 4 | "lift the tuck flap ... with a fingertip" | a hand link on the flap within 1 s before E1; gate E1 |
| C5 | 5 | set down gently | ramp(peak deck-table force within 0.3 s of E4; 5 -> 15 N) |

## 3. Manipulation (45)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| X1 | 6 | the flap opened | E1 |
| X2 | 8 | the deck slid toward the opening | E2 |
| X3 | 12 | "deck out of the box" (success, part 1) | E3 |
| X4 | 10 | "set face-down beside the box" (success, part 2) | E4 |
| X5 | 9 | end state | last frame: deck face down beside the box on the table; box on the table off the deck; hands off (thirds); gate E5 |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (progress multipliers on M2 / M4 / C3; M5 / M8 / C4 / X5 gated; C1 / C2 / C5 need events).
- Every event is gated on its action: the flap needs a body on it; the deck needs a hand on it within 0.5 s to count as
  slid out (a box tipped until the deck falls out earns nothing); the set-down needs the deck fully out, face down,
  beside and still.
- Recurring holes (AUTHORING section 14): 1 -> C4 / M8 / X5 gated on the action they judge (`hand_stays_on_deck`);
  2 -> C5 caps the support force (a slam), the right use of a magnitude (`deck_slammed`); 3 none counted; 4 -> M8 takes
  the end of the hold (grasp, else touch), not a later tap; 5 -> the flap by any body link, the hand in C4
  (`flap_by_forearm`), either hand (`swapped_hands`); 6 -> the box and deck move together (one draw); 7 ->
  `deck_shaken_out`; 8 -> X5 gated on E5; 9 -> `hand_stays_on_deck`; 10 -> the box may move (no "stays put" item).
- Other fakes: `flap_never_opened`, `deck_half_out`, `deck_on_the_box`, `deck_face_up`, `deck_far_away`, `box_not_held`,
  `deck_dropped`, `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| OPEN_DEG | 60 deg | chosen | the flap swung open (to 180) |
| MOVED_S / TOUCH_S | 1.0 / 0.5 s | chosen | moved by the body / slid by hand |
| OUT_START | 30 % | chosen | the thumb's drag through the notch (rig: 3 cm = 36 %) |
| OUT_CLEAR_M | 2 mm | chosen | fully out |
| FLAT_DEG | 20 deg | chosen | face down |
| GAP_M / NEAR_M | 1 cm / 30 cm | chosen | "beside" |
| OFF_S | 0.5 s | chosen | hands off |
| HOLD_FRAC | 50 % | chosen | the box held while pulling |
| TIME_FULL / ZERO | 20 / 40 s | chosen | no timed data found; ~6-10 s estimated |
| SET_FULL / ZERO | 5 / 15 N | chosen | 5x / 15x the deck's 0.92 N weight |
| DROP_M | 2 cm | chosen | laid down, not dropped |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Which hand: either; holding the box is manner. 2. "Open": >= 60 deg, by the body. 3. "Slide out": >= 30 % then
fully out, with a hand on the deck. 4. "Face-down beside the box": backs up within 20 deg, on the table, still, >= 1 cm
outside the box's outline, <= 30 cm away, not touching it. 5. "Neat stack": always (rigid). 6. "Box set aside": on the
table, off the deck. 7. End state: as 4 and 6, hands off.

## 7. Lessons applied, and the fakes

State recomputed from poses (flap angle, the deck in the box frame); `extra/box_q` never trusted. fakes.py: success
99.75 (the scripted carry has a stop after the pull: M7 0.87), do-nothing 0, 14 exploits.

## 8. Feasibility status

Reach: hold_box B, the rest A (source/feasibility.md; the box moved 3 cm nearer after a first check put the holding
palm in class C). Rig (source/feasibility.md): closed box + deck rest; 0.14 N at the
flap's edge opens it and it stays at 117 deg; a soft weld drags the deck 95 mm out with the box held (box 0 mm) and it
comes to rest on the table; with the box not held the box follows 10 mm. No body has attempted the task; every item
past the reach is unproven (the thumb drag through a 22 mm notch, the slab pinch of a 17 mm deck end).
