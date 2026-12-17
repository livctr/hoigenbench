# pack_handbag (ADL-025): rubric

2026-11-15. Implements tasks/pack_handbag/rubric.py; text.md is the text the model reads. Structure
and bag signals as tasks/pack_lunch_bag/source/rubric.md (the same builder, a33_latch_bag, at handbag size).

## 0. Primitives

Logged: entities `bag` (floor + walls), `bag_lid` (plate + tab), `bag_slider` (body, pull tab, post, tooth), `wallet`,
`phone`, `keys` (ring + keys + fob, one body), `hook` (the key holder: base, board, peg, lip), `table`, `chair`; object
frames `bag` (floor centre at the bottom), `wallet` / `phone` (base centre), `keys` (the ring's centre, the ring in the
body's x-z plane); extra/bag_lid_q (rad, 0 shut) and extra/bag_slider_q (m, 0 open, travel 0.22 closed) from the bag's
read-only QHook.

Scene constants: bag inner [0.26, 0.10, 0.17], wall 0.008, interior_box_local, joints; hook peg {base_world, tip_world,
r 3 mm, lip_h 6 mm}; keys ring {r 13 mm, wire_r 1.2 mm}, mass 0.025, aabb; items' aabb and mass.

Derived signals:
- local(item), inside(item), bag_upright, first_put, the crossing rule, holder, slide_frames: as pack_lunch_bag.
- released_over(item, f): at the release before f (the end of the last body-touch run that is not a tap; CHOICE PH-Q1) the item's centre was over the interior's footprint (bag
  frame) and its lowest point <= 5 cm over the rim.
- peg_dist: the distance from the ring's centre to the peg's axis segment; keys_on_stand = keys-hook contact > 0.01 N.

Events:

| id | event | definition |
|---|---|---|
| E1 | Bag unzipped | slider_q crosses <= 20 % of the travel (44 mm from open) by the crossing rule |
| E2 | Lid opened | lid_q crosses >= 60 deg by the crossing rule |
| E3 | Keys off the hook | peg_dist > 2 cm, not touching the stand, a body link on the keys, held 0.2 s |
| E4 | Wallet in the bag | after E2: first_put(wallet, inside) with released_over |
| E5 | Phone in the bag | after E2: as E4 |
| E6 | Keys in the bag | after E2 and E3: as E4 |
| E7 | Lid closed | after E2, at least one of E4-E6, and after every item event detected: lid_q crosses <= 3 deg by the crossing rule |
| E8 | Bag zipped | after E7: slider_q crosses >= travel - 15 mm by the crossing rule |
| E9 | Hands home | after E8: both wrists within 5 cm / 30 deg of their start, stationary |

## 1. Motion (25)

| id | pts | item | check |
|---|---|---|---|
| M1 | 5 | Steps in the stated order | E1 < E2, E1 < E3, E2 < E4, E2 < E5, E3 < E6, E4 / E5 / E6 < E7, E7 < E8 < E9 |
| M2 | 2 | Stays seated | K.check_seated (progress multiplier) |
| M3 | 4 | Person-like time | first hand onset to E8: full <= 45 s, 0 at 85 s; 0 without E8 |
| M4 | 6 | Physically plausible motion | K.check_plausibility (the wallet's holder's reach to E1; progress multiplier) |
| M5 | 4 | The wallet and the phone are picked up without pushing them around | planar displacement before the item's first 1 cm lift: full <= 3 cm, 0 at 10 cm; the mean of the two (an item never lifted: 0) |
| M6 | 4 | Both hands return to the lap | gated E8: K.check_home both hands (full 5 cm, 0 at 20 cm) |

## 2. Contact (30)

| id | pts | item | check |
|---|---|---|---|
| C1 | 5 | The other hand steadies the bag while the slider moves | as pack_lunch_bag C1 |
| C2 | 4 | The pull tab is pinched with a thumb and a finger | as pack_lunch_bag C2 |
| C3 | 6 | Only the hands (and forearms on the table / bag / stand) touch things | K.check_allowed_contacts (hole 18) (progress multiplier) |
| C4 | 5 | Person-like grip force | K.grip_load of the wallet's and the phone's holders, band 2 / 4.5 / 6.2 / 12, the mean over the two held up; 0 if neither (the 25 g keys are left out: a pinch on a 0.25 N load is outside the band's calibration) |
| C5 | 5 | No item is dropped before it is over the bag | longest run with an item neither touched by the body nor resting on the table, bag, stand or another item, from its lift (the keys: E3) to its last body touch before its in-bag event: full <= 0.1 s, 0 at 0.5 s (hole 19; the fall into the open bag after the let-go is reading 4) |
| C6 | 5 | The keys are lifted off the peg, not dragged over it | peak NET stand-on-keys force from the first body touch on the keys to E3: full <= 0.5 N, 0 at 2 N; 0 without E3 |

## 3. Manipulation (45)

| id | pts | item | check |
|---|---|---|---|
| X1 | 8 | The bag is unzipped fully by a hand | E1 |
| X2 | 2 | The bag is opened by a hand | E2 |
| X3 | 5 | The keys are taken off the hook | E3 |
| X4 | 6 | **The wallet is inside the bag** (success) | E4, inside at the end, no body on it |
| X5 | 6 | **The phone is inside the bag** (success) | E5, as X4 |
| X6 | 6 | **The keys are inside the bag** (success) | E6, as X4 |
| X7 | 3 | The lid is closed by a hand | E7 and the lid <= 3 deg at the end |
| X8 | 9 | **The bag is fully zipped** (success) | E8, and at the end the slider within 15 mm of the closed end, the lid shut and the bag upright |

Success (the ADL's "all three items inside; bag fully zipped") = X4 + X5 + X6 + X8 full.

## 4. Gating and anti-exploit

- Rule 5: manner items (M5, C1, C2, C4-C6) never gate an event; the outcome events need the mechanism state and a body
  link on the moved part (E1 / E8 the slider, E2 / E7 the lid: a hand or forearm; E3 / E4-E6: any body link).
- No cliffs: E2 does not wait for E1 (a partial unzip costs X1 only); E7 waits for the item events that were detected
  and for at least one (a missed item costs its own items, not the lid and the zip); E4 / E5 wait for E2 only.
- Fakes (tasks/pack_handbag/fakes.py EXPLOITS) and
  the item that closes each hole: see the table in that file's notes; summary:
  - hole 1 / 5: slider_without_hand, lid_without_hand, lid_closes_alone, zip_without_hand (the event needs a body link
    on the moved part);
  - hole 3: slider_wiggle (NET crossing);
  - hole 7: keys_by_nobody (E3 needs a body link), keys_tossed (15 cm over the rim), wallet_beside_bag (let go in front
    of the opening);
  - hole 8: keys_left_on_hook, wallet_not_packed, items_untouched (E7 needs an item in: <= 35);
  - hole 9: phone_never_let_go;
  - hole 4: tap_after_landing; hole 18: forearm_on_rim; hole 13 / 14.1: other_hand_roles (all roles mirrored);
  - keys_yanked (dragged over the lip: C6 only); phone_slid_first (M5 only);
  - holes 2, 10-12, 14-17, 20-23: no mechanism force item (C6 is a net force on the keys from the stand), no limp
    material, no speed item, no tool, no particles; every manner check returns 0 when its action never happened.

## 5. Thresholds and their status

| threshold | value | status |
|---|---|---|
| HOLD_S | 0.2 s | chosen (drink_water / tv_remote) |
| OPEN_FRAC | 80 % of the travel | chosen (as pack_lunch_bag) |
| CLOSED_TOL_M | 15 mm | derived (pack_lunch_bag's packed_rig: the same tab / tooth; keys_rig latched: 0.61 deg under 5 N; unlatched: opens) |
| LID_OPEN / LID_SHUT | 60 / 3 deg | chosen (as pack_lunch_bag) |
| CROSS_S / SWEEP_FRAC | 0.3 s / 50 % | as kettle_fill |
| OFF_PEG_M | 2 cm | derived (ring r 13 + wire 1.2 + peg r 3 = 17.2 mm) + chosen margin |
| OVER_RIM_M | 5 cm | chosen (reading 4) |
| RELEASE_S | 0.5 s | chosen (hole 9) |
| BAG_UPRIGHT | 15 deg | chosen |
| STEADY_FRAC / PULL_DIGIT_FRAC / SLIDE_V | 50 % / 80 % / 1 cm/s | chosen (as pack_lunch_bag) |
| TIME band | 45 / 85 s | estimate: a person ~20-25 s (no timed source) x 2 / chosen (episode 90 s) |
| GRIP band | 2 / 4.5 / 6.2 / 12 | derived 4.5-6.2 (H's grip-load v2, AUTHORING 7.4) / chosen 0-points |
| DROP band | 0.1 / 0.5 s | as pack_lunch_bag |
| PUSH band | 3 / 10 cm | chosen (a thin phone may be slid a little to get the fingertips under its edge) |
| STAND force band | 0.5 / 2 N | chosen (~2x / 8x the ring's 0.25 N weight; keys_rig lift_off: no contact once lifted) |
| HOME band | 5 / 20 cm | as drink_water / tv_remote |

## 6. Assumptions from ambiguous text

Text.md "Ambiguities and readings" 1-8: unzip = the slider moved by a hand to within 20 % of the open end; open = the
lid lifted >= 60 deg by a hand; keys off the hook = the ring > 2 cm from the peg and off the stand with a body link on
it; inside = centres inside the interior, hands off, put in over the opening from <= 5 cm above the rim, any order and
pose; zipped = lid shut and the slider within 15 mm of its closed end, both by a hand, after an item went in; the bag
ends upright; the ADL's order (unzip before the keys) is scored by M1 only.

## 7. Lessons applied

- pack_lunch_bag's bag signals, crossing rule, no-cliff starts; bottle_backpack's release rule (hole 9).
- AUTHORING section 14 holes 1, 3-5, 7-9, 13, 18, 19 probed by fakes (section 4); the "near-edge thin object" pickup
  allowed a small slide (M5 band 3 / 10 cm) rather than forbidden.

## 8. Feasibility status

source/feasibility.md: reach A / B for every required contact; the keys rig shows the ring rests on the peg, comes off
when lifted 16 mm and drawn 6 cm forward, and stays on when only pulled forward; the latch holds at 5 N and frees when
open. No body has run this task: every item after the first reach is unpassed.

## 9. Changes after review

- **CHOICE PH-Q1 (2026-11-16; AUTHORING 14 hole 4).** Old rule: released_over() (E4 / E5 / E6) judged the release
  height from the last body touch before the event, so a fingertip tap after a dropped / tossed item came to rest became "the release" and the drop
  passed. New rule: the release is the end of the last body-touch run before the event that is not a tap; a tap is a
  run of <= 0.3 s (TAP_S, chosen) that starts after the item was free of the body for >= RELEASE_S. Evidence:
  `keys_tossed_then_tapped` (the keys let go 15 cm over the rim, then a tap after they rest) 98.75 -> 90.19 (E6 lost, X6 6 -> 0); success, tap_after_landing (a tap on a placed item), other_hand_roles and the other fakes
  unchanged. (K.grasped_by does not see the 25 g key-ring pinch, so the release is not taken as the grasp's end.)
