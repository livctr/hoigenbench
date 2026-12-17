# pack_lunch_bag (ADL-093): rubric

2026-11-15, from the scene's event plan. Implements tasks/pack_lunch_bag/rubric.py;
text.md is the text the model reads. Structure as tasks/bottle_backpack/source/rubric.md (docs/AUTHORING.md section 7).

## 0. Primitives

Logged: entities `bag` (floor + walls), `bag_lid` (plate + tab), `bag_slider` (body, pull tab, post, tooth), `container`,
`juice`, `apple`, `table`, `chair`; object frames `bag` (floor centre at the bottom, z up), `container` (base centre),
`juice` (base centre), `apple` (its lowest point); extra/bag_lid_q (rad, 0 shut) and extra/bag_slider_q (m, 0 open,
travel 0.18 closed) from the bag's read-only QHook.

Scene constants: bag inner [0.22, 0.15, 0.17], wall 0.008, interior_box_local, joints {lid, slider: travel}; items'
aabb (catalog boxes) and mass.

Derived signals:
- local(item): the item's centre, lowest and highest points and tilt in the bag's own frame (the bag is free); boxes
  from their 8 aabb corners, the apple as its catalog ellipsoid (v2 apple_oblate semi-axes 38 / 38 / 33 mm; the lowest and
  highest points = the exact half-extent along the bag's z; v1 was a sphere r 38 mm).
- inside(item) = its centre inside interior_box_local; flat_on_floor = the container inside, its lowest point <= wall
  + 1 cm, <= 10 deg from the bag's z; on_top(item) = inside and its lowest point >= the container's highest point - 5 mm.
- lowered_in(item, f): the release before f (the end of the last body-touch run that is not a tap; CHOICE PL-Q1) came after the item's centre last entered the interior, and its
  lowest point then was <= 3 cm over its lowest point at f (released at most 3 cm above where it rests).
- first_put(item, cond, start): the first frame >= start from which cond, still (K.still), no body link on the item and
  the bag upright (<= 15 deg) hold for 0.5 s, and lowered_in at that frame.
- container_in: first_put(container, flat_on_floor, after E2) WITHOUT the lowered-in test: the start of the small items
  and the lid (a dropped container costs X3 / C6 only).
- Crossing rule (kettle_fill's): a joint crossing counts when a hand or forearm touches the moved part (slider or lid
  entity) within 0.3 s of the crossing or on >= 50 % of the frames of the monotone sweep that ends at it. The crossing is
  of the NET position, so wiggles do not add up (hole 3).
- holder(item) = the hand that grasps it on more frames (K.grasped_by); slide_frames = |d slider_q / dt| > 1 cm/s with a
  hand on the slider.

Events:

| id | event | definition |
|---|---|---|
| E1 | Bag unzipped | slider_q crosses <= 20 % of the travel (36 mm from open) by the crossing rule |
| E2 | Lid opened | lid_q crosses >= 60 deg by the crossing rule with the lid's touch level 0.1 N (task v3) (any time: the stand-in's lid is free once the tooth is off the tab) |
| E3 | Container flat on the bottom | after E2: first_put(container, flat_on_floor) (lowered in) |
| E4 | Juice box in the bag | after container_in: first_put(juice, inside) |
| E5 | Apple in the bag | after container_in: first_put(apple, inside) |
| E6 | Lid closed | after container_in and after E4 / E5 when detected: lid_q crosses <= 3 deg by the crossing rule |
| E7 | Bag zipped | after E6: slider_q crosses >= travel - 15 mm by the crossing rule |
| E8 | Hands home | after E7: both wrists within 5 cm / 30 deg of their start, stationary |

## 1. Motion (25)

| id | pts | item | check |
|---|---|---|---|
| M1 | 5 | Steps in the stated order | E1 < E2 < E3 < E4, E3 < E5, E4 < E6, E5 < E6, E6 < E7 < E8 (K.check_order) |
| M2 | 2 | Stays seated | K.check_seated (progress multiplier) |
| M3 | 4 | Person-like time | first hand onset to E7: full <= 45 s, 0 at 85 s; 0 without E7 |
| M4 | 6 | Physically plausible motion | K.check_plausibility (the container's holder's reach to E1; progress multiplier) |
| M5 | 4 | The container is carried level | peak tilt while it is held up (lifted, grasped) before E3: full <= 20 deg, 0 at 45 deg; 0 if never carried |
| M6 | 4 | Both hands return to the lap | gated E7: K.check_home both hands (full 5 cm, 0 at 20 cm) |

## 2. Contact (30)

| id | pts | item | check |
|---|---|---|---|
| C1 | 5 | The other hand steadies the bag while the slider moves | the hand not on the slider touches the bag or lid on >= 50 % of slide_frames (full; linear below); 0 if the slider never moved under a hand |
| C2 | 4 | The pull tab is pinched with a thumb and a finger | a thumb link and a long-finger link of one hand on the slider on >= 80 % of slide_frames; 0 if never |
| C3 | 6 | Only the hands (and forearms on the table / bag) touch things | K.check_allowed_contacts: hands on the bag, lid, slider, items, table top; forearms on the table top, the bag and the items (hole 18) (progress multiplier) |
| C4 | 4 | Person-like grip force | K.grip_load of each item's holder, band 2 / 4.5 / 6.2 / 12, the mean over the items held up; 0 if none |
| C5 | 4 | No item is dropped | longest run with an item neither touched by the body nor resting on the table, bag or another item, from its first lift to its placement event: full <= 0.1 s, 0 at 0.5 s (hole 19: parking is free) |
| C6 | 4 | The container is set down gently | gated E3: peak NET bag-and-items force on it from 0.3 s before the landing (the first frame of the support-contact run that ends at E3) to 0.3 s after E3: full <= 12 N, 0 at 35 N (hole 21) |
| C7 | 3 | The juice box and the apple are set down gently | as C6 for E4 and E5: full <= 10 N, 0 at 30 N, the mean; an item not placed scores 0 |

## 3. Manipulation (45)

| id | pts | item | check |
|---|---|---|---|
| X1 | 8 | The bag is unzipped fully by a hand | E1 |
| X2 | 2 | The lid is opened by a hand | E2 |
| X3 | 8 | **The container lies flat on the bottom** (success) | E3, still flat on the bottom at the end, no body on it |
| X4 | 5 | **The juice box is in the bag on top of the container** (success) | E4; at the end: 0.6 inside + 0.4 on top, x no body on it |
| X5 | 5 | **The apple is in the bag on top of the container** (success) | as X4 with E5 |
| X6 | 4 | The lid is closed by a hand | E6 and the lid <= 3 deg at the end |
| X7 | 10 | **The bag is fully zipped** (success) | E7, and at the end the slider within 15 mm of the closed end, the lid shut and the bag upright |
| X8 | 3 | The bag ends upright on the table | gated E2: tilt <= 15 deg and touching the table at the end |

Success (the ADL's "all items inside; bag fully zipped") = X3 + X4 + X5 + X7 full.

## 4. Gating and anti-exploit

- Rule 5: manner items (M5, C1, C2, C4-C7) never gate an event; the outcome events need only the mechanism state and
  a body link on the moved part (E1 / E7 on the slider, E2 / E6 on the lid: a hand or forearm, any hand shape; E3-E5:
  any body link on the item after it entered the bag).
- No cliffs: E2 does not wait for E1 (the stand-in's lid is free after 21 mm of the slider's 180 mm; a partial unzip
  costs X1 only); E4 / E5 / E6 wait for container_in, not for E3 (a dropped container costs X3 / C6 only); E6 waits for
  the small items only when they were detected (a dropped juice box costs X4 / C7, not the lid and the zip).
- Fakes (tasks/pack_lunch_bag/fakes.py EXPLOITS)
  and the item that closes each hole:
  - hole 1 / 5: slider_without_hand (E1 none, X1 0; 88.6), lid_without_hand (E2 none, chain stops: 30.8),
    lid_closes_alone (E6 / E7 none: 70.2), zip_without_hand (E7 none: 77.2);
  - hole 3: slider_wiggle (+-40 mm at 2.5 Hz: the NET crossing never happens; E1 none);
  - slider_half_open (90 mm: E1 none, X1 0; the rest counts: 88.6), zip_short (27 mm short, the tooth off the tab:
    E7 none, X7 0: 77.2);
  - hole 7: container_dropped (8 cm: E3 none, X3 / C6 0; 84.0), container_by_nobody (no body contact: 76.4),
    juice_dropped / apple_dropped (10 cm: E4 / E5 none; 90.0 each);
  - container_tilted (30 deg up a wall: not flat; 36.5), container_beside (on the table; hole 8: the small items and
    the lid wait for the container in the bag; 34.1);
  - juice_not_on_top (in the bag, 3 cm under the container's top: X4 loses its 0.4 = 2 points; 98.0);
  - hole 8: items_untouched (only the zipper and the lid worked: 26.1);
  - hole 9: apple_held (the hand never lets go: E5 none, X5 0; 86.1);
  - hole 4: tap_after_landing (100);
  - hole 21: container_slam (45 N at the landing, let go 0.2 s later: C6 0; 96.0);
  - hole 13 / 14.1: other_hand_roles (all roles mirrored: 100), handover (the container taken by the other hand
    mid-carry: 100);
  - hole 19: juice_parked (set down on the table 2 s mid-way: 100);
  - hole 18: forearm_on_rim (5 N on the bag's rim while placing: 100);
  - bag_knocked_over (X7 / X8 need the bag upright: 69.0);
  - holes 2, 10-12, 14-17, 20, 22, 23: no mechanism force item, no limp material, no speed item, no tool, no particles;
    every manner check returns 0 when its action never happened (hole 20).

## 5. Thresholds and their status

| threshold | value | status |
|---|---|---|
| HOLD_S | 0.2 s | chosen (drink_water / tv_remote) |
| OPEN_FRAC | 80 % of the travel | chosen (event plan) |
| CLOSED_TOL_M | 15 mm | derived: packed_rig latched_15 (the lid 0.54 deg under 10 N), unlatched_25 opens; latch_rig rebound <= 10 mm |
| LID_OPEN / LID_SHUT | 60 / 3 deg | chosen; rig: shut over the packed items at -0.08 deg |
| CROSS_S / SWEEP_FRAC | 0.3 s / 50 % | as kettle_fill |
| LID_TOUCH_N | 0.1 N | derived (task v3): 0.4 x the lid's static edge load 0.25 N (0.05 kg x g / 2); E2 only. Every other body touch: the kit's 0.5 N (chosen) |
| FLOOR_TOL / FLAT_TILT | 1 cm / 10 deg | chosen (as bottle_backpack POCKET_Z); rig: drops land at 0.0 mm, 0.01 deg |
| ON_TOP_TOL | 5 mm | derived (an apple on the container's edge against the wall sits 2.0 mm under the top; v1 sphere 2.3) + chosen margin |
| DROP_MAX | 3 cm | chosen (fingertips in the 15-25 mm gaps let go 1-2 cm up) |
| RELEASE_S | 0.5 s | chosen (hole 9, as bottle_backpack) |
| BAG_UPRIGHT | 15 deg | chosen |
| STEADY_FRAC / PULL_DIGIT_FRAC | 50 % / 80 % | chosen (PULL as refill_soap's cap digits) |
| SLIDE_V | 1 cm/s | chosen |
| TIME band | 45 / 85 s | estimate: a person ~20-25 s (no timed source) x 2 / chosen (the episode is 90 s) |
| GRIP band | 2 / 4.5 / 6.2 / 12 | derived 4.5-6.2 (the grip-load v2, AUTHORING 7.4) / chosen 0-points |
| SET bands | 12 / 35 N container, 10 / 30 N juice and apple | chosen (~5x / ~15x the weight: the template's ratio) |
| SETDOWN_WIN_S | 0.3 s | chosen (the kit's check_force_cap window) |
| DROP band | 0.1 / 0.5 s | as kettle_fill / bottle_backpack |
| TILT band | 20 / 45 deg | chosen (the template's carry band) |
| HOME band | 5 / 20 cm | as drink_water / tv_remote |

## 6. Assumptions from ambiguous text

Text.md "Ambiguities and readings" 1-8: unzip = the slider moved by a hand to within 20 % of the open end; open = the
lid lifted >= 60 deg by a hand; flat on the bottom = base <= 1 cm over the floor, <= 10 deg, let go, lowered in (not
dropped from above 3 cm); on top = the item's lowest point no lower than 5 mm under the container's top, standing or
lying; all items inside = centres inside the interior at the end, hands off; zipped = lid shut (<= 3 deg) and the slider
within 15 mm of its closed end, both moved by a hand; the bag may be steadied or moved but ends upright; the ADL's order.

## 7. Lessons applied

- kettle_fill's crossing rule for both joints; bottle_backpack's release / entry rules and NET set-down force.
- AUTHORING section 14 holes 1, 3-5, 7-9, 13, 18, 19, 21 probed by fakes (section 4); the cliff pitfall avoided by
  starting E2 / E4-E6 from states, not from manner-laden events.

## 8. Feasibility status

source/feasibility.md: reach A / B for every required contact (second pass, bag at y 0.28); the latch rig and the
packed-bag rig show the latch holds within 15 mm of closed and frees beyond 21 mm, the lid shuts over the packed
items, the container lands flat from a 2 cm release. No body has run this task: every item after the first reach is
unpassed.

## 9. Changes

- **CHOICE PL-Q1 (2026-11-16; AUTHORING 14 hole 4).** Old rule: lowered_in() (E3 / E4 / E5) judged the release
  height from the last body touch before the event, so a fingertip tap after a dropped / tossed item came to rest became "the release" and the drop
  passed. New rule: the release is the end of the last body-touch run before the event that is not a tap; a tap is a
  run of <= 0.3 s (TAP_S, chosen) that starts after the item was free of the body for >= RELEASE_S. Evidence:
  `dropped_then_tapped` (the container let go 8 cm over the floor, then a tap after it rests) 99.67 -> 84.04 (E3 lost, X3 8 -> 0, C6 4 -> 0); success, tap_after_landing (a tap on a placed item), other_hand_roles and the other fakes
  unchanged. (K.grasped_by does not see the 25 g key-ring pinch, so the release is not taken as the grasp's end.)
- **Task v2 (scene; 2026-11-21; AUTHORING 12 rule (a), scene
  fidelity).** Old scene: the catalog `apple` = a perfect sphere (r 38 mm, condim 3, no rolling resistance). New scene
  (task v2): the catalog `apple_oblate` (catalog.d/A6.yaml: the same USDA FDC medium apple, 76 mm across, 182 g, an
  oblate ellipsoid 66 mm high, height / diameter 0.87 labelled *estimate*), already used by produce_to_crisper for the
  same reason. Evidence: a contact-only claw pick (official start, audit OK) set the sphere
  down and it rolled ~16 cm in 3 s after the release, so X5's "still, no body link for 0.5 s on top of the container"
  depended on the sphere, not on the hand (a real apple sits on its flattened base); feasibility.md's lesson (the sphere
  rolls to a wall on the container top) said the same. No threshold changed; the rubric's apple geometry now reads the
  catalog part (exact ellipsoid half-extent along the bag's z) so the lowest point stays right when the apple tilts;
  ON_TOP_TOL's derivation re-done for the ellipsoid (2.0 mm, was 2.3; the 5 mm bar unchanged). The text's "a medium
  apple (7.6 cm across, about 180 g)" still holds. reach.yaml apple rows 10 mm lower (the apple's top). Rest log
  rewritten; taskcheck re-run.
- **Task v3 (2026-11-24; AUTHORING 12 rule (c);
  rubric only).** Old rule: E2's crossing rule counted a hand / forearm on the lid at the kit's body touch
  level, 0.5 N (`CONTACT_THRESHOLD_N`, "chosen", no source). New rule: for E2 the hand is on the lid above LID_TOUCH_N =
  0.1 N; CROSS_S / SWEEP_FRAC, LID_OPEN and every other touch (E6's closing press, the slider, C items) are unchanged.
  Why: a 0.05 kg lid on a free hinge loads a finger under its front edge with m g / 2 x cos q = 0.25 N at most (edge
  length cancels), plus hinge friction and damping / 0.166 m = 0.31-0.37 N for a lift at <= 1 rad/s. A plain lift by
  the front edge, as the text asks, cannot reach 0.5 N; only a fling or a squeeze does. Evidence: a body run
  (official start, audit OK): the lid lifted 0 -> 84.8 deg in 1.4 s by fingertips and it stays; hand force on the lid
  median 0.31 N over the sweep, > 0.1 N on 86 % of its frames, > 0.5 N on 10 %; E2 missed. Re-scored 18.15 -> 24.93
  (E2; M1 / M2 / M4 / C3 / X2 / X8). A pack_handbag run (same builder, same 50 g lid) passed E2 at 0.5 N
  only by the near-crossing clause (median 0.43 N, peak 0.66 N within 0.3 s; a 0.75 s lift): the same margin problem.
  Of the 50 stored pack_lunch_bag runs only that one changes (no other run has the lid past 60 deg without E2).
  Fakes added: `lid_fingertip_lift` (one fingertip, 0.3 N: 100), `lid_brushed` (0.05 N graze: no E2), `lid_flicked` (a
  2 N knock for 0.1 s, then the lid swings alone: no E2); `lid_without_hand` unchanged. 38 tests pass; taskcheck READY.
  Status: implemented.
- **Task v4 (2026-11-24; AUTHORING 12 rule (a); SCENE only, no item or threshold changed).** Old: container 0.17 x 0.12 x
  0.06 m, bag interior 0.22 x 0.15 x 0.17 m at (0, 0.28). New: container 0.17 x 0.09 x 0.06 m (an inline catalog
  entry in task.yaml), bag interior 0.22 x 0.164 x 0.17 m (outer depth 0.18 m) at (0, 0.287): the FRONT face, the
  slider and the pull tab stay where they were; the back wall and the lid hinge move 14 mm back.
  Evidence, all plan time: (1) a plan-time pinch study: the widest opposed
  pad-to-pad span is 113.0 / 112.2 / 111.6 mm (PinchShape legacy / range / natural, both hands) and 84-119 mm over the
  hand's whole joint range with the pads <= 30-60 deg off the pinch axis, so the 120 mm side cannot be pinched; a
  two-hand end squeeze misses by 61-358 mm. (2) p0 / p1: with the container at 0.09 m in the OLD bag the hand
  at the set-down (aperture 94-106 mm) is 147-154 mm long across the pinch axis, in a 150 mm interior: thumb base /
  palm 3-7 mm inside the front wall at every y offset tried (0-20 mm). A width-only change is therefore not
  enough. (3) p1 / p2, the v4 scene, lid open, right hand, lean 18-30 deg, container 4 mm behind centre: let go with
  its base 20-28 mm over the floor (DROP_MAX 30 mm) the IK error is <= 2.3 mm and every hand / forearm geom is >= 3.2
  mm (hand open 6 mm per side) or >= 6.2 mm (gripping) off the bag at lean 30 (base 20 mm) and lean 18-30 (base 28
  mm); with its base 8 mm over the floor the forearm is 7-9 mm inside the front wall's top. One hand shape, no sim.
  Sources: container width inside the band of small rectangular snap-lid food containers (Sistema Klip It Plus 400 ml
  127 x 88 x 79 mm; Lock & Lock HPL806 350 ml 137 x 104 x 53 mm; retailer listings, U); 0.09 m is chosen in that band
  (not a product's own number; length, height and mass are the catalog's estimates). Bag outer depth 0.18 m = the top
  of the class feasibility.md s.1 already cites (insulated lunch bags 15-18 cm deep, listings, U).
  Consequences: the gaps beside the packed container are 37 mm front and back (were 15) and 25 mm at the ends
  (unchanged). ON_TOP_TOL's derivation case (the 25 mm end gap) is unchanged; in y an apple against a wall still ends
  on top while the container is <= ~18 mm off centre (sphere estimate, not rigged), and a juice box (40 mm) can drop
  beside a container pushed against one wall: X4 / X5 then pay their 0.4 "on top" share, as before for an item beside
  the container. Reach re-checked by taskcheck on the v4 reach.yaml; rest log and the 16 starts rewritten. NOT shown: any
  body run with the container; the packed-bag rig was not re-run on the v4 bag.
- **Task v5 (2026-11-25; AUTHORING 12 rule (a), a modelling gap; SCENE only, no item or threshold changed; an
  opt-in builder edit).** Old: the apple's geom had the props' standard
  contact (condim 4, friction 1 0.01 0.001: the rolling value is inactive below condim 6). New: task.yaml apple
  `params: {catalog: apple_oblate, condim: 6, friction: [1, 0.01, 0.0003]}` (rolling resistance 0.0003 m = 0.8 % of
  the radius; slide and torsion as before). K.still (0.1 rad/s for 0.5 s) is unchanged.
  Evidence: official-start body runs: after every let-go the apple stays in place
  but rocks at 16-66 deg/s for 4+ s, so E5 / X5 never see it at rest. A body-free rig:
  at condim 4 an apple set down 5 deg tilted or at 40 deg/s rocks at 15-40 deg/s for 5 s (never under
  5.7 deg/s), on the table and on a prop lid; level and at rest it stays still. At condim 6: rolling 0.0002 m settles
  in 0.5-1.5 s, 0.0003 m in 0.36-1.08 s, 0.0005 m in 0.12-0.69 s. Not trivial: a 0.5 N push at the top still rolls it
  away (> 4 m in 1 s). Value: 0.0003 m is CHOSEN, no source (a real apple's soft skin stops the rocking within about
  a second: inferred). On another prop the pair takes that prop's standing 0.001 m, so on the container the apple
  settles at once and can rest up to ~5 deg tilted.
  Not shown: a body run with the new apple; the pick (the finger pads have priority 1, so the pad-apple contact
  should be unchanged: inferred). produce_to_crisper uses the same catalog apple and is untouched (its scene XML is
  byte-identical). Shared code: hoigenbench/sim/objects/grasp_object.py, opt-in `condim` param (default unchanged).
  Stored body runs: not re-scored (the rubric is unchanged). Status: implemented.
  Checks: taskcheck --write-rest --starts READY (success fake 100.00, 34/34 exploits, 16/16 starts rest, audit
  OK, 38 tests); rest log rewritten.
