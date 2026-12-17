# Rubric: clean the bathroom mirror (ADL-063, task clean_mirror), DRAFT

2026-11-15. Source row: tasks/adl_library.csv ADL-063:
- Text: "Take out the spray and cloth, spray the mirror, wipe it in overlapping strokes until streak-free, and return
  the items."
- Success criterion: "Mirror clean with no visible streaks; items back in the cabinet."

Files: text ../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_clean_mirror.py. Patterns:
liquid_medicine (cabinet door, take-out, carried-in return), wipe_spill (spray re-check, wiping passes). Mechanisms:
the cabinet_door fixture (catch + hinge friction), spray_bottle_trigger's trigger (an ordinary product mechanism, as in
wipe_spill); no new mechanism.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the default split).

## 0. Primitives

**Logged.** Poses of `cabinet` (the door's bar handle frame), `bottle`, `cloth`; contacts of the entities `cabinet`
(handle), `cabinet_door`, `cabinet_mount`, `bottle`, `bottle_trig` (the trigger lever), `cloth`, `mirror` (static:
glass, frame, backer), `table`, `chair`, `floor`; `extra/cabinet_q`, `extra/bottle_trigger_q`, `extra/bottle_strokes`
(a stroke = >= 85 % of the trigger's travel, re-armed below 30 %: the bottle's SprayHook).

**Scene constants.** The cabinet's carcass box (`mount.box_world`); the bottle's `nozzle_local`, `nozzle_axis_local`,
`spray_reach_m` (0.6), `trigger.entity`; the mirror's `face_y`, `glass.x`, `glass.z`; the cloth's `size`.

**Derived signals.**
- `door_angle`: |yaw| of the handle frame from its t = 0 pose; cross-checked against `extra/cabinet_q` within 3 deg.
- `in_cabinet(obj)`: the object's frame inside the carcass box (+1 mm).
- `held(obj)`: `grasped_by` either hand (thumb opposing >= 2 long fingers).
- **Valid stroke** (each logged stroke frame f): `holder` = a hand grasping the bottle at f; `pulled` = that hand's
  index or middle link touches the trigger in [f - 0.3 s, f]; `held` = holder exists and the bottle is lifted (>= 2 cm
  above its start, no furniture contact); `aimed` = the nozzle axis (from the logged pose) meets the plane y = face_y in
  front of the nozzle inside the glass rectangle, at <= 0.6 m, with the bottle tilted <= 60 deg.
- `wiping` = cloth-mirror normal force >= 1 N & cloth speed >= 2 cm/s & a body link on the cloth & the cloth's face
  normal within 30 deg of the mirror's normal (`flat`).
- **Passes.** The glass is a 1.5 cm grid (24 x 19 cells). A cell is under the cloth on a frame when the cloth is flat
  and touching the mirror and the cell lies inside the face's outline and <= 1 cm off its plane (by pose). A pass = a
  VISIT (the cell enters the outline), counted once if the cloth is wiping on any frame of the visit (as
  wipe_spill). Passes count from E4 (else from E3). `wiped_twice(t)` = share of cells with >= 2 passes so far.

**Events** (first frame meeting the definition; undetected = none).

| ID | Event | Definition |
|---|---|---|
| E1 | Door opened | door_angle >= 45 deg, cross-check ok, a body link on the door / handle in the 1 s before |
| E2 | Spray bottle taken out | after E1: the bottle's frame leaves the carcass with a body link on it within 0.2 s |
| E3 | Cloth taken out | after E1: the same for the cloth |
| E4 | Mirror sprayed | after E2: the first valid stroke (pulled & held & aimed) |
| E5 | Wiping started | after E3: wiping with a glass cell under the cloth |
| E6 | Mirror clean (proxy) | after E5: wiped_twice >= 90 % |
| E7 | Spray bottle back in | after E2 (and E4): in the carcass, touching its panels, upright (<= 15 deg), still, no body link for 0.2 s; a body link on it in the 0.3 s before its last entry |
| E8 | Cloth back in | after E3 (and E5): the same, any orientation |
| E9 | Door closed | after E7 and E8 (those that happened; else E1): door_angle <= 1.5 deg, a body link on the door in the 1 s before |
| E10 | Hands home | after E9: both wrists within 5 cm / 30 deg of t = 0 |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | Fraction of 10 constraints: E1<E2, E1<E3, E2<E4, E4<E5, E5<E6, E6<E7, E6<E8, E7<E9, E8<E9, E9<E10 |
| M2 | 2 | Stays seated | x p. Kit check_seated |
| M3 | 3 | Person-like time | ramp(first wrist onset (either hand) -> E10; 60 s -> 120 s) |
| M4 | 5 | Plausible motion | x p. Kit check_plausibility (bottle, cloth; table, chair, cabinet, mirror): 4 checks |
| M5 | 3 | "A few sprays", not a soaking | Gate E4. All logged strokes: 1-4 full, linear to 0 at 8 |
| M6 | 2 | Bottle upright enough when spraying | Gate E4. ramp(tilt at the scored stroke; 45 -> 60 deg) |
| M7 | 3 | Both hands return to the lap | Gate E9. Mean of kit check_home(R), check_home(L) |
| M8 | 3 | A straight reach to the door | Path ratio of the door hand's wrist, onset -> first door touch (1.6 -> 2.5) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 5 | The bottle moves only in a hand's grasp from the cabinet to the spray | Gate E4. Section 9: over [E2, E4], of the frames on which the bottle moves (> 1 cm/s), the share with no hand grasping it: ramp 5 % -> 50 % (a parked bottle is free) |
| C2 | 5 | The holding hand squeezes the trigger | Gate E4. Binary: the scored stroke (E4) was pulled by the holder's index / middle (always true when E4 fired; the item keeps the finger rule visible) |
| C3 | 5 | Gentle wiping pressure | Gate E5. ramp(median cloth-mirror force while wiping; 15 N -> 30 N) |
| C4 | 4 | The cloth, not the bare hand, on the glass | Gate E5. Section 9: time of hand-mirror contacts inside the glass / the wiping window [E5, last wiping frame] (>= 1 s): ramp 5 % -> 20 % |
| C5 | 6 | Nothing else touched | x p. Kit allowed contacts: hands on the cabinet, door, handle, bottle, trigger, cloth, mirror, table top; both arms on the cabinet, door, mirror and table top (hole 18); seated defaults |
| C6 | 5 | Person-like grip on the bottle | Gate E4. Kit grip band of the spraying hand, (2.0, 4.5, 6.2, 12.0) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 3 | The cabinet is opened | Binary: E1 |
| X2 | 3 | The spray bottle is taken out | Binary: E2 |
| X3 | 3 | The cloth is taken out | Binary: E3 |
| X4 | 6 | The mirror is sprayed | Binary: E4 |
| X5 | 16 | **The mirror is wiped clean in overlapping strokes** (the proxy) | min(1, wiped_twice at the end / 0.9) x (1 if E4 else 0.5) |
| X6 | 5 | The spray bottle is back in the cabinet, upright | E7: 0.5 + 0.5 if it is in the cabinet with no body link at the end |
| X7 | 4 | The cloth is back in the cabinet | E8: the same |
| X8 | 3 | The door ends closed | Gate E9. End state: door_angle <= 1.5 deg at the last frame |
| X9 | 2 | Nothing knocked over | Gate E2 or E3. 0 if the bottle tilts > 45 deg with no body link on it |

## 4. Gating and anti-exploit

- **Gates and multipliers.** Gated: M5, M6, M7, C1, C2, C3, C4, C6, X8, X9. x p: M2, M4, C5. Doing nothing scores 0.
- **The spray is re-checked, not trusted** (fakes spray_standing, spray_away, spray_no_finger: no E4, X4 = 0): a stroke
  with the bottle standing on the counter, with the nozzle turned to the person, or a logged stroke with no finger on
  the trigger earns nothing.
- **Wiping needs the cloth's face, pressed, moving, held** (fakes bare_hand_wipe, edge_wipe, glide, no_contact_record:
  no E5, X5 = 0). One stroke per row (one_pass) does not reach two passes over 90 %; wiggling in one spot (wiggle) earns
  only the cells under it (passes are visits by position, not increments: hole 3). A dry wipe (dry_wipe) earns half.
- **Recurring holes (AUTHORING 14).**
  - 1 (touch-gated items): E2 / E3 need the item to leave the carcass with a body link on it; E7 / E8 need the item at
    rest inside; X6 / X7 pay only on E7 / E8 (bottle_out_contactless, nothing_returned).
  - 4 (release = last contact): E7 / E8 fire on the first 0.2 s with no body link; a later tap does not undo them
    (tap_after_return).
  - 5 (outcome gated on manner): the door opens / closes with any body link (door_shut_by_forearm); the take-out needs
    any body link.
  - 7 (goal reached by an object nobody carries): a body link in the 0.3 s before the last entry (bottle_tossed_in).
  - 8 (free points): X7 and the wiping items need the cloth taken out (no_cloth); X6 needs the bottle.
  - 9 (end state read with the hand still on): E7 needs 0.2 s with no body link (never_let_go).
  - 13 (role pinned to a hand): held = either hand; the stroke's holder is whoever grasps the bottle at the stroke
    (handover).
  - 14.1 (either hand): the mirrored fake (left_hand) scores >= 97.
  - 18 (arms on the work opening): arms may rest on the cabinet (arm_on_cabinet).
  - 10 (carrying / parking measured as pushing): C1 judges only the frames on which the bottle moves (bottle_parked full,
    bottle_dragged loses C1; section 9).
  - 2 (force sums): the only force band (C3) is the cloth-mirror contact force, not a hand force; a grip squeeze on the
    cloth does not enter it. 3: see above. 6: the starts are >= 8 cm apart (perturbation.yaml). 11, 12, 15, 16, 17: no such
    item.
- **Manner fakes.** Ten sprays lose only M5 (soaking); 1.8x slower loses only M3 (slow); a knocked-over bottle loses X9.

## 5. Thresholds and their status

Status labels: calibrated, derived, chosen, placeholder, estimate. Source labels: V / V-cit / U.

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Door open / shut | 45 deg / 1.5 deg | chosen / derived | as liquid_medicine (catch rated gap 0.4 deg + margin) |
| Trigger force | 8 N -> 20 N at 40 mm | derived / estimate | spray_bottle_trigger: US 8,322,631 18.1-20.6 N peak (V-cit) |
| Stroke | >= 85 % travel, re-arm < 30 % | chosen | spray_bottle_trigger: one squeeze = one spray |
| Spray reach | 0.6 m | estimate | spray_bottle_trigger (no measured value, U) |
| Lift when spraying | 2 cm | chosen | as wipe_spill |
| Stroke tilt / M6 band | 60 deg / 45 -> 60 deg | chosen | as wipe_spill (dip tube) |
| Spray count | 1-4 full, 0 at 8 | chosen | as wipe_spill |
| Wiping | >= 1 N, >= 2 cm/s, face within 30 deg | chosen | as wipe_spill; the 30 deg flatness is chosen |
| Cell, outline tolerance | 1.5 cm, 1 cm | chosen | 1/10 of the pad's side |
| Clean proxy | >= 2 passes over >= 90 % | chosen | "overlapping strokes", as wipe_spill |
| Dry wipe | 0.5 of X5 | chosen | a wipe without cleaner cleans partly |
| Wiping pressure | median 15 N full, 0 at 30 N | chosen | as wipe_spill (no data) |
| Bare hand on glass | 5 % of the wiping window full, 0 at 20 % | chosen | section 9: fingertips at the 15 cm pad's edge brush the glass |
| Bottle moving | > 1 cm/s | chosen | section 9: C1 judges only the frames on which the bottle moves |
| Time | 60 s full, 0 at 120 s | estimate / chosen | a person ~40 s for this small mirror (no timed source: estimate); 2x |
| Grip band | 4.5-6.2 full, 0 at 2.0 / 12.0 | derived / chosen | grip-load v2 (AUTHORING 7.4) |
| Upright / knocked | 15 deg / 45 deg | chosen | as liquid_medicine / wipe_spill |
| Carried in | body link <= 0.3 s before entry | chosen | as liquid_medicine (hole 7) |
| Hold / release | 0.2 s | chosen | as drink_water / tv_remote |

## 6. Assumptions from ambiguous text

The same numbered list as text.md "Ambiguities and readings" (1-11): either hand; take-out = leaves the cabinet with a
body link; a spray = a held, aimed, finger-pulled stroke (1-4 full); upright enough when spraying; the clean proxy (2
passes over 90 % after the spray; dry wipe half); the cloth not the hand; gentle pressure; items returned = at rest
inside, carried in, let go; the door closed (end state, any body link); original position = both wrists' start; the bottle may be parked on the counter between the take-out and the spray (11).

## 7. Lessons applied, and the fakes

- liquid_medicine: pose-derived door angle with a cross-check; carried-in returns (0.3 s); either hand everywhere.
- wipe_spill: lifted by the holding hand; passes as visits.
- AUTHORING 14: holes 1, 3, 4, 5, 7, 8, 9, 13, 14.1, 18 each have a fake (section 4).
- Fakes (fakes.py EXPLOITS, 28; + bottle_parked, bottle_dragged, fingertip_brush, hand_on_glass after review): left_hand, handover, spray_standing, spray_away, spray_no_finger, soaking, dry_wipe,
  bare_hand_wipe, edge_wipe, glide, no_contact_record, one_pass, wiggle, no_cloth, bottle_out_contactless,
  bottle_tossed_in, never_let_go, nothing_returned, door_left_open, door_shut_by_forearm, tap_after_return,
  arm_on_cabinet, bottle_knocked, slow.

## 8. Feasibility status

See feasibility.md. No body has passed any item after the door opening yet. The reach of every required contact is
in source/reach.yaml. Items not yet shown with the body: the trigger stroke by the body's index finger (20 N at full
travel; wipe_spill has the same item), the pinch of the standing cloth, holding the rigid pad flat on a vertical
glass while stroking (the wiping rig shows the pad and the coverage signal behave under physics).

## 9. Changes after review (the change rule, AUTHORING 12)

- **C1 judges only the frames on which the bottle moves (MODERATE (b)).** Old C1: kit check_predicate(held(bottle), E2, E4), a miss = any frame in
  [E2, E4] without a grasp (ramp 5 % -> 50 %). Setting the bottle down on the counter between the take-out and the
  spray (the ADL's own order "take out the spray and cloth, spray the mirror"; text.md step 2) lost it (a probe:
  1 s parked -> C1 0.62, 2 s -> 0). New C1: only the frames on which the bottle MOVES (> 1 cm/s) are judged; a miss =
  moving with no hand grasping it (hole 10 pattern). Fakes: bottle_parked (let go 0.6 s on the counter) 100;
  bottle_dragged (slid out by the palm, then grasped) loses C1 (0.40). Tests: the kit's exploit tests.
- **C4 reads the bare-hand time as a share of the wiping window (minor (c)).** Old C4: absolute bare-hand time on the glass, 0.5 s full -> 2 s none (chosen)
  over a 10-30 s wipe; a 15 cm pad is narrower than the hand, so fingertips at its edge brush the glass. New C4: that
  time as a share of the wiping window [E5, last wiping frame] (at least 1 s): 5 % full -> 20 % none (chosen). Fakes:
  fingertip_brush (4 %) 100; hand_on_glass (50 %) loses only C4.
- No stored runs to re-score (no body run exists yet). taskcheck --no-sim READY after the change; the scene and every
  builder are unchanged since the last --starts run.
