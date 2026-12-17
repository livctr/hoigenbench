# Rubric: put produce in the fridge crisper drawer (ADL-078, task produce_to_crisper), pending_physics

2026-11-14. Source row: tasks/adl_library.csv ADL-078 ("Open the fridge door, pull out the crisper
drawer, place the apples and lettuce inside, push the drawer in, and close the door." Success: "Produce in the crisper;
drawer pushed in; fridge door closed."). Text ../text.md, code ../rubric.py, fakes ../fakes.py, tests
tests/test_rubric_produce_to_crisper.py, feasibility.md. Total 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: link poses; objects `fridge_door` (handle frame), `fridge_crisper_l/_r` (lip frames), `lettuce`, `apple1`,
`apple2`; entities `fridge`, `fridge_door` (handle), `fridge_door_leaf`, `fridge_crisper_l` (lip),
`fridge_crisper_l_box`, the right crisper's, the produce, `table`, `floor`; extra/*_q (not trusted), extra/stance_*.
Derived (CHOICE 1): door angle from the handle's rotation; crisper travel q = (lip position - its q = 0 position) .
slide axis; `inside(item)` = the item's lowest point inside the drawer's interior box (constants interior, moved by
q along the axis, 1 cm tolerance below the floor), touching the drawer box (CHOICE 2).

| ID | Event | Definition |
|---|---|---|
| E1 | Door opened | door >= 20 deg (v8, was 45); a body contact when it passed 2 deg |
| E2 | Crisper pulled out | q >= 15 cm; a body contact on the crisper when it moved 1 cm |
| E3 | First item in | after E2: an item inside, released, 0.3 s |
| E4 | All produce in | after E2: every item has been inside, released, 0.3 s |
| E5 | Crisper pushed in | after E4: q <= 1 cm for 0.3 s with every item inside |
| E6 | Door closed | after E5: door <= 1 deg and q <= 1 cm for 0.3 s |
| E7 | Arm hangs again | after E6: R wrist within 10 cm / 45 deg of t = 0, still |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | fraction of E1<E2<E3<=E4<E5<E6<E7 |
| M2 | 8 | Standing and balanced | x p. whole-body block (stance lost 0; else 0.5 + 0.5 ramp(min margin; 20 mm -> 0); feet) |
| M3 | 3 | Person-like time | ramp(onset -> E6; 20 s -> 40 s) |
| M4 | 2 | Direct reach to the handle | ramp(path ratio; 1.6 -> 2.5) |
| M5 | 2 | The arm hangs again | gate E6. ramp(end distance; 10 -> 30 cm), halved > 45 deg |
| M6 | 6 | Plausible motion | x p. as milk_to_fridge M6 |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | Each item lifted in a grasp | fraction of the 3 items ever held lifted (taskkit held_lifted: thumb opposing >= 2 fingers, off its support, either hand; the lettuce also: between the two hands >= 0.2 s, CHOICE 9) |
| C2 | 4 | Person-like grip force | gate E3. band(median grip / load over the held items; 1.0 / 4.5-9.3 / 18.6) |
| C3 | 5 | Door and drawer pulled by their handles | 0.5 each: a hand on the handle (lip) >= 50 % of the opening -> 1; on the part -> 0.5 |
| C4 | 5 | Person-like forces | gate E1. 0.5 ramp(peak on the door; 60 -> 120 N) + 0.5 ramp(peak on the crisper; 30 -> 80 N) |
| C5 | 5 | Only the hands touch things | x p. taskkit allowed contacts: hands with the door, crisper, produce, counter top; feet with the floor |
| C6 | 5 | No leaning | gate E2. ramp(peak body force on counter + cabinet; 30 -> 100 N) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | Door opened | binary E1 |
| X2 | 6 | Crisper pulled out | binary E2 |
| X3 | 15 | **Produce in the crisper** (end) | 15 x fraction of items inside, released, at the last frame; 0 if the stance was lost |
| X4 | 8 | **Drawer pushed in** (end) | gate E2. Binary: q <= 1 cm at the last frame |
| X5 | 6 | **Fridge door closed** (end) | gate E1. Binary: door <= 1 deg at the last frame |
| X6 | 4 | No produce dropped | gate: an item lifted in a grasp. Binary: no item touches the floor |

## 4. Gating and anti-exploit

Doing nothing 0 (x p hygiene, gated manner / end states). Mechanisms re-checked from the poses, each needing a body
contact when it starts to move (`door_opens_by_itself`, `drawer_slides_by_itself`). E4 needs all three items inside
(`an_item_left_out`: X3 = 10 of 15); an item on the drawer's rim is not inside (`left_on_the_rim`); E5 needs every item
still inside when the drawer is shut (`knocked_out_closing`); `dropped_on_the_way` loses X6; `fell` loses M2 and X3;
leaning on the counter loses only C6; slowness only M3 (tests).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Door open | 20 deg (v8; was 45) | derived | geometry: the crisper pulled 22.5 cm clears the lowest door bin from ~10 deg (10 mm margin); the self-closing cam holds the door below ~13 deg (rig). The old 45 came from a rig that tried 0 / 45 / 90 only |
| Door moved / closed | 2 deg / 1 deg, 0.3 s | chosen | as milk_to_fridge |
| Crisper out / moved / shut | 15 cm / 1 cm / 1 cm | chosen | the front half of the 43 cm drawer is reachable (feasibility.md) |
| Item inside | interior box, 1 cm below-floor tolerance, 0.3 s | derived / chosen | builder interior; hold chosen |
| Grip band | 1.0 / 4.5-9.3 / 18.6 | derived / chosen | as milk_to_fridge (H's grip-load v2) |
| Door force / crisper force | 60-120 N / 30-80 N | derived / chosen | gasket ~40 N (rig 48 N); crisper 6.4 N (rig) |
| Support force | 30-100 N | chosen | |
| Time band | 20-40 s | chosen | 7 phases at ~3 s; no timed sequence found (U) |
| Stance, feet, home, contact, LDLJ | whole-body block / drink_water | chosen / placeholder | |

Scene numbers: refrigerator.py; catalog.d/A6.yaml (apple_oblate: USDA medium apple 76 mm / 182 g, shape estimated;
lettuce_small_rigid (task v4): 105 x 105 x 90 mm / 0.18 kg, small butterhead seed catalogs 3-5 in, mass at
lettuce_head_rigid's density (USDA medium head 152 mm / 539 g, V-cit)).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Door opened by the person to >= 45 deg. 2. Crisper >= 15 cm out. 3. Items inside, resting, released; any order /
hand; dropping the last few cm allowed. 4. Drawer within 1 cm of closed with every item inside. 5. Door within 1 deg.
6. Grasp with the thumb opposite; human grip band. 7. Standing, no leaning. 8. Arm hangs again.

## 7. Lessons applied

The taskcheck found the spherical catalog apple rolling off the counter at rest: the scene uses an oblate apple
(documented stand-in) rather than a hidden fix. Each mechanism and placement event has its fake (section 4). X3 is per
item (a cliff on three items would hide progress).

## 8. Feasibility status

No policy has run this task. Every required contact is class A-B (two at the B edge); the door breakaway is the
standing body's open risk (as milk_to_fridge).

**Status pending_physics (2026-11-14):** the gasket breakaway (40-48 N, sudden release) was measured outside the
standing envelope (feasibility.md 2b). The rubric is unchanged; the gasket is not weakened.

## 9. Changes after review (2026-11-14; AUTHORING s.14)

Each change: old rule -> new rule, evidence. Tests: tests/test_rubric_produce_to_crisper.py (24 pass). No stored runs
exist (no policy has run this task), so nothing is re-scored.

- **CHOICE 5 (hole 7, major: toss 98.7, untouched 84.7).** Old: an item counted once it rested released inside the
  drawer for 0.3 s. New: that rest counts as a placement only if the body was touching the item without a break from
  the frame its lowest point entered the drawer's interior until its last touch before the rest, and that last touch
  was <= 8 cm (PLACE_DROP_M, chosen: the text's "last few centimetres"; 5-8 cm) above where the item comes to rest.
  X3 counts only placed items. Fakes: `toss_into_the_drawer` 98.7 -> 76.0 (E4-E6 lost), `toss_then_tap` 76.0 (a
  fingertip tap after the landing does not rescue it), `produce_moves_untouched` 84.7 -> 34.8, `dropped_from_15_cm`
  76.0.
- **CHOICE 6 (moderate: a pile is "out", 79.2).** Old: inside = the lowest point in the interior box AND touching the
  drawer. New: touching the drawer, or touching another item that is itself inside (two levels). Fake
  `pile_in_the_drawer` = the success score (98.7).
- **CHOICE 7 (hole 2, moderate: net 45 N read 125 N).** Old: C4 = peak SUMMED contact-force magnitude on the door /
  crisper. New: peak NET force (vector sum of force x normal over the body's contact records, 0.1 s running mean; whole-body
  block `net_force` / `peak_net`). Door band full <= 72 N (1.5 x the rig's 48 N breakaway, derived), 0 at 144 N (3x,
  chosen); crisper unchanged (30 / 80 N). Fake `squeeze_on_the_handle` (an opposing 20 N pair): nothing lost.
  Limitation: only normal forces are logged (friction is not in the sum) and a squeeze within ONE link's records on one
  entity is not cancelled (records are per link-entity pair and tick).
- **CHOICE 8 (hole 8, minor: 48.8 with no produce).** Old: X4 gated on E2, X5 on E1. New: X4 on E3 (some produce
  placed), X5 on E1 + E3. Fake `nothing_put_in` 48.8 -> 34.8; `pushed_not_carried` (the unused push_items switch) now in
  EXPLOITS.
- **CHOICE 9 (task v3, 2026-11-24; change rule (a) + (b)).** Old: every item
  counts as transferred (C1, the X6 gate) only in a one-hand grasp, thumb opposing >= 2 fingers. New: the lettuce
  (TWO_HAND_ITEMS) also counts when it is off its support with BOTH hands touching it and no other body part, for
  >= 0.2 s. Evidence: the head is the USDA medium head, 152 mm; the hand's largest opposed aperture is 113 mm
  (PinchShape.w_real), and the ClawShape solve puts all five pads on one
  side; the L1 rig lifted it with pads 0.20 m apart, not a hand. The text asks
  only to "place the apples and lettuce inside"; a head of lettuce is commonly carried in two hands. The head is not
  shrunk: no sourced head is <= 105 mm (USDA: small iceberg 324 g ~ 128 mm, butterhead 5 in). C2 reads one-hand
  holds only, so a two-hand lettuce is left out of its median. Apples unchanged. Fakes: `lettuce_hands="two"` keeps
  C1 / X3, `"one"` (one palm) loses the lettuce's third of C1. No stored run lifts an item: nothing to re-score.
- **Starts (major, taskcheck FAIL).** Fixed (min surface gap 1 cm); re-drawn for the new layout below
  (h4 / h5 redrawn with default_rng(2078)); every start's minimum surface gap >= 10 mm (computed, ellipsoid radii).
- **Layout (IK reach check, feasibility.md 1).** Feet 8 cm back (heels (0.20, -0.36)); lettuce (0.12, 0.10), apple1
  (0.24, 0.20), apple2 (0.32, 0.13): the original stance put the door handle 0.19 m in front of the ankles (out of IK
  reach) and apple1 / the lettuce failed the wrap IK by 12-26 mm; an intermediate spot (0.36, 0.08) let apple2 roll
  off the counter's right edge at +3 cm (taskcheck --starts), and apples at y <= 0.08 fail the IK.
- **E1's 48 N (moderate (a)).** Unchanged: the gasket stays at its sourced value and the task stays pending_physics
  until the balance controller holds the breakaway with its release; no rubric change for it.
- **Task v4 (2026-12-02; scene mod, no rubric number changed).** The lettuce is
  now a small head (catalog lettuce_small_rigid, 105 x 105 x 90 mm, 0.18 kg, same counter spot; was 152 mm / 0.54 kg):
  the two-hand set-down over the left crisper was measured unreachable from the official stance (L hand 90-131 mm
  short). This supersedes CHOICE 9's "the head is not shrunk"; CHOICE 9's two-hand credit stays. Episode 60 -> 72 s
  (M3 still ramps onset -> E6 over 20 -> 40 s). C2 reads each item's mass from log.constants (0.18 kg now). Fakes: null
  log 72 s, pile height 0.09 m, two-hand touch points on the new head's equator. rubric.py untouched (its CHOICE 9
  comment still names the 152 mm head).

- **Task v8 (2026-12-04).** E1 door >= 45 -> 20 deg (DOOR_OPEN_DEG). Blocker: at 48 deg the open leaf's outer face and bar are 0.23-0.36 m behind the R shoulder's frontal plane (shoulder 0.86-0.95 m from the hinge, polar 8-24 deg); every door close from there failed the motion bar (a run: trunk 73 deg/s, pron -83, sh ext -55.8) or plan time (4 approaches). Geometry: the crisper pulled 22.5 cm clears leaf + bin0 from 10 deg; at 20-30 deg the bar stays 0.32-0.39 m from the shoulder, at the frontal plane. Sim: open to 30 deg, close by the plan's door-frame path: trunk <= 37 deg/s, arm-trunk <= 30.5 N, no forearm / shoulder-extension flag. Nothing else changed (scene, other items). Fakes open to 60 deg: unchanged.
