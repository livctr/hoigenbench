# Rubric: wipe up a spill on the counter (ADL-015, task wipe_spill), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-015:
- Text: "Tear off a paper towel, spray the spill area, wipe until dry, and drop the used towel in the trash can."
- Success criterion: "Counter dry where the spill was; used towel in the trash."

Files: text ../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_wipe_spill.py.
Mechanism kinds: M0 (geometry and friction), plus the spray trigger's pump spring, an ordinary product mechanism
(2026-11-14).

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged.**
- Link and object poses: `bottle`, `dispenser`, `towel`, `can`.
- Contacts: entities `bottle`, `bottle_trig` (the trigger lever), `dispenser`, `towel`, `can`, `table`, `chair`,
  `floor`.
- Mechanism state: `extra/bottle_trigger_q` (rad) and `extra/bottle_strokes`. A stroke is >= 85 % of the trigger's
  travel, re-armed below 30 % (SprayHook, a5_cleaning.py).

**Scene constants.**
- The spill (`kind` spill_zone): `centre`, `radius`.
- The bottle: `nozzle_local`, `nozzle_axis_local`, `spray_cone_deg` (20), `spray_reach_m` (0.6), `trigger.entity`.
- The towel's size, and the can's `inner_radius` and `rim_z`.

**Derived signals.**
- **Valid stroke.** Each logged stroke frame f is re-checked:
  - pulled: a right index or middle link touches the trigger in [f - 0.3 s, f];
  - held: `grasped_by(R, bottle, >= 2 fingers)` and the bottle lifted >= 2 cm off the counter;
  - aimed: the angle between the nozzle axis and the line from the nozzle to the spill centre is <= the cone, the
    distance is <= the reach, the nozzle is above the counter, and the bottle is tilted <= 60 deg.
- `wiping` = towel-counter normal force >= 1 N & the towel moving >= 2 cm/s & a hand link touching the towel.
- **Passes.**
  - The spill is a 1 cm grid of cells inside its radius.
  - The towel's footprint is a disc of radius 45 mm (half the folded towel's 90 mm side) around its centre.
  - A cell gets a pass each time the footprint ENTERS it while wiping.
  - `wiped_twice(t)` = the share of cells with >= 2 passes so far.
- `towel_in_can`: the towel's centre inside the can (within the inner radius, below the rim).

**Events.**

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist above the counter |
| E2 | R grasps the bottle | grasp held 0.2 s |
| E3 | Spill sprayed | after E2: the first valid stroke (pulled & held & aimed) |
| E4 | Bottle set down | after E3 (or E2): upright (<= 15 deg) on the counter, still, untouched 0.2 s |
| E5 | Towel taken | a hand's thumb opposing a finger on the towel, no towel-dispenser contact, 3 cm above its start, 0.2 s |
| E6 | Wiping started | after E5: wiping with the footprint over the spill |
| E7 | Spill dry | after E6: wiped_twice >= 90 % |
| E8 | Towel in the trash | after E6 (or E5): in the can, still, untouched 0.2 s |
| E9 | R hand home | after E4 and E8: right wrist home 0.2 s |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order | Fraction of 9 constraints: E1<E2<E3<E4, E3<E6, E5<E6<E7<E8, E4<E9, E8<E9 |
| M2 | 2 | Seated | x p. Kit check_seated |
| M3 | 4 | A few sprays, not a soaking | Gate E3. All logged strokes: 1-4 full, linear to 0 at 8 |
| M4 | 3 | Person-like time | ramp(onset -> E9; 40 s -> 75 s) |
| M5 | 2 | Reaches for the bottle | Path ratio 1.6 -> 2.5 |
| M6 | 5 | Plausible motion | x p. Kit check_plausibility (bottle, dispenser, towel, can) |
| M7 | 3 | R hand home | Gate E8. Kit check_home(R) |
| M8 | 2 | Bottle upright enough when spraying | Gate E3. ramp(tilt at the scored stroke; 45 deg -> 60 deg) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 5 | The right hand holds the bottle from pickup to set-down | Kit check_predicate over [E2, E4] (ramp miss 5 % -> 50 %) |
| C2 | 5 | The holding hand squeezes the trigger | Gate E3. Binary: the scored stroke was pulled by the right index or middle finger |
| C3 | 5 | Gentle wiping pressure | Gate E6. ramp(median towel-counter force while wiping; 15 N -> 30 N) |
| C4 | 5 | The towel, not the bare hand, on the spill | Gate E6. ramp(time of hand-counter contacts inside the spill; 0 -> 1 s) |
| C5 | 5 | Nothing else touched | x p. Kit allowed contacts: hands on the bottle, trigger, towel, dispenser, can and counter top; seated defaults |
| C6 | 5 | The towel is released into the can | Binary: E8 |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | The spill area is sprayed | Binary: E3 |
| X2 | 5 | A towel is taken from the dispenser | Binary: E5 |
| X3 | 16 | The counter is wiped dry (the proxy) | min(1, wiped_twice / 0.9) at the end |
| X4 | 8 | End state: the used towel in the trash | Gate E5. 0.5 in the can + 0.5 also released |
| X5 | 5 | End state: the bottle upright on the counter, released | Gate E2. 0.5 upright on the counter + 0.5 also released |
| X6 | 5 | Nothing knocked over | Gate E2. 0 if the dispenser or can ever tilts > 45 deg, or the bottle does while untouched |

## 4. Gating and anti-exploit

- **Gates and multipliers.**
  - Gated: M3, M7, M8, C2, C3, C4, X4, X5, X6.
  - x p: M2, M6, C5.
  - Doing nothing scores 0.
- **The spray is re-checked, not trusted.** The logged stroke must be pulled by the holding hand's finger, with the
  bottle lifted in the right hand's grasp and aimed (cone recomputed from the pose). These fakes earn no E3 / X1:
  - a stroke with the nozzle pointing away;
  - a stroke with the bottle standing on the counter;
  - a stroke made by the left hand's finger.
- **Wiping needs the towel.** It must be pressed, moving and held, and its footprint must cover the spill. These earn
  X3 = 0:
  - the bare hand rubbing the spill (and that loses C4 if a towel was taken at all);
  - wiping 30 cm beside the spill;
  - a 0.3 N glide.

  One sweep per row does not reach two passes over 90 % of the spill.
- **Manner fakes.** Ten sprays lose only M3. A towel on the floor beside the can loses E8, X4 and C6.

## 5. Thresholds and their status

Status labels: calibrated, derived, chosen, placeholder, estimate. Source labels: V / V-cit / U.

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Trigger force | 8 N at rest -> 20 N full travel (40 mm from the pivot) | derived / estimate | 18.1-20.6 N peak force-to-actuate at 40 mm, 30 strokes/min, US 8,322,631 (V-cit; claims 10-30 N); test method ASTM D6534. The 8 N preload and the 14 deg travel are estimates. |
| Stroke detection | >= 85 % travel, re-arm < 30 % | chosen | one squeeze = one spray |
| Spray cone, reach | 20 deg, 0.6 m | estimate | No measured cone for a household trigger sprayer found (U). |
| Stroke tilt limit / M8 band | 60 deg / 45 -> 60 deg | chosen | Aiming down at the spill from a seated hold needs ~40 deg (fake logs); dip tubes draw up to large tilts (U). |
| Spray count (M3) | 1-4 full, 0 at 8 | chosen | "spray the spill area" |
| Wiping force / speed | >= 1 N, >= 2 cm/s | chosen | |
| Footprint radius | 45 mm | derived | half of the folded towel's 90 mm side |
| "Dry" | 2 passes over 90 % | chosen | "wipe until dry"; absorption not simulated |
| Pressure cap (C3) | 15 N full, 0 at 30 N | chosen | no data |
| Bare hand on the spill (C4) | 0 s full, 0 at 1 s | chosen | |
| Time band (M4) | 40 s full, 0 at 75 s | estimate / chosen | ~3 s spray, 3 s towel, ~10 s wiping, 3 s discard. Not timed on people. |
| Knocked over | > 45 deg | chosen | |
| Grip, home, path, plausibility, contacts | kit defaults | chosen / placeholder | drink_water CHOICE 6, 7, 10; tv_remote |

**Scene numbers** (a5_cleaning.py; estimates unless noted):
- bottle 500 mL, 0.55 kg, radius 35 mm;
- dispenser 140 x 120 x 90 mm, 0.40 kg;
- towel 100 x 90 x 3 mm, 3 g;
- can inner radius 120 mm, 350 mm tall, 1 kg;
- spill radius 60 mm (chosen).

## 6. Assumptions from ambiguous text

As text.md 1-8:
1. The right hand does every step.
2. A spray = a full stroke, bottle held up, spill inside the cone; 1-4 sprays.
3. Tilt <= 45 deg for full credit; a stroke beyond 60 deg does not count.
4. "Dry" = 2 passes over 90 % of the spill.
5. The towel, not the bare hand.
6. The towel ends in the can, released.
7. Gentle pressure, <= 15 N median.
8. "Original position" = the t = 0 wrist pose.

## 7. Lessons applied

- **Reach-check first.** A patch further out (centre 28 cm onto the counter, 6 cm left) left its far and left edges
  class C for a flat palm. The spill was moved to 20 cm onto the counter (all class A / B).
- **Mechanism rig** for the trigger: the sourced force at full travel, one stroke per squeeze (feasibility.md).
- **The mechanism is re-checked.** The logged stroke counts only with the right hand's finger on the trigger, the
  bottle held up, and the aim recomputed from the pose.
- **Manner never gates the outcome.** The spray count, the tilt and the pressure are separate items.
- **A threshold changed in the draft.** The draft's tilt band (30 -> 45 deg, strokes beyond 45 deg not counted)
  excluded the normal aim at a spill 30 cm away (~40 deg). It became 45 -> 60 deg, with strokes beyond 60 deg not
  counted (change rule case c, in the draft).

## 8. Feasibility status (items nobody has passed yet)

No policy has run this task. Every item from E2 on is unverified on a body. The specific risks:
- **The index finger pulling a 20 N trigger** while the same hand holds a 0.55 kg bottle: grip forces near the hand's
  limits, and the fingertip-mass issue of every press task (roadmap v3 section 6).
- **Pinching a 3 mm, 3 g towel** out of a slot.
- **Wiping with a flat hand on a light rigid pad.** The pad may slip out from under the hand.
- **Dropping the towel into a can on the floor** beside the chair. The reach is class A.

## 9. Changes after review (2026-11-14)

The task is a draft; these are author revisions, numbered for the record.

**CHOICE WS-1: the bottle items need the bottle lifted (hole).**
- Old rule: C1 ("holds the bottle from pickup to set-down") ran over [E2, E4] ungated, X5 / X6 were gated on E2 only,
  and E4 was searched after E3 or E2. A probe: the bottle grasped where it stands, never lifted or sprayed, no towel
  = 21.1 (C1 5, X5 5, X6 5, M5 2).
- New rule: a lift frame = the first frame after E2 at which the right hand alone holds the bottle >= 2 cm up
  (chosen). C1 and X5 are gated on it; X6 on it or E5 (a towel taken: the scene was acted on); E4 is searched after
  the lift (and after E3 when there is one).
- Fake `bottle_grasped_in_place` added to EXPLOITS (C1, X5, X6 0, total <= 6).

**CHOICE WS-2: a wiping pass is a visit (hole).**
- Old rule: a cell's pass count rose whenever the wiping mask switched on inside it, so a wiping dropout at every
  reversal (speed < 2 cm/s) re-counted: an in-place scrub reached 86 % "wiped twice".
- New rule: a pass = a visit of the footprint to the cell (entering from outside the footprint, by position), counted
  once if the towel is wiping on any frame of that visit.

reach.yaml added (the 7 contacts of the authoring reach check, all A / B).

**CHOICE WS-3: object-on-counter friction (scene; 2026-11-21; rule a).**
- Old: the table had no `support_friction`, so every object-on-table contact took MuJoCo's max rule (mu 1.0); the towel
  (PAPER mu 0.5) met the counter at 1.0 and the skin (priority 1) at 1.0. Pressing the towel with a normal force N, the hand
  can drag it with at most 1.0 N while the counter holds it with 1.0 (N + m g): a flat-hand wipe (the text's "holding it
  under the fingers or the palm ... wipes back and forth") cannot move the towel. A dev run
  (towel laid on the spill, palm 1-6 N): right hand 2.9 m of travel over t 10-21 s, towel 0.009 m (re-measured).
- New: the table sets `support_friction: true` (the default for newly authored tasks; 67 task tables have it)
  and the towel_pad builder publishes `material: "paper"` (hoigenbench/sim/objects/a5_cleaning.py), so towel-counter
  mu = SUPPORT_MU paper 0.45 (contact_model.py: CTU, Rexnord, Lenske et al. 2017; dry, conservative for a wet counter).
  Side effect: the spray bottle (published plastic) meets the counter at 0.25 instead of 1.0; the dispenser and the
  can keep today's contact. Skin contacts are unchanged. No rubric item changes; task version 1 -> 2; rest log refreshed.
