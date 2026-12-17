# Rubric: open a lever-handle door (ADL-007, task open_lever_door), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-007 ("Push the lever handle down to retract the
latch, push or pull the door open to about 90 degrees, then release the handle." Success: "Door open at least 80
degrees; handle back in its resting position."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests:
tests/test_rubric_open_lever_door.py. Feasibility: feasibility.md.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the default split).

## 0. Primitives

**Logged**: link poses; object poses `door` (the leaf frame: origin on the hinge axis, its rotation about the hinge
axis is the opening angle) and `door_lever` (the push-side lever grip); contact records (entities `door`,
`door_lever`, `door_frame` (jambs, head, walls), `floor`); extra/door_q, extra/door_lever_q (mechanism, not trusted),
extra/stance_* (the standing body: margin, lost, loads, COM, COP).

**Scene constants** (room_door.py): hinge axis and pivot, lever axis, latch release angle (26.8 deg, geometry), stop
angle (95 deg).

**Derived signals**
- `door_ang(t)`: the leaf's rotation about the hinge axis relative to t = 0, from its logged pose (CHOICE 1).
- `lever_ang(t)`: the lever grip's rotation in the leaf frame about the spindle, from the logged poses (CHOICE 1).
- `body_on(X)`: any body link in cleaned contact (> 0.5 N) with X.
- Stance (the standing whole-body block): `lost` (extra/stance_lost or a StanceLost error), `margin` (extra/stance_margin:
  the extrapolated COM's distance inside the functional base of support), the feet's drift.

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | Hand on the lever | a hand link touches the lever >= 0.2 s |
| E2 | Lever pressed down | lever_ang >= release - 2 deg, a body link touching the lever |
| E3 | Door unlatched | after E2 the door passes 5 deg, and when it first moved 1 deg the lever was at the release angle (re-check) |
| E4 | Door open 80 deg | after E3 door_ang >= 80 deg, with a body contact on the door or lever between E3 - 1 s and 45 deg |
| E5 | Lever released | after E3: no body contact with the lever and lever_ang <= 5 deg, >= 0.2 s |
| E6 | Door at rest, open | after E4: door_ang >= 80 deg and |speed| <= 5 deg/s for 0.5 s |
| E7 | Arm hangs again | after E5 and E6: R wrist within 10 cm / 45 deg of t = 0, still |

Progress p = detected / 7.

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | fraction of E1<E2, E2<E3, E3<E4, E3<E5, E4<E6, E5<E7, E6<E7 |
| M2 | 8 | Stays standing and balanced, no step, no fall | x p. 0 if the stance is lost; else 0.5 + 0.5 ramp(min margin; 20 mm -> 0), halved if a foot drifts > 3 cm |
| M3 | 3 | Person-like time | ramp(onset -> E6; 8 s -> 16 s) |
| M4 | 2 | The hand reaches to the lever | ramp(path / straight line, onset -> E1; 1.6 -> 2.5) |
| M5 | 2 | The arm hangs again | gate E5. ramp(end distance of the R wrist from t = 0; 10 -> 30 cm), halved if > 45 deg |
| M6 | 6 | Plausible human motion | x p. 5 checks: joint limits +2 deg, penetration <= 5 mm into door / lever / frame / floor, self-penetration <= 5 mm, wrists <= 2 m/s and pelvis <= 0.5 m/s, reach LDLJ >= -9 (placeholder) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | "Push the lever handle down" with the right hand, held until unlatched | 0.5: at E2 only right-hand links on the lever (another hand alone 0.5 of it, other body parts 0); 0.5: ramp(right hand on the lever over [E2, E3]; 90 % -> 50 %) |
| C2 | 5 | Person-like lever force | gate E1. ramp(peak hand force on the lever, E1..E5; 25 N -> 60 N) |
| C3 | 6 | The door is pushed open with the hand(s) | after E3 (to E4, or E3 + 4 s): hands push it and nothing else of the body -> 1; hands plus another link -> 0.5; no hand -> 0 |
| C4 | 5 | Person-like push force (no shove) | gate E3. ramp(peak body force on the leaf after E3; 30 N -> 100 N) |
| C5 | 5 | Only the hands touch the door; nothing else is touched or leaned on | x p. Allowed: hand links with the door and lever, feet with the floor. ramp(violation time; 0.1 -> 1.5 s) |
| C6 | 3 | The hands let go of the door and the lever | gate E5. Binary: no body contact with them in the last 1 s |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 8 | The latch is released with the lever | binary: E3 detected (the door moved only with the lever at its release angle) |
| X2 | 17 | **Door open at least 80 degrees** (success) | binary: E4 detected, door_ang >= 80 deg at the last frame, stance never lost |
| X3 | 8 | **Handle back in its resting position** | gate X1. Binary at the end: lever_ang <= 3 deg and untouched for 0.5 s |
| X4 | 6 | The door comes to rest open without slamming | gate X1. 0.5: E6; 0.5: ramp(peak door speed after E3; 1.5 -> 3 rad/s) |
| X5 | 6 | One continuous push | gate X1. Binary: from E3 to E4 the door never swings back > 10 deg and no new push after the body was off the door > 0.3 s |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test): hygiene items x p; M5, C2, C4, C6, X3-X5 gated on events doing nothing cannot fire.
- **The mechanism is re-checked** (CHOICE 1): both angles come from the logged poses; a door that moves 1 deg without
  the lever at its release angle never fires E3, so X1 / X2 are 0 (fakes `door_without_lever`, `mechanism_log_faked`:
  the logged door_q says open, the poses never moved).
- **E4 needs the body**: a body contact on the door or lever between E3 - 1 s and 45 deg, so a door that swings open by
  itself does not count.
- **Manner never gates** (CHOICE 2): elbow on the lever, the left hand, a shoulder push still open the door (X1 / X2
  kept) and lose only manner items (C1, C3, C5 ...; tests).
- **The end state is checked at the end**: a door that swings back (`closed_again`) loses X2; a lever still held
  (`never_released`) loses X3, C6, M5; a fall (`fell`, StanceLost) loses M2 and X2.
- Slamming loses C4 and half of X4 but keeps X2 (test); bracing on the frame loses only C5 (test); slowness loses only
  M3 (test).

## 5. Thresholds and their status

Labels: calibrated / derived / chosen / placeholder; sources V (opened), V-cit, U (unverified).

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Success angle | 80 deg | derived | the row's criterion |
| Latch release | 26.8 deg (geometry), re-check -2 deg | derived / chosen | room_door.py geometry; 60 Hz log tolerance |
| Lever travel, torque | 40 deg; 0.5-1.0 N m | V / estimate | EN 1906:2012 3.28 note 1 (V); K's estimates below EN 1906's 1.5 N m ceiling |
| Lever force band | full <= 25 N, 0 at 60 N | derived / chosen | 0.5-1.0 N m at a 45-120 mm grip radius = 4-23 N |
| Push force band | full <= 30 N, 0 at 100 N | derived / chosen | the door rig: 10 N for 0.3 s opens it to the stop; interior-door code ceiling 22.2 N (ADA 2010 404.2.9, V-cit) is for people with limitations, not a healthy adult's push |
| Slam speed | full <= 1.5, 0 at 3 rad/s | chosen | the rig's 10-15 N pushes give 0.8-1.3 rad/s |
| Time band | full <= 8 s, 0 at 16 s | chosen | no timed door-opening sequence found (U); reach ~1 s + press ~0.5 s + push ~1 s + swing 2-3 s |
| Stance margin | full >= 20 mm, 0 at 0 | chosen | the body's monitor declares the stance lost at the functional-base edge (King 1994, Holbein & Redfern 1997, abstracts; derived) |
| Feet drift | 3 cm | chosen | a static stance; more = a foot slid or lifted |
| Lever at rest, released | 3 deg, 5 deg | chosen | |
| At rest | 5 deg/s for 0.5 s | chosen | |
| Continuity | 10 deg swing-back, 0.3 s gap | chosen | |
| Home | 10 cm, 45 deg | chosen | standing arms hang loosely; wider than drink_water's seated 5 cm / 30 deg |
| Contact thresholds, LDLJ, path ratio | as drink_water | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

Scene numbers: room_door.py docstring (slab size and mass from product listings, A; lever Hafele / EN 1906 / TUV, V;
hinge friction derived, estimate; latch throw and friction, estimate; stop 95 deg, chosen).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. "Push the lever handle down": lever to the release angle by the body; right hand = manner.
2. "Open to about 90 degrees": >= 80 deg reached after a push and still at the end; the door may swing on.
3. "Then release the handle": lever back within 3 deg, untouched.
4. Which part pushes the door: a hand expected (C3); others still open it.
5. One push: a second push keeps the outcome, loses X5.
6. Balance: standing, feet planted, stance kept, no leaning on the frame / wall.
7. Without slamming: peak door speed.
8. "The arm hangs again": 10 cm / 45 deg of the start.

## 7. Lessons applied and the fakes

- Feasibility before items: reach screen + door rig (feasibility.md). The 90-deg follow-through is impossible for a
  static stance, so the text was adapted (push and swing) before any item was written.
- Every event gated on its action; fakes in ../fakes.py EXPLOITS (door without the lever, faked mechanism log, never
  released, partial 60 deg, closed again, fell) plus manner fakes (elbow, left hand, shoulder push, slam, bracing, slow,
  no return, lever only 20 deg, second push from a stall).
- Chains chosen: X2 is the cliff (success); X3-X5 hang on X1; the manner items score whenever their action happened.

## 8. Feasibility status

No policy has run this task. The pressed lever is class A-B for the static stance, the push face A; the swing-on is
shown by the rig (10 N x 0.3 s). Not shown: that the stance holds the needed push, and the full chain.

## 9. Changes after review (2026-11-14; AUTHORING s.14 hole 2)

Tests: tests/test_rubric_open_lever_door.py pass. No stored runs to re-score.

- **CHOICE 5 (rule (c): C2's window included the push routed through the lever; C4 read the leaf only).** C2 =
  peak NET hand force on the lever over [E1, E3] (the press, until the door unlatches); C4 = peak NET body force on the
  leaf AND the lever after E3 (the push, wherever it is applied). Both on a 0.1 s running mean; bands unchanged. Fakes:
  `shove_through_the_lever` (a 120 N push through the lever after unlatching) loses only C4; `squeeze_on_the_lever`
  (an opposing 20 N pair) loses nothing. test_manner_shoulder_push now allows a C4 loss (the chest's 20 N and the
  hand's 12 N on the lever add up to 32 N net: 0.14 pt).
- **Reach: the standing IK reach check (feasibility.md 1):** the lever at rest, pressed, and held pressed to door 10 deg is
  class A; door 15 deg B; the push face at 1.20 m class A to 25 deg (B at the leaf's edge, 25 deg).
