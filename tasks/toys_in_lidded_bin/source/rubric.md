# Rubric: put toys into a lidded toy bin (ADL-073, task toys_in_lidded_bin) - DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-073 ("Lift the bin lid, put each toy inside, and
close the lid." Success: "All toys in the bin; lid closed."). Seated variant (tasks/adl_triage.csv;
ADL-073). Text: ../text.md. Code: ../rubric.py (carry analysis from
set_place_setting). Fakes: ../fakes.py. Tests: tests/test_rubric_toys_in_lidded_bin.py. Feasibility: feasibility.md.
Builder: hoigenbench/sim/objects/lidded_box.py; rig: feasibility.md section 2.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged**: link poses, object poses (`toy_box` = the lid's frame on the hinge axis, `plush`, `block_a`, `block_b`),
contact records (entities `toy_box` = the lid, `toy_box_box` = the box, the toys, table, chair, floor),
`extra/toy_box_q` (the hinge angle, rad; compared, not trusted).

**Scene constants**: the box's pose, outer size, interior (centre, half sizes: the open volume above the floor, below the
rim), rim height, the lid's size and front tab (lidded_box.py); per toy its catalog name (toy_plush_rigid,
toy_block) and aabb. The two blocks are told apart by their start x (block_a = the left one).

**Derived signals**
- `lid_q`: the angle between the lid's z axis (from its logged pose) and the box's z axis (CHOICE 1).
- `hand_on_lid`: a hand link touches the lid (> 0.5 N, cleaned).
- `inside(toy)`: the toy's aabb centre inside the interior box.
- Carry analysis per toy as set_place_setting (held_by, supported [table, chair, floor, box, lid, the other toys],
  carried, stops, pickup grasp, hold / support fractions).
- Release (per toy put in): the last body contact before the put-in event; the toy's base height over the rim then;
  its speed over the 3 frames before it touched down in the box; *dropped* = let go before touchdown with its base
  > 3 cm above the rim (CHOICE 2).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the table top |
| E2 | Lid opened | the first upward crossing of lid_q >= 60 deg with a hand on the lid in the second before |
| E3 / E5 / E7 | Plush / left block / right block lifted | carried (one hand, >= 2 links, touching nothing else) >= 0.2 s |
| E4 / E6 / E8 | ... put in | after its lift: resting still inside the box, no body contact, >= 0.2 s |
| E9 | Lid closed | after E2 and the last put-in: a downward crossing to lid_q < 3 deg held >= 0.2 s, a hand on the lid in the second before |
| E10 | Hands home | after the last of E2, the put-ins and E9: both wrists within 5 cm and 30 deg of t = 0, still |

Progress p = detected / 10.

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 4 | Lid opened before the toys go in, closed after; each toy picked up before it is put in | Fraction of 9 constraints: E1<E2; E2 < each put-in (3); each lift < its put-in (3); every put-in < E9; E9 < E10. |
| M2 | 2 | Stays seated | x p. As drink_water M2. |
| M3 | 4 | Person-like time | Gate in the check: E9 and E10. ramp(onset -> E10; 27.5 s -> 55 s). |
| M4 | 5 | Each toy carried in one smooth movement (no stop-go) | Per toy (1/3 each): 0 intermediate stops -> 1, one -> 0.5, more -> 0. |
| M5 | 2 | Reaches directly | ramp(path ratio of the first reach to the lid or a toy; 1.6 -> 2.5). |
| M6 | 4 | Plausible human motion | x p. As tv_remote M7 (penetration also into the box and the lid). |
| M7 | 4 | "Both hands return to their original position" | Gate: E2 or a put-in. Mean of ramp(end wrist distance; 5 -> 20 cm), halved over 30 deg. |

## 2. Contact (30 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| C1 | 6 | Each toy carried in the hand to the box | Per toy 2: put in, held >= 98 % and supported <= 1 % of the carry. |
| C2 | 6 | Grasped with the thumb opposing the fingers ("the plush toy in the whole hand, a block between the thumb and fingertips") | Per toy 2: at the lift, the lifting hand's thumb and >= 1 long finger touch it. |
| C3 | 4 | The lid lifted "by its front lip" | Binary: while the lid first opens from 2 to 30 deg (and 0.3 s before), a hand's contact point on the lid lies within 4 cm of its front edge (the tab included). |
| C4 | 4 | The lid closed "gently" | ramp(lid angular speed as it comes down below 5 deg before E9; 3 -> 8 rad/s). |
| C5 | 4 | Each toy "lowered into" the box, not thrown | Per toy 4/3: ramp(toy speed at its touchdown in the box; 0.5 -> 1.5 m/s). |
| C6 | 6 | Only the hands touch the toys and the lid; nothing else touched | x p. Allowed: either hand with the toys, lid, box and the table top; forearms with the box and the table top; pelvis / legs with the chair and floor; torso with the chair. ramp(T_v; 0.1 -> 1.5 s). |

## 3. Manipulation (45 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| X1 | 6 | "Lift the bin lid" | Binary: E2 detected (a hand opened it to >= 60 deg). |
| X2 / X3 / X4 | 8 each | "Put each toy inside" (plush, left block, right block) | Gate: the toy's lift. At the end the toy rests inside the box (inside, touching a support, no body contact) and was put in after a lift; dropped in (CHOICE 2) = half. |
| X5 | 8 | "Close the lid" | Gate: E2. Binary: at the end lid_q < 3 deg, E9 detected (closed by a hand after the last toy went in), and the logged hinge angle agrees with the pose within 3 deg. |
| X6 | 7 | "All toys in the bin; lid closed" (the row's success criterion) | Gate: E2 and every lift. Binary: X2-X4 full, X5 passes, no hand on a toy or the lid at the end. |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test): hygiene x p; M7, X2-X6 gated; X1 needs a hand opening.
- **The lid state is recomputed from the lid's pose**, and E2 / E9 need a hand on the lid in the second before the
  crossing: a lid that opens with no hand on it (lid_opens_without_hand) earns no X1 / X5 / X6 / C3; a logged angle
  that reads closed while the lid stays open (q_tampered) earns no X5 / X6. The lid holds its position (friction lid
  support), so it cannot fall shut by itself.
- **Put in = lowered in by hand**: a toy pushed along the table never lifts (push_blocks); dropped from 15 cm above
  the rim (drop_plush) or thrown in from 30 cm away (throw_block) keeps half its item and loses C5 (and C1 for the
  throw); a toy left out (leave_block) loses its item and X6.
- Opening only 40 deg (lid_barely_open) is not "lifting the lid" (E2: 60 deg, derived from the plush toy's height).
- Manner never gates outcomes: lid_slammed loses only C4, lid_by_hinge_side only C3, stop_go only M4, no_thumb only
  C2, slow only M3.
- Either hand, any toy order, lid opened fully: free (tests).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Lid open | >= 60 deg | derived | the plush toy is 10 cm high at its flattest; a 25 cm lid open 60 deg leaves 0.25 sin 60 = 22 cm over the rim |
| Lid closed | < 3 deg | chosen | |
| Hand before the crossing | 1 s | chosen | |
| Logged / pose angle agreement | 3 deg | chosen | |
| Front lip | contact within 4 cm of the front edge | chosen | the tab is 15 mm deep (lidded_box.py) |
| Gentle closing | full <= 3 rad/s, 0 at 8 rad/s | chosen | a lid released at 45 deg falls shut at ~9 rad/s in the fake (no human data) |
| Lowered in | full <= 0.5 m/s, 0 at 1.5 m/s at touchdown | chosen | a drop from 15 cm above a 20 cm rim lands at ~2.6 m/s |
| Dropped in | base > 3 cm above the rim at release; half credit | chosen | |
| Stop | < 2 cm/s for >= 0.2 s outside the final 3 cm | chosen | as set_place_setting |
| Carry fractions | 1 % / 98 % | chosen | as tv_remote X2 |
| Time band | full <= 27.5 s, 0 at 55 s | derived / chosen | three pick-carry-place cycles at <= 7.5 s (Alt Murphy et al. 2006, Table 2, V as cited by tv_remote: 6.84 +- 1.00 s) + two lid movements at <= 2.5 s (chosen); 0 at twice (chosen) |
| Held / lifted / put-in durations | 0.2 s | chosen | as drink_water / tv_remote |
| Path ratio, LDLJ, home, seated | as drink_water | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

Scene numbers: lidded_box.py docstring (box 0.40 x 0.25 x 0.20 m from the seated draft, chosen; lid 0.27 kg derived; lid
support friction 0.44 N m derived; stop 95 deg chosen), catalog (YCB blocks 26 mm, 10.8 g: Calli et al. 2015 Table II,
V; plush stand-in 160 x 120 x 100 mm, 0.10 kg: estimates in catalog.d/A1.yaml).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Either hand for the lid and any toy. 2. Lid open before the first toy goes in, closed after the last; toys in any
order. 3. "Lift the bin lid": >= 60 deg; fully open (95 deg) is fine. 4. "Put each toy inside": lowered in a grasp and
let go inside (base <= 3 cm above the rim); dropped higher or thrown = half; pushed in = not counted; at the end it
rests inside below the rim. 5. "Close the lid": < 3 deg at the end, by a hand; gently (< 3 rad/s full credit).
6. The box is static; toys not yet put away are not knocked off. 7. "Original position": each wrist's t = 0 pose.

## 7. Lessons applied

Feasibility first (every required contact class A, the lid closing included; a rig for the lid mechanism); the
mechanism re-checked from the pose and tied to the hand that names it (as tv_remote's E6); 14 fakes in fakes.py
EXPLOITS plus do-nothing 0, ideal 100 and three permissive variants (right hand does all, any order, lid fully open);
per-toy outcome items so one failed toy does not erase the others; manner per toy; 8 + 8 perturbed starts.

## 8. Feasibility status (items nobody can pass yet)

- Kinematics: all required contacts class A (feasibility.md); the plush toy is reachable with the LEFT hand only
  (the right hand across the midline is class D at its wrist margin), as the text describes.
- Mechanism: the lid rig passes (holds 5-94 deg, opens at 3.1 N at the tab, stops at 95 deg, closes under a 3 N
  push) with the scene's noslip pass; without noslip the lid creeps shut (lidded_box.py docstring).
- No body has attempted the task: every item from E2 on is unverified on a body. Expected hard parts: the tab pinch
  and the lid swing (a hinge-arc motion; the cabinet-door grasp skill's arc passes 5/10 held out), the pickup of a 26 mm block off
  the table (precision family), and a rigid 16 cm ellipsoid in a whole-hand grasp (power family).

## 9. Changes (2026-11-14)

**CHOICE 4 (change rule (b) / (c), AUTHORING rule 5).**
- Old: X2-X4 halved and X6 0 when a toy was let go > 3 cm above the rim (DROP_M chosen); C5 full only at a touchdown
  speed <= 0.5 m/s, which only a placement on the box floor (the hand 16-19 cm below the rim; reach.yaml checks only
  z 0.91) meets (a release AT the rim lands at 1.7-1.8 m/s = 0); C1 counted the in-box fall as "not held"; M4 counted
  the release pause as a stop; the release was the last body contact before the put-in, so a fingertip tap after the
  landing cancelled a drop (15 cm drop 84.8 -> 97.2 with a tap).
- New: the release = the last frame a hand HELD the toy (>= 2 links) before its first touchdown after the last carried
  frame (a tap after landing no longer moves it). X2-X4 full when the toy is let go over the opening (its centre inside
  the interior footprint at the release); half only when thrown in from outside the opening. X6 = every toy in (any
  credit), lid closed, hands off. C1's held share and M4's stop window end at the release. C5 judges the release
  height: full <= rim + 5 cm, 0 at rim + 20 cm (chosen; a toss vs lowering in).
- Evidence: the ADL says "put each toy inside"; people drop toys into a bin from just above the rim; reading 4 itself
  called a release <= 3 cm above the rim "lowered in" while C5 gave it 0; the floor placement is not reach-checked.
- Tests: fakes drop_plush (15 cm above the rim, over the opening) now loses only C5 (1.03); throw_block (from outside)
  loses X4 half (4.0) and C5 (0.5). 22 tests pass. No stored runs (no policy has run the task).

**CHOICE 5 (hole; and rule 5, the same as microwave_leftovers / cans_in_pantry).**
- Old (CHOICE 1): E2 / E9 needed a HAND on the lid at any frame in the second before the crossing, so a 0.1 s tap and
  then the forearm opening / closing it passed (96.6, only C6 lost), while a forearm close alone failed the chain.
- New: a hand or FOREARM link on the lid at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (the
  frames since the lid last moved slower than 0.2 rad/s, at most 3 s). The tap no longer counts; a forearm close is a
  manner (C6 charges the forearm-lid contact; C3 still asks for the hand at the front lip when opening).
- Fake fix: the slam fake let the lid stop at 45 deg and "fall" shut by itself, which this friction-held lid cannot do;
  it is now shoved shut at ~6.3 rad/s and let go just before landing: E9 fires, C4 loses 2.63.

Thresholds added: RELEASE_FULL / ZERO 0.05 / 0.20 m (chosen), CROSS_WIN_S 0.1 s, PUSH_FRAC 50 %, SWEEP_STILL 0.2 rad/s
(chosen). DROP_M is kept only in notes.
