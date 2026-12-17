# Rubric: microwave a bowl of leftovers (ADL-052, task microwave_leftovers) - DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-052 ("Press the door button to open it, place
the bowl in the center of the turntable, close the door, and press the 1-minute button." Success: "Bowl centered
inside; door closed; microwave running."). Text: ../text.md. Code: ../rubric.py (bowl carry analysis from
set_place_setting, key-press re-check from tv_remote). Fakes: ../fakes.py. Tests: tests/test_rubric_microwave_leftovers.py.
Feasibility: feasibility.md. Builder: hoigenbench/sim/objects/microwave.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged**: link poses; object poses (`microwave` = the door's frame on its hinge axis, `bowl`); contact records
(entities `microwave` = the door, `microwave_housing`, `microwave_turntable`, `microwave_btn_door`, `_btn_min`,
`_btn_stop`, `bowl`, table, chair, floor); the oven's state `extra/microwave_door_q`, `_latched`, `_running`,
`_remaining_s`, and per key `_btn_<k>_depth`, `_closed`, `_presses` (re-checked, not trusted alone).

**Scene constants** (microwave.py): the housing pose, door hinge / size, key entities and centres, cavity (centre, half
sizes), turntable (centre, radius, top); the bowl's catalog name and aabb.

**Derived signals**
- `door_q`: the door's yaw relative to the housing from its logged pose (+ = open).
- Key presses: the key's presses counter increments (fallback: rising edges of its closed flag); the presser = the hand
  link with the largest force on the key in the 0.15 s before; *valid* = a hand link pressed and no other entity
  (another object, a non-hand link) touched the key then (CHOICE 3).
- `bowl_inside`: the bowl's aabb centre inside the cavity box. `on_turntable`: bowl-turntable contact (0.01 N).
- Bowl carry analysis as set_place_setting (held_by, supported [table, chair, floor, every oven part], carried, stops,
  pickup grasp, hold / support fractions, impact speed); release / drop as toys_in_lidded_bin.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the table top |
| E2 | Door released | a valid door-key press at which the logged latch drops within 3 frames |
| E3 | Door opened | after E2: the first upward crossing of door_q >= 70 deg with a hand on the door in the second before |
| E4 | Bowl lifted | carried (one hand >= 2 links, touching nothing else) >= 0.2 s |
| E5 | Bowl on the turntable | after E4: resting still on the turntable, no body contact, >= 0.2 s |
| E6 | Door closed | after E5 (or E3 if E5 is undetected): the logged latch rises with door_q < 2 deg within 3 frames, a hand on the door in the second before |
| E7 | Oven started | after E6: a valid "1 min" press with the door shut (pose < 2 deg) and latched and the bowl inside, at which running rises within 3 frames |
| E8 | Hands home | after the last of E2-E7: both wrists within 5 cm and 30 deg of t = 0, still |

Progress p = detected / 8.

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 4 | Steps in the order the text needs | Fraction of 7 constraints: E1<E2, E2<E3, E3<E5, E4<E5, E5<E6, E6<E7, E7<E8 (the bowl may be lifted before the door opens). |
| M2 | 2 | Stays seated | x p. As drink_water M2. |
| M3 | 4 | Person-like time | Gate in the check: E7 and E8. ramp(onset -> E8; 15 s -> 30 s). |
| M4 | 5 | The bowl carried in one smooth movement | 0 intermediate stops -> 1, one -> 0.5, more -> 0. |
| M5 | 2 | Reaches directly | ramp(path ratio of the first reach to the oven or bowl; 1.6 -> 2.5). |
| M6 | 4 | Plausible human motion | x p. As tv_remote M7 (penetration into every oven part and the bowl too). |
| M7 | 4 | "Both hands return to their original position" | Gate: a task step (E2, E3, E5, E6 or E7). Mean of ramp(end wrist distance; 5 -> 20 cm), halved over 30 deg. |

## 2. Contact (30 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| C1 | 5 | The door button pressed "with the index finger" | At E2's press: the presser is a distal phalanx (any fingertip) -> 1; another hand link -> 0.5. No E2 -> 0. |
| C2 | 5 | The "1 min" button pressed "with the index finger" | At E7's press, as C1. |
| C3 | 4 | Person-like press forces | Mean of ramp(peak hand force on the key within +-0.3 s of the effective press): door key 15 -> 30 N, "1 min" 8 -> 20 N. |
| C4 | 6 | The bowl "by its rim", carried, "set down gently" | Thirds: thumb + >= 1 long finger on the bowl at the lift; held >= 98 % / supported <= 1 % of the carry and set down; ramp(impact speed; 0.25 -> 0.6 m/s). |
| C5 | 4 | The door closed "without slamming it" | ramp(door angular speed as it reaches the frame (< 5 deg) before E6; 3 -> 8 rad/s). |
| C6 | 6 | Only the hands touch the oven and bowl; nothing else touched | x p. Allowed: either hand with the bowl, every oven part and the table top; forearms with the housing, the door and the table top; pelvis / legs with the chair and floor; torso with the chair. ramp(T_v; 0.1 -> 1.5 s). |

## 3. Manipulation (45 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| X1 | 6 | "Press the door button to open it" | Binary: E3 (released by its key, opened >= 70 deg by a hand). |
| X2 | 12 | "Bowl centered" on the turntable | Gate: E4. ramp(bowl centre to turntable centre; 4.5 -> 7.4 cm; v4) x [on the turntable, tilt <= 15 deg]; dropped (let go > 3 cm above its landing point) = half; never set down on the turntable after a lift = 0. |
| X3 | 8 | "Door closed" | Gate: E3. Binary: at the end door_q < 2 deg and latched, and E6 detected. |
| X4 | 10 | "Microwave running" (the row's success criterion) | Binary: E7 detected and at the end running, the door shut and the bowl inside. |
| X5 | 4 | The 1-minute button pressed once | Gate: E7. "1 min" presses in the episode: 1 -> 1, 2 -> 0.5, more -> 0; x 0 if "stop" was pressed. |
| X6 | 5 | "Bowl centered inside; door closed; microwave running", hands off | Gate: E7. Binary: X2 full, X3 and X4 pass, no body link on the oven or bowl at the end. |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test).
- **The oven's state is re-checked**: E2 needs the latch to drop at a valid hand press of the door key (broken_latch: a
  door that opens without a press earns no X1 / X3 / C1); E7 needs running to rise at a valid "1 min" press with the
  door shut and latched (pose and log) and the bowl inside (run_faked, min_before_close, bowl_left_out: no X4 / X6).
- A key pressed by anything but a hand (the bowl, a forearm) is not a valid press (CHOICE 3).
- The bowl must be carried (a slide cannot reach the raised turntable); dropped onto it = half X2 and C4's set-down
  third (bowl_dropped); off centre 5.95 cm = half X2 and no X6 (bowl_off_centre).
- Repetition: "1 min" twice = half X5 (min_twice); "stop" pressed after the start = no X4 / X5 / X6 (stop_after).
- Manner never gates outcomes: a knuckle press loses half of C1 only (knuckle_press); a slammed door loses C5
  (door_slammed); stop_go only M4; slow only M3 (and nothing else).
- The bowl may be picked up before the door is opened and held while the other hand opens it (test, CHOICE 2).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Door open | >= 70 deg | chosen | wide enough for the 16 cm bowl and the hand to pass the 35 cm door's free edge |
| Door shut | < 2 deg | chosen | the latch play is 1 deg (microwave.py) |
| Hand before a door crossing | 1 s | chosen | |
| State lag | 3 frames | chosen | the mechanism decides at 2 ms, the log samples at 60 Hz (as tv_remote's +2 deg) |
| Press window | 0.15 s | chosen | as tv_remote (a key tap lasts 0.22-0.25 s: Jindrich et al. 2004, V as cited by tv_remote) |
| Bowl centred | full <= 4.5 cm, 0 at 7.4 cm | chosen (v4; was 3 / 7 cm) | the turntable is 27 cm across, the bowl 12.2 cm: full = the bowl's edge >= 3 cm inside the plate rim, 0 = its edge at the rim (overhanging) |
| Bowl upright | 15 deg | chosen | |
| Dropped | > 3 cm above the landing point; half | chosen | |
| Door-key force | full <= 15 N, 0 at 30 N | derived / chosen | the key's 5 N actuation (estimate) x 2.5-3.9 (keystroke peaks / activation force, Armstrong et al. 1994, V as cited by tv_remote) |
| "1 min" key force | full <= 8 N, 0 at 20 N | derived / chosen | the 3 N key (estimate) x 2.5 (Armstrong 1994); as tv_remote C4 |
| Gentle closing | full <= 3 rad/s, 0 at 8 rad/s | chosen | no data |
| Gentle set-down | full <= 0.25 m/s, 0 at 0.6 m/s | chosen | as set_place_setting |
| Stop, carry fractions | as set_place_setting | chosen | |
| Time band | full <= 15 s, 0 at 30 s | derived / chosen | one reach-grasp-carry-place cycle at <= 7.5 s (Alt Murphy et al. 2006 drinking sequence 6.84 +- 1.00 s, Table 2, V as cited by tv_remote) + four reach-and-actuate movements at <= 2 s (chosen) |
| Path ratio, LDLJ, home, seated | as drink_water | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

v2 (2026-12-03): the bowl is catalog.d/S11af.yaml bowl_covered_small (122 mm, 43 mm, 0.32 kg) at
(0.13, 0.12); rubric.py finds the bowl by either catalog name. No item, threshold or weight changed.

Scene numbers: microwave.py docstring (Sharp SMC0962KS size and turntable, V-cit; key forces and travel, door mass,
friction, pop-open: estimates / chosen), catalog.d/A1.yaml bowl_covered_leftovers (YCB bowl shape, V; masses estimates).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Either hand for any step. 2. "Press the door button to open it": the key pressed by a hand until the door
unlatches, then opened >= 70 deg by a hand. 3. "Place the bowl in the center of the turntable": on it, upright, centre
within 3 cm (full; 0 at 7 cm), set down gently, carried in a grasp. 4. "Close the door": latched again (logged state and
pose < 2 deg), by a hand, without slamming (< 3 rad/s full). 5. "Press the 1-minute button": one press after the door
is latched; running re-checked at that press with the bowl inside; twice = half the count item; "stop" spoils it.
6. Running at the end. 7. "Original position": each wrist's t = 0 pose.

## 7. Lessons applied

Feasibility first (reach of every contact, a rig for the oven's latch, keys and logic); the mechanism re-checked from
poses and hand contacts (tv_remote's E6 pattern) and tied to the named hand action; 13 fakes in fakes.py EXPLOITS plus
do-nothing 0, ideal ~100 and a permissive variant (the bowl picked up first); manner items never gate X1-X6.

## 8. Feasibility status (items nobody can pass yet)

- Kinematics: see feasibility.md (the bowl's placement at the turntable centre was the hard contact).
- Mechanism: the rig passes (latched door holds a 20 N pull within the 1 deg play; 1 N touches do nothing; a 7 N
  press releases the door, which springs ajar to 24 deg; "1 min" with the door open does nothing; a 4 N push closes and
  re-latches it; "1 min" starts 60 s, a second press adds 60 s; "stop" clears).
- No body has attempted the task: every item from E2 on is unverified on a body. Expected hard parts: the fingertip
  presses on a vertical panel near the table edge (tv_remote's press is not yet achieved), pulling the door by its
  free edge through its arc (a door arc test: 5/10 held out), the one-hand rim lift of a 0.63 kg bowl, and setting it
  down at the turntable centre 15 cm inside the oven.

## 9. Changes after review (2026-11-14)

**CHOICE 5 (change rule (b), AUTHORING rule 5).**
- Old: E3 (opened) and E6 (closed / latched) needed a HAND link on the door at any frame in the second before; E7 is
  searched after E6, so closing the door with the forearm (common; C6 already allows forearm-door contact) broke the
  chain: latched, running, bowl inside = 53.3; a 0.1 s hand tap then a forearm close = 100.
- New: a hand OR forearm link on the door at the crossing / latch (+-0.1 s) or on >= 50 % of the sweep that led to it
  (the frames since the door last moved slower than 0.2 rad/s, at most 3 s). The forearm close keeps the chain; the
  tap trick no longer counts (the contact must be at the latch or over most of the sweep). Same rule as
  toys_in_lidded_bin CHOICE 5 and cans_in_pantry CHOICE 2.
- Test: tests/test_rubric_microwave_leftovers.py::test_choice5_forearm_close_keeps_the_chain (the closing hand's door
  records relabelled to the left forearm: E6 fires, the total stays within 8 points of the ideal).

**CHOICE 6.**
- The release = the last frame a hand HELD the bowl (>= 2 links) before its first touchdown after the last carried
  frame (old: the last body contact, so a 1 N fingertip touch 0.02-0.07 s after the landing cancelled a 10 cm drop:
  85.0 -> 96.0).
- X3 ("door closed") is gated on E3 AND E5 (old: E3 only, so opening and closing the door with the bowl left out paid
  X3: 39.6).
- No stored runs: no policy has run the task. Tests updated (broken_latch: X3 gated).

v3 (2026-12-06): the oven at (-0.18, 0.11) turned 25 deg toward the person, the bowl at (0.17, 0.08); held_by also counts a
two-hand hold (both hands on the bowl, >= 1 link each) when no hand has >= 2 links. No item, threshold or weight changed.

v5 (2026-12-06): the oven turned 15 deg (was 25), same place; the bowl at (0.20, 0.07). Scene only; no item,
threshold or weight changed.
