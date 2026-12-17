# Rubric: put shoes on the shoe rack (ADL-071, task shoes_on_rack) - DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-071 ("Pick up each shoe and place the pair side
by side on the rack with toes facing the wall." Success: "Both shoes on the rack, side by side, facing the same
way."). Seated variant (tasks/adl_triage.csv,
ADL-071). Text: ../text.md. Code: ../rubric.py (its carry analysis is set_place_setting's). Fakes: ../fakes.py. Tests:
tests/test_rubric_shoes_on_rack.py. Feasibility: feasibility.md.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged**: link poses, object poses (`shoe_right`, `shoe_left`), contact records (the shoes, `shoe_rack`, `table`,
`chair`, `floor`). Body contact > 0.5 N (episodes cleaned as drink_water); object-object / object-furniture 0.01 N.

**Scene constants**: table `z_T`; the rack (top-level constants entry with `polygon`, `z_top`, `back_y`: the board
outline 0.36 x 0.32 m, top 0.79 m); per shoe `kind` shoe, `aabb` (heel frame: [-0.042, -0.046, 0] .. [0.246, 0.046,
0.085]) and `toe_axis` (+x). The rubric calls the shoe that starts on the right A and the other B (by their x at frame
0), not by name.

**Derived signals** (as set_place_setting): `held_by`, `supported` (table, chair, floor, rack, the other shoe),
`carried`, the per-carry analysis (carrying hand, pickup grasp, impact speed, intermediate stops, peak hand force,
support / hold fractions), last touchdown, pushed (> 3 cm after the last carry), dropped (let go > 3 cm above where it
lands).
- `on_rack(shoe)`: it touches the rack and not the table, and its footprint (the aabb's four ground corners) lies
  inside the board outline + 2 cm.
- `toe angle`: the heel-to-toe axis's horizontal angle from +y (straight away = towards the rack's far edge, the wall).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the table top |
| E2 / E4 | Shoe A / B lifted | `carried(shoe)` held >= 0.2 s |
| E3 / E5 | Shoe A / B set down | after its lift: no body contact >= 0.2 s, resting still on a support |
| E6 | Hands home | after the last detected set-down: both wrists within 5 cm and 30 deg of t = 0, still |

Progress p = detected / 6.

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 4 | Each shoe picked up before it is placed; hands home last | Fraction of 5 constraints: E1<E2, E1<E4, E2<E3, E4<E5, both set-downs < E6. |
| M2 | 2 | Stays seated | x p. As drink_water M2. |
| M3 | 4 | Person-like time | Gate in the check: E6. ramp(onset -> E6; 15 s -> 30 s). |
| M4 | 5 | "In one smooth movement" (no stop-go) | Per shoe (1/2 each): 0 intermediate stops -> 1, one -> 0.5, more -> 0. |
| M5 | 2 | Reaches to a shoe directly | ramp(path ratio of the first reach; 1.6 -> 2.5). |
| M6 | 4 | Plausible human motion | x p. As tv_remote M7 (penetration also into the rack). |
| M7 | 4 | "Both hands return to their original position" | Gate: a set-down. Mean of ramp(end wrist distance; 5 -> 20 cm), halved over 30 deg. |

## 2. Contact (30 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| C1 | 8 | Each shoe lifted, carried and set down in the hand | Per shoe 4: set down, held >= 98 % and supported <= 1 % of the carry. |
| C2 | 8 | "The thumb on one side of the shoe and the fingers on the other" | Per shoe 4: at the lift, the lifting hand's thumb and >= 1 long finger touch the shoe. |
| C3 | 4 | Set down gently | Per shoe 2: ramp(impact speed; 0.25 -> 0.60 m/s). |
| C4 | 4 | Person-like grip force | Per shoe 2: ramp(peak hand force on the shoe while carried; 15 -> 35 N). |
| C5 | 6 | Only the hands touch the shoes and rack; nothing else touched | x p. Allowed: either hand with the shoes, the rack and the table top; forearms with the table top; pelvis / legs with the chair and floor; torso with the chair. ramp(T_v; 0.1 -> 1.5 s). |

## 3. Manipulation (45 points)

At the last frame. A shoe pushed into place scores 0 on its item, a dropped one half.

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| X1 | 12 | Shoe A "on the rack ... toes facing the wall" | Gate: E2. (0.6 on_rack + 0.4 toe angle <= 20 deg) x upright (tilt <= 15 deg). |
| X2 | 12 | Shoe B, the same | Gate: E4. As X1. |
| X3 | 11 | "Side by side, facing the same way" | Gate: E2 and E4. 0 unless both are on the rack; then 0.5 side by side (centres <= 4 cm apart front-to-back, 9-20 cm sideways) + 0.5 same way (toe axes within 15 deg). |
| X4 | 10 | The row's success criterion, hands off | Gate: E2 and E4. Binary: X1 and X2 full, side by side and the same way, no body link on a shoe, no shoe on the floor / chair. |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test). Hygiene x p; M7, X1-X4 gated on a lift / set-down.
- A lift needs a hand's grasp with the shoe touching nothing else: a shoe slid or shoved never lifts (push_right,
  push_both). After its last carry a shoe may move <= 3 cm (push_after_left: 0 on X2, X4); a shoe let go above the
  rack earns half (drop_right).
- A shoe on the table in front of the rack (left_on_table), lying on its side (tipped), toes sideways (toes_sideways)
  or the pair too far apart (apart) lose exactly their outcome items.
- Manner never gates outcomes: no_thumb loses only C2, crush only C4, stop_go only M4, slow only M3.
- Either hand, either order, both at once: free (tests).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Held / lifted / set-down durations | 0.2 s | chosen | as drink_water / tv_remote |
| Upright | 15 deg | chosen | |
| Toes towards the wall | 20 deg | chosen | |
| Footprint overhang | 2 cm | chosen | the board (0.32 m) is 3.2 cm longer than the shoe (0.288 m: shoe.py) |
| Side by side | <= 4 cm front-to-back, 9-20 cm sideways | chosen | 92 mm-wide shoes (shoe.py): touching to a hand's width apart |
| Same way | 15 deg | chosen | |
| Pushed / dropped | 3 cm / 3 cm (half credit) | chosen | as set_place_setting |
| Stop | < 2 cm/s for >= 0.2 s outside the final 3 cm | chosen | stop-go motion looks unnatural; no human data |
| Gentle set-down | full <= 0.25 m/s, 0 at 0.6 | chosen | |
| Grip force cap | full <= 15 N, 0 at 35 N | chosen | a 0.32 kg shoe weighs 3.1 N; 15 N is ~5x its weight (r5_common lesson 6 uses 1.2-3x as the human band for grip / load, chosen) |
| Carry fractions | 1 % / 98 % | chosen | as tv_remote X2 |
| Time band | full <= 15 s, 0 at 30 s | derived / chosen | two reach-grasp-carry-place cycles at <= 7.5 s each (Alt Murphy et al. 2006 drinking task 6.84 +- 1.00 s, Table 2, V as cited by tv_remote); 30 s chosen |
| Path ratio, LDLJ, home, seated | as drink_water | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

Scene numbers: hoigenbench/sim/objects/shoe.py (sneaker 288 x 92 x 85 mm, 0.32 kg; rack 0.36 x 0.32 x 0.05 m).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Either hand may carry either shoe. 2. Order free, both at once allowed. 3. "On the rack": touching the board, not
the table, upright within 15 deg, footprint on the board + 2 cm. 4. "Toes facing the wall": heel-to-toe axis within
20 deg of straight away. 5. "Side by side": centres within 4 cm front-to-back, 9-20 cm sideways. 6. "Facing the same
way": toe axes within 15 deg. 7. Left / right shoes not scored (the model has none). 8. "Place": lifted, carried, set
down; pushed > 3 cm after the last carry = not placed; let go > 3 cm above = dropped, half. 9. "Original position":
each wrist's t = 0 pose.

## 7. Lessons applied

As set_place_setting section 7: feasibility first (reach: picks A, rack placements B, feasibility.md); every event
gated on its action; 13 fakes (fakes.py EXPLOITS) plus do-nothing 0 and ideal 100; per-shoe outcome items so one
failed shoe does not erase the other; manner per shoe; 8 + 8 perturbed starts (each shoe independently).

## 8. Feasibility status (items nobody can pass yet)

- Kinematics: the grasp from above at each shoe's start is class A; setting each shoe toes-away on the rack is class
  B (4.6 deg trunk lean) (feasibility.md).
- The earlier probe tried five grasps of this low sneaker with the library: all held
  briefly and lost the shoe within 0.45-0.6 s of the lift (no opposition on the long, closed top; the thumb pushes the
  shoe out). **No item from E2 on has been passed by any body.** The ankle-boot reading (probe task adl_probe_071b, not released) works
  unassisted 8/9 held out, so the rest of the chain (carry, turn, set down on the rack) is shown for a boot.
- Model gap: the closed shoe has no collar opening, so the heel-counter hook a person also uses is unavailable
  (text.md adaptation 4). A collar-opening shoe builder is the documented fix (probe notes); not built at the time.

## 9. Task v2 (scene; 2026-11-24; change rule (a); task.yaml version 2)
- Old: rigid CLOSED sneaker (no collar opening), start yaw 45 / 135. New: `collar: true` (heel counter wall 12 mm, top
  80 mm; opening 115 x 66 mm, 58 mm deep; outline, mass 0.32 kg and CoM unchanged) and start yaw 75 / 105
  (toes 15 deg outward). No rubric item or threshold changes (C2 = thumb + >= 1 long finger on the shoe at the lift).
- Evidence: plan-time IK on 4 grasp families of the closed shoe (pick 6-300 mm, rack
  5-465 mm short, or every trunk / shoulder joint at its limit) + run a1 (1.97); section 8 and feasibility.md s.3
  already name the collar shoe as the fix. Yaw: at 45 the heel
  pinch's pick is 7.5 mm short with the clavicle at its limit and the knuckles on the table (IK check); at 60-90 all 6
  knots solve (0.2-3 mm).
- Dimensions: design values for an EU 43 low sneaker; no product source yet. For scale: adult male heel breadth
  ~70 mm and lateral malleolus height ~70 mm (ANSUR II means, from memory), so a 66 mm opening under an 80 mm collar top is in range.
- NOT shown (no L1 rig yet): no run has placed a shoe (best run 19.97: pinched, lifted, carried, pulled off
  the rack at the release); the left shoe was never run; the IK postures have clavicle elevation and shoulder rotation
  at their limits; reach.yaml's contacts are still the palm-over-instep points. taskcheck READY, 16 / 16 starts rest.

