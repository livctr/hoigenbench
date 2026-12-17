# burner_stir (ADL-054 "Turn down the burner and stir a pot"): rubric

DRAFT (2026-11-14/15). Implemented in tasks/burner_stir/rubric.py on hoigenbench.taskkit.rubric (K).
100 = Motion 25 + Contact 30 + Manipulation 45 (the default split). Seated at drink_water's table (text.md
adaptations). Either hand may do each phase (AUTHORING 14.1); C6 scores the right hand the text describes.

## 0. Primitives

- Logged: object frames knob (the fixture knob's handle frame), pot, ball_1..6, spoon; extra/knob_q; contacts. The rest (static) is
  read from its constants (pos, quat, dish, height).
- Knob angle = |unwrapped twist| of the knob's frame from its frame at q = 0 (constants handle_pose0), as burner_off_pot;
  "turning" = |rate| > 5 deg/s over 0.1 s.
- Bowl point = the spoon frame's (0.1125, 0, 0.005) (catalog.d/A8.yaml), in the pot frame, a 5-frame moving average.
  Stirring frame = the spoon in a hand's grasp (K.grasped_by, either hand), the bowl point 1.5-7.5 cm from the pot's
  axis and below the soup level (<= 5.4 cm over the pot's base, >= -1 cm). Circuits = the largest one-way excursion of
  the summed angle increments on consecutive stirring frames / 2 pi (wiggles cancel: AUTHORING 14 hole 3).
- On the rest = the bowl point over the rest's dish (rest frame) within 3 cm above its top, the spoon touching the rest
  and nothing else (cooktop, table, floor, pot, meatballs); "placed" adds K.still.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | a hand up | a wrist above the table top |
| E2 | knob gripped | after E1: a thumb against >= 1 finger on the knob, 0.2 s (either hand) |
| E3 | burner on low | after E1: the knob >= 195 deg for 0.3 s; a hand link on it within the 0.5 s before and on >= 50 % of the knob's turning frames up to then (no grip required: 14 hole 5) |
| E4 | knob released | after E3: no hand on the knob for 0.2 s |
| E5 | spoon grasped | after E1: a hand's grasp on the spoon, 0.2 s |
| E6 | spoon lifted | after E5: K.held_lifted (one hand alone, 3 cm over its start, off every support), 0.2 s |
| E7 | stirred 3 times | after E6: the circuits reach 3 |
| E8 | spoon on the rest | after E6 and the last stirring frame: a touchdown on the rest with a hand on the spoon within +-0.2 s, then (still on the rest since) the spoon placed on the rest |
| E9 | spoon released | after E8: no hand on the spoon for 0.2 s |
| E10 | hands home | after E9: both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 5 | phases in the stated order | fraction of E1<E2<E3<E4, E3<E5, E5<E6<E7<E8<E9<E10 that hold |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 3 | a person-like time | first wrist onset (either hand) to E10: full <= 20 s, 0 at 40 s |
| M4 | 3 | "an easy pace that would not splash" | stirring time / circuits over the best run: full >= 0.5 s per circuit, 0 at 0.2 s; 0 under 1 circuit |
| M5 | 6 | physically plausible motion | K.check_plausibility (knob, pot, spoon, meatballs); x progress |
| M6 | 2 | "reaches to the burner's knob" | K.check_path_ratio of the knob hand to E2 |
| M7 | 4 | the hand returns (both hands home) | mean of K.check_home R / L; gated on E9 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 5 | knob gripped "between the thumb and fingers" | share of the knob hand's touching-and-turning frames up to E3 with the thumb-finger grip: ramp(1 - share; 0.05 -> 0.5) |
| C2 | 6 | the spoon held in the hand from the lift to the return | share of [E6, E8) (or to the last stirring frame) with a hand's grasp on it: ramp(1 - share; 0.05 -> 0.5) |
| C3 | 5 | "touches the pot only by its handle" (hot) | hand-on-pot-body time (contact points inside the 0.10 m rim radius, cleaned episodes): ramp(0.1 -> 1.0 s); gated on >= 1 circuit |
| C4 | 6 | nothing else touched | K.check_allowed_contacts (hands: knob, its pad, spoon, pot, rest, table top, cooktop top); x progress |
| C5 | 3 | the spoon picked up, not slid around first | spoon travel from the first hand touch to E5: ramp(1 -> 4 cm); gated on E5 |
| C6 | 2 | the text's right hand turns the knob and stirs | 1 point each (manner only, 14.1) |
| C7 | 3 | stirred gently | peak spoon-pot force held >= 50 ms over the stirring frames: ramp(10 -> 30 N); gated on >= 1 circuit |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 13 | **"Burner on low"** | E3 |
| X2 | 3 | the burner stays on low | the knob >= 195 deg from E3 to the end; gated on E3 |
| X3 | 12 | **"Soup stirred"** (several times) | min(1, circuits / 3) (needs E6) |
| X4 | 4 | the stirring moves the meatballs | meatballs with >= 2 cm of path in the pot frame over the stirring span AND touched by the spoon: min(1, n / 3); gated on >= 1 circuit |
| X5 | 3 | nothing stirred out of the pot | share of meatballs in the pot at the end (base within 9 cm of the axis, < 8 cm up); gated on >= 1 circuit |
| X6 | 6 | **"Spoon back on the rest"** and let go | E9 |
| X7 | 4 | end state | equal quarters at the last frame: burner low; spoon on the rest, hands off (needs E9); pot within 2 cm of its start (needs >= 1 circuit); every meatball in the pot (needs >= 1 circuit); gated on E3 |

## 4. Gating and anti-exploit

- Doing nothing: M2 / M5 / C4 x progress; M7 on E9; C3 / C7 / X4 / X5 on >= 1 circuit; X2 / X7 on E3. Real null run
  and the 45 s null fake score 0.
- The knob's state is recomputed from its frame and tied to a hand on it while it turns (`knob_without_hand`); the low
  band is one-sided from medium (`knob_wrong_way` toward high / OFF, `knob_short` 180 deg); a finger push of the fin
  still turns it to low (`knob_finger_push`: E3 fires, C1 lost: 14 hole 5); turned back later (`knob_back_to_medium`:
  X2).
- Stirring counts only in a grasp, inside the pot, below the soup level (`air_stir`, `stir_beside_pot`,
  `spoon_alone`, `spoon_slid`), as net circuits (`wiggle` +-30 deg at 2.5 Hz; `noisy_still_spoon` 1 mm noise: 0.01
  circuits; 14 hole 3); a dip earns none of the stirring-gated items (`dip_only`: 14 hole 1); the meatballs must be moved
  by the spoon (`cubes_untouched`: X4 only).
- The return: set down with a hand on the spoon at the touchdown (`spoon_tossed`: 14 hole 7); the hand must let go
  (`never_let_go`: 14 hole 9); elsewhere is not the rest (`spoon_not_returned`). E8 is searched after the last stirring
  frame or after the lift: one circuit still earns the return (`one_circuit`).
- Manner never gates and each fake loses only its item: `left_hand` (C6 2), `split_hands` (C6 1), `hot_pot` (C3),
  `scraped` (C7), `fast_stir` (M4), `slow` (M3), `spilled` (X5, X7), `pot_dragged` (X7 1); `stir_first` loses order;
  `no_return_home` loses E10 / M3.
- Holes checked (AUTHORING 14): 1 (stirring-gated items need a circuit), 2 (no push / pull force item: C7 is a press
  cap, magnitudes are right for it), 3, 4 (no release-height item; E9 is the end of every hand contact after the set-
  down), 5, 6 (starts drawn with >= 15 mm gaps), 7, 8 (X7's parts gated on the event that moves each object), 9, 10
  (C5 counts only before the grasp; the pot's drift is end state, not manner while carried).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| LOW_DEG | 195 deg | derived | sabaf46: minimum flow at 210 deg [V] (fixtures.py's source), 15 deg tolerance chosen |
| LOW_HOLD_S, TURN_TOUCH_S, TURN_RATE, TURN_HAND_FRAC | 0.3 s, 0.5 s, 5 deg/s, 50 % | chosen | as burner_off_pot |
| HOLD_S, LIFT_M | 0.2 s, 3 cm | chosen | as drink_water / tv_remote |
| SOUP_LEVEL | 5.4 cm over the base | chosen | a 2 qt pot ~2/3 full (interior 7.6 cm, catalog) |
| R_IN, R_MIN | 7.5 / 1.5 cm | chosen | inside the 7.95 cm floor radius; the angle ill-defined at the axis |
| N_STIR | 3 circuits | chosen | "several times" (text reading 4) |
| STIR_GATE | 1 circuit | chosen | 14 hole 1 |
| PERIOD_FULL / ZERO | 0.5 / 0.2 s per circuit | chosen | estimate: easy stirring ~1 circuit/s; faster splashes |
| CUBE_MOVE_M, CUBES_FULL | 2 cm, 3 of 6 | chosen | |
| CUBE_IN_R, CUBE_IN_Z | 9 cm, 8 cm | chosen | the pot's rim radius 9.8 cm, height 7.6 cm (catalog) |
| POT_MOVE_M | 2 cm | chosen | |
| RIM_R, HOT_FULL_S / ZERO_S | 0.10 m, 0.1 / 1.0 s | estimate / chosen | as burner_off_pot |
| STIR_F_FULL / ZERO, PEAK_HOLD_S | 10 / 30 N, 50 ms | chosen | spoon weight 0.34 N; firm scraping ~5-10 N (estimate); the peak-hold rule |
| PUSH_FULL / ZERO | 1 / 4 cm | chosen | as burner_off_pot |
| REST_DZ, SET_WIN_S | 3 cm, 0.2 s | chosen | |
| TIME_FULL / ZERO | 20 / 40 s | chosen | estimate of a person's ~12-15 s (no timed source; cf. Alt Murphy 2006 6.84 s for a drinking sequence) |
| GRIP_KNOB_FINGERS | 1 | chosen | as burner_off_pot |
| GRIP_SPOON_FINGERS | 1 | chosen | section 9: the spoon grasp (E5, E6, every stirring frame) = the thumb against >= 1 long finger, as the knob |

No grip/load band: the spoon (35 g) is under the kit's 0.1 kg rating floor (AUTHORING 7.4).

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings" (1 which hand, 2 low, 3 pick up, 4 several times, 5 order, 6 pace,
7 on the rest, 8 the pot, 9 soup stays in, 10 original position).

## 7. Lessons applied, and the fakes

AUTHORING 14 holes 1-10 and 14.1 (above); the carry rule (C2 judges the grasp over the carry, not touches); the
peak-hold rule for force caps. 28 fakes in fakes.py EXPLOITS; tests/test_rubric_burner_stir.py runs them.

## 8. Feasibility status

Reach: every required contact class A. Rigs: the knob turns at 0.16 N m and holds; a gentle 3.5 cm stir moves all six
meatballs and keeps them in the pot, a 4.5 cm stir caught the pot wall (source/feasibility.md). No policy has run the
task: every item is unpassed.

## 9. Changes after review

- **Spoon grasp = the thumb against >= 1 finger (2026-11-22; rules (b) + (c)).** Old: the spoon grasp
  (E5, E6 via held_lifted, stir_valid -> X3 / E7, C2, M4, C7, X4) was the kit default `K.grasped_by(min_fingers=2)`:
  the thumb against >= 2 long fingers. The text says "holding the handle in the fingers or the fist" (no finger
  count), the same rubric reads the knob's "between the thumb and fingers" as the thumb against >= 1 finger
  (GRIP_KNOB_FINGERS, as burner_off_pot), and 2 is an unsourced kit default that drops frames of a normal two-point
  hold of a light (35 g) wooden spoon (thumb against the middle finger, the index resting on or lifting off the
  handle). New: GRIP_SPOON_FINGERS = 1 for every spoon-grasp reading (the opposition test, the zone, the soup level and
  the anti-air rule unchanged). Evidence: three official-start dev runs (body v4, audit OK) re-scored:
  51.71 -> 91.78 (0.10 -> 6.38 circuits), 80.51 -> 92.10 (3.80), 78.50 ->
  92.10 (4.29); thumb and middle on the spoon 100 % of the stir, index 2-43 %. Fakes: spoon_thumb_middle (index off)
  E5 / E7, >= 97; spoon_thumb_only (no opposed finger) no E5 / E7. Task v2.
