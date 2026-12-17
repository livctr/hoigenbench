# Rubric: reset a tripped GFCI outlet (ADL-085, task reset_gfci), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-085 ("Press the Reset button firmly until it
clicks and stays in." Success: "Reset button latched in; outlet powered."), seated relocation
(side wall). Text: ../text.md. Code: ../rubric.py (taskkit). Fakes: ../fakes.py. Tests:
tests/test_rubric_reset_gfci.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; the outlet's frame; contact records (entities `outlet` = plate and face,
`outlet_reset`, `outlet_test`, `wall`, `chair`, `floor`, body links); the mechanism state (a2_wall.GFCIHook):
`extra/outlet_reset_depth`, `extra/outlet_test_depth` (m), `extra/outlet_latched`, `extra/outlet_powered` (0/1),
`extra/outlet_resets`, `extra/outlet_trips` (counts).

**Scene constants**: the outlet's normal and centre; reset {entity, centre_world, travel 3.5 mm, q_latch 2.9 mm,
q_held 2.7 mm, F0 3 N, F_latch 15 N}; test {entity, q_trip 1.2 mm, F_trip 8 N}.

**Derived signals**: *latch rises* (the latched flag's rising edges); *press* = a latch rise with, over the 0.15 s
before it, the set of entities touching the Reset button and the logged depth within 3 frames of it (CHOICE 1); the
*presser* = the right-hand link with the largest summed force on the button in that window (CHOICE 3).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist >= 5 cm above its start (no table in this scene) |
| E2 | R hand at the outlet | after E1: a right-hand link touches the outlet or a button |
| E3 | Reset latched | the first latch rise at which only right-hand links touched the Reset button in the 0.15 s before and the depth reached the latch depth (CHOICE 1) |
| E4 | Hand off, button stays in | after E3: no right-hand contact with the outlet for >= 0.2 s, the depth then >= q_held - 0.3 mm (CHOICE 2) |
| E5 | R hand home | after E4: R wrist within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in order | Fraction of 4 constraints: E1<E2, E2<=E3, E3<E4, E4<E5. |
| M2 | 3 | Stays seated | x p. |
| M3 | 4 | "The left hand stays on the lap" | Gate E2. K.check_idle_hand("L"): ramp(left-wrist displacement; 5 -> 15 cm), x 0 if it touches anything. |
| M4 | 4 | A person-like time | ramp(onset -> E5; 6 s -> 12 s). |
| M5 | 3 | The hand "reaches to the outlet" | Path ratio to E2 (1.6 -> 2.5). |
| M6 | 4 | Plausible motion | x p. K.check_plausibility (joint limits, penetration into the outlet / chair / wall, self-penetration, speeds, reach LDLJ placeholder). |
| M7 | 2 | "Returns to its original position" | Gate E4. K.check_home. |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 8 | "With the tip of a finger (or the thumb)" | Gate E3. The presser: a distal phalanx 1; another finger link 0.75; anything else 0.4. |
| C2 | 7 | "Firmly", not a blow | Gate E3. ramp(peak right-hand force on the Reset button within +-0.3 s of the latch; 30 -> 60 N). |
| C3 | 6 | "They do not press the Test button" | Gate E2. Binary: the Test button never depressed beyond 0.5 mm and no trip. |
| C4 | 5 | Only the right hand touches the outlet; nothing else touched | x p. Allowed: the right hand on the outlet, its Reset button and the wall; pelvis / legs on the chair and floor; torso on the chair. (The Test button is C3's.) |
| C5 | 4 | "The hand comes off the button" with it staying in | Binary: E4. |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 25 | **"Reset button latched in"** (the success criterion) | Binary: E3. |
| X2 | 12 | **"Stays in" / "outlet powered"** | Gate E3. 0.5: latched from E3 to the end; 0.5: the depth >= q_held - 0.3 mm from E4 (or E3) to the end. |
| X3 | 8 | End state | Gate E3. 2 each at the last frame: powered; the button in; not re-tripped (no Test trip); no body link on the outlet. |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M6 / C4 x p; M3 / C3 need the hand at the outlet; C1 / C2 / X2 / X3 need the reset; M7
  needs E4.
- **The latch is re-checked** (CHOICE 1): the logged latch state must rise at a press the rubric finds valid (right-hand
  links alone on the Reset button, the button at its latch depth in the log). Fakes: `other_hand` (the left index
  resets it: no E3), `fake_latch` (the latch rises with nothing on the button: no E3), `light_touch` (8 N: the
  mechanism never latches).
- **Manner never gates the outcome**: a palm press still resets the outlet (X1 full, C1 0.4: `palm_press` loses only
  4.8 points); a blow loses only C2 (`struck_hard`); 3x slower loses only M4 (`slow`).
- **Re-tripping** with the Test button costs C3, X2 and X3 (`test_pressed_after`).
- The mechanism itself is honest (source/feasibility.md): ramped presses of 5-14 N do not latch, 17-20 N do, the
  latched button stays in at 0.8 mm proud, a second press changes nothing, a 10 N Test press trips it.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Latch force (builder) | 15 N (2.9 mm of 3.5 mm) | chosen (listed for calibration) | no manufacturer or UL 943 figure found (web search 2026-11-14; guidance: "press hard until it clicks", Family Handyman, Leviton instruction sheet PFXXX, V); below ADA 2010 309.4's 22.2 N ceiling for operable parts (V); anchor: US 10,950,989 B1 (a GFCI reset mechanism) gives a 12.1 N overtravel spring (V-cit, U here), consistent with a ~15 N latch |
| Press window | 0.15 s | chosen | as tv_remote (a key tap lasts 0.22-0.25 s, Jindrich et al. 2004, V) |
| Latch re-check | depth within 3 frames | chosen | the hook decides at 2 ms, the log samples at 60 Hz |
| Stays in | q_held - 0.3 mm | chosen | |
| Press force (C2) | full <= 30 N, 0 at 60 N | derived / chosen | keystroke peaks 2.4-4.4x the make force (Jindrich et al. 2004 Clin Biomech 19:600-608 Table 2, V): 36-66 N for 15 N; full at 2x chosen as "firm", 0 at 4x |
| Time band (M4) | 6 s / 12 s | chosen | no timed reach-press-return found; tv_remote's 10 s band covers a longer sequence (Alt Murphy 2006, V) |
| Hand up (E1) | 5 cm | chosen | no table to rise above |
| Test pressed | 0.5 mm | chosen | |
| Hold, home, path, plausibility, idle hand | as tv_remote | chosen / placeholder | taskkit defaults |

Scene numbers (a2_wall.py docstring): wall 0.45 m from the seat's centre line (ADA 2010 604.2, V), outlet 0.85 m high
(reach class A; ADA 308 reach range 15-48 in, V), decorator plate 70 x 115 mm (V-cit), buttons and
protrusions (estimates).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Which hand: the right. 2. "Until it clicks and stays in": latched by a right-hand press alone (CHOICE 1) and still
in after the hand leaves (CHOICE 2). 3. With what: a fingertip / thumb tip is full credit; other parts partial
(CHOICE 3). 4. How hard: <= 30 N full, 0 at 60 N. 5. The Test button is not pressed. 6. "Stays in": latched and in to
the end. 7. "Original position": the t = 0 wrist pose.

## 7. Lessons applied

Reach before items (all contacts class A, also at the perturbed extremes); a mechanism rig before the rubric (latch
force, no latch from light touches); the press re-checked from the log (tv_remote's lesson); a force band (the sim's
fingertip taps are ~8x people's: the latch needs a real press, C2 caps it); one fake per event and manner fakes that
lose only their item (tests).

## 8. Feasibility status

- Kinematics: the right index tip on the Reset button is class A at the official start and at both perturbed extremes
  (source/reach.yaml).
- Mechanism: the rig of section 4.
- **No body has pressed it yet.** Open: a 15-30 N press with the index tip into a wall-mounted button needs the arm to
  brace the push (the seated trunk against the chair's back); the hand's fingertip collider and the press force
  control are the risks (tv_remote's press was never achieved). None of the items is shown infeasible.

## 9. Changes (2026-11-14)

- **CHOICE 4 ('jab logging check').** Old: a press was valid only if the LOGGED depth reached the latch depth
  (2.9 mm) within 3 frames of the latch. The rig latches on a 30 N, 10 ms jab, which happens between two 60 Hz frames;
  after it the button rests at q_held = 2.72 mm, so the log may never show 2.9 mm and a real reset would be rejected.
  New: the logged depth reaches q_latch OR the latched rest depth (q_held - 0.3 mm) within the window; an unlatched
  button reaches 2.7 mm only under ~14 N, and a latch signal with the button out (the tampered `fake_latch`) still fails.
  Fake `jab` (a ~100 ms tap peaking at 30 N, log depth 0 then 2.72 mm): 100.0.
- **CHOICE 5 (X2 half paid while held).** Old: X2's "button stays in" half was judged from E4, or from E3 when
  the hand never let go, so a finger still pressing the button earned it. New: that half needs E4 (the hand off for
  0.2 s). Fake `finger_stays_on` (the finger keeps pressing): X2 6 of 12, C5 0.
- **15 N latch force**: still chosen (labelled chosen thresholds are accepted and listed for
  calibration); the anchor US 10,950,989 B1 (12.1 N overtravel spring) added to the threshold table.
- Tests: tests/test_rubric_reset_gfci.py 13 pass (2 new exploits). No stored runs to re-score.
