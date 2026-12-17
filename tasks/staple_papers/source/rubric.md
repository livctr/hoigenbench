# Rubric: staple a stack of papers (ADL-030, task staple_papers), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-030 ("Square the papers by tapping their edges
on the desk, slide the top-left corner under the stapler head, press down to staple, and remove the stack." Success:
"Papers aligned and stapled once in the top-left corner."); triage: seated variant yes, tier T2 ("spring-hinged stapler
with a 'staple' event at full press; five sheets as thin rigid plates"). Text: ../text.md. Code: ../rubric.py
(taskkit). Fakes: ../fakes.py. Tests: tests/test_rubric_staple_papers.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `papers` (catalog paper_stack_hl5: centre of the bottom face,
+x the right edge, +y the top edge), `stapler` (the base: origin under its middle, +x the head) and `stapler_top` (the
arm); contacts (entities `papers`, `stapler` = base and anvil, `stapler_top` = arm and head, `table`, `chair`, `floor`,
body links); `extra/stapler_q` (the arm's hinge angle, rad; reported only, never trusted).

**Scene constants**: the stapler's `driver_local` (the middle of the head on the anvil top, where a staple would come
out), `joint.q_close`; the stack's `aabb` (its outline in its frame); the table top.

**Derived signals**:
- *driver point in the stack frame* = the stapler's logged pose applied to `driver_local`, expressed in the stack's
  logged frame;
- *corner square*: the driver point 2-25 mm in from the stack's left edge and from its top edge, and 3 mm under to 6 mm
  over the stack's underside (the stack on the anvil);
- *out*: the driver point >= 5 mm outside the stack's outline;
- *head force* = the summed normal force between `stapler_top` and `papers`; *on the anvil* = `papers`-`stapler`
  contact > 0.01 N;
- *drive* = a run of head force >= 33 N on >= 2 consecutive frames with the stack on the anvil, separated from the
  previous drive by a drop below 10 N; *valid* when the driver point is in the corner square at its first frame and a
  body link touches the arm (> 0.5 N) in the 0.15 s before; the *presser* = the body link with the most summed force on
  the arm in that window.
- *grasp* = K.grasped_by (a thumb opposing >= 2 long fingers, normals >= 90 deg apart) of either hand; the *holder* =
  the hand grasping at E1.

**Events** (each the first frame meeting it; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | Stack grasped | either hand grasps the stack for >= 0.2 s |
| E2 | Stack lifted | after E1: grasped, >= 1 cm over its start, touching neither desk nor floor |
| E3 | Corner in the throat | after E2: grasped and the driver point in the corner square |
| E4 | Stapled | after E1: the first valid drive |
| E5 | Stack pulled out | after E4: grasped and *out* |
| E6 | Stack laid down | after E5: flat (<= 10 deg) on the desk, still (0.5 s forward) |
| E7 | Stack let go | after E6: no hand link on the stack for >= 0.2 s |
| E8 | Hands home | after E7: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| M1 | 5 | the phases in order | fraction of E1 < E2 < ... < E8 that hold |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 3 | person-like time | the earlier wrist onset (R or L) before E1 -> E8: full <= 15 s, 0 at 30 s (CHOICE 2) |
| M4 | 5 | plausible motion | K.check_plausibility (joint limits, penetration, speed, LDLJ of the reach); x progress |
| M5 | 3 | "carry it to the stapler" smoothly | LDLJ of the holder's wrist over [E2, E3] (K.check_smoothness) |
| M6 | 3 | "both hands return to rest on your lap" | mean of K.check_home R and L; gate E7 |
| M7 | 2 | the hand reaches the stack directly | holder's path ratio from onset to E1 |
| M8 | 2 | "the stapler stays where it stood" | ramp(max xy displacement of the base; 2 -> 6 cm); gate E4 |

## 2. Contact (30)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| C1 | 8 | "a pinch ... keep holding the stack" | holder's grasp at E1 (2/7) + kept over [E2, E6] (miss 5 % full, 50 % zero) |
| C2 | 5 | "press down on the top of the stapler arm" with the other hand, firmly, in one press | ramp(peak body force on the arm within 0.3 s of E4; 133 -> 200 N, CHOICE 1) x (1 if the presser is a hand link, else 0.5); gate E4 |
| C3 | 7 | only the hands touch the stack and stapler | K.check_allowed_contacts (hands: stack, stapler, arm, desk top; forearms: desk top; seated contacts); x progress |
| C4 | 5 | "keep holding the stack" during the press | a hand grasps the stack at E4; gate E4 |
| C5 | 5 | "lay it flat on the desk" | the holder's grasp ends (its last frame at or before E6) with the stack's underside <= 1 cm over the desk; gate E6 |

## 3. Manipulation (45)

| ID | Pts | Requirement (text) | Check -> score |
|---|---|---|---|
| X1 | 6 | takes the stack and lifts it | E2 |
| X2 | 7 | "slide its top-left corner into the stapler's mouth" | E3 |
| X3 | 15 | stapled in the top-left corner (the success criterion) | E4 |
| X4 | 5 | "stapled once" | 1 drive into the stack = 1, 2 = 0.5, else 0; gate E4 |
| X5 | 6 | "pull the stack out ... lay it flat on the desk" | E6 |
| X6 | 6 | end state | last frame: stack flat on the desk, *out*, no body link on it, stapler upright (<= 10 deg) with `stapler_q` <= 1 deg (quarters); gate E7 |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M4 / C3 take the progress multiplier; M6, M8, C2, C4, C5, X4, X6 are gated on events a
  null run cannot fire.
- Every event is gated on its action: the lift needs a grasp; the corner needs a grasp and the stapler's own geometry
  (recomputed from the logged poses); the staple needs the force on the stack, the stack on the anvil, the corner square
  and a body on the arm (a head force with nobody pressing is a tampered signal and earns nothing); "pulled out" needs
  a grasp; the end state needs the release.
- Chain: X3 is the success criterion. E5 / E6 hang on E4 (removing the stack means something only after the staple);
  E1-E3 stand before it. Manner (the hand that presses, the press force, holding during the press, laying down) never
  gates an event.
- Recurring holes (AUTHORING section 14) and the fakes that close them:
  1 (gated on a touch only): C4 / M8 gate on the staple E4, C5 on E6, X6 on E7 -> `let_go_during_press`,
    `never_pressed`.
  2 (force sums): the head force is one-sided (head above, anvil below); C2's magnitude sum is a crush / blow cap,
    which is what a sum should measure -> `slammed`.
  3 (abs increments): staples are counted with hysteresis (>= 33 N, re-armed below 10 N) -> `force_chatter`.
  4 (release = last touch): C5 takes the end of the GRASP -> `tap_after_landing`, `dropped_on_desk`.
  5 (outcome gated on manner): any body link may press; the hand is C2's manner -> `elbow_press`; either hand may
    hold or press -> `swapped_hands`.
  6 (starts interpenetrate): ranges keep >= 4 cm between the stack and the stapler; `hgb taskcheck --starts`.
  7 (goal reached with nobody carrying): E1-E3 need a grasp -> `moved_without_hand`, `push_instead_of_grasp`.
  8 (free points): M8 / X6 gated on the staple / release; do-nothing scores 0.
  9 (end state with the hand still on): X6 gated on E7 -> `never_lets_go`.
  10 (carrying measured as pushing): the stapler is never carried; the stack's travel is not penalised.
- Mechanism faked: `head_force_without_press`; pressing without paper: `pressed_without_paper`; a staple outside the
  corner: `stapled_mid_edge`; too weak: `press_too_weak`; repetition: `double_staple`, `mashing`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| F_DRIVE | 33 N | derived | conventional desk staplers peak 15-30 lbf (67-133 N) by sheet count (US 7,503,472 / 7,748,589 background; V-cit, search summary); reduced-effort models need "half the force" (Swingline Optima 25 listing; V-cit); 5 sheets = the light end: 67 x 0.5 |
| DRIVE_FRAMES | 2 frames | chosen | a one-frame contact spike is not a staple |
| F_RESET | 10 N | chosen | the arm springs up between staples (rig: back to 0 deg within 0.1 s) |
| CORNER_M / EDGE_MIN | 25 / 2 mm | chosen | people staple ~6-13 mm in from the edges (no source found: chosen) |
| THROAT_Z | -3 / +6 mm | chosen | the stack's underside on the anvil |
| OUT_M | 5 mm | chosen | out of the mouth |
| LIFT_M | 1 cm | chosen | the anvil is 18 mm up |
| PRESS_FULL / ZERO | 133 / 200 N | derived / chosen | CHOICE 1: full up to the conventional staplers' 133 N peak (30 lbf, US 7,503,472 background, V-cit); 0 at 200 N chosen |
| TIME_FULL / ZERO | 15 / 30 s | chosen | no timed human data found; ~5-8 s estimated for a person |
| MOVE_FULL / ZERO | 2 / 6 cm | chosen | the stapler is never carried |
| DROP_M | 1 cm | chosen | laid down, not dropped |
| FLAT_DEG | 10 deg | chosen | "flat" |
| ARM_OPEN_DEG | 1 deg | chosen | rig: the arm returns to 0.0 deg |
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. "Square the papers": not scored (rigid stand-in, always square).
2. Which hand: either may hold, either may press.
3. "Under the stapler head": the driver point in the 25 mm corner square, the stack's underside at the anvil, held.
4. "Press down to staple": >= 33 N head on stack for 2 frames, stack on the anvil, in the corner, a body link on the
   arm; a slam counts; a press without paper does not.
5. "Stapled once": one drive; each further drive into the stack is another staple.
6. "Top-left corner": the 25 mm square.
7. "Remove the stack": pulled out while held (driver 5 mm outside), then laid flat and let go.
8. Holding the stack during the press: manner (C4).
9. Where the stack ends: anywhere flat on the desk, out of the stapler, hands off.

## 7. Lessons applied, and the fakes

- tv_remote's press re-check (who was on the arm in the 0.15 s before) and mechanism state recomputed from poses
  (the driver point from the logged stapler pose; `stapler_q` only for the end state).
- OBJ_TOUCH_N = 0.01 N for the stack on the anvil and on the desk (an 11 g stack loads them with ~0.1 N).
- AUTHORING section 14 holes 1-10: section 4 above. fakes.py EXPLOITS: 21 fakes; the scripted success scores 100.

## 8. Feasibility status

Reach: all four contacts class A (hgb taskcheck). Mechanism rig
(stapler rig): the arm rests open; with the stack's corner in the throat and
its far end held, the head force tracks the press (applied 42 N -> 36 N on the stack, 60 N -> 53 N), the base stays
down (tilt <= 0.003 deg), the arm springs back within 0.1 s; with the stack NOT held its corner creeps 12 mm out under
the press. No body has attempted the task: every item past the reach is unproven, and the edge pinch of a 1 mm plate
and a 33 N one-hand press have not been shown for this body (source/feasibility.md).

## 9. Changes after review (minors)

- **CHOICE 1** (minor, change rule (c)): C2's full band was <= 66 N (2x the drive force, chosen). People press
  a stapler alike whatever its effort rating, and conventional desk staplers need up to 133 N (30 lbf, the source of
  F_DRIVE). New: full <= 133 N, 0 at 200 N (chosen). The `slammed` fake now hits 260 N.
- **CHOICE 2** (minor): M3's start was the right wrist's onset even when the left hand takes the stack; it is now
  the earlier onset of the two wrists before E1.
- Squaring the stack (dropped) is documented in text.md adaptation 1; a stack of 5 separate offset plates
  would restore the alignment step if wanted.
- No stored runs to re-score (no body has run the task). Tests updated (exploit expectations); taskcheck --no-sim READY.
- **Task v2 (2026-11-21; AUTHORING 12 rule (a), body; text only).** Old
  text: step 1's pinch "with the thumb on top and the fingers underneath". New: either side (thumb under the overhang,
  fingers on top, or thumb on top, fingers underneath), text.md adaptation 6. The ADL names no grip side. Evidence (plan-time
  IK scans, the same planner for both sides): thumb on top at the desk edge best
  2.1 mm only with wrist extension -1.12 of -1.22 rad and supination -1.19..-1.43 of -1.53 (7.2 mm with the reference arm
  rhythm); at the anvil a flat stack fails 18 / 18 by 50-121 mm with the fingers in the desk (the anvil leaves 18 mm under
  the plate, the fingers need 34-42 mm), solving only tilted 10-14 deg with the wrist at its limit (29-50 mm with
  rhythm); thumb under: 0 mm at the edge and on the anvil with no joint at a limit; executed by contact
  (lifted, set down 4 / 4). Rubric unchanged: E1 / C1 already take a thumb opposing >= 2 fingers on either side. The
  functional goal and the motor demand (a precision pinch of a thin plate at its free edge, held through the insertion and
  the press) are kept.
- **Task physics, task v3 (2026-11-21; not a rubric change).**
  task.yaml physics.iterations 300 (CG; was the scene default 100). The stack is squeezed between two STIFF_CONTACT plates
  (a7_desk: solimp 0.99 0.999, solmix 100); in the full-body scene CG 100 does not converge on that cluster and ejects the
  11 g stack at 10.8 m/s under an 8-12 N head force ("papers ran away" at 22.4 s); with 300 the
  same plan and start reaches E1-E5 (54.6; scene.xml differs only in iterations). Same setting as cereal_milk /
  chip_bag_clip. Rubric, thresholds, scene geometry unchanged; rest log rewritten (taskcheck --write-rest --starts READY).
