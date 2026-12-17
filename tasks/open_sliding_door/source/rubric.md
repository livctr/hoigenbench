# Rubric: open a sliding patio door (ADL-047, task open_sliding_door), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-047 ("Flip the latch up to unlock, grasp the
handle, and slide the door open about 60 cm." Success: "Latch unlocked; door open at least 60 cm."). Text ../text.md,
code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_open_sliding_door.py, feasibility.md.
Total 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: link poses; objects `patio` (the pull handle frame), `patio_latch` (the tab frame, rides on the panel);
entities `patio` (handle), `patio_panel`, `patio_latch`, `patio_frame` (frame, fixed panel, walls, keeper), `floor`;
extra/patio_q, extra/patio_latch_q (not trusted), extra/stance_*. Derived (CHOICE 1): slide q = the handle's
displacement along the slide axis; latch angle = the tab frame's rotation about the latch hinge axis.

| ID | Event | Definition |
|---|---|---|
| E1 | Hand on the latch | a hand link touches the latch |
| E2 | Latch flipped up | latch angle >= release (19.6 deg), a body link on it |
| E3 | Door unlatched | after E2, q >= 2 cm; when q first passed 5 mm the latch was >= release - 2 deg |
| E4 | Door open 60 cm | after E3, q >= 60 cm, a body link on the door >= 50 % of [E3, E4] |
| E5 | Hand off the door | after E4: no body contact with door or latch 0.2 s, q >= 60 cm |
| E6 | Arm hangs again | after E5: the wrist of each hand that touched the door in [E3, E4] (the right if none) within 10 cm / 45 deg of t = 0, still (CHOICE 8) |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in order | fraction of E1<=E2<E3<E4<E5<E6 |
| M2 | 8 | Standing and balanced | x p. standing whole-body block |
| M3 | 3 | Person-like time | ramp(onset of either hand -> E4; 6 s -> 12 s) (CHOICE 7) |
| M4 | 2 | Direct reach to the latch | ramp(path ratio of the hand that touched the latch first; 1.6 -> 2.5) (CHOICE 7) |
| M5 | 2 | The arms hang again | gate E5. the lower of the two wrists' ramp(end distance; 10 -> 30 cm), halved > 45 deg (CHOICE 7) |
| M6 | 6 | Plausible motion | x p. joint limits, penetration (door, latch, frame, floor), self-penetration, speed caps, reach LDLJ |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | "Flip the latch up" with a hand | at E2 the links of one hand only (either) on the latch -> 1; both hands -> 0.5; any other body part -> 0 (CHOICE 7) |
| C2 | 4 | Person-like latch force | gate E1. ramp(peak hand force on the tab; 10 -> 40 N) |
| C3 | 6 | "Grasp the handle" and slide by it | [E3, E4]: a hand (either, or both in turn: CHOICE 8) on the handle >= 70 % -> 1; on the door >= 70 % -> 0.5; else 0 |
| C4 | 5 | Person-like pulling force | gate E3. ramp(peak body force on the door after E3; 50 -> 100 N) |
| C5 | 5 | Only the hands touch the door | x p. Allowed: hands with the handle, panel, latch; feet with the floor; ramp(0.1 -> 1.5 s) |
| C6 | 4 | The hand lets go | binary E5 |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 10 | **Latch unlocked** by the person | binary: E2, and the door never moved with the latch below release |
| X2 | 20 | **Door open at least 60 cm** | binary: E4, q >= 60 cm at the last frame, stance never lost |
| X3 | 7 | One sustained slide | gate X1. Binary: from E3 to E4 no reversal > 5 cm, no stall > 1 s |
| X4 | 5 | Not flung open | gate X1. ramp(peak panel speed; 0.6 -> 1.2 m/s) |
| X5 | 3 | Open and still at the end | gate X1. Binary: <= 2 cm/s over the last 1 s and q >= 60 cm |

## 4. Gating and anti-exploit

Doing nothing 0. Latch and slide re-checked from the poses (CHOICE 1): `slid_without_the_latch`,
`latch_half_flipped` (12 deg, below release) and `mechanism_log_faked` lose X1 / X2; `only_40cm` loses X2 / X3;
`never_let_go` loses C6, M5; `fell` loses M2, X2; bracing loses only C5; back-and-forth only X3 (tests).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Success travel | 60 cm | derived | the row's criterion |
| Latch release | 19.6 deg, re-check -2 deg | derived / chosen | geometry (patio_slider.py), rig |
| Moved / unlatched | 5 mm / 2 cm | chosen | latch play 4 mm (rig) |
| Tab force | 10 -> 40 N | derived / chosen | ~2 N needed (0.05 N m at 25 mm) |
| Pull force | 50 -> 100 N | derived / chosen | rolls at 20 N + acceleration (rig ~28 N); spec maxima 89-133 N (Pella, V-cit) |
| Sustained slide | 5 cm reversal, 1 s stall | chosen | |
| Flung | 0.6 -> 1.2 m/s | chosen | a hand-paced slide ~0.3-0.5 m/s (U) |
| At rest | 2 cm/s over 1 s | chosen | |
| Time | 6 -> 12 s | chosen | no timed human sequence found (U) |
| Stance, feet, home, contact, LDLJ | standing whole-body block / drink_water | chosen / placeholder | |

## 6. Assumptions (= text.md "Ambiguities and readings")

1. Latch to its release angle by the person; right hand = manner. 2. Slid >= 60 cm by the person, still open at the
end; by the handle = manner, either hand or both in turn (CHOICE 8). 3. One steady slide, not flung. 4. Standing, no leaning. 5. Arm hangs again.

## 7. Lessons applied

The rig found two latch faults before any rubric number (cam-out at 5 deg; the hook hitting the jamb at 60 deg); every
event has a fake; manner never gates.

## 8. Feasibility status

No policy has run this task. After CHOICE 7 every required contact is class A or B on the official and all 16
perturbed starts (right hand: closed handle and 60 cm open; latch: the left hand 16/17 under the checker's strict lever goal, the
right 14/17 under a palm-at-the-tab goal; feasibility.md 1). The sideways force is at the edge of the stance's measured
limit. After CHOICE 8 (section 11) a right-hand wrap, a left-hand wrap and the left palm each reach the closed
bar on 17/17 starts with the fingers clear of the glass (feasibility.md 5).

## 9. Changes after review (2026-11-14; AUTHORING s.14)

Tests: tests/test_rubric_open_sliding_door.py (22 pass). No stored runs to re-score.

- **CHOICE 4 (hole 2 + windows).** C2 = peak NET hand force on the latch tab from E1 to the start of the unlatching
  movement + 5 mm of travel (the flip only). C4 = peak NET body force on the handle, panel AND latch along the slide axis
  after E3 (0.1 s running mean). C4's band re-derived from a stated pace: a 65 cm min-jerk slide in 2 s on the rig's
  40 kg panel (frictionloss 20 N, damping 20 N s/m) peaks at ~63 N, so full <= 65 N, 0 at 130 N (chosen, within the
  89-133 N certified maxima, V-cit). E4's body-on-door test includes the latch. Fake `squeeze_on_the_handle`: nothing
  lost; the `shove` fake now carries a 150 N net push along the track (C4 and X4 lost, the outcome kept).
- **CHOICE 5 (trying the locked door first, 5.5 mm, then opening properly scored 19.1).** The latch re-check is made
  at the start of the movement that carries the door to 2 cm (the last frame below MOVED_M before it), and MOVED_M rose
  from 5 to 8 mm (chosen: above the 4 mm latch play and the 5.5 mm try). Fake `tried_locked_first`: 100.
- **CHOICE 6 (holes 1 + 8: X4 paid with the door unmoved 34.1; a hip push kept C6 + M5, 89.0).** X4 is scaled by the
  travel (full at 60 cm) and gated on X1 + E3; C6 and M5 need a hand on the door at some frame of the slide [E3, E4].
  Fakes: `latch_only_never_slid` 29.1, `hip_push` 83.0 (C3, C6, M5 lost; X2 kept: rule 5, any body part may slide it).
- `pulled_by_the_panel`, `no_return` moved from tests into EXPLOITS. X4's 0.3-0.5 m/s pace stays labelled chosen (U).
- **Reach (IK, feasibility.md 1).** The handle at 30 / 60 / 70 cm open is class A; at 0 cm (closed) the wrap IK fails by
  ~6 cm (the handle is 0.30 m left of the right shoulder): see feasibility.md.

## 10. Stance change (2026-11-14)

- **CHOICE 7 (change rule (a): the text's prescribed motion was infeasible).**
  - *Old:* heels (-0.713, -0.393); the right hand flips the latch and grasps the closed handle; C1 full only for the
    right hand (left hand 0.5); M3 / M4 / M6 time and judge the right hand's reach; M5 the right wrist; the perturbed
    starts yaw the door unit about its centre.
  - *New:* heels (-0.793, -0.46) (8 cm left, 6.7 cm back); either hand flips the latch (C1: one hand, either, 1; both
    hands 0.5; another body part 0); M4 and M6's reach smoothness judge the hand that touched the latch first (E1); M3
    starts at the earlier hand's onset; M5 takes the lower of the two wrists' scores; the yaw of the starts turns the
    unit about the closed handle (perturbation.yaml `yaw_pivot_local`, perturb.py), the draws unchanged.
  - *Evidence:* the standing ReachChecker (feasibility.md 1): at the original stance the
    closed handle is D for the right hand (63-71 mm short) and the latch D under the lever goal; moving left alone
    leaves it D (31-52 mm), stepping back makes it A; on the new stance with the handle pivot the right hand reaches the
    closed handle 16 A + 1 B and the 60 cm handle 15 A + 2 B on the 17 starts, the left hand the latch 16 A + 1 D, the
    right hand the latch (palm at the tab) 5 A + 9 B + 3 D. The ADL names no hand, and a person at the latch side
    commonly uses the nearer hand (rule (b) too).
  - Fakes: `latch_by_the_left_hand` = 100 (nothing lost), `left_latch_left_stays` (M5 only). taskcheck --write-rest
    --starts READY: 17/17 exploits, 16/16 starts, 24 tests. Stored runs: none.

## 11. Pull bar change (2026-11-16)

- **CHOICE 8 (change rule (c) for the hand, a real product variant for the bar).**
  - *Old:* the builder's bar, 35 mm off the glass to its axis (23 mm clear behind the 24 mm bar). The text said the
    right hand grasps the handle and slides the door. E6 waited for the right wrist only.
  - *New:*
    - task.yaml sets `params: {handle_projection: 0.057}` (45 mm clear). This is an opt-in builder parameter, so other
      tasks are unchanged.
    - The text lets either hand slide the panel, or both in turn (the left palm starts it, the right hand takes over).
    - E6 waits for the wrist of each hand that touched the handle or panel during the slide [E3, E4] (the right one when
      none did). This closes a hole: if the left hand slid the door and stayed out, the unmoved right wrist fired E6.
    - C3, C4, E4 and the X items already counted any hand or body link. Their code is unchanged.
  - *Why:* from the stance the closed bar is at the body's midline. With 23 mm behind the bar, every grip round it put
    the hand model's PIPs 2-21 mm inside the glass. The left palm's path ran through the 5 cm between the jamb and the
    bar. With 45 mm, the right wrap is class A at the closed bar on 17/17 starts (glass +10 mm). The left wrap and the
    left palm are A there too (feasibility.md 5). No source restricts the hand.
  - *Fakes:*
    - `slide_by_the_left_hand` = 100 (nothing lost).
    - `relay_left_then_right` = 100.
    - `left_slides_left_stays`: no E6, M5 zero. The old rubric gave it E6 and 98.0.
  - *taskcheck --write-rest --starts:* READY. 20/20 exploits, 16/16 starts, 27 tests.
  - *Stored runs:* none (an earlier plan ran on the old bar).
