# Rubric: split a pill with a pill cutter (ADL-061, task split_pill), PENDING_PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-061:
- Text: "Unscrew the bottle and shake out one pill, open the cutter and place the pill in the V-slot, close the cutter
  firmly to split it, and recap the bottle."
- Success criterion: "Pill split into two halves inside the cutter; bottle recapped."
- Shortened (2026-11-14): the pill starts on the table; no bottle.

Files: text ../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_split_pill.py, feasibility
feasibility.md, builders hoigenbench/sim/objects/a5_pill.py and _a5_breakaway.py. Mechanism kind M1
(2026-11-14): the tablet's halves sit on one breakaway hinge at the score line.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**, the drink_water split.

## 0. Primitives

**Logged.**
- Object poses: `cutter` (its base), `pill` (half A; half B's angle is the score joint).
- Contact entities: `cutter`, `cutter_lid` (the lid and its blade), `pill`, `pill_b`, `table`, `chair`, `floor`.
- Mechanism state: `extra/cutter_lid_q` (rad, 0 closed); `extra/pill_score_x`, `_xp`, `_broken`, `_tau` (the score
  joint's opening, damage, broken flag, law torque).
- Contact rules as tv_remote (body > 0.5 N), except tablet-support contacts at 0.0005 N (the tablet weighs 2 mN; the
  kit's 0.01 N would never see it resting).

**Scene constants** (a5_pill.py): the slot centre, its axis (the blade's line) and half sizes, the blade's x, the lid
entity and joint; the tablet's score axis, score apex, dividing strength (26.79 N) and the law's break point.

**Derived signals.**
- `in_slot_geom`: the tablet origin within the slot box (+-3 mm across the blade, +-4 mm along it, +-3 mm in z, in the
  cutter's frame), its up axis within 30 deg of the cutter's, its score axis within 20 deg of the blade's line, its
  score apex within 1 mm of the blade's plane.
- `pill_on_cutter`: the tablet touches the cutter and no support (0.0005 N).
- `pinch` = `grasped_by(R, pill, min_fingers=1)` (thumb opposing >= 1 fingertip, normals >= 90 deg apart, > 0.5 N).
- `hand_on_lid`: a hand link touches `cutter_lid`. `blade_force`: lid-tablet force. `press_force`: hands-lid force.
- **The split re-check** (`split_check`): the first frame after E5 at which `pill_score_broken` rises is accepted only
  if, within +-0.1 s: the blade force >= 0.5 x 26.79 N; a hand touches the lid; no body link touches the tablet; and the
  tablet lay in the slot (geometry) up to that frame.

**Events.**

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist above the table top |
| E2 | Lid opened | lid >= 60 deg, a hand on the lid at some frame since it was last <= 15 deg |
| E3 | R pinches pill | `pinch` held >= 0.2 s |
| E4 | Pill lifted | after E3: `held_lifted(R, pill, 1 cm)` (the right hand alone, off the table) |
| E5 | Pill in the V-slot | after E4: in_slot_geom & pill_on_cutter & no body contact & still, held 0.2 s |
| E6 | Lid closed onto the pill | after E5: lid <= 15 deg with a hand on the lid |
| E7 | Pill split | the accepted split frame (split_check) |
| E8 | Hands home | after E7: both wrists within 5 cm / 30 deg of t = 0, hands off the cutter and pill, 0.2 s |

Progress `p = detected / 8`.

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | Fraction of 8 constraints: E1<E2, E1<E3, E2<E5, E3<E4<E5, E5<E6, E5<E7, E7<E8 |
| M2 | 2 | Stays seated | x p. Kit check_seated |
| M3 | 4 | The cutter stays put while the pill is placed and pressed | Gate E5. ramp(max slide over [E5, E7 or E6]; 1 -> 3 cm), halved if it tilts > 10 deg |
| M4 | 3 | Person-like time | ramp(T; 20 s -> 40 s), T from the R wrist's onset to E8 |
| M5 | 2 | The reach to the cutter | ramp(path ratio; 1.6 -> 2.5) onset -> E2 |
| M6 | 5 | Physically plausible motion | x p. Kit check_plausibility (pill, cutter) |
| M7 | 3 | The right hand returns | Gate E7. Kit check_home(R) |
| M8 | 2 | The left hand returns (or stays) | Gate E7. Kit check_home(L) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | A tip pinch from pickup to placement | 2/7 at E3; 5/7 ramp(miss; 5 % -> 50 %) over [E4, E5] |
| C2 | 5 | A person-like press on the lid | Gate E6. ramp(peak hand force on the lid from 0.5 s before the split (or E6) to the let-go: no hand on the lid for 0.2 s, at least +0.5 s, at most E8 (CHOICE SPL-Q1); 25 N -> 50 N) |
| C3 | 4 | The pill is not pushed around before the pinch | Gate E3. ramp(the pill's travel before E3; 1 -> 3 cm) |
| C4 | 4 | Only the right hand handles the pill | Gate E3. ramp(fraction of [E3, E5] with another body part on it; 2 % -> 20 %) |
| C5 | 5 | Nothing else is touched | x p. Kit allowed contacts: R hand on the pill, cutter, table top; L hand on the cutter, table top |
| C6 | 6 | Fingers stay off the placed pill until it splits | Gate E5. ramp(finger contact time on the tablet over [E5, E7 or end]; 0.05 -> 0.3 s) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 5 | The cutter is opened | Binary: E2 |
| X2 | 6 | The pill is picked up | Binary: E4 |
| X3 | 10 | In the V-slot, score up, lined up with the blade | Binary: E5 |
| X4 | 18 | Split by closing the cutter (the success criterion) | Binary: E7 (the re-checked split) |
| X5 | 6 | End state: both halves inside the cutter, released | Gate E7. 0.5 inside and on the cutter + 0.5 also untouched and broken |

## 4. Gating and anti-exploit

- **Gates.** M3, M7, M8, C2, C3, C4, C6, X5. M2, M6, C5 take the progress multiplier. Doing nothing scores 0.
- **Each event is gated on the action it names.** E2 needs a hand on the lid while it opens; E4 the right hand's
  pinch, alone; E5 the geometry (score up, on the blade line) and the release; E7 the re-check above (the logged flag
  alone earns nothing).
- **The fakes (fakes.py EXPLOITS):** pushed instead of pinched; the left hand does it; set 6 mm off the blade line;
  the score across the blade; score down; the flag raised with the lid open (faked mechanism); the thumb crushing the
  tablet as it splits; the lid opening with no hand on it; closed and pressed but never split (<= 70 total); a 60 N
  press (loses only C2); 2.5x slow (loses only M4); no return.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Dividing strength (the law's design) | 26.79 +- 2.26 N | derived | Okada et al. 2016 Chem Pharm Bull 64(8):1142-1148, Table 2: 8 mm, 3 mm tablet, score depth 1.5 mm, 60 deg, 45 deg blade probe (V) |
| Split re-check: blade force | >= 0.5 x 26.79 N within +-0.1 s | chosen | the law decides at 2 ms, the log samples at 60 Hz |
| Lid open / shut | 60 deg / 15 deg | chosen | the blade meets the tablet at ~8 deg (cutter geometry) |
| Lift | 1 cm | chosen | a 3 mm tablet |
| Score up / aligned / on the line | 30 deg / 20 deg / 1 mm | chosen | the blade must meet the score |
| Press cap (C2) | 25 N full, 0 at 50 N | chosen | the cutter needs ~16 N on its front (26.79 N / lever 1.71); no data on pressing |
| Time band (M4) | 20 s full, 0 at 40 s | estimate / chosen | ~2 s open, 4 s pick, 4 s place, 2 s press, 2 s return; not timed on people |
| Push before the pinch (C3) | 1 cm / 3 cm | chosen | as the template's no-push rule |
| Cutter steady (M3) | 1 cm / 3 cm, 10 deg | chosen | |
| Finger on the placed pill (C6) | 0.05 s / 0.3 s | chosen | |
| Tablet contact threshold | 0.0005 N | chosen | 1/4 of the tablet's 2 mN weight |
| Grip predicate, hold time, home, path ratio, plausibility | as the kit | chosen / placeholder | drink_water CHOICE 6, 7, 10; tv_remote |

**Scene numbers** (a5_pill.py): tablet 8 mm x 3 mm, 200 mg, score 1.5 mm deep, 60 deg (Okada 2016, V); friction 0.4
(estimate); cutter 75 x 38 x 24 mm, 25 g (catalog, estimates); lever ratio 1.71, blade 0.6 mm flat edge (chosen); lid
hinge damping and friction (estimates).

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings":
1. Right hand opens, places, presses; the left may steady the base.
2. "Open" = >= 60 deg, by hand.
3. The pill grasp = any thumb-fingertip pinch.
4. "In the V-slot" = flat, score up, on the blade line (20 deg, 1 mm), released.
5. "Close firmly to split" = the re-checked split; press <= 25 N for full credit.
6. "Split into two halves inside the cutter" = the score joint gave way under the blade; both halves in the cutter.
7. "Original position" = the wrists' t = 0 pose.

## 7. Lessons applied

- **Feasibility before items:** reach declarations; the law rig and the cutter rig (feasibility.md section 2), which
  is what made this task pending_physics.
- **Mechanism state is re-checked, not trusted** (tv_remote's press pattern): the split needs the blade force, a hand
  on the lid, nothing on the tablet, the tablet in place.
- **Chains are chosen:** X1-X3 stand alone; only X5, M7, M8 hang on the split. A run that places the pill and presses
  but never splits keeps ~55-65.

## 8. Feasibility status

No policy has run this task. The split itself cannot be produced faithfully until the planned physics lands
(feasibility.md section 4).

## 9. Changes after review (2026-11-14)

**CHOICE SPL-1: C2 judges the NET press on the lid (AUTHORING s.14 hole 2).**
- Old rule: C2 took the peak SUM of hand contact-force magnitudes on the lid, so a thumb-and-finger pinch on the lid
  (net 0) would read as a press.
- New rule: the peak NET force of the hands on the lid along the cutter's up axis (each record's force times its
  normal out of the lid), clipped at 0, within +-0.5 s of the split (or of E6). A press from above reads its full force;
  an opposing pair adds nothing. The success log (16 N press) and `hard_press` (60 N) are unchanged; no stored runs
  (pending_physics).

### CHOICE SPL-Q1 (2026-11-16; AUTHORING 14 hole 24)

- Old: C2 read the peak net hand force on the lid within +-0.5 s of the split. The hand may stay on the lid after the
  split (0.48 s in the success fake), so a hard press later in that hold was never read.
- New: the window runs from 0.5 s before the split (or E6) to the let-go (the first frame after it from which no hand
  touches the lid for 0.2 s), at least +0.5 s, at most E8. Thresholds unchanged (25 / 50 N).
- Fake `pressed_after_split` (a 50 N thumb press 0.6-0.75 s after the split, the hand off the lid < 0.2 s before it):
  100.00 -> 95.00 (C2 5 -> 0). Success and the other fakes unchanged.

### Task v3 (2026-12-04)
- The tablet is now Naftopidil OD 75 mg "JG" (10.1 x 4.1 mm, 375 mg); its dividing force 46.2 N is INFERRED (Okada's 26.79 N
  scaled by the ligament area). The split re-check reads F_divide from the scene constants (>= 23.1 N now).
- C2: 25 / 50 N -> 40 / 80 N. The press rig needs 22-33 N on the lid at the split (lever 1.71); full credit stays at ~1.5 x the
  nominal press as before (25 N for 16 N). Fakes: success press 28 N, hard_press / pressed_after_split 90 N.


### Task v4 (2026-12-04)
- Layout only: cutter [0.03, 0.14] turned 20 deg, tablet [0.12, 0.14] (the palm-heel press reaches the lid's front upright; the
  carried tablet's score lands along the blade). No rubric item or threshold changed.
