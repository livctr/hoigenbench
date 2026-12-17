# Rubric: push in a dining chair (ADL-046, task push_in_chair), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-046 ("Grasp the chair back, straighten it, and
slide it in until the seat front is under the table edge." Success: "Chair squared to the table with the seat front
under the table edge."). Text ../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_push_in_chair.py,
feasibility.md. Total 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: link poses; object `dchair` (frame on the floor under the seat centre, y = its front); entities `dchair`,
`table`, `floor`; extra/stance_*. Derived (CHOICE 1): `front_depth` = how far the nearer front corner of the seat is
past the table's near edge; `yaw_err` = the angle between the chair's front axis and the table's inward normal in the
floor plane; `tilt`.

| ID | Event | Definition |
|---|---|---|
| E1 | Hand on the chair | a hand link on the chair >= 0.2 s |
| E2 | Chair moved by the person | front_depth 3 cm more than at the start, a body link on the chair in the 0.2 s before |
| E3 | Chair squared | after E2: yaw_err <= 5 deg, tilt <= 5 deg |
| E4 | Chair pushed in | after E2: front_depth >= 3 cm, squared, upright |
| E5 | Chair let go | after E4: no body contact 0.2 s, the chair still and in place |
| E6 | Arm hangs again | after E5: R wrist within 10 cm / 45 deg of t = 0, still |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in order | fraction of E1<E2, E2<E4, E3<=E4, E4<E5, E5<E6 |
| M2 | 8 | Standing and balanced | x p. standing whole-body block |
| M3 | 3 | Person-like time | ramp(onset -> E5; 6 s -> 12 s) |
| M4 | 2 | Direct reach | ramp(path ratio onset -> E1; 1.6 -> 2.5) |
| M5 | 2 | The arm hangs again | gate E5 |
| M6 | 6 | Plausible motion | x p. joint limits, penetration (chair, table, floor), self-penetration, speed caps, LDLJ |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 7 | "Grasp the chair back" | over the push (E2 - 0.5 s .. E4): fraction of frames with a hand contact >= 10 cm above the seat; ramp(70 % -> 30 %) |
| C2 | 5 | Person-like hand force | gate E1. ramp(peak hand force on the chair; 50 -> 120 N) |
| C3 | 6 | Slides on its feet | fraction of the push with tilt <= 5 deg; ramp(95 % -> 60 %) |
| C4 | 5 | Only the hands touch the chair | x p. taskkit allowed contacts: hands with the chair and the table top, feet with the floor |
| C5 | 4 | No leaning on the table | gate E2. ramp(peak body force on the table; 30 -> 100 N) |
| C6 | 3 | Let go in place | binary E5 |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 20 | **Squared with the seat front under the edge** (success) | binary at the last frame: front_depth >= 3 cm, yaw_err <= 5 deg, tilt <= 5 deg, E2 detected, stance never lost |
| X2 | 8 | "Straighten it" | gate E2. ramp(yaw_err at the end; 5 -> 15 deg) |
| X3 | 7 | "Slide it in" | gate E2. ramp(front_depth at the end; +3 cm -> -10 cm) |
| X4 | 6 | Never tips over | gate E1. binary: tilt <= 20 deg throughout |
| X5 | 4 | In where it stood | gate E2. ramp(sideways drift of the seat centre; 10 -> 25 cm) |

## 4. Gating and anti-exploit

Doing nothing 0. E2 needs a body contact (`chair_slides_by_itself` loses X1-X3); tipping it against the table loses
X1 and X4 (`tipped_onto_the_table`); `not_far_enough` and `left_askew` lose X1 (X2 / X3 give partial credit);
`never_let_go` loses C6 / M5; `fell` M2 / X1; leaning on the table only C5 (tests).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Under the edge | 3 cm | chosen | "seat front under the table edge" |
| Squared | 5 deg (X2 to 0 at 15) | chosen | the start is 10 deg |
| Upright / tipped | 5 deg / 20 deg | chosen | a 2 cm pad lift tilts it ~3 deg |
| Moved | 3 cm | chosen | |
| On the back | 10 cm above the seat; 70 % -> 30 % | chosen | |
| Hand force | 50 -> 120 N | derived / chosen | rig: slides at ~20-25 N forward + ~30 N down |
| Support force | 30 -> 100 N | chosen | |
| Drift | 10 -> 25 cm | chosen | |
| Time | 6 -> 12 s | chosen | no timed sequence found (U) |
| Stance, feet, home, contact, LDLJ | standing whole-body block / drink_water | chosen / placeholder | |

Scene numbers: dining_chair.py (estimates: 0.46 m seat, 0.97 m tall, 5.5 kg, pad mu 0.30); dining table 0.75 m high.

## 6. Assumptions (= text.md "Ambiguities and readings")

1. Grasp the back (>= 70 % of the push). 2. Squared within 5 deg. 3. Seat front >= 3 cm under the edge, upright.
4. Slide, do not tip. 5. No sideways drift. 6. Standing, no leaning. 7. Arm hangs again.

## 7. Lessons applied

The rig showed the physics demands a downward press and steering: the text says so as a person does it; the rubric
scores the outcome and the upright slide, not the press. Audit-rejected pad pairs replaced by geom priority before
any number was written.

## 8. Feasibility status

No policy has run this task. All contacts class A from beside the chair; the force window (slide without tipping) is
the main risk.

## 9. Changes after review (2026-11-14; AUTHORING s.14)

Tests: tests/test_rubric_push_in_chair.py (19 pass). No stored runs to re-score.

- **CHOICE 5 (hole 2: no squeeze 52 N, 10 N squeeze 72 N, 20 N 92 N).** C2 = peak NET hand force on the
  chair (vector sum, 0.1 s running mean) against the band derived from the rig's resultant (~30 N down + 20-24 N
  forward = 37-40 N; full <= 50 N, 0 at 120 N). Fake `squeeze_on_the_rail`: nothing lost.
- **CHOICE 6 (hole 8: a straight 4 cm push paid X2 4 + X5 4, 38.1).** X2 ramps from 5 deg (full) to the start's
  own yaw (0), so no turn earns nothing; X5 is gated on E4. Fake `short_straight_push`: X1 / X2 / X5 0.
- **CHOICE 7 (a chair lifted 6 cm and carried level kept C3).** C3 needs the chair upright AND touching the
  floor. Fake `carried_level`: C3 0.
- **CHOICE 8 (hole 1: touch the rail 0.4 s and leave = 16.2).** C2 and X4 gated on E2 (the chair moved by the
  person), not E1 (a 0.2 s touch). Fake `touch_and_leave`: <= 6.
- **Starts.** The yaw range narrowed to [+7, +16] deg (each drawn dyaw d -> -3 + (d + 6) x 9 / 12), so no start
  sits on the 5 deg "squared" threshold (s2 was 5.0, s6 5.3).
- **Reach (IK, feasibility.md 1):** the rail's near end is class A at the start, half way and the end.


### Back-face grip check (2026-11-16): a grip 8-12 cm inside the rail's near end is accepted (no change)

Plan-time IK showed that the push is reachable with the palm on the rail's back face, fingers down and 45 deg
lateral, 8-12 cm inside the near end. The rubric has no near-end region: E1 needs any hand link on the chair, and C1
needs a hand contact >= 10 cm above the seat (the rail is ~47 cm above it). Fake `back_face_grip_10cm` (that grip, 10 cm
inside) scores 98.80 with every event (8 and 12 cm: the same), against 98.54 for the success fake. No rubric change.
