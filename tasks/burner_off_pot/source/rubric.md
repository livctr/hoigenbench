# Rubric: turn off the burner and turn the pot handle inward (ADL-086, task burner_off_pot), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-086 ("Turn the burner knob to off and rotate the
pot so the handle points toward the back of the stove." Success: "Burner off; pot handle over the stovetop, not past
the edge."). Text: ../text.md. Code: ../rubric.py (taskkit). Fakes: ../fakes.py. Tests: tests/test_rubric_burner_off_pot.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged**: link poses; object frames `knob` (the fixture knob's handle frame), `pot` (catalog saucepan_2qt frame: the handle
on +x); contacts (entities `knob`, `knob_mount`, `pot`, `cooktop`, `table`, `chair`, `floor`, body links);
`extra/knob_q` (rad).
**Constants**: knob {handle_pose0 (the knob frame at q = 0), joint, burner {q0 = 150 deg, off_deg}}; pot
{catalog_parts (the handle part: centre (0.174, 0, 0.087), half length 0.081, rising 15 deg)}; cooktop {polygon, top_z,
front_y, burners}.
**Derived**: `knob_angle` = |twist of the knob frame about its axis from handle_pose0| (from the logged
frame, not the joint signal); `handle_tip` = the pan frame applied to the handle part's far end; `inward` = the tip
>= 2 cm inside the cooktop polygon and the pan touching the cooktop; `from_back` = the angle between the handle's
horizontal direction and +y; `hand_on_body` = a hand contact point within 0.10 m of the pan's axis.
**Grasps**: knob grip = K.grasped_by(R, knob, >= 1 finger, thumb opposing); handle grip = K.grasped_by(R, pot, >= 2
fingers, thumb or palm opposing) and no hand contact on the pan's body.

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist z > table top |
| E2 | Knob gripped | knob grip held 0.2 s |
| E3 | Burner off | after E2: knob_angle <= 10 deg (section 9) for 0.3 s, with a right-hand link on the knob in the 0.5 s before |
| E4 | Knob released | after E3: no right-hand contact with the knob for 0.2 s |
| E5 | Hand on the handle | a right-hand link touches the pan outside its rim radius (section 9; was: the handle grip held 0.2 s) |
| E6 | Handle inward | after E5: `inward` for 0.3 s |
| E7 | Pan released | after E6: no right-hand contact with the pan for 0.2 s |
| E8 | R hand home | after E7: R wrist within 5 cm / 30 deg of t = 0, still |

## 1. Motion (25)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 5 | Phases in order | Fraction of 7 constraints E1<E2<...<E8. |
| M2 | 2 | Stays seated | x p. |
| M3 | 3 | Left hand on the lap | Gate E2. K.check_idle_hand("L"). |
| M4 | 3 | Person-like time | ramp(onset -> E8; 10 s -> 20 s). |
| M5 | 2 | Reach to the knob | Path ratio to E2. |
| M6 | 4 | Plausible motion | x p. |
| M7 | 4 | "Only then, with the burner off": the safe order | Gate E5. Binary: the first body contact with the pan comes after E3. |
| M8 | 2 | Returns home | Gate E7. K.check_home. |

## 2. Contact (30)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| C1 | 6 | Knob gripped "between the thumb and fingers" | ramp(1 - share of [E2, E3] with the knob grip or the hand off it; 5 % -> 50 %). |
| C2 | 6 | The pan turned "by its handle" | Same over [E5, E6] with the handle grip. |
| C3 | 6 | Touches the pan only by its handle (the body may be hot) | Gate E2. ramp(time any hand touches the pan's body; 0.1 -> 1.0 s). |
| C4 | 5 | Only the right hand touches knob and pan; nothing else | x p. Allowed: the right hand on the knob, its pad, the pan, the table / cooktop tops; seated body as usual. |
| C5 | 3 | Grasped, not pushed around first | Gate E5. ramp(the pan's slide between the first touch and E5; 1 -> 4 cm). |
| C6 | 4 | Lets go of the knob and the handle | 2 each: E4, E7. |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| X1 | 15 | **"Burner off"** | Binary: E3. |
| X2 | 5 | Stays off | Gate E3. Binary: knob_angle <= 10 deg from E3 to the end. |
| X3 | 14 | **"Pot handle over the stovetop, not past the edge"** | Binary: E6. |
| X4 | 3 | "Points toward the back" (or the side) | Gate E6. ramp(from_back at the end; 90 -> 135 deg). |
| X5 | 3 | The pan stays standing on the cooktop while turned | Gate E6. Binary: risen <= 2 cm over [E5, E7]. |
| X6 | 5 | End state | Gate E3. 1.25 each: burner off; handle inward; the pan's centre within 4 cm of its burner; hands off. |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (fake and the real null run). Hygiene x p; M3 / C3 need the knob gripped; M7 / C5 the handle;
  X2 / X6 the burner off; X4 / X5 the handle inward; M8 the release.
- **The knob is re-checked from its frame**: `knob_signal_faked` (the joint signal drops, the frame does not
  turn) fires no E3. The turn needs a right-hand link on the knob (`other_hand_knob`: the left hand turns it: no E2 /
  E3). `knob_left_on` loses X1 / X2 / X6 although the pan is turned.
- **Inward needs the hand on the handle** (any hand shape; the grip is C2): `pushed_by_its_body` (the palm turns the pan by its body) fires no E5 / E6 and costs
  C3; `handle_still_past_edge` (turned 10 deg) fires no E6.
- **The safe order** is its own item (M7): `pan_first` loses M7 (and M1 constraints), keeps the outcomes.
- Manner fakes lose only their item: `pan_lifted_high` (X5), `slow` (M4).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Off | <= 10 deg for 0.3 s | chosen (section 9) | half of the knob's 0-20 deg OFF detent, whose 0.15 N m pull equals the knob's friction (fixtures.KNOB) |
| Turned by the hand | yaw rate > 5 deg/s; a right-hand link on the pan on >= 50 % of those frames | chosen (section 9) | the pan moved by the hand, any hand shape |
| Knob start | 150 deg | chosen | between a gas valve's max (90 deg) and min (210 deg) flow (sabaf46, V, in fixtures.py) |
| Turned by the hand | contact within 0.5 s | chosen | |
| Inside the cooktop | 2 cm | chosen | "over the stovetop, not past the edge" |
| Toward the back | full <= 90 deg from back, 0 at 135 | chosen | side or back counts as inward (a handle to the side is over the cooktop here) |
| Pan on its burner | 4 cm | chosen | |
| Lifted | 2 cm | chosen | |
| Hot body contact | 0.1 / 1.0 s; rim radius 0.10 m | chosen / estimate | catalog saucepan_2qt rim 98 mm |
| Time band | 10 / 20 s | chosen | two reach-act-release movements (~3-4 s each, cf. Alt Murphy 2006, V) |
| Push before grasp | 1 / 4 cm | chosen | |
| Others | taskkit defaults | chosen / placeholder | |

Scene numbers: a2_stove.py (cooktop 0.46 x 0.40 x 0.04: estimate), the fixture knob (fixtures.KNOB: skirt 50.8 mm, fin, 0.15
N m running torque, OFF detent: estimates there), catalog saucepan_2qt (Hestan 2 qt listing: 0.857 kg, 352 mm overall).

## 6. Assumptions (= text.md "Ambiguities and readings")

1. Right hand only. 2. Off = within 10 deg of OFF, left there. 3. Burner first, then the pan (M7). 4. Inward = the
handle's end >= 2 cm inside the cooktop with the pan on it; side or back = full manner credit. 5. Turned on the
cooktop (lifting <= 2 cm), the pan ends on its burner. 6. The pan touched only by its handle. 7. Home = the t = 0 pose.

## 7. Lessons applied

The first layout (the pan on a front-right burner with its handle pointing at the person, the knob panel beside the
cooktop) put the turned handle's grip at class C / D (cross-body, far back); the scene was rebuilt (the cooktop right of
the midline, the pan on its front-left burner, the handle swung to the right / back-right) until every required contact
was class A or B. Every event is gated on the action it names; the knob's state is re-checked from its frame; manner
never gates the outcomes.

## 8. Feasibility status

Reach: knob A, handle at the start A, handle turned right A, turned back-right B (19 deg lean).
Scene: builds, audit clean, the knob holds its 150 deg start and the pan rests
(taskcheck). **No body has done any of it.** Open: the knob grasp was "not working" yet on the knob fixture's bench; turning a
0.86 kg pan on its burner with mu 1.0 (MuJoCo's max rule; stainless on glass-ceramic is lower) by a 0.17 m handle needs
~0.4 N m about the pan's axis (descriptive estimate).

## 9. Changes after review (2026-11-14)

- **The handle turned by any hand contact (rule (b) + AUTHORING rule 5 / section 14 hole 5).** Old: E6 (handle inward, X3 14 points) was searched
  only after E5 = a handle GRASP held 0.2 s, so a pan whose handle was pushed inward by an open hand lost X3, X4, X5,
  M7, M8, C5 (51.6, a probe), while a 0.3 s grasp then a push scored 95.2. The ADL asks only to "rotate the pot so the
  handle points toward the back". New: E5 = a right-hand link touches the handle (outside the rim radius); E6 = the
  handle inward (as before) after the pan turned while a right-hand link touched it on >= 50 % of its turning frames
  (yaw rate > 5 deg/s). The grasp is scored by C2 (now over the turning frames the hand touches the pan: an open-hand
  push scores 0) and C5 (slide before the grip closes, or until E6 if it never does). Fakes: `handle_nudged` 94.0 (C2
  only lost); `pushed_by_its_body` (palm inside the rim radius) 43.1: no E5 / E6, X3 0, C3 0.
- **Off within 10 deg (rule (c)).** Old: off = knob <= 5 deg. The knob's OFF detent spans 0-20 deg and its pull (0.15 N m) equals the
  knob's running friction, so a knob let go at 8-12 deg stays there: 64.1 in a probe. New: off <= 10 deg (half the
  detent). Fake `knob_rests_in_detent` (let go at 8 deg) 100.0. (Alternative: a detent torque above the
  running torque so the knob clicks into 0.)
- **C3 and the pan quarters of X6 need the pan touched / turned (section 14 hole 8).** C3 ("touches the pan only by its handle") was gated on E2 (the knob grip) and paid
  6 with the pan never touched; X6's "pan on its burner" and "hands off" quarters paid on an unmoved pan (knob only:
  50.4). New: C3 gated on any body-pan contact; those two X6 quarters need E6. Fake `knob_only` (the pan never touched) lists X3 and C3 at 0 and X6 at 1/4.
- Tests: tests/test_rubric_burner_off_pot.py (structure unchanged: 8 events; the exploit list grew by 3). No stored
  runs to re-score (no policy has run this task). The time band (full <= 10 s against an ideal ~8.4 s) is noted as
  tight; kept (it is the person's time, not the plan's).
