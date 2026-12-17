# Rubric: peel a carrot (ADL-050, task peel_carrot), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-050:
- Text: "Open the drawer and take the peeler, hold the carrot by one end, and peel strokes away from your hand until
  the skin is removed, rotating as you go."
- Success criterion: "Most of the carrot's skin removed; peelings on the board."

Files: text ../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_peel_carrot.py.
Mechanism kind M0: a rigid carrot and a swivel peeler on a real hinge.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged.**
- Link and object poses: `board`, `carrot`, `peeler`.
- Contacts: entities `carrot`, `peeler` (handle and frame), `peeler_blade` (the swivelling blade), `board`, `table`,
  `chair`, `floor`.
- No mechanism state is logged.

**Scene constants** (a5_kitchen.py): the carrot's `length`, `r_crown`, `r_tip`; the peeler's `blade.entity`.

**Derived signals.**
- **Blade track.** Per frame, from the blade-carrot contact records:
  - the summed normal force F;
  - the force-weighted contact point in the carrot frame, as the axial position s from the crown and the azimuth phi;
  - the axial sliding speed v = ds/dt (only between consecutive contact frames).
- **Left hand on the carrot.** Whether a left-hand link touches the carrot, and the mean s of those contacts.
  - `held_end` = the end nearest that mean.
  - `holds_by_end` = the left contacts lie within 6 cm of an end.
- `grip_peeler` = `grasped_by(R, peeler)` with >= 2 long fingers.
- `cutting` = F >= 1 N & |v| >= 2 cm/s & grip_peeler & the left hand touches the carrot.
- **Coverage.**
  - The grid is 1 cm along the axis x 15 deg around it, over the peelable surface: from 3 cm past the held end to the
    other end.
  - Each cutting frame marks the cells at its s whose azimuth lies within +-(STRIP_W / 2) / r(s) of phi, with
    STRIP_W = 15 mm.
  - coverage(t) = the share of marked cells, cumulative.
- `stroke_len(t)` = the cumulative |v| dt over cutting frames.

**Events.** Each event is the first frame that meets its definition.

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist above the table top |
| E2 | R grasps peeler | grip_peeler held 0.2 s |
| E3 | Peeler lifted | after E2: >= 3 cm up, off its support, the right hand alone on it |
| E4 | L holds the carrot by one end | holds_by_end & grasped_by(L, carrot, >= 1 finger), held 0.2 s |
| E5 | First peeling stroke | after E3 and E4: 3 cm of cutting stroke |
| E6 | Carrot peeled | after E5: coverage >= 75 % |
| E7 | Peeler put down | after E5 (or E3): on the table or board, still, untouched 0.2 s |
| E8 | Carrot left on the board | after E5 (or E4): on the board, still, untouched 0.2 s |
| E9 | Hands home | after E7 and E8: both wrists home 0.2 s |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order | Fraction of 9 constraints: E1<E2<E3<E5, E4<E5, E5<E6<E7, E5<E8, E7<E9, E8<E9 |
| M2 | 2 | Seated | x p. Kit check_seated |
| M3 | 5 | "Peel strokes away from your hand" | Gate E5. The share of cutting stroke length moving towards the held end: ramp(10 % -> 40 %) |
| M4 | 3 | Person-like time | ramp(onset -> E9; 45 s -> 90 s) |
| M5 | 2 | Reaches for the peeler | Path ratio 1.6 -> 2.5 (onset -> E2) |
| M6 | 5 | Plausible motion | x p. Kit check_plausibility (carrot, peeler, board) |
| M7 | 2 | R hand home | Gate E7. Kit check_home(R) |
| M8 | 2 | L hand home | Gate E8. Kit check_home(L) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | Power grasp on the peeler from pickup to put-down | 2/7 at E2 + 5/7 ramp(miss; 5 % -> 50 %) over [E3, E7] |
| C2 | 6 | "Hold the carrot by one end" while peeling | Gate E5. The share of cutting frames with holds_by_end: full >= 90 %, 0 at <= 50 % |
| C3 | 5 | A gentle stroke force | Gate E5. ramp(median F over cutting frames; 15 N -> 30 N) |
| C4 | 4 | The blade never touches the holding hand | Gate E5. ramp(time of blade contact with left-hand links; 0 -> 0.5 s) |
| C5 | 5 | Nothing else touched | x p. Kit allowed contacts: R hand on the peeler, table top and board top; L hand on the carrot, table top and board top; seated defaults |
| C6 | 4 | "Rotating as you go" | Gate E5. The carrot's total turn about its own axis over [E5, E7]: ramp(90 deg -> 270 deg) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | The right hand picks up the peeler | Binary: E3 |
| X2 | 5 | The left hand holds the carrot by one end | Binary: E4 |
| X3 | 18 | Most of the skin removed (the proxy) | min(1, coverage / 0.75) at the end |
| X4 | 6 | The carrot stays on the board | Gate E4. ramp(share of frames after E4 with carrot-table or carrot-floor contact; 1 % -> 10 %) |
| X5 | 5 | End state: the peeler down, released | Gate E3. 0.5 down + 0.5 also untouched |
| X6 | 5 | End state: the carrot on the board, released | Gate E4. 0.5 on the board + 0.5 also untouched |

## 4. Gating and anti-exploit

- **Gates and multipliers.**
  - Gated: M3, M7, M8, C2, C3, C4, C6, X4, X5, X6.
  - x p: M2, M6, C5.
  - Doing nothing scores 0 (fake test; the real null run in taskcheck).
- **Coverage needs the action it names.** Coverage counts only frames in which:
  - the BLADE entity presses on the carrot (not the handle or the frame);
  - it presses with >= 1 N;
  - it slides along the carrot;
  - the right hand holds the peeler and the left hand holds the carrot.
- **The fakes (fakes.py EXPLOITS).**
  - These earn X3 = 0 and fire neither E5 nor E6:
    - a light touch (0.3 N);
    - the handle rubbed along the carrot;
    - the carrot never held.
  - Never turning the carrot leaves about 26 % coverage: no E6, and C6 = 0.
  - Manner fakes lose only their item: strokes towards the hand lose M3; 40 N strokes lose C3.
  - The blade on the holding hand loses C4.
- **Strokes in either direction peel.** The direction is judged by M3 only, so manner never gates the outcome.

## 5. Thresholds and their status

Status labels: calibrated, derived, chosen, placeholder, estimate (as tv_remote). Source labels: V / V-cit / U.

| Threshold | Value | Status | Basis |
|---|---|---|---|
| "Most of the skin" | 75 % of the peelable surface | chosen | "most" > 50 %; people leave the held end. |
| Strip width per stroke | 15 mm | estimate | A 46 mm swivel blade on a 2.5 cm carrot bites across roughly a 1-2 cm strip. Not measured. |
| Peeling force threshold | >= 1 N | chosen | The rig shows 1-6 N blade force under a 6 N push (feasibility.md). |
| Force cap (C3) | 15 N full, 0 at 30 N | chosen | No data on peeling forces. |
| Sliding speed | >= 2 cm/s | chosen | A stroke, not a stationary press. |
| Peelable region | 3 cm past the held end to the far end | chosen | The hand covers the held end. |
| "By one end" | contacts within 6 cm of an end | chosen | A hand's width. |
| Away share (M3) | <= 10 % towards full, 0 at 40 % | chosen | |
| Rotation (C6) | 270 deg full, 0 at 90 deg | chosen | Three quarters of a turn reaches all sides with ~90 deg strips. |
| Blade on the holding hand (C4) | 0 s full, 0 at 0.5 s | chosen | Safety. |
| Time band (M4) | 45 s full, 0 at 90 s | estimate / chosen | About 10-15 strokes of ~1.5 s plus turns, pickup and put-down: ~30 s. Not timed on people. |
| Grip, home, path, plausibility, contacts | kit defaults | chosen / placeholder | drink_water CHOICE 6, 7, 10; tv_remote |

**Scene numbers.**
- Carrot: 180 mm long, radius 14 -> 5 mm, 61 g. The mass is USDA FoodData Central's medium raw carrot (V-cit); the
  radii are estimates.
- Peeler: handle radius 11 mm, 108 mm long, 40 g total (catalog estimates). Swivel range +-35 deg with a 0.003 N m/rad
  spring (estimates). The blade stands 3 mm proud of the frame (estimate).
- Board: the catalog's cutting_board (380 x 250 x 15 mm, 1.0 kg; estimate / derived).
- Friction: vegetable on wood 0.5 (estimate), steel 0.4 (handbook range, U).

## 6. Assumptions from ambiguous text

As text.md:
1. Left holds, right peels.
2. "By one end" = within 6 cm of an end.
3. Strokes away from the holding hand (manner).
4. "Most" = 75 % of the peelable surface.
5. "Rotating as you go" = >= 270 deg total turn.
6. Gentle force, <= 15 N median.
7. The blade never on the holding hand.
8. "Original position" = the t = 0 wrist pose.

## 7. Lessons applied

- **Reach-check before items.** All contacts are class A or B (feasibility.md). The first layout (the carrot across
  the board, the handle along the table's depth) made the stroke unreachable (class D). The scene was turned so the
  handle runs across a carrot that points away from the person: the power grasp then has the forearm pointing
  forward.
- **A mechanism rig** (the swivel blade drawn along the carrot) before any item uses blade contact.
- **Manner never gates the outcome.** M3 (direction) and C3 (force) are separate from X3.
- **One fake per event**, plus targeted manner fakes (section 4).

## 8. Feasibility status (items nobody has passed yet)

No policy has run this task. Every item from E2 on is unverified on a body. The specific risks:
- **Pressing a 46 mm blade on a 2.5 cm round carrot while drawing it.** The rig keeps blade contact on 99.5 % of a
  stroke with the handle level. Rolled 20 deg about its axis, a frame rail touches first and the blade carries
  almost nothing. So the hand must keep the peeler within about 15 deg of level.
- **The left-hand rotation of the carrot between strokes** (in-hand or by rolling it on the board) is unproven on
  this hand.
- **The pickup at the table's right side** is class B (a moderate lean).

## 9. Changes after review (2026-11-14)

The task is a draft; these are author revisions, numbered for the record.

**CHOICE PC-1: C6 scores the range of the signed roll (MODERATE hole).**
- Old rule: C6 summed the ABSOLUTE per-frame roll increments of the carrot over [E5, E7]. A probe: the carrot
  rocked +-20 deg at 1.5 Hz and never turned = 2824 deg, C6 full (86.2 total); roll noise of 0.2 deg / frame alone
  reaches the 270 deg full mark.
- New rule: the range (max - min) of the carrot's signed roll about its own axis over [E5, E7], read from the
  orientation relative to E5 (swing-twist, path-independent) and unwrapped. Rocking +-20 deg = 40 deg -> C6 0; the
  success log's 11 x 30 deg turns = 330 deg -> full.
- Fake `rocked` added to EXPLOITS (C6 0, E6 not fired).

**CHOICE PC-2: E5 needs one stroke of 3 cm net travel (minor hole).**
- Old rule: E5 = 3 cm of summed |v| dt over cutting frames, which a flickering contact point could build without a
  stroke.
- New rule: E5 = the first frame at which one run of consecutive cutting frames has moved the blade's contact >= 3 cm
  along the carrot from where the run began.

**Perturbed starts h1 / h6.** The peeler's blade tip lay 2 cm from the board's right edge and both moved
by up to 3 cm, so h1 started with the tip inside the board (launch: 867 mm, 179 deg) and h6 touching it (16 deg).
The peeler now lies at [0.42, 0.20] (5 cm gap) and the board / peeler x ranges are +-2 cm (worst case 1 cm gap); the
drawn x offsets were scaled by 2/3. reach.yaml added (the handle centre moved to x 0.366).

**CHOICE PC-3: coverage counts only frames of real strokes (minor hole; 2026-11-14).**
- Old rule: X3's swept surface counted every cutting frame (force >= 1 N, contact sliding >= 2 cm/s, hands on the
  peeler and the carrot). The flicker: a contact point jumping back and forth in place passes
  the speed test on every frame. PC-2 closed it for E5, but the coverage still counted those frames: the fake
  `flicker` (the peeler resting at mid-length, its contact point flickering +-8 mm per frame, the carrot turned
  between "strokes") earned X3 3.2 of 18 with E5 never firing.
- New rule: a cutting frame sweeps the surface only if it belongs to a stroke: a run of consecutive cutting frames
  whose contact gets >= 3 cm along the carrot from where the run began (E5's rule; `stroke_runs` in rubric.py). Real
  peeling strokes run 4-13 cm in the success log.
- Fake `flicker` added to EXPLOITS: E5 and E6 not fired, X3 0. Success log unchanged (all 18 tests pass). No stored
  runs (no policy has run this task), so nothing to re-score.
