# Rubric: make the bed (ADL-031, task make_bed), pending_physics

2026-11-14. Source row: tasks/adl_library.csv ADL-031 ("Pull the comforter up to the head of the bed,
smooth it flat, and place the pillow centered at the head." Success: "Comforter covers the mattress evenly; pillow
centered at the head."). Text ../text.md, code ../rubric.py, fakes ../fakes.py (the planned comforter grafted onto the
real rest frame), tests tests/test_rubric_make_bed.py, feasibility.md. 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: object `pillow` (rigid); planned object `comforter` (centroid frame) and extras comforter_cover_frac,
comforter_flat_rms_m, comforter_overhang_l_m / _r_m, comforter_head_gap_m, comforter_floor_frac; entities `bed`,
`bed_mattress`, `pillow`, `comforter`, `floor`; extra/stance_*. Derived: `even` (CHOICE 1), palm strokes (palm travel
while touching the comforter), `pillow_ok` (CHOICE 3: centre in the constants' pillow zone, tilt <= 20 deg, on the bed,
untouched).

| ID | Event | Definition |
|---|---|---|
| E1 | Comforter taken | a hand on the comforter >= 0.2 s |
| E2 | Comforter pulled up | centroid >= 40 cm toward the head with hands on it; then even (cover >= 90 %, overhangs within 10 cm, head gap <= 30 cm) |
| E3 | Smoothed flat | after E2 and >= 20 cm of palm strokes: RMS <= 3 cm |
| E4 | Pillow placed | after the pillow is first handled: pillow_ok for 0.5 s |
| E5 | Hands off | after E3 and E4: no body contact with comforter or pillow for 1 s |

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order | fraction of E1<E2, E2<E3, E3<E4, E4<=E5 |
| M2 | 8 | No fall | x p. pelvis never below 0.60 m (walking: the static stance's step rule does not apply) |
| M3 | 3 | Person-like time | ramp(onset -> max(E3, E4); 60 -> 120 s) |
| M4 | 2 | Direct reach | path ratio to the comforter, 1.6 -> 2.5 |
| M5 | 2 | Arm hangs again | gate E5 |
| M6 | 6 | Plausible motion | x p |
| C1 | 7 | Comforter gripped with the fingers | fraction of [E1, E2] with finger contact; ramp(70 % -> 30 %) |
| C2 | 6 | "Smooth it flat" with palm strokes | ramp(palm stroke travel after E2; 0.4 m -> 0) |
| C3 | 6 | Pillow picked up, not pushed | binary: held lifted in a grasp, or between both hands |
| C4 | 6 | Only hands / forearms touch the bedding | x p. taskkit allowed contacts: hands / forearms with the comforter, pillow, mattress top; feet with the floor |
| C5 | 5 | No leaning or kneeling on the bed | gate E1. ramp(peak body force on the bed; 60 -> 200 N) |
| X1 | 15 | **Comforter covers the mattress evenly** (end) | binary: even at the last frame, pulled up by the person, no fall |
| X2 | 10 | Smooth (end) | ramp(RMS at the end; 3 -> 8 cm), only after E2 |
| X3 | 12 | **Pillow centred at the head** (end) | binary: pillow_ok at the last frame |
| X4 | 4 | Nothing on the floor | gate E1. comforter floor fraction <= 5 % and the pillow off the floor |
| X5 | 4 | The made bed is left alone | binary E5 |

Gating and fakes (tests): doing nothing 0 (the pillow starts off the zone). `comforter_moves_by_itself` loses E1-E3,
X1 / X2; `pulled_up_lopsided` never reaches E2 (X1 0); `never_smoothed` never reaches E3; `pillow_off_centre` loses
E4 / X3; `pillow_pushed` loses C3; `comforter_half_on_the_floor` loses X4; `fell` loses M2; kneeling on the bed loses
C4 and C5.

Thresholds: cover 90 %, symmetry 10 cm, head gap 30 cm, pull 40 cm, flatness 3-8 cm, pillow zone (bed.py: +-10 cm,
20-45 cm from the headboard), tilt 20 deg, stroke 20 cm, floor 5 %, bed force 60-200 N, fall 0.60 m, time 60-120 s: all
chosen. Scene numbers: bed.py (queen size V-cit; heights estimates), catalog.d pillow_rigid (sizes V-cit, mass
estimate).

Assumptions (= text.md): 1. pulled up >= 40 cm, top edge <= 30 cm from the headboard; 2. even cover; 3. smoothed by
palm strokes to <= 3 cm RMS; 4. pillow centred, flat, picked up; 5. manner and care, walking allowed; 6. arms hang
again.

Feasibility: pending (walking and cloth). Every item unpassed.

## 9. Changes after review (2026-11-14, AUTHORING s.14)

- **CHOICE 5 (bug).** "Pulled" needed hands on the comforter on > 20 % of ALL frames since the episode start
  (pillow placed first = 34.0). Now: a hand on it on >= 50 % of the frames in which its centroid moves (> 2 cm/s), up
  to the 40 cm.
- **Starts (s.14 hole 6; --qa --starts FAIL at s3 / h4: the pillow's corner 38 / 24 mm into the
  headboard).** The pillow starts 5 cm footward (y 1.57); every start's corner gap to the headboard computed (min
  12 mm, none redrawn).
- **CHOICE 6 (rule (b)/(c)).** E2 / X1's head gap 0.30 -> 0.60 m (the text's "a little below where the pillow
  goes": pillow depth 0.51 m + ~10 cm).
- **CHOICE 7 (hole 3: rubbing +-1.5 cm at 2 Hz = 0.81 m of strokes).** Strokes = the net horizontal sweep
  of each palm-contact run, counted when >= 10 cm. Fake `rubbing_in_place`: E3 not fired, C2 0.
- **CHOICE 8 (chain).** E3, C2 and X2 are searched after the pull (pulled()), not after E2's evenness;
  C3's two-hand pick-up must last 0.2 s.
