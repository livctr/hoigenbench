# Rubric: TEMPLATE, move a glass onto the placemat (task _template)

TEMPLATE (2026-11-14): the structure every task's rubric.md follows (docs/AUTHORING.md section 7). Text:
../text.md. Code: ../rubric.py (built on hoigenbench/taskkit/rubric.py). Fakes: ../fakes.py. Tests:
tests/test_taskkit_template.py (a real task: tests/test_rubric_<slug>.py).

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. Every check runs on the episode log only.

## 0. Primitives

**Logged**:
- entities `glass` (the catalog's drinking_glass, one free body), `table`, `chair`, `floor`, and the body links;
- no mechanism state (`extra/*`) in this task.

Contact rules (as drink_water): `c(link, obj)` = force > 0.5 N, cleaned into episodes (gaps < 30 ms merged, episodes
< 50 ms dropped); object-object and object-furniture contacts use 0.01 N.

**Scene constants**:
- table top `z_T` and polygon;
- the glass's mass, aabb and radius / height (constants objects.glass).

**Predicates** (hoigenbench.taskkit.rubric):
- `grasp(R, glass)` = K.grasped_by:
  1. a thumb link touches the glass;
  2. at least 2 long fingers touch it;
  3. the thumb's contact normal and the fingers' mean normal are at least 90 deg apart (forces from opposite sides; a
     palm pushing from one side fails).
- `held_up` = grasp + lifted at least 3 cm over its start and off every support + no other body part touching
  (K.held_lifted).
- `on_mat` = the glass's base centre inside the placemat polygon, base within 1 cm of the table top, tilt at most
  15 deg, stationary (0.5 s forward), touching the table (K.placed).

**Events** (first frame meeting the definition; undetected = infinity):

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist z > z_T |
| E2 | R grasps glass | grasp(R, glass) held ≥ 0.2 s |
| E3 | Glass lifted | after E2: held_up |
| E4 | Glass on the placemat | after E3: on_mat |
| E5 | Glass released | after E4: no right-hand contact for ≥ 0.2 s |
| E6 | R hand home | after E5: R wrist within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check → score |
|---|---|---|---|
| M1 | 6 | Phases in the stated order | fraction of E1<E2<E3<E4<E5<E6 |
| M2 | 2 | Stays seated | × p; pelvis on the seat ≥ 98 %, displacement ≤ 10 cm |
| M3 | 3 | "The left hand stays resting on the lap" | Gate E3; ramp(left wrist displacement; 5→15 cm), × 0 if it touches anything but the body |
| M4 | 3 | Person-like time | ramp(R onset → E6; 10→20 s) |
| M5 | 2 | "Reaches towards the glass" | ramp(path / straight line, onset → E2; 1.6→2.5) |
| M6 | 5 | Physically plausible motion | × p; joint limits, penetration, self-penetration, speed caps, reach LDLJ (5 checks) |
| M7 | 2 | "In one smooth movement" | LDLJ of the wrist over [E3, E4]: 0 at −12, full at ≥ −6 (placeholder) |
| M8 | 2 | "Returns to its original position" | Gate E5; ramp(end distance; 5→20 cm), halved if > 30 deg |

## 2. Contact (30)

| ID | Pts | Requirement | Check → score |
|---|---|---|---|
| C1 | 8 | Grasped and kept in the grasp until set down | 2/7: grasp held at E2; 5/7: ramp(miss over [E3, E4]; 5 %→50 %) |
| C2 | 5 | Person-like grip force | band(grip/load; 0 at 2.0, full 4.5–6.2, 0 at 12): sum of hand normal forces / m\|a − g\|, median over held-up frames |
| C3 | 6 | Only the right hand touches the glass, nothing else is touched | × p; allowed: R hand with the glass and the table top; the seated defaults; ramp(disallowed time; 0.1→1.5 s) |
| C4 | 4 | "Lets go" of the glass | binary: E5 |
| C5 | 4 | "Sets it down gently" | ramp(peak glass–table force within ±0.3 s of E4; 10→30 N) |
| C6 | 3 | Closes on the glass without pushing it first | ramp(glass displacement before E2; 1→5 cm) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check → score |
|---|---|---|---|
| X1 | 8 | The right hand alone picks it up | binary: E3 |
| X2 | 15 | Upright on the placemat (the success criterion) | binary: E4 |
| X3 | 7 | Stays in the hand from lift to placement | Gate X1. 0.5: the grasp holds on ≥ 95 % of (E3, E4). 0.5: the glass touches the table on ≤ 1 % of (E3, E4), not counting the final touchdown (settling until E4) |
| X4 | 10 | End state: upright on the placemat, on the table, hands off | Gate X1; three equal checks at the last frame |
| X5 | 5 | Carried upright | Gate X1; ramp(max tilt over [E3, E4]; 20→45 deg) |

## 4. Gating and anti-exploit

- **Doing nothing scores 0.**
  - M2, M6 and C3 are × p.
  - M3 is gated on E3; M8 on E5; X3–X5 on X1.
  - C1, C2, C4, C5 and C6 need their action's event.
- **Each event is gated on the action it names:**
  - E3 needs the grasp and the right hand alone (no push, flick or other hand);
  - E4 needs E3 first (sliding it there on the table never counts);
  - E5 needs E4; E6 needs E5.
- **Manner never gates the chain.** The wrap shape, the grip force, the path, the time and the smoothness are separate
  items.
- **The fakes** (../fakes.py `EXPLOITS`; each must lose what it imitates):
  - pushed onto the placemat;
  - the other hand;
  - slid on the table after grasping;
  - carried past the placemat;
  - knocked over at the end;
  - flicked.

  The manner fakes lose exactly their item: slow (M4), crushing grip (C2), left hand wanders (M3), tipped carry (X5,
  and M7), slammed down (C5).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Hold / lift | 0.2 s / 3 cm | chosen | as drink_water / tv_remote |
| Opposition | 90 deg | chosen | forces from opposite sides; kit default |
| Upright | 15 deg | chosen | "upright" |
| Placemat | 14 × 14 cm, 18 cm left | estimate | text.md |
| Time band | 10 / 20 s | derived / chosen | Alt Murphy et al. 2006 (J NeuroEng Rehabil 3:18, Table 2, V via tv_remote rubric.md): reach-grasp-transport-release-return of a glass 6.84 ± 1.00 s; mean + 3 SD ≈ 10 s |
| Grip band | full 4.5–6.2, 0 at 2 / 12 | derived / chosen | grip-load v2 (Flanagan & Wing 1997): two-digit GF/LF 2.25–3.1 × 2 for the whole hand sum (the whole-hand step is a labelled derivation) |
| Set-down force | 10 / 30 N | chosen | ~5 / 15 × the glass's weight; no data |
| Pushing before closing | 1 / 5 cm | chosen | r5 lesson 6: no pushing objects around before closing |
| Carry tilt | 20 / 45 deg | chosen | a full glass spills past ~45 deg (estimate) |
| Path, LDLJ, home, contact thresholds | as tv_remote | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings":
1. any opposing grasp counts for the events;
2. "gently" ≤ 10 N;
3. "on the placemat" = base centre inside, upright, still;
4. "original position" = the t = 0 wrist pose.

## 7. Lessons applied

- The roadmap v3 section 2.1 checklist is applied.
- The carry's table-touch half excludes the final touchdown. Without that, a real set-down, which touches the table
  before it is still, fails X3. T's QA finding: the same pattern is in tv_remote X2.

## 8. Feasibility status

- Reach: ../source/reach.yaml (taskcheck runs seated_reach).
- No body has run this template.
