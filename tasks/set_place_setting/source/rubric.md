# Rubric: set a place setting (ADL-011, task set_place_setting) - DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-011 ("Place the plate centered on the
placemat, the fork on the left, the knife on the right with the blade facing the plate, and the napkin under the
fork." Success: "Items arranged in a standard place setting on the placemat."). Text: ../text.md. Code: ../rubric.py.
Fakes: ../fakes.py. Tests: tests/test_rubric_set_place_setting.py. Feasibility: feasibility.md.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the drink_water / tv_remote split). Every check runs on the
episode log: body and object poses, per-link contact forces.

## 0. Primitives

**Logged**: link poses, object poses (`placemat`, `plate`, `napkin`, `fork`, `knife`), contact records (those five
entities, `table`, `chair`, `floor`). Body contact = force > 0.5 N, episodes merge gaps < 30 ms and drop episodes
< 50 ms; object-object / object-furniture contacts use 0.01 N (drink_water CHOICE 10). No mechanism state (no
articulated object).

**Scene constants** (constants.json): table top `z_T` and polygon; per object the catalog name (the rubric finds each
piece by it: placemat_rect, dinner_plate, folded_napkin, dinner_fork, table_knife_edged) and its `aabb` (object frame);
the plate's radius R = its aabb half-width (129 mm). The knife's cutting edge is its object +y side (catalog.d/A1.yaml).

**Derived signals**
- `held_by(piece)`: the hand (right or left) with >= 2 of its links (palm + phalanges) touching the piece (the one with
  more links if both).
- `supported(piece)`: the piece touches a non-body entity (table, chair, floor, placemat or another piece).
- `carried(piece)` = held_by and not supported.
- Placemat frame at a frame f: origin the placemat's centre, x its long axis (horizontal), y = z x x (away from the
  person). The goals are judged in it (CHOICE 2).
- `lies_flat(piece, tol)`: the piece's z axis within tol of vertical, either face up (a napkin or a utensil upside
  down still lies flat); the plate uses its tilt alone.
- Last touchdown: the first support contact after the piece's last carried frame. *Pushed* = the piece moved > 3 cm
  (xy) after its last touchdown (CHOICE 3). *Dropped* = no body link touched it in the 2 frames before its last
  touchdown and it was let go > 3 cm above where it landed (CHOICE 6).
- Per carry (first lift -> set-down; the final touchdown = the start of the support run that contains the set-down):
  the carrying hand (held_by at the lift), the pickup grasp (thumb link + long fingers touching at the lift), the
  impact speed (the piece's speed over the 3 frames before the final touchdown), intermediate stops (the carrying
  wrist slower than 2 cm/s for >= 0.2 s, after it first exceeded 5 cm/s, while the piece is > 3 cm from its final
  touchdown point), the peak summed force of the carrying hand on the piece, the fractions of the carry frames the
  piece is supported / held.

**Events.** Each event is the first frame that meets its definition; undetected = infinity.

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the table top |
| E2 / E4 / E6 / E8 | Napkin / fork / knife / plate lifted | `carried(piece)` held >= 0.2 s |
| E3 / E5 / E7 / E9 | ... set down | after its lift: no body contact with the piece for >= 0.2 s, while it rests still on a support |
| E10 | Hands home | after the last detected set-down: both wrists within 5 cm and 30 deg of t = 0, still |

Progress p = detected / 10.

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 4 | Pieces moved in an order the text allows | Fraction of 10 constraints: E1<E2, each lift < its set-down (4), E3<E5 (napkin laid before the fork is), E2/E4/E6 < E8 (every piece off the plate before it is lifted), all four set-downs < E10. |
| M2 | 2 | The person stays seated | x p. As drink_water M2. |
| M3 | 4 | A person-like time | Gate in the check: E10. ramp(T; 30 s -> 60 s), T = movement onset (either wrist > 5 cm/s for 0.1 s) -> E10. |
| M4 | 5 | "Carried ... in one smooth movement" (no stop-go) | Per piece (1/4 each): 0 intermediate stops -> 1, one -> 0.5, more -> 0; a piece never lifted -> 0. |
| M5 | 2 | The hand reaches to the stack directly | ramp(rho; 1.6 -> 2.5), rho = path / straight line of the first reaching wrist from onset to its first touch of a piece. |
| M6 | 4 | Physically plausible human motion | x p. As tv_remote M7 (joint limits + 2 deg, penetration <= 5 mm into every piece, the placemat, table, chair; self-penetration <= 5 mm; wrist <= 2 m/s, pelvis <= 0.3 m/s; first-reach LDLJ >= -9, placeholder). |
| M7 | 4 | "Both hands return to their original position" | Gate: a set-down. Mean over the hands of ramp(end distance of the wrist from t = 0; 5 -> 20 cm), halved if > 30 deg. |

## 2. Contact (30 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| C1 | 8 | Each piece "lifted, carried and set down" in the hand | Per piece 2: binary, the piece is set down, and between its lift and final touchdown a hand holds it on >= 98 % of frames and it touches a support on <= 1 %. |
| C2 | 8 | Picked up "between the thumb and fingers" | Per piece 2: binary, at its lift frame the lifting hand's thumb and >= 1 long finger touch it (an opposition: a pinch or lateral pinch, the usual pickup of flatware and plates: catalog grasps). |
| C3 | 4 | "Set down gently" | Per piece 1: ramp(impact speed; 0.25 -> 0.60 m/s). |
| C4 | 4 | A person-like grip force | Per piece 1: ramp(peak hand force on the piece while carried; napkin / utensils 10 -> 25 N; the plate 3x -> 6x its static rim-pinch need m g (2R/a - 1), a = 4 cm: 45 -> 89 N). |
| C5 | 6 | Only the hands touch the pieces; nothing else touched | x p. Allowed: either hand's links with the pieces, the placemat and the table TOP; forearms with the table top; pelvis / legs with the chair and floor; torso with the chair. Everything else adds to T_v; ramp(T_v; 0.1 -> 1.5 s). |

## 3. Manipulation (45 points)

All judged at the last frame, in the placemat frame, relative to where the plate ended. A piece pushed into place
(CHOICE 3) scores 0 on its item; a dropped / tossed piece half (CHOICE 6).

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| X1 | 10 | "The plate centred on the placemat" | Gate: E8. ramp(plate centre to placemat centre; 3 -> 6 cm) x [plate touches the placemat and tilt <= 10 deg]. |
| X2 | 6 | "The napkin to the left of the plate" (on the placemat) | Gate: E2. Binary: its footprint left of the plate's left rim line (+1 cm tuck), its centre within 15 cm of that line, within 8 cm of the plate's centre front-to-back, inside the placemat outline, lying flat (15 deg), not on the plate. |
| X3 | 10 | "The fork lying on the napkin, left of the plate, tines away" | Gate: E4. (0.5 on the napkin [contact and its centre over the napkin + 1 cm] + 0.25 tines away [its +x within 25 deg of the placemat's +y] + 0.25 its footprint left of the rim line) x lies flat (20 deg). |
| X4 | 10 | "The knife to the right of the plate, tip away, cutting edge facing the plate" | Gate: E6. (0.4 [footprint right of the right rim line - 1 cm, centre within 15 cm of it and within 8 cm front-to-back, touching the placemat] + 0.4 edge [its +y within 45 deg of the direction to the plate] + 0.2 tip away [25 deg]) x lies flat (20 deg). |
| X5 | 5 | "The finished setting" (the row's success criterion) | Gate: all four lifted. Binary: X1-X4 all at full score, no body link touches a piece, no piece on the floor or chair. |
| X6 | 4 | The placemat stays where it was | Gate: E9 with the plate touching the placemat (the plate set down onto it). ramp(placemat displacement; 2 -> 6 cm) x [turned <= 10 deg]. |

## 4. Gating and anti-exploit

- **Doing nothing scores 0** (test): hygiene items (M2, M6, C5) are x p; M7 and X1-X6 are gated on a set-down / lift
  doing nothing cannot fire; M1's constraints all fail; M3, M4, M5, C1-C4 need a lift / reach.
- **Each event is gated on the action it names**: a lift needs a hand's grasp (>= 2 links) with the piece touching
  nothing else, so a piece slid, knocked or scooped along the table never lifts (fake push_plate / push_all); a set-down
  needs the lift and a release.
- **Placement is the action, not the end pose**: a piece pushed > 3 cm along the table after its last carry earns 0 on
  its item (push_after_knife), a dropped / tossed one half (drop_plate, throw_napkin). The goal is judged relative to
  the placemat's own logged pose and the plate's final position.
- **Manner never gates outcomes** (AUTHORING rule 5): no thumb (no_thumb) loses only C2; crushing (crush) only C4;
  stop-go (stop_go) only M4; slowness (slow) only M3.
- **Order** only as far as the text and physics need it (CHOICE 4): knife first is free (test).
- **Either hand** may move any piece (CHOICE 1): the left hand doing the left side costs nothing (test).

## 5. Thresholds and their status

Labels: calibrated / derived / chosen / placeholder / estimate. Sources: V = opened and the number seen; V-cit = seen
in a secondary source; U = unverified.

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Held / lifted / set-down durations | 0.2 s | chosen | as drink_water / tv_remote |
| Object-object contact | 0.01 N | chosen | drink_water CHOICE 10 |
| Plate centred | full <= 3 cm, 0 at 6 cm | chosen | no data on how precisely people centre a plate by eye |
| Plate pull before its lift (PULL_M) | <= 12 cm | chosen | task v3: rim overhang up to 79 mm (a tested grasp used 67 mm); centre stays >= 5 cm on the table |
| Plate flat | 10 deg | chosen | |
| Napkin flat / utensil flat | 15 / 20 deg | chosen | the fork's handle bend is ~5 deg (catalog) |
| Alongside the plate | centre within 8 cm front-to-back | chosen | a 26 cm plate; the setting's depth 33 cm (Dimensions.com "Basic Table Setting", V) |
| Side pieces near the plate | footprint beyond the rim (1 cm tuck), centre <= 15 cm outside it | chosen | the basic setting is 38.7 cm wide (Dimensions.com, V): ~6.5 cm each side of a 26 cm plate |
| Pointing away | 25 deg | chosen | |
| Edge facing the plate | 45 deg | chosen | in effect "not reversed" |
| Fork over the napkin | its centre within the napkin + 1 cm | chosen | |
| Pushed into place | > 3 cm after the last carry | chosen | a person may nudge a piece into line |
| Dropped | let go > 3 cm above the landing point; half credit | chosen | |
| Placemat undisturbed | full <= 2 cm, 0 at 6 cm; <= 10 deg | chosen | |
| Stop | wrist < 2 cm/s for >= 0.2 s, outside the final 3 cm | chosen | stop-go motion reads as unnatural; no human data |
| Gentle set-down | full <= 0.25 m/s, 0 at 0.6 m/s | chosen | no data found for tableware set-down speeds |
| Grip force cap (napkin, utensils) | full <= 10 N, 0 at 25 N | chosen | people lift light objects with a grip of a few newtons (Westling & Johansson 1984, Exp Brain Res 53:277-284, U); a 31 g knife pinched 5 cm from its end needs ~1.7 N (derived) |
| Grip force cap (plate) | full <= 3x, 0 at 6x the rim-pinch need (45 / 89 N for the 279 g plate) | derived / chosen | statics of a rim pinch, thumb on the rim and fingers a = 4 cm under it (chosen): m g (2R/a - 1) = 14.9 N; 3x = the top of the chosen 1.2-3x grip / load band |
| Carry support / hold fractions | <= 1 % / >= 98 % | chosen | as tv_remote X2 |
| Time band | full <= 30 s, 0 at 60 s | derived / chosen | four reach-grasp-carry-place cycles at <= 7.5 s each: the closest timed sequence (reach, grasp, transport, use and return of a glass) takes 6.84 +- 1.00 s in 20 healthy adults (Alt Murphy et al. 2006, J NeuroEng Rehabil 3:18, Table 2, V as cited by tv_remote); 60 s chosen. Not calibrated on this task. |
| Path ratio, LDLJ, home, seated | as drink_water | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

Scene numbers: catalog.yaml (plate, fork: YCB, Calli et al. 2015 Table II, V) and catalog.d/A1.yaml (napkin, placemat,
knife edge: sources and estimates listed there).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Which hand: either, for any piece (CHOICE 1).
2. Order: napkin before the fork lies on it; pieces off the plate before it is lifted; otherwise free (CHOICE 4).
3. "Fork on the left", "knife on the right": the seated person's left / right, relative to the plate's final position;
   alongside it and within 15 cm of its rim (CHOICE 2).
4. "Blade facing the plate": the knife's edge side (+y) within 45 deg of the direction to the plate.
5. Utensils point away from the person within 25 deg (the standard setting).
6. "Napkin under the fork": the fork touches the napkin and its centre lies over it; the napkin's own orientation is
   not scored.
7. "Centered on the placemat": within 3 cm full credit, 0 at 6 cm; flat and resting on the placemat.
8. "On the placemat": the plate and knife touch it, the napkin's centre lies on it, the fork on the napkin; the
   placemat stays within 2 cm.
9. "Place": lifted in a grasp, carried, set down; pushed > 3 cm after the last carry = not placed (CHOICE 3); let go
   > 3 cm above its landing point = dropped, half credit (CHOICE 6).
10. "Original position": each wrist's t = 0 pose.

## 7. Lessons applied, and the fakes

| Lesson | How this rubric handles it |
|---|---|
| Feasibility first (drink_water 3-stroke rule) | Every contact reach-checked before the items: all class A (feasibility.md). |
| Gate every item on its action (CHOICE 12) | Lift = a grasp with the piece off every support; placement items need the lift and reject pushes. |
| Fake every event | fakes.py EXPLOITS (16 entries, all in the tests): push_plate, push_all, push_after_knife, drop_plate, throw_napkin, knife_reversed, fork_toward_person, fork_beside_napkin, plate_off_centre, plate_tilted, mat_dragged, stop_go, crush, no_thumb, slow, no_return. Plus do-nothing 0, ideal 100, left-hand and knife-first variants. |
| Cliff edges are chosen | The success criterion X5 (5 pts) is the only all-or-nothing item over the whole setting; each piece stands alone (X1-X4), and every manner item is per piece. |
| Speed, effort, stop-go unscored before | M3 time band, C4 grip cap, C3 gentle set-down, M4 stop-go. |
| One start is not a benchmark | perturbation.yaml: the stack as a group, 8 + 8 fixed starts. |

## 7b. Changes after review

1. C4 (case c): the 10 / 25 N cap applied to the plate's rim pinch, whose static need is 11-21 N (fingers
   3-5 cm under the rim). New: the plate's band is 3x / 6x its static need (derived above); the light pieces keep 10 /
   25 N. Test: plate_rim_need (a 28 N rim pinch) loses nothing.
2. X6 (hole): gated on "a lift", so lifting the napkin alone earned the placemat item. New gate: the plate
   set down onto the placemat (E9 touching it). Test: napkin_only (X6 gated).
3. The note for a piece never set down after a carry no longer says "moved nan cm".
4. Scene (rule (a), 2026-11-21;
   task v2): the plate is `dinner_plate_shell` (catalog.d/HM5i.yaml), the thin-walled stand-in of the same YCB plate
   (258 x 24 mm, 279 g; 2.5 mm shell, underside follows the top, 21 mm clear under the rim edge). The solid three-disc
   `dinner_plate` left only an 18 x 24 mm annulus under the rim, so the catalog's own carry grasp (fingers under the
   plate) could not be formed. No item or threshold moves. C4's band derivation re-checked: a = 4 cm (fingers 4 cm in
   under the lifted plate) is now formable (the solid plate allowed at most 2.4 cm), R = 129 mm unchanged, so the band
   stays 45 -> 89 N. Rest log rewritten (napkin / knife rest on the rolled edge at 24 mm; the fork lies in the well).
5. Text + rubric (2026-11-22, rule (b) with (a)
   evidence; task v3). Old: text.md said "nothing is pushed or slid across the table" for every piece, so the plate's
   rim pick had to be formed on a plate lying flat (no rubric item read a pre-lift slide). ADL-011's text asks only
   for the final arrangement; drawing a flat plate toward the table edge so the fingers get under its rim is a common
   way to pick it up (load_plate_dishwasher's counter uses the same reading). Evidence for
   (a): 7 slide-free attempts on the seated v4 body (palm-up entry cannot get
   the thumb to the rim, palm-down hook finds no table-clear fit, tilt + roll drops the plate, the left hand cannot
   reach the rim), while the catalog carry grasp works on a plate overhanging 67 mm (two runs, lift 78 mm, tilt
   <= 8 deg, audit OK). New: the plate may be drawn <= 12 cm (PULL_M) before its lift; farther = not placed (X1 0, as
   CHOICE 3's push). The first proposed 8 cm leaves only a 39 mm overhang (the near rim starts 41 mm from the edge), below
   the 67 mm shown, so 12 cm was set (79 mm; centre still 5 cm on the table). The other pieces' "not slid" and CHOICE 3
   are unchanged. Fakes: plate_pulled_to_edge (11 cm) 100.0; plate_slid_far (20 cm) X1 0, total 85.0.
6. Text only (2026-11-22, rule (b); task v4; no item
   or threshold changes). Old: text.md said "pick up the folded napkin by its near edge between the thumb and fingers".
   ADL-011 names no grasp site (it asks only for the final arrangement); "by its near edge" was the author's suggestion
   for the rigid stand-in (adaptation 4). Lifting a folded napkin from above with the thumb on one long edge and the
   fingers on the other (a palmar / two-finger prismatic pinch across its 85 mm width, within a healthy thumb-index
   aperture) is a common way people pick up a folded napkin or any thin flat rectangle. New: text.md l.12-14 + reading 11
   + adaptation 4 allow that pinch. C2 already read only a thumb + long-finger opposition at the lift frame, so no
   score moves (the 88.19 L3 reference uses that pinch).

## 8. Feasibility status (items nobody can pass yet)

- Kinematics: every pick and place contact is class A (arm only), also at the perturbed extremes (feasibility.md).
- No body has attempted the task. **Unverified on a body, i.e. every item from E2 on**: lifting a 6 mm napkin slab by
  its overhang, picking a utensil off a plate (the precision family's table-top pinch is the closest bench: its
  rates for flatware were low), the quarter turn of a utensil in the hand during the carry (an in-hand / wrist turn;
  the text says how: "turn it on the way"), a one-hand lift of a 26 cm plate by its rim (lateral pinch). Grip force and
  impact bands are chosen, not calibrated.
