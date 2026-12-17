# juice_straw (ADL-032 "Insert a straw into a juice box"): rubric specification

2026-11-14. Status: pending_physics (the light straw cannot carry the puncture force through a
pinch at dt 2 ms: source/feasibility.md section 2b). Implemented by tasks/juice_straw/rubric.py; tests
tests/test_rubric_juice_straw.py (fakes tasks/juice_straw/fakes.py). The ADL row: "Peel the straw off the box, tear open
the wrapper, extend the telescoping straw, and push it through the foil hole without squeezing the box." Success:
"Straw through the foil seal; box upright; no juice spilled."

100 = Motion 25 + Contact 30 + Manipulation 45 (the drink_water / tv_remote split).

## 0. Primitives

**Logged.** Objects `box` (kind juice_box) and `box_straw` (kind telescoping_straw), both built by one scene item
(hoigenbench/sim/objects/a5_juice.py). Entities: `box`, `box_foil` (the four petals), `box_straw` (outer tube),
`box_straw_inner`. Extra: `box_p<k>_{x, xp, broken, tau}` (k = 0..3; the shared breakaway law,
hoigenbench/sim/objects/_a5_breakaway.py), `box_straw_ext` (slide, m).

**Scene constants.** box: size, top_z, hole {centre_local, half, F_puncture_N}, foil {entity, petals, laws}, sleeve
{top_local}. straw: tip_local (its point), axis_local, ext_max, inner {entity}.

**Derived signals.**
- The straw's point and axis in the box's frame (from the logged poses).
- `tip_in_hole_xy`: the point inside the hole's square + 1 mm.
- `tip_inside(depth)`: the point >= depth below the box's top and inside the box's footprint.
- `hand_on_straw`: any hand link touches either tube (cleaned contact > 0.5 N).
- `pinch`: `K.grasped_by(side, straw, min_fingers=1)` for either hand (a thumb opposing >= 1 finger).
- `squeeze(side)`: (sum of the hand's normal-force magnitudes on the box - |their vector sum|) / 2 per frame: the force
  its opposing contacts press together (a one-sided push reads 0; AUTHORING s.14 hole 2).
- `push_up`: the NET force of the box and the foil on the straw along the box's up axis (records' outward normals).
- `n_broken`: the number of petals whose law reads broken.

**Events** (the first frame meeting the definition; undetected = infinity):

| ID | event | definition |
|---|---|---|
| E1 | A hand up | a palm above the table top |
| E2 | Straw pinched | `pinch` held 0.2 s |
| E3 | Straw out of the sleeve | after E2: the point >= 2 mm above the sleeve's top and a hand on the straw |
| E4 | Straw extended | after E3: the slide >= 90 % of its travel; in the extension window (from the last frame <= 50 %) each tube is touched by a hand at some frame and the straw touches nothing but hands on >= 90 % of the frames |
| E5 | Aimed | after E3: the point in the hole, 4 mm below to 10 mm above the foil, the straw within 30 deg of the box's vertical, a hand on it |
| E6 | Foil pierced | after E3: the first petal break, accepted only if within +-0.1 s the straw presses the foil with >= 0.5 x 8.83 N, its point is in the hole, a hand touches the straw and no body link touches the foil; a break before E3 is never accepted |
| E7 | Pushed in | after E6: the point >= 2 cm below the top inside the box, a hand on the straw |
| E8 | Released | after E7: no hand on the straw for 0.2 s, the point still >= 1 cm inside |
| E9 | Hands home | after E8: both wrists within 5 cm / 30 deg of their start, hands off the box and the straw, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check -> score | gate |
|---|---|---|---|---|
| M1 | 4 | phases in the stated order | fraction of E1<E2<...<E9 that hold | none |
| M2 | 2 | stays seated | K.check_seated | x progress |
| M3 | 4 | "holds the straw upright, pushes it straight down" | mean straw tilt over [E5, E7]: full <= 10 deg, 0 at 30 | E6 |
| M4 | 3 | person-like time | E1 (a hand up) -> E9: full <= 25 s, 0 at 45 s | none |
| M5 | 2 | the hand reaches for the straw | path ratio of the hand that pinches at E2 | none |
| M6 | 5 | plausible human motion | K.check_plausibility (box, straw) | x progress |
| M7 | 3 | right hand returns | K.check_home(R) | E8 |
| M8 | 2 | left hand returns | K.check_home(L) | E8 |

## 2. Contact (30)

| ID | pts | requirement | check -> score | gate |
|---|---|---|---|---|
| C1 | 6 | the straw pinched from the sleeve to the box | `pinch` share of [E3, E7] (at E2) | none |
| C2 | 7 | "without squeezing the box" | peak `squeeze` of either hand from E1: full <= 6 N, 0 at 15 N | E6 |
| C3 | 4 | a person-like push | peak `push_up` from E6 - 0.5 s to the let-go E8 (at least E6 + 0.5 s; section 7): full <= 15 N, 0 at 30 N | E6 |
| C4 | 4 | the box stays put while the straw goes in | box slide over [E5, E7]: full <= 1 cm, 0 at 3 cm; halved past 10 deg tilt | E6 |
| C5 | 5 | nothing else touched; no finger on the foil | K.check_allowed_contacts: hands on the box, the straw tubes, the table top | x progress |
| C6 | 4 | the straw not dropped or laid down | straw-table / floor contact time after E3: full 0 s, 0 at 1 s | E3 |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score | gate |
|---|---|---|---|---|
| X1 | 6 | the straw taken out of its sleeve | E3 | none |
| X2 | 7 | the straw extended | E4 | none |
| X3 | 16 | **"straw through the foil seal"** (the success criterion) | E6 and E7: full; E6 without E7: half | none |
| X4 | 6 | "box upright" | half: peak tilt <= 15 deg over the episode; half: upright <= 10 deg at the end, on the table, within 3 cm of its start | E6 |
| X5 | 5 | "no juice spilled" (proxy) | peak box tilt after E6: full <= 30 deg, 0 at 60 | E6 |
| X6 | 5 | end state | at the last frame: the point >= 1 cm inside the box (half), untouched (quarter), box upright (quarter) | E7 |

## 4. Gating and anti-exploit

- **Doing nothing scores 0** (the progress items multiply by 0; every box item is gated on E6).
- **The puncture is re-checked, not trusted** (E6): the petals' flags count only with the straw's point in the hole,
  pressing the foil with >= half the sourced puncture force, a hand on the straw and no body link on the foil. Fakes:
  `flag_only`, `poke_foil`, `beside_hole`, `light_push`, `dropped_in`.
- **Outcome not gated on grasp manner** (rule 5, hole 5): E3, E6 and E7 need a hand touching the straw, not a pinch; the
  pinch is scored in C1. Extension and puncture are separate (reading 8): `not_extended` keeps E6 / E7.
- **Recurring holes (AUTHORING s.14):**
  1. touch-gated items: C2, C3, C4, X4 and X5 are gated on the re-checked puncture E6, not on a touch (`held_no_push`:
     all five 0);
  2. summed force magnitudes: C2 uses the squeeze decomposition, C3 the NET push along the box's axis (`squeezed`
     loses only C2);
  3. summed |increments|: none used (the slide and tilts are levels and peaks);
  4. release = last touch: E8 is the first 0.2 s with no hand on the straw after E7 (`tap_after_release`: still >= 95);
  5. outcome gated on manner: see above;
  6. interpenetrating starts: one scene item builds the box and its straw, only the box moves (perturbation.yaml);
  7. a goal reached by an uncarried object: E6 and E7 need a hand on the straw (`dropped_in`);
  8. free points: X4 / X5 / X6 / C2-C4 are gated on E6 / E7.
- **The other hand:** reading 1 lets either hand do the straw (`left_hand_straw` >= 90).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| puncture force | 8.83 N | derived (V-cit) | US 8,464,888 B2 (Google Patents text): straw puncture of an Al-foil laminate straw cap, 4 mm straw, 100 mm/min, strograph; the carton's own laminate is not measured (U) |
| re-check share of it | 0.5 | chosen | 60 Hz sampling of a ~ms break (as split_pill) |
| hold | 0.2 s | chosen | as drink_water / tv_remote |
| out of the sleeve | point 2 mm above its top | chosen | geometry |
| extended | 90 % of 45 mm | chosen | the click sits in the last 8 mm |
| aim box | hole + 1 mm; -4..+10 mm; 30 deg | chosen | geometry |
| inserted | 2 cm below the top | chosen | well past the foil |
| squeeze | full 6 N, 0 at 15 N | chosen | holding the 0.21 kg box needs m g / (2 x 0.5) = 2.1 N per side (derived; friction 0.5 estimate); no data on the squeeze that pushes juice out |
| push | full 15 N, 0 at 30 N | chosen | the foil needs 8.83 N |
| straw tilt (M3) | 10 / 30 deg | chosen | |
| box upright | 15 deg peak, 10 deg end, 3 cm | chosen | |
| spill proxy | 30 / 60 deg after the puncture | chosen | the juice is not simulated |
| box steady (C4) | 1 / 3 cm, 10 deg | chosen | as split_pill |
| time | full 25 s, 0 at 45 s | estimate / chosen | ~3 s draw + 3 s extend + 3 s regrasp + 4 s aim-push + 3 s return; no timed data |
| object-furniture contact | 0.01 N | as drink_water | |

## 6. Assumptions from ambiguous text

The same numbered list as text.md "Ambiguities and readings" (1 which hand; 2 out of the sleeve; 3 extended; 4 through
the foil; 5 without squeezing; 6 upright; 7 no spill; 8 extension and puncture separate; 9 end state; 10 original
position). Alternatives: a straw pushed in collapsed still passes the success criterion (X3) and loses X2; a straw
pushed by the thin upper tube collapses on its friction fit (a physical outcome, not a rule).

## 7. Lessons applied, and the fakes

drink_water's 0.01 N object contacts and its rule on the action that fires an event, tv_remote's mechanism
re-check (the foil flags never trusted alone), the template's carry rule (no carry item here), the eight recurring
holes (section 4). EXPLOITS (fakes.py): poke_foil, flag_only, beside_hole, dropped_in, light_push, held_no_push,
not_inserted, not_extended, squeezed, tipped_after, knocked_over_end, leaning_push, tap_after_release,
left_hand_straw, slow, no_return.

### C3 reads the push to the let-go (2026-11-16; AUTHORING 14 hole 24)

- Old: C3 ("a person-like push") read the peak straw push within +-0.5 s of E6 (the puncture). The text has the person
  push the straw on "about 3 cm or more into the box", and the hand stays on the straw to E8 (~0.95 s after E6 in the
  success fake), so a ram of the straw into the box in that span was never read.
- New: the window runs from E6 - 0.5 s to the let-go E8 (at least E6 + 0.5 s; to the end of the log if never
  released). Thresholds unchanged (15 / 30 N).
- Fake `rammed_after_pierce` (35 N straw-box push 0.6-0.75 s after E6, the hand still on): 100.00 -> 96.00 (C3 4 -> 0);
  success and the other fakes unchanged.

## 8. Feasibility status

**pending_physics.** The 0.5 g straw (catalog estimate) cannot carry the 8.83 N puncture force from a pinch into the
foil at dt 2 ms (the rig, source/feasibility.md section 2b); the timestep and the
sourced mass are kept. The rubric is written against the designed law and tested on synthetic logs. No policy has run this
task; every item from E2 on is unpassed. The hard parts:
- a pinch of a 5 mm, 0.5 g straw out of a narrow sleeve (the precision family's held-out success on thin rods is low);
- the two-handed extension in mid-air, and the regrasp by the lower tube;
- aiming a 5 mm point into a 7 mm hole with the seated body's hand.
