# Rubric: change the bulb in a table lamp (ADL-083, task lamp_bulb), DRAFT (pending_physics until the thread landed: section 9)

2026-11-14. Source row: tasks/adl_library.csv ADL-083 ("Remove the lampshade, unscrew the old
bulb, screw in the new bulb until snug, and replace the shade." Success: "New bulb screwed in; shade back on; old bulb
set aside."). Text: ../text.md. Code: ../rubric.py (on hoigenbench.taskkit.rubric). Fakes: ../fakes.py. Tests:
tests/test_rubric_lamp_bulb.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. **Pending physics:** the E26 thread is not simulated
(source/feasibility.md section 3); the unscrew / screw events read the planned thread signals and re-check them from
the poses; in today's scene those events cannot fire (fake `no_thread_today`).

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object poses `lamp`, `shade`, `old_bulb`, `box`, `new_bulb`; contact records
(those entities, `table`, `chair`, `floor`, body links). Planned (the thread): `extra/<bulb>_thread_engaged` (0/1),
`extra/<bulb>_thread_angle` (rad; 0 seated, phi_eng free), `extra/<bulb>_thread_h` (m), per bulb, as the bottle's
thread logs them for its cap. Contact rules as drink_water (0.5 N body, 0.01 N object-object).

**Scene constants** (table_lamp.py, grasp catalog): the socket (rim, seat, axis in the lamp frame; bore 28 mm; depth
24 mm), the harp (top washer, stud), the shade (height 0.20 m, top radius 0.11 m, hub centre), the carton (wall height
60 mm), the bulbs (catalog light_bulb_a19: base 0-25 mm, neck 25-50 mm, globe centre 80 mm). The thread's phi_eng is
read from constants objects.lamp.thread once it exists (planned 2.5 turns, an estimate).

**Derived signals**
- *socket frame* per frame from the lamp's pose; for each bulb: `h` (its base contact above the seat along the axis),
  `off` (from the axis), `tilt` (from the axis), `twist` (unwrapped turn about the axis, + counter-clockwise from above).
- *shade hub*: its offset from the stud axis and height above the washer.

**Grasp predicates**
- `bulb_grip(bulb)`: K.grasped_by(R, bulb, >= 1 finger, opposition) with the thumb and a finger touching the
  globe (contact height >= 45 mm in the bulb frame).
- `shade_grip`: K.grasped_by(R, shade, >= 1 finger, thumb or palm opposing): a rim pinch.

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist z > table top |
| E2 | Shade lifted off | shade_grip, hub >= 2 cm above the washer, no shade-lamp contact, held >= 0.2 s |
| E3 | Shade set aside | after E2: upright (<= 20 deg) on the table, >= 15 cm from the lamp's axis, still, then released |
| E4 | Old bulb gripped | after E3: bulb_grip(old) held >= 0.2 s |
| E5 | Old bulb unscrewed | after E4: its thread signal falls engaged -> free with the grip on (+-3 frames), the poses show >= 80 % of phi_eng turned counter-clockwise since E4, then the base >= 1 cm above the rim in the grip |
| E6 | Old bulb set aside | after E5: still, resting on the table or in the carton, >= 12 cm from the socket's axis, then released |
| E7 | New bulb out of the carton | bulb_grip(new), base >= 2 cm above the carton's walls, not touching it |
| E8 | New bulb engaged | after E7: its thread signal rises with the bulb coaxial (<= 3 mm, <= 10 deg) in the grip (+-3 frames) |
| E9 | New bulb snug | after E8: thread angle <= 15 deg (v6; was 3), base within 1.5 mm of the seat, coaxial, after >= 80 % of phi_eng clockwise |
| E10 | Shade replaced | after E9: hub on the stud (<= 5 mm off, washer +-5 mm), still, then released |
| E11 | R hand home | after E10: R wrist within 5 cm and 30 deg of t = 0, stationary |

Progress p = detected / 11.

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in the stated order | Fraction of 10 constraints: E1<E2<E3<E4<E5<E6<E8, E7<E8, E8<E9<E10<E11. |
| M2 | 2 | Stays seated | x p. K.check_seated. |
| M3 | 6 | The lamp stays put (implied: a lamp is steadied, not dragged or tipped) | Gate E2. ramp(base slide; 1 -> 5 cm) x (1 if max tilt <= 3 deg, 0.5 if <= 9, else 0). |
| M4 | 3 | Person-like time | ramp(onset -> E11; 45 s -> 90 s) (section 9). |
| M5 | 2 | The hand "reaches to the top of the shade" | K.check_path_ratio to E2 (1.6 -> 2.5). |
| M6 | 4 | Plausible motion | x p. K.check_plausibility (joint limits, penetration into lamp / shade / bulbs / carton, self-penetration, speeds, reach LDLJ placeholder). |
| M7 | 3 | The hand "returns to its original position" | Gate E10. K.check_home (5 -> 20 cm, halved if > 30 deg). |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 9 | Each bulb is turned by its globe, thumb against the fingers | Mean over the two turning windows ([E4, E5], [E8, E9]) of ramp(1 - share of frames with the globe grip or the hand off the bulb; 5 % -> 50 %); a window that never happened scores 0. Letting go between strokes is part of turning. |
| C2 | 7 | "Handled gently" | Gate E4. ramp(peak summed right-hand force on a bulb; 30 -> 60 N since v4, re-derived: section 10). |
| C3 | 6 | Only the right hand handles the parts; the left at most steadies the lamp | x p. K.check_allowed_contacts: seated body on chair / floor, forearms on the table top, the right hand on the lamp, shade, bulbs, carton and the table top, the left hand on the lamp only. |
| C4 | 4 | Each part is let go of where it belongs | 1 each: the shade aside (E3), the old bulb aside (E6), the new bulb after E9, the shade on the lamp (E10). |
| C5 | 4 | Parts are grasped, not pushed around first | Gate E2. Mean over the shade (E2), old bulb (E4), new bulb (E7) of ramp(slide between the first touch and the grasp; 1 -> 4 cm). |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | "Remove the lampshade" | Binary: E3. |
| X2 | 10 | "Unscrew the old bulb" | Binary: E5. |
| X3 | 4 | "Old bulb set aside" | Binary: E6. |
| X4 | 15 | **"New bulb screwed in" until snug** (the success criterion) | Binary: E9. |
| X5 | 6 | **"Shade back on"** | Binary: E10. |
| X6 | 4 | End state | Gate E3. 1 each at the last frame: the new bulb seated (engaged, <= 3 deg, at the seat); the shade's hub on the stud; the old bulb out of the socket and resting on the table or the carton; no body link on the lamp, shade or bulbs. |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (fake log and the real scene's null run).
  Hygiene items (M2, M6, C3) are x p; M3 / C5 need the shade lifted (E2), M7 the shade replaced (E10), C2 a bulb grip,
  X6 the shade removed.
- **The thread signal is re-checked, not trusted**: E5 needs the logged turn of the bulb in the socket
  (>= 80 % of phi_eng counter-clockwise) and the grip at the run-out; E9 needs the logged turn clockwise, the bulb
  coaxial at the seat, and the NEW bulb. Fakes: `pulled_out` (no turn), `tampered_thread` (signal drops with no turn),
  `old_bulb_rescrewed` (the old bulb put back: no E8 / E9), `no_thread_today` (today's physics: no signals at all).
- Each event is gated on the action it names: E2 needs the shade in a grip and lifted off the stud (`shade_knocked_off`
  slides it off: no E2 / E3); E4 / E5 / E7-E9 need the right hand's globe grip (`other_hand_bulbs`: the left hand does
  the bulbs: none fire); E6 / E10 need the object resting and released.
- **Chain chosen:** X4 (15) is the success criterion. The shade, the old bulb and the new bulb stand alone: a run that
  never unscrews the old bulb still earns the shade items; X5 needs E9 (the shade goes back on after the new bulb).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Thread turns phi_eng (planned) | 2.5 turns | estimate | E26 bulbs seat in "a few" turns; to be replaced by the built thread's constant |
| E26 pitch (planned, fakes) | 3.63 mm (7 per inch) | derived | the Edison screw E26 / E27 thread, 7 threads per inch (IEC 60061-1 sheet 7004-21, V-cit; not opened) |
| Turn share (E5, E9) | 80 % of phi_eng | chosen | the turn must be most of the thread, not a nudge |
| Seated (E9) | <= 15 deg (v6; was 3), base within 1.5 mm of the seat, coaxial 3 mm / 10 deg | chosen | "snug" = the far half of the E26 thread's 30 deg seat window (thread.py seat_deg), turning against >= half the 0.30 N m seat torque (>= 8x the 0.02 running); base <= 0.15 mm from the seat; a finger-tight stop at the felt resistance ("until it is snug and stops turning, without forcing it") |
| Shade lifted / aside / upright | 2 cm / 15 cm / 20 deg | chosen | the stud is 20 mm tall: the hub clears it at 2 cm |
| Hub on the stud (E10) | 5 mm / +-5 mm | chosen | the stud is 8 mm across, the hub's hole 11 mm |
| Old bulb out / aside | 1 cm above the rim / 12 cm from the axis | chosen | |
| New bulb out of the carton | 2 cm above the walls | chosen | |
| Globe contact height | >= 45 mm (bulb frame) | estimate | v4: catalog.d light_bulb_t10 (glass at full width from 44 mm; neck ends at 33 mm); v1-v3 light_bulb_a19 (neck ends at 50 mm) |
| Gentle (C2) | 30 N full, 0 at 60 N | derived / chosen (section 9, re-derived v4) | the E26 seat torque 0.30 N m (an estimate; IEC 60238 E27 gauge insertion 0.4 N m) at the T10's r 15.9 mm, mu 0.8 (Andre 2011 via Adams 2013, low end of 0.8-1.0 on glass at ~5 N): 23.6 N summed normal force; + 25 % (v1-v3: 25 / 50 N at r 30 mm, mu 0.5) |
| Lamp steady (M3) | 1 cm / 5 cm slide, 3 deg tilt | chosen | |
| Time band (M4) | 45 s full, 0 at 90 s | estimate / chosen (section 9) | four pick-and-place moves at Alt Murphy 2006's ~7 s glass sequence (V, as tv_remote) plus two 2.75-turn runs (~30-45 s) |
| Turned by the right hand | twist rate > 10 deg/s; right hand on >= 50 % of those frames | chosen (section 9) | |
| Push before grasp (C5) | 1 / 4 cm | chosen | an authoring lesson |
| Hold, home, path, plausibility | as drink_water / tv_remote | chosen / placeholder | taskkit defaults |

Scene numbers: table_lamp.py docstring (lamp, socket, harp, shade, carton: estimates, A19 / E26 from the catalog's
ansi_a19 ref).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Which hand: the right; the left may steady the lamp. 2. Remove the shade: lifted off in a grip, set down
upright >= 15 cm away, released. 3. Unscrewed: turned out of the thread by the right hand, then lifted 1 cm clear. 4. Set aside: resting on the table or in the carton, >= 12 cm from the socket, released. 5. Snug: the new
bulb's thread run down to its seat. 6. Bulb grip: thumb and a finger on the globe. 7. Gently:
<= 25 N on a bulb. 8. Shade replaced: hub on the stud, still, released. 9. Original position: the t = 0 wrist pose.

## 7. Lessons applied

Reach check before items (source/reach.yaml, all required groups A or B); every event gated on its action with a fake
per event (section 4); thresholds labelled (section 5); chain chosen; 8 + 8 perturbed starts; time and force bands
(M4, C2, M3, C5).

## 8. Feasibility status

- Kinematics: the bulbs (in the socket, in the carton, set aside) and the shade on the harp (pinched from above) are
  class A; the shade set aside on the left is class B (11 deg lean, 11 deg rotation); the far right-back spot is class
  C and is not required.
- (Before the thread landed) **Nothing from E4 on could be passed: the thread was not simulated** (pending_physics). Now the thread exists (section 9); no body has screwed a bulb yet. E2 / E3 / E6 / E7 / E10
  (shade and pick-and-place) are simulable now; no body has done them.

## 9. Changes after review and the thread (2026-11-14)

- **Physics landed.** The socket thread is the generic thread (thread.py, E26). The events read the
  mechanism's signals: a bulb is engaged when extra/lamp_socket_thread_engaged is 1 and extra/lamp_socket_thread_part
  is its index in constants lamp.thread.parts; its angle is extra/lamp_socket_thread_angle (0 = seated); phi_eng comes
  from the constants (2.75 turns, was the planned 2.5). The re-checks from the bulbs' poses (turn, coaxial seat) are
  unchanged. Status pending_physics -> draft; the `no_thread_today` fake is retired (the thread exists); the review's "today's
  ceiling 40.5" no longer applies. The scene now also has support_friction on the table.
- **The hand enforced in the turns.** The left hand could turn both bulbs while the right
  only gripped at the thread's release (93.2 in a review probe). E5 and E9 now also need a right-hand link on the bulb on
  >= 50 % of its turning frames (twist rate > 10 deg/s) between the grip (E4 / E8) and the release / seat. Fake
  `left_turns_right_grips`: no E5, X2 0 (75.8).
- **C2 band vs the turning need (rule (c)).** C2 ("handled gently") was full <= 15 N, 0 at 40 N of
  summed right-hand force; seating needs the E26 seat torque 0.30 N m at the 30 mm globe radius, i.e. ~20 N summed
  normal force with skin-glass mu ~0.5. New: full <= 25 N, 0 at 50 N (derived from the thread's seat-torque estimate + 25 %).
  Fake `crushing_grip` now squeezes at 40 N per contact.
- **Time band (rule (c)).** M4 was full <= 30 s, 0 at 60 s against a person's ~30-45 s for four
  pick-and-place moves and two 2.75-turn runs; new: full <= 45 s, 0 at 90 s (estimate / chosen 2x). Fake `slow` (x3)
  loses part of M4 only.
- Tests: tests/test_rubric_lamp_bulb.py 13 pass. No stored runs to re-score.

## 10. v3: bare-bulb lamp (2026-12-03)

- The lamp has no shade (task.yaml v3). Retired: E2 (shade lifted off), E3 (shade set aside), E10 (shade replaced), X1, X5,
  the shade grip (`shade_grip`), the shade thresholds (lift 2 cm, aside 15 cm, upright 20 deg, hub 5 mm / +-5 mm). The other
  event ids are kept: E1, E4-E9, E11 (p = detected / 8). E4 now follows E1; E11 follows E9.
- Points: X2 10 -> 14, X3 4 -> 6, X4 15 -> 21 (Manipulation stays 45). Gates: M3 / C5 / X6 on E4 (old bulb gripped), M7 on
  E9. M4's band (45 / 90 s) unchanged, timed from the reach onset to E11; M5 = the path ratio of the reach to the old bulb
  (onset -> E4); M6's reach window the same. C4 = the old bulb (E6) and the new bulb (after E9) let go of, 2 each; C5 = mean
  over the old (E4) and new (E7) bulbs; X6 = 3 end checks (new bulb seated, old bulb out and resting, hands off). M1 = 7 order
  constraints: E1<E4<E5<E6<E8, E7<E8, E8<E9<E11.
- Fakes: the shade stages and `shade_knocked_off` / `no_shade_back` are removed; tests/test_rubric_lamp_bulb.py 11 pass.
- **T10 bulbs (2026-12-03, task v4).** Both bulbs are T10 tubular E26 LED filament bulbs
  (catalog.d/S11bz.yaml light_bulb_t10: 31.75 x 122 mm, ref ansi_t10) in a 38 mm carton; grasp_object opt-in
  `inertia_floor` (thread parts declare >= 1e-5 kg m^2). C2 re-derived for the 15.9 mm glass radius with mu 0.8:
  full <= 30 N, 0 at 60 N (section 9's formula). Rubric code otherwise unchanged (GLOBE_Z 45 mm still = the glass above
  the neck). Fake `crushing_grip` (80-120 N) still loses C2.
