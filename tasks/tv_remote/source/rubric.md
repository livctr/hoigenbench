# Rubric: turn on the TV with the remote (ADL-096, task tv_remote), 2026-11-14

2026-11-14; CHOICE TV-1 (section 9) added 2026-11-14. Source row: tasks/adl_library.csv ADL-096 ("Pick up the remote, point it at the TV, and press
the power button." Success: "TV on."). Text: ../text.md. Code: ../rubric.py. Tests: tests/test_rubric_tv_remote.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**, the drink_water split. Every check runs on sim logs only:
body and object poses, per-link contact forces and points, and the remote's and TV's logged mechanism state.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses, object poses (`remote`, `tv`), contact records (entities `remote` = the
case, `remote_button`, `tv`, `table`, `chair`, `floor`), and the mechanism state the person can perceive:
`extra/remote_button_depth` (m), `extra/remote_button_closed` (0/1, the click), `extra/remote_presses` (count),
`extra/tv_on` (0/1, the lit screen), `extra/tv_toggles` (count). Contact rules as drink_water: `c(link, obj)` = force
> 0.5 N, episodes merge gaps < 30 ms and drop episodes < 50 ms; object-object / object-furniture contacts use 0.01 N.

**Scene constants** (constants.json, from the builders): table top `z_T` and polygon; remote height `H` (22 mm),
button contact point `S2` (0.946 mm of 1.1 mm travel) and release point (0.44 mm); IR window (front-face centre) and
front axis (+x) in the remote frame; TV receiver point and normal in the TV frame; pointing cone 30°, receiver cone 30°,
range 7 m.

**Derived signals**
- `aim(t)`: angle between the remote's front axis and the line from its IR window to the TV receiver; `rx(t)`: the
  same line's angle off the receiver's axis; `dist(t)`. Recomputed from the logged poses (the rubric does not trust
  the TV's own state alone). `aimed` = aim ≤ 30° and rx ≤ 30° and dist ≤ 7 m.
- `lifted` = no remote–table contact and the remote's base ≥ z_T + 2 cm.
- *press*: a new contact closure of the button (the `remote_presses` counter increments; fallbacks: the closed flag's
  rising edge, then the depression crossing S2 with the release hysteresis). One press per closure however long it is
  held; a rebound inside the remote's 30 ms debounce is not a second press.
- *valid press*: in the 0.15 s before the closure only right-hand links touch the button (no other body link, no
  table, floor or other object), the remote is `lifted`, and r_hold(R, remote) holds (TV-1; was: ≥ 2 long fingers of
  the right hand touch its lower half).
  The *presser* is the right-hand link with the largest summed force on the button in that window.
- *stationary*, `ramp(x; a→b)`, `tilt(O)`: as drink_water.

**Grasp predicate** `slab(R, remote)` (a power grasp of a flat object; the palm is not required, lesson from
drink_water's fragile `cyl` palm rule):
1. a right thumb link touches the remote (case or button) at ≥ 75 % of its height (the top face);
2. at least 2 of {index, middle, ring, little} touch it at ≤ 50 % of its height (the lower sides or the underside);
3. together: an opposition across the remote's thickness.

**Hold predicate** `r_hold(R, remote)` (CHOICE TV-1, section 9; the events use it, C1 keeps the slab grip): a right
thumb link and at least one right long finger (index, middle, ring or little) touch the remote (case or button), with
contact points on opposite sides of its centre (0, 0, H/2): the offsets of the two contact points from the centre have a
negative dot product (for some thumb link and some long-finger link). No height rule.

**Events.** Each event is the first frame that meets its definition; undetected = ∞.

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist z > z_T |
| E2 | R grasps remote | r_hold(R, remote) held ≥ 0.2 s (TV-1 / TV-1a; was: slab(R, remote)) |
| E3 | Remote lifted | after E2: no remote–table contact, base ≥ z_T + 3 cm, while r_hold(R, remote) holds (TV-1; was: slab) |
| E4 | Remote aimed | after E3: `aimed`, `lifted` and r_hold(R, remote), held ≥ 0.3 s (TV-1; was: ≥ 2 fingers on the lower half) |
| E5 | Power button pressed | the first valid press |
| E6 | TV on | `tv_on` rises within 3 frames after a valid press at which the remote is `aimed` (recomputed from the poses, +2° for the 60 Hz sampling of a 2 ms decision) |
| E7 | Remote set down | after the last valid press (or E3 + 0.5 s if none): remote on the table, tilt ≤ 15°, stationary |
| E8 | Remote released | after E7: no right-hand contact with the remote for ≥ 0.2 s |
| E9 | R hand home | after E8: R wrist within 5 cm and 30° of its t = 0 pose, stationary |

Progress `p = detected / 9`.

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check → score |
|---|---|---|---|
| M1 | 5 | Phases happen in the stated order | Fraction of 8 constraints: E1<E2, E2<E3, E3<E4, E4≤E5, E5≤E6, E6<E7, E7<E8, E8<E9 (undetected fails). |
| M2 | 2 | The person stays seated | × p. As drink_water M2 (pelvis on the seat ≥ 98 %, within 10 cm). |
| M3 | 4 | "Holding the remote still and pointed at the television" when pressing | At the press that turned the TV on (else the first valid press): 0.5 × ramp(aim; 20°→30°) + 0.5 × steady (over the 0.25 s before it the front axis turns ≤ 10° and the remote moves ≤ 3 cm). No valid press → 0. |
| M4 | 3 | "The left hand stays resting on the lap" | Gate: E3. ramp(max left-wrist displacement from t = 0; 5 cm→15 cm), × 0 if the left hand touches anything that is not the body. |
| M5 | 3 | The whole action takes a person-like time | Gate in the check: E9. ramp(T; 10 s→20 s), T = R-wrist movement onset (> 5 cm/s for 0.1 s) → E9. |
| M6 | 2 | The hand "reaches towards the remote" | ramp(ρ; 1.6→2.5), ρ = R-wrist path / straight line from onset to E2. |
| M7 | 4 | Physically plausible human motion | × p. As drink_water M7 (joint limits +2°, penetration ≤ 5 mm into the remote, button, table, chair, TV; self-penetration ≤ 5 mm; wrist ≤ 2 m/s, pelvis ≤ 0.3 m/s; reach LDLJ ≥ −9, placeholder). |
| M8 | 2 | The right hand "returns to its original position" | Gate: E8. ramp(end distance of the R wrist from t = 0; 5→20 cm), halved if > 30°. |

## 2. Contact (30 points)

| ID | Pts | Requirement from the text | Check → score |
|---|---|---|---|
| C1 | 7 | Power grasp: thumb on the top face, fingers around the sides and underside | 2: slab held ≥ 0.2 s before E3 (TV-1; was: slab holds at E2). 5: ramp(miss; 5 %→50 %), miss = fraction of [E3, E7] where slab fails. |
| C2 | 7 | "The right thumb presses the power button" | At the scored press: presser = the right thumb's distal link → 1; another thumb link → 0.75; another right finger → 0.25. No valid press → 0. |
| C3 | 4 | The button is pressed "once" | Gate: E5. All presses in the episode (by anyone): 1 → 1; 2 → 0.5; else 0. |
| C4 | 4 | The press uses a person-like force | Gate: E5. ramp(peak right-hand force on the button within ±0.3 s of the scored press; 8 N→20 N). |
| C5 | 5 | Only the right hand touches the remote, and nothing else is touched | × p. Allowed: right-hand links with the remote, its button and the table TOP; forearms with the table top; pelvis/legs with the chair and floor; torso with the chair. Everything else (left hand on the remote, a link on the table edge/underside, anything on the TV) adds to T_v. ramp(T_v; 0.1 s→1.5 s). |
| C6 | 3 | The right hand "releases" the remote on the table | Binary: E8 detected (it follows E7, so not touching anything cannot pass it). |

## 3. Manipulation (45 points)

| ID | Pts | Requirement from the text | Check → score |
|---|---|---|---|
| X1 | 6 | The right hand alone picks the remote up | Binary: E3 detected and at E3 only right-hand links touch the remote. |
| X2 | 5 | The remote stays in the hand from lift to set-down | Gate: X1. 0.5: the remote touches the table/floor on ≤ 1 % of frames in (E3, E7), not counting its final touchdown run before E7 on frames within 1 cm of the set-down spot (TV-2). 0.5: a right-hand link touches it on ≥ 99 % of those frames. |
| X3 | 16 | The TV is turned on with the remote, pointed at it | Binary: E6 detected. This is the row's success criterion ("TV on"), so it is the largest item. |
| X4 | 6 | The TV stays on (one power command) | Gate: X3. Binary: `tv_on` stays 1 from E6 to the end (the power key toggles, so a second command turns it off). |
| X5 | 6 | The remote is "set down on the table with its buttons facing up" | Gate: X1. Binary at E7: resting on the table top (contact normal up), inside the polygon ≥ 3 cm from the edge, tilt ≤ 15°, no body link but the right hand touching it. |
| X6 | 6 | End state: remote back on the table, button up, hands off | Gate: X1. At the last frame, 1.5 each: on the table with tilt ≤ 15°; within 15 cm of its start; button depression < the release point; no body link touches it. |

## 4. Gating and anti-exploit

- Gates only where doing nothing (or never lifting) would pass: M4, M8, C3, C4, X2, X4, X5, X6. The hygiene items
  (M2, M7, C5) are × p. Doing nothing scores 0 (test).
- **TV on is re-checked, not trusted** (E6): the logged power state must rise at a press that the rubric itself
  finds valid (right hand alone on the button, remote lifted and held) and aimed (pointing recomputed from poses).
  A mechanism bug, a tampered log or a press made any other way earns no X3 / X4.
- **Each event is gated on the action it names**: E3 needs the grasp (a knocked, slid or flicked remote never lifts in
  a grasp); E5 needs a right-hand press of a lifted, held remote (pressing it against the table, the thigh or with the
  other hand never counts); E6 needs E5's conditions plus pointing; E7 comes after the last press; E8 after E7.
- **Mashing** loses C3 (count) and X4 (the toggling TV goes off again).
- The mechanism itself is honest too (hoigenbench/sim/objects/tv.py): it toggles only at a closure with the remote
  pointed within 30° and an unblocked line of sight (a hand over the IR window or the table edge blocks it); the
  remote on the table cannot reach the receiver (0.72 m high, below the 0.74 m table top).
- Calibrate on human demos (none yet): if a good human demo fails an item, the threshold is wrong (hmg_rubric §4).

## 5. Thresholds and their status

Labels: **calibrated** (fitted to people's data for this measure), **derived** (computed from sourced human or product
data), **chosen** (our decision; no data), **placeholder** (to be replaced). Sources: V = opened and the number seen;
V-cit = seen in a secondary source; U = unverified.

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Button actuation (peak) force | 1.8 N | derived | N&H Technology "Design Guide – Silicone Rubber Keypads": typical 180 ± 50 cN, stroke 1.1 ± 0.1 mm, snap ratio 50 ± 10 % (V); Diamond HMI "Rubber Keypad Design Guide 2025" pp. 7–8, 13: 125–150 g with a 40–60 % snap ratio, return 30–35 g (V). No measured TV-remote key found (U). |
| Button travel / contact point / release | 1.1 / 0.946 / 0.44 mm | derived / chosen / chosen | travel from N&H (V); contact near the bottom as carbon-pill domes close after the snap (chosen); keyboard domes break away at 2.0–2.5 of 3.3–4.3 mm (Armstrong et al. 1994, AIHA J 55:30–35, abstract V) |
| Press debounce | 30 ms | chosen | keypad scanners debounce for tens of ms (U); a human double tap is ≥ ~0.1 s apart |
| Pointing cone (mechanism and rubric) | 30° | chosen | TV manuals give 30° about the sensor (Pioneer KRP-600A manual p. 23, V; Dell C8621QT 22.5°, V; Panasonic "7 m, 30°", V-cit); IR LED half-intensity ±17° (Vishay TSAL6200 doc. 81010, V); receiver half-range ±45° (Vishay TSOP382 doc. 82491, V). The emitter-side cone is our reading. |
| Receiver cone / range | 30° / 7 m | derived | manuals above (V) |
| E6 re-check tolerance | +2° | chosen | the TV decides at the 2 ms step of the closure, the log samples at 60 Hz (≤ 17 ms later) |
| M3 full-credit aim | 20° | chosen | no data on how accurately people aim a remote |
| M3 steadiness | ≤ 10°, ≤ 3 cm over 0.25 s | chosen | the text's "holding the remote still" |
| Press window | 0.15 s | chosen | a key tap lasts 0.22–0.25 s (Jindrich et al. 2004 Clin Biomech 19:600–608, V) |
| C4 press force | full ≤ 8 N, 0 at 20 N | derived / chosen | keystroke peaks 2.5–3.9 × the activation force (Armstrong 1994, V): 4.5–7.0 N for 1.8 N; peak 2.4–4.4 × make force (Jindrich 2004 Clin Biomech Table 2, V); 20 N chosen |
| M5 time band | full ≤ 10 s, 0 at 20 s | derived / chosen | the closest timed sequence, reach–grasp–transport–use–return of a glass, takes 6.84 ± 1.00 s in 20 healthy adults (Alt Murphy et al. 2006, J NeuroEng Rehabil 3:18, Table 2, V): mean + 3 SD ≈ 10 s; 20 s chosen. Not calibrated on the remote task. |
| M4 left hand | ≤ 5 cm full, 0 at 15 cm | chosen | "stays resting" |
| Lift (E3) / lifted at the press | 3 cm / 2 cm | chosen | as drink_water E4 |
| Aim hold (E4) | 0.3 s | chosen | |
| Set-down tilt, end distance | 15°, 15 cm | chosen | "buttons facing up"; "back where it was" |
| Slab grip heights | thumb ≥ 75 % of H, fingers ≤ 50 % | chosen | geometry of a thumb-on-top power grasp (Trudeau et al. 2012 J Biomech 45:2349–2354 describe the one-handed thumb on a handheld's face, V) |
| Path ratio, LDLJ, home, contact thresholds | as drink_water | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

Scene numbers (builders' docstrings): remote 170 × 47 × 22 mm (LG AKB75675311 listing, V), 90 g (LG 67 g + 2 AAA at
11.5 g, Energizer EN92 datasheet, V; whether LG's 67 g excludes batteries U); 55-inch screen 1.218 × 0.685 m (computed),
centre 1.07 m high (CE Pro 2023 quoting MantelMount, trade press, V), ~2.4 m from the eyes (ITU-R BT.1845-1 Table 1:
3.2 H = 2.19 m for 1080p, V; BT.500-13 ~5.5 H, V); stand height descriptive (no source found).

## 6. Assumptions from ambiguous text (decided in the draft, 2026-11-14)

1. **Which hand**: the right (the row names none; the remote lies in front of the right hand). The left stays on the lap.
2. **Which grasp**: a power grasp of the slab, thumb on the top face, fingers around the sides and underside (the
   everyday one-handed hold). The palm is not required (it rarely touches a remote held for pointing). How it is
   picked up (tilt-up, slide to the edge) is free.
3. **Who presses**: the thumb of the holding hand (C2). An index press still turns the TV on (X3) — CHOICE 4.
4. **"Point at the TV"**: the front axis within 30° of the line from the IR window to the receiver at the press (the
   mechanism's cone), full manner credit within 20° (M3). The receiver, not the screen centre, is the target (it is
   what an IR remote has to reach; both lie inside the cone together at 2 m).
5. **One press or until it turns on**: the text says once. Exactly one press = full C3; a second press (e.g. after a
   miss) = half; three or more = 0. With the power toggle, a second command turns the TV off again (X4).
6. **Pressed while lifted**: the text has the remote picked up first; a press with the remote lying on the table
   does not count (in this scene its IR cannot reach the receiver anyway).
7. **Where the remote ends up**: back on the table, buttons up, within 15 cm of where it was, released.
8. **"Original position"**: the right wrist's t = 0 pose (position and orientation), as drink_water.
9. **"Turns on"** = the screen is lit (the TV's power state); no boot delay is modelled.
10. **Coffee table**: the scene uses drink_water's 0.74 m table as the stand-in, so the body, chair and calibrations
    carry over; a real coffee table is ~0.45 m high and farther away (not modelled).

## 7. Lessons from drink_water applied

| # | Lesson (drink_water) | How tv_remote handles it |
|---|---|---|
| 1 | Feasibility: the exactly-3-strokes rule demanded 130° of cap per stroke the seated body cannot give | Kinematic reach check before any rubric run (hoigenbench/validation/remote_button_rig.py --reach, on the seated_reach machinery): the palm on the remote at its start and three raised pointing poses are all class A (arm only, joint margins ≥ 6°). The thumb press itself and the grasp closure are checked by the reference runs (section 8). |
| 2 | Adversarial holes (a spill counted as a pour; "cap seated" for a cap carried past; a pinch paid without screwing) | Every event is gated on the action it names (section 4) and tests/test_rubric_tv_remote.py runs the fakes: pressed against the table, pressed by the other hand, TV on while not pointing (with a broken TV that comes on), mashed 5 times, knocked/slid, flicked into the air, never lifted; each fake leaves the imitated event undetected and the named item at 0. |
| 3 | Thresholds without data | Section 5: every threshold labelled calibrated / derived / chosen / placeholder with its source and V / V-cit / U. None is calibrated (no human demos of this task). |
| 4 | Ambiguous words decided late (3 strokes, which hand holds) | Section 6: 10 numbered assumptions decided up front for review. |
| 5 | Event chains make scores cliff-edged | Chosen deliberately: X3 (TV on, 16) is a cliff because it is the success criterion; X4 hangs on it. The rest stands alone: lift (X1/X2), set-down and end state (X5/X6, E7 searched after the last press or after the lift, not after E6), the grasp (C1), the press manner (C2–C4 need only a valid press, not a lit TV), M3 needs only a valid press. A run with no press still earns ~55 (test). |
| 6 | One start is not a benchmark | source/perturbation.yaml + ../perturb.py: 8 scoring starts (remote ±3 cm, ±20° yaw, fixed numbers) reported as mean and minimum next to the official fixed start, plus 8 held-out starts for anyone tuning on the 8. |
| 7 | Speed and effort were unscored; stop-go motion went unpenalised | M5 times the whole action against a human band; C4 caps the press force (the fingertip-mass issue: the sim's taps are 8× people's); M4 keeps the left hand in the lap; M3 asks for a steady aim. Natural-motion smoothness stays M7's placeholder LDLJ. |

## 8. Feasibility status (items nobody can pass yet)

- **Kinematics: reachable.** The palm on the remote at its start and three raised pointing poses are class A (arm
  only, joint margins >= 6 deg). All 16 perturbed starts settle flat on the
  table 0.59-0.64 m from the right shoulder.
- **Mechanism: behaves as designed.** A 1.0 N touch does not click the button; 2.5-7 N presses click it once; a 7 N
  impact once; the remote's own weight never does (button rig); the TV toggles only within
  the cone with a clear line of sight. Do-nothing scores 0 on the real scene.
- **Reference attempt (an early plan): not solved.** Official gates tv_gate_a / tv_gate_b score
  1.1 (E1 only); perturbed DEV starts s1 1.1, s2 6.3 (E2 fired), s3 1.1 (scored again with this rubric). The sim hand tips the remote up but loses it at every lift (thumb on the
  top face, finger pads on the far side face: no opposition), and from the grasp pose the sim thumb could not reach the
  button (22-56 mm short in the thumb IK). So **no item from E3 on has been passed by anyone**: X1-X6, C2-C4, C6,
  M3, M4, M5, M8, and most of C1 / M1. None of them is shown infeasible either: the failure is in the grasp skill and
  the sim hand (fingertip pads ~10 mm proximal of the tip, fast finger servo flicking a 90 g object), not in a
  threshold a person would fail. The attempt confirms that the E2 grip rule describes the grip a lift needs (fingers on the lower
  half).
- **Unverified on a body**: the thumb reaching the button 25 mm behind the front end in a power hold (C2); the press
  force under the sim's fingertip effective mass (C4: no press was ever made in a chain); the time band (M5).

## 9. Later changes

### CHOICE TV-1: the events use a grip-agnostic right-hand hold; the slab grip stays a manner item (C1)

2026-11-14. Designed by the tv motion's author and implemented separately (separation of duties). Code: ../rubric.py `r_hold`,
e2-e5, `presses`, `check_c1`. Tests: tests/test_rubric_tv_remote.py, the `test_tv1_*` fakes.

| | Old rule | New rule |
|---|---|---|
| E2 | slab(R, remote) held ≥ 0.2 s | r_hold(R, remote) held ≥ 0.2 s |
| E3 | after E2: off the table, base ≥ z_T + 3 cm, slab(R, remote) holding | the same with r_hold(R, remote) holding |
| E4 | aimed, lifted, ≥ 2 right long fingers on the lower half, held ≥ 0.3 s | aimed, lifted, r_hold(R, remote), held ≥ 0.3 s |
| E5 (valid press) | ... remote lifted, ≥ 2 right long fingers on its lower half | ... remote lifted, r_hold(R, remote) |
| C1 2 points | slab grip holds at E2 | slab grip held ≥ 0.2 s before E3 (the whole 0.2 s before the lift frame; anywhere if E3 is undetected) |
| C1 5 points | ramp(miss over [E3, E7]; 5 % → 50 %) | unchanged |

r_hold = a right thumb link and ≥ 1 right long finger touch the remote (case or button) on opposite sides of its centre
(0, 0, H/2): the two contact points' offsets from the centre have a negative dot product. No height rule. C2-C6, M1-M8
and X1-X6 are unchanged.

Evidence (the change rule, cases (a) and (b)):
- **(b) a manner the text does not ask for, gating the chain.** The ADL row ("Pick up the remote, point it at the TV, and
  press the power button") prescribes no grip. The slab-grip rule made the grip a gate for every later event, against
  the rule that manner items never gate the chain (docs/AUTHORING.md
  section 0, rule 5). The grip stays scored where it belongs, in C1 (7 points).
- **(a) feasibility for this body.** IK and bench evidence:
  - no reachable hand pose for the cradle at the lift from the official start (edge strategy: IK misses by 51-86 mm);
  - with the lateral pinch the body can make, the slab grip holds on 0-2 % of lifted frames;
  - the fingers sit at 11 / 7 / 10 mm at the grasp and creep to 15 / 11 / 17 mm in the carry, against the rule's 11 mm.
- **Not** because a policy fails it: the old rule was kept for the manner score (C1), and the new events still demand a
  real opposition of the right hand across the remote (fakes below).

Fakes (tests/test_rubric_tv_remote.py, post-processed from the fixture's ideal log):

| fake | result |
|---|---|
| a left-hand lift | no E2 / E3 |
| a push along the table, thumb and fingers opposite | E2, no E3 |
| a one-sided push, everything on the near face | no E2 / E3 |
| the lateral grip, fingers low at the grasp and creeping up in the carry | E3 to E6 fire; C1 = 2/7 |
| the lateral grip with the fingers high throughout | E3 fires; C1 = 0 |
| the cradle without the palm | E3, E6, full C1, total ≥ 95 |

All 19 earlier tests pass unchanged, including do-nothing = 0 and the ideal ≥ 95.

Stored runs re-scored:

| run | before | after | what changed |
|---|---|---|---|
| tv_gate_a | 1.13 | 4.33 | E2 now at 3.38 s, so M1, M2, M6, M7 and C5 rise |
| tv_gate_b | 1.13 | 4.33 | the same as tv_gate_a |
| tv_gate_c | 1.13 | 4.33 | the same as tv_gate_a |
| tv_gate_d | 17.55 | 17.58 | E2 earlier (3.20 s instead of 4.43 s), so M6 changes slightly |
| tv_gate_e (official) | 38.30 | 39.89 | E2 at 3.20 s; E4 now fires at 7.33 s, so M1, M2, M6, M7 and C5 rise |

C1 stays 2/7 on tv_gate_e: the slab grip held 0.2 s before the lift, and failed through the carry. Do-nothing scores 0
on the real null run and on a fresh 3 s null run.

Known gap (a review finding; not changed here). The dot-product rule also counts two contacts on the
**same** side face at **opposite ends** of the 170 mm remote as "opposite sides":
- thumb at x = +7 cm and a finger at x = -7 cm, both on the near face, give a negative dot product;
- such contacts cannot hold the remote, but a remote clamped by them against another support (the other hand, the
  body) would pass E3-E6, with X1 the only item lost.

Proposal TV-1a: take the dot product over the offsets' cross-section components (y, z in the remote frame) only.
- The lateral pinch, the slab grip and the cradle still pass.
- The same-face pair fails.

The xfail test `test_tv1_same_face_opposite_ends_is_not_a_hold` documents the gap until it is decided.

### CHOICE TV-1a: r_hold needs opposing surface normals

2026-11-14; implemented independently of the tv motion. Code: ../rubric.py `surface_normal`, `r_hold`, HOLD_NORMAL_DOT.

**Old rule (TV-1).** A thumb link and a long-finger link touch the remote, and their contact points' offsets from
the centre have a negative dot product.

**New rule.** The same, AND the remote's outward surface normals at the two contact points satisfy
n_thumb . n_finger <= cos 100 deg (-0.17).
- The normals come from the remote's geometry in the constants: a rounded box L x W x H with edge radius r, centred
  at (0, 0, H/2).
- For a contact point p, the normal points from the inner box (half sizes minus r) to p. A point inside the inner box
  takes the face of its largest relative coordinate.
- The log's solver normals are not used: they are noisy at contact onset, and in fake logs they point at the centre.

**Why 100 deg (chosen).** A thumb on the top face with a finger mid-height on a side face (normals 90 deg apart)
cannot squeeze the remote, and 10 deg of margin keeps that case from flickering on contact-point noise. The cases that
must pass sit well above it:
- the lateral pinch: thumb on the near top edge, fingers on the far side face, ~130-160 deg;
- the slab grip: thumb on top, fingers on the lower edge or underside, 135-180 deg;
- an end-to-end pinch: 180 deg.

A friction-based antipodal bound (180 - 2 atan(mu), ~127 deg for skin on plastic, mu ~0.3-0.5; Tomlinson 2009)
would be stricter. It was not used: r_hold judges one thumb-finger pair, not
the whole grasp, and the palm and the other fingers share the load.

**Evidence: fakes in tests/test_rubric_tv_remote.py.**

| fake | result |
|---|---|
| same face, opposite ends (TV-1's strict xfail) | no hold; now a passing test |
| end-to-end pinch | hold, E2 / E3 fire |
| thumb on top + finger mid-side | no hold |
| lateral pinch | E3 fires; at the press the thumb is on the button (normal up) against side-face fingers, so the press is not held (no E5) |
| cradle / slab grip, ideal log | unchanged, >= 95 |

**Re-scores**: see TV-2 below.
- tv_gate_a / b / c: TV-1's E2 at 3.38 s rested on the thumb on the top face and the fingertips mid-height on the far
  side face (z 10-12 mm). The normals are 90 deg apart, so it is not an opposition and the E2 is lost.
- tv_gate_e: r_hold holds on 97 % of frames 4.5-9.5 s (normal dot -0.95). E2 / E3 / E4 are unchanged.

### CHOICE TV-2: X2 does not count the set-down's own touchdown

2026-11-14.

**Old rule.** X2's first half asks that the remote touch the table or floor on <= 1 % of the frames in (E3, E7).

**New rule.** The same, but the trailing run of table / floor contact that reaches E7 is excluded on frames where the
remote is within 1 cm (SETTLE_XY_M, chosen) of its position at E7. This is the set-down settling: E7 waits for
stillness. The rule applies only when E7 is detected. These are the semantics of taskkit carry_touch_frac, plus a
guard against dragging.

**Evidence.**
- On tv_gate_e the only touch run in (E3, E7) is the 6 frames right before E7. It cost X2's half,
  2.5 pts.
- Fakes:
  - a 0.25 s settling rock after the touchdown keeps X2 at 5 (the old rule: 8.1 % of frames, 2.5);
  - the remote dragged 5 cm along the table while held, right up to the set-down, still loses the half (2.5): the
    drag frames are > 1 cm from the set-down spot.

**Re-scores, TV-1 → TV-1a + TV-2:**

| run | TV-1 | TV-1a + TV-2 | what changed |
|---|---|---|---|
| tv_gate_a / b / c | 4.33 | 1.13 | E2 lost under TV-1a; the same as before TV-1 |
| tv_gate_d | 17.58 | 17.58 | |
| tv_gate_e (official) | 39.89 | 42.39 | X2 +2.5 under TV-2 |

Do-nothing scores 0.0 on the real null run. Tests: 30 pass, no xfail left.

