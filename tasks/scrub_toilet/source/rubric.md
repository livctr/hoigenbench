# scrub_toilet rubric (ADL-067 "Scrub the toilet bowl"), 2026-11-15

ADL success criteria (tasks/adl_library.csv row 67): "Bowl scrubbed; brush back in its holder; lid down." Text:
tasks/scrub_toilet/text.md. Code: tasks/scrub_toilet/rubric.py. Fakes: tasks/scrub_toilet/fakes.py. Standing body,
balance v2. Split: Motion 25 + Contact 30 + Manipulation 45 (the default).

## 0. Primitives

- **Logged entities:** toilet (static: tank, hinge deck), toilet_bowl (the hollow bowl: rim deck, walls, funnel, trap,
  skirt), toilet_seat, toilet_lid, toilet_lever (a9_toilet's hinges), brush (handle, disk, neck), brush_head (the bristle
  ball, a jointless child of the brush), brush_holder; the body links; floor.
- **Logged frames:** toilet_seat, toilet_lid, toilet_lever (hinge frames), brush (head centre, z along the handle),
  brush_holder (floor, axis). Extras: toilet_{seat,lid,lever}_q (a9_toilet's QHook; the rubric re-derives the angles from the
  poses and does not read them), the stance extras.
- **Scene constants used:** objects.toilet.{seat,lid}.up_rad; objects.toilet.bowl.cells_world (48 cells: 12 facet
  centres x 4 heights, 2.5 / 6 / 10.5 / 14.5 cm below the rim); objects.brush.head.{r, local}; objects.brush_holder.
  {inner_r, rim_z, base_top}.
- **Derived signals:** hinge angle of the seat / lid (from its z axis, as toilet_flush); the head centre; the head in the
  holder's frame; head speed; head-bowl normal force (K.force, cleaned > 0.5 N episodes).
- **Grasp predicate:** held = K.grasped_by(R or L, brush): the thumb (opposer) and >= 2 long fingers on the brush, with
  opposing normals. Any power grasp of the handle passes.
- **Scrubbing (reading 3):** a frame scrubs when the head presses the bowl >= 1 N, moves >= 2 cm/s, the brush is held,
  and the frame is after E3. A cell is under the head when within head r + 1 cm of the head centre. A pass is a visit
  of the footprint to a cell (entry to exit) during which the head scrubs on at least one frame (clean_mirror's visit
  rule; hole 3).
- **Events** (first frame meeting the definition; undetected = infinity):

| ID | event | definition |
|---|---|---|
| E1 | Lid raised | lid within 10 deg of its raised stop for 0.3 s; a body link on it (or on the seat while lid and seat touch) between its last down frame (<= 5 deg) and its arrival in the raised zone |
| E2 | Seat raised | the same for the seat (the chain via the lid) |
| E3 | Brush taken out | the brush held by a hand with its head >= 3 cm above the holder's rim (head bottom) or > r_in + 1 cm off its axis |
| E4 | Scrubbing starts | from E3: the first scrubbing frame with a cell under the head |
| E5 | Bowl scrubbed | from E4: >= 85 % of the cells have >= 1 pass |
| E6 | Brush back in its holder | after E4: head inside the holder (radially <= r_in, between base and rim + 2 cm), brush tilt <= 15 deg, still, no body link, held 0.5 s; a body link on the brush within 0.3 s before its last entry |
| E7 | Lid down | after E1 and E4: lid <= 3 deg for 0.2 s, a body link on it (or on the seat while they touch) since it last left its raised stop |
| E8 | Hands home | after E7: no body link on lid, seat, lever, brush or holder for 0.5 s, then both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | the stated order | fraction of E1<E4, E2<E4, E3<E4, E4<E5, E5<E6, E6<E7, E7<E8 that hold |
| M2 | 8 | stays standing, balanced | K.check_stance (margin full >= 3 cm), x progress |
| M3 | 3 | person-like time | first wrist onset -> E8: full <= 60 s, 0 at 120 s |
| M4 | 6 | plausible motion | K.check_plausibility([brush], first reach), x progress |
| M5 | 2 | arms hang at the end | mean of K.check_home R / L; gate E7 |
| M6 | 2 | direct first reach | path / straight line of the first reach (kit bands) |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 6 | scrubbing force, not hammering | 95th percentile head-bowl force from E4 to the last scrub frame: full <= 25 N, 0 at 50 N; 0 with no scrubbing (hole 20) |
| C2 | 5 | person-like grip on the brush | grip / load (v2: summed hand normal force / m abs(a - g)) median over carry frames (held, in the air, touching nothing but the body): band (2.0, 4.5, 6.2, 12.0) |
| C3 | 6 | only the hands touch toilet, brush, holder; feet on the floor | K allowed contacts: hands on all of them, forearms / upper arms on the toilet parts (hole 18), feet on the floor; x progress |
| C4 | 5 | the brush only in the bowl and its holder | seconds the brush touches the toilet's outside, seat, lid, lever or floor between E3 and E6 (or the end): full <= 0.2 s, 0 at 2 s; gate E4 |
| C5 | 4 | lid lowered, not slammed | peak lid angular speed in the 0.5 s before E7: full <= 120 deg/s, 0 at 300 |
| C6 | 4 | lid and seat raised with a hand | half each: a hand link moved it before E1 / E2 (the events accept any body link) |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 6 | "Lift the lid and seat" | half each for E1, E2 |
| X2 | 15 | "Scrub the bowl with the brush" (success) | 0.7 ramp(share of cells with >= 1 pass; 0 at 40 %, full 85 %) + 0.3 ramp(share with >= 2 passes; 0 at 20 %, full 60 %) at the last frame |
| X3 | 10 | "Return the brush to its holder" (success) | E6 |
| X4 | 8 | "Lower the lid" (success) | E7 |
| X5 | 6 | end state | equal shares at the last frame: lid <= 3 deg, seat <= 3 deg, brush in the holder and <= 15 deg, holder <= 15 deg, no body on lid / seat / lever / brush / holder; gate E7 |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (fake null log and the real null run): hygiene M2 / M4 / C3 take x progress; M5, C4, X5 are
  gated on events that doing nothing cannot fire; C1 / C2 / C5 return 0 when their action never happened (hole 20).
- Each event needs its action: E1 / E2 a body link on the part while it rises (a tampered rise: fake
  `lid_rises_by_itself`; an earlier version credited the lowering push as the raise, fixed); E3 a grasp; E4 / E5 the
  held brush's HEAD pressing and moving (`handle_scrubs`, `brush_not_held`, `hand_scrubs`); E6 carried in and let go
  (`teleported_back`, `never_released`, `beside_holder`); E7 a body link on the descending lid after scrubbing began.
- The return and the lid-down count only after scrubbing began (E4), so taking the brush out and putting it back, or
  raising and lowering the lid, earns no outcome (`never_scrubbed` <= 40).
- Recurring holes (AUTHORING s.14) and the item that closes each:
  1 (item gated only on a touch / grasp): C4 and X3 / X4 / X5 need E4 (`never_scrubbed`). 2 (force sums): C1 reads
  the head-bowl press (a static bowl: the sum of normals is the press, no squeeze). 3 (abs increments): coverage counts
  distinct cells, a wiggle adds none (`wiggle_in_place`). 4 (release = last contact): E6 is a 0.5 s hands-off window, a
  later tap does not cancel it (`tap_after_return`). 5 (outcome gated on manner): E1 / E2 / E7 accept any body link
  (`lid_by_forearm`, `lowered_by_forearm`); C6 is the manner. 7 (goal reached uncarried): E6's 0.3 s carry-in window
  (`teleported_back`). 8 (free points): X3 / X4 / X5 / C4 hang on E4. 9 (end state with a hand on it): E6 and X5 need
  hands off (`never_released`). 13 (role pinned to the first hand): held = either hand (`handover`, `swapped_hand`).
  15 (part moved through another): the lid-seat chain (`together`). 18 (arm on the work opening): forearms and upper
  arms allowed on the toilet. 19 (parked object): C4 does count a brush parked on the floor, on purpose: the text
  states the hygiene manner (`parked_on_floor` loses C4 only). 20 (full credit for an action not done): C1, C2, C5.
  6 (starts interpenetrate): source/perturbation.yaml rejects draws near the toe / skirt; taskcheck --starts.
  Not applicable: 10, 11, 12, 14 (C5 uses the same peak statistic as its source, toilet_flush CHOICE 3), 16, 17, 21
  (no set-down force item), 22.
- Manner losses stay in their items: `hammered` (C1), `crushing_grip` (C2), `lid_slammed` (C5), `parked_on_floor`
  (C4), `one_lap` (X2 only), `slow` (M3).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| RAISED_DEG | 10 deg | chosen | past vertical (the stops are 94 / 102 deg); the rig's seat rested at 92.5 deg |
| DOWN_DEG, LEFT_DEG, HOLD_S | 3 deg, 5 deg, 0.2 s | chosen | as toilet_flush / drink_water |
| UP_HOLD_S | 0.3 s | chosen | a raised part rests up |
| F_SCRUB, V_SCRUB | 1 N, 2 cm/s | chosen | as wipe_spill / clean_mirror (wiping) |
| FOOT_TOL | 1 cm | chosen | head footprint on the wall ~3 cm radius |
| SCRUB_FRAC | 85 % | chosen | the rig reached 95.8-100 % (feasibility.md section 2) |
| COV1_ZERO, PASS2_FULL, PASS2_ZERO | 40 %, 60 %, 20 % | chosen | rig >= 2 passes 83-96 % |
| IN_MARGIN, OUT_M | 2 cm, 3 cm | chosen | holder geometry |
| UPRIGHT_DEG | 15 deg | chosen | as liquid_medicine |
| OFF_S, CARRY_IN_S | 0.5 s, 0.3 s | chosen | as toilet_flush E5 / liquid_medicine (hole 7) |
| TIME_FULL, TIME_ZERO | 60 s, 120 s | chosen | no timed data found; a person's ~30-40 s estimated |
| LAND_FULL, LAND_ZERO | 120, 300 deg/s | chosen | as toilet_flush CHOICE 3 |
| SCRUB_F_FULL, SCRUB_F_ZERO | 25 N, 50 N | chosen | no data on brush scrubbing forces found; the rig scrubbed at 2.5-4.2 N median, p95 5-6 N |
| GRIP_BAND | 2.0 / 4.5 / 6.2 / 12.0 | derived / chosen | AUTHORING 7.4 (Flanagan & Wing 1997, Ebner-Karestinos 2016 via H) |
| STRAY_FULL, STRAY_ZERO | 0.2 s, 2 s | chosen | |
| scene: rim 0.43 m | | V-cit | comfort-height toilets, seat 17-19 in (ADA 604.4) |
| scene: bowl, brush, holder sizes and masses | | estimate | a24_toilet.py docstring |

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings": 1 which hand (either, handover allowed); 2 "lift the lid and
seat" (10 deg of the stop, raised by the body, together counts); 3 "scrub the bowl" (head pressing and moving, 85 %
of 48 cells, double passes for part of X2); 4 "return the brush" (upright in the holder, hands off 0.5 s, carried
in); 5 "lower the lid" (3 deg, by the body, seat under it); 6 the order (M1 only; return and lid-down after
scrubbing); 7 the end state; 8 the brush stays hygienic (C4).

## 7. Lessons applied, and the fakes

tv_remote / toilet_flush patterns: events gated on actions, manner never gating, end state needing hands off, the
lid-seat chain (toilet_flush CHOICE 1), the landing-speed band (toilet_flush CHOICE 3), NET coverage (clean_mirror CM / wipe_spill
WS-2). Fakes (tasks/scrub_toilet/fakes.py EXPLOITS, 24 entries): seat_and_lid_left_down, lid_rises_by_itself,
never_scrubbed, wiggle_in_place, handle_scrubs, brush_not_held, hand_scrubs, teleported_back, never_released,
beside_holder, lid_not_lowered, together, lid_by_forearm, lowered_by_forearm, swapped_hand, handover,
tap_after_return, parked_on_floor, hammered, crushing_grip, lid_slammed, one_lap, slow, no_return.

## 8. Feasibility status

source/feasibility.md: the rigs pass (lid 10 N, seat 10 N, both together > 16 N; brush scrub coverage 95.8-100 %,
re-seated 0 mm / 0 deg). Every contact has an exact whole-body posture (the whole-body planner: feet planted, COM over the feet).
The current LowReach skill executes the brush grip (A) and the raised lid's face (A / B), but lands 7-12 cm off the
scrub and lid-front targets and loses the stance on the lid-front lift. No policy has attempted the task: every item
after the first grasp is in the "not yet passed" list.

## 9. Changes (2026-11-15)

- **CHOICE ST-1 (holes 7 / 8).** Old: X5's "brush in its holder" fifth was read from the
  last frame alone, so a brush that reached the holder with no carry-in (E6 not fired) still earned it: fake
  `teleported_back` X5 6 / 6 (86.36). New: that fifth needs E6. `teleported_back` X5 4.8 / 6 (85.16); `never_released`
  (the hand still on the returned brush, no E6) X5 4.8 -> 3.6 (78.09 -> 76.89); success unchanged. No stored runs to
  re-score.


### CHOICE ST-Q1 (2026-11-16; rebound note, AUTHORING 14 window rule)

C5 judged the closing speed only in the HOLD_S + 0.3 s before the FINAL entry into the closed band. A lid slammed shut that
rebounds out of the band and is then closed gently was judged by the gentle close alone. The window now opens HOLD_S + 0.3 s
before the FIRST entry into the band since the lid was last >= 15 deg from closed (chosen: 5 x the band; `slam_lo` in
rubric.py). If the lid was never that far open before the event, the window is the old one. Probe (the success fake with the rubric's state rewritten to a slam at 1.5 x the zero-credit speed, a
rebound to 2 x the band within 0.1 s, and the original gentle entry 0.8 s later): C5 4.00 -> 1.11 (total 100.00 -> 97.11); the success fake is
unchanged. No fakes.py entry (the probe rewrites the state function, not the log). `--qa --no-sim` READY.
