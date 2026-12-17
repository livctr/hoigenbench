# toothpaste_brush (ADL-003 "Put toothpaste on a toothbrush"): rubric specification

2026-11-15. STATUS **implemented** since task v2 (the lumped squeeze is built and rigged; was pending_physics).
Implementation: tasks/toothpaste_brush/rubric.py; fakes: tasks/toothpaste_brush/fakes.py; tests:
tests/test_rubric_toothpaste_brush.py. 100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

- **Logged today** (built scene): objects `brush` (catalog toothbrush, free), `tube` (a4_hinged, free base) with
  entity `tube_part` (the flip lid); the static holder `cup` (constants pos, radius, rim_z_world); `extra/tube_q` (the
  lid angle, rad; 0 closed); constants `nozzle_local` (tube frame), the brush's `catalog_parts` (bristles box).
- **Built** (task v2, e6_paste_tube): `particles` (12 x 3 per frame), particle entity `paste`, single
  file in the channel behind the nozzle. The fakes use the real rest log as is (was: 30 planned particles grafted on).
- **Derived signals.** on_bristles(t) = number of particles inside the bristle field's top box in the brush frame
  (x and z within the bristle box + 3 / 4 mm, y from 2 mm below the bristle tops to 12 mm above) moving < 3 cm/s in
  that frame. brush_out(t) = the handle end (brush frame (-0.095, 0, 0.0065)) 1 cm above the cup rim or 1 cm outside
  its radius. bristles_up(t) = the bristle normal (brush +y) within 30 deg of up.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | Brush out of the cup | brush_out, a hand on the brush in the 0.5 s before |
| E2 | Cap open | lid >= 60 deg, a hand on the lid in the 0.5 s before |
| E3 | Paste on the bristles | after E1 and E2: on_bristles >= 3 for 0.3 s, a hand on the tube body in the 1 s before |
| E4 | Cap closed | after E3: lid <= 5 deg for 0.2 s, a hand on the lid in the 0.5 s before, or (v4) the lid pressed on the table (a support touching the lid) while a hand touches the tube body; the contact touches the lid while it is still open (> 5 deg; v5) |
| E5 | Tube set down | after E4: within 1 cm of its rest height, no hand on the tube for 0.5 s; a hand on it within 0.1 s of touchdown |
| E6 | Ready | after E4: the brush gripped (K.grasped_by either hand), bristles up, on_bristles >= 3, for 1 s |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E3, E2<E3, E3<E4<E5 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | E1 -> E6: full <= 20 s, 0 at 40 s |
| M4 | 6 | plausible motion | K.check_plausibility, x progress |
| M5 | 4 | brush drawn out smoothly | LDLJ of the brush hand from its first touch of the brush to E1: full >= -6, 0 at -12; gate E1 |
| M6 | 5 | smooth first reach | LDLJ from the first hand's onset to its first touch of the brush or tube |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | brush held in a grip | K.grasped_by(brush hand) on E1..E6 frames; full >= 80 %; gate E1 |
| C2 | 8 | tube squeezed in a grip, not crushed | grasped share of the second before E3 (full >= 80 %) x band(max summed hand force on the tube from 1 s before E3 to E4, CHOICE TB-Q2: full <= 30 N, 0 at 60 N); gate E3 |
| C3 | 6 | cap flipped with a digit tip | a distal phalanx on the lid in the 0.5 s before E2 = 1, else 0.3; gate E2 |
| C4 | 9 | nothing else touched | hands on brush, tube, lid, cup, table top; paste on the hands is not allowed; x progress |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 6 | brush out of the holder | E1 |
| X2 | 6 | cap flipped open | E2 |
| X3 | 14 | **paste on the bristles** (the success criterion) | E3 |
| X4 | 5 | pea-sized | band(most particles on the bristles after E3; 0 at 1, full 3-15, 0 at 30); gate E3 |
| X5 | 7 | cap closed | E4 (searched after E3: hole 8) |
| X6 | 3 | tube set down | E5 |
| X7 | 4 | brush bristles-up with the paste | E6 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The cap flipped open and shut, nothing else (`cap_only`): 14.6.
- The paste is counted from particles resting on the bristles in the brush's frame, after the brush is out and the
  cap open, with a hand on the tube body in the second before (`ghost_paste`, 38.3; `paste_missed`, 38.3; `no_paste`,
  38.3). Paste onto the brush still in the cup does not count (`brush_left_in_cup`, 14.6).
- The lid's events need a hand on the lid (hole 5; `lid_ghost`, 23.5); the cap closes after the paste (hole 8). Task
  v4: E4 also accepts the lid pressed shut on the table by the hand holding the tube (a support on the
  lid and a hand on the tube body in the 0.5 s before); `lid_ghost` (a hand on the tube, nothing on the lid) still fails.
  Task v5: that contact must touch the lid while it is still open. The stand-up tube is set down on its cap (E5),
  so on v4 the set-down's table contact on an already-closed lid credited a lid that closed with nothing on it
  (`lid_ghost_close`: 100.0 on v4; now E4-E6 fail).
- The ready pose needs the paste still on the bristles (`brush_turned_over`, 87.8) and a grip (`brush_on_open_palm`,
  81.1); E6 does not wait for the tube to be set down (no cliff).
- Holes: 1 / 8 `cap_only`; 5 / 14.1 `mirrored` (100); 7 `tube_dropped` (91.8); 9: the ready pose and the cap are read
  with the hand still on them by design (the ADL ends with the brush in hand); the paste rests relative to the brush.
  Holes 2, 3, 4, 6, 10-18 do not apply (C2's force is a squeeze / crush check, magnitude sum is right there; no
  counted increments; release is judged at touchdown; the cup is far from the tube's range; no displacement manner
  item; no limp material; no work opening).
- Manner fakes: `tube_crushed` (C2), `palm_flip` (C3), `too_much` (X4), `slow` (M3 only).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, SHUT_HOLD_S, TOUCH_S, SQUEEZE_S | 0.3 / 0.2 / 0.5 / 1.0 s | chosen | as drink_water / floss_cut |
| LID_OPEN / LID_SHUT | 60 / 5 deg | chosen | lid range 0-150 deg |
| OUT_DZ | 1 cm | chosen | |
| ON_UP, ON_TOL, REST_V | 12 mm; 3 / 4 mm; 3 cm/s | chosen | a 4 mm bead stacked up to 3 high, overhanging the field |
| N_MIN, PEA | 3; 1 / 3-15 / 30 particles | chosen | pea-sized ~0.25 g (consumer / dental guidance, U) = ~6 particles of 0.044 g |
| UP_TOL, READY_S | 30 deg, 1 s | chosen | |
| SET_DZ, LAND_S | 1 cm, 0.1 s | chosen | |
| GRIP_FULL | 80 % | chosen | |
| SQ_N | 30 / 60 N | estimate / chosen | paste flows from ~6 N (planned onset, to be sourced by the rig) |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's check_smoothness defaults |
| TIME_FULL / ZERO | 20 / 40 s | estimate / chosen | a person ~8-12 s; no timed data found |
| scene: cup r 35 mm x 10 cm; tube ~17 cm, 28 mm, 0.12 kg, lid 3 g, frictionloss 0.003 N m | | estimate | retail holders and 75 ml tubes, U; catalog toothbrush (sourced in the catalog) |
| paste (built, task v2): 12 particles r 2 mm (0.044 g at 1.3 g/ml; 0.52 g), onset 6-7 N a face (rig r7g_law), ~4 mm piston per particle | | estimate / rig | feasibility.md "Squeeze rig" |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-6.

## 7. Lessons applied

floss_cut (lid events with any hand link, the digit tip scored apart); drink_water (particle tasks at 300 iterations);
utensils_in_drawer (a leaning utensil's settled pose copied back from the rest log); AUTHORING 14 as in section 4.

### CHOICE TB-Q1 (2026-11-16; AUTHORING 14 hole 22)

- Old: `on_bristles` counted every particle at rest in the band 0-12 mm above the bristle tops, including paste still
  inside the tube: with the nozzle held 2 mm over the bristles, the paste behind the nozzle mouth was in the band, so E3
  (paste on the bristles) fired with nothing squeezed out, and E4 / E5 followed.
- New: a particle inside the tube (its aabb in the tube frame, the nozzle included) is never on the bristles.
- Fake `nozzle_on_bristles_no_paste` (`no_paste` with the nozzle 2 mm over the bristles on the hold): 89.17 -> 39.67
  (= `no_paste`). Success and the other fakes unchanged.

### CHOICE TB-Q2 (2026-11-16; AUTHORING 14 hole 24)

- Old: C2's crush check (max summed hand force on the tube) read only the second before E3 (paste on the bristles).
  The hand keeps the tube over the brush and then closes the cap (E4, ~2 s later in the success fake), so a crushing
  squeeze after the paste landed was never read.
- New: the force maximum runs from 1 s before E3 to the cap closed (E4; the end of the log if never closed). The grip
  share stays the second before E3. Thresholds unchanged (30 / 60 N).
- Fake `crushed_after_paste` (a 70 N squeeze 0.4 s after E3, the tube held): 100.00 -> 92.00 (C2 8 -> 0). Success and
  the other fakes unchanged.

### Task v2 (2026-11-21; rule a: a larger paste supply is not buildable today)

- Old: fakes.py grafted the PLANNED 30 particles (a helix that does not match the built channel) over the real rest log,
  which already carries the builder's 12; exploit `too_much` scripted 26 particles onto the bristles (more than the tube
  holds); text.md adaptation 4 said PENDING_PHYSICS / planned 30 / no paste comes out.
- Why (a): the squeeze rig's law runs with 20 / 30 particles in the column lost 2 of 8 or burst 4 at a time (mass-normalized
  contacts compress a long column; e6_paste.py PASTE_IMP note), so the modelled supply is 12 (0.52 g, ~two peas).
- New: fakes NP = 12, rest() = the real rest log (no graft), reservoir_local() = the rest log's particles in the tube
  frame; `too_much` = the whole tube (12) with expectation E3 only: X4's upper band (15 / 30) cannot fail with the
  modelled supply (documented; the threshold is not lowered to make an exploit fail). text.md adaptation 4 = the built
  paste; task status implemented, version 2. Thresholds unchanged (N_MIN 3, PEA 1 / 3-15 / 30, SQ_N 30 / 60).
- Evidence: rig runs r7g_seq (8 out, 7 on the bristles), r7g_law_* (0 at 2 / 6 N
  a face, 2 at 7 N, 12 / 12 at 10 / 15 N), re-runs identical.

## 8. Feasibility status

No body has passed any item. The cup, brush and paste tube build and rest; the extrusion is rigged by contact (task v2,
feasibility.md "Squeeze rig"); L1 (2026-11-21).
