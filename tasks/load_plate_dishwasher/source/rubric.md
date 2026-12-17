# Rubric: load a plate into the dishwasher (ADL-013, task load_plate_dishwasher), pending_physics

2026-11-14. Source row: tasks/adl_library.csv ADL-013 ("Pull the door down, slide out the lower
rack, set the plate upright between the tines, slide the rack back in, and close the door." Success: "Plate upright in
the lower rack; rack pushed in; door closed."). Text ../text.md, code ../rubric.py, fakes ../fakes.py, tests
tests/test_rubric_load_plate_dishwasher.py, feasibility.md. 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: objects `dw_door`, `dw_lower`, `dw_upper` (handle frames), `plate`; entities `dw`, `dw_door(_leaf)`,
`dw_lower` / `dw_lower_rack`, the upper rack's, `plate`, `table`, `floor`; extra/*_q (not trusted), extra/stance_*.
Derived: fixture q from the handles' poses (judgment call 1); `in_slot` = the plate's centre (12 mm up its axis from its frame)
inside one tine gap's box (constants slots, moved with the rack), its axis >= 60 deg from vertical, touching the rack;
`placed` = in_slot and untouched (judgment call 2).

| ID | Event | Definition |
|---|---|---|
| E1 | Door down | >= 80 deg; a body contact when it moved 3 deg |
| E2 | Lower rack out | >= 30 cm; a body contact when it moved 1 cm |
| E3 | Plate lifted | held lifted in a grasp (either hand) 0.2 s |
| E4 | Plate in the tines | after E3: placed 0.3 s |
| E5 | Rack pushed in | after E4: rack <= 1 cm with the plate in its slot, 0.3 s |
| E6 | Door closed | after E5: door <= 2 deg, rack in, 0.3 s |
| E7 | Arm hangs again | after E6 |

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order | fraction of E1<E2, E2<E4, E3<E4, E4<E5, E5<E6, E6<E7 |
| M2 | 8 | Standing and balanced | x p. whole-body block |
| M3 | 3 | Person-like time | ramp(onset -> E6; 20 -> 40 s) |
| M4 | 2 | Direct reach | path ratio to the door, 1.6 -> 2.5 |
| M5 | 2 | Arm hangs again | gate E6 |
| M6 | 6 | Plausible motion | x p |
| C1 | 6 | Carried in a grasp | 2: E3; 4: ramp(fraction of [E3, E4) not grasped (taskkit grasped_by); 10 % -> 50 %) |
| C2 | 4 | Person-like grip | gate E3. band(grip / load; 1.0 / 4.5-9.3 / 18.6) |
| C3 | 5 | Door and rack by their handles | mean over the 2 openings: handle >= 50 % -> 1, the part -> 0.5 |
| C4 | 5 | Person-like forces | gate E1. ramp(peak body force on door and rack; 40 -> 100 N) |
| C5 | 5 | Only the hands touch things | x p |
| C6 | 5 | No leaning | gate E1. ramp(peak force on counter and tub; 30 -> 100 N) |
| X1 | 15 | **Plate upright in the lower rack, rack in** (end) | binary: placed and rack <= 1 cm at the last frame; stance kept |
| X2 | 8 | **Rack pushed in** | gate E2. q <= 1 cm at the end |
| X3 | 10 | **Door closed** | gate E1. <= 2 deg at the end |
| X4 | 6 | Set upright between the tines and let go | binary E4 |
| X5 | 6 | Not dropped or knocked | gate E3. no floor contact, no > 40 N contact |

Gating and fakes (tests): doing nothing 0; `door_opens_by_itself`, `rack_slides_by_itself` lose their events and
items; `plate_laid_flat` (on the rack, flat), `plate_on_the_door` (left on the open door) never reach E4; `rack_left_out`
loses X2 and X1; `door_left_open` X3; `dropped` X5; `fell` M2 / X1; leaning only C6.

Thresholds: door 80 deg, rack 30 cm, closed 2 deg / 1 cm, on edge 60 deg, holds 0.3 s, knock 40 N, time 20-40 s, support
30-100 N: chosen; forces 40-100 N derived (latch 20 N, rack 3-6 N) / chosen; grip band derived (the grip-load v2);
the whole-body block / drink_water for the rest. Scene numbers: dishwasher.py (estimates), catalog dinner_plate.

Assumptions (= text.md): 1. door >= 80 deg, rack >= 30 cm; 2. on edge in a tine gap, released; 3. rack in with the
plate, door closed; 4. grasp / grip / forces = manner; 5. no drop or knock; 6. standing, no leaning; 7. arm hangs again.

Feasibility: pending (the deep squat, feasibility.md); every item unpassed.

## Changes after review (2026-11-14)

- **Rack-out distance (rule (c)).** *Old:* E2 at 30 cm (chosen); X2 gated on E2. *New:* RACK_OUT 0.24 m (derived: the front
  tine bank clears the counter at 0.24 m by the builder geometry); X2 gated on the lower rack moved 1 cm out by the
  body. *Evidence:* a review probe: rack pulled 20-25 cm, plate stood in the bank, rack in, door closed = 84.4 instead of
  98.8. Fakes: `rack_out_25cm` loses nothing; `rack_out_20cm` loses E2 and its order / progress shares but keeps X2.
- **Stance (scene, rule (a) partly).** Heels (-0.30, -0.30) -> (-0.12, -0.30), the plate moved with them
  (on_table [-0.25, 0.20] -> [-0.07, 0.20]) so its pick-up keeps its pose relative to the body. Sphere screen:
  door handle R C 0.70 -> B 0.63 m; the lower-rack tines stay D standing (deep squat,
  the pending_physics gap).
- taskcheck --write-rest --starts READY: 16/16 starts, 11/11 exploits, 16 tests, success 98.8. Stored runs: none.
- Not done (review minors): the plate's tilt-up / slide before 'fingers under it', the rim-cantilever grip band
  m g (2r/a - 1), the plate-in-tine-gap rig.

## Scene change (2026-11-21; task v3)
The plate is `dinner_plate_shell` (catalog.d/HM5i.yaml; rule (a)): the
thin-walled stand-in of the same YCB enamel plate (258 x 24 mm, 279 g, 2.5 mm shell whose underside follows the top),
so the fingers fit under the rim as under the real stamped plate. Same frame (origin at the lowest point, centre 12 mm
up the axis), so plate_centre and every item are unchanged; no threshold moves. Rest log rewritten.

## Scene change (2026-11-25; task v4)

- **Door bar finger gap (AUTHORING 12 rule (c): an unsourced dimension below the sourced range; SCENE only: no points,
  thresholds or item texts changed).** Shared with unload_glasses (same fixture).
  - *Old:* the door bar's axis 30 mm in front of the door face, bar radius 9 mm: a 21 mm finger gap. Both numbers
    were hard-coded in hoigenbench/sim/objects/dishwasher.py with no source tag.
  - *New:* task.yaml `door_bar_offset: 0.036` (a new opt-in builder param, default 0.03 = the old geometry): gap
    27.0 mm (measured on the model); bar radius, length and height unchanged.
  - *Source of the value:* "hand clearance" 1 1/16 in (27.0 mm) on a manufacturer's spec sheet for a 12 in
    centre-to-centre appliance pull; a second sheet of the same maker gives 1 3/16 in (30.2 mm). The smaller one is
    used. Consistent: a dishwasher maker's tubular door handle (3/4 in bar on 1 in standoffs, ~25 mm); handle guidance
    of 30-50 mm around a handle (1983 Human Factors review citing Garrett 1971 / a US Army guide); 1.5 in finger space
    for handrails (US Access Board). Not from any solver result.
  - *Why it matters for the body:* the fingers' distal capsules are 13.3-16.6 mm thick and rigid; 21 mm left 2.2 mm a
    side. Whether the hook is feasible at 21 mm was never isolated (the hand in that run was yawed), so this is NOT a rule (a)
    change.
  - *Tests / runs:* taskcheck --write-rest --starts READY (rest log rewritten; 16/16 starts, 11/11 exploits, 16 tests,
    success 98.8, null 0.00). Stored runs: the L1 rig evidence (the 2026-11-21 / 11-22 rigs) was taken on the 21 mm bar and is
    not re-run; no body claim exists on either task.

## Changes v8 (2026-12-04)
- Scene: the top drawer starts pulled out 0.36 m (opt-in dishwasher param `drawer_q0`, constants `q_start`); feet and plate
  8 cm left (feet (-0.20, -0.55), plate (-0.16, 0.05)) so the hanging right hand clears the open drawer's front (index finger
  30 mm into it at the v7 stance, measured; ~40 mm clear at v8).
- Events renumbered (the pull is not scored): E1 plate lifted (old E3), E2 in the tines (old E4), E3 drawer pushed in (old
  E5, now also: moved 1 cm in from its travel at E2 with a body contact then), E4 drawer shut (old E6), E5 arm hangs (old E7).
- Items (same ids, points, categories): M1 order over E1<E2<E3<E4<E5; M3 onset -> E4; M4 reach to the plate (was the door);
  M5 gate E4; M6 smoothness up to the first plate touch; C1 / C2 / C6 / X5 gate E1 (plate lifted); C3 = the drawer pushed in
  by hand on its bar or front (>= 50 % of the push 1, >= 20 % 0.5); C4 gate E3; X1, X2, X3 gate E3 (so a drawer that shuts
  untouched, or a push without loading, scores none of them). Thresholds unchanged.
- Fakes: success_log without the pull; exploits drawer_shuts_by_itself (new), plate_laid_flat, plate_on_the_door,
  rack_left_out, door_left_open, dropped, fell, leaning (rack_out_20/25cm, door_opens_by_itself, rack_slides_by_itself
  removed: no pull). taskcheck --write-rest --starts READY (success 100, 8/8 exploits, 16/16 starts).
