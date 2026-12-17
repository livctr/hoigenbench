# Rubric: unload clean glasses from the dishwasher (ADL-056, task unload_glasses), pending_physics

2026-11-14. Source row: tasks/adl_library.csv ADL-056 ("Open the dishwasher and pull out the top
rack, open the cabinet, move each glass to the cabinet shelf upright, then push in the rack and close both doors."
Success: "All glasses upright in the cabinet; rack in; both doors closed."). Text ../text.md, code ../rubric.py,
fakes ../fakes.py, tests tests/test_rubric_unload_glasses.py, feasibility.md. 100 = Motion 25 + Contact 30 +
Manipulation 45. Written at the real scene; no body can attempt it yet (the deep reach, feasibility.md).

## 0. Primitives

Logged: objects `dw_door`, `dw_lower`, `dw_upper` (handle frames), `cab` (the cabinet door's handle), `glass1/2`; entities
`dw`, `dw_door` / `dw_door_leaf`, `dw_upper` / `dw_upper_rack`, the lower rack's, `cab` / `cab_door` / `cab_mount`,
the glasses, `table`, `floor`; extra/*_q (not trusted), extra/stance_*. Derived: each fixture's q from its handle's pose
(fixture helpers, CHOICE 1); `in_cab(g)` = the glass's base centre inside the cabinet's carcass box, tilt <= 15 deg,
resting on the carcass; `placed(g)` = in_cab and untouched (CHOICE 2).

| ID | Event | Definition |
|---|---|---|
| E1 | Dishwasher open | door >= 80 deg; a body contact when it moved 3 deg |
| E2 | Top rack out | >= 25 cm; a body contact when it moved 1 cm |
| E3 | Cabinet open | >= 70 deg; a body contact when it moved 3 deg |
| E4 | First glass in | after E2: a glass placed for 0.3 s |
| E5 | All glasses in | after E2: every glass placed for 0.3 s |
| E6 | Rack pushed in | after E5: rack <= 1 cm, 0.3 s |
| E7 | Doors closed | after E6: both doors <= 2 deg and the rack in, 0.3 s |
| E8 | Arm hangs again | after E7 |

## 1-3. Items

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order | fraction of E1<E2, E2<E4, E3<E4, E4<=E5, E5<E6, E6<E7, E7<E8 |
| M2 | 8 | Standing and balanced | x p. whole-body block |
| M3 | 3 | Person-like time | ramp(onset -> E7; 30 -> 60 s) |
| M4 | 2 | Direct reach | path ratio to the dishwasher door, 1.6 -> 2.5 |
| M5 | 2 | Arm hangs again | gate E7 |
| M6 | 6 | Plausible motion | x p |
| C1 | 6 | Each glass lifted in a grasp | fraction of glasses held lifted (taskkit held_lifted, either hand) |
| C2 | 4 | Person-like grip | gate E4. band(median grip / load; 1.0 / 4.5-9.3 / 18.6) |
| C3 | 5 | Doors and rack by their handles | mean over the 3 openings: handle >= 50 % -> 1, the part -> 0.5 |
| C4 | 5 | Person-like forces | gate E1. ramp(peak body force on doors and rack; 40 -> 100 N) |
| C5 | 5 | Only the hands touch things | x p. taskkit allowed contacts |
| C6 | 5 | No leaning | gate E1. ramp(peak force on counter, tub, cabinet; 30 -> 100 N) |
| X1 | 18 | **All glasses upright in the cabinet** | 18 x fraction placed at the last frame; 0 if the stance was lost |
| X2 | 7 | **Rack in** | gate E2. q <= 1 cm at the end |
| X3 | 7 | **Dishwasher door closed** | gate E1. <= 2 deg at the end |
| X4 | 7 | **Cabinet door closed** | gate E3. <= 2 deg at the end |
| X5 | 6 | No glass dropped or knocked | gate: a glass lifted in a grasp. No glass on the floor or in a > 30 N contact |

## 4. Gating and anti-exploit

Doing nothing 0. Mechanisms re-checked from the poses with a body contact (`door_opens_by_itself`,
`rack_slides_by_itself`); `a_glass_left_in_the_rack`, `put_away_upside_down`, `left_on_the_counter` never reach E5;
`dropped` loses X5; `rack_left_out`, `cabinet_left_open` lose X2 / X4; `fell` M2 / X1; leaning only C6 (tests).

## 5. Thresholds

Door open 80 deg, rack 25 cm, cabinet 70 deg, closed 2 deg / 1 cm, upright 15 deg, holds 0.3 s, knock 30 N, time
30-60 s, support 30-100 N: chosen. Forces 40-100 N: derived (door latch 20 N, racks ~3-6 N, cabinet catch ~20 N,
the builders) / chosen. Grip band: derived (grip-load v2). Stance, feet, home, contact, LDLJ: the whole-body block /
drink_water (chosen / placeholder). Scene numbers: dishwasher.py (estimates; the 24 x 34 in class V-cit), the
cabinet_door fixture (its sources), catalog drinking_glass.

## 6. Assumptions (= text.md "Ambiguities and readings")

1. Door >= 80 deg, rack >= 25 cm, by the handles = manner. 2. Cabinet >= 70 deg. 3. Each glass upright inside the
cabinet, released; turning it over is free. 4. Rack and doors closed at the end. 5. Grasp, grip and forces = manner.
6. No glass dropped or knocked. 7. Standing, no leaning. 8. Arms hang again.

## 7-8. Lessons and feasibility status

The dishwasher's first version sprang its own door open (rack bars through the door line): found at the scene's rest
check, fixed in the builder. Pending: no item can be attempted until the deep-reach skill exists (feasibility.md).

## Changes (2026-11-14)

- **CHOICE UG-1 (rule (c)).** *Old:* E2 at 25 cm (chosen); E4 / E5 searched after E2; X2 gated on E2. *New:* RACK_OUT
  0.20 m (derived: the front row's pegs at y 0.16 + the glass radius 0.035 = 0.195 m clear the tub); E4 / E5
  searched from E1; X2 gated on the rack moved 1 cm out by the body. *Evidence:* a probe: rack pulled 22 cm, both
  glasses put away, everything closed = 61.3; fake `rack_out_22cm` now loses nothing.
- **CHOICE UG-2 (chain, AUTHORING 7.2).** *Old:* E6 (rack in) searched after E5 (every glass placed), so one glass
  left tilted cost E6-E8. *New:* E6 searched after the last glass placed (E5, or the last one in), and only once the
  body moved the rack out. Fakes: `a_glass_left_in_the_rack` now fires E6 / E7 (loses E5 and its items only);
  `rack_slides_by_itself` loses E2, E6 and X2.
- **CHOICE UG-3 (scene, rule (a) partly).** Heels (-0.30, -0.30) -> (-0.12, -0.30) (toe ~7 cm clear of the open
  door's edge). Sphere screen:
  glasses (rack out 0.30) R 0.92 / 1.02 m -> 0.84 / 0.92 m (still D standing: the deep squat stays the
  pending_physics gap), the dishwasher door handle R C 0.70 -> B 0.63 m, the cabinet handle A for both hands.
- taskcheck --write-rest --starts READY: 16/16 starts, 11/11 exploits, 16 tests, success 98.8. Stored runs: none.

## Scene change (2026-11-25; task v3)

- **Task v3 (AUTHORING 12 rule (c): an unsourced dimension below the sourced range; SCENE only: no points,
  thresholds or item texts changed).** Shared with load_plate_dishwasher (same fixture).
  - *Old:* the door bar's axis 30 mm in front of the door face, bar radius 9 mm: a 21 mm finger gap. Both numbers
    were hard-coded in hoigenbench/sim/objects/dishwasher.py with no source tag.
  - *New:* task.yaml `door_bar_offset: 0.036` (a new opt-in builder param, default 0.03 = the old geometry): gap
    27.0 mm (measured on the model); bar radius, length and height unchanged.
  - *Source of the value:* "hand clearance" 1 1/16 in (27.0 mm) on a manufacturer's spec sheet for a 12 in
    centre-to-centre appliance pull; a second sheet of the same maker gives 1 3/16 in (30.2 mm). The smaller one is
    used. Consistent: a dishwasher maker's tubular door handle (3/4 in bar on 1 in standoffs, ~25 mm); handle guidance
    of 30-50 mm around a handle (1983 Human Factors review citing Garrett 1971 / a US Army guide); 1.5 in finger space
    for handrails (US Access Board). Not from any body-run result.
  - *Why it matters for the body:* the fingers' distal capsules are 13.3-16.6 mm thick and rigid; 21 mm left 2.2 mm a
    side. Whether the hook is feasible at 21 mm was never isolated (the hand in the run was yawed), so this is NOT a rule (a)
    change.
  - *Tests / runs:* taskcheck --write-rest --starts READY (rest log rewritten; 16/16 starts, 11/11 exploits, 16 tests,
    success 98.8, null 0.00). Stored runs: the L1 rig evidence was taken on the 21 mm bar and is
    not re-run; no body claim exists on either task.

## v4 (2026-12-03): double drawer dishwasher

Scene `drawer: upper` (Fisher & Paykel DishDrawer): the top drawer is the "dishwasher
door" and the "top rack". E1 = the drawer >= 10 cm out with a body contact when it moved 1 cm (chosen); E2 >= 20 cm
(UG-1, unchanged); E6 / X2 within 1 cm (unchanged); E7 / X3 = the drawer shut within 3 mm (chosen) and the cabinet
within 2 deg. Glasses y 0.17, glass2 on the peg at x 0.21. Fakes re-specified (one pull, one push; dishwasher_left_ajar).

## v5 (2026-12-04): raised dishwasher, pre-opened drawer and cabinet

Scene: dw raised 0.305 m (12 in, NKBA), `drawer_q0: 0.45` (started fully out), counter x -0.80..0.10 (as load_plate_dishwasher
v6), feet (-0.20, -0.40), glasses `drinking_glass_tall` (0.14 m, catalog.d/S11de.yaml) on the front pegs (y -0.28), cabinet
0.30 x 0.40 x 0.40 on the tall unit (x 0.10-0.40, shelf 1.19 m), hinge right, `open_deg0: 60` (new opt-in builder param),
episode 120 s. Rubric (only when the constants carry `q_start`): E1 = the first hand contact with a glass, E2 = after E1 a glass
3 cm off its peg with a hand on it (GLASS_UP 0.03, chosen), E3 = the cabinet door swung 3 deg shut with a body contact; X2 / X3
gated on the body pushing the drawer 1 cm in, X4 on E3; C3 = per fixture closing, a hand on the part >= 50 % of it -> 1; M4 =
the reach to the first glass; M1 order E1<E2<E4<=E5<E6<E7<E8 with E5<E3<=E7. Points, thresholds and success texts unchanged.
Fakes: the "by itself" exploits are the closings (cabinet_swings_shut_by_itself, drawer_slides_in_by_itself); rack_out_22cm
removed (no pull). taskcheck --write-rest --starts READY (success 97.85, 11/11 exploits, 16/16 starts).

## v6 (2026-12-04): rim-down storage accepted, door 40, drawer 0.33

Rubric: `upright(g)` (used by in_cab -> placed -> E4 / E5 / X1) = tilt <= 15 deg (base down) OR tilt >= 165 deg (rim
down); on its side still fails. Points, thresholds, events and item texts otherwise unchanged ("upright" in X1's text
reads "standing on base or rim", text.md reading 3). Fakes: `put_away_upside_down` is no longer an exploit; it is replaced
by `put_away_on_its_side` (tilt 90: no E5). Scene: cabinet `open_deg0` 60 -> 40, dishwasher `drawer_q0` 0.45 -> 0.33,
glasses (0.30 / 0.21, -0.218, 0.812) = the rack's front edge in front of the first peg row (rim 6-8 mm clear of the rack
front wall and the pegs at every perturbed start); perturbation.yaml official line updated. taskcheck --write-rest
--starts READY (success 97.85, 11/11 exploits, 16/16 starts, 16 tests).
