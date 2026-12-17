# Feasibility: bottle_backpack (ADL-089)

Status: draft. All rigs run in the task scene (body present and idle, the scene's own solver: CG 300
iterations, noslip 10, dt 2 ms) on MuJoCo 4.0.1.

## 1. Scene numbers (from the builders)

- Counter: kettle_fill's roll-under sink_counter, top 0.74 m, y 0-0.61; basin box x -0.24..0.14, y 0.09..0.35, floor
  z 0.59 (taskkit sink("roll_under")).
- Faucet (faucet_emitter, the plumbing mechanism, kettle_fill's placement): lever post (-0.13, 0.31), lever
  grip toward the person from (-0.13, 0.298, 0.87); outlet (-0.05, 0.15, 0.968); outlet_radius 7 mm (a junior M16.5
  aerator's ~14 mm stream [E]); water = particles.py water, r 3.5 mm, v_p 2.8e-7 m3 (bottle.py's calibration
  V_P_CALIBRATED), N 1400 (0.39 l: a full bottle plus ~15 %).
- Bottle: bottle.py threaded_bottle, drink_water's parameters except body_height 0.10 m (375 ml: V_interior 0.380 l to
  the mouth, measured from the fill rig 1212 particles = 0.892 V) and fill_count 0. Cap = drink_water's 28 mm closure,
  neck v3 thread catch, coast stop; h_seat 0.134 m, phi_eng 390 deg (1.08 turns), breakaway 0.12 N m, running 0.06 N m
  (bottle.py and its sources; unchanged).
- Backpack (a33_backpack.py, new): one free rigid body 0.15 x 0.28 x 0.40 m, 1.5 kg [E], friction 1.0 (the scene's
  support rule); side pocket = a 16-sided sleeve of 3 mm walls, r_in 38 mm (bottle 34 mm + 4 mm [C]), floor top 24 mm
  over the pack's base, 0.10 m deep [E: daypack side pockets 10-18 cm], axis at (0.42, 0.219) in the official start:
  floor top z 0.764, rim z 0.864.

## 2. Reach (`hgb taskcheck` with source/reach.yaml)

| contact | hand, kind | class |
|---|---|---|
| bottle_grasp_start | R power | A |
| cap_pinch_start_R / _L | pinch from above | A / A |
| bottle_steady_L | L power on the bottle at the start | B |
| lever_lift_L / lever_push_down_L | L power / palm (kettle_fill's) | B / B |
| bottle_under_spout_R | R power, mouth 5 cm under the outlet | A |
| pocket_insert_R / pocket_insert_front_R | R power, base 1 cm over the rim (side / front) | B / A |
| bottle_in_basin_R (optional) | R power on the basin floor | D: the text says to hold the bottle in the stream |
| pack_steady_L (optional) | L palm on the pack's near panel | D: steadying the pack is optional (it stands on its own, rig 3) |

The two optional class-D contacts carry a `decided:` field in reach.yaml (neither is required by the text).

## 3. Mechanism rigs

1. **Fill (fill_rig.py -> fill_rig.json).** Bottle without its cap stood on the basin floor under the outlet (rig:
   qpos), lever set to 25 deg (full). Flow into the bottle 162 particles/s (45 ml/s: the release waits while the bore
   is busy, faucet_emitter); 85 % of V reached at 7.5 s; end fill 0.892 V (1212 particles), top particle 0.105 m over
   the base (below the shoulder at 0.10-0.13; the neck stays clear for the lid).

   | offset of the bottle axis from the stream | spill | fill at the end |
   |---|---|---|
   | 0 mm | 0 % | 0.892 |
   | 3 mm (x) | 0 % | 0.892 |
   | 5 mm (y) | 0 % | 0.892 |
   | 6 mm (x) | 80 % (the stream hits the rim and pushes the bottle 8 mm further) | 0.208 |

   So the stream must enter within ~5 mm of the mouth's axis, as a narrow stream into a 22 mm mouth does at a real tap.
   Step cost: 12.7 ms/step while water flows into the bottle; 2.8 ms idle (1400 parked particles); the full-size
   0.5 l bottle (1700+ particles) cost 16.9 ms/step, hence adaptation 5.
2. **Pocket (pocket_rig.py -> pocket_rig.json).** The capped bottle pre-filled with 1100 particles (rig: bottle.py's
   own fill of the same particle model) set by qpos over the pocket and released at rest:

   | start (offset toward the person, tilt, base over the rim) | result |
   |---|---|
   | 0 mm, 0 deg, 10 mm | seated on the floor (0.0 mm), 0.1 mm off the axis |
   | 3 mm, 4 deg, 10 mm | seated, 1.5 mm off the axis, upright |
   | 0 mm, 8 deg, 30 mm | seated, 0.4 mm off the axis, upright |
   | -3 mm, -6 deg, 5 mm | WEDGED: base 85 mm over the floor, tilted 14 deg |

   The pack never moved (<= 0.01 mm, 0.01 deg). A bottle let go tilted near the rim can wedge (friction 1.0, the
   scene's rule; real nylon on PET is lower, not sourced); a hand pushes it down, or lowers it upright. This is why the
   pocket item needs the base on the floor and the bottle upright (text reading 5).
3. **Thread.** drink_water's neck v3 closure, unchanged: unscrew / catch / re-screw are validated there (drink_water
   official 94.1 unassisted with all 16 events, incl. the re-screw; cap twist and thread catch physics). With the bottle full the water's top (0.105 m) is 3 cm under the neck, so the lid meets no water.
4. **Rest.** All objects rest still after the settle (taskcheck: drift <= 0.02 mm); the audit is clean (taskcheck).

## 4. Physics notes and gaps

- The pocket is rigid: no stretch, no grip on the bottle (adaptation 4). A real elastic pocket would also hold a
  bottle that is pushed in tilted; here a tilted release can wedge (rig 2).
- The water is granular (3.5 mm frictionless spheres, ~0.28 ml each); the level reads in steps of ~1 % of V.
- Spill splashes are coarse: a stream on the rim pushes a 200 g bottle shell standing in the basin (rig 1, 6 mm).
- No body has run this task. The items no body has passed yet: everything after the first grasp (the unscrew and
  re-screw are passed by drink_water's policy on the same closure; the fill under a stream, the insert into the
  sleeve and the hand-off of the lever are new).
- Cost: ~3-13 ms/step (above); a 120 s episode is ~10-25 CPU minutes.
