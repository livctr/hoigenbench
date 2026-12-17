# close_window feasibility (2026-11-15; MuJoCo 4.0.1)

## Reach (standing; the ReachChecker in hoigenbench/validation/standing_tasks.py)

A standing-reach wrapper over that checker, with a target list. Feet at the origin facing +y, the
wall's interior face 0.40 m ahead, lower sash inner face 0.46 m, meeting rail top 1.59 m raised / 1.44 m closed. Wrist
targets 6-8 cm behind / above each contact. Classes: A = arm only, B = with the trunk, D = neither.

| contact | R | L |
|---|---|---|
| rail top, raised, x +0.12 | A | A |
| rail top, raised, x -0.12 | A | A |
| rail top, closed, x +0.12 | A | A |
| rail top, closed, x -0.12 | A | A |
| sash lift, raised, own side (x +-0.22) | A | A |
| sash lift across the body | D | D (not required) |
| knob at 0 / 90 / 180 deg | A / A / A | A / A / A |

COM shift <= 10 mm, forward margin >= 21 mm at every class-A target. NOT modelled by the checker: the wall and stool as
keep-outs (the stool's edge is 0.35 m ahead of the feet, below the hands' paths), an ankle lean.

## Mechanism rig (window_rig.py)

Forces on the parts (xfrc, rig only) while the standing body idles through env.step (balance v2 runs):

| test | result |
|---|---|
| idle 3 s | sash drift 0.0 mm, cam drift 0.0 deg (the balanced sash holds by friction) |
| push down on the rail, ramp 0 -> 30 N, then 15 N | starts at 13.5 N; closed 2.48 s into the ramp (~1 s at 15 N); peak 0.15 m/s, 0.14 m/s over the last 2 cm |
| lock: tangential force at the knob, ramp 0 -> 6 N | starts at 1.8 N (0.09 N m); at the 180 deg stop 1.2 s later |
| lift test, locked, 40 N up | the sash rises 3.1 mm and stops on the keeper's lip; cam stays at 180 deg |
| lift test, unlocked, 25 N up | the sash opens (320 mm: sanity) |
| lock first (cam at 180 deg, sash up 0.15 m), 25 N down | the sash stops 9.5 mm open on the keeper (not closed) |

## Physics notes

- The sash balance is the slide joint's own MJCF spring (k 10 N/m, preload = the 6 kg sash's weight at 0.15 m) plus
  frictionloss 12 N and damping 20 N s/m: ordinary passive joint physics inside one object. The cam lock is a hinge
  with frictionloss and stops; the lock holds by contact of its blade with the keeper's lip. No hooks apply forces
  (QHook only reports q).
- Items no body has passed yet: all (no policy has attempted the task). The hardest part is expected to be the cam
  turn: a 50 mm handle swept half a turn by a fingertip or a lateral pinch at shoulder height.
