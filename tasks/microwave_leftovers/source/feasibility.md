# Feasibility: microwave_leftovers (ADL-052) - DRAFT

2026-11-14. Body: SMPL-X v1.1 neutral, betas 0, `body: {preset: v3}`, seated as drink_water.

## 1. Reach (kinematic)

Tool: hoigenbench/validation/seated_reach.py. The oven is five analytic keep-out
boxes (floor, top, left wall, panel block, back) open at the front.

| contact | hand / kind | point | class | shoulder dist |
|---|---|---|---|---|
| btn_door_press (index tip on the door-release key, finger +y) | R press | (-0.0735, 0.0135, 0.795) | A | 0.505 |
| door_edge_ajar (fingers round the free edge at 24 deg) | R hook | (-0.165, -0.124, 0.88) | A | 0.433 |
| door_edge_90_L (the open door's free edge, swung shut) | L hook | (-0.486, -0.31, 0.88) | A | 0.359 |
| door_push_45_L (palm on the outer face at 45 deg) | L palm | (-0.274, -0.193, 0.88) | A | 0.255 |
| bowl_pick_R (rim nearest the person, fingers in) | R pinch | (0.10, 0.125, 0.796) | A | 0.552 |
| bowl_pick_L_near (rim nearest the person, fingers in) | L pinch | (0.10, 0.119, 0.796) | A | 0.601 |
| bowl_pick_L (rim, fingers pointing right) | L pinch | (0.025, 0.20, 0.796) | D (wrist at its margin) | 0.645 |
| bowl_place_L_near / _R_near (rim nearest the person at the turntable centre, fingers pointing in) | L / R pinch | (-0.3095, 0.119, 0.845) | A / A | 0.548 / 0.704 |
| bowl_place_L / _R (rim nearest the opening, fingers pointing left) | L / R pinch | (-0.2285, 0.20, 0.845) | D / D | 0.608 / 0.717 |
| bowl_place_L_side (hand round the bowl's right side) | L power | (-0.2245, 0.20, 0.819) | D (wrist at its margin) | 0.615 |
| btn_min_press | R press | (-0.0735, 0.0167, 0.88) | A | 0.478 |

Every required step has a class-A contact. The bowl is set down at the turntable's centre holding it by the rim nearest
the person with the fingers pointing into the oven (class A for either hand); the first-tried hold with the fingers
pointing sideways across the opening was class D for both hands (wrist / elbow at their margins), so the text does not
ask for it. The left hand picks the bowl up by the same near-rim hold (class A); with the fingers pointing right it is
class D. The text therefore describes the near-rim hold for the whole carry.

## 2. Mechanism rig: PASS

The oven alone with the tasks' solver options (noslip 10); forces applied by the rig only.

| check | result |
|---|---|
| latched door, 20 N pull at its free edge for 1 s | 1.0 deg (the latch play); still latched |
| 1 N on the door key and on the "1 min" key, 0.5 s each | no press, nothing changes |
| 7 N on the door key | one press, unlatched, the door springs ajar to 23.7 deg |
| "1 min" (5 N) with the door open | press counted, oven not started |
| 4 N push on the door's outer face near the edge | closed (0.0 deg), latched again |
| "1 min" with the door latched, then again | running, 59.4 s left; then 118.8 s |
| "stop" | stopped, timer 0 |

Two geometry lessons from the rig (microwave.py docstring): the housing is static, i.e. welded to the world, so MuJoCo's
parent filter does not remove contacts between it and its moving children; the first build's key caps sat on the
panel face and could not be pressed, and the door's free edge jammed against the panel at 2.7 deg (its back corner
swings 1.3 mm toward the panel near 5 deg). The caps now float in front of the panel by their travel + 0.5 mm, and the
door has a 2 mm side gap (derived). Scene check (scene_check.py): the oven and the bowl 0.00 mm / 0.00 deg over 2 s,
audit clean, the oven hook classified "object mechanism hook (allowed)".

## 3. Physics notes

- The turntable does not rotate (no motor); the oven's running state is its logged logic.
- The latch is the hinge's own upper limit narrowed to 1 deg while latched (a stiff internal stop, like a latch hook):
  pulling the closed door does not open it; only the release key does. The pop-open spring (0.4 N m below 12 deg) is
  chosen.
- Key forces and travels are estimates (no measured microwave key found); all are below the ADA 309.4 ceiling of
  22.2 N.

## 4. Items no body has passed yet

No body or policy has attempted the task: every item from E2 on is unverified on a body. Expected hard parts: the
fingertip presses on a vertical panel close to the table edge (tv_remote's press is not yet achieved by the library),
pulling the ajar door by its free edge through its arc (a cabinet-door arc test passes 5/10 held out), lifting a 0.63 kg
bowl by its rim with one hand, and lowering it at the turntable centre 15 cm inside the oven.
