# cabinet_knob (ADL-084) rubric source (2026-11-15)

Logged: entities `cab` (carcass + door), `cab_knob` (knob + thread follower), `cab_knob_screw` (screw), `driver`
(screwdriver), `drawer` (the fixtures.py drawer: handle, box, mount); frames `cab_door` (rotates about the hinge, -z), `cab_knob`
(z toward the door), `cab_knob_screw` (z = thread axis toward the head). Extra: `cab_knob_thread_{engaged, angle, h,
part}` (thread.py), `cab_door_q`, `drawer_q`. Constants: `cab.thread` (pitch 0.7 mm, phi0 = 3 pi, seat_pos, clamp_deg
30), `cab.hinge.axis_world`, `drawer.joint.axis_world` / `handle_pose0`.

## 1. Events (either hand for every role, AUTHORING 14.1)
| id | name | rule |
|---|---|---|
| E1 | drawer opened | drawer q (from its handle pose) >= 12 cm, a body link on the drawer in the second before |
| E2 | screwdriver taken | after E1: a hand grasps it (thumb + >= 1 finger, opposed), >= 3 cm above where it lay, off the drawer, 0.2 s |
| E3 | door opened | door angle (from the door frame) >= 45 deg, a body link on the door / knob / screw in the second before |
| E4 | knob tightened | after E2 and E3: phi (from the poses, helix-consistent, engaged) <= 35 deg; >= 50 % of the frames where phi falls > 10 deg/s have the driver on the screw and a hand grasping the driver; both in the second before |
| E5 | door closed | after E4: door <= 2 deg, a body link on the door / knob / screw in the second before |
| E6 | drawer closed | after E2: drawer <= 1 cm, a body link on it in the second before |
| E7 | hands home | after E5 and E6: both wrists home (5 cm, 30 deg), stationary, 0.2 s |

## 2. Motion (25) and contact (30)
M1 5 order (E1<E2<E4, E3<E4<E5<E7, E2<E6<E7); M2 2 seated (progress); M3 4 time onset -> E7 full <= 45 s, 0 at 90 s;
M4 5 plausibility (progress); M5 3 both wrists home (gate E5); M6 3 path ratio of the reach to the drawer; M7 3 the
screwdriver at the end on the table / drawer / cabinet, let go, still (gate E4; hole 17: an end state, a held tool at
the edge does not count as fallen).
C1 8 the other hand on the knob on the turning frames: full >= 80 %, 0 at 40 % (gate E4); C2 6 the screwdriver grasped
by its handle (thumb or palm on the handle zone + 2 fingers, opposed) on the turning frames: full >= 90 %, 0 at 50 % (gate
E4); C3 6 allowed contacts (progress): hands on the cabinet / knob / screw / screwdriver / drawer / table top, forearms
and upper arms also on the cabinet and drawer (hole 18); C4 4 the screwdriver's slide in the drawer box before the grasp
closes: full <= 1 cm, 0 at 4 cm (gate E2; measured in the sliding box's frame, hole 10); C5 6 blade on the screw on the
turning frames: full >= 90 %, 0 at 50 % (gate E4).

## 3. Manipulation (45)
X1 5 E1; X2 6 E2; X3 5 E3; X4 17 E4 (the success criterion "knob no longer wobbles"); X5 5 E5; X6 4 E6; X7 3 end state:
knob tight, door closed, drawer closed, no body on them (gate E4).

## 4. Gating and anti-exploit (AUTHORING 14 holes 1-18; fakes.py EXPLOITS)
- hole 1: C1 / C2 / C5 / M7 / X7 gated on E4 (the tightening), C4 on E2; tool_taps_at_end (fingers turn, the blade
  touches only at the end): no E4.
- hole 2: no force items (C4 is a displacement).
- hole 3: E4 needs phi itself <= 35 deg (net progress of 505 deg); wiggle (+-30 deg at 2.5 Hz): no E4.
- hole 4: M7 reads the end state (no hand, still, supported), not the last touch.
- hole 5: the door / drawer events need only the mechanism state + any body contact; E4 needs the screwdriver because the
  ADL names it (the exception in hole 5); fingers_turn: no E4.
- hole 6: perturbed starts move only the screwdriver inside the drawer box (>= 4 cm from its walls); --starts audits and
  rest-checks all 16.
- hole 7: door_shuts_itself (no body contact) and tool_not_held (the screw turns with no hand on the tool): no E5 / E4.
- hole 8: X5 / X6 come from E5 / E6, which need E4 / E2 first; X7 gated on E4; no_turn: X4 X5 X7 = 0.
- hole 9: X7 needs no body on the cabinet / drawer at the last frame.
- hole 10: C4 measures the slide in the drawer box's own frame (the box carries the tool when it opens).
- holes 11, 12, 14, 16, 17: n/a (no limp material, no taut fake, no speed item, no blades closing on material, no fall
  check over held frames: M7 is an end state).
- hole 13: roles follow whichever hand grasps the tool frame by frame (driver_holder); other_hand (mirrored success)
  keeps every event.
- hole 15: the door counts as moved by a body link on the door, the knob or the screw (the knob pulls the door).
- hole 18: forearms / upper arms allowed on the cabinet and the drawer.
- tampered signal: phi is computed from the logged poses and its axial offset must match the helix; tampered_thread
  (the extra says tight, the poses never turned): no E4.

## 5. Thresholds
HOLD_S 0.2 s chosen (drink_water); DRAWER_OPEN 12 cm derived (the screwdriver lies 8-14 cm behind the drawer front:
out 12 cm it is clear of the carcass); DRAWER_CLOSED 1 cm chosen (utensils_in_drawer); DOOR_OPEN 45 deg chosen (the
inside of the door within reach of the screwdriver); DOOR_CLOSED 2 deg chosen (1 cm at the free edge); MOVED_BY_BODY 1 s
chosen; LIFT 3 cm chosen; TIGHT_DEG 35 derived (clamp 30 deg in a18_knob.py + 5 deg for the 60 Hz log; the rig stalls at
26-27 deg); H_AGREE 0.4 mm chosen; TURN_RATE 10 deg/s, TOOL_FRAC 0.5 chosen (lamp_bulb); C1 80 / 40 %, C2 90 /
50 %, C5 90 / 50 % chosen; C4 1 / 4 cm chosen (lamp_bulb); M3 45 / 90 s estimate (a person ~25-35 s: drawer 2 s, tool
3 s, door 2 s, blade into the slot 3-4 s, 1.5 turns in 3-5 wrist strokes of ~1.5 s, door 2 s, tool down and drawer 4 s)
/ chosen 2x; home 5 / 20 cm chosen; HANDLE_Z derived (a18_screwdriver geometry).

## 6. Assumptions from ambiguous text
text.md readings 1-7.

## 7. Lessons applied
lamp_bulb's thread signals and tool-hand fraction, utensils_in_drawer's drawer reading from the handle pose, sippy_cup's
rig-first (a mechanism rig before the rubric), hole 15 (knob pulls the door), hole 18.

## 8. Feasibility status
source/feasibility.md: reach and the knob rig. No body has attempted the task. No grip-band item: the screwdriver
(75 g) is under the kit's 0.1 kg floor for K.check_grip_band.
