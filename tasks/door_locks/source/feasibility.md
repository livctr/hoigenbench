# door_locks: feasibility (2026-11-15)

## 1. Reach (standing; taskcheck skips the seated reach check)

Body: SMPL-X neutral, betas 0, preset v3, standing (static stance), heels' midpoint (-0.055, -0.40), i.e. 0.40 m in
front of the door face and 5.5 cm left of its middle (task v3, 2026-11-27; v1-v2: (0.22, -0.40); the
table below was re-run at the v3 feet with the v2 knob / window positions). Checked with the kinematic ReachChecker (hoigenbench/validation/standing_tasks.py,
`reach_check`, no counter). Targets are the
hand's grip points ~2 cm in front of each part.

| contact | point (m) | R hand | L hand |
|---|---|---|---|
| thumb turn (pinch, palm position) | (0.397, -0.045, 1.054) | arm only, 0.0 mm (COM 5.9 mm) | not reached (189 mm with trunk) |
| thumb turn (the lever wrist pose) | (0.397, -0.025, 1.054) | arm only, 0.4 mm | not reached |
| chain knob, hanging | (0.482, -0.040, 1.175) | arm only, 0.0 mm (COM 6.2 mm) | not reached (205 mm with trunk) |
| track entry window | (0.389, -0.045, 1.290) | arm only, 0.0 mm | not reached (77 mm with trunk) |
| track closed end | (0.430, -0.045, 1.290) | arm only, 0.0 mm | not reached (116 mm with trunk) |

Every required contact is class A for the right hand (arm only, COM shift <= 6.2 mm at v3). The left hand cannot reach
any lock from the v3 stance (v1-v2: the window and closed end only); the events accept either hand (AUTHORING 14.1) and the scene puts
both locks on the right, as a real latch edge does. The perturbed starts move the door <= 3 cm and <= 3 deg (the locks
<= 2.6 cm more): inside the right hand's arm-only region (the targets above are 0.1 mm from the IK solution with no
joint at its margin; a 3 cm shift was not re-checked per start).

## 2. Mechanism rigs (no body, the scene's solver)

**Thumb turn + bolt.** A constant torque about the door normal for 1.5 s, then none for 1.5 s (a test device):
- 0.10 and 0.20 N m: no motion (friction 0.22 N m [E], under BHMA A156.40's 1.02 N m cap);
- 0.25 / 0.30 / 0.40 N m: locks (91.2 / 91.1 / 90.6 deg at the soft end stop; 85 deg after 0.25 / 0.10 / 0.05 s);
  the bolt reaches 25.4 mm and stays when the torque is removed (25.42 mm); the cam error (bolt - k x turn) is
  < 0.03 mm at rest and lags by 2-9 mm only during the 0.05-0.25 s test spins (no hand slows the tab);
- unlocking from locked at -0.25 / -0.40 N m: back to 0 deg, bolt 0;
- no torque: stays at 0 (gravity does not move it).
First version: friction on the bolt joint (1 N) fought the soft cam equality and left the bolt 13 mm behind the turn;
the bolt's friction is now lumped into the turn's (0.22 N m).

**Chain knob in the track.** A rig gripper (a mocap body welded softly to the knob, solref 0.02: a compliant hand
stand-in, never in the task) carries the knob from where it hangs to 25 mm in front of the entry window, head toward
the door, pushes it in, slides it to the closed end, lets go, then 3 s with no hand:

| entry offset | seated after 3 s free | end (s, d, z) mm | peak gripper force insert / slide (N) |
|---|---|---|---|
| centred | yes | 6.55, 4.0, -0.1 | 0.49 / 0.84 |
| z +2 / -2 mm | yes / yes | 6.5, 4.0, -0.1 | 0.50 / 1.58, 0.48 / 2.08 |
| z +3 / -3 mm | yes / yes | 6.5, 4.0, -0.1 | 0.45 / 1.82, 0.92 / 3.71 |
| z +4 mm | yes | 6.56, 4.0, -0.11 | 1.69 / 2.85 |
| s +3 / -3 / +4 mm | yes / yes / yes | 6.57, 4.0, -0.11 | 0.62 / 1.22, 0.39 / 0.88, 1.64 / 1.27 |
| knob tilted 8 deg about the slot | yes | 6.5, 4.0, -0.09 | 0.76 / 1.04 |
| pushed at the lips (s = 30 mm, not the window) | no: blocked, fell back and hangs | -75, 16, -118 | 3.42 / 5.48 |

Capture range >= 4 mm in s and z (the 19 mm window vs the 13 mm head), and the seated knob stays at the closed end
on its own (the chain's weight pulls it toward the holder side, i.e. into the closed end). A head cannot get behind
the lips anywhere but the window.

**v2 mounting (2026-11-26).** The guard's two parts are mounted closer, inside instruction-sheet
tolerances (params closed_end_from_edge 0.0083, holder_from_edge 0.022): pin (0.482, -0.015, 1.3065), hanging knob
head (0.482, -0.015, 1.1705) (8 mm left of v1), track origin / closed end x 0.4487, window centre x 0.3887 (both
11.7 mm right of v1; the section 1 table lists the v1 points, each inside the perturbation's +-3 cm). Pin -> knob eye
with the head in the window: 114.3 -> 94.8 mm of the 121 mm chain (slack 6.7 -> 26.2 mm; 25.6 mm with the head 2 mm
in front of the lips). The table's rig re-run on v2 (6 cases: centred, z +-3 mm,
s +4 mm, tilt 8 deg, at the lips): the same outcomes (seated after 3 s free at s 6.5 mm in the 5 window cases, peak
insert force 0.18-1.57 N, slide 0.98-4.5 N; blocked at the lips). Collar -> holder gap at the closed end: 19 mm (was 49).

## 3. Physics notes

- The leaf is static (adaptation 1). The bolt is a visual part inside the leaf; "extended" is its joint state, which
  the cam ties to the turn's pose (the rubric reads the turn from its pose and checks the logged bolt).
- The chain is 5 rigid capsule links on ball joints (adaptation 2), 25 g [E]; it hangs plumb at rest (drift 0 over
  the 3 s null run) and is the project's rigid-link stand-in for a cord / chain.
  Link (ball-joint) damping 1e-3 since 2026-11-15 (was 2e-4): a scene fix after review. At 2e-4 the free
  chain swung with tau ~3.6 s (a swing rig); 1e-3 gives ~0.8 s, near a real chain's
  ~1 s settle [E]. No rubric item reads the chain's swing; the rest log was re-written (--write-rest --starts).
- The knob is small (13 mm head, 9 mm collar, 6 g): grasping it is a precision pinch (catalog family N). No body has
  tried it yet.
- Contact friction of the track and knob 0.3 [E]; MuJoCo's max rule gives the finger skin's value on finger contacts.

## 4. Items no body has passed yet

All of them: no policy has run this task. The hard steps are expected to be the knob pinch (a 6 g part on a swinging
chain) and the alignment with the window (capture +-4 mm), then the thumb turn pinch-and-turn at 1.05 m.
