# baby_bottle (ADL-027): feasibility

2026-11-14. Scene: tasks/baby_bottle/task.yaml; builder hoigenbench/sim/objects/a3_baby_bottle.py
(`baby_bottle_set`). Rig outputs: rig_thread.json, rig_snap.json (authoring rigs); the failed contact-thread attempt: 2.3.

## 1. Reach (seated; `hgb taskcheck` with source/reach.yaml)

| contact | hand | kind | point (m) | class |
|---|---|---|---|---|
| hold_bottle_L: power grasp round the bottle body, mid-height | L | power | (-0.03, 0.24, 0.81) | B |
| turn_ring_R: fingertips on the ring's rim, palm down | R | pinch | (-0.03, 0.24, 0.895) | A |
| grasp_cap_R: the cap off the table | R | pinch | (0.15, 0.20, 0.775) | A |
| press_cap_R: press the cap down on the bottle | R | press | (-0.03, 0.24, 0.94) | A |

No required contact is class C or D. The left hand's hold is class B (a moderate lean) because the bottle stands just
left of the midline; moving it right would put the left hand's wrap across the body.

## 2. Mechanism rigs (standalone MJCF, the repo's MuJoCo 3.14, body v3's solver: implicitfast, CG 300, elliptic, impratio 10, noslip 10, dt 2 ms)

Loads are applied by xfrc_applied to the ring / cap and the bottle is welded to the world: RIG ONLY (the task scene
has neither).

### 2.1 Thread (object-internal hinge + slide with a helix equality; bottle.py's engaged-thread pattern)

rig_thread.json (360 deg travel, as the task):
- untouched for 1 s at the thread start: the ring stays (360.0 deg); a 0.015 N m clockwise torque (below the 0.02 N m
  running friction) does not turn it;
- 0.04 N m clockwise: seats in 0.79 s; at the seat the ring's frame is 0.002 mm from the rim plane;
- 0.5 N m over-tightening: stays at the seat (-0.014 deg); a 10 N downward push sinks the ring 0.17 mm (the helix's
  compliance; bottle.py's thread <= 0.2 mm per 10 N);
- 0.04 N m counter-clockwise: back to the thread start in 0.79 s; at 0.3 N m past it the ring stops at the start
  (+0.01 deg: the ring cannot come off; adaptation 2).
The running torque (0.02 N m) and the seat as a hard stop are estimates; no baby-bottle collar torque data was found.

### 2.2 Snap fit (contact only: 8 hinged cap fingers with joint springs, beads over the ring's bead)

rig_snap.json, 5 cases (cap set on the nipple 6 mm above its snapped height, then a downward force ramp, a 1 s hold,
release, and an upward ramp):

| case | snap force (N) | snapped height error (mm) | finger preload (deg) | pull-off (N) |
|---|---|---|---|---|
| straight, 10 N/s | 9.2 | 0.04 | 1.5-2.4 | 5.4 |
| yaw 22.5 deg (fingers between beads' segments) | 14.4 | 0.02 | 1.5-2.3 | 7.0 |
| 1 mm off axis | 7.1 | 0.02 | 1.5-2.3 | 5.5 |
| straight, 30 N/s | 9.7 | 0.02 | 1.8-2.0 | 5.8 |
| straight, no levelling torque | 9.2 | 0.02 | 1.5-2.4 | 5.4 |

A 3 N press holds the cap 3.3 mm above the snap (no snap). All runs stayed finite. The first version (1.5 mm ledge)
tunnelled 2.6 mm through the ring's lip on one fast snap; the 3.5 mm ledge fixed it. The snap force is CHOSEN
(no published baby-bottle cap snap force found); 7-14 N is a firm thumb press, well inside people's push strength.

### 2.3 Tried and dropped: a contact-only lug thread

A helical ridge of capsules on the neck and three lugs (spheres, then 36 deg helical arcs) inside a FREE ring, with the
ring's skirt bearing on the thread crests. With a scripted push (2 N) and
torque (0.08 N m) the ring tilted 7-26 deg and jammed 1.5-6 mm above the seat in 3 of 5 start angles even with a stiff
levelling torque standing in for the fingers (2 of 5 seated), and a 0.3 N m torque on a jammed ring made the solver
diverge. So the task uses the joint thread, with the ring started finger-loose (text.md adaptation 2).
The generic thread mechanism (hoigenbench/sim/objects/thread.py; GPI / SPI closure presets) landed while this
task was written: it would let the ring start FREE on the table and be caught on the neck. Proposed as version 2 of
this task (status line); it changes the scene and the rubric's E3 (catch).

## 3. Physics notes

- Everything moves by contact and the objects' own joints: the cap's fingers are passive joint springs (explicit under
  implicitfast; armature 6e-7 kg m^2 keeps omega ~300 rad/s, chosen numerics); the thread is the object's own joint
  pair (audit: equality allowed, exclude allowed, hook allowed: it only logs).
- The ring and cap carry a rotational inertia floor of 2e-5 kg m^2 (~4x real; as bottle.py's cap floor), a numerical
  aid for light parts under stiff contacts.
- Skin on PP: the skin's own friction (contact v3); the objects' own coefficients (PP 0.3, silicone 0.6, thread 0.2)
  apply between objects only.
- The nipple is rigid (adaptation 4); a soft teat would deform under the cap's dome but never touches it here (6.6 mm
  clearance).

## 4. Items no body has passed yet

Every item after E2: no policy has attempted the task. The hard parts are expected to be the repeated fingertip
strokes on a 47 mm ring (drink_water's seated re-screw managed 24-38 deg per stroke on a 30 mm cap: one turn is then
10-15 strokes, within the 60 s episode but over the 30 s full-credit time) and the cap pick-up (a 52 mm, 8 g dome:
the precision family, N2).
