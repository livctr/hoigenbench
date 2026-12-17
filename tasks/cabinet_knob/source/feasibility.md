# cabinet_knob (ADL-084): feasibility (2026-11-15)

## 1. Reach (source/reach.yaml; validation/seated_reach.py through `hgb taskcheck`)

| contact | hand | class |
|---|---|---|
| the closed drawer's bar (overhand hook) | R | **A** |
| the screwdriver's handle pinched from above, drawer out 0.25 m | R | **A** |
| (not required) a power grasp from above on the lying handle | R | D |
| the closed door's knob from the front | L | **A** |
| holding the knob, door open 90 deg | L | **A** |
| the screwdriver's handle at the screw, door open 90 deg (axis along +x) | R | **A** |
| (not required) the same with the door at 60 deg (the tool points back at the body) | R | C |
| (not required) the knob at 60 deg | L | A |
| palm on the outer face near the free edge, door at 60 deg (pushing it shut) | L | **A** |
| (not required) palm on the open drawer's front | R | A |

All required contacts class A on MuJoCo 4.0.1 (`hgb taskcheck`). Plan the
reading: drive the screw with the door at ~90 deg, swing the door back to ~60 deg by the knob, push it shut.

## 2. Knob rig
Validation only: the door opened 90 deg by the builder; a rig-only mocap pinch (two pads, contact friction) holds the
knob; a PD wrench on the screwdriver places it coaxial with the screw (once), presses 4 N along the axis and turns it
clockwise by angle tracking (torque <= 1.2 N m).

| variant | phi start -> end | peak torque | blade on screw | wobble under 1 N (before -> after) |
|---|---|---|---|---|
| knob held | 540 -> 26.8 deg (stalls) | 0.25 N m | 99 % | 3.07 -> 0.04 deg |
| knob held, blade 20 deg off the slot at the start | 540 -> 63 deg in 6 s (the blade finds the slot after ~1 s of slipping) | 0.17 N m | 99 % | 3.07 -> 0.11 deg |
| knob held, tip 1 mm off the axis at the start | 540 -> 25.7 deg (stalls) | 0.29 N m | 99 % | 3.07 -> 0.11 deg |
| knob NOT held | 540 -> 540 deg (the blade slips out within 0.15 s; the knob rocks 4.5 deg) | 0.04 N m | 5 % | 3.62 -> 1.60 deg |

Why it stalls at the clamp (~27 deg) and not at the thread's seat (0 deg): with rigid parts, once the knob meets the
door the helix turns all further torque into axial load (torque x 2 pi / pitch; the thread friction is thread.py's separate
hinge friction), which loads the screw head and the knob's rose onto the door, and their contact friction locks the
screw. So "tight" is read at the clamp (TIGHT_DEG 35 = clamp 30 + 5 for the log), and the torque to get there is
~0.25-0.3 N m (a hand screwdriver gives several N m: comfortably feasible). A knob that is not held does not tighten.

## 3. Physics notes
- Thread: thread.py with the M4 preset unchanged; LooseThreadHook only changes the reset angle (the
  screw starts 1.5 turns out: an initial condition). The screw declares inertia 1e-5 kg m^2 (floor_part_inertia,
  thread.py's requirement).
- The knob is a free body captive on the screw: the screw shank passes a 5 mm hole in the door (0.5 mm radial play),
  the head on the inside, the knob's rose on the outside; at the start it droops ~0.8 deg and rests (rest check).
- Audit OK after reset (2 equalities allowed: the thread's weld named under the knob and its helix; 3 hooks from
  hoigenbench.sim.objects: the thread, the door logger, the drawer's FixtureHook).

## 4. Items no body has passed yet
All of them. Hardest: putting the 1.0 mm blade into the 1.6 mm slot of a screw head on the inside of an open door
while the other hand holds the knob, and turning the screwdriver 540 deg in strokes (regrips) with the blade kept in.
