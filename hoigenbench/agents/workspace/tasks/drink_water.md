## 5. Objects, contacts and particles (this task)

`scene/constants.json` holds the geometry: e.g. the bottle radius, height, `shoulder_z` (contacts above it are on the
neck or cap), `mouth_z`, `interior_profile` (`[[z, r], ...]`: a point p in the bottle frame is inside iff
z0 ≤ p_z ≤ z1 and √(p_x²+p_y²) ≤ r(p_z), interpolating r linearly); the cup's `rim_z`, `inner_height`,
`interior_profile`, `V_cup`; the particle count `N`, radius, and settled volume per particle `v_p`.

**The thread.** The bottle's screw cap runs on a thread mechanism with real mechanics: while engaged, the cap can only
move along the helix (it rises `pitch` metres per turn). Turning it counter-clockwise seen from above (positive
rotation about the bottle's +z) by `phi_eng` radians (390°, about 1.1 turns) frees it; it then behaves as a loose
body. The thread resists with friction: `breakaway_torque` (0.12 N·m) over the first 20° from the seat, then
`running_torque` (0.06 N·m). To re-screw, bring the free cap back onto the neck (axes within about 10°, centred within
about 2 mm, sitting on the thread start) and turn it clockwise; after about 8° the thread catches and further
clockwise turns drive it down to the seat. `obs["extra"]` gives `cap_thread_engaged` (bool), `cap_thread_angle` (rad
from seated, 0 .. phi_eng) and `cap_thread_h` (m, the cap's offset along the bottle axis) every tick.

**Contacts** are reported per pair of entities in `obs["contacts"]` (above 0.05 N), e.g.
`{"a": "RightHandIndex4", "b": "cap", "force": 2.3, ...}`; the log keeps every pair above 0.001 N. A thread engagement
shows up as a `bottle`–`cap` contact.

**The water** is a set of small frictionless spheres (`obs["particles"]`, entity `water`), starting settled in the
bottle. It pours like a coarse fluid: tilt the bottle so the mouth is below the free surface and particles stream out
of the mouth. Particles that land outside the cup stay where they fall.

