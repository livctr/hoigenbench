# kettle_fill (ADL-053): feasibility (2026-11-15)

## 1. Reach (source/reach.yaml; validation/seated_reach.py through `hgb taskcheck`)

Roles checked: the right hand holds the kettle (its handle faces the right hand), the left works the lid and the lever
(the text allows either assignment).

| contact | hand | world point | class (margin) |
|---|---|---|---|
| kettle handle, power grasp, kettle on its base | R | (0.395, 0.17, 0.825) | **A** (8.7 deg, elbow flexion) |
| kettle handle, kettle held with its opening 6 cm under the outlet | R | (0.045, 0.15, 0.858) | **A** (24.7 deg) |
| lid tab lifted from below by the index (finger pointing away) | L | (-0.094, 0.15, 0.91) | **A** (16.9 deg) |
| faucet lever lifted by its free end from below (power) | L | (-0.13, 0.20, 0.87) | **B** (5.0 deg, wrist deviation) |
| faucet lever pushed down from above (palm) | L | (-0.13, 0.233, 0.885) | **B** (6.0 deg) |
| lid pressed shut (palm) | L | (-0.05, 0.15, 0.92) | **A** (6.0 deg) |
| switch tip pressed down, kettle on its base | R | (0.434, 0.17, 0.779) | **A** (8.6 deg, forearm pronation) |

Layout decisions from the reach runs (the alternatives were run as optional contacts, then dropped):
- faucet mount first at y 0.40 (lever centre 0.273): lever lift class **C** (0.67 m from the left shoulder); moved to
  y 0.36 with the spout reach shortened to 0.16 m (outlet unchanged at (-0.05, 0.15)): lever at its middle **C**, at its
  free end **B** (power from below or from the side); a fingertip lift **C\***; a pinch of the free end **D**.
- the lid tab lifted with the finger pointing sideways (+x) **C\*** (wrist deviation at its margin), pointing away (+y)
  **A**; opening the lid while the kettle is still on its base: left hand **B**, right hand **D**.
- the 0.24 m faucet mount plate stands behind the basin (a backsplash slab of the lever fixture).

## 2. Mechanism rigs

- **Faucet emitter** (an authoring rig): breakaway 0.38 N m; released rate = the
  sourced law within 0.3 / s (8.0 / 35.0 / 79.5 per s at 4.3 / 11.9 / 24.5 deg); held open by friction alone; 0 after
  closing; all released water lands in a vessel under the outlet; a mid-flow snapshot resumes bit for bit; audit OK.
- **Kettle** (an authoring rig; joint torques stand in for hands, one qpos
  placement puts the kettle under the outlet):
  - switch: snaps on at 0.068 N m (2.8 N at the tip), stays on with no torque (19.9 deg), extra kettle_on = 1 on the
    base; pushed back it stays off;
  - lid: lifts at 0.027 N m, stays at 89.5 deg with no torque; closes to -0.03 deg;
  - fill: lid open, lever at full: the MAX-line count (338) reached in 4.7 s; 357 particles released, all 357 in the
    kettle, none in the basin; settled bed surface 65 mm vs the 64 mm MAX line (v_p calibrated in this kettle);
    3.6 ms per physics step while filling.
- v_p: 1.52 / 1.48 / 1.47e-6 m^3 at 250 / 360 / 450 particles in the kettle's 50 mm-radius interior;
  the task uses 1.48e-6 for both the emitter and the count.

## 3. Physics notes

- The water is particles (6 mm, frictionless; drink_water's model at a larger radius). Particles meet only the
  kettle's thin shells, the basin, the spout and the body, never its solid hull. One particle = 1.48 mL.
- The lid is held by hinge friction (no latch); the switch is bistable by its detent law (an internal force of the
  switch joint, fixtures.FixtureHook).
- A solid held within ~13 mm of the bore face can overlap a just-released particle (the emitter checks only earlier
  particles); the kettle's opening 6 cm under the outlet is clear of it.
- Cost: 1.6 ms / step with the faucet off, ~3.6-4.6 ms / step while water flows into a vessel (rigs); a 90 s episode
  ~3-6 min of CPU.

## 4. Items no body has passed yet

Every item after E2. No grasp-library planner targets a kettle's vertical side handle or a lid tab; the lever is a
handle-family object (a grasp-bench test: the faucet lever's planned grip was at the arm's limit in the bench layout, 0 lifted).
Holding a filling kettle with one hand while the other works the lever has not been run.
