# pet_water_bowl (ADL-090): feasibility (2026-11-15)

## 1. Reach (source/reach.yaml; validation/seated_reach.py through `hgb taskcheck`)

Roles checked: the right hand holds the bowl (it stands on the right of the basin), the left works the lever (the text
allows either assignment, or both hands on the bowl). The faucet and the sink are kettle_fill's, unchanged (lever lift by
its free end B, push down B there).

| contact | hand | world point | class |
|---|---|---|---|
| bowl rim, thumb inside / fingers outside, bowl on the mat | R | (0.369, 0.141, 0.785) | **A** |
| bowl rim, bowl over the basin's centre before tipping | R | (0.049, 0.20, 0.85) | **A** |
| bowl rim, bowl's rim 6 cm under the outlet | R | (-0.001, 0.101, 0.903) | **B** |
| faucet lever lifted by its free end (power, from below) | L | (-0.13, 0.20, 0.87) | **B** |
| faucet lever pushed down (palm) | L | (-0.13, 0.233, 0.885) | **B** |
| bowl rim, setting the full bowl down on the mat | R | (0.369, 0.141, 0.80) | **A** |

All required contacts A / B on MuJoCo 4.0.1 (hgb taskcheck). Filling with the
bowl standing in the basin under the spout needs no held-bowl reach at all.

## 2. Mechanism rig

A PD wrench on the bowl and a PD torque on the lever stand in for the hands (validation only; the task's objects move by
contact and gravity alone).
- **Dump**: the bowl carried from the mat to 10 cm over the basin and tipped 110 deg in 1.5 s: 28 / 28 old-water particles
  in the basin, none elsewhere.
- **Fill**: the bowl held with its rim 6 cm under the outlet, the lever at full: the 'full' count (245 = 0.75 V_brim /
  v_p) reached in 3.05 s; 253 released, 253 in the bowl, 0 in the basin; the lever closed to -0.02 deg.
- **Carry**: the full bowl (253 particles) carried back to the mat on a minimum-jerk path in 2.0 s and in 1.2 s
  (6 cm arc) and set down: 0 particles spilled either way, tilt 0.01 deg at rest.
- **v_p**: 1.25 / 1.37 / 1.46e-6 m^3 at 160 / 225 / 280 particles
  (bed surface 22 / 31 / 39 mm of the 42 mm depth); 1.37e-6 used (the target fill).
- **Scene at rest** (probe, 2 s null run): bowl, mat, faucet drift 0.0 mm; audit OK; the old water rests on
  the bowl's floor.

## 3. Physics notes

- The faucet emitter is called unchanged (the plumbing mechanism); the old water is 28 extra particles of the
  same model in the same entity, outside the emitter hook's list (a15_pet.py), so the hook never touches them.
- Particles are frictionless (particles.py's water model): spilled water slides off the counter onto the floor; the
  spill item counts anything outside the bowl and the basin.
- The bowl's rim lip is not modelled; a rim grip pinches the 3 mm wall. Holding a full bowl (~0.48 kg) by one side
  needs a cantilever grip (C2's band, AUTHORING 7.4); a two-handed carry is allowed and common.

## 4. Items no body has passed yet

All of them: no policy has attempted the task. Hardest: the one-handed rim grip of a full bowl and the level carry back.
