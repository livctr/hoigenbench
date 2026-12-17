# peel_banana: feasibility (2026-11-14)

## 1. Reach (source/reach.yaml; checked by hgb taskcheck)

| contact | side | kind | class | note |
|---|---|---|---|---|
| take_banana | L | power | B |  |
| hold_upright | L | power | A |  |
| pinch_stem | R | pinch | B |  |
| pinch_tab | R | pinch | B |  |
| flesh_on_plate | R | pinch | B |  |
| peel_beside | L | power | B |  |

All required contacts are class A or B (hgb taskcheck 23:57). The tab pinch is declared on the held banana's right
side (the person turns the banana so the next strip faces the peeling hand); on its far-left side it was class C.

## 2. Mechanism rigs

The rig uses the shared law and its law rig with the real builder.

| law | design onset (N m) | rig peak (N m) | error | steady design / rig (N m) | closing torque |
|---|---|---|---|---|---|
| aL (stem strip, lower hinge) | 0.798 | 0.806 | +1.0 % | 0.0476 / 0.0476 | 0 (irreversible, swings back free) |
| aU (stem strip, upper hinge) | 0.444 | 0.449 | +1.0 % | 0.0476 / 0.0476 | 0 |
| bL (b / c strips) | 0.143 | 0.144 | +1.1 % | 0.0476 / 0.0476 | 0 |

**Through contact** (the cup fixed, the flesh removed, gravity off; a probe on a slide pushes radially outward, ramp
1 cm/s):
- on the stem (flap a): peak 5.58 N against the 5.0 N design (+11 %: the probe meets the capsule off its middle, so the
  lever is shorter); the strip then opens at a steady ~0.31 N;
- on flap b's tab: peak 0.98 N against 0.96 N design (+2.4 %); steady ~0.20 N.

Both open past 0.2 rad within ~3 s of ramp and stay open (irreversible). A person's pinch easily gives 5 N (tip pinch
strength of adults is ~50-70 N; Mathiowetz et al. 1985 norms, V-cit), so the snap is within the body's capability.

## 3. Sources of the forces (the search, recorded)

- Searched (2026-11-14, web): "banana peel peeling force measurement N strip pulp adhesion". Found no strip-peel or
  stem-snap force. Nearest data: peel PUNCTURE hardness 20-80 N and pulp hardness 15-30 N (CIRAD protocol, Fruits,
  revues.cirad.fr article 35991, U) and Nipah banana penetration 6.4-8.3 N (UPM eprints 69701, U). These bound the
  peel's strength, not its adhesion.
- Therefore estimates: the steady peel P = 25 N/m (about 1 N to pull a 38 mm strip down; a person peels a ripe banana
  with a light pinch), the stem snap 5 N at the stem's middle. Onset of the b / c strips = 3 x steady (chosen): the
  flesh's weight on a closed strip held sideways loads its lower hinge with ~0.063 N m (derived: 1.16 N x 63 mm x
  cos 30 deg), so 0.143 N m keeps it shut with margin 2.3; the steady law alone (0.048 N m) would not.
- Flesh 118 g and peel 66 g: USDA FDC SR Legacy 09040 (1 medium banana = 118 g edible; refuse 36 % skin; U).

## 4. Light-part check

The lightest loaded parts are the strips (~9 g each) on joints with armature to the 10 g cup, and the 118 g flesh; the
stem (part of flap a's upper strip, ~10 g with it) carries the 5 N snap: r = F (1 - d) / d x tc^2 / m = 5 x 0.001 /
0.999 x 0.004^2 / 0.01 = 0.008 mm at d 0.999 (budget 0.3 mm). No sub-gram free part: OK.

## 5. Physics notes

- Rest: the banana and the flesh drift < 1 mm over 2 s on a plane (standalone check; taskcheck's null run below).
- Object-internal excludes: the six strips of different flaps, and the cup with the upper strips (siblings overlap
  at the ridges; parent-child pairs are filtered by MuJoCo).
- The flesh's capsule rests on the bottom face (1 mm clearance to the other faces) when lying, on the cup's floor when
  upright.

## 6. Items nobody has passed yet

All: no policy exists. Hardest for the current grasp library: the upright hold of a 39 mm, 184 g banana while the
other hand pulls (power family W2: cylinders 17-20 of 20 on the bench), the pinch on a 3 mm strip end (C1), and
lifting the flesh out (a tip pinch on a 31 mm capsule).

## v2 (2026-11-26)
Episode 60 -> 90 s (task constant; M3 unchanged). Reach row pinch_stem is class C on the present body at its declared point (table above is stale: B at authoring); decided in reach.yaml: the stem pinch + snap runs in sim at the hold point (0.02, 0.18, 0.93) (measured in a run).
