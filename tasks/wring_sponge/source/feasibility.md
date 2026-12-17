# Feasibility: wring_sponge (ADL-064)

2026-11-14. MuJoCo 3.14, body v3, seated at the kit's roll-under sink (counter 0.74 m, basin 0.12 m deep).

## 1. Reach (source/reach.yaml through taskcheck / validation/seated_reach.py)

| contact | hand, kind | point (world) | class |
|---|---|---|---|
| pinch_sponge_on_floor | R pinch from above | (0.06, 0.15, 0.632) | A |
| squeeze_over_basin | R power | (0.0, 0.25, 0.82) | B |
| place_upright_in_caddy | R pinch | (0.19, 0.33, 0.73) | B |

The first placement (sponge at y 0.21) was class D for the pickup. A sweep (basin depth
0.12 / 0.08, y 0.21 / 0.15 / 0.12, power from above / pinch from above / tilted pinch): a palm-down power grasp on the
basin floor is class D everywhere; a pinch from above is A at y 0.15, B at y 0.21 (depth 0.12), D at y 0.12 (the
front wall). So the sponge starts at y 0.15 and the text asks for a pickup from above with the thumb and fingers on
its long edges, then a squeeze in the fist in the air (class B).

**v2 (2026-11-24): the sponge starts at y 0.21.** The y 0.15 class A above was a point reach check,
not a hand-shape check. With the sponge's near edge 24 mm from the inner front wall (y 0.09) the pinch's wrist sits on
the front rim: plan IK with the table keep-out 21.5 mm off, without it the thumb base 14 mm inside the wall; thumb-far
pinch 193 mm off (wrist flexion end 74 deg); a nudge needs 22 mm of fingers in the 24 mm gap (probe re-run
on the old layout). The reach row for the pickup is re-measured by taskcheck at (0.06, 0.21, 0.632).

## 2. The sponge

A 3D flex (hoigenbench/sim/objects/a4_sponge.py): 7 x 5 x 3 vertices interpolated from 8 corner nodes (dof
trilinear), shape kept by a strain equality whose solref time constant is the stiffness (continuum elasticity is
rejected under the body's implicitfast solver, on 3.14 and 4.0.1). Load rig (plate on the sponge, body solver, dt 2 ms):

| strain_tc | 10 N | 30 N | 60 N | 100 N |
|---|---|---|---|---|
| 0.004 | 1.9 % | 3.8 % | 7.8 % | |
| 0.010 | 7.8 % | 23 % | 45.5 % | |
| 0.0105 (used) | 8.7 % | 25.6 % | 50.0 % | 77.5 % |
| 0.020 | 30 % | 82 % | 95 % | |

The target (60 N at 50 %) is an estimate (wet cellulose sponge, Rey & Vandamme 2013 model; the middle of a 20-100 N
range). Volume follows strain (no lateral bulge: a foam's Poisson ratio ~0). Limits: it does not densify (stiffen)
beyond ~70 %, and the trilinear field cannot dent under a fingertip. Cost 0.9-1.9 ms/step standalone; the scene builds,
the sponge rests on the basin floor (taskcheck "objects rest").

## 3. Physics notes

- Water is not modelled (no absorption): the 60 g soggy mass is carried throughout; "wrung out" is the squeeze proxy
  (text.md adaptation 2, rubric CHOICE 1).
- Flex contacts map to the entity `sponge` (contacts.py, 2026-11-14); the rest log shows the
  sponge-sink contact at 0.59 N (its weight).
- **Audit: failed until the interpolated-flex patch to skills/audit.py (since applied).** skills/audit.py read a flex's bodies from
  flex_vertbodyid, which is -1 for an interpolated (trilinear) flex, so its strain equality and the flex are flagged
  "couples ['?']". With the patch both are "object-internal mechanism of sponge" and drink_water / tv_remote verdicts
  are unchanged. This was the only red line in taskcheck.
- The caddy is static (a4_static), contact 1 / 1 like furniture.

## 4. Items no body has passed yet

All items from E2 on. Specific doubts: whether the v3 hand's fist (grip channels) compresses the sponge to 35-50 %
(about 40-60 N summed); whether a light flex released in the caddy stays still (E5 needs 0.5 s of stillness); the
upright placement in a 95 mm wide basket.
