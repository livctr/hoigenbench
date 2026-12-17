# Feasibility: cereal_milk (ADL-033), pending_physics

2026-11-14. MuJoCo 3.14, body v3, seated at drink_water's table (support friction on).

## 1. Built on 3.14 vs planned

| part | 3.14 | numbers |
|---|---|---|
| bowl | built | catalog bowl (YCB enamel bowl, 159 mm, 55 mm deep; interior ~595 mL from its profile, derived) |
| cereal box | built: an open-top paperboard shell (5 panels) + one hinged top flap | YCB cereal box 195 x 80 x 295 mm (catalog cereal_box); 0.05 kg empty (estimate); flap crease 0.002 N m friction (estimate) |
| milk jug | built rigid, cap fused | catalog milk_jug_halfgal (1.99 kg full) |
| **inner bag** | **planned** | a4_bag open_box liner 0.18 x 0.07 x 0.36 m, 6 g (HDPE-based liner film 1.5 mil, Packaging Strategies 2011, V); MuJoCo 4.0.1 edge-equality film: no bending / crease memory, so a rolled top does not stay rolled by itself |
| **cereal** | **planned** | frictional granular particles; corn flakes 28 g / cup (USDA, V) -> bulk ~0.12 g/mL (derived); flakes (~15-30 mm, estimate) as 12 mm spheres of 1.5 mL bulk each; 300 in the bag (~450 mL, a partly used box) |
| **milk** | **planned** | water particles, drink_water's calibration (~3.6 / mL, estimate); ~140 mL in the jug, ~120 mL poured (1/2 cup convention, estimate) |
| **jug cap thread** | **planned** | drink_water's bottle thread at the jug's 38 mm neck (catalog neck r 0.019) |

taskcheck: the 3.14 scene builds, the audit is OK and the three objects rest.

## 2. Reach (source/reach.yaml)

flap_lift (L pinch at the 1.035 m box top) B, box_hold (R power) B, box_pour_over_bowl A, jug_handle (L power) B,
cap_turn (R pinch) B, jug_pour_over_bowl A.

## 3. Physics notes and cost

- Frictional granular particles cost ~16x a frictionless one per step (particles.py); 300 cereal + ~500 milk
  particles next to a 117-vertex film: affordable but slow; the liner's 4.0.1 cost was ~3 ms/step standalone for
  ~200 vertices (a flex rig).
- The liner's film cannot hold a roll: "closed" is read as gathered or folded below the rim (text.md reading 2).

## 4. Items no body can pass yet

All (pending_physics); E3-E8 also need the planned liner, particles and thread.

## Particle, thread and lid rig (2026-11-21)

2026-11-21, MuJoCo 4.0.1, body v3 (passive at its start pose). Builders: hoigenbench/sim/objects/e6_cereal.py
(`e6_cereal_box` = a4_hinged called unchanged + particle-meeting bits + the bag top `liner` + 360 cereal pieces;
`e6_milk_jug` = drink_water's threaded_bottle neck v3 called unchanged at jug size + a handle + 650 milk particles;
`e6_bowl` = the catalog bowl with particle-meeting bits). Scene: task.yaml (v2).
Rig: cm_rig.py -> cm_rig.json (final; args out_stop=200 lip_x=0.06 lip_z=0.865 back=100
fb=1); history cm_rig_r1.json (condim 3 cereal), cm_rig_c2 / c3 / c4.json. Rig-only hands, no glue: hinge torques
capped 0.05 N m (flap, bag top), capped PD wrenches on the box / jug (F <= 30 N, T <= 1.5 N m) and the free cap (3 N,
0.3 N m), a capped cap twist (0.25 N m); the thread and the particles move only by contact. Counts use rubric.py's
in-bowl test (frustum + 3 cm heap, sources excluded) and its volumes (cereal 1.51 mL bulk, milk 0.28 mL).

| interaction (gating) | result |
|---|---|
| flap (E2 / X4) | (v6: the hinge now stops at 125 deg; this rig ran with the old 200 deg stop) **by contact (cm_lid_rig.json)**: a skin pad under the 20 mm tuck edge lifts it over to 200.2 deg (its limit; pad-flap force <= 0.23 N), later from below behind the box and over the top shuts it to -0.23 deg (<= 0.25 N); the box stands free on the table: 0.0 mm moved. (the earlier hinge-torque run, 189.5 / -0.3 deg, superseded) |
| bag top (E3 / X4) | **by contact**: the pad hooks under the lip from the front and lifts it to 120.9 deg (<= 0.16 N), stays there through the pour (120.8-121.2 deg); from behind on its outer face, over the top, shut to -0.25 deg (<= 0.22 N), box 0.01 mm. Closed (bag top + flap shut) it holds the cereal: box tipped 120 deg for 1.5 s, 149 of 149 pieces stay in (bag top +0.7 deg under the load); none leaves at rest. (the earlier hinge-torque run, 170.9 / 0.3 deg, superseded) |
| cereal pour (E4 / X3) | flow starts at 114 deg box tilt (the bed is ~4 cm on the box floor); a watched pour (tilt on while < 40 pieces/s, ease back > 100/s, max 117.7 deg) stopped at 200 pieces out: **218 in the bowl = 55 % fill** (band 40-60), 0 on the table |
| cereal pour, grippable-edge geometry (E4 / X3) | re-run in the lid rig (standalone: box + bowl + 360 cereal, no body) after the contact opening, the same watched pour (cm_rig.py's feedback, out_stop 200, lip 0.06 / 0.865): flow from 118 deg, max 118.7 deg, **211 in the bowl = 53.5 % fill** (rubric volume 595 mL), 0 on the table; the opened lids do not move during the pour |
| cap off (E6) | **1.08 turns (390 deg) to release** (threaded_bottle phi_eng), 1.3 s at a capped 0.25 N m (peak spin 10.5 rad/s: the 3 rad/s cap is checked every 10 ms and the 3 g cap spins up between checks); set on the table 31 cm from its seat |
| milk pour (E7 / X5) | flow starts at 102 deg jug tilt (182 mL in a 0.94 L jug); stopped at 380 in the bowl (143 deg): **476 in the bowl = 133 mL** (band 80-250), 8 on the table |
| recap (E8 / X6) | caught on the thread after 0.02 s of twist with a 1 N push, seated in 1.9 s: angle -0.01 deg, **seat offset 0.0 mm** (band 5 mm), released |
| spill (X7) | 8 of 702 poured particles on the table = **1.1 %** (full credit <= 5 %) |

- Cost: 20 ms/step at rest, 27-30 ms/step while pouring (body + 1010 particles; the condim-6 cereal is ~1.4x condim 3:
  14-18 ms/step in r1). A 90 s episode is ~45 k steps (~15-20 min single-threaded).
- Rolling friction (honest failure on the way): with condim-3 spheres (r1) the cereal rolled like marbles: once the box
  passed ~97 deg the whole bed rolled out (stop at 188 in the bowl -> 290 = 73 % fill, 50 on the table = 15 %). Flakes
  do not roll: condim 6 with rolling friction 0.003 m (> r sin 30 deg) makes the pieces slide at their friction angle;
  even so a fixed-rate tilt (12 deg/s, c3) emptied the box (360 out, stop at 200 out) because the bed slides as a slab
  past ~121 deg: the pour must be watched (tilt on while the stream is thin, hold / ease back when it surges), as a
  person does. A policy needs that feedback (obs particles) to hit the 40-60 % band.
- Not shown here: a body doing any of it (L3); the hand-particle contacts (a hand reaching for the bag top touches
  pieces: the rubric allows it); the jug's 28 mm neck stands in for a 38 mm jug neck (text.md adaptation 1).
- Reach (source/reach.yaml updated to the built geometry): flap_lift B, bag_top_lift (new: R pinch at the bag top's free
  edge, y 0.333, z 1.038, palm down, fingers away) B, box_hold B, box_pour_over_bowl A, jug_handle (grip x -0.322) B,
  cap_turn (cap top 0.962) B, jug_pour_over_bowl A (taskcheck).

### Grippable edges + contact-only lid rig (2026-11-21)

2026-11-21, MuJoCo 4.0.1, body v4 default. The first rig opened the flap and the bag top by
hinge torques, and the bag top's free edge (2.8 mm from the back wall, 1.4 mm above the rim, 1 mm side gaps) could not
be gripped. Geometry change (e6_cereal.py BOX_DEFAULTS["liner"], task.yaml box part; text.md adaptation 1 updated):
- bag top `liner`: fold line 3 mm in front of the back wall's inner face (y +0.035, axis -x, + = open backward; 3 mm
  keeps its fold clear of the flap's crease when both are open: with the fold at +0.0378 the open bag top jammed on the
  opened flap and the push tipped the box, probe p2), plate 85 mm long so its free end is 10 mm proud of the front
  wall's outer face, an 8 mm down-turned lip there [E: a liner's rolled / folded top is a ~1-3 cm roll, estimate]: an
  8.5 mm slot between the wall and the lip, the lip's lower edge free (world y 0.249-0.250, z 1.0285-1.038). Range
  0-125 deg [C: an unrolled liner top stands up and leans back rather than lying flat, film stiffness, estimate; it
  never lies under the opened flap, so its outer face stays reachable to fold it shut]. Mass 3 g, crease 0.002 N m as
  before. Gaps that pass no 12 mm piece: 1 mm sides, 3 mm at the back.
- flap: the tuck edge runs 20 mm past the front wall's outer face (size y 0.050 at y -0.050; [E] a cereal box's tuck
  flap is ~20-25 mm, estimate), 5 g pro rata; 10 mm beyond the bag top's lip, so a fingertip lifts it from below
  without catching the lip. The cereal settle is unchanged (its cache key does not involve the lids).
Rig: cm_lid_rig.py -> cm_lid_rig.json (final; probes lid/p1-p4). The task's own
builders and params (box + bowl), the task's physics; one skin capsule pad (r 8 mm, 24 mm long) on a weightless x/y/z
carrier with force-capped position servos (5 N per axis, kp 1500; a damping feed-forward in the target), the path
planned in the lid's hinge frame from the box's pose at each move's start (never from the lid's angle); no qfrc / xfrc
on the flap or the bag top (checked every step: lid_force_max 0.0). The box stands free on the table during the lid
phases; a capped PD wrench (cm_rig.py's box hand) holds it only for the pour and the tip test. Order: flap open, bag
top open, pour, bag top shut (it stands above the opened flap), flap shut, release, tip test. Results in the table rows
above (flap, bag top, cereal pour with this geometry). Pad: actuator force <= 3.3 N (free motion), pad-lid contact <= 0.25 N.
Reach (reach.yaml): flap_lift and bag_top_lift moved to the new edges, bag_top_close (the free end at 120 deg) and
flap_close (the hanging flap near its crease) added; classes from taskcheck. The jug (cap thread, milk pour,
recap) is unchanged: cm_rig.json stays its evidence (cm_rig.py's lid torques are superseded for L1).
