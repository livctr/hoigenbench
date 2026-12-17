# Feasibility: pack_lunch_bag (ADL-093)

Status: draft (asks for L1). All rigs run in the task scene (body present and idle, the scene's own solver: noslip 10,
dt 2 ms) on MuJoCo 4.0.1. Rig scripts and outputs (not released): the bag alone and the packed bag in the task
scene.

## 1. Scene numbers (from the builders)

- Table: drink_water's table, top 0.74 m, y 0-0.8; chair at y -0.32 (seat 0.40 m).
- Bag (hoigenbench/sim/objects/a33_latch_bag.py): a free rigid box, interior 0.22 x 0.15 x 0.17 m, walls 8 mm, outer
  0.236 x 0.166 x 0.178 m, 0.30 kg [E: insulated lunch bags 23-25 x 15-18 x 20-23 cm, 0.2-0.4 kg, listings, U].
  At (0, 0.28): outer x -0.118..0.118, y 0.197..0.363, walls to z 0.918. Lid 8 mm, 0.05 kg, on a passive hinge along the
  back top edge (range 0-120 deg, damping 0.01 N m s/rad, frictionloss 0.01 N m [E: a fabric fold]); a 12 x 25 mm tab
  on its front edge near +x. Slider 8 g on a passive slide along the front top edge (travel 0.18 m; frictionloss 2.0 N
  [E: a #5 coil zipper slider runs at ~1-3 N by hand; no published standard found], damping 0.5 N s/m); its pull tab
  hangs on the front face (centre 30 mm under the top edge), its 16 mm tooth reaches over the lid's tab at the closed
  end (overlap 8 mm [C]). No equality, no acting hook; a read-only QHook logs extra/bag_lid_q (rad) and
  extra/bag_slider_q (m) (a9_toilet's pattern).
- Items (hoigenbench/grasp/catalog.yaml): food_container_snaplid 0.17 x 0.12 x 0.06 m, 0.25 kg [E] at (0.25, 0.17);
  juice_box_200ml 0.064 x 0.04 x 0.103 m, 0.21 kg [derived] at (-0.21, 0.15); apple r 38 mm, 0.182 kg [USDA FDC] at
  (-0.24, 0.25). Friction 1.0 everywhere (the scene's support rule).
- Packed: the container flat on the floor leaves gaps of 25 mm at each end (x) and 15 mm at the front and back (y); its
  top is at z 0.808; a standing juice box on it reaches z 0.911 (7 mm under the lid's underside at 0.918); the apple on
  it reaches 0.884.

**v4 (2026-11-24; source/rubric.md s.9):** the container is 0.17 x 0.09 x 0.06 m and the bag's
interior 0.22 x 0.164 x 0.17 m (outer 0.236 x 0.180 x 0.178 m) at (0, 0.287): outer y 0.197..0.377, front face unmoved.
Packed gaps: 25 mm at each end (x), 37 mm at the front and back (y). The numbers above and the rigs in section 3 are
the v1-v3 scene's; section 3's packed-bag rig was not re-run. Plan-time grasp check of the v4 scene
(the hand's opposed span 113 mm; hand + forearm clear of the bag by >= 3.2 mm
at a release 20-28 mm over the floor).

## 2. Reach (source/reach.yaml)

The first pass had 4 class-D contacts: its keep-out box `bag` was one SOLID box (z 0.74-0.926), so every contact
inside the bag was blocked, and the container pick used a power grasp r 0.03 from above on a 0.12 m wide box. The second pass split
the bag into its floor, four walls and the open lid (in-bag contacts `touch: [bag]`: only the forearm and upper arm are
kept out of the walls), carried the container and the juice box in a pinch from above (thumb on the near face, fingers
on the far face), put the steadying palm on the lid's top, and moved the bag 5 cm nearer (y 0.33 -> 0.28) and the apple
from (-0.25, 0.28) to (-0.24, 0.25). Second pass (2026-11-15, 194 s):

| contact | hand, kind | class (lean flex / rot / side, deg) |
|---|---|---|
| slider_pinch_closed_R | R pinch | A |
| slider_pinch_open_R | R pinch | B (4.0 / 10.8 / -1.2) |
| bag_steady_lid_L | L palm on the lid | B (12.9 / -3.2 / 0) |
| lid_lift_L | L pinch at the front edge | A |
| lid_close_R | R pinch on the open lid's top edge (~100 deg) | B (13.4 / 3.8 / -0.3) |
| container_pick_R | R pinch from above | A |
| container_place_R | R pinch, container on the floor | B (2.9 / 1.6 / -0.6) |
| juice_pick_L / juice_place_L | L power / L pinch from above | A / A |
| apple_pick_L / apple_place_L | L power from above | B (11.1) / B (13.2) |
| alternatives (not required) | slider_pinch_open_L A, slider_pinch_closed_L B, bag_steady_lid_R B, lid_lift_R A, lid_close_L B, container_place_L B, juice_place_R A | |
| apple_place_R (not required) | R power from above across the midline | C* (the left hand places it, B) |

Every required contact is class A or B; no decision is needed.

## 3. Mechanism rigs

**The latch alone** (bag on a floor, xfrc test pushes):
- slider closed, the lid's front edge pushed up 0 -> 30 N: the lid stays <= 1.1 deg (locked);
- slider open: the lid lifts 10 deg at 0.52 N;
- the slider starts at 2.11 N both ways (frictionloss 2.0 N);
- closing, the tooth passes over the tab (the lid stays at 0.15 deg); at a constant push the slider rebounds 7-10 mm
  off its end stop (q_end 173.4 of 180 mm).

**The packed bag in the task scene** (test devices: qpos
writes of the items, the lid and the slider, and an xfrc push on the lid's front edge; never in a task):
- packed (container flat on the floor, juice box standing on it, apple on it, lid shut, slider closed), 2 s: drift
  <= 1.2 mm, lid -0.05 deg, slider 180.0 mm: the packed bag rests and stays shut;
- lid released at 30 deg over the packed items: shuts to -0.08 deg (the standing juice box clears the lid);
- slider 15 mm short of its closed end, the lid's front edge pushed up 0 -> 10 N: the lid peaks at 0.54 deg (the 10 N
  lifted the whole packed bag, ~9.7 N, by its lid; the latch held): CLOSED_TOL_M = 15 mm keeps the bag latched;
- slider 25 mm short (the tooth off the tab: overlap ends at (25 + 16) / 2 = 20.5 mm): the lid opens (peak 154 deg);
- the container released flat 20 mm over the floor inside the bag: lands flat (tilt 0.01 deg, base on the floor);
  released 20 mm up and tilted 15 deg: lands flat (0.01 deg).

## 4. Physics notes and gaps

- The bag is rigid: the fabric's give is dropped, so the container (17 x 12 cm) goes into a 22 x 15 cm opening with
  15 mm gaps at the front and back; the fingertips of a pinch from above fit in them, a whole hand does not. People
  also let a container drop the last 1-2 cm; the rubric allows a release up to 3 cm above where the item comes to rest.
- The zipper is a straight slide latch on the front edge (text.md adaptations 2-3): the 2 N slider friction is an
  estimate.
- The lid stays open where it is left only between ~76 and ~104 deg (gravity torque 0.041 N m x cos(angle) against
  the 0.01 N m frictionloss); below 76 deg it falls shut, above ~104 deg it falls back to its 120 deg stop. A lid
  opened to 60 deg and let go falls shut again; E2 counts the opening, the later container event needs the lid out of
  the way in practice.
- The apple is a sphere with condim 3 (no rolling resistance): on the flat container top it can roll to a wall; on the
  container's edge against the wall it sits 2.3 mm under the top (the ON_TOP_TOL of 5 mm covers it).
  v5 (2026-11-25; source/rubric.md s.9): the apple (an oblate ellipsoid since v2) has condim 6
  with rolling 0.0003 m, because at condim 4 it rocked without decay after any let-go (body runs, a body-free rig); with
  it a 5-9 deg rock dies in 0.4-1.1 s (rig). No body run with the v5 apple yet.
- No body has run this task. Items no body has passed yet: all of them after the first reach (the slider pinch and
  slide, the lid lift, the in-bag placements with 15-25 mm clearances, the lid close and the zip).
