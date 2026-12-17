# Feasibility: pack_handbag (ADL-025)

Status: draft (asks for L1). All rigs run in the task scene (body present and idle, the scene's own solver: noslip 10,
dt 2 ms) on MuJoCo 4.0.1 (and pack_lunch_bag's packed rig for the latch tolerance).

## 1. Scene numbers (from the builders)

- Table: drink_water's table, top 0.74 m, y 0-0.8; chair at y -0.32 (seat 0.40 m).
- Handbag (hoigenbench/sim/objects/a33_latch_bag.py, params inner [0.26, 0.10, 0.17], mass 0.40 kg): interior 0.26 x
  0.10 x 0.17 m, walls 8 mm, outer 0.276 x 0.116 x 0.178 m [E: a medium handbag / tote ~25-35 x 10-15 x 18-25 cm,
  0.4-1 kg, listings, U]. At (0, 0.25): outer x -0.138..0.138, y 0.192..0.308, walls to z 0.918. Lid on a passive hinge
  (back top edge), slider on a passive slide along the front top edge (travel 0.22 m, frictionloss 2.0 N [E], tooth
  over the lid's tab at the closed end): the builder's docstring and pack_lunch_bag's feasibility.md section 1. A
  read-only QHook logs extra/bag_lid_q and extra/bag_slider_q.
- Key holder (hoigenbench/sim/objects/a36_keys.py `a36_key_stand`, new, static): base 0.10 x 0.07 x 0.01 m at
  (-0.25, 0.32), board 0.22 m tall at its back, one peg (capsule r 3 mm, 35 mm long toward the person, axis z 0.91) with
  a 6 mm upturned lip at its tip [E: desktop key holders ~15-25 cm tall, listings, U].
- Keys (`a36_key_ring`, new, one free rigid body, 25 g): a split ring r 13 mm (wire 1.2 mm) of 12 capsules, two house
  keys (the catalog house_key's bow + blade, 57 x 23 x 2.2 mm, 6 g each), a fob 30 x 45 x 8 mm, 10 g [E]; hanging on
  the peg by contact, ring centre (-0.25, 0.3255, 0.9015). Simplification: ring, keys and fob are one body (text.md
  adaptation 4).
- Wallet (catalog wallet_bifold) 0.114 x 0.094 x 0.020 m, 80 g at (0.25, 0.14); phone (catalog phone) 0.148 x 0.072 x
  0.0078 m, 171 g at (-0.24, 0.13). Friction 1.0 everywhere (the scene's support rule).
- In the bag: the interior is 10 cm deep (front to back), so the wallet (9.4 cm wide) fits flat with 3 mm to spare or
  standing on an edge; the phone fits flat or standing; the keys fit any way.

## 2. Reach (taskcheck; source/reach.yaml)

First pass (key holder at (-0.26, 0.36)): every required contact A / B, but the fob pinch keys_grasp_L at 19.7 deg
of trunk flexion (the B limit is 20). The holder moved 4 cm nearer and 1 cm right (-0.25, 0.32). Second pass (taskcheck): keys_grasp_L B (11.9 / -4.8 / 0), keys_off_tip_L A, keys_over_bag_L A; the other contacts unchanged:

| contact | hand, kind | class (lean flex / rot / side, deg) |
|---|---|---|
| slider_pinch_closed_R / slider_pinch_open_R | R pinch | A / B (3.8 / 11.9 / -1.8) |
| bag_steady_lid_L | L palm on the lid | B (8.1 / -2.3 / 0) |
| lid_lift_L / lid_close_R | L pinch / R pinch on the open lid's edge | A / B (3.2 / 3.3 / -0.2) |
| keys_grasp_L / keys_off_tip_L / keys_over_bag_L | L pinch on the fob | B (11.9; pass 1 19.7) / A (pass 1 B 8.8) / A |
| wallet_pick_R / wallet_over_bag_R | R pinch from above | A / B (3.6 / -4.2 / -3.2) |
| phone_pick_L / phone_over_bag_L | L pinch from above | A / A |
| alternatives (not required) | slider_pinch_open_L A, slider_pinch_closed_L B, phone_pick_R A; keys_grasp_R D (13 mm short: the right hand does not reach the holder at the back left; the left does) | |

## 3. Mechanism rigs

Test devices (rig only): a PD force on the key ring's centre of mass tracking a target path (xfrc), qpos writes of the
slider, an xfrc push on the lid's front edge.
- rest, 3 s: bag, wallet and phone 0.00 mm; keys 0.03 mm / 0.03 deg, still on the peg; slider 220.0 mm, lid -0.04 deg.
- lift_off: the ring raised 16 mm (14.9 reached), drawn 60 mm toward the person (55.9), lowered 30 mm: off the stand
  from the first segment on (no contact with the holder).
- pull_only: drawn 60 mm toward the person with no lift: the ring rides up the lip (7.0 then 13.5 mm) and is still on
  the stand after 44 mm: the lip keeps it on unless it is lifted (or pulled hard: C6 scores that manner).
- latched: slider closed, the lid's front edge pushed up 0 -> 5 N: the lid peaks at 0.61 deg (locked).
- unlatched: slider open, the same push: the lid opens (131 deg).
- The latch tolerance (15 mm) comes from pack_lunch_bag's packed_rig (the same 25 mm tab and 16 mm tooth): latched at
  15 mm short (0.54 deg under 10 N), free at 25 mm short.

## 4. Physics notes and gaps

- The bag is rigid (the leather's or fabric's give is dropped); the zipper is a straight slide latch (text.md
  adaptations 2-3); the slider's 2 N friction is an estimate.
- The key ring is one rigid body: the keys do not swing on the ring, so the ring cannot be threaded off the peg by
  twisting the keys; it is lifted off by the fob (the expected human way). A 25 g object is near the low end of what the
  grasp harness has measured; the grip band is not applied to it (rubric C4).
- The phone lies flat (7.8 mm thick): picking it up needs the fingertips at its long edges (near-edge
  thin grasps are hard for this body); the rubric allows a small slide first (M5 full credit up to 3 cm).
- Items let go just above the opening fall into the bag; their landing is not scored (people drop keys and wallets into
  open handbags); a let-go farther than 5 cm above the rim, or not over the opening, does not count as putting them in.
- No body has run this task. Items no body has passed yet: all of them after the first reach (the slider pinch and
  slide, the lid lift, the unhook, the phone's edge pickup, the puts, the lid close and the zip).
