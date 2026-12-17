# replace_tp_roll feasibility (2026-11-15; MuJoCo 4.0.1)

## Reach (seated; source/reach.yaml through hoigenbench/taskkit/reach.py)

Seated SMPL-X neutral, body v3, drink_water's chair; the holder's arms and the wall as keep-outs.

| contact | class | note |
|---|---|---|
| core_grasp_R (overhand round the core at the holder) | A | required |
| core_grasp_R_wall (palm toward the wall) | C | not required (the overhand grasp is the natural one here) |
| roll_on_holder_R (the new roll on its spindle at the holder, overhand) | A | required (re-insertion) |
| roll_on_holder_R_wall | C | not required |
| core_grasp_L (across the body) | B | not required |
| roll_table_R / roll_table_L (wide grasp round the standing roll) | A / B | R required |

## Mechanism rig

| test | result |
|---|---|
| idle 3 s (probe / taskcheck) | spindle, core and roll still (drift 0.0 mm) |
| removal by a virtual hand (a stiff PD wrench on the spindle every 2 ms, the body frozen): slide 6.5 mm toward the plunger socket, swing the free end 12 deg out, pull 20 mm + 30 mm out | peak hand force 4.6 N (slide) / 4.7 N (swing, pull); the fixed tip leaves its socket at 0.73 s, the plunger tip at 2.53 s; tracking error <= 1.6 mm; both out at the end |
| snap in with the new roll on: plunger compressed in its socket (q -12 mm), fixed tip 2 mm short of its socket, let go | both tips seated within one control tick; after 3 s still seated, plunger at -0.3 mm, roll drift 0.84 mm, roll axis on over-the-front (dot 1.00) |

A bare force (xfrc) on the 33 g spindle could not do the removal: once the free tip clears its socket the 5 N spring and
the force fling it (rig v1, runaway). A hand holds the spindle; the virtual-hand rig stands in for that.

## Physics notes

- The plunger spring is the slide joint's own MJCF spring (300 N/m, 3 N installed, 7.2 N fully compressed) inside the
  spindle: ordinary passive joint physics. No hook applies a force (QHook only reports the plunger q).
- The spindle's parts use solref 0.01 (PROP_CONTACT's 0.004 made the 33 g spindle chatter +-2 mm in its sockets under a
  push: MuJoCo asks the time constant to be >= 2 dt = 4 ms); plunger armature 0.01 (numerical stabiliser on a 8 g part).
- The roll and core are 12-sided rigid tubes (no rolling on the table); the core is light (6 g).
- Items no body has passed yet: all. Hardest expected: re-insertion with 1.5 mm clearance, and a seated two-handed
  exchange of the core and the roll on a 100 mm spindle.
