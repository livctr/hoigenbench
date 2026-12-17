# Feasibility: cans_in_pantry (ADL-076)

## Reach (source/reach.yaml)

Seated SMPL-X neutral, body v3, drink_water's chair (hoigenbench/validation/seated_reach.py through taskkit/reach.py).

| contact | hand, kind | class | note |
|---|---|---|---|
| bar_closed_R | R hook (handshake: palm on the bar's right side, fingers behind it) | A | the closed door's pull, 0.51 m from the shoulder |
| bar_closed_L | L hook (handshake) | A (alt.) | either hand may open it |
| bar_closed_R_front | R hook, palm facing the door | D (alt.) | not required: the handshake hold is the natural one |
| bar_45_L | L hook, door at 45 deg | A | the open threshold; also the start of a close by the pull |
| bar_45_R | R hook, door at 45 deg | C* (alt.) | the right hand following the door left is near its joint margins: the left hand is the natural one there |
| bar_90_L, door_push_45_L | L hook at 90 deg; L palm on the leaf at 45 deg | A (alt.) | further opening; closing by a push |
| pick_can_{a,b,c}_top | R pinch-style grasp of the can's top rim from above | A, A, A | required: the grasp from above |
| pick_can_{a,b,c} | R wrap high on the can from the front-above | C*, C, B (alt.) | the tote's 12 cm near wall forces the forearm steeply down: the text allows the grasp from above instead |
| place_left / mid / right | R wrap, can stood on the shelf at x -0.21 / -0.12 / -0.03 | B, B, B | 0.66-0.76 m from the shoulder: a moderate lean |
| place_mid_top, place_left_L | R from above; L wrap | B, B (alt.) | |

No required contact is class C or D. The first layout (door 0.36 m, front 12 cm onto the table) swept the pull to 14-18 cm
behind the table edge at 45-60 deg, against the chest; the final layout (the fixture's default 0.30 m door, front 14 cm onto the
table) keeps it 8 cm behind the edge at 45 deg (class A for the left hand).

## Mechanism

The cabinet_door fixture (hoigenbench/sim/objects/fixtures.py; the bar wrap was benched on its default door).
Parameters used: width 0.30 m (the fixture default), height 0.36, depth 0.30, hinge LEFT, catch_level
"low" = the catch sized so that 2.5 N at the pull starts the opening (the upper edge of the lowest bin of Jain et al.
2010 Fig. 7, the most common cabinet doors; the fixture's range), hinge friction 0.10 N m, damping 0.05 N m s
/ rad, stop at 110 deg. The hinge has no closing spring (the fixture's self_close is off), so the door stays where it is left:
it cannot close by itself, which makes "closed by a hand" decidable from the log. No new rig: the fixture has its own
rig; the rest check of this scene (taskcheck) shows the door and cans still for 2 s
(0.00 mm) and the audit is clean (one object-mechanism hook: the catch).

## Physics notes

- Rigid stand-ins: the grocery bag (the grocery_tote, walls lowered to 12 cm); the cans' label is a 0.2 mm marker patch.
- The tote is a free body (0.30 kg): pushing it with the forearm moves it; the rubric's end state asks that it stays
  within 5 cm.
- Support friction is on (the sourced object-on-table friction, on for new tasks): the cans
  are tinplate steel on the table / tote / shelf.
- The shelf is the carcass's bottom panel (MDF-like mount contact); the cans stand on it at z 0.755 m.

## Items no body has passed yet

All of them: no policy has attempted this task. The likely hard parts, in order: the handshake hold of the vertical bar
and the door arc (a door-arc bench: opened + closed 18/20 on its held-out seeds, the release the weak point), the grasp
from above out of the tote, turning the label out (an in-hand turn or a turn of the standing can on the shelf), and the
placements at a moderate lean (class B).
