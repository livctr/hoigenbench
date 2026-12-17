# Feasibility: take a deck of cards out of its box (ADL-095, deck_from_box)

## Reach

source/reach.yaml: hold the box (left palm), the fingertip at the flap's edge, the thumb in the notch, the pinch of the
deck's exposed end, the set-down right of the box. Classes (`hgb taskcheck`, seated_reach):
hold_box B, the others A. First check: hold_box C (the box at
y = 0.25 m put the left palm ~0.71 m from the shoulder) and the flap / notch contacts D (a palm-down hand at table
height, and a point inside the box's keep-out); fixed by moving the box to y = 0.22 m, the flap contact as a fingertip
from above, and the notch contact on the top surface.

## Mechanism rig

An authoring rig (standalone objects scene, no body; soft mocap welds; a RIG, not a demo):
- the closed box with the deck inside rests (drift <= 0.012 mm over 2 s);
- a force at the flap's free edge (outward and up), ramped 0 -> 0.3 N: the flap starts at 0.14 N, is released at 117 deg
  and stays there (117.2 deg after 2 s); the box moves 0.9 mm;
- the deck dragged 95 mm toward the open end by a weld (the thumb / pinch stand-in): with the box held it slides out
  without jamming and comes to rest on the table (box 0.0 mm); with the box free the 8 g box follows 9.8 mm (so the
  text asks for the box to be held; scored as manner, C1).

## Physics notes

- The deck is one rigid block (adaptation 1); the box is rigid 1 mm board with 1 mm clearance and a friction flap
  (adaptation 2). Light walls use solimp 0.99 0.999 / solmix 100 (the stapler's lesson).
- Object-on-table friction: support_friction on.

## Items no body has passed yet

All of them: the fingertip flick of a 1 g flap, the thumb drag through the notch while the other hand holds the box,
pinching the deck's 17 mm end.
