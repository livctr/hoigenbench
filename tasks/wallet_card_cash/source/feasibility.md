# Feasibility: put a card and cash into a wallet (ADL-081, wallet_card_cash)

## Reach

source/reach.yaml lists seven contacts (opening edge pinch, card start pinch, card into the slot, notes start pinch,
notes into the pocket, a steadying palm, the closing edge pinch). Classes from `hgb taskcheck` (seated_reach).
The first check put three contacts in class D: the keep-out
box was the CLOSED wallet's height and the pinch points lay inside it, and the open left leaf lay flat on the table,
so its free edge could not be pinched from below (a palm-down pinch at table height). Fixes: the box is the open
wallet's height; the leaf's open stop at 15 deg (a real leather fold rests open short of flat) leaves its edge ~3 cm
up; the optional steadying palm is not a required contact and was dropped from the list.

## Mechanism rig

A standalone objects scene, no body; soft mocap welds stand in for the hand;
a RIG, not a demo:
- the closed wallet rests (fold angle 180.0 deg, drift 0.001 mm over 1 s);
- an upward force at the closed top leaf's free edge, ramped 0 -> 0.5 N, starts the leaf at 0.42 N (frictionloss
  0.026 N m + the leaf's weight moment, over 0.115 m);
- set at 30 / 60 / 90 / 120 / 150 deg and left: the leaf holds within 0.01 deg for 2 s (frictionloss with the noslip
  pass); released while still moving it carries on and falls back;
- open, the left leaf rests on its 15 deg stop (leaves ~165 deg apart, as a leather bifold rests open) at 14.98 deg,
  its free edge ~3 cm up, and the right leaf does not tip (0.004 deg);
- the card carried 44 mm into the slot and the notes 80 mm into the (tilted) pocket both end inside and stay 1 s after
  release;
- a 0.08 N m hinge torque folds the leaf closed over both within 0.5 s; both stay in their pockets.
- Layout lesson: the first slot opened toward the spine, so the card's trailing end swept over the bill pocket's walls
  during insertion; both pockets now open toward the subject.

## Physics notes

- Leather is a rigid hinge and rigid pockets with ~1 mm clearance: a real slot holds a card by friction and the
  leather gives; here the card is held by the pocket's walls and gravity (text adaptation 2).
- The card (5.2 g) and notes (2 g) are light thin plates: the pocket geoms take solimp 0.99 0.999 / solmix 100 (the
  stapler's lesson) so they do not sink into the leather.
- Object-on-table friction: support_friction on.

## Items no body has passed yet

All of them: the edge pinch of a 0.76 mm card and of a 1 mm note slab at a 15 mm overhang, aligning a card with a
1.8 mm slot, flipping a 35 g leaf over the spine.
