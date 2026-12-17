# Feasibility: put wireless earbuds back in their case (ADL-079, earbuds_in_case)

## Reach

source/reach.yaml lists seven contacts (holding the case, the thumb under the lid's tab, each earbud's pinch on the
table and over its well, pushing the lid shut). Classes from `hgb taskcheck` (seated_reach).
The first check put the lid flip in class D: a "press" with the
palm facing the case and the fingers up puts the palm below the table top; the flip is now a pinch from above (the
thumb hooked under the tab, the index on the lid), which is how the thumb flick is done.

## Mechanism rig

An authoring rig (standalone objects scene, no body; soft mocap welds stand in for the hand;
a RIG, not a demo):
- the closed case and two buds lying on their heads rest (drift <= 0.017 mm over 2 s; lid at -0.07 deg);
- an upward force at the lid's tab, ramped 0 -> 0.6 N: the lid starts at 0.16 N; past ~78 deg the vertical pull lifts the
  whole 51 g case off the table (151 mm): the other hand must hold the case (as people do);
- buds carried stem-down over their wells (one tilted 10 deg), lowered 12.5 mm and let go: both stand on the floor with
  the stem 9-10 deg off vertical (2.5 mm clearance), tip and head inside the wells;
- the lid set at 100 deg and a -0.01 N m hinge torque: it shuts within 0.5 s (rests at -0.1 deg) and both buds stay
  seated (axis 9-10 deg).

## Physics notes

- No magnets (the real case pulls the buds in and snaps the lid): wells with clearance and gravity instead (text
  adaptation 1); the triage's "geom adhesion with a gap" is unvalidated and not used.
- The buds (5.3 g) are light: the case's geoms take solimp 0.99 0.999 / solmix 100 (the stapler's lesson).
- The generic case is 26 mm deep (AirPods Pro 2: 21.7 mm) to give a rigid head 2.5 mm per side (adaptation 2).

## Items no body has passed yet

All of them: the precision pinch of a 5 g earbud from the table (the precision family covers earbuds: its grasp bench), the
in-hand turn to stem-down, setting it into a well with 2.5 mm clearance, flipping a lid by a 3 mm tab.
