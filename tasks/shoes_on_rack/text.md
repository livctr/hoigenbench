## Scene

A person is seated at a table, hands resting on their lap underneath the table. A pair of low sneakers stands on the
table, upright on their soles, one in front of each shoulder: the right shoe in front of the right hand, the left
shoe in front of the left hand, each with its toe pointing forward and outward (about 15 degrees off straight ahead)
and its heel nearer the person. Between them, a little further away, stands a one-tier shoe rack: a low board 5 cm
above the table, wide enough for the two shoes side by side and about as deep as a shoe is long. The far edge of the
rack stands for the wall it is pushed against.

## Motion and interaction

With the right hand the person reaches to the right shoe and takes it by its heel: the fingers inside the collar opening
behind the heel counter, the thumb outside on the back of the heel (a grasp from above, thumb on one side and fingers
on the other, is as good). They lift it, turn it on the way so that
its toe points straight away from them, and set it down upright on the right half of the rack, its heel near the
rack's front edge and its toe towards the far edge (the wall), and let go. With the left hand they do the same with the
left shoe, setting it down on the left half of the rack beside the right shoe, both shoes side by side and facing the
same way. Each shoe is lifted, carried and set down in one smooth movement; neither is pushed or slid. The two hands
may work one after the other or at the same time. At the end both hands return to their original position on the
lap.

## Adaptations from the ADL

1. **Seated, the shoes and rack on the table** - the ADL has the shoes "kicked off and lying on the entryway floor"
   and the rack against the wall (a floor task). The seated variant (tasks/adl_triage.csv,
   ADL-071) puts both on drink_water's table, so the body, chair
   and calibrations carry over. Lost: the floor pickup. (class: posture)
2. **Upright shoes** - the shoes stand on their soles (kicked-off shoes may lie on their sides); a shoe lying on its
   side would add a re-orientation the ADL does not ask for. (class: layout)
3. **One tier, no wall** - the rack has one tier and its far edge stands for the wall. (class: layout)
4. **Rigid sneaker with a collar opening** (v2) - the shoes are rigid primitives with a heel counter
   and an open collar (hoigenbench/sim/objects/shoe.py, `collar: true`), no laces or soft upper. v1's closed shoe had
   no grasp this body could carry to the rack; the heel-counter pinch is the grasp a person uses. The start yaw is
   15 degrees outward (v1: 45) so that the heel faces the hand. (class: stand-in)

## Ambiguities and readings

1. **Which hand**: either hand may carry either shoe; the description uses the nearer hand for each.
2. **Order**: free (either shoe first, or both at once).
3. **"On the rack"**: the shoe rests on the rack's board (touching it, not the table), upright (sole within 15 deg of
   level), its footprint on the board (2 cm overhang allowed at the toe or heel).
4. **"Toes facing the wall"**: the shoe's heel-to-toe axis within 20 deg of straight away from the person (towards the
   rack's far edge).
5. **"Side by side"**: the two shoes' centres within 4 cm of each other front-to-back and 9-20 cm apart sideways
   (touching to a hand's width apart), not overlapping.
6. **"Facing the same way"**: the two heel-to-toe axes within 15 deg of each other.
7. **Left and right shoes**: the rigid model has no left or right shoe, so which shoe ends on which side is not scored.
8. **"Pick up" / "place"**: each shoe is lifted off the table in a hand's grasp, carried and set down; a shoe pushed
   more than 3 cm along the rack after its last carry is not placed; a shoe let go more than 3 cm above where it lands
   is dropped (half credit for its placement).
9. **"Original position"**: each wrist's t = 0 pose (within 5 cm and 30 deg), as in drink_water.
