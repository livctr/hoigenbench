## Scene

A person is seated at a table, hands resting on their lap underneath the table. On the left half of the table stands a
wire dish drainer; a washed 2-quart saucepan lies upside down on top of it, resting on the drainer's raised wires, its
long stick handle pointing toward the person over the drainer's low front edge. A cotton dish towel (16 x 26 inches)
hangs over a round towel bar fixed along the table's near edge, to the right of the person's knees, folded over the bar
with half of it hanging on each side, the way a towel hangs on an oven-door handle. The towel is soft: it drapes and
folds but has no stiffness of its own. The pot is clean and still wet inside and out (the wetness itself is not
simulated).

## Motion and interaction

The person lifts the right hand from under the table, reaches to the towel where it hangs over the bar and takes it in
the hand (a handful, or a pinch of its edge), and draws it off the bar. The left hand reaches to the pot and takes it by
its handle (an overhand grip around the stick handle) and lifts it out of the drainer, holding it up in front of the
body. With the towel in the right hand, the person wipes the whole outside of the pot, its wall all the way round and
the bottom, pressing the towel against the metal with the palm and fingers; the left hand turns and tips the pot
toward the person so that the right hand can reach every part. The left hand then turns the pot opening-up (tipped
toward the person) and the right hand wipes the inside with the towel, the wall all the way round and the floor. The
pot stays in the left hand, held up, while it is dried; the right hand touches the pot only through the towel. The
left hand sets the pot down upright on the table, in front of the person, and lets go. The right hand lays the towel
back over the bar so that it hangs down on both sides, and lets go. Both hands return to the lap. At the end the pot
stands upright on the table and the towel hangs over the bar, with no hand on either.

## Adaptations from the ADL

1. **Seated at the table instead of standing at the kitchen sink** (class: posture). tasks/adl_triage.csv proposes
   this relocation (seated_variant "relocate"); it was adopted on 2026-11-14 under the
   adaptation policy (it keeps the goal, the pot dried inside and out and set down, and the main motor demand, one hand
   holding and turning the pot while the other wipes it with the towel). Chosen
   because the seated body, its reach and the grasp library are validated there and the reach of every contact can be
   checked now (source/feasibility.md: all class A or B); the drying itself is done with the hands at chest height,
   as people also do seated. The standing alternative (hoigenbench.taskkit.scenes.counter, the bar on the counter's
   front face at ~0.85 m to the right) remains an alternative with no reach check yet;
   it is a task.yaml change.
2. **The oven-door handle is a towel bar along the table's near edge** (class: layout / stand-in): a 25 mm round bar
   0.45 m long, 4 cm in front of the edge and 5 cm below the table top, right of the knees, where an oven handle would
   be relative to a counter (it hangs the towel the same way).
3. **"The counter" is the table top** (class: layout): the pot is set down on the table.
4. **The dish rack is a static wire drainer stand-in** (class: stand-in): a tray with plate walls, a low front lip and
   two raised wires (Rubbermaid large drainer footprint 448 x 351 mm); plate tines and the wire mesh are not modelled.
   The pot rests upside down on the two wires so that its handle, which slopes 15 degrees below the rim line when the
   pot is inverted, clears the lip and the table.
5. **"Dry" is a proxy: towel coverage, not water** (class: material). Water, wetness and absorption are not simulated.
   The pot counts as dried where its surface (sampled into 43 patches inside and 43 outside) has had towel vertices
   on it while a hand pressed the towel there from that surface's side of the wall (source/rubric.md section 0;
   a hand inside the pot does not dry the outside through the wall). A wipe that would leave water behind in
   reality cannot be told apart from a good one.
6. **The towel is a MuJoCo 4.0.1 2D flex with no bending stiffness** (class: material). It is inextensible (edge
   equality) with NO bending stiffness and no stretch: it drapes, folds and wraps around the hand and into the pot,
   but does not spring back, holds no crease, and has no thickness-dependent stiffness; it absorbs nothing and its
   friction does not change when wet. It does not collide with itself (cloth-cloth contact is off: it costs ~3.5x and
   nothing here is scored on layers), so where it bunches in the hand its layers can pass through each other. Each
   vertex carries a light velocity damping (1/s: it stands in for the air drag and internal friction this cloth model
   lacks; it never exceeds real air drag above ~1.4 m/s), so the towel stops swinging after a few seconds as a real
   one does. A pinch lifting a fold from a flat towel needs a ~0.75 cm grid (a rig measurement) where this towel has ~3
   cm: the towel therefore starts hanging (the hand catches a hanging edge or gathers a handful), and inside the pot
   the towel's fold radius is limited by its 3 cm vertex spacing.
7. **The towel is a 16 x 26 in cotton kitchen towel** (class: stand-in) rather than a large flour-sack towel (28 x 29
   in): the common retail size of a kitchen dish towel, narrow enough to hang over a 0.45 m bar.

## Ambiguities and readings

1. **"Take the towel"**: a hand holds the towel (a handful or a pinch, the thumb opposing the fingers) and no part of
   it lies on the bar any more. The right hand is the text's; the left hand taking it still counts.
2. **"Dry the pot inside and out"**: at least 60 % of the inside patches (inner wall and floor) and 60 % of the
   outside patches (outer wall and the underside of the base) are covered by the towel under a hand pressing it
   against that surface (from its inner side for the inside, from its outer side for the outside) between the pot's
   lift and its set-down; partial coverage earns partial credit down to 30 %. The handle and the rim edge are not scored.
   Inside and outside may be done in either order.
3. **Which hand holds the pot, and how**: the left hand by the stick handle (full credit); the right hand by the
   handle earns half of that item; a grip on the pot's wall earns none of it. The outcome items do not depend on it.
4. **"Holding it up"**: the pot is dried in the hand; resting it on the table or drainer while drying costs only that
   manner item.
5. **"The towel, not the hand"**: the drying hand's bare skin may brush the pot (up to 0.5 s in all, full credit; 0
   at 3 s); the towel does the wiping.
6. **"Set the pot on the counter"**: anywhere on the table top, standing upright (axis within 15 degrees of vertical),
   not on the drainer, still, with no hand on it for 1 s (a brief let-go while changing grip is not the set-down).
7. **"Hang the towel back over the oven handle"**: the towel lies over the bar with at least 20 % of its mass hanging
   below the bar on each side, still, with no hand on it for 0.5 s. It need not hang evenly or be folded first.
8. **"Gently"**: the pot is set down without a hard knock (peak pot-table force <= 15 N for full credit; the pot
   weighs 8.4 N).
9. **"Return to the lap"**: both wrists end within 5 cm and 30 degrees of where they started.
