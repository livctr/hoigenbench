## Scene

A person stands in a living room, arms hanging at their sides, with open floor in front of them. A couch stands at
their right side, its seat facing them from the right; the couch's near arm (0.61 m high) is right beside the person's
right hip and its seat cushion (0.41 m high) runs away from them. A fleece throw blanket (50 x 60 inches) lies in a
loose heap on the seat cushion, folded over on itself a couple of times, with two of its corners lying on top near the
front of the cushion. The blanket is soft: it drapes and folds but has no stiffness of its own.

## Motion and interaction

The person bends a little toward the couch and takes two corners of the blanket that lie on top of the heap, one
corner in each hand, between the thumb and the index finger: two corners of one short edge. They lift the blanket off
the cushion, step nowhere, and hold it up in front of them by those two corners with the hands about 1 m or more apart
(most of the edge's width) and at or a little above shoulder height, so that it hangs open, and shake it once or twice with an up-and-down
flick of both hands. Still holding it up, they fold it in half: they bring the two corners together (one hand passes
its corner to the other), and the free hand takes the new folded edge at its top. They fold it in half again the same
way (or crosswise), so that it is folded in four with its corners together and its edges straight. Holding the folded
blanket, they lay it over the near arm of the couch so that part of it lies on top of the arm and the rest hangs down
on both sides (outside the arm, and inside onto the seat), let go, and smooth nothing more. Both hands return to the
sides. The person keeps both feet in place throughout.

## Adaptations from the ADL

1. **The throw is planned physics: a MuJoCo 4.0.1 2D flex** (class: material; status pending_physics). It is
   inextensible (edge equality) with NO bending stiffness and no stretch: it drapes and folds but holds no crease of
   its own, and a fold stays folded only by friction and gravity. Self-collision is on (folding stacks it on itself).
   Its 6.35 cm grid is coarse: a pinch that raises a fold from a flat sheet needs ~0.75 cm (a rig measurement), so the
   corners are taken where they lie on top of the heap or hang free. The scene does not build on MuJoCo 3.14 (a 2D flex
   falls through its support there); the couch builds today.
2. **"Crumpled" is a loose heap folded over on itself twice** (class: start pose). A true crumple cannot be generated
   isometrically on a coarse inextensible grid (and an arbitrary pile of folds strains edges that cross many layers);
   the start is the flat throw folded over along two off-centre grid lines (so it does not already read as "folded in
   half"), lying on the cushion. Every run starts from this same heap (the perturbed starts move it by 1 cm only: it
   fills the seat).
3. **The couch is rigid blocks** (class: stand-in): a seat block, a back rest and two arms of sourced heights (seat
   0.41 m, arm 0.61 m, depth 0.90 m); cushions do not give.
4. **Standing still beside the couch** (class: layout / posture). The body has a static standing stance (feet
   planted). A person would bend over the couch, step back to shake the blanket out and step to the arm; here the couch
   stands at the right hip, with open floor in front for the shake-out, and everything is done from one stance.
5. **The fold may be done in the air** (class: reading, no change of goal): with the person standing still beside a low
   couch, folding on a surface would need a deep stoop; folding a throw in the air by its edges is a common way.

## Ambiguities and readings

1. **"Shake the blanket out"**: the blanket is held up by two different corners, one in each hand, spread so that its
   area seen face-on (projected on the vertical plane through the two held corners) is at least 55 % of its flat area
   (more than the 50 % a throw still folded in half can show), with at most 30 % of it resting on the floor or the couch
   (held at shoulder height its hem lies on the floor), for 0.3 s (source/rubric.md); the shake itself is a separate manner item (the
   held corners rise and fall, or dip and rise, by at least 10 cm before the fold).
2. **"Grasp the corners"**: a pinch at each corner earns the full manner credit; a handful at a corner half of it.
3. **"Fold it in half twice"**: halved, then halved again, either the same way (lengthwise twice: a long strip) or the
   other way (crosswise: a near-square); judged from the vertices: at least 75 % of them lie within 6 cm of all three of
   their mirror images under that way of halving twice, for 0.5 s. Its footprint should then be about a quarter of the
   flat area (full credit 20-32 %).
4. **"Neatly folded"**: the corners meet (the points that should coincide at the folded corners within 3 cm) and the
   folds run parallel to the edges (within 10 degrees); and at the end it is still folded (at least 75 % stacked).
5. **"Drape it over the arm of the couch"**: part of it lies on top of the near arm and at least 10 % of it hangs down
   on each side of the arm (outside the arm, and inside toward or onto the seat), resting, with no hand on it. The far
   arm, the back or the seat do not count. Touching the seat or the floor while draped is allowed.
6. **"Off the floor"**: while handled, the blanket is kept mostly off the floor (a hem touching it is normal).
7. **"Return"**: both wrists end within 10 cm and 45 degrees of where they started.
8. **Standing**: both feet stay planted (no step) and the stance is kept throughout.
