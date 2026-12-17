## Scene

A person sits at a table (it stands in for the bed). Four clean socks lie loose and flat on the table, cuffs toward the
person: two white ones and two grey ones, mixed (white, grey, white, grey from left to right). The emptied laundry
basket stands at the table's far left corner. Both hands rest under the table edge.

## Motion and interaction

Find the two socks of each pair, lay one on its mate so that the two line up, and bundle the pair: hold the two socks
together with one hand and, with the other, open the cuff of one sock and turn it back over both. Do the same for the
second pair. Leave both bundles on the table, let go and rest both hands again. Either hand may hold or turn.

## Adaptations from the ADL

1. **Seated at a table instead of at the bed** (class: posture). Why: triage relocation; the validated seated body,
   and a bed top is below the seated reach; the socks lie flat as on a bed.
2. **The basket already emptied onto the table, two pairs** (class: shortened). Why: emptying a basket is not the
   motor demand; matching and bundling are. Two pairs give the matching choice (four socks, two colours).
3. **PENDING_PHYSICS: the socks.** A sock is a knitted tube, and turning its cuff back over a second sock needs the knit
   to stretch (~8 %, source/feasibility.md section 3). MuJoCo 4.0.1 runs inextensible cloth next to the body
   (cloth_graded, flat rectangles only); stretchable 2D flex runs only in the deformable mode, which was not adopted,
   and there is no tube builder. Today the table, the chair and the basket build; the socks are planned (`a16_sock`, a
   flattened stretchable tube logging its vertices with their material coordinates) and the rubric is written for
   them. (class: material)

## Ambiguities and readings

1. **Which hand**: either hand holds the pair and either turns the cuff.
2. **"Find each matching pair, line the socks up"**: the two socks of the same colour lie together, their middles
   within 5 cm and their long axes within 30 degrees.
3. **"Fold the cuff of one over both"**: one sock's cuff band turned back (inside out) toward its toe, with the other
   sock passing through it (between the band's two layers); either sock of the pair may be the one turned.
4. **A bundle of two different socks** is a mismatch: it does not count as a pair, and it spoils both pairs' match.
5. **"Bundled together on the bed"**: both bundles resting on the table on their own (no hand for half a second),
   still bundled at the end.
6. **End**: both wrists back where they started.
