## Scene

A person is seated at a kitchen sink built at table height, open underneath for the knees, hands resting on their lap
under the counter. In the sink basin (12 cm deep) a soggy kitchen sponge (11.4 x 7.2 x 1.4 cm, soft and
squeezable) lies flat on the basin floor, right of the middle, about 8 cm behind the basin's front wall. A stainless sink
caddy (an open basket, 9.5 x 14.6 cm inside and 10 cm deep) hangs on the inside of the basin's right wall, its rim
level with the counter top.

## Motion and interaction

The person lifts the right hand from the lap, reaches down into the basin and picks the sponge up from above, the
thumb on one long edge and the fingers on the other. The right hand lifts the sponge above the basin and, holding it
over the basin, squeezes it firmly in the fist, fingers wrapped round it and the thumb pressing against it, so that
the sponge is compressed to about half its thickness, then relaxes the grip so it springs back; once or a few times.
Still holding the sponge over the basin, the right hand carries it to the caddy, turns it so that its large faces are
vertical, and sets it down inside the caddy standing on one of its long edges, gently, then lets go and returns to the
lap. The left hand stays resting on the lap throughout.

## Adaptations from the ADL

1. **Seated at a roll-under sink** (class: posture). The ADL is done standing at a kitchen sink; this task uses the
   kit's roll-under sink (counter 0.74 m, basin 0.12 m deep, open below for the knees, drink_water's chair) so the
   validated seated body and its reach check apply. The triage proposes this relocation (seated_variant "relocate");
   it needs the manager's approval. A standing version is the same task on the kit's kitchen sink template.
2. **No water** (class: material). MuJoCo has no absorption: the sponge carries its soggy mass (60 g) throughout and
   no water runs out. "Squeeze out the excess water" is scored as the squeeze itself: the sponge compressed by the
   hand alone, over the basin, to at most 65 % of its volume for at least 0.3 s.
3. **The sponge is a coarse soft solid** (class: material). It is a 3D flex whose shape follows 8 corner nodes
   (MuJoCo's trilinear flex), calibrated so that 60 N over its face halves its thickness: it compresses, shears and
   bends as a whole but cannot dent locally under one fingertip, and it does not stiffen as it densifies (beyond
   ~70 % compression it is softer than a real sponge).
4. **The caddy is fixed** to the basin wall and is 10 cm deep instead of the product's 14 cm (class: layout) so that
   it fits the 12 cm basin.

## Ambiguities and readings

1. **"Pick up the sponge"**: with a hand (the right one here), thumb opposing at least two fingers across the sponge (from above
   or round it); pushing or dragging it along the basin first loses the "no pushing" item.
2. **"Squeeze out the excess water over the sink"**: compression to <= 65 % of the sponge's volume, by the right hand
   (or both hands) alone (the sponge touching nothing else: pressing it against the basin does not count), with its centre over the
   basin opening, held >= 0.3 s. Deeper squeezes (to 50 %) earn the full "squeeze depth" item; one to three squeezes
   are all normal.
3. **"Place it upright in the caddy"**: at the end the sponge's centre is inside the caddy's basket, its large faces
   within 30 degrees of vertical (standing on an edge or an end), resting on the caddy, released, sprung back to
   >= 90 % of its volume; it was set in by hand (a hand on it within 0.3 s before it entered the basket: not tossed in).
4. **Which hand**: the text has the right hand do everything while the left stays on the lap; either hand may do the
   job (or both may squeeze), and the scoring follows the hand that grasps the sponge first. Using the right hand, the
   one named here, is a small manner credit, and the other hand staying on the lap is another.
5. **"Gently"**: the sponge meets the caddy with at most 5 N (full credit; 0 at 15 N).
6. **Keep it over the sink while wet**: from the lift to the caddy, the sponge's centre stays over the basin (within
   3 cm of its outline); the caddy hangs inside the basin, so the whole carry is over it.
7. **"Return to the lap"**: the acting wrist ends within 5 cm and 30 degrees of where it started.
