## Scene

A person sits at a table (drink_water's table and chair; the table stands in for the kitchen counter and the stove). A
sealed 1 lb bag of short pasta lies flat on the table to their left, its top end toward the middle. An empty pot stands
on the table in front of them, a little to the right, and a pair of kitchen scissors lies closed to the right, tips
pointing right. Both hands rest on the lap.

## Motion and interaction

Pick the bag up by its top with one hand and hold it upright. With the other hand take the scissors, thumb through one
loop and fingers through the other, and cut straight across the bag a few centimetres below the top seal, in a few
strokes, until the top is cut off. Lay the scissors on the table, closed. Tip the open bag over the pot and pour about
half the pasta in without spilling, then set the bag down on the table and return both hands to the lap. Either hand
may cut.

## Adaptations from the ADL

1. **Seated at the table** instead of standing at the counter, the pot on the table instead of the stovetop (triage
   seated variant). Why: the validated seated body; the cut and the pour are unchanged. (class: posture)
2. **The scissors start on the table**; the knife block is dropped. Why: no knife-block builder; drawing scissors from a
   slot is a separate skill; the take is kept. (class: shortened)
3. **The pot is a handle-less stand-in** of the right size (inner diameter 180-190 mm, 110 mm deep). Why: the pot's
   handle is not used in this ADL; the hollow cup builder gives a real interior for the pasta. (class: stand-in)
4. **Pasta as 18 mm rigid spheres** (227 of them, 2.0 g each, 454 g). Why: the nearest supported granular model; short
   pasta pours as loose rigid pieces. An 18 mm, 2 g sphere is about one penne piece's envelope, and 227 of them fill
   the bag about as high as a real 1 lb pack is filled (a little over half of the 22 cm below the cut line), so the bag
   stands on its pasta once the top is off. (class: material)
5. **The cut is a stress-driven fracture model on a built bag.** The bag is a film tube with a sealed top; the top hangs
   on the tube's top ring by bonded ligaments, and a ligament fails only where a scissor blade's contact pressure on it
   exceeds the film's strength (cast polypropylene film, 48 MPa tensile strength, ASTM D882 data sheet; 50 um film,
   0.2 mm scissor edge: 0.48 N per ligament). No piece is pre-cut and nothing is released by a timer or a script; the
   blades pick the cut site (audit rule 3f; the stress-driven fracture model). The cut line is fixed by the
   build (the ring a few centimetres below the seal), and the blades meet the bag only at that ring. Why: MuJoCo has no
   tearing film; this keeps the motor demand (hold the bag, place the open jaws on the uncut film, close, advance,
   repeat until the top is off). (class: material)

## Ambiguities and readings

1. **Which hand**: either hand cuts; the other holds the bag (holding it while cutting is the common manner, scored
   separately).
2. **"Cut across the top of the bag"**: at least 8 of the bag's 9 columns (its width in 2.5 cm steps) cut in its top
   30 %, each by a scissors stroke (from at least 20 deg open to at most 3 deg) with that part of the film between the
   blades; tearing the film by hand is not a cut.
3. **"Set the scissors down closed"**: resting on the table, opened at most 5 deg, released for half a second.
4. **"Pour about half the pasta into the pot"**: at least 30 % of the pasta in the pot (pieces still inside the bag do
   not count) with a hand on the tipped bag, once the bag has been cut open (a mouth of at least 7.5 cm), counts as
   poured; the end fraction earns full credit from 30 to 70 %; pasta on the table counts against the pour.
5. **Order**: cut, set the scissors down, then pour (scored as order only).
6. **End**: the bag let go, both hands back at their starting positions.
7. **"Hold it upright"**: held by its top with one hand, its top end up; the bottom may rest on the table while the
   other hand cuts (the table carries the weight). After the top comes off, the limp bag may sag onto the table; it is
   picked up again for the pour.
