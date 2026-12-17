## Scene

A person is seated at a table, hands resting on their lap underneath it. In front of them is an empty bowl. To the
right stands a cereal box, its top flap tucked closed; inside it the cereal is in a plastic inner bag whose top is
rolled closed. To the left stands a small plastic milk jug, its handle toward the left, its screw cap on.

## Motion and interaction

The left hand steadies the box while the right hand lifts the top flap open. The right hand reaches into the box,
unrolls the top of the inner bag and opens it. The right hand grasps the box round its body (fingers across the
narrow side, palm on the wide face), lifts it, tilts it over the bowl and pours cereal steadily until the bowl is
about half full, then sets the box upright on the table. The right hand rolls the bag's top closed again and tucks
the flap shut. The left hand holds the jug by its handle while the right hand unscrews the cap and sets it down on the
table; the left hand lifts the jug by its handle, pours milk over the cereal, sets the jug down, and holds it while
the right hand screws the cap back on. Little or nothing is spilled. Both hands return to the lap.

## Adaptations from the ADL

1. **Material models (2026-11-21)** (class: stand-in / nearest supported material model). The
   cereal is 360 frictional granular particles (flakes as 12 mm spheres, 1.5 mL of bulk cereal each); the milk is
   drink_water's water particles (650 x 0.28 mL); the jug is drink_water's screw-cap bottle (its validated 28 mm neck
   and thread; a real half-gallon jug has a 38 mm neck) at jug size (68 mm wide, 22 cm tall; task v8: a one-pint jug's width, was 84 mm) with a moulded handle; the
   inner bag's rolled top is a rigid fold-over closure (`liner`: a thin plate over the box's cavity at its rim, hinged
   near the back wall's top edge and folded over the front wall's top edge, its free end a down-turned lip 1 cm in
   front of the front wall that a fingertip can get under; it opens back to at most 125 degrees and stays where it is
   put by crease friction). The flap's tuck edge overhangs the front wall by 2 cm. The bag's film itself is not modelled: a
   MuJoCo 4.0.1 film liner has no bending or crease memory (a rolled top does not stay rolled), collapses on its own,
   and costs ~3 ms/step next to the particles. The motor demand is kept: reach into the box, open the bag's top by
   hand, fold it shut again (reading 2, source/rubric.md).
2. **One top flap** (class: stand-in): a real box has two long flaps and a tuck flap; one hinged flap stands for them.
3. **A partly used box and jug** (class: shortened): about 540 mL of cereal in the bag and 180 mL of milk in the jug
   (the particle counts a pour needs; a full box and jug would need thousands of particles).
4. **Layout, handle and cap (task v4, 2026-12-03)** (class: product variant / layout). The jug stands
   nearer the table edge, within the left hand's reach; its handle has a 37 mm finger opening (the minimum grasp
   space for a handle is 36 mm); its cap has a 3-lead thread like a dairy cap (half a turn frees it). The episode is
   130 s; the time item still asks for the 45-90 s of a person.

## Ambiguities and readings

1. **"Open the box flaps" / close them**: the flap turned at least 90 degrees by a hand / back to at most 15 degrees,
   staying there; closed at the end.
2. **"Unroll the inner bag" / "open the inner bag"**: its top (the fold-over closure of adaptation
   1) folded open at least 90 degrees by a hand. "Close the bag": its top folded back to at most 15 degrees, at the end.
3. **"About half the bowl"**: the cereal in the bowl (counted particles x their bulk volume) fills 40-60 % of the
   bowl's volume (full credit; 0 below 20 % or above 90 %). The pour must come from the box tilted by a hand.
4. **Milk**: 80-250 mL in the bowl at the end (full credit; 0 below 30 or above 400 mL), poured from the jug tilted by
   the hand on its handle.
5. **"Recap the jug"**: the cap back on the neck, seated (within 5 mm of its starting place on the jug), with no hand
   on it at the end. With the planned thread, seated means screwed. Since v10, screwed = the thread
   engaged and turned to within 20 deg of its seat (the thread's seat window), the cap within 1.5 mm of its seat; a cap
   only set on the neck (resting on the thread start, 3.47 mm up) is not recapped.
6. **"Little spilled"**: at most 5 % of the poured cereal and milk ends outside the bowl (0 at 20 %).
7. **Which hand**: the right hand opens, pours the cereal and turns the cap; the left steadies and pours the milk.
   Other splits earn the outcomes but lose manner items.
8. **"Return to the lap"**: both wrists end within 5 cm and 30 degrees of where they started.
