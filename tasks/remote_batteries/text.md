## Scene
You sit at a table (the drink_water table) in a chair, hands resting on your lap under the table. A TV remote lies face
down in the middle of the table, its battery end to your left; on its back is a sliding battery cover with a ridge for
the thumb. Under the cover are two old AA batteries side by side in their wells, pointing opposite ways (the markings
in the wells show + toward the remote's front end in the far well A, + toward its tail in the near well B). Two new AA
batteries lie on the table to the right of the remote, each with its + end the way its well wants it (v3): the nearer one
with + to the right (for well A), the farther one with + to the left (for well B).

## Motion and interaction
1. Hold the remote with one hand if you like, and push the battery cover with the thumb toward the remote's tail until
   it slides out from under the case's lips (about 1.5 cm), then lift it off (task v3); put it down on the table.
2. Take the two old batteries out (pick each out of its well with the fingertips, or tip the remote so they fall out)
   and set them aside on the table, away from the remote.
3. Pick up each new battery, turn it so that its + end matches the marking of its well, and lay it into the well.
4. Pick up the cover, lay it on its rails a little toward the remote's tail and slide it home under the lips until it stops.
5. Both hands return to rest on your lap.

## Adaptations from the ADL
1. The remote starts face down (battery cover up), so the task starts at the cover; turning it over first is left out
   (class: shortened to the core).
2. (v3) The case's lips hold only the cover's front 12 mm, so it slides ~1.5 cm and lifts off, as a real
   slide-and-lift cover does; the cells sit 0.9 mm below it. The cover has no snap latch: it rides in rigid grooves with 0.25 mm vertical and 0.8 mm side play (v3) and is held by friction (it starts to slide
   at ~0.015 N: plastic-on-plastic sliding friction 0.35, task v2); a real cover's snap tab needs a fingernail press
   first (class: stand-in).
3. The wells have no spring contacts: each is 7.5 mm longer than a cell (v4: the room a real bay keeps
   for the - end's coil spring, which is not modelled) and the cell lies on two low rails; the battery is not pressed
   against a spring to get in or pop out, but pressing one end down and toward that end still tips the other end up
   (class: stand-in).
4. The batteries are capsules of the AA's size (14.5 mm x 50.5 mm, 23 g): a lying cylinder rolls away on a flat
   table in this simulator (catalog aa_battery's rolled 0.76 m off in 3 s); the ends are rounded instead of flat
   (class: stand-in) (v5) The cells have rolling friction (MuJoCo condim 6), so a cell tipped out onto
   the table stops within a few cm; it is higher than a real cell's, so they stop sooner than real ones.
5. The coffee table becomes the drink_water table, seated (class: posture).

## Ambiguities and readings
1. **Which hand**: either hand may do each step; holding the remote with the other hand is allowed, not required (a
   remote pushed or knocked around the table loses a contact item).
2. **"Slide off the battery cover"**: the cover ends at least 6 cm from its closed place on the remote (out of the
   bay), moved by the person (a body part on it in the second before).
3. **"Remove the old batteries"**: each old battery's centre ends more than 1 cm outside the bay, moved by the person
   (a body part on it, or a hand on the remote that tipped it out, in the second before).
4. **"Insert the new ones matching the +/- markings"**: a NEW battery lies in each well (its centre in the well, its
   axis within 15 degrees of the well's), its + end toward the well's + marking, and the person touched it in the half
   second before. An old battery put back does not count.
5. **"Slide the cover back on"**: within 3 mm and 5 degrees of its closed place after both new batteries are in, moved
   by the person, both batteries still in.
6. **"Old batteries set aside"**: at the end both old batteries lie on the table at least 3 cm away from the remote.
7. **End state**: new batteries in place, cover closed, old batteries aside, no hand on the remote, cover or batteries.
