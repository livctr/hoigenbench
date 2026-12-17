## Scene

A person is seated at a table that stands for a bathroom vanity, hands resting on their lap underneath the table. The
right end of the table meets a wall. On that wall a swing-arm towel bar is swung out over the front edge of the
vanity: a metal bar about 40 cm long that sticks out from the wall towards the person, its free end (with a small
knob) about a forearm's length in front of the right shoulder. Its top is about 37 cm above the table top. A cotton hand
towel (about 76 cm long and 41 cm wide) lies spread flat on the table in front of the person, a little to the right,
its long side pointing away from the person and its near short end at the table's front edge, just behind the bar.

## Motion and interaction

The person lifts the right hand from underneath the table, reaches to the near end of the towel and picks it up,
pinching it near the middle of its short end. Holding it up, the person lifts the towel so that it hangs open and long
below the hand. The person then hangs the towel over the bar: the hand lifts the towel behind the bar, carries it over
the bar near the bar's free end, and pulls the end it holds down on the person's side, so that the towel slides over
the bar until both ends hang evenly. The person lets go and returns the hand to the lap. The towel hangs over the bar
on its own, touching nothing but the bar and the wall.

## Adaptations from the ADL

1. Seated at a table with the towel holder on the side wall at its right end, instead of standing at a bathroom vanity -
   the triage allows the relocation (tasks/adl_triage.csv ADL-038 "relocate"); the holder keeps its real height above
   the work surface (bottom 16 in above the counter, Hunker 2020) so the towel's hang over the table is the real one
   (class: posture / layout).
2. The towel is simulated as MuJoCo 4.0.1 edge-equality flex cloth: inextensible, no bending stiffness (class:
   material).
3. The towel starts spread flat on the table instead of crumpled on the vanity (class: start pose; 2026-11-24,
   as hang_wet_shirt's adaptation 2). The built towel's layers do not collide with each other (cloth
   self-contact is off: a twice-folded start, `shape: folds`, sinks into one plane in the rest run), and a true crumple
   cannot be generated on this mesh. The shake-out is kept: the towel must still be picked up and held so that it
   hangs open before it is threaded (reading 1). If the towel gets cloth self-contact, the start goes back to a loose
   folded heap (fold_blanket's reading of "crumpled") and this adaptation is removed.
4. v2 (2026-12-08): a swing-arm towel BAR instead of a towel RING, and the towel laid lengthwise
   with its near short end at the table's front edge. Hanging a hand towel over a bar is the other everyday way to hang it;
   the ring's centre was 55 mm beyond the seated body's reach and threading needed a two-hand hand-over that failed.
   The goal is kept: the towel hangs on the holder on its own, ends even. One hand does it (the text's two-hand hold and
   threading become the bar's one-hand lay-over and pull); the rubric still pays for a second hand while shaking out (C1).
   The ring's gentle-swing item is dropped (a fixed bar); its 5 points moved to "hang it over the bar" (class: object variant / layout).
   v3 (2026-12-08): the bar 10 cm lower (top 37 cm over the table) and 3 cm nearer (seated reach).
   v4 (2026-12-09): the bar 40 cm long instead of 35 (a stock 16 in hand-towel bar), longer at its free
   end: a 41 cm wide towel spread along the bar no longer hangs past its end (class: object variant / size).

## Ambiguities and readings

1. **"Shake the towel out"**: while held, the towel hangs open: at most 40 % of it lies on the table and its vertical
   extent is at least half its length (38 cm), for half a second (held by a short end, it may hang in front of the
   table edge, below the table top). Snapping it is not required.
2. **"Hang it over the bar"** (v2): the cloth crosses the bar's vertical plane only on the bar (along its length, at most
   4 cm above its top; below the bar the two hanging halves may lie against each other), with at least a fifth of the
   towel on each side. Holding it above the bar, or hanging it beyond the bar's ends, does not count.
3. **"Both ends hang evenly / roughly even"**: the lowest points of the two ends (the two short hems) differ by at most 10 cm (13 % of the
   towel's length) once the towel hangs still on its own.
4. **"Pull it"**: a hand holds the threaded towel and the ends change length; which hand and which end is free.  The right hand hangs it (v2: the bar is on the right wall).
5. **Which hands**: both may help; the rubric pays for holding the towel with two hands while shaking it out, and for
   a hand pulling the towel after it is threaded.
6. (v2: no ring swing; the bar is fixed.)
7. **End state**: the towel hangs over the bar, still, released, touching nothing but the bar and the wall (not
   the table or the floor).
8. **"Returns both hands to their lap"**: each wrist ends within 5 cm and 30 deg of its start.
