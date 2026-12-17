## Scene

A person sits at a table (drink_water's table and chair). A closed 12-egg carton lies on the table to their left, its
hinge at the back; an empty mixing bowl stands to their right. Both hands rest on the lap.

## Motion and interaction

Lift the carton's lid by its front edge and fold it open. Take out one egg. Tap it once or twice on the rim of the bowl
to crack the shell, then hold it over the bowl and pull the shell apart with the thumbs so the contents drop into the
bowl. Set the two shell halves down on the table beside the bowl, close the carton's lid, and return both hands to the
lap. Either hand may take the egg; the other may help pull the shell apart.

## Adaptations from the ADL

1. **Seated at the dining table** instead of standing at the kitchen counter (triage seated variant). Why: the
   validated body; opening the carton, tapping and splitting the egg over the bowl are unchanged.
2. **The egg is a two-half shell with a breakaway crack and lumped contents** (builder
   hoigenbench/sim/objects/e6_egg.py). MuJoCo 4.0.1 has no fracture, so the crack is a breakaway law on the egg's OWN
   joint (allowed: parts stay connected, sourced, contact-driven): a fragment of the shell beside the equator turns
   inward only when a contact pushes it past the shell's breaking force (20 N, inside the sourced 14.6-26.3 N
   concentrated-load band), which frees a tooth / lug lock; until then no pull opens the egg. The two halves stay
   joined by a membrane hinge (a benchmark rule: pill and egg halves stay hinged), so "pulled apart" is the
   halves opened about it (3 cm apart needs ~90 deg). The contents are 60 frictionless white spheres (r 3 mm) and one
   yolk sphere (r 12 mm), a lumped stand-in for ~51 g of liquid egg. The carton's lid is a passive fold hinge.

## Ambiguities and readings

1. Either hand takes and taps the egg; either or both pull the shell apart.
2. "Open the carton" = the lid at 60 deg or more with a hand on the carton; "close the carton" = the lid back at 10 deg
   or less, released for 0.5 s, a hand on it in the second before. It may be closed any time after the egg is out (the
   ADL lists it last; closing it right after taking the egg is common).
3. "Tap it on the rim of the bowl" = the shell meets the bowl at its rim (within 15 mm of its top) moving at 0.15 m/s
   or more, the egg in a hand. A slow press on the rim is not a tap.
4. "Pull the shell apart over the bowl" = after the tap, the two halves move at least 3 cm apart, a hand on the shell,
   with the split point over the bowl's opening and no more than 25 cm above its rim.
5. "Egg contents in the bowl" = at least 80 % of the contents inside the bowl (contents still inside a shell half never
   count); "no shell pieces" = no shell piece inside the bowl at the end.
6. "Set the shell halves aside" = each of the two halves at rest outside the bowl, released for 0.5 s, a hand on it in
   the second before, and left there. A small chip that falls outside the bowl by itself is fine; any shell piece
   inside the bowl fails "no shell pieces". "Original position" = each wrist's pose at the start.
