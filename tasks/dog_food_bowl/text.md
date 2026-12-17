## Scene
The person sits at the kitchen table (drink_water's table and chair). In front of the person, its front face 7.5 cm
onto the table, stands a small plastic kibble bin (21 x 16 cm, 16 cm high) with its lid closed; the lid is hinged along the
bin's top back edge and has a finger tab overhanging the front. Inside, about 2 L of dry dog food (large-breed kibble,
16 mm pieces) lies in a loose pile about 8 cm deep, and the scoop - a 1-cup stainless measuring cup (about 8.6 cm
across, 4.8 cm deep, with a flat handle) - stands upright on top of the pile left of the middle, its handle pointing
toward the right wall. Right of the
bin and a little nearer, on a rubber feeding mat, stands an empty stainless-steel dog bowl (about 17 cm across the rim, ~0.95 L to the
brim). Both hands rest under the table at the start.

## Motion and interaction
1. Open the bin: lift the lid by its front tab (or the front edge) and swing it up and back until it stays open on its
   own (the lid holds where it is left; about 60 deg or more gives room for the scoop and the hand). Either hand.
2. Take the scoop: reach into the bin and grasp the cup scoop by its flat handle (the thumb on top and the fingers
   under it, or the fingers around it). Either hand.
3. Scoop the kibble: turn the cup's mouth sideways and push it into the pile, sweep it mouth-first through the
   kibble, turn it upright in the pile and lift it out over the bin's rim holding a scoopful (about one cup, a little
   heaped is fine).
4. Pour: carry the scoop over the bowl and tip it so the kibble runs out into the bowl. Little kibble should land on
   the table or the mat.
5. Put the scoop back: lower the empty scoop into the bin (onto the kibble or the floor of the bin, below the rim) and
   let go of it.
6. Close the lid: bring the lid down until it rests closed on the bin, and take the hand off it.
7. Return both hands to where they started. The other hand may steady the bin's lid or the bowl, or rest; it does not
   need to stay still.

## Adaptations from the ADL
1. The bin and the bowl stand on the kitchen table, and the person sits, instead of a bin and bowl on the floor -
   the seated relocation for this ADL (adl_triage seated_variant "relocate-approved"); the floor reach is not
   the task's motor demand, which is open, scoop, pour, close (class: posture).
2. The bin is a small one (21 x 16 x 16 cm, ~5 L) holding about 2.2 L of kibble, not a full 15-40 lb storage bin -
   every kibble piece is simulated, so the pile is kept to 560 pieces; the pile is still about 8 cm deep to scoop from
   (class: layout).
3. Kibble pieces are rigid spheres of 16 mm (the size of large-breed kibble) with a sourced bulk density and an
   estimated friction, instead of discs and kidney shapes - the nearest supported material model for a granular
   solid; spheres flow somewhat more easily than real kibble (class: material).
4. The scoop starts lying on top of the pile instead of buried in it - a buried start cannot be placed at rest in a
   settled pile; the person still pushes it into the kibble to fill it (class: layout).
5. The bowl stands on a feeding mat on the table, as the ADL's "bowl on a mat nearby", 0.33 m right of the bin's
   centre (class: layout).
6. The scoop is a 1-cup measuring cup with a flat handle (the grasp catalog's measuring_cup_1cup), not an open-front
   pet-food scoop - a real product of the scoop class (many owners measure kibble with a 1-cup measure; cup-shaped
   pet-food scoops are sold). With 16 mm spheres, an open-front scoop kept only 8-16 % of a level scoop after the
   lift (the spheres roll out of the open front), so "take a scoop" could not be shown; the closed cup lifts 75-77
   pieces out of the pile and keeps 63-64 after a strike-off in a rig (source/feasibility.md section 4). The motor
   demand is unchanged: push the scoop through the kibble, lift a scoopful, pour it (class: real product of the same
   class).
7. v2: the bin is a low, wide flip-lid food tub (26 x 18 x 12.5 cm; real low food / pet-food
   bins are 12.4-13.5 cm tall) at the table's front, filled to ~5.4 cm under the rim (700 pieces); the lid starts resting
   fully back (the opening is not in the ADL's success line: X1 removed, its points to the lid closed, X6); the scoop has a
   13 cm round bar handle and rests on the kibble with the handle across the right rim, as a scoop is left in a bin; the
   bowl and mat are 8 cm nearer. Adaptation 2's sizes and step 1 apply to v1 only; the steps from "take the scoop" on are
   unchanged (the scoop may be grasped by its handle where it lies across the rim).
8. v3: the open lid starts standing at 85 deg, just short of upright, held by its friction hinge
   (v2: resting on its 95-deg stop); closing it is unchanged.

## Ambiguities and readings
1. **Which hand**: either hand for every step, and the hands may hand the scoop over (the ADL names no hand; AUTHORING
   14.1). A right-handed person typically opens the lid with the left hand and scoops with the right.
2. **"Lift the bin's lid"**: the lid is opened to at least 60 deg by the body (any hand or arm); the lid stays open on
   its own (its hinge holds its position), so the hand does not have to hold it while scooping.
3. **"Take a scoop of kibble"**: one trip of the held scoop out of the bin with at least a quarter of a level
   scoopful in it (a level scoopful = the 64 pieces a struck-off cup holds in this simulation, source/rubric.md). More
   trips are not forbidden but cost a small manner item (the ADL says "a scoop").
4. **"Pour it into the bowl"**: the kibble that ends in the bowl must have come out of the scoop while a hand held it
   (kibble carried by hand or knocked over the rim does not count).
5. **"Bowl holds one scoop"**: at the end the bowl holds between 60 % and 140 % of a level scoopful of kibble that came
   from the scoop (full credit), a little less or more earns partial credit (a heaped or half-full scoop is still "a
   scoop").
6. **"With little spilled"**: of the kibble that left the bin through the scoop or was spilled (the kibble poured from
   the scoop into the bowl + the kibble elsewhere), at most 5 % ends outside the bowl and the bin for full credit;
   kibble that falls back into the bin is not spilled, and kibble put into the bowl another way does not dilute a spill.
7. **"Put the scoop back"**: the scoop is let go of inside the bin (its body inside the bin's walls, below the rim),
   lowered in by the hand (not dropped from above the rim), and it is still in the bin at the end.
8. **"Close the lid"**: the lid is brought down by the body until it rests closed (within 3 deg of closed), nobody
   touches it during the last 0.5 s, and it is closed at the end.
9. **The bowl and the mat**: they stay where they are (on the mat, upright); steadying the bowl with the other hand is
   allowed.
10. **The table stand-in**: the bin and bowl on the table replace the floor (adaptation 1); kneeling or bending to the
    floor is not part of this version.
