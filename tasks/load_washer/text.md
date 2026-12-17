## Scene

A person stands in front of a front-loading washer (on the left) and a dryer (on the right), side by side on pedestals,
both arms hanging. The washer's door is closed; it is hinged on its left edge and opens toward the person. To the
person's right, in front of the dryer, a laundry basket stands on a waist-high stand with two clean-to-wash items in it,
bunched up: a hand towel and a t-shirt.

## Motion and interaction

Open the washer door by its handle and swing it wide. Take the items out of the basket one at a time with the fingers
(the right hand is nearer the basket and may hold each item out in front for the left hand to take by another
part of it; the left hand is nearer the porthole) and put each one through the porthole
into the drum; pushing it in or tossing it the last bit both work. When the basket is empty, push the door shut until
it latches, making sure nothing is caught in the door seal. Let go of the door and let both arms hang again. Keep your
balance throughout; a hand may rest briefly on a machine.

## Adaptations from the ADL

1. **The basket stands on a 0.80 m stand beside the washer instead of on the floor** (class: layout). Why: the static
   standing body cannot crouch or reach below ~0.5 m; at 0.80 m the right wrist reaches the items (a standing reach
   check); the transfer from basket to drum is kept.
2. **Machines on 15-inch pedestals, the washer door hinged on its outer edge, the person 0.30 m in front** (class:
   real product / layout). Why: washer_to_dryer's validated washer stance: the porthole at ~0.93 m within the
   near hand's reach and the door's swing >= 58 mm clear of the torso. Pedestals are sold for these machines; the
   doors are reversible.
   v6: the person stands 0.40 m in front (was 0.30 m, which is inside the washer door's 0.44 m
   swing), the basket moved back with them (same place relative to the body).
   v8: the basket cart is 0.88 m tall (was 0.80 m; a counter-height laundry cart / folding table,
   estimate) and stands 6 cm further right. Why: the right arm's resting place was squeezed between the basket's left
   wall and the dryer, so after handing an item over it landed on the basket wall (95 N) or the dryer front; 6 cm
   further right alone put the heap out of the arm's reach, 8 cm higher brings it back.
3. **Two items, as cloth rectangles: a hand towel and a t-shirt stand-in** (class: shortened / material). Why: a load
   is more items, but the motion per item is the same; cloth_graded (the only cloth that runs next to the body on the
   standard solver) makes rectangles, so the t-shirt is a folded-double jersey rectangle of the same mass.
4. **PENDING_PHYSICS: the clothes.** The items are limp cloth. MuJoCo 4.0.1 runs rectangular cloth next to the body
   under the standard solver (cloth_graded), but no rig has yet shown an item starting bunched in the basket (a settled
   initial state) and carried by the body's hand through the porthole into the box drum, and a
   cloth task stays pending until its rigs pass. Today the machines (door hinge and latch law) and the basket build; the
   items are planned (cloth_graded, ~3 / 0.75 cm graded meshes, logged as extra/<item>_verts) and the rubric is written
   for them. Without bending stiffness the planned cloth drapes rather than springing; the rubric reads vertex
   positions only. (class: material)
5. **A horizontal pull bar on each door, no hinge return spring** (class: real product; v5). Why: the
   vertical bar at hip height could not be hooked by a hanging hand; washer doors have no return spring.

6. **"In the drum" is 90 % of an item's cloth, not 98 %** (class: tolerance / reach limit; v7). Why:
   the towel hangs ~0.39 m below the pinch while the arm-only depth through the porthole
   from the fixed stance leaves a pad-to-rim path of ~0.23 m, so the last few percent drape over the rim until a
   push-in stroke or the door moves them (95-96 % measured); 98 % was an authoring choice, the premise's tests
   are "in the drum", "the door latches" and "nothing caught in the seal", all kept (E4, X4, X5, X3's end state).

## Ambiguities and readings

1. **Which hand**: either hand for every role (the door, the basket, the porthole); passing an item between the hands
   is allowed.
2. **"Open the washer door"**: the door at least 55 degrees open (wide enough to reach through the porthole from the
   hinge's far side; from the fixed standing place a door swung wider cannot be reached again to close
   it), moved by the person;
   pulling it by its handle is the manner (scored separately).
3. **"Move the clothes into the drum"**: at least 90 % of an item's cloth inside the drum (the rest may hang over the
   porthole's rim only until the door is shut; a tail in the seal or a door that does not latch fails X4 / X5, and at
   the end every item must still be at least 90 % inside with nothing in the seal), settled for half a second, with a
   hand on that item in the 3 s before it went in (a toss through the porthole counts; an item nobody touched does
   not).
4. **"Close the door until it latches"**: within 1 degree of closed for half a second with nothing touching the door
   (it stays latched by itself), after the last item went in; a hand, the forearm or any other part may push it.
   Resting a forearm on the porthole's rim while pushing an item in is allowed.
5. **"Nothing caught in the door seal"**: no cloth in the gasket band (the porthole square plus 4 cm, from the door's
   outer face to the drum's front) while the door is latched, and none at the end.
6. **End**: both wrists back where they started.
