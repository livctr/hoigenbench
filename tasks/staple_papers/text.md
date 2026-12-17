## Scene
You sit at a desk (the drink_water table) in a chair, hands resting on your lap under the desk. A desktop stapler
stands on the desk to the left of your midline, its head pointing at you, so the paper goes into its mouth from your
side. A stack of five half-letter sheets lies flat and face up on the desk in front of your right hand, already
squared, with its near (bottom) edge sticking out 2-3 cm over the desk's front edge. The top of the page is the far
edge; the top-left corner is the far corner on the left.

## Motion and interaction
1. One hand (the right, in the usual way) takes the stack by its near edge where it sticks out over the desk: a pinch,
   either with the thumb under the overhang and the fingers on top, or with the thumb on top and the fingers
   underneath (adaptation 6). Lift the stack a little off the desk.
2. Carry it to the stapler and slide its top-left corner into the stapler's mouth, under the head, so that the corner
   lies on the base (the anvil) about 1 cm in from the top edge and 1 cm in from the left edge. Keep holding the stack
   so it cannot slip out.
3. With the other hand (the left), press down on the top of the stapler arm over the head, firmly enough to drive a
   staple (a desktop stapler needs a firm press of a few tens of newtons), in one press. Then let the arm spring back
   up.
4. Pull the stack out of the stapler's mouth toward you and lay it flat on the desk, then let go.
5. Both hands return to rest on your lap. The stapler stays where it stood.

## Adaptations from the ADL
1. The five sheets are one thin rigid plate (1 mm collision thickness, 11 g), already squared: loose paper sheets and
   their bending are not modelled, so the squaring step ("tap their edges on the desk") is dropped and the stack is
   always aligned (class: stand-in / shortened).
2. The staple itself is not simulated (no staple legs, no clinch, nothing binds the sheets): "stapled" means the
   stapler head is pressed onto the stack's top-left corner with at least the force a reduced-effort desktop stapler
   needs to drive a staple, while the stack lies on the anvil (class: stand-in).
3. The stack's near edge sticks out 2-3 cm over the desk's edge, so a pinch can get under the rigid plate; a real
   stack is picked up by bending or sliding its edge, which a rigid plate cannot do (class: layout).
4. Half-letter sheets (5.5 x 8.5 in) instead of letter: a letter stack in the stapler would overhang the seated desk's
   front edge (class: layout, a real product of the same class).
5. Seated at the drink_water table instead of a desk (class: posture; the same height class, 0.74 m).
6. Grip side (class: body): the ADL does not name it; the first text asked for the thumb on top. For the seated SMPL-X
   body the thumb-on-top pinch of the rigid 1 mm plate at its 25 mm overhang is reachable only with the wrist at its
   extension limit and the forearm near full supination, and with the corner on the stapler's anvil (18 mm under the
   plate where the fingers need 34-42 mm) not at all; the pinch with the thumb under the overhang and the fingers on top
   (a common way to take a sheet or card off an edge) keeps the joints mid-range. Either side is accepted (task
   v2).

## Ambiguities and readings
1. **"Square the papers"**: not scored; the rigid stack is always square (adaptation 1).
2. **Which hand**: either hand may hold the stack and either may press; the event chain accepts both; the scene puts
   the stack at the right hand and the stapler at the left (the text's usual split).
3. **"slide the top-left corner under the stapler head"**: the stapler's driver point (the middle of the head, where
   the staple would come out) lies over the stack within the 25 mm square at its top-left corner, with the stack's
   underside at the anvil's height, while a hand holds the stack.
4. **"press down to staple"**: a press by a hand on the stapler arm that brings the head onto the stack with at least
   33 N for two logged frames (about 33 ms) while the stack also rests on the anvil and the driver point is in the
   corner square; a slam counts if it reaches the force, a press without paper does not.
5. **"stapled once"**: one such press per episode; each further press that reaches the force counts as another
   staple.
6. **"in the top-left corner"**: the corner square is 25 mm on a side (people staple about 6-13 mm in from the
   edges); a press anywhere else on the stack is a staple in the wrong place.
7. **"remove the stack"**: the stack is pulled out of the mouth while held (the driver point leaves the stack's outline
   by 5 mm) and then laid flat on the desk and let go.
8. **Holding the stack during the press**: the text asks for it; it is scored as manner (a stack left to rest in the
   mouth can still be stapled).
9. **Where the stack ends**: anywhere flat on the desk, out of the stapler, with no hand on it.
