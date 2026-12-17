## Scene

A person stands in front of a washing machine (its top 0.98 m high), arms hanging at their sides. On the washer's top
lies a wet cotton shirt fresh from the drum, spread flat, its top edge (the shoulders) toward the person at the top's
front edge. Between the person and the washer stands a low pole airer: a post to the right of the person with one
round arm hinged at its top, 0.60 m above the floor. The arm (0.72 m long) is folded up, standing above the hinge and
leaning slightly to the right onto its stop.

## Motion and interaction

The person reaches out with the right hand, takes the folded arm and tips it over to the left; it swings down on its
damped hinge until it lies horizontal on its stop, across the person's front between them and the washer: the airer
stands open. The person then picks up the wet shirt with both hands by its shoulders, lifts it and shakes it out so
that it hangs open below the hands. Holding it by the shoulders, the person lays the shirt over the arm so that its
middle rests on the arm and the front and back halves hang down evenly on the two sides, flat and spread along the
arm, not bunched. The person lets go and lowers both hands to their sides.

## Adaptations from the ADL

1. A pole airer that already stands, with one fold-down arm to open, instead of a folding rack leaning closed against
   the wall - spreading a rack's legs on the floor and locking them needs bending to the floor, out of the standing
   body's range; the arm keeps "unfold the rack" as one hinge swing, and its stop replaces the leg lock (an arm
   resting on its stop stays open by gravity) (class: stand-in / layout). v3: the gull-wing airer of v1 / v2 had
   its rungs parallel to the hinge, running front to back at the person's right: the shirt's two shoulders then lie
   0.5 m apart along the rung, one of them 0.87 m ahead of the feet, out of a standing person's reach; the single arm
   runs across the person's front, where both hands reach it (class: layout).
2. The shirt starts spread flat on the washer's top, its top edge toward the person, instead of crumpled in a basket on
   the washer (class: shortened / start pose): a crumpled start needs a cloth that collides with itself and a state
   settled offline. v3: the washer stands straight in front of the person, behind the airer's arm (v2: to the left, the
   shoulder corners 0.5 m from the body's midline), and nothing hangs over its front edge: a standing hand reaches the
   top only from above, fingers down, so the shoulders are picked by gathering a fold between thumb and index.
   v4: the shirt lies folded once (the lower half folded back toward the shoulders) and the washer stands 13 cm
   behind the airer's arm: a flat 0.72 m sheet cannot be lifted off a 0.98 m top by a standing person without dragging it,
   which pulls a pinch loose; folded it comes off with a lift to about chest height (class: start pose / layout).
3. The T-shirt is a flat rectangular sheet with the wet shirt's size and mass (0.52 x 0.72 m, 190 g = 1.5x a men's M
   shirt's 125 g dry), modelled as MuJoCo 4.0.1 edge-equality flex cloth: no sleeves, no tube, no collar (no shirt
   builder exists); inextensible (real jersey stretches ~21 % at 500 gf/cm), no bending, a 3 cm mesh (1.5 cm at the
   two shoulder corners); it does not collide with itself; each vertex carries a light velocity damping (1/s: it
   stands in for the air drag and internal friction this cloth model lacks), so the shirt stops swinging after a few
   seconds as a real one does (class: stand-in / material).
4. The airer's arm is a flat-ended round tube (a cylinder) rather than a rounded rod: the cloth model collides with a
   thin rounded rod only at its vertices and would fall through it (class: material).
5. The arm is 0.60 m above the floor (a low airer) and the washer's top 0.98 m: the arm must lie below the forearms
   that reach over it to the washer, and low enough that the shirt, drawn off the washer's top, falls across it
   (class: layout).

## Ambiguities and readings

1. **"Unfold the rack and lock its legs"**: the arm swings down to its open stop (logged hinge angle within 3 deg of
   horizontal, re-checked against the arm's logged pose) and stays there; resting on the stop is "locked"
   (adaptation 1).
2. **"Shake out the shirt"**: while held, the shirt hangs open: at most 40 % of it lies on the counter and its vertical
   extent is at least half its length, for 0.5 s, before it is draped.
3. **"Drape it over a rung"**: the shirt rests on a rung with cloth hanging below the rung on both sides (>= 20 % of
   it each side) and nothing above the rung; any rung counts. v6: ON the rung, not past its end: >= 70 %
   of the shirt lies along the rung's span (its two ends minus 5 cm), not beyond the post or the arm's free end.
4. **"Hangs evenly"**: the two sides hang down to within 30 % of each other (the shorter drop is >= 70 % of the
   longer).
5. **"Flat"**: the shirt is spread along the rung: its extent along the rung (v6: within the rung's span) is >= 70 % of
   its flat width.
6. **End state**: draped, even, flat, released, hanging still, touching nothing but the rack. v5: a light
   brush of the hanging far half against the washer's front (< 0.19 N, ~10 % of the shirt's weight; measured 0.08 N)
   is not support: the shirt still hangs on its own. Any floor touch still counts as support. v6: it
   hangs on the RUNG: the post / hinge bracket carrying it (> 0.19 N and more than the rung) is not "on the rung".
7. **"Lowers both hands"**: each wrist ends within 5 cm and 30 deg of its start.
