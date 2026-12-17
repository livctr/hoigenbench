## Scene

A person stands in front of a dresser (chest of drawers), 0.88 m tall, about half a metre back from its front, arms
hanging at their sides, centred on its top drawer. The top drawer has a long bar handle across most of its front. The
drawer is closed. Inside it lies a knitted sweater, folded flat into a neat rectangle about 30 by 32 cm (folded in
thirds lengthwise, so its two long sides are folds).

## Motion and interaction

The person raises the right hand, takes the right end of the drawer's bar handle in a hook or power grip and pulls the
drawer straight out towards themselves, most of the way (the hand ends beside the right hip), and lets go of the
handle. With both hands the person picks the folded sweater up by its near edge without unfolding it: each hand
pinches the stack's near edge near one of its side folds (pressing it a little towards the drawer front so it stands
up into a ridge, then pinching the ridge between thumb and fingers) and lifts it up and out, so the sweater hangs from
the two hands like a short curtain. Leaning a little forward, the person lowers the hanging sweater onto the top of the
dresser: its lower edge touches down at the back of the top first, then the hands draw back and down, so the sweater
lies down flat, still folded, and the person lets go of it. The right hand pushes the drawer closed by its handle
or front (before or after laying the sweater down; both hands then return to the sides).

## Adaptations from the ADL

1. v6 (2026-12-10): standing at a floor dresser, as in the ADL (v1-v5 relocated it to a desktop drawer unit
   on a table, seated). The dresser is the drawer fixture (the top drawer, 0.16 m high) on a 0.72 m cabinet, 0.88 m
   tall in all (dressers are 30-36 in tall). Seated, the sweater lifted by its edge hangs as a ~0.30 m curtain that has
   to be laid by touching its far edge down on the top 0.4-0.5 m beyond the seated reach;
   standing, every step is in reach (class: posture / layout).
2. The sweater is simulated as MuJoCo 4.0.1 edge-equality flex cloth (inextensible, no bending): one 0.83 x 0.32 m
   sheet (v8: 0.57 x 0.32 m, each side folded to the centre, the retail / KonMari fold; v2-v7: folded in thirds) into a
   0.30 x 0.32 m stack (a real pullover is a two-layer garment folded into
   6-8 layers), each layer 6 mm thick (a bulky knit; estimate), 0.35 kg; the layers touch each other (cloth contact),
   and the stack holds together by friction and its own weight; a knit stretches (not modelled) (class: material).
3. The drawer unit is 0.56 m wide instead of the fixture's 0.42 m default (depth, height, travel and opening force
   unchanged): with 0.42 m the 0.30 m sweater left 2 cm on each side, too little for fingers to reach beside and under
   it; a dresser drawer is usually much wider than a folded sweater (estimate: 0.5-0.9 m). Functional goal and motor
   demand unchanged (class: scene layout; task v2, source/feasibility.md 'Rig, task v2').

4. v6: a long bar pull (448 mm centres, a standard size) raised 4 cm on the drawer front instead of the
   fixture's 128 mm bar at mid height: a standing person grips its right end in front of the right shoulder, so the
   pull ends beside the hip, not against the abdomen. The episode is 56 s (v9, 2026-12-12; v6-v8 48 s, v1-v5 40 s): the
   v8 gate fold and the squaring tidy of the laid sweater added ~8 s, so the drawer is shut at ~46 s and the hands are home
   at ~49 s; a person takes roughly 15-25 s (estimate), so the budget is ~2-3x (class: scene layout / timing). M3 still
   scores the duration against 20 s full / 40 s zero, so the longer episode buys no points (the reference takes ~41 s: M3 0).

5. v7 (2026-12-12): the drawer may be closed before OR after the sweater is laid on top
   (E6 counts from the lift-out E4; hands home after both the lay and the close). A standing person often shuts the
   drawer with one hand while the other still holds the lifted sweater, removing the obstacle in front of the belly before
   leaning to lay it; the end state (sweater out, folded, on top; drawer closed) is unchanged (class: order / rubric).
6. v8 (2026-12-12): the sweater is folded with both sides to the centre (two flaps on one base
   layer, the common retail fold) instead of in thirds, and the cloth slides on the wood of the drawer and the dresser
   top with friction 0.2 instead of 0.3 (a knit on finished wood: a TUNED value, not measured; it sits at the low end of
   a plausible ~0.2-0.4 range for textile on finished wood and was chosen for its effect on the laid shape). With the letter fold and 0.3 the laid
   stack bunched up (RMS change of shape 4-8 cm); the premise (take it out, lay it on top still folded, close the
   drawer) is unchanged (class: object / material).

## Ambiguities and readings

1. **"Open the drawer"**: pulled out at least 0.25 m of its 0.30 m travel, by a hand on the drawer (handle or front).
2. **"Lift out"**: the whole sweater is lifted above the top of the chest of drawers (>= 95 % of it) while held.
3. **"Without unfolding it" / "still folded"**: after it is laid down, the sweater has the same folded shape: the RMS
   vertex distance to its starting folded shape after the best rigid alignment is at most 3.5 cm, and its footprint
   is within 25 % of its starting footprint.
4. **"Lay it on top of the dresser"**: every point of the sweater lies over the top of the chest of drawers, resting on
   it, released.
5. **"Close the drawer"**: pushed back to within 1 cm of fully closed, after the sweater has been lifted out of the drawer (E4), before or after it is laid down.
6. **Which hands**: the right hand opens and closes the drawer; both hands lift the sweater (one hand lifting it is
   allowed and loses only the two-handed item).
7. **"Return"**: each wrist ends within 5 cm and 30 deg of its start (hands at the sides).
