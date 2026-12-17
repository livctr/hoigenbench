## Scene

A person stands in a kitchen, hands hanging at their sides. In front of them, on the floor, stands a 13-gallon
rectangular stainless step trash can (about 65 cm tall, 47 cm wide, 36 cm deep), its front just ahead of their toes,
its lid closed. The can is lined with a full trash bag: the bag's top is folded down over the can's rim all round, and
the bag holds about 1.25 kg of trash. To the person's left, the kitchen counter (91 cm high) ends just beside the can;
on the counter, about 10 cm in from its front edge, lies a new trash bag folded into a small flat packet.

## Motion and interaction

The person reaches down with the right hand, hooks the fingers under the lip at the front edge of the lid and lifts the
lid up and back until it rests open against its stop. Both hands take the full bag's rim where it hangs over the left
and right sides of the can, pull it up off the rim and lift the bag straight up out of the can, carry it to the right of
the can and set it down on the floor there. Holding the bag's top with both hands, the person gathers the rim together
into a neck and ties it closed, then lets go; the bag stands on the floor beside the can, its top gathered shut. The
left hand takes the folded new bag from the counter; both hands shake it open by its rim, hold its mouth open over the
can, lower it into the can and pull its rim out over the can's top edge all round, so that the bag lines the can and its
rim hangs down outside the can's walls. The hands let go of the new bag. The right hand pushes the lid forward and down
until it is closed. Both hands return to the person's sides. The person stands in place throughout, without stepping.

## Adaptations from the ADL

1. **The physics gap: a film that cannot stretch, knot or stick to itself** (class: material). The planned bags are
   MuJoCo 4.0.1's only thin sheet that runs next to the body's solver: a 2D flex whose edges cannot stretch, with no
   bending stiffness and no plasticity. A real liner stretches over the rim, and a knot holds by the film's friction on
   itself, which this model does not represent (nothing holds a knot); "tied" is scored as the bag's top gathered into a
   neck and staying gathered on its own for 2 s. No knot test is available.
2. **The lid is lifted by hand** (class: layout). The step pedal is a foot action this standing body has no skill for
   (its feet must not move); many step cans let the lid be lifted by hand at its front edge, and the lid rests open
   against its stop past vertical. The pedal is not modelled.
3. **The new bag's opening is sized to the can** (class: stand-in). A real 13-gallon bag (24 inches wide flat, a 1.22 m
   opening) stretches over this can's 1.65 m rim; the inextensible film cannot, so both bags are a liner whose opening
   already fits over the rim: 0.48 x 0.37 m (a 1.70 m opening, 0.85 m wide flat) and 0.75 m tall.
4. **Standing in place, the full bag set down beside the can** (class: posture / layout). The standing body does not
   step or squat (measured: the lowest hand reach is ~0.55 m with a knee bend), so the full bag is set down on the floor
   right of the can, lowered by its top (the hands stay at ~0.7 m), and tied there.
5. **Light trash** (class: stand-in). The trash is three rigid blocks totalling 1.25 kg (a half-full kitchen bag),
   inside the film.
6. **The folded new bag** (class: stand-in). The packet's folds are a starting shape only; the film unfolds as it is
   shaken open.

## Ambiguities and readings

1. **"Open the lid"**: the lid is lifted by hand to at least 70 degrees (the stop is at 100), and a hand touched the lid
   in the second before it opened. Lifting it by its front lip earns the full manner item, anywhere else on the lid half.
2. **"Pull out the full bag"**: no part of the full bag is left inside the can's interior, with a hand on the bag. Both
   hands at the rim earn the full manner item; one hand, or holding it by its bottom, less.
3. **"Tie it closed"**: the bag's rim is gathered so that its points lie on average within 5 cm of their centre, after a
   hand held the rim, and it stays gathered with no hand on the bag for 2 s. A knot cannot be tested (adaptation 1).
4. **"Set it aside"**: the full bag rests on the floor with no part of it within 2 cm of the can's footprint, no hand on
   it, still. It is set down, not dropped.
5. **"Unfold the new bag"**: its mouth is opened (the rim's points on average at least 15 cm from their centre) with a
   hand on it.
6. **"Stretch its rim over the edge of the can"**: at least 90 % of the new bag's rim hangs outside the can's walls,
   below the top edge and within 20 cm of it, at least 80 % of its bottom lies inside the can's lower half, and no hand
   touches it, for 1 s. Both hands pulling the rim over earn the full manner item.
7. **"Close the lid"**: the lid is at 5 degrees or less for 1 s after the new bag is in, a hand having touched it; it is
   closed, not slammed (it reaches closed at 90 degrees per second or less for full credit).
8. **Standing**: the feet stay where they are (no step), and the person does not lean on the can.
9. **"Return"**: each wrist ends within 5 cm and 30 degrees of where it started.
