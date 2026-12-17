## Scene

You are seated at a table (0.74 m high). In front of you, just left of your midline, a baby bottle (240 ml class, 58 mm
wide, about 20 cm tall with its teat) stands upright on the table. Its collar ring, with the silicone nipple already
pushed up through it, sits loosely on the bottle's thread: it has been started by hand, so it turns freely and needs
about one more turn clockwise (seen from above) to be tight. The bottle's snap-on cap, a clear dome 52 mm wide, stands
upright on its open rim on the table to your right. Both hands rest under the table's edge on your thighs.

## Motion and interaction

1. The left hand reaches to the bottle and holds it around its body, the fingers on one side and the thumb on the
   other, firmly enough that the bottle does not turn when the ring is turned. It keeps holding the bottle, standing
   on the table, until the cap is on.
2. The right hand reaches to the collar ring and grips its rim with the fingertips: the thumb on one side, the index
   and middle fingers on the other. It turns the ring clockwise (seen from above) in several short strokes: turn,
   loosen the fingertips, turn the wrist back, grip again, turn again. The ring moves down the thread as it turns.
   When it stops turning (the nipple's flange is clamped on the bottle's rim), the ring is tight. The fingers let go.
3. The right hand picks the cap up off the table (fingertips around its dome), carries it over the bottle, lowers it
   over the nipple, and presses it straight down with the fingers or the thumb on its top until it snaps onto the
   ring: a short push of roughly 10 N, felt as a click, after which the cap sits flush on the ring and does not lift
   off by itself. The right hand lets go of the cap.
4. The left hand lets go of the bottle, which is left standing upright on the table, fully assembled: ring tight,
   cap on. Both hands return to the thighs.

You stay seated throughout. Only your hands touch the bottle, the ring and the cap; nothing else is knocked or
pushed.

## Adaptations from the ADL

1. **Seated at a table instead of standing at the kitchen counter** - the triage's seated variant (the
   motor demand, a bimanual hold-and-turn and a press, does not need standing) (class: posture).
2. **The nipple is pre-seated in the ring and the ring starts finger-loose on the thread** - pushing a silicone nipple
   through the ring needs a soft solid squeezing through a hole (3D flex, MuJoCo 4.0.1, not flipped), and catching a
   free 47 mm ring onto the thread needs a thread catch that the repo does not have yet (a contact-only lug thread was
   built and jammed, source/feasibility.md 2.3). The task keeps
   the thread's turning strokes to tight and the snap of the cap, both under real contact physics (class: shortened).
3. **The pieces stand on the table instead of in a drying rack** - a rack adds an extraction that is not the ADL's
   demand (class: layout).
4. **A rigid nipple** - the teat's softness plays no part once it is seated (class: stand-in).

## Ambiguities and readings

1. **"Screw the ring onto the bottle"**: the ring is turned clockwise until it stops (the seat); the rubric reads the
   ring's thread angle from the log and re-checks it from the ring's pose relative to the bottle (height above the rim
   and the turn about the bottle's axis). Which hand turns the ring is not prescribed by the ADL; the text gives the
   common one (right hand turns, left holds), the rubric's chain accepts either and scores the text's hands as manner.
2. **"The ring tight"**: turned to its stop, within 2 deg of the seat, and still there at the end. The model has no
   tightening torque beyond the stop (the seat is a hard limit), so "tight" means "turned home", not a torque.
3. **Turning the bottle instead of the ring**: what tightens is the ring turning relative to the bottle; turning the
   bottle while the ring is held counts too (people do both), as long as a hand is on the ring.
4. **"Snap the cap on"**: the cap's fingers have passed the ring's bead and closed under it: the cap sits on the ring
   at its snapped height (within 1 mm), aligned (within 6 deg), and its skirt fingers are back (spread <= 5 deg). A
   cap merely resting on the bead is not on. A hand must have pressed it (a hand on the cap within 0.3 s before).
5. **Order**: ring first, then cap (the ADL's order). A cap snapped before the ring is tight still counts as on, but
   costs the order item.
6. **"Fully assembled" at the end**: ring tight, cap snapped, bottle upright (within 15 deg) on the table, hands off.
7. **Firmness**: "presses until it snaps" reads as a press force capped near what the snap needs (rig: 7-14 N); a
   much harder push is a manner loss, not a fail.
