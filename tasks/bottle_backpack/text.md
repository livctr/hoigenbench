## Scene

A person sits on a chair at a kitchen sink with open space below it, so their knees fit under the counter; their hands
rest on their lap under the counter. The sink basin is in front of them, a little to the left. Behind the basin, on
the counter, is a single-lever faucet: the lever points toward the person and is down (the faucet is off); lifting the
lever turns the water on, and the higher it is lifted the stronger the water runs (it stays where it is left). The
spout reaches out over the basin and gives a narrow stream.

To the right of the basin, on the counter, stands an empty reusable water bottle with its screw lid on: a 375 ml
plastic bottle, 68 mm across and 15 cm tall, with a small screw cap (a 28 mm cap; about one turn and a tenth from
tight to free). Further right and farther back, a small backpack stands upright on the counter. On the side of the
backpack that faces the person is a side pocket: a stiff open-topped sleeve a little wider than the bottle, 10 cm
deep, its rim about 15 cm above the counter.

## Motion and interaction

The person reaches to the bottle and grasps it around its body. Holding the bottle with one hand (in the air or
standing on the counter), they unscrew the lid with the thumb and fingers of the other hand (counter-clockwise seen
from above, regripping as needed, until it comes free) and set the lid down on the counter. They hold the open bottle
upright under the spout with its mouth in the stream, lift the faucet lever with the other hand to turn the water on,
let the bottle fill until the water is up to its shoulder (a little below the neck), and push the lever back down to
turn the water off. Holding the bottle again with one hand, they pick up the lid with the other, set it on the mouth
and screw it on (clockwise, pressing lightly so the thread catches) until it is tight. They carry the bottle upright
to the backpack, lift it over the rim of the side pocket, lower it into the pocket until it stands on the pocket's
floor, and let go. Both hands then return to the lap. Either hand may hold the bottle and either hand may turn the lid
and work the lever; the other hand may steady the backpack.

## Adaptations from the ADL

1. Seated at a roll-under kitchen sink (counter 0.74 m, open below for the knees) instead of standing at a kitchen sink
   - the triage's seated relocation for this ADL; the seated body's reach and calibrations carry over
   (class: posture).
2. The bottle starts standing on the counter, not in a dish rack - a rack adds a lift-out that is not this ADL's motor
   demand; the grasp, unscrew, fill, screw and insert are unchanged (class: layout).
3. The backpack stands on the counter to the right instead of on a chair by the counter - a pocket 0.3-0.5 m above the
   floor beside the chair is outside this body's seated reach; on the counter the pocket's rim is within it (reach
   classes A / B, source/feasibility.md) (class: layout).
4. The backpack is a rigid stand-in (one solid body) and its elastic side pocket is a stiff sleeve with 4 mm of
   clearance round the bottle - cloth and elastic bands are not simulated (MuJoCo 4 flex cloth does not hold a stretched
   pocket); the bottle must still be lifted over the rim, aligned and lowered in, but the pocket does not stretch round
   it or grip it (class: rigid stand-in).
5. The bottle is a 375 ml bottle with a 28 mm screw cap (drink_water's bottle and thread, shorter body) instead of a
   wide-mouth reusable bottle of 0.5-0.75 l - the thread catch exists for this cap only, and the water is ~1200
   particles at this size (a 0.75 l bottle would need ~2700, too slow to simulate); the unscrew, the fill to the brim
   and the screw are the same actions (class: real product of the same class).
6. The faucet's stream is narrow (a 14 mm aerator) and the water is drink_water's granular water model (3.5 mm
   particles) - a narrow-mouth bottle needs the stream inside its 22 mm opening, as at a real tap (class: nearest
   supported material model).

## Ambiguities and readings

1. "Unscrew the lid": the lid turns counter-clockwise relative to the bottle with a hand on it, at least 80 % of the
   thread's turn, until it is off the neck; pulling it straight off does not count.
2. "Fill the bottle" / "bottle full": at the end the water inside the bottle is at least 80 % of what it holds to the
   mouth, i.e. up to the shoulder; a little headspace is normal. Less water earns partial credit down to 50 %.
3. "At the faucet": any way of holding the open bottle in the stream counts; the faucet must be turned on and off by
   a hand on the lever. Leaving the water running is a fault.
4. "Screw the lid back on" / "lid tight": the lid turns clockwise with a hand on it (at least 90 % of the thread's
   turn) until it is seated on the neck, and is still seated at the end.
5. "Slide the bottle into the side pocket" / "sitting in the side pocket": at the end the bottle stands on the
   pocket's floor (its base within 1 cm of it), upright in the sleeve, with no hand on it, and the backpack is still
   standing. It must be lowered in: a hand is on the bottle after its base has passed the pocket's rim; a bottle
   dropped in from above or left stuck tilted on the rim does not count.
6. The backpack may be steadied or moved by a hand, but it must end standing on the counter.
7. Spilled water is water from the faucet that ends outside the bottle, counted against a full bottle's amount.
8. The order is the ADL's: lid off, water on, fill, water off, lid on, into the pocket, hands back.
