## Scene

A person is seated at a kitchen sink built at table height, open underneath for the knees, hands resting on their lap
under the counter. A dirty ceramic mug stands upright on the counter in front of the basin, a little left of the middle, its handle
toward the back right (v11, adaptation 8). Behind the basin is a single-lever faucet: the lever points toward the person and lifting it
runs water from the spout over the middle of the basin; pushing it down stops the water. On the counter to the right of
the basin a sponge dish wand (a soft sponge head on a straight handle) stands head down in a small caddy cup with a flared mouth, its
handle straight up, and, farther back, stands a bottle of dish soap with a flip cap, closed. On the counter to the left of the basin stands a dish rack.

## Motion and interaction

The right hand reaches to the faucet and lifts the lever to run the water. The right hand takes the sponge wand by its handle out of its caddy
and holds its head under the running water to wet it, then stands it back in the caddy. The right hand picks up the
soap bottle, flips the cap open with the thumb, turns the bottle over the sponge head and squeezes a little soap onto it,
turns it back up, presses the cap closed and sets the bottle down. The left hand takes hold of the mug on the counter
(around its body, by its rim or by its handle) and steadies it there, or holds it over the basin (v10); the right hand takes the sponge wand and scrubs the mug inside and
out with short back-and-forth strokes, the left hand turning the mug as needed. Holding the mug under the running water,
the hands rinse it inside and out, and the left hand tips it over to empty it. The right hand stands the sponge back in
its caddy and pushes the faucet lever down to stop the water. The left hand sets the mug upside down on the dish rack
and lets go. Both hands return to the lap.

## Adaptations from the ADL

1. **Seated at a roll-under sink** (class: posture). The ADL is done standing at a kitchen sink; this is the seated
   relocation (tasks/adl_triage.csv seated_variant, ADL-012): the kit's roll-under sink, soap and sponge on the counter beside the
   basin, the rack on the left.
2. **Pending physics: the water and the soap** (class: material). The running water needs a faucet particle emitter
   (a new plant mechanism) and the soap a squeeze emitter; neither exists. The task is
   written against them: "wet", "soaped" and "rinsed" are scored from the geometry of the stream (an object
   under the outlet while the lever is open) and the bottle's pose and squeeze. Since task v2 the water emitter is built
   (e6_faucet_drain), so "wet" and "rinsed" also need the water running and touching the sponge / the mug.
   "Clean" has
   no physical signal at all: it is scored as scrub coverage (the sponge pressed by a hand over the mug's inside and
   outside surfaces). A sponge does not hold water here (no absorption).
3. **The sponge is a coarse soft solid** (class: material): a 3D flex (8-node trilinear field, 60 N halves its
   thickness), dry here; it conforms to the mug as a whole, not under each fingertip.
4. **The soap bottle is rigid with a hinged flip cap** (class: stand-in): the squeeze is the hand's force on the
   bottle body; the body does not deform.
5. **The rack is a simple raised tray** (class: stand-in) instead of a wire drainer with pegs.
6. **The sponge stands in a caddy** (class: setup): instead of lying flat on the counter, the sponge stands on
   its long edge in a counter sponge caddy, so the hand pinches it across its thickness from above. The coarse sponge
   (adaptation 3) cannot dent under a fingertip, so lying flat it offers no pinch across its thickness, and a pinch
   across its width collapses the pinched end (source/feasibility.md "Rig: sponge caddy"). The functional goal and the
   motor demand (pick the sponge, wet it, soap it, scrub, put it back) are unchanged.
   The caddy's slot runs left-right (v4), so the sponge's faces look toward and away from the
   person and a pronated hand pinches it from above (thumb on the near face). Since v5 the
   slot is 34 mm wide with 32 mm walls (a holder sized for ordinary 25-40 mm sponges), so the sponge can be stood back
   by hand without a 2 mm aim. With the slot running away from the
   person (v3) no pinch reached it clear of the caddy and the counter (plan-time scan).

7. **The sponge is a sponge dish wand** (class: stand-in, v7): a 45 x 70 mm foam sponge head on a rigid 195 mm handle (0.28 m overall, a common shop product), standing head down in a cup caddy; "the sponge" in this text and in the rubric is the wand, and wet / soaped / scrubbed are read on its head. It replaces the sponge block of adaptations 3 and 6 (which no fingertip pinch could hold); the head is rigid with soft contact and does not conform. The goal and the motor demand (take the tool, wet it, soap it, scrub inside and out with a held soft tool, put it back) are unchanged.
   v14: the slanted caddy cup has a flared mouth (80 mm opening over the 50 mm cup), as many utensil
   and brush holders do, so the wand can be stood back without aiming its 45 mm head into the cup to 2.5 mm.
8. **The mug starts on the counter** (class: setup, v9): beside the basin in front of the rack
   (the rack 6 cm further back) instead of on the basin floor, as a used mug is often set down next to the sink. On the
   basin floor the seated left hand's rim pinch reached 28 mm high and never lifted it. Washing, rinsing over
   the basin and racking it upside down are unchanged.
   v11: the mug stands on the counter strip in front of the basin, a little left of the middle
   (was left of the basin in front of the rack): there both hands reach it, the left steadying it and the right scrubbing
   with the wand (the right hand's wand was 49 mm out of reach at the old spot).

## Ambiguities and readings

1. **"Run water" / "turn off the faucet"**: the lever lifted at least 15 degrees by a hand / pushed back to at most
   3 degrees by a hand and left there; the faucet must be off at the end.
2. **"Wet the sponge"**: the sponge's centre under the outlet (within 4 cm of the stream's axis, 3-25 cm below the
   outlet) for at least 1 s while the water runs, the water touching it.
3. **"Squeeze soap onto it"**: the cap open (at least 60 degrees), the bottle turned over (its axis more than 120
   degrees from up) with the nozzle within 6 cm above the sponge, and a hand squeezing the body with at least 10 N for
   0.3 s. The soap cap must be closed at the end (the ADL's success criterion).
4. **"Scrub the mug inside and out"**: a hand presses the sponge on the mug; the inside and outside surfaces are each
   sampled into patches, and a patch counts once a point of the sponge head comes within 10 mm of it (on its side of the wall) while a
   hand holds the wand and the head touches the mug. Scrubbed = at least 60 % of the inside patches and 60 % of the outside patches. Which hand holds the mug
   and which scrubs is free; the text's split (left holds, right scrubs) earns the manner items.
5. **"Rinse it"**: after scrubbing (v12: after the soaped inside scrub; the outside scrub earns its own credit
   but no longer gates the rinse), the mug under the stream for at least 2 s in total while the water runs (and the
   water touching it), then
   tipped over (its axis more than 120 degrees from up) over the basin to empty it.
6. **"Upside down in the dish rack"**: at the end the mug rests on the rack's tray, its opening down (axis more than
   150 degrees from up), still, with no hand on it. The success line names a RINSED mug: the end state counts only after the rinse (v12).
7. **Strokes**: at least 5 back-and-forth strokes of the sponge over the mug; fewer still scrubs, with less manner
   credit.
8. **"Return to the lap"**: both wrists end within 5 cm and 30 degrees of where they started.
9. **"Stands the sponge back in its caddy"** (v14): at the end the wand's tip is down in the caddy cup (within the
   cup's inner width and no more than 25 mm above its floor, in the cup's own slanted frame), released and still. A wand let
   go on the rim that tips out, or left in the basin, is not stood back.
