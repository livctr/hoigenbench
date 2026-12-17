## Scene

A person sits on a chair at a bathroom sink with open space below it, so their knees fit under the counter; their
hands rest on their lap under the counter. The sink bowl is right in front of them. Standing on the floor of the sink
bowl is an empty round plastic wash basin, about 22 cm across and 10 cm deep (it holds about 2.8 L to the brim), placed
under the faucet's spout.

Behind the sink bowl, on the counter, is a two-handle faucet: the spout in the middle reaches out over the basin, the
HOT handle (red) is on the left and the COLD handle (blue) on the right, 10 cm apart. Each handle is a short lever on a
post. Both are closed: each lever points straight toward the person. A lever opens by swinging its free end outward,
the hot one to the left and the cold one to the right, through up to a quarter turn; the farther it is turned, the
more water that side gives, and it stays where it is left. The hot supply is 49 C and the cold supply 15 C; the water
from the spout is the mix of the two, so opening both equally gives water of about 32 C, and opening the hot further
than the cold makes it warmer.

## Motion and interaction

The person reaches out with both hands at the same time, the left hand to the hot lever and the right hand to the cold
lever, and takes hold of each lever near its end: the thumb and fingers pinch it, or the fingers curl around it, or
the fingers rest against its inner side. Then they turn both levers open together, in a mirror-symmetric movement
(the left hand swings the hot lever out to the left while the right hand swings the cold lever out to the right), so
warm, mixed water runs from the spout into the basin. They may open the hot lever a little further than the cold one
to make the water warmer.

While the basin fills they watch the water level; the hands may stay on the levers or let go and wait. When the
basin is about two-thirds full (about 1.9 L), they turn both levers back until each points toward them again and the
water stops, both together or one right after the other. They let go and bring both hands back to the lap. The basin
stays where it stands in the sink bowl, and no water runs over its rim or misses it.

## Adaptations from the ADL

1. **Seated at a roll-under sink** instead of standing at a bathroom sink - the benchmark body acts seated here, and
   the ADL's motor demand (a simultaneous two-handed turn at a sink, then monitoring) is the same; a roll-under sink is
   a real accessible fixture (as in pet_water_bowl and kettle_fill). (class: posture)
2. **A shallow sink bowl at the front of the counter, the faucet 0.33 m from the front edge** - with the faucet at a
   standard 0.40 m the levers were about 0.75 m from the shoulder, out of seated reach; the shallow wall-hung
   lavatory layout brings the lever ends to 0.27 m from the edge, which the seated reach check accepts (source/
   feasibility.md section 1). (class: layout)
3. **A small wash basin (2.85 L to the brim) and the water as 8 mm particles** - a typical 5-7 L wash basin at 2/3
   full would need ~3000 of the usual 6 mm particles; this basin at the small end of the class, with the
   particle water at 8 mm (its volume per particle calibrated in this basin, 3.46 mL), needs ~550 for 2/3 and 900 in
   the faucet's supply, so overfilling stays possible. (class: stand-in / material)
4. **Temperature is a computed label** - the simulator has no heat. The mixing faucet (2026-11-15)
   gives each water particle the flow-weighted mean of the two supply temperatures at the moment it
   leaves the spout; "warm" is judged from the labels of the water in the basin. The levers' angles, which set the
   labels, are what the person controls and sees. (class: material)
5. **Nothing gets wet** - wetness, splashing on the skin and the water's warmth on the hands are not simulated and are
   not scored; only where the water particles end up is. (class: material)

## Ambiguities and readings

1. **"Grasp the hot and cold handles at the same time"**: the two hands are on the two levers at the same time (one
   hand on each, together for at least 0.2 s) when the opening turn starts. Any hand contact that turns a lever counts
   as taking hold of it: a pinch, a curled grip, or the fingers pushing its side (people commonly do all three with
   small levers). This is a manner item (C2); the turn itself counts whenever the body turns the lever.
2. **"hot (left) and cold (right)"**: the left hand turns the hot lever and the right hand the cold one, as the levers'
   sides suggest. Scored as a manner item (C1); crossing the hands still fills the basin (AUTHORING 14.1).
3. **"turn both open together"**: both levers pass the opening angle within 0.5 s of each other for full credit, none
   at 2 s or more apart (M5). One hand opening both levers one after the other is not "together".
4. **"open"**: a lever turned more than 7 degrees from closed (2 degrees past the 5 degree dead band in which no water
   flows). How far to open each lever is the person's choice.
5. **"warm, mixed water"**: the volume-weighted mean temperature label of the water in the basin at the end is 30-43 C
   for full credit (43 C: the usual maximum for hand-washing water; equal opening gives 32 C), none at 24 C or 47 C.
   Hot alone (49 C) or cold alone (15 C) is not warm, mixed water.
6. **"about 2/3 full"**: the water in the basin at the end is 55-78 % of the brim volume for full credit (2/3 = 67 %),
   none below 40 % or above 95 %. The volume is the number of water particles in the basin times their calibrated
   volume.
7. **"turn both handles closed"**: each lever is turned back to 5 degrees or less (no flow) by the body after the water
   has reached the basin, and is still closed at the end. The two may close together or one after the other (the ADL
   asks "together" only for the opening).
8. **"no overflow"**: the water that left the spout and ends anywhere but in the basin (over the rim, or missing it)
   is at most 3 % of the 2/3 amount for full credit, none at 15 %. The 2/3 amount is fixed, so leaving the water running
   cannot shrink the share.
9. **"When the basin is about 2/3 full"** (monitoring): the rubric does not judge gaze; closing the levers at the right
   moment shows in the fill band (reading 6).
10. **The basin**: it is already under the spout and need not be moved; touching or steadying it is allowed, but it
    should end within 2 cm of where it stood (C5).
11. **The end**: both hands come back to where they started, on the lap (M6).
