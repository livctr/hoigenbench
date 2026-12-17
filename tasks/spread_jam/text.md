## Scene

A person is seated at a table, hands resting on their lap underneath it. In front of them is a dinner plate with a
slice of white sandwich bread lying on it. To the left of the plate, near the table's front edge, stands a tall 12 oz glass
jar of jam, about half full, with its 58 mm metal lug lid on (put back on loosely after its last use). To the right stands a small utensil drawer unit, closed; a butter knife lies inside the drawer, its
blade pointing to the right. The drawer opens by pulling its bar handle toward the person.

## Motion and interaction

The right hand reaches to the drawer, grasps the bar handle and pulls the drawer open, then picks the butter knife up
by its handle and lays it on the plate's rim (or keeps holding it). The left hand grasps the jar round its body, lifts
it a little off the table and holds it steady while the right hand unscrews the lid, about a quarter turn (a twist-off lug lid),
lifts it off and sets it down on the table, top side down; the left hand then sets the jar back down on the table. The right hand picks up the knife by its handle (index finger along the top
of the handle), dips the blade into the jar and scoops up some jam on its tip, lifts it out, and spreads the jam
across the top of the bread with several back-and-forth strokes, the left hand steadying the bread or the plate if
needed, until the jam covers most of the bread's top surface. The bread stays on the plate. The right hand lays the
knife on the plate's rim, and both hands return to the lap.

## Adaptations from the ADL

1. **A desktop drawer unit on the table instead of a drawer below the counter** (class: layout), as in
   utensils_in_drawer: the seated body cannot reach under the table top, and the drawer's slide and pull are real
   (the drawer fixture, 6 N to start opening).
2. **The jam and the jar's thread** (class: material; v2). MuJoCo has no viscoplastic paste. The jam is a computed
   volume (hoigenbench/sim/objects/k8_paste.py, the jar `k8_jam_film_jar`), 1.35 g/mL, filling the half-used jar: where
   the knife's blade dips into it, the blade lifts a load of jam (limited by the jam's yield stress), and while the loaded
   blade touches the bread and slides over it, the load is laid on the bread as a thin film; jam beyond what the blade
   can carry spills and is counted. The jam pushes nothing and its volume is conserved. Particle jam could not be
   smeared (8 mm grains reached 24 % coverage at best). The jar is a hollow glass jar whose lid turns on the generic
   screw thread (a quarter turn, standing in for a twist-off lug closure; v4). The rubric reads the lid's pose
   (`jar_lid`) and the jam's logged state (the load on the blade, the film on the bread, the spilled jam).
3. **The bread slice is a light rigid slab** (class: stand-in): spreading needs a flat top to cover; the crumb's
   softness (and tearing under a hard knife) is not modelled. A peak-force cap on the bread stands in for "do not tear
   the bread".

4. **Jar place and a loose lid** (class: layout / material; v3): the jar stands front-left of the
   plate, within the right hand's reach for a fingertip grip on the lid; the lid was put back on by hand, loosely (it
   breaks free at about 0.8 N m, below the 2.9-5.5 N m of a vacuum-sealed new jar).
5. **The jar held up while the lid is turned, and a 58 mm lid** (class: layout / object variant; v5):
   the left hand lifts the jar a little and holds it in the air (held on the table, the squeeze rocked it on its base
   rim); the lid is a 58 mm lug cap (sold for jam jars) instead of a 70 mm one, so the fingertips of one hand span it, and it
   breaks free at about 0.66 N m (the same loose fraction of the smaller cap's torque).

## Ambiguities and readings

1. **"Take out the butter knife"**: the knife held in a hand and lifted clear of the drawer (above its rim, off it).
2. **"Unscrew the jam lid"**: the lid off the jar (its centre 2 cm or more above the jar's mouth or set down off the
   jar), turned off by a hand while the other hand holds the jar (manner item). Where the lid is put is free.
3. **"Scoop jam with the knife"**: at least 1.07 mL of jam (about 1.4 g, estimate) on the blade, lifted out of the
   jar.
4. **"Spread it across the bread"**: the share of the bread's top area holding a jam film at least as thick as a thin
   layer. "Most of the top surface" = at least 60 % of the area at the end (full credit; 0 at 30 %). The jam must have
   come from the jar on the knife (E5 before coverage counts).
5. **Strokes**: at least 4 strokes of the blade across the bread (blade-bread contact moving >= 2 cm each way); fewer
   strokes lose a manner item only.
6. **"Bread stays on the plate"**: at the end the bread's centre is within the plate's well and it rests on the
   plate; during the spreading it moves at most 2 cm.
7. **Which hand**: the right hand opens the drawer, unscrews and spreads; the left steadies the jar (and the bread).
   Doing it the other way round costs manner items only.
8. **"Return to the lap"**: both wrists end within 5 cm and 30 degrees of where they started; the knife may be left on
   the plate or the table, not in a hand.

6. **A taller jam jar** (class: object variant; v6): a 12 oz Paragon jar (62 mm across, 151 mm tall with its 58 mm
   lug lid) instead of the 88 mm half-pint one, about half full, so the left hand holds the jar body well below the lid and the right
   hand's fingertips on the lid do not run into it.
7. **A shallower, narrower utensil drawer nearer the right hand** (class: layout / object variant; v7): the drawer
   unit is 13 cm tall and 32 cm wide (a cutlery drawer of a 30 cm kitchen base cabinet; low drawers are 10-15 cm deep), its front 6 cm nearer
   and 7 cm further left than before (0.20 x 0.42 m), clear of the plate; the knife still lies 16 cm behind the drawer's front. Reaching into
   the 20 cm box and lifting the knife over its top needed the right shoulder shrugged (clavicle up 29-35 degrees) for 9 s. Once the knife is
   out, the right hand pushes the drawer shut by its handle (as people do; not scored).
8. **A lower drawer unit** (class: object variant; v8): the utensil drawer is 9 cm tall instead of 13 cm (a desktop
   organizer drawer, about 4.5 cm deep inside, like a cutlery tray); the drawer floor and the knife are where they were. Over the 13 cm front
   the forearm had to stay at shoulder height while the hand pinched the knife from above; over the 9 cm front the elbow stays low.
