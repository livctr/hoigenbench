## Scene

A person is seated at a table, hands resting on their lap underneath it. On the table in front of them stands a
small hooded cat-litter box; its entry, in the middle of the front wall, is closed by a flap hinged at the top that
falls shut by its own weight. Inside, the floor is covered with clumping litter, and three clumps lie in it. To the
right of the box a slotted litter scoop lies on its mat, its handle pointing to the right. To the left stands a small
bag-holder rack with a plastic waste bag (a bread-bag style lip bag) on it, its rim folded over the rack's two arms so
the bag stands open. A spring bag clip lies on the table in front of the rack.

## Motion and interaction

The left hand lifts the entry flap and holds it up. The right hand picks up the scoop by its handle, passes it through
the entry and scoops up a clump from below; it shakes the scoop gently so the loose litter falls back through the
slots while the clump stays in the scoop, and lifts the scoop out through the entry. The left hand lets the flap fall
shut; the right hand tips the clump from the scoop into the bag on the rack. The person repeats this until all three
clumps are in the bag, lifting the flap again each time. The right hand puts the scoop back on its mat. Both hands lift
the bag off the rack by its rim and gather its open end; the left hand holds the gathered neck while the right hand
picks up the bag clip, squeezes it open, slides it across the neck and lets it close, so the gathered neck is held
shut by the clip; then both hands let go. Both hands return to the lap. Little litter is spilled outside the box.

## Adaptations from the ADL

1. **Seated, with the box on the table** (class: posture). The ADL is done on the floor; this is the seated relocation
   (tasks/adl_triage.csv seated variant). The triage's seated draft
   dropped the bag and tie; here the bag and its tie are kept (planned film).
   A litter box on a table is not where it lives at home; that is the cost of the seated body.
2. **The litter and the waste bag** (class: material). The litter is a packed bed with one loose layer of frictional
   grains scaled up to 6 mm (real bentonite grains are 0.35-1.7 mm: thousands of times too many particles) with the
   scoop's 10 mm slots: grains pass and the clumps do not, but the real grain-to-slot ratio (~0.1) is not kept. The bag
   is a MuJoCo 4.0.1 film (15 um, 4 g, no film-film contact): a knot needs film self-contact and a knot test, so "tie it
   closed" is done with a spring bag clip on the gathered neck (adaptation 6).
3. **The scoop lies on a mat instead of hanging on a hook** (class: layout): a scoop hanging by a hole in its handle on
   a peg is a start pose that does not yet rest reliably in the sim; "hang the scoop back up" is read as putting it back
   in its place.
4. **A small hooded box** (class: layout): 0.40 x 0.30 x 0.30 m instead of a large box (~0.48 x 0.39 x 0.36 m) so that its
   inside is within the seated reach.
5. **The bag stands open on a bag-holder rack** (class: layout / support): one hand cannot hold this film
   bag open in the sim (feasibility "Rig 9": the film slips out of a pinch, a one-point hold makes a slot-mouthed
   sack); people also fill bags on racks or lined bins. The bag is a lip bag (the back panel runs 3 cm past the front
   panel's edge, as bread and produce bags are made). The left hand no longer holds the bag during the
   pours; the bimanual gather and the closure are kept.
6. **"Tie it closed" is done with a bag clip** (class: tool): the gathered neck is closed by a spring bag
   clip (the chip_bag_clip clip, with gripping ribs across its jaw tips as real bag clips have). Kept:
   the bimanual gather of the neck, one hand holding the neck while the other works the closure, the goal (the bag
   closed, nothing falls out). The clip holds the neck shut over its jaws; it is not a seal (a fold of slack film may stay
   outside the jaw tips).

## Ambiguities and readings

1. **"Lift the hood flap"**: the flap turned at least 45 degrees (either way) by a hand.
2. **"Sift clumps out with the scoop"**: a clump lies in the scoop's bowl (between its walls, on its slots) and the scoop
   is lifted out of the litter; a sift is the loose litter in the scoop draining out through the slots (at least 80 % of
   the grains in the scoop leave it within 2 s while a clump stays), helped by gentle shakes (manner).
3. **"Drop them into a bag"**: each clump ends inside the bag: inside the closed surface of its two panels and its
   mouth (a winding-number test; a clump lying on the film, on the folded rim or on the rack is not inside). The clumps
   must be carried in the scoop (picking a clump with the fingers loses the scoop items).
4. **"Tie the bag"**: the bag's gathered neck clipped closed: at least 4 film vertices between the clip's jaws, from both
   panels (the mouth pinched shut there, not one wall clipped), the jaws pressing the film with at least 1 N and not held
   open, every clump on the bag-bottom side of the jaw line, and no hand on the bag or the clip, for 1 s.
5. **"Clumps removed"**: at the end no clump is in the box; a clump counts as removed once it has been carried in the
   scoop (reading 3).
6. **"Hang the scoop back up"**: the scoop rests on its mat, released.
7. **Spill**: at most 5 % of the litter ends outside the box (0 at 20 %).
8. **Which hand**: the left hand lifts the flap; the right hand works the scoop; the bag stands on the rack, and who holds
   it is not scored: C2 asks that the bag be open while the clumps are tipped in. Other splits keep the
   outcomes and lose manner items.
