# Measure a cup of rice into a pot (ADL-051)

## Scene
You sit on a chair at a table (0.74 m high), hands resting on your thighs under the table. Just left of the middle of the
table, about 14 cm in from its edge, stands a closed, shallow rice box (16 x 14 cm, 11 cm tall) with a lid hinged along
its back edge and a small lip at its front for the fingers. Inside, a bed of rice about 5.5 cm deep (v5: about 9.3 cm, 1.2 cm under the rim) fills the canister, and a 1-cup stainless
measuring cup (about 8.6 cm across, 4.8 cm deep, with a flat handle) rests on the rice in the back-left corner, its
handle pointing toward your right hand. To your right, a cooktop slab lies on the table; an empty 2-quart saucepan
stands on its front-left burner, its long handle to the right.

## Motion and interaction
1. Lift the canister's lid by its front lip until it stands open (it opens to about upright and stays where you leave
   it). v4 (adaptation 6): the lid is already open at the start; this step is skipped.
2. Take the measuring cup (v2: a handle-less rice-cooker style cup, held around its body) and scoop rice: push the cup's rim into the rice and drag it through the bed
   until the cup is full and heaped.
3. Level the cup: holding it upright over the canister, sweep the heap off along the cup's rim (with a finger or the
   edge of the other hand), so the rice is flush with the rim and the excess falls back into the canister.
4. Carry the level cup to the pot and pour all of it into the pot.
5. Put the empty cup back into the canister (it may rest on the rice), let go, close the lid, and return both hands to
   your lap. v5 (adaptation 7): the bin is full, so the empty cup goes back on the table beside it (back into
   the canister also counts).

Either hand may do each step. Move smoothly, at a person's pace (about 15-20 s).

## Adaptations from the ADL
1. Seated at a table instead of standing at a kitchen counter: the canister stands just left of the middle of the table,
   14 cm in from its edge, and is a shallow box (11 cm tall), so that a seated person's hand can reach the cup lying
   inside it (reach check, source/feasibility.md section 1), and the pot stands on a cooktop slab on the table (triage: seated variant,
   "stovetop pot on the table") (class: posture).
2. The rice is a set of rigid frictional spheres 10 mm across (each stands for about 1 mL of rice; a level cup holds
   about 220 of them), not 7 x 2 mm grains: the solver can afford about 1000 frictional particles at 17-40 ms a step
   (measured in rigs). The scoop, the level and the pour keep their real physics: the cup is
   pushed through a frictional granular bed, the heap is swept off by contact, and the rice pours by gravity (class:
   nearest supported material model).
3. "A level cup" is read as a particle count within 10 % of the count a struck-off cup holds in this simulation (the
   strike-off rig, source/feasibility.md section 2), since a 10 mm surface layer is about 8 % of the cup (class:
   material).
4. The canister holds about 4 cups (1000 particles), enough for a 5.5 cm bed under the cup, not a full bag of rice
   (class: layout, cost).
5. The measuring cup starts resting on top of the rice, not buried in it (class: start pose). v2 (2026-12-04):
   the cup is a HANDLE-LESS 1-cup measure (the rice-cooker style cup sold with rice cookers and rice bins, held around
   its body) standing upright on the table in front of the bin's right end; the bin is longer (0.25 m, 1590
   particles, the same ~5.5 cm bed) so the hand that holds the cup can drag it through the rice; 150 s episode.
   Class: object variant, start pose, size, episode length. The activity and its end state are unchanged.
   v3 (2026-12-04): the handle-less cup is TALLER and NARROWER at the same 237 mL to the rim
   (7.0-7.4 cm across, 6.5 cm tall, rice-cooker cup proportions: about as tall as it is wide), so a hand can wrap it
   with the fingers around its body (the 8.6 x 4.8 cm cup only allowed a fingertip hold). The bin stands 8 cm nearer
   (its front 6 cm from the table edge, so the left hand reaches the lid's lip and top edge), the cup stands to its right,
   and the cooktop with the pot is 9 cm further right. Class: object variant, layout.
6. v4 (2026-12-04): the canister's lid starts OPEN at 88 deg, about upright (held there by its friction
   hinge): the person finds the rice bin open. Opening it is not part of the goal (a level cup in the pot and the
   canister closed at the end), so that sub-step is dropped; closing it at the end is kept. Class: start pose, dropped
   non-goal sub-step. Rubric: when the lid starts >= 60 deg open, E2 marks the first hand contact with the cup or the canister; X1 (lid opened, 4) is
   removed and its 4 points go to X7 (the canister closed).
7. v5 (2026-12-04): the bin is FULL, as a rice bin normally is after a bag is poured in: 2800
   rice stand-ins (2.1 kg, about a 5 lb bag), the bed top about 1.2 cm under the rim (was ~5 cm, 1590). The held cup's
   mouth then reaches into the rice while the hand stays near the rim. A cup standing on a full bed would stick out
   above the rim and keep the lid from closing, so the empty cup is put back on the table (where it started); returning
   it into the canister still counts. Class: object fill level, return spot.

## Ambiguities and readings
1. **"Open the canister lid"**: the lid's angle passes 60 deg with the body on the lid in the second before. Any body
   part may lift it. v4: the lid starts open (adaptation 6), so this reading applies only to a scene that starts closed.
2. **"scoop a full cup of rice"**: the held cup holds at least 60 % of a level cup (the scoop step); being full is
   judged at the leveling.
3. **"level it against the rim"**: the rim is the measuring cup's rim. The cup counts as level when, held upright
   (within 15 deg), it holds 85-115 % of a level cup with at most 4 rice particles sticking out above the rim, for half
   a second. How the heap is removed (a finger, the edge of the hand, scraping the cup against the canister's edge,
   shaking) is free.
4. **"pour it into the pot"**: a pour is the held cup tilted at least 45 deg while rice enters the pot; rice that
   reaches the pot any other way does not count.
5. **"one level cup of rice in the pot"**: at the end the pot holds a level cup's count within 10 % (full credit),
   with partial credit down to 35 % off. A second scoop that overfills the pot loses credit the same way.
6. **"return the cup"**: the cup rests inside the canister (anywhere, on the rice or tilted), still and let go; v5: or upright on the
   table with its base back at its start height (within 1.5 cm).
7. **"close the lid"**: the lid is brought down by the body to within 3 deg of closed, and then lies closed, let go,
   for half a second; it must still be closed at the end. The canister counts as closed only if it was opened first.
8. **Which hand**: either hand for every step (the ADL names none); the cup may change hands.
9. **Spilled rice**: rice that ends outside the canister, the cup and the pot (on the table, the cooktop or the floor)
   is scored as spill; rice falling back into the canister while leveling is not spill.

## v7 adaptations (2026-12-10)
8. The 1-cup measure is the catalog bowl-shaped cup WITH a bar handle (0.12 m, a common measuring-cup handle length), standing upright at
   the table's front edge right of the bin with its handle over the edge (yaw -45), so the hand closes around the handle in a power
   grip (fist) the way people hold a measuring cup. The bin is back to 0.25 x 0.137 m (front-face middle (-0.02, 0.06)) and holds
   2300 rice stand-ins, the rice about 3.3 cm under the rim (a bin in use; a brim-full bin spills over its rim when a cup is pushed
   through it). The empty cup goes back on the table edge. Class: object variant, layout, fill level, return spot.
9. The lid is on a friction lid stay that holds it at 68 deg open (its open stop), as 0-70 deg free-stop torque / friction lid stays
   do (Sugatsune S-52T15 0-70 deg; McMaster-Carr friction lid supports 0-70 deg). An upright lid (95 deg) cannot be reached from
   behind by a seated person's free hand (measured). The lid still starts open (> 60 deg) and must be closed by the
   body at the end. Class: object variant (hinge hardware). The episode is 60 s (was 150 s; the whole chain takes ~45 s). Class: episode length.
10. Rubric: "the cup taken" counts a grasp whose opposer is the thumb OR the palm (a fist on the handle has the palm opposing the
   fingers); a palm pressed on the cup from one side without the fingers closing still does not count (fake cup_palm_press).
