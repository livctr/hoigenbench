## Scene

A person is seated at a table, hands resting on their lap underneath the table. A small cotton terry towel (a
fingertip towel, about 46 cm long and 28 cm wide) lies crumpled in a loose heap on the table in front of the person,
slightly to the left of the middle. Nothing else is on the table.

## Motion and interaction

The person lifts both hands from underneath the table, reaches towards the towel and picks it up, holding it with both
hands near two of its corners (pinched between the thumb and the fingers, or gathered in the hand). Holding the towel
up, the person lets it hang open and lays it down flat on the table in front of them, a single layer with no folds,
its long side running from left to right. The person then folds the towel in half lengthwise: both hands pinch the two
far corners, lift the far long edge and lay it onto the near long edge, so the edges and corners line up and the
crease runs from left to right. Next the person folds it in thirds: one hand lifts the right end and lays it over the
middle third, then the other hand lifts the left end and lays it over the top, so the towel becomes a neat, flat
rectangle about one sixth of its flat size, about 15 cm by 14 cm. A hand may smooth the folded towel flat with light
pressure. The person lets go of the towel, leaves it folded on the table, and returns both hands to their lap.

## Adaptations from the ADL

1. A fingertip towel (11 x 18 in, 28 x 46 cm) instead of a bath towel (27 x 52 in, 69 x 132 cm) - seated at a table,
   a bath towel's far corners lie about 0.9 m from the shoulders, beyond a seated reach (source/feasibility.md); the
   smaller towel of the same material keeps the whole motor demand: pick up cloth, spread it, grasp corners, fold
   edge to edge, fold in thirds (class: stand-in, same material).
2. Seated at a table instead of standing at a bed - the triage allows the relocation (tasks/adl_triage.csv ADL-017
   "relocate"), the drink_water body and reach calibrations carry over, and the standing body is not validated yet
   (class: posture).
3. The towel starts crumpled on the table, not in a laundry basket on the bed - "take the towel from the basket" is
   shortened to picking the crumpled towel up from the table; the cloth pick-up and spreading are kept (class:
   shortened).
4. The towel is simulated as MuJoCo 4.0.1 edge-equality flex cloth: inextensible, no bending stiffness (the only cloth
   model that runs with the body's solver). Terry stretches little at these loads and drapes easily, so the model
   fits a towel better than a stiff fabric (class: material).

5. (v2, 2026-12-08) The towel starts FLAT on the table, centred in front of the person 3 cm
   nearer than drafted (near hem 3 cm from the table edge), instead of crumpled - the cloth model that can be folded
   (woven shear + cloth-cloth contact) has no crumpled start shape. The pick-up and lay-flat are kept: "laid flat"
   counts only after the towel was picked up (lifted while held), so it must be lifted and laid back flat. Simulated
   at a 1 ms step (woven cloth with self-contact is unstable at 2 ms). Adaptations 3 and 4 above describe the v1 draft.
6. (v3, 2026-12-08) "Laid flat" may be reached while the hands still hold the far edge, as a person
   lays a towel down and keeps holding its far edge before folding it over: the few centimetres of cloth bunched inside
   the pinching fingers (within 3 cm of a finger touching the towel) are not part of the flatness check, and "still" is
   judged on the towel's motion averaged over 0.1 s (a held towel trembles slightly). The rest of the towel must still
   lie as one layer over >= 85 % of its area, within 2 cm of the table, still for 0.5 s.

## Ambiguities and readings

1. **"Lay it flat"** (v2: counted after the pick-up): the towel lies on the table as one layer over at least 85 % of its flat area, every point within
   2 cm of the table top, and still (a person shakes or pulls out the big wrinkles; small ripples are fine).
2. **"Lengthwise"**: the crease runs along the towel's long side, so after the first fold the towel is as long as
   before and half as wide (about 46 x 14 cm). Folding it the other way (23 x 28 cm) is a different fold and does not
   count as the first fold.
3. **"In thirds"**: a letter fold of the long strip into three panels (about 15 x 14 cm, six layers). Which end goes
   first, and whether one hand or both do each third, is free.
4. **"Neat rectangle about 1/6 of its flat size"**: the folded footprint is 1/6 of the flat area within the band
   0.12-0.22 (about 0.7-1.3 x), mostly 4 or more layers thick, its outline at least 85 % of its bounding rectangle,
   and the two long edges of the first fold within 3 cm of each other.
5. **"Leave it on the bed"**: the folded towel stays on the table top, released by both hands, and never touched the
   floor.
6. **Which hands**: both hands spread the towel and do the lengthwise fold (two far corners at once), as people do;
   a one-handed version still earns the outcome items and loses the two-handed manner item only.
7. **Grasp**: a pinch (thumb against the index or middle finger through the cloth) or a gathered handful both count
   as holding the towel; pressing it with the palm or dragging it with one finger does not.
8. **"Returns both hands to their lap"**: each wrist ends within 5 cm and 30 deg of its start.
