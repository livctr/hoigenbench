## Scene

A person sits at a table with both hands resting on their lap under the table.

- **Pill cutter.** A small closed pill cutter lies flat on the table in front of the person, a little left of the
  midline. It is a plastic box with a lid hinged along its left end; the lid's free end points to the right. Inside,
  under the lid, the base has a V-shaped guide that holds a pill under a blade fixed to the underside of the lid.
- **Pill.** One round tablet, 10 mm across and 4 mm thick (a real scored tablet of that size), lies flat on the table to the right of the cutter. A score
  line (a V-shaped groove) runs across its top face; it points away from the person.

## Motion and interaction

1. The person lifts the right hand from the lap and opens the cutter: they lift the lid's free end with a finger or
   between the thumb and a finger and swing the lid open, over to the left, until it stays open.
2. The right hand picks the pill up off the table with a tip pinch (thumb and index fingertip), lifts it, and sets it
   down flat in the cutter's V-shaped guide, score line up and lined up with the blade, pushed into the point of the V.
   The fingers then let go.
3. The right hand closes the lid onto the pill and presses its free end down firmly with the thumb or the fingers until
   the pill splits and the lid closes. The left hand may hold the cutter's base steady on the table.
4. Both halves stay inside the cutter. Both hands release the cutter and return to their original positions on the
   lap.

## Adaptations from the ADL

1. **Shortened** (2026-11-14): the pill starts on the table. Unscrewing the pill bottle,
   shaking out one pill and recapping it are left out: the unscrew and recap duplicate drink_water's cap skills, and
   shaking out exactly one pill is chaotic (class: shortened).
2. **The halves stay hinged** (2026-11-14): the tablet is two halves joined at the score line by one
   joint that resists up to the tablet's dividing strength (46 N of blade force, scaled from Okada et al. 2016) and then
   gives way. The halves fold apart but never separate; the simulator cannot fracture material (class: material).
3. **Seated at the table** instead of standing at the kitchen counter, so the seated body's calibrations carry over
   (class: posture).
4. **Finer simulation step.** The light tablet (0.2 g) carries the blade force only with a finer simulation step
   (0.25 ms) and a fully converged contact solver, set for this task alone (class: numerics).
5. **A larger tablet** (v3, 2026-12-04): a real scored tablet 10.1 mm across and 4.1 mm thick (Naftopidil OD 75 mg,
   375 mg) instead of the 8 x 3 mm one, which the hand cannot tip-pinch off the table. Its dividing strength (46 N of
   blade force) is inferred from Okada's tablet by the fracture area, so the press on the lid is firmer (class: object).

## Ambiguities and readings

1. **Which hand**: the right hand opens the cutter, places the pill and presses the lid; the left may steady the
   cutter's base (the scene puts the pill on the right).
2. **"Open the cutter"**: the lid swung open to at least 60 degrees, by a hand lifting it.
3. **The grasp on the pill**: any pinch in which the thumb opposes at least one fingertip.
4. **"Place the pill in the V-slot"**: the pill lies flat on the cutter's base, score up, its score line within 20
   degrees of the blade and within 1 mm of the blade's line, inside the V, and the fingers have let go.
5. **"Close the cutter firmly to split it"**: the lid is closed by a hand on the lid (not on the pill), and the pill
   splits under the blade. Full credit for a press up to 40 N on the lid (the cutter needs about 22-33 N).
6. **"Split into two halves inside the cutter"**: the score joint has given way under the blade, and at the end both
   halves lie in the cutter.
7. **"Original position"**: each wrist's starting pose on the lap, as in drink_water.
