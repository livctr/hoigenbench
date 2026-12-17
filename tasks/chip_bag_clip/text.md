## Scene

A person is seated at a table, hands resting on their lap underneath the table. An opened bag of potato chips (a
family-size foil bag about 20 cm wide and 33 cm long, its top seal torn off, nearly empty) lies flat on its back on the
table in front of them, its open top toward the person and hanging about 9 cm over the table's front edge (it drapes
down in front of the edge; task v5, 9 cm from task v6), and its bottom away from the person. A plastic spring chip clip (about 11 cm long and 8 cm wide, with long levers and a light spring: about 4-5 N on the
levers opens it; task v7) lies flat on the table to the left of the bag at the table's front edge, its
jaws closed and pointing away from the person, its two levers toward the person and sticking out over the edge (task v6).
The clip's spring holds the jaws shut; squeezing the two levers together opens them.

## Motion and interaction

The person lifts the right hand from under the table and lays it flat on the middle of the bag, then presses the bag
flat while sliding the hand toward the open top, squeezing the air out of the bag. The right hand then takes the top edge of
the bag where it hangs over the edge between thumb and index finger, lifts it up and folds it over onto the front of
the bag (a roll of at least one fold; a second fold the same way is fine), and keeps holding the folded top edge
slightly up. The left hand picks up the clip with the thumb under the lower lever and the fingers on the upper lever,
squeezes the levers together so the jaws open, and slides the open jaws over the folded top from the side, one jaw
under the fold and one above it, then lets the levers go: the jaws spring shut on the fold. (task v7: one hand folds
and holds, the other clips.) Both hands let go of the bag and the clip and return to the
lap. The bag stays rolled and the clip holds the roll shut on its own.

## Adaptations from the ADL

1. **The physics gap: a film with no stiffness and no air** (class: material). The planned bag is MuJoCo 4.0.1's only
   thin sheet that runs next to the body's solver: a 2D flex whose edges cannot stretch, with no bending stiffness and
   no crease memory. A real chip-bag laminate is stiff, holds its folds and springs back when let go; this film lies
   wherever it is put, so a roll stays rolled by itself (easier than the real bag) and the clip is not fighting a
   springy roll. Nothing models air: the bag lies flat by its own weight, so "squeeze the air out" is scored as the
   pressing sweep toward the opening, not as air leaving the bag. The film also has no thickness stiffness (a clamp would
   squeeze its light vertices out), so the clip's jaws stop at the real thickness of the rolled film: a 0.24 mm gap at
   the roll line, six layers of the 40 um laminate. The clip still closes by its spring and holds by pressing the film.
2. **Seated at the dining table** (class: posture / layout). Task v5: the open top hangs over the table's
   front edge, where it can be pinched (the simulated film cannot be lifted off the table top by a pad). The ADL's kitchen counter is replaced by drink_water's
   0.74 m table and chair (triage seated variant "yes"), so the seated body, its reach and the calibrations carry over.
3. **A nearly empty bag** (class: stand-in). The chips are not modelled (no granular contents in the film); the bag is
   the empty film of a Lay's 8 oz bag (about 4.5 g).
4. **"Roll" as two flat folds** (class: material). The planned mesh has vertices 1.5 cm apart along the bag, so the top
   is rolled as two folds at least 1.5 cm wide in the same direction (the common way of rolling a chip bag down twice);
   a tight cylindrical roll needs a finer mesh near the top (pending, feasibility.md).
5. **The rolled end is held up for the clip** (class: layout). Lying flat on the table, the roll cannot be clamped from
   above alone; the right hand keeps the folded top edge lifted so the lower jaw can slide under it, as people do on a
   counter (task v7: the folding hand holds, the other hand clips).

## Ambiguities and readings

1. **"Squeeze the air out"**: the hand presses the bag (at least 2 N; read on the film and on the table under the
   film, since the simulated film passes most of a real press to the table) and slides toward the open top over at least a
   quarter of the bag's length, measured along the bag (pushing the whole bag across the table does not count). The
   bag's panels must lie flat (within 5 mm) at that moment; with no air modelled they always do.
2. **"Roll the top down"** (task v5; was "twice"): the top is folded over onto the bag at least
   once: the top band turns through at least 150 degrees, a line through the roll crosses at least 4 layers of film
   (front and back panels, two passes; task v8: each lengthwise strip of the film is probed through its
   own fold, so a crease that runs a little skewed across the bag counts), the bag is at least 3 cm shorter than its
   flat length, the open top lies on the bag (not hanging over the table edge or tucked under the table top, and not
   held up more than 2 cm above it), and the bag still lies on the table (v8). A crumpled or pleated top does not count
   (its folds cancel), nor does a flap that only hangs or stands up. The roll must be made by the hands (a hand on the
   top band as it forms).
3. **Which hands roll**: both hands (the text's way, full credit); one hand alone earns half of that item. The outcome
   items do not depend on it.
4. **"Open the clip"**: the jaws open at least 0.23 rad (13 degrees: an 8 mm gap at the roll line, enough for a 6 mm
   roll) while a hand is on its moving lever. Squeezing the levers between thumb and a finger earns the full manner
   item; opening it by pressing the upper lever while the clip lies on the table earns half.
5. **"Clamp it over the rolled top"**: after the roll is made and the clip opened, at least 4 vertices of the bag's
   top band lie between the jaws, the jaws press the film (at least 1 N between the clip and the film: not closed on
   nothing, not just resting on it), the jaws are not held open (below 0.23 rad) and no hand touches the clip, for 0.5 s.
6. **"Clip holding firmly"**: rolled and clamped with no hand on the bag or the clip for at least 2 s; at the end the
   bag is still rolled, clamped and lying on the table.
7. **"Return to the lap"**: each wrist ends within 5 cm and 30 degrees of where it started.
8. **Force**: the bag is pressed gently (full credit up to 30 N of hand force, none at 60 N: chips would crush).
