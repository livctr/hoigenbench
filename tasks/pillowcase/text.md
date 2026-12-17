## Scene

A person sits at a table (it stands in for the bed). A bare pillow lies flat on the table to the right, and a
pillowcase lies folded in half lengthwise to the left of it, its open end toward the pillow. Both hands rest under the
table edge.

## Motion and interaction

Unfold the pillowcase and open its mouth with both hands. Holding the case open by its open end with one hand, feed
one end of the pillow into it with the other, then work the pillow in (pushing the pillow, or pulling the case over
it) until the case covers the whole pillow and the pillow fills the case's closed corners. Smooth the case flat on top,
let go, and rest both hands again. Either hand may hold the case or feed the pillow.

## Adaptations from the ADL

1. **Seated at a table instead of at the bed; a travel-size pillow and case** (class: posture / real product). Why:
   triage relocation and the validated seated body; a 12 x 16 in pillow with its 14 x 20 in case (common retail
   sizes) fits the seated workspace.
2. **The case starts folded in half lengthwise beside the pillow, its open end toward it** (class: layout). Why: a
   folded case as in the ADL; the orientation keeps the opening within both hands' reach.
3. **PENDING_PHYSICS: the case and the pillow.** The case is a sewn envelope of limp cloth (two panels joined on three
   sides) and the pillow a soft 3D body. MuJoCo 4.0.1 runs flat cloth rectangles next to the body (cloth_graded) and a
   3D trilinear flex under the body's solver, but there is no envelope builder, the cost of a 2D cloth sliding over
   a 3D flex next to the body is not measured, and the pillow's stiffness has no load-deflection rig. Today the table
   and chair build; the case and pillow are planned (`cloth_pillowcase`, `soft_pillow`, logging their vertices) and the
   rubric is written for them. A case pulled tight over the pillow needs a little stretch the inextensible cloth lacks:
   the case is sized 5 cm wider and 10 cm longer than the pillow. (class: material)

## Ambiguities and readings

1. **Which hand**: either hand holds the case open and either feeds the pillow; pushing the pillow in or pulling the
   case onto it both count.
2. **"Open the pillowcase"**: its mouth open, the two layers at the open end at least 8 cm apart on average, with a
   hand on the case.
3. **"Inside the case"**: a part of the pillow lies between the case's two panels and between its closed end and its
   open end; "one end inside" = a fifth of the pillow.
4. **"Covers the whole pillow"**: at least 95 % of the pillow inside. **"Corners filled"**: each closed corner of the
   case within 3 cm of the pillow's corner.
5. **"Smooth it flat"**: the case's top layer lies within 2.5 cm of the pillow's top (no loose bunch) at least once
   after it is left; the cased pillow rests on the table with no hand on it (after the last touch).
6. **End**: both wrists back where they started.
