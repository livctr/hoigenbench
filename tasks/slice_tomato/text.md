## Scene

A person sits at a dining table (drink_water's table and chair). A cutting board lies in front of them, a ripe tomato
on the table to its left and an 8 in chef's knife to its right, its blade sheathed in a low horizontal knife slot
on the table and its handle sticking out toward them. Both hands rest on the lap.

## Motion and interaction

Take the tomato and set it on the board. Take the knife by its handle. Hold the tomato steady on the board with the
fingertips of the other hand, curled back from the blade, and cut it into about five slices, each cut going all the
way through to the board. Lay the knife on the board and return both hands to the lap. Either hand may cut.

## Adaptations from the ADL

1. **Seated at the dining table** instead of standing at the counter (triage seated variant). Why: the validated body;
   the cutting and steadying are unchanged.
2. **The tomato starts on the table**; the fruit bowl is dropped. Why: no fruit-bowl builder of the right size; the
   take-and-place is kept.
3. **The knife starts in a horizontal knife slot on the table** (task v4): the blade sheathed in a
   low block (20 x 8 x 7 cm, a countertop "knife dock" / horizontal knife block), the handle overhanging its end, free
   about 6 cm above the table. Why: a person takes a knife by its handle without touching the counter; from flat on
   the table this hand's power grip on the 22 mm handle is impossible (knuckles hit the table). The take is kept.
4. **The cut is a fracture model on lattice planes.** The tomato is a lattice of 16 slabs (4.1 mm) bonded by tissue
   ligaments; a ligament fails only where the knife edge's contact pressure exceeds the tissue's strength (skin
   0.50 MPa, flesh 0.18 MPa, sourced). So a cut can only follow a slab plane (the edge is guided into the nearest one
   within about 1.5 mm), and only an edge-first blade cuts. Why: MuJoCo has no material separation; cutting is allowed
   as a stress-driven fracture model (2026-11-21). The motor demand (aim, hold steady, press through) is kept.
5. **"Tomato on the board" allows 3 s** (was 1 s) between the last hand contact and the tomato coming to rest (task
   v4). Why: the lattice tomato's soft bonds ring for about 2 s after a gentle release (measured);
   a real tomato is still at once. The placing by hand is still required.
6. **A cut must actually cut** (task v5, stricter): a blade pass through the tomato's footprint counts
   only if the tomato's lattice separates an interface during the pass or within 0.5 s after it (a slice comes free).
   Why: v4 counted a pass by blade geometry and contact alone, so a pass that broke nothing scored as the first cut
   (measured). The real activity is unchanged: the slice must come off.

7. **The knife dock is angled and the tomato starts turned** (task v6): the same knife dock is tilted
   like a slanted knife block (blade rolled 50 deg, two low lips along the blade), and the round tomato starts turned
   55 deg about the vertical. Why: from the flat slot the cutting hand could only saw fully supinated with a raised
   shoulder; slanted blocks are the common product, and a round tomato has no visible front.
8. **The tomato rests on a small flat patch** (task v6): its bottom is flattened over 22 mm. Why: the
   rigid stand-in otherwise balanced on one narrow ring and tipped under a 3 N steadying press; a real ripe tomato is
   soft and sits on a flattened patch. Size, mass and cutting are unchanged.
9. **A cut goes through the fruit's own height on its plane** (task v7, rubric only): a pass runs from
   the tomato's top to its bottom ON THE CUT PLANE (within 5 mm / 3 mm), which is the board only where the plane crosses
   the resting patch. Why: "about 5 slices" = 4 cuts, so the outer cuts take the end slices of a ROUND fruit, whose flesh
   at that plane ends ~8 mm above the board; the old cylinder test (down to 3 mm over the board) could never credit an
   honest end-slice cut. A cut still has to separate the slice (task v5).
10. **The tomato starts turned 90 deg** (task v8; was 55 deg in v6-v7): only the round fruit's start
   orientation about the vertical changes; its position, the board, the knife dock and the goal are unchanged. Why: the
   picking hand turns with the fruit, and from the 55 deg start one natural top pinch could not serve both the pick and
   the place on the board (measured: the arm ended nearly straight with a raised shoulder); from 90 deg the same pinch is
   comfortable at both ends. A round tomato has no visible front.

## Ambiguities and readings

1. Either hand cuts; the other steadies the tomato.
2. "A cut" = one pass of the blade edge through the tomato: inside its footprint, from above its top to within 3 mm
   of the board (task v7: the fruit's own top and bottom on the cut plane, Adaptation 9), touching it, with the other hand on the tomato for at least half of the pass.
3. "About 5 slices" = 4 distinct cuts, their planes at least 6 mm apart.
4. "Hold the tomato steady" = the other hand touches the tomato during every cut (the ADL names it, so it gates the
   cut); holding it with the fingertips in a claw is manner (C1).
5. "Lay the knife on the board" = the knife resting on the board, released for 0.5 s.
6. "Original position" = each wrist's pose at the start.
