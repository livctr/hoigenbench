## Scene

A person is seated at a table, hands resting on their lap underneath the table. A closed hardcover book (about
400 pages, 6 x 9 inches) lies on the table in front of them, front cover up, its spine on the person's left and its
top edge away from the person. A page-clip bookmark is clipped on the page a little more than halfway through the
book (page 250); its stiff tab sticks out about 3 cm from the book's right edge (the edge opposite the spine), at the
middle of that edge. The pages bend like paper; the covers are stiff boards.

## Motion and interaction

The person lifts the right hand from under the table and reaches to the right edge of the book, where the bookmark
sticks out. The right thumb and index finger take hold of the bookmark's tab and lift it; it lifts the front cover
and all the pages above the bookmark together, so that the book opens at the bookmark while the pages below the
bookmark stay lying on the table. The fingers slide under the lifted cover and pages and turn them over to the
left in one continuous movement, about the spine, and lay them down gently on the table on the left: the book now
lies open flat at the bookmarked pages, and the clip, which stays on its page, is now at the outer (left) edge of the
left-hand page. The left thumb and index finger take hold of the clip's tab, slide it off the page and lay it on the
table beside the book, on its left, without moving the book. Both hands let go of the book and the bookmark and
return to the lap. The book stays open flat on its own, at the bookmarked pages, with the bookmark out
of it.

## Adaptations from the ADL

1. **Coffee table** (class: layout). The scene uses drink_water's 0.74 m table and chair (as tv_remote does), so the
   seated body, its reach and the calibrations carry over; a coffee table is ~0.45 m high and farther away (not
   modelled).
2. **The bookmark sticks out of the right edge (the fore-edge), not out of the top** (class: layout / material).
   The pages here bend only across their width (each group of leaves is a chain of stiff segments with elastic
   joints, a 1D plate: no thin-sheet model with bending runs next to the body's solver, on 3.14 or 4.0.1). A real
   page also bends along the spine, which is what lets a bookmark at the top edge lever a page corner up; in this
   model lifting a bookmark at the top edge tips the whole book (rig, source/feasibility.md). A bookmark at the
   fore-edge opens the pages about the spine exactly as the pages turn, so the interaction (open the book at the
   bookmark by its protruding end) is kept.
3. **Pages in 8 groups of 25 leaves** (class: material). The leaves of a group bend together and are not separated
   (no single-page turning). Opening "at the bookmark" means separating the groups at the bookmark; the bookmark lies
   between groups 5 and 6.

4. **A page-clip bookmark instead of a card; the book 6 cm nearer** (class: object / layout; task v2,
   2026-12-06). The card (0.4 mm, 2 g) could not be pinched and lifted in this contact model (the
   fingertips leave its edge; ~1 N pressed it through the page groups). A page clip (a real product, 5-12 g; here 8 g:
   two 30 mm legs over and under the bookmarked leaf and a stiff 25 mm wide, 10 mm tall tab 3 cm past the fore-edge) is
   pinched on the tab's sides and opens the book the same way. Because the clip stays on its page, after the turn it
   lies at the left page's outer edge, so the left hand takes it off and lays it on the left (the rubric's "beside"
   counts any side; C2 accepts either hand's pinch). The book lies 18 cm onto the table (was 24 cm): a reader draws
   the book in before opening it, and at 24 cm the seated arm could not reach the tab.

## Ambiguities and readings

1. **"Open the book at the bookmark"**: the cover and the pages above the bookmark are turned over together and the
   book lies open at the two pages that held the bookmark (the split between groups 5 and 6). Opening first at
   another place and leafing to the bookmark still counts if the book ends open at the bookmark, but loses the
   "opened directly at the bookmark" item.
2. **"Open flat"**: the turned half lies on the table on the left (turned at least 165 degrees about the spine) and
   the other half lies on the table (at most 10 degrees), and it stays so with no hand on the book for at least
   1 s at the end.
3. **"Remove the bookmark and lay it beside the book"**: the bookmark ends on the table, entirely off the open book,
   with its centre within 20 cm of the book's outline, and nothing touching it. The text puts it on the right; any
   side counts.
4. **Which hand**: the right hand opens the book (the bookmark sticks out on the right); the bookmark is taken off by
   either hand (v2: the clip ends on the left page). The left hand may also hold the left half flat; either is fine. A left-handed sequence (the left hand
   doing it all) still earns the outcome items but loses the "right hand" manner items.
5. **How the book is opened**: by lifting the bookmark's protruding end (the text's way) or by lifting the cover and
   pages from below at the right edge. Both open the book; the bookmark way earns the full "grip" item, the other
   half of it.
6. **"Gently" and "without moving the book"**: the turned half lands slowly (not dropped) and the book is not pushed or
   lifted more than 2 cm from where it lay.
7. **Bending the pages**: pages bend while turned, but a group bent more than 30 degrees is being creased; more than
   60 degrees scores no credit for page care.
8. **"Return to the lap"**: the right wrist ends within 5 cm and 30 degrees of where it started.
