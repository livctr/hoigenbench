# Feasibility: shelve_book (ADL-072)

## Reach (source/reach.yaml; hgb taskcheck)

Seated SMPL-X neutral, body v3, drink_water's chair (hoigenbench/validation/seated_reach.py through taskkit/reach.py).

| contact | hand, kind | class | note |
|---|---|---|---|
| pick_right_edge | R pinch: thumb on the cover, fingers under the right long edge | B | required; 0.67 m from the shoulder |
| pick_top | R pinch from above (thumb on the cover, fingers over the right edge) | A (alt.) | |
| pick_far_end | R fingers under the far end | C (alt.) | not needed |
| insert_top | R pinch straddling the upright book's top edge, in the gap | A | required |
| insert_side | R pinch of the spine half from the front | B (alt.) | |
| push_spine | R palm / fingers on the spine (push flush) | B | required |
| insert_top_L | L, as insert_top | A (alt.) | |

No required contact is class C or D. An earlier check of the seated-variant draft (middle board at 0.98-1.00 m) was class A;
this layout keeps the gap on the bottom board (0.758 m) because the draft's 0.22 m tiers are lower than the book.

## Mechanism

None: rigid free books and a static bookcase (new builder hoigenbench/sim/objects/a1_shelf.py, `book_hutch`: boards,
sides, back, two static bookends). The rest check (taskcheck) shows the six upright neighbours and the book still for
2 s (0.00 mm, 0.00 deg) and the audit clean (support pairs only: paperboard mu 0.45 with support friction on).

## Physics notes

- The gap is 35 mm for a 28 mm book: a 3.5 mm clearance on each side if centred. The neighbours are free and stand
  0.5 mm apart between static bookends, so a book pushed against them nudges the row (allowed, C5 scores how much).
- Upright free books stand on a 28 x 160 mm footprint: a lone book tips at ~7 deg (atan(14 / 117.5)); in the row the
  neighbours and bookends hold each other. A book toppled by the insertion loses X4.
- The flat book's pickup is the flat grasp family (a slab 28 mm thick; its slab / diagonal pickups were developed on
  the 22 mm TV remote). Tilting the book up by its edge is allowed (C6 allows <= 2 cm of centre movement).
- Paperboard on the table / board / other books: mu 0.45 (support friction on, the default for new
  tasks).

## Items no body has passed yet

All of them: no policy has attempted this task. The hard parts: the flat pickup of a 0.65 kg book (the flat grasp family),
the in-hand turn to upright with the spine out (a wrist turn of ~90 deg about two axes, or a regrasp), the alignment
with a 35 mm gap and the final push flush.
