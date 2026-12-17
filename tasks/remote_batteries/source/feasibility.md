# Feasibility: remote_batteries (ADL-023)

## Reach (source/reach.yaml; taskcheck)

Seated SMPL-X neutral, body v3, drink_water's chair (taskkit/reach.py); keep-out: the remote's electronics block.

| contact | hand, kind | class |
|---|---|---|
| hold_remote_R (palm over the block end) | R palm | B |
| thumb_cover_off_L (thumb on the cover's ridge) | L press | A |
| pinch_old_a_L / pinch_old_b_L (the old cells from above) | L pinch | A / A |
| pinch_new_a_R / pinch_new_b_R (the new cells on the table) | R pinch | A / A |
| insert_well_a_R / insert_well_b_R (lay a cell into its well) | R pinch | A / A |
| insert_well_a_L | L pinch | A (not required) |
| thumb_cover_on_L (the cover 3 cm out in the grooves, pushed home) | L press | A |

## Mechanism (rig)

The rig sets free-joint states, holds the case still and pushes the cover (a RIG, not the task):
- the cover starts to slide at 0.05 N (its weight on the ledges, friction 1; no latch), leaves the grooves after
  ~6 cm and drops onto the table;
- the cover started 30 mm out in the grooves and pushed at 0.3 N slides home to the block's stop (0.2 mm past the
  nominal closed pose = the clearance; 0.2 mm high);
- a new cell released 5 mm above each well (+ matching) lands on its cradle rails within 0.3 mm of the well's centre,
  polarity kept (both wells).
- Rest: every object still over the null run (the old cells first lay on the bay floor and rolled slowly about their
  axes, 4 deg in 3 s, in the free case: the cradle rails fixed it; the catalog cylinder cells rolled off the table:
  capsules fixed it).

## Physics notes

- No latch on the cover and no spring contacts in the wells (text.md adaptations 2-3); the cells are capsules
  (adaptation 4; catalog.d/A9.yaml aa_cell_a9). The cover is a free 4 g plate in 2.5 mm grooves with stiff contacts
  (the light-plate lesson).
- The old cells' upper halves stand 6 mm above the divider rib, the outer gap to the side wall is 4.7 mm: a fingertip
  pinch from above is tight; tipping the remote so they fall out is the other route (the rubric accepts both).
- Cells are 23 g: no grip / load item (not rated under 0.1 kg).

## Items no body has passed yet

All of them: no policy has attempted this task. Hard parts: the thumb push on a 4 g cover that must not lift out of
the grooves, pinching a cell out of a close-fitting well, the 90-180 deg in-hand turn to match the polarity, and
starting the cover in its grooves.
