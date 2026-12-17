# Feasibility: open_book (ADL-029)

2026-11-14. MuJoCo 3.14, body v3, seated at drink_water's table.

## 1. Reach (source/reach.yaml, hoigenbench/taskkit/reach.py -> validation/seated_reach.py)

| contact | hand, kind | point (world) | class |
|---|---|---|---|
| pinch_bookmark_end | R pinch | (0.125, 0.27, 0.755) | A |
| lift_pages_at_fore_edge | R pinch | (0.10, 0.24, 0.79) | A |
| turn_pages_vertical | R palm | (-0.04, 0.24, 0.86) | B |
| release_turn_135 | R palm | (-0.10, 0.24, 0.81) | see taskcheck report |
| hold_left_half | L palm | (-0.14, 0.22, 0.765) | B |
| pinch_bookmark_on_page | R pinch | (0.07, 0.27, 0.76) | A |
| place_bookmark_right | R pinch | (0.21, 0.25, 0.748) | A |

First run (taskcheck): a right palm pressing the turned half flat at x = -0.14 is class C, so the text does not
ask the right hand to press it down: the half falls flat by its own weight once past ~100 deg (rig below), and the left
hand may hold it (class B). The classes of the current list are in the taskcheck report
(`hgb taskcheck open_book`).

## 2. Mechanism rigs

Standalone: the book and bookmark builders on a table box, body v3's solver (implicitfast, CG 300, noslip 10), dt 2 ms.

- **Rest (2 s)**: every hinge within 0.3 deg of closed, the bookmark moves 0.2 mm, the spine 0.0 mm; 1.2 ms/step.
- **Opening (two mocap probes; a rig, not a policy)**: probe 1 lifts the bookmark's protruding end along an arc about
  the spine to 25 deg; the cover and groups 1-5 rise together (12-17 deg), groups 6-8 stay at 0. Probe 2 enters the gap
  at 7 deg and carries the half round to 150 deg; it falls the rest of the way by its weight. End: e0..e5 at
  180.0 deg, e6..e8 at -0.0 deg, the book's spine tilted 0.5 deg, the bookmark lying on group 6 (z 11 mm) where it was.
  So "open at the bookmark by its protruding end" works in this model.
- **What did not work, and why the scene is as it is** (adaptation 2): a bookmark sticking out of the HEAD lifted at
  its end pitches the whole book about its tail edge: the page model bends only across the width, so a page corner
  cannot be levered up along the spine. A free spine body that bisects the two halves (a real hardcover's) threw the
  lower half over when the upper half landed; the back board is now rigid with the spine.
- Earlier rig runs that looked like "the pages stop at 3 deg" were a units error in the rig (MJCF's default degrees;
  the scene compiles with angle="radian"); fixed before these numbers.

## 3. Physics notes

- **The deformable**: each group of 25 leaves is a chain of 2 rigid segments with an elastic hinge (k = n D L / a =
  0.0165 N m/rad from D = 0.22 mN m per unit width, derived), so a group droops and bends when lifted at one edge; a
  1D plate. Not modelled: bending along the spine, single leaves, fanning the fore-edge with the thumb, paper
  creasing (X4 reads the bend angle as the crease proxy). A 2D shell with bending needs MuJoCo 4.0.1's discrete
  integrator without noslip, which body v3 cannot run with.
- **Thin parts**: the bookmark is a 0.4 mm box between 3 mm page groups; it rests stably (0.2 mm drift in 2 s) and
  stays put through the opening.
- Contact: book and bookmark use the props' contact parameters (contype 16 / conaffinity 17, condim 4, solref 0.004);
  paper-paper friction 0.7; the skin's friction decides skin-paper contacts (contact v3 priority).
- Audit after reset: OK (taskcheck); the book's hinges and elastic joints are object-internal joints.

## 4. Items no body has passed yet

All items from E2 on (no policy exists). Specific doubts: C1 / C2 need the index under a 0.4 mm card's end 11 mm above
the table (the card protrudes 35 mm, so there is room under it); X5 and C5 depend on how the fingers carry the half;
M6's LDLJ band is the kit's placeholder.
