# pillowcase feasibility (2026-11-15; pending_physics)

## 1. Reach

Seated (drink_water's table and chair): source/reach.yaml declares the hem corners (left / right), the held-open hem
(left), the pillow's near end and the push to the closed end (right), and the smoothing press. Results:
`hgb taskcheck pillowcase --starts`.

## 2. What builds today (MuJoCo 4.0.1)

The table and chair (drink_water template). taskcheck: builds, audit OK.

## 3. Planned physics and the gap

- **Case** (pending `cloth_pillowcase`, A-PILLOWCASE): two 0.355 x 0.51 m panels sewn on three sides, 60 g (percale
  ~140 g/m^2: U), 2.5 cm mesh (~600 vertices), no bending; initial folded lengthwise.
- **Pillow** (pending `soft_pillow`, A-PILLOW): flexcomp dim 3, trilinear, edge equality strain, 0.406 x 0.305 x 0.10 m,
  300 g (estimate), cellcount 2 x 3 x 1 (a 3D trilinear sponge runs under the body solver, 12 % strain under
  a 0.5 kg plate at solref 0.01).
- **The gap:** (1) no envelope builder (cloth_graded makes single rectangles; an envelope needs two panels sharing the
  side and closed-end vertices, with the open hem refined for the grip); (2) the 2D-3D flex contact (the case sliding
  over the pillow) next to the body is not costed (estimate 10-40 ms/step); (3) the pillow's stiffness needs a
  load-deflection rig; (4) a case pulled tight needs a little stretch: the planned case is 5 cm
  wider and 10 cm longer than the pillow so the inextensible cloth fits; corners filled may then need the pillow
  squashed into them (the 3D flex can).

## 4. Items no body has passed yet

All of them (pending_physics).


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Screen (analytic): the case perimeter (2 x 0.355 = 0.71 m) is smaller than the uncompressed pillow's (2 x (0.305 + 0.10) = 0.81 m).
- A real pillow compresses, but a dim-3 edge-equality flex does not, and flex elasticity needs the deformable mode.
- Case self-contact is off (F3).
- **Result: FAIL, stays pending_physics.**
