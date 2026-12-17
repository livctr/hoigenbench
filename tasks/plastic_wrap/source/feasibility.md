# plastic_wrap feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

Ten declared contacts (source/reach.yaml): the drawer handle closed and 0.25 m out, the box in the open drawer, the box
steadied on the table (left), the free end at the edge and at the end of the pull, the sheet's two corners over the
bowl, pressing the rim's far and right points. Classes in the taskcheck output (A / B).

## 2. What builds today (MuJoCo 4.0.1) and its sources

- Table, chair: drink_water's.
- Drawer unit: the `drawer` fixture (0.42 x 0.40 x 0.16 m carcass, 0.30 m travel, 6 N friction from Jain et al. 2010,
  bar pull; fixtures.DRAWER cites each). Rests; audit OK.
- Wrap box: catalog `plastic_wrap_box` (310 x 50 x 50 mm, 0.4 kg: catalog estimates), a free rigid box resting in the
  drawer (rests: drift < 2 mm). The drawer must be >= 0.185 m out for the box to clear the carcass front (OPEN_M).
- Bowl: catalog `bowl` (YCB enamel bowl, rim r 79.5 mm at 53 mm). Rests.

## 3. Planned physics and the gap

- **The film** (pending `film`, builder a13_cling_film): an inextensible 2D flex sheet, 0.30 m wide, 0.60 m modelled at
  3 cm (11 x 21 vertices), ~10 um, ~9.5 g/m^2 (estimates), wound off a rigid roll on a hinge with drag inside the box.
  The flex sheet itself runs under the body's solver on 4.0.1 (as the cloth and bag builds), at a coarse
  spacing; a 10 um film is far thinner than any contact margin, so the contact thickness is a stand-in (vertex radius).
- **The gap: tearing and cling.** The film must part along the serrated edge when pulled down across the teeth (no
  tearing in MuJoCo 4.0.1; emulated cutting ruled out by the benchmark's rules) and cling to itself and the bowl's rim (MuJoCo 4.0
  has geom adhesion actuators, but adhesion is allowed only as a constant, sourced, declared PATCH; cling is a
  property of the whole sheet, so this needs a material-level adhesion model or a rule change). The task waits for both.
- **What today's engine gives** (fake `rigid_4_0_1`): the film can be pulled out, but it never parts on the edge and,
  laid over the bowl, slides off the rim (no seal); no tear or seal event.

## 4. Items no body has passed yet

All of them (pending_physics). The drawer (E2, E8), taking the box out (E3) and putting it back (E7) build today and
are untested by a policy; everything about the film (E4-E6, C1-C3, C5, X3-X5) needs the planned film.
