# pair_socks feasibility (2026-11-15; pending_physics)

## 1. Reach

Seated (drink_water's table and chair): source/reach.yaml declares the cuff pinches (right hand, y 0.09-0.11, x -0.29
to 0.29) and the holds at the base socks' middles (left hand, y 0.30-0.31). taskcheck's reach check was run on
the starts.

## 2. What builds today (MuJoCo 4.0.1)

The table and chair (drink_water template), the emptied basket at the far left corner (a4_static; inner 0.42 x 0.30 x
0.22 m, estimate). taskcheck: builds, audit OK, rests.

## 3. Planned physics and the gap

- **Socks** (pending `a16_sock`, x4): a flattened knit tube 0.40 m (toe to cuff, laid straight) x 0.09 m flat width
  (circumference ~0.18 m), 20 g (a men's cotton crew sock 15-30 g: estimate), a 1-2 cm mesh, two layers joined at the
  edges, toe closed, cuff open.
- **The gap (stretch).** Turning sock A's cuff back over the stacked pair puts A's band around a cross-section of two
  socks: perimeter ~ 2 x 0.09 + 2 x 4 x 0.003 (two socks' thickness, 3 mm each: estimate) ~ 0.204 m against the band's
  rest circumference 0.18 m + the band's own two layers inside the fold (the turned band sits outside its own leg):
  ~0.195-0.21 m needed, i.e. 8-15 % circumferential stretch (derived; knit cuffs stretch 30-60 % at hand forces:
  estimate, rib knit). Inextensible edge constraints (cloth_graded, the only cloth under the body's solver) cannot do
  it; elastic2d stretch needs the deformable mode (not adopted: it diverges on a squeezed fold). A softer edge
  solref on the band only is the candidate to rig on 4.0.1 before the task can move to draft.
- **No tube builder.** cloth_graded makes rectangles; a tube needs a closed seam (two layers sharing the side edges).
- Cost: 4 socks x ~150 vertices (1.5 cm) ~600 vertices next to the seated body: ~3-10 ms/step (estimate from a
  389-vertex towel at 4-30 ms/step).

## 4. Items no body has passed yet

All of them (pending_physics).


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3, in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Screen (analytic): the bundle needs one sock's cuff to stretch over the pair.
- With inextensible edges, a flat tube of width w cannot enclose a 2-layer sock of the same width: it would need perimeter 2w + 8r against 2w.
- Cloth-cloth contact is off (F3), and there is no sock builder.
- **Result: FAIL, stays pending_physics.** Gap: knit stretch, which needs the deformable mode, plus F3.
