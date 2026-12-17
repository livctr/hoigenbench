# hang_wet_shirt choices (2026-12-13, v3: a layout a standing body can work in; SCENE_MOD)

Premise kept (text.md): open the airer, pick the wet shirt up by the shoulders with both hands, drape it evenly over a
rung, let go, hands home. Rubric thresholds and weights unchanged.

- **Airer: one fold-down arm across the front.** a3_rack.py `layout: arm` (opt-in; the wing airer is the
  default and unchanged): a post on a base plate at x 0.38, one round arm (0.72 m, 22 mm tube, 0.35 kg: estimates)
  hinged at its top, folded up 5 deg past vertical, opening by swinging down to the LEFT onto its stop (joint limit;
  hinge friction 0.3 N m, damping 0.5 N m s/rad as the wing). Open, the arm lies along x at y 0.0 from x 0.35 to
  -0.34. Why: v2's wing had its rungs parallel to the hinge, front to back at the person's right; a shirt draped over
  such a rung has its shoulders 0.52 m apart ALONG the rung (y 0.05 .. 0.57), 0.87 m ahead of the feet for the far
  hand (the 2026-11-21 / 11-22 drape rigs found no reachable drape). Hinge height 0.60 m (a low airer; estimate, no datasheet): at 0.90 the
  forearms lay on the arm while the hands worked on the washer's top (a3); at 0.85 the shirt drawn off the top bridged
  top -> arm and slid to the floor on the near side (a10); at 0.60 the shirt can fall across the arm with about half
  its length on each side (hand low point 0.95-1.0 m above a 0.61 m rung top). NOT a recognised product dimension: another
  height may suit better once a body drape exists.
- **Washer top.** Counter template, 0.686 m wide, 0.98 m high, 0.76 m deep, front edge at y 0.07, overhang 0
  (US full-size 27 in front-loaders are ~38.5-39 in high and ~30 in deep: estimate from that class; v2: the 0.91 m
  kitchen template, 0.61 deep, to the person's left). Why straight ahead: both shoulder points must lie within ~0.25 m
  of the body's midline for a two-hand pick. Why 0.76 deep: the whole 0.72 m shirt lies on the top. Why overhang 0: a
  washer's front is flush, and the template's 2.5 cm lip held the cloth's vertices from below (b1).
- **Shirt builder and start.** c7b_cloth (a4 grid 18 x 25, same vertex order, + 1.5 cm refine zones at the two
  shoulder corners, 3 cm in from the side edges, 4.5 cm from the top edge), centred at x 0, top edge 1 cm behind the
  washer's front edge, nothing hanging over. Why: an IK probe (IK error by hand frame): only a fingers-down hand
  reaches the washer's top (0 mm); horizontal or yawed finger frames miss by 100-200 mm with or without a trunk lean,
  so a hanging edge cannot be straddled from the side: the pick is a top-down gather pinch (clothpick gather, as
  hang_hand_towel). v2's knit edges (edge_solimp) are dropped: c7b_cloth has no such key (inextensible edges again).
- **Rubric reading, no threshold change.** rack_open()'s pose re-check takes the arm's open direction from
  the builder's constant `open_dir` when present (the yawed arm opens towards -x; the old formula assumed a hinge
  about world +y opening towards +x). Old scenes (no `open_dir`) read as before.
- **Text.** "lets it swing down under control, still holding it" -> "it swings down on its damped hinge":
  the arm falls away from the pushing hand; nothing in the rubric asked for a held descent (E2 = hand on the rack
  0.2 s, E3 = open after E2, C1 = net hand force).
- **Cloth friction 0.5.** v2: the builder default 0.3 ("unverified"). 0.5 = the upper end of Krasteva's
  static cotton range 0.33-0.51 (cloth-asset notes), taken for a WET knit. It is the cloth's own coefficient on the
  rung and the washer's top (flex priority 1). Reason: a draped cloth holds on a rung only up to a tension ratio
  e^(mu pi) between its sides: 2.6 at 0.3, 4.8 at 0.5.
- **Arena.** `arena_mb: 400` on the rack's params (scene.py's opt-in arena request): the default 43 MB arena
  overflowed at the two-hand pick (2442 contacts, a2). c7b_cloth is shared and was not edited, so the request rides on
  this task's own builder.
- **Washer 6 cm back (2026-12-14).** The washer (table) front edge moves from y 0.07 to 0.13 and the shirt
  with it (pos y 0.44 -> 0.50); the airer stays. Blocker (measured, runs f1-f3): with 7 cm between the rung
  and the washer's front, a shirt lowered behind the rung bulges under it to the near side and falls off; the hem also
  hooked the top's edge (v3 run c2). 13 cm leaves room for the far half to hang. The pick still reaches (plan IK 0 mm at
  y 0.20, both pinches first try at iy 23). Moving the airer 6 cm toward the person instead (g1, q1-q3) made the arm
  push unreachable (pre target 175-285 mm off), so it was reverted. Premise kept: same washer, same airer, same layout.
- **Shirt folded once (2026-12-14).** The shirt starts folded once on the washer's top
  (c7b_cloth `shape: folds`, crease 6 cm past its middle; the hem half folded back toward the shoulders, its edge
  12 cm short of the shoulder edge, so the pinch zone is one layer). It covers 0.42 m of the top's depth instead of
  0.72. Blocker (measured, runs k1-k3, m1-m3, h2): a flat 0.72 m sheet leaves the top only if lifted its full length
  (1.68 m: still on the edge) or dragged off by a fast sagging loop, and that drag always pulled one of the two gather
  pinches loose (8 runs). Folded, a two-hand lift to 1.40-1.48 m peels it off with both pinches holding (n3). A wet
  shirt laid on the washer folded over is an ordinary start. The cloth still does not collide with itself (v3), so
  the two layers overlap at rest. Premise kept: the same shirt, picked from the washer's top, shaken out, draped.

## v5 (2026-12-14, rubric only): a light brush on the washer front is not "support"
Blocker (measured, run n1 = the baked reference, and e1 = n1 with a 14 s final hold): the shirt ends draped, even
(drop ratio 0.99), flat (79 %), released and still (max vertex speed < 0.005 m/s from 32 s), but its far half, hanging in
the 13 cm gap, rests against the washer's front at y 0.13, z ~0.35 with 0.08 N (3 contact points), from 25 s to the end.
E7's "touching nothing but the rack" used K.OBJ_TOUCH_N = 0.01 N, so E7 / X4 / C4 / M3 / M6 never fired.
Change: other_support() treats the counter (table) as support only above COUNTER_SUPPORT_N = 0.19 N (~10 % of the
0.19 kg shirt's weight, 1.86 N); the floor keeps the 0.01 N any-touch rule. More sensible: a wet shirt hanging on an
airer next to the washer that touches the washer's side with 4 % of its weight is hanging on its own (the rung carries
96 %); it is not lying on the counter. Premise kept: same shirt, same airer, same washer, same goal end state.

## v6 (2026-12-14, rubric only, STRICTER): the drape must be on the rung's span, carried by the rung
Blocker (found in review): v5 measured the drape along the rung's infinite LINE.
The baked v5 run ends bunched at the arm's root: 30 % of the vertices past the post (x > 0.38), 38 % beyond the arm,
the post / hinge bracket (rack_frame) carrying 4.4 N vs the rung 2.1 N, and it scored 91.67 E1-E8; a perfect drape
centred 0.45 m past the root or 0.55 m past the free end scored 99.75 (review fakes).
Change (rubric.py): (i) drape_rows: "draped" also needs >= SPAN_MIN 70 % of the vertices along the rung's span from
a + 5 cm to b - 5 cm (SPAN_MARGIN); "flat" = the extent along the rung CLIPPED to [a, b]; (ii) frame_support(): the
rack's other parts (rack_frame: post, hinge bracket) carry the shirt when their normal force on it is > FRAME_SUPPORT_N
0.19 N (as the counter, ~10 % of its weight) AND larger than the rung's; E7 and X5 ("on the rung (not the post)") fail
then. Fakes (fakes.py success_log shift_x / post_n): off_end_post (+0.45 m) 34.98, off_end_free (-0.55 m) 34.98,
on_the_post (+0.20 m, post 4.4 N vs rung 2.1 N) 34.98, post_carries (centred, post 4.4 N) 64.41 (E7 lost); success
99.75 unchanged; a drape off-centre by up to 0.15 m still scores (the 0.52 m shirt on the 0.69 m arm).
Effect: the installed v5 bake rescored under v6: 91.67 -> 28.67 (E1-E5; E6+ lost). Intended: that end state is not
"draped over a rung". Premise kept (text.md readings 3, 5, 6 made precise); thresholds chosen, labelled.
