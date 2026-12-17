# Feasibility: utensils_in_drawer (ADL-019)

## Reach (source/reach.yaml; hgb taskcheck)

Seated SMPL-X neutral, body v3, drink_water's chair (hoigenbench/validation/seated_reach.py through taskkit/reach.py).
The classes of the final check are in the taskcheck report; the first check found:

| contact | hand, kind | class (first check) | note |
|---|---|---|---|
| bar_closed_R / _L, bar_open_R with the palm FACING the drawer | R / L hook | D (shortfall 13-19 cm) | the forearm would have to point forward from inside the torso: not how a low drawer is opened |
| bar_closed_R / _L, palm DOWN over the bar (overhand, fingers hooked behind) | R / L hook | B / B | the required form |
| bar_open_R, palm down, drawer out 0.15 m | R hook | D (decided) | D only with the drawer front as a keep-out: 8.2 mm short at every y (0.013-0.083) and with either hand = the model's hook finger envelope (~31 mm) vs the pull's 23 mm bar clearance; without the front box it is class A and the closed pull B (probe); the handle grasp family's simulated bar wrap opens this pull 20/20. Accepted as a model artefact (2026-11-14): the handle family grasping that drawer bar 20/20 in sim is evidence that the reach-sphere class is a model artefact (drawer R held-out 101-140 39/40 full, incl. fresh 121-140 20/20; L 101-110 10/10) |
| push_top_R (heel of the hand on the open front's top edge) | R palm | A (alt.) | closing |
| pick_{fork,spoon}_{a,b} | R pinch of the handle from the front, fingertips down | A, A, A, A | the handles stick 6 cm above the cup's rim |
| place_fork_slot / place_spoon_slot | R pinch of the handle from above at y 0.20, drawer out 0.15 m | A, A | |
| place_fork_slot_L | L | A (alt.) | |

## Mechanism

The drawer fixture (hoigenbench/sim/objects/fixtures.py; the handle family's bar wrap opened it 20/20 on fresh held-out
seeds): 0.42 x 0.40 m unit, 0.20 m tall here (the fixture's default 0.16) with the pull at 0.65 of the front (0.87 m), ball-bearing slide with 6 N Coulomb friction (the median start force of Jain et
al. 2010's drawers), 5 N s/m damping, 0.30 m travel, no soft-close (so it cannot close by itself). The cutlery tray
(new builder a1_kitchen.py `cutlery_tray`) is a free 0.35 kg body lying in the drawer box: it rides with the drawer by
friction. The utensil cup (`holder_cup`) is static. The rest check: every object still for 2 s (the forks settle by
< 1 mm in the first second after reset), audit clean (one object-mechanism hook: the drawer's fixture hook).

## Physics notes

- The utensils lean in the cup, heads on its floor 2.4 cm from the axis, handles against the rim (pos z = the lowest
  point since a grasp_object fix). Two traps found while placing them: heads 1.2 cm from the axis overlapped
  (tines vs a spoon's bowl) and wedged the forks into the floor at 476 N; a 3 mm floor let the 1 mm tines tunnel into
  the table (an earlier thin-wall lesson): the cup's floor is 8 mm here.
- FIXED (2026-11-14; perturbation.yaml `settled`, see below). Was an open issue: the cup is 10 cm with a cross divider (four compartments); the
  official start and start s4 rest still (forks < 0.2 mm), but the forks' leaning pose is marginal: at s1 / h1 the
  forks shift 23-29 mm during the settle (spoons stay put), so `hgb taskcheck --starts` fails those starts. Fix:
  store pre-settled poses per start (settle by simulation, as particles.settled_positions does), or a
  holder with one narrow slot per utensil; then re-run taskcheck --starts.
- The fix: the utensils of the starts that slid (s1, s6-s8, h1, h2, h8: 23-35 mm) start from pre-settled poses
  (a settle script: each moved start built, 1 s settle + a 4 s null run, h1
  two 9 s passes; the final poses written as scene items in perturbation.yaml `settled`, applied by perturb.py). On
  re-placement they rest within 0.2 mm / 1.1 deg (s1, h1 probes). The other starts moved < 1 mm and are unchanged.
- C6 (rubric CHOICE 3): at rest the forks' tines touch the table entity through the 8 mm cup floor (contact
  margin), so table contacts count only from a utensil's lift on.
- 30-34 g utensils: no grip / load item (the grip-load v2 band does not rate objects under 0.1 kg).
- The tray riding in the drawer: a drawer pulled at the speeds people use (0.14 +- 0.07 m/s, Jain et al. 2010) does
  not slide a 0.35 kg tray on friction 0.3-1.0.

## Items no body has passed yet

All of them: no policy has attempted this task. Hard parts: the overhand bar pull near the table edge, pinching a
leaning handle out of the cup, laying a 20 cm utensil along a 7.8 cm compartment at a moderate lean (class B), and
pushing the drawer shut without slamming.
