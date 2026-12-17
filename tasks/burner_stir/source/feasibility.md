# burner_stir (ADL-054): feasibility (2026-11-14/15)

## 1. Reach (source/reach.yaml; validation/seated_reach.py through `hgb taskcheck`)

| contact (right hand) | world point | class |
|---|---|---|
| knob pinched from above (pad at the cooktop's front-right corner) | (0.32, 0.125, 0.832) | **A** (margin 24.5 deg, wrist deviation) |
| spoon handle end over the rest's open end (pick-up and return) | (0.20, 0.13, 0.808) | **A** (19.0 deg) |
| stirring grip, bowl at the pot's right / back / left / front (bowl 4.5 cm off the axis, spoon leaning 60 deg) | (0.094, 0.104, 0.983) ... | **A** / **A** / **A** / **A** (margins 6.0 / 12.4 / 18.1 / 24.9 deg) |

Layout: the cooktop at on_table (0.14, 0.30) puts its front-left burner, and the pot, straight in front of the person
(0.02, 0.20), 0.62 m from the right shoulder (drink_water's cup is 0.64 m). The spoon rest stands on the cooktop's free
right half (adaptation 4) because the table right of a seated person's cooktop (x > 0.37) is beyond reach. The left
hand's mirror contacts are not required (either hand may act; the right is the text's).

## 2. Mechanism rigs

- **Knob** (the fixtures.py knob through a2_stove's burner_knob, horizontal variant; frictionloss 0.15 N m, no detent outside 0-20
  deg). From 150 deg, a torque ramp starts it turning at 0.16 N m; at 0.3 N m it passes 225 deg; with the torque removed
  it stays where it stopped (no return spring). Low (>= 195 deg) is inside the joint range (stop at 270 deg).
- **Stirring** (validation only: a compliant drive pulls the spoon along the success fake's path, a hand-like 300 N/m
  spring capped at 5 N plus a 0.5 N m/rad attitude stiffness; the rig is not a task run):
  - bowl circle radius 3.5 cm: all six meatballs moved (0.33-0.49 m of path each), all six still in the pot, the pot
    drifted 1.2 cm, peak spoon-meatball force 4.8 N; one spoon-pot spike of 109 N (a single-step contact transient);
  - bowl circle radius 4.5 cm: the bowl (its edge 1 cm from the 3 mm wall) caught on the wall, the pot was dragged 7.6
    cm and five meatballs were thrown out (spoon-pot spike 2179 N). Stirring close to the wall is numerically fragile
    with the catalog pot's thin wall segments.
  - first attempt with 19 mm diced cubes (an earlier, too
    stiff drive): at today's object friction (1.0, MuJoCo's max rule) the tilted bowl wedged a cube onto the pot's 4 mm
    floor, which tunnelled; round pieces roll away from the bowl, so the stand-in became 25 mm meatballs.
  Reading: stirring that moves the pieces and keeps them in the pot is physically possible here, shown only at a 3.5
  cm circle with a gentle (<= 5 N) drive. X4 / X5 / X7 depend on a gentle, well-centred stir.
- **Spoon in its rest** and the six meatballs rest still in the null run (taskcheck: < 0.1 mm, the balls' frames turn
  0.4 deg while settling).

## 3. Physics notes

- The soup's liquid is not simulated (no particles: cost, and a stirred liquid has no checkable end state); the
  stand-in is six rigid meatballs and a stated soup level (5 cm over the pot's floor). The burner is not heated.
- Object friction is 1.0 everywhere today: pieces on the pot floor resist sliding; this is why
  round pieces were chosen. If the real-friction option is adopted, re-run the rig.
- The pot's walls are 3 mm boxes and its floor a 4 mm disc (catalog saucepan_2qt): hard pushes of the bowl into them can
  tunnel (rig at 4.5 cm). Stated, not changed.

## 4. Items no body has passed yet

All of them: no policy has attempted the task. The riskiest: the spoon pick-up from the rest (a lateral pinch of a 13 x
8 mm handle end, precision family), keeping the spoon's attitude while stirring (C2, X3), and the gentle stir that
moves the meatballs without dragging the pot (X4, X5, X7).
