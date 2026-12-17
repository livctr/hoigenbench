# Feasibility: refill_soap (ADL-036), 2026-11-14

## 1. Reach (taskkit.reach on source/reach.yaml; taskcheck)

Keep-outs: the cabinet's carcass panels (top, sides, back, floor) besides the table.

| contact | point (m) | class |
|---|---|---|
| right power grasp of the door's bar pull, door closed | (0.185, 0.093, 0.902) | **A** |
| the same, door opened 60 deg (the bar beside the right knee) | (0.358, -0.113, 0.902) | **A** |
| right power grasp of the refill inside the cabinet | (0.30, 0.21, 0.84) | **A** |
| right power grasp of the refill on the table at its set-down spot | (0.04, 0.15, 0.82) | **A** |
| left power grasp steadying the dispenser | (-0.06, 0.20, 0.79) | **A** |
| left power grasp steadying the refill on the table | (0.04, 0.15, 0.82) | **A** |
| right fingertip grip on the pump collar (from above-front) | (-0.06, 0.20, 0.875) | **A** |
| right fingertip grip on the refill cap (from above-front) | (0.04, 0.15, 0.945) | **A** |
| right power grasp of the refill tilted 120 deg, its mouth over the dispenser's | (0.044, 0.20, 0.95) | **A** |

Layout history: the seated draft's cabinet (0.30 m deep, refill at y 0.34) put the refill 0.76 m from the right
shoulder; the cabinet was made 0.22 m deep and moved to y 0.14 so the refill is 0.63 m away (class A). A first set-down
spot (0.14, 0.20) made the refill's cap pinch with the fingers straight down class D (50 mm short) and the left hold
class B; at (0.10, 0.16) the fingers met the cabinet's left panel (D, with the carcass keep-outs), and a grid of
spots found (0.0-0.04, 0.10-0.16) class A and x >= 0.08 class
B-D; the dispenser moved 3 cm left to (-0.06, 0.20) to leave a 4 cm gap. The door is hinged on its right edge so that it
swings open to the right, beside the right knee, where the bar is still class A at 60 deg.

## 2. Mechanisms

- **Threads** (pump collar and refill cap): drink_water's validated thread (hoigenbench/sim/objects/bottle.py,
  neck_version 3 + thread_coast_stop: a catch that needs alignment, a light press and a clockwise turn; breakaway
  0.12 N m, running 0.06 N m; 390 deg from seat to free). No new rig: the same mechanism passed drink_water's unscrew
  (6/6) and re-screw runs.
- **Cabinet door**: the cabinet_door fixture (hinge friction 0.10 N m, magnetic catch at the 'low' level: 2.5 N
  at the handle to start opening, Jain et al. 2010 Fig. 7; stop at 110 deg). Its rig and bench cover it (bar wrap
  opened + closed 18/20 held-out).
- **Two bottles in one scene**: built with distinct closure / particle names; audit OK, all objects rest (2 mm / 2 deg)
  over a 2 s null run (scratch test and taskcheck).
- **Pour rig**: a rig,
  not a demo. The refill (800 particles) moved by a mocap weld, both closures parked away; tilted to 100 deg, then
  slowly to 150 deg over 6 s, held 4 s:

  | refill mouth vs dispenser mouth | particles into the dispenser / left the refill | dispenser fill |
  |---|---|---|
  | 5 mm above, offset 8 mm toward the refill | 763 / 795 (96 %) | 214 mL = 100 % (full to the mouth) |
  | 15 mm above, centred | 346 / 800 (43 %) | 97 mL |
  | 30 mm above, centred | 96 / 788 (12 %) | 27 mL |

  So a careful pour with the mouths close fills the dispenser with little spill, and an unattended full pour
  overfills it: the person has to stop at "nearly full" (>= 75 % = 573 particles). A pour from a few cm above
  spills most of it (as in life with a narrow mouth).

## 3. Physics notes

- Liquid soap is free-flowing particles (no viscosity): a real soap pour is slower and more forgiving of the gap.
- The shells weigh 200 g (drink_water's solver floor), so the refill's mass moved by the pour (the particles carry
  0.061 g each, 49 g in all) is less than the soap's real weight (224 g); the full refill weighs its real ~250 g.
- The pump head has no plunger or dip tube (stand-in, text.md adaptation 4).

## 4. Items no body has passed yet

All of them: no policy has attempted the task. The hardest are the two re-screws (drink_water's re-screw is its
weakest phase), the aimed pour into a 21.8 mm mouth (the rig needed the mouths within ~5 mm), and taking the refill out
past the open door with a power grasp at the cabinet's depth.
