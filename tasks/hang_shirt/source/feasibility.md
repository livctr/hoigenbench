# hang_shirt feasibility (2026-11-15; pending_physics)

## 1. Reach (standing: taskcheck's reach check is seated-only)

Contacts and heights for the standing check (validation/standing_tasks.py), feet at (0, -0.30): the hanger's neck on
the rod at (0.47, 0.25, 1.64) (right hand, overhead and to the right; the standing check's arm-only counter reaches are 0.25 m forward,
an overhead reach to ~1.7 m at 0.45 m to the side is expected to need a small trunk lean: NOT yet checked); the shirt's
collar on the counter at (-0.40, 0.31, 0.92) (left hand, low and to the left: a hip + knee bend per the standing check's ~0.55-0.6 m
palm height with a bend, so 0.92 m is above it); the work spot in front at (0.0, 0.22, 1.30); the button at chest
height. A required contact found C / D by the standing IK calls for a layout change (rod lower / nearer).

## 2. What builds today (MuJoCo 4.0.1) and its sources

- Counter (0.91 m, 0.61 m deep: the counter template, NKBA via secondary sources).
- Closet rod: a fixed 32 mm capsule at 1.68 m along y (1-1/4 in rod, ~66 in single-hang height: consumer guidance, U).
- Hanger: catalog.d/A13.yaml `hanger_jhook` (a rigid J hook of 3 mm wire, centreline radius 21 mm, 35 mm opening; a
  4 mm neck; shoulders 410 mm tip to tip sloped 20 deg; 50 g: estimates), hung with its arc centred on the rod's axis.
  taskcheck's rest check (objects still over 3 s) is the test that it hangs.

## 3. Planned physics and the gap

- **The shirt** (pending `shirt`, builder cloth_shirt = A-SHIRT): front_L / front_R / back panels sewn at the shoulders
  and sides, long sleeves, collar band, ~250 g (200-300 g: Hotpoint TCAL manual p. 11, V), 3 cm mesh with a finer
  collar band (cloth_graded's local refinement), inextensible, no bending (the only cloth under the body's solver).
- **The gap.** No garment builder exists (cloth_graded makes rectangles), and the top button needs a button and a slit
  (a rigid button disc on front_L and a slit of ~3 mm in front_R's refined zone; none exists). Without bending the
  collar and shoulders do not keep their shape on the hanger (they drape; the rubric reads positions, not shape).
- Cost: ~600 shirt vertices at 3 cm next to the standing body (estimate ~3 ms/step at rest; contact-heavy steps more).

## 4. Items no body has passed yet

All of them (pending_physics). Taking the hanger off the rod and hanging it back (E2, part of E6) build today and are
untested by a policy.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 of an authoring cloth screen, in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Screen: no rig was run.
- Fastening the top button needs a button/buttonhole interlock law: a new mechanism, like zip_jacket's tooth join.
- There is no cloth_shirt builder.
- **Result: FAIL (blocked), stays pending_physics.**
