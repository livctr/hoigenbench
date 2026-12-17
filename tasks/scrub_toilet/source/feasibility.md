# Feasibility: scrub_toilet (ADL-067), 2026-11-15

Rig and probe scripts and outputs are authoring files (not released).

## 1. Reach (standing: taskcheck skips it; the whole-body planner and LowReach skill on the real scene)

`reach_probe.py feet_x feet_y`: for each contact, `LowPosturePlanner` (hoigenbench/skills/standing.py: feet
planted, legs symmetric, COM at the balance controller's reference, palm centre at the target) solves a posture, then
the `LowReach` skill executes it with balance v2 running and holds 1 s. The palm's measured error and the stance are
recorded. The probe adds FAR_TABLE (3 m away) because the skill context needs a "table" constant; the task has
none (an open harness note: standing tasks without a table cannot build a SkillContext, toilet_flush included).
Classes (chosen): A = within 3 cm with the stance kept, B = within 6 cm and kept, D = otherwise.

Feet at (0.10, -0.12) (the task's stance), comfort-height bowl (rim 0.43 m), long brush. Files:
reach_0.1_-0.12_all.json, reach_0.1_-0.12_brush_grip_R_lid_front_R.json (holder at its final spot).

| contact (palm target) | planner (hand err) | LowReach executed | class (executed) |
|---|---|---|---|
| lid front lip, lifting (0.05, 0.17, 0.47) | (solved as the seat's) | stance lost (step_back, COM 32 mm behind the ankles) | D |
| seat front lip, lifting (0.05, 0.17, 0.46) | 0.1 mm | 76 mm short, margin -9 mm | D |
| brush handle grip, holder at (0.30, 0.20) (first spot) | 0.0 mm | 24.7 mm | A |
| brush handle grip, holder at (0.32, 0.23) (final spot) | 0.0 mm | 90.6 mm short (forward) | D |
| scrub hand: far / near / left / right wall | 0.0 mm each | 99 / 118 / 90 / 110 mm off (mostly +x) | D |
| raised lid's face, right hand / left hand | 0.1 mm | 70 / 54 mm (at feet y -0.06: 38 / 26 mm) | D / B (B / A) |

**Decision:** every required contact has an exact whole-body posture: hand error
<= 0.1 mm, feet planted, COM at the balance reference. So the body can reach them all. The misses are the current
LowReach skill's tracking: the servos sag, its correction is capped at 0.15 rad, and it stops 5-12 cm short or to the
side. The lid-front lift loses the stance during execution. Under AUTHORING s.6 these are class D by execution and
reachable by planning. The scene keeps the holder's toe clearance: the closer spot executed A but leaves 2 cm to the
right toe, and the -3 cm perturbed starts would overlap the toe (hole 6). The scrubbing tolerates the hand's placement
because the hand may hold the long handle anywhere along its length. The items that need these contacts are in
section 4's list. The earlier layout (standard 0.38 m rim, 0.42 m brush in a 0.16 m holder) was worse: the brush grip
lost the stance and every contact was D (reach_v1_layout_feet-0.12.txt, reach_v1_layout_feet-0.02.txt). It was changed to the comfort-height bowl
and the long brush (text.md adaptations 2 and 3).

**Later re-checks (2026-11-16).** Every contact was re-planned with the self-collision planner
(`LowPosturePlanner` clear: self "all", scene, clav_elev <= 20 deg; weights 3-30): every contact <= 10 mm, no
self-penetration, stance valid (lid lip 1.0, scrub x4 0.0, raised-lid face R 1.6, seat lip 5.9, brush grip 6.1 mm;
left raised-lid face re-targeted 6.3 / 6.6 mm at w 10).

**Lid close = top-edge pull (2026-11-16).** A raised lid that leans back (102 deg stop) closes only when its top
edge is pulled toward the person; a push on its face cannot start it. That grip was planned: the fingers hooked over
the top edge, their tips on the back face. Same planner and stance
as above, with the wrist and finger flexions freed. Targets:
- the index, middle and ring distal phalanges touching the lid's back face, the middle tip >= 15 mm below the top edge
  and the others >= 5 mm, the middle tip at the lid's centre line;
- the middle finger's PIP joint over the back top corner (so the finger goes over the edge, not round the side);
- the gripping fingertips are left out of the 5 mm clearance term against the lid (they must touch it); the rest of
  the hand, the arm and the body keep it.

| hand, weight | finger contacts (gap; depth below the top edge) | PIP over the edge | self-penetration | lid penetration | COM vs ankles | feet |
|---|---|---|---|---|---|---|
| left, w 3 | index -0.5 mm, 6.5 mm; middle 0.0 mm, 14.5 mm; ring -3.6 mm, 3.0 mm | 17.3 mm above, 11.1 mm behind the back face (want 13, 10) | none | ring tip 3.6, little finger 1.7 mm | 49.1 mm ahead (ref 48.7), 28.7 mm lateral | 0.04 mm |
| left, w 10 | index -3.6 mm, 5.2 mm; middle 0.2 mm, 20.1 mm; ring -3.6 mm, 4.5 mm | 16.4 above, 11.9 behind | 0.1 mm (ring tip on the little finger) | index and ring tips 3.6 mm | 49.1 ahead, 25.0 lateral | 0.01 mm |
| right, w 10 / 30 (x 0.07) | tips stay on the top edge, 15 mm short | 25-50 mm too high | - | - | - | - |

So a valid planned posture exists for the left hand: every contact error <= 5 mm, the tips 0-4 mm into the lid (as
the accepted face contacts of the re-checks above), no self-penetration at w 3, feet planted, COM at the balance reference. A pull toward
the person presses those tips into the back face, above the hinge, so it closes the lid. Caveats: planner only (no
pull force or execution checked); the posture is at the trunk's range limits (axial rotation 37 deg and side bend 28
deg in total, each segment at its range less 3 deg) and at the 20 deg clavicle-elevation cap, a deep, twisted reach
over the bowl; the right hand found no hook from this stance. The lid-closed event (E7) accepts any body link on the
lid (or on the seat while they touch), so this grip scores.

## 2. Mechanism rigs (scrub_rig.py; a RIG: test forces while the standing body idles; nothing is in the task scene)

**Lid and seat** (tangential force at the front lip, released 3 deg below the raised stop; scrub_rig.json):
- the lid alone at 10 N: up at 1.8 s, rests at its 102 deg stop;
- then the seat at 10 N: rests at 92.5 deg (stop 94);
- the seat with the lid lying on it (together): 8 N and 12 N do not move them; 16 N reaches only 55.8 deg in 6 s. So
  lifting both at once needs > 16 N at the lip (the pair's weight ~2.5 kg at ~0.21 m against a 0.39 m lever, plus
  the soft-close dampers). That is under ADA 309.4's 22.2 N ceiling for operable parts [V], but heavy, so the text
  says so;
- the raised lid pushed forward (4 N) with the seat up: both down 3.4 s after the release, 0.0 deg.

**Brush** (capped PD wrench on the free brush, xfrc at a 250 Hz control tick for the rig only, force cap 25 N; three
bands 3.5 / 8 / 12.5 cm below the rim, two laps each, the head pressed outward with a feed-forward force):

| run | lap s | head-bowl force median / p95 | cells >= 1 pass | >= 2 passes | return |
|---|---|---|---|---|---|
| scrub_rig.json (rim 0.43, long brush, ff 4 N) | 2.5 | 4.2 / 5.2-5.7 N | 95.8 % | 83.3 % | disk on the rim, 0.0 mm, 0.0 deg; holder unmoved |
| scrub_rig_p4_l2.json (rim 0.38, 0.42 m brush, ff 4 N) | 2.0 | 4.2 / 5.2-5.7 N | 97.9 % | 85.4 % | the same |
| scrub_rig_p2_l2.json (rim 0.38, ff 2 N) | 2.0 | 2.5 / - N | 100 % | 95.8 % | the same |

Peak PD force 5.7-7.1 N. A first version swung the brush through the bowl's rim on the way over (tracking error
268 mm) and knocked it off the holder at the return. The path now lifts the head above the rim first (hole-free
geometry; noted for policy authors).

**Rest:** after env.reset() the seat and lid lie at 0.0 deg (an earlier bowl wall stuck 6 mm above the rim deck and
held the seat 2 deg up; fixed). The brush and holder drift 0.0 mm and 0.0 deg over the null run. Audit OK.

## 3. Physics notes

- The bowl is rigid ceramic, dry: no water, no cleaner, no stains. "Scrubbed" is brush-head contact coverage (text.md
  adaptation 4). The bristle head is a ball with a softer contact (solref 0.01 vs the props' 0.004): a stand-in for
  bristle compliance, chosen, not sourced.
- The squeeze bottle is adapted out (a liquid emitter would be a new mechanism).
- The bowl is 12-faceted (ring_of_boxes). The scrub cells sit at the facet centres, so the facet seams are not
  targets.
- Nothing new applies force: a9_toilet's hinges, dampers and QHook (logging only) are unchanged. The bowl is a jointless
  static child body, and the brush head a jointless child of the brush.

## 4. Items no body has passed yet

All of them: no policy has attempted the task. The hard parts are the low two-handed reaches with a stance-keeping
bend (the lid lip at 0.47 m: LowReach loses the stance today), keeping the head pressed on a curved wall while
circling, carrying the brush over the rim, and lowering it into a holder with 1 cm of radial clearance around the head.
