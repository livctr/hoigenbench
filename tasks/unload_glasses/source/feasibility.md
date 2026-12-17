# unload_glasses: feasibility (status pending_physics)

## 1. The missing capability

The glasses stand in the top rack 0.506 m above the floor (their bases up at ~0.59 m); pulled out 0.30 m, the front row
is ~0.15-0.30 m in front of the counter line and to the person's right (the rack is beside, not in front of, a person who
must stand clear of the open door). From the standing pose (heels at (-0.30, -0.30)) the right palm would have to reach
~0.75 m below and ~0.5 m out from the shoulder: class C-D (a sphere screen; descriptive).
**Standing-body check:** a straight-leg stoop is lost at 29-45 deg of hip flexion; with a knee bend the stance
holds hip 60 / knee 30 deg, hands ~0.55 m high ~0.3 m ahead of the toes, but no skill makes that posture and the
monitor's FALL_DROP_M (0.15 m COM drop, chosen) calls a deeper squat a fall. Needed: a balanced squat / stoop skill
(and FALL_DROP_M revisited), plus a reach to the side. The cabinet shelf (1.40 m,
0.30-0.60 m into the counter) is class A-B from the same stance.

## 2. Mechanism rigs

- Dishwasher (a standalone rig): the door stays latched at rest (a
  first version's rack bars poked through the door line and pushed it open; fixed: the racks start 4 cm in); let go at
  30 deg the door falls open to horizontal (the counterbalance spring holds 60 % of its weight moment: it drops, as an
  under-sprung door does).
- The wall cabinet is the cabinet_door fixture (rigged with the handle grasps).
- Scene (hgb taskcheck): builds; audit clean (4 mechanism hooks allowed).

## 3. Items no body has passed yet

All; none can be attempted honestly until the deep-reach capability exists. Fakes test the rubric (tests/).

## Standing scoping, 2026-11-21: NOT L1 yet

Section 1 predates `balance: v2` + `LowReach` (standing body v2). The task declares `balance: v2` (task.yaml version 2; taskcheck --write-rest --starts READY).
LowReach + Rise to the glasses' grasp points from this stance (heels (-0.12, -0.30)), generic standing env (no
dishwasher keep-outs), 0.25 kg at the hand (an authoring script).
glass1 palm target (0.30, -0.04, 0.56): stance kept (margin 25 mm, COM down 202 mm) but the palm ends at (0.364,
-0.158, 0.53), **141 mm off**; glass2 (0.48, -0.04, 0.56): kept, palm (0.519, -0.090, 0.53), **74 mm off**. The palm
falls short forward (y) by 5-12 cm: the targets sit 0.42-0.60 m right of the stance and ahead of the toes, outside
what LowReach reaches today. Next: a stance / layout change (closer, within the door's clearance) or more planner reach,
then a rack-pull / glass-pick / shelf-place rig (dishwasher door and racks: the rigs of section 2).

## Stance scoping (2026-11-21): backing the stance off does not fix the reach
LowReach + Rise (balance v2, generic env, 0.25 kg) to the glasses' palm targets (0.30 / 0.48, -0.035, 0.56) from heels
(-0.12, -0.45): 174 / 90 mm; from (0.0, -0.45): 93 / 175 mm (stance kept; palm short forward, ends at y -0.09..-0.18, and
3-7 cm too far right). So the misses are not the stance distance. Next:
LowReach's palm feedback (corr_mode "palm", corr_iters > 1) or lower grasp heights; then a layout change if still short.

## Glass rig 1 + reach (2026-11-21): every success-gating interaction rigged (2/2), reach partly shown; NOT L1 yet
**Rig** ug_rig.py (authoring rig, not released; no body, no glue, no xfrc, no state set; the task's own builders; rig H = a
flat skin finger plate 6 x 0.6 x 4 cm on an x/y/z + yaw + roll carrier, kp 20000, cap 70 N/axis; G = two skin pads
on x/y/z + pitch). Runs r4_1 (door_rel 12, shelf y 0.36), r4_2 (15, 0.34): **both pass the whole chain**: door
pulled past the latch (24.5 N on the finger when it gives) to 12/15 deg, let go, falls open to 90 (E1); upper rack
pulled by its bar to 0.242 m (E2); cabinet handle pulled to 80 deg, coasts to 75 (E3); each glass lifted 15 cm off
its peg (rim over the rack's front wall: at 10 cm the glass hit the wall and dragged the rack 8 cm), turned upright,
carried into the cabinet, set on the shelf: tilt 0.0 deg, resting on the carcass only, released (X1 x2, nothing
dropped); rack pushed in to 0.000 (X2); cabinet pushed shut along the arc to 0.0 deg (catch) (X4); door lifted from
horizontal by the finger under its front face 0.22 m from the hinge (x 0.13), 1.5 s, to 0.0 deg (X3).
Rig lessons: a 3.5 mm capsule rides over / under the 9 mm door bar (use a flat plate); after the latch gives, the
hand must leave along the leaf (bar-face gap) or it slams the door back shut; push doors with a small lead on a
rate-limited arc (a 3 cm lead tunnelled the plate through the 19 mm cabinet leaf).
**Reach (body v4, task stance (-0.12, -0.30), unchanged)**: glasses: LowReach with `correct=False` puts the palm
31 / 38 mm from (0.30 / 0.48, -0.035, 0.56), a steady sag (2.6-3.6 cm low, 1.5 cm short); aiming 3 cm high gives
13.6 / 11.7 mm from the real targets, stance kept (runs g1_h0z, g2_h0z). The default
one-step joint correction caused the scoping runs' 74-175 mm misses; `corr_mode="palm"` (2-4 steps) falls 4/4. Door lift
start (0.08, -0.265, 0.15), beside the right foot: palm 13-16 mm, stance kept (dc1, dc3); holding a 30-44 N downward
hand load there 2.3 s: kept; Rise with that load: lost (step_forward, dcT1/dcT2) -> a load-aware rise / arc-following
lift skill is missing. Standing ReachChecker (ug_reach.py / ug_reach.json): cabinet handle closed A; outer face push
to close at 60/30/10 deg A; glass on the shelf y 0.32 A, y 0.40 B; **dishwasher door bar D** (lever, 14 mm at 0 deg,
60 at 15 deg); **cabinet handle at 30-80 deg D** (lever); upper rack bar D standing (needs LowReach; not run).
**Open for L1**: (1) door bar reach (LowReach / lean, or 'point' / hook grip check); (2) cabinet: rig a release at
~35-40 deg (coast; door 3.47 kg, friction 0.1 N m: ~65 deg/s at release) or an inner-face push, since the handle is
D past 30 deg; (3) LowReach run to the rack bar (0.25-0.28, 0.0, 0.62); (4) measure the door-lift force with a ramped
lead (the rig ran at the 70 N/axis cap; static estimate (8.5 + 1) N m / 0.22 m = 43 N).

## Glass rig 2 + reach (2026-11-21): every success-gating interaction rigged (2/2) and reached on body v4; ready for an L1 review
**Rig** ug_rig3.py (authoring rig, not released; glass rig 1's ug_rig.py + the fixes below; same stand-ins: H flat skin finger
plate on capped servos, G two skin pads; no body, no glue, no xfrc, no state set; the task's own builders). Final runs
**v3** (door_rel 15, cab_rate 60, shelf y 0.36) and **v4** (door_rel 12, cab_rate 90, y 0.34), both all checks pass:
door pulled past the latch (24.5 N) and let go at 15 / 12 deg, falls to 90 (E1; last finger contact 0.024 s before the
3 deg crossing, inside the rubric's 6-frame look-back); upper rack 0.242 m (E2); cabinet door pulled by its handle round
its arc to 78.5 / 77.3 deg (E3; finger on the handle the whole way, contact at the 3 deg crossing); both glasses
upright on the shelf (tilt 0.0, carcass contact only, released) (X1, X5); rack pushed in by its front bar to 0.000 (X2);
cabinet pushed shut on its outer face to 0.0 (X4); door lifted from horizontal to 0.0 (X3).
Fixes vs glass rig 1: (1) cabinet grip: rig 1's finger sat at the bar's bottom end on the lower post (z servo at its 70 N cap
the whole pull); now the plate goes in behind the bar between the posts (3.5 cm up), from the free-edge side, and the
hand follows the handle round the arc on a minimum-jerk angle profile (`cab_mode=arc`; `flick` / `flickpush` modes are
in the script but not used); (2) rack pushed in by its bar (`rack_push=bar`, x 0.28), as a person would; (3) door
lift: the arc starts 0.3 s after the finger meets the face and the finger presses 1 mm (`lift_lead`), arc lead <= 0.6
deg; **lift force measured**: finger-door contact normal median 31 N, 0.1 s-mean peak 64 N (near horizontal, r 0.22 m
from the hinge; ~60-65 N at 75-90 deg falling to ~30-40 N by 45 deg; runs l4-l6: lift_rate 15 / r 0.30 give medians
38 / 24 N, 0.1 s peaks 62 / 67 N). Rig-servo artefacts: rack_push / cab_close / door_pull reach the 70 N cap only where
the position target ends past a stop or catch (not needed to move the part).
**Reach (body v4, task stance (-0.12, -0.30), unchanged)** (authoring scripts, not released):
- Door bar: standing ReachChecker with oriented grips (ug_reach2.py): a hook grip (fingers down over the bar, palm to
  the door) is **B** at 0 deg (2 and 5 cm in from the bar's end) and at 6 deg (2 cm in), D at 12 deg (15 mm); LowReach
  palm to the bar (dw_palm.py, correct=False): closed (0.24, -0.095, 0.80) **9.3 mm**, door 15 deg (0.24, -0.265, 0.77)
  **5.6 mm**, stance kept (COM drop 20 / 54 mm). The door must reach ~11-12 deg to fall open (counterbalance + 1 N m
  friction), so the pull ends with a slight knee bend.
- Upper rack bar: LowReach palm (0.26, 0.005, 0.64) ends 3.7 cm in front of the bar at its height (29.6 mm from the
  aim); pulled 0.22 m: 16.5 mm; push-in aim (0.27, 0.025, 0.665): palm 9 mm in front of the bar's face, 2.9 cm above
  its centre (rb0 / rb22 / rbP.json); stance kept.
- **Cabinet = LEFT hand** (text.md: "With the left hand they open the wall cabinet's door ... the left hand closes the
  cabinet door"; glass rig 1 checked the right hand, D past 30 deg). Left handshake / hook grip on the vertical bar, 3.5 cm up,
  turned with the door, approach + tilt + roll search (ug_reach5.py WIDE=1): **A at 0, 10, 20, 30, 45, 60, 75, 80, 85
  deg** (best rolls 50-70 deg about the forearm; ug_reach5.json, ug_reach5w.json, ug_reach5w2.json); the narrow search
  (roll +-30) is D past 20-30 deg (ug_reach4/5.json). Left palm on the outer face 4 cm from the free edge to push it
  shut: A at 5-80 deg (B at 5-10 deg, z 1.50) (ug_reach4.json).
- Glasses and shelf: glass rig 1 (LowReach aim-high 12-14 mm; shelf A/B). Door lift start: glass rig 1 dc1/dc3 13-16 mm.
**Open (not L1-blocking, for L3):** holding the door near horizontal while rising, ~14 N at the bar
(corrected 2026-11-25; the earlier "~60 N" was the leaf's whole weight, not the lift force: measured on the model at
90 deg, gravity moment 22.3 N m - spring 12.7 N m (8.09 N m/rad) = 9.5 N m net -> 14 N to hold at the bar (r 0.68 m),
15.5 N to start lifting with the 1 N m hinge friction; 43 N only at r 0.22 m, glass rig 1's rig point) is a harness gap (glass rig 1: the
squat holds 30-44 N 2.3 s, Rise with it steps forward); C3 / C4 force credit will be partial at that lift force; E1 needs
the hand on the bar when the door passes 3 deg (the latch snaps it off the finger: pull slowly, keep the hand on).

**Door bar (task v3, 2026-11-25):** the finger gap behind the door bar is 27 mm (was 21 mm, unsourced);
bar axis 36 mm in front of the door face. Reach rows above were taken on the 21 mm bar (the bar is 6 mm nearer the person now).
