# dog_food_bowl (ADL-026): feasibility

2026-11-15, MuJoCo 4.0.1.

## 1. Reach (source/reach.yaml; taskcheck)

Contacts: the lid's tab lifted (either hand; declared for the right hand 3 cm right of the tab's centre); the open
lid's top edge brought down by the left hand; the scoop's handle where it lies on the pile, the dig pose (45 deg
front-down at the pile's right half), the carry over the bowl and the pour (60 deg front-down) by the right hand.

First layout (bin front face 10 cm onto the table; taskcheck 2026-11-15):
lid_tab_open B, lid_close_top B, scoop_handle_rest **C*** (the handle lies 4 cm under the rim;
with the bin 0.10-0.12 m left of centre it was D), scoop_dig A, scoop_over_bowl A, scoop_pour A.

**2026-11-15: the bin 2.5 cm nearer** (on_table y 0.075; every bin contact and keep-out box shifted -0.025 in
y): scoop_handle_rest **A**, scoop_dig A, lid_close_top A; the left-hand
lid tab at the tab's centre became C*, the right hand 3-4 cm right of centre on the 8 cm tab is B (text reading 1:
either hand). The checker is not monotone in the shift (1.5 cm read the handle D, 3.5 cm B): the reach checker's IK local minima.
The classes of record are taskcheck's. The bin (centred,
x 0) has its front face 7.5 cm onto the table and its rim 0.90 m high; the open lid stands at the bin's back edge
(y 0.22-0.24) up to 1.07 m.

**2026-11-15: the cup scoop** (source/rubric.md, rubric changes). The cup stands upright on the pile at bin (-0.045, 0.081), its
handle toward the right wall; settled base (-0.0445, 0.1558, 0.8217), tilt 3.5 deg; pile top 0.817, rim 0.90. New
scoop contacts (taskcheck): the resting handle (thumb on top, 1.2 cm from its tip) A
(a power grip on the flat handle B); the rig's sweep (mirrored toward the front-right corner, the hand pinching the
raised handle 1 cm from its top) A / A / A at its start, middle and end; over the bowl A; the pour rolled about the
handle A, tipped away A. The lid contacts are unchanged.

## 2. Mechanism rigs

Two rigs, validation only (a PD torque on the lid hinge and a force-capped PD wrench on the scoop stand in for the hands;
nothing of it is in the task):

- a kibble rig (with the body, the real scene):
  - lid: opened by the PD to 84 deg and released: 84 deg 1 s later (lidded_box's frictionloss holds it); closed by the PD to
    0.25 deg.
  - first versions of this rig were invalid (an explicit torque PD unstable on a 60 g scoop; then the quaternion error
    applied in the wrong frame): they threw the pile. Kept only for the lid numbers and the cost.
- a kibble bench (no body: the same bin, settled pile, scoop and solver options; a
  bowl stand-in). Plunge-and-roll scoop (front edge 45 deg down, 7 cm along the scoop's front into
  the pile, roll to 15-30 deg front-up in 2 s, lift out keeping the handle inside the wall, carry, tip 100 deg):
  - with a stiff hand (1500 N/m, 40 N cap) 20-42 of 560 pieces were thrown out of the bin (kibble solref 0.004; 21 at
    0.010): numerical pops of 1.35 g pieces squeezed between the scoop and the pile;
  - with a compliant hand (300 N/m, rotation 60 rad/s, 20 N cap), kibble solref 0.010 (the value built): 0 pieces
    thrown; the plunge takes in 19-24 pieces (39-49 % of a level scoop, 49 pieces), the roll and lift keep 4-8
    (8-16 %); the carried pieces all pour into the bowl (5 / 5, 0 spilled);
  - rolling friction (condim 6, 0.001-0.003 m) made the pile too stiff to plunge into (3-7 pieces) and cost 2x: not used.

**Open item (stated): a scoopful (E4: >= 25 % of a level scoop held out of the bin) is NOT shown by the rig.** The
rig's scripted plunge-and-roll keeps 8-16 %. Spheres roll off the scoop's open front and over its 35 mm walls as it
levels (a sphere pile has a lower angle of repose than kibble). Untested: a drag along the bin floor into a wall, a
deeper plunge, a slower roll, a scoop with a front lip (a real product variant). Until one is shown, E4 and everything
after it is an item no body or rig has passed.

## 3. Physics notes

- Kibble: 560 rigid spheres r 8 mm (1.35 g each), sliding friction 0.5, condim 3, priority 2 (their contact parameters
  govern), solref 0.010 1. Spheres stand in for discs / kidney shapes (text.md adaptation 3).
- Cost (4.0.1, one core): ~10 ms per physics step at rest with the body (rest run 0.31x real time); 12-25 ms while
  scooping (with the body, iterations 300: 20-25 ms; iterations 100: 12-13 ms). The task keeps AUTHORING's iterations
  300 for particles. A 60 s episode is ~5-12 min of wall time.
- The pile and the scoop's start are a cached settle (a20_kibble.py), rest drift < 0.1 mm over the null run.
- Light parts: 1.35 g pieces are pressed only by the scoop under a hand's force; with the compliant rig hand nothing
  tunnelled or was thrown. A stiff, fast hand can still make pieces pop (above).

## 4. Items no body has passed yet

Every item after E2 (lid opened): no body policy has attempted the task. E4 (a scoopful) is not shown by a rig either
(section 2).

**A cup-type scoop holds a scoopful (rig, 2026-11-15; IN THIS TASK since the cup-scoop change).**
A rice rig with this task's kibble (r 8 mm, 630 kg/m3, mu 0.5, solref 0.010, 560 pieces, bin
interior 0.20 x 0.15 m; pile top 7.2 cm) and the catalog's 1-cup measuring cup (a closed cup with a flat handle, as
many pet-food scoops are): mouth-sideways (85 deg), axis 1 cm under the pile's surface, swept 13 cm (commanded) along
the bin's diagonal, rolled upright in the pile, lifted out: **75-76 pieces lifted (18-19 heaped above the rim), 63
after a strike-off, 63 poured into a pot stand-in, at both a 30 N and a 20 N cap**
(the cup's geometric level count is 58). E4 needs 25 % of this task's open scoop (13 of 50). So the
gap is the open-front scoop shape, not the kibble physics: the scoop can be swapped for a cup-type scoop
(builder option in a20_kibble.py from the catalog's measuring_cup_1cup, a cylindrical interior in the rubric's
in-scoop count, the fakes' pour geometry, the resting handle's reach) and the task moved to draft with that rig.

**2026-11-15: the cup scoop is in the task, and LEVEL_N comes from its strike-off rig.** Same rig and path
(rice rig --mode side --r 0.008 --n 560 --W 0.2 --D 0.15 --H 0.148 --mu 0.5 --rho 630 --tc 0.01 --tilt 85 --u0 0.09
--drag 0.13 --zax -0.01 --rollz 0.03 --tlift 1.5 --fcap 30) on two more pile seeds, and the poured reference:

| run | pile seed | cap | in the cup at the lift (heap) | after the strike-off | poured | elsewhere | run set |
|---|---|---|---|---|---|---|---|
| scoop | 0 | 30 N | 76 (19) | 63 | 63 | 13 | first |
| scoop | 0 | 20 N | 75 (18) | 63 | 63 | 13 | first |
| scoop | 1 | 30 N | 76 (18) | 64 | 64 | 12 | calibration |
| scoop | 2 | 30 N | 77 (21) | 64 | 64 | 14 | calibration |
| poured reference (no scoop) | 0 | - | 75 (22) | 57 | - | - | calibration |

LEVEL_N = 64 (median of the three seeds at 30 N). "elsewhere" is the strike-off: the rig's finger sweeps the heap off
outside the rig's canister (in the task the heap falls back into the bin or onto the table; X4 judges it). Peak push
30 N (the cap) in the sweep, as in rice_to_pot. Cost: 8-10 ms/step at rest, 24-31 ms/step while sweeping (seed 1).
E4 needs 16 pieces (25 % of 64): the rig lifts 75-77. No body policy has attempted the task (E3 onward); the rig's
hand stand-in is a force-capped PD wrench, not the body's grasp.
