# close_curtains: feasibility (2026-11-14)

Status **pending_physics**, two gaps:
1. **Cloth**: two flex panels attached to sliding rings (the cloth-asset note's curtain entry): MuJoCo 4.0.1 only, and
   the cloth-to-ring attachment needs an audit class (object-internal connect). 2 x 528 = 1056
   vertices at 5 cm: about twice the cloth budget (cost not measured; a coarser 7 cm grid halves it).
2. **Standing**: ADL-100's seated_variant is "no" (the curtains hang from a rod at ~2 m in front of a window). The
   standing body exists as an option but its reach and balance for a two-handed pull at chest height are not
   validated; taskkit's reach check covers seated contacts only.

## 1. Reach (standing; not classified)
The leading edges are grasped at z ~ 1.28 m (chest height), x = +-0.45 m, y = 0.45 m; the shoulders of the standing
SMPL-X neutral are at ~1.42 m (estimate from stature 1.73 m), heels at y = 0 (task.yaml): horizontal distance from the
shoulder ~0.55 m to the start of the pull, ~0.45 m at the end (x = 0). Estimate: arm-only for an adult (arm length
~0.65-0.7 m). To verify with validation/standing_tasks.py reach maps.

## 2. Mechanism rig (after the flip)
- one panel: a 5 N horizontal pull at the leading edge at chest height slides the rings along the rod; the panel
  spreads without lifting off; ring drag 0.5 N per ring (estimate) gives ~4 N for 8 rings;
- at rest, a bunched panel stays bunched (ring friction holds it) and a drawn panel stays drawn.

## 3. Physics notes
- Drapery fabric numbers are estimates (200 g/m^2; no sourced value).
- No bending stiffness: the pleats form only from the ring spacing and gravity, so a drawn panel hangs flatter than
  a real lined drape; coverage is unaffected.
- The window is a wall panel with an opening (a rigid prop, not built yet: `wall_panel` type).

## 4. Items no body has passed yet
All. No standing two-handed manipulation has been run on any task yet.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Core rig (screen_rig.py curtain): the 0.75 x 1.60 m panel hangs from 8 rings that slide on the rod (0.5 N friction loss each, object-internal site connects). It starts bunched to 0.30 m.
- Chest-height pinch (1.30 m): the lead ring moves 1.8 of 45 cm. The limp, no-bending sheet does not pass the pull up to the rings.
- Pinch 12 cm under the rod: the ring moves 39 of 45 cm (87 %), the pull is <= 6.1 N and the panel stays drawn (0 mm drift).
- **Result: FAIL, stays pending_physics.** Gap: a chest-height pull does not draw the panel without bending stiffness (deformable mode) or a stiffened lead hem.


## Top-hem pull screen (2026-11-15, MuJoCo 4.0.1; the top-hem adaptation holds if the pull point is reachable)

- **Reach, geometric estimate (not an IK check).** The standing body's right shoulder sits ~(0.16, +0.09, 1.385) m from
  the heels' midpoint, and its shoulder-to-pinch length is ~0.60 m (wrist 0.51 m below the shoulder at rest, plus
  ~0.09 m of hand). With the heels at y 0 and the panel at y ~0.55:
  - The cloth screen's pull point 12 cm under the rod (z 2.03) is >= 0.79 m from the shoulder: out of reach.
  - z 1.90 is 0.69 m away: still out of reach.
  - With the heels moved to y 0.25 (toes ~8 cm from the panel), z 1.90 is ~0.56 m away: reachable, just; z 2.03
    stays out (0.68 m).
- **Rig** (screen_rig.py curtain, gamma 1/s, pinch 25 cm under the rod at z 1.90, 12 s):
  - the lead ring travels 0.372 of 0.45 m (83 %; the 2.03 m pinch: 87 %);
  - pull <= 5.8 N; 0 mm drift after release; connects <= 0.9 mm;
  - FAIL: under the rig's 90 % rule, and the panel still moves at 0.20 m/s (v60) 10 s after release, even with gamma.
    Cost 10.5 ms/step.
- **Result.** Stays pending_physics. A reachable top-hem pull exists only with the person ~20 cm closer, and it
  closes 83 % of the span; the residual motion after release is unexplained. Next: find which vertices still move
  (the free bottom hem? the ring slides?), try heels at y 0.25 with z 1.90-1.95 and travel 0.40, then an IK reach
  check of the chosen point with the standing body.

## Conversion to a draft (2026-11-16, MuJoCo 4.0.1): pending_physics -> draft

**Scene.** New builders in hoigenbench/sim/objects/a38_curtain.py:
- `a38_curtain_panel` (x 2): an a32_cloth sheet (cloth_graded, gamma 1/s) 0.75 x 1.60 m, 200 g/m^2, 5 cm grid refined to
  1.5 cm around the pinch zone (25 cm under the rod, 4 cm in from the leading edge), 8 rings on passive slide joints
  (0.5 N ring drag, estimate) each holding its top-hem vertex by an object-internal connect; the slide range ends at the
  rod's centre bracket. Start: bunched to 0.30 m in analytic pleats; `episode.init_settle_s: 8` settles it.
- `a38_window_rod`: the wall slab (face y 0.55), a visual window pane, the visual rod, and the window / rod constants.

**Why the fine zone is 1.5 cm, not 0.75 cm (the top-hem screen's open question).** The "panel still moves at 0.20 m/s 10 s after
release" is chatter of the 0.75 cm zone's light vertices: the same pull rig with that zone ends with v60 0.12-0.22 m/s
on the pinch-zone vertices of the lead edge (runs c0, c1), while with a 1.5 cm zone (c3-c7) or a uniform 5 cm grid (c2)
every vertex is still (v60 0.0008-0.0021 m/s, < 0.5 mm moved in 0.6 s) and the ring drift after release is 0.
The two-pad pinch of the hanging sheet still holds at 1.5 cm (c3-c7); at uniform 5 cm it holds too, but the pads'
sideways exit after opening dragged the panel 6.8 cm (c2), which the 1.5 cm zone does not (0.3-3 mm, c3-c7).

**Rig** (curtain_rig.py; runs c*). One panel, the task's
builder parameters, the standard solver; two skin pads (8 N per axis) pinch the hanging leading edge from both faces,
pull it along the rod by a min-jerk path of travel + overshoot in 2 s, hold 1 s, open, move past the edge, back off
toward the room, go down; then the panel hangs alone 10 s. The lead ring's range ends at the centre (c4-c7).

| run | pinch z (m) | overshoot | lead ring travel | lead column end - centre | pull max | v60 alone (end) | drift |
|---|---|---|---|---|---|---|---|
| c3 | 1.90 | 0 | 0.366 (81 %) | -1.8 cm | 6.9 N | 0.0011 m/s | 0 |
| c4 | 1.90 | 0.03 | 0.395 (88 %) | -5.9 cm | 7.5 N | 0.0011 | 0 |
| c5 | 1.90 | 0.06 | 0.424 (94 %) | +0.9 cm | 8.1 N | 0.0013 | 0 |
| c6 | 1.88 | 0.06 | 0.412 (92 %) | -3.7 cm | 8.1 N | 0.0008 | 0 |
| c7 | 1.92 | 0.06 | 0.421 (94 %) | +2.9 cm | 8.2 N | 0.0009 | 0 |

- The rubric's closed() reads the mean x of the whole leading-edge column, which ends within 5 cm of the centre in
  c3 and c5-c7 (c4 at -5.9 cm misses by 0.9 cm). The lead ring lags the hand by 3-8 cm, so a pull of ~6 cm past the
  meeting point is what closes it; the lower edge then hangs at the centre.
- Coverage: with the lead ring 3 cm short, the uncovered triangle at the window's top centre is ~0.5 % of the opening
  (estimate from the lead-edge line), so the 95 % coverage item is not at risk from the lag.
- Not rigged: the two panels together (the second panel is the mirror image; its lead ring meets the first at the
  centre bracket), and the hand's own pinch (the pads stand in for it; the body's pinch on a 1.5 cm hanging-cloth zone
  is not yet shown).

**Reach** (IK, not geometric: the ReachChecker in hoigenbench/validation/standing_tasks.py, skills.kin on the settled
standing body, legs fixed, arm only and arm + bounded spine; curtain_reach.py, runs
reach_Rpt, reach_R015, reach_L015). The goal is the WRIST 10 cm short of the pinch on the shoulder-pinch line,
hand orientation free (the checker's wrap goal, a fingers-down counter grasp, fails everywhere overhead, run reach_R killed):
- heels at y 0.0 (the first stance): at the start x 0.45 the pinch is reachable only to z 1.80 (1.85: 37 mm short); at x
  0.02-0.20 to 1.90 (arm) / 1.95 (trunk).
- heels at y 0.15 (this scene): z 1.90 reachable at x 0.45, 0.40, 0.02 and -0.02 by both hands (arm only, <= 1.1 mm);
  z 1.92 at x 0.45 only with the trunk. At the perturbed extreme x 0.50 the pinch is reachable to z 1.85 (1.88 needs
  the trunk on the left, misses by 9-10 mm on the right): such starts take the edge 2-5 cm lower (c6: 1.88 m works).
- A lower rod was not needed: standing closer brings z 1.90 into reach, and the rod stays 12 cm above the window head.

**Open.** The body's own pinch of the hanging edge at head height and its pull (~8 N) are not run; the standing body's
balance under an overhead 8 N sideways pull is not checked (the standing force study covers 20-60 N at 0.9 m).
