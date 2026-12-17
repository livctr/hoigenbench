# produce_to_crisper: feasibility (DRAFT)

## 1. Reach (the standing IK reach check, replacing a sphere screen)

Tool: hoigenbench/validation/standing_tasks.py ReachChecker (skills.kin on the settled standing pose, legs fixed,
keep-outs = body + counter; A = arm only, B = arm + trunk within skills.standing.TRUNK_BOX_DEG, D = neither).
NOT modelled: the refrigerator cabinet and the door leaf as
keep-outs, an ankle lean, a hip-hinge reach.

**The original stance (heels (0.20, -0.28)) fails:** the door handle (wrap of the vertical bar) D at 0-60 deg (the bar
is 0.19 m in front of the ankles; the standing body's door band is 0.30-0.55 m); apple1 (0.26, 0.12) D (26 mm short), the lettuce
(0.10, 0.10) D (12 mm); apple releases near the crisper floor D everywhere tested.

**New layout: heels (0.20, -0.36); lettuce (0.12, 0.10), apple1 (0.24, 0.20), apple2 (0.32, 0.13).**
**v6 (2026-12-03): apple2 at (0.30, 0.07).** The "y <= 0.08 near x 0.3 is D" row below is the
upright equator-grasp IK; the reference picks apple2 by a top pinch from the 40 deg forward bend it keeps after the crisper
pull, and that reach is measured: 3 of 3 picks on the dev panel, forearm >= 40 mm off the fridge.

| contact (right hand) | class | note |
|---|---|---|
| door handle, wrist 7 cm in front of the bar, door 0 / 10 / 20 / 30 deg | A / A / A / B | position check (orientation free) |
| door handle, door 40 / 50 / 60 deg | D | 6-26 cm short: beyond ~30 deg the door must coast or be pushed by its edge |
| door handle, wrap of the bar, door 0 / 45 deg | A / A | the wrap model's fixed approach fails at 20-30 deg (model limit) |
| crisper lip (lever grip), drawer 0 / 25 cm out | B / A | |
| lettuce on the counter (0.10-0.20, 0.12-0.18) | A | all 5 spots |
| apple1 (0.24, 0.20) and corners (0.21, 0.17) / (0.27, 0.23); apple2 (0.32, 0.13) and corners (0.29, 0.10) / (0.35, 0.10) / (0.35, 0.16); lettuce (0.12, 0.10) and corners (0.09, 0.08) / (0.15, 0.13) | B, A, B; A, A, A, A; A, A, A | apples at y <= 0.08 near x 0.3 are D (6-18 mm short) |
| lettuce released 3 cm above the crisper floor, (0.54, 0.06) / (0.58, 0.12) | A / A | drawer 25 cm out |
| apple released at the allowed 8 cm drop, x 0.50-0.62, y 0.00-0.16 | A-B (8 of 9), D at (0.50, 0.00) | an apple held at its equator near the floor (3 cm) is D everywhere: the 0.80 m drawer floor is at the standing body's low limit |

Reading: every required contact has an A-B posture at the new stance, with two limits stated in the text's readings:
the door is pulled by its handle to ~30 deg and must swing on (released moving) or be pushed by its edge to reach the
45 deg that frees the crisper; produce is released a few cm above the drawer floor (allowed: reading 3, CHOICE 5's
8 cm). Counter spots also checked at their +-3 cm corners (all A-B); the fridge contacts at the official layout only.

## 2. Mechanism rig (shared with milk_to_fridge)

Door opens at 48 N at the handle (gasket), self-closes from <= 13 deg, stays where left beyond. The crisper is blocked
by the door's bins with the door closed (2 cm), opens fully at 6.4 N with the door at 45 or 90 deg.

## 2b. Status pending_physics (2026-11-14)

Measured on the standing body with force pulses at a 1.0 m grip: a 48 N pull for
0.2 s is lost (step back after the release, also with a 20 mm lean back); 48 N for 0.5 s lost; 40 N for 0.5 s and 30 N
for 1.0 s with a lean back lost at the release. The gasket's breakaway with its sudden release is outside the standing
envelope today; the gap is the balance controller's missing feed-forward (anticipatory postural adjustment), not the
task. The gasket stays at its sourced value.

## 3. Physics notes and risks

- The door's breakaway (40-48 N) against the standing body's sustained-pull limit (~25-30 N with a lean, measured): as
  milk_to_fridge.
- The catalog's spherical apple rolled 9-16 cm on the counter with no action (taskcheck); the task uses an oblate
  apple (catalog.d/A6.yaml apple_oblate, an estimate of the shape).
- Rigid produce: a lettuce's leaves give, an apple's skin is slippery when cold; neither is modelled.

## 4. Items no body has passed yet

All. Most at risk: the door to >= 45 deg with the stance kept (E1), the class-B pull on the crisper lip past the
cabinet's side wall (E2), three one-handed transfers into a drawer at hip height (E4).

## Rig, 2026-11-21: every success-gating interaction rigged, no glue

**Scene change (task.yaml version 2):** `balance: v2` declared (as every standing task since 2026-11-14);
nothing else. `hgb taskcheck produce_to_crisper --write-rest --starts` run.

**Rig** fridge_chain_rig.py (`produce`; shared with milk_to_fridge, see its rig section for the
hands): the task's own builders and params (counter 0.91, refrigerator with its hooks, lettuce 0.54 kg, two apples
0.182 kg), the task's physics, no body, no xfrc on any task object. H = one skin pad on force-capped servos (70 N),
G = two skin pads (friction 0.7, squeeze 25 N; pads 0.20 m apart open). Checks mirror E1-E6 (inside = lowest point in
the drawer's moving interior box and touching the drawer or an item that is inside; let-go height vs rest).

| run | E1 door >= 45 | E2 crisper >= 15 cm | E3 first in | E4 all in | E5 pushed in | E6 closed | let-go drops (m) |
|---|---|---|---|---|---|---|---|
| p_ref (open2 46, 10 deg/s) | 10.09 s (door stops at 48.1) | 16.18 (0.247 m out) | 27.49 | 48.89 | 55.79 | 60.37 | 0.029 / 0.030 / 0.029 |
| p_ref_mu5 (friction 0.5, 20 N) | yes (48.2) | yes | yes | yes | yes | yes | same |
| p_final / p_final_mu5 / p_final_o60 / p_base / p_rel6 | all six (door 59-91 deg) | | | | | | <= 0.06 |

Program: hook behind the handle bar, pull along the arc to 30 deg (as milk); the pad then pushes the door's inner face
beyond the bins' free end (door-frame (-0.725, 0.085, 1.20)), paced at 10 deg/s to 46 deg, and the door coasts to
48 deg (hinge friction stops it). The pad hooks over the left crisper's front panel (inside the box, behind the front)
and pulls it 0.25 m out (the 6.4 N slide force, section 2's rig; contact on the drawer when it moved 1 cm: yes). G picks the
lettuce and the apples off the counter at their equators (apples 4.7 cm up so the pads clear the counter), carries each
in front of the cabinet's side wall, lowers it to 3 cm above the drawer floor and lets go (drops 2.9-3.0 cm, limit 8);
H pushes the drawer front to its stop (q 0.0), then closes the door by the outer face 2 cm from the free edge. No item
touches the floor; at the end all three are inside the closed drawer.

**Reach (standing ReachChecker, heels (0.20, -0.36), right hand):** inner-face
push from 30 to 60 deg: A at 30 / 40 / 50 / 60 deg; free-edge closing grip: A from 55 deg down to 10 deg, B at 58, D at
60 (so the door must be left <= ~55 deg: the rig's paced push leaves it at 48). Section 1's table covers the handle to
30 deg, the crisper lip (B / A at 0 / 25 cm out), the counter spots and the releases.

**Balance (body):** a fridge balance study at this stance with v2: door
breakaway (51-61 N) with the stance kept 16 / 16, no lean. Produce loads are <= 0.54 kg. The section 2b blocker (v1)
is resolved by v2.

**Not shown:** a body run of the chain (no standing policy yet); the rig's hands are pads. Body v4 (shoulder): re-run
the reach check.

## Body v4 reach re-check, 2026-11-21

Body v4 (the default then), heels (0.20, -0.36). **Every contact the reference rig uses (rig_p_ref: open2 46,
door pushed to 48.1 deg) keeps an A/B class:** handle (wrist 7 cm) 0-20 deg A, 30 deg B; inner-face push 30-60 deg A;
free-edge close grip 10-52 deg A (48 deg used); crisper lip 0 cm B, 25 cm A; lettuce 3 cm over the crisper floor A;
apple 8 cm drops 8 of 9 A/B (D at (0.50, 0.00), as v3); counter lettuce (0.12, 0.10) + corners A, apple1 (0.24, 0.20)
B + corners A/B, apple2 (0.32, 0.13) + corners A. Changes v3 -> v4: close grip 55 deg A -> B, 58 deg B -> D, so the
"door left at <= 55 deg" limit above still holds (B at 55); improvements: crisper apple (0.62, 0.0) D -> B, counter
apple (0.34, 0.2) B -> A. rig_p_final (open2 50 -> 59.7 deg) was already D for the close grip on v3; the reference is
rig_p_ref. The L1 rig evidence stands on v4.
