# Feasibility: set_place_setting (ADL-011) - DRAFT

2026-11-14. Body: SMPL-X v1.1 neutral, betas 0, `body: {preset: v3}`, seated as drink_water.

## 1. Reach (kinematic)

Tool: an authoring reach script on hoigenbench/validation/seated_reach.py (same IK, 6 deg joint
margin, keep-outs, classes). Points are the hand part's target in the world frame (m); n = palm normal, f = finger
direction. Kinematics only (no grasp closure, no forces).

| contact | hand / kind | point | n, f | class | shoulder dist |
|---|---|---|---|---|---|
| napkin_pick (near-left corner of the napkin on the plate) | R pinch | (0.243, 0.190, 0.770) | down, +y | A | 0.625 |
| napkin_place (napkin left of the plate spot) | R pinch / L pinch | (-0.185, 0.07, 0.750) | down, +y | A / A | 0.623 / 0.521 |
| fork_pick (handle on the plate) | R pinch | (0.32, 0.140, 0.770) | down, +y | A | 0.596 |
| fork_place (handle on the napkin, fork pointing away) | R pinch / L pinch | (-0.185, 0.10, 0.756) | down, +y | A / A | 0.642 / 0.544 |
| knife_pick | R pinch | (0.31, 0.100, 0.768) | down, +y | A | 0.559 |
| knife_place (right of the plate spot, pointing away) | R pinch | (0.165, 0.10, 0.748) | down, +y | A | 0.547 |
| plate_pick_rim (lateral pinch of the near rim) | R pinch | (0.37, 0.045, 0.761) | down, +y | A | 0.536 |
| plate_pick_side (optional: left rim, palm facing right) | R pinch | (0.25, 0.17, 0.761) | +x, +y | A | 0.611 |
| plate_place_rim (plate centred on the mat) | R pinch | (0.0, 0.050, 0.761) | down, +y | A | 0.521 |

Every required contact is class A (arm only). The pick contacts at the perturbed extremes (s7: +2.4 cm, +19.2 deg; h5:
+1.2 / +1.0 cm, -19.9 deg; h3: +1.0 / +2.9 cm, +19.5 deg) are class A too (napkin corner up to 0.677 m from the
shoulder at h5, elbow at its 6 deg margin). A first try with the utensil place contacts' fingers pointing sideways
(f = +-x) was class D (wrist deviation at its margin): a person lays a utensil pointing away with the fingers along it,
and that is how the contacts are now posed.

## 2. Mechanisms

None (no articulated object, no mechanism hook). Scene check (the body held at
its start for 2 s after reset): every object drifts 0.00 mm and tilts 0.00 deg at the official start; the audit after
reset is clean. The 16 perturbed starts were checked as well.

## 3. Physics notes

- **Rigid stand-ins** (text.md adaptations 4-5): a folded cloth napkin is picked up by gathering soft cloth; the 6 mm
  rigid slab can only be pinched at an edge that overhangs its support (the napkin overhangs the plate's rim at its
  ends). Once laid on the table its edges no longer overhang; the task does not ask to pick it up again.
- **Friction**: object-on-table friction is MuJoCo's max rule (1.0 with the props' mu = 1) everywhere today (an authoring
  lesson); the sourced values (behind an option) would make the plate, napkin and utensils slide more easily.
- **Light objects and the 0.5 N contact threshold**: the utensils weigh 31-34 g; a human pinch holds them with ~1-2 N
  per digit, above the rubric's 0.5 N body-contact threshold, so a light, human-like grip is still seen as a grip.
- **Plate under the rim**: the catalog plate is three stacked solid discs (foot, well, rim); its rim's underside is
  18 mm above the table at the edge, enough for fingertips under a lateral pinch.

## 4. Items no body has passed yet

No body or policy has attempted the task: every item from E2 (napkin lifted) on is unverified on a body. Expected hard
parts, in order: (1) the napkin slab pinch at its overhang (thin flat object; the flat and precision grasp families
are the closest benches); (2) picking a utensil off the plate's flat top (precision family; earlier bench rates were low);
(3) the quarter turn of each utensil during the carry (wrist / forearm rotation; no regrasp is asked); (4) a one-hand
lateral-pinch lift of a 279 g, 26 cm plate (torque about the pinch: 0.279 kg x 9.81 x 0.129 m = 0.35 N m, derived).
None is shown infeasible.
