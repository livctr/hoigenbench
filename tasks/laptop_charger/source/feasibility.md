# Feasibility: laptop_charger (ADL-098), 2026-11-14. STATUS pending_physics

## 1. Reach (taskkit.reach on source/reach.yaml; taskcheck)

| contact | point (m) | class |
|---|---|---|
| right fingertip under the lid's front edge | (0.08, 0.040, 0.748) | **A** |
| right palm pushing the upright lid on back (top edge) | (0.08, 0.2575, 0.95) | **B** |
| right palm on the lid's back face at 110 deg, mid-height | (0.08, 0.295, 0.86) | **B** |
| left pinch of the plug on the table | (-0.181, 0.12, 0.744) | **A** |
| left pinch of the plug seated in the port | (-0.083, 0.15, 0.744) | **A** |

Pushing the lid past upright needs a moderate lean (class B: 0.66-0.72 m from the right shoulder), as a seated person
leans a little to open a laptop. The laptop sits with its front edge 4 cm in from the table edge: with it 10 cm further
back the 110 deg lid was out of arm's reach (0.81 m, by geometry before the solve). The port is on the laptop's left side,
so the left hand inserts the plug.

## 2. Mechanisms

- **Lid hinge (builds now)**: a2b_devices.py `laptop_hinged` (MacBook Air 13 in M2 dimensions and mass [V]; hinge
  friction 0.55 N m, lid 0.45 kg, range 0-135 deg [E]). An authoring rig
  (standalone, noslip 10 as in the task; a rig, not a demo: an
  external force on the lid's front edge):

  | test | result |
  |---|---|
  | closed lid at rest, 1 s | 0.00 deg |
  | vertical force at the front edge, ramped and held 1.5 s | 3 N 0.0 deg, 4 N 0.1, 4.5 N 1.1, **5 N 34 deg**, 6 N 71 deg (predicted break 4.7 N) |
  | the base during the lift | never left the table (z 0.7400) |
  | lid set at 20 / 60 / 90 / 110 / 125 deg and left 2 s | drift <= 0.001 deg at every angle |

  So the lid opens with a ~5 N fingertip lift (the sum of the hinge friction and the lid's weight moment), stays where
  it is let go, and the base stays down (its 0.83 N m tipping moment exceeds the hinge's 0.55 N m). Without noslip the
  frictionloss creeps: the first rig run, without it, crept 1-5 deg at 3-4.5 N.
- **Cable and plug: PENDING** (as phone_charger: a 1D flexcomp cord, MuJoCo >= 4.0.1; the composite cable is removed
  in 4.0). The plug, port cavity and retention plan are phone_charger's (a2b_devices.py PLUG; port 9.45 x 3.6 x
  7.0 mm with a 1 mm lead-in). A rigid-link cable on 3.14 is the alternative offered in phone_charger's feasibility.

## 3. Physics notes

- The hinge friction and the lid's mass split are estimates bounded by two physical constraints (hold the lid, let
  one hand open it without lifting the base); a measured laptop hinge torque would replace them.
- The port is in the middle of the left side (real: ~25 mm from the back) and looser than real (text.md adaptation 2).

## 4. Items no body has passed yet

All of them. The lid half can be attempted now; the plug half waits for the cord.

## Note, 2026-11-21

The plug + cord builder `usb_c_cable` (r7_usb_cable.py) and the opt-in `retention:` leaves now exist for
laptop_hinged too (port on the base's -x side; leaves fit under the 1.45 mm top wall). Not rigged here yet: see
phone_charger's feasibility.md for the plug rig, its model limits and the next steps.

## Rig, 2026-11-21: lid and plug rigged by contact; scene built; taskcheck READY except the fakes (source/rubric.md section 9)

- **Lid** (an authoring rig): a fingertip (cylinder r 2.5 mm, force-capped x/y/z carrier)
  slides under the 3 mm front overhang, lifts the lid and follows its inner face along the hinge arc (target 1 mm into
  the face, the cap sets the push), backs off along the face normal: caps 6 / 8 N, end 102 / 112 / 118 deg, sweep
  1.6-3.5 s: the lid opens to the target and STAYS there after the let-go (0 deg/s for 2 s: the hinge's 0.55 N m friction
  holds it), peak lid speed 85-131 deg/s (LID_SPEED_FULL 180), base moved <= 0.11 mm with no steadying hand, finger-lid
  <= 11 N (the finger also braces on the base's front face, <= 7.3 N). Cap 5 N does not lift it (needs ~4.7 N at the
  edge: (0.47 + 0.55) N m / 0.218 m), as expected.
- **Plug** (phone_charger's charger rig, task=laptop_charger, the phone's fixes: lead_cut, port_depth 6.5 mm,
  retention leaves, brick anchor; runs L_*, L2_*): 8/8 variants seat and stay seated after the release (push
  up to 10 N, mu 0.3 / 0.5, approach 0.8 mm off either way, yaw 2 deg; end 6.49-6.55 mm vs bar 5.985, laptop moved
  <= 0.6 mm). The rig's pinch stands in for the task's LEFT hand; its steadying pad pressed the closed lid (the plug run
  had the lid closed; the port is on the base's side, below the lid).
- **Scene change** (task.yaml): laptop params {retention: {preload: 6.0}, lead_cut: true,
  port_depth: 0.0065}; plug moved from pending_objects to objects (usb_c_cable, length 0.85 (0.75 was 1 mm short for
  start h6), far_end [-0.35, 0.752], anchor brick). Rest log rewritten. Checks:
  audit OK, objects rest, real null 0.00, starts 16/16, reach lid_front_R A, lid_90_top_R B,
  lid_110_mid_R B, plug_pick_L A, plug_port_L A on body v4.
- **Fakes**: rest() reads the built plug (source/rubric.md section 9), tested: null 0.00,
  success 100, exploits 14/14, tests 18/18.
