# Feasibility: phone_charger (ADL-021), 2026-11-14. STATUS pending_physics

## 1. Reach (taskkit.reach on source/reach.yaml; taskcheck)

| contact | point (m) | class |
|---|---|---|
| left fingers on the phone's edges (steadying) | (-0.03, 0.22, 0.744) | **A** |
| right pinch of the plug lying on the table | (0.211, 0.18, 0.744) | **A** |
| right pinch of the plug seated in the port | (0.065, 0.22, 0.744) | **A** |

A flat left palm on the phone was class B-D (the hand 1.8 cm above the table top) and a fingertip press class B; the
text therefore says "fingers on its face or edges" and the reach file uses the edge grip (A).

## 2. Mechanisms

- **The phone and its port build now** (hoigenbench/sim/objects/a2b_devices.py `phone_port`): iPhone 15 slab with a
  9.45 x 3.6 x 7.0 mm cavity and a 1 mm lead-in; scene builds, audit OK, rests (taskcheck).
- **The cable and plug are PENDING.** The planned cable is a 1D flexcomp cord with edge equality (an inextensible limp
  string, 1.0 m, 3.5 mm) under the body's solver: 3.5 ms/step was measured next to the body for a 60 cm, 61-node
  cord on MuJoCo 4.0.1. The composite cable / cable plugin is
  removed in MuJoCo 4.0, so it is not used. The plug (rigid overmold + shell, `PLUG` in a2b_devices.py) is the cord's
  last body.
- **The port's retention** is planned as a detent at full depth (USB-C extraction 8-20 N, insertion 5-20 N; USB Type-C
  spec, U). A rig is due with the cord: the plug pushed in along the axis at 5-20 N seats; at 10-15 deg off axis it
  jams at the lead-in; a seated plug holds against the cable's own weight and a 5 N tug.
- **An alternative that builds on 3.14** (not done): the cable as a chain of short rigid links on
  ball joints with bending stiffness and damping (tasks/adl_triage.csv simplified variant for ADL-021 / 098). It
  survives the MuJoCo 4 flip (ordinary bodies, not the composite) and has the bending stiffness a limp flex lacks;
  cost ~20 links x 3 dof.

## 3. Physics notes

- The fit is looser than a real USB-C receptacle (0.6 mm per side instead of 0.05-0.1 mm): text.md adaptation 3.
- A limp cord does not spring back as a real cable does; the plug's housing is what the hand holds, so the cord
  matters only as a light tug on the plug.

## 4. Items no body has passed yet

All of them (the plug does not exist in the simulator yet). The hardest will be the alignment (E4: 2 mm and 10 deg at
the mouth) and the straight push into a 0.6 mm-clearance cavity with a two-finger pinch.

## Plug rig, 2026-11-21: plug + cord built; port retention opt-in; NOT ready for L1 yet

- **New builder `usb_c_cable`** (hoigenbench/sim/objects/r7_usb_cable.py): the plug a2b_devices.PLUG planned (frame =
  shell tip centre, z = insertion, x = width; plug_const() constants, so rubric / fakes frames agree), shell metal
  (mu 0.3, priority 2), overmold mu 1; the cord a 1D flexcomp named `cable` (entity `cable`, as the rubric's ALLOWED
  list), vertex 0 pinned at `far_end` (the table's back edge; the run over the edge to the outlet is not modelled),
  last vertex joined to the overmold's back by an object-internal equality connect (as in hair_dryer).
  Default modelled length 0.75 m, 20 mm segments, 15 g. Builds and rests (rig: 0.19 ms/step for the objects alone).
- **Opt-in port retention** (a2b_devices.py `retention:` param on phone_port / laptop_hinged; default off =
  bit-identical): two side-wall spring leaves on object-internal slide
  joints (USB-C retention acts on the shell's sides), 13 deg entry ramp ending 4.5 mm in, preload 6 N, mu 0.3.
  MODEL LIMIT found by the sweep: under the props' soft contact a 6 g plug
  sinks into a 13-14 N leaf instead of spreading it; stiff leaf contacts (solimp >= 0.98) LAUNCH the plug at dt 2 ms;
  a long ramp under the seated corners walked the plug out. So withdrawal is ~2.4-4.6 N (rig law_r8: 3 N cap held,
  pulled out at 2.4-4.6 N), below the spec's 8 N, far above any pull of the limp cord.
- **Rig** charger_rig.py (authoring rig, not released; rigkit: pad pinches on force-capped servos, flat 12 x 5 mm
  fingertip pads for the plug; no weld / equality / hook on objects). Modes law (insertion / withdrawal at a cap),
  seq (the task). **Best: seq push=8 (r8_seq_push_8.json): R pinch lifts the plug 30.6 mm, carries it, holds it
  aligned 3 mm out, pushes it in (8 N cap): seated at the push end, seated on EVERY frame after the release, end
  depth 6.23 mm (>= 5.99), lat 0.43 mm, axis 1.2 deg, phone moved <= 5.7 mm (C5 <= 10 mm).**
- **Not robust yet:** push 10 reaches full depth but is not "seated" at the push end and settles at 5.9-6.1 mm after
  the release (with or without retention: r8_seq_push_10_noret_1 5.91, length 0.95 6.0-6.11), so the 90 % depth bar
  (5.985 mm) has only ~0.2 mm margin; push 6: the rig's LEFT steadying pinch (cylinder pads on the 7.8 mm phone edge)
  lost the phone at 6.3 s and it slid 23 mm.
- The task.yaml still lists the plug under pending_objects (no scene change yet: the fakes graft it; moving it to
  objects needs the fakes to use the built plug, a fakes-only change like toothpaste_brush's).

## Robust plug rig, 2026-11-21: scene built, taskcheck READY except the fakes (task v2)

- **Root causes found** (rig charger_rig.py, `dbg=1` per-contact log):
  1. the port's lead-in plates stuck 0.43 mm OUT of the phone's face (plate 2 s long, 2 t thick at 45 deg, centred s/2 in):
     the overmold landed on them at 6.22 of 6.65 mm, hence the old 0.2 mm seat margin;
  2. the two width-side plates were MIRRORED (quats swapped): they narrowed the mouth to +-4.3 mm and sloped the wrong way,
     so a shell 0.8 mm off sideways stopped on the face (jam);
  3. a face-on-face stop (overmold face on the phone face) of the 6 g plug under the body's impratio 10 blew up (MuJoCo
     reset) in 3 of 10 variants (impratio 1 or 3 cured it: not adopted, the body standard stays);
  4. the rig's L edge pinch tipped and finally lifted the phone (35 deg) after the seat jolt.
- **Fixes** (all opt-in, defaults bit-identical, verified): a2b_devices `lead_cut: true` (a real 1 mm chamfer: face strips cut
  back over the first 1 mm, every plate's inner face from (depth 0, edge + 1 mm) to (1 mm, edge), nothing out of the mouth
  plane); phone `port_depth: 0.0065` (the shell's tip on the cavity's back wall stops the plug, the overmold stays 0.15 mm
  off the face; seated = 5.985 mm still fits); usb_c_cable `anchor: brick` (the cord's far end pinned in a free 60 g,
  42 x 42 x 29 mm charger brick [E] at the table's back edge: the audit rejects a pin to the world, "no declared mounting")
  and `shell_mu`; rig: L = a 40 x 50 mm fingertip press on the screen (10 N cap, the reach row's "fingertip press on its
  face"), R pads centred on the plug's axis (were 2 mm above it), push target 6 mm past the seat (force <= ~9 N).
- **Rig result (task params, brick anchor): 15/15 variants seat, stay seated on every frame after the release (3 s),
  end depth 6.45-6.64 mm (bar 5.985), lat <= 0.62 mm (bar 1), axis <= 2.3 deg (bar 5), phone moved <= 1.9 mm (C5 full
  <= 10)**: push force 6-10 N (over 4-10 mm), shell / leaf mu 0.3 and 0.5, approach 0.8 mm off sideways either way, plug
  yaw +-2 deg, pinch 8 / 12 N, leaf preload 4 / 6 / 8 N (runs y_*, z1_*, z2_*; the same 15 with the world pin: v1-v3).
  Skew jam: yaw +-15 deg stops at 5.1-5.6 mm, not seated (z3_*). Law (insertion / withdrawal): insertion 7-8 N (USB-C
  5-20 N), withdrawal 2.05 N (mu 0.3) / 4.55 N (mu 0.5) (z4_*), below the spec's 8 N: the documented model limit.
- **Scene change** (task.yaml): phone params {retention: {preload: 6.0}, lead_cut: true,
  port_depth: 0.0065}; plug moved from pending_objects to objects (usb_c_cable, length 0.75, far_end [0.35, 0.752], anchor
  brick). Rest log rewritten. Checks (everything but the fakes): audit OK
  (equality / exclude / flex object-internal), objects rest, real null 0.00, starts 16/16, reach phone_steady_L A,
  plug_pick A, plug_at_port A on body v4.
- **Fakes**: fakes.rest() still grafts the planned plug from scene.pending_objects (now gone): a fakes patch
  (task v2), tested: null 0.00, success 100, exploits 10/10,
  the rubric test suite 14/14. Once it is in, `hgb taskcheck phone_charger --qa --starts` should be READY.
