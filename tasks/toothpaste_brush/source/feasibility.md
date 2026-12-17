# toothpaste_brush feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

Six declared contacts (source/reach.yaml): take the brush near its top in the cup (left), hold it level in front, take
the tube (right), flip the lid on the lifted tube, squeeze with the nozzle over the bristles, set the tube down.
Classes in the taskcheck output.

## 2. What builds today (MuJoCo 4.0.1) and its sources

- Table, chair: drink_water's.
- Holder cup: holder_cup (static, radius 35 mm, 10 cm tall, 8 mm floor; estimates from retail holders).
- Toothbrush: the catalog `toothbrush` (19 cm, 18 g; catalog sources), standing head-up in the cup, leaning ~28 deg on
  the far rim. Its pose was settled on 4.0.1 and copied back into task.yaml (the first placement put its handle end
  outside the cup: the catalog origin is the brush's middle, not its end). Rests: still over 3 s.
- Tube: a4_hinged with a free base (capsule body r 14 mm, crimp, cap cylinder r 16 mm; 0.117 kg) and a 3 g lid
  disc on a hinge at the top of the cap's end face (range 0-150 deg, frictionloss 0.003 N m holds the lid at any angle:
  its gravity torque is ~0.0005 N m; damping 2e-4, armature 5e-6). Estimates: retail 75 ml tubes ~17 cm long, ~28 mm
  across, ~0.12 kg full. Light-part budget: a 1-3 N thumb push on a 3 g lid jointed to a 0.12 kg
  body is within the floss_cut budget. A real lid snaps; the snap is not modelled (adaptation 2).

## 3. Planned physics and the gap

- **The lumped squeeze**: two sprung plates in
  the tube body on slides normal to its flat faces (contact with the fingers), a passive object-internal coupling
  (joint equality) from the plates' travel to a piston on the tube axis, the piston pushing paste particles out of the
  nozzle; contact physics after the nozzle. Parameters to source with a rig: plate spring (force vs travel), onset ~6 N
  (estimate), piston travel per particle (~0.4 mm, from the bore).
- **The gap**: not built; no rig (squeeze force vs particles out, at 2-15 N); no audit (the coupling must be classed
  object-internal by audit.py; the particles must be contact-only after the nozzle).
- **Particles on the bristles**: 2 mm particles must rest on a 25 x 11 mm bristle box held level in a hand; their
  friction / cohesion is not tuned (a real paste bead is cohesive; free particles may roll off a level brush). The rig
  must check that a 6-particle bead stays on a level brush for 2 s (else a sourced cohesion or a bristle-field texture
  is needed).
- **Cost**: 30 particles at 300 iterations (drink_water's particle setting): ~2-4x a rigid scene (estimate).

## 4. Items no body has passed yet

All of them (pending_physics): E3, X3, X4, X7, C2 need the planned paste; the brush (E1, X1, C1, M5) and the lid (E2,
E4, X2, X5, C3) build today but are untested by a policy.

## Squeeze rig

2026-11-21. MuJoCo 4.0.1, the task's physics (dt 0.002,
CG 300, noslip 10), the task's own builders and params, no body. Rig: tb_rig.py (authoring rig, not released);
current results r7g_*.json (law_*.json / seq_t1.json are the pre-relief history).

**Mechanism (hoigenbench/sim/objects/e6_paste.py, `e6_paste_tube`, lumped squeeze).** Two wall plates (the flat
faces) on slides with a plastic yield (frictionloss 6 N each) and the paste's flow resistance (damping 2000 N s/m each);
joint equality plate = plate; joint equality ram = 24 x plate; the piston rides on the ram on a slide held by dry
friction 0.1 N (the RELIEF: with the outlet shut the column's load stops at 0.1 N and the faces dent with nothing
leaving, as paste displaced inside a shut tube; the rigid 24:1 coupling put 2 N on a column of 0.044 g particles, the
piston tunnelled through it and 2-3 particles went through the 2 mm lid; stiffer paste contacts exploded instead:
closed30_ramp / both). Single-file channel, 12 particles (r 2 mm, 1.3 g/mL), a preloaded valve flap (0.015 N), a flip
lid (hinge friction 0.03 N m) with a 5 mm thumb tab. All joints, equalities and bodies are the tube's own (`tube_*`);
the paste is free particles that only touch things (no adhesion).

**Contact only.** Pads = skin-contact spheres / capsules (r 8 mm) on weightless carriers with force-capped position
servos (thumb pad T: 3 N an axis; squeeze pads A / B: the face-normal axis capped at F, in-face 6 N). Hands = capped PD
wrenches as grasp stand-ins (tube <= 15 N / 0.6 N m, brush <= 4 N / 0.05 N m; stiffness wn 60 rad/s translation, 150
rad/s rotation: at the first rig's 30 / 30 the thumb's push turned and shifted the tube 3 cm, which is what had let the old
capsule pad reach the tab). The rig audits every step: |xfrc_applied| on the lid, plates, ram, piston, valve and paste
and |qfrc_applied| on their dofs: **mech_force_max 0.0 in every run below.**

**Law (mode law: tube alone, lid opened by the thumb pad, nozzle straight down, squeezed 1.5 s, then held 2 s).**

| run | F a face | out (of 12) | first out | piston / dent |
|---|---|---|---|---|
| r7g_law_F2 | 2 N | 0 | - | 0 / 0 mm |
| r7g_law_F6 | 6 N | 0 | - | 1.0 / 0.04 mm (creep at the yield) |
| r7g_law_F7 | 7 N | 2 | 1.31 s | 16.9 / 0.71 mm |
| r7g_law_F10 | 10 N | 12 | 0.28 s | 55.8 / 2.33 mm (all) |
| r7g_law_F15 | 15 N | 12 | 0.11 s | 55.8 / 2.33 mm |
| r7g_hold | 0 (open, nozzle down 3.5 s) | 0 | - | 0 |
| r7g_closed_F15 / F30 / F45 | lid shut | 0 / 0 / 0 | - | lid 0.0 deg; faces dent 2.3 mm (relief slips) |

Onset 12 N summed (6 N a face, [E] as planned); one particle per 4 mm of piston after a 0.3-1.3 s lag (column
compression). Pad contact peaks of ~4 N per contact at F 2-7 are the touch-down transient (the ramp), not the hold.

**Sequence (mode seq, r7g_seq.json, defaults F 8 N, nozzle straight down 4 mm over the bristles).**
- E1: the brush drawn 14 cm along its axis (10 cm left the handle end 3 mm short): handle end z 0.873 > rim + 1 cm
  0.850. Held level, bristles up (bristle normal cos 1.00 throughout).
- E2: the lid opened in two thumb strokes, as people do it: a tab flick cracks it (35.4 deg), a push on its inner face
  flips it to 139.8 deg (>= 60). T-lid contact <= 2.2 N; the thumb also rests on the cap (T-tube <= 4.8 N). One tab sweep
  lost the 5 mm tab edge at 45-49 deg once the hand held the tube firmly (seq7_w60), hence the two strokes.
- E3: the tube comes down onto the brush from above, squeezed at 8 N a face with the nozzle dragged 16 mm along the
  bristles from the first particle (0.59 s): 6 out by 1.69 s, both faces released together; 8 out in all (the column
  relaxes), **7 rest on the bristles** after the lift (3-15 full credit for X4), 2 on the table. Tube hand <= 0.14 N
  during the squeeze.
- Bead: on the level brush 2 s (min 5, then 7 as the last two dropped from the nozzle 4 cm above), then the brush carried
  3 cm toward the body, 2 cm down and 10 deg rolled and back over 2 s: min 7. No new friction was needed: paste-bristle
  contacts take the larger coefficients, sliding 1.0, rolling 2 mm (the paste's, [E] in e6_paste.py), condim 6.
- E4: the thumb pad on the lid's outer face, 22 mm from the hinge, from above and behind: lid -0.17 deg with the pad
  on (<= 5), holds shut after it leaves (0.03 N m friction). E5: tube set down, dz -0.8 mm. E6: 6 on the bristles,
  bristles up, for 1 s (one rolled off during the set-down phase).
- Variant r7g_seq_F10_t75 (10 N a face, tube 75 deg): E1 / E2 the same, 7 out, bead 6-7, lid -0.16 deg, ready 7.
- Failure modes found on the way (fixed in the rig, documented in tb_rig.py comments): a diagonal approach pushed the
  brush (t90); the lifted tube parked under the brush head swept the bead off on return (seq2); A then B released in
  turn left one pad pushing the tube 8 N and the nozzle dragged two particles off (seq8).

**taskcheck** (`hgb taskcheck toothpaste_brush --write-rest --starts --core`): audit
OK (equality:allowed 2 = tube_eq_plates / tube_eq_piston classed object-internal,
hidden_collider:allowed 6 = the channel walls, hook:allowed 1); objects rest; real null 0.00; rest log rewritten (the
builder's 12 particles); success fake 100; exploits 17/17; 16/16 starts build, audit clean and rest; reach take_brush
A, hold_brush_level A, take_tube A, flip_lid A, squeeze_over_brush B, set_tube_down A; 21 tests. One FAIL not from this
task: `core scenes` CHANGED for drink_water / tv_remote (the pin is stale for a reason outside this builder, probably the
body v4 default; neither XML contains any paste / tube element).

**Open.** (1) fakes.py still grafts the PLANNED 30 particles over the real 12 and `too_much` uses 26 (more
than the supply): a fakes change (task v2) is proposed (fakes and text.md adaptation 4; no rubric threshold
changes; X4's upper band cannot fail with the modelled 12-particle supply). (2) The lid needs no snap (adaptation 2): a
real snap needs more force than 0.03 N m. (3) The relief and the 6 N yield are [E]/[C], not measured. (4) The hand
stand-ins are rig-only; a body policy must grip the tube and press the faces with its fingers.

## v3 (2026-11-26)
Episode 40 -> 60 s (task constant; M3 unchanged). The measured serial chain with the lid opened by the other hand ends at ~44-46 s (a body run, last 11 s inferred).
