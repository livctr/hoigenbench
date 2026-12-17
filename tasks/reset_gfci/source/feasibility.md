# Feasibility: reset_gfci (ADL-085), 2026-11-14

## 1. Reach (taskkit.reach on source/reach.yaml; taskcheck)

| contact | point (m) | class |
|---|---|---|
| right index tip on the Reset button, index pointing into the wall | (0.4375, 0.0435, 0.85) | **A** |
| the same, outlet 3 cm forward and 3 cm lower (perturbed extreme) | (0.4375, 0.0735, 0.82) | **A** |
| the same, outlet 3 cm back and 3 cm higher (perturbed extreme) | (0.4375, 0.0135, 0.88) | **A** |

Keep-outs: the wall slab (x >= 0.45) and the outlet's plate. As in the seated-variant draft (ADL-085 class A): on a side
wall 0.45 m from the seat's centre line the palm reaches arm-only over 0.70-1.30 m height.

## 2. Mechanism rig (gfci_rig.py, authoring rig, not released)

A rig, not a demo: a force applied to the button bodies along the wall normal, ramped over 0.15 s as a finger press
ramps, held 0.5 s, then released (standalone scene: the wall and the outlet only).

| press | peak depth | after release |
|---|---|---|
| rest 1 s | - | 0 mm (tripped, 3.5 mm proud) |
| Reset 5 / 10 / 13 / 14 N | 0.5 / 1.7 / 2.4 / 2.7 mm | 0 mm, not latched |
| Reset 17 N | 3.9 mm | latched, 2.72 mm (0.8 mm proud) |
| Reset 17 N again (latched) | 3.6 mm | latched, 2.72 mm (nothing changes) |
| Test 10 N | 1.5 mm | tripped: the Reset button back out to 0 mm |
| Reset 30 N for 10 ms (a tap) | 3.4 mm | latched (a sharp jab also resets it, as in life) |
| Reset 20 N | 3.6 mm | latched |

So the latch needs a press of ~15 N (a light touch never resets it) and holds; the Test button trips it. Known
artefact: the joint's soft limit lets a 17-20 N press overshoot the 3.5 mm travel by up to 0.4 mm (descriptive; no
item depends on the bottom-out). The first version had two faults found by this rig and fixed: the static outlet's
buttons collided with their own plate (MuJoCo's parent-child filter does not apply to bodies welded to the world:
explicit excludes added), and an underdamped button overshot into the latch at 10-13 N step loads (damping raised to
near critical, 25 N s/m).

Scene check (hgb taskcheck reset_gfci): the scene builds, the audit
is OK (the two excludes and the hook are classified as allowed object mechanisms), the outlet's buttons rest still,
the real null run scores 0.

## 3. Physics notes

- The latch force (15 N) is chosen (no source; section 5 of rubric.md). The outlet's electrics are not modelled.
- The sim's fingertip taps are ~8x a person's (adl_roadmap_v2 2.1 item 4): a tap can latch the button; C2 scores the
  peak force, so a blow costs the manner item, not the outcome.

## 4. Items no body has passed yet

All: no policy has pressed the button. Open: the right arm's 15-30 N push into a side wall from the seat (a lateral
push at shoulder-adjacent height; the trunk is braced by the chair's back), the index-tip press (tv_remote's press was
never achieved in a chain), the release without dragging the button.
