# Feasibility: burner_off_pot (ADL-086), 2026-11-14

## 1. Reach (taskkit.reach on source/reach.yaml)

| contact | point (m) | class |
|---|---|---|
| knob pinched from above (on its pad at the cooktop's front-right corner) | (0.36, 0.13, 0.832) | **A** |
| pan handle at the start (pointing front-right, overhand grip) | (0.203, 0.077, 0.867) | **A** |
| handle turned 45 deg (pointing right, over the cooktop) | (0.254, 0.20, 0.867) | **A** (alternative end) |
| handle turned 90 deg (pointing back-right) | (0.203, 0.323, 0.867) | B (19 deg flexion, 11 deg rotation) |

The first layout (cooktop at the midline, the pan on its front-right burner with the handle pointing straight at the
person, the knob panel beside the cooktop) gave: handle at the start B (15 deg), turned left C (34 deg trunk rotation),
turned back-left D. It was rebuilt as above; the end "pointing right" is arm-only, so the success criterion needs no
lean.

## 2. Mechanisms

- The knob is the shared fixture (hoigenbench/sim/objects/fixtures.py `knob`, horizontal variant: frictionloss 0.15 N m, an
  OFF detent over 0-20 deg; numbers and sources there). The wrapper `burner_knob` (a2_stove.py) only starts its hinge at
  150 deg; the taskcheck null run shows it holding 150 deg (extra/knob_q 2.618 rad over 3 s) and the audit classifies
  the fixture hook as an allowed object mechanism.
- The cooktop is a static slab (no heat). The pan is the catalog's rigid saucepan_2qt.

Scene check: hgb taskcheck burner_off_pot.

## 3. Physics notes

- Pan-on-cooktop friction is 1.0 (MuJoCo's max rule; a sourced stainless-on-glass value is lower, behind an option
  that is off): turning the pan by its handle needs more force than in life (~2 N at the handle, descriptive).
- No heat: "hot" is scored as a contact rule (C3).

## 4. Items no body has passed yet

All. Risks: the knob grasp (not yet working on the knob fixture's bench); keeping the handle grip while the pan
slides around its axis; the safe order is a planning matter.
