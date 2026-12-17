# sippy_cup (ADL-092): feasibility (2026-11-15)

## 1. Reach (source/reach.yaml; validation/seated_reach.py through `hgb taskcheck`)

| contact | hand | class |
|---|---|---|
| steady the bottle (power, its far-left side) | L | **A** |
| fingertips on the cap from above | R | **A** |
| bottle pickup (power) | R | **B** |
| the bottle tipped 120 deg over the cup | R | **A** |
| lid pickup (pinch from above) at (0.0, 0.32) | R | **B** |
| steady the cup (power) | L | **B** |
| press the lid (palm from above) on the cup | R | **B** |

All required contacts A / B on MuJoCo 4.0.1 (taskcheck).

The bottle and the cup are at drink_water's places (its reach is established there); the lid is behind, between them.

## 2. Snap rig

A force on the lid stands in for the palm (validation only). The lid placed over the cup at an offset and tilt, 3 mm
above first bead contact, settled 0.3 s, then pressed with a ramp 0 -> 40 N over 2 s (snap = within 1 mm of its snapped
height and 1.5 mm of the cup axis), released for 1 s, then pulled up 0 -> 30 N while the cup is held down by the same
force. **Lead-in (rule (a)):** the cup's contact hull has a 45 deg outer chamfer (2.5 x 2.5 mm, a
0.5 mm flat rim top left for the lid's ledge) and PP friction (0.3; it had the cup builder's 1.0, which under MuJoCo's
max rule made the lid-on-rim friction angle 45 deg).

| start (offset, tilt) | snap force | seated after release | pull-off (cup held) |
|---|---|---|---|
| centred, level | 9.0 N | yes (fingers 0.3 deg) | 5.7 N |
| 1 / 2 / 3 mm (x) | 8.0 / 5.8 / 8.4 N | yes | 6.7 / 5.9 / 6.1 N |
| 3 mm (y, toward a finger) / 3 mm diagonal | 15.1 / 5.7 N | yes | 7.1 / 6.4 N |
| tilt 4 deg / 2 mm + 4 deg (tilt about the offset axis) | 8.3 / 5.7 N | yes | 6.7 / 5.9 N |
| 3 mm + 4 deg (about the offset axis) / 3 mm + 4 deg (near side low) | 13.0 / 12.5 N | yes | 5.5 / 6.2 N |
| 4 mm | none | no (the near bead lands on the flat rim top) | - |
| 2 or 3 mm + 4 deg with the far (low) side away from the cup | none | no (the low side's fingers ride outside the bead) | - |

**Capture range: 3 mm in every direction for a level lid** (and 3 mm with a 4 deg tilt except a tilt whose low side
faces away from the cup). Ablation (same rig): the v3 lid (no chamfer, hull mu 1.0) snaps only centred (no snap at 1, 2,
3 mm); chamfer with hull mu 1.0: 1 mm yes, 2 mm no; hull mu 0.3 without the chamfer: 1 and 2 mm no. The first rig let the cup
rise with the lid during the pull, so its "pull-off ~1.5 N" was lifting both; held, the lid needs 5.5-7 N.
- Design history: v1 (baby_bottle's 0.8 / 1.0 mm beads, 1.3 mm interference, fingers 0.6 mm over the rim corner): no snap at
  40 N (rim corner held the lid to 32 N, then the bead contact self-locked at 16 deg from vertical with mu 0.3); v2
  (fingers clear the rim by 0.2 mm, 1.0 / 1.2 mm beads, 0.9 mm interference): snaps at 6.4 N; v3 (1.5 / 1.5 mm beads,
  2x finger spring): 9.0 N centred, 11.6 N tilted (kept); a 1.2 mm rim clearance (v4) lost the tilted snap and was
  reverted.

## 3. Physics notes
- The thread is drink_water's bottle thread (threaded_bottle with neck v3 and the coast stop, as refill_soap).
- The lid's fingers are passive joint springs inside one object (MJCF-native, allowed); LidLogHook only logs.
- Milk = the water particle model (v_p 2.8e-7 from drink_water's cup).

## 4. Items no body has passed yet
All of them. Hardest: unscrewing / screwing the cap (drink_water's chain), the pour to a level, and setting the lid
within 3 mm of centre before pressing.
