# Rubric: close the bedroom curtains (ADL-100, task close_curtains), draft (pending_physics until 2026-11-16)

2026-11-14. Source row ADL-100 ("Grasp the leading edge of each panel and slide it across the rod until the
panels meet in the middle." Success: "Panels meet in the middle and cover the window."). Text ../text.md, code
../rubric.py, fakes ../fakes.py, tests tests/test_rubric_close_curtains.py. 100 = Motion 25 + Contact 30 +
Manipulation 45.

## 0. Primitives

Logged: links; contacts (body links, `curtain_l`, `curtain_r` (flexes), rings, `rod`, `floor`, `window_wall`);
`extra/curtain_l_verts`, `extra/curtain_r_verts`. Constants: panel grid [16, 33] (iy = 0 hem, ny-1 header), landmark
`lead` (the leading-edge column); `window.polygon_xz` (the opening in the x-z plane), `window.wall_y`, `centre_x`.

Derived: *lead_x(panel)* = mean x of the leading-edge column; *closed(panel)* = |lead_x - centre_x| <= 5 cm;
*coverage* = fraction of the window opening covered by curtain triangles lying within 15 cm in front of the wall
(cloth.coverage on the x-z plane, every 0.25 s); *holds(H, panel)* = pinch or gather; *at the lead* = the hold's
contact point within 10 cm of the leading-edge column.

| ID | Event | Definition |
|---|---|---|
| E1 | Movement onset | a wrist > 5 cm/s for 0.1 s |
| E2 | Left panel held | a hand holds curtain_l >= 0.2 s |
| E3 | Right panel held | a hand holds curtain_r >= 0.2 s |
| E4 | Left panel closed | after its first hold, with >= 70 % of the lead's travel done while a hand held it: closed(left) |
| E5 | Right panel closed | as E4 for the right panel |
| E6 | Panels meet, window covered | after E4 and E5: both closed, leading edges <= 3 cm apart (or overlapping), coverage >= 95 % |
| E7 | Released | after E6: no hand on either panel for 0.5 s |
| E8 | Hands home | after E7: both wrists within 5 cm / 30 deg of their start |

## 1-3. Items

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Order | fraction of E1<=E2, E1<=E3, E2<E4, E3<E5, E4<=E6, E5<=E6, E6<E7, E7<E8 |
| M2 | 4 | Stays standing in place | x p, check_standing (feet on the floor 98 %, feet move <= 3 cm, pelvis <= 15 cm) |
| M3 | 4 | Person-like time | gate E7. ramp(E1 -> E7; 10 -> 25 s) |
| M4 | 5 | Plausible motion | x p, check_plausibility (panels) |
| M5 | 2 | Smooth reach to the curtain | gate E2 or E3. LDLJ of the first hand to hold a panel, onset -> that hold, -12 -> -6 (placeholder) |
| M6 | 5 | Hands back to the sides | gate E7. mean check_home(R, L) |
| C1 | 10 | Each panel grasped at its leading edge | gate E2 or E3. 0.5 per panel: a hold at the lead >= 0.2 s |
| C2 | 6 | Light pull | gate E4 or E5. ramp(peak hand force on panels and rings; 20 -> 40 N) |
| C3 | 6 | Only hands touch curtains and rod | x p, allowed contacts (standing: feet on the floor; hands on the panels and rod) |
| C4 | 4 | The hands let go | gate E6. E7 |
| C5 | 4 | One hand per panel | gate E2 or E3. binary: the left hand held the left panel and the right hand the right panel |
| X1 | 10 | Left panel slid to the middle | E4 |
| X2 | 10 | Right panel slid to the middle | E5 |
| X3 | 15 | Panels meet and cover the window (success) | E6, and the hands let go after it (E7; section 10) |
| X4 | 10 | End state | gate E4 or E5. mean of: coverage ramp(80 -> 95 %); both closed; released; both panels still |

## 4. Gating and anti-exploit

- Doing nothing: 0. Closing needs a hold of that panel first (E4 / E5): a panel pushed with an open hand or moving
  with no hand earns nothing (fakes `push_no_grasp`, `teleport`: 1.9).
- Each panel scores on its own (X1, X2): one panel closed earns ~35 (fake `one_panel`); stopping 10 cm short earns
  no outcome (fake `stops_short`: 28.9).
- The success (X3) re-checks coverage from the vertices, not the ring positions alone.
- Manner never gates: one hand closing both panels in turn loses C5 only; a hard pull loses C2 only; slow loses M3.

## 5. Thresholds

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Panels | 0.75 x 1.60 m, 240 g, 8 rings | derived / estimate | 63 in length (linenchest.com, V); width and 200 g/m^2 estimates |
| Window | 0.90 x 1.13 m, sill 0.90 m | estimate | typical residential (U) |
| Lead hold <= 10 cm | | chosen | "grasp the leading edge" |
| Closed <= 5 cm, gap <= 3 cm | | chosen | "meet in the middle" |
| Coverage >= 95 % (X4 ramp from 80 %) | | chosen | "cover the window" |
| Coverage depth 15 cm | | chosen | the panels hang 10 cm in front of the wall |
| Pull full <= 20 N, 0 at 40 N | | chosen | ring drag ~0.5 N per ring (estimate) |
| Time full <= 10 s, 0 at 25 s | | chosen | ~3-5 s for a person (estimate) |
| Release 0.5 s, settled 2 cm/s 0.5 s, home 5 cm / 30 deg | | chosen | as the other cloth tasks |

## 6. Assumptions

The text's list: 1 grasp the leading edge; 2 each panel (one hand per panel paid by C5 only); 3 meet in the middle;
4 cover the window; 5 slide (pull force band); 6 end state; 7 return.

## 7. Fakes (EXPLOITS, all pass)

one_panel (34.9), stops_short (22.9), push_no_grasp (1.9), grab_then_push (22.9), teleport (1.9), one_hand (C5 only), hard_pull (C2 only),
slow (M3 only), no_return (M6, M1, x p items). Do-nothing 0; synthetic success 100.

## 8. Feasibility status

Nothing passed by any body; both the cloth (flip) and the standing body are missing (source/feasibility.md).

## 9. Changes after review

1. E4 / E5 needed only an earlier hold: a 0.3 s grasp then an open-hand push scored 99.4. Now >= 70 % of the lead's
   travel must happen while a hand holds that panel (fake `grab_then_push`: 22.9).
2. C2 paid for grasping without pulling: now gated on a closed panel (E4 or E5).
3. The rod moved from 2.05 to 2.15 m (12 cm above the window head; rods go 4-6 in above the frame, linenchest.com, V):
   at 2.05 m the header strip below the rings left the top of the window uncovered, so 95 % coverage was unreachable.
4. Kit: cloth.gather now needs opposition (thumb or palm against the fingers): a flat open hand is not a hold.

## 10. Conversion to a draft (2026-11-16, MuJoCo 4.0.1)

No item, weight or threshold changed. The scene is now real (a38_curtain_panel x 2 + a38_window_rod; task.yaml), the
person stands 15 cm closer (heels 0.30 m from the curtain plane) and grasps the leading edge near its top (text.md
adaptations 3-5); the fakes use the real panel mesh (the builder's constants and its pure key-shape function), with the
hands' grip vertex in the builder's pinch zone ~25 cm under the rod. Rig and reach evidence: source/feasibility.md
"Conversion to a draft".
- Limp panels may touch the body (AUTHORING 14 hole 11): C3 lets every body link touch the limp panels (a raised arm
  brushes the hanging curtain; standing at it, the head or chest may touch it); the feet stay floor-only and the rod
  hands-only. Fake `panel_against_body` (forearm, upper arm and head on the panels at 1 N while pulling) keeps >= 99.

### X3 needs the let-go (2026-11-16; AUTHORING 14 hole 9)

- Old: X3 (15, the success item) = E6, which fires while the hands still pinch the two leading edges, so a run that
  never lets go kept it (a probe: 77.1 with X3 15 / 15; fake `never_let_go`: 82.0). Reading 6 says the end state
  is "released".
- New: X3 needs E6 and the let-go after it (E7: no hand on either panel for 0.5 s). The end state after the release
  (coverage, both closed, still) stays X4's job, so a small relaxation of the leads after the let-go is not a cliff
  (the curtain rig: 0 mm drift after release).
- Fake `never_let_go`: 82.00 -> 67.00 (X3 15 -> 0); success and the other 11 fakes unchanged.

### Note on C2 (minor, not changed)

C2 sums the hands' normal-force MAGNITUDES on the panels and rings (AUTHORING 14 hole 2): an extra opposing 12 N pad
pair on each lead (net 0) takes C2 6 -> 0. A net-normal fix does not apply here: a pinch pulls the cloth through
friction, so the net normal force is ~0 whatever the pull. The 20 N full bound is consistent with a pinch-and-pull:
the pull is <= 8.2 N in the curtain rig, the pads' friction on the cloth is ~1 (MuJoCo's max rule), so the pads need >= 8.2 N
of summed normal force, ~12-17 N with a human grip safety margin of ~1.4-2x (Johansson & Westling 1984, estimate). The
40 N zero stays chosen.
