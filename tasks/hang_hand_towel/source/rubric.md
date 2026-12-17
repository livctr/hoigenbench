# Rubric: hang a hand towel on the towel ring (ADL-038, task hang_hand_towel), draft, pending_physics

2026-11-14. Source row: ADL-038 ("Shake the towel out, thread it through the ring, and pull it until both
ends hang evenly." Success: "Towel hanging through the ring with ends roughly even."). Text ../text.md, code
../rubric.py, fakes ../fakes.py, tests tests/test_rubric_hang_hand_towel.py. 100 = Motion 25 + Contact 30 +
Manipulation 45.

## 0. Primitives

Logged: links; contacts (body links, `towel` (flex), `ring`, `table`, `chair`, `floor`, `wall`); `extra/towel_verts`;
the ring's object frame (centre; its local x = the ring's axis, normal to the wall) and `extra/ring_q` (swing, rad).
Constants (the built scene, source/rest_log): towel `size` [0.41, 0.76], 495 vertices with `vertex_mass`, `material_xy`,
`faces` and `regions` (the short hems `edge_y0` / `edge_y1`); ring `inner_r` 0.068 m, `outer_d` 0.152 m.

Derived (rubric.py `ring_cross`, every 0.25 s; section 10):
- mesh edges crossing the ring's plane at radius <= inner_r ("inside"); "outside" = at radius > inner_r + 2 cm AND at
  or above the ring's lowest point (centre z - outer radius x the plane's tilt): below the ring the two hanging halves
  lie against each other and cross the plane freely;
- the towel's MASS fraction on each side of the plane (vertex masses of the built mesh);
- drop difference = the height difference of the lowest points of the two short hems (the towel's two ends).
- *threaded* = crossings inside > 0, none outside, >= 20 % of the mass on each side.
- *holds(H)*: cloth pinch or gather (as fold_towel). *opened*: held, <= 40 % of the mass resting on the table
  (cloth.resting_frac's test per vertex: over its polygon, within 3 cm of its top), vertical extent >= half the towel's length. *settled*: every vertex < 2 cm/s for 0.5 s.

| ID | Event | Definition |
|---|---|---|
| E1 | Hands up | a wrist above the table top |
| E2 | Towel held | holds(R or L) >= 0.2 s |
| E3 | Shaken out | after E2 and before E4: opened for >= 0.5 s |
| E4 | Threaded | after E2: threaded while a hand holds the towel |
| E5 | Hangs evenly on its own | after E4: threaded, drop difference <= 10 cm, no hand for 0.5 s, settled, not touching the table / floor |
| E6 | Hands home | after E5: both wrists within 5 cm / 30 deg of their start |

## 1-3. Items

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases in order | fraction of E1<E2, E2<=E3, E3<E4, E4<E5, E5<E6 |
| M2 | 3 | Stays seated | x p, check_seated |
| M3 | 4 | Person-like time | gate E5. ramp(onset -> E5; 20 -> 40 s) |
| M4 | 5 | Plausible motion | x p, check_plausibility (towel, ring) |
| M5 | 3 | Smooth reach to the towel | gate E2. LDLJ -12 -> -6 (placeholder) |
| M6 | 5 | Both hands return | gate E5. mean check_home(R, L) |
| C1 | 6 | Both hands hold the towel up to shake it out | gate E2. binary: both hold while opened >= 0.2 s, before E4 |
| C2 | 8 | A hand pulls the threaded towel until the ends are even | gate E4. binary: after E4, while a hand holds it, the end difference decreases by >= 2 cm, and it is <= 10 cm at the last hold |
| C3 | 6 | Only the hands touch towel and ring | x p, allowed contacts ramp 0.1 -> 1.5 s |
| C4 | 5 | The ring swings only gently | gate E2. ramp(peak swing; 20 -> 40 deg) |
| C5 | 5 | The hands let go; the towel hangs on its own | gate E4. binary: last 2 s no hand on the towel, threaded, off the table / floor, and E5 detected |
| X1 | 8 | "Shake the towel out" | E3 |
| X2 | 15 | "Thread it through the ring" | E4 |
| X3 | 12 | Hanging through the ring with ends roughly even (success) | E5 |
| X4 | 10 | End state | gate E4. at the last frame 0.25 each: threaded; even; released; off the table and floor |

## 4. Gating and anti-exploit

- Doing nothing: 0 (test). Outcome items need hold-gated events; hygiene items are x p.
- **Through, not over**: draping the towel over the top of the ring crosses the ring's plane outside the ring, so it
  is never threaded (fake `draped_over_top`: X2-X4 and C2 = 0, total 31).
- **Threading needs the hands** (E4 needs a hold); a towel that appears on the ring with no hand on it scores 2.3
  (fake `teleport`: only the x p share of E1).
- **"On its own"** (E5): released for 0.5 s, still, not resting on the table: holding it in place never counts (fake
  `never_released`).
- **Skipping the shake-out costs only its own items** (X1, C1, part of M1), not the chain (fake `no_shake`: 81.7):
  E4 is searched after E2, not after E3 (chain chosen). E3 must precede the threading: a towel hanging from the ring
  while held is not a shake-out.
- Manner never gates: a yanked ring (43 deg) loses C4 only; slow loses M3 only.

## 5. Thresholds

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Hand towel | 76 x 41 cm, 140 g | derived | 16 x 30 in (weezietowels.com, V); 450 g/m^2 terry (Krasteva 2015, V) |
| Ring | inner radius 68 mm; bottom 0.41 m above the table | derived | Moen Y2086 6 in, 2-3/8 in projection (spec sheet, V; inner radius = outer minus the 8 mm rod: estimate); 16-18 in above the counter (Hunker 2020, V) |
| Opened: <= 40 % resting on the table, extent >= L/2, 0.5 s | | chosen | held by a short end the towel hangs in front of the table edge |
| Threaded: >= 20 % of the mass each side, outside margin 2 cm at or above the ring's lowest point | | chosen | the rod and cloth thickness; a towel over the top arc crosses outside; below the ring the halves cross the plane on any hang (section 10) |
| Roughly even: <= 10 cm between the two hems' lowest points | | chosen | 13 % of the length; no data on how even people leave towels (measure: section 10) |
| Release 0.5 s, settled 2 cm/s for 0.5 s, end hang 2 s | | chosen | |
| Ring swing full <= 20 deg, 0 at 40 | | chosen | range 30 deg (chosen fixture) |
| Time full <= 20 s, 0 at 40 s | | chosen | a person takes ~10 s (estimate) |
| Home, hold, LDLJ | as fold_towel | chosen / placeholder | |

## 6. Assumptions

The text's list: 1 shake out; 2 thread; 3 roughly even; 4 pull (right hand threads: left hand at the ring is reach
class C); 5 which hands; 6 the ring swinging; 7 end state; 8 return.

## 7. Fakes (fakes.py EXPLOITS, all pass)

Rebuilt on the built rest frame and mesh (2026-11-24; shapes in material coordinates). halves_cross_below (100: the
halves wave through the plane below the ring), draped_over_top_swaying (31.0), uneven_swaying (54.3),
draped_over_top (31.0), uneven (54.3; X3 and C2 = 0), short_end_grip (98.8: the text's own grip is a shake-out), never_released (64.8), no_shake (81.7: X1, C1, M1 share), teleport
(2.3), slow (M3 only), no_return (M6, M1 and the x p items), yank (C4 only). Do-nothing 0; synthetic success 100.

## 8. Feasibility status

Nothing passed by any body. The scene needs the flip (cloth), the `cloth_towel` builder and the `towel_ring`
fixture. Unverified: the pinch-lift of cloth, holding a bunch through a 136 mm ring, the wall-side pull (reach A
for the right hand).

## 9. Changes after review

1. C2 required a change of the end difference anywhere while held: paid for threading alone and for an uneven end.
   Now: a >= 2 cm decrease while held after E4 and <= 10 cm at the last hold (fake `uneven` now C2 = 0).
2. "Opened" (E3, X1, C1) counted vertices above the table plane, so the text's own grip (a short end, hanging in front
   of the table edge) failed. Now: <= 40 % resting on the table (cloth.resting_frac); fake `short_end_grip` added.


## 10. Changes (2026-11-24)

Evidence for all three: the first real hang, rig run e0 (feasibility section 8; end state kept
in source/evidence/e0_Vend.npy and scored by tests/test_rubric_hang_hand_towel.py::test_hht_r8_real_hang_end_state).

- **Crossings below the ring are not "outside" (change rule (c): a measure that excludes every correct hang).** Old: any crossing of the
  ring's plane beyond inner_r + 2 cm made the towel "not threaded". A towel hanging through a ring has its two halves
  against each other below the ring, on both sides of the (swinging) plane: e0 has 42 crossings inside the ring and 197
  beyond it, all below the ring's lowest point. New: a crossing is outside only beyond inner_r + 2 cm AND at or above
  the ring's lowest point. Over the top, on the bracket or beside the ring still fails (fakes draped_over_top,
  draped_over_top_swaying; the test lifts e0's crossings to ring height). Residual: with a corner poked through the
  ring and the rest lying under it E4 can fire; E5 / X3 / X4 still need the towel hanging alone, off the table.
- **Mass fractions (no threshold change).** Side fractions (>= 20 %) and the on-table fraction (<= 40 %)
  are MASS fractions (constants `vertex_mass`): the built c7b mesh has 90 light refine-zone vertices at the hems. A
  uniform mesh scores as before. Constants read from the built towel (`size`, `faces`, `regions`); fakes rebuilt.
- **Ends even = the two short hems (stricter).** Old: "ends even" compared the lowest point on each SIDE OF THE PLANE.
  Below the ring both sides hold parts of both halves, so it read ~0 on any real hang (e0: 0.9 cm) and a pull could
  not be seen (C2). New: the lowest points of the two short hems. e0: 14.8 cm (halves 50 / 26 cm): threaded, NOT even.
  Fake uneven_swaying.
- **Start "crumpled" vs the built flat towel: a documented ADAPTATION, not a silent
  text edit** (text.md adaptation 3). Test build (fold1: the task scene with `shape: folds`, 180 deg fold, 3.5 s
  rest run): the folded layers end in one plane (z range 0.0 mm over 495 vertices): the towel has no self-contact
  (a32 cloth_contact off), so a folded or crumpled heap is not physical here. The shake-out demand (E3, X1, C1) is
  unchanged. Open route for the scene: cloth self-contact on, start `shape: folds`, adaptation removed.
  source/perturbation.yaml's `crumple_seed` is unused by the built scene (the towel's dx / dy / yaw do apply).
- Tests 16 + taskkit cloth; stored runs: none scored by the rubric yet (e0 is a rig run without a log; re-scored above).
