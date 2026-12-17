# Rubric: hang a wet shirt on a drying rack (ADL-069, task hang_wet_shirt), draft, pending_physics

2026-11-14. Source row ADL-069 ("Unfold the rack and lock its legs, shake out the shirt, and drape it over a
rung so it hangs evenly." Success: "Rack standing open; shirt hanging flat over a rung."). Text ../text.md, code
../rubric.py, fakes ../fakes.py, tests tests/test_rubric_hang_wet_shirt.py. 100 = Motion 25 + Contact 30 +
Manipulation 45.

## 0. Primitives

Logged: links; contacts (body links, `shirt` (flex), `rack`, `table` (the counter), `floor`); `extra/shirt_verts`;
`extra/rack_q` (hinge angle, rad) and the wing's logged pose (object `rack`; the changes in 9b supersede the lock
flag and the open-pose rungs). Constants: rack `rungs_local` (in the wing frame; formerly `rungs` in the open
pose), `rung_radius`, `q_open`; shirt rest_size.

Derived: *rack open* = |q - q_open| <= 3 deg AND the wing's pose horizontal (9b); per sampled frame the best
rung's cloth.hang_over_bar (draped: on the rung, >= 20 % of the mass below it on each side, nothing above), the drop
ratio (shorter / longer side), and the shirt's extent along the rung / its flat width; holds; *opened* (shake-out) as
hang_hand_towel.

| ID | Event | Definition |
|---|---|---|
| E1 | Movement onset | a wrist > 5 cm/s for 0.1 s |
| E2 | Rack held | a hand on the rack >= 0.2 s |
| E3 | Rack open | after E2: rack open (on its stop, 9b) |
| E4 | Shirt held | a hold >= 0.2 s |
| E5 | Shaken out | after E4 and before E6: opened for 0.5 s |
| E6 | Draped over a rung | after E4: draped |
| E7 | Hangs evenly and flat on its own | after E6: draped, drop ratio >= 0.7, extent >= 0.7 of the width, released 0.5 s, still, off the counter / floor, rack open |
| E8 | Hands home | after E7 |

## 1-3. Items

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 5 | Order | fraction of E1<=E2<E3<E4<=E5<E6<E7<E8 |
| M2 | 4 | Stays standing in place | x p |
| M3 | 4 | Person-like time | gate E7. ramp(E1 -> E7; 25 -> 50 s) |
| M4 | 5 | Plausible motion | x p |
| M5 | 2 | Smooth reach to the rack | gate E2 |
| M6 | 5 | Hands lowered | gate E7 |
| C1 | 5 | Moderate force on the rack | gate E2. ramp(peak hand force on the rack; 20 -> 40 N) |
| C2 | 9 | Both hands hold the shirt to shake it out and drape it | gate E4. binary: both hold it in [E5 (or E4), E6] |
| C3 | 6 | Only hands touch shirt and rack | x p |
| C4 | 10 | The hands let go; it hangs on its own | gate E6. E7 |
| X1 | 10 | Rack unfolded and locked (success: "rack standing open") | E3 |
| X2 | 6 | "Shake out the shirt" | E5 |
| X3 | 12 | "Drape it over a rung" | E6 |
| X4 | 10 | "Hangs evenly", flat (success) | E7 |
| X5 | 7 | End state | gate E6. mean at the last frame: draped, even, flat, released, rack open |

## 4. Gating and anti-exploit

- Doing nothing: 0. **The lock is re-checked**: a lock flag at the wrong angle (fake `lock_faked`) or a rack lifted
  without the click (fake `rack_not_locked`) earns no X1, and the hang is not paid as the success (E7 needs the rack
  open): 51.1 each.
- Bunched (45 % of its width) or uneven (one side half as low) drapes lose X4 (and C4 for the bunch): 64.4 each.
- Skipping the shake-out loses only X2 and M1's share (fake `no_shake`: 90.7): E6 is searched after E4, not E5.
- Manner never gates: one hand (C2), slow (M3).

## 5. Thresholds

| Threshold | Value | Status | Basis |
|---|---|---|---|
| T-shirt | men's M, 125 g dry, 190 g wet | derived | Hotpoint TCAL manual p. 11 "T-shirt 125 g" (V); spin class B 45-54 % water (Reg. (EU) 1061/2010, V) |
| Rack | 0.60 x 0.45 m frame, 12.7 mm rungs, opens to 75 deg, 5 N detent | estimate / derived | dowel 1/2 in (Madison Mill rack, V); the rest chosen for the counter stand-in |
| Open: within 3 deg + lock | | chosen | |
| Shake-out <= 40 % on the counter / L/2 / 0.5 s | | chosen | as hang_hand_towel (a shirt hanging in front of the counter edge is not on it) |
| Draped >= 20 % each side | | chosen | cloth.hang_over_bar default |
| Even >= 0.7; flat >= 0.7 | | chosen | "hangs evenly", "flat" |
| Rack force full <= 20 N, 0 at 40 | | chosen | standing check: <= 20 N fore-aft without a lean |
| Time full <= 25 s, 0 at 50 | | chosen | ~12-15 s (estimate) |

## 6. Assumptions

The text's list: 1 unfold + lock; 2 shake out; 3 drape over any rung; 4 evenly; 5 flat; 6 end state; 7 return.

## 7. Fakes (all pass)

rack_not_locked, lock_faked (51.1), bunched, uneven (64.4), no_shake (90.7), one_hand (C2 only), slow (M3 only),
no_return. Do-nothing 0; synthetic success 100.

## 8. Feasibility status

Nothing passed. Missing: the flip (cloth), the rack fixture, standing reach checks.

## 9b. The rack redesign after review (2026-11-14)

The counter-top folding rack (a 0.45 m frame hinged 0.15 m in, folded towards the person) put its free end inside the
standing body's pelvis, and the fakes folded it towards the wall instead (0.60 m in): no consistent design was
reachable. It is replaced by a floor-standing gull-wing airer to the right of the counter (builder
hoigenbench/sim/objects/a3_rack.py, rigid, builds on 3.14; rig in feasibility.md 2; text.md adaptation 1 rewritten).
- **"Open and locked" (adaptation, change rule a: the old item needed a detent no design could reach).**
  Old: hinge within 3 deg of 75 deg and the logged lock flag. New: hinge within 3 deg of the open stop (90 deg) AND the
  wing's logged pose horizontal (axis within 5 deg of the open direction); no flag (the wing rests on its stop by
  gravity). Fakes: `rack_not_open` (80 deg: X1, X3, X4 = 0), `angle_faked` (angle open, wing folded: X1 = 0).
- **C1 force (AUTHORING 14 #2).** Old: peak SUM of hand-force magnitudes over the episode. New: the
  peak NET hand force vector on the wing over [E2, E3]. Fake `squeeze_on_wing` (an opposing 15 N pair): nothing lost.
- **Rungs from the pose.** Old: rungs at their open-pose constants; E6 did not need the rack open.
  New: the rungs' world positions come from the wing's logged pose every frame (constants objects.rack.rungs_local),
  and "draped" (E6) needs the rack open.
- The front half lying on lower rungs at 75 deg no longer applies: the open wing is horizontal and the shirt
  hangs between the rungs, free to 0.63 m above the floor.
Tests: tests/test_rubric_hang_wet_shirt.py 13/13.

### Every body link may touch the wet sheet (2026-11-16; AUTHORING 14 hole 11; change rule (b))
- **Old rule:** C3 allowed only R_hand / L_hand on the wet sheet.
- **New rule:** every body link may touch the limp wet sheet (forearms, arms, torso, pelvis, legs); the feet floor-only stay.
- **Evidence:** a real flex wet sheet held up drapes on the forearms and body in every normal performance (as in fold_blanket
  and peel_banana). Fake `sheet_on_body` (1 N on the sheet, 5.5-9 s): 94.00 before (C3 0), 100.00 after; success unchanged.
  - v5: E7's "touching nothing but the rack": the counter counts only above 0.19 N (~10 % of the shirt's weight); the floor at any touch.
  - v6: E6 / E7 / X5: >= 70 % of the vertices along the rung's span (ends minus 5 cm), "flat" clipped to the span; E7 / X5 fail while the post / bracket (rack_frame) carries > 0.19 N and more than the rung.
