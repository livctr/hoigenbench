# dog_food_bowl (ADL-026 "Fill the dog's food bowl"): rubric

2026-11-15. Implementation: tasks/dog_food_bowl/rubric.py. Text: tasks/dog_food_bowl/text.md.
100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

- Logged: entities `bin` (the lid), `bin_box` (the static bin), `scoop`, `kibble` (560 particles, log["particles"]),
  `bowl`, `mat`, table, chair, floor; extra `bin_q` (the lid's hinge angle, rad; LidHook, reports only).
- Scene constants: objects.bin.box (pos, quat, outer, wall), rim_z_world, particles (radius, mass_each, v_p);
  objects.scoop: the cup scoop (catalog measuring_cup_1cup): interior_profile (z, r in the cup frame), interior
  (its bounding box, fakes only), handle (a, b, r: the flat handle's centre line and half width), level_count_geometric
  (V / v_p = 62); the rubric's level scoop is LEVEL_N = 64 (calibrated; see Rubric changes);
  objects.bowl.interior_profile; objects.mat.half_extents.
- Derived signals: kibble masks (T, N): in the scoop (the cup's round interior + a heap of one piece diameter), in the bowl (its
  profile), in the bin (its interior box, below the rim), spilled (none of these). `from_scoop` (T, N): a piece in the
  bowl whose first bowl frame follows a frame in the HELD scoop within 1 s. scoop_held = grasped by either hand (thumb
  or palm opposing >= 2 fingers) or touched by both hands. scoop_out = the scoop's frame >= 1 cm over the rim or outside
  the bin's footprint.
- Lid crossings: the angle crosses the threshold with a body link on the lid within 0.1 s or over >= 50 % of the sweep.

| ID | event | definition (first frame) |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | lid opened | lid >= 60 deg, moved by the body (crossing rule) |
| E3 | scoop grasped | scoop_held for >= 0.2 s |
| E4 | a scoopful out | after E3: held, out of the bin, >= 25 % of a level scoop in it, for >= 0.2 s |
| E5 | poured | after E4: from_scoop count >= 25 % of a level scoop |
| E6 | scoop back | after E5: the scoop inside the bin, still, no hand for 0.5 s; the hand let go of it inside the bin's footprint <= 5 cm over the rim |
| E7 | lid closed | after E2 (and E6 when it fired): lid <= 3 deg, moved by the body |
| E8 | hands home | after E7: both wrists within 5 cm / 30 deg of their start, stationary |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 6 | the steps in the stated order | share of E1<E2, E2<E4, E3<E4, E4<E5, E5<E6, E6<E7, E7<E8 that hold |
| M2 | 2 | stays seated | K.check_seated (x progress) |
| M3 | 4 | person-like time | onset -> E7: full <= 25 s, 0 at 50 s |
| M4 | 6 | plausible motion | K.check_plausibility (x progress) |
| M5 | 2 | reaches toward the scoop | path ratio of the first scoop hand to E3 |
| M6 | 5 | both hands return | K.check_home both (gate E7) |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 5 | the scoop held by its handle | share of the hands' contact force on the held scoop within 6 mm of the handle capsule: 0 at 50 %, full at 90 %; 0 if never held (hole 20) |
| C2 | 6 | the scoop never dropped | longest run with no hand and no support on the scoop in [E3, E6]: full <= 0.1 s, 0 at 0.5 s (gate E4); parked on a support is free (hole 19) |
| C3 | 7 | only allowed contacts | K.check_allowed_contacts: hands on bin / lid / scoop / kibble / bowl / mat / table; forearms and arms on the bin and its rim (hole 18); kibble anywhere (x progress) |
| C4 | 4 | the lid worked with a person-like force | peak NET body force on the lid within 0.5 s of E2 / E7: full <= 10 N, 0 at 30 N; 0 if neither event (hole 20); net, not summed (hole 2) |
| C5 | 4 | the scoop not squeezed | grip / load (sum of hand normal forces / (scoop + load) m|a - g|) while held up out of the bin: full <= 12, 0 at 36; 0 if never held up |
| C6 | 4 | the bowl stays upright on its mat | bowl and mat displacement at the end: full <= 2 cm, 0 at 6 cm (the min of the two), x upright on the mat (gate E5) |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 5 | the lid opened | E2 |
| X2 | 7 | a scoopful taken out | peak load of the held scoop out of the bin / level: 0 at 25 %, full at 60 % (gate E3) |
| X3 | 14 | the bowl holds one scoop | from_scoop at the end / level: band 0.3 / 0.6 / 1.4 / 2.0 (gate E4) |
| X4 | 6 | little spilled | spilled / (poured from the scoop + spilled) at the end: full <= 5 %, 0 at 25 % (gate E5) |
| X5 | 5 | the scoop put back | E6, in the bin at the end, no hand on it at the end (gate E4) |
| X6 | 6 | the lid closed at the end | E7, lid <= 3 deg at the end, nobody on it in the last 0.5 s (gate E2) |
| X7 | 2 | one scoop | loaded trips out of the bin: 1 full, 2 half, else 0 (gate E4) |

## 4. Gating and anti-exploit

- Doing nothing: hygiene items x progress; every end-state item gated (the lid starts closed and the scoop starts in the
  bin: X5 / X6 gated on E4 / E2, hole 8; C6 on E5). Null fake <= 2.
- Each event gated on its action: the lid events need the body on the lid (a tampered angle earns nothing:
  `lid_ghost`); the scoopful needs the scoop HELD (the ADL names the tool: `dragged_no_grasp`); the pour counts only
  pieces that left the held scoop within 1 s of entering the bowl (`kibble_by_hand`, `unheld_pour`, hole 7); the scoop
  back needs a hand release inside the footprint, low (`scoop_tossed`, hole 7) and 0.5 s with no hand (`scoop_held_at_end`,
  hole 9); the lid closed needs no body on it for the last 0.5 s (`lid_held_at_end`, hole 9).
- Holes checked (AUTHORING 14): 1 (events need the action: above); 2 (C4 net force: `lid_squeezed` 100); 3 (no
  increment sums: counts are per-piece masks, trips are runs); 4 (the release is the end of the hand contact before
  the rest; a later tap is ignored: `tap_after_release`); 5 (the lid by any body link; the scoop events need the grasp
  because the ADL names the tool); 6 (starts drawn with a >= 5 mm bin-mat gap; smallest 2.4 cm); 7 (above); 8 (above;
  `lid_only` <= 25); 9 (above); 10 (C6 judges the end pose, not carrying); 11 (kibble allowed on every link); 13
  (either hand, handovers: `handover`, `mirrored_hands`); 14 (no speed band); 17 (no fall item); 18 (arms on the bin);
  19 (`parked_loaded`); 20 (C1 / C4 / C5 return 0 when their action never happened). Not applicable: 12, 15, 16.
- Manner items never gate: C1 (handle), C5 (grip), M3 (time), X7 (trips).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| CROSS_S, SWEEP_FRAC | 0.1 s, 50 % | chosen | kettle_fill's crossing rule |
| Q_OPEN | 60 deg | chosen | room for the scoop and the hand (text reading 2) |
| Q_CLOSED | 3 deg | chosen | resting closed (the lid's stop at 0) |
| LEVEL_N | 64 pieces | calibrated | a struck-off cup scoop in this simulation: median of 3 rig scoops on 3 pile seeds (63 / 64 / 64); see Rubric changes |
| LOAD_FRAC, POUR_FRAC | 25 % of a level scoop | chosen | a real, if small, scoopful (unchanged by the cup-scoop change) |
| POUR_LOOK_S | 1.0 s | chosen | a piece falls from the scoop to the bowl in < 0.3 s |
| OUT_DZ | 1 cm | chosen | the scoop's frame over the rim |
| REST_S | 0.5 s | chosen | AUTHORING 14 hole 9 |
| LOWER_DZ | 5 cm | chosen | put back, not dropped (text reading 7) |
| HEAP_PIECES | 1 diameter | chosen | a heaped scoop |
| AMOUNT_BAND | 0.3 / 0.6 / 1.4 / 2.0 | chosen | "one scoop" (text reading 5) |
| LOAD_RAMP | 25 % / 60 % | chosen | X2 |
| SPILL | 5 % / 25 % | chosen | "little spilled" (text reading 6) |
| TIME | 25 / 50 s | estimate / chosen | ~15 s for a person (rubric.py comment), 0 at 2x |
| LID force | 10 / 30 N | derived / chosen | the lid needs ~1.5 N at the tab (lidded_box frictionloss + weight) |
| CRUSH | 12 / 36 | derived / chosen | handle cantilever ~7-11 x load (rubric.py comment; Flanagan & Wing 1997 band), 0 at 3x |
| HANDLE | 50 % / 90 %, 6 mm | chosen | C1 |
| DROP | 0.1 / 0.5 s | chosen | kettle_fill C1 |
| BOWL | 2 / 6 cm, 10 deg | chosen | C6 |
| HOME | 5 / 20 cm | chosen | as drink_water / tv_remote M8 |

### Rubric changes

**The scoop is a cup, and a level scoop is a rig count (2026-11-15).**
- Old: an open-front scoop; a level scoop = its geometric level count (level volume / v_p = 49 then 50).
- New: the cup scoop (catalog measuring_cup_1cup, text.md adaptation 6); a level scoop = LEVEL_N = 64 pieces, the
  count left in this cup after a strike-off on this task's kibble, bin interior and solver options: rig scoops
  (a rice rig in side mode: mouth sideways 85 deg, axis 1 cm under the pile top, a mouth-first
  sweep along the diagonal, roll upright, lift, strike off with a finger) on 3 pile seeds struck off 63 / 64 / 64 at a
  30 N cap (63 at 20 N); median 64.
  A poured reference cup (kibble dropped in, struck off, no scoop) holds 57; the geometric count
  V / v_p is 58 in the rig's bed and 62 in the task's settled pile. The in-scoop count is the cup's round interior
  (radius r(z) + 1 mm, floor - 1 mm to the rim + one piece diameter).
- Evidence: the open scoop kept 8-16 % of a level scoop after a lift in the first rig (spheres roll out of the open
  front), so E4 was unreachable; the cup lifts 75-77 pieces out of the bin (117-120 % of LEVEL_N) at 20-30 N.
- LOAD_FRAC, POUR_FRAC, AMOUNT_BAND, LOAD_RAMP unchanged (E4 needs 16 pieces, E5 16 in the bowl).
- Tests: tests/test_rubric_dog_food_bowl.py (fakes regenerated on the new rest log); no stored body runs to re-score.

**The spill share's denominator (2026-11-15; minor fix after review).**
- Old: X4 = spilled / (all kibble in the bowl + spilled) at the end, so kibble put into the bowl another way (by hand,
  not from the scoop) diluted a spill.
- New: X4 = spilled / (kibble poured from the held scoop into the bowl, the X3 count + spilled).
- Evidence: fake `hand_kibble_dilutes_spill` (a 30 % spill, then 40 bin pieces put into the bowl without the scoop):
  X4 2.02 -> 0 / 6, total 96.02 -> 94.00. Success 100, `spilled` 94.00, a 10 % spill 98.69: unchanged.
  Stored body runs: none.

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings" (10 readings: which hand; "lift the lid"; "take a scoop";
"pour it into the bowl"; "one scoop"; "little spilled"; "put the scoop back"; "close the lid"; the bowl and the mat;
the table stand-in).

## 7. Lessons applied, and the fakes

- Kibble counted per piece from the logged positions; the pour credited only through the held scoop (hole 7).
- Lid events by the crossing rule with any body link (hole 5); mechanism state re-checked against contacts.
- Fakes (tasks/dog_food_bowl/fakes.py): success (>= 97) and 24 EXPLOITS (section 4).

## 8. Feasibility status

See source/feasibility.md. No body has attempted the task. The scooping itself (a scoopful retained by a held scoop
out of a frictional sphere pile) is the hardest step; the rig's numbers are in feasibility.md section 2.
