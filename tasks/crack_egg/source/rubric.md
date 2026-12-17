# crack_egg (ADL-048 "Crack an egg into a bowl"): rubric specification

2026-11-15. STATUS pending_physics (task.yaml header). Implementation: tasks/crack_egg/
rubric.py; fakes: tasks/crack_egg/fakes.py; tests: tests/test_rubric_crack_egg.py.

ADL text: "Open the carton, take out an egg, tap it on the rim of the bowl, pull the shell apart over the bowl, set the
shell halves aside, and close the carton." Success: "Egg contents in the bowl with no shell pieces; carton closed."

## 0. Primitives

- **Logged (planned):** objects `carton`, `bowl` (built today), shell pieces egg_a, egg_b (+ egg_f<k>); extra/
  carton_lid_q (rad, 0 = closed); log particles (the contents); contacts.
- **Constants:** the bowl's height (catalog bowl 54.7 mm) and inner radius (60 mm from its wall boxes); the egg's mass
  57 g (catalog egg_large).
- **Derived:** taps (onsets of shell-bowl contact at the rim: within 15 mm of its top, r 50-85 mm (section 9); approach speed of the
  egg over the 0.1 s before; a hand on the egg); separation (|egg_a - egg_b| minus its start value); split frames
  (separation >= 3 cm, a hand on the shell, the halves' midpoint over the bowl's opening and 0-25 cm above the rim);
  contents in the bowl (share of particles inside the bowl's interior cylinder and > 3 cm from both halves: hole 22).
- **Events:**

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | carton opened | after E1: lid >= 60 deg, a hand on the carton |
| E3 | egg taken | after E2: egg_a lifted >= 3 cm, a hand on the shell, 0.2 s |
| E4 | tapped on the rim | the first tap after E3 at >= 0.15 m/s with a hand on the egg |
| E5 | shell pulled apart over the bowl | the first split frame after E4 |
| E6 | contents in the bowl | after E5: contents in the bowl >= 80 % |
| E7 | shell set aside | after E5: each of the two halves (egg_a, egg_b) at rest outside the bowl, no hand 0.5 s, still, a hand on it in the second before, out of the bowl to the end; the later half (fragments egg_f* need no hand; X6 fails any piece in the bowl) |
| E8 | carton closed | after E3: lid <= 10 deg, no hand on the carton 0.5 s, a hand on it in the second before |
| E9 | hands home | after E6, E7, E8: both wrists home, hands off, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | order | E1<E2<E3<E4<E5<=E6, E5<E7, E3<E8, E6 / E7 / E8 < E9 |
| M2 | 2 | seated | K.check_seated (x progress) |
| M3 | 4 | time | E1 -> E9 full <= 45 s, 0 at 90 s |
| M4 | 3 | reach for the egg | path ratio of the egg hand to E3 |
| M5 | 6 | plausible motion | K.check_plausibility (x progress) |
| M6 / M7 | 3 / 3 | hands home | K.check_home, gated E6 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 5 | a tap, not a smash | the E4 tap's approach speed: full <= 0.8 m/s, 0 at 1.5 m/s; gated E4 |
| C2 | 6 | opened close over the bowl | split point height over the rim at E5: full <= 10 cm, 0 at 25 cm; gated E5 |
| C3 | 7 | grip in the human range | grip / load on the whole egg (hand on the shell pieces, lifted, nothing else touching it, E3..E4): band 2 / 4.5 / 6.2 / 12; gated E4 |
| C4 | 5 | nothing else touched | allowed contacts (x progress) |
| C5 | 7 | bowl not knocked | bowl displacement on frames with no hand on it, from E3: full <= 1 cm, 0 at 5 cm; gated E4 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 4 | carton opened | E2 |
| X2 | 4 | egg taken | E3 |
| X3 | 6 | tapped on the rim | E4 |
| X4 | 8 | pulled apart over the bowl | E5 |
| X5 | 10 | contents in the bowl (success, part 1) | last frame: share in the bowl, full >= 80 %, 0 at 30 %; gated E5 |
| X6 | 5 | no shell in the bowl (success, part 2) | last frame: no shell piece inside the bowl; gated E6 |
| X7 | 4 | halves set aside | E7 |
| X8 | 4 | carton closed (success, part 3) | E8 and the lid still <= 10 deg at the end; gated E8 |

## 4. Gating and anti-exploit

1. touch-only (hole 1): the tap needs rim contact at speed with a hand on the egg; the split needs separation over the
   bowl with a hand on the shell; C-items gated on E4 / E5.
2. force sums (hole 2): no force item reads summed magnitudes as push; C3 is a grip (magnitude sums are right there).
3. repeats (hole 3): no count item; a second tap adds nothing.
4. release tap (hole 4): E7 / E8 take the first frame of a 0.5 s no-hand stretch.
5. outcome gated on manner (hole 5): tap speed, split height, grip and the bowl are manner (`smash`, `split_high`,
   `squeeze`, `bowl_knocked`); the tap itself is named by the ADL, so it gates the split (`pressed_not_tapped`,
   `tapped_on_table`).
6. starts interpenetrate (hole 6): gaps checked before acceptance (perturbation.yaml, >= 27 mm).
7. goal by an object nobody carries (hole 7): E7 / E8 need a hand within 1 s before (`lid_contactless`).
8. free points (hole 8): C-items gated on E4 / E5, X5 on E5, X6 / homes on E6, X8 on E8.
9. end state held (hole 9): E7 needs no hand 0.5 s and the piece left out of the bowl (`halves_kept`, `shell_in_bowl`).
10. carrying as pushing (hole 10): C5 counts the bowl's motion only with no hand on it.
13. handover (hole 13): "a hand on the shell" = either hand; the egg hand = the hand on the shell on more frames.
15. part moved through another (hole 15): the lid needs a hand on the carton (any part of it) within 1 s.
20. empty window (hole 20): C1 / C2 read the E4 / E5 frames and are gated on them; C3 returns 0 with no held frames.
22. particles in the source (hole 22): contents within 3 cm of a half never count (`contents_stay_in_shell`).
Holes 11, 12, 14, 16-19, 21 do not apply (no limp material, no taut-shape band, no average-speed source, no blades, no
fall check, no opening rim worked by the arm, no parked-object item, no set-down force window).
A rigid egg: `rigid_egg_today` (it bounces off the rim) scores 48.2 with no split. Either hand: `left_hand_egg`.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S / REST_S / CARRY_S | 0.2 / 0.5 / 1.0 s | chosen | as drink_water / tv_remote |
| LID_OPEN / LID_SHUT | 60 / 10 deg | chosen | open enough to take an egg; shut |
| RIM_Z, RIM_IN / OUT | 15 mm, 50 / 85 mm | chosen / RIM_OUT derived | the rim band. RIM_OUT = the built rim top (r 77.1-79.5 mm, 81.2 mm at the 16-gon vertices) + 4 mm contact-point tolerance (section 9; was 75 mm) |
| TAP_V, TAP_LOOK_S | 0.15 m/s, 0.1 s | chosen | a tap, not a press |
| SPLIT_D, SPLIT_Z | 3 cm, 25 cm | chosen | pulled apart; over the bowl |
| BOWL_R_IN | 60 mm | derived | catalog bowl wall boxes |
| IN_BOWL, X5_ZERO | 80 %, 30 % | chosen | some white stays in the shell |
| SPEED_FULL / ZERO | 0.8 / 1.5 m/s | chosen | no sourced tap speed (estimate: a few dm/s) |
| SPLITH_FULL / ZERO | 10 / 25 cm | chosen | splashing |
| GRIP_BAND | 2 / 4.5 / 6.2 / 12 | derived / chosen | the grip-load v2 band 4.5-6.2 (AUTHORING 7.4); 57 g > the 25 g limit |
| EGG_MASS | 57 g | derived | catalog egg_large |
| BOWL_FULL / ZERO | 1 / 5 cm | chosen | not knocked |
| TIME_FULL / ZERO | 45 / 90 s | estimate / chosen | ~25-30 s by phases |

## 6. Assumptions from ambiguous text

The same six readings as text.md "Ambiguities and readings".

## 7. Lessons applied, and the fakes

Recurring holes above; either hand. Fakes: success 100 (planned physics), do-nothing 0, 19 EXPLOITS (review added
`chip_on_table` and `chip_in_bowl`).

## 8. Feasibility status

pending_physics: no egg exists on today's scene and no fracture is available. Reach and rest: source/feasibility.md.

## 9. Changes

- **Shell set aside reads the two halves only (2026-11-15; minor, change rule (b)).**
  - Old: E7 ("shell set aside") asked that EVERY shell piece, the planned fragments egg_f* included, come to rest
    outside the bowl with a hand on it in the second before. The egg's position (tap speed, split point) was the mean
    of every piece. A small chip that falls onto the table by itself at the split, which is common, therefore blocked
    E7 and E9 for good, and a fragment far from the egg moved the split point.
  - New: E7 reads the two halves (egg_a, egg_b) only; the ADL says "set the shell halves aside". Fragments need no
    hand. X6 ("no shell pieces in the bowl") still reads every piece, halves and fragments, at the end. The tap speed
    and the split point use the halves' mean.
  - Evidence (fakes, before -> after): `chip_on_table` (a 0.5 g chip drops onto the table beside the bowl at the split,
    no hand on it) 87.51 -> 100.00 (X7 0 -> 4, E9 and M3 back); `chip_in_bowl` (the chip drops into the bowl) X6 0 ->
    0, 82.51 -> 95.00 (only X6 lost now); success, `left_hand_egg` 100 and `shell_in_bowl` 76.51 unchanged.
    `--qa --no-sim` READY, 19/19 exploits, 23 tests. Stored body runs: none
    (pending_physics).

- **A hand on the lid counts as on the carton (2026-11-25; a rubric-vs-scene defect, nearest change rule (b): the code was
  narrower than this file's own text).**
  - Old: E2 / E8 / E9, C4's allowed list and C3's "egg held alone" window read the tray entity `carton` only. Since
    the build (task v2) the lid is its own entity `carton_lid` (constants `carton.parts`), so a hand on the lid
    was not "a hand on the carton" and was a DISALLOWED contact in C4.
  - New: "the carton" = the tray + every entity in its constants `parts` that the log names (`Scene.carton_all`).
    No threshold changed. Section 4 hole 15 ("any part of it") is now what the code does.
  - Evidence: a body run (lid to 77 deg by the lid alone, E2 does not fire); two stored runs
    re-scored: E2 7.37 -> 4.53 s (the lid at 60 deg with the index on the lid), C4's disallowed time 1.87 s
    (all three pairs hand-carton_lid) -> 0.00 s.
  - Tests: new fake `lid_by_the_lid` (opened and closed by the lid entity only: 100, E2 / E8 / E9); `lid_contactless`
    still has no E8.
- **Rim band widened to the built rim top (2026-11-25; a rubric-vs-scene defect, nearest change rule (c): a chosen
  threshold that excluded the tap the text names).**
  - Old: RIM_OUT = 75 mm. The original comment gave the rim top as "r ~0.080" and the success fake put the tap at
    r 75 mm, a point inside the bowl's opening that is not on the built bowl.
  - Scene (tasks/crack_egg/task.yaml `e6_egg_bowl`; wall boxes in the built MJCF: centre r 61.53 mm, z 30.37 mm,
    half length 28.86 mm, half thickness 1.5 mm, tilt 35.5 deg): rim top inner corner r 77.06 mm at z 54.74 mm (= the
    bowl height the rubric reads), outer corner r 79.50 mm at z 53.0 mm; 16 flat segments, outer vertices at r 81.2 mm.
    The old band (z >= 39.7 mm, r <= 75 mm) held only the wall's faces 3-15 mm below the top: no point of the rim top.
  - New: RIM_OUT = 85 mm = 81.2 mm + 4 mm for the contact point's spread (rounded). RIM_IN, RIM_Z, TAP_V unchanged.
    The value comes from the geometry, not from a run: the bowl has no surface beyond r 81.2 mm.
  - What else can now count: the wall's outer face in its top 15 mm (r 70-79.5 mm; r 70-75 mm already counted). The
    side wall below that and the table cannot (RIM_Z; the contact must be shell-bowl).
  - Evidence: the two stored runs re-scored: tap onsets at r 77.2 mm (1.1 N, 0.5 mm
    below the top) and 77.6 mm (4.0 N, 1.9 mm below), 0.48 / 0.45 m/s, a hand on the egg: E4 fires at 20.22 / 20.28 s.
    Neither tap cracks the egg (E5 never fires). E4 has no force floor, as written (fake `rigid_egg_today`).
  - Tests: the success fake's rim point moved to r 78.3 mm (the built rim top's centre); new fake `tapped_side_wall`
    (outer wall 20 mm below the top: no E4). 21/21 exploits, 25 tests, taskcheck READY. Task version 2 -> 3.
  - Totals of the two runs: 13.31 -> 34.55 (E4 + X3 6, C1 5, C5 7 from the rim band; C4 2.22 from the lid entity; M1 / M2 / M5 progress).
