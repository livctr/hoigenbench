# rice_to_pot (ADL-051) rubric: Measure a cup of rice into a pot

Draft v1 (2026-11-15). Seated at a table with a cooktop slab (seated variant). Patterns: tasks/soda_pour
(pour, particle counts), tasks/toys_in_lidded_bin (lid angle from the lid's pose), the authoring rules (either hand,
AUTHORING 14 holes 1-20). Implementation: tasks/rice_to_pot/rubric.py; fakes: tasks/rice_to_pot/fakes.py; tests:
tests/test_rubric_rice_to_pot.py.

## 0. Primitives

- **Logged:** the body links; objects `canister` (the lid; entities canister, canister_box), `cup`, `pot`; particles
  `rice` (1000 spheres r 5 mm, ~1.0 mL of bed each); extra/canister_q (the lid hinge, compared, not trusted).
- **Scene constants:** canister box pose, interior box (centre, half sizes), lid joint; cup interior profile (catalog
  measuring_cup_1cup less its wall: 237 mL to the rim), rim_z 0.048, mass 0.091 kg; pot interior profile (1.67 L).
- **Derived signals:** lid angle = angle between the lid's and the box's z axes (pose-derived); per frame and particle:
  in the cup (inside the cup's interior radius + 2 mm, from its floor to 4 r above the rim, in the cup frame), heap
  (in the cup with the centre above rim - r/4), in the pot (pot profile + 3 mm, not in the cup), in the canister
  (interior box + 2 mm, not in the cup), out (none of these).
- **Grasp predicate:** K.grasped_by (thumb or palm opposing >= 2 long fingers, > 0.5 N), either hand ("held").

| ID | Event | Definition (first frame meeting it; undetected = infinity) |
|---|---|---|
| E1 | Hand on the canister | a hand link touches the lid or the box |
| E2 | Lid opened | lid angle >= 60 deg with a body link on the lid in the 1 s before (any link: hole 5); v4: when the lid STARTS >= 60 deg open, the first frame a hand touches the cup or the canister with the lid still >= 60 deg |
| E3 | Cup taken | after E2: the cup held >= 0.2 s |
| E4 | Rice scooped | after E3: the held cup holds >= 60 % of a level cup |
| E5 | Cup leveled | after E4: held, tilt <= 15 deg, 85-115 % of a level cup in the cup, heap <= 4, for 0.5 s |
| E6 | Pour start | after E5: >= 3 particles in the pot, the cup held and tilted >= 45 deg in the 0.5 s before (hole 7) |
| E7 | Pour end | after E6: pot count steady (< 1 change) over 1 s, cup within 30 deg of upright |
| E8 | Cup returned | after E7: the cup's base centre in the canister's interior, or (v5) the cup upright (tilt <= 20 deg) on the table with its base within 1.5 cm of its start height, still, no body link, for 0.5 s (hole 9) |
| E9 | Lid closed | after E7 (and E8 if any): a downward crossing of 3 deg with a body link on the lid in the 1 s before, then closed with no body link for 0.5 s, closed throughout (hole 9) |
| E10 | Hands home | after E9: both wrists within 5 cm / 30 deg of t = 0, stationary |

E9 waits for E7, not E8: a cup left out of the canister costs X6 only, not the lid (AUTHORING 14 "a cliff").

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in order | fraction of E2<E3, E4<E5, E5<E6, E7<E8, E8<E9, E9<E10 |
| M2 | 2 | Stays seated | K.check_seated; x progress |
| M3 | 4 | A person's pace (~15-20 s) | earlier wrist onset -> E10: full <= 30 s, 0 at 60 s |
| M4 | 5 | Plausible motion | K.check_plausibility (cup, pot; table, chair, cooktop), reach smoothness of the hand that touched the canister first (either hand); x progress |
| M5 | 5 | The level cup is carried to the pot without losing rice | gate E6; in-cup count at E5 minus at 0.5 s before E6, share of a level cup: full <= 3 %, 0 at 12 % |
| M6 | 5 | Hands back to the lap | gate E9; mean of K.check_home R and L |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 7 | The cup is held in a grasp from the scoop through the pour | gate E4; K.check_predicate(held(cup), E4, E7) |
| C2 | 6 | Person-like grip on the filled cup | gate E4; K.check_grip_band (0 at 2.0, full 4.5-6.2, 0 at 12) for the hand holding it at E6, mass = cup + a level cup of rice (0.091 + LEVEL_N x 0.76 g) |
| C3 | 7 | Only the hands touch the objects; arms may rest on the canister; rice anywhere on the body | K.check_allowed_contacts: hands on canister, lid, cup, pot, rice, cooktop, table top; forearms / arms on the canister and lid (hole 18) and the table top; rice on any body link (granular: hole 11); x progress |
| C4 | 5 | The lid is lowered gently | gate E9; peak lid angular speed below 5 deg in the 3 s before E9: full <= 3 rad/s, 0 at 8 (as toys_in_lidded_bin) |
| C5 | 5 | The pot stays on its burner | gate E6; the pot's travel on frames with no hand grasping it: full <= 1 cm, 0 at 5 cm (carrying it in a grasp is free: hole 10) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| (X1) | 0 | (removed in v4: the lid starts open; its 4 points went to X7) | - |
| X2 | 5 | A cup is scooped | E4 |
| X3 | 8 | The cup is leveled at the rim | E5 |
| X4 | 14 | **One level cup of rice in the pot** (success criterion 1) | needs E6; the count at the last frame of grains in the pot POURED FROM THE HELD CUP (first pot frame within 1 s after a frame in the held cup; CHOICE RP-1) vs LEVEL_N: full within +-10 %, 0 at +-35 % |
| X5 | 4 | Little rice spilled | gate E6; "out" count at the end / LEVEL_N: full <= 3 %, 0 at 15 %; x min(1, poured-from-the-cup count / LEVEL_N) (hole 20; CHOICE RP-1) |
| X6 | 3 | The cup is returned | E8 |
| X7 | 11 | **The canister is closed** (success criterion 2; v4: 7 -> 11) | 0 unless E2 (hole 8); 1 if E9 and the lid < 3 deg at the last frame |

## 4. Gating and anti-exploit (AUTHORING 14; each fake is in fakes.EXPLOITS)

| hole | applies? | closed by | fake |
|---|---|---|---|
| 1 touch-only | yes | E4 needs the held cup to hold >= 60 % of a level cup; C1 / C2 gate on E4 | cup_touched_only |
| 2 force sums | no force-direction item | - | - |
| 3 abs increments | no rotation / stroke count | - | - |
| 4 release = last touch | E8 / E9 use "no body link for 0.5 s" windows started at the state, a later tap does not undo them | tap_after_close |
| 5 outcome gated on a hand manner | yes: E2 / E9 accept any body link on the lid | lid_by_forearm |
| 6 starts interpenetrate | canister-pot gap >= 5 mm enforced in the draw (closest 39 mm) | taskcheck --starts |
| 7 goal reached by an object nobody carries | E6 needs the held cup tilted >= 45 deg in the 0.5 s before; X4 needs E6 | toss |
| 8 free points with nothing done | X7 0 unless E2 (the lid starts closed); X5 / C5 / M5 gated on E6 | never_opened |
| 9 end state read with the hand doing the job | E8 / E9 need no body link for 0.5 s; X7 needs E9 | cup_kept, lid_held_shut |
| 10 carrying counted as pushing | C5 counts the pot's travel only while no hand grasps it | (pot_knocked: a shove while free) |
| 11 limp material on the body | rice allowed on every body link | - |
| 13 role pinned to the first hand | "held" = either hand; C2 follows the hand holding the cup at E6 | left_hand_roles |
| 17 fell off while held | spill counted at the last frame only (rice at rest outside every container) | - |
| 18 arm on the work opening | forearms / arms allowed on the canister and lid | - |
| 19 parked object | C1 runs only E4 -> E7 (a full cup is not parked between scoop and pour in the text) | - |
| 20 full credit for an absent action | X5 scaled by the amount poured; C4 / C5 / M5 gated | toss (X5 gated) |
| 21 set-down window at hands-off | no set-down force item (C4 judges the lid's speed over the 3 s before E9) | lid_slam |
| 22 source particles counted in the target | "in the pot" excludes "in the cup" (`pot & ~cup`) | rim_dip_no_pour |
| capture / cliffs | E9 waits for E7, not E8 | cup_kept (lid still closes) |

Other fakes: never leveled (no_level: heap of 30), a 70 % cup (under_scoop), two cups in the pot (double_scoop),
80 % poured (partial_pour), lid left open, lid slam, 40 particles spilled, 30 lost on the way, the pot shoved 6 cm,
2.5x slower.

## 5. Thresholds (labels; rubric.py has the same next to each constant)

| constant | value | label / source |
|---|---|---|
| HOLD_S | 0.2 s | chosen (drink_water / tv_remote) |
| OPEN_MIN | 60 deg | derived: lid front edge 0.137 sin 60 = 0.12 m over the rim: room for the hand and the 4.8 cm cup |
| CLOSED_MAX | 3 deg | chosen (toys_in_lidded_bin) |
| LID_HAND_S | 1 s | chosen (soda_pour / refill_soap) |
| LEVEL_N | 222 | calibrated (2026-11-15): median struck-off count of 4 heaped rig scoops (221 / 224 / 249 / 220; feasibility.md section 2); geometric level count 233-236 (V_rim / bed volume per grain); a poured, struck-off reference cup holds 247 |
| SCOOP_FRAC | 60 % | chosen |
| LEVEL_LO / HI | 85 / 115 % | chosen around the rig's strike-off spread (99-112 %) and the poured reference (111 %) (feasibility.md section 2) |
| HEAP_MAX | 4 | calibrated: single-pass strike-offs leave 0-4 centres above the rim in 4 of 5 rig trials (9 in one); heaped scoops show 6-17 before the strike-off |
| LEVEL_S | 0.5 s | chosen |
| UPRIGHT | 15 deg | chosen (refill_soap) |
| POUR_TILT | 45 deg | chosen (soda_pour / liquid_medicine) |
| POUR_START | 3 | chosen (liquid_medicine) |
| POUR_END | 1 s, < 1 particle | as soda_pour E5 |
| POUR_LOOK_S | 1 s | chosen (as dog_food_bowl; CHOICE RP-1): a grain reaches the pot < 0.3 s after leaving the cup's lip |
| RETURN_S / CLOSE_S | 0.5 s | chosen |
| TABLE_DZ | 1.5 cm | chosen (v5): the returned cup's base back at its start height on the table (the cooktop / pot floor are >= 4 cm higher) |
| TOL_FULL / ZERO | 10 % / 35 % | estimate: a person's dry-cup measure repeats within ~5-10 % (U); one 10 mm layer is ~8 % of this cup / chosen |
| SPILL | 3 % / 15 % of a level cup | chosen |
| CARRY | 3 % / 12 % of a level cup | chosen |
| TIME | 30 / 60 s | estimate (~15-20 s, no timed source) / chosen 2x |
| GRIP_BAND | 2.0 / 4.5-6.2 / 12 | derived (H's grip-load v2, AUTHORING 7.4) / chosen |
| LID_W | 3 / 8 rad/s | chosen (toys_in_lidded_bin C4) |
| POT_SLIDE | 1 / 5 cm | chosen |

## 6. Ambiguities

See ../text.md "Ambiguities and readings" (9 readings). Open: whether a person would count a slightly rounded cup as
"level" (the 115 % ceiling, chosen); the 10 mm stand-in grains make the surface coarser than rice (text.md adaptation
2).

## 7. Changes

Before review, the authoring rigs re-calibrated LEVEL_N (262 -> 222), LEVEL_HI (112 -> 115 %) and HEAP_MAX (3 -> 4) from rigs
(feasibility.md section 2) and moved the canister (layout v2, reach 9/9 A); no policy had run the task.

- **CHOICE RP-1 (2026-11-15; minor H, AUTHORING 14 hole 7 class).**
  - Old: X4 (and X5's fill share) read ALL rice in the pot at the end once E6 had fired, although text.md reading 4
    says rice that reaches the pot any other way than the held cup's pour does not count.
  - New: X4 / X5 count only grains whose first frame in the pot follows a frame in the HELD cup within POUR_LOOK_S
    (1 s), as dog_food_bowl's from_scoop. E6 / E7 are unchanged (E6 already needs the held, tilted cup).
  - Evidence: fake `hand_topup` (80 % poured, then 20 % of a level cup of canister rice put into the pot without the
    cup): 99.98 (X4 14) -> 93.44 (X4 8.25, as `partial_pour`). Success 100, `partial_pour` 93.44, `spill` 91.51,
    `toss` 33.33, `double_scoop` 86.00 unchanged (its second cupful now rides in the held cup, as a second scoop would).
    Stored body runs: none.
- **RP-2 (docs only):** text.md reading 3, the E5 row, rubric.py's E5 docstring / description and section 6 said
  85-112 % and <= 3 grains above the rim; the code (the rig calibration) is 85-115 % and <= 4. The docs now match.
- **Task v4 (2026-12-04; env change).** The lid starts
  open at 88 deg (a22_rice opt-in `lid_start_deg`; 64 was tried first: the scoop hand pushed the lid to 73). When the lid starts >= OPEN_MIN, E2 = the first frame a hand touches the
  cup or the canister with the lid still open (a do-nothing run fires nothing; a closed start keeps the old rule); X1 (4) removed, X7 7 -> 11 (manipulation still 45). E9 / X7 unchanged: closing still needs a
  body-driven downward crossing of 3 deg and a let-go closed lid, so nothing is free for a lid left open (fakes
  start_open / start_open_left_open). fakes.set_lid now turns the lid from the closed (box) frame, not the rest frame.

## v5 change note (2026-12-04)
A full bin: 1590 -> 2800 grains (bed top ~1.2 cm under the rim). E8 also accepts the cup set back upright on the table
(TABLE_DZ), since a cup standing on a full bed keeps the lid from closing. Every other item, threshold and weight unchanged.
