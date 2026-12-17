# peel_banana (ADL-002 "Peel a banana"): rubric specification

2026-11-14. Implementation: tasks/peel_banana/rubric.py; fakes: tasks/peel_banana/fakes.py;
tests: tests/test_rubric_peel_banana.py. Mechanism kinds M2 + M3.

ADL text: "Take the banana from the bowl, snap the stem to split the peel, pull the peel down in strips, and place the
peeled banana on the plate with the peel beside it." Success: "Banana fully peeled, intact, and on the plate."

## 0. Primitives

- **Logged:** objects `banana` (the peel's base cup frame), `banana_flesh`, `plate`; entities `banana` (cup),
  `banana_<k>L` / `banana_<k>U` (flap k's lower / upper strip, k = a, b, c; a carries the stem), `banana_flesh`,
  `plate`; extra `banana_<k><L|U>_{x, xp, broken, tau}` (hinge opening rad, damage rad, fully peeled flag, law torque).
- **Constants** (a10_banana.py): flaps (lower / upper entities, laws), flesh name, plate radius 0.129 m.
- **Derived:** hand_on(ents) (any hand link > 0.5 N), flesh_in_peel (flesh-peel contact > 0.01 N), strip(k) (below),
  crush = peak (50 ms hold) of the summed hand force on the flesh.
- **Events** (first frame; undetected = infinity):

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | banana taken | after E1: lifted >= 3 cm off the table with a hand on the peel, 0.2 s |
| E3 | stem snapped | flap a's damage (either hinge) >= 0.05 rad, a hand on flap a's upper strip (the stem) within +-0.15 s |
| E4 | first strip down | strip(k): lower hinge >= 90 deg, a hand on that strip's upper link on >= 50 % of the frames from its last <= 25 deg frame (v3; was 10) |
| E5 | all strips down | the last of the three strip(k) frames |
| E6 | flesh out | after E5: no flesh-peel contact for 0.2 s with a hand on the flesh |
| E7 | on the plate | after E6: the flesh on the plate, no hand, off the peel, 0.5 s; a hand on it within 0.5 s before its first plate frame; landing speed <= 0.5 m/s |
| E8 | peel beside | after E5: the peel off every hand 0.5 s, resting on the table or plate, its cup or any point where it rests within plate radius + 12 cm of the plate centre (CHOICE 1), off the flesh; a hand on it within 1 s before |
| E9 | hands home | after E7 and E8: both wrists home, hands off, 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | phases in order | fraction of E1<E2<E3<=E4<=E5<E6<E7, E5<E8, E7<E9, E8<E9 |
| M2 | 2 | stays seated | K.check_seated (x progress) |
| M3 | 4 | person-like time | E1 -> E9: full <= 35 s, 0 at 60 s |
| M4 | 3 | the reach for the banana | path ratio of the E2 hand (either) |
| M5 | 6 | plausible motion | K.check_plausibility, reach of the E2 hand (x progress) |
| M6 / M7 | 3 / 3 | hands back to the lap | K.check_home R / L, gated on E7 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | each strip pinched while pulled | per strip: fraction of its opening window with a thumb opposing a finger on its upper link; full >= 50 %; mean of the three; gated E4 |
| C2 | 8 | the banana not squeezed (intact) | crush: full <= 8 N, 0 at 20 N; gated E6 |
| C3 | 5 | peeled in the hand | fraction of E3 -> E5 with banana + flesh off the table: full >= 80 %, 0 at 40 %; gated E4 (manner) |
| C4 | 5 | nothing else touched | K.check_allowed_contacts: hands on the banana, flesh, plate, table top; any body link on the peel (CHOICE 2) (x progress) |
| C5 | 5 | the peeled banana not dropped | flesh-table / floor contact after E6: full 0 s, 0 at 1 s; gated E6 |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 5 | take the banana | E2 |
| X2 | 8 | snap the stem to split the peel | E3 |
| X3 | 12 | pull the peel down in strips | strips down by hand / 3 |
| X4 | 8 | place the peeled banana on the plate | E7 = 1; E6 only = 0.25; gated E5 |
| X5 | 6 | the peel beside it | E8 |
| X6 | 6 | end: fully peeled, intact, on the plate | last frame: 0.5 flesh on the plate released and off the peel; + 0.25 if all strips down; + 0.25 if crush <= 20 N; gated E7 |

## 4. Gating and anti-exploit

Recurring holes (docs/AUTHORING.md s.14), each with its fake in fakes.EXPLOITS:
1. touch-only: a strip counts only with a hand on its END for >= 50 % of its opening (`shaken_open`, `flags_only`);
   the split needs a hand on the stem's strip (`no_hand_on_stem`).
2. force sums: C2 is a crush check (magnitude sum is the right measure there); no push / pull force item.
3. wiggle sums: none (the strips are judged by a threshold angle, X3 by count).
4. release tap: E7 / E8 take the first frame of a 0.5 s no-hand stretch (`tap_after_rest`).
5. outcome gated on manner: the strips need any hand contact; the pinch is C1 only (`palm_pull` loses C1 only).
6. starts interpenetrate: every start checked for a >= 5 mm gap before acceptance (source/perturbation.yaml).
7. goal by an object nobody carries: E7 needs a hand on the flesh within 0.5 s and a <= 0.5 m/s landing (`tossed`).
8. free points: X4 gated on E5, X6 on E7, C2 / C5 on E6, C1 / C3 on E4 (`flesh_left_in_peel`, `two_strips`).
9. end state held: E7 / E8 need no hand for 0.5 s; X6 reads no hand at the last frame (`never_released`).
10. carrying as pushing: no "stays put" item.
Either hand (s.14.1): `left_hand_peels` (mirrored) keeps the chain.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| SPLIT_XP | 0.05 rad | chosen | past the law's 0.02 rad elastic travel to the onset |
| DOWN | 90 deg | chosen | a strip pulled off the flesh past square; hanging strips rest at 100-160 deg against the hand |
| CLOSED / HAND_FRAC | 25 deg (v3; was 10) / 50 % | chosen | the opening window and the hand's share of it |
| OUT_HOLD_S, REST_S | 0.2 / 0.5 s | chosen | |
| CARRY_S, LAND_V | 0.5 s, 0.5 m/s | chosen | set down, not tossed (a 15 cm drop lands at 1.7 m/s) |
| BESIDE_M | 12 cm | chosen | "beside" the plate; measured to the cup or the nearest resting point of the peel (CHOICE 1) |
| CRUSH_FULL / ZERO | 8 / 20 N | chosen | below the pulp puncture hardness 15-30 N (CIRAD protocol, Fruits, revues.cirad.fr 35991; a probe, U) and above holding the 118 g flesh, m g / mu = 2.9 N (derived, mu 0.4 estimate) |
| PEAK_HOLD_S | 50 ms | chosen | as earbuds / wallet |
| IN_HAND_FULL / ZERO | 80 / 40 % | chosen | |
| TIME_FULL / ZERO | 35 / 60 s | estimate / chosen | ~24 s by phases; no timed data |
| scene: flesh 118 g, peel 66 g | | derived | USDA FDC SR Legacy 09040 (U: not re-opened) |
| scene: snap 5 N, peel 25 N/m | | estimate | no published value (search in feasibility.md s.3) |

### Changes after review

CHOICE 1 (2026-11-15, rule (c)): 'the peel beside it' measured to the nearest resting point of the peel.
- Old rule: E8 needed the peel's cup frame within the plate radius + 12 cm of the plate centre.
- Evidence: the peel is the cup plus three ~16 cm strips (flesh length 0.160 m); set down with the strips toward the
  plate it has its cup ~0.17 m outside the rim and its strip ends at the rim, beside the plate by any reading, yet E8
  failed (X5 6, and E9 with M3 4 and part of M1). Fake `strips_toward_plate` (cup at r + 0.17 m, a strip resting 0.15 m
  toward the plate): before, by construction, cup 0.05 m beyond the limit -> E8 not fired; now E8 / E9 fire, nothing
  lost (98.8).
- New rule: the cup OR any peel-table / peel-plate contact point (> 0.01 N) within r + 12 cm of the plate centre.
  `peel_far` (40 cm) still fails (X5 0, 84.8).

CHOICE 2 (2026-11-15, rules (b) / (c)): C4 allows any body link on the peel.
- Old rule: only the hands might touch the peel; the seated defaults otherwise.
- Evidence: the strips pulled down "rest at 100-160 deg against the hand" (the DOWN basis above) and are ~16 cm long,
  so they hang over the holding hand onto its wrist / forearm from the first strip down until the flesh is lifted out.
  Probe: strip-forearm contacts over [E4, E6] (4.5 s): C4 0 / 5, 98.8 -> 93.8
  under the old rule; 98.8 now (fake `strips_on_forearm`).
- New rule: every body link may touch the peel entities; the flesh, plate and furniture rules are unchanged.
- No stored real runs (no policy has run the task): nothing to re-score.

## 6. Assumptions from ambiguous text

The same nine readings as text.md "Ambiguities and readings".

## 7. Lessons applied, and the fakes

- Holes 1-10 above; either-hand chain (s.14.1); events re-checked from contacts, never the law's flags alone.
- Fake scores: success 98.8 (M5 smoothness of the synthetic track), do-nothing 0; EXPLOITS 17 (see fakes.py).

## 8. Feasibility status

Reach and rigs: source/feasibility.md. No policy has peeled the banana yet; C1 (a pinch on a 3 mm strip end) and the
upright hold with the other hand are the hardest contacts for the current grasp library.
