# close_umbrella (ADL-088 "Close an umbrella and fasten its strap"): rubric specification

2026-11-15. STATUS **pending_physics** (the canopy and strap cloth, the snap; the rib linkage is
buildable but not built). Implementation: tasks/close_umbrella/rubric.py; fakes: tasks/close_umbrella/fakes.py; tests:
tests/test_rubric_close_umbrella.py. 100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

- **Logged today** (built scene): table, chair only.
- **Planned** (pending `umbrella`, builder a19_umbrella): object `umbrella` (shaft + handle; frame z = the shaft from
  the handle's foot) with parts `umbrella_runner`, `umbrella_canopy`, `umbrella_strap`; extras `umbrella_runner`
  (runner travel from the open stop, m), `umbrella_ribs` (8 rib angles from the shaft, rad), `canopy_verts` (V x 3),
  `strap_verts` (21 x 3: vertex 0 sewn to the hem at rib 0, vertex 4 the female snap, vertex 20 the male snap);
  constants `runner_travel` 0.25 m, `female_snap`, `male_snap`. Fakes graft them onto the real rest log.
- **Derived signals**: collapsed = runner >= 90 % of its travel and every rib <= 15 deg; canopy radius = 95th
  percentile of the canopy vertices' distances from the shaft axis; strap turns = |net angle| along the strap round the
  shaft axis / 2 pi (vertices 5-60 mm from the axis); snap distance = |V20 - V4| (running median over 0.25 s).

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | Umbrella in hand | a hand link touches the shaft / handle |
| E2 | Runner released | runner >= 2 cm off its top catch, a hand on the runner in the 0.5 s before |
| E3 | Collapsed | after E2: collapsed for 0.3 s, a hand on the runner |
| E4 | Canopy wrapped | after E3: collapsed and canopy radius <= 6 cm for 0.3 s, a hand on the canopy (section 9) |
| E5 | Strap wrapped | after E3: collapsed and strap >= 0.75 turn for 0.3 s, a hand on the strap |
| E6 | Snapped | after E5: the fastener ENGAGED (extra umbrella_snap == 1, v8) and its halves <= 4 mm (v8 hook-and-loop tab: within its 10 mm capture), strap >= 0.75 turn, no hand on the strap, for 0.5 s; a hand on the strap in the 1.5 s before |
| E7 | Set down closed | after E6: lying on the table (foot <= 5 cm above the top, shaft <= 20 deg from horizontal), collapsed, wrapped, snapped, no hand on it, for 0.5 s; a hand on it within 0.1 s of the touchdown |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E3, E2<E3, E3<E4<E5<E6<E7 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | E1 -> E6: full <= 25 s, 0 at 50 s |
| M4 | 6 | plausible motion | K.check_plausibility, x progress |
| M5 | 4 | smooth runner slide | LDLJ of the sliding wrist from its first touch of the runner to E3: full >= -6, 0 at -12; gate E3 |
| M6 | 5 | smooth reach | K.check_smoothness, onset -> E1 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 8 | the shaft held during the slide | the other hand on the shaft / handle on the slide's frames; full >= 80 %; gate E3 |
| C2 | 7 | the fastener pressed closed by a hand | v8 hook-and-loop tab: a hand (any digit / palm) on the strap on >= 50 % of the 1.5 s before the fastening (engaged flag's rise) = 1, else 0.3; default snap: thumb and a finger on the strap on >= 50 % of the hand-strap frames of the 1.5 s before E6 = 1, else 0.3; gate E6 |
| C3 | 6 | one hand holds, the other wraps | frames with one hand on the shaft and the other on the canopy, from the first canopy touch after E3 to E4; full >= 70 %; gate E4 |
| C4 | 9 | nothing else touched | hands on the umbrella's parts and the table top; any link on the canopy / strap (hole 11); the shaft / runner on the legs (section 9); x progress |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 6 | runner off its catch | E2 |
| X2 | 12 | collapsed by sliding the runner | E3 |
| X3 | 9 | canopy wrapped round the shaft | band(least canopy radius while collapsed after E4: full <= 3.5 cm, 0 at 6 cm); gate E4 (section 9) |
| X4 | 6 | strap wrapped round | E5 |
| X5 | 8 | **strap snapped closed** (the success criterion) | E6 |
| X6 | 4 | the closed umbrella set down | E7 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The handle touched and left (`touch_only`): 7.4.
- The mechanism events need a hand on the moving part (hole 5: any hand link); a runner that moves by itself scores
  nothing (`ghost_runner`, 7.4). Half a slide or one rib not folded is not collapsed (`half_slide`, `rib_stuck`,
  15.9).
- The canopy and the strap are judged from their geometry; a loose canopy loses only its own item and C3
  (`canopy_left_loose`, 74.1); the strap items do not wait for it (no cliff).
- The snap must hold with no hand on the strap (`hand_holds_snap`, 70.8: hole 9); a male snap 1.5 cm short is not
  snapped (`snap_not_closed`, 70.0).
- The set-down needs the umbrella to arrive in the hand (`dropped`, 92.9: hole 7) and to stay closed.
- Holes: 1 / 8 `touch_only`; 3 `noisy_vertices` (1.5 mm Gaussian noise on every canopy / strap vertex scores 100: a
  percentile, a net angle and a median-filtered distance); 5 / 14.1 `mirrored` (100); 7 `dropped`; 9
  `hand_holds_snap`; 11 in C4; 13: roles follow whichever hand slides (the runner hand) and holds. Holes 2, 4, 6, 10,
  12, 14-18 do not apply (no force item; no release-height item; one object; no displacement item; no peak speed; no
  tool stroke; no "fell off" item; no work opening).
- Manner fakes: `palm_snap` (C2), `slide_unheld` (C1), `wrap_unheld` (C3), `jerky_slide` (M5), `slow` (M3 only),
  `kept_in_hand` (X6).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, TOUCH_S, PRESS_S | 0.3 / 0.5 / 1.5 s | chosen | as drink_water / tv_remote; the press precedes the hold |
| REL_M | 2 cm | chosen | off the top catch |
| COLLAPSE_FRAC, RIB_FOLD | 90 %, 15 deg | chosen | ribs 70 deg open, ~3 deg closed |
| R_WRAP, R_WRAP_LOOSE, WRAP_PCT | 3.5 / 6 cm, 95th pct | chosen | closed compact umbrellas ~2-2.5 in across (retail, U); unwrapped panels bulge 6-10 cm (fake estimate) |
| STRAP_TURN, STRAP_RHO | 0.75 turn, 5-60 mm | chosen | a 20 cm strap round a 5 cm bundle makes ~1.1 turns |
| SNAP_D, MED_S, SNAP_HOLD_S | 4 mm, 0.25 s, 0.5 s | chosen | a ~10 mm snap fastener engaged (estimate) |
| FLAT, DOWN_DZ, LAND_S | 20 deg, 5 cm, 0.1 s | chosen | |
| STEADY_FULL, BIMAN_FULL | 80 %, 70 % | chosen | |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's check_smoothness defaults (as drink_water) |
| TIME_FULL / ZERO | 25 / 50 s | estimate / chosen | a person ~10-15 s; no timed data found |
| planned umbrella: shaft 0.58 m, ribs 0.50 m x 8, runner travel 0.25 m, 0.33 kg, top catch 8 N, snap 15 N, strap 20 x 2 cm | | estimate | retail compact umbrellas (37-40 in canopy, 0.25-0.45 kg), U |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-6.

## 7. Lessons applied

tie_shoelaces / floss_cut (planned parts grafted on the real rest log; outcomes re-derived from geometry, not flags);
AUTHORING 14 as in section 4; "a cliff after an event that waits for a later one" (the strap does not wait for the
canopy).

## 8. Feasibility status

No body has passed any item; only the furniture builds today (feasibility.md).

## 9. Changes after review

- **Canopy wrap threshold.** Old: E4 = 95th-percentile canopy radius <= 3.5 cm (binary; X3 = E4). The
  closed rib tips alone sit ~2.6 cm off the axis, leaving < 1 cm for the wound fabric. New: E4 at <= 6 cm (wound, still
  below the 6-10 cm bulge of an unwrapped canopy); X3 = a ramp on the least radius reached while collapsed (full <= 3.5
  cm, 0 at 6 cm); E7's closed state uses 6 cm. Evidence: fake `canopy_half_wound` (~4.7 cm) 95.3 (X3 partial),
  `canopy_left_loose` still 74.1. To re-derive from the builder's settled closed pose when it exists.
- **Shaft on the thigh allowed.** Old: C4 allowed only the canopy / strap on non-hand links. New: the shaft and
  runner may also touch the legs (a seated person rests the held umbrella against the thigh). Fake `shaft_on_thigh`
  (5 N, 2 s) 100.
- The snap detent (and the top catch, if it is a law) are new mechanism laws; to be documented with the law
  and the audit rule when the builder is written (feasibility.md s.3).


v8 (2026-12-14): E6 and E7 also require the fastener ENGAGED (extra/umbrella_snap == 1, the builder's contact-driven flag; strict, no default);
the halves' limit is 4 mm (snap) or the tab's 10 mm capture (hook-and-loop tab). Fakes seated_not_engaged, strap_laid_over_tab,
engaged_then_unseated, snap_engaged_hand_holds, hand_holds_it_shut, tab_engaged_unwrapped.
