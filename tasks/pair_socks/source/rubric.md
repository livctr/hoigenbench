# pair_socks (ADL-068 "Pair and fold socks"): rubric specification

2026-11-15. STATUS **pending_physics** (stretchable knit tubes). Implementation:
tasks/pair_socks/rubric.py; fakes: tasks/pair_socks/fakes.py; tests: tests/test_rubric_pair_socks.py.
100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

- **Logged today:** the table (`table`), the chair, the basket (`basket`), contacts, the seated body.
- **Planned:** `extra/<sock>_verts` for sock_a1, sock_a2 (pair a, white), sock_b1, sock_b2 (pair b, grey), entities of
  the same names; constants per sock: pair, u (across), v (from the toe), layer (+1 / -1), index lists `toe` (v <= 4
  cm), `band` (the cuff band, v >= 34 cm of 40), `fold_row` (v = 32 cm). Fakes graft 4 x 11 x 2 grids.
- **Derived.** axis = toe centroid -> fold-row centroid. everted(A) = A's band centroid >= 1.5 cm on the toe side of
  its fold row along the axis. encloses(A, B) = everted(A) and, in the band's frame (axis, across = the fold row's
  u-max minus u-min vertex, normal), >= 4 of B's vertices within the band's axial range +- 1 cm, >= 70 % of those
  within the band's |across| and |normal| extents + 2 mm (B between the band's two layers). matched(p) = centroids <=
  5 cm, axes <= 30 deg, no cross-pair enclosure anywhere. bundled(p) = matched and (encloses(A, B) or encloses(B, A)).

| ID | event | definition |
|---|---|---|
| E1 | A sock moved | a sock's centroid > 3 cm from its start, a hand on it within 0.5 s |
| E2 | First pair matched | after E1: a pair matched 0.5 s, a hand on it within 2 s before the run started |
| E3 | First pair bundled | after E2: a pair bundled 0.5 s (same hand rule) |
| E4 | Both pairs matched | after E2: both pairs matched (as E2); the later frame |
| E5 | Both pairs bundled | after E3: both bundled (as E3) |
| E6 | Bundles left | after E5: both bundled, no hand on any sock 0.5 s, every vertex settled (< 5 cm/s) and over the table top |
| E7 | Hands home | after E6: both wrists home 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<=E3, E2<=E4, E3<=E5, E4<=E5, E5<E6<E7 |
| M2 | 2 | stays seated | K.check_seated, x progress |
| M3 | 4 | person-like time | onset -> E7: full <= 40 s, 0 at 60 s |
| M4 | 6 | plausible motion | x progress |
| M5 | 3 | smooth first reach | LDLJ onset -> the first hand-sock contact |
| M6 / M7 | 3 + 3 | hands return | gate E6 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 7 | one hand holds while the other turns the cuff | share of bundles with both hands on the pair in the 2 s before; gate E3 |
| C2 | 7 | socks handled with the fingers | share of socks touched by a finger link; gate E2 |
| C3 | 5 | no sock falls off the table | no vertex 15 cm below the table top on a frame with no hand on that sock or its mate (CHOICE PS-1); gate E2 |
| C4 | 6 | nothing else touched | hands on socks, table top, basket; the socks on any link (hole 11); x progress |
| C5 | 5 | not flung about | peak per-frame median vertex speed of any sock: full <= 2 m/s, 0 at 4 m/s; gate E2 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 8 | a pair matched | E2 |
| X2 | 10 | that pair bundled | E3 |
| X3 | 8 | the second pair matched | E4 |
| X4 | 10 | the second pair bundled | E5 |
| X5 | 9 | **both bundles rest on the table** (the success criterion) | E6; 1 if both still bundled at the end, else 0.5; gate E6 |

## 4. Gating and anti-exploit

- Doing nothing: 0. Socks moving with no hand on them: E1 needs a hand, E2-E5 a hand within 2 s (`teleported` 0).
- Wrong pairs: a cross-pair enclosure voids matched for both pairs (`mismatched` 5.0, no E2).
- The fold must turn the cuff around the mate: `cuff_laid_over` (band flat on top, not everted) and `cuff_on_itself`
  (everted around its own sock, the mate above it) fire no E3.
- Hole 1: X1-X4 are events of the socks' state; C1 / C2 / C3 / C5 are gated on the events that move socks.
- Hole 7: a hand within 2 s before each pair state begins. Hole 8: nothing pays before a sock is moved.
- Hole 9: E6 needs no hand on any sock for 0.5 s (`never_let_go` no E6).
- Hole 11: the socks may touch any link. Hole 13 / s.14.1: no role pinned to a hand (`mirrored` 100).
- A cliff: X3 / X4 do not wait on X2's pair; each pair's events are separate (`one_pair` 48.6).
- Not applicable: holes 2 (no force item), 3, 4, 5 (no mechanism), 10, 12, 14, 15, 16.

## 5. Thresholds

| name | value | label | basis |
|---|---|---|---|
| MATCH_D / MATCH_ANG | 5 cm / 30 deg | chosen | design: two socks lying together |
| EVERT_M | 1.5 cm | chosen | a turned-back band lies on the toe side of its fold (a 6 cm band turned fully: ~3-4 cm) |
| AX_MARGIN / XS_MARGIN | 1 cm / 2 mm | chosen | the planned 1-2 cm mesh; flex radius ~1 mm (estimate) |
| MIN_AX / IN_FRAC | 4 / 70 % | chosen | the mate passes through the band (one 4-vertex row at least) and mostly inside it |
| MOVED_M | 3 cm | chosen | a deliberate move |
| TOUCH_S | 2 s | chosen | the hand that made the state, shortly before |
| V_SETTLED | 5 cm/s | chosen | resting cloth |
| FLOOR_DZ | 15 cm | chosen | off the table |
| SPEED_FULL / ZERO | 2 / 4 m/s | chosen | a brisk hand ~1-1.5 m/s (estimate) |
| BOTH_FULL | 100 % | chosen | every bundle with both hands |
| TIME_FULL / ZERO | 40 / 60 s | estimate / chosen | a person ~20-30 s for two pairs (no timed data) |
| HOLD_S / REST_S | 0.2 / 0.5 s | chosen | as drink_water / tv_remote |

## 6. Ambiguities (as text.md)

1. Either hand. 2. Matched = 5 cm / 30 deg. 3. Bundled = one cuff turned back around the mate. 4. Cross-pair bundles
spoil both pairs. 5. Left on the table on their own. 6. Wrists home.

## 7b. Changes after review

- **CHOICE PS-1 (rule (b), C3):** old: any sock vertex 15 cm below the table top on any frame = fallen, so a pair
  bundled in the air with the 40 cm socks hanging toward the lap (a common manner) lost C3 (probe 100 -> 95.0).
  New: only frames with no hand on that sock or its mate count. Fake `bundled_in_air` >= 95; `dropped_sock` still 0.

## 7. Feasibility status

pending_physics: no item can be scored on the built scene. Reach: source/reach.yaml (the cuffs and the middles of
the base socks).
