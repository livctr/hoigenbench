# pillowcase (ADL-099 "Put a pillowcase on a pillow"): rubric specification

2026-11-15. STATUS **pending_physics** (cloth envelope + soft pillow). Implementation:
tasks/pillowcase/rubric.py; fakes: tasks/pillowcase/fakes.py; tests: tests/test_rubric_pillowcase.py.
100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

- **Logged today:** the table, the chair, contacts, the seated body.
- **Planned:** `extra/case_verts` (entity `case`; panels front / back; landmarks closed_corner_L / closed_corner_R,
  closed_end, open_hem_front / open_hem_back paired by u) and `extra/pillow_verts` (entity `pillow`; landmarks
  corner_edges = 4 [top, bottom] vertex pairs). Fakes graft two 7 x 9 panels and a 5 x 4 x 2 box grid.
- **Derived.** inside(p) = nearest front and back vertices within 15 cm, p between them (both dot products > 0), and
  its projection on the case axis (closed-end centroid -> hem centroid) in [-1 cm, the hem + 0.5 cm]. frac_in = share
  of pillow vertices inside. mouth = mean distance of paired front / back hem vertices. corners_ok = both closed corners
  within 3 cm of a pillow corner edge (point-segment distance). smooth = >= 90 % of the front-panel vertices over the
  pillow's top footprint within 2.5 cm of its top.

| ID | event | definition |
|---|---|---|
| E1 | Case opened | mouth >= 8 cm for 0.2 s; a hand on the case or pillow within 1 s before the run began |
| E2 | Pillow end in | after E1: frac_in >= 20 % for 0.2 s (same hand rule) |
| E3 | Pillow fully in | after E2: frac_in >= 95 % for 0.5 s (same hand rule) |
| E4 | Corners filled | after E2: fully in and corners_ok for 0.5 s (same hand rule) |
| E5 | Cased pillow left | after E4 and after the LAST hand contact with case or pillow: fully in, corners_ok, settled (< 5 cm/s), on the table, 0.5 s |
| E6 | Hands home | after E5: both wrists home 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<E3<=E4<E5<E6 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | the first hand's onset -> E6: full <= 40 s, 0 at 60 s |
| M4 | 6 | plausible motion | x progress |
| M5 | 3 | smooth first reach | LDLJ onset -> the first hand contact with case or pillow |
| M6 / M7 | 3 + 3 | hands return | gate E5 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 7 | both hands work it during the insertion | share of [E2 - 2 s, E3] with both hands on case / pillow; full >= 50 %; gate E3 |
| C2 | 6 | the case held by its open (or closed) end | share of hand-case contacts in [E1, E3] within 10 cm of the hem or of the closed end (CHOICE PC-1); full >= 60 %; gate E3 |
| C3 | 5 | nothing falls off the table | no vertex 15 cm below the top; gate E2 |
| C4 | 6 | nothing else touched | hands on case, pillow, table top; the case and pillow on any link (hole 11); x progress |
| C5 | 6 | the pillow not flung | peak pillow-centroid speed on frames with no hand on pillow or case for 0.1 s (CHOICE PC-2): full <= 1.5 m/s, 0 at 3 m/s; gate E2 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 6 | case opened | E1 |
| X2 | 8 | one end in | E2 |
| X3 | 12 | **covers the whole pillow** | E3 |
| X4 | 10 | **corners filled** (the success criterion) | E4 |
| X5 | 9 | smoothed and left | E5; 0.5 + 0.25 smooth (any frame from E5) + 0.25 still fully cased with corners filled on the table at the end; gate E5 |

## 4. Gating and anti-exploit

- Doing nothing: 0. Moving with no hand: every event needs a hand within 1 s before its state began (`teleported` 0).
- The pillow must go between the panels: `pillow_on_top` (slid over the flattened case) fires no E2 (11.1).
- Partial: `end_in_only` E2 only (33.5); `corners_empty` (fully in, not worked to the end) E3 only (61.6).
- Hole 9: E5 is after the last hand contact (`never_let_go` no E5); hands lifted for a moment do not count as left.
- Hole 11: the case and pillow may touch any link. Hole 13 / s.14.1: no role pinned (`mirrored` 100).
- Hole 1 / 8: C1 / C2 gated on E3, C3 / C5 on E2, X5 on E5.
- `pushed_off_table` after it was left: C3 0 and X5's end quarter lost (on the table at the end).
- Not applicable: holes 2 (no force item), 3, 4, 5 (no mechanism), 10, 12, 14, 15, 16.

## 5. Thresholds

| name | value | label | basis |
|---|---|---|---|
| MOUTH_M | 8 cm | chosen | the pillow's 10 cm end squashes into an 8 cm opening |
| PANEL_M | 15 cm | chosen | the pillow is 10 cm thick (its bottom vertices are 10 cm from the top panel) + 5 cm |
| END_FRAC / IN_FRAC | 20 % / 95 % | chosen | planned design (95 %); one end ~ a fifth |
| CORNER_M | 3 cm | chosen | planned design |
| SMOOTH_M / SMOOTH_FRAC | 2.5 cm / 90 % | chosen | no loose bunch on top |
| HEM_M / HEM_FULL | 10 cm / 60 % | chosen | held at the open end |
| BOTH_FULL | 50 % | chosen | one hand holds, the other feeds |
| SPEED_FULL / ZERO | 1.5 / 3 m/s | chosen | a brisk hand ~1-1.5 m/s (estimate) |
| V_SETTLED | 5 cm/s | chosen | resting |
| FLOOR_DZ | 15 cm | chosen | off the table |
| TOUCH_S | 1 s | chosen | the hand that made the state |
| TIME_FULL / ZERO | 40 / 60 s | estimate / chosen | a person ~15-25 s (no timed data) |
| HOLD_S / REST_S | 0.2 / 0.5 s | chosen | as drink_water / tv_remote |

## 6. Ambiguities (as text.md)

1. Either hand; push or pull. 2. Opened = 8 cm mouth. 3. Inside = between the panels, closed end to hem. 4. 95 % in;
corners within 3 cm. 5. Smooth = top layer within 2.5 cm; left after the last touch. 6. Wrists home.

## 7b. Changes (2026-11-15)

- **CHOICE PC-1 (rule (b), C2):** old: >= 60 % of the hand-case contacts in [E1, E3] within 10 cm of the open
  hem, so the reach-in / inside-out method (hands at the closed corners, pulling the case down over the pillow; reading
  1 allows it) lost C2 (probe 100 -> 94.0). New: within 10 cm of the hem OR of the closed end. Fake `reach_in`.
- **CHOICE PC-2 (rule (c), C5):** old: peak pillow speed on any frame, so a shimmy while held (~1.9 m/s; 'shimmy' is
  the ADL's skill) lost it. New: only frames with no hand on the pillow or case for 0.1 s (flung = airborne). Fake
  `shimmied`.

## 7. Feasibility status

pending_physics: nothing can be scored on the built scene. Reach: source/reach.yaml.
