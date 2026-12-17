# dust_bookshelf (ADL-066): feasibility (2026-11-15) - PENDING_PHYSICS (L0): corridor reach not shown (s.7)

## 1. Reach (source/reach.yaml)

Short hand duster (catalog.d/A11 hand_duster_short), grip 9 cm from the handle end, the duster tipped 30 deg
down, head centres at the shelves' front-left / front-right (y 0.25) and back-middle (y 0.33):

| duster direction | pick | low FL | low FR | low BM | mid FL | mid FR | mid BM |
|---|---|---|---|---|---|---|---|
| straight away (+y) | B | B | C* | C* | B | C | C* |
| 45 deg left of +y (across the fist) | B | B | D | C* | A | D | B |

So the left half and the upper back work with a left-yawed duster, the right half needs it pointing straight or right
(a position-dependent yaw: straight-ahead right contacts were C* / C, the 45-deg-left ones D). reach.yaml holds the
45-deg set today (taskcheck would fail reach until the set is redone).

(0.57 m feather duster, first check: B / C* / D.) The failing joint is always the right wrist's deviation at its 5 deg margin.

## 2. Brushing rig

Validation only: a compliant drive (300 N/m capped at 4 N + weight; attitude I wn^2, wn 30 rad/s) pulls the duster,
yawed 45 deg left and tipped 30 deg, along the success fake's lower-shelf raster. Result (head 1 mm over / 2 mm into the
shelf): the drive lags 47-50 mm (median) because the rigid head at object friction 1.0 drags; only 25-27 % of the duster's
contacts with the bookcase are on the shelf (the handle end meets the RIGHT SIDE PANEL when the head is at the shelf's
right end: with a 45 deg yaw the handle end sits 0.16 m right of the head); coverage 3-20 %; the back passes knock the mug
(24-27 mm) and the can (43-44 mm). So the success fake's path is NOT physically executable as scripted.

## 3. Next steps

1. Make the duster's yaw follow the position (pointing forward-left on the left half, forward / forward-right near the
   right panel), re-run reach for that set; or move the bookcase left (x -0.10) / narrow it (0.40 m) so the right hand
   covers the width with a left-yawed duster; or let the LEFT hand dust the left half (either hand is allowed).
2. Re-run the brushing rig with that path (narrower back passes, e.g. x -0.04..0.06, head at the surface); require >= 70 %
   coverage, items < 5 mm, contact p95 <= 5 N before review.
3. The rigid head at friction 1.0 is a material stand-in (fibres glide); if a real friction option lands, use it.
4. Then taskcheck --starts (the perturbation file is written: holder + duster together +-3/2 cm, items +-1 cm).

## 4. Yaw-schedule rig runs (2026-11-15)

Changes: fakes.yaw_at(x) (45 deg left at x <= -0.19 -> straight ahead at x >= +0.19; pose_for_head follows it); raster
front passes y 0.20 / 0.235 / 0.27, back passes x -0.03..0.05; the rig's attitude target follows the yaw; optional
sweep drive (planar spring 300 N/m capped at 10 N, constant PRESS down, weight compensated). Lower shelf, head at the
board (depth 0):

| drive | s / segment | contact share | on board | coverage | p95 N | items moved (mm) |
|---|---|---|---|---|---|---|
| s.2's (3-D spring, 4 N cap), old raster | 0.55 | 17 % | 40 % | 25 % | 2.6 | mug 19, can 57 |
| press 1.0 N, old raster | 0.55 | 63 % | 67 % | 48 % | 4.6 | mug 11 |
| press 1.5 N, new raster | 0.55 | 67 % | 78 % | 44 % | 9.6 | mug 0.9 |
| press 1.0 N, new raster | 1.0 | 70 % | 70 % | 52 % | 3.4 | mug 1.8 |
| press 1.0 N, new raster | 1.5 | 75 % | 71 % | 50 % | 2.7 | mug 1.1 |

So the position-dependent yaw plus the press drive keeps the items still (< 2 mm) and the force in band (p95 <= 5 N at
1.0 N press), but coverage stays ~50 % of the rig's 207 cells (target 70 %). The rig's cells span the whole free board
(all but r + 3 cm around the low items), and the raster does not visit the side strips behind the front passes
(x beyond the items, y > 0.29); the tracking lag (median 18 mm) is a smaller cause. Next: compare these cells with the
rubric's coverage cells, add passes there (or a dwell at the ends), re-run; then the reach of the recomputed grips in
reach.yaml (not run yet) and taskcheck --write-rest --starts. Status: still NOT ready.

## 5. Side-strip rig (2026-11-15; NOT ready)

A copy of the s.4 rig with the raster extended over the side strips (x +-0.205, y 0.29-0.40) and the strip behind the
items (y 0.40), ordered so the path never crosses an item
(`raster_sides`; the task's fakes are unchanged). Press 1.0 N, depth 0, 1.0 s per segment:
contact share 80 %, on the board 43 %, coverage 56 % (s.4's best 52 %), p95 10.6 N (s.4 3.4), tracking error median
57 mm (s.4 18-25), mug moved 35 mm, can 26 mm (s.4 < 2). The head pressed on the side panels / back wall and knocked
the items: straight strips next to the walls do not work with this drive. Next steps: measure the cells a head of this size can reach at all; then a turned head at a lower press, or
the left hand on the left half.

## 6. Reachable cells, rig v3, reach of the path's grips (2026-11-15)

**6.1 Which cells can a head this size brush at all** (geometry only). The head is
the catalog's 70 x 150 mm ellipsoid. A pose = the head's true lowest point on the board (the point the rubric reads) +
its yaw + tilt 15-50 deg; it is feasible when the head, the handle and a fist (sphere r 3-5 cm on the handle) clear the
side and back panels, the upper board and the items (mug body r 40.2 mm plus its handle, which points at the left panel
and leaves 18 mm; can r 33 mm), with 2 mm clearance. A free cell (rubric.py free_cells) counts as brushable when a
feasible contact point lies within 3 cm. Lower shelf, 207 free cells:

| yaw allowed | brushable cells | share |
|---|---|---|
| any (-90..90 deg) | 185 | 89.4 % |
| -45..45 | 183 | 88.4 % |
| s.4's yaw_at (45 -> 0 deg by x), tilt 30 | 177 | 85.5 % |
| 45 -> 20 deg by x, tilt 30 | 169 | 81.6 % |

The fist radius (3, 4 or 5 cm) changes nothing. The 22-38 cells nobody can brush lie in the gaps between an item and a
panel: mug-left panel 52 mm (18 mm at its handle), can-right panel 49 mm, behind them 50 / 57 mm, all narrower than the
70 mm head. So the 70 % target (145 cells) is 78-86 % of what a head this size can reach. It does not exclude normal
dusting, and it was NOT changed (no rule-(a) change).

**6.2 Why the s.4 and s.5 rigs stalled at ~50 %.** Three causes, all in the rigs, none in the task:
1. fakes.pose_for_head puts the head centre straight above the target point, but the tipped ellipsoid's lowest point is
   39.5 mm AHEAD of its centre along the heading (48.2 mm below it: HEAD_LOW). Every rig waypoint landed 39.5 mm further
   along the heading. The s.5 strip at y 0.40 pressed the head into the back panel (y 0.42). Its x 0.205 strip ran in the
   48 mm gap beside the can. The fakes themselves are self-consistent (their contacts are scripted at the point).
2. The attitude spring (wn 30 rad/s on the 60 g duster = 0.25 N m/rad; I = 2.75e-4 kg m2) let the friction at the tip
   (mu 1.0, ~1.6 N about 0.1 m from the grip) twist the duster by 31 deg median (p95 52 deg), lifting the head. At wn 60
   (0.99 N m/rad) the error is 10 deg, at wn 90 (2.2 N m/rad) 4.5 deg. A hand holding a tool is at least this stiff
   (human wrist stiffness is of order 1-10 N m/rad: estimate, no source checked).
3. The planar drive damped the absolute velocity (lag ~ c v / K = 18-25 mm). Damping the velocity error gives 2-3 mm.
The rigs also sampled contacts instantaneously every 8th step. The task's log sums contacts over each 60 Hz tick
(hoigenbench/sim/contacts.py), and the rubric reads that log, so rig v3 does the same.

**6.3 Rig v3** (validation only: a compliant drive on the duster stands in for the hand, never part of
the task). Planar spring 300 N/m on the duster origin with velocity-error damping, capped at 10 N; constant press down
with the weight compensated; attitude spring wn 60. Paths are lists of head-contact waypoints,
every dense sample inside the feasible set of 6.1 for its yaw:
- PATH_LOW: s.4's yaw_at; 174 cells planned.
- PATH_LOW2: yaw 45 -> 20 by x; 164 planned.
- PATH_LOW3 / 3B: a yaw per waypoint (front band 45 -> 20, corridor 40); 163 / 164 planned, 1.53 m (~6 s at 0.25 m/s).

Each path runs vertical strokes along the left panel and at the right end, two front passes, and three passes up the
corridor between the items. Coverage is counted as rubric.py counts it.

| path | press N | wn | coverage (of 207) | contact p95 N | items moved | run tag |
|---|---|---|---|---|---|---|
| s.4 raster, s.4 drive | 1.0 | 30 | 52 % | 3.4 | mug 1.8 mm | s.4 |
| PATH_LOW, instantaneous sampling | 1.0 | 30 / 60 / 90 | 45 / 74 / 74 % | 3.6-4.3 | < 1 mm | 0_p1.0_v0.25_k300_wn* |
| PATH_LOW | 1.0 | 60 / 90 | 78 / 82 % | 1.3 | 0 | 0_agg_wn60 / 0_agg_wn90 |
| PATH_LOW | 0.5 | 60 | 82 % | 0.7 | 0 | 0_agg_p05_wn60 |
| PATH_LOW, upper shelf | 1.0 | 60 | 78 % | 1.3 | 0 | 1_agg_wn60 |
| PATH_LOW2 lower / upper | 1.0 | 60 | 74 / 74 % | 1.3 | 0 | 0_low2_low2 / 1_low2_low2 |
| PATH_LOW3 lower / upper | 1.0 | 60 | 72.5 / 72.5 % | 1.3 | 0 | 0_low3_low3 / 1_low3_low3 |
| PATH_LOW3 lower | 0.5 / 1.0 | 60 / 90 | 75.4 / 75.4 % | 0.8 / 1.3 | 0 | 0_low3p05_low3 / 0_low3wn90_low3 |
| PATH_LOW3B lower / upper, official start | 1.0 | 60 | 72.9 / 72.9 % | 1.3 | 0 | 0_low3b_low3b / 1_low3b_low3b |
| PATH_LOW3B lower, scoring starts s1-s8 | 1.0 | 60 | 74.3, 69.1, 74.5, 67.1, 69.2, 74.9, 65.7, 72.1 % (mean 70.9, 4 of 8 >= 70) | 1.29-1.37 | all < 0.05 mm | 0_low3b_low3b_s* |

On the scoring starts the path's waypoints within 11 cm of an item move with that item (a planner that sees the items),
clipped to the feasible band by the panels. X2 / X3 are ramps (0 at 30 %, full at 70 %), so 66 % still earns 0.9 of the
item; E4 / E5 feed only the order item M1.

Lessons for whoever drives the duster (a policy or a rig):
- Aim the head's TRUE lowest point. It is 39.5 mm ahead of the head centre along the heading.
- Hold the attitude stiffly (>= ~1 N m/rad).
- Keep the press light (0.5-1 N).
- Keep every waypoint inside the feasible band of 6.1.

**6.4 Seated reach of the path's grips** (right hand, power grip 9 cm from the handle end, tilt 30 deg, the grip computed
from the head's true lowest point). The roll is sampled every 22.5 deg unless noted.

| head contact (x, y) | yaw (deg left) | lower shelf | upper shelf |
|---|---|---|---|
| left end (-0.20, 0.19) / (-0.20, 0.275) | 45 (5 rolls) | B / B | A / A |
| right end (0.19, 0.19) / (0.19, 0.275) | 0 (5 rolls) | C / D | C / C |
| right end (0.19, 0.19) / (0.19, 0.275) | -20 / 20 | C, C / A, A | - / A, A (at x 0.17) |
| corridor (0.01, 0.33) | 0 / 20 / 40 / 60 | C* / C* / A / B | - |
| corridor (0.01, 0.385) | 0 / 20 / 40 / 60 | C* / D / D / B (60 deg is geometrically blocked there) | - |
| corridor (-0.06, 0.385) / (0.08, 0.385) | yaw_at 30 / 13 (5 rolls) | D / D | C / C |
| corridor (-0.08, 0.385) / (0.035, 0.385) / (0.075, 0.30) | 40 | D / - / D | B / D / D |
| the same 4 lower + 2 upper corridor points, grip 5 cm from the end | 40 | all D | all D |
| bookcase 8 cm nearer: corridor (0.01, 0.305) / (-0.06, 0.305) | 20 / 30 | D / D | - |
| left hand (mirror), right end (0.19, 0.19) / (0.19, 0.275) | -45 / -20 | B, B / D | - |

So the front band and both ends are A / B for the right hand. At the right end that needs the duster yawed 20 deg left,
with the head at x <= 0.173: at x 0.19 a 20 deg yaw puts the head in the side panel. The corridor between the items,
which a >= 70 % coverage needs (without it the most is ~64 %), is NOT settled. Its classes jump between A and D for
points 2-7 cm apart. The D cases place the fist between the can's keep-out box and the right side panel (grip x
0.13-0.22, y 0.13-0.25). A true kinematic limit was not separated from a keep-out conflict of the checker's hand
model. Status: the reach of the corridor grips needs a decision (s.7), so the task is NOT
claimed ready on reach.

taskcheck --write-rest --starts: 17/18 pass; reach FAILS on dust_low_corridor_front_right / _back_left /
_back_right and dust_mid_corridor_front_right (D, no decision); the 11 other grips A / B (the upper corridor's back two
B). Status: draft, NOT ready on reach until the corridor reach is decided (s.7).

## 7. The seated planner on the corridor grips; gap "corridor reach not shown" (2026-11-16)

The test: run the whole-body planner on the 4 corridor grips that read class D; trunk lean
allowed; seated, so the seated planner with trunk lean (kin.solve trunk=True) with seated_reach.py as the checker.
Every grip with an exact posture (hand error ~1 mm or less, a valid posture) -> `decided: planned posture`, draft L1;
any grip without one -> pending_physics, L0, gap "corridor reach not shown".

The same body, scene, keep-outs (the checker's,
unchanged), hand point and 81 candidate hand orientations as taskcheck's reach, but every candidate is solved from every
start: seated_reach's 12 arm starts (kin.SEEDS + 8 Latin-hypercube points), each from the upright trunk and from a
trunk pre-leaned 20 / 40 deg forward (36 starts); trunk free over its full range. 2916 solves per grip at the library's
joint margin (6 deg), then the 12 best candidates again at 1 deg (432 solves). ok = position <= 5 mm, orientation <= 5 deg,
no keep-out penetration (kin.solve's tolerances).

| grip (head contact; yaw 40 left, tilt 30) | margin 6 deg: ok / best | margin 1 deg: ok / best ok | position only (diagnostic) |
|---|---|---|---|
| low corridor_front_right (+0.077, 0.300) | 0 / 2916; best 3.5 mm, 2.0 deg but the fingers 17 mm inside side_right | 0 / 432 (fingers 16 mm inside side_right) | 0.1 mm, lean 2 deg |
| low corridor_back_left (-0.083, 0.388) | 0 / 2916; best 3.9 mm, 5.0 deg, 13 mm penetration | 7 / 432; best 3.05 mm, 0.35 deg, lean flex 62 / rot 40 deg, joints at 1 deg | 0.2 mm, lean 24 deg |
| low corridor_back_right (+0.025, 0.388) | 0 / 2916; best 1.8 mm, 4.9 deg, 5.6 mm penetration | 4 / 432; best 4.17 mm, 1.0 deg, lean flex 66 / side bend 22 deg, joints at 1 deg | 0.4 mm, lean 12 deg |
| mid corridor_front_right (+0.077, 0.300) | 0 / 2916; best 1.1 mm, 0.7 deg but the fingers 16 mm inside side_right | 0 / 432 (fingers 16-17 mm inside side_right) | 0.5 mm, lean 6 deg |

Reading:
- The two front_right grips have NO valid posture: every near-exact solution puts the fingers 16-17 mm into the right side
  panel (the grip is at x 0.194, the panel's inner face at x 0.232). So they fail the test outright.
- The two lower back grips have postures only with the joints within 1 deg of their limits, 62-66 deg of trunk flexion
  plus 40 deg rotation or 22 deg side bend, and a hand error of 3-4 mm. That is neither exact nor a posture a person
  would use for light dusting.
- The hand POSITION alone is easy at all four (0.1-0.5 mm with 2-24 deg of lean). The binding constraint is the duster's
  attitude (yaw 40 deg left, tilt 30 deg) at those points, together with the panels and boards.
- Not checked (out of the test's scope): other duster yaws / tilts or grip points per corridor waypoint (s.6.4
  sampled a few: mixed A-D), the checker's keep-out shapes, the left hand on the corridor.
- COM: not computed; no valid posture exists for two grips, so it would not change the result.

**Decision (the test applied):** the corridor reach is not shown, so the task is pending_physics, L0, with the gap
"corridor reach not shown" (task.yaml status, text.md adaptation 2). Without the corridor the most any path covers is
~64 % (s.6), below the 70 % target, which stays (s.6.1: the geometry does not justify lowering it). reach.yaml is
unchanged apart from a comment: the 4 corridor grips carry no `decided:` line, so taskcheck's reach check keeps failing on
them, which is the stated gap. What would close it: a corridor path whose waypoints all have planned postures (e.g. a yaw
per waypoint chosen by this planner, then the coverage re-measured with rig v3), or execution evidence.

## 8. v4 reach + layout search (2026-11-21; NOT ready for L1)

Scripts: a v4 reach check (taskcheck's classify on reach.yaml) and a layout search (the same
seated_reach solve for duster grips generated from a head contact (x, y), yaw, tilt, with the bookcase keep-outs of a
candidate layout: items at y ITEMS_Y, depth DEPTH, $DY nearer, $DZ plinth; the grip formula reproduces reach.yaml's
grips exactly at tilt 30). Contacts below = head contact (x, y), yaw deg left, tilt 30 unless
noted; R hand, power grip 9 cm from the handle end.

**8.1 reach.yaml on v4 (current body):** pick A; low: left_corner B, front_left **C*** (was B on v3), front_right B,
right_end A, corridor_front_right / back_left / back_right **D**; mid: left_corner B, front_left B, front_right A,
right_end A, corridor_front_right **D**, corridor_back_left B, corridor_back_right **C** (was B). v4 does not close
the s.7 gap.

**8.2 Layout search, LOWER shelf (the binding one; the upper shelf's deep corridor is B at y 0.355-0.37):**

| layout | corridor y 0.335 | corridor y 0.355-0.37 | ends / front |
|---|---|---|---|
| items moved back to y 0.37 (depth 0.24) | (-0.05) yaw 40 B, (0.01) 30 / 40 B, (0.06) 30 B; 20 C-C* | all C / D (yaw 30 / 40) | (-0.185, 0.205) yaw 55 **A**; (-0.199, 0.29) 45 B; (0.173, 0.27) 20 B; (0.173, 0.29) 20 D; (0.10 / 0.13, 0.29) D |
| + bookcase 4 cm nearer (DY 0.04) | - | C / D | (0.173, 0.29) C*, (-0.199, 0.30) C* |
| + 6 cm plinth (DZ 0.06) | - | C (was D) | (-0.199, 0.30) B; (0.173, 0.29) D |
| tilt 40 / 45 instead of 30 | - | C* / D | all worse; and at tilt >= 40 the handle end meets the upper board (handle end z >= 0.977 vs board 0.978) |
| **depth 0.20, items at y 0.33 (unchanged in the world)** | (-0.05) 40 **B**, (0.06) 30 **B**, (0.01) 40 C | n/a (back panel 0.38) | corridor y 0.29: (-0.05) 40 **A**, (0.06) 30 **A**; (0.10, 0.25) 25 B; (0.173, 0.25) 20 A; (-0.199, 0.25) 45 C* (use yaw 55: (-0.185, 0.205) A) |

The D cases fail with the elbow at full extension and the shoulder rotation at its limit, 7-10 mm short, while the
lean cannot help because the arm threads under the upper board; the C cases need 60 deg trunk flexion + 35 deg rotation.

**8.3 Coverage capacity of the A / B contact sets** (rubric free cells, head brushes within 3 cm of
a path made of segments between A / B contacts, the head kept r + 3.5 cm off each item):
- items at y 0.37, depth 0.24 (front band, both ends, y 0.25 / 0.29 passes, corridor at y 0.335): **74.5 %** of 212
  cells -> ~68 % after the rig's ~92 % efficiency (s.6 PATH_LOW3B: 72.9 % of a planned 79 %): too thin for the 70 %
  target.
- **depth 0.20, items at y 0.33**: front band, ends, corridor passes at y 0.29 and 0.335: **80.7 %** of 166 cells
  (-> ~74 % expected). The upper shelf is easier (its corridor is B / A).

**8.4 Recommendation (next step, a scene change by s.3, no rubric change):** a 20 cm deep bookcase (book_hutch depth
0.20; the items keep their world positions, 5 cm from the back panel; small desktop / tabletop bookshelves are 15-20 cm
deep: estimate, cite one product range). Keeps the functional goal and the motor demand (tool brushing around and
between items on two shelves). Then: reach.yaml regenerated from the new path's extreme grips (the layout search gives
them), fakes path / success log checked against the new cells, `hgb taskcheck dust_bookshelf --write-rest --starts`,
rig v3 (s.6.3, with a new path: front band yaw 55 -> 20,
corridor passes at y 0.29 and 0.335 with yaw 40 (left) / 30 (right)) on both shelves and the 8 scoring starts, target
>= 70 % with items < 5 mm and contact p95 <= 5 N, then "ready for L1". The reach classes flip between points 2-4 cm
apart (e.g. (-0.199, 0.25) yaw 45 C* while (-0.199, 0.279) B and (-0.185, 0.205) yaw 55 A), so check every extreme grip.

## 9. Scene change + rig (2026-11-22): 20 cm bookcase; NOT ready for L1 (the between-items band pending; see s.10)
**Scene change (s.8.4; AUTHORING s.3, class layout):** task v2: book_hutch depth 0.24 -> 0.20 (back panel at y 0.38;
items, holder, duster unchanged in the world); text.md Scene "20 cm deep" + adaptation 5 (+ adaptation 2 reworded);
fakes.py back passes 0.325 / 0.37 -> 0.29 / 0.345 (the head stays inside the new back panel); reach.yaml boxes to the
new depth and its dusting contacts replaced by the s.8.4 path's extreme grips (the s.8
grip formula).
**taskcheck --write-rest --starts**: scene builds, audit OK, objects
rest, 16/16 starts rest, success 100; **reach all A / B**: low left_corner B, front_left A, front_right B, right_end A,
pass_right B, corridor_front_left A, corridor_front_right A, corridor_back_left B, corridor_back_right B; mid B A A A A A
A B A. **FAIL: exploit front_only** (never between the items) now brushes 74 % (was 63 %) and fires E4 / E5 (expected
not): the smaller free area (212 -> 166 cells) makes the front strip >= 70 %. Rubric hole -> a between-items band check
proposed (source/rubric.md section 9). Until then taskcheck is not READY.
**Coverage rig** (rig v3 of s.6.3 with paths v2 / v2c;
path v2 = front band (-0.185, 0.205) yaw 55 -> (0.173, 0.19) yaw 20, right end to y
0.25, pass (0.10, 0.25) -> (-0.10, 0.245), corridor passes y 0.29 and 0.335 between x -0.05 (yaw 40) and 0.06 (yaw 30),
left end (-0.185, 0.25) yaw 55): official start, shelf 1 (upper) v2 **74.7 %** of 166 cells, force p95 1.30 N (max
1.64), items moved <= 0.06 mm, track p95 4.6 mm; shelf 0 (lower) v2 **74.7 %**, p95 1.32 N, items <= 0.06 mm; shelf 0
v2c (back pass at y 0.345 instead of 0.335; that grip is not in reach.yaml) 75.3 %, p95 1.33 N. Between-items band
(world y >= 0.31, x between the items' discs): 24 / 32 cells (v2, both shelves), 25 / 32 (v2c).
Scoring starts, lower shelf, path v2 (the path follows moved items as
the s.6 rig): s1 77.4 % / s2 71.3 % / s3 71.8 % / **s4 69.8 %** (cells 162-170), p95 1.30-1.34 N, items unmoved (0.00 mm).
s5-s8 and the upper shelf's starts not run. s4 is 0.2 % short: try v2c (+0.6 % at the official start;
needs its y 0.345 grips added to reach.yaml) or a slower / denser corridor.

## 10. Rig (2026-11-22): under the between-items band (task v3), official + 8 scoring starts, both shelves; READY for L1
**Rig**: the s.9 rig (the s.6 compliant duster drive, 1 N press,
0.25 m/s) plus (a) the between-items band read as rubric.py band_cells (free cells with x between the shelf's two items'
discs, y >= items' centre line - 2 cm, from the start poses), (b) path **v2l** = path v2 started at reach.yaml's declared
`left_corner` contact (-0.199, 0.279, yaw 45; low B / mid B in the s.9 taskcheck), (c) planner mode **panel** (opt-in):
as the s.9 planner, a waypoint within 11 cm of an item moves with that item, except that the corridor passes
(nominal y >= 0.28) do not follow an item FORWARD and the end passes (|x| >= 0.17) do not follow an item AWAY from
their side panel (the back and side panels do not move; the passes clear the items laterally).

| start | lower cov / band | upper cov / band | | start | lower cov / band | upper cov / band |
|---|---|---|---|---|---|---|
| official | 76.5 % / 24/32 | 76.5 % / 24/32 | | s5 | 74.7 % / 22/32 | 77.2 % / 23/32 |
| s1 | 79.9 % / 28/32 | 75.6 % / 25/32 | | s6 | 77.8 % / 28/32 | 73.2 % / 21/32 |
| s2 | 75.6 % / 23/32 | 78.8 % / 27/32 | | s7 | 72.4 % / 19/28 | 77.8 % / 26/32 |
| s3 | 74.1 % / 19/24 | 75.8 % / 25/32 | | s8 | 74.1 % / 24/32 | 77.4 % / 25/32 |
| s4 | 74.1 % / 23/32 | 74.9 % / 20/24 | | | | |

All 18 runs: coverage >= 70 % (min 72.4 %) AND band >= 50 % (min 19/28 = 68 %) = E4 / E5 fire and X2 / X3 full;
duster-shelf force p95 1.27-1.35 N (max 2.23 N; C4 full <= 5 N); items moved <= 0.004 mm / 0.001 deg (X4); tracking
p95 4.6-5.4 mm; contact share >= 99.6 %. Earlier variants: path v2 with the s.9 planner fails the 70 % at
lower s4 / s5 / s7 (69.8 / 69.9 / 67.5 %: the corridor followed forward-moved items and lost the back row); ykeep /
yback / panel without the corner start fix s4 / s5 but leave lower s7 at 68.7-69.9 % (the mug moved +9 mm right).
Rubric / taskcheck unchanged by this rig (the between-items band's run: taskcheck --qa READY, 19/19 exploits). Reach: every v2l
waypoint is a reach.yaml contact or lies between two of them (s.9). Take / return: plain rigid power grasp of the
handle and a drop into the 8 cm holder tube (pick contact in reach.yaml, holder unchanged since v1); no rig was asked
for them by s.3 / s.6 / s.8 / s.9 (the coverage was the only open physics).
