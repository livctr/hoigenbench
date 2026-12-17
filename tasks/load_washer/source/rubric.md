# load_washer (ADL-018 "Load a front-loading washer"): rubric specification

2026-11-15. STATUS **pending_physics** (cloth items). Implementation: tasks/load_washer/rubric.py;
fakes: tasks/load_washer/fakes.py; tests: tests/test_rubric_load_washer.py. 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

- **Logged today:** the washer door's handle frame `laundry_washer_door` (fixture constants: joint axis / pivot,
  handle_pose0), entities `laundry_washer_door` (handle) and `laundry_washer_door_leaf` (door), `laundry` (cabinets),
  `hamper` (basket + stand), the drum box and porthole (constants `laundry.units.washer`: drum_world lo / hi,
  porthole_centre_world, porthole_size), the standing body (extra/stance_*).
- **Planned:** `extra/towel_verts`, `extra/shirt_verts` (cloth_graded items; entities `towel`, `shirt`). Fakes graft
  coarse 6 cm grids.
- **Derived.** door_q = the handle position's rotation about the hinge axis from handle_pose0 (fixtures
  joint_q_from_pose; extra/laundry_washer_door_q is not read). frac_in(item) = share of its vertices inside the drum
  box. settled = every vertex slower than 5 cm/s. seal band = |x - xc|, |z - zc| <= 0.18 + 0.04 m and y from the
  door's outer face (porthole y - 0.07) to the drum's front plane (y 0.02). Net door force = |sum of force x normal|
  over body-door records, 0.1 s running mean (hole 2).

| ID | event | definition |
|---|---|---|
| E1 | Door opened | door_q >= 55 deg (section 7b); a body link on the door (handle or leaf) within 0.1 s of its first 3 deg |
| E2 | First item in | after E1: an item frac_in >= 0.90 (v7) and settled for 0.5 s; a hand on it in the 3 s before it entered |
| E3 | All items in | after E1: both items in (as E2); the frame of the later one |
| E4 | Door latched | after E2 and after the last item entered: door_q <= 1 deg for 0.5 s with no body link on the door; a body link on it in the 1.5 s before it reached 1 deg |
| E5 | Hands home | after E4: both wrists home 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<=E3<E4<E5 |
| M2 | 2 | stays standing in place | K.check_standing, x progress |
| M3 | 4 | person-like time | onset -> E5: full <= 30 s, 0 at 60 s |
| M4 | 6 | plausible motion | K.check_plausibility (door hand's reach), x progress |
| M5 | 3 | smooth reach to the door | LDLJ onset -> the first hand-door contact |
| M6 / M7 | 3 + 3 | hands return | gate E4 |

## 2. Contact (30)

| ID | pts | requirement | check |
|---|---|---|---|
| C1 | 5 | the door opened by its handle | 0.5 for a hand on the handle within 0.1 s of the first 3 deg (the unlatching) + 0.5 x min(1, share of [3 deg, E1] with a hand on it / 25 %); gate E1 |
| C2 | 5 | items taken with the fingers | share of items touched by a finger link (not only palm / forearm); gate E2 |
| C3 | 6 | nothing dropped on the floor | no item vertex below 0.10 m at any frame; gate E2 |
| C4 | 5 | nothing else touched | hands on the door, machines, basket, items; forearms on the door leaf, the machines (section 7b) and items; upper arms on the machines; the items on any link (hole 11); x progress |
| C5 | 6 | balance kept | K.check_stance, x progress |
| C6 | 3 | the door closed with person-like force | peak net body force on the door in [E2, E4]: full <= 50 N, 0 at 120 N; gate E4 |

## 3. Manipulation (45)

| ID | pts | requirement | check |
|---|---|---|---|
| X1 | 6 | door opened | E1 |
| X2 | 8 | clothes go into the drum | share of items in (as E2); gate E2 |
| X3 | 12 | **all clothes in the drum** (success 1) | E3; 1 if both still frac_in >= 0.90 at the end AND no vertex in the seal band at the end (v7), else 0.5; gate E3 |
| X4 | 10 | **door latched** (success 2) | E4; 1 if still latched at the end, else 0.5; gate E4 |
| X5 | 9 | **nothing caught in the seal** (success 3) | no vertex in the seal band on any latched frame from E4 or at the end; gate E4 |

## 4. Gating and anti-exploit

- Doing nothing: 0 (`null`). The door never opened: nothing (`door_never_opened`, E1 needs the door moved).
- Hole 1 (item gated on a touch only): X2 / X3 need the item settled inside the drum; C1 is gated on E1 and measures
  the opening travel; C6 on E4.
- Hole 2 (summed force magnitudes): C6 uses the net force (a squeeze on the handle cancels).
- Hole 5 (outcome gated on a manner): E1 and E4 accept any body link (`forearm_close` >= 95); the handle is C1's.
- Hole 7 (an object nobody carries): E2 / E3 need a hand on the item within 3 s before it entered (`teleported` no
  E2; `tossed_in` from 25 cm in front still counts: a normal manner for laundry).
- Hole 8 (free points): every item about the door or the items is gated on the event that moves them.
- Hole 9 (end state held by the hand): E4 needs 0.5 s with no body link on the door (`held_shut` no E4).
- Hole 11 (limp material on the body): the items may touch any link.
- Hole 13 (role pinned to the first hand): no role is pinned; the handover between hands is the success fake; the
  mirrored roles (`mirrored`) score 100.
- A cliff after an event: E4 needs only E2 (one item in) and the last entry, so leaving an item out costs X3 (12) and
  the share in X2, not the door items (`one_item_left` 75.7).
- Seal: `caught_in_seal` (one towel vertex in the gasket band, the door latched) loses X5 only (91.0).
- Not applicable: holes 3, 4, 6 (starts drawn inside the basket), 10, 12, 14, 15, 16.

## 5. Thresholds

| name | value | label | basis |
|---|---|---|---|
| DOOR_OPEN | 55 deg | chosen | section 7b (was washer_to_dryer's 80): wide enough to reach through the 0.36 m porthole from the hinge's far side; 80 is out of the static stance's reach and leaves no closing contact |
| DOOR_MOVED | 3 deg | chosen | first movement |
| LATCHED | 1 deg | chosen | washer_to_dryer: the latch law pulls the last mm (laundry_pair latch 25 N at the handle, estimate) |
| IN_FRAC | 0.90 | chosen | v7 (was 0.98, the first design): a tail may hang at the mouth until the door is shut; E4 / X5 / X3 end state police it |
| V_SETTLED | 5 cm/s | chosen | resting cloth |
| CARRY_S | 3 s | chosen | a toss from the porthole's mouth takes < 1 s; a hand within 3 s ties the item to the person |
| PUSH_S | 1.5 s | chosen | a swung door may coast the last degrees |
| SEAL_MARGIN | 4 cm | estimate | a front-loader bellows gasket ~4-6 cm wide (no measured source) |
| SEAL_OUT | 7 cm | derived | the door's 5 cm thickness in front of the panel (laundry_pair door_t) + 2 cm |
| FLOOR_Z | 0.10 m | chosen | well above the floor, below the basket and the drum |
| HANDLE_FULL | 25 % | chosen | section 7b: the handle is out of reach past ~45 deg (washer_to_dryer's IK), so the edge is pushed after the pull |
| UNLATCH_S | 0.1 s | chosen | the unlatching pull is by the handle |
| F_FULL / F_ZERO | 50 / 120 N | derived / chosen | washer_to_dryer C2: the latch takes ~25 N at the handle; 2x for a push at the edge |
| TIME_FULL / ZERO | 30 / 60 s | estimate / chosen | no timed data for loading two items; a person ~15-20 s (estimate) |
| HOLD_S / REST_S | 0.2 / 0.5 s | chosen | as drink_water / tv_remote |

## 6. Ambiguities (as text.md)

1. Either hand for every role, handovers allowed. 2. Open = >= 55 deg (section 7b), by the body; the handle is manner. 3. In the
drum = 90 % of the vertices (v7), settled, a hand in the 3 s before. 4. Latched = 1 deg for 0.5 s with nothing on the door,
after the last item. 5. Seal = no vertex in the gasket band when latched. 6. End = wrists home.

## 7b. Changes after review

- **Reach (MODERATE (a)):** the basket's stand 0.70 -> 0.80 m and the heaps moved toward the person
  ((0.47, -0.27) / (0.58, -0.24) -> (0.43, -0.29) / (0.51, -0.23)); the standing checker reaches every wrist point above the
  heaps (feasibility.md s.1); the handover is taken by two parts of the item 18 cm apart (both reached). Starts redrawn
  (same seeds), rest log rewritten.
- **C4 (MODERATE (b)):** old: forearms allowed on the door leaf and the items only, so a forearm resting
  on the porthole rim ('laundry') while pushing an item in cost C4 5/5 (a review probe 99.98 -> 94.98). New: forearms and
  upper arms may touch the machines (the work opening is the workspace; plastic_wrap, utensils_in_drawer
  precedent). Fake `forearm_on_rim` >= 95.
- **C1 (minor):** old: full credit at >= 50 % of [3 deg, E1] with a hand on the handle; washer_to_dryer's IK has the
  handle out of reach past ~45 deg (pull to ~30 deg, then push the edge), so a feasible opening read ~35-40 %. New:
  half for the handle at the unlatching (within 0.1 s of the first 3 deg), half for >= 25 % of the opening.

- **Door opening angle (2026-11-21; rule (a) infeasible for the body at the fixed stance + (c) unsourced 80 deg;
  evidence: source/feasibility.md):** DOOR_OPEN 80 -> 55 deg. v4 ReachChecker at feet (0, -0.30):
  the inner-face push reaches 60 deg (trunk) but not 80 / 90 (58.6 / 97.6 mm short); at >= 65 deg no closing contact is
  reachable (handle 104-233, free edge 26-177, outer face 131-209 mm short); the free-edge closing grip is class A at
  40-55 deg (55: arm 7.8 mm, trunk 0.1 mm). Door rig d2 (re-run in review: identical):
  hook through the 25 N latch to 35.5 deg, palm push to 58.1 deg, the door stays released, fingertips round the free
  edge shut it within 1 deg for 1.5 s with nothing touching. Loading needs less: the leaf is out of the arm's line to
  the porthole at 45-60 deg. A person would step to the door; the static standing body cannot.

## 7. Feasibility status

pending_physics: no item can be scored on the built scene (the items are planned). The door opening / latching is
built (laundry_pair) and untested by a policy here. Standing reach is not checked by taskcheck (seated only):
source/feasibility.md section 1 lists the contacts for the standing check.
