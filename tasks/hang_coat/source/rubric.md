# Rubric: hang a coat on a wall hook (ADL-074, task hang_coat), draft

2026-11-14. Source row: tasks/adl_library.csv ADL-074 ("Pick up the coat by the collar,
find the hanging loop, and hook it on an empty hook." Success: "Coat hanging from a hook by its loop."). Text:
../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_hang_coat.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the drink_water / tv_remote split). Every check runs on the
log. Status draft (2026-11-15): the coat is a real MuJoCo 4.0.1 flex (a32_cloth over a4_cloth with its loop,
vertex damping 1/s); the rubric reads only its simulated vertices, the hooks' and the start table's constants and contacts.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; the standing body's balance state (extra/stance_*); contact entities
`coat` (the flex), `table` (the entryway console, v2), `coat_hooks`, `floor`; the coat's vertices `extra/coat_verts` ((T, 226, 3), world: a 13 x 17
grid, k = ix * 17 + iy, iy = 16 the collar edge; then the 5 loop vertices 221-225). Contacts as drink_water: body links
> 0.5 N in cleaned episodes.

**Scene constants**: `objects.coat` (count, size, mass, regions.loop); `objects.coat_hooks.hooks` (per hook: shank base
on the rail, tip, radius); `objects.table.regions` (top: box_world; v1 objects.chair seat_top / back_top).

**Derived signals**
- **collar band** = the grid rows within 10 cm of the collar edge (iy 14-16, 39 vertices).
- **loop polygon** = collar vertex (5, 16), the 5 loop vertices, collar vertex (7, 16), closed back along the collar edge
  (the loop's two ends are sewn there: a4_flex.loop_points).
- **winding(hook)** = turns of the closed loop polygon round the hook's shank axis (base -> tip), from the summed angle
  increments of its vertices projected on the plane normal to the axis.
- **hooked** = for some hook: |winding| >= 0.75, the polygon's centroid along the shank (between the rail and the tip,
  +-2 cm), the loop's arch above the shank and both collar ends below it (section 6, load on the loop: the loop carries the coat).
- **on the table** (on_support; v1 on the chair) = a vertex within 4 mm of the table's top region (from the vertices); **on the floor** = a
  vertex below 1 cm (or a coat-floor contact).
- **holds(side)** = taskkit.cloth.holds (a pinch, or a handful with opposed normals); **contact near(side, set, r)** = a
  link of that hand touches the coat with its contact point within r of one of the set's vertices.

**Events** (first frame meeting the definition; undetected = infinity)

| ID | Event | Definition |
|---|---|---|
| E1 | A hand reaches the coat | a hand link touches the coat |
| E2 | Coat picked up | after E1: a hand holds the coat; its start support (the partition top) carries < 0.25 m g (force, 0.2 s mean; v5; v1-v4: no vertex on the support); not on the floor; 0.2 s |
| E3 | Loop found | after E2: a hand contact within 2 cm of one of the loop's MIDDLE vertices (its arch) |
| E4 | On a hook by its loop | after E2: hooked; not on the table / floor; 0.2 s |
| E5 | Hangs on its own | after E4: hooked, no hand on the coat for 0.5 s, every vertex < 5 cm/s for 0.5 s |
| E6 | Hands home | after E5: both wrists within 10 cm / 45 deg of t = 0, stationary |

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | fraction of 5: E1<E2<E3<E4<E5<E6 |
| M2 | 3 | The person stays standing in place | x p. kit check_standing (feet on the floor 98 %, feet <= 3 cm, pelvis <= 15 cm) |
| M3 | 3 | Person-like time | ramp(onset -> the hands home after the let-go (E6's test from the start of the hands-free run that E5 confirms; never later than E6; section 8); 10 s -> 20 s) |
| M4 | 5 | Physically plausible motion | x p. kit check_plausibility (reach LDLJ of the R hand onset -> E2) |
| M5 | 2 | the reach to the collar is one movement | kit smoothness (LDLJ -6 -> -12) of the lifting hand, onset -> its first closure on the coat |
| M6 | 2 | the hand reaches the collar directly | path / straight line, onset -> closure (1.6 -> 2.5) |
| M7 | 3 | both hands return | Gate E5. mean of kit check_home R, L (10 cm -> 25 cm, 45 deg) |
| M8 | 3 | the person keeps their balance | x p. kit check_stance (never lost; smallest margin 0 -> 3 cm) |

## 2. Contact (30 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 8 | picked up "by the collar" | Gate E2. over the lifting hand's closure -> E2: its contacts on the collar band (>= half the frames) with a pinch -> 1; on the collar without a pinch -> 0.5; elsewhere -> 0 (section 6) |
| C2 | 6 | "find the hanging loop" | binary: E3 |
| C3 | 6 | only the hands touch coat, table, hooks; nothing else touched | x p. kit allowed contacts: feet -> floor; hands -> coat, table, coat_hooks |
| C4 | 4 | carried, not dragged | Gate E2. fraction of [E2, E4] with the coat on the floor: ramp(2 % -> 20 %) |
| C5 | 3 | let go once hooked | Gate E4. s from E4 to both hands off: ramp(1.5 s -> 5 s) |
| C6 | 3 | held by the collar or loop from table to hook | Gate E2. miss = fraction of [E2, E4] with no hand holding the coat at its collar band / loop: ramp(10 % -> 50 %) |

## 3. Manipulation (45 points)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | the coat is picked up off the table | binary: E2 |
| X2 | 20 | **success**: hanging from a hook by its loop at the end | Gate E2. binary at the last frame: hooked AND no hand on the coat (section 6) |
| X3 | 8 | hangs on its own | Gate E2 + X2. at the last frame: 0.5 no hand for 0.5 s + 0.5 still (< 5 cm/s, 0.5 s) |
| X4 | 6 | hangs open, not bunched | Gate E2 + X2. vertical extent / length: ramp(75 % -> 40 %) |
| X5 | 5 | nothing but the hook holds it | Gate E2 + X2. binary at the last frame: not on the table, not on the floor |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (test; also on the real 4.0.1 null run with the coat at rest on the table). Hygiene items (M2, M4, M8, C3) x p;
  the end-state items X3-X5 need the pick-up and the hook (E2 and X2); the return needs E5.
- **Each event is gated on its action**: E2 needs a hand holding the coat while it is off the table (a coat pushed off
  the table onto the floor never fires it: fake `coat_pushed_off_table`; a coat whose vertices move onto the hook with no
  hand fires nothing: `coat_moves_by_itself`); E3 needs a hand on the loop (`loop_never_touched` keeps the hook but loses
  C2); E4 needs the loop round the shank, along it, arch above and collar ends below (a coat laid over the hook by its
  collar with the loop dangling round the shank is linked but fails the arch test: `hung_by_the_collar`; a coat let go
  in front of the hook: `coat_dropped`); E5 needs the hands off and the coat still and clear (`hand_stays_on_coat`,
  `coat_rests_on_table`).
- Chains: X2 is the cliff; X3-X5 mean something only after it. Manner items (C1, C4-C6, M5, M6) never gate an event: a
  coat picked up by its body still hangs (`picked_up_by_the_body` loses C1 only among the outcome-relevant items).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Held | 0.2 s | chosen (as drink_water / tv_remote) | |
| Collar band | top 10 cm | chosen | a coat collar is ~8-10 cm tall |
| Contact "on" a region / on the loop | 3 cm / 2 cm | chosen | the 5 cm grid; a finger pad |
| Winding | >= 0.75 turn | chosen | a loop round the shank reads 1, beside or over it 0-0.5 |
| Along the shank | +-2 cm | chosen | |
| On the floor / table | z < 1 cm / within 4 mm of the table's top region (v1: the chair's seat or back top) | chosen | the 1.5 mm cloth radius + slack |
| Still | < 5 cm/s for 0.5 s | chosen | with gamma 1/s the coat on a hook is under 5 cm/s from 4.8 s after release (cloth screen hk1); without gamma it swayed 0.08-0.18 m/s 2-4 s after resting (feasibility.md) |
| Hands off | 0.5 s | chosen | |
| Time band M3 | 10 s full, 0 at 20 s | estimate / chosen | hang a coat 3-6 s (sources.md section 8, estimate) + the return |
| Home (standing) | 10 cm / 45 deg; 10 -> 25 cm | chosen (as push_in_chair's standing home) | |
| Drag C4 | 2 % -> 20 % of the carry | chosen | |
| Release C5 | 1.5 s -> 5 s | chosen | |
| Collar / loop hold C6 | 10 % -> 50 % miss | chosen | |
| Hangs open X4 | 75 % -> 40 % of the length | chosen | |
| Standing, stance, plausibility, path, smoothness, allowed contacts | kit defaults | chosen / placeholder | hoigenbench/taskkit/rubric.py |

Scene numbers: task.yaml comments and source/feasibility.md (jacket 1.05 kg, V; hook height 60 in, U; ADA 48 in, V;
hook projection and rail, estimate; v2 start: an entryway console table, top z 0.86 m, estimate from weak furniture-guide
aggregates (v1: chair 18 in seat and 0.96 m back, U); friction 0.5, estimate).

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. By the collar = the lifting hand's contacts on the collar band at the pick-up; pinch full, handful half (pick-up grip, below).
2. Picked up = held and resting on neither the table nor the floor.
3. Loop found = a hand contact on the loop.
4. Hung by the loop = winding + along the shank + arch above, ends below (load on the loop, below).
5. Any empty hook (all three are empty).
6. Hanging at the end: hands off, still (5 cm/s), open, clear of table and floor; the wall may touch it.
7. Carried by the collar / loop, not dragged.
8. Return: both wrists, standing tolerances.
9. Standing: feet planted, stance kept.

Pick-up grip: C1 judges the grip from the lifting hand's first closure on the coat to E2 (the pick-up), not
later regrasps.
Hands off at the end: X2 needs the coat to hang on its own at the last frame (hooked and no hand on it); both hands pinching the coat over the hook to the end earned X2 / X4 / X5 (79.7). E3 now needs a hand near the loop's arch (its middle vertices), not its ends at the collar edge.

Load on the loop: the winding alone accepts a collar laid over the hook with the loop dangling round the
shank; the arch-above / ends-below test makes the loop carry the coat, as the ADL's "by its loop" requires.
Still: 5 cm/s rather than the kit's 2 cm/s, because a limp coat sways after a release (feasibility.md).
v4 (2026-12-12): E4 (and so E5) and X5 read "rests on the
partition" as a FORCE share, not a vertex count: coat <-> table contact force (0.2 s centred mean) >= 0.25 m g (2.57 N) or
> 15 % of the coat <-> table + coat <-> coat_hooks force (and > 0.05 N). E2 stays geometric. Why: the partition's far top
edge is 4 cm in front of the hook tips; a hung coat's hem can graze it (s2: 1-2 vertices, 0.2-0.5 N, hook 12.5 N) while a
coat lying on the top can do so on 3-4 vertices (w1_s3: 12.5 N support, 3.8 N hook). Measurements:
official 0 N / hook 12.3 N; s3 0.4-1.4 / 12.4-13; s2 0.2-0.5 / 12.5; w1_s3 12.5 / 3.8 (resting); s1 after 19 s 14.8 / 0.1
(resting). Thresholds sit in a ~20x gap. Fakes: hooked_but_lying_on_partition, loop_near_hook_coat_on_partition,
hung_grazing_partition, graze_2N_hook_12N / rests_3N_hook_12N (boundary; hook 12 N = the measured hung load, since 2 N with
an 8 N hook is already a 0.2 share), pressed_on_partition_by_hand; coat_rests_on_table logs ~m g. Rescore: official 89.18
unchanged (identical items), s2 77.58 -> 91.54 (E1-E6), s3 92.99 -> 93.38, s1 / h1 / w1_s3 unchanged.

v5 (2026-12-12): (scene) hook rail 7 cm lower (tips 1.45 m), hooks 0.20 m apart, partition top
1.30 m (ledge 16 cm, collar fold one grid row shorter: loop still at ~1.07 m); (rubric) E2 "picked up" = held and the partition
carries < 0.25 m g (coat <-> table force, 0.2 s centred mean; no share rule: the hooks carry nothing while the hands carry it),
not on the floor; was: no coat vertex in the top region. Why: at 1.52 m the hook stage needed the clavicles elevated 20-35 deg
(an unnatural shrug); under the scapulohumeral-rhythm IK the coat must stay on the partition top during the carry (else it
hangs into the gap behind the partition and snags under the hook tip, 30-120 N) and then its hem drags over the top (1-3 N)
until it is hooked, so the vertex test never fires although the hands carry ~all its weight. A coat lying on the top while
pinched still carries ~m g on the top (>= 2.57 N) -> not picked up. Rescore of the dev run ck2: 2.22 (E1) -> 86.73 (E1-E6).

## 7. Lessons applied and the fakes

| Lesson | Here |
|---|---|
| Feasibility first | standing: the kit's reach is seated-only; the contacts and heights are listed for a standing reach check (feasibility.md); the coat's start was checked on 4.0.1 before the items (an open-back chair rejected) |
| Gate events on their action | E2 hold + off the table; E4 topological + load test; E5 hands off |
| Label thresholds | section 5 |
| Ambiguities up front | section 6 / text.md |
| Chains chosen | X2 is the cliff; manner never gates |
| One start is not a benchmark | perturbation.yaml: table + coat +-3 cm, 8 + 8 fixed starts |
| Speed and effort | M3, C5 |

Fakes (fakes.py EXPLOITS; tests/test_rubric_hang_coat.py runs them all): hung by the collar, coat moves by itself, coat
pushed off the table, coat dropped, hand stays on the coat, coat rests on the table, loop never touched, picked up by
the body; manner: bunched on the hook (X4 only), dragged on the floor (C4 only), slow (M3 and C5), no return, late
release (C5), other hook (nothing lost).

## 8. Feasibility status (items nobody can pass yet)

(v1 text below; v2 moved the start to the console table, section 9.)

All of them: the coat does not exist before the MuJoCo 4.0.1 flip and no policy exists. Specific doubts after the flip:
the collar hangs against the chair's solid back, so the pinch must get the thumb behind the fabric from its free lower
edge (an earlier rig caught a hanging edge between two free pads; here one side is the chair back); the loop is limp (it hangs
below the collar edge) and 10 cm wide (the grid), so "finding" it means lifting it; threading a limp loop over a 7 cm
hook from a static stance; the standing reach to the collar (0.82 m, 0.62 m from the right shoulder, to the side) and
to the hooks (1.52-1.57 m, 0.46-0.48 m) is not checked by any tool yet.

### Any body link may touch the coat (2026-11-16; AUTHORING 14 hole 11; change rule (b))
- **Old rule:** C3 allowed only the hands on the coat.
- **New rule:** every body link may touch the limp coat (forearms, arms, torso, pelvis, legs); the feet floor-only stay.
- **Evidence:** a real flex coat held up drapes on the forearms and body in every normal performance (as in fold_blanket
  and peel_banana). Fake `coat_against_body` (1 N on the carried coat, 2.3-4.5 s): 94.00 before (C3 0), 100.00 after; success unchanged.

### M3 ends when the hands are home after the let-go (2026-11-16; change rule (c))

- Old: M3 timed onset -> E6, and E6 (hands home) can fire only after E5, which waits for every coat vertex to stay
  < 5 cm/s for 0.5 s after the let-go. A limp coat sways after the release (~5 s in the cloth screen's hk1 rig), so the model's
  settle time was charged to the person.
- New: M3 ends at the first frame, from the let-go (the start of the hands-free run that E5 confirms), at which E6's
  home test holds; never later than E6. E5 / E6 themselves are unchanged (X items still need the coat hanging still).
- Fakes: `coat_settles_slowly` (the body swings ~15 cm/s for 5 s after the let-go, hands home at once) 99.82 -> 100.00
  (M3 2.82 -> 3); with an 8 s settle 98.92 -> 100.00 (M3 1.92 -> 3); `slow` unchanged (96.10, M3 0.12); success 100.

## 9. Changes after review

- **Table start (task v2, 2026-11-21; ADL layout adaptation AUTHORING s.3, change rule (a)).**
  ADL-074 starts with the coat draped over a chair back; on 4.0.1 that start is a cloth-model limit (capstan over the
  0.46 m back ~36 N, rig pads wedge at 100-250 N, best peel 4 / 11), so task v2 starts the coat flat on an entryway
  console table (top z 0.86, estimate) with the collar band over its near end (pick-up 11 / 12 perturbed, threading
  11 / 11: tasks/hang_coat/source/feasibility.md "Rig 4", "Scene switch"). Rubric part = the
  start-support swap only: on_chair() -> on_support() reads objects.table.regions.top (was the chair's seat_top /
  back_top), Scene reads objs["table"], ALLOWED hands [coat, table, coat_hooks], E2 / E4 / X1 / X5 / C3 / C6 texts;
  CHAIR_TOL_M renamed SUPPORT_TOL_M (same 4 mm). No threshold or weight changed.
