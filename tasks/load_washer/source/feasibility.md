# load_washer feasibility (2026-11-15; pending_physics)

## 1. Reach (standing: taskcheck's reach check is seated-only)

Feet at (0, -0.30), washer_to_dryer's washer stance (its source/feasibility.md 1b, the standing IK): the washer door
handle (-0.283, -0.08, 0.85) and the washer porthole mouth (-0.453, 0.0, 0.93) are A for the left (near) hand; the right
hand to the washer porthole is D (not required: the text lets the hands pass the items). New contacts here, checked with the standing ReachChecker (hoigenbench/validation/standing_tasks.py; standing, feet (0,
-0.30), no counter, wrist points, fingers-down tilts 0-45 deg):
- **Basket** (after review: at a 0.70 m stand the heap's far part was out of reach, wrist x 0.50 z 0.92 short by 48-54
  mm): the stand is now 0.80 m and the heaps lie toward the person, (0.43, -0.29) / (0.51, -0.23), tops ~0.88 m. Right
  wrist above the near edges / middles: (0.36, -0.29, 1.00), (0.43, -0.29, 1.01), (0.44, -0.23, 1.00), (0.51, -0.23,
  1.02) all reached by the arm alone (err <= 0.1 mm).
- **Handover** (the right hand cannot reach the washer porthole, the left cannot reach the basket): a midline point is
  NOT reached by either hand with fingers-down tilts ((0, -0.05,
  1.05), (0, -0.08, 1.12) short by 15-180 mm); the right wrist reaches (0.08, -0.05, 0.92) (arm, 1.0 mm) and the left
  (-0.10, -0.08, 0.95) (arm, 4.8 mm). The items are 40-70 cm long, so the left hand
  takes the item by a part 18 cm from where the right holds it (the success fake does this). A palm-facing handover is
  outside the checker's orientations (not checked).
- The door's swing: washer_to_dryer's sweep check (>= 58 mm from the torso and hips with the left arm doing the opening) holds
  unchanged (same machines, same stance). The basket stand (x 0.32-0.72, y -0.42..-0.10) is 7 cm right of the right
  palm at rest (0.232, -0.163, 0.873).

## 2. What builds today (MuJoCo 4.0.1) and its sources

- laundry_pair: machines 0.686 x 0.98 x 0.80 m on 0.38 m pedestals, 0.22 m apart; porthole 0.36 m square at
  0.93 m; box drum 0.50 x 0.50 x 0.55 m; door 0.44 m square, 5 kg, hinge friction 0.5 N m, latch 25 N at the handle
  (all estimates in the builder's docstring). taskcheck: builds, audit OK (two fixture hooks allowed), objects rest.
- Basket on a stand (a4_static, static): inner 0.42 x 0.30 x 0.22 m (a 40-50 L rectangular basket: estimate), rim at
  1.03 m (the stand 0.80 m: a laundry cart / utility table ~31-32 in, estimate).

## 3. Planned physics and the gap

- **Items** (pending `towel`, `shirt`): cloth_graded rectangles under the standard solver with standard air (task.yaml
  physics density / viscosity, the builder refuses to run without them): towel 0.40 x 0.66 m, 0.45 kg/m^2 (119 g);
  t-shirt stand-in 0.50 x 0.70 m, 0.32 kg/m^2 (112 g); coarse 3 cm, fine 0.75 cm within 8 cm of the grasped corner.
- **What is missing for draft (rigs that pass on 4.0.1):** (1) a settled bunched start: cloth_graded supports
  initial "vertices", to be computed offline by dropping each sheet into the basket with the same mesh params; (2) a
  rig with the body's hand: pinch a corner in the basket, lift (the 0.75 cm corner holds a fold: a cloth pinch rig, slip
  0.4-1.0 mm), carry it 0.9 m and release it inside the porthole, the item settling >= 98 % inside the box drum; (3) the
  door closed on the loaded drum with a towel near the mouth (the door panel pushes cloth in; no snag). Two items next
  to the body: a cloth rig measured 4-30 ms/step for one 389-vertex towel next to the body; two items ~10-60 ms/step (estimate),
  i.e. a 60 s episode ~5-30 min of CPU.
- Without bending the items drape (no spring-back); the rubric reads vertex positions only.

## 4. Items no body has passed yet

All of them (pending_physics). The door opening and latching (E1, E4) build today and are untested by a policy.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 of an authoring cloth screen, in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Screen: no rig was run, as for washer_to_dryer (F3 plus the gather gap).
- **Result: FAIL (blocked), stays pending_physics.**

## Rig (2026-11-21; body v4; NOT ready for L1)

Authoring rigs (not released). Rig composer lwkit.py (task
scene objects from task.yaml + rig parts, compiler angle="radian", task physics + iterations 300).
- **Items built (task v2).** New builder hoigenbench/sim/objects/cl8_laundry.py `cl8_heap_cloth` = a32_cloth (gamma 1,
  cloth contact off) over cloth_graded, starting from an offline-settled heap (data/cl8_load_washer_{towel,shirt}_heap.npz;
  the settle: centre vertex on an offline-only pin lowered into the basket, released, settled 2.5 s; heap moved
  rigidly by pos - ref_pos for starts). Towel 681 v (12 x 20 root cells 3.33 cm, 1.67 cm zone r 15 cm round the centre),
  shirt 827 v (16 x 22, 3.125 / 1.56 cm). Heap hs4: towel in the basket 99.6 %, x 0.30-0.44; shirt 99.2 % (a few
  vertices over the side walls), centre (0.50, -0.22, 0.825); clear of the towel by 6.5 cm in x. ~25 ms/step for both
  items without the body. fakes.py spec() reads scene.objects (pending_objects gone); taskcheck --write-rest --starts
  was started (slow: cloth + body).
- **v4 reach (ReachChecker, standing feet (0, -0.30)):** handle closed (lever) A, handle wrist at 15 /
  30 deg A; door inner face (push-open) 45 deg A, 60 deg trunk, 80 / 90 deg NOT (58.6 / 97.6 mm); porthole wrist
  y -0.06..+0.05 A, +0.10 trunk; basket wrist z >= 0.95 for x <= 0.46, z >= 0.98 (trunk) / 1.01 (arm) at x 0.52,
  none at x 0.60 (heaps placed accordingly); handover R (0.04, 0.0, 1.05-1.15) A, L (-0.02, 0.0, 0.95) A,
  (0.02, 0, 0.95) trunk. **Closing blocker:** with the door at >= 65 deg NO closing contact is reachable (handle 104-233
  mm short, free edge 26-177 mm, outer face 131-209 mm). E1 needs >= 80 deg, E4 then needs the door
  pulled back from there: infeasible for the static stance -> the DOOR_OPEN 80 -> 55 deg change (task v3).
- **Item transfer rig lw_rig.py (disc Pinch, rig-only):** R pinch on the highest fine-zone fold of the shirt (pads
  straddle 3.5 cm under the ridge, gather 6 cm, 12 N): lifts every time (runs r5-r7), but the carry to the handover loses it
  in 2 of 3 runs (the hanging part drags over the basket wall; run r6 held at hz 1.13, carry 3 s, peak 41 N). L's take at
  the handover failed in all runs (L squeezes along world y; the hanging sheet's normal was not along y: 0-1.7 N).
  Not reached yet: insertion, release, frac_in, seal; the door rig; the towel.

## Rig (2026-11-21; body v4; NOT ready for L1)

Authoring rigs (not released): lw_door.py and lw_rig2.py (runs s*).
- **Door rig DONE (lw_door.py, run d2; rig-only force-capped fingers on x/y/z slides, skin contact, no glue):** a hook
  (capsule r 6 mm, the index + middle fingers) in the 2 cm gap behind the handle bar pulls through the 25 N latch to
  35.5 deg (peak 29 N); a palm (sphere r 4 cm) on the inner face near the free edge pushes to 58.1 deg (peak 41 N); the
  released door stays (hinge friction); fingertips curled round the free edge onto the outer face push it shut in 3 s
  (peak 20 N); after they leave the door stays within 1 deg of closed for 1.5 s with nothing touching (latched).
  v4 reach: free-edge grip 40-55 deg A (55: arm 7.8 mm, trunk 0.1 mm),
  60 deg trunk; handle wrist to 40 deg only. -> the DOOR_OPEN 80 -> 55 change: evidence complete.
  Not yet run: the close with the items inside (lw_door.py state=<prefix> skip_open=1 reads lw_rig2.py save_state files
  and reports frac_in + seal band at the latch check).
- **Shirt transfer (lw_rig2.py = lw_rig + staged runs + carry / L series):** R gather-pinch (12 N, min_gap 0.8 mm: the
  1.5 mm stop let a single layer slip; 0.8 < 2 x the 1 mm cloth radius keeps the faces short of the mid-surface), lift
  straight up to z 1.25, carry 4 s to the handover (0.03, -0.02, 1.13): held in s2a/s2b/s3*/s5* (6/6 with min_gap 0.8;
  with 1.5 mm 1/3; waypoint toward -y lost it twice). The item still trails over the basket floor and wall during the
  carry (it hangs ~0.4 m; the rim is at 1.03). **L takeover by the hanging sheet's PCA normal** (slice 14 cm under R,
  smallest-variance xy axis = squeeze axis, approach along the sheet from L's side, 4 cm in from the edge): took and
  held after R let go in s2b, s3c (gap 8-10 cm; gap 6 cm missed a 10 cm-thick bunch in s2a).
- **Open problems (insertion):** (1) L's carry to the porthole loses the item in about half the runs (s4a-c, s5b) and
  L's pad forces wedge to 60-120 N during the carry (L series in s5a/s5b logs); (2) when L arrives (s3a/b, s5a), only
  52-60 % is inside at release: the item hangs ~0.3 m from L and its trailing part stays in front of the porthole; a
  toss at 0.8 of a 1.2 s in-move (s5a) let the whole item fall back out (frac 0.0); the palm push (push=1, zp 0.80) was
  never reached with the item at the mouth. Reach for a second feed: L wrist at the lower rim z 0.90 trunk-reachable
  (-0.42, -0.10..0.0), z 0.85 not; the pinch can reach y ~0.22-0.25 inside (wrist (-0.40, 0.12, 1.05) A).
- **s6a (L pinch 8 N, L min_gap 1.5 mm, carry 5 s): L held the item to the porthole** (11-66 N); at release (L at y 0.22,
  z 1.06) 45 % inside, the item spans z 0.54-0.95, and the outside half then pulled it all back out (frac 0.0). The
  bottom of a ~0.4 m hang clears the 0.75 m rim only with L at z >= 1.2, above the porthole top (1.11): the item must
  be fed (re-pinch at the rim and push in, or a second hand holding the trailing part up).
- **Starts:** taskcheck (the first rig's run) passed everything except 'starts rest' 1/16: a rigid shift of a
  heap that lies against / over the basket walls moves at rest (s1: shirt corners drift 6-14 mm). Fix in progress:
  tasks/load_washer/perturb.py gives every start its OWN heap settled offline by the official recipe at the start's
  item position (an offline settle per start, T_set 4.5 s; data/cl8_load_washer_<id>_<item>.npz with ref_pos = that
  position, so no shift). VERIFIED: 16/16 starts build, audit clean and rest still;
  taskcheck --write-rest --starts -> READY.

## Rig (2026-11-21; body v4; shirt chain rigged, towel pick NOT yet; NOT ready for L1)

Authoring rigs (not released). Rig-only hands, no glue.
- **Insertion solved by a deep, raised entry + a low release (lw_rig3.py = lw_rig2 + path params):** L (the s6a carry:
  pinchL 8 N, min_gapL 1.5 mm, z_in 1.06) enters the porthole at z 1.06, goes in to y 0.10, then deep AND up inside the
  drum to (y 0.27, z 1.13) (the drum roof is 1.18 while the opening's top is 1.11): the trailing part is dragged over the
  lower rim (cloth-on-enamel mu 0.3) instead of hanging below it. Then down to the release point (y 0.22, z 0.88: the
  inside part lies on the drum floor), open, rise straight up 18 cm (w_up) and leave at z 1.06. Run v3 / v5: 85.2 % inside
  at release, unchanged after the withdrawal and a 2 s settle (u1/v1/v4 released at z 0.95 and the exit move at z 1.0-1.07
  dragged it all back out: rise first, release low). Before (s6a): 45 % at release, 0 % settled.
- **The last bit: finger feed (lw_feed.py, from the saved post-release state st_v5):** a skin capsule (the four finger
  pads side by side: half-length 4 cm, r 1 cm, force-capped 30 N per axis) presses the outside part onto the lower rim's
  top (centre z 0.745: pressing) and drags it in to y 0.14 (skin mu 1.0 vs cloth-on-enamel 0.3), lifts, returns; strokes
  at the outside part's x quantiles 0.3 / 0.7. Run f2 / f2s: 87.4 -> 97.8 -> **100 % inside, seal band 0**, settled (2
  strokes, |F| peak 52 N vector = 30 N press + 30 N drag). f1 (lighter press, z 0.752): 99.8 %, seal 0 in 4 strokes.
  NOT robust to the stroke shape: a wipe-up start on the panel face (f3) or a bigger capsule (f4, r 1.2 cm, 3 strokes)
  dragged the item back OUT (0 %) on the lift / return. The press-and-drag stroke is the one to use.
- **Door close with the shirt inside (lw_door.py from the saved state st_f2s, skip_open=1 q2=55):** latched ok (q 0.0, nothing touching), shirt frac_in 1.0, seal 0.
- **v4 reach (ReachChecker 'point', L wrist):** deep entry wrist (-0.42, 0.10..0.18, 1.08..1.12) arm-only A;
  release wrist (-0.40, 0.12, 0.93) trunk 3.5 mm ok, (-0.42, 0.12, 0.93) NOT (11.6 mm): the release pinch
  (-0.423, 0.22, 0.88) sits 0.11 m from the reachable wrist; feed wrist (-0.32..-0.38, -0.08..0.04, 0.88..0.92) trunk ok
  15/16 (pads ~0.16 m below-ahead of the wrist, hand pointing down-forward). R cannot help at the porthole:
  R wrist at x -0.20..-0.34, z 0.95-1.05 is 25-440 mm short, so the feed is L's alone.
- **Open:** (1) L's summed pad force sits at 95-107 N (two pads, i.e. ~50 N each, near a healthy tip-pinch maximum)
  for 2.5 s while the item is dragged over the rim (v5 L series 10.0-12.5 s; median 31 N): wedge, not a natural grip;
  v6/v7 test min_gapL 2 mm / a slower in-move. (2) Robustness: the R pick fails on start s1's heap (h1: "nothing hangs");
  the chain is shown on the official heap only. (3) **Towel:** the R pick fails (g1 slips at z 1.1-1.2, g2 never grips, g3
  jams at z 1.105 with 130 N). The towel heap is nearly flat (top ~5 cm above the basket floor) and slips once its full
  weight hangs (g4-g8, z 1.1-1.2). g9 (pinch 8, min_gap 2 mm, gather 7 cm, below 0.02, fz 0.15, lift_T 2.5): R HELD
  through the carry, but with a 397 N wedge spike at the pick; then the towel stayed draped on R's opened pads and
  tugged L back (L stuck at x -0.18). R exit down-and-back (g10: rex 0 rey -0.12 rez -0.12) frees it, but L then loses
  the towel at ~8.5 s before the mouth (L pinch 8 N, min_gapL 2 mm, 40-110 N); g11 (exit -y only) L stuck again.
  v6 / v7 (shirt, min_gapL 2 mm or in_T 2.4): L lost the shirt before / during entry: L's hold relies on the wedge.

## Rig (2026-11-22; body v4; heaps + basket fixed, towel reaches 100 % in at release; NOT ready for L1)

Authoring rigs (not released; lw_rig4.py = lw_rig3 + the
options below). Rig-only hands, no glue.
- **Start heaps were defective (fixed):** the official heaps and 14 of 16 start heaps had 1-16 cloth vertices THROUGH the
  basket's 1 cm left wall or under its floor (the 3.2 cm cloth edges straddle a 1 cm wall). The official towel's corner
  under the floor is what stalled the previous towel lift (g9: R stuck at z 0.886, 397 N); on a copy with those 3 vertices
  clamped inside, the same pick lifts freely (g13). New offline recipe:
  offline-only thick basket, lowered at the basket centre, then the low pin dragged to the item position,
  4.5 s settle -> 0 vertices outside the interior in all 17 heaps (h1 towel: one vertex exactly at the cloth radius from
  the back wall). Installed in hoigenbench/sim/objects/data/; task.yaml comment
  and perturb.py docstring updated.
- **Basket walls 1 cm -> 5 cm (scene change, task.yaml hamper parts; inner faces and the 0.42 x 0.30 x 0.22 m interior
  unchanged):** with 1 cm walls the towel hanging from L snagged on the left wall during the carry and L (25 N/axis
  cap) stuck at x -0.14..-0.20 in every run (q1-q8; y_carry -0.14 did not help). With 5 cm walls (q9 all walls, q10
  left wall only) L carries the towel to the porthole freely. Same geometry as the settle, so the heaps rest by
  construction. taskcheck --write-rest --starts -> READY (16/16 starts rest, audit OK, 16/16 exploits, success 99.99).
- **Towel R pick now holds (new heap):** squeeze across the fold's ridge (Ryaw=1: main axis of the top vertices within
  4 cm) + a flat gather on the heap (Rgather=1: pad rims land on the local cloth tops, gather 10 cm, press 2 N +
  dip 3 mm), pinch 10 N, min_gap 1.5 mm (p7): held through lift + carry, 70-114 N during the lift, 42-48 N in the
  carry. Fold-straddle picks (below 0.012-0.03, yaw 0) all slipped at the end of the carry (n1-n6, p1-p6, p8).
  R exit sideways (rex 0.10, rey 0, rez 0) is clean (d1: R gap 0.10, 0 N after the open). Handover at hy -0.10.
- **Towel to the porthole: 100 % inside at release** (q9-q13, r1-r3: L carry 5 s, deep + raised entry, low release at
  (-0.423, 0.22, 0.88)). OPEN 1 (release): L cannot let go cleanly. With the 8 mm disc pads the pads do not open at
  all (gap stays 2-9 mm under the 20 N opening force: the bunch encases them; g16, q13); with 14 mm pads (rL 0.014) they
  open (gap 0.10) but 12-20 towel vertices stay wrapped round pad f, and the exit drags the towel out (1.0 -> 0.0 in
  0.5 s; r1 w_dx +0.08, r2 -0.08, r3 deeper + lower rise, r4 back along y at the release height: all the same). Cloth self-contact is off, so a fold can close
  round a pad by passing through itself; this is the next thing to solve.
  OPEN 2 (force): L's summed pad force during the carry is 100-590 N (wedge on an 11 cm thick bunch), worse than the
  shirt's ~100 N. Single-layer L grip (Llayer=+-1) found no layer gap > 1.5 cm in the slice; gapL 0.035 then missed
  the item (q7).
- **Shirt on the new heaps:** the previous rig's v5 pick (below 0.035, yaw 0) misses the new official shirt heap (sh1: closes on
  nothing); gather variants sh2-sh5 (incl. the towel's R config) and below 0.025 (sh6) also failed. The shirt chain
  (insertion, feed, door) has to be re-shown on the new heap and the 5 cm walls.

## Rig (2026-11-22; body v4; full chain rigged on the new heap (both items 100 % in, door latched, seal 0); hem-take reach NOT shown; NOT ready for L1)

Authoring rigs (not released; lw_rig4.py + the
options below, lw_feed.py, lw_door.py). Rig-only hands, no glue. Few runs finished.
- **Towel, L from OUTSIDE the bunch (gapL 0.14-0.16 > the 0.12 m PCA thickness; t1-t4):** worse. L's summed pad force
  in the carry 125-504 N; at release the pads stay closed (gap 5-60 mm) or the towel is encased; t3 (gapL 0.14, rL 0.014)
  100 % in at release, 0 % after the withdrawal. The bunch squeeze is the wedge, whatever the approach gap.
- **Towel, L takes the hanging towel's LOWEST part (new `Lhem=1`: pads hem_up above the lowest vertex, squeeze along the
  local sheet normal; u1 hem_up 0.04, u2 0.07):** L's summed force in the carry drops from 350-650 N to **35-80 N**
  (u1 peak 64 N, u2 99 N), the deep + raised entry still gets the towel 95-97 % inside at release, L held at release. But
  the 8 mm pads do not open in the drum (gap 2 -> 7-10 mm under the 20 N opening force, 5-8 vertices draped over the pad
  tops, mean dz +9 mm) and the exit drags the towel out (0.97 -> 0.0 while L leaves the porthole). Same 8 mm-pad failure
  as the previous rig's g16 / q13 (the shirt's 8 mm pads DO open, v1).
- **Towel L release SOLVED by the hem take + 14 mm pads (u3: Lhem=1 hem_up 0.07 gapL 0.08 rL 0.014):** held through the
  carry, 95.4 % inside at release, the pads open cleanly (gap 0.08, no vertex within 2 cm of either pad from 0.75 s) and
  the towel STAYS: 95.4 % after the withdrawal and a 2 s settle (31 vertices outside over the lower rim, seal band 22). **Feed tf1 (lw_feed from
  st_u3, zp 0.75, y1 0.20): 2 strokes (0.954 -> 0.977 -> 1.0) -> towel 100 % inside, seal 0** (|F| peak 43 N).
  L's summed pad force in the carry: median 100 N, peak 137-157 N (still high; was 350-650 N for the bunch grip). u4
  (hlL 0.008, hem_up 0.05: a 9-vertex slice) did not open -> dragged out. The last 5 %: tf1 above.
- **Reach of the hem take: NOT shown.** The towel's lowest part hangs at (0.08, -0.07..-0.09, 0.93-0.96), to the RIGHT
  of R's pads (the tail trails toward the basket); L wrists at x -0.05..0.02, z 0.95-1.02 are 52-311 mm short
  (section 1: L's wrist reaches (-0.10, -0.08, 0.95)). Next: let the towel hang
  straight below R (pause / hx further left) so the hem is at x <= 0.0, and re-check (also the first rig's bunch-take point).
- **Shirt R pick on the new (compact, ~8 cm mound) heap: fixed.** New `gz=min` option (the gather height from the LOWER
  pad landing, so both pads bite) + Ryaw + Rgather, dip 12 mm, gather 8 cm (s2): held through lift + carry; summed R
  force 66-108 N (a ~5 cm bunch above the pads; like the towel's R pick, 70-114 N). Crest picks from an offline ridge
  search (new `Rx/Ry/Ryaw_deg`; s4-s6) and gz=max + dip (s1) closed on nothing.
- **Shirt chain on the new heap (v1 = s2 pick + the earlier v5 path, 5 cm walls):** L PCA take + carry with a summed L
  force of only **38 N peak** (the old heap: ~100 N); L opens cleanly; 79.8 % inside at release, unchanged after
  the withdrawal and a 2 s settle (168 vertices hang outside over the lower rim; seal band 113). The earlier press-and-drag
  feed (f1: zp 0.745, xq 0.3/0.7) dragged it OUT (0.80 -> 0.30 -> 0.0 on the 2nd stroke); f2 (zp 0.752) chaotic
  (0.80 -> 0.90 -> 0.41 -> 0.02 -> 0.93) and f5 (2 more strokes from f2) 1.0 / seal 0. **f4 (zp 0.75, drag deeper to y1
  0.20): ONE stroke -> 100 % inside, seal 0** (|F| peak 36 N). The stroke's lift / return can still drag cloth out
  (f1/f2): y1 0.20 keeps the finger's return clear of the item. **Door close on st_f4 (d1, lw_door skip_open=1 q2=55): latched (q 0.0, nothing touching), shirt 100 % in, seal 0.**
- **Both items in one scene, chained by saved states (official heaps):** shirt v1 -> f4 (100 %) -> towel b1 (the u3
  chain with the shirt already in the drum, state=st_f4: identical 95.4 % stays) -> tf2 feed (2 strokes, 100 %, seal 0)
  -> d2 door close (lw_door skip_open=1 q2=55): **latched (q 0.0, nothing touching), towel 1.0 / shirt 1.0 inside, seal
  band 0 for both.** Door opening = lw_door d2 (DOOR_OPEN 55 accepted).
- **Still open for L1:** the hem-take REACH (above; also re-show the shirt's L take wrist on the new heap); L force
  100-157 N (towel hem) and R ~100 N (shirt Rgather gz=min, towel p7); robustness on 1-2 start heaps
  (data/cl8_load_washer_s1_*.npz).

## Rig (2026-11-22; body v4; handover moved into reach; towel re-rigged reachable with BOX pads; NOT ready for L1)

Authoring rigs (not released; lw_rig5.py = lw_rig4 +
Rhold, wz, hem_xmax/hem_ymin, Ltrack (L re-aims at the swinging hem every 0.1 s until it closes; offset capped 8 cm,
trk_yaw=0 keeps the yaw), Lbox/Rbox (BOX pads of the same half-sizes: cylinder pads go through MuJoCo's
generic convex flex collider and wedge cloth), start=<id> (a perturbed start: perturb.py's machines + items + heaps);
lw_reach_grid.py = ReachChecker 'point' map with 'at' (wrist at the point) and 'w8' (8 cm toward the shoulder, as
in other reach rigs)). Rig-only hands, no glue.
- **v4 reach map at the handover (standing, feet (0, -0.30), no counter):** near the midline
  BOTH wrists reach only y >= ~0.0-0.05 (in front of the machine fronts); at y -0.05..-0.10 the forearm runs into the
  trunk keep-out (20-340 mm short). **The previous chain was NOT reachable**: towel handover R (0.03,
  -0.10, 1.13) 58-87 mm short; shirt L take (0.075, -0.026, 0.989) 58-162 mm; shirt R handover (0.031, -0.021, 1.129)
  at A, w8 8.8 mm short. So the handover moves to **H = (0.0, 0.06, 1.27)** (R at + w8 A) with zlift 1.30 (R lift tops
  (0.425, -0.263, 1.30) A, (0.506, -0.229, 1.30) at A / w8 trunk A, mid carry (0.25, -0.10, 1.29) A).
  L carry points (-0.20, -0.14, 1.06), (-0.30, -0.10, 1.06), (-0.12, -0.04, 1.0), mouth (-0.423, -0.08, 1.06) A;
  the deep entry / release / feed wrists are as before (A / trunk).
- **Towel hangs free at H:** with hz 1.27 + zlift 1.30 it comes off the basket rim (e1: x -0.05..0.11, lowest z 0.815);
  at hz 1.20 it stays draped over the rim (e2; the u3 hem geometry was that drape). The free towel swings +-4-7 cm:
  w1 (target fixed at the end of R's hold) closed on nothing; Ltrack=1 grips it in every run.
- **Cylinder 14 mm pads fail at the release** (w2, w3, w5, w6: held, 100 % inside at release): hem_up 0.07-0.10 -> pads
  stay encased (gap 2-6 mm, 247-588 N in the carry); hem_up 0.05 (corner) -> pads open but the corner stays on pad f
  (also with a 6 cm downward strip, w6) -> dragged out at the withdrawal (1.0 -> 0.0).
- **Towel SOLVED with BOX pads (w8: Lbox=1 Ltrack=1 trk_yaw=0 hem_up 0.07 hem_r 0.08 gapL 0.08 rL 0.014, Rhold 2.0,
  state = st_f4, i.e. the shirt already in the drum):** tracked grip at (0.023, 0.057, 0.904); L's summed pad
  force in the carry **6-25 N (peak 33 N)** (was 100-157 N in u3); 100 % inside at release; the towel's lower part lands
  on the drum floor while L lowers to the release point and the grip lets go as it rests (vertices within 2 cm 10 -> 0);
  **after the withdrawal and a 2 s settle frac_in 1.0, seal 0, outside 0: no feed needed.** w7 (box, corner hem_up 0.05)
  left the corner on a pad -> dragged out. **v4 reach of w8's L points: grip (0.023, 0.057, 0.904) trunk A
  (1.0 mm), its w8 wrist trunk A; wrist 8 cm back along the approach (-0.036, 0.111, 0.904) trunk A, w8 A; approach
  point (-0.091, 0.093, 0.879) trunk A, w8 A.** R pick + carry 63 N peak, handover 38 N (cylinder R pads).
- **Door close on st_w8 (d3, lw_door skip_open=1 q2=55): latched (q 0.0, nothing touching), towel 1.0 / shirt 1.0
  inside, seal 0** (the shirt there is still v1 -> f4, i.e. from the unreachable handover).
- **Shirt at H (not solved):** v2 (PCA take dzL 0.20, 8 mm cylinder pads) 92 % in at release, pads encased -> 0;
  v3 (hem, 14 mm cylinder) and v4 (hem, box) slipped out when R opened (L 4-15 N on 4-6 vertices); v5 (PCA dzL 0.14,
  box 14 mm) 100 % in at release, L 10-44 N (peak 61 N), but the pads open only 11-13 mm (17 vertices on pad f) ->
  dragged out (1.0 -> 0.05). The shirt hangs as a ~0.30 m bunch below R (the towel 0.45 m), so neither take is a
  single layer. Shirt L take points (0.004, 0.031, 1.129), (-0.006, 0.032, 1.041) at + w8 A. R's shirt pick
  force 211 N, handover 137 N with cylinder R pads; v6 (hem, pinchL 12): R's wedged cylinder pads pull the shirt out
  of L's grip at R's exit. **R box pads (Rbox=1) fix R: shirt pick 64 N, handover 41-43 N (v7, v8).** v7 (hem + box
  both) 84 % in at release, corner stays on a pad -> dragged out. **v8 (PCA take dzL 0.14, box pads L + R, gapL 0.10):
  L 10-31 N (peak 42 N), 58.5 % inside at release, the pads open cleanly (gap 0.10, no contact) and the shirt STAYS
  (58.3 %, seal band 168)** -> needs feed strokes (fa / fb below). L take (-0.04, 0.023, 1.129) ~ the A points above.
  R's shirt pick point (0.506, -0.229, 0.83) at / w8 18-128 mm short: needs a fingers-down wrist check (the first rig: basket
  wrist z >= 0.98 at x 0.52).
- **Feed from st_v8 FAILS:** the earlier f4 stroke (lw_feed zp 0.75 y1 0.20; fa 2 passes, fb 3) drags the 58 %-in shirt OUT
  on the first stroke (0.58 -> 0.13 -> 0.01; |F| 34-52 N): with 345 vertices outside over the lower rim the stroke's
  lift / return pulls the outside part, not the inside one (the f1/f2 failure mode).
- **Shirt v10 = v8 + deeper / higher entry (y_in 0.30, z_up 1.16, y_rel 0.25): 72.9 % in at release, stays (73.4 %,
  seal 131)**; v9 (v8 + z_rel 0.80) 59 %. **Feed fc from st_v10 (lw_feed zp 0.75 y1 0.20, 1 pass = 2 strokes): 0.73 ->
  0.990 -> 0.998, seal 1, 2 vertices out (|F| 33-35 N).** Sensitive: fd (zp 0.752, 2 passes) 0.80 then dragged out to 0.
  Door dc on st_fc (shirt only): latched, nothing touching, shirt 0.998, seal 1. **v10 reach: deep pinch
  (-0.423, 0.30, 1.16) trunk A + w8 A; release pinch (-0.423, 0.25, 0.88) NOT ('at' / 'w8' 30-178 mm; the earlier argument
  for y_rel 0.22 was a wrist 0.11 m behind the pinch; (-0.423, 0.15, 0.95) w8 A, 'at' 12.7 mm)** -> next: v10 with
  y_rel 0.22 (the towel's verified release) or a decision on the release-wrist convention.
- **FULL CHAIN at the reachable handover (saved states): shirt v10 -> feed fc -> towel wt (= w8 config, state=st_fc:
  100 % in, seal 0, L 33 N peak) -> door dt (lw_door skip_open=1 q2=55): latched (q 0.0, nothing touching), towel 1.0 /
  shirt 0.998 inside, seal 0 / 1.**
- **Still open for L1:** v10's release reach (y_rel 0.25: re-run with y_rel 0.22, then fc + wt + door); the shirt's transfer at the reachable handover (best: v8 58 % in, clean release; needs a
  deeper / higher insertion or a feed that pushes the outside part in, e.g. the stroke starting OUTSIDE the rim at the
  shirt's front edge); then one chain shirt -> (feed) -> towel w8 config (state=<shirt prefix>) -> door; R's shirt pick
  wrist (fingers down) reach; robustness (start=s1 / h1, option ready, not run). The towel side (w8 + d3) is done.

## Rig (2026-11-22; body v4; official chain x3 -> fA -> towel -> door: latched, both items 1.0 in, seal 0; every hand point A under w8 except the rim-level feed stroke (fingertip convention); ready for L1 with that caveat)

Authoring rigs (not released; chain = feed -> towel (the w8 config) -> door;
lw_feed.py + start=<id> + stop_out (the outside fraction that ends the strokes; 0 = stroke until none is out);
lw_door.py + start=<id>; lw_rig5.py and lw_reach_grid.py unchanged). Rig-only hands, no glue, no
shared-library or task.yaml edits.
- **Release reach (reach1, reach2; ReachChecker 'point', w8 = wrist 8 cm toward the L shoulder):** The previous next step
  (y_rel 0.22, z_rel 0.88) is still 15.1 mm short under w8 (trunk), as was the TOWEL's verified release (same point):
  the earlier "wrist 0.11 m behind the pinch" ((-0.40, 0.12, 0.93) trunk 3.5 mm) is a different convention. Under w8 these
  release pinches are A (trunk): (-0.423, 0.22, 0.92) 1.7 mm, (-0.423, 0.20, 0.90) 2.2, (-0.423, 0.18, 0.88..0.90) 1.1-2.9,
  (-0.423, 0.20, 0.92) 0.8. So both items now release at **z_rel 0.92** (y_rel 0.22). x1 (= v10 at y_rel 0.22 / z 0.88):
  72.3 % in at release, stays.
- **Other hand points (all A):** deep entry (-0.423, 0.30, 1.16) and the towel's (-0.423, 0.27, 1.13) w8 A; shirt L takes
  (-0.04, 0.023, 1.129) and (0.005, 0.023, 1.129) at A, w8 A (trunk); s1's take (-0.03, 0.098, 1.129), deep entry
  (-0.429, 0.30, 1.16) and release (-0.429, 0.22, 0.92) A under w8. **R picks, fingers down (reach3R):** the wrist above the
  shirt pads (0.506, -0.229, 0.82-0.84) at z 0.95 trunk A (4.0 mm), 0.97 trunk A (1.1), 0.99 arm A, i.e. 0.13-0.15 m above
  the pads (hand length 19.25 cm); z 0.93 is 29 mm short; towel (0.425, -0.263, 0.99) arm A; s1 shirt
  (0.48, -0.244, 0.97) arm A.
- **Official chain at z_rel 0.92 with the earlier feed (y1 0.20): x2 71.2 % in at release, stays (R 64 N, L 42, R handover 41)
  -> f_x2 (1 pass) 0.982, seal 13 -> t_x2 towel 100 % in, seal 0 (L 33 N peak, R 63) -> d_x2: latched, but the door
  sweeps the shirt's outside part: shirt 0.935, seal 6 (FAILS X3/X5).** One more feed stroke after the towel (f2_x2:
  0.996, seal 2) -> d2_x2: latched (q 0.0), nothing touching, towel 1.0 / shirt 0.9915, seal 0 / 0. **But the y1 0.20
  stroke is out of reach** (reach5): its end (-0.41, 0.20, 0.75) is 103 mm short under w8; wrists (-0.41, 0.08..0.10,
  0.88..0.90) 19-29 mm short (trunk); the nearest reachable wrist (-0.41, 0.04, 0.90) is 0.22 m from it (> the hand).
  Note: rubric X5 needs 0 seal vertices while latched; the previous dt (shirt seal 1) would have FAILED X5.
- **Reachable feed (y1 0.14, the checked range):** from x2 (71 %) y1 0.16 + z1 0.78 (f3_x2): stroke 1 0.969, stroke 2
  dragged it OUT (0.65 -> 0.0). **x3 = x2 with a deeper R grip (gz=mean, dip 0.025; grasp z 0.836; R 78 N, L 34, R
  handover 60): 82.0 % in at release, clean release (pads open 0.10, no contact), stays 81.7 %, seal 105. fA_x3 (lw_feed
  zp 0.75 y1 0.14, ONE stroke at x -0.411, |F| 32 N): 1.0 in, seal 0.** fB_x3 (centre strokes xq 0.5): 0.38 -> 0.976,
  seal 20 (sensitive). Reach of fA's stroke (reach6, reach7): end (-0.41, 0.14, 0.75) 80 mm short under w8; with the hand
  extended, pointing down-forward, fingertip pads pressing (the earlier feed convention, pads 0.16-0.18 m below-ahead of the
  wrist), the wrist (-0.41, 0.04, 0.90) is trunk A (3.6 mm) at 0.180 m from the stroke end; (-0.41, 0.02, 0.90) A at
  0.192 m; the lift point (-0.41, 0.14, 0.95) at A (3.1 mm) / w8 A; the approach (-0.411, -0.10, 0.81) w8 A, the entry
  (-0.411, -0.03, 0.76) w8 32 mm short (wrist (-0.42, -0.10, 0.90) trunk A as before, 0.16 m away).
- **Official chain x3 -> fA_x3 -> t_x3 -> d_x3:** **latched (q 0.0 at once and after the 1.5 s hold), nothing touching, towel 1.0 / shirt 1.0 inside, seal 0 / 0** (rig
  seal band = the rubric's: porthole square + 4 cm, y -0.07..0.02). Towel t_x3 = w8 config + z_rel 0.92: 100 % in at
  release, clean release, no feed (R 63 N, L 33 N peak, R handover 39 N). Peak forces in the chain: R 78 N (shirt pick),
  L 42 N, feed 32 N. Settings: the shirt v10 config + `y_rel=0.22 z_rel=0.92 gz=mean dip=0.025`; feed `item=shirt zp=0.75 y1=0.14 passes=1
  stop_out=0`; then the towel + door chain at `z_rel=0.92`.
- **Robustness, start s1 (perturb.py; machines dx -0.006 dy +0.013; s1 heaps are flatter: shirt top 0.875 vs 0.893):**
  shirt at the official config: R closed on a thin surface layer (gather tops 0.854 / 0.867 -> grasp z 0.850) and lost it
  (s1x, stopped). **s1d (dip 0.025, z_rel 0.92): R 56 N, L 39 N, R handover 54 N; 100 % in at release, the pads open
  cleanly, 1.0 after withdrawal + 2 s settle, seal 0: no feed needed.** Towel on s1: the official towel config (gz=max,
  dip 0.003) put the pads above the flat top (t_s1: closed on nothing); gz=min dip 0.025 (t_s1b) held it (60-65 N) but
  the 0.4 m hang snagged on the machine top (z 1.18) near H: R pad force 765-2159 N at (0.09-0.11, 0.0, 1.27), not handed
  over. Box R pads (t_s1c, Rbox=1, gz=min dip 0.025): carried and handed over (R 96 N, handover 64 N), but the towel hung
  shorter, L's tracked hem grip sat high (-0.014, 0.053, 1.119; 34-45 N) and it slipped out at the carry start (5.5-6 s)
  -> on the floor. **s1: shirt OK feed-free, towel NOT** (pick height rule + the hang over the machine top at H).
- **Open for L1:** (1) the feed's rim-level stroke (z 0.75-0.76) is reachable only under the earlier
  fingertip-press convention (wrist 0.18-0.19 m behind-above the finger pads, hand extended down-forward), not under w8
  (32-80 mm short): that convention is to be accepted or rejected in review; every other hand point is A under w8. (2) The feed is
  sensitive (fA one stroke 1.0; fB centre strokes 0.976 seal 20; f3 dragged out). (3) Robustness NOT shown: s1 shirt feed-free
  OK, s1 towel fails (above); h1 (x3 shirt config, h1x): 100 % in at release, but 17-21 vertices stay draped on one
  opened pad and the withdrawal drags it out (0.0); h1 towel (h1t, w8 config + z_rel 0.92): pads above the flat top,
  closed on nothing. The towel's R pick rule (gz=max, dip 0.003) fits only the official heap's raised fold.
