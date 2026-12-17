# Rubric: pour a bowl of cereal with milk (ADL-033, task cereal_milk), PENDING PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-033 ("Open the box flaps, unroll the inner bag,
pour cereal to about half the bowl, close the bag and flaps, unscrew the milk cap, pour milk over the cereal, and recap
the jug." Success: "Bowl about half full of cereal with milk; box closed; jug recapped; little spilled."). Text:
../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_cereal_milk.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. Written against the planned liner, cereal and milk particles
and the jug cap's thread; the bowl, the box shell with its flap and the jug are in the 3.14 scene.

## 0. Primitives

**Logged**: link poses; objects `bowl`, `cereal_box`, `jug`, (planned) `liner`, `jug_cap`; `extra/cereal_box_q`
(flap, rad); `extra/liner_q` (the bag's top, rad, 0 = closed), `particles` split by constants `planned_particles` (cereal / milk index
ranges, m3 per particle).

**Derived**: `in_bowl` = particle inside the bowl's frustum (catalog profile, bowl frame) or heaped <= 3 cm over its
rim; `fill` = cereal in the bowl x bulk volume / bowl volume (595 mL); `milk_ml` likewise; bag top = extra/liner_q in
deg (was the liner rim's height and enclosed area); cap offset = the cap's distance from
its seated place in the jug's frame.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the table top |
| E2 | Box opened | flap reaches >= 90 deg with a hand on it within 0.5 s |
| E3 | Bag opened | after E2: the bag's top folded open >= 90 deg with a hand on it within 0.5 s |
| E4 | Cereal poured | after E3: fill >= 40 % with the box tilted > 60 deg by a hand in the last 3 s (section 6) |
| E5 | Box closed | after E4: the bag's top <= 15 deg, flap <= 15 deg, 0.5 s |
| E6 | Cap off | the cap >= 2 cm off its seat, off the jug, a hand on it within 0.5 s |
| E7 | Milk poured | after E4 and E6: >= 80 mL in the bowl, the jug tilted > 45 deg by a hand in the last 3 s |
| E8 | Jug recapped | after E7: cap screwed on (thread engaged, unscrew angle <= 20 deg, pose within 1.5 mm of its seat; v10), no hand on it, 0.5 s |
| E9 | Hands home | after E5 and E8 |

## 1-3. Items

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 5 | order | fraction of 9 precedence constraints |
| M2 | 2 | seated | x p |
| M3 | 3 | person-like time | ramp(R onset -> E9; 45 s -> 90 s) |
| M4 | 5 | plausible motion | x p. kit plausibility |
| M5 | 2 | reach to the box | kit path ratio -> E2 |
| M6 | 3 | a steady pour | Gate E4. ramp(peak box turn rate while tilted > 30 deg; 200 -> 600 deg/s) |
| M7 | 3 | hands home | Gate E8. binary E9 |
| M8 | 2 | the bowl stays put | Gate E4. ramp(bowl travel; 2 -> 6 cm) |
| C1 | 6 | the box held in a grasp while pouring | ramp(share of pouring frames in a grasp; 90 % -> 50 %) |
| C2 | 6 | the jug held by its handle while pouring | ramp(share of hand contacts on the handle (+x of the jug frame); 80 % -> 30 %) |
| C3 | 6 | only the hands touch the table things | x p. kit allowed contacts |
| C4 | 4 | flap opened and tucked shut by a hand | 0.5 each |
| C5 | 4 | one hand holds the jug while the other turns the cap | ramp(share of cap frames; 70 % -> 30 %) |
| C6 | 4 | the jug set down, not dropped | ramp(peak jug-table force after first handled; 40 -> 100 N) |
| X1 | 3 | box opened | binary E2 |
| X2 | 4 | bag opened | binary E3 |
| X3 | 12 | **success**: about half full of cereal | band(fill at the end; 20 / 40-60 / 90 %), needs E4 |
| X4 | 6 | **success**: box closed (bag + flap) | Gate E2. at the end |
| X5 | 10 | **success**: milk over the cereal | band(mL at the end; 30 / 80-250 / 400), needs E7 |
| X6 | 6 | **success**: jug recapped | Gate E6. at the end |
| X7 | 4 | **success**: little spilled | Gate E4. ramp(share of poured particles on the table; 5 % -> 20 %) |

## 4. Gating and anti-exploit

Do-nothing 0 (hygiene x p; end states of a closed box / capped jug gated on E2 / E6). The flap's logged angle counts
only with a hand on it (fake `flap_opens_by_itself`); cereal in the bowl counts only after a hand-tilted pour from an
opened bag (fake `cereal_appears`); milk likewise from the jug. A particle still inside the box or the jug is never in the bowl. End states are read at the last frame. Manner fakes
lose only their item: `spilled` (X7), `jerky_pour` (M6), `jug_by_its_body` (C2), `jug_dropped` (C6), `slow` (M3).

### The bag's top read as a rigid fold-over closure (2026-11-21; rule a + AUTHORING 3 adaptation)

- Old: E3 "bag unrolled" and the bag half of `box_closed` (E5, X4) read a planned MuJoCo 4.0.1 film liner
  (extra/liner_verts, constants liner.regions.rim): rim >= 2 cm over the box's top enclosing >= 50 % of its open area;
  closed = rim area <= 30 % or rim below the top. That film has no bending or crease memory (a rolled top cannot stay
  rolled), a lone liner collapses (a4_flex thin deformables) and costs ~3 ms/step beside 1010
  particles: the reading cannot be built, and the rubric raised on every real log.
- New (text.md adaptation 1 and reading 2): the bag's top is a rigid fold-over closure (part `liner` of the box, hinged
  on its front wall's top edge, crease friction 0.002 N m, 0-180 deg; builder e6_cereal_box). E3 "Bag opened": after
  E2, extra/liner_q >= 90 deg with a hand on `liner` within 0.5 s (as E2 for the flap). `box_closed`: liner <= 15 deg
  and flap <= 15 deg. Thresholds = the flap's 90 / 15 (chosen). The motor demand stays: reach into the box, fold the
  bag's top open by hand, fold it shut. Evidence: rig measurement (opened to 171 deg, shut
  to 0 by a 0.05 N m-capped hinge torque; closed, no piece left the box at rest).
- Also (2): the log meta names one particle aggregate ("milk"), so K.support_entities counted "cereal" as furniture
  (M4's penetration limit); M4 now passes the furniture without the particle entities, and C3's hands may touch the
  cereal and milk (the item's text: "only the hands touch the things on the table").
- Fakes: the real rest log (nothing grafted), extra/liner_q synthesized; new EXPLOITS `bag_opens_by_itself` (no hand:
  45.89, E3-E5 lost) and `bag_left_open` (flap shut over an open bag top: 83.44, X4 0). Success 100; 16/16 exploits;
  taskcheck --qa READY. Task version 2. No stored real runs to re-score.

### Particles still in a source never count as in the bowl (2026-11-16; AUTHORING 14 hole 22)

- Old: "in the bowl" was the bowl's frustum plus a 3 cm heap above the rim, with no exclusion of the sources. A box held
  with its mouth just over the rim puts the cereal still inside it in that region, so E4 ("cereal poured", fill >= 40 %)
  fired with 10 % poured and the chain E5-E9 followed. X7's "poured" denominator counted every particle that moved
  > 3 cm, including those still in a box put back elsewhere.
- New: a particle inside a source (the cereal box's inner cavity `interior_local`, or the jug's aabb, each in its own
  frame) is never in the bowl (fill, milk mL, X7's in-bowl test), and X7's poured count leaves out particles still in a
  source at the end.
- Fake `mouth_over_rim_10pct` (the 10 % pour with the box's lowest corner 5 mm over the rim on its pour frames, up to
  200 in-box particles in the overlap): 88.00 -> 51.89 (E4 no longer fires; as `too_little_cereal`). Probe (not a fake):
  `spilled` with the box and its 60 remaining pieces put back 5 cm over, X7 3.87 -> 3.74 (= `spilled`). Success and
  the other fakes unchanged.

## 5. Thresholds

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Flap open / shut | 90 / 15 deg | chosen | |
| Bag top open / shut | 90 / 15 deg | chosen | the flap's thresholds (was rim 2 cm / 50 % / 30 %) |
| Fill band | 20 / 40-60 / 90 % | chosen | "about half" |
| Milk band | 30 / 80-250 / 400 mL | estimate / chosen | 1/2 cup = 120 mL convention (estimate) |
| Pour tilts | 60 deg box, 45 deg jug, 3 s | chosen | |
| Cap off / seated | 2 cm / 5 mm | chosen | |
| Screwed on (v10) | thread engaged, phi <= 20 deg, pose <= 1.5 mm | derived / chosen | bottle.py breakaway_deg 20 (the seat window); drink_water SEAT_TOL_M 1.5 mm |
| Spill | 5 % -> 20 % | chosen | "little spilled" |
| Pour rate | 200 -> 600 deg/s | chosen | tipping over in ~1 s peaks ~190 deg/s |
| Grip / handle / steady shares | 90 % / 80 % / 70 % | chosen | |
| Jug impact | 40 -> 100 N | chosen | a 2 kg jug set down |
| Time band | 45 s full, 0 at 90 s | estimate / chosen | no timed study found |
| Bowl profile, cereal / milk particle volumes | catalog bowl; 1.5 mL bulk; 1/3.6 mL | derived / estimate | YCB bowl profile; corn flakes 0.12 g/mL (USDA 28 g/cup, V); drink_water's particle calibration |

## 6. Assumptions (= text.md readings 1-8)

Flap by a hand; bag opened = its top folded open >= 90 deg by a hand, closed = folded back <= 15 deg; about half = 40-60 %
of the bowl's volume from a hand-tilted pour; milk 80-250 mL; recapped = seated, no hand; spill <= 5 %; roles (right
opens / pours / turns the cap, left steadies / pours milk) are manner; hands home.

## 7-8. Lessons, fakes, feasibility

Reach first (all A / B); events gated on actions; 8 + 8 starts (the bowl moves); 13 fakes. pending_physics: nothing
from E3 on can be passed until the liner, the particles and the thread exist.

- **"A hand on" the flap / the bag top is read at a per-part force (2026-11-25; task v3).** Rule (c).
  - Old: the kit's body-touch default 0.5 N (chosen, unsourced). The flap's crease resists 0.02 N at its tuck edge, so
    a finger turning it steadily never carries 0.5 N (dev runs: 0.02-0.04 N; peak 0.22 N; E2 never fired).
  - New: PART_TOUCH_N = max(0.01, 0.5 x hinge friction / longest lever): flap 0.5 x 0.002 / 0.100 = 0.010 N, bag top
    0.5 x 0.002 / 0.085 = 0.0118 N. The factor 0.5 is chosen (no source). Hand links only; E2, E3, C4. Everything else
    stays at 0.5 N. The kit is unchanged.
  - Fakes `lids_lifted_lightly` (0.03 N: success), `lids_grazed` (0.005 N: no E2). Re-score of those dev runs: 3.17 -> 9.41,
    1.10 -> 9.61.

- **"Recapped" = screwed on (2026-12-04; task v10; rubric only, TIGHTENING).**
  - Hole (measured): E8 / X6 read only the cap's distance from its seat (<= 5 mm). A cap set on the neck and never turned rests on
    the thread start, h_free - h_seat = 3.47 mm up, so it passed. A dev run: the cap left on the neck unscrewed
    (thread never re-engaged, phi 180 deg) scored X6 6/6 (81.73). Precedent: wash_mug (a success item passing without the
    activity).
  - New: recapped = the old test AND extra/jug_cap_thread_engaged AND extra/jug_cap_thread_angle <= 20 deg (bottle.py
    breakaway_deg: the seat window where the thread friction rises to the seat torque; free = 180 deg) AND the cap's pose within
    1.5 mm of its seat (drink_water SEAT_TOL_M; a cross-check against a tampered logged angle). Reaching 20 deg from the thread
    start needs >= 160 deg of contact-driven turning (the thread coasts to a stop when nothing drives it).
  - Fakes: new `cap_placed_not_screwed` (100.00 under v9 -> 83.44: no E8 / E9, X6 0) and `cap_thread_tampered` (logged seated,
    cap on the table: no E8). The success fake logs the thread (unscrew 0 -> 180 deg, free, re-engage, screw to 1 deg).
  - Re-score (no re-simulation): the installed reference 88.84 -> 88.84 (thread re-engaged 88.4 s, final 2.5 deg; E8 84.2 ->
    106.7 s); a v8 run 86.18 -> 86.18 (final 1.7 deg); the dev run above 81.73 -> 75.73 (X6 0).
