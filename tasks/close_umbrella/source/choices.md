# close_umbrella choices (2026-12-10, v2: the umbrella built)

- **Canopy stand-in (premise).** The canopy is 8 rigid gores, one per rib, hinged about the rib with a
  weak spring (0.004 N m/rad) that stands them out radially; range +-95 deg. No cloth: open, the umbrella is a skeleton
  with fins; the gores do not collide with each other, the ribs or the shaft (laid over, they overlap instead of
  stacking). E4 / X3 / C3 then mean "the standing gores are laid over against the bundle by a hand" (r95 7.4 cm
  standing, 5.2 cm laid at the 3 deg closed rib angle); E7 needs them still laid with no hand, i.e. held by the strap.
  What is NOT modelled: taut cloth between open ribs, winding loose cloth. Alternative not taken: a k13d woven-cloth
  disc sewn to the ribs (cost and stability next to the body unknown; not attempted).
- **Start.** The open umbrella lies on the table at the front right as an open umbrella left to dry rests:
  the handle's foot on the table 8 cm from the front edge, two rib tips on the table beyond, the shaft ~45 deg up
  toward +y. Settles without drift (taskcheck objects rest).
- **Dimensions.** Shaft 0.58 m (0.52 m tried first: the closed runner sat 8 cm above the handle and the
  sliding hand ran into the holding hand), runner tube 57 mm, ribs 0.42 m, stretcher joint 0.17 m from each hinge, open 70 deg / closed 3
  deg, runner travel 0.2134 m (derived from the linkage; constants.runner_travel), handle 0.10 m x 28 mm, 0.31 kg.
  Estimates for a youth / small manual stick umbrella (retail class; no single product page verified).
  v1 planned 0.58 / 0.50 m (travel 0.25 m): its open canopy (0.95 m) does not clear the head and the table when a
  seated person holds it out. The strap is sewn 0.30 m down rib 2 (a lower rib of the lying / held umbrella) with a
  root range, and does not collide with the stretchers: with no canopy surface, a strap hanging inside the rib cage
  jammed the closing linkage (26 N in the standalone test).
- **Top catch and snap laws.** Catch: a one-way detent on the runner slide's own position, F = -8 N sin(pi
  q / 10 mm) on (0, 10 mm), plus 1 N dry friction (a detent runner, not a spring button). Snap: the object-internal
  connect umbrella_snap between the strap's male and female sites, engaged by SnapHook only when the halves are within
  5 mm AND bodies that are not the umbrella press the male or female link with >= 15 N (summed contact normal force);
  released above a 12 N pull for 20 ms. Class: breakaway / detent laws driven only by contact
  forces, parts staying connected; eq_active precedent: the bottle thread. Forces are estimates (v1 task.yaml).
- **Rubric.** Names and thresholds as v1 except: X3 full credit at r95 <= 5.4 cm (v1 3.5 cm), 0 at 6 cm,
  because rigid gores laid flat on a 3 deg bundle reach 5.2 cm at best (v1's 3.5 cm was for wound cloth). E4 unchanged
  (6 cm). The snap vertices come from constants (male_snap 15, female_snap 2), as v1 read them.
- **Air.** physics density / viscosity removed (no cloth in the scene).
- **What a body run showed.** The closing ribs sweep a ~0.47 m sphere about the notch: at the first
  hold pose they closed onto the head. Closed ribs (3 deg) cover the runner, so a hand on the runner fits only to ~10
  deg (E3 needs <= 15 deg: reached at 12-13 deg); the last degrees and E4 need a squeeze of the bundle from outside.
- **Strap length (superseded by the next item).** The first 0.20 m strap (snap span 0.16 m) cannot close over the
  laid rigid gores; a later 0.30 m / damping 1e-3 strap failed taskcheck objects rest (runner drift 3.14 mm) and was withdrawn.
- **Strap + fastener (2026-12-10; simulated in authoring rigs, no body).**
  SHIPPED: strap 0.30 m, 15 links, 0.006 kg, hinge damping 2e-4; the fastener's receiving zone 0.02-0.08 m from the root with
  7 closing positions 1 cm apart (builder params patch_len 0.06, patch_pitch 0.01, female_at 0.02; one object-internal connect
  per position, the same contact-driven law as the v2 snap: within 5 mm AND >= 15 N external press closes, > 12 N for 20 ms
  opens). Rubric: the snap distance is the fastening vertex's distance to the receiving zone's polyline (vertices 1-4), still
  <= 4 mm; with one closing position (the fakes) it is the old vertex distance. Measured: (a) rig A: a 0.5-3 N pull on the tip
  winds the strap 1.05 turn over half-standing gores (girth 0.29 m, r95 6.4 cm: a tip pull does NOT lay the gores; capstan
  friction keeps slack in the wrap); over gores laid by a test torque the male lands 44-80 mm from the root (girth 0.22-0.26 m,
  path dependent); (b) rig C (gores and strap loop PLACED, then a free presser ball): the fastener engages at 16.5 N / 23.7 N of
  press (first measurement of SnapHook), holds with every test force removed, the gores stay laid (r95 5.5-5.6 cm <= 6 cm),
  strap 1.1-1.2 turn; it carries 11.5 N (rising) at the 0.26 m position and 3.7-3.9 N (steady over 6 s) at the 0.28 m position:
  0.26 m is at the limit of the 12 N opening law, 0.27-0.28 m is the working range. So the end state E4 + E5 + E6 coexist.
  NOT shown: a hand (or any contact process) winding the strap and closing it: both test "fingers" (a follower force, a PD
  force on the tip; rig B) folded the chain back on itself or let it dive between the ribs. Rest: the 0.30 m strap falling from
  straight at t 0 rocked the lying umbrella (runner 3.1-6.8 mm); it now starts in its hanging rest shape (task.yaml strap_q0,
  builder param strap_q0; rig L), taskcheck objects rest + 16/16 starts PASS. Premise note: the ADL says "fasten its
  strap"; a multi-position fastener is a tolerance choice forced by the rigid-gore stand-in, not by the hand.

- **Gore stand-in: hinge friction instead of a stand-up spring (2026-12-10).** Builder defaults petal_k 0.004 ->
  0.0005 N m/rad, new petal_friction 0.002 N m (hinge frictionloss). Why: with the v2 spring every gore stood back up within
  ~0.3 s wherever no digit covered it; a one-hand wrap covers ~200 deg of the bundle (measured: 2-3 of 8 gores
  laid, r95 7.0-7.3 cm), so E4 could only ever hold under a closed strap, and the strap could not close before the gores were laid
  (rig A: a tip-led strap rides on half-standing gores). A cloth fold has no stand-up spring: it stays where it is pushed. Gravity
  on a gore (~0.0012 N m) is below the friction, so gores neither fall over nor rise by themselves; taskcheck exploits 18/18 and
  the do-nothing / collapse-only checks are unchanged (collapsed, unlaid gores still read r95 ~7 cm > 6 cm). Shown on the body
  (an official run): the L hand's wrap + a 100 deg orbit round the shaft lays 6 of 8 gores fully, r95 5.4 cm, E4 at ~38 s.
  This makes "wrapped" a state the hand produces and that persists without the strap (the strap then only secures it);
  the rig C fastener measurements were made with the old spring gores (harder case).

## v3 (2026-12-10): episode 45 s -> 70 s
- Change: task.yaml `episode.duration_s` 45 -> 70, version 2 -> 3. Nothing else in the scene or rubric changed.
- Why: the body's chain reaches E4 (canopy wrapped) at ~38 s; laying the umbrella down, winding the strap, fastening it and homing both hands need
  another ~25 s at the body's pace. 70 s is ~3x a person's ~23 s for the whole story (close ~5 s, wind the canopy ~5 s, strap + fasten ~8 s, set down
  ~5 s): an ESTIMATE, no timed data found (as for M3).
- NOT changed: M3's band (TIME_FULL 25 s / TIME_ZERO 50 s from E1 to E6) still scores a ~15 s person; a body that fastens at ~60 s scores 0 on M3 (4 points).
  Open: either accept that, or move the band to 35 / 70 s in a later version.
- Evidence: taskcheck; an official run (the baked chain, unchanged, E1-E4).
- Open (measured): E5-E7 are still NOT shown on the body. Laid on the table by the R hand, the gathered bundle rests as a
  flat fan (16 cm wide, 5.6 cm tall: the friction-held gores splay under the weight, r95 6.0 cm) with the strap crumpled beside its root, so a table roll
  does not wind the strap as rig E (a placed, round bundle) suggested.

## v4 (2026-12-10): the strap is sewn to the OUTSIDE of the canopy (outer edge of gore 2), not to the rib
- What: builder opt-in `strap_on: gore` (default `rib` = v3): the strap's root hinge sits on the outer edge of gore 2's middle plate at the same
  station (0.30 m down the rib), 1 mm outside it; `strap_root_range: [-4.6, -1.57]` rad keeps the first link on the outer / counter-clockwise
  side of its gore (it can fold back over the gore's outer face, it cannot fold through the gore or onto its inner face). New rest shape
  `strap_q0` (from an authoring rig; rig drift foot 1.96 / runner 3.99 mm, taskcheck rests PASS). Strap length, links, fastener, receiving
  zone (0.02-0.08 m from the root), snap law: unchanged. Also added, unused: `strap_k` (hinge stiffness, default 0).
- Why (measured): sewn on the rib the root is 24 mm from the axis; after the gather the laid gores (45-57 mm) covered the root and the
  receiving zone (12-35 mm from the axis): no hand could bring the tip within the 5 mm capture. A real umbrella's strap is sewn to the canopy
  cloth and lies on the outside of the closed bundle. With `gore` and the default root range the strap still draped over rib 1 from inside
  during the fast closing and was trapped under gore 2 (a test run); with the root range above, after the gather ALL 16 strap vertices hang free
  below gore 2's edge (test runs at 41.5 s: root at 35 mm from the axis, the rest straight down), all 8 gores laid.
- Effect on the reference: E1-E4 unchanged in kind, 50.17 (v3 49.93). E5-E7 still not done.
- Note: the gores are still rigid plates (canopy stand-in above), so "outside of the canopy" = the edge of one plate. Pulling the strap with ~10 N opens
  the ribs again (the 1-DOF linkage is only held by the runner's 1 N friction): a real umbrella's closed runner is held by the hand or a catch.
  Not changed here; a candidate env fix (a bottom catch on the runner).

## v5 (2026-12-12): episode 70 -> 90 s; the fastener's receiving zone starts at the strap's sewn end
- Episode 90 s (was 70). Why: seated, the strap is wound by rolling the umbrella in the R fist inside the L gather grip (a ratchet: R rolls
  ~70 deg, re-grips, L clamps during the return); 6 strokes x ~5.2 s after the gather (E4 ~38.7 s) give ~0.8 turn at ~70 s, then L moves onto the
  wound strap (E5 ~76 s) and R lays the umbrella down (~85-89 s). 70 s ends mid-wind. ~4x a person's ~23 s (estimate); M3 still scores a person's pace.
- Receiving zone from the root: task params female_at 0.0 + female_root true (builder opt-in `female_root`, default False = the old clamp to
  vertex >= 1; no other task uses it). The zone is now 0.00-0.06 m along the strap (was 0.02-0.08). Why: wound ~1 turn round the gathered
  bundle the tip ends right over the root (a test run at 77 s: tip 15 mm radially outside the root, 21 mm from the old zone; an official run: 11.8 mm
  from the new zone). On real umbrellas the mating half of the snap sits at the strap's sewn end / on the canopy seam. Snap force, capture
  (5 mm) and the rubric are unchanged.
- Effect on the reference: 59.10 E1-E5 (was 50.17 E1-E4). E6 (snap) NOT reached: closest tip-to-zone 10-12 mm vs the 5 mm capture.

## v6 (2026-12-12): snap closing force 15 -> 10 N; episode 90 -> 96 s
- Change: task.yaml umbrella params snap_close_N 10.0 (builder default 15.0, unchanged for every other task); duration_s 96. Capture 5 mm,
  opening force 12 N, receiving zone, strap and rubric unchanged.
- Why: with the tip routed onto the root (L wrap with fingertips at the tip, +50 deg orbit while R counter-rolls 30 deg) the seated hand's thumb
  reaches 8-11 N on the snap (12 press variants); a sew-on press stud on an umbrella strap closes under a light thumb
  press (estimate; 15 N was also an estimate). The press and the set-down after it need ~6 s past 90 s (E7 at 91.2 s).
- Rejected: a 0.32 m strap (16 links; the tuned wind drops to 0.52-0.59 turn, E5 lost: 47.92).
- Effect on the reference: 77.76 E1-E7 (was 59.10 E1-E5). Snap engages at 10.2 N (marginal: tuned to the official start).
- Condition (2026-12-12): the 10 N is NOT sourced (no offline source for a sew-on press stud's closing force found); it stays labelled an
  estimate in text.md items 6 and 10 and must not go lower. text.md Motion now says the snap is pressed by the thumb pressing the strap onto the
  bundle (was "between thumb and finger"; the reference presses with the L thumb against the wound strap, C2 pinch scores 0 honestly).

## v7 (2026-12-13): the strap is sewn on gore 7 instead of gore 2
- Change: task.yaml umbrella params strap_rib 7 (builder default 2, unchanged for every other task) and strap_q0 = the strap's settled hang from
  that gore ([-4.6, -1.641, -0.1, -0.056, -0.04, -0.025, -0.017, -0.012, -0.009, -0.007, -0.004, 0.002, 0.01, 0.003, -0.035]). Strap length,
  links, receiving zone, snap forces (10 N close / 12 N open, 5 mm capture), canopy and rubric unchanged. Premise unchanged (close the umbrella,
  wrap the canopy and the strap, snap it, set it down).
- Why: a real umbrella's strap is sewn on one gore; which gore is a manufacturing detail. On gore 2 the strap's root sits body-low and the
  0.75 turn has to pass front -> top, where the seated left hand cannot reach (a gate probe: the right-hand roll that would wind it is
  ROM-blocked at pron -50); the v6 reference therefore wound it by a chaotic in-air ratchet (~6 roll re-grips). On gore 7 the strap hangs
  straight below the bundle and ONE left-hand carry (pinch the strap, carry it under, past the body side and over the top) winds 1.03 turns.
  The snap is then pressed by the left hand's own wrap: fingertip on the snap, the thumb opposing across the bundle, R holding still.
- Rejected: R rolls the umbrella with L feeding the strap (gore 2: ROM-blocked); point presses after an R roll (the strap unwinds by itself
  within ~1 s after the roll; a fingertip press reaches 2.7 N because the umbrella yields in the R fist).
- Effect on the reference: E1-E7 77.25 in development (v6 reference 77.76 E1-E7 via the ratchet).

## v9 (2026-12-14): the hook-and-loop tab ACTIVE, opening force 30 N (estimate)
- What: task.yaml v9 turns on the builder's opt-in `fastener: velcro` (built and reviewed as a v8 opt-in) with snap_capture 0.010 m,
  snap_close_N 2.5 N (engage press, 50 ms debounce), snap_open_N 30 N (was 10 N in the v8 draft). Rubric unchanged (v8 already reads the engaged flag
  and C2's velcro reading). Premise unchanged (close, wrap, fasten the strap, set down).
- Why 30 N: the velcro weld's translational force reaches 10-12.4 N while the hand drags the engaged tip and 18.4 N when the left hand opens
  (a pull rig); 10 N opened the tab in a way a real tab would not in shear. Source (labelled estimate): 3M hook-and-loop TDS (e.g. SJ3533N
  loop: ~22 lb/in2 = ~15 N/cm2 overlap shear, ~2.2 lb/in = ~3.9 N/cm 90-deg peel; "typical, not for specification"): a ~2 x 2 cm tab ~60 N shear,
  ~8 N peel. 30 N = half the shear figure (sew-on tape, partial engagement). The model cannot split peel from shear: a real tab peeled off-axis by
  8-18 N would open (caveat).
- Effect: installed reference 77.25 (v8 snap) -> 82.15 E1-E7 (two official runs). Knife-edges (caveats): the tab engages only during the
  left-hand orbit's drag at P_ORB -44 (-40 / -42 / -45 / -47 do not fasten, or lose E7) and E7's wrap holds
  at canopy r95 60 mm (limit 60) only ~80-86 s. Two review blockers remain open (right-arm and left-wrist postures near their joint-range limits).
- Rejected: fingertip servo / relax-slide / axial-orbit presses.
