# yogurt_spoon: feasibility (2026-11-15; pending_physics)

## 1. Reach (source/reach.yaml)

| contact | side | kind | class |
|---|---|---|---|
| hold_cup | L | power | B |
| pinch_tab | R | pinch | A |
| take_spoon | R | pinch | A |
| scoop | R | pinch | A |
| hold_level | R | pinch | A |

All class A / B (reach.classify; re-run by taskcheck).

## 2. Why pending_physics (the gap)

- **The lid.** "Peel the foil lid off by its tab ... lid fully removed" needs a heat seal that peels (7 N / 15 mm: US
  10,894,648 B2 worked example) and then a free ~0.4 g foil. An M2 peel chain (the reusable law)
  peels the strips back but keeps the last hinge on the rim, so the lid is never removed; a rig also found
  the chain opens at the far rim first unless each distal onset >= tab force x lever. Full removal needs
  adhesion on a film (R1; an audit patch was not adopted) and the light free part (a light-part check: OK only at d >= 0.999 as
  a 1 mm card; light parts stay pending).
- **The yogurt** is a viscoplastic paste: not a supported material (spread_jam is pending_physics for the same
  reason); a particle layer over a rigid bed (an earlier sketch) would be a granular stand-in, and the catalog spoon's bowl
  is a SOLID ellipsoid, so a concave spoon builder is also needed.
Today: the sealed full cup is ONE rigid body (catalog.d/A31.yaml yogurt_cup_sealed_rigid, 67 x 65 mm, 156 g); fake
`sealed_today` (7.4 points: only the spoon is taken).

Planned physics (task.yaml pending_objects): the lid as the object `lid` (frame at its centre, +x toward the tab), the
yogurt as log particles, the cup as a hollow shell with the same frame. The rubric reads only these, the spoon's pose
and contacts, so it runs on that scene unchanged.

## 3. Light-part check

The lid (0.4 g) is the light part (above). The spoon (30 g) and the cup (156 g) are not light: C5 uses the grip / load
ratio band on the spoon.

## 4. Sources

Cup size and mass: estimates (catalog.d/A31.yaml). Spoon: the catalog (dinner_spoon, 30 g). Seal peel strength: US
10,894,648 B2 (V-cit). No sourced spoonful mass or level tolerance was used: SCOOP_FRAC and LEVEL_DEG are
chosen (rubric.md s.5).

## 5. Items nobody has passed yet

All (no policy, and nothing can be peeled or scooped on today's scene).

## Rig 1 (2026-11-21): NOT done; builder drafted, lid numerically unstable

Builder hoigenbench/sim/objects/e6_yogurt.py (`e6_yogurt_cup`: hollow cup, 150 g yogurt as 286 frictional spheres,
6-strip foil lid on per-strip R1 adhesion seals with a root living hinge; `e6_concave_spoon`). Rig
ys_rig (contact pinch on the tab, capped PD wrenches on cup and spoon). No valid
run: the 0.06 g strips carrying 8-19 N of seal are unstable at reset with the particles. task.yaml is unchanged (L0
scene).

## Rig 2 (2026-11-21): NOT done; lid stable and peels from the tab, lay-back and scoop not yet shown
- Cause of rig 1's reset explosion found: MuJoCo 4.0.1 pushes on contacts with dist < margin and keeps margin..margin+gap
  inactive (3.x used margin - gap). The seal patches had margin = gap = 1 mm, so every patch sat "1 mm deep" at reset
  (20 N kick on the root crease even with the seals at 0). Fixed in e6_yogurt.py: margin 0, gap 1 mm (adhesion still
  acts over the 1 mm band; checked on a test sphere), LidLog's sealed test now uses margin + gap.
- Numerics: crease armature 1e-4 (object property on the lid's own joints); 6 g cup + 286 particles + seals still
  goes unstable under CG once the cup is pulled. Working set: a rigid yogurt bed below bed_z (part of the cup body,
  same bulk density; bed_z 0.034 = 126 particles of 0.52 g, 150 g total kept) + physics solver Newton (CG explodes at
  reset with the bed; Newton stable, ~0.02 s/step). A draft scene was used
  (task.yaml is back at its L0 state).
- Rig ys_rig (contact-only lid: thumb + index pads on capped servos; cup on a
  capped PD wrench pressing 10 N, per-axis gains; spoon on a capped PD wrench). Runs ys_t*:
  ys_t10: the seals release strip by strip from the tab, 4.0-6.0 s, pull 1.7-11.4 N while sealed (14 N peak at the tab
  strip; sourced 7 N / 15 mm gives 3.8-8.4 N per strip at 90 deg, a 10-17 N initiation peak at the tab region),
  cup 0.8-2.6 mm, all 126 particles in the cup. Blockers: (1) after the last seal the laid-back chain locks on the
  creases' -0.35 rad limit, the hand pulls 21 N and the release drags the lid (spill); range -3.0 lost the pinch
  (ys_t11); (2) the scoop collects 0-3 particles: the 62 x 40 mm bowl nearly spans the 67 mm mouth, a level bowl
  below the rim hits the flange with its neck, so the dig must be tilted (35 deg) and the tilted dish keeps nothing.
- Rubric impact if this model is adopted: the v2 lid rule (lid peeled fully back, hinged) as drafted in rig 1;
  plus the spoonful by mass (count x mass_each >= 7.5 g), since a bed makes the particle share differ from the yogurt
  share. Not proposed yet (no rig evidence).

## Rig 3 (2026-11-21): lid peeled off and laid back by contact; the scoop NOT shown
Scene used: rig 2's draft (cup {bed_z: 0.034}, solver Newton). task.yaml
is back at L0 because the scoop is not shown. Rig ys_rig (defaults now rot=1 lay=1).
- **Lay-back + release solved (run lay_c).** The pinch now rolls with the tab (rot=1: a y hinge on the pinch
  carrier, servo capped at 0.3 N m, as a wrist roll). The peel path stops once the root seal is off. The pinch then follows
  an arc about the root crease, planned from the scene constants: radius 60.5 -> 66 mm, angle 76 -> 140 deg, roll 0 -> 120 deg,
  2.5 s. Then the pads open and slide out along the tab's width. Results:
  - all 6 seals released by contact (4.0-6.2 s), lid force 0 (no qfrc / xfrc on the lid);
  - pinch pull: max 15.7 N during the peel and 6.6 N during the lay-back (10 ms mean); raw one-step spikes reach 46.7 N
    when a seal lets go;
  - release pull 0.28 N. The lid stays folded back on its own (root crease 126 deg, lid speed 0.1 mm/s); no strip centre
    is over the opening; the tab frame is 97 mm from the rim centre;
  - cup moved 1.8 mm, cup hand <= 26.6 N, 126 of 126 particles still in the cup;
  - caveat: one middle crease rests on its -0.35 rad limit (s3 -20 deg).
  - lay_a (radius 72 mm, roll 100 deg) also works (release 9 N). lay_b (76 mm, 80 deg) stretched the chain: the
    release pulled 23.6 N and the lid dropped to hanging. The old fixed pinch (ys_t10) locked because the tab could
    not turn in the pinch.
- **Scoop NOT shown (dev runs: seals off and lid hung outside before t 0, `nolid=1`, never evidence).**
  - Geometry, cup frame: a dinner-spoon bowl at pitch p (bowl end down) with its centre at x = c clears the flange with
    its neck only if z_centre >= 65 + 6 cos p - (35.5 - c) tan p mm. So a LEVEL bowl must be above the rim. The surface
    is about 56 mm (9 mm headspace), so every scoop leaves the yogurt tilted 15-25 deg.
  - The frictional 8 mm particles (no cohesion) then roll out. sc_v1, sc_b1 and sc_a2 / sc_b2 had 5-8 particles in the
    bowl footprint while tilted in the cup, and 0-1 once level above the rim. sc_r4a (8 N cap) also jammed: the bowl
    traps particles against the rigid bed.
  - The bowl also never gets deep. Every run held the bowl centre only 2-7 mm below the rim (about 4 mm into a layer
    whose surface is at 56 mm), against 10-14 mm commanded. The jammed 3-particle layer on the rigid bed pushes back
    10-12 N, so the spoon's PD (1500 N/m, caps 20 N / 1.5 N m in sc_b1 and sc_c1) lags 7-9 mm and its pitch drops
    5-8 deg. The neck then touches the flange (sc_c1 is a slow drag up the far wall: 8 in the footprint, then 0).
  - A paste-like particle friction (0.7, rolling 2 mm: sc_a2, sc_b2) jams the dig: the bowl stops 2-3 mm below the rim.
  - Finer particles (3 mm, 299 in the layer: sc_r3a) run at 0.53 s per step under Newton, 25x slower. That is not
    viable for an L3 run.
  - The spoonful needs >= 7.5 g by mass (15 particles of 0.52 g, draft v2 spoonful rule). The level dish holds about
    13 in one layer.
- Ways forward:
  1. cohesion on the yogurt particles: the same question as for spread_jam;
  2. a teaspoon (a utensil change; yogurt is usually eaten with one). Its shorter bowl lets the bowl sit about
     10 mm deeper before the neck meets the flange;
  3. less headspace (fill_z): needs a source for single-serve fill levels.

## Rig 4 (2026-11-21): yogurt cohesion built and audit-allowed (rule 3p); the scoop still NOT shown
- **Cohesion (audit rule 3p).** `e6_yogurt_cup` takes an opt-in `adhesion: {mode: selective, cohesion,
  surface, gap, shrink, refs}`: e6_jam's variant B, i.e. two jointless invisible condim-1 child spheres per particle (r - 0.5 mm, margin 0,
  band 0.5 mm) with constant-bias adhesion actuators; `cohesion` meets only other particles and the rigid bed (bed
  conaffinity bit 256), `surface` meets only contype-bit-16 geoms (spoon, cup PP, foil), never skin. With adhesion on,
  the particles are named `yogurt_pNNN` (rule 3p matches <entity>_pNNN). Default build identical to the previous file
  (identity check).
- **Source.** [V, abstract] Yoon W.B. 2009, Food Eng. Prog. 13(1):70-73, stirred yogurt, vane: 34.2 -> 11.9 Pa over
  12-38 C (10-17.6 Pa over pre-shear; ~12.5 Pa above 22 C). Chosen 34.2 Pa (12 C, the coldest measured; a cup from the
  fridge is 4-10 C). Conversion [C, rule 3p (e)]: F = tau_y pi r^2 = 1.72 mN = 0.33 x the particle's weight
  (0.524 g); surface = 2 x cohesion = 3.44 mN [C: yogurt fails cohesively and leaves a film on the spoon].
- **Audit** on the env (body + draft scene + adhesion): the 252 fill actuators are ALLOWED under 3p.
  The lid seals' declared strength was unrounded against the compiled 6-digit value, which was a violation. That is now
  fixed in e6_yogurt.py (`float(f(s))`), and the re-audit is OK with 258/258 allowed (6 seals + 252 fill).
- **Scoop runs** (DEV nolid mode, never evidence; runs d*): the rig gained `TY` (scene yaml), `tau`/`ksurf`
  (cohesion), `tilt`/`T_tilt` (the cup hand tilts the cup toward the spoon about its base edge), `tsp` (DEV teaspoon:
  the catalog spoon scaled 0.78 in x/y = 152 mm, catalog source). Results (count = particles in the bowl footprint; 15
  are needed for 7.5 g):
  - d1 (dinner, cohesion, tilt 15 / 20): <= 9 in the cup, 2 / 3 held level above the rim.
  - d2 (inter-particle friction 0.05, tilt 0 / 15): <= 10 in the cup, 0 / 3 held.
  - d3 (teaspoon, tilt 15, cohesion vs none): identical, <= 1 (the path was too shallow).
  - d4 (wr 400, deeper paths): dinner <= 9, teaspoon <= 4 in the cup, 0 held.
  - The cup tilt itself works: 126/126 stay in the cup with the teaspoon, 122-124 with the dinner spoon (some are
    flicked out); cup hand <= 17 N.
- **Why it fails (the blocker now).** The bowl cannot sweep through the pile. The 8 mm spheres jam between the bowl, the
  rigid bed (bed_z 34 mm; the pile is about 2.5 particles deep, centres 38-56 mm) and the wall:
  - resistance 12-20 N (real yogurt at 34 Pa: tau_y x bowl area ~0.1 N);
  - the spoon's pitch lags the command by 15-20 deg at the 1.5 N m cap;
  - the bowl stalls 6-10 mm below the rim.
  Low friction (0.05) does not clear the jam, so it is geometric. Cohesion changes nothing, because no particle gets
  into the dish to be held. The neck clearance (z_c >= 65 + 6 cos p - (35.5 - c) tan p mm) plus the bed under the tip
  force a tip-down entry. A teaspoon lowers the clearance but not the jam, so no teaspoon change was proposed.
- **Ways forward.**
  - (a) Finer particles and a lower or no rigid bed, so the bowl displaces a deeper, more fluid pile (about 2.5x the
    bodies; time it first).
  - (b) A computed spoonful (plant state from the bowl's submerged volume, like the accepted bath level and the
    spread_jam film idea). That needs a design decision.
  - (c) Keep the cup tilt (natural; the rig shows it). Any path should keep the bowl within about 10 deg of world level
    during the exit.

## Rig 5, task v2 (2026-11-21): computed spoonful; scoop + level hold shown; lid re-run on the new scene
- **Scene switched** (task.yaml): cup = `k8_yogurt_cup`
  (hoigenbench/sim/objects/k8_paste.py: e6_yogurt's cup, lid, R1 seal, LidLog reused; the yogurt = SpoonfulHook, a computed
  volume, no contact, no force), spoon = `e6_concave_spoon`, physics Newton / 300 / noslip 10. Model, sources and limits:
  k8_paste.py (the computed spoonful). Static law table (level cavity
  9.75 mL = 10.1 g; with a full heap 21.3 mL; a full cavity keeps 9.75 mL to 15 deg pitch, 8.5 at 25, 6.5 at 30, 0 at 90).
- **Scoop rig** (task's cup + spoon via rigkit, hooks as in the env; stand-in hand =
  the spread_jam rig's pad pinch on the spoon's handle, 6 N, carrier with yaw/pitch/roll; the spoon settles 5.3 deg tip-up in the
  soft pinch, compensated by `dp`; lid preset to lay_k8_n5's creases; the cup free). Path from a clearance scan
  (the neck must clear the +x flange: a 62 mm bowl gets fully under the 51.4 mm surface only at >= ~48 deg pitch in the far
  half): above the cup -> dig at 50 deg to the bowl centre (-7, 31) mm (cup frame) -> scoop up while flattening (47 -> 18 deg
  between z 38 and 64 mm) -> level 25 mm above the rim -> hold 2 s. ~0.6 ms/step.
  - **f_all**: 21.1 mL lifted, 7.8 mL ran back into the cup during the tilted exit, 13.75 g in the dish at level, held 2 s
    level (tilt 0) 22.7-25 mm above the rim (2.8 s of frames with >= 7.5 g, tilt <= 20, >= 10 mm above the rim, pinch on);
    spoon-cup contact <= 3.8 N, cup moved 0.18 mm, pinch slip <= 3.9 mm, balance 0.
  - **negatives**: f_nodip (same path 45 mm higher) 0; f_handle (handle end to 29 mm deep) 0; f_upside (bowl face down,
    1728 samples under) 0; f_noscoop (straight in / out at the 50-deg dig pitch, then level) 3.9 g max -> 1.6 g at level
    (< 7.5); f_dump (the held 13.75 g tipped 75 deg tip-up) -> 0.48 g (12.8 mL lost; the pinch slips in this fast tip).
- **Lid on the new scene** (rig 3's rig guarded for no particles, plus
  `npeel`): with rig 3's lay_c settings (npeel 4) the root seal held and the chain folded at crease s4 (2 strips over the
  opening): run lay_k8, NOT ok. npeel=5 (one more way point over the far rim before the arc, planned from the scene):
  run lay_k8_n5: all 6 seals released by pinch contact, lid force 0, root crease 157.5 deg, 0 strips over the
  opening, tab frame 96.8 mm from the rim centre, release pull 0.41 N, lid still (0.3 mm/s); pinch pull 18.9 N (10 ms mean;
  41 N raw spike as a seal lets go), cup hand <= 25 N, cup moved 1.9 mm.
- **taskcheck --write-rest --starts: READY**: audit OK (adhesion 6, hook 2
  allowed), objects rest, 16/16 starts, reach hold_cup B / pinch_tab A / take_spoon A / scoop A / hold_level A. The success /
  exploit fakes still use particles (pass on fakes only); real runs need the v2 spoonful rule
  and the v2 lid rule (source/rubric.md section 9).
- **For an L3 reference:** the body must dig at ~50 deg spoon pitch with the bowl in the far half (the neck clears the
  near flange only then) and flatten to <= ~20 deg while the dish leaves the yogurt (z 52 -> 64 mm), then level; the left
  hand may hold the cup (not needed for the scoop: the yogurt pushes nothing).
