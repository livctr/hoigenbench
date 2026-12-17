# hang_wet_shirt: feasibility (2026-11-14)

Status **pending_physics**: (1) the wet T-shirt is MuJoCo 4.0.1 flex cloth (cloth-asset notes A-TSHIRT, wet 190 g);
(2) standing body (ADL-069 seated_variant "no"). The airer (`drying_airer`, hoigenbench/sim/objects/a3_rack.py,
2026-11-14) is rigid and builds on 3.14; it replaced the first counter-top folding rack after review (that frame
lay inside the standing body when folded towards the person, or 0.60 m in at the counter's back edge in the fakes).

## 1. Reach (standing; the standing check's envelope: shoulders at (+-0.158, -0.207, 1.385), arm ~0.52 m shoulder-to-wrist, arm-only
counter reaches to ~0.25 m ahead of the edge, trunk to 0.35 m; feet at (0, -0.30))
- Shirt on the counter at (-0.25, 0.25, 0.91): 0.50 m from the left shoulder, 0.47 m below it: arm-only with a small
  bend (the standing counter reach at 0.25 m in) (estimate from the standing check's numbers; standing reach is not classified by taskcheck).
- The folded wing's top end (front rail) at (0.16, 0.05, 1.45): 0.26 m from the right shoulder, slightly above it:
  arm-only.
- The descent: the top end follows a 0.45 m arc about the hinge (0.20, *, 1.00) to (0.65, 0.05, 1.00): at its far end
  0.56 m from the right shoulder (a short step of the arm; the hand may let go after ~45 deg, the wing comes down on
  its own beyond ~13 deg past vertical: rig below).
- Draping over the inner rung (x 0.31, y 0.05-0.55, z 1.00 when open): the rung's front half within 0.45 m of the
  right shoulder: arm-only. The shirt then hangs from 1.00 m: 0.37 m per side, its hem ~0.63 m above the floor (free).
- Forces: tipping the folded wing over needs ~2 N at its top end (rig); guiding it down, <= the wing's weight (6 N):
  inside the standing check's <= 20 N net fore-aft without a lean.
- The floor-standing folding rack of the ADL is out: spreading its legs needs hands at < 0.5 m (standing check: lowest hand
  ~0.51-0.55 m with a hip + knee bend no skill does yet) -> adaptation 1.

## 2. Mechanism rig (an authoring rig; standalone 3.14, body solver)
Folded it rests on its lower stop (-5.0 deg after 2 s); 1.98 N at the top end tips it past vertical; hinge friction
(0.3 N m, estimate) then holds it near vertical (4.8 deg after 1 s; gravity torque 1.3 N m x sin q exceeds the friction
past ~13 deg); released at 20 deg it comes down onto its open stop in 0.96 s, the top end arriving at 0.86 m/s (a
person guides it down); open, it stays at 90.0 deg under gravity, under a 10 N downward
load at the outer rung and a 3 N upward push. No latch: the stop and gravity keep it open (text.md adaptation 1).

## 3. Physics notes
- Jersey stretches ~21 % at 500 gf/cm (derived from Ramaiah et al., KES Table 3): the inextensible model is stiffer
  than a real T-shirt; draping over a 12.7 mm rung needs no stretch, so the outcome is unaffected.
- Wet: mass 1.5x dry (EU spin class B 45-54 % retained water, Reg. 1061/2010, V); wet fabric on skin 0.88-0.95
  (Gerhardt 2008, V) - the sim's skin friction 1.0 applies anyway (max rule).
- Cloth on a 12.7 mm wooden rung: friction 0.3 (chosen); the draped shirt must not slide off at even drops.

## 4. Items no body has passed yet
All.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 of an authoring cloth screen, in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Core rig (ws0): a 0.50 x 0.72 m, 190 g stand-in sheet draped over a 12.7 mm CYLINDER rung, kicked 0.1 m/s, gamma 1/s. It stays draped, the ends hang 0.347 / 0.338 m, and v60 is 0.0195 m/s (rule 0.02). 2.5 ms/step.
- **Result: core PASS, but the task stays pending_physics.** Gaps: no cloth_tshirt builder; the a3_rack airer's rungs are capsules (r 6.35 mm) and would drop the shirt (F1), so they must become cylinders, which changes the scene.


## Conversion to draft (2026-11-15, MuJoCo 4.0.1, standard solver, no glue)

- **Shirt.** A real flex STAND-IN: a flat 0.52 x 0.72 m sheet with the wet shirt's mass (190 g), `a32_cloth` (base
  a4_cloth, 18 x 25 grid = the fakes' grid, k = ix * 25 + iy), vertex damping gamma = 1/s. Cloth-cloth
  contact is off: nothing is scored on layers. Physics: standard air, CG 300, noslip 10. No cloth_tshirt builder
  exists (text.md adaptation 3).
- **Start.** Spread flat on the counter, its top edge (the shoulders) toward the person. The sheet is longer than the
  counter is deep, so the shoulders hang ~9 cm over the front edge, at x -0.46 / +0.06 (text.md adaptation 2). A
  crumpled start needs self-contact plus an offline-settled state, and a pinch on a heap needs a ~0.75 cm mesh.
  `episode.init_settle_s: 8` lets the overhang settle: 0.68 m/s at 0.7 s, 0.05 m/s at 4.2 s.
- **Rungs.** The drying_airer's rungs are now cylinders, with the same end points (a3_rack.py; its only user is this
  task).
- **Perturbation.** perturbation.yaml now names `object: shirt`. Without it the kit moved the first object, the rack,
  which the protocol says never moves. crumple_seed is unused.
- **Null run** (after the settle): every vertex drifts <= 0.5 mm over 3.5 s, max speed <= 7 mm/s. Shirt-counter
  contact 1.92 N (m g = 1.86 N); it touches nothing else.
- **Cost.** 40 ms/step at rest, with 2,304 contacts: a flat 450-vertex sheet on a box makes many flex-element
  contacts. A 45 s episode is ~15 min of wall time, plus the 8 s settle (~3 min, cached).
- **Fakes.** Still the synthetic ClothLog, but now on the real rest log's start shape and constants (shirt, rack,
  table). The rubric reads `size` when `rest_size` is absent (a4_cloth). Hand assignment is mirrored, so the right
  hand takes the right-hand shoulder corner.
- **taskcheck --write-rest --starts:** READY. Success 100, 9/9 exploits, 16/16 starts rest, 13 tests.
- **Still open** (not rigged): taking the shoulder corners on a 3 cm grid, the shake-out, and the drape by hand. Only
  the static drape on a cylinder rung is shown (the cloth screen's ws0). Standing reach is unclassified: there is no reach.yaml.

## Reach and drape rigs (2026-11-16, MuJoCo 4.0.1, the task's physics block, no body, no glue)

Files:
- source/reach.yaml (new: the contacts the text implies, with world points);
- a reach script with the standing ReachChecker (not released);
- a drape rig, runs d0-d6 (not released).

The sheet, the counter and the drying_airer are built by the task's own builders and params. The rack is set open on
its stop: the unfold is a separate rigid interaction, rigged in section 2. The hands are two rig-only pad pinches (skin
CYLINDER pads, 8 N, each on an x / y / z carrier plus a yaw hinge).

### Reach: the drape over a rung is out of reach from the task's stance
- **The check.** The standing ReachChecker, feet (0, -0.30) as task.yaml. The 'point' is the wrist, tested at the
  contact and 8 cm back toward the shoulder. The checker runs without its stock counter, which is 1.2 m wide and would
  cover the rack, so the task's counter keep-out is not modelled.
- **Reached:**
  - the wing's top rung to unfold it, closed and at 45 deg (arm);
  - both shoulder-corner pinches at the counter's front edge (R by the arm at wrist-8; L by the trunk at wrist-8);
  - the sheet held up and shaken in front of the chest, hands 0.52 m apart (arm).
- **Not reached:**
  - The wing's end on its stop (0.64, 0.08, 1.0). It is optional: the wing settles onto its stop by gravity.
  - **Every drape point.**
    - The held edge along rung 1 above it, near / far hand at y 0.08 / 0.52: off by 33-163 mm even with the trunk.
    - The same edge lowered on the far side to the hem's level, z 0.67: off by 372-458 mm.
    - On the nearest rung (rung 0, x 0.31), with the edge over the rung's near part only (y 0.06-0.42, the shortest
      span that meets FLAT_MIN 0.7 x 0.52 m) and released at z 0.75: only the far hand above the rung is reached
      (trunk, wrist-8). Lowered, it is off by 216-308 mm.
- **Why.** The rungs run along y, away from the person (y 0.05-0.55), at z 1.0 and x 0.31-0.64. The rubric needs
  ≥ 0.36 m of the sheet along a rung, and an even drop needs the held edge lowered on the far side.
- **Gap for L1.** X4 (success: "hangs evenly, flat") needs E6 / E7, whose drape is not reachable. A scene change is
  needed before any rig of the drape can count.
- **Suggestions:**
  - Turn the rack 90 deg, so that the rungs run along x across the person's front, the hinge along x and the wing
    opening away from the person.
  - Or bring it to the person's right side at the rack's near end (y ~ -0.1), with the wing opening toward +x.
  - Then re-run this reach file (its points are written for the present placement) and taskcheck --starts.

### Rig: pick-up, shake-out and drape (NOT passing)
- **d0-d4: pick-up from the counter.** The pinches close on the two shoulder corners where they hang over the front
  edge (pads 2.4-5 cm, 4-8 N), then lift. Every run loses at least one corner within 1.9-5 s:
  - Dragging the sheet over the counter's box edge (friction 1.0, the counter's) needs ~9 N per pair, and the
    corner's one 3 cm cell slips out of the pads.
  - One run shows a 4 m/s snap as the sheet leaves the edge.
  - Best d4: both pinches hold 55 % of the held time; the right one slips 0.57 m.
  - The flat sheet costs 14-46 ms/step (2,300 contacts) while it lies on the counter.
- **d5, d6: the counter skipped** (the same sheet built hanging from its shoulder edge, held by the two pinches).
  - Shake-out (d6: 3 cycles of ±6 cm at 2 Hz): **held**. Both pinches stay at 16 N, the pinched corners do not slip
    (3.3 cm from the pad centre throughout), and the rubric's E5 'opened' holds: vertical extent 0.72 m = L, off the
    counter.
  - The carry to the rung: lost. Turning the held edge to run along the rung while carrying it ~0.8 m in 3 s loses
    the right corner (slip 0.3-0.7 m at 2.8-5.2 s). The sheet ends on one side of the rung (side mass 93-96 % / 0 %),
    partly on the counter.
- **Status of the interactions.**
  - Success-gating, not rigged: the drape and the hang-evenly (unreachable as placed, and the pinch carry fails).
  - Not success-gating (E5 / X2), rigged in the air: the shake-out. Its rubric fake 'no_shake' loses only X2.
  - Not rigged: the pick-up off the counter (E4, which gates E6).

## Layout scoping (2026-11-21, current body v4, the standing ReachChecker, no sim of the cloth)

A reach script (wrist at the contact and 8 cm back toward the shoulder, as the 2026-11-16 check;
feet (0, -0.30), no counter in the checker).
- **Candidate layout:** the airer TURNED so that its rungs run along x across the person's front, the wing opening
  TOWARD the person (yaw -90), hinge at (0.20, 0.40, 1.00): rungs 1-3 at y 0.29 / 0.18 / 0.07 / -0.04; the frame's
  feet then run y 0.02..0.62 (clear of the toes at y ~ -0.05). The counter (today x -0.54..0.14, y 0..0.61) must move
  left by >= 0.18 m (the left post sits at x -0.08) or the rack must move right.
- **Reached (trunk, wrist8):** the closed wing's top rung (0.28, 0.36, 1.43); the wing at 45 deg (arm); both hands
  holding the shoulder edge 5 cm above rung 1 or 2 (x 0.02 / 0.38, z 1.05; arm or trunk).
- **NOT reached: the even drape's release.** EVEN_MIN 0.70 needs the shorter side's drop >= 0.30 m of the 0.72 m
  shirt, so the held edge must come down to ~rung z - 0.30 = 0.70-0.72 on one side. On the near side of rungs 1-3 at
  pinch z 0.72 the wrist is 55-100 mm out of reach (trunk; arm 94-158 mm). Pinch z 0.84 is reached (rung 2, trunk,
  wrist8 0.3-1.1 mm) and 0.90 by the arm (R).
- **So the drape needs either:** (a) a low reach while both hands hold the edge (the library's LowReach squat / hip
  hinge, feet planted, balance v2: hoigenbench/skills/standing.py; it claims both arms but drives one palm target, so
  a two-hand variant is an opt-in) with the real 1.0 m airer; or (b) a taller rack (a rung at >= ~1.14 m: pinch 0.84 +
  0.30 drop), a scene change that needs a sourced rack height. Recommendation: (a) first (keeps the real airer), the
  rack turned and the counter moved left as above, documented as an ADL layout adaptation; then the pick-up rig with
  c7b_cloth refine corners and the disc pinch.
- **Builder:** a3_rack.py ignores yaw (its frame body has no quat; the hinge constants are world y). A turned airer
  needs an opt-in quat or a new builder; the rubric's rack_open() assumes the hinge axis is +y
  (rubric.py line 96: z_open = (sin q, 0, cos q)), so the rubric would rotate z_open by the rack's yaw (a rubric change, no threshold
  change).

## Drape rig attempt (2026-11-21, MuJoCo 4.0.1, no body, no glue): BLOCKED by a cloth-rung contact gap

Rig hws_drape_rig.py (an authoring rig, not released): the task's shirt params through
c7b_cloth (refine at the two shoulders, 1.5 cm cells), drying_airer_turned at (0.30, 0.40) yaw -90 set to q_open, two
Pinch carriers (disc pads 10 N, squeeze along world y). Planned motion ("over-and-lower", reach-friendly: no low reach
needed): hands at z 1.36 in front of the END rung (rung 3, y -0.04), forward over it to the 3-2 gap (y +0.015), lower to
z 1.05 above the gap (slack falls into the gap), open, withdraw; the near half (hem) and far half (shoulders) would hang
~0.36 m each (EVEN 0.70 met by construction). Hand points: start (0.48, -0.10, 1.36), over (0.48, 0.015, 1.36), low
(0.48, 0.015, 1.05), L mirrored at x 0.12: all inside the layout scoping's reached set (over_rung z 1.05 reached; shoulder-height
forward reach as grip_closed).
- **Pinch carry: holds** (d3 / b2: both pads on the cloth 100 % of the carry, slip <= 0.8 mm, summed |normal| 21-25 N).
- **The shirt passes THROUGH the open wing's rungs: 0 flex-rung contacts in every run** (d1, d3, b2), even with vertices
  1-2 mm from the rung axis (inside the 6.35 mm cylinder; DBG prints t 2.25-2.35), with a 1.5 cm band across the drape
  line (b2) as with the plain 3 cm grid. A 0.75 cm band (b1) loses the pinch (the pinch's mesh rule).
- **Isolated** (flex_wing_contact_test.py: a vertical sheet thrown at 0.3 m/s, gravity off):
  the wing at its COMPILED pose (q = 0, vertical) collides (102 contacts); the same wing set open by qpos (q_open, a
  90 deg hinge rotation from the compiled pose) gives 0 contacts with or without the frame exclude, frame geoms, rails,
  hinge friction or the custom inertial. A static world cylinder or one in a yawed static body collides. So: flex-vs-geom
  contact seems to miss geoms whose body was ROTATED by its joint far from the compiled pose (MuJoCo 4.0.1; cause not
  pinned down: suspect a stale bounding volume in the flex midphase). It probably also explains the 2026-11-16 rig's d6 ("the carry to
  the rung: lost", the sheet ending on one side). **It applies to the task itself**: the wing starts closed and the
  person rotates it open, so the shirt would fall through the open rungs in a real run.
- Also found: a flex compiled far away and moved by its vertex slide-joint qpos (the 2026-11-16 rig's start="air") did not meet the
  rungs either (d1); the rig now compiles the shirt where it starts (shape hang_over, bar at s = L).
- **Next step (needs an opt-in rack change):** compile the wing at its OPEN pose (a3_rack / c7b_airer opt-in: the wing
  body built horizontal, the joint range shifted so q_open is the compiled pose; the unfold then starts rotated), re-run
  flex_wing_contact_test.py with Q0 unset, then hws_drape_rig.py; and confirm on the task scene (the real start is
  closed) with a scripted wing opening + a dropped sheet. The gap may be general (any cloth on a hinged
  part: hang_coat's hook, towel bars on doors).
- **CORRECTION (2026-11-21): there is NO flex contact gap; the rigs had a unit bug.** This rig's and the 2026-11-16
  rig's XML used `<compiler autolimits="true"/>` without `angle="radian"`, so a3_rack's hinge range (-0.0873 1.5708,
  written in radians, as every builder does for scene.py's `angle="radian"`) was read in DEGREES (-0.087..1.57 deg).
  The wing set to q_open by qpos snapped back to ~1.5 deg (vertical) within ~5 steps (10 ms): the rungs were not where
  the rig measured them (ra/rb taken once after mj_forward). Minimal repro:
  hinge set to 90 deg by qpos, degree units 0 contacts / through, radian units 144 contacts; static bar, wing compiled
  open, slide joint, free body, wing swung open by a servo during the sim, and a flex compiled 0.5 m away and moved by
  vertex qpos all collide (123-252 contacts). The "compile the flex in place" rule is therefore not needed either.
  Task scenes (scene.py) are unaffected: the task's rack_hinge holds 90 deg.
  Fix applied in place: hws_drape_rig.py, flex_wing_contact_test.py and the 2026-11-16 drape_rig.py
  now declare `angle="radian"`. Re-run (f1-f5): the wing stays at 1.5708, the shirt contacts rung3
  from t 2.3 s (16-33 contacts) and rests on it after release; but the over-and-lower drape then SLIDES BACK over rung
  3 to the near side and falls (f4/f5, pads opened with gap 0.06: default gap 0.03 leaves the L pad dragging the shirt,
  f1). Next = the drape plan itself (more length on the far side), not physics. The 2026-11-16 d6 and this rig's d1-d3, b1, b2
  results are invalid (no rungs at the drape point).

## Drape rig (2026-11-21, MuJoCo 4.0.1, no body, no glue): NOT ready; a reachable drape found, 1 of 4 clean

Rigs (not released: hws_drape_rig.py = the previous one with the radian fix; hws_clamp_rig.py new;
runs g1-g7, c1-c4, p*, m*). Turned airer at (0.30, 0.40) yaw -90, wing on its open stop, E1 Pinch hands.
- **Why over-and-lower fails (physics, not reach):** once the far segment (hands to rung) goes slack, the near half's
  weight pulls the cloth back over the rung (a capstan holds only with tension on BOTH sides). Quasi-static lowering in
  the gap leaves the near side long: with the shoulders released at pinch z 0.84 (the reachable depth) the true far side
  is ~0.17 m of 0.72 and friction (mu 0.5, ~180 deg wrap, holds up to ~4.8:1) keeps it uneven. g3/g7 (zl 0.84, T3 1.5 s)
  ended truly even (shoulders down to z 0.68, drops 0.35 / 0.35, e7-like at 12.6 s) only because the fast lowering flung
  the near half up toward where the torso would be; seeds 1-2 and a slower T3 fail (g4-g6). Not a rig.
- **Rubric reading problem (change rule):** hang_over_bar splits sides by the vertical plane through the rung
  axis. The near half hangs TANGENT to the rung's near face (h ~ +7 mm), so its waves cross h = 0 and count as far side:
  g4 at t 5.5-6.7 reads draped, drops 0.47 / 0.47, sides 0.42 / 0.51 while the hands still hold the shoulders at z 0.84
  (true far side ~24 % of the length). A robust split (e.g. by the material row on top of the rung, as the rigs' msplit
  column, or a margin |h| > r + 1-2 cm) is a reading fix, no threshold change. Rigs must report msplit, not only the
  rubric's split.
- **Clamp-and-drop (new, all hand points z >= 1.0, reachable as the layout scoping's set):** both hands carry the shoulders over the
  3-2 gap at z 1.36 (the shirt's middle settles on rung 3); the L hand lets go (its corner drops into the gap) and
  presses the shirt onto the rung top (steadying it, as a person does); the R hand lowers its corner into the gap (z
  1.02), lets go and slides out sideways; after ~2 s the L hand lifts. Clamp variants: pads straddling the rung ("grip",
  c1-c4: 53-95 N wedge forces, the falling half bridges onto rung 2, the open R pads drag the corner back: 0/4); closed
  pads as a fingertip ("press", p*: the sheet pivots around the point and slides 0.18 m, and lifts in the 2 mm slit:
  0/4); **an 8 x 2.4 cm skin palm box pressing the cloth on the rung top ("palm", m*, 1.3-2.3 N): m3 PASSES the rubric's
  e7-like check at 16.2 s (draped, drop_ratio 0.95, flat 0.86, still, off the floor; msplit at s 0.42, true drops 0.52 /
  0.48)**; m-1 even by msplit (0.91) but flat 0.47 (hangs diagonally: the L corner drops first while R still holds);
  m1 uneven (msplit 0.49), m2 thrown (vmax 2.8 m/s). Drops > L/2 in m-1 / m3 mean a diagonal hang.
- Next: firmer / central palm press (press 0.005, xcl at the shirt centre 0.30, longer palm), let the L corner down
  before its release (less twist), seeds 5-10; then the v4 reach of the hand points (over (0.12 / 0.48, 0.015, 1.36),
  palm (0.22-0.30, -0.04, ~1.05), R low (0.48, 0.015, 1.02)) with the layout scoping's reach script; then the
  counter pick-up, the turned wing's unfold rig and the rubric changes (open_dir + the side split above).

## Drape rig, continued (2026-11-21, MuJoCo 4.0.1, no body, no glue): clamp-and-drop NOT robust; low over-and-lower = the way

Rigs (not released: hws_clamp_rig.py: new opts palm_hx, zpre, Ldown, rup, clamp=none; rest_split_test.py,
reach_clamp.py, reach_pts.py). Runs A_*..I_*, N*, W*, rest_at*.
- **Clamp-and-drop is chaotic: 1 rubric pass (the previous rig's m3) in ~30 runs.** Tried (seeds -1/1/2/3): firmer + central palm
  (press 5 mm, xcl 0.30, 12 cm palm: A 0/2), both hands pre-lowered to 1.15 (B 0/2), L corner lowered first (C 0/2, D 0/2;
  H Ldown 0.30 stretches the shoulder edge past its 0.36 m and tears the corner out of the pinch), pre-lower 1.20 + L
  corner to 1.06 (I 0/4), roles mirrored to suit the reach (R palm, L releases high: E/F 0/6; E nominal even 0.98 but flat
  0.685). The palm carries only 0-1.7 N on the cloth (it mostly lands where the cloth has already moved); end states are
  diagonal hangs (drops 0.5-0.7 m each side, flat 0.48-0.70) or one-sided / on the floor. Releasing both corners together
  from above the gap with no clamp (N1/N2, zh 1.36/1.40): the shirt slides off to the floor.
- **Side-split reading (the note above): NO rubric change needed.** rest_split_test.py builds the shirt folded over rung 3 at
  material fraction at (0.20 / 0.30 / 0.50), no hands: at rest (t >= 2-3 s) hang_over_bar reads correctly (drop ratio
  0.21 / 0.30 / 0.98 = the material split). The misread is TRANSIENT: while the long side swings under the rung it reads
  even (at 0.30, t 1.0: draped, drop ratio 0.986, flat 1.08, true split 0.30; at 0.20, t 1-2: ratio 1.0, only side mass
  0.18 < 0.2 keeps it from draped), and while a hand holds the cloth (g4 above). E7's "released 0.5 s + settled (every
  vertex < 2 cm/s for 0.5 s)" excludes both: keep those two conditions in any rubric edit.
- **v4 reach (the standing ReachChecker, wrist at the point and 8 cm back):** with
  the airer at x 0.30 (the draft layout) the LEFT hand (shoulder corner at x 0.12) reaches only the over-gap point
  (0.12, 0.015, 1.36); it misses (0.12, -0.05..-0.10, 1.36) by 35-58 mm, (0.12, 0.015, 1.25 / 1.15 / 1.05) by 29-143 mm,
  and a palm on the rung top at x 0.18-0.30 by 126-147 mm; the RIGHT hand reaches every rig point. Centred at x 0.18
  both hands reach their corner over the gap at z 1.36 / 1.20 / 1.12 / 1.05 (x 0.0 and 0.36) and the R palm
  on the rung top; the L palm (x 0.10-0.18) and the L start at y -0.10 still miss (20-140 mm). So a bimanual drape wants
  the airer centred nearer the body midline (x ~0.18, the counter moved further left than the draft's -0.10 m).
- **Low over-and-lower works when the pads let go (hws_drape_rig.py, zl 0.70-0.76, wup 0.40 = withdraw straight up out
  of the gap before moving back; runs W_*):** W_s3 (zl 0.73) passes the rubric's e7-like check at 10.35 s (draped, drop
  ratio 0.83, flat 0.945, released, still, off the floor): both sides hang taut at release, nothing slides. 1 of 6 (plus
  the previous rig's g3/g7 at 0.84, a fling). **Every failure (W_s-1/1/2/4, W76, g1, g2) has the same rig cause: a pad that does not
  let go.** At the low point the pads carry 32-61 N (pinch 10 N, fcap 40) and the cloth-rack contact up to 89 N; 1.2 s
  after opening one pad (L) still loads 4-49 N (W_s-1/g1 34-38 N: the hand carries the shirt off; W_s4 both pads; W_s1
  drags the far layer up, above 0.36). The passing runs read 0 N on both pads 1.2 s after opening. A 0.19 kg shirt should
  load the pads ~1 N: something tensions the cloth at the low point (suspect the near hem caught on the airer's lower
  frame, or the lowering is deeper than the far side's slack; check with dbg_t contact prints at t_low).
- **Next:** (1) fix that release (find the 40-90 N load; stop the lowering at the far side's slack; open wider; withdraw
  up first) and run seeds to >= 4/5; (2) the low two-hand depth (z ~0.72 in the 3-2 gap) is NOT reachable standing
  (layout scoping): either option (a) a two-hand LowReach or (b) a sourced taller rack (rung >= ~1.14 m, then
  the release is at standing reach), plus the airer centred at x ~0.18; (3) then pick-up, unfold rig, scene change +
  taskcheck. Drop clamp-and-drop.

## Drape rig: pad release fixed (2026-11-21)

Cause of the stuck pads above (dbg_t contact print + vertex profiles at t_low / open+0.5 / open+1.0, runs Y_*, Z_*):
at the low point the shirt runs from the pinch UP and toward rung 3, so it overhangs the -y pad (Pinch "f"). The
symmetric open moved that pad 2.9 cm into the overhang; the pad (16 mm disc) slips between cloth vertices (flex contact
is vertex-borne) and skewers the sheet, and the straight-up withdraw then lifts the shirt on it.
Fix (hws_drape_rig.py, opt-in `wmode=3`; old path = wmode 0):
open only the +y pad (away from the strip; the -y pad stays at its stop), drop the open hand `wdn` 0.05 below the
freed shoulder edge in 0.35 s, never re-close (a re-close re-pinched cloth still between the pads: Z runs s1/s-1),
then rise through the 3-2 gap and back. Run: `run.sh hws_drape_rig.py Q_s<N> gap=0.06 T_alone=7 zl=0.72 wup=0.40
seed=<N> wmode=3 wdn=0.05 wy=0.0`.
Result, seeds -1..7 (8): e7-like pass 5/8 (s2 dr 0.99, s3 0.98, s4 0.73, s6 1.00, s7 0.88; flat 0.83-0.96, still,
released) vs 1/6 before; both pads at 0 N after the withdraw 6/8 (vs 1/6). Remaining failures:
- s-1 (dx 0): the 0.52 m shirt is wider than the wing's 0.50 m inner rail span; with both edges on the side rails the
  cloth-rack load is 72-89 N at the low point and the L pad stays loaded. Seeds with dx != 0 load 2-27 N.
  (Try: shirt centred 1-2 cm off the airer centre, or the drape across the end rung with the corners past the rails.)
- s1 (zl 0.747, the shallowest seed): the R pad drags the cloth during the drop; the shirt comes off the rung.
- s5: released cleanly but splits 0.43 / 0.50 (drop ratio 0.50), still creeping at the end.
The z ~0.72 low point is still not reachable standing (options a / b above).

## Drape with the LowReach2 release point (2026-11-22, MuJoCo 4.0.1, no body, no glue): NOT ready

The LowReach2 study: both hands IN the 3-2 gap at z 0.72 is NOT feasible
standing (forearm + elbow must go down the 9.7 cm slot; a taller airer has the same problem); FEASIBLE: both palms just
IN FRONT of rung 3 at z 0.72 with the airer at x 0.18 and +5 cm in y (LowReach2, opt-in hoigenbench/skills/_lib/lowreach2.py,
5 / 5 stance kept in the sim, no cloth). It suggested a "dip and draw back" drape (not run with cloth).
- Rig hws_dip_rig.py (copy of hws_drape_rig.py + opt-in mode=dip: carry over the 3-2 gap
  at zh, optionally dip to zd, draw back over rung 3 to (rung3 - 0.06, 1.15), lower in front to (rung3 - 0.04, zl), open,
  withdraw down / back); airer rx 0.18, ry 0.45 (rung 3 at y 0.01). Runs D_a (zh 1.30, zl 0.72), D_zd (+ dip
  into the gap to 1.05).
- **Result 0 / 2, and the reason is topological, not tuning:** over the gap the shirt lies over rung 3 (drop 0.40 / 0.40
  while held), but drawing the hands back over rung 3 pulls the whole shirt back to the near side: at the low point it
  hangs entirely from the hands in front of the rung (side mass 0 / 1.0, rack force 0 N), and after the release it is on
  the floor. A dip into the gap first (D_zd) leaves no cloth behind rung 3 either. With the hands' low point in front of
  rung 3, cloth reaches the far side only if the HEM crosses the rung first, which needs the hands at >= rung top + 0.72
  = 1.73 m while carrying (not reachable), or a fling.
- So the reachable set (in the gap down to ~1.0-1.05; in front of rung 3 down to 0.72) does not contain an even drape
  over rung 3 for a 0.72 m shirt held by its shoulders (EVEN_MIN 0.70 needs ~0.30 m on the short side).
  Options (none tried):
  - (a) a two-stage human drape: shoulders over rung 3 at the reachable gap depth, then pinch the near side in front at
    ~0.75-0.85 and feed it up over the rung so that the far side lengthens (the far side then hangs by its own weight);
  - (b) drape across the WIDTH (the 0.52 m side over the rung: 0.26 m per side needs the low point at ~0.74, in front of
    the rung, but the same far-side problem applies);
  - (c) an ADL / rubric adaptation via the change rule (e.g. hang over the airer's top rail or end rung with the far side
    open, or "evenly" measured on a reachable layout), documented with this evidence.

## v3 build and first body chain (2026-12-13, MuJoCo 4.0.1, SMPL-X neutral body v3, no glue)

Scene rebuilt (source/choices.md): arm airer across the front (hinge 0.60 m), washer top 0.98 m straight
ahead, shirt fully on the top, top-down gather pick. Everything above this section describes the v1 / v2 wing layout.
- Reach (plan-time IK probe): only a fingers-down pinch frame reaches the top (y 0.08-0.14, z 0.98)
  and the zone over the rung with 0 mm; side-straddle frames miss by 100-210 mm with or without a trunk lean.
- Body runs: the R hand opens the arm (E2, E3 every run), both hands gather-pinch
  the shoulder corners (E4), lift to 1.45 m and hold the shirt open (E5). NOT reached: E6 / E7. Best end state (c2): the
  shirt lies across the rung with its shoulders hanging 0.29 m below it on the person's side and the hem still hooked
  on the washer top's front edge (no hand, still, off the floor).
- Known physics of the drape: lowering the held half feeds the cloth over the rung 1:1; the sheet leaves
  the top only when a loop sags >= 10 cm in front of its edge; with the rung 0.37 m below the top's edge the far half
  equals the edge-to-rung span when the hem leaves the top (0.38 / 0.34: even by construction).
- Not run: perturbed starts by a body; `taskcheck --starts` (16 starts) exceeded a 20 min time limit once and was
  not repeated (base taskcheck READY on the final scene).
- One numerical blow-up in 9 body runs: c1, "object 'shirt' ran away" at 7.8 s while both hands pressed the flex on the
  top (same scene and tune as c2 except the push time).
