# close_shower_curtain: feasibility (2026-11-14)

Status **pending_physics**: (1) the curtain is MuJoCo 4.0.1 flex on 12 sliding rings (the cloth-asset note's shower
curtain; 961 vertices at 6 cm, about 1.6x the cloth budget: cost not measured); (2) the alcove tub (`shower_tub`) is
not written; (3) standing body: ADL-040's seated_variant is "no".

## 1. Reach (standing; not classified)
- Leading edge at chest height (z ~1.25 m) at x = -0.55 (start) to x = +0.74 (far wall): from a body standing at the
  tub's middle (heels 0.40 m from the tub), the far end is ~0.75 m to the right of the right shoulder at shoulder
  height: an extended arm plus a small trunk side bend (estimate). The handover at the middle keeps each hand within
  ~0.6 m (estimate).
- **The hem tuck needs the hands at rim height (0.38-0.5 m)**: a forward bend of the trunk of roughly 45-60 deg from
  standing (estimate). The standing body of the time: the lowest hand height is ~0.51-0.55 m with a
  hip + knee bend that no skill does yet, and a straight-leg stoop falls at 30-45 deg of hip flexion; the rim is at
  0.38 m. So the tuck (X2, E4) is outside the current standing body's range unless the curtain is pushed in at
  ~0.55 m and its limp lower part swings inside on its own. Options: keep it (pending a standing
  body that bends), or read "tuck" as pushing the curtain inward at waist height so the limp lower part swings inside
  (the rubric already accepts any method that leaves >= 80 % of the hem inside).

## 2. Mechanism rig (after the flip)
- a 5-15 N pull at the leading edge slides 12 rings along a 1.52 m rod; a pushed lower curtain swings over a 0.38 m
  rim and stays inside; the curtain at rest does not slide off the rim.

## 3. Physics notes
- A PEVA liner is a film: it has bending stiffness and holds creases, not modelled (edge-equality flex has none).
- Liner areal density ~102 g/m^2 derived from the LiBa listing (0.75 lb for 72 x 72 in incl. hems and grommets, V).
- The tub is a rigid box set; the hem resting inside on its floor is a flex-geom contact (supported on 4.0.1).

## 4. Items no body has passed yet
All.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Core rig (screen_rig.py curtain, 1.83 x 1.83 m, 12 rings, bunched to 0.21 m, pinch 12 cm under the rod): the lead ring moves 0.79 of 1.30 m (60 %). The pads saturate at about 8 N and slip against 12 x 0.5 N of ring friction; after release the curtain stays where it is.
- **Result: FAIL, stays pending_physics.** Gap: as close_curtains, plus a ring-drag estimate that a two-pad pinch cannot overcome.

## Curtain-rig screen (2026-11-16, MuJoCo 4.0.1): FAIL, stays pending_physics

One cheap core rig: curtain_rig.py (the cloth screen's curtain scenario on the a32_cloth panel, gamma 1/s),
runs cs1, cs2. The task's liner: 1.83 x 1.83 m, 102 g/m^2, 12 rings at
0.5 N drag each (estimate), bunched to 0.21 m, rod 1.98 m; 5 cm grid refined to 1.5 cm at the pinch zone 20 cm under
the rod (z 1.78), 4 cm in from the leading edge. Two skin pads pinch the hanging edge from both faces and pull it in ONE
min-jerk stroke of 1.37 m in 4 s (the far wall + 6 cm), hold, open, withdraw; then the liner hangs alone 10 s.

| run | pad cap (N per axis) | lead ring travel | lead column end vs far wall | pull max | v60 alone (end) |
|---|---|---|---|---|---|
| cs1 | 8 | 0.845 of 1.31 m (64 %) | 48 cm short | 10.8 N | 0.13 m/s (p99 0.03) |
| cs2 | 15 | 0.903 (69 %) | 41 cm short | 10.7 N | 0.29 m/s (p99 0.05) |

- The pinch slips off after ~0.8 m (pad-cloth normal force 16-17 N at the start of the pull, 4.6-11.9 N at 4.4 s,
  then the ring stops), with either cap: the grip, not the cap, limits it. E3 needs the lead column within 10 cm of
  the far wall; it ends 41-48 cm short.
- The lighter liner's pinch-zone vertices still chatter at 1.5 cm (v60 0.13-0.29 m/s on the lead edge, <= 2.5 mm moved
  in 0.6 s), unlike the 200 g/m^2 drapery panel (close_curtains, 0.001 m/s).
- A single 1.37 m stroke is also beyond one standing stance's reach (the person stands at the tub's middle; the far
  end is 0.76 m to the side): the real motion is hand over hand, which this rig does not try.
- Not screened: the hem tuck (E4, success-gating through X3), a push of limp cloth over the 0.38 m rim.

Gaps: a pinch that holds a 1.5 cm zone against ~6 N of ring drag over a long pull (or a re-grasp, hand-over-hand
protocol rigged in stages), a still pinch zone on a 102 g/m^2 sheet, and a tuck rig. Next steps: rig
hand-over-hand in 3 strokes of ~0.45 m (re-pinch each time, each stroke inside one hand's reach), with ring drag at a
Coulomb estimate (ring + liner share x mu ~0.2-0.3: ~0.1 N per ring, versus the 0.5 N estimate) as a sensitivity run.

## Scene build and pull rig (2026-11-21): scene built, pull 91 % of the ring travel, not ready for L1

**Scene** (task.yaml v2): new builders in
hoigenbench/sim/objects/e2_shower.py (a new file; a38_curtain.py not edited): `shower_tub` (rigid alcove tub, front wall a
box under a CYLINDER rim, cloth-screen F1; visual rod; constants `tub` as the rubric reads them) and `e2_shower_curtain` (the a38_curtain
panel with a `kink: [0.55, 40]` start: the cloth below 0.55 m swung out over the rim, lengths kept). Liner 1.83 m,
102 g/m^2, 12 rings, fine zone 2 cm (1.5 cm chatters after release on this light liner: rigs s3/s9 v_max 0.13-0.27 m/s,
2 cm s8/s10/s11 0.002-0.02 m/s). feet_xy [0.04, -0.37], balance v2, init_settle_s 6, CG 300 (CG 100 blew up at 0.02 s).
taskcheck: builds, audit OK, success 100, 9/9 exploits; **FAIL
objects rest**: in the task env the lower lead corner keeps moving (~10 cm, qvel up to 2-3 m/s for 10 s), although the
same builders settle in the rig (v_max 0.001 m/s at 9 s, runs z1/z2) and even from the env's cached init state (z3).
Ruled out (rest probes): solver iterations / tolerance / Newton, mj_step vs
step1/2, every opt and flex field (identical), vertex damping (bound). Not yet ruled out: an interaction with the body
(no body-cloth contact seen) or the init settle path; next: disable body collisions in the env model and re-test.

**Reach** (shower_reach.py; runs reach_pull, reach_e1, reach_e2, reach_tuck):
- Oriented pinch (taskcheck's seated_reach.solve_contact on the standing kin, tips midpoint on the point, n +y, f up):
  feet [0.04, -0.37]: left first pinch (-0.535, 0.04, 1.78) A, right last pinch (0.70, 0.04, 1.73) A, (0.66) A;
  feet [0, -0.40] (the first draft's): all of L -0.535..0, R 0..0.55 A, R 0.70 D (14.7 mm short). Wrist-point check (the curtain rig's method)
  fails at the two extremes (33 / 77 mm) and passes in between.
- Tuck: balance_rigs.low_trial (LowReach + Rise, balance v2, feet [0, -0.40]): palm to (0.25, 0.10, 0.50),
  (0.50, 0.10, 0.50), (0.25, 0.17, 0.45), (0.55, 0.17, 0.50): stance kept 4/4, palm error 14-92 mm, lowest palm
  0.40-0.46 m. The rim (0.38 m) is inside the v2 body's low reach, so section 1's tuck blocker is gone.

**Pull rig** (shower_rig.py, the task's builders + rig-only hands: per side an x/y/z carrier
(40 N cap) with two skin CYLINDER pads on x/y grip servos (12 N cap per axis; friction only), grip axis = the cloth's
local normal, re-estimated every 10 ms while closed (the hand turning with the cloth), hand over hand: L 0.535 m in
2.0 s, R takes over 5 cm lower, L lets go past the free edge, R 0.7 m in 2.4 s, R releases along the cloth):
| run | fine | grip track | lead ring travel (of 1.285) | lead column to far wall | coverage | after release |
|---|---|---|---|---|---|---|
| s5/s7 | 1.5 cm | no | 0.48 | 0.87 m | 0.42 | R lost the cloth at the handover (L's finger pad dragged it) |
| s6 | 2 cm | no | 1.05 | 0.30 | 0.81 | R slipped (fixed axis, cloth turned) |
| s8 | 2 cm | yes | 1.175 | 0.176 | 0.89 | release dragged it back to 0.24 |
| s11 | 2 cm, inset 2.5 cm, x_far 0.71 | yes | 1.172 | 0.19 | 0.82 | 0.199, still (0.002 m/s) |
| s12 | 2 cm, x_far 0.72 | yes | 1.187 | 0.164 | 0.84 | 0.23 |
Pull max 16-17 N (C2 full <= 20 N). E3 needs the column within 0.10 m and coverage >= 0.90: not met. The column's
lower part lags (the hem drags on the rim); the lead ring itself stops ~11 cm short of its stop.
**Not rigged yet**: the tuck (palm push at z 0.45-0.50 over the rim, both hands, from a spanning curtain:
shower_rig.py tuck=1 load=<pull end .npz>; first try s1/s3 pushed where no cloth was / dragged it out on withdrawal).
**Next**: (1) the env rest bug; (2) a third short stroke or a final pull lower on the edge to bring the hem along; (3)
the tuck rig from rig_runs/s8_end.npz or s12_end.npz; (4) perturb.py (perturbation.yaml's dlead_x keys have no mapper).

## Rest-bug fix and tuck rig (2026-11-21): rest bug fixed, pull + tuck by contact within ~1 cm of the bar, not ready for L1

**Rest bug: found and fixed.** The scene compiler writes `<compiler angle="radian">`; e2_shower.py turned its rim cylinder
(and the visual rod and ring geoms) with `euler="0 90 0"`, i.e. 90 rad = 116.6 deg in the task env: the rim was a bar
26.6 deg off horizontal, rising to z 0.68 at the left end where the bunched curtain lies on it. The earlier rigs compile in
degrees, so their rim was level (that is why only the env moved). Evidence (rest probes, a model diff,
collision checks): same cloth state, env vs rig model: identical opt / flex /
dof / body fields and smooth forces, different rim contact sets (75 vs 91); the chatter stayed with Newton, PGS,
tolerance 0, noslip off, islands off, warmstart off, midphase off and the body's geoms disabled. Fix: unit-free
`zaxis="1 0 0"` for the three cylinders. Env curtain qvel 2-3 m/s -> <= 0.003
m/s; taskcheck "objects rest" PASS. The earlier rig numbers (level rim) remain valid for the fixed scene. Note: a38_curtain.py's
ring geoms use the same euler (visual, contype 0, slide joints: no dynamic effect; not edited, shared module).
**perturb.py (new, tasks/close_shower_curtain/perturb.py)**: the dlead_x mapper (the generic kit ignored
dlead_x, so all 16 starts were the official one): the lead moves, the fixed edge stays, open_width 0.14-0.28 m.

**Contact rig** (shower_rig.py, from the pull rig: rig-only skin cylinder pads on
force-capped servos, pinch = friction only, palms = skin cylinders on capped x/y/z servos; rings and cloth get no
qfrc / xfrc; compiler radian as the env). Distances: lead column mean x to the far wall / coverage.
| run | protocol | at the hold | settled alone | notes |
|---|---|---|---|---|
| a1 | s12 + stroke 3 at z 1.05, inset 4 cm | 0.164 / 0.843 | 0.128 / 0.882 | stroke-3 pinch missed (edge turned, normal along x; pads 0 N) |
| a2, a3 | x_far 0.74 + pinch-slide down the edge (4 / 6 N) | 0.123 / 0.85 | 0.13 / 0.85 | slide falls off (the lower edge lags left of the wall line); edge on the end wall chatters (v 0.1-0.4 m/s) |
| a5 | R takes over 30 cm lower (z 1.48) | 0.159 / 0.867 | 0.233 / 0.86 | |
| a4 | stroke 3 at z 1.20, 10 cm in from the edge, to x 0.72 | 0.113 / 0.868 | 0.142 / 0.884 | pads 20 N, pull <= 16.3 N (C2 full); 0.099 / 0.907 for one 0.2 s sample in the release swing |
The lower edge lags because the hem drags on the rim (profile at a4's hold: x 0.50 at z 0.18, 0.56 at 0.51, 0.70 above
1.2 m); the lead ring stops ~9 cm short of its stop.
**Tuck** (from a4's pull end, both palms push the lower curtain from the ROOM side over the rim at z 0.42-0.45 and sweep
outward along x):
| run | push / sweep / withdrawal | hem_in pushed -> after | end: lead to wall / coverage | v_max end |
|---|---|---|---|---|
| t1 (s12 end) | y 0.36, abs x 0.25-0.55, up | 1.0 -> 0.42 (= the swept span) | 0.25 / 0.77 | 0.16-0.39 |
| f1, f2 | y 0.30 / 0.34, abs x 0.05-0.65, straight back | 0.97 / 0.87 -> 0.11 / 0.05 | 0.37 / 0.70, 0.48 / 0.57 | 0.08 |
| **f3** | **y 0.30, z 0.45, abs x 0.15-0.65, up first** | **1.0 -> 1.0** | **0.113 / 0.925** | 0.022 (last 1 s max 0.057) |
| f4 | f3 with abs x 0.15-0.70 | -> 0.0 | 0.31 / 0.66 | 0.40 (the palm near the end walls drags the curtain: f3 is sensitive) |
f3 (the whole sequence by contact): pull 1.19 m of ring travel, stroke 3, tuck: the hem 100 % inside the tub, coverage
0.925, and the curtain spans (lead <= 0.10, coverage >= 0.90) at 33.6-34.0 s, during the palms' withdrawal (hem already
inside); after release the upper column relaxes back to 0.113 (rubric FAR_M 0.10): E3 only from the 0.2 s release-swing
sample at 21.4 s, E5 / X3's "at the far wall" not met by 1.3 cm. Withdraw UP first (straight back drags the hem out, f1/f2).
**Reach (body v4, feet [0.04, -0.37]; runs reach_pull_v4, reach_L_v4; oriented pinch, seated_reach.solve_contact
on the standing kin)**: L start (-0.535, 0.04, 1.78) A; R far (0.72, 0.0, 1.73) A; stroke 3 (0.58, 0.0, 1.23) A and
(0.72, 0.0, 1.18) A. Tuck palms (balance_rigs.low_trial, v4, balance v2; run reach_tuck_v4): (0.19, 0.30, 0.45) reached (15 mm, palm lowest 0.39 m, stance kept); (0.69, 0.30, 0.45) 93 mm short (palm to (0.64, 0.24, 0.51), stance kept): the outer end of f3's sweep (abs x 0.65) is at the edge of the v4 low reach.
source/reach.yaml written (contacts of the rig; taskcheck skips it for a standing task).
**Gaps (next):** (1) the last ~1.3 cm of the lead column after release (try stroke 3 to x 0.73-0.74 or a second lower
stroke at z ~0.9, ring stop; watch the end-wall chatter seen with x_far 0.74); (2) E3 robustly during the pull (now only
a release-swing sample): the lower edge drag; if it stays out of reach a rubric change could measure lead_x on the column above
the rim (the part the tuck does not move); (3) the tuck palm reach at y 0.30, abs x 0.65 on v4; (4) taskcheck
--write-rest --starts: all PASS except starts rest 7/16 (9 perturbed
starts not still after init_settle_s 6: try 9-10 s; the pull rig reaches 0.001 m/s only at ~9 s).

## Fourth-stroke rig (2026-11-21): E3 before the tuck now robust; the tuck is NOT robust; not ready for L1
Rig: shower_rig.py (new options: `s4` a 4th stroke lower on the leading edge
before the tuck, `sP` a post-tuck stroke, `sweepL` per-side sweep, `tuck_dir=right`, `lift_w`/`T_w` withdrawal; ring
travels logged). Same contact-only rules: pads / palms on force-capped servos, no qfrc / xfrc on cloth or rings.
Runs g1, h2, k1-k5. Distances: lead column mean x to the far wall / coverage / hem_in.
| run | protocol | result |
|---|---|---|
| g1 | f3 with x_far 0.73, x3 0.74 | pull hold 0.127 / 0.84; tuck failed: end 0.211 / 0.74, hem 0.37 (f3's tuck is chaotic) |
| **h2 pull** | **f3 pull + s4: R re-pinches the edge at z 0.90 (10 cm in), draws to x 0.72** | **spans while held: 0.0795 / 0.901 at 25.6 s, 7 samples 24.6-26.2 s (hem outside, hem_in 0, held travel all by the hands); alone after release 0.102 / 0.907 (v 0.01 m/s); pull <= 16.3 N** |
| h2 tuck | y 0.26, z 0.50, L to -0.58 / R to 0.65, outward | the L palm's leftward drag pulled the rings back (lead ring 1.200 -> 1.090 travel): end 0.32 / 0.73 (hem 1.0) |
| h2 sP | post-tuck stroke z 1.10 to x 0.72 | lead ring unmoved (1.09); dragged the hem out: end 0.197 / 0.815, hem 0.68 |
| k1, k5 | from h2's pull end, both palms sweep toward +x (L -0.58 -> -0.15, R 0.15 -> 0.65) | rings kept (1.20); hem never in (max 0.53 / 0.55); k5 end lead 0.056 but cover 0.57, hem 0 |
| k2-k4 | from h2's pull end, f3's tuck (y 0.30, z 0.45, outward, ends +-0.55 / R 0.65 L 0.55; k4 slow 2 s low-lift withdrawal) | hem 100 % in during the sweep, then dragged out on the withdrawal: ends 0.30-0.31 / 0.61-0.69, hem 0-0.18 |
Ring finding: after the pull the lead ring stays at 1.20 of its 1.285 m travel (x 0.663, 8.7 cm short of its stop) in every
run; the gap to ring 10 is slack (4.4 cm of 16.6 cm cloth), so the chain does not hold it: the hand 20 cm below and 4 cm in
cannot shear the edge strip further (R's grip axis is along x: the edge is folded toward the room at the pinch). Higher R
pinches are B / D (reach_high_v4: (0.72, 1.80) B, (0.72, 1.85) D). So the column's end position depends on the lower part.
Reach (body v4, feet [0.04, -0.37]): s4 pinch (0.58, -0.06, 0.90) A (side) / C*, (0.72, -0.06, 0.90) B (side) / D;
sP (0.72, 0.06, 1.10) B, (0.62, 0.06, 1.10) A (runs reach_s4_v4, reach_sP_v4). Tuck palms (balance_rigs.low_trial,
run reach_tuck_grid): world (0.65, 0.26, 0.50) 26 mm, (0.65, 0.22, 0.48) 32 mm, (0.59, 0.30, 0.45) 27 mm, (0.65, 0.30, 0.45)
66 mm; the mirror of the LEFT palm at world -0.65 is 65-83 mm short: **f3's L sweep end (-0.65) is outside the v4 low
reach**; the L palm reaches about -0.58 to -0.61.
**Gaps (next):** (1) a tuck that keeps the hem in on the withdrawal and does not drag the rings back, within the reach
above (ideas: one palm at a time while the other hand keeps the leading edge at the far wall; push nearer the rim and
withdraw so the rim holds the hem); (2) then the end state needs lead >= 0.66 (h2's pre-tuck alone state is 0.102: the
tuck must move the lower column to ~0.69 as f3's did). No rubric change: FAR_M 0.10 is met while held (s4), so the
threshold does not exclude the normal pull; the blocker is the tuck. init_settle_s 6 -> 12 (task.yaml): taskcheck
--write-rest --starts READY, starts rest 16/16 (rest_log rewritten).

## Whole-sequence rig (2026-11-21): whole sequence by contact, 6/6 runs; ready for L1
Rig: shower_rig.py (the fourth-stroke rig + new options; same rules: rig-only skin pads /
palms on force-capped servos, pinch = friction only, no qfrc / xfrc on cloth or rings; compiler radian as the env).
Runs F1, F2, x1-x4 (table below).
**Two changes to the fourth-stroke protocol:**
1. **Edge tension at the far end** (`dz_far=0.08 dz_back=1`): after R draws the leading edge to x 0.72 (pinch 25 cm under
   the rod), R lowers the pinch 8 cm, holds 0.5 s, raises it back, then opens. The edge strip to the lead ring goes taut
   and drags the lead ring from 1.187 to 1.245 m of travel (x 0.663 -> ~0.71; before: 1.200 at best). Then s3 (z 1.2) and
   s4 (z 0.90) as before. Pull end (runs u3, F1, F2): spans while held from 27.4 s (s4 hold, pads 15-17 N), and **alone
   after release lead 0.050 m / coverage 0.933** (21 of 21 samples spanning in the 4 s alone; before: 0.102 / 0.907).
   Pull <= 16.3 N (C2 full).
2. **The tuck = short pokes, not long sweeps.** Why the old tuck failed (runs p1, p2, w1, q1, probe_w.py): (a) a palm
   that sweeps toward an end wall piles cloth against its end cap, and the withdrawal drags that fold (and the hem) back
   over the rim (w1: R withdrew clean, L's withdrawal pulled the hem out, 0.5-6 N on L's end cap); (b) with the drawn
   curtain taut (after s4), any long sweep drags the whole curtain by friction: the lead ring went back 1.245 -> 1.148
   (v1, v2) or 1.0 (w4); (c) "up first" withdrawals lift the cloth draped over the palm. The working tuck: each palm
   comes in at z 0.45 from the room side, pushes the lower curtain over the rim to y 0.27 (1.2 s), slides 8-9 cm along x
   (0.8 s), steps 3-4 cm back the other way (unloads the end cap), backs straight out along the contact normal to
   y -0.04 (2 s), then lifts away. Three stages, R and L in parallel inside a stage, from the leading edge inward:
   R 0.52 -> 0.61 + L -0.50 -> -0.55; R 0.28 -> 0.36 + L -0.25 -> -0.30; R 0.04 -> 0.12 (x1 / F1; x2 / F2 another order).

| run | start | tuck | end state (alone 4 s): lead to wall / coverage / hem_in | still (v max last 1 s) |
|---|---|---|---|---|
| **F1** | from scratch (whole sequence, 58 s) | x1 order | **0.023 / 0.985 / 1.00**, lead ring 1.245 (unmoved by the tuck) | 0.010 m/s |
| **F2** | from scratch | x2 order (R lead first, then pairs) | **0.027 / 0.989 / 1.00** | 0.029 m/s |
| x1 | u3 pull end | x1 order | 0.025 / 0.984 / 1.00 | 0.008 |
| x2 | u3 pull end | x2 order | 0.017 / 0.975 / 1.00 | 0.008 |
| x3 | u3 pull end | x1, palms at z 0.48 (where LowReach lands) | 0.024 / 0.974 / 1.00 | 0.008 |
| x4 | u3 pull end | x1, push depth y 0.24 | 0.015 / 0.986 / 1.00 | 0.007 |
Every alone sample after the last withdrawal (20-21 per run) spans (lead <= 0.10, coverage >= 0.90) with hem_in >= 0.8;
no palm touches the curtain at the end; palm load <= 7 N; ring connects <= 2.5 mm. Rubric events by the rig's logged
quantities: E2 (pinch held), E3 (spans while held, 27.4 s, after > 70 % of the lead's travel by the hands), E4 (hem_in
0 at E3 -> 1.0 after palm contact at z 0.45 < rim + 0.40), E5 (released, spanning, still), X3 end state all four parts.
**Reach (body v4, feet [0.04, -0.37], balance v2):** pull-down pinch (0.72, 0.04, 1.65) class A (pinch_fwd_up and
pinch_side; run reach_pull_p7); earlier pinches as above (A / B). Tuck palms by balance_rigs.low_trial (LowReach
+ hold + Rise, stance kept in all 12, palm lowest 0.38-0.40 m; runs reach_tuck_p7*): R (0.28 / 0.33 / 0.36 / 0.38,
0.27, 0.45) 13-19 mm, (0.12) 17 mm, (0.61) 27 mm, (0.50) 62 mm, (0.0) 65 mm; L by mirror: -0.55 -> 37 mm, -0.50 -> 44 mm,
-0.25 / -0.30 -> 13-18 mm, -0.10 -> 20 mm. The larger errors are the skill landing 3-5 cm HIGH (z 0.49-0.50), never
short in y; x3 shows the tuck also works at z 0.48.
**Not covered / for L3:** the rig sequence takes 54 s to the last withdrawal (6 s settle, 4 s idle after the pull, 0.5 s
holds) against the 40 s episode: a policy must compress it (or the episode be lengthened by the change rule). No scene or
rubric change, no shared-library edit.
