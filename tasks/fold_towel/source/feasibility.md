# fold_towel: feasibility (2026-11-14)

Status **pending_physics**: the towel is MuJoCo 4.0.1 flex cloth (cloth asset A-TOWEL); the repo
runs MuJoCo 3.14, where a flex falls through the table (median 762 mm below the
top on 3.14, 0.07 mm sink on 4.0.1). The scene does not build until the `cloth_towel` builder lands after the flip.

## 1. Reach (kinematics, seated SMPL-X neutral, body v3; source/reach.yaml)

Run 2026-11-14 through taskkit.reach (seated_reach). Pinches on the table top, palm down.

| contact | side | point (m) | class | note |
|---|---|---|---|---|
| heap_gather_R / _L | R / L | (0.02, 0.20, 0.77) / (-0.12, 0.20, 0.77) | A / A | the crumpled towel |
| near_corner_R / _L | R / L | (+-0.23, 0.03, 0.75) | A / A | |
| third_end_R / _L | R / L | (+-0.23, 0.10, 0.75) | A / A | the ends lifted for the thirds |
| far_corner_R / _L | R / L | (+-0.23, 0.31, 0.745) | **B** / **B** | arm only misses by 41 mm; trunk flexion 11.9 deg, rotation 4.5 deg reaches it (0.743 m from the shoulder) |
| hand towel far corner (76 x 41 cm) | R | (0.38, 0.43, 0.745) | **C** | not required: why adaptation 1 |
| bath towel far corner (132 x 69 cm) | R | (0.66, 0.71, 0.745) | **D** | not required: why adaptation 1 |

The lengthwise fold needs both far corners at once: class B for both arms (a moderate forward lean, which the text
allows implicitly; a person folding at a table leans in). No required contact is class C / D.

## 2. Mechanism rigs

No mechanism: the towel is passive cloth. Rigs needed on 4.0.1 before any policy work:
1. rest: the crumpled heap (seed 17) settles in < 1.5 s and stays still (vertex speed < 2 mm/s);
2. drape: the towel held by two corners hangs open (flat sheet, no stretch > 2 % per edge);
3. fold hold: a towel folded in half then thirds (built by a scripted, unassisted pinch-and-lay or by an initial
   state) stays folded on the table for 5 s with self-collision on (layers do not interpenetrate, the footprint stays
   within the E6 band);
4. pinch: thumb + index pads pinch a corner lying on the table and lift it 10 cm, 10 attempts (an earlier study: 0 of 9).

## 3. Physics notes

- Cloth model: edge-equality flex (inextensible, zero bending) under implicitfast + CG + noslip 10. Terry stretches
  little at hand loads and has very low bending rigidity (7-21 uN m by cantilever, Krasteva & Kandzhikova 2015 JTATM
  9(3) Table 5, V), so "no bending" is a fair model for a towel.
- Self-collision (selfcollide auto) is required: the layers of the fold must not pass through each other. Cost +2-12 %
  at rest on a 21 x 21 towel; folded, more (unmeasured).
- Cost: 24 x 15 = 360 vertices; a 21 x 21 towel took 11.5 ms per step at rest and 50-70 ms while a hand pressed it. A 45 s episode at that rate: ~20-30 min per episode per process.
- Friction: cloth-table 0.3 (chosen, unverified); skin on cloth = the skin's (MuJoCo's max rule); terry on terry
  static 0.33-0.51 (Krasteva & Kandzhikova 2015 Table 4, V) for the self-contacts.

## 4. Items no body has passed yet

All of them (no cloth episode has been run with the body on any engine). The first gates are the pinch-lift (E2 / E3)
and laying the towel flat (E4): an earlier demo pressed cloth but never lifted it.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Core rig (screen_rig.py fold):
- Without cloth-cloth contact (F3), the top layer of a half fold falls through the bottom layer (stack 22.5 -> 2.0 mm).
- With conaffinity 17 the half fold holds: area ratio 0.536, rectangularity 1.0, no layer crossings, still; 47 ms/step.
- A thirds fold built from an analytic isometric start spreads to ratio 0.405 (band 0.12-0.22), with >= 4 layers on only 6 %.
- **Result: FAIL, stays pending_physics.** Gaps: a builder conaffinity option (F3); the thirds fold not shown, which needs a fold-by-pad rig or an offline-settled start.

## Fold-by-pad rig (2026-11-16, MuJoCo 4.0.1): FAIL, stays pending_physics

Rig fold_rig.py (prog `half`), runs h0-h13 (.json, _end.npz with
the vertices at each phase end, .png keyframe strips). The task's towel as a32_cloth (cloth_graded 0.46 x 0.28 m, 2 cm
grid refined around c01, c11 and the crease ends, gamma 1/s, cloth_contact on) flat on a table box (top 0.74, cloth-table
friction 1.0 by MuJoCo's max rule); two pad pairs (skin capsules, force-capped servos) pinch the far corners by the
buckle-and-grip, flip the far half over the near one, open, withdraw; the towel then lies alone 5 s. No glue.

What works:
- **A pinch zone of 1.0 cm with a 4 N cap holds** through the flip (h7, h9, h10: both pairs keep 4-13 N to the lay-down)
  and the towel is still afterwards (v60 0.002-0.01 m/s). A uniform 2 cm grid slides under the pads (h4: nothing lifted).
- **Release by sliding the pads out along their capsule axis** (h10: out of the towel edge, then up) leaves the fold;
  opening and lifting (h7, h9) or moving outward along the edge drags it open again (one pad holds 18-46 N).

What fails:
- **The flip drags the whole towel toward the person.** In every run the near edge slides from y 0.03 to -0.10..-0.12
  (over the table's near edge), so the far edge never lands on the near edge. Best (h10): ratio 0.533, rectangularity
  0.867, settled, but long-edge gap 158 mm (E5 needs <= 30 mm) and short side 0.18 m (needs <= 0.175 m). A straight
  10 cm lift needs more cloth than the 9 cm between the pinch and the crease (h7-h10); a half-circle sweep about the
  crease (h12, h13, radius 0.9 / 0.8 of that distance) keeps the far edge only ~2 cm up and drags the towel as well
  (ratio 0.58 / 0.81).
- **0.75 cm pinch zones with cloth-cloth contact are unstable**: contact forces of 100-165 N on the pads and the towel
  jumping at 1-2 m/s with nothing touching it (h1, h5, h8); squeezing along y overflowed a 600 MB arena (h6); with
  cloth contact off the 0.75 cm zone overflowed too (h3).
- **Capsule pads thread through the mesh** (a capsule meets cloth only at vertices, cloth screen F1): one pad of a pair keeps
  28-46 N of cloth wrapped around it through the release (h7, h9).
- The thirds fold was not tried (it needs a passing half fold first; the cloth screen's analytic thirds start spread to 0.405).
- Cost with cloth contact on: 33-44 ms/step for the 702-vertex towel (pads only, no body).

Next: keep fine 0.01 / cap 4 N / slide-out release; stop the drag (pinch nearer the crease side so the
flap has slack, or a slower flip, or hold the near edge with the other hand's palm, which the text does not forbid);
then rig the thirds from the saved half-fold state (prog `thirds`, `init=<run>_end.npz`, same mesh params). Conversion
also needs: a flat start (adaptation; there is no settled crumpled state for cloth_graded), E3 / E4 / X1 / X2 replaced
or re-gated, the rubric's grid-based long-edge alignment rewritten for a graded mesh (hem_y0 / hem_y1 landmarks), and
fakes on the real mesh.

## Rig 1 (2026-11-21, MuJoCo 4.0.1, body v4 not used): not ready for L1

Rig `ft_fold.py` (programs grip / spread / half / thirds / chain; run with
`run.sh ft_fold.py <tag> key=value ...`, summaries `ftsum.py`, edge positions `ftedge.py`; runs in
g*, gb*, gc*, gr*, fh*, ft*). The task towel 0.46 x 0.28 m as a32_cloth (cloth_contact
ON, gamma 1/s) flat on the table top (a plane at z 0.74; every run reports vertices that left the table polygon), two
disc-pad pinches (clothpinch.py) plus a wrist-roll hinge (`PinchR`, about the carrier's local x),
force caps, no glue. Solver block as the cloth tasks (implicitfast, CG 300, elliptic, impratio 10, noslip 10, air).

Findings, each from runs:
1. **Mesh symmetry decides the pinch.** cloth_graded alternates triangle diagonals by (i + j) parity, so a mesh with an
   ODD number of cells across is not mirror-symmetric: with coarse 0.02 (23 x 14 cells; fine 0.015 gives NO refinement,
   since round(log2(0.02/0.015)) = 0) the right pinch held and the left lost the cloth in every grip test (gb0-gb5); turning
   the towel 180 deg swapped them (gb6-gb8). With an even cell count (coarse 0.01533 -> 30 x 18 cells, 589 vertices,
   uniform 1.53 cm) both sides behave the same (gc0-gc3). Use an even count in the task mesh.
2. **Edge-push gather pinch at the far edge, pad axis between two vertex columns: 9 of 9 perturbed starts held** through
   lift 8 cm + 90 deg wrist roll + 8 cm carry (grH_s0-s8; 13-17 N summed pad normal). Squeeze axis y, the outer pad 4 mm
   beyond the far edge ON the table, the inner pad on the cloth 4.6 cm in (gather 5 cm), press 2 N, dip 2 mm, close 1 s.
   Without the column snap 2-3 of 4 (grA-grD); a side gather (squeeze along x) 0.8-4 cm from the free edge fails (g1-g3,
   fhw1-w4).
3. **Half fold (E5 shape) reached in 4 of 5** (nominal + seeds 0-2; seed 3 fails: align 40 mm, not settled): arc about
   the material midline (current position) at radius 0.85 d (slack, so the near half is not dragged: near edge moves
   <= 1 cm), 180 deg wrist roll synced to the arc angle (without the roll the far-edge strip folds back: align 48-80 mm,
   fh9, fh12, fh13, fh22), land 2 cm high. End: ratio 0.44-0.50, rect 0.88-0.94, long 0.46-0.47, short 0.13-0.15, edge
   align 4.6-27 mm, settled, nothing off the table (fhH_s-1..s2).
4. **But the release is not clean (the blocker).** After the 180 deg roll the flap leaves the pinch over the top of the
   crease-side pad, so the opened pads are wrapped: they cannot open (gap 5-9 mm of 50), carry the folded edge ~10 cm up
   and it drops off when they move away (zmax 0.10-0.13 m in every fhH run). Tried: open to 0.5 and slide out sideways
   along the fold line past the side edge (fhs1-s4: releases one hand of two in 3 of 4); 90-135 deg roll + slide out or
   lift (fhr1-r4: worse, wraps too). Not tried: release in the air near theta 150-170 deg and let the flap fall; un-roll
   while withdrawing; a thinner (finger-like) pad.
5. **Thirds: not shown.** From fhH_s0's half fold, the right end (edge-push gather across both layers, squeeze x, 180 deg
   roll about the fold line u = +L/6) goes over: ratio 0.50 -> 0.385, but its release drags it back (ftt1 end 0.475);
   with both ends ratio 0.24, >= 4 layers on 29-37 % (needs 70 %), rect 0.66-0.80 (ftt2-ftt4). 10-14 min wall per run.
6. Not done: spread (E3 / E4) and chain programs exist but were not run; the flat-start adaptation (a crumpled start
   needs an offline-settled heap and a heap-to-flat rig) and the rubric/fakes conversion (pending_objects -> objects,
   graded-mesh landmarks) are still open; v4 reach not re-checked (far corners were class B on v3).

## Rig 2 (2026-11-22, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft_rel.py` = rig 1's ft_fold.py with the half fold split into flip and release
(`save_land=1` writes the mjData state at the landing to `<run>_land.npz`; `load_land=<npz>` runs only a release from
it), new release modes (`rel=tuck | unroll`), `diag=1` (pad contact dump at the landing), `snap_*` frames. Run
`run_ft.sh ft_rel.py <tag> coarse=0.01533 k=0.85 rot=1 land=0.02 ...`; summaries
`ftrel_sum.py <tags>`; cloth around each pinch `ft_landgeo.py <run>_land.npz`. Runs
(L0, U1-U4, P1-P4, Q1-Q4, R1-R4, R2_s0-s3, S4).

1. **v4 reach** (taskkit.reach.classify, current body): heap A/A, far corners B/B, near corners A/A, third ends A/A
   (same classes as v3). The R2 config below puts the flat towel at cy 0.20 (far corners at
   y 0.34, 3 cm further than reach.yaml's 0.31): re-check that point before relying on it.
2. **The "wrapped release" is a jam, not a drape.** At rig 1's landing (L0 = fhH nominal; reproduces fhH_s-1: R pad
   stays ~20 N, gap 8.6 mm, edge carried 10 cm up) the cloth pushes each pad only along +-x and +-z (the disc RIM), none
   along the squeeze axis y (diag: net cloth force on the R crease-side pad (-5.7, 0.1, -11.8) N, outer pad (11.9, -0.1,
   6.6) N, rim penetrations up to 4.8 mm). The two vertex columns that straddle the pad (snapx=2: x +-7.7 mm, 15.3 mm
   apart) are narrower than the 16 mm disc, so the inextensible mesh is a tight sleeve round the rim and rim friction
   (skin mu 1) blocks the opening slide (pad servo cap 16 N). Tuck / un-roll / sideways exits from that state do not
   unjam it (U1-U4: hands jerk free late, end align 36-40 mm, far edge 3.5 cm short).
3. **A pad narrower than the cell opens.** r 6 mm discs (12 mm face < 15.3 mm columns; P1, P4) or the pad axis ON a
   column (snapx=1, r 8: P2) open in <= 0.4 s on 8 of 8 hands (r 8 between columns: 1 of 2 hands in L0). With the
   un-roll release (open 0.5 s; roll back 20 deg so the crease-side pad sinks under the flap while moving 1.5 cm toward the
   crease and 6 mm down; slide out sideways past the side edge between the layers; lift) and the rig 1 landing, the far
   edge ends 3.5 cm SHORT of the near edge (P4: align 34 mm); landing 3-4.5 cm further (d_over) overshoots and drags the
   towel over the table's near edge (Q1-Q4: off-table 54-93 vertices).
4. **R2 = clean half fold** (r 6 mm, snapx=2, un-roll release, towel at cy 0.20, d_over 0.015): PASS, ratio 0.446,
   rect 0.962, long 0.46, short 0.13, align 13.6 mm, settled, nothing off the table; both pads open by +0.4 s and leave
   without lifting the cloth (cloth zmax during the release 4.3 cm = its height before opening; L0: 11 cm); near edge
   not dragged (y 0.060 -> 0.064). Still a 2.8 m/s transient at the opening (stored rim penetration) and a 3.4 cm bump
   left at the end (zmax_end). **Seeds: 3 of 5 PASS** (nominal; s2 align 7.1 mm rect 1.0; s3 align 18.4 rect 0.893, the
   seed rig 1 lost); s0 / s1 FAIL: both pads open but one crease-side pad keeps 6-17 N of cloth on it and the sideways exit
   drags the towel over the near edge (off-table 136 / 43, align 52 / 68). snapx=1 with r 8 (R3) passes nominal (align
   15.9) but loses the grip on seeds 0 / 1 (nothing lifted).
5. **For the task / policy:** a finger wider than the grip-zone cell spacing jams the same way. The body's finger capsules
   are 16.6-19 mm against the 1.53 cm task mesh: either grip-zone cells <= ~1 cm (0.75 cm zones were unstable
   with cloth contact, fold-by-pad rig) or a pinch on a vertex column. Thirds, spread, the crumpled start and the rubric conversion
   remain as in rig 1's list.

## Rig 3 (2026-11-22, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft_rel.py` (rig 2's) with three opt-in additions (defaults unchanged): `diag_t=t1,t2,..`
(per-pad flex contacts at those times after the landing: axial position on the disc, radial direction, force),
`relax=<N> relax_T=0.4` (lower the pinch force to <N> before opening), and `rel=unroll` now also in the thirds stage
(relax + open + un-roll toward the fold line + slide out along -y between the layers + lift). Reach script
`ft_reach_cy20.py`. Runs D*, X1*, M2*, Y1*, Y2*, N45*, W1*, T1*;
summaries `python3 ftrel_sum.py <tags>`.

1. **v4 reach at cy 0.20** (taskkit seated_reach solver, current body): far corners
   (+-0.23, 0.34, 0.745) and the rig's far-edge grip (+-0.19, 0.345) are class **B** (arm alone 62-65 mm short; trunk
   flexion 13.5-16.8 deg with 5-6 deg rotation per hand; shoulder 0.77 m away), third ends (+-0.23, 0.13) class A.
   Both hands at once (no rotation) is not checked.
2. **Why seeds s0 / s1 fail (diag at the R2 landings):** one pad keeps cloth after the opening. s0: the L pads JAM (gap
   4-6 mm, 15-20 N rim contacts: the gathered accordion hooks the top of the crease-side pad's inner rim and the bottom
   of the outer pad's inner rim; the later un-roll jerks them free at 3 m/s) and the R OUTER pad keeps a sleeve (cloth
   contacts all round its rim, 6-14 N); s1: the R outer pad keeps a 6-7 N sleeve through un-roll, side exit and lift,
   then the park move drags the towel. In every failing run of this rig it is the R outer pad (the one that pushed
   the free hem into the pleat), plus the s0 L jam.
3. **Exits tried, none robust (5-seed counts):**
   - straight out along the pad axis (-y, X1): drags, worse on both seeds;
   - relax the pinch to 1 N for 0.4 s before opening (Y1): nominal align 10.7, s1 4.0 (rect 0.997), s3 12.0 PASS,
     but s0 still fails and s2 now fails (align 37): **3 of 5**, the same count as R2 with different seeds, i.e. the
     outcome is chaotic, not fixed by the relax;
   - un-roll 45 deg (Y2_s0), reversed roll (W1: align 14.5-15.5 but the cloth is lifted to 10-11 cm and 1-17 vertices
     cross the table edge): fail;
   - min_gap 2 mm (M2): the pads open cleanly, but the L grip drops the corner mid-flip on both seeds (no hold);
   - outer pad on the cloth (e_out -0.008, E8): s0 PASS (align 16.7) but only because the L grip dropped the corner
     before landing; the crease-side pad then holds 22-29 N after opening; s1 fails. Not a fix;
   - a deeper press while un-rolling (out_dz -0.015, Z1 from the s1 and N45 landings): fail (align 120 / 43);
   - r 4.5 mm pads (N45, 9 mm face): s0 / s1 / s2 release clean (both pads free in <= 0.4 s, cloth not lifted:
     zmax 2.8-4.2 cm), s1 PASS (16.3 mm), s2 PASS (24.4 mm), s0 align 31.7 (the far edge lands 31 mm SHORT: d_over
     needs ~+0.015 for this pad), but NOMINAL now fails with the same R outer-pad sleeve. Pad size alone does not fix it.
4. **Thirds, first runs with the ported release** (relax + un-roll + -y side exit; r 6 mm; from the clean Y1_n / Y1_s1
   halves, 7-10 min wall): the R end goes over on s1 (ratio 0.498 -> 0.357) but only partly on nominal (0.464 -> 0.428);
   the L end then goes over (ratio after L 0.195 / 0.177, inside E6's 0.12-0.22 band) with rect 0.76 / 0.65 and >= 4
   layers on 12-15 % only; the L OUTER pad keeps 8.6 N through its release (same failure as the half) and the park move
   drags the stack open (final ratio 0.42 / 0.36, off-table 332 / 67). FAIL; the thirds need the same outer-pad fix.
5. **What is left (unchanged from rig 2 except item a):** (a) a release that frees the OUTER pad every time: next to
   try is opening the outer pad first (thumb first: separate f / b close commands) while the crease-side pad presses the
   fold, then the inner one (e_out < 0 and a deeper press were tried: no); then 5 seeds with one config; (b) thirds to E6; (c) spread (E3 / E4) and the crumpled-start adaptation; (d) the task conversion
   (even-count mesh, pending_objects -> objects, flat start + rubric change for E3 / E4 / X1 / X2, graded landmarks, fakes).

## Rig 4 (2026-11-22, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft_rel.py` with new opt-in keys (defaults unchanged):
`pad_style=box` (each disc becomes a flat skin plate, an earlier finding; `box_w` = its half width along x, `pad_r` = its half
height), `psolref / psolimp / pprio` (pad contact), `dt` (timestep), `thumb=1` (thumb-first release: the OUTER pad opens
alone over `thumb_T` while the crease-side pad keeps pressing, then the usual release; in the thirds the outer pad is f for
the R end and b for the L end), `diag_stage`. Wrapper `r2.sh <tag> key=value ...` = rig 2's R2 config.
Runs B0-B4*, H1*, H2*, G12*, W25 / W30 / W40*, C8*, T2*; summaries `python3 ftrel_sum.py <tags>`.

1. **Box pads do not fix the half fold.** From the disc landings (B0_s0 / s1) the pads open but the run still fails (align
   47 / 87, cloth carried to the park). Full runs: at dt 0.002 and the skin contact the box loses the corner during the flip
   (B1: 13 N at the grip -> 1-3 N by mid-flip; align 84 / 49); with the box-pad contact recipe (dt 0.001, solref 0.002, the cloth's
   solimp, priority 2: B2) the grip holds (12-16 N at the landing) but the gather stays an 18 mm thick bundle, one corner
   still drops on nominal and s0 keeps a sleeve on the R outer pad (align 61 / 46); tall narrow plates (10 x 24 mm) lose
   the grip at the flip start at dt 0.002 (B4) and make the cloth jitter / leave the table at dt 0.001 (B3, off-table 203).
2. **Thumb-first release from the 5 R2 landings (H1): 3 of 5** (s0 14.9, s1 6.7, s2 9.5 PASS; nominal 68, s3 31 FAIL).
   It fixes both seeds that failed before (R2_s0 / s1) but breaks nominal and s3. With relax 1 N first (H2): nominal 22.0
   and s3 11.1 PASS, s0 FAIL (44). Every release variant so far gives 3 of 5 with a different set of seeds.
3. **Why (ft_landgeo + diag on H1_n):** the gathered strip is wound round the pads, not stacked between them. The pads
   are 12 mm tall and closed to a 0.7 mm gap (one compressed layer) while the rows are 15.3 mm apart, so the hem row lies
   ABOVE the pads (z +9 mm), the next row BELOW (z -6 mm), the next above again: the second pass has to go round one pad's
   outer face, i.e. a band of cloth round that pad's rim (H1_n: R outer pad 20-24 N of rim contacts from +x, -x and -z
   while its net force is ~1.5 N; H2_s0: the same band on the L crease-side pad, 25-30 N). A band can only leave along
   the pad axis, and which pad gets it changes with the seed: so no opening order or exit path is robust.
4. **min_gap 1.2 mm + thumb-first, full runs (G12):** the grip now holds through the flip (rig 3's 2 mm lost a corner),
   but the landing has the same winding (ft_landgeo G12_n) and a band is on a pad in EVERY run (R outer 5.6-18.9 N
   >= 0.8 s after opening; the edge is lifted ~6 cm before it drops). End checks: nominal 15.4 and s0 23.7 PASS (the band
   slid off late), s1 35.5 and s2 55.5 FAIL, s3 8.2 PASS (no band): 3 of 5. A smaller gather (2.5 cm, W25) gives no
   grip at all (the edge is pushed and does not buckle into the pinch). Across R2 / H1 / H2 / G12 a run passes exactly when
   no pad keeps a band.
5. **Half fold 5 of 5 with one config (W40, full runs): R2 + gather 4 cm + min_gap 1.2 mm + thumb=1.**
   - End checks: n / s0 / s1 / s2 / s3 all PASS: align 27.2 / 16.8 / 4.8 / 29.3 / 21.8 mm, rect 0.96 / 1.00 / 0.94 /
     0.93 / 0.90, ratio 0.46-0.50, long 0.46, short 0.13-0.15, settled, 0 vertices off the table.
   - No pad keeps cloth after opening on 4 of 5 (<= 0.1 N; cloth zmax during the release 4.6-5.6 cm = its folded
     height). s3: the L pad keeps 11.5 N and lifts the edge to 9.9 cm before it drops.
   - Pad forces peak at 19-30 N.
   - Margins are thin: two aligns of 27-29 mm against 30.
   - The landing is still wound (ft_landgeo W40_n), so the cleaner fix remains a gather whose rows stack between the
     faces.
   - Gathers of 2.5 / 3 cm do not grip (W25 / W30: the edge is pushed and does not buckle). The outer pad on the hem
     (e_out -8 mm, C8) loses the corners.
   - Run: `r2.sh <tag> gather=0.04 min_gap=0.0012 thumb=1 [seed=k]`.
6. **Open for L1:**
   - thirds: T2_n / T2_s0 from the W40 halves FAIL. The R end goes over (ratio 0.34-0.37), but its hand lifts the
     stack to 12 cm. The L grip on the 2-layer end gets only 1.4-2.4 N with the 4 cm gather. End ratio 0.24-0.28, rect
     0.58-0.69, 291-362 vertices off the table;
   - spread (E3 / E4);
   - crumpled-start adaptation;
   - task conversion (rig 3 item 5 d).

## Rig 5 (2026-11-22, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft_rel.py` with new opt-in keys (defaults unchanged):
`ref_gather` (the gather the mesh refinement was built for, so a thirds run from a W40 end state can use another gather),
`park3=1` (park each hand right after its third, clear of the other end's flap), `out3_d / out3_dz / unroll3 / uside3`
(thirds-only overrides of the release moves; -9 / -1 = same as the half), `min_gapR / min_gapL` (per-hand stop).
Runs D20*, D25*, T3*-T8*. Summaries: thirds `python3 ft3_sum.py <tags>`,
half `python3 ftrel_sum.py <tags>`.

1. **Half-fold align margin: d_over does not widen it robustly.** The far edge lands 27-29 mm SHORT on W40 n / s2
   (signed far-minus-near y). d_over 0.025 (D25): n overshoots (-24 mm, align 25.5, near edge dragged +12 mm), s2 14.6.
   d_over 0.02 (D20): n 14.3, s0 15.7, s2 16.7 PASS but s3 FAILS (33.3) and a release band (>= 0.8 s after opening)
   is back on 3 of 4 runs (s0 R 11.5 N, s2 R 16.7 N, s3 R 26.7 + L 11.1 N; W40: 1 of 5). The landing gain is
   ~4 mm of far-edge travel per mm of d_over, so seed scatter dominates. **W40 (d_over 0.015) stays the 5/5 config.**
2. **Thirds grip: better with a 5 cm gather on the stack, not solved.** From the W40 halves, gather 5 cm (ref_gather
   0.04) closes on the 2-layer L end at 9.8-15.2 N in 7 of 8 runs (T7b 1.5 N; 4 cm: 1.4-2.4 N in T2). With min_gap
   0.7 mm on L it holds through the flip in 3 of 6 runs (T5a / T5c / T6b; lost in T3 / T6a / T7a); at 1.2 mm (T4) it
   is lost mid-flip.
3. **Thirds release: still the blocker (all FAIL, nominal only).**
   - min_gap 0.7 mm on R (T3, T5a, T5c): the crease-side pad (b) keeps an 11.5-13.6 N band through the park move and
     carries the stack (off-table 61-343).
   - min_gap 1.2 mm on R + thumb-first (T4, T6a, T6b): the R pads come free (<= 2 N), the R end goes over (ratio
     0.31-0.35, thick4 0.10-0.20), but the SIDE EXIT along -y (along the fold line) drags the whole stack: near edge
     y 0.072 -> 0.005 during the slide (T6a), then the lift takes the flap to 11-13 cm and it falls back when the hand
     parks (park_R ratio 0.50: the R third is undone). Pad force is not a carrying indicator here (a draped flap weighs
     < 0.1 N). With the release move toward the crease (T4: out_d -0.015, out_dz -6 mm) the b pad also catches 7 N.
   - L end (T5a / T5c / T6b): goes over to ratio 0.30-0.39, then a band on the L pad (9-25 N) drags it back.
   - Likely reason for the side-exit drag (not verified): the 5 cm gather is a ridge running along y, so sliding the
     pads along y slides them along the ridge, which winds round them (as in the half fold, rig 4 item 3).
   - No side exit (T7a / T7b, uside3 0): the R pads come free (<= 1.5 N) but the 6 cm lift still raises the flap from
     7.5 to 11.5 cm (it hangs over the top of the crease-side pad at 0.5-0.7 N, as rig 1 saw in the half) and it falls
     back at the park: the flap is laid but not left.
   - A 3 cm pad-axis move either way before the lift (T8a out3_d +0.03 / T8b -0.03, uside3 0, R only): same; the
     flap (~0.1 N) rests on the crease-side pad at 0.1-0.2 N, rises to 11 cm and falls back at the park (ratio
     0.32 -> 0.47-0.49).
4. **Open for L1:** a thirds release that leaves the laid flap (it ends on top of the crease-side pad: lay it lower /
   open before the landing / tilt the pads out from under it), then L the same, seeds s0-s3 from W40_s*_end.npz, a chain
   run (per-hand min_gap and the 5 cm thirds gather switched at run time via m.jnt_range), spread (E3 / E4), crumpled
   start, task conversion.

## Rig 6 (2026-11-22, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft_rel.py` with new opt-in keys (the compiler now declares
`angle="radian"`, no angle attribute is used so nothing changes; one default-path change: the thirds' side-exit length
is measured after the flip, not before). Wrapper `t3.sh <tag> key=value ...` (rig 5's thirds base
from W40_n_end.npz), summary `python3 s3.py <tags>`, runs and frame grids
(A0, B1-B2, C1-C2, D1-D2, E1-E2, F1-F2, G1-G2, H1-H2; all nominal, R end only, all FAIL).
New keys: `save_land3 / load_land3` (state at the end of the first end's flip), `th3_end`, `land3`, `y3`, `out3_T`, `up3`,
`open3_T`, `pre3_up`, `both3=1` (both hands on the end's two corners; `iy3`, `cross3`, `snapy3`), `hold3` (N; the other
hand presses the middle third with open pads; `hold3_dx`), and carrier command / force lines in `diag_dump`.

1. **Why the laid flap "rests on the pad" (frames A0_grid.png, C1v_grid.png): it is never laid.** The landing is a taut
   tent 5.5 cm high with the pads inside it. Two causes, both measured:
   - the stack slides: the end grip's inner pad drags the whole strip +2 cm (the fold line u = L/6 is at x 0.078 before
     the grip and 0.098 when the arc is planned), then the flip pushes it back 3.5 cm (0.060 at the landing). The pads
     land where planned (command -0.012, reached, carrier force < 0.5 N), but only 7 cm from the fold line with a
     10.7 cm flap;
   - the 12 mm pads at the middle of a 14 cm wide 2-layer end do not carry the end as a flap: the corners trail and
     the end arrives as a bundle round the pads (C1v).
   So no exit path can work from this landing: a 10-18 cm pad-axis exit away from the crease (A0, B1, B2) carries the
   tent or the whole strip (centroid x -0.12 to -0.15), and a shorter / lower arc (C1 k3 0.6, d3_over -0.035, land3
   1 cm; C2) crumples the end and drags the strip 13-19 cm.
2. **Both hands on the end's two corners (both3=1, the half fold's recipe turned 90 deg; D1-D2, E1-E2):** the end now
   lifts as a clean flap (D2_grid.png, 4.0 s), but at min_gap 1.2 mm the far-corner hand (on the half fold's crease)
   loses it at th ~90 deg and the flap piles up; at 0.7 mm with the corners 5.5 cm in (E2) both hold to the landing
   (still a 6 cm tent: the stack slid as in 1), then both crease-side pads keep a 13-22 N band and the strip is carried.
3. **Holding the middle third down with the other hand (hold3=6 N, open pads 4.5 cm inside the fold line; F, G, H):
   the stack stops sliding** (near edge 65 -> 64-68 mm through the grip, the flip and both exits; before: 5-72 mm),
   which is how a person folds one-handed. But with the stack anchored the R grip is pulled out mid-flip in all 6 runs
   (th ~110-120 deg; crease-side pad 21-28 N, outer pad -> 0) for k3 0.8 / 0.72 / 0.64 and min_gap 1.2 / 0.7 mm; the
   flap then springs back flat (G: ratio 0.49) or stays a bundle (H1). Not explained yet: with k3 0.64 the flap is
   slack (G1_grid.png, 5.6 s), so it is not the arc radius; the load is on the crease-side pad alone, which fits
   cloth wound round that pad as the wrist turns (rot 1.0), not a taut flap.
4. **Open for L1:** the thirds still (grip that survives the flip with the stack held: try rot3 < 1 so the wrist does
   not wind the cloth, a slower flip, a wider box pad, or both3 + a table-edge / forearm hold), then the L end, seeds,
   chain run, spread, crumpled start, task conversion. Reach for a holding hand at the strip's middle and for both3
   (a hand crossing to the other end's corner) is not checked.

## Rig 7 (2026-11-22, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft10.py` = a copy of ft_rel.py (rig 6's keys kept; rig 2's file untouched) with new opt-in
keys: `rot3` (wrist-roll fraction in the thirds, -1 = rot), `cross3L`, `adapt3` (pad height from the local layer count:
a layer counts only if it has vertices on both sides of the pad axis), `save_park3 / load_park3` (state after the first
end's park: run the second end alone, ~3 min), both3 `save_land3 / load_land3`, end npz now carries MAT. Wrapper
`t3.sh <tag> key=value ...` (rig 6's thirds base), summary `s3.py <tags>`, frame sheets `grid.py`
(snap=1, MUJOCO_GL=egl), vertex views `vplot.py`. Runs X1-X12, Y1, Z1-Z9.

1. **Rig 6's mid-flip grip pull-out is the wrist turn.** X1 (F1 + diag_t): the crease-side pad load rises 11 -> 25 N as
   the end lifts and every contact is on the pad RIMS (the cloth is wound round the pads, rig 4's finding), the outer
   pad's -> 0. With the 180 deg roll the turning pads unwind the cloth out of the pinch (rig 6 6/6). rot3=0.5 keeps it to
   the landing (X2, 16 N); **rot3=0 keeps it in every run (X3-X12, Z6-Z7: 6-17 N at the landing)**: the hand carries
   the end up and over palm-down with the cloth hanging under the pinch (a person does not turn the hand over either).
2. **Release: open in the air.** With rot3=0 the opened pads stay wound when they open at the table (X3: th 180, land
   2 cm, 20 N) but come free when the cloth hangs: pads 3.5 cm above the table (land3 0.035, X5) or at th 160 (X4/X6):
   0 N within 0.4 s. A straight lift then catches a light fold (0.1 N) that the park drags (X9); **sliding the open pads
   3 cm away from the fold first, then lifting, is clean (X11: unchanged by the park)**; a side exit along the end drags
   the stack (X12).
3. **One hand at the end's middle carries a bundle, not a flap** (with or without the hold3 hand): it lands as a heap
   (X4-X6: ratio 0.33-0.37, zmax 7-10 cm). **Both hands on the end's two corners** (both3, pads 4 cm in from the side
   edges; 3 cm: a pad stays wound, X7) with a taut arc (k3 1.0; 0.8 / 0.92 crumple or wind: X8, X10) lay the R third:
   **X11 nominal: grips 13-16 N, release 0 N, after R ratio 0.344 (ideal 0.333), rect 0.895, thick4 0.24 (ideal 0.5),
   long 0.33, nothing dragged.** The flap still arrives puffy (zmax 6.6 cm): the 2-layer strip is a 4 cm tube after W40.
4. **Not robust yet:**
   - seeds (R end): s0 (Y1_s0) far-corner pad closes at 3.3 mm (thick bundle) and stays wound after opening (20 N),
     strip dragged; s2 (Z1_s2) lays the R third but the far-corner pad keeps 14.5 N after opening -> undone at the park;
   - L end (from Z1_n_park3.npz): W40_n's top layer is folded back at the L end's near side (layer edge at y 0.126 vs
     0.076), so the near-corner pad at 2-layer height closes on air (Y1_n, Z1_n, both hand assignments). adapt3 fixes the
     grip (Z6/Z7: 14-15 N both, landed at x +0.025) but the far-corner (crease) pad stays wound at the release
     (19.7 / 22.7 N) and the park drags the stack. From the saved L landing (Z8_n_land3.npz) four exits all fail the
     same way: both pads open at once (Z8), un-roll 27 deg (Z9 / R2), slide toward the fold instead (R1): the L hand's
     OUTER pad (the one that pushed the end into the pleat) jumps to 25 N as it opens and keeps 16-26 N (a cloth band
     round its rim, rig 3's sleeve), so it drags the stack wherever it goes.
   So the open problem is the outer-pad sleeve at the release (nominal R end free; L end, s0, s2 wound). It is the
   1.53 cm mesh vs 12 mm pads (rig 4: rows alternate above / below the pads), not the fold motion.
5. **Open for L1:** a release that frees the outer pad on every end and seed (untried: open the INNER pad first and
   keep the outer still, then slide the carrier out along the pad axis away from the fold; a finer grip zone so the pinch
   squeezes instead of winding, i.e. the task mesh's refine at the end corners with an even cell count; taller box
   pads), the L end on top of the
   R third, seeds s0-s3 from W40_s*_end.npz (pass `seed=k init=...W40_sk_end.npz`), then the chain, spread, crumpled
   start, task conversion. No rubric change proposed (the text and reading 3 allow both hands per third).
6. **v4 reach kills both3 as rigged** (`ft_reach3.py` -> ft_reach3.json, taskkit.reach solver,
   palm-down pinch, squeeze along x, +-60 deg about the palm normal): the end's own hand at its corner (x +-0.21) A, both
   landings (x -+0.02, z 0.79) A / B, but **the other hand crossing to the end's corner (x +-0.21, y 0.105) is D** and the
   top of the arc (x +-0.08, z 0.86) C*. So the two-hand thirds needs the strip slid toward the midline first (a person
   pulls the folded strip closer / sideways before each third: a scene-free motion, but a new rig step), or one hand per
   end with a wider grip (a finger-row plate, box_w ~3 cm; rig 4's box pads lost corners at dt 0.002, held with the box-pad
   recipe), which is what the text describes. rot3=0 + open in the air + slide-away exit carry over to either.

## Rig 8 (2026-11-22, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft11.py` = a copy of ft10.py (rig 7's file untouched) with new opt-in keys: `ob3` now also
flips the both3 thumb-first pad (1 = the INNER pad opens first), `out3_first`, `side3_m`, and a palm plate (`press3` N z-force
cap, `press3_at`, `palm_wx/wy/hz`, `palm_zb`, `press3_dT`, `press3_hz`, `press3_only`; states saved without the palm load
into the palm model). Wrapper `t4.sh <tag> key=value ...` = rig 7's Z8 keys (the L end alone from
rig 7's R-third park Z1_n_park3.npz; `load_land3=` / `load_park3=` empty = from the landing / from W40_n), summary `s3.py`.
Runs V1-V2, W1-W7, R7a-d, A1, B1-B2, P1-P2, Q1-Q4, N1-N2.

1. **Reach: both hands on one end's corners IS a body motion (all A).** Rig 7's D for the crossing hand came from the
   requested finger direction (`f` pointing back toward the body midline, i.e. the hand turned round). With a palm-down
   pinch whose fingers point forward (+y; thumb medial, so the squeeze runs along x like the rig's pads) every both3 point is
   A, arm only, for both ends: crossing hand at the other end's near corner (x +-0.21, y 0.105), own hand at the far corner,
   arc tops (x +-0.08, z 0.86), landings (x -+0.02, z 0.79) (`ft_reach5.py` -> ft_reach5.json; the
   fingers-along-x variant pointing away from the body is A too). One hand at the end's middle (finger-row grip), its arc
   top / landing, and a crossing hand at x +-0.15 / +-0.12 are A as well (ft_reach4.json). No strip slide needed. Arm-arm
   clearance is not checked by the per-contact solver (the forearms do not cross in plan view: crossing wrist ~(+-0.13, 0.06),
   own wrist ~(+-0.22, 0.09)).
2. **The L flip dragged the whole stack because the flap swept across the R third's hump.** From Z1_n_park3 the middle panel
   moved 12 cm +x and 8 cm toward the body during the L flip (W1 landing state; W2 d3_over -0.03 and W3 k3 0.85 the same):
   the R third lies as a 6.6 cm hump at x -0.03..0.09 (its flap is bunched to ~12 cm) and the descending L flap rubs across
   it. **A higher arc (hs3 1.6) lands the L flap in place** (W7: middle panel moved 2.6 cm; W6 with land3 0.07: 4.4 cm).
3. **L release from the W7 landing (land3 0.035):** opening both pads at once leaves 2-3 N bands and the lift snaps them
   (W7); **inner pad first, slow (thumb=1 ob3=1 thumb_T 0.8 open3_T 1.0) leaves <= 1.4 N** (R7a), outer first 3-5 N (R7b).
   The flap then stands up to 12 cm and the default park path (lift 6 cm, then sideways) sweeps it off (R7a/b: ratio 0.21 ->
   0.34). **Lift 14 cm before parking (up3 0.14): kept** (R7c, R7d: park = release state). R7d (+ out3_d 0.05): **both
   thirds laid, pads free, nothing dragged: ratio 0.218 (band 0.12-0.22), but thick4 0.40 (needs 0.70), rect 0.64 (0.85),
   align 82 mm (30), zmax 83 mm**: the letter fold forms but is not neat, so E6 still fails.
   Opening higher (land3 0.07) frees the pads without the sleeve on both ends (B2 R end: 0 N, park unchanged, but zmax 92
   mm; W1/W2 L end: 0 N at the park) but the L hand's outer pad snaps off at 19.6 N and whips the flap (W1, W4 relax 1 N +
   slow open, W5 inner first: all undone). `relax` does nothing here: the 12 N pad loads are held by the joint stop (min gap
   0.7 mm < the cloth's contact thickness), not by the actuator.
4. **R third is fragile and bunched.** X11's landing + d3_over 0.02 (B1): the crossing hand's pad keeps 12.9 N after the
   thumb opening, the park drags the towel 30 cm. X11 / B2 land the flap as a hump (66 / 92 mm, flap ~12 cm long): the
   pleat the edge-push gather makes (~4.6 cm of cloth) drops in a heap under the pads. Small gather / overreach: see N1/N2.
5. **Palm press (rig palm plate, "a hand may smooth the folded towel flat") does not flatten the hump:** 6 N on the
   fold-line middle missed the hump (P1: 66 -> 61 mm); thin 12 mm plate at 10 N: cloth vertices pop through the plate (flex
   vs box contacts only at vertices) and the plate carries the towel away (P2); 6-12 N on a 4 cm plate: the cloth jitters
   (1-6 m/s) and never settles (Q1/Q2); 4 N to 12 / 20 mm above the table, 2 s descent: stable, hump 66 -> 58 / 57 mm, it
   springs back (Q3/Q4). Excess material, not air.
6. **L end first does not work on W40_n:** the near-corner pad (crossing hand) closes on air (W40_n's top layer is folded
   back at the L end's near side; adapt3 clips at 8 mm), only the far corner lifts, no third (A1).
7. **Open for L1:** a neat letter fold (E6: thick >= 0.70, rect >= 0.85, align <= 30 mm): the half fold already enters at
   align 27 mm and a 3.9 cm tube (W40_n), the R third bunches into a 6.6 cm hump. Next: a grip that does not pleat ~4.6 cm of
   cloth into the pads (smaller gather, N1; or a corner pinch from above with the thumb under the corner), laying the pleat
   flat before opening (N2), smoothing / re-squaring the half strip before the thirds, then the chain (R: X11 keys, L: W7 +
   R7d keys, `hs3` is global: an L-only override is needed), seeds s0-s3, task conversion.

## Rig 9 (2026-11-23, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft12.py` = a copy of ft11.py (rig 8's file untouched) with new opt-in keys: `one3=1`
(`stage_third3`: ONE hand per end as text.md, the other hand holds the towel), `thumb_w` (narrow thumb pad), `ncol3`
(pleat ridge on a mesh column, `CELL` = 1.533 cm), `anch3` + `anchor=-1` (finger pad stays, the other pad pushes the end
edge), `hold3` now force-capped (the holding hand's z down-force limited to hold3 N), `hold3_x1` (hold on the far third),
`hold3_fl` / `hold3_in` / `hold3_out` / `hold3_up` (hold with a pad face on this end's fold line, unload, slide out along
the fold line toward the body), `dmat3` (arc radius from the material length, not the rippled flat distance), `slack3`,
`zg3`. Wrapper `t5.sh <tag> key=value ...` (rig 7's X11 keys from W40_n), summary `s3.py`, frames
`grid.py`. Runs A1-A2, B1-B8, S1-S2 (R end only, nominal W40_n; 12 runs, all FAIL E6).
State on entry: rig 8's best chain (R7d) is NOT a letter fold (thick4 0.40 / rect 0.64 / align 82 mm); the open problem
is the bunched flap, not the L-third exit.

1. **Root cause found (control S1 vs S2, same motion, same pads): the half-folded strip cannot be cross-folded flat in
   this cloth model.** A single-layer 46 x 14 cm strip (S1) folds its R third over cleanly: at the landing the flap lies
   flat on the middle third (z 6-8 mm over u 9-17 cm, fold at u 6.3-8 = the fold line, third_R ratio 0.604 of 0.667,
   rect 0.992). The 2-layer W40_n strip (S2, B3) with the identical grip, arc and hold stands as a 6-8 cm arch (row
   v -0.109: z 23 -> 78 -> 65 -> 49 mm with every cell fully extended; kinks at u ~5, ~14, ~20 cm, not at the fold line
   7.67). The cloth is edge-equality triangles: inextensible AND shear-rigid. The half fold's crease is a U channel (two
   layers 4 mm apart joined along v = 0); bending it about the cross axis needs the layers to shear past each other by
   ~pi x thickness (1.3 cm per 180 deg), which a shear-rigid sheet cannot do, so it kinks and locks like creased paper
   (the "tube", "taut tent", "hump" and "bundle" of rig 1 ... rig 8 are this). A woven towel shears freely; the model
   does not. This is consistent with every earlier rig's failures, but it rests on ONE controlled pair: S1 is also a
   fresh flat strip, while W40_n carries the half fold's ripples (3.9 cm high at its L end, 8 mm of slack along the R
   third); a synthetic, perfectly flat 2-layer strip was not tested and would separate the two causes.
2. **What did work (keep):**
   - a force-capped hold by the other hand (6 N on the far third, open pads) stops every strip drag (B1-B4, S1-S2:
     hold pads 2-3 N each, strip in place through the flip); without it a full-width grip drags the 58 g towel (A1, A2);
   - a wide "gathered handful" grip (finger row vs palm, two 8 cm box plates, symmetric close, gather 3.7 cm = 2 cells
     + 6 mm, ridge on column 1) holds 10-20 N through the flip at dt 0.002 with the default pad contact (B3, B4, S1, S2);
     the box-pad contact recipe is 3x slower and no better (A2);
   - a 2 cm thumb against a 7 cm finger row clamps only 2 cm: the end travels as a bundle (B1, B2);
   - `anchor`'s docstring in the rig is reversed (anchor=+1 keeps the OUTER pad); the finger-pad-stays variant
     (anchor=-1) grips only 3 N (B7, B8).
3. **Not solved:** release with box plates (pads keep 5-19 N after opening in B3, B4, S1, S2: the flap is pulled over the
   opening plate; the park then carries the towel) and the fold-over-the-hand-edge hold (B5-B8: the pad sliding out drags
   or lifts the towel even unloaded). Both are secondary to item 1.
4. **Routes (none is a rubric change to fit a policy):**
   (a) a shear-compliant cloth mode in the shared builder (opt-in; warp / weft inextensible, diagonals soft or absent, or
   MuJoCo's vertex-averaged flex equality), then re-run S1/S2: this is the real fix and would also help every other
   folded-cloth task; (b) a thinner contact shell for the towel only if sourced (terry compresses to ~1 mm under load;
   frustration scales with the layer offset); (c) keep the model and accept that E6's "neat" tests (>= 4 layers on 70 %,
   rectangularity 0.85) are out of reach for ANY policy here: that would be change-rule case (a)-like evidence for a
   rubric change, which was NOT filed (the rubric is right for a real towel; the asset is wrong).
5. **Not started (blocked behind the thirds):** whole chain on nominal + s0-s3, spread, crumpled start, task.yaml
   conversion (`pending_objects` -> the built towel), taskcheck. No shared-library, task, scene or rubric edits.

## Rig 10 (2026-11-23, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft13.py` = ft12.py + keys `shear` / `shear_G` (the builder's new opt-in woven shear mode);
wrapper `t6.sh`, summary `s3.py`, frames `grid.py`, probes `shear_probe.py` / `invw.py`, rig 9's S2 keys in `S2K.txt`.
Runs F1, F1s, W1-W3 (R end only, nominal; 5 runs, all FAIL E6). Half fold not re-run.

1. **Control (S2's command on a synthetic, perfectly flat 2-layer strip, `flat2_init.npz`): INCONCLUSIVE.**
   The strip lies still for 2.1 s, then blows up when the 6 N hold pads land on it (pad force 158 N, all 589 vertices
   leave the table; frames `F1s_grid.png`). The W40 half fold takes the same hold without trouble. So the control does
   not separate "crease" from "ripples"; it only shows that a flat rigid 2-layer stack is close to over-constrained.
2. **Direct test instead: same start (W40_n, ripples included), same command, only the cloth's shear law changed.**
   Opt-in `shear: woven` in `hoigenbench/sim/objects/cloth_graded.py` (warp / weft inextensible, bias edges soft ties of
   2 G, G = 10.2 N/m: terry, Krasteva & Kandzhikova 2015 Table 7; the cloth's opt-in woven shear mode).
   Shear probe: rigid sheet 0.15 deg under 1 N/m (G_eff ~380 N/m), woven G_eff 10.2 N/m. Defaults bit-identical.

   | run | keys beyond S2K | landing (pads still closed) | end |
   |---|---|---|---|
   | S2 (rig 9, rigid) | - | arch, zmax 87 mm, flap rows 60-78 mm | FAIL |
   | W1 | shear=woven | zmax 68 mm, flap rows 21-57 mm, fold at x 6.4 cm (line 7.67) | FAIL thick4 0.37, rect 0.66 |
   | W2 | + k3=0.94 land3=0.02 | zmax 60 mm, flap rows 17-57 mm (frames `W2_grid.png`) | FAIL thick4 0.23, rect 0.59 |
   | W3 | + k3=1.0 land3=0.02 flip3_T=5.0 | zmax 66 mm, flap rows 17-59 mm | FAIL thick4 0.27, rect 0.70 |

   **Reading.** The stiff arch is gone (no span standing on kinks; the fold now sits within 1.3 cm of the fold line), so
   shear rigidity WAS the cause of the arch. But the flap does not land flat: the woven sheet has no bending stiffness and
   little shear stiffness, so the 14 cm wide flap, gripped over 8 cm only, crumples as it passes the vertical (W2 frames
   6.0-6.6 s) and arrives as a 2-6 cm wrinkled heap; a slower, taut flip (W3) does not help. The two layers also come
   apart in the grip (hem row of the lower layer ends 4.6 cm short of the upper layer's in W3). The single-layer rigid
   strip (rig 9 S1) landed flat because its shear rigidity kept it a smooth developable sheet.
3. **Not solved, in order:** (a) a flat landing with the woven cloth (ideas, untested: grip the full 14 cm width with
   both layers' hems inside the pads; drag the end low over the strip (th1 / th2 small) instead of lifting it to the
   vertical; G at the top of the sourced range 11.5 N/m changes little; bending needs `variant: elastic`, which the
   body's solver refuses); (b) release (pads keep 2-6 N after opening, the park drags the towel: cxy moves 12-19 cm in
   W1-W3); (c) the hold's exit wrinkles the far third (W2 frame 9.0 s); (d) L end, chain, seeds, spread, crumpled start.
4. **Not done:** reach for the one-hand grip (palm down, fingers across the towel's end) on the v4 body; task.yaml
   conversion; taskcheck. The woven mode is NOT set in task.yaml (the half fold W40 was made with the rigid cloth; a
   woven half fold has not been run). No rubric edit, no rubric change: there is no evidence yet that a body cannot meet E6.

## Rig 11 (2026-11-23/24, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft14.py` = ft13.py + key `rot_th` (deg of arc by which the grip's turn-over is complete,
min-jerk; 180 = old linear law); wrappers `t7.sh` (thirds from rig 4's W40_n half, rig 9's keys in `S2K.txt`), `h7.sh` (rig 4's
W40 half-fold config), summary `s3.py`, frames `grid.py`. Runs (7, nominal, R end only).
No shared-library, task, scene or rubric edit. All thirds runs use `shear=woven` (G 10.2 N/m).

| run | keys beyond S2K + shear=woven | result |
|---|---|---|
| H1 (half fold, from flat, woven) | h7.sh | **PASS E5**: ratio 0.473, rect 0.868 (needs 0.85), align 21.8 mm, zmax 26 mm, settled; towel centre shifts 6 cm in x |
| A1 | box_w=0.07 (full 14 cm grip, both hems inside) k3=0.94 land3=0.02 | FAIL, worse than W2: the flap stays wrapped on the pads (79 N at landing), towel carried to the park (cxy +33 cm), thick4 0.13 rect 0.50 |
| A2 | A1 + low path hs3=0.35 k3=1.0 out3_d=0 (no turn-over) | FAIL: the flap is PUSHED, not pulled: it bunches into a ball ahead of the pads (frames `A2_grid.png` 6.3-6.9 s), ball carried to the park |
| B1 | box_w 0.04, rot3=1 rot_th=40 hs3=0.35 k3=1.0 flip3_T=3.5 land3=0.02 out3_d=0 | best woven landing: turn-over first, then a low drag with the flap trailing in a rolling fold; flap laid over the middle third as one sheet (`B1_grid.png` 7.5-9.3 s; third_R ratio 0.26, rect 0.80, thick4 0.29, long 0.28). FAIL at the exit: the pads end UNDER the flap, the straight-up exit lifts it (zmax 114 mm) and the park drags it: end thick4 0.06 rect 0.71 |
| B2 | B1 + box_w=0.07 | FAIL, worse (thick4 0.12 at third_R; towel carried 25 cm) |
| B3 | B1 + land3=0.012 out3_d=0.07 out3_T=1.2 (slide out along the travel, then up) | FAIL: third_R thick4 0.42 (best so far, needs 0.70) rect 0.70 ratio 0.18 (in band), but the slide-out pulls the towel 12 cm and the lift still carries cloth (zmax 103 mm, pad 39 N); end thick4 0.10 rect 0.65 |
| B4 | B1 + out3_d=0.10 out3_T=1.2 | FAIL: slide-out drags the towel 20 cm; end thick4 0.27 rect 0.59 |

**Reading.**
1. Full-width grip (idea a): no. A wider pad row holds more of the limp cloth around itself; the release gets worse.
2. Low drag-over (idea b): only with the end turned over FIRST. Without the turn the flap between the grip and the fold
   line is in compression and balls up. With the turn done in the first 40 deg of arc (a supinating wrist) the flap trails
   behind the hand in tension and rolls out over the middle third: the arch (rigid) and the heap through the vertical
   (woven, W1-W3) are both gone. This is the path to keep.
3. Half fold with the woven cloth (idea c): passes nominally (H1), rect margin 0.018; seeds not run.
4. Bending stiffness: the woven mode has none. The builder's sourced value (B 1.4e-5 N m, `variant: elastic`) cannot run
   under implicitfast. Estimate for an emulation by second-neighbour ties: a hard fold at 3 mm radius stores ~7e-3 J/m,
   i.e. a tie of ~0.24 N/m on the 1.5 cm mesh (7 mN per yarn line, ~7 vertex weights); the soft-tie branch of the builder is
   not valid below ~16 N/m, so a tie would be ~65x too stiff (the arch again). Not implemented. Bending is not what fails
   here: the failing forces are pad forces of 30-80 N at the release.
5. **The open blocker is the release, a HAND (rig) problem, not a towel-model limit:** after the turn-over the pinch is
   upside down with the pleat hanging in its 3 cm gap and the flap draped over the 12 x 8 mm pad bars; opening does not
   free it and every exit tried (up, slide 7 / 10 cm then up) takes the towel along. So there is **no evidence for a
   rubric change on E6's thresholds** (none filed): B3 reached thick4 0.42 with the hand still inside the fold.
6. **Next, cheapest first:** (a) from B1's landing, release thumb-first (`thumb=1` with `ob3`, the pad under the flap
   stays, the top pad lifts, then the under pad slides out along the travel, low, with the other hand's 6 N hold moved
   onto the laid flap's fold-line side as a counter-hold); (b) a pinch without a pleat for the thirds (pads above and
   below the end's two layers, gather 0, the end slid 1-2 cm off the table edge or lifted by the thumb first) so that
   only one thin pad is inside the fold; (c) `rot3=0.5` (pads stacked at the landing, the under pad slides out);
   (d) then L end, chain from H1's woven half, seeds, spread, reach, task.yaml (`shear: woven`), taskcheck.

## Rig 12 (2026-11-24, MuJoCo 4.0.1, rig only, no glue): not ready for L1

Rig `ft15.py` = ft14.py + opt-in keys: `load_land3` now wired into the one-hand thirds (release
variants from a saved landing run in 2 min), `diag3` (per-pad contact forces by box face at the open), `pfric` (pad skin
friction, default 1.0), `lift3` (pre-lift before the turn), `rsg3` (turn sense), `chold3 / chold3_dx` (counter-hold by the
other hand on the laid flap; coded, NOT yet run), `unroll3r / out3_up` (un-turn / rise during the exit), `pinch3`, `relax3`.
Wrappers `t8.sh` (thirds), `h8.sh` (half), summary `s4.py`. Runs (8, nominal, R end only,
`shear=woven`). No shared-library, task, scene or rubric edit. Half fold, L end, chain, seeds: not run.

| run | from | keys beyond S2K + B1's | result |
|---|---|---|---|
| F1 | W40_n half | lift3=0.02 slack3=0.025 hs3=0.45 land3=0.012 | landing no better than B1 (land3_R ratio 0.313, thick4 0.28, rect 0.93, zmax 73 mm); pads stay shut at the open (gap 1.5 mm, 27 / 36 N); end thick4 0.10 rect 0.67 |
| U1 | B1_land3 | unroll3r=1.0 out3_up=0.02 (un-turn 180 deg while open is commanded) | pads part only after ~170 deg of un-turn; cloth lifted (zmax 136 mm) and carried to the park |
| D1 | B1_land3 | diag3=1 | see reading 2 |
| O1 / O2 | B1_land3 | unroll3r=-0.3 / -0.55 (turn 54 / 99 deg FURTHER) | pads stay shut (gap 2 mm, 33 N); towel carried |
| P1 | B1_land3 | pfric=0.5 | **pads open** (gap 29 mm of 37; 6 / 14 N left); the up exit still lifts cloth (zmax 114 mm, 6 / 9 N on the open pads), the park drags it; end thick4 0.23 rect 0.60 |
| P2 | B1_land3 | thumb=1 (one pad first) | pads stay shut (gap 1.8 mm, 33 / 32 N); towel carried |

**Reading.**
1. **B1's landing is better than rig 11 read it.** After ONE end the ideal is ratio 0.32 and thick4 0.50 (4 layers on the
   middle third, 2 on the other). B1 at the landing (pinch still closed): ratio 0.313, thick4 0.38, rect 0.93 (0.99 after
   the open command). The lay itself (turn-over in the first 40 deg, low drag) is close; it sits 3-6 cm high (zmax 58 mm).
2. **Why the pads never open (D1, contact forces on the two pad boxes after the open command, actuators pulling each
   pad open with their full 16 N):** cloth pushes the -x pad with (+16, +25) N (x, z) on its BOTTOM face and the +x pad with
   (-16, -25) N on its TOP face; the net force on the hand is ~0. It is an internal, friction-locked jam: a mesh edge (15.3 mm
   cell) is strung diagonally through the 1.2-1.8 mm gap between a vertex row under one pad and a row over the other (pad
   pitch 9.2 mm, pad height 12 mm); opening the pads lengthens that diagonal, so the lock tightens. Lock ratio
   Fx / Fz = 0.64 < pad friction 1.0. With `pfric=0.5` the pads open (P1); with 1.0 they do not for a plain open, a
   thumb-first open, 54 / 99 deg more turn, and open only after ~170 deg of un-turn (U1; B1's own park did the same).
   This is where rig 11's "pads 39-57 N" came from: not a grip force a hand applies, a jam of the coarse mesh in the pinch.
3. **Only the TOP layer of the two-layer end is in the pleat.** The gap closes from 2.8 to 1.2 mm (the stop) during the
   turn (5.4-6.6 s) in B1 and F1 (with the 2 cm pre-lift too): the bottom layer (held by cloth-cloth friction 0.3 only)
   slips out and ends draped over both pads; the pleat's ridge column leaves the gap and the hem cell becomes the diagonal.
4. **Opened pads still carry cloth (P1):** a 3.7 cm pleat of 15 mm cells hangs over two 8 mm bars; 6-9 N on the open pads.
5. **No rubric change filed.** Nothing here is evidence against E6's thresholds: the failure is the rig's pleat pinch on a mesh
   coarser than the pads (and a bottom layer the pleat does not hold), not a limit of neatness in this cloth model.
   Note E6 is read at the first settled frame after a hold (hands may still be on the towel); E7 and X6 need the exit.
6. **Next, in order:**
   (a) refine the mesh at both ends (last 4-5 cm, cells <= 5 mm: `ref` points at +-(Lx/2 - 0.03) exist, `fine` 0.015 ->
   0.005 there; needs a new half-fold end state) so several vertices sit across each pad and one edge cannot lock the gap;
   re-run B1 and read `diag3`;
   (b) a grip that holds BOTH layers with nothing beyond the pads (edge pinch, one pad under the two layers: lift the end
   by the top-layer pleat with the same hand, let the other hand's pad go under, or grip at the crease-side corner where the
   layers are joined), so the turn-over cannot wind a loose layer;
   (c) the counter-hold exit (`chold3=3 chold3_dx=0.065 out3_d=0.05`, coded, not run; the holding hand crosses over the
   folding hand's wrist: check that on the body) once the pads open;
   (d) pad skin friction: 1.0 is the rig's (and the harness skin's) value; a sourced skin-on-cotton value below ~0.6 would
   remove the lock, but that is a harness-wide question, not a rig key to tune for this task;
   (e) then the L end, chain from H1 (woven half), seeds, spread, reach, task.yaml (`shear: woven`), taskcheck.
