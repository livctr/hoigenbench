# open_envelope: feasibility (2026-11-15; pending_physics)

## 1. Reach (source/reach.yaml)

| contact | side | kind | class |
|---|---|---|---|
| take_opener | R | power | A |
| slit_grip | R | power | B |
| steady_envelope | L | pinch | A |
| pull_letter | R | pinch | B |
| unfold_R | R | pinch | B |
| unfold_L | L | pinch | B |

All class A / B (taskcheck). Variants that failed (reach.yaml header): the opener along y with the palm down = D
(wrist deviation, as for a knife), so it lies across the body with its tip toward the envelope and the pickup grip is
the slitting grip; a palm-forward letter pinch = D; unfold pinches with the fingers pointing right = C*, or the sheet
laid farther away (y 0.40) = C, so the letter is unfolded at [0.04, 0.30].

## 2. Why pending_physics (the gap)

Slitting separates paper. MuJoCo 4.0.1 has no separation next to the body; a 2D flex paper envelope with a pocket and a
tri-folded flex letter inside it has not been rigged next to the body (cloth notes: 2D flex next to the body
is not costed); emulated cutting with welds or hooks is not allowed. An earlier design
proposed a reading change (pry a gummed flap open along an M1 seal chain); that keeps a pry, not the slit the ADL names,
and still needs a paper pocket and a folded letter, so the ADL was written as worded, pending_physics.

Today: the sealed envelope with the letter inside is ONE closed rigid plate (catalog.d/A31.yaml envelope_sealed_rigid,
241 x 105 x 2 mm, 9.5 g). The blade cannot go under the flap (fake `rigid_closed_today`: 18.4 points, no slit), and
there is no letter to pull out.

Planned physics (what the rubric expects): the envelope as a paper flex with a separable top fold, logged as the object
`envelope` (frame = the back panel, +y = the top edge, dims as today); the letter as a paper flex folded in thirds,
logged as contacts with the entity `letter` and 12 landmarks extra/letter_verts (task.yaml pending_objects). The rubric
reads only these, the opener's pose and contacts, so it runs on that scene unchanged.

## 3. Light-part check

The opener (40 g) is not light. The envelope (9.5 g) and the letter (4.5 g) are under the ~25 g light-part limit, but no grip
item reads them (only C5, on the opener). A 4.5 g paper letter pinched at ~1 N is the light-part case (a design note
rated the 5-6 g envelope / letter OK at d 0.99 as stiff panels; a flex sheet needs its own check when built).

## 4. Sources

No. 10 envelope 104.8 x 241.3 mm (USPS / ANSI, U); US letter 215.9 x 279.4 mm, 75 g/m2 (ANSI/ASME Y14.1).
Opener: the catalog (230 mm, 40 g, estimate). No sourced slitting force for a letter opener was found: C3's cap is
chosen.

## 5. Items nobody has passed yet

All (no policy, and no slit is possible on today's stand-in).

## Seam-chain rig (2026-11-21): IN PROGRESS, not L1

**Model built (new builder, no shared-library edit):** hoigenbench/sim/objects/e4_envelope.py, type `slit_envelope`
(builds the envelope AND the letter, so starts never separate them). Rigid paper plates; the slit is a breakaway SEAM
CHAIN on the envelope's own top fold (shared M1 law from _a5_breakaway.py, imported unchanged):
11 segments (20.8 mm) over the top 16 mm (covers the rubric's 15 mm band), each hinged on the back
plate's top edge line, peak torque TAU_PEAK (to be calibrated so the blade's along-edge force at a break = F_SLIT),
residual 0, parts never separate; the corner bin at -x is open (the flap's unsealed corner). F_SLIT = 0.68 N is a
labelled estimate: typical tear index of uncoated woodfree paper ~7.5 mN m2/g (6-9; TAPPI T414 / ISO 1974 Elmendorf
method; web search 2026-11-21 found the method, no envelope-stock datasheet) x 90 g/m2. Letter: 3 rigid panels on 2
crease hinges with a passive springback (25 deg free, chosen), logs extra/letter_verts (12, 3) in the rubric's order;
constants envelope.dims.size = [0.2413, 0.1048, 0.006], letter.dims.size = [0.2159, 0.2794, 0.0006]. The rubric's
Scene reads these unchanged (no rubric change needed). task.yaml is NOT switched yet (still the rigid stand-in), so
taskcheck was not re-run.

**Rig:** envelope_rig.py (authoring rig, not released; opener on a mocap weld pitched 8 deg tip-down, envelope welded
or pressed 3 N; then a force-capped fingertip pad drags the letter out and flips the panels). Results so far:
- Rest: stable 3 s (segments 0.0 deg, letter folded 178 deg on the front plate, 12 contacts).
- Slit: FAILS today. The blade (2 mm box, centre 4.2 mm up, 1.5 mm inside the top edge) loads segment 1 to ~93 % of
  its peak (q 1.6 deg vs x_peak 1.7 deg) but then slides under / into the leading bead (static overlap 2.5-3.7 mm on
  the planned path) and rams the margin / crease boxes' vertical faces (pure x normals, 3-7 N, no lift); later
  segment 11 (far from the blade) breaks first and the scene goes unstable at t ~2.6 s (QACC NaN). Same with stiffer
  seam contacts (solref 0.002, solimp 0.99-0.999). The first variant (thin 0.4 mm ramp plates instead of the bead)
  jammed the same way.
- Letter drag and unfold phases: not reached.

**Next steps:** (1) the blade's inner edge (y_c - 9 mm) touches the letter's top edge (y 41.9 mm):
put the blade centre at hy - 0.5 mm or give the letter more bottom clearance; (2) probe the seam chain alone first
(a through-contact probe: a capsule on a slide pushing +x at 1 cm/s) to get a clean break force, then the opener;
(3) suspect the instability source: explicit seam springs (k_e 0.15 N m/rad, armature 1.7e-6) under a jam through
the welded envelope; try x_peak 0.1 rad (lower k_e / armature) and a softer envelope weld; (4) a full-depth
chamfer (the whole leading face sloped so the box faces never meet the blade) instead of a bead. Light-part check:
the letter (4.5 g) and envelope (5 g) are not sub-gram free parts; the 0.12 g segments are jointed to the root with
armature.

## Fracture rig (2026-11-22): slit by FRACTURE, letter out, unfold flat: ALL SHOWN in one rig run

**Model (new builder, no shared-library edit):** hoigenbench/sim/objects/f9_envelope.py, types `f9_slit_envelope`
(the seam-chain rig's plates and letter reused unchanged from e4_envelope.py) and `f9_opener` (catalog letter_opener; the blade geom
meets only the fibers (bit 32), the paper parts that carry bit 64, and the body / table). The breakaway seam chain
is replaced by the shared stress-driven fracture law (`_f7_fracture.FractureHook`, unmodified; audit rule 3f): the top
26 mm of the flap side is ONE strip cell hanging on the envelope root by its own 3 slides + ball, bonded at the fold by
55 ligaments (4.2 mm apart along x). Each ligament's fiber is a vertical capsule (r 1.6 mm) fixed to the root at the
crease, meeting only the opener blade. A ligament fails iff the blade's force along its cutting direction exceeds
sigma x w_e x delta = T x w_e = 7.2 kN/m x 0.2 mm = **1.44 N** (T = MD tensile strength of 80 g/m2 kraft paper,
Mondi Advantage Kraft White Print TDS, ISO 1924-3: a high, conservative stand-in for envelope wove; delta = caliper
0.105 mm, cancels; w_e chosen). After the last ligament fails, the strip stays joined to the back panel along its
hinge line by two permanent object-internal connects (the uncut back-panel paper) and rests on the front plate by an
explicit pair (MuJoCo filters parent-child contacts). No pre-cut piece, no timer, no script.

**Rig:** slit_rig.py (authoring rig, not released). Opener on a 0.3 kg carriage whose along-edge
servo is force-capped at 4 N (CAP=4), pitched 3 deg tip-down, tip 3 mm above the bottom, blade centre 6 mm inside the
top edge, 3 cm/s, tip first from the open -x corner. Envelope static (`fixed`) or free on the table under a 3 N pad
(`press`). Letter phases (PH2=1): opener lifted away; a fingertip pad (r 4 mm, 10 g, x/y/z servos capped 2 N,
mu 1.0) rolls the cut fold open by friction on its outer face along an arc about the strip's hinge (ARC=0.0008), then
presses the letter's exposed top fold and drags it out (+y).

**Results (all no glue; the only devices are the rig hand and pad):**
- Slit, dt 2 ms, Newton: s7n (fixed): 55/55 ligaments cut, the strip separates, failure force 1.45-1.69 N (median
  1.56; threshold 1.44), the tip 1.6 mm before each fiber centre (= the fiber radius: the edge cuts where it bears),
  peak net opener-on-envelope force 4.8 N (rubric full credit <= 10 N), stable. s8press (free envelope, 3 N steadying
  pad): 55/55, median 1.51 N, peak net 2.3 N, envelope slip 0.7 mm.
- Negative control s8dull: the same 4 N hand with a 3 mm-wide (dull) edge (threshold 21.6 N): 0/55 cut, the blade
  stalls at 4 N. (s1dull without the force cap: a stiff mocap hand forced 136 N through the fibers; the law then cuts,
  as it should at that force: rigs must cap the hand force.)
- Full sequence p7 (dt 0.5 ms, solref 0.001 on all paper / fiber / pair / connect contacts, Newton): slit 55/55
  (median 1.47 N) -> the pad rolls the strip open to 119.5 deg (it stays open) -> the pad drags the letter fully out:
  12/12 landmarks outside the envelope at t 17.2 s (letter y 55-154 mm vs top edge 52.4), folds intact (180/180 deg),
  springback opens fold A to 160 deg after release.
- Same plan at dt 2 ms (p7d): the strip opens, but the pad sinks through the 1.5 g letter panels (mass-scaled soft
  contact) and the letter does not move: the task needs per-task numerics (episode.sim_dt 0.0005 + solver Newton +
  the builder's opt-in `solref: 0.001`).
- **Full ADL in one run, p12** (same numerics; PH3=1, DRAG2=1): slit 55/55 -> fold rolled open (119.5 deg) -> letter
  out (12/12 landmarks outside at 17.7 s) -> dragged 6 cm further clear of the envelope -> P0 flipped flat round crease A
  (fold A 160 -> 0 deg; the pad carried round the crease on P0's P1-facing side, entering from beyond its free end) ->
  P2 flipped flat round crease B while a second pad (the other hand, capped 1.5 N) steadies the opened P0 (fold B
  165 -> 0.4 deg). End: landmark span 284.7 mm (rubric FLAT_SPAN 95 % = 265 mm), highest landmark 1.0 mm above the
  desk (FLAT_Z 8 mm): E4 / E5 / E6 conditions met. One landmark sits 0.1 mm inside the envelope's footprint at the end
  (P2's edge at y 52.3 vs the top edge 52.4: drag 1 cm further). p8 / p9 / p11 (failed flips) taught: transit high to
  the free end (do not sweep through the letter), re-read the letter pose per flip, steady P0 during the P2 flip, and
  unfold clear of the envelope (P2 landing on the open strip stays at 70 deg).

**Failures on the way (do not repeat):** a 5 g envelope on a 0.005 s weld is a ~200 N/m spring (the blade lifted it
7 mm: use a static root in `fixed` rigs); thin fibers (r 0.8 mm) let a stiff blade ride over them; with solver CG a
separated light strip with connects blows up (Newton fixes it); 11 strips: each must be lifted separately and the
letter's edge cannot push a strip open (friction lock: lever 4 mm vs 22 mm, needs mu < 0.18); a strip plate butting
the back plate at the hinge digs in as it swings (plate_gap 0.6 mm); an 8 mm pad cannot get under the 6 mm fold
(table), a 4 mm "fingernail" can.

**Open items (next steps, in order):**
1. (done in p12) unfold.
2. Periodic 7.5-15 N spikes of the net opener force at dt 0.5 ms every ~35 mm of travel (p7 tip_trace; none at
   dt 2 ms): find the contact (DIAGF=8) before a policy relies on the C-push item.
3. v4 reach for the corner insertion and slit (the opener lies tip-left at [0.24, 0.12]: with the corner at -x the
   slit goes tip-first +x, i.e. the opener must be turned; `corner_side: 1` puts the open corner at +x for a tip-left
   slit), the fold flick and the letter drag (taskcheck contacts take_opener / slit_grip / steady_envelope /
   pull_letter / unfold_*).
4. DONE: task.yaml v2 + `hgb taskcheck open_envelope --write-rest --starts` READY (audit OK, 16/16 starts, reach
   all A/B incl. slit_start / slit_end / flick_fold B). What was done: envelope -> `type: f9_slit_envelope` (params blades: [{object: opener}], solref 0.001), opener ->
   `type: f9_opener`, episode.sim_dt 0.0005 + Newton (declared with this evidence), then `hgb taskcheck open_envelope
   --write-rest --starts`, text.md adaptation 3, audit (rule 3f: the declaration keys are in constants.fracture).

## Full-chain rig (2026-11-22): FULL CHAIN with the envelope FREE, task orientation, unfold beside it

Rig chain_rig.py (authoring rig, not released;
a copy of the fracture rig's slit_rig.py; the builder, the fracture law and the task are unchanged), evidence run **c8**.
Numerics as the task: dt 0.5 ms, Newton, solref 0.001 on paper / fiber / connect contacts.
- **Task frame and orientation:** envelope at the task's spot [-0.06, 0.24] on the desk, yaw 0, `corner_side: 1` (open
  corner at +x); opener turned 180 deg about z (tip-left, as the task's yaw 180), slitting tip first along -x from
  outside the +x corner, pitched 3 deg, on the same 4 N-capped carriage. (The fracture rig was mirrored.)
- **Envelope FREE** (freejoint kept, `case=hold`). The other hand = a 10 g pad (r 8 mm, mu 1.0) on x / y position servos
  (2 kN/m, capped 3 N) and a z press capped 3 N, on the back plate's LEFT MARGIN (x 6 mm inside the left end: outside
  the 216 mm letter, so it never pinches it; 15 mm below the hinge line, clear of the opening and the letter's path).
  It holds through the slit, the fold roll and the letter pull, then lifts straight up (no drag) and later steadies P0
  during the P2 flip (1.5 N caps, as in the fracture rig). Measured: normal 3.1 N, tangential <= 1.74 N (< mu N: the pad never slips);
  envelope slip 2.1 mm, yaw 1.06 deg over the whole run.
- **c8 chain (one run, no glue):** slit 55/55 ligaments at 1.44-1.49 N (median 1.46; law 1.44 N), strip separated,
  blade 0.2-1.5 mm before each fiber centre -> fingertip rolls the cut fold open to 107.6 deg (stays open through the
  pull) -> letter pulled out (+y): 12/12 landmarks outside at 18.1 s -> slid right (+0.25 m) and toward the body
  (-0.10 m) by the fingertip, clear of the envelope -> P0 flipped flat, then P2 flipped flat with the left pad on P0
  -> both hands lifted 4 cm; 1.2 s with no hand: span 286.2 mm (FLAT_SPAN 265), highest landmark 0.3 mm (FLAT_Z 8),
  folds 0.0 / 0.0 deg, 0 landmarks inside the envelope. Letter flat at x 0.066..0.291, y 0.105..0.391 (envelope
  x <= 0.061: clear by 5 mm).
  Margin: c9 = c8 with a softer steadying hand (1 kN/m, same caps): the same chain (55/55, span 286.3 mm, 0.3 mm,
  tangential <= 1.4 N, slip 2.3 mm).
- **Net opener force on the envelope (rubric C3 / C-push), c8:** peak 3.31 N per physics step (60 Hz samples 2.76 N,
  1/60 s means 1.58 N): full credit (<= 10 N). No spikes. DIAGF=3 trace: every step above 3 N is the blade on the
  fiber it is about to cut (envelope_s1_fNN vs opener_blade, normal +x = the cut direction), 2.9-3.2 N.
- **The 7.5-18 N spikes in the fracture rig's runs are traced: an impact artefact of the STATIC envelope.** f1 (`case=fixed`, task
  orientation, dt 0.5 ms, V 3 cm/s): 16.2 N for 1 step, then 6.6 N, exactly at each blade-fiber first contact
  (envelope_s1_f54 / f53 / f52 vs opener_blade, normal +x). f2 (same, V 1.5 cm/s): 8.7 N. The spike scales with the
  approach speed and the step: the stiff contact (solref 0.001) stops the 0.3 kg carriage against an infinite-mass
  body in one step, F = m v / dt = 0.3 x 0.03 / 0.0005 = 18 N (p12: 18.3 N; at dt 2 ms: 4.5 N, the fracture rig saw 4.8 N). With the
  envelope free (5 g) the struck mass is the envelope, so no spike (c8 above). Side note: in the task orientation the
  static case also stalls after 4 ligaments (the blade's inner edge rides on the letter's P0, 0.2 mm overlap, with the
  root immovable); the free envelope cuts 55/55. `fixed` is no longer used as evidence.
- **Reach:** rows for the rig's actual pad poses added to source/reach.yaml (hold_env_margin, roll_fold_*,
  letter_out_end, letter_slide_end, letter_back_end, flip_p0_* / flip_p2_*, steady_p0; palm-down fingertip at the pad's
  contact point). `hoigenbench.taskkit.reach.classify`:
  all 20 rows A or B (new: hold_env_margin A, roll_fold_arc A, roll_fold_approach B, letter_out_end B,
  letter_slide_end B, letter_back_end B, flip_p0_top A, flip_p0_end B, flip_p2_top A, flip_p2_end A, steady_p0 B).
  The declared unfold_R / unfold_L spot [0.04, 0.30] would overlap the free envelope (top edge y 0.292, x <= 0.061),
  so the rig unfolds right of it instead, at reach-checked poses. `hgb taskcheck open_envelope`: READY (reach
  all A/B, audit OK, 16/16 exploits, 20 rubric tests).
- Failures on the way (do not repeat): the steadying pad 20 mm below the centre line (66 mm from the cut line) lets
  the blade drag the free envelope 30 mm and 2 ligaments stay (c1, c2: 400 N/m; c4: 2 kN/m); 15 mm below the hinge
  line (31 mm from the cut line) with 2 kN/m holds (c3). A pad that moves sideways while still pressing drags the free
  envelope 15 mm (c3 release): lift first. A P0 steady 6 cm left of P0's centre lets the P2 flip shift the letter and
  P2 stays at 165 deg (c6). Unfolding 4 cm farther (DY 0.06, c3) also works but steady_p0 is class C there.
- Reproduce (about 1 min; authoring rig, not released): `nice -n 10 .venv/bin/python
  chain_rig.py c8 PITCH=3 ZTIP=0.003 CAP=4 SOLVER=Newton PH2=1 PH3=1 DRAG2=1
  DT=0.0005 PSR=0.001 PR=0.004 PMU=1.0 PF=2 ARC=0.0008 ENV=D:0.026,backpair:1,solref:0.001,connect_solref:0.001,
  fiber_solref:0.001,n_seg:1,n_lig:55,corner_side:1 case=hold MIR=1 E0X=-0.06 E0Y=0.24 OUT2=1 ARCEND=125 LKP=2000
  LMY=0.015 DY=0.10 DIAGF=3.0` (spike trace: `f1 PITCH=3 ZTIP=0.003 CAP=4 SOLVER=Newton DT=0.0005 ENV=<same>
  case=fixed MIR=1 E0X=-0.06 E0Y=0.24 DIAGF=6`; f2 adds `V=0.015 T=4.0`).
