# floss_cut feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

Six declared contacts (source/reach.yaml): hold the dispenser (left), flip the lid, pinch the free end, the end of the
45 cm pull (up and right), the drag across the cutter (right, low and to the side), close the lid (left thumb). Classes
in the taskcheck output.

## 2. What builds today (MuJoCo 4.0.1) and its sources

- Table, chair: drink_water's.
- Dispenser: a4_hinged (free base + hinged lid; an object-internal revolute, no hook). Glide-class body 44 x 50 x
  15 mm, 17 g + lid 3 g (estimates: retail dispensers ~5 x 4.4 x 1.6 cm, U); lid range 0-120 deg, frictionloss 0.002
  N m (holds the 3 g lid at any angle: its gravity torque is ~0.0003 N m), damping 2e-4 N m s (estimates). A real lid
  snaps shut; the snap is not needed (adaptation 2). Exit and cutter positions are constants (task.yaml).
- Light parts: a 2-5 N thumb press on the 3 g lid (on a joint to the 17 g body, armature 5e-6) and a
  slab grip on the 20 g dispenser are within the budget (~0.3 mm at solimp 0.95, timeconst 4 ms).

## 3. Planned physics and the gap

- **The strand** (pending `floss`, builder a13_floss_strand): a 0.8 m 1D flex of 81 vertices (1 cm), inextensible
  edges, fed out of the exit through a friction channel standing in for the spool (pay-out drag 0.3 N, estimate). The
  limp strand itself runs under the body's solver on 4.0.1; the channel feed is not built.
- **The gap: the cut.** The strand must part where it is dragged across the blade. MuJoCo 4.0.1 has no cutting and
  emulated cutting is not allowed; a breakaway law would keep the strand attached. The task waits for real
  separation physics.
- **Thin light strand under a pinch**: 60 um tape pinched between two finger pads is far below the
  contact thickness budget; the planned strand needs a pinch-and-pull rig (vertex radius vs pad penetration) before
  the task can leave pending_physics.
- **What today's engine gives** (fake `rigid_4_0_1`): the strand drags over the blade and never parts; no cut event.

## 4. Items no body has passed yet

All of them (pending_physics): E3-E4 and X2-X4, X6, C2, C3, M5 need the planned strand; the lid (E2, E5, X1, X5, C1)
builds today but is untested by a policy.

## Rig 1 (2026-11-22): limp floss on the shared fracture law; not ready for L1

Rig: an authoring rig (fc_rig.py).
No task.yaml, rubric, builder or shared-library edit except an opt-in in f8_strand.strand_chain (below).
- **Model.** Floss = `f8_strand.strand_chain` (70 cells, 1 cm pitch, r 0.6 mm stand-in for the 1.4 mm x 60 um tape,
  0.18 mg/cm) on the unmodified `_f7_fracture.FractureHook`. Dispenser = the task's body box (17 g) + a steel cutter
  tab at cutter_local (blade geom, meets fibers only; edge along y, cut_dir up-and-out; edge width W 20 um, chosen),
  held by a holding-hand stand-in (6 force-capped servos, 10 N / 0.2 N m). Spool stand-in: the floss's dispenser end
  on a slide (frictionloss 0.3 N = the task's pay-out drag) + a hidden level feed duct (contype 64: meets floss beads
  only). Pulling hand: carrier on 3 capped slides + two r 6 mm skin pads (FP N each) on the free end. Blended
  min-jerk path: pinch the 5 cm tail, pull 45 cm up and right, sweep down in an arc about the exit, carry on.
- **The armature blocker of trim_leaves' strand is solved for floss** by a LIMP bond: new opt-in `strand_chain(lig_ring=0.1,
  fiber_r_frac=0.88, bead_aff=65)` (defaults = trim_leaves' strand, unchanged). Bending stiffness Kr = K (lig_ring r)^2,
  so the bend armature is 1e-9 kg m^2 (the petiole design needed ~0.16 kg); the 0.28 kg axial / shear armature acts on
  the relative stretch only (each interface is its own 300 rad/s mode; rigid motion and bending do not feel it).
  The free 5 cm tail drapes in < 0.2 s.
- **New blocker 1: light-chain stability.** The limp chain of 0.018 g cells diverges at dt 0.5 ms (qvel > 1e4 in
  0.1 s, with or without the duct; condim 3 and noslip 0 do not help). Stable at dt 0.1 ms (natural numerics) or at
  dt 0.25 ms with a rotational armature floor (BARM 1e-8..1e-7 kg m^2 on the bead joints).
- **New blocker 2: contact with a 0.018 g cell.** Skin pads (solref 0.004) pass THROUGH the floss and meet each other
  (1 N per pad: penetration 0.63 mm = the radius); the cutter would do the same (x = F / (m_eff / solref^2), an earlier
  rig's lesson). Rig fix: a numerical mass floor (MNUM 1 g per cell) with body gravcomp back to the real weight, and the
  floss's own contact time constant 0.5 ms (priority 3). The pads then hold at 1 N each with 0 penetration.
- **New blocker 3: pay-out through the duct jams.** The stored floss buzzes against the duct walls (bead hits ~1 N at
  rest and in the pull). At a hand speed of 0.3 m/s the spool pays out only 0.05-0.07 m/s, the pad tension reaches
  3-3.5 N, and the pinch slips at 0.7-0.8 s. This happened in every run c9-c15: grip 1 or 3 N, spool drag 0.3 or
  0.05 N. Last try c16 / c17 (frictionless soft duct, priority 4).
- **The cut itself has NOT been reached** in any run (the floss never got to the cutter under tension). Design
  numbers: strength PTFE yield 23 MPa (Wikipedia's PTFE properties table, uncited; a datasheet source is still
  needed), rig default 30 MPa. delta = 1.4 mm / 4 ligaments, so a fiber fails at sigma W delta = 0.16-0.21 N. Estimated
  blade force for a 90 deg wrap at 0.3 N spool drag, with capstan friction: ~0.6 N, so the cut is expected to need a
  sharp edge (W ~20 um, chosen) and a wrap >= 60 deg.
- **Lid (not rigged).** The flush box lid hinges on its far top edge. Only an UPWARD force at the near edge opens it:
  pressing down, or friction on the top or at the near corner, gives zero or closing torque. Options: thumb friction
  up the lid's side face (needs ~0.2 N tangential), or a sourced thumb-lip overhang (scene change, AUTHORING s.3).
- Not done: a task builder (`f8_floss_dispenser`: dispenser + cutter + duct + floss), the task.yaml switch and
  taskcheck, v4 reach (the first taskcheck classes are from v3), the lid rig, negatives (pull with no cutter contact; a
  dull edge W 0.2 mm).

## Rig 2 (2026-11-22): pay-out jam fixed, real floss mass; pinch creep blocks the cut; not ready for L1

Rig: fc_rig.py (copy of rig 1's with options). No task.yaml, rubric, builder or shared-library edit.
- **Pay-out jam: cause and fix.** Probes p1 / p2 (0.5 N constant pull on the tail, pads open): rig 1's level duct
  and its 3 cm eyelet pay out <= 1 cm against the 0.3 N drag, with duct contact forces of 2-11 N. The floss turns 90 deg
  at the duct mouth, and its 1 cm cells, which touch only through a bead at each cell centre, cog over the corner:
  stick-slip. Fix (`ALIGN=1`, now the default): the stored floss and the spool slide lie on the PULL line through
  the exit, in a straight hidden duct (contype 64, meets floss beads only) that carries the stored floss's weight.
  The pull is then a pure axial slide with no corner. r6 / r8 (real mass): spool pay-out tracks the hand, and the pad
  tension is 0.2-0.3 N (= the 0.3 N drag).
  The duct must be soft and wide (`DSOL 0.002, DGAP 0.002`). A stiff, tight duct buzzes (0.1-0.7 N on 0.018 g beads)
  and conveys the floss ahead of the hand (r6).
- **Mass floor dropped.** With rig 1's 1 g/cell floor plus gravcomp, the chain carries 70 g
  of fake inertia. In n1 / c1 the spool overruns the hand after peak speed (0.5 m/s while the hand slows), the floss
  goes slack and the pinch is lost at 2.0 s. So the floor changes the outcome.
  All later runs use the REAL 0.018 g cells (`MNUM=1e-6`) with the floss's own stiff contact impedance
  (`BSI / FSI = 0.99,0.999,0.001` on beads, tip capsule and fibers, priority 3 / 2, tc 0.5 ms at dt 0.25 ms Newton).
  MuJoCo's static penetration under a force F is r = F (1 - d) / (d m k), with k ~ 1 / tc^2:
  - d 0.95 gives 0.72 mm per N on a real cell, so the pads and blade pass through the r 0.6 mm floss (rig 1's blocker 2);
  - d 0.99 gives ~0.14 mm per N; the chk run measured 0.02 mm at 1 N per pad.
  No gravcomp and no mass change.
- **NEW blocker: the pinched end creeps out of the pads at ~7 mm/s, under any load.** It escapes at ~10 mm
  (the pad half-size), 1.1-1.4 s into every run.
  - The creep rate does not depend on: pad force (FP 1 vs 3: r17), noslip (r16), elliptic cone + impratio 10 (r11),
    solimp 0.999-0.9999 (r10), a 1 g tip cell (r12), or disc vs box pads (r14).
  - The contacts look right (chk.py: 2 contacts per pad, normals +-y, 0.02 mm penetration).
  - It also appears with the mass floor, at about half the rate (n1).
  - Cause not found. Next suspects: the tip cell's own interface joints (the hook's spring references on the last
    interface), or the hand carrier's slide servos. A human wraps floss round a finger, so a wrap hold (capstan on a
    finger cylinder) is the natural replacement for a 2-pad pinch.
- **PTFE strength, datasheet source:** Roechling "Technical Data Sheet Fibracon PTFE virgin - ASTM" (product 753706,
  modified 2026-05-05): tensile strength (23 C, ASTM D4894) 25 N/mm2, elongation at break 250 %, density 2.17 g/cm3.
  The PDF was read here (pdftotext).
  Corroborating, but NOT opened (HTTP 403): the 3M Dyneon PTFE TF 1620 data sheet, ASTM D4894 Type IV, >= 4000 psi
  (27.6 MPa), per a search summary.
  Rig default is now SIG 25 MPa. Fiber failure force: sigma W delta = 25e6 x 2e-5 x 3.5e-4 = 0.175 N per ligament,
  0.70 N for all 4. With the 0.3 N drag and a 134 deg wrap (A1 -80, ALIGN geometry), the blade force is
  2 T sin(67 deg) = 0.55 N. So a cut at the bare drag is marginal (see the cut runs below).
- **Finger-size pads, with the beads also meeting the pads** (`BEADA=65 PADH=0.012`, a 24 mm pad; r20-r25). Whatever
  floss lies between the pads is now held, so the creep only slides floss through the fingers. The floss stays in the
  hand through the sweep (r21: 11.5 mm from the hand at the end).
- **Cut runs (fast plan: pull 0.45 m in 0.6 s, sweep about the exit to A1 -100 deg at R1 0.53 m):**
  - r22 (sweep TS 0.5 s, PAY 0.3 N): the FIRST blade-driven ligament failure on floss, at the cutter (p 25.3 MPa
    > 25 MPa, 0.177 N per fiber). It was only 1 of 4 ligaments, so there was no separation; the floss is slack in the
    sweep (pad tension 0.01-0.15 N).
  - r25 (TS 0.3 s): FULL SEPARATION by the fracture law at t 0.955 s.
    - Interface 19 parted, the cell at the exit (spool 0.474 m paid out), 4 / 4 ligaments, p_max 38 MPa.
    - The 0.51 m piece was in the hand.
    - BUT the sweep is not human: the hand peaks at ~5-8 m/s, and the tension spikes to 0.81 N at the impact.
    - The sim DIVERGED 0.1 s after the separation (MuJoCo auto-reset at 1.056 s), so the post-cut values of r25
      are invalid.
  - r24 (dull edge W 0.2 mm, TS 0.5): no ligament failed. The fiber force reached 0.57 N (3x r22's failure force) at
    p 8.2 MPa < 25 MPa. The dull edge does not cut.
  - n1 (pull, no sweep): never cuts.
  - r23 (PAY 0.5 N): the pinch is lost at 0.95 s, before the sweep.
- **Not done:** a cut with human speed (<= ~1 m/s) and the bare 0.3 N drag. The steady tension is below the
  4 x 0.175 = 0.70 N blade force a sharp 20 um edge needs. Options:
  - a sourced pay-out drag;
  - the holding thumb braking the floss at the exit (a human strategy; it needs a rig);
  - the exit slot's capstan friction.
  Also not done: post-separation stability (try ARM_FREE larger for light cells, opt-in), the pinch creep, the lid
  rig, the builder `f8_floss_dispenser` (its floss_verts log must report the cells still in the duct AT the exit:
  the stored line runs outside the box), the task.yaml switch (sim_dt 0.00025, Newton), taskcheck and v4 reach.

## Rig 3 (2026-11-22): human-speed cut with a holding-thumb clamp; cut piece lost after the cut; lid geometry flaw; not ready for L1

Rigs: fc_rig.py (rig 2's plus opt-in keys THB TFB TMU TLB TAG TSQ TSTOP THD, LEN,
TBACK, PDMP, ARMF) and lid_rig.py (new). Runs: h1-h14, l1-l2.
Best arg set: h8. No task.yaml, rubric, builder or shared-library edit.
- **v4 reach: all 6 declared contacts class A** (reach.classify on the current body: hold_dispenser,
  flip_lid, pinch_end, pull_end, drag_cut, close_lid; pos err 0.2-1.8 mm).
- **Human-speed plan.** Pull 0.45 m in 0.9 s (peak 0.92 m/s). Then sweep about the exit in TS 2.0 s to A1 -100 deg at
  R1 0.57 m (peak 1.41 m/s; the cut happens at 1.37 m/s). Rig 2's cut was at 5-8 m/s.
- **Pinch set-back.** LEN 0.75 (a 10 cm tail) and pads 3 cm from the end (TBACK 0.03). The creep is unchanged at
  7-11 mm/s, but it now has 3 cm of reserve, so the floss stays between the pads through pull and sweep in h3-h14.
  - Pad slide damping PDMP 30 (critical for the pad on the stiff bead contact) does NOT stop the creep (h7).
  - Softer bead contact (BSOL 1-2 ms) loses the pinch before the sweep (h11 / h12): the creep grows with contact
    softness, so it looks like MuJoCo soft friction. Yet noslip 50 (h14) does not change it.
- **Thumb clamp (THB, a human strategy: the holding thumb pins the floss at the exit).** A thumb pad (16 mm long, 1 N
  cap, damping 30) presses the floss on an anvil just inside the exit, with a jaw stop (TSTOP: travel ends at a 0.2 mm
  bead squeeze; chip_bag_clip's precedent for a stop at the real thickness).
  - Without the stop (h1-h5), the force-capped pad squeezes the 0.018 g beads THROUGH the anvil, so it never clamps.
  - h3 / h4 "cut" only because the floss jammed inside the 2 mm anvil. They are INVALID.
  - With the stop, the clamp is rigid: its normal force reads 2-10 N (spiky), not the 1 N cap. This is a rig caveat:
    the clamp force is set by the stop, not by a sourced thumb force.
- **Cut at human speed (h8):** the fracture law parts the floss at 1.915 s.
  - 4 / 4 ligaments, p_max 27.8 MPa > 25 MPa, 0.195 N per fiber.
  - Piece 0.53 m (the rubric's full band is 35-60 cm). The stub end is 16 mm from the cutter (the rubric allows 20 mm).
  - The spool held during the sweep (0.433 -> 0.440 m), and the tension peaked at 2.0 N.
  - Repeats: h10 (pinch FP 3, ARMF 1e-5) cut at 1.957 s (25.6 MPa, 0.55 m); h14 (noslip 50) cut at 1.897 s
    (26.4 MPa, 0.54 m).
  - h13 (BARM 1e-7): the clamp slipped (the spool paid out 1.2 cm in the sweep), p 12.1 MPa, no cut.
  - h16 (TSQ 0: the stop at bead contact, no squeeze): the clamp slipped (1.6 cm paid out), p_max 24.6 MPa, just
    under 25 MPa, no cut. **The cut margin is thin and rests on the stop's 0.2 mm squeeze.**
- **Matched controls (the h8 plan and geometry):**
  - h7, no thumb: no ligament failed. p_max 10.6 MPa, 0.074 N per fiber, mean sweep tension 0.04 N (the floss stays
    slack in the sweep).
  - h9, dull edge (W 0.2 mm) with the thumb: no failure, although the fiber force reached 0.39 N (2.2x the sharp
    failure force) at p 5.6 MPa < 25 MPa.
- **NEW blocker: the cut piece is lost 0.3-0.45 s after the cut** (h8, h10, h14, h15). The pads chatter: the pad
  force flickers between ~0 and 3-7 N at 10 ms samples. The tension-free piece slides out of the pinch at ~20 mm/s,
  then FALLS (the rig has no floor).
  - At dt 0.1 ms (h15, a diagnostic), the fall matches free fall: the tip drops 6.7 m in 1.09 s against ~7.8 m
    ballistic. At dt 0.25 ms (h8), it falls somewhat faster than gravity (9.6 m), so there is a little numerical
    energy input there too.
  - The timestep does not cure the loss: h15 cuts at 1.84 s (25.5 MPa) and still loses the piece at 2.3 s.
  - ARMF 1e-5, FP 3 (h10), PDMP 30 and noslip 50 (h14) do not fix it either.
  - So the rubric's "held" (the cut length touched on >= 80 % of frames after the cut) fails. The problem is the 2-pad
    pinch on a 0.018 g bead chain. Suspect pad-bead chatter: the bead's tc of 0.5 ms is 2 dt at the task step.
- **Sweep geometry is not task-ready.** The sweep ends 0.5 m below the dispenser (hand z 0.49 m with the dispenser at
  1.0 m). For the task, the left hand must lift the dispenser and the free length must be shortened (wrap, or
  re-grip near the dispenser), or the sweep redesigned.
- **Lid: geometry flaw in the task's dispenser.** The a4_hinged lid is a full-height 18 mm block hinged at the top far
  edge, so it cannot open without passing through the body.
  - Its near-bottom edge is at y = -0.018 cos(th) - 0.015 sin(th) from the hinge. It swings up to 5.4 mm INTO the body
    (at ~40 deg) and is clear only past ~80 deg.
  - MuJoCo hides this: the lid is the body's child, so the parent-child filter drops lid-body contacts.
  - Proposed scene change (AUTHORING s.3): a thin flip cap (a ~3 mm top plate plus the far wall)
    over the body's far end, with a thumb lip, as on retail flip-top dispensers.
  - The open is not rigged on the fixed geometry. On the CURRENT geometry (lid_rig.py: held dispenser, skin thumb pad
    pressing the lid's +x side face at 1.5 N and dragging it up the hinge arc by friction), contact chatter flicks the
    3 g lid to 17 deg (l1: the pad also touched the body) or 43 deg (l2), and it falls back to 0. It never reaches 60 deg.
  - The close works (press down on the top face at 2 N, follow the closing arc): <= 5 deg for 1.79 s, ending at
    0.2 deg (l1 / l2).
- **Not done:** the post-cut hold (blocker), the lid scene change and its open rig, the human-reachable sweep, the
  builder `f8_floss_dispenser`, the task.yaml switch (sim_dt 0.00025 + Newton), taskcheck.

## Rig 4 (2026-11-22): reachable cut at the task's numerics; lid cap proposal rigged; post-cut hold still short; not ready for L1

Rigs: fc_rig.py (rig 3's plus opt-in keys WRAP WN WT WANG WSG WPB WMU (finger wrap),
PPRI PSOL PSI (pad contact params), GROT (dispenser roll as rotated gravity), PUPK (pull length)), lid_rig.py (+ LIDCAP),
lid_sweep.py (kinematic lid-body check), reach_check.py (reach.classify on a candidate contact list). Runs: w1-w4,
e1, s1, r1-r4, c1-c3_*. No task.yaml, rubric, builder or shared-library edit.
- **Reachable cut (rig 3's blocker 3, closed in the rig).** h8's sweep (free length 0.57 m, to -100 deg) ends 0.5 m below
  the dispenser; with the dispenser on the table that is inside the table. New plan: the left hand lifts the dispenser
  to E = (0.0, -0.06, 1.00) (in front of the table's near edge) and rolls it -40 deg about its long axis; the right hand
  pulls ~0.27 m (PUPK 0.6) and sweeps about the exit to rig -25 deg at r 0.40 (TS 1.2 s).
  - The rig keeps the dispenser frame and rotates GRAVITY by the roll (GROT 40): the same physics, since every rig body
    lives in that frame.
  - reach_check.py on the current body: hold_lifted / hold_rolled (L, the rolled grip),
    pull_end_l, cut_l, sweep_end_l: **all class A** (pos err 0.1-0.5 mm, shoulder 0.35-0.50 m).
  - **r1 (cone elliptic, impratio 10 = the task scene's defaults, sim.scene):** fracture cut at 1.674 s, hand 0.83 m/s,
    4 / 4 ligaments, p_max 25.4 MPa > 25 MPa, **piece 0.36 m (in the rubric's full band 35-60 cm)**, stub 15.8 mm from the
    cutter (<= 20 mm). s1 (pyramidal, PUPK 0.55): cut 1.720 s, 26.5 MPa, 0.34 m. r2 (impratio 100, squeeze 0.4 mm): cut
    1.721 s, 27.3 MPa, 0.36 m. The margin over 25 MPa stays thin (as rig 3's h8).
- **Post-cut hold (rig 3's blocker 1): still fails** (diagnosis corrected by r11 below). The tail creeps through the 2-pad pinch toward the
  dispenser at ~15 mm/s while the floss is under tension (r1: tip 30 -> 2 mm from the pinch centre by the cut), so at the
  cut only the last 1-2 beads are left between the pads; once the tension is gone the piece slides back out (~40 mm/s,
  pad force chattering 0 <-> 2-4 N) and falls 0.75 s (r1) / 0.5 s (r2) after the cut (rig 3: 0.3-0.45 s). The rubric's
  X6 needs the piece in hand to the end (lid close after the cut).
  - e1 (h8 geometry, elliptic + impratio 100): the pinch held the WHOLE run (no cut: the thumb clamp slipped, 20 MPa), so
    the loss follows the cut's release, not the pull.
  - A 6 cm tail reserve (TBACK 0.06, LEN 0.78; same hand path) keeps the pinch to the end of the run (r3: tip 47 -> 26 mm
    from the pinch centre at 3.1 s), but r3 / r5 (squeeze 0.3 mm) / r6 (0.4 mm) did NOT cut: the thumb clamp slipped
    (spool +3 cm in the sweep, p_max <= 0.2 MPa). r4 (r3 + the pads' own params tc 1 ms + FP 2 N): pinch lost < 1.4 s.
    r9 / r10 (+ a 24 mm thumb pad, TLB 0.024; r10 squeeze 0.3 mm): no cut either, same pattern (thumb force ~0 after
    1.6 s, spool +2-3 cm at 1.7-2.0 s, cutter p <= 0.2 MPa). So 0 / 5 with the longer tail against 5 / 5 with the
    3 cm one. EXPLAINED: the rig's sweep arc is defined for the TAIL TIP (GP) and the hand follows it shifted by
    -TBACK U, so the 6 cm set-back grows the hand-exit distance ~3 cm less in the sweep (less tension; r1 vs r3 hand z
    differs from 1.1 s). r11 (6 cm reserve, R1 0.43): CUT 1.654 s, 25.5 MPa, piece 0.40 m, stub 22.5 mm (> 20 mm);
    r12 (R1 0.44): the clamp slipped (spool +5 cm), no cut. The cut window in R1 is narrow.
  - **r11 corrects the diagnosis above:** with ~4 cm of tail still beyond the pinch at the cut, the piece still left
    ABRUPTLY 0.45 s after the cut (tail 40 mm -> 657 mm from the pinch in 0.1 s, pad force 0, as the hand decelerates
    at the sweep's end). So the post-cut loss is an ejection by the pad-bead contact (chatter), not the creep using up
    the reserve.
  - Cut robustness on the reachable plan: R1 0.39 / 0.40 / 0.41 all cut (r7 25.6 MPa, 0.36 m, stub 12.8 mm; r1; r8
    27.0 MPa, 0.37 m, stub 20.0 mm), lost 0.55 / ~0.75 / 0.3 s after the cut. 3 cm more tail beyond the pads: 0 / 3.
  - **Wrap grip (WRAP): does not fix it.** The floss starts wound 1.5-2 turns round a 16 mm finger cylinder (hexagon
    wrap, beads on the finger, mu 0.3 PTFE on skin estimate) with the tail pinched: the wrap carries the pull (0.44 m
    paid out, w1-w4) but the tail still creeps out of the pinch (w4: 20 -> 0 mm by 1.45 s) and the wrap then unwinds
    when the floss slackens at the sweep start; no cut in w1-w4. A wrap needs a locked tail (thumb on the winding).
- **Lid (rig 3's blocker 2): scene change proposed.** lid_sweep.py: the task's
  full-height lid penetrates the body from 1 to 56 deg, worst 5.2 mm at 32 deg; the proposed
  thin cap (3 mm plate + thumb tab over a 10 mm deck) is clear at every angle 0-120 deg.
  - lid_rig.py LIDCAP=1 OPEN=70 (c3_70): a thumb-tip pad under the tab lifts the cap to 75.8 deg (>= 60 deg at 0.99 s,
    hand on it), it settles at 58.9 deg after release; the close presses the top along the arc: <= 5 deg for 1.40 s, ends
    at 0.26 deg; dispenser drift 0.6 mm, holding force <= 2.0 N. Caveat: contact spikes 3.8 N at 10 ms samples.
  - Also found: the task's cutter_local (z 0.0155) is on TOP of the closed lid (lid top z 0.015 over y 0.007-0.025).
- **Not done:** a post-cut hold that lasts to the end; the builder f8_floss_dispenser; the task.yaml switch (sim_dt
  0.00025 + Newton; the rig's cone / impratio match the task scene's elliptic / 10); taskcheck.

## Task v2: thin flip cap (2026-11-22)
The v1 lid (a full-height 18 x 44 x 15 mm block) could not swing without passing up to 5.25 mm through the body
(0.2-56 deg). The parent-child contact filter hid this. Its cutter point lay on top of the closed lid. v2 replaces it
with a 3 mm cap plate plus a thumb tab over a 10 mm deck. The cap clears the body at every angle 0-120 deg (min 0.15 mm).
The exit and the cutter sit in the 2 mm cavity under the cap. Evidence: a review sweep, the cap rig
re-run c3_70 identical, taskcheck READY. Rigs from now on use the task's v2
dispenser.

## Rig 5 (2026-11-22): builder + task v3; post-cut loss = whip of the undamped limp chain, held with bending damping; not ready for L1

Files: hoigenbench/sim/objects/f8_floss.py (new builder `f8_floss_dispenser`), tasks/floss_cut/task.yaml v3, source/reach.yaml
(+5 lifted contacts), an authoring rig (fc_rig.py = rig 4's + keys DG0/DG1 (per-step pad-contact log),
SEPK0, RHO/VISC/AIRF (air), C3 on the tip capsule; diag.py; null_check.py).
No shared-library, rubric or fakes edit.
- **Builder `f8_floss_dispenser`** = a4_hinged (v2 cap, unchanged params) + the rigs' floss: strand_chain (80 x 1 cm cells,
  real 0.018 g, limp ring 0.1) on FractureHook (sigma 25 MPa PTFE TDS, edge 20 um, cut direction 70 deg), the floss's stiff
  impedance on beads / tip capsule / fibers, ball armature floor 1e-8, spool slide on the feed line (frictionloss 0.3 N)
  in a hidden straight duct (contype 64), a hidden tail rest, the cutter tab at cutter_local. New Hook `FlossSpool`: a bead
  meets the world (conaffinity 64 -> 65) and is drawn only once it has passed the exit (the spool housing shields stored
  floss; it writes only those bits and rgba alpha). Logs extra/floss_verts (81 x 3, the rubric's layout; stored vertices
  reported AT the exit), extra/floss_paid, extra/floss_cut_*. Object `floss` (entity = the 80 cells; frame = the root cell).
- **task.yaml v3:** type f8_floss_dispenser + a `floss:` param block (sources / labels inline), pending_objects removed,
  episode.sim_dt 0.00025 + physics.solver Newton declared with evidence in the header (the scene's elliptic / impratio 10
  = rig 4's r1). Taskcheck (no --starts) on the first builder version: builds, null run 2 s, dispenser still (0.0 mm), null
  rubric total 0.0, but the 2 cm tail drooped 9.4 deg (the bond keeps the straight compiled shape only to ~10 deg) -> hidden
  tail rest added, object frame moved to the root cell; re-run results below. **--starts NOT run**: one rest run takes ~9
  min at dt 0.25 ms with the body (16 starts ~2.4 h, killed after the null run).
- **Post-cut loss: cause found in the contact data (d1 / d2 = r11 replayed with per-step logs).**
  1. The 24 mm pads hold ONE bead (c74; c73 / c75 touch at times): a point pinch on a 0.018 g sphere.
  2. The pinched bead rattles: per pad N jumps 1.0-1.7 N <-> 0.00-0.04 N every few ms, with 25-220 um penetration and zero
     force (the bead leaving the pad faster than the contact damping). Friction never saturates (T <= 0.09 N vs mu N >= 1 N),
     so the loss is NOT a slip through the pads.
  3. The driver: after the cut the free cut end WHIPS. Its cell's speed grows 0.2 -> 3.4 m/s in 0.3 s (d2) while the hand
     decelerates 0.9 -> 0.3 m/s; the separated interface reaches 12-33 m/s relative speed (d1, air1). The stub end spins at
     7-24 rad/s; the blade no longer touches the floss (0 contacts). At 2.000-2.005 s (r11) one pad has 410 um penetration
     and N 0.01, the bead leaves the gap and the pads close to 0 gap; the whole 0.40 m piece then flies off at ~5 m/s.
  The limp chain's bending is almost undamped (rig floor 1e-6 N m s / rad per joint), so the hand's deceleration
  concentrates in the light free end, as in a whip.
- **Tests (r11 plan = 6 cm reserve, R1 0.43; all cut 25.4-28.0 MPa, piece 0.39-0.42 m):**
  | run | change | cut | piece after the cut |
  |---|---|---|---|
  | c3a | no torsional friction (condim 3, beads + tip capsule) | 1.632 s | lost 1.90 s (earlier) |
  | k0 | separated joints' stiffness 0 | 1.654 s | lost 2.02 s (as r11) |
  | air1 | air 1.2 kg/m3 (inertia-box model) | 1.673 s | lost ~1.95 s |
  | air2 | standard air 1.204 / 1.81e-5 + ellipsoid drag on a tape-size capsule per cell | 1.689 s | lost 1.98 s |
  | bd5 | bending damping 1e-5 | 1.681 s | **held to 3.4 s**, but creeps 7 mm/s (bead 0.4 -> 10 mm from the pads) |
  | bd4 | bending damping 1e-4 | 1.633 s (28.0 MPa) | **held to 3.4 s, no creep** (bead 3.5-6.6 mm from the hand centre) |
  | bd4r1 | r1 plan (3 cm reserve, R1 0.40) + damping 1e-4, run to 4.5 s | 1.652 s (25.4 MPa, 0.38 m, stub 8.6 mm) | **held 2.85 s to the end** (bead 4.3-6.0 mm from the hand centre) |
  So the builder takes `bend_damping: 1e-4` (N m s / rad per 1 cm bond; chosen: the floss's internal friction; a PTFE loss
  factor ~0.1 gives only ~1e-7 at 50 rad/s, so this is a numerical stand-in for internal friction plus the tape's air drag,
  labelled chosen). The hook zeroes it on a separated interface (no force across the cut).
- **Builder smoke rig (bt_rig.py: the builder's own XML, base fixed, cap opened, two capped pads pull 0.30 m along the
  feed line):** bt1-bt4 paid out 0: MuJoCo's broadphase filters body pairs by the per-body OR of geom bits fixed at
  compile time, so a stored bead switched to 65 at run time still never met a pad. Fixed (FlossSpool.bind adds bit 1 to
  the cell bodies' mask; the geom bits still gate). bt5 (6 cm tail, 24 mm pads 3 cm back): **0.299 m paid out for 0.30 m
  pulled, pinch held, 36 beads out, intact, no warnings.** bt6 (the task's own 2 cm tail, 12 mm pads 6 mm in from
  the end): **0.2998 m paid out for 0.30 m, pinch held** (tip 5.9 mm from the pad centre), 32 beads out, no warnings.
- **Audit (rule 3f + hidden colliders):** the first taskcheck failed "fracture of 'floss', which is not an object of the
  scene"; the duct / tail rest then failed as dispenser hidden colliders touching the floss. Fixed: the strand, duct and
  tail rest live in a fixed body `floss` (the floss's own group; logged first), the cutter stays the dispenser's (a blade on
  another object), constants.floss.fracture declares sigma_ptfe_Pa (sourced label), kappa, lig_pitch, blades, cell_bodies.
  audit_only.py: ok, fracture:allowed 1, hidden_collider:allowed 83, hook:allowed 2.
  **taskcheck4 (no --starts): READY** (build, audit OK: fracture:allowed 1 / hidden_collider:allowed 83 / hook:allowed 2,
  dispenser + floss still over 3 s, real null 0.00, fakes success 100 / do-nothing 0 / 14 of 14 exploits, rubric tests 18,
  reach all 11 contacts class A incl. the 5 lifted ones). It ran just before the FlossSpool body-mask fix; the
  re-run taskcheck5 (final builder) is READY too: audit OK (same counts), 2 objects still, null 0.00, reach 11/11 A.
- **Why still not ready for L1:** (1) every cut / hold rig runs on fc_rig's own geometry (exit raised 10 mm, no cap,
  gravity rotated for the roll), not on the builder's v2 deck / cavity exit: re-run the pull-cut-hold on the builder's XML
  (on the task's v2 dispenser); (2) the cut needs the rig's thumb clamp (jaw stop, rig 3) and the builder has no
  anvil: the plan must say where the holding thumb pins the floss on the v2 dispenser (the deck between exit and cutter,
  cap open) and the rig must show it; (3) the 2 cm tail starts straight along the feed line and pokes through the closed
  cap (visual only: beads do not meet dispenser geoms); (4) taskcheck --starts not run; (5) fakes.py still grafts the
  PLANNED strand onto the rest log (now the rest log carries the real one).

## Rig 6 (2026-11-22): thumb anvil in the builder; pull-cut-hold rigged on the builder geometry with bend_damping 1e-4; the damping has NO source that holds; not ready for L1

Files: hoigenbench/sim/objects/f8_floss.py (builder edits: anvil, exit slot, opt-in bend_friction),
rig fl_rig.py (new: builds the task's f8_floss_dispenser from task.yaml), anvil_check.py,
reach_thumb.yaml, runs f1-f12. No task.yaml, rubric or fakes edit.
- **Where the holding thumb pins the floss (decision).** With the cap open, the thumb presses the floss flat on the DECK
  TOP, into the corner with the near block's far wall, between the exit and the cutter (item x 1-11 mm, y >= 7 mm, deck
  top z 10 mm). The pull then bends the floss over the cutter edge (0.5 mm above the deck, 3 mm beyond the thumb), so the
  cut pivots at the deck, as rig 3's exit clamp did. The holding hand's thumb is there anyway (hold_rolled grips the
  dispenser with the thumb on its top face, ~1.5 cm away). Builder: `dispenser_anvil` (deck-top strip, 5 mm deep) +
  `dispenser_anvil_wall` (near-wall strip above the deck, 4 mm deep, face 0.2 mm inside the real wall so the floss on the
  exit line clears it at rest): floss-side copies of the two real surfaces (contype 64, meet floss beads only; the
  dispenser's own PROP geoms never meet beads), in the `floss` body (audit grouping, as the duct). Constants
  floss.anvil_local {deck, wall, thumb_pin_local [0.006, 0.0075, 0.0112], press_dir_local, x_range}. f1: a 1 mm plate let
  the thumb push the floss through it (hence 5 mm).
- **Exit slot (builder).** dbg1 (per-bead log): in the duct's 2 mm clearance the floss wandered 2 mm across the sweep
  plane at the exit and slid off the thumb. The duct's last 6 mm are now narrow across that plane (0.2 mm per side;
  `dispenser_slot0/1`, hidden like the duct; the z clearance stays, so the floss can bend down onto the deck).
- **Rig fl_rig.py (on the builder's XML):** the task's dispenser with its free joint replaced by 6 force-capped servos
  (10 N, 0.2 N m: the holding hand, rig 4's plan) at the lifted-roll pose (exit at E = (0, -0.06, 1.00), rolled 40 deg
  about world y, real gravity, not GROT); cap opened to 110 deg at the start (the open/close is rig 4's c3_70 on the v2
  cap); the task's own 2 cm tail pinched by two 12 mm skin pads 6 mm in from the end (1 N cap, bt6); a skin thumb pad on a
  1 N capped slide along item -z over the anvil, travel ending at a stiff jaw stop 0.2 mm into the floss (stand-in for the
  thumb landing on the deck through the real 60 um tape; rig 3 / chip_bag_clip precedent; solreflimit 0.5 ms, f1 showed the default
  limit lets it pass 4.7 mm). Plan: pull 0.335 m along the feed line in 0.9 s, thumb down 0.8-1.05 s, sweep about the exit
  to item -25 deg at r 0.37 in 1.2 s, carry on 6 cm, hold still to 4.0 s.
- **f4 (builder default bend_damping 1e-4): fracture cut at 1.917 s, 4/4 ligaments, p_max 26.5 MPa > 25 MPa, hand
  0.46 m/s; rubric E4 distance (parted dispenser-side vertex to the cutter) 9.4 mm (<= 20 mm); cut length 0.36 m (full
  band 35-60 cm); the piece stays in the pinch 100 % of the frames to 4.0 s (tip 1.6-3.4 mm from the pad centre);
  dispenser drift <= 0.5 mm, holding force <= 1.65 N.** The clamp let 1.9 cm pay out in the sweep before the cut; after
  the cut the stub's end stays on the anvil under the thumb.
  **f12 (R1 0.38, to 4.5 s): cut 1.806 s, 25.5 MPa, E4 9.1 mm, 0.36 m, held 100 % to 4.5 s.** Caveat (f4, f12): after the
  cut the tail drifts out of the pinch at ~1-2 mm/s (tip 1.5 -> 5.1 mm from the pad centre by 4.4 s in f12) and the stub
  keeps paying out ~1.5 cm/s once it slides from under the thumb; on the 2 cm tail's ~6 mm reserve that leaves a few
  seconds, enough for the lid close only if the plan follows soon (or re-grips).
  **f14 (1e-4 + a 2 N pinch, to 6.0 s): cut 1.928 s, 25.5 MPa, E4 9.3 mm, 0.36 m, held 100 % to 6.0 s**; the tail drift
  falls to ~1 mm/s (tip 2.0 -> 5.2 mm from 3 to 6 s) and the stub stays under the thumb (spool still after the cut).
- **The bending damping cannot be sourced at a value that holds.** Sourced bending losses, per 1 cm bond:
  - Kawabata pure-bending hysteresis (KES-FB2-A; Kyoto Municipal Institute of Industrial Technology and Culture technical
    note "KES-FB2 bending", tc-kyoto.or.jp/app/uploads/2025/04/solution026.pdf, opened 2026-11-22): two fabrics,
    2HB = 0.02 and 0.12 gf cm/cm (B = 0.02 / 0.09 gf cm2/cm). A woven fabric's hysteresis is inter-yarn friction, so it
    bounds a single tape from above. On the tape's 0.14 cm width: HB = 2HB w / 2 = 0.0014-0.0084 gf cm = 1.4e-7-8.2e-7 N m,
    a rate-independent friction moment per section = per bond (builder opt-in `bend_friction`, frictionloss on the
    intact bonds' ball dofs, zeroed on a separated interface). Viscous equivalent at the whip's joint rates (7-24 rad/s,
    rig 5 d1/d2): HB / omega = 0.6e-8-1.2e-7 N m s/rad.
  - PTFE material loss: k_b = E I / l = 0.5 GPa x (1.4 mm x (60 um)^3 / 12) / 1 cm = 1.3e-6 N m/rad (E an estimate),
    tan delta <= 0.1 near PTFE's 19-30 C transitions (Netzsch AN 246 shows a tan delta peak at 34 C; magnitude not read)
    -> c = k_b tan delta / omega <= ~2e-8 N m s/rad.
  - Air drag on the tape (rig 5 air1 / air2): does not hold.
  So the sourced value is <= ~1.2e-7, about 1000x below 1e-4.
- **Sourced-scale values fail on the builder rig, BEFORE the cut** (same plan, R1 0.37): the 2 cm tail creeps out of the
  pads at ~11 mm/s from the end of the pull and is lost at 1.4-1.55 s (the spool does not pay out meanwhile):
  | run | change | result |
  |---|---|---|
  | f5 | bend_damping 1e-7 | tail lost 1.3 s, no cut |
  | f6 | 1e-7 + pinch 3 N | lost 1.45 s, no cut |
  | f7 | 1e-7 + 3 N + slack-then-load sweep (r -5 mm until the floss is over the blade) | lost 1.45 s, no cut |
  | f9 | 1e-7 + friction form 8.2e-7 N m (Kawabata upper bound) | lost 1.45 s, no cut |
  | f11 | 1e-7 + rolling friction 0.7 mm (condim 6: the flat tape's half-width; a flat tape cannot roll in a pinch) | lost 1.55 s, no cut |
  | f10 | 2e-5 | cut 1.772 s (25.8 MPa, E4 11.3 mm, 0.35 m), then the piece creeps out (~10 mm/s) and falls at 2.5 s (held 29 %) |
  | f13 | 5e-5 | cut 1.939 s (25.6 MPa, E4 9.4 mm, 0.36 m), the piece drifts out (~5 mm/s) and falls at 3.7 s (held 84 %, not at the end) |
  | f4 | 1e-4 (builder default) | cut + held 100 % to the end |
  With 1e-4 the tail instead moves INTO the pinch during the sweep (tip 5 -> 3 mm) and the spool gives (1.9 cm). On the
  task's 2 cm tail the pinch has only ~6 mm of reserve, so any creep loses it within ~0.5 s (rigs 2-4 had 3-10 cm).
  Reading: the creep and the whip are artefacts of a 2-pad point pinch on 1 cm rigid cells (a real pinch flattens a length
  of tape); the per-bond damping is then a numerical regulariser of the discretised strand, not a material property.
  Open question: declare bend_damping 1e-4 as a labelled per-task numerical regulariser,
  or the hold must come from a different grip / finer discretisation.
- **Reach:** thumb_pin_l (the holding hand's pinch at the pin point, lifted-roll pose) class A on the current body
  (shoulder 0.363 m, pos err 0.1 mm; hold_rolled re-checked A); added to source/reach.yaml (12).
- **Not done:** sourced damping that holds (above); the cap
  open/close chained into this rig (separate c3_70 rig); the tail poking through the closed cap (visual, rig 5 item 3).
- Side note (not acted on): a dental-materials study reports PTFE FLOSS tensile strength 11.8 +- 0.8 MPa (Biomaterial
  Investigations in Dentistry, 2023, four flosses), below the builder's bulk-PTFE 25 MPa (Roechling TDS); a lower sigma
  would only make the cut easier.

## Rig 7 (2026-11-22): real floss mass; bending damping as a numerical regulariser, sweep at real mass, drape check

Files: hoigenbench/sim/objects/f8_floss.py (linear_density, tip-cap mass, bend_damping default 2e-4, labels),
task.yaml v4 (density -> linear_density, bend_damping 2e-4, comments), rig
fl_rig.py (rig 6's + BDX exact damping, NSI noslip, SPSR / SPSRCUT spool friction impedance,
TSW / BD2 switch, piece snapshots), pinch_micro.py, drape_hang.py, drape_cmp.py, runs g1-g15.
- **Real mass.** The strand weighed 1.81e-5 kg per 1 cm cell (density 1600 on the ROUND
  r 0.6 mm stand-in), 14x the floss. Now `linear_density` 1.31e-4 kg/m (sourced: ePTFE dental floss, US 5,518,012
  (W. L. Gore, 1996) worked examples 1 / 3 / 4: 131 / 137 / 128 tex at 1.0-1.2 mm x 69-91 um, 1.34-1.67 g/cc; Example 1
  taken; cross-check: the 1.4 mm x 60 um tape at virgin PTFE 2.17 g/cc = 182 tex) sets the bead density; the contact
  radius stays. Cell 1.31e-6 kg. The tip capsule's own 1e-6 kg (it nearly doubled the real tip cell) is now 1e-8.
- **Sweep at real mass** (fl_rig.py on the task's dispenser: lifted / rolled 40 deg, 2 cm tail, 1 N pads 6 mm from the
  end, thumb on the anvil; plan PUPK 0.75, R1 0.37 or 0.38; TEND 5 s; no warnings, no divergence in any run). Note: the
  builder applies max(bond's own numerical damping, bend_damping); the bond's own ZETA 0.5 damping is ~3e-7 per ball,
  already ABOVE the sourced <= 1.2e-7, so "1e-7" via bend_damping = 3e-7 (g1); g13 / g14 set 1e-7 / 0 exactly (BDX).
  | run | bending damping (N m s/rad per bond) | result |
  |---|---|---|
  | g14 | 0 (exact) | the tail slips out of the pinch at 0.36 s (start of the pull): NO cut |
  | g13 | 1e-7 (sourced upper bound, exact) | the tail slips out at 0.76 s (in the pull): NO cut |
  | g1 | builder floor ~3e-7 | the tail slips out of the pinch at 1.08 s (end of the pull): NO cut |
  | g2 / g4 | 1e-4 (old default) / + noslip 100 | cut 1.78 s, 25.3 / 25.5 MPa, E4 9.8 / 8.9 mm, 0.35 m; piece creeps out of the pinch (2.7 mm/s, hand still) and falls at 4.16 / 4.52 s |
  | g8 | 2e-4, R1 0.37 | cut 1.777 s, 25.75 MPa, E4 10.8 mm, 0.35 m, held 100 % to 5.0 s (tip 6.0 mm from the pad centre) |
  | g9 | 2e-4, R1 0.38 | cut 1.761 s, 25.33 MPa, E4 9.7 mm, 0.35 m, held 100 % to 5.0 s (tip 5.5 mm) |
  | g6 | 3e-4, R1 0.37 | cut 1.781 s, 25.23 MPa, E4 10.8 mm, held 100 % (tip 3.9 mm) |
  | g10 | 3e-4, R1 0.38 | cut 1.755 s, 25.19 MPa, E4 10.3 mm; piece lost at 3.99 s (held 69 %) |
  | g7 | 1e-3, R1 0.37 | cut 1.768 s, 25.63 MPa, E4 9.5 mm, held 100 %, no creep (tip 0.4 mm) |
  | g15 | FINAL builder (default 2e-4, no override), R1 0.38, to 6 s | identical to g9 to 5 s (cut 1.761 s, 25.33 MPa, E4 9.7 mm, 0.35 m); tip creeps 0.4 mm/s, piece lost at ~5.8 s (held 95 %) |
  | g16 | FINAL builder, 2 N pinch (rig 6 f14), R1 0.38, to 8 s | cut 1.730 s, 25.26 MPa, E4 9.5 mm, 0.35 m, held 100 % to 8.0 s (tip 2.4 mm, drift ~0.5 mm/s), piece settling (mean 2.3 mm/s at 7.5 s) |
  | g5 | 1e-4 + stiff spool friction impedance (0.5 ms) | no give at the spool: the tail slips out at 1.74 s, no cut |
  | g11 / g12 | g9 / g10 + stiff spool impedance from the cut on | stub stays at the cutter (12.7 / 9.6 mm); piece creep UNCHANGED (g11 held, g12 lost 3.94 s) |
  So at real mass the regulariser is needed for the CUT itself (the success item X3), not only for the hold, and real
  mass does not remove the creep (it is faster at 1e-4 than with the old mass). Chosen: **2e-4**, the smallest value that
  cut AND held to the rig's end on both plans (g8, g9; = the builder default now). The hold is marginal around 2e-4-3e-4
  (g10 drops at 3e-4 where g9 holds at 2e-4: not monotonic), so a plan must not rely on a long passive hold (below).
- **Label:** builder + task.yaml: "NUMERICAL regulariser of the 1 cm bead discretisation, ~1700x the
  material value (<= 1.2e-7: Kawabata 2HB, PTFE tan delta), standing in for the tape's flat contact in a pinch vs the
  beads' point pinch".
- **Drape check (drape_hang.py).** A 35-cell cut piece (real mass, the builder's
  bond / armature settings) clamped at the pinched cell and released straight and level. Damping cannot change the rest
  shape, only how fast it is reached. Reference = the chain's static rest shape (settled 20 s with 3e-5, speed 0.0 mm/s):
  it bends down over the first ~5 cm and hangs vertically 43.6 mm out from the clamp (profile every 5 cells, mm out /
  down: 0/0, 31/36, 40/86, 42/136, 43/186, 43/235, 44/285, 44/335). With 2e-4 the piece is within max 9.4 / 3.7 / 1.2 mm
  (mean 6.7 / 2.7 / 0.9) of that shape at 3 / 5 / 8 s, rest speed 0.46 mm/s at 8 s: same drape, no stiffening. Without
  the regulariser (builder floor) the chain is still swinging at 8 s (12 mm off, 34 mm/s; 192 mm off at 5 s).
  Caveat (not the damping): the bond's bending stiffness (lig_ring 0.1: ~9e-5 N m/rad per bond) is ~70x the tape's
  E I / l ~1.3e-6, so at real mass the rest shape is stiffer than real floss (elastogravity length ~7-9 cm vs ~2 cm):
  the hanging piece's top 5 cm curve more gently than floss. Not changed.
- **Rig 6's caveat, post-cut tail creep in the pinch: NOT fixed by real mass.** At 2e-4 the piece's tip drifts 0.4-1 mm/s
  after the cut with the hand still (g8, g9), after a ~2.5 mm jump at the cut; 1e-3 stops it (g7). Root cause not found:
  - the same 2-pad pinch on a 12-cell strand holds a 0.3 N pay-out pull with 0.03 mm slip (pinch_micro.py), so it is
    not the pad / bead contact alone;
  - noslip 100 (g4) does not stop it; it is not driven by the stub's pay-out (g11 / g12 stop the stub, same creep).
  - The stub's pay-out after the cut (8-16 mm/s) IS a soft-constraint creep of the spool's frictionloss (default
    solreffriction 0.02 on a 0.2 g moving mass): a 0.5 ms impedance from the cut on stops it (g11 / g12). Not put in the
    builder: from the start it removes the spool give that the sweep relies on (g5: the tail slips before the cut).
  For L3 the plan should close the pinch harder (g16: 2 N holds to 8 s, 6.3 s after the cut) and/or re-grip the piece soon after the cut (X6 needs it
    in hand at the episode end, 30 s), and expect the stub to pay out unless the thumb keeps it pinned.
- Side note: the patent's ePTFE floss breaks at 35-45 N (tenacity 18-33 g/tex), an axial strength far above the
  builder's bulk 25 MPa; the blade criterion is a transverse (cutting) failure, for which the bulk value stays the
  stand-in (not changed).
- **taskcheck** on this builder (real mass, 2e-4; official start, `taskcheck floss_cut --qa`): READY (audit OK,
  objects rest, success 100, exploits 14/14, reach 12/12 A, 18 tests).

## Rig 8 (2026-11-23): cause of the post-cut creep found (a rig artefact); one chained 30 s run: cut by the fracture law, piece held to the end with no creep, cap closed, stub stays

Files: rig fl_rig.py (rig 7's + checkpoints SAVE / LOAD, per-step TRACE / DUMP
diagnostics, HKV, INTEG0, THUP, the cap thumb TC0 / CF), summ.py, run.sh, reach_cap.yaml, reach_cap2.yaml, runs (b0, p0-p5,
q1-q2, t0-t5, d5, r1-r2, c1-c4, f1-f2). source/reach.yaml: + close_lid_l, close_lid_far_l. No builder, task.yaml, rubric or
fakes edit (so no --starts re-run).
- **Cause of the creep: the rig 6 / 7 holding-hand servo chattered, and a cut piece is integrated
  through its tree ancestors.** Two parts:
  1. *The rig.* The dispenser's 3 rotation servos were kp 20, kv 0.2 on a body of ~1e-5 kg m^2 under Euler at dt 0.25 ms
     (h kv / I ~ 11: the explicit actuator damping is unstable). d5 (8 consecutive steps of the hold): their torque flips
     between the +-0.2 N m caps and the dispenser's angular velocity between +-3 rad/s EVERY step (qacc +-24 500 rad/s^2;
     0.75 mrad amplitude, invisible in the 10 ms position logs). The dispenser carries the whole floss tree.
  2. *The mechanism.* After the cut the piece is still a child of the stub in the kinematic tree, through the cut
     interface's 6 free joints (slides in the parent's frame, then the ball). With a rotating ancestor the piece's world
     pose stays put only if those slides counter-move; semi-implicit Euler then displaces the piece by 0.5 h^2 w^2 r per
     step (outward from the ancestor's axis; r = distance to the piece), a position drift that is NOT in qvel. Friction is
     a velocity constraint, so the pinch cannot see or stop it. Predicted 0.5 x 2.5e-4 x 9 x 0.44 m = 0.5 mm/s; measured
     t1 (zero gravity, 400 steps): finite-difference tip velocity (-0.52, 0, -0.29) mm/s while J qvel at the tip is
     (0.003, 0.7, -0.05) mm/s and the pads' friction forces are ~0.3 mN.
  Ruled out on the way (from the post-cut checkpoint b0 = g16 at 3.5 s; each probe 2-4 s): gravity (p1: zero gravity,
  same creep and same stub pay-out), the thumb on the stub (p2: thumb lifted, same), the rig pads' damping (q1 / q2), the
  solver (Newton converges in 3-8 iterations). Bending damping 1e-5 (p4) and ball armature 1e-6 (p5) change the rate or
  the direction, not the cause. The stub's pay-out (7.6 mm/s, 143 mm at 22 s) was the same chatter shaking the stored
  chain out through the spool's soft friction (trace t2 / t3: the spool velocity alternates 13 / 3 mm/s every step).
- **Stable rig = this rig with HKV 0.02 (h kv / I ~ 1) and INTEG0 implicitfast (the task scene's integrator).** r1
  (implicitfast alone) and r2 (Euler + HKV 0.02) agree. Then:
  - the tail no longer creeps in the pinch BEFORE the cut either (tip 5.9 -> 5.7 mm from the pad centre over the pull
    and sweep; rig 7: 6 -> 0.5 mm), the dispenser's angular speed is <= 0.01 rad/s, the spool does not pay out by itself;
  - **Rig 7's plan no longer cuts** (r1 / r2: R1 0.38, 1 N thumb: p_max 17.6 MPa, then the uncut floss is pulled out of the
    pinch). Rig 7's 25.3 MPa cut (1 % over the strength) leaned on the chatter. The cut window in the stable rig is narrow:
    | run | plan (PUPK 0.75) | result |
    |---|---|---|
    | r1 / r2 | R1 0.38, thumb 1 N, pinch 2 N | no cut, 17.6 / 17.7 MPa |
    | c1 | R1 0.40, thumb 1 N, pinch 2 N | no cut, 13.8 MPa |
    | **c2 / f1** | **R1 0.40, thumb 3 N, pinch 2 N** | **cut 1.7505 s, 25.51 MPa, 4 / 4 ligaments** |
    | c4 | R1 0.40, thumb 3 N, pinch 3 N | 1 of 4 ligaments (25.28 MPa), then the tail is pulled out |
    | c3 | R1 0.40, thumb 3 N, pinch 4 N | no cut, 10.6 MPa; the strand snags on the cutter, 10 N on the holding servo |
    | f2 | R1 0.41, thumb 3 N, pinch 2 N | no full cut (25.19 MPa), tail pulled out at 1.71 s |
    So 1 plan of 6 cuts (c2 and f1 are the same plan; f1 has the cap thumb parked). In c2 / f1 the floss tension reaches
    the pinch's capacity (2 x 2 N, mu 1): the tail slips 4.9 mm in the sweep and 3.4 mm more at the cut (tip 5.9 -> 1.0 ->
    -2.9 mm from the pad centre; +0.86 -> -2.55 mm in the 60 ms round the cut): the slipping pinch limits the tension. With a firmer pinch the strand snags on the blade without loading its cutting
    direction (the fibers are 1 cm capsules with a notch at each cell centre).
- **f1: ONE chained run on the task's builder, 30 s, no glue** (args PUPK 0.75 R1 0.40 TFB 3 FP 2 HKV 0.02 INTEG0
  implicitfast THUP 2.3 TC0 3.0 CF 3 TEND 30; 0 warnings; wall 34 min):
  | phase | result |
  |---|---|
  | pull 0.335 m in 0.9 s, thumb pin 3 N, sweep to item -25 deg at r 0.40 | spool 0.335 m at 1.0 s, hand 0.77 m/s at the cut |
  | cut (fracture law only: rule 3f, no pre-cut, no timed release) | 1.7505 s, 4 / 4 ligaments, p_max 25.51 MPa > 25 MPa, E4 distance 9.0 mm (<= 20), cut length 0.36 m |
  | thumb lifts off the stub 2.3-2.6 s | - |
  | cap close by the cap thumb 3.0-5.5 s (reach over the free edge, press the outer face along the arc, 3 N cap) | 110 -> <= 5 deg at ~4.5 s; **E5 at 4.50 s** (<= 5 deg for 0.2 s, thumb on the cap in the 0.5 s before); press 2.65 N; -1.18 deg after the thumb leaves, to the end; dispenser moved <= 1.0 mm, <= 0.26 rad/s |
  | hold to 30.0 s (2 N pinch, hand still) | **piece in the pinch on 100 % of the frames after the cut and at the last frame**; tip -2.917 mm (2.5 s) -> -2.926 mm (30 s) along the cell axis: 0.009 mm in 27.5 s; tip world position constant to 1 um |
  | stub | 10.7 mm from the cutter at 30 s (9.0 at the cut); the spool goes 0.3544 -> 0.3528 m (retracts 1.6 mm in 25 s, the gravity creep of the soft spool friction); no pay-out |
  f2 (no cut) shows the same cap close with the uncut floss across the deck (-1.2 deg, 2.65 N).
- **Reach (current body, lifted-roll pose):** close_lid_l (press on the closed cap's top) A, 0.4 mm, shoulder 0.368 m;
  close_lid_far_l (first touch on the far face of the cap at 110 deg) A, 0.6 mm, 0.392 m (finger along item +x; with the
  finger along item -z it is B, 24 mm). Added to source/reach.yaml (14 rows).
- **Limits, stated for L3:**
  1. The cut is shown on ONE plan with a 2 % pressure margin, and it needs the pinch to slip at ~4 N. It is not robust
     (table above). 2.5 mm of the tip capsule stays inside the pad after the slip.
  2. The drift mechanism is a property of the strand lattice, not only of the rig: any held cut piece drifts by
     0.5 h w^2 r while the dispenser or the stub end rotates (0.11 mm/s per (rad/s)^2 at r 0.44 m). Human-speed motion is
     harmless (un-rolling the dispenser 40 deg in 1 s: ~0.04 mm); a chattering holding contact is not. An L3 plan must
     hold the dispenser without chatter while the piece is held, or put it down gently.
  3. Rigs 6 / 7's sweeps (the need for bend_damping, the value 2e-4, the pre-cut tail creep "artefact of a point pinch")
     were all measured in the chattering rig. Not re-examined here; the regulariser may be needed less than reported.
  4. Rig hands, as before: two pad pinch, a pin thumb that meets beads only, a separate cap thumb (the same thumb later).
     Paid-out beads still pass through the deck and the cap (builder KNOWN LIMITS), so the stub cannot block the cap.
- **taskcheck floss_cut --qa** (builder and task.yaml unchanged; reach.yaml + 2 rows).
