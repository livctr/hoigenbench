# split_pill: feasibility (2026-11-14; PENDING_PHYSICS)

## 1. Reach (source/reach.yaml; hgb taskcheck)

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| Lift the lid's free end | R pinch from above | (0.003, 0.22, 0.765) | A |
| Tip pinch on the tablet on the table | R pinch, fingers down | (0.10, 0.20, 0.742) | A |
| Set the tablet into the V-slot | R pinch over the slot | (-0.025, 0.22, 0.754) | A |
| Thumb press on the closed lid's front | R press | (0.003, 0.22, 0.762) | A |

All four are 20-22 cm onto the table, inside drink_water's cup band (0.64 m from the right shoulder), so class A/B is
expected; taskcheck's reach check is the record. The perturbed starts move the cutter <= 2 cm and the pill <= 3 cm.

## 2. Mechanism rig

The law itself is validated separately on a joint driven
quasi-statically (breakaway rig: peaks within 0.1-0.7 % of design, residuals exact, closing
free). The cutter rig: the base fixed (rig only), the tablet in the V-slot, the lid falls onto it under its own weight,
then a press force at the lid's front ramps 0 -> 30 N over 3 s (as the hinge torque F x lever, rig only). Solver as
body v3 (implicitfast, CG, elliptic, impratio 10, noslip 10, dt 2 ms). Tablet impedance solref 0.004, solimp
0.995-0.9995 (the stiffest that stayed stable).

| case | lid weight alone splits? | press at the split (N) | blade force at the split (N) | lid at the split |
|---|---|---|---|---|
| score up, on the blade line | no (0.73 N) | 7.3 | 51 (spike) | -2.6 deg (past closed) |
| score turned 20 deg | **yes** | (19.7) | 34 | 4.5 deg |
| 1 mm off the line | no | 22.5 | 37 | 3.6 deg; then the tablet diverged (NaN warnings) |
| score down | no | never splits | 17 max | past closed |
| score across the blade | **yes** | (1.8) | 95 | 6.4 deg |
| lid weight only, 10 s | no | - | 0.98 max | rests at 4.6 deg |

Design: the split at a blade force of 26.79 N (Okada 2016), i.e. ~16 N on the lid's front (lever 1.71).

**Reading: the law is right, the contact cannot carry the load.**
- A 0.1 g half-tablet squeezed between the blade and the base cannot sustain tens of newtons in this solver. MuJoCo's
  soft contacts are mass-normalised: the steady penetration for a force F is about F x (1 - d) / d / (m k), with
  k = 1 / timeconst^2 = 62 500 s^-2 at the 4 ms floor (refsafe: >= 2 dt). For m = 0.1 g and d = 0.999 that is ~4 mm at
  27 N: the blade passes through the 3 mm tablet. A near-hard impedance (d = 0.9999) diverged on the lid's first touch;
  d = 0.995-0.9995 (used) is stable at rest but the blade still sinks through before the hinge loads, and impact
  spikes split it at the wrong time (the lid's own weight split a turned tablet).
- So the blade force at the split is 34-95 N instead of 26.8, sometimes 0 (impact), and the lid ends past its closed
  stop. Not faithful. The task is **pending_physics**.
- The same limit applies to any free sub-gram object loaded hard through contact (pills, small caps on their own). It
  does not apply to light parts attached by a joint to a heavier body (the TV button, the juice-box foil flap): the
  joint's armature and the body's mass enter the contact's effective mass.

## 3. Scene and audit (hgb taskcheck)

The scene builds; the audit after reset must be clean (two free objects; BreakawayHook and JointLogHook are object
mechanism hooks from hoigenbench.sim.objects; one object-internal exclude, the lid and its base); the tablet and the
cutter must rest still.

## 4. Physics notes: the gap and the planned physics

- **The gap.** The scored tablet's contact cannot transmit its sourced dividing strength (section 2).
- **Planned physics (any one closes it):**
  1. a smaller physics step for the scene (dt 0.5 ms quarters the timeconst floor: k x 16, penetration / 16, ~0.25 mm
     at 27 N) - a scene-wide cost (4x);
  2. per-contact absolute stiffness for light free bodies (not in MuJoCo 3.14 / 4.0.1: solref is always
     acceleration-level);
  3. a heavier tablet: rejected, the 0.2 g mass is sourced (Okada 2016) and the catalog says a mass floor is a fidelity
     change.
- **What the rubric expects from the planned physics:** the score joint gives way when the blade presses the tablet at
  ~26.8 N, with a hand on the lid, nothing else on the tablet, the tablet in the V-slot (rubric.md section 0, E7). The
  rubric is complete and tested on synthetic logs now.
- **No material separates:** the halves stay hinged (text.md adaptation 2); the halves fold into the groove.

## 5. Items nobody has passed yet

Every item from E2 on: no policy has run this task. The hard skills:
- the tip pinch of an 8 x 3 mm, 0.2 g tablet off the table (catalog pill_tablet; the precision family's held-out
  success is low);
- turning the tablet in the fingers so the score lines up with the blade;
- the press itself (blocked by section 2).

## Rig: timestep (2026-11-21): NOT L1 yet; the split is faithful at sim_dt 0.25 ms, the press by a free hand on the FREE cutter is not shown

Rigs: `pc_rig.py` = the s.2 rig with env knobs DT, SOLREF, SOLIMP, TAU, BT,
CASES, TRACE, OUT; `sp_rig.py` = the task's objects on the table with stand-in hands (rig kit); `env_rest.py` = the task
env with overrides. The tablet stays on the BreakawayHook (own joint, sourced strength, halves stay
connected: text.md adaptation 2); the fracture lattice is not needed here.

**1. Timestep sweep (pc_rig.py: base fixed, press as a hinge torque ramp 0 -> 30 N in 3 s).** "Load" = the net DOWNWARD
force of the blade on the tablet (the s.2 rig summed contact normals, which double-counts once the score wedges on the blade).

| run | sim_dt, tablet solref, tau_peak | result |
|---|---|---|
| base | 2 ms, 0.004, 0.0201 | the s.2 picture: blade sinks 1.2-2.9 mm, lid ends past its stop, NaN warning |
| c1/d1 | 0.5 ms, 0.001 (= 2 dt), 0.0236 | nominal 23.6 N, pen 0.34 mm, but misaligned cases erratic (10-47 N, spikes) |
| e1 | 0.5 ms, 0.001, 0.0268 | nominal 25.9 N; 3 of 8 misaligned cases DIVERGE (QACC NaN on the tablet's rotation) |
| f1, f2, f4 | 0.5 ms with solref 0.0015 / 0.002 / stiffer solimp | blade sinks through or diverges |
| g2 | 0.333 ms, 0.001, 0.0292 | clean except "across" (splits at 39 N with a 96 N spike) |
| **g1** | **0.25 ms, 0.001 (= 4 dt), 0.0292** | **clean, 0 warnings (table below)** |
| g3 | 0.25 ms, 0.00075, 0.0292 | clean, loads ~10 % higher, 2 misaligned cases do not split below 30 N of press |

Blade thickness 0.2 / 0.1 mm (d2, d3): the edge slips between the two convex halves, worse; 0.6 mm stays.

**g1 (the proposed setting: episode.sim_dt 0.00025, pill params {solref: 0.001, tau_peak: 0.0292}):**

| case | press at the split (N) | load at the split (N) | lid at the split | penetration |
|---|---|---|---|---|
| score up, on the line | 15.3 | **26.6** (sourced 26.79) | 3.5 deg (stop = 0) | 0.36 mm |
| fast press (0.5 s ramp) | 15.0 | 25.2 | 3.5 | 0.35 |
| yaw 5 deg | 12.3 | 21.4 | 3.7 | 0.36 |
| yaw 10 deg | 25.0 | 42.1 | 4.9 | 0.35 |
| yaw 20 deg | 29.4 | 50.1 | 5.1 | 0.32 |
| 0.5 mm off the line | 21.2 | 35.5 | 5.1 | 0.28 |
| 1 mm off the line | 12.0 | 20.6 (peak 34) | 3.2 | 0.66 |
| score down | 18.5 | 31.2 | 5.2 | 0.29 |
| score across the blade | no split to 30 N of press | 52 max | 5.2 | 0.37 |
| lid weight 10 s / lid dropped from 60 deg / press held at 12 N | no split | 1.2 / 1.3 / 21 max | 4.9 / 4.9 / 3.7 | 0.02-0.33 |

Reading: on the line the split is at the sourced force (-0.7 %); the lid's weight, a dropped lid and a 12 N press do not
split it; across the blade it does not split. Misalignment inside the rubric's slot band (20 deg / 1 mm) moves the load
to 21-50 N (the 0.6 mm flat edge wedges on the 60 deg score walls; contact geometry, not a script): only the aligned
cases are within +-20 %. Press 12-29 N (rubric C2 full credit <= 25 N).

**2. The task env at 0.25 ms (env_rest.py, body v4):** audit OK, cutter and pill drift 0.00 mm over 5 s, 35 s wall for
6 s simulated (14 s at 2 ms): a 40 s episode costs about 4 min instead of ~1.5 min.

**3. Hands (sp_rig.py; cutter FREE on the table; pinch pads + a fingertip pad on force-capped servos; dt 0.25 ms):**
- A open the lid: pinch its sides (0.15 N per pad), arc to 105 deg: lid at 98-101 deg, stays open, cutter moved
  0.4 mm. With 0.4 N per pad the 25 g cutter is dragged 13 mm (it weighs 0.25 N): a light grip or a second hand.
- B pinch the 0.2 g tablet off the table (pads across the score's ends, ~0.1 N), lift 27 mm, carry, set down over the
  slot: score 0.1-0.3 mm from the blade line, yaw kept (0 and 8 deg starts), flat. Release gap <= 9.5 mm: wider pads
  catch the side rims.
- C tip the lid past vertical with the fingertip: it falls and rests on the tablet at 5.0 deg, tablet not split,
  blade load 0.06 N (sr4: stays so for 4 s).
- **D press the lid's front with the fingertip pad: NOT shown.** In 9 variants (default cutter contact; cutter solref
  0.001 / 0.002 with solmix 10 / 1000 and stiff solimp; finger servo kp 300-1500) the press chatters from ~2-8 N of
  finger force and the free cutter slides 7-21 mm, or the stack diverges (sr1: 510 N), or the blade passes through
  (sq1: equal solmix lets the cutter's softer solimp into the blade-tablet contact). Causes seen: the 18 g base sinks
  0.4-1 mm into the table under the press and rocks (same mass-scaled softness, now base-on-table); the stand-in
  finger's lateral servo is soft (1 N/mm). Not yet tried: the press with the base held by a second pad (people hold
  the base), a stiffer lateral finger servo, the press nearer the blade, the real hand's skin.

**4. Builder (opt-in only, defaults byte-identical, checked against the previous builder):** `scored_tablet`
params `solref`, `solimp`; `pill_cutter_hinged` params `solref`, `solmix`, `solimp`. task.yaml is NOT changed (a
per-task sim_dt was not yet allowed).

**Verdict:** the section 2 blocker (the contact cannot carry the dividing force) is removed at sim_dt 0.25 ms, not at
0.5 ms. L1 still needs D on the free cutter (or with the base held) and then task.yaml + taskcheck.

## Rig: solver (2026-11-21): the fingertip press on the FREE cutter works once the contact solver converges; task.yaml NOT switched yet

Rig: `sp4_rig.py` = the timestep rig's sp_rig.py + options: HOLD / HP / HK a second
pinch on the base's sides (the left-hand stand-in), FM fingertip mass, FR round fingertip, KPXY, PX, `P_<key>=` physics
overrides (solver, iterations, noslip_iterations), TR / EV a 1 kHz trace window, and two DIAGNOSTIC-only switches,
BASEFIX and TORQUE, that are not evidence; `batch.sh "<args>" ...` runs variants in the env pool and prints one line
each. All at sim_dt 0.25 ms, tablet solref 0.001, phases A-C as in the timestep rig.

**Cause of the timestep rig's phase D failure: the CG solver did not converge in 100 iterations, not the hands and not the base.**
- Holding the base (5 N per pad) stops the sliding (shift 0.8-2.7 mm instead of 7-21 mm) but the tablet is still
  thrown out at 3-7 N of finger force (h1-h7); so are a base with heavily damped freedoms (d1, d2), a 10-50 g
  fingertip (m1-m5) and a round fingertip (r1-r5). A 1 kHz trace (t1) shows the finger-lid contact switching between
  0 and 13 N every millisecond while the tablet hops 0.3-0.9 mm. Even the hinge-torque press fails when the hold pads
  are present (q1, q2), and works without them (q3: 28.5 N): more contacts in the scene, not a different load path.
- With `iterations: 400` (CG) or `solver: Newton` (the task's other physics unchanged, noslip 10) the same press
  splits the tablet in every variant, **with or without the base held**, 0 warnings:

| run | solver, tau_peak | variant | finger on lid at the split (N) | blade load, max over the last 30 ms (N) | lid at the split | cutter shift max | hand on the tablet |
|---|---|---|---|---|---|---|---|
| n3 | CG 400, 0.0292 | base held | 15.5 | 28.6 | 3.5 deg | 0.49 mm | 0 |
| v1-v3 | CG 400, 0.0292 | held; 0.5 mm off / yaw 5 / both | 21.6-21.9 | 38.3-39.0 | 5.0 | 0.49-0.56 | 0 |
| v4 | CG 400, 0.0292 | base NOT held | 20.8 | 37.0 | 5.0 | 0.40 | 0 |
| n1 | Newton, 0.0292 | held | 21.9 | 38.9 | 5.1 | 0.55 | 0 |
| v5 | Newton, 0.0212 | held | 16.9 | 30.2 | 5.2 | 0.55 | 0 |
| x1, x2 | Newton, 0.0205 | not held / held | 11.6 / 11.7 | 21.5 / 21.5 | 3.7 | 0.42 / 0.49 | 0 |
| x5 | Newton, 0.0205 | not held, 0.5 mm off | 11.8 | 21.8 | 3.7 | 0.42 | 0 |
| w1, w4 | Newton, 0.0188 | held / not held | 11.1 | 20.5 | 3.7 | 0.42-0.49 | 0 |
| w2, w3 | Newton, 0.0188 | 0.5 mm off / yaw 5 | 14.9 / 22.1 | 26.3 / 39.5 | 5.2 / 5.1 | 0.5 | 0 |
| x3 | Newton, 0.0205 | no press (lid weight, 4 s) | - | no split, 0.1 | 5.1 | 0.31 | 0 |
| x4 | Newton, 0.0205 | press capped at 10 N | 10.1 | no split, 18.8 max | 4.9 | 0.35 | 0 |

- Reading. (1) The press is shown: finger <= 25 N, cutter shift < 0.6 mm, no hand on the tablet, the tablet stays under
  the blade. (2) The timestep rig's tau_peak 0.0292 was calibrated with the under-converged CG solver: converged, it gives 37-39 N
  (+40 %). (3) Converged, the load at the split has two regimes: the blade seated in the score (lid 3.7 deg): 20.5-21.8
  N for tau 0.0188-0.0205; not seated (lid 5.0-5.2 deg): 26-39 N. So one tau_peak does not put every aligned case
  within +-20 % of 26.79 N; 0.0205-0.0212 gives 21.5-30.2 N, inside the rubric's reading (>= half the dividing force)
  and C2's <= 25 N of finger force. A final calibration (pc_rig.py with the solver switched; it hardcodes CG) is left.
- After the split the halves fold only 0.4-12 deg and the lid stays at 4.8-5.8 deg under 25 N (the halves wedge under
  the flat blade). E6's "lid <= 15 deg" holds; check X4 / X5 on a log before claiming more.
- Cost: 5 parallel 16 s rig runs at 0.25 ms with Newton took 26 s wall in total (the rig has no body).

**Proposed task settings (NOT applied here):** `episode.sim_dt: 0.00025`, `physics: {noslip_iterations: 10,
solver: Newton}` (or `iterations: 400`), pill `params: {solref: 0.001, tau_peak: 0.0205}` (re-calibrate), no cutter
params, no base hold needed (the text already lets the left hand steady it). Then `hgb taskcheck split_pill
--write-rest --starts`, the header / text.md adaptation 4, and the L1 check. The full env with the body and Newton
at 0.25 ms was not timed.

## Rig: calibration (2026-11-21): task.yaml SWITCHED to per-task numerics; calibrated; taskcheck READY

task.yaml v2: `episode.sim_dt: 0.00025`, `physics: {noslip_iterations: 10, solver: Newton}`, pill `params: {solref:
0.001, tau_peak: 0.0235}`; no cutter params, no base hold. Status implemented; header and text.md adaptation 4 rewritten.
The press rig is the timestep rig's `pc_rig.py` with
`SOLVER` (default Newton); the hand rig is the solver rig's sp4_rig.py, runs f8a-f8d.

**Calibration under the converged solver** (hand-less press rig, base fixed, net downward blade load in the last 20 ms):

| tau_peak (N m) | up (seated, lid 3.8 deg) | yaw 5 | 0.5 mm off (lid 5.2 deg) | score down |
|---|---|---|---|---|
| 0.0195 | 17.8 | 14.1 | - | - |
| 0.0205 | 18.7 | 15.3 | 26.4 | - |
| 0.0212 | 19.1 | 16.0 | 27.1 | 26.9 |
| 0.0220 | 19.9 | 16.1 | 28.0 | 27.6 |
| 0.0230 | 19.9 | 17.7 | 29.0 | 28.5 |
| **0.0235** | 20.3 | 18.0 | 29.5 | 29.0 |

Two regimes remain (solver rig): blade seated in the score (~880 N per N m) and not seated (~1260 N per N m), so no single
tau_peak puts both at 26.79 N. 0.0235 is CHOSEN to centre them: the stand-in fingertip on the FREE cutter (f8a-f8d:
aligned, 0.5 mm off, yaw 5, both + base held) splits at 23.7 / 23.7 / 30.2 / 32.4 N of blade load (-12 % .. +21 % of
the sourced 26.79 +- 2.26 N) with 12.8-18.2 N of finger force (C2 full <= 25 N), cutter shift <= 0.51 mm, no hand on
the tablet, 0 warnings. Full 12-case set at 0.0235: yaw 10 / 20 deg 34.7 / 41.8 N (press 20.6 / 24.5 N), 1 mm off
35.9 N; **no split** for score across the blade (51 N max), lid weight 10 s, lid dropped from 60 deg, 12 N press.

**Rubric reading** (not a change): E7 reads `K.force(lid, pill)` = SUMMED contact normals, which is >= the net load;
the gate is 13.4 N, every split above carries >= 18 N net, so the gate cannot fail a real split and a lid-weight or
12 N press never breaks the joint in the first place. After the split the halves fold 3-16 deg (hand rig) and the lid
ends at 4.8-5.8 deg (E6: <= 15 deg). X5 (both halves inside the cutter) holds in every run: the halves stay under the lid.

**taskcheck** (`--write-rest --starts`): READY; audit OK, 16/16 starts, rest drift < 2 mm, reach A x4 on v4,
exploits 14/14, rubric tests pass. Cost: 181 null frames (3 s) in 23 s wall, so a 40 s episode is ~5 min.

**Not shown:** the body's own hand doing the four interactions (rig-only stand-ins, as L1 allows); the full env with
the body was run only as the null / rest runs.

## Rig and body (2026-12-04): task v3 = a larger real tablet

Press rig (the calibration rig's pc_rig.py with TABP / CUTP param overrides; Newton,
0.25 ms, tablet solref 0.001): tablet d 10.1 mm, h 4.1 mm, 375 mg, score 2.05 mm / 60 deg, F_divide 46.2 N (inferred);
cutter pill_r_for_v 0.00505, pocket 0.005. At tau_peak 0.042 the net blade load at the split is: aligned 38.6 N, fast ramp
42.4, score down 40.8, 0.5 / 1 mm off 48.9 / 52.4, yaw 5 / 10 deg 58.4 / 51.1 N (press on the lid 21.9-33.4 N); NO split:
yaw 20, score across (to 50 N of press), lid weight 10 s, lid dropped from 60 deg, 12 N and 15 N presses; 0 warnings,
penetration <= 0.57 mm. Body (a plan, official start): the lid side pinch opens the lid to 78 deg and it stays;
the tablet pinch lifts it 50 mm; set down in the V 2.2 mm off the blade's line (E5 needs 1 mm); the lid pinch closes the lid
onto it (7.4 deg, no split). The palm-heel press is out of reach at the lid's front (53 mm IK error at plan time, any
heading / tilt); a fingertip press is next. taskcheck --write-rest --starts READY after the layout move.


## Body chain (2026-12-04): task v4 = layout for the palm press and a flat set-down

Cutter [0.03, 0.14] yaw +20 deg, tablet [0.12, 0.14] (rubric unchanged). Plan-time scans (press,
lean, flat placement, lid and tablet). Official run (the reference plan):
95.55, E1-E8, audit OK. MEASURED: the lid side pinch opens the lid past vertical (rests at 99 deg); the tablet is carried flat
(tilt 3 deg) and turned about the vertical only, set in the V 0.3 deg from the blade, lowered to 0.5 mm and released
(E5); the lid pinch closes the lid onto it (7.4 deg); a palm-heel press (thenar pad, fingers up 35 deg, 8 deg seated lean,
drive tilted toward the hinge) splits it at ~32 N on the lid (blade ~45-52 N); home. Motion caveats: the closing arc runs
the elbow nearly straight (4-30 deg for 4.5 s), forearm pronation 70-74 deg for 11 s, wrist deviation 20-24 deg for 14 s.
taskcheck --write-rest --starts was run on v4.
