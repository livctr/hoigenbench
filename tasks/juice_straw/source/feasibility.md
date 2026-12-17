# juice_straw: feasibility (2026-11-14; draft)

## 1. Reach (source/reach.yaml; checked by hgb taskcheck)

| contact | hand, kind | point (m) | class |
|---|---|---|---|
| Pinch on the straw's top end above the sleeve | R pinch, fingers down | (0.005, 0.197, 0.840) | A |
| The extension in mid-air (upper tube) | R pinch | (0.0, 0.12, 0.98) | B |
| The lower tube held during the extension | L pinch | (0.0, 0.12, 0.93) | B |
| The straw held over the foil hole | R pinch | (0.0405, 0.22, 0.88) | A |
| The box held by its narrow sides | L power-like | (-0.012, 0.22, 0.80) | B |

All contacts lie 12-22 cm onto the table in front of the body, inside drink_water's cup band; the perturbed starts move
the box <= 3 cm and turn it <= 20 deg.

## 2. Mechanism rigs (an authoring rig)

Script: an authoring rig (body v3's solver: implicitfast, CG, elliptic, impratio 10,
noslip 10, dt 2 ms). Rig-only devices: the box fixed to the world; a "pinch" (a 0.1 kg carriage on a vertical slide
with two pads squeezing the straw's lower tube at 3 N each) pushed down by a force ramp, so the puncture force passes
from the pads through the 0.5 g straw into the foil, as it would from fingers.

### 2b. Results (2026-11-14)

| case | straw mass | first petal break | straw force on the foil at the break | after |
|---|---|---|---|---|
| puncture: axis over the centre, push ramp 0 -> 15 N | 0.5 g (sourced estimate) | at a 1.9 N push, with NO straw-foil force in the last 20 ms | 0 N (the straw had already left the line) | the straw is thrown out of the pinch; pad-straw penetration up to 2.9 mm |
| off 2 mm, tilted 15 deg | 0.5 g | none | - | thrown out of the pinch |
| pinched by the thin upper tube | 0.5 g | none | - | the friction fit slides shut first (ext 45 -> 0 mm), then thrown out |
| no push (pinch only, 3 N per pad) | 0.5 g | none | - | held; slips 4.4 mm down onto the foil; pad penetration 2.4 mm |
| **DIAGNOSTIC** puncture, 10x mass | 5 g (NOT allowed: the mass is sourced) | at a 4.5 N push | **8.74 N** (design 8.83 N, -1 %) | held (slip 1.8 mm); the push eased to 3 N after the break, the point stops 1 mm in (the 3 other petals hold at 3 N) |
| DIAGNOSTIC off 2 mm / 15 deg, 10x mass | 5 g | none | - | the tilted point lands on the hole's edge; slips 23 mm in the pinch |
| slide (outer tube fixed, ramped pull then push on the inner) | 0.5 g | - | - | full extension at a 0.39 N pull; slides shut at 0.34 N (friction fit 0.3 N) |

**Reading.**
- The foil law is right: with a straw that the contact can load (5 g), the first petal gives at 8.74 N against the
  sourced 8.83 N, with the per-petal peak torque TAU_PEAK_CAL = 0.0117 N m as built.
- **At the sourced 0.5 g the straw cannot carry the push.** A 0.5 g body squeezed between two 3 N pads already sinks
  2.4 mm into them (soft contacts are mass-normalised: the penetration scales with F / m), and any push along the straw
  turns it in the pinch and throws it out before ~2 N reach the foil. The light-part estimate (0.28 mm at the foil,
  section 3) was for one contact in steady state; in the pinch the straw is the light middle of a stack of soft
  contacts. This is the light-part case (2026-11-14): no timestep change, no mass raise, so
  the task is **pending_physics**. A deformables rig (internal notes) lists the routes: a 0.5 ms scene step
  with solref 0.001 / solimp 0.999-0.9999, or the unvalidated discrete mode with refsafe off; neither is adopted here.
- The telescoping slide works as a friction fit: no click. A click spring (DetentHook) on the 0.25 g slide blew the
  straw out of a 3 N pinch unless the slide carried 5.6 g of armature, and frictionloss with that armature blew up
  too; 1 g of armature with the 0.3 N friction fit is stable (side checks, summarised here).
- Lesson 7 applied twice: the petals and the nested tubes carry object-internal excludes, because the parent filter
  does not act when the parent is welded in a rig.

Scene and audit (hgb taskcheck --starts --core): READY; audit
clean (11 object-internal excludes, 2 object hooks); both objects rest; 16/16 starts build, audit clean and rest;
drink_water / tv_remote XML unchanged.

## 3. Light-part check

The straw (0.5 g, catalog estimate) carries the 8.83 N puncture force through contact. Estimated steady penetration
at d 0.999: 0.28 mm at the foil, 0.10 mm under a 3 N pinch (budget 0.3 mm). The rig measures it (section 2b).

## 4. Physics notes

- **No tearing.** The foil is four petals on breakaway hinges (mechanism kind M1); they fold into the box and stay
  attached at the hole's edges.
- **No liquid.** The juice's 0.2 kg is in the box body; "no spill" = the box's tilt after the puncture (rubric X5).
- **Rigid box.** Squeezing is scored as a force (C2), not as juice squirting out.
- **The telescoping straw** is a friction fit (0.3 N, estimate: no measured data) with an end stop; no click (a click
  spring on the 0.25 g slide was unstable in the pinch rig, section 2b). Pushed by its thin upper tube it slides shut,
  so the text asks for a hold on the lower tube.
- **Thin parts are thicker than real** (the foil 1 mm instead of ~0.1 mm; the box walls 1.5 mm): contact resolution.

## 5. Items nobody has passed yet

Every item from E2 on: no policy has run this task. The hard skills:
- the pinch of a 5 mm, 0.5 g straw's top end out of a narrow sleeve (precision family; thin rods are its weakest
  class);
- the two-handed extension in mid-air and the regrasp by the lower tube;
- aiming a 5 mm point into a 7 mm hole and pushing ~9 N straight down while the other hand holds the box lightly.

## Rig with per-task numerics (2026-11-22): the light-part blocker closed

Since 2026-11-21, per-task numerics declared in the task yaml with evidence are allowed. task.yaml v2 declares
`episode.sim_dt 0.00025`, `physics.solver Newton`, and box params `petal_t 0.0005`, `tau_peak 0.0056`,
`straw_params {solref: 0.001, priority: 1}` (opt-in builder params added to a5_juice.py; defaults bit-identical;
only juice_straw uses this builder).

Rig: js_rig.py (rigkit; an authoring rig, not released): the task's own table + juice_box_foil from task.yaml, box FREE on
the table, a rig-only stand-in pinch (two vertical skin pads r 6 mm x 16 mm, body-v3 skin contact mu 1, solref 0.004,
solimp 0.95-0.99, priority 1; pads on position servos aimed past contact so pinch = 8 N and the straw is centred on the
carrier; carrier on force-capped xyz servos, push cap 15 N). No weld, no equality, no hook on the straw or box. The
straw is the sourced 0.5 g.

| case (file) | numerics | result |
|---|---|---|
| push, 6 N pinch (base_push) | v1: dt 2 ms, CG, 1 mm foil, tau 0.0117 | straw thrown out of the pinch (pad penetration 3.8 mm, tilt 167 deg, fell to the floor); as section 2b |
| push, 6 N (n25_push) | dt 0.25 ms, Newton, straw solref 1 ms + priority 1, 1 mm foil | first petal at 8.4 N (design 8.83), pad penetration 0.27 mm, but the straw tilted 24 deg and jammed 12 mm in (horizontal pads = point contacts; force-only pads leave the straw free along the squeeze axis) |
| push, 8 N, vertical pads, aimed (n25_push_aim2) | + petal_t 0.5 mm, tau 0.0117 | first petal 9.4 N, the other three at ~18 N total; through cleanly, 41.6 mm in, tilt < 1 deg, slip 0.06 mm; peak push 18.5 N |
| **push, final (n25_push_final)** | task.yaml v2 (tau 0.0056) | first petal at **5.1 N**, the other three at **9.5 N**, through (all 4 petals folded), point **40 mm** in with the pinch on (E7), tilt 0.8 deg, slip 0.06 mm before release, pad penetration 0.34 mm, straw-foil penetration 0.15 mm, box tilt 0.03 deg / moved 0 mm; after the release the straw drops to the box bottom and leans 9 deg in the hole (X6) |
| rubric re-check at the first break | final | straw-foil force in +-0.1 s 7.6 N >= 0.5 F_p = 4.4 N; pinch on; point 0.1 mm from the hole centre; no body on the foil -> E6 accepted |
| **draw (n25_draw_final)** | final | pinch on the inner tube's exposed top in the sleeve, lift 16 cm: the straw comes out whole (point 2 mm above the sleeve at 2.28 s, 72 mm above at the end), held, tilt 0.6 deg, pad penetration 0.22 mm (E3) |
| negative: pinched straw resting on the foil 6 s (n25_nopush_final) | final | 2.55 N steady on the foil, no petal breaks (max transient 4.9 N at the pinch closing) |
| negative: aimed 2.4 mm off the centre (n25_push_off_final) | final | first petal at 4.2 N near the hole's edge, then the point jams on the edge (36 N contact, slips 35 mm in the pinch), never 2 cm in; the rubric's re-check (4.2 < 4.4 N) also rejects it |

Calibration (tau_peak, CHOSEN): the strograph number (8.83 N, 4 mm straw) is a PEAK force. With the four-petal law the
peak comes after the first petal (the point then loads two petals at once): tau 0.0117 -> first 9.4 / peak 18.5 N;
0.0070 -> 6.0 / 11.9 N; 0.0056 -> 5.1 / 10.0 N. 0.0056 puts the peak 14 % over 8.83 N (this straw is 5 mm, a 25 %
larger perimeter) and keeps the rubric's first-break re-check (>= 4.4 N in +-0.1 s) at 7.6 N. Lower tau would put the
first break at the re-check's threshold.

| **extend (n25_extend_final; `js_rig.py extend`)** | final | E4 in mid-air: L pinch (6 N) on the outer tube, R pinch on the inner tube's exposed top pulls up 55 mm: 90 % of the travel at 2.02 s, full 45.5 mm, R slip 0 mm, L slip 4.8 mm, tilt 0.02 deg |

Scene: `hgb taskcheck juice_straw --write-rest --starts` READY on body v4:
audit OK (11 object-internal excludes, 2 object hooks), both objects rest, rest_log rewritten,
17/17 exploits, 16/16 starts build / audit clean / rest, reach pinch_straw_top A, extend_mid_air B, hold_lower_tube B,
straw_over_hole A, hold_box_sides B; rubric tests 21 passed.
Not rigged (not success-gating): the left hand on the box (the box stays put on its own under the push: 0.03 deg). Known limits: the foil stand-in is 0.5 mm (real ~0.1 mm); a 2.4 mm aiming error jams; ~0.2-0.4 ms per rig
step (the full scene with the body is ~8x the v1 cost per simulated second).
