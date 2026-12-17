# Feasibility: wash_mug (ADL-012), pending_physics

2026-11-14. MuJoCo 3.14, body v3, seated at the kit's roll-under sink (the seated relocation).

## 1. What is built on 3.14 and what is planned

| part | 3.14 | builder / numbers |
|---|---|---|
| roll-under sink (counter 0.74 m, basin 0.12 m deep) | built | taskkit_furniture sink_counter |
| single-lever faucet (0-25 deg, 0.30 N m friction) | built | fixtures.py lever, variant faucet (Sedal EN-35 / Genebre D35, V) |
| spout with an outlet region | built | a4_static (dimensions estimate) |
| mug (11 oz ceramic, 0.33 kg) | built | grasp_object, catalog mug_ceramic_11oz |
| sponge (soft solid) | built | a4_sponge (3D trilinear flex; dry 6.2 g) |
| soap bottle with flip cap | built | a4_hinged free base (0.44 kg, estimate; cap hinge 0-160 deg, friction 0.004 N m, estimate) |
| dish rack | built | a4_static raised tray (estimate) |
| **running water** | **planned** | a faucet particle emitter: particles at the outlet at a flow set by the lever (~0.12 L/s fully open, the seated-variant estimate), from a parked pool; a plant mechanism, not built yet |
| **dish soap** | **planned** | a squeeze emitter: a ~2 mL dose (estimate) from the nozzle when the cap is open and the body is squeezed past a threshold |
| wet / clean / rinsed | not physical | no absorption, no dirt: geometry and coverage proxies (rubric CHOICE 1-4) |

taskcheck builds the 3.14 part, audits it after reset and checks that it rests; the audit currently flags the sponge
(an interpolated flex) until an audit patch for interpolated flexes is applied (wring_sponge's feasibility.md, section 3).

## 2. Reach (source/reach.yaml)

Contacts: the lever (R pinch at 0.95 m), the sponge on the counter (R pinch from above), the sponge under the outlet
(R power), the soap bottle (R power), the mug's rim on the basin floor (L pinch from above: a wrap round the
mug's body down in a basin is out of reach, ADL-012 seated variant), the mug held over the basin (L
power), scrubbing inside (R), the lever pushed down (R), the mug into the rack upside down (L power). Classes: the
taskcheck report. The seated-variant note: the lever at the back of the basin
costs a ~12 deg lean (class B).

## 3. Physics notes and cost

- The planned emitter is plant physics (it never pushes the body or a held object); it needs a plant-mechanism
  review. Particle count: a 2-3 s rinse at 0.12 L/s is 240-360 mL, ~900-1300 water particles at drink_water's ~3.6
  particles / mL (estimate) recycled through a parked pool: affordable next to one flex.
- The sponge does not hold water; "wetting" it changes nothing physically (its mass stays 6.2 g).
- The sponge cannot fold into the mug: its trilinear field compresses as a whole (a4_sponge docstring). Scrubbing the
  inner wall needs the sponge (72 mm wide) squeezed into a 70 mm opening; coverage inside may be hard for any policy.

## 4. Items no body can pass yet

All of them (pending_physics); E3, E4, E6 also need the emitters to mean what they say.

## Rig: water (2026-11-21) - NOT ready for L1 (E5 scrub and E7 not shown yet)

Scene (task.yaml): (1) running water BUILT: `faucet` = `e6_faucet_drain` (the
faucet_emitter, kitchen 114 mL/s full lift, + a basin drain: a particle touching `table_basin_bottom` 0.25 s returns to
its reservoir cell, so N = 300 bounds the water in the scene, not the water a long rinse uses; no water piles up, the
reservoir never runs dry: 7116 released / 7071 drained in a 113 s rig, <= 45 in the scene). Static spout removed.
(2) `water_contact: true` on the mug and the sponge (new opt-in param of grasp_object / a4_sponge, conaffinity 17 -> 19):
before, particle water (contype 2) passed THROUGH both. (3) soap bottle: hinge axis -x (with +x the cap opened DOWN
through the bottle: q 1 rad moved the cap 13 mm down; parent/child never collide), neck 26 mm, 8 mm thumb tab: a
fingertip fits under the tab. Constants nozzle 0.202, height 0.208.
taskcheck (sim part): builds, audit OK (4 hooks allowed incl. the
drain), 4 objects rest (0 mm), null run 0, rest_log rewritten, reach all A/B (lever_lift B, cap_tab_lift A,
sponge_under_stream B, lever_down B, mug_into_rack A). Full taskcheck needs the v2 rubric change (rubric/fakes read the
removed `spout` region: KeyError in the fakes step).

Rig (task Env + rig carriers; servos only on the carriers' own joints; no
qfrc / xfrc on the lever, cap, sponge or particles; mug and bottle carried by capped PD wrenches <= 30 N / 1.5 N m).
Full run (2.0 ms/step):
| item | shown | numbers |
|---|---|---|
| E2 faucet on | yes, pad lifts the grip | 20.2 deg at t 3.4 s; flow 90 mL/s |
| E3 sponge wetted | yes | sponge centre <= 2 cm from the outlet axis, 2.9 s under the running stream; water-sponge contacts in 201 contact-frames |
| C6 / X6 flip cap | yes, pad under the thumb tab / on the cap | opened 106 deg, closed 2.5 deg (X6 <= 5) |
| E4 soap proxy | yes | cap 107 deg, bottle 150 deg, nozzle 5 mm (xy) / 30 mm above the sponge top; two pads squeeze the held bottle: contact 4.0 -> 24.0 N (+20 N >= 8) |
| E6 rinse + tip | yes (physically) | 231 particles (~323 mL) in the mug after 3 s under the stream; 0 after a 135 deg tip over the basin (E6 not logged only because E5 failed) |
| E8 / X5 rack | yes | mug released upside down on the tray: tilt 180 deg, rack contact 3.2 N, still |
| E7 / X4 faucet off | NOT yet | the pad's approach clipped the nozzle (212 N) and the lever went back to 23.6 deg; route fixed (over x = 0 first), untested |
| E5 scrub in / out | NOT shown | inside 0 %, outside 6 % (need 60 / 60) |
Why E5 fails: the rig grip pinches the sponge's END across its 72 mm width (the only pinch from above on a flat sponge);
the trilinear flex has no local stiffness there, so 6 N per pad collapses the pinched end until the pads touch
(pads 12 mm apart after the roll, sponge 89 x 116 x 156 mm bbox); the sponge swivels in the pinch, never enters the
mug (sat on the rim) and dropped into the basin at t 61 s. Next: grip across the 14 mm thickness (stiff direction):
either a sponge holder standing the sponge on edge (a common counter caddy; then a thumb-finger pinch from above on
its faces) or a drag-to-the-counter-edge pick; then insertion edgewise (72 vs 70 mm opening: still untested).

## Rig: sponge caddy (2026-11-21) - every success-gating interaction shown by contact (supersedes the water rig's gaps above)

Scene change (task v3): the sponge **stands on its long edge in a counter sponge caddy**
(`caddy`, a4_static: slot 20 x 148 mm, walls 22 mm above a 4 mm base; estimate from common sink sponge holders),
centre (0.36, 0.16, 0.781), length along y, thickness along x (text.md adaptation 6). Why: the trilinear flex cannot
dent, so a flat sponge gives no pinch across its 14 mm thickness, and a pinch across its 72 mm width collapses the
pinched end (water rig). In the caddy the faces are pinched from above (reach sponge_pick A). fakes.py: the soap nozzle
height now uses the sponge's top from the rest log (was +7 mm for a flat sponge). taskcheck --write-rest READY:
audit OK (caddy furniture, 4 hooks), rests, null 0, rest_log
rewritten, success 100, exploits 19/19, reach all A/B, 23 tests.

The same rig (same carriers and grasp stand-ins as the water rig; servos only on the carriers'
own joints, no forces on lever, cap, sponge or particles). Full run (151 s sim, 1.9 ms/step), all
events by the rig's mirror of the rubric (v2 reading): E2 3.4 s, E3 11.9 s (water-sponge 446 contact-frames),
E4 34.8 s, **E5 105.7 s**, E6 136.2 s, **E7 141.7 s**, E8 151.2 s; X4 lever -0.04 deg, X5 mug 180 deg on the
rack released (5.6 N), X6 cap 2.5 deg.
| item | how | numbers |
|---|---|---|
| sponge grip | two pads close on the faces (across the thickness) at the sponge's middle, 10 N per pad | carries, wets, re-stands in the slot (grip eased to 3 N first), re-picks |
| E5 inside | rolled so the length hangs down (pads 34 x 40 mm fit the 70 mm opening); lowered tilted 30 deg, righted while pushed down (the rim squeezes the width to 68 mm); yaw +-95 deg with 12 mm up-down strokes, 9 s | bottom 9 mm above the mug base (floor 8 mm); inside **97 %** (35/36) |
| E5 outside | upright, long side edge pressed 4 mm on the outer wall, orbit az -30 -> -330 -> -30 deg (handle at 0 skipped) with strokes; then the top end pressed 3 mm on the base, turned 180 deg | outside **75 %** (27/36: az 0 and 45 missed, base ring 3/4); press median 1.7 N |
| E7 faucet off | pad H over the lever's plane (x 0) first, then presses the grip down along its arc | <= 3 deg from 141.7 s, held 9.5 s to the end; pad on the lever at the change |
| E8 rack | mug moved left and forward before rising (straight up, its handle hit the spout's outlet: 20 N in f3) | 180 deg, released, still |
Caveats (honest): (1) rig pads are 40 x 24 mm (a thumb pad opposite two finger pads) at 10 N: with the water rig's 24 x 11 mm
pads at 6 N the sponge pivoted freely about the pinch axis (it would not roll or tilt with the pads); (2) the squeezed
trilinear sponge spreads (width 72 -> ~87 mm at 10 N), a strain-equality artefact; (3) splash water collects in the
mug while it stands in the basin (17 particles) and stalled the insertion 2.4-3 cm up (f1, f2): the rig pours it out
first (a person would too); (4) the carrier yaws ~300 deg for the outside orbit (not a wrist motion: a body reference
should turn the mug with the left hand, as the text says); (5) robustness: scrub-only variants (insertion offset 0 /
+-3 mm) reached the base every time, inside 94-100 %, outside 64-75 %; (6) the sponge ends tilted 12 deg against
the caddy's end wall (not scored).

## v5 caddy (2026-11-26)
Slot 34 mm, walls 32 mm. Release rig (no body): 9 of 9 over y 0 .. -22 mm, tilt +-20 deg end in the slot, lean <= 24 deg, top z >= 0.813. Stand-back and re-pick by the body: not measured.


## v7 rig (2026-11-26: sponge dish wand)

Pad rig (two-jaw pad grip on the handle at 40 / 20 N, mug on a capped PD wrench): wand turns <= 0.08 deg and slips <= 1.3 mm in the grip over 34 s; one inside orbit 36 / 36 patches at 1.7-1.8 N median (max 5.0 N); one 270 deg outside orbit 28 / 36 at 2.3 N median (max 5.8 N); E4's nozzle window over the head (z 0.814-0.874) reachable by a contact-free turned-over bottle pose. Earlier sections describe the v3-v6 sponge block. Not shown: the body's grip on the upright handle, the set-down into the cup, a body-driven pass.
