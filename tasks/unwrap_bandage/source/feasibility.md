# unwrap_bandage: feasibility (2026-11-15; pending_physics)

## 1. Reach (source/reach.yaml; hgb taskcheck)

All nine contacts class A (reach.classify; re-run by taskcheck): open_flap, take_wrapper, open_wrapper_R / L,
peel_tab1, hold_strip, hold_pad, peel_tab2, lay_strip. The unwrapping is hand work in front of the chest.

## 2. Why pending_physics (the gap)

- **Adhesion on a film.** The strip's adhesive face holds the tabs and must not stick to itself; MuJoCo 4.0.1 has
  adhesion only as geom / pair actuators (the R1 spec), none on flex films (triage T5).
- **Light parts.** A release-liner tab is ~0.05 g: the light-part check FAILS a free tab pinched
  at 2 N (0.64 mm penetration vs the 0.3 mm budget at d 0.999); hinged tabs folded back (M2) would pass, but that drops
  "peel off both backing tabs" (the tabs stay on). The wrapper sheet (0.2 g) is borderline. Light
  parts stay pending_physics until a 0.5 ms step is validated.
- **The wrapper** opens by tearing or peeling a paper seal: a separation (tear) or an adhesive peel on a thin sheet.
Today: only the box (catalog bandage_box, 96 x 66 x 45 mm, 50 g) as a closed rigid body; fake `box_closed_today`
(1.5 points).

Planned physics (task.yaml pending_objects): the flap on a fold hinge (extra/box_flap_q); objects wrapper, bandage
(the pad's frame), tab_1 (covers the -x adhesive end), tab_2 (the +x end); six centre-line landmarks
extra/bandage_verts. The rubric reads only these, the box's frame and contacts, so it runs on that scene unchanged.

## 3. Light-part check

As section 2: the tabs fail at their real mass; the strip (0.4 g) and the wrapper (1.5 g estimate) need the planned
step. C3 (grip on the wrapper) uses the light-object absolute band, not grip / load.

## 4. Sources

Strip 19 x 76 mm (Band-Aid regular 3/4 x 3 in, pack label, U); box: the catalog. Masses of the wrapper, strip and tabs
are estimates (constants in fakes.py). No sourced liner peel force or grip on a wrapper was used: C1 / C3 / C5 bands
are chosen (rubric.md s.5).

## 5. Items nobody has passed yet

All (no policy, and no bandage exists on today's scene).

## Probe (2026-11-22): light parts under per-task numerics; NOT ready (no bandage physics yet)

Per-task numerics are allowed since 2026-11-21 (sim_dt down to 0.00025, Newton). juice_straw v2 now uses them
for its 0.5 g straw (tasks/juice_straw/source/feasibility.md). Probe for this task's lightest
part (tab probe): a FREE 0.05 g tab
(25 x 19 mm) lying on a rigid strip end, pinched by two body-v3 skin pads at 2 N, lifted 3 cm and swung 3 cm:

| numerics | stand-in thickness | held | pad penetration | slip in the pinch |
|---|---|---|---|---|
| v1 (dt 2 ms, CG, tab solref 4 ms) | 0.5 mm | NO (pad force collapses to 0.08 N, tab lost) | 0.30 mm | - |
| v1 | 0.3 mm | NO | 0.21 mm | - |
| dt 0.25 ms, Newton, tab solref 1 ms + priority 1 | 0.5 mm | yes (3.7 N both pads) | 0.18 mm (36 % of t) | 0.009 mm |
| same | 0.3 mm | yes | 0.16 mm (53 % of t) | 0.009 mm |

Reading: under juice_straw's numerics the light-part gap (s.2 bullet 2) closes for a pinch: a 0.05 g tab is held with
0.16-0.18 mm penetration (budget 0.3 mm); the "30 % of the thickness" budget needs a >= 0.6 mm tab stand-in.
Adhesion probe (same
numerics): the strip's adhesive face is its own body (a thin geom, margin = gap 0.5 mm) with a MuJoCo adhesion actuator
whose control is fixed at 1 (adhesion as a CONSTANT property, the allowed form; gain 0.3 N, chosen: no sourced
liner release force yet); the FREE 0.05 g tab (0.6 mm stand-in) lies on it:

| case | result |
|---|---|
| strip face vertical, no hand, 3 s | adhesion 0.3 N: the tab stays (slip 0.0 mm); no adhesion: it falls |
| 2 N skin pinch on the tab's 15 mm overhang, lifted 20 mm/s | adhesion 0.3 N: the tab peels off at 7.8 mm of lift, peak pull 0.34 N, then hangs in the pinch 48 mm up; no adhesion: off at 1.7 mm, 0.04 N |

So a free tab on constant adhesion gives "held until peeled, then really separate" without a weld or a hook; the
actuator acts on every contact of the adhesive body (fingers or the strip's own other end too), which is what X5
("not stuck to itself") needs.
Audit form (hoigenbench/skills/audit.py adhesion_verdict, R1): the builder must use the constant-bias form
`<general trntype="body" target="<patch body>" gainprm="0" biastype="affine" biasprm="s 0 0"/>` (not `<adhesion>` with a
fixed ctrl as in the probe), on a jointless patch body of the object, with the declared sourced spec
constants["objects"][obj]["adhesion"] = [{actuator, strength, margin, gap, refs, ...}] and the patch < the max cover.
What is still missing (why NOT ready): the planned objects themselves (pending_objects: the flap hinge, the wrapper, the
strip, the tabs) and the adhesion. Allowed route: adhesion as a constant, sourced material property (MuJoCo
adhesion actuators at a constant control on the tab / strip geoms, or a per-contact peel law), the strip as a chain of
rigid segments on hinges (so the adhesive face has geoms; a 2D flex film has no adhesion in MuJoCo 4.0.1), the tabs
FREE bodies held on by that adhesion (so "peeled off" is real separation), the wrapper as two sheets on a peel-seal
breakaway law on their own joints (parts stay connected). Needs a sourced liner peel force (none yet: rubric.md s.5
bands are chosen). Estimate: a builder + 3 rigs (flap, wrapper peel, tab peel / no self-stick).

## Rig (2026-11-22): bandage objects built; every success-gating interaction rigged without glue

**Objects** (task.yaml v2; builder hoigenbench/sim/objects/s8_bandage.py `s8_bandage_kit`): box 66 x 45 x 96 mm standing upright, flap on a fold hinge (dry friction 0.003 N m) with a 3 mm
lip; one wrapper (two 0.3 g sheets, 88 x 40 mm, front sheet on the bottom fold hinge, 3 mm pull edge) leaning 6 deg on
a rigid filler (the other wrappers), its top 14 mm free; strip = pad (0.15 g, 1.6 mm) + two adhesive ends (0.125 g,
on bending hinges, k 5e-5 N m / rad); tabs FREE (0.05 g, 0.6 mm stand-in, grab edge 4 mm past each strip end).
Adhesion = constant, sourced (audit R1): seal 0.73 N per side (EN 868-5 1.2 N / 15 mm), liner 0.42 N per end
(P = 10 N/m inside the FINAT FTM 10 range for silicone liners; the bandage liner's own value NOT found: weakest source).
Numerics: sim_dt 0.00025 + Newton (task.yaml comment). The tabs start 20 um into the strip ends (at 0 mm the first
step shot them through the ends and kicked the wrapper over: settle.py).

**Rigs**: ub_rig.py MODE (rigkit.build_parts of the task's own objects + the shared Rig3 box pads,
skin priority 1, radian compiler; stand-in pinches / palms on force-capped servos; no weld, no equality, no hook on
any object). Runs: one per mode and tag. Rig-only set-ups (before t = 0): the flap pre-opened
for `lift`; the wrapper / strip carried rigidly to a mid-air pose for `wrap` / `tab` (they start where the previous
step leaves them in a real episode).

| item (rubric) | run | result |
|---|---|---|
| rest (taskcheck objects / starts) | `rest T=3 tag=r3` | all 5 objects <= 0.11 mm over 3 s (the 0.1 mm drop), seal 20/20 and tab 8+8 adhesive contacts kept; `hgb taskcheck --write-rest --starts` READY: audit OK (adhesion:allowed 4, contact_pair:allowed 20, hidden_collider:allowed 36), 16/16 starts rest, 14/14 exploits, success 100, reach all A (open_flap / take_wrapper re-declared for the upright box) |
| E2 flap open (X1) | `flap tag=f1` | skin palm 12 x 2.4 x 6 mm under the lip, 4 N caps, follows the flap's arc: push 0.07-0.09 N; flap 0 -> 100.6 deg in 3.3 s, stays 100.63 deg for 2.7 s after the hand left (dry friction); 1.5 s with the hand on the box and >= 60 deg; box moved 0.003 mm, wrapper 0.1 mm |
| E3 wrapper out (X2, C3) | `lift lift=0.10 tag=l2` | pinch 2 x 1.5 N on the wrapper's free top: lifted 99.9 mm and carried 6 cm toward the body; grip 3.0 N (C3 full band 1-5 N); slip 0.02 mm; seal 20/20 and tabs 16/16 kept; box moved 0.002 mm (at lift 45 mm, l1, the box was dragged 14 mm when the carry started inside it: lift clear first) |
| E4 wrapper opened, bandage out (X3) | `wrap tag=w5` (w6 adds servo forces) | back sheet held by a side pinch on its two edges (2 x 3 N); pinch B (2 x 1 N) on the 3 mm pull edge peels along the fold's arc: seal contacts 20 -> 0 by 1.3 s (fold ~6 deg), B's lift servo peak 0.86 N (0.10 N at rest) vs the derived 0.64 N; front held at 44 deg (B normal <= 5 N; past ~50 deg the non-rotating rig pads jam, w3); a side pinch on the pad (2 x 1.5 N) draws the strip out: pad 96 mm from the wrapper with the pinch on it at 8.0 s (E4 needs 86), held at 110 mm; wrapper moved <= 0.15 mm; tabs stay on (16/16) |
| E5 / E6 tabs off (X4) | `tab tag=t3` (t4 adds servo forces) | strip held by a side pinch on the pad (2 x 2 N, it stays within 0.1 mm); pinch B (2 x 1 N) on tab_1's grab edge pulls it outward along the strip, 10 deg down, 25 mm/s: adhesive contacts gone 1.55 s, tab >= 30 mm from the pad and off the strip at 1.6 s (B's pull servo peak 0.34 N; derived 90 deg peel 0.19 N, slide-off adhesion x friction 0.21 N); tab_2 by pinch C the same at 5.0 / 5.05 s (0.29 N) |
| X5 not stuck, X6 end state | `tab tag=t3` | strip laid on the table and released: at rest (v 0, pad 0.8 mm up), span 75.99 mm (>= 64.6), no landmark pair within 3 mm after E6, ends bent <= 0.024 rad; tabs 146 mm away. Max end droop while held 0.36 rad |

**Caveats**: (1) the tab comes off by sliding outward along the strip against adhesion x friction (a rigid
stand-in of a 180 deg liner peel; the grab edge is at the strip's outer end, not over the pad); a perpendicular pull
was not tried (with floppy end hinges it would likely bend the end with the tab). (2) The liner release force is an
order-of-magnitude choice, not a measured bandage value; the seal uses EN 868-5's MINIMUM. (3) Rig pads have no roll:
the wrapper rig holds the front at 44 deg (enough to draw the strip out); a hand would turn with the sheet. (4) Not
rigged: a positive self-stick control (the strip's adhesive meets its own parts by bit 4096, so a fold would stick;
not demonstrated), C1 fingertip share (not success-gating). (5) L3 notes: the wrapper's free top is only ~14 mm above
the filler; the body must pinch it front/back inside the box (front space 19 mm); the strip needs a pinch on its pad
from the sides or top/bottom (top/bottom: the lower finger ends up under the strip at the lay-down, t1/t2: slide it
out or release from a side pinch).

## Two-hand E4 rig (2026-11-22): E4 with TWO hands (L1 verification route a); everything else as verified

The L1 verification accepted every rig except E4, which the rig above closed with three effectors
at once. New rig: ub_e4.py (imports the ub_rig.py helpers unchanged: the task's own
objects via rigkit.build_parts, sim_dt 0.00025 + Newton, skin box pads on force-capped servos, radian compiler; no weld,
equality or hook on any object; same stage set-up as w6: wrapper carried rigidly mid-air, front sheet up, before t = 0).
- hand 1 = pinch A (2 x 3 N) on the BACK sheet's two side edges, the whole run (as w6).
- hand 2 = pinch B (2 x 1 N) on the front sheet's 3 mm pull edge with a WRIST ROLL hinge (rigkit `roll` option, axis =
  the fold axis, servo cap 0.5 N m): it peels along the fold's arc and turns with the sheet PAST VERTICAL, opens, slides
  off the edge and leaves; the sheet falls open onto its own fold range (3.0 rad) by gravity, no hand on it. Then the SAME
  hand re-grips as pinch D (side pinch 2 x 2 N on the pad's edges, opening 30 mm, aimed at the pad's LIVE pose) and draws
  the strip out along +x. B and D are never in contact at the same time.
- probe `n_hands` (every 0.05 s) = how many of A / B / D touch any wrapper / bandage / tab geom.

| run | peel | result |
|---|---|---|
| `ub_e4.py tag=a5 fr=0.5 gD=0.030 pD=2.0 th=120 wdeg=45` (main) | to 120 deg at 45 deg/s | seal 20 -> 0 at 1.0 s; B on the sheet 1.9-3.3 N (peak 3.3; w6 at 44 deg: 4.95), roll tracks the fold within 0.5 deg; B opens 3.7 s, off the sheet 4.1 s; the sheet falls to 172 deg (its 3.0 rad fold range) at 4.5 s and stays (min 172.2 deg, seal 0 to the end: no fall-back, no re-bond); D first touches the strip 7.4 s; **E4 (rubric rule: pad >= 86 mm from the wrapper frame + a hand on it) at 9.1 s**, held 110 mm out at 4.0 N to 11.5 s; **max hands in contact 2** (0 frames with 3); wrapper moved <= 0.27 mm; tabs stay on (16/16) |
| `... tag=a4 th=160 wdeg=30` (variant) | to 160 deg at 30 deg/s | seal 0 at 1.05 s; B peak 4.0 N; sheet rests at 172 deg after B leaves (6.5 s); D 10.0 s; **E4 at 11.7 s**, 110 mm at 4.0 N; max hands 2; after the release the wrapper sat 0.37 deg tilted in A's pinch and the strip crept 1.3 mm/s sideways on the back sheet (soft-contact creep; D aimed at the live pose absorbs it) |
| `... tag=c2 th=120 wdeg=45 chain=2` (E4 -> E5 -> E6 -> lay-down in ONE run) | as a5 | as a5 up to E4 (E4 9.106 s in both; B peak 3.41 vs 3.32 N, the two parked tab pinches change the model slightly; a5 re-run with the final script = a5r, identical); then hand 1 opens A and drops the wrapper on the table (11.7 s), re-grips as pinch P (2 x 1 N, top/bottom on tab_1's 4 mm grab edge, aimed at the tab's live pose) at 15.9 s and pulls it outward 10 deg down at 25 mm/s: **tab_1 off by the rubric rule (>= 30 mm from the pad, no strip contact, 0.2 s, hand on it) at 17.26 s**; P drops it 12 cm aside, leaves (18.9 s); the same hand as pinch Q on tab_2 at 22.9 s: **tab_2 off at 24.26 s**; Q leaves 25.9 s; hand 2 (D, 2 x 2 N on the pad the whole time, 4.0 N) lays the strip on the table and opens at 29.3 s: at rest (v 0, pad 0.8 mm up), **span 75.99 mm, not stuck** (no landmark pair < 3 mm after E6), ends bent 0.024 rad (max droop held 0.36 rad). Hands in contact over the run: {}, A, AB, AD, D, DP, DQ: **never 3** |
| a1 (roll cap 0.05 N m), a2 / a3 (D aimed at the t=0 pose, 23 mm opening, 2 x 1.5 N) | 160 deg | a1: roll lagged, B 16.8 N wedge, E4 11.7 s; a2/a3: sheet open OK, but D closed on the crept strip with one pad and lost it at 30 mm (no E4): fixed by live aim + 30 mm opening |

Reading: E4 is shown with two hands, route (a) of the L1 verdict: the front sheet peeled past vertical stays open by
gravity on its own fold range, so the hand that peeled it is free to take the strip; the seal never re-bonds (it does only
when the sheet falls back flat onto the back sheet; a sheet resting at its 172 deg range cannot). Wrist roll 120 deg is within
forearm pronation + supination. Rest of the chain unchanged (re-runs of flap f1, lift l2, tab t4 identical; tab rig =
A on the pad + one pinch at a time). E4's end state (strip held by a side pinch on its pad, along x) is the tab rig's
start state, and c2 chains E4 -> E5 -> E6 -> lay-down with two hands in one run. Caveats: stage set-up as w6 (the lift grip -> A's side-edge grip re-grip is not rigged); B's pads have the
rig's roll joint (a hand turns the wrist and the fingers); constant adhesion would still re-bond a seal that is let fall
back (no plan step lets it), a peel law on the fold is an L3 option, not needed here.
