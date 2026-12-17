# take_out_sweater: feasibility (2026-11-14)

Status **pending_physics**: the folded sweater is MuJoCo 4.0.1 flex cloth (initial
"folded", ~6-8 layers, self-collision on). The drawer unit is the rigid `drawer` fixture (fixtures.py; 6 N to start
opening from Jain et al. 2010, 0.30 m travel) and builds on 3.14; it is enlarged here only in its default dimensions'
range (0.42 x 0.40 x 0.16 m, the defaults).

## 1. Reach (source/reach.yaml, 2026-11-14)

| contact | side | point (m) | class |
|---|---|---|---|
| bar handle, closed (hook / power grip) | R | (0.12, 0.167, 0.82) | A / A |
| bar handle, opened 0.28 m (hook) | R | (0.12, -0.113, 0.82) | A |
| folded sweater's sides in the open drawer | R / L | (0.27, 0.07, 0.80) / (-0.03, 0.07, 0.80) | A / A |
| laying it on top (palms down) | R / L | (0.22, 0.30, 0.93) / (0.02, 0.30, 0.93) | B / B |

History: a first run with the unit 0.10 m in from the edge and no `touch` on the unit gave the closed handle class D
and the top C; the D came from the keep-out box blocking the fingers behind the bar (seated_reach keeps only the arm
out of a box the hand touches when `touch` names it). The unit now stands at the handle bench's spot (0.12, 0.20) and the
contacts declare `touch: [drawer_unit]`. No required contact is class C / D.

## 2. Mechanism rig
The drawer-handle rig applies (bar wrap 20/20 fresh held-out on the drawer).
Needed after the MuJoCo 4 switch: the folded sweater rides in the drawer box when it is pulled open at <= 0.3 m/s without
sliding off its shape (RMS change < 1 cm), and a two-handed lift by the sides keeps it folded (the edge-equality cloth
has no bending stiffness, so the stack holds only by friction: the key risk).

## 3. Physics notes
- Knit sweater areal density and bending are unsourced; mass 350 g is an estimate
  (408 g snippet, U).
- No bending stiffness: a real folded sweater is a stiff-ish packet; the simulated one may sag at the unsupported
  middle when lifted by its sides. The 2.5 cm "still folded" tolerance is chosen; calibrate on the first unassisted
  scripted lift (rig above) and change it only through the change rule.

## 4. Items no body has passed yet
All. The handle pull and the drawer close are inside the validated drawer skill; the cloth lift is the unknown.


## Cloth screen (2026-11-15, MuJoCo 4.0.1, standard solver, no body, no glue)

Findings F1-F3 in short:
- F1: a flex meets capsules and boxes only at its vertices, so a thin capsule bar or rung drops the cloth; use cylinders.
- F2: an edge-only cloth has no internal damping; gamma = 1/s vertex damping settles it.
- F3: contype 16 with conaffinity 1 means cloth never collides with cloth, so selfcollide does nothing.

Screen: no rig was run.
- The corner pinch-lift of a cloth works (earlier rigs).
- A folded sweater is cloth lying on cloth (F3), and there is no closed-garment (sweater) builder.
- **Result: FAIL (blocked), stays pending_physics.**


## Rig, task v2 (2026-11-22, body v4, MuJoCo 4.0.1, task physics + iterations 300 + standard air)

**Scene v2 (task.yaml version 2, text.md adaptations 2-3).**
- Sweater BUILT: `ts1_folded_cloth` (new builder hoigenbench/sim/objects/ts1_sweater.py = a32_cloth on a4_cloth +
  grid topology / faces in the constants). One 0.833 x 0.32 m sheet letter-folded in thirds (8 + 9 + 8 cells of
  1/30 m x 4 cm, 26 x 9 = 234 vertices): a 0.30 x 0.32 m stack, 3 layers 6.5 mm apart, both long sides are folds,
  cloth-cloth contact on, flex radius 3 mm (6 mm bulky-knit layer, estimate), 0.35 kg, friction 0.3, gamma 1/s.
  Why not the planned 4-layer double fold: a4_flex.fold() keeps every crease row in place, so a second crease through
  a 2-layer stack makes the outer layer's crease strip pass through the inner one; with cloth contact on it blows up
  in 0.1 s (run a1: vertices 6 cm below the drawer floor). A letter fold whose flaps each end one cell short of the
  far crease has no crossing (rests: 2.6-3.4 mm RMS settle; ~45 ms/step rig-only).
- Drawer unit 0.56 m wide (was the fixture's 0.42 default; depth / height / travel / 6 N unchanged): with 0.42 the 0.30 m
  stack left 2 cm per side, no room for fingers beside and under it; now ~9 cm per side.
- Physics block: iterations 300 (the cloth tasks' rule), standard air. Shared-lib edit (opt-in):
  hoigenbench/sim/scene.py sizes the MuJoCo arena from an object's constants `arena_mb` (ts1_folded_cloth: 512 MB);
  the default 37 MB arena overflowed with cloth contact next to the body (first taskcheck).

**Reach, body v4** (source/reach.yaml
rewritten with the open drawer's panels as keep-outs):

| contact | side | class |
|---|---|---|
| bar handle, closed (hook / power) | R | A / A |
| bar handle, opened 0.29 m (hook) | R | A |
| stack's right side in the open drawer (palm in, fingers forward) | R | A |
| stack's left side: palm in / palm turned down over the side (fingers curl under) / nearer (y 0.03) | L | C / **A** / B |
| holding it lifted over the drawer (z 0.99) | R / L | A / A |
| laying it on top (z 0.915, y 0.39) | R / L | B / B |
| palm on the drawer front, open / pushed closed | R | A / A (closed-drawer run; C only with the open drawer's panels in the box list) |

**Rig (ts_rig), run f1: the whole chain in ONE episode, NO glue.**
Rig-only hands: force-capped position-servo carriers (x / y / z slides, gravcomp, caps 40 N), skin contact
(friction 1.0, condim 4). Hook (R): a 7 x 1.2 x 1.8 cm finger box behind the bar. Clamp hands (L, R): a thin bottom
plate (5 x 16 cm, 0.6 mm thick, tilted 10 deg tip-down: the fingers slid under the side, a fingernail-thin tip) and a
top pad (4 x 14 cm, the thumb) on its own x slide (servo) and z slide driven by a capped force motor (pre-press 3 N,
clamp 8 N). Sequence and numbers (f1):
1. Pull: hook behind the bar, min-jerk 0.29 m, peak 0.2 m/s: q 0.289; the sweater rides along (RMS change 0.3 mm).
   Let go (down and away).
2. Fingers down into the side gaps (plate tip on the drawer floor, 2 mm from each crease), thumbs pre-press the
   stack's edge strips with 3 N and stay put in x while the plates slide 5 cm in under both sides at once: 8 (L) /
   12 (R) vertices on the plates, stack RMS change 6.9 mm. Thumbs move over the plates and clamp 8 N.
3. Lift 3 cm, draw 6 cm toward the person (the back leaves the carcass top; the drooping front end pushes the drawer
   to its 0.30 m stop), lift to plate height 0.985 m: 100 % of the vertices above the carcass top + 1 cm, held, RMS
   change 1.7 cm in the air.
4. Carry 0.35 m over the top, lower onto it, thumbs open, plates withdraw 7 cm outward, hands leave: all vertices over
   the top, lowest 0.903 m (top 0.900 + radius), released.
5. Palm on the drawer front pushes it closed: q 0.000, peak drawer speed 0.28 m/s (rubric full credit <= 0.5).
6. Final (settled): RMS change of shape 0.74 cm (rubric <= 2.5 cm), footprint 0.996 x its start (<= 25 %), on top
   (frac over the top 1.0). Max contact forces: plates 16 / 26 N, thumbs 8.6 / 34 N (R thumb transient during the
   draw while the stack's front end met the drawer front panel).

**What made the slide-under work (rule for any "fingers under a cloth stack" rig).** A finger tip meets the bottom
crease vertex (a sphere of the flex radius) on its top edge; the tip slides under only when that contact normal is
steeper than the skin friction cone (atan 1.0 = 45 deg). With the default 1.5 mm radius the 0.6 mm tip meets it at
~39 deg: the vertex sticks to the tip, the stack is pushed or its crease buckles up 4-9 cm (runs a2, i2, a3, s1, s2,
t1, t2, u1, u2: one side at best). With 3 mm (55 deg) and the thumbs anchoring the edge strips both sides slide on
(u3: 16 / 16 vertices; f1: 8 / 12). One side at a time without the thumbs pushes the stack across the drawer.

**Honest gaps for L3.**
- The bottom plate is a 0.6 mm "fingernail" stand-in; body v4's fingertip capsules are ~8 mm thick, so the real hand
  needs the same steep-contact condition (the thumb anchoring + a fingertip pressed onto the floor at the crease, or
  a hand tilted palm-down as in the L reach contact). Not shown with the body's hand.
- Plates 16 cm along y (one hand's palm + fingers length, ~18-19 cm), so the stack's ends overhang ~8 cm and droop in
  the air (no bending stiffness); it still lays down within 0.74 cm because the hands keep it in tension and lower it
  flat. A narrower (finger-row) support is not tested.
- The 32 cm stack does not fit the 29 cm between the open drawer's front panel and the carcass front: the draw pushes
  the drawer to its stop through the drooping front end before the lift clears the panel (physical, but a contact
  the rubric's C3 does not police: object-object).
- One chain on the official start (f1) + a perturbed start (r_s6: see the status line). No rubric change proposed: every
  success item's measure was met by the rig (E2 0.289 m, E4 100 % above, E5 on top released, X4 0.74 cm / 0.996,
  E6 q 0, C4 0.28 m/s).


## Rig 2 (2026-11-23, body v4, same scene v2 / physics as the section above; NOT ready for L1)

**Carried over, verified.** The chain f1 finished and matches
the numbers in the section above; the taskcheck (`--write-rest --starts`) was READY on 11-22
and no task file or the builder changed after it (not re-run here). The
scene.py `arena_mb` opt-in's reference check = baseline (gfci 98.30, old 98.23, pic 98.40, tv 49.249, dw 90.974).

**Why f1 is not claimed.** (1) Its under-stack "fingers" are 0.6 mm plates (a nail stand-in); the verification standard is the
body's ~10 mm fingertip and no nail (as for load_plate_dishwasher and chip_bag_clip).
(2) Both perturbed-start chains failed (r_s6: L side lost in the lift; r_s6c: stack never left the drawer,
footprint 0.68). The geometry rule of the section above says why a body finger cannot repeat f1: a tip slides under the crease vertex
(a 3 mm sphere lying on the floor) only when the contact normal is steeper than the skin friction cone (45 deg); a
10 mm round finger resting on the floor meets it at ~-14 deg (below horizontal): it wedges the vertex and pushes it.

**Rig 2 (ts_rig + body-faithful grips), runs g, h, k, m.** Each
hand = a finger cylinder F (radius 5 mm = a 10 mm fingertip row, 9 cm long, on the floor beside the crease) + a thumb /
thenar cylinder T (radius 10 mm, 9 cm) on top (x servo capped 8 N, z force motor 1.5-3 N pin / 8 N clamp), skin
friction 1.0, no glue. Idea: "grip the two sides" (text.md allows slide under OR grip): T pins the edge strip, F
pushes the crease in 3 cm (the strip gathers), T closes over F and pinches the gathered side roll. All runs start
with the drawer open (pull=0) and stop at the first lift; 10 runs, ~4 min each.

| run | variant | R side (crease joins bottom + TOP layer) | L side (crease joins bottom + MIDDLE layer, top flap's free end over it) |
|---|---|---|---|
| g1, g2 | T presses 3 N and drags out to F | caught (g2: 12 vertices, 7 N, held through the 3 cm lift) | lost: R's drag pulled the stack 2.4 cm to the right, away from L's finger |
| h1, h2 | T lifts off, sweeps the ridge at 2.5 cm height, then clamps | nothing over F | nothing over F |
| k1 | F rises 2 cm, T (3 N) closes at the same height | nothing between F and T | nothing |
| k2 | F rises 1.2 cm, T presses 1.5 N and drags out | **caught: 12 vertices, clamp 7.9 / 7.9 N, holds the lift alone** (34 % of the sweater above the top with R only) | nothing |
| m1, m2 | k2 + L thumb starts 3.3 / 4 cm from the crease | caught (9 vertices, 8.3-8.9 N) | nothing: the crease vertex slides out under the raised finger |
| m3, m4 | k2 + L thumb stays up during the push | caught (9, 8.3-8.8 N) | nothing |

**Findings.**
- A 10 mm finger + thumb DOES grip the side whose crease joins the bottom layer to the top layer (R: 5 of 5 with the
  k2 recipe: fup=0.012 pre=1.5 swup=0 ins=0.03 thoff=0.065 thend=-0.060): the push tents the top layer next to the
  finger, the thumb's light drag lays that tent over the finger, the 8 N clamp holds it, and the bottom layer hangs
  from the crease row. No nail, nothing below the floor.
- The same recipe never catches the L side. With both hands pushing at once the whole stack moves ~1.6 cm toward R
  and all 6 cm of gather goes into R's tent (the top layer is free to rise; on L the middle layer's strip stays flat:
  vertices (8,3) -> (40,14) mm, no tent), so L's thumb has nothing to lay over the finger.
- Not reached: the two-sided lift, the draw, carry, lay-down, release, the chain with the drawer pull / push, a
  perturbed start. Expected next risk: a 9 cm grip line leaves 11.5 cm of the 32 cm stack free at each end (the first rig's
  plates: 8 cm, drooped 5 cm, laid down within 0.74 cm).

**Next steps.** (1) Sequential grip: R catches and clamps first (it then anchors the stack), L pushes its
crease in afterwards so the gather must form on the L side, then L's thumb drags it over (params exist: thoffL,
thendL, preL; the phases need a per-side order, cf. ts_rig's `seq`). (2) If L still fails: lay C's free end flush
with the left crease in the builder, or catch L's side by the top flap + middle strip together (thumb on the flap's
end). (3) Then lift with a little sag (params sag / spr), raise zc for the droop, release = thumb up, finger
withdraws outward; full chain pull=1 close=1; one perturbed start (dx / dy / yaw). No rubric change is proposed.


## Rig 3 (2026-11-23, body v4, same scene v2 / physics; NOT ready for L1)

**Rig: rig 2 + per-side order and an adaptive re-grip, 10 mm finger + 20 mm
thumb cylinders, no glue; runs a, b, c.** New params: `order=RL` (strictly sequential grips), `Lre=1` (both push, only R lays its tent
over and clamps, then L backs out, comes down beside the crease where it now is, pins, pushes `insL`, drags over and
clamps), `Lre=2` (adaptive: both grip as in k2; a side whose finger AND thumb feel < 2 N re-grips against the other
side, up to 6 checks), `thoff2` / `pre2` / `back` (re-grip thumb offset, pin force, back-out).

| run | start | grip | result |
|---|---|---|---|
| a1, a2 | drawer pre-opened | `order=RL`, k2 recipe, the other finger only a stop | R NOT caught (the crease vertex slides out under the raised finger); nothing lifted. Rig 2's "R 5 of 5" needed L's simultaneous push to feed R's tent |
| b1, b2 | pre-opened | `Lre=1` (insL 0.03 / thoff2 0.065; insL 0.015 / thoff2 0.03) | **both sides caught, lifted, held: 100 % of the vertices above the top + 1 cm, L 9.3 / 8.2 N, R 8.6 / 8.2 N (finger / thumb)**, RMS change in the air 4.2 cm, footprint 0.85 / 0.81 |
| c1, c2 | real pull (q 0.2895) | same as b1, b2 | failed: after the real pull the first tent formed on L, not R; R held nothing; sweater stayed in the drawer (c2 ran to the end: q 0 closed, sweater inside) |
| c3 | real pull | `Lre=2` (re-grips R, R, L) | the WHOLE chain, one episode: R caught on its 2nd re-grip (9 vertices over the finger, 7.7 / 11.2 N), then L (6.5 / 7.1 N, 3 vertices); both hold the 3 cm lift; **L lost in the 6 cm draw** (the stack's front end drags on the drawer front panel); hold 64 % above with R only; carried and lowered hanging from R (finger force up to 95 N), not released cleanly, trails into the drawer: drawer stops at q 0.036 (not closed), RMS 7.2 cm. Failed. (c3.json not written: a logging bug, fixed; the .log is complete) |
| c5 | real pull | same, cap 6 | same trajectory as c3 (deterministic; the 4th check prints both sides caught), stopped by hand in the carry |

**Findings.**
- A two-sided grip of the folded stack with finger-size parts exists (b1, b2: first complete lift-out without nail
  plates), and the adaptive re-grip reaches a two-sided catch from the real-pull start (c3 = c5, one data point).
- It is not robust: which side tents first flips with a 0.5 mm change of the start (pre-opened vs pulled drawer), each
  re-grip gathers 3 cm more (c3: hands 17.8 cm apart on a 30 cm stack), and L's catch (3 vertices: bottom + middle
  layer under the top flap's free end) does not survive the draw past the front panel. The R side (bottom + top
  layer) rolls right over the finger on a re-grip (9 vertices) and holds everything.
- Not reached with body-faithful fingers: carry, lay-down, release, X4 after the lay-down, a perturbed start.
  Expected X4 risk: the air shape is already 4.2 cm RMS / 0.81-0.85 footprint with 3 cm gathered per side.

**Reach of the rig's poses (body v4, open-drawer panels as keep-outs).**
Palm turned down over the side (finger row on the floor beside the crease, thumb on top), fingers pushed 3 cm in:
grip L / R = B / A; lifted at z 1.03 (palm down or palm in) = A / A; laying on top (z 0.915, y 0.39) = B / B. So
the L-pose question is answered: the rig's L pose is the palm-down one (A at the crease, B pushed in); the
palm-in L contact (C) is not used. source/reach.yaml already lists the palm-down contact.

**Doc fix:** source/rubric.md section 5 drawer row now says 0.56 x 0.40 x 0.16 m (text.md adaptation 3); doc
row only, no scoring threshold (taskcheck READY 11-23).

**Next steps.** (1) Make L's catch as deep as R's: the R re-grip that worked started with the thumb's pin
on a stack that was free to roll (c3 R3: the edge rolled over the finger, vertex 36 mm outboard); give L the same by
letting R's clamp go slack in x (or R un-clamped but pinning) during L's re-grip, or raise `insL` / lower `thoff2`
so the middle layer's exposed 3.3 cm strip is what the thumb drags. (2) Skip the draw: lift straight up to zc first
(the drawer is open 0.29 m, the stack is 0.32 m deep and gathers shorter in the air), then carry; the draw past the
front panel is where L is lost. (3) Only then lay-down (params `spr`, `relx`, `wout`), the chain and one perturbed
start. No rubric change is proposed.

## Rig 4 (2026-11-23/24, body v4, same scene v2 / physics, same finger-size parts, no glue)

**Rig: rig 3 + options, runs d, e, f, g (the chained recipe is chain.txt).** New params: `ck=` / `load=` / `ck_tag=` (state checkpoint at the end of
a phase, only to iterate later phases: d2.npz = pre-opened grip at "hold", d3.npz = real pull at "clamp_R3"; evidence
runs g* are chained with no load), `draw2` (draw toward the person at height), `zcar` (carry height), `smooth=1`
(release: thumbs lift, move `sm_in` inboard, rest on top with `pat` N while the fingers slide out from under the
sides; `sm_out` > -sm_in adds an outward thumb sweep), FINAL prints the rubric's end-state checks (on_top, kept =
RMS <= 2.5 cm and footprint within 25 %, closed = q <= 1 cm; same definitions as rubric.py).

| run | start | what | result |
|---|---|---|---|
| d2 | pre-opened | b1 grip, straight lift (no draw) to z 1.03 | both sides hold (L 10.0 / 7.8 N, R 12.9 / 11.4 N), but 91.5 % above: the stack's back 4.5 cm sits under the carcass top (drawer travel 0.29 m < 0.32 m stack) and stays hooked on the top's front edge |
| d1 | real pull | c3 grip (`Lre=2`), straight lift | L lost in the lift (3-vertex pinch, nothing wrapped over the finger); 60 % above on R alone |
| e1 | d2.npz | + draw 6 cm at height, carry at z 1.03 | the hanging end (14 cm below the fingers, z 0.89) hits the top's front edge (z 0.90) in the carry: R torn out, heap. The carry must be higher |
| e2 | d2.npz | carry at z 1.09 (`zcar`), straight lower, plain release | carry clean (100 % above, grips 8-10 N), laid on top (on_top true, footprint 1.07), released clean; RMS 3.8 cm (X4 limit 2.5): the gathered side ridges stay up 7 cm |
| e3 | d2.npz | + thumbs pin, fingers slide out, thumbs sweep outward (2 N) | pin + slide-out: RMS 2.9 cm; the sweep then drags the stack sideways and opens the fold (RMS 4.7 cm, footprint 1.14): do not sweep |
| e4 | d2.npz | pin (3 N) + slide-out, no sweep | **laid on top, released, footprint 0.95, RMS 2.8 cm (limit 2.5)**, highest point 6.8 cm over the top; on_top true, kept false by 0.3 cm |
| f1 | d3.npz (real pull) | L re-grip with the thumb pin 9 cm inboard (`thoff2=0.09`), straight lift | **L's edge wraps over the finger (2 vertices outboard, as R's)**; both sides hold to z 1.03, but the back end jams under the top: finger forces 59 / 43 N, 81 % above. A straight lift is not the way; the draw must free the back end first |
| **g1** | **real pull, official start, whole chain, no load** | chain.txt: pull, `Lre=2` + `thoff2=0.09` (re-grips R, L), lift 3 cm, draw 6 cm, lift to z 1.03, rise to 1.09, carry, lower, pin + slide-out, drawer pushed closed | **every phase done in one episode**: drawer q 0.2895; both sides caught (L 11.0 / 15.9 N, R 5.4 / 8.4 N), both held through the draw (10 / 10, 6 / 8 N); 94.9 % above the top + 1 cm at z 1.03, **100 % in the carry** (L 9.7 / 8.3 N, R 10.0 / 8.6 N); laid on top (100 % of the vertices over the top, highest point 7.5 cm), released (forces 0); **drawer closed q 0.000**. End-state checks: on_top true, closed true, footprint 0.91 (ok), **RMS 4.7 cm: kept false (limit 2.5)** |
| **g2** | **perturbed start (dx +1 cm, dy -0.5 cm, yaw 3 deg), whole chain** | same recipe | same sequence (re-grips R, L); 100 % above at z 1.03 and in the carry (grips 8-10 N); laid on top, released, **drawer closed q 0.000**; on_top true, closed true, footprint 1.14 (ok), **RMS 3.8 cm: kept false** |

**Findings (rig 4).**
- The whole task is now rigged with finger-size parts and no glue, chained from the real drawer pull, at the official
  start and at one perturbed start: X1 (open), X2 (lift out: 100 % above, two hands), X3 (laid on top, released, on
  top at the end) and X5 (closed) hold on the end state. What rig 3 lacked: (1) the L re-grip pins 9 cm inboard so the
  thumb drags the tent over the finger (wrap on both sides, grips survive the 6 cm low draw); (2) the carry is at
  z 1.09: the ends hang 12-14 cm below the fingers and must clear the top's front edge (z 0.90); (3) the release
  pins the stack with the thumbs while the fingers slide out.
- **X4 is the open item.** By footprint (0.91-1.14 of the start) and height (<= 7.5 cm) the stack arrives folded (layer order not
  inspected, no render), with the grip's gathered side ridges: RMS 4.7 / 3.8 cm (g1 / g2), 2.8 cm at best (e4, one re-grip);
  the limit is 2.5 cm ("chosen, to calibrate on the first scripted lift", rubric.md s.5). Sweeping the top flat with
  the thumbs made it worse (e3: 4.7 cm, the fold starts to open).
- A straight lift is not possible: the drawer opens 0.29 m, the stack is 0.32 m deep, the back 4.5 cm stays under the
  carcass top (d2 hooked, f1 jammed at 59 N). The low 6 cm draw is needed and now holds.
- Reach: the new poses are the carry at z 1.09 (rig 3 checked z 1.03 = A / A and the lay-down B / B); z 1.09 at
  y 0.01-0.39 is NOT yet reach-checked.

**Proposal (change rule (c): unsourced threshold; adopted as rubric.md CHOICE 6, task v3).** KEEP_RMSD_M 2.5 cm was a
placeholder to be calibrated on the first scripted lift. The first body-faithful lifts give 2.8-4.7 cm with the
footprint within 14 %. Proposal: calibrate KEEP_RMSD_M from g1 / g2 / e4 (e.g. 5 cm) only
if the fakes `crumpled_on_top` and an unfolded lay-down still fail it (measure their RMS; the heaps seen here: e1
9.0 cm, c3 7.2 cm, both also fail on_top or footprint). If the gap to the fakes is too small, keep 2.5 cm and the
plan must flatten the ridges instead.

**Next steps.** (1) Lower the RMS without touching the rubric: gather less (`ins=0.02 insL=0.02`), press
the ridges flat vertically after the slide-out (no sweep), spread 3-4 cm (`spr`) once the stack's middle rests on the
top. Iterate from a checkpoint (`ck=... ck_tag=hold` in a chain run, then `load=`; ~3 min per lay-down). (2) Reach
of the z 1.09 carry. (3) Repeat g1 / g2 with the final recipe and one more perturbed start.

## Rig 5 (2026-11-24, body v4, same scene v2 / physics, same finger-size parts, no glue; task v3 X4 limit 3.5 cm)

**Rig: rig 4 + options, runs h, i, j, k, m, n.** New: FINAL `kept` reads KEEP_RMSD_M /
KEEP_AREA from the task's rubric.py (was a fixed 0.025); `zre` / `zreR` (re-grip: the hand lifts `zre` while it backs
out, the thumb moves inboard in the air and comes down loose, 1 N); `away_y` (how far the leaving hands move toward
the person); `fcapi` (force cap of the fingers' x servos in the first push); `ck=prefix ck_tags=a,b`; `spr_t` (unused).
**Recipe chain.txt = rig 4's chain + `zre=0.06 insL=0.04 yt=0.40 away_y=-0.05`.**

**Cause of g1's 4.7 cm (rig 4).** The error was in-plane (aligned RMS x 4.3 / y 1.6 / z 1.1 cm), made in `touch2_L3`:
L's raised thumb travelled 8.5 cm inboard 2.5 cm above the floor, through the gathered ridge, and pushed the top
flap's free edge (3.3 cm inside the left crease) inboard (RMS 3.65 -> 4.6 cm in that phase). That doubled flap also
thickened L's catch: with the plough removed L's 3 cm catch slips in the lift (h1), so L needs a deeper push.

| run | start | what | result |
|---|---|---|---|
| h1 | official, chain | rig 4 chain + `zre=0.06` (both re-grips lift) | no plough (RMS 2.7 cm at L's clamp, was 3.9); L's catch slips in the lift to z 1.03 (stack hangs on R, heap) |
| h2 | official, chain | `zre=0.06 zreR=0` (L only) | L's thumb lands on a 5 cm ridge at its stop (22 N), the finger stays 1.5 cm up: nothing caught on L |
| i1 | h1's clamp_R2 checkpoint | `thcap=12 clamp=10` | grip holds, 100 % above at z 1.03; RMS 3.9 cm |
| i2 | same checkpoint | `insL=0.04` | grip holds (L 11 / 10 N, R 8 / 8 N), 100 % above; RMS 3.15 cm, kept true (iteration only) |
| j1 | official, chain | `zre=0.06 insL=0.04` | all phases; RMS 2.83 cm after the release, but the leaving hands (thumbs still in the ridges) drag the stack 2.4 cm toward the person, its front end overhangs the top's front edge and the closing drawer front hits it: FINAL RMS 4.15 cm, kept false; on_top, closed true |
| j2 | perturbed (dx +1 cm, dy -0.5 cm, yaw 3 deg), chain | as j1 | re-grips R, L, L; L lost in the lift: heap (on_top false, drawer not closed q 0.079) |
| k1, k2 | j1's hold checkpoint | `yt=0.405`; `yt=0.40 away_y=-0.05` | 3.04 cm; 2.85 cm, no overhang, kept / on_top / closed true (iteration only) |
| **m1** | **real pull, official start, whole chain, no load** | chain.txt | **drawer pulled q 0.2895; re-grips R, L (both caught: L 11 / 12 N, R 9 / 10 N); 100 % of the vertices above the top + 1 cm at z 1.03 and in the carry (11-14 N per part); laid, released (forces 0), drawer closed q 0.000. FINAL: on_top true, closed true, 100 % over the top, footprint 0.893, RMS 2.85 cm (limit 3.5): kept TRUE.** End shape (end-state check on m1's end frame): layers in order everywhere, top flap x 0.002..0.276 (rest 0.003..0.27: not doubled), aligned RMS x 2.5 / y 0.7 / z 1.2 cm, highest point 8.1 cm (gathered side ridges) |
| m2 | perturbed (dx -1 cm, dy +0.5 cm, yaw -2 deg), chain | chain.txt | re-grips R, L; L lost in the lift: heap (RMS 18 cm, on_top false, q 0.050) |
| n2 | perturbed (dx +0.5 cm, dy -0.3 cm, yaw 1 deg), chain | chain.txt | same failure: L lost in the lift, heap (RMS 12.8 cm) |
| n1 | official, chain | chain.txt + `fcapi=25` | the first two-finger push stalls at 25-26 N, the stack does not buckle (RMS 0.4 cm), nothing is lifted (stopped by hand at the hold) |

**Findings (rig 5).**
- X4 is shown in ONE chained official-start run without `load=` (m1, 2.85 cm, 0.65 cm under the limit), with X1,
  X2, X3, X5 in the same episode. Three levers: the re-grip lifts before the thumb goes inboard; L / R push 4 cm in
  the re-grip; the stack is laid 1 cm further back and the hands leave only 5 cm toward the person.
- **Not robust to the start: 0 of 3 perturbed starts with this recipe** (j2, m2, n2: L's catch is lost in the lift
  each time, even at 0.5 cm / 1 deg). Rig 4's recipe held both grips at g2's start (RMS 3.8 cm, 0.3 cm over). The
  two-sided finger grip stays the weak point (rig 3's finding).
- **The insert-under-~25 N target is NOT met.** The first simultaneous push still saturates the 40 N servo cap
  (41 N on each finger row at 8.8-8.9 s): the three-layer stack only buckles into the tent near 40 N; capped at 25 N
  it never buckles and the grip fails (n1). m1 also has a 37 N (R) / 21 N (L) transient on the finger rows at 23.3 s
  (lift to z 1.03). Thumbs stay <= 19.5 N.
- The release's flattening comes from the leaving thumbs combing the ridges toward the person (RMS 3.5 -> 2.9 cm in
  `away`); a vertical leave was not tried.

**Next steps.** (1) Robust L catch: a felt check during the lift (L finger force falling below
~4 N at z < 0.85 -> lower and re-grip) or `thcap=12 clamp=10` with `insL=0.04` (i1 + i2 each held alone). (2) A first
push that tents below 25 N: thumbs lifted (`pre=0`) or pinned further inboard for the first push, or one side at a
time with the other clamped. (3) Reach is unchanged except the lay line y 0.40 (0.37 / 0.39 checked: B / B).
