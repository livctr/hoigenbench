# fridge_note feasibility (2026-11-15; pending_physics)

## 1. Reach (seated, taskcheck)

Five declared contacts (source/reach.yaml): take the pen, the writing hand over the pad, steady the pad, peel the
note's corner, press the note on the board at z 0.92 (face 0.23 m away; at 0.36 / 0.32 m the press was class C, 0.73 m from the shoulder). Classes in the taskcheck output.

## 2. What builds today (MuJoCo 4.0.1)

- Table, chair: drink_water's.
- Door board: a4_static (static, 0.50 x 0.02 x 0.45 m on the table, face at y 0.23; furniture contact).
- Pad: catalog.d/A19.yaml `sticky_pad_block` through grasp_object (76 x 76 x 12 mm, 40 g; rests).

## 3. Planned physics and the gap

- **Click pen** (a19_click_pen): barrel (free, ~10 g), plunger and tip on slides, a push-push toggle between them =
  the M1 detent law with a sourced click force (for a set of 8 tasks incl. 080; not built). Gap: the toggle
  (a state machine on the plunger stroke) is not in _a5_breakaway.py; it needs its own law and a rig.
- **Sticky note** (a19_sticky_note): a 76 x 76 x 0.1 mm plate, 0.45 g, with a passive geom-adhesion patch on the back
  of its top 15 mm (constant, declared, sourced) holding it to the pad and then to the board. Gaps: (1) a sub-gram
  sheet under 1-4 N finger forces (stays pending_physics); (2) the geom-adhesion audit rule
  has not landed in audit.py; (3) a rigid plate cannot curl as it peels; the
  peel would be a lift against the patch's adhesion (~0.3 N, estimate).
- **Writing**: no ink; the tip's trace on the face is the measure (adaptation 3). The tip must touch a 0.1 mm sheet
  on a rigid block without tunnelling (contact margin).

## 4. Items no body has passed yet

All of them (pending_physics): every event needs the planned pen or note.

## 5. Rig 1 (2026-11-22): builders + task v2 built; click + write rigged; peel / door NOT yet (not ready for L1)
**Built (task v2)**: hoigenbench/sim/objects/a19_note.py (new): `a19_click_pen` (barrel 140 x 10 mm free body 10 g;
plunger slide with a force-travel curve, peak click_N 4 N (estimate, no measured value found), stroke 4 mm; tip slide
held at its out / in stop by a push-push latch = the M1 detent law: flips once per press past 85 % stroke, re-arms
above 30 %; hook reads / writes only the pen's own joints; logs extra/pen_tip, pen_plunger, pen_open, pen_clicks) and
`a19_sticky_note` (76 x 76 mm, 0.45 g, 1 mm card collider 0.5 mm in from the side edges, light contact; adhesive
patch = 10 spheres over the top 15 mm, constant-bias actuator s = P A / c = 3.8 N from P = 25 N/m (US 7,718,241 B2 24-28
gf/cm; 3M ScotchPad 802 TDS 0.18 N/cm), i.e. 0.38 N to lift the free edge; patch conaffinity bit 1024 meets only geoms
opted in with `adhesive_substrate: true` (new opt-in in grasp_object.py and a4_props.py a4_static; default
bit-identical); note offset 3 mm toward -y (free lower edge overhangs the pad)). task.yaml v2: pen + note in
scene.objects, pad + door opt in, physics solver Newton (per-task numerics; CG lets the note fly off: rest on
yawed pads 0/3 at dt 0.002, a 3 N press even at 0.00025; Newton dt 0.002: rest 3/3 yaws, press dev 0.055 mm). perturbation.yaml: the note moves with the pad in every start.
fakes.py rest(): uses the logged pen / note when present. taskcheck (CG, before the Newton switch) tc2: audit clean
(adhesion allowed), success 100, 15/15 exploits, reach take_pen B / write A / steady_pad A / peel_note A /
press_on_door B, starts 7/16 (note runaway under CG); Newton re-run tc4: READY
(audit OK incl. adhesion allowed, objects rest, success 100, 15/15 exploits, 16/16 starts rest, reach as above).
**Rigs** (fn_rig.py, rigkit stand-ins, task physics):
* click (`click thumb=6`, c6n): pinch lifts the pen, a thumb pad presses the plunger along the barrel: tip 1.64 mm
  out after press 1, -0.14 mm (in) after press 2, plunger 4.08 mm, thumb 6.05 N, 2 clicks. Negative `thumb=3`: plunger
  2.34 mm, 0 clicks (the click needs the 4 N peak).
* write (`write above=0.03`, w6): pen latched open, pinched at 55 deg, pressed 1.5 N, 6 zigzag strokes: 42 distinct
  3 mm cells (rubric writing(): needs 20), tip on the face loc z 0.59-0.71 mm (window -0.2..1.5), extension >= 1.62 mm
  while writing, tip force median 1.86 N, nose never touches, note moved 0.004 mm, strip still stuck (10 contacts).
  Caveat: dropping the pen tip-first onto the note from 4 mm (no servo) flung the note (CG era; not re-tested).
* peel: NOT shown. A 3 mm overhang cannot be pinched by 4 mm-radius pads (the bottom pad meets the pad block's front face);
  with overhang 6 mm (rig option, not the task) the pinch holds, but (a) with the pad free the whole 40 g pad lifts with
  the note (realistic: the other hand must hold the pad), (b) with the pad held (5 N palm on its exposed top) the lower
  patch row lets go at ~6 deg and then the note is flung out of the pinch when the last row lets go (p7). Straight drags
  slide the stuck strip along the pad (p3).
* door: NOT shown. Note upright in a thickness pinch 9.5 mm off the board: it slips 6 mm, then passes through the board
  when the strip meets it (d2, d3; orientation bug fixed in d2).
**Next**: find why the light sheet explodes when sandwiched (strip spheres r 0.5 mm vs the board's FURN
contact; try PROP contact for the sheet, larger patch spheres, or Newton + more iterations / sim_dt 0.0005); then peel
with the pad held + door press; decide the overhang (6 mm needed by the pinch: a scene change for text.md adaptation 2).

## 6. Rig 2 (2026-11-22): peel + door press shown; task v3 = sim_dt 0.00025 (ready for L1)
Rig: fn_rig3.py = rig 1's fn_rig.py + options (task physics; the task's own pad, note, door, pen):
`style=box th=0.002` flat skin box pads (16 x 8 x 4 mm), `prio=1` stand-in skin priority 1 like the body's skin
(sim/contact_model.py PRIORITY: the note's own LIGHT contact then governs; rigkit's SKIN priority 2 MIXED with the
note's and let 2 N pads sink ~1.8 mm into the 1 mm card), `close=` pad targets ~1 mm past the sheet (two saturated
force caps leave the pinch FREE along its squeeze axis: the rig 1 pinch could not lift or hold the note along that axis),
`dt=` sim_dt override, `tilt=` door program with a leaning note, `hy= hhy=` the holding palm on the pad's exposed strip.
**Why it blew up (rig 1's question)**: the strip's 3.8 N acts on every patch contact inside the 1 mm adhesion gap, also
when it does not touch, i.e. ~8400 m/s^2 on the 0.45 g sheet; at 2 ms a free sheet moves ~34 mm in one step (door_t1:
121 mm in 10 ms through the board), and at the peel moment the sheet's rotation about its strip (I ~ 9e-7 kg m^2) turns
~7 deg per 2 ms step, so a pinch cannot hold it. Fix = per-task sim_dt 0.00025 (juice_straw / split_pill
precedent) + the three stand-in corrections above. No builder or rubric change; overhang stays 3 mm (no scene change).
* **peel** (task scene, 3 mm overhang): `peel prio=1 style=box th=0.002 pad_r=0.004 overhang=0.003 dy=0.0015 arc=1
  fcap=3 pinch=4 close=0.0025 hold=5 hy=0.1166 hhy=0.0012 dt=0.00025` (peel_c6): the other hand presses the pad's 3 mm
  exposed back strip (5 N); thumb pad under the overhang, index pad on the face (2 N squeeze, 2 mm of the edge); the pinch
  follows the edge's arc about the strip's top edge (rigid sheet: no curl): lower patch row off at ~14 deg, last row at
  ~25 deg, no fling; turned to 45 deg, drawn back: note 49 mm from its place, still pinched (1.97 / 1.96 N), strip
  contacts 10 -> 0. Variants: c7 (1.3 N squeeze, 4 N hold, 60 deg) same, 49 mm, held; c8 (`px=0.028`: the pads 20-36 mm
  from the centre line, i.e. at the lower corner as text.md says) same, 49.5 mm, held. Negatives / numerics: same pinch at
  dt 0.002 (c3/c2) and 0.0005 (c4): lost or blown up; no hold (c5): the 40 g pad lifts with the note, then drops it.
* **door press** (the success item E6): `door prio=1 style=box th=0.002 dt=0.00025 tilt=5 g=0.0025 gend=0.0003
  close=0.0011 pinch=4` (door_t2): note pinched near its lower edge (2 N), leaning 5 deg so the strip is ahead; carried
  2.2 mm to the board (the strip snaps on inside the gap: 10 door contacts); a fingertip pad presses the strip (3 N cap),
  the pinch opens and leaves, the pad presses the middle and leaves: the note stays flat on the face with NO hand for
  2.44 s (to the end; E6 needs 1 s): tilt 0.01 deg, centre 0.49 mm off the face, 10 strip contacts. Variants: press 2 N
  (t3) same; dt 0.0005 (t5) same; dt 0.002 (t4): blown up at 0.7 s; t6 (lean 4 deg, pinch 25 mm up, from 5 mm off the
  board, pinch cap 3 N, press 2 N) same, 2.44 s. t7 = t2 with the pads starting on the sheet (`preclose=1`; t2-t6 let
  the open pinch's settle drop the note ~6 mm first): drop 0.1 mm before the snap-on, 2.44 s flat with no hand, centre
  0.49 mm off, tilt 0.01 deg, press pad peak 5.3 N (rubric C3 full >= 2 N), end drop 1.6 mm (hangs flat from its strip).
* **click / write re-run at 0.00025** (prio 1): click_k1 (thumb 6 N): tip 1.64 mm out after press 1, -0.14 mm after
  press 2, 2 clicks; click_k2 (thumb 3 N): 0 clicks. write_w1: 42 cells (needs 20), tip >= 1.62 mm out while writing,
  tip force median 1.89 N, note moved 0.04 mm, strip still stuck (10).
* **taskcheck at v3** (sim_dt 0.00025, `hgb taskcheck fridge_note --write-rest --starts`):
  READY: audit OK (adhesion allowed), 3 objects rest, success 100, 15/15 exploits, 16/16 starts build / audit clean /
  rest, reach take_pen B / write A / steady_pad A / peel_note A / press_on_door B; rest_log rewritten.
* **L3 notes**: the body must pinch the 2 mm edge band of the 3 mm overhang with a grip that is stiff along its squeeze
  axis; the other hand holds the pad (else the pad lifts with the note); a peel about the strip leaves the note upside
  down in the hand (strip at the bottom, front toward the person), so the hand must turn it 180 deg in its plane (or
  re-grip) before the press; keep the note held while its strip enters the 1 mm gap at the board. A pen dropped tip-first
  onto the note (rig 1's CG-era caveat) is not re-tested.
