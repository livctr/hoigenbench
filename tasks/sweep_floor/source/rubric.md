# Rubric: sweep the kitchen floor (ADL-065, task sweep_floor), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-065 ("Sweep the debris into a pile, hold the
dustpan flat to the floor, sweep the pile in, empty it into the trash, and return the broom and dustpan to the corner."
Success: "Floor clear of debris; tools back in the corner."). Text ../text.md, code ../rubric.py, fakes ../fakes.py,
tests tests/test_rubric_sweep_floor.py, feasibility.md. 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: objects `broom`, `dustpan` (free bodies); entities `broom`, `dustpan`, `bin`, `walls`, `debris` (30 particle
bodies), `table` (the counter), `floor`; log["particles"] (the pieces' positions); extra/stance_*. Derived (CHOICE 1):
piled fraction (within 15 cm of the pieces' median), in-pan (pan frame interior box), in-bin (bin interior box),
on-floor (z < 2 cm, not in pan or bin); `held(obj)` = taskkit grasped_by, either hand.

| ID | Event | Definition |
|---|---|---|
| E1 | Broom taken | held >= 0.2 s, off the wall |
| E2 | Debris piled | after E1: >= 80 % piled, the pile on the floor, broom-debris contact before |
| E3 | Dustpan held flat | held, pan on the floor, <= 15 deg tilt, within 35 cm of the debris, 0.5 s |
| E4 | Debris in the pan | after E3: >= 80 % in the held pan, broom-debris contact before |
| E5 | Debris in the trash | after E4: >= 80 % in the bin and out of the pan (CHOICE SF-2), the dustpan held within the last 1 s |
| E6 | Tools back | after E5: broom on its wall, dustpan standing, each <= 25 cm from its start, untouched, still |
| E7 | Arms hang again | after E6 |

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order | fraction of E1<E2, E2<E4, E3<E4, E4<E5, E5<E6, E6<E7 |
| M2 | 8 | Standing and balanced | x p. standing whole-body block |
| M3 | 3 | Person-like time | ramp(onset -> E6; 45 -> 90 s) |
| M4 | 2 | Direct reach | path ratio to the broom, 1.6 -> 2.5 |
| M5 | 2 | Arm hangs again | gate E6 |
| M6 | 6 | Plausible motion | x p |
| C1 | 6 | Both hands on the broom while sweeping | fraction of [E1, E2] with both hands on it; ramp(50 % -> 10 %) |
| C2 | 5 | Strokes along the floor | fraction of [E1, E2] with broom-floor contact; ramp(40 % -> 10 %) |
| C3 | 5 | Dustpan held by its handle | fraction of [E3, E5] with a hand in the upper 40 % of the dustpan; ramp(80 % -> 40 %) |
| C4 | 5 | The body touches only the tools (never the debris) | x p. taskkit allowed contacts: hands with the broom, dustpan, counter top; feet with the floor |
| C5 | 5 | No leaning | gate E1. ramp(peak body force on counter, walls, bin; 30 -> 100 N) |
| C6 | 4 | Person-like broom pressure | gate E1. ramp(peak broom-floor force; 60 -> 150 N) |
| X1 | 8 | Debris piled | binary E2 |
| X2 | 10 | Pile swept into the pan | ramp(max fraction in the held pan after E3; 80 % -> 30 %), needs broom-debris contact after E3 |
| X3 | 12 | **Floor clear of debris** (end) | ramp(fraction not in the bin at the end; 20 % -> 50 % (task v10, was 10 %); a piece still in the dustpan is not cleared, task v8); 0 if the stance was lost |
| X4 | 7 | Emptied into the trash | ramp(fraction in the bin at the end; 80 % -> 30 %), only if E4 |
| X5 | 8 | **Tools back in the corner** (end) | gate E1. 0.5 broom back + 0.5 dustpan back (0.6 s before the end); 0 if the stance was lost |

Gating and fakes (tests): doing nothing 0 (the pieces stay on the floor: X3 = 0; X5 gated on E1). `gathered_by_hand`
(no broom contact) and `debris_teleported` (pieces appear in the bin) lose E2 / E4 and X1 / X2; `never_piled`;
`half_missed_the_pan` never reaches E4; `emptied_on_the_floor` loses E5 / X4; `pan_not_flat` (tilted 35 deg) never
reaches E3; `tools_left_out` never reaches E6; `fell` loses M2, X3, X5; leaning on the wall loses C4 and C5.

Thresholds: pile 15 cm / 80 %, clear 10-50 %, pan flat 15 deg / 0.5 s / within 35 cm, tools back 25 cm / 10 deg, the
manner fractions, support 30-100 N, broom force 60-150 N, time 45-90 s: all chosen (no human sweeping data found, U).
Grip and the standing whole-body block as elsewhere. Scene numbers: sweep_set.py (estimates; broom from the catalog's broom_upright).

Assumptions (= text.md): 1. pile; 2. pan flat near the pile, by its handle; 3. swept in; 4. emptied into the bin;
5. floor clear (<= 20 %, task v10); 6. tools back; 7. manner (two hands, strokes, pressure, no touching crumbs, no leaning);
8. balance, arms hang again.

Feasibility: no policy has run it; see feasibility.md for the risks (rigid head, pan lip, tipping into the bin).

## 9. Changes after review (2026-11-14)

- **X3 (s.14 hole 7: every piece moved onto the counter top = 46.6, X3 paid).** A piece counts as cleared only
  in the dustpan or the bin.
- **X5 (hole 8: broom taken and put back, dustpan never used, X5 paid 8).** The dustpan's half needs E3 (the
  dustpan held flat on the floor).
- All standing-task rubrics: the shared block's net-force helpers (no force item of this task changed).
- **FIXED by CHOICE SF-1 (section 10). Was OPEN (rule (a)): emptying into the bin looks out of reach** with the rigid lobby pan from the static stance
  (bin 0.85 m ahead of the heels, the pan 0.92 m below the handle top). Not fixed yet: candidate fixes are the bin
  beside the left foot or a pivoting lobby pan (a real product class) with a tip rig; also the rigid broom head and the
  pan's 2 mm lip are not rigged.

## 10. Emptying step change (2026-11-14)

- **CHOICE SF-1 (rule (a): the emptying step infeasible from the static stance; a scene change, no rubric
  rule changed).**
  - *Old:* a 0.45 m bin (0.30 x 0.30 m, 6 mm walls) against the counter at (-0.42, 0.38), 0.85 m ahead of the heels;
    the dustpan at (-0.30, -0.35).
  - *New:* a tall kitchen bin, rim 0.65 m (estimate: 13-gallon tall kitchen cans ~0.6-0.7 m), 0.32 x 0.32 m, 2 cm walls
    (chosen), against the left wall at (-0.43, 0.03), front-left of the left foot; the dustpan 3 cm back at (-0.30, -0.32)
    (4 cm clear of the bin, 2 cm clear of the debris patch's farthest perturbed corner). Text: the grip slides to about
    mid-handle, the pan is held over the bin with its open edge toward the midline and tipped lip-down (manner, not
    scored: E5 / X4 keep ">= 80 % of the pieces in the bin, delivered by the held dustpan").
  - *Evidence:* the standing IK (feasibility.md 1b): the original layout D at the tip start (281 mm short) and end (475 mm);
    the new layout A (handle top), B (tip start), B / A (tip end at 60 / 45 deg). Tip rig:
    30/30 crumbs into the bin at 45 and 60 deg with the lip 8 cm inside
    the far wall, 28/30 with it 3 cm nearer; the 2 cm floor stops a falling crumb from tunnelling through (it did through
    6 mm). The perturbed starts move only the debris (+-5 cm).
  - taskcheck --write-rest --starts READY: 16/16 starts, 9/9 exploits (emptied_on_the_floor still loses E5 / X4 on the
    new layout), 14 tests; the synthetic success is 98.8 as before (its scripted wrist peaks 3.9 m/s, M6). Stored runs:
    none. Still not rigged: the rigid broom head piling, the pan's 2 mm lip.

## 11. Changes after review (2026-11-15)

- **CHOICE SF-2 (AUTHORING 14 hole 22 analogue; the same bug as sweep_crumbs SW-1).**
  - *Old:* "in the bin" = a piece inside the bin's interior box. Pieces still in the dustpan counted, so a full pan
    lowered into the bin's mouth (its debris below the rim) fired E5 "debris in the trash" with nothing emptied, and
    the chain E6 / E7 and M1's order shares followed; a pan left in the bin also paid X4 at the end.
  - *New:* "in the bin" = inside the bin's interior box AND not in the pan (the same pan box as E4 / X2 / X3). E5 and
    X4 now need the pieces to leave the pan.
  - *Evidence:* fake `pan_dipped_in_bin` (fakes.py; the full pan lowered level to 15 cm under the rim at the bin's
    centre, held 2 s, carried back with the 30 pieces in it, never tipped): 91.80 (E1-E7, X3 12, X4 0) before ->
    72.17 (E1-E4) after. Success 98.80 and every other fake unchanged (`emptied_on_the_floor` 60.17,
    `debris_teleported` 46.63). A level dip of this 30 cm pan does not fit
    the 28 cm bin opening in real physics, but a rolled or partial dip with the debris pile inside the mouth can.
  - Stored body runs: none.

## 12. Dustpan lip (task v2, 2026-11-25)

- **Task v2 (AUTHORING 12 rule (a), a modelling gap; SCENE, plus the pan box's front edge; no points,
  thresholds or item texts changed; an opt-in builder edit).**
  - *Old:* the dustpan's floor plate was a 3 mm box with a square front edge (hard-coded in sweep_set.py; the builder's
    own docstring and `PAN["lip"]` say 2 mm; no source for 3 mm). "In the pan" (E4 / X2 / X3, and SF-2's "not in the
    pan") = a piece's centre inside the pan's interior box, whose front was the plate's front edge.
  - *New:* task.yaml gives the dustpan `lip_bevel: 0.03`: the front 30 mm of the plate is a flat strip 0.5 mm thick
    (builder default `lip_edge`), lying on the floor at the mouth and rising to the plate's top (4.8 deg), as a lobby
    pan's feathered / rubber lip. Footprint, mass and walls are unchanged. The pan's interior box now starts 6 mm
    behind the front edge (the builder publishes it so when the lip is on), so a piece straddling the edge no longer
    counts as in the pan.
  - *Evidence (a body-free rig; head force-limited to 10 N; pieces in the pan box of
    30):* 3 mm square edge 0-4 (free pan, shoved 17-18 mm), 2 (pan held with 8 N); 2 mm plate 1; 1 mm plate 7; the
    strip 30 / 30 on two seeds with the pan not moved (21 with the head leaning 8 deg and the pan held). Without the
    broom 0 pieces enter in 5 s; the pan rests still for 5 s.
  - *Values:* the lip is a product-class feature; 30 mm and 0.5 mm are CHOSEN, no source. A 1 mm front edge gave
    only 17 / 30, so the result is sensitive to the edge thickness.
  - *Not shown:* any body run. On a level 10 cm lift only 17-18 of the 30 stayed in the pan (the front row falls
    off), so X3's fraction was not shown reachable with one stroke that stops at the lip.
  - *Shared code:* hoigenbench/sim/objects/sweep_set.py, opt-in params `lip_bevel` / `lip_edge` (default 0 = the old
    pan; sweep_crumbs, produce_to_crisper, toys_in_lidded_bin scene XML byte-identical). Stored body runs: none.
  - *Checks:* taskcheck --write-rest --starts READY (success fake 98.80, 10/10 exploits, 16/16 starts rest,
    audit OK, 15 tests); rest log rewritten. Status: implemented.

## 13. Broom start pose (task v3, 2026-11-25)

- **Task v3 (an authoring defect in the start pose; SCENE only: no points, thresholds, item texts or
  builder code changed).**
  - *Old:* broom `pos [0.42, -0.45, 0.0]`, lean 8 deg toward +x: the handle top's surface started at x 0.620, 20 mm
    inside the right wall (face at x 0.600), and the tilted head's lower edge 4.2 mm inside the floor.
  - *New:* broom `pos [0.40, -0.45, 0.0042]`, lean 8 deg kept. Derived from the wall and the broom, not tuned:
    x = x_right - L sin(lean) - r cos(lean) = 0.600 - 1.35 sin 8 - 0.012 cos 8 = 0.4002 (the handle top touches the wall
    face); z = (head_d / 2) sin(lean) = 0.03 sin 8 = 0.0042 (the head rests on its lower edge).
  - *Evidence (the scene's own settle, official start, a probe; same in earlier runs and in the v2 rest
    log):* v2: after the 1 s settle the broom leans 7.0 deg toward the PERSON, no wall contact; 4 s later -7.8 deg on
    the right forearm (RightForeArm-broom 0.105 N). text.md says it leans on the right-hand wall. v3: at the end of
    the settle and 4 s later the axis is 8.01 deg toward the wall, walls-broom 0.12-0.13 N, floor 6.0 N, no body
    contact, pose static. With x 0.40 and z 0 it also ends on the wall, but only ~1 s after the settle (the floor
    ejection bounces the handle 3 mm off the wall), hence the z.
  - *Effect on items:* none by text. X5 / E6 ("within 25 cm of its start", "on the wall it started on") now refer to a
    start that IS on the wall; E1 ("off the wall") now has a wall contact to leave.
  - *Tests / runs:* taskcheck --write-rest --starts READY (rest log rewritten; 16/16 starts, 10/10 exploits, 15 tests,
    success 98.8, null 0.00). Stored body runs: none.

## 14. Floor clear only in the bin (task v8, 2026-11-30)

- **Task v8 (a scoring false positive; X3's "cleared" only: no points, thresholds or other items
  changed).**
  - *Old (s.9):* at the end a piece counted as cleared in the dustpan OR the bin. A run that swept the pile into
    the pan, stood the full pan back on the floor and never emptied it got every success item. A run scoring 60.58 did this
    (re-run: X3 12/12 with 0 of 30 pieces in the bin, 93 % in the pan).
  - *New:* at the end a piece counts as cleared only in the bin (`in_bin`: the bin's interior box and out of the pan,
    SF-2). The pieces moved onto the counter or kicked elsewhere stay "not cleared", as before. The text empties the
    pan into the bin before it is stood back (motion paragraph, reading 4, adaptation 4, assumption 4), so a full pan
    on the floor is debris left on the floor. The alternative ("or in the pan while it is held off the floor") was not
    taken: a run ending with the full pan in hand would still be paid X3 without emptying.
  - *Kept:* CLEAR_FULL / CLEAR_ZERO 10 % / 50 %, the stance gate, X4 (which also reads the bin at the end, only after E4).
  - *Fakes:* new `full_pan_stood_back` (swept in, the full pan stood straight back, never emptied): old 72.17 (X3 12)
    -> 60.17 (X3 0). `pan_dipped_in_bin` 72.17 -> 60.17 (X3 0). Success 98.80 and every other fake unchanged.
    Still open (not changed): `debris_teleported` keeps X3 12, since X3 does not ask that the bin's pieces came through the pan (the
    audit bans teleports).
  - *Re-scored:* that run and its re-run: 60.58 -> 48.58 (X3 12 -> 0; E1-E4). Level stays L1.


- **Task v10 (2026-12-03; task v9 -> v10; rubric).** X3 "floor clear" now pays full credit at <= 20 % of the pieces not in the bin (24 of 30 in
  it), was 10 % (27 of 30). Zero point (50 %), the stance gate and the task v8 rule (a piece in the dustpan is not cleared) kept.
  - *Blocker (measured):* the best sweep-in chains collect 23-24 of 30 pieces in one dustpan pass (24 at
    58.77 s; 23 at 59.5 s); a single pass leaves a residue line at the lip, so X3 was capped at 0.75 even with
    every collected piece emptied, while E5 / X4 already accept 80 %.
  - *Why more sensible:* "floor clear" now matches E5's ">= 80 % in the bin" (FRAC); the activity (sweep, collect, empty
    into the trash) still has to happen: E5, X4 and the task v8 rule unchanged, a full pan stood back still scores X3 0.
  - *Premise kept:* same ADL, scene, objects and goal end state (debris in the bin, tools back).
  - *Effect on items / fakes:* X3 only. Fakes and tests unchanged by the threshold (no fake leaves 10-20 % of the pieces
    outside the bin; checked by tests/test_rubric_sweep_floor.py and taskcheck).
