# Rubric: hand-wash a mug (ADL-012, task wash_mug), PENDING PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-012 ("Lift the faucet lever to run water, wet the
sponge, squeeze soap onto it, scrub the mug inside and out, rinse it, turn off the faucet, and set the mug upside down
in the dish rack." Success: "Mug rinsed and upside down in the dish rack; faucet off; soap cap closed."). Text:
../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_wash_mug.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. Written against the planned water (faucet emitter) and soap
(squeeze emitter); everything else is in the 3.14 scene.

## 0. Primitives

**Logged**: link poses; object frames `faucet` (lever handle), `mug`, `sponge` (flex corner node), `soap`; entities
`faucet`, `faucet_lever`, `faucet_mount`, `spout`, `mug`, `sponge`, `soap`, `soap_part` (the flip cap), `rack`,
`table` (sink counter), `chair`, `floor`; `extra/faucet_q` (rad, 0 closed, 25 deg full), `extra/soap_q` (cap, rad,
0 closed), `extra/sponge_verts`. Planned: water / soap particles (not needed by this rubric: see CHOICE 1-4).

**Constants**: spout `regions.outlet` (the stream's start), rack `regions.tray`, `sink.basin.rim_polygon`, soap
`nozzle_local`, mug dimensions (catalog mug_ceramic_11oz: r 0.04, wall 5 mm, 96 mm tall).

**Derived**: `running` = lever >= 10 deg; `under_stream(p)` = within 4 cm of the outlet's vertical axis and 3-25 cm below
it; mug patches (mug frame): inside = inner wall 4 heights x 8 azimuths + a 4-point floor ring, outside = outer wall
4 x 8 + a 4-point bottom ring; a patch is scrubbed when a sponge vertex on its side of the wall comes within 10 mm while
a hand touches the sponge and the sponge touches the mug (CHOICE 2); `scrub frames` = hand on the sponge and sponge on
the mug.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the counter top |
| E2 | Faucet on | the lever reaches >= 15 deg with a hand on it within 0.5 s (CHOICE 1) |
| E3 | Sponge wetted | after E2: sponge centre under the stream while running, 1 s |
| E4 | Soap onto the sponge | after E3: cap >= 60 deg, bottle axis > 120 deg from up, nozzle within 5 cm (xy) and 0-6 cm above the sponge's top, hand force on the bottle >= 8 N above its holding force, 0.3 s (CHOICE 3) |
| E5 | Scrubbed inside and out | after E4: >= 60 % of the inside AND of the outside patches scrubbed |
| E6 | Rinsed and emptied | after E4 and the inside scrub (inside >= 60 %; v12; was after E5): mug under the running stream 2 s in total, then tipped > 120 deg over the basin (CHOICE 4) |
| E7 | Faucet off | after E6: lever back to <= 3 deg with a hand on it, staying 0.5 s |
| E8 | Mug upside down in the rack | after E6: on the tray, axis > 150 deg from up, no hand, still 0.5 s |
| E9 | Hands home | after E7 and E8: both wrists home |

## 1. Motion (25)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 5 | order | fraction of 9: E1<E2<E3<E4<E5<E6, E6<E7, E6<E8, E7<E9, E8<E9 |
| M2 | 2 | stays seated | x p |
| M3 | 3 | person-like time | ramp(R onset -> E9; 40 s -> 80 s) |
| M4 | 5 | plausible motion | x p. kit plausibility (mug, sponge, soap, faucet, rack, spout) |
| M5 | 2 | "the right hand reaches to the faucet" | kit path ratio, R, onset -> E2 |
| M6 | 3 | "short back-and-forth strokes" | gated on scrubbing. ramp(strokes >= 1 cm along the best mug-frame axis; 10 -> 2) |
| M7 | 3 | "both hands return to the lap" | Gate E8. binary E9 |
| M8 | 2 | lever worked smoothly | Gate E2. ramp(max lever speed; 3 -> 10 rad/s) |

## 2. Contact (30)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| C1 | 6 | one hand holds the mug, the other scrubs | ramp(fraction of scrub frames with the mug in the other hand; 80 % -> 40 %) |
| C2 | 5 | sponge held while scrubbing | ramp(fraction of scrub frames with the sponge in a grasp; 80 % -> 40 %) |
| C3 | 6 | only the hands touch the sink things | x p. kit allowed contacts (hands on mug, sponge, soap, cap, faucet, rack, sink, spout) |
| C4 | 4 | the right hand works the lever | 0.5 at E2 + 0.5 at E7 if a right-hand link was on the lever |
| C5 | 4 | person-like scrubbing force | band(median hand force on the sponge while scrubbing; 1 / 3-15 / 30 N) |
| C6 | 5 | the flip cap opened and closed by a hand | 0.5 each: a hand on the cap within 0.5 s of its opening (30 deg) / closing (10 deg) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| X1 | 4 | water run | binary E2 |
| X2 | 10 | scrubbed inside and out (proxy for "clean"; 12 -> 10 in v14) | 0.5 ramp(inside coverage; 60 % -> 30 %) + 0.5 ramp(outside) |
| X3 | 6 | rinsed and emptied | binary E6 |
| X4 | 6 | **success**: faucet off at the end | Gate E2. lever <= 3 deg at the last frame |
| X5 | 10 | **success**: mug rinsed and upside down in the rack | Gate E6 (v12). last frame: on the tray, > 150 deg, touching the rack, no hand |
| X6 | 4 | **success**: soap cap closed | gated on the cap having been opened (>= 60 deg). cap <= 5 deg at the end |
| X7 | 3 | soap squeezed onto the sponge | binary E4 |
| X8 | 2 | **success** (v14): the sponge wand stands back in its caddy (text: "The right hand stands the sponge back in its caddy") | Gate E3. last frame: the wand's tip in the caddy frame within the cup's inner half-width (25 mm) and <= 25 mm above the cup floor, no hand on the wand, still 0.5 s |

## 4. Gating and anti-exploit

- Do-nothing 0: hygiene x p; X4 / X6 gated (the faucet starts off, the cap starts closed); M6-M8 gated.
- **Mechanism re-checks**: the lever's logged angle counts only with a hand on the lever at the change (CHOICE 1: fake
  `faucet_opens_by_itself`); the squeeze needs force above the holding force (fake `soap_not_squeezed`: an inverted,
  held, unsqueezed bottle does not fire E4).
- **Coverage is side-aware** (CHOICE 2): the 5 mm wall cannot let an inside scrub count for the outside (fake
  `only_the_inside` fires no E5); a scrub needs the sponge touching the mug and a hand on the sponge (fake
  `never_scrubbed`).
- E6 needs E4 + the inside scrub (v12; was E5), E7 / E8 need E6, and X5 is gated on E6 (v12: a mug racked unrinsed never fires E8 and scores no X5: `not_rinsed`); end states read at the last frame
  (`faucet_left_on`, `racked_upright`, `left_on_the_counter`, `cap_left_open`).
- Manner fakes lose only their item: `one_slow_sweep` (M6), `scrubbed_too_hard` (C5), `lever_slammed` (M8), `slow`
  (M3); `lever_by_the_left_hand` loses C4's half and the right hand's reach items (the text names the right hand).

**Task v12 (2026-12-04)**: the ADL success line is "Mug rinsed and upside down in the dish rack";
since v1 the success items X4 / X5 / X6 let a mug racked unrinsed pass. X5 is now gated on E6 (as E8 already was): a
TIGHTENING. E6 counts after the soaped mug's inside scrub (E4, inside coverage >= 60 %) instead of after E5 (inside AND
outside >= 60 %); the outside half still scores in E5, X2 (6 of 12) and M1. Code: rubric.py e6_start / X5 gate.

**Task v14 (2026-12-04)**: a v13 run let go of the wand with its head on the caddy rim; it
tipped out, fell ~15 cm into the basin and lay there, and no item read it. New end-state item X8 (2 points, from X2 12 -> 10;
manipulation stays 45): at the last frame the wand stands in its caddy (tip down in the cup in the caddy's slanted frame,
released, still), gated on E3 (the wand was taken out, so a do-nothing run does not earn it). A tightening: the text has
always said "stands the sponge back in its caddy"; it is counted as a success item, so a dropped wand cannot pass. Fake
`wand_dropped_in_the_basin` loses X8. Rescored (measured): that run 82.56 -> 81.56 (X8 0).

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Faucet on / running / off | 15 / 10 / 3 deg | chosen | the cartridge opens over 23-25 deg (Sedal EN-35 / Genebre D35 via fixtures.py, V) |
| Stream | 4 cm radius, 3-25 cm below the outlet | chosen | the planned emitter's stream |
| Wet / rinse | 1 s / 2 s | chosen | |
| Cap open / bottle over / nozzle | 60 deg / 120 deg / 5 cm, 0-6 cm | chosen | |
| Squeeze | +8 N over the holding force, 0.3 s | chosen | holding a 0.44 kg bottle takes ~20 N summed (the grip-load band 4.5-6.2 x weight) |
| Patch distance / coverage | 10 mm / 60 % (0 at 30 %) | chosen | half the sponge's vertex spacing |
| Strokes | 10 full, 0 at 2; >= 1 cm | chosen | "short back-and-forth strokes" |
| Scrub force | 1 / 3-15 / 30 N | chosen | |
| Upside down | 150 deg | chosen | |
| Time band | 40 s full, 0 at 80 s | estimate / chosen | wash and rinse one mug 20-40 s (estimate; ~15 s per dish U; a full load 60 min, Berkholz et al. 2010 Int J Consumer Stud 34:235-242, V-cit) |
| Lever speed | 3 -> 10 rad/s | chosen | |
| Hand roles C1 / grasp C2 | 80 % -> 40 % | chosen | |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. CHOICE 1: run water / turn off = the lever by a hand (>= 15 deg / <= 3 deg), off at the end.
2. Wet = sponge under the stream 1 s while running.
3. CHOICE 3: soap = cap open, bottle over the sponge, squeezed; cap closed at the end.
4. CHOICE 2: scrubbed = side-aware patch coverage >= 60 % inside and outside; roles free, the text's split earns C1.
5. CHOICE 4: rinsed = under the stream 2 s, then tipped over the basin.
6. Upside down in the rack = on the tray, > 150 deg, released, still.
7. Strokes >= 5 back-and-forth for full manner credit.
8. Both hands return home.

## 7. Lessons and fakes

As section 4; feasibility first (source/reach.yaml through taskcheck); thresholds labelled; manner separate; 8 + 8
starts (the mug moves). 17 fakes (tests/test_rubric_wash_mug.py).

## 8. Feasibility status

pending_physics: no water or soap is simulated, so E3, E4, E6 can only be judged by geometry until the emitters land
(a benchmark-wide mechanism decision). Everything after E1 is unpassed. The sponge's scrub coverage uses
the 3D flex's vertices: whether a 7 x 5 x 3 vertex sponge reaches 60 % of the inner wall through a 70 mm opening is
untested (a real sponge folds into the mug; this one compresses as a whole): a likely change request after the first
policy, with that evidence.

### Task v2: water contact (2026-11-21; rules a / b)

- Scene: the `lever` faucet + static `spout` became one object `faucet` (e6_faucet_drain: the
  faucet emitter + a basin drain); the spout is entity `faucet_spout`, the outlet constants
  faucet.emitter.outlet, the water entity `water` (log particles). The old reading (constants spout.regions.outlet)
  raised on every log.
- New: (1) the outlet = constants faucet.emitter.outlet; (2) "spout" -> "faucet_spout" in M4's objects and C3's hand
  list, and the hands may touch `water` (hands under the stream do; precedent cereal_milk); (3) "running" = lever >= 10 deg
  AND extra/faucet_flow_mlps > 0 AND extra/faucet_dry 0; E3 needs the water touching the sponge on >= 1 frame of its
  1 s hold, E6 the water touching the mug on >= 1 of its rinse frames (any logged record, WATER_TOUCH_N). Thresholds
  unchanged. Evidence: the water rig (water on the sponge in 201 contact-frames of the
  1 s hold; 231 particles in the mug after a 3 s rinse, 0 after the tip); reach B.
- Fakes: flow / dry extras from the lever (emitter constants), water-sponge / water-mug records; new EXPLOITS
  `sponge_beside_the_water` (no water contact: E3 / E4 / E6 lost) and `rinsed_with_the_supply_dry`. Success 100,
  19/19, real null 0.00, taskcheck --qa READY. Task version 2.

- **Task v4 (2026-11-25): the caddy and the sponge turned 90 deg about z (slot along x).** Rule (a).
  - Old: slot along y, the sponge's faces looking left / right: 0 of 146 plan-time rows reach the pinch clear of the
    caddy and the counter, 5 of 5 sim picks failed.
  - New: same spot, faces looking toward / away from the person. Measured on the built turned scene
    (probe): IK 1-4 mm, hand-caddy 21-23 mm, hand-counter 47-49 mm, 6 of 24 rows OK.
  - The rubric does not read the caddy or the sponge's heading: no item changed. Not sim-validated.
- **Task v4 (2026-11-25): C6 reads a hand on the flip cap at 0.059 N.** Rule (c).
  - Old: 0.5 N (kit default). The cap's 0.004 N m hinge resists 0.12 N at the tab's edge (measured: opened at 0.07-0.19 N).
  - New: CAP_TOUCH_N = 0.5 (chosen) x 0.004 / 0.034 = 0.059 N, hand links only. Fakes `cap_flipped_lightly`,
    `cap_grazed`. Re-score of two earlier runs: 19.29 -> 21.79 (C6 2.5 -> 5).


## v7 note (2026-11-26)

The sponge is a sponge dish wand (entity `sponge` = handle, `sponge_head` = foam head; `extra/sponge_verts` = 42 points on the head). Items, points and thresholds are unchanged. Re-pointed derived references: scrub frames = a hand on the wand (handle or head) and the HEAD on the mug; E3's water contact is on the head; C1 reads hands on the wand; C5 reads the head's force on the mug (band 1 / 3-15 / 30 N unchanged; on a handle the hand force is the grip, not the press).

## v10 note (2026-12-04)

Rubric only (scene unchanged): C2 counts a palm fist on the wand handle as a grasp (kit grasped_by opposer "thumb_or_palm");
C3's allowed hand contacts include the wand's foam head `sponge_head`; C1 reads "the other hand holds the mug OR steadies it
on the counter" (code unchanged: the other hand touches the mug and not the tool). Points, thresholds and events unchanged.

## v11 note (2026-12-04)

Scene only (rubric unchanged): the mug starts on the counter strip in front of the basin at (-0.07, 0.046) yaw 30 (was
(-0.31, 0.075)); perturbation dy range +-3 mm. Items, points, thresholds and events unchanged.
