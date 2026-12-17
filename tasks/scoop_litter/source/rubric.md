# Rubric: scoop the litter box (ADL-091, task scoop_litter), task v2 (v2 changes 1-6, 2026-11-22)

2026-11-14. Source row: tasks/adl_library.csv ADL-091 ("Lift the hood flap, sift clumps out with the
scoop, drop them into a bag, tie the bag, and hang the scoop back up." Success: "Clumps removed and bagged; bag tied;
scoop on its hook."). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_scoop_litter.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. Task v2 scene (built): the e6 litter bed (1155 loose 6 mm
grains), the k9 lip bag lining a bag-holder rack (v2 changes 1, 4), the lipped spring bag clip (v2 changes 2, 6); the box
with its flap, the clumps, the scoop and its mat as before. Item weights unchanged since v1.

## 0. Primitives

**Logged**: link poses; objects `clump1..3`, `scoop`, `waste_bag`, `clip`; entities `litter_box`, `litter_box_part` (the
flap), `scoop_mat`, `bag_rack`, `waste_bag`, `clip`, `clip_part`, `litter`; `extra/litter_box_q` (flap, rad),
`extra/clip_q` (jaw angle, rad), `particles`, `extra/waste_bag_verts` (605 vertices, k8_lip_bag order).

**Derived**: the scoop's bowl box (from its parts, scoop frame); a clump "in the scoop" = its centre inside it;
`scooped` = a clump in the held scoop lifted >= 3 cm over the floor; grains in the scoop = particles in the bowl box;
"in the bag" = the clump centre's winding number about the closed bag surface (both panels below the front rim, the
mouth capped) > 0.5 in magnitude (v2 change 3), and not in the scoop's bowl (CHOICE SL-Q1); "clipped closed" =
chip_bag_clip's clamp with both panels between the jaws, every clump below the jaw line, no hand on bag or clip (v2 changes 2,
6); "open" = the bag's drop-column area >= max(50 % of the start's, 20 cm2) (v2 change 5).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | A hand up | a wrist above the table top |
| E2 | Flap lifted | the flap reaches >= 45 deg (either way) with a hand on it within 0.5 s |
| E3 | Scoop taken | the scoop held, off its mat |
| E4 | Clump scooped | after E3: `scooped` |
| E5 | Sifted | after E4: with a clump in the held scoop, >= 80 % of the grains in its bowl drain within 2 s (CHOICE 2) |
| E6 | Clumps in the bag | after E4: all three inside the bag |
| E7 | Bag tied | after E6: the gathered neck clipped closed (>= 4 film vertices between the jaws incl. >= 1 front-panel-only and >= 1 back-panel-only, jaw-film >= 1 N, jaw < 0.23 rad), every clump below the jaw line, no hand on the bag or the clip, 1 s (v2 changes 2, 6) |
| E8 | Scoop back | after E4: on its mat, released, 0.2 s |
| E9 | Hands home | after E7 and E8 |

## 1-3. Items

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 5 | order | fraction of 9 constraints |
| M2 | 2 | seated | x p |
| M3 | 3 | person-like time | ramp(R onset -> E9; 60 -> 120 s) |
| M4 | 5 | plausible | x p. kit plausibility |
| M5 | 2 | reach to the scoop | kit path ratio -> E3 |
| M6 | 3 | "shakes the scoop gently" | Gate E4. ramp(side-to-side reversals >= 1 cm with a clump in the scoop over the litter; 3 -> 0) |
| M7 | 3 | hands home | Gate E8. binary E9 |
| M8 | 2 | no flinging | Gate E3. ramp(peak scoop speed while held; 1.0 -> 2.5 m/s) |
| C1 | 6 | the scoop by its handle | ramp(share of hand contacts on the handle; 90 % -> 50 %) |
| C2 | 5 | the bag open while clumps go in | ramp(share of the tip-in frames (a clump in the scoop that is in the bag within 1 s; sampled every 0.1 s) with the bag open; 70 % -> 30 %) (v2 change 5) |
| C3 | 6 | only the hands touch the table things | x p |
| C4 | 4 | the flap lifted by a hand | binary E2 |
| C5 | 4 | clumps not crushed | Gate E4. ramp(peak scoop-clump force; 10 -> 25 N) |
| C6 | 5 | little litter spilled | Gate E4. ramp(share outside the box at the end; 5 % -> 20 %) |
| X1 | 3 | flap lifted | binary E2 |
| X2 | 3 | scoop taken | binary E3 |
| X3 | 10 | **success**: clumps removed | Gate E4. fraction of clumps out of the box at the end that were carried in the scoop (CHOICE SL-1) |
| X4 | 10 | **success**: clumps bagged | fraction in the bag at the end, each carried in the scoop (CHOICE SL-1; was: any clump once E4 fired) |
| X5 | 8 | **success**: bag closed | at the end E7's mask (clipped closed, both panels, clumps below, no hand), and E6 |
| X6 | 6 | **success**: scoop back in its place | Gate E3. on its mat, released, at the end |
| X7 | 5 | sifted | binary E5 |

## 4. Gating and anti-exploit

Do-nothing 0 (hygiene x p; X3 / X6 gated: the clumps start in the box and the scoop on its mat). The flap's logged angle
counts only with a hand on it (fake `flap_opens_by_itself`); bagging and removal count only for clumps carried in the
scoop, clump by clump (fakes `clumps_carried_in_fingers`, `two_clumps_by_fingers`; CHOICE SL-1); a sift needs the grains to drain while a clump stays (fake `never_sifted`); end states
at the last frame (`clumps_dumped_beside`, `bag_left_on_rack_open`, `scoop_left_out`). In the bag means inside its
surface (`tipped_onto_rack_arm`, `tipped_onto_flat_bag`: v2 changes 3 / 4); the closure needs both panels clamped
(`clip_on_open_rim`: v2 change 6) and the clip on the neck (`clip_left_on_table`). Manner fakes lose only their item:
`no_shaking` (M6), `clumps_crushed` (C5), `litter_spilled` (C6), `slow` (M3), `pour_into_collapsed_bag` (C2: v2 change 5).

## 5. Thresholds

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Flap | 45 deg | chosen | |
| Scooped lift | 3 cm | chosen | as drink_water E4 |
| Sift | 80 % of the grains in 2 s | chosen | |
| Shakes | 3 full | chosen | "gently shaken" |
| Clipped closed | >= 4 vertices between the jaws (N_IN), jaw-film >= 1 N (F_GRIP), jaw < 0.23 rad (Q_PASS), 1 s, no hand | chosen / derived / derived | chip_bag_clip's clamp rule (F_GRIP: holds the empty bag twice over; Q_PASS: 8 mm gap 35 mm from the pivot, above the lipped clip's 3.925 deg stop) |
| Both panels | >= 1 front-only and >= 1 back-only vertex between the jaws (seam vertices count for neither) | chosen | v2 change 6: excludes a clip on one wall |
| Hand off the film | 0.01 N | derived | chip_bag_clip (hand on the film) |
| In the bag | winding number > 0.5 | derived | v2 change 3 (generalized winding number of a closed surface, Van Oosterom & Strackee 1983) |
| Bag open | drop-column area >= max(0.5 x A0, 20 cm2), columns inside at 3 and 6 cm under the front rim; A0 = the start's (54 cm2 on the official start) | chosen / derived (20 cm2 ~ two clump cross-sections) | v2 change 5 |
| Spill | 5 % -> 20 % | chosen | |
| Clump force | 10 -> 25 N | chosen | clumps break (drop-tested at 0.3-1.2 m, US 9,185,878, V) |
| Scoop speed | 1.0 -> 2.5 m/s | chosen | |
| Handle / open shares | 90 % / 70 % | chosen | |
| Time band | 60 s full, 0 at 120 s | estimate / chosen | no timed study found |

## 6. Assumptions (= text.md readings 1-8)

Flap by a hand either way; CHOICE 2 sift = drain with a clump kept; v2 change 3 in the bag = inside its closed surface
(winding), carried there in the scoop; tied = the gathered neck clipped closed by the bag clip (v2 changes 2, 6);
removed = none left in the box; the scoop back on its mat (for the hook); spill <= 5 %; the bag stands open on its rack
(v2 change 4) and C2 asks that it be open, not held (v2 change 5); roles (left flap, right scoop) are manner.

## 7-8. Lessons, fakes, feasibility

Reach first (all A / B after moving the scoop and changing the grips); events gated; 8 + 8 starts (the three clumps
move independently). Task v2 fakes: nothing grafted: the BUILT rest log (rack bag, 1155 grains, clip), the bag's
closed / collapsed shapes taken from physics runs on the same mesh (source/fake_frames.npz: rig 13's x2 clipped neck,
rig 9's p3b collapsed bag); 19 fakes. Rigs: feasibility.md "Rig" sections (1 ... 13).

## 9. Changes after review (numbered CHOICEs)

- **CHOICE SL-1 (2026-11-15; a fix on a registered L0 task; moderate, AUTHORING 14 hole 23).**
  - Old: E6 (all clumps in the bag), X3 (removed) and X4 (bagged) counted every clump once E4 had fired for ANY clump.
    One clump scooped and the other two carried to the bag in the fingers therefore scored like the success, against
    text reading 3 ("the clumps must be carried in the scoop").
  - New: each clump counts for E6, X3 and X4 only from the first frame it sat in the bowl of the held scoop lifted
    >= 3 cm above the litter (E4's `scooped` rule, per clump; rubric.py by_scoop()).
  - Evidence (fakes, before -> after): `two_clumps_by_fingers` 98.04 -> 64.49 (X3 10 -> 3.33, X4 10 -> 3.33, X5 8 -> 0
    since E6 no longer fires); success 98.04 and `clumps_carried_in_fingers` 29.60 unchanged.
    Stored body runs: none (pending_physics).

### CHOICE SL-Q1 (2026-11-16; AUTHORING 14 hole 22; L0 task)

- Old: "in the bag" (CHOICE 3) did not exclude the scoop: lowering the scoop with the three clumps into the bag's mouth
  made E6 ("clumps in the bag") fire with the clumps still in the scoop; brought out again and put back on the mat with
  them, the bag tied, it scored E6, E7, E9 and X5.
- New: a clump inside the scoop's bowl (the rubric's `clump_in_scoop`) is never in the bag (E6, X4, the drop windows).
- Fake `dipped_never_tipped` (the scoop lowered into the bag's mouth and out again, never tipped, the clumps back on the
  mat in it): 84.83 -> 61.78 (E6 / E7 / E9 no longer fire; X5 8 -> 0; X3 stays: the clumps are out of the box). Success
  and the other fakes unchanged.

### Task v2 changes 1-6 (2026-11-22)

- **Change 1 (scene).** The planned a4_bag envelope -> the k8_lip_bag (same 229 x 330 mm 4 g film, the
  back panel 3 cm past the front edge): a flat envelope of this film cannot be opened by any pad (no film-film contact,
  hand adhesion barred). Built in task.yaml (waste_bag); rubric: regions rim / front / back / lip.
- **Change 4 (scene + text).** The bag stands open on a bag-holder rack (rim over two arms; start =
  an offline settle loaded as vertex qpos, no pin): one hand cannot hold this film bag open (about 45 pour runs in six
  rigs). text.md adaptation 5. Fakes `bag_left_on_rack_open` (no E7 / X5 0), `tipped_onto_rack_arm` (X4 0).
- **Change 3 (in the bag; hole fix, stricter).** Old (CHOICE 3): inside the bag vertices' bounding
  box shrunk 1 cm, below the rim's mean height: a clump lying ON a flat or collapsed bag counted. New: the clump centre's
  generalized winding number about the bag surface (both panels below the front rim's row, the lip left out, closed by
  a fan cap over the mouth loop) > 0.5 (inbag_wn.BagWN, copied into rubric.py). Fake `tipped_onto_flat_bag` (the
  clumps on top of the collapsed bag): X4 0, no E6 (the bounding box read them inside).
- **Change 2 (tie -> bag clip; rigged in feasibility.md rigs 11-13) + change 6 (both panels;
  hole fix, stricter).** Old E7 / X5: the rim within 2.5 cm of its centre (GATHER_R) for 1 s, no hand on the bag: a
  released bunched neck passed, which is not a tie. New: the clip clamped by chip_bag_clip's clamp rule (>= N_IN 4 film
  vertices between the jaws, jaw-film >= 1 N, jaw angle < Q_PASS 0.23 rad: well above the lipped clip's 3.925 deg stop)
  AND both panels between the jaws (>= 1 front-panel-only and >= 1 back-panel-only vertex; the seams' shared vertices
  count for neither: a seam vertex belongs to both panels and would let one wall pass) AND every clump on the
  bag-bottom side of the jaw line (its nearest bag vertex's rest y below the lowest rest y between the jaws) AND no body
  link on the bag or the clip and no hand on the film (as chip_bag_clip, 0.01 N), held 1 s after E6; X5 = that at the end.
  GATHER_R dropped. Evidence (feasibility.md "Rig 13", re-runs identical): x2 25 vertices (8 front-only /
  17 back-only) at 2.77 N, hands off 1.55 s, clumps below; rig 12's one-vertex clamp fails N_IN; the fake `clip_on_open_rim`
  (the clip on the back rim edge of the open bag: 9 back-only vertices, 0 front) fails only the both-panels test.
- **Change 5 (C2; rule (a)/(b), follows from change 4).** Old: a hand on the bag on >= 70 % of the
  tip-in frames (0 for every correct rack run). New: the bag OPEN on those frames: drop-column area (1 cm columns over
  the bag's xy box whose vertical line is inside the bag surface at every depth, inbag_wn.drop_target) >= max(OPEN_FRAC
  0.5 x A0, OPEN_MIN 20 cm2), A0 = that area at t = 0; sampled every 0.1 s; ramp 70 % -> 30 % unchanged. **Implementation
  note:** the depths are 3 and 6 cm under the front rim's median height, not the proposed 3 / 8 / 13 cm: the rack pocket
  is ~8 cm deep (front rim median z 0.831, bag bottom 0.751 on the official start), so 8 and 13 cm lie at or under the
  rack base and A0 would be 0 (OPEN_MIN would then fail every run). With 3 / 6 cm: A0 = 53-54 cm2 (official start);
  rig 9's q3 three single-clump pours keep 53-70 cm2 in the 1 s before each entry (>= 27 cm2: full C2); rig 9's p3b
  collapsed end reads 0. Fake `pour_into_collapsed_bag`: loses only C2.
- **Fakes rewired.** rest() = the built rest log (no graft of the planned envelope bag and 300 grains); the sift
  takes the real grains nearest each clump; the closure blends the rack-lined start into rig 13's x2 clipped-neck frame
  with the clip at x2's pose. Success 98.04 (unchanged); 19 fakes. Stored body runs on this scene: none (nothing
  re-scored).
- **Proposed change 7 (E7 also needs the mouth closed; OPEN).** 2026-11-23: accepted in principle, not implemented
  as worded (the rim-to-top-band distance is not a robust opening test). Task v2 is unchanged. To be decided before an L3 claim.
