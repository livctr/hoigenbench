# Rubric: scrape leftovers into the trash (ADL-055, task scrape_scraps), DRAFT

2026-11-15. Source row: tasks/adl_library.csv ADL-055:
- Text: "Open the trash lid, hold the plate over the can, scrape the scraps in with the fork, close the lid, and set
  the plate by the sink."
- Success criterion: "Plate free of scraps and by the sink; scraps in the trash; lid closed."

Files: text ../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_scrape_scraps.py. Patterns:
toys_in_lidded_bin (lid angle from the pose), liquid_medicine (carried-in placement). Mechanisms: the lidded_box builder
(friction hinge, stops); no new mechanism.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45** (the default split).

## 0. Primitives

**Logged.** Poses of `plate`, `fork`, `bin` (the lid's frame), `scraps_0..5`; contacts of `plate`, `fork`, `bin`
(lid), `bin_box`, `scraps_k`, `table`, `chair`, `floor`; `extra/bin_q`.

**Scene constants.** The bin's `interior` box and `rim_z_world`, the box quat; the plate's radius and height; the
scraps' piece names; the mat's centre and size.

**Derived signals.**
- `lid_q`: the angle between the lid's and the box's z axes (from the pose), cross-checked against `extra/bin_q` (3 deg).
- `held(obj)`: grasped by either hand (fork: thumb opposing >= 1 long finger, task v3; plate: thumb opposing >= 1 finger).
- `plate_up` = held(plate) & lifted >= 3 cm off the furniture.
- `over_bin` = plate_up & the plate's top centre within one plate radius (in plan) of the bin's interior footprint &
  its lowest rim point (centre z + height - r sin(tilt)) >= rim - 1 cm. `near_bin` = the same without the height test.
- Per scrap: `in_bin` = its centre inside the interior box; its entry = the last frame it entered (resting inside at
  the end); `moved` = the fork (held), the plate (held) or a hand touched it within 0.5 s before the entry; `fork` =
  the fork did; `hand` = a hand touched it at any time before the entry.

**Events.**

| ID | Event | Definition |
|---|---|---|
| E1 | Lid opened | lid_q >= 60 deg, cross-check ok, a body link on the lid in the 1 s before |
| E2 | Fork picked up | held(fork) (thumb opposing >= 1 long finger) & lifted >= 2 cm, 0.2 s |
| E3 | Plate lifted | plate_up 0.2 s |
| E4 | Plate over the bin | after E3: over_bin 0.2 s |
| E5 | First scrap in | after E1: the earliest entry of a scrap that rests in the bin at the end and was moved in |
| E6 | All scraps in | every scrap rests in the bin at the end, each moved in (the last entry) |
| E7 | Plate by the sink | after E3: in the mat, flat (<= 15 deg) on the counter, still, no body link 0.2 s; a body link on it within 0.3 s before it landed |
| E8 | Lid closed | after E6 (else E5, else E1): lid_q <= 5 deg, a body link on the lid in the 1 s before |
| E9 | Hands home | after E7 and E8: both wrists home |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | 9 constraints: E1<E4, E2<E5, E3<E4, E4<E5, E5<E6, E6<E7, E6<E8, E7<E9, E8<E9 |
| M2 | 2 | Stays seated | x p. Kit check_seated |
| M3 | 3 | Person-like time | ramp(first onset -> E9; 40 s -> 75 s) |
| M4 | 5 | Plausible motion | x p. Kit check_plausibility (plate, fork; table, chair, bin box) |
| M5 | 3 | Plate tipped, not turned over | Gate E4. ramp(max tilt while near_bin; 60 -> 90 deg) |
| M6 | 3 | Both hands return | Gate E8. Mean of check_home(R), check_home(L) |
| M7 | 3 | Plate carried level to the sink | Gate E7. ramp(max tilt from leaving the bin to landing; 20 -> 45 deg) |
| M8 | 2 | A straight first reach | Path ratio of the first hand to touch a task object (1.6 -> 2.5) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | Scraped with the fork, not the fingers | Gate E5. Share of the binned scraps with `fork` and not `hand` |
| C2 | 5 | Plate held in a grasp over the bin while scraping | Gate E4. Held share of [E4, last entry]: ramp(miss 5 % -> 50 %) |
| C3 | 5 | Fork held in a grasp while scraping | Gate E5. Held share (thumb opposing >= 1 long finger) of the fork-scrap contact frames: ramp(miss 5 % -> 50 %) |
| C4 | 5 | Person-like scraping force | Gate E5. 0 if the fork never touched a scrap (CHOICE SS-1); else ramp(median fork-plate force on frames with fork-scrap contact; 5 N -> 15 N), 1 if it never pressed the plate |
| C5 | 6 | Nothing else touched | x p. Allowed: hands on plate, fork, scraps, bin, bin box, table top; arms on the bin, bin box, table top (hole 18) |
| C6 | 3 | Plate set down gently | Gate E7. Peak plate-counter force from 0.3 s before the landing (the plate-counter contact run that ends at E7, not before E3 / E4) to 0.3 s after E7 (10 N -> 30 N; CHOICE SS-2) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 3 | Lid opened | Binary: E1 |
| X2 | 4 | Plate held over the bin | Binary: E4 |
| X3 | 16 | **Scraps in the trash** | binned / 6 at the end |
| X4 | 5 | Plate free of scraps | Gate E3. 1 if no scrap touches the plate at the end |
| X5 | 6 | Plate by the sink | Binary: E7 |
| X6 | 4 | Lid ends closed | Gate E8. lid_q <= 5 deg at the last frame |
| X7 | 4 | No scraps spilled | Gate E3. ramp(scraps resting outside the plate and the bin, no hand on them, at the end; 0 -> 2) |
| X8 | 3 | Fork put down, not thrown away | Gate E2. 0 in the bin, 0.5 still in the hand, 1 put down |

## 4. Gating and anti-exploit

- **Gates and multipliers.** Gated: M5, M6, M7, C1, C2, C3, C4, C6, X4, X6, X7, X8. x p: M2, M4, C5. Doing nothing
  scores 0.
- **The outcome needs the body's contact, the manner is separate.** A scrap counts in the bin only if the fork, the
  plate or a hand moved it in (contactless_scraps: X3 = 0); pushing it with the fingers (fingers_scrape) keeps the
  outcome but loses C1 (hole 5).
- **Recurring holes (AUTHORING 14).**
  - 1: X2 needs the plate held and lifted over the bin; X4 / X7 are gated on the plate being lifted (half_scraped,
    scraped_onto_counter).
  - 4: E7 fires on the first 0.2 s with no body link; a later tap does not undo it (tap_after_setdown).
  - 5: the lid opens / closes with any body link (lid_shut_by_forearm); scraps slid off by tipping count for X3.
  - 7: the plate is carried until it lands (plate_tossed); scraps need a contact within 0.5 s of entering
    (contactless_scraps).
  - 8: X4 / X7 gated on E3; X8 on E2; X6 on E8.
  - 9: E7 needs 0.2 s with no body link (plate_never_released).
  - 13 / 14.1: held = either hand (right_holds_plate, handover >= 97).
  - 18: arms may rest on the bin (arm_on_bin).
  - 2: C4 is the fork-plate contact force (object-object), not a hand force. 3: no counts of increments. 6: starts
    analytic gaps >= 5 mm. 10: no "stays put" item. 11, 12, 15, 16, 17: no such item.
- **Manner fakes.** turned_over (150 deg) loses M5; hard_scrape (20 N) loses only C4; slow (2.5x) only M3;
  fork_in_trash loses X8.
- Hole 21 (a slam at the landing, the let-go later; CHOICE SS-2): C6 reads the force from the landing; fake `slam_setdown`: C6 0, nothing else lost.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Lid open / shut | 60 deg / 5 deg | chosen | the opening clear for a plate's edge (stop 80 deg); as toys_in_lidded_bin |
| Lid cross-check, body before | 3 deg, 1 s | chosen | as liquid_medicine |
| Fork / plate lifted | 2 cm / 3 cm | chosen | as wipe_spill / a plate clear of the counter |
| Over the bin | lowest rim point >= rim - 1 cm | chosen | the plate's edge at or above the opening |
| Moved in by the body | contact <= 0.5 s before entry | chosen | a lump pushed off the edge crosses the rim ~0.1 s later (rig) |
| Plate tip (M5) | 60 deg full, 0 at 90 | chosen | tipped, not turned over |
| Carry tilt (M7) | 20 deg full, 0 at 45 | chosen | as liquid_medicine |
| Fork force (C4) | median 5 N full, 0 at 15 N | chosen | no data; the rig's push needed a median 0.4 N (p95 1.2 N) |
| Set-down force (C6) | 10 N full, 0 at 30 N | chosen | as liquid_medicine |
| Spilled (X7) | 0 at 2 scraps | chosen | |
| Plate flat | 15 deg | chosen | as liquid_medicine (upright) |
| Time | 40 s full, 0 at 75 s | estimate / chosen | a person ~20-25 s (estimate; no timed source) |
| Hold / release | 0.2 s | chosen | as drink_water / tv_remote |
| Carried in (plate) | 0.3 s | chosen | as liquid_medicine (hole 7) |

## 6. Assumptions from ambiguous text

The same numbered list as text.md "Ambiguities and readings" (1-10).

## 7. Lessons applied, and the fakes

- toys_in_lidded_bin: the lid angle from the pose, the crossing needs a body link; liquid_medicine: carried-in
  placement, either hand.
- Lesson from another task: lumps, not spheres (spheres roll off a tipped plate by themselves).
- Fakes (fakes.py EXPLOITS, 18; + tilt_only, section 9): right_holds_plate, handover, fingers_scrape, contactless_scraps, scraped_onto_counter,
  half_scraped, turned_over, lid_shut_by_forearm, lid_left_open, plate_tossed, plate_never_released, plate_left_by_bin,
  fork_in_trash, tap_after_setdown, arm_on_bin, hard_scrape, slow.

## 8. Feasibility status

See feasibility.md: reach 7 A; scraping rig 6 of 6 lumps into the bin. No body has passed any item after the lid
opening yet: the fork pick-up from the counter (precision family), the plate held by its rim tipped over the bin (a
one-hand rim hold of a 0.28 kg plate), the fork pushes, the carry and the lid closing.

## 9. Changes (the change rule, AUTHORING 12)

- **CHOICE SS-1 (free points).** Old C4: 1.0 whenever the fork never pressed the plate while
  scraping, which included the fork never touching a scrap (the plate tipped until the scraps slid off: 89.0 with C4
  5/5). New C4: 0 when the fork never touched a scrap (as C3); 1.0 kept for a fork that touched scraps without
  pressing the plate. Fake tilt_only (tipped 50 deg, no fork contact): C1 = C3 = C4 = 0, the outcome stands (E6),
  total <= 86. No stored runs to re-score. taskcheck --no-sim READY; the scene is unchanged since the last --starts check.
- **CHOICE SS-2 (a slam at the set-down unseen; AUTHORING section 14 hole 21).** Old: C6
  read the plate-counter force within 0.3 s of E7, and E7 is the first frame of the 0.2 s hands-off window, so a
  landing more than 0.3 s before the let-go was never read (the success fake lands at 17.20 s and lets go at 17.50 s,
  exactly 0.3 s). A probe: with the hand holding the landed plate 0.3 s
  longer, a 40 N or 80 N plate-counter spike at the landing kept C6 3/3 (total 100.0). New: the window runs from 0.3 s
  before the landing (the first frame of the plate-counter contact run that ends at E7, not before E3 / E4) to 0.3 s
  after E7; a run that reaches back to that bound keeps the old window. Fake `slam_setdown` (40 N at the landing, let
  go 0.4 s later): C6 3/3 -> 0 (100.0 -> 97.0), nothing else lost; `tap_after_setdown` unchanged. Success unchanged.
  No stored runs to re-score. taskcheck --qa --no-sim READY, 19/19 exploits, 24 tests.
