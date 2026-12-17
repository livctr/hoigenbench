# utensils_in_drawer rubric (ADL-019 "Put clean utensils away")

DRAFT v1 (2026-11-14). Implements tasks/utensils_in_drawer/rubric.py; the text is text.md.
Structure as tasks/tv_remote/source/rubric.md. 100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

**Logged:** the body links; objects `drawer` (the fixture's bar-pull handle frame), `tray` (the free cutlery tray), `fork_a`,
`spoon_a`, `fork_b`, `spoon_b`; entities the same plus `drawer_drawer` (the moving box), `drawer_mount` (carcass) and
`cup` (the static utensil cup); extra `drawer_q` (slide position, m). Constants: the slide axis, `handle_pose0`, the
tray's compartments (x / y ranges in the tray frame), its floor and height.

**Derived signals:**
- slide position q = (handle position - its closed position) . the slide axis (from the logged pose; the logged
  `drawer_q` must agree within 5 mm + 2 mm sampling, else the frame does not count);
- hand on the drawer = a hand link touching the box or the pull;
- utensil lifted = >= 3 cm over its start and touching no support (table, cup, tray, drawer, another utensil) at
  > 0.01 N; held_by = one hand's grasp (K.grasped_by with >= 1 long finger opposing the thumb: a tip pinch of a thin
  handle) & only that hand touches it & lifted;
- in compartment s = both ends of the utensil (frame origin +- 0.099 m along its length) inside s's footprint (+5 mm)
  in the tray's frame, and the frame origin (the utensil's underside) at most 2 cm above the tray floor: lying in the
  compartment, on its floor or on another utensil, not on a divider or the rim (5 cm).

**Events:**

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a wrist above the table top |
| E2 | drawer opened | q crosses 0.15 m outward, an arm link (hand or forearm) on the drawer at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it (CHOICE 1) |
| E3 / E5 / E7 / E9 | fork A / spoon A / fork B / spoon B lifted | held_by > 0 for >= 0.2 s |
| E4 / E6 / E8 / E10 | ... in the tray | after its lift: in ANY compartment, still, no hand on it, >= 0.2 s (which compartment is X2-X5's) |
| E11 | drawer closed | after E2 and the last of E4-E10: q crosses below 1 cm and stays 0.2 s, an arm link on the drawer as for E2 |
| E12 | hands home | after the last of E4-E11: both wrists within 5 cm and 30 deg of t = 0, still |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 5 | drawer opened before the utensils go in, closed after; each lifted before laid | fraction of the 13 precedence constraints (E2 < each laying; each lift < its laying; each laying < E11; E11 < E12) |
| M2 | 2 | stays seated | K.check_seated; x progress |
| M3 | 3 | person-like time | first hand onset to E12: full <= 30 s, 0 at 60 s |
| M4 | 5 | each utensil carried in one smooth movement | mean of ramp(LDLJ of the carrying wrist from the lift start to the release; full >= -6, 0 at -12) |
| M5 | 5 | physically plausible motion | K.check_plausibility with the utensils, drawer, tray and cup as objects; x progress |
| M6 | 2 | the hand reaches directly for the first utensil | wrist path / straight line from its onset (after E2) to the grasp: full <= 1.6, 0 at 2.5 |
| M7 | 3 | both hands return | E12 -> 1, else the mean of K.check_home per hand; gated on a laying event |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | each utensil carried in the hand from the cup to the tray | per utensil: (grasp holds >= 95 % of (lift, release) + support <= 1 % before its final touchdown, K.carry_touch_frac) / 2; mean |
| C2 | 5 | the drawer pulled and pushed with person-like force | peak NET hand force along the slide axis over the episode (CHOICE 4): full <= 25 N, 0 at 60 N; 0 if neither E2 nor E11 |
| C3 | 6 | only the hands touch the utensils, the drawer, the tray and the cup | K.check_allowed_contacts (hands -> those + table top; forearms -> table top, carcass top); x progress |
| C4 | 4 | closed without slamming | peak |dq/dt| in the 0.3 s before E11: full <= 0.65 m/s, 0 at 1.2 (CHOICE 5) |
| C5 | 4 | each utensil laid in, not dropped | per utensil: released with its lowest point <= 3 cm above where it rests (task v3); mean |
| C6 | 4 | no utensil falls on the table | per utensil: lifted and not touching the table from its lift on (CHOICE 3); mean |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 6 | "Open the drawer" | E2 |
| X2-X5 | 6 each | fork A / spoon A / fork B / spoon B in its own compartment | lifted, laid (its E), hands off and in ITS compartment at the end -> 1; dropped -> 0.5; another compartment -> 0 |
| X6 | 8 | "close the drawer" | E11 -> 1 (0.5 if open again at the end); gated on E2 |
| X7 | 7 | "All forks in the fork slot and spoons in the spoon slot; drawer closed" | X2-X5 all full, E11 and q <= 1 cm at the end, the tray within 3 cm of its place in the drawer; gated on a laying event |

## 4. Gating and anti-exploit

- Doing nothing: M2 / M5 / C3 x progress; M7 and X7 gated on a laying event, X6 on E2; C6 needs a lift. Real null run
  and the fake 60 s null log (the episode length; 45 s before v2) score 0.
- The drawer's state comes from the handle's pose and a hand on the drawer before each crossing
  (`drawer_without_hand`).
- A utensil counts only if lifted clear in a hand's grasp (`flicked`, `slid_out`); the compartment test needs both
  ends inside (`across_divider`); sorting is X2-X5's job: swapped compartments lose them all but keep the laying events
  (`swapped_slots`).
- Each utensil stands alone (`one_utensil` <= 65). Manner never gates (`slammed`, `yanked`, `dropped`, `fell_on_table`,
  `slow`); either hand (`left_hand` >= 90).
- AUTHORING s.14 hole 2 (force sums): C2 judges the NET hand force along the slide (CHOICE 4); a grip squeeze on the
  pull cancels (`squeezed_pull` loses nothing), a net 90 N pull loses C2 (`yanked`).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, LIFT_M | 0.2 s, 3 cm | chosen | as drink_water / tv_remote |
| MIN_FINGERS | 1 | chosen | a thin handle is commonly held in a tip / lateral pinch (catalog dinner_fork grasps: Feix 24 / 16) |
| OPEN_MIN | 0.15 m | derived | the catalog utensils are 0.198 m long: with the drawer out >= 0.15 m more than half lies in the exposed part and it slides in head first (15 cm clear under the carcass top); 0.20-0.22 m puts the pull at class D |
| CLOSED_MAX | 1 cm | chosen | shut within a finger's width |
| HAND_WIN_S | 1 s | chosen | as toys_in_lidded_bin CHOICE 1 |
| Q_AGREE | 5 mm (+2) | chosen | sampling tolerance |
| SLOT_MARGIN, RIM_MARGIN | 5 mm | chosen | contact and sampling tolerance |
| LIE_MAX | 2 cm | chosen | lying in the compartment (a utensil on another is ~5 mm up), not on a divider (5 cm) |
| CROSS_WIN_S, PUSH_FRAC, SWEEP_STILL | 0.1 s, 50 %, 2 cm/s | chosen | CHOICE 1 below |
| HALF_LEN | 0.099 m | derived | catalog parts (handle end -0.099, head end +0.099) |
| DROP_M, DROP_FACTOR | 3 cm, 0.5 | chosen | as toys_in_lidded_bin CHOICE 2 |
| TIME_FULL / ZERO | 30 / 60 s | chosen | an estimate of a person's ~15 s (open ~2 s, four utensils ~2.5 s each, close ~1.5 s); 2x / 4x |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's defaults |
| HELD_FRAC, SUPPORT_FRAC | 95 %, 1 % | chosen | as the template |
| PULL_FULL / ZERO | 25 / 60 N | chosen | the slide needs 6 N to start (Jain et al. 2010, the drawer fixture); ADA 309.4's 22.2 N operating ceiling as the scale |
| CLOSE_V_FULL / ZERO | 0.65 / 1.2 m/s | derived / chosen | CHOICE 5: Jain et al. 2010 drawer speed 0.14 +- 0.068 m/s (an average over the stroke) -> mean + 3 SD = 0.344 m/s x 1.875 (peak / mean of a minimum-jerk stroke) = 0.65 m/s peak; 1.2 chosen (as file_bill) |
| TRAY_MOVE_M | 3 cm | chosen | the tray stays in place in the drawer |
| PATH_FULL / ZERO | 1.6 / 2.5 | chosen | as tv_remote M6 |

## 6. Assumptions from ambiguous text

text.md "Ambiguities and readings": (1) either hand; (2) "open" = >= 0.15 m by the person; (3) sorted = lifted in a
grasp, lying along its own compartment (both ends in it), several per compartment allowed; (4) laid, not dropped; (5)
"close" = within 1 cm at the end, by a hand, peak <= 0.65 m/s (CHOICE 5); (6) nothing falls on the table, the tray stays; (7) the t = 0
wrist pose.

## 7. Lessons applied, and the fakes

- Required contacts reach-checked first (source/feasibility.md); the drawer's pull is held overhand, palm down.
- The tray is a free body riding in the drawer (no change to the drawer fixture), so "in the drawer" is measured relative to
  the moving pull.
- Fakes (tasks/utensils_in_drawer/fakes.py): the tray and the laid utensils ride with the drawer in the fake as in the
  simulator.

## 8. Feasibility status

No policy has run this task; every item is unpassed (source/feasibility.md).

## 9. Choices made at authoring time (lessons from earlier tasks, 2026-11-14)

- **CHOICE 1 (as toys_in_lidded_bin CHOICE 5 / microwave_leftovers CHOICE 5 / cans_in_pantry CHOICE 2).** The drawer's
  crossings need a hand OR forearm link on it at the crossing (+-0.1 s) or on >= 50 % of the sweep that led to it
  (the frames since the drawer last moved slower than 2 cm/s, at most 3 s): pushing a drawer shut with the forearm or
  hip-like nudges of the arm are manner (C3), and a 0.1 s tap before the sweep does not count.
- **CHOICE 2 (as cans_in_pantry CHOICE 1).** The release (C5, the "dropped" half, C1's held share, M4's carry end) =
  the end of the lifting hand's grasp before the utensil's first touchdown after the last held frame (a fingertip
  tap after the landing does not move it).
- Layout: the first check put the pull of the drawn-out drawer at class D for a palm-facing hook (shortfall 13-19
  cm) and at D by 8 mm for a palm-down hook at mid-height of a 0.16 m unit; the unit is 0.20 m tall with the pull at
  0.87 m and its front 28 cm onto the table (source/feasibility.md).


## Changes (2026-11-14)

- **CHOICE 3 (change rule (a): unpassable as written).** *Old:* C6 per utensil = lifted and never touching the table
  at any frame. *New:* the table contacts count from the utensil's lift (its EV_LIFT frame) on. *Evidence:* with the
  scene's rest log (21:22) both forks touch the table entity at rest (their tines through the cup's 8 mm floor within the
  contact margin), so the synthetic success scored C6 2/4 ("fork_a / fork_b: fell on the table") and no run could pass
  it; after the change the success scores C6 4/4. A utensil dropped on the table after it was lifted still loses it
  (fake `dropped_on_table` if present; the drop items C5 are unchanged).
- **Starts (AUTHORING s.14 hole 6; an open issue).** The forks lean marginally on the cup's rim: from the rigidly
  moved rack group they slid 23-35 mm at reset on s1, s6-s8, h1, h2, h8. perturbation.yaml `settled` now holds the
  utensils' pre-settled poses for those starts (a settle script: the moved
  group built, settled 1 s + 4 s (h1: 9 s) by the simulator, the final poses written as scene items; nothing scripted,
  the start is a physical rest state); perturb.py applies them. The other starts moved < 1 mm and keep the moved poses.
- **Reach (2026-11-14):** the drawn-out pull's class D (bar_open_R / _L) is
  accepted as a reach-model artefact on the evidence of the handle grasp family opening the same drawer fixture's bar
  20/20 on fresh held-out seeds 121-140 (39/40 on 101-140, left hand 10/10);
  see feasibility.md.

## Changes (2026-11-14)

- **CHOICE 4 (change rule (c) / AUTHORING s.14 hole 2).** *Old:* C2 = ramp(peak SUMMED
  hand-force magnitude on the drawer; full <= 25 N, 0 at 60 N). A grip squeeze on the bar pull counted as push / pull
  force: a probe added an opposing pair with the net force unchanged and read 18 / 28 / 48 N for 5 / 10 / 20 N
  (C2 5 / 4.5 / 1.7), and the simulated bar wrap squeezes far harder (100-250 N on a knob, measured), so C2 was ~0 for any
  real run. *New:* C2 = ramp(peak over frames of |net hand force . slide axis|; the same 25 / 60 N band), where the net
  force is the sum over hand-drawer contact records of force x normal oriented into the drawer (load_plate_dishwasher's
  helper). Only normal forces are logged, so friction along the slide is not in it (a limitation of the log). *Evidence
  / tests:* fakes `squeezed_pull` (the success + an opposing 20 N pair on every hand-drawer frame: loses nothing) and
  `yanked` (now a net 90 N along the slide: loses C2 5/5); the success log carries a net 8 N pull (the slide needs 6 N to
  start, Jain et al. 2010). No stored runs to re-score (no policy has run this task).

## Changes (2026-11-15)

- **CHOICE 5 (change rule (c): unsourced threshold excluding normal behaviour).** *Old:* C4 =
  ramp(peak |dq/dt| in the 0.3 s before E11; full <= 0.35 m/s, 0 at 0.8 m/s), where 0.35 m/s is Jain et al. 2010's
  drawer speed (0.14 +- 0.068 m/s) at mean + 3 SD: an AVERAGE over the stroke, compared with a PEAK. *New:* full <= 0.65
  m/s (derived: 0.344 m/s x 1.875, the peak / mean speed ratio of a minimum-jerk stroke), 0 at 1.2 m/s (chosen); the
  same band as file_bill C4. *Evidence* (a probe: the success fake closed at a
  given average speed over the 0.18 m stroke): mean 0.14 m/s: C4 4.00 before and after; mean + 2 SD (0.276 m/s, peak
  0.52): 2.52 -> 4.00; mean + 3 SD (0.344 m/s, peak 0.64): 1.40 -> 4.00 (v_max / v_avg = 1.87 in the fake, as derived);
  the `slammed` fake (0.18 m in 0.25 s, peak 1.32 m/s) still loses C4 4/4. *Tests:* tests/test_rubric_utensils_in_drawer.py
  (exploit expectations unchanged; `slammed` keeps lost_only C4 4.0). No stored runs to re-score (no policy has run
  this task).

### CHOICE UD-Q1 (2026-11-16; the rebound note, AUTHORING 14 window rule)

C4 judged the closing speed only in the 0.3 s before the FINAL entry into the closed band. A drawer slammed shut that
rebounds out of the band and is then closed gently was judged by the gentle close alone. The window now opens 0.3 s
before the FIRST entry into the band since the drawer was last >= 5 cm from closed (chosen: 5 x the band; `slam_lo` in
rubric.py). If the drawer was never that far open before the event, the window is the old one. Probe (the success fake with the rubric's state rewritten to a slam at 1.5 x the zero-credit speed, a
rebound to 2 x the band within 0.1 s, and the original gentle entry 0.8 s later): C4 4.00 -> 0.00 (total 99.86 -> 95.86); the success fake is
unchanged. No fakes.py entry (the probe rewrites the state function, not the log). `--qa --no-sim` READY.

### Task v3: drops measured from the lowest point (2026-11-29; change rule (c), cited-source mismatch)

*Old:* C5 / X2-X5 "dropped" = the utensil's frame ORIGIN height at the release minus at rest > 3 cm. A spoon laid head
first and still pinched when its bowl touched the floor (the text's own manner) scored "let go 3.1 cm above" once
pitched > ~12 deg (a run: bowl on the floor at 0.3 N, thumb 9.4 N still on it). The cited source
(toys_in_lidded_bin CHOICE 2) measures the toy's BASE, i.e. its lowest point. *New:* drop_m = the utensil's lowest point
(catalog parts: box / ellipsoid extremes, `lowest_z` in rubric.py) at the release minus the same at rest; DROP_M 3 cm and
DROP_FACTOR unchanged. An air release is still measured from its lowest point: fake `dropped` (6 cm) still loses C5 1.0
+ X3 3.0. Rescored: an earlier run 55.01 -> 59.01, three others +4.00 each; official reference re-run 59.01. v3, taskcheck READY.
