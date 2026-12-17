# Rubric: replace the toilet paper roll (ADL-006, task replace_tp_roll), DRAFT

2026-11-15. Source row: tasks/adl_library.csv ADL-006 ("Squeeze the spindle to release it from the
holder, slide off the empty tube, slide on the new roll so the paper feeds over the top, and snap the spindle back into
place." Success: "New roll mounted with paper hanging over the front; empty tube removed."); triage: seated relocation.
Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_replace_tp_roll.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `holder_spindle` (origin at the spindle's centre, z along it:
fixed tip at -z, plunger at +z), `holder_tube` (the empty core) and `roll` (origin at their centres, z = their axes);
contacts (entities `holder` (plate + arms), `holder_spindle` (spindle + plunger), `holder_tube`, `roll`, `table`,
`chair`, `floor`, body); `extra/holder_plunger_q` (reported only).

**Derived signals**: *seated* = the spindle within 10 deg of the holder's axis, its centre within 3 mm axially and 3.5 mm
radially of its seat; *out* = its centre >= 30 mm from the seat; *on(obj)* = the spindle's centre inside obj's core hole
(radially <= its inner radius + 1 mm, axially <= half its length, axes within 30 deg); *over* = the roll's unwind axis
within 45 deg of the holder's over-the-front axis (constants: a12_tp.py).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Spindle released | out, a body link on the spindle / core / roll between its last seated frame and the first out frame |
| E2 | Old tube off | after E1: not on(core) for 0.5 s, a body link on the core or the spindle since E1 |
| E3 | New roll on | after E2: on(roll) and not on(core) for 0.5 s, a body link on the roll since E2 |
| E4 | Spindle back | after E3: seated, on(roll), not on(core), for 0.5 s |
| E5 | Hands off | after E4: no body link on the spindle or the roll for 0.5 s, still mounted |
| E6 | Hands home | after E5: both wrists home, still |

## 1. Motion (25)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 5 | stated order | fraction of E1<...<E6 |
| M2 | 3 | stays seated | K.check_seated; x progress |
| M3 | 4 | person-like time | first wrist onset -> E6: full <= 40 s, 0 at 80 s |
| M4 | 7 | plausible motion | K.check_plausibility (reach = onset -> first hand contact with a movable part); x progress |
| M5 | 3 | hands return | mean K.check_home R / L; gate E5 |
| M6 | 3 | direct first reach | path ratio (kit: 1.6 full, 2.5 zero) |

## 2. Contact (30)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| C1 | 6 | only the hands touch the holder, spindle, tube and roll | K.check_allowed_contacts (seated; hands: holder, spindle, core, roll, table); x progress |
| C2 | 6 | nothing on the floor | the roll or the spindle on the floor 0; only the empty core half; needs E1 |
| C3 | 6 | person-like spindle force | peak NET body force on the spindle: full <= 15 N, 0 at 40 N; needs E1 |
| C4 | 6 | the roll not crushed | peak SUMMED hand force on the roll: full <= 15 N, 0 at 40 N; needs E3 |
| C5 | 6 | the holder not knocked | peak body force on the holder's plate / arms: full <= 10 N, 0 at 30 N; needs E1 |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| X1 | 8 | "squeeze the spindle to release it" | E1 |
| X2 | 8 | "slide off the empty tube" | E2 |
| X3 | 8 | "slide on the new roll" | E3 |
| X4 | 8 | "snap the spindle back into place" | E4 |
| X5 | 8 | "so the paper feeds over the top" | last frame: over and on(roll); gate E5 |
| X6 | 5 | end state | last frame: mounted, core off, hands off (thirds); gate E5 |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M4 / C1 x progress; M5 / X5 / X6 gated on E5; C2-C5 need their events.
- The spindle stays in its sockets under its spring (rig: still); E1 needs a body link since it was last seated
  (`spindle_moves_by_itself`). E2 needs E1 and the body on the core or spindle; E3 needs E2 (the core cannot share the
  100 mm spindle with the roll) and the body on the roll since E2 (`roll_moves_by_itself`, `tap_roll_then_untouched`).
- Recurring holes: 1 -> E3 needs the body on the roll after E2 (`tap_roll_then_untouched`); 2 -> C3 takes the NET force
  (`hard_squeeze`: a 25 N thumb / index pinch costs nothing), C4 the summed grip on purpose (crushing); 3 -> no
  increments; 4 -> no release height; 5 -> events need any body link; the hand only in C1 (`forearm_on_roll`), either
  hand (`swapped_hands`); 6 -> the holder moves along the wall and the roll on the table only (no overlaps), --starts;
  7 -> E3 needs the body on the roll; 8 -> X2-X6 need the earlier events (`core_left_on`, `no_new_roll`,
  `not_put_back`); 9 -> X5 / X6 gated on E5 (`hand_stays_on`); 10 -> no "stays put" item; 11 -> nothing limp; 12 ->
  seat tolerances from the rig (fixed tip 1.0 mm deep, 2.3 mm sag), out = more than the plunger's travel.
- Other fakes: `roll_under` (X5 only), `core_to_floor` (C2 half), `roll_dropped`, `roll_crushed`, `holder_struck`,
  `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| SEAT_AX_M / SEAT_RAD_M | 3 / 3.5 mm | derived | rig: seated tip 1.0 mm deep, sag 2.3 mm; < 5 mm socket depth |
| SEAT_DEG | 10 deg | chosen | aligned with the holder's axis |
| OUT_M | 30 mm | derived | > the 16 mm plunger travel: not reachable with both tips in |
| ON_DEG / ON_SLACK_M | 30 deg / 1 mm | chosen | on the spindle |
| HOLD_S / OFF_S | 0.5 / 0.5 s | chosen | a light core can bounce |
| OVER_DEG | 45 deg | chosen | the unwind axis toward over-the-front |
| TIME_FULL / ZERO | 40 / 80 s | chosen | no timed data; ~15 s estimated |
| SPF_FULL / ZERO | 15 / 40 N | chosen | rig: 4.6 N frees, swings and pulls the spindle |
| CRUSH_FULL / ZERO | 15 / 40 N | chosen | ~12.7 x the roll's weight (AUTHORING 7.4's 12x crush edge) |
| STRIKE_FULL / ZERO | 10 / 30 N | chosen | knocking the holder |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Either hand; roles may swap. 2. Released = 3 cm from the seat, moved by the body. 3. Off / on = the spindle out of /
through the core hole for 0.5 s; tube before roll. 4. Back = seated with the roll on, core off. 5. Over = the winding
toward the room. 6. The tube anywhere off the spindle; the floor costs half of C2.

## 7. Lessons applied, and the fakes

- Spindle seat, on / off and orientation from the logged poses; the plunger extra only reported. fakes.py: success,
  do-nothing, 18 exploits.

## 8. Feasibility status

Seated reach (source/reach.yaml): every required contact A (overhand on the core / roll at the holder, the roll on the
table); the mechanism rig in source/feasibility.md. No body has attempted the task; the hardest part is expected to be
the re-insertion (compress the plunger in its socket and line up the other tip, 1.5 mm clearance).

## Task v2 change (layout; 2026-11-24; change rule (a))
- Old: side wall face at x 0.45 (ADA 604.2), holder (0.45, -0.10, 0.80), spindle 0.22 m lateral of the right shoulder.
  New: wall face and holder at x 0.62 (spindle x 0.55); y, z, table, roll and every rubric number unchanged (the rubric
  reads the holder from the builder's constants).
- Evidence (old layout): a body run (top grip: upper arm across the chest, Chest>RightArm 90-190 N, lean 52-68 deg, no
  event); side grip shoulder_abd 79 deg (limit) with the elbow at / above the shoulder; 18 IK rows along the same wall;
  left hand dead (another run). The stub pinch re-run on rebuilt scenes:
  old layout top 4.3 mm / lean 54 / abd -7 with 4 arm joints at their margins;
  new layout top grip 1.0 mm, lean 30 deg, elbow 0.23 m below the shoulder, shoulder_abd 32 deg, 2 joints at their
  margins (forearm_pron, wrist_dev). Other candidates tried: (0.62, 0.05, 0.70) 2.3 mm / 4 margins; (0.55, 0.10, 0.66) 8.1 mm.
- Realism: residential codes set only a minimum of 15 in (0.38 m) from the toilet's centre line to a side wall
  (IRC R307.1 / IPC 405.3.1; cited from memory, not re-fetched); 0.62 m (24 in) is an ordinary non-accessible bathroom.
  The holder height 0.80 m stays inside ADA 604.7 (15-48 in).
- NOT shown: a body run on the new layout (arm-chest force, the spindle in the hand); the proposal's stricter gate (lean <= 20
  deg, no joint at its margin) is not met; the table stages with the top grip are not re-checked.
  taskcheck READY (reach: core_grasp_R A, roll_on_holder_R A, roll_table_R A); no stored run has an event: nothing to re-score.


## Task v4 change (layout; scene modification, 2026-11-26)
- Old (v3): wall face and holder x 0.62, spindle axis (0.55, +0.10, 0.80). New: wall face and holder x 0.50, axis
  (0.43, +0.10, 0.90). y (ADA 604.7: 7.7 in ahead of the seat front), the table, the roll and every rubric number unchanged.
- Blocker (v3): the stub grasp put the wrist 0.53 m from the right shoulder (arm 0.52 m); taskcheck's seated_reach gave
  both holder contacts class B at the B limit (summed flex 20.0 deg); the reference plan's free-trunk IK leaned 53 deg.
- Plan-time table (12 candidates): at the new pose core_grasp_R / roll_on_holder_R are B with
  flex 9.2 / 8.2 deg, rot ~8 deg, no keep-out intrusion; wrist 0.45 m from the shoulder. Holder y <= 0.05 would also
  help but is outside ADA 604.7's 7-9 in; z 1.00 makes the overhand contacts D; at z 0.80 a wall < ~0.53 puts the
  mounted roll onto the table's right edge, hence z 0.90 with x 0.50.
- Sources: IRC R307.1 / IPC 405.3.1 (WC centre line to a side wall >= 15 in; 0.50 m = 19.7 in; cited from memory as in
  the v2 change); ADA 2010 604.7 (outlet 15-48 in; 0.90 m = 35.4 in).
