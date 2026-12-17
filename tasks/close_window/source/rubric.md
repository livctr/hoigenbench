# Rubric: close and lock a window (ADL-087, task close_window), DRAFT

2026-11-15. Source row: tasks/adl_library.csv ADL-087 ("Push the lower sash down until it closes,
then rotate the sash lock to latch it." Success: "Window fully closed; lock engaged."); posture standing (triage).
Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_close_window.py. Standing body
with balance v2.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `window_sash` (the lower sash: origin at its bottom centre on
its inner face) and `window_lock` (the cam: origin on its vertical hinge axis, frame x along its blade's perpendicular);
contacts (entities `window` (wall, stool, sill, upper sash, keeper), `window_sash`, `window_lock`, `floor`, body);
stance extras (balance v2); `extra/window_sash_q`, `extra/window_lock_q` (reported only).

**Derived signals**: sash height q = the sash frame's height above its closed position (from the logged pose); cam
angle = the lock frame's x axis in the window's x-y frame (0 = open, 180 deg = at the locked stop); *brought down* = a
body link touched the sash after it last was within 5 mm of its start height.

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Sash closed | q <= 3 mm for 0.2 s, brought down by the body |
| E2 | Locked | after E1: cam >= 150 deg with q <= 3 mm for 0.2 s; the cam was below 140 deg at or after E1, and a body link touched it during that turn |
| E3 | Hands off | after E2: no body link on the sash or the cam for 0.5 s |
| E4 | Hands home | after E3: both wrists home, still |

## 1. Motion (25)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| M1 | 4 | stated order | fraction of E1<E2<E3<E4 |
| M2 | 8 | stays standing, balanced | K.check_stance (balance v2 signals); x progress |
| M3 | 3 | person-like time | earlier wrist onset -> E4: full <= 15 s, 0 at 30 s |
| M4 | 6 | plausible motion | K.check_plausibility (reach = onset -> first hand contact with the sash or cam); x progress |
| M5 | 2 | arms hang again | mean K.check_home R / L; gate E3 |
| M6 | 2 | direct first reach | path ratio (kit: 1.6 full, 2.5 zero) |

## 2. Contact (30)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| C1 | 5 | closed, not slammed | peak sash speed over its last 2 cm before E1: full <= 0.30 m/s, 0 at 1.0 m/s; needs E1 |
| C2 | 6 | person-like push | peak NET downward body force on the sash: full <= 30 N, 0 at 60 N; needs E1 |
| C3 | 4 | lock turned with a hand | a hand link on the cam during E2's turn; needs E2 |
| C4 | 6 | only the hands touch the window; feet on the floor | K.check_allowed_contacts (standing; hands: window, sash, lock); x progress |
| C5 | 4 | person-like lock force | peak NET body force on the cam: full <= 10 N, 0 at 25 N; needs E2 |
| C6 | 5 | one continuous push | pauses (low-passed speed < 1 cm/s for >= 0.3 s) between leaving the start and E1: 0 full, 1 half, 2+ zero; needs E1 |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check |
|---|---|---|---|
| X1 | 15 | "push the lower sash down until it closes" | E1 |
| X2 | 15 | "then rotate the sash lock to latch it" | E2 |
| X3 | 10 | end state | last frame: closed, cam >= 150 deg, hands off (thirds); gate E3 |
| X4 | 5 | lock turned home | final cam angle: full >= 175 deg, 0 at 150 deg; gate E3 |

## 4. Gating and anti-exploit

- Doing nothing scores 0: M2 / M4 / C4 x progress; M5 / X3 / X4 gated on E3; C1-C3, C5, C6 need their events.
- The balanced sash holds its height by friction (rig: still over 3 s), so it comes down only if pushed: E1 needs a
  body link after it left its start height (`sash_falls_by_itself`: tampered log, nothing). E2 needs the turn to start
  after E1 (`lock_first`: physically the keeper stops the sash ~9 mm open, rig 6) and a body link during the turn
  (`lock_turns_by_itself`, `tap_lock_then_turn`).
- Recurring holes: 1 -> E2 needs the body on the cam DURING the turn (`tap_lock_then_turn`); 2 -> C2 / C5 take the NET
  force (`squeeze_pair`: a 20 N finger / thumb pair costs nothing; `hard_push`, `hard_lock`); 3 -> C6 counts pauses of
  the low-passed height, X4 reads the final angle (no increments); 4 -> no release item; 5 -> events need any body
  link; the hand is C3 / C4 (`forearm_push`, `lock_by_forearm`), either hand (`swapped_hand`); 6 -> one object moves
  in the starts (no overlaps), --starts; 7 -> the parts are jointed (cannot be tossed); 8 -> X3 / X4 gated on E3 after
  E2 after E1 (`left_open`, `never_locked`, `half_turn`); 9 -> X3 / X4 gated on E3 (`hand_stays_on_lock`); 10 -> no
  "stays put" item; 11 -> nothing limp; 12 -> thresholds from the builder and the body (3 mm = the keeper's tolerance;
  150 deg = blade under the lip; reach from the standing IK at this body).
- Other fakes: `slammed` (C1 + C2), `stop_go` (C6 only), `lock_not_home` (X4 only), `slow`, `no_return`.

## 5. Thresholds and their status

| Threshold | Value | Status | Basis |
|---|---|---|---|
| CLOSED_M | 3 mm | derived | the blade passes under the keeper's lip only below 3 mm of rise (a12_window.py) |
| LEFT_M | 5 mm | chosen | left the start height |
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| LOCK_DEG / REARM_DEG | 150 / 140 deg | derived / chosen | blade under the lip from ~130 deg (builder geometry) |
| STOP_FULL / ZERO | 175 / 150 deg | chosen | turned home to the 180 deg stop |
| OFF_S | 0.5 s | chosen | hands off |
| TIME_FULL / ZERO | 15 / 30 s | chosen | no timed data; ~5.5 s estimated |
| LAND_ZONE_M, LAND_FULL / ZERO | 2 cm, 0.30 / 1.0 m/s | chosen | rig: a 15 N push lands at 0.14 m/s; ~32 N drives 1 m/s |
| PUSH_F_FULL / ZERO | 30 / 60 N | chosen | rig: starts at 13.5 N |
| LOCK_F_FULL / ZERO | 10 / 25 N | chosen | rig: turns at 1.8 N at the knob |
| STILL_MS, PAUSE_S, SMOOTH_N | 1 cm/s, 0.3 s, 5 frames | chosen | stop-go detection on the low-passed height |

## 6. Assumptions from ambiguous text (= text.md "Ambiguities and readings")

1. Either hand. 2. Closed within 3 mm, brought down by the body; any push point. 3. The lock >= 150 deg after the sash
closed, a body part on it during the turn. 4. End state with hands off; turning to the stop earns X4.

## 7. Lessons applied, and the fakes

- Sash height and cam angle from the logged poses (extras only reported). fakes.py: success, do-nothing, 19 exploits.

## 8. Feasibility status

Standing IK reach (the standing checker, feet at the origin, wall 0.40 m ahead): every contact is class A for the hand on its
side (rail raised / closed, lifts, the knob at 0 / 90 / 180 deg); the mechanism rig in source/feasibility.md. No body
has attempted the task.
