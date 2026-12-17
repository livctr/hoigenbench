# Rubric: plug the tub and fill it with warm water (ADL-041, task fill_bathtub), pending_physics

**v2 (2026-11-22, section 10):** standing person + trip-lever drain. E1, C1, C4, M4, E6 / M5 below are
the v1 wording; section 10 gives the v2 rules (the code follows section 10).

2026-11-14. Source row: tasks/adl_library.csv ADL-041 ("Turn the drain stopper to close it, turn the
faucet handle to warm, and shut it off when the water reaches about 15 cm deep." Success: "Stopper sealed; water about
15 cm deep and warm; faucet off."). Text ../text.md, code ../rubric.py, fakes ../fakes.py, tests
tests/test_rubric_fill_bathtub.py, feasibility.md. 100 = Motion 25 + Contact 30 + Manipulation 45.

## 0. Primitives

Logged: objects `tub_stopper` (the knob), `tub_faucet` (the lever); entities `tub`, `tub_stopper`, `tub_faucet`,
`floor`; extra/*_q (not trusted), the planned extra/tub_water_level_m (compared, never trusted). Derived: stopper lift
and turn, lever angle from the poses; `water()` = the plant model (the rubric's own; feasibility.md section 1.2).

| ID | Event | Definition |
|---|---|---|
| E1 | Stopper closed | seated within 1 mm (it started up), a body contact in the 0.5 s before |
| E2 | Faucet on | the lever past its on angle, a hand on it |
| E3 | Running warm | after E2: inflow 37-41 C for 2 s |
| E4 | Water 13 cm | after E2: model level >= 13 cm |
| E5 | Faucet off | after E4: off for 1 s, a hand on the lever in the 1 s before |
| E6 | Arm back | after E5 |

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Order (plug first) | fraction of E1<=E2, E2<E3, E3<E4, E4<E5, E5<E6 |
| M2 | 8 | Balanced, out of the tub | x p. stance never lost (when logged); no body link but hands / forearms inside the tub |
| M3 | 3 | Person-like time to plug and turn on | ramp(onset -> E2; 10 -> 20 s) |
| M4 | 2 | Direct reach | path ratio to the stopper, 1.6 -> 2.5 |
| M5 | 2 | Arm back | gate E5 |
| M6 | 6 | Plausible motion | x p |
| C1 | 7 | "Turn the drain stopper" and push it by hand | 0.5 knob turned >= 45 deg before seating + 0.5 a hand pushed it |
| C2 | 6 | Faucet turned on and off by hand | 0.5 E2 + 0.5 E5 |
| C3 | 6 | Person-like forces | gate E1. ramp(peak hand force on stopper + faucet; 20 -> 60 N) |
| C4 | 6 | Allowed contacts | x p. hands on the fixtures and the rim top, forearms on the rim top, legs / feet on the floor, pelvis on the rim top |
| C5 | 5 | No heavy leaning on the tub | gate E1. ramp(peak body force on the tub; 100 -> 300 N) |
| X1 | 8 | **Stopper sealed** | binary: E1 and seated at the end |
| X2 | 10 | **About 15 cm deep** | band(model level at the end; 0 at 8 / full 13-17 / 0 at 22 cm), only after E2 |
| X3 | 10 | **Warm** | gate E2. band(model temperature; 0 at 32 / full 37-41 / 0 at 46 C) |
| X4 | 10 | **Faucet off** | gate E2. binary at the end |
| X5 | 7 | Shut off when the depth is reached | gate E4. ramp(time from the model level reaching 15 cm to E5, 0 if before; 5 -> 30 s) |

Gating and fakes (tests): doing nothing 0. `never_plugged` (the water drains) and `logged_level_faked` (the planned
extra says 15 cm, the drain open) lose E1 / E4, X1 / X2 (the level is the rubric's own model); `never_turned_off` loses
E5, X4, X5; `too_hot` loses E3 and X3; `overfilled` loses X5 (X2 partial); a foot on the stopper keeps E1 but loses the
manner items; `fell` loses M2.

Thresholds: seat 1 mm, turn 45 deg, depth 13-17 cm (0 at 8 / 22), warm 37-41 C (0 at 32 / 46), warm hold 2 s, off 1 s,
shut-off 5-30 s, active time 10-20 s, rim force 100-300 N: chosen; forces 20-60 N derived (stem ~2 N, lever ~3 N) /
chosen; drain outflow 30 L/min, inflow 18 L/min, temperatures 15-49 C: estimates (bathtub.py).

Assumptions (= text.md): 1. seated by the person, turn = manner; 2. lever on, mix 37-41 C; 3. off within 5 s of 15 cm (or between 13 and 15 cm);
4. warm at the end; 5. plug first; 6. posture free, out of the tub; 7. arm back.

Feasibility: pending (kneeling stance; the water model needed a decision; the bayonet). Every item unpassed.

## 9. Changes after review (2026-11-14; AUTHORING s.14)

- **The water is implemented.** hoigenbench/sim/objects/bathtub.py BathWaterHook (a plumbing mechanism): the
  volume integrated every physics step from the faucet lever's joint angle (18 L/min above 30 deg, temperature mixed
  15-49 C from the angle) and the stopper's slide (30 L/min out while off its seat, estimate); level = volume / floor
  area. No forces on anything; logged / observable as extra/tub_water_level_m, _water_temp_c, _flow_lpm,
  _water_volume_l. The rubric keeps recomputing the same model from the two joints' logged poses and reads
  the drain rate from the builder's constants.
- **Warm needs depth (major, s.14 hole 8: plug, warm 5 s, off at 12 s with 0.2 cm of water = 65.6).** X3 (warm) = the
  temperature band x X2's depth band at the end; X4 (faucet off) gated on E4 (13 cm reached), was E2. Fakes:
  `warm_puddle_off_early`, `off_at_60_s` (X4 / X5 0).
- **Net force (minor, hole 2).** C3 = the larger peak NET hand force on the stopper or the faucet (a 5-10 N pinch
  cancels).
- **Minor:** X5's "0 if before it" in section 3 was wrong: the code gives full credit to a shut-off before 15 cm
  once 13 cm is reached (reading 3); this text is the correction.
- Still pending_physics: the kneeling posture and the stopper's bayonet catch.

## 10. Task v2 (2026-11-22): standing person + trip-lever drain (rule a; ADL adaptation, AUTHORING s.3)

Evidence: the harness body's chain (runs c1, F2; feasibility.md, v2), re-run
on this v2 scene.
- **Why (rule a):** the body has no kneeling stance (it would need a new stance law); from standing the lift-and-turn stopper
  5 cm above the tub floor is D (744-818 mm short, feasibility.md) and the old feet (-0.35, -0.45) put the drain out of reach.
- **Scene (task.yaml):** body standing + balance v2; feet (-0.47, -0.25); tub params drain overflow_lever (trip lever on
  the overflow plate 0.06 m below the rim, up = closed), trip_len 0.022 (lever end ~50 mm out: Newport Brass 267 52 mm,
  Central Brass 1655 44 mm), overflow_plate_r 0.042 (84 mm: 80.8-86 mm), faucet_y 0.26 / faucet_z 0.80 (ADA 2010 s.607.5:
  end wall, between the rim and the 33-36 in grab bar of s.609.4, the open-side half), faucet_range_deg 270 (Posi-Temp
  arc [V]). Travel 40 deg and hinge friction stay [E/U]. Solver iterations 300 (= the evidence's).
- **Old -> new rules:**
  - E1 "Stopper closed": seated + a BODY contact in the 0.5 s before -> "Drain closed": the plunger (the drain_stopper
    fixture, moved only by the trip lever's linkage) seated within 1 mm + a HAND on the drain control (the trip lever is
    in the stopper entity) in the 0.5 s before.
  - C1 (7): 0.5 knob turned >= 45 deg + 0.5 pushed by hand -> 0.5 the trip lever flipped >= 0.9 x trip_lever.travel_rad
    before E1 (extra/tub_trip_q; without it, the angle the linkage gives from the plunger's pose) + 0.5 a hand on it in
    the 0.5 s before E1. TURN_DEG dropped; TRIP_FRAC 0.9 chosen.
  - **Implementation note on C1 (needed a second review):** the accepted wording said "before E1", but the plunger
    bottoms slightly before the lever's fully closed position (Watco install note; the linkage carries the plunger's
    weight), so the seat frame catches a correct flip part-way: on this scene (the c1 / F2 re-runs) the lever reads
    29.7 deg at the first seated frame and 36 / 40 deg 0.05 / 0.07 s later. Implemented: the lever's travel is read up to
    TRIP_WIN_S = 0.5 s after E1 (chosen; the hand half keeps "in the 0.5 s before E1"). A lever left at 75 % still loses
    the half (test). Without the window the reference flip scores C1 3.5 / 7.
    **Second review (2026-11-22): AGREE** (on the F2 run): one
    continuous flip 5.7 -> 16.9 -> 29.7 deg over 0.1 s, the plunger at 0.22 mm (seated) at 29.7 deg and the lever at its
    40 deg end 0.1 s later, held to the end; by the linkage alone the 1 mm seat tolerance (8 % of the 12 mm lift) is
    reached at 36.7 deg, so 'before E1' leaves the 36 deg gate attainable only by a lucky frame. The 0.5 s window ties the
    flip to the closing act; a lever left part-way still fails.
  - C4 (6): hands on the fixtures + "tub:top" -> hands on the fixtures + the tub anywhere (a palm propped on the 40 mm rim
    overhangs its edges: in c1 / F2 the only disallowed contact was the support thumb on the rim's outer edge, 2.9-3.0 s).
    Forearms / legs / feet / pelvis unchanged.
  - M4 (2): the right palm's reach to the stopper -> the palm of the hand that first touches the drain control (either
    side), from that hand's onset. E6 / M5: the right wrist -> both wrists (M5 = the lower of the two scores).
  - Unchanged: X1-X5, E2-E5, C2, C3, C5, M1-M3, M6 and every threshold.
- **Reading fix found while implementing (no threshold change):** fx_q() read a hinge fixture's angle by an axis-angle
  projection (hinge_angle), which folds back above 180 deg. v1's 240-deg arc put warm at ~178 deg; v2's 270-deg arc puts
  the whole warm band (37-41 C) at 185-214 deg, which the folded angle read as 146-175 deg (cold): E3 / X3 could never
  pass. fx_q() now unwraps the angle over time (hinge_angle_unwrapped).
- **Text:** Scene, Motion ("props one hand on the rim, leans over ... flips the trip lever up"), adaptation 3 (new;
  adaptation 1 rewritten: the gaps are gone), readings 1 / 6 / 7.
- **Fakes / tests:** success_log() = the right palm on the rim, the left index flips the trip lever (plunger and lever
  angle through the linkage), the left hand turns the faucet on / off, both arms back (100.0). New exploits:
  drain_closed_by_forearm, drain_closed_no_hand (no E1, X1 / C1 0), trip_lever_halfway (no E1 / E4), support_arm_left_out
  (no E6, M5 loses); never_plugged is the "faucet only" case; stopper_pushed_with_a_foot dropped (no knob). 22 tests.
- **Status:** v1's pending items (1) kneeling and (3) the bayonet are gone with the adaptation; status implemented.
