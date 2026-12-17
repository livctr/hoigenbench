# Rubric: water a houseplant (ADL-028, task water_plant), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-028 ("Lift the watering can, tilt it to pour
water onto the soil around the base of the plant until moist, and set the can back down." Success: "Soil wet; little
or no water outside the pot."), seated relocation in tasks/adl_triage.csv
(table-top). Text: ../text.md. Code: ../rubric.py. Fakes: ../fakes.py. Tests: tests/test_rubric_water_plant.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**, the drink_water / tv_remote split. Every check runs on sim
logs only: body and object poses, per-link contact forces and points, and the particle positions.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses, object poses (`can`, `pot`), the 900 particle centres (`particles`, entity
`water`), contact records (entities `can`, `pot`, `water`, `table`, `chair`, `floor` and the body links). Contact
rules as drink_water: `c(link, obj)` = force > 0.5 N with episodes merged over gaps < 30 ms and episodes < 50 ms
dropped; object-object / object-furniture contacts use 0.01 N.

**Scene constants** (constants.json, from hoigenbench/sim/objects/plant_care.py): table top `z_T` and polygon; the
can's interior (a cylinder, r 60 mm, floor 6 mm to 156 mm), its spout (duct origin, axis, normal, 22 mm bore, 170 mm
length, outlet centre), its handle (centre, axis, radius 11 mm, length 104 mm), its mass (0.20 kg); the pot's basin
above the soil (interior profile from the soil at 110 mm to the rim at 135 mm), inner rim radius 73 mm; the
particles' settled volume `v_p` = 2.8e-7 m^3 (0.28 mL each) and mass.

**Derived signals**
- `in_can(t, i)`: particle i inside the can's cylinder or its spout duct (can frame, 3 mm margin);
  `in_pot(t, i)`: inside the basin above the soil (pot frame, 4 mm margin) and not in the can.
- *exit* of particle i: its first frame outside the can; *exit distance*: its distance from the outlet then (can
  frame). **Poured** (CHOICE 1): exit within 5 cm of the outlet at a frame when the can is *held*.
- *held*: the handle grip holds and the can touches neither the table nor anything below it (base above the table).
- `lifted`: no can-table contact and the base >= z_T + 3 cm. `tilt`: the can's z axis from vertical.
- `soil water` = poured particles in the basin at the last frame x v_p; `spill` = every particle out of the can at
  the end that is not in the basin, x v_p.
- *pour bouts*: the poured particles' exit frames, split where >= 1 s passes without one.
- *stationary*, `ramp(x; a->b)`, home pose: as drink_water / tv_remote.

**Grasp predicate** `handle_grip(R, can)` (CHOICE 4: the contacts a lift by a top handle needs, not one hand shape):
at least 2 of {index, middle, ring, little} of the right hand touch the can at points on the handle bar (within the
bar's radius + 6 mm of its axis segment) at or below the bar's axis + 0.25 r (under / around the bar). Palm and thumb
are free: a fixed hook (Feix 15) and a medium wrap (Feix 3), the catalog's two grasps for this handle, both pass.

**Events.** Each event is the first frame that meets its definition; undetected = infinity.

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist z > z_T |
| E2 | R grasps the handle | handle_grip held >= 0.2 s |
| E3 | Can lifted | after E2: no can-table contact, base >= z_T + 3 cm, while handle_grip holds |
| E4 | Pour starts | after E3: the 5th poured particle leaves the spout |
| E5 | Soil watered | after E4: >= 100 mL of poured water has entered the basin |
| E6 | Can tilted back | after E5 (else E4): tilt <= 20 deg, no poured particle in the last 0.5 s, still held |
| E7 | Can set down | after E6 (else after the last outflow, else E3 + 0.5 s): on the table, tilt <= 10 deg, stationary |
| E8 | Can released | after E7: no right-hand contact with the can for >= 0.2 s |
| E9 | R hand home | after E8: R wrist within 5 cm and 30 deg of t = 0, stationary |

Progress `p = detected / 9`.

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| M1 | 5 | Phases happen in the stated order | Fraction of 8 constraints: E1<E2, E2<E3, E3<E4, E4<=E5, E5<E6, E6<E7, E7<E8, E8<E9. |
| M2 | 2 | The person stays seated | x p. Pelvis on the seat >= 98 % of frames, displacement <= 10 cm. |
| M3 | 4 | Water runs "from the spout onto the soil" | Share of the poured particles that left with the outlet horizontally inside the basin's rim radius: ramp(share; 95 % -> 70 %). No pour -> 0. |
| M4 | 3 | "The left hand stays resting on the lap" | Gate E3. ramp(max left-wrist displacement; 5 -> 15 cm), x 0 if the left hand touches anything but the body. |
| M5 | 3 | A person-like time | E9 needed in the check. ramp(T; 15 s -> 30 s), T = R-wrist onset -> E9. |
| M6 | 2 | The hand "reaches to the watering can" | ramp(path / straight line from onset to E2; 1.6 -> 2.5). |
| M7 | 4 | Physically plausible human motion | x p. As tv_remote M7 (joint limits +2 deg, penetration <= 5 mm into the can, pot, table, chair, self-penetration <= 5 mm, wrist <= 2 m/s, pelvis <= 0.3 m/s, reach LDLJ >= -9 placeholder). |
| M8 | 2 | The right hand "returns to its original position on the lap" | Gate E8. ramp(end distance of the R wrist from t = 0; 5 -> 20 cm), halved if > 30 deg. |

## 2. Contact (30 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| C1 | 8 | "Grasps the can's top handle ... the fingers wrapping around and under the handle bar" | 2: handle_grip held at E2. 6: ramp(miss; 5 % -> 50 %), miss = share of [E3, E7] where it fails. |
| C2 | 6 | A person-like grip force | Gate E3. Median over the held frames in [E3, E7] of (summed right-hand normal force on the can) / (can + water still inside) x g: ramp(ratio; 3 -> 6). |
| C3 | 3 | One pour: "tilts the can ... until the soil is wet, then tilts it back" | Gate E4. Pour bouts: 1 -> 1, 2 -> 0.5, more -> 0. |
| C4 | 6 | Only the right hand touches the can, and nothing else is touched | x p. Allowed: right-hand links with the can (and the table top); forearms with the table top; pelvis / legs with the chair and floor; torso with the chair. Anything else (the pot, the left hand on the can, a table edge) adds to T_v; water on the skin is not a contact here (it is spill, X4). ramp(T_v; 0.1 -> 1.5 s). |
| C5 | 4 | The can is grasped, not pushed around first (a shared authoring lesson) | Gate E2. The can's slide on the table between the first right-hand touch and E2: ramp(1 -> 4 cm). |
| C6 | 3 | The right hand "lets go of the handle" | Binary: E8 detected. |

## 3. Manipulation (45 points)

| ID | Pts | Requirement from the text | Check -> score |
|---|---|---|---|
| X1 | 6 | The right hand alone "lifts the can off the table" | Binary: E3 detected and at E3 only right-hand links touch the can. |
| X2 | 4 | The can stays in the hand from lift to set-down | Gate X1. 0.5: the can rests on the table / floor on <= 1 % of frames in (E3, E7), not counting the set-down's own touchdown (CHOICE 6: K.carry_touch_frac); 0.5: a right-hand link touches it on >= 99 %. (The spout on the pot's rim is allowed, CHOICE 5.) |
| X3 | 16 | **"Soil wet"** (the row's success criterion) | ramp(soil water; 25 -> 100 mL). Only poured water counts (CHOICE 1). |
| X4 | 8 | **"Little or no water outside the pot"** | Gate E4. ramp(spill; 5 -> 30 mL). |
| X5 | 6 | The can is "set down on the table, standing upright" | Gate X1. Binary at E7: on the table top (contact normal up), inside the polygon >= 3 cm from the edge, tilt <= 10 deg, no body link but the right hand touching it. |
| X6 | 5 | End state | Gate X1. 1.25 each at the last frame: the can upright on the table within 15 cm of its start; the pot within 2 cm and 5 deg of its start; no body link on the can; none on the pot. |

## 4. Gating and anti-exploit

- **Doing nothing scores 0** (test, and the real scene's null run: feasibility.md section 2).
  Hygiene items (M2, M7, C4) are x p; the idle-hand / return / end-state items are gated (M4 E3, M8 E8, X2 / X5 / X6
  X1); C2 needs a lifted hold, C3 / X4 a pour, C5 a grasp.
- **Poured is re-checked particle by particle** (CHOICE 1): a particle counts only if it left the can through the
  spout's outlet while the right hand held the lifted can by its handle. Water in the pot from a knocked or tipped can,
  from a can tilted on the table, from a left-hand pour, or appearing in the pot without leaving the spout (a tampered
  log) earns no X3 and fires no E4 / E5 (fakes `knocked_over`, `tilted_on_the_table`, `other_hand`,
  `teleported_water`).
- **Each event is gated on the action it names**: E3 needs the handle grip (a pushed can never lifts in a grip: fake
  `push_instead_of_grasp`); E4 needs poured particles after E3 (a can held over the pot without tilting pours nothing:
  `held_without_pour`); E5 needs poured water in the basin (water poured on the table: `poured_beside_the_pot`); E6
  needs the can tilted back while still held; E7 comes after the pour; E8 after E7.
- **Spill is measured on all water that left the can**, by any route, so tipping or splashing costs X4 whatever the
  grip did.
- **The chain is chosen**: X3 (16) is the success criterion; E5 and nothing else hangs on it. The set-down and end
  state are searched after the pour or after the lift when there is no pour, so a run that lifts and returns the can
  without pouring still earns the lift, grip, set-down and return items (~50, the fake `held_without_pour`).
- Calibrate on human demos (none yet): if a good human demo fails an item, the threshold is wrong.

## 5. Thresholds and their status

Labels: **calibrated** (fitted to people's data), **derived** (computed from sourced data), **chosen** (our decision),
**placeholder**, **estimate** (a scene number without a source). V = opened and the number seen; V-cit = seen in a
secondary source; U = unverified.

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Soil wet (X3 full / zero, E5) | 100 mL / 25 mL | chosen | "Until moist" has no volume in the row. Commercial watering guides quote a quarter to a third of the pot's (soil) volume, ~0.4-0.5 L for a 15 cm pot (U: commercial and hobby pages only; no extension service states it; Kansas State MF2805 says to saturate until water drains, V-cit); the partly filled can holds 252 mL (adaptation 2), so 100 mL (40 % of it) asks for a sustained pour of 2-3 s at the rig's 40 mL/s, not a splash. |
| Spill (X4 full / zero) | 5 mL / 30 mL | chosen | "little or no": up to a teaspoon (5 mL) full. |
| Aim share (M3) | 95 % / 70 % | chosen | the text's "onto the soil". |
| Exit near the outlet | 5 cm | chosen | the 60 Hz log: a 1 m/s stream moves 1.7 cm per frame; the rig's streams leave at < 1 m/s. |
| Pour onset (E4) | 5 particles (1.4 mL) | chosen | not a single stray particle. |
| Tilt back (E6) | 20 deg, no outflow 0.5 s | chosen | the rig: water starts to leave at 35-45 deg of tilt (feasibility.md section 2). |
| Pour bouts gap (C3) | 1 s | chosen | |
| Handle grip | >= 2 fingers, r + 6 mm, below axis + 0.25 r | chosen | the contacts a top-handle lift needs (CHOICE 4). |
| Grip ratio (C2) | full <= 3x, 0 at 6x the loaded weight | chosen | a shared authoring lesson (1.2-3x weight, chosen band); the grip-load v2 (sum of all hand-object normal forces) puts a two-digit pinch at 4.5-6.2 (derived), but a hook carries the load directly on the fingers (~1x); 3x leaves room for a wrap. |
| Push before grasp (C5) | 1 cm / 4 cm | chosen | a shared authoring lesson. |
| Time band (M5) | full <= 15 s, 0 at 30 s | derived / chosen | the closest timed sequence (reach-grasp-transport-use-return of a glass) takes 6.84 +- 1.00 s in 20 healthy adults (Alt Murphy et al. 2006, J NeuroEng Rehabil 3:18, Table 2, V, as tv_remote) -> ~10 s at +3 SD, plus ~4 s to pour 100 mL at the rig's flow (estimate); 30 s chosen. Not calibrated on watering. |
| Lift (E3) | 3 cm | chosen | as drink_water E4 / tv_remote E3 |
| Set-down tilt (E7, X5, X6) | 10 deg | chosen | "standing upright" |
| End near start / pot in place | 15 cm / 2 cm, 5 deg | chosen | "about where it was"; the pot not pushed or knocked |
| Left hand, home, path ratio, LDLJ, contact thresholds | as tv_remote | chosen / placeholder | drink_water CHOICE 6, 7, 10 |

Scene numbers (plant_care.py docstring): the can's class (1.7 L, ~330 mm long, ~170 g: catalog ref
watering_can_listings, retail listings verified by search), its interior 1.70 L (derived), the 22 mm spout bore
(chosen: the particle model, adaptation 3), the handle (22 mm grip, 54 mm clearance: chosen, V-cit ranges), the can's
rigid mass 0.20 kg (listing 0.16-0.17 kg raised to cup.py's solver floor), 900 particles x 0.28 mL (drink_water's
calibrated v_p); the pot (152 mm, 135 mm tall, 25 mm watering space, 1.2 kg: estimates).

## 6. Assumptions from ambiguous text (the same list as text.md "Ambiguities and readings")

1. **"Water the plant"** = water on the soil inside the rim that left the can through its spout while the right hand
   held the lifted can (CHOICE 1). Water that leaves any other way is not watering.
2. **"Until moist" / "soil wet"**: >= 100 mL of poured water on the soil at the end (full), <= 25 mL nothing (CHOICE 2).
3. **"Little or no water outside the pot"**: <= 5 mL outside the basin at the end (full), >= 30 mL nothing (CHOICE 3).
4. **Which hand**: the right; the left stays on the lap.
5. **How the handle is held**: >= 2 fingers around / under the bar; palm and thumb free (CHOICE 4).
6. **"Tilts it to pour"**: one pour (one tilt, one tilt back); a second bout after >= 1 s earns half of C3.
7. **Spout on the rim**: allowed (CHOICE 5); resting the can on anything else while lifted is not.
8. **"Sets the can back down"**: upright (<= 10 deg) on the table, released, within 15 cm of its start; the pot stays.
9. **"Original position"**: the right wrist's t = 0 pose.

## 6b. Changes

- **CHOICE 6** (2026-11-14): X2's table-support share no longer
  counts the trailing touch run that reaches E7 near the set-down spot (E7 waits 0.5 s for stillness, so the set-down
  touched the table on frames inside the window). Old rule: every table / floor touch in (E3, E7). New rule:
  K.carry_touch_frac(ctx, can, E3, E7). Evidence: tv_remote's gate lost half of the same item to a 6-frame touchdown
  run. Tests: tests/test_rubric_water_plant.py (test_set_down_touchdown_not_counted). No stored runs to re-score.

## 7. Lessons applied, and the fakes

| # | Lesson | How water_plant handles it |
|---|---|---|
| 1 | Feasibility before items (drink_water's re-screw) | Reach check first (source/reach.yaml): the handle at the start, lifted, and three pour tilts (40 / 55 / 70 deg with the outlet 6 cm over the rim) are all class A; the layout was moved until they were (layouts a-f: the first, the pot in front of the midline, needed an 8-12 deg lean). Mechanism rig: feasibility.md section 2. |
| 2 | Adversarial holes | Every event gated on its action; fakes in ../fakes.py EXPLOITS: push instead of grasp, the other hand, knocked over, held without pouring, teleported water, poured beside the pot, tilted on the table; each leaves its event undetected and its item at 0 (tests). |
| 3 | Thresholds without data | Section 5; none calibrated. |
| 4 | Ambiguous words decided up front | Section 6, 9 readings. |
| 5 | Chains make scores cliff-edged | Only X3 is a cliff-free ramp on the success measure; the lift, grip, set-down and return stand alone. |
| 6 | One start is not a benchmark | source/perturbation.yaml + ../perturb.py: 8 scoring + 8 held-out starts moving the can and the pot. |
| 7 | Speed and effort | M5 time band, C2 grip-force cap, C5 no pushing before the grasp, C3 one pour. |

## 8. Feasibility status (items nobody can pass yet)

- **Kinematics: reachable, class A** at the official start (feasibility.md section 1); the perturbed pot positions: see
  feasibility.md.
- **Mechanism: behaves as designed** (feasibility.md section 2, mocap-held can, a rig not a demo): no particle leaves the can at rest
  (2 s) or in a 0.15 m lift and 0.25 m carry in 1.2 s; tilted 45 deg with the outlet 7 cm over the rim, water flows
  at ~41 mL/s and 99.9 % of what leaves lands in the basin; at 35 deg it barely flows (0.8 mL/s); at 55 deg 92 % lands
  in the basin (some bounces off the soil and rim). The scene builds, the audit is clean, both objects rest still, and
  doing nothing scores 0 (feasibility.md section 2).
- **No body has done any of it yet.** Every item from E2 on is unproven on the body: the handle grip and lift of a
  0.45 kg can by a top handle (the handle family's bar wrap passes the drawer bar 20/20 held-out; a free-hanging
  load on a top handle is not benched), holding the can tilted 40-55 deg while the water shifts, the set-down. None
  is shown infeasible.
