# wash_basin (ADL-004): rubric

2026-11-15. Implements tasks/wash_basin/rubric.py; text.md is the
text the model reads. Structure as tasks/pet_water_bowl/source/rubric.md (docs/AUTHORING.md section 7). Every item scores
simulated state only (2026-11-15): lever angles, released water particles, particles in the
basin, levers closed after. Wetness and the water's warmth on the skin are not simulated and not scored (text.md
adaptation 5).

## 0. Primitives

Logged: entities `faucet` (deck plate + posts), `faucet_spout`, `faucet_hot` / `faucet_cold` (lever + hub, each a body
on a hinge about its post), `wash_basin` (a23_wash_basin = cup builder at basin size: wall boxes for the water, a
hidden smooth hull for hands, floor plate, six feet), `table` (counter + sink bowl), `chair`, `water` (900 particles of
8 mm, parked in the faucet's sealed reservoir until released). Object frames `faucet_hot` / `faucet_cold` (the lever
bodies), `wash_basin` (base centre, z up). The hook's extras (`faucet_q_hot`, `faucet_mix_c`, `faucet_released`, ...)
are logged but NOT used.

Scene constants: `objects.faucet.valves.{hot,cold}.axis_world` (the spindle axes), `objects.faucet.emitter`
(`q_dead` 5 deg, `q_full` 90 deg, `flow_valve_full_m3s` 47.5 mL/s, `t_hot_c` 49, `t_cold_c` 15, reservoir box),
`objects.faucet.particles.v_p` (3.46 mL), `objects.wash_basin.{interior_profile, V_brim}` (2.85 L).

Derived signals:
- `lever_q(w)`: the lever's opening angle, recomputed from the logged lever pose (rotation from the start about its own
  spindle axis, + = open). A tampered extra changes nothing.
- `mix_c`: the stream's temperature label per frame from the two lever angles by the faucet's own law
  (Q_w = Q_valve clip((q_w - q_dead) / (q_full - q_dead), 0, 1); T = (Q_h T_h + Q_c T_c) / (Q_h + Q_c)), forward-filled
  over closed frames (a particle released from the emitter's backlog just after closing keeps the last label).
- particle masks: `parked` (inside the reservoir box), `basin` (inside the basin's interior profile at its logged pose,
  not parked). Released = not parked. Each released particle's label = `mix_c` at the frame before it left the
  reservoir. `n_target` = round(2/3 x V_brim / v_p) = 548.
- crossings (the rule of kettle_fill / pet_water_bowl): a lever crossing a threshold counts as turned by the body when a
  body link touches that lever within 0.1 s of the crossing or over >= 50 % of the sweep.

Events (each the first frame meeting it; undetected = infinity):

| ID | event | definition |
|---|---|---|
| E1 | A hand up | a palm above the counter top |
| E2 | Hot lever opened by the body | `lever_q(hot)` crosses 7 deg upward with a body link on `faucet_hot` (crossing rule) |
| E3 | Cold lever opened by the body | the same for `faucet_cold` |
| E4 | Water in the basin | after min(E2, E3): >= 20 % of `n_target` particles inside the basin |
| E5 | Hot lever closed by the body | after E2 and E4: `lever_q(hot)` crosses 5 deg downward with a body link on it |
| E6 | Cold lever closed by the body | after E3 and E4: the same for the cold lever |
| E7 | Hands home | after E5 and E6: both wrists within 5 cm / 30 deg of their start, stationary |

## 1. Motion (25)

| ID | pts | requirement (text) | check -> score |
|---|---|---|---|
| M1 | 5 | the steps in order | fraction of E1<E2, E1<E3, E2<E4, E3<E4, E4<E5, E4<E6, E5<E7, E6<E7 that hold |
| M2 | 2 | "sits on a chair" | pelvis on the seat >= 98 %, displacement <= 10 cm; x progress |
| M3 | 4 | a person-like reach and turn | first hand movement -> the later of E2 / E3: full <= 4 s, 0 at 8 s |
| M4 | 6 | plausible human motion | 5 checks (joint limits, penetration, self-penetration, speed caps, LDLJ of the left hand's reach to E2); x progress |
| M5 | 4 | "turn both open together" | \|t(E2) - t(E3)\|: full <= 0.5 s, 0 at 2 s; gated E2 & E3 |
| M6 | 4 | "bring both hands back to the lap" | mean of both hands' home checks (5 / 20 cm); gated E5 & E6 |

## 2. Contact (30)

| ID | pts | requirement (text) | check -> score |
|---|---|---|---|
| C1 | 6 | "the left hand to the hot lever and the right hand to the cold lever" | 0.5 if the left hand is on the hot lever at E2 (crossing rule), 0.5 if the right hand is on the cold lever at E3; manner, gates nothing |
| C2 | 6 | "Grasp ... at the same time" | one hand on each lever at the same time for >= 0.2 s, the run ending no earlier than 1 s before the first opening crossing and starting no later than the second; 0 unless E2 and E3 |
| C3 | 7 | nothing else touched | allowed contacts: hands and forearms on the faucet, levers, spout, counter / sink, basin, water; legs / pelvis / torso on the chair (and floor); 0.1 s full, 1.5 s zero; x progress |
| C4 | 5 | a person-like turning force | peak NET body force on a lever within 0.3 s of each crossing (E2, E3, E5, E6): full <= 15 N, 0 at 40 N; 0 when no lever was turned |
| C5 | 6 | "The basin stays where it stands" | basin displacement at the end: full <= 2 cm, 0 at 6 cm, 0 if tipped > 20 deg; gated E4 |

## 3. Manipulation (45)

| ID | pts | requirement (text) | check -> score |
|---|---|---|---|
| X1 | 5 | the hot lever turned open | E2 (binary) |
| X2 | 5 | the cold lever turned open | E3 (binary) |
| X3 | 14 | "about two-thirds full" | particles in the basin at the end x v_p / V_brim: band 0.40 / 0.55-0.78 / 0.95; gated E4 |
| X4 | 8 | "warm, mixed water" | mean label of the particles in the basin at the end: band 24 / 30-43 / 47 C; gated E4 |
| X5 | 8 | "turn both levers back ... the water stops" | per lever 0.5: opened (E2 / E3), closed by the body after the fill (E5 / E6), <= 5 deg at the end; gated E4 |
| X6 | 5 | "no water runs over its rim or misses it" | released particles not in the basin at the end / `n_target`: full <= 3 %, 0 at 15 %; gated E4 |

## 4. Gating and anti-exploit

- **Doing nothing** scores 0.00 (M2, M4, C3 x progress; M5, M6, C5, X3-X6 gated; C1, C2, C4, M3 need a turned lever).
  The real 3 s null run scores 0.00 (taskcheck).
- **Every event is gated on the action it names.** E2 / E3 / E5 / E6 need a body link on that lever at the crossing
  (fake `valves_without_body`: 1.97). E4 needs a lever opened by the body first (fake `water_without_faucet`: the water
  placed in the basin with the levers closed, 1.97). Holding the levers without turning them fires nothing
  (`touch_only`: 1.97).
- **Mechanism state is re-checked, not trusted.** The lever angles come from the logged lever poses, the labels from
  those angles by the faucet's law, the released water from the particles leaving the reservoir. Hot only with the
  hook's `faucet_mix_c` rewritten to 36 C still reads 49 C (`hot_only_mix_tampered`: X4 = 0; test
  `test_labels_rebuilt_from_lever_poses`).
- **Outcomes never wait on the manner** (AUTHORING rule 5, hole 5): the levers turned with the forearms still fill the
  basin and lose only C1 + C2 (`forearm_turns`: 88.0); hands crossed lose only C1 (`mirrored_hands`: 94.0, the 14.1
  probe); one hand opening both in turn loses M5 + C2 + half of C1 (`one_hand_both`: 85.8); a 1 s stagger loses only part
  of M5 (`staggered_1s`: 98.6).
- **Amount, temperature and closing are separate.** Overfilled (1.6x) loses X3 and most of X6 (81.6); underfilled (1/3
  of the brim) loses X3 only (86.0); ~24 C water loses X4 only (`too_cool`: 92.0); hot only 56.5, cold only 49.2; the
  water left running loses X3, X5, X6 and the return (60.1); one lever left open 70.0; reopened at the end loses half of
  X5 and part of X3 (91.3); both closed after a splash (no E4) 42.7.
- **Spill denominator** (AUTHORING 14 note, pet_water_bowl CHOICE 1): a fixed amount (the 2/3 count), so leaving the water running
  cannot shrink the share.

Recurring holes (AUTHORING section 14) that apply, and the fake that closes each:

| hole | applies how | fake -> result |
|---|---|---|
| 1 (gated only on a touch) | C2 needs E2 and E3 and a hold overlapping the turns | `touch_only` 1.97 |
| 2 (summed force magnitudes) | C4 takes the NET force | `squeezed_levers` (extra opposing 15 N pairs) 100.0; `hard_turns` (~50 N net) loses only C4 |
| 5 (outcome gated on manner) | events need any body link | `forearm_turns`, `mirrored_hands` |
| 7 (goal reached by nobody) | water only flows from a lever the body turned | `valves_without_body`, `water_without_faucet` |
| 8 (free points) | C5 / X3-X6 gated on E4 | null 0.00 |
| 9 (end state with the hand still doing the job) | the levers stay closed by friction; X5 reads the last frame | `no_return` (hands left at the levers) loses only M6 + the progress share |
| 10 (carrying counted as pushing) | C5 judges the basin, which nobody needs to carry | `basin_pushed` C5 = 0 |
| 20 (full credit when the action never happened) | C4 = 0 without a turn; C1 = 0 without E2 / E3 | `touch_only` |
| 22 (source particles counted in the target) | parked particles are excluded from the basin mask; the spout is 13 cm above the rim | - |

Not applicable: 3 (no increment sums), 4 / 21 (nothing is set down), 6 (one moved object), 11 / 17 (no limp or held
object), 12, 13 (roles are by side, named by the ADL), 14, 15, 16, 18 (allowed: forearms on the counter, sink and faucet),
19.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| Q_ON | 7 deg | chosen | 2 deg past the faucet's 5 deg dead band (a23_basin MIXER q_dead_deg, chosen) |
| Q_OFF | 5 deg | derived | the dead band: no flow at or below it |
| CROSS_S, SWEEP_FRAC | 0.1 s, 50 % | chosen | the crossing rule of kettle_fill, pet_water_bowl |
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| WATER_IN | 20 % of the 2/3 count | chosen | E4 is "the water is reaching the basin", not the amount |
| TARGET_FRAC | 2/3 | derived | the ADL's "about 2/3 full" |
| FILL_BAND | 0.40 / 0.55-0.78 / 0.95 | chosen | "about 2/3" read as 2/3 +- ~1/6 of the brim; 0.95 = brim-full |
| WARM_BAND | 24 / 30-43 / 47 C | chosen | 43 C: the usual cap for hand-washing water (ASSE 1070 thermostatic limit, U); equal opening of the 49 / 15 C supplies = 32 C; hot alone 49, cold alone 15 |
| SYNC_FULL, SYNC_ZERO | 0.5, 2.0 s | chosen | "together"; symmetric bimanual movements start within tens of ms of each other (Kelso et al. 1979, U), 0.5 s leaves margin for a lever that sticks |
| TIME_FULL, TIME_ZERO | 4, 8 s | estimate / chosen | reach ~1 s + take hold ~0.5 s + quarter turn ~1 s (estimate) + margin; 0 at 2x |
| LEVER_FULL, LEVER_ZERO | 15, 40 N | derived / chosen | 0.30 N m cartridge friction (a23_basin, Sedal / Genebre V used as E) / 0.052 m grip radius = 5.8 N; the faucet rig: holds 0.25, turns at 0.40 N m = 4.8-7.7 N; x ~2-3; 0 as pet_water_bowl C5 |
| BASIN_FULL, BASIN_ZERO, BASIN_TILT | 2 cm, 6 cm, 20 deg | chosen | text reading 10 |
| SPILL_FULL, SPILL_ZERO | 3 %, 15 % | chosen | as pet_water_bowl X7 |
| HOME_FULL, HOME_ZERO | 5, 20 cm | chosen | as drink_water / tv_remote |
| PRE_HOLD_S | 1 s | chosen | C2's hold may end up to 1 s before the first crossing (people take hold, then turn) |

Scene numbers (a23_basin.py docstrings): flow 47.5 mL/s per valve at full (both = 95 mL/s, 1.5 gpm WaterSense lavatory
U, even split E); supplies 49 C (DOE / CPSC 120 F, U) and 15 C (E); 102 mm centres (U); lever 65 mm (E); basin 2.85 L
(E, small end of round plastic wash basins, U); v_p 3.46 mL (calibrated in this basin at 450 / 600 / 750 particles:
3.49 / 3.46 / 3.44 mL, feasibility.md section 2).

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings":
1. "Grasp ... at the same time": both hands on the levers together (>= 0.2 s) as the turn starts; any hand contact
   that turns a lever is "taking hold" (pinch, curled grip, fingers on its side). C2, manner.
2. "hot (left) and cold (right)": left hand on hot, right on cold; C1, manner; crossed hands still fill.
3. "turn both open together": the opening crossings within 0.5 s (full) / 2 s (none); M5.
4. "open": past 7 deg; how far is the person's choice.
5. "warm, mixed water": mean label in the basin 30-43 C full, 24 / 47 C none.
6. "about 2/3 full": 55-78 % of the brim full, 40 / 95 % none.
7. "turn both handles closed": each back to <= 5 deg by the body after the water reached the basin, closed at the end;
   together or one after the other.
8. "no overflow": water outside the basin <= 3 % of the 2/3 amount full, 15 % none.
9. Monitoring is not judged as gaze; the fill band shows it.
10. The basin need not be moved; it should end within 2 cm of its start.
11. Both hands end where they started (the lap).

## 7. Lessons applied

- No glue: the levers move only by contact (cartridge friction holds them); the water is the particle emitter's
  particles; the temperature is the computed label. Audit OK after `env.reset()`.
- The reach check came before the items: the faucet was moved from 0.40 to 0.33 m (pinch on each closed lever end:
  class A; on each fully open lever: B).
- The rig came before the items (feasibility.md section 2): the 8 mm stream releases at the law
  with no waits and lands in the basin.
- Fakes: `success_log` 100.00 and 23 EXPLOITS (tasks/wash_basin/fakes.py).

## 8. Feasibility status

No body has run this task. Items nobody has passed yet: all of them. The expected hard parts are the two-handed
simultaneous take-hold of two small levers (7 mm radius, 65 mm long) at 0.27-0.33 m from the counter's front edge, and
closing both at the right fill (the policy must watch the water: the particle positions are observable). See
source/feasibility.md section 4.

## 9. Changes

None yet.
