# sippy_cup (ADL-092): rubric

2026-11-15. Implements tasks/sippy_cup/rubric.py; text.md is the text the model reads. Structure as
tasks/refill_soap/source/rubric.md and tasks/baby_bottle/source/rubric.md (docs/AUTHORING.md section 7).

## 0. Primitives

Logged: entities `jug` (drink_water's threaded bottle), `jug_cap`, `cup` (a15_sippy_cup: cup builder + snap bead), `cup_lid`
(lid + 12 skirt fingers), `table`, `chair`, `milk` (750 particles); object frames jug, jug_cap, cup, cup_lid;
extra/cup_lid_finger_q (12 finger spreads, rad; LidLogHook reads joints only).
Constants: jug_cap h_seat / h_free / phi_eng (the thread), jug interior_profile / mouth_z, cup interior_profile / V_cup
(0.219 L) / rim_z, cup_lid snap.lid_z_on_cup (the snapped lid frame in the cup frame); particles v_p 2.8e-7 (drink_water's
cup calibration; this cup's radius 29-32 mm is within 2 mm of it).
Thread signals (refill_soap, drink_water CHOICE 2 / 3): the cap's yaw relative to the bottle counted only while it touches
the bottle (gated increments), NET turn; seated = drink_water E14 (height within min(1.5 mm, 10 %), coaxial 5 deg, on axis
1.5 mm). Milk: particles inside the cup / bottle profiles (3 mm margin), of those in the bottle at t = 0.
lid_snapped = lid frame within 1 mm of lid_z_on_cup (cup frame), centred within 1.5 mm, axis within 6 deg, every finger
spread <= 5 deg.

| ID | event | definition |
|---|---|---|
| E1 | a hand up | a palm above the table top |
| E2 | cap unscrewed | first frame off (>= 5 mm above h_free, not touching), with NET CCW turn >= 80 % phi_eng before it and a hand on the cap on >= 50 % of its turning frames |
| E3 | milk poured | after E2: >= 1 % of the milk in the cup (not while still inside the jug: CHOICE SC-1), the bottle grasped and tilted >= 45 deg in the 0.5 s before |
| E4 | pour ended | after E3: cup count steady (< 0.5 % N over 1 s), bottle within 30 deg of upright |
| E5 | recapped | after E2 and E4: seated after NET CW turn >= 90 % phi_eng with a hand on the cap on >= 50 % of turning frames |
| E6 | lid snapped | after E3: lid_snapped held 0.5 s, a hand on the lid in the 1 s before |
| E7 | lid let go | after E6: no hand on the lid >= 0.2 s, still snapped |
| E8 | hands home | after E5 and E7: both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)
M1 7 order (E1<E2<E3<E4<E5<E6<E7<E8, E4<E6); M2 2 seated (x progress); M3 4 time (first onset -> last of E5 / E7: full
<= 45 s, 0 at 90 s); M4 6 plausibility (x progress); M5 2 reach path (first hand on the bottle, to E2); M6 4 hands home
(gate E7).

## 2. Contact (30)
C1 7 bottle never dropped between E3 and E5 (longest run with no hand and no support: full <= 0.1 s, 0 at 0.5 s; gate
E3); C2 4 grip / load of the grasping hand(s) while the bottle is lifted, band 2.0 / 4.5 / 6.2 / 12.0 (load = bottle +
milk still in it); C3 8 allowed contacts (x progress: hands on bottle, cap, cup, lid, milk, table top; forearms on the
table top and milk; milk may touch any link); C4 4 peak NET hand force on the lid in the second before E6: full <= 25 N,
0 at 50 N; C5 4 the cup's travel while no hand is on it: full <= 1 cm, 0 at 4 cm (gate E3; hole 10); C6 3 a thumb
opposing a finger on the cap on >= 80 % of its turning frames (0 at 40 %).

## 3. Manipulation (45)
X1 6 E2; X2 5 E3; X3 12 fill at the end = cup count x v_p / V_cup, band 45 / 65 / 85 / 100 % (gate E3); X4 8 E5 and seated
at the end (gate E2); X5 10 E6, E7, snapped at the end, no hand on the lid at the end (gate E3); X6 4 spill = (milk out of
the bottle - milk in the cup) / milk out of the bottle at the end: full <= 5 %, 0 at 25 % (gate E3).

## 4. Gating and anti-exploit (AUTHORING 14 holes 1-16; fakes.py EXPLOITS)
- hole 1: X3 / X5 / X6 / C1 / C5 gated on E3 (poured from the held bottle); X4 on E2. fake_pour (milk appears, bottle
  upright on the table): no E3, X2 / X3 / X5 0.
- hole 2: C4 is the NET force on the lid (force x normal), C2 a grip ratio (summed magnitudes, correct for grip).
- hole 3: the thread turn is NET (gated increments summed): cap_wiggled_off (+-60 deg rocking, then lifted) no E2.
- hole 4: E7 = the first 0.2 s with no hand after E6.
- hole 5: E6 needs any hand on the lid (no grasp shape); steadying the cup is not required.
- hole 6: only the cup moves (lid_at absolute): gaps >= 9 cm; --starts.
- hole 7: E6 needs a hand on the lid in the second before the snap: lid_without_hand no E6.
- hole 8: every end-state item gated on its moving event; do-nothing <= 2.
- hole 9: X5 needs E7 and no hand at the end: lid_never_let_go loses X5 and M6.
- hole 10: C5 counts only the cup's travel with no hand on it (steadying or lifting it is free).
- hole 11: milk may touch every link.
- hole 12: the fill band is read against the cup's own profile volume; the lid's snapped height comes from the builder's
  geometry and the rig (an unsnapped lid rests 3.5-10 mm higher than a snapped one, snap rigs: SNAP_DZ 1 mm separates them).
- hole 13: no role is pinned: C2 sums the hands that grasp; other_hand_turns keeps every event.
- holes 14-16: no speed band, no part-through-part motion, no tool stroke.
- hole 22 (CHOICE SC-1): a particle still inside the jug is never in the cup; rim_dip_no_pour (nothing poured, the
  mouth 0.5 cm over the rim, 20 in-jug particles in the cup's +3 mm region): no E3 / E4, X2 / X3 0.
- Others: cap_pulled_off (no E2), cap_pushed_on (no E5), not_recapped, underfilled (X3), spilled (X6), lid_rests_on_top
  (fingers spread on the bead, 4.5 mm up: no E6), no_lid, cup_shoved (C5), hard_press (C4), slow (M3), no_return (M6).

## 5. Thresholds and their status
HOLD_S 0.2 s chosen; OFF_M 5 mm as drink_water; UNSCREW_FRAC 0.8 chosen (refill_soap); SCREW_FRAC 0.9 (scaled to the cap's height at the first seated frame, task v2) + seat tolerances
as drink_water CHOICE 3 / 12; TURN_HAND_FRAC 0.5 chosen; POUR_TILT 45 deg, POUR_START 1 %, POUR_END 1 s / 0.5 % as
refill_soap (chosen); FILL_BAND 45 / 65 / 85 / 100 % chosen ("about 3/4"); SNAP_DZ 1 mm, SNAP_XY 1.5 mm, SNAP_TILT 6 deg,
FINGERS_BACK 5 deg, SNAP_HOLD 0.5 s chosen (baby_bottle); PRESS_BEFORE 1 s chosen; C1 0.1 / 0.5 s chosen (kettle_fill);
M3 45 / 90 s estimate (~25-30 s) / chosen; GRIP_BAND derived 4.5-6.2 (AUTHORING 7.4) / chosen 0-points; C4 25 / 50 N
derived (rig snap 9-12 N level from near centre x ~2.5 overshoot, Armstrong 1994 as tv_remote C4; the lead-in rig: 6-15 N from up to 3 mm off) / chosen; C5 1 / 4 cm chosen; CAP_DIGIT 0.8
chosen (refill_soap); spill 5 / 25 % chosen (refill_soap); home 5 / 20 cm chosen.

## 6. Assumptions from ambiguous text
text.md readings 1-8.

## 7. Lessons applied
refill_soap's thread signals (NET turn, hand fraction), baby_bottle's snap reading (pose + fingers back + hold), hole 7
for the lid (pressed by a hand), hole 10 for the cup.

## 8. Feasibility status
source/feasibility.md: reach and the snap rig. No body has attempted the task.

## 9. Changes after review (the change rule, AUTHORING 12)

- **CHOICE SC-1 (pour events without a pour; AUTHORING section 14 hole 22).** Old: a particle counted in the cup (`in_cup`) when inside its interior grown by 3 mm, even while still
  inside the jug. The success fake pours from 2 cm over the rim, where the two interiors do not overlap, but a jug
  whose mouth is 0.5 cm over the rim (or at it) overlaps the cup's +3 mm region. Probe:
  nothing poured 19.48; with the mouth 0.5 cm over the rim and 20 particles still in the jug lying
  in the overlap, E3 / E4 fire and the total is 82.70 (mouth 1 cm over the rim: only 3 overlap points, no E3). New: a
  particle inside the jug's interior is never in the cup (`cup & ~jug`), as liquid_medicine LM-1 / refill_soap RS-1 /
  soda_pour SP-1; the end fill is read after the jug is put away and recapped, so normal runs score the same. Fake
  `rim_dip_no_pour`: 82.70 -> 19.48, no E3 / E4. Success unchanged (98.80). No stored runs to re-score. taskcheck
  --qa --no-sim READY, 17/17 exploits, 21 tests.
- **Task v2 (2026-11-22; rule (c), an implementation gap against the documented reading).** *Old:* E5 needed a net CW turn >= 0.9 phi_eng over [st, f], f = the first seated frame; the seat tolerance (10 % of
  the travel, 0.35 mm) lets f fire after ~0.9 phi_eng of thread turn, so a correct re-screw sat on the threshold (a run:
  0.899 phi_eng with the cap seated and held to the end; another passed at exactly 0.900). Section 5 already cited drink_water
  CHOICE 3, whose rubric scales the need to the cap's height at f. *New:* need = 0.9 phi_eng x clip((h_free - h(f)) /
  travel, 0, 1), as bottle_backpack v2. cap_pushed_on and the new cap_half_turned_pushed still fail E5.
