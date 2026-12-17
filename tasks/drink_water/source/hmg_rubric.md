# HMG rubric: unscrew bottle, pour ¾ cup, re-screw

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. The points are the weights. Every check runs on sim logs only: body and object poses, per-link contact forces and contact points, and fluid particles.

## 0. Primitives

**Logged per frame (60 Hz assumed)**
- Body: joint angles and link poses (pelvis, wrists, palm, 15 finger links per hand).
- Objects: 6-DoF pose of the bottle, cap and cup.
- Contacts: normal force and contact point for each (link, object) pair. `c(link,obj)=1` iff force > **0.5 N**. Contact episodes merge gaps under 30 ms and drop episodes shorter than 50 ms.
- Fluid: particle positions. Inside/outside tests use bottle-interior and cup-interior SDFs.

**Scene constants:** table-top height `z_T` and table polygon; cap radius `R_cap`; seated cap offset `h_seat`; cap offset where the threads disengage, `h_free`; cap rotation needed to free the cap, `φ_eng` (see §5.1); cup interior volume to the rim, `V_cup`; particle count `N`; particle volume `v_p`.

**Derived signals**
- `φ(t)`: cap yaw relative to the bottle, about the bottle axis â, unwrapped. Positive = CCW viewed from above (loosening).
- `h(t)`: cap offset along â, relative to the bottle.
- `ψ(t)`: right forearm twist. This is the twist part (swing–twist decomposition) of the R hand's orientation relative to the R upper arm, about the forearm axis. It works on any skeleton; SMPL-X, for example, spreads pronation across the elbow and wrist joints.
- `tilt(O)`: angle between object O's up-axis and world z.
- *stationary*: linear speed < 1 cm/s and angular speed < 0.1 rad/s, held for ≥ 0.5 s.
- `ramp(x; a→b)`: 1 if x ≤ a, 0 if x ≥ b, linear in between.

**Grasp predicates**
- `cyl(H, O)` (cylindrical/power grasp) holds when all of these are true:
  1. the palm touches O;
  2. at least 3 of {index, middle, ring, little} touch O with at least one phalanx;
  3. the thumb (any phalanx) touches O;
  4. the contact azimuths around O's axis leave no gap > 180°, so the hand wraps the object;
  5. the knuckle line (index MCP → little MCP) is within 45° of O's axis, so the fingers wrap around the object, not over its top;
  6. for the bottle only: every contact is below the shoulder (on the body, not the neck or cap).
- `tripod(R, cap)` holds when all of these are true:
  1. the distal links of the thumb, index and middle fingers all touch the cap;
  2. the palm, ring, little and all non-distal phalanges do not touch the cap;
  3. each fingertip contact is at radius ≥ 0.8·R_cap, i.e. on the edge or side wall, not the top face;
  4. the three contact azimuths leave no gap > 180°, so the fingers surround the cap.

**Turn strokes** (used for both unscrewing and re-screwing)
- *Grip episode*: an interval in which at least 2 of the R {thumb, index, middle} distal links touch the cap.
- *Productive stroke*: a grip episode with Δφ ≥ +45° (unscrew phase) or Δφ ≤ −15° (screw phase; was −45°, changed 2026-11-14: the re-screw happens with the bottle upright on the table, where the seated body's stroke window is small, see §5.9; 15° is set from the measured upright strokes, 15–20° of cap per ~25° of whole-hand turn).
- *Valid release*: a gap between two consecutive productive strokes with ≥ 50 ms of zero R-hand–cap contact, during which the cap counter-rotates ≤ 10°.
- `n_un`, `n_sc`: number of productive strokes in [E5, E6] and in [E13, E14].

**Events.** Each event is the first frame that meets its definition. An undetected event = ∞.

| ID | Event | Definition |
|---|---|---|
| E1 | L hand up | L wrist z > z_T |
| E2 | R hand up | R wrist z > z_T |
| E3 | L grasps bottle | cyl(L, bottle) held ≥ 0.2 s |
| E4 | Bottle lift-off | no bottle–table contact and bottle base ≥ z_T + 3 cm, while cyl(L, bottle) holds |
| E5 | R pinches cap | tripod(R, cap) held ≥ 0.2 s, before E6 |
| E6 | Cap off | no cap–bottle contact and h ≥ h_free + 5 mm |
| E7 | Cap on table | cap touches the table, no hand touches the cap, cap is stationary |
| E8 | R grasps cup | cyl(R, cup) held ≥ 0.2 s |
| E9 | Pour start | ≥ 0.5% of N particles are outside the bottle interior |
| E10 | Pour end | first frame after E9 from which the in-bottle particle count changes < 0.1% of N over the next 1 s |
| E11 | Bottle set down | after E10: bottle touches the table, tilt ≤ 10°, stationary |
| E12 | R releases cup | after E10: no R-hand–cup contact for ≥ 0.2 s |
| E13 | R re-pinches cap | after E7: tripod(R, cap) held ≥ 0.2 s |
| E14 | Cap seated | after E13: \|h − h_seat\| ≤ 1.5 mm, the cap and bottle axes are within 5°, the cap is centred on the bottle axis (≤ 1.5 mm) and touches the bottle (centring and contact added 2026-11-14, §5.10) |
| E15 | Hands released | after E14: neither hand touches the bottle, cap or cup for ≥ 0.2 s |
| E16 | Hands home | after E15: both wrists within 5 cm and 30° of their t=0 pose, stationary |

Progress `p = (number of events detected) / 16`.

## 1. Motion (25 points)

| ID | Pts | Requirement from the text | Check → score |
|---|---|---|---|
| M1 | 7 | Phases happen in the stated order | Fraction of these 14 precedence constraints that hold: E1<E3, E3<E4, E1≤E2, E4<first unscrew stroke, E5<E6, E6<E7, E7<E8, E8<E9, E10<E11, E11<E13, E12<E13, E13<E14, E14<E15, E15<E16. A constraint that involves an undetected event fails. |
| M2 | 2 | The person stays seated | Multiplied by p. 1: the pelvis touches the seat on ≥ 98% of frames. 1: the pelvis stays within 10 cm of its start position. |
| M3 | 3 | "Right forearm rotates back and forth" (unscrewing) | For each productive stroke k: (a) \|Δψ_k\| ≥ 0.5·\|Δφ_k\|, i.e. the forearm drives the cap, not finger gaiting; (b) in the gap before the next stroke, Δψ has the opposite sign and \|Δψ\| ≥ 0.5·\|Δψ_k\| (the return stroke; the last stroke is exempt). Score = strokes passing both / max(n_un, 3). |
| M4 | 3 | Back-and-forth hand rotation drives each re-screw stroke | Same as M3, using screw-phase strokes and dividing by max(n_sc, 3), but the drive signal is the R palm's rotation about the bottle axis â relative to the bottle (forearm, wrist or shoulder may drive; finger gaiting fails), not forearm twist ψ (changed 2026-11-14 with the user's approval, §5.9). |
| M5 | 2 | "Left hand raises the water bottle" to pour | Binary: at E9, the bottle mouth is ≥ 1 cm above the cup rim. |
| M6 | 1 | The hand "reaches towards" the bottle, cap, cup and cap again | Four reaches: L→bottle (L onset→E3), R→cap (R onset→E5), R→cup (E7→E8), R→cap (E12→E13). Onset = wrist speed > 5 cm/s. ρ = wrist path length / straight-line distance. Score = mean of ramp(ρ; 1.6→2.5) over the four reaches; a missing reach scores 0. |
| M7 | 4 | Physically plausible human motion | Multiplied by p. 0.8 points each: no joint exceeds its limit by more than 2°; body penetration into objects, table or chair ≤ 5 mm; self-penetration between non-adjacent links ≤ 5 mm; wrist speed ≤ 2 m/s and pelvis speed ≤ 0.3 m/s; wrist LDLJ (log dimensionless jerk, a smoothness measure) for each reach ≥ the 5th percentile of a human mocap reference set. |
| M8 | 3 | "Both hands … return to their original position" | Gate: E15 (otherwise a hand that never moved would pass). For each hand at episode end: d = wrist distance from its t=0 position; score = ramp(d; 5 cm→20 cm), halved if wrist orientation is more than 30° from its t=0 orientation. Item = mean of the two hands. |

## 2. Contact (30 points)

| ID | Pts | Requirement from the text | Check → score |
|---|---|---|---|
| C1 | 4 | Left hand holds the bottle in a cylindrical grasp, through re-screwing (§5.6) | 1.5: cyl(L, bottle) holds at E3 (binary). 2.5: ramp(miss; 5%→50%), where miss = fraction of frames in [E4, E14] where cyl(L, bottle) fails. |
| C2 | 5 | Right hand uses a tripod pinch, with the thumb, index and middle tips around the cap edge (unscrewing) | q = fraction of grip-episode frames in [E5, E6] where tripod holds. Score = ramp(1−q; 10%→50%). |
| C3 | 4 | "Rotating 3x … with intermittent contacts" | 2.5 for the stroke count: 3 ≤ n_un ≤ 5 → 1; n_un = 2 or 6 → 0.5; otherwise 0 (changed 2026-11-14, from "n_un = 3 → 1; \|n_un − 3\| = 1 → 0.5"). 1.5: fraction of the (n_un − 1) gaps between strokes that are valid releases (0 if n_un ≤ 1). |
| C4 | 2 | "Three fingertips move the cap" to the table | Over [E6, E7]. 1: only the R thumb, index and middle distal links touch the cap, on ≥ 95% of frames. 1: no drop, meaning the hand never loses all contact with the cap before the cap touches the table. |
| C5 | 4 | Right hand holds the cup in a cylindrical grasp | 2: cyl(R, cup) holds at E8 (binary). 2: ramp(miss; 2%→30%) over [E9, E10]. |
| C6 | 3 | Right hand uses a tripod pinch (re-screwing) | Same as C2, over [E13, E14]. Gate: the cap turns ≥ 45° CW inside grip episodes in that window (added 2026-11-14, §5.10), so a pinch held without screwing scores 0. |
| C7 | 2 | "Rotating 3x to screw" | 1.5: n_sc ≥ 3 → 1; n_sc = 2 → 0.5; otherwise 0 (no upper bound; changed 2026-11-14, §5.9; was the C3 count rule). 0.5: fraction of gaps that are valid releases. |
| C8 | 4 | Each hand touches only its own objects, and nothing else is touched | Multiplied by p. Allowed contacts: L hand with the bottle and table top; R hand with the cap, cup and table top; both hands with the thighs (lap); forearms with the table top; pelvis and legs with the chair and floor. Every other (link, object) contact adds to the violation time T_v. This includes a hand touching the other hand's object, a non-hand link touching the bottle, cap or cup, and any link touching the table's underside or edge (contact normal pointing down or sideways), including on the way back under the table. Score = ramp(T_v; 0.1 s→1.5 s). |
| C9 | 2 | "Both hands release their grasp" once the cap is screwed | Binary: E15 is detected. Because E15 must come after E14, this check cannot be passed by never touching anything. |

## 3. Manipulation (45 points)

| ID | Pts | Requirement from the text | Check → score |
|---|---|---|---|
| X1 | 2 | Left hand lifts the bottle | Binary: E4 is detected, and at E4 only L-hand links touch the bottle. |
| X2 | 2 | Bottle stays up from lift until set-down | Gate: X1. 1: the bottle touches the table on ≤ 1% of frames in (E4, E11). 1: over [E4, E11], the bottle's pose in the L-palm frame drifts ≤ 1.5 cm and ≤ 15°. This includes spinning about â under the unscrewing torque. |
| X3 | 6 | Cap is unscrewed counter-clockwise | 5: E6 is detected. Gate: cumulative φ ≥ 0.9·φ_eng at E6, so the cap came off by turning the threads, not by penetration or a solver glitch. 1: CW rotation inside grip episodes in [E5, E6] totals ≤ 15°. |
| X4 | 3 | Cap is placed "at a location on the table" | Gate: X3. 2: at E7, the cap touches only the table top, inside the table polygon and ≥ 3 cm from the edge. 1: the cap moves ≤ 2 cm between E7 and E13. |
| X5 | 4 | Cup is "stabilized on the table" | Gate: E8. Over [E8, E10], 1 point each: the cup touches the table on ≥ 99% of frames; tilt ≤ 5°; base drifts ≤ 2 cm horizontally; base lifts ≤ 3 mm. |
| X6 | 8 | Cup is filled three-quarters (by height) | f = water height / cup inner height to the rim, measured 1 s after E11 (or at episode end if there is no E11). Water height is computed from the in-cup volume V = (particles in the cup interior)·v_p by solving ∫₀^h A(z) dz = V, where A(z) is the cup's interior cross-section. This is less noisy than reading the height of the top particle and still works for a tapered cup. Score = ramp(\|f − 0.75\|; 0.10→0.30), i.e. full credit for 65–85%. |
| X7 | 8 | Pouring happens "without spilling" | Gate: f ≥ 0.25. s = fraction of N outside both the bottle interior and the cup interior at episode end, after 1 s of settling. Particles on the hands, the table or the cup's outside count as spilled. Score = ramp(s; 0.5%→5%). |
| X8 | 3 | Bottle is "set down on the table" | Gate: X1. Binary: E11 is detected and the bottle rests on the table top inside the polygon; the only other contact allowed is the L hand. |
| X9 | 6 | Cap is screwed back on | Gate: X3. 5: E14 is detected. Gate: net Δφ ≤ −0.9·φ_eng over [E13, E14], so the cap was threaded on, not pushed on. Partial credit of 2.5 if the cap is not seated but has turned net Δφ ≤ −0.5·φ_eng over [E13, end] while touching the threads. 1: CCW rotation inside grip episodes in [E13, E14] totals ≤ 15°. |
| X10 | 3 | End state is intact | Gate: X3 and f ≥ 0.25. At episode end, after 1 s of settling, 0.75 each: the bottle is upright (≤ 10°) on the table; the cup is upright (≤ 5°) on the table; \|f_end − f\| ≤ 0.03; no object is on the floor or off the table. |

## 4. Gating and anti-exploit

- Gates apply only where an item could otherwise be passed by doing nothing: no-spill without pouring (X7), a stable cup without touching it (X5), a seated cap without ever removing it (X9). Everywhere else, partial credit adds up freely.
- The hygiene items (M2, M7, C8) are multiplied by progress p. A motionless agent therefore scores about 0 on them instead of 10. The return-home check (M8) is gated on E15 for the same reason. Overall, doing nothing scores about 0.
- M3 and M4 divide by max(n, 3), so one perfect stroke cannot earn full marks.
- X3 and X9 require rotation consistent with the threads, so a solver glitch that pops the cap off or on earns nothing.
- Calibrate every threshold on 5–10 human demos of this task (mocap or teleop). If a good human demo fails an item, that item's threshold is wrong.

## 5. Assumptions from ambiguous text (decide before implementing)

1. **Decided.** "Rotating 3x" means 3 grip–turn–release strokes, not 3 full revolutions (that would take about 8 strokes). Set φ_eng ≈ 360–420° in the scene so that 3 natural strokes of about 120–140° each are needed.
2. CCW is viewed from above, looking down the bottle axis (standard right-hand thread).
3. The bottle stays in the L hand and off the table from lift until set-down, as implied by "lifts … sets down". X2 is worth only 2 points in case that reading is wrong.
4. The text states intermittent contact only for unscrewing. Re-screwing applies the same pattern at a lower weight (C7).
5. **Decided.** "Three-quarters" is measured by height, with some tolerance: full credit for 65–85% (X6).
6. "Both hands release their grasp" implies the L hand is still holding the bottle (now on the table) while the R hand re-screws the cap. C1 therefore requires the L grasp through E14.
7. "Original position" is read as the wrist pose at t=0 (position and orientation). Finger posture is not scored, and neither is which way up the cap sits on the table.
8. Hands starting under the table is part of the scene's initial state. The rubric scores L-before-R ordering, the hands clearing the table edge on the way up and back (M1, C8), and the return to the start pose (M8).
9. **Decided (2026-11-14).** The re-screw happens with the bottle upright on the table (assumption 6), and the text names no forearm for it. Seated, the cap then sits 7–9 cm below the shoulder, so the forearm cannot line up with the cap axis and each stroke turns the cap only a few tens of degrees. For the screw phase only: a productive stroke needs Δφ ≤ −15° (the measured upright strokes turn the cap 15–20° each, so a full re-screw takes ~20 strokes rather than the text's 3), M4 uses the hand's rotation about the bottle axis, and C7 gives full credit for ≥ 3 strokes with no upper bound. The unscrew phase is unchanged.
10. **Decided (2026-11-14; found in test runs).** E14 needs the cap centred on the bottle axis and touching the bottle: height and tilt alone fired for a cap carried past the bottle at the seat's height. C6 needs ≥ 45° of CW cap rotation inside grips: a re-pinch held to the end earned C6 in full with no re-screw.
