# soda_pour (ADL-035) rubric: Open a can of soda and pour it into a glass

Draft v1 (2026-11-15). Seated at the dining table (the ADL's workstation). Pattern: tasks/liquid_medicine
(pour, particles) with the authoring rules (either hand, AUTHORING 14 holes 1-20). Implementation:
tasks/soda_pour/rubric.py; fakes: tasks/soda_pour/fakes.py; tests: tests/test_rubric_soda_pour.py.

## 0. Primitives

- **Logged:** the body links; objects `can` (entities can, can_tab, can_panel), `can_tab`, `can_panel` (their frames),
  `glass`; particles `soda` (900, v_p 0.28 mL); extra/can_panel_{x, xp, broken, tau} (the M1 law), extra/can_tab_q.
- **Scene constants:** can mass_full 0.38 kg, interior profile, mouth, panel (law, frictionloss, open torque 0.16 N m),
  tab (pivot, levers); glass interior profile, V_cup 205 mL.
- **Derived signals:** tab and panel angles about the can's local +y from the logged frames (q_can^-1 q_part); the
  panel angle cross-checked with extra/can_panel_x (3 deg); particles inside each container's interior (of those in
  the can at t = 0; a particle inside the can is never counted in the glass: CHOICE SP-1); "ever in the glass" per particle; overflow = left the glass after entering it; missed = left the
  can, never in the glass.
- **Grasp predicate:** K.grasped_by (thumb or palm opposing >= 2 long fingers, > 0.5 N), either hand.

| ID | Event | Definition (first frame meeting it; undetected = infinity) |
|---|---|---|
| E1 | Hand on the can | a hand link touches the can, tab or panel |
| E2 | Tab lifted | tab angle >= 20 deg, a body link on the tab in the 0.5 s before |
| E3 | Can opened | panel angle >= 45 deg (matching the logged angle within 3 deg), a body link on the tab OR the panel in the 1 s before (hole 15: the tab pushes the panel) |
| E4 | Pour start | after E3: >= 3 particles in the glass, the can grasped by a hand and tilted >= 45 deg in the 0.5 s before (hole 7) |
| E5 | Pour end | after E4: glass count steady (< 1 particle change) over 1 s, can within 30 deg of upright |
| E6 | Can set down | after E5: can upright (<= 15 deg) on the table, still, no body link, for 0.5 s |
| E7 | Hands home | after E6: both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in order | fraction of E2<E3, E3<E4, E4<E5, E5<E6, E6<E7 |
| M2 | 2 | Stays seated | K.check_seated; x progress |
| M3 | 4 | A person's pace (~15-20 s) | earlier wrist onset -> E7: full <= 30 s, 0 at 60 s |
| M4 | 5 | Plausible motion | K.check_plausibility (can, glass; table, chair); x progress |
| M5 | 3 | "pour slowly" | gate E4; peak can tilt rate from 0.3 s before the flow onset (>= 3 particles out of the can; not before E4 - 3 s) to 1 s after E4: full <= 120 deg/s, 0 at 360 (CHOICE SP-3) |
| M6 | 4 | "tilt the glass" | gate E4; share of inflow frames with the glass grasped and >= 15 deg off vertical: full >= 50 % |
| M7 | 3 | Hands back to the lap | gate E6; mean of K.check_home R and L |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 4 | The can is steadied while the tab is lifted | over the last tab-contact run up to E3 (else E2), a hand link on the can's body: full >= 50 % of the frames |
| C2 | 6 | A hand holds the can in a grasp through the pour | gate E4; grasped by EITHER hand at E4 and over [E4, E5] (hole 13) |
| C3 | 5 | A person-like grip while pouring | gate E4; K.grip_load of the hand holding the can at E4, full can mass: full 4.5-6.2, 0 below 2 / above 12 |
| C4 | 6 | Only hands touch can, tab, panel, glass, soda; forearms on the table top | K.check_allowed_contacts; x progress |
| C5 | 5 | A person-like force on the tab | peak hand force on the tab over the lift run: full <= 30 N, 0 at 60 N; 0 when the tab was never touched (hole 20) |
| C6 | 4 | The can is set down gently | gate E6; peak can-table force from 0.3 s before the landing (the can-table contact run that ends at E6, not before E5) to 0.3 s after E6: full <= 10 N, 0 at 30 N (CHOICE SP-2) |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 4 | The pull tab is lifted | E2 |
| X2 | 12 | **The can is open** (success 1) | E3 |
| X3 | 5 | Soda poured from the held, tilted can | E4 |
| X4 | 14 | **The glass is at least half full** (success 2) | E4 detected and the glass upright (<= 30 deg) at the end; particles in the glass at the end: full >= 50 % of V_cup (367), 0 at 25 % (183) |
| X5 | 5 | **No overflow** (success 3) | gate E4; particles that entered the glass and end outside it: full 0, 0 at 6; x min(1, fill / half) (hole 20 / 8) |
| X6 | 3 | Little soda misses the glass | gate E4; missed share of what left the can: full <= 5 %, 0 at 25 %; x min(1, fill / half) |
| X7 | 2 | The can is set down upright | E6 |

## 4. Gating and anti-exploit (AUTHORING 7.2 and 14)

- Manner items (M5, M6, C1, C3, C5) never gate an event. The chain E2 -> E3 -> E4 needs only the mechanism state plus
  "moved by the body"; E3 accepts the body on the tab OR the panel (hole 5 / 15), the tab manner is X1.
- Hole 1 (touch-only gate): E2 / E3 need the part's angle AND a body link on it; X4 needs a valid pour (E4) whose can
  is grasped and tilted. Fakes: `panel_opens_alone` (panel turned with no body contact), `tab_touched_only` (finger on
  the tab 0.3 s, no lift).
- Hole 2 (summed force): C5 is a single-finger lift force on a part (magnitude ~ net); the grip item uses the kit's
  grip_load. No push / pull item on a fixture.
- Hole 3 (wiggle): no counted increments (state thresholds only).
- Hole 4 (tap after landing): E6 needs 0.5 s without a body link; fake `tap_after_setdown` keeps E6 (the hold window
  starts again after the tap, the item stands).
- Hole 5 (outcome gated on manner): fake `panel_poked` (a finger pushes the panel in, the tab untouched): E3 fires, only
  X1 (and C5) are lost.
- Hole 6 (perturbed starts): gap-checked draws (>= 75 mm kept); `hgb taskcheck --starts`.
- Hole 7 (contactless goal): fake `fake_pour` (particles appear in the glass while the can stands on the table): no E4,
  X3 / X4 0, gated items off.
- Hole 8 (free points): X5 / X6 gated on E4 and scaled by the fill reached; fake `trickle` (5 particles poured) keeps
  little of X5 / X6.
- Hole 9 (end state with the hand on): X4 reads the glass's content, which a held glass keeps; the glass may stay in
  the hand (reading 7). The can's set-down E6 needs no body link.
- Hole 13 (role pinned to a hand): C2 holds for either hand; fake `left_hand_roles` (mirrored: the left hand lifts the
  tab and pours) >= 95.
- Hole 20 (full credit for an absent action): C5 0 without tab contact; X5 / X6 scaled by the fill; fake `no_tab_touch`.
- Overflow: fake `overflow` (the glass filled, then 20 particles leave it to the table): X5 0.
- In-can particles at the rim (CHOICE SP-1): fake `rim_dip_no_pour` (the can tilted 60 deg with its mouth 1 cm over
  the rim, nothing poured): no E4, X3 / X4 0, the pour-gated items off.
- Slam at the landing (CHOICE SP-2): fake `slam_setdown` (40 N at the landing, let go 0.4 s later): C6 0.

## 5. Threshold labels

All in rubric.py's constants with their labels: TAB_LIFT 20 deg (chosen, past the rig's 9 deg pop), PANEL_OPEN 45 deg
(chosen), PANEL_XCHECK 3 deg (chosen), POUR_TILT 45 deg / POUR_START 3 / POUR_END (as liquid_medicine), HALF 0.5 (the
ADL's criterion), FILL_ZERO 0.25 (chosen), OVERFLOW 0 / 6 particles (chosen), SPILL 5 / 25 % (chosen, as refill_soap),
TIME 30 / 60 s (estimate / chosen), TILT_RATE 120 / 360 deg/s (chosen, as refill_soap), GLASS_TILT 15 deg / 50 %
(chosen), STEADY 50 % (chosen), GRIP band (derived, AUTHORING 7.4), LIFT_N 30 / 60 N (chosen), SETDOWN 10 / 30 N
(chosen, as refill_soap). Mechanism: ring force ~15 N (estimate).

## 6. Ambiguity list

As text.md "## Ambiguities and readings" 1-8.

## 7. Time and force bands

- Time: a person opens and pours a can in ~15-20 s (estimate, no timed source); full <= 30 s, 0 at 60 s; episode 60 s.
- Forces: tab ~15 N to open (estimate; the rig opens at 15.4 N); C5 full <= 30 N; the can tips unsteadied at ~2.3 N of
  lift; set-down <= 10 N full.

## 8. Feasibility status

Mechanism and pour rigs pass (source/feasibility.md s.2-3); reach in feasibility.md s.1. No body has passed any item
after E1 (feasibility.md s.5).

## 9. Changes after review (CHOICEs; 2026-11-15)

- **CHOICE SP-1 (major hole H: points without the pour).** Old: a particle counted 'in the glass' when inside the
  glass's interior grown by 3 mm, whether or not it was still inside the can. With the can's mouth near the rim the
  can's interior overlaps that region: a rig probe (the rig B path, mouth 1 cm over the rim)
  counted 44-67 in-can particles 'in the glass' at 60-88 deg of tilt, before rig B's ~82 deg
  flow onset, so E4 fired with nothing poured. Fake (probe3): the can tilted 60 deg at the rim, nothing poured =
  75.0 (E4, E5, X3 5, C2 6, C3 5, M6 4 paid) against 31.4 without the overlap. New: a particle inside the can's interior
  is never in the glass (counts(): glass & ~can); this feeds E4, E5, M6's inflow frames, X4 and the overflow / missed
  split. Fake `rim_dip_no_pour`: no E4, total <= 35. Success unchanged (100).
- **CHOICE SP-2 (moderate hole H: a slam unseen).** Old: C6 read the can-table force within 0.3 s of E6, and E6 is the
  first frame of the 0.5 s hands-off window, so a landing more than 0.3 s before the let-go was never read (probe:
  a 40 N or 80 N spike at the landing, let go 0.4 s later = C6 4/4; the success fake itself lands at 12.6 s and lets go
  at 13.0 s). New: the window runs from 0.3 s before the landing (the first frame of the can-table contact run that
  ends at E6, not before E5) to 0.3 s after E6. Fake `slam_setdown`: C6 0, nothing else lost. Success unchanged.
- Rig evidence for X5 / X6 (no change): a rig probe poured to 55 % and tilted back along the pour path, then away:
  overflow 0, missed 0 at the mouth 3 cm and 1 cm over the rim (fill 67 %), so 'no overflow' and 'little missed' are
  reachable at a careful pour.
- **CHOICE SP-3 (minor (c): the tilt-up judged as the pour).** Old: M5 took the peak
  can tilt rate over [E4 - 3 s, E4 + 1 s], which includes the tilt that brings the can from upright to its lip before
  any soda flows (rig B's onset ~82 deg). "Pour slowly" is about the rate while soda flows (foam); bringing the can to
  its lip briskly and then tipping it slowly is the common way to pour, and the 120 deg/s band (chosen, no source)
  was never meant for the transport: a min-jerk 0 -> 70 deg tilt-up in 0.7 s peaks at ~190 deg/s (estimate; no timed
  source for the tilt-up). New: the window opens 0.3 s (TILT_LEAD_S, chosen) before the flow onset, the first frame
  from E3 on with >= 3 of the can's particles outside its interior (POUR_START, as E4), and never before E4 - 3 s; it
  still closes 1 s after E4. Fakes: `quick_tilt_up_slow_pour` (to 70 deg in 0.7 s, a
  0.3 s pause, then 70 -> 120 deg over 2 s with the flow from ~82 deg) M5 2.19 -> 3.00 / 3 (99.19 -> 100.0);
  `fast_pour` (0 -> 120 deg in 0.8 s straight through the onset) M5 1.02 / 3 before and after (a fast pour is still
  caught); success unchanged (100). A relaxation under the change rule (c), not because a policy failed it (no policy
  has run this task). No stored runs to re-score. taskcheck --qa --no-sim READY, 21/21 exploits, 26 tests.
