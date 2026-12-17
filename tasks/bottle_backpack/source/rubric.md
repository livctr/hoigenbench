# bottle_backpack (ADL-089): rubric

2026-11-15. Implements tasks/bottle_backpack/rubric.py; text.md is the text the model reads.
Structure as tasks/tv_remote/source/rubric.md (docs/AUTHORING.md section 7); the lid signals are refill_soap's /
drink_water's, the faucet signals kettle_fill's.

## 0. Primitives

Logged: entities `bottle` (shell + neck), `cap` (the lid), `backpack` (pack + `backpack_pocket`), `faucet` (the lever's
grip), `faucet_lever`, `faucet_mount`, `faucet_spout`, `table` (counter + basin), `chair`, `water` (1400 particles);
object frames `bottle` (base centre, z up), `cap` (centre of its underside), `backpack` (base centre), `faucet`;
extra/faucet_q (rad, the lever lift), the emitter's flow / supplied / released counters (not trusted), the thread's
extra/cap_thread_* (not used: the lid is judged from poses).

Scene constants: bottle interior_profile and V_interior (0.380 l to the mouth); cap h_seat, h_free, phi_eng (390 deg);
backpack pocket {centre_local (axis foot on the floor's top), r_in 38 mm, depth 0.10 m}; top-level particles v_p
2.8e-7 m^3, mass_each; the emitter's reservoir box (released = outside it).

Derived signals:
- n_in(t): particles inside the bottle interior (containers.Profile, the logged bottle pose); full count
  target = ceil(0.80 V / v_p) = 1086; n_released(t): particles outside the reservoir box.
- lid: turn increments = its yaw relative to the bottle while it touches the bottle (as drink_water), counted NET;
  rel = the lid's position in the bottle frame; seated = |rel_z - h_seat| <= min(1.5 mm, 10 % of the thread travel),
  coaxial within 5 deg, on the axis within 1.5 mm, touching (drink_water E14).
- pocket_local(t): the bottle's base centre in the pocket frame (the backpack's logged pose); in_sleeve = within r_in of
  the axis, between the floor (-5 mm) and the rim; in_pocket = within r_in - R_bottle + 2 mm of the axis, <= 1 cm over
  the floor, <= 10 deg from the pack's axis.
- held = grasped (K.grasped_by: thumb or palm opposing >= 2 long fingers) by either hand; holder = the hand that grasps
  the bottle on more frames.
- Crossing rule (kettle_fill's): a lever crossing counts when a hand or forearm touches the lever within 0.1 s of
  the crossing or on >= 50 % of the frames of the sweep that ends at it.

Events (either hand for every role, AUTHORING 14.1):

| id | event | detection |
|---|---|---|
| E1 | Bottle grasped | either hand grasps the bottle for >= 0.2 s |
| E2 | Lid off | the lid >= 5 mm above h_free, not touching the bottle, after a NET CCW turn >= 80 % of phi_eng with a hand on the lid on >= 50 % of its turning frames |
| E3 | Faucet on | lever >= 4 deg by the crossing rule |
| E4 | Water in | after E2 and E3: n_in >= 10 % of the full count |
| E5 | Faucet off | after E4: lever <= 2 deg (the dead band) by the crossing rule |
| E6 | Lid back on | after E2 and E4: seated after a NET CW turn >= 90 % of phi_eng with a hand on the lid on >= 50 % of its turning frames |
| E7 | In the pocket | after E6 (else E4, else E1): in_pocket, the pack upright (<= 10 deg), no body link on the bottle or lid and the bottle still, for 0.5 s; a body link on the bottle within 0.3 s after its base passed the rim (the last entry into the sleeve) |
| E8 | Hands home | after E7: both wrists within 5 cm / 30 deg of their start, stationary |

## 1. Motion (25)

| id | pts | item | check |
|---|---|---|---|
| M1 | 6 | Steps in the stated order | E2 < E4, E3 < E4, E4 < E5, E4 < E6, E6 < E7, E7 < E8 (K.check_order) |
| M2 | 2 | Stays seated | K.check_seated (progress multiplier) |
| M3 | 4 | Person-like time | first hand onset to E7, needs E6 and E7: full <= 70 s, 0 at 140 s |
| M4 | 6 | Physically plausible motion | K.check_plausibility (progress multiplier) |
| M5 | 3 | The open bottle with water in it is kept upright | gated E4: peak tilt from E4 to E6 (else the end) on frames with >= 10 % of the full count inside: full <= 20 deg, 0 at 45 deg |
| M6 | 4 | Both hands return to the lap | gated E7: K.check_home both hands (full 5 cm, 0 at 20 cm) |

## 2. Contact (30)

| id | pts | item | check |
|---|---|---|---|
| C1 | 5 | The lid is turned with the fingertips | a thumb and a long finger on the lid on >= 80 % of its turning frames (else half credit scaled) |
| C2 | 5 | The other hand holds the bottle while the lid turns | the hand not on the lid touches the bottle on >= 70 % of the lid's turning frames (scaled) |
| C3 | 6 | Only the hands touch things | K.check_allowed_contacts: hands on bottle, lid, pack, faucet parts, counter, water; forearms on counter, water, bottle, lid, pack (hole 18) (progress multiplier) |
| C4 | 4 | Person-like grip | holder's summed normal force / ((bottle + water inside) x |a - g|), median over held-lifted frames: band 2 / 4.5 / 6.2 / 12 |
| C5 | 5 | Never dropped | from the first lift to E7: longest run with the bottle neither grasped, touched by the body nor resting on a support (counter, basin, pack): full <= 0.1 s, 0 at 0.5 s |
| C6 | 2 | Person-like lever force | peak NET hand force on the lever within 0.3 s of E3 / E5: full <= 15 N, 0 at 40 N |
| C7 | 3 | Lowered into the pocket gently | gated E7: peak NET pack-on-bottle force from 0.3 s before the landing (start of the contact run ending at E7) to 0.3 s after E7: full <= 15 N, 0 at 40 N |

## 3. Manipulation (45)

| id | pts | item | check |
|---|---|---|---|
| X1 | 5 | The lid is unscrewed | E2 |
| X2 | 3 | The faucet is turned on by a hand | E3 |
| X3 | 12 | **The bottle ends full** | gated E4: fill = n_in(end) v_p / V: full >= 0.80, 0 at 0.50 |
| X4 | 4 | The faucet is turned off | gated E3: E5 and the lever <= 2 deg at the end |
| X5 | 7 | **The lid is screwed back on tight** | gated E2: E6 and seated at the end |
| X6 | 10 | **The bottle sits in the side pocket** | E7, in_pocket at the end, no body on it at the end, the pack upright at the end |
| X7 | 4 | Little water spilled | gated E4: (released - inside) at the end / full count: full <= 5 %, 0 at 25 % |

Success = X3, X5 and X6 at full credit.

## 4. Gating and anti-exploit

- Rule 5: manner items (M5, C1, C2, C4-C7) never gate an event; the outcome events need only the mechanism state and a
  body on the moved part (E2 / E6: a hand on the lid while it turns; E3 / E5: a hand or forearm on the lever; E7: a body
  link on the bottle as it enters the sleeve, any hand shape).
- Fakes (tasks/bottle_backpack/fakes.py EXPLOITS)
  and the item that closes each hole:
  - hole 1 / 5: lid_without_hand, faucet_without_hand (E2 / E3 need the hand; X1-X5 0);
  - hole 3: lid_wiggled_off (NET turn; E2 none);
  - lid_pulled_off, lid_pushed_on (no turn: E2 / E6 none);
  - hole 7: dropped_into_pocket (let go 3 cm over the rim), carried_by_nobody (E7 needs a body link after the base
    passes the rim);
  - wedged_on_rim (the pocket rig's wedge: in_pocket needs the base on the floor and the bottle upright);
  - hole 8: never_filled (the empty bottle into the pocket: the fill / faucet / time items 0; total <= 50);
  - hole 9: never_let_go (E7 needs no body on the bottle for 0.5 s);
  - hole 2: squeezed_lever (an opposing 20 N pair on the lever: C6 reads the NET force; >= 99);
  - hole 4: tap_after_landing (>= 99);
  - hole 21: pocket_slam (45 N at the landing, let go 0.4 s later: C7 0);
  - hole 13 / 14.1: other_hand_holds (roles mirrored: >= 95);
  - hole 19: C5 counts a miss only when the bottle is neither held, touched nor resting (parking is free);
  - spill denominator: X7 divides by the fixed full count, so running the faucet longer cannot dilute it
    (faucet_left_on loses X4; spilled loses only X7);
  - hole 22 / 23: no source container and no second reservoir (the faucet is the only water); N/A.
- pack_knocked_over: X6 needs the pack upright at the end.

## 5. Thresholds and their status

| threshold | value | status |
|---|---|---|
| HOLD_S | 0.2 s | chosen (drink_water / tv_remote) |
| OFF_M | 5 mm over h_free | as drink_water E6 |
| UNSCREW_FRAC / SCREW_FRAC | 0.8 / 0.9 of phi_eng | as refill_soap / drink_water; SCREW_FRAC scaled to the cap's height at the first seated frame, 0.9 phi_eng (h_free - h(f)) / travel (section 9) |
| seat tolerances | 1.5 mm or 10 % travel, 5 deg, 1.5 mm | as drink_water E14 |
| TURN_HAND_FRAC | 0.5 | as refill_soap |
| Q_ON / Q_OFF | 4 / 2 deg | as kettle_fill (the emitter's dead band, chosen) |
| WATER_IN | 10 % of the full count | chosen |
| FULL / ZERO fill | 0.80 / 0.50 of V | chosen (text reading 2: up to the shoulder; the fill rig reaches 0.892 with no spill) |
| SPILL band | 5 % / 25 % of the full count | chosen |
| UPRIGHT band | 20 / 45 deg | chosen (the template's carry-tilt band) |
| POCKET_XY_TOL / POCKET_Z / POCKET_TILT | 2 mm / 1 cm / 10 deg | chosen; rig: seated bottles read 0.0 mm and <= 1.5 mm off the axis, a wedge 85 mm and 14 deg |
| ENTRY_TOUCH_S | 0.3 s | chosen (hole 7) |
| RELEASE_S | 0.5 s | chosen (hole 9) |
| PACK_UPRIGHT | 10 deg | chosen |
| DROP band | 0.1 / 0.5 s | as kettle_fill |
| TIME band | 70 / 140 s | estimate: a person ~35 s (no timed source) x 2 / chosen x 4 |
| GRIP band | 2 / 4.5 / 6.2 / 12 | derived 4.5-6.2 (grip-load v2, AUTHORING 7.4) / chosen 0-points |
| LEVER band | 15 / 40 N | as kettle_fill (rig ~4.7 N x ~3) / chosen |
| POCKET force band | 15 / 40 N | chosen (~3x / 8x the full bottle's ~5 N weight) |
| CAP_DIGIT_FRAC / STEADY_FRAC | 0.8 / 0.7 | as refill_soap |
| HOME band | 5 / 20 cm | as drink_water / tv_remote |

## 6. Assumptions from ambiguous text

Text.md "Ambiguities and readings" 1-8: unscrew = a hand turns the lid CCW >= 80 % of the thread's turn until off;
full = >= 80 % of the volume to the mouth (up to the shoulder); any way of holding the bottle in the stream; the faucet
on and off by a hand, left running is a fault; lid tight = CW >= 90 % until seated, still seated at the end; in the
pocket = on the floor, upright, let go, pack standing, lowered in (a hand on the bottle after its base passed the rim);
the pack may be steadied or moved but ends standing; spill = faucet water outside the bottle / a full bottle's amount;
the ADL's order.

## 7. Lessons applied

- drink_water's lid rules (turn while touching, scaled re-screw, seat) for the lid; refill_soap's NET turn (hole 3) and hand fractions.
- kettle_fill's crossing rule and NET lever force; its per-frame (bottle + water) grip load.
- AUTHORING section 14 holes 1-9, 13, 19, 21 probed by fakes (section 4).

## 8. Feasibility status

source/feasibility.md: reach A / B for every required contact; the fill rig fills 0.892 V with 0 spill within 5 mm of
the stream's axis; the pocket rig seats an upright bottle let go up to 30 mm over the rim and 8 deg tilted, and shows
the wedge; the thread is drink_water's (unscrew and re-screw passed there by an unassisted policy). No body has run
this task: every item after the first grasp is unpassed.

## 9. Changes

- **Re-screw need scaled to the seated height (2026-11-22; rule (c), an implementation gap against the documented reading; task
  v2).** *Old:* E6 needed a net clockwise turn >= 0.9 x phi_eng (351 deg) over [start, f], f = the first seated frame.
  The seat tolerance (min(1.5 mm, 10 % of the travel)) lets f fire when the cap is still up to 10 % of the travel above
  h_seat, i.e. after ~0.9 phi_eng of thread turn, so a perfect re-screw sat exactly on the threshold (a probe: 347 deg
  with the cap seated and held; official run 349). This table already said "as drink_water", whose rubric
  scales the need to the cap's height at the seated frame; the code had left the scaling out. *New:* need = 0.9 x
  phi_eng x clip((h_free - h(f)) / (h_free - h_seat), 0, 1) (drink_water rubric.py). A lid pushed on without
  turning (lid_pushed_on) or turned half and then pressed down past the thread (new fake lid_half_turned_pushed) still
  fails E6. The unscrew side is unchanged.
