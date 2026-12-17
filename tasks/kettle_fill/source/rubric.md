# kettle_fill (ADL-053): rubric

2026-11-15. Implements tasks/kettle_fill/rubric.py; text.md is the text the model reads. Structure as
tasks/tv_remote/source/rubric.md (docs/AUTHORING.md section 7).

## 0. Primitives

Logged: entities `kettle` (glass body + handle), `kettle_lid`, `kettle_switch`, `kettle_base` (static power base),
`faucet` (the lever's grip), `faucet_lever` (hub), `faucet_mount`, `faucet_spout`, `table` (counter + basin), `chair`,
`water` (600 particles); object frames `kettle` (base centre, z up) and `faucet` (lever frame); extra/kettle_lid_q,
kettle_switch_q (rad), faucet_q (rad, the lever lift), kettle_on / kettle_seated, faucet_flow_mlps, _supplied_ml,
_released, _dry, _waits (the emitter's; the rubric does not trust them).

Scene constants: kettle interior_profile (radius 50 mm, floor 12 mm, rim 117 mm), V_max 0.5 L, base pos / top_z,
switch on_q (10 deg), lid / switch geometry; top-level particles v_p 1.48e-6 m^3 (calibrated in this kettle);
the emitter's reservoir box (released = outside it).

Derived signals: n_in(t) = particles inside the kettle interior (containers.Profile, the logged kettle pose);
target = ceil(V_max / v_p) = 338; n_released(t) = particles outside the reservoir box; seated(t) = kettle origin within
2 cm (xy) and 3 mm (z) of the base top centre and tilt <= 10 deg; grasp(side) = K.grasped_by (thumb or palm opposing >= 2
long fingers, > 0.5 N); holder = the hand whose grasp fires E2 first.

Crossing rule (used by E4 E5 E7 E8 E11): a mechanism crossing counts when a hand or forearm touches the moving
part within 0.1 s of the crossing frame, or on >= 50 % of the frames of the monotonic sweep that ends at it.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | a hand up | a palm above the counter top |
| E2 | kettle grasped | grasp(holder) held >= 0.2 s |
| E3 | lifted off its base | after E2: K.held_lifted(holder, kettle, 3 cm) (that hand alone, off every support incl. the base) |
| E4 | lid opened by a hand | kettle_lid_q crosses 60 deg upward, crossing rule on kettle_lid |
| E5 | faucet on by a hand | faucet_q crosses 4 deg upward (2 deg over the dead band), crossing rule on faucet + faucet_lever |
| E6 | water in the kettle | after E4 and E5: n_in >= 25 % of target |
| E7 | faucet off by a hand | after E6: faucet_q crosses 2 deg downward (no flow), crossing rule |
| E8 | lid closed by a hand | after E6: kettle_lid_q crosses 5 deg downward, crossing rule |
| E9 | back on its base | after E6: seated & still (0.5 s forward), and a hand on the kettle within 0.1 s of the touchdown (first frame of that seated run) |
| E10 | let go | after E9: no hand on kettle / kettle_lid for >= 0.2 s (the switch may be touched) |
| E11 | switched on by a hand | after E6: kettle_switch_q crosses on_q upward, crossing rule on kettle_switch, seated at that frame |
| E12 | hands home | after E10 and E11: both wrists within 5 cm / 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 7 | the steps in the stated order | fraction of E1<E2, E2<E3, E4<E6, E5<E6, E6<E7, E6<E8, E8<E9, E9<E11, E10<E12, E11<E12 |
| M2 | 2 | stays seated | K.check_seated, x progress |
| M3 | 4 | person-like time | first hand onset -> E11: full <= 30 s, 0 at 60 s |
| M4 | 6 | plausible motion | K.check_plausibility (kettle, faucet; the holder's reach), x progress |
| M5 | 2 | reaches toward the kettle | K.check_path_ratio(holder, E2) |
| M6 | 4 | "both hands return to the lap" | mean of K.check_home(R), K.check_home(L) (5 / 20 cm); gate E10 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 8 | never dropped between lift and return | longest run with the kettle neither grasped (either hand) nor touching a support / its base (> 0.01 N) in [E3, E9]: full <= 0.1 s, 0 at 0.5 s; gate E3 |
| C2 | 4 | person-like grip | holder's summed normal force / ((kettle + water in it) x \|a - g\|), median over held-up frames; band (2.0, 4.5, 6.2, 12.0) |
| C3 | 6 | nothing else touched | K.check_allowed_contacts: hands on kettle parts, base, faucet parts, counter top, water; forearms on counter top, water, kettle; seated defaults; x progress |
| C4 | 4 | "by its handle" | share of the holder's contact links (held-up frames) whose contact point is at kettle-frame x >= 0.065 m (handle + posts): full >= 80 %, 0 at 30 % |
| C5 | 3 | set down gently | peak kettle-base force within 0.3 s of E9: full <= 25 N, 0 at 60 N |
| C6 | 3 | person-like switch press | peak NET hand force on the switch within 0.15 s of E11: full <= 10 N, 0 at 25 N |
| C7 | 2 | person-like lever force | peak NET hand / forearm force on the lever within 0.3 s of E5 / E7: full <= 15 N, 0 at 40 N |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 5 | lifted off its base by a hand | E3 |
| X2 | 4 | lid flipped open by a hand | E4 |
| X3 | 4 | faucet turned on by a hand | E5 |
| X4 | 10 | filled to the MAX line | n_in at the last frame / target, band (0.70, 0.92, 1.08, 1.30); gate E3 & E4 & E5 |
| X5 | 4 | faucet turned off | E7 and faucet_q <= 2 deg at the end; gate E5 |
| X6 | 4 | lid closed | E8 and lid <= 5 deg at the end; gate E4 |
| X7 | 6 | back on its base | E9, E10, seated at the end, no hand on it at the end; gate E3 |
| X8 | 6 | switched on on its base | E11 and switch >= on_q and seated at the end |
| X9 | 2 | little spilled | (released - in kettle) / released at the end: full <= 10 %, 0 at 40 %; gate E6 |

## 4. Gating and anti-exploit

- Doing nothing: every item is gated, event-based or x progress: null fake 0.0, real null run 0.0.
- Every event is gated on its action: E3 needs the grasp; E4 / E5 / E7 / E8 / E11 need a hand on the moving part at
  the crossing (fakes lid_without_hand, faucet_without_hand, switch_without_hand); E6 needs E4 and E5 (water in a
  kettle with a shut lid, or with no faucet action, fires nothing: lid_never_opened); E11 needs the kettle seated at the
  press (switched_off_base) and the fill (no switching on an empty kettle).
- The water is counted from the particles in the kettle's interior, never from the emitter's extras; "on the base" is
  recomputed from the logged kettle pose.
- No cliff at the MAX line: E6 fires at 25 % (water has gone in), the amount is X4's band (underfilled: only X4 lost,
  81.6 total).
- Recurring holes (AUTHORING 14): 1 (touch-only gates) X5 / X6 / X7 / X9 are gated on the action events; 2 (summed
  forces) C6 / C7 use the NET force; 3 (wiggle) not applicable (no counts); 4 (release = last contact) E10 is the first
  0.2 s hand-free run after E9; 5 (outcome gated on manner) handle / grip / forces never gate, any hand / forearm may
  work the lid and the faucet; 6 (overlapping starts) min gaps in perturbation.yaml, taskcheck --starts; 7 (nobody
  carries) E9 needs a hand at the touchdown (carried_by_nobody, tossed_onto_base); 8 (free points) X5 gated E5, X6
  gated E4, X7 gated E3; 9 (end state with the hand still on) X7 needs E10 and no hand at the end (never_let_go);
  10 (carrying counted as pushing) no such item; 11 (limp material) not applicable; 12 (idealised fake shape) the
  fill is counted in the kettle's calibrated interior, the band brackets a by-eye fill.
- Either hand (AUTHORING 14.1): the ADL names no hand; other_hand_holds (the left holds, the right works) scores 100.

Fakes (fakes.py EXPLOITS, all pass): push_instead_of_lift, other_hand_holds, faucet_without_hand, lid_without_hand,
lid_never_opened, overfilled (145 %), underfilled (60 %), faucet_left_on, lid_left_open, not_returned,
carried_by_nobody, tossed_onto_base, switched_off_base, switch_without_hand, never_switched, never_let_go,
knocked_over, spilled, slow, no_return, crushing_grip, body_grasp.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, LIFT_M | 0.2 s, 3 cm | chosen | as drink_water / tv_remote |
| crossing window, sweep share | 0.1 s, 50 % | chosen | the crossing rule of toys_in_lidded_bin, microwave_leftovers |
| LID_OPEN | 60 deg | chosen | the 76 mm lid clears a stream into the opening's centre above ~60-70 deg (a11_kettle geometry) |
| LID_SHUT | 5 deg | chosen | |
| Q_ON / Q_OFF | 4 / 2 deg | chosen / derived | the emitter's 2 deg dead band (chosen in faucet_emitter.py) |
| WATER_IN | 25 % of target | chosen | E6 means water went in; the amount is X4 |
| FILL_BAND | 0.70 / 0.92 / 1.08 / 1.30 | chosen | by-eye filling to a line; one particle = 0.3 % of the target |
| seat tolerances | 2 cm, 3 mm, 10 deg | chosen | a 360-degree base self-centres within ~1-2 cm (estimate) |
| TOUCHDOWN_S | 0.1 s | chosen | the shared set-down rule |
| HANDLE_X | 0.065 m | derived | between the hull (0.053 m) and the handle's inner face (0.082 m) |
| handle share | 80 % / 30 % | chosen | |
| DROP | 0.1 / 0.5 s | chosen | 0.5 s unsupported = a fall of > 1 m |
| TIME | 30 / 60 s | estimate / chosen | step sum ~15-20 s (rubric.py comment); no timed human data found |
| GRIP_BAND | 2.0 / 4.5 / 6.2 / 12.0 | derived / chosen | the grip-load v2 band (AUTHORING 7.4: GF/LF 2.25-3.1 x 2 digits) |
| SETDOWN | 25 / 60 N | chosen | 2.5x / 6x the full kettle's weight (~10.5 N) |
| SWITCH | 10 / 25 N | derived / chosen | rig: snaps on at 2.8 N; x 2.5-3.9 key-press overshoot (Armstrong 1994, as tv_remote C4) |
| LEVER | 15 / 40 N | derived / chosen | rig: 0.38 N m breakaway = ~4.7 N at the grip; x ~3 |
| SPILL | 10 % / 40 % | chosen | |
| HOME | 5 / 20 cm, 30 deg | chosen | as drink_water / tv_remote |
| scene: flow 114 mL/s, curve, v0, bore | see faucet_emitter.py | U / chosen / estimate | the emitter's docstring |
| scene: kettle 0.5 L, 0.55 kg, switch 0.06 N m detent, lid 0.01 N m | see a11_kettle.py | U / estimate | the builder's docstring |

## 6. Assumptions from ambiguous text

The list in text.md "## Ambiguities and readings" (11 readings): which grasp; "flip open"; "fill at the faucet" (held or
in the basin); "to the max line" (92-108 %); turning the water off; "close the lid"; "return it to the base"; "press
the switch" (on the base, after the fill); little spilling; which hand (either, no preference scored); "original
position".

## 7. Lessons applied

carry_touch rule not needed (no "stays in the hand" item: C1 accepts resting on a support, e.g. filling in the basin);
the shared crossing and set-down rules; NET forces for presses / levers (hole 2); either hand per role (14.1); water re-counted
from particles; the MAX line as a band, not a cliff.

## 8. Feasibility status

Reach: every required contact class A or B (source/feasibility.md). Mechanism rigs: the emitter
and the kettle (switch, lid, a 4.7 s fill to the MAX line under the outlet
with no spill). Items no body has passed yet: everything after E2. The grasp library has no planner for a kettle's
vertical side handle (the closest: the handle family's bar wrap) or for a lid tab; the lever is a handle-family
object (a grasp-bench test: the faucet lever's planned grip was at the arm's limit in the bench layout). Bimanual holding-and-operating
has not been run by any policy.
