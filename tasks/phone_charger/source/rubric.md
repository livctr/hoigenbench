# Rubric: plug a phone into its charger (ADL-021, task phone_charger), PENDING_PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-021 ("Pick up the cable's plug, orient it, and
insert it into the phone's charging port while steadying the phone." Success: "Plug fully seated in the phone's
port."), seated (triage seated_variant yes). Text: ../text.md. Code: ../rubric.py (taskkit). Fakes: ../fakes.py (the
planned plug grafted on the real rest frame). Tests: tests/test_rubric_phone_charger.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `phone` (bottom-face centre) and the planned `plug` (its
shell's tip, local z = the insertion direction, local x = its 8.25 mm width); contact records (entities `phone`,
`plug`, `cable`, `table`, `chair`, `floor`, body links).

**Scene constants**: phone.port {centre_local (mouth), axis_local (into the phone), width_axis_local, width 9.45 mm,
height 3.6 mm, depth 7.0 mm, plug_depth_full 6.65 mm}; plug {shell, overmold, tip_local, axis_local, width_axis_local}.

**Derived signals** (CHOICE 1: from poses only): the plug's tip in the port frame: *depth* along the port axis,
*lateral* offset from it, *axis angle* between the plug's z and the port axis, *width angle* between the plug's x and
the port's width axis (either sign). *R pinch* = K.grasped_by(R, plug, min_fingers=1) (thumb opposing >= 1 finger).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Hand on the plug | a hand link touches the plug (steadying is manner, C2: not an event, so it cannot move the progress multiplier) |
| E2 | R grasps the plug | R pinch held >= 0.2 s |
| E3 | Plug picked up | after E2: >= 1 cm up, off the table, only the right hand on it |
| E4 | Plug aligned | after E3: depth -10 .. +1 mm, lateral <= 2 mm, axis <= 10 deg, width <= 15 deg, R pinch |
| E5 | Plug seated | after E4: depth >= 90 % of 6.65 mm, lateral <= 1 mm, axis <= 5 deg, R pinch (CHOICE 2) |
| E6 | Released, seated | after E5: no right-hand contact with the plug for 0.2 s, and seated then |
| E7 | Hands home | after E6: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in order | E2<E3, E3<E4, E4<=E5, E5<E6, E6<E7 (fraction). |
| M2 | 2 | Stays seated | x progress. |
| M3 | 4 | A person-like time | onset (R) -> E7: full <= 12 s, 0 at 24 s. |
| M4 | 5 | Plausible motion | K.check_plausibility; x progress. |
| M5 | 4 | "Orient it" | Gate E5. Max axis angle over the last 1 cm before the tip enters: full <= 10 deg, 0 at 30. |
| M6 | 3 | Smooth reach to the plug | K.check_smoothness(R, onset -> E2). |
| M7 | 3 | The hands return | Gate E6. K.check_home("R"). |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 8 | The plug held with the fingertips from pick-up to seating | K.check_predicate(R pinch, E3, E5, at E2). |
| C2 | 6 | "While steadying the phone" | Gate E5. Left hand on the phone over [E4, E5]: full >= 80 %, linear below. |
| C3 | 6 | Only the hands touch the phone, plug and cable | K.check_allowed_contacts; x progress. |
| C4 | 5 | Pushed, not forced | Gate E5. Peak plug-phone force from E5 - 0.5 s to the let-go E6 (at least E5 + 0.5 s; CHOICE PC-Q1): full <= 20 N, 0 at 40 N. |
| C5 | 5 | The phone is not pushed across the table | Gate E2. Max horizontal phone displacement: full <= 1 cm, 0 at 5 cm. |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | The right hand picks up the plug | E3. |
| X2 | 5 | The plug is lined up with the port | E4. |
| X3 | **24** | **The plug is fully seated** (success) | E5. |
| X4 | 10 | It stays seated after release | Gate E6. Seated on every frame from E6 to the end. |

## 4. Gating and anti-exploit

- Doing nothing scores 0 (fake 0.00).
- E5 needs the right-hand pinch at the seated frame and the prior alignment (E4): the left hand inserting
  (`other_hand` 1.7), the plug slid along the table by the palm (`slid_in` 1.7) or teleported into the port
  (`teleported` 0.0) never seat it.
- A plug pushed only partway (`jammed_at_mouth`, 2.7 mm) keeps the pick-up and alignment items but not X3 / X4
  (25.3); a plug pulled out after the release loses X4 (`yanked_out` 90.0).
- Manner items lose only themselves: `no_steady` 94.0 (C2), `skewed_approach` 97.8 (M5), `slow` x2.4 98.6 (M3).

- AUTHORING section 14: (1/8) C1 gated on the pick-up (E3), C5 (phone not pushed) on the seat (E5): a 0.3 s tap of
  the plug then nothing (`plug_tapped_only`) scores 6.7 (the reach's smoothness and the hygiene items x progress);
  (5) E5 needs a right-hand link on the plug, any hand shape, after the pick-up and alignment (the ADL names the
  pick-up); holes 2-4, 6, 7: no net-force or count item, releases by K.released, starts built and rested.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| hold | 0.2 s | chosen | as drink_water / tv_remote |
| picked up | >= 1 cm | chosen | a 6 g plug: any lift is deliberate |
| seated depth | >= 90 % of 6.65 mm | derived / chosen | USB-C mated depth (spec, U); 90 % allows 0.7 mm of sampling and play |
| seated lateral / axis | 1 mm / 5 deg | chosen | the cavity's 0.6 mm play per side over 6.65 mm |
| aligned window | -10 .. +1 mm, 2 mm, 10 deg, 15 deg | chosen | "orient it" before the tip enters; the 1 mm lead-in |
| approach axis error | 10 / 30 deg | chosen | over the last 1 cm |
| insertion force | 20 / 40 N | derived / chosen | USB-C insertion 5-20 N (spec, U) / 2x |
| phone moved | 1 / 5 cm | chosen | "steadying the phone" |
| steadying | >= 80 % of [E4, E5] | chosen | the left hand on the phone while the plug goes in |
| time | 12 / 24 s | estimate / chosen | a person ~5-8 s; no timed source found |

## 6. Assumptions from ambiguous text

As text.md: (1) right hand plug, left hand phone; (2) "pick up" = a pinch, >= 1 cm up; (3) "orient" = axis <= 10 deg
and width along the port's width (either way up) before entering; (4) "fully seated" = >= 90 % depth, 1 mm, 5 deg,
held by the right hand; (5) steadying is manner, the phone moves <= 1 cm; (6) <= 20 N push; (7) stays seated after
release; (8) "original positions" = the wrists' start poses.

## 7. Lessons applied

Mechanism state from poses (tv_remote), gate the outcome on the named hand holding the object (AUTHORING 7.2), manner
never in the order item (M1 has no steadying constraint), no exact counts.

## 8. Feasibility status

pending_physics: the cord and plug do not exist yet (source/feasibility.md section 2). Every item is in the "no body
has passed yet" list. A rigid-link cable on 3.14 is offered there as an alternative.

### CHOICE PC-Q1 (2026-11-16; AUTHORING 14 hole 24)

- Old: C4 ("pushed in, not forced") read the peak plug-port force within +-0.5 s of E5 (seated). The hand stays on
  the plug ~0.7 s after E5 in the success fake (the release E6), so a press or jam in that span was never read.
- New: the window runs from E5 - 0.5 s to the let-go E6 (at least E5 + 0.5 s; to the end of the log if never
  released). Threshold unchanged (20 / 40 N).
- Fake `pressed_after_seated` (35 N plug-port 0.45-0.55 s after the seat, the hand still on): 100.00 -> 96.00 (C4 5 -> 1);
  success and the other fakes unchanged.

## 9. Changes

- **Task v2 fakes (2026-11-21; AUTHORING 12 rule (a); fakes only).** The plug and
  its cord are built now (scene.objects `plug`, builder usb_c_cable; task v2), so source/rest_log already carries the logged
  plug (frame = the shell tip, constants = a2b_devices.plug_const() + the cable's) and the `cable` entity. fakes.rest() read
  the removed scene.pending_objects (KeyError) and grafted the PLANNED plug, which would add a second `plug`. New: rest()
  returns the rest log as is (docstring + rest() only). rubric.py,
  text.md and every threshold unchanged. taskcheck --qa --starts READY.
- **Task v3 (2026-11-21; AUTHORING 12 rule (a); rubric reading).** E3 'picked up' (held_up) now tests the PLUG BODY: the plug's own entity (obj_entities parts=False) grasped (>= 1 finger + opposer, as r_grasp) and lifted >= LIFT_M off every support at > OBJ_TOUCH_N. Before, K.lifted ran over obj_entities = [plug, cable]; since the cord was BUILT (task v2) it lies on the table to its brick on every frame, so E3 and everything gated on it were unreachable for any body (a body run: cable on a support on 100 % of frames; plug-only lifted 2.87-3.15 s; E3 None -> frame 172). The fakes missed it: rest() has no cable-table contacts. The only-hand test keeps both entities. Thresholds unchanged. Task v3.
