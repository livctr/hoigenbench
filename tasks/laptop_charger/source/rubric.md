# Rubric: open a laptop and plug in its charger (ADL-098, task laptop_charger), PENDING_PHYSICS

2026-11-14. Source row: tasks/adl_library.csv ADL-098 ("Lift the laptop lid to about 110 degrees,
pick up the charger cable, and plug it into the laptop's charging port." Success: "Lid open; charger plugged in."),
seated relocation (triage: the cable end on the desk). Text: ../text.md. Code: ../rubric.py (taskkit; the plug
logic is phone_charger's). Fakes: ../fakes.py (the planned plug grafted on the real rest frame). Tests:
tests/test_rubric_laptop_charger.py.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**. Two-part success: the lid (X1, 10) builds and runs now;
the plug (X2-X5, 35) waits for the cord.

## 0. Primitives

**Logged per frame (60 Hz)**: link poses; object frames `laptop` (base, bottom-face centre), `laptop_lid` (at the
hinge), the planned `plug` (its shell's tip, local z = insertion direction); contact records (`laptop`, `laptop_lid`,
`plug`, `cable`, `table`, `chair`, `floor`, body links); `extra/laptop_lid_q` (the hinge angle, rad).

**Scene constants**: laptop.lid {hinge_local, axis_local, front_edge_local, length, thickness, range 0-135 deg};
laptop.port {centre_local, axis_local, width_axis_local, 9.45 x 3.6 x 7.0 mm, plug_depth_full 6.65 mm}; plug {...}.

**Derived signals**: *lid angle* = twist of the lid frame relative to the base frame about the hinge axis (it
must match extra/laptop_lid_q within 3 deg); the plug's tip in the port frame (depth, lateral, axis, width angle) as
phone_charger; *L pinch* = K.grasped_by(L, plug, min_fingers=1).

**Events**

| ID | Event | Definition |
|---|---|---|
| E1 | Hand on the lid | a hand link touches the lid |
| E2 | Lid lifted | lid angle >= 30 deg, matching the hinge, a hand on the lid in the 1 s before |
| E3 | Lid open, let go | after E2: >= 80 deg, still (< 2 deg/s), no body contact, for 0.5 s |
| E4 | L grasps the plug | L pinch held >= 0.2 s |
| E5 | Plug picked up | after E4: >= 1 cm up, off the table, only the left hand on it |
| E6 | Plug aligned | after E5: depth -10 .. +1 mm, lateral <= 2 mm, axis <= 10 deg, width <= 15 deg, L pinch |
| E7 | Plug seated | after E6: depth >= 90 % of 6.65 mm, lateral <= 1 mm, axis <= 5 deg, L pinch |
| E8 | Released, seated | after E7: no left-hand contact with the plug for 0.2 s, seated then |
| E9 | Hands home | after E8: both wrists within 5 cm and 30 deg of t = 0, stationary |

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in order | E2<E3, E4<E5, E5<E6, E6<=E7, E7<E8, E8<E9. |
| M2 | 2 | Stays seated | x progress. |
| M3 | 4 | A person-like time | onset (R) -> E9: full <= 15 s, 0 at 30 s. |
| M4 | 5 | Plausible motion | x progress. |
| M5 | 4 | The plug brought in along the port's direction | Gate E7. Max axis angle over the last 1 cm before entering: full <= 10 deg, 0 at 30. |
| M6 | 3 | Smooth reach to the lid | K.check_smoothness(R, onset -> E1). |
| M7 | 3 | The hands return | Gate E8. K.check_home("R"). |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 7 | The plug held with the fingertips | K.check_predicate(L pinch, E5, E7, at E4). |
| C2 | 4 | The lid lifted by its front edge | Gate E2. A hand contact on the lid in the 0.3 s before it starts to move lies within 4 cm of its front edge (binary). |
| C3 | 5 | The base stays flat on the desk | Gate E1. Base lift <= 5 mm (half) and slide <= 1 cm (half). |
| C4 | 6 | Only the hands touch the laptop, plug and cable | x progress. |
| C5 | 4 | Pushed in, not forced | Gate E7. Peak plug-laptop force from E7 - 0.5 s to the let-go E8 (at least E7 + 0.5 s; section 8): full <= 20 N, 0 at 40 N. |
| C6 | 4 | The lid is not thrown open | Gate E3. Peak lid speed in the 0.3 s before E3: full <= 180 deg/s, 0 at 540. |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | **10** | **The lid ends open at about 110 deg** (success 1) | Gate E2. Lid angle at the end: 100-120 deg full; linear to 0 at 80 and at 135 (the stop). |
| X2 | 5 | The left hand picks up the plug | E5. |
| X3 | 4 | Lined up with the port | E6. |
| X4 | **18** | **The plug is fully seated** (success 2) | E7. |
| X5 | 8 | It stays seated after release | Gate E8. Seated on every frame from E8 on. |

## 4. Gating and anti-exploit

- Doing nothing: 0.00. The lid's angle is recomputed from poses and needs a hand on the lid; the plug's seat needs the
  left-hand pinch and the prior alignment.
- The two halves are independent (the ADL lists them as two goals): a run that never opens the lid keeps the plug half
  (`lid_left_shut` 73.4), a run that never plugs in keeps the lid half (`other_hand_plug` 31.0, `teleported` 31.0).
- Fakes: success 100; `lid_half_open` (70 deg) 83.9; `lid_to_stop` (135 deg) 90.0; `jammed_at_mouth` 47.7;
  `yanked_out` 92.0; manner only: `lid_thrown` 96.0 (C6), `lid_from_middle` 96.0 (C2), `base_tipped` 97.5 (C3 half),
  `skewed_approach` 97.8 (M5), `slow` x2 98.6 (M3).

- AUTHORING section 14: (1/8) C1 gated on the pick-up (E5), C3 (base flat) on the lid's lift (E2): `plug_tapped_only`
  1.3, `lid_left_shut` 73.4 (the plug half only); (5) E7 needs a left-hand link on the plug, any hand shape; holes
  2-4, 6, 7: none apply.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| lid "about 110" | 100-120 full, 0 at 80 / 135 | chosen | "about" read as +-10 deg; 135 = the hinge's stop |
| lid lifted | >= 30 deg | chosen | clearly opened by a hand |
| lid let go | >= 80 deg, < 2 deg/s, 0.5 s | chosen | at rest and open |
| lid angle cross-check | 3 deg | chosen | 60 Hz sampling |
| front edge | within 4 cm | chosen | a fingertip at the edge, not the lid's face |
| lid speed | 180 / 540 deg/s | chosen | "lift", not fling; no source |
| base lift / slide | 5 mm / 1 cm | chosen | "the base stays flat" |
| plug thresholds | as phone_charger | | phone_charger rubric.md section 5 |
| time | 15 / 30 s | estimate / chosen | a person ~8-12 s (lid 2-3 s, plug 5-8 s); no timed source |

## 6. Assumptions from ambiguous text

As text.md: (1) right hand lid, left hand plug (port on the left); (2) "about 110" = 100-120 deg at the end, partial
to 80 / 135; (3) lifted by the front edge, base flat; (4) "pick up" = a pinch, >= 1 cm; (5) "plug it in" = seated by the
left hand after alignment; (6) <= 20 N push, no flinging of the lid; (7) stays seated; (8) "original positions".

## 7. Lessons applied

Mechanism state from poses (the lid angle and the plug's seat), two independent halves instead of a cliff, manner
items lose only themselves (fakes with `lost_only`), reach checked before the layout (the laptop moved 10 cm forward).

## 8. Feasibility status

pending_physics for the plug half (the cord). The lid half is buildable and rigged (source/feasibility.md section 2).
No body has attempted either half.

### C5 reads the push to the let-go (2026-11-16; AUTHORING 14 hole 24)

- Old: C5 ("pushed in, not forced") read the peak plug-port force within +-0.5 s of E7 (seated). The hand stays on
  the plug ~0.7 s after E7 in the success fake (the release E8), so a press or jam in that span was never read.
- New: the window runs from E7 - 0.5 s to the let-go E8 (at least E7 + 0.5 s; to the end of the log if never
  released). Threshold unchanged (20 / 40 N).
- Fake `pressed_after_seated` (35 N plug-port 0.45-0.55 s after the seat, the hand still on): 100.00 -> 96.80 (C5 4 -> 0.8);
  success and the other fakes unchanged.

## 9. Changes after review

- **Fakes read the built plug (2026-11-21; AUTHORING 12 rule (a); fakes only).** The plug
  and its cord are built now (scene.objects `plug`, builder usb_c_cable, length 0.85, anchor brick; task v2), so
  source/rest_log already carries the logged plug and the `cable` entity. fakes.rest() read the removed
  scene.pending_objects (KeyError) and grafted the PLANNED plug, which would add a second `plug`. New: rest() returns the
  rest log as is (docstring + rest() only; as phone_charger's fakes). rubric.py,
  text.md and every threshold unchanged.
- **The pick-up tests the plug body (2026-11-21; AUTHORING 12 rule (a); rubric reading).** E3 'picked up' (held_up) now tests the PLUG BODY: the plug's own entity (obj_entities parts=False) grasped (>= 1 finger + opposer, as r_grasp) and lifted >= LIFT_M off every support at > OBJ_TOUCH_N. Before, K.lifted ran over obj_entities = [plug, cable]; since the cord was BUILT (2026-11-21) it lies on the table to its brick on every frame, so E3 and everything gated on it were unreachable for any body (a phone_charger body run: cable on a support on 100 % of frames; plug-only lifted 2.87-3.15 s; E3 None -> frame 172). The fakes missed it: rest() has no cable-table contacts. The only-hand test keeps both entities. Thresholds unchanged. Applied to laptop_charger too (same builder, same held_up pattern). Task v3.
