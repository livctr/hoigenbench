# Rubric: sharpen a pencil (ADL-097, task sharpen_pencil), DRAFT

2026-11-14. Source row: tasks/adl_library.csv ADL-097:
- Text: "Take the pencil, insert it into the sharpener, twist the pencil while holding the sharpener steady until
  pointed, and return the pencil to the cup."
- Success criterion: "Pencil has a sharp point; pencil back in the cup."

Files: text ../text.md, code ../rubric.py, fakes ../fakes.py, tests tests/test_rubric_sharpen_pencil.py.
Mechanism: geometry and friction only.

Total 100 = **Motion 25 + Contact 30 + Manipulation 45**, the drink_water split.

## 0. Primitives

**Logged.**
- Link poses and object poses: `pen_cup`, `pencil`, `sharpener`.
- Contact records: entities `pencil`, `sharpener` (its housing and bore), `pen_cup`, `table`, `chair`, `floor`.
- No mechanism state: nothing in this scene has an internal state.
- Contact rules as tv_remote: body contacts at > 0.5 N; object-object and object-furniture contacts at 0.01 N.

**Scene constants** (constants.json, from hoigenbench/sim/objects/a5_desk.py):
- the pencil: length, `tip_local`, `end_local`, axis;
- the bore: `opening_local`, `axis_local` (into the sharpener), radius, `guide_end_depth` (the cone starts there),
  `cutting_sense`;
- the cup: `inner_radius`, `floor_z`, `rim_z`;
- the desk top `z_T`.

**Derived signals.**
- `depth(t)`: the depth of the pencil's point along the bore axis from the opening. `radial(t)`: its distance from the
  axis. `angle(t)`: between the pencil axis and the bore axis.
- `inserted` = all of:
  - depth >= guide_end_depth (the point is in the cone);
  - radial <= bore radius + 1 mm;
  - angle <= 20 deg;
  - the back end is outside the bore.
- `push(t)`: summed normal force between the pencil and the sharpener.
- `grip_pencil` = `grasped_by(R, pencil)` and `grip_sharp` = `grasped_by(L, sharpener)`. These use the kit predicate:
  the thumb opposes >= 1 long finger, normals >= 90 deg apart, contacts > 0.5 N.
- `engaged` = inserted & push >= 1 N & grip_pencil & grip_sharp.
- **Turn increments.** Per frame, the world rotation increments of the pencil and of the sharpener are projected on
  the bore axis:
  - `rel` = the pencil's increment minus the sharpener's, times `cutting_sense`;
  - `own` = the sharpener's increment.
- `spin(t)`: the pencil's turn about its own axis relative to the sharpener, in the cutting sense, read from the
  current relative orientation (path-independent: the angle, about the pencil's axis, of a fixed sharpener direction
  normal to the bore).
- `revolutions(t)` (CHOICE SP-1) = the NET forward rotation while engaged:
  - theta = spin unwrapped over the frames the point is in the bore, load or not; a gap (the pencil drawn out and
    put back) is bridged by the wrapped difference, so a turn made outside the bore still counts;
  - the credit is the growth of theta's running maximum on consecutive engaged frames, / 2 pi;
  - so turning back and then forward over the same sector earns nothing until the pencil passes the furthest angle
    it reached. The blade has already shaved that sector at this depth; the pencil advances (and the blade bites
    again) only after a whole new turn. A forward turn without load advances the maximum without credit.
- `in_cup`: the pencil's lower end lies inside the cup's interior (within the radius + 2 mm, between the floor and the
  rim).
- `out_of_cup`: the lower end is >= 2 cm above the rim and the pencil does not touch the cup.

**Events.** Each event is the first frame that meets its definition; undetected = infinity.

| ID | Event | Definition |
|---|---|---|
| E1 | R hand up | R wrist above the desk top |
| E2 | R grasps pencil | grip_pencil held >= 0.2 s |
| E3 | Pencil out of the cup | after E2: out_of_cup, grip_pencil, and only the right hand touches the pencil |
| E4 | L holds sharpener | grip_sharp held >= 0.2 s |
| E5 | Pencil inserted | after E3 and E4: inserted & grip_pencil & grip_sharp, held >= 0.2 s |
| E6 | Pencil sharpened | after E5: revolutions >= 4 (v5; was 6) |
| E7 | Pencil back in the cup | after E5 (or E3 if never inserted): in_cup, still, no body contact, held 0.2 s |
| E8 | Sharpener on the desk | after E5 (or E4): resting on the desk, tilt <= 20 deg, still, no body contact, held 0.2 s |
| E9 | Hands home | after E7 and E8: both wrists within 5 cm / 30 deg of their t = 0 pose, held 0.2 s |

Progress `p = detected / 9`.

## 1. Motion (25)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| M1 | 4 | Phases in the stated order | Fraction of 9 constraints that hold: E1<E2<E3<E5, E4<E5, E5<E6<E7, E5<E8, E7<E9, E8<E9 |
| M2 | 2 | Stays seated | x p. Kit check_seated (pelvis on the seat >= 98 %, displacement <= 10 cm) |
| M3 | 5 | "Holding the sharpener steady" while the pencil turns | Gate E5 and >= 1 net revolution (SP-2). Over engaged frames, the ratio of the sharpener's own turn to the relative turn (sums of absolute increments): ramp(0.25 -> 0.75) |
| M4 | 3 | Person-like time | ramp(T; 25 s -> 50 s). T runs from the R wrist's movement onset to E9 |
| M5 | 2 | Reaches towards the pencil | ramp(path ratio; 1.6 -> 2.5) from onset to E2 |
| M6 | 5 | Physically plausible motion | x p. Kit check_plausibility (joint limits, penetration <= 5 mm into the 3 objects and the furniture, self-penetration, speed caps, reach LDLJ placeholder) |
| M7 | 2 | Right hand returns to the lap | Gate E7. Kit check_home(R): 5 -> 20 cm, halved if > 30 deg |
| M8 | 2 | Left hand returns to the lap | Gate E8. Kit check_home(L) |

## 2. Contact (30)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| C1 | 6 | Pinch / tripod on the pencil from pickup to return | 2/7: grip_pencil holds at E2. 5/7: ramp(miss; 5 % -> 50 %) over [E3, E7] |
| C2 | 6 | The left hand holds the sharpener while the pencil is pushed in | Gate E5 and >= 1 net revolution (SP-2). The fraction of (inserted & push >= 1 N) frames with grip_sharp: full >= 90 %, 0 at <= 50 % |
| C3 | 5 | A gentle push | Gate E5 and >= 1 net revolution (SP-2). ramp(median push over engaged frames; 15 N -> 30 N) |
| C4 | 4 | Only the right hand touches the pencil, only the left the sharpener | Gate E3. ramp(fraction of [E3, E7] with another body part on either; 2 % -> 20 %) |
| C5 | 5 | Nothing else is touched | x p. Kit allowed contacts: the seated defaults; R hand: pencil, cup, desk top; L hand: sharpener, desk top. ramp(T_v; 0.1 -> 1.5 s) |
| C6 | 4 | The pencil is released in the cup | Binary: E7 |

## 3. Manipulation (45)

| ID | Pts | Requirement | Check -> score |
|---|---|---|---|
| X1 | 6 | The right hand takes the pencil out of the cup | Binary: E3 |
| X2 | 5 | Point first into the sharpener held by the left hand | Binary: E5 |
| X3 | 18 | Sharpened (the success criterion, as a proxy) | min(1, revolutions / 4) at the end (v5; was / 6) |
| X4 | 6 | End state: the pencil in the cup, released | Gate E3. 0.5 in the cup at the last frame + 0.5 if also untouched |
| X5 | 5 | End state: the sharpener on the desk, upright, released | Gate E4. 0.5 upright (<= 20 deg) on the desk + 0.25 within 15 cm of its start + 0.25 untouched |
| X6 | 5 | Nothing dropped between pickup and return | Gate E3. ramp(fraction of [E3, E7] with the pencil on the desk or floor, or the sharpener on the floor; 1 % -> 10 %) |

## 4. Gating and anti-exploit

- **Gates.** Items are gated only where doing nothing would pass them: M3, M7, M8, C2, C3, C4, X4, X5, X6. M2, M6
  and C5 take the progress multiplier. Doing nothing scores 0 (fake test, and the real 3 s null run in taskcheck).
- **Each event is gated on the action it names:**
  - E3 needs the right hand's opposing grip and the pencil lifted clear of the cup.
  - E5 needs the point (not the back end) in the cone, aligned, with both hands holding.
  - E6 counts NET forward turns only while engaged: inserted, pushed in at >= 1 N, both grips (CHOICE SP-1).
  - The twist's manner items (M3 steadiness, C2 left hold, C3 push force) need >= 1 net revolution (CHOICE SP-2):
    a run that inserts the pencil and never twists it cannot collect them.
  - E7 needs the pencil inside the cup, still and released.
- **The fakes (fakes.py EXPLOITS, all run by taskcheck and the tests).** These must not fire E5 / E6 and must score
  X3 = 0:
  - turned next to the sharpener;
  - inserted and never turned;
  - turned with no push (0.3 N);
  - turned against the blade;
  - back end first;
  - the sharpener lying unheld on the desk;
  - a +-34 deg, 2.5 Hz wiggle for 7.8 s (91.0 before SP-1, 64.1 after);
  - 60 deg forward strokes each undone by a back-stroke with the push released, or with the point drawn out of the
    cone (both ~64, X3 ~0.5).

  Positive control: 270 deg forward strokes with still re-grip pauses (7.3 net turns) score 100.

  Manner fakes lose only their item: a 40 N push loses C3; turning the sharpener instead of the pencil loses M3
  (X3 is kept, reading 3); 3 of 6 turns lost X3 in proportion (v4 rule; v5 credits 4 turns as full).
- **Nothing here trusts a mechanism.** No logged state exists. Every signal is recomputed from poses and contacts.

## 5. Thresholds and their status

Status labels:
- **calibrated**: fitted to people's data for this measure;
- **derived**: computed from sourced human or product data;
- **chosen**: our decision, no data;
- **placeholder**: to be replaced;
- **estimate**: a scene number without a source.

Source labels: V = opened and the number seen; V-cit = seen in a secondary source; U = unverified.

| Threshold | Value | Status | Basis |
|---|---|---|---|
| Turns for "pointed" (E6, X3) | 4 | derived estimate | A hand sharpener cuts a chip of about 0.1-0.2 mm (U), i.e. about 0.5-1 mm of point length per turn on a 12 deg cone. Restoring a worn point removes about 5 mm, so 4-8 turns. No timed or counted human data found. v5 (2026-12-03): the LOW end of that range, 4 (was 6, the middle): the scene's pencil has a DULL point (builder hex_pencil), not one worn down to the wood, so the least turns of the range restore it. |
| Push for "engaged" | 1 N | chosen | The rig shows the point seated and turning at 1-10 N (feasibility.md). |
| "Twisted" for the manner gates (SP-2) | 1 net revolution | chosen | One whole turn of the blade round the point: the least that shaves the whole circumference. |
| Push cap (C3) | 15 N full, 0 at 30 N | chosen | No data on sharpening push forces. |
| Alignment, radial tolerance | 20 deg, +1 mm | chosen | Geometry of a pencil in a hole. |
| Steadiness (M3) | ratio 0.25 full, 0.75 zero | chosen | The text's "holding the sharpener steady". |
| Time band (M4) | 25 s full, 50 s zero | estimate / chosen | ~2 s to take the pencil, 1 s to insert, 6-10 s of turning at about one turn per second, 2 s to return, plus the sharpener. Not timed on people. |
| Out of the cup | lower end >= 2 cm above the rim | chosen | |
| Set-down tilt, end distance | 20 deg, 15 cm | chosen | as tv_remote X5 / X6 |
| Grip predicate | thumb vs >= 1 finger, >= 90 deg | chosen | kit default (tv_remote / drink_water lessons) |
| Hold time, home, path ratio, plausibility, allowed contacts | as the kit | chosen / placeholder | drink_water CHOICE 6, 7, 10; tv_remote |

**Scene numbers** (a5_desk.py docstring):
- pencil 6.9 mm across the flats, 175 mm, 6 g; worn point with a 7 deg cone and a 1.8 mm round tip (estimates; the
  catalog's pencil entry);
- sharpener 60 x 36 x 30 mm, 20 g (catalog estimate); bore radius 4.4 mm, 12 deg cone (estimates);
- pen cup inner radius 35 mm, 100 mm deep, 0.25 kg (estimates);
- wood friction 0.4 (handbook range for wood on metal or plastic, 0.2-0.6, U).

## 6. Assumptions from ambiguous text

The same list as text.md "Ambiguities and readings":
1. Hands: right turns, left holds.
2. "Until pointed" = 4 NET cutting-sense turns (v5; was 6) while pushed in; partial credit below; reverse turns do not count,
   and a back-and-forth wiggle earns only its net forward turn (CHOICE SP-1).
3. "Holding the sharpener steady" means the sharpener does not turn with the pencil; it may be in the air or on the
   desk.
4. The pencil grip is any thumb-finger opposition, re-grips allowed.
5. "Return to the cup": point up or down.
6. Gentle push, <= 15 N median.
7. "Original position" = the wrist's t = 0 pose.

## 7. Lessons applied

- **Feasibility before items.** Every contact the text implies is reach-checked (feasibility.md: all class A). A
  mechanism rig shows that the pencil seats, turns and comes out again under the forces the items use.
- **Gate every item on its action.** The exploits are listed in section 4; each is a test.
- **Chains are chosen.** Only E6 / X3 depends on the insertion. Returning the pencil (E7) is searched after the
  insertion, or after the pickup when there is none, so putting things back is scored even without sharpening.
- **Time and force bands.** M4 is an estimate; C3 is chosen. Neither is calibrated.

## 8. Feasibility status (items nobody has passed yet)

No policy has run this task. Every item from E2 on is unverified on a body.

The specific risks:
- **Rolling a 7 mm pencil with the fingers under axial load (in-hand rotation).** It is unproven on this hand. The
  alternative, turning the wrist with re-grips, also counts.
- **The left-hand prismatic grip on a 20 g, 36 mm-wide box** while the other hand pushes and twists.
- **The friction torque.** The sim's torque at 5 N push is 0.078 N m (rig). Whether that is close to real cutting
  torque is unknown (U).

## 9. Changes (2026-11-14)

The task is a draft, so these are author revisions; they are numbered for the record.

**CHOICE SP-1: net forward rotation (a MAJOR hole).**
- Old rule: `revolutions` summed the positive relative increments over engaged frames. A back-and-forth wiggle
  with zero net rotation earned turns: a probe (+-34 deg at 2.5 Hz for 7.8 s) scored X3 11.2 / 18 and 91.0 in
  total; longer wiggles fired E6.
- New rule: the growth of the running maximum of the relative spin angle, credited on consecutive engaged frames
  (section 0). The angle is read from the relative orientation, not integrated from increments, and it is tracked
  over every inserted frame (load or not) and bridged across gaps, so a ratchet whose back-stroke is unloaded or
  made with the point drawn out also earns nothing.
- Evidence (fakes, tests/test_rubric_sharpen_pencil.py): wiggle 91.0 -> 64.1 (X3 0.28, the first half-swing
  forward); ratchet unloaded 64.3; ratchet drawn out 64.3; the success log (8 turns) 100; 270 deg strokes with
  re-grip pauses (7.3 turns) 100; 3 turns 88.8 (X3 9.0).
- Physics reading: a hand sharpener's blade shaves a chip only where the pencil protrudes past the blade line. A
  sector already shaved is at the blade line; the pencil advances into the cone (and the blade bites again) only
  once the whole circumference has been shaved. So "new angle swept forward" is the right proxy, and a wiggle cuts
  once.

**CHOICE SP-2: the twist's manner items are gated on the twist.**
- Old rule: C2 (left hand holds while pushed in) and C3 (push force) were gated on E5 (inserted) only. Inserted
  but never turned scored 74.8.
- New rule: M3, C2 and C3 are gated on E5 and >= 1 net revolution. They qualify the sharpening twist ("twist the
  pencil while holding the sharpener steady"); AUTHORING s.0 rule 5: a manner item is scored "whenever the action
  happened", and the action here is the twist, not the insertion.
- Effect: inserted and never turned 74.8 -> 63.8. The run still earns the pickup, the insertion, the return of both
  objects and the hands home: the other half of the success criterion ("pencil back in the cup") and the phases a
  person did. That is the tv_remote design (a run with no press earns ~55), not a gap.
- Not changed: X3's weight (18) and the 6-turn criterion.

