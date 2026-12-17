# door_locks (ADL-024): rubric specification

2026-11-15. Implemented in tasks/door_locks/rubric.py (kit K = hoigenbench.taskkit.rubric).
Text: tasks/door_locks/text.md. Scene: hoigenbench/sim/objects/a23_door_locks.py. Feasibility: source/feasibility.md.

## 0. Primitives

- **Logged:** objects `door` (static mount), `door_turn` (the thumb turn; frame = mount axes at q = 0), `chain_knob`
  (origin at the head's centre, z toward the collar); entities `door`, `door_track`, `door_turn` (turn + bolt),
  `door_chain` (the 5 links), `chain_knob`; extra/door_turn_q, door_bolt_q, door_knob_s / _d / _z (logging only).
- **Scene constants:** constants["objects"]["door"]: `turn` (axis_world, range, q_locked), `bolt` (throw 25.4 mm,
  k), `track` (origin_world, s / depth / up axes, window_s, channel_d, channel_half_z, head_r, head_t).
- **Derived signals:** turn angle = the twist of the logged turn pose about the door normal since t = 0 (unwrapped);
  bolt_ok = extra bolt >= 80 % of the throw; locked = turn >= 80 deg & bolt_ok. Knob track coordinates (s, d, z) from
  its logged pose. in_channel = d within the channel's depth (+-1 mm), |z| <= the channel's half height, -3 mm <= s
  <= window end + 3 mm. entered = in-channel frames whose run BEGAN inside the entry window (+-3 mm): the only way in.
  seated = entered & s <= head_r + 3 mm (the head's edge within 3 mm of the closed end).
- **Grasp predicates:** K.grasped_by (thumb + >= 1 finger, opposed normals) on the turn; on the knob OR the chain
  (ents = knob + chain), either hand.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | thumb turn touched | a hand link on the turn |
| E2 | deadbolt locked | locked held 0.2 s; a body link on the turn on >= 50 % of the frames it turned (> 10 deg/s) since it was last < 10 deg, and in the second before |
| E3 | chain knob pinched | either hand grasps the knob / chain >= 0.2 s |
| E4 | knob into the track | entered, with a body link on the knob or the chain in the second before (hole 15: through the chain counts) |
| E5 | knob at the locked end | after E4: seated with a body link on the knob / chain in the second before, held 0.2 s |
| E6 | knob let go, stays seated | after E5: no hand on the knob / chain for 0.5 s while seated |
| E7 | hands home | after E2 and E6: both wrists within 5 cm / 30 deg of t = 0, held 0.2 s |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 5 | the deadbolt, "then" the chain; phases in order | fraction of E1<E2, E2<E4, E3<E4, E4<E5, E5<E6, E6<E7, E2<E7 |
| M2 | 3 | stays standing in place (x progress) | K.check_standing: feet on the floor >= 98 %, feet <= 3 cm, pelvis <= 15 cm |
| M3 | 2 | a stable stance (x progress) | K.check_stance: never lost; smallest margin ramp 0 -> 3 cm |
| M4 | 4 | a person-like time | onset (first wrist) -> E7: full <= 15 s, 0 at 30 s |
| M5 | 5 | plausible motion (x progress) | K.check_plausibility: joint limits, penetration, self-penetration, speed caps |
| M6 | 3 | the hands return (gate E6) | K.check_home per hand, averaged |
| M7 | 3 | the first reach to a lock is direct | wrist path / straight line from the onset to the first hand contact with either lock: full <= 1.6, 0 at 2.5 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | the thumb turn is turned in a pinch (gate E2) | grasped on the turning frames: full >= 80 %, 0 at 40 % |
| C2 | 6 | "grasp chain": the knob held in a pinch as it goes in (gate E4) | pinched on the 0.5 s before E4: full >= 50 %, 0 at 10 % |
| C3 | 7 | only the hands work the locks (x progress) | K.check_allowed_contacts: hands on the door / track / turn / chain / knob; forearms on the door, track, chain (hole 18); arms and torso on the chain (hole 11); feet on the floor |
| C4 | 5 | the thumb turn not squeezed hard (gate E2) | peak SUMMED hand normal force on the turn over the turning window: full <= 40 N, 0 at 85 N (a squeeze cap; hole 2: a sum is right for a crush check; the turn needs >= 20.8 N summed: section 9) |
| C5 | 5 | the knob handled gently (gate E4) | peak summed hand force on the knob / chain over [E3, E6]: full <= 10 N, 0 at 30 N |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 15 | "turn the deadbolt thumb turn to lock it" (success criterion) | E2 and still locked at the end: 1; E2 then unlocked again: 0.5 |
| X2 | 4 | the chain's knob picked up | E3, and the knob carried while pinched: largest displacement from where it hung on the pinched frames, full >= 2 cm, 0 at 0.5 cm (section 9) |
| X3 | 8 | "slide the chain's knob into the track" | E4 |
| X4 | 10 | "push it to the locked end" (success criterion) | E5 |
| X5 | 3 | it stays seated on its own after it is let go | E6, then seated on the remaining frames: full >= 98 %, 0 at 50 % |
| X6 | 5 | end state: deadbolt extended, chain seated, hands off both (gate E2 or E5) | 4 checks at the last frame, each 1/4; the deadbolt's two only after E2, the chain's two only after E5 (section 9) |

## 4. Gating and anti-exploit

- Doing nothing: 0 (real null run 0.00; null fake 0.00). Hygiene items (M2 M3 M5 C3) x progress; M6 gated on E6, X6 on
  E2 or E5, the manner items on the actions they judge (C1 C4: E2; C2 C5: E4).
- Every event gated on the action it names; the fakes (fakes.py EXPLOITS, 26) and the item that closes each:
  - hole 7 (moved with no body): `turn_by_nobody` (E2 needs a body link on the turn while it turns), `knob_moves_alone`
    (E4 / E5 need a body link on the knob or chain in the second before) -> X1 / X3 / X4 = 0;
  - mechanism faked: `tampered_bolt` (extra says thrown, the pose never turned: the turn is read from the pose) and
    `knob_teleport` (behind the lips without passing the window: `entered` needs the run to begin in the window);
  - hole 3 (wiggle): `turn_wiggle` (+-30 deg about 45 deg; locked needs the absolute angle >= 80 deg); `turned_60`;
  - hole 5 (manner gating an outcome): `turn_palm_push` (E2 fires, only C1 lost), `finger_push_slide` (E5 fires);
  - hole 9 (end state with the hand still on it): `knob_never_let_go` (E6 needs 0.5 s with no hand, X5 / M6 = 0);
  - `knob_falls_out` (seated, let go, falls out later: X5 = 0, X6 loses "seated");
  - hole 4 (a tap after the release): `tap_after_release` (E6 is the first 0.5 s hands-off window; >= 95);
  - hole 13 / AUTHORING 14.1 (either hand): `other_hand` (the left hand does everything: all events, >= 95);
  - hole 15 (through a neighbouring part): `chain_link_pinched` (the last link pinched: all events, >= 95);
  - hole 11 / 18 (hanging chain on the arm, idle hand on the door): `chain_drapes`, `idle_hand_on_door` (>= 95);
  - not completed: `knob_in_front` (held in front of the closed end), `knob_left_at_window` (E4 only);
  - `unlocked_again` (locked, then turned back: X1 half, X6 loses "locked"); `chain_first` (only M1);
  - manner only: `squeezed_turn` (only C4), `slow` (M4), `no_return` (no E7).
  - added after review (section 9): `firm_turn_pinch` (36 N summed: C4 full), `deadbolt_only` / `chain_only` (X6 2/4),
    `knob_pinched_only` (a 0.3 s pinch where it hangs: X2 0).
- Holes not applicable: 6 (one fixed object, no overlaps), 10 (no "stays put" item), 12 (no shape thresholds on limp
  material), 14 (no speed band), 16 (no blades), 17 (no "fell off" item), 19 (no "held over the phase" item), 20 (C4 /
  C5 are gated on the action), 21 (no set-down), 22 (no particles).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S | 0.2 s | chosen | as drink_water / tv_remote |
| LOCK_DEG | 80 deg | derived | the lock's 90 deg quarter turn - 10 deg (log rate, soft stop; rig 90.6-91.2) |
| BOLT_FRAC | 0.8 | chosen | the cam gives 22.6 mm of 25.4 at 80 deg |
| TURN_RATE / BODY_FRAC | 10 deg/s / 50 % | chosen | as cabinet_knob / lamp_bulb |
| MOVED_BY_BODY_S | 1.0 s | chosen | as cabinet_knob |
| CH_TOL / ENTRY_TOL / SEAT_TOL | 1 / 3 / 3 mm | chosen | rig: seated head mid-channel (d 4.0 mm), 0.0-0.1 mm from the end |
| RELEASE_S | 0.5 s | chosen | hole 9's rule |
| PINCH_FULL / ZERO | 80 % / 40 % | chosen | |
| ENTRY_WIN_S, ENTRY_FULL / ZERO | 0.5 s, 50 % / 10 % | chosen | |
| TURN_TAU / TURN_R_PAD / need | 0.25 N m / 12 mm / 20.8 N | derived (rig) / estimate / derived | the least rig torque that locks; a pad centred 12 mm out on the 19 mm half-tab; tau / r (section 9) |
| TURN_F_FULL / ZERO | 40 / 85 N | chosen | ~2x / ~4x the need (section 9; was 20 / 50 N, full = the need) |
| KNOB_MOVE_FULL / ZERO | 2 / 0.5 cm | chosen | X2: the knob carried while pinched (section 9) |
| KNOB_F_FULL / ZERO | 10 / 30 N | chosen | the rig's gripper needed <= 3.7 N |
| PATH_FULL / ZERO | 1.6 / 2.5 | chosen | as tv_remote M6 |
| UNLOCKED_CREDIT | 0.5 | chosen | no cliff on a later unlock |
| STAY_FULL / ZERO | 98 % / 50 % | chosen | |
| TIME_FULL / ZERO | 15 / 30 s | estimate / chosen | a person ~6-8 s (no timed source found); 2x that; 0 at 30 s |
| scene: turn friction | 0.22 N m | estimate | under BHMA A156.40's 9 lbf in = 1.02 N m cap (V-cit, BHMA summary) |
| scene: chain guard | 86 x 37 mm plate, 121 mm chain, 19 x 49 mm holder | V-cit | Ives 481 vendor listings (ANSI/BHMA A156.16) |
| scene: chain guard mounting (v2, 2026-11-26) | plate edge 6.3 mm from the door edge; plate -> holder 21.8 mm | V-cit | First Watch 1860 instruction sheet ("1/4 in from edge of door"); Yale MC30 sheet (10-50 mm); no rubric constant depends on it (the track frame comes from the built scene) |
| scene: door, deadbolt | 36 x 80 x 1-3/4 in, 1 in throw, 2-3/8 in backset, 5-1/2 in above the knob | U | standard listing / handleset sizes |

## 6. Assumptions from ambiguous text

Same as text.md "Ambiguities and readings" 1-9: locked = >= 80 deg of the quarter turn with the bolt thrown, moved by
the body; any grip (pinch scored as manner); into the track = head behind the lips via the window; seated = within
3 mm of the closed end and staying there on its own; the order is a manner item; "grasp chain" = knob or last link
pinched at the entry (manner); either hand; idle hand free, feet planted; hands home after the knob is let go.

## 7. Lessons applied

The turn is read from the pose, not the logged state (tv_remote's re-check); outcomes need only "moved by the body"
(hole 5), never a grip; the knob's entry is a geometric path condition (a tampered pose cannot skip the window); the
end state needs the hands off (hole 9); either hand (14.1). Fakes: tasks/door_locks/fakes.py, tests:
tests/test_rubric_door_locks.py.

## 8. Feasibility status

No body has run the task. The rigs show both mechanisms work under the physics (feasibility.md section 2); reach is
class A for the right hand. Expected hardest: the knob pinch on a swinging 6 g part and the +-4 mm window alignment.

## 9. Changes after review (2026-11-15)

- **C4's full credit sat at the turn's own need (moderate; (a) / (c)).** Old: C4 full <= 20 N
  summed hand normal force on the turn, 0 at 50 N (chosen; scaled to ADA 309.4's 22.2 N operating force). The rig locks
  at 0.25 N m and not at 0.20 N m (feasibility.md s.2). Only normal forces on the tab's broad faces give torque about
  its axis (friction on the faces acts radially or axially), so the summed normal force must be >= tau / r: 13 N with
  a pad at the very tip (19 mm), 20.8 N with a pad centred 12 mm out, 25 N at 10 mm, before any squeeze. A person's
  grip margin (AUTHORING 7.4: 1.2-3x per digit) then puts a normal turn at ~25-50 N, which the old band scored 0.83-0.
  Probe: the success fake with 12 N per pinch contact (36 N summed) C4 2.33 /
  5. New: full <= 40 N (~2x the 20.8 N need, chosen inside the 1.2-3x margin), 0 at 85 N (~4x; about half an adult's
  summed lateral pinch, 2 x ~70-110 N [E, typical published norms, not verified here]). Fakes: `firm_turn_pinch` (36
  N) C4 2.33 -> 5 / 5 (97.33 -> 100); `squeezed_turn` (90 N) still C4 0.
- **Free end-state points (minor; holes 8 / 20).** Old: X6's four end-state quarters
  were read at the last frame whatever had happened, so "hand off the chain" paid when the chain was never touched
  and "deadbolt locked" needed no E2. New: the deadbolt's two quarters (locked, hand off the turn) count only after
  E2, the chain's two (seated, hand off the chain) only after E5. Fakes: `deadbolt_only` X6 3.75 -> 2.50 / 5 (39.32 ->
  38.07), `chain_only` (turn touched, not turned) 3.75 -> 2.50 (60.04 -> 58.79); success unchanged.
- **A touch paid X2 (minor; hole 1).** Old: X2 "the chain's knob is picked up" = E3, a
  0.2 s pinch. New: E3 and the knob carried while pinched (its largest displacement from where it hung on the pinched
  frames): full >= 2 cm, 0 at 0.5 cm (chosen). Fake `knob_pinched_only` (pinched 0.3 s where it hangs) X2 4 -> 0
  (45.75 -> 40.50, X6 -1.25 by the end-state change); `chain_link_pinched`, `other_hand` and the success fake keep X2 4 / 4.
- Rig evidence, no change (the section 2 rig gripper): a knob let go
  12 mm under the lips stays there (s 47.9 mm for 4 s: no gravity slide to the closed end, so E5's "moved by the body"
  asks for the push the ADL names); let go in the entry window it falls out and the chain swings (s -167 to +40 mm,
  z -50 to -120 mm) for > 3.8 s with no visible decay (a real chain damps in ~1 s [E]): a dropped knob is hard to
  re-catch; passive damping on the chain's ball joints is a builder option.
- No stored runs to re-score. The scene is unchanged since the review's --qa --starts (READY 16/16).
