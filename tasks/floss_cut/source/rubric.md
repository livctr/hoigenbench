# floss_cut (ADL-037 "Pull and cut a length of dental floss"): rubric specification

2026-11-15. STATUS **pending_physics** (the strand and its cut). Implementation:
tasks/floss_cut/rubric.py; fakes: tasks/floss_cut/fakes.py; tests: tests/test_rubric_floss_cut.py.
100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

- **Logged today** (built scene): entities `dispenser` (free body), `dispenser_part` (the hinged lid), table, chair;
  object frame `dispenser`; `extra/dispenser_q` = the lid angle (rad; 0 closed, + open). Constants: `aabb` (the closed
  box), `exit_local`, `cutter_local`, `lid_lip_local` (dispenser frame).
- **Planned** (pending `floss`, builder a13_floss_strand): `extra/floss_verts` (81 x 3 per frame, 1 cm rest spacing,
  vertex 80 = the free end), entity `floss`. Fakes graft it onto the real rest log.
  *Now built* (task v3, builder f8_floss_dispenser): the rest log carries the real strand (object/entity `floss`, its
  builder constants, extra/floss_verts with stored beads logged AT the exit, extra/floss_paid, extra/floss_cut_*).
  Since 2026-11-22 the fakes start from those rest vertices: nothing is grafted. The rubric reads unchanged.
- **Derived signals.** drawn(t) = arc length of the run of vertices outside the dispenser's closed box (+3 mm) counted
  from the free end. parted(t) = the edge nearest the free end longer than 3x its rest length (an intact edge is
  inextensible) whose interface the fracture hook has separated (section 9: `extra/floss_cut_if<i+1>` = 0 for
  edge (i, i+1)), and the distance of its dispenser-side end to the cutter. The cut length = rest length of the piece
  beyond the parted edge.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | A hand up | a palm above the table top |
| E2 | Lid open | after E1: lid >= 60 deg, a hand link on the lid in the 0.5 s before |
| E3 | Floss drawn out | after E1: drawn >= 35 cm, a hand on the strand within 0.2 s |
| E4 | Cut on the cutter | after E3: the first parted frame, with a hand on the strand within 0.5 s; counts only if the dispenser-side end is <= 2 cm from the cutter |
| E5 | Lid closed | after E4: lid <= 5 deg for 0.2 s, a hand link on the lid in the 0.5 s before |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<E3<E4<E5 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | E1 -> E5: full <= 15 s, 0 at 30 s |
| M4 | 6 | plausible motion | K.check_plausibility, x progress |
| M5 | 5 | "about 45 cm in one smooth pull" | LDLJ of the pulling wrist from its first touch of the strand to E3: full >= -6, 0 at -12; gate E3 |
| M6 | 4 | smooth reach to the lid | K.check_smoothness, onset -> E2 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 6 | lid flipped with a fingertip or thumb | a distal phalanx on the lid in the 0.5 s before E2 = 1, else 0.3; gate E2 |
| C2 | 9 | the free end pinched while pulled | K.grasped_by(puller, floss, 1 finger) over the pull; full >= 80 %; gate E3 |
| C3 | 8 | the dispenser held during the drag | the other hand on the dispenser over the 0.8 s before E4; full >= 80 %; gate E4 |
| C4 | 7 | nothing else touched | hands on dispenser, lid, strand, table top; any link on the strand (hole 11); x progress |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 6 | lid flipped open | E2 |
| X2 | 9 | floss pulled out | E3 |
| X3 | 15 | **floss cut on the built-in cutter** (the success criterion) | E4 |
| X4 | 6 | about 45 cm cut | band(cut length; 0 at 20 cm, full 35-60 cm, 0 at 80 cm); gate E4 |
| X5 | 5 | lid closed | E5 (searched after E4: hole 8) |
| X6 | 4 | the cut floss held | a hand contact within 1 cm of the cut piece on >= 80 % of the frames after E4 and at the last frame; gate E4 |

## 4. Gating and anti-exploit

- Doing nothing: 0. The lid alone (`lid_only`): ~23 (X1, C1, M6, part of M1): opening the lid is one of the ADL's steps.
- The lid's events need a hand on the lid (hole 5: any hand link; the digit tip is C1); the angle alone never counts
  (`lid_ghost_closed`).
- The cut is re-derived from the strand's geometry (no flag), must be at the cutter (`torn_mid_air`), and needs a hand
  on the strand. Today's engine gives no part (`rigid_4_0_1`). Since task v5 the long edge must also be one the
  fracture hook separated (`duct_leak_hook_intact`: a long logged edge with the hook reporting intact is no cut).
- Holes: 1 / 8 `lid_only`; 5 / 14.1 `left_hand_pulls`; 9 `piece_dropped` (the held piece is the success criterion,
  read at the end); 11 in C4. Holes 2, 3, 4, 6, 7, 10, 12 do not apply (no force item; no counted increments; no
  release-height item; one object; no placement goal; no displacement manner item; the length is the strand's rest
  length, not a span of one frame).
- Other fakes: `no_cut`, `short_pull`, `long_pull`, `lid_left_open`, `dispenser_not_held`, `palm_drag`, `jerky_pull`,
  `slow`.

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, TOUCH_S | 0.2 / 0.5 s | chosen | as drink_water / tv_remote |
| LID_OPEN / LID_SHUT | 60 / 5 deg | chosen | lid range 0-120 deg |
| BOX_PAD | 3 mm | chosen | |
| DRAWN_M | 35 cm | chosen | "about 45 cm" less ~20 % |
| SEP_X | 3x rest | chosen | inextensible edges |
| CUT_TOL | 2 cm | chosen | the dispenser is 44 mm wide |
| LEN_BAND | 20 / 35-60 / 80 cm | chosen | ADA consumer advice ~18 in (45 cm), U |
| HELD_FRAC, NEAR_M | 80 %, 1 cm | chosen | |
| STEADY_FRAC, STEADY_WIN_S, PINCH_FULL | 80 %, 0.8 s, 80 % | chosen | |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's check_smoothness defaults (as drink_water) |
| TIME_FULL / ZERO | 15 / 30 s | estimate / chosen | a person ~10 s; no timed data found |
| scene: dispenser 44 x 50 x 15 mm, 20 g, lid friction 0.002 N m | | estimate | retail Glide-class dispensers, U |
| planned strand: 1.4 mm x 60 um, pay-out drag 0.3 N | | estimate | |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-6.

## 7. Lessons applied

slice_tomato / trim_leaves (a cut = the tool's own action + the material parting, re-derived from geometry; today's
engine as a fake); phone_charger (a planned cord grafted on the real rest log); AUTHORING 14 as in section 4.

## 8. Feasibility status

No body has passed any item. The lid builds and rests today; everything about the strand is planned (feasibility.md).

## 9. Changes

- **Task v5 (2026-11-30): E4 / parted() require the fracture hook's
  separation record.** Old rule: an edge counts as parted when it is > 3x its rest length. New rule: and the hook has
  separated the interface that edge spans (f8_strand: interface k joins cell k-1 to cell k at vertex k, so edge (i, i+1)
  spans interface i+1; `extra/floss_cut_if<k>` = its intact ligament fraction, 0 = separated). Reason: a scoring bug
  (false positive), not a fit to a policy: f8_floss logs a vertex the spool slide still counts as stored AT the exit,
  so a strand pulled off the sweep plane that leaves the hidden duct sideways shows a 5.7-10 cm logged edge while the
  strand is intact. Evidence: two dev runs scored 61.05 / 62.36 with E4 = X3 15/15 while
  floss_cut_sep = 0, floss_cut_intact = 1, floss_cut_p = 0 for the whole run; re-scored under v5: no E4. Mapping check:
  a 10-cell builder chain with interface 5 separated by the hook lengthens edge 4 only.
  Fakes: _strand_extras now writes if<k+1> for edge k (the old off-by-one wrote if<k>); new exploit
  `duct_leak_hook_intact`. Stored runs re-scored: the reference bake (42.11, E1-E3) is unchanged.
