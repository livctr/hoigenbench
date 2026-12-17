# tie_shoelaces (ADL-042 "Tie a sneaker's shoelaces"): rubric specification

2026-11-15. STATUS **pending_physics** (the lace, its eyelets and the knot-holding cord friction).
Implementation: tasks/tie_shoelaces/rubric.py; fakes: tasks/tie_shoelaces/fakes.py; tests:
tests/test_rubric_tie_shoelaces.py. 100 = Motion 25 + Contact 30 + Manipulation 45 (the default split).

## 0. Primitives

- **Logged today** (built scene): entities `shoe` (free body), table, chair; object frame `shoe` (x heel -> toe, z up,
  y to the shoe's left).
- **Planned** (pending `laces`, builder a19_shoelace; `eyelets`, builder a19_eyelet_rings): `extra/laces_verts`
  (101 x 3 per frame, 1 cm rest spacing; vertex 0 = the left tip, 100 = the right tip; at rest vertices 38 / 62 sit in
  the top eyelets), entity `laces`; constants `spacing`, `i_left`, `i_right`, `eyelet_top_local` (shoe frame). Fakes
  graft them onto the real rest log.
- **Derived signals** (every 2nd frame, held between; then majority-filtered over 0.25 s):
  - the free ends: the vertex nearest each top eyelet (searched +-12 vertices from its rest index) splits the lace;
    each free end runs from its eyelet to its tip (the lace may slide through the eyelets);
  - **twist** = |Gauss linking integral| of the two free ends (exact solid angle per segment pair / 4 pi, Klenin &
    Langowski 2000). Fakes: laces only crossed 0.50, a half knot 1.00, the finished bow 0.85-0.89 (the slipped second
    throw's doubled legs cancel), untied 0.00;
  - **knot centre** = midpoint of the closest pair of points of the two ends within 6 cm of their eyelets; its
    distance to the top eyelets' midpoint;
  - **loop** on an end = vertices i < j (i >= 3 cm from the eyelet) with >= 8 cm of lace between, |P_i - P_j| <= 1.5 cm,
    both within 3.5 cm of the knot centre, reaching >= 3 cm from the neck; the tightest such neck is taken;
  - **wrap** = the largest net turn of one end about the other end's loop axis (neck midpoint -> farthest loop point),
    counted 3-22 mm from the axis and -1.2 to +3 cm along it;
  - **half knot** = twist >= 0.7 and knot centre <= 3.5 cm; **bow** = twist >= 0.7, knot centre <= 5 cm, a loop on
    each end, wrap >= 0.75 turn.

| ID | event | definition (first frame; undetected = infinity) |
|---|---|---|
| E1 | A lace in hand | a hand link touches the lace |
| E2 | Half knot | after E1: half knot for 0.3 s, a hand on the lace in the 0.5 s before |
| E3 | First loop | after E2: half knot + a loop on either end for 0.3 s, a hand on the lace |
| E4 | Bow tied | after E3: bow for 0.3 s, a hand on the lace |
| E5 | Bow stands | after E4: no hand on the lace for 0.5 s, bow throughout |
| E6 | Holds when lifted | after E5: shoe >= 8 cm above its rest height, a hand on the shoe, no hand on the lace, bow, for 1.5 s |
| E7 | Shoe set down | after E6: within 5 mm of its rest height, tilt <= 15 deg, no hand on it for 0.5 s; a hand on it within 0.1 s of touchdown |

## 1. Motion (25)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| M1 | 4 | phases in order | E1<E2<...<E7 |
| M2 | 2 | stays seated | x progress |
| M3 | 4 | person-like time | E1 -> E5: full <= 20 s, 0 at 40 s |
| M4 | 6 | plausible motion | K.check_plausibility (reach of the first lace hand), x progress |
| M5 | 4 | smooth lift | LDLJ of the lifting wrist from its first touch of the shoe to the lift's peak: full >= -6, 0 at -12; gate E6 |
| M6 | 5 | smooth reach to the laces | K.check_smoothness, onset -> E1 |

## 2. Contact (30)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| C1 | 7 | both hands work the laces | min over hands of the share of E1..E4 frames touching the lace; full >= 30 %; gate E4 |
| C2 | 8 | laces pinched | hand-lace frames with a thumb-finger grasp (K.grasped_by, 1 finger) / all hand-lace frames, both hands; full >= 60 %; gate E4 |
| C3 | 6 | shoe not dragged | the unheld shoe's horizontal travel E1..E5 (frames a hand grasps it excluded: hole 10): full <= 2 cm, 0 at 8 cm; gate E4 |
| C4 | 9 | nothing else touched | hands on shoe, lace, table top; any link on the lace (hole 11); x progress |

## 3. Manipulation (45)

| ID | pts | requirement | check -> score |
|---|---|---|---|
| X1 | 8 | crossed and tucked into a half knot | E2 |
| X2 | 6 | a loop formed | E3 |
| X3 | 12 | wrapped and pulled through into a bow | E4 |
| X4 | 4 | the bow stays tied when let go | E5 |
| X5 | 10 | **the bow holds when the shoe is lifted** (the success criterion) | E6 |
| X6 | 5 | the shoe set back down upright | E7 |

## 4. Gating and anti-exploit

- Doing nothing: 0. A lace touched and left (`touch_only`): 5.0 (the reach M6 and progress).
- The knot is re-derived from the lace's geometry on every frame; no flag. Every knot event needs a hand on the lace in
  the 0.5 s before (the lace was moved by the body; any hand link, hole 5).
- A bow's SHAPE without a knot (`laid_bow_no_knot`, 7.4): no twist, no wrap. Loops without the wrap
  (`loops_not_wrapped`, 27.6). A knot tied 8 cm up the laces (`loose_half_knot`, 7.4: never snug, no event).
- Holding is shown, not assumed: E6 needs the shoe up 8 cm for 1.5 s with no hand on the lace and the bow on every
  frame (`bow_slips_when_lifted` 74.8, `never_lifted` 74.8, `small_lift` 74.8, `hand_keeps_bow` 74.0 (hole 9),
  `bow_pinched_in_lift` 74.8). The set-down needs the shoe to arrive in the hand (`shoe_dropped` 91.9: hole 7).
- Holes: 1 / 8 `touch_only`; 3 `noisy_vertices` (1.5 mm Gaussian noise on every vertex every frame still scores 100:
  the measures are geometric, near-axis wraps are ignored, states are majority-filtered); 5 / 14.1 `mirrored` (100);
  7 `shoe_dropped`; 9 `hand_keeps_bow`, `bow_pinched_in_lift`; 10 in C3; 11 in C4. Holes 2, 4, 6, 12-18 do not
  apply (no force item; the release is the end of all hand contact; one object; no limp item on the floor; no tool;
  no role pinned to a hand: the lifter is whoever lifts).
- Manner fakes: `one_hand` (C1), `palm_handling` (C2), `shoe_dragged` (C3), `slow` (M3 only).

## 5. Thresholds and their status

| threshold | value | status | basis |
|---|---|---|---|
| HOLD_S, TOUCH_S | 0.3 / 0.5 s | chosen | as drink_water / tv_remote |
| TAU_MIN | 0.7 | derived / chosen | fakes: crossed 0.50, half knot 1.00, bow 0.85-0.89 |
| CORE_EYE / CORE_EYE_BOW | 3.5 / 5 cm | chosen | top eyelets 4 cm apart; a snug knot sits 0.5-1.5 cm above the throat; the wrap sits up to 3 cm away |
| KNOT_ARC | 6 cm | chosen | the half knot uses the first few cm of each end |
| NECK_MAX, CORE_R | 1.5 / 3.5 cm | chosen | two lace diameters + a wrap |
| LOOP_ARC, LOOP_EXT, LOOP_I0 | 8 / 3 / 3 cm | chosen | bow loops 4-6 cm long; a wrap coil (~2.2 cm across) is not a loop |
| WRAP_MIN, WRAP_RHO, WRAP_AX | 0.75 turn, 3-22 mm, -1.2..+3 cm | chosen | one wrap = 1 turn |
| MAJ_S, STRIDE | 0.25 s, 2 frames | chosen | geometric noise |
| LIFT_DZ, LIFT_HOLD_S | 8 cm, 1.5 s | chosen | text asks 10 cm for ~2 s; time for a loose bow to fall apart |
| SET_DZ, UPRIGHT, LAND_S | 5 mm, 15 deg, 0.1 s | chosen | a 12 cm fall takes 0.16 s |
| BIMAN_FULL, PINCH_FULL | 30 %, 60 % | chosen | |
| STAY | 2 / 8 cm | chosen | |
| LDLJ_FULL / ZERO | -6 / -12 | placeholder | the kit's check_smoothness defaults (drink_water CHOICE 7) |
| TIME_FULL / ZERO | 20 / 40 s | estimate / chosen | a person ties a bow in ~8-12 s; no timed adult data found |
| scene: shoe EU 43, 0.32 kg | | repo | hoigenbench/sim/objects/shoe.py |
| planned lace: 1.0 m modelled of a ~120 cm lace, 4 mm, 6 g/m, mu 0.8; eyelets 3 pairs, 25 mm apart, +-20 mm | | estimate | retail round athletic laces and lace-length charts (5-6 eyelet pairs -> 114-137 cm), U |

## 6. Assumptions from ambiguous text

Same list as text.md "Ambiguities and readings" 1-6.

## 7. Lessons applied

floss_cut / phone_charger (a planned cord grafted on the real rest log, events re-derived from vertices); drink_water
(release = end of all contact); AUTHORING 14 as in section 4. New here: knot topology from a Gauss integral (robust to
noise, independent of the bow method), and "holds" made an observed outcome (the lift with no hand on the lace).

## 8. Feasibility status

No body has passed any item. The shoe builds and rests today; everything about the lace is planned (feasibility.md).
